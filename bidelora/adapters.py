"""Standalone adapters. No PEFT patching, model download or implicit execution.

DeLoRA follows the project's pinned PEFT 0.21.2 arithmetic (including its
per-input-channel norm); Stiefel scalar/diag/full are zero-start controlled
variants, not a claim of exact reproduction of StelLA's default initialization.
"""
from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Dict
import torch
from torch import nn
from torch.nn import functional as F


SEED_NAMESPACE = "340"


@dataclass(frozen=True)
class AdapterConfig:
    kind: str = 'lora'
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    delora_lambda: float = 15.0
    spectrum: str = 'diag'
    auxiliary: bool = False
    auxiliary_rank: int = 8
    auxiliary_scale: float = 1.0

    def validate(self):
        if self.kind not in ('lora', 'delora', 'stiefel'):
            raise ValueError('Unknown primary kind')
        if self.spectrum not in ('scalar', 'diag', 'full'):
            raise ValueError('Unknown spectrum')
        if self.rank < 1 or self.auxiliary_rank < 1:
            raise ValueError('Ranks must be positive')
        if not 0 <= self.dropout < 1:
            raise ValueError('Invalid dropout')
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.alpha, self.delora_lambda, self.auxiliary_scale)):
            raise ValueError('Scales must be finite and positive')
        return self


def named_seed(seed, name):
    return int(hashlib.sha256(f'{SEED_NAMESPACE}:{seed}:{name}'.encode()).hexdigest()[:8], 16)


class HybridLinear(nn.Module):
    def __init__(self, base, cfg: AdapterConfig, seed=44, name='layer'):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('HybridLinear requires an unquantized nn.Linear layer')
        cfg.validate()
        if cfg.rank > min(base.weight.shape):
            raise ValueError('Rank exceeds matrix shape')
        self.base_layer = base
        base.requires_grad_(False)
        self.cfg = cfg
        self.in_features, self.out_features = base.in_features, base.out_features
        self.dropout = nn.Dropout(cfg.dropout)
        self.auxiliary_enabled = True
        self.primary_enabled = True
        # A dedicated CPU generator prevents adding an auxiliary branch from
        # changing the primary initialization or the global training RNG.
        g = torch.Generator(device='cpu').manual_seed(named_seed(seed, name))
        r, m, n = cfg.rank, self.out_features, self.in_features
        def kaiming(shape, generator):
            z = torch.empty(shape, dtype=torch.float32)
            # kaiming_uniform_(a=sqrt(5)) equals U(-1/sqrt(fan_in), +...).
            # Tensor.uniform_ accepts a private generator also on Torch 1.12.
            z.uniform_(-1 / math.sqrt(shape[1]), 1 / math.sqrt(shape[1]), generator=generator)
            return z.to(base.weight.device)
        def param(z):
            return nn.Parameter(z.to(base.weight.device))
        if cfg.kind in ('lora', 'delora'):
            self.main_A = param(kaiming((r, n), g))
            self.main_B = param(torch.zeros(m, r))
            if cfg.kind == 'delora':
                self.main_boundary = param(torch.tensor([cfg.delora_lambda], dtype=torch.float32))
                # Preserve the original base dtype during norm capture, as in
                # the pinned installed implementation; do not recompute at load.
                self.register_buffer('w_norm', base.weight.detach().norm(dim=0).float().clone())
        else:
            self.main_U = param(torch.linalg.qr(torch.randn(m, r, generator=g), mode='reduced')[0])
            self.main_V = param(torch.linalg.qr(torch.randn(n, r, generator=g), mode='reduced')[0])
            shape = () if cfg.spectrum == 'scalar' else ((r,) if cfg.spectrum == 'diag' else (r, r))
            self.main_S = param(torch.zeros(shape))
        if cfg.auxiliary:
            ga = torch.Generator(device='cpu').manual_seed(named_seed(seed, name + ':auxiliary'))
            self.aux_A = param(kaiming((cfg.auxiliary_rank, n), ga))
            self.aux_B = param(torch.zeros(m, cfg.auxiliary_rank))

    def primary_parameters(self):
        return [p for n, p in self.named_parameters(recurse=False) if n.startswith('main_')]

    def auxiliary_parameters(self):
        return [p for n, p in self.named_parameters(recurse=False) if n.startswith('aux_')]

    def middle(self):
        if self.cfg.spectrum == 'scalar':
            return torch.eye(self.cfg.rank, device=self.main_S.device, dtype=self.main_S.dtype) * self.main_S
        return torch.diag(self.main_S) if self.cfg.spectrum == 'diag' else self.main_S

    def delora_scaling(self):
        an = self.main_A.norm(dim=1).clamp(min=1e-4)
        bn = self.main_B.norm(dim=0).clamp(min=1e-4)
        return (self.main_boundary / self.cfg.rank) / (an * bn)

    def primary_delta(self):
        if self.cfg.kind == 'lora':
            return (self.cfg.alpha / self.cfg.rank) * (self.main_B @ self.main_A)
        if self.cfg.kind == 'delora':
            return (self.main_B * self.delora_scaling().unsqueeze(0)) @ self.main_A * self.w_norm.unsqueeze(0)
        return (self.cfg.alpha / self.cfg.rank) * self.main_U @ self.middle() @ self.main_V.T

    def auxiliary_delta(self):
        if not self.cfg.auxiliary:
            return torch.zeros_like(self.base_layer.weight)
        return self.cfg.auxiliary_scale * self.aux_B @ self.aux_A

    def forward(self, x):
        result = self.base_layer(x)
        dtype = self.primary_parameters()[0].dtype
        # BF16 backbone, FP32 adapter arithmetic; FP64 remains available for CPU
        # derivative checks. No dense m-by-n delta is constructed in training.
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = x.to(dtype)
            if self.primary_enabled:
                xd = self.dropout(z)
                if self.cfg.kind == 'lora':
                    delta = F.linear(F.linear(xd, self.main_A), self.main_B) * (self.cfg.alpha / self.cfg.rank)
                elif self.cfg.kind == 'delora':
                    h = F.linear(xd * self.w_norm, self.main_A) * self.delora_scaling()
                    delta = F.linear(h, self.main_B)
                else:
                    h = F.linear(xd, self.main_V.T)
                    h = F.linear(h, self.middle())
                    delta = F.linear(h, self.main_U) * (self.cfg.alpha / self.cfg.rank)
                result = result + delta.to(result.dtype)
            # Training noise is not persisted in evaluation even if model.eval()
            # is used without merging. Non-reentrant checkpointing still sees it
            # during recomputation because both flags stay fixed until backward.
            if self.training and self.cfg.auxiliary and self.auxiliary_enabled:
                noise = F.linear(F.linear(z, self.aux_A), self.aux_B) * self.cfg.auxiliary_scale
                result = result + noise.to(result.dtype)
        return result


def layers(model) -> Dict[str, HybridLinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, HybridLinear)}


def install(model, cfg, seed=44, names=None, expected_modules=72):
    if layers(model):
        raise ValueError('Adapters already installed')
    targets = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)
               and (n in names if names is not None else '.layers.' in n and n.endswith(('.q_proj', '.v_proj')))}
    if not targets or (expected_modules is not None and len(targets) != expected_modules):
        raise ValueError(f'Unexpected target count: {len(targets)}')
    if names is not None and set(names) != set(targets):
        raise ValueError('Missing explicit targets')
    model.requires_grad_(False)
    for name, base in sorted(targets.items()):
        parent, _, attr = name.rpartition('.')
        setattr(model.get_submodule(parent) if parent else model, attr,
                HybridLinear(base, cfg, seed=seed, name=name))
    return layers(model)


@torch.no_grad()
def merge_primary(model):
    found = layers(model)
    if not found:
        raise ValueError('No adapters to merge')
    for name, layer in found.items():
        base = layer.base_layer
        merged = base.weight.float() + layer.primary_delta().float()
        if not torch.isfinite(merged).all():
            raise FloatingPointError('Nonfinite merged weights')
        base.weight.copy_(merged.to(base.weight.dtype))
        parent, _, attr = name.rpartition('.')
        setattr(model.get_submodule(parent) if parent else model, attr, base)
    model.requires_grad_(False)
    model.eval()
    return model


def adapter_tensors(model):
    out = {}
    for name, layer in layers(model).items():
        for k, p in layer.named_parameters(recurse=False):
            out[name + '.' + k] = p.detach().cpu().contiguous()
        for k, b in layer.named_buffers(recurse=False):
            out[name + '.' + k] = b.detach().cpu().contiguous()
    return out


@torch.no_grad()
def load_adapter_tensors(model, saved):
    resident = {}
    for name, layer in layers(model).items():
        for k, p in list(layer.named_parameters(recurse=False)) + list(layer.named_buffers(recurse=False)):
            resident[name + '.' + k] = p
    if set(saved) != set(resident):
        raise ValueError('Adapter state keys differ')
    for k, value in saved.items():
        if value.shape != resident[k].shape or not torch.isfinite(value).all():
            raise ValueError('Invalid adapter tensor: ' + k)
        resident[k].copy_(value.to(resident[k]))


def config_dict(cfg):
    return asdict(cfg)
