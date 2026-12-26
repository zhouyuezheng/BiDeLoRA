import math

import torch

from .adapters import AdapterConfig, install, layers
from .optimizer import HybridOptimizer


def attach(model, seed):
    """Freeze the base model and attach both branches to Q and V in all 36 language layers."""
    targets = [f"model.language_model.layers.{i}.self_attn.{proj}_proj"
               for i in range(36) for proj in ("q", "v")]
    return install(model, AdapterConfig(kind="delora", auxiliary=True), seed, names=targets)


def make_optimizer(model, base_lr):
    if not layers(model):
        raise ValueError("Call attach() before creating the optimizer")
    return HybridOptimizer(model, lr=base_lr, auxiliary_lr=base_lr, rho=.05, max_grad_norm=1.)


@torch.no_grad()
def merge_for_inference(model, strength):
    """Merge the scaled main update in place and remove both branches."""
    modules = layers(model)
    if not modules or not math.isfinite(strength):
        raise ValueError("Merging requires attached adapters and a finite strength")
    for name, layer in modules.items():
        base = layer.base_layer
        weight = base.weight
        weight.copy_((weight.float() + strength * layer.primary_delta().float()).to(weight.dtype))
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, base)
    return model.eval()
