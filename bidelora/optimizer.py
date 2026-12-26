"""AdamW descent + independent SGD ascent; Stiefel hooks follow StelLA geometry.

The implemented perturbation constraint is a global BALL on the actual additive
weight perturbation, as in the paper, not forced normalization onto a sphere.
"""
import math
import torch
from .adapters import layers


def auxiliary_norm(model):
    values = []
    for layer in layers(model).values():
        if layer.cfg.auxiliary:
            a, b = layer.aux_A, layer.aux_B
            sq = ((b.T @ b) * (a @ a.T)).sum() * layer.cfg.auxiliary_scale ** 2
            values.append(sq)
    if not values:
        return torch.tensor(0.)
    return torch.stack(values).sum().clamp(min=0).sqrt()


@torch.no_grad()
def clip_auxiliary(model, rho):
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError('rho must be positive')
    norm = float(auxiliary_norm(model))
    if not math.isfinite(norm):
        raise FloatingPointError('Nonfinite auxiliary norm')
    if norm > rho:
        factor = math.sqrt(rho / norm)
        for layer in layers(model).values():
            if layer.cfg.auxiliary:
                layer.aux_A.mul_(factor)
                layer.aux_B.mul_(factor)
    return {'before': norm, 'after': float(auxiliary_norm(model)), 'rho': rho}


def orthogonality(model):
    error = 0.
    for layer in layers(model).values():
        if layer.cfg.kind == 'stiefel':
            for x in (layer.main_U, layer.main_V):
                q = x.detach().double()
                error = max(error, float(torch.linalg.norm(q.T @ q - torch.eye(q.shape[1], device=q.device, dtype=q.dtype))))
    return error


class HybridOptimizer:
    def __init__(self, model, lr, auxiliary_lr=None, rho=.05, max_grad_norm=1., gradient_scaling=True):
        if lr <= 0 or not math.isfinite(lr):
            raise ValueError('Invalid learning rate')
        self.model = model
        self.primary = [p for m in layers(model).values() for p in m.primary_parameters()]
        self.auxiliary = [p for m in layers(model).values() for p in m.auxiliary_parameters()]
        self.base_lr, self.base_auxiliary_lr = lr, lr if auxiliary_lr is None else auxiliary_lr
        if self.base_auxiliary_lr <= 0:
            raise ValueError('Invalid auxiliary rate')
        self.rho, self.max_grad_norm = rho, max_grad_norm
        self.gradient_scaling = gradient_scaling
        self.adam = torch.optim.AdamW(self.primary, lr=lr, betas=(.9, .999), eps=1e-8, weight_decay=0.)
        self.steps = 0

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for p in self.auxiliary:
            p.grad = None

    @torch.no_grad()
    def step(self, lr_factor=1.):
        if not 0 <= lr_factor <= 1 or not math.isfinite(lr_factor):
            raise ValueError('Invalid LR factor')
        params = self.primary + self.auxiliary
        for p in params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError('Nonfinite gradient; no update applied')
        # Same raw joint gradient clipping convention as the upstream Trainer.
        grad_norm = torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm, error_if_nonfinite=True)
        before = []
        # Disable CUDA TF32 only for geometry and norm computations. Restore the
        # caller setting, including on exceptions. FP32 factors are never cast BF16.
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            for layer in layers(self.model).values():
                if layer.cfg.kind != 'stiefel':
                    continue
                for x in (layer.main_U, layer.main_V):
                    old = x.detach().clone()
                    before.append((x, old, math.sqrt(layer.in_features / x.shape[0]) if self.gradient_scaling else 1.))
                    if x.grad is not None:
                        g = x.grad
                        x.grad = g - x @ (g.T @ x)
            for group in self.adam.param_groups:
                group['lr'] = self.base_lr * lr_factor
            self.adam.step()
            # No sign changes inside backward or individual microbatches.
            # All gradients come from one forward/backward at the same weights.
            for p in self.auxiliary:
                if p.grad is not None:
                    p.add_(p.grad, alpha=self.base_auxiliary_lr * lr_factor)
            for x, old, factor in before:
                delta = (x - old) * factor
                gram = old.T @ delta
                tangent = delta - old @ ((gram + gram.T) * .5)
                u, _, vh = torch.linalg.svd(old + tangent, full_matrices=False)
                x.copy_(u @ vh)
            clip = clip_auxiliary(self.model, self.rho)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
        self.steps += 1
        for p in params:
            if not torch.isfinite(p).all():
                raise FloatingPointError('Nonfinite adapter after step')
        err = orthogonality(self.model)
        if err > 1e-4:
            raise FloatingPointError('Stiefel constraint failed')
        return {'step': self.steps, 'raw_grad_norm': float(grad_norm), 'orthogonality': err, 'auxiliary': clip,
                'lr': self.base_lr * lr_factor, 'auxiliary_lr': self.base_auxiliary_lr * lr_factor}

    def state_dict(self):
        return {'adam': self.adam.state_dict(), 'steps': self.steps, 'base_lr': self.base_lr,
                'base_auxiliary_lr': self.base_auxiliary_lr, 'rho': self.rho,
                'max_grad_norm': self.max_grad_norm, 'gradient_scaling': self.gradient_scaling}

    def load_state_dict(self, state):
        for key in ('base_lr', 'base_auxiliary_lr', 'rho', 'max_grad_norm', 'gradient_scaling'):
            if state[key] != getattr(self, key):
                raise ValueError('Optimizer config mismatch: ' + key)
        self.adam.load_state_dict(state['adam'])
        self.steps = state['steps']
