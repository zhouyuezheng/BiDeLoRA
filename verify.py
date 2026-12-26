import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from bidelora import method
from bidelora.adapters import AdapterConfig, HybridLinear
from bidelora.optimizer import HybridOptimizer, auxiliary_norm
from bidelora.recovery import self_check
from bidelora.retry import single, multi, route


def paper_delta(layer):
    """Compute the main update independently as a sum of rank-one matrices."""
    terms = []
    for a, b in zip(layer.main_A, layer.main_B.T):
        a_unit = a / a.norm().clamp_min(1e-4)
        b_unit = b / b.norm().clamp_min(1e-4)
        terms.append(torch.outer(b_unit, a_unit))
    return (layer.main_boundary / layer.cfg.rank) * sum(terms) * layer.w_norm


def make_layer(name, dtype=torch.float64):
    base = nn.Linear(13, 9)
    cfg = AdapterConfig(kind="delora", auxiliary=True)
    return HybridLinear(base, cfg, seed=43, name=name).to(dtype)


def initialize_nonzero(layer):
    with torch.no_grad():
        layer.main_B.normal_(std=0.2)
        layer.aux_B.normal_(std=0.1)
        layer.main_A[0].mul_(1e-5)
        layer.main_B[:, 1].mul_(1e-5)


def check_forward():
    layer = make_layer("q")
    plain = HybridLinear(copy.deepcopy(layer.base_layer), AdapterConfig(kind="delora"), 43, "q")
    x = torch.randn(8, 13, dtype=torch.float64)
    assert torch.equal(plain.main_A.double(), layer.main_A)
    assert not torch.equal(layer.main_A, layer.aux_A)
    assert torch.equal(layer(x), layer.base_layer(x))
    initialize_nonzero(layer)
    delta = paper_delta(layer)
    torch.testing.assert_close(delta, layer.primary_delta(), rtol=1e-10, atol=1e-12)
    dense_aux = layer.aux_B @ layer.aux_A
    rng = torch.get_rng_state()
    actual = layer(x)
    torch.set_rng_state(rng)
    expected = layer.base_layer(x) + F.linear(F.dropout(x, p=.05), delta) + F.linear(x, dense_aux)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    probe = torch.randn_like(actual)
    params = layer.primary_parameters() + layer.auxiliary_parameters()
    actual_grads = torch.autograd.grad((actual * probe).sum(), params)
    paper_grads = torch.autograd.grad((expected * probe).sum(), params)
    for a, b in zip(actual_grads, paper_grads):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)
    layer.eval()
    torch.testing.assert_close(layer(x), layer.base_layer(x) + F.linear(x, delta))
    print(f"forward max abs error {float((actual-expected).abs().max()):.3g}, "
          f"gradient max abs error {max(float((a-b).abs().max()) for a,b in zip(actual_grads,paper_grads)):.3g}")


def check_update():
    model = nn.ModuleList([make_layer("q"), make_layer("v")])
    optimizer = HybridOptimizer(model, lr=.001, auxiliary_lr=.001, rho=.05)
    for layer in model:
        initialize_nonzero(layer)
    main = optimizer.primary
    aux = optimizer.auxiliary
    main_ref = [nn.Parameter(p.detach().clone()) for p in main]
    adam_ref = torch.optim.AdamW(main_ref, lr=.0005, betas=(.9, .999), eps=1e-8, weight_decay=0.)
    for step in range(2):
        if step == 1:
            with torch.no_grad():
                for layer in model:
                    layer.aux_B.mul_(.1)
        for p in main + aux:
            p.grad = torch.randn_like(p)
        grads = torch.cat([p.grad.reshape(-1) for p in main + aux])
        clip = min(1., 1. / (float(grads.norm()) + 1e-6))
        assert clip < 1.
        for p, ref in zip(main, main_ref):
            ref.grad = p.grad.detach().clone() * clip
        adam_ref.step()
        next_aux = {id(p): p.detach() + .0005 * clip * p.grad for p in aux}
        products = [next_aux[id(m.aux_B)] @ next_aux[id(m.aux_A)] for m in model]
        norm = math.sqrt(sum(float(e.square().sum()) for e in products))
        factor = math.sqrt(.05 / norm) if norm > .05 else 1.
        assert (factor < 1.) == (step == 0)
        receipt = optimizer.step(.5)
        for p, ref in zip(main, main_ref):
            torch.testing.assert_close(p, ref, rtol=1e-10, atol=1e-12)
        for p in aux:
            torch.testing.assert_close(p, next_aux[id(p)] * factor, rtol=1e-10, atol=1e-12)
        assert math.isclose(receipt["auxiliary"]["before"], norm, rel_tol=1e-10)
        assert math.isclose(float(auxiliary_norm(model)), min(norm,.05), rel_tol=1e-10)
        print(f"global auxiliary norm {norm:.8f} -> {receipt['auxiliary']['after']:.8f}")


def check_binding():
    net = nn.Module()
    net.model = nn.Module()
    net.model.visual = nn.Linear(13, 9)
    net.model.language_model = nn.Module()
    blocks = nn.ModuleList()
    net.model.language_model.layers = blocks
    for _ in range(36):
        block = nn.Module()
        block.self_attn = nn.Module()
        for proj in ("q_proj", "v_proj", "k_proj"):
            setattr(block.self_attn, proj, nn.Linear(13, 9))
        blocks.append(block)
    mods = method.attach(net, seed=43)
    opt = method.make_optimizer(net, .001)
    assert len(mods) == 72 and len(opt.primary) == 216 and len(opt.auxiliary) == 144
    assert {id(p) for p in net.parameters() if p.requires_grad} == {id(p) for p in opt.primary + opt.auxiliary}
    assert not net.model.visual.weight.requires_grad
    assert all(not block.self_attn.k_proj.weight.requires_grad for block in blocks)


def check_merge():
    for strength in (0., .5, 1.):
        net = nn.Module()
        base = nn.Linear(13, 9).to(torch.bfloat16)
        net.proj = HybridLinear(base, AdapterConfig(kind="delora", auxiliary=True))
        initialize_nonzero(net.proj)
        with torch.no_grad():
            delta = paper_delta(copy.deepcopy(net.proj).double()).float()
            expected = (base.weight.float() + strength * delta).to(base.weight.dtype)
            bias = base.bias.clone()
            method.merge_for_inference(net, strength)
        assert net.proj is base and not net.training
        assert torch.equal(net.proj.weight, expected)
        assert torch.equal(net.proj.bias, bias)


if __name__ == "__main__":
    torch.manual_seed(43)
    torch.set_num_threads(1)
    check_forward()
    check_update()
    check_binding()
    check_merge()
    self_check()
    single.test()
    multi.test()
    prefix = "<ref>ship</ref><box>"
    assert route({"response": prefix + "<5>," * 31}) == "keep"
    assert route({"response": prefix + "<5>," * 32}) == "constrained"
    assert route({"response": prefix + "<1><1><4><4>," * 3}) == "rotate"
    print("PASS")
