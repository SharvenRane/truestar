"""Diffusion transformer layers and the flow matching objective (truestar.nn.velo, docs/NN.md
"Flow transformers and flow matching"): an independent PyTorch float64 Veloformer (strided convolution
patches, F.scaled_dot_product_attention, F.layer_norm) against the native layers, values and
gradients; the keyed timestep and noise draws of a training step reproduced eagerly; float32 steps on
the compiled CPU and CUDA executors passing their first call float64 check and bitwise equal across
reruns; one program for every latent resolution; strided slice_scatter as kernels."""

import math

import pytest
import torch
import torch.nn.functional as F

import truestar
from truestar import Tensor, nn, ops, optim

F64 = torch.float64
CUDA = torch.cuda.is_available()
try:
    import numba  # noqa: F401
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

LIVE = {"*ada*": nn.normal(0.05), "final.*": nn.normal(0.05)}   # the zero gates made live for the checks


def _g(seed):
    return torch.Generator().manual_seed(seed)


# ----------------------------------------------------------------------------- a PyTorch reference


def _sincos(pos, d):
    om = torch.exp(-math.log(10000.0) * torch.arange(d // 2, dtype=F64) / (d // 2))
    a = pos.to(F64)[:, None] * om[None]
    return torch.cat([a.sin(), a.cos()], -1)


def _ref_positions(grid, D):
    axes = torch.meshgrid(*[torch.arange(n) for n in grid], indexing="ij")
    k = D // len(grid)
    return torch.cat([_sincos(a.reshape(-1), k) for a in axes], -1)


def _lin(p, x):
    return F.linear(x, p["w"], p.get("b"))


def ref_velo(net, p, x, t, y=None):
    """The Veloformer of nn.Veloformer written with torch ops only (convolutions for the patches)."""
    D, P, Pt, C = net.dim, net.patch, net.patch_t, net.channels
    B = x.shape[0]
    wp, bp = p["embed"]["proj"]["w"], p["embed"]["proj"]["b"]
    if Pt == 0:
        tok = F.conv2d(x, wp.reshape(D, C, P, P), bp, stride=P)
    else:
        tok = F.conv3d(x, wp.reshape(D, C, Pt, P, P), bp, stride=(Pt, P, P))
    grid = tok.shape[2:]
    h = tok.flatten(2).transpose(1, 2) + _ref_positions(grid, D)[None]
    half = net.freq_dim // 2
    fr = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=F64) / half)
    a = (t * 1000.0)[:, None] * fr[None]
    c = _lin(p["time"]["fc2"], F.silu(_lin(p["time"]["fc1"], torch.cat([a.cos(), a.sin()], -1))))
    if net.classes:
        c = c + p["label"]["w"][y]
    H = net.heads
    for i in range(net.depth):
        q = p[f"block{i}"]
        sh1, sc1, g1, sh2, sc2, g2 = F.linear(F.silu(c), q["ada_w"], q["ada_b"]).chunk(6, -1)
        z = F.layer_norm(h, [D], eps=1e-6) * (1 + sc1[:, None]) + sh1[:, None]
        at = q["attn"]
        heads = [_lin(at[k], z).reshape(B, -1, H, D // H).transpose(1, 2) for k in ("q", "k", "v")]
        o = F.scaled_dot_product_attention(*heads).transpose(1, 2).reshape(B, -1, D)
        h = h + g1[:, None] * _lin(at["o"], o)
        z = F.layer_norm(h, [D], eps=1e-6) * (1 + sc2[:, None]) + sh2[:, None]
        h = h + g2[:, None] * _lin(q["mlp"]["fc2"], F.gelu(_lin(q["mlp"]["fc1"], z), approximate="tanh"))
    sh, sc = F.linear(F.silu(c), p["final_ada_w"], p["final_ada_b"]).chunk(2, -1)
    out = _lin(p["final"], F.layer_norm(h, [D], eps=1e-6) * (1 + sc[:, None]) + sh[:, None])
    if Pt == 0:
        gh, gw = grid
        out = out.reshape(B, gh, gw, C, P, P).permute(0, 3, 1, 4, 2, 5)
        return out.reshape(B, C, gh * P, gw * P)
    gf, gh, gw = grid
    out = out.reshape(B, gf, gh, gw, C, Pt, P, P).permute(0, 4, 1, 5, 2, 6, 3, 7)
    return out.reshape(B, C, gf * Pt, gh * P, gw * P)


def _leaves(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out.update(_leaves(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


IMG = nn.Veloformer(channels=3, dim=24, depth=2, heads=2, patch=2, freq_dim=16, classes=5, dtype="f64")
VID = nn.Veloformer(channels=2, dim=24, depth=2, heads=3, patch=2, patch_t=1, freq_dim=16, dtype="f64")


@truestar.native
def img_velocity(p: IMG.spec, x: Tensor["B", 3, "2*h", "2*w", "f64"], t: Tensor["B", "f64"],
                 y: Tensor["B", "i64"]):
    return IMG(p, x, t, y)


@truestar.native
def vid_velocity(p: VID.spec, x: Tensor["B", 2, "f", "2*h", "2*w", "f64"], t: Tensor["B", "f64"]):
    return VID(p, x, t)


@truestar.native
def img_mse(p: IMG.spec, x: Tensor["B", 3, "2*h", "2*w", "f64"], t: Tensor["B", "f64"], y: Tensor["B", "i64"],
            v: Tensor["B", 3, "2*h", "2*w", "f64"]) -> Tensor["f64"]:
    return nn.mse(IMG(p, x, t, y), v)


@truestar.native
def vid_mse(p: VID.spec, x: Tensor["B", 2, "f", "2*h", "2*w", "f64"], t: Tensor["B", "f64"],
            v: Tensor["B", 2, "f", "2*h", "2*w", "f64"]) -> Tensor["f64"]:
    return nn.mse(VID(p, x, t), v)


def test_veloformer_matches_a_pytorch_one_in_float64_at_several_resolutions_from_one_program():
    p = IMG.init(seed=1, rules=LIVE)
    worst = 0.0
    for B, H, W in ((2, 4, 6), (3, 8, 4), (1, 2, 2)):
        g = _g(H * 10 + W)
        x = torch.randn(B, 3, H, W, generator=g, dtype=F64)
        t = torch.rand(B, generator=g, dtype=F64)
        y = torch.randint(0, 5, (B,), generator=g)
        want = ref_velo(IMG, p, x, t, y)
        for got in (IMG(p, x, t, y), img_velocity(p, x, t, y)):
            assert got.shape == want.shape
            worst = max(worst, ((got - want).abs().max() / want.abs().max()).item())
    assert worst < 1e-12, worst
    assert img_velocity.compile_count == 1   # three resolutions and batch sizes, one program


def test_video_veloformer_matches_a_pytorch_one_with_conv3d_patches():
    p = VID.init(seed=2, rules=LIVE)
    for B, Fr, H, W in ((2, 3, 4, 4), (1, 2, 6, 2)):
        g = _g(Fr + H)
        x = torch.randn(B, 2, Fr, H, W, generator=g, dtype=F64)
        t = torch.rand(B, generator=g, dtype=F64)
        want = ref_velo(VID, p, x, t)
        got = vid_velocity(p, x, t)
        assert ((got - want).abs().max() / want.abs().max()).item() < 1e-12
    assert vid_velocity.compile_count == 1


@pytest.mark.parametrize("which", ["image", "video"])
def test_velo_gradients_match_torch_autograd_in_float64(which):
    net, fn = (IMG, img_mse) if which == "image" else (VID, vid_mse)
    p = net.init(seed=3, rules=LIVE)
    g = _g(4)
    shape = (2, 3, 4, 6) if which == "image" else (2, 2, 2, 4, 4)
    x, v = torch.randn(shape, generator=g, dtype=F64), torch.randn(shape, generator=g, dtype=F64)
    t = torch.rand(2, generator=g, dtype=F64)
    args = (x, t, torch.tensor([1, 4])) if which == "image" else (x, t)
    val, grads = truestar.grad(fn, wrt="p")(p, *args, v)
    leaves = {k: w.clone().requires_grad_(True) for k, w in _leaves(p).items()}

    def tree(prefix, node):
        return {k: tree(f"{prefix}{k}.", n) if isinstance(n, dict) else leaves[prefix + k] for k, n in node.items()}
    loss = F.mse_loss(ref_velo(net, tree("", p), *args), v)
    loss.backward()
    assert abs(float(val) - loss.item()) < 1e-13 * loss.item()
    got = _leaves(grads)
    scale = max(w.grad.abs().max().item() for w in leaves.values())
    worst = max((got[k] - w.grad).abs().max().item() for k, w in leaves.items()) / scale
    assert worst < 1e-11, worst
    assert all(w.grad.abs().max() > 0 for w in leaves.values())   # every parameter takes part


def test_zero_init_blocks_are_the_identity_and_fresh_veloformer_predicts_zero():
    p = IMG.init(seed=0)
    x = torch.randn(2, 3, 4, 4, generator=_g(0), dtype=F64)
    out = IMG(p, x, torch.tensor([0.2, 0.7], dtype=F64), torch.tensor([0, 1]))
    assert torch.equal(out, torch.zeros_like(out))


# ----------------------------------------------------------------------------- the flow matching objective


def test_flow_timesteps_logit_normal_shift_and_uniform():
    n = 200_000
    t = nn.flow_timesteps(n, mean=0.3, std=0.8, dtype="f64", key=5)
    z = torch.log(t / (1 - t))
    assert abs(z.mean().item() - 0.3) < 5 * 0.8 / math.sqrt(n)
    assert abs(z.std().item() - 0.8) < 0.01
    s = nn.flow_timesteps(n, mean=0.3, std=0.8, shift=3.0, dtype="f64", key=5)   # the same draw, shifted
    assert torch.allclose(s, 3 * t / (1 + 2 * t), rtol=1e-15, atol=0)
    assert s.mean() > t.mean()
    u = nn.flow_timesteps(n, dist="uniform", dtype="f64", key=5)
    assert (u >= 0).all() and (u < 1).all() and abs(u.mean().item() - 0.5) < 5 / math.sqrt(12 * n)
    with pytest.raises(ValueError):
        nn.flow_timesteps(4, dist="beta", key=1)


def test_flow_pair_and_loss_definitions():
    g = _g(9)
    x0, noise = torch.randn(3, 2, 4, 4, generator=g, dtype=F64), torch.randn(3, 2, 4, 4, generator=g, dtype=F64)
    t = torch.tensor([0.0, 0.5, 1.0], dtype=F64)
    xt, v = nn.flow_interpolate(x0, noise, t)
    assert torch.equal(xt[0], x0[0]) and torch.equal(xt[2], noise[2]) and torch.equal(v, noise - x0)
    assert torch.allclose(xt[1], (x0[1] + noise[1]) / 2, atol=1e-15)
    assert nn.flow_matching_loss(v, x0, noise).item() == 0.0


SMALL = nn.Veloformer(channels=2, dim=16, depth=2, heads=2, patch=2, freq_dim=8, classes=3)
SMALL64 = nn.Veloformer(channels=2, dim=16, depth=2, heads=2, patch=2, freq_dim=8, classes=3, dtype="f64")


@truestar.native(seed=21)
def fm_loss(p: SMALL.spec, x0: Tensor["B", 2, "2*h", "2*w"], y: Tensor["B", "i64"]):
    t = nn.flow_timesteps(x0.shape[0], shift=3.0)
    noise = ops.randn_like(x0)
    xt, v = nn.flow_interpolate(x0, noise, t)
    return nn.mse(SMALL(p, xt, t, y), v)


@truestar.native(seed=21)
def fm_loss64(p: SMALL64.spec, x0: Tensor["B", 2, "2*h", "2*w", "f64"], y: Tensor["B", "i64"]):
    t = nn.flow_timesteps(x0.shape[0], shift=3.0, dtype="f64")
    noise = ops.randn_like(x0)
    xt, v = nn.flow_interpolate(x0, noise, t)
    return nn.flow_matching_loss(SMALL64(p, xt, t, y), x0, noise)


def _batches(n, dtype=torch.float32):
    g = _g(30)
    out = []
    for k in range(n):
        H, W = ((4, 4), (4, 8), (8, 4))[k % 3]          # three resolutions
        out.append((torch.randn(4, 2, H, W, generator=g).to(dtype), torch.randint(0, 3, (4,), generator=g)))
    return out


def test_training_step_draws_are_the_keyed_timesteps_and_noise_of_its_step():
    """Step n of train_step draws with rng.call_key(seed, n) at the loss's sites: the same t and
    noise, drawn eagerly, give the PyTorch reference loss of the step (float64)."""
    step = truestar.train_step(fm_loss64, optim.AdamW(lr=1e-3))
    ts = step.init(SMALL64.init(seed=5, rules=LIVE))
    sites = fm_loss64.sites
    assert sites == ("fm_loss64/flow_timesteps#0/randn#0", "fm_loss64/randn_like#0")
    for n, (x0, y) in enumerate(_batches(4, F64)):
        p = {k: v for k, v in ts.params.items()}
        ts, r = step(ts, x0, y)
        k = fm_loss64.key_for(n)
        t = torch.sigmoid(ops.randn([4], "f64", key=k, name=sites[0]))
        t = 3 * t / (1 + 2 * t)
        noise = ops.randn(list(x0.shape), "f64", key=k, name=sites[1])
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * noise
        want = F.mse_loss(ref_velo(SMALL64, p, xt, t, y), noise - x0).item()
        assert abs(r.loss - want) < 1e-13 * want, (n, r.loss, want)


def _run_steps(executor, n=4, device="cpu"):
    step = truestar.train_step(fm_loss, optim.AdamW(lr=3e-3), clip=1.0, executor=executor)

    def to(tr):
        return {k: to(v) for k, v in tr.items()} if isinstance(tr, dict) else tr.to(device)
    ts = step.init(to(SMALL.init(seed=5, rules=LIVE)))
    losses = []
    for x0, y in _batches(n):
        ts, r = step(ts, x0.to(device), y.to(device))
        losses.append(r.loss)
    return step, ts, losses


def _same_bits(a, b):
    la, lb = _leaves(a.params), _leaves(b.params)
    return la.keys() == lb.keys() and all(torch.equal(la[k], lb[k]) for k in la)


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (compiled CPU)")
def test_small_flow_transformer_trains_on_the_compiled_cpu_first_call_checked_and_bitwise_across_reruns():
    s1, t1, l1 = _run_steps("cpu")
    v = s1.verification()
    assert v["verified"] and v["programs"] >= 1, v
    s2, t2, l2 = _run_steps("cpu")
    assert l1 == l2 and _same_bits(t1, t2)
    assert all(math.isfinite(x) for x in l1)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_small_flow_transformer_trains_on_cuda_first_call_checked_and_bitwise_across_reruns():
    s1, t1, l1 = _run_steps("cuda", device="cuda")
    v = s1.verification()
    assert v["verified"] and v["programs"] >= 1, v
    s2, t2, l2 = _run_steps("cuda", device="cuda")
    assert l1 == l2 and _same_bits(t1, t2)


# ----------------------------------------------------------------------------- strided writes as kernels


class _Interleave(torch.nn.Module):
    """The interleaved rotary write of Wan 2.1 / 2.2: out[..., 0::2] = a, out[..., 1::2] = b."""

    def forward(self, x, c, s):
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
        return out


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (compiled CPU)")
def test_strided_slice_scatter_compiles_as_kernels_with_no_fallback():
    from truestar import ir
    from truestar.compiler import compile_program
    g = _g(1)
    x, c, s = (torch.randn(2, 5, 3, 8, generator=g, dtype=F64) for _ in range(3))
    c, s = c[..., ::2], s[..., ::2]
    prog = ir.import_module(_Interleave(), (x, c, s))
    assert sum(n.op == "slice_scatter" for n in prog.nodes) == 2
    cp = compile_program(prog, "cpu", "float32")
    out = cp([x.float(), c.float(), s.float()])
    out = out[0] if isinstance(out, (list, tuple)) else out
    assert cp.verified and cp.report.fallbacks == [], cp.report.fallbacks
    want = _Interleave()(x, c, s)
    assert (out.double() - want).abs().max().item() < 1e-5


# ----------------------------------------------------------------------------- the monitored step (fewer kernels)


def _two_steps(executor, device, canonical):
    step = truestar.train_step(fm_loss, optim.AdamW(lr=3e-3), executor=executor, canonical_norm=canonical)

    def to(tr):
        return {k: to(v) for k, v in tr.items()} if isinstance(tr, dict) else tr.to(device)
    ts = step.init(to(SMALL.init(seed=5, rules=LIVE)))
    norms = []
    for x0, y in _batches(3):
        ts, r = step(ts, x0.to(device), y.to(device))
        norms.append(r.grad_norm)
    return step, ts, norms


@pytest.mark.parametrize("executor", ["cpu", "cuda"])
def test_monitored_step_takes_the_bits_of_the_parameter_order_step_with_fewer_kernels(executor):
    """An unclipped single device step computes its norm and non finite flag with train.optim.monitor
    (row values stored by the update kernels, one reduction per row count): the parameters and the
    optimizer state are the same bits as the step that reduces each gradient in parameter order
    (canonical_norm=True), the reported norm agrees to float32 rounding, and on CUDA the step has
    fewer kernels."""
    if executor == "cpu" and not HAVE_NUMBA:
        pytest.skip("needs numba (compiled CPU)")
    if executor == "cuda" and not CUDA:
        pytest.skip("needs CUDA")
    dev = "cuda" if executor == "cuda" else "cpu"
    s_new, t_new, n_new = _two_steps(executor, dev, False)
    s_old, t_old, n_old = _two_steps(executor, dev, True)
    assert _same_bits(t_new, t_old)
    lo, lm = _leaves(t_new.opt), _leaves(t_old.opt)
    assert all(torch.equal(lo[k], lm[k]) for k in lo)
    assert all(abs(a - b) <= 1e-5 * b for a, b in zip(n_new, n_old)), (n_new, n_old)
    assert s_new.verification()["verified"] and s_old.verification()["verified"]
    if executor == "cuda":
        k_new = sum(len(cp.report.kernels) for cp in s_new.executor.programs)
        k_old = sum(len(cp.report.kernels) for cp in s_old.executor.programs)
        assert k_new < k_old, (k_new, k_old)


def test_monitored_step_still_refuses_a_non_finite_batch():
    from truestar.fitting import NonFiniteStep
    step = truestar.train_step(fm_loss, optim.AdamW(lr=3e-3))
    ts = step.init(SMALL.init(seed=5, rules=LIVE))
    x0, y = _batches(1)[0]
    x0 = x0.clone()
    x0[0, 0, 0, 0] = float("nan")
    with pytest.raises(NonFiniteStep):
        step(ts, x0, y)


# ----------------------------------------------------------------------------- parameter free layer norm kept whole


@truestar.native
def ln_free(x: Tensor["B", "T", 24, "f64"], c: Tensor["B", "T", 24, "f64"]) -> Tensor["f64"]:
    return ops.sum(ops.layer_norm(x, [24], None, None, 1e-6) * c)


def _ln_grad_error(rule=None):
    from truestar.ir import grad_rules as GR
    g = _g(11)
    x = torch.randn(3, 5, 24, generator=g, dtype=F64) * 3 + 1
    c = torch.randn(3, 5, 24, generator=g, dtype=F64)
    saved = GR.GRAD_RULES["layer_norm"]
    if rule is not None:
        GR.GRAD_RULES["layer_norm"] = rule
    try:
        f = truestar.native(ln_free.python)      # a fresh function: the rule is read when its gradient is built
        _, got = truestar.grad(f, wrt="x")(x, c)
    finally:
        GR.GRAD_RULES["layer_norm"] = saved
    xt = x.clone().requires_grad_(True)
    (F.layer_norm(xt, [24], eps=1e-6) * c).sum().backward()
    return ((got - xt.grad).abs().max() / xt.grad.abs().max()).item()


def test_whole_layer_norm_gradient_matches_torch_and_a_planted_error_is_caught():
    """The reverse rule of a parameter free layer norm kept whole, against torch.autograd in float64
    (measured about 1e-16); a rule missing the y mean(g y) term (an error the size of a real bug) is far
    over the bar."""
    from truestar.ir import grad_rules as GR
    assert _ln_grad_error() < 1e-12
    good = GR.GRAD_RULES["layer_norm"]

    def planted(e, n, g):
        x = n.inputs[0]
        d = [x.type.rank - 1]

        def fn():
            mu = e.op("mean", x, dims=d, keepdim=True)
            cc = e.op("sub", x, mu)
            s = e.op("sqrt", e.op("add", e.op("mean", e.op("mul", cc, cc), dims=d, keepdim=True),
                                  e.const(n.attrs["eps"], x)))
            return e.op("div", e.op("sub", g, e.op("mean", g, dims=d, keepdim=True)), s)
        return [fn, None, None]
    assert _ln_grad_error(planted) > 1e-3
    assert GR.GRAD_RULES["layer_norm"] is good


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_whole_layer_norm_cuts_the_kernels_of_a_training_step(monkeypatch):
    """The small flow transformer step with its parameter free norms kept whole has fewer kernels than
    with them lowered (the plan dump, no timing); both pass the first call float64 check and are
    bitwise equal across reruns."""
    from truestar.ir import grad_rules as GR

    def kernels():
        s1, t1, _ = _run_steps("cuda", n=2, device="cuda")
        s2, t2, _ = _run_steps("cuda", n=2, device="cuda")
        assert s1.verification()["verified"] and _same_bits(t1, t2)
        return sum(len(cp.report.kernels) for cp in s1.executor.programs)
    whole = kernels()
    monkeypatch.delitem(GR.REVERSE_KEEPS_WHOLE, "layer_norm")
    split = kernels()
    assert whole < split, (whole, split)


class _FreeNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 8).double()
        self.ln = torch.nn.LayerNorm(8, elementwise_affine=False).double()

    def forward(self, x):
        y = self.ln(self.lin(x))
        return (y * y * y).sum() + y.tanh().sum()


def test_hessian_through_a_parameter_free_layer_norm_matches_torch():
    """Forward over reverse through the whole layer norm's backward op (norm_rows_grad lowers to its
    primitive ops for pushforward): refused before the lowering, equal to torch.func.hessian."""
    from truestar import ir
    from truestar.ir.forward import hessian
    torch.manual_seed(0)
    mod = _FreeNorm()
    x = torch.randn(2, 3, 8, dtype=F64)
    prog = ir.import_module(mod, (x,))
    _, h = ir.run(hessian(prog, [prog.inputs[0].name]), x)
    want = torch.func.hessian(mod)(x)
    assert float((h - want).abs().max() / want.abs().max()) < 1e-10
