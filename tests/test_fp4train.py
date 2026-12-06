"""FP4 training linear (quant/fp4train.py): first step checks of all three GEMMs against float64,
planted errors at about 10x the measured rounding refused by the derived bar, the 2D weight and
Hadamard claims, keyed stochastic rounding, determinism (CPU, and CPU against CUDA)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from truestar.quant import fp4train as T

F64 = torch.float64
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
FMTS = ["nvfp4", "mxfp4", "fp8e"]
GEMMS = ["forward y = x W^T", "input gradient dX = dY W", "weight gradient dW = dY^T X"]


@pytest.fixture(autouse=True)
def _fresh():
    T._SEEN.keys.clear()
    yield


def _layer(fmt, n=64, k=128, seed=0, **kw):
    torch.manual_seed(seed)
    lin = nn.Linear(k, n)
    return lin, T.FP4TrainLinear(lin, fmt, seed=seed + 11, **kw)


def _step(m, M=96, k=128, dt=torch.float32, seed=0, heavy=False):
    g = torch.Generator().manual_seed(seed + 100)
    if heavy:
        x = torch.distributions.StudentT(2.0).sample((M, k))
    else:
        x = torch.randn(M, k, generator=g)
    x = x.to(dt).requires_grad_(True)
    y = m(x)
    (y.float() ** 2).mean().backward()
    return x


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("M,heavy", [(96, False), (200, True)])
def test_first_step_checks_all_three_gemms(fmt, dt, M, heavy):
    _, m = _layer(fmt)
    x = _step(m, M, dt=dt, heavy=heavy)
    st = m.last_check
    assert set(GEMMS) <= set(st) and st["transpose_mismatches"] == 0
    for g in GEMMS:
        assert st[g]["kernel_ratio"] <= 1 and 0 < st[g]["format_ratio"] <= 1, (g, st[g])
        assert st[g]["worst_ratio"] <= st[g]["format_ratio"] * 1.0001     # worst case is the wider bound
    assert torch.isfinite(x.grad).all() and torch.isfinite(m.weight.grad).all()


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_the_bar_holds_over_many_shapes_and_seeds(fmt):
    """No false alarm: 12 independent first steps (shapes, seeds, heavy tails) all inside the bar;
    the largest ratio is recorded for docs/FP4_TRAINING.md."""
    worst = 0.0
    for s in range(12):
        n, k = [(64, 64), (96, 128), (128, 64)][s % 3]
        T._SEEN.keys.clear()
        _, m = _layer(fmt, n, k, seed=s)
        _step(m, M=64 + 16 * s, k=k, seed=s, heavy=s % 2 == 1)
        worst = max(worst, max(m.last_check[g]["format_ratio"] for g in GEMMS))
    assert worst <= 1


def _measured(fmt, which):
    _, m = _layer(fmt)
    _step(m)
    return m.last_check[which]["format_ratio"]


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("which,call", [(GEMMS[0], 0), (GEMMS[1], 2), (GEMMS[2], 3)])
def test_a_quantizer_error_at_10x_the_measured_rounding_is_refused(monkeypatch, fmt, which, call):
    """The operand one GEMM reads carries 10x the format's own rounding error (its source moved by
    9x its rounding before quantizing, the source on record unchanged): the element bar refuses it,
    naming that GEMM, while the clean step passes with the ratio measured here."""
    clean = _measured(fmt, which)
    assert clean <= 1
    T._SEEN.keys.clear()
    real = T.quantize
    n = {"i": 0}

    def planted(x, rc, *a, **kw):
        hit = n["i"] == call
        n["i"] += 1
        op = real(x, rc, *a, **kw)
        if not hit:
            return op
        x32 = x.detach().to(torch.float32)
        moved = (x32.to(F64) + 9 * (op.dequantize() - x32.to(F64))).to(torch.float32)
        bad = real(moved, rc, *a, **kw)
        bad.src = op.src
        return bad

    monkeypatch.setattr(T, "quantize", planted)
    _, m = _layer(fmt)
    with pytest.raises(T.FP4TrainCheckError) as e:
        _step(m)
    assert e.value.bar == "element bar" and e.value.gemm == which and e.value.ratio > 1


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("K", [256, 4096])
def test_a_10x_quantizer_error_is_refused_at_large_k(monkeypatch, fmt, K):
    """The element bar does not grow with K: a forward activation operand carrying 10x its rounding
    is refused at K 4096 as at K 256."""
    real = T.quantize
    n = {"i": 0}

    def planted(x, rc, *a, **kw):
        hit = n["i"] == 0
        n["i"] += 1
        op = real(x, rc, *a, **kw)
        if not hit:
            return op
        x32 = x.detach().to(torch.float32)
        bad = real((x32.to(F64) + 9 * (op.dequantize() - x32.to(F64))).to(torch.float32), rc, *a, **kw)
        bad.src = op.src
        return bad

    monkeypatch.setattr(T, "quantize", planted)
    _, m = _layer(fmt, 32, K)
    with pytest.raises(T.FP4TrainCheckError) as e:
        _step(m, M=32, k=K)
    assert e.value.bar == "element bar" and e.value.gemm == GEMMS[0]


def _aligned_layer(fmt, K, M=16, N=32):
    G = T.recipe(fmt).block
    g = torch.Generator().manual_seed(K)
    lin = nn.Linear(K, N, bias=False)
    with torch.no_grad():
        lin.weight.copy_(0.5 + 0.5 * torch.rand(N, K, generator=g))
    amax = 0.5 + torch.rand(M, K // G, 1, generator=g)
    x = (amax * 0.375).expand(M, K // G, G).clone()
    x[:, :, 0] = amax[:, :, 0]
    return lin, x.reshape(M, K)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("K", [256, 1024, 4096, 16384])
def test_aligned_nearest_rounding_of_a_repeated_value_passes_at_every_k(fmt, K):
    """Review 03 H1: every block of x holds its max once and 0.375 of it in every other place
    (quotient 2.25, rounds to 2 every time), W positive in [0.5, 1): the nearest rounding errors all
    line up and grow as K. A correct step must pass; before the fix the square root term refused it
    from K 4096 (nvfp4 ratio 1.26)."""
    lin, x = _aligned_layer(fmt, K)
    m = T.FP4TrainLinear(lin, fmt, seed=1)
    x = x.requires_grad_(True)
    m(x).sum().backward()
    st = m.last_check
    assert all(st[n]["format_ratio"] <= 1 and st[n]["element_ratio"] <= 1 for n in GEMMS), st


def _round_away(x, t, key, site="sround", step=0, scale_exp=None, backend="auto"):
    """A broken gradient rounding: always the larger magnitude neighbour (biased)."""
    from truestar.quant import sround
    tg = sround.target(t)
    q = x.to(F64) if scale_exp is None else x.to(F64) / torch.pow(2.0, scale_exp.to(F64))
    half = 1 << (tg.codec.bits - 1)
    mags = tg.codec.table(q.device)[:half]
    mags = mags[torch.isfinite(mags)]
    c = torch.searchsorted(mags, q.abs().contiguous()).clamp(max=mags.numel() - 1)
    return c + ((q < 0) & (c != 0)).long() * half


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_biased_gradient_rounding_is_refused_by_the_format_bar(monkeypatch, fmt):
    """Gradient codes that always round away from zero stay within one step per element (the
    element bar passes) but their errors line up: with positive gradients and a positive weight the
    input gradient is off by about N w / 2 against Hoeffding's sqrt(N); the format bar refuses it,
    and the keyed rule on the same data passes."""
    g = torch.Generator().manual_seed(3)
    N, K = 1024, 64
    lin = nn.Linear(K, N, bias=False)
    with torch.no_grad():
        # weights exactly on the grid of both formats (0.5 and 1.0, every tile holding a 1.0), so
        # the weight operand adds no rounding and the gradient's error is all the bar sees
        wv = torch.where(torch.rand(N, K, generator=g) < 0.5, 0.5, 1.0)
        wv[:, ::16] = 1.0
        lin.weight.copy_(wv)
    x = torch.rand(32, K, generator=g)
    # gradients in [0.5, 0.75): no block saturates under either scale rule
    c = 0.5 + 0.25 * torch.rand(32, N, generator=g)
    m = T.FP4TrainLinear(lin, fmt, seed=1)
    (m(x.clone().requires_grad_(True)) * c).sum().backward()
    assert m.last_check[GEMMS[1]]["format_ratio"] <= 1
    T._SEEN.keys.clear()
    monkeypatch.setattr(T.sround, "round_codes", _round_away)
    m2 = T.FP4TrainLinear(lin, fmt, seed=1)
    with pytest.raises(T.FP4TrainCheckError) as e:
        (m2(x.clone().requires_grad_(True)) * c).sum().backward()
    assert e.value.bar == "format bar" and e.value.gemm == GEMMS[1]


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_a_block_scale_read_from_the_neighbouring_block_is_refused(monkeypatch, fmt):
    real = T.quantize

    def shifted(x, rc, *a, **kw):
        op = real(x, rc, *a, **kw)
        if not kw.get("tile"):
            op.bscale = torch.roll(op.bscale, 1, dims=1)
        return op

    monkeypatch.setattr(T, "quantize", shifted)
    _, m = _layer(fmt)
    with pytest.raises(T.FP4TrainCheckError) as e:
        _step(m)
    assert e.value.bar == "element bar"


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("call,which", [(0, GEMMS[0]), (1, GEMMS[1]), (2, GEMMS[2])])
def test_a_gemm_off_by_4_output_roundings_is_refused_by_the_kernel_bar(monkeypatch, fmt, call, which):
    """bfloat16 outputs off by 2^-6 relative (4 roundings of 2^-8): the kernel bar names the GEMM."""
    real = T.gemm
    n = {"i": 0}

    def planted(a, b, out_dtype=torch.float32):
        y = real(a, b, out_dtype)
        hit = n["i"] == call
        n["i"] += 1
        return (y.to(F64) * (1 + 2.0 ** -6)).to(out_dtype) if hit else y

    monkeypatch.setattr(T, "gemm", planted)
    _, m = _layer(fmt)
    if call == 2:
        # the weight gradient GEMM returns float64; its planted error is 2^-6 too
        pass
    with pytest.raises(T.FP4TrainCheckError) as e:
        _step(m, dt=torch.bfloat16)
    assert e.value.bar == "kernel bar" and e.value.gemm == which


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_gradient_codes_that_are_not_the_keyed_rounding_are_refused(monkeypatch, fmt):
    """A gradient quantizer that rounds to nearest instead of the keyed stochastic rule."""
    from truestar.quant import sround

    def nearest(x, t, key, site="sround", step=0, scale_exp=None, backend="auto"):
        tg = sround.target(t)
        q = x.to(F64) if scale_exp is None else x.to(F64) / torch.pow(2.0, scale_exp.to(F64))
        return tg.codec.encode(q)

    monkeypatch.setattr(T.sround, "round_codes", nearest)
    _, m = _layer(fmt)
    with pytest.raises(T.FP4TrainCheckError) as e:
        _step(m)
    assert e.value.bar == "quantizer"


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_2d_weight_tiles_give_both_passes_the_same_weight(fmt):
    """Claim: G x G weight tiles make the input gradient read the forward's weight (0 values
    differ); 1 x G blocks requantize W^T along N and the two passes disagree."""
    def varied(lin):
        # rows and columns of different magnitudes (a trained weight), so block scales differ
        g = torch.Generator().manual_seed(5)
        n, k = lin.weight.shape
        with torch.no_grad():
            lin.weight.copy_(torch.randn(n, k, generator=g) * torch.exp(torch.randn(n, 1, generator=g))
                             * torch.exp(torch.randn(1, k, generator=g)) * 0.05)

    l2, m2 = _layer(fmt, w2d=True)
    varied(l2)
    _step(m2)
    T._SEEN.keys.clear()
    l1, m1 = _layer(fmt, w2d=False)
    varied(l1)
    _step(m1)
    assert m2.last_check["transpose_mismatches"] == 0
    assert m1.last_check["transpose_mismatches"] > 100


def test_a_transposed_weight_that_differs_from_the_forward_is_refused(monkeypatch):
    real = T.Operand.transpose_tiles

    def requant(self):
        return T.quantize(self.src.t().contiguous().to(torch.float32), self.rc)

    monkeypatch.setattr(T.Operand, "transpose_tiles", requant)
    _, m = _layer("nvfp4")
    with pytest.raises(T.FP4TrainCheckError) as e:
        _step(m)
    assert e.value.bar == "weight transpose"
    monkeypatch.setattr(T.Operand, "transpose_tiles", real)


def test_the_hadamard_rotation_is_exact_and_keyed():
    s = T.hadamard_signs(7)
    assert s.abs().eq(1).all() and not torch.equal(s, T.hadamard_signs(8))
    assert torch.equal(s, T.hadamard_signs(7))
    g = torch.Generator().manual_seed(0)
    a = torch.randint(-50, 50, (8, 64), generator=g).float()
    b = torch.randint(-50, 50, (5, 64), generator=g).float()
    ra, rb = T.rotate(a, s), T.rotate(b, s)
    assert torch.equal(ra.to(F64) @ rb.to(F64).t(), 16 * (a.to(F64) @ b.to(F64).t()))
    # H16 D column by column: the rotation of a unit vector is a signed Hadamard column
    e = torch.eye(16)
    H = T.rotate(e, torch.ones(16, dtype=F64))
    assert torch.equal(H.to(F64) @ H.to(F64).t(), 16 * torch.eye(16, dtype=F64))


def test_the_hadamard_rotation_lowers_mxfp4_weight_gradient_error_on_heavy_tails():
    """Measured claim (docs/FP4_TRAINING.md): Student t (2 dof) operands, 6 seeds, MXFP4 weight
    gradient relative error with the rotation below that without it (0.199 vs 0.227 on 11-30)."""
    def err(H, seed):
        torch.manual_seed(seed)
        lin = nn.Linear(64, 64)
        m = T.FP4TrainLinear(lin, "mxfp4", seed=seed, hadamard=H, verify=False)
        x = torch.distributions.StudentT(2.0).sample((256, 64))
        gy = torch.distributions.StudentT(2.0).sample((256, 64))
        m(x).backward(gy)
        ref = gy.to(F64).t() @ x.to(F64)
        return float((lin.weight.grad.to(F64) - ref).norm() / ref.norm())

    off = sum(err(0, s) for s in range(6))
    on = sum(err(16, s) for s in range(6))
    assert on < 0.95 * off


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_keyed_stochastic_rounding_of_gradients_is_unbiased(fmt):
    """The mean of 256 keyed draws is 10x closer to the gradient than round to nearest, and the
    summed error (bias) far smaller."""
    torch.manual_seed(1)
    g = torch.randn(32, 64)
    g64 = g.to(F64)
    rn = T.quantize(g, fmt).dequantize()
    acc = torch.zeros_like(rn)
    for st in range(256):
        acc += T.quantize(g, fmt, stochastic=True, key=5, site="t", step=st).dequantize()
    sr = acc / 256
    assert float((sr - g64).abs().mean()) < 0.2 * float((rn - g64).abs().mean())
    assert abs(float((sr - g64).sum())) < 0.25 * abs(float((rn - g64).sum()))


def test_steps_are_bitwise_reproducible_and_draws_change_per_step():
    def run():
        _, m = _layer("nvfp4", seed=3)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        grads = []
        for i in range(3):
            T._SEEN.keys.clear()
            _step(m, seed=i)
            grads.append(m.weight.grad.clone())
            opt.step()
            opt.zero_grad()
        return m.weight.detach().clone(), grads

    w1, g1 = run()
    w2, g2 = run()
    assert torch.equal(w1, w2) and all(torch.equal(a, b) for a, b in zip(g1, g2))
    a = T.quantize(torch.randn(16, 64), "nvfp4", stochastic=True, key=1, site="s", step=0).codes
    torch.manual_seed(0)
    x = torch.randn(16, 64)
    c0 = T.quantize(x, "nvfp4", stochastic=True, key=1, site="s", step=0).codes
    c1 = T.quantize(x, "nvfp4", stochastic=True, key=1, site="s", step=1).codes
    assert not torch.equal(c0, c1) and a.shape == c0.shape


def test_a_resumed_run_is_bitwise_equal_to_an_uninterrupted_one():
    """Review 03 M1: the keyed rounding step is in state_dict, so 3 steps, save, load into a fresh
    model and optimizer, 3 more steps: the same bits as 6 steps straight."""
    import io

    def make():
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        T.convert(net, "nvfp4", keep=(), seed=5, verify=False)
        return net, torch.optim.AdamW(net.parameters(), lr=1e-2)

    def steps(net, opt, lo, hi):
        for s in range(lo, hi):
            x = torch.randn(48, 64, generator=torch.Generator().manual_seed(s))
            loss = (net(x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    a, oa = make()
    steps(a, oa, 0, 6)
    b, ob = make()
    steps(b, ob, 0, 3)
    assert int(b.state_dict()["0.sr_step"]) == 3
    buf = io.BytesIO()
    torch.save({"m": b.state_dict(), "o": ob.state_dict()}, buf)
    buf.seek(0)
    ck = torch.load(buf)
    c, oc = make()
    c.load_state_dict(ck["m"])
    oc.load_state_dict(ck["o"])
    assert c[0].step == 3
    steps(c, oc, 3, 6)
    for p, q in zip(a.parameters(), c.parameters()):
        assert torch.equal(p, q)


def test_the_first_step_check_is_keyed_by_device():
    _, m = _layer("nvfp4")
    _step(m)
    assert {key[3] for key in T._SEEN.keys} == {"cpu"}


def test_shapes_outside_the_block_are_refused_and_convert_keeps_them():
    with pytest.raises(T.FormatError):
        T.FP4TrainLinear(nn.Linear(40, 64), "mxfp4")
    net = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 10))
    T.convert(net, "nvfp4")
    assert isinstance(net[0], T.FP4TrainLinear) and isinstance(net[2], nn.Linear)


@cuda
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_cuda_matches_the_cpu_bit_for_bit(fmt):
    """The FP4 formats compute exactly up to one final rounding: the same bits on CUDA and the CPU,
    and the first step checks pass on CUDA (keyed SR codes from the Triton kernel)."""
    outs = {}
    T._SEEN.keys.clear()
    for dev in ("cpu", "cuda"):
        # no clearing between devices: the first step check is keyed by device (review 03 M2)
        torch.manual_seed(0)
        lin = nn.Linear(128, 64).to(dev)
        m = T.FP4TrainLinear(lin, fmt, seed=4)
        g = torch.Generator().manual_seed(9)
        x = torch.randn(200, 128, generator=g).to(dev).requires_grad_(True)
        y = m(x)
        (y.float() ** 2).mean().backward()
        outs[dev] = (y.detach().cpu(), x.grad.cpu(), lin.weight.grad.cpu())
        assert all(m.last_check[k]["format_ratio"] <= 1 for k in GEMMS)
        assert any(key[3] == dev for key in T._SEEN.keys)
    for a, b in zip(outs["cpu"], outs["cuda"]):
        assert torch.equal(a, b)


KS = [128, 256, 1024, 4096, 16384]


def _varied_x(M, K, G, seed):
    """Normal values with block magnitudes spread over about two binades, so neighbouring block
    scales differ."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(M, K, generator=g)
            * torch.exp(torch.randn(M, K // G, 1, generator=g)).expand(M, K // G, G).reshape(M, K))


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("K", KS)
@pytest.mark.parametrize("plant", ["10x rounding", "neighbour block scale"])
def test_planted_quantizer_errors_are_refused_at_every_k(monkeypatch, fmt, K, plant):
    """project decision condition for the looser rigorous format bar (11-30): at K 128 to 16384, for every
    recipe, the forward activation operand carrying 10x its own rounding, or reading each block's
    scale from its neighbour, is refused on the first step (by the element bar, which does not grow
    with K). Fail before at d16f325d: there the 10x plant passed at K 4096."""
    G = T.recipe(fmt).block
    real = T.quantize
    n = {"i": 0}

    def planted(x, rc, *a, **kw):
        hit = n["i"] == 0
        n["i"] += 1
        op = real(x, rc, *a, **kw)
        if not hit:
            return op
        if plant == "10x rounding":
            x32 = x.detach().to(torch.float32)
            bad = real((x32.to(F64) + 9 * (op.dequantize() - x32.to(F64))).to(torch.float32), rc, *a, **kw)
            bad.src = op.src
            return bad
        op.bscale = torch.roll(op.bscale, 1, dims=1)
        return op

    monkeypatch.setattr(T, "quantize", planted)
    torch.manual_seed(K)
    m = T.FP4TrainLinear(nn.Linear(K, 32), fmt, seed=2)
    x = _varied_x(16, K, G, K).requires_grad_(True)
    with pytest.raises(T.FP4TrainCheckError) as e:
        m(x).sum().backward()
    assert e.value.gemm == GEMMS[0] and e.value.ratio > 1


def test_the_bar_against_the_measured_ratio_at_every_k():
    """docs/FP4_TRAINING.md table: the format bar ratio (error / bar) of a clean first step, random
    normal data, M 64, N 64, for each recipe and K; every one at most 1. Printed with -s."""
    rows = []
    for fmt in FMTS:
        for K in KS:
            T._SEEN.keys.clear()
            torch.manual_seed(K)
            m = T.FP4TrainLinear(nn.Linear(K, 64), fmt, seed=3)
            x = torch.randn(64, K, generator=torch.Generator().manual_seed(K)).requires_grad_(True)
            (m(x) ** 2).mean().backward()
            st = m.last_check
            rows.append((fmt, K, [st[g]["format_ratio"] for g in GEMMS], [st[g]["worst_ratio"] for g in GEMMS]))
    print("\nfp4train bar table: recipe K | format ratio fwd dgrad wgrad | worst case ratio fwd dgrad wgrad")
    for fmt, K, fr, wr in rows:
        print(f"{fmt:6s} {K:6d} | " + " ".join(f"{v:.3f}" for v in fr) + " | " + " ".join(f"{v:.3f}" for v in wr))
    assert all(v <= 1 for _, _, fr, _ in rows for v in fr)
