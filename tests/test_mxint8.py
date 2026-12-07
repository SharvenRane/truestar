"""MXFP4 int8 row path (quant/mxint8.py): rows whose E8M0 block scales span at most 3 binades are
one exact int8 GEMM times a power of two, and every output has the bits of today's exact float64
block path (fp4train.gemm). Exhaustive small cases, large random cases, spans 3 and 4, zero blocks,
the E8M0 extremes, NaN scales, the quantizer's own operands, the training linear and the GPU form."""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from torch import nn

from truestar.quant import fp4train as T
from truestar.quant import mxint8 as X
from truestar.quant.formats import FormatError, e8m0_decode, pow2

F64 = torch.float64
OUT = [torch.float32, torch.bfloat16, torch.float16, torch.float64]
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
RC = T.recipe("mxfp4")


@pytest.fixture(autouse=True)
def _fresh():
    T._SEEN.keys.clear()
    yield


def _op(codes: torch.Tensor, scale_codes: torch.Tensor) -> T.Operand:
    """A hand built MXFP4 operand: element codes [R, K] and E8M0 codes [R, K / 32] (255 is NaN, -1
    marks an all zero block: scale 0, as the quantizer writes it)."""
    bs = e8m0_decode(scale_codes.clamp(min=0))
    bs = torch.where(scale_codes < 0, torch.zeros_like(bs), bs)
    return T.Operand(RC, codes.long(), bs, 1.0, torch.zeros(codes.shape, dtype=F64), False)


def _rand_op(R, K, g, base=127, span=3, p_zero=0.0, p_zero_elem=0.3):
    nb = K // 32
    codes = torch.randint(0, 16, (R, K), generator=g)
    codes = torch.where(torch.rand(R, K, generator=g) < p_zero_elem, torch.zeros_like(codes), codes)
    off = torch.randint(0, span + 1, (R, nb), generator=g)
    sc = (base + off).clamp(0, 254)
    sc = torch.where(torch.rand(R, nb, generator=g) < p_zero, torch.full_like(sc, -1), sc)
    return _op(codes, sc)


def _same(a, b, dt, **kw):
    st = {}
    y = X.gemm_int8_rows(a, b, dt, stats=st, **kw)
    y0 = T.gemm(a, b, dt)
    assert X.bits_differ(y, y0) == 0
    return st


def test_the_span_and_k_limits_are_the_int8_and_int32_headroom():
    assert X.SPAN_MAX == 3 and 12 * 2 ** 3 <= 127 < 12 * 2 ** 4
    assert X.INT_MAX == 96 and X.PROD_MAX == 9216
    assert X.K_CHUNK == 232992 and X.K_CHUNK % 32 == 0
    assert X.K_CHUNK * 9216 < 2 ** 31 <= (X.K_CHUNK + 32) * 9216


def test_exhaustive_two_block_rows_every_code_pair_and_span_0_to_5():
    """Every pair of E2M1 codes in the two blocks of a K 64 row, the second block 0 to 5 binades
    above the first, at three base exponents: 4608 rows a side; all 4608 x 4608 outputs have
    today's bits, and exactly the rows of span <= 3 take the int8 path."""
    rows = []
    spans = []
    for base in (0, 120, 249):
        for c0, c1, d in itertools.product(range(16), range(16), range(6)):
            codes = torch.zeros(64, dtype=torch.long)
            codes[0], codes[32] = c0, c1
            codes[5], codes[40] = 6, 7                      # keep both blocks live (values 4 and 6)
            rows.append((codes, torch.tensor([base, base + d])))
            spans.append(d)
    a = _op(torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows]))
    f = X.row_form(a)
    assert torch.equal(f.span, torch.tensor(spans))
    assert torch.equal(f.ok, torch.tensor(spans) <= 3)
    # the int8 values reproduce the row exactly
    vals = a.dequantize()
    ok = f.ok
    assert torch.equal(f.q[ok].to(F64) * pow2(f.e[ok])[:, None],
                       vals[ok])
    for dt in (torch.float32, torch.float64):
        st = _same(a, a, dt)
        assert st["rows_a_int8"] == int(ok.sum()) == 3 * 256 * 4


@pytest.mark.parametrize("span", [0, 3, 4, 7])
@pytest.mark.parametrize("dt", OUT)
def test_large_random_rows_have_todays_bits(span, dt):
    g = torch.Generator().manual_seed(span * 7 + OUT.index(dt))
    a = _rand_op(96, 4096, g, base=120, span=span, p_zero=0.05)
    b = _rand_op(80, 4096, g, base=130, span=span, p_zero=0.05)
    st = _same(a, b, dt)
    if span <= 3:
        assert st["outputs_int8"] == st["outputs"]
    elif span == 7:
        assert st["outputs_int8"] < st["outputs"] // 10


def test_span_exactly_3_takes_the_int8_path_and_span_4_does_not():
    codes = torch.full((2, 64), 7)                       # value 6 everywhere: 12 * 2^s at the top block
    a = _op(codes, torch.tensor([[100, 103], [100, 104]]))
    f = X.row_form(a)
    assert f.ok.tolist() == [True, False] and f.span.tolist() == [3, 4]
    assert int(f.q[0].abs().max()) == 96
    st = _same(a, a, torch.float32)
    assert st["outputs_int8"] == 1


def test_zero_blocks_and_all_zero_rows():
    g = torch.Generator().manual_seed(3)
    a = _rand_op(40, 1024, g, span=3, p_zero=0.5)
    a.codes[3] = 0
    a.bscale[5] = 0.0                                    # a row with every block scale zero
    a.codes[7, :32] = 0                                  # a live scale on a block of zeros: not counted
    a.bscale[7, 0] = 2.0 ** 120
    b = _rand_op(24, 1024, g, span=3, p_zero=0.5)
    st = _same(a, b, torch.float32)
    assert st["outputs_int8"] == st["outputs"]
    f = X.row_form(a)
    assert f.span[3] == -1 and f.span[5] == -1 and bool(f.ok[3]) and bool(f.ok[5])
    y = X.gemm_int8_rows(a, b, torch.float32)
    assert (y[3] == 0).all() and not torch.signbit(y[3]).any()          # +0.0, as today's path


@pytest.mark.parametrize("dt", OUT)
def test_e8m0_extremes_overflow_and_underflow_as_today(dt):
    g = torch.Generator().manual_seed(11)
    for base in (0, 251):                                # exponents -127 .. -124 and 124 .. 127
        a = _rand_op(32, 512, g, base=base, span=3)
        b = _rand_op(32, 512, g, base=base, span=3)
        st = _same(a, b, dt)
        assert st["outputs_int8"] == st["outputs"]
    a = _rand_op(16, 256, g, base=0, span=3)
    b = _rand_op(16, 256, g, base=251, span=3)
    _same(a, b, dt)


def test_nan_scales_take_todays_path_and_give_its_nan():
    g = torch.Generator().manual_seed(5)
    a = _rand_op(20, 256, g, span=2)
    a.bscale[2, 3] = math.nan                            # E8M0 code 255
    a.bscale[4, 0] = math.nan
    a.codes[4, :32] = 0                                  # NaN scale on a block of zeros: NaN today too
    b = _rand_op(12, 256, g, span=2)
    b.bscale[7, 1] = math.nan
    f = X.row_form(a)
    assert not f.ok[2] and not f.ok[4] and int(f.ok.sum()) == 18
    for dt in OUT:
        st = _same(a, b, dt)
        assert st["outputs_int8"] == 18 * 11
    y = X.gemm_int8_rows(a, b, torch.float32)
    assert torch.isnan(y[2]).all() and torch.isnan(y[4]).all() and torch.isnan(y[:, 7]).all()


def test_scales_that_are_not_e8m0_take_todays_path():
    g = torch.Generator().manual_seed(6)
    a = _rand_op(8, 128, g, span=1)
    a.bscale[0, 0] = 3.0                                 # not a power of two
    a.bscale[1, 1] = math.inf
    a.bscale[2, 2] = -1.0
    a.bscale[3, 0] = 2.0 ** -130                         # below the E8M0 range
    assert X.row_form(a).ok.tolist() == [False] * 4 + [True] * 4
    _same(a, a, torch.float64)


def test_the_quantizer_refuses_nan_input_before_the_int8_path():
    x = torch.randn(4, 64)
    x[1, 3] = math.nan
    with pytest.raises(FormatError):
        T.quantize(x, "mxfp4")


def test_the_k_chunks_add_exactly_in_int64():
    g = torch.Generator().manual_seed(9)
    a = _rand_op(16, 2048, g, span=3, p_zero_elem=0.0)
    b = _rand_op(16, 2048, g, span=3, p_zero_elem=0.0)
    y1 = X.gemm_int8_rows(a, b, F64, k_chunk=96)
    assert X.bits_differ(y1, T.gemm(a, b, F64)) == 0
    with pytest.raises(FormatError):
        X.gemm_int8_rows(a, b, F64, k_chunk=X.K_CHUNK + 1)


def test_int32_headroom_at_the_largest_chunk():
    """The largest int32 sum a row pair can reach at K = K_CHUNK: +6 against -6 everywhere, the
    first block at exponent 0 and the others at 3, so every product but 32 is -96 * 96: the sum
    -(9216 (K - 32) + 144 * 32) = -2146963968 stays inside int32 and has today's bits."""
    K = X.K_CHUNK
    ca = torch.full((2, K), 7)                           # +6
    cb = torch.full((2, K), 15)                          # -6
    sc = torch.full((K // 32,), 130)
    sc[0] = 127
    a = _op(ca, sc.repeat(2, 1))
    b = _op(cb, sc.repeat(2, 1))
    I = X.int_dot(X.row_form(a).q, X.row_form(b).q)
    assert int(I[0, 0]) == -(9216 * (K - 32) + 144 * 32) > -2 ** 31
    st = _same(a, b, F64)
    assert st["outputs_int8"] == 4


def test_errors_name_the_recipe():
    x = torch.randn(32, 64)
    nv = T.quantize(x, "nvfp4")
    with pytest.raises(FormatError, match="MXFP4"):
        X.gemm_int8_rows(nv, nv)
    with pytest.raises(FormatError, match="mxfp4"):
        T.FP4TrainLinear(nn.Linear(64, 32), "nvfp4", mx_int8=True)


def _data(kind, shape, g):
    if kind == "normal":
        return torch.randn(*shape, generator=g)
    if kind == "laplace":
        u = torch.rand(*shape, generator=g) - 0.5
        return -torch.sign(u) * torch.log1p(-2 * u.abs())
    if kind == "t4":
        torch.manual_seed(int(torch.randint(0, 2 ** 30, (1,), generator=g)))
        return torch.distributions.StudentT(4.0).sample(shape)
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["normal", "laplace", "t4"])
def test_operands_of_the_repo_quantizer_have_todays_bits(kind):
    g = torch.Generator().manual_seed(21)
    x = _data(kind, (128, 1024), g)
    w = _data(kind, (96, 1024), g)
    xq = T.quantize(x, "mxfp4")
    wq = T.quantize(w, "mxfp4", tile=True)
    gq = T.quantize(x, "mxfp4", stochastic=True, key=3, site="t", step=1)
    for a, b in ((xq, wq), (gq, wq), (gq, xq)):
        for dt in (torch.float32, torch.bfloat16):
            st = _same(a, b, dt)
            if kind == "normal":
                assert st["outputs_int8"] > 0.5 * st["outputs"]


def _train(mx_int8, steps=3, fmt="mxfp4", M=64, k=128, n=64):
    torch.manual_seed(0)
    lin = nn.Linear(k, n)
    m = T.FP4TrainLinear(lin, fmt, seed=4, mx_int8=mx_int8)
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    outs = []
    for s in range(steps):
        x = torch.randn(M, k, generator=torch.Generator().manual_seed(s)).requires_grad_(True)
        y = m(x)
        (y ** 2).mean().backward()
        outs += [y.detach().clone(), x.grad.clone(), m.weight.grad.clone()]
        opt.step()
        opt.zero_grad()
    return m, outs


def test_the_training_linear_with_mx_int8_has_the_default_bits():
    m0, ref = _train(False)
    T._SEEN.keys.clear()
    m1, got = _train(True)
    assert all(X.bits_differ(a, b) == 0 for a, b in zip(ref, got))
    assert torch.equal(m0.weight, m1.weight)
    assert not m0.mx_int8 and m0.int8_stats == {}
    assert set(m1.int8_stats) == {"forward y = x W^T", "input gradient dX = dY W", "weight gradient dW = dY^T X"}
    assert all(s["outputs_int8"] > 0 for s in m1.int8_stats.values())


def test_a_wrong_int8_row_form_is_refused_on_the_first_step(monkeypatch):
    real = X.row_form

    def off_by_one(op):
        f = real(op)
        f.e = f.e + 1                                   # every int8 row read one binade high
        return f

    monkeypatch.setattr(X, "row_form", off_by_one)
    with pytest.raises(T.FP4TrainCheckError, match="int8 row path"):
        _train(True, steps=1)


@cuda
def test_cuda_triton_int8_rows_have_the_cpu_bits():
    g = torch.Generator().manual_seed(1)
    for span in (2, 3, 4):
        a = _rand_op(130, 4096, g, base=120, span=span, p_zero=0.05)
        b = _rand_op(70, 4096, g, base=126, span=span, p_zero=0.05)
        for dt in OUT:
            y_cpu = X.gemm_int8_rows(a, b, dt)
            ac = T.Operand(RC, a.codes.cuda(), a.bscale.cuda(), 1.0, a.src.cuda(), False)
            bc = T.Operand(RC, b.codes.cuda(), b.bscale.cuda(), 1.0, b.src.cuda(), False)
            st = {}
            y = X.gemm_int8_rows(ac, bc, dt, stats=st)
            assert st["engine"] == "triton"
            assert X.bits_differ(y.cpu(), y_cpu) == 0
            assert X.bits_differ(y, T.gemm(ac, bc, dt)) == 0
            y2 = X.gemm_int8_rows(ac, bc, dt, k_chunk=1024)
            assert X.bits_differ(y2, y) == 0


@cuda
def test_cuda_training_linear_with_mx_int8_has_the_cpu_bits():
    _, ref = _train(False)
    T._SEEN.keys.clear()
    torch.manual_seed(0)
    lin = nn.Linear(128, 64)
    m = T.FP4TrainLinear(lin, "mxfp4", seed=4, mx_int8=True).cuda()
    x = torch.randn(64, 128, generator=torch.Generator().manual_seed(0)).cuda().requires_grad_(True)
    y = m(x)
    (y ** 2).mean().backward()
    assert X.bits_differ(y.cpu(), ref[0]) == 0
    assert X.bits_differ(x.grad.cpu(), ref[1]) == 0
    assert X.bits_differ(m.weight.grad.cpu(), ref[2]) == 0
