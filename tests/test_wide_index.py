"""Tensors past 2**31 elements.

Triton types an integer argument int32 when its value fits, and program indices and tl.arange are
int32, so before the wide form an element offset of an ordinary tile or contraction kernel wrapped
past 2**31 - 1 (Lumen refuses those launches and hands them to Triton, so Triton has to be right).
A launch whose tensors reach that far now runs triton_backend.widen's form of the same program:
int64 strides and program indices, the same values, tiles and sums, so the same bits.

CPU tests check the rule (which launches widen, and that the wide source is the narrow one with
only the address arithmetic widened). CUDA tests run real 4 GiB half tensors (2**31 + a row
elements) and compare the far rows bit for bit with the same program on a small copy of them; they
need about 9 GB free on the GPU and run alone (GPULOCK_EXCLUSIVE=1).
"""

import os
import re
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_wide_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as KC  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

BIG = 1 << 31


# ----------------------------------------------------------------------------- kernels


def _row_sum(tag):
    x = kir.buffer("x", (K.sym("M"), K.sym("C")), "float16")
    m, c = K.axis("m", K.sym("M")), K.axis("c", K.sym("C"))
    return kir.kernel(f"wide_rows_{tag}", [kir.output("y", (m,), kir.reduce_sum(c, x[m, c]), "float32")])


def _col_sum(tag):
    x = kir.buffer("x", (K.sym("M"), K.sym("C")), "float16")
    m, c = K.axis("m", K.sym("M")), K.axis("c", K.sym("C"))
    return kir.kernel(f"wide_cols_{tag}", [kir.output("y", (c,), kir.reduce_sum(m, x[m, c]), "float32")])


def _pointwise(tag):
    x = kir.buffer("x", (K.sym("M"), K.sym("C")), "float16")
    m, c = K.axis("m", K.sym("M")), K.axis("c", K.sym("C"))
    return kir.kernel(f"wide_pw_{tag}", [kir.output("y", (m, c), x[m, c] * 2.0 + 1.0, "float16")])


def _linear(tag, n=16, k=2048):
    x, w = kir.buffer("x", (K.sym("M"), k), "float16"), kir.buffer("w", (n, k), "float16")
    m_, n_, k_ = K.axis("m", K.sym("M")), K.axis("n", n), K.axis("k", k)
    return kir.kernel(f"wide_lin_{tag}_{n}_{k}",
                      [kir.output("y", (m_, n_), kir.reduce_sum(k_, x[m_, k_] * w[n_, k_]), "float32")])


def _attention(tag):
    q, kk, v = (kir.buffer(n, (K.sym("T"), 64), "float16") for n in ("q", "k", "v"))
    i, j, e, d = K.axis("i", K.sym("T")), K.axis("j", K.sym("T")), K.axis("e", 64), K.axis("d", 64)
    s = kir.reduce_sum(e, q[i, e] * kk[j, e])
    o = kir.reduce_sum(j, K.softmax_weight(s, over=j) * v[j, d])
    return kir.kernel(f"wide_att_{tag}", [kir.output("o", (i, d), o, "float32")])


def _conv(tag):
    N, C, O, H, W = K.sym("N"), 5, 7, 9, 8
    x, w = K.buffer("x", (N, C, H, W)), K.buffer("w", (O, C, 3, 2))
    n, o, i, j = K.axis("n", N), K.axis("o", O), K.axis("i", 9), K.axis("j", 7)
    c, u, v = K.axis("c", C), K.axis("u", 3), K.axis("v", 2)
    xl = K.Load(x, (n, c, K.strided([(i, 1), (u, 1)], -1), K.strided([(j, 1), (v, 1)], 0)), pad=0.0)
    e = K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v])))
    return K.kernel(f"wide_conv_{tag}", [K.output("y", (n, o, i, j), e)])


# ----------------------------------------------------------------------------- the rule (CPU)


def test_extent_counts_the_reach_of_a_view():
    assert tb.extent((4, 5), (5, 1)) == 20
    assert tb.extent((5, 4), (1, 5)) == 20                  # a transposed view reaches as far
    assert tb.extent((3, 0, 7), (0, 7, 1)) == 0
    assert tb.extent((65537, 8), (32768, 1)) == 65536 * 32768 + 8   # a column slice of a big tensor
    assert tb.extent((7, 3), (0, 1)) == 3                   # an expanded (broadcast) dim reaches nothing
    assert tb.extent((), ()) == 1


def test_wide_threshold_leaves_room_for_a_block_past_the_size():
    assert tb.WIDE_ELEMS <= BIG - (1 << 20)
    assert not tb.needs_wide([tb.WIDE_ELEMS - 1, 0, 5])
    assert tb.needs_wide([3, tb.WIDE_ELEMS])
    assert tb.needs_wide([BIG + 7])


def test_launch_widens_on_input_or_output_reach():
    x = torch.empty((65537, 32768), dtype=torch.float16, device="meta")
    small_out = [("y", "o0", (65537,), "float32")]
    assert KC._wide_launch({"x": x}, small_out)
    assert KC._wide_launch({"x": x.t()}, small_out)
    assert not KC._wide_launch({"x": x[-3:]}, [("y", "o0", (3,), "float32")])   # its own first element
    assert KC._wide_launch({"x": x[:, :8]}, [("y", "o0", (65537,), "float32")])  # strides reach far
    assert not KC._wide_launch({"x": x[:4]}, [("y", "o0", (4,), "float32")])
    big_out = [("y", "o0", (BIG // 1024 + 1, 1024), "float16")]
    assert KC._wide_launch({"x": torch.empty((4, 4), device="meta")}, big_out)


KERNELS = {"rows": _row_sum, "cols": _col_sum, "pointwise": _pointwise, "linear": _linear,
           "attention": _attention, "conv": _conv}


@pytest.mark.parametrize("kind", sorted(KERNELS))
@pytest.mark.parametrize("opts", [{}, {"deterministic": True}, {"allow_tf32": True}])
def test_wide_source_is_the_narrow_program_with_64_bit_addresses(kind, opts):
    ck = kir.canonicalize(KERNELS[kind]("src"))[0]
    narrow, p = tb.generate(ck, dict(opts))
    wide, pw = tb.generate(ck, dict(opts, idx64=True))
    assert wide != narrow and wide == tb.widen(narrow)
    assert getattr(pw, "wide", False) and not getattr(p, "wide", False)
    assert re.findall(r"^def kern\w*\((.*)\):$", wide, re.M) == re.findall(r"^def kern\w*\((.*)\):$", narrow, re.M)
    # every index source is int64: program indices, aranges, unrolled terms' indices
    assert not re.search(r"tl\.program_id\(\d\)(?!\.to\(tl\.int64\))", wide)
    assert not re.search(r"tl\.arange\([^)]*\)(?!\.to\(tl\.int64\))", wide)
    assert "tl.full((1, 1), 0, tl.int32)" not in wide
    # nothing else moved: undo the rewrites and the narrow text comes back
    if ".to(tl.int64)" not in narrow:
        undone = re.sub(r"tl\.full\(\(1, 1\), (\d+), tl\.int64\)", r"tl.full((1, 1), \1, tl.int32)",
                        wide.replace(".to(tl.int64)", ""))
        assert undone == narrow


def test_wide_form_is_its_own_cache_key():
    ck = kir.canonicalize(_row_sum("key"))[0]
    assert KC._key_text(ck, "triton", {}) != KC._key_text(ck, "triton", {"idx64": True})
    assert int(KC.CODEGEN_VERSION) >= 24


# ----------------------------------------------------------------------------- the bits (CUDA)


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


def _small_inputs(kind, dtype):
    g = torch.Generator(device="cuda").manual_seed(11)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).to(dtype)   # noqa: E731
    if kind in ("rows", "cols", "pointwise"):
        return (r(37, 5000 if kind == "rows" else 300),)
    if kind == "linear":
        return r(70, 2048), r(16, 2048)
    if kind == "attention":
        return r(200, 64), r(200, 64), r(200, 64)
    return r(3, 5, 9, 8), r(7, 5, 3, 2)


SMALL = [("rows", torch.float16), ("cols", torch.float16), ("pointwise", torch.float16),
         ("linear", torch.float16), ("attention", torch.float16), ("conv", torch.float32)]


@cuda
@pytest.mark.parametrize("kind,dtype", SMALL)
@pytest.mark.parametrize("det", [False, True])
def test_wide_form_gives_the_narrow_bits(kind, dtype, det, monkeypatch, _precision):
    """The wide form of each loop shape, forced onto small inputs, against the narrow program on
    the same inputs and config: equal bits (the first version, int64 stride arguments, changed a
    row sum's bits: Triton dropped the stride == 1 specialization)."""
    if dtype == torch.float32 and kind == "linear":
        pytest.skip("float32 contractions go through the same rewrite; half covers the tensor core path")
    args = _small_inputs(kind, dtype)
    kern = KERNELS[kind](f"sm{int(det)}")
    if dtype == torch.float32:      # the conv kernel's buffers are float32 by default
        assert all(b.dtype == "float32" for b in kern.inputs)
    opts = {"deterministic": True} if det else {}
    narrow = K.compile(kern, "cuda", library=False, **opts)
    a = narrow(*args)
    cfg = next(iter(narrow._fast.values())).config
    wide = K.compile(kern, "cuda", library=False, _config=dict(cfg), **opts)
    with monkeypatch.context() as mp:
        mp.setattr(KC, "_wide_launch", lambda got, specs: True)
        b = wide(*args)
    L = next(iter(wide._fast.values()))
    assert L.wide and L.config == cfg
    assert ".to(tl.int64)" in wide.wide_art().source
    if isinstance(a, dict):
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    else:
        assert torch.equal(a, b)


def _free_gb():
    if not torch.cuda.is_available():
        return 0.0
    try:
        import triton  # noqa: F401
    except Exception:
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    return free / 2 ** 30


big_cuda = pytest.mark.skipif(_free_gb() < 9.5, reason="needs CUDA, Triton and about 9 GB free on the GPU")


@pytest.fixture
def _precision():
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    yield
    torch.backends.cuda.matmul.fp32_precision = prev
    torch.cuda.empty_cache()


def _big_half(rows, cols, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.empty((rows, cols), dtype=torch.float16, device="cuda")
    x.uniform_(-1.0, 1.0, generator=g)
    assert x.numel() > BIG
    return x


def _run_big(fn, monkeypatch, *args):
    """One launch on the big tensors without the float64 first call check (its reference would be
    17 GB); the small copy launch below is checked as usual."""
    with monkeypatch.context() as mp:
        mp.setenv("TRUESTAR_VERIFY", "off")
        y = fn(*args)
        torch.cuda.synchronize()
    L = next(iter(fn._fast.values()))
    return y, L


def _same_program_small(kern, cfg, *args):
    """The same kernel, launched with the big launch's config on small copies (narrow form)."""
    fn = K.compile(kern, "cuda", library=False, _config=dict(cfg))
    y = fn(*args)
    L = next(iter(fn._fast.values()))
    assert not getattr(L, "wide", False)
    return y


@big_cuda
def test_row_sum_past_2_31_elements_reads_the_far_rows(monkeypatch, _precision):
    """Fails before: row 65536 starts at element 2**31, its offset wrapped to -2**31 (an illegal
    address or another row's values)."""
    x = _big_half(65537, 32768, 1)
    fn = K.compile(_row_sum("a"), "cuda", library=False)
    y, L = _run_big(fn, monkeypatch, x)
    tail = x[-3:].clone()
    ref = tail.double().sum(1)
    assert torch.allclose(y[-3:].double(), ref, rtol=0, atol=1e-3)
    assert torch.equal(y[-3:], _same_program_small(_row_sum("a"), L.config, tail))
    assert torch.equal(y[:2], _same_program_small(_row_sum("a"), L.config, x[:2].clone()))
    assert L.wide           # last: the values above are the proof, this names the path
    del x


@big_cuda
def test_column_sum_past_2_31_elements_strides_in_64_bit(monkeypatch, _precision):
    """The lane index runs over rows (tl.arange, not a program index) times a stride of 32768: only
    a 64 bit stride keeps that offset right. Fails before (wrapped offsets)."""
    x = _big_half(65537, 32768, 2)
    fn = K.compile(_col_sum("a"), "cuda", library=False)
    y, L = _run_big(fn, monkeypatch, x)
    cols = x[:, -5:].contiguous()                          # 65537 x 5: narrow
    ref = cols.double().sum(0)
    assert torch.allclose(y[-5:].double(), ref, rtol=0, atol=2e-2)
    assert torch.equal(y[-5:], _same_program_small(_col_sum("a"), L.config, cols))
    assert L.wide           # last: the values above are the proof, this names the path
    del x


@big_cuda
def test_contraction_past_2_31_elements_reads_the_far_rows(monkeypatch, _precision):
    """A (M, 2048) half operand with M = 2**20 + 1: rows from 2**20 on start past 2**31."""
    M, n, k = (1 << 20) + 1, 16, 2048
    x = _big_half(M, k, 3)
    g = torch.Generator(device="cuda").manual_seed(4)
    w = torch.empty((n, k), dtype=torch.float16, device="cuda").uniform_(-1.0, 1.0, generator=g)
    fn = K.compile(_linear("a", n, k), "cuda", library=False)
    y, L = _run_big(fn, monkeypatch, x, w)
    tail = x[-3:].clone()
    ref = tail.double() @ w.double().t()
    assert torch.allclose(y[-3:].double(), ref, rtol=0, atol=2e-3)
    assert torch.equal(y[-3:], _same_program_small(_linear("a", n, k), L.config, tail, w))
    assert L.wide           # last: the values above are the proof, this names the path
    del x


@big_cuda
def test_pointwise_past_2_31_elements_writes_the_far_rows(monkeypatch, _precision):
    """Input and output both past 2**31 elements (4 GiB each)."""
    x = _big_half(65537, 32768, 5)
    fn = K.compile(_pointwise("a"), "cuda", library=False)
    y, L = _run_big(fn, monkeypatch, x)
    tail = x[-2:].clone()
    assert torch.allclose(y[-2:].float(), tail.float() * 2.0 + 1.0, rtol=1e-3, atol=0)
    assert torch.equal(y[-2:], _same_program_small(_pointwise("a"), L.config, tail))
    assert L.wide
    del x, y
