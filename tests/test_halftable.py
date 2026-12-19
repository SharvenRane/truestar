"""16 bit input tables for round once math (kernel/halftable.py, docs/ROUND_ONCE.md "16 bit input
tables"): every table entry is the existing round once path's bits, for every one of the 65,536
inputs of each format, each function and each output format; kernels compiled with half tables give
exactly the bits of the same kernel without them."""
import json
import math
import os

import pytest

torch = pytest.importorskip("torch")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import halftable as H, ir, roundonce as R  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA or ROCm GPU")

# R.apply(name, x) over all 65,536 inputs, proven correctly rounded against mpmath
# (tests/test_roundonce.py PINNED, scripts/roundonce_measure.py small)
from test_roundonce import PINNED  # noqa: E402


def _numba():
    try:
        import numba  # noqa: F401
        return True
    except ImportError:
        return False


needs_numba = pytest.mark.skipif(not _numba(), reason="needs numba")


def bits(t):
    return t.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def same_bits(a, b) -> bool:
    return a.dtype == b.dtype and torch.equal(bits(a), bits(b))


# ----------------------------------------------------------------------------- the tables

def test_all_inputs_is_every_bit_pattern_in_order():
    for fmt in H.INPUT_FORMATS:
        x = H.all_inputs(fmt)
        assert x.numel() == 65536
        assert torch.equal(bits(x).to(torch.int64) & 0xFFFF, torch.arange(65536))


@pytest.mark.parametrize("fmt", H.INPUT_FORMATS)
@pytest.mark.parametrize("name", H.TABLE_FUNCTIONS)
def test_function_tables_are_the_round_once_bits(name, fmt):
    x = H.all_inputs(fmt)
    for out in ("float32", "float16", "bfloat16"):
        t = H.function_table(name, fmt, out)
        assert same_bits(t.values, R.apply(name, x, getattr(torch, out))), (name, fmt, out)
    # the table of the input's own format is the mpmath proven result (pinned hash)
    assert H.function_table(name, fmt, fmt).sha256 == PINNED[f"{fmt}/{name}"]


@pytest.mark.parametrize("fmt", H.INPUT_FORMATS)
@pytest.mark.parametrize("name", H.TABLE_FUNCTIONS)
def test_twice_rounded_store_tables_keep_the_kernel_store_bits(name, fmt):
    """float16_via_float32 is the correctly rounded float32 rounded to float16, which is what a
    round once kernel with a float16 output stores (docs/ROUND_ONCE.md, "What does not work"):
    torch's cast of the float32 result, NaN canonical."""
    x = H.all_inputs(fmt)
    y32 = R.apply(name, x, torch.float32)
    for half in ("float16", "bfloat16"):
        t = H.function_table(name, fmt, f"{half}_via_float32").values
        cast = y32.to(getattr(torch, half))
        nan = torch.isnan(cast)
        assert torch.equal(nan, torch.isnan(t))
        assert torch.equal(bits(t)[~nan], bits(cast)[~nan])
        assert bool((bits(t)[nan] == R.CANONICAL_NAN[half][1]).all())


def test_twice_rounding_counts_are_the_documented_ones():
    """Over all float16 inputs the twice rounded float16 store differs from the directly rounded
    float16 for exp 2, log 1, erf 2 and sigmoid 7 inputs, tanh and rsqrt 0; bfloat16 0 for all
    (docs/ROUND_ONCE.md). The via tables keep exactly those bits."""
    want = {"exp": 2, "log": 1, "erf": 2, "sigmoid": 7, "tanh": 0, "rsqrt": 0}
    for name in H.TABLE_FUNCTIONS:
        d = H.function_table(name, "float16", "float16").values
        v = H.function_table(name, "float16", "float16_via_float32").values
        assert int((bits(d) != bits(v)).sum()) == want[name], name
        d = H.function_table(name, "bfloat16", "bfloat16").values
        v = H.function_table(name, "bfloat16", "bfloat16_via_float32").values
        assert int((bits(d) != bits(v)).sum()) == 0, name


def test_record_matches_the_committed_hashes():
    with open(os.path.join(ROOT, "docs", "data", "halftables.json"), encoding="utf-8") as fh:
        rec = json.load(fh)
    assert rec["version"] == H.VERSION
    assert H.record() == rec["tables"]
    assert len(rec["tables"]) == len(H.TABLE_FUNCTIONS) * len(H.INPUT_FORMATS) * len(H.OUTPUT_FORMATS)


def test_tables_are_built_once_and_cached():
    a = H.function_table("erf", "float16", "float32")
    assert H.function_table("erf", "float16", "float32") is a
    assert a.key == ("function", "erf", "float16", "float32")


def test_apply_reads_the_table_with_round_once_bits():
    g = torch.Generator().manual_seed(3)
    for fmt in H.INPUT_FORMATS:
        x = bits(torch.randint(-32768, 32768, (5, 77), generator=g, dtype=torch.int32).to(torch.int16))
        x = x.view(getattr(torch, fmt))
        for name in H.TABLE_FUNCTIONS:
            for out in (None, torch.float32, torch.float16, torch.bfloat16):
                got = H.apply(name, x, out)
                assert got.shape == x.shape
                assert same_bits(got, R.apply(name, x, out)), (name, fmt, out)
        s = x[0, 0]
        assert same_bits(H.apply("tanh", s), R.apply("tanh", s.reshape(1)).reshape(()))


def test_every_nan_input_reads_the_canonical_nan_entry():
    for fmt in H.INPUT_FORMATS:
        x = H.all_inputs(fmt)
        t = H.function_table("exp", fmt, "float32")
        idx = t.index(x)
        nan = torch.isnan(x)
        assert bool((idx[nan] == H.NAN_INDEX[fmt]).all())
        assert torch.equal(idx[~nan], torch.arange(65536)[~nan])


def test_refusals():
    with pytest.raises(H.HalfTableError) as e:
        H.function_table("cos", "float16")
    assert e.value.code == "TS2041"
    with pytest.raises(H.HalfTableError):
        H.function_table("exp", "float32")
    with pytest.raises(H.HalfTableError):
        H.function_table("exp", "float16", "float64")
    with pytest.raises(H.HalfTableError):
        H.apply("exp", torch.zeros(3, dtype=torch.float32))


# ----------------------------------------------------------------------------- index helpers

def _f16_index_formula(x):
    """The integer steps of INDEX_TRITON's _ht_i_float16, in torch int32 arithmetic (no Triton here)."""
    u = x.to(torch.float32).view(torch.int32)
    s = (u >> 16) & 32768
    a = u & 2147483647
    h = (a >> 13) - 114688
    hs = (x.to(torch.float32).abs() * 16777216.0).to(torch.int32)
    h = torch.where(a < 947912704, hs, h)
    h = torch.where(a == 2139095040, torch.full_like(h, 31744), h)
    h = h | s
    return torch.where(a > 2139095040, torch.full_like(h, 32256), h)


def test_index_formulas_give_every_bit_pattern():
    want = {f: H.function_table("exp", f).index(H.all_inputs(f)) for f in H.INPUT_FORMATS}
    assert torch.equal(_f16_index_formula(H.all_inputs("float16")).to(torch.int64), want["float16"])
    xb = H.all_inputs("bfloat16").to(torch.float32)
    u = xb.view(torch.int32)
    a = u & 2147483647
    got = torch.where(a > 2139095040, torch.full_like(u, 32704), (u >> 16) & 65535)
    assert torch.equal(got.to(torch.int64), want["bfloat16"])


@needs_numba
def test_numba_index_helpers_give_every_bit_pattern():
    import numba
    import numpy as np
    ns = {"numba": numba, "np": np}
    exec(H.INDEX_NUMBA + "\n@numba.njit\ndef run16(xs, out):\n    for i in range(xs.shape[0]):\n"
         "        out[i] = _ht_i_float16(xs[i])\n\n@numba.njit\ndef runb(xs, out):\n"
         "    for i in range(xs.shape[0]):\n        out[i] = _ht_i_bfloat16(xs[i])\n", ns)
    for fmt, fn in (("float16", "run16"), ("bfloat16", "runb")):
        want = H.function_table("exp", fmt).index(H.all_inputs(fmt)).numpy()
        for wide in (torch.float32, torch.float64):    # a load (float32) or a rounding leaf (float64)
            out = np.empty(65536, dtype=np.int64)
            ns[fn](H.all_inputs(fmt).to(wide).numpy(), out)
            assert (out == want).all(), (fmt, wide)


# ----------------------------------------------------------------------------- detection

def _k(expr, dtype=None, name="k"):
    return K.kernel(name, [K.output("y", expr[1], expr[0], dtype)])


def test_sites_functions_mode():
    N = K.sym("N")
    i = K.axis("i", N)
    x16 = K.buffer("x", (N,), "float16")
    x32 = K.buffer("z", (N,), "float32")
    v = x16[i]
    k = K.kernel("k", [K.output("y", (i,), K.exp(v) + ir.erf(v * 0.5) + K.tanh(x32[i])
                                + K.sigmoid(ir.rnd(x32[i] * 2.0, "bfloat16")))])
    s = H.sites(k, "functions")
    got = sorted((x.node.op, x.fmt, x.kind) for x in s)
    assert got == [("exp", "float16", "function"), ("sigmoid", "bfloat16", "function")]
    assert len({x.slot for x in s}) == 2


def test_sites_expressions_mode_takes_the_largest_subexpression():
    N = K.sym("N")
    i = K.axis("i", N)
    x16 = K.buffer("x", (N,), "float16")
    w = K.buffer("w", (N,), "float32")
    v = x16[i]
    gelu = 0.5 * v * (1.0 + ir.erf(v * (1.0 / math.sqrt(2.0))))
    step = K.where(K.exp(v) > 2.0, 1.0, 0.0)
    k = K.kernel("k", [K.output("y", (i,), gelu * w[i] + step + v * 3.0 + (K.tanh(v) < 0.5))])
    s = H.sites(k, "expressions")
    nodes = [x.node for x in s]
    assert gelu in nodes                          # the whole GELU, not erf alone
    assert step in nodes                          # a select of one value is a number
    assert K.tanh(v) in nodes                     # a comparison is not tabled, its operand is
    assert len(s) == 3 and [x.kind for x in s] == ["expression", "expression", "function"]
    assert all(ir.to_text(v * 3.0) != ir.to_text(n) for n in nodes)     # no round once function inside


def test_sites_skip_strided_loads_reductions_and_two_values():
    N = K.sym("N")
    i, r = K.axis("i", N), K.axis("r", N)
    a = K.buffer("a", (N,), "float16")
    b = K.buffer("b", (N,), "float16")
    k = K.kernel("k", [K.output("y", (i,), K.exp(a[i] * b[i]) + K.reduce_sum(r, K.exp(a[r]) * 2.0))])
    s = H.sites(k, "expressions")
    # exp(a*b) depends on two values: not tabled; inside the sum exp(a[r]) * 2.0 is
    assert [ir.to_text(x.node) for x in s] == [ir.to_text(K.exp(a[r]) * 2.0)]
    with pytest.raises(H.HalfTableError):
        H.sites(k, "everything")


def test_compile_refusals_and_notes():
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), "float16")
    k = K.kernel("k", [K.output("y", (i,), K.exp(x[i]))])
    with pytest.raises(H.HalfTableError) as e:
        K.compile(k, "cpu", half_tables=True)          # default math is not portable: no table
    assert e.value.code == "TS2041"
    with pytest.raises(H.HalfTableError):
        K.compile(k, "metal", math="round_once", half_tables=True)
    with pytest.raises(H.HalfTableError):
        K.compile(k, "cpu", math="round_once", half_tables="all")


@needs_numba
def test_a_kernel_without_sites_says_so():
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), "float32")
    fn = K.compile(K.kernel("k", [K.output("y", (i,), K.exp(x[i]))]), "cpu", math="round_once",
                   tune=False, half_tables=True)
    assert fn.half_tables["applied"] is False and "no round once function" in fn.half_tables["reason"]


def test_option_is_in_the_cache_key_and_the_default_key_is_unchanged():
    from truestar.kernel import compiler
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), "float16")
    k = K.kernel("k", [K.output("y", (i,), K.exp(x[i]))])
    base = compiler.kernel_key(k, "cpu", {"math": "round_once"})
    assert compiler.kernel_key(k, "cpu", {"math": "round_once", "half_tables": "functions"}) != base
    ck, _, _ = ir.canonicalize(k)
    assert "half_tables" not in compiler._key_text(ck, "numba", {"math": "round_once"})


# ----------------------------------------------------------------------------- numba kernels

def _all_functions_kernel(fmt):
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), fmt)
    outs = [K.output(f"y_{n}_{fo}", (i,), getattr(ir, n)(x[i]), fo)
            for n in H.TABLE_FUNCTIONS for fo in ("float32", "float16", "bfloat16")]
    return K.kernel(f"ht_all_{fmt}", outs)


@needs_numba
@pytest.mark.slow
@pytest.mark.parametrize("fmt", H.INPUT_FORMATS)
def test_numba_function_tables_give_the_kernel_bits_for_every_input(fmt, monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")   # exp overflows float32 where float64 does not
    k = _all_functions_kernel(fmt)
    x = H.all_inputs(fmt)
    want = K.compile(k, "cpu", math="round_once", tune=False)(x=x)
    fn = K.compile(k, "cpu", math="round_once", tune=False, half_tables=True)
    assert fn.half_tables["applied"] and len(fn.half_tables["tables"]) == len(H.TABLE_FUNCTIONS)
    got = fn(x=x)
    for nm in want:
        assert same_bits(got[nm], want[nm]), nm
        _, name, fo = nm.split("_")
        t = H.function_table(name, fmt, "float32" if fo == "float32" else f"{fo}_via_float32").values
        # the 'cpu' backend stores half outputs by torch's cast, whose bfloat16 NaN is 0xFFFF on
        # this torch (Triton's round once store and the table: 0x7FC0); every other bit is equal
        nan = torch.isnan(want[nm])
        assert torch.equal(nan, torch.isnan(t)) and torch.equal(bits(want[nm])[~nan], bits(t)[~nan]), nm


def _activations_kernel(fmt):
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), fmt)
    v = x[i]
    acts = {
        "gelu": 0.5 * v * (1.0 + ir.erf(v * (1.0 / math.sqrt(2.0)))),            # compiler/lower.py _gelu
        "gelutanh": 0.5 * v * (1.0 + K.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v * v * v))),
        "silu": v * K.sigmoid(v),
        "softplus": K.log(1.0 + K.exp(v)),
        "gate": 0.5 * (1.0 + ir.erf(v * (1.0 / math.sqrt(2.0)))),
    }
    return K.kernel(f"ht_act_{fmt}", [K.output(f"{n}_{fo}", (i,), e, fo) for n, e in acts.items()
                                      for fo in ("float32", fmt)])


@needs_numba
@pytest.mark.slow
@pytest.mark.parametrize("fmt", H.INPUT_FORMATS)
def test_numba_expression_tables_give_the_kernel_bits_for_every_input(fmt, monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    k = _activations_kernel(fmt)
    x = H.all_inputs(fmt)
    want = K.compile(k, "cpu", math="round_once", tune=False)(x=x)
    fn = K.compile(k, "cpu", math="round_once", tune=False, half_tables="expressions")
    note = fn.half_tables
    assert note["applied"] and len(note["tables"]) == 5
    assert {t["kind"] for t in note["tables"]} == {"expression"}
    # GELU on the cpu backend is a float64 value (Python float constants), SiLU a float32 one
    dts = {t["node"].count("erf") + 2 * t["node"].count("sigmoid"): t["dtype"] for t in note["tables"]}
    assert dts[2] == "float32" and "float64" in dts.values()
    got = fn(x=x)
    for nm in want:
        # this one axis kernel of ten outputs stores its NaNs as computed (emit_fused, SEM-ELEM-12),
        # and LLVM may give the inline fallback of a NaN entry another NaN than the kernel without
        # tables gives (docs/ROUND_ONCE.md "NaN entries are not used"): a NaN in both, every other
        # bit equal
        nan = torch.isnan(want[nm])
        assert got[nm].dtype == want[nm].dtype and torch.equal(nan, torch.isnan(got[nm])), nm
        assert torch.equal(bits(got[nm])[~nan], bits(want[nm])[~nan]), nm


@needs_numba
@pytest.mark.slow
def test_numba_tables_in_context(monkeypatch):
    """Tabled nodes inside larger kernels: a GELU times a float32 weight, a SwiGLU of two float16
    values, a rounding leaf, a row sum, a contraction operand; random values with NaN and
    infinities. Same bits with and without tables, in both modes; verified against float64."""
    M, N, Kd = K.sym("M"), K.sym("N"), K.sym("K")
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    x = K.buffer("x", (M, N), "float16")
    u = K.buffer("u", (M, N), "float16")
    w = K.buffer("w", (N,), "float32")
    a = K.buffer("a", (M, N), "float32")
    xb = K.buffer("xb", (M, Kd), "bfloat16")
    wb = K.buffer("wb", (Kd, N), "float32")
    v = x[i, j]
    gelu = 0.5 * v * (1.0 + ir.erf(v * (1.0 / math.sqrt(2.0))))
    rl = ir.rnd(a[i, j] * 0.25, "float16")
    outs = [
        K.output("y_gelu", (i, j), gelu * w[j] + 1.0),
        K.output("y_swiglu", (i, j), (v * K.sigmoid(v)) * u[i, j], "float16"),
        K.output("y_rnd", (i, j), ir.erf(rl) * K.exp(rl * 0.5)),
        K.output("y_rowsum", (i,), K.reduce_sum(r, K.tanh(xb[i, r]) * 2.0)),
        K.output("y_dot", (i, j), K.reduce_sum(r, K.sigmoid(xb[i, r]) * wb[r, j])),
    ]
    k = K.kernel("ht_ctx", outs)
    g = torch.Generator().manual_seed(11)
    m, n, kd = 37, 129, 70

    def data(special: bool):
        xs = (torch.randn(m, n, generator=g) * 3).to(torch.float16)
        if special:
            xs.view(-1)[::17] = float("nan")
            xs.view(-1)[5::31] = float("inf")
            xs.view(-1)[7::31] = -float("inf")
        return dict(x=xs, u=torch.randn(m, n, generator=g).to(torch.float16),
                    w=torch.randn(n, generator=g), a=torch.randn(m, n, generator=g) * 8,
                    xb=(torch.randn(m, kd, generator=g) * 2).to(torch.bfloat16),
                    wb=torch.randn(kd, n, generator=g))
    finite = data(False)
    for mode in ("functions", "expressions"):
        fn = K.compile(k, "cpu", math="round_once", tune=False, half_tables=mode)
        assert fn.half_tables["applied"]
        got = fn(**finite)                    # first call: checked against float64
        want = K.compile(k, "cpu", math="round_once", tune=False)(**finite)
        for nm in want:
            assert same_bits(got[nm], want[nm]), (mode, nm)
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    special = data(True)
    want = K.compile(k, "cpu", math="round_once", tune=False)(**special)
    for mode in ("functions", "expressions"):
        got = K.compile(k, "cpu", math="round_once", tune=False, half_tables=mode)(**special)
        for nm in want:
            assert same_bits(got[nm], want[nm]), (mode, nm)


@needs_numba
def test_numba_tables_with_tiling_off(monkeypatch):
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", False)
    M, N = K.sym("M"), K.sym("N")
    i, j = K.axis("i", M), K.axis("j", N)
    x = K.buffer("x", (M, N), "bfloat16")
    k = K.kernel("ht_plain", [K.output("y", (i, j), x[i, j] * K.sigmoid(x[i, j]) + K.exp(x[i, j]))])
    xs = (torch.randn(9, 33) * 4).to(torch.bfloat16)
    want = K.compile(k, "cpu", math="round_once", tune=False)(x=xs)
    got = K.compile(k, "cpu", math="round_once", tune=False, half_tables="expressions")(x=xs)
    assert same_bits(got, want)


# ----------------------------------------------------------------------------- Triton

def test_triton_source_reads_tables_from_kernel_arguments():
    """Code generation runs without a GPU: the tile kernel takes HT0, HT1 after ROWS and LANES, the
    module lists its tables and holds one builder per expression table."""
    import ast
    from truestar.kernel import triton_backend as tb
    M, N = K.sym("M"), K.sym("N")
    i, j = K.axis("i", M), K.axis("j", N)
    x = K.buffer("x", (M, N), "float16")
    w = K.buffer("w", (N,), "float32")
    v = x[i, j]
    gelu = 0.5 * v * (1.0 + ir.erf(v * (1.0 / math.sqrt(2.0))))
    k = K.kernel("t", [K.output("y", (i, j), gelu * w[j] + K.sigmoid(v), "float16")])
    ck, _, _ = ir.canonicalize(k)
    src, p = tb.generate(ck, {"math": "round_once", "half_tables": "expressions"})
    ast.parse(src)
    assert "ROWS, LANES, HT0, HT1, BR: tl.constexpr" in src
    assert "def _ht_build0(p_out, BLOCK: tl.constexpr):" in src and "_ht_build1" not in src
    assert "TS_HALF_TABLES = [('expression'" in src and "('function', 'sigmoid', 'float16')" in src
    plain, _ = tb.generate(ck, {"math": "round_once"})
    assert "HT0" not in plain and "TS_HALF_TABLES" not in plain
    # a contraction keeps the inline functions (the note says so on a GPU)
    Kd = K.sym("K")
    r = K.axis("r", Kd)
    a = K.buffer("a", (M, Kd), "float16")
    b = K.buffer("b", (Kd, N), "float16")
    mm = K.kernel("mm", [K.output("y", (i, j), K.reduce_sum(r, K.exp(a[i, r]) * b[r, j]))])
    ck2, _, _ = ir.canonicalize(mm)
    if tb.plan(ck2).kind != "tile":
        src2, _ = tb.generate(ck2, {"math": "round_once", "half_tables": "functions"})
        assert "HT0" not in src2


@needs_cuda
@pytest.mark.parametrize("fmt", H.INPUT_FORMATS)
def test_triton_function_tables_give_the_kernel_bits_for_every_input(fmt, monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    k = _all_functions_kernel(fmt)
    x = H.all_inputs(fmt).cuda()
    want = K.compile(k, "cuda", math="round_once", tune=False)(x=x)
    fn = K.compile(k, "cuda", math="round_once", tune=False, half_tables=True)
    assert fn.half_tables["applied"]
    got = fn(x=x)
    for nm in want:
        assert same_bits(got[nm].cpu(), want[nm].cpu()), nm


@needs_cuda
@pytest.mark.parametrize("fmt", H.INPUT_FORMATS)
def test_triton_expression_tables_give_the_kernel_bits_for_every_input(fmt, monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    k = _activations_kernel(fmt)
    x = H.all_inputs(fmt).cuda()
    want = K.compile(k, "cuda", math="round_once", tune=False)(x=x)
    fn = K.compile(k, "cuda", math="round_once", tune=False, half_tables="expressions")
    assert fn.half_tables["applied"]
    got = fn(x=x)
    for nm in want:
        assert same_bits(got[nm].cpu(), want[nm].cpu()), nm
    # 2-D blocks, a float32 weight, NaN and infinities in blocks with ordinary values
    M, N = K.sym("M"), K.sym("N")
    i, j = K.axis("i", M), K.axis("j", N)
    xb = K.buffer("x", (M, N), fmt)
    w = K.buffer("w", (N,), "float32")
    v = xb[i, j]
    k2 = K.kernel("ht_ctx_gpu", [K.output("y", (i, j), 0.5 * v * (1.0 + ir.erf(v * 0.7071067811865476)) * w[j]
                                          + K.sigmoid(v), fmt)])
    xs = (torch.randn(300, 515) * 3).to(getattr(torch, fmt))
    xs.view(-1)[::97] = float("nan")
    xs.view(-1)[3::89] = float("inf")
    args = dict(x=xs.cuda(), w=torch.randn(515).cuda())
    for mode in ("functions", "expressions"):
        a = K.compile(k2, "cuda", math="round_once", tune=False)(**args)
        b = K.compile(k2, "cuda", math="round_once", tune=False, half_tables=mode)(**args)
        assert same_bits(a.cpu(), b.cpu()), mode


@needs_cuda
def test_triton_contraction_note_says_tables_are_not_read():
    M, N, Kd = K.sym("M"), K.sym("N"), K.sym("K")
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    a = K.buffer("a", (M, Kd), "float16")
    b = K.buffer("b", (Kd, N), "float16")
    mm = K.kernel("mm", [K.output("y", (i, j), K.reduce_sum(r, K.exp(a[i, r]) * b[r, j]))])
    fn = K.compile(mm, "cuda", math="round_once", tune=False, half_tables=True)
    if fn.plan_kind != "tile":
        assert fn.half_tables["applied"] is False and "computes the functions inline" in fn.half_tables["reason"]


@needs_numba
@pytest.mark.parametrize("mode", ["functions", "expressions"])
def test_expm1_is_not_tabled_and_keeps_its_bits(mode, monkeypatch):
    """expm1 (round once since 2026-12-07) has no tables: alone or inside an expression of one 16 bit
    value it is computed inline by its float64 sequence; an exp beside it is still tabled."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    with pytest.raises(H.HalfTableError):
        H.function_table("expm1", "float16", "float32")
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), "bfloat16")
    k = K.kernel("ht_expm1", [K.output("a", (i,), ir.expm1(x[i]), "float32"),
                              K.output("b", (i,), ir.expm1(x[i]) * K.exp(x[i]), "float32"),
                              K.output("c", (i,), K.exp(x[i]), "float32")])
    xs = H.all_inputs("bfloat16")
    want = K.compile(k, "cpu", math="round_once", tune=False)(x=xs)
    fn = K.compile(k, "cpu", math="round_once", tune=False, half_tables=mode)
    got = fn(x=xs)
    for nm in want:
        assert same_bits(got[nm], want[nm]), nm
    assert "expm1" not in str(fn.half_tables["tables"])


@needs_cuda
def test_device_tables_are_one_copy_per_device_however_many_modules_read_them(monkeypatch):
    """Fail before (2026-12-09): every Triton kernel module kept its own device copy of each table it
    reads, 256 KiB per table per module for the life of the process (L40S, the 6 test files from
    tests/test_halftable.py on in one process: 28 live table copies before, 24 after, one per
    distinct table). Now one copy per device and table (halftable._dev_tables): 8 modules reading
    the same 3 tables (2 function tables, 1 expression table with the same builder source) hold 3
    copies, read at the same addresses, and the expression table is built once."""
    import types
    monkeypatch.setattr(H, "_dev_tables", {})
    built = []

    class _Builder:
        src = "def _ht_build2(p_out, BLOCK): ..."

        def __getitem__(self, grid):
            def run(t, BLOCK, enable_fp_fusion):
                built.append(grid)
                t.copy_(torch.arange(65536, dtype=torch.int32, device=t.device))
            return run

    specs = [("function", "exp", "float16"), ("function", "tanh", "bfloat16"),
             ("expression", "x * 2", "float16")]
    mods = []
    for i in range(8):
        m = types.ModuleType(f"_ht_probe{i}")
        m.TS_HALF_TABLES = list(specs)
        m._ht_build2 = _Builder()
        mods.append(m)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    addrs = [H.triton_addresses(m) for m in mods]
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - base == 3 * 65536 * 4
    assert all(a == addrs[0] for a in addrs) and len(set(addrs[0])) == 3
    assert len(built) == 1
    t = H._dev_tables[(torch.cuda.current_device(), "function", "exp", "float16")]
    want = H.function_table("exp", "float16", "float32").values
    assert torch.equal(t.cpu().view(torch.int32), want.view(torch.int32))  # the bits, NaNs included


@needs_cuda
@pytest.mark.parametrize("mode", ["functions", "expressions"])
def test_resident_tables_stay_bounded_when_more_programs_read_them(mode, monkeypatch):
    """The tables Truestar keeps on the device are bounded by the distinct tables, not by the
    programs: a second set of 4 distinct programs reading the same tables as a first set of 4 adds no
    resident tensor and no byte (truestar._resident, which the OOM report of diag/memory.py groups
    into one entry, so the grouping hides no leak)."""
    from truestar import _resident
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), "float16")
    w = K.buffer("w", (N,), "float32")
    args = dict(x=(torch.randn(4096) * 3).half().cuda(), w=torch.randn(4096).cuda())

    def run(n):
        v = x[i]
        k = K.kernel(f"ht_bound{n}", [K.output("y", (i,), (K.exp(v) + K.tanh(v)) * w[i] + float(n))])
        fn = K.compile(k, "cuda", math="round_once", tune=False, half_tables=mode)
        assert fn.half_tables["applied"]
        fn(**args)

    for n in range(4):
        run(n)
    torch.cuda.synchronize()
    first = _resident.storages()
    dev = torch.cuda.current_device()
    read = [t for k, t in H._dev_tables.items() if k[0] == dev and k[1] == mode[:-1]]
    assert read and all(t.untyped_storage().data_ptr() in first for t in read)
    for n in range(4, 8):
        run(n)
    torch.cuda.synchronize()
    after = _resident.storages()
    assert not set(after) - set(first) and sum(after.values()) <= sum(first.values())
