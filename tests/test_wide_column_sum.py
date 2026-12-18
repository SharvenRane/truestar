"""A looped column sum (a bias gradient: 8192 x 768 summed over its 8192 rows; a norm weight gradient,
the same times the row's mean and scale) runs as a wide program (triton_backend.wide_columns): WIDE_NJ
columns per program, each chunk of the reduced axis read as whole sectors, the row program's block sum
written out in the source. The bits are the row program's.

The S1 GPT-124M training step ran 75 such sums in 9.8 ms (L40S, 1500 MHz); 8192 x 768 bfloat16 took 53
us with four rows per program and 25 us wide, 6304 x 3072 took 131 and 30 us."""

from __future__ import annotations

import os
import re
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0 and not torch.version.hip
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs an NVIDIA GPU and Triton")


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return t.reshape(-1).numpy().tobytes()


def _colsum(R, C, dt, op="sum"):
    r, c = K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (R, C), dt)
    return K.kernel("colsum", [K.output("y", (c,), kir.Reduce(op, r, kir.Load(a, (r, c))), dt)])


def _colsum_mid(B, R, C, dt):
    b, r, c = K.axis("b", B), K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (B, R, C), dt)
    return K.kernel("colsum3", [K.output("y", (b, c), kir.Reduce("sum", r, kir.Load(a, (b, r, c))), dt)])


def _normw(R, C, dt, sdt="float32"):
    """y[c] = sum_r dy[r, c] * ((x[r, c] - mu[r]) * rs[r]): a layer norm weight gradient (mu and rs
    read no column)."""
    r, c = K.axis("r", R), K.axis("c", C)
    dy, x = K.buffer("dy", (R, C), dt), K.buffer("x", (R, C), "float32")
    mu, rs = K.buffer("mu", (R,), sdt), K.buffer("rs", (R,), sdt)
    e = kir.Load(dy, (r, c)) * ((kir.Load(x, (r, c)) - kir.Load(mu, (r,))) * kir.Load(rs, (r,)))
    return K.kernel("normw", [K.output("y", (c,), kir.Reduce("sum", r, e), "float32")])


def _colsum_bt(B, T, C, dt):
    """y[c] = sum over b * T + t of a[b, t, c]: a bias gradient of a [B, T, C] activation, the reduced
    axis split into b = r // T and t = r % T (the ViT and GPT bias sums)."""
    r, c = K.axis("r", B * T), K.axis("c", C)
    a = K.buffer("a", (B, T, C), dt)
    x = kir.Load(a, (K.strided([(r, 1, 1, T)]), K.strided([(r, 1, 1, 1, T)]), c))
    return K.kernel("colsum_bt", [K.output("y", (c,), kir.Reduce("sum", r, x), dt)])


def _colsum_bt_last(B, T, C, dt):
    """The same with the split axis read last: a[c, b, t] (t contiguous): keeps the row program."""
    r, c = K.axis("r", B * T), K.axis("c", C)
    a = K.buffer("a", (C, B, T), dt)
    x = kir.Load(a, (c, K.strided([(r, 1, 1, T)]), K.strided([(r, 1, 1, 1, T)])))
    return K.kernel("colsum_btl", [K.output("y", (c,), kir.Reduce("sum", r, x), dt)])


def _normw_bt(B, T, C, dt):
    """A norm weight gradient of a [B, T, C] activation: the mean and scale are [B, T] float32, read as
    mu[r // T, r % T]. Triton reads them four terms a thread when 4 divides T, one when T is odd."""
    r, c = K.axis("r", B * T), K.axis("c", C)
    bi, ti = K.strided([(r, 1, 1, T)]), K.strided([(r, 1, 1, 1, T)])
    dy, x = K.buffer("dy", (B, T, C), dt), K.buffer("x", (B, T, C), dt)
    mu, rs = K.buffer("mu", (B, T), "float32"), K.buffer("rs", (B, T), "float32")
    e = kir.Load(dy, (bi, ti, c)) * ((kir.Load(x, (bi, ti, c)) - kir.Load(mu, (bi, ti))) * kir.Load(rs, (bi, ti)))
    return K.kernel("normw_bt", [K.output("y", (c,), kir.Reduce("sum", r, e), "float32")])


def _NORMW_BT(B, T, C, dt):
    return {"dy": ((B, T, C), dt), "x": ((B, T, C), dt), "mu": ((B, T), torch.float32), "rs": ((B, T), torch.float32)}


def _scaled(R, C, dt):
    """y[c] = sum_r dy[r, c] * (x[r, c] * w[c]): a column scale read once per column (no reduced axis)."""
    r, c = K.axis("r", R), K.axis("c", C)
    dy, x, w = K.buffer("dy", (R, C), dt), K.buffer("x", (R, C), "float32"), K.buffer("w", (C,), "float32")
    e = kir.Load(dy, (r, c)) * (kir.Load(x, (r, c)) * kir.Load(w, (c,)))
    return K.kernel("scaled", [K.output("y", (c,), kir.Reduce("sum", r, e), "float32")])


def _two_sums(R, C, dt):
    """A layer norm backward's two column sums, sum(g * x) and sum(g), and an output of both."""
    r, c = K.axis("r", R), K.axis("c", C)
    g, x = K.buffer("g", (R, C), dt), K.buffer("x", (R, C), dt)
    e = kir.Reduce("sum", r, kir.Load(g, (r, c)) * kir.Load(x, (r, c))) * 0.5 + kir.Reduce("sum", r, kir.Load(g, (r, c)))
    return K.kernel("twosums", [K.output("y", (c,), e, "float32")])


def _nested(R, C, dt):
    """A sum that reads an earlier sum: sum_r (a[r, c] - sum_r a[r, c] / R) ** 2 (a column variance)."""
    r, c = K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (R, C), dt)
    x = kir.Load(a, (r, c))
    m = kir.Reduce("sum", r, x) / float(R)
    d = x - m
    return K.kernel("colvar", [K.output("y", (c,), kir.Reduce("sum", r, d * d), "float32")])


def _colstats(R, C, dt):
    r, c = K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (R, C), dt)
    x = kir.Load(a, (r, c))
    e = kir.Reduce("sum", r, x) / float(R) + kir.Reduce("max", r, x * x)
    return K.kernel("colstats", [K.output("y", (c,), e, dt)])


def _rowsum(R, C, dt):
    r, c = K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (R, C), dt)
    return K.kernel("rowsum", [K.output("y", (r,), kir.Reduce("sum", c, kir.Load(a, (r, c))), dt)])


def _plan(k):
    return tb.plan(kir.canonicalize(k)[0])


def test_a_column_sum_is_wide_and_other_reductions_keep_their_programs(monkeypatch):
    monkeypatch.setattr(tb, "_nvidia_target", lambda: True)
    for k in (_colsum(8192, 768, "bfloat16"), _colsum_mid(3, 6000, 130, "float32"), _scaled(8192, 768, "bfloat16"),
              _two_sums(5000, 37, "float32"), _nested(6000, 40, "float32"), _normw(8192, 768, "bfloat16"),
              _colsum_bt(32, 197, 768, "bfloat16"), _normw_bt(8, 1024, 768, "bfloat16"),
              _normw_bt(32, 197, 768, "bfloat16")):
        p = _plan(k)
        assert tb.config_kind(p, {}) == "tile_looped", k.name
        assert tb.wide_columns(p) == tb.WIDE_NJ, k.name
        # a float32 value per term (the norm's mean and scale) is read four terms a thread, unless
        # its run along the sum is odd (mu[r // 197, r % 197])
        four = k.name == "normw" or (k.name == "normw_bt" and next(b for b in k.inputs if b.name == "mu").shape[1] % 4 == 0)
        assert tb.wide_vec(p) == (tb.WIDE_VEC if four else 1), k.name
        src, _ = tb.generate(kir.canonicalize(k)[0], {})
        loop = src.split("def kern_loop")[1]
        assert "NJ: tl.constexpr" in src and "tl.reshape(" in loop and "pid_r * NJ" in loop, k.name
    # a max (sum and max), a row sum along the contiguous axis, order free sums, a column of width 1
    # and a half precision value per term (the row program's block takes a layout whose tree is not
    # written out) keep their programs
    for k in (_colstats(5000, 37, "float32"), _rowsum(64, 100000, "float32"), _colsum(9000, 64, "float32", "osum"),
              _colsum(9000, 70, "float32", "max"), _colsum(4097, 1, "float32"), _normw(8192, 768, "bfloat16", "bfloat16"),
              _colsum_bt_last(32, 197, 64, "float32"), _normw_bt(16, 98, 64, "float32")):
        assert tb.wide_columns(_plan(k)) == 0, k.name     # (98: runs of two terms a thread)
    # an AMD wavefront of 64 lanes gives the row program another tree: the row program stays
    monkeypatch.setattr(tb, "_nvidia_target", lambda: False)
    assert tb.wide_columns(_plan(_colsum(8192, 768, "bfloat16"))) == 0
    monkeypatch.setattr(tb, "_nvidia_target", lambda: True)
    monkeypatch.setattr(tb, "WIDE_COLUMNS", False)
    assert tb.wide_columns(_plan(_colsum(8192, 768, "bfloat16"))) == 0


def test_the_thread_order_follows_the_triton_release(monkeypatch):
    import sys as _sys
    import types
    for ver, want in (("3.9.0", "pairs"), ("3.9.1", "pairs"), ("3.6.0", "chain"), ("3.8.0", None), ("3.7.1", None)):
        monkeypatch.setitem(_sys.modules, "triton", types.SimpleNamespace(__version__=ver))
        assert tb.wide_thread_order() == want, ver
    monkeypatch.setattr(tb, "_nvidia_target", lambda: True)
    ck = kir.canonicalize(_colsum(8192, 768, "float32"))[0]
    p = tb.plan(ck)
    # both orders are in the one source, chosen by the THREAD_ORDER constexpr: eight terms a thread,
    # adjacent pairs first, or one after another
    loop = tb.generate(ck, {})[0].split("def kern_loop")[1]
    lines = loop.splitlines()
    k0 = next(i for i, ln in enumerate(lines) if ln.strip() == "if THREAD_ORDER == 0:")
    assert lines[k0 + 2].strip() == "else:"
    pairs, chain = lines[k0 + 1].split("=", 1)[1].strip(), lines[k0 + 3].split("=", 1)[1].strip()
    t = re.findall(r"term\w*", pairs)
    assert len(t) == 8 and re.findall(r"term\w*", chain) == t
    assert pairs == f"((({t[0]} + {t[1]}) + ({t[2]} + {t[3]})) + (({t[4]} + {t[5]}) + ({t[6]} + {t[7]})))"
    assert chain == "(" * 7 + t[0] + "".join(f" + {x})" for x in t[1:])

    class M:
        kern_loop = object()
        TS_WIDE_NJ = tb.WIDE_NJ
    for order, code in (("pairs", 0), ("chain", 1)):
        monkeypatch.setattr(tb, "wide_thread_order", lambda order=order: order)
        assert tb.prepare(M, ck, p, {})[3]["THREAD_ORDER"] == code
        assert "wide_cols=v" in kcompiler._key_text(ck, "triton", {})
    # a release whose order has not been read: the launch runs the row program
    monkeypatch.setattr(tb, "wide_thread_order", lambda: None)
    with pytest.raises(ValueError, match="TS2212"):
        tb.prepare(M, ck, p, {})
    from truestar.kernel.compiler import _rows_only_launch
    assert _rows_only_launch(p, {}, {})
    monkeypatch.setattr(tb, "wide_thread_order", lambda: "pairs")
    assert not _rows_only_launch(p, {}, {})


def test_the_wide_launch_takes_one_program_per_wide_nj_columns(monkeypatch):
    monkeypatch.setattr(tb, "_nvidia_target", lambda: True)
    monkeypatch.setattr(tb, "wide_thread_order", lambda: "pairs")
    for k, rows in ((_colsum(8192, 768, "bfloat16"), 768), (_colsum(5000, 37, "float32"), 37),
                    (_colsum_mid(3, 6000, 130, "float32"), 390), (_colsum(5000, 3072, "bfloat16"), 3072)):
        ck = kir.canonicalize(k)[0]
        p = tb.plan(ck)

        class M:
            kern_loop = object()
            TS_WIDE_NJ = tb.WIDE_NJ          # as the wide program's module says
        src, _ = tb.generate(ck, {})
        assert f"TS_WIDE_NJ = {tb.WIDE_NJ}" in src
        fn, grid, args, meta = tb.prepare(M, ck, p, {})
        # from WIDE_MANY_ROWS columns of the input on, WIDE_NJ_MANY columns a program
        nj = tb.WIDE_NJ_MANY if rows >= tb.WIDE_MANY_ROWS else tb.WIDE_NJ
        assert grid == ((rows + nj - 1) // nj, 1) and meta["NJ"] == nj and meta["BC"] == tb.WIDE_TREE_BC, k.name
        assert meta["num_warps"] == tb.WIDE_LAUNCH_WARPS
        # the wide program writes out the sums of the default config only
        with pytest.raises(ValueError, match="TS2212"):
            tb.prepare(M, ck, p, {}, config=dict(BC=2048, num_warps=8))


def _run(k, ins, wide, monkeypatch, nj=None, warps=None):
    monkeypatch.setattr(tb, "WIDE_COLUMNS", wide)
    if nj is not None:
        monkeypatch.setattr(tb, "WIDE_NJ", nj)
    if warps is not None:
        monkeypatch.setattr(tb, "WIDE_LAUNCH_WARPS", warps)
    with kcompiler._lock:
        kcompiler._memory.clear()           # the in process artifacts are keyed by the kernel, not the source
    ck = K.compile(k, "cuda")
    assert ("pid_r * NJ" in ck.art.source) == wide       # the program under test
    y = ck(**ins)
    torch.cuda.synchronize()
    return y


def _wide_range(shape, g, dt):
    # values over many binades so every change of the summation order shows in the bits
    x = torch.randn(shape, generator=g) * torch.exp(torch.randn(shape, generator=g) * 3)
    return x.to(dt)


def _NORMW(R, C, dt):
    return {"dy": ((R, C), dt), "x": ((R, C), torch.float32), "mu": ((R,), torch.float32), "rs": ((R,), torch.float32)}


CASES = [
    ("bf16 8192x768", lambda: _colsum(8192, 768, "bfloat16"), {"a": ((8192, 768), torch.bfloat16)}),
    ("fp32 8192x3072", lambda: _colsum(8192, 3072, "float32"), {"a": ((8192, 3072), torch.float32)}),
    ("bf16 6304x768 (a chunk cut short)", lambda: _colsum(6304, 768, "bfloat16"), {"a": ((6304, 768), torch.bfloat16)}),
    ("fp32 5000x37 (columns not a multiple of NJ)", lambda: _colsum(5000, 37, "float32"), {"a": ((5000, 37), torch.float32)}),
    ("fp32 4097x2 (two columns)", lambda: _colsum(4097, 2, "float32"), {"a": ((4097, 2), torch.float32)}),
    ("fp32 9100x5", lambda: _colsum(9100, 5, "float32"), {"a": ((9100, 5), torch.float32)}),
    ("bf16 batch of 3, 6000x130", lambda: _colsum_mid(3, 6000, 130, "bfloat16"), {"a": ((3, 6000, 130), torch.bfloat16)}),
    ("column scaled bf16 8192x768", lambda: _scaled(8192, 768, "bfloat16"),
     {"dy": ((8192, 768), torch.bfloat16), "x": ((8192, 768), torch.float32), "w": ((768,), torch.float32)}),
    ("two sums fp32 5000x37", lambda: _two_sums(5000, 37, "float32"),
     {"g": ((5000, 37), torch.float32), "x": ((5000, 37), torch.float32)}),
    ("a sum of an earlier sum, fp32 6000x40", lambda: _nested(6000, 40, "float32"), {"a": ((6000, 40), torch.float32)}),
    ("norm weight bf16 8192x768", lambda: _normw(8192, 768, "bfloat16"), _NORMW(8192, 768, torch.bfloat16)),
    ("norm weight fp32 6304x768", lambda: _normw(6304, 768, "float32"), _NORMW(6304, 768, torch.float32)),
    ("norm weight bf16 5000x37 (rows not a multiple of 16)", lambda: _normw(5000, 37, "bfloat16"),
     _NORMW(5000, 37, torch.bfloat16)),
    ("norm weight fp32 4099x3", lambda: _normw(4099, 3, "float32"), _NORMW(4099, 3, torch.float32)),
    ("bias of a [B, T, C] bf16 32x197x768 (ViT)", lambda: _colsum_bt(32, 197, 768, "bfloat16"), {"a": ((32, 197, 768), torch.bfloat16)}),
    ("bias of a [B, T, C] bf16 8x1024x768 (GPT)", lambda: _colsum_bt(8, 1024, 768, "bfloat16"), {"a": ((8, 1024, 768), torch.bfloat16)}),
    ("bias of a [B, T, C] fp32 3x1500x37", lambda: _colsum_bt(3, 1500, 37, "float32"), {"a": ((3, 1500, 37), torch.float32)}),
    ("norm weight of a [B, T, C] bf16 8x1024x768 (GPT: four terms a thread)", lambda: _normw_bt(8, 1024, 768, "bfloat16"),
     _NORMW_BT(8, 1024, 768, torch.bfloat16)),
    ("norm weight of a [B, T, C] bf16 32x197x768 (ViT: one term a thread)", lambda: _normw_bt(32, 197, 768, "bfloat16"),
     _NORMW_BT(32, 197, 768, torch.bfloat16)),
    ("norm weight of a [B, T, C] fp32 5x1028x40", lambda: _normw_bt(5, 1028, 40, "float32"),
     _NORMW_BT(5, 1028, 40, torch.float32)),
    ("bias of a [B, T, C] bf16 4x197x3000 (WIDE_NJ_MANY columns a program, the last cut short)",
     lambda: _colsum_bt(4, 197, 3000, "bfloat16"), {"a": ((4, 197, 3000), torch.bfloat16)}),
]


@gpu
@pytest.mark.parametrize("name,mk,spec", CASES, ids=[c[0] for c in CASES])
def test_gpu_the_wide_column_sum_keeps_the_bits_of_the_row_program(name, mk, spec, monkeypatch):
    g = torch.Generator().manual_seed(11)
    ins = {n: _wide_range(shape, g, dt).cuda() for n, (shape, dt) in spec.items()}
    k = mk()
    row = _run(k, ins, False, monkeypatch)
    wide = _run(k, ins, True, monkeypatch)
    assert _bits(row) == _bits(wide), name
    # the order is in the source: other launch warps and columns per program give the same bits
    for nj, warps in ((32, 4), (16, 8), (64, 8)):
        again = _run(k, ins, True, monkeypatch, nj=nj, warps=warps)
        assert _bits(again) == _bits(wide), (name, nj, warps)


@gpu
def test_gpu_signed_zeros_and_infinities_take_the_row_program_bits(monkeypatch):
    # every term -0.0 (the row program adds 0.0 to each term first: +0.0), and columns holding
    # +inf, -inf, both (NaN) and a NaN
    R, C = 5000, 40
    x = torch.full((R, C), -0.0)
    x[5, 1] = float("inf")
    x[7, 2] = float("-inf")
    x[9, 3], x[4999, 3] = float("inf"), float("-inf")
    x[11, 4] = float("nan")
    x[:, 5:] = torch.randn(R, C - 5) * 1e30
    for dt in (torch.float32, torch.bfloat16):
        k = _colsum(R, C, "float32" if dt == torch.float32 else "bfloat16")
        ins = {"a": x.to(dt).cuda()}
        row = _run(k, ins, False, monkeypatch)
        wide = _run(k, ins, True, monkeypatch)
        assert _bits(row) == _bits(wide), dt


def test_a_unit_stride_along_the_sum_runs_the_row_program(monkeypatch):
    # a transposed view: Triton specializes the unit stride and the row program's block takes another
    # layout, so the launch runs the row program (kernel/compiler.py _rows_only_launch)
    from truestar.kernel.compiler import _rows_only_launch
    monkeypatch.setattr(tb, "_nvidia_target", lambda: True)
    monkeypatch.setattr(tb, "wide_thread_order", lambda: "pairs")
    k = _colsum(8192, 768, "float32")
    ck = kir.canonicalize(k)[0]
    p = tb.plan(ck)
    dims = tb.wide_lane_dims(p)
    assert len(dims) == 1 and dims[0][1] == 0
    name = dims[0][0]
    plain = torch.zeros(8192, 768)
    view = torch.zeros(768, 8192).t()
    assert not _rows_only_launch(p, {name: plain}, {})
    assert _rows_only_launch(p, {name: view}, {})
    src, _ = tb.generate(ck, {"rows_only": True})
    assert "pid_r * NJ" not in src and "TS_WIDE_NJ" not in src
    assert tb.wide_lane_dims(tb.plan(kir.canonicalize(_colsum(9000, 70, "float32", "max"))[0])) == []


@gpu
def test_gpu_a_transposed_input_keeps_the_row_program_bits(monkeypatch):
    g = torch.Generator().manual_seed(5)
    R, C = 8192, 96
    x = _wide_range((C, R), g, torch.float32).cuda().t()        # stride 1 along the sum
    k = _colsum(R, C, "float32")
    monkeypatch.setattr(tb, "WIDE_COLUMNS", False)
    with kcompiler._lock:
        kcompiler._memory.clear()
    row = K.compile(k, "cuda")(a=x)
    monkeypatch.setattr(tb, "WIDE_COLUMNS", True)
    with kcompiler._lock:
        kcompiler._memory.clear()
    ck = K.compile(k, "cuda")
    assert "pid_r * NJ" in ck.art.source
    got = ck(a=x)
    torch.cuda.synchronize()
    assert any(L.rows_only for L in ck._fast.values())
    assert _bits(row) == _bits(got)
    # the contiguous copy runs the wide program, with the row program's bits on that copy (the row
    # program's own bits differ between the two layouts: another block layout, another tree)
    xc = x.contiguous()
    wide = K.compile(k, "cuda")(a=xc)
    monkeypatch.setattr(tb, "WIDE_COLUMNS", False)
    with kcompiler._lock:
        kcompiler._memory.clear()
    assert _bits(K.compile(k, "cuda")(a=xc)) == _bits(wide)


@gpu
def test_gpu_a_value_per_term_off_its_alignment_keeps_the_row_program_bits(monkeypatch):
    # the norm's mean read from a view 4 bytes into its storage, and the scale with stride 2: Triton
    # specializes 16 byte addresses and unit strides, so the row program reads them one term a
    # thread; the launch runs the row program (kernel/compiler.py _rows_only_launch)
    from truestar.kernel.compiler import _rows_only_launch
    g = torch.Generator().manual_seed(9)
    R, C = 8192, 96
    ins = {"dy": _wide_range((R, C), g, torch.bfloat16).cuda(), "x": _wide_range((R, C), g, torch.float32).cuda(),
           "mu": _wide_range((R + 1,), g, torch.float32).cuda()[1:], "rs": _wide_range((2 * R,), g, torch.float32).cuda()[::2]}
    k = _normw(R, C, "bfloat16")
    ck0, in_map, _ = kir.canonicalize(k)
    p = tb.plan(ck0)
    to_user = {c: u for u, c in in_map.items()}
    plain = {n: t.clone(memory_format=torch.contiguous_format) for n, t in ins.items()}   # fresh, aligned
    assert _rows_only_launch(p, ins, to_user) and not _rows_only_launch(p, plain, to_user)
    row = _run(k, ins, False, monkeypatch)
    monkeypatch.setattr(tb, "WIDE_COLUMNS", True)
    with kcompiler._lock:
        kcompiler._memory.clear()
    ck = K.compile(k, "cuda")
    got = ck(**ins)
    torch.cuda.synchronize()
    assert any(L.rows_only for L in ck._fast.values())
    assert _bits(row) == _bits(got)


@gpu
def test_gpu_a_value_per_term_with_rows_off_sixteen_keeps_the_row_program_bits(monkeypatch):
    # a [B, T] mean whose rows are 1030 floats apart (a padded buffer): the stride is not a multiple
    # of 16, so Triton cannot prove the 16 byte alignment of a run and the row program reads it one
    # term a thread; the launch runs the row program
    from truestar.kernel.compiler import _rows_only_launch
    g = torch.Generator().manual_seed(4)
    B, T, C = 8, 1024, 96
    ins = {"dy": _wide_range((B, T, C), g, torch.bfloat16).cuda(), "x": _wide_range((B, T, C), g, torch.bfloat16).cuda(),
           "mu": _wide_range((B, T + 6), g, torch.float32).cuda()[:, :T],
           "rs": _wide_range((B, T), g, torch.float32).cuda()}
    k = _normw_bt(B, T, C, "bfloat16")
    ck0, in_map, _ = kir.canonicalize(k)
    p = tb.plan(ck0)
    to_user = {c: u for u, c in in_map.items()}
    plain = {n: t.clone(memory_format=torch.contiguous_format) for n, t in ins.items()}
    assert _rows_only_launch(p, ins, to_user) and not _rows_only_launch(p, plain, to_user)
    row = _run(k, ins, False, monkeypatch)
    monkeypatch.setattr(tb, "WIDE_COLUMNS", True)
    with kcompiler._lock:
        kcompiler._memory.clear()
    ck = K.compile(k, "cuda")
    got = ck(**ins)
    torch.cuda.synchronize()
    assert any(L.rows_only for L in ck._fast.values())
    assert _bits(row) == _bits(got)
