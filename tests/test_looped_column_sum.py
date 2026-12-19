"""A looped column reduction (a bias gradient: 8192 x 512 summed over its 8192 rows) runs
triton_backend.LOOPED_COLUMN_ROWS rows per program, each row computed by its own copy of the one row
program: the same bits as one row per program, fewer programs and shared memory sectors.

tel's out_proj bias gradient was a looped kernel with one column per program at 178 GB/s (47 to 65
us of its training step)."""

from __future__ import annotations

import os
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
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


@pytest.fixture(autouse=True)
def _row_programs(monkeypatch):
    # these tests are about the row programs; a column sum now runs wide where it can
    # (triton_backend.wide_columns, tests/test_wide_column_sum.py, which checks it against them)
    monkeypatch.setattr(tb, "WIDE_COLUMNS", False)


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return t.reshape(-1).numpy().tobytes()


def _colsum(R, C, dt, op="sum"):
    """y[c] = op over r of a[r, c]: the reduced axis strides over the rows of the kernel."""
    r, c = K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (R, C), dt)
    return K.kernel("colsum", [K.output("y", (c,), kir.Reduce(op, r, kir.Load(a, (r, c))), dt)])


def _colsum_mid(B, R, C, dt):
    """y[b, c] = sum over r of a[b, r, c] (a batch of column sums)."""
    b, r, c = K.axis("b", B), K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (B, R, C), dt)
    return K.kernel("colsum3", [K.output("y", (b, c), kir.Reduce("sum", r, kir.Load(a, (b, r, c))), dt)])


def _colstats(R, C, dt):
    """Two column reductions and a row expression of both: sum(a) / R + max(a * a)."""
    r, c = K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (R, C), dt)
    x = kir.Load(a, (r, c))
    e = kir.Reduce("sum", r, x) / float(R) + kir.Reduce("max", r, x * x)
    return K.kernel("colstats", [K.output("y", (c,), e, dt)])


def _rowsum(R, C, dt):
    """y[r] = sum over c of a[r, c]: contiguous rows, the one row program as before."""
    r, c = K.axis("r", R), K.axis("c", C)
    a = K.buffer("a", (R, C), dt)
    return K.kernel("rowsum", [K.output("y", (r,), kir.Reduce("sum", c, kir.Load(a, (r, c))), dt)])


def _plan(k):
    return tb.plan(kir.canonicalize(k)[0])


def test_a_looped_column_sum_runs_four_rows_per_program():
    assert tb.LOOPED_COLUMN_ROWS == 4
    for k in (_colsum(8192, 512, "bfloat16"), _colsum_mid(3, 6000, 130, "float32"),
              _colstats(5000, 37, "float32")):
        p = _plan(k)
        assert tb.config_kind(p, {}) == "tile_looped"
        assert tb.looped_rows(p) == 4, k.name
        src, _ = tb.generate(kir.canonicalize(k)[0], {})
        loop = src.split("def kern_loop")[1]
        assert "pid_r * 4 + 3" in loop and "BR + tl.arange(0, BR)" in loop
    # a row sum (the reduced axis is the last, contiguous one) keeps one row per program
    p = _plan(_rowsum(64, 100000, "float32"))
    assert tb.config_kind(p, {}) == "tile_looped" and tb.looped_rows(p) == 1


def test_an_order_free_column_sum_keeps_one_row_per_program():
    # osum and bsum carry their own looped emitters; the four row form has none for them (a bsum
    # column sum reached it and raised KeyError 'bsum' on the L40S and the A10G before this rule)
    for op in ("osum", "bsum"):
        k = _colsum(9000, 64, "float32", op)
        p = _plan(k)
        assert tb.looped_rows(p) == 1, op
        src, _ = tb.generate(kir.canonicalize(k)[0], {})
        assert "pid_r * 4 + 3" not in src, op


def test_the_looped_column_launch_takes_a_quarter_of_the_programs():
    # the launch plan is host code: it runs on a CPU box without Triton (the grid as triton.cdiv gives it)
    for k, rows in ((_colsum(8192, 512, "bfloat16"), 512), (_colsum(5000, 37, "float32"), 37)):
        ck = kir.canonicalize(k)[0]
        p = tb.plan(ck)

        class M:
            kern_loop = object()
        fn, grid, args, meta = tb.prepare(M, ck, p, {})
        assert grid == ((rows + 3) // 4, 1) and meta["BR"] == 1, (k.name, grid)


def _run(k, x, nrows, monkeypatch):
    monkeypatch.setattr(tb, "LOOPED_COLUMN_ROWS", nrows)
    with kcompiler._lock:
        kcompiler._memory.clear()           # the in process artifacts are keyed by the kernel, not the source
    ck = K.compile(k, "cuda")
    assert ("pid_r * 4 + 3" in ck.art.source) == (nrows == 4)     # the program under test
    y = ck(a=x)
    torch.cuda.synchronize()
    return y


CASES = [
    ("bf16 8192x512", lambda: _colsum(8192, 512, "bfloat16"), (8192, 512), torch.bfloat16),
    ("fp32 8192x512", lambda: _colsum(8192, 512, "float32"), (8192, 512), torch.float32),
    ("bf16 32768x1536", lambda: _colsum(32768, 1536, "bfloat16"), (32768, 1536), torch.bfloat16),
    ("fp32 5000x37 (rows not a multiple of 4)", lambda: _colsum(5000, 37, "float32"), (5000, 37), torch.float32),
    ("fp32 4097x1 (one row)", lambda: _colsum(4097, 1, "float32"), (4097, 1), torch.float32),
    ("bf16 batch of 3, 6000x130", lambda: _colsum_mid(3, 6000, 130, "bfloat16"), (3, 6000, 130), torch.bfloat16),
    ("fp32 sum and max, 5000x37", lambda: _colstats(5000, 37, "float32"), (5000, 37), torch.float32),
    ("fp32 max, 9000x70", lambda: _colsum(9000, 70, "float32", "max"), (9000, 70), torch.float32),
]


@gpu
@pytest.mark.parametrize("name,mk,shape,dt", CASES, ids=[c[0] for c in CASES])
def test_gpu_four_rows_per_program_keep_the_bits_of_one(name, mk, shape, dt, monkeypatch):
    g = torch.Generator().manual_seed(7)
    x = (torch.randn(shape, generator=g) * 4 + 0.25).to(dt).cuda()
    k = mk()
    one = _run(k, x, 1, monkeypatch)
    four = _run(k, x, 4, monkeypatch)
    assert _bits(one) == _bits(four), name
    # and a second build and call: the same bits (deterministic)
    again = _run(k, x, 4, monkeypatch)
    assert _bits(again) == _bits(four)
    # against float64: the kernels were checked on their first call; a coarse sanity bound here
    ref = x.double().sum(dim=-2) if "max" not in name else None
    if ref is not None and "sum and max" not in name:
        tol = 2e-2 if dt == torch.bfloat16 else 1e-4
        assert torch.allclose(four.double(), ref.to(four.dtype).double(), rtol=tol, atol=tol * shape[-2] ** 0.5)
