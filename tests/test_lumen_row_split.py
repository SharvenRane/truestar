"""Outputs past Lumen's 32 bit offsets keep Lumen's bits (R21-L13, 2026-12-07).

Lumen's GEMM addresses its operands with 32 bit element offsets and refuses an M x N output that
reaches 2**31 elements. Before, the library slot's route rule then gave that weight to the Triton
launch, so a batch that pushed one output over the limit had other bits than the same rows in a
smaller batch. Now the slot cuts the call into row blocks under the limit and every row keeps the
bits of the unsplit Lumen GEMM.

A real output past 2**31 float32 elements needs 8 GB for the output alone, so these tests lower the
limit Lumen checks (``gemm_f32.I32_MAX`` and ``lumen.errors.I32_MAX``, module constants, patched by
the test only) to 2**15 - 1 and run 1024 x 64 outputs; the same code paths decide.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_rowsplit_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402

LIMIT = (1 << 15) - 1
N, KD, M = 64, 64, 1024          # M x N = 65536 outputs, past LIMIT; 64 rows (4096) are under it


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


@pytest.fixture(autouse=True)
def _ieee():
    if not torch.cuda.is_available():
        yield
        return
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    yield
    torch.backends.cuda.matmul.fp32_precision = prev


@pytest.fixture
def low_limit(monkeypatch):
    from truestar.lumen import errors, gemm_f32
    monkeypatch.setattr(gemm_f32, "I32_MAX", LIMIT)
    monkeypatch.setattr(errors, "I32_MAX", LIMIT)
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_rowsplit_"))
    return LIMIT


def _kern(tag, residual=False):
    x, w, b = (kir.buffer("x", (K.sym("M"), KD), "float32"), kir.buffer("w", (N, KD), "float32"),
               kir.buffer("bias", (N,), "float32"))
    m_, n_, k_ = K.axis("m", K.sym("M")), K.axis("n", N), K.axis("k", KD)
    s = kir.reduce_sum(k_, x[m_, k_] * w[n_, k_]) + b[n_]
    if residual:
        r = kir.buffer("r", (K.sym("M"), N), "float32")
        s = s + r[m_, n_]
    s = kir.maximum(s, 0.0)
    return kir.kernel(f"rowsplit_{tag}", [kir.output("y", (m_, n_), s)])


def _operands(seed=0, residual=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    A = torch.randn(M, KD, device="cuda", generator=g)
    W = torch.randn(N, KD, device="cuda", generator=g)
    b = torch.randn(N, device="cuda", generator=g)
    R = torch.randn(M, N, device="cuda", generator=g) if residual else None
    return A, W, b, R


def _sides(fn):
    return {src for _, c, src in fn.launch_configs() if c and c.get("LIB")}


@cuda
@pytest.mark.parametrize("bound", [False, True])
def test_an_output_past_the_offset_limit_keeps_the_lumen_rows(low_limit, bound):
    """The 1024 row call (past the lowered limit) gives, row for row, the bits of 64 row calls (under
    it, one Lumen GEMM each). Before: the 1024 row call took the Triton launch, other bits."""
    residual = False             # a residual add here is not a library form (fused by the Triton launch)
    A, W, b, R = _operands(seed=3, residual=residual)
    small = K.compile(_kern(f"s{int(residual)}", residual), "cuda", library=True)
    want = []
    for r in range(0, M, 64):
        args = [A[r:r + 64].contiguous(), W, b] + ([R[r:r + 64].contiguous()] if residual else [])
        want.append(small(*args))
    want = torch.cat(want)
    assert _sides(small) == {"library (Lumen only)"}
    big = K.compile(_kern(f"b{int(residual)}{int(bound)}", residual), "cuda", library=True)
    args = [A, W, b] + ([R] if residual else [])
    got = big(*args)
    if bound:
        big.run_args(args)
        got = big.run_args(args)
    assert _sides(big) == {"library (Lumen only)"}, list(big.launch_configs())
    assert torch.equal(got, want), "rows past the offset limit differ from the same rows in smaller batches"


@cuda
def test_a_transposed_left_factor_past_the_limit_keeps_the_row_order_bits(low_limit):
    """A left factor stored [K, M] (a transposed view) past the limit is copied to row order and split:
    the bits of the same rows in row order, 64 at a time."""
    A, W, b, _ = _operands(seed=4)
    small = K.compile(_kern("ts"), "cuda", library=True)
    want = torch.cat([small(A[r:r + 64].contiguous(), W, b) for r in range(0, M, 64)])
    At = A.t().contiguous().t()                   # [M, K] values, stored [K, M]
    assert At.stride(0) == 1
    big = K.compile(_kern("tb"), "cuda", library=True)
    assert torch.equal(big(At, W, b), want)
    assert _sides(big) == {"library (Lumen only)"}


# ------------------------------------------------------------- the memory plan of the split


def _km_form():
    from truestar.kernel import library
    m_, k_, n_ = K.axis("m", M), K.axis("k", KD), K.axis("n", N)
    return library.LibForm("a", (k_, m_), "b", (k_, n_), (m_,), n_, k_)


def _km_meta():
    return {"a": torch.empty(KD, M, device="meta"), "b": torch.empty(KD, N, device="meta")}


def test_the_memory_plan_counts_the_row_order_copy_of_the_split(low_limit):
    """CPU, meta tensors (the memory planner's question). A left factor stored [K, M] with M a
    multiple of 4 and K within one split chunk is read in place by Lumen (no _km_copy). Past the
    limit, _lumen's row block split copies it to row order first (_row_blocks), M x K float32
    elements the plan did not hold (DONE_V04_LOWS, "Not done"). Fails before: call_elems gave 0."""
    from truestar.kernel import library
    form, meta = _km_form(), _km_meta()
    A, B = meta["a"].t(), meta["b"]
    assert not library._km_copy(A, tf32=False) and library._past_offsets(A, B, None, None)
    assert library.covers(form, meta)
    assert library.call_elems(form, meta, 0) == M * KD
    # a row order factor past the limit: the split cuts views of it, no copy
    mk = library.LibForm("a", (form.a_axes[1], form.a_axes[0]), "b", form.b_axes, form.rows, form.n, form.k)
    assert library.call_elems(mk, {"a": torch.empty(M, KD, device="meta"), "b": meta["b"]}, 0) == 0


def test_under_the_limit_the_plan_holds_no_split_copy():
    """The same [K, M] factor under Lumen's real limit: read in place, nothing planned beside it."""
    from truestar.kernel import library
    assert library.call_elems(_km_form(), _km_meta(), 0) == 0


@cuda
def test_the_split_copy_fits_the_plan_on_the_device(low_limit):
    """What library.run allocates beside its output for the [K, M] factor past the limit, steady
    state (after one call: the first call of a process also tunes, a one time allocation), equals
    what call_elems plans; the old plan held 0 for it."""
    from truestar.kernel import library
    A, W, _, _ = _operands(seed=5)
    B = W.t().contiguous()                        # [K, N] in row order
    form = _km_form()
    canon = {"a": A.t().contiguous(), "b": B}     # the buffer is [K, M]: Lumen's km layout
    out = torch.empty(M, N, device="cuda")
    assert library.run(form, canon, out) is not None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    assert library.run(form, canon, out) is not None
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    planned = library.call_elems(form, canon, 0) * 4
    assert planned == M * KD * 4
    assert 0 < peak <= planned, (peak, planned)
    assert torch.equal(out, torch.cat([library.run(form, {"a": A[r:r + 64].t().contiguous(), "b": B},
                                                   torch.empty(64, N, device="cuda"))
                                       for r in range(0, M, 64)]))
