"""Batch invariance of every GEMM path in the default mode (2026-11-29, launchpath; 0.2 release
blocker): the same input rows give the same output bits at 1, 3 and 64 rows, whichever path runs
them: the Triton contraction, Lumen's float32 GEMM (strict and TF32), the bound launch of a verified
signature, the library slot whose duel picks between the two, and a compiled program.

By rule, not by luck:
* a contraction's K walk (BK, KTAIL, the K chunks and the split K along them) is a function of the
  weight and the operand class in every mode, so the row count only picks the tile
  (triton_backend.generate, frozen_walk, det_k_chunk);
* the library duel is keyed without the rows and timed at kernel.compiler.DUEL_ROWS rows, so one
  weight takes one side at every batch size (Lumen and Triton give different bits).
CPU tests check the rule on the plans; CUDA tests check the bits.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_batchinv_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import compiler as KC  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

ROWS = (1, 3, 64)
SHAPES = ((2048, 1024), (1000, 2048), (96, 256))      # (N, K): the MLP's, and a small one


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


@pytest.fixture(autouse=True)
def _precision():
    if not torch.cuda.is_available():
        yield
        return
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    yield
    torch.backends.cuda.matmul.fp32_precision = prev


# ----------------------------------------------------------------------------- the rule (CPU)


def _linear_graph(N, Kd, dtype, fold=False):
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, Kd) if fold else (K.sym("M"), Kd), dtype)
    w = g.input("w", (N, Kd), dtype)
    (_, kern), = g.fuse({"y": x @ g.transpose(w, 0, 1)})
    return kern


@pytest.mark.parametrize("dtype,tf32", [("float32", False), ("float32", True), ("bfloat16", False)])
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("N,Kd", [(2048, 1024), (1000, 2048), (4096, 4096), (96, 256)])
def test_the_default_k_walk_follows_the_weight_not_the_rows(dtype, tf32, fold, N, Kd):
    """Fails before: the default mode heuristic took BK 32 at 3 rows and BK 16 at 64, and split K
    by the row count."""
    opts = {"allow_tf32": True} if tf32 else {}
    p = tb.generate(ir.canonicalize(_linear_graph(N, Kd, dtype, fold))[0], opts)[1]
    sym = tb.coarse_symbols(p)
    assert sym, "a symbolic row count"
    def walk(c):
        # BK, KTAIL, and the K split: along fixed K chunks (kchunk) the program count is a launch
        # choice with the same bits (det_k_chunk), else SPLIT_K itself is part of the order
        return (c["BK"], c["KTAIL"], ("chunks", p.kchunk) if getattr(p, "kchunk", 0) else c["SPLIT_K"])
    walks = {walk(tb.default_config(p, {s: (M if s == sym[0] else 1) for s in sym}))
             for M in (1, 2, 3, 8, 16, 17, 33, 64, 65, 128, 512, 4096)}
    assert len(walks) == 1, walks


# ----------------------------------------------------------------------------- the bits (CUDA)


def _kern(n, k, tag, relu=True, dtype="float32"):
    x, w, b = (kir.buffer("x", (K.sym("M"), k), dtype), kir.buffer("w", (n, k), dtype),
               kir.buffer("bias", (n,), dtype))
    m_, n_, k_ = K.axis("m", K.sym("M")), K.axis("n", n), K.axis("k", k)
    s = kir.reduce_sum(k_, x[m_, k_] * w[n_, k_]) + b[n_]
    if relu:
        s = kir.maximum(s, 0.0)
    return kir.kernel(f"bi_{tag}_{n}_{k}", [kir.output("y", (m_, n_), s)])


def _operands(n, k, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + n + k)
    A = torch.randn(64, k, device="cuda", generator=g).to(dtype)
    W = torch.randn(n, k, device="cuda", generator=g).to(dtype)
    b = torch.randn(n, device="cuda", generator=g).to(dtype)
    return A, W, b


def _rows_equal(outs):
    r0 = outs[ROWS[0]]
    for M in ROWS[1:]:
        r = min(M, ROWS[0])
        assert torch.equal(outs[M][:r], r0[:r]), f"row 0 differs between {ROWS[0]} and {M} rows"
    assert torch.equal(outs[64][:3], outs[3][:3]), "rows 0 to 2 differ between 3 and 64 rows"


def _run(make, A, W, b, bound=False):
    outs = {}
    for M in ROWS:
        fn = make()
        x = A[:M].contiguous()
        y = fn(x, W, b)
        if bound:
            fn.run_args([x, W, b])
            y = fn.run_args([x, W, b])
            assert next(iter(fn._fast.values())).go is not None
        outs[M] = y
    return outs


@cuda
@pytest.mark.parametrize("dtype,tf32", [("float32", False), ("float32", True), ("bfloat16", False)])
@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("bound", [False, True])
def test_triton_rows_are_batch_invariant(dtype, tf32, n, k, bound):
    if tf32:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
    A, W, b = _operands(n, k, getattr(torch, dtype))
    opts = {"allow_tf32": True} if tf32 else {}
    _rows_equal(_run(lambda: K.compile(_kern(n, k, f"t{int(tf32)}{dtype[0]}", dtype=dtype), "cuda", library=False, **opts),
                     A, W, b, bound))


@cuda
@pytest.mark.parametrize("tf32", [False, True])
@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("bound", [False, True])
def test_lumen_rows_are_batch_invariant(tf32, n, k, bound):
    if tf32:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
    A, W, b = _operands(n, k, torch.float32)
    opts = {"allow_tf32": True} if tf32 else {}
    _rows_equal(_run(lambda: K.compile(_kern(n, k, f"l{int(tf32)}"), "cuda", _config={"LIB": 1}, **opts),
                     A, W, b, bound))


@cuda
@pytest.mark.parametrize("n,k", SHAPES[:2])
def test_the_library_slot_takes_one_side_at_every_row_count(monkeypatch, n, k):
    """Fails before: the duel ran at the call's rows and was keyed by their bucket, so a duel that
    Lumen wins at 64 rows and Triton at 1 and 3 (as on the G14, 2026-11-29) gave the same row two
    sets of bits. Here the timing is replaced by that outcome: Lumen wins from 32 rows."""
    real = KC.CompiledKernel._duel

    def duel(self, got, L, int_prefix, cfg, form, canon, mats):
        _, rec = real(self, got, L, int_prefix, cfg, form, canon, mats)
        rows = int(mats[0].shape[0])
        return {"LIB": int(rows >= 32)}, rec
    monkeypatch.setattr(KC.CompiledKernel, "_duel", duel)
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_duel_"))
    A, W, b = _operands(n, k, torch.float32, seed=5)
    outs = {}
    for M in ROWS:
        fn = K.compile(_kern(n, k, "d"), "cuda", library=True)
        outs[M] = fn(A[:M].contiguous(), W, b)
    _rows_equal(outs)


@cuda
@pytest.mark.parametrize("path", ["call", "bound", "slot"])
@pytest.mark.parametrize("M", [3, 64])
def test_a_misaligned_operand_keeps_the_lumen_bits(monkeypatch, path, M):
    """Fails before: a call whose A is 4 bytes past a 16 byte boundary (a row slice of a larger
    tensor) took the Triton launch after the slot chose Lumen, so its rows had other bits than the
    same rows at an aligned address. Now the operand is copied to an aligned place and Lumen runs."""
    n, k = 96, 256
    if path == "slot":
        real = KC.CompiledKernel._duel

        def duel(self, *a, **kw):
            _, rec = real(self, *a, **kw)
            return {"LIB": 1}, rec
        monkeypatch.setattr(KC.CompiledKernel, "_duel", duel)
        monkeypatch.setenv("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_align_"))
        fn = K.compile(_kern(n, k, f"al{M}"), "cuda", library=True)
    else:
        fn = K.compile(_kern(n, k, f"af{M}"), "cuda", _config={"LIB": 1})
    A, W, b = _operands(n, k, torch.float32, seed=21)
    x = A[:M].contiguous()
    want = fn(x, W, b)
    if path == "bound":
        fn.run_args([x, W, b])
        assert torch.equal(fn.run_args([x, W, b]), want)
    big = torch.empty(M * k + 1, device="cuda")
    shifted = big[1:].view(M, k)
    shifted.copy_(x)
    assert shifted.data_ptr() % 16 != 0
    L = next(iter(fn._fast.values()))
    assert L.lib is not None, "the slot runs Lumen for this kernel"
    got = fn.run_args([shifted, W, b]) if path == "bound" else fn(shifted, W, b)
    assert torch.equal(got, want)
    assert all(F.alt is None for F in fn._fast.values()), "the Triton fallback ran"


class _MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = torch.nn.Linear(256, 512), torch.nn.Linear(512, 384), torch.nn.Linear(384, 96)

    def forward(self, x):
        return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


@cuda
@pytest.mark.parametrize("graphs", ["off", "auto"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_compiled_program_is_batch_invariant(graphs, dtype):
    from truestar import ir as tir
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    m = _MLP().eval()
    prog = tir.import_module(m, (torch.randn(4, 256),), dynamic_shapes=({0: torch.export.Dim("B", min=1, max=512)},))
    cp = compile_program(prog, "cuda", dtype, **({"graphs": "off"} if graphs == "off" else {}))
    A = torch.randn(64, 256, device="cuda", generator=torch.Generator(device="cuda").manual_seed(9))
    outs = {}
    for M in ROWS:
        x = [A[:M].contiguous()]
        ys = [cp(x)[0].clone() for _ in range(3)]       # verified call, recording, replay
        assert all(torch.equal(y, ys[0]) for y in ys)
        outs[M] = ys[0]
    _rows_equal(outs)
