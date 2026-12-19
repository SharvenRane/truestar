"""The float32 contract's matmul register tiles (kernel/cpu_mm32.py): mm32 and mm32_pnl give every
element the contract's bits (one float32 accumulator from +0.0, one fused multiply add per k in
order), compared bitwise with tests/cpu_acc_ref.py (exact rational arithmetic) on small shapes and
with the contract's scalar loop (cpu_wide.fma32, k in order) on shapes with several k blocks, in
every form: the panels of a packed block, the swapped roles of a weight read along k, a weight in
column panels read in place (two and four panels per tile), batched and strided operands, tails of
rows, columns and k, special values (inf, NaN, -0.0, subnormal, overflow), float64 and float32
results, at 1, 2 and 3 threads. The compiled kernels select the tiles (cpu_backend._Gen.mm32_chains)
and keep the bits of cpu_backend.TILE off."""

import math
import os
import tempfile

import pytest

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))
np = pytest.importorskip("numpy")
numba = pytest.importorskip("numba")
torch = pytest.importorskip("torch")

import cpu_acc_ref as R  # noqa: E402
from truestar.kernel import cpu_mm32 as MM  # noqa: E402
from truestar.kernel.cpu_wide import fma32 as _fma32  # noqa: E402
from truestar.kernel.cpu_math import erf64 as _erf64  # noqa: E402

SPECIAL = [math.nan, math.inf, -math.inf, 1e-40, -1e-40, 3e38, -3e38, 0.0, -0.0, 1e30]
_as = np.lib.stride_tricks.as_strided


@numba.njit(cache=True)
def _loop(a, b):
    """The contract's scalar loop: a [M, K], b [K, N] float32 (any strides)."""
    M, K = a.shape
    N = b.shape[1]
    out = np.empty((M, N), np.float32)
    for i in range(M):
        for j in range(N):
            acc = np.float32(0.0)
            for k in range(K):
                acc = _fma32(a[i, k], b[k, j], acc)
            out[i, j] = acc
    return out


def _want(a, b):
    """The contract's result: exact reference on small shapes, the scalar loop on large ones."""
    if a.shape[0] * b.shape[1] * a.shape[1] <= 20000:
        return R.matmul(a, b)
    return _loop(a, b)


def _data(shape, seed, special=False):
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape)
    if x.ndim and x.shape[-1]:
        x = x * 2.0 ** (6 * (np.arange(x.shape[-1]) % 5 - 2))
    x = x.astype(np.float32)
    if special and x.size >= 4 * len(SPECIAL):
        flat = x.reshape(-1)
        flat[g.choice(flat.size, len(SPECIAL), replace=False)] = SPECIAL
    return x


def _panels(w):
    """W [N, K] as column panels [ceil(N / 32), K, 32] (compiler/lower._cpu_weight_panels)."""
    n, k = w.shape
    nb = (n + 31) // 32
    p = np.zeros((nb * 32, k), np.float32)
    p[:n] = w
    return np.ascontiguousarray(p.reshape(nb, 32, k).transpose(0, 2, 1))


def _check(got, want, what):
    assert R.same_bits(got, want), (what, np.argwhere(got.astype(np.float32).view(np.int32)
                                                      != np.asarray(want, np.float32).view(np.int32))[:4])
    if got.dtype == np.float32:      # a NaN stored as the canonical quiet NaN
        nan = np.isnan(got)
        assert (got.view(np.int32)[nan] == 0x7FC00000).all(), what


@pytest.fixture(params=[1, 2, 3])
def threads(request):
    old = numba.get_num_threads()
    numba.set_num_threads(min(request.param, numba.config.NUMBA_NUM_THREADS))
    yield request.param
    numba.set_num_threads(old)


SHAPES = [(1, 1, 1), (3, 7, 5), (6, 33, 64), (7, 300, 70), (20, 19, 129), (64, 40, 10), (17, 0, 3),
          (2, 130, 3), (13, 257, 33), (40, 129, 65), (9, 520, 128)]


@pytest.mark.parametrize("m,k,n", SHAPES)
@pytest.mark.parametrize("layout", ["kn", "nk"])
@pytest.mark.parametrize("out", [np.float64, np.float32])
def test_mm32_bits(threads, m, k, n, layout, out):
    """Columns contiguous (packed panels) or the weight read along k (swapped roles from SWAP_MIN
    rows, packed panels below), with special values."""
    a = _data((m, k), m * 31 + k, special=True)
    w = _data((n, k), n * 7 + k + 1, special=True)
    if layout == "kn":
        bb = np.ascontiguousarray(w.T)
        B = _as(bb, (1, 1, 1, k, n), (0, 0, 0) + bb.strides)
    else:
        B = _as(w, (1, 1, 1, k, n), (0, 0, 0, w.strides[1], w.strides[0]))
    C = np.full((m, n), 7.0, out)
    MM.mm32(a.reshape(1, 1, m, k), B, C, 0, m)
    _check(C, _want(a, w.T), (m, k, n, layout))
    if k == 0:
        assert (C.astype(np.float32).view(np.int32) == 0).all()     # +0.0, never -0.0


@pytest.mark.parametrize("m,k,n", SHAPES)
@pytest.mark.parametrize("out", [np.float64, np.float32])
def test_mm32_pnl_bits(threads, m, k, n, out):
    """A weight in column panels read in place: four panels per tile at up to MV_ROWS rows, two
    above, the last panels one by one; k blocks of KC."""
    a = _data((m, k), m * 13 + k, special=True)
    w = _data((n, k), n * 5 + k + 2, special=True)
    C = np.full((m, n), 7.0, out)
    MM.mm32_pnl(a.reshape(1, 1, m, k), _panels(w), C, 0, m)
    _check(C, _want(a, w.T), (m, k, n))


def test_row_ranges_strides_and_batches(threads):
    """Rows q0 .. q0 + nr of three row axes, A with strided rows and k, B with one block per
    batch index (rows of one block grouped) and C with a row stride past its columns."""
    g = np.random.default_rng(5)
    big = g.standard_normal((2, 3, 9, 2 * 140)).astype(np.float32)
    A = big[..., ::2]                                   # k stride 8 bytes
    Bf = g.standard_normal((2, 1, 140, 75)).astype(np.float32)
    B = _as(Bf, (2, 3, 9, 140, 75), (Bf.strides[0], 0, 0, Bf.strides[2], Bf.strides[3]))
    q0, nr = 4, 40
    Cbig = np.zeros((nr, 80))
    C = Cbig[:, :75]
    MM.mm32(A, B, C, q0, nr)
    rows = A.reshape(54, 140)
    for i in range(nr):
        r = q0 + i
        want = _loop(rows[r:r + 1], Bf[r // 27, 0])
        _check(C[i:i + 1], want, i)
    # each row its own block of B (attention values per query)
    B2f = g.standard_normal((2, 3, 9, 140, 20)).astype(np.float32)
    C2 = np.zeros((54, 20), np.float32)
    MM.mm32(A, B2f, C2, 0, 54)
    for r in range(54):
        _check(C2[r:r + 1], _loop(rows[r:r + 1], B2f.reshape(54, 140, 20)[r]), r)


def test_order_and_fusion_matter():
    """Values whose float32 sum depends on the order and on the fused rounding: the tiles give the
    contract's (k in order, one rounding per product), not the float64 contract's."""
    T = 2.0 ** -24
    a = np.array([[1.0, T, T, 0.0], [-1.0, 1.0 + 2.0 ** -12, 0.0, 0.0], [3e38, 3e38, -3e38, 0.0],
                  [2.0 ** 24, 1.0, 1.0, 1.0]] * 6, np.float32)          # 24 rows: the swapped roles too
    w = np.ones((40, 4), np.float32)
    w[1] = [1.0, 1.0 + 2.0 ** -12, 1.0, 1.0]
    want = R.matmul(a, w.T)
    assert not R.same_bits(want, R.matmul(a, w.T, "float64"))
    for B in (_as(w, (1, 1, 1, 4, 40), (0, 0, 0, 4, 16)), _as(np.ascontiguousarray(w.T), (1, 1, 1, 4, 40),
                                                              (0, 0, 0, 160, 4))):
        C = np.empty((24, 40))
        MM.mm32(a.reshape(1, 1, 24, 4), B, C, 0, 24)
        _check(C, want, "order")
    C = np.empty((24, 40), np.float32)
    MM.mm32_pnl(a.reshape(1, 1, 24, 4), _panels(w), C, 0, 24)
    _check(C, want, "order pnl")


def test_mm32_refuses_other_dtypes():
    a = np.ones((1, 1, 2, 3))
    with pytest.raises(TypeError):
        MM.mm32(a, np.ones((1, 1, 1, 3, 2), np.float32), np.empty((2, 2)), 0, 2)


def test_rows_along_a_middle_axis(threads):
    """Attention values over [head, group, query = 1] rows: the tile's rows step along the group
    axis (the last row axis is 1 long), and the rows of one head share its block of B."""
    g = np.random.default_rng(9)
    P = g.standard_normal((3, 4, 1, 70)).astype(np.float32)
    V = g.standard_normal((3, 70, 32)).astype(np.float32)
    B = _as(V, (3, 4, 1, 70, 32), (V.strides[0], 0, 0, V.strides[1], V.strides[2]))
    for out in (np.float64, np.float32):
        C = np.empty((12, 32), out)
        MM.mm32(P, B, C, 0, 12)
        for r in range(12):
            _check(C[r:r + 1], _loop(P.reshape(12, 70)[r:r + 1], V[r // 4]), r)


def _abs_kernels():
    from truestar import kernel as K
    M, N, Kd = K.sym("M"), K.sym("N"), K.sym("Kd")
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    x, w, b = K.buffer("x", (M, Kd)), K.buffer("w", (Kd, N)), K.buffer("b", (N,))
    kn = K.kernel("abs_kn", [K.output("y", (i, j), K.reduce_sum(r, K.abs_(x[i, r]) * w[r, j]) + b[j])])
    x2, w2 = K.buffer("x", (M, Kd)), K.buffer("w", (N, Kd))
    nk = K.kernel("abs_nk", [K.output("y", (i, j), K.reduce_sum(r, K.abs_(x2[i, r]) * -w2[j, r]))])
    return kn, nk


@pytest.mark.parametrize("which", [0, 1])
def test_generated_float32_forms_of_a_computed_factor(monkeypatch, threads, which):
    """A matmul whose factor is computed (|x|, -w: not a plain load, so no shared kernel) runs in
    the generated vector and scalar forms with float32 accumulators, one fma32 per k in order: the
    bits of cpu_backend.TILE off and of the exact reference, with tails and special values."""
    from truestar import kernel as K
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    k = _abs_kernels()[which]
    fs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        fs.append(K.compile(k, "cpu"))
    old, new = fs
    assert "tiled contraction" in new.art.source and "_fma32(" in new.art.source
    assert "_wide(" not in new.art.source and "tiled contraction" not in old.art.source
    for (m, kd, n) in ((1, 5, 3), (7, 33, 130), (9, 64, 17), (5, 0, 4), (64, 70, 300)):
        a = _data((m, kd), m + kd, special=True)
        w = _data((kd, n) if which == 0 else (n, kd), n + 3, special=True)
        b = _data((n,), 5)
        args = dict(x=torch.from_numpy(a), w=torch.from_numpy(w))
        if which == 0:
            args["b"] = torch.from_numpy(b)
            want = R.add32(_want(np.abs(a), w), b)
        else:
            want = _want(np.abs(a), -w.T)
        y0, y1 = old(**args).numpy(), new(**args).numpy()
        assert R.same_bits(y1, y0), (m, kd, n)
        assert R.same_bits(y1, want), (m, kd, n)


# ----------------------------------------------------------------------------- the fused epilogue

@numba.njit(cache=True)
def _gelu_scalar(a, out):
    for i in range(a.size):
        x = a[i]
        out[i] = np.float32((0.5 * x) * (1.0 + _erf64(np.float64(x) * 0.7071067811865475)))    # cpu_math.erf


def _ep_want(a, w, b, ep):
    """float32(C + bias) (exact reference), then the scalar erf GELU of it for ep 1."""
    x = R.add32(_want(a, w.T), b)
    if ep == 0:
        return x
    g = np.empty_like(x)
    _gelu_scalar(x.reshape(-1), g.reshape(-1))
    return g


@pytest.mark.parametrize("m,k,n", SHAPES + [(64, 256, 1024), (5, 64, 300)])
@pytest.mark.parametrize("ep", [0, 1])
@pytest.mark.parametrize("layout", ["plain", "bias_strided", "rows_wide", "cols_strided"])
def test_mm32_pnl_ep_bits(threads, m, k, n, ep, layout):
    """Fails before (no mm32_pnl_ep): mm32_pnl with a linear layer's bias add (ep 0) and the erf
    GELU of that float32 value (ep 1) applied in its tasks: the bits of the contract's result plus
    the bias rounded once, and of the scalar GELU of it, a NaN as the canonical quiet NaN, at every
    form (four panel tiles at few rows, two panel tiles, the last panels one by one, K = 0; the
    bias added by the tiles' store on whole blocks of a contiguous bias, else by _ep_block: a
    strided bias, rows of C wider than N, columns of C strided), with special values in the input,
    the weight and the bias."""
    a = _data((m, k), m * 17 + k, special=True) * np.float32(0.125)
    w = _data((n, k), n * 3 + k + 5, special=True)
    b = _data((n,), n + 9, special=n >= 4 * len(SPECIAL))
    if layout == "bias_strided":
        bb = np.zeros(2 * n, np.float32)
        bb[::2] = b
        b = bb[::2]
    if layout == "rows_wide":
        big = np.full((m, n + 19), 7.0, np.float32)
        C = big[:, 3:3 + n]
    elif layout == "cols_strided":
        big = np.full((n, m), 7.0, np.float32)
        C = big.T
    else:
        C = np.full((m, n), 7.0, np.float32)
    MM.mm32_pnl_ep(a.reshape(1, 1, m, k), _panels(w), C, 0, m, b, ep)
    _check(np.ascontiguousarray(C), _ep_want(a, w, b, ep), (m, k, n, ep, layout))
    if layout == "rows_wide":
        assert (big[:, :3] == 7.0).all() and (big[:, 3 + n:] == 7.0).all()


def test_mm32_pnl_ep_refuses_other_forms():
    a = np.zeros((2, 3), np.float32)
    P = _panels(np.zeros((4, 3), np.float32))
    with pytest.raises(TypeError):
        MM.mm32_pnl_ep(a.reshape(1, 1, 2, 3), P, np.zeros((2, 4)), 0, 2, np.zeros(4, np.float32), 1)
    with pytest.raises(TypeError):
        MM.mm32_pnl_ep(a.reshape(1, 1, 2, 3), P, np.zeros((2, 4), np.float32), 0, 2, np.zeros(3, np.float32), 1)
    with pytest.raises(TypeError):
        MM.mm32_pnl_ep(a.reshape(1, 1, 2, 3), P, np.zeros((2, 4), np.float32), 0, 2, np.zeros(4, np.float32), 2)


def _kernel_sources(cp):
    return [getattr(getattr(s, "ck", None), "source", "") or "" for _, s in cp.plan.all_steps()]


@pytest.mark.parametrize("N,K,rows,act", [(1024, 256, (64,), "gelu"), (70, 40, (9,), "gelu"), (10, 96, (64,), None),
                                          (33, 20, (5,), "gelu"), (300, 64, (2,), "gelu")])
def test_compiled_linear_fuses_bias_and_gelu(monkeypatch, threads, N, K, rows, act):
    """Fails before: a compiled float32 linear (weight in panels) followed by torch's erf GELU runs
    as one call of cpu_mm32.mm32_pnl_ep(..., 1) and a linear alone as mm32_pnl_ep(..., 0), no
    loop of its own; the outputs keep the bits of cpu_backend.TILE off and of the exact reference,
    special values included (cpu_backend.TILE off stores a NaN with its sign: same_bits). With vector math off (cpu_backend.VEXP off) the GELU stays in the
    generated loop (its scalar erf), the bias add fused or not, and the bits are the same."""
    from truestar import ir
    from truestar import kernel as K_
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    torch.manual_seed(N + K)
    layers = [torch.nn.Linear(K, N)] + ([torch.nn.GELU()] if act else [])
    m = torch.nn.Sequential(*layers).eval()
    with torch.no_grad():
        m[0].weight.view(-1)[:4] = torch.tensor([-0.0, 1e-42, 2.5e20, -1e-45])
        m[0].bias.view(-1)[:3] = torch.tensor([math.nan, -0.0, 1e-40])[:min(3, N)]
    x = torch.randn(*rows, K)
    x.view(-1)[:3] = torch.tensor([-0.0, 1e-41, math.inf])
    prog = ir.import_module(m, (x,))
    outs, srcs = [], []
    for tile, vexp in (("0", "1"), ("1", "1"), ("1", "0")):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        monkeypatch.setattr("truestar.kernel.cpu_backend.VEXP", vexp != "0")
        K_.clear_memory_cache()
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
        srcs.append("\n".join(_kernel_sources(cp)))
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    monkeypatch.setattr("truestar.kernel.cpu_backend.VEXP", True)
    code = 1 if act else 0
    assert "_mm.mm32_pnl_ep(" in srcs[1]
    assert f", {code})" in srcs[1].split("_mm.mm32_pnl_ep(")[1].split("\n")[0], srcs[1]
    assert "numba.prange(" not in srcs[1].split("def kern")[1]
    assert "mm32_pnl_ep" not in srcs[0]
    if act:
        assert "_mm.mm32_pnl_ep(" not in srcs[2] or ", 1)" not in srcs[2].split("_mm.mm32_pnl_ep(")[1].split("\n")[0]
    # cpu_backend.TILE off stores a NaN as it comes (0xFFC00000 from inf - inf): equal NaN positions
    assert R.same_bits(outs[1].numpy(), outs[0].numpy())
    assert torch.equal(outs[1].view(torch.int32), outs[2].view(torch.int32))
    w = m[0].weight.detach().numpy()
    b = m[0].bias.detach().numpy()
    want = _ep_want(x.reshape(-1, K).numpy(), w, b, code).reshape(outs[1].shape)
    _check(outs[1].numpy(), want, (N, K, rows))


@pytest.mark.parametrize("m,k,n", [(64, 1024, 10), (25, 70, 16), (30, 50, 80), (9, 20, 1), (13, 3, 47), (100, 33, 7)])
@pytest.mark.parametrize("out", [np.float64, np.float32, "ep0", "ep1"])
def test_half_panel_tile_bits(threads, m, k, n, out):
    """Fails before (no half panel tile MM._th): a last panel of at most 16 columns (a classifier
    head) runs in tiles of up to MH rows by 16 columns; its outputs keep the contract's bits (and
    the fused epilogue's), whole (16 columns: the direct store, the bias in the store) or partial
    (through the accumulators' buffer), with row tails and special values."""
    assert MM.MH == 12 and MM._th is not None
    a = _data((m, k), m * 7 + k, special=True) * np.float32(0.25)
    w = _data((n, k), n * 11 + k + 1, special=True)
    P = _panels(w)
    if out in ("ep0", "ep1"):
        b = _data((n,), n + 2)
        C = np.full((m, n), 7.0, np.float32)
        MM.mm32_pnl_ep(a.reshape(1, 1, m, k), P, C, 0, m, b, int(out[2]))
        _check(C, _ep_want(a, w, b, int(out[2])), (m, k, n, out))
    else:
        C = np.full((m, n), 7.0, out)
        MM.mm32_pnl(a.reshape(1, 1, m, k), P, C, 0, m)
        _check(C, _want(a, w.T), (m, k, n))


_SWAP_MANY_ROWS = """
import sys
import numpy as np
import numba
from truestar.kernel import cpu_mm32 as MM
numba.set_num_threads(min(int(sys.argv[1]), numba.config.NUMBA_NUM_THREADS))
m, k, n = 2048, 32, 128
g = np.random.default_rng(0)
a = g.standard_normal((m, k)).astype(np.float32)
w = g.standard_normal((n, k)).astype(np.float32)
B = np.lib.stride_tricks.as_strided(w, (1, 1, 1, k, n), (0, 0, 0, w.strides[1], w.strides[0]))
first = None
for _ in range(20):
    C = np.zeros((m, n), np.float32)
    MM.mm32(a.reshape(1, 1, m, k), B, C, 0, m)
    junk = [np.ones(1000) for _ in range(200)]      # heap traffic: a write past a buffer aborts
    first = C if first is None else first
    assert first.view(np.int32).tobytes() == C.view(np.int32).tobytes()
np.save(sys.argv[2], first)
"""


@pytest.mark.parametrize("nth", [1, 2])
def test_swapped_roles_with_many_row_blocks_stay_in_their_scratch(nth, tmp_path):
    """2048 rows against a weight read along k take the swapped roles with 32 blocks of A's rows:
    a chunk's accumulators are 32 x MR rows of S, more than SR. S was SR rows and the tiles wrote
    past it (the heap corrupted: memory_recompute's training step aborted with "double free or
    corruption"). Run in a child process, so a corrupted heap fails this test and not the session."""
    import subprocess
    import sys
    assert MM._swap_rows(32) >= 32 * MM.MR and MM._swap_rows(1) == MM.SR
    src = tmp_path / "swap.py"
    src.write_text(_SWAP_MANY_ROWS)
    out = tmp_path / "c.npy"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in [os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"), os.environ.get("PYTHONPATH")] if p))
    r = subprocess.run([sys.executable, str(src), str(nth), str(out)], env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    g = np.random.default_rng(0)
    a = g.standard_normal((2048, 32)).astype(np.float32)
    w = g.standard_normal((128, 32)).astype(np.float32)
    _check(np.load(out), _loop(a, np.ascontiguousarray(w.T)), "swap 2048 rows")
