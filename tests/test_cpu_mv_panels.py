"""Linear weights in column panels (compiler/lower._cpu_weight_panels): the constant weight W [N, K] of
a CPU float32 linear layer at few rows is stored at compile time as [ceil(N / 32), K, 32] float32,
W[n, k] at [n // 32, k, n % 32], and kernel/cpu_shared.contract_pnl reads each panel in address order
(_mvp_ir: no transposes in registers). Every column must stay the plain sum: acc = 0.0, then for k in
order acc + float64(a[k]) * float64(w[n, k]) (an exact product, rounded once by the add), bit for bit,
on column tails, strided rows, special values, the copy back form (more rows, float64 rows), and in
compiled programs against cpu_backend.TILE off and through an export round trip."""

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from numpy.lib.stride_tricks import as_strided  # noqa: E402

from truestar.kernel import cpu_shared as S  # noqa: E402

SPECIAL = [np.inf, -np.inf, np.nan, -0.0, 1e-40, -1e-45, 3e38, -3e38]


def _plain(x, W):
    """The loop nest's sums in numpy float64: k in order, one rounding per add (exact products)."""
    x64 = x.astype(np.float64)
    W64 = W.astype(np.float64)
    acc = np.zeros((x.shape[0], W.shape[0]))
    with np.errstate(invalid="ignore", over="ignore"):
        for k in range(x.shape[1]):
            acc = acc + x64[:, k:k + 1] * W64[:, k][None, :]
    return acc


def _panels(W):
    N, K = W.shape
    nb = (N + S.PNL_W - 1) // S.PNL_W
    P = np.zeros((nb * S.PNL_W, K), W.dtype)
    P[:N] = W
    return np.ascontiguousarray(P.reshape(nb, S.PNL_W, K).transpose(0, 2, 1))


def _run(x, W, q0=0):
    R, K = x.shape
    A = as_strided(x, shape=(1, 1, R, K), strides=(0, 0, x.strides[0], x.strides[1]))
    C = np.full((R - q0, W.shape[0]), 7.0)
    S.contract_pnl(A, _panels(W), C, q0, R - q0)
    return C


def _same(c, ref, case=None):
    """Bit for bit, a NaN as a NaN."""
    assert np.array_equal(np.isnan(c), np.isnan(ref)), case
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64)), case


def test_panel_width_matches_the_lowering():
    from truestar.compiler import lower
    assert lower.PNL_W == S.PNL_W == 32 and lower.PNL_ROWS == S.TILE_ROWS


@pytest.mark.parametrize("R", [1, 2, 3, 5])
@pytest.mark.parametrize("K,N", [(256, 2048), (256, 704), (512, 1000), (16, 33), (7, 75), (1, 64), (300, 32)])
def test_every_column_is_the_plain_sum_bit_for_bit(R, K, N):
    rng = np.random.default_rng(K * 1000 + N + R)
    # wide exponent range, so a reordered or fused sum would show in the bits
    x = (rng.standard_normal((R, K)) * np.exp2(rng.integers(-20, 20, (R, K)))).astype(np.float32)
    W = (rng.standard_normal((N, K)) * np.exp2(rng.integers(-20, 20, (N, K)))).astype(np.float32)
    _same(_run(x, W), _plain(x, W), (R, K, N))


def test_in_place_form_and_copy_back_form_are_chosen_by_rows_and_dtype():
    rng = np.random.default_rng(3)
    K, N = 64, 96
    W = rng.standard_normal((N, K)).astype(np.float32)
    P = _panels(W)
    for R, dt, want in ((1, np.float32, True), (3, np.float32, True), (4, np.float32, False),
                        (1, np.float64, False)):
        x = rng.standard_normal((R, K)).astype(dt)
        A = as_strided(x, shape=(1, 1, R, K), strides=(0, 0, x.strides[0], x.strides[1]))
        C = np.empty((R, N))
        assert S.pnl_ok(A, P, C, R) == want
        S.contract_pnl(A, P, C, 0, R)
        _same(C, _plain(x, W))
    x = rng.standard_normal((1, K)).astype(np.float32)
    A = as_strided(x, shape=(1, 1, 1, K), strides=(0, 0, x.strides[0], x.strides[1]))
    assert not S.pnl_ok(A, np.ascontiguousarray(P[:, :, :16]), np.empty((1, N)), 1)   # other widths
    assert not S.pnl_ok(A, P, np.empty((1, 2 * N)), 1)           # panels short of C's columns


def test_strided_rows_and_an_offset_row_range():
    rng = np.random.default_rng(7)
    xb = rng.standard_normal((6, 600)).astype(np.float32)
    x = xb[::2, ::2]                     # k strided in A, rows strided
    W = rng.standard_normal((140, 300)).astype(np.float32)
    got = _run(x, W, q0=1)               # rows 1 and 2
    _same(got, _plain(x, W)[1:])


@pytest.mark.parametrize("N", [64, 75, 2048])      # serial, serial with a tail panel, parallel
def test_special_values(N):
    rng = np.random.default_rng(N)
    K = 40
    for trial in range(4):
        x = rng.standard_normal((1, K)).astype(np.float32)
        W = rng.standard_normal((N, K)).astype(np.float32)
        x[0, rng.integers(0, K, 3)] = rng.choice(SPECIAL, 3)
        W.reshape(-1)[rng.integers(0, N * K, 40)] = rng.choice(SPECIAL, 40)
        if trial == 3:
            x[:] = -0.0                  # every product -0.0 or +0.0: the sums from 0.0 stay +0.0
        _same(_run(x, W), _plain(x, W), (N, trial))


def _linear_program(N, K, rows, bias=True, seed=0):
    from truestar import ir
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(K, N, bias=bias), torch.nn.SiLU()).eval()
    with torch.no_grad():
        m[0].weight.view(-1)[:4] = torch.tensor([-0.0, 1e-42, 2.5e20, -1e-45])
    x = torch.randn(*rows, K)
    x.view(-1)[:2] = torch.tensor([-0.0, 1e-41])
    return ir.import_module(m, (x,)), m, x


def _panel_consts(cp):
    return [t for t in cp.plan.template if isinstance(t, torch.Tensor) and t.dim() == 3
            and t.shape[2] == S.PNL_W]


@pytest.mark.parametrize("acc", ["float32", "float64"])
@pytest.mark.parametrize("rows,panels", [((1,), True), ((1, 3), True), ((2, 2), False), ((64,), False)])
def test_lowering_stores_few_row_linear_weights_in_panels(monkeypatch, rows, panels, acc):
    """A float32 linear at fewer than 4 rows keeps its weight as panels holding the float32 values
    (columns past N zero); 4 rows or more keep the plain weight under the float64 contract, and take
    the panels too under the float32 contract (kernel/cpu_mm32.mm32_pnl reads them at every row
    count)."""
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    panels = panels or acc == "float32"
    N, K = 75, 36                  # a shape of no other test: its kernels compile here
    prog, m, x = _linear_program(N, K, rows, seed=len(rows))
    cp = compile_program(prog, "cpu", "float32")
    cp([x])
    got = _panel_consts(cp)
    if not panels:
        assert got == []
        return
    assert len(got) == 1 and got[0].dtype == torch.float32
    want = torch.from_numpy(_panels(m[0].weight.detach().float().numpy()))
    assert torch.equal(got[0].view(torch.int32), want.view(torch.int32))


@pytest.mark.parametrize("acc", ["float32", "float64"])
@pytest.mark.parametrize("N,K,rows,bias", [(1000, 512, (1,), True), (704, 256, (1, 1), False), (40, 24, (3,), True),
                                           (70, 40, (9,), True)])
def test_compiled_linear_on_panels_same_bits(monkeypatch, N, K, rows, bias, acc):
    """A compiled linear at batch 1 calls contract_pnl (under the float32 contract
    kernel/cpu_mm32.mm32_pnl, at any batch) and gives the bits of cpu_backend.TILE off, which reads the
    same panels per element, and of the float64 reference rounded within its bar."""
    from truestar import kernel as K_
    from truestar.compiler import compile_program
    from truestar.kernel import cpu_mm32 as MM
    if acc == "float64" and rows[0] >= 4:
        pytest.skip("the float64 contract keeps the plain weight from 4 rows")
    monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    reg, name = (S._REG, "contract_pnl") if acc == "float64" else (MM._REG, "mm32_pnl_c1")   # C: float32
    prog, m, x = _linear_program(N, K, rows, bias, seed=N + K)
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        if tile == "1":
            K_.clear_memory_cache()     # load the kernels again: their imports register what they call
            monkeypatch.delitem(reg, name, raising=False)
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    assert name in reg
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    with torch.no_grad():
        ref = m.double()(x.double())
    ok = torch.isfinite(ref)
    assert torch.allclose(new.double()[ok], ref[ok], rtol=1e-5, atol=1e-5)


def test_panels_survive_export_and_the_compile_cache(tmp_path, monkeypatch):
    """A program with panel constants: its exported artifact compiles to the same panels and output
    bits, and a compile cache record of it is rechecked and agrees (TS1355)."""
    from truestar import compile_cache as CC
    from truestar import kernel as K_
    from truestar.compiler import compile_program
    from truestar.ir import serialize as SER
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("TRUESTAR_COMPILE_CACHE", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    monkeypatch.setenv("TRUESTAR_RECHECK", "1")    # the record is rechecked in a new process (TS1355), not reused
    K_.clear_memory_cache()
    CC.stats.reset()
    prog, _, x = _linear_program(70, 40, (1,), seed=11)
    cp1 = compile_program(prog, "cpu", "float32")
    out1 = cp1([x])[0]
    assert cp1.compile_cache["verify"] == "stored"
    back = SER.loads(SER.dumps(prog)).program
    K_.clear_memory_cache()
    cp2 = compile_program(back, "cpu", "float32")
    out2 = cp2([x])[0]
    assert cp2.compile_cache["verify"] == "rechecked" and cp2.compile_cache["code"] == "TS1355"
    assert torch.equal(out1.view(torch.int32), out2.view(torch.int32))
    p1, p2 = _panel_consts(cp1), _panel_consts(cp2)
    assert len(p1) == len(p2) == 1
    assert torch.equal(p1[0].view(torch.int32), p2[0].view(torch.int32))
    K_.clear_memory_cache()
