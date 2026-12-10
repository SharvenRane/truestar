"""Stream C quant kernels.

* Block FP8 (`fp8_e4m3:b128`): each 128 wide K step adds its float32 dot times the activation
  scale by one fused multiply add with the weight scale, acc = fma(dot * sa, sb, acc), instead of
  two multiplies and an add (one time bit change, two roundings per step instead of three; sa * sb
  is never formed). Exact test: small integer
  codes make every step's dot exact in any order, so the kernel's bits must equal a CPU replay of
  the declared step, rounded exactly (fractions).
* int4 at M >= 256: candidate 128 row tiles (W4_BIG_CANDIDATES, off until the locked pass times
  them) sum every group's two dots in the same K order as the default tile: the same bits, for the
  symmetric and the zero point layout, float16 and bfloat16; and they compile without spills.
"""

from fractions import Fraction

import numpy as np
import pytest
import torch

from truestar.quant import formats as F
from gpucaps import fp8


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


def _round32(v: Fraction) -> np.float32:
    """v rounded to the nearest float32, ties to even (exact: candidates around float(v))."""
    c = np.float32(float(v))
    cands = {c, np.nextafter(c, np.float32(-np.inf)), np.nextafter(c, np.float32(np.inf))}
    best = min(cands, key=lambda f: (abs(Fraction(float(f)) - v), int(np.float32(f).view(np.uint32)) & 1))
    return np.float32(best)


def _replay(xc, wc, sx, sw, B, fused=True):
    """The block FP8 product, step by step, exactly rounded. fused: fma(dot * sa, sb, acc), else
    the old ((dot * sa) * sb) + acc."""
    M, K = xc.shape
    N = wc.shape[0]
    KB = K // B
    out = np.zeros((M, N), dtype=np.float32)
    for m in range(M):
        for n in range(N):
            acc = np.float32(0.0)
            for kb in range(KB):
                s = slice(kb * B, (kb + 1) * B)
                dot = int(np.dot(xc[m, s].astype(np.int64), wc[n, s].astype(np.int64)))
                sa, sb = np.float32(sx[m, kb]), np.float32(sw[n // B, kb])
                t = _round32(Fraction(dot) * Fraction(float(sa)))
                if fused:
                    acc = _round32(Fraction(float(t)) * Fraction(float(sb)) + Fraction(float(acc)))
                else:
                    t = _round32(Fraction(float(t)) * Fraction(float(sb)))
                    acc = _round32(Fraction(float(t)) + Fraction(float(acc)))
            out[m, n] = acc
    return out


def _block_operands(M, N, K, seed=0):
    g = torch.Generator().manual_seed(seed)
    xc = torch.randint(-3, 4, (M, K), generator=g)
    wc = torch.randint(-3, 4, (N, K), generator=g)
    sx = (torch.rand((M, K // 128), generator=g) * 0.3 + 0.01).float()
    sw = (torch.rand((-(-N // 128), K // 128), generator=g) * 0.3 + 0.01).float()
    return xc, wc, sx, sw


@cuda
@fp8
@pytest.mark.parametrize("M", [5, 40, 130])     # the three tile buckets (BN 32, 64, 128)
def test_block_fp8_step_is_one_fma_by_the_weight_scale(M):
    """Fails before: the old step ((dot * sa) * sb) + acc gives other bits (the replay of the old
    step differs from the new one on these inputs, checked below)."""
    from truestar.quant import kernels as Q
    N, K = 256, 512
    xc, wc, sx, sw = _block_operands(M, N, K, seed=M)
    act = F.QuantAct(F.parse("fp8_e4m3:b128"), xc.float().to(torch.float8_e4m3fn).cuda(), sx.cuda())
    qw = F.QuantWeight(F.parse("fp8_e4m3:b128"), (N, K), wc.float().to(torch.float8_e4m3fn).cuda(), sw.cuda())
    y = Q.matmul_fp8_block(act, qw, out_dtype=torch.float32).cpu().numpy()
    rows = slice(0, min(M, 6))
    want = _replay(xc.numpy()[rows], wc.numpy(), sx.numpy()[rows], sw.numpy(), 128)
    old = _replay(xc.numpy()[rows], wc.numpy(), sx.numpy()[rows], sw.numpy(), 128, fused=False)
    assert (want != old).any(), "the inputs must tell the two step forms apart"
    assert np.array_equal(y[rows].view(np.uint32), want.view(np.uint32)), \
        int((y[rows] != want).sum())


@cuda
@fp8
def test_block_fp8_scalar_and_vector_weight_scale_give_the_same_bits():
    """ONE_BLOCK (a tile's columns in one weight block, sb one scalar) and the per column form
    compute the same fma(dot * sa, sb, acc), so the same bits. It launches the private kernel itself,
    past matmul_fp8_block's TS1890 check, so below sm_89 Triton cannot compile it (fp8e4nv): skipped
    there, while tests/test_t4_refusals.py checks every public FP8 entry refuses first."""
    import triton
    from truestar.quant import kernels as Q
    M, N, K = 70, 256, 1024
    xc, wc, sx, sw = _block_operands(M, N, K, seed=7)
    x = (xc.float() * 0.37).to(torch.float8_e4m3fn).cuda()
    w = (wc.float() * 0.21).to(torch.float8_e4m3fn).cuda()
    sx, sw = sx.cuda(), sw.cuda()
    outs = []
    for one in (True, False):
        y = torch.empty((M, N), dtype=torch.float32, device="cuda")
        BM, BN, _, nw, ns = Q._tiles(M, "fp8")
        Q._fp8b_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, sx, w, sw, y, M, N, K, K // 128, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
            y.stride(0), y.stride(1), BM=BM, BN=BN, B=128, BUG=0, ONE_BLOCK=one, WIDEN=Q._widen8(x), num_warps=nw,
            num_stages=ns, enable_fp_fusion=False)
        outs.append(y)
    assert torch.equal(outs[0], outs[1])


@cuda
@fp8
@pytest.mark.parametrize("bug", ["weight_block_row_shift", "act_group_shift"])
def test_block_fp8_injected_bugs_still_named(bug):
    from truestar.quant import verify as V
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(64, 1024, device="cuda", generator=g).half()
    w = torch.randn(384, 1024, device="cuda", generator=g) * 0.05
    qw = F.quantize_weight(w, "fp8_e4m3:b128")
    assert V.verify_kernel(x, qw).ok
    chk = V.verify_kernel(x, qw, inject=bug)
    assert chk.code == "TS460" and not chk.ok


W4_SPECS = ["int4:g128", "int4:g128:zp", "int4:g32:zp", "int4:g64"]


@cuda
@pytest.mark.parametrize("spec", W4_SPECS)
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_w4_big_tile_candidates_give_the_default_bits(spec, dt, monkeypatch):
    from truestar.quant import kernels as Q
    from truestar.quant import verify as V
    g = torch.Generator(device="cuda").manual_seed(5)
    M, K, N = 300, 1024, 384
    x = torch.randn(M, K, device="cuda", generator=g).to(dt)
    w = torch.randn(N, K, device="cuda", generator=g) * 0.05
    qw = F.quantize_weight(w, spec)
    assert Q.W4_BIG is None and Q._tiles(M, "w4") == (64, 128, 0, 4, 3)    # default unchanged
    base = Q.matmul_w4(x, qw)
    for cand in Q.W4_BIG_CANDIDATES:
        monkeypatch.setattr(Q, "W4_BIG", cand)
        assert Q._tiles(M, "w4") == cand and Q._tiles(Q.W4_BIG_M - 1, "w4") != cand
        y = Q.matmul_w4(x, qw)
        assert torch.equal(y, base), (cand, int((y != base).sum()))
        assert V.verify_kernel(x, qw).ok
    monkeypatch.setattr(Q, "W4_BIG", None)


@cuda
@pytest.mark.parametrize("zp", [False, True])
def test_w4_big_tile_candidates_compile_without_spills(zp):
    """The compile check of the candidates (ptxas through Triton): registers and spill bytes, at
    group 128 (the largest shared memory need) in float16 and bfloat16."""
    import triton
    from truestar.quant import kernels as Q
    M, N, K, G = 512, 512, 1024, 128
    bad = []
    for dt in (torch.float16, torch.bfloat16):
        x = torch.zeros((M, K), device="cuda", dtype=dt)
        w = torch.zeros((N, K // 2), device="cuda", dtype=torch.uint8)
        s = torch.ones((N, K // G), device="cuda", dtype=torch.float16)
        z = torch.zeros((N, K // G), device="cuda", dtype=torch.uint8)
        y = torch.empty((M, N), device="cuda", dtype=dt)
        for BM, BN, _, nw, ns in Q.W4_BIG_CANDIDATES:
            k = Q._w4_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x, w, s, z if zp else s, y, M, N, K, K // G, x.stride(0), x.stride(1), w.stride(0),
                y.stride(0), y.stride(1), BM=BM, BN=BN, G=G, BUG=0, BF16=dt == torch.bfloat16, ZP=zp,
                num_warps=nw, num_stages=ns, enable_fp_fusion=False)
            print(f"w4 zp={zp} {dt} BM{BM} BN{BN} warps{nw} stages{ns}: regs {k.n_regs} spills {k.n_spills}")
            bad.extend([(str(dt), BM, BN, nw, ns, k.n_spills)] if k.n_spills else [])
    assert not bad, bad
