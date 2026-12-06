"""Opt in Winograd input gradient: the 3 x 3, stride 1 float32 input gradient as a Winograd F(2 x 2, 3 x 3)
correlation (TRUESTAR_CONV_WINOGRAD=1; off by default: the direct kernels of conv_bwd.py with their fixed
summation order stay the default).

Why: on a GeForce card strict float32 runs on the FMA units only, and the direct 3 x 3 input gradient stays
about 0.5x of cuDNN's transform algorithm (reports/convdgrad.md). F(2 x 2, 3 x 3) does the work of one 2 x 2
output tile with 16 products per summed channel instead of 36.

The input gradient of a 3 x 3 stride 1 convolution with padding p is a correlation:
``x_bar[n, c, h, w] = sum over o, u, v of g[n, o, h + u - q, w + v - q] * f[c, o, u, v]`` with ``q = 2 - p``
and the flipped weight ``f[c, o, u, v] = w[o, c, 2 - u, 2 - v]``.

Transforms (1d, applied along rows and columns): input ``B^T d`` for a 4 entry patch, filter ``G f``, output
``A^T m``:

    B^T = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]
    G   = [[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]]
    A^T = [[1, 1, 1, 0], [0, 1, -1, -1]]

The declared order (fixed, so deterministic and batch invariant; nothing depends on the batch, the GPU or a
timing):

1. Filter: ``U[xi, o, c] = sum over (u, v) of G[a, u] G[b, v] f[c, o, u, v]`` (xi = 4 a + b), summed in float64
   over the nine taps in row major order, rounded once to float32.
2. One kernel, one program per (image, block of output tiles, block of output channels). For xi = 0..15 in
   order: ``V_xi`` of each tile is two float32 adds of four patch entries along the rows (e0, e1) and one along
   the columns (v = e0 +- e1); ``m_xi = sum over o of V_xi[o] U[xi, o, c]`` as BK = 16 channel blocks in
   increasing o, each a float32 IEEE dot added to the running m; m is added to (or subtracted from) each of the
   four output accumulators whose A^T entry is nonzero, in xi order. Every transform coefficient of V and of
   A^T is 0 or +-1: no rounding comes from a coefficient, and a zero adds nothing.
3. The 2 x 2 results are stored as two interleaved rows.

Verification (``error_bound``): derived from this order, nothing measured. The float32 values the kernel forms
before any sum (U, every V) are computed the kernel's way (U from the bound's own transform of the raw float64
weights, never the kernel's), so the difference they make against the float64 direct sum is computed EXACTLY
(``det``), capped by its derived size (a larger gap is a wrong transform and is refused). What is left are the
roundings of the sums whose order a GPU may arrange (the dot inside a channel block, the running m, which
the GPU fuses into the dot's FMA chain, the output adds), in two tiers as tolerance._partial_sum_sigma: where
the summed terms spread over at least one ulp of the running sum, each rounding is an independent error of
variance u^2 / 3 times the square of the partial sum it rounds (a channel block's partial sums from the
exchangeable order model, taken from zero and from the running m, the larger), entering ``lambda sigma`` with
lambda = sqrt(2 ln(2 N / alpha)) over the N output elements; elsewhere (constant operands: every addend the
same, every rounding the same sign) the rigorous running error bound u sum |partial sums| holds.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch

try:  # Triton is optional (CPU only installs)
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

BT = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
G = ((1.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5), (0.0, 0.0, 1.0))
AT = ((1, 1, 1, 0), (0, 1, -1, -1))
# per B^T row a: (first patch entry, second patch entry, sign of the second): row a = d[P0] + S d[P1]
ROWS = ((0, 2, -1), (1, 2, 1), (2, 1, -1), (1, 3, -1))

BK = 16              # channels per dot: part of the declared order (the bits), never tuned
TILES = (32, 64, 4, 3)   # (BM output tiles, BN channels, warps, stages): speed only
ALPHA = 1e-6         # chance that a correct output anywhere exceeds its bound
U32 = 2.0 ** -24


def asked() -> bool:
    """TRUESTAR_CONV_WINOGRAD=1 turns the Winograd input gradient on where it applies (``reason``)."""
    return os.environ.get("TRUESTAR_CONV_WINOGRAD", "0").strip() == "1"


def reason(op: str, w_shape, attrs, dtype, tf32: bool) -> Optional[str]:
    """None when the Winograd input gradient takes this use, else why not."""
    if triton is None:
        return "Triton is not installed"
    if op != "conv2d_input_grad":
        return "only the input gradient has a Winograd form here"
    if dtype not in (torch.float32, "float32") or tf32:
        return "float32 (IEEE) only"
    if len(w_shape) != 4 or tuple(w_shape[2:]) != (3, 3):
        return "3 x 3 kernels only"
    if int(attrs.get("groups", 1)) != 1:
        return "grouped convolution"
    one = lambda v: (v == 1) if isinstance(v, int) else all(int(e) == 1 for e in v)  # noqa: E731
    if not one(attrs.get("stride", 1)) or not one(attrs.get("dilation", 1)):
        return "stride 1 and dilation 1 only"
    pd = attrs.get("padding", 0)
    ps = [pd, pd] if isinstance(pd, int) else [int(e) for e in pd]
    if len(set(ps)) != 1 or ps[0] not in (0, 1, 2):
        return "equal padding 0, 1 or 2 only"
    return None


def filter_transform64(w: torch.Tensor) -> torch.Tensor:
    """U [16, O, C] in float64 for the weight w [O, C, 3, 3] of the forward convolution (the transform of the
    flipped weight, the nine taps added in row major order)."""
    wd = w.double()
    out = []
    for a in range(4):
        for b in range(4):
            acc = None
            for u in range(3):
                for v in range(3):
                    c = G[a][u] * G[b][v]
                    if c == 0.0:
                        continue
                    t = wd[:, :, 2 - u, 2 - v] * c
                    acc = t if acc is None else acc + t
            out.append(acc)
    return torch.stack(out).contiguous()


def filter_transform(w: torch.Tensor) -> torch.Tensor:
    """The kernel's U [16, O, C] float32: ``filter_transform64`` rounded once."""
    return filter_transform64(w).to(torch.float32).contiguous()


if triton is not None:

    @triton.jit
    def _patch(X, r0, c0, PA: tl.constexpr, PB: tl.constexpr, H, W, sxh, sxw, base, mt, mk):
        r = r0 + PA
        c = c0 + PB
        ok = mt & (r >= 0) & (r < H) & (c >= 0) & (c < W)
        return tl.load(X + base + (r * sxh + c * sxw)[:, None], mask=ok[:, None] & mk[None, :], other=0.0)

    @triton.jit
    def _wino_kernel(X, U, Y, CI, CO, H, W, OH, OW, TW, P, Q,
                     sxn, sxc, sxh, sxw, syn, syc, syh, syw,
                     BM: tl.constexpr, BN: tl.constexpr, BKC: tl.constexpr, BIG: tl.constexpr):
        pid = tl.program_id(0)
        pn = tl.program_id(1)
        tq = tl.cdiv(P, BM)
        n = pid // tq
        t0 = (pid % tq) * BM
        t = t0 + tl.arange(0, BM)
        mt = t < P
        r0 = (t // TW) * 2 - Q
        c0 = (t % TW) * 2 - Q
        rn = pn * BN + tl.arange(0, BN)
        mn = rn < CO
        rk = tl.arange(0, BKC)
        if BIG:
            n = n.to(tl.int64)
        xn = n * sxn
        y00 = tl.zeros((BM, BN), dtype=tl.float32)
        y01 = tl.zeros((BM, BN), dtype=tl.float32)
        y10 = tl.zeros((BM, BN), dtype=tl.float32)
        y11 = tl.zeros((BM, BN), dtype=tl.float32)
        for xi in tl.static_range(16):
            XA = xi // 4
            XB = xi % 4
            # B^T row a = d[P0] + S d[P1] (ROWS), in integer arithmetic on a = 0..3
            A0 = XA - 2 * (XA // 3)
            A1 = 2 - (XA // 2) * (1 - XA // 3) + XA // 3
            SA = 2 * ((XA % 2) * (1 - XA // 2)) - 1
            B0 = XB - 2 * (XB // 3)
            B1 = 2 - (XB // 2) * (1 - XB // 3) + XB // 3
            SB = 2 * ((XB % 2) * (1 - XB // 2)) - 1
            m = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, CI, BKC):
                ko = k0 + rk
                mk = ko < CI
                base = xn + ko[None, :] * sxc
                d00 = _patch(X, r0, c0, A0, B0, H, W, sxh, sxw, base, mt, mk)
                d10 = _patch(X, r0, c0, A1, B0, H, W, sxh, sxw, base, mt, mk)
                d01 = _patch(X, r0, c0, A0, B1, H, W, sxh, sxw, base, mt, mk)
                d11 = _patch(X, r0, c0, A1, B1, H, W, sxh, sxw, base, mt, mk)
                if SA == 1:
                    e0 = d00 + d10
                    e1 = d01 + d11
                else:
                    e0 = d00 - d10
                    e1 = d01 - d11
                if SB == 1:
                    v = e0 + e1
                else:
                    v = e0 - e1
                b = tl.load(U + xi * CI * CO + ko[:, None] * CO + rn[None, :],
                            mask=mk[:, None] & mn[None, :], other=0.0)
                m += tl.dot(v, b, input_precision="ieee")
            # A^T rows: o = 0 takes xi rows 0, 1, 2 with +1; o = 1 takes 1 (+1), 2 (-1), 3 (-1)
            K0A = 1 - XA // 3
            K1A = (XA % 2) * (1 - XA // 2) - XA // 2
            K0B = 1 - XB // 3
            K1B = (XB % 2) * (1 - XB // 2) - XB // 2
            if K0A * K0B == 1:
                y00 += m
            if K0A * K1B == 1:
                y01 += m
            if K0A * K1B == -1:
                y01 -= m
            if K1A * K0B == 1:
                y10 += m
            if K1A * K0B == -1:
                y10 -= m
            if K1A * K1B == 1:
                y11 += m
            if K1A * K1B == -1:
                y11 -= m
        e = tl.arange(0, 2 * BM)
        te = t0 + e // 2
        he = (te // TW) * 2
        we = (te % TW) * 2 + e % 2
        ok0 = (te < P) & (he < OH) & (we < OW)
        ok1 = (te < P) & (he + 1 < OH) & (we < OW)
        yb = Y + n * syn + rn[:, None] * syc
        row0 = tl.interleave(tl.trans(y00), tl.trans(y01))
        row1 = tl.interleave(tl.trans(y10), tl.trans(y11))
        tl.store(yb + (he * syh + we * syw)[None, :], row0.to(Y.dtype.element_ty), mask=mn[:, None] & ok0[None, :])
        tl.store(yb + ((he + 1) * syh + we * syw)[None, :], row1.to(Y.dtype.element_ty),
                 mask=mn[:, None] & ok1[None, :])


def correlate(x: torch.Tensor, U: torch.Tensor, q: int, OH: int, OW: int, tiles=None) -> torch.Tensor:
    """y [N, CO, OH, OW] = the 3 x 3 correlation of x [N, CI, H, W] (offset q: y[h] reads x[h - q .. h - q + 2],
    zero outside) with the filter whose transform is U [16, CI, CO]."""
    from .conv_bwd import _big, _cdiv
    N, CI, H, W = x.shape
    CO = U.shape[2]
    y = torch.empty((N, CO, OH, OW), dtype=x.dtype, device=x.device)
    if y.numel() == 0:
        return y
    TW = _cdiv(OW, 2)
    P = _cdiv(OH, 2) * TW
    BM, BN, nw, ns = tiles or TILES
    grid = (N * _cdiv(P, BM), _cdiv(CO, BN))
    _wino_kernel[grid](x, U, y, CI, CO, H, W, OH, OW, TW, P, q, *x.stride(), *y.stride(),
                       BM=BM, BN=BN, BKC=BK, BIG=_big(x, y), num_warps=nw, num_stages=ns,
                       enable_fp_fusion=False)
    return y


def _q(padding) -> int:
    p = padding if isinstance(padding, int) else int(list(padding)[0])
    return 2 - p


def input_grad(g: torch.Tensor, w: torch.Tensor, input_size, padding=1, tiles=None) -> torch.Tensor:
    """x_bar [N, C, H, W] of a 3 x 3 stride 1 convolution with weight w [O, C, 3, 3] and the cotangent
    g [N, O, OH, OW], float32."""
    H, W = int(input_size[-2]), int(input_size[-1])
    return correlate(g.contiguous(), filter_transform(w), _q(padding), H, W, tiles)


# ----------------------------------------------------------------------------------------------- the bound

def _patches(x: torch.Tensor, q: int, OH: int, OW: int) -> torch.Tensor:
    """[N, CI, T, 4, 4]: the 4 x 4 input patch of every 2 x 2 output tile (zeros outside x), T = TH * TW."""
    N, CI, H, W = x.shape
    TH, TW = -(-OH // 2), -(-OW // 2)
    need_h, need_w = 2 * TH + 2, 2 * TW + 2
    # rows -q .. need_h - q - 1 of x, zero padded
    xp = torch.nn.functional.pad(x, (q, max(0, need_w - q - W), q, max(0, need_h - q - H)))
    xp = xp[:, :, :need_h, :need_w]
    pt = xp.unfold(2, 4, 2).unfold(3, 4, 2)          # [N, CI, TH, TW, 4, 4]
    return pt.reshape(N, CI, TH * TW, 4, 4)


def _v32(pt: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """V_xi [N, CI, T] in float32 exactly as the kernel forms it (rows first: e0, e1; then v)."""
    A0, A1, SA = ROWS[a]
    B0, B1, SB = ROWS[b]
    d00, d10 = pt[..., A0, B0], pt[..., A1, B0]
    d01, d11 = pt[..., A0, B1], pt[..., A1, B1]
    e0 = d00 + d10 if SA == 1 else d00 - d10
    e1 = d01 + d11 if SA == 1 else d01 - d11
    return e0 + e1 if SB == 1 else e0 - e1




def _abs_patch(pt: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """D_xi [N, CI, T] float64: the absolute sum of the four patch entries V_xi is formed from. The two row
    adds and the column add of V round at most u |e0| + u |e1| + u |v| <= 2 u D (first order)."""
    A0, A1, _ = ROWS[a]
    B0, B1, _ = ROWS[b]
    p = pt.double().abs()
    return p[..., A0, B0] + p[..., A1, B0] + p[..., A0, B1] + p[..., A1, B1]


# The bound's own filter transform: G f G^T taken straight from the float64 weights with this table, written
# out here and never shared with the kernel's (G, filter_transform64), so a wrong kernel transform is not
# reproduced by the model it is judged against.
_GREF = ((2.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (0.0, 0.0, 2.0))   # 2 G (halved below)


def reference_filter64(w: torch.Tensor) -> torch.Tensor:
    """U [16, O, C] float64 for the forward weight w [O, C, 3, 3], computed for the bound only: the flipped
    weight f[c, o, u, v] = w[o, c, 2 - u, 2 - v] transformed as G f G^T by one einsum over the float64 weights
    (every coefficient a power of two, so each entry is the exact transform whenever the nine taps fit in
    float64's 53 bits, as float32 taps nearly always do)."""
    f = torch.flip(w.detach().double(), dims=(2, 3))                         # [O, C, 3, 3], f[o, c, u, v]
    gm = torch.tensor(_GREF, dtype=torch.float64, device=f.device) * 0.5
    u = torch.einsum("au,bv,ocuv->aboc", gm, gm, f)        # [4, 4, O, C]
    return u.reshape(16, f.shape[0], f.shape[1]).contiguous()


def _two_tier(n_nz, s1, s2, smax):
    """Per element: True where the probabilistic (independent rounding) model may be used for a sum with
    n_nz nonzero terms, term sum s1, sum of squares s2 and largest running sum smax; the test of
    tolerance._independent (the terms spread over at least one ulp of the running sum). Elsewhere (a constant
    operand: every addend the same, every rounding the same sign) the rigorous running error bound is used."""
    from ..tolerance import _independent
    return _independent(n_nz, s1, s2, smax, U32)


def error_bound(g: torch.Tensor, w: torch.Tensor, ref: torch.Tensor, padding, device=None, gap: bool = False):
    """Per element bound (float64, the shape of ``ref`` [N, C, H, W]) on |kernel output - float64 input gradient|
    for this cotangent g, weight w and the float64 direct result ``ref``.

    ``|det| (capped) + lambda sigma + u R + one ulp``:

    * det: the exact difference the float32 U and V make (the model of the kernel's products summed in
      float64 against ``ref``). U is the bound's own transform of the raw weights (``reference_filter64``)
      rounded once; V is formed the kernel's way. det may not exceed its derived cap: |U32 - U| <= u |U|,
      |V32 - V| <= 2 u D (``_abs_patch``) plus float64 margins; a larger gap means a transform that is not
      the Winograd transform of these operands, and the cap keeps it from widening the bound. With
      ``gap=True`` the call returns (bound, worst det / cap) and a value over 1 is a refusal by itself.
    * the roundings of the channel sums and the output adds, in two tiers as tolerance._partial_sum_sigma:
      where the terms pass the independence test (``_two_tier``), the probabilistic model (each rounding an
      independent error of variance u^2 / 3 times its partial sum squared; the partial sums of a BK channel
      block from the exchangeable order model, from zero or from the running m, the larger) enters sigma;
      elsewhere the rigorous running error bound u sum |partial sums| (R), with every partial sum inside a
      channel block at most |running m| plus the block's absolute sum, whatever the dot's order.
    """
    dev = torch.device(device) if device is not None else g.device
    x = g.detach().to(dev, torch.float32).contiguous()
    N, CI, OHg, OWg = x.shape
    H, W = int(ref.shape[-2]), int(ref.shape[-1])
    q = _q(padding)
    U64 = reference_filter64(w.detach().to(dev))
    Uk = U64.to(torch.float32).double()              # the kernel's U if its transform is right
    Ua = U64.abs()
    CO = U64.shape[2]
    pt = _patches(x, q, H, W)                         # float32
    T = pt.shape[2]
    TW = -(-W // 2)
    nblk = -(-CI // BK)
    shp = (4, N, CO, T)
    z = lambda: torch.zeros(shp, dtype=torch.float64, device=dev)   # noqa: E731
    exact, var, lin, cap, absum = z(), z(), z(), z(), z()
    run = z()
    o_nz, o_sq, o_max, o_lin, o_var = z(), z(), z(), z(), z()
    coef = [[AT[i][xa] * AT[j][xb] for i in range(2) for j in range(2)] for xa in range(4) for xb in range(4)]
    for xi in range(16):
        a, b = divmod(xi, 4)
        V = _v32(pt, a, b).double()                   # [N, CI, T], exact float32 values
        Va, Vz = V.abs(), (V != 0).double()
        Uz = (Uk[xi] != 0).double()
        m = torch.zeros((N, CO, T), dtype=torch.float64, device=dev)
        vm, lm, nz, sq, smax = (torch.zeros_like(m) for _ in range(5))
        for k in range(nblk):
            sl = slice(k * BK, (k + 1) * BK)
            Vb, Ub = V[:, sl], Uk[xi, sl]
            w_ = float(Vb.shape[1])
            c = torch.einsum("nkt,kc->nct", Vb, Ub)
            qq = torch.einsum("nkt,kc->nct", Vb * Vb, Ub * Ub)
            ab = torch.einsum("nkt,kc->nct", Va[:, sl], Ub.abs())
            cc = c * c
            inner = w_ * cc / 3.0 + (0.5 * w_ * qq - 0.5 * cc).clamp_min(0.0)       # from zero
            from_m = (w_ * m * m + m * c * (w_ + 1.0) + inner).clamp_min(0.0)       # from the running m
            vm += torch.maximum(inner, from_m)
            m_new = m + c
            vm += m_new * m_new                       # m += dot: one rounding of the new running m
            # rigorous: w steps, each partial at most min(|m|, |m_new|) + ab, then the add of the block
            lm += w_ * (torch.minimum(m.abs(), m_new.abs()) + ab) + m_new.abs()
            nz += torch.einsum("nkt,kc->nct", Vz[:, sl], Uz[sl])
            sq += qq
            m = m_new
            smax = torch.maximum(smax, m.abs())
        ind = _two_tier(nz, m, sq, smax)
        vm = torch.where(ind, vm, torch.zeros_like(vm))
        lm = torch.where(ind, torch.zeros_like(lm), lm)
        Da = _abs_patch(pt, a, b)
        capx = U32 * (torch.einsum("nkt,kc->nct", Va, Ua[xi]) + 2.0 * torch.einsum("nkt,kc->nct", Da, Ua[xi]))
        absx = torch.einsum("nkt,kc->nct", Va, Ua[xi])
        for j, cj in enumerate(coef[xi]):
            if cj == 0:
                continue
            exact[j] += cj * m
            var[j] += vm
            lin[j] += lm
            cap[j] += capx
            absum[j] += absx
            run[j] += cj * m
            # the output add rounds the new partial: kept per tier until the terms' test below
            o_nz[j] += (m != 0).double()
            o_sq[j] += m * m
            o_max[j] = torch.maximum(o_max[j], run[j].abs())
            o_lin[j] += run[j].abs()
            o_var[j] += run[j] * run[j]
    ind_o = _two_tier(o_nz, run, o_sq, o_max)
    var += torch.where(ind_o, o_var, torch.zeros_like(o_var))
    lin += torch.where(ind_o, torch.zeros_like(o_lin), o_lin)
    sigma = math.sqrt(1.0 / 3.0) * U32 * torch.sqrt(var)          # u^2 / 3 per rounding
    # det's cap: the first order U and V rounding terms with a 2x margin, plus float64 rounding of the
    # reference (9 CI taps) and of this model (16 CI products) on the absolute term sum
    cap = 2.0 * cap + (25.0 * CI + 16.0) * 2.0 ** -52 * absum

    def place(t4):
        y = torch.zeros((N, CO, 2 * (-(-H // 2)), 2 * TW), dtype=torch.float64, device=dev)
        th = T // TW
        for j in range(4):
            i0, j0 = divmod(j, 2)
            y[:, :, i0::2, j0::2] = t4[j].reshape(N, CO, th, TW)
        return y[:, :, :H, :W]
    model = place(exact)
    rf = ref.detach().to(dev, torch.float64)
    det = (model - rf).abs()
    capp = place(cap)
    n_el = max(1, ref.numel())
    lam = math.sqrt(2.0 * math.log(2.0 * n_el / ALPHA))
    r32 = rf.to(torch.float32).abs()
    ulp = torch.nextafter(r32, torch.tensor(float("inf"), device=dev)).double() - r32.double()
    bound = torch.minimum(det, capp) + lam * place(sigma) + U32 * place(lin) + ulp
    if not gap:
        return bound
    over = det > capp
    worst = 0.0
    if bool(over.any()):
        worst = float((det / capp.clamp_min(torch.finfo(torch.float64).tiny)).max())
    return bound, worst
