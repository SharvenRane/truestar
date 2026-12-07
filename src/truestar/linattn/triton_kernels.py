"""Triton kernels for the chunked recurrence (docs/LINEAR_ATTENTION.md), CUDA only.

Two kernels, both written from the identities in chunked.py:

* ``_la_prep`` (delta rule only), one program per (chunk, batch and head): the chunk's unit lower
  triangular system ``(I + M)`` is inverted by forward substitution in registers, and
  ``Wv = (I + M)^-1 beta V`` and ``Wk = (I + M)^-1 beta (k * exp(c))`` are stored as float32. These
  depend on the chunk's own inputs only, so every chunk runs in parallel.
* ``_la_fwd``, one program per (block of value columns, batch and head): walks the chunks in order
  0, 1, 2, ... and keeps its [dk, BV] slice of the state in float32 registers. Per chunk it does
  five tensor core or FMA dots and nothing else. A column of the state never mixes with another
  column (both rules act on columns independently), so splitting the value width into blocks
  changes no arithmetic.

Since 2026-11-28 the forward also exists split in two (``forward2``, off by default): ``_la_carry``
walks the chunks with the two state dots only and ``_la_emit`` writes every chunk's outputs in
parallel from what the first pass stored (docs/LINEAR_ATTENTION.md section 12).

Determinism. No atomics and no split along the sequence: every output element and state entry is
computed by exactly one program, in a fixed order. The order of the sums is set by the chunk size
(the reduction order parameter), the key block (always the whole key width, never split) and the
dot layouts the launch config gives. ``config(..., deterministic=True)`` pins all of them to values
that depend on the call's dims only, never on the GPU's SM count, so a 26 SM and a 70 SM GPU of one
architecture run the same binary on the same data in the same order.

Decay kinds: ``none``, ``scalar`` (one log decay per head and step) and, since 2026-11-25,
``channel`` (one log decay per key channel and step: gated linear attention, Kimi Delta Attention).
With channel decays the intra chunk scores ``A_ij = sum_d q_id k_jd exp(c_id - c_jd)`` are no longer
one dot: they are built one row i at a time from ``k * exp(c_i - c)`` masked to ``j <= i`` (every
exponent is at most 0, so nothing overflows however strong the decay), and the state decays per
key row. The rest is the scalar kernel with the row scales turned into elementwise scales.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from .reference import LinAttnError

try:  # Triton is optional for the rest of Truestar
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised only without Triton
    triton = None
    tl = None

CHUNKS = (16, 32, 64)        # chunk sizes the kernels compile (tl.dot needs at least 16)
DET_CHUNK = 16               # the deterministic chunk: every GPU, every batch, every length
BV_DEFAULT = 32              # value columns per program (capped by dv); never changes the bits
PREP_WARPS = 4               # the prep kernel's warps set its reduction order: fixed in every mode
MAX_DK = 256
MAX_DV = 256


def available() -> bool:
    """True when Triton imports and CUDA is available, so the Triton kernels can run."""
    return triton is not None and torch.cuda.is_available()


def _pow2(n: int) -> int:
    return 1 << max(4, (int(n) - 1).bit_length())


def kernel_supports(kind: str, dk: int, dv: int) -> Optional[str]:
    """None when the Triton kernels run this call, else the reason they do not."""
    if dk > MAX_DK or dv > MAX_DV:
        return f"head dims above {MAX_DK} (dk={dk}, dv={dv}) are not compiled"
    return None


def _warps(BK: int) -> int:
    return 4 if BK <= 64 else 8


# TF32 dots: (key block) -> (value columns per program, warps). Measured 2026-11-30 on the RTX 5070 Ti
# (PROVISIONAL, by day, scripts in reports/hybkern): prefill T 2048, 12 tiles each, every tile the same
# bits: Gated DeltaNet (2, 16 heads, 128, 128) 2.48 ms with (32, 8) against 1.22 ms with (16, 2); SSD
# (2, 32 heads, 128, 64) 1.50 against 0.77 ms; (4, 16 heads, 64, 64) delta 1.08 against 0.87 ms. Strict
# float32 keeps the tiles below (they were the fastest there). Not for a per key channel decay: its sums over
# the key channels follow the layout the tile gives, so there the tile changes the bits (G14, 2026-11-30).
TF32_TILES: Dict[int, tuple] = {64: (16, 2), 128: (16, 2)}


def config(B: int, H: int, dk: int, dv: int, *, deterministic: bool, chunk: Optional[int] = None,
           allow_tf32: bool = False, decay: str = "scalar") -> Dict[str, int]:
    """Launch config, from the call's dims only (never the SM count, the batch or the length).

    Measured 2026-11-24 on the RTX 5070 Ti (T 4096, strict float32, scripts/bench_linattn.py
    --sweep): chunk 16 with 32 value columns per program and 4 warps (key width up to 64) or 8
    warps (128) was the fastest of 18 configs in 4 of 8 cases and within 1.71x in all 8, while chunk
    64 with 64 columns was 11x to 21x slower than the fastest (register spills of the FMA dots). The value block and the forward
    kernel's warps do not change the bits (tests/test_linattn.py); the chunk does, so deterministic
    mode pins it to DET_CHUNK and refuses another (TS1063)."""
    BK, BDV = _pow2(dk), _pow2(dv)
    if deterministic and chunk not in (None, DET_CHUNK):
        raise LinAttnError(f"[TS1063] deterministic mode pins the chunk to {DET_CHUNK} (the reduction order "
                           f"must not depend on the caller or the GPU); got chunk={chunk}")
    c = DET_CHUNK if chunk is None else chunk
    if c not in CHUNKS:
        raise LinAttnError(f"[TS1061] the Triton kernels compile chunk sizes {CHUNKS}, got {c}")
    if allow_tf32 and BK in TF32_TILES and decay != "channel":   # dims, precision, decay kind; same bits
        bv, w = TF32_TILES[BK]
        return {"CHUNK": c, "BK": BK, "BV": min(bv, BDV), "num_warps": w}
    return {"CHUNK": c, "BK": BK, "BV": min(BV_DEFAULT, BDV), "num_warps": _warps(BK)}


def check_config(cfg: Dict[str, int], dk: int, dv: int, deterministic: bool) -> None:
    """Refuse a launch config the kernel cannot run.

    Args:
        cfg: the config.
        dk: the key width.
        dv: the value width.
        deterministic: the deterministic mode, which pins the chunk.

    Raises:
        LinAttnError: TS1063 when deterministic and the chunk is not the pinned one, TS1061 for a chunk,
            BK or BV the kernel does not take.
    """
    if deterministic and cfg["CHUNK"] != DET_CHUNK:
        raise LinAttnError(f"[TS1063] launch config {cfg} does not use the pinned deterministic chunk {DET_CHUNK}")
    if cfg["CHUNK"] not in CHUNKS or cfg["BK"] < dk or cfg["BV"] < 16 or cfg["BV"] & (cfg["BV"] - 1):
        raise LinAttnError(f"[TS1061] invalid launch config {cfg} for dk={dk}, dv={dv}")


if triton is not None:

    @triton.jit
    def _cum(g):
        """Running sum over the chunk (axis 0), formed in float64 and returned as two float32 parts
        ``hi`` (the sum rounded once) and ``lo`` (the rest). A float32 scan rounds at the size of the
        running sum: with per step log decays near -190 (Falcon H1) two sums of the same steps taken
        along different branches of the scan tree differ by about 1e-4, and that difference becomes
        the weight error of the step that should decay by exactly exp(0). Differences are formed as
        ``(hi_i - hi_j) + (lo_i - lo_j)`` (the first subtraction of two float32 numbers rounds at the
        size of the difference, not of the sums) and ``exp(c) = exp(hi) * exp(lo)``."""
        c = tl.cumsum(g.to(tl.float64), 0)
        hi = c.to(tl.float32)
        lo = (c - hi.to(tl.float64)).to(tl.float32)
        return hi, lo

    @triton.jit
    def _channel_scores(a, kt, hi, lo, r, C: tl.constexpr, STRICT: tl.constexpr):
        """[C, C] scores sum_d a_id kt_jd exp(c_id - c_jd) for j <= i (j < i when STRICT), else 0,
        one row i at a time: row i of a and of the running sums, then kt * exp(c_i - c) over the
        allowed j (exponents at most 0), reduced over the key channels."""
        out = tl.zeros([C, C], dtype=tl.float32)
        for i in range(0, C):
            sel = r[:, None] == i
            ai = tl.sum(tl.where(sel, a, 0.0), axis=0)               # [BK]
            hii = tl.sum(tl.where(sel, hi, 0.0), axis=0)             # [BK]
            loi = tl.sum(tl.where(sel, lo, 0.0), axis=0)             # [BK]
            if STRICT:
                ok = r < i
            else:
                ok = r <= i
            w = tl.exp(tl.where(ok[:, None], (hii[None, :] - hi) + (loi[None, :] - lo), float("-inf")))
            row = tl.sum(kt * w * ai[None, :], axis=1)               # [C], over j
            out = tl.where(r[:, None] == i, row[None, :], out)
        return out

    @triton.jit
    def _rows(x_ptr, tail_ptr, xoff, sxt, t, rb, L, col, colm, tcol, TW: tl.constexpr, bh, C: tl.constexpr):
        """Rows t of the call's sequence as float32 [C, W]: rows below ``rb`` from the anchored tail
        buffer (float32, rows of TW columns, this row's columns from ``tcol``), the rest from the
        call's tensor at row t - rb, zero from row L on. Without a tail rb is 0 and this is the plain
        load. Either source holds the same float32 values the plain load converts to."""
        intl = t < rb
        xt = tl.load(tail_ptr + (bh * C + t[:, None]) * TW + tcol + col[None, :],
                     mask=intl[:, None] & colm[None, :], other=0.0)
        new = (t >= rb) & (t < L)
        xn = tl.load(x_ptr + xoff + (t - rb)[:, None] * sxt + col[None, :],
                     mask=new[:, None] & colm[None, :], other=0.0).to(tl.float32)
        return tl.where(intl[:, None], xt, xn)

    @triton.jit
    def _rows1(x_ptr, tail_ptr, xoff, sxt, t, rb, L, tcol, TW: tl.constexpr, bh, C: tl.constexpr):
        """``_rows`` for one value per row (a per head log decay, beta): [C] float32."""
        intl = t < rb
        xt = tl.load(tail_ptr + (bh * C + t) * TW + tcol, mask=intl, other=0.0)
        new = (t >= rb) & (t < L)
        xn = tl.load(x_ptr + xoff + (t - rb) * sxt, mask=new, other=0.0).to(tl.float32)
        return tl.where(intl, xt, xn)

    # Integer arguments that differ between a whole sequence (training, prefill) and an anchored
    # decode call are never specialized, and no pointer is specialized on its alignment: both calls
    # then run one compiled binary, so the layouts Triton picks for every load, sum and scan (which
    # set their reduction orders) are the same in both (docs/LINEAR_ATTENTION.md section 15).
    _PREP_DNS = ["T", "NCH", "nsb", "skb", "skt", "skh", "svb", "svt", "svh", "sgb", "sgt", "sgh",
                 "sbb", "sbt", "sbh"]
    _PREP_DNA = ["k_ptr", "v_ptr", "g_ptr", "b_ptr", "wk_ptr", "wv_ptr", "tail_ptr", "n_ptr"]

    @triton.jit(do_not_specialize=_PREP_DNS, do_not_specialize_on_alignment=_PREP_DNA)
    def _la_prep(k_ptr, v_ptr, g_ptr, b_ptr, wk_ptr, wv_ptr, tail_ptr, n_ptr,
                 T, H, DK, DV, NCH, nsb,
                 skb, skt, skh, svb, svt, svh, sgb, sgt, sgh, sbb, sbt, sbh,
                 HAS_G: tl.constexpr, CHANNEL: tl.constexpr, C: tl.constexpr, BK: tl.constexpr,
                 BDV: tl.constexpr, TW: tl.constexpr):
        n = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        rb = tl.load(n_ptr + b * nsb)          # rows of the anchored tail before the call's rows (else 0)
        L = rb + T
        r = tl.arange(0, C)
        t = n * C + r
        dk = tl.arange(0, BK)
        dvv = tl.arange(0, BDV)
        km = dk < DK
        k = _rows(k_ptr, tail_ptr, b * skb + h * skh, skt, t, rb, L, dk, km, BK, TW, bh, C)
        v = _rows(v_ptr, tail_ptr, b * svb + h * svh, svt, t, rb, L, dvv, dvv < DV, 3 * BK, TW, bh, C)
        beta = _rows1(b_ptr, tail_ptr, b * sbb + h * sbh, sbt, t, rb, L, 3 * BK + BDV, TW, bh, C)
        strict = r[:, None] > r[None, :]
        if CHANNEL:
            g = _rows(g_ptr, tail_ptr, b * sgb + h * sgh, sgt, t, rb, L, dk, km, 2 * BK, TW, bh, C)
            hi, lo = _cum(g)                                        # [C, BK]
            M = _channel_scores(k, k, hi, lo, r, C, True) * beta[:, None]
            kc = k * (tl.exp(hi) * tl.exp(lo)) * beta[:, None]
        else:
            if HAS_G:
                g = _rows1(g_ptr, tail_ptr, b * sgb + h * sgh, sgt, t, rb, L, 2 * BK, TW, bh, C)
                hi, lo = _cum(g)
            else:
                hi = tl.zeros([C], dtype=tl.float32)
                lo = tl.zeros([C], dtype=tl.float32)
            kk = tl.dot(k, tl.trans(k), input_precision="ieee")
            decay = tl.exp(tl.where(strict, (hi[:, None] - hi[None, :]) + (lo[:, None] - lo[None, :]),
                                    float("-inf")))
            M = kk * decay * beta[:, None]
            kc = k * (tl.exp(hi) * tl.exp(lo))[:, None] * beta[:, None]
        # (I + M)^-1 by forward substitution: row i = e_i - sum_{j<i} M_ij row_j
        X = tl.where(r[:, None] == r[None, :], 1.0, 0.0)
        for i in range(1, C):
            m_row = tl.sum(tl.where(r[:, None] == i, M, 0.0), axis=0)
            upd = tl.sum(m_row[:, None] * X, axis=0)
            X = tl.where(r[:, None] == i, X - upd[None, :], X)
        wk = tl.dot(X, kc, input_precision="ieee")
        wv = tl.dot(X, v * beta[:, None], input_precision="ieee")
        base = bh * (NCH * C)
        tl.store(wk_ptr + (base + t[:, None]) * BK + dk[None, :], wk)
        tl.store(wv_ptr + (base + t[:, None]) * BDV + dvv[None, :], wv)

    _FWD_DNS = ["T", "NCH", "HAS_S0", "STORE_S", "TAILW", "nsb", "sqb", "sqt", "sqh", "skb", "skt", "skh",
                "svb", "svt", "svh", "sgb", "sgt", "sgh", "sbb", "sbt", "sbh", "sob", "sot", "soh"]
    _FWD_DNA = ["q_ptr", "k_ptr", "v_ptr", "g_ptr", "b_ptr", "wk_ptr", "wv_ptr", "s0_ptr", "o_ptr", "sf_ptr",
                "sb_ptr", "tail_ptr", "tout_ptr", "n_ptr", "nout_ptr"]

    @triton.jit(do_not_specialize=_FWD_DNS, do_not_specialize_on_alignment=_FWD_DNA)
    def _la_fwd(q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, wk_ptr, wv_ptr, s0_ptr, o_ptr, sf_ptr,
                sb_ptr, tail_ptr, tout_ptr, n_ptr, nout_ptr,
                T, H, DK, DV, NCH, scale, HAS_S0, STORE_S, TAILW, nsb,
                sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sgb, sgt, sgh, sbb, sbt, sbh, sob, sot, soh,
                HAS_G: tl.constexpr, CHANNEL: tl.constexpr, DELTA: tl.constexpr,
                C: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
                BDV: tl.constexpr, PREC: tl.constexpr, TW: tl.constexpr):
        """One pass forward. A whole sequence: rows 0 .. T - 1 from the call's tensors, the state from
        ``s0`` (HAS_S0) or zeros, the final state to ``sf`` (STORE_S). Anchored (TAILW): this row's
        sequence is the ``n[b]`` tail rows of the buffer ``tail`` (the tokens since the last chunk
        boundary) followed by the call's T rows, ``s0`` is the boundary state, outputs are stored for
        the call's rows only, the state after the last full chunk goes to ``sb`` and the rows after
        it to ``tout`` / ``nout``. Both kinds run this one binary (runtime flags only)."""
        vb = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        rb = tl.load(n_ptr + b * nsb)
        L = rb + T
        nf = (L - 1) // C          # the chunk holding the last row
        nt = L // C                # full chunks; the rows from nt * C on are the next tail
        r = tl.arange(0, C)
        dk = tl.arange(0, BK)
        cv = vb * BV + tl.arange(0, BV)
        cm = cv < DV
        km = dk < DK
        lower = r[:, None] >= r[None, :]
        S = tl.zeros([BK, BV], dtype=tl.float32)
        if HAS_S0:
            S = tl.load(s0_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :],
                        mask=km[:, None] & cm[None, :], other=0.0).to(tl.float32)
        if STORE_S:
            if L == 0:
                tl.store(sf_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :], S,
                         mask=km[:, None] & cm[None, :])
        for n in range(0, NCH):
            t = n * C + r
            tm = (t >= rb) & (t < L)
            q = _rows(q_ptr, tail_ptr, b * sqb + h * sqh, sqt, t, rb, L, dk, km, 0, TW, bh, C)
            k = _rows(k_ptr, tail_ptr, b * skb + h * skh, skt, t, rb, L, dk, km, BK, TW, bh, C)
            if CHANNEL:
                g = _rows(g_ptr, tail_ptr, b * sgb + h * sgh, sgt, t, rb, L, dk, km, 2 * BK, TW, bh, C)
                hi, lo = _cum(g)                                       # [C, BK]
                lhi = tl.sum(tl.where(r[:, None] == C - 1, hi, 0.0), axis=0)   # [BK]
                llo = tl.sum(tl.where(r[:, None] == C - 1, lo, 0.0), axis=0)
                A = _channel_scores(q, k, hi, lo, r, C, False)
            elif HAS_G:
                g = _rows1(g_ptr, tail_ptr, b * sgb + h * sgh, sgt, t, rb, L, 2 * BK, TW, bh, C)
                hi, lo = _cum(g)
                lhi = tl.sum(tl.where(r == C - 1, hi, 0.0), axis=0)
                llo = tl.sum(tl.where(r == C - 1, lo, 0.0), axis=0)
                # the decays are row scales: (q * e^c) S = e^c (q S) and (k * e^(l - c))^T U =
                # k^T (e^(l - c) U), so q and k stay the only key width operands (shared memory)
                rs_q = tl.exp(hi) * tl.exp(lo)
                rs_u = tl.exp((lhi - hi) + (llo - lo))
                A = tl.dot(q, tl.trans(k), input_precision=PREC) * \
                    tl.exp(tl.where(lower, (hi[:, None] - hi[None, :]) + (lo[:, None] - lo[None, :]),
                                    float("-inf")))
            else:
                A = tl.where(lower, tl.dot(q, tl.trans(k), input_precision=PREC), 0.0)
            if DELTA:
                base = bh * (NCH * C)
                wk = tl.load(wk_ptr + (base + t[:, None]) * BK + dk[None, :])
                wv = tl.load(wv_ptr + (base + t[:, None]) * BDV + cv[None, :], mask=cm[None, :], other=0.0)
                U = wv - tl.dot(wk, S, input_precision=PREC)
            else:
                U = _rows(v_ptr, tail_ptr, b * svb + h * svh, svt, t, rb, L, cv, cm, 3 * BK, TW, bh, C)
            if CHANNEL:
                qS = tl.dot(q * (tl.exp(hi) * tl.exp(lo)), S, input_precision=PREC)
            else:
                qS = tl.dot(q, S, input_precision=PREC)
                if HAS_G:
                    qS = qS * rs_q[:, None]
            o = (qS + tl.dot(A, U, input_precision=PREC)) * scale
            tl.store(o_ptr + b * sob + h * soh + (t - rb)[:, None] * sot + cv[None, :],
                     o.to(o_ptr.dtype.element_ty), mask=tm[:, None] & cm[None, :])
            if TAILW:
                if n == nt:   # the rows after the last full chunk become the next call's tail
                    tr = t < L
                    trow = tout_ptr + (bh * C + r) * TW
                    if DELTA:
                        vv = _rows(v_ptr, tail_ptr, b * svb + h * svh, svt, t, rb, L, cv, cm, 3 * BK, TW, bh, C)
                    else:
                        vv = U
                    tl.store(trow[:, None] + 3 * BK + cv[None, :], vv, mask=tr[:, None] & cm[None, :])
                    if vb == 0:
                        tl.store(trow[:, None] + dk[None, :], q, mask=tr[:, None] & km[None, :])
                        tl.store(trow[:, None] + BK + dk[None, :], k, mask=tr[:, None] & km[None, :])
                        if CHANNEL:
                            tl.store(trow[:, None] + 2 * BK + dk[None, :], g, mask=tr[:, None] & km[None, :])
                        elif HAS_G:
                            tl.store(trow + 2 * BK, g, mask=tr)
                        if DELTA:
                            bb = _rows1(b_ptr, tail_ptr, b * sbb + h * sbh, sbt, t, rb, L, 3 * BK + BDV, TW,
                                        bh, C)
                            tl.store(trow + 3 * BK + BDV, bb, mask=tr)
            if CHANNEL:
                S = S * (tl.exp(lhi) * tl.exp(llo))[:, None] + \
                    tl.dot(tl.trans(k * tl.exp((lhi[None, :] - hi) + (llo[None, :] - lo))), U,
                           input_precision=PREC)
            elif HAS_G:
                S = S * (tl.exp(lhi) * tl.exp(llo)) + tl.dot(tl.trans(k), U * rs_u[:, None],
                                                             input_precision=PREC)
            else:
                S = S + tl.dot(tl.trans(k), U, input_precision=PREC)
            if STORE_S:
                if n == nf:
                    tl.store(sf_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :], S,
                             mask=km[:, None] & cm[None, :])
            if TAILW:
                if n == nt - 1:   # the new boundary state
                    tl.store(sb_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :], S,
                             mask=km[:, None] & cm[None, :])
        if TAILW:
            if (vb == 0) & (h == 0):
                tl.store(nout_ptr + b, L - nt * C)

    @triton.jit
    def _hdot(xa, xb, ya, yb, PREC: tl.constexpr):
        """A product over the key width from its two halves: the second half's dot accumulated onto
        the first half's, in key order, as one FMA dot over the whole width sums it."""
        return tl.dot(xb, yb, acc=tl.dot(xa, ya, input_precision=PREC), input_precision=PREC)

    @triton.jit(do_not_specialize=_FWD_DNS, do_not_specialize_on_alignment=_FWD_DNA)
    def _la_fwd_split(q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, wk_ptr, wv_ptr, s0_ptr, o_ptr, sf_ptr,
                      sb_ptr, tail_ptr, tout_ptr, n_ptr, nout_ptr,
                      T, H, DK, DV, NCH, scale, HAS_S0, STORE_S, TAILW, nsb,
                      sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sgb, sgt, sgh, sbb, sbt, sbh, sob, sot, soh,
                      HAS_G: tl.constexpr, DELTA: tl.constexpr, C: tl.constexpr, BK: tl.constexpr,
                      BV: tl.constexpr, BDV: tl.constexpr, PREC: tl.constexpr, TW: tl.constexpr):
        """``_la_fwd`` for no decay or a per head decay with the key width in two halves (``ksplit``):
        the state as two register halves, every product over the key width the second half's dot
        accumulated onto the first half's. The FMA dot sums its terms in key order from its
        accumulator, so the sums and their bits are the unsplit kernel's (tests/test_linattn_ksplit.py).
        Same runtime flags and unspecialized arguments as ``_la_fwd``."""
        vb = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        rb = tl.load(n_ptr + b * nsb)
        L = rb + T
        nf = (L - 1) // C
        nt = L // C
        r = tl.arange(0, C)
        da = tl.arange(0, BK // 2)
        db = BK // 2 + tl.arange(0, BK // 2)
        cv = vb * BV + tl.arange(0, BV)
        cm = cv < DV
        ma = da < DK
        mb = db < DK
        lower = r[:, None] >= r[None, :]
        Sa = tl.zeros([BK // 2, BV], dtype=tl.float32)
        Sb = tl.zeros([BK // 2, BV], dtype=tl.float32)
        sbase = bh * DK * DV
        if HAS_S0:
            Sa = tl.load(s0_ptr + sbase + da[:, None] * DV + cv[None, :], mask=ma[:, None] & cm[None, :],
                         other=0.0).to(tl.float32)
            Sb = tl.load(s0_ptr + sbase + db[:, None] * DV + cv[None, :], mask=mb[:, None] & cm[None, :],
                         other=0.0).to(tl.float32)
        if STORE_S:
            if L == 0:
                tl.store(sf_ptr + sbase + da[:, None] * DV + cv[None, :], Sa, mask=ma[:, None] & cm[None, :])
                tl.store(sf_ptr + sbase + db[:, None] * DV + cv[None, :], Sb, mask=mb[:, None] & cm[None, :])
        for n in range(0, NCH):
            t = n * C + r
            tm = (t >= rb) & (t < L)
            qa = _rows(q_ptr, tail_ptr, b * sqb + h * sqh, sqt, t, rb, L, da, ma, 0, TW, bh, C)
            qb = _rows(q_ptr, tail_ptr, b * sqb + h * sqh, sqt, t, rb, L, db, mb, 0, TW, bh, C)
            ka = _rows(k_ptr, tail_ptr, b * skb + h * skh, skt, t, rb, L, da, ma, BK, TW, bh, C)
            kb = _rows(k_ptr, tail_ptr, b * skb + h * skh, skt, t, rb, L, db, mb, BK, TW, bh, C)
            if HAS_G:
                g = _rows1(g_ptr, tail_ptr, b * sgb + h * sgh, sgt, t, rb, L, 2 * BK, TW, bh, C)
                hi, lo = _cum(g)
                lhi = tl.sum(tl.where(r == C - 1, hi, 0.0), axis=0)
                llo = tl.sum(tl.where(r == C - 1, lo, 0.0), axis=0)
                rs_q = tl.exp(hi) * tl.exp(lo)
                rs_u = tl.exp((lhi - hi) + (llo - lo))
                A = _hdot(qa, qb, tl.trans(ka), tl.trans(kb), PREC) * \
                    tl.exp(tl.where(lower, (hi[:, None] - hi[None, :]) + (lo[:, None] - lo[None, :]),
                                    float("-inf")))
            else:
                A = tl.where(lower, _hdot(qa, qb, tl.trans(ka), tl.trans(kb), PREC), 0.0)
            if DELTA:
                base = bh * (NCH * C)
                wka = tl.load(wk_ptr + (base + t[:, None]) * BK + da[None, :])
                wkb = tl.load(wk_ptr + (base + t[:, None]) * BK + db[None, :])
                wv = tl.load(wv_ptr + (base + t[:, None]) * BDV + cv[None, :], mask=cm[None, :], other=0.0)
                U = wv - _hdot(wka, wkb, Sa, Sb, PREC)
            else:
                U = _rows(v_ptr, tail_ptr, b * svb + h * svh, svt, t, rb, L, cv, cm, 3 * BK, TW, bh, C)
            qS = _hdot(qa, qb, Sa, Sb, PREC)
            if HAS_G:
                qS = qS * rs_q[:, None]
            o = (qS + tl.dot(A, U, input_precision=PREC)) * scale
            tl.store(o_ptr + b * sob + h * soh + (t - rb)[:, None] * sot + cv[None, :],
                     o.to(o_ptr.dtype.element_ty), mask=tm[:, None] & cm[None, :])
            if TAILW:
                if n == nt:   # the rows after the last full chunk become the next call's tail
                    tr = t < L
                    trow = tout_ptr + (bh * C + r) * TW
                    if DELTA:
                        vv = _rows(v_ptr, tail_ptr, b * svb + h * svh, svt, t, rb, L, cv, cm, 3 * BK, TW, bh, C)
                    else:
                        vv = U
                    tl.store(trow[:, None] + 3 * BK + cv[None, :], vv, mask=tr[:, None] & cm[None, :])
                    if vb == 0:
                        tl.store(trow[:, None] + da[None, :], qa, mask=tr[:, None] & ma[None, :])
                        tl.store(trow[:, None] + db[None, :], qb, mask=tr[:, None] & mb[None, :])
                        tl.store(trow[:, None] + BK + da[None, :], ka, mask=tr[:, None] & ma[None, :])
                        tl.store(trow[:, None] + BK + db[None, :], kb, mask=tr[:, None] & mb[None, :])
                        if HAS_G:
                            tl.store(trow + 2 * BK, g, mask=tr)
                        if DELTA:
                            bb = _rows1(b_ptr, tail_ptr, b * sbb + h * sbh, sbt, t, rb, L, 3 * BK + BDV, TW,
                                        bh, C)
                            tl.store(trow + 3 * BK + BDV, bb, mask=tr)
            if HAS_G:
                Uw = U * rs_u[:, None]
                Sa = Sa * (tl.exp(lhi) * tl.exp(llo)) + tl.dot(tl.trans(ka), Uw, input_precision=PREC)
                Sb = Sb * (tl.exp(lhi) * tl.exp(llo)) + tl.dot(tl.trans(kb), Uw, input_precision=PREC)
            else:
                Sa = Sa + tl.dot(tl.trans(ka), U, input_precision=PREC)
                Sb = Sb + tl.dot(tl.trans(kb), U, input_precision=PREC)
            if STORE_S:
                if n == nf:
                    tl.store(sf_ptr + sbase + da[:, None] * DV + cv[None, :], Sa, mask=ma[:, None] & cm[None, :])
                    tl.store(sf_ptr + sbase + db[:, None] * DV + cv[None, :], Sb, mask=mb[:, None] & cm[None, :])
            if TAILW:
                if n == nt - 1:   # the new boundary state
                    tl.store(sb_ptr + sbase + da[:, None] * DV + cv[None, :], Sa, mask=ma[:, None] & cm[None, :])
                    tl.store(sb_ptr + sbase + db[:, None] * DV + cv[None, :], Sb, mask=mb[:, None] & cm[None, :])
        if TAILW:
            if (vb == 0) & (h == 0):
                tl.store(nout_ptr + b, L - nt * C)


if triton is not None:

    @triton.jit
    def _la_carry(q_ptr, k_ptr, v_ptr, g_ptr, wk_ptr, u_ptr, s0_ptr, st_ptr, qs_ptr, sf_ptr,
                  T, H, DK, DV, NCH,
                  sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sgb, sgt, sgh,
                  HAS_G: tl.constexpr, CHANNEL: tl.constexpr, DELTA: tl.constexpr, HAS_S0: tl.constexpr,
                  STORE_S: tl.constexpr, QS1: tl.constexpr, C: tl.constexpr, BK: tl.constexpr,
                  BV: tl.constexpr, BDV: tl.constexpr, PREC: tl.constexpr):
        """Pass 1 of the two pass prefill: only what must be sequential. One program per (block of
        value columns, batch and head) walks the chunks in order 0, 1, 2, ... with its [dk, BV]
        slice of the state in float32 registers and per chunk does the two state dots: the pseudo
        values ``U = Wv - Wk S`` (delta; written over Wv in the scratch buffer) and the next state.
        What pass 2 needs of the state is stored per chunk: the state entering the chunk (carry
        ``state``) or, with QS1, the query projection ``(q * exp(c)) S`` (carry ``proj``: a third
        dot here, and a scratch buffer of the output's size instead of one state per chunk)."""
        vb = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        r = tl.arange(0, C)
        dk = tl.arange(0, BK)
        cv = vb * BV + tl.arange(0, BV)
        cm = cv < DV
        km = dk < DK
        if HAS_S0:
            S = tl.load(s0_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :],
                        mask=km[:, None] & cm[None, :], other=0.0).to(tl.float32)
        else:
            S = tl.zeros([BK, BV], dtype=tl.float32)
        for n in range(0, NCH):
            t = n * C + r
            tm = t < T
            row = bh * (NCH * C) + t
            k = tl.load(k_ptr + b * skb + h * skh + t[:, None] * skt + dk[None, :],
                        mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
            if CHANNEL:
                g = tl.load(g_ptr + b * sgb + h * sgh + t[:, None] * sgt + dk[None, :],
                            mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
                hi, lo = _cum(g)                                       # [C, BK]
                lhi = tl.sum(tl.where(r[:, None] == C - 1, hi, 0.0), axis=0)   # [BK]
                llo = tl.sum(tl.where(r[:, None] == C - 1, lo, 0.0), axis=0)
            elif HAS_G:
                g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt, mask=tm, other=0.0).to(tl.float32)
                hi, lo = _cum(g)
                lhi = tl.sum(tl.where(r == C - 1, hi, 0.0), axis=0)
                llo = tl.sum(tl.where(r == C - 1, lo, 0.0), axis=0)
                rs_q = tl.exp(hi) * tl.exp(lo)
                rs_u = tl.exp((lhi - hi) + (llo - lo))
            if QS1:
                q = tl.load(q_ptr + b * sqb + h * sqh + t[:, None] * sqt + dk[None, :],
                            mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
                if CHANNEL:
                    qS = tl.dot(q * (tl.exp(hi) * tl.exp(lo)), S, input_precision=PREC)
                else:
                    qS = tl.dot(q, S, input_precision=PREC)
                    if HAS_G:
                        qS = qS * rs_q[:, None]
                tl.store(qs_ptr + row[:, None] * BDV + cv[None, :], qS, mask=cm[None, :])
            else:
                tl.store(st_ptr + ((bh * NCH + n) * DK + dk[:, None]) * DV + cv[None, :], S,
                         mask=km[:, None] & cm[None, :])
            if DELTA:
                wk = tl.load(wk_ptr + row[:, None] * BK + dk[None, :])
                wv = tl.load(u_ptr + row[:, None] * BDV + cv[None, :], mask=cm[None, :], other=0.0)
                U = wv - tl.dot(wk, S, input_precision=PREC)
                tl.store(u_ptr + row[:, None] * BDV + cv[None, :], U, mask=cm[None, :])
            else:
                U = tl.load(v_ptr + b * svb + h * svh + t[:, None] * svt + cv[None, :],
                            mask=tm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            if CHANNEL:
                S = S * (tl.exp(lhi) * tl.exp(llo))[:, None] + \
                    tl.dot(tl.trans(k * tl.exp((lhi[None, :] - hi) + (llo[None, :] - lo))), U,
                           input_precision=PREC)
            elif HAS_G:
                S = S * (tl.exp(lhi) * tl.exp(llo)) + tl.dot(tl.trans(k), U * rs_u[:, None],
                                                             input_precision=PREC)
            else:
                S = S + tl.dot(tl.trans(k), U, input_precision=PREC)
        if STORE_S:
            tl.store(sf_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :], S,
                     mask=km[:, None] & cm[None, :])

    @triton.jit
    def _la_emit(q_ptr, k_ptr, v_ptr, g_ptr, u_ptr, st_ptr, qs_ptr, o_ptr,
                 T, H, DK, DV, NCH, scale,
                 sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sgb, sgt, sgh, sob, sot, soh,
                 HAS_G: tl.constexpr, CHANNEL: tl.constexpr, DELTA: tl.constexpr, QS1: tl.constexpr,
                 C: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, BDV: tl.constexpr,
                 PREC: tl.constexpr):
        """Pass 2 of the two pass prefill: one program per (chunk, block of value columns, batch
        and head), every chunk at once. It reads what pass 1 left for its chunk (the entering state
        or the query projection, and the pseudo values) and writes the chunk's outputs
        ``o = scale ((q * exp(c)) S + A U)``. No program reads what another one of this pass
        writes, so the launch order changes nothing."""
        n = tl.program_id(0)
        vb = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H
        h = bh % H
        r = tl.arange(0, C)
        dk = tl.arange(0, BK)
        cv = vb * BV + tl.arange(0, BV)
        cm = cv < DV
        km = dk < DK
        lower = r[:, None] >= r[None, :]
        t = n * C + r
        tm = t < T
        row = bh * (NCH * C) + t
        q = tl.load(q_ptr + b * sqb + h * sqh + t[:, None] * sqt + dk[None, :],
                    mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
        k = tl.load(k_ptr + b * skb + h * skh + t[:, None] * skt + dk[None, :],
                    mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
        if CHANNEL:
            g = tl.load(g_ptr + b * sgb + h * sgh + t[:, None] * sgt + dk[None, :],
                        mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
            hi, lo = _cum(g)                                           # [C, BK]
            A = _channel_scores(q, k, hi, lo, r, C, False)
        elif HAS_G:
            g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt, mask=tm, other=0.0).to(tl.float32)
            hi, lo = _cum(g)
            rs_q = tl.exp(hi) * tl.exp(lo)
            A = tl.dot(q, tl.trans(k), input_precision=PREC) * \
                tl.exp(tl.where(lower, (hi[:, None] - hi[None, :]) + (lo[:, None] - lo[None, :]),
                                float("-inf")))
        else:
            A = tl.where(lower, tl.dot(q, tl.trans(k), input_precision=PREC), 0.0)
        if DELTA:
            U = tl.load(u_ptr + row[:, None] * BDV + cv[None, :], mask=cm[None, :], other=0.0)
        else:
            U = tl.load(v_ptr + b * svb + h * svh + t[:, None] * svt + cv[None, :],
                        mask=tm[:, None] & cm[None, :], other=0.0).to(tl.float32)
        if QS1:
            qS = tl.load(qs_ptr + row[:, None] * BDV + cv[None, :], mask=cm[None, :], other=0.0)
        else:
            S = tl.load(st_ptr + ((bh * NCH + n) * DK + dk[:, None]) * DV + cv[None, :],
                        mask=km[:, None] & cm[None, :], other=0.0)
            if CHANNEL:
                qS = tl.dot(q * (tl.exp(hi) * tl.exp(lo)), S, input_precision=PREC)
            else:
                qS = tl.dot(q, S, input_precision=PREC)
                if HAS_G:
                    qS = qS * rs_q[:, None]
        o = (qS + tl.dot(A, U, input_precision=PREC)) * scale
        tl.store(o_ptr + b * sob + h * soh + t[:, None] * sot + cv[None, :],
                 o.to(o_ptr.dtype.element_ty), mask=tm[:, None] & cm[None, :])


if triton is not None:

    @triton.jit
    def _la_step(q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, s0_ptr, o_ptr, sf_ptr,
                 T, H, DK, DV, scale,
                 sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sgb, sgt, sgh, sbb, sbt, sbh, sob, sot, soh,
                 HAS_G: tl.constexpr, CHANNEL: tl.constexpr, DELTA: tl.constexpr, HAS_S0: tl.constexpr,
                 STORE_S: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
        """The recurrence one step at a time (decode, T below a chunk), one program per block of
        value columns and head, the [dk, BV] state slice in float32 registers. Per step: decay the
        state, (delta) u = beta (v - k^T S), S += k u^T, o = scale q^T S. Every sum is over the key
        width in one tl.sum whose order the dims and warps fix, so the bits depend on the inputs only."""
        vb = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        dk = tl.arange(0, BK)
        cv = vb * BV + tl.arange(0, BV)
        cm = cv < DV
        km = dk < DK
        if HAS_S0:
            S = tl.load(s0_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :],
                        mask=km[:, None] & cm[None, :], other=0.0).to(tl.float32)
        else:
            S = tl.zeros([BK, BV], dtype=tl.float32)
        for t in range(0, T):
            q = tl.load(q_ptr + b * sqb + h * sqh + t * sqt + dk, mask=km, other=0.0).to(tl.float32)
            k = tl.load(k_ptr + b * skb + h * skh + t * skt + dk, mask=km, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + b * svb + h * svh + t * svt + cv, mask=cm, other=0.0).to(tl.float32)
            if CHANNEL:
                g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt + dk, mask=km, other=0.0).to(tl.float32)
                S = S * tl.exp(g)[:, None]
            elif HAS_G:
                g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt).to(tl.float32)
                S = S * tl.exp(g)
            if DELTA:
                beta = tl.load(b_ptr + b * sbb + h * sbh + t * sbt).to(tl.float32)
                u = (v - tl.sum(k[:, None] * S, axis=0)) * beta
            else:
                u = v
            S = S + k[:, None] * u[None, :]
            o = tl.sum(q[:, None] * S, axis=0) * scale
            tl.store(o_ptr + b * sob + h * soh + t * sot + cv, o.to(o_ptr.dtype.element_ty), mask=cm)
        if STORE_S:
            tl.store(sf_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :], S,
                     mask=km[:, None] & cm[None, :])


# Calls of at most this many steps run _la_step (decode) in the fast decode mode (op.decode_mode); a
# dims only rule. On since 2026-12-01 (maintainer decision): bitwise repeatable and batch invariant
# (tests/test_linattn_decode_mode.py), PROVISIONAL 2026-11-30 decode rows TIE with fla at the Gated
# DeltaNet width and 1.4x faster at the SSD width, 5x to 7x faster than the chunk path. The trainer
# decode mode keeps the chunk kernels (and LinAttnDecoder the anchored decode).
STEP_MAX_T = 1


def step_config(dk: int, dv: int) -> Dict[str, int]:
    """Launch config of the step kernel, from the dims only: the whole key width in one block (the
    order of every sum over it is then fixed), up to 32 value columns per program, 4 warps. CHUNK is
    the chunk of the backward (the chunked form's autograd, as for the chunk kernels)."""
    return {"STEP": 1, "CHUNK": DET_CHUNK, "BK": _pow2(dk), "BV": min(BV_DEFAULT, _pow2(dv)), "num_warps": 4}


def step_forward(q, k, v, g, beta, *, rule: str, scale: float, initial_state, cfg: Dict[str, int],
                 store_state: bool = True):
    """Run ``_la_step``: same arguments and results as ``forward``."""
    if not available():
        raise LinAttnError("[TS1061] the linear attention kernels need Triton and a CUDA GPU")
    B, T, H, DK = q.shape
    DV = v.shape[-1]
    BK, BV = cfg["BK"], cfg["BV"]
    dev = q.device
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    o = torch.empty(B, T, H, DV, dtype=v.dtype, device=dev)
    sf = torch.empty(B, H, DK, DV, dtype=torch.float32, device=dev) if store_state else o
    s0 = initial_state.contiguous() if initial_state is not None else o
    has_g = g is not None
    channel = has_g and g.dim() == 4
    if channel and g.stride(-1) != 1:
        g = g.contiguous()
    gg = g if has_g else q
    gs = (g.stride(0), g.stride(1), g.stride(2)) if has_g else (0, 0, 0)
    delta = rule == "delta"
    bb = beta if delta else q
    bs = (beta.stride(0), beta.stride(1), beta.stride(2)) if delta else (0, 0, 0)
    _la_step[(-(-DV // BV), B * H)](
        q, k, v, gg, bb, s0, o, sf, T, H, DK, DV, float(scale),
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), *gs, *bs, o.stride(0), o.stride(1), o.stride(2),
        HAS_G=has_g, CHANNEL=channel, DELTA=delta, HAS_S0=initial_state is not None, STORE_S=store_state,
        BK=BK, BV=BV, num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
    return o, (sf if store_state else None)


_ZEROS: Dict[str, torch.Tensor] = {}


def _zero_rows(dev) -> torch.Tensor:
    """One int32 zero per device: the tail length of every row of a whole sequence call."""
    key = str(dev)
    z = _ZEROS.get(key)
    if z is None:
        z = _ZEROS[key] = torch.zeros(1, dtype=torch.int32, device=dev)
    return z


# The strict float32 one pass kernel at key width 128 held the [BK, BV] state and the [C, BK] q and k
# tiles of its FMA dots in registers at once: 255 registers and about 265 spilled per thread at the
# default tile (ptxas, RTX 5070 Ti, 2026-11-30). ``ksplit`` runs it with the key width in halves
# (``_la_fwd_split``), same bits (tests/test_linattn_ksplit.py). Not for a per key channel decay (its
# running sums are [C, BK] tiles) or TF32 dots. KSPLIT = False keeps the unsplit binary (the bitwise
# baseline of the test).
# Key width 256 is not split: at chunk 64 the split kernel needs 131 to 152 KB of shared memory (over the
# 99 KB of an sm_120 block, PC 2026-12-01).
KSPLIT = True
KSPLIT_BK = (128,)
LAST_FWD = [None]   # the compiled one pass forward of the last launch (its registers and spills, for tests)


def ksplit(BK: int, channel: bool, allow_tf32: bool) -> bool:
    """Whether the one pass forward runs with the key width in halves (dims, decay kind, precision)."""
    return bool(KSPLIT) and BK in KSPLIT_BK and not channel and not allow_tf32


def tail_width(BK: int, BDV: int) -> int:
    """Columns of one row of the anchored tail buffer: q [0, BK), k [BK, 2 BK), the log decay
    [2 BK, 3 BK) (one column for a per head decay), v [3 BK, 3 BK + BDV), beta at 3 BK + BDV."""
    return 3 * BK + BDV + 16


def _launch(q, k, v, g, beta, *, rule, scale, initial_state, cfg, allow_tf32, store_state, anch=None):
    """Launch ``_la_prep`` (delta) and ``_la_fwd``. ``anch``: None for a whole sequence, else the
    anchored buffers {tail, tout, n, nout, sb} (anchored.py)."""
    B, T, H, DK = q.shape
    DV = v.shape[-1]
    C, BK, BV = cfg["CHUNK"], cfg["BK"], cfg["BV"]
    BDV = _pow2(DV)
    TW = tail_width(BK, BDV)
    dev = q.device
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    o = torch.empty(B, T, H, DV, dtype=v.dtype, device=dev)
    if anch is None:
        NCH = -(-T // C)
        tail = tout = nout = sb = o
        nrows, nsb = _zero_rows(dev), 0
    else:
        NCH = -(-(C - 1 + T) // C)        # enough chunks for the longest tail plus the call's rows
        tail, tout, nrows, nout, sb = anch["tail"], anch["tout"], anch["n"], anch["nout"], anch["sb"]
        nsb = 1
    sf = torch.empty(B, H, DK, DV, dtype=torch.float32, device=dev) if store_state else o
    s0 = initial_state.contiguous() if initial_state is not None else o
    has_g = g is not None
    channel = has_g and g.dim() == 4
    if channel and g.stride(-1) != 1:
        g = g.contiguous()
    gg = g if has_g else q
    gs = (g.stride(0), g.stride(1), g.stride(2)) if has_g else (0, 0, 0)
    delta = rule == "delta"
    bb = beta if delta else q
    bs = (beta.stride(0), beta.stride(1), beta.stride(2)) if delta else (0, 0, 0)
    if delta:
        _check_offsets(B * H * NCH * C * max(BK, BDV), "the delta rule", (B, T, H, DK, DV))
        wk = torch.empty(B * H * NCH * C * BK, dtype=torch.float32, device=dev)
        wv = torch.empty(B * H * NCH * C * BDV, dtype=torch.float32, device=dev)
        if NCH:
            _la_prep[(NCH, B * H)](
                k, v, gg, bb, wk, wv, tail, nrows, T, H, DK, DV, NCH, nsb,
                k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), *gs, *bs,
                HAS_G=has_g, CHANNEL=channel, C=C, BK=BK, BDV=BDV, TW=TW, num_warps=PREP_WARPS, num_stages=1,
                enable_fp_fusion=False)
    else:
        wk = wv = o
    prec = "tf32" if allow_tf32 else "ieee"
    split = ksplit(BK, channel, allow_tf32)
    kern = _la_fwd_split if split else _la_fwd
    flags = {} if split else {"CHANNEL": channel}
    LAST_FWD[0] = kern[(-(-DV // BV), B * H)](
        q, k, v, gg, bb, wk, wv, s0, o, sf, sb, tail, tout, nrows, nout,
        T, H, DK, DV, NCH, float(scale), int(initial_state is not None), int(store_state), int(anch is not None), nsb,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), *gs, *bs, o.stride(0), o.stride(1), o.stride(2),
        HAS_G=has_g, DELTA=delta, C=C, BK=BK, BV=BV, BDV=BDV, PREC=prec, TW=TW, **flags,
        num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
    return o, (sf if store_state else None)


def forward(q, k, v, g, beta, *, rule: str, scale: float, initial_state, cfg: Dict[str, int],
            allow_tf32: bool = False, store_state: bool = True):
    """Run the kernels. q, k, v: [B, T, H, d] (any strides with a unit last stride), g: [B, T, H]
    or None, beta: [B, T, H] for the delta rule. Returns (o [B, T, H, dv] in v's dtype, final state
    [B, H, dk, dv] float32 or None)."""
    if not available():
        raise LinAttnError("[TS1061] the linear attention kernels need Triton and a CUDA GPU")
    return _launch(q, k, v, g, beta, rule=rule, scale=scale, initial_state=initial_state, cfg=cfg,
                   allow_tf32=allow_tf32, store_state=store_state)


# ----------------------------------------------------------------------------- two pass prefill
# Pass 1 (_la_carry) carries the state chunk to chunk; pass 2 (_la_emit) writes every chunk's
# outputs in parallel. Calls of at least this many steps run it; a dims only rule. 0 = off: the two
# pass kernels are checked against float64 and bitwise stable (tests/test_linattn.py) but their speed
# against the one pass kernel was not measured on an idle GPU (2026-11-28, docs/LINEAR_ATTENTION.md
# section 12), so the default stays the one pass kernel until it is.
TWO_PASS_MIN_T = 0
CARRIES = ("state", "proj")
# The default carry never depends on the batch or the length: "proj" needs a scratch buffer of the
# output's size, whatever the call. "state" stores one [dk, dv] state per chunk, so its memory grows
# with B T dk dv / chunk and it is refused (TS1061) above STATE_SCRATCH_MAX bytes; it runs only when
# a call names it. Nothing may pick the carry from the call's size: the two carries give the same
# bits with no decay and with a per head decay in every case tested, but with a per key channel
# decay and a key width under 64 they differ in the last place (measured 2026-11-28).
CARRY_DEFAULT = "proj"
STATE_SCRATCH_MAX = 1 << 30


def state_scratch_bytes(B: int, T: int, H: int, dk: int, dv: int, chunk: int) -> int:
    """Bytes carry ``state`` stores: one float32 [dk, dv] state per chunk, batch and head."""
    return 4 * B * H * (-(-T // chunk)) * dk * dv


def _check_offsets(elements: int, what: str, shape) -> None:
    """The kernels index their scratch buffers with 32 bit offsets: refuse what would wrap."""
    if elements >= 2 ** 31:
        raise LinAttnError(f"[TS1061] {what} of this call {tuple(shape)} needs {elements} scratch elements, more "
                           "than the kernels' 32 bit offsets reach; split the batch or use impl='chunked'")

# (key block, TF32 dots): (pass 1 value block, pass 1 warps, pass 2 value block, pass 2 warps).
# Dims only. These start from the one pass kernel's measured tile (32 value columns, 4 warps up to a
# key width of 64, 8 above); scripts/bench_linattn_prefill.py --sweep measures the alternatives.
TILES: Dict[tuple, tuple] = {
    (64, False): (32, 4, 32, 4),
    (64, True): (32, 4, 32, 4),
    (128, False): (32, 8, 32, 8),
    (128, True): (32, 8, 32, 8),
}


def two_pass_config(dk: int, dv: int, *, deterministic: bool, chunk: Optional[int] = None,
                    allow_tf32: bool = False, carry: Optional[str] = None) -> Dict[str, int]:
    """Launch config of the two pass prefill, from the head dims and the dot precision only (never
    the SM count, the batch or the length). ``carry``: what pass 1 leaves for pass 2 of the state,
    ``"state"`` (the state entering every chunk) or ``"proj"`` (the query projection)."""
    BK, BDV = _pow2(dk), _pow2(dv)
    if deterministic and chunk not in (None, DET_CHUNK):
        raise LinAttnError(f"[TS1063] deterministic mode pins the chunk to {DET_CHUNK} (the reduction order "
                           f"must not depend on the caller or the GPU); got chunk={chunk}")
    c = DET_CHUNK if chunk is None else chunk
    if c not in CHUNKS:
        raise LinAttnError(f"[TS1061] the Triton kernels compile chunk sizes {CHUNKS}, got {c}")
    carry = CARRY_DEFAULT if carry is None else carry
    if carry not in CARRIES:
        raise LinAttnError(f"[TS1061] carry must be one of {CARRIES}, got {carry!r}")
    bv, w, bv2, w2 = TILES.get((BK, bool(allow_tf32)), (BV_DEFAULT, _warps(BK), BV_DEFAULT, _warps(BK)))
    return {"PASSES": 2, "CHUNK": c, "BK": BK, "BV": min(bv, BDV), "num_warps": w,
            "BV2": min(bv2, BDV), "warps2": w2, "QS1": int(carry == "proj")}


def check_two_pass_config(cfg: Dict[str, int], dk: int, dv: int, deterministic: bool) -> None:
    """Refuse a two pass launch config the kernels cannot run.

    Args:
        cfg: the config.
        dk: the key width.
        dv: the value width.
        deterministic: the deterministic mode.

    Raises:
        LinAttnError: TS1063 or TS1061 as ``check_config``, TS1061 for a second pass block or warp count
            it does not take.
    """
    check_config(cfg, dk, dv, deterministic)
    bv2 = cfg.get("BV2", 0)
    if bv2 < 16 or bv2 & (bv2 - 1) or cfg.get("QS1") not in (0, 1) or cfg.get("warps2") not in (1, 2, 4, 8, 16):
        raise LinAttnError(f"[TS1061] invalid two pass launch config {cfg} for dk={dk}, dv={dv}")


def forward2(q, k, v, g, beta, *, rule: str, scale: float, initial_state, cfg: Dict[str, int],
             allow_tf32: bool = False, store_state: bool = True):
    """The two pass prefill: ``_la_prep`` (delta), ``_la_carry``, ``_la_emit``. Same arguments and
    results as ``forward``."""
    if not available():
        raise LinAttnError("[TS1061] the linear attention kernels need Triton and a CUDA GPU")
    B, T, H, DK = q.shape
    DV = v.shape[-1]
    C, BK, BV, BV2, qs1 = cfg["CHUNK"], cfg["BK"], cfg["BV"], cfg["BV2"], bool(cfg["QS1"])
    BDV = _pow2(DV)
    dev = q.device
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    o = torch.empty(B, T, H, DV, dtype=v.dtype, device=dev)
    NCH = -(-T // C)
    sf = torch.empty(B, H, DK, DV, dtype=torch.float32, device=dev) if store_state else o
    s0 = initial_state.contiguous() if initial_state is not None else o
    has_g = g is not None
    channel = has_g and g.dim() == 4
    if channel and g.stride(-1) != 1:
        g = g.contiguous()
    gg = g if has_g else q
    gs = (g.stride(0), g.stride(1), g.stride(2)) if has_g else (0, 0, 0)
    delta = rule == "delta"
    rows = B * H * NCH * C
    _check_offsets(rows * max(BK if delta else 0, BDV if (delta or qs1) else 0), "the two pass prefill",
                   (B, T, H, DK, DV))
    if qs1:
        st = o
        qs = torch.empty(rows * BDV, dtype=torch.float32, device=dev)
    else:
        nbytes = state_scratch_bytes(B, T, H, DK, DV, C)
        _check_offsets(nbytes // 4, "carry 'state'", (B, T, H, DK, DV))
        if nbytes > STATE_SCRATCH_MAX:
            raise LinAttnError(f"[TS1061] carry 'state' would store {nbytes >> 20} MiB of per chunk states "
                               f"(limit {STATE_SCRATCH_MAX >> 20} MiB); use carry='proj' or passes=1")
        st = torch.empty(B * H * NCH * DK * DV, dtype=torch.float32, device=dev)
        qs = o
    if delta:
        wk = torch.empty(rows * BK, dtype=torch.float32, device=dev)
        u = torch.empty(rows * BDV, dtype=torch.float32, device=dev)
        if NCH:
            _la_prep[(NCH, B * H)](
                k, v, gg, beta, wk, u, o, _zero_rows(dev), T, H, DK, DV, NCH, 0,
                k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
                *gs, beta.stride(0), beta.stride(1), beta.stride(2),
                HAS_G=has_g, CHANNEL=channel, C=C, BK=BK, BDV=BDV, TW=tail_width(BK, BDV), num_warps=PREP_WARPS,
                num_stages=1, enable_fp_fusion=False)
    else:
        wk = u = o
    prec = "tf32" if allow_tf32 else "ieee"
    _la_carry[(-(-DV // BV), B * H)](
        q, k, v, gg, wk, u, s0, st, qs, sf, T, H, DK, DV, NCH,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), *gs,
        HAS_G=has_g, CHANNEL=channel, DELTA=delta, HAS_S0=initial_state is not None, STORE_S=store_state,
        QS1=qs1, C=C, BK=BK, BV=BV, BDV=BDV, PREC=prec, num_warps=cfg["num_warps"], num_stages=1,
        enable_fp_fusion=False)
    if NCH:
        _la_emit[(NCH, -(-DV // BV2), B * H)](
            q, k, v, gg, u, st, qs, o, T, H, DK, DV, NCH, float(scale),
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), *gs, o.stride(0), o.stride(1), o.stride(2),
            HAS_G=has_g, CHANNEL=channel, DELTA=delta, QS1=qs1, C=C, BK=BK, BV=BV2, BDV=BDV, PREC=prec,
            num_warps=cfg["warps2"], num_stages=1, enable_fp_fusion=False)
    return o, (sf if store_state else None)
