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


def config(B: int, H: int, dk: int, dv: int, *, deterministic: bool, chunk: Optional[int] = None) -> Dict[str, int]:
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
    return {"CHUNK": c, "BK": BK, "BV": min(BV_DEFAULT, BDV), "num_warps": _warps(BK)}


def check_config(cfg: Dict[str, int], dk: int, dv: int, deterministic: bool) -> None:
    if deterministic and cfg["CHUNK"] != DET_CHUNK:
        raise LinAttnError(f"[TS1063] launch config {cfg} does not use the pinned deterministic chunk {DET_CHUNK}")
    if cfg["CHUNK"] not in CHUNKS or cfg["BK"] < dk or cfg["BV"] < 16 or cfg["BV"] & (cfg["BV"] - 1):
        raise LinAttnError(f"[TS1061] invalid launch config {cfg} for dk={dk}, dv={dv}")


if triton is not None:

    @triton.jit
    def _channel_scores(a, kt, cum, r, C: tl.constexpr, STRICT: tl.constexpr):
        """[C, C] scores sum_d a_id kt_jd exp(c_id - c_jd) for j <= i (j < i when STRICT), else 0,
        one row i at a time: row i of a and of the running sums, then kt * exp(c_i - c) over the
        allowed j (exponents at most 0), reduced over the key channels."""
        out = tl.zeros([C, C], dtype=tl.float32)
        for i in range(0, C):
            sel = r[:, None] == i
            ai = tl.sum(tl.where(sel, a, 0.0), axis=0)               # [BK]
            ci = tl.sum(tl.where(sel, cum, 0.0), axis=0)             # [BK]
            if STRICT:
                ok = r < i
            else:
                ok = r <= i
            w = tl.exp(tl.where(ok[:, None], ci[None, :] - cum, float("-inf")))
            row = tl.sum(kt * w * ai[None, :], axis=1)               # [C], over j
            out = tl.where(r[:, None] == i, row[None, :], out)
        return out

    @triton.jit
    def _la_prep(k_ptr, v_ptr, g_ptr, b_ptr, wk_ptr, wv_ptr,
                 T, H, DK, DV,
                 skb, skt, skh, svb, svt, svh, sgb, sgt, sgh, sbb, sbt, sbh,
                 HAS_G: tl.constexpr, CHANNEL: tl.constexpr, C: tl.constexpr, BK: tl.constexpr,
                 BDV: tl.constexpr):
        n = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        r = tl.arange(0, C)
        t = n * C + r
        tm = t < T
        dk = tl.arange(0, BK)
        dvv = tl.arange(0, BDV)
        k = tl.load(k_ptr + b * skb + h * skh + t[:, None] * skt + dk[None, :],
                    mask=tm[:, None] & (dk[None, :] < DK), other=0.0).to(tl.float32)
        v = tl.load(v_ptr + b * svb + h * svh + t[:, None] * svt + dvv[None, :],
                    mask=tm[:, None] & (dvv[None, :] < DV), other=0.0).to(tl.float32)
        beta = tl.load(b_ptr + b * sbb + h * sbh + t * sbt, mask=tm, other=0.0).to(tl.float32)
        strict = r[:, None] > r[None, :]
        if CHANNEL:
            g = tl.load(g_ptr + b * sgb + h * sgh + t[:, None] * sgt + dk[None, :],
                        mask=tm[:, None] & (dk[None, :] < DK), other=0.0).to(tl.float32)
            cum = tl.cumsum(g, 0)                                   # [C, BK]
            M = _channel_scores(k, k, cum, r, C, True) * beta[:, None]
            kc = k * tl.exp(cum) * beta[:, None]
        else:
            if HAS_G:
                g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt, mask=tm, other=0.0).to(tl.float32)
                cum = tl.cumsum(g, 0)
            else:
                cum = tl.zeros([C], dtype=tl.float32)
            kk = tl.dot(k, tl.trans(k), input_precision="ieee")
            decay = tl.exp(tl.where(strict, cum[:, None] - cum[None, :], float("-inf")))
            M = kk * decay * beta[:, None]
            kc = k * tl.exp(cum)[:, None] * beta[:, None]
        # (I + M)^-1 by forward substitution: row i = e_i - sum_{j<i} M_ij row_j
        X = tl.where(r[:, None] == r[None, :], 1.0, 0.0)
        for i in range(1, C):
            m_row = tl.sum(tl.where(r[:, None] == i, M, 0.0), axis=0)
            upd = tl.sum(m_row[:, None] * X, axis=0)
            X = tl.where(r[:, None] == i, X - upd[None, :], X)
        wk = tl.dot(X, kc, input_precision="ieee")
        wv = tl.dot(X, v * beta[:, None], input_precision="ieee")
        base = bh * (tl.num_programs(0) * C)
        tl.store(wk_ptr + (base + t[:, None]) * BK + dk[None, :], wk)
        tl.store(wv_ptr + (base + t[:, None]) * BDV + dvv[None, :], wv)

    @triton.jit
    def _la_fwd(q_ptr, k_ptr, v_ptr, g_ptr, wk_ptr, wv_ptr, s0_ptr, o_ptr, sf_ptr,
                T, H, DK, DV, NCH, scale,
                sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sgb, sgt, sgh, sob, sot, soh,
                HAS_G: tl.constexpr, CHANNEL: tl.constexpr, DELTA: tl.constexpr, HAS_S0: tl.constexpr,
                STORE_S: tl.constexpr, C: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
                BDV: tl.constexpr, PREC: tl.constexpr):
        vb = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        r = tl.arange(0, C)
        dk = tl.arange(0, BK)
        cv = vb * BV + tl.arange(0, BV)
        cm = cv < DV
        km = dk < DK
        lower = r[:, None] >= r[None, :]
        if HAS_S0:
            S = tl.load(s0_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :],
                        mask=km[:, None] & cm[None, :], other=0.0).to(tl.float32)
        else:
            S = tl.zeros([BK, BV], dtype=tl.float32)
        for n in range(0, NCH):
            t = n * C + r
            tm = t < T
            q = tl.load(q_ptr + b * sqb + h * sqh + t[:, None] * sqt + dk[None, :],
                        mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
            k = tl.load(k_ptr + b * skb + h * skh + t[:, None] * skt + dk[None, :],
                        mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
            if CHANNEL:
                g = tl.load(g_ptr + b * sgb + h * sgh + t[:, None] * sgt + dk[None, :],
                            mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
                cum = tl.cumsum(g, 0)                                  # [C, BK]
                last = tl.sum(tl.where(r[:, None] == C - 1, cum, 0.0), axis=0)   # [BK]
                A = _channel_scores(q, k, cum, r, C, False)
            elif HAS_G:
                g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt, mask=tm, other=0.0).to(tl.float32)
                cum = tl.cumsum(g, 0)
                last = tl.sum(tl.where(r == C - 1, cum, 0.0), axis=0)
                # the decays are row scales: (q * e^c) S = e^c (q S) and (k * e^(l - c))^T U =
                # k^T (e^(l - c) U), so q and k stay the only key width operands (shared memory)
                rs_q = tl.exp(cum)
                rs_u = tl.exp(last - cum)
                A = tl.dot(q, tl.trans(k), input_precision=PREC) * \
                    tl.exp(tl.where(lower, cum[:, None] - cum[None, :], float("-inf")))
            else:
                A = tl.where(lower, tl.dot(q, tl.trans(k), input_precision=PREC), 0.0)
            if DELTA:
                base = bh * (NCH * C)
                wk = tl.load(wk_ptr + (base + t[:, None]) * BK + dk[None, :])
                wv = tl.load(wv_ptr + (base + t[:, None]) * BDV + cv[None, :], mask=cm[None, :], other=0.0)
                U = wv - tl.dot(wk, S, input_precision=PREC)
            else:
                U = tl.load(v_ptr + b * svb + h * svh + t[:, None] * svt + cv[None, :],
                            mask=tm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            if CHANNEL:
                qS = tl.dot(q * tl.exp(cum), S, input_precision=PREC)
            else:
                qS = tl.dot(q, S, input_precision=PREC)
                if HAS_G:
                    qS = qS * rs_q[:, None]
            o = (qS + tl.dot(A, U, input_precision=PREC)) * scale
            tl.store(o_ptr + b * sob + h * soh + t[:, None] * sot + cv[None, :],
                     o.to(o_ptr.dtype.element_ty), mask=tm[:, None] & cm[None, :])
            if CHANNEL:
                S = S * tl.exp(last)[:, None] + tl.dot(tl.trans(k * tl.exp(last[None, :] - cum)), U,
                                                       input_precision=PREC)
            elif HAS_G:
                S = S * tl.exp(last) + tl.dot(tl.trans(k), U * rs_u[:, None], input_precision=PREC)
            else:
                S = S + tl.dot(tl.trans(k), U, input_precision=PREC)
        if STORE_S:
            tl.store(sf_ptr + bh * DK * DV + dk[:, None] * DV + cv[None, :], S,
                     mask=km[:, None] & cm[None, :])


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
                cum = tl.cumsum(g, 0)                                  # [C, BK]
                last = tl.sum(tl.where(r[:, None] == C - 1, cum, 0.0), axis=0)   # [BK]
            elif HAS_G:
                g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt, mask=tm, other=0.0).to(tl.float32)
                cum = tl.cumsum(g, 0)
                last = tl.sum(tl.where(r == C - 1, cum, 0.0), axis=0)
                rs_q = tl.exp(cum)
                rs_u = tl.exp(last - cum)
            if QS1:
                q = tl.load(q_ptr + b * sqb + h * sqh + t[:, None] * sqt + dk[None, :],
                            mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
                if CHANNEL:
                    qS = tl.dot(q * tl.exp(cum), S, input_precision=PREC)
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
                S = S * tl.exp(last)[:, None] + tl.dot(tl.trans(k * tl.exp(last[None, :] - cum)), U,
                                                       input_precision=PREC)
            elif HAS_G:
                S = S * tl.exp(last) + tl.dot(tl.trans(k), U * rs_u[:, None], input_precision=PREC)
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
            cum = tl.cumsum(g, 0)                                      # [C, BK]
            A = _channel_scores(q, k, cum, r, C, False)
        elif HAS_G:
            g = tl.load(g_ptr + b * sgb + h * sgh + t * sgt, mask=tm, other=0.0).to(tl.float32)
            cum = tl.cumsum(g, 0)
            rs_q = tl.exp(cum)
            A = tl.dot(q, tl.trans(k), input_precision=PREC) * \
                tl.exp(tl.where(lower, cum[:, None] - cum[None, :], float("-inf")))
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
                qS = tl.dot(q * tl.exp(cum), S, input_precision=PREC)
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


# Calls of at most this many steps run _la_step (decode); a dims only rule. 0 = off: the step
# kernel is checked against float64 and bitwise stable (tests/test_linattn.py) but its speed against
# the chunk kernels was not measured on an idle GPU (2026-11-27, docs/LINEAR_ATTENTION.md section 11),
# so the default stays the chunk kernels until it is.
STEP_MAX_T = 0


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


def forward(q, k, v, g, beta, *, rule: str, scale: float, initial_state, cfg: Dict[str, int],
            allow_tf32: bool = False, store_state: bool = True):
    """Run the kernels. q, k, v: [B, T, H, d] (any strides with a unit last stride), g: [B, T, H]
    or None, beta: [B, T, H] for the delta rule. Returns (o [B, T, H, dv] in v's dtype, final state
    [B, H, dk, dv] float32 or None)."""
    if not available():
        raise LinAttnError("[TS1061] the linear attention kernels need Triton and a CUDA GPU")
    B, T, H, DK = q.shape
    DV = v.shape[-1]
    C, BK, BV = cfg["CHUNK"], cfg["BK"], cfg["BV"]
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
    if delta:
        _check_offsets(B * H * NCH * C * max(BK, BDV), "the delta rule", (B, T, H, DK, DV))
        wk = torch.empty(B * H * NCH * C * BK, dtype=torch.float32, device=dev)
        wv = torch.empty(B * H * NCH * C * BDV, dtype=torch.float32, device=dev)
        if NCH:
            _la_prep[(NCH, B * H)](
                k, v, gg, beta, wk, wv, T, H, DK, DV,
                k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
                *gs, beta.stride(0), beta.stride(1), beta.stride(2),
                HAS_G=has_g, CHANNEL=channel, C=C, BK=BK, BDV=BDV, num_warps=PREP_WARPS, num_stages=1,
                enable_fp_fusion=False)
    else:
        wk = wv = o
    prec = "tf32" if allow_tf32 else "ieee"
    _la_fwd[(-(-DV // BV), B * H)](
        q, k, v, gg, wk, wv, s0, o, sf, T, H, DK, DV, NCH, float(scale),
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), *gs, o.stride(0), o.stride(1), o.stride(2),
        HAS_G=has_g, CHANNEL=channel, DELTA=delta, HAS_S0=initial_state is not None, STORE_S=store_state,
        C=C, BK=BK, BV=BV, BDV=BDV, PREC=prec, num_warps=cfg["num_warps"], num_stages=1,
        enable_fp_fusion=False)
    return o, (sf if store_state else None)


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
                k, v, gg, beta, wk, u, T, H, DK, DV,
                k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
                *gs, beta.stride(0), beta.stride(1), beta.stride(2),
                HAS_G=has_g, CHANNEL=channel, C=C, BK=BK, BDV=BDV, num_warps=PREP_WARPS, num_stages=1,
                enable_fp_fusion=False)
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
