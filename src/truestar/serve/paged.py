"""Fused paged attention for `truestar serve`: each row reads its own sequence's K and V through its
block table row, only the blocks up to its position, in a fixed order (docs/history/SERVE_LOG.md, Speed).

    paged_attention(q [N, H, D], k_pool [P, L, HKV, D], v_pool [P, L, HKV, D], table [N, M] int64,
                    pos [N, 1] int64, layer, block, scale) -> [N, H, D]

Row ``n`` attends over the slots ``0 .. pos[n]`` of its sequence; slot ``s`` lives at pool row
``table[n, s // block] * block + s % block``, layer ``layer`` (pools are slot major). Query head ``h`` reads KV head
``h // (H / HKV)`` (grouped query attention).

Why a row's bits do not depend on the batch, the table width or the pool. One program instance
computes one (row, KV head) pair: the query heads of the group against the row's slots, block by
block in increasing order, with an online softmax (running max, running sum, running weighted
sum). Its loop count is ``pos // block + 1``, a function of the row alone, and every block is reduced
by the same constexpr shaped sums. Blocks past the position are not read at all; reading them would
not change a bit either, since a block whose scores are all masked to minus infinity leaves the running
max unchanged, scales the running sums by exp(0) = 1 and adds exact zeros. So the fused kernel gives
every row the same bits alone, batched, from the prefix cache or in a prefill chunk, as the
gather and full width attention it replaces did, at a cost that grows with the row's own length
instead of ``max_len``. float16 and bfloat16 pools cut the row's blocks into chunks of
``PAGED_CHUNK_KEYS`` slots, one program per (row, KV head, chunk), and merge the chunks in order in a
second kernel: the chunks too follow the row's position alone, so the same holds.

The float64 reference (ir/reference.py) gathers the row's slots and runs a plain masked softmax in
float64; the compiled program region checks the kernel against it on its first call, like every
library step. On the CPU the same algorithm runs as a numba kernel (sequential float32 sums).

Bounds. A position must address a slot of the row's table (0 <= pos < M * block) and every table
entry the row reads (blocks 0 .. pos // block) must name a block of the pool (0 <= entry < P / block);
the layer must be one of the pool's. On the CPU, and for the float64 reference outside a CUDA graph
capture, these are checked on the host and refused with TS1510. On CUDA the fused kernel checks them
itself, with no host read (so a CUDA graph can hold the call): a row out of range reads nothing and
its output is NaN, which the first call check and any later NaN check report.

Codes: TS1510 (bad operand shapes, dtypes or out of range positions and table entries).
"""

from __future__ import annotations

import functools
import math

import torch


class PagedAttentionError(ValueError):
    """Paged attention refused its arguments: a shape, block table or position that does not fit."""
    pass


def _check(q, kp, vp, table, pos, block):
    if q.dim() != 3 or kp.dim() != 4 or vp.shape != kp.shape or table.dim() != 2 or pos.numel() != q.shape[0]:
        raise PagedAttentionError(
            f"[TS1510] paged_attention: need q [N, H, D], pools [P, L, HKV, D], table [N, M], pos [N, 1]; got "
            f"q {list(q.shape)}, pools {list(kp.shape)} and {list(vp.shape)}, table {list(table.shape)}, "
            f"pos {list(pos.shape)}")
    n, h, d = q.shape
    hkv = kp.shape[2]
    if kp.shape[3] != d or h % hkv or table.shape[0] != n or kp.shape[0] % block:
        raise PagedAttentionError(
            f"[TS1510] paged_attention: head dims {d} and {kp.shape[3]}, {h} query heads over {hkv} KV heads, "
            f"{table.shape[0]} table rows for {n} rows, pool of {kp.shape[0]} slots in blocks of {block}")


def _check_layer(kp, layer):
    if not 0 <= int(layer) < kp.shape[1]:
        raise PagedAttentionError(f"[TS1510] paged_attention: layer {layer} of a pool with {kp.shape[1]} layers")


def _check_values(kp, table, pos, layer, block):
    """Host check of the positions and of the table entries each row reads (see Bounds)."""
    _check_layer(kp, layer)
    n, m = table.shape
    if n == 0:
        return
    if table.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return                                   # no host read inside a capture
    p = pos.reshape(-1).long().cpu()
    t = table.long().cpu()
    bad = ((p < 0) | (p >= m * block)).nonzero()
    if bad.numel():
        r = int(bad[0, 0])
        raise PagedAttentionError(f"[TS1510] paged_attention: row {r} has position {int(p[r])}, outside "
                                  f"0 .. {m * block - 1} (a table of {m} blocks of {block})")
    used = torch.arange(m, device="cpu")[None, :] <= (p // block)[:, None]
    nb = kp.shape[0] // block
    bad = (used & ((t < 0) | (t >= nb))).nonzero()
    if bad.numel():
        r, j = int(bad[0, 0]), int(bad[0, 1])
        raise PagedAttentionError(f"[TS1510] paged_attention: row {r} reads table entry {j} = {int(t[r, j])}, "
                                  f"outside the pool's blocks 0 .. {nb - 1}")


# ----------------------------------------------------------------------------- float64 reference


def _read(pool, read, layer):
    """pool[:, layer][read] in float64; a reference RowPatch (ir/rowpatch.py) widens only these rows."""
    from ..ir.rowpatch import RowPatch
    if not isinstance(pool, RowPatch):
        return pool[:, layer].to(torch.float64)[read]
    lyr, hkv = pool.shape[1], pool.shape[2]
    rows = ((read.to(pool.vals.device).long() * lyr + int(layer)) * hkv)[..., None] + torch.arange(
        hkv, device=pool.vals.device)
    return pool.gather(rows)                                          # [N, S, HKV, D]


def reference(q, kp, vp, table, pos, layer: int, block: int, scale: float) -> torch.Tensor:
    """softmax(q k^T * scale over the slots 0 .. pos) v in float64, every row over its own slots."""
    _check(q, kp, vp, table, pos, block)
    _check_values(kp, table, pos, layer, block)
    n, h, d = q.shape
    hkv = kp.shape[2]
    m = table.shape[1]
    s = m * block
    q64 = q.to(torch.float64)
    used = torch.arange(m, device=table.device)[None, :] <= (pos.reshape(n, 1).long() // block)
    tl_ = torch.where(used, table.long(), 0)    # entries past a row's position are never read
    read = (tl_[:, :, None] * block + torch.arange(block, device=table.device)).reshape(n, s)
    k, v = _read(kp, read, layer), _read(vp, read, layer)            # [N, S, HKV, D]
    k = k.repeat_interleave(h // hkv, dim=2)                   # [N, S, H, D]
    v = v.repeat_interleave(h // hkv, dim=2)
    sc = torch.einsum("nhd,nshd->nhs", q64, k) * float(scale)
    keep = torch.arange(s, device=q.device)[None, None, :] <= pos.reshape(n, 1, 1).long()
    sc = torch.where(keep, sc, torch.tensor(-math.inf, dtype=torch.float64, device=q.device))
    w = torch.softmax(sc, dim=-1)
    return torch.einsum("nhs,nshd->nhd", w, v)


# ----------------------------------------------------------------------------- CUDA: Triton


def _pow2(x: int) -> int:
    return 1 << max(0, (int(x) - 1).bit_length())


@functools.lru_cache(maxsize=None)
def _triton_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def paged_attn(q, kp, vp, table, pos, out, layer, M, NB, scale,
                   H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr,
                   NL: tl.constexpr,
                   GP: tl.constexpr, DP: tl.constexpr, BP: tl.constexpr):
        n = tl.program_id(0)
        g = tl.program_id(1)
        p = tl.load(pos + n)
        ok = (p >= 0) & (p < M * BLK)       # out of range: read nothing, write NaN
        nblk = tl.where(ok, p // BLK + 1, 0)
        gi = tl.arange(0, GP)
        di = tl.arange(0, DP)
        ti = tl.arange(0, BP)
        gm = gi < G
        dm = di < D
        tm = ti < BLK
        qrow = (n * H + g * G + gi).to(tl.int64)
        qv = tl.load(q + qrow[:, None] * D + di[None, :], mask=gm[:, None] & dm[None, :], other=0.0)
        m = tl.full([GP], float("-inf"), tl.float32)
        l = tl.zeros([GP], tl.float32)
        acc = tl.zeros([GP, DP], tl.float32)
        for j in range(0, nblk):
            b = tl.load(table + n.to(tl.int64) * M + j)
            bok = (b >= 0) & (b < NB)
            ok = ok & bok
            slot = tl.where(bok, b, 0) * BLK + ti
            base = ((slot * NL + layer) * HKV + g) * D
            kv = tl.load(kp + base[:, None] + di[None, :], mask=tm[:, None] & dm[None, :], other=0.0)
            s = tl.sum(qv[:, None, :] * kv[None, :, :], axis=2) * scale
            s = tl.where(((j * BLK + ti) <= p) & tm, s, float("-inf"))
            mn = tl.maximum(m, tl.max(s, axis=1))
            a = tl.exp(m - mn)
            e = tl.exp(s - mn[:, None])
            l = l * a + tl.sum(e, axis=1)
            vv = tl.load(vp + base[:, None] + di[None, :], mask=tm[:, None] & dm[None, :], other=0.0)
            acc = acc * a[:, None] + tl.sum(e[:, :, None] * vv[None, :, :], axis=1)
            m = mn
        o = acc / l[:, None]
        o = tl.where(ok, o, float("nan"))
        tl.store(out + qrow[:, None] * D + di[None, :], o, mask=gm[:, None] & dm[None, :])

    return paged_attn


def _cuda(q, kp, vp, table, pos, layer, block, scale):
    n, h, d = q.shape
    hkv = kp.shape[2]
    g = h // hkv
    q = q.contiguous()
    kp, vp = kp.contiguous(), vp.contiguous()
    table = table.long().contiguous()
    pos = pos.long().reshape(n).contiguous()
    out = torch.empty_like(q)
    if n == 0:
        return out
    _triton_kernel()[(n, hkv)](q, kp, vp, table, pos, out, int(layer), table.shape[1], kp.shape[0] // int(block),
                               float(scale),
                               H=h, HKV=hkv, G=g, D=d, BLK=int(block), NL=kp.shape[1], GP=_pow2(g), DP=_pow2(d), BP=_pow2(block),
                               num_warps=4 if d * _pow2(block) * _pow2(g) <= 4096 else 8, enable_fp_fusion=False)
    return out


# 16 bit pools (float16, bfloat16): the row's blocks are cut into chunks of PAGED_CHUNK_KEYS slots (a
# count of whole blocks, set by the block size alone), one program per (row, KV head, chunk) with the
# query heads of the group on tensor core products, each chunk's running max, sum and weighted sum
# stored, then merged in chunk order by one program per (row, KV head). The chunks and their order follow
# the row's own position, so a row's bits stay the same alone, batched, under any table width or pool,
# as the one program walk's do. One program per (row, KV head) left 32 programs on 142 SMs for 8 rows of
# 4 KV heads; float32 keeps that walk (its bits unchanged). Measured 2026-12-10 on an L40S (1500 MHz,
# graphed, 8 ragged rows of 640 to 4096 slots, 16 query heads over 4, D 128): see
# local_agents/DONE_06_L4_S4.md.
PAGED_CHUNK_KEYS = 256


@functools.lru_cache(maxsize=None)
def _triton_split_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def paged_part(q, kp, vp, table, pos, ws, layer, M, NB, NS, scale,
                   H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr,
                   NL: tl.constexpr, GP: tl.constexpr, DP: tl.constexpr, BP: tl.constexpr, CB: tl.constexpr):
        n = tl.program_id(0)
        g = tl.program_id(1)
        c = tl.program_id(2)
        p = tl.load(pos + n)
        ok = (p >= 0) & (p < M * BLK)
        nblk = tl.where(ok, p // BLK + 1, 0)
        j0 = c * CB
        if j0 < nblk:
            gi = tl.arange(0, GP)
            di = tl.arange(0, DP)
            ti = tl.arange(0, BP)
            gm = gi < G
            dm = di < D
            qrow = (n * H + g * G + gi).to(tl.int64)
            qv = tl.load(q + qrow[:, None] * D + di[None, :], mask=gm[:, None] & dm[None, :], other=0.0)
            m = tl.full([GP], float("-inf"), tl.float32)
            l = tl.zeros([GP], tl.float32)
            acc = tl.zeros([GP, DP], tl.float32)
            bad = tl.zeros([GP], tl.int32)
            for j in range(j0, tl.minimum(nblk, j0 + CB)):
                b = tl.load(table + n.to(tl.int64) * M + j)
                bok = (b >= 0) & (b < NB)
                bad = tl.maximum(bad, tl.where(bok, 0, 1))
                for t0 in range(0, BLK, BP):           # the block in tiles of BP slots, in order
                    tt = t0 + ti
                    tm = tt < BLK
                    slot = tl.where(bok, b, 0).to(tl.int64) * BLK + tt
                    base = ((slot * NL + layer) * HKV + g) * D
                    kv = tl.load(kp + base[:, None] + di[None, :], mask=tm[:, None] & dm[None, :], other=0.0)
                    s = tl.dot(qv, tl.trans(kv), input_precision="ieee") * scale
                    s = tl.where((((j * BLK + tt) <= p) & tm)[None, :], s, float("-inf"))
                    mn = tl.maximum(m, tl.max(s, axis=1))
                    a = tl.exp(m - mn)
                    e = tl.exp(s - mn[:, None])
                    l = l * a + tl.sum(e, axis=1)
                    vv = tl.load(vp + base[:, None] + di[None, :], mask=tm[:, None] & dm[None, :], other=0.0)
                    acc = acc * a[:, None] + tl.dot(e.to(vv.dtype), vv, input_precision="ieee")
                    m = mn
            w = (((n.to(tl.int64) * HKV + g) * NS + c) * GP + gi) * (DP + 3)
            tl.store(ws + w, m)
            tl.store(ws + w + 1, l)
            tl.store(ws + w + 2, bad.to(tl.float32))
            tl.store(ws + w[:, None] + 3 + di[None, :], acc)

    @triton.jit
    def paged_merge(ws, pos, out, M, NS,
                    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr,
                    GP: tl.constexpr, DP: tl.constexpr, CB: tl.constexpr):
        n = tl.program_id(0)
        g = tl.program_id(1)
        p = tl.load(pos + n)
        ok = (p >= 0) & (p < M * BLK)
        nblk = tl.where(ok, p // BLK + 1, 0)
        gi = tl.arange(0, GP)
        di = tl.arange(0, DP)
        gm = gi < G
        dm = di < D
        m = tl.full([GP], float("-inf"), tl.float32)
        l = tl.zeros([GP], tl.float32)
        acc = tl.zeros([GP, DP], tl.float32)
        bad = tl.zeros([GP], tl.float32)
        for c in range(0, (nblk + CB - 1) // CB):
            w = (((n.to(tl.int64) * HKV + g) * NS + c) * GP + gi) * (DP + 3)
            mc = tl.load(ws + w)
            lc = tl.load(ws + w + 1)
            bad = tl.maximum(bad, tl.load(ws + w + 2))
            ac = tl.load(ws + w[:, None] + 3 + di[None, :])
            mn = tl.maximum(m, mc)
            a = tl.exp(m - mn)
            b = tl.exp(mc - mn)
            l = l * a + lc * b
            acc = acc * a[:, None] + ac * b[:, None]
            m = mn
        o = acc / l[:, None]
        o = tl.where((ok & (bad == 0))[:, None], o, float("nan"))
        qrow = (n * H + g * G + gi).to(tl.int64)
        tl.store(out + qrow[:, None] * D + di[None, :], o.to(out.dtype.element_ty), mask=gm[:, None] & dm[None, :])

    return paged_part, paged_merge


def _cuda16(q, kp, vp, table, pos, layer, block, scale):
    """16 bit pools: the chunked walk (PAGED_CHUNK_KEYS) and its ordered merge."""
    n, h, d = q.shape
    hkv = kp.shape[2]
    g = h // hkv
    q = q.contiguous()
    kp, vp = kp.contiguous(), vp.contiguous()
    table = table.long().contiguous()
    pos = pos.long().reshape(n).contiguous()
    out = torch.empty_like(q)
    if n == 0:
        return out
    blk = int(block)
    cb = max(1, PAGED_CHUNK_KEYS // blk)
    ns = -(-table.shape[1] // cb)
    gp, dp = max(16, _pow2(g)), max(16, _pow2(d))
    bp = min(64 if dp >= 128 else 128, max(16, _pow2(blk)))     # k and v tiles of at most 16 KB (bf16 D 128)
    ws = torch.empty(n * hkv * ns * gp * (dp + 3), dtype=torch.float32, device=q.device)
    part, merge = _triton_split_kernels()
    part[(n, hkv, ns)](q, kp, vp, table, pos, ws, int(layer), table.shape[1], kp.shape[0] // blk, ns, float(scale),
                       H=h, HKV=hkv, G=g, D=d, BLK=blk, NL=kp.shape[1], GP=gp, DP=dp, BP=bp, CB=cb,
                       num_warps=4, num_stages=2, enable_fp_fusion=False)
    merge[(n, hkv)](ws, pos, out, table.shape[1], ns, H=h, HKV=hkv, G=g, D=d, BLK=blk, GP=gp, DP=dp, CB=cb,
                    num_warps=4, enable_fp_fusion=False)
    return out


# ----------------------------------------------------------------------------- CPU: numba


@functools.lru_cache(maxsize=None)
def _numba_kernel():
    import numba
    import numpy as np

    from truestar.kernel import cpu_math as _cm

    @numba.njit(cache=False)
    def paged_attn(q, kp, vp, table, pos, layer, blk, scale, out):
        n, h, d = q.shape
        hkv = kp.shape[2]
        g = h // hkv
        sc = np.float32(scale)
        for r in range(n):
            p = pos[r]
            for hh in range(h):
                kh = hh // g
                m = np.float32(-np.inf)
                l = np.float32(0.0)
                acc = np.zeros(d, dtype=np.float32)
                for s in range(p + 1):
                    row = table[r, s // blk] * blk + s % blk
                    t = np.float32(0.0)
                    for c in range(d):
                        t += q[r, hh, c] * kp[row, layer, kh, c]
                    t = t * sc
                    mn = max(m, t)
                    a = _cm.exp(m - mn)        # float32 in, float32 out (kernel/cpu_math.py)
                    e = _cm.exp(t - mn)
                    l = l * a + e
                    for c in range(d):
                        acc[c] = acc[c] * a + e * vp[row, layer, kh, c]
                    m = mn
                for c in range(d):
                    out[r, hh, c] = acc[c] / l
    return paged_attn


def _cpu(q, kp, vp, table, pos, layer, block, scale):
    _check_values(kp, table, pos, layer, block)
    try:
        k = _numba_kernel()
    except Exception:      # noqa: BLE001  (no numba: the float64 reference, rounded)
        return reference(q, kp, vp, table, pos, layer, block, scale).to(q.dtype)
    if q.dtype != torch.float32:
        return reference(q, kp, vp, table, pos, layer, block, scale).to(q.dtype)
    out = torch.empty_like(q)
    k(q.contiguous().numpy(), kp.contiguous().numpy(), vp.contiguous().numpy(), table.long().contiguous().numpy(),
      pos.long().reshape(-1).contiguous().numpy(), int(layer), int(block), float(scale), out.numpy())
    return out


def paged_attention_kernel(q, kp, vp, table, pos, layer: int, block: int, scale: float) -> torch.Tensor:
    """The compiled program's kernel: Triton on CUDA (float32), numba on the CPU (float32); any other
    dtype runs the float64 reference rounded to it."""
    _check(q, kp, vp, table, pos, block)
    _check_layer(kp, layer)
    if q.device.type == "cuda" and q.dtype == torch.float32 and kp.dtype == torch.float32:
        return _cuda(q, kp, vp, table, pos, layer, block, scale)
    if q.device.type == "cuda" and q.dtype in (torch.float16, torch.bfloat16) and kp.dtype == vp.dtype == q.dtype:
        return _cuda16(q, kp, vp, table, pos, layer, block, scale)
    if q.device.type == "cpu":
        return _cpu(q, kp, vp, table, pos, layer, block, scale)
    return reference(q, kp, vp, table, pos, layer, block, scale).to(q.dtype)


# ----------------------------------------------------------------------------- torch op


@torch.library.custom_op("truestar::paged_attention", mutates_args=())
def paged_attention(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, table: torch.Tensor,
                    pos: torch.Tensor, layer: int, block: int, scale: float) -> torch.Tensor:
    """Eager calls compute the float64 reference and return it in q's dtype; the importer turns the
    op into the IR op ``paged_attention``."""
    return reference(q, k_pool, v_pool, table, pos, layer, block, scale).to(q.dtype)


@paged_attention.register_fake
def _(q, k_pool, v_pool, table, pos, layer, block, scale):
    return q.new_empty(q.shape)


__all__ = ["paged_attention", "paged_attention_kernel", "reference", "PagedAttentionError"]
