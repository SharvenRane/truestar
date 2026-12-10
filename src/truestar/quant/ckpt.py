"""Import quantized checkpoints without requantizing: GPTQ, AWQ and FP8 (per tensor, per channel
and 128 x 128 block scaled).

Each importer reads the checkpoint's own tensors and returns a `formats.QuantWeight` whose
`dequantize()` is exactly the weight the checkpoint stands for, in float64, so the kernels are
checked against the checkpoint's numbers and nothing is rounded twice:

| checkpoint | tensors per linear | Truestar format |
|---|---|---|
| GPTQ 4 bit (`quant_method: gptq`, `checkpoint_format` gptq or gptq_v2) | `qweight` int32 [K/8, N], `qzeros` int32 [K/G, N/8], `scales` float16 [K/G, N], `g_idx` [K] | `int4:gG:zp`, with an input permutation for act order |
| AWQ 4 bit GEMM (`quant_method: awq`, `version: gemm`) | `qweight` int32 [K, N/8], `qzeros` int32 [K/G, N/8], `scales` float16 [K/G, N] | `int4:gG:zp` |
| FP8 block (`weight_scale_inv` [ceil(N/128), K/128], the 128 x 128 recipe) | `weight` float8_e4m3fn [N, K] | `fp8_e4m3:b128` |
| FP8 per channel or per tensor (`weight_scale` [N], [N, 1] or [1]) | `weight` float8 [N, K] | `fp8_e4m3:channel` or `:tensor` |
| compressed tensors `pack-quantized` int4 (group) | `weight_packed` int32 [N, K/8], `weight_scale` [N, K/G], `weight_zero_point` int32 [N/8, K/G] (asymmetric), `weight_shape`, `weight_g_idx` | `int4:gG` or `int4:gG:zp`, act order as a permutation |
| bitsandbytes NF4 (`bnb_4bit_quant_type: nf4`) | `weight` uint8 [N K / 2, 1], `weight.absmax` (or its nested form), `weight.quant_map`, `weight.quant_state.bitsandbytes__nf4` | `nf4` |

Layouts (checked against the projects' own code and docs, 2026-11-29): GPTQ packs eight 4 bit
codes per int32 along the input dim, code j of a word at bits 4j; zero points pack along the
output dim the same way. GPTQ format v1 (`checkpoint_format: gptq`, the default) stores each zero
point minus 1; v2 stores it as is. AWQ packs along the output dim in the order 0, 2, 4, 6, 1, 3,
5, 7 (field i of a word holds output column 8c + order[i]). Both dequantize as
(code - zero) * scale. Block FP8 multiplies each weight by the `weight_scale_inv` of its block.

compressed tensors packs eight codes per int32 along the input dim, code i at bits 4i, each code
stored plus 8 (unsigned); asymmetric zero points pack the same way along the output dim; the
weight is (q - zero) * scale. bitsandbytes NF4 packs the row major [N, K] codes two per byte, the
first in the high nibble; each block of 64 holds NF4[c] times its float32 absmax, which nested
checkpoints store as uint8 codes over the 256 entry nested_quant_map times a float32 nested
absmax per 256 blocks plus the nested offset, all in float32 (the producer's own arithmetic,
reproduced here in float32 so the absmax is bit for bit the one it computes).

Codes: TS464 for a checkpoint this importer cannot represent exactly (bits other than 4, a group
size the kernels do not run, an unknown layout), raised, never approximated; TS465 when a GPTQ v1
checkpoint stores the field 15 for a zero point (a logical zero of 0 minus 1, wrapped): runtimes
disagree there, Truestar reads 0; TS466 when an FP8 checkpoint carries a static `input_scale`,
which Truestar replaces by dynamic per token scaling.

    from truestar.quant import ckpt
    weights, issues = ckpt.import_linears(state_dict, config["quantization_config"])
    issues += ckpt.load_into(model, state_dict, config["quantization_config"])
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import torch
from torch import nn

from ..codes import CodedError, Issue
from . import formats as F

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
CODE_UNSUPPORTED, CODE_ZERO_WRAP, CODE_STATIC_INPUT = "TS464", "TS465", "TS466"
CODE_DEQUANTIZED = "TS467"
CODE_LAYOUT_COST = "TS1895"
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


class QuantImportError(CodedError, ValueError):
    """A quantized checkpoint Truestar cannot represent exactly (TS464). Never approximated."""

    code = CODE_UNSUPPORTED


def _refuse(msg: str):
    raise QuantImportError(f"{CODE_UNSUPPORTED}: {msg}")


def _u32(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.int32:
        _refuse(f"packed 4 bit tensors must be int32, got {t.dtype}")
    return t.to(torch.int64) & 0xFFFFFFFF


def _unpack_rows(packed: torch.Tensor) -> torch.Tensor:
    """[R, C] int32 holding 8 codes per word along R: [8R, C] int64, code j at bits 4j."""
    w = _u32(packed)
    sh = torch.arange(0, 32, 4, device=w.device)
    q = (w[:, None, :] >> sh[None, :, None]) & 15          # [R, 8, C]
    return q.reshape(-1, w.shape[1])


def _unpack_cols(packed: torch.Tensor, order=None) -> torch.Tensor:
    """[R, C] int32 holding 8 codes per word along C: [R, 8C] int64. Field i of word c is
    column 8c + order[i] (order = identity for GPTQ, AWQ_ORDER for AWQ)."""
    w = _u32(packed)
    sh = torch.arange(0, 32, 4, device=w.device)
    q = (w[:, :, None] >> sh[None, None, :]) & 15          # [R, C, 8], field i
    if order is not None:
        out = torch.empty_like(q)
        out[:, :, list(order)] = q
        q = out
    return q.reshape(w.shape[0], -1)


def _scales16(scales: torch.Tensor) -> torch.Tensor:
    s = scales.detach()
    if s.dtype == torch.float16:
        return s
    s16 = s.to(torch.float16)
    if not torch.equal(s16.to(s.dtype), s):
        _refuse(f"group scales in {s.dtype} are not all exact in float16, which the int4 kernels read")
    return s16


def _exact16(scales: torch.Tensor) -> Optional[torch.Tensor]:
    """The scales as float16 when every value is exact there (a float16 checkpoint, or a bfloat16 one
    whose values happen to fit), else None."""
    s = scales.detach()
    if s.dtype == torch.float16:
        return s
    s16 = s.to(torch.float16)
    return s16 if torch.equal(s16.to(s.dtype), s) else None


def _exact32(scales: torch.Tensor) -> torch.Tensor:
    """The scales as float32, exact (float16 and bfloat16 always are); TS464 for values float32 cannot
    hold."""
    s = scales.detach()
    s32 = s.to(torch.float32)
    if s.dtype not in (torch.float16, torch.bfloat16, torch.float32) and not torch.equal(s32.to(s.dtype), s):
        _refuse(f"group scales in {s.dtype} are not all exact in float32")
    return s32


def _group(group_size: int, K: int) -> int:
    G = K if group_size in (-1, 0, None) else int(group_size)
    if G not in (32, 64, 128) or K % G:
        _refuse(f"int4 group size {group_size} (K = {K}) is not one the kernels run (32, 64, 128)")
    return G


def _int4_weight(q_kn: torch.Tensor, z_gn: torch.Tensor, s_gn: torch.Tensor, G: int,
                 perm: Optional[torch.Tensor], meta: Dict) -> F.QuantWeight:
    K, N = q_kn.shape
    u = q_kn.T
    if perm is not None:
        u = u[:, perm]
    fmt = F.parse(f"int4:g{G}:zp")
    return F.QuantWeight(fmt, (N, K), F.pack_int4(u.contiguous(), G),
                         _scales16(s_gn).T.contiguous(), meta=meta,
                         zero=z_gn.T.to(torch.uint8).contiguous(), perm=perm)


def _stream_codes(packed: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Codes of `bits` bits read from int32 words along `dim` as one little endian bit stream: code
    j sits at stream bit j * bits, the stream bit b at bit b % 32 of word b // 32, so 32 codes fill
    `bits` words and a 3 bit code may straddle two words. The result has 32 / bits times more
    entries along `dim` (int64)."""
    w = _u32(packed)
    if dim == 1:
        return _stream_codes(packed.T, bits, 0).T.contiguous()
    R, C = w.shape
    mask = (1 << bits) - 1
    if 32 % bits == 0:                                       # no code straddles a word
        sh = torch.arange(0, 32, bits, device=w.device)
        return ((w[:, None, :] >> sh[None, :, None]) & mask).reshape(-1, C)
    if R % bits:
        _refuse(f"{bits} bit codes: {R} packed words along the packed dim is not a multiple of {bits}")
    w = w.view(R // bits, bits, C)
    out = torch.empty((R // bits, 32, C), dtype=torch.int64, device=w.device)
    for j in range(32):
        off = j * bits
        word, sh = divmod(off, 32)
        v = w[:, word] >> sh
        if sh + bits > 32:
            v = v | (w[:, word + 1] << (32 - sh))
        out[:, j] = v & mask
    return out.reshape(-1, C)


def _gptq_target(q_kn: torch.Tensor, z_gn: torch.Tensor, s_gn: torch.Tensor, bits: int, G: int,
                 perm: Optional[torch.Tensor], meta: Dict) -> F.QuantWeight:
    """Logical GPTQ codes [K, N], zeros [K/G, N] and scales as the fastest Truestar format that holds
    them exactly: `int4:gG:zp` for 2 to 4 bits with a kernel group (a per channel weight repeats its
    scale over groups of 128) when every scale is exact in float16, which the int4 kernels read; else
    `affineB:gG` (G = 0 for per channel), whose float32 scales hold float16, bfloat16 and float32
    scales exactly (bfloat16 scales: gptqmodel and TheBloke 8 bit exports)."""
    K, N = q_kn.shape
    s16 = _exact16(s_gn)
    if bits <= 4 and s16 is not None:
        if G in (32, 64, 128):
            return _int4_weight(q_kn, z_gn, s16, G, perm, meta)
        if G == K and K % 128 == 0:
            r = K // 128
            return _int4_weight(q_kn, z_gn.repeat_interleave(r, dim=0), s16.repeat_interleave(r, dim=0),
                                128, perm, meta)
    u = q_kn.T
    if perm is not None:
        u = u[:, perm]
    g = 0 if G == K else G
    if s16 is None:
        meta = dict(meta, scale_dtype=str(s_gn.dtype).replace("torch.", ""))
    return F.affine_weight(bits, g, u, (s16 if s16 is not None else _exact32(s_gn)).T, z_gn.T,
                           meta=meta, perm=perm)


GPTQ_BITS = (2, 3, 4, 8)


def from_gptq(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor,
              g_idx: Optional[torch.Tensor] = None, *, bits: int = 4, group_size: int = 128,
              checkpoint_format: str = "gptq") -> Tuple[F.QuantWeight, List[Issue]]:
    """One GPTQ linear of 2, 3, 4 or 8 bits. Codes pack along the input dim as a little endian bit
    stream (32 codes per `bits` int32 words; 2, 4 and 8 bits never straddle a word, 3 bits do), zero
    points the same way along the output dim; the weight is (q - zero) * scale. 2 to 4 bit weights
    with group 32, 64 or 128 (or per channel, K a multiple of 128) become `int4:gG:zp`; 8 bit and
    every other group size become `affineB:gG`. Act order (`g_idx` not k // G) becomes an input
    permutation that makes every group contiguous; each group must hold exactly G inputs."""
    if bits not in GPTQ_BITS:
        _refuse(f"GPTQ {bits} bit: imported are {', '.join(map(str, GPTQ_BITS))} bit checkpoints")
    fmtname = (checkpoint_format or "gptq").lower()
    if fmtname not in ("gptq", "gptq_v2"):
        _refuse(f"GPTQ checkpoint_format {checkpoint_format!r}: known are gptq (v1) and gptq_v2 "
                "(a Marlin repacked checkpoint goes through from_marlin)")
    q = _stream_codes(qweight, bits, 0)                      # [K, N]
    K, N = q.shape
    if group_size in (-1, 0, None):
        G = K
    else:
        G = int(group_size)
        if G <= 0 or K % G:
            _refuse(f"GPTQ group size {group_size} does not divide K = {K}")
    z = _stream_codes(qzeros, bits, 1)[:, :N]                # [K/G, N] stored fields
    if z.shape[0] != K // G or tuple(scales.shape) != (K // G, N):
        _refuse(f"GPTQ shapes do not agree: qweight gives K={K}, N={N}, group {G}; qzeros "
                f"{tuple(qzeros.shape)}, scales {tuple(scales.shape)}")
    mask = (1 << bits) - 1
    issues: List[Issue] = []
    if fmtname == "gptq":
        wrapped = int((z == mask).sum())
        if wrapped:
            issues.append(Issue(CODE_ZERO_WRAP,
                                f"{wrapped} GPTQ v1 zero points are stored as {mask}, the {bits} bit "
                                "wrap of 0 - 1: Truestar reads them as 0 (the quantizer's zero); a "
                                f"runtime that adds 1 without the wrap reads {mask + 1}"))
        z = (z + 1) & mask
    perm = None
    if g_idx is not None:
        gi = g_idx.to(torch.int64).flatten()
        if gi.numel() != K:
            _refuse(f"g_idx has {gi.numel()} entries for K = {K}")
        if not torch.equal(gi, torch.arange(K, device=gi.device) // G):
            counts = torch.bincount(gi, minlength=K // G)
            if counts.numel() != K // G or bool((counts != G).any()):
                _refuse("g_idx does not give every group exactly G inputs, so no input permutation "
                        "makes the groups contiguous")
            perm = torch.sort(gi, stable=True).indices
    meta = {"source": f"gptq:{fmtname}", "bits": bits}
    return _gptq_target(q, z, scales, bits, G, perm, meta), issues


def _as_int32(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


def to_gptq(qw: F.QuantWeight, *, checkpoint_format: str = "gptq") -> Dict[str, torch.Tensor]:
    """The GPTQ tensors of an ``int4:gG:zp`` weight: what ``from_gptq`` reads, so the two round trip bit for bit.

    Args:
        qw: a ``formats.QuantWeight`` of format ``int4:gG:zp`` whose input and output sizes are multiples of 8.
            An act order weight (``qw.perm`` set) gets the ``g_idx`` that describes its permutation.
        checkpoint_format: keyword, "gptq" (v1, each zero point stored minus 1, the default) or "gptq_v2"
            (stored as is).
    Returns:
        ``{"qweight": int32 [K/8, N], "qzeros": int32 [K/G, N/8], "scales": float16 [K/G, N],
        "g_idx": int32 [K]}``, the four tensors of one linear in a GPTQ checkpoint.
    Raises:
        TS464 (QuantImportError): for a weight that is not ``int4:gG:zp``, or a size not a multiple of 8.
    Example:
        import torch
        from truestar.quant import ckpt, formats

        w = torch.randn(16, 64, generator=torch.Generator().manual_seed(0))
        qw = formats.quantize_weight(w, "int4:g32:zp")
        t = ckpt.to_gptq(qw)
        back, issues = ckpt.from_gptq(t["qweight"], t["qzeros"], t["scales"], t["g_idx"], group_size=32)
        assert torch.equal(back.dequantize(), qw.dequantize())
    """
    f = qw.fmt
    if f.kind != "int4" or not f.zp:
        _refuse(f"to_gptq writes int4:gG:zp weights, got {f.spec or f.kind}")
    fmtname = (checkpoint_format or "gptq").lower()
    if fmtname not in ("gptq", "gptq_v2"):
        _refuse(f"GPTQ checkpoint_format {checkpoint_format!r}: known are gptq (v1) and gptq_v2")
    N, K = qw.shape
    G = f.group
    if K % 8 or N % 8:
        _refuse(f"GPTQ packs eight codes per int32: K = {K} and N = {N} must be multiples of 8")
    u = qw.codes().T.to(torch.int64)                        # [K, N], the model's input order
    words = torch.zeros((K // 8, N), dtype=torch.int64)
    for j in range(8):
        words |= u[j::8] << (4 * j)
    z = qw.zero.to(torch.int64).T                           # [K/G, N]
    stored = ((z - 1) & 15) if fmtname == "gptq" else z
    packed = torch.zeros((K // G, N // 8), dtype=torch.int64)
    for j in range(8):
        packed |= stored[:, j::8] << (4 * j)
    gi = torch.arange(K) // G
    if qw.perm is not None:
        gi = torch.empty(K, dtype=torch.int64)
        gi[qw.perm.cpu()] = torch.arange(K) // G
    return {"qweight": _as_int32(words), "qzeros": _as_int32(packed),
            "scales": qw.scale.T.contiguous(), "g_idx": gi.to(torch.int32)}


def from_awq(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor, *, bits: int = 4,
             group_size: int = 128, version: str = "gemm") -> F.QuantWeight:
    """One AWQ GEMM linear as `int4:gG:zp`."""
    if bits != 4:
        _refuse(f"AWQ {bits} bit: only 4 bit checkpoints are imported")
    if (version or "gemm").lower() != "gemm":
        _refuse(f"AWQ version {version!r}: only the GEMM layout is imported")
    q = _unpack_cols(qweight, AWQ_ORDER)                     # [K, N]
    K, N = q.shape
    G = _group(group_size, K)
    z = _unpack_cols(qzeros, AWQ_ORDER)[:, :N]
    if z.shape[0] != K // G or scales.shape != (K // G, N):
        _refuse(f"AWQ shapes do not agree: K={K}, N={N}, group {G}; qzeros "
                f"{tuple(qzeros.shape)}, scales {tuple(scales.shape)}")
    return _int4_weight(q, z, scales, G, None, {"source": "awq:gemm"})


def from_fp8(weight: torch.Tensor, weight_scale: Optional[torch.Tensor] = None,
             weight_scale_inv: Optional[torch.Tensor] = None,
             block: Optional[Tuple[int, int]] = None) -> F.QuantWeight:
    """An FP8 linear: block scaled (`weight_scale_inv`, 128 x 128) or per channel / per tensor
    (`weight_scale`). Scales must be exact in float32."""
    if weight.dtype not in _FP8_DTYPES:
        _refuse(f"FP8 weight dtype {weight.dtype}: known are float8_e4m3fn and float8_e5m2 (an "
                "FNUZ checkpoint must be converted for this GPU, see fp8variant)")
    N, K = weight.shape
    elem = "e4m3" if weight.dtype == torch.float8_e4m3fn else "e5m2"

    def f32(s):
        s32 = s.detach().to(torch.float32)
        if not torch.equal(s32.to(s.dtype), s.detach()):
            _refuse(f"FP8 scales in {s.dtype} are not exact in float32")
        return s32

    if weight_scale_inv is not None:
        b = tuple(block) if block else (128, 128)
        if b != (128, 128) or elem != "e4m3":
            _refuse(f"FP8 block {b} for {elem}: the kernels run 128 x 128 blocks of E4M3")
        if K % 128:
            _refuse(f"FP8 block: K = {K} is not a multiple of 128")
        want = (-(-N // 128), K // 128)
        if tuple(weight_scale_inv.shape) != want:
            _refuse(f"weight_scale_inv shape {tuple(weight_scale_inv.shape)}, expected {want}")
        return F.QuantWeight(F.parse("fp8_e4m3:b128"), (N, K), weight.contiguous(),
                             f32(weight_scale_inv).contiguous(), meta={"source": "fp8:block"})
    if weight_scale is None:
        _refuse("FP8 weight without weight_scale or weight_scale_inv")
    s = f32(weight_scale).flatten()
    if s.numel() == 1:
        spec = f"fp8_{elem}:tensor"
    elif s.numel() == N:
        spec = f"fp8_{elem}:channel"
    else:
        _refuse(f"weight_scale with {s.numel()} entries for N = {N}: per tensor or per channel only")
    return F.QuantWeight(F.parse(spec), (N, K), weight.contiguous(), s.contiguous(),
                         meta={"source": "fp8"})


def from_compressed_int4(weight_packed: torch.Tensor, weight_scale: torch.Tensor,
                         weight_shape=None, weight_zero_point: Optional[torch.Tensor] = None,
                         weight_g_idx: Optional[torch.Tensor] = None, bits: int = 4) -> F.QuantWeight:
    """One compressed tensors `pack-quantized` int4 linear as `int4:gG` (symmetric) or
    `int4:gG:zp` (asymmetric). The group size is K / (columns of weight_scale)."""
    if bits != 4:
        _refuse(f"compressed tensors {bits} bit: only 4 bit pack-quantized weights are imported")
    w = _u32(weight_packed)
    N = w.shape[0]
    K = int(weight_shape[1]) if weight_shape is not None else 8 * w.shape[1]
    sh = torch.arange(0, 32, 4, device=w.device)
    u = ((w[:, :, None] >> sh[None, None, :]) & 15).reshape(N, -1)[:, :K]      # stored q + 8
    if weight_scale.dim() != 2 or weight_scale.shape[0] != N or K % weight_scale.shape[1]:
        _refuse(f"compressed tensors weight_scale {tuple(weight_scale.shape)} for [N, K] = [{N}, {K}]: "
                "group scales [N, K / G] only (channel and tensor strategies are not imported)")
    G = _group(K // weight_scale.shape[1], K)
    perm = None
    if weight_g_idx is not None:
        gi = weight_g_idx.to(torch.int64).flatten()
        if not torch.equal(gi, torch.arange(K, device=gi.device) // G):
            counts = torch.bincount(gi, minlength=K // G)
            if counts.numel() != K // G or bool((counts != G).any()):
                _refuse("weight_g_idx does not give every group exactly G inputs")
            perm = torch.sort(gi, stable=True).indices
    s16 = _scales16(weight_scale)
    if weight_zero_point is None:
        q = u - 8                                                                   # [-8, 7]
        if perm is not None:
            q = q[:, perm]
        return F.QuantWeight(F.parse(f"int4:g{G}"), (N, K), F.pack_int4(q.contiguous(), G),
                             s16.contiguous(), meta={"source": "compressed-tensors"}, perm=perm)
    zw = _u32(weight_zero_point)                                                    # [ceil(N/8), K/G]
    z = ((zw[:, None, :] >> sh[None, :, None]) & 15).reshape(-1, zw.shape[1])[:N]   # stored zp + 8
    if perm is not None:
        u = u[:, perm]
    # (q - zp) = (u - 8) - (z - 8) = u - z: the unsigned codes and zeros as stored
    return F.QuantWeight(F.parse(f"int4:g{G}:zp"), (N, K), F.pack_int4(u.contiguous(), G),
                         s16.contiguous(), meta={"source": "compressed-tensors"},
                         zero=z.to(torch.uint8).contiguous(), perm=perm)


def _bnb_state(packed: torch.Tensor) -> Dict:
    try:
        return json.loads(bytes(packed.to(torch.uint8).cpu().numpy().tolist()).decode("utf-8"))
    except Exception:  # noqa: BLE001
        _refuse("the bitsandbytes quant_state tensor is not the expected JSON")


def from_bnb_nf4(weight: torch.Tensor, absmax: torch.Tensor, quant_map: torch.Tensor,
                 state: Mapping, nested_absmax: Optional[torch.Tensor] = None,
                 nested_quant_map: Optional[torch.Tensor] = None) -> F.QuantWeight:
    """One bitsandbytes NF4 linear (its packed codes, absmax, quant_map and quant_state)."""
    if str(state.get("quant_type", "nf4")) != "nf4":
        _refuse(f"bitsandbytes quant_type {state.get('quant_type')!r}: only nf4 is imported")
    shape = [int(v) for v in state.get("shape", [])]
    if len(shape) != 2:
        _refuse(f"bitsandbytes shape {shape}: a 2D linear weight is expected")
    N, K = shape
    B = int(state.get("blocksize", 64))
    if B != F.NF4_BLOCK or K % B:
        _refuse(f"bitsandbytes blocksize {B} with K = {K}: blocks of 64 inside each row only")
    qm = quant_map.detach().to(torch.float32).flatten().cpu()
    if not torch.equal(qm, torch.tensor(F.NF4, dtype=torch.float32)):
        _refuse("the checkpoint's quant_map is not the NF4 table")
    b = weight.detach().to(torch.uint8).flatten()
    if b.numel() * 2 < N * K:
        _refuse(f"bitsandbytes weight holds {b.numel()} bytes for {N} x {K} codes")
    codes = torch.stack([b >> 4, b & 15], dim=1).flatten()[: N * K].long().view(N, K)
    if nested_absmax is not None:
        nb = int(state.get("nested_blocksize", 256))
        code8 = nested_quant_map.detach().to(torch.float32).flatten()
        a = absmax.detach().to(torch.uint8).flatten().long()
        na = nested_absmax.detach().to(torch.float32).flatten()
        idx = torch.arange(a.numel(), device=a.device) // nb
        # the producer's float32 arithmetic: code * nested absmax, then + offset
        am = code8.to(a.device)[a] * na.to(a.device)[idx]
        am = am + torch.tensor(float(state.get("nested_offset", 0.0)), dtype=torch.float32, device=a.device)
    else:
        am = absmax.detach().to(torch.float32).flatten()
    if am.numel() != N * K // B:
        _refuse(f"{am.numel()} absmax values for {N * K // B} blocks")
    return F.QuantWeight(F.parse("nf4"), (N, K), F.pack_int4(codes, B), am.view(N, K // B).contiguous(),
                         meta={"source": "bitsandbytes:nf4"})


def _marlin_slots() -> torch.Tensor:
    """For each of the 1024 slots of a Marlin row chunk (four 16 x 16 tiles side by side, 256 values
    each, value (r, c) of tile t at 256 t + 16 r + c), the tile value it holds. Slot t: thread
    i = t // 32 (column c0 = i // 4, row pair base 2 (i % 4)), tile j = (t // 8) % 4, and within the
    8 slots of (i, j) hold the fields 0, 2, 4, 6, 1, 3, 5, 7 of the list of (column, row)
    (c0, r0), (c0, r0 + 1), (c0, r0 + 8), (c0, r0 + 9), (c0 + 8, r0), (c0 + 8, r0 + 1),
    (c0 + 8, r0 + 8), (c0 + 8, r0 + 9) with r0 = 2 (i % 4): the mma fragment order."""
    out = torch.empty(1024, dtype=torch.int64)
    order = (0, 2, 4, 6, 1, 3, 5, 7)
    for t in range(1024):
        i, j, f = t // 32, (t // 8) % 4, order[t % 8]
        col = i // 4 + 8 * (f // 4)
        r0 = 2 * (i % 4)
        row = r0 + (f % 2) + 8 * ((f % 4) // 2)
        out[t] = 256 * j + 16 * row + col
    return out


def _marlin_scale_slots(grouped: bool) -> torch.Tensor:
    """Column order of Marlin scales within each chunk: grouped scales chunk 64 columns, slot
    8 a + b holding column a + 8 b; per channel scales chunk 32, slot 8 a + 2 b + e holding column
    2 a + e + 8 b (a < 4, b < 4, e < 2)."""
    if grouped:
        return torch.tensor([a + 8 * b for a in range(8) for b in range(8)], dtype=torch.int64)
    return torch.tensor([2 * a + e + 8 * b for a in range(4) for b in range(4) for e in range(2)],
                        dtype=torch.int64)


def from_marlin(B: torch.Tensor, s: torch.Tensor, *, group_size: int = 128) -> F.QuantWeight:
    """One Marlin repacked linear (symmetric 4 bit, `B` int32 [K / 16, 2 N], scales `s` float16
    [K / G, N] or [1, N] per channel) as `int4:gG` (per channel: `int4:g128` with the scale repeated).
    Layout: the [K, N] codes (q + 8) cut into 16 x 16 tiles, the tiles of a 16 row band laid side by
    side ([K / 16, 16 N], tile value (r, c) at 256 t + 16 r + c), each 1024 value chunk reordered by
    `_marlin_slots`, eight 4 bit values per int32 (value i at bits 4 i); scale columns reordered in
    chunks by `_marlin_scale_slots`."""
    w = _u32(B)
    Kt, W2 = w.shape
    K, N = 16 * Kt, W2 // 2
    if W2 % 2 or (16 * N) % 1024:
        _refuse(f"Marlin B {tuple(B.shape)}: 16 N must be a multiple of 1024 (N a multiple of 64)")
    grouped = group_size not in (-1, 0, None) and int(group_size) != K
    G = int(group_size) if grouped else K
    if grouped and (G != 128 or K % G):
        _refuse(f"Marlin group size {group_size}: 128 or per channel (-1)")
    want = (K // G, N)
    if tuple(s.shape) != want:
        _refuse(f"Marlin scales {tuple(s.shape)} for K = {K}, N = {N}, group {G}: expected {want}")
    sh = torch.arange(0, 32, 4, device=w.device)
    vals = ((w[:, :, None] >> sh[None, None, :]) & 15).reshape(Kt, 16 * N)    # slot order
    slots = _marlin_slots().to(w.device)
    chunks = vals.view(Kt, -1, 1024)
    tiles = torch.empty_like(chunks)
    tiles[:, :, slots] = chunks
    q = tiles.view(Kt, N // 16, 16, 16).permute(0, 2, 1, 3).reshape(K, N) - 8      # [K, N] in [-8, 7]
    ss = _marlin_scale_slots(grouped).to(w.device)
    sv = s.detach().reshape(-1, ss.numel())
    cols = torch.empty_like(sv)
    cols[:, ss] = sv
    s16 = _scales16(cols.reshape(want))
    if not grouped:
        if K % 128:
            _refuse(f"Marlin per channel with K = {K}: a multiple of 128 is needed")
        s16 = s16.repeat_interleave(K // 128, dim=0)
        G = 128
    return F.QuantWeight(F.parse(f"int4:g{G}"), (N, K), F.pack_int4(q.T.contiguous(), G),
                         s16.T.contiguous(), meta={"source": "marlin"})


EXL2_BITS = (2, 3, 4, 5, 6, 8)
EXL2_FIELDS = ("q_weight", "q_invperm", "q_scale", "q_scale_max", "q_groups", "q_perm")


def from_exl2(q_weight: torch.Tensor, q_invperm: torch.Tensor, q_scale: torch.Tensor,
              q_scale_max: torch.Tensor, q_groups: torch.Tensor) -> F.QuantWeight:
    """One exllama v2 (EXL2) linear: groups of input rows with their own bit width (2, 3, 4, 5, 6 or
    8) in act order, as `affineB:gG` (B the widest group, G the largest size that divides every
    group, the scale and zero repeated over it) with an input permutation.

    Layout (exllamav2's conversion and loader, 2026-12-01): `q_invperm` int [K] (packed row r holds
    input argsort(q_invperm)[r]); `q_groups` int16 pairs (bits, first packed word row) per group, a
    group spanning (next first row - its first row) * 32 / bits input rows, the last one the rest;
    `q_weight` int32 [words, N]: each group's codes packed along the rows as a little endian bit
    stream (32 codes per `bits` words, as GPTQ); `q_scale` int32 [groups, N / 8]: eight 4 bit fields
    per word along the columns, field i at bits 4 i holding qs - 1; `q_scale_max` float16 [groups].
    The scale of (group, column) is the float16 product qs^2 * (q_scale_max / 256) and the weight is
    (q - 2^(bits - 1)) * scale."""
    import math
    inv = q_invperm.to(torch.int64).flatten()
    K = inv.numel()
    if not torch.equal(torch.sort(inv).values, torch.arange(K, device=inv.device)):
        _refuse("EXL2 q_invperm is not a permutation of the input rows")
    perm = torch.argsort(inv)
    qg = q_groups.to(torch.int64).flatten()
    if qg.numel() % 2:
        _refuse(f"EXL2 q_groups has {qg.numel()} entries: (bits, row) pairs expected")
    ng = qg.numel() // 2
    bits = qg[0::2].tolist()
    starts = qg[1::2].tolist()
    if any(b not in EXL2_BITS for b in bits):
        _refuse(f"EXL2 group bit widths {sorted(set(bits))}: known are {EXL2_BITS}")
    if q_scale_max.dtype != torch.float16 or q_scale_max.numel() != ng:
        _refuse(f"EXL2 q_scale_max must be float16 [{ng}], got {q_scale_max.dtype} {tuple(q_scale_max.shape)}")
    w = _u32(q_weight)
    N = w.shape[1]
    codes, sizes, row = [], [], 0
    for i in range(ng):
        if i < ng - 1:
            qrows = starts[i + 1] - starts[i]
            rows = qrows * 32 // bits[i]
            if qrows * 32 % bits[i]:
                _refuse(f"EXL2 group {i}: {qrows} words of {bits[i]} bit codes is not a whole number of rows")
        else:
            rows = K - row
            qrows = -(-rows * bits[i] // 32)
        words = w[starts[i]:starts[i] + qrows]
        if words.shape[0] != qrows or rows <= 0:
            _refuse(f"EXL2 group {i}: rows {starts[i]}..{starts[i] + qrows} of q_weight do not exist")
        pad = -qrows % bits[i]
        if pad:
            words = torch.cat([words, torch.zeros((pad, N), dtype=words.dtype, device=words.device)])
        codes.append(_stream_codes(_as_int32(words), bits[i], 0)[:rows])
        sizes.append(rows)
        row += rows
    if row != K:
        _refuse(f"EXL2 groups cover {row} rows, q_invperm has {K}")
    q = torch.cat(codes)                                              # [K, N], packed row order
    sw = _u32(q_scale)
    if sw.shape[0] != ng or sw.shape[1] * 8 != N:
        _refuse(f"EXL2 q_scale {tuple(q_scale.shape)} for {ng} groups and N = {N}")
    sh = torch.arange(0, 32, 4, device=sw.device)
    qs = (((sw[:, :, None] >> sh[None, None, :]) & 15).reshape(ng, N) + 1).to(torch.float16)
    scale = (qs * qs) * (q_scale_max.to(sw.device).view(ng, 1) / 256)  # float16 products, the runtime's
    if not torch.isfinite(scale).all():
        _refuse("EXL2 scales overflow float16")
    G = 0
    for r in sizes:
        G = math.gcd(G, r)
    rep_ = torch.tensor([r // G for r in sizes], device=sw.device)
    s = scale.to(torch.float32).repeat_interleave(rep_, dim=0)        # [K / G, N]
    z = torch.tensor([float(1 << (b - 1)) for b in bits], dtype=torch.float32,
                     device=sw.device).repeat_interleave(rep_)[:, None].expand(-1, N)
    B = max(bits)
    g = 0 if G == K else G
    return F.affine_weight(B, g, q.T, s.T, z.T, meta={"source": "exl2", "bits": sorted(set(bits))}, perm=perm)


def from_bnb_int8(weight: torch.Tensor, SCB: torch.Tensor,
                  weight_format: Optional[torch.Tensor] = None) -> F.QuantWeight:
    """One bitsandbytes LLM.int8 linear: int8 codes CB [N, K] and the float32 row absmax SCB [N]; the
    weight is CB * SCB / 127. Stored as `affine8:g0:d127` (u = CB + 128, zero 128, scale SCB), which
    keeps the checkpoint's numbers as they are. The runtime's outlier split of the activations
    (llm_int8_threshold) is not a weight property: Truestar runs the weight with float activations."""
    if weight.dtype != torch.int8 or weight.dim() != 2:
        _refuse(f"bitsandbytes int8 weight must be int8 [N, K], got {weight.dtype} {tuple(weight.shape)}")
    N, K = weight.shape
    if weight_format is not None and int(weight_format.flatten()[0]) != 0:
        _refuse(f"bitsandbytes weight_format {int(weight_format.flatten()[0])}: only the row major "
                "layout (0) is imported (the tiled col32 / turing / ampere layouts are not)")
    sc = SCB.detach().flatten()
    if sc.numel() != N:
        _refuse(f"bitsandbytes SCB has {sc.numel()} entries for N = {N}")
    s32 = sc.to(torch.float32)
    if not torch.equal(s32.to(sc.dtype), sc):
        _refuse(f"bitsandbytes SCB in {sc.dtype} is not exact in float32")
    if bool((weight == -128).any()):
        _refuse("bitsandbytes int8 codes hold -128, outside the symmetric [-127, 127] range")
    u = (weight.to(torch.int16) + 128).to(torch.uint8)
    return F.QuantWeight(F.parse("affine8:g0:d127"), (N, K), u.contiguous(), s32.view(N, 1).contiguous(),
                         meta={"source": "bitsandbytes:int8"},
                         zero=torch.full((N, 1), 128.0, dtype=torch.float32, device=weight.device))


HQQ_FIELDS = ("W_q", "scale", "zero", "shape", "nbits", "group_size", "axis", "packing",
              "unpack_view_dtype", "view_as_float", "quant_scale", "quant_zero", "compute_dtype",
              "offload_meta", "encoded_state_dict", "stores_quant_config", "channel_wise", "optimize",
              "round_zero")
HQQ_PACKINGS = {"8bit_u8": (8, 1), "4bit_u8": (4, 2), "2bit_u8": (2, 4), "1bit_u8": (1, 8),
                "3bit_32": (3, 10)}


def _hqq_str(v) -> str:
    if isinstance(v, str):
        return v
    if torch.is_tensor(v):
        return bytes(v.to(torch.uint8).flatten().cpu().tolist()).decode("utf-8")
    return str(v)


def _hqq_int(v) -> int:
    return int(v.flatten()[0]) if torch.is_tensor(v) else int(v)


def _hqq_codes(W_q: torch.Tensor, packing: str, rows: int) -> torch.Tensor:
    """HQQ packed codes back to the [rows, C] grouped view: a packing of B bits splits the rows
    into P = 8 / B (or 10 for 3 bit in int32 words) slices, slice i in the field at the top of the
    word going down (slice 0 in the highest field), rows padded up to a multiple of P."""
    bits, P = HQQ_PACKINGS[packing]
    if packing == "3bit_32":
        w = W_q.to(torch.int64) & 0xFFFFFFFF
        top = 27
    else:
        w = W_q.view(torch.uint8).to(torch.int64) if W_q.dtype != torch.uint8 else W_q.to(torch.int64)
        top = 8 - bits
    mask = (1 << bits) - 1
    parts = [(w >> (top - bits * i)) & mask for i in range(P)]
    full = torch.cat(parts, dim=0)
    if full.shape[0] < rows:
        _refuse(f"HQQ {packing}: {full.shape[0]} unpacked rows for {rows} groups")
    return full[:rows]


def from_hqq(state: Mapping[str, object]) -> Tuple[F.QuantWeight, List[Issue]]:
    """One HQQ linear from its saved fields (W_q, scale, zero, shape, nbits, group_size, axis,
    packing, view_as_float, unpack_view_dtype, quant_scale, quant_zero). The weight is
    (W_q - zero) * scale per group, zero a float. axis 1 groups G consecutive inputs; axis 0 groups
    the strided entries {c, c + C, ...} of the flattened weight (C = N K / G), kept with one
    scale and zero per weight (`affineB:g1`, info TS1895).
    Integer zero points with 4 bits or fewer and a kernel group become `int4:gG:zp`."""
    issues: List[Issue] = []
    for key in ("quant_scale", "quant_zero"):
        if key in state and _hqq_int(state[key]):
            _refuse(f"HQQ {key}: a quantized {key[6:]} (the meta quantization option) is not imported")
    if "offload_meta" in state and _hqq_int(state["offload_meta"]):
        _refuse("HQQ offload_meta: offloaded meta data is not imported")
    shape = [int(v) for v in (state["shape"].flatten().tolist() if torch.is_tensor(state["shape"])
                             else state["shape"])]
    if len(shape) != 2:
        _refuse(f"HQQ shape {shape}: a 2D linear weight is expected")
    N, K = shape
    bits = _hqq_int(state["nbits"])
    G = _hqq_int(state["group_size"]) if state.get("group_size") is not None else K
    axis = _hqq_int(state.get("axis", 1))
    packing = _hqq_str(state.get("packing", ""))
    if packing not in HQQ_PACKINGS or HQQ_PACKINGS[packing][0] != bits:
        _refuse(f"HQQ packing {packing!r} with nbits {bits}: known packings are {sorted(HQQ_PACKINGS)}")
    W_q = state["W_q"]
    if "view_as_float" in state and _hqq_int(state["view_as_float"]):
        W_q = W_q.view(torch.int32 if packing == "3bit_32" else torch.uint8)
    if (N * K) % G:
        _refuse(f"HQQ group size {G} does not divide the {N * K} weights")
    C = N * K // G
    rows, cols = (C, G) if axis == 1 else (G, C)
    if axis not in (0, 1):
        _refuse(f"HQQ axis {axis}: 0 or 1")
    u = _hqq_codes(W_q, packing, rows)
    if u.shape[1] != cols:
        _refuse(f"HQQ W_q unpacks to {tuple(u.shape)}, the grouped view is [{rows}, {cols}]")
    sc, zr = state["scale"], state["zero"]
    for name, t in (("scale", sc), ("zero", zr)):
        if not torch.is_tensor(t) or t.dtype not in (torch.float16, torch.bfloat16):
            _refuse(f"HQQ {name} must be a float16 or bfloat16 tensor (the product (W_q - zero) * scale "
                    "is then exact in float64), got " + (str(t.dtype) if torch.is_tensor(t) else type(t).__name__))
        if t.numel() != C:
            _refuse(f"HQQ {name} has {t.numel()} entries for {C} groups")
    s = sc.detach().flatten().to(torch.float32)
    z = zr.detach().flatten().to(torch.float32)
    meta = {"source": f"hqq:{packing}", "bits": bits, "axis": axis}
    if axis == 1:
        flat = u.reshape(-1)                                         # row major [N, K]
        if K % G == 0:
            s2, z2, g = s.view(N, K // G), z.view(N, K // G), G
        else:                                                        # groups cross rows
            s2 = s.repeat_interleave(G).view(N, K)
            z2 = z.repeat_interleave(G).view(N, K)
            g = 1
            issues.append(Issue(CODE_LAYOUT_COST, f"HQQ groups of {G} cross the rows of K = {K}: kept "
                                "as one scale and zero per weight"))
    else:
        flat = u.reshape(-1)                                         # element f = r C + c at [r, c]
        s2 = s.repeat(G).view(N, K)                                  # group of element f is f mod C
        z2 = z.repeat(G).view(N, K)
        g = 1
        issues.append(Issue(CODE_LAYOUT_COST, f"HQQ axis 0 groups are strided over the flattened weight: "
                            "kept as one scale and zero per weight"))
    codes = flat.view(N, K)
    intz = bool(torch.equal(z2, torch.round(z2))) and bool(((z2 >= 0) & (z2 <= 15)).all())
    s16 = s2.to(torch.float16)
    if bits <= 4 and g in (32, 64, 128) and intz and torch.equal(s16.to(torch.float32), s2):
        return _int4_weight(codes.T, z2.T.to(torch.int64), s16.T, g, None, meta), issues
    w = F.affine_weight(bits, g, codes, s2, z2, meta=meta)
    return w, issues


def to_affine(qw: F.QuantWeight, bits: int, group: int) -> F.QuantWeight:
    """The same weight as `affine{bits}:g{group}`: an int4 (symmetric or with zero points) or affine weight
    re-expressed with codes one per byte and its scales and zeros repeated over a smaller group, every
    value unchanged (a symmetric int4 code q becomes u = q + 8 with zero 8). `group` must divide the
    weight's group (0 = one per output channel). Used to give every layer of a checkpoint whose
    layers differ (EXL2 bit widths per layer) one native format."""
    f = qw.fmt
    N, K = qw.shape
    G0 = (f.group or K) if f.kind in ("int4", "affine") else 0
    G = group or K
    if f.kind not in ("int4", "affine") or not G0 or G0 % G or K % G:
        _refuse(f"{f.spec} cannot be re-expressed as affine{bits}:g{group}")
    if f.kind == "affine" and (f.div != 1 or f.bits > bits):
        _refuse(f"{f.spec} cannot be re-expressed as affine{bits}:g{group}")
    if f.kind == "int4" and bits < 4:
        _refuse(f"{f.spec} needs 4 bits")
    r = G0 // G
    u = qw._codes()                                               # kernel order
    if f.kind == "int4" and not f.zp:
        u = u + 8
        z = torch.full((N, K // G0), 8.0, dtype=torch.float32, device=u.device)
    else:
        z = qw.zero.to(torch.float32)
    out = F.affine_weight(bits, group, u, qw.scale.to(torch.float32).repeat_interleave(r, dim=1),
                          z.repeat_interleave(r, dim=1), meta=qw.meta, perm=qw.perm)
    return out


def unify(weights: Mapping[str, F.QuantWeight]) -> Dict[str, F.QuantWeight]:
    """One format for every layer when the layers of a checkpoint differ only in bit width or group
    (EXL2 picks both per layer; HQQ may give int4 and affine layers): `affineB:gG` with B the widest
    and G the largest group dividing every layer's group, values unchanged. Weights already in one
    format, or formats that cannot be joined, come back as they are."""
    specs = {w.fmt.spec for w in weights.values()}
    if len(specs) <= 1 or any(w.fmt.kind not in ("int4", "affine") or w.fmt.div != 1 for w in weights.values()):
        return dict(weights)
    import math
    B = max(max(w.fmt.bits for w in weights.values()), 4 if any(w.fmt.kind == "int4" for w in weights.values()) else 1)
    G = 0
    for w in weights.values():
        G = math.gcd(G, w.fmt.group or w.shape[1])
    if any((w.shape[1] * B) % 8 for w in weights.values()):
        B = 8                                  # a row of B bit codes must fill whole bytes in every layer
    return {k: to_affine(w, B, G) for k, w in weights.items()}


# ----------------------------------------------------------------------------- block scaled FP4 / FP8
#
# MXFP4, MXFP8 (OCP Microscaling v1.0) and NVFP4 checkpoints, read byte for byte. Every layout below
# stores a weight [N, K] row major (N outputs, K inputs, blocks along K):
#
# * FP4 E2M1 codes two per byte, input 2i in the low nibble and 2i + 1 in the high nibble. That is
#   the layout of `QuantWeight` nvfp4 / mxfp4, so the bytes are kept as they are.
# * MX scales: one UE8M0 byte per 32 inputs, value 2^(code - 127); 255 is NaN and is refused.
# * NVFP4 scales: one E4M3 (float8_e4m3fn) per 16 inputs times one float32 per tensor. The block
#   scale must be finite and not negative (the kernels read it as UE4M3).
#
# Tensor names per producer (checked against the producers' code and real files, 2026-12-03):
#
# | producer | tensors | format |
# |---|---|---|
# | transformers / gpt-oss `quant_method: mxfp4` | `<p>_blocks` uint8 [..., N, K/32, 16], `<p>_scales` uint8 [..., N, K/32] | mxfp4 |
# | Ergo `quant_method: mxfp4` | `<p>` uint8 [E, N, K/2], `<p>_scale` uint8 [E, N, K/32] | mxfp4 |
# | Ergo `quant_method: mxfp8` (`weight_block_size` [1, 32]) | `<p>` float8_e4m3fn [E, N, K], `<p>_scale` uint8 [E, N, K/32] | mxfp8_e4m3 |
# | compressed tensors `mxfp4-pack-quantized` | `weight_packed` uint8 [N, K/2], `weight_scale` uint8 [N, K/32] | mxfp4 |
# | compressed tensors `mxfp8-quantized` | `weight` float8_e4m3fn [N, K], `weight_scale` uint8 [N, K/32] | mxfp8_e4m3 |
# | ModelOpt NVFP4 (`quant_algo: NVFP4`) | `weight` uint8 [N, K/2], `weight_scale` float8_e4m3fn [N, K/16], `weight_scale_2` float32 [] | nvfp4 |
# | compressed tensors `nvfp4-pack-quantized` | `weight_packed`, `weight_scale` E4M3, `weight_global_scale` float32 g | nvfp4 with tensor scale 1/g, only when 1/g is exact in float32 |
#
# A stacked expert tensor [E, ...] gives one weight per expert, named `<p>.<e>`.


def _mx_scale_codes(scales: torch.Tensor, N: int, K: int, what: str) -> torch.Tensor:
    s = scales.detach()
    if s.dtype == getattr(torch, "float8_e8m0fnu", None):
        s = s.view(torch.uint8)
    if s.dtype != torch.uint8:
        _refuse(f"{what}: MX scales must be UE8M0 bytes (uint8), got {s.dtype}")
    if K % 32 or tuple(s.shape) != (N, K // 32):
        _refuse(f"{what}: MX scales {tuple(s.shape)} for [N, K] = [{N}, {K}], expected [{N}, {K // 32}] "
                "(one per 32 inputs)")
    if bool((s == 255).any()):
        _refuse(f"{what}: {int((s == 255).sum())} MX scales are the NaN code 255")
    return s.contiguous()


def from_mxfp4(packed: torch.Tensor, scales: torch.Tensor, source: str = "mxfp4") -> F.QuantWeight:
    """One MXFP4 weight: `packed` uint8 [N, K/2] (or the [N, K/32, 16] block view), `scales` UE8M0
    uint8 [N, K/32]. The bytes are the `mxfp4` QuantWeight's own; nothing is decoded or rewritten."""
    p = packed.detach()
    if p.dtype != torch.uint8:
        _refuse(f"{source}: packed FP4 codes must be uint8, got {p.dtype}")
    if p.dim() == 3:
        if p.shape[2] != 16:
            _refuse(f"{source}: FP4 blocks {tuple(p.shape)}: the last dim must be 16 bytes (32 codes)")
        p = p.reshape(p.shape[0], -1)
    if p.dim() != 2:
        _refuse(f"{source}: packed FP4 weight must be [N, K/2], got {tuple(p.shape)}")
    N, K = p.shape[0], 2 * p.shape[1]
    s = _mx_scale_codes(scales, N, K, source)
    return F.QuantWeight(F.parse("mxfp4"), (N, K), p.contiguous(), s, meta={"source": source})


def from_mxfp8(weight: torch.Tensor, scales: torch.Tensor, source: str = "mxfp8"):
    """One MXFP8 weight: `weight` float8_e4m3fn or float8_e5m2 [N, K], `scales` UE8M0 uint8 [N, K/32].
    Returns a `truestar.quant.mx.MXTensor` holding the file's bytes (codes as uint8), the layout of the
    MX kernel (`mx_kernels.matmul`, `mx_kernels.MXLinear`)."""
    from .mx import MXTensor
    w = weight.detach()
    if w.dtype not in _FP8_DTYPES or w.dim() != 2:
        _refuse(f"{source}: MXFP8 weight must be float8_e4m3fn or float8_e5m2 [N, K], got {w.dtype} "
                f"{tuple(w.shape)}")
    N, K = w.shape
    s = _mx_scale_codes(scales, N, K, source)
    codes = w.view(torch.uint8)
    nan = (codes & 0x7F) == 0x7F if w.dtype == torch.float8_e4m3fn else (codes & 0x7F) > 0x7C
    if bool(nan.any()):
        _refuse(f"{source}: {int(nan.sum())} MXFP8 element codes are NaN or Inf")
    fmt = "mxfp8_e4m3" if w.dtype == torch.float8_e4m3fn else "mxfp8_e5m2"
    return MXTensor(fmt, codes.contiguous(), s, rule="file")


def from_nvfp4(packed: torch.Tensor, block_scale: torch.Tensor, tensor_scale: torch.Tensor,
               source: str = "nvfp4") -> F.QuantWeight:
    """One NVFP4 weight as ModelOpt writes it: `packed` uint8 [N, K/2], `block_scale` float8_e4m3fn
    [N, K/16] (`weight_scale`), `tensor_scale` float32 (`weight_scale_2`). The value is
    E2M1(code) * block_scale * tensor_scale, exact in float64."""
    p = packed.detach()
    if p.dtype != torch.uint8 or p.dim() != 2:
        _refuse(f"{source}: packed FP4 codes must be uint8 [N, K/2], got {p.dtype} {tuple(p.shape)}")
    N, K = p.shape[0], 2 * p.shape[1]
    b = block_scale.detach()
    if b.dtype != torch.float8_e4m3fn:
        _refuse(f"{source}: NVFP4 block scales must be float8_e4m3fn, got {b.dtype}")
    if K % 16 or tuple(b.shape) != (N, K // 16):
        _refuse(f"{source}: NVFP4 block scales {tuple(b.shape)} for [N, K] = [{N}, {K}], expected "
                f"[{N}, {K // 16}]")
    bc = b.view(torch.uint8)
    if bool(((bc & 0x7F) == 0x7F).any()):
        _refuse(f"{source}: {int(((bc & 0x7F) == 0x7F).sum())} NVFP4 block scales are NaN")
    if bool(((bc & 0x80) != 0).any()):
        _refuse(f"{source}: {int(((bc & 0x80) != 0).sum())} NVFP4 block scales have the sign bit set; "
                "the kernels read the block scale as unsigned E4M3")
    t = tensor_scale.detach()
    if t.numel() != 1 or t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        _refuse(f"{source}: NVFP4 tensor scale must be one float32, got {t.dtype} {tuple(t.shape)}")
    t32 = t.to(torch.float32).reshape(1)
    if not bool(torch.isfinite(t32).all()):
        _refuse(f"{source}: NVFP4 tensor scale is not finite")
    return F.QuantWeight(F.parse("nvfp4"), (N, K), p.contiguous(), b.contiguous(), t32.contiguous(),
                         meta={"source": source})


@dataclass
class DividedNVFP4:
    """A compressed tensors NVFP4 weight whose global scale g has no exact float32 reciprocal (every
    real checkpoint read so far): the value is E2M1(code) * weight_scale / g. `base` is the NVFP4
    weight with tensor scale 1 (its products are exact in float64); `dequantize()` divides by g in
    float64, one correctly rounded division per value (relative error at most 2^-53). No kernel runs
    this form: it loads as float weights only (`dequantize_state_dict`, `from_pretrained(...,
    dequantize=True)`); `load_into` and the native quantized model refuse it with TS464."""

    base: F.QuantWeight
    divisor: torch.Tensor                       # float32 [1], the checkpoint's weight_global_scale

    @property
    def shape(self):
        """[N, K], the weight's shape."""
        return self.base.shape

    @property
    def meta(self):
        """The base weight's meta plus `divisor`, the global scale g as a float."""
        return dict(self.base.meta, divisor=float(self.divisor))

    def dequantize(self) -> torch.Tensor:
        """The weight in float64 [N, K]: E2M1(code) * weight_scale (exact) divided by g, one rounding."""
        return self.base.dequantize() / self.divisor.to(F.F64)


def from_compressed_nvfp4(weight_packed: torch.Tensor, weight_scale: torch.Tensor,
                          weight_global_scale: torch.Tensor, divided: bool = False):
    """compressed tensors `nvfp4-pack-quantized`: the value is E2M1 * weight_scale / g. Imported as
    NVFP4 with tensor scale 1/g only when 1/g is exactly a float32 (g a power of two); any other g
    is refused with TS464, since a float32 tensor scale would round it, unless `divided` is True:
    then a `DividedNVFP4` (float weights only, one float64 division per value)."""
    g = weight_global_scale.detach().to(torch.float64).reshape(-1)
    if g.numel() != 1 or not bool(torch.isfinite(g).all()) or float(g) == 0.0:
        _refuse(f"compressed tensors NVFP4: weight_global_scale must be one finite nonzero float, got {g}")
    inv = (1.0 / g).to(torch.float32)
    if float(inv.to(torch.float64) * g) != 1.0:
        if divided:
            g32 = weight_global_scale.detach().to(torch.float32).reshape(1)
            if float(g32.to(torch.float64)) != float(g):
                _refuse(f"compressed tensors NVFP4: weight_global_scale {float(g)!r} is not a float32 value")
            base = from_nvfp4(weight_packed, weight_scale, torch.ones(1, dtype=torch.float32),
                              source="compressed-tensors:nvfp4:divided")
            return DividedNVFP4(base, g32.contiguous())
        _refuse(f"compressed tensors NVFP4: weight_global_scale {float(g)!r} has no exact float32 "
                "reciprocal, and the value E2M1 * scale / g is a division Truestar's NVFP4 tensor scale "
                "(a float32 multiplier) cannot hold exactly (dequantize_state_dict and "
                "from_pretrained(..., dequantize=True) load it as float weights)")
    return from_nvfp4(weight_packed, weight_scale, inv, source="compressed-tensors:nvfp4")


def _experts(t: torch.Tensor, inner_dims: int):
    """(index, tensor) for every leading index of a stacked tensor; [(None, t)] when not stacked."""
    if t.dim() == inner_dims:
        return [(None, t)]
    if t.dim() != inner_dims + 1:
        _refuse(f"tensor of shape {tuple(t.shape)}: expected {inner_dims} dims or a stack of them")
    return [(e, t[e]) for e in range(t.shape[0])]


# ----------------------------------------------------------------------------- whole checkpoints


@dataclass
class Imported:
    """What `import_linears` found: one QuantWeight (and bias) per quantized linear, the keys it
    consumed, and the issues (TS465, TS466)."""

    weights: Dict[str, F.QuantWeight] = field(default_factory=dict)
    biases: Dict[str, torch.Tensor] = field(default_factory=dict)
    consumed: List[str] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)
    mx: Dict[str, object] = field(default_factory=dict)            # MXFP8 weights (mx.MXTensor)
    stacked: Dict[str, List[str]] = field(default_factory=dict)    # stacked tensor -> its experts
    divided: Dict[str, DividedNVFP4] = field(default_factory=dict)  # float only NVFP4 (divided=True)


def read_quant_config(folder: str) -> Dict:
    """`quantization_config` of a local Hugging Face folder's config.json ({} when absent)."""
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        return json.load(f).get("quantization_config") or {}


def import_linears(state_dict: Mapping[str, torch.Tensor],
                   quant_config: Optional[Mapping] = None, *, divided: bool = False) -> Imported:
    """Every quantized linear of a state dict, by module name. `divided`: a compressed tensors NVFP4
    weight with a general global scale becomes a `DividedNVFP4` in `Imported.divided` (float weights
    only) instead of TS464."""
    cfg = dict(quant_config or {})
    method = str(cfg.get("quant_method", "")).lower()
    out = Imported()
    _import_block_scaled(state_dict, cfg, method, out, divided)
    for p in sorted({k[: -len(".weight_packed")] for k in state_dict if k.endswith(".weight_packed")}):
        if p in out.weights or p in out.divided:
            continue
        names = [f"{p}.{n}" for n in ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point",
                                      "weight_g_idx") if f"{p}.{n}" in state_dict]
        out.weights[p] = from_compressed_int4(state_dict[f"{p}.weight_packed"], state_dict[f"{p}.weight_scale"],
                                              state_dict.get(f"{p}.weight_shape"),
                                              state_dict.get(f"{p}.weight_zero_point"),
                                              state_dict.get(f"{p}.weight_g_idx"))
        out.consumed += names
    for p in sorted({k.split(".weight.quant_state.")[0] for k in state_dict if ".weight.quant_state." in k}):
        sk = [k for k in state_dict if k.startswith(f"{p}.weight.quant_state.")]
        names = [f"{p}.weight"] + sk + [f"{p}.weight.{n}" for n in ("absmax", "quant_map", "nested_absmax",
                                                                     "nested_quant_map") if f"{p}.weight.{n}" in state_dict]
        out.weights[p] = from_bnb_nf4(state_dict[f"{p}.weight"], state_dict[f"{p}.weight.absmax"],
                                      state_dict[f"{p}.weight.quant_map"], _bnb_state(state_dict[sk[0]]),
                                      state_dict.get(f"{p}.weight.nested_absmax"),
                                      state_dict.get(f"{p}.weight.nested_quant_map"))
        out.consumed += names
    for p in sorted({k[: -len(".SCB")] for k in state_dict if k.endswith(".SCB")}):
        if f"{p}.weight" not in state_dict:
            _refuse(f"{p}.SCB without {p}.weight")
        names = [f"{p}.{n}" for n in ("weight", "SCB", "weight_format") if f"{p}.{n}" in state_dict]
        out.weights[p] = from_bnb_int8(state_dict[f"{p}.weight"], state_dict[f"{p}.SCB"],
                                       state_dict.get(f"{p}.weight_format"))
        out.consumed += names
    if method == "marlin" or str(cfg.get("checkpoint_format", "")).lower() == "marlin":
        for p in sorted({k[: -len(".B")] for k in state_dict if k.endswith(".B")}):
            out.weights[p] = from_marlin(state_dict[f"{p}.B"], state_dict[f"{p}.s"],
                                         group_size=int(cfg.get("group_size", 128)))
            out.consumed += [f"{p}.{n}" for n in ("B", "s", "workspace") if f"{p}.{n}" in state_dict]
    for p in sorted({k[: -len(".q_groups")] for k in state_dict if k.endswith(".q_groups")}):
        names = [f"{p}.{n}" for n in EXL2_FIELDS if f"{p}.{n}" in state_dict]
        out.weights[p] = from_exl2(*(state_dict[f"{p}.{n}"] for n in EXL2_FIELDS[:5]))
        out.consumed += names
    for p in sorted({k[: -len(".W_q")] for k in state_dict if k.endswith(".W_q")}):
        fields = {n: state_dict[f"{p}.{n}"] for n in HQQ_FIELDS if f"{p}.{n}" in state_dict}
        w, iss = from_hqq(fields)
        out.weights[p] = w
        out.issues += [Issue(i.code, f"{p}: {i.message}") for i in iss]
        out.consumed += [f"{p}.{n}" for n in fields]
    prefixes = sorted({k[: -len(".qweight")] for k in state_dict if k.endswith(".qweight")})
    if prefixes and method not in ("gptq", "awq"):
        _refuse(f"packed int4 tensors (qweight) with quant_method {method or 'missing'!r}: "
                "pass the checkpoint's quantization_config (gptq or awq)")
    for p in prefixes:
        qw_, qz, sc = (state_dict[f"{p}.{n}"] for n in ("qweight", "qzeros", "scales"))
        out.consumed += [f"{p}.qweight", f"{p}.qzeros", f"{p}.scales"]
        if method == "gptq":
            gi = state_dict.get(f"{p}.g_idx")
            if gi is not None:
                out.consumed.append(f"{p}.g_idx")
            w, iss = from_gptq(qw_, qz, sc, gi, bits=int(cfg.get("bits", 4)),
                               group_size=int(cfg.get("group_size", 128)),
                               checkpoint_format=cfg.get("checkpoint_format", "gptq"))
            out.issues += [Issue(i.code, f"{p}: {i.message}") for i in iss]
        else:
            w = from_awq(qw_, qz, sc, bits=int(cfg.get("bits", cfg.get("w_bit", 4))),
                         group_size=int(cfg.get("group_size", cfg.get("q_group_size", 128))),
                         version=cfg.get("version", "gemm"))
        out.weights[p] = w
    block = cfg.get("weight_block_size")
    for k, t in state_dict.items():
        if not (k.endswith(".weight") and t.dtype in _FP8_DTYPES) or k[: -len(".weight")] in out.weights \
                or k[: -len(".weight")] in out.mx:
            continue
        p = k[: -len(".weight")]
        inv = state_dict.get(f"{p}.weight_scale_inv")
        sc = state_dict.get(f"{p}.weight_scale")
        out.weights[p] = from_fp8(t, sc, inv, tuple(block) if block else None)
        out.consumed += [k] + [f"{p}.{n}" for n in ("weight_scale_inv", "weight_scale")
                               if f"{p}.{n}" in state_dict]
        if f"{p}.input_scale" in state_dict:
            out.consumed.append(f"{p}.input_scale")
            out.issues.append(Issue(CODE_STATIC_INPUT,
                                    f"{p}: the checkpoint's static input_scale is not used; "
                                    "activations are quantized per token at run time"))
    for p in list(out.weights) + list(out.mx) + list(out.divided):
        b = state_dict.get(f"{p}.bias")
        if b is not None:
            out.biases[p] = b
            out.consumed.append(f"{p}.bias")
    return out


def _add(out: Imported, name: str, w, stack: Optional[str] = None):
    if isinstance(w, DividedNVFP4):
        out.divided[name] = w
    else:
        (out.mx if not isinstance(w, F.QuantWeight) else out.weights)[name] = w
    if stack is not None:
        out.stacked.setdefault(stack, []).append(name)


def _import_block_scaled(state_dict: Mapping[str, torch.Tensor], cfg: Mapping, method: str,
                         out: Imported, divided: bool = False) -> None:
    """The MXFP4, MXFP8 and NVFP4 layouts of the table above `from_mxfp4`."""
    sd = state_dict
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    is_mx_scale = lambda t: t is not None and (t.dtype == torch.uint8 or (e8m0 is not None and t.dtype == e8m0))
    # transformers / gpt-oss: <p>_blocks [..., N, K/32, 16] + <p>_scales [..., N, K/32]
    blocks = sorted({k[: -len("_blocks")] for k in sd if k.endswith("_blocks") and f"{k[:-7]}_scales" in sd})
    if blocks and method != "mxfp4":
        _refuse(f"MX blocks and scales ({blocks[0]}_blocks) with quant_method {method or 'missing'!r}: "
                "pass the checkpoint's quantization_config (mxfp4)")
    for p in blocks:
        b, s = sd[f"{p}_blocks"], sd[f"{p}_scales"]
        if b.shape[:-1] != s.shape:
            _refuse(f"{p}: blocks {tuple(b.shape)} and scales {tuple(s.shape)} do not agree")
        stack = p if b.dim() == 4 else None
        for e, be in _experts(b, 3):
            name = p if e is None else f"{p}.{e}"
            _add(out, name, from_mxfp4(be, s if e is None else s[e], "mxfp4:blocks"), stack)
        out.consumed += [f"{p}_blocks", f"{p}_scales"]
    # Ergo: <p> uint8 [E, N, K/2] (mxfp4) or float8 [E, N, K] (mxfp8) + <p>_scale uint8 [E, N, K/32]
    if method in ("mxfp4", "mxfp8"):
        wbs = cfg.get("weight_block_size")
        if method == "mxfp8" and wbs is not None and [int(v) for v in wbs] != [1, 32]:
            _refuse(f"quant_method mxfp8 with weight_block_size {list(wbs)}: MX blocks are [1, 32]")
        for p in sorted(k for k in sd if f"{k}_scale" in sd and is_mx_scale(sd[f"{k}_scale"])
                        and k not in out.consumed and not k.endswith(".weight")):
            w, s = sd[p], sd[f"{p}_scale"]
            if not (w.dtype == torch.uint8 if method == "mxfp4" else w.dtype in _FP8_DTYPES):
                _refuse(f"{p}: {w.dtype} codes with quant_method {method}")
            stack = p if w.dim() == 3 else None
            for e, we in _experts(w, 2):
                name = p if e is None else f"{p}.{e}"
                se = s if e is None else s[e]
                qw = from_mxfp4(we, se, "ergo:mxfp4") if method == "mxfp4" else from_mxfp8(we, se, "ergo:mxfp8")
                _add(out, name, qw, stack)
            out.consumed += [p, f"{p}_scale"]
    # compressed tensors MXFP4 / NVFP4: weight_packed with a UE8M0 or an E4M3 weight_scale
    for p in sorted({k[: -len(".weight_packed")] for k in sd if k.endswith(".weight_packed")}):
        sc = sd.get(f"{p}.weight_scale")
        if sc is None or not (is_mx_scale(sc) or sc.dtype == torch.float8_e4m3fn):
            continue                                              # int4 pack-quantized, below
        if f"{p}.weight_zero_point" in sd:
            _refuse(f"{p}: an FP4 weight with a zero point (asymmetric FP4) is not a format Truestar runs")
        wp = sd[f"{p}.weight_packed"]
        if is_mx_scale(sc):
            _add(out, p, from_mxfp4(wp, sc, "compressed-tensors:mxfp4"))
        else:
            gs = sd.get(f"{p}.weight_global_scale")
            if gs is None:
                _refuse(f"{p}: E4M3 FP4 block scales without weight_global_scale")
            _add(out, p, from_compressed_nvfp4(wp, sc, gs, divided))
        ws = sd.get(f"{p}.weight_shape")
        got = (out.weights.get(p) or out.divided[p]).shape
        if ws is not None and [int(v) for v in ws.flatten()] != list(got):
            _refuse(f"{p}: weight_shape {ws.flatten().tolist()} but the codes hold {list(got)}")
        out.consumed += [f"{p}.{n}" for n in ("weight_packed", "weight_scale", "weight_global_scale",
                                              "weight_shape") if f"{p}.{n}" in sd]
        if f"{p}.input_global_scale" in sd:
            out.consumed.append(f"{p}.input_global_scale")
            out.issues.append(Issue(CODE_STATIC_INPUT, f"{p}: the checkpoint's static input_global_scale is "
                                                       "not used; activations are quantized per call"))
    # compressed tensors MXFP8: weight float8 [N, K] + weight_scale uint8 [N, K/32]
    for k in sorted(sd):
        if not k.endswith(".weight") or sd[k].dtype not in _FP8_DTYPES:
            continue
        p = k[: -len(".weight")]
        sc = sd.get(f"{p}.weight_scale")
        if p in out.mx or not is_mx_scale(sc):
            continue
        _add(out, p, from_mxfp8(sd[k], sc, "compressed-tensors:mxfp8"))
        out.consumed += [k, f"{p}.weight_scale"]
    # ModelOpt NVFP4: weight uint8 [N, K/2] + weight_scale E4M3 [N, K/16] + weight_scale_2 float32
    for p in sorted({k[: -len(".weight_scale_2")] for k in sd if k.endswith(".weight_scale_2")}):
        w = sd.get(f"{p}.weight")
        if w is None or w.dtype != torch.uint8:
            _refuse(f"{p}: weight_scale_2 (NVFP4) with weight {None if w is None else w.dtype}: packed "
                    "uint8 FP4 codes expected")
        _add(out, p, from_nvfp4(w, sd[f"{p}.weight_scale"], sd[f"{p}.weight_scale_2"], "modelopt:nvfp4"))
        out.consumed += [f"{p}.weight", f"{p}.weight_scale", f"{p}.weight_scale_2"]
        if f"{p}.input_scale" in sd:
            out.consumed.append(f"{p}.input_scale")
            out.issues.append(Issue(CODE_STATIC_INPUT, f"{p}: the checkpoint's static input_scale is not "
                                                       "used; NVFP4 activations are quantized per call"))


def load_into(model: nn.Module, state_dict: Mapping[str, torch.Tensor],
              quant_config: Optional[Mapping] = None, verify: bool = True) -> List[Issue]:
    """Replace each quantized nn.Linear of `model` by a QuantLinear on the imported weight (on
    the linear's device) and load every other tensor of the state dict. A shape that differs, a
    quantized tensor without a matching linear, or a model tensor the checkpoint lacks raises
    QuantImportError with every problem listed."""
    from .model import from_quant_weight
    imp = import_linears(state_dict, quant_config)
    problems = []
    shapes = {p: tuple(w.shape) for p, w in imp.weights.items()}
    shapes.update({p: tuple(w.codes.shape) for p, w in imp.mx.items()})
    for p, shp in shapes.items():
        try:
            lin = model.get_submodule(p)
        except AttributeError:
            problems.append(f"{p}: no such module")
            continue
        if not isinstance(lin, nn.Linear) or (lin.out_features, lin.in_features) != shp:
            problems.append(f"{p}: checkpoint [N, K] = {list(shp)}, model has {lin}")
    if problems:
        _refuse("quantized tensors do not match the model: " + "; ".join(problems))
    for p, w in imp.weights.items():
        lin = model.get_submodule(p)
        dev = lin.weight.device
        q = from_quant_weight(w.to(dev), imp.biases.get(p), p, verify)
        parent, _, leaf = p.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, leaf, q)
    if imp.mx:
        from .mx import MXTensor
        from .mx_kernels import MXLinear
    for p, w in imp.mx.items():
        dev = model.get_submodule(p).weight.device
        q = MXLinear(MXTensor(w.fmt, w.codes.to(dev), w.scale_codes.to(dev), w.rule), imp.biases.get(p),
                     p, verify)
        parent, _, leaf = p.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, leaf, q)
    used = set(imp.consumed)
    rest = {k: v for k, v in state_dict.items() if k not in used}
    res = model.load_state_dict(rest, strict=False)
    quant = tuple(f"{p}." for p in list(imp.weights) + list(imp.mx))
    missing = [k for k in res.missing_keys if not k.startswith(quant)]
    if missing or res.unexpected_keys:
        _refuse(f"checkpoint and model differ: missing {missing[:8]}, unexpected "
                f"{list(res.unexpected_keys)[:8]}")
    return imp.issues


def dequantize_state_dict(state_dict: Mapping[str, torch.Tensor],
                          quant_config: Optional[Mapping] = None,
                          dtype: torch.dtype = torch.float32,
                          divided: bool = True) -> Tuple[Dict[str, torch.Tensor], List[Issue]]:
    """A plain state dict in which every quantized linear's tensors are replaced by `<name>.weight`
    in `dtype`, for loaders that take float weights (truestar.models.from_pretrained). Returns the
    issues, plus an info line per dtype with the count of values that `dtype` cannot hold exactly
    (`divided`, default True: compressed tensors NVFP4 with a general global scale is dequantized
    with one float64 division per value, reported, instead of TS464)
    (int4 with float16 scales is exact in float32; FP8 with float32 block scales is not always)."""
    imp = import_linears(state_dict, quant_config, divided=divided)
    out = {k: v for k, v in state_dict.items() if k not in set(imp.consumed)}
    inexact = 0
    member = {n: s for s, names in imp.stacked.items() for n in names}
    deq = {}
    for p, w in list(imp.weights.items()) + list(imp.mx.items()) + list(imp.divided.items()):
        d64 = w.dequantize()
        d = d64.to(dtype)
        inexact += int((d.to(F.F64) != d64).sum())
        if p in member:
            deq[p] = d
            continue
        out[f"{p}.weight"] = d
        if p in imp.biases:
            out[f"{p}.bias"] = imp.biases[p]
    for s, names in imp.stacked.items():          # a stacked expert tensor comes back stacked, [E, N, K]
        out[s] = torch.stack([deq[n] for n in names])
    issues = list(imp.issues)
    if inexact:
        issues.append(Issue("TS1396", f"{inexact} dequantized weight values are rounded to {dtype}"))
    if imp.divided:
        issues.append(Issue("TS1396", f"{len(imp.divided)} compressed tensors NVFP4 weights divide by their "
                                      "global scale: each value is that division rounded once in float64"))
    return out, issues
