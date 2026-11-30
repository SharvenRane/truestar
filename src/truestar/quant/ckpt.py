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


def from_gptq(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor,
              g_idx: Optional[torch.Tensor] = None, *, bits: int = 4, group_size: int = 128,
              checkpoint_format: str = "gptq") -> Tuple[F.QuantWeight, List[Issue]]:
    """One GPTQ linear as `int4:gG:zp`. Act order (`g_idx` not k // G) becomes an input
    permutation that makes every group contiguous; each group must hold exactly G inputs."""
    if bits != 4:
        _refuse(f"GPTQ {bits} bit: only 4 bit checkpoints are imported")
    fmtname = (checkpoint_format or "gptq").lower()
    if fmtname not in ("gptq", "gptq_v2"):
        _refuse(f"GPTQ checkpoint_format {checkpoint_format!r}: known are gptq (v1) and gptq_v2")
    q = _unpack_rows(qweight)                                # [K, N]
    K, N = q.shape
    G = _group(group_size, K)
    z = _unpack_cols(qzeros)[:, :N]                          # [K/G, N] stored fields
    if z.shape[0] != K // G or scales.shape != (K // G, N):
        _refuse(f"GPTQ shapes do not agree: qweight gives K={K}, N={N}, group {G}; qzeros "
                f"{tuple(qzeros.shape)}, scales {tuple(scales.shape)}")
    issues: List[Issue] = []
    if fmtname == "gptq":
        wrapped = int((z == 15).sum())
        if wrapped:
            issues.append(Issue(CODE_ZERO_WRAP,
                                f"{wrapped} GPTQ v1 zero points are stored as 15, the 4 bit wrap of "
                                "0 - 1: Truestar reads them as 0 (the quantizer's zero); a runtime "
                                "that adds 1 without the wrap reads 16"))
        z = (z + 1) & 15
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
    meta = {"source": f"gptq:{fmtname}"}
    return _int4_weight(q, z, scales, G, perm, meta), issues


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


# ----------------------------------------------------------------------------- whole checkpoints


@dataclass
class Imported:
    """What `import_linears` found: one QuantWeight (and bias) per quantized linear, the keys it
    consumed, and the issues (TS465, TS466)."""

    weights: Dict[str, F.QuantWeight] = field(default_factory=dict)
    biases: Dict[str, torch.Tensor] = field(default_factory=dict)
    consumed: List[str] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)


def read_quant_config(folder: str) -> Dict:
    """`quantization_config` of a local Hugging Face folder's config.json ({} when absent)."""
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        return json.load(f).get("quantization_config") or {}


def import_linears(state_dict: Mapping[str, torch.Tensor],
                   quant_config: Optional[Mapping] = None) -> Imported:
    """Every quantized linear of a state dict, by module name."""
    cfg = dict(quant_config or {})
    method = str(cfg.get("quant_method", "")).lower()
    out = Imported()
    for p in sorted({k[: -len(".weight_packed")] for k in state_dict if k.endswith(".weight_packed")}):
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
        if not (k.endswith(".weight") and t.dtype in _FP8_DTYPES) or k[: -len(".weight")] in out.weights:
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
    for p in out.weights:
        b = state_dict.get(f"{p}.bias")
        if b is not None:
            out.biases[p] = b
            out.consumed.append(f"{p}.bias")
    return out


def load_into(model: nn.Module, state_dict: Mapping[str, torch.Tensor],
              quant_config: Optional[Mapping] = None, verify: bool = True) -> List[Issue]:
    """Replace each quantized nn.Linear of `model` by a QuantLinear on the imported weight (on
    the linear's device) and load every other tensor of the state dict. A shape that differs, a
    quantized tensor without a matching linear, or a model tensor the checkpoint lacks raises
    QuantImportError with every problem listed."""
    from .model import from_quant_weight
    imp = import_linears(state_dict, quant_config)
    problems = []
    for p, w in imp.weights.items():
        try:
            lin = model.get_submodule(p)
        except AttributeError:
            problems.append(f"{p}: no such module")
            continue
        if not isinstance(lin, nn.Linear) or (lin.out_features, lin.in_features) != w.shape:
            problems.append(f"{p}: checkpoint [N, K] = {list(w.shape)}, model has {lin}")
    if problems:
        _refuse("quantized tensors do not match the model: " + "; ".join(problems))
    for p, w in imp.weights.items():
        lin = model.get_submodule(p)
        dev = lin.weight.device
        q = from_quant_weight(w.to(dev), imp.biases.get(p), p, verify)
        parent, _, leaf = p.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, leaf, q)
    used = set(imp.consumed)
    rest = {k: v for k, v in state_dict.items() if k not in used}
    res = model.load_state_dict(rest, strict=False)
    quant = tuple(f"{p}." for p in imp.weights)
    missing = [k for k in res.missing_keys if not k.startswith(quant)]
    if missing or res.unexpected_keys:
        _refuse(f"checkpoint and model differ: missing {missing[:8]}, unexpected "
                f"{list(res.unexpected_keys)[:8]}")
    return imp.issues


def dequantize_state_dict(state_dict: Mapping[str, torch.Tensor],
                          quant_config: Optional[Mapping] = None,
                          dtype: torch.dtype = torch.float32) -> Tuple[Dict[str, torch.Tensor], List[Issue]]:
    """A plain state dict in which every quantized linear's tensors are replaced by `<name>.weight`
    in `dtype`, for loaders that take float weights (truestar.models.from_pretrained). Returns the
    issues, plus an info line per dtype with the count of values that `dtype` cannot hold exactly
    (int4 with float16 scales is exact in float32; FP8 with float32 block scales is not always)."""
    imp = import_linears(state_dict, quant_config)
    out = {k: v for k, v in state_dict.items() if k not in set(imp.consumed)}
    inexact = 0
    for p, w in imp.weights.items():
        d64 = w.dequantize()
        d = d64.to(dtype)
        inexact += int((d.to(F.F64) != d64).sum())
        out[f"{p}.weight"] = d
        if p in imp.biases:
            out[f"{p}.bias"] = imp.biases[p]
    issues = list(imp.issues)
    if inexact:
        issues.append(Issue("TS1396", f"{inexact} dequantized weight values are rounded to {dtype}"))
    return out, issues
