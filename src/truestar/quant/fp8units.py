"""FP8 matrix unit admission (ROADMAP decision D6): narrow FP8 units are refused, never approximated.

Vendor FP8 matrix units differ in how much of a group of products they keep before it reaches the
float32 accumulator (docs/TENSOR_CORE_MODELS.md, section 3). Ada's QMMA path (sm_89) and Hopper's
wgmma path (sm_90) keep 13 fraction bits; Blackwell (sm_100 tcgen05, sm_120 QMMA) keeps 25. A 13
bit unit's error is about 2^12 times what the float32 accumulation bound of truestar.quant.verify
allows per group, so its result is neither exact nor inside the bound Truestar promises. Decision D6
chose refusal over a tolerance lane: Truestar does not admit such a unit, and the probe record of
the unit is the reason the refusal gives.

Admission per GPU generation (``record_for``):

| capability | unit | fraction bits | status | admitted | Truestar's own FP8 kernels |
|---|---|---|---|---|---|
| sm_89 | Ada QMMA | 13 | contradicted (L4 probe) | no, TS1891 | operands widened exactly to float16 |
| sm_90 | Hopper wgmma | 13 | published | no, TS1891 | ``max_num_imprecise_acc=0`` keeps Triton off wgmma |
| sm_100 | B200 tcgen05 | 25 | published | yes | native FP8 dot |
| sm_120 | RTX 50, RTX PRO 6000 | 25 | validated | yes | native FP8 dot |
| any other, or a ROCm GPU | none recorded | unknown | no record | no, TS1892 | operands widened exactly to float16 |

Truestar's own Triton kernels (truestar.quant.kernels) never need the refused unit: they take the
route in the last column, which gives float32 accumulation of exact products, and every first call
is still checked against float64. A path that hands the GEMM to a vendor library that picks the
unit itself (``torch._scaled_mm``, the cuBLASLt arm of truestar.lpgemm) has no such route and is
refused before it runs: TS1891 on a 13 bit unit, TS1892 where no probe record covers the GPU.

The unit parameters come from truestar.devsim.tensorcore and the status from
truestar.arithprofile.unit_status, so this table cannot drift from the unit models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from ..codes import CodedError

CODE_NARROW = "TS1891"
CODE_NO_RECORD = "TS1892"

# A unit is admitted when its alignment grid keeps at least a float32 significand (24 bits) below
# the group's largest exponent, and no Truestar measurement contradicts its model.
MIN_FRAC_BITS = 24

NATIVE, WIDEN_F16, COMPILER_F16 = "native", "widen_f16", "compiler_f16"

# capability -> (devsim generation, instruction path, GPUs, Truestar's own kernel route when refused,
# probe record)
_KNOWN = {
    (8, 9): ("ada", "mma.sync e4m3 (QMMA)", "Ada: L4, L40S, RTX 40 series", WIDEN_F16,
             "probe record: Truestar's L4 run (docs/data/tensor_core_l4.jsonl, TENSOR_CORE_MODELS.md "
             "section 4.5) found no exact model; the best fit is the paper's 13 fraction bit unit in "
             "groups of 16 (52,880 of 65,536 E4M3 dot products); on an L40S (12-06) Triton's native "
             "FP8 dot missed the float32 accumulation bound 10 times at K 512"),
    (9, 0): ("h100", "wgmma e4m3 (QGMMA)", "Hopper: H100, H200", COMPILER_F16,
             "probe record: the published H100 measurement (TENSOR_CORE_MODELS.md section 3, profile "
             "sim:h100-fp8): groups of 32 products with 13 fraction bits, truncated; on an H100 a "
             "float8 dot left on wgmma missed the float32 accumulation bound 3 to 6 times"),
    (10, 0): ("b200", "tcgen05 e4m3 (UTCQMMA)", "Blackwell data center: B200", NATIVE,
              "probe record: the published B200 measurement (profile sim:b200-fp8): groups of 32 "
              "with 25 fraction bits"),
    (12, 0): ("sm120", "mma.sync e4m3 (QMMA)", "Blackwell: RTX 50 series, RTX PRO 6000", NATIVE,
              "probe record: Truestar's RTX 5070 Ti run (TENSOR_CORE_MODELS.md section 4): groups of "
              "32 with 25 fraction bits, bit for bit on 10^6 dot products per format"),
}


class FP8UnitRefused(CodedError, RuntimeError):
    """An FP8 GEMM would run on a matrix unit Truestar does not admit (TS1891 or TS1892).

    Args:
        code: "TS1891" (13 bit unit) or "TS1892" (no probe record).
        message: what was refused and the probe record behind it.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True)
class FP8UnitRecord:
    """The admission verdict for one GPU's FP8 matrix unit.

    Args:
        capability: the CUDA capability, or None for a GPU no record covers.
        gpus: which GPUs the capability names.
        unit: the devsim unit model ("ada:e4m3"), or "" when none is recorded.
        path: the instruction path the unit is reached through.
        frac_bits: fraction bits of the unit's alignment grid, None when unknown.
        status: "validated", "published", "contradicted" or "no record".
        evidence: the probe record, quoted in a refusal.
        admitted: True when Truestar lets a vendor library run FP8 GEMMs on the unit.
        code: None when admitted, else "TS1891" or "TS1892".
        route: how truestar.quant.kernels run a float8 dot here: "native", "widen_f16" or
            "compiler_f16".
    """

    capability: Optional[Tuple[int, int]]
    gpus: str
    unit: str
    path: str
    frac_bits: Optional[int]
    status: str
    evidence: str
    admitted: bool
    code: Optional[str]
    route: str

    def as_dict(self) -> dict:
        """The record as a plain dict (for reports)."""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def record_for(capability: Optional[Tuple[int, int]], hip: bool = False) -> FP8UnitRecord:
    """The admission record of the FP8 unit of a GPU of CUDA capability ``capability``.

    Args:
        capability: (major, minor) as torch.cuda.get_device_capability gives it.
        hip: True on a ROCm build, where the capability numbers name AMD architectures and no NVIDIA
            record applies.
    Returns:
        the FP8UnitRecord.
    Example:
        from truestar.quant.fp8units import record_for

        assert record_for((9, 0)).code == "TS1891" and record_for((9, 0)).frac_bits == 13
        assert record_for((12, 0)).admitted
        assert record_for((12, 1)).code == "TS1892"
    """
    cap = tuple(capability) if capability is not None else None
    if hip or cap not in _KNOWN:
        return FP8UnitRecord(cap, "ROCm GPU" if hip else "not recorded", "", "unknown", None, "no record",
                             "no probe record covers this GPU's FP8 matrix unit", False, CODE_NO_RECORD,
                             WIDEN_F16)
    from ..arithprofile import CONTRADICTED, unit_status
    from ..devsim.tensorcore import unit_for

    gen, path, gpus, route, evidence = _KNOWN[cap]
    u = unit_for(gen, "e4m3")
    status = unit_status(gen, "e4m3")[0]
    ok = u.frac_bits >= MIN_FRAC_BITS and status != CONTRADICTED
    return FP8UnitRecord(cap, gpus, f"{gen}:e4m3", path, u.frac_bits, status, evidence, ok,
                         None if ok else CODE_NARROW, NATIVE if ok else route)


def _capability(device) -> Optional[Tuple[Tuple[int, int], bool]]:
    """(capability, is ROCm) of a CUDA device, None for any other device (a test hook)."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    return tuple(torch.cuda.get_device_capability(dev)), torch.version.hip is not None


def kernel_route(device) -> str:
    """How truestar.quant.kernels run a float8 dot on ``device``: "native", "widen_f16" or
    "compiler_f16" (see the module table)."""
    got = _capability(device)
    if got is None:
        return NATIVE
    return record_for(*got).route


def require_admitted(device, what: str) -> Optional[FP8UnitRecord]:
    """Refuse an FP8 GEMM that a vendor library would run on ``device``'s FP8 unit unless the unit
    is admitted. Call it before the library is called. A device that is not a CUDA GPU has no FP8
    matrix unit and returns None.

    Args:
        device: the device of the operands.
        what: the GEMM, named in the message.
    Returns:
        the admitted unit's record, or None off CUDA.
    Raises:
        FP8UnitRefused: TS1891 on a 13 bit unit, TS1892 where no probe record covers the GPU.
    """
    got = _capability(device)
    if got is None:
        return None
    rec = record_for(*got)
    if rec.admitted:
        return rec
    cap = "sm_%d%d" % rec.capability if rec.capability else "this GPU"
    if rec.code == CODE_NARROW:
        msg = (f"{what}: refused on {cap} ({rec.gpus}). Its FP8 matrix unit ({rec.path}, model {rec.unit}) "
               f"keeps {rec.frac_bits} fraction bits per group of products, so the result is neither exact "
               f"nor inside the float32 accumulation bound; Truestar does not serve it in a tolerance lane "
               f"(decision D6). {rec.evidence}.")
    else:
        msg = (f"{what}: refused on {cap}{' (ROCm)' if got[1] else ''}: {rec.evidence}, so Truestar cannot "
               f"say the vendor library's FP8 result is exact or bounded (decision D6).")
    code = CODE_NARROW if rec.code == CODE_NARROW else CODE_NO_RECORD
    raise FP8UnitRefused(code, msg)
