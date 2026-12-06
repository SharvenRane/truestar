"""The window lemma per matrix instruction: may the portable fp16 engine run on this unit?

Portable tensor cores (kernel/tcexact.py, docs/PORTABLE_TC.md) cut every float16, bfloat16 and TF32
operand into integer digits and sum their products exactly. Two engines do that sum. The int8 engine
is integer arithmetic and needs nothing from the hardware. The fp16 engine feeds the digits to the
float matrix unit with a float32 accumulator that starts at C = 1.5 * 2**23; it is exact only if no
stage of the unit drops an integer bit (TC_FRAC_BITS_MIN, docs/PROOFS.md T1). On NVIDIA that was
proven from the published and measured tensor core model. On AMD every block runs on the int8 engine
because no AMD matrix unit had a model in Truestar.

This module decides, per AMD matrix instruction and for a route's operand constraints, whether the
published model of that instruction satisfies the window lemma:

* ``window_lemma(arch, instruction, route)``: the model only. A named list of conditions, each with
  the published parameter it rests on; the verdict is ``exact`` or a refusal with a code.
* ``decide(arch, instruction, route, records)``: the lemma AND a probe record from the device that
  confirms the model (kernel/tcprobe.py writes and checks records). Refusals: TS1334 (no published
  model encoded: RDNA3, CDNA4, unknown archs; names the record a device run would provide), TS1335
  (model exact, record missing), TS1336 (a named condition fails), TS1337 (the lemma would need a
  property the publication does not state), TS1338 (a record contradicts the model, or is not
  acceptable).
* ``route_engine(arch)``: the engine the AMD route uses. ``"int8"`` unless the owner switch
  ``ENABLE_MODELLED_AMD_WINDOW`` is on AND every instruction the route can emit on that arch is
  decided exact with a matching record. The switch is off and no record exists, so today every AMD
  block stays on the int8 engine and no generated kernel changes.

The CDNA3 rule (gfx942: MI300A, MI300X) is the data of ``devsim.tensorcore.GENERATIONS["cdna3"]``,
from Khattak, Mikaitis and Graziani (arXiv 2609.14845, section 4.3, Algorithm 1, Table 3) and Xie et
al. (arXiv 2511.10909, Table III, Algorithm 10). Its Lean form is
proofs/lean/TruestarProofs/TCWindowLate.lean, instantiated at the same constants.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..devsim import tensorcore as tc
from . import tcexact as X

# Owner switch. Off: the AMD route never leaves the int8 engine, whatever the records say.
ENABLE_MODELLED_AMD_WINDOW = False
CODES = ("TS1334", "TS1335", "TS1336", "TS1337", "TS1338")
RECORDS_PATH = Path(__file__).with_name("tcprobe_records.json")

LEEDS = "Khattak, Mikaitis, Graziani, arXiv 2609.14845 v2"
MMASIM = "Xie et al., arXiv 2511.10909 v3"


class WindowRefusal(ValueError):
    """A refusal of the window lemma or of the route (TS1334 to TS1338)."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"{code}: {msg}")
        self.code = code


# ----------------------------------------------------------------------------- instructions


@dataclass(frozen=True)
class Instruction:
    """One matrix instruction. ``gen`` names the devsim generation whose published rule models it
    (None: no public bit level model)."""
    arch: str
    family: str
    name: str
    fmt: str
    k: int
    gen: Optional[str]
    source: str = ""


def canon(name: str) -> str:
    """Canonical mnemonic: lower case, ``_`` before the operand type (LLVM spells gfx90a's
    ``v_mfma_f32_16x16x16f16`` and gfx942's ``v_mfma_f32_16x16x16_f16``), no ``_1k`` suffix."""
    n = name.strip().lower().replace("_1k", "")
    return re.sub(r"(\d)(bf16|f16)$", r"\1_\2", n)


_CDNA3_SRC = f"{LEEDS} 4.3.1, 4.3.2 (sizes as CDNA1 4.1.2 and CDNA2 4.2.2); {MMASIM} Table III"


def _cdna3() -> List[Instruction]:
    out = []
    for fmt, t in (("fp16", "f16"), ("bf16", "bf16")):
        for shape, k in (("32x32x8", 8), ("16x16x16", 16), ("32x32x4_2b", 4), ("16x16x4_4b", 4),
                         ("4x4x4_16b", 4)):
            out.append(Instruction("gfx942", "cdna3", f"v_mfma_f32_{shape}_{t}", fmt, k, "cdna3", _CDNA3_SRC))
    return out


def _unmodelled(arch: str, family: str, names: Sequence[Tuple[str, str, int]]) -> List[Instruction]:
    return [Instruction(arch, family, n, fmt, k, None, "no public bit level model") for n, fmt, k in names]


_WMMA = (("v_wmma_f32_16x16x16_f16", "fp16", 16), ("v_wmma_f32_16x16x16_bf16", "bf16", 16))
_CDNA4 = (("v_mfma_f32_16x16x32_f16", "fp16", 32), ("v_mfma_f32_32x32x16_f16", "fp16", 16),
          ("v_mfma_f32_16x16x32_bf16", "bf16", 32), ("v_mfma_f32_32x32x16_bf16", "bf16", 16),
          ("v_mfma_f32_16x16x16_f16", "fp16", 16), ("v_mfma_f32_32x32x8_f16", "fp16", 8),
          ("v_mfma_f32_16x16x16_bf16", "bf16", 16), ("v_mfma_f32_32x32x8_bf16", "bf16", 8))

def _table(rows: Sequence[Instruction]) -> Dict[str, Dict[str, Instruction]]:
    """Group the instructions by arch, each arch once (a plain dict build, no repeated keys)."""
    archs = sorted({i.arch for i in rows})
    return {a: {canon(i.name): i for i in rows if i.arch == a} for a in archs}


INSTRUCTIONS: Dict[str, Dict[str, Instruction]] = _table(
    _cdna3()
    + _unmodelled("gfx950", "cdna4", _CDNA4)
    + [x for a in ("gfx1100", "gfx1101", "gfx1102", "gfx1103") for x in _unmodelled(a, "rdna3", _WMMA)]
    + [x for a in ("gfx1150", "gfx1151") for x in _unmodelled(a, "rdna3.5", _WMMA)]
    + [x for a in ("gfx1200", "gfx1201") for x in _unmodelled(a, "rdna4", _WMMA)])

# The float16 instructions a portable fp16 engine block can compile to on each arch (Triton's AMD
# backend, docs/ROCM.md: matrix_instr_nonkdim=16 on MFMA targets, 16 x 16 WMMA on RDNA3). The route
# needs a confirming record for every one of them; the probe records what the compiler emitted.
ROUTE_INSTRUCTIONS: Dict[str, Tuple[str, ...]] = {
    "gfx942": ("v_mfma_f32_16x16x16_f16", "v_mfma_f32_32x32x8_f16"),
    "gfx950": ("v_mfma_f32_16x16x32_f16", "v_mfma_f32_16x16x16_f16"),
    **{a: ("v_wmma_f32_16x16x16_f16",) for a in ("gfx1100", "gfx1101", "gfx1102", "gfx1103",
                                                 "gfx1150", "gfx1151", "gfx1200", "gfx1201")},
}

# What the publications do not state about the CDNA3 FP16 and BF16 rule. A route whose lemma needs
# one of these is refused (TS1337); the probe measures the first two.
UNKNOWN: Dict[str, Dict[str, str]] = {
    "cdna3": {
        "zero_result_sign": "the sign of a zero result (an exact cancellation, or a sum cut to zero) is "
                            "not stated in either paper; the simulator gives +0",
        "zero_product_exponent": f"MMA-Sim's Algorithm 10 takes the largest exponent over all products and does "
                                 f"not say what a zero reads; {LEEDS} 4.3.2 item 3 says a zero product imposes "
                                 f"no exponent, which the simulator follows",
        "special_values": "inf and NaN inputs beyond product overflow (Leeds 4.3.2) are not modelled; IEEE float64",
        "instruction_schedule": "which MFMA a compiler emits and how it splits K is not part of the rule; the "
                                "probe records the instructions it saw",
    },
}


def lookup(arch: str, instruction: str) -> Optional[Instruction]:
    """The table entry of one instruction on one arch (any LLVM spelling), or None."""
    return INSTRUCTIONS.get(arch.split(":")[0].lower(), {}).get(canon(instruction))


def rule_unit(ins: Instruction) -> tc.MatrixUnit:
    """The published unit of one instruction: the generation's data path with group min(K, L)
    (MMA-Sim Algorithm 5: an instruction of K < L products is one fused step of K)."""
    u = tc.GENERATIONS[ins.gen][ins.fmt]
    return replace(u, group=min(ins.k, u.group), name=f"{ins.arch}:{canon(ins.name)}")


def rule_digest(ins: Instruction) -> str:
    """sha256 of the rule a record confirms: arch, instruction, K and every unit parameter. A
    changed rule invalidates every record made for the old one."""
    body = {"arch": ins.arch, "instruction": canon(ins.name), "fmt": ins.fmt, "k": ins.k,
            "unit": asdict(rule_unit(ins)) if ins.gen else None}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def record_name(arch: str, instruction: str) -> str:
    """File name of the probe record for one instruction on one arch."""
    return f"{arch.split(':')[0].lower()}-{canon(instruction)}.json"


# ----------------------------------------------------------------------------- the route's constraints


@dataclass(frozen=True)
class Route:
    """What a route guarantees about the values one matrix instruction sees.

    ``digit_max``: every operand is an integer of magnitude at most this. ``acc_lo``, ``acc_hi``:
    every accumulator value the chain passes through (start included) is an integer in
    ``[acc_lo, acc_hi)``."""
    name: str
    fmt: str
    digit_max: int
    acc_lo: int
    acc_hi: int


def portable_fp16_engine(fmt: str = "fp16") -> Route:
    """The fp16 engine of tcexact: digits up to TOP_MAX, chains from C = 1.5 * 2**23 whose partial
    sums stay within the block bound W of a MAX_KB block (T3: 2,605,056)."""
    w = max(X.weight_bounds(X.MAX_KB))
    c = int(X._RN)
    return Route(f"tcexact {fmt} engine", fmt, X.TOP_MAX, c - w, c + w + 1)


# ----------------------------------------------------------------------------- the lemma


@dataclass
class Condition:
    """One condition of the window lemma, whether it holds, and the published parameter it uses."""
    name: str
    holds: bool
    detail: str
    source: str = ""


@dataclass
class Verdict:
    """The answer for one instruction: exact, or refused with a code and a reason that names the
    failed condition or the missing record."""
    arch: str
    instruction: str
    exact: bool
    code: Optional[str]
    reason: str
    conditions: List[Condition] = field(default_factory=list)
    record: str = ""

    def as_dict(self) -> Dict:
        """JSON form, with ``verdict`` "exact" or "refuse"."""
        d = asdict(self)
        d["verdict"] = "exact" if self.exact else "refuse"
        return d

    def raise_if_refused(self) -> None:
        """Raise WindowRefusal with the verdict's code unless it is exact."""
        if not self.exact:
            raise WindowRefusal(self.code or "TS1334", self.reason)


def _bits(n: int) -> int:
    """floor(log2 n) for n >= 1."""
    return n.bit_length() - 1


def conditions(unit: tc.MatrixUnit, route: Route) -> Tuple[List[Condition], List[str]]:
    """The window lemma's conditions for ``unit`` under ``route``, and the unknown properties the
    lemma would need (none when every value is a nonzero integer below 2**24)."""
    fmt = tc.FORMATS[route.fmt]
    ep = 2 * _bits(route.digit_max)               # exponent a unit reads for a digit product, at most
    ec_lo, ec_hi = _bits(max(route.acc_lo, 1)), _bits(route.acc_hi - 1)
    lead = ec_hi                                   # the normalized sum is an accumulator value
    out = [
        Condition("operands_representable", route.digit_max < 2 ** (fmt.man + 1),
                  f"integers up to {route.digit_max} are {route.fmt} values ({fmt.man + 1} significand bits)"),
        Condition("accumulator_window", 1 <= route.acc_lo and route.acc_hi <= 2 ** 24,
                  f"every accumulator value is an integer in [{route.acc_lo}, {route.acc_hi}) inside "
                  f"[1, 2**24): float32 holds it and it is never zero", "tcexact T3 bound"),
        Condition("shared_window_constant", unit.frac_bits >= X.TC_FRAC_BITS_MIN,
                  f"product window {unit.frac_bits} >= TC_FRAC_BITS_MIN = {X.TC_FRAC_BITS_MIN}",
                  "docs/PROOFS.md T1"),
        Condition("final_rounding_keeps_integers", unit.acc == "fp32" and unit.final in ("rz", "rne"),
                  f"the final rounding ({unit.final} to {unit.acc}) returns every integer below 2**24"),
    ]
    if unit.c_stage == "fused":
        top = max(ep, ec_hi, unit.floor_exp if unit.floor_exp is not None else ep)
        out.append(Condition("aligned_grid", top - unit.frac_bits <= 0,
                             f"one grid for products and c: 2**({top} - {unit.frac_bits}) <= 1", "T1"))
    elif unit.c_stage == "late_rd":
        out += [
            Condition("product_grid", ep - unit.frac_bits <= 0,
                      f"products (exponent <= {ep}) cut toward zero on 2**(e_dot - {unit.frac_bits}) <= "
                      f"2**{ep - unit.frac_bits}: integers kept", f"{LEEDS} Alg. 1 line 4"),
            Condition("c_on_product_grid", ep < ec_lo or ep - unit.frac_bits <= 0,
                      "c never joins the products' grid (e_dot < e_c always)" if ep < ec_lo else
                      f"c rounded down on 2**(e_dot - {unit.frac_bits}): integers kept", f"{LEEDS} Alg. 1 line 7"),
            Condition("c_own_grid", ec_hi - unit.frac_bits <= 0,
                      f"c on 2**(e_c - {unit.frac_bits}) <= 2**{ec_hi - unit.frac_bits}", f"{MMASIM} Alg. 10 line 17"),
            Condition("product_sum_on_c_grid", ec_hi - unit.dot_frac_bits <= 0,
                      f"product sum rounded down on 2**(e_c - {unit.dot_frac_bits}) <= 2**{ec_hi - unit.dot_frac_bits}",
                      f"{LEEDS} Alg. 1 line 10; {MMASIM} Alg. 10 line 16"),
            Condition("normalized_grid", max(lead, unit.norm_min_exp) - unit.norm_frac_bits <= 0,
                      f"normalized sum (leading exponent <= {lead}) rounded down to {unit.norm_frac_bits} "
                      f"fraction bits: 2**{max(lead, unit.norm_min_exp) - unit.norm_frac_bits}",
                      f"{LEEDS} Alg. 1 line 13; {MMASIM} Alg. 10 line 18"),
            Condition("no_product_overflow", unit.product_inf_exp is None or ep + 2 < unit.product_inf_exp,
                      f"digit products below 2**{ep + 2}", f"{LEEDS} 4.3.2"),
        ]
    else:
        out.append(Condition("known_stage", False, f"no lemma for c_stage {unit.c_stage!r}"))
    needs = [] if route.acc_lo >= 1 else ["zero_result_sign"]
    return out, needs


def window_lemma(arch: str, instruction: str, route: Optional[Route] = None) -> Verdict:
    """The model part of the decision: exact, or refused with TS1334 (no model), TS1336 (a named
    condition fails) or TS1337 (an unknown property is needed)."""
    route = route or portable_fp16_engine()
    a = arch.split(":")[0].lower()
    rec = record_name(a, instruction)
    ins = lookup(a, instruction)
    if ins is None or ins.gen is None:
        what = (f"{a} ({ins.family}) {canon(instruction)} has no public bit level model" if ins else
                f"no matrix unit rule is encoded for {canon(instruction)} on {a}")
        return Verdict(a, canon(instruction), False, "TS1334",
                       f"{what}, so the {route.name}'s exactness cannot be decided; probe record {rec} "
                       f"is missing (scripts/tc_probe_amd.py run) and a published model would be needed too; "
                       f"the blocks stay on the int8 engine", record=rec)
    if ins.fmt != route.fmt:
        return Verdict(a, ins.name, False, "TS1336",
                       f"{ins.name} takes {ins.fmt} operands, the route feeds {route.fmt}", record=rec)
    conds, needs = conditions(rule_unit(ins), route)
    unknown = [n for n in needs if n in UNKNOWN.get(ins.gen, {})]
    if unknown:
        return Verdict(a, ins.name, False, "TS1337",
                       f"the lemma for {route.name} on {ins.name} needs {', '.join(unknown)}, which the "
                       f"publications do not state: {UNKNOWN[ins.gen][unknown[0]]}", conds, rec)
    bad = [c for c in conds if not c.holds]
    if bad:
        return Verdict(a, ins.name, False, "TS1336",
                       f"{ins.name}: condition {bad[0].name} fails ({bad[0].detail})", conds, rec)
    return Verdict(a, ins.name, True, None,
                   f"{ins.name}: every stage keeps the integers of the {route.name} ({ins.source})", conds, rec)


def load_records(path: Optional[Path] = None) -> List[Dict]:
    """The reviewed probe records (src/truestar/kernel/tcprobe_records.json)."""
    p = Path(path) if path else RECORDS_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema") != "truestar.tcprobe-records/1" or not isinstance(data.get("records"), list):
        raise WindowRefusal("TS1338", f"{p} is not a probe record registry")
    return data["records"]


def decide(arch: str, instruction: str, route: Optional[Route] = None,
           records: Optional[Sequence[Dict]] = None) -> Verdict:
    """The lemma AND a matching probe record: exact, or a refusal naming what is missing."""
    from . import tcprobe
    v = window_lemma(arch, instruction, route)
    if not v.exact:
        return v
    ins = lookup(arch.split(":")[0], instruction)
    recs = load_records() if records is None else list(records)
    mine = [r for r in recs if isinstance(r, dict) and r.get("arch") == ins.arch
            and canon(str(r.get("instruction", ""))) == canon(ins.name)]
    if not mine:
        v.exact, v.code = False, "TS1335"
        v.reason = (f"the published model of {ins.name} satisfies the window lemma, but probe record "
                    f"{v.record} from a {ins.arch} device is missing (scripts/tc_probe_amd.py run); "
                    f"the blocks stay on the int8 engine")
        return v
    problems = []
    for r in mine:
        bad = tcprobe.record_problems(r, ins)
        if not bad:
            v.reason += f"; confirmed by probe record {r.get('digest', '')[:16]}"
            return v
        problems.append(bad)
    v.exact, v.code = False, "TS1338"
    v.reason = f"probe record {v.record} does not confirm {ins.name}: {'; '.join(problems[0])}"
    return v


def route_engine(arch: str, records: Optional[Sequence[Dict]] = None) -> Tuple[str, List[Verdict]]:
    """The engine of the AMD portable tensor core route on ``arch``: ``"fp16"`` only when the owner
    switch is on and every instruction the route can emit there is decided exact with a record;
    else ``"int8"`` (the default, which is not a fallback: the int8 engine gives the same bits)."""
    a = arch.split(":")[0].lower()
    names = ROUTE_INSTRUCTIONS.get(a, ())
    verdicts = [decide(a, n, records=records) for n in names] if names else [window_lemma(a, "unknown")]
    if ENABLE_MODELLED_AMD_WINDOW and verdicts and all(v.exact for v in verdicts):
        return "fp16", verdicts
    return "int8", verdicts


def fp16_engine_allowed(arch: Optional[str]) -> bool:
    """True only when the AMD route may run every block on the fp16 engine (``route_engine``). With
    the owner switch off this returns False before reading anything."""
    if not ENABLE_MODELLED_AMD_WINDOW or not arch:
        return False
    return route_engine(arch)[0] == "fp16"
