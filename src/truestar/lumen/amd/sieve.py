"""Sieve: the checks between Kiln's IR text and the arithmetic a code object really performs
(ROADMAP 06-06, the AMD ISA lint).

Three layers, each returning a list of `Finding` (an empty list is a pass):

* `check_ir`: the IR text asks for exactly the program's IEEE operations. No fast math flag, no
  ``!fpmath``, no ``llvm.fmuladd``, no approximate or target math intrinsic, no atomic, no
  ``fptrunc`` (its fold into a mixed precision fma needs no flag), and every function carries IEEE
  denormal handling and, where the target has it, the IEEE mode attribute.
* `check_isa`: the disassembly holds no instruction outside what the IR asked for. Rules come in
  three kinds per target family (`RULES`): ``deny`` (never acceptable: approximations, the non IEEE
  multiply add forms, mixed precision fma, dot products, matrix cores, atomics, mode register
  writes, narrowing conversions, round toward zero packing), ``permit`` (acceptable only when the
  IR holds the operation whose correctly rounded expansion uses it: an fma form needs an
  ``llvm.fma.f32`` call, or a division or square root expansion around it), and ``warn`` (reported,
  not failing: data parallel lane moves and packed float32 math, which round each lane like the
  scalar form).
* `check_descriptor`: the kernel descriptor's mode bits: round to nearest even, no denormal flush
  for f32 and for f16/f64, IEEE mode on targets that have the bit, no FP16 overflow clamp, and the
  wave size Kiln planned for.

Mnemonic sources: the AMD Instinct MI300 (CDNA3) ISA reference guide and the RDNA3 ISA reference
guide, and LLVM's AMDGPU assembler syntax pages (https://llvm.org/docs/AMDGPU/AMDGPUAsmGFX940.html,
AMDGPUAsmGFX11.html). VOPD dual issue pairs (``v_dual_a :: v_dual_b``, RDNA3) are split and each half
is checked as its single issue form.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .elfread import Descriptor
from .kiln import Target, target as _target


@dataclass(frozen=True)
class Finding:
    """One rule a text broke: the layer, the rule name, the offending text and, for the ISA layer,
    whether it fails (``severity`` "error") or only reports ("warn")."""
    layer: str
    rule: str
    text: str
    severity: str = "error"

    def __str__(self) -> str:
        return f"{self.layer}:{self.rule}:{self.severity}: {self.text}"


def errors(findings: Sequence[Finding]) -> List[Finding]:
    """The findings that fail a check."""
    return [f for f in findings if f.severity == "error"]


# ------------------------------------------------------------------ IR layer

_FMF = ("nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc", "fast")
_FLOAT_INSTR = re.compile(r"=\s*(fadd|fsub|fmul|fdiv|frem|fneg|fcmp|fptrunc|fpext|sitofp|uitofp|select|phi|call)\b(.*)")
_BANNED_CALLS = re.compile(
    r"@llvm\.(fmuladd|exp|exp2|exp10|log|log2|log10|sin|cos|tan|pow|powi|ldexp|frexp|"
    r"amdgcn\.(rcp|rsq|sqrt|exp2|log|sin|cos|fdiv\.fast|fmad\.ftz|fma\.legacy|fmul\.legacy|"
    r"cvt\.pkrtz|cvt\.pk|fdot|dot|mfma|smfmac|wmma|swmmac|ds\.fadd|global\.atomic\.f|flat\.atomic\.f|"
    r"s\.setreg|s\.denorm\.mode|s\.round\.mode|wave\.reduce))[.\w]*")
_ATOMIC = re.compile(r"\b(atomicrmw|cmpxchg)\b")
_FN_ATTR_BAD = re.compile(r'"(unsafe-fp-math|no-nans-fp-math|no-infs-fp-math|no-signed-zeros-fp-math|'
                          r'approx-func-fp-math|amdgpu-unsafe-fp-atomics)"="true"')


def ir_asks(ir: str) -> Set[str]:
    """The operations of the IR whose correct lowering may use float instructions beyond plain adds
    and multiplies: ``fma`` (an explicit llvm.fma.f32 call), ``fdiv``, ``sqrt``, and ``idiv`` (a 32 bit
    integer division or remainder by a value, which the backend expands exactly around a float
    reciprocal estimate)."""
    asks = set()
    if re.search(r"=\s*(sdiv|srem|udiv|urem) i32 \S+, %", ir):
        asks.add("idiv")
    # only flagless forms count: an fdiv with arcp or afn, or an afn sqrt, asks for an approximation
    if re.search(r"=\s*call float @llvm\.fma\.f32\(", ir):
        asks.add("fma")
    if re.search(r"=\s*fdiv float ", ir):
        asks.add("fdiv")
    if re.search(r"=\s*call float @llvm\.sqrt\.f32\(", ir):
        asks.add("sqrt")
    return asks


def check_ir(ir: str, gfx: str) -> List[Finding]:
    """The IR rules (module doc). ``gfx`` selects whether the IEEE mode attribute is required."""
    tgt = _target(gfx)
    out: List[Finding] = []
    for line in ir.splitlines():
        s = line.split(";", 1)[0]
        if not s.strip():
            continue
        m = _FLOAT_INSTR.search(s)
        if m:
            words = set(re.findall(r"[a-z]+", m.group(2).split("(")[0]))
            bad = sorted(words & set(_FMF))
            if bad:
                out.append(Finding("ir", "fast-math-flag", f"{' '.join(bad)} in: {s.strip()}"))
        if "!fpmath" in s:
            out.append(Finding("ir", "fpmath-metadata", s.strip()))
        for c in _BANNED_CALLS.finditer(s):
            if not s.lstrip().startswith("declare"):
                out.append(Finding("ir", "approximate-or-target-math", c.group(0)))
        if _ATOMIC.search(s):
            out.append(Finding("ir", "atomic", s.strip()))
        if re.search(r"=\s*fptrunc\b", s):
            out.append(Finding("ir", "fptrunc", s.strip()))
        for a in _FN_ATTR_BAD.finditer(s):
            out.append(Finding("ir", "unsafe-function-attribute", a.group(0)))
    kernels = re.findall(r"^define\b.*?#(\d+)", ir, re.M)
    for k in kernels:
        g = next((x for x in re.findall(rf"^attributes #{k} = \{{(.*)\}}", ir, re.M)), None)
        if g is None:
            out.append(Finding("ir", "missing-attributes", f"attribute group #{k}"))
            continue
        fpenv = re.search(r"denormal_fpenv\(([^)]*)\)", g)
        strings = dict(re.findall(r'"(denormal-fp-math(?:-f32)?)"="([^"]*)"', g))
        if fpenv:
            parts = [p.strip() for p in fpenv.group(1).split(",")]
            ok = parts[0] == "ieee|ieee" and all(p == "float: ieee|ieee" for p in parts[1:])
            if not ok:
                out.append(Finding("ir", "denormal-mode", f"denormal_fpenv({fpenv.group(1)})"))
        elif strings:
            if strings.get("denormal-fp-math") != "ieee,ieee" or strings.get("denormal-fp-math-f32", "ieee,ieee") != "ieee,ieee":
                out.append(Finding("ir", "denormal-mode", str(strings)))
        else:
            out.append(Finding("ir", "denormal-mode", f"attribute group #{k} does not pin IEEE denormals"))
        if tgt.ieee_bits and '"amdgpu-ieee"="true"' not in g:
            out.append(Finding("ir", "ieee-mode", f"attribute group #{k} lacks \"amdgpu-ieee\"=\"true\""))
    if not kernels:
        out.append(Finding("ir", "no-kernel", "no define"))
    return out


# ------------------------------------------------------------------ ISA layer

@dataclass(frozen=True)
class Rule:
    """One ISA rule: a name, a full match mnemonic pattern, its kind (deny, permit, warn) and, for a
    permit, the (IR operation, companion pattern) pairs that allow it."""
    name: str
    pattern: str            # a regular expression matched against the whole mnemonic
    kind: str               # deny | permit | warn
    # permit: (IR operation, companion) pairs; the instruction is acceptable when, for one pair, the IR
    # asks for the operation and (if the companion is not empty) some mnemonic of the same code object
    # fully matches the companion pattern, the mark of that operation's expansion
    allow: Tuple[Tuple[str, str], ...] = ()

    def matches(self, mnem: str) -> bool:
        """Whether the rule covers a mnemonic.

        Args:
            mnem: an instruction mnemonic (vector name, `_vector_name`).
        """
        return re.fullmatch(self.pattern, mnem) is not None

    def permitted(self, asks: Set[str], present: Set[str]) -> bool:
        """Whether a permit rule's instruction is acceptable in one code object.

        Args:
            asks: `ir_asks` of the IR.
            present: every mnemonic of the code object.
        """
        for op, companion in self.allow:
            if op in asks and (not companion or any(re.fullmatch(companion, m) for m in present)):
                return True
        return False


_DIV = r"v_div_fixup_f32(_e64)?"
_SQRT = r"v_(sqrt|rsq)_f32(_e32|_e64)?"
_IDIV = r"v_cvt_u32_f32(_e32|_e64)?"
_FMA_ALLOW = (("fma", ""), ("fdiv", _DIV), ("sqrt", _SQRT))


_COMMON: List[Rule] = [
    # multiply add forms that are not one IEEE fused operation, or flush denormals by design
    Rule("unfused-or-legacy-mad", r"v_(mad|mac)_(f32|legacy_f32|f16)(_e32|_e64|_dpp|_sdwa)?", "deny"),
    Rule("legacy-math", r"v_(fma|fmac|mul|max|min)_legacy_f32(_e32|_e64)?", "deny"),
    # hardware approximations
    Rule("approximate-transcendental", r"v_(exp|log|sin|cos)(_legacy)?_f(16|32)(_e32|_e64)?", "deny"),
    Rule("approximate-reciprocal", r"v_rcp_(iflag|legacy|clamp)_f(32|64)(_e32|_e64)?", "deny"),
    Rule("approximate-half-math", r"v_(rcp|rsq|sqrt)_f16(_e32|_e64)?|v_div_fixup_(legacy_)?f16(_e64)?", "deny"),
    Rule("approximate-double-math", r"v_(rcp|rsq|sqrt)_f64(_e32|_e64)?", "deny"),
    # mixed precision and matrix arithmetic Kiln never asks for
    # (the f32 result form too: it fuses an exact widening into a multiply the program wrote unfused)
    Rule("mixed-precision-fma", r"v_(fma|mad)_mix(lo|hi)?_(f16|bf16|f32)\w*", "deny"),
    Rule("dot-product", r"v_dot\d+\w*", "deny"),
    Rule("matrix-core", r"v_(mfma|smfmac|wmma|swmmac)\w*", "deny"),
    # atomics of any kind (global, flat, buffer, LDS): Kiln emits none, and a float atomic is unordered
    # (its sum depends on arrival order) whether it lowers to a native add, which flushes denormals on
    # global memory, or to a compare and swap loop, which is what IEEE denormals give
    Rule("atomic", r"(global|flat|buffer|scratch)_atomic_\w+|"
                   r"ds_(add|sub|rsub|inc|dec|min|max|and|or|xor|mskor|wrxchg|wrxchg2|wrxchg2st64|cmpst|cmpstore|"
                   r"condxchg32|pk_add|bvh_stack_push\d*)(_rtn)?_\w+|ds_(add|min|max)_(rtn_)?f(32|64)\w*", "deny"),
    # mode register writes
    Rule("mode-write", r"s_(denorm_mode|round_mode|setreg_b32|setreg_imm32_b32)", "deny"),
    # narrowing conversions: Kiln rounds float16 and bfloat16 stores in integer arithmetic
    Rule("narrowing-conversion", r"v_cvt_(f16_f32|pkrtz_f16_f32|pknorm_\w+|pk_(f16|bf16)_f32|bf16_f32|"
                                 r"f32_f64|sr_\w+|scalef32\w*|\w*(fp8|bf8|fp6|bf6|fp4)\w*)(_e32|_e64)?", "deny"),
    # permitted only inside the correctly rounded expansions of what the IR asked for
    Rule("fused-multiply-add", r"v_(fma|fmac|fmaak|fmamk)_f32(_e32|_e64|_dpp)?", "permit", _FMA_ALLOW),
    Rule("packed-fma", r"v_pk_fma_f32", "permit", _FMA_ALLOW),
    Rule("division-expansion", r"v_div_(scale|fmas|fixup)_f32(_e64)?", "permit", (("fdiv", ""),)),
    Rule("reciprocal-in-division", r"v_rcp_f32(_e32|_e64)?", "permit", (("fdiv", _DIV), ("idiv", _IDIV))),
    Rule("sqrt-in-expansion", r"v_sqrt_f32(_e32|_e64)?", "permit", (("sqrt", ""),)),
    Rule("rsq-in-sqrt-expansion", r"v_rsq_f32(_e32|_e64)?", "permit", (("sqrt", ""),)),
    Rule("frexp-ldexp-in-expansion", r"v_(ldexp|frexp_mant|frexp_exp_i32)_f32(_e32|_e64)?", "permit",
         (("fdiv", ""), ("sqrt", ""))),
    # reported only
    Rule("data-parallel-lane-move", r"\w+_dpp\w*|v_mov_b32_dpp", "warn"),
    Rule("packed-f32", r"v_pk_(add|mul)_f32", "warn"),
]

RULES: Dict[str, List[Rule]] = {"cdna3": _COMMON, "cdna4": _COMMON, "rdna3": _COMMON, "rdna4": _COMMON}

# A float instruction no rule names must be one of these single rounding IEEE forms, compares, exact
# conversions or moves; any other float mnemonic is an "unlisted-float-op" error, so a form the
# tables never considered fails closed instead of passing.
_FLOAT_OP = re.compile(r"^v_\w*(f16|bf16|f32|f64)")
_ALLOWED_FLOAT = re.compile(
    r"v_(add|sub|subrev|mul)_f32|v_(max|min|maximum|minimum)3?_f32|v_cmpx?_\w+_f(16|32|64)|"
    r"v_cvt_f32_[iu]32|v_cvt_[iu]32_f32|v_cvt_f32_f16|v_cvt_f32_bf16|v_cvt_f64_f32")
_SUFFIX = re.compile(r"(_e32|_e64|_sdwa|_dpp|_e64_dpp)$")

_INSN = re.compile(r"^\s+([a-z_][a-z0-9_]*)\b")


def mnemonics(disasm: str) -> List[str]:
    """The instruction mnemonics of llvm-objdump output, in order, with VOPD pairs split and the
    ``v_dual_`` prefix mapped to the single issue name."""
    out = []
    for line in disasm.splitlines():
        body = line.split("//", 1)[0]
        for half in body.split("::"):
            m = _INSN.match(half if half.startswith((" ", "\t")) else " " + half)
            if not m:
                continue
            mn = m.group(1)
            if mn.startswith("v_dual_"):
                mn = "v_" + mn[len("v_dual_"):]
            out.append(mn)
    return out


_SCALAR_FLOAT = re.compile(r"^s_\w*(f16|bf16|f32|f64)")


def _vector_name(m: str) -> str:
    """The vector ALU name of a scalar ALU float instruction (GFX12 and GFX11.5 have SALU float
    arithmetic, ``s_add_f32``, ``s_fmac_f32``, and VALU forms of SALU transcendentals,
    ``v_s_rcp_f32``): the same per value operation under the same mode register, so the vector rules
    apply. Other names are returned unchanged."""
    if m.startswith("v_s_"):
        return "v_" + m[4:]
    if _SCALAR_FLOAT.match(m):
        return "v_" + m[2:]
    return m


def _clamp_lines(disasm: str) -> List[str]:
    return [ln.split("//", 1)[0].strip() for ln in disasm.splitlines()
            if re.search(r"\bv_\w*f(16|32|64)\w*\b.*\bclamp\b", ln.split("//", 1)[0])]


def check_isa(disasm: str, gfx: str, asks: Set[str]) -> List[Finding]:
    """The ISA rules for one target. ``asks`` is `ir_asks` of the IR the code object came from."""
    tgt: Target = _target(gfx)
    rules = RULES[tgt.family]
    raw = mnemonics(disasm)
    mn = [_vector_name(m) for m in raw]
    present = set(mn)
    out: List[Finding] = []
    seen = set()
    for shown, m in zip(raw, mn):
        hit = False
        for r in rules:
            if not r.matches(m):
                continue
            hit = True
            key = (r.name, shown)
            if key in seen:
                break
            seen.add(key)
            if r.kind == "deny":
                out.append(Finding("isa", r.name, shown))
            elif r.kind == "warn":
                out.append(Finding("isa", r.name, shown, "warn"))
            elif not r.permitted(asks, present):
                why = " or ".join(f"{op}{' with ' + c if c else ''}" for op, c in r.allow)
                out.append(Finding("isa", r.name, f"{shown} needs {why}; IR asks {sorted(asks)}"))
            break
        if not hit and _FLOAT_OP.match(m) and not _ALLOWED_FLOAT.fullmatch(_SUFFIX.sub("", m)):
            if ("unlisted-float-op", shown) not in seen:
                seen.add(("unlisted-float-op", shown))
                out.append(Finding("isa", "unlisted-float-op", shown))
    for ln in _clamp_lines(disasm):
        out.append(Finding("isa", "clamp-modifier", ln))
    return out


# ------------------------------------------------------------------ kernel descriptor layer

def check_descriptor(d: Descriptor, gfx: str, kernel: str = "") -> List[Finding]:
    """The mode bits of one kernel descriptor (module doc)."""
    tgt = _target(gfx)
    out = []

    def need(name, got, want):
        if got != want:
            out.append(Finding("kd", name, f"{kernel}: {name} is {got}, Kiln needs {want}"))
    need("float_round_mode_32", d.round_mode_32, 0)
    need("float_round_mode_16_64", d.round_mode_16_64, 0)
    need("float_denorm_mode_32", d.denorm_mode_32, 3)
    need("float_denorm_mode_16_64", d.denorm_mode_16_64, 3)
    need("fp16_ovfl", d.fp16_ovfl, 0)
    if tgt.ieee_bits:
        need("ieee_mode", d.ieee_mode, 1)
    need("wave32", d.wave32, 1 if tgt.wave == 32 else 0)
    return out


def check_build(build, ir: Optional[str] = None) -> List[Finding]:
    """All three layers over one `toolchain.Build`."""
    ir = build.ir if ir is None else ir
    out = check_ir(ir, build.gfx)
    out += check_isa(build.disasm, build.gfx, ir_asks(ir))
    for k, d in sorted(build.descriptors.items()):
        out += check_descriptor(d, build.gfx, k)
    if not build.descriptors:
        out.append(Finding("kd", "no-kernel-descriptor", "the code object has no .kd symbol"))
    return out
