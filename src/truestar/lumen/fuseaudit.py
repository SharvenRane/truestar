"""Fused multiply add audit of assembled Lumen kernels (roadmap 05-35).

Lumen writes every float add, sub and mul with ``.rn`` and assembles with ``--fmad=false``, so
the assembler may not contract a multiply into a following add. That promise was broken once
already: ptxas 12.8.93 to 13.0.88 contracted packed float32 multiplies into packed adds in spite of
both (fpstrict.py has the measurement). This module checks the promise on the machine code itself.
It disassembles the cubin, counts the fused multiply adds in it, and holds that count to the fused
multiply adds the PTX spelled.

Counting, per kind:

* ``f32``: lanes. A PTX ``fma``/``mad`` on ``.f32`` is 1, on ``.f32x2`` is 2; a SASS ``FFMA`` is 1,
  ``FFMA2`` is 2 (ptxas may pack two scalar fmas into one FFMA2 or split one packed fma in two, and
  lanes do not change either way).
* ``f16``: instructions. A PTX ``fma`` on ``.f16``, ``.f16x2``, ``.bf16`` or ``.bf16x2`` is 1; a
  SASS ``HFMA2`` is 1 (one HFMA2 serves a scalar or a pair, so lanes are not visible).
* ``f64``: a PTX ``fma``/``mad`` on ``.f64`` is 1; a SASS ``DFMA`` is 1.

A SASS fused instruction whose two multiplicands are both the zero register is the assembler's way
to write a constant into a register (``HFMA2.MMA R2, -RZ, RZ, 1.5, 0``) and is not counted.

Some PTX operations are expanded by ptxas into fused multiply add sequences of their own: the IEEE
division, reciprocal and square root (``div.rn``, ``div.full``, ``rcp.rn``, ``sqrt.rn``, ``rsqrt``
without ``.approx.ftz``) and the transcendental approximations without ``.ftz``. A kind with such an
operation is ``uncounted``: its SASS count has a source the PTX text does not show. A PTX loop (a
branch back to an earlier label) also makes a counted kind's upper bound unknown, since ptxas may
unroll it; there only the zero rule holds.

Verdict per kind, in this order:

* ``unexplained``: the PTX has no fused op of the kind and no expanding op of it, and the SASS has
  one or more (with or without loops: nothing in the text can produce them); or the PTX is
  straight line, has no expanding op of the kind, and the SASS count is above the PTX count.
* for a looping kernel that spells f32 or f64 fused ops: the split copy (every ``fma.rn`` written
  as ``mul.rn`` plus ``add.rn``, ``split_fused``) is assembled with the same flags; under ``.rn``
  and ``--fmad=false`` it must hold none of that kind, so one there is ``unexplained`` and none is
  ``ok``. Without a way to reassemble, the kind is ``uncounted``.
* ``uncounted``: an expanding op of the kind is present, or the PTX loops and spells fused ops of
  the kind (f16 kinds, or no reassembly).
* ``ok``: otherwise.

``unexplained`` is refused by ``check`` (TS1605, the assembler step), so a kernel whose machine
code contracts what its PTX kept apart never runs. Nothing here loosens a check: a kind that cannot
be counted is reported, never passed as counted.

The disassembler is ``nvdisasm`` (or ``cuobjdump -sass``): the one next to the pinned ptxas
(Triton ships both; TRUESTAR_PTXAS moves that folder too), then CUDA_HOME, CUDA_PATH,
/usr/local/cuda and PATH. Without one the audit reports ``no disassembler`` and refuses nothing.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

KINDS = ("f32", "f16", "f64")

_PTX_FUSED = re.compile(r"^\s*(?:@!?%\w+\s+)?(?:fma|mad)(?:\.\w+)*?\.(f32x2|f32|f16x2|f16|bf16x2|bf16|f64)\s")
_PTX_EXPAND = re.compile(r"^\s*(?:@!?%\w+\s+)?(div|rcp|sqrt|rsqrt|ex2|lg2|sin|cos|tanh)((?:\.\w+)*?)\.(f32|f64|f16|bf16)\s")
_PTX_LABEL = re.compile(r"^\s*([$%\w.]+):")
_PTX_BRA = re.compile(r"^\s*(?:@!?%\w+\s+)?bra(?:\.uni)?\s+([$%\w.]+)\s*;")
_SASS_LINE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P[T\d]+\s+)?([A-Z][A-Z0-9_]*)((?:\.[A-Z0-9_]+)*)\s+([^;]*);")

_PTX_LANES = {"f32": ("f32", 1), "f32x2": ("f32", 2), "f16": ("f16", 1), "f16x2": ("f16", 1),
              "bf16": ("f16", 1), "bf16x2": ("f16", 1), "f64": ("f64", 1)}
_SASS_LANES = {"FFMA": ("f32", 1), "FFMA2": ("f32", 2), "HFMA2": ("f16", 1), "DFMA": ("f64", 1)}


def _strip_comments(ptx: str) -> List[str]:
    text = re.sub(r"/\*.*?\*/", " ", ptx, flags=re.S)
    return [ln.split("//", 1)[0] for ln in text.split("\n")]


def ptx_census(ptx: str) -> Dict:
    """Counts of the PTX text: ``fused`` (per kind, lanes or instructions as above), ``expand``
    (the kinds with an op ptxas expands into fused sequences) and ``loops`` (a branch to an
    earlier label exists)."""
    fused = {k: 0 for k in KINDS}
    expand = set()
    labels: Dict[str, int] = {}
    loops = False
    lines = _strip_comments(ptx)
    for i, ln in enumerate(lines):
        m = _PTX_LABEL.match(ln)
        if m:
            labels[m.group(1)] = i
    for i, ln in enumerate(lines):
        m = _PTX_FUSED.match(ln)
        if m:
            kind, n = _PTX_LANES[m.group(1)]
            fused[kind] += n
            continue
        m = _PTX_EXPAND.match(ln)
        if m:
            op, mods, ty = m.group(1), m.group(2), m.group(3)
            if not (".approx" in mods and ".ftz" in mods):
                expand.add({"f32": "f32", "f64": "f64"}.get(ty, "f16"))
            continue
        m = _PTX_BRA.match(ln)
        if m and labels.get(m.group(1), i + 1) <= i:
            loops = True
    return {"fused": fused, "expand": sorted(expand), "loops": loops}


def _zero_reg(op: str) -> bool:
    return op.strip().lstrip("-|").rstrip("|") == "RZ"


def sass_census(sass: str) -> Dict[str, int]:
    """Fused multiply adds per kind in a disassembly (nvdisasm or cuobjdump -sass text), constant
    writes through two zero multiplicands left out."""
    got = {k: 0 for k in KINDS}
    for m in _SASS_LINE.finditer(sass):
        base = m.group(1)
        if base not in _SASS_LANES:
            continue
        ops = [o.strip() for o in m.group(3).split(",")]
        if len(ops) >= 3 and _zero_reg(ops[1]) and _zero_reg(ops[2]):
            continue
        kind, n = _SASS_LANES[base]
        got[kind] += n
    return got


def verdict(ptx: Dict, sass: Dict[str, int], split: Optional[Dict[str, int]] = None) -> Dict[str, str]:
    """``ok``, ``uncounted`` or ``unexplained`` per kind (the rules in the module docstring);
    ``split`` is the SASS census of the split copy (``split_fused``), when one was assembled."""
    out = {}
    for k in KINDS:
        p, s, ex = ptx["fused"][k], sass[k], k in ptx["expand"]
        if ex:
            out[k] = "uncounted"
        elif s > p and (p == 0 or not ptx["loops"]):
            out[k] = "unexplained"
        elif ptx["loops"] and p > 0:
            if split is not None and k in SPLIT_KINDS:
                out[k] = "unexplained" if split[k] > 0 else "ok"
            else:
                out[k] = "uncounted"
        else:
            out[k] = "ok"
    return out


SPLIT_KINDS = ("f32", "f64")
_SPLIT = re.compile(r"^(?P<ind>[ \t]*)(?P<pred>@!?%\w+[ \t]+)?(?:fma|mad)\.rn(?P<ftz>\.ftz)?\.(?P<t>f32x2|f32|f64)"
                    r"[ \t]+(?P<d>[%\w$.]+),[ \t]*(?P<a>[^,;]+),[ \t]*(?P<b>[^,;]+),[ \t]*(?P<c>[^,;]+);")
_TMP = {"f32": ".f32", "f32x2": ".b64", "f64": ".f64"}


def split_fused(ptx: str) -> str:
    """The audit copy of a looping kernel: every ``fma.rn``/``mad.rn`` on f32, f32x2 or f64 written
    as a ``mul.rn`` into a scoped temporary and an ``add.rn``. Under ``.rn`` and ``--fmad=false`` the
    assembler may contract none of them, so the copy's machine code must hold no fused multiply add
    of those kinds (expanding ops aside): one there is a contraction the assembler made against the
    flags, wherever loops sit. Used only for the audit; the kernel that runs is the original."""
    out = []
    for line in ptx.split("\n"):
        m = _SPLIT.match(line)
        if m is None:
            out.append(line)
            continue
        g = m.groupdict()
        p, ftz, t = g["pred"] or "", g["ftz"] or "", g["t"]
        out.append(f"{g['ind']}{{ .reg {_TMP[t]} %fa_t; {p}mul.rn{ftz}.{t} %fa_t, {g['a'].strip()}, {g['b'].strip()}; "
                   f"{p}add.rn{ftz}.{t} {g['d']}, %fa_t, {g['c'].strip()}; }}")
    return "\n".join(out)


def _candidates(name: str) -> List[str]:
    dirs = []
    try:
        from .gemm import ptxas
        pa = ptxas()
        if pa is not None:
            dirs.append(os.path.dirname(pa[0]))
    except Exception:
        pass
    for env in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(env):
            dirs.append(os.path.join(os.environ[env], "bin"))
    dirs.append("/usr/local/cuda/bin")
    out = []
    for d in dirs:
        for n in (name, name + ".exe"):
            p = os.path.join(d, n)
            if os.path.isfile(p) and os.access(p, os.X_OK):
                out.append(p)
    w = shutil.which(name)
    if w:
        out.append(w)
    return out


_TOOL: Optional[Tuple[str, str]] = None


def disassembler() -> Optional[Tuple[str, str]]:
    """(path, "nvdisasm" or "cuobjdump") of the disassembler, or None."""
    global _TOOL
    if _TOOL is not None:
        return _TOOL if _TOOL[0] else None
    for name in ("nvdisasm", "cuobjdump"):
        c = _candidates(name)
        if c:
            _TOOL = (c[0], name)
            return _TOOL
    _TOOL = ("", "")
    return None


def disassemble(image: bytes) -> str:
    """SASS text of a cubin image. Raises LumenError (TS1605) when no disassembler is found or it fails."""
    from .errors import LumenError

    tool = disassembler()
    if tool is None:
        raise LumenError("TS1605", "no nvdisasm or cuobjdump found")
    with tempfile.TemporaryDirectory(prefix="lumen_fa_") as d:
        p = os.path.join(d, "k.cubin")
        with open(p, "wb") as f:
            f.write(image)
        args = [tool[0], "-c", p] if tool[1] == "nvdisasm" else [tool[0], "-sass", p]
        r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise LumenError("TS1605", f"{tool[1]} failed: {r.stderr.strip()[-500:]}")
    return r.stdout


def audit(ptx_text: str, image: bytes, reassemble=None) -> Dict:
    """The audit record of one kernel: ``status`` (``checked``, or ``no disassembler``), the PTX and
    SASS counts and the verdict per kind; ``unexplained`` lists the kinds that fail.

    ``reassemble(text) -> cubin`` (the same assembler, arch and flags) lets a looping kernel that
    spells f32 or f64 fused ops be judged through its split copy (``split_fused``); without it those
    kinds are ``uncounted``."""
    p = ptx_census(ptx_text)
    if disassembler() is None:
        return {"status": "no disassembler", "ptx": p["fused"], "unexplained": []}
    s = sass_census(disassemble(image))
    split = None
    if reassemble is not None and p["loops"] and any(p["fused"][k] for k in SPLIT_KINDS):
        try:
            split = sass_census(disassemble(reassemble(split_fused(ptx_text))))
        except Exception:
            split = None                     # the copy did not assemble: those kinds stay uncounted
    v = verdict(p, s, split)
    rec = {"status": "checked", "ptx": p["fused"], "sass": s, "expand": p["expand"], "loops": p["loops"],
           "verdict": v, "unexplained": [k for k in KINDS if v[k] == "unexplained"]}
    if split is not None:
        rec["split_sass"] = split
    return rec


def check(ptx_text: str, image: bytes, what: str = "kernel", reassemble=None) -> Dict:
    """``audit``, then refuse (LumenError TS1605) a kernel with an unexplained fused multiply add."""
    rec = audit(ptx_text, image, reassemble)
    if rec["unexplained"]:
        from .errors import LumenError
        k = rec["unexplained"][0]
        unit = "lanes" if k == "f32" else "instructions"
        if "split_sass" in rec and rec["split_sass"][k] > 0 and rec["sass"][k] <= rec["ptx"][k]:
            seen = (f"its split copy (every fma written as mul.rn plus add.rn) assembles to "
                    f"{rec['split_sass'][k]} fused multiply add {unit} of kind {k}")
        else:
            seen = (f"the assembled code has {rec['sass'][k]} fused multiply add {unit} of kind {k} "
                    f"where the PTX spells {rec['ptx'][k]}")
        raise LumenError("TS1605", f"{what}: {seen} (a contraction the PTX did not ask for; the "
                                   f"assembler did not honor .rn and --fmad=false)")
    return rec
