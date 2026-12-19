"""Static same bits certificate for two schedules of one tile program (roadmap 04-15).

A tile program's float results depend on its schedule only through the order of its reductions:
the element wise part of every schedule is emitted by the same generator from the same program
nodes, every float add, sub and mul carries ``.rn`` (validate.check_bare_rounding), and the fused
multiply add audit (fuseaudit.py) holds the assembler to the fused ops the PTX spells. So two
schedules give the same bits on every input when every reduction of every row reduces the same
operands in the same tree, up to swapping the children of a node (IEEE addition, max and min are
commutative bit for bit, NaN payloads aside, which Lumen canonicalizes).

``certify`` decides that from the PTX of both schedules, not from their parameters. It runs each
PTX symbolically for one block (validate.run, the translation validator's machine), rebuilds the
tree of every reduction for EVERY row of the block (the validator checks row 0 against the
declared tree; here each row must match it), and compares the fingerprints of the two schedules'
trees over the same leaf slots. Slots past the reduced extent hold the neutral element on the GPU
(a masked lane), so two schedules with different slot counts are never certified, even when their
trees agree on the real elements: x + 0.0 is not x when x is -0.0. A looped reduction is checked
over two blocks of its chain, as the validator does.

What is certified is the order. Speed is decided elsewhere: a schedule certified here may replace
the default without a golden change; one that is not certified changes bits and is a named
variant with its own golden (SEMANTICS.md, "The corpus"), never admitted by a looser comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import ptx as P
from . import trees as T
from . import validate
from .errors import ValidationError


@dataclass(frozen=True)
class Certificate:
    """The outcome of ``certify``: ``same`` when the two schedules give the same bits."""
    same: bool
    reason: str
    fingerprints: Tuple[Tuple[str, ...], Tuple[str, ...]] = ((), ())


_COMBINE = {"sum": "add.rn.f32", "max": "max.NaN.f32", "min": "min.NaN.f32"}


def _spec(spec, sched: P.TileSchedule) -> Dict:
    return spec(sched) if callable(spec) else spec


def _slots(sched: P.TileSchedule) -> int:
    return sched.BC * (2 if sched.mode == "looped" else 1)


def _params(prog, sched: P.TileSchedule, text: str) -> Dict[str, int]:
    slots = _slots(sched)
    params: Dict[str, int] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(".param"):
            name = s.split()[-1].rstrip(",")
            if name.startswith("p_"):
                params[name] = 1 << 40
            elif name == "ROWS":
                params[name] = sched.BR
            elif name == "LANES":
                params[name] = slots
            elif name.startswith("S_"):
                params[name] = max(slots, sched.BR)
            else:
                params[name] = 16
    lane_sym = prog.lane if prog.lane is not None else prog.rsize
    if lane_sym is not None and not isinstance(lane_sym, int):
        params[f"S_{lane_sym.name}"] = slots
    return params


def row_trees(prog, sched: P.TileSchedule, text: str) -> List[str]:
    """One fingerprint per reduction of ``prog``: the tree its PTX computes, the same for every row.

    Raises ValidationError (TS1603) when a row has no result, a tree holds another op than the
    reduction's combine or an element of another row, or two rows of the block reduce in different
    trees.
    """
    validate.check_bare_rounding(text)
    if not prog.reduces:
        return []
    slots = _slots(sched)
    m = validate.run(text, sched.W * 32, _params(prog, sched, text))
    out = []
    for k, rid in enumerate(prog.reduces):
        info = prog.red[rid]
        fps = set()
        for row in range(sched.BR):
            t = validate._rebuild(m, k, row, _COMBINE[info.op], slots, info.neutral)
            fps.add(t.fingerprint())
        if len(fps) != 1:
            raise ValidationError("TS1603", f"kernel {prog.name}: reduction {k} has {len(fps)} trees "
                                            f"across the {sched.BR} rows of one block")
        out.append(fps.pop())
    return out


def certify(prog, a: P.TileSchedule, b: P.TileSchedule, spec: Dict, arch: str,
            texts: Optional[Tuple[str, str]] = None) -> Certificate:
    """Whether schedules ``a`` and ``b`` of ``prog`` give the same bits on every input.

    Args:
        prog: the tile program (tile.for_mode of the kernel's program for the schedules' mode).
        a, b: the two schedules.
        spec: the specialization (unit strides, vec_ok), or a function of the schedule giving it
            (vec_ok follows the vector width).
        arch: the PTX target.
        texts: the two PTX texts when already generated (else generated here).

    Returns:
        A Certificate; ``same`` is False with the reason when the mode, the slot count or any
        reduction's tree differs, or when either PTX fails the tree rebuild.
    """
    if a.mode != b.mode:
        return Certificate(False, f"modes differ ({a.mode}, {b.mode})")
    if prog.reduces and _slots(a) != _slots(b):
        return Certificate(False, f"leaf slots differ ({_slots(a)}, {_slots(b)}): padding moves")
    ta, tb_ = texts if texts is not None else (P.generate(prog, a, _spec(spec, a), arch),
                                               P.generate(prog, b, _spec(spec, b), arch))
    try:
        fa = row_trees(prog, a, ta)
        fb = row_trees(prog, b, tb_)
    except ValidationError as e:
        return Certificate(False, f"tree rebuild refused: {e}")
    if fa != fb:
        diff = [k for k, (x, y) in enumerate(zip(fa, fb)) if x != y]
        return Certificate(False, f"reduction {diff} trees differ", (tuple(fa), tuple(fb)))
    return Certificate(True, "same trees for every reduction and row", (tuple(fa), tuple(fb)))


def variants(base: P.TileSchedule, esize: int, aligned: bool,
             rows: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
             warps: Sequence[int] = (1, 2, 4, 8, 16), per_thread: int = 64) -> List[P.TileSchedule]:
    """Schedules of the same mode, row width BC and thread fold as ``base`` with other block row
    counts and warp counts (the vector width follows, as the backend sets it). These are the
    candidates whose order may or may not move; ``certify`` decides which do not."""
    out = []
    seen = {base}
    for W in warps:
        for BR in rows:
            if base.mode == "looped" and BR != 1:
                continue
            if BR * base.BC < 32 * W:          # fewer elements than threads: the block idles lanes
                continue
            if BR * base.BC > per_thread * 32 * W:   # register tiles past per_thread elements spill
                continue
            v = P.vector_width(BR, base.BC, W, esize, aligned)
            s = P.TileSchedule(base.mode, BR, base.BC, W, v, base.fold)
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def admissible(prog, base: P.TileSchedule, spec: Dict, arch: str,
               candidates: Iterable[P.TileSchedule]) -> List[Tuple[P.TileSchedule, Certificate]]:
    """Every candidate with its certificate against ``base`` (the autotune pruning predicate:
    only the ``same`` ones may be timed against the default without a golden change)."""
    text0 = P.generate(prog, base, _spec(spec, base), arch)
    out = []
    for c in candidates:
        try:
            tc = P.generate(prog, c, _spec(spec, c), arch)
        except Exception as e:                         # a generator that refuses this schedule
            out.append((c, Certificate(False, f"not generated: {type(e).__name__}: {e}")))
            continue
        out.append((c, certify(prog, base, c, spec, arch, (text0, tc))))
    return out
