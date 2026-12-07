"""Translation validator: does the emitted PTX compute the declared reduction trees?

`check_tile` runs the PTX of one CTA symbolically, all threads in lock step (numpy over the
threads): integer registers hold concrete values, float registers hold node ids of a symbolic
expression graph. Shuffles exchange node ids between lanes, shared memory stores and loads move
them through a symbolic memory, branches must be uniform. The generator marks where each
reduction's leaves (the masked operand of element (row, col)) and results live
(`// @leaf k reg row col`, `// @result k reg row`); the validator trusts the markers only for
*where* to look. The tree is rebuilt from the instructions between them: every internal node must
be the declared combine (add.rn.f32, max.NaN.f32 or min.NaN.f32), every leaf a marked element of the same
row, or the declared neutral constant of a looped chain; the result must equal the declared tree
up to swapping children (trees.Tree.fingerprint). It also checks that no float add, sub or mul
lacks an explicit rounding modifier (ptxas may contract those into FMAs).

The run uses ROWS = BR rows and LANES = the declared tree's slot count (two blocks for a looped
kernel), so the check covers the whole block structure and the chain. Raises ValidationError
(TS1603) with the reason on any mismatch.
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import trees as T
from .errors import ValidationError

_LINE = re.compile(r"^\s*(?:@(!?%\w+)\s+)?([a-z][\w.]*)\s*(.*?);\s*$")
_BARE_FP = re.compile(r"^\s*(?:@!?%\w+\s+)?(add|sub|mul)\.f32\b")


def _split_ops(s: str) -> List[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


class _Machine:
    def __init__(self, nthreads: int, params: Dict[str, int]):
        self.T = nthreads
        self.tid = np.arange(nthreads, dtype=np.int64)
        self.R: Dict[str, np.ndarray] = {}
        self.params = params
        self.shared: Dict[int, int] = {}
        self.sbase: Dict[str, int] = {}
        # symbolic node table: op, children
        self.ops: List[str] = []
        self.kids: List[Tuple[int, ...]] = []
        self.leaf: Dict[Tuple[int, int, int], int] = {}     # (red, row, col) -> node, see marks
        self.leaf_of: Dict[int, Tuple[int, int, int]] = {}
        self.results: Dict[Tuple[int, int], int] = {}
        self.const_val: Dict[int, float] = {}

    def new_nodes(self, op: str, *kids: np.ndarray) -> np.ndarray:
        base = len(self.ops)
        n = self.T
        self.ops.extend([op] * n)
        cols = [np.broadcast_to(k, (n,)) for k in kids]
        self.kids.extend(zip(*[c.tolist() for c in cols]) if cols else [()] * n)
        return np.arange(base, base + n, dtype=np.int64)

    def const(self, text: str) -> np.ndarray:
        ids = self.new_nodes("const")
        v = float(np.frombuffer(bytes.fromhex(text[2:])[::-1], dtype=np.float32)[0]) \
            if text.startswith("0f") else float(text)
        for i in ids.tolist():
            self.const_val[i] = v
        return ids

    def val(self, tok: str) -> np.ndarray:
        if tok.startswith("%tid.x"):
            return self.tid
        if tok.startswith("%ctaid"):
            return np.zeros(self.T, dtype=np.int64)
        if tok.startswith("%"):
            return self.R[tok]
        if tok in self.sbase:
            return np.full(self.T, self.sbase[tok], dtype=np.int64)
        if tok.startswith("0f"):
            return self.const(tok)
        return np.full(self.T, int(tok, 0), dtype=np.int64)

    def set(self, reg: str, v: np.ndarray, pred: Optional[np.ndarray]):
        if pred is None or reg not in self.R:
            if pred is not None:
                base = np.zeros(self.T, dtype=v.dtype)
                v = np.where(pred, v, base)
            self.R[reg] = np.array(v, copy=True)
        else:
            self.R[reg] = np.where(pred, v, self.R[reg])


def _addr(m: _Machine, tok: str) -> np.ndarray:
    inner = tok.strip()[1:-1]
    if "+" in inner:
        r, imm = inner.split("+")
        return m.val(r.strip()) + int(imm.strip(), 0)
    return m.val(inner.strip())


def run(ptx: str, nthreads: int, params: Dict[str, int], max_steps: int = 2_000_000) -> _Machine:
    """Execute the PTX of one CTA symbolically, all threads in lock step.

    Args:
        ptx: the PTX text.
        nthreads: threads in the CTA.
        params: the kernel parameters by name.
        max_steps: the step limit.

    Returns:
        The machine after the run, holding the marked leaves and results.

    Raises:
        ValidationError: TS1603 for a line that does not parse, a divergent branch, a step limit or
            any other mismatch.
    """
    lines = ptx.splitlines()
    labels = {}
    prog = []
    body = False
    pnames = []
    for raw in lines:
        s = raw.strip()
        if s.startswith(".shared"):
            name = re.search(r"\.b8\s+(\w+)\[", s).group(1)
            labels.setdefault("__shared__", []).append(name)
            continue
        if s.startswith(".param"):
            pnames.append(s.split()[-1].rstrip(","))
            continue
        if s == "{":
            body = True
            continue
        if not body or not s or s.startswith(".reg") or s == "}":
            continue
        if s.endswith(":"):
            labels[s[:-1]] = len(prog)
            continue
        if s.startswith("// @"):
            prog.append(("mark", s[4:].split()))
            continue
        if s.startswith("//"):
            continue
        mt = _LINE.match(s)
        if not mt:
            raise ValidationError("TS1603", f"validator cannot parse PTX line: {s}")
        prog.append(("ins", mt.group(1), mt.group(2), _split_ops(mt.group(3))))
    m = _Machine(nthreads, params)
    for k, name in enumerate(labels.get("__shared__", [])):
        m.sbase[name] = 0x100000 * (k + 1)
    pc, steps = 0, 0
    while pc < len(prog):
        steps += 1
        if steps > max_steps:
            raise ValidationError("TS1603", "validator step limit reached (loop does not end?)")
        item = prog[pc]
        pc += 1
        if item[0] == "mark":
            kind, args = item[1][0], item[1][1:]
            if kind == "leaf":
                red, reg, row, col = int(args[0]), args[1], args[2], args[3]
                ids, rows, cols = m.R[reg], m.R[row], m.R[col]
                for i, r, c in zip(ids.tolist(), rows.tolist(), cols.tolist()):
                    m.leaf_of[i] = (red, r, c)
            elif kind == "result":
                red, reg, row = int(args[0]), args[1], args[2]
                for i, r in zip(m.R[reg].tolist(), m.R[row].tolist()):
                    m.results.setdefault((red, r), i)
            continue
        _, pr, op, ops = item
        pred = None
        if pr:
            neg = pr.startswith("!")
            pred = m.R[pr.lstrip("!")].astype(bool)
            if neg:
                pred = ~pred
        base = op.split(".")[0]
        if base == "ret":
            break
        if base == "bra":
            take = np.ones(m.T, dtype=bool) if pred is None else pred
            if take.all():
                pc = labels[ops[0]]
            elif take.any():
                raise ValidationError("TS1603", "divergent branch in a tile kernel")
            continue
        if base == "bar":
            continue
        if op.startswith("ld.param"):
            name = ops[1].strip("[]")
            m.set(ops[0], np.full(m.T, m.params[name], dtype=np.int64), None)
            continue
        if op.startswith("cvta"):
            m.set(ops[0], m.val(ops[1]), None)
            continue
        if base == "mov":
            dst, src = ops
            if dst.startswith("{") or src.startswith("{"):
                # pack / unpack of halves: opaque for the tree (f16 operand path)
                if dst.startswith("{"):
                    for d in dst.strip("{}").split(","):
                        m.set(d.strip(), m.new_nodes("unpack", m.val(src)), pred)
                else:
                    m.set(dst, m.new_nodes("pack"), pred)
                continue
            m.set(dst, m.val(src), pred)
            continue
        if base in ("ld", "st") and ".shared" in op:
            if base == "st":
                a, v = _addr(m, ops[0]), m.val(ops[1])
                sel = np.ones(m.T, dtype=bool) if pred is None else pred
                for ai, vi in zip(a[sel].tolist(), v[sel].tolist()):
                    m.shared[ai] = vi
            else:
                a = _addr(m, ops[1])
                try:
                    v = np.array([m.shared[ai] for ai in a.tolist()], dtype=np.int64)
                except KeyError:
                    raise ValidationError("TS1603", "load of shared memory nothing stored to") from None
                m.set(ops[0], v, pred)
            continue
        if base == "ld":   # global load: one opaque node per register
            for d in ops[0].strip("{}").split(","):
                m.set(d.strip(), m.new_nodes("ld"), pred)
            continue
        if base == "st":
            continue
        if base == "shfl":
            dst, src, dist = ops[0], m.val(ops[1]), int(ops[2])
            partner = (m.tid & ~31) | ((m.tid & 31) ^ dist)
            m.set(dst, src[partner], pred)
            continue
        if base == "setp":
            cmp, ty = op.split(".")[1], op.split(".")[2]
            if ty == "f32":   # data dependent: only ever feeds selects (opaque nodes here)
                m.set(ops[0], np.zeros(m.T, dtype=bool), pred)
                continue
            a, b = m.val(ops[1]), m.val(ops[2])
            fn = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
                  "eq": np.equal, "ne": np.not_equal}[cmp]
            m.set(ops[0], fn(a, b), pred)
            continue
        if base in ("and", "or", "not") and op.endswith(".pred"):
            a = m.val(ops[1]).astype(bool)
            v = ~a if base == "not" else (a & m.val(ops[2]).astype(bool) if base == "and"
                                          else a | m.val(ops[2]).astype(bool))
            m.set(ops[0], v, pred)
            continue
        ty = op.split(".")[-1]
        if ty in ("s32", "u32", "b32", "s64", "u64", "b64", "u16") and not op.startswith("selp") \
                and not op.startswith("cvt.rn.f") and not op.startswith("cvt.f32"):
            a = [m.val(x) for x in ops[1:]]
            if base == "add":
                v = a[0] + a[1]
            elif base == "sub":
                v = a[0] - a[1]
            elif base == "mul":
                v = a[0] * a[1]
            elif base == "mad":
                v = a[0] * a[1] + a[2]
            elif base == "and":
                v = a[0] & a[1]
            elif base == "shr":
                v = a[0] >> a[1]
            elif base == "shl":
                v = a[0] << a[1]
            elif base == "rem":
                v = np.fmod(a[0], a[1])
            elif base == "div":
                v = (np.abs(a[0]) // np.abs(a[1])) * np.sign(a[0]) * np.sign(a[1])
            elif base == "cvt":
                v = a[0]
            else:
                raise ValidationError("TS1603", f"validator: integer op {op} not modelled")
            m.set(ops[0], v.astype(np.int64), pred)
            continue
        # float ops: symbolic nodes
        if op.startswith("selp.b32"):
            c = m.val(ops[3]).astype(bool)
            m.set(ops[0], np.where(c, m.val(ops[1]), m.val(ops[2])), pred)
            continue
        if op.startswith("selp"):
            c = m.val(ops[3]).astype(bool)
            # a select is kept as a node: the leaf marker names its result
            m.set(ops[0], m.new_nodes("selp", m.val(ops[1]), m.val(ops[2])), pred)
            continue
        srcs = [m.val(x) for x in ops[1:]]
        m.set(ops[0], m.new_nodes(op, *srcs), pred)
    return m


def _rebuild(m: _Machine, red: int, row: int, combine: str, slots: int, neutral: float) -> T.Tree:
    root = m.results.get((red, row))
    if root is None:
        raise ValidationError("TS1603", f"reduction {red}: no result for row {row}")
    nodes: List[Tuple[int, int]] = []
    handle: Dict[int, int] = {}
    stack = [(root, False)]
    while stack:
        nid, done = stack.pop()
        if nid in handle:
            continue
        lf = m.leaf_of.get(nid)
        if lf is not None:
            r_, rw, c = lf
            if r_ != red or rw != row:
                raise ValidationError("TS1603", f"reduction {red} row {row} uses an element of "
                                                f"reduction {r_} row {rw}")
            handle[nid] = c
            continue
        op = m.ops[nid]
        if op == "const" and m.const_val.get(nid) == neutral:
            handle[nid] = T.NEUTRAL
            continue
        if op != combine:
            raise ValidationError("TS1603", f"reduction {red}: found {op} inside the tree, "
                                            f"expected only {combine}")
        a, b = m.kids[nid]
        if not done:
            stack.append((nid, True))
            stack.append((a, False))
            stack.append((b, False))
            continue
        nodes.append((handle[a], handle[b]))
        handle[nid] = slots + len(nodes) - 1
    return T.Tree.from_nodes(slots, slots, nodes, handle[root])


def check_bare_rounding(ptx: str) -> None:
    """Refuse a float add, sub or mul with no rounding modifier (ptxas may fuse it into an FMA).

    Args:
        ptx: the PTX text.

    Raises:
        ValidationError: TS1603 naming the line.
    """
    for line in ptx.splitlines():
        if _BARE_FP.match(line):
            raise ValidationError("TS1603", f"float op without a rounding modifier (ptxas may fuse it): "
                                            f"{line.strip()}")


def check_tile(prog, sched, ptx: str) -> float:
    """Validate the PTX of a tile program against its declared trees. Returns seconds taken."""
    t0 = time.perf_counter()
    check_bare_rounding(ptx)
    if not prog.reduces:
        return time.perf_counter() - t0
    kind = sched.tree()
    slots = sched.BC * (2 if sched.mode == "looped" else 1)
    params = {}
    for line in ptx.splitlines():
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
    # a symbol that sizes the lane axis equals LANES (row symbols only need to be >= BR)
    lane_sym = prog.lane if prog.lane is not None else prog.rsize
    if lane_sym is not None and not isinstance(lane_sym, int):
        params[f"S_{lane_sym.name}"] = slots
    m = run(ptx, sched.W * 32, params)
    ext = params["LANES"]
    declared = T.Tree.of(kind, T.slots_for(kind, ext), ext)
    for k, rid in enumerate(prog.reduces):
        info = prog.red[rid]
        combine = {"sum": "add.rn.f32", "max": "max.NaN.f32", "min": "min.NaN.f32"}[info.op]
        got = _rebuild(m, k, 0, combine, declared.slots, info.neutral)
        if got.fingerprint() != declared.fingerprint():
            raise ValidationError("TS1603", f"kernel {prog.name}: reduction {k} ({info.op}) in the "
                                            f"PTX is not the declared tree {kind}")
    return time.perf_counter() - t0
