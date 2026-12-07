"""Translation validator for the Lumen decode attention kernel (decode.py): does the emitted PTX
compute, for every output element, exactly the declared order (decode.DECODE_ORDER, the module
docstring) over exactly the right operands?

The PTX is executed symbolically, one CTA at a time, every thread with its own program counter:
integer registers and predicates hold concrete values, float registers hold node ids of an
interned expression graph, a 32 bit half precision register holds a pair of half nodes. Warp
collectives (shfl, ldmatrix, mma, bar.warp.sync) run only when all 32 lanes of the warp stand on
the same instruction; bar.sync only when every thread of the CTA does (anything else is an
error: a divergent collective). Global memory is never read for values: q, k and v addresses are
decoded by the validator from the declared layout into leaves, a zero filling cp.async gives the
leaf ZERO, the split workspace is a symbolic store, the tickets are concrete integers.

Shared memory follows the cp.async group rules (a cell is readable only after its writer's
wait_group retired the group) and the visibility rules of barriers (another thread's write, or a
cp.async over another thread's earlier read, needs a bar.warp.sync of the same warp or a bar.sync
in between). Every float op must be in a whitelist with explicit rounding (no .ftz, no bare
add / sub / mul, exp only as ex2.approx.f32); predicates are integer compares only, so no data
dependent control flow exists.

A launch of S chunks is run with the programs in ascending and in descending order (the ticket
elects a different last program each time); both must give the same expression graph for every
output, and it must equal the declared order built independently by `expected`. Canonical forms:
add and mul are commutative, fma(a, b, c) commutes a and b (IEEE, bit for bit); max is an order
free set (PTX max.f32 is associative and commutative except for the sign of a zero maximum, the
divergence docs/ORDER_FREE_SUM.md already names for max). Raises ValidationError (TS1603).
"""

from __future__ import annotations

import struct
import time
from typing import Dict, List, Optional, Tuple

from .errors import ValidationError
from .gemm_validate import _LINE, _ops, _vec


def _err(msg: str):
    raise ValidationError("TS1603", f"decode validator: {msg}")


BASE = {"p_q": 1 << 40, "p_k": 2 << 40, "p_v": 3 << 40, "p_o": 4 << 40, "p_ws": 5 << 40,
        "p_tk": 6 << 40}
SMEM = 1 << 24           # value of the lumen_smem symbol (32 bit shared addresses start here)
NEG_INF_BITS = 0xFF800000


class Graph:
    """Interned expression nodes: equal structure, equal id."""

    def __init__(self):
        self.ids: Dict[tuple, int] = {}
        self.nodes: List[tuple] = []

    def node(self, key: tuple) -> int:
        """The id of a node, interning it on first use.

        Args:
            key: the node's structure as a tuple.

        Returns:
            The node id; equal keys give equal ids.
        """
        i = self.ids.get(key)
        if i is None:
            i = len(self.nodes)
            self.ids[key] = i
            self.nodes.append(key)
        return i

    # leaves
    def const(self, bits: int) -> int:
        """The node of a float32 constant, keyed by its 32 bits.

        Args:
            bits: the bit pattern.

        Returns:
            The node id.
        """
        return self.node(("c", bits & 0xFFFFFFFF))

    def leaf(self, *key) -> int:
        """The node of an input element (a leaf), keyed by its name and indices.

        Args:
            *key: the leaf's name and indices.

        Returns:
            The node id.
        """
        return self.node(("leaf",) + key)

    # operations, canonical
    def add(self, a, b):
        """The node of ``a + b`` (commutative: operands sorted).

        Args:
            a: the first operand's node id.
            b: the second operand's node id.

        Returns:
            The node id.
        """
        return self.node(("add",) + tuple(sorted((a, b))))

    def mul(self, a, b):
        """The node of ``a * b`` (commutative: operands sorted).

        Args:
            a: the first operand's node id.
            b: the second operand's node id.

        Returns:
            The node id.
        """
        return self.node(("mul",) + tuple(sorted((a, b))))

    def sub(self, a, b):
        """The node of ``a - b``.

        Args:
            a: the first operand's node id.
            b: the second operand's node id.

        Returns:
            The node id.
        """
        return self.node(("sub", a, b))

    def div(self, a, b):
        """The node of ``a / b``.

        Args:
            a: the first operand's node id.
            b: the second operand's node id.

        Returns:
            The node id.
        """
        return self.node(("div", a, b))

    def fma(self, a, b, c):
        """The node of ``fma(a, b, c)``, with ``a`` and ``b`` sorted.

        Args:
            a: the first factor's node id.
            b: the second factor's node id.
            c: the addend's node id.

        Returns:
            The node id.
        """
        return self.node(("fma",) + tuple(sorted((a, b))) + (c,))

    def ex2(self, a):
        """The node of ``ex2.approx.f32(a)``.

        Args:
            a: the operand's node id.

        Returns:
            The node id.
        """
        return self.node(("ex2", a))

    def cvt(self, fmt, a):
        """The node of a conversion of ``a`` to ``fmt``.

        Args:
            fmt: the target format.
            a: the operand's node id.

        Returns:
            The node id.
        """
        return self.node(("cvt", fmt, a))

    def max(self, a, b):
        """The node of ``max(a, b)`` as an order free set, nested maxima flattened.

        Args:
            a: the first operand's node id.
            b: the second operand's node id.

        Returns:
            The node id.
        """
        s = set()
        for x in (a, b):
            n = self.nodes[x]
            if n[0] == "max":
                s |= n[1]
            else:
                s.add(x)
        return self.node(("max", frozenset(s)))

    def mma(self, acc, products):
        """The node of one MMA step: an accumulator plus a tuple of products.

        Args:
            acc: the accumulator's node id.
            products: the product nodes, in order.

        Returns:
            The node id.
        """
        return self.node(("mma", acc, tuple(products)))


ZERO16 = ("zero16",)


def f32_bits(x: float) -> int:
    """The 32 bits of ``x`` rounded to float32, as an unsigned int.

    Args:
        x: the value.
    """
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _imm(tok: str) -> Optional[int]:
    t = tok.strip()
    if t.startswith("0f"):
        return int(t[2:], 16)
    try:
        return int(t, 0)
    except ValueError:
        return None


_FLOAT_OK = {"mov.f32", "mul.rn.f32", "sub.rn.f32", "add.rn.f32", "fma.rn.f32", "div.rn.f32",
             "max.f32", "ex2.approx.f32", "selp.f32", "ld.shared.f32", "ld.shared.v2.f32",
             "st.shared.f32", "st.shared.v2.f32", "st.global.f32", "st.global.v2.f32",
             "ld.global.cg.f32", "ld.global.cg.v2.f32"}


def parse(ptx: str, fmt: str):
    """Parse the PTX of the decode kernel into a program and refuse ops outside the declared set.

    Args:
        ptx: the PTX text.
        fmt: the half format, ``"f16"`` or ``"bf16"``.

    Returns:
        The tuple (instructions as (predicate, op, operands, line), label positions, the MMA op name,
        the conversion op name).

    Raises:
        ValidationError: TS1603 for a line that does not parse, a flush to zero op, or a float op
            outside the whitelist.
    """
    prog, labels, body = [], {}, False
    mma = f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32"
    cvt = f"cvt.rn.{fmt}x2.f32"
    for raw in ptx.splitlines():
        s = raw.strip()
        if s == "{":
            body = True
            continue
        if not body or not s or s.startswith(".reg") or s == "}" or s.startswith("//"):
            continue
        if s.endswith(":"):
            labels[s[:-1]] = len(prog)
            continue
        mt = _LINE.match(s)
        if not mt:
            _err(f"cannot parse PTX line: {s}")
        op = mt.group(2)
        if ".ftz" in op:
            _err(f"flush to zero op: {s}")
        if (".f32" in op or ".f16" in op or ".bf16" in op) and op not in _FLOAT_OK \
                and op not in (mma, cvt):
            _err(f"float op outside the declared set: {s}")
        prog.append((mt.group(1), op, _ops(mt.group(3)), s))
    return prog, labels, mma, cvt


class _Thread:
    __slots__ = ("tid", "warp", "lane", "pc", "R", "groups", "open", "done")

    def __init__(self, tid):
        self.tid, self.warp, self.lane = tid, tid >> 5, tid & 31
        self.pc, self.R, self.groups, self.open, self.done = 0, {}, [], [], False


COLLECTIVE = ("shfl", "ldmatrix", "mma", "bar")


class Run:
    """Symbolic execution of the launch (all S programs of one batch index)."""

    def __init__(self, ptx: str, dtype: str, D: int, W: int, params: Dict[str, int], bh: int,
                 smem_bytes: int, G: Graph):
        fmt = {"bfloat16": "bf16", "float16": "f16"}[dtype]
        self.prog, self.labels, self.mma_op, self.cvt_op = parse(ptx, fmt)
        self.fmt, self.D, self.W, self.p, self.bh, self.G = fmt, D, W, params, bh, G
        self.smem_bytes = smem_bytes
        self.ws: Dict[int, int] = {}            # workspace byte address -> node
        self.tickets: Dict[int, int] = {}
        self.out: Dict[Tuple[int, int], int] = {}
        self.steps = 0

    # ---------------------------------------------------------------- value access
    def val(self, th, tok):
        """The value of an operand: a register, a special register, the shared memory base or an immediate.

        Args:
            th: the thread.
            tok: the operand text.

        Returns:
            An int, a node id or a pair of half nodes.

        Raises:
            ValidationError: TS1603 for an unset register or an operand that is none of these.
        """
        tok = tok.strip()
        if tok in th.R:
            return th.R[tok]
        if tok.startswith("%"):
            if tok in ("%tid.x",):
                return th.tid
            if tok == "%ctaid.x":
                return self.cta
            if tok == "%ctaid.y":
                return self.bh
            _err(f"read of an unset register {tok}")
        if tok == "lumen_smem":
            return SMEM
        v = _imm(tok)
        if v is None:
            _err(f"bad operand {tok}")
        return v

    def addr(self, th, tok):
        """The address of a ``[reg]`` or ``[reg+offset]`` operand.

        Args:
            th: the thread.
            tok: the operand text.

        Returns:
            The address.
        """
        t = tok.strip()[1:-1]
        if "+" in t:
            a, b = t.split("+")
            return self.val(th, a) + int(b)
        return self.val(th, t)

    def pair(self, th, tok):
        """The pair of half nodes in a 32 bit register; the integer 0 stands for two half zeros.

        Args:
            th: the thread.
            tok: the operand text.

        Returns:
            The pair of node ids.

        Raises:
            ValidationError: TS1603 when the register holds no pair.
        """
        v = self.val(th, tok)
        if isinstance(v, tuple):
            return v
        if v == 0:
            z = self.G.node(ZERO16)
            return (z, z)
        _err(f"{tok} is not a packed half pair")

    # ---------------------------------------------------------------- global layout decode
    def _decode(self, base: str, a: int, nbytes: int):
        """(tensor, row, col) of a global address of q, k, v or o (rows: query rows for q and o,
        keys for k and v), checked against the declared layout and extents."""
        p, D = self.p, self.D
        top = a >> 40
        name = {1: "q", 2: "k", 3: "v", 4: "o"}.get(top)
        if name != base:
            _err(f"address {a:#x} is not in {base}")
        off = a - BASE["p_" + base]
        if off % 2:
            _err(f"odd address in {base}")
        e = off // 2
        b0, b1, b2 = self.bidx
        s = {"q": ("sq", 5), "k": ("sk", 4), "v": ("sv", 4), "o": ("so", 5)}[base][0]
        e -= b0 * p[s + "0"] + b1 * p[s + "1"] + b2 * p[s + "2"]
        if e < 0:
            _err(f"{base} address before this program's batch entry")
        if base in ("k", "v"):
            row, col = divmod(e, p[s + "j"])
            if row >= p["N"] or col + nbytes // 2 > D:
                _err(f"{base}[{row}, {col}] outside N {p['N']} x D {D}")
            return row, col
        f, rest = divmod(e, p[s + "f"])
        i, col = divmod(rest, p[s + "i"]) if p[s + "i"] else (0, rest)
        if i >= p["T"] or col + nbytes // 2 > D:
            _err(f"{base} element outside its row")
        r = f * p["T"] + i
        if r >= p["R"]:
            _err(f"{base} row {r} >= R {p['R']}")
        return r, col

    # ---------------------------------------------------------------- shared memory
    def _sread(self, th, a, w):
        cell = self.sm.get(a)
        if cell is None or cell[0] is None:
            _err(f"thread {th.tid}: shared read of {a - SMEM} before any completed write")
        val, writer, wsync, csync = cell
        if self.pending.get(a):
            _err(f"thread {th.tid}: shared read of {a - SMEM} while a cp.async to it is in flight")
        if writer != th.tid and not self._synced(th, writer, wsync, csync):
            _err(f"thread {th.tid}: shared read of {a - SMEM} written by thread {writer} with no "
                 f"barrier in between")
        self.reads.setdefault(a, []).append((th.tid, self.wsync[th.warp], self.csync))
        return val

    def _synced(self, th, other, wsync, csync):
        if self.csync > csync:
            return True
        return (other >> 5) == th.warp and self.wsync[th.warp] > wsync

    def _swrite(self, th, a, val):
        # a 4 byte cell may cover two 2 byte cells of an earlier stage: check both halves
        for x in (a, a + 2):
            if self.pending.get(x):
                _err(f"thread {th.tid}: shared write to {x - SMEM} while a cp.async to it is in flight")
            for (rt, ws, cs) in self.reads.get(x, ()):
                if rt != th.tid and not self._synced(th, rt, ws, cs):
                    _err(f"thread {th.tid}: shared write to {x - SMEM} races a read by thread {rt}")
            self.reads[x] = []
        self.sm.pop(a + 2, None)
        self.sm[a] = (val, th.tid, self.wsync[th.warp], self.csync)

    # ---------------------------------------------------------------- one program (CTA)
    def run_cta(self, cta: int, max_steps: int = 20_000_000):
        """Execute one CTA symbolically until every thread returns.

        Collectives run only when every lane of the warp (or every thread, for bar.sync) stands on the
        same instruction.

        Args:
            cta: the CTA index.
            max_steps: the step limit.

        Raises:
            ValidationError: TS1603 for a divergent or predicated collective, a deadlock, the step limit,
                or a cp.async still in flight at exit.
        """
        G, p = self.G, self.p
        self.cta = cta
        nb1, nb2 = p["nb1"], p["nb2"]
        self.bidx = (self.bh // nb2 // nb1, (self.bh // nb2) % nb1, self.bh % nb2)
        T = 32 * self.W
        ths = [_Thread(t) for t in range(T)]
        self.sm: Dict[int, tuple] = {}
        self.pending: Dict[int, int] = {}
        self.reads: Dict[int, list] = {}
        self.wsync = [0] * self.W
        self.csync = 0
        prog = self.prog
        while True:
            progressed = False
            for th in ths:
                while not th.done:
                    pr, op, ops, line = prog[th.pc]
                    if op.split(".")[0] in COLLECTIVE:
                        break
                    self._step(th, pr, op, ops, line)
                    progressed = True
            live = [th for th in ths if not th.done]
            if not live:
                break
            # collectives: a whole warp (or the CTA for bar.sync) on one instruction
            ran = False
            pcs = {th.pc for th in live}
            for pc in sorted(pcs):
                pr, op, ops, line = prog[pc]
                at = [th for th in live if th.pc == pc]
                if op == "bar.sync":
                    if len(at) != T:
                        continue
                    self.csync += 1
                    for th in at:
                        th.pc += 1
                    ran = True
                    break
                for w in range(self.W):
                    lanes = [th for th in at if th.warp == w]
                    if not lanes:
                        continue
                    if len(lanes) != 32:
                        others = [th for th in live if th.warp == w and th.pc != pc]
                        if all(prog[th.pc][1].split(".")[0] in COLLECTIVE for th in others):
                            _err(f"warp {w}: divergent collective at {line}")
                        continue
                    if pr:
                        _err(f"predicated collective: {line}")
                    self._collective(lanes, op, ops, line)
                    for th in lanes:
                        th.pc += 1
                    ran = True
                if ran:
                    break
            if not ran and not progressed:
                _err("deadlock: threads wait at different barriers or a thread returned before "
                     "a bar.sync")
            self.steps += 1
            if self.steps > max_steps:
                _err("step limit reached")
        if self.pending and any(self.pending.values()):
            _err("cp.async still in flight at exit")

    def _set(self, th, reg, v):
        th.R[reg] = v

    def _step(self, th, pr, op, ops, line):
        G, p = self.G, self.p
        th.pc += 1
        if pr:
            pv = self.val(th, pr.lstrip("!"))
            if not isinstance(pv, bool):
                _err(f"predicate {pr} is not a compare result")
            if pr.startswith("!"):
                pv = not pv
            if not pv:
                return
        base = op.split(".")[0]
        R = th.R
        if base == "ret":
            th.done = True
            return
        if base == "bra":
            th.pc = self.labels[ops[0]]
            return
        if op.startswith("ld.param"):
            name = ops[1].strip("[]")
            if name == "scale2":
                R[ops[0]] = p["scale2"]
            else:
                R[ops[0]] = BASE[name] if name in BASE else p[name]
            return
        if op.startswith("cvta") or op in ("mov.u32", "mov.b64", "mov.u64", "cvt.u64.u32"):
            R[ops[0]] = self.val(th, ops[1])
            return
        if op == "mov.b32":
            src = ops[1].strip()
            if ops[0].startswith("%f"):                 # float from its bits
                R[ops[0]] = G.const(self.val(th, src))
            else:
                R[ops[0]] = self.val(th, src)
            return
        if op == "mov.f32":
            s = ops[1].strip()
            R[ops[0]] = G.const(_imm(s)) if s.startswith("0f") else self.val(th, s)
            return
        ints = {"shr.u32": lambda a, b: a >> b, "shl.b32": lambda a, b: (a << b) & 0xFFFFFFFF,
                "shl.b64": lambda a, b: a << b, "and.b32": lambda a, b: a & b,
                "xor.b32": lambda a, b: a ^ b, "add.u32": lambda a, b: (a + b) & 0xFFFFFFFF,
                "sub.u32": lambda a, b: (a - b) & 0xFFFFFFFF, "add.s64": lambda a, b: a + b,
                "mul.lo.u32": lambda a, b: (a * b) & 0xFFFFFFFF, "mul.wide.u32": lambda a, b: a * b,
                "div.u32": lambda a, b: a // b, "rem.u32": lambda a, b: a % b,
                "min.u32": min, "max.u32": max}
        if op in ints:
            a, b = self.val(th, ops[1]), self.val(th, ops[2])
            if not isinstance(a, int) or not isinstance(b, int):
                _err(f"integer op on a data value: {line}")
            R[ops[0]] = ints[op](a, b)
            return
        if op == "mad.lo.u32":
            a, b, c = (self.val(th, x) for x in ops[1:4])
            R[ops[0]] = (a * b + c) & 0xFFFFFFFF
            return
        if op.startswith("setp.") and op.endswith(".u32"):
            a, b = self.val(th, ops[1]), self.val(th, ops[2])
            if not isinstance(a, int) or not isinstance(b, int):
                _err(f"data dependent compare: {line}")
            cmp = op.split(".")[1]
            R[ops[0]] = {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b, "eq": a == b,
                         "ne": a != b}[cmp]
            return
        if op in ("selp.u32", "selp.b64", "selp.f32"):
            c = self.val(th, ops[3])
            if not isinstance(c, bool):
                _err(f"select on a non predicate: {line}")
            x = ops[1] if c else ops[2]
            if op == "selp.f32" and x.strip().startswith("0f"):
                R[ops[0]] = G.const(_imm(x))
            else:
                R[ops[0]] = self.val(th, x)
            return
        if op == "and.pred":
            R[ops[0]] = self.val(th, ops[1]) and self.val(th, ops[2])
            return
        # ------------------------------------------------------------ float ops (nodes)
        f2 = {"mul.rn.f32": G.mul, "sub.rn.f32": G.sub, "add.rn.f32": G.add, "div.rn.f32": G.div,
              "max.f32": G.max}
        if op in f2:
            R[ops[0]] = f2[op](self._f(th, ops[1]), self._f(th, ops[2]))
            return
        if op == "fma.rn.f32":
            R[ops[0]] = G.fma(self._f(th, ops[1]), self._f(th, ops[2]), self._f(th, ops[3]))
            return
        if op == "ex2.approx.f32":
            R[ops[0]] = G.ex2(self._f(th, ops[1]))
            return
        if op == self.cvt_op:
            a, b = self._f(th, ops[1]), self._f(th, ops[2])
            R[ops[0]] = (G.cvt(self.fmt, b), G.cvt(self.fmt, a))      # (lo, hi)
            return
        # ------------------------------------------------------------ global memory
        if op == "ld.global.nc.b32":
            a = self.val(th, ops[1].strip("[]").split("+")[0]) + \
                (int(ops[1].strip("[]").split("+")[1]) if "+" in ops[1] else 0)
            if a % 4:
                _err("misaligned q load")
            r, c = self._decode("q", a, 4)
            R[ops[0]] = (G.leaf("q", r, c), G.leaf("q", r, c + 1))
            return
        if op == "cp.async.cg.shared.global":
            dst, src, size = self.addr(th, ops[0]), self.addr(th, ops[1]), self.val(th, ops[3])
            if (dst - SMEM) % 16 or not 0 <= dst - SMEM <= self.smem_bytes - 16:
                _err("cp.async destination misaligned or outside the dynamic shared memory")
            name = {2: "k", 3: "v"}.get(src >> 40)
            if name is None:
                _err("cp.async from a tensor other than k or v")
            if size == 16:
                if src % 16:
                    _err("cp.async source not 16 byte aligned")
                row, col = self._decode(name, src, 16)
                vals = [G.leaf(name, row, col + x) for x in range(8)]
            elif size == 0:
                vals = [G.node(ZERO16)] * 8
            else:
                _err(f"cp.async src size {size}")
            for x in range(8):
                a = dst + 2 * x
                if self.pending.get(a):
                    _err("two cp.async in flight to one shared cell")
                for (rt, ws, cs) in self.reads.get(a, ()):
                    if rt != th.tid and not self._synced(th, rt, ws, cs):
                        _err(f"cp.async over shared cell {a - SMEM} read by thread {rt} without a "
                             f"barrier (write after read race)")
                self.pending[a] = self.pending.get(a, 0) + 1
            th.open.append((dst, vals))
            return
        if op == "cp.async.commit_group":
            th.groups.append(th.open)
            th.open = []
            return
        if op == "cp.async.wait_group":
            n = int(ops[0])
            done = th.groups[:max(0, len(th.groups) - n)]
            th.groups = th.groups[len(done):]
            for grp in done:
                for dst, vals in grp:
                    for x, v in enumerate(vals):
                        a = dst + 2 * x
                        self.pending[a] -= 1
                        self.reads[a] = []
                        self.sm[a] = (v, th.tid, self.wsync[th.warp], self.csync)
            return
        if op in ("st.shared.f32", "st.shared.u32", "st.shared.v2.f32"):
            a = self.addr(th, ops[0])
            vs = _vec(ops[1]) if ".v2." in op else [ops[1]]
            if a % (4 * len(vs)):
                _err("misaligned shared store")
            for x, v in enumerate(vs):
                self._swrite(th, a + 4 * x, self._f(th, v) if op != "st.shared.u32" else self.val(th, v))
            return
        if op in ("ld.shared.f32", "ld.shared.u32", "ld.shared.v2.f32"):
            a = self.addr(th, ops[1])
            ds = _vec(ops[0]) if ".v2." in op else [ops[0]]
            for x, d in enumerate(ds):
                R[d] = self._sread(th, a + 4 * x, 4)
            return
        if op in ("st.global.f32", "st.global.v2.f32"):
            a = self.addr(th, ops[0])
            vs = _vec(ops[1]) if ".v2." in op else [ops[1]]
            if a >> 40 != 5:
                _err("float store outside the workspace")
            for x, v in enumerate(vs):
                self.ws[a + 4 * x] = self._f(th, v)
            return
        if op in ("ld.global.cg.f32", "ld.global.cg.v2.f32"):
            a = self.addr(th, ops[1])
            ds = _vec(ops[0]) if ".v2." in op else [ops[0]]
            for x, d in enumerate(ds):
                if a + 4 * x not in self.ws:
                    _err("workspace read of a value no program stored")
                R[d] = self.ws[a + 4 * x]
            return
        if op == "st.global.b32":
            a = self.addr(th, ops[0])
            lo, hi = self.pair(th, ops[1])
            r, c = self._decode("o", a, 4)
            for cc, v in ((c, lo), (c + 1, hi)):
                if (r, cc) in self.out:
                    _err(f"o[{r}, {cc}] stored twice")
                self.out[(r, cc)] = v
            return
        if op == "atom.global.add.u32":
            a = self.addr(th, ops[1])
            if a >> 40 != 6:
                _err("atomic outside the tickets")
            old = self.tickets.get(a, 0)
            self.tickets[a] = old + self.val(th, ops[2])
            R[ops[0]] = old
            return
        if op == "atom.global.exch.b32":
            a = self.addr(th, ops[1])
            R[ops[0]] = self.tickets.get(a, 0)
            self.tickets[a] = self.val(th, ops[2])
            return
        if op == "membar.gl":
            return
        _err(f"instruction not modelled: {line}")

    def _f(self, th, tok):
        tok = tok.strip()
        if tok.startswith("0f"):
            return self.G.const(_imm(tok))
        v = self.val(th, tok)
        if not isinstance(v, int) or tok.startswith("%r") or tok.startswith("%rd"):
            _err(f"{tok} used as a float")
        return v

    # ---------------------------------------------------------------- warp collectives
    def _collective(self, lanes, op, ops, line):
        G = self.G
        if op == "bar.warp.sync":
            self.wsync[lanes[0].warp] += 1
            return
        if op == "shfl.sync.bfly.b32":
            src = [self._f(th, ops[1]) for th in lanes]
            dist = self.val(lanes[0], ops[2])
            for th in lanes:
                th.R[ops[0]] = src[th.lane ^ dist]
            return
        if op.startswith("ldmatrix"):
            trans = ".trans" in op
            if ".x4" not in op or ".b16" not in op:
                _err(f"ldmatrix form {op}")
            dsts = _vec(ops[0])
            rows = []
            for th in lanes:
                a = self.addr(th, ops[1])
                if (a - SMEM) % 16:
                    _err("ldmatrix row address not 16 byte aligned")
                rows.append([self._sread(th, a + 2 * x, 2) for x in range(8)])
            for th in lanes:
                t = th.lane
                for j in range(4):
                    M = rows[8 * j: 8 * j + 8]
                    if trans:
                        v = (M[2 * (t % 4)][t // 4], M[2 * (t % 4) + 1][t // 4])
                    else:
                        v = (M[t // 4][2 * (t % 4)], M[t // 4][2 * (t % 4) + 1])
                    th.R[dsts[j]] = v
            return
        if op == self.mma_op:
            Dr, Ar, Br, Cr = (_vec(x) for x in ops)
            A = [[None] * 16 for _ in range(16)]
            B = [[None] * 8 for _ in range(16)]
            C = [[None] * 8 for _ in range(16)]
            for th in lanes:
                g, t = th.lane >> 2, th.lane & 3
                a = [self.pair(th, x) for x in Ar]
                for r, (ro, ko) in enumerate(((0, 0), (8, 0), (0, 8), (8, 8))):
                    A[g + ro][2 * t + ko], A[g + ro][2 * t + ko + 1] = a[r]
                b = [self.pair(th, x) for x in Br]
                for r, ko in enumerate((0, 8)):
                    B[2 * t + ko][g], B[2 * t + ko + 1][g] = b[r]
                c = [self._f(th, x) for x in Cr]
                for r, (ro, co) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                    C[g + ro][2 * t + co] = c[r]
            for th in lanes:
                g, t = th.lane >> 2, th.lane & 3
                for r, (ro, co) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                    i, j = g + ro, 2 * t + co
                    th.R[Dr[r]] = G.mma(C[i][j], [(A[i][k], B[k][j]) for k in range(16)])
            return
        _err(f"collective not modelled: {line}")


# ====================================================================== the declared order

def expected(G: Graph, fmt: str, D: int, W: int, N: int, C: int, R: int, scale2: int,
             group: int = 16) -> Dict[Tuple[int, int], int]:
    """The declared order (decode.py docstring, steps 1 to 5) as expression nodes, built without
    the generator: {(row, col): node} for rows < R, cols < D."""
    S = -(-N // C)
    NEG, Z0 = G.const(NEG_INF_BITS), G.const(0)
    Z = G.node(ZERO16)
    sc = G.const(scale2)
    q = lambda r, c: G.leaf("q", r, c)

    def chunk(s):
        j0, j1 = s * C, min(s * C + C, N)
        ng = -(-(j1 - j0) // group)
        per_warp = []
        for w in range(W):
            m = {r: NEG for r in range(R)}
            l = {(r, t): Z0 for r in range(R) for t in range(4)}
            acc = {(r, d): Z0 for r in range(R) for d in range(D)}
            for gi in range(w, ng, W):
                keys = [j0 + group * gi + u for u in range(group)]
                valid = [kk < j1 for kk in keys]
                for r in range(R):
                    s_ = []
                    for u, kk in enumerate(keys):
                        if not valid[u]:
                            s_.append(NEG)
                            continue
                        dot = Z0
                        for st in range(D // 16):
                            dot = G.mma(dot, [(q(r, 16 * st + t), G.leaf("k", kk, 16 * st + t))
                                              for t in range(16)])
                        s_.append(G.mul(dot, sc))
                    mn = m[r]
                    for x in s_:
                        mn = G.max(mn, x)
                    alpha = G.ex2(G.sub(m[r], mn))
                    m[r] = mn
                    p = [G.ex2(G.sub(x, mn)) for x in s_]
                    for t in range(4):
                        ps = G.add(G.add(G.add(p[2 * t], p[2 * t + 1]), p[8 + 2 * t]), p[9 + 2 * t])
                        l[(r, t)] = G.fma(l[(r, t)], alpha, ps)
                    pc = [G.cvt(fmt, x) for x in p]
                    for d in range(D):
                        a = G.mul(acc[(r, d)], alpha)
                        acc[(r, d)] = G.mma(a, [(pc[u], G.leaf("v", keys[u], d) if valid[u] else Z)
                                                for u in range(group)])
            lr = {r: G.add(G.add(l[(r, 0)], l[(r, 1)]), G.add(l[(r, 2)], l[(r, 3)])) for r in range(R)}
            per_warp.append((m, lr, acc))
        return combine(per_warp)

    def combine(parts):
        out = {}
        for r in range(R):
            M = NEG
            for m, _, _ in parts:
                M = G.max(M, m[r])
            wts = [G.ex2(G.sub(m[r], M)) for m, _, _ in parts]
            L = Z0
            for (m, l, _), wt in zip(parts, wts):
                L = G.fma(l[r], wt, L)
            out[r] = (M, L, {})
            for d in range(D):
                O = Z0
                for (_, _, acc), wt in zip(parts, wts):
                    O = G.fma(acc[(r, d)], wt, O)
                out[r][2][d] = O
        return out

    chunks = [chunk(s) for s in range(S)]
    if S == 1:
        fin = chunks[0]
    else:
        parts = [({r: c[r][0] for r in range(R)}, {r: c[r][1] for r in range(R)},
                  {(r, d): c[r][2][d] for r in range(R) for d in range(D)}) for c in chunks]
        fin = combine(parts)
    res = {}
    for r in range(R):
        M, L, O = fin[r]
        for d in range(D):
            res[(r, d)] = G.cvt(fmt, G.div(O[d], L))
    return res


def check(ptx: str, D: int, dtype: str, W: int, smem_bytes: int, C: Optional[int] = None,
          N: Optional[int] = None, R: int = 5, T: int = 1) -> Dict:
    """Validate the PTX of one compile: a launch with ragged chunks (S = 3, the last one partly
    filled, warps with several steps and warps with none), R query rows, T positions per head, a
    padded layout and batch index 1 of 2; programs in ascending and descending order."""
    t0 = time.perf_counter()
    fmt = {"bfloat16": "bf16", "float16": "f16"}[dtype]
    C = C or 16 * W * 3
    N = N or 2 * C + 16 * W + 5
    S = -(-N // C)
    F = -(-R // T)
    sqi, sof_pad = D + 8, 16
    p = {"N": N, "R": R, "T": T, "C": C, "S": S, "nb1": 1, "nb2": 2,
         "scale2": f32_bits(0.08838834764831845 * 1.4426950408889634),
         "sqi": sqi if T > 1 else 0, "sqf": (T * sqi + sof_pad) if T > 1 else D + 8,
         "skj": D + 16, "svj": D + 24, "soi": sqi if T > 1 else 0,
         "sof": (T * sqi + 2 * sof_pad) if T > 1 else D + 4}
    p.update(sq0=0, sq1=0, sq2=F * p["sqf"] + 64, sk0=0, sk1=0, sk2=N * p["skj"] + 32,
             sv0=0, sv1=0, sv2=N * p["svj"] + 32, so0=0, so1=0, so2=F * p["sof"] + 64)
    outs = []
    for order in (list(range(S)), list(range(S))[::-1]):
        G = Graph() if not outs else outs[0][1]
        run = Run(ptx, dtype, D, W, p, 1, smem_bytes, G)
        for cta in order:
            run.run_cta(cta)
        if any(run.tickets.values()):
            _err(f"tickets not reset after the merge: {run.tickets}")
        want = {(r, d) for r in range(R) for d in range(D)}
        if set(run.out) != want:
            miss = sorted(want - set(run.out))[:4]
            extra = sorted(set(run.out) - want)[:4]
            _err(f"stored outputs differ from rows < R x cols < D (missing {miss}, extra {extra})")
        outs.append((run.out, G, run.steps))
    (o1, G, _), (o2, _, _) = outs
    if o1 != o2:
        _err("the merge result depends on which program finished last")
    exp = expected(G, fmt, D, W, N, C, R, p["scale2"])
    bad = [k for k in exp if exp[k] != o1[k]]
    if bad:
        r, d = bad[0]
        _err(f"o[{r}, {d}] does not compute the declared order ({len(bad)} of {len(exp)} outputs "
             f"differ)")
    return {"N": N, "C": C, "S": S, "R": R, "T": T, "outputs": len(exp), "nodes": len(G.nodes),
            "seconds": round(time.perf_counter() - t0, 2)}
