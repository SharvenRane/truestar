"""A lockstep CPU interpreter of the LLVM IR subset Kiln emits, so the tests can run the emitted
text itself (not a second model of it) before any AMD GPU exists.

Every work item of every work group runs at once as one numpy lane: values are arrays over the
flattened (group, item) axis. That is exact for Kiln's IR because its control flow is uniform except
for masked store blocks (a conditional branch to a block that only stores and branches to the join
block), which run as stores under the branch mask. Anything else that diverges raises.

Semantics are IEEE single precision in numpy (float32 add, sub, mul, div and sqrt round to nearest
even and keep subnormals on x86 and arm64 hosts with default floating point state); ``llvm.fma.f32``
is the exact `spec.fma32`. ``ds.bpermute`` reads the source lane inside the same hardware wave of
the given size; the barrier is a no op because every LDS store of a step finishes before the next
instruction. Integers are kept in int64 and wrapped to their width after each operation.

Only the forms Kiln prints are parsed; the interpreter is a test instrument, not an LLVM.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from ..spec import fma32


class SimError(Exception):
    """The IR used a form the interpreter does not model, or diverged outside a masked store."""


def _wrap(x, bits):
    m = (1 << bits)
    x = np.asarray(x, dtype=np.int64) & (m - 1)
    if bits == 1:
        return x.astype(bool)
    return np.where(x >= (m >> 1), x - m, x) if bits in (32, 64) else x


def _f32(bits_i64):
    return np.asarray(np.asarray(bits_i64, dtype=np.int64) & 0xFFFFFFFF, dtype=np.uint32).view(np.float32)


def _bits(f):
    return np.asarray(f, dtype=np.float32).view(np.uint32).astype(np.int64)


@dataclass
class Fn:
    """A parsed kernel: name, (param, type) list, blocks by label in order, work group size and the
    LDS arrays (name: float count)."""
    name: str
    params: List[Tuple[str, str]]
    blocks: Dict[str, List[str]]
    order: List[str]
    threads: int
    lds: Dict[str, int] = field(default_factory=dict)


def parse(ir: str) -> Fn:
    """The kernel of Kiln IR text.

    Args:
        ir: the module text.

    Raises:
        SimError: when the text has no ``amdgpu_kernel`` definition.
    """
    lds = {}
    for m in re.finditer(r"^@(\w+) = internal unnamed_addr addrspace\(3\) global \[(\d+) x float\]", ir, re.M):
        lds[m.group(1)] = int(m.group(2))
    m = re.search(r"^define amdgpu_kernel void @(\w+)\((.*)\) #0 \{$", ir, re.M)
    if not m:
        raise SimError("no kernel definition")
    params = []
    for p in m.group(2).split(", "):
        ty, name = p.rsplit(" ", 1)
        params.append((name[1:], "ptr" if ty.startswith("ptr") else ty))
    wg = re.search(r'"amdgpu-flat-work-group-size"="(\d+),(\d+)"', ir)
    body = ir[m.end():ir.index("\n}", m.end())]
    blocks: Dict[str, List[str]] = {}
    order: List[str] = []
    cur = None
    for line in body.splitlines():
        if not line.strip():
            continue
        if not line.startswith(" "):
            cur = line.rstrip(":")
            blocks[cur] = []
            order.append(cur)
        else:
            blocks[cur].append(line.strip())
    return Fn(m.group(1), params, blocks, order, int(wg.group(1)), lds)


class Machine:
    """One launch: ``run(fn, args, grid, wave)`` with ``args`` = {param: int or flat numpy array}."""

    def __init__(self, fn: Fn, args: Dict, grid: Tuple[int, int], wave: int):
        self.fn, self.args, self.wave = fn, args, wave
        gx, gy = grid
        T = fn.threads
        n = gx * gy * T
        g = np.arange(n, dtype=np.int64)
        self.tid = g % T
        wgid = g // T
        self.wgx, self.wgy = wgid % gx, wgid // gx
        self.wg = wgid
        self.n, self.T, self.groups = n, T, gx * gy
        self.v: Dict[str, object] = {}
        self.mem: Dict[str, np.ndarray] = {}
        for name, ty in fn.params:
            if ty == "ptr":
                self.mem[name] = args[name]
            else:
                self.v["%" + name] = np.int64(args[name])
        self.lds = {k: np.full((self.groups, sz), np.nan, dtype=np.float32) for k, sz in fn.lds.items()}

    # ------------------------------------------------------------------ operands
    def val(self, tok: str, ty: str):
        """The value of an operand: a defined name, true or false, or a constant of type ``ty``.

        Args:
            tok: the operand text.
            ty: its LLVM type text.
        """
        tok = tok.strip()
        if tok.startswith("%"):
            if tok not in self.v:
                raise SimError(f"use of undefined {tok}")
            return self.v[tok]
        if tok == "true":
            return np.bool_(True)
        if tok == "false":
            return np.bool_(False)
        if ty == "float":
            if tok.startswith("0x"):
                d = struct.unpack("<d", struct.pack("<Q", int(tok[2:], 16)))[0]
                return np.float32(d)
            return np.float32(float(tok))
        return np.int64(int(tok))

    def _set(self, name: str, value) -> None:
        self.v[name] = value

    # ------------------------------------------------------------------ execution
    def run(self) -> None:
        """Execute from the entry block to ``ret void``.

        Raises:
            SimError: on divergence outside a masked store block or any unmodelled form.
        """
        fn = self.fn
        label, prev = fn.order[0], None
        steps = 0
        while True:
            steps += 1
            if steps > 1_000_000:
                raise SimError("step limit")
            ins = fn.blocks[label]
            # phis read the predecessor's values all at once
            phis = []
            i = 0
            while i < len(ins) and " = phi " in ins[i]:
                phis.append(ins[i])
                i += 1
            new = {}
            for p in phis:
                dst, rest = p.split(" = phi ", 1)
                ty, arms = rest.split(" ", 1)
                for a, b in re.findall(r"\[ ([^,]+), %(\w+) \]", arms):
                    if b == prev:
                        new[dst] = self.val(a, ty)
                        break
                else:
                    raise SimError(f"phi {dst} has no arm for {prev}")
            self.v.update(new)
            for line in ins[i:-1]:
                self.exec(line, None)
            term = ins[-1]
            if term == "ret void":
                return
            m = re.fullmatch(r"br label %(\w+)", term)
            if m:
                prev, label = label, m.group(1)
                continue
            m = re.fullmatch(r"br i1 (\S+), label %(\w+), label %(\w+)", term)
            if not m:
                raise SimError(f"terminator {term}")
            c = np.broadcast_to(np.asarray(self.val(m.group(1), "i1"), dtype=bool), (self.n,))
            yes, no = m.group(2), m.group(3)
            if c.all():
                prev, label = label, yes
            elif not c.any():
                prev, label = label, no
            else:
                blk = fn.blocks[yes]
                if blk[-1] != f"br label %{no}" or not all(x.startswith("store ") for x in blk[:-1]):
                    raise SimError(f"divergent branch to {yes}, which is not a masked store block")
                for line in blk[:-1]:
                    self.exec(line, c)
                prev, label = yes, no

    def exec(self, line: str, mask) -> None:
        """Execute one non terminator instruction.

        Args:
            line: the instruction text.
            mask: None, or the lanes a masked store block runs on.
        """
        if line.startswith("store "):
            return self.store(line, mask)
        if line.startswith("fence ") or line == "call void @llvm.amdgcn.s.barrier()":
            return None
        if line.startswith("call void "):
            raise SimError(line)
        dst, rhs = line.split(" = ", 1)
        self._set(dst, self.compute(rhs))
        return None

    def compute(self, rhs: str):
        """The value of an instruction's right hand side.

        Args:
            rhs: the text after ``%name = ``.
        """
        op, rest = rhs.split(" ", 1)
        if op in ("fadd", "fsub", "fmul", "fdiv"):
            _, a, b = re.fullmatch(r"(float) (\S+), (\S+)", rest).groups()
            x, y = self.val(a, "float"), self.val(b, "float")
            with np.errstate(all="ignore"):
                r = {"fadd": np.add, "fsub": np.subtract, "fmul": np.multiply, "fdiv": np.divide}[op](
                    np.float32(x) if np.isscalar(x) else x, y)
            return np.asarray(r, dtype=np.float32)
        if op == "fneg":
            a = rest.split(" ", 1)[1]
            return _f32(_bits(self.val(a, "float")) ^ 0x80000000)
        if op == "fcmp":
            pred, _, a, b = re.fullmatch(r"(\w+) (float) (\S+), (\S+)", rest).groups()
            x, y = np.asarray(self.val(a, "float")), np.asarray(self.val(b, "float"))
            with np.errstate(all="ignore"):
                f = {"olt": np.less, "ole": np.less_equal, "ogt": np.greater, "oge": np.greater_equal,
                     "oeq": np.equal}.get(pred)
                if f is not None:
                    return f(x, y)
                if pred == "une":
                    return np.not_equal(x, y)
                if pred == "uno":
                    return np.isnan(x) | np.isnan(y)
            raise SimError(f"fcmp {pred}")
        if op == "icmp":
            pred, ty, a, b = re.fullmatch(r"(\w+) (i\d+) (\S+), (\S+)", rest).groups()
            x, y = np.asarray(self.val(a, ty)), np.asarray(self.val(b, ty))
            if pred in ("ult", "ule", "ugt", "uge"):
                w = int(ty[1:])
                x, y = x & ((1 << w) - 1), y & ((1 << w) - 1)
            f = {"eq": np.equal, "ne": np.not_equal, "slt": np.less, "sle": np.less_equal, "sgt": np.greater,
                 "sge": np.greater_equal, "ult": np.less, "ule": np.less_equal, "ugt": np.greater,
                 "uge": np.greater_equal}[pred]
            return f(x, y)
        if op in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "sdiv", "srem"):
            ty, a, b = re.fullmatch(r"(i\d+) (\S+), (\S+)", rest).groups()
            w = int(ty[1:])
            x, y = np.asarray(self.val(a, ty)), np.asarray(self.val(b, ty))
            if w == 1:
                f = {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor}[op]
                return f(x, y)
            x, y = x.astype(np.int64), y.astype(np.int64)
            if op == "add":
                r = x + y
            elif op == "sub":
                r = x - y
            elif op == "mul":
                r = x * y
            elif op == "and":
                r = x & y
            elif op == "or":
                r = x | y
            elif op == "xor":
                r = x ^ y
            elif op == "shl":
                if np.any((y < 0) | (y >= w)):
                    raise SimError("shift amount out of range (poison)")
                r = x << y
            elif op == "lshr":
                if np.any((y < 0) | (y >= w)):
                    raise SimError("shift amount out of range (poison)")
                r = (x & ((1 << w) - 1)) >> y
            else:
                if np.any(y == 0):
                    raise SimError("division by zero")
                q = np.abs(x) // np.abs(y) * np.sign(x) * np.sign(y)     # truncation toward zero
                r = q if op == "sdiv" else x - q * y
            return _wrap(r, w)
        if op == "select":
            c, ty, a, ty2, b = re.fullmatch(r"i1 (\S+), (\w+) (\S+), (\w+) (\S+)", rest).groups()
            return np.where(np.asarray(self.val(c, "i1"), dtype=bool), self.val(a, ty), self.val(b, ty2))
        if op == "bitcast":
            ty, a, ty2 = re.fullmatch(r"(\w+) (\S+) to (\w+)", rest).groups()
            x = self.val(a, ty)
            if ty == "float" and ty2 == "i32":
                return _wrap(_bits(x), 32)
            if ty == "i32" and ty2 == "float":
                return _f32(x)
            if ty == "i16" and ty2 == "half":
                return np.asarray(np.asarray(x, dtype=np.int64) & 0xFFFF, dtype=np.uint16).view(np.float16)
            raise SimError(f"bitcast {ty} to {ty2}")
        if op == "fpext":
            ty, a, ty2 = re.fullmatch(r"(\w+) (\S+) to (\w+)", rest).groups()
            return np.asarray(self.val(a, ty), dtype=np.float16).astype(np.float32)
        if op == "sitofp":
            ty, a, ty2 = re.fullmatch(r"(\w+) (\S+) to (\w+)", rest).groups()
            return np.asarray(self.val(a, ty), dtype=np.int64).astype(np.float32)
        if op in ("zext", "sext", "trunc"):
            ty, a, ty2 = re.fullmatch(r"(\w+) (\S+) to (\w+)", rest).groups()
            x = np.asarray(self.val(a, ty))
            w1, w2 = int(ty[1:]), int(ty2[1:])
            if op == "zext":
                return x.astype(np.int64) & ((1 << w1) - 1) if w1 > 1 else x.astype(np.int64)
            if op == "sext":
                return x.astype(np.int64)
            return _wrap(x.astype(np.int64), w2)
        if op == "getelementptr":
            m = re.fullmatch(r"(float|i16), ptr addrspace\(1\) %(\w+), i64 (\S+)", rest)
            if m:
                return ("g", m.group(2), np.asarray(self.val(m.group(3), "i64"), dtype=np.int64))
            m = re.fullmatch(r"\[(\d+) x float\], ptr addrspace\(3\) @(\w+), i32 0, i32 (\S+)", rest)
            if m:
                return ("l", m.group(2), np.asarray(self.val(m.group(3), "i32"), dtype=np.int64))
            raise SimError(f"gep {rest}")
        if op == "load":
            m = re.fullmatch(r"(float|i16), ptr addrspace\((1|3)\) (\S+), align \d+", rest)
            ty, ptr = m.group(1), self.v[m.group(3)]
            return self.load(ty, ptr)
        if op == "call":
            return self.call(rest)
        raise SimError(f"unknown instruction {op}")

    def _wg_index(self, idx):
        return np.broadcast_to(idx, (self.n,))

    def load(self, ty: str, ptr):
        """A load from global memory or LDS, bounds checked.

        Args:
            ty: ``float`` or ``i16``.
            ptr: a pointer value (space, buffer, element index).
        """
        space, name, idx = ptr
        idx = self._wg_index(idx)
        if space == "l":
            arr = self.lds[name]
            if np.any((idx < 0) | (idx >= arr.shape[1])):
                raise SimError("LDS read out of bounds")
            return arr[self.wg, idx]
        arr = self.mem[name]
        if np.any((idx < 0) | (idx >= arr.size)):
            raise SimError(f"global read out of bounds in {name}")
        raw = arr[idx]
        if ty == "float":
            return raw.view(np.float32) if raw.dtype == np.uint32 else raw.astype(np.float32)
        return raw.astype(np.int64)

    def store(self, line: str, mask) -> None:
        """A store to global memory or LDS on the masked lanes, bounds checked.

        Args:
            line: the store instruction text.
            mask: None for every lane, else a boolean lane mask.
        """
        m = re.fullmatch(r"store (float|i16) (\S+), ptr addrspace\((1|3)\) (\S+), align \d+", line)
        if not m:
            raise SimError(line)
        ty, vtok, _, ptok = m.groups()
        val = np.broadcast_to(self.val(vtok, ty), (self.n,))
        space, name, idx = self.v[ptok]
        idx = self._wg_index(idx)
        sel = np.ones(self.n, dtype=bool) if mask is None else mask
        if space == "l":
            arr = self.lds[name]
            if np.any((idx[sel] < 0) | (idx[sel] >= arr.shape[1])):
                raise SimError("LDS write out of bounds")
            arr[self.wg[sel], idx[sel]] = val[sel]
            return
        arr = self.mem[name]
        if np.any((idx[sel] < 0) | (idx[sel] >= arr.size)):
            raise SimError(f"global write out of bounds in {name}")
        if ty == "float":
            arr[idx[sel]] = np.asarray(val[sel], dtype=np.float32).view(np.uint32)
        else:
            arr[idx[sel]] = (np.asarray(val[sel], dtype=np.int64) & 0xFFFF).astype(np.uint16)

    def call(self, rest: str):
        """A call to one of the intrinsics Kiln emits.

        Args:
            rest: the text after ``call``.
        """
        m = re.fullmatch(r"(\w+) @([\w.]+)\((.*)\)", rest)
        ret, fname, argtext = m.groups()
        args = [a.strip().split(" ", 1) for a in argtext.split(",")] if argtext else []
        vals = [self.val(t, ty) for ty, t in args]
        if fname == "llvm.amdgcn.workitem.id.x":
            return self.tid
        if fname == "llvm.amdgcn.workgroup.id.x":
            return self.wgx
        if fname == "llvm.amdgcn.workgroup.id.y":
            return self.wgy
        if fname == "llvm.fma.f32":
            return fma32(*vals)
        if fname == "llvm.sqrt.f32":
            with np.errstate(all="ignore"):
                return np.sqrt(np.asarray(vals[0], dtype=np.float32))
        if fname == "llvm.ctlz.i32":
            x = np.asarray(vals[0], dtype=np.int64) & 0xFFFFFFFF
            return np.where(x == 0, 32, 32 - np.frexp(x.astype(np.float64))[1]).astype(np.int64)
        if fname == "llvm.fabs.f32":
            return _f32(_bits(vals[0]) & 0x7FFFFFFF)
        if fname == "llvm.amdgcn.ds.bpermute":
            addr = np.broadcast_to(np.asarray(vals[0], dtype=np.int64), (self.n,))
            data = np.broadcast_to(np.asarray(vals[1], dtype=np.int64), (self.n,))
            lane = (addr >> 2) & (self.wave - 1)
            base = self.wg * self.T + (self.tid - self.tid % self.wave)
            src = base + lane
            if np.any(src >= (self.wg + 1) * self.T):
                raise SimError("bpermute reads an inactive lane of a partial wave")
            return data[src]
        raise SimError(f"call {fname}")


def launch(ir: str, args: Dict, grid: Tuple[int, int], wave: int) -> Dict[str, np.ndarray]:
    """Run the kernel of ``ir`` over ``grid`` work groups; returns the (mutated) buffers.

    Args:
        ir: Kiln IR text.
        args: {param name: int, or a flat uint32 (float) / uint16 (half, bfloat16) numpy array}.
        grid: (x, y) work group counts.
        wave: the hardware wave size the target runs (32 or 64).
    """
    fn = parse(ir)
    M = Machine(fn, args, grid, wave)
    M.run()
    return M.mem
