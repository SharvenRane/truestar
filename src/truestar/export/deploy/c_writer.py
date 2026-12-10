"""Truestar IR to one self contained C99 file: a deploy target that needs no Python, no runtime
library and no framework on the machine that runs it, only a C compiler and libm.

The file holds the verified program (after lower.prepare folded its input independent parts), every
weight as an exact hexadecimal literal, a C API and, under ``-DTS_MAIN``, a command line program:

* ``ts_run(in_dims, inputs, outputs)`` runs the model. Every symbolic dim of the program stays
  symbolic: the symbols are read from the input dims, checked against their ranges and against the
  dims the program fixes, and every buffer is sized from them. ``ts_output_dims`` gives the output
  dims for an input shape, so the caller allocates the outputs.
* ``ts_self_check()`` runs the probe stored in the file (the example input, the float64 reference
  outputs Truestar computed for it, the float32 relative L2 bars and the per element derived bounds
  of the export) and judges the outputs here, on the machine that compiled the file. It is the
  device verification of the deployed file, with nothing but the file and a C compiler.
* ``main`` (``-DTS_MAIN``): ``model --self-check`` (exit 0 pass, 1 fail), ``model --info``, and
  ``model in.tsio out.tsio`` (the TSIO tensor files below).

Arithmetic: every op computes its value in double and stores it in the declared dtype, so a float32
op that IEEE rounds once (add, mul, a comparison) gives the float32 result, and a sum or a
transcendental is at least as accurate as a float32 run. Compiled with ``-DTS_FLOAT64`` the float32
storage becomes double too, and the file computes the program's float64 meaning: Truestar compares
that build with its float64 reference interpreter (the conversion check of the other targets).
The file is compiled with ``-ffp-contract=off``; no fast math.

Out of range indices, a dim that disagrees with the program or a symbol outside its range return a
nonzero code with a message from ``ts_error()``; nothing reads outside a buffer.

TSIO (little endian): 8 bytes ``TSIO0001``, u32 tensor count, then per tensor u32 dtype code
(0 float32, 1 float64, 2 int64, 3 int32, 4 bool as one byte), u32 rank, rank x i64 dims, the data.
``write_tsio`` and ``read_tsio`` below write and read it.

Ops outside the set below are refused naming the node (TS1412); float16 and bfloat16 values too.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..._sympy import sympy, is_a
from ...ir.core import Node, Value, is_const
from .lower import Lowered, LoweringError, pair

T = "c"
PROBE_MAX_BYTES = 256 * 1024   # storage budget of the embedded probe, as for .tstar device probes

_CTYPE = {torch.float32: "f32_t", torch.float64: "double", torch.int64: "int64_t", torch.int32: "int32_t",
          torch.bool: "uint8_t"}
_CODE = {torch.float32: 0, torch.float64: 1, torch.int64: 2, torch.int32: 3, torch.bool: 4}
_NP = {0: np.float32, 1: np.float64, 2: np.int64, 3: np.int32, 4: np.uint8}
_NP_CODE = {np.dtype(np.float32): 0, np.dtype(np.float64): 1, np.dtype(np.int64): 2, np.dtype(np.int32): 3,
            np.dtype(np.bool_): 4, np.dtype(np.uint8): 4}

SUPPORTED = sorted({
    "neg", "exp", "sqrt", "rsqrt", "tanh", "relu", "sigmoid", "silu", "hardsigmoid", "hardswish", "clamp",
    "logical_not", "gelu", "abs", "cos", "sin", "log", "erf", "expm1", "reciprocal", "cast", "frozen",
    "add", "sub", "mul", "div", "pow", "maximum", "minimum", "eq", "ne", "lt", "le", "gt", "ge",
    "logical_and", "logical_or", "where", "full", "full_like", "arange", "triu", "tril",
    "sum", "mean", "amax", "amin", "any", "vector_norm", "softmax", "log_softmax",
    "matmul", "linear", "conv2d", "batch_norm", "layer_norm", "rms_norm", "attention",
    "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d",
    "reshape", "permute", "expand", "select", "slice", "cat", "index_select", "index"})


# ----------------------------------------------------------------------------- TSIO


def _contig(a) -> np.ndarray:
    """a as a C contiguous array of the same shape (np.ascontiguousarray makes a 0-D array 1-D)."""
    a = np.asarray(a)
    return a if a.flags.c_contiguous else a.copy(order="C")


def write_tsio(path: str, arrays: Sequence[np.ndarray]) -> None:
    """Write arrays as a TSIO file (see the module docstring)."""
    with open(path, "wb") as f:
        f.write(b"TSIO0001" + struct.pack("<I", len(arrays)))
        for a in arrays:
            a = _contig(a)
            code = _NP_CODE.get(a.dtype)
            if code is None:
                raise ValueError(f"[TS1412] TSIO has no code for dtype {a.dtype}")
            f.write(struct.pack("<II", code, a.ndim) + struct.pack(f"<{a.ndim}q", *a.shape))
            f.write((a.astype(np.uint8) if code == 4 else a.astype(a.dtype.newbyteorder("<"))).tobytes())


def read_tsio(path: str) -> List[np.ndarray]:
    """Read a TSIO file; bool tensors come back as numpy bool."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:8] != b"TSIO0001":
        raise ValueError(f"[TS1419] {path} is not a TSIO file")
    (n,), p = struct.unpack_from("<I", blob, 8), 12
    out = []
    for _ in range(n):
        code, nd = struct.unpack_from("<II", blob, p)
        p += 8
        dims = struct.unpack_from(f"<{nd}q", blob, p)
        p += 8 * nd
        dt = np.dtype(_NP[code]).newbyteorder("<")
        cnt = int(np.prod(dims)) if nd else 1
        a = np.frombuffer(blob, dt, cnt, p).reshape(dims)
        p += cnt * dt.itemsize
        out.append(a.astype(np.bool_) if code == 4 else a.astype(dt.newbyteorder("=")))
    return out


# ----------------------------------------------------------------------------- dims as C


class _Dims:
    """sympy dim expressions as C int64 expressions over the symbol variables ``S_<name>``."""

    def __init__(self, target_node: Optional[Node] = None):
        self.node = target_node

    def c(self, d) -> str:
        if isinstance(d, int) or (is_a(d, "Basic") and d.is_Integer):
            return f"INT64_C({int(d)})"
        return self._expr(sympy.sympify(d))

    def _expr(self, e) -> str:
        if e.is_Integer:
            return f"INT64_C({int(e)})"
        if e.is_Symbol:
            return f"S_{_ident(str(e))}"
        if e.is_Add:
            num, den = sympy.fraction(sympy.together(e))
            if den != 1:
                raise self._fail(e)
            return "(" + " + ".join(self._expr(a) for a in e.args) + ")"
        if e.is_Mul:
            if any(a.is_Rational and not a.is_Integer for a in e.args):
                raise self._fail(e)
            return "(" + " * ".join(self._expr(a) for a in e.args) + ")"
        if e.is_Pow and e.exp.is_Integer and int(e.exp) >= 0:
            return "(" + " * ".join([self._expr(e.base)] * int(e.exp)) + ")" if int(e.exp) else "INT64_C(1)"
        name = type(e).__name__
        if name in ("floor", "ceiling"):
            num, den = sympy.fraction(sympy.together(e.args[0]))
            if not den.is_Integer:
                raise self._fail(e)
            fn = "ts_floordiv" if name == "floor" else "ts_ceildiv"
            return f"{fn}({self._expr(sympy.expand(num))}, INT64_C({int(den)}))"
        if name == "Mod":
            return f"ts_mod({self._expr(e.args[0])}, {self._expr(e.args[1])})"
        if name in ("Max", "Min"):
            fn = "ts_imax" if name == "Max" else "ts_imin"
            out = self._expr(e.args[0])
            for a in e.args[1:]:
                out = f"{fn}({out}, {self._expr(a)})"
            return out
        raise self._fail(e)

    def _fail(self, e):
        return LoweringError(T, self.node, f"the dim expression {e} has no integer C form")


def _ident(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def _hexf(v: float, f32: bool) -> str:
    if math.isnan(v):
        return "TS_NAN"
    if math.isinf(v):
        return "TS_INF" if v > 0 else "(-TS_INF)"
    return float.hex(float(v))


def _literals(t: torch.Tensor) -> List[str]:
    t = t.detach().cpu().contiguous().reshape(-1)
    if t.dtype == torch.bool:
        return [str(int(x)) for x in t.tolist()]
    if t.dtype in (torch.int64, torch.int32):
        return [f"INT64_C({int(x)})" if t.dtype == torch.int64 else str(int(x)) for x in t.tolist()]
    return [_hexf(x, t.dtype == torch.float32) for x in t.double().tolist()]


def _array(name: str, ctype: str, vals: List[str], const: bool = True) -> str:
    if not vals:
        vals = ["0"]
    lines, row = [], []
    for v in vals:
        row.append(v)
        if len(row) == 8:
            lines.append("  " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("  " + ", ".join(row) + ",")
    return f"static {'const ' if const else ''}{ctype} {name}[{len(vals)}] = {{\n" + "\n".join(lines) + "\n};\n"


PRELUDE = r"""/* Written by truestar export --to c from a verified Truestar program. C99, libm only.
   Build: cc -O2 -std=c99 -ffp-contract=off model.c -lm -o model   (add -DTS_MAIN for the command line)
   -DTS_FLOAT64 computes the program's float64 meaning (float32 storage becomes double). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef TS_FLOAT64
typedef double f32_t;
#else
typedef float f32_t;
#endif
#define TS_NAN ((double)NAN)
#define TS_INF ((double)INFINITY)
#define TS_MAXR 8

static char ts_msg[512];
const char *ts_error(void) { return ts_msg; }
static int ts_fail(int code, const char *msg) { snprintf(ts_msg, sizeof ts_msg, "%s", msg); return code; }

static int64_t ts_floordiv(int64_t a, int64_t b) { int64_t q = a / b; if ((a % b != 0) && ((a < 0) != (b < 0))) q--; return q; }
static int64_t ts_ceildiv(int64_t a, int64_t b) { return -ts_floordiv(-a, b); }
static int64_t ts_mod(int64_t a, int64_t b) { int64_t r = a % b; if (r != 0 && ((r < 0) != (b < 0))) r += b; return r; }
static int64_t ts_imax(int64_t a, int64_t b) { return a > b ? a : b; }
static int64_t ts_imin(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t ts_numel(int n, const int64_t *s) { int64_t p = 1; for (int i = 0; i < n; i++) p *= s[i]; return p; }

/* offset of linear index lin of a tensor of shape s (n dims) laid out with strides st */
static int64_t ts_off(int n, const int64_t *s, const int64_t *st, int64_t lin) {
  int64_t off = 0;
  for (int d = n - 1; d >= 0; d--) { if (s[d] > 0) { off += (lin % s[d]) * st[d]; lin /= s[d]; } }
  return off;
}
static void ts_cstr(int n, const int64_t *s, int64_t *st) {
  int64_t p = 1;
  for (int d = n - 1; d >= 0; d--) { st[d] = p; p *= s[d]; }
}
/* strides that read an input of shape is (ni dims) broadcast to the out shape os (no dims) */
static void ts_bst(int no, const int64_t *os, int ni, const int64_t *is, int64_t *st) {
  int64_t cs[TS_MAXR];
  ts_cstr(ni, is, cs);
  for (int d = 0; d < no; d++) {
    int k = d - (no - ni);
    st[d] = (k < 0 || is[k] == 1) ? 0 : cs[k];
    (void)os;
  }
}
/* IEEE 754-2019 maximum and minimum: NaN propagates, -0 < +0 */
static double ts_fmax(double a, double b) {
  if (a != a) return a; if (b != b) return b;
  if (a == 0 && b == 0) return a + b;
  return a > b ? a : b;
}
static double ts_fmin(double a, double b) {
  if (a != a) return a; if (b != b) return b;
  if (a == 0 && b == 0) return -((-a) + (-b));
  return a < b ? a : b;
}
static double ts_clamp_lo(double x, double lo) { double r = (x < lo) ? lo : x; if (x == 0 && lo == 0) r = x + lo; return r; }
static double ts_clamp_hi(double x, double hi) { double r = (x > hi) ? hi : x; if (x == 0 && hi == 0) r = -((-x) + (-hi)); return r; }
static double ts_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static void *ts_alloc(int64_t n, size_t sz) { return malloc((size_t)(n > 0 ? n : 1) * sz); }
"""


# ----------------------------------------------------------------------------- the emitter


class _Emit:
    def __init__(self, low: Lowered):
        self.low = low
        self.body: List[str] = []
        self.consts: List[str] = []
        self.var: Dict[str, str] = {}
        self.ctype: Dict[str, str] = {}
        self.node: Optional[Node] = None
        self.tmp = 0

    # -- helpers
    def fail(self, why: str):
        return LoweringError(T, self.node, why)

    def dims(self, v: Value) -> List[str]:
        D = _Dims(self.node)
        return [D.c(d) for d in v.type.shape]

    def ct(self, v: Value) -> str:
        if v.type.dtype not in _CTYPE:
            raise self.fail(f"%{v.name} has dtype {v.type.dtype}; the C target takes float32, float64, int64, "
                            "int32 and bool")
        return _CTYPE[v.type.dtype]

    def isf(self, v: Value) -> bool:
        return v.type.dtype in (torch.float32, torch.float64)

    def w(self, line: str) -> None:
        self.body.append("  " + line)

    def name(self) -> str:
        self.tmp += 1
        return f"t{self.tmp}"

    def shape_arr(self, v: Value, nm: str) -> str:
        ds = self.dims(v)
        return f"int64_t {nm}[TS_MAXR] = {{{', '.join(ds) or '0'}}};"

    def load(self, v: Value, off: str, as_float: bool) -> str:
        e = f"{self.var[v.name]}[{off}]"
        return f"(double){e}" if as_float else f"(int64_t){e}"

    def numel(self, v: Value) -> str:
        ds = self.dims(v)
        return "(" + " * ".join(ds) + ")" if ds else "INT64_C(1)"

    def same_shape(self, a: Value, b: Value) -> bool:
        if a.type.rank != b.type.rank:
            return False
        return all(sympy.simplify(sympy.sympify(x) - sympy.sympify(y)) == 0
                   for x, y in zip(a.type.shape, b.type.shape))

    def scalar(self, v: Value) -> bool:
        return all(is_const(d) and int(d) == 1 for d in v.type.shape)

    # -- elementwise over broadcast operands
    def elementwise(self, out: Value, ops: Sequence[Value], expr_fn, as_float: bool) -> None:
        R = out.type.rank
        y = self.var[out.name]
        self.w("{")
        self.w(f"  {self.shape_arr(out, 'os')} int64_t n = {self.numel(out)};")
        idx = []
        for k, v in enumerate(ops):
            if self.same_shape(v, out):
                idx.append("i")
            elif self.scalar(v):
                idx.append("0")
            else:
                self.w(f"  {self.shape_arr(v, f'is{k}')} int64_t s{k}[TS_MAXR]; ts_bst({R}, os, {v.type.rank}, is{k}, s{k});")
                idx.append(f"ts_off({R}, os, s{k}, i)")
        args = [self.load(v, o, as_float) for v, o in zip(ops, idx)]
        self.w(f"  for (int64_t i = 0; i < n; i++) {y}[i] = ({self.ct(out)})({expr_fn(*args)});")
        self.w("}")

    # -- strided gather: out[i] = x[base + sum idx_d * st_d]
    def gather_view(self, out: Value, x: Value, strides: List[str], base: str) -> None:
        R = out.type.rank
        self.w("{")
        self.w(f"  {self.shape_arr(out, 'os')} int64_t n = {self.numel(out)};")
        self.w(f"  {self.shape_arr(x, 'is')} int64_t xs[TS_MAXR]; ts_cstr({x.type.rank}, is, xs);")
        self.w(f"  int64_t st[TS_MAXR] = {{{', '.join(strides) or '0'}}}; int64_t base = {base};")
        self.w(f"  for (int64_t i = 0; i < n; i++) {self.var[out.name]}[i] = {self.var[x.name]}[base + ts_off({R}, os, st, i)];")
        self.w("}")

    # -- reductions: for each kept element, visit the reduced elements
    def reduce_loops(self, x: Value, red: Sequence[int], init: str, step: str, fin: str, out: Value,
                     acc_t: str = "double") -> None:
        R = x.type.rank
        keep = [d for d in range(R) if d not in red]
        self.w("{")
        self.w(f"  {self.shape_arr(x, 'is')} int64_t xs[TS_MAXR]; ts_cstr({R}, is, xs);")
        self.w(f"  int64_t ks[TS_MAXR] = {{{', '.join(f'is[{d}]' for d in keep) or '0'}}};"
               f" int64_t kt[TS_MAXR] = {{{', '.join(f'xs[{d}]' for d in keep) or '0'}}};")
        self.w(f"  int64_t rs[TS_MAXR] = {{{', '.join(f'is[{d}]' for d in red) or '0'}}};"
               f" int64_t rt[TS_MAXR] = {{{', '.join(f'xs[{d}]' for d in red) or '0'}}};")
        self.w(f"  int64_t no = ts_numel({len(keep)}, ks), nr = ts_numel({len(red)}, rs);")
        self.w("  for (int64_t o = 0; o < no; o++) {")
        self.w(f"    int64_t b = ts_off({len(keep)}, ks, kt, o); {acc_t} acc = {init};")
        self.w(f"    for (int64_t r = 0; r < nr; r++) {{ double v = (double){self.var[x.name]}[b + ts_off({len(red)}, rs, rt, r)]; {step} }}")
        self.w(f"    {self.var[out.name]}[o] = ({self.ct(out)})({fin});")
        self.w("  }")
        self.w("}")

    # -- the program
    def run(self) -> str:
        low = self.low
        for i, v in enumerate(low.inputs):
            self.var[v.name] = f"in{i}"
        for k, (nm, t) in enumerate(sorted(low.consts.items())):
            if t.dtype not in _CTYPE:
                raise LoweringError(T, None, f"constant %{nm} has dtype {t.dtype}; the C target takes float32, "
                                             "float64, int64, int32 and bool")
            cname = f"k{k}"
            self.consts.append(_array(cname, _CTYPE[t.dtype], _literals(t)))
            self.var[nm] = f"(({_CTYPE[t.dtype]} *){cname})"
        last: Dict[str, int] = {}
        for j, n in enumerate(low.nodes):
            for i in n.inputs:
                if i is not None:
                    last[i.name] = j
        outs = {v.name for v in low.outputs}
        owned: List[str] = []
        for j, n in enumerate(low.nodes):
            self.node = n
            if n.op not in SUPPORTED:
                raise self.fail(f"op {n.op} has no C lowering (C target ops: {', '.join(SUPPORTED)})")
            if n.extra_outputs:
                raise self.fail("ops with several outputs have no C lowering")
            o = n.output
            vn = f"v{j}"
            self.var[o.name] = vn
            self.w(f"/* %{o.name} = {n.op}{' at ' + n.source[:80] if n.source else ''} */")
            self.w(f"{self.ct(o)} *{vn} = ({self.ct(o)} *)ts_alloc({self.numel(o)}, sizeof({self.ct(o)}));")
            self.w(f"if (!{vn}) {{ rc = ts_fail(2, \"out of memory\"); goto done; }}")
            owned.append(vn)
            self.op(n)
            for i in n.inputs:
                if i is not None and last.get(i.name) == j and i.name not in outs and \
                        self.var[i.name].startswith("v") and self.var[i.name] in owned:
                    self.w(f"free({self.var[i.name]}); {self.var[i.name]} = NULL;")
        return "\n".join(self.body)

    def op(self, n: Node) -> None:  # noqa: C901 (one branch per op)
        op, a = n.op, n.attrs
        o = n.output
        xs = list(n.inputs)
        x = xs[0] if xs else None
        fo = self.isf(o)
        if op not in SUPPORTED:
            raise self.fail(f"op {op} has no C lowering (C target ops: {', '.join(SUPPORTED)})")
        for v in [o] + [i for i in xs if i is not None]:
            self.ct(v)
            if v.type.rank > 8:
                raise self.fail(f"%{v.name} has rank {v.type.rank}; the C target takes up to 8")
        unary = {
            "neg": lambda p: f"-{p}", "exp": lambda p: f"exp({p})", "sqrt": lambda p: f"sqrt({p})",
            "rsqrt": lambda p: f"1.0 / sqrt({p})", "tanh": lambda p: f"tanh({p})",
            "sigmoid": lambda p: f"ts_sigmoid({p})", "silu": lambda p: f"{p} * ts_sigmoid({p})",
            "hardsigmoid": lambda p: f"ts_clamp_hi(ts_clamp_lo({p} + 3.0, 0.0), 6.0) / 6.0",
            "hardswish": lambda p: f"{p} * ts_clamp_hi(ts_clamp_lo({p} + 3.0, 0.0), 6.0) / 6.0",
            "cos": lambda p: f"cos({p})", "sin": lambda p: f"sin({p})", "log": lambda p: f"log({p})",
            "erf": lambda p: f"erf({p})", "expm1": lambda p: f"expm1({p})", "reciprocal": lambda p: f"1.0 / {p}",
        }
        if op in unary:
            self.elementwise(o, [x], unary[op], True)
            return
        if op in ("frozen", "reshape"):
            self.w(f"memcpy({self.var[o.name]}, {self.var[x.name]}, (size_t){self.numel(o)} * sizeof({self.ct(o)}));")
            return
        if op == "relu":
            self.elementwise(o, [x], lambda p: f"({p} <= 0 ? 0 : {p})", self.isf(x))
            return
        if op == "abs":
            self.elementwise(o, [x], (lambda p: f"fabs({p})") if self.isf(x) else (lambda p: f"({p} < 0 ? -{p} : {p})"),
                             self.isf(x))
            return
        if op == "logical_not":
            self.elementwise(o, [x], lambda p: f"!({p})", self.isf(x))
            return
        if op == "gelu":
            if a.get("approximate", "none") == "tanh":
                k = float.hex(math.sqrt(2.0 / math.pi))
                c3 = float.hex(0.044715)
                self.elementwise(o, [x], lambda p: f"0.5 * {p} * (1.0 + tanh({k} * ({p} + {c3} * {p} * {p} * {p})))", True)
            else:
                k = float.hex(math.sqrt(2.0))
                self.elementwise(o, [x], lambda p: f"0.5 * {p} * (1.0 + erf({p} / {k}))", True)
            return
        if op == "clamp":
            lo, hi = a.get("min"), a.get("max")
            if fo:
                def f(p):
                    e = p
                    if lo is not None:
                        e = f"ts_clamp_lo({e}, {_hexf(float(lo), False)})"
                    if hi is not None:
                        e = f"ts_clamp_hi({e}, {_hexf(float(hi), False)})"
                    return e
            else:
                def f(p):
                    e = p
                    if lo is not None:
                        e = f"ts_imax({e}, INT64_C({int(lo)}))"
                    if hi is not None:
                        e = f"ts_imin({e}, INT64_C({int(hi)}))"
                    return e
            self.elementwise(o, [x], f, fo)
            return
        if op == "cast":
            if a.get("profile"):
                raise self.fail("a device precision profile cast has no C lowering")
            if o.type.dtype == torch.bool:
                self.elementwise(o, [x], lambda p: f"({p} != 0)", self.isf(x))
            elif fo:
                self.elementwise(o, [x], lambda p: p, True)
            elif self.isf(x):
                self.elementwise(o, [x], lambda p: f"({p} != {p} ? 0 : (int64_t)({p}))", True)
            else:
                self.elementwise(o, [x], lambda p: p, False)
            return
        binary = {"add": "{} + {}", "sub": "{} - {}", "mul": "{} * {}", "eq": "{} == {}", "ne": "{} != {}",
                  "lt": "{} < {}", "le": "{} <= {}", "gt": "{} > {}", "ge": "{} >= {}",
                  "logical_and": "({} != 0) && ({} != 0)", "logical_or": "({} != 0) || ({} != 0)"}
        if op in binary or op in ("div", "pow", "maximum", "minimum"):
            fl = any(i is not None and self.isf(i) for i in xs) or op in ("div",)
            if op == "div":
                f = lambda p, q: f"{p} / {q}"  # noqa: E731
            elif op == "pow":
                if not fl:
                    raise self.fail("integer pow has no C lowering")
                f = lambda p, q: f"pow({p}, {q})"  # noqa: E731
            elif op in ("maximum", "minimum"):
                fn = ("ts_fmax" if op == "maximum" else "ts_fmin") if fl else ("ts_imax" if op == "maximum" else "ts_imin")
                f = lambda p, q: f"{fn}({p}, {q})"  # noqa: E731
            else:
                f = lambda p, q, t=binary[op]: t.format(p, q)  # noqa: E731
            if not fl and op in ("add", "sub", "mul") and o.type.dtype == torch.int32:
                f0 = f
                f = lambda p, q: f"(int32_t)(uint32_t)((uint64_t)({f0(p, q)}))"  # noqa: E731 (int32 wraps)
            self.elementwise(o, xs, f, fl)
            return
        if op == "where":
            c, p, q = xs
            fl = self.isf(p) or self.isf(q)
            self.elementwise(o, [c, p, q], lambda cc, pp, qq: f"({cc} ? {pp} : {qq})", fl)
            return
        if op in ("full", "full_like"):
            val = a["value"]
            lit = _hexf(float(val), False) if fo else (str(int(bool(val))) if o.type.dtype == torch.bool else f"INT64_C({int(val)})")
            self.w(f"for (int64_t i = 0; i < {self.numel(o)}; i++) {self.var[o.name]}[i] = ({self.ct(o)}){lit};")
            return
        if op == "arange":
            D = _Dims(n)
            st, sp = a["start"], a["step"]
            cs = D.c(st) if (is_a(st, "Basic") or isinstance(st, int)) and not isinstance(st, float) else _hexf(float(st), False)
            cp = D.c(sp) if (is_a(sp, "Basic") or isinstance(sp, int)) and not isinstance(sp, float) else _hexf(float(sp), False)
            self.w(f"for (int64_t i = 0; i < {self.numel(o)}; i++) {self.var[o.name]}[i] = ({self.ct(o)})((double)({cs}) + (double)({cp}) * (double)i);"
                   if fo else
                   f"for (int64_t i = 0; i < {self.numel(o)}; i++) {self.var[o.name]}[i] = ({self.ct(o)})(({cs}) + ({cp}) * i);")
            return
        if op in ("triu", "tril"):
            dg = int(a.get("diagonal", 0))
            R = o.type.rank
            cond = f"(j - r >= {dg})" if op == "triu" else f"(j - r <= {dg})"
            self.w("{")
            self.w(f"  {self.shape_arr(o, 'os')} int64_t n = {self.numel(o)};")
            self.w(f"  for (int64_t i = 0; i < n; i++) {{ int64_t j = i % os[{R - 1}], r = (i / os[{R - 1}]) % os[{R - 2}];"
                   f" {self.var[o.name]}[i] = {cond} ? {self.var[x.name]}[i] : 0; }}")
            self.w("}")
            return
        if op in ("sum", "mean", "amax", "amin", "any", "vector_norm"):
            R = x.type.rank
            dims = a.get("dims")
            red = list(range(R)) if dims is None or len(dims) == 0 else sorted({int(d) % max(R, 1) for d in dims})
            if R == 0:
                red = []
            if op == "sum":
                if fo or self.isf(x):
                    self.reduce_loops(x, red, "0.0", "acc += v;", "acc", o)
                else:
                    self.reduce_loops(x, red, "0", "acc += (int64_t)v;", "acc", o, "int64_t")
            elif op == "mean":
                self.reduce_loops(x, red, "0.0", "acc += v;", "acc / (double)nr", o)
            elif op in ("amax", "amin"):
                fn = "ts_fmax" if op == "amax" else "ts_fmin"
                self.reduce_loops(x, red, "NAN", f"acc = (r == 0) ? v : {fn}(acc, v);", "acc", o)
            elif op == "any":
                self.reduce_loops(x, red, "0", "acc = acc || (v != 0);", "acc", o, "int")
            else:
                p = float(a.get("ord", 2.0))
                if p == 2.0:
                    self.reduce_loops(x, red, "0.0", "acc += v * v;", "sqrt(acc)", o)
                elif p == 1.0:
                    self.reduce_loops(x, red, "0.0", "acc += fabs(v);", "acc", o)
                elif p == math.inf:
                    self.reduce_loops(x, red, "0.0", "acc = (r == 0) ? fabs(v) : ts_fmax(acc, fabs(v));", "acc", o)
                else:
                    raise self.fail(f"vector_norm of order {p} has no C lowering")
            return
        if op in ("softmax", "log_softmax"):
            R = x.type.rank
            d = int(a["dim"]) % R
            ce = "e[r] / s" if op == "softmax" else "(double)xv[b + r * dt] - m - log(s)"
            self.w("{")
            self.w(f"  {self.shape_arr(x, 'is')} int64_t xs[TS_MAXR]; ts_cstr({R}, is, xs);")
            self.w(f"  int64_t ks[TS_MAXR] = {{{', '.join(f'is[{k}]' for k in range(R) if k != d) or '0'}}};"
                   f" int64_t kt[TS_MAXR] = {{{', '.join(f'xs[{k}]' for k in range(R) if k != d) or '0'}}};")
            self.w(f"  int64_t no = ts_numel({R - 1}, ks), nd = is[{d}], dt = xs[{d}];")
            self.w(f"  const {self.ct(x)} *xv = {self.var[x.name]}; double *e = (double *)ts_alloc(nd, sizeof(double));")
            self.w("  if (!e) { rc = ts_fail(2, \"out of memory\"); goto done; }")
            self.w("  for (int64_t o = 0; o < no; o++) {")
            self.w(f"    int64_t b = ts_off({R - 1}, ks, kt, o); double m = 0, s = 0;")
            self.w("    for (int64_t r = 0; r < nd; r++) { double v = (double)xv[b + r * dt]; m = r ? ts_fmax(m, v) : v; }")
            self.w("    for (int64_t r = 0; r < nd; r++) { e[r] = exp((double)xv[b + r * dt] - m); s += e[r]; }")
            self.w(f"    for (int64_t r = 0; r < nd; r++) {self.var[o.name]}[b + r * dt] = ({self.ct(o)})({ce});")
            self.w("  }")
            self.w("  free(e);")
            self.w("}")
            return
        if op == "matmul":
            self.matmul(o, xs[0], xs[1])
            return
        if op == "linear":
            xx, w, b = xs
            K = self.dims(w)[1]
            N = self.dims(w)[0]
            bias = f" + (double){self.var[b.name]}[j]" if b is not None else ""
            if b is not None and b.type.rank != 1:
                raise self.fail("linear bias must be 1-D")
            self.w("{")
            self.w(f"  int64_t K = {K}, N = {N}, M = {self.numel(xx)} / (K ? K : 1);")
            self.w(f"  const {self.ct(xx)} *X = {self.var[xx.name]}; const {self.ct(w)} *W = {self.var[w.name]};")
            self.w("  for (int64_t i = 0; i < M; i++) for (int64_t j = 0; j < N; j++) {")
            self.w("    double acc = 0.0; for (int64_t k = 0; k < K; k++) acc += (double)X[i * K + k] * (double)W[j * K + k];")
            self.w(f"    {self.var[o.name]}[i * N + j] = ({self.ct(o)})(acc{bias});")
            self.w("  }")
            self.w("}")
            return
        if op == "conv2d":
            self.conv2d(n, o, xs)
            return
        if op == "batch_norm":
            xx, w, b, mu, var = xs
            R = xx.type.rank
            inner = " * ".join(self.dims(xx)[2:]) or "1"
            self.w("{")
            self.w(f"  int64_t C = {self.dims(xx)[1]}, I = {inner}, n = {self.numel(xx)};")
            self.w(f"  for (int64_t i = 0; i < n; i++) {{ int64_t c = (i / I) % C;")
            e = f"((double){self.var[xx.name]}[i] - (double){self.var[mu.name]}[c]) / sqrt((double){self.var[var.name]}[c] + {_hexf(float(a['eps']), False)})"
            if w is not None:
                e = f"({e}) * (double){self.var[w.name]}[c]"
            if b is not None:
                e = f"({e}) + (double){self.var[b.name]}[c]"
            self.w(f"    {self.var[o.name]}[i] = ({self.ct(o)})({e}); }}")
            self.w("}")
            del R
            return
        if op in ("layer_norm", "rms_norm"):
            xx = xs[0]
            w = xs[1]
            b = xs[2] if op == "layer_norm" else None
            k = len(a["normalized_shape"])
            inner = " * ".join(self.dims(xx)[xx.type.rank - k:]) or "1"
            eps = _hexf(float(a["eps"]), False)
            X = self.var[xx.name]
            self.w("{")
            self.w(f"  int64_t I = {inner}, M = {self.numel(xx)} / (I ? I : 1);")
            self.w("  for (int64_t r = 0; r < M; r++) {")
            self.w(f"    const {self.ct(xx)} *x = {X} + r * I; double mu = 0.0, var = 0.0;")
            if op == "layer_norm":
                self.w("    for (int64_t j = 0; j < I; j++) mu += (double)x[j];")
                self.w("    mu /= (double)I;")
                self.w("    for (int64_t j = 0; j < I; j++) { double d = (double)x[j] - mu; var += d * d; }")
            else:
                self.w("    for (int64_t j = 0; j < I; j++) var += (double)x[j] * (double)x[j];")
            self.w("    var /= (double)I;")
            self.w("    for (int64_t j = 0; j < I; j++) {")
            e = f"((double)x[j] - mu) / sqrt(var + {eps})" if op == "layer_norm" else f"(double)x[j] / sqrt(var + {eps})"
            if w is not None:
                e = f"({e}) * (double){self.var[w.name]}[j]"
            if b is not None:
                e = f"({e}) + (double){self.var[b.name]}[j]"
            self.w(f"      {self.var[o.name]}[r * I + j] = ({self.ct(o)})({e});")
            self.w("    }")
            self.w("  }")
            self.w("}")
            return
        if op == "attention":
            self.attention(n, o, xs)
            return
        if op in ("max_pool2d", "avg_pool2d"):
            self.pool(n, o, x)
            return
        if op == "adaptive_avg_pool2d":
            R = x.type.rank
            self.w("{")
            self.w(f"  {self.shape_arr(x, 'is')} {self.shape_arr(o, 'os')}")
            self.w(f"  int64_t H = is[{R - 2}], W = is[{R - 1}], OH = os[{R - 2}], OW = os[{R - 1}], P = {self.numel(o)} / ((OH * OW) ? OH * OW : 1);")
            self.w("  for (int64_t p = 0; p < P; p++) for (int64_t i = 0; i < OH; i++) for (int64_t j = 0; j < OW; j++) {")
            self.w("    int64_t r0 = (i * H) / OH, r1 = ts_ceildiv((i + 1) * H, OH), c0 = (j * W) / OW, c1 = ts_ceildiv((j + 1) * W, OW);")
            self.w("    double acc = 0.0;")
            self.w(f"    for (int64_t r = r0; r < r1; r++) for (int64_t c = c0; c < c1; c++) acc += (double){self.var[x.name]}[(p * H + r) * W + c];")
            self.w(f"    {self.var[o.name]}[(p * OH + i) * OW + j] = ({self.ct(o)})(acc / (double)((r1 - r0) * (c1 - c0)));")
            self.w("  }")
            self.w("}")
            return
        if op == "permute":
            R = x.type.rank
            perm = [int(d) % R for d in a["dims"]]
            self.gather_view(o, x, [f"xs[{p}]" for p in perm], "0")
            return
        if op == "expand":
            R, r = o.type.rank, x.type.rank
            st = []
            for d in range(R):
                k = d - (R - r)
                st.append("0" if k < 0 else f"(is[{k}] == 1 ? 0 : xs[{k}])")
            self.gather_view(o, x, st, "0")
            return
        if op == "select":
            R = x.type.rank
            d = int(a["dim"]) % R
            idx = a["index"]
            ic = _Dims(n).c(idx) if not isinstance(idx, int) else f"INT64_C({int(idx)})"
            self.gather_view(o, x, [f"xs[{k}]" for k in range(R) if k != d],
                             f"(({ic}) < 0 ? ({ic}) + is[{d}] : ({ic})) * xs[{d}]")
            return
        if op == "slice":
            R = x.type.rank
            d = int(a["dim"]) % R
            D = _Dims(n)
            start, step = a.get("start"), int(a.get("step", 1) or 1)
            sc = "INT64_C(0)" if start is None else D.c(start)
            self.gather_view(o, x, [f"xs[{k}]" if k != d else f"xs[{k}] * {step}" for k in range(R)],
                             f"ts_imin(ts_imax(({sc}) < 0 ? ({sc}) + is[{d}] : ({sc}), 0), is[{d}]) * xs[{d}]")
            return
        if op == "cat":
            d = int(a["dim"]) % o.type.rank
            R = o.type.rank
            self.w("{")
            self.w(f"  {self.shape_arr(o, 'os')} int64_t outer = ts_numel({d}, os), inner = ts_numel({R - d - 1}, os + {d + 1}), at = 0;")
            for v in xs:
                if v is None:
                    continue
                self.w(f"  {{ {self.shape_arr(v, 'is')} int64_t L = is[{d}];")
                self.w(f"    for (int64_t p = 0; p < outer; p++) for (int64_t q = 0; q < L * inner; q++)"
                       f" {self.var[o.name]}[(p * os[{d}] + at) * inner + q] = ({self.ct(o)}){self.var[v.name]}[p * L * inner + q];")
                self.w("    at += L; }")
            self.w("}")
            return
        if op in ("index_select", "index"):
            if op == "index_select":
                xx, ii = xs
                d = int(a["dim"]) % xx.type.rank
            else:
                xx = xs[0]
                tens = [(k, v) for k, v in enumerate(xs[1:]) if v is not None]
                if len(tens) != 1:
                    raise self.fail("index with more than one index tensor has no C lowering")
                d, ii = tens[0]
            if self.isf(ii):
                raise self.fail("a float index tensor has no C lowering")
            R = xx.type.rank
            self.w("{")
            self.w(f"  {self.shape_arr(xx, 'is')} int64_t outer = ts_numel({d}, is), inner = ts_numel({R - d - 1}, is + {d + 1}), L = is[{d}];")
            self.w(f"  int64_t m = {self.numel(ii)};")
            self.w("  for (int64_t q = 0; q < m; q++) {")
            self.w(f"    int64_t k = (int64_t){self.var[ii.name]}[q];")
            self.w(f"    if (k < -L || k >= L) {{ snprintf(ts_msg, sizeof ts_msg, \"TS504: {op} index %lld out of range for a dim of size %lld (node %%{o.name})\", (long long)k, (long long)L); rc = 3; goto done; }}")
            self.w("  }")
            self.w("  for (int64_t p = 0; p < outer; p++) for (int64_t q = 0; q < m; q++) {")
            self.w(f"    int64_t k = (int64_t){self.var[ii.name]}[q]; if (k < 0) k += L;")
            self.w(f"    for (int64_t r = 0; r < inner; r++) {self.var[o.name]}[(p * m + q) * inner + r] = {self.var[xx.name]}[(p * L + k) * inner + r];")
            self.w("  }")
            self.w("}")
            return
        raise self.fail(f"op {op} has no C lowering")

    def matmul(self, o: Value, A: Value, B: Value) -> None:
        ra, rb = A.type.rank, B.type.rank
        if ra == 0 or rb == 0:
            raise self.fail("matmul of a 0-D tensor")
        da, db = self.dims(A), self.dims(B)
        M = da[-2] if ra >= 2 else "INT64_C(1)"
        K = da[-1]
        N = db[-1] if rb >= 2 else "INT64_C(1)"
        ab = da[:-2] if ra >= 2 else []
        bb = db[:-2] if rb >= 2 else []
        ob = self.dims(o)[:max(len(ab), len(bb))]
        nb = len(ob)
        self.w("{")
        self.w(f"  int64_t M = {M}, K = {K}, N = {N};")
        self.w(f"  int64_t ob[TS_MAXR] = {{{', '.join(ob) or '0'}}}; int64_t ab[TS_MAXR] = {{{', '.join(ab) or '0'}}};"
               f" int64_t bb[TS_MAXR] = {{{', '.join(bb) or '0'}}};")
        self.w(f"  int64_t sa[TS_MAXR], sb[TS_MAXR]; ts_bst({nb}, ob, {len(ab)}, ab, sa); ts_bst({nb}, ob, {len(bb)}, bb, sb);")
        self.w(f"  int64_t nb = ts_numel({nb}, ob); double *acc = (double *)ts_alloc(N, sizeof(double));")
        self.w("  if (!acc) { rc = ts_fail(2, \"out of memory\"); goto done; }")
        self.w(f"  const {self.ct(A)} *Av = {self.var[A.name]}; const {self.ct(B)} *Bv = {self.var[B.name]};")
        self.w("  for (int64_t t = 0; t < nb; t++) {")
        self.w(f"    int64_t oa = ts_off({nb}, ob, sa, t) * M * K, obb = ts_off({nb}, ob, sb, t) * K * N;")
        self.w("    for (int64_t i = 0; i < M; i++) {")
        self.w("      for (int64_t j = 0; j < N; j++) acc[j] = 0.0;")
        self.w("      for (int64_t k = 0; k < K; k++) { double av = (double)Av[oa + i * K + k];"
               " for (int64_t j = 0; j < N; j++) acc[j] += av * (double)Bv[obb + k * N + j]; }")
        self.w(f"      for (int64_t j = 0; j < N; j++) {self.var[o.name]}[(t * M + i) * N + j] = ({self.ct(o)})acc[j];")
        self.w("    }")
        self.w("  }")
        self.w("  free(acc);")
        self.w("}")

    def conv2d(self, n: Node, o: Value, xs) -> None:
        x, w, b = xs
        a = n.attrs
        if x.type.rank != 4:
            raise self.fail("conv2d takes a 4-D input")
        sh, sw = pair(a.get("stride", 1))
        ph, pw = pair(a.get("padding", 0))
        dh, dw = pair(a.get("dilation", 1))
        g = int(a.get("groups", 1))
        X, Wt, Y = self.var[x.name], self.var[w.name], self.var[o.name]
        self.w("{")
        self.w(f"  {self.shape_arr(x, 'is')} {self.shape_arr(w, 'ws')} {self.shape_arr(o, 'os')}")
        self.w(f"  int64_t Nn = is[0], C = is[1], H = is[2], W = is[3], O = ws[0], CG = ws[1], KH = ws[2], KW = ws[3], OH = os[2], OW = os[3], G = {g}, OG = O / G;")
        self.w("  for (int64_t nn = 0; nn < Nn; nn++) for (int64_t oc = 0; oc < O; oc++) {")
        self.w("    int64_t gi = oc / OG;")
        self.w("    for (int64_t i = 0; i < OH; i++) for (int64_t j = 0; j < OW; j++) {")
        self.w("      double acc = 0.0;")
        self.w("      for (int64_t c = 0; c < CG; c++) for (int64_t u = 0; u < KH; u++) {")
        self.w(f"        int64_t r = i * {sh} + u * {dh} - {ph}; if (r < 0 || r >= H) continue;")
        self.w("        for (int64_t v = 0; v < KW; v++) {")
        self.w(f"          int64_t q = j * {sw} + v * {dw} - {pw}; if (q < 0 || q >= W) continue;")
        self.w(f"          acc += (double){X}[((nn * C + gi * CG + c) * H + r) * W + q] * (double){Wt}[((oc * CG + c) * KH + u) * KW + v];")
        self.w("        }")
        self.w("      }")
        bias = f" + (double){self.var[b.name]}[oc]" if b is not None else ""
        self.w(f"      {Y}[((nn * O + oc) * OH + i) * OW + j] = ({self.ct(o)})(acc{bias});")
        self.w("    }")
        self.w("  }")
        self.w("  (void)C;")
        self.w("}")

    def pool(self, n: Node, o: Value, x: Value) -> None:
        a = n.attrs
        kh, kw = pair(a["kernel_size"])
        sh, sw = pair(a.get("stride") or a["kernel_size"])
        ph, pw = pair(a.get("padding", 0))
        dh, dw = pair(a.get("dilation", 1)) if n.op == "max_pool2d" else (1, 1)
        R = x.type.rank
        X, Y = self.var[x.name], self.var[o.name]
        self.w("{")
        self.w(f"  {self.shape_arr(x, 'is')} {self.shape_arr(o, 'os')}")
        self.w(f"  int64_t H = is[{R - 2}], W = is[{R - 1}], OH = os[{R - 2}], OW = os[{R - 1}], P = {self.numel(o)} / ((OH * OW) ? OH * OW : 1);")
        self.w("  for (int64_t p = 0; p < P; p++) for (int64_t i = 0; i < OH; i++) for (int64_t j = 0; j < OW; j++) {")
        if n.op == "max_pool2d":
            self.w("    double m = -TS_INF;")
            self.w(f"    for (int64_t u = 0; u < {kh}; u++) {{ int64_t r = i * {sh} + u * {dh} - {ph}; if (r < 0 || r >= H) continue;")
            self.w(f"      for (int64_t v = 0; v < {kw}; v++) {{ int64_t c = j * {sw} + v * {dw} - {pw}; if (c < 0 || c >= W) continue;")
            self.w(f"        m = ts_fmax(m, (double){X}[(p * H + r) * W + c]); }} }}")
            self.w(f"    {Y}[(p * OH + i) * OW + j] = ({self.ct(o)})m;")
        else:
            inc = bool(a.get("count_include_pad", True))
            dov = a.get("divisor_override")
            self.w("    double acc = 0.0;")
            self.w(f"    int64_t h0 = i * {sh} - {ph}, w0 = j * {sw} - {pw};")
            self.w(f"    int64_t h1 = ts_imin(h0 + {kh}, H + {ph}), w1 = ts_imin(w0 + {kw}, W + {pw});")
            self.w(f"    for (int64_t r = ts_imax(h0, 0); r < ts_imin(h1, H); r++) for (int64_t c = ts_imax(w0, 0); c < ts_imin(w1, W); c++) acc += (double){X}[(p * H + r) * W + c];")
            if dov:
                self.w(f"    double dv = (double)({int(dov)});")
            elif inc:
                self.w("    double dv = (double)((h1 - h0) * (w1 - w0));")
            else:
                self.w("    double dv = (double)((ts_imin(h1, H) - ts_imax(h0, 0)) * (ts_imin(w1, W) - ts_imax(w0, 0)));")
            self.w(f"    {Y}[(p * OH + i) * OW + j] = ({self.ct(o)})(acc / dv);")
        self.w("  }")
        self.w("}")

    def attention(self, n: Node, o: Value, xs) -> None:
        q, k, v, mask = (list(xs) + [None] * 4)[:4]
        a = n.attrs
        rq = q.type.rank
        if k.type.rank != rq or v.type.rank != rq or not all(
                self.same_shape_dims(q, k, d) and self.same_shape_dims(q, v, d) for d in range(rq - 2)):
            raise self.fail("attention with broadcast batch dims has no C lowering")
        dq, dk, dv = self.dims(q), self.dims(k), self.dims(v)
        scale = a.get("scale")
        sc = _hexf(float(scale), False) if scale is not None else f"1.0 / sqrt((double){dq[-1]})"
        zero_rows = a.get("masked_rows") == "zero"
        self.w("{")
        self.w(f"  int64_t L = {dq[-2]}, E = {dq[-1]}, S = {dk[-2]}, EV = {dv[-1]}, Bt = {' * '.join(dq[:-2]) or 'INT64_C(1)'};")
        self.w(f"  double sc = {sc}; double *s = (double *)ts_alloc(S, sizeof(double));")
        self.w("  if (!s) { rc = ts_fail(2, \"out of memory\"); goto done; }")
        if mask is not None:
            self.w(f"  int64_t ms_o[TS_MAXR] = {{{', '.join(dq[:-1] + [dk[-2]])}}}; {self.shape_arr(mask, 'ms_i')}"
                   f" int64_t mst[TS_MAXR]; ts_bst({rq}, ms_o, {mask.type.rank}, ms_i, mst);")
        self.w("  for (int64_t t = 0; t < Bt; t++) for (int64_t i = 0; i < L; i++) {")
        self.w("    double m = -TS_INF; int dead = 1;")
        self.w("    for (int64_t j = 0; j < S; j++) {")
        self.w(f"      double acc = 0.0; for (int64_t e = 0; e < E; e++) acc += (double){self.var[q.name]}[(t * L + i) * E + e] * (double){self.var[k.name]}[(t * S + j) * E + e];")
        self.w("      acc = acc * sc;")
        if a.get("is_causal", False):
            self.w("      if (j > i) acc = -TS_INF;")
        if mask is not None:
            mo = f"ts_off({rq}, ms_o, mst, (t * L + i) * S + j)"
            if mask.type.dtype == torch.bool:
                self.w(f"      if (!{self.var[mask.name]}[{mo}]) acc = -TS_INF;")
            else:
                self.w(f"      acc = acc + (double){self.var[mask.name]}[{mo}];")
        self.w("      s[j] = acc; if (acc != -TS_INF) dead = 0; m = j ? ts_fmax(m, acc) : acc;")
        self.w("    }")
        self.w("    double tot = 0.0;")
        if zero_rows:
            self.w("    if (dead && S > 0) { for (int64_t j = 0; j < S; j++) s[j] = 0.0; }")
            self.w("    else { for (int64_t j = 0; j < S; j++) { s[j] = exp(s[j] - m); tot += s[j]; } for (int64_t j = 0; j < S; j++) s[j] /= tot; }")
        else:
            self.w("    (void)dead; for (int64_t j = 0; j < S; j++) { s[j] = exp(s[j] - m); tot += s[j]; } for (int64_t j = 0; j < S; j++) s[j] /= tot;")
        self.w("    for (int64_t e = 0; e < EV; e++) {")
        self.w(f"      double acc = 0.0; for (int64_t j = 0; j < S; j++) acc += s[j] * (double){self.var[v.name]}[(t * S + j) * EV + e];")
        self.w(f"      {self.var[o.name]}[(t * L + i) * EV + e] = ({self.ct(o)})acc;")
        self.w("    }")
        self.w("  }")
        self.w("  free(s);")
        self.w("}")

    def same_shape_dims(self, a: Value, b: Value, d: int) -> bool:
        return sympy.simplify(sympy.sympify(a.type.shape[d]) - sympy.sympify(b.type.shape[d])) == 0


# ----------------------------------------------------------------------------- write


def _symbol_sources(low: Lowered) -> Dict[str, Tuple[int, int]]:
    src: Dict[str, Tuple[int, int]] = {}
    for i, v in enumerate(low.inputs):
        for ax, d in enumerate(v.type.shape):
            if is_a(d, "Basic") and d.is_Symbol and str(d) not in src:
                src[str(d)] = (i, ax)
    return src


def write(low: Lowered, probe: Optional[Dict[str, Any]] = None) -> bytes:
    """The C source of ``low`` (bytes, UTF 8). ``probe``: {"inputs": [arrays], "ref64": [arrays],
    "thr": [float], "bounds": [arrays]} embedded for ts_self_check, or None."""
    for v in list(low.inputs) + list(low.outputs):
        if v.type.dtype not in _CTYPE:
            raise LoweringError(T, None, f"%{v.name} has dtype {v.type.dtype}; the C target takes float32, float64, "
                                         "int64, int32 and bool")
        if v.type.rank > 8:
            raise LoweringError(T, None, f"%{v.name} has rank {v.type.rank}; the C target takes up to 8")
    src = _symbol_sources(low)
    for s in low.symbols:
        if s not in src:
            raise LoweringError(T, None, f"symbol {s} is not a dim of any input, so the C file cannot read it")
    em = _Emit(low)
    body = em.run()
    D = _Dims()
    nin, nout = len(low.inputs), len(low.outputs)
    offs, k = [], 0
    for v in low.inputs:
        offs.append(k)
        k += v.type.rank
    parts = [PRELUDE]
    parts.append(f"#define TS_NUM_INPUTS {nin}\n#define TS_NUM_OUTPUTS {nout}\n")
    parts.append(f"const char *TS_MODEL_NAME = \"{_ident(low.name)}\";\n")
    parts.append("const int TS_INPUT_RANK[] = {" + ", ".join(str(v.type.rank) for v in low.inputs) + "};\n")
    parts.append("const int TS_INPUT_DTYPE[] = {" + ", ".join(str(_CODE[v.type.dtype]) for v in low.inputs) + "};\n")
    parts.append("const int TS_OUTPUT_RANK[] = {" + ", ".join(str(v.type.rank) for v in low.outputs) + "};\n")
    parts.append("const int TS_OUTPUT_DTYPE[] = {" + ", ".join(str(_CODE[v.type.dtype]) for v in low.outputs) + "};\n")
    parts.append("const char *TS_INPUT_NAME[] = {" + ", ".join(f"\"{_ident(v.name)}\"" for v in low.inputs) + "};\n")
    parts.append("const char *TS_OUTPUT_NAME[] = {" + ", ".join(f"\"{_ident(v.name)}\"" for v in low.outputs) + "};\n")
    parts.extend(em.consts)

    # symbols and input checks
    sym_lines = []
    for s, (i, ax) in sorted(src.items()):
        lo, hi = low.symbols.get(s, (1, None))
        sym_lines.append(f"  int64_t S_{_ident(s)} = in_dims[{offs[i] + ax}];")
        cond = f"S_{_ident(s)} < {int(lo)}" + (f" || S_{_ident(s)} > {int(hi)}" if hi is not None else "")
        sym_lines.append(f"  if ({cond}) {{ snprintf(ts_msg, sizeof ts_msg, \"TS1412: symbol {s} = %lld outside its range "
                         f"[{int(lo)}, {hi if hi is not None else 'inf'}]\", (long long)S_{_ident(s)}); return 1; }}")
    for i, v in enumerate(low.inputs):
        for ax, d in enumerate(v.type.shape):
            if is_a(d, "Basic") and d.is_Symbol and src[str(d)] == (i, ax):
                continue
            sym_lines.append(f"  if (in_dims[{offs[i] + ax}] != {D.c(d)}) {{ snprintf(ts_msg, sizeof ts_msg, \"TS1412: input "
                             f"{_ident(v.name)} dim {ax} is %lld, the program needs %lld\", (long long)in_dims[{offs[i] + ax}],"
                             f" (long long)({D.c(d)})); return 1; }}")
    sym_block = "\n".join(sym_lines)
    used_syms = "\n".join(f"  (void)S_{_ident(s)};" for s in sorted(src))

    out_dims, j = [], 0
    for v in low.outputs:
        for d in v.type.shape:
            out_dims.append(f"  out_dims[{j}] = {D.c(d)};")
            j += 1
    parts.append(
        "/* the symbols from the input dims, checked against their ranges and every fixed dim; 0 when the dims fit */\n"
        "static int ts_bind(const int64_t *in_dims, int64_t *out_dims) {\n" + sym_block + "\n" + used_syms + "\n"
        + "\n".join(out_dims) + "\n  (void)in_dims; (void)out_dims;\n  return 0;\n}\n\n"
        "/* the output dims for these input dims (inputs' dims concatenated, in order); 0 when the dims fit */\n"
        f"int ts_output_dims(const int64_t *in_dims, int64_t *out_dims) {{ int64_t tmp[{max(j, 1)}]; return ts_bind(in_dims, out_dims ? out_dims : tmp); }}\n\n")
    in_ptrs = "\n".join(f"  {_CTYPE[v.type.dtype]} *in{i} = ({_CTYPE[v.type.dtype]} *)inputs[{i}];"
                        for i, v in enumerate(low.inputs))
    out_copy = []
    for jj, v in enumerate(low.outputs):
        out_copy.append(f"  memcpy(outputs[{jj}], {em.var[v.name]}, (size_t){em.numel(v)} * sizeof({_CTYPE[v.type.dtype]}));")
    sym_read = "\n".join(f"  int64_t S_{_ident(s)} = in_dims[{offs[i] + ax}];" for s, (i, ax) in sorted(src.items()))
    frees = "\n".join(f"  free({vn});" for vn in sorted({em.var[n.output.name] for n in low.nodes}))
    parts.append(
        "/* run the model: inputs[i] points at input i (contiguous, its dtype), outputs[j] at room for output j\n"
        "   (ts_output_dims gives its dims). Returns 0, or a nonzero code with ts_error() set. */\n"
        "int ts_run(const int64_t *in_dims, const void *const *inputs, void *const *outputs) {\n"
        f"  int64_t od[{max(j, 1)}]; int rc = ts_bind(in_dims, od); if (rc) return rc;\n"
        + sym_read + "\n" + used_syms + "\n" + in_ptrs + "\n"
        + "\n".join(f"  {_CTYPE[n.output.type.dtype]} *{em.var[n.output.name]} = NULL;" for n in low.nodes) + "\n"
        + "  {\n" + body + "\n  }\n" + "\n".join(out_copy) + "\ndone:\n" + frees + "\n  (void)inputs; (void)outputs;\n  return rc;\n}\n\n")
    parts.append(_probe_block(low, probe))
    parts.append(MAIN)
    src_text = "".join(parts)
    # node outputs are declared before the body (so a goto past them is legal C): drop the typed
    # declarations the emitter wrote at each node
    for n in low.nodes:
        vn = em.var[n.output.name]
        ct = _CTYPE[n.output.type.dtype]
        src_text = src_text.replace(f"{ct} *{vn} = ({ct} *)ts_alloc(", f"{vn} = ({ct} *)ts_alloc(")
    return src_text.encode("utf-8")


def _probe_block(low: Lowered, probe: Optional[Dict[str, Any]]) -> str:
    if probe is not None:
        nbytes = sum(np.asarray(x).nbytes for x in probe["inputs"]) + sum(
            np.asarray(r, np.float64).nbytes * 2 for r in probe["ref64"])
        if nbytes > PROBE_MAX_BYTES:
            probe = None
    if probe is None:
        return ("int ts_self_check(FILE *log) { if (log) fprintf(log, \"no probe stored in this file (over the "
                f"{PROBE_MAX_BYTES} byte budget or not asked)\\n\"); return 2; }}\n\n")
    out = []
    dims_all = []
    for i, x in enumerate(probe["inputs"]):
        x = np.asarray(x)
        dims_all.extend(int(d) for d in x.shape)
        v = low.inputs[i]
        out.append(_array(f"pin{i}", _CTYPE[v.type.dtype], _literals(torch.from_numpy(_contig(x)).to(v.type.dtype))))
    out.append("static const int64_t pdims[] = {" + (", ".join(f"INT64_C({d})" for d in dims_all) or "0") + "};\n")
    odims = []
    for jj, (r, b) in enumerate(zip(probe["ref64"], probe["bounds"])):
        r = np.asarray(r)
        odims.extend(int(d) for d in r.shape)
        out.append(_array(f"pref{jj}", "double", _literals(torch.from_numpy(_contig(r.astype(np.float64))))))
        b = np.array(np.broadcast_to(np.asarray(b, np.float64), r.shape))   # a writable copy
        out.append(_array(f"pbnd{jj}", "double", _literals(torch.from_numpy(_contig(b)))))
    out.append("static const int64_t podims[] = {" + (", ".join(f"INT64_C({d})" for d in odims) or "0") + "};\n")
    out.append("static const double pthr[] = {" + ", ".join(_hexf(float(t), False) for t in probe["thr"]) + "};\n")
    ins = ", ".join(f"pin{i}" for i in range(len(low.inputs)))
    refs = ", ".join(f"pref{j}" for j in range(len(low.outputs)))
    bnds = ", ".join(f"pbnd{j}" for j in range(len(low.outputs)))
    out.append(f"""
/* run the stored probe and judge every output against Truestar's float64 reference: the same shape,
   NaN and Inf where the reference has them, relative L2 over the finite values within the float32 bar,
   every element within its derived bound (integers and bools: equal). 0 pass, 1 fail. */
int ts_self_check(FILE *log) {{
  const void *ins[] = {{{ins}}};
  const double *refs[] = {{{refs}}};
  const double *bnds[] = {{{bnds}}};
  int64_t od[{max(len(odims), 1)}];
  if (ts_output_dims(pdims, od)) {{ if (log) fprintf(log, "self check: %s\\n", ts_error()); return 1; }}
  void *outs[TS_NUM_OUTPUTS]; int ok = 1, p = 0;
  for (int j = 0; j < TS_NUM_OUTPUTS; j++) {{
    int64_t n = ts_numel(TS_OUTPUT_RANK[j], od + p); p += TS_OUTPUT_RANK[j];
    outs[j] = ts_alloc(n, 8);
  }}
  if (ts_run(pdims, ins, outs)) {{ if (log) fprintf(log, "self check: ts_run failed: %s\\n", ts_error()); ok = 0; goto out; }}
  p = 0;
  for (int j = 0; j < TS_NUM_OUTPUTS; j++) {{
    int r = TS_OUTPUT_RANK[j], same = 1;
    for (int d = 0; d < r; d++) if (od[p + d] != podims[p + d]) same = 0;
    int64_t n = ts_numel(r, od + p); p += r;
    if (!same) {{ if (log) fprintf(log, "  %s: shape differs from the stored reference: FAIL\\n", TS_OUTPUT_NAME[j]); ok = 0; continue; }}
    double num = 0, den = 0; int64_t beyond = 0, nonfin = 0;
    for (int64_t i = 0; i < n; i++) {{
      double g;
      switch (TS_OUTPUT_DTYPE[j]) {{
        case 0: g = (double)((f32_t *)outs[j])[i]; break;
        case 1: g = ((double *)outs[j])[i]; break;
        case 2: g = (double)((int64_t *)outs[j])[i]; break;
        case 3: g = (double)((int32_t *)outs[j])[i]; break;
        default: g = (double)((uint8_t *)outs[j])[i]; break;
      }}
      double rf = refs[j][i];
      if (TS_OUTPUT_DTYPE[j] >= 2) {{ if (g != rf) beyond++; continue; }}
      int fg = isfinite(g), fr = isfinite(rf);
      if (fg != fr || (!fr && ((isnan(g) != isnan(rf)) || (!isnan(g) && g != rf)))) {{ nonfin++; continue; }}
      if (!fr) continue;
      double d = g - rf; num += d * d; den += rf * rf;
      if (fabs(d) > bnds[j][i]) beyond++;
    }}
    double rel = num == 0 ? 0 : (den == 0 ? (sqrt(num) > 1e-30 ? INFINITY : 0) : sqrt(num) / sqrt(den));
    int pass = (nonfin == 0 && beyond == 0 && rel <= pthr[j]);
    if (log) fprintf(log, "  %s: rel %.3e (bar %.0e), %lld of %lld beyond the derived bound, %lld NaN/Inf mismatches: %s\\n",
                     TS_OUTPUT_NAME[j], rel, pthr[j], (long long)beyond, (long long)n, (long long)nonfin, pass ? "PASS" : "FAIL");
    if (!pass) ok = 0;
  }}
out:
  for (int j = 0; j < TS_NUM_OUTPUTS; j++) free(outs[j]);
  return ok ? 0 : 1;
}}

""")
    return "".join(out)


MAIN = r"""#ifdef TS_MAIN
static int rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }
int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--self-check") == 0) {
    printf("self check of %s against its stored float64 reference:\n", TS_MODEL_NAME);
    int rc = ts_self_check(stdout);
    printf("%s\n", rc == 0 ? "PASS" : (rc == 2 ? "NO PROBE" : "FAIL"));
    return rc;
  }
  if (argc == 2 && strcmp(argv[1], "--info") == 0) {
    printf("model %s: %d inputs, %d outputs\n", TS_MODEL_NAME, TS_NUM_INPUTS, TS_NUM_OUTPUTS);
    for (int i = 0; i < TS_NUM_INPUTS; i++) printf("  input %s: rank %d, dtype code %d\n", TS_INPUT_NAME[i], TS_INPUT_RANK[i], TS_INPUT_DTYPE[i]);
    for (int j = 0; j < TS_NUM_OUTPUTS; j++) printf("  output %s: rank %d, dtype code %d\n", TS_OUTPUT_NAME[j], TS_OUTPUT_RANK[j], TS_OUTPUT_DTYPE[j]);
    return 0;
  }
  if (argc != 3) { fprintf(stderr, "usage: %s --self-check | --info | IN.tsio OUT.tsio\n", argv[0]); return 2; }
  FILE *f = fopen(argv[1], "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
  char magic[8]; uint32_t cnt;
  if (!rd(f, magic, 8) || memcmp(magic, "TSIO0001", 8) || !rd(f, &cnt, 4) || cnt != TS_NUM_INPUTS) {
    fprintf(stderr, "%s: not a TSIO file with %d tensors\n", argv[1], TS_NUM_INPUTS); return 2; }
  int64_t dims[TS_MAXR * (TS_NUM_INPUTS + 1)]; void *ins[TS_NUM_INPUTS + 1]; int p = 0;
  static const size_t esz[] = {4, 8, 8, 4, 1};
  for (int i = 0; i < TS_NUM_INPUTS; i++) {
    uint32_t code, nd;
    if (!rd(f, &code, 4) || !rd(f, &nd, 4) || (int)nd != TS_INPUT_RANK[i] || code > 4 || (int)code != TS_INPUT_DTYPE[i]) {
      fprintf(stderr, "input %s: rank or dtype differs from the model's\n", TS_INPUT_NAME[i]); return 2; }
    if (nd && !rd(f, dims + p, 8 * nd)) { fprintf(stderr, "short file\n"); return 2; }
    int64_t n = ts_numel((int)nd, dims + p); p += (int)nd;
    void *raw = ts_alloc(n, esz[code]);
    if (!rd(f, raw, (size_t)n * esz[code])) { fprintf(stderr, "short file\n"); return 2; }
    if (code == 0 && sizeof(f32_t) != 4) {   /* -DTS_FLOAT64: float32 inputs widen to the double storage */
      f32_t *w = (f32_t *)ts_alloc(n, sizeof(f32_t));
      for (int64_t k = 0; k < n; k++) w[k] = (f32_t)((float *)raw)[k];
      free(raw); raw = w;
    }
    ins[i] = raw;
  }
  fclose(f);
  int64_t od[TS_MAXR * (TS_NUM_OUTPUTS + 1)];
  if (ts_output_dims(dims, od)) { fprintf(stderr, "%s\n", ts_error()); return 1; }
  void *outs[TS_NUM_OUTPUTS + 1]; int q = 0;
  for (int j = 0; j < TS_NUM_OUTPUTS; j++) { outs[j] = ts_alloc(ts_numel(TS_OUTPUT_RANK[j], od + q), 8); q += TS_OUTPUT_RANK[j]; }
  int rc = ts_run(dims, (const void *const *)ins, outs);
  if (rc) { fprintf(stderr, "%s\n", ts_error()); return 1; }
  FILE *g = fopen(argv[2], "wb");
  if (!g) { fprintf(stderr, "cannot write %s\n", argv[2]); return 2; }
  uint32_t no = TS_NUM_OUTPUTS; fwrite("TSIO0001", 1, 8, g); fwrite(&no, 4, 1, g); q = 0;
  for (int j = 0; j < TS_NUM_OUTPUTS; j++) {
    uint32_t code = (uint32_t)TS_OUTPUT_DTYPE[j], nd = (uint32_t)TS_OUTPUT_RANK[j];
    if (code == 0 && sizeof(f32_t) != 4) code = 1;   /* float64 meaning: written as float64 */
    fwrite(&code, 4, 1, g); fwrite(&nd, 4, 1, g); fwrite(od + q, 8, nd, g);
    int64_t n = ts_numel((int)nd, od + q); q += (int)nd;
    fwrite(outs[j], esz[code], (size_t)n, g);
  }
  fclose(g);
  return 0;
}
#endif
"""


# ----------------------------------------------------------------------------- compile and run


class CompilerMissing(RuntimeError):
    """No C compiler here: the file is written, its runtime check pending (TS1413)."""


def find_compiler() -> List[str]:
    """The C compiler command: TRUESTAR_CC (split on spaces), else cc, gcc or clang on the PATH (or a
    versioned gcc-NN, clang-NN), else the ziglang package's ``zig cc``."""
    env = os.environ.get("TRUESTAR_CC")
    if env:
        return env.split()
    for c in ["cc", "gcc", "clang"] + [f"{n}-{v}" for v in range(22, 8, -1) for n in ("gcc", "clang")]:
        p = shutil.which(c)
        if p:
            return [p]
    try:
        import ziglang  # noqa: F401
        return [sys.executable, "-m", "ziglang", "cc"]
    except ImportError:
        pass
    raise CompilerMissing("[TS1413] no C compiler found (set TRUESTAR_CC, or install cc, gcc or clang)")


FLAGS = ["-O2", "-std=c99", "-ffp-contract=off", "-DTS_MAIN"]


def compiler_version(cmd: Sequence[str]) -> str:
    try:
        r = subprocess.run(list(cmd) + ["--version"], capture_output=True, text=True, timeout=60)
        return (r.stdout or r.stderr).splitlines()[0].strip()
    except Exception as exc:  # the version line is informational
        return f"unknown ({type(exc).__name__})"


class Build:
    """A compiled C file in a temporary directory (``float64=True``: the -DTS_FLOAT64 build)."""

    def __init__(self, source: bytes, float64: bool = False, cmd: Optional[Sequence[str]] = None):
        self.cmd = list(cmd or find_compiler())
        self.dir = tempfile.mkdtemp(prefix="ts-c-")
        src = os.path.join(self.dir, "model.c")
        with open(src, "wb") as f:
            f.write(source)
        self.exe = os.path.join(self.dir, "model.exe" if os.name == "nt" else "model")
        flags = FLAGS + (["-DTS_FLOAT64"] if float64 else [])
        r = subprocess.run(self.cmd + flags + [src, "-o", self.exe, "-lm"], capture_output=True, text=True,
                           timeout=1800)
        if r.returncode != 0:
            self.close()
            raise RuntimeError(f"[TS1414] the C compiler refused the file: {(r.stderr or r.stdout)[-1500:]}")
        self.flags = flags

    def run(self, feeds: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Run the compiled model on ``feeds`` (one array per input) through TSIO files; its outputs as arrays.
        A nonzero exit raises RuntimeError (TS1414) with the tail of what the model printed."""
        fin = os.path.join(self.dir, "in.tsio")
        fout = os.path.join(self.dir, "out.tsio")
        write_tsio(fin, list(feeds))
        r = subprocess.run([self.exe, fin, fout], capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"[TS1414] the compiled model exited {r.returncode}: {(r.stderr or r.stdout).strip()[:500]}")
        return read_tsio(fout)

    def self_check(self) -> Tuple[int, str]:
        """Run ``model --self-check`` (the stored probe): its exit code and what it printed, stripped."""
        r = subprocess.run([self.exe, "--self-check"], capture_output=True, text=True, timeout=3600)
        return r.returncode, (r.stdout + r.stderr).strip()

    def close(self) -> None:
        """Remove the temporary directory holding the source and the executable."""
        shutil.rmtree(self.dir, ignore_errors=True)


__all__ = ["write", "write_tsio", "read_tsio", "find_compiler", "Build", "CompilerMissing", "SUPPORTED"]
