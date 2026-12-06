"""CPU backend: generate a numba loop nest from any kernel.

Every kernel is schedulable on CPU. Each output gets a loop nest over its axes; the outermost loop
runs in parallel (prange). A reduction is computed once at the shallowest loop depth where all the
axes it depends on are bound, so softmax statistics are computed once per row, not once per
element. Elementwise subexpressions are inlined and left to LLVM to simplify; a line that would
print more than SHARE_NODES nodes computes its shared and its deep subexpressions into locals first
(_Gen.share: the same values, in a source linear in the expression graph).

Arithmetic is mixed inside the loops: numba computes two float32 loads in float32, and anything
with a Python float literal, a reduction's accumulator or a helper's result in float64. The result
is rounded to the output dtype on store; for float16 and bfloat16 the store rounds through float32
(_rnd16), so a float64 value such as a sum or a contraction result is rounded twice (docs/SEMANTICS.md,
SEM-SUM-7 and SEM-MATMUL-6). A float32 value fused into another value's kernel is
rounded where its store would have been (round32, emitted by compiler/lower.py), so a kernel
gives the same bits whether its operands were stored or fused. float16 and bfloat16 inputs are
widened to float32 before the call, since numba has no half precision arithmetic.

One exception to the float32 arithmetic: the top level product a sum adds (a matmul, a convolution
window, attention scores) takes its float32 operands widened to float64 (kernel/cpu_wide.py), so
it is exact and the only rounding is the add to the float64 accumulator (contract version
cpu_backend.PRODUCT_VERSION, in every numba kernel's cache key). Order free sums keep their own steps.
"""

from __future__ import annotations

import math
import os
import platform
from typing import Dict, List, Sequence, Set

from . import checks as _checks
from . import ir
from .ir import Axis, Binary, Const, Dim, Expr, Index, Kernel, Load, Reduce, Unary, Where, free_axes


def _shared_digest(name: str = "cpu_shared.py") -> str:
    """A short hash of kernel/cpu_shared.py (or another module the generated kernels call): numba
    links the shared kernels into each cached generated kernel, and its disk cache never sees a
    change in them, so the key carries it."""
    import hashlib
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()[:10]


# in the cache key of every numba kernel while tiling is on (kernel/compiler._key_text);
# 4: register tiles in cpu_shared, plus the hash of cpu_shared.py
# 5: two value max / min as a count (emit_two_value); 6: every canonical NaN store is one integer
# store without a branch (store(), kernel/cpu_bits.py)
TILE_VERSION = "6." + _shared_digest()
# the hash of kernel/cpu_bits.py, whose intrinsics the stores call: in the same keys as TILE_VERSION
BITS_VERSION = _shared_digest("cpu_bits.py")
CONV_TAPS = ((1, 1), (3, 3), (5, 5), (7, 7))   # cpu_shared.CONV_TAPS (tests/test_cpu_tiles.py checks)
TILE_ROWS = 4         # rows per tile of the vector form
ROWSUM_ROWS = 16      # rows per call of the row sums (emit_rowsum; cpu_bits.ROWSUM_ROWS, a test checks they match)
TILE_COLS = 128       # columns per tile of the vector form (float64 accumulators: 4 KiB per tile)
UNROLL = 8            # columns per tile of the scalar form
HOIST_ROWS = 16       # below this many rows a hoisted inner contraction is one tiled product (emit_hoisted)
HOIST_ELEMS = 1 << 21  # float64 entries per hoisted product buffer in a shared kernel (16 MiB), by row chunks
# printed nodes of one line above which its shared subexpressions become locals (_Gen.share)
SHARE_NODES = 256
SHARE_CHUNK = 64      # printed nodes per statement once a line is cut (_Gen.share)


# The product of the CPU contraction contract (kernel/cpu_wide.py), in the cache key of every numba
# kernel (kernel/compiler._key_text). Kept here, not in cpu_wide, because cpu_wide imports numba:
# reading the key from it raised a raw ModuleNotFoundError without numba before the generated file's
# import is translated to TS022 (tests/test_optional_deps.py, 2026-12-01).
# 1: products of float32 operands taken in float64 (exact); before it they were float32 products
PRODUCT_VERSION = "1"
# 1: the plain loop nests store a NaN of an output with sqrt, rsqrt, log, div or osum as the
# canonical NaN (_Gen.plain_store; before it its bits came from whichever of LLVM's vector or scalar
# loops ran it, which depended on the element's position, the tensor size and numba's thread count)
NAN_STORE_VERSION = "1"
PLAIN_CHUNK = 1024   # elements per prange step of a one axis plain loop with canonical NaN stores

# several elementwise outputs computed in one loop nest (_Gen.emit_fused), in the cache key of every
# numba kernel with more than one output while tiling is on (kernel/compiler._key_text)
MULTI_VERSION = "1"


def _vexp_platform() -> bool:
    """A 64 bit x86 or arm machine: kernel/cpu_vexp.py gives the bits of kernel/cpu_math.py, which
    are the same on every system (no C library call), so the vector loops run on every OS."""
    import platform
    return platform.machine().lower() in ("x86_64", "amd64", "arm64", "aarch64")


_VEXP_PLATFORM = _vexp_platform()


def vexp_enabled() -> bool:
    """exp in the generated kernels' flat loops runs vectorized (kernel/cpu_vexp.py, the bits of
    kernel/cpu_math.exp); TRUESTAR_CPU_VEXP=0 brings back the scalar cpu_math.exp in the loop."""
    return _VEXP_PLATFORM and os.environ.get("TRUESTAR_CPU_VEXP", "1") != "0"


def _digest(name: str) -> str:
    """A short hash of a file of this package, in the cache key of a kernel that calls it (numba's
    disk cache never sees a change in it)."""
    import hashlib
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()[:10]


VEXP_VERSION = "2." + _digest("cpu_vexp.py") + "." + _digest("cpu_math.py")
# Truestar's own exp, expm1, log, tanh, erf, sin and cos (kernel/cpu_math.py), called by every
# generated kernel in place of the C library: in the key of every numba kernel (compiler._key_text)
MATH_VERSION = "1." + _digest("cpu_math.py")
VEXP_MIN = 128        # a flat loop of fewer static elements keeps the scalar cpu_math.exp


def tile_enabled() -> bool:
    """TRUESTAR_CPU_TILE=0 brings back the plain loop nests (same bits, slower)."""
    return os.environ.get("TRUESTAR_CPU_TILE", "1") != "0"


# The CPU NaN rules (docs/SEMANTICS.md, SEM-ELEM-12): a NaN that + - * / or sqrt, sin, cos make
# from non NaN operands is the x86 default NaN (sign bit set, quiet bit set: 0xFFC00000 in float32,
# 0xFFF8000000000000 in float64), and a NaN operand of sin, cos and sqrt comes back quieted with its
# sign and payload. x86_64 hardware and its libm give these bits already, so there the generated
# source stays the plain one. arm64 makes the default NaN with the sign bit clear (0x7FC00000) and
# macOS cosf drops a NaN operand's sign, so there the generated source routes these ops through
# the helpers of _NAN_HEADER. In the cache key of every numba kernel while on (compiler._key_text).
NAN_RULE = platform.machine().lower() in ("arm64", "aarch64")
NAN_RULE_VERSION = "2"


HEADER = '''import math
import numba
import numpy as np
from truestar.kernel import cpu_math as _cm   # Truestar's own exp, log, tanh, erf, sin, cos, expm1
OS_BITS = 39   # kernel/ordersum.PRECISION_BITS (tests/test_ordersum.py checks they match)
OS_SHIFT = OS_BITS - 24


@numba.njit(inline="always")
def _max(a, b):
    # NaN wins; -0 < +0 (IEEE 754-2019 maximum): a zero tie is a + b, +0 unless both are -0
    if a > b or a != a:
        return a
    if a == b and a == 0:
        return a + b
    return b


@numba.njit(inline="always")
def _min(a, b):
    # NaN wins; -0 < +0 (IEEE 754-2019 minimum): a zero tie is -((-a) + (-b)), -0 unless both are +0
    if a < b or a != a:
        return a
    if a == b and a == 0:
        return -((-a) + (-b))
    return b


@numba.njit(inline="always")
def _sigmoid(x):
    return 1.0 / (1.0 + _cm.exp(-x)) if x >= 0 else _cm.exp(x) / (1.0 + _cm.exp(x))


@numba.njit(inline="always")
def _sigmoid_e(x, e):
    # _sigmoid(x) given e = _cm.exp(-abs(x)): the exp(-x) of x >= 0 and the exp(x) below it are
    # that value (exp of the same number), and the rest is _sigmoid's arithmetic
    return 1.0 / (1.0 + e) if x >= 0 else e / (1.0 + e)


@numba.njit(inline="always")
def _rsqrt(x):
    return 1.0 / math.sqrt(x) if x > 0 else (math.copysign(math.inf, x) if x == 0 else math.nan)


@numba.njit(inline="always")
def _rnd16(x, p, emin, big):
    # x as float32, rounded to nearest even at p significand bits (ir.ROUND_OPS): the exponent of
    # the smallest normal number is emin (below it the spacing is fixed), above big it is infinite
    f = float(np.float32(x))
    if f != f or f == 0.0 or f == math.inf or f == -math.inf:
        return f
    m, e = math.frexp(f)
    q = max(e, emin + 1) - p
    r = math.ldexp(np.rint(math.ldexp(f, -q)), q)
    if abs(r) > big:
        return math.copysign(math.inf, f)
    return r


@numba.njit(inline="always")
def _rnd_bfloat16(x):
    return _rnd16(x, 8, -126, 3.3895313892515355e38)


@numba.njit(inline="always")
def _rnd_float16(x):
    return _rnd16(x, 11, -14, 65504.0)


@numba.njit(inline="always")
def _log(x):
    return _cm.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


@numba.njit(inline="always")
def _sqrt(x):
    return math.sqrt(x) if x >= 0 else math.nan


@numba.njit(inline="always")
def _div(a, b):
    if b != 0:
        return a / b
    if a != a or a == 0:
        return math.nan
    return math.inf if (a > 0) == (math.copysign(1.0, b) > 0) else -math.inf


@numba.njit(inline="always")
def _divc(a, b, chk):
    if b == 0:
        chk[3] = 1
    return _div(a, b)


# order free sum (kernel/ordersum.py): exponent field of a float32 value held in a float64
@numba.njit(inline="always")
def _os_exp(v):
    if v != v or v == 0.0 or abs(v) == math.inf:
        return 1
    fe = math.frexp(abs(v))[1]
    return max(fe + 126, 1)


@numba.njit(inline="always")
def _os_q(v, emax):
    if v != v or v == 0.0 or abs(v) == math.inf:
        return 0
    a = abs(v)
    ee = max(math.frexp(a)[1] + 126, 1)
    m = np.int64(math.ldexp(a, 150 - ee))
    sh = ee - emax + OS_SHIFT
    if sh >= 0:
        q = m << sh
    else:
        s = min(-sh, 62)
        hi = m >> s
        rem = m & ((np.int64(1) << s) - 1)
        half = np.int64(1) << (s - 1)
        q = hi + (1 if (rem > half or (rem == half and (hi & 1) == 1)) else 0)
    return -q if v < 0 else q


@numba.njit(inline="always")
def _os_finish(tot, emax, nan, pinf, ninf):
    if nan > 0 or (pinf > 0 and ninf > 0):
        return math.nan
    if pinf > 0:
        return math.inf
    if ninf > 0:
        return -math.inf
    if tot == 0:
        return 0.0
    f = np.float32(tot)
    L = emax - 126 - OS_BITS
    if L < -126:
        r = f * np.float32(math.ldexp(1.0, L + 64))
        r = r * np.float32(2.0 ** -64)
    else:
        r = f * np.float32(math.ldexp(1.0, L))
    return float(r)


'''


# the NaN rule helpers (NAN_RULE), in the generated source only where they are used. -abs(r) of
# the arm64 default NaN 0x7FC00000 is the x86 one 0xFFC00000 (fneg and fabs only touch the sign
# bit); every helper returns the type the plain expression has, so no float32 op is widened
_NAN_HEADER = '''
@numba.njit
def _nmade(r, a, b):
    # r is a op b: a NaN made from two non NaN operands gets the sign bit
    return -abs(r) if r != r and a == a and b == b else r


@numba.njit
def _nadd(a, b):
    return _nmade(a + b, a, b)


@numba.njit
def _nsub(a, b):
    return _nmade(a - b, a, b)


@numba.njit
def _nmul(a, b):
    return _nmade(a * b, a, b)


@numba.njit
def _ndiv(a, b):
    # _div, with a / b under the rule (0 / 0 stays its math.nan constant)
    if b != 0:
        return _nmade(a / b, a, b)
    return _div(a, b)


@numba.njit
def _nunary(r, x):
    # r is f(x): a NaN operand comes back quieted (x + x), a NaN made from a number gets the sign bit
    if x != x:
        return x + x
    return -abs(r) if r != r else r


@numba.njit
def _nsqrt(x):
    # _sqrt's float64 result; the hardware square root quiets a NaN operand and makes the NaN of
    # a negative number, so one select (a branch per element keeps LLVM from vectorizing)
    r = np.float64(math.sqrt(x))
    return -abs(r) if r != r and x == x else r


@numba.njit
def _nsin(x):
    return _nunary(_cm.sin(x), x)


@numba.njit
def _ncos(x):
    return _nunary(_cm.cos(x), x)


'''


# _divc under the NaN rule, in the generated source only where a kernel with checks uses it
_NAN_CHECK_HEADER = '''
@numba.njit
def _ndivc(a, b, chk):
    if b == 0:
        chk[3] = 1
    return _ndiv(a, b)

'''


class _Gen:
    def __init__(self, k: Kernel, opts):
        self.k = k
        self.opts = opts
        self.lines: List[str] = []
        self.ind = 1
        self.n = 0
        self.loopvar: Dict[Axis, str] = {}
        self.values: Dict[Expr, str] = {}
        self.checks = frozenset(c for c in str(opts.get("checks", "")).split(",") if c)
        self.tile = tile_enabled()
        self.local: Set[str] = set()   # hoisted buffers written like outputs (emit_hoisted)
        self.uses_shared = False       # calls kernel/cpu_shared.py (emit_shared)
        self.uses_wide = False         # a sum takes exact products (summand)
        self.uses_bits = False         # stores through kernel/cpu_bits.py (store, emit_fused)
        self.uses_rowcopy = False      # row copies of kernel/cpu_shared.py (emit_copy_rows)
        self.flat_row = ""              # the row index of the current emit_flat loop
        # exp of a flat loop's elements computed vectorized before the loop (vector_math)
        self.vexp = (vexp_enabled() and self.tile and opts.get("math") != "round_once"
                     and not opts.get("_break"))
        self.uses_vexp = False
        self.vtypes: Dict[Expr, str] = {}   # float type of a value computed by vector_math
        # inside the row loop of emit_flat: (type, size, argument with the axis as a placeholder) ->
        # the vexp buffer of that row already computed (vector_math), else None
        self.vx_rows = None
        self.nan_raw = NAN_RULE         # emit the NaN rule helpers (emit_output)
        self.nan_used = False           # some helper of _NAN_HEADER was emitted

    def line(self, s):
        self.lines.append("    " * self.ind + s)

    def size(self, s):
        return str(s) if isinstance(s, int) else f"S_{s.name}"

    def fresh(self, p):
        self.n += 1
        return f"{p}{self.n}"

    def summand(self, r: Reduce) -> str:
        """The term a float64 accumulated sum adds: a top level product takes its float32 operands
        widened to float64 (kernel/cpu_wide.py), so the product of two float32 values is exact and
        rounds once, in the add, as the shared kernels' fused multiply adds do."""
        e = r.body
        if r.op != "sum" or not isinstance(e, Binary) or e.op != "mul" or e in self.values:
            return self.ex(e)
        self.uses_wide = True
        a, b = f"_wide({self.ex(e.a)})", f"_wide({self.ex(e.b)})"
        if "mul" in self.opts.get("_break", {}):
            return self.opts["_break"]["mul"](a, b)
        if self.nan_raw:
            self.nan_used = True
            return f"_nmul({a}, {b})"
        return f"({a} * {b})"

    def share(self, roots: Sequence[Expr]) -> List[Expr]:
        """Bind the shared subexpressions of an oversized line to locals, emitted here, before it.

        A kernel expression is a graph: lowering builds a value read twice at one index once
        (compiler/lower.py, Lowering.expr), but ``ex`` prints it as a tree, once per reader. Below
        SHARE_NODES printed nodes a line is printed as before. Above it (Ergo's learned residual
        gate, a log1p series whose argument every term reads, printed 14k characters on one line
        and numba's SSA pass went past 8 GB on it), every node read from two places or more is
        computed once into a local, children first, so the printed size is linear in the graph;
        and a node that would still print more than SHARE_CHUNK nodes is a local too, so no line
        of an oversized expression prints more than SHARE_CHUNK nodes plus its operands' names
        (a deep chain read once per node is cut into statements as well).

        The bits are the same: a local holds the value its expression has inline, in the same
        numba type (a float64 intermediate stays a float64 local; round32 and the store round
        where they did), and numba compiles with fastmath off, so LLVM reassociates nothing
        either way. A node under a where() branch is then computed whatever the condition; kernel
        expressions do not raise (division, log and sqrt go through the guarded helpers, loads
        index in bounds), so only the time changes.

        Args:
            roots: the expressions the next emitted line prints.

        Returns:
            the nodes bound, for ``unshare`` once the line is emitted."""
        size: Dict[Expr, int] = {}
        order: List[Expr] = []

        def leaf(n) -> bool:
            return n in self.values or isinstance(n, (Const, Dim, Index, Load, Reduce))

        for r in roots:
            stack = [(r, False)]
            while stack:
                n, done = stack.pop()
                if done:
                    if n not in size:
                        size[n] = 1 + sum(size[c] for c in n.children())
                        order.append(n)
                    continue
                if n in size:
                    continue
                if leaf(n):
                    size[n] = 1
                    continue
                stack.append((n, True))
                stack.extend((c, False) for c in n.children() if c not in size)
        if sum(size[r] for r in roots) <= SHARE_NODES:
            return []
        uses: Dict[Expr, int] = {}
        for n in order:
            for c in n.children():
                uses[c] = uses.get(c, 0) + 1
        added = []
        left: Dict[Expr, int] = {}   # printed nodes of n once its bound children print as names
        for n in order:              # children first: a bound node prints its bound children by name
            left[n] = 1 + sum(1 if c in self.values else left.get(c, 1) for c in n.children())
            if n not in self.values and (uses.get(n, 0) >= 2 or left[n] > SHARE_CHUNK):
                v = self.fresh("cs")
                self.line(f"{v} = {self.ex(n)}")
                self.values[n] = v
                added.append(n)
        return added

    def unshare(self, added: Sequence[Expr]) -> None:
        """Forget the locals ``share`` bound: they are defined only where its line is.

        Args:
            added: what ``share`` returned."""
        for n in added:
            self.values.pop(n, None)

    def ex(self, e: Expr) -> str:
        if e in self.values:
            v = self.values[e]
            return v() if callable(v) else v   # a hoisted reduction: its buffer at the current loop variables
        if isinstance(e, Const):
            if isinstance(e.value, bool):
                return "True" if e.value else "False"
            v = e.value
            if math.isinf(v):
                return "math.inf" if v > 0 else "(-math.inf)"
            if math.isnan(v):
                return "math.nan"
            return f"({v!r})"
        if isinstance(e, Dim):
            return f"float({self.size(e.size)})"
        if isinstance(e, Index):
            return self.loopvar[e.axis]
        if isinstance(e, Load):
            if e.is_strided:
                return self.strided_load(e)
            ix = ", ".join(self.loopvar[a] if isinstance(a, Axis) else str(a) for a in e.index)
            return f"{e.buffer.name}[{ix}]"
        if isinstance(e, Unary):
            x = self.ex(e.x)
            code = {"neg": f"(-{x})", "exp": f"_cm.exp({x})", "log": f"_log({x})",
                    "sqrt": f"_bsqrt({x})", "rsqrt": f"_rsqrt({x})", "sigmoid": f"_sigmoid({x})",
                    "tanh": f"_cm.tanh({x})", "abs": f"abs({x})", "not": f"(not {x})",
                    "erf": f"_cm.erf({x})", "cos": f"_cm.cos({x})", "sin": f"_cm.sin({x})",
                    "expm1": f"_cm.expm1({x})",
                    # the rounding of a float32 store, for a value fused into this kernel (ir.UNARY_OPS)
                    "round32": f"np.float32({x})",

                    "rnd_bfloat16": f"_rnd_bfloat16({x})", "rnd_float16": f"_rnd_float16({x})"}[e.op]
            if e.op == "sqrt":
                self.uses_bits = True    # _bsqrt: kernel/cpu_bits.sqrt, the bits of _sqrt
            if self.opts.get("math") == "round_once":
                # docs/ROUND_ONCE.md: the same float64 sequence as the GPU, rounded once to float32;
                # sqrt of a float32 value in float64 rounded to float32 is the IEEE float32 sqrt
                if e.op in _ROUND_ONCE:
                    code = f"_ro_{e.op}({x})"
                elif e.op == "sqrt":
                    code = f"np.float32(math.sqrt(np.float64(np.float32({x}))))"
            if self.nan_raw and e.op in ("sqrt", "sin", "cos") and code.startswith(("_sqrt(", "_bsqrt(", "_cm.")):
                self.nan_used = True
                code = f"_n{e.op}({x})"
            if e.op in self.opts.get("_break", {}):
                code = self.opts["_break"][e.op](x)
            return code
        if isinstance(e, Binary):
            a, b = self.ex(e.a), self.ex(e.b)
            sym = {"add": "+", "sub": "-", "mul": "*", "lt": "<", "le": "<=", "gt": ">",
                   "ge": ">=", "eq": "==", "ne": "!=", "and": "and", "or": "or"}
            n = "_n" if self.nan_raw else "_"
            if self.nan_raw and e.op in ("add", "sub", "mul", "div"):
                self.nan_used = True
            if self.nan_raw and e.op in ("add", "sub", "mul"):
                code = f"_n{e.op}({a}, {b})"
            elif e.op in sym:
                code = f"({a} {sym[e.op]} {b})"
            elif e.op == "div" and "div" in self.checks and _checks.may_be_zero(e.b):
                code = f"{n}divc({a}, {b}, chk)"
            elif e.op == "div":
                if self.nan_raw:
                    code = f"_ndiv({a}, {b})"   # the NaN rule's division (arm64 only)
                else:
                    code = f"_bdiv({a}, {b})"   # kernel/cpu_bits.div, the bits of _div
                    self.uses_bits = True
            elif e.op == "maximum":
                code = f"_max({a}, {b})"
            else:
                code = f"_min({a}, {b})"
            if e.op in self.opts.get("_break", {}):
                code = self.opts["_break"][e.op](a, b)
            return code
        if isinstance(e, Where):
            return f"({self.ex(e.a)} if {self.ex(e.cond)} else {self.ex(e.b)})"
        if isinstance(e, Reduce):
            raise ir.IRError("internal: reduction used before it was computed")
        raise ir.IRError(f"cpu backend cannot emit {type(e).__name__}")

    def ftype(self, e: Expr):
        """'f32' or 'f64': the numba type of e's value in the generated code, for the few forms
        whose type is certain (float loads, Python float literals, float64 accumulators, add, sub,
        mul, neg, abs, round32 of them); None for anything else. The store into vector_math's buffer
        checks it when numba compiles the kernel (cpu_vexp.as32 / as64)."""
        if e in self.values:
            if e in self.vtypes:
                return self.vtypes[e]   # a buffer of vector_math (bound only inside its loop)
            if isinstance(e, Reduce):
                return "f64"          # a float64 accumulator or a float64 buffer of them
            if isinstance(e, Load) and not e.is_strided:
                return {"float32": "f32", "float64": "f64"}.get(e.buffer.dtype)
            return None
        if isinstance(e, Const):
            return "f64" if isinstance(e.value, float) else None
        if isinstance(e, Load):
            return None if e.is_strided else {"float32": "f32", "float64": "f64"}.get(e.buffer.dtype)
        if isinstance(e, Unary):
            t = self.ftype(e.x)
            if t is None:
                return None
            if e.op in ("neg", "abs"):
                return t
            return "f32" if e.op == "round32" else None
        if isinstance(e, Binary) and e.op in ("add", "sub", "mul"):
            a, b = self.ftype(e.a), self.ftype(e.b)
            if a is None or b is None:
                return None
            return "f32" if a == b == "f32" else "f64"
        return None

    def gelu_nodes(self, root: Expr, j: Axis, root_f32: bool) -> List[Expr]:
        """Nodes of root that are (0.5 * X) * (1.0 + erf(X * GELU_C)) with X a float32 value
        depending on j (torch's erf GELU as lowered), used only rounded to float32: under round32,
        or as root itself when root_f32 (stored into a float32 output)."""
        from .ir import walk
        parents: Dict[Expr, List[Expr]] = {}
        for n in walk(root):
            for c in n.children():
                parents.setdefault(c, []).append(n)

        def is_gelu(n):
            if not (isinstance(n, Binary) and n.op == "mul" and isinstance(n.a, Binary) and n.a.op == "mul"
                    and isinstance(n.b, Binary) and n.b.op == "add"):
                return False
            half, x = n.a.a, n.a.b
            one, e = n.b.a, n.b.b
            if not (isinstance(half, Const) and half.value == 0.5 and isinstance(one, Const) and one.value == 1.0
                    and isinstance(e, Unary) and e.op == "erf" and isinstance(e.x, Binary) and e.x.op == "mul"):
                return False
            c = e.x.b
            return (e.x.a == x and isinstance(c, Const) and isinstance(c.value, float)
                    and c.value == _GELU_C and self.ftype(x) == "f32" and j in free_axes(x))

        # candidates as vector_math visits them (never inside a reduction: its axis is not bound
        # here); parents everywhere, reductions included, since the binding applies there too
        out: List[Expr] = []
        seen: Set[Expr] = set()

        def go(n):
            if n in seen or n in self.values or isinstance(n, Reduce):
                return
            seen.add(n)
            for c in n.children():
                go(c)
            if is_gelu(n):
                ps = parents.get(n, [])
                if all(isinstance(p, Unary) and p.op == "round32" for p in ps) and (ps or (n is root and root_f32)):
                    out.append(n)

        go(root)
        return out

    def vector_math(self, root: Expr, j: Axis, root_f32: bool = False):
        """Before a flat loop over j, for the whole row: every exp of root whose argument depends
        on j and has a certain float type runs in kernel/cpu_vexp.py (vectorized, the bits of
        math.exp); every erf, tanh, expm1, cos and sin calls its math function in a loop of its own.
        The argument is the loop's own expression and the loop reads the result back: the value
        math.* gave. With no C library call left inside, LLVM vectorizes the loop itself (its store
        is branch free, store_flat). Returns whether anything was moved."""
        if not self.vexp or (isinstance(j.size, int) and j.size < VEXP_MIN):
            return False
        moved = False
        size = self.size(j.size)
        for n in self.gelu_nodes(root, j, root_f32):
            # the erf GELU of a float32 value, rounded to float32 where it is used: cpu_vexp.gelu32
            # gives that float32 for the whole row (the scalar expression's bits)
            self.uses_vexp = True
            buf, lv = self.fresh("vx"), self.fresh("v")
            keep = self.loopvar.get(j)
            self.loopvar[j] = lv
            arg = f"_vx.as32({self.ex(n.a.b)})"
            self.loopvar[j] = keep
            self.line(f"{buf} = np.empty((2, {size}), dtype=np.float32)")
            self.line(f"for {lv} in range({size}):")
            self.line(f"    {buf}[0, {lv}] = {arg}")
            self.line(f"_vx.gelu32({buf}[0], {buf}[1], {size})")
            self.values[n] = (lambda buf=buf: f"{buf}[1, {self.loopvar[j]}]")
            self.vtypes[n] = "f32"
            moved = True
        found: List[Unary] = []
        seen: Set[Expr] = set()

        def go(n):
            if n in seen or n in self.values or isinstance(n, Reduce):
                return
            seen.add(n)
            for c in n.children():
                go(c)
            if isinstance(n, Unary) and (n.op in _VECTOR_MATH or n.op == "sigmoid") and j in free_axes(n.x):
                found.append(n)

        go(root)
        size = self.size(j.size)
        for n in found:
            t = self.ftype(n.x)
            if t is None:
                continue
            self.uses_vexp = True
            buf, lv = self.fresh("vx"), self.fresh("v")
            dt, w = ("np.float32", "32") if t == "f32" else ("np.float64", "64")
            keep = self.loopvar.get(j)
            self.loopvar[j] = lv
            arg = f"_vx.as{w}({self.ex(n.x)})"
            self.loopvar[j] = keep
            key = None
            if n.op == "exp" and self.vx_rows is not None:
                # the same exp over the same row already computed (a softmax's sum, then its
                # output): read that buffer, the same values
                self.loopvar[j] = "\u00a7"
                key = (t, size, self.ex(n.x))
                self.loopvar[j] = keep
                if key in self.vx_rows:
                    self.values[n] = (lambda buf=self.vx_rows[key]: f"{buf}[1, {self.loopvar[j]}]")
                    self.vtypes[n] = t
                    moved = True
                    continue
                self.vx_rows[key] = buf
            if n.op == "sigmoid":
                # the exp of a sigmoid runs in cpu_vexp too: exp(-|x|) is the one call _sigmoid
                # makes on either side of 0, and _sigmoid_e finishes with _sigmoid's arithmetic
                self.line(f"{buf} = np.empty((2, {size}), dtype={dt})")
                self.line(f"for {lv} in range({size}):")
                keep = self.loopvar.get(j)
                self.loopvar[j] = lv
                self.line(f"    {buf}[0, {lv}] = _vx.as{w}((-abs({self.ex(n.x)})))")
                self.loopvar[j] = keep
                self.line(f"_vx.vexp{'32' if t == 'f32' else ''}({buf}[0], {buf}[1], {size})")
                self.values[n] = (lambda buf=buf, n=n: f"_sigmoid_e({self.ex(n.x)}, {buf}[1, {self.loopvar[j]}])")
            elif n.op == "exp":
                self.line(f"{buf} = np.empty((2, {size}), dtype={dt})")
                self.line(f"for {lv} in range({size}):")
                self.line(f"    {buf}[0, {lv}] = {arg}")
                self.line(f"_vx.vexp{'32' if t == 'f32' else ''}({buf}[0], {buf}[1], {size})")
                self.values[n] = (lambda buf=buf: f"{buf}[1, {self.loopvar[j]}]")
            else:
                self.line(f"{buf} = np.empty({size}, dtype={dt})")
                self.line(f"for {lv} in range({size}):")
                self.line(f"    {buf}[{lv}] = _cm.{n.op}({arg})")
                self.values[n] = (lambda buf=buf: f"{buf}[{self.loopvar[j]}]")
            if n.op != "sigmoid":   # _sigmoid_e is a float64 value, as _sigmoid (no certain type)
                self.vtypes[n] = t
            moved = True
        return moved

    def strided_load(self, e: Load) -> str:
        """buf[...] where every strided index is exact and in range, else the load's pad value.
        Python integer semantics (floor division, nonnegative modulo), as in the reference."""
        ix, conds = self.load_parts(e)
        load = f"{e.buffer.name}[{', '.join(ix)}]"
        if not conds or e.pad is None:
            return load
        return f"({load} if ({' and '.join(conds)}) else {self.pad_text(e.pad)})"

    @staticmethod
    def pad_text(pad) -> str:
        return "math.inf" if pad == math.inf else "(-math.inf)" if pad == -math.inf else \
            "math.nan" if pad != pad else f"({pad!r})"

    def load_parts(self, e: Load):
        """(index text per dim, conditions under which a strided index is exact and in range)."""
        ix, conds = [], []
        for d, a in enumerate(e.index):
            if isinstance(a, Axis):
                ix.append(self.loopvar[a])
                continue
            if isinstance(a, int):
                ix.append(str(a))
                continue
            parts = []
            for t in a.terms:
                v = self.loopvar[t.axis] if t.mul == 1 else f"({self.loopvar[t.axis]} * {t.mul})"
                if t.div != 1:
                    v = f"({v} // {t.div})"
                if t.mod:
                    v = f"({v} % {t.mod})"
                parts.append(v if t.coeff == 1 else f"({t.coeff} * {v})")
            num = " + ".join(parts + [str(a.offset)])
            if a.exact != 1:
                conds.append(f"({num}) % {a.exact} == 0")
                num = f"({num}) // {a.exact}"
            v = f"({num})"
            size = self.size(e.buffer.shape[d])
            if d not in e.inside and not a.always_valid(e.buffer.shape[d]):
                conds.append(f"0 <= {v} < {size}")
            ix.append(v)
        return ix, conds

    def pending(self, roots: Sequence[Expr], bound: Set[Axis]) -> List[Reduce]:
        """Reductions needed by roots, computable with the bound axes, not yet computed."""
        out: List[Reduce] = []
        seen = set()

        def go(n):
            if n in seen or n in self.values:
                return
            seen.add(n)
            if isinstance(n, Reduce):
                if free_axes(n) <= bound:
                    go(n.body)     # nested reductions that do not need its axis come first
                    out.append(n)  # the rest are computed inside its loop
                    return
                go(n.body)  # depends on a deeper axis; look for hoistable parts inside
                return
            for c in n.children():
                go(c)

        for r in roots:
            go(r)
        return out

    def emit_reduce(self, r: Reduce, bound: Set[Axis]):
        if r.op == "osum":
            return self.emit_osum(r, bound)
        acc = self.fresh("acc")
        init = {"sum": "0.0", "max": "-math.inf", "min": "math.inf"}[r.op]
        if r.op in ("max", "min") and self._two_value(r.body) and tile_enabled():
            return self.emit_two_value(r, bound, acc, init)
        self.line(f"{acc} = {init}")
        outside = dict(self.values)
        self.vector_math(r.body, r.axis)   # exp of the body for the whole axis first (same values)
        lv = self.fresh("r")
        self.loopvar[r.axis] = lv
        self.line(f"for {lv} in range({self.size(r.axis.size)}):")
        self.ind += 1
        inner = bound | {r.axis}
        raw = self.nan_raw
        if r.op == "sum":
            self.nan_raw = False     # this loop only finds whether the sum is NaN (below)
        for sub in self.pending([r.body], inner):
            self.emit_reduce(sub, inner)
        self.share([r.body])
        v = self.ex(r.body)
        if r.op == "sum":
            self.line(f"{acc} += {self.summand(r)}")
        elif r.op == "max":
            self.line(f"{acc} = _max({acc}, {v})")
        else:
            self.line(f"{acc} = _min({acc}, {v})")
        self.nan_raw = raw
        self.values = outside  # values computed inside the loop are not visible outside
        self.ind -= 1
        if r.op == "sum" and self.nan_raw:
            # the NaN rule (NAN_RULE): a sum that ends in NaN is summed again with the helpers,
            # which decide its bits; a select on the accumulator's chain at every step made a
            # plain 1024 x 1024 float32 row sum 4.1 times slower on one M1 core, the second pass
            # costs nothing measurable (0.92 ms both)
            self.line(f"if {acc} != {acc}:")
            self.ind += 1
            self.line(f"{acc} = {init}")
            self.line(f"for {lv} in range({self.size(r.axis.size)}):")
            self.ind += 1
            for sub in self.pending([r.body], inner):
                self.emit_reduce(sub, inner)
            self.nan_used = True
            self.line(f"{acc} = _nadd({acc}, {self.summand(r)})")
            self.values = outside
            self.ind -= 2
        self.values[r] = acc

    @staticmethod
    def _two_value(body) -> bool:
        """A select between two float constants that differ as numbers and are not NaN (a non
        finite guard: where(not finite(x), 1.0, 0.0)): its max or min over an axis is decided by
        whether the larger (smaller) constant occurs at all, whatever the order."""
        if not isinstance(body, Where) or not isinstance(body.a, Const) or not isinstance(body.b, Const):
            return False
        a, b = body.a.value, body.b.value
        return (isinstance(a, float) and isinstance(b, float) and a == a and b == b and a != b)

    def emit_two_value(self, r: Reduce, bound: Set[Axis], acc: str, init: str):
        """max / min of a two value select as a count of the elements that take the winning
        constant (an integer sum, order free, which LLVM vectorizes): the same value as the
        sequential _max / _min (the two constants differ as numbers, so never a +0 / -0 tie),
        and the start value over an empty axis. Before: a branchy float chain, 0.7 ms per 1M
        element guard in the MLP train step."""
        a, b = r.body.a.value, r.body.b.value
        win_a = (a > b) == (r.op == "max")
        hit, lv = self.fresh("hit"), self.fresh("r")
        self.loopvar[r.axis] = lv
        self.line(f"{hit} = 0")
        self.line(f"for {lv} in range({self.size(r.axis.size)}):")
        self.ind += 1
        inner = bound | {r.axis}
        saved = dict(self.values)
        for sub in self.pending([r.body.cond], inner):
            self.emit_reduce(sub, inner)
        self.share([r.body.cond])
        c = self.ex(r.body.cond)
        self.line(f"{hit} += 1 if ({c}) else 0" if win_a else f"{hit} += 0 if ({c}) else 1")
        self.values = saved
        self.ind -= 1
        win, lose = (a, b) if win_a else (b, a)
        n = self.size(r.axis.size)
        lit = lambda v: "math.inf" if v == math.inf else "(-math.inf)" if v == -math.inf else repr(v)  # noqa: E731
        self.line(f"{acc} = {lit(win)} if {hit} > 0 else ({lit(lose)} if {n} > 0 else {init})")
        self.values[r] = acc

    def emit_osum(self, r: Reduce, bound: Set[Axis]):
        """Order free sum (kernel/ordersum.py): the body is rounded to float32, the anchor
        exponent is found in a first pass, the exact int64 total in a second."""
        emax, tot, nan, pinf, ninf = (self.fresh(p) for p in ("oe", "ot", "on", "op", "om"))
        self.line(f"{emax} = 1")
        for v in (tot, nan, pinf, ninf):
            self.line(f"{v} = np.int64(0)")
        inner = bound | {r.axis}
        for step in (0, 1):
            lv = self.fresh("r")
            self.loopvar[r.axis] = lv
            self.line(f"for {lv} in range({self.size(r.axis.size)}):")
            self.ind += 1
            saved = dict(self.values)
            for sub in self.pending([r.body], inner):
                self.emit_reduce(sub, inner)
            v = self.fresh("ov")
            self.share([r.body])
            self.line(f"{v} = float(np.float32({self.ex(r.body)}))")
            if step == 0:
                self.line(f"{emax} = max({emax}, _os_exp({v}))")
            else:
                self.line(f"{tot} += _os_q({v}, {emax})")
                self.line(f"if {v} != {v}:")
                self.line(f"    {nan} += 1")
                self.line(f"elif {v} == math.inf:")
                self.line(f"    {pinf} += 1")
                self.line(f"elif {v} == -math.inf:")
                self.line(f"    {ninf} += 1")
            self.values = saved
            self.ind -= 1
        acc = self.fresh("acc")
        self.line(f"{acc} = _os_finish({tot}, {emax}, {nan}, {pinf}, {ninf})")
        self.values[r] = acc

    # ------------------------------------------------------------------ tiled contractions
    # An output whose reductions are plain sums at the innermost loop level (a matmul, a batched
    # matmul, a fused linear layer, the twin products of a gated MLP, a convolution) is written as tiles instead of one
    # element at a time. Every element still starts its float64 accumulator from 0.0 and adds the
    # same body terms in the same order of the reduction axis, so its bits are the bits of the
    # plain loop nest; only the order in which elements are computed changes. Two forms:
    #
    # * vector form: a tile of TILE_ROWS rows by up to TILE_COLS columns of the last output axis
    #   keeps its accumulators in a small float64 array; the inner loop runs along the columns, so
    #   LLVM vectorizes it (every lane is a different element, no reassociation). A load whose
    #   column index is not its last dimension reads a copy with that dimension moved last, made
    #   once per call (the weight of x @ w.T).
    # * scalar form: UNROLL columns at once, each with its own accumulator, so consecutive adds do
    #   not wait on each other. Used when a load cannot be read along the columns (a strided
    #   convolution window) and when the vector form would need a copy but there are fewer rows
    #   than TILE_ROWS (one decode token): the copy would cost as much as the product.
    #
    # The parallel loop runs over all tiles, so a one row output (batch 1) is still parallel.

    def tiled_reduces(self, o: ir.Output):
        """The reduction chains of an output the tiled forms apply to, else None. A chain is a
        sum whose body holds exactly one further sum, down to a body with none (a convolution:
        channels, then kernel rows, then kernel columns; a matmul is a chain of one). Every chain
        sits at the innermost loop level and depends on the last output axis; there may be up
        to four (a gated MLP's two products, a convolution and its downsampling shortcut)."""
        if not o.axes or self.checks or self.opts.get("_break"):
            return None
        j = o.axes[-1]
        tops = [r for r in ir.top_reduces(o.expr) if r not in self.values]
        if not tops or len(tops) > 4:
            return None
        chains = []
        for r in tops:
            chain = [r]
            while True:
                c = chain[-1]
                if c.op != "sum" or c in self.values:
                    return None
                inner = [x for x in ir.top_reduces(c.body) if x not in self.values]
                if not inner:
                    break
                if len(inner) != 1 or len(chain) >= 4:
                    return None
                chain.append(inner[0])
            if j not in free_axes(chain[-1].body) or set(free_axes(r)) - set(o.axes):
                return None
            chains.append(chain)
        if self.pending([o.expr], set(o.axes[:-1])):
            return None
        return chains

    def column_loads(self, rs: Sequence[Reduce], j: Axis):
        """For the vector form: [(load, dim of j)] for loads in the bodies that index j, or None
        when one of them cannot be read along j (a strided load)."""
        out = []
        for r in rs:
            for n in ir.walk(r.body):
                if isinstance(n, Load) and j in n.axes() and all(n is not m for m, _ in out):
                    pos = [d for d, a in enumerate(n.index) if a == j]
                    if n.is_strided or len(pos) != 1:
                        return None
                    out.append((n, pos[0]))
        return out

    def vector_column(self, o: ir.Output, chains):
        """(column axis, column loads) for the vector form, or None. The last output axis when its
        loads allow it, else another output axis every chain's innermost body indexes (the output
        channels of a convolution, whose window loads are strided in the spatial axes). The
        levels above the innermost must be the plain nest (a level's body is the next sum)."""
        for ch in chains:
            for a, b in zip(ch, ch[1:]):
                if a.body is not b:
                    return None
        order = [o.axes[-1]] + [a for a in reversed(o.axes[:-1])]
        for c in order:
            if not all(c in free_axes(ch[-1].body) for ch in chains):
                continue
            cols = self.column_loads([ch[-1] for ch in chains], c)
            if cols is not None:
                return c, cols
        return None

    def hoistable(self, e: Expr, j: Axis) -> List[Expr]:
        """Largest subexpressions of e that do not depend on j (computed once per reduction step
        instead of once per column). Every load in range or guarded, every helper total: an
        expression computed outside its branch cannot fail."""
        out: List[Expr] = []
        seen = set()

        def go(n):
            if n in seen or n in self.values:
                return
            seen.add(n)
            if j not in free_axes(n):
                if not isinstance(n, (Const, Dim)):
                    out.append(n)
                return
            for c in n.children():
                go(c)

        go(e)
        return out

    def emit_rows(self, outer: Sequence[Axis], q: str) -> Dict[Axis, str]:
        """Index variables of row q of the outer axes (row major, the last outer axis fastest)."""
        names: Dict[Axis, str] = {}
        t = self.fresh("t")
        self.line(f"{t} = {q}")
        for a in reversed(outer[1:]):
            nm, t2 = self.fresh("i"), self.fresh("t")
            self.line(f"{nm} = {t} % {self.size(a.size)}")
            self.line(f"{t2} = {t} // {self.size(a.size)}")   # a new name: numba refuses a reassigned loop index
            names[a] = nm
            t = t2
        if outer:
            names[outer[0]] = t
        return names

    def _rows_count(self, axes) -> str:
        return " * ".join(self.size(a.size) for a in axes) if axes else "1"

    @staticmethod
    def _static_rows(axes):
        """The number of rows when every axis has a fixed size, else None. Branches on a fixed
        row count are decided here, so the kernel holds only the form it runs: less code for
        numba to compile."""
        n = 1
        for a in axes:
            if not isinstance(a.size, int):
                return None
            n *= a.size
        return n

    def rowsum_plan(self, o: ir.Output, chains):
        """(load, squared) when o is one sum per row of a float32 matrix with a fixed number of
        rows (a multiple of ROWSUM_ROWS) and columns (a multiple of 8): o[j] = sum over r of
        x[j, r], or of round32(x[j, r] * x[j, r]) (a gradient norm's sum of squares per row),
        stored as float32. Else None."""
        if len(chains) != 1 or len(chains[0]) != 1 or len(o.axes) != 1 or o.dtype != "float32":
            return None
        r = chains[0][0]
        if o.expr is not r or o.name in self.local or self.checks or r.op != "sum":
            return None
        body, sq = r.body, False
        if isinstance(body, Unary) and body.op == "round32" and isinstance(body.x, Binary) \
                and body.x.op == "mul" and body.x.a == body.x.b:
            body, sq = body.x.a, True
        if not isinstance(body, Load) or body.is_strided or body.buffer.dtype != "float32":
            return None
        j = o.axes[0]
        if len(body.index) != 2 or body.index[0] != j or body.index[1] != r.axis:
            return None
        N, R = j.size, r.axis.size
        if not (isinstance(N, int) and isinstance(R, int) and N > 0 and R > 0):
            return None
        if N % ROWSUM_ROWS or R % 8 or body.buffer.shape[1] != R:
            return None
        return body, sq

    def emit_rowsum(self, o: ir.Output, chains) -> bool:
        """Row sums ROWSUM_ROWS rows at a time with the rows transposed in registers
        (kernel/cpu_bits.rowsum16): each lane is one row's float64 accumulator from 0.0, r in
        order, and the float32 store with the canonical NaN, the bits of the scalar form, which
        runs when the operand's rows or the output are not contiguous (measured 0.21 to 0.085 ms
        for mlp_train's 1024 x 1024 gradient on 2 threads)."""
        plan = self.rowsum_plan(o, chains)
        if plan is None:
            return False
        ld, sq = plan
        self.uses_bits = True
        b = ld.buffer.name
        fr = self.fresh("f")
        self.line("# row sums (kernel/cpu_bits.rowsum16)")
        self.line(f"if {b}.strides[1] == 4 and {o.name}.strides[0] == 4:")
        self.ind += 1
        self.line(f"for {fr} in numba.prange({o.axes[0].size // ROWSUM_ROWS}):")
        self.line(f"    {'_rowsumsq16' if sq else '_rowsum16'}(np.int64({b}.ctypes.data) + {ROWSUM_ROWS} * {fr} * "
                  f"{b}.strides[0], {b}.strides[0], {chains[0][0].axis.size}, "
                  f"np.int64({o.name}_bits.ctypes.data) + {4 * ROWSUM_ROWS} * {fr})")
        self.ind -= 1
        self.line("else:")
        self.ind += 1
        self.emit_tiled(o, chains, rowsum=False)
        self.ind -= 1
        return True

    def emit_tiled(self, o: ir.Output, chains, rowsum=True):
        if self.emit_shared(o, chains):
            return
        if rowsum and self.emit_rowsum(o, chains):
            return
        outer, j = list(o.axes[:-1]), o.axes[-1]
        vec = self.vector_column(o, chains)
        self.line(f"# tiled contraction ({'vector and scalar' if vec is not None else 'scalar'} forms)")
        saved = dict(self.values)
        nr = self.fresh("nr")
        self.line(f"{nr} = {self._rows_count(outer)}")
        if vec is not None:
            c, cols = vec
            rest = [a for a in o.axes if a != c]
            moved = [(ld, d) for ld, d in cols if d != len(ld.index) - 1]
            nv = self.fresh("nr")
            self.line(f"{nv} = {self._rows_count(rest)}")
            fixed = self._static_rows(rest)
            if not moved or (fixed is not None and fixed >= TILE_ROWS):
                # no copy to pay for, or rows enough for it at a fixed size: only the vector form
                self.emit_vector(o, chains, c, rest, nv, cols, moved)
                self.values = saved
                return
            if fixed is not None:        # fewer fixed rows than a tile: only the scalar form
                vec = None
            else:
                self.line(f"if {nv} >= {TILE_ROWS}:")
                self.ind += 1
                self.emit_vector(o, chains, c, rest, nv, cols, moved)
                self.ind -= 1
                self.line("else:")
                self.ind += 1
        self.values = dict(saved)
        self.emit_scalar(o, chains, outer, j, self.size(j.size), nr)
        if vec is not None:
            self.ind -= 1
        self.values = saved

    def _bind(self, rs, lv):
        for r in rs:
            self.loopvar[r.axis] = lv

    def emit_chains(self, chains, j: Axis, jvals: Sequence[str], base) -> List[List[str]]:
        """The nested sums of every chain for the columns jvals, each column with its own
        accumulators at every level, in the loop order of emit_reduce: a level's accumulator
        starts from 0.0 inside the loop of the level above and is added to it once its own loop
        ends. Chains of one shape share their loops. Returns the outermost accumulators,
        [column][chain]."""
        groups: Dict[tuple, list] = {}
        for i, ch in enumerate(chains):
            groups.setdefault(tuple(c.axis.size for c in ch), []).append(i)
        top = [[None] * len(chains) for _ in jvals]
        for idx in groups.values():
            got = self._emit_chain_group([chains[i] for i in idx], j, jvals, base)
            for u in range(len(jvals)):
                for k, i in enumerate(idx):
                    top[u][i] = got[u][k]
        self.values = dict(base)
        return top

    def _emit_chain_group(self, chains, j, jvals, base):
        depth = len(chains[0])
        accs = [[[self.fresh("acc") for _ in chains] for _ in jvals] for _ in range(depth)]

        def level(k):
            for col in accs[k]:
                for a in col:
                    self.line(f"{a} = 0.0")
            lv = self.fresh("r")
            self._bind([c[k] for c in chains], lv)
            self.line(f"for {lv} in range({self.size(chains[0][k].axis.size)}):")
            self.ind += 1
            if k + 1 < depth:
                level(k + 1)
            for u, jv in enumerate(jvals):
                self.values = dict(base)
                self.loopvar[j] = jv
                for c, chain in enumerate(chains):
                    if k + 1 < depth:
                        self.values[chain[k + 1]] = accs[k + 1][u][c]
                    self.line(f"{accs[k][u][c]} += {self.summand(chain[k])}")
            self.ind -= 1

        level(0)
        return accs[0]

    def emit_scalar(self, o, chains, outer, j, N, nr):
        nct, f, q, j0 = self.fresh("nct"), self.fresh("f"), self.fresh("q"), self.fresh("j")
        U = max(2, UNROLL // (len(chains) * len(chains[0])))
        self.line(f"{nct} = ({N} + {U - 1}) // {U}")
        self.line(f"for {f} in numba.prange({nr} * {nct}):")
        self.ind += 1
        self.line(f"{q} = {f} // {nct}")
        self.line(f"{j0} = ({f} % {nct}) * {U}")
        self.loopvar.update(self.emit_rows(outer, q))
        base = dict(self.values)
        ix = ", ".join(self.loopvar[a] for a in outer)
        self.line(f"if {j0} + {U} <= {N}:")
        self.ind += 1
        jvals = [f"({j0} + {u})" if u else j0 for u in range(U)]
        accs = self.emit_chains(chains, j, jvals, base)
        for jv, col in zip(jvals, accs):
            self.values = dict(base)
            self.loopvar[j] = jv
            for chain, a in zip(chains, col):
                self.values[chain[0]] = a
            bound = self.share([o.expr])
            self.store(o, f"{ix + ', ' if ix else ''}{jv}", self.ex(o.expr))
            self.unshare(bound)          # one column's locals; the next column binds its own
        self.ind -= 1
        self.line("else:")
        self.ind += 1
        jj = self.fresh("j")
        self.line(f"for {jj} in range({j0}, {N}):")
        self.ind += 1
        accs = self.emit_chains(chains, j, [jj], base)
        self.loopvar[j] = jj
        for chain, a in zip(chains, accs[0]):
            self.values[chain[0]] = a
        bound = self.share([o.expr])
        self.store(o, f"{ix + ', ' if ix else ''}{jj}", self.ex(o.expr))
        self.unshare(bound)
        self.ind -= 3

    def emit_vector(self, o, chains, c, rest, nr, cols, moved):
        """Vector form over column axis c; rest = the other output axes, flattened into rows."""
        N = self.size(c.size)
        copies: Dict[tuple, str] = {}
        for ld, d in moved:
            perm = tuple(x for x in range(len(ld.index)) if x != d) + (d,)
            key = (ld.buffer.name, d)
            if key in copies:
                continue
            nm = self.fresh("tb")
            shp = [self.size(ld.buffer.shape[x]) for x in perm]
            self.line(f"{nm} = np.empty(({', '.join(shp)},), dtype={ld.buffer.name}.dtype)")
            qs = [self.fresh("c") for _ in perm]
            for k2, (qv, s) in enumerate(zip(qs, shp)):
                self.line(f"for {qv} in {'numba.prange' if k2 == 0 else 'range'}({s}):")
                self.ind += 1
            src = [""] * len(perm)
            for qv, x in zip(qs, perm):
                src[x] = qv
            self.line(f"{nm}[{', '.join(qs)}] = {ld.buffer.name}[{', '.join(src)}]")
            self.ind -= len(perm)
            copies[key] = nm
        nct, nrt, f, q0, j0, n, nv = (self.fresh(p) for p in ("nct", "nrt", "f", "q", "j", "n", "nv"))
        nacc = sum(len(ch) for ch in chains)
        # rows per tile: fewer for several chains or a deep chain (a convolution), whose unrolled
        # rows would multiply the code numba compiles; one when a fixed row count is below it
        rows = max(1, TILE_ROWS // (len(chains) * (2 if len(chains[0]) > 1 else 1)))
        fixed = self._static_rows(rest)
        if fixed is not None and fixed < rows:
            rows = 1
        self.line(f"{nct} = ({N} + {TILE_COLS - 1}) // {TILE_COLS}")
        self.line(f"{nrt} = ({nr} + {rows - 1}) // {rows}")
        self.line(f"for {f} in numba.prange({nrt} * {nct}):")
        self.ind += 1
        self.line(f"{q0} = ({f} // {nct}) * {rows}")
        self.line(f"{j0} = ({f} % {nct}) * {TILE_COLS}")
        self.line(f"{n} = min({TILE_COLS}, {N} - {j0})")
        self.line(f"{nv} = min({rows}, {nr} - {q0})")
        accm = self.fresh("acc")
        self.line(f"{accm} = np.empty(({rows * nacc}, {TILE_COLS}))")
        base = dict(self.values)
        tile = (o, chains, c, rest, accm, j0, n, cols, copies, base)
        whole = rows > 1 and fixed is not None and fixed % rows == 0   # never a partial tile
        vv = self.fresh("v")
        if whole:
            self.emit_vector_rows(tile, [f"({q0} + {v})" if v else q0 for v in range(rows)],
                                  [str(v * nacc) for v in range(rows)])
        else:
            if rows > 1:
                self.line(f"if {nv} == {rows}:")
                self.ind += 1
                self.emit_vector_rows(tile, [f"({q0} + {v})" if v else q0 for v in range(rows)],
                                      [str(v * nacc) for v in range(rows)])
                self.ind -= 1
                self.line("else:")
                self.ind += 1
            self.line(f"for {vv} in range({nv}):")
            self.ind += 1
            self.emit_vector_rows(tile, [f"({q0} + {vv})"], [f"{vv} * {nacc}"])
            self.ind -= 1 + (1 if rows > 1 else 0)
        # the stores, one loop for every row of the tile (row v keeps its arrays at v * nacc)
        self.values = dict(base)
        self.line(f"for {vv} in range({nv}):")
        self.ind += 1
        self.loopvar.update(self.emit_rows(rest, f"({q0} + {vv})"))
        u = self.fresh("u")
        self.loopvar[c] = f"({j0} + {u})"
        self.line(f"for {u} in range({n}):")
        self.ind += 1
        tops, off = [], 0
        for ch in chains:
            t = self.fresh("a")
            self.line(f"{t} = {accm}[{vv} * {nacc} + {off}, {u}]")
            tops.append(t)
            off += len(ch)
        for ch, t in zip(chains, tops):
            self.values[ch[0]] = t
        ix = ", ".join(self.loopvar[a] for a in o.axes)
        bound = self.share([o.expr])
        self.store(o, ix, self.ex(o.expr))
        self.unshare(bound)
        self.ind -= 3
        self.values = base

    def emit_vector_rows(self, tile, qs, slots):
        """One tile: rows qs (row expressions), the columns j0 .. j0 + n of axis c. Every chain
        level keeps one float64 array per row; a level's array starts at 0.0 inside the loop of
        the level above and is added to it after its own loop, element by element (emit_chains)."""
        o, chains, c, rest, accm, j0, n, cols, copies, base = tile
        rows = [self.emit_rows(rest, q) for q in qs]
        # accs[v][chain][level]
        accs = []
        for v in range(len(qs)):
            per, slot = [], 0
            for ch in chains:
                lv_names = []
                for _ in ch:
                    a = self.fresh("av")
                    self.line(f"{a} = {accm}[{slots[v]} + {slot}]")
                    slot += 1
                    lv_names.append(a)
                per.append(lv_names)
            accs.append(per)
        u = self.fresh("u")
        for ci, ch in enumerate(chains):
            self._vector_level(tile, rows, accs, ci, 0, u)

    def _vector_level(self, tile, rows, accs, ci, k, u):
        o, chains, c, rest, accm, j0, n, cols, copies, base = tile
        ch = chains[ci]
        self.line(f"for {u} in range({n}):")
        for v in range(len(rows)):
            self.line(f"    {accs[v][ci][k]}[{u}] = 0.0")
        lv = self.fresh("r")
        self.loopvar[ch[k].axis] = lv
        self.line(f"for {lv} in range({self.size(ch[k].axis.size)}):")
        self.ind += 1
        if k + 1 < len(ch):
            self._vector_level(tile, rows, accs, ci, k + 1, u)
            self.line(f"for {u} in range({n}):")
            for v in range(len(rows)):
                self.line(f"    {accs[v][ci][k]}[{u}] += {accs[v][ci][k + 1]}[{u}]")
            self.ind -= 1
            return
        bodies = []
        slices: Dict[str, str] = {}
        for v, rv in enumerate(rows):
            self.values = dict(base)
            self.loopvar.update(rv)
            self.loopvar[ch[k].axis] = lv
            self.loopvar[c] = f"({j0} + {u})"
            # a slice along the columns for every load that indexes c: read as sl[u]
            for ld, d in cols:
                if ld not in set(ir.walk(ch[k].body)):
                    continue
                if d != len(ld.index) - 1:
                    nm = copies[(ld.buffer.name, d)]
                    idx = [a for x, a in enumerate(ld.index) if x != d]
                else:
                    nm, idx = ld.buffer.name, list(ld.index[:-1])
                parts = [self._index_text(ld, a) for a in idx]
                text = f"{nm}[{', '.join(parts + [f'{j0}:{j0} + {n}'])}]"
                sl = slices.get(text)
                if sl is None:          # rows that read the same slice (a weight) share it
                    sl = slices[text] = self.fresh("sl")
                    self.line(f"{sl} = {text}")
                self.values[ld] = f"{sl}[{u}]"
            for h in self.hoistable(ch[k].body, c):
                hv = self.fresh("h")
                self.line(f"{hv} = {self.ex(h)}")
                self.values[h] = hv
            bodies.append(self.summand(ch[k]))
        self.line(f"for {u} in range({n}):")
        for v, b in enumerate(bodies):
            self.line(f"    {accs[v][ci][k]}[{u}] += {b}")
        self.ind -= 1

    def _index_text(self, ld: Load, a) -> str:
        if isinstance(a, Axis):
            return self.loopvar[a]
        if isinstance(a, int):
            return str(a)
        raise ir.IRError("internal: strided index in a column load")

    # ------------------------------------------------------------------ flat rows, hoisted products
    # flat rows: the axes before the last one run as one parallel loop over all their rows, so an
    # output with a batch of 1 in front ([1, T, D]) is still parallel. Row statistics are computed
    # once per row as before.
    # hoisted inner contractions: a plain sum nested in another reduction (the matmul inside a
    # fused residual plus RMSNorm, the attention scores inside the softmax max, sum and weighted
    # sum) is computed inside every loop that needs it, so the same dot products run two or three
    # times. Each distinct one is computed once into a float64 buffer and read from there: the
    # same accumulator values, so the same bits. Below HOIST_ROWS rows the buffer holds every row
    # and is computed as one tiled product (parallel over its columns); from HOIST_ROWS rows on
    # every row computes its own slice inside the parallel row loop.

    def flat_ok(self, o: ir.Output) -> bool:
        if len(o.axes) < 2:
            return False
        return not any(self.pending([o.expr], set(o.axes[:d])) for d in range(len(o.axes) - 1))

    def inner_groups(self, o: ir.Output):
        """[(canonical reduction, its column axis, [(reduction, column axis)])] for the inner
        contractions of o worth hoisting, or []."""
        outer = set(o.axes[:-1])
        nested = set()
        for n in ir.walk(o.expr):
            if isinstance(n, Reduce):
                for m in ir.walk(n.body):
                    if isinstance(m, Reduce):
                        nested.add(m)
        groups: Dict[Expr, list] = {}
        canon_of: Dict[tuple, Axis] = {}
        for n in ir.walk(o.expr):
            if not isinstance(n, Reduce) or n.op != "sum" or ir.contains_reduce(n.body) or n in self.values:
                continue
            extra = set(free_axes(n)) - outer
            if len(extra) != 1:
                continue
            c = next(iter(extra))
            ca = canon_of.setdefault((c.size,), Axis(f"_hc{len(canon_of)}", c.size))
            key = ir.substitute(n, {c: ca})
            groups.setdefault(key, [ca, []])[1].append((n, c))
        out = []
        for key, (ca, members) in groups.items():
            if any(m in nested for m, _ in members):
                out.append((key, ca, members))
        return out

    def emit_hoisted_shared(self, o: ir.Output, groups) -> bool:
        """Every hoisted product in a shared kernel, by chunks of rows: one form at every size,
        the buffer bounded (HOIST_ELEMS float64 per product)."""
        outer = list(o.axes[:-1])
        if len(outer) > 3:
            return False
        plans = []
        for key, ca, members in groups:
            plan = self.shared_plan(ir.Output("_hoist", outer + [ca], key), [[key]])
            if plan is None or plan[0][0] != "gemm":
                return False
            plans.append(plan[0][2])
        self.uses_shared = True
        pad_outer = [None] * (3 - len(outer)) + outer
        nr, ch, q0, qn = self.fresh("nr"), self.fresh("ch"), self.fresh("q"), self.fresh("qn")
        self.line("# hoisted inner contractions in shared kernels, by chunks of rows")
        self.line(f"{nr} = {self._rows_count(outer)}")
        widest = " , ".join(self.size(ca.size) for _, ca, _ in groups)
        self.line(f"{ch} = max(1, min({nr}, {HOIST_ELEMS} // max(1, {widest if len(groups) == 1 else 'max(' + widest + ')'})))")
        saved = dict(self.values)
        bufs = []
        for (key, ca, members), (a, b) in zip(groups, plans):
            va = self._view(a, pad_outer + [key.axis])
            vb = self._view(b, pad_outer + [key.axis, ca])
            pb = self.fresh("pb")
            self.line(f"{pb} = np.empty(({ch}, {self.size(ca.size)}))")
            bufs.append((pb, va, vb))
            for m, c in members:
                self.values[m] = (lambda pb=pb, c=c: f"{pb}[{self.flat_row}, {self.loopvar[c]}]")
        self.line(f"for {q0} in range(0, {nr}, {ch}):")
        self.ind += 1
        self.line(f"{qn} = min({ch}, {nr} - {q0})")
        for pb, va, vb in bufs:
            self.line(f"_sh.contract({va}, {vb}, {pb}, {q0}, {qn})")
        self.emit_flat(o, rows=(q0, qn))
        self.ind -= 1
        self.values = saved
        return True

    def emit_hoisted(self, o: ir.Output, groups):
        if self.emit_hoisted_shared(o, groups):
            return
        outer = list(o.axes[:-1])
        nr = self.fresh("nr")
        self.line("# hoisted inner contractions")
        self.line(f"{nr} = " + " * ".join(self.size(a.size) for a in outer))
        saved = dict(self.values)
        fixed = self._static_rows(outer)
        if fixed is not None and fixed >= HOIST_ROWS:      # a fixed size decides the branch here
            self.emit_flat(o, groups)
            self.values = saved
            return
        if fixed is None:
            self.line(f"if {nr} < {HOIST_ROWS}:")
            self.ind += 1
        for key, ca, members in groups:
            pb = self.fresh("pb")
            shp = [self.size(a.size) for a in outer] + [self.size(ca.size)]
            self.line(f"{pb} = np.empty(({', '.join(shp)},))")
            self.local.add(pb)
            self.emit_plain(ir.Output(pb, outer + [ca], key))
            for m, c in members:
                self.values[m] = (lambda pb=pb, c=c: f"{pb}[{', '.join(self.loopvar[a] for a in outer)}, "
                                                     f"{self.loopvar[c]}]")
        self.emit_flat(o)
        self.values = dict(saved)
        if fixed is not None:
            self.values = saved
            return
        self.ind -= 1
        self.line("else:")
        self.ind += 1
        self.emit_flat(o, groups)
        self.ind -= 1
        self.values = saved

    # ------------------------------------------------------------------ shared contraction kernels
    # A chain that is a plain product of two loads (a matmul, a linear layer, attention scores, a
    # standard convolution window) runs in kernel/cpu_shared.py, compiled once per dtype and layout
    # signature for every kernel of the process; this kernel only builds strided views, calls it,
    # and runs its epilogue over the float64 accumulators (flat rows). Same bits as the loop nests.

    @staticmethod
    def _product_loads(body):
        if isinstance(body, Binary) and body.op == "mul" and isinstance(body.a, Load) and isinstance(body.b, Load):
            return body.a, body.b
        return None

    def _view(self, ld: Load, targets, fix=None) -> str:
        """as_strided view of ld's buffer with one dim per target (an Axis, or None for a size 1
        pad dim); constant indices are sliced off first, an axis the load does not index gets
        stride 0. fix: (axis, variable name), an axis indexed at that variable (sliced off too)."""
        fa, fv = fix if fix is not None else (None, None)
        idx = [str(a) if isinstance(a, int) else fv if a == fa else ":" for a in ld.index]
        dims = [a for a in ld.index if isinstance(a, Axis) and a != fa]
        base = ld.buffer.name if all(i == ":" for i in idx) else f"{ld.buffer.name}[{', '.join(idx)}]"
        if base != ld.buffer.name:
            nm = self.fresh("bv")
            self.line(f"{nm} = {base}")
            base = nm
        shape, strides = [], []
        for t in targets:
            shape.append("1" if t is None else self.size(t.size))
            strides.append(f"{base}.strides[{dims.index(t)}]" if t is not None and t in dims else "0")
        v = self.fresh("vw")
        self.line(f"{v} = _as_strided({base}, shape=({', '.join(shape)},), strides=({', '.join(strides)},))")
        return v

    def shared_plan(self, o: ir.Output, chains):
        """[(kind, chain, details)] when every chain fits a shared kernel, else None."""
        outer, j = list(o.axes[:-1]), o.axes[-1]
        plan = []
        for ch in chains:
            loads = self._product_loads(ch[-1].body)
            if loads is None:
                return None
            if len(ch) == 1 and len(outer) <= 4:
                a, b = loads
                if j in a.axes():
                    a, b = b, a
                if j in a.axes() or j not in b.axes() or a.is_strided or b.is_strided:
                    return None
                if len(outer) == 4 and b.index[-1] != ch[0].axis:
                    # four row axes when the weight is read along k (attention scores: contract's
                    # wide form); contiguous columns (the values) keep the tiled loop nest here
                    return None
                ok = set(outer) | {ch[0].axis}
                if not set(a.axes()) <= ok or not set(b.axes()) <= ok | {j}:
                    return None
                plan.append(("gemm", ch, (a, b)))
                continue
            if len(ch) == 3 and len(o.axes) == 4:
                conv = self._conv_match(o, ch, loads)
                if conv is None:
                    return None
                plan.append(("conv", ch, conv))
                continue
            return None
        return plan

    def _conv_match(self, o, ch, loads):
        n, oc, i, jx = o.axes
        c, u, v = (r.axis for r in ch)
        for x, w in (loads, loads[::-1]):
            if not x.is_strided:
                continue
            blocked = self._weight_blocks(w, oc, c, u, v)
            if not blocked and (w.is_strided or tuple(w.index) != (oc, c, u, v)):
                continue
            if len(x.index) != 4 or x.index[0] != n or x.index[1] != c:
                continue
            win = []
            for a, out_ax, tap in ((x.index[2], i, u), (x.index[3], jx, v)):
                if not isinstance(a, ir.Strided) or a.exact != 1 or len(a.terms) != 2:
                    break
                m = {}
                for t in a.terms:
                    if t.div != 1 or t.mod:
                        break
                    m[t.axis] = t.coeff * t.mul
                if set(m) != {out_ax, tap} or m[out_ax] < 1 or m[tap] < 1:
                    break
                win.append((m[out_ax], m[tap], -a.offset))
            if len(win) != 2:
                continue
            padded = "blk" if blocked else x.pad is not None
            return (x, w, win, padded)
        return None

    @staticmethod
    def _weight_blocks(w, oc, c, u, v) -> bool:
        """Whether w is a 3 x 3 conv weight stored in blocks of output channels
        (compiler/conv_rules._cpu_weight_blocks): w[oc // B, c, 3 u + v, oc % B] of a float32
        [ceil(O / B), C, 9, B] buffer, B = cpu_shared.CONVB_MB, or of a float64 one (a wide derived
        constant: conv_blkd_KxK)."""
        from .cpu_shared import CONVB_MB, CONVB_TAPS
        if len(w.index) != 4 or len(w.buffer.shape) != 4 or w.buffer.dtype not in ("float32", "float64") \
                or w.index[1] != c:
            return False
        if (u.size, v.size) not in CONVB_TAPS or tuple(w.buffer.shape[2:]) != (u.size * v.size, CONVB_MB):
            return False

        def terms(a):
            if not isinstance(a, ir.Strided) or a.exact != 1 or a.offset != 0:
                return None
            return sorted((t.axis.name, t.coeff, t.mul, t.div, t.mod) for t in a.terms)
        return (terms(w.index[0]) == [(oc.name, 1, 1, CONVB_MB, 0)]
                and terms(w.index[3]) == [(oc.name, 1, 1, 1, CONVB_MB)]
                and terms(w.index[2]) == sorted([(u.name, v.size, 1, 1, 0), (v.name, 1, 1, 1, 0)]))

    def _product_only(self, o: ir.Output, plan) -> bool:
        """Whether o is one float32 product of two float32 loads over two axes and nothing else
        (no epilogue, no compiled in checks): contract32 writes it."""
        if len(plan) != 1 or plan[0][0] != "gemm" or self.checks or o.name in self.local or len(o.axes) != 2:
            return False
        _, ch, (a, b) = plan[0]
        return (o.expr is ch[0] and o.dtype == "float32" and a.buffer.dtype == "float32"
                and b.buffer.dtype == "float32")

    def emit_shared(self, o: ir.Output, chains) -> bool:
        plan = self.shared_plan(o, chains)
        if plan is None:
            return False
        self.uses_shared = True
        outer, j = list(o.axes[:-1]), o.axes[-1]
        pad_outer = [None] * (3 - len(outer)) + outer if len(outer) <= 3 else outer
        self.line("# shared contraction kernels (kernel/cpu_shared.py)")
        if self._product_only(o, plan):
            # the output is the product itself (a weight gradient dW = dY^T X): contract32 stores
            # the float32 results from its register tiles, the epilogue's rounding and NaN store
            (_, ch, (a, b)), = plan
            va = self._view(a, pad_outer + [ch[0].axis])
            vb = self._view(b, pad_outer + [ch[0].axis, j])
            self.line(f"_sh.contract32({va}, {vb}, {o.name}, 0, {self._rows_count(outer)})")
            return True
        saved = dict(self.values)
        for kind, ch, det in plan:
            cn = self.fresh("cs")
            if kind == "gemm" and len(outer) == 4:
                # four row axes (attention over [batch, kv head, group, query]): one call per index
                # of axis 0, on its block of rows (contract takes three row axes); the rows are
                # the flat rows' order, so each element is the same sum
                a, b = det
                rows, rest = self._rows_count(outer), self._rows_count(outer[1:])
                self.line(f"{cn} = np.empty(({rows}, {self.size(j.size)}))")
                g = self.fresh("g")
                self.line(f"for {g} in range({self.size(outer[0].size)}):")
                self.ind += 1
                va = self._view(a, outer[1:] + [ch[0].axis], fix=(outer[0], g))
                vb = self._view(b, outer[1:] + [ch[0].axis, j], fix=(outer[0], g))
                self.line(f"_sh.contract({va}, {vb}, {cn}[{g} * ({rest}):({g} + 1) * ({rest})], 0, {rest})")
                self.ind -= 1
                self.values[ch[0]] = (lambda cn=cn: f"{cn}[{self.flat_row}, {self.loopvar[j]}]")
            elif kind == "gemm":
                a, b = det
                va = self._view(a, pad_outer + [ch[0].axis])
                vb = self._view(b, pad_outer + [ch[0].axis, j])
                rows = self._rows_count(outer)
                self.line(f"{cn} = np.empty(({rows}, {self.size(j.size)}))")
                self.line(f"_sh.contract({va}, {vb}, {cn}, 0, {rows})")
                self.values[ch[0]] = (lambda cn=cn: f"{cn}[{self.flat_row}, {self.loopvar[j]}]")
            else:
                x, w, win, padded = det
                (sh, dh, ph), (sw, dw, pw) = win
                shp = [self.size(a.size) for a in o.axes]
                self.line(f"{cn} = np.empty(({', '.join(shp)},))")
                pv = "0.0" if x.pad is None else repr(float(x.pad)) if x.pad == x.pad and abs(x.pad) != math.inf \
                    else ("math.nan" if x.pad != x.pad else ("math.inf" if x.pad > 0 else "(-math.inf)"))
                taps = tuple(w.buffer.shape[2:4])
                # one shared kernel per kernel size with register tiles (cpu_shared.CONV_TAPS)
                suffix = f"_{taps[0]}x{taps[1]}" if taps in CONV_TAPS else ""
                if padded == "blk":     # the weight in blocks of output channels (_weight_blocks)
                    k = ch[1].axis.size
                    # float64 blocks (a wide derived constant): conv_blkd reads them without widening
                    mode, suffix = "blkd" if w.buffer.dtype == "float64" else "blk", f"_{k}x{k}"
                else:
                    mode = "pad" if padded else "plain"
                self.line(f"_sh.conv_{mode}{suffix}({x.buffer.name}, {w.buffer.name}, {cn}, "
                          f"{sh}, {sw}, {ph}, {pw}, {dh}, {dw}, {pv})")
                self.values[ch[0]] = (lambda cn=cn: f"{cn}[" + ", ".join(self.loopvar[t] for t in o.axes) + "]")
        self.emit_flat(o)
        self.values = saved
        return True

    # ------------------------------------------------------------------ row copies
    # A flat kernel whose element is, under conditions on the row alone, a load of one input of the
    # output's dtype along the last axis (a copy; torch.cat and torch.stack lower to a chain of
    # wheres on the row index over such loads) stores each row by a copy of addresses
    # (cpu_shared.rowcopy32 / 64): the where conditions and the bounds of a strided index are
    # decided once per row, not per element, and each chunk of rows steps its row indices instead
    # of dividing the row number on every row. The stored bits are those of store(): a value of
    # the output's dtype stored as itself (a float32 load widened to float64 by the where and
    # rounded back is the same value), a NaN as the canonical one, the pad value rounded as the
    # store rounds it. The S7 decode step's two stacks of the KV cache measured 40 us each before.

    COPY_LEAVES = 16   # most row copies (where branches) per kernel of the copy form

    def copy_plan(self, o: ir.Output):
        """The where tree of o as ("if", cond, then, else) and ("copy", load) nodes when every
        condition depends on the row alone and every leaf is a row copy, else None."""
        outer, j = list(o.axes[:-1]), o.axes[-1]
        if not outer or o.dtype not in ("float32", "float64") or o.name in self.local or self.checks \
                or not self.tile or self.opts.get("_break") or o.expr in self.values:
            return None
        rowax = set(outer)
        count = [0]

        def row_only(e):
            return all(not isinstance(n, Reduce) and n not in self.values for n in ir.walk(e)) \
                and set(free_axes(e)) <= rowax

        def go(e):
            if isinstance(e, Where):
                if not row_only(e.cond):
                    return None
                a, b = go(e.a), go(e.b)
                return None if a is None or b is None else ("if", e.cond, a, b)
            if not isinstance(e, Load) or e.buffer.dtype != o.dtype or e.index[-1] != j:
                return None
            for a in e.index[:-1]:
                axes = (a,) if isinstance(a, Axis) else a.axes() if not isinstance(a, int) else ()
                if not set(axes) <= rowax:
                    return None
            count[0] += 1
            return ("copy", e) if count[0] <= self.COPY_LEAVES else None

        return go(o.expr)

    def emit_copy_rows(self, o: ir.Output, plan):
        outer, j = list(o.axes[:-1]), o.axes[-1]
        self.uses_bits = True
        self.uses_rowcopy = True
        w = "32" if o.dtype == "float32" else "64"
        nr, nch, ch, lo, hi, f = (self.fresh(p) for p in ("nr", "nch", "ch", "lo", "hi", "f"))
        self.line(f"# row copies (kernel/cpu_shared.rowcopy{w})")
        self.line(f"{nr} = {self._rows_count(outer)}")
        self.line(f"{nch} = min({nr}, numba.get_num_threads())")
        self.line(f"for {ch} in numba.prange({nch}):")
        self.ind += 1
        self.line(f"{lo} = {ch} * {nr} // {nch}")
        self.line(f"{hi} = ({ch} + 1) * {nr} // {nch}")
        names = self.emit_rows(outer, lo)
        self.loopvar.update(names)
        self.line(f"for {f} in range({lo}, {hi}):")
        self.ind += 1
        self.flat_row = f
        n = self.size(j.size)
        self.loopvar[j] = "0"     # the last index of a row copy's load: the row starts at element 0
        ob = f"{o.name}_bits"
        last = len(o.axes) - 1
        dst = " + ".join([f"{ob}.ctypes.data"] + [f"{names[a]} * {ob}.strides[{d}]" for d, a in enumerate(outer)])
        dstride = f"{ob}.strides[{last}]"

        def node(t):
            if t[0] == "if":
                self.line(f"if {self.ex(t[1])}:")
                self.ind += 1
                node(t[2])
                self.ind -= 1
                self.line("else:")
                self.ind += 1
                node(t[3])
                self.ind -= 1
                return
            e = t[1]
            ix, conds = self.load_parts(e) if e.is_strided else ([self.loopvar[a] if isinstance(a, Axis) else str(a)
                                                                for a in e.index], [])
            b = e.buffer.name
            src = " + ".join([f"{b}.ctypes.data"] + [f"({x}) * {b}.strides[{d}]" for d, x in enumerate(ix[:-1])])
            copy = f"_rowcopy{w}({src}, {b}.strides[{len(ix) - 1}], {dst}, {dstride}, {n})"
            if not conds or e.pad is None:
                self.line(copy)
                return
            cast = "np.float32" if w == "32" else "np.float64"
            self.line(f"if {' and '.join(conds)}:")
            self.line(f"    {copy}")
            self.line("else:")
            self.line(f"    _rowfill{w}({dst}, {dstride}, {n}, _f{w}bits({cast}({self.pad_text(e.pad)})))")

        node(plan)
        # the next row's indices: the last row axis fastest
        for d in range(len(outer) - 1, 0, -1):
            v = names[outer[d]]
            self.line(f"{v} += 1")
            self.line(f"if {v} == {self.size(outer[d].size)}:")
            self.ind += 1
            self.line(f"{v} = 0")
        self.line(f"{names[outer[0]]} += 1")
        self.ind -= len(outer) - 1
        self.ind -= 2

    def emit_flat(self, o: ir.Output, groups=(), rows=None):
        """rows: (first row, row count) variable names for a chunk of the rows, else all rows.
        self.flat_row is the row's index inside the loop (from 0), for buffers kept per chunk."""
        if not groups and rows is None:
            plan = self.copy_plan(o)
            if plan is not None:
                return self.emit_copy_rows(o, plan)
        outer, j = list(o.axes[:-1]), o.axes[-1]
        saved = dict(self.values)
        nr, f = self.fresh("nr"), self.fresh("f")
        self.line(f"{nr} = {self._rows_count(outer) if rows is None else rows[1]}")
        self.line(f"for {f} in numba.prange({nr}):")
        self.ind += 1
        self.flat_row = f
        self.loopvar.update(self.emit_rows(outer, f if rows is None else f"({rows[0]} + {f})"))
        bound = set(outer)
        vx_outer = self.vx_rows
        self.vx_rows = {}
        for key, ca, members in groups:
            pb, cc = self.fresh("pb"), self.fresh("c")
            self.line(f"{pb} = np.empty({self.size(ca.size)})")
            self.line(f"for {cc} in range({self.size(ca.size)}):")
            self.ind += 1
            self.loopvar[ca] = cc
            keep = dict(self.values)
            self.emit_reduce(key, bound | {ca})
            self.line(f"{pb}[{cc}] = {self.values[key]}")
            self.values = keep
            self.ind -= 1
            for m, c in members:
                self.values[m] = (lambda pb=pb, c=c: f"{pb}[{self.loopvar[c]}]")
        for r in self.pending([o.expr], bound):
            self.emit_reduce(r, bound)
        moved = self.vector_math(o.expr, j, o.dtype == "float32" and o.name not in self.local and not self.checks)
        jl = self.fresh("i")
        self.loopvar[j] = jl
        self.line(f"for {jl} in range({self.size(j.size)}):")
        self.ind += 1
        bound = bound | {j}
        for r in self.pending([o.expr], bound):
            self.emit_reduce(r, bound)
        ix = ", ".join(self.loopvar[a] for a in o.axes)
        shared = self.share([o.expr])
        if moved:
            self.store_flat(o, ix, self.ex(o.expr))
        else:
            self.store(o, ix, self.ex(o.expr))
        self.unshare(shared)
        if "nan" in self.checks:
            self.line(f"if {o.name}[{ix}] != {o.name}[{ix}]:")
            self.line(f"    chk[{_checks.SLOT['nan']}] = 1")
        if "inf" in self.checks:
            self.line(f"if abs({o.name}[{ix}]) == math.inf:")
            self.line(f"    chk[{_checks.SLOT['inf']}] = 1")
        self.ind -= 2
        self.values = saved
        self.vx_rows = vx_outer

    # ------------------------------------------------------------------ canonical NaN stores
    # The tiled, hoisted and flat forms store every NaN result as the one canonical quiet NaN
    # (0x7FC00000 in float32, 0x7FF8000000000000 in float64), written on the integer bits. LLVM
    # treats a NaN's sign and payload as free (it commutes an add of two NaNs, and folds a float
    # select between NaNs), so without this the NaN bits would depend on which form ran, and so
    # on the batch size and the machine. Every other bit is the plain loop nests'.

    def store(self, o: ir.Output, ix: str, value: str):
        if o.name in self.local or self.checks:
            # a hoisted buffer (accumulators, not a kernel output), or a kernel with compiled in
            # checks, which read the stored value back (through the float view, which numba may
            # not see written through the integer one)
            self.line(f"{o.name}[{ix}] = {value}")
            return
        if o.dtype in ("float32", "float64"):
            # one integer store per element, without a branch: the value rounded to the output
            # dtype as the float store rounds it, its bits with a NaN as the canonical one
            # (kernel/cpu_bits.py). Only the integer view is written, so numba cannot reorder two
            # views' stores (it may treat the views of one array as not aliasing)
            self.uses_bits = True
            fn, cast = ("_f32bits", "np.float32") if o.dtype == "float32" else ("_f64bits", "np.float64")
            self.line(f"{o.name}_bits[{ix}] = {fn}({cast}({value}))")
            return
        v = self.fresh("sv")
        self.line(f"{v} = {value}")
        # one store per element, through the integer view for a NaN: numba may treat the two
        # views of one array as not aliasing and reorder a float store after the integer one
        self.line(f"if {v} != {v}:")
        self.line(f"    {o.name}_bits[{ix}] = {'0x7FF8000000000000' if o.dtype == 'float64' else '0x7FC00000'}")
        self.line("else:")
        self.line(f"    {o.name}[{ix}] = {v}")

    def store_flat(self, o: ir.Output, ix: str, value: str):
        """store() of a flat loop whose C library calls vector_math moved out: one integer store of
        the value's bits, the canonical NaN for a NaN (cpu_vexp.nan_bits32 / nan_bits64): the same
        bits as store(), and no branch, so LLVM can vectorize the loop. Loops that had no call keep
        store() (branch free there measured 3 to 9 percent slower on resnet18's short rows)."""
        if not self.vexp or o.name in self.local or self.checks or o.dtype not in ("float32", "float64"):
            return self.store(o, ix, value)
        self.uses_vexp = True
        self.line(f"{o.name}_bits[{ix}] = _vx.nan_bits{'64' if o.dtype == 'float64' else '32'}({value})")

    def emit_output(self, o: ir.Output):
        # the NaN rule helpers (NAN_RULE) where the NaN bits reach the output: the plain loop nests
        # and kernels with compiled in checks store the value as computed; the other forms store
        # the canonical NaN, so there the helpers would change no bit and only cost time
        self.nan_raw = NAN_RULE
        if o.name not in self.local and (self.tile or self.canonical_nans(o)):
            self.line(f"{o.name}_bits = {o.name}.view({'np.int64' if o.dtype == 'float64' else 'np.int32'})")
        if self.tile and not self.checks and not self.opts.get("_break") and self.flat_ok(o):
            groups = self.inner_groups(o)
            if groups:
                self.nan_raw = False
                return self.emit_hoisted(o, groups)
        return self.emit_plain(o)

    # ------------------------------------------------------------------ several outputs, one pass
    # A kernel with several elementwise outputs over the same axes (an optimizer update: the new
    # moments and the new param, compiler/lower.py _output_groups) is one loop nest: every element
    # loads its operands once and computes every output, and a member the head reads (inlined
    # there as the member's expression rounded the way its store rounds) is the member's own
    # value, computed once. Before it each output had its own loop nest and the head recomputed
    # every member: three passes over the param for one AdamW update.
    #
    # The same bits as one kernel per output: a float32 member is held as np.float32(expr), the
    # number its store writes and its reader would load, and the head's arithmetic is unchanged.
    # Every value of an element is computed before any of them is stored, so an output written
    # over one of the kernel's inputs (a donated step) is never read back after its store. With
    # two or more axes each output is stored as the flat form stores (store(): one integer store,
    # kernel/cpu_bits.py); one axis keeps the plain loop nest's store, as one kernel per output.

    def fused_ok(self) -> bool:
        outs = self.k.outputs
        if len(outs) < 2 or not self.tile or self.checks:
            return False
        axes = outs[0].axes
        if not axes or any(o.axes != axes or o.name in self.local for o in outs):
            return False
        return not any(isinstance(n, Reduce) for o in outs for n in ir.walk(o.expr))

    def emit_fused(self, outs: Sequence[ir.Output]):
        axes = outs[0].axes
        for o in outs:
            self.line(f"{o.name}_bits = {o.name}.view({'np.int64' if o.dtype == 'float64' else 'np.int32'})")
        saved = dict(self.values)
        if len(axes) >= 2:
            outer, j = list(axes[:-1]), axes[-1]
            nr, f = self.fresh("nr"), self.fresh("f")
            self.line(f"{nr} = {self._rows_count(outer)}")
            self.line(f"for {f} in numba.prange({nr}):")
            self.ind += 1
            self.loopvar.update(self.emit_rows(outer, f))
            jl = self.fresh("i")
            self.loopvar[j] = jl
            self.line(f"for {jl} in range({self.size(j.size)}):")
            self.ind += 1
            depth = 2
        else:
            lv = self.fresh("i")
            self.loopvar[axes[0]] = lv
            self.line(f"for {lv} in numba.prange({self.size(axes[0].size)}):")
            self.ind += 1
            depth = 1
        ix = ", ".join(self.loopvar[a] for a in axes)
        vals = []
        for o in outs:
            v = self.fresh("mo")
            if o.dtype == "float32":
                self.line(f"{v} = np.float32({self.ex(o.expr)})")
                self.values[Unary("round32", o.expr)] = v
            else:
                self.line(f"{v} = {self.ex(o.expr)}")
                self.values[o.expr] = v
            vals.append(v)
        for o, v in zip(outs, vals):
            if depth == 1:
                self.line(f"{o.name}[{ix}] = {v}")    # the plain loop nest's store (emit_plain)
            else:
                self.store(o, ix, v)
        self.ind -= depth
        self.values = saved

    def emit_plain(self, o: ir.Output):
        if self.tile:
            rs = self.tiled_reduces(o)
            if rs is not None or self.flat_ok(o):
                self.nan_raw = NAN_RULE and bool(self.checks)
            if rs is not None:
                return self.emit_tiled(o, rs)
            if self.flat_ok(o):
                return self.emit_flat(o)
        saved = dict(self.values)
        bound: Set[Axis] = set()
        for r in self.pending([o.expr], bound):
            self.emit_reduce(r, bound)
        depth = 0
        canon = self.canonical_nans(o)
        for d, a in enumerate(o.axes):
            lv = self.fresh("i")
            self.loopvar[a] = lv
            if canon and len(o.axes) == 1:
                # the integer store of plain_store directly in a prange body is lost (numba 0.68
                # drops it for an if/else of the two views), so a one axis output runs in chunks
                # of PLAIN_CHUNK, the store in an inner range loop as the flat form has it
                n, c = self.size(a.size), self.fresh("c")
                self.line(f"for {c} in numba.prange(({n} + {PLAIN_CHUNK - 1}) // {PLAIN_CHUNK}):")
                self.ind += 1
                depth += 1
                self.line(f"for {lv} in range({c} * {PLAIN_CHUNK}, min({n}, {c} * {PLAIN_CHUNK} + {PLAIN_CHUNK})):")
            else:
                rng = "numba.prange" if d == 0 else "range"
                self.line(f"for {lv} in {rng}({self.size(a.size)}):")
            self.ind += 1
            depth += 1
            bound = bound | {a}
            for r in self.pending([o.expr], bound):
                self.emit_reduce(r, bound)
        ix = ", ".join(self.loopvar[a] for a in o.axes) if o.axes else "0"
        bound = self.share([o.expr])
        if canon:
            self.plain_store(o, ix, self.ex(o.expr))
        else:
            self.line(f"{o.name}[{ix}] = {self.ex(o.expr)}")
            if "nan" in self.checks:
                self.line(f"if {o.name}[{ix}] != {o.name}[{ix}]:")
                self.line(f"    chk[{_checks.SLOT['nan']}] = 1")
            if "inf" in self.checks:
                self.line(f"if abs({o.name}[{ix}]) == math.inf:")
                self.line(f"    chk[{_checks.SLOT['inf']}] = 1")
        self.unshare(bound)
        self.ind -= depth
        self.values = saved

    def canonical_nans(self, o: ir.Output) -> bool:
        """Whether the plain loop nest stores ``o``'s NaNs as the canonical NaN: a float output
        whose expression has an op of _NAN_CONSTANT_OPS. Other outputs keep the bits the hardware
        gives (an input NaN's payload through add or mul, copies and selections exact,
        SEM-ELEM-12), which do not depend on the loop form."""
        return o.name not in self.local and o.dtype in ("float32", "float64") and _makes_nan_constant(o.expr)

    def plain_store(self, o: ir.Output, ix: str, value: str):
        """Store ``value`` with every NaN written as the canonical quiet NaN on the integer bits
        (as ``store``), and run the compiled in checks on the value itself, not on a read back.

        LLVM vectorizes a plain loop nest and treats a NaN's bits as free: in the vector body it
        folds ``x if x >= 0 else nan`` of ``_sqrt`` to the bare square root (0xFFC00000 for a
        negative x, an input NaN's payload kept), while the scalar remainder returns the constant.
        Which elements run in which part depends on their position and on how numba splits the
        prange across its threads, so without this the bits changed with NUMBA_NUM_THREADS
        (BUG-GEN-1) and with the position (BUG-ELEM-11)."""
        v = self.fresh("sv")
        self.line(f"{v} = {value}")
        self.line(f"if {v} != {v}:")
        self.line(f"    {o.name}_bits[{ix}] = {'0x7FF8000000000000' if o.dtype == 'float64' else '0x7FC00000'}")
        if "nan" in self.checks:
            self.line(f"    chk[{_checks.SLOT['nan']}] = 1")
        self.line("else:")
        self.line(f"    {o.name}[{ix}] = {v}")
        if "inf" in self.checks:
            self.line(f"    if abs({v}) == math.inf:")
            self.line(f"        chk[{_checks.SLOT['inf']}] = 1")


# the ops whose numba helpers return a NaN constant (_sqrt, _rsqrt, _log, _div, _os_finish): LLVM may
# fold that constant into the hardware result in a vectorized loop and keep it in the scalar one
_NAN_CONSTANT_OPS = ("sqrt", "rsqrt", "log", "div", "osum")


def _makes_nan_constant(e: Expr) -> bool:
    """True when an op of ``e`` is one of _NAN_CONSTANT_OPS (division by a constant included).
    A walk over the expression graph with each shared node visited once (chains are long)."""
    todo, seen = [e], set()
    while todo:
        x = todo.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, Unary):
            kids = (x.x,)
        elif isinstance(x, Binary):
            kids = (x.a, x.b)
        elif isinstance(x, Where):
            kids = (x.cond, x.a, x.b)
        elif isinstance(x, Reduce):
            kids = (x.body,)
        else:
            continue
        if getattr(x, "op", None) in _NAN_CONSTANT_OPS:
            return True
        todo.extend(kids)
    return False


_ROUND_ONCE = ("exp", "log", "tanh", "erf", "rsqrt", "sigmoid")
# unary ops whose code is one C library call, moved out of a flat loop by vector_math
_VECTOR_MATH = ("exp", "erf", "tanh", "expm1", "cos", "sin")
_GELU_C = 0.7071067811865475   # cpu_vexp.GELU_C: 1 / sqrt(2) in torch's erf GELU


def generate(k: Kernel, opts) -> str:
    g = _Gen(k, opts)
    head = HEADER
    if opts.get("math") == "round_once":
        from . import roundonce
        head += "\n\n" + roundonce.numba_source(roundonce.used(k)) + "\n\n"
    args = [b.name for b in sorted(k.inputs, key=lambda b: b.name)]
    args += [o.name for o in k.outputs]
    args += [f"S_{s.name}" for s in sorted(k.symbols(), key=lambda s: s.name)]
    if g.checks:
        args.append("chk")    # int32 flag words (kernel/checks.py)
    if g.fused_ok():
        g.emit_fused(k.outputs)
    else:
        for o in k.outputs:
            g.emit_output(o)
    body = "\n".join(g.lines)
    if g.nan_used:
        head += _NAN_HEADER
        if "_ndivc(" in body:
            head += _NAN_CHECK_HEADER
    if g.uses_wide:
        head += "from truestar.kernel.cpu_wide import wide as _wide\n\n\n"
    if g.uses_vexp:
        head += "from truestar.kernel import cpu_vexp as _vx\n\n\n"
    if g.uses_bits:
        head += ("from truestar.kernel.cpu_bits import f32bits as _f32bits, f64bits as _f64bits, "
                 "div as _bdiv, sqrt as _bsqrt, rowsum16 as _rowsum16, rowsumsq16 as _rowsumsq16\n\n\n")
    if g.uses_rowcopy:
        head += ("from truestar.kernel.cpu_shared import rowcopy32 as _rowcopy32, rowcopy64 as _rowcopy64, "
                 "rowfill32 as _rowfill32, rowfill64 as _rowfill64\n\n\n")
    if g.uses_shared:
        import re
        used = sorted(set(re.findall(r"_sh\.(\w+)\(", body)))
        # the shared kernels are external symbols of the kernel (cpu_shared.need): registered
        # here, before numba compiles kern or loads it from its cache
        head += ("from numpy.lib.stride_tricks import as_strided as _as_strided\n"
                 "from truestar.kernel import cpu_shared as _sh\n"
                 + "".join(f"_sh.need({n!r})\n" for n in used) + "\n\n")
    # a body without a parallel loop of its own (one call of a shared kernel, contract32: its loops
    # run in parallel inside cpu_shared) is compiled serial: parallel=True there only made numba
    # warn (NumbaPerformanceWarning, "no transformation for parallel execution was possible")
    # opts serial: the same body compiled serial (CompiledKernel.serial_kern, for tiny launches)
    par = "True" if "numba.prange(" in body and not opts.get("serial") else "False"
    return (head + f"@numba.njit(parallel={par}, cache=True, fastmath=False)\n"
            + f"def kern({', '.join(args)}):\n{body}\n")
