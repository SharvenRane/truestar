"""Loop level kernel IR.

A kernel is a set of outputs. Each output is an expression evaluated at every point of its named
axes. Expressions are elementwise math over loads of input buffers, index values and reductions
(sum, max, min) over a further named axis. Reductions may nest. Sizes are ints or symbols bound
from the input shapes at call time.

Nodes are immutable and compare structurally, so equal subexpressions are shared (common
subexpression elimination) and a kernel has a stable text form that is hashed for the compile cache.

See docs/KERNEL_IR.md for the interface.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

DTYPES = ("float16", "bfloat16", "float32", "float64")
# what an input buffer may hold besides, never an output: "uint8", a boolean tensor read as its bytes
# (0 or 1), loaded by a kernel as a number and compared with 0 (compiler/lower.py Lowering.bool_bytes);
# "int32", integers a library step made (the attention mask's ranges, compiler/lower.py
# _shared_mask_scan), loaded as numbers (exact below 2^24 in float32)
BUFFER_DTYPES = DTYPES + ("uint8", "int32")

# Roughly how precise each dtype is; used to pick the compute dtype of a kernel.
_PRECISION_RANK = {"bfloat16": 0, "float16": 1, "float32": 2, "float64": 3, "uint8": 4, "int32": 5}   # exact


def lowest_precision(dtypes: Iterable[str]) -> str:
    """The least precise dtype among ``dtypes``.

    Args:
        dtypes: dtype names.

    Returns:
        The name, or ``"float32"`` when there are none.
    """
    ds = list(dtypes)
    return min(ds, key=lambda d: _PRECISION_RANK[d]) if ds else "float32"


class IRError(ValueError):
    """A kernel was built wrong (bad shapes, unknown op, repeated axis).

    Args:
        message: what is wrong, a str.
    """

    code = "TS2210"


# --------------------------------------------------------------------------- sizes and axes


class Sym:
    """A symbolic size, bound from input shapes when the kernel is called.

    Args:
        name: the symbol name, a Python identifier; raises IRError otherwise.
    """

    __slots__ = ("name",)

    def __init__(self, name: str):
        if not name.isidentifier():
            raise IRError(f"symbol name must be an identifier, got {name!r}")
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Sym) and other.name == self.name

    def __hash__(self):
        return hash(("Sym", self.name))

    def __repr__(self):
        return self.name


Size = Union[int, Sym]


def _check_size(s) -> Size:
    if isinstance(s, Sym):
        return s
    if isinstance(s, int) and not isinstance(s, bool) and s >= 1:
        return s
    raise IRError(f"a size must be a positive int or a Sym, got {s!r}")


class Axis:
    """A named iteration axis with a size.

    Args:
        name: the axis name, a str.
        size: a positive int or a Sym; raises IRError otherwise.
    """

    __slots__ = ("name", "size", "_hash")

    def __init__(self, name: str, size: Size):
        self.name = name
        self.size = _check_size(size)
        self._hash = hash(("Axis", name, self.size))

    def __eq__(self, other):
        return isinstance(other, Axis) and other.name == self.name and other.size == self.size

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return f"{self.name}:{self.size}"


class Term:
    """One integer term of a strided index: ``coeff * (((axis * mul) // div) % mod)``.

    ``mod`` 0 means no modulo. Axes are never negative, so floor division and modulo of a term
    behave the same in every backend. Raises IRError for a non Axis or a non int field.

    Args:
        axis: the Axis the term reads.
        coeff: the int multiplier of the whole term, default 1.
        mul: the int multiplier of the axis value, at least 1, default 1.
        div: the int floor divisor, at least 1, default 1.
        mod: the int modulus, 0 for none, default 0.
    """

    __slots__ = ("axis", "coeff", "mul", "div", "mod", "_hash")

    def __init__(self, axis: Axis, coeff: int = 1, mul: int = 1, div: int = 1, mod: int = 0):
        if not isinstance(axis, Axis):
            raise IRError(f"a strided index term needs an Axis, got {axis!r}")
        for nm, v, lo in (("coeff", coeff, None), ("mul", mul, 1), ("div", div, 1), ("mod", mod, 0)):
            if not isinstance(v, int) or isinstance(v, bool) or (lo is not None and v < lo):
                raise IRError(f"strided index term {nm} must be an int{'' if lo is None else f' >= {lo}'}, "
                              f"got {v!r}")
        self.axis, self.coeff, self.mul, self.div, self.mod = axis, coeff, mul, div, mod
        self._hash = hash(("Term", axis, coeff, mul, div, mod))

    def key(self):
        """The term without its coefficient, ``(axis, mul, div, mod)``; terms with equal keys add up."""
        return (self.axis, self.mul, self.div, self.mod)

    def __eq__(self, other):
        return (isinstance(other, Term) and other.axis == self.axis and other.coeff == self.coeff
                and other.mul == self.mul and other.div == self.div and other.mod == self.mod)

    def __hash__(self):
        return self._hash

    def value_at(self, i: int) -> int:
        """The term's int value when its axis is ``i``.

        Args:
            i: the axis value, an int.
        """
        v = (i * self.mul) // self.div
        if self.mod:
            v %= self.mod
        return self.coeff * v

    def bounds(self) -> Optional[Tuple[int, int]]:
        """(lowest, highest) value over the axis, or None when the axis size is symbolic (a modulo
        term is bounded by its modulus at any axis size)."""
        if not isinstance(self.axis.size, int):
            if not self.mod:
                return None
            hi_in = self.mod - 1
            return (min(0, self.coeff * hi_in), max(0, self.coeff * hi_in))
        hi_in = ((self.axis.size - 1) * self.mul) // self.div
        if self.mod:
            hi_in = min(hi_in, self.mod - 1)
        lo, hi = 0, self.coeff * hi_in
        return (min(lo, hi), max(lo, hi))

    def text(self, name: str) -> str:
        """The term as source text, e.g. ``2*(i*3)//4``.

        Args:
            name: the text to write for the axis.
        """
        s = name if self.mul == 1 else f"{name}*{self.mul}"
        if self.div != 1:
            s = f"({s})//{self.div}"
        if self.mod:
            s = f"({s})%{self.mod}"
        return s if self.coeff == 1 else f"{self.coeff}*{s}"


class Strided:
    """A strided load index: ``(sum of terms + offset) / exact``.

    Convolution and pooling read ``x[i * stride + tap * dilation - pad]``; a transposed
    convolution reads ``g[(i + pad - tap * dilation) / stride]`` only where the division is exact.
    The index is valid when it is exactly divisible by ``exact`` and inside the buffer dim; a load
    with a strided index that may be invalid must give a ``pad`` value, which is what it reads
    there (zero padding, minus infinity for max pooling). Build with ``K.strided``. Terms over the
    same axis, mul, div and mod are merged and zero terms dropped. Raises IRError for a bad field.

    Args:
        terms: a sequence of Term objects.
        offset: the int added to the sum of terms, default 0.
        exact: the positive int divisor the sum must divide exactly, default 1.
    """

    __slots__ = ("terms", "offset", "exact", "_hash")

    def __init__(self, terms: Sequence[Term], offset: int = 0, exact: int = 1):
        merged: Dict[tuple, int] = {}
        for t in terms:
            if not isinstance(t, Term):
                raise IRError(f"strided index terms must be Term objects, got {t!r}")
            merged[t.key()] = merged.get(t.key(), 0) + t.coeff
        if not isinstance(offset, int) or isinstance(offset, bool):
            raise IRError(f"strided index offset must be an int, got {offset!r}")
        if not isinstance(exact, int) or isinstance(exact, bool) or exact < 1:
            raise IRError(f"strided index divisor must be a positive int, got {exact!r}")
        self.terms = tuple(Term(k[0], c, k[1], k[2], k[3]) for k, c in merged.items() if c != 0)
        self.offset = offset
        self.exact = exact
        self._hash = hash(("Strided", self.terms, offset, exact))

    def __eq__(self, other):
        return (isinstance(other, Strided) and other.terms == self.terms
                and other.offset == self.offset and other.exact == self.exact)

    def __hash__(self):
        return self._hash

    def axes(self) -> Tuple[Axis, ...]:
        """Every axis the terms read, in order of first appearance."""
        out: List[Axis] = []
        for t in self.terms:
            if t.axis not in out:
                out.append(t.axis)
        return tuple(out)

    def numerator_bounds(self) -> Optional[Tuple[int, int]]:
        """(lowest, highest) of the sum of terms plus offset, before the exact division; None when a
        term has no bound (a symbolic axis size without a modulo)."""
        lo = hi = self.offset
        for t in self.terms:
            b = t.bounds()
            if b is None:
                return None
            lo += b[0]
            hi += b[1]
        return lo, hi

    def always_valid(self, size) -> bool:
        """True when the index is provably exact and inside [0, size) for every axis value.

        Args:
            size: the buffer dim, an int or a Sym.
        """
        if self.exact != 1:
            return False
        if not isinstance(size, int):
            return self._always_valid_symbolic(size)
        b = self.numerator_bounds()
        return b is not None and b[0] >= 0 and b[1] < size

    def _always_valid_symbolic(self, size: "Sym") -> bool:
        """The same proof for a symbolic buffer dim: one plain term over an axis whose size is the
        dim itself (coefficient 1) or a window size of it (WINDOW_SIZES, coefficient the stride),
        the other terms fixed. A static compile drops the pad of such a load at every size, so the
        symbolic one must too, or the two read the window in another precision (shapes03)."""
        sym = [t for t in self.terms if not isinstance(t.axis.size, int)]
        if len(sym) != 1:
            return False
        t = sym[0]
        if (t.mul, t.mod) != (1, 0) or t.coeff < 1:
            return False
        if t.div != 1:
            # the outer dim of a merged reduction axis: axis < size * div (a Derived product size),
            # so axis // div < size; nothing else may be added
            r = WINDOW_SIZES.get(t.axis.size.name, {}).get(size.name)
            return (t.coeff == 1 and r is not None and (r.mul, r.add, r.div, r.plus) == (t.div, 0, 1, 0)
                    and self.offset == 0 and len(self.terms) == 1)
        lo = hi = self.offset
        for o in self.terms:
            if o is t:
                continue
            b = o.bounds()
            lo, hi = lo + b[0], hi + b[1]
        if lo < 0:
            return False
        if t.axis.size == size:
            # index <= coeff * (size - 1) + hi < size for every size when coeff is 1 and hi <= 0
            return t.coeff == 1 and hi <= 0
        r = WINDOW_SIZES.get(t.axis.size.name, {}).get(size.name)
        if r is None or r.plus != 1 or r.div != t.coeff or r.mul != 1:
            return False
        # axis < (size + add) // div + 1, so coeff * axis <= size + add: the index stays below size
        # for every size when add + hi <= -1
        return r.add + hi <= -1

    def rename(self, f) -> "Strided":
        """The same index with every axis mapped through f.

        Args:
            f: a callable taking an Axis and returning an Axis, or an int to fix that axis at.
        """
        terms, off = [], self.offset
        for t in self.terms:
            a = f(t.axis)
            if isinstance(a, Axis):
                terms.append(Term(a, t.coeff, t.mul, t.div, t.mod))
            else:
                off += t.value_at(int(a))
        return Strided(terms, off, self.exact)

    def text(self, nm) -> str:
        """The index as source text, e.g. ``(i*2 + r - 1)`` or ``(...)/2`` with an exact divisor.

        Args:
            nm: a callable taking an Axis and returning the text to write for it.
        """
        parts = [t.text(nm(t.axis)) for t in self.terms]
        if self.offset or not parts:
            parts.append(str(self.offset))
        s = " + ".join(parts).replace("+ -", "- ")
        return f"({s})" if self.exact == 1 else f"({s})/{self.exact}"

    def __repr__(self):
        return self.text(lambda a: a.name)


def strided(terms, offset: int = 0, exact: int = 1):
    """A strided index from ``[(axis, coeff), ...]`` or Term objects, plus an offset and an exact
    divisor. An index that is just one axis comes back as that Axis.

    Args:
        terms: a list of Term objects or tuples ``(axis, coeff, mul, div, mod)`` (trailing fields optional).
        offset: the int added to the sum, default 0.
        exact: the positive int divisor the sum must divide exactly, default 1.

    Returns:
        a Strided, or an Axis when the index is that axis alone.
    """
    ts = [t if isinstance(t, Term) else Term(t[0], *t[1:]) for t in terms]
    s = Strided(ts, offset, exact)
    if (len(s.terms) == 1 and s.offset == 0 and s.exact == 1
            and (s.terms[0].coeff, s.terms[0].mul, s.terms[0].div, s.terms[0].mod) == (1, 1, 1, 0)):
        return s.terms[0].axis
    return s


# a load index is an axis, a constant (0 for broadcast dims) or a strided index
IndexAtom = Union[Axis, int, Strided]


# --------------------------------------------------------------------------- expressions


UNARY_OPS = ("neg", "exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "abs", "not", "erf", "cos", "sin", "expm1",
             "round32", "rnd_bfloat16", "rnd_float16", "rnd_float8_e4m3fn")
# round32: x rounded to float32 (to nearest, ties to even), the rounding a float32 store does. It marks
# where a fused value would have been stored, for a backend whose registers are wider than float32
# (numba computes float32 loads against Python float literals in float64). The float64 reference takes
# it as the identity, and so does a backend that computes every float32 value in float32.
# rnd_<dtype>: the float32 value rounded to that 16 bit dtype and widened again, exactly what
# storing it in a buffer of that dtype and loading it back gives (round to nearest even, overflow
# to infinity). It lets a kernel hold a 16 bit intermediate value without a buffer for it
# (compiler/lower.py, inline rounding). The float64 reference reads it as the identity: the
# rounding is an error of the kernel there, covered by the 16 bit tolerance (verify.tolerance).
ROUND_OPS = {"rnd_bfloat16": "bfloat16", "rnd_float16": "float16"}
# rnd_float8_e4m3fn: the value rounded to float32, then to float8 E4M3 (FN: no infinity, max 448)
# and widened again, by the IR's cast rule (ir/reference.py): round to nearest even on 3 mantissa
# bits, a fixed spacing of 2**-9 below 2**-6, a finite value past 448 saturates to +-448, an
# infinity or NaN gives NaN (torch's own cast agrees below 464). A model's own cast
# (compiler/lower.py, the cast rule), not a storage rounding: the float64 references compute it
# exactly (kernel/reference.py), so it is not in ROUND_OPS and takes none of the 16 bit tolerance.
EXACT_ROUND_OPS = {"rnd_float8_e4m3fn": "float8_e4m3fn"}
BINARY_OPS = ("add", "sub", "mul", "div", "maximum", "minimum",
              "lt", "le", "gt", "ge", "eq", "ne", "and", "or")
COMPARE_OPS = ("lt", "le", "gt", "ge", "eq", "ne")
LOGIC_OPS = ("and", "or")
REDUCE_OPS = ("sum", "max", "min", "osum", "bsum")
# osum: an order free float32 sum (kernel/ordersum.py, docs/ORDER_FREE_SUM.md): the same bits for
# any order, block size, split or SM count; same value as "sum" in the float64 reference
# bsum: the binned order free sum (same file and doc): one pass, no anchor, the exact sum of the
# float32 terms rounded once; other bits than osum in general, same value as "sum" in float64
ORDER_FREE_OPS = ("osum", "bsum")


class Expr:
    """Base class of expression nodes. Subclasses set `_key` (a tuple of plain values and child nodes).

    Nodes compare and hash structurally. Arithmetic, comparison, ``&``, ``|`` and ``~`` operators
    build new nodes; ``==`` stays structural equality (use ``eq``), and truth testing raises IRError.

    Args:
        The class takes no arguments; build a subclass or use the builder functions.
    """

    __slots__ = ("_key", "_hash", "_free")

    def _init(self, key):
        self._key = key
        self._hash = hash((type(self).__name__,) + key)
        self._free = None

    def __eq__(self, other):
        if self is other:
            return True
        return (type(other) is type(self) and other._hash == self._hash
                and other._key == self._key)

    def __hash__(self):
        return self._hash

    def __bool__(self):
        raise IRError("an IR expression has no truth value; use where() instead of if/and/or")

    # arithmetic
    def __add__(self, o): return Binary("add", self, as_expr(o))
    def __radd__(self, o): return Binary("add", as_expr(o), self)
    def __sub__(self, o): return Binary("sub", self, as_expr(o))
    def __rsub__(self, o): return Binary("sub", as_expr(o), self)
    def __mul__(self, o): return Binary("mul", self, as_expr(o))
    def __rmul__(self, o): return Binary("mul", as_expr(o), self)
    def __truediv__(self, o): return Binary("div", self, as_expr(o))
    def __rtruediv__(self, o): return Binary("div", as_expr(o), self)
    def __neg__(self): return Unary("neg", self)

    # comparisons build boolean expressions (== stays structural equality; use eq())
    def __lt__(self, o): return Binary("lt", self, as_expr(o))
    def __le__(self, o): return Binary("le", self, as_expr(o))
    def __gt__(self, o): return Binary("gt", self, as_expr(o))
    def __ge__(self, o): return Binary("ge", self, as_expr(o))
    def __and__(self, o): return Binary("and", self, as_expr(o))
    def __rand__(self, o): return Binary("and", as_expr(o), self)
    def __or__(self, o): return Binary("or", self, as_expr(o))
    def __ror__(self, o): return Binary("or", as_expr(o), self)
    def __invert__(self): return Unary("not", self)

    def children(self) -> Tuple["Expr", ...]:
        """The child expression nodes, in key order."""
        return tuple(k for k in self._key if isinstance(k, Expr))

    def __repr__(self):
        return to_text(self)


class Const(Expr):
    """A constant: a bool stays a bool, any other value becomes a float. -0.0 and 0.0 are distinct nodes.

    Args:
        value: a bool, int or float.
    """

    __slots__ = ("value",)

    def __init__(self, value):
        if isinstance(value, bool):
            v = bool(value)
        else:
            v = float(value)
        self.value = v
        # -0.0 and 0.0 differ for codegen of 1/x; repr keeps them apart, nan compares by repr
        self._init((repr(v),))


class Dim(Expr):
    """The value of a size (an int or a symbol bound at call time).

    Args:
        size: a positive int or a Sym.
    """

    __slots__ = ("size",)

    def __init__(self, size: Size):
        self.size = _check_size(size)
        self._init((repr(self.size),))


class Index(Expr):
    """The current index along an axis, as a number.

    Args:
        axis: the Axis; raises IRError otherwise.
    """

    __slots__ = ("axis",)

    def __init__(self, axis: Axis):
        if not isinstance(axis, Axis):
            raise IRError(f"Index needs an Axis, got {axis!r}")
        self.axis = axis
        self._init((axis,))


class Buffer:
    """A named input buffer with a shape and a dtype. ``buf[i, j]`` builds a Load.

    Args:
        name: the buffer name, a str.
        shape: a sequence of sizes, each a positive int or a Sym.
        dtype: one of float16, bfloat16, float32, float64, default float32; raises IRError otherwise.
    """

    __slots__ = ("name", "shape", "dtype", "vec", "cl", "_hash")

    def __init__(self, name: str, shape: Sequence[Size], dtype: str = "float32", vec: int = 0, cl: bool = False):
        """``vec``: when not 0, the Triton backend loads the buffer along its last dim in vectors of
        at most ``vec`` elements (a 16 bit buffer read by a kernel that reduces float32 values:
        the block then gets the register layout of a float32 load, compiler/lower.py
        _same_width_loads). Part of the kernel's text, so of its cache key.
        ``cl``: a 4D buffer whose memory is [N, H, W, C] (a channels last activation,
        runtime.PermKernelStep): indexed as [N, C, H, W] like any other, but a pointwise Triton
        kernel then walks its rows with the channel fastest (triton_backend.plan, TilePlan.cl_rows),
        so its loads of the buffer are contiguous. Addresses only, never a value."""
        if dtype not in BUFFER_DTYPES:
            raise IRError(f"unsupported dtype {dtype!r}; supported: {', '.join(BUFFER_DTYPES)}")
        self.name = name
        self.shape = tuple(_check_size(s) for s in shape)
        self.dtype = dtype
        self.vec = int(vec)
        self.cl = bool(cl) and len(self.shape) == 4
        self._hash = hash(("Buffer", name, self.shape, dtype) + ((self.vec,) if self.vec else ())
                          + (("cl",) if self.cl else ()))

    def __eq__(self, other):
        return (isinstance(other, Buffer) and other.name == self.name
                and other.shape == self.shape and other.dtype == self.dtype and other.vec == self.vec
                and other.cl == self.cl)

    def __hash__(self):
        return self._hash

    def __getitem__(self, idx) -> "Load":
        if not isinstance(idx, tuple):
            idx = (idx,)
        return Load(self, idx)

    def __repr__(self):
        return f"{self.name}{list(self.shape)}:{self.dtype}" + (f"/vec{self.vec}" if self.vec else "")             + ("/cl" if self.cl else "")


class Load(Expr):
    """Element of an input buffer. With a strided index that can fall outside the buffer (or is
    not exactly divisible), ``pad`` is the value read there; it is required in that case. Raises
    IRError for a wrong index count, an axis whose size is not the buffer dim, a repeated axis or a
    constant index out of range.

    Args:
        buffer: the Buffer read.
        index: one entry per buffer dim: an Axis, an int, or a Strided.
        pad: the float read where a strided index is invalid, default None.
        inside: dims of a strided index already proven inside the buffer, default ().
    """

    __slots__ = ("buffer", "index", "pad", "inside")

    def __init__(self, buffer: Buffer, index: Sequence[IndexAtom], pad: Optional[float] = None,
                 inside: Iterable[int] = ()):
        """``inside``: dims of a strided index already proven inside the buffer for every size (a
        copy of a load under new names passes its ``inside``: the proof over a symbolic size reads
        the size's window rule by name, which renaming loses)."""
        index = tuple(index)
        needs_pad = False
        proven = set(int(d) for d in inside)
        for k, (a, s) in enumerate(zip(index, buffer.shape)):
            if isinstance(a, Strided) and k not in proven:
                if a.always_valid(s):
                    proven.add(k)
                else:
                    needs_pad = True
        self.inside = frozenset(proven)
        if pad is not None:
            pad = float(pad)
        if needs_pad and pad is None:
            raise IRError(f"load of {buffer.name}: a strided index may fall outside the buffer or not "
                          f"divide exactly; give the value read there (pad=)")
        self.pad = pad if needs_pad else None
        if len(index) != len(buffer.shape):
            raise IRError(f"load of {buffer.name} has {len(index)} indices, "
                          f"buffer has {len(buffer.shape)} dims")
        seen = set()
        for k, (a, s) in enumerate(zip(index, buffer.shape)):
            if isinstance(a, Axis):
                if a.size != s:
                    raise IRError(f"load of {buffer.name} dim {k}: axis {a.name} has size "
                                  f"{a.size}, buffer dim is {s}")
                if a in seen:
                    raise IRError(f"load of {buffer.name} repeats axis {a.name}")
                seen.add(a)
            elif isinstance(a, int) and not isinstance(a, bool):
                if isinstance(s, int) and not 0 <= a < s:
                    raise IRError(f"load of {buffer.name} dim {k}: constant index {a} out of range")
            elif not isinstance(a, Strided):
                raise IRError(f"load index must be an Axis, an int or a strided index, got {a!r}")
        self.buffer = buffer
        self.index = index
        self._init((buffer, index, repr(self.pad)))

    @property
    def is_strided(self) -> bool:
        """True when some index entry is a Strided."""
        return any(isinstance(a, Strided) for a in self.index)

    def axes(self) -> Tuple[Axis, ...]:
        """Every axis the load depends on, in order of first appearance."""
        out: List[Axis] = []
        for a in self.index:
            for x in ((a,) if isinstance(a, Axis) else a.axes() if isinstance(a, Strided) else ()):
                if x not in out:
                    out.append(x)
        return tuple(out)

    def children(self):
        """No children: a load is a leaf. Returns ()."""
        return ()


class Unary(Expr):
    """A unary op applied to one expression.

    Args:
        op: the op name, one of ``UNARY_OPS``.
        x: the operand (an expression, an axis or a Python number).

    Raises:
        IRError: for an unknown op.
    """
    __slots__ = ("op", "x")

    def __init__(self, op: str, x):
        if op not in UNARY_OPS:
            raise IRError(f"unknown unary op {op!r}")
        self.op = op
        self.x = as_expr(x)
        self._init((op, self.x))


class Binary(Expr):
    """A binary op applied to two expressions.

    Args:
        op: the op name, one of ``BINARY_OPS``.
        a: the left operand (an expression, an axis or a Python number).
        b: the right operand.

    Raises:
        IRError: for an unknown op.
    """
    __slots__ = ("op", "a", "b")

    def __init__(self, op: str, a, b):
        if op not in BINARY_OPS:
            raise IRError(f"unknown binary op {op!r}")
        self.op = op
        self.a = as_expr(a)
        self.b = as_expr(b)
        self._init((op, self.a, self.b))


class Where(Expr):
    """Elementwise selection: ``a`` where ``cond`` holds, else ``b``.

    Args:
        cond: the condition.
        a: the value where it holds.
        b: the value elsewhere.
    """
    __slots__ = ("cond", "a", "b")

    def __init__(self, cond, a, b):
        self.cond = as_expr(cond)
        self.a = as_expr(a)
        self.b = as_expr(b)
        self._init((self.cond, self.a, self.b))


class Reduce(Expr):
    """A reduction of ``body`` over ``axis``. Raises IRError for an unknown op or a non Axis.

    Args:
        op: one of sum, max, min, osum (the order free sum).
        axis: the Axis reduced over.
        body: the expression reduced, an Expr or a number.
    """

    __slots__ = ("op", "axis", "body")

    def __init__(self, op: str, axis: Axis, body):
        if op not in REDUCE_OPS:
            raise IRError(f"unknown reduction {op!r}; supported: {', '.join(REDUCE_OPS)}")
        if not isinstance(axis, Axis):
            raise IRError(f"reduction axis must be an Axis, got {axis!r}")
        self.op = op
        self.axis = axis
        self.body = as_expr(body)
        self._init((op, axis, self.body))


class Placeholder(Expr):
    """Stands in for a value computed outside an expression (used by schedulers)."""

    __slots__ = ("tag",)

    def __init__(self, tag: str):
        self.tag = tag
        self._init((tag,))


def as_expr(x) -> Expr:
    """Turn an axis or a Python number into an expression; expressions pass through.

    Args:
        x: an ``Expr``, an ``Axis`` (its index) or an int, float or bool (a constant).

    Returns:
        The expression.

    Raises:
        IRError: for any other type.
    """
    if isinstance(x, Expr):
        return x
    if isinstance(x, Axis):
        return Index(x)
    if isinstance(x, (int, float, bool)):
        return Const(x)
    raise IRError(f"cannot use {x!r} ({type(x).__name__}) in a kernel expression")


# --------------------------------------------------------------------------- builder helpers


def sym(name: str) -> Sym:
    """A symbolic size, ``Sym(name)``.

    Args:
        name: the symbol name, a Python identifier.
    """
    return Sym(name)


def axis(name: str, size: Size) -> Axis:
    """An iteration axis, ``Axis(name, size)``.

    Args:
        name: the axis name, a str.
        size: a positive int or a Sym.
    """
    return Axis(name, size)


def buffer(name: str, shape: Sequence[Size], dtype: str = "float32") -> Buffer:
    """An input buffer, ``Buffer(name, shape, dtype)``.

    Args:
        name: the buffer name, a str.
        shape: a sequence of sizes, each a positive int or a Sym.
        dtype: float16, bfloat16, float32 or float64, default float32.
    """
    return Buffer(name, shape, dtype)


def const(v) -> Const:
    """A constant node, ``Const(v)``.

    Args:
        v: a bool, int or float.
    """
    return Const(v)


def index(a: Axis) -> Index:
    """The current index along an axis as a number, ``Index(a)``.

    Args:
        a: the Axis.
    """
    return Index(a)


def dim(s: Size) -> Expr:
    """The value of a size: a Const for an int, a Dim for a Sym.

    Args:
        s: a positive int or a Sym.
    """
    return Const(s) if isinstance(s, int) else Dim(s)


def exp(x):
    """Elementwise e to the power x.

    Args:
        x: an Expr or a number.
    """
    return Unary("exp", x)
def log(x):
    """Elementwise natural logarithm of x.

    Args:
        x: an Expr or a number.
    """
    return Unary("log", x)
def sqrt(x):
    """Elementwise square root of x.

    Args:
        x: an Expr or a number.
    """
    return Unary("sqrt", x)
def rsqrt(x):
    """Elementwise reciprocal square root, 1 / sqrt(x).

    Args:
        x: an Expr or a number.
    """
    return Unary("rsqrt", x)
def sigmoid(x):
    """Elementwise logistic sigmoid, 1 / (1 + exp(-x)).

    Args:
        x: an Expr or a number.
    """
    return Unary("sigmoid", x)
def tanh(x):
    """Elementwise hyperbolic tangent of x.

    Args:
        x: an Expr or a number.
    """
    return Unary("tanh", x)
def abs_(x):
    """Elementwise absolute value of x.

    Args:
        x: an Expr or a number.
    """
    return Unary("abs", x)


def rnd(x, dtype: str):
    """x rounded to the 16 bit ``dtype`` as a store and a load would (ROUND_OPS), or to float8
    E4M3 FN by the IR's cast rule (EXACT_ROUND_OPS)."""
    if dtype not in ("bfloat16", "float16", "float8_e4m3fn"):
        raise IRError(f"rnd rounds to bfloat16, float16 or float8_e4m3fn, not {dtype!r}")
    return Unary("rnd_" + dtype, x)
def erf(x):
    """Elementwise error function of x.

    Args:
        x: an Expr or a number.
    """
    return Unary("erf", x)
def expm1(x):
    """Elementwise exp(x) - 1, accurate where exp(x) is close to 1.

    Args:
        x: an Expr or a number.
    """
    return Unary("expm1", x)
def cos(x):
    """Elementwise cosine (radians).

    Args:
        x: an Expr or a number.
    """
    return Unary("cos", x)
def sin(x):
    """Elementwise sine (radians).

    Args:
        x: an Expr or a number.
    """
    return Unary("sin", x)
def round32(x):
    """Elementwise rounding of x to float32 (round to nearest even).

    Args:
        x: an Expr or a number.
    """
    return Unary("round32", x)
def maximum(a, b):
    """Elementwise larger of a and b.

    Args:
        a: an Expr or a number.
        b: an Expr or a number.
    """
    return Binary("maximum", a, b)
def minimum(a, b):
    """Elementwise smaller of a and b.

    Args:
        a: an Expr or a number.
        b: an Expr or a number.
    """
    return Binary("minimum", a, b)
def relu(x):
    """Elementwise maximum(x, 0.0).

    Args:
        x: an Expr or a number.
    """
    return Binary("maximum", x, Const(0.0))
def eq(a, b):
    """Elementwise a == b, a boolean expression (``==`` on nodes is structural equality).

    Args:
        a: an Expr or a number.
        b: an Expr or a number.
    """
    return Binary("eq", a, b)
def ne(a, b):
    """Elementwise a != b, a boolean expression.

    Args:
        a: an Expr or a number.
        b: an Expr or a number.
    """
    return Binary("ne", a, b)
def where(c, a, b):
    """Elementwise a where c is true, else b.

    Args:
        c: the condition, a boolean Expr.
        a: the value where c holds, an Expr or a number.
        b: the value elsewhere, an Expr or a number.
    """
    return Where(c, a, b)


NEG_INF = float("-inf")


def reduce_sum(ax: Axis, body) -> Reduce:
    """Sum of body over axis ax.

    Args:
        ax: the Axis reduced over.
        body: the expression reduced, an Expr or a number.
    """
    return Reduce("sum", ax, body)


def order_free_sum(ax: Axis, body) -> Reduce:
    """Sum whose float32 result has the same bits for every summation order (docs/ORDER_FREE_SUM.md).

    Args:
        ax: the Axis reduced over.
        body: the expression summed, an Expr or a number.
    """
    return Reduce("osum", ax, body)


def binned_sum(ax: Axis, body) -> Reduce:
    """Binned order free sum: the float32 terms' exact sum rounded once, in one pass, with the same
    bits for every order and merge tree (docs/ORDER_FREE_SUM.md, binned variant)."""
    return Reduce("bsum", ax, body)


def to_order_free(e: Expr, binned: bool = False) -> Expr:
    """e with every sum replaced by an order free sum (the binned variant when binned)."""
    op = "bsum" if binned else "osum"
    return substitute_reduces(e, lambda r: Reduce(op, r.axis, r.body) if r.op == "sum" else r)


def substitute_reduces(e: Expr, fn) -> Expr:
    """Rebuild e bottom up, passing every Reduce (with rebuilt body) through fn."""
    memo: Dict = {}

    def go(n):
        if n in memo:
            return memo[n]
        if isinstance(n, Reduce):
            out = fn(Reduce(n.op, n.axis, go(n.body)))
        elif isinstance(n, Unary):
            out = Unary(n.op, go(n.x))
        elif isinstance(n, Binary):
            out = Binary(n.op, go(n.a), go(n.b))
        elif isinstance(n, Where):
            out = Where(go(n.cond), go(n.a), go(n.b))
        else:
            out = n
        memo[n] = out
        return out

    return go(e)


def reduce_max(ax: Axis, body) -> Reduce:
    """Maximum of body over axis ax.

    Args:
        ax: the Axis reduced over.
        body: the expression reduced, an Expr or a number.
    """
    return Reduce("max", ax, body)


def reduce_min(ax: Axis, body) -> Reduce:
    """Minimum of body over axis ax.

    Args:
        ax: the Axis reduced over.
        body: the expression reduced, an Expr or a number.
    """
    return Reduce("min", ax, body)


def softmax_weight(score, over: Axis, tag: str = "") -> Expr:
    """exp(s - max_r s) / sum_r exp(s - max_r s), where `score` depends on axis `over`.

    This is the canonical softmax form the attention scheduler recognizes; the graph level
    softmax op produces the same form. The max and the sum run over two new axes named
    ``{over.name}_mx{tag}`` and ``{over.name}_sm{tag}``.

    Args:
        score: the expression, an Expr that depends on ``over``.
        over: the Axis the softmax normalizes over.
        tag: a suffix for the two new axis names, default "".
    """
    r1 = Axis(f"{over.name}_mx{tag}", over.size)
    r2 = Axis(f"{over.name}_sm{tag}", over.size)
    m = Reduce("max", r1, substitute(score, {over: r1}))
    l = Reduce("sum", r2, exp(substitute(score, {over: r2}) - m))
    return exp(score - m) / l


class Output:
    """One kernel output: ``expr`` evaluated at every point of ``axes``. Raises IRError for a repeated
    axis, a non Axis, an expression that uses an axis that is neither an output axis nor reduced, or
    an unsupported dtype.

    Args:
        name: the output name, a str.
        axes: a sequence of distinct Axis objects, the output dims in order.
        expr: the expression, an Expr or a number.
        dtype: the output dtype, default None (the dtype of the first buffer loaded, else float32).
        vec: when not 0, the Triton backend stores along the last dim in vectors of at most ``vec``
            elements (a 16 bit output of a row program that reduces float32 values: the block keeps
            the float32 layout, as ``Buffer.vec`` does for a load).
    """

    __slots__ = ("name", "axes", "expr", "dtype", "vec")

    def __init__(self, name: str, axes: Sequence[Axis], expr, dtype: Optional[str] = None, vec: int = 0):
        self.vec = int(vec)
        self.name = name
        self.axes = tuple(axes)
        self.expr = as_expr(expr)
        if len(set(self.axes)) != len(self.axes):
            raise IRError(f"output {name} repeats an axis")
        for a in self.axes:
            if not isinstance(a, Axis):
                raise IRError(f"output {name} axes must be Axis objects, got {a!r}")
        extra = free_axes(self.expr) - set(self.axes)
        if extra:
            raise IRError(f"output {name} uses axes {sorted(a.name for a in extra)} that are "
                          f"neither output axes nor reduced")
        if dtype is None:
            loads = [n for n in walk(self.expr) if isinstance(n, Load) and n.buffer.dtype in DTYPES]
            dtype = loads[0].buffer.dtype if loads else "float32"
        if dtype not in DTYPES:
            raise IRError(f"unsupported output dtype {dtype!r}")
        self.dtype = dtype

    @property
    def shape(self):
        """The output shape: the size of each axis, a tuple of ints and Syms."""
        return tuple(a.size for a in self.axes)

    def __repr__(self):
        return f"{self.name}[{', '.join(a.name for a in self.axes)}]" + (f"/vec{self.vec}" if self.vec else "") \
            + f" = {to_text(self.expr)}"


class Kernel:
    """A fused kernel: outputs computed from input buffers. Inputs are the buffers loaded, in order of
    first appearance. Raises IRError for no outputs, duplicate output names, two different buffers
    with one name, or a name used as both input and output.

    Args:
        name: the kernel name, a str.
        outputs: a non empty sequence of Output objects.
    """

    def __init__(self, name: str, outputs: Sequence[Output]):
        if not outputs:
            raise IRError(f"kernel {name} has no outputs")
        self.name = name
        self.outputs = list(outputs)
        names = [o.name for o in self.outputs]
        if len(set(names)) != len(names):
            raise IRError(f"kernel {name} has duplicate output names")
        bufs: Dict[str, Buffer] = {}
        for o in self.outputs:
            for n in walk(o.expr):
                if isinstance(n, Load):
                    b = n.buffer
                    if b.name in bufs and bufs[b.name] != b:
                        raise IRError(f"kernel {name}: two different buffers named {b.name}")
                    bufs[b.name] = b
        clash = set(bufs) & set(names)
        if clash:
            raise IRError(f"kernel {name}: names used as both input and output: {sorted(clash)}")
        self.inputs: List[Buffer] = list(bufs.values())  # order of first appearance
        # sizes no input dim carries, each computed at call time from one that does (derive_size):
        # the output height of a strided convolution over a symbolic image height, for example
        self.derived: Dict[str, "Derived"] = {}

    def derive_size(self, name: str, rule: "Derived") -> None:
        """Bind symbol ``name`` at call time as ``(src + add) // div + plus``, ``src`` a symbol an
        input dim carries or another derived symbol.

        Args:
            name: the symbol name, a str.
            rule: the Derived rule that computes it.
        """
        self.derived[name] = rule

    def symbols(self) -> List[Sym]:
        """Every Sym the kernel uses (input shapes, expressions, output axes), in order of first appearance."""
        if getattr(self, "_symbols", None) is None:
            self._symbols = self._find_symbols()
        return list(self._symbols)

    def _find_symbols(self) -> List[Sym]:
        seen: Dict[str, Sym] = {}
        for b in self.inputs:
            for s in b.shape:
                if isinstance(s, Sym):
                    seen.setdefault(s.name, s)
        for o in self.outputs:
            for n in walk(o.expr):
                for s in _node_sizes(n):
                    if isinstance(s, Sym):
                        seen.setdefault(s.name, s)
            for a in o.axes:
                if isinstance(a.size, Sym):
                    seen.setdefault(a.size.name, a.size)
        return list(seen.values())

    def reduces(self) -> List[Reduce]:
        """Every distinct Reduce node in the outputs, in walk order."""
        out, seen = [], set()
        for o in self.outputs:
            for n in walk(o.expr):
                if isinstance(n, Reduce) and n not in seen:
                    seen.add(n)
                    out.append(n)
        return out

    def to_text(self) -> str:
        """The kernel as text: a header with the inputs, derived sizes, then one line per output."""
        lines = [f"kernel {self.name}("
                 + ", ".join(repr(b) for b in self.inputs) + ")"]
        for nm in sorted(getattr(self, "derived", None) or {}):
            lines.append(f"  size {nm} = {self.derived[nm]!r}")
        for o in self.outputs:
            lines.append(f"  {o.name}:{o.dtype}[{', '.join(repr(a) for a in o.axes)}] = "
                         f"{to_text(o.expr)}")
        return "\n".join(lines)

    def __repr__(self):
        return self.to_text()


def kernel(name: str, outputs: Sequence[Output]) -> Kernel:
    """A kernel, ``Kernel(name, outputs)``.

    Args:
        name: the kernel name, a str.
        outputs: a non empty sequence of Output objects.
    """
    return Kernel(name, outputs)


class Derived:
    """A size computed from another at call time: ``(src * mul + add) // div + plus`` (floor
    division). The output size of a strided window (convolution, pooling) over a symbolic input size
    has this form (mul 1), so a kernel binds it from its input's shape (shapes03,
    docs/DYNAMIC_SHAPES.md); so has the length of a reduction over neighbouring dims merged into one
    axis, a symbolic outer size times the static inner count (``mul``)."""

    __slots__ = ("src", "add", "div", "plus", "mul")

    def __init__(self, src: str, add: int, div: int, plus: int, mul: int = 1):
        if int(div) < 1:
            raise IRError(f"a derived size needs a positive divisor, got {div}")
        if int(mul) < 1:
            raise IRError(f"a derived size needs a positive factor, got {mul}")
        self.src, self.add, self.div, self.plus, self.mul = str(src), int(add), int(div), int(plus), int(mul)

    def value(self, src_value: int) -> int:
        """The derived size for a source size: ``(src * mul + add) // div + plus``.

        Args:
            src_value: the source size.

        Returns:
            The size.
        """
        return (int(src_value) * self.mul + self.add) // self.div + self.plus

    def __eq__(self, other):
        return isinstance(other, Derived) and (self.src, self.add, self.div, self.plus, self.mul) == \
            (other.src, other.add, other.div, other.plus, other.mul)

    def __hash__(self):
        return hash((self.src, self.add, self.div, self.plus, self.mul))

    def __repr__(self):
        src = self.src if self.mul == 1 else f"{self.src} * {self.mul}"
        return f"({src} + {self.add}) // {self.div} + {self.plus}"


# symbol name -> its window size rule, for the in bounds proof of Strided (filled by
# compiler/lower.window_size; a symbol name stands for one dim expression, so a rule holds everywhere)
WINDOW_SIZES: Dict[str, Dict[str, Derived]] = {}


def bind_derived(k: "Kernel", env: Dict[str, int]) -> Dict[str, int]:
    """Add every derived size of ``k`` to ``env`` (symbol name -> value), sources first; returns env."""
    todo = dict(getattr(k, "derived", None) or {})
    while todo:
        ready = [nm for nm, r in todo.items() if r.src in env]
        if not ready:
            raise IRError(f"kernel {k.name}: derived sizes {sorted(todo)} have no bound source "
                          f"{sorted({r.src for r in todo.values()})}")
        for nm in ready:
            v = todo.pop(nm).value(env[k.derived[nm].src])
            if v < 1:
                raise IRError(f"kernel {k.name}: derived size {nm} = {v} is not positive")
            if nm in env and env[nm] != v:
                raise IRError(f"kernel {k.name}: size {nm} is {env[nm]} from an input dim but {v} by its rule")
            env[nm] = v
    return env


def output(name: str, axes: Sequence[Axis], expr, dtype: Optional[str] = None, vec: int = 0) -> Output:
    """A kernel output, ``Output(name, axes, expr, dtype, vec)``.

    Args:
        name: the output name, a str.
        axes: a sequence of distinct Axis objects, the output dims in order.
        expr: the expression, an Expr or a number.
        dtype: the output dtype, default None (the dtype of the first buffer loaded, else float32).
        vec: the most elements per stored vector along the last dim, 0 for no limit (``Output``).
    """
    return Output(name, axes, expr, dtype, vec)


# --------------------------------------------------------------------------- analysis


def _node_sizes(n: Expr):
    if isinstance(n, Dim):
        yield n.size
    elif isinstance(n, Index):
        yield n.axis.size
    elif isinstance(n, Reduce):
        yield n.axis.size
    elif isinstance(n, Load):
        yield from n.buffer.shape
        for a in n.axes():
            yield a.size


def walk(e: Expr) -> Iterator[Expr]:
    """Every distinct node under e (post order, children first), including inside reductions."""
    seen = set()
    stack = [(e, False)]
    while stack:
        n, done = stack.pop()
        if done:
            yield n
            continue
        if n in seen:
            continue
        seen.add(n)
        stack.append((n, True))
        for c in reversed(n.children()):
            if c not in seen:
                stack.append((c, False))


def free_axes(e: Expr) -> frozenset:
    """Axes an expression depends on (reduction axes are bound, not free)."""
    if e._free is not None:
        return e._free
    if isinstance(e, Index):
        f = frozenset([e.axis])
    elif isinstance(e, Load):
        f = frozenset(e.axes())
    elif isinstance(e, Reduce):
        f = free_axes(e.body) - {e.axis}
    else:
        f = frozenset()
        for c in e.children():
            f = f | free_axes(c)
    e._free = f
    return f


def contains_reduce(e: Expr) -> bool:
    """True when the expression holds a reduction anywhere.

    Args:
        e: the expression.
    """
    return any(isinstance(n, Reduce) for n in walk(e))


def top_reduces(e: Expr) -> List[Reduce]:
    """Reductions in e that are not inside another reduction."""
    out, seen = [], set()

    def go(n):
        if n in seen:
            return
        seen.add(n)
        if isinstance(n, Reduce):
            out.append(n)
            return
        for c in n.children():
            go(c)

    go(e)
    return out


def substitute(e: Expr, mapping: Dict) -> Expr:
    """Replace axes (Axis to Axis) and nodes (Expr to Expr) throughout e."""
    memo: Dict[Expr, Expr] = {}

    def ax(a):
        return mapping.get(a, a) if isinstance(a, Axis) else a

    def go(n: Expr) -> Expr:
        if n in memo:
            return memo[n]
        if n in mapping and isinstance(n, Expr):
            r = mapping[n]
        elif isinstance(n, (Const, Dim, Placeholder)):
            r = n
        elif isinstance(n, Index):
            r = Index(ax(n.axis))
        elif isinstance(n, Load):
            r = Load(n.buffer, tuple(a.rename(ax) if isinstance(a, Strided) else ax(a) for a in n.index),
                     n.pad, n.inside)
        elif isinstance(n, Unary):
            r = Unary(n.op, go(n.x))
        elif isinstance(n, Binary):
            r = Binary(n.op, go(n.a), go(n.b))
        elif isinstance(n, Where):
            r = Where(go(n.cond), go(n.a), go(n.b))
        elif isinstance(n, Reduce):
            r = Reduce(n.op, ax(n.axis), go(n.body))
        else:
            raise IRError(f"substitute: unknown node {type(n).__name__}")
        memo[n] = r
        return r

    return go(e)


def reduction_length(e: Expr) -> int:
    """Longest chain of nested reduction sizes, product (symbols count as 1024)."""
    def size(a):
        return a.size if isinstance(a.size, int) else 1024

    best = 1

    def go(n, acc):
        nonlocal best
        if isinstance(n, Reduce):
            acc = acc * size(n.axis)
            best = max(best, acc)
        for c in n.children():
            go(c, acc)

    go(e, 1)
    return best


# --------------------------------------------------------------------------- text form


_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "div": "/", "lt": "<", "le": "<=", "gt": ">",
           "ge": ">=", "eq": "==", "ne": "!=", "and": "&", "or": "|"}


def to_text(e: Expr, names: Optional[Dict] = None) -> str:
    """Readable, deterministic text. `names` renames axes and buffers (used for canonical forms).

    An operation node read from two or more places is printed once, as ``#k=text`` where it is read
    first (depth first, left to right), and as ``#k`` after that, so the text grows with the number
    of distinct nodes, not with the tree (a 30 step chain whose steps each read the last one twice
    would be 2^30 copies). A tree with no shared operation node prints as before; leaves (constants,
    loads, indices, sizes) are always printed in full. The text is the kernel cache key
    (kernel/compiler.py), so it stays a function of the structure alone.

    Args:
        e: the expression to print.
        names: optional map from axes and buffers to the names printed for them.
    """
    names = names or {}
    leaves = (Const, Dim, Index, Load, Placeholder)
    reads: Dict[Expr, int] = {}
    seen = set()
    stack = [e]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        for c in n.children():
            if not isinstance(c, leaves):
                reads[c] = reads.get(c, 0) + 1
                stack.append(c)
    ids: Dict[Expr, int] = {}

    def nm(x):
        return names.get(x, x.name)

    def go(n):
        if reads.get(n, 0) < 2:
            return text(n)
        if n in ids:
            return f"#{ids[n]}"
        ids[n] = k = len(ids)
        return f"#{k}={text(n)}"

    def text(n):
        if isinstance(n, Const):
            return n._key[0]
        if isinstance(n, Dim):
            return f"dim({names.get(n.size, n.size)!r})" if isinstance(n.size, Sym) else str(n.size)
        if isinstance(n, Index):
            return f"idx({nm(n.axis)})"
        if isinstance(n, Load):
            ix = ", ".join(nm(a) if isinstance(a, Axis) else a.text(nm) if isinstance(a, Strided)
                           else str(a) for a in n.index)
            pad = "" if n.pad is None else f" pad {n.pad!r}"
            return f"{nm(n.buffer)}[{ix}{pad}]"
        if isinstance(n, Unary):
            return f"{n.op}({go(n.x)})"
        if isinstance(n, Binary):
            if n.op in _SYMBOL:
                return f"({go(n.a)} {_SYMBOL[n.op]} {go(n.b)})"
            return f"{n.op}({go(n.a)}, {go(n.b)})"
        if isinstance(n, Where):
            return f"where({go(n.cond)}, {go(n.a)}, {go(n.b)})"
        if isinstance(n, Reduce):
            return f"{n.op}[{nm(n.axis)}]({go(n.body)})"
        if isinstance(n, Placeholder):
            return f"<{n.tag}>"
        raise IRError(f"unknown node {type(n).__name__}")

    return go(e)


def canonicalize(k: Kernel) -> Tuple[Kernel, Dict[str, str], Dict[str, str]]:
    """Rename axes, buffers, symbols and outputs by order of first appearance.

    Two kernels that differ only in names become identical, so they share one compiled binary and
    an unrelated edit elsewhere in a model never changes this kernel's cache key.
    Returns (renamed kernel, input name -> canonical name, output name -> canonical name).
    """
    syms: Dict[str, Sym] = {}
    axes: Dict[Axis, Axis] = {}
    bufs: Dict[str, Buffer] = {}

    def s_(s):
        if isinstance(s, int):
            return s
        if s.name not in syms:
            syms[s.name] = Sym(f"s{len(syms)}")
        return syms[s.name]

    def a_(a):
        if not isinstance(a, Axis):
            return a
        if a not in axes:
            axes[a] = Axis(f"a{len(axes)}", s_(a.size))
        return axes[a]

    def b_(b):
        if b.name not in bufs:
            bufs[b.name] = Buffer(f"b{len(bufs)}", [s_(x) for x in b.shape], b.dtype, b.vec, b.cl)
        return bufs[b.name]

    memo: Dict[Expr, Expr] = {}

    def go(n):
        if n in memo:
            return memo[n]
        if isinstance(n, (Const, Placeholder)):
            r = n
        elif isinstance(n, Dim):
            r = Dim(s_(n.size))
        elif isinstance(n, Index):
            r = Index(a_(n.axis))
        elif isinstance(n, Load):
            nb = b_(n.buffer)
            r = Load(nb, tuple(a.rename(a_) if isinstance(a, Strided) else a_(a) for a in n.index), n.pad,
                     n.inside)
        elif isinstance(n, Unary):
            r = Unary(n.op, go(n.x))
        elif isinstance(n, Binary):
            a = go(n.a)
            r = Binary(n.op, a, go(n.b))
        elif isinstance(n, Where):
            c = go(n.cond)
            a = go(n.a)
            r = Where(c, a, go(n.b))
        elif isinstance(n, Reduce):
            ax = a_(n.axis)
            r = Reduce(n.op, ax, go(n.body))
        else:
            raise IRError(f"canonicalize: unknown node {type(n).__name__}")
        memo[n] = r
        return r

    outs = []
    for i, o in enumerate(k.outputs):
        oa = [a_(a) for a in o.axes]
        outs.append(Output(f"o{i}", oa, go(o.expr), o.dtype, getattr(o, "vec", 0)))
    ck = Kernel("canonical", outs)
    for nm, r in (getattr(k, "derived", None) or {}).items():
        if nm in syms:
            src = syms[r.src].name if r.src in syms else s_(Sym(r.src)).name
            ck.derive_size(syms[nm].name, Derived(src, r.add, r.div, r.plus, r.mul))
    in_map = {name: b.name for name, b in bufs.items()}
    out_map = {o.name: f"o{i}" for i, o in enumerate(k.outputs)}
    return ck, in_map, out_map


def is_neg_inf(e: Expr) -> bool:
    """True when the expression is the float constant -inf.

    Args:
        e: the expression.
    """
    return isinstance(e, Const) and isinstance(e.value, float) and e.value == -math.inf
