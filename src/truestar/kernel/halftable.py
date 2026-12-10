"""16 bit input tables for round once math (docs/ROUND_ONCE.md, "16 bit input tables").

A float16 or bfloat16 value has 65,536 bit patterns, so a round once function of such a value can
be read from a table of 65,536 entries built once from the float64 sequence
(``roundonce.value64``). The table is the round once result by construction: each entry is the
existing path evaluated at that input, so a lookup returns exactly the bits the float64 sequence
would. Tables are an opt in (``K.compile(..., math="round_once", half_tables=...)``); the default
path is unchanged.

Two kinds of table:

* **function tables** (``function_table``): name(x) for one of ``TABLE_FUNCTIONS``, one input
  format, one output format. Built by the torch evaluator (``roundonce.apply``). Output formats:
  float32 (what a round once kernel's helper returns), float16 and bfloat16 (rounded once from
  float64, ``roundonce.apply``), and ``float16_via_float32`` / ``bfloat16_via_float32`` (the
  correctly rounded float32 rounded again to the half format, which is what a kernel storing a
  float16 or bfloat16 output writes: the twice rounded store of docs/ROUND_ONCE.md, kept).
* **expression tables** (``numba_expression_table`` and the Triton builder in triton_backend): the
  value of a whole kernel subexpression of one 16 bit value (GELU, SiLU, a gate), computed by the
  backend's own generated code for that subexpression, at the type the backend holds it in. An entry
  that is NaN is never used: the kernel computes that element inline, as it does today.

Inputs to a table lookup in a kernel are float32 (or float64) values that are exactly a 16 bit
value (a widened load of a float16 or bfloat16 buffer, or ``rnd_float16`` / ``rnd_bfloat16``); the
index is the 16 bit pattern computed from the value's float32 bits (``INDEX_SOURCE``), with every
NaN mapped to the format's canonical NaN pattern.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import roundonce as R
from .. import _resident

VERSION = "1"     # in the cache key of every kernel compiled with half tables (compiler._key_text)
# the Triton table read (triton_backend.ht_lookup); in the key of every Triton kernel with half tables. 2: an
# expression table whose node is a round once function ends with the helper's NaN select after the read
TRITON_READ_VERSION = "2"
INPUT_FORMATS = ("float16", "bfloat16")
OUTPUT_FORMATS = ("float32", "float16", "bfloat16", "float16_via_float32", "bfloat16_via_float32")
MODES = ("functions", "expressions")
# the round once functions tables cover: roundonce.FUNCTIONS as of 0.4 item 1b, whose tables have GPU
# records (docs/data/halftables.json). expm1 (round once since 2026-12-07) is not tabled: it, and any
# expression that holds it, is computed inline by its float64 sequence, which gives the same bits.
TABLE_FUNCTIONS = ("exp", "log", "tanh", "erf", "rsqrt", "sigmoid")
# the index every NaN input reads: the format's canonical quiet NaN pattern
NAN_INDEX = {"float16": 0x7E00, "bfloat16": 0x7FC0}
CODE = "TS2041"


class HalfTableError(ValueError):
    """TS2041: a half table request Truestar refuses (nothing falls back silently)."""

    code = "TS2041"

    def __init__(self, msg: str):
        super().__init__(f"[{CODE}] {msg}")
        self.code = CODE


def _torch():
    import torch
    return torch


def all_inputs(fmt: str):
    """Every 16 bit pattern of fmt as a tensor of 65,536 values, entry i holding bit pattern i."""
    torch = _torch()
    if fmt not in INPUT_FORMATS:
        raise HalfTableError(f"a half table input is float16 or bfloat16, not {fmt!r}")
    i = torch.arange(65536, dtype=torch.int32)
    i = torch.where(i >= 32768, i - 65536, i).to(torch.int16)
    return i.view(getattr(torch, fmt))


def sha256_of(values) -> str:
    """SHA256 of a table's raw little endian bits (an integer view of the values, in index order)."""
    torch = _torch()
    wide = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[values.element_size()]
    return hashlib.sha256(values.contiguous().view(wide).numpy().tobytes()).hexdigest()


@dataclass
class HalfTable:
    """65,536 entries, entry i the result for the input whose 16 bit pattern is i."""

    kind: str                   # "function" or "expression"
    name: str                   # the function, or the expression's text
    in_fmt: str
    out_fmt: str                # an OUTPUT_FORMATS entry, or the value type of an expression table
    values: object              # torch CPU tensor of 65,536 entries
    sha256: str
    _np: object = field(default=None, repr=False)
    _dev: Dict[str, object] = field(default_factory=dict, repr=False)

    @property
    def key(self) -> Tuple[str, str, str, str]:
        """(kind, name, input format, output format): what identifies this table."""
        return (self.kind, self.name, self.in_fmt, self.out_fmt)

    def numpy(self):
        """The table's values as a NumPy array (made once, then kept)."""
        if self._np is None:
            self._np = self.values.numpy()
        return self._np

    def index(self, x):
        """int64 index of every element of x (a float16 or bfloat16 tensor of in_fmt)."""
        torch = _torch()
        if str(x.dtype).replace("torch.", "") != self.in_fmt:
            raise HalfTableError(f"table {self.name} takes {self.in_fmt} inputs, not {x.dtype}")
        i = x.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        return torch.where(torch.isnan(x), torch.full_like(i, NAN_INDEX[self.in_fmt]), i)

    def lookup(self, x):
        """The table's entries for x, on x's device (the table is copied there once)."""
        dev = str(x.device)
        t = self._dev.get(dev)
        if t is None:
            t = self._dev[dev] = self.values.to(x.device)
        return t[self.index(x)]


_lock = threading.Lock()
_tables: Dict[tuple, HalfTable] = {}


def _check(name: str, in_fmt: str, out_fmt: str) -> None:
    if name not in TABLE_FUNCTIONS:
        raise HalfTableError(f"no half table of {name!r}: tables cover the round once functions "
                             f"{', '.join(TABLE_FUNCTIONS)}")
    if in_fmt not in INPUT_FORMATS:
        raise HalfTableError(f"a half table input is float16 or bfloat16, not {in_fmt!r}; a float32 "
                             f"input has 2^32 values and keeps the float64 sequence")
    if out_fmt not in OUTPUT_FORMATS:
        raise HalfTableError(f"half table output format {out_fmt!r} is not one of "
                             f"{', '.join(OUTPUT_FORMATS)}")


def _build_function(name: str, in_fmt: str, out_fmt: str):
    torch = _torch()
    x = all_inputs(in_fmt)
    if out_fmt in ("float32", "float16", "bfloat16"):
        return R.apply(name, x, getattr(torch, out_fmt))
    # the twice rounded store of a round once kernel: the correctly rounded float32 result, rounded
    # to nearest even to the half format (canonical NaN), as the kernel's store writes it
    half = out_fmt.split("_via_")[0]
    y32 = R.apply(name, x, torch.float32)
    return R.round_to(y32.to(torch.float64), getattr(torch, half))


def function_table(name: str, in_fmt: str, out_fmt: str = "float32") -> HalfTable:
    """The table of round once ``name`` over every ``in_fmt`` input, results in ``out_fmt``; built
    once per process from the float64 sequence through the torch evaluator, then cached."""
    _check(name, in_fmt, out_fmt)
    key = ("function", name, in_fmt, out_fmt)
    with _lock:
        t = _tables.get(key)
        if t is None:
            v = _build_function(name, in_fmt, out_fmt).contiguous()
            t = _tables[key] = HalfTable("function", name, in_fmt, out_fmt, v, sha256_of(v))
    return t


def apply(name: str, x, dtype=None):
    """``roundonce.apply(name, x, dtype)`` for a float16 or bfloat16 tensor x, read from the table:
    the same bits (tests/test_halftable.py, every input)."""
    torch = _torch()
    fmt = str(x.dtype).replace("torch.", "")
    out = fmt if dtype is None else str(dtype).replace("torch.", "")
    if out not in ("float32", "float16", "bfloat16"):
        raise HalfTableError(f"round once {name}: output dtype {out} is not float32, float16 or bfloat16")
    t = function_table(name, fmt, out)
    return t.lookup(x).view(x.shape) if x.dim() else t.lookup(x.reshape(1)).reshape(())


def record() -> Dict[str, str]:
    """{"name/in/out": sha256} of every function table (docs/data/halftables.json holds the record;
    tests/test_halftable.py checks a rebuild against it)."""
    out = {}
    for name in TABLE_FUNCTIONS:
        for fi in INPUT_FORMATS:
            for fo in OUTPUT_FORMATS:
                out[f"{name}/{fi}/{fo}"] = function_table(name, fi, fo).sha256
    return out


# ============================================================================ kernels
# The index of a 16 bit value held as a float32 (or float64) x, from x's float32 bits u.
# bfloat16: the high half of u. float16: a normal value drops 13 fraction bits and rebiases the
# exponent ((a >> 13) - (112 << 10), exact for a float16 value); a subnormal or zero is |x| 2^24, an
# integer below 1024, exact; infinity is 0x7C00; the sign is bit 15. Every NaN reads NAN_INDEX.
INDEX_NUMBA = '''
@numba.njit(inline="always")
def _ht_i_float16(x):
    f = np.float32(x)
    if f != f:
        return 32256
    u = np.int64(f.view(np.int32))
    s = (u >> 16) & 32768
    a = u & 2147483647
    if a == 2139095040:
        h = np.int64(31744)
    elif a < 947912704:
        h = np.int64(abs(np.float64(f)) * 16777216.0)
    else:
        h = (a >> 13) - 114688
    return s | h


@numba.njit(inline="always")
def _ht_i_bfloat16(x):
    f = np.float32(x)
    if f != f:
        return 32704
    return (np.int64(f.view(np.int32)) >> 16) & 65535
'''

INDEX_TRITON = '''
@triton.jit
def _ht_i_float16(x):
    u = x.to(tl.float32).to(tl.int32, bitcast=True)
    s = (u >> 16) & 32768
    a = u & 2147483647
    h = (a >> 13) - 114688
    hs = (tl.abs(x.to(tl.float32)) * 16777216.0).to(tl.int32)
    h = tl.where(a < 947912704, hs, h)
    h = tl.where(a == 2139095040, 31744, h)
    h = h | s
    return tl.where(a > 2139095040, 32256, h)


@triton.jit
def _ht_i_bfloat16(x):
    u = x.to(tl.float32).to(tl.int32, bitcast=True)
    a = u & 2147483647
    return tl.where(a > 2139095040, 32704, (u >> 16) & 65535)


@triton.jit
def _ht_fin(t):
    # the round once helpers end with this select (roundonce._helper): a later add of a zero block
    # (the kernel's broadcast) then folds the same way after a lookup as after the helper
    yb = tl.where(t != t, 0x7FC00000, t.to(tl.int32, bitcast=True))
    return yb.to(tl.float32, bitcast=True)
'''


@dataclass
class Site:
    """One tabled node of a kernel: ``node`` is replaced by a lookup indexed by ``leaf``'s value."""

    node: object                 # the IR expression read from the table
    leaf: object                 # the 16 bit value it is a function of (a Load or an rnd_* Unary)
    fmt: str                     # the leaf's format
    kind: str                    # "function": node is Unary(f, leaf); "expression": anything else
    slot: int = 0                # table argument number in the generated kernel


_ROUND = {"rnd_float16": "float16", "rnd_bfloat16": "bfloat16"}
_BOOL_OPS = ("lt", "le", "gt", "ge", "eq", "ne", "and", "or")


def leaf_format(n) -> Optional[str]:
    """The 16 bit format of n when n's value is exactly a float16 or bfloat16 value in every backend:
    a plain load of a float16 or bfloat16 buffer (no strided index, which may read a pad value), or
    a rounding to one (rnd_float16, rnd_bfloat16). Else None."""
    from . import ir
    if isinstance(n, ir.Load) and n.buffer.dtype in INPUT_FORMATS and not n.is_strided:
        return n.buffer.dtype
    if isinstance(n, ir.Unary) and n.op in _ROUND:
        return _ROUND[n.op]
    return None


def sites(k, mode: str) -> List[Site]:
    """The nodes of kernel k a half table replaces, in a fixed order (outputs in order, each tree
    from the root, children in order), one slot per distinct table.

    mode "functions": every round once function applied directly to a 16 bit value.
    mode "expressions": every largest subexpression that is a function of one 16 bit value (all its
    leaves are that value or constants; no index, size, reduction or other load), contains a round
    once function and is a number (not a comparison). Below a 16 bit leaf nothing is looked at: a
    rounding leaf's own operand is computed as before."""
    from . import ir
    if mode not in MODES:
        raise HalfTableError(f"half_tables={mode!r}: use True (or 'functions') or 'expressions'")
    memo: Dict[object, object] = {}
    BAD = object()
    CONST = object()

    def single(n):
        # the one 16 bit leaf n depends on, CONST for a constant, BAD otherwise
        if n in memo:
            return memo[n]
        if leaf_format(n) is not None:
            r = n
        elif isinstance(n, ir.Const):
            r = CONST
        elif isinstance(n, (ir.Unary, ir.Binary, ir.Where)):
            r = CONST
            for c in n.children():
                s = single(c)
                if s is BAD or (s is not CONST and r is not CONST and s != r):
                    r = BAD
                    break
                if s is not CONST:
                    r = s
        else:
            r = BAD
        memo[n] = r
        return r

    def has_function(n) -> bool:
        if leaf_format(n) is not None:
            return False
        if isinstance(n, ir.Unary) and n.op in TABLE_FUNCTIONS:
            return True
        return any(has_function(c) for c in n.children())

    def has_untabled(n) -> bool:
        # a round once function without tables (expm1): its expression stays inline
        if isinstance(n, ir.Unary) and n.op in R.FUNCTIONS and n.op not in TABLE_FUNCTIONS:
            return True
        return any(has_untabled(c) for c in n.children())

    found: List[Site] = []
    seen = set()

    def take(n, leaf, kind):
        found.append(Site(n, leaf, leaf_format(leaf), kind))
        if isinstance(leaf, ir.Unary):
            go(leaf.x)       # a rounding leaf's operand is computed inline and may hold sites

    def go(n):
        if n in seen:
            return
        seen.add(n)
        if mode == "functions":
            if isinstance(n, ir.Unary) and n.op in TABLE_FUNCTIONS and leaf_format(n.x) is not None:
                take(n, n.x, "function")
                return
        else:
            s = single(n)
            if s is not BAD and s is not CONST and s is not n and has_function(n) and not has_untabled(n) \
                    and not (isinstance(n, ir.Binary) and n.op in _BOOL_OPS) \
                    and not (isinstance(n, ir.Unary) and n.op == "not"):
                fn = isinstance(n, ir.Unary) and n.op in TABLE_FUNCTIONS and n.x == s
                take(n, s, "function" if fn else "expression")
                return
        if leaf_format(n) is not None and isinstance(n, ir.Unary):
            go(n.x)          # a rounding leaf's operand may hold sites of its own
            return
        if isinstance(n, ir.Reduce):
            go(n.body)
            return
        for c in n.children():
            go(c)

    for o in k.outputs:
        go(o.expr)
    # one slot per distinct table
    slots: Dict[tuple, int] = {}
    for s in found:
        key = (s.kind, s.node.op if s.kind == "function" else s.node, s.fmt)
        s.slot = slots.setdefault(key, len(slots))
    return found


def check_request(mode, math: str, backend: str) -> Optional[str]:
    """The half table mode of a compile request ('functions', 'expressions' or None), or TS2041."""
    if mode in (None, False):
        return None
    if mode is True:
        mode = "functions"
    if mode not in MODES:
        raise HalfTableError(f"half_tables={mode!r}: use True (or 'functions') or 'expressions'")
    if math != "round_once":
        raise HalfTableError("half tables hold round once results; compile with math='round_once' "
                             "(the default math is not the same on every device, so no table can hold it)")
    if backend not in ("numba", "triton"):
        raise HalfTableError(f"half tables are generated for the 'cpu' (numba) and 'cuda'/'rocm' "
                             f"(Triton) backends, not {backend!r}")
    return mode


def note(ck, backend: str, mode: str, art) -> Dict[str, object]:
    """What a compile with half tables did (CompiledKernel.half_tables): the tables the kernel reads,
    or why none is read. Nothing is silent: a kernel with no 16 bit round once input, or a Triton
    loop shape that does not read tables, says so here; its bits are the same either way."""
    from . import ir
    found = sites(ck, mode)
    reason = ""
    applied = bool(found)
    if not found:
        reason = "no round once function of a float16 or bfloat16 value in this kernel"
    elif backend == "triton" and getattr(getattr(art, "plan", None), "kind", None) != "tile":
        applied = False
        reason = ("Triton reads half tables in elementwise and row kernels only; this kernel's loop "
                  f"shape ({getattr(art.plan, 'kind', '?')}) computes the functions inline")
    tables = []
    arrays = getattr(getattr(art, "module", None), "TS_HALF_TABLES", None) if applied else None
    done = set()
    for s in found if applied else ():
        if s.slot in done:
            continue
        done.add(s.slot)
        row = {"slot": s.slot, "kind": s.kind, "format": s.fmt, "node": ir.to_text(s.node)}
        if s.kind == "function":
            row["sha256"] = function_table(s.node.op, s.fmt, "float32").sha256
        elif backend == "numba" and arrays is not None:
            v = _torch().from_numpy(arrays[s.slot])
            row["sha256"], row["dtype"] = sha256_of(v), str(arrays[s.slot].dtype)
        else:
            row["sha256"] = None      # built on the device at the first launch (triton_addresses)
        tables.append(row)
    return {"mode": mode, "applied": applied, "tables": tables, "reason": reason}


# ---------------------------------------------------------------------------- numba expression tables

_expr_lock = threading.Lock()
_expr_tables: Dict[tuple, HalfTable] = {}


def numba_expression_table(value_source: str, in_fmt: str, leaf_type: str, text: str = "") -> HalfTable:
    """The table of an expression the 'cpu' backend generated: ``value_source`` is a module source
    (the backend's header and round once helpers) defining ``_ht_value(x)``, whose body is the
    backend's own code for the expression with the 16 bit value as ``x`` (a float32, or a float64 for
    a rounding leaf: the type the kernel holds it in). The entries have the type numba infers for that
    code, which is the type the kernel computes it in, so a lookup is the inline value exactly (for
    every entry that is not NaN; a NaN entry makes the kernel compute the element inline)."""
    key = (value_source, in_fmt, leaf_type)
    with _expr_lock:
        t = _expr_tables.get(key)
        if t is not None:
            return t
        import numba
        import numpy as np
        from numba.np.numpy_support import as_dtype
        torch = _torch()
        ns: Dict[str, object] = {}
        exec(compile(value_source, f"<truestar half table {in_fmt}>", "exec"), ns)  # noqa: S102
        value = ns["_ht_value"]
        nt = numba.float32 if leaf_type == "float32" else numba.float64
        value.compile((nt,))
        rt = value.nopython_signatures[-1].return_type
        dt = as_dtype(rt)
        if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise HalfTableError(f"expression {text or '?'} has type {rt} in the cpu backend; only "
                                 f"float32 and float64 values are tabled")
        xs = all_inputs(in_fmt).to(torch.float32 if leaf_type == "float32" else torch.float64).numpy()
        out = np.empty(65536, dtype=dt)
        fill = ns["_ht_fill"]     # a numba loop over the 65,536 inputs
        fill(xs, out)
        v = torch.from_numpy(out)
        t = _expr_tables[key] = HalfTable("expression", text, in_fmt, str(dt), v, sha256_of(v))
        return t


FILL_NUMBA = '''
@numba.njit(fastmath=False)
def _ht_fill(xs, out):
    for i in range(xs.shape[0]):
        out[i] = _ht_value(xs[i])
'''


# ---------------------------------------------------------------------------- Triton device tables

_dev_lock = threading.Lock()
# One device copy per (device, table), shared by every kernel module that reads the table: a table's
# entries are a function of its spec alone (a function table: the function and the input format; an
# expression table: the expression, the input format and its builder kernel's source), so every module
# reads the same values. Each module kept its own copy before, 256 KiB per table per module for the
# life of the process (2026-12-09, L40S: 28 live copies of 24 distinct tables after 6 test files).
_dev_tables: dict = {}


def _table_key(module, slot: int, kind: str, name: str, fmt: str, dev: int):
    if kind == "function":
        return (dev, kind, name, fmt)
    src = getattr(getattr(module, f"_ht_build{slot}", None), "src", None)
    # a builder without its source text (not a Triton JIT function) is this module's own
    return (dev, kind, name, fmt, src if src is not None else ("module", id(module)))


def triton_addresses(module) -> list:
    """Device addresses of the tables a Triton kernel module reads (``TS_HALF_TABLES``), on the current
    CUDA device: one copy per device and table, shared by every module (``_dev_tables``), and the
    module's list of them kept on the module. A function table is the torch evaluator's
    (``function_table(..., 'float32')``); an expression table is computed by the module's own builder
    kernel ``_ht_build<slot>`` (the kernel's code for the expression, launched with
    enable_fp_fusion=False) the first time any module asks for it."""
    specs = getattr(module, "TS_HALF_TABLES", None)
    if not specs:
        return []
    torch = _torch()
    dev = torch.cuda.current_device()
    with _dev_lock:
        cache = module.__dict__.setdefault("_TS_HT_DEVICE", {})
        got = cache.get(dev)
        if got is None:
            got = []
            for slot, (kind, name, fmt) in enumerate(specs):
                key = _table_key(module, slot, kind, name, fmt, dev)
                t = _dev_tables.get(key)
                if t is None:
                    if kind == "function":
                        t = function_table(name, fmt, "float32").values.to(f"cuda:{dev}")
                    else:
                        t = torch.empty(65536, dtype=torch.int32, device=f"cuda:{dev}")
                        getattr(module, f"_ht_build{slot}")[(64,)](t, BLOCK=1024, enable_fp_fusion=False)
                        t = t.view(torch.float32)
                    _dev_tables[key] = t
                    _resident.register(t)   # Truestar's own: the OOM report groups it
                got.append(t)
            cache[dev] = got
    return [t.data_ptr() for t in got]


if __name__ == "__main__":   # PYTHONPATH=src python -m truestar.kernel.halftable > docs/data/halftables.json
    import json
    print(json.dumps({"version": VERSION, "tables": record()}, indent=1, sort_keys=True))
