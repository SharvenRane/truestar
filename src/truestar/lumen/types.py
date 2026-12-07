"""Lumen scalar types: the full encoding of every element type, with exact decoders.

A type is never just a width: OCP e4m3 and AMD's e4m3fnuz are distinct types (different bias,
different NaN code, no negative zero in FNUZ), and a cast between them is explicit. Every type
decodes to an exact value (a float64 holds every value of every type here exactly), so the float64
reference and the bound derivation see exactly the represented value.

Casts take an explicit rounding: rne, rz, rd, ru, satfinite (rne with saturation to the largest
finite value instead of an infinity or NaN). Nothing narrows implicitly (TS1608).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .errors import LumenError

ROUNDINGS = ("rne", "rz", "rd", "ru", "satfinite")


@dataclass(frozen=True)
class Scalar:
    """A scalar type of the Lumen IR: kind, bit width and, for floats, the fraction and exponent
    fields, bias, infinities, NaN encoding and signed zero.
    """
    name: str
    kind: str              # "float", "int", "bool"
    bits: int
    man: int = 0           # stored fraction bits (float)
    exp: int = 0           # exponent field bits (float)
    bias: int = 0
    inf: bool = True       # has infinities
    nan: str = "ieee"      # "ieee" (all ones exponent, nonzero fraction), "ocp_e4m3" (S.1111.111),
                           # "fnuz" (the single code 0x80), "none"
    signed_zero: bool = True
    operand_only: bool = False   # tf32: an MMA operand rounding, stored in 32 bits

    @property
    def emin(self) -> int:
        """The smallest normal exponent, ``1 - bias``."""
        return 1 - self.bias

    @property
    def maxval(self) -> float:
        """The largest finite value of a float type.

        Raises:
            LumenError: TS1608 when the type is not a float.
        """
        if self.kind != "float":
            raise LumenError("TS1608", f"{self.name} is not a float type")
        top = (1 << self.exp) - 1
        if self.inf or self.nan == "ieee":
            emax, fmax = top - 1 - self.bias, (1 << self.man) - 1
        elif self.nan == "ocp_e4m3":
            emax, fmax = top - self.bias, (1 << self.man) - 2
        else:  # fnuz and none: the all ones exponent is an ordinary binade
            emax, fmax = top - self.bias, (1 << self.man) - 1
        return float((1 + fmax / (1 << self.man)) * 2.0 ** emax)

    def __str__(self):
        return self.name


def _f(name, bits, man, exp, bias, inf=True, nan="ieee", signed_zero=True, operand_only=False):
    return Scalar(name, "float", bits, man, exp, bias, inf, nan, signed_zero, operand_only)


TYPES: Dict[str, Scalar] = {t.name: t for t in (
    _f("f64", 64, 52, 11, 1023),
    _f("f32", 32, 23, 8, 127),
    _f("f16", 16, 10, 5, 15),
    _f("bf16", 16, 7, 8, 127),
    _f("tf32", 32, 10, 8, 127, operand_only=True),
    _f("e4m3", 8, 3, 4, 7, inf=False, nan="ocp_e4m3"),
    _f("e5m2", 8, 2, 5, 15),
    _f("e4m3fnuz", 8, 3, 4, 8, inf=False, nan="fnuz", signed_zero=False),
    _f("e5m2fnuz", 8, 2, 5, 16, inf=False, nan="fnuz", signed_zero=False),
    _f("e2m3", 6, 3, 2, 1, inf=False, nan="none"),
    _f("e3m2", 6, 2, 3, 3, inf=False, nan="none"),
    _f("e2m1", 4, 1, 2, 1, inf=False, nan="none"),
    Scalar("i8", "int", 8), Scalar("i16", "int", 16), Scalar("i32", "int", 32),
    Scalar("i64", "int", 64), Scalar("u8", "int", 8), Scalar("u32", "int", 32),
    Scalar("bool", "bool", 1),
)}

# names used by the existing kernel IR
FROM_KERNEL_IR = {"float64": "f64", "float32": "f32", "float16": "f16", "bfloat16": "bf16"}


def scalar(name: str) -> Scalar:
    """The scalar type by name; kernel IR dtype names are accepted too.

    Args:
        name: the type name.

    Returns:
        The ``Scalar``.

    Raises:
        LumenError: TS1608 for an unknown type.
    """
    name = FROM_KERNEL_IR.get(name, name)
    if name not in TYPES:
        raise LumenError("TS1608", f"unknown scalar type {name!r}")
    return TYPES[name]


def decode(t: Scalar, codes) -> np.ndarray:
    """Exact float64 value of every code (an integer array of the type's bit patterns)."""
    t = scalar(t) if isinstance(t, str) else t
    c = np.asarray(codes, dtype=np.int64) & ((1 << t.bits) - 1)
    if t.name == "f64":
        return c.astype(np.uint64).view(np.float64)
    if t.name in ("f32", "tf32"):
        return c.astype(np.uint32).view(np.float32).astype(np.float64)
    sign = (c >> (t.bits - 1)) & 1
    e = (c >> t.man) & ((1 << t.exp) - 1)
    f = c & ((1 << t.man) - 1)
    mag = np.where(e == 0, f / (1 << t.man) * 2.0 ** t.emin,
                   (1 + f / (1 << t.man)) * np.power(2.0, (e - t.bias).astype(np.float64)))
    val = np.where(sign == 1, -mag, mag)
    top = (1 << t.exp) - 1
    if t.nan == "ieee":
        val = np.where((e == top) & (f != 0), np.nan, val)
        if t.inf:
            val = np.where((e == top) & (f == 0), np.where(sign == 1, -np.inf, np.inf), val)
    elif t.nan == "ocp_e4m3":
        val = np.where((e == top) & (f == (1 << t.man) - 1), np.nan, val)
    elif t.nan == "fnuz":
        val = np.where(c == (1 << (t.bits - 1)), np.nan, val)
    return val


def round_to(t: Scalar, x, mode: str = "rne") -> np.ndarray:
    """x (float64 array) rounded to type t with an explicit mode; returns float64 values of t.
    Overflow follows the mode (rne/ru/rd to infinity where t has infinities, else NaN; satfinite
    clamps). Exact for every type here (all operations below are exact in float64 except the one
    rounding, which is done on integers)."""
    t = scalar(t) if isinstance(t, str) else t
    if mode not in ROUNDINGS:
        raise LumenError("TS1608", f"unknown rounding {mode!r}; use one of {ROUNDINGS}")
    x = np.asarray(x, dtype=np.float64)
    if t.name == "f64":
        return x.copy()
    with np.errstate(all="ignore"):
        ax = np.abs(x)
        e = np.floor(np.log2(np.where(ax > 0, ax, 1.0)))
        # log2 can be off by one at binade edges: correct it exactly
        e = np.where(np.ldexp(1.0, e.astype(np.int64)) > ax, e - 1, e)
        e = np.where(np.ldexp(1.0, (e + 1).astype(np.int64)) <= ax, e + 1, e)
        e = np.maximum(e, t.emin).astype(np.int64)
        q = np.ldexp(x, (t.man - e))          # x / quantum: exact (power of two scale)
        fl = np.floor(q)
        fr = q - fl
        m = "rne" if mode == "satfinite" else mode
        if m == "rne":
            up = (fr > 0.5) | ((fr == 0.5) & (np.mod(fl, 2) == 1))
        elif m == "rz":
            up = (fr > 0) & (x < 0)
        elif m == "rd":
            up = np.zeros_like(fr, dtype=bool)
        else:
            up = fr > 0
        r = np.ldexp(fl + up, (e - t.man))
        mx = t.maxval
        big = np.abs(r) > mx
        if mode == "satfinite":
            r = np.where(big, np.sign(r) * mx, r)
        elif mode == "rz":
            r = np.where(big, np.sign(r) * mx, r)
        elif mode in ("rd", "ru"):
            toward = (r > 0) == (mode == "ru")
            over = np.inf if t.inf else np.nan
            r = np.where(big, np.where(toward, np.sign(r) * over, np.sign(r) * mx), r)
        else:
            r = np.where(big, np.sign(r) * (np.inf if t.inf else np.nan), r)
        r = np.where(np.isnan(x), np.nan, r)
        if t.inf:
            r = np.where(np.isinf(x), x, r)
        else:
            r = np.where(np.isinf(x), np.sign(x) * mx if mode == "satfinite" else np.nan, r)
        if not t.signed_zero:
            r = np.where(r == 0, 0.0, r)
    return r


def cast(src: Scalar, dst: Scalar, x, mode: Optional[str] = None) -> np.ndarray:
    """Explicit cast. A narrowing cast without a rounding mode, and any cast between the OCP and
    FNUZ fp8 families without one, raises TS1608."""
    src = scalar(src) if isinstance(src, str) else src
    dst = scalar(dst) if isinstance(dst, str) else dst
    fam = lambda t: "fnuz" if t.nan == "fnuz" else "ocp"   # noqa: E731
    narrowing = dst.kind == "float" and src.kind == "float" and (
        dst.man < src.man or dst.exp < src.exp)
    if mode is None and (narrowing or (src.bits == 8 and dst.bits == 8 and fam(src) != fam(dst))):
        raise LumenError("TS1608", f"cast {src.name} -> {dst.name} narrows or crosses the OCP/FNUZ "
                                   f"families; give an explicit rounding mode")
    return round_to(dst, x, mode or "rne")
