"""Shape typed tensor annotations for the native front end.

``Tensor["B", 128, "f32"]`` is a tensor with a symbolic first dim ``B``, a fixed second dim of 128
and dtype float32. Dims are ints, symbol names or small expressions over symbol names (``"2*B"``).
The dtype is the last item when it names a dtype; it defaults to f32.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from .._sympy import sympy, is_a  # noqa: F401 (imported on first use)
import torch

from ..ir.core import Dim, TensorType, norm_dim, symbol

DTYPES: Dict[str, torch.dtype] = {
    "f64": torch.float64, "f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16,
    "i64": torch.int64, "i32": torch.int32, "i16": torch.int16, "i8": torch.int8, "u8": torch.uint8,
    "bool": torch.bool,
    "float64": torch.float64, "float32": torch.float32, "float16": torch.float16,
    "bfloat16": torch.bfloat16, "int64": torch.int64, "int32": torch.int32,
    "int16": torch.int16, "int8": torch.int8, "uint8": torch.uint8,
}

# the dtypes a native function computes with (docs/DTYPES.md): the names above and the 8 bit floats,
# which the reference and the casts round to their grid. Complex and the wide unsigned dtypes are
# refused (TS2190): the reference has no float64 form for them and their ops fail or drop parts.
NATIVE_DTYPES = frozenset(DTYPES.values()) | frozenset(
    getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, n))

_DTYPE_LIKE = None


def looks_like_dtype(name: str) -> bool:
    """True when ``name`` reads as a dtype name Truestar does not know (``"f8"``, ``"c64"``,
    ``"complex64"``, ``"uint16"``), which would otherwise be parsed as a symbolic dim.

    Args:
        name: a string item of a ``Tensor[...]`` annotation or a ``dtype=`` argument.
    Returns:
        True for a torch dtype attribute name or a short form like ``f8``, ``bf8``, ``c64``, ``u16``.
    """
    global _DTYPE_LIKE
    if _DTYPE_LIKE is None:
        _DTYPE_LIKE = frozenset(n for n in dir(torch) if isinstance(getattr(torch, n, None), torch.dtype))
    import re
    return name in _DTYPE_LIKE or re.fullmatch(r"(?:f|bf|fp|c|i|u|int|uint)(?:4|8|16|32|64|128)", name) is not None


def check_native_dtype(dtype: torch.dtype, where: str) -> torch.dtype:
    """``dtype`` when a native function can compute with it, else TypeError [TS2190].

    Args:
        dtype: the torch dtype of an annotation or of a cast, arange or random draw.
        where: what carries the dtype, for the message (``"Tensor[...]"``, ``"ops.cast"``).
    Returns:
        ``dtype`` itself.
    """
    if dtype not in NATIVE_DTYPES:
        kind = "complex dtype" if dtype.is_complex else "dtype"
        raise TypeError(f"[TS2190] {where}: {kind} {dtype} is not supported by native functions; use "
                        "float64, float32, float16, bfloat16, an 8 bit float, int64, int32, int16, int8, uint8 "
                        "or bool (a complex tensor as two float tensors, real and imaginary parts)")
    return dtype


def native_dtype_of(dt: Any, where: str) -> torch.dtype:
    """The torch dtype a ``dtype=`` argument or annotation item names, checked by check_native_dtype.

    Args:
        dt: a name of ``DTYPES`` or a ``torch.dtype``.
        where: what carries the dtype, for the message.
    Returns:
        The torch dtype. Raises TypeError [TS2191] for a name that is not in ``DTYPES``.
    """
    if isinstance(dt, torch.dtype):
        return check_native_dtype(dt, where)
    if isinstance(dt, str) and dt in DTYPES:
        return DTYPES[dt]
    if isinstance(dt, str) and isinstance(getattr(torch, dt, None), torch.dtype):
        return check_native_dtype(getattr(torch, dt), where)     # "float8_e4m3fn", "complex64"
    raise TypeError(f"[TS2191] {where}: unknown dtype {dt!r}; accepted names: {', '.join(DTYPES)}, or a torch.dtype")


def parse_dim(d: Any) -> Dim:
    """A dim from an int, a sympy expression, or a symbol name or expression string.

    Args:
        d: the dim.

    Returns:
        The normalized dim.

    Raises:
        TypeError: TS1815 for a bool, a negative int, or a string that does not parse.
    """
    if isinstance(d, bool):
        raise TypeError(f"[TS1815] a dim cannot be a bool: {d!r}")
    if isinstance(d, int):
        if d < 0:
            raise TypeError(f"[TS1815] a dim must be non negative, got {d}")
        return d
    if is_a(d, "Basic"):
        return norm_dim(d)
    if isinstance(d, str):
        names = {n: symbol(n) for n in _identifiers(d)}
        try:
            return norm_dim(sympy.sympify(d, locals=names))
        except (sympy.SympifyError, TypeError) as e:
            raise TypeError(f"[TS1815] cannot parse dim {d!r}: {e}") from None
    raise TypeError(f"[TS1815] a dim must be an int, a symbol name or an expression string, got {d!r}")


def _identifiers(s: str):
    import re
    return set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", s))


@dataclass(frozen=True)
class TensorSpec:
    """The parsed form of a ``Tensor[...]`` annotation.

    Args:
        shape: the dims of the annotation, each an int or a symbol name.
        dtype: the torch dtype of the annotation.
    Example:
        import torch
        from truestar import Tensor
        from truestar.frontend import TensorSpec

        spec = Tensor["B", 16, "f64"]
        assert isinstance(spec, TensorSpec)
        assert [str(d) for d in spec.shape] == ["B", "16"] and spec.dtype == torch.float64
        print(spec.symbols())
    """

    shape: Tuple[Dim, ...]
    dtype: torch.dtype

    def to_type(self) -> TensorType:
        """The spec as an IR ``TensorType`` with the same dtype and shape."""
        return TensorType(self.dtype, self.shape)

    def symbols(self):
        """The symbol names used in the shape.

        Returns:
            A list of names (for example ["B"]) in order of first appearance, each once; empty for a fixed shape.
        """
        out = []
        for d in self.shape:
            if not isinstance(d, int):
                for s in sorted(sympy.sympify(d).free_symbols, key=str):
                    if str(s) not in out:
                        out.append(str(s))
        return out

    def __str__(self) -> str:
        return str(self.to_type())

    def __call__(self, *a, **k):
        # Callable only so typing.NamedTuple accepts Tensor[...] as a field annotation (it checks
        # callable()); a spec is never meant to be called.
        raise TypeError(f"[TS1815] {self} is a shape annotation, not a constructor")


class Tensor:
    """Annotation only: ``x: Tensor["B", 128, "f32"]``. Never instantiated.

    ``Tensor[...]`` marks a parameter or result of a native function as a tensor and gives its type:
    each item but the last dtype is a dim, an int (fixed), a symbol name (``"B"``) or a small
    expression over symbol names (``"2*B"``). ``Tensor[()]`` is a float32 scalar, ``Tensor["f64"]`` a
    float64 scalar.

    Args:
        items: the dims, then optionally the dtype as the last item: a name ("f64", "f32", "f16",
            "bf16", "i64", "i32", "i16", "i8", "u8", "bool", or the long torch names such as
            "float64") or a ``torch.dtype``; default dtype float32.
    Returns:
        A ``TensorSpec`` with ``shape`` (a tuple of ints and sympy expressions), ``dtype`` (a
        ``torch.dtype``), ``symbols()`` (the symbol names in order) and ``to_type()`` (the IR type).
    Raises:
        TypeError: when the dtype is not the last item, a dim is negative, a bool or cannot be
            parsed, or when ``Tensor(...)`` is called.
    Example:
        import torch
        import truestar
        from truestar import Tensor

        spec = Tensor["B", 128, "f64"]
        assert spec.dtype == torch.float64 and spec.shape[1] == 128
        assert spec.symbols() == ["B"] and str(spec) == "f64[B, 128]"
        assert Tensor[()].shape == () and Tensor[()].dtype == torch.float32
        assert str(Tensor["2*B"].shape[0]) == "2*B"
        try:
            Tensor("B")
            raise AssertionError("Tensor is an annotation, not a constructor")
        except TypeError:
            pass

        @truestar.native
        def scale(x: Tensor["B", 4, "f64"]) -> Tensor["B", 4, "f64"]:
            return x * 2.0

        y = scale(torch.ones(3, 4, dtype=torch.float64))
        assert torch.equal(y, torch.full((3, 4), 2.0, dtype=torch.float64))
    """

    def __init__(self, *a, **k):
        raise TypeError("[TS1815] truestar.Tensor is an annotation, write Tensor[\"B\", 128, \"f32\"]")

    def __class_getitem__(cls, items) -> TensorSpec:
        if not isinstance(items, tuple):
            items = (items,)
        dtype = torch.float32
        dims = list(items)
        if dims and isinstance(dims[-1], torch.dtype):
            dtype = check_native_dtype(dims.pop(), "Tensor[...]")
        elif dims and isinstance(dims[-1], str) and dims[-1] in DTYPES:
            dtype = DTYPES[dims.pop()]
        elif dims and isinstance(dims[-1], str) and looks_like_dtype(dims[-1]):
            dtype = native_dtype_of(dims.pop(), "Tensor[...]")
        if any(isinstance(d, str) and d in DTYPES for d in dims):
            raise TypeError(f"[TS1815] the dtype must be the last item of Tensor[...], got {items!r}")
        for d in dims:
            if isinstance(d, torch.dtype) or (isinstance(d, str) and looks_like_dtype(d)):
                native_dtype_of(d, "Tensor[...]")     # TS2190 or TS2191 instead of a symbolic dim named f8
                raise TypeError(f"[TS1815] the dtype must be the last item of Tensor[...], got {items!r}")
        return TensorSpec(tuple(parse_dim(d) for d in dims), dtype)
