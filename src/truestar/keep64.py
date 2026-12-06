"""Keep the float64 reference in float64 (TS018).

A model's own code often casts on purpose: Hugging Face RMSNorm computes in
``hidden_states.to(torch.float32)``, softmax takes ``dtype=torch.float32``, a head calls
``.float()``. In the float64 reference run those casts are downcasts, so from that point the
"float64" reference is float32 math and shares its rounding with a float32 backend, which then
looks exact where it is not.

``KeepFloat64`` is a dispatch mode for the reference run: an op that turns a float64 tensor into a
narrower floating dtype through a ``dtype`` argument (``_to_copy``, the dtype overloads of sum,
mean, softmax, cumsum and the like) gets float64 instead when the target is at least as precise as
the model's own dtype in epsilon and in range; a cast to a less precise dtype (fake quantization,
float16 in a bfloat16 model) is the model's meaning and stays. An op that then meets a float64 tensor and a narrower one gets both in float64 (exact).
In place copies into an existing narrower tensor keep their dtype and are counted. The check reruns
the reference without the mode if the kept run raises, and says so (TS018), before it would ever
fall back to a reference in the model's dtype (TS003).
"""

from __future__ import annotations

from collections import Counter
from typing import Dict

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_NARROW = (torch.float32, torch.float16, torch.bfloat16)
try:
    _NARROW = _NARROW + (torch.float8_e4m3fn, torch.float8_e5m2)
except AttributeError:  # older torch
    pass


def _has64(obj) -> bool:
    """True when obj is a float64 tensor or a list or tuple holding one."""
    if isinstance(obj, torch.Tensor):
        return obj.dtype == torch.float64
    if isinstance(obj, (list, tuple)):
        return any(_has64(x) for x in obj)
    return False


_FLOAT_OF_SIZE = {4: torch.float32, 2: torch.float16}


def _covers(dt: torch.dtype, model: torch.dtype) -> bool:
    """True when every value of the model dtype's format is as exact in ``dt``: an epsilon at most
    the model's, a largest finite value at least the model's and a smallest normal at most the
    model's. Epsilon alone called float16 at least as precise as bfloat16, though float16 overflows
    at 65504 where bfloat16 reaches 3.4e38."""
    a, m = torch.finfo(dt), torch.finfo(model)
    return a.eps <= m.eps and a.max >= m.max and a.tiny <= m.tiny


def _widen(obj):
    """obj with every floating tensor narrower than float64 widened to float64 (exact), in lists and
    tuples too; anything else as it is."""
    if isinstance(obj, torch.Tensor):
        return obj.to(torch.float64) if obj.dtype in _NARROW else obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(_widen(x) for x in obj)
    return obj


def _has_narrow(obj) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.dtype in _NARROW
    if isinstance(obj, (list, tuple)):
        return any(_has_narrow(x) for x in obj)
    return False


class KeepFloat64(TorchDispatchMode):
    """Keep the reference float64 through the model's own casts (module docstring).

    * A ``dtype=`` that narrows a float64 input to a dtype at least as precise as ``model_dtype``
      (``.float()`` in a float32 model, the float32 upcast of a bfloat16 model's RMSNorm) gets
      float64: that cast only says "compute this at least this precisely". A cast to a dtype less
      precise than the model's (``x.to(torch.bfloat16)`` in a float32 model: fake quantization, a
      half precision cache) is the model's meaning and is kept as written.
    * An op that meets a float64 tensor and a narrower floating one (a kept ``inv_freq.float()``
      times a ``position_ids.float()`` made from integers) gets both in float64; the narrow values
      widen exactly, so a kept narrow cast keeps its rounding. In place ops and copies are left as
      they are.

    ``kept``: op name -> casts kept in float64; ``narrow_kept``: op name -> casts narrower than the
    model dtype left as written; ``widened``: op name -> ops whose narrower operands were widened to
    meet a float64 one; ``narrowed``: op name -> places where the model's code needs a narrower dtype
    and the mode cannot widen it: in place copies and in place ops into a narrower tensor, ``out=``
    buffers of a narrower dtype, and ``view(dtype)`` bit tricks, whose float64 input is first
    rounded to the model's dtype (or the float of the view's size) so the bits mean what the model
    meant.
    """

    def __init__(self, model_dtype: torch.dtype = torch.float32):
        """Args:
            model_dtype: the model's working dtype; casts to a dtype less precise than it are kept.
        """
        super().__init__()
        self.model_dtype = model_dtype if model_dtype.is_floating_point else torch.float32
        self.kept: Counter = Counter()
        self.narrow_kept: Counter = Counter()
        self.widened: Counter = Counter()
        self.narrowed: Counter = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        """Run func, with the widening the class docstring describes.

        Args:
            func: the ATen overload being dispatched.
            types: the tensor subclasses taking part (unused).
            args: its positional arguments.
            kwargs: its keyword arguments, or None.
        Returns:
            what func returns.
        """
        kwargs = dict(kwargs or {})
        name = str(func.overloadpacket.__name__)
        dt = kwargs.get("dtype")
        if dt in _NARROW and _has64(args):
            if _covers(dt, self.model_dtype):
                kwargs["dtype"] = torch.float64
                self.kept[name] += 1
            else:
                self.narrow_kept[name] += 1
            return func(*args, **kwargs)
        if func is torch.ops.aten.copy_.default:
            if (len(args) >= 2 and isinstance(args[0], torch.Tensor) and args[0].dtype in _NARROW
                    and isinstance(args[1], torch.Tensor) and args[1].dtype == torch.float64):
                self.narrowed["copy_"] += 1
            return func(*args, **kwargs)
        if func is torch.ops.aten.view.dtype and isinstance(args[0], torch.Tensor) \
                and args[0].dtype == torch.float64:
            to = args[1]
            size = torch.empty((), dtype=to).element_size()
            if size < 8:
                # a bit trick of the model (x.view(torch.int32) on float32 values): the bits it
                # means are those of the narrower float of that size, not of a float64
                src = self.model_dtype if self.model_dtype.itemsize == size else _FLOAT_OF_SIZE.get(size)
                if src is not None:
                    self.narrowed["view"] += 1
                    return func(args[0].to(src), *args[1:], **kwargs)
            return func(*args, **kwargs)
        out = kwargs.get("out")
        if isinstance(out, torch.Tensor) and out.dtype in _NARROW and _has64(args):
            self.narrowed[name] += 1  # an out= buffer of a narrower dtype rounds the result
            return func(*args, **kwargs)
        if name.endswith("_") and args and isinstance(args[0], torch.Tensor) \
                and args[0].dtype in _NARROW and _has64(args[1:]):
            self.narrowed[name] += 1  # in place into a narrower tensor rounds the result
            return func(*args, **kwargs)
        inplace = name.endswith("_") or "out" in kwargs
        if not inplace and _has64(args) and _has_narrow(args):
            args = _widen(args)
            self.widened[name] += 1
        return func(*args, **kwargs)

    def summary(self) -> Dict[str, Dict[str, int]]:
        """The counts as a dict of op name to count: ``kept_float64``, ``narrow_kept``,
        ``widened`` and ``narrowed_in_place``."""
        return {"kept_float64": dict(self.kept), "narrow_kept": dict(self.narrow_kept),
                "widened": dict(self.widened), "narrowed_in_place": dict(self.narrowed)}
