"""Shadow runs for decision certificates: perturbed working precision runs and a streamed float64 run.

Two ways to run a model besides the plain run (docs/DECISIONS.md):

* :class:`Perturb` (a dispatch mode) gives every rounded op result a random relative error of one
  unit roundoff of its dtype, the size of the rounding a correct kernel makes. Ops that move data or
  select values (views, copies, gathers, max, ReLU) are exact and left alone. A few such runs show
  how far rounding can move each output: the spread of the runs estimates the standard deviation
  of the plain run's rounding error (stochastic arithmetic, CESTAC style).
* :func:`float64_run` runs a model in float64 one module at a time: each module's own parameters
  and buffers are widened just before it runs and put back right after, so the peak extra memory
  is one module's float64 weights, not a float64 copy of the model. Floating inputs are widened
  exactly. This is the reference a fragile decision is recomputed against.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from ..capture import map_tensors

UNIT_ROUNDOFF = {torch.float64: 2.0 ** -53, torch.float32: 2.0 ** -24,
                 torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8}

# Ops whose result is exact: data movement, selection, sign and comparison. Every other op that
# returns a floating tensor rounds, and gets a perturbation.
EXACT_OPS = frozenset("""
view _unsafe_view reshape expand expand_as permute transpose t unsqueeze squeeze slice select cat
stack clone copy copy_ detach alias contiguous embedding index_select gather index split
split_with_sizes unbind narrow as_strided lift_fresh zeros ones empty empty_like full arange
zeros_like ones_like full_like new_zeros new_ones new_empty new_full fill fill_ zero_ where
masked_fill masked_fill_ max min amax amin argmax argmin topk sort neg abs relu repeat roll flip
scatter index_put index_put_ constant_pad_nd pad triu tril eq ne lt gt le ge logical_not
logical_and logical_or bitwise_not bitwise_and bitwise_or scalar_tensor _local_scalar_dense
lift _to_dense unfold diagonal movedim squeeze_ unsqueeze_ t_ transpose_ view_as_real
view_as_complex resolve_conj resolve_neg sym_size sym_stride sym_numel sym_storage_offset
_reshape_alias select_scatter slice_scatter masked_select nonzero clamp clamp_min clamp_max sign
""".split())


def _is_float(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.is_floating_point()


def _input_dtype(args) -> Optional[torch.dtype]:
    for t in args:
        if _is_float(t):
            return t.dtype
    return None


class Perturb(TorchDispatchMode):
    """Give every rounded op result a random relative error of up to one unit roundoff.

    ``y -> y * (1 + u * r)`` with ``r`` uniform on [-1, 1], computed in float32 (float64 for float64
    results) and rounded back to the result's dtype, so a float16 or bfloat16 value moves to a
    neighbour about half the time, as a rounding in the other direction would. float64 results are
    left alone (they are the reference precision). ``generator`` makes the runs reproducible.
    ``counts`` (op name -> perturbed results) is filled for the report and for tests.

    Args:
        generator: CPU generator the uniform draws come from.
        scale: multiplier on the unit roundoff (1.0 is one unit roundoff).
    """

    POOL = 1 << 22  # uniform draws generated once per run; each op takes a slice at a random offset

    def __init__(self, generator: torch.Generator, scale: float = 1.0):
        super().__init__()
        self.g = generator
        self.scale = float(scale)
        self.counts: Dict[str, int] = {}
        self._pool: Dict[torch.device, torch.Tensor] = {}

    def _draws(self, n: int, device) -> torch.Tensor:
        """n draws uniform on [-1, 1]: a slice of a pool at a random offset (fresh draws when n is
        larger than the pool). Generating fresh draws for every op result made a shadow run of a
        1.1B model 4.8x a plain run on the CPU (an early run, 11-30); with the pool and the float64
        factor it is 6.3x (cert_tinyllama_bf16_v3.json)."""
        if n > self.POOL // 2:
            return (2.0 * torch.rand(n, generator=self.g, dtype=torch.float32) - 1.0).to(device)
        pool = self._pool.get(device)
        if pool is None:
            pool = (2.0 * torch.rand(self.POOL, generator=self.g, dtype=torch.float32) - 1.0).to(device)
            self._pool[device] = pool
        off = int(torch.randint(0, self.POOL - n + 1, (1,), generator=self.g))
        return pool[off:off + n]

    def _noise(self, t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.float64 or t.dtype not in UNIT_ROUNDOFF or t.numel() == 0:
            return t
        u = UNIT_ROUNDOFF[t.dtype] * self.scale
        r = self._draws(t.numel(), t.device).view(t.shape)
        # y * (1 + u r), not y + u y r: an infinite y (a -inf attention mask) must stay infinite;
        # the sum form gives inf - inf = NaN (11-30, every eager attention shadow was NaN). The
        # factor is formed in float64: in float32, 1 + 2^-24 r rounds to 1 or 1 - 2^-24 (one sided)
        return (t.double() * (1.0 + u * r.double())).to(t.dtype)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func.overloadpacket.__name__
        if name in EXACT_OPS or name.endswith("_") and name[:-1] in EXACT_OPS:
            return out
        if name == "_to_copy":
            src = _input_dtype(args)
            dst = out.dtype if _is_float(out) else None
            # a widening or same dtype copy is exact; a narrowing one rounds
            if src is None or dst is None or UNIT_ROUNDOFF.get(dst, 0) <= UNIT_ROUNDOFF.get(src, 0):
                return out
        if name.endswith("_") and isinstance(out, torch.Tensor):
            # in place op: perturb the written tensor in place so aliases see it
            if _is_float(out) and out.dtype != torch.float64:
                with torch.no_grad():
                    out.copy_(self._noise(out))
                self.counts[name] = self.counts.get(name, 0) + 1
            return out

        def one(t):
            if _is_float(t) and t.dtype != torch.float64:
                self.counts[name] = self.counts.get(name, 0) + 1
                return self._noise(t)
            return t

        return map_tensors(out, one)


def _flat(obj) -> list:
    if isinstance(obj, (list, tuple)):
        return [t for x in obj for t in _flat(x)]
    return [obj]


class Float64Error(RuntimeError):
    """The float64 reference run produced a floating result that is not float64 (an op the guard
    could not keep in float64), so it would not be a float64 answer.

    Args:
        args: the message, as for RuntimeError.
    """

    code = "TS005"


_PAUSED = threading.local()  # per thread: pausing in one thread never turns the guard off in another


def _paused() -> int:
    return getattr(_PAUSED, "n", 0)


@contextlib.contextmanager
def narrowing_allowed():
    """Inside a :class:`Float64Guard`, let ops round to narrower dtypes on purpose (format
    emulation in ``truestar.errbudget``)."""
    _PAUSED.n = _paused() + 1
    try:
        yield
    finally:
        _PAUSED.n = _paused() - 1


class Float64Guard(TorchDispatchMode):
    """Keep a reference run in float64 although the model's own code narrows on purpose.

    Model code often casts inside forward (an RMSNorm computing ``x.to(torch.float32)``, a softmax
    with ``dtype=torch.float32``, rotary angles via ``.float()``); with float64 weights and inputs
    those casts would silently make the reference float32 in places. Every op given a floating
    ``dtype`` other than float64 gets float64 instead (``rewritten`` counts them), and any floating
    result that is still not float64 raises :class:`Float64Error` naming the op (``strict``) or is
    counted in ``narrowed``. Constants made in Python code (an op with no floating input, such as
    ``torch.tensor(0.5)``) are widened and counted in ``widened``. Inside :func:`narrowing_allowed`
    the guard passes every op through unchanged.

    Args:
        strict: raise :class:`Float64Error` on a narrow result instead of only counting it.
    """

    def __init__(self, strict: bool = True):
        super().__init__()
        self.strict = strict
        self.rewritten: Dict[str, int] = {}
        self.narrowed: Dict[str, int] = {}
        self.widened: Dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        name = func.overloadpacket.__name__
        if _paused():
            return func(*args, **kwargs)
        dt = kwargs.get("dtype")
        if isinstance(dt, torch.dtype) and dt.is_floating_point and dt != torch.float64:
            kwargs["dtype"] = torch.float64
            self.rewritten[name] = self.rewritten.get(name, 0) + 1
        out = func(*args, **kwargs)
        bad = [t for t in (out if isinstance(out, (tuple, list)) else [out])
               if _is_float(t) and t.dtype != torch.float64]
        if bad and name in EXACT_OPS:
            # data movement is exact, except into a narrow tensor: copy_, index_put_, masked_fill_,
            # scatter_ of float64 values into a bfloat16 buffer (a preallocated cache) round them
            wide_in = any(_is_float(a_) and a_.dtype == torch.float64
                          for a_ in _flat(list(args)[1:]) + _flat(list(kwargs.values())))
            if not wide_in:
                return out  # a narrow value is flagged where it is computed with
        if bad and (name in ("lift_fresh", "lift_fresh_copy", "lift", "scalar_tensor")
                    or not any(_is_float(a) for a in _flat(args) + _flat(list(kwargs.values())))):
            # a constant made in Python code (torch.tensor(0.5) is lift_fresh, a scalar_tensor):
            # no floating input was narrowed; widen it, it then meets float64 values only
            self.widened[name] = self.widened.get(name, 0) + 1
            return map_tensors(out, lambda t: t.double() if _is_float(t) else t)
        if bad:
            self.narrowed[name] = self.narrowed.get(name, 0) + 1
            if self.strict:
                raise Float64Error(f"decisions: the float64 reference ran {name} with a {bad[0].dtype} result; "
                                   "it is not a float64 answer (a parameter, buffer or constant outside the "
                                   "model's modules is not float64)")
        return out


def _widen(obj: Any) -> Any:
    return map_tensors(obj, lambda t: t.double() if _is_float(t) else t)


@contextlib.contextmanager
def streamed_float64(model: nn.Module):
    """Within the block, ``model`` computes in float64 while holding at most one module's float64
    weights at a time (a module that owns parameters widens its whole subtree's parameters and
    buffers just before it runs and restores the originals right after). The originals are the same
    tensor objects afterwards. Run under :class:`Float64Guard` too: casts inside the model's code
    are not weights. Inputs are not widened.

    Args:
        model: the module; hooks are added to every submodule that owns parameters or buffers
            and removed on exit.
    """
    handles = []
    saved: Dict[int, List[Tuple[Any, str, torch.Tensor]]] = {}

    def own(mod: nn.Module):
        items = [(mod._parameters, k) for k, v in mod._parameters.items() if v is not None]
        items += [(mod._buffers, k) for k, v in mod._buffers.items() if v is not None]
        return items

    def pre(mod, args, kwargs=None):
        # the whole subtree: a module may read a child's weights without calling the child
        # (nn.MultiheadAttention reads out_proj.weight)
        keep = []
        for t in list(mod.parameters()) + list(mod.buffers()):
            if _is_float(t) and t.dtype != torch.float64:
                keep.append((t, t.data))
                t.data = t.data.double()
        saved.setdefault(id(mod), []).append(keep)

    def post(mod, args, out):
        stack = saved.get(id(mod))
        if stack:
            for t, data in stack.pop():
                t.data = data
        return out

    try:
        for m in model.modules():
            if own(m):
                handles.append(m.register_forward_pre_hook(pre))
                handles.append(m.register_forward_hook(post))
        yield model
    finally:
        for h in handles:
            h.remove()
        for stack in saved.values():
            while stack:
                for t, data in stack.pop():
                    t.data = data


def float64_run(model: nn.Module, args: Tuple, kwargs: Optional[Dict[str, Any]] = None) -> Any:
    """``model(*args, **kwargs)`` computed in float64, streamed module by module (see
    :func:`streamed_float64`), under :class:`Float64Guard` (the model's own narrowing casts are
    kept in float64; anything left narrower raises). Floating inputs are widened exactly.

    Args:
        model: the module; its weights are back in their own dtype afterwards.
        args: positional inputs.
        kwargs: keyword inputs, or None.

    Returns:
        the model output, computed without autograd. Raises :class:`Float64Error` when a floating
        result is not float64.
    """
    kwargs = kwargs or {}
    with torch.no_grad(), streamed_float64(model), Float64Guard(strict=True):
        return model(*_widen(args), **_widen(kwargs))
