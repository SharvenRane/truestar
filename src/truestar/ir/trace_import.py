"""Import a model that torch.export cannot trace: run it once on the example inputs and record the
torch calls it makes (import03, 2026-11-30).

torch.export traces with symbolic values, so a Python ``if`` on a tensor's value (Longformer's
``if is_global_attn:``) or a torch.export failure inside one call stops it, and nothing is imported.
``import_traced`` runs the model eagerly instead, under a torch function mode that records every
torch call with the real tensors it got, into a straight line graph (no Python control flow is left:
the branches the example took are the ones recorded). That graph is exported and imported through
the ordinary path (``import_module``), so every op rule, shape check and float64 bar is the same.

A read of tensor values into Python (``item``, ``bool(t)``, ``int(t)``, ``tolist``, ``numpy``,
``torch.equal``, ``x in t``) is a **decision**: the trace depends on its value. It is never baked in
silently. The tensor read becomes an extra output of the program, and the result is a ProgramChain
with a ``guarded`` stage: after every run the host compares each decision with the value the trace
saw, in order. A different value selects another traced program whose decisions agree (pass more
example inputs with ``examples=``); when none was traced the call is refused (TS1771) naming the
line and both values, before any output is returned. Reads of floating point values are refused at
import (TS1772): a value that changes with every input cannot select a program. A tensor that the
trace cannot place (not an input, weight, buffer, module attribute or result of a recorded call) is
refused (TS1773), because the trace cannot tell whether it depends on the inputs.

The recorded graph holds every size as a number, so a traced import has fixed input shapes (TS1775
for ``dynamic_shapes``). The host read between runs cannot be captured in a CUDA graph (TS1774).
``import_module`` uses this path only when torch.export fails and no ``dynamic_shapes`` were asked.
"""

from __future__ import annotations

import contextlib
import inspect
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree

from .core import UnsupportedOpError

# Calls whose Python result is read from tensor values. name -> how the read tensor is formed
_READS = {"item", "__bool__", "__int__", "__float__", "__index__", "__complex__", "tolist", "numpy", "__array__",
          "is_nonzero", "equal", "allclose", "__contains__"}
# Calls that only look at metadata (sizes, dtype, device, layout): never recorded
_META = {"size", "dim", "ndimension", "numel", "nelement", "stride", "storage_offset", "is_contiguous",
         "is_floating_point", "is_complex", "is_signed", "element_size", "data_ptr", "get_device", "__len__",
         "__repr__", "__str__", "__format__", "__hash__", "__reduce_ex__", "__deepcopy__", "has_names",
         "is_same_size", "is_inference", "is_shared", "is_pinned", "untyped_storage", "storage", "_is_view",
         "__dlpack_device__", "requires_grad_", "retain_grad", "register_hook", "__setstate__", "__getstate__",
         "_typed_storage", "dim_order", "is_set_to"}
_META_ATTRS = {"shape", "dtype", "device", "ndim", "layout", "requires_grad", "is_cuda", "is_cpu", "is_meta",
               "is_sparse", "is_quantized", "is_leaf", "grad_fn", "names", "itemsize", "nbytes", "is_mkldnn",
               "is_nested", "is_xpu", "is_mps", "_version", "grad", "_base", "output_nr", "is_mps"}


def _code(err: UnsupportedOpError, code: str) -> UnsupportedOpError:
    """The error with its TS code set."""
    err.code = code
    return err


def _where() -> str:
    """The innermost frame outside torch and truestar: the model line that made the call."""
    torch_dir = os.path.dirname(torch.__file__) + os.sep      # not torchvision's folder, whose name starts alike
    here = os.path.dirname(os.path.dirname(__file__)) + os.sep
    for fr in inspect.stack(context=1)[2:]:
        f = fr.filename
        if f.startswith(torch_dir) or f.startswith(here) or "<frozen" in f or f.endswith("contextlib.py"):
            continue
        line = (fr.code_context or [""])[0].strip()
        return f"{os.path.basename(f)}:{fr.lineno} in {fr.function}: `{line}`"
    return "an unknown line"


def _name_of(func) -> str:
    """The name of a torch callable; a property getter as '<attribute>.__get__'."""
    n = getattr(func, "__name__", "")
    if n == "__get__":
        return getattr(getattr(func, "__self__", None), "__name__", "") + ".__get__"
    return n


def _is_method(func) -> bool:
    """True when ``func`` is a method of torch.Tensor (recorded as a call_method node)."""
    n = getattr(func, "__name__", None)
    return bool(n) and getattr(torch.Tensor, n, None) is func


class _Recorder(TorchFunctionMode):
    """Runs every torch call for real and records it into ``self.graph``."""

    def __init__(self, root: torch.nn.Module, model: torch.nn.Module, inputs: Sequence[torch.Tensor]):
        """Placeholders for the inputs; the model's weights, buffers and tensor attributes by identity."""
        super().__init__()
        self.graph = torch.fx.Graph()
        self.root, self.model = root, model
        self.nodes: Dict[int, torch.fx.Node] = {}
        self.keep: List[Any] = []                   # every tensor seen stays alive, so an id is never reused
        self.decisions: List[Dict[str, Any]] = []
        self.counts: List[Any] = []        # (call, traced count) of each fixed count form, in order
        self.where_reads: List[str] = []
        self.consts = 0
        for i, x in enumerate(inputs):
            if not isinstance(x, torch.Tensor):
                raise UnsupportedOpError(f"input {i} is a {type(x).__name__}; only tensor inputs are supported",
                                         code="TS023")
            self.nodes[id(x)] = self.graph.placeholder(f"arg{i}")
            self.keep.append(x)
        self.named: Dict[int, str] = {}
        for n, t in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False)):
            self.named.setdefault(id(t), "m." + n)
        self.attrs: Dict[int, torch.Tensor] = {}
        for mod in model.modules():                  # plain tensor attributes (not registered): constants
            for v in vars(mod).values():
                # a tensor attribute, or tensors held in a list, tuple or dict attribute (torchvision's
                # anchor generator keeps its cell anchors in a list): constants of the module
                for t in pytree.tree_leaves(v) if isinstance(v, (list, tuple, dict)) else [v]:
                    if isinstance(t, torch.Tensor):
                        self.attrs[id(t)] = t

    # ------------------------------------------------------------------ tensors to nodes
    def node(self, t: torch.Tensor, func_name: str) -> torch.fx.Node:
        """The graph node of tensor ``t``: recorded, a weight or buffer, a module attribute, else TS1773."""
        k = id(t)
        if k in self.nodes:
            return self.nodes[k]
        if k in self.named:
            n = self.graph.get_attr(self.named[k])
        elif k in self.attrs:
            n = self._const(t)
        else:
            raise _code(UnsupportedOpError(
                f"[TS1773] a tensor that is not an input, weight, buffer, module attribute or the result of a "
                f"recorded call reaches {func_name} at {_where()}; the trace cannot tell whether it depends on "
                "the inputs, so nothing is imported"), "TS1773")
        self.nodes[k] = n
        self.keep.append(t)
        return n

    def _const(self, t: torch.Tensor) -> torch.fx.Node:
        """A module attribute tensor as a buffer of the recorded graph."""
        name = f"_ts_const{self.consts}"
        self.consts += 1
        self.root.register_buffer(name, t.detach().clone(), persistent=False)
        return self.graph.get_attr(name)

    def _args(self, value, func_name: str):
        """``value`` with every tensor replaced by its node, and a Python type given as a dtype
        (``dtype=int``, which torch reads as int64) as the torch dtype, which the graph can print."""
        def one(v):
            if isinstance(v, torch.Tensor):
                return self.node(v, func_name)
            return _PY_DTYPES.get(v, v) if isinstance(v, type) else v
        return pytree.tree_map(one, value)

    # ------------------------------------------------------------------ the mode
    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Run the call for real and record it (metadata calls pass through, reads are decisions)."""
        kwargs = kwargs or {}
        name = _name_of(func)
        if name in _META or (name.endswith(".__get__") and name[:-8] in _META_ATTRS):
            return func(*args, **kwargs)
        if name in _READS:
            return self._read(func, name, args, kwargs)
        out = func(*args, **kwargs)
        has_tensor = any(isinstance(v, torch.Tensor) for v in pytree.tree_leaves((args, kwargs)))
        if name == "__iter__":                     # iterating a tensor: its rows, recorded as unbind
            rows = list(out)
            parent = self.graph.call_method("unbind", (self.node(args[0], name), 0))
            for i, r in enumerate(rows):
                self._bind(r, self.graph.call_function(_getitem, (parent, i)))
            return iter(rows)
        leaves = pytree.tree_leaves(out)
        if name == "__setitem__" and has_tensor:     # x[i] = v: an in place write, recorded as written
            a, k = self._args(args, name), self._args(kwargs, name)
            self.graph.call_function(_setitem, tuple(a))
            return out
        if not any(isinstance(v, torch.Tensor) for v in leaves):
            return out          # a Python value computed from metadata only (sizes, dtypes)
        if name in _SIZE_FROM_TENSOR:
            # a size given as a tensor (Longformer: torch.arange(num_global.max())): the value is read
            # into the size, so it is a decision, checked on every run, and the graph gets the number
            args, kwargs = self._sizes_read(name, args, kwargs)
        a, k = self._args(args, name), self._args(kwargs, name)
        if name in ("empty", "new_empty") and isinstance(out, torch.Tensor) \
                and not (out.is_floating_point() or out.is_complex()):
            # an integer or bool torch.empty: torch leaves the values unset and any value is one torch
            # may give, so the graph holds zeros (torchvision fills such a scalar right after: empty((), ..).fill_)
            k = {kk: v for kk, v in k.items() if kk != "memory_format"}
            n = (self.graph.call_function(torch.zeros, tuple(a), k) if name == "empty"
                 else self.graph.call_method("new_zeros", tuple(a), k))
            self._bind_result(out, n, name)
            return out
        fixed = _fixed_count_form(name, args, kwargs, out)
        if fixed is not None:          # nonzero, x[mask], masked_select, unique: the traced count, checked
            fn, extra = fixed
            if extra:
                self.counts.append((name, extra))
            n = self.graph.call_function(fn, tuple(a[:1] if fn is _fixed_unique else a) + extra)
            self._bind_result(out, n, name)
            return out
        if name.endswith(".__get__"):
            n = self.graph.call_function(getattr, (a[0], name[:-8]))
        elif _is_method(func):
            n = self.graph.call_method(name, tuple(a), k)
        else:
            n = self.graph.call_function(func, tuple(a), k)
        if _value_sized(name, args, kwargs):
            out_pinned = self._pin(out, n)
            if out_pinned is not None:
                return out
        self._bind_result(out, n, name)
        return out

    def _constant(self, t: torch.Tensor) -> bool:
        """True when ``t`` was recorded from Python values only: no input, weight, buffer or module
        attribute among the calls that made it."""
        n = self.nodes.get(id(t))
        if n is None:
            return False
        todo, seen = [n], set()
        while todo:
            x = todo.pop()
            if x in seen:
                continue
            seen.add(x)
            if x.op in ("placeholder", "get_attr"):
                return False
            todo.extend(x.all_input_nodes)
        return True

    def _sizes_read(self, name, args, kwargs):
        """``args`` and ``kwargs`` with every one element integer tensor in a size position replaced by
        its Python value, each recorded as a decision (the program is valid for that value only)."""
        skip = _SIZE_FROM_TENSOR[name]
        where = _where()

        def one(v):
            if isinstance(v, torch.Tensor) and v.numel() == 1 and not (v.is_floating_point() or v.is_complex()):
                self.decisions.append({"node": self.node(v, name), "value": v.detach().clone(), "where": where,
                                       "read": f"{name} size"})
                return int(v.item()) if v.dtype != torch.bool else bool(v.item())
            return v
        args = tuple(v if i in skip else pytree.tree_map(one, v) for i, v in enumerate(args))
        kwargs = {kk: (v if kk in skip else pytree.tree_map(one, v)) for kk, v in kwargs.items()}
        return args, kwargs

    def _pin(self, out, n: torch.fx.Node):
        """A result whose size is a count of the input's values (nonzero, a boolean mask index): the
        replayed graph checks each size against the traced one (torch._check, ``_pinned``), so
        torch.export knows it and the importer keeps the check as a require."""
        if isinstance(out, torch.Tensor):
            self._bind(out, self.graph.call_function(_pinned, (n, tuple(int(d) for d in out.shape))))
            return out
        if isinstance(out, (tuple, list)) and all(isinstance(v, torch.Tensor) for v in out):
            for i, v in enumerate(out):
                got = self.graph.call_function(_getitem, (n, i))
                self._bind(v, self.graph.call_function(_pinned, (got, tuple(int(d) for d in v.shape))))
            return out
        return None

    def _bind(self, t: torch.Tensor, n: torch.fx.Node):
        """Map a result tensor to its node; an operand an in place call returns keeps its first node."""
        if id(t) in self.nodes:        # an in place call returns its operand: reads keep the first node
            return
        self.nodes[id(t)] = n
        self.keep.append(t)

    def _bind_result(self, out, n: torch.fx.Node, name: str):
        """Map every tensor of a call's result to a node (getitem nodes for tuples and lists)."""
        if isinstance(out, torch.Tensor):
            if id(out) in self.nodes and name.endswith("_"):
                self.nodes[id(out)] = n     # x.add_(y): later reads see the call (same tensor when replayed)
                return
            self._bind(out, n)
            return
        if isinstance(out, (tuple, list)):
            for i, v in enumerate(out):
                if isinstance(v, torch.Tensor):
                    self._bind(v, self.graph.call_function(_getitem, (n, i)))
                elif isinstance(v, (tuple, list)) and any(isinstance(w, torch.Tensor) for w in pytree.tree_leaves(v)):
                    self._bind_result(v, self.graph.call_function(_getitem, (n, i)), name)
            return
        raise _code(UnsupportedOpError(f"[TS1773] {name} at {_where()} returned tensors inside a "
                                       f"{type(out).__name__}, which the trace cannot follow"), "TS1773")

    def _read(self, func, name, args, kwargs):
        """A read of tensor values into Python: record the tensor read as a decision."""
        out = func(*args, **kwargs)
        where = _where()
        t = args[0]
        if name in ("equal", "allclose"):
            a, b = args[0], args[1]
            if a.shape != b.shape and name == "equal":
                return out                 # decided by the shapes alone
            with torch._C.DisableTorchFunction():
                if name == "equal":
                    val = torch.eq(a, b).all()
                    expr = (torch.eq, (a, b))
                else:
                    rtol = kwargs.get("rtol", args[2] if len(args) > 2 else 1e-5)
                    atol = kwargs.get("atol", args[3] if len(args) > 3 else 1e-8)
                    nan = kwargs.get("equal_nan", args[4] if len(args) > 4 else False)
                    val = torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=nan).all()
            if name == "equal":
                n = self.graph.call_method("all", (self.graph.call_function(torch.eq, (self.node(a, name),
                                                                                        self.node(b, name))),))
            else:
                n = self.graph.call_method("all", (self.graph.call_function(
                    torch.isclose, (self.node(a, name), self.node(b, name)),
                    {"rtol": rtol, "atol": atol, "equal_nan": nan}),))
            self.decisions.append({"node": n, "value": val.detach().clone(), "where": where, "read": name})
            return out
        if name == "__contains__":
            x = args[1]
            with torch._C.DisableTorchFunction():
                val = (t == x).any()
            xn = self.node(x, name) if isinstance(x, torch.Tensor) else x
            n = self.graph.call_method("any", (self.graph.call_function(_eq, (self.node(t, name), xn)),))
            self.decisions.append({"node": n, "value": val.detach().clone(), "where": where, "read": name})
            return out
        if self._constant(t):
            # a value built from Python numbers only (torchvision's pooler: 2 ** float(torch.tensor(s).log2()
            # .round())): the same for every input, so it is part of the program, not a decision
            return out
        if t.is_floating_point() or t.is_complex():
            raise _code(UnsupportedOpError(
                f"[TS1772] {where} reads floating point tensor values into Python ({name}); a traced import "
                "turns such a read into a check that the value is the one the example gave, and a floating "
                "point value differs for nearly every input. Keep the value a tensor in the model "
                "(torch.where instead of a Python if, a tensor scale instead of .item())"), "TS1772")
        self.decisions.append({"node": self.node(t, name), "value": t.detach().clone(), "where": where,
                               "read": name})
        return out


# Python types torch takes as dtypes (transformers 5.25's Qwen4 exp: torch.tensor(0, dtype=int)); a
# recorded graph prints a dtype argument, and a class does not print as code
_PY_DTYPES = {int: torch.int64, float: torch.float64, bool: torch.bool, complex: torch.complex128}


def _getitem(x, i):
    """x[i] (a recorded indexing of a call's result)."""
    return x[i]


# calls that take sizes and accept a one element tensor for one: name -> argument positions and
# keywords that are not sizes (the tensor a method is called on, a fill value, dtype and device)
_NOT_SIZES = {"dtype", "device", "layout", "pin_memory", "requires_grad", "generator", "out", "memory_format"}
_SIZE_FROM_TENSOR = {
    "arange": _NOT_SIZES, "zeros": _NOT_SIZES, "ones": _NOT_SIZES, "empty": _NOT_SIZES, "eye": _NOT_SIZES,
    "full": _NOT_SIZES | {1, "fill_value"}, "linspace": _NOT_SIZES,
    "new_zeros": _NOT_SIZES | {0}, "new_ones": _NOT_SIZES | {0}, "new_empty": _NOT_SIZES | {0},
    "new_full": _NOT_SIZES | {0, 2, "fill_value"},
    "narrow": _NOT_SIZES | {0, 1, "dim"},
}

# calls whose result size is a count of the input's values
_SIZED_BY_VALUES = {"nonzero", "argwhere", "masked_select", "unique", "unique_consecutive", "_unique", "_unique2"}


def _value_sized(name: str, args, kwargs) -> bool:
    """True for a call whose result size depends on tensor values: nonzero and its kind, a boolean
    mask index ``x[mask]``, and repeat_interleave with a tensor of counts."""
    if name in _SIZED_BY_VALUES:
        return True
    if name == "__getitem__" and len(args) > 1:
        return any(isinstance(i, torch.Tensor) and i.dtype in (torch.bool, torch.uint8)
                   for i in pytree.tree_leaves(args[1]))
    if name == "repeat_interleave":
        reps = kwargs.get("repeats", args[1] if len(args) > 1 else None)
        return isinstance(reps, torch.Tensor) and reps.numel() > 1
    return False


# the text of the require a traced count writes (run_guarded and compile_growing read it)
COUNT_FIXED = "the traced import fixed that count"


def _count_checked(keep: torch.Tensor, n: int, what: str) -> torch.Tensor:
    """The stable order that puts the True entries of the flat ``keep`` first, cut to the ``n`` the
    trace counted; a ``require`` (TS505) stops the program when this input keeps another count."""
    from .require import require
    count = keep.to(torch.int64).sum()
    ok = require(count == n, f"{what} selected {n} entries in the traced example and another number "
                             f"for this input; {COUNT_FIXED}, import it again with "
                             "this input (or pass it in examples=)")
    order = torch.argsort(torch.logical_not(keep).to(torch.int8), stable=True)[:n]
    return torch.where(ok, order, order)        # the order reads the check, so it is kept and runs first


def _coords(flat: torch.Tensor, shape) -> torch.Tensor:
    """[n, len(shape)] coordinates of row major flat positions."""
    if not len(shape):
        return flat.new_zeros((flat.shape[0], 0))
    return torch.stack(torch.unravel_index(flat, tuple(shape)), -1)


def _fixed_nonzero(x, n, *, as_tuple=False):
    """torch.nonzero with the traced count ``n`` (the count is checked on every run)."""
    rows = _coords(_count_checked((x != 0).reshape(-1), n, "torch.nonzero"), x.shape)
    return tuple(rows.unbind(-1)) if as_tuple else rows


def _fixed_mask_index(x, index, n):
    """x[mask] and x[:, ..., mask] with the traced count ``n`` of True entries."""
    parts = index if isinstance(index, tuple) else (index,)
    lead = 0
    while lead < len(parts) and isinstance(parts[lead], slice) and parts[lead] == slice(None):
        lead += 1
    mask = parts[lead]
    rows = _coords(_count_checked(mask.reshape(-1).to(torch.bool), n, "x[mask]"), mask.shape)
    return x[(slice(None),) * lead + tuple(rows.unbind(-1)) + tuple(parts[lead + 1:])]


def _fixed_masked_select(x, mask, n):
    """torch.masked_select with the traced count ``n``."""
    x, mask = torch.broadcast_tensors(x, mask)
    return x.reshape(-1)[_count_checked(mask.reshape(-1), n, "torch.masked_select")]


def _fixed_unique(x, n):
    """torch.unique(x) (sorted, flattened, values only) with the traced count ``n`` of distinct values:
    a stable sort, the first entry of each run of equal values kept (the count checked)."""
    s = torch.sort(x.reshape(-1), stable=True).values
    first = torch.cat([torch.ones_like(s[:1], dtype=torch.bool), s[1:] != s[:-1]])
    return s[_count_checked(first, n, "torch.unique")]


def _unique_values_only(args, kwargs) -> bool:
    """True for torch.unique / Tensor.unique asked for its sorted values only (no inverse, counts or dim)."""
    sort = kwargs.get("sorted", args[1] if len(args) > 1 else True)
    rest = [kwargs.get(k, args[i] if len(args) > i else d) for i, k, d in
            ((2, "return_inverse", False), (3, "return_counts", False), (4, "dim", None))]
    return (sort is True and rest == [False, False, None] and len(args) <= 5
            and not set(kwargs) - {"sorted", "return_inverse", "return_counts", "dim"})


def _fixed_count_form(name: str, args, kwargs, out):
    """(function, extra args) recording a value sized call in a fixed count form, or None."""
    if name == "unique" and isinstance(out, torch.Tensor) and not out.is_floating_point()             and _unique_values_only(args, kwargs):
        return (_fixed_unique, (int(out.shape[0]),))
    if any(k not in ("as_tuple",) for k in kwargs):
        return None
    if name in ("roi_align", "roi_align.default") and len(args) == 7 and not kwargs and isinstance(args[5], int) \
            and args[5] > 0 and isinstance(out, torch.Tensor):
        return (_roi_align_ops, ())     # torchvision.ops.roi_align with a fixed sample grid, from plain tensor ops
    if name in ("nms", "nms.default") and len(args) == 3 and isinstance(out, torch.Tensor) and not kwargs:
        return (_fixed_nms, (int(out.shape[0]),))       # torchvision.ops.nms: the kept count, checked
    if name == "where" and len(args) == 1 and isinstance(out, tuple):      # torch.where(cond): nonzero as a tuple
        return (_nonzero_cols, (int(out[0].shape[0]) if out else 0,))
    if name in ("nonzero", "argwhere") and isinstance(out, (torch.Tensor, tuple)):
        if kwargs.get("out") is not None:
            return None
        n = out.shape[0] if isinstance(out, torch.Tensor) else (out[0].shape[0] if out else 0)
        if name == "argwhere" or not kwargs.get("as_tuple", len(args) > 1 and args[1] is True):
            return (_nonzero_rows, (int(n),))
        return (_nonzero_cols, (int(n),))
    if name == "masked_select" and isinstance(out, torch.Tensor):
        return (_fixed_masked_select, (int(out.shape[0]),))
    if name == "__getitem__" and len(args) == 2 and isinstance(out, torch.Tensor):
        parts = args[1] if isinstance(args[1], tuple) else (args[1],)
        masks = [i for i, p in enumerate(parts) if isinstance(p, torch.Tensor) and p.dtype == torch.bool]
        lead = masks[0] if len(masks) == 1 else -1
        if lead >= 0 and all(isinstance(p, slice) and p == slice(None) for p in parts[:lead]) and not any(
                isinstance(p, torch.Tensor) for p in parts[lead + 1:]):
            n = int(parts[lead].sum())
            return (_fixed_mask_index, (n,))
    return None


def _fixed_nms(boxes, scores, iou_threshold, n):
    """Greedy non maximum suppression (torchvision.ops.nms) from plain tensor ops, with the traced count
    ``n`` of kept boxes (checked on every run). Boxes in decreasing score order (stable on ties); box j
    is dropped when a kept box before it overlaps it with IoU > ``iou_threshold``, the IoU written as
    torchvision's kernel writes it (no +1 on widths). One loop step per box: step i drops what box i
    suppresses when box i is still kept. Returns the kept indices in decreasing score order."""
    k = boxes.shape[0]
    order = torch.argsort(scores, descending=True, stable=True)
    b = boxes.index_select(0, order)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    area = (x2 - x1) * (y2 - y1)
    w = (torch.minimum(x2[:, None], x2[None, :]) - torch.maximum(x1[:, None], x1[None, :])).clamp(min=0)
    h = (torch.minimum(y2[:, None], y2[None, :]) - torch.maximum(y1[:, None], y1[None, :])).clamp(min=0)
    inter = w * h
    iou = inter / (area[:, None] + area[None, :] - inter)
    idx = torch.arange(k, device=boxes.device)
    sup = (iou > iou_threshold) & (idx[None, :] > idx[:, None])

    def cond(i, keep):
        return i < k

    def body(i, keep):
        row = sup.index_select(0, i.reshape(1)).reshape(k)
        mine = keep.index_select(0, i.reshape(1))
        return i + 1, keep & torch.logical_not(row & mine)

    _, keep = torch._higher_order_ops.while_loop(cond, body, (torch.zeros((), dtype=torch.int64, device=boxes.device),
                                                              torch.ones(k, dtype=torch.bool, device=boxes.device)))
    return order.index_select(0, _count_checked(keep, n, "torchvision.ops.nms"))


def _roi_align_ops(x, rois, spatial_scale, pooled_h, pooled_w, sampling_ratio, aligned):
    """torchvision.ops.roi_align with a fixed ``sampling_ratio`` from plain tensor ops (gathers on the
    flattened feature map), with the sample positions, the clamps at the borders and the bilinear weights
    written as torchvision's kernel writes them: ``(start + p * bin) + ((s + 0.5) * bin) / grid``, a sample
    outside ``[-1, size]`` adds nothing, the low corner is the truncated position, and the average divides
    by ``grid * grid``. ``rois`` is ``[K, 5]`` (image index, x1, y1, x2, y2); the result ``[K, C, ph, pw]``."""
    n, c, height, width = x.shape
    k = rois.shape[0]
    off = 0.5 if aligned else 0.0
    dt = x.dtype
    bi = rois[:, 0].to(torch.int64)
    starts = [rois[:, j] * spatial_scale - off for j in (1, 2, 3, 4)]
    x1, y1, x2, y2 = starts
    rw, rh = x2 - x1, y2 - y1
    if not aligned:
        rw, rh = rw.clamp(min=1.0), rh.clamp(min=1.0)
    grid = float(sampling_ratio)

    def axis(start, extent, pooled, size):
        bin_ = extent / pooled
        p = torch.arange(pooled, device=x.device).to(dt)
        s = torch.arange(sampling_ratio, device=x.device).to(dt)
        pos = (start[:, None, None] + p[None, :, None] * bin_[:, None, None]) \
            + ((s[None, None, :] + 0.5) * bin_[:, None, None]) / grid                  # [K, pooled, grid]
        valid = (pos >= -1.0) & (pos <= float(size))
        pos = pos.clamp(min=0.0)
        low = pos.floor()
        top = low >= float(size - 1)
        low = torch.where(top, torch.full_like(low, float(size - 1)), low)
        pos = torch.where(top, low, pos)
        high = torch.where(top, low, low + 1.0)
        frac = pos - low
        return low.to(torch.int64), high.to(torch.int64), frac, 1.0 - frac, valid

    yl, yh, ly, hy, vy = axis(y1, rh, pooled_h, height)
    xl, xh, lx, hx, vx = axis(x1, rw, pooled_w, width)
    feats = x.index_select(0, bi).reshape(k, c, height * width)
    shape = (k, pooled_h, sampling_ratio, pooled_w, sampling_ratio)

    m = pooled_h * sampling_ratio * pooled_w * sampling_ratio

    def take(yi, xi):      # sizes written out: a level of a multi scale pooler may hold no box (k == 0)
        flat = (yi[:, :, :, None, None] * width + xi[:, None, None, :, :]).expand(shape).reshape(k, 1, m)
        return torch.gather(feats, 2, flat.expand(k, c, m)).reshape((k, c) + shape[1:])

    ok = (vy[:, :, :, None, None] & vx[:, None, None, :, :]).to(dt)[:, None]
    hy_, ly_ = hy[:, None, :, :, None, None], ly[:, None, :, :, None, None]
    hx_, lx_ = hx[:, None, None, None, :, :], lx[:, None, None, None, :, :]
    val = (hy_ * hx_) * take(yl, xl) + (hy_ * lx_) * take(yl, xh) + (ly_ * hx_) * take(yh, xl) \
        + (ly_ * lx_) * take(yh, xh)
    return (val * ok).sum(dim=(3, 5)) / (grid * grid)


def _nonzero_rows(x, *rest):
    """nonzero / argwhere as rows of coordinates; the last argument is the traced count."""
    return _fixed_nonzero(x, rest[-1])


def _nonzero_cols(x, *rest):
    """nonzero(as_tuple=True); the last argument is the traced count."""
    return _fixed_nonzero(x, rest[-1], as_tuple=True)


def _pinned(x, sizes):
    """``x``, each of its sizes checked to be the traced one (a size a count of values gives)."""
    for d, n in enumerate(sizes):
        torch._check(x.shape[d] == n)
    return x


def _eq(a, b):
    """a == b (the recorded form of ``b in a``)."""
    return a == b


def _setitem(x, i, v):
    """x[i] = v (a recorded in place write)."""
    x[i] = v


def _flat_outputs(out) -> List[torch.Tensor]:
    """The tensors of a model output, in pytree order."""
    return [v for v in pytree.tree_leaves(out) if isinstance(v, torch.Tensor)]


class _Replay(torch.fx.GraphModule):
    """A recorded graph (never traced again when its own export fails)."""


@contextlib.contextmanager
def _compile_paths():
    """torch.compiler.is_compiling() reads True while the model runs: model libraries (transformers)
    then take the paths they keep for torch.compile and torch.export, which read fewer tensor values
    into Python (a padding warning, a mask that could be skipped), so the trace holds fewer decisions.
    The same paths torch.export would have traced."""
    old = torch.compiler.is_compiling
    torch.compiler.is_compiling = lambda: True
    try:
        yield
    finally:
        torch.compiler.is_compiling = old


def trace_graph(model: torch.nn.Module, args: Tuple[torch.Tensor, ...]):
    """(GraphModule, decisions, number of user outputs): ``model`` run once on ``args`` under the
    recorder. The GraphModule returns the user outputs, then one tensor per decision."""
    root = torch.nn.Module()
    root.add_module("m", model)
    # the trace runs the caller's model for real: it runs on copies of the inputs (an in place write
    # must not reach the caller's tensors), every buffer and parameter is restored afterwards (a
    # running statistic or a counter the forward updates), and a model in training mode is traced in
    # eval mode with a warning (a traced import is inference only), then put back
    args = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)
    saved = [(t, t.detach().clone()) for t in list(model.buffers()) + list(model.parameters())]
    modes = [(m, m.training) for m in model.modules()]
    if any(t for _, t in modes):
        import warnings
        warnings.warn(f"{type(model).__name__} is in training mode; the traced import is inference only and "
                      "traces it in eval mode (its mode is restored afterwards)", stacklevel=3)
        model.eval()
    rec = _Recorder(root, model, args)
    try:
        with torch.no_grad(), _compile_paths(), rec:
            out = model(*args)
    finally:
        with torch.no_grad():
            for t, v in saved:
                if t.shape == v.shape and t.dtype == v.dtype:
                    t.copy_(v)
        for m, t in modes:
            m.training = t
    outs = _flat_outputs(out)
    if not outs:
        raise UnsupportedOpError(f"{type(model).__name__} returned no tensor", code="TS1773")
    out_nodes = []
    for o in outs:
        out_nodes.append(rec.node(o, "the output"))
    rec.graph.output(tuple(out_nodes) + tuple(d["node"] for d in rec.decisions))
    gm = _Replay(root, rec.graph)
    gm.meta["fixed_counts"] = rec.counts
    return gm, rec.decisions, len(outs)


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    """True when a decision tensor read now equals the traced one (shape and every value)."""
    got, want = got.detach().cpu(), want.detach().cpu()     # a model traced on CUDA holds CUDA values
    return got.shape == want.shape and torch.equal(got.to(want.dtype), want)


def _show(t: torch.Tensor) -> str:
    """A short text of a decision value for a message."""
    return str(t.item()) if t.numel() == 1 else f"a {tuple(t.shape)} {str(t.dtype).replace('torch.', '')} tensor"


def run_guarded(options: List[Tuple[Any, List[Dict[str, Any]], int]], run, xs, name: str):
    """Run the traced program whose decisions this input takes and return its user outputs.

    ``options``: (program, decisions, number of user outputs) per traced example. ``run(program, xs)``
    returns every output of a program. Decision k of two options is the same read when their earlier
    decisions agree, so an option is tried only when its decisions agree with every value seen."""
    seen: Dict[int, torch.Tensor] = {}
    tried = set()
    miss = None
    count_stop = None
    while True:
        pick = None
        for i, (_, decs, _) in enumerate(options):
            if i in tried:
                continue
            if all(k >= len(decs) or _same(v, decs[k]["value"]) for k, v in seen.items()):
                pick = i
                break
        if pick is None:
            if miss is None:            # every option stopped at a count the trace fixed (TS505)
                raise count_stop
            k, d, got = miss
            raise _code(UnsupportedOpError(
                f"[TS1771] {name}: this input takes a branch the traced import did not record: {d['where']} "
                f"read {_show(got)} ({d['read']}) where the traced example{'s' if len(options) > 1 else ''} "
                f"read {_show(d['value'])}. A traced import runs only the branches its examples took; import "
                "with an example that takes this branch too (ir.import_traced(model, args, examples=[...]))"),
                "TS1771")
        prog, decs, n_user = options[pick]
        try:
            outs = list(run(prog, xs))
        except RuntimeError as e:
            # a count the trace fixed (nonzero, x[mask]) differs before any decision is read: the input
            # takes another path than this option, so the next option is tried
            if getattr(e, "code", None) != "TS505" or COUNT_FIXED not in str(e):
                raise
            count_stop = e
            tried.add(pick)
            continue
        ok = True
        for k, d in enumerate(decs):
            got = outs[n_user + k].detach().cpu()
            seen.setdefault(k, got)
            if not _same(got, d["value"]):
                miss, ok = (k, d, got), False
                break
        if ok:
            return outs[:n_user]
        tried.add(pick)


def _import_graph(gm, xs, name, decompose, kw):
    """The recorded graph through the ordinary import. A write through a view of a view (Longformer's
    diagonal scores) is refused by the graph as recorded; the functionalized graph (writes become
    scatters, every other op kept) is tried next, then the core ATen graph. The first refusal is the
    one raised when all three fail."""
    from .importer import _import_module
    first = None
    for how in ([decompose] if decompose else [False, "functional", True]):
        try:
            return _import_module(gm, xs, None, name, how, **kw)
        except UnsupportedOpError as e:
            first = first or e
    raise first


def fallback_eligible(model, dynamic_shapes, kw) -> bool:
    """import_module tries a traced import after torch.export failed only for fixed shapes, inference,
    and a model that is not itself a recorded graph."""
    return (dynamic_shapes is None and not kw.get("training") and not isinstance(model, _Replay)
            and isinstance(model, torch.nn.Module))


def import_traced(model: torch.nn.Module, args: Tuple[Any, ...], examples: Sequence[Tuple[Any, ...]] = (),
                  name: Optional[str] = None, dynamic_shapes: Any = None, decompose: bool = False, **kw):
    """Import ``model`` by running it on ``args`` (and on each of ``examples``, inputs of the same
    shapes that take other branches) and recording its torch calls; see the module docstring.

    Returns a Program when the model reads no tensor value into Python, else a ProgramChain whose
    ``guarded`` stage checks every read against the traced values on each call (TS1771 when no
    traced example took this input's branch).

    Args:
        model: the module to import.
        args: its forward arguments.
        examples: more argument tuples of the same shapes that take other branches.
        name: the program name; default the model's class name.
        dynamic_shapes: as for ``torch.export.export``.
        decompose: import the core ATen graph.
        **kw: passed on to the importer.
    Example:
        import torch
        from truestar import ir

        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU()).eval()
        x = torch.randn(2, 4, generator=torch.Generator().manual_seed(0))
        prog = ir.import_traced(model, (x,))
        (y,) = ir.run(prog, x)
        assert torch.allclose(y, model(x).double(), atol=1e-6)
        print(type(prog).__name__, y.shape)
    """
    from .importer import _refuse_aliased_args
    from .split_import import ProgramChain
    name = name or type(model).__name__
    if dynamic_shapes is not None:
        raise _code(UnsupportedOpError(
            f"[TS1775] {name}: a traced import records every size as a number, so it has fixed input shapes; "
            "call it without dynamic_shapes (one import per input shape)"), "TS1775")
    if kw.get("training"):
        raise UnsupportedOpError(f"{name}: a traced import is inference only (training=True needs torch.export)",
                                 code="TS023")
    _refuse_aliased_args(args)
    from .refusals import check_module
    from ..moe.coverage import lowered as moe_lowered
    with moe_lowered(model):        # as import_module: covered experts are checked in their lowered form
        check_module(model, name, allow=("detect",))   # box selection: recorded with its counts checked
    from .hf_linattn import lowered
    from .hf_vision import lowered as vision_lowered
    options = []
    shapes = [tuple(a.shape) for a in args]
    for j, xs in enumerate([tuple(args)] + [tuple(e) for e in examples]):
        if [tuple(a.shape) for a in xs] != shapes:
            raise _code(UnsupportedOpError(f"[TS1775] {name}: example {j} has input shapes "
                                           f"{[tuple(a.shape) for a in xs]}, the first {shapes}; a traced "
                                           "import has fixed input shapes"), "TS1775")
        with moe_lowered(model), lowered(model), vision_lowered(model):
            gm, decisions, n_user = trace_graph(model, xs)
        key = [(d["where"], d["value"]) for d in decisions]
        counts = gm.meta["fixed_counts"]
        if any(len(o[3]) == len(key) and all(a[0] == b[0] and _same(a[1], b[1]) for a, b in zip(o[3], key))
               and o[4] == counts for o in options):
            continue                    # this example took the same branches and counts as an earlier one
        prog = _import_graph(gm, xs, f"{name}_traced{j}" if decisions else name, decompose, kw)
        options.append((prog, [{k: v for k, v in d.items() if k != "node"} for d in decisions], n_user, key,
                        counts))
    if not options[0][1] and len(options) == 1:
        return options[0][0]
    n_user = options[0][2]
    ins = [f"arg{i}" for i in range(len(args))]
    outn = [f"out{i}" for i in range(n_user)]
    chain = ProgramChain(name, ins, [("guarded", [o[:3] for o in options], ins, outn)], outn)
    chain.decisions = [(d["where"], d["read"]) for d in options[0][1]]
    return chain


__all__ = ["import_traced", "trace_graph", "run_guarded", "fallback_eligible"]
