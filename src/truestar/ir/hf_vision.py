"""Importer lowerings of the image layout code of Qwen and Idefics vision language models (coverage 3).

These models read the layout of their images from tensor values inside the forward, which
torch.export cannot trace. ``lowered(model)`` changes two things for the duration of the export:

* **Qwen2 VL, Qwen2.5 VL, Qwen3 VL: layout from constants.** The patch positions, the window order,
  the attention segments and the 3D rope index are functions of ``image_grid_thw`` and the token
  types only, no weights. When those are constants of the program (a fixed image size and prompt
  layout, built in the wrapper's forward), transformers' own function is run once on the real values
  while exporting and its result becomes a constant, the same bits. When they depend on an input,
  nothing is changed and the model is refused at the line that reads them, as before.
* **Qwen3 VL, deepstack.** The visual embeddings added to the masked positions through a boolean
  selection are scattered to them instead (``_deepstack``).
* **Idefics2, Idefics3, SmolVLM: padding images.** ``get_image_features`` drops every image whose
  pixels are all 0.0 with a boolean selection, so the number of images depends on the values. The
  exported program keeps every image, which is the same program whenever no image is padding, and
  requires exactly that (``ir/require.py``): an image that is all 0.0 raises
  ``RuntimeRequirementError`` naming it, where the model itself raises too (a fixed prompt has an
  image token block per image, and the dropped image leaves one without features).

Installed only inside ``lowered`` and restored on exit, also on an error; not thread safe, like
``hf_linattn``.
"""

from __future__ import annotations

import contextlib
import sys
import types
from typing import Any, Iterator, List, Optional, Tuple

import torch
from torch.overrides import TorchFunctionMode

# module functions of (grid, config numbers) that a modeling module imports from vision_utils
LAYOUT_FNS = ("get_vision_position_ids", "get_vision_attention_seqlens", "get_vision_window_index",
              "get_vision_interpolation_indices_and_weights", "get_vision_cu_seqlens")
PRECOMPUTED = {"position_ids", "cu_seqlens", "max_seqlen", "window_index", "cu_window_seqlens", "interp_indices",
               "interp_weights"}
QWEN_MODULES = ("qwen2_vl.modeling_qwen2_vl", "qwen2_5_vl.modeling_qwen2_5_vl", "qwen3_vl.modeling_qwen3_vl")
PADDING_MODELS = {"Idefics2Model", "Idefics3Model", "SmolVLMModel"}


PADDING_MESSAGE = ("an input image is all zero: the model drops such padding images, so the number of images "
                   "would depend on the values and this program's prompt has image tokens for every one")


class _NotConstant(Exception):
    pass


def _real(t: torch.Tensor) -> torch.Tensor:
    """The value of a tensor of the trace that torch tracks as a constant; raises _NotConstant."""
    from torch._subclasses.fake_tensor import FakeTensor
    from torch._subclasses.functional_tensor import FunctionalTensor
    from torch.utils._python_dispatch import _disable_current_modes
    with _disable_current_modes():
        if isinstance(t, FunctionalTensor):
            t = torch._from_functional_tensor(t.elem)
        if isinstance(t, FakeTensor):
            if t.constant is None:
                raise _NotConstant
            t = t.constant
        if type(t) not in (torch.Tensor, torch.nn.Parameter):
            raise _NotConstant
        return t.detach().clone()


def _map(obj: Any, fn) -> Any:
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map(v, fn) for v in obj)
    return obj


def _constant(t: torch.Tensor) -> torch.Tensor:
    """A real tensor as a constant of the trace: the same bits (tolist is exact for every dtype)."""
    from torch.utils._python_dispatch import _disable_current_modes
    with _disable_current_modes():
        values = t.tolist()
    return torch.tensor(values, dtype=t.dtype, device=t.device)


def _evaluate(fn, args, kwargs, shape_only: Tuple[int, ...] = ()):
    """fn on the real values of its tensor arguments (those at ``shape_only`` are read for their
    shape only and become zeros); raises _NotConstant when one is not a constant."""
    from torch.utils._python_dispatch import _disable_current_modes

    def value(t):
        return _real(t)
    real_args = []
    for i, a in enumerate(args):
        if i in shape_only and isinstance(a, torch.Tensor):
            if not all(type(d) is int for d in a.shape):
                raise _NotConstant
            with _disable_current_modes():
                real_args.append(torch.zeros(tuple(a.shape), dtype=a.dtype))
        else:
            real_args.append(_map(a, value))
    real_kwargs = {k: _map(v, value) for k, v in kwargs.items()}
    with _disable_current_modes(), torch.no_grad():
        out = fn(*real_args, **real_kwargs)
    return _map(out, _constant)


def _layout(original):
    def fn(*args, **kwargs):
        if PRECOMPUTED & set(kwargs.get("kwargs") or ()):      # popped from it: the model's own path
            return original(*args, **kwargs)
        try:
            return _evaluate(original, args, kwargs)
        except _NotConstant:
            return original(*args, **kwargs)
    fn.truestar_original = original
    return fn


def _rope_index(self, input_ids, *args, **kwargs):
    original = type(self).get_rope_index
    try:
        return _evaluate(lambda ids, *a, **k: original(self, ids, *a, **k), (input_ids,) + args, kwargs,
                         shape_only=(0,))
    except _NotConstant:
        return original(self, input_ids, *args, **kwargs)


class _KeepEveryImage(TorchFunctionMode):
    """Inside get_image_features of ``n`` images: ``x[mask]`` with a boolean mask over the images
    keeps all of them and requires that none is masked out, and the image count of each
    row, the only values of the pixels the method reads (``tolist``, which an export runs as one
    ``item`` per row), is the full count. Any further read is left to the importer, which refuses it."""

    def __init__(self, rows: int, per_row: int):
        super().__init__()
        self.rows, self.per_row = rows, per_row
        self.reads = 0

    def __torch_function__(self, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        n = self.rows * self.per_row
        if func is torch.Tensor.__getitem__ and isinstance(args[1], torch.Tensor) \
                and args[1].dtype == torch.bool and tuple(args[1].shape) == (n,) and args[0].shape[0] == n:
            x, keep = args
            if not x.is_floating_point():
                return x
            from . import require  # noqa: F401  (registers torch.ops.truestar.require)
            keep = torch.ops.truestar.require(keep, PADDING_MESSAGE)
            return torch.where(keep.reshape([n] + [1] * (x.dim() - 1)), x, torch.zeros_like(x))
        if func is torch.Tensor.item and args[0].dtype == torch.int64 and self.reads < self.rows:
            try:
                _real(args[0])
            except _NotConstant:
                self.reads += 1
                return self.per_row
        return func(*args, **kwargs)


def _image_features(self, pixel_values, *args, **kwargs):
    original = type(self).get_image_features
    rows, per_row = pixel_values.shape[:2]
    if not (type(rows) is int and type(per_row) is int):
        return original(self, pixel_values, *args, **kwargs)
    with _KeepEveryImage(rows, per_row):
        return original(self, pixel_values, *args, **kwargs)


def _deepstack(self, hidden_states, visual_pos_masks, visual_embeds):
    """Qwen3 VL adds the k-th visual embedding to the k-th masked position, through a boolean
    selection; here the embeddings are scattered to those positions (masked_scatter, the op that
    merges the image features into the text) and added where the mask is set."""
    mask = visual_pos_masks.to(hidden_states.device).unsqueeze(-1).expand_as(hidden_states)
    embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
    placed = torch.zeros_like(hidden_states).masked_scatter(mask, embeds)
    return torch.where(mask, hidden_states + placed, hidden_states)


def _module(m: torch.nn.Module) -> str:
    return type(m).__module__


def lowerable(model: torch.nn.Module) -> List[Tuple[str, str]]:
    """(path, class) of the modules ``lowered`` changes."""
    out = []
    for p, m in model.named_modules():
        name = _module(m)
        if not name.startswith("transformers.models."):
            continue
        own = vars(type(m))
        if (name.endswith(QWEN_MODULES) and ("get_rope_index" in own or "_deepstack_process" in own
                                             or hasattr(m, "patch_embed"))) or \
                (type(m).__name__ in PADDING_MODELS and "get_image_features" in own):
            out.append((p, type(m).__name__))
    return out


@contextlib.contextmanager
def lowered(model: torch.nn.Module) -> Iterator[List[Tuple[str, str]]]:
    """While the context is open, replace the image layout code of the lowerable layers with versions
    torch.export can trace; everything is restored on exit.

    Args:
        model: the model.

    Yields:
        The (path, class name) of every layer changed.
    """
    layers = lowerable(model)
    mods = dict(model.named_modules())
    saved, patched = {}, []
    try:
        for path, cls in layers:
            m = mods[path]
            if cls in PADDING_MODELS:
                name: Optional[str] = "get_image_features"
                m.get_image_features = types.MethodType(_image_features, m)
            elif "_deepstack_process" in vars(type(m)):
                name = "_deepstack_process"
                m._deepstack_process = types.MethodType(_deepstack, m)
            elif "get_rope_index" in vars(type(m)):
                name = "get_rope_index"
                m.get_rope_index = types.MethodType(_rope_index, m)
            else:                       # the vision encoder, alone or inside the model
                name = None
                mod = sys.modules[_module(m)]
                for fn in LAYOUT_FNS:
                    if hasattr(mod, fn) and (mod, fn) not in saved:
                        saved[(mod, fn)] = getattr(mod, fn)
                        setattr(mod, fn, _layout(saved[(mod, fn)]))
            if name is not None:
                patched.append((m, name))
        yield layers
    finally:
        for m, name in patched:
            m.__dict__.pop(name, None)
        for (mod, fn), old in saved.items():
            setattr(mod, fn, old)
