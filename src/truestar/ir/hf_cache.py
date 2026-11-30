"""Generation with a cache for imported Hugging Face decoders (docs/LINEAR_ATTENTION.md section 13).

``import_module`` imports a model's forward without a cache. A transformers model run with a cache
reads and writes a Python object (``DynamicCache``) whose layers hold tensors: the keys and values of
an attention layer, and for a Mamba 2 SSD or Gated DeltaNet layer the tail of the convolution input
and the recurrent state. torch.export cannot take that object as an input, so nothing imported a
cached model, and an imported hybrid could not decode token by token.

This module exports the model as two programs whose inputs and outputs are plain tensors:

* ``prefill(ids [B, T]) -> (logits [B, T, V], *states)``: the model's own forward with
  ``use_cache=True`` on an empty cache, the cache's tensors returned in a fixed order (``slots``);
* ``step(ids [B, 1], *states) -> (logits [B, 1, V], *states)``: a cache rebuilt from the state
  tensors, the model's own forward on one token, the updated tensors returned in the same order.

Both run transformers' own code path for a cache (the layers branch on the cache in Python), with
the recurrences lowered by ``truestar.ir.hf_linattn`` to ``linear_attention_state``, and both call
the model the way ``generate`` does for a batch without padding: no attention mask, and, when the
forward takes ``position_ids``, the positions of the new tokens counted from the start of the
sequence (``generate`` passes them; Bamba's forward numbers the tokens of a call from 0 when they are
missing, so a cached call without them is not what ``generate`` computes). The KV length of
the attention layers is a symbolic dim ``S`` of the step program (keys and values grow by one token
per step), so one step program serves every position; the batch is symbolic in both.

``CachedDecoder`` holds the two programs and decodes greedily with them, in the float64 reference
or compiled. A decoder with attention layers only (Llama, GPT 2, Qwen3) imports the same way, its
states being the keys and values. Cache layer kinds whose state is more than these tensors (sliding window, static,
quantized and offloaded caches) are refused with TS1150; nothing is dropped silently.

transformers is optional for Truestar: this module imports it only inside the functions that need a
cache object.
"""

from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .core import Program, UnsupportedOpError

KINDS = ("keys", "values", "conv", "recurrent")
# the cache layer classes whose whole state is the tensors of KINDS
_KV_LAYERS = ("DynamicLayer",)
_LINEAR_LAYERS = ("LinearAttentionLayer",)
_BOTH_LAYERS = ("LinearAttentionAndFullAttentionLayer",)
_EMPTY_LAYERS = ("DummyLayer",)


@dataclass(frozen=True)
class Slot:
    """One tensor of the cache: ``kind`` of layer ``layer`` (``index`` numbers the states of a layer
    that keeps several convolution or recurrent states)."""

    layer: int
    kind: str
    index: int = 0

    @property
    def name(self) -> str:
        return f"{self.kind}{self.layer}" + (f"_{self.index}" if self.index else "")


def _refuse(what: str):
    err = UnsupportedOpError(
        f"[TS1150] truestar.ir.hf_cache imports a transformers model with a cache whose layers hold keys, "
        f"values, convolution states and recurrent states only, but not this one: {what}. Import the forward "
        "without a cache (import_module) or keep the model in PyTorch.")
    err.code = "TS1150"
    raise err


def read_cache(cache) -> Tuple[List[Slot], List[torch.Tensor]]:
    """The tensors of a transformers cache in a fixed order (layer by layer: keys, values, then each
    convolution state and each recurrent state), with the slot each one came from."""
    if getattr(cache, "offloading", False):
        _refuse("the cache offloads its layers to the CPU")
    slots: List[Slot] = []
    tensors: List[torch.Tensor] = []
    for i, layer in enumerate(cache.layers):
        cls = type(layer).__name__
        if cls in _EMPTY_LAYERS:
            continue
        if cls not in _KV_LAYERS + _LINEAR_LAYERS + _BOTH_LAYERS:
            _refuse(f"layer {i} of the cache is a {cls}")
        if cls in _KV_LAYERS + _BOTH_LAYERS:
            if not getattr(layer, "is_initialized", False) or layer.keys is None or layer.values is None:
                _refuse(f"layer {i} of the cache ({cls}) holds no keys and values after the prompt")
            slots += [Slot(i, "keys"), Slot(i, "values")]
            tensors += [layer.keys, layer.values]
        if cls in _LINEAR_LAYERS + _BOTH_LAYERS:
            if getattr(layer, "record_past", False):
                _refuse(f"layer {i} of the cache records its past convolution inputs (activate_past_recording)")
            for kind, states in (("conv", layer.conv_states), ("recurrent", layer.recurrent_states)):
                for j in sorted(states):
                    if states[j] is not None:
                        slots.append(Slot(i, kind, j))
                        tensors.append(states[j])
    return slots, tensors


def build_cache(config, slots: Sequence[Slot], tensors: Sequence[torch.Tensor]):
    """A transformers ``DynamicCache`` for ``config`` whose layers hold ``tensors`` at ``slots``, as
    the model left them after a forward. The convolution and recurrent states are copies, since
    the model's layers write those in place."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=config)
    for slot, t in zip(slots, tensors):
        if slot.layer >= len(cache.layers):
            _refuse(f"the cache built from the config has {len(cache.layers)} layers and the states name layer "
                    f"{slot.layer}")
        layer = cache.layers[slot.layer]
        if slot.kind in ("keys", "values"):
            setattr(layer, slot.kind, t)
            layer.is_initialized = True
            layer.device = t.device
        elif slot.kind == "conv":
            layer.conv_states[slot.index] = t.clone()
            layer.is_conv_states_initialized[slot.index] = True
            layer.conv_kernel_size[slot.index] = t.shape[-1]
            layer.has_previous_state[slot.index] = True
            if layer.device is None:
                layer.dtype, layer.device = t.dtype, t.device
        elif slot.kind == "recurrent":
            layer.recurrent_states[slot.index] = t.clone()
            layer.is_recurrent_states_initialized[slot.index] = True
            layer.has_previous_state[slot.index] = True
        else:
            raise ValueError(f"unknown cache slot kind {slot.kind!r} (known: {KINDS})")
    return cache


def takes_positions(model: nn.Module) -> bool:
    """Whether ``generate`` passes this model ``position_ids`` (its forward has the parameter)."""
    import inspect
    return "position_ids" in inspect.signature(model.forward).parameters


def positions(ids: torch.Tensor, past) -> torch.Tensor:
    """The ``position_ids`` ``generate`` passes for ``ids`` [B, T] after ``past`` tokens of a batch
    without padding: ``past``, ``past + 1``, ... for every row."""
    return (torch.arange(ids.shape[1], device=ids.device) + past).unsqueeze(0).expand(ids.shape[0], -1)


def _forward(model, ids, cache, past=0):
    kw = {"position_ids": positions(ids, past)} if takes_positions(model) else {}
    if cache is not None:
        kw["cache"] = cache
    out = model(input_ids=ids, use_cache=True, **kw)
    got = getattr(out, "cache", None)
    if got is None:
        got = getattr(out, "past_key_values", None)
    if got is None:
        _refuse(f"{type(model).__name__} returned no cache with use_cache=True")
    return out.logits, got


class Prefill(nn.Module):
    """``forward(ids) -> (logits, *states)``: the model on a prompt with an empty cache."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.slots: List[Slot] = []

    def forward(self, ids):
        logits, cache = _forward(self.model, ids, None)
        self.slots, tensors = read_cache(cache)
        return (logits, *tensors)


class Step(nn.Module):
    """``forward(ids, *states) -> (logits, *states)``: the model on the next tokens from a cache
    rebuilt from the state tensors (in the order of ``slots``)."""

    def __init__(self, model: nn.Module, slots: Sequence[Slot]):
        super().__init__()
        self.model = model
        self.slots = list(slots)

    def forward(self, ids, *states):
        cache = build_cache(self.model.config, self.slots, states)
        past = 0
        if takes_positions(self.model):
            # the tokens so far are counted by the KV length, the only place the cache keeps them
            lengths = [t.shape[-2] for s, t in zip(self.slots, states) if s.kind == "keys"]
            if not lengths:
                _refuse(f"{type(self.model).__name__} takes position_ids but its cache has no attention keys "
                        "to count the tokens so far with")
            past = lengths[0]
        logits, cache = _forward(self.model, ids, cache, past)
        slots, tensors = read_cache(cache)
        if slots != self.slots:
            _refuse(f"the cache after a step holds {[s.name for s in slots]}, not the states it was given "
                    f"({[s.name for s in self.slots]})")
        return (logits, *tensors)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """transformers' ``repeat_kv`` by its own definition (its docstring: the equivalent of
    ``torch.repeat_interleave(x, dim=1, repeats=n_rep)``), as a read of head ``i // n_rep`` for
    every output head i: a gather has no strides to reason about."""
    if n_rep == 1:
        return hidden_states
    heads = hidden_states.shape[1]
    index = torch.tensor([h for h in range(heads) for _ in range(n_rep)], dtype=torch.int64,
                         device=hidden_states.device)
    return hidden_states.index_select(1, index)


@contextlib.contextmanager
def symbolic_lengths(model: nn.Module) -> Iterator[None]:
    """Export with a symbolic sequence or KV length. transformers repeats grouped KV heads with an
    ``expand`` and a ``reshape`` of a transposed tensor (``repeat_kv``); torch.export then asks
    whether that reshape is a view, a question about strides it cannot answer for a symbolic length
    (it gives up with ``Min(16*T, 32*T) == 16*T`` as an unproved constraint, and does the same for
    ``repeat_interleave``). For the export only, ``repeat_kv`` is the read of head ``i // n_rep`` it is
    documented to equal. Restored on exit, also on an error."""
    mods = {sys.modules.get("transformers.integrations.sdpa_attention")}
    mods |= {sys.modules.get(type(m).__module__) for m in model.modules()}
    saved = [(mod, mod.repeat_kv) for mod in mods if mod is not None and callable(getattr(mod, "repeat_kv", None))]
    try:
        for mod, _ in saved:
            mod.repeat_kv = _repeat_kv
        yield
    finally:
        for mod, old in saved:
            mod.repeat_kv = old


def _step_shapes(slots: Sequence[Slot], B, S):
    """dynamic_shapes of the step program: the batch everywhere, the KV length of keys and values."""
    return ({0: B},) + (tuple({0: B, 2: S} if s.kind in ("keys", "values") else {0: B} for s in slots),)


@dataclass
class CachedDecoder:
    """The prefill and step programs of one model and the order of the state tensors between them.

    ``run_prefill`` and ``run_step`` run the float64 reference (``ir.run``); after ``compile`` they
    run the compiled programs. ``generate`` decodes greedily: the prompt once, then one token per
    step from the states, as transformers' ``generate`` does with its cache."""

    prefill: Program
    step: Program
    slots: List[Slot]
    compiled: Dict[str, Any] = field(default_factory=dict)

    def compile(self, device: str = "cpu", dtype: str = "float32", **options) -> "CachedDecoder":
        from ..compiler import compile_program
        self.compiled = {"prefill": compile_program(self.prefill, device, dtype, **options),
                         "step": compile_program(self.step, device, dtype, **options)}
        return self

    def _run(self, which: str, args: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        if self.compiled:
            return list(self.compiled[which](list(args)))
        from .reference import run
        out = run(getattr(self, which), *args)
        return list(out) if isinstance(out, (list, tuple)) else [out]

    def run_prefill(self, ids: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """(logits [B, T, V], the states after the prompt)."""
        out = self._run("prefill", [ids])
        return out[0], out[1:]

    def run_step(self, ids: torch.Tensor, states: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """(logits [B, 1, V], the states after this token) for one token per row and the states before it."""
        if len(states) != len(self.slots):
            raise ValueError(f"run_step takes {len(self.slots)} states ({[s.name for s in self.slots]}), got "
                             f"{len(states)}")
        out = self._run("step", [ids, *states])
        return out[0], out[1:]

    def generate(self, ids: torch.Tensor, max_new_tokens: int, return_logits: bool = False):
        """Greedy decoding: ``ids`` [B, T] followed by ``max_new_tokens`` tokens, each the argmax of
        the last position's logits (the first maximum on a tie, as torch.argmax). With
        ``return_logits`` also the logits each new token was chosen from, [B, max_new_tokens, V]."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must not be negative, got {max_new_tokens}")
        logits, states = self.run_prefill(ids)
        tokens, chosen = [ids], []
        last = logits[:, -1]
        for n in range(max_new_tokens):
            nxt = last.argmax(dim=-1, keepdim=True).to(ids.device)
            tokens.append(nxt)
            chosen.append(last)
            if n + 1 < max_new_tokens:
                logits, states = self.run_step(nxt, states)
                last = logits[:, -1]
        out = torch.cat(tokens, dim=1)
        if return_logits:
            width = logits.shape[-1]
            return out, (torch.stack(chosen, dim=1) if chosen else logits.new_zeros(ids.shape[0], 0, width))
        return out


def import_decoder(model: nn.Module, ids: torch.Tensor, name: Optional[str] = None,
                   max_batch: int = 64, max_length: int = 4096, **kw) -> CachedDecoder:
    """Import a transformers causal LM for generation with a cache.

    ``model`` is the transformers model itself (its forward takes ``input_ids``, ``cache`` and
    ``use_cache``); ``ids`` [B, T] is an example prompt with B and T of at least 2 (torch.export
    specializes a dim of size 1). The model is run once on the example to find the cache's tensors.
    Returns a ``CachedDecoder``."""
    from .importer import import_module

    if ids.dim() != 2 or ids.shape[0] < 2 or ids.shape[1] < 2:
        raise ValueError(f"import_decoder needs example ids [B, T] with B and T of at least 2, got {tuple(ids.shape)}")
    name = name or type(model).__name__
    B = torch.export.Dim("B", min=1, max=max_batch)
    pre = Prefill(model).eval()
    with torch.no_grad():
        example = pre(ids)
    slots = list(pre.slots)
    # a prompt shorter than a convolution state is padded by the cache in a Python branch on the
    # length, so the prefill program covers prompts of at least the widest convolution state
    min_prompt = max([t.shape[-1] for s, t in zip(slots, example[1:]) if s.kind == "conv"], default=1)
    if ids.shape[1] <= min_prompt:
        raise ValueError(f"import_decoder needs an example prompt longer than the model's convolution state "
                         f"({min_prompt} tokens), got {ids.shape[1]}")
    T = torch.export.Dim("T", min=min_prompt, max=max_length)
    with symbolic_lengths(model):
        prefill = import_module(pre, (ids,), dynamic_shapes=({0: B, 1: T},), name=f"{name}_prefill", **kw)
    step_model = Step(model, slots).eval()
    step_args = (ids[:, -1:].clone(), *[t.detach().clone() for t in example[1:]])
    if any(s.kind in ("keys", "values") for s in slots):
        S = torch.export.Dim("S", min=1, max=max_length)
    else:
        S = None
    with symbolic_lengths(model):
        step = import_module(step_model, step_args, dynamic_shapes=_step_shapes(slots, B, S), name=f"{name}_step",
                             **kw)
    return CachedDecoder(prefill, step, slots)
