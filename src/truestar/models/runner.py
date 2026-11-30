"""The loaded model: the native layer, its parameter tree and compiled native functions (the prompt
and a decode step through the KV cache, each with and without a padding mask). No ``from
__future__ import annotations`` here: the native functions' annotations are the layer's own
specs."""

from typing import Any, Dict, Optional

import torch

from ..frontend.function import NativeFunction
from ..frontend.types import Tensor
from .config import ModelLoadError
from .decoder import DecoderLM

CODE_MASK = "TS1399"
CODE_IMAGE = "TS1521"


def native_functions(m: DecoderLM, executor=None):
    """(prefill, decode): ``prefill(p, ids, pos) -> logits``; ``decode(p, ids, pos, cache) ->
    (logits, cache)``. One compile each serves every batch, length, position and cache capacity.

    Args:
        m: the DecoderLM layer.
        executor: where the compiled programs run, default None.
    Returns:
        the pair (prefill, decode) of NativeFunction objects.
    """
    spec = m.spec
    cspec = m.cache_spec()

    def prefill(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"]):
        return m(p, ids, pos)

    def decode(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"], cache: cspec):
        logits, c2 = m(p, ids, pos, cache)
        return logits, c2

    pre = NativeFunction(prefill, executor=executor, eager=False)
    dec = NativeFunction(decode, executor=executor, eager=False)
    pre.name = f"{m.__class__.__name__}.prefill"
    dec.name = f"{m.__class__.__name__}.decode"
    return pre, dec


def masked_functions(m: DecoderLM, executor=None):
    """(prefill, decode) for padded batches: ``valid`` bool [B, S] marks real key slots, ``rpos``
    int64 [B, T] the rotary positions of each row.

    Args:
        m: the DecoderLM layer.
        executor: where the compiled programs run, default None.
    Returns:
        the pair (prefill, decode) of NativeFunction objects for padded batches; prefill(p, ids, pos, valid, rpos) gives the logits, decode(p, ids, pos, cache, valid, rpos) gives (logits, cache).
    """
    spec = m.spec
    cspec = m.cache_spec()

    def prefill_masked(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"],
                       valid: Tensor["B", "T", "bool"], rpos: Tensor["B", "T", "i64"]):
        return m(p, ids, pos, None, valid, rpos)

    def decode_masked(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"], cache: cspec,
                      valid: Tensor["B", "S", "bool"], rpos: Tensor["B", "T", "i64"]):
        logits, c2 = m(p, ids, pos, cache, valid, rpos)
        return logits, c2

    pre = NativeFunction(prefill_masked, executor=executor, eager=False)
    dec = NativeFunction(decode_masked, executor=executor, eager=False)
    pre.name = f"{m.__class__.__name__}.prefill_masked"
    dec.name = f"{m.__class__.__name__}.decode_masked"
    return pre, dec


def _mask_error(msg: str):
    return ModelLoadError(CODE_MASK, msg, suggestion="pass attention_mask as transformers takes it: [B, S] of 0 "
                          "(padding) and 1 (a real token), at least one real token per row")


def check_mask(mask, batch: int, length: int, what: str) -> torch.Tensor:
    """A [batch, length] 0/1 (or bool) mask as bool; TS1399 for a wrong shape, other values or a
    row without a real token.

    Args:
        mask: 0/1 or bool tensor (or array like) of shape [batch, length].
        batch: expected rows, an int.
        length: expected columns, an int.
        what: name of the caller used in the message, a str.
    Returns:
        the mask as a bool tensor [batch, length].
    Raises:
        TS1399: wrong shape, values other than 0 and 1, or a row without a real token (a ModelLoadError).
    """
    mask = torch.as_tensor(mask)
    if tuple(mask.shape) != (batch, length):
        raise _mask_error(f"{what}: mask shape {list(mask.shape)}, expected [{batch}, {length}]")
    if mask.dtype != torch.bool:
        if ((mask != 0) & (mask != 1)).any():
            raise _mask_error(f"{what}: mask values must be 0 or 1")
        mask = mask != 0
    empty = (~mask.any(dim=1)).nonzero().flatten().tolist()
    if empty:
        raise _mask_error(f"{what}: rows {empty} have no real token")
    return mask


def positions(valid: torch.Tensor) -> torch.Tensor:
    """Rotary positions of a padded batch, as transformers' generate computes them: the count of
    real tokens before each slot (padding slots get 0; nothing attends to them).

    Args:
        valid: bool tensor [B, S], True for real tokens.
    Returns:
        int64 tensor [B, S] of rotary positions.
    """
    return (valid.long().cumsum(-1) - 1).clamp_min(0)


def _cache_dtypes(new, old):
    """``new`` with each tensor in the dtype of the same entry of ``old``. The float64 reference interpreter
    returns float64 values for a float32 model; the cache goes back into the next step as the dtype it was
    declared with, which is the rounding a float32 model stores anyway."""
    if isinstance(new, dict) and isinstance(old, dict):
        return {k: _cache_dtypes(v, old[k]) if k in old else v for k, v in new.items()}
    if isinstance(new, torch.Tensor) and isinstance(old, torch.Tensor) and new.dtype != old.dtype:
        return new.to(old.dtype)
    return new


class PretrainedLM:
    """``lm(ids)`` gives the logits [B, T, vocab] of int64 ids [B, T]; ``lm.init_cache(B, S)`` and
    ``lm.step(ids, pos, cache)`` run the decoder through a KV cache; ``lm.generate(ids, n)`` decodes
    greedily. ``mask=`` (an attention mask [B, T], 0 for padding) runs a padded batch. ``lm.model``
    is the ``truestar.nn`` layer, ``lm.params`` its tree (call ``lm.model(lm.params, ids, pos)`` to
    run it eagerly through PyTorch).

    Args:
        model: the DecoderLM layer.
        params: its parameter tree, a nested dict of tensors.
        config: the DecoderConfig it was built from.
        info: the LoadInfo of the load.
        executor: where the compiled programs run, default None (the float64 reference interpreter).
    """

    def __init__(self, model: DecoderLM, params: Dict[str, Any], config, info, executor=None):
        self.model = model
        self.params = params
        self.config = config
        self.info = info
        self.executor = executor
        self._fns = None
        self._mfns = None

    @property
    def fns(self):
        """The (prefill, decode) native functions of the model, built on first use."""
        if self._fns is None:
            self._fns = native_functions(self.model, self.executor)
        return self._fns

    @property
    def masked_fns(self):
        """The (prefill, decode) native functions for padded batches, built on first use."""
        if self._mfns is None:
            self._mfns = masked_functions(self.model, self.executor)
        return self._mfns

    def _check_ids(self, ids: torch.Tensor):
        tok = getattr(self.config, "image_token", -1)
        if tok >= 0 and bool((ids == tok).any()):
            raise ModelLoadError(CODE_IMAGE, f"the ids hold the image token {tok}: the native Gemma 3 model is the "
                                 "text model (its vision tower is not loaded)",
                                 suggestion="run text only prompts, or import the full model through "
                                 "truestar.ir.import_module")

    def __call__(self, ids: torch.Tensor, mask=None) -> torch.Tensor:
        return self.forward(ids, mask=mask)

    def forward(self, ids: torch.Tensor, pos: Optional[torch.Tensor] = None, mask=None) -> torch.Tensor:
        """Logits of a batch of token ids.

        Args:
            ids: int64 [B, T].
            pos: int64 [T] positions (default 0 to T - 1).
            mask: optional attention mask [B, T], 1 for a real token and 0 for padding; runs a padded batch.
        Returns:
            logits [B, T, vocab].
        Raises:
            TS1521: ``ids`` hold the image token of a multimodal checkpoint.
            TS1399: ``mask`` has the wrong shape, values other than 0 and 1, or a row with no real token.
        """
        self._check_ids(ids)
        T = ids.shape[1]
        pos = torch.arange(T) if pos is None else pos
        if mask is None:
            return self.fns[0](self.params, ids, pos)
        valid = check_mask(mask, ids.shape[0], T, "forward")
        return self.masked_fns[0](self.params, ids, pos, valid, positions(valid))

    def init_cache(self, batch: int, capacity: int):
        """A zero filled key value cache for ``step``.

        Args:
            batch: batch size.
            capacity: number of slots.
        Returns:
            the dict of ``DecoderLM.init_cache``.
        """
        return self.model.init_cache(batch, capacity)

    def step(self, ids: torch.Tensor, pos: torch.Tensor, cache, mask=None, rpos=None):
        """One call through the cache: ``ids`` [B, T] written at slots ``pos`` [T]. With ``mask``
        [B, capacity] (1 for every slot that holds or now receives a real token) the rotary
        positions are the real tokens counted before each slot (or ``rpos`` [B, T]).

        Args:
            ids: int64 token ids [B, T].
            pos: int64 cache slots [T] the ids are written at.
            cache: the cache from init_cache.
            mask: optional 0/1 or bool tensor [B, capacity], 1 for every slot that holds or now receives a real token; default None (no padding).
            rpos: optional int64 rotary positions [B, T]; default None computes them from mask.
        Returns:
            the pair (logits [B, T, vocab], the updated cache).
        Raises:
            TS1521: ids hold the image token of a multimodal Gemma 3 folder (a ModelLoadError).
            TS1399: mask has the wrong shape, values other than 0 and 1, or a row without a real token (a ModelLoadError).
        """
        self._check_ids(ids)
        if mask is None:
            logits, new = self.fns[1](self.params, ids, pos, cache)
            return logits, _cache_dtypes(new, cache)
        S = cache["l0"]["k"].shape[2]
        valid = check_mask(mask, ids.shape[0], S, "step")
        if rpos is None:
            rpos = positions(valid)[:, pos]
        logits, new = self.masked_fns[1](self.params, ids, pos, cache, valid, rpos)
        return logits, _cache_dtypes(new, cache)

    def generate(self, ids: torch.Tensor, steps: int, capacity: Optional[int] = None, mask=None) -> torch.Tensor:
        """Greedy decoding: the prompt through the cache, then ``steps`` one token steps. ``mask``
        [B, T] marks the prompt's padding (left padding, as for transformers' generate). The result is
        on the device of ``ids``, whatever device the executor computes on.

        Args:
            ids: int64 prompt token ids [B, T].
            steps: number of tokens to add, an int.
            capacity: cache slots, an int, default None (T + steps).
            mask: optional attention mask [B, T], 0 for left padding; default None.
        Returns:
            int64 tensor [B, T + steps] holding the prompt followed by the greedy tokens, on the device of ids.
        Raises:
            TS1521: ids hold the image token of a multimodal Gemma 3 folder (a ModelLoadError).
            TS1399: mask has the wrong shape, values other than 0 and 1, or a row without a real token (a ModelLoadError).
        """
        B, T = ids.shape
        S = capacity or T + steps
        cache = self.init_cache(B, S)
        full = None
        if mask is not None:
            m = check_mask(mask, B, T, "generate")
            full = torch.zeros(B, S, dtype=torch.bool)
            full[:, :T] = m
            full[:, T:T + steps] = True
            logits, cache = self.step(ids, torch.arange(T), cache, mask=full)
        else:
            logits, cache = self.step(ids, torch.arange(T), cache)
        out = [ids]
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        for t in range(steps):
            out.append(nxt.to(ids.device))    # the result stays on the caller's device (CUDA logits, CPU ids)
            if t == steps - 1:
                break
            logits, cache = self.step(nxt, torch.tensor([T + t]), cache, mask=full)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
        return torch.cat(out, dim=1)

    def __repr__(self):
        c = self.config
        extra = f", {c.moe.experts} experts top {c.moe.k}" if c.moe is not None else ""
        return (f"<truestar.models {c.family} {c.depth} layers, dim {c.dim}, {c.heads}/{c.kv_heads} heads{extra}, "
                f"{self.model.dtype}, {self.model.num_params():,} params>")
