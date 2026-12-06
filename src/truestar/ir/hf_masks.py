"""Attention masks without torch.vmap, for torch releases whose torch.export fails inside one.

transformers 4.53 to 4.57 build every attention mask by vmapping a per element mask function
(``masking_utils._vmap_for_bhqkv``) under a torch function mode that turns tensor indexing into
index ops (``TransformGetItemToIndex``). torch 2.8's non strict torch.export asserts inside that
vmap ("Current active mode ... not registered"), so no HF model with those releases exported.

``broadcast_masks()`` evaluates the same mask function once on index tensors shaped to broadcast
against each other ([B,1,1,1], [1,H,1,1], [1,1,Q,1], [1,1,1,KV]) and expands the result to the
shape the vmap would have produced. Every mask function in those releases is elementwise in its
four indices (comparisons, boolean combinations and tensor lookups), so the values are the same,
and plain indexing needs no torch function mode. The swap lives in the transformers module only
inside the ``with`` block.
"""
import contextlib
import sys

import torch

_MODULE = "transformers.masking_utils"
_VMAP_FN = "_vmap_for_bhqkv"
_INDEX_MODE = "TransformGetItemToIndex"


def _broadcast_for_bhqkv(mask_function, bh_indices: bool = True):
    """Drop in for ``_vmap_for_bhqkv(mask_function, bh_indices)``: the same [B,H,Q,KV] (or [Q,KV])
    boolean tensor, computed by broadcasting the four index vectors instead of four nested vmaps."""
    def masks(batch_idx, head_idx, q_idx, kv_idx):
        q, kv = q_idx.shape[0], kv_idx.shape[0]
        if not bh_indices:
            out = mask_function(batch_idx, head_idx, q_idx.view(q, 1), kv_idx.view(1, kv))
            return torch.as_tensor(out, device=q_idx.device).expand(q, kv)
        b, h = batch_idx.shape[0], head_idx.shape[0]
        out = mask_function(batch_idx.view(b, 1, 1, 1), head_idx.view(1, h, 1, 1),
                            q_idx.view(1, 1, q, 1), kv_idx.view(1, 1, 1, kv))
        return torch.as_tensor(out, device=q_idx.device).expand(b, h, q, kv)
    return masks


def applicable() -> bool:
    """True when the imported transformers builds masks with ``_vmap_for_bhqkv`` (4.53 to 4.57)."""
    mod = sys.modules.get(_MODULE)
    return mod is not None and callable(getattr(mod, _VMAP_FN, None))


@contextlib.contextmanager
def broadcast_masks():
    """Inside the block, transformers builds attention masks by broadcasting (see the module doc).
    Yields False, and changes nothing, when the installed transformers has no vmap mask builder."""
    if not applicable():
        yield False
        return
    mod = sys.modules[_MODULE]
    saved = {_VMAP_FN: getattr(mod, _VMAP_FN)}
    setattr(mod, _VMAP_FN, _broadcast_for_bhqkv)
    if hasattr(mod, _INDEX_MODE):          # plain indexing broadcasts; the mode is only needed under vmap
        saved[_INDEX_MODE] = getattr(mod, _INDEX_MODE)
        setattr(mod, _INDEX_MODE, contextlib.nullcontext)
    try:
        yield True
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


__all__ = ["broadcast_masks", "applicable"]



# Hybrid linear attention models of transformers before 5.24 pick their padding mask with
# ``_update_linear_attn_mask(attention_mask, cache_position)``, which branches on the value of
# ``cache_position[0]`` and on ``torch.all(attention_mask == 1)``: torch.export cannot trace either.
# The cases it separates are told apart by shapes alone. The mask covers the whole sequence and the
# forward the new tokens, so a forward that continues a cache has fewer positions than the mask
# (None, as the model gives); a single token is never padding (None); otherwise the forward starts at
# position 0 and the mask is returned. The model returns None for an all ones mask instead; its only
# reader multiplies the hidden states by the mask, and x * 1 = x exactly, so the values are the same.
LINEAR_MASK_CLASSES = {"Qwen3NextModel": "transformers.models.qwen3_next.modeling_qwen3_next"}


def _linear_attn_mask(self, attention_mask, cache_position):
    """Drop in for ``_update_linear_attn_mask`` decided by shapes only (see LINEAR_MASK_CLASSES).

    Two corner cases differ from the model's own choice, and each changes only a padded position's
    own output: a one token prefill whose only token is padding (the model zeroes its state, here
    None), and a continuation whose mask covers only the new tokens (the model gives None, here the
    mask)."""
    if attention_mask is None or attention_mask.dim() != 2:
        return None
    steps = cache_position.shape[0]
    if steps == 1 or attention_mask.shape[1] != steps:
        return None
    return attention_mask


@contextlib.contextmanager
def traceable_linear_masks(model: torch.nn.Module):
    """Inside the block, every module of ``model`` listed in LINEAR_MASK_CLASSES picks its linear
    attention mask by shapes (``_linear_attn_mask``); the instances are restored on exit."""
    import types
    saved = []
    for m in model.modules():
        cls = type(m)
        if LINEAR_MASK_CLASSES.get(cls.__name__) == cls.__module__ and hasattr(cls, "_update_linear_attn_mask"):
            saved.append((m, m.__dict__.get("_update_linear_attn_mask")))
            m._update_linear_attn_mask = types.MethodType(_linear_attn_mask, m)
    try:
        yield [type(m).__name__ for m, _ in saved]
    finally:
        for m, f in saved:
            if f is None:
                m.__dict__.pop("_update_linear_attn_mask", None)
            else:
                m._update_linear_attn_mask = f
