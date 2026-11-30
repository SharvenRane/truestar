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
