"""Logprobs, sampling masks and keyed draws on the host, in float64, with bits that depend only on
the logits of one row.

A logprob is the log softmax of ``serve.engine.logprobs_rows`` (round once exp and log, a balanced
pairwise sum over the vocabulary padded to a power of two: the same bits on any host and device,
for a row alone or in a batch) over ``z = x / temperature`` (one IEEE division per entry, skipped at
temperature 1) with the entries outside the sampling mask set to -inf, which add an exact zero. So
equal logits and an equal mask give equal logprobs, and a trainer that scores over the sampler's
mask computes the very number the sampler drew with. The probabilities a draw and a nucleus cut use
are those logprobs through the round once exp (``serve.engine.exp_host``), never NumPy's exp, whose
bits depend on the host's CPU and math library.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _scaled(x: np.ndarray, temperature: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if temperature != 1.0:
        x = x / np.float64(temperature)
    return x


def policy_logprobs(logits, tokens, temperature: float = 1.0, masks=None) -> np.ndarray:
    """float64 logprob of ``tokens[r]`` under row r of ``logits`` at ``temperature``, renormalized over
    the kept vocabulary ``masks[r]`` (bool [R, V], None keeps every entry).

    Args:
        logits: [R, V] logits (any float dtype; widened exactly to float64), a NumPy array or tensor.
        tokens: int [R], the token of each row.
        temperature: the sampling temperature, a float > 0, default 1.0.
        masks: optional bool [R, V], True for the entries the sampler could draw.
    Returns:
        float64 [R].
    """
    from ..serve.engine import logprobs_rows
    x = _scaled(_host(logits), temperature)
    if x.ndim != 2:
        raise ValueError("[TS023] policy_logprobs takes [rows, vocab] logits")
    if masks is not None:
        x = np.where(np.asarray(masks, dtype=bool), x, -np.inf)
    lp = logprobs_rows(x)
    t = np.asarray(tokens, dtype=np.int64)
    return lp[np.arange(x.shape[0]), t]


def sampling_mask(logits, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> Optional[np.ndarray]:
    """The vocabulary a draw may pick from: the ``top_k`` largest logits (0 keeps all; equal logits to
    the lower index), then the smallest prefix of them in descending order whose probability at
    ``temperature`` reaches ``top_p`` (at least one entry). None when nothing is cut.

    Args:
        logits: [V] logits of one row.
        temperature: a float > 0, default 1.0.
        top_k: keep this many entries, default 0 (all).
        top_p: nucleus mass, in (0, 1], default 1.0 (all).
    Returns:
        bool [V], or None when every entry is kept.
    """
    from ..serve.engine import exp_host, logprobs_rows
    x = _scaled(_host(logits), temperature)
    v = x.shape[0]
    if top_k <= 0 and top_p >= 1.0:
        return None
    order = np.argsort(-x, kind="stable")
    keep = order if top_k <= 0 else order[:min(int(top_k), v)]
    if top_p < 1.0:
        sub = np.full(v, -np.inf)
        sub[keep] = x[keep]
        p = exp_host(logprobs_rows(sub[None, :])[0][keep])   # round once: the same nucleus on every host
        c = np.cumsum(p)
        n = int(np.searchsorted(c, top_p, side="left")) + 1
        keep = keep[:min(n, keep.shape[0])]
    m = np.zeros(v, dtype=bool)
    m[keep] = True
    return m


def draw(logits, mask: Optional[np.ndarray], temperature: float, seed: int, row: int, step: int) -> int:
    """A keyed draw from the softmax of ``logits / temperature`` over ``mask``: the inverse CDF in
    vocabulary order at a uniform keyed by (seed, row, step), so a rerun draws the same token.
    Temperature 0 or below is greedy (the first index of the largest logit inside the mask).

    Args:
        logits: [V] logits of one row.
        mask: bool [V] or None (all).
        temperature: a float.
        seed: the run's seed, an int.
        row: the rollout index, an int.
        step: the generated token index, an int.
    Returns:
        the token id, an int.
    """
    x = np.asarray(_host(logits), dtype=np.float64)
    if mask is not None:
        x = np.where(mask, x, -np.inf)
    if temperature <= 0.0:
        return int(np.argmax(x))
    from ..serve.engine import exp_host, logprobs_rows
    p = exp_host(logprobs_rows(_scaled(x, temperature)[None, :])[0])   # round once: the same token on every host
    c = np.cumsum(p)
    u = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(row), int(step)]).random() * c[-1]
    t = int(np.searchsorted(c, u, side="right"))
    t = min(t, x.shape[0] - 1)
    while mask is not None and not mask[t] and t > 0:   # u fell on a zero width step: step back
        t -= 1
    return t


def pack_mask(m: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """bool [..., V] packed to uint8 [..., ceil(V / 8)] (None stays None).

    Args:
        m: bool mask array, or None.
    """
    return None if m is None else np.packbits(m, axis=-1)


def unpack_mask(b: Optional[np.ndarray], vocab: int) -> Optional[np.ndarray]:
    """The inverse of ``pack_mask``: uint8 [..., ceil(V / 8)] to bool [..., V] (None stays None).

    Args:
        b: packed mask array, or None.
        vocab: vocabulary size V, the length of the unpacked last dim.
    """
    return None if b is None else np.unpackbits(b, axis=-1, count=vocab).astype(bool)


def _host(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().to(torch.float64).numpy()   # copy, then widen (MPS has no float64)
    except ImportError:
        pass
    return np.asarray(x)
