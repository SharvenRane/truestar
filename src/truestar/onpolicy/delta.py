"""Delta weight sync, trainer to sampler: only the elements whose bits changed since the last sync.

Each leaf is compared with the sender's copy of what the sampler holds, as raw bits (bfloat16 and
float16 as 16 bit words, float32 as 32 bit words), and sent in the smallest of four forms:

* ``same``: nothing changed (a header only);
* ``sparse``: uint32 indices of the changed elements and their new words;
* ``bitmap``: one bit per element (packed) and the new words of the set bits;
* ``full``: every word.

The receiver writes the words in place and hashes the result: the digest must equal the trainer's
(``param_digest``), else TS1832 and nothing is claimed. Bytes are counted as the payload arrays plus
a 16 byte header per leaf, the size a wire format of these arrays has.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .version import PolicyError, PolicyVersion, _leaves, param_digest

HEADER = 16
_WORD = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _words(t) -> np.ndarray:
    import torch
    t = t.detach().contiguous().cpu()
    return t.view(torch.uint8).numpy().view(_WORD[t.element_size()]).reshape(-1).copy()


def full_bytes(params) -> int:
    """Bytes of a full sync: every leaf's raw bytes plus its header.

    Args:
        params: the parameter tree (nested dicts of tensors).
    """
    return sum(t.numel() * t.element_size() + HEADER for _, t in _leaves(params))


@dataclass
class Delta:
    """One sync: per leaf name ``(form, arrays)``, the trainer's ``digest`` after it and the
    ``version``. ``nbytes`` is the size sent, ``full`` the size of a full sync.

    Args:
        parts: leaf name to ``(form, arrays)``; form is ``same``, ``sparse``, ``bitmap`` or ``full``.
        digest: ``param_digest`` of the trainer's weights after this sync.
        version: the PolicyVersion of those weights, or None.
        nbytes: bytes sent, headers included.
        full: bytes of a full sync.
        forms: number of leaves per form.
    """

    parts: Dict[str, Tuple[str, tuple]]
    digest: str
    version: Optional[PolicyVersion]
    nbytes: int
    full: int
    forms: Dict[str, int] = field(default_factory=dict)


class DeltaSender:
    """Trainer side. ``encode(params)`` returns the Delta that turns the sampler's last synced
    weights into ``params`` and remembers ``params`` as synced.

    Args:
        params: the weights the sampler starts with (sent in full once, outside the deltas).
    """

    def __init__(self, params):
        self.last = {name: _words(t) for name, t in _leaves(params)}

    def encode(self, params, version: Optional[PolicyVersion] = None) -> Delta:
        """The delta from the last synced weights to ``params``.

        Args:
            params: the trainer's new weights (the dtype the sampler runs).
            version: the PolicyVersion they are, default None.
        Returns:
            a Delta.
        """
        parts, nbytes, full, forms = {}, 0, 0, {}
        for name, t in _leaves(params):
            w = _words(t)
            old = self.last[name]
            ch = np.flatnonzero(w != old)
            n, k, es = w.size, ch.size, w.itemsize
            sizes = {"same": 0 if k == 0 else None, "sparse": k * (4 + es), "bitmap": (n + 7) // 8 + k * es,
                     "full": n * es}
            form = min((s, f) for f, s in sizes.items() if s is not None)[1]
            if form == "same":
                arrays = ()
            elif form == "sparse":
                arrays = (ch.astype(np.uint32), w[ch])
            elif form == "bitmap":
                arrays = (np.packbits(w != old), w[ch])
            else:
                arrays = (w,)
            parts[name] = (form, arrays)
            nbytes += HEADER + sum(a.nbytes for a in arrays)
            full += HEADER + n * es
            forms[form] = forms.get(form, 0) + 1
            self.last[name] = w
        return Delta(parts, param_digest(params), version, nbytes, full, forms)


def apply_delta(params, delta: Delta) -> None:
    """Write a Delta into the sampler's weights in place and check the result's digest.

    Args:
        params: the sampler's weights (a nested dict of tensors, on any device).
        delta: from ``DeltaSender.encode``.
    Raises:
        TS1832: after the write the weights do not hash to the trainer's digest (PolicyError).
    """
    import torch
    for name, t in _leaves(params):
        form, arrays = delta.parts[name]
        if form == "same":
            continue
        w = _words(t)
        if form == "sparse":
            w[arrays[0].astype(np.int64)] = arrays[1]
        elif form == "bitmap":
            hit = np.unpackbits(arrays[0], count=w.size).astype(bool)
            w[hit] = arrays[1]
        else:
            w = arrays[0].copy()
        new = torch.from_numpy(w.view(np.uint8)).view(t.dtype).reshape(t.shape)
        with torch.no_grad():
            t.copy_(new.to(t.device))
    got = param_digest(params)
    if got != delta.digest:
        raise PolicyError("TS1832", f"after the delta the sampler's weights hash to {got[:12]}..., the trainer's to "
                          f"{delta.digest[:12]}...; resync in full")
