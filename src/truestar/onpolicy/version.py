"""Policy version tags: a content digest of the parameters plus a step counter on every sample, and
the staleness rule the trainer enforces by code.

* TS1830: a sample is older than the trainer allows (``max_lag`` optimizer steps behind).
* TS1831: a sample's digest is not the digest the trainer had at that step: the sampler ran other
  weights than the ones it claims (a missed or corrupt weight sync).
"""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, NamedTuple

from ..codes import CodedError


class PolicyError(CodedError, RuntimeError):
    """A refused sample or weight sync; ``code`` is TS1830 (stale), TS1831 (digest of another policy)
    or TS1832 (a delta whose result does not hash to the trainer's weights).

    Args:
        code: the TS code, a str.
        message: what was refused.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class PolicyVersion(NamedTuple):
    """The policy a sample came from.

    Args:
        step: optimizer steps taken.
        digest: ``param_digest`` of the weights.
    """

    step: int
    digest: str


def _leaves(tree, prefix=""):
    if isinstance(tree, dict):
        for k in sorted(tree):
            yield from _leaves(tree[k], f"{prefix}{k}.")
    else:
        yield prefix[:-1], tree


def param_digest(params) -> str:
    """blake2b (16 bytes, hex) over every leaf in key order: its name, dtype, shape and raw bytes. Equal
    digests mean bitwise equal parameters.

    Args:
        params: a nested dict of tensors.
    Returns:
        the hex digest, a str of 32 characters.
    """
    import torch
    h = hashlib.blake2b(digest_size=16)
    for name, t in _leaves(params):
        t = t.detach().contiguous().cpu()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


class PolicyClock:
    """The trainer's record of its policy versions. ``current`` is the newest; ``advance(params)``
    records the next one after an optimizer step; ``check(versions)`` refuses a sample more than
    ``max_lag`` steps old (TS1830) or one whose digest is not the trainer's at its step (TS1831).

    Args:
        params: the starting parameters.
        max_lag: optimizer steps a sample may lag the current policy, an int >= 0 (0: strictly on policy).
    """

    def __init__(self, params, max_lag: int = 0):
        if max_lag < 0:
            raise ValueError("[TS023] max_lag must be 0 or more")
        self.max_lag = int(max_lag)
        self.history: Dict[int, str] = {0: param_digest(params)}
        self.step = 0

    @property
    def current(self) -> PolicyVersion:
        """The newest version."""
        return PolicyVersion(self.step, self.history[self.step])

    def advance(self, params) -> PolicyVersion:
        """Record the parameters after one more optimizer step.

        Args:
            params: the new parameters.
        Returns:
            the new current PolicyVersion.
        """
        self.step += 1
        self.history[self.step] = param_digest(params)
        for s in [s for s in self.history if s < self.step - self.max_lag]:
            del self.history[s]
        return self.current

    def check(self, versions: Iterable) -> None:
        """Refuse stale or foreign samples.

        Args:
            versions: PolicyVersion values, or objects with a ``version`` attribute (rollouts).
        Raises:
            TS1830: a version more than ``max_lag`` steps behind the current one (PolicyError).
            TS1831: a version whose digest is not the trainer's digest at that step (PolicyError).
        """
        for v in versions:
            v = getattr(v, "version", v)
            if v is None:
                raise PolicyError("TS1830", "a sample carries no policy version; the sampler must tag every sample")
            lag = self.step - int(v.step)
            if lag > self.max_lag or lag < 0:
                raise PolicyError("TS1830", f"sample from policy step {v.step}, trainer at step {self.step}: "
                                  f"lag {lag}, the limit is {self.max_lag}")
            want = self.history.get(int(v.step))
            if want != v.digest:
                raise PolicyError("TS1831", f"sample tagged step {v.step} with digest {v.digest[:12]}..., the "
                                  f"trainer's weights at that step hash to {str(want)[:12]}...")
