"""Traceable twins of torch functions that torch.export cannot trace, used while a module is exported.

``F.one_hot`` and ``F.gaussian_nll_loss`` check their input with a Python ``if`` on a value (the
largest class, a negative variance), so torch.export stops at a data dependent branch and nothing
of the model imports. While ``import_module`` exports, a TorchFunctionMode replaces each call with
the same computation written in ops torch.export records, and the check becomes a ``require`` op
(ir/require.py): the program stops with TS505 on an input where the PyTorch function raises. Only
the calls listed here are replaced; every other function runs as it is.

* ``one_hot(t, num_classes)`` with a fixed class count: ``t[..., None] == arange(num_classes)`` as
  int64, every entry required to be in ``[0, num_classes)``. With ``num_classes=-1`` the output
  size is the data's largest class plus one, a data dependent shape: left to torch.export.
* ``ctc_loss``: torch.export cannot trace it (its output size depends on the longest target). The
  twin is the forward recursion of CTC over the fixed number of time steps (``ctc_loss_twin``), with
  padded or concatenated targets, every reduction and ``zero_infinity``; lengths out of range stop
  the program.
* ``gaussian_nll_loss(input, target, var, full, eps, reduction)``: ``0.5 (log v + (input -
  target)^2 / v)``, plus ``0.5 log(2 pi)`` when ``full``, with ``v = max(var, eps)``, reduced as asked;
  the clamp passes the gradient through unchanged where it clamps, as PyTorch's in place clamp
  under ``no_grad`` does. ``var`` of the input's shape, of its shape without the last dim, or with a
  last dim of 1; a negative entry is required not to exist (NaN is not negative, as in PyTorch).
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode


def _require(ok: torch.Tensor, message: str) -> torch.Tensor:
    from . import require  # noqa: F401  (registers torch.ops.truestar.require)
    return torch.ops.truestar.require(ok, message)


def one_hot_twin(t: torch.Tensor, num_classes: int = -1):
    """``F.one_hot`` in traceable ops, every class required to be in ``[0, num_classes)``.

    Args:
        t: the int64 class indices.
        num_classes: the class count.

    Returns:
        The int64 one hot tensor, or ``NotImplemented`` (the call is left to torch) for a class count
        of -1 or a dtype other than int64.
    """
    if num_classes is None or num_classes < 0 or t.dtype != torch.int64:
        return NotImplemented
    ok = _require((t >= 0) & (t < num_classes), f"one_hot: every class must be in [0, {num_classes})")
    hit = t.unsqueeze(-1) == torch.arange(num_classes, device=t.device)
    return (hit & ok.unsqueeze(-1)).long()


def gaussian_nll_twin(input, target, var, full=False, eps=1e-6, reduction="mean"):
    """``F.gaussian_nll_loss`` in traceable ops, a negative variance stopping the program (TS505).

    Args:
        input: the predicted means.
        target: the targets.
        var: the variances (a tensor or a number).
        full: add the constant ``0.5 log(2 pi)``.
        eps: the variance clamp.
        reduction: ``"none"``, ``"mean"`` or ``"sum"``.

    Returns:
        The loss, or ``NotImplemented`` (the call is left to torch) for arguments it does not cover.
    """
    if not all(isinstance(v, torch.Tensor) for v in (input, target)):
        return NotImplemented
    if not isinstance(var, torch.Tensor):
        var = torch.full_like(input, float(var))
    if var.shape != input.shape:
        if input.shape[:-1] == var.shape:
            var = var.unsqueeze(-1)
        elif not (input.shape[:-1] == var.shape[:-1] and var.shape[-1] == 1):
            return NotImplemented          # PyTorch's own call raises the size error
    if reduction not in ("none", "mean", "sum"):
        return NotImplemented
    ok = _require(~(var < 0), "gaussian_nll_loss: var has negative entry/entries")
    clamped = torch.clamp(var, min=eps)
    # the value of the clamp, the gradient of the identity (finite entries; inf stays itself)
    v = torch.where(torch.isfinite(var), clamped.detach() + (var - var.detach()), var)
    v = torch.where(ok, v, torch.nan)        # reads the requirement, so it stays in the program
    loss = 0.5 * (torch.log(v) + (input - target) ** 2 / v)
    if full:
        loss = loss + 0.5 * math.log(2 * math.pi)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def _lse(*xs):
    """log(sum(exp)) of equally shaped tensors, -inf when all are -inf (no NaN from inf - inf)."""
    m = xs[0]
    for x in xs[1:]:
        m = torch.maximum(m, x)
    finite = torch.isfinite(m)
    safe = torch.where(finite, m, torch.zeros_like(m)).detach()      # a shift: no gradient of its own
    total = torch.where(finite, sum(torch.exp(x - safe) for x in xs), torch.ones_like(m))
    return torch.where(finite, safe + torch.log(total), m)


def ctc_loss_twin(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean",
                  zero_infinity=False):
    """The CTC forward recursion over the T steps of log_probs [T, N, C] (or [T, C]) with targets
    [N, S] padded (or one concatenated row), as masked vector ops: alpha over the 2S + 1 labels with
    blanks between, the skip allowed between different labels, each sequence frozen after its
    input length, the loss -log(alpha[2L] + alpha[2L - 1]) at its target length L."""
    if not all(isinstance(v, torch.Tensor) for v in (log_probs, targets, input_lengths, target_lengths)):
        return NotImplemented
    if reduction not in ("none", "mean", "sum") or not log_probs.dtype.is_floating_point:
        return NotImplemented
    unbatched = log_probs.dim() == 2
    if unbatched:
        log_probs, targets = log_probs.unsqueeze(1), targets.unsqueeze(0)
        input_lengths, target_lengths = input_lengths.reshape(1), target_lengths.reshape(1)
    T, N, C = log_probs.shape
    il, tl = input_lengths.to(torch.int64), target_lengths.to(torch.int64)
    if targets.dim() == 1:          # concatenated: row n starts at the sum of the earlier lengths
        S = targets.shape[0]
        start = torch.cumsum(tl, 0) - tl
        at = start.unsqueeze(1) + torch.arange(S, device=targets.device)
        tg = targets.to(torch.int64).gather(0, at.clamp(max=max(S - 1, 0)).reshape(-1)).reshape(N, S)
    else:
        S = targets.shape[1]
        tg = targets.to(torch.int64)
    ok = _require((il >= 0) & (il <= T) & (tl >= 0) & (tl <= S),
                  "ctc_loss: an input length is above the time steps or a target length above the targets")
    K = 2 * S + 1
    pos = torch.arange(K, device=log_probs.device)
    lab = torch.full((N, K), blank, dtype=torch.int64, device=log_probs.device)
    lab = torch.where((pos % 2 == 1).unsqueeze(0), tg.gather(1, (pos // 2).clamp(max=max(S - 1, 0)).expand(N, K)), lab)
    prev2 = torch.cat([lab[:, :2], lab[:, :-2]], 1) if K > 2 else lab
    skip = (pos.unsqueeze(0) >= 2) & (lab != blank) & (lab != prev2)
    valid = pos.unsqueeze(0) < (2 * tl + 1).unsqueeze(1)
    ninf = torch.full((N, K), float("-inf"), dtype=log_probs.dtype, device=log_probs.device)
    emit = log_probs.gather(2, lab.unsqueeze(0).expand(T, N, K))          # [T, N, K]
    alpha = torch.where((pos.unsqueeze(0) < 2) & valid, emit[0], ninf)
    for t in range(1, T):
        a1 = torch.cat([ninf[:, :1], alpha[:, :-1]], 1)
        a2 = torch.where(skip, torch.cat([ninf[:, :2], alpha[:, :-2]], 1), ninf)
        new = torch.where(valid, _lse(alpha, a1, a2) + emit[t], ninf)
        alpha = torch.where((t < il).unsqueeze(1), new, alpha)
    last = (2 * tl).unsqueeze(1)
    end = alpha.gather(1, last)[:, 0]
    end2 = torch.where(tl > 0, alpha.gather(1, (last - 1).clamp(min=0))[:, 0], torch.full_like(end, float("-inf")))
    nll = -_lse(end, end2)
    nll = torch.where(il > 0, nll, torch.where(tl > 0, torch.full_like(nll, float("inf")), torch.zeros_like(nll)))
    if zero_infinity:
        nll = torch.where(torch.isinf(nll), torch.zeros_like(nll), nll)
    nll = torch.where(ok.all(), nll, torch.nan)        # reads the requirement, so it stays in the program
    if reduction == "mean":
        return (nll / tl.clamp(min=1).to(nll.dtype)).mean()
    if reduction == "sum":
        return nll.sum()
    return nll[0] if unbatched else nll


TWINS = {F.one_hot: one_hot_twin, F.gaussian_nll_loss: gaussian_nll_twin, F.ctc_loss: ctc_loss_twin}


class _Twins(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        twin = TWINS.get(func)
        if twin is not None:
            out = twin(*args, **kwargs)
            if out is not NotImplemented:
                return out
        return func(*args, **kwargs)


@contextlib.contextmanager
def twins():
    """Inside the block, the functions of ``TWINS`` run as their traceable twins."""
    with _Twins():
        yield


__all__ = ["TWINS", "twins", "one_hot_twin", "gaussian_nll_twin"]
