"""log_softmax and cross entropy without the cancellation of ``1 - p`` when one class holds almost all
the mass.

Two classes, logits ``[m, 0]``, target 0, ``a = exp(-m)``: the loss is ``log1p(a)`` and the gradient of
the logits is ``[-a / (1 + a), a / (1 + a)]``. The textbook forms compute the loss as
``log(1 + a)`` and the target's gradient as ``p_t - 1`` with ``p_t = 1 / (1 + a)``. Once ``1 + a``
rounds to 1 (float32 from m near 16.6, float64 from m near 36.7) both are 0, while the other class's
gradient ``p_1 = a / (1 + a)`` is still right: the gradient no longer sums to zero, and a float64
reference written the textbook way loses the same value, so comparing with it cannot see the loss.

The forms here change only the class that holds more than half the mass of its row (``p > 1/2``):

* its log probability is ``-log1p(rest)``, ``rest`` the sum of ``exp(x_j - max)`` over the other
  classes (the class is then the row's unique maximum, so ``rest`` leaves out exactly that class);
* its gradient through ``log_softmax`` is ``g (1 - p) - p (sum(g) - g)`` with ``1 - p = -expm1(y)``
  instead of ``g - p sum(g)``;
* the cross entropy target's gradient is ``-(sum of the other classes' p)`` instead of ``p_t - 1``,
  and its loss ``log1p(other / p_t)`` instead of ``-log p_t``.

Every other entry is computed by the same operations as before, so it keeps its bits. These are the
float64 reference forms (ir/reference.py, ir/fused_ce.py) and the torch fallbacks of the compiled
path (compiler/fused_ce.py); the IR gradient rules, the kernel lowering and the CUDA row kernel use
the same rule in their own ops. ``StableLogSoftmax`` and ``stable_reference`` give grad_check's float64
torch reference the same forms.
"""

from __future__ import annotations

import contextlib

import torch

HALF = 0.5   # p above it: the class is its row's unique maximum and 1 - p cancels in p - 1
NEAR_HALF = -0.7   # a log probability below it is a p below 0.4966: never a p above HALF


def nll(lsm: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """The loss of ``pick`` alone: ``-log p_t`` per row, ``log1p(other / p_t)`` where ``p_t > 1/2``.

    Args:
        lsm: [N, C] log probabilities.
        idx: [N, 1] int64 target per row.
    Returns:
        [N] losses, the bits of ``pick``'s.
    """
    lt = lsm.gather(1, idx).squeeze(1)
    if not bool((lt > NEAR_HALF).any()):
        return -lt
    return pick(lsm, idx)[0]


def log_softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """``x - max - log(sum(exp(x - max)))`` along ``dim``; the entry of a row whose sum is below 2 and
    that is the row's maximum (it holds more than half the mass) is ``-log1p(rest)`` instead.

    Args:
        x: a floating tensor.
        dim: the dim to normalize along.
    Returns:
        The log probabilities, in x's dtype.
    """
    m = x.amax(dim=dim, keepdim=True)
    shifted = x - m
    e = torch.exp(shifted)
    total = e.sum(dim=dim, keepdim=True)
    y = shifted - torch.log(total)
    top = shifted == 0
    rest = torch.where(top, torch.zeros((), dtype=x.dtype, device=x.device), e).sum(dim=dim, keepdim=True)
    # shifted is +0.0 there, so 0 - log1p(0) is +0.0 as the old form gives, not -0.0
    return torch.where(top & (total < 2), shifted - torch.log1p(rest), y)


def log_softmax_backward(g: torch.Tensor, y: torch.Tensor, dim: int) -> torch.Tensor:
    """The gradient of ``y = log_softmax(x)`` for the cotangent ``g``: ``g - p sum(g)``, and on an entry
    with ``p > 1/2`` the same value as ``g (1 - p) - p (sum(g) - g)`` with ``1 - p = -expm1(y)``.

    Args:
        g: the cotangent of y.
        y: the log probabilities (accurate near 0 for the form to help: ``log_softmax`` above).
        dim: the dim y was normalized along.
    Returns:
        The gradient of x.
    """
    p = torch.exp(y)
    total = g.sum(dim=dim, keepdim=True)
    old = g - p * total
    new = g * torch.neg(torch.expm1(y)) - p * (total - g)
    return torch.where(p > HALF, new, old)


def pick(lsm: torch.Tensor, idx: torch.Tensor):
    """Per row of a cross entropy over classes (dim 1): (loss ``-log p_t``, ``p = exp(lsm)``, the
    target's gradient ``p_t - 1``), with the loss ``log1p(other / p_t)`` and the gradient
    ``-other`` where ``p_t > 1/2`` (``other`` the sum of p over the other classes).

    Args:
        lsm: [N, C] log probabilities (torch.log_softmax is fine: p of the other classes is accurate
            relative to itself whatever the rounding of the row's log sum).
        idx: [N, 1] int64 target per row (any class on a row that is not counted).
    Returns:
        (nll [N], p [N, C], target gradient [N]).
    """
    p = torch.exp(lsm)
    pt = p.gather(1, idx).squeeze(1)
    lt = lsm.gather(1, idx).squeeze(1)
    nll = -lt
    if not bool((lt > NEAR_HALF).any()):     # no row with p_t > 1/2: the textbook forms, no more work
        return nll, p, pt - 1.0
    other = p.scatter(1, idx, 0.0).sum(1)
    big = pt > HALF
    nll = torch.where(big, torch.log1p(other / pt), nll)
    gt = torch.where(big, 0.0 - other, pt - 1.0)      # 0 - 0 is +0.0, the sign p_t - 1 gives at p_t = 1
    return nll, p, gt


class StableLogSoftmax(torch.autograd.Function):
    """``log_softmax`` above, differentiated by ``log_softmax_backward`` (twice differentiable: the
    backward is written in differentiable torch ops)."""

    @staticmethod
    def forward(ctx, x, dim):
        """The stable ``log_softmax`` of ``x`` along ``dim``, kept for the backward.

        Args:
            ctx: the autograd context.
            x: the logits.
            dim: the class dim.
        """
        y = log_softmax(x, dim)
        ctx.dim = dim
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, g):
        """The input gradient for the cotangent ``g`` (none for ``dim``).

        Args:
            ctx: the autograd context.
            g: the cotangent of the output.
        """
        (y,) = ctx.saved_tensors
        return log_softmax_backward(g, y, ctx.dim), None


class _StableReferenceMode(torch.overrides.TorchFunctionMode):
    """Float64 torch reference: ``log_softmax`` and class index ``cross_entropy`` (no label smoothing) on
    floating tensors through the forms above; every other call, and every other dtype, as torch runs it."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        F = torch.nn.functional
        if func in (torch.log_softmax, F.log_softmax, torch.Tensor.log_softmax, torch.special.log_softmax):
            x = args[0] if args else kwargs.pop("input", kwargs.pop("self", None))
            rest = list(args[1:])
            dim = rest[0] if rest else kwargs.get("dim")
            at = 2 if func is F.log_softmax else 1      # F.log_softmax(input, dim, _stacklevel, dtype)
            dtype = rest[at] if len(rest) > at else kwargs.get("dtype")
            if isinstance(x, torch.Tensor) and x.dtype == torch.float64 and dtype in (None, torch.float64) \
                    and isinstance(dim, int) and x.dim() > 0:
                return StableLogSoftmax.apply(x, dim % x.dim())
        elif func is F.cross_entropy:
            names = ["input", "target", "weight", "size_average", "ignore_index", "reduce", "reduction",
                     "label_smoothing"]
            bound = dict(zip(names, args))
            bound.update(kwargs)
            x, t = bound.get("input"), bound.get("target")
            if isinstance(x, torch.Tensor) and isinstance(t, torch.Tensor) and x.dtype == torch.float64 \
                    and not t.is_floating_point() and x.dim() >= 1 and float(bound.get("label_smoothing", 0.0)) == 0.0 \
                    and bound.get("size_average") is None and bound.get("reduce") is None:
                cd = 1 if x.dim() >= 2 else 0
                lsm = StableLogSoftmax.apply(x, cd)
                return F.nll_loss(lsm, t, weight=bound.get("weight"), ignore_index=int(bound.get("ignore_index", -100)),
                                  reduction=bound.get("reduction", "mean"))
        return func(*args, **kwargs)


@contextlib.contextmanager
def stable_reference():
    """Inside the block, float64 ``log_softmax`` and ``cross_entropy`` calls of torch take the forms above."""
    with _StableReferenceMode():
        yield
