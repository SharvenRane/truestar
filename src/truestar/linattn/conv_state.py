"""``causal_conv_state``: the short causal convolution of linear attention and SSM layers, with its
carried state, as one op (docs/LINEAR_ATTENTION.md section 14).

Every Mamba 2 SSD, Gated DeltaNet and Kimi Delta Attention layer runs a depthwise causal
convolution of kernel K (4 in every family measured) over its mixed projections before the
recurrence. Without a cache it pads K - 1 zeros on the left; with a cache it carries the last
``width`` inputs (the convolution state) from one call to the next. transformers writes that as a
chain of plain ops (a pad or a cat, a conv1d, a slice, a SiLU, and a copy of the tail into the
cache). Here it is one definition:

    z = [s0 | x]                       (s0: [B, C, width], zeros when absent; x: [B, C, T])
    y[b, c, t] = act(bias[c] + sum_j w[c, j] * z[b, c, width - (K - 1) + t + j]),  j = 0 .. K - 1
    S = z[:, :, T:]                    (the last ``width`` inputs: the state for the next call)

with ``width >= K - 1`` and ``act`` the identity or SiLU. A prompt is the call from no state, a
second prompt chunk the call from a state, a decode step the call with T = 1.

* ``reference``: the definition in float64 (every window as one product and sum).
* ``torch_form``: the CPU implementation: the K taps as K multiplies and K - 1 adds in a fixed
  order (tap 0 first), the bias after them, then SiLU, in float32 (float64 for float64 inputs).
  Every element is computed on its own, and SiLU uses ``exp`` below (exactly rounded ops only)
  instead of torch's, whose vectorized body and scalar tail differ in the last bit: so an element's
  bits do not depend on where it sits (the batch, the row length, a prompt cut into steps).
* ``conv_triton.forward``: the CUDA kernel (Triton): the same order per element, one program per
  batch row, block of channels and block of steps. No reduction across programs, so it is batch
  invariant and bitwise run to run by construction.
* ``tolerance``: the per element bound against float64, derived below, normalized by the sum of
  the term magnitudes ``M = sum_j |w_j z_j| + |bias|`` (``magnitude``).

The bound. In a working precision with unit roundoff u, the K products, K - 1 adds and the bias add
give a pre activation ``a`` with ``|a_hat - a| <= gamma_(K+1) M`` (Higham, Accuracy and Stability,
section 3.1; ``gamma_n = n u / (1 - n u)``). SiLU's derivative lies in [-0.1, 1.1], and its own
evaluation (an exp, an add, a divide, a multiply) adds at most 4 u |y| more. With ``|y| <= M``
(``|silu(a)| <= |a|``), the error over ``max(|y|, M)`` is at most ``1.1 gamma_(K+1) + 4 u``; the
bar is that, rounded up to whole u. The state result is a copy of inputs, so it must be exact.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

ACTIVATIONS = ("", "silu")
_last: Dict[str, object] = {}


class ConvStateError(ValueError):
    """Arguments ``causal_conv_state`` does not take (shapes, dtypes, width, activation); code TS1061,
    a refused linear attention family call."""

    code = "TS1061"


def last_call() -> Dict[str, object]:
    """What the last ``causal_conv_state`` call ran: impl (``triton`` or ``torch``), shapes."""
    return dict(_last)


def check_args(x, s0, w, b, width: int, activation: str) -> None:
    """Refuse arguments ``causal_conv_state`` does not take.

    Args:
        x: the ``[B, C, T]`` input.
        s0: the ``[B, C, width]`` initial state, or None.
        w: the ``[C, K]`` weights.
        b: the ``[C]`` bias, or None.
        width: the state width (at least K - 1).
        activation: one of ``ACTIVATIONS``.

    Raises:
        ConvStateError: naming the argument and what it must be.
    """
    if activation not in ACTIVATIONS:
        raise ConvStateError(f"causal_conv_state: activation must be one of {ACTIVATIONS}, got {activation!r}")
    if x.dim() != 3:
        raise ConvStateError(f"causal_conv_state: x must be [B, C, T], got {tuple(x.shape)}")
    B, C, T = x.shape
    if T == 0:
        raise ConvStateError("causal_conv_state: x has no steps (T = 0); a call carries at least one step")
    if w.dim() != 2 or w.shape[0] != C:
        raise ConvStateError(f"causal_conv_state: w must be [C, K] with C = {C}, got {tuple(w.shape)}")
    K = w.shape[1]
    if not isinstance(width, int) or isinstance(width, bool) or width < K - 1:
        raise ConvStateError(f"causal_conv_state: width must be an int of at least K - 1 = {K - 1}, got {width!r}")
    if s0 is not None and tuple(s0.shape) != (B, C, width):
        raise ConvStateError(f"causal_conv_state: s0 must be [B, C, width] = {(B, C, width)}, got {tuple(s0.shape)}")
    if b is not None and tuple(b.shape) != (C,):
        raise ConvStateError(f"causal_conv_state: bias must be [C] = {(C,)}, got {tuple(b.shape)}")
    for name, t in (("x", x), ("s0", s0), ("w", w), ("bias", b)):
        if t is not None and (not t.dtype.is_floating_point or t.dtype != x.dtype):
            raise ConvStateError(f"causal_conv_state: {name} must be floating point with x's dtype {x.dtype}, "
                                 f"got {t.dtype}")


def _full(x, s0, width: int, dtype):
    B, C, _ = x.shape
    s = x.new_zeros((B, C, width), dtype=dtype) if s0 is None else s0.to(dtype)
    return torch.cat([s, x.to(dtype)], dim=-1)


def reference(x, s0, w, b, width: int, activation: str = "") -> Tuple[torch.Tensor, torch.Tensor]:
    """(y, S) by the definition, in float64."""
    z = _full(x, s0, width, torch.float64)
    K, T = w.shape[1], x.shape[-1]
    windows = z[..., width - (K - 1):].unfold(-1, K, 1)                 # [B, C, T, K]
    a = (windows * w.to(torch.float64)[None, :, None, :]).sum(-1)
    if b is not None:
        a = a + b.to(torch.float64)[None, :, None]
    y = F.silu(a) if activation == "silu" else a
    return y, z[..., T:].contiguous()


def magnitude(x, s0, w, b, width: int) -> torch.Tensor:
    """``M = sum_j |w_j z_j| + |bias|`` per output element, in float64: the scale of ``tolerance``."""
    ab = None if b is None else b.abs()
    return reference(x.abs(), None if s0 is None else s0.abs(), w.abs(), ab, width, "")[0]


def compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype the op computes in: float64 for float64, else float32.

    Args:
        dtype: the input dtype.
    """
    return torch.float64 if dtype == torch.float64 else torch.float32


def unit_roundoff(dtype: torch.dtype) -> float:
    """The unit roundoff of a float dtype.

    Args:
        dtype: float64, float32, float16 or bfloat16.
    """
    return {torch.float64: 2.0 ** -53, torch.float32: 2.0 ** -24, torch.float16: 2.0 ** -11,
            torch.bfloat16: 2.0 ** -8}[dtype]


def tolerance(dtype: torch.dtype, K: int) -> float:
    """The bound of the module docstring for outputs of ``dtype`` (16 bit inputs compute in float32
    and round once at the end, which the 4 u term covers in the output's own u)."""
    u = unit_roundoff(compute_dtype(dtype))
    n = K + 1
    gamma = n * u / (1 - n * u)
    bound = 1.1 * gamma + 4 * unit_roundoff(dtype)
    uo = unit_roundoff(dtype)
    return math.ceil(bound / uo) * uo


def _gamma_bar(dtype: torch.dtype, n: int, extra_u: float) -> float:
    """``gamma_n`` in the compute precision plus ``extra_u`` units of the output's u, rounded up to
    whole u of the output."""
    u = unit_roundoff(compute_dtype(dtype))
    uo = unit_roundoff(dtype)
    n = max(int(n), 1)
    gamma = n * u / (1 - n * u) if n * u < 0.5 else 1.0
    return math.ceil((gamma + extra_u * uo) / uo) * uo


# The derivative ops (causal_conv_state_vjp and _jvp, docs/LINEAR_ATTENTION.md section 14). Their
# compiled form is autograd / forward AD through ``torch_form`` in the compute precision. Each
# result element is a sum of L products (L = K + 1 for the cotangents of x and s0 and for the
# tangent of y with one tangent per operand at most 2 K + 1; L = B T + 1 for the cotangents of w and
# b, summed over every batch row and step), each product carrying SiLU's slope s(a). With
# ``G = |g| (|s(a)| + 0.5 M)`` per output element (g the cotangent of y; |s'| <= 0.5 and the
# pre activation a is itself off by at most gamma_(K+1) M), the error of an element is at most
# ``(gamma_(L+2) + 12 u) Mg``, where Mg is the same derivative of the identity convolution with
# every operand and cotangent replaced by its absolute value (12 u: the slope's own evaluation, an
# exp, a divide and three products, each within 2 u). That is ``grad_tolerance`` over
# ``vjp_magnitude`` / ``jvp_magnitude``. The tangent of the state is a copy of the tangents: exact.
# For the cotangents of w and b (L = B T + 1) this is a worst case bound: measured on random data it
# sits 50 to 470 times above the rounding (the x, s0 and y tangent bars 7.5 to 17 times), still 8 to
# 70 times tighter than the base bar they had before.


def grad_tolerance(dtype: torch.dtype, L: int) -> float:
    """The bar of a derivative op's element over its term magnitude for a sum of L products: a worst
    case bound (for the w and b cotangents, L = B T + 1, 50 to 470 times the rounding measured on
    random data)."""
    return _gamma_bar(dtype, L + 2, 12.0)


def _slope_weight(x, s0, w, b, width, activation):
    """|s(a)| + 0.5 M per element of y (1 for the identity), in float64."""
    if activation != "silu":
        return None
    a, _ = reference(x, s0, w, b, width, "")
    sig = torch.sigmoid(a)
    slope = sig * (1 + a * (1 - sig))
    return slope.abs() + 0.5 * magnitude(x, s0, w, b, width)


def _absf(t):
    return None if t is None else t.to(torch.float64).abs()


def vjp_magnitude(x, s0, w, b, width, activation, dy, dS, wrt: int) -> torch.Tensor:
    """Mg for the cotangent of operand ``wrt`` (0 x, 1 s0, 2 w, 3 b), float64."""
    ins = [_absf(t) for t in (x, s0, w, b)]
    sw = _slope_weight(*[None if t is None else t.to(torch.float64) for t in (x, s0, w, b)], width, activation)
    gy = None if dy is None else (_absf(dy) if sw is None else _absf(dy) * sw)
    with torch.enable_grad():
        leaves = [None if t is None else t.detach().requires_grad_(j == wrt) for j, t in enumerate(ins)]
        y, S = reference(*leaves, width, "")
        pairs = [(r, d) for r, d in ((y, gy), (S, _absf(dS))) if d is not None and r.requires_grad]
        if not pairs:
            return torch.zeros_like(ins[wrt])
        (g,) = torch.autograd.grad([r for r, _ in pairs], [leaves[wrt]], [d for _, d in pairs], allow_unused=True)
    return torch.zeros_like(ins[wrt]) if g is None else g


def vjp_length(x, wrt: int, K: int) -> int:
    """The number of terms each entry of the cotangent of operand ``wrt`` sums, for its error bound.

    Args:
        x: the input.
        wrt: the operand index (0 x, 1 s0, then the weights and bias).
        K: the kernel width.

    Returns:
        ``K + 1`` for x and s0, ``B * T + 1`` for the weights and bias.
    """
    B, _, T = x.shape
    return K + 1 if wrt in (0, 1) else B * T + 1


def jvp_magnitude(x, s0, w, b, width, activation, tx, ts0, tw, tb) -> torch.Tensor:
    """Mg for the tangent of y, float64: the identity convolution's tangent with absolute values
    (|w| |tz| + |tw| |z| + |tb|), times |s(a)| + 0.5 M."""
    ins = [_absf(t) for t in (x, s0, w, b)]
    tans = [_absf(t) for t in (tx, ts0, tw, tb)]
    zero = [None if t is None else torch.zeros_like(t) for t in ins]
    total = None
    for j in range(4):                 # one operand's tangent at a time (the identity conv is linear in each)
        if ins[j] is None or tans[j] is None:
            continue
        def f(xj, j=j):
            args = list(ins)
            args[j] = xj
            return reference(*args, width, "")[0]
        part = torch.func.jvp(f, (ins[j],), (tans[j],))[1]
        total = part if total is None else total + part
    if total is None:
        total = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    sw = _slope_weight(*[None if t is None else t.to(torch.float64) for t in (x, s0, w, b)], width, activation)
    return total if sw is None else total * sw


def torch_form(x, s0, w, b, width: int, activation: str = "") -> Tuple[torch.Tensor, torch.Tensor]:
    """The fixed order implementation in PyTorch (the CPU kernel; also differentiable)."""
    cd = compute_dtype(x.dtype)
    z = _full(x, s0, width, cd)
    K, T = w.shape[1], x.shape[-1]
    off = width - (K - 1)
    wc = w.to(cd)
    acc = z[..., off:off + T] * wc[:, 0, None]
    for j in range(1, K):
        acc = acc + z[..., off + j:off + j + T] * wc[:, j, None]
    if b is not None:
        acc = acc + b.to(cd)[None, :, None]
    if activation == "silu":
        acc = silu(acc)
    return acc.to(x.dtype).contiguous(), z[..., T:].to(x.dtype).contiguous()


_LN2_HI = {torch.float32: 0.693145751953125, torch.float64: 0.6931471803691238}       # few bits: n * hi exact
_LN2_LO = {torch.float32: 1.4286068203094172e-06, torch.float64: 1.9082149292705877e-10}
_EXP_TERMS = {torch.float32: 9, torch.float64: 15}


def exp(a: torch.Tensor) -> torch.Tensor:
    """exp of a float32 or float64 tensor from exactly rounded elementwise ops only (round, multiply,
    add, ldexp): ``2^n p(r)``, ``n = round(a / ln 2)``, ``r = a - n ln 2`` in two parts, ``p`` the
    Taylor polynomial by Horner. torch's own exp runs a vectorized body and a scalar tail that can
    differ in the last bit, so an element's result would depend on where it sits in the tensor; this
    one is the same bits wherever it sits. Error within 2 u up to the overflow bound; exp(-inf) = 0,
    exp(+inf) = inf, NaN stays NaN. The scale 2^n is applied in two exact halves: one power 2^n can
    overflow (2^128 in float32) where p 2^n does not."""
    dt = a.dtype
    a = a.clamp(-2000.0, 2000.0)                 # beyond every exponent range: 0 or inf either way
    n = torch.round(a * (1.0 / math.log(2.0)))
    r = (a - n * _LN2_HI[dt]) - n * _LN2_LO[dt]
    p = torch.ones_like(r)
    for k in range(_EXP_TERMS[dt], 0, -1):
        p = p * r * (1.0 / k) + 1.0
    h = torch.floor(n * 0.5)
    return torch.ldexp(torch.ldexp(p, h), n - h)


def silu(a: torch.Tensor) -> torch.Tensor:
    """``a / (1 + exp(-a))`` with ``exp`` above: position independent bits (the CPU form's SiLU)."""
    return a / (exp(-a) + 1.0)


def causal_conv_state(x: torch.Tensor, s0: Optional[torch.Tensor], w: torch.Tensor, b: Optional[torch.Tensor],
                      width: int, activation: str = "", impl: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """(y [B, C, T] in x's dtype, S [B, C, width]): the Triton kernel on CUDA, ``torch_form``
    elsewhere (``impl="torch"`` forces it, ``impl="triton"`` refuses to run anything else)."""
    check_args(x, s0, w, b, width, activation)
    from . import conv_triton as CT
    use = impl or ("triton" if x.is_cuda and CT.available() else "torch")
    if use == "triton":
        if not (x.is_cuda and CT.available()):
            raise ConvStateError("causal_conv_state: impl='triton' needs CUDA tensors and Triton")
        y, S = CT.forward(x, s0, w, b, width, activation)
    elif use == "torch":
        y, S = torch_form(x, s0, w, b, width, activation)
    else:
        raise ConvStateError(f"causal_conv_state: impl must be None, 'torch' or 'triton', got {impl!r}")
    _last.clear()
    _last.update(impl=use, shape=tuple(x.shape), width=width, K=w.shape[1], activation=activation,
                 dtype=str(x.dtype))
    return y, S
