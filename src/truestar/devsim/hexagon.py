"""Qualcomm Hexagon NPU (HTP) GELU and softmax, fitted to real Snapdragon outputs.

Measured with the Qualcomm AI Hub battery (docs/QAIHUB.md, battery v1) on a Galaxy S26 (Hexagon
v81) through TFLite and QNN DLC, and on a Snapdragon X Elite (v73) through QNN DLC and ONNX Runtime
QNN, with three input seeds: 20261124, 20261128 and 20261129 (the last with the MLP input times
2.5, so 1,895 of its 8,192 GELU inputs sit at |x| >= 3). Fit and held out scores:
``scripts/hexagon_sim_fit.py fit``; numbers in docs/DEVICES.md section 7.

What the data says (not a vendor description; Qualcomm does not document the kernels):

GELU

* GELU is fused into the linear layer before it: its input is the unrounded accumulator, not the
  float16 output of the linear layer.
* the output is ``x * phi(x)`` rounded TOWARD ZERO to float16 (not to nearest). Above the clamp
  every one of 960 measured outputs is x itself cut toward zero; with round to nearest only half of
  them match and the largest miss is two float16 steps (0.0078 near x = 7).
* ``phi`` is a piecewise approximation of the normal CDF. For |x| < 0.6 the whole GELU is one
  quadratic through zero, ``x * (0.50044 + 0.38721 x)``, the same for both signs (the true
  expansion is ``x * (0.5 + 0.39894 x)``). Above, a smooth curve per sign, then a clamp: every input
  at or below -3.02 gives 0 and every input at or above 2.98 gives x (cut toward zero). It is not
  the tanh or sigmoid
  form of GELU, and it is not symmetric (``phi(-x) + phi(x)`` is 1.0008, not 1).
* the device's own arithmetic is coarser than the fit can follow: on the negative side its outputs
  scatter about 2e-5 around any smooth curve (far above a float16 step near the clamp), so there
  only about one output in three is reproduced bit for bit.

softmax (measured on a 64 lane softmax whose input is a matmul times a constant)

* a multiply by a constant in front of softmax is folded into it: softmax reads the unrounded
  product (25% less error to the device than with the product rounded to float16 first).
* the maximum is subtracted, the exponentials are summed to ``s``, and each lane is divided by s
  through an approximate reciprocal: every lane of a row is off by the same factor ``1 + G``, G a
  smooth curve of the mantissa of s that swings between -1.7e-3 and +2e-4 with period one binade.
  The curve is the same on v73 and v81 (correlation of the row factors 0.97). ``SOFTMAX_KNOTS``
  holds it (24 knots over log2 of the mantissa, linear in between, periodic).
* what is left is a per lane scatter the fit does not model (about 4e-4 on v81 and 8e-4 on v73,
  relative), so 45% (v81) and 29% (v73) of held out outputs are bit equal, up from 19% and 17%
  for correct float16.

The polynomials below are the fit (numpy ``polyval`` order, highest power first).
"""

from __future__ import annotations

import numpy as np
import torch

BREAK = 0.6
# measured range of the fit; outside it phi is the measured clamp (0 below, 1 above)
FIT_LIMIT = 3.0

# GELU for |x| < BREAK: x * (MID[0] + MID[1] * x), both signs
MID = (0.5004378132351829, 0.387217488526601)
# phi(|x|) for x <= -BREAK and x >= BREAK
NEG_CURVE = (2.5015061028981385e-05, -0.0041719343512804305, 0.008853492736752469,
             0.10539105362512825, -0.4517633961541039, 0.5000568861793714)
POS_CURVE = (1.2574693798280073e-06, 0.003897467503322901, -0.007787219563119441,
             -0.10731671143252716, 0.45337389352938245, 0.5003220938855734)

# softmax row factor minus one at log2(mantissa of s) = k / 24, k = 0 .. 23
SOFTMAX_KNOTS = (-0.0015663749131788398, -0.0005291322875778663, -8.951153491639852e-06,
                 7.173368873426923e-05, -5.5183162914387916e-05, -0.0005808889843484321,
                 -0.0009289307699924282, -0.0013006834581364638, -0.0015009296918373509,
                 -0.001574544561099582, -0.00118062319408208, -0.0006894718984362516,
                 -0.00013795567208706592, -0.0005152965912226414, -0.0010689537944847589,
                 -0.0015034489854946211, -0.0016821422631364616, -0.0016095115260479486,
                 -0.0013222793343849353, -0.000765922529810593, -0.00028949563338330893,
                 0.00022121469797833402, -0.00034229555127341147, -0.0016965222660008667)


def _root(curve, target: float) -> float:
    """First |x| near FIT_LIMIT where the curve reaches ``target`` (the clamp point)."""
    c = np.array(curve, dtype=np.float64)
    c[-1] -= target
    real = [r.real for r in np.roots(c) if abs(r.imag) < 1e-9 and FIT_LIMIT - 0.5 <= r.real <= 4.0]
    return min(real) if real else FIT_LIMIT


NEG_ZERO = _root(NEG_CURVE, 0.0)
POS_ONE = _root(POS_CURVE, 1.0)


def _poly(c, a: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(a)
    for k in c:
        out = out * a + k
    return out


def toward_zero16(y: torch.Tensor) -> torch.Tensor:
    """Float64 ``y`` rounded toward zero to float16 (returned as float64). Infinity and NaN pass
    through; a finite value beyond the float16 range gives the largest finite float16."""
    n = y.to(torch.float16)
    over = n.to(torch.float64).abs() > y.abs()  # nearest landed further from zero (or on infinity)
    bits = n.view(torch.int16)
    # one step toward zero is the bit pattern minus one for either sign (sign and magnitude)
    return torch.where(over, bits - 1, bits).to(torch.int16).view(torch.float16).to(torch.float64)


def phi(x: torch.Tensor) -> torch.Tensor:
    """The device's normal CDF approximation, float64 in and out."""
    a = x.abs()
    mid = MID[0] + MID[1] * x
    neg = torch.where(a >= NEG_ZERO, torch.zeros_like(a), _poly(NEG_CURVE, a))
    pos = torch.where(a >= POS_ONE, torch.ones_like(a), _poly(POS_CURVE, a))
    return torch.where(a < BREAK, mid, torch.where(x < 0, neg, pos)).clamp(0.0, 1.0)


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Hexagon GELU of float64 ``x``, already cut toward zero to a float16 value (float64 dtype).
    NaN stays NaN; minus infinity gives 0, plus infinity gives infinity."""
    p = phi(torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4))
    out = toward_zero16(torch.where(p == 0, torch.zeros_like(x), x * p))
    out = torch.where(torch.isposinf(x), x, out)
    return torch.where(torch.isnan(x), x, out)


def softmax_factor(s: torch.Tensor) -> torch.Tensor:
    """``1 + G(s)``: what the device's reciprocal of the exponential sum is off by. 1 where s is
    not a positive finite number."""
    ok = torch.isfinite(s) & (s > 0)
    mant = torch.frexp(torch.where(ok, s, torch.ones_like(s)))[0] * 2.0  # [1, 2)
    n = len(SOFTMAX_KNOTS)
    u = torch.log2(mant).clamp(0.0, 1.0) * n
    i = u.floor().clamp(max=n - 1)
    w = u - i
    k = torch.tensor(SOFTMAX_KNOTS + SOFTMAX_KNOTS[:1], dtype=torch.float64, device=s.device)
    i = i.long()
    g = k[i] * (1.0 - w) + k[i + 1] * w
    return torch.where(ok, 1.0 + g, torch.ones_like(s))


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Hexagon softmax of float64 ``x`` along ``dim``, not yet rounded to float16. A row holding
    +inf, only -inf, or NaN gives exactly what IEEE softmax gives (special values were not
    measured on the device)."""
    if x.numel() == 0 or x.dim() == 0:
        return torch.softmax(x, dim if x.dim() else 0)
    e = torch.exp(x - x.amax(dim, keepdim=True))
    s = e.sum(dim, keepdim=True)
    out = e / s * softmax_factor(s)
    return torch.where(torch.isfinite(s) & (s > 0), out, torch.softmax(x, dim))
