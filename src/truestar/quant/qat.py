"""Quantization aware training on truestar.nn models: fake quantized weights with a straight through
gradient (docs/QUANT.md).

    from truestar import nn, optim
    from truestar.quant import qat

    qm = qat.wrap(net, "int4:g64")            # every Linear but lm_head trains through its int4 weight
    p = net.init(seed=0)                       # the same parameter tree as net

    @truestar.native
    def loss(p: qm.spec, x: Tensor["B", 64, "f32"], y: Tensor["B", 8, "f32"]) -> Tensor["f32"]:
        return ops.mean((qm(p, x) - y) ** 2)

    step = truestar.train_step(loss, optim.AdamW(lr=1e-3))
    ...
    weights = qat.convert(qm, ts.params)      # {path: QuantWeight}, the codes the forward used
    dm, dp = qat.deploy(qm, ts.params)        # quantized layers (the IR op quant_linear) and their leaves

``wrap`` replaces each matching ``nn.Linear`` by a ``QATLinear`` with the same parameters. Its forward
multiplies by the weight's fake quantized value, ``formats.quantize_weight(w, spec).dequantize()``
computed inside the program in float64 by the format's own rules (scale from the amax as the format
stores it, round half to even, saturation, FP8 by its exponent bins) and then cast to the model's
dtype; the gradient with respect to w is the gradient with respect to that value, passed through
unchanged (the straight through estimator: ``w + ops.frozen(fq(w) - w)``).

Formats: ``int8`` (per channel), ``int4:gG`` and ``int4:gG:zp`` (G 32, 64, 128), ``fp8_e4m3:channel``,
``fp8_e4m3:tensor``, ``fp8_e5m2:channel`` and ``fp8_e5m2:tensor`` (FP8 weights and, as the deployed
W8A8 kernels do, FP8 activations per token: amax / max correctly rounded to float32, also straight
through). Every step uses the scale of the current weight, the rule the converted weight
is stored with, so ``convert`` returns exactly the codes and scales the last forward multiplied by
and ``deploy`` runs them on the quantized kernels.

Codes: TS1896 (a format or layer ``wrap`` cannot fake quantize), TS1897 (a converted weight differs
from the forward's fake quantized weight: a bug, never expected).
"""

from __future__ import annotations

import fnmatch
from typing import Any, Dict, Sequence, Tuple

import torch

from ..codes import CodedError
from ..frontend import ops
from ..nn.core import Layer, Param, _dtype, fan_in_uniform, inline, layer
from ..nn.layers import Linear
from . import formats as F

QAT_SPECS = ("int8", "int4:g32", "int4:g64", "int4:g128", "int4:g32:zp", "int4:g64:zp", "int4:g128:zp",
             "fp8_e4m3:channel", "fp8_e4m3:tensor", "fp8_e5m2:channel", "fp8_e5m2:tensor")


class QATError(CodedError, ValueError):
    """A QAT request Truestar cannot honour (TS1896) or a converted weight that differs from the
    forward's fake quantized weight (TS1897)."""

    def __init__(self, message: str, code: str = "TS1896"):
        self.code = code
        super().__init__(f"{code}: {message}")


# ----------------------------------------------------------------------------- the fake quantizer, in the program


@inline
def _floor(y):
    # y float64 with |y| < 2^52: truncate through int64, one less where that is above y
    t = ops.cast(ops.cast(y, "i64"), "f64")
    return t - ops.cast(t > y, "f64")


@inline
def _rne(y):
    # round half to even of float64 y (|y| < 2^52), by exact comparisons only
    f = _floor(y)
    h = f + 0.5
    half = f * 0.5
    odd = ops.cast(_floor(half) != half, "f64")
    up = ops.cast(y > h, "f64") + ops.cast(y == h, "f64") * odd
    return f + up


@inline
def _safe_div(a, s):
    # a / s where s > 0, else 0 (an all zero group stores codes 0)
    pos = s > 0.0
    return ops.where(pos, a / ops.where(pos, s, s * 0.0 + 1.0), a * 0.0)


@inline
def _pow2_below(x, emin, emax):
    # the largest power of two <= x for float64 x in [2^emin, 2^(emax + 1)) (2^emin below that): a scan
    # over every 16th exponent, then over the 15 between, by exact comparisons (no log, no bit cast).
    # Each step reads the previous one once: the compiler's expression walk stays linear
    c16 = x * 0.0 + 2.0 ** emin
    for e in range(emin + 16, emax + 1, 16):
        c16 = ops.where(x >= 2.0 ** e, x * 0.0 + 2.0 ** e, c16)
    p = c16
    for j in range(1, 16):
        c = c16 * 2.0 ** j
        p = ops.where(x >= c, c, p)
    return p


@inline
def _round_float(x, mbits, emin, emax):
    # float64 x >= 0 rounded to nearest even in a float format of mbits fraction bits and normal
    # exponents emin..emax (23, -126, 127: float32; 10, -14, 15: float16), subnormals included. The
    # reference interpreter keeps float32 casts exact by design, so the format's scales round here
    qn = _pow2_below(x, emin, emax) * 2.0 ** (-mbits)
    return _rne(x / qn) * qn


@inline
def _div_f32_rn(a, d):
    # a / d correctly rounded to float32 (a >= 0 float64 holding a float32 value, d a short positive
    # constant, formats.div_f32_rn): the float64 quotient rounded to float32, then its two float32
    # neighbours compared exactly (c d - a is exact), ties to the even one. q's neighbours have the
    # other parity; q = r 2^-23 p with r in [2^23, 2^24], p the binade of the quotient
    x = a / d
    p = _pow2_below(x, -126, 127)
    qn = p * 2.0 ** -23
    r = _rne(x / qn)
    q = r * qn
    top = ops.cast(r == 2.0 ** 24, "f64")
    up = q + qn * (1.0 + top)
    bottom = ops.cast(r == 2.0 ** 23, "f64") * ops.cast(p > 2.0 ** -126, "f64")
    down = q - qn * (1.0 - 0.5 * bottom)
    half = r * 0.5
    q_odd = _floor(half) != half
    best = q
    berr = ops.abs(q * d - a)
    for c in (up, down):
        e = ops.abs(c * d - a)
        take = (c >= 0.0) & ((e < berr) | ((e == berr) & q_odd))
        best = ops.where(take, c, best)
        berr = ops.where(take, e, berr)
    return best


# Every scale below is a reduction's output (the maximum over its group of the rounded per element
# quotients: rounding is monotone, so that is the rounded maximum), so the compiler stores it once
# instead of inlining its rounding into each of its readers.


@inline
def _fq_int8(w64, n, k):
    s = ops.amax(_round_float(ops.abs(w64) / 127.0, 23, -126, 127), dim=1, keepdim=True)
    q = ops.clamp(_rne(_safe_div(w64, s)), -127.0, 127.0)
    return q * s


@inline
def _fq_int4(w64, n, k, g):
    v = ops.reshape(w64, [n, k // g, g])
    s = ops.amax(_round_float(ops.abs(v) / 7.0, 10, -14, 15), dim=2, keepdim=True)
    q = ops.clamp(_rne(_safe_div(v, s)), -8.0, 7.0)
    return ops.reshape(q * s, [n, k])


@inline
def _fq_int4_zp(w64, n, k, g):
    v = ops.reshape(w64, [n, k // g, g])
    lo = ops.clamp(ops.amin(v, dim=2, keepdim=True), max=0.0)
    hi = ops.clamp(ops.amax(v, dim=2, keepdim=True), min=0.0)
    s = ops.amax(_round_float((hi - lo) / 15.0 + v * 0.0, 10, -14, 15), dim=2, keepdim=True)
    z = ops.clamp(_rne(_safe_div(0.0 - lo, s)), 0.0, 15.0)
    u = ops.clamp(_rne(_safe_div(v, s) + z), 0.0, 15.0)
    return ops.reshape((u - z) * s, [n, k])


@inline
def _fp8_round(v, emin, emax, mbits, fmax):
    # nearest FP8 value of float64 v, ties to the even code, saturating at fmax: the quantum of
    # |v| is 2^(e - mbits) in the binade [2^e, 2^(e + 1)), 2^(emin - mbits) below 2^emin
    a = ops.clamp(ops.abs(v), max=fmax)
    qn = a * 0.0 + 2.0 ** (emin - mbits)
    for e in range(emin, emax + 1):
        qn = ops.where(a >= 2.0 ** e, a * 0.0 + 2.0 ** (e - mbits), qn)
    r = _rne(a / qn) * qn
    return ops.where(v < 0.0, 0.0 - r, r)


@inline
def _fq_fp8(w64, n, k, per_channel, emin, emax, mbits, fmax):
    t = _round_float(ops.abs(w64) / fmax, 23, -126, 127)
    if per_channel:
        s = ops.amax(t, dim=1, keepdim=True)
    else:
        s = ops.reshape(ops.amax(t), [1, 1])
    return _fp8_round(_safe_div(w64, s), emin, emax, mbits, fmax) * s


@inline
def _fq_fp8_rows(x64, emin, emax, mbits, fmax):
    # the W8A8 activation rule (quant.native.act_rule): per token scale amax / max correctly rounded
    # to float32, codes the FP8 rounding of x over that scale
    s = ops.amax(_div_f32_rn(ops.abs(x64), fmax), dim=-1, keepdim=True)
    return _fp8_round(_safe_div(x64, s), emin, emax, mbits, fmax) * s


def _kind(spec: str) -> Tuple[str, int, bool]:
    f = F.parse(spec)
    if f.kind == "int8":
        return "int8", 0, True
    if f.kind == "int4":
        return ("int4zp" if f.zp else "int4"), f.group, True
    return f.elem, 0, f.scale == "channel"


def fake_quant(w: torch.Tensor, spec: str, dtype: str = "f32") -> torch.Tensor:
    """The fake quantized value of a weight [N, K] in format ``spec`` (eagerly, the same code the QATLinear
    forward runs in the program): in float64 by the format's rules, then cast to ``dtype``. Equal to
    ``formats.quantize_weight(w, spec).dequantize()`` cast to ``dtype``, bit for bit.

    Args:
        w: float tensor [N, K].
        spec: one of ``QAT_SPECS``.
        dtype: the result's dtype name (default "f32").
    Returns:
        Tensor [N, K] of ``dtype``.
    """
    kind, g, ch = _kind(spec)
    n, k = int(w.shape[0]), int(w.shape[1])
    w64 = w.to(torch.float64)
    if kind == "int8":
        y = _fq_int8(w64, n, k)
    elif kind == "int4zp":
        y = _fq_int4_zp(w64, n, k, g)
    elif kind == "int4":
        y = _fq_int4(w64, n, k, g)
    elif kind == "e4m3":
        y = _fq_fp8(w64, n, k, ch, -6, 8, 3, 448.0)
    else:
        y = _fq_fp8(w64, n, k, ch, -14, 15, 2, 57344.0)
    return y.to(_dtype(dtype))


# ----------------------------------------------------------------------------- the layer


@layer
class QATLinear(Layer):
    """``nn.Linear`` trained through a fake quantized weight: y = x fq(W)^T + b, the gradient of W the
    gradient of fq(W) (straight through). Same parameters as ``nn.Linear``.

    Args:
        d_in: input width (int).
        d_out: output width (int).
        bias: whether there is a bias (default True).
        spec: the weight format, one of ``QAT_SPECS`` (default "int8").
        dtype: parameter dtype name (default "f32").
    """

    d_in: int
    d_out: int
    bias: bool = True
    spec: str = "int8"
    dtype: str = "f32"

    def params(self):
        """``{"w": [d_out, d_in], "b": [d_out]}`` like ``nn.Linear`` (no "b" when ``bias`` is False)."""
        out = {"w": Param((self.d_out, self.d_in), fan_in_uniform(self.d_in))}
        if self.bias:
            out["b"] = Param((self.d_out,), fan_in_uniform(self.d_in))
        return out

    @property
    def qkind(self) -> str:
        """"int8", "int4", "int4zp", "e4m3" or "e5m2"."""
        return _kind(self.spec)[0]

    @property
    def group(self) -> int:
        """The int4 group (0 otherwise)."""
        return _kind(self.spec)[1]

    @property
    def per_channel(self) -> bool:
        """FP8: one scale per output channel (else one per tensor)."""
        return _kind(self.spec)[2]

    def forward(self, p, x):
        """Compute x fq(W)^T + b.

        Args:
            p: parameter tree ``{"w": [d_out, d_in], "b": [d_out]}``.
            x: tensor [..., d_in].
        Returns:
            Tensor [..., d_out].
        """
        if self.qkind == "e4m3":
            x64 = ops.cast(x, "f64")
            xq = _fq_fp8_rows(x64, -6, 8, 3, 448.0)
            x = x + ops.frozen(ops.cast(xq, x.dtype) - x)
        elif self.qkind == "e5m2":
            x64 = ops.cast(x, "f64")
            xq = _fq_fp8_rows(x64, -14, 15, 2, 57344.0)
            x = x + ops.frozen(ops.cast(xq, x.dtype) - x)
        w64 = ops.cast(p["w"], "f64")
        if self.qkind == "int8":
            q = _fq_int8(w64, self.d_out, self.d_in)
        elif self.qkind == "int4zp":
            q = _fq_int4_zp(w64, self.d_out, self.d_in, self.group)
        elif self.qkind == "int4":
            q = _fq_int4(w64, self.d_out, self.d_in, self.group)
        elif self.qkind == "e4m3":
            q = _fq_fp8(w64, self.d_out, self.d_in, self.per_channel, -6, 8, 3, 448.0)
        else:
            q = _fq_fp8(w64, self.d_out, self.d_in, self.per_channel, -14, 15, 2, 57344.0)
        # straight through: the value is q exactly (q - w is exact, the two are within a factor of 2
        # of each other or q is 0, Sterbenz), the derivative is that of w
        w = p["w"] + ops.frozen(ops.cast(q, self.dtype) - p["w"])
        if self.bias:
            return ops.linear(x, w, p["b"])
        return ops.linear(x, w)


# ----------------------------------------------------------------------------- wrap, convert, deploy


def _matches(path: str, patterns: Sequence[str]) -> bool:
    last = path.rsplit(".", 1)[-1]
    return any(fnmatch.fnmatchcase(path, pat) or fnmatch.fnmatchcase(last, pat) for pat in patterns)


def wrap(model: Layer, spec: str = "int8", targets: Sequence[str] = ("*",),
         skip: Sequence[str] = ("lm_head",)) -> Layer:
    """The model with every ``nn.Linear`` matching ``targets`` (and not ``skip``) trained through its
    fake quantized weight.

    Args:
        model: a ``truestar.nn`` layer.
        spec: the weight format, one of ``QAT_SPECS``.
        targets: shell patterns of layer paths or names to fake quantize (default every Linear).
        skip: patterns kept in float (default ("lm_head",)).
    Returns:
        A layer with the same parameter tree as ``model`` (``wrapped.spec == model.spec``).
    Raises:
        TS1896 (QATError): an unknown format, an input width that is not a multiple of the format's
            group, or no Linear matched.
    Example:
        import torch
        from truestar import nn
        from truestar.quant import qat

        net = nn.Sequential(nn.Linear(64, 32, dtype="f64"), nn.Linear(32, 8, dtype="f64"))
        qm = qat.wrap(net, "int4:g32")
        p = net.init(seed=0)
        y = qm(p, torch.randn(4, 64, dtype=torch.float64))
        assert y.shape == (4, 8)
    """
    from ..lora import _rewrite
    if spec not in QAT_SPECS:
        raise QATError(f"QAT format {spec!r}: one of {', '.join(QAT_SPECS)}")
    if isinstance(targets, str):
        targets = (targets,)
    f = F.parse(spec)
    hit = []

    def fn(path, child):
        if not isinstance(child, Linear) or not _matches(path, targets) or _matches(path, skip):
            return None
        if f.group and child.d_in % f.group:
            raise QATError(f"{path}: input width {child.d_in} is not a multiple of the {spec} group {f.group}; "
                           "skip it or pick a smaller group")
        hit.append(path)
        return QATLinear(child.d_in, child.d_out, child.bias, spec, child.dtype)

    out = _rewrite(model, "", fn)
    if not hit:
        raise QATError(f"no Linear layer matches {list(targets)} outside {list(skip)}")
    return out


def qat_layers(model: Layer, prefix: str = "") -> Dict[str, QATLinear]:
    """Every QATLinear of a wrapped model by its path in the parameter tree."""
    out = {}
    for name, child in model.parts.items():
        path = prefix + name
        if isinstance(child, QATLinear):
            out[path] = child
        else:
            out.update(qat_layers(child, path + "."))
    return out


def _get(tree, path):
    for k in path.split("."):
        tree = tree[k]
    return tree


def convert(model: Layer, p: Dict[str, Any], check: bool = True) -> Dict[str, F.QuantWeight]:
    """The quantized weights a trained QAT model stands for: ``formats.quantize_weight`` of each
    QATLinear's float weight, the very codes and scales its forward multiplied by.

    Args:
        model: a model returned by ``wrap``.
        p: its parameter tree.
        check: compare each converted weight (dequantized, cast to the layer dtype) with the forward's
            fake quantized weight, bit for bit (default True).
    Returns:
        ``{path: QuantWeight}``.
    Raises:
        TS1897 (QATError): when ``check`` finds a weight that differs (a bug, never expected).
    """
    out = {}
    for path, lin in qat_layers(model).items():
        w = _get(p, path)["w"]
        qw = F.quantize_weight(w.detach(), lin.spec)
        if check:
            dt = _dtype(lin.dtype)
            want = fake_quant(w.detach(), lin.spec, lin.dtype)
            got = qw.dequantize().to(dt)
            if not torch.equal(got, want):
                bad = int((got != want).sum())
                raise QATError(f"{path}: {bad} converted {lin.spec} weight values differ from the forward's "
                               "fake quantized weight", "TS1897")
        out[path] = qw
    return out


def deploy(model: Layer, p: Dict[str, Any]) -> Tuple[Layer, Dict[str, Any]]:
    """A model whose QATLinears are quantized linears (``models.decoder.QuantizedLinear``, the IR op
    ``quant_linear``: the quantized kernels on CUDA, checked on the first call, exact float64
    dequantization in the reference) and its parameter tree, with the packed leaves of ``convert``.

    Args:
        model: a model returned by ``wrap``.
        p: its parameter tree.
    Returns:
        ``(layer, tree)``: call ``layer(tree, x)``.
    """
    from ..lora import _rewrite, _set_tree
    from ..models.decoder import QuantizedLinear
    from . import native as QN
    weights = convert(model, p)

    def fn(path, child):
        if isinstance(child, QATLinear):
            return QuantizedLinear(child.d_in, child.d_out, child.spec, child.bias, child.dtype)
        return None

    tree = p
    for path, qw in weights.items():
        node = {k: v.contiguous() for k, v in QN.leaves_of(qw).items()}
        b = _get(p, path).get("b")
        if b is not None:
            node["b"] = b
        tree = _set_tree(tree, path, node)
    return _rewrite(model, "", fn), tree


__all__ = ["QATError", "QATLinear", "QAT_SPECS", "convert", "deploy", "fake_quant", "qat_layers", "wrap"]
