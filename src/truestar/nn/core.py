"""The pieces every layer is made of: immutable configs, explicit parameter trees, keyed initializers.

A layer is a frozen dataclass holding only its configuration (sizes, flags, dtype). It owns no
tensors. Its parameters are a plain nested dict of tensors that the caller holds and passes in:

    lin = nn.Linear(16, 4)
    p = lin.init(seed=0)            # {"w": f32[4, 16], "b": f32[4]}, the same bits on every backend
    y = lin(p, x)                   # eager: runs through PyTorch
    lin.spec                        # {"w": Tensor[4, 16], "b": Tensor[4]}, for a native signature

Inside a native function the same call ``lin(p, x)`` is translated from the source of
``Linear.forward`` (it is inlined, like a call to another native function), so one definition runs
eagerly, compiles, and is differentiated by the IR's autodiff.

Initialization is keyed: every parameter is drawn from ``truestar.rng`` at the key
``fold(seed, path)`` where ``path`` is its place in the tree (``"blocks.0.attn.q.w"``). A draw
depends on nothing else: not on how many layers were built before, not on the device, not on a
global generator. Adding a layer does not change the initial values of any other layer.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import functools
import math
from typing import Any, Dict, Iterator, Optional, Tuple

import torch

from .. import rng
from ..codes import CodedError, fix_line
from ..frontend.types import DTYPES, TensorSpec, parse_dim

# ----------------------------------------------------------------------------- initializers


def fans(shape: Tuple[int, ...]) -> Tuple[int, int]:
    """(fan_in, fan_out) of a weight as torch.nn.init computes them: dims 1 and 0 times the product
    of the remaining (receptive field) dims; a 1D tensor has fan_in = fan_out = its length.

    Args:
        shape: shape of a weight, a tuple of ints with at least one dim.
    Returns:
        The pair ``(fan_in, fan_out)`` of ints.
    Raises:
        ValueError: when ``shape`` has no dims.
    Example:
        from truestar import nn

        assert nn.fans((3, 4)) == (4, 3)
        assert nn.fans((8, 3, 5, 5)) == (75, 200)
        assert nn.fans((7,)) == (7, 7)
        print(nn.fans((8, 3, 5, 5)))
    """
    if len(shape) == 0:
        raise ValueError("[TS1800] fan in and fan out need a tensor of at least one dim")
    if len(shape) == 1:
        return int(shape[0]), int(shape[0])
    rf = math.prod(shape[2:]) if len(shape) > 2 else 1
    return int(shape[1]) * rf, int(shape[0]) * rf


def gain(nonlinearity: str = "linear", param: Optional[float] = None) -> float:
    """The gain torch.nn.init.calculate_gain gives ``nonlinearity`` (linear, conv, sigmoid 1; tanh
    5/3; relu sqrt 2; leaky_relu sqrt(2 / (1 + a^2)) with a = ``param`` or 0.01; selu 3/4).

    Args:
        nonlinearity: name such as "linear", "conv2d", "sigmoid", "tanh", "relu", "leaky_relu" or "selu" (default
            "linear").
        param: the negative slope of "leaky_relu" (float, default None meaning 0.01); read only for that name.
    Returns:
        The gain as a float.
    Raises:
        ValueError: when there is no gain for ``nonlinearity``.
    Example:
        import math
        from truestar import nn

        assert nn.gain("linear") == 1.0
        assert nn.gain("tanh") == 5.0 / 3
        assert math.isclose(nn.gain("relu"), math.sqrt(2.0))
        print(nn.gain("leaky_relu", 0.2))
    """
    if nonlinearity in ("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d",
                        "conv_transpose3d", "sigmoid"):
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        a = 0.01 if param is None else float(param)
        return math.sqrt(2.0 / (1 + a ** 2))
    if nonlinearity == "selu":
        return 3.0 / 4
    raise ValueError(f"[TS1800] no gain for nonlinearity {nonlinearity!r}")


@dataclasses.dataclass(frozen=True)
class Init:
    """How one parameter is drawn. ``kind`` is "normal" (``scale`` is the standard deviation),
    "uniform" (on [-scale, scale)), "constant" (every entry equals ``scale``), "trunc_normal"
    (standard deviation ``scale``, cut to [``lo``, ``hi``], torch's trunc_normal_ by inverse CDF), or a
    shape dependent scheme whose bound or deviation comes from the parameter's fans at draw time:
    "xavier_uniform", "xavier_normal" (``scale`` is the gain), "kaiming_uniform", "kaiming_normal"
    (``scale`` is the gain, ``mode`` "fan_in" or "fan_out").

    Args:
        kind: the scheme, one of "normal", "uniform", "constant", "trunc_normal", "xavier_uniform", "xavier_normal",
            "kaiming_uniform" or "kaiming_normal".
        scale: standard deviation, bound, constant value or gain, as the scheme reads it (float).
        lo: lower cut of "trunc_normal" (float, default -2.0).
        hi: upper cut of "trunc_normal" (float, default 2.0).
        mode: "fan_in" or "fan_out", read by the kaiming schemes (default "fan_in").
    Example:
        import torch
        from truestar import nn

        init = nn.Init("uniform", 0.5)
        lin = nn.Linear(8, 8, dtype="f64")
        p = lin.init(seed=0, rules={"w": init})
        assert p["w"].abs().max() < 0.5
        print(init.kind, init.scale)
    """

    kind: str
    scale: float
    lo: float = -2.0
    hi: float = 2.0
    mode: str = "fan_in"

    def resolve(self, shape: Tuple[int, ...]) -> "Init":
        """The plain normal or uniform Init a shape dependent scheme is for this shape.

        Args:
            shape: shape of the parameter the fans are taken from (tuple of ints, at least one dim for the shape
                dependent schemes).
        Returns:
            The Init itself for "normal", "uniform", "constant" and "trunc_normal"; for the xavier and kaiming schemes
            a new Init of kind "normal" or "uniform" with the standard deviation or bound those fans give.
        """
        if self.kind in ("xavier_uniform", "xavier_normal"):
            fi, fo = fans(shape)
            std = self.scale * math.sqrt(2.0 / float(fi + fo))
            return Init("uniform", math.sqrt(3.0) * std) if self.kind == "xavier_uniform" else Init("normal", std)
        if self.kind in ("kaiming_uniform", "kaiming_normal"):
            fi, fo = fans(shape)
            std = self.scale / math.sqrt(fi if self.mode == "fan_in" else fo)
            return Init("uniform", math.sqrt(3.0) * std) if self.kind == "kaiming_uniform" else Init("normal", std)
        return self

    def draw(self, shape: Tuple[int, ...], dtype: torch.dtype, key: int, site: str) -> torch.Tensor:
        """Draw a tensor of ``shape`` and ``dtype`` from this initializer at ``key``.

        Args:
            shape: shape of the tensor to draw.
            dtype: torch dtype of the result.
            key: int key of the draw (``param_key(seed, path)`` for a layer parameter).
            site: name of the random site of the draw, the parameter's path for a layer parameter.
        Returns:
            The drawn tensor; the same bits on every backend for the same arguments. A "constant" initializer
            ignores ``key`` and ``site``.
        Raises:
            ValueError: when ``kind`` is not a known initializer.
        """
        if self.kind == "constant":
            return torch.full(shape, float(self.scale), dtype=dtype)
        if self.kind.startswith(("xavier", "kaiming")):
            return self.resolve(shape).draw(shape, dtype, key, site)
        # draw in float64 when the parameter is float64, else in float32 (rng's float32 path is
        # computed in float32 arithmetic with fixed rounding), then convert: same bits everywhere
        work = torch.float64 if dtype == torch.float64 else torch.float32
        if self.kind == "normal":
            z = rng.generate("normal", shape, work, key, site, backend="torch")
            return (z * self.scale).to(dtype)
        if self.kind == "uniform":
            u = rng.generate("uniform", shape, work, key, site, backend="torch")
            return ((u * 2.0 - 1.0) * self.scale).to(dtype)
        if self.kind == "trunc_normal":
            # torch.nn.init.trunc_normal_'s method, in float64 from keyed float64 uniforms: map
            # U[0, 1) onto [2 cdf(lo) - 1, 2 cdf(hi) - 1), erfinv, scale, clamp into [lo, hi]
            u = rng.generate("uniform", shape, torch.float64, key, site, backend="torch")
            a = 2.0 * _normal_cdf(self.lo / self.scale) - 1.0
            b = 2.0 * _normal_cdf(self.hi / self.scale) - 1.0
            z = torch.erfinv(a + (b - a) * u) * (self.scale * math.sqrt(2.0))
            return z.clamp(self.lo, self.hi).to(dtype)
        raise ValueError(f"[TS1800] unknown initializer kind {self.kind!r}")


def _normal_cdf(x: float) -> float:
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def normal(std: float) -> Init:
    """Initializer drawing from a normal distribution with mean 0 and standard deviation ``std``.

    Args:
        std: standard deviation (float).
    Returns:
        An Init of kind "normal" with that standard deviation and mean 0.
    Example:
        from truestar import nn

        lin = nn.Linear(64, 64, dtype="f64")
        w = lin.init(seed=0, rules={"w": nn.normal(0.02)})["w"]
        assert abs(w.std().item() - 0.02) < 0.002
        print(round(w.std().item(), 3))
    """
    return Init("normal", float(std))


def uniform(bound: float) -> Init:
    """Initializer drawing uniformly from [-bound, bound).

    Args:
        bound: half width of the interval (float).
    Returns:
        An Init of kind "uniform" on [-bound, bound).
    Example:
        from truestar import nn

        lin = nn.Linear(8, 8, dtype="f64")
        w = lin.init(seed=0, rules={"w": nn.uniform(0.1)})["w"]
        assert w.min() >= -0.1 and w.max() < 0.1
        print(nn.uniform(0.1).kind)
    """
    return Init("uniform", float(bound))


def constant(value: float) -> Init:
    """Initializer filling every element with ``value``.

    Args:
        value: the number every element equals (float).
    Returns:
        An Init of kind "constant".
    Example:
        import torch
        from truestar import nn

        lin = nn.Linear(3, 2, dtype="f64")
        p = lin.init(seed=0, rules={"b": nn.constant(0.5)})
        assert torch.equal(p["b"], torch.full((2,), 0.5, dtype=torch.float64))
        print(p["b"])
    """
    return Init("constant", float(value))


zeros = constant(0.0)
ones = constant(1.0)


def trunc_normal(std: float = 1.0, lo: float = -2.0, hi: float = 2.0) -> Init:
    """Normal with standard deviation ``std`` (before the cut) truncated to [lo, hi] (absolute
    bounds, as torch.nn.init.trunc_normal_); ViT and timm models start from it.

    Args:
        std: standard deviation of the normal before the cut (default 1.0); must be above 0.
        lo: lower bound of every drawn value (default -2.0).
        hi: upper bound of every drawn value (default 2.0); must be above ``lo``.
    Returns:
        An :class:`Init` of kind "trunc_normal". Pass it in ``layer.init(seed, rules={"w": nn.trunc_normal()})``
        or as the ``Param`` initializer of a layer; the draw is keyed, so the same seed gives the same bits.
    Raises:
        ValueError: when ``lo`` is not below ``hi`` or ``std`` is not above 0.
    Example:
        import torch
        from truestar import nn

        init = nn.trunc_normal(std=0.02, lo=-0.04, hi=0.04)
        assert init.kind == "trunc_normal" and init.lo == -0.04 and init.hi == 0.04

        lin = nn.Linear(16, 16, dtype="f64")
        p = lin.init(seed=0, rules={"w": init})
        assert p["w"].abs().max() <= 0.04
        assert torch.equal(p["w"], lin.init(seed=0, rules={"w": init})["w"])
        assert torch.equal(p["b"], lin.init(seed=0)["b"])   # another parameter keeps its bits

        try:
            nn.trunc_normal(lo=1.0, hi=-1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("lo must be below hi")
    """
    if not lo < hi or not std > 0:
        raise ValueError(f"[TS1800] need lo < hi and std > 0, got {lo}, {hi}, {std}")
    return Init("trunc_normal", float(std), float(lo), float(hi))


def xavier_uniform(gain: float = 1.0) -> Init:
    """U[-b, b] with b = gain sqrt(6 / (fan_in + fan_out)) from the parameter's shape (Glorot).

    Args:
        gain: multiplier of the bound (default 1.0); ``nn.gain("relu")`` gives the usual value for relu.
    Returns:
        An :class:`Init` of kind "xavier_uniform". The bound is worked out from the shape of each
        parameter it is applied to, at draw time. Pass it in ``layer.init(seed, rules={"w": nn.xavier_uniform()})``
        or as the ``Param`` initializer of a layer.
    Example:
        import math

        import torch
        from truestar import nn

        init = nn.xavier_uniform()
        assert init.kind == "xavier_uniform" and nn.xavier_uniform(2.0).scale == 2.0

        lin = nn.Linear(4, 6, dtype="f64")
        p = lin.init(seed=0, rules={"w": init})
        bound = math.sqrt(6.0 / (4 + 6))
        assert p["w"].abs().max() <= bound
        assert p["w"].abs().max() > 0.5 * bound
        assert torch.equal(p["b"], lin.init(seed=0)["b"])   # another parameter keeps its bits
    """
    return Init("xavier_uniform", float(gain))


def xavier_normal(gain: float = 1.0) -> Init:
    """N(0, std^2) with std = gain sqrt(2 / (fan_in + fan_out)).

    Args:
        gain: multiplier of the standard deviation (float, default 1.0).
    Returns:
        An Init of kind "xavier_normal"; the standard deviation is taken from the parameter's fans when it is drawn.
    Example:
        import math
        from truestar import nn

        lin = nn.Linear(200, 100, dtype="f64")
        w = lin.init(seed=0, rules={"w": nn.xavier_normal()})["w"]
        assert abs(w.std().item() - math.sqrt(2.0 / 300)) < 0.005
        print(nn.xavier_normal(2.0).scale)
    """
    return Init("xavier_normal", float(gain))


def _kaiming(kind, a, mode, nonlinearity):
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"[TS1800] mode must be 'fan_in' or 'fan_out', got {mode!r}")
    return Init(kind, gain(nonlinearity, a), mode=mode)


def kaiming_uniform(a: float = 0.0, mode: str = "fan_in", nonlinearity: str = "leaky_relu") -> Init:
    """U[-b, b] with b = gain sqrt(3 / fan) (He), torch.nn.init.kaiming_uniform_'s arguments.
    ``kaiming_uniform(a=sqrt(5))`` is torch.nn's default Linear and Conv weight bound 1 / sqrt(fan_in).

    Args:
        a: negative slope of the leaky relu the gain is taken for (float, default 0.0).
        mode: "fan_in" or "fan_out", the fan the bound divides by (default "fan_in").
        nonlinearity: name the gain is taken for (default "leaky_relu"), as in ``gain``.
    Returns:
        An Init of kind "kaiming_uniform".
    Raises:
        ValueError: when ``mode`` is neither "fan_in" nor "fan_out", or the gain is unknown.
    Example:
        import math
        from truestar import nn

        lin = nn.Linear(16, 4, dtype="f64")
        w = lin.init(seed=0, rules={"w": nn.kaiming_uniform(a=math.sqrt(5))})["w"]
        assert w.abs().max() <= 1 / math.sqrt(16)
        print(nn.kaiming_uniform().kind)
    """
    return _kaiming("kaiming_uniform", a, mode, nonlinearity)


def kaiming_normal(a: float = 0.0, mode: str = "fan_in", nonlinearity: str = "leaky_relu") -> Init:
    """N(0, std^2) with std = gain / sqrt(fan).

    Args:
        a: negative slope of the leaky relu the gain is taken for (float, default 0.0).
        mode: "fan_in" or "fan_out", the fan the standard deviation divides by (default "fan_in").
        nonlinearity: name the gain is taken for (default "leaky_relu"), as in ``gain``.
    Returns:
        An Init of kind "kaiming_normal".
    Raises:
        ValueError: when ``mode`` is neither "fan_in" nor "fan_out", or the gain is unknown.
    Example:
        import math
        from truestar import nn

        lin = nn.Linear(256, 128, dtype="f64")
        w = lin.init(seed=0, rules={"w": nn.kaiming_normal(nonlinearity="relu")})["w"]
        assert abs(w.std().item() - math.sqrt(2.0 / 256)) < 0.005
        print(nn.kaiming_normal().kind)
    """
    return _kaiming("kaiming_normal", a, mode, nonlinearity)


def fan_in_uniform(fan_in: int) -> Init:
    """Uniform on [-1/sqrt(fan_in), 1/sqrt(fan_in)): the scale torch.nn uses by default for linear and
    conv weights and biases, so trained models start from the same distribution.

    Args:
        fan_in: number of inputs each output reads (int; values below 1 count as 1).
    Returns:
        An Init drawing uniformly on [-1/sqrt(fan_in), 1/sqrt(fan_in)).
    Example:
        import math
        from truestar import nn

        lin = nn.Linear(16, 4, dtype="f64")
        p = lin.init(seed=0, rules={"w": nn.fan_in_uniform(16)})
        assert p["w"].abs().max() < 1 / math.sqrt(16)
        print(nn.fan_in_uniform(16).scale)
    """
    return uniform(1.0 / math.sqrt(max(int(fan_in), 1)))


@dataclasses.dataclass(frozen=True)
class Param:
    """One parameter of a layer: its shape (ints), how it is initialized and, when it differs from
    the layer's dtype, its own dtype (a torch dtype or a name; the packed codes and scales of a
    quantized linear, ``truestar.quant.native``).

    Args:
        shape: shape of the tensor, a tuple of ints.
        init: the Init the tensor is drawn from.
        dtype: the parameter's own torch dtype or dtype name when it differs from the layer's (default None, the
            layer's dtype).
    Example:
        from truestar import nn

        param = nn.Param((3, 4), nn.normal(0.02))
        assert param.shape == (3, 4) and param.init.kind == "normal"
        print(param.shape, param.init.scale)
    """

    shape: Tuple[int, ...]
    init: Init
    dtype: Any = None


def _dtype(name: str) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    try:
        return DTYPES[name]
    except KeyError:
        raise ValueError(f"[TS1801] unknown dtype {name!r}; use one of f32, f64, bf16, f16") from None


def param_key(seed: int, path: str) -> int:
    """The key a parameter at ``path`` is drawn with: ``rng.fold(seed, path)``.

    Args:
        seed: the integer seed of the run.
        path: dotted path of the parameter in the tree, such as "blocks.0.attn.q.w" (str).
    Returns:
        The int key of that parameter, ``rng.fold(seed, path)``; it depends on the seed and the path only.
    Example:
        from truestar import nn

        k = nn.param_key(0, "blocks.0.attn.q.w")
        assert k == nn.param_key(0, "blocks.0.attn.q.w")
        assert k != nn.param_key(1, "blocks.0.attn.q.w") and k != nn.param_key(0, "blocks.1.attn.q.w")
        print(isinstance(k, int))
    """
    return rng.fold(rng.as_u64(int(seed)), path)


# ----------------------------------------------------------------------------- inlined callables


class Inline:
    """A plain Python function written in the native subset, usable two ways: called eagerly it runs
    as Python through PyTorch; called inside a native function it is translated from its source
    and inlined. Losses and the layer forwards are Inline.

    Args:
        fn: the plain Python function written in the native subset.
        name: name used for the wrapper and for the random sites inside it (str, default None, the function's own
            name).
    Example:
        import torch
        from truestar import nn, ops

        def square_relu(x):
            return ops.relu(x) * ops.relu(x)

        f = nn.Inline(square_relu)
        y = f(torch.tensor([-2.0, 3.0], dtype=torch.float64))
        assert torch.equal(y, torch.tensor([0.0, 9.0], dtype=torch.float64))
        print(y)
    """

    def __init__(self, fn, name: Optional[str] = None):
        self.fn = fn
        self.name = name or fn.__name__
        self.__doc__ = fn.__doc__
        self.__name__ = self.name
        self.__wrapped__ = fn

    @functools.cached_property
    def native(self):
        """The wrapped function as a ``NativeFunction`` named after this layer."""
        from ..frontend.function import NativeFunction

        nf = NativeFunction(self.fn, eager=False)
        nf.name = self.name   # random sites inside are named after it (``loss/Linear#0/...``)
        return nf

    def __truestar_inline__(self):
        return self.native, ()

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __repr__(self):
        return f"<truestar.nn inline {self.name}>"


def inline(fn) -> Inline:
    """Wrap ``fn`` as an :class:`Inline`: called eagerly it runs as Python, called inside a native function its
    translated source is inlined. Usable as a decorator.

    Args:
        fn: a function written in the native subset (``truestar.ops`` calls and static Python), taking tensors
            and plain values, with no free variable that is a tensor.
    Returns:
        An :class:`Inline` with the name and docstring of ``fn``. Calling it with torch tensors returns what
        ``fn`` returns; calling it inside a ``truestar.native`` function translates the source of ``fn`` into
        the same program, so its gradient comes with everything else.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn, ops

        @nn.inline
        def relu_sq(x):
            return ops.relu(x) ** 2

        x = torch.tensor([-1.0, 2.0, 3.0], dtype=torch.float64)
        y = relu_sq(x)
        assert torch.equal(y, torch.tensor([0.0, 4.0, 9.0], dtype=torch.float64))

        @truestar.native
        def f(x: Tensor["N", "f64"]):
            return relu_sq(x)

        z = f(x)
        assert torch.allclose(z.double(), y, atol=1e-12)
    """
    return Inline(fn)


# ----------------------------------------------------------------------------- the layer base


_NATIVE_METHODS: Dict[Tuple[type, str], Any] = {}


class ParamTreeError(CodedError, KeyError):
    """A layer was called with a parameter tree that has no entry for one of its sublayers (TS023)."""

    code = "TS023"

    def __str__(self) -> str:
        text = str(self.args[0]) if self.args else ""
        return text + fix_line(text)


class LayerConfigError(CodedError, ValueError):
    """A layer was built with a size or dtype it cannot have (TS023)."""

    code = "TS023"


def native_method(cls, name: str = "forward"):
    """The native function translated from ``cls.<name>`` (cached per class). Its first parameter
    is ``self``, which a call binds to the (static) config object."""
    key = (cls, name)
    nf = _NATIVE_METHODS.get(key)
    if nf is None:
        from ..frontend.function import NativeFunction

        nf = NativeFunction(getattr(cls, name), eager=False)
        nf.name = cls.__name__ if name == "forward" else f"{cls.__name__}.{name}"
        _NATIVE_METHODS[key] = nf
    return nf


def _rule_fn(rules):
    if rules is None or callable(rules):
        return rules
    if not isinstance(rules, dict):
        raise TypeError(f"[TS1800] rules must be a dict of pattern -> Init or a function, got {type(rules).__name__}")
    for k, v in rules.items():
        if not isinstance(v, Init):
            raise TypeError(f"[TS1800] rules[{k!r}] must be an Init, got {type(v).__name__}")

    def rule(path, prm):
        for pat, init in rules.items():
            if fnmatch.fnmatchcase(path, pat):
                return init
        return None

    return rule


class Layer:
    """Base class of every layer. Subclasses are frozen dataclasses and define:

    * ``params()``: ``{name: Param}`` of their own tensors (default none);
    * ``children()``: ``{name: Layer}`` of the layers they are built from (default none);
    * ``state()``: ``{name: Param}`` of carried non trained values, such as batch norm running
      statistics (default none);
    * ``forward(self, ...)``: written in the native subset (``truestar.ops``, static Python on the
      config). It is run eagerly when the layer is called outside a native function and translated
      from its source inside one.

    The trees are derived from those three methods: ``spec`` and ``init`` for parameters,
    ``state_spec`` and ``init_state`` for state. A layer with neither params nor state is called
    without a tree (``nn.GELU()(x)``).

    Args:
        The fields are those of the subclass (declare it with the ``@nn.layer`` decorator). Every layer
        has a ``dtype`` field, default "f32", the dtype of its own parameters and state.
    Returns:
        ``layer.init(seed=0, rules=None)`` returns the nested dict of parameters, each leaf drawn from the
        key ``fold(seed, path)`` (the same bits on every machine); ``rules`` maps ``fnmatch`` patterns of the
        path to an initializer. ``layer.spec`` is the matching annotation, ``layer.init_state()`` and
        ``layer.state_spec`` are the same for state, ``layer.parts`` is the dict of child layers, and
        ``layer.num_params()`` counts the parameter elements. ``layer(...)`` runs ``forward``.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        @nn.layer
        class Residual(nn.Layer):
            dim: int
            dtype: str = "f64"

            def children(self):
                return {"fc": nn.Linear(self.dim, self.dim, dtype=self.dtype)}

            def forward(self, p, x):
                return x + self.fc(p["fc"], x)

        r = Residual(3)
        p = r.init(seed=0)
        assert list(p) == ["fc"] and p["fc"]["w"].shape == (3, 3)
        assert r.num_params() == 12 and r.has_params and not r.has_state
        assert list(r.parts) == ["fc"] and r == Residual(3)
        x = torch.randn(2, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = r(p, x)
        assert torch.allclose(y, x + F.linear(x, p["fc"]["w"], p["fc"]["b"]))
        assert torch.equal(r.init(seed=0)["fc"]["w"], p["fc"]["w"])
    """

    dtype: str = "f32"
    uses_training = False   # forward takes ``training=`` (dropout, batch norm, containers of them)

    # -- structure
    def params(self) -> Dict[str, Param]:
        """The tensors this layer owns itself, by name (default none).

        Returns:
            Dict ``{name: Param}``; subclasses override it.
        """
        return {}

    def children(self) -> Dict[str, "Layer"]:
        """The layers this layer is built from, by name (default none).

        Returns:
            Dict ``{name: Layer}``; subclasses override it. Its result is read once and kept as ``parts``.
        """
        return {}

    def state(self) -> Dict[str, Param]:
        """The carried non trained tensors this layer owns itself, by name (default none).

        Returns:
            Dict ``{name: Param}``; subclasses override it.
        """
        return {}

    @property
    def has_params(self) -> bool:
        """True when this layer or any layer below it declares a parameter."""
        return bool(self.params()) or any(c.has_params for c in self.parts.values())

    @property
    def has_state(self) -> bool:
        """True when this layer or any layer below it declares state (such as batch norm running statistics)."""
        return bool(self.state()) or any(c.has_state for c in self.parts.values())

    # -- trees
    def _tree(self, which: str, fn, prefix: str = ""):
        """``{name: fn(path, Param, dtype)}`` over this layer's own entries and its children's, nested
        like the children. Each entry uses the dtype of the layer that owns it."""
        out = {}
        own = self.params() if which == "params" else self.state()
        dt = _dtype(self.dtype)
        for name, prm in own.items():
            out[name] = fn(prefix + name, prm, dt if prm.dtype is None else _dtype(prm.dtype))
        for name, child in self.parts.items():
            if getattr(child, f"has_{which}"):
                out[name] = child._tree(which, fn, f"{prefix}{name}.")
        return out

    @property
    def spec(self) -> Dict[str, Any]:
        """The parameter tree as an annotation: a nested dict of ``Tensor[...]`` specs.

        Example:
            from truestar import nn

            spec = nn.Linear(4, 3, dtype="f64").spec
            assert sorted(spec) == ["b", "w"]
            print(spec["w"])
        """
        return self._tree("params", lambda path, prm, dt: TensorSpec(tuple(parse_dim(d) for d in prm.shape), dt))

    @property
    def state_spec(self) -> Dict[str, Any]:
        """The state tree (running statistics) as an annotation."""
        return self._tree("state", lambda path, prm, dt: TensorSpec(tuple(parse_dim(d) for d in prm.shape), dt))

    def init(self, seed: int = 0, rules=None) -> Dict[str, Any]:
        """Draw every parameter from its key ``fold(seed, path)``; same bits on every machine.

        ``rules`` overrides initializers: a dict ``{pattern: Init}`` whose first ``fnmatch`` pattern
        matching the path wins (``{"*.w": nn.xavier_uniform(), "*.b": nn.zeros}``), or a function
        ``(path, Param) -> Init or None``. A parameter keeps its key, so overriding one parameter
        never changes the bits of another.

        Args:
            seed: int that keys every parameter together with its path (default 0).
            rules: optional initializer overrides, a dict ``{pattern: Init}`` or a function ``(path, Param) -> Init or
                None`` (default None, every parameter keeps its own Init).
        Returns:
            The parameter tree: a nested dict with a torch tensor of the layer's dtype at every parameter path, the
            same bits on every machine for one seed.
        Example:
            import torch
            from truestar import nn

            net = nn.Sequential(nn.Linear(4, 8, dtype="f64"), nn.ReLU(), nn.Linear(8, 2, dtype="f64"))
            p = net.init(seed=0)
            assert list(p) == ["0", "2"] and p["0"]["w"].shape == (8, 4)
            assert torch.equal(p["2"]["w"], net.init(seed=0)["2"]["w"])          # one seed, the same bits
            q = net.init(seed=0, rules={"0.w": nn.zeros})
            assert torch.equal(q["0"]["w"], torch.zeros(8, 4, dtype=torch.float64))
            assert torch.equal(q["2"]["w"], p["2"]["w"])                          # another parameter keeps its bits
            print(sorted(p["0"]))
        """
        rule = _rule_fn(rules)

        def draw(path, prm, dt):
            init = rule(path, prm) if rule is not None else None
            return (init or prm.init).draw(tuple(prm.shape), dt, param_key(seed, path), path)

        return self._tree("params", draw)

    def init_state(self) -> Dict[str, Any]:
        """Build the state tree, every entry drawn by its initializer.

        Returns:
            Nested dict of tensors shaped like ``state_spec`` (running means as zeros and variances as ones for batch
            norm); an entry exists only for layers that have state.
        Example:
            import torch
            from truestar import nn

            net = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm(3))
            state = net.init_state()
            assert list(state) == ["1"]                     # only the batch norm carries state
            print({k: v.tolist() for k, v in state["1"].items()})
        """
        return self._tree("state", lambda path, prm, dt: prm.init.draw(tuple(prm.shape), dt, 0, path))

    @property
    def parts(self) -> Dict[str, "Layer"]:
        """The child layers by name (``children()``, computed once). Inside ``forward`` a child is
        reached as ``self.parts["name"]`` or as the attribute ``self.name``."""
        d = self.__dict__.get("_parts")
        if d is None:
            object.__setattr__(self, "_building", True)
            try:
                d = dict(self.children())
            finally:
                object.__delattr__(self, "_building")
            object.__setattr__(self, "_parts", d)
        return d

    def __getattr__(self, name):
        if name.startswith("_") or "_building" in self.__dict__:
            raise AttributeError(name)
        parts = self.parts
        if name in parts:
            return parts[name]
        raise AttributeError(f"{type(self).__name__} has no attribute or child layer {name!r}")

    def num_params(self) -> int:
        """Count the elements of every trained parameter of this layer and its children.

        Returns:
            Int; state such as running statistics is not counted.
        Example:
            from truestar import nn

            net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
            assert net.num_params() == (4 * 8 + 8) + (8 * 2 + 2)
            print(net.num_params())
        """
        n = 0
        for _, prm in self.named_params():
            n += math.prod(prm.shape)
        return n

    def named_params(self, prefix: str = "") -> Iterator[Tuple[str, Param]]:
        """Walk the parameters of this layer and its children with their dotted paths.

        Args:
            prefix: text put before every path (default "").
        Returns:
            Iterator of ``(path, Param)``: this layer's own entries first, then each child's under ``name.``.
        Example:
            from truestar import nn

            net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
            names = [(path, p.shape) for path, p in net.named_params()]
            assert names == [("0.w", (8, 4)), ("0.b", (8,)), ("2.w", (2, 8)), ("2.b", (2,))]
            print(names)
        """
        for name, prm in self.params().items():
            yield prefix + name, prm
        for name, child in self.parts.items():
            yield from child.named_params(f"{prefix}{name}.")

    # -- calls
    def __truestar_inline__(self):
        return native_method(type(self)), (self,)

    def __call__(self, *args, **kwargs):
        try:
            r = type(self).forward(self, *args, **kwargs)
        except KeyError as e:
            tree = args[0] if args else None
            if isinstance(tree, dict) and e.args and isinstance(e.args[0], str) and e.args[0] not in tree:
                raise ParamTreeError(
                    f"[TS023] {type(self).__name__} looked for {e.args[0]!r} in the parameter tree it was given, "
                    f"which holds {sorted(map(str, tree))}. A tree for this layer is what `layer.init(seed=0)` "
                    "returns, and `layer.spec` shows its structure.") from None
            raise
        for post in self.__dict__.get("_truestar_post", ()):   # forward hooks (nn.hook), eagerly
            r = post(r)
        return r

    def forward(self, *args, **kwargs):
        """The computation of the layer, written by each subclass in the native subset.

        Args:
            *args: the parameter tree first when the layer has parameters, then the state tree when it has state,
                then the inputs.
            **kwargs: keyword inputs such as ``training``.
        Returns:
            Whatever the subclass returns; the base class has no computation.
        Raises:
            NotImplementedError: always, on the base class.
        """
        raise NotImplementedError


def layer(cls):
    """Class decorator for layers: a frozen dataclass compared and hashed by its config.

    Args:
        cls: a subclass of :class:`Layer` whose annotated class attributes are its config fields (sizes,
            flags, a ``dtype``), with ``params()``, ``children()``, ``state()`` and a ``forward`` written
            in the native subset. The decorated layer is called ``layer(p, x)`` when it has parameters
            (p is the tree its ``init`` returns) and ``layer(x)`` when it has none.
    Returns:
        The same class made a frozen dataclass: built from its fields, immutable, equal and hashed by
        its config. Its instances' ``init(seed)`` returns the parameter tree declared by ``params()``
        and ``children()``, and ``spec`` the matching annotation for a native function.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        @nn.layer
        class Scale(nn.Layer):
            dim: int
            dtype: str = "f64"

            def params(self):
                return {"g": nn.Param((self.dim,), nn.ones)}

            def forward(self, p, x):
                return x * p["g"]

        s = Scale(3)
        assert s == Scale(3) and hash(s) == hash(Scale(3))
        p = s.init(seed=0)
        assert torch.equal(p["g"], torch.ones(3, dtype=torch.float64))
        p = {"g": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)}
        x = torch.ones(2, 3, dtype=torch.float64)

        y = s(p, x)
        assert torch.equal(y, torch.tensor([[1.0, 2.0, 3.0]] * 2, dtype=torch.float64))

        @truestar.native
        def f(p: s.spec, x: Tensor["B", 3, "f64"]):
            return s(p, x)

        assert torch.allclose(f(p, x).double(), y.double(), atol=1e-5)
    """
    inherited = getattr(cls, "__post_init__", None)

    def __post_init__(self):
        if inherited is not None:
            inherited(self)
        dt = getattr(self, "dtype", None)
        if isinstance(dt, str) and dt not in DTYPES:
            raise LayerConfigError(f"[TS023] {type(self).__name__}: unknown dtype {dt!r}; use one of "
                                   "f32, f64, bf16 or f16")

    cls.__post_init__ = __post_init__
    return dataclasses.dataclass(frozen=True, eq=True)(cls)
