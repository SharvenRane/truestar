"""Forward hooks and intermediate capture on truestar.nn layers (2026-11-25).

    net2 = nn.hook(net, {"blocks.0.mlp": scale_half})       # scale_half(y) -> replacement output
    taps = nn.capture(net, ["blocks.0", "blocks.1.mlp.fc1"])  # record these outputs

    @truestar.native
    def fwd(p: net.spec, x: Tensor["B", 16]) -> Tensor["B", 16]:
        return taps(p, x)

    with truestar.debug.capture() as got:   # [("blocks.0", tensor), ("blocks.1.mlp.fc1", tensor)]
        y = fwd(p, x)

A hook is a function of the layer's output returning the output to use (torch's forward hook with a
return value): a native function, an ``nn.inline`` function or a layer without parameters. It runs
wherever the layer runs: eagerly, and inside native functions, where it is translated into the
same program (so it is differentiated with everything else). ``nn.hook`` returns a new layer tree;
the original is unchanged, and the parameter tree is the same, so ``net.init`` and ``net.spec``
serve both. ``nn.capture`` hooks ``ops.debug_print`` with the path as the label: values come out
through the debug sink (printed, or recorded inside ``truestar.debug.capture()``), in the order the
layers ran, and the gradient is unchanged.

Paths are the parameter tree paths (``"0"``, ``"blocks.1.mlp.fc1"``); ``""`` is the layer itself. A
native function compiled before the hook was added keeps the unhooked layers it was translated with.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Callable, Dict, Iterable

from ..frontend import ops
from .core import Inline, Layer


def _attach(layer: Layer, fn) -> Layer:
    new = copy.copy(layer)
    object.__setattr__(new, "_truestar_post", tuple(layer.__dict__.get("_truestar_post", ())) + (fn,))
    return new


def _replace_child(parent: Layer, name: str, old: Layer, new: Layer) -> Layer:
    out = copy.copy(parent)
    for f in dataclasses.fields(parent):   # a child held in a field (Sequential.layers) is swapped there too
        v = getattr(parent, f.name, None)
        if v is old:
            object.__setattr__(out, f.name, new)
        elif isinstance(v, tuple) and any(x is old for x in v):
            object.__setattr__(out, f.name, tuple(new if x is old else x for x in v))
    parts = dict(parent.parts)
    parts[name] = new
    object.__setattr__(out, "_parts", parts)
    return out


def _at(layer: Layer, path: str, fn) -> Layer:
    if path == "":
        return _attach(layer, fn)
    head, _, rest = path.partition(".")
    parts = layer.parts
    if head not in parts:
        raise KeyError(f"[TS1804] {type(layer).__name__} has no child layer {head!r} (children: {sorted(parts)})")
    child = parts[head]
    return _replace_child(layer, head, child, _at(child, rest, fn))


def hook(layer: Layer, hooks: Dict[str, Callable]) -> Layer:
    """A copy of ``layer`` whose sub layers at the given paths pass their output through the hook.

    Args:
        layer: a truestar.nn layer.
        hooks: ``{path: fn}``. A path is a parameter tree path (``"0"``, ``"blocks.1.mlp.fc1"``; ``""`` is
            ``layer`` itself). ``fn(y)`` returns the output to use: a native function, an ``nn.inline``
            function, or a layer without parameters.
    Returns:
        A new layer tree with the same parameter tree, so ``layer.init`` and ``layer.spec`` serve both. The
        hook runs wherever the layer runs, eagerly and inside native functions, where it is differentiated
        with the rest. ``layer`` itself is unchanged.
    Raises:
        TypeError: when ``layer`` is not a truestar.nn layer, or a hook is none of the allowed kinds.
        KeyError: when a path names a child that does not exist.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        net = nn.Sequential(nn.Linear(4, 8, dtype="f64"), nn.GELU(), nn.Linear(8, 2, dtype="f64"))
        p = net.init(seed=0)
        x = torch.randn(5, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        @nn.inline
        def halve(y):
            return y * 0.5

        hooked = nn.hook(net, {"2": halve})
        assert hooked.spec.keys() == net.spec.keys()
        y = net(p, x)
        assert torch.allclose(hooked(p, x), y * 0.5)
        assert torch.equal(net(p, x), y)               # the original is unchanged

        @truestar.native
        def f(p: net.spec, x: Tensor["B", 4, "f64"]):
            return hooked(p, x)

        assert torch.allclose(f(p, x).double(), y * 0.5, atol=1e-10)

        try:
            nn.hook(net, {"7": halve})
        except KeyError as e:
            assert "no child layer" in str(e)
        else:
            raise AssertionError("a path with no layer must be refused")
    """
    if not isinstance(layer, Layer):
        raise TypeError(f"[TS1803] nn.hook takes a truestar.nn layer, got {type(layer).__name__}")
    out = layer
    for path, fn in hooks.items():
        if not (callable(fn) and (hasattr(fn, "__truestar_inline__") or hasattr(fn, "py_signature"))):
            raise TypeError(f"[TS1803] hook for {path!r} must be a native function, an nn.inline function or a layer without "
                            f"parameters, got {fn!r}")
        out = _at(out, path, fn)
    return out


def _tap(label, y):
    return ops.debug_print(y, label)


_TAP = Inline(_tap, "tap")


class Tap:
    """The hook ``nn.capture`` attaches: ``ops.debug_print(y, label)``."""

    def __init__(self, label: str):
        self.label = label

    def __truestar_inline__(self):
        return _TAP.native, (self.label,)

    def __call__(self, y):
        return _tap(self.label, y)

    def __repr__(self):
        return f"Tap({self.label!r})"


def capture(layer: Layer, paths: Iterable[str]) -> Layer:
    """A copy of ``layer`` that sends the output of every sub layer in ``paths`` to the debug sink,
    labelled with its path (read them with ``truestar.debug.capture()``).

    Args:
        layer: a ``truestar.nn`` layer.
        paths: dotted paths of the sub layers whose outputs are sent to the debug sink.
    Returns:
        A copy of ``layer`` with those taps; ``layer`` itself is not changed.
    Raises:
        TypeError: when ``layer`` is not a truestar.nn layer.
    Example:
        import torch
        import truestar
        from truestar import nn

        net = nn.Sequential(nn.Linear(4, 8, dtype="f64"), nn.ReLU(), nn.Linear(8, 2, dtype="f64"))
        p = net.init(seed=0)
        x = torch.randn(3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        tapped = nn.capture(net, ["0"])
        with truestar.debug.capture() as got:
            y = tapped(p, x)
        assert torch.equal(y, net(p, x))
        assert [path for path, _ in got] == ["0"] and got[0][1].shape == (3, 8)
        print(got[0][0], got[0][1].shape)
    """
    return hook(layer, {p: Tap(p) for p in paths})
