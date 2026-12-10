"""Two guards on every experts module ``truestar.moe`` lowers (hf525x, the experts subclass class of bug).

The lowering replaces an experts module's forward by its own static form, built from what the
instance declares (``layout``). It never reads the forward it replaces, so a forward with a step the
lowering does not know (a subclass that scales, norms or clips around its parent's forward) used to
import without that step: a wrong program and no refusal. Two guards close that class of bug.

1. ``forward_reason`` (TS943 ``moe_experts_forward_unknown``): the forward the module runs must be
   the one implementation the lowering was written for. Walking the class's MRO, every class that
   defines ``forward`` counts, with transformers' ``use_experts_implementation`` dispatch wrapper
   (code from ``transformers/integrations/moe.py``) read through to the forward it wraps. Exactly one
   definition may remain, defined in its own class body (``__module__`` and ``__qualname__`` of that
   class), and no forward may sit on the instance. Two or more definitions mean a subclass adds steps
   around a parent's forward: refused, unless the class is listed with the steps the lowering writes
   (``coverage.PER_EXPERT_NORM``, Ergo). A forward the importer does not replace is traced by
   torch.export as written and needs no such rule.

2. ``float64_reason`` (TS944 ``moe_lowering_float64_mismatch``): before an import uses the static
   form, it is run against the module's own forward in float64 on a small generated case: a copy of
   the module with its first two or three experts, generated weights, eight tokens, two routes per
   token (one route per token for a 4.x gpt-oss module, which takes dense scores). Both sides compute
   the same float64 math in a different order (casts to float32 kept in float64 on both sides, as the
   reference interpreter reads them: ``ir.reference.exact_float32_casts``), so they agree to a few units in the last place of the
   longest reduction; the bound is ``8 * (H + I + k + 8) * 2**-53`` times the largest output
   magnitude. Over it, the module is refused. The verdict is cached per class, layout, shapes,
   activation and the non tensor scalar attributes of the module and its submodules (a clamp limit,
   an alpha), so a model checks each experts class once per process (cost in reports/hf525x_0.3.md).
   The generated case has eight tokens on distinct routes, so a branch that depends on the data
   (expert capacity, token dropping) is not exercised by it (docs/MOE.md).
"""

from __future__ import annotations

import copy
import threading
from typing import Dict, Optional, Tuple

import torch

_TF_DISPATCH_FILE = "transformers/integrations/moe.py"
_lock = threading.Lock()
_cache: Dict[tuple, Optional[str]] = {}
stats = {"checks": 0, "hits": 0}       # checks run, cache hits (tests and the cost report read them)


def _is_tf_dispatch(f) -> bool:
    """True for the forward transformers' ``use_experts_implementation`` installs on a class."""
    code = getattr(f, "__code__", None)
    return (code is not None and getattr(f, "__wrapped__", None) is not None and code.co_name == "forward"
            and code.co_filename.replace("\\", "/").endswith(_TF_DISPATCH_FILE))


def _ours(f) -> bool:
    """A forward truestar.moe itself put on the instance (lowered, use_grouped)."""
    from . import coverage as C
    return getattr(f, "__func__", None) in (C._static_forward, C._legacy_gptoss_forward, C._grouped_forward,
                                            C._dense_block_forward, C._legacy_block_forward,
                                            C._legacy_deepseek_forward)


def definitions(cls: type):
    """[(class, function)] of every forward definition on ``cls``'s MRO, outermost first; a
    transformers dispatch wrapper is read through to the forward it wraps."""
    out = []
    for c in cls.__mro__:
        if c in (torch.nn.Module, object) or "forward" not in c.__dict__:
            continue
        f = c.__dict__["forward"]
        while _is_tf_dispatch(f):
            f = f.__wrapped__
        out.append((c, f))
    return out


def _in_class_body(c: type, f) -> bool:
    return (getattr(f, "__module__", None) == c.__module__
            and getattr(f, "__qualname__", "") == f"{c.__qualname__}.forward")


def forward_reason(m: torch.nn.Module, listed: bool = False) -> Optional[str]:
    """None when the forward ``m`` runs is the single implementation the lowering reads, else the
    TS943 reason (prefixed ``[TS943]``). ``listed``: the class is one whose own forward over its
    parent's the lowering writes (PER_EXPERT_NORM); two definitions are then expected."""
    cls = type(m)
    f = m.__dict__.get("forward")
    if f is not None and not _ours(f):
        return ("[TS943] its forward is replaced on the instance, so the lowering cannot know what it "
                "computes")
    defs = definitions(cls)
    if not defs:
        return f"[TS943] its class {cls.__name__} defines no forward"
    want = 2 if listed else 1
    if len(defs) > want:
        top, parent = defs[0][0], defs[1][0]
        return (f"[TS943] its experts class {cls.__name__} has a forward of its own ({top.__name__}.forward) over "
                f"the forward of {parent.__name__}, so it adds steps the lowering does not read (the static form "
                "runs the layout alone)")
    if len(defs) < want:
        return f"[TS943] its experts class {cls.__name__} is listed with a forward over its parent's, but has one"
    for c, fn in defs:
        if not _in_class_body(c, fn):
            return (f"[TS943] {c.__name__}.forward is {getattr(fn, '__qualname__', fn)!r} from "
                    f"{getattr(fn, '__module__', '?')}, not the forward written in the class body the lowering "
                    "was written for (patched or wrapped)")
    return None


# ----------------------------------------------------------------------------- the float64 check


_DRAW = 1_000_003      # values drawn per tensor at most (prime, so rows and columns do not repeat in step)


def _gen(name: str, t: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """A generated float64 value of ``t``'s shape: norm weights near 1, matrices scaled by their fan in."""
    if t.dim() == 0:
        return _f64(t.detach())
    n = t.numel()
    if n <= _DRAW:
        r = torch.randn(t.shape, generator=g, dtype=torch.float64)
    else:       # a large stack: one draw of a prime length, repeated (a copy, not n normal draws)
        r = torch.randn(_DRAW, generator=g, dtype=torch.float64).repeat(n // _DRAW + 1)[:n].view(t.shape)
    if "norm" in name.lower() or t.dim() == 1 and not name.endswith("bias"):
        return 1.0 + 0.3 * r
    if name.endswith("bias"):
        return 0.2 * r
    return r / max(1.0, float(t.shape[-1])) ** 0.5


def _small(m: torch.nn.Module, E: int, keep: int, g: torch.Generator, cut, prefix: str = "") -> torch.nn.Module:
    """A float64 CPU copy of ``m`` holding its first ``keep`` experts: the parameters named in ``cut``
    (dotted paths: the expert stacks, their biases, a norm weight per expert) are cut to ``keep`` rows,
    every int attribute whose name says expert and equals E becomes ``keep``, floating parameters are
    generated (``_gen``) and other tensors copied in float64. The module tree is copied; ``m`` is not
    changed. Nothing is cut by its size alone (a hidden size equal to E is left whole)."""
    c = copy.copy(m)
    d = c.__dict__

    def take(path, t):
        return t[:keep] if (path in cut and t.dim() >= 1 and t.shape[0] == E) else t

    d["_parameters"] = {}
    for k, p in m._parameters.items():
        if p is None:
            d["_parameters"][k] = None
            continue
        t = take(prefix + k, p.detach())
        v = _gen(prefix + k, t, g) if t.is_floating_point() else t.to("cpu").clone()
        d["_parameters"][k] = torch.nn.Parameter(v, requires_grad=False)
    d["_buffers"] = {k: (None if b is None else _f64(b.detach())) for k, b in m._buffers.items()}
    d["_modules"] = {k: (None if s is None else _small(s, E, keep, g, cut, prefix + k + "."))
                     for k, s in m._modules.items()}
    for k, v in list(d.items()):
        if k in ("_parameters", "_buffers", "_modules") or isinstance(v, bool):
            continue
        if isinstance(v, int) and v == E and "expert" in k.lower():
            d[k] = keep
        elif isinstance(v, torch.Tensor):
            d[k] = _f64(v.detach())
    cfg = d.get("config")
    if cfg is not None and hasattr(cfg, "_experts_implementation"):
        cfg = copy.copy(cfg)
        try:
            cfg._experts_implementation = "eager"      # the class's own loop, not a fused kernel
        except Exception:  # noqa: BLE001
            pass
        d["config"] = cfg
    d.pop("_truestar_act", None)
    d.pop("forward", None)                 # the class's forward runs, never one put on the instance
    return c


def _f64(t: torch.Tensor) -> torch.Tensor:
    """``t`` on the CPU, floating values in float64: copied to the CPU first, then cast there (one
    combined device to float64 copy gave silent zeros on MPS; tests/test_metal.py)."""
    t = t.cpu()
    return (t.to(torch.float64) if t.is_floating_point() else t).clone()


_SCALARS = (bool, int, float, complex, str, type(None))


def _scalar(v) -> bool:
    return isinstance(v, _SCALARS) or (isinstance(v, (tuple, list)) and all(isinstance(x, _SCALARS) for x in v))


def _scalars(m: torch.nn.Module) -> tuple:
    """The non tensor scalar attributes of ``m`` and its submodules (a clamp limit, an alpha, a flag):
    a forward may read them, so two instances of one class that differ only there get two verdicts."""
    return tuple((path, k, type(v).__name__, repr(v)) for path, s in m.named_modules()
                 for k, v in sorted(s.__dict__.items()) if not k.startswith("_") and _scalar(v))


def _key(m: torch.nn.Module, lay: Dict[str, object]) -> tuple:
    act = getattr(m, "act_fn", None)
    shapes = tuple((k, tuple(p.shape), p.dtype) for k, p in m.named_parameters())
    return (type(m), tuple(sorted((k, repr(v)) for k, v in lay.items())), shapes,
            type(act), getattr(act, "__qualname__", None), tuple(f for _, f in definitions(type(m))),
            _scalars(m))


def _dims(m: torch.nn.Module, lay: Dict[str, object]) -> Tuple[int, int, int]:
    first = getattr(m, lay["first"])
    dn = m.down_proj
    if lay["transposed"]:
        return first.shape[0], dn.shape[2], dn.shape[1]
    return first.shape[0], dn.shape[1], dn.shape[2]


def _case(m: torch.nn.Module, lay: Dict[str, object]):
    """(copy, inputs of the original forward, inputs of the static form, H, I, k)."""
    E, H, inter = _dims(m, lay)
    per = 8 * (3 * H * inter + 2 * H)               # float64 bytes of one expert, roughly
    keep = min(E, 3 if 3 * per <= (768 << 20) else 2)  # two experts at least: the routes' sum is checked too
    g = torch.Generator().manual_seed(943)
    first = lay["first"]
    cut = {first, "down_proj", f"{first}_bias", "down_proj_bias"}
    if lay.get("post_norm") == "per_expert":
        cut.add("post_expert_norm.weight")
    c = _small(m, E, keep, g, cut)
    c.eval() if not m.training else c.train()
    T = 8
    x = torch.randn(T, H, generator=g, dtype=torch.float64)
    if lay.get("legacy_gptoss"):           # dense [T, E] scores, one route per token
        idx = (torch.arange(T) % keep).unsqueeze(-1)
        w = torch.rand(T, 1, generator=g, dtype=torch.float64) + 0.25
        dense = torch.zeros(T, keep, dtype=torch.float64).scatter(1, idx, w)
        return c, (x.unsqueeze(0), idx, dense), (x.unsqueeze(0), idx, dense), H, inter, 1
    k = min(2, keep)
    idx = torch.stack([(torch.arange(T) + j) % keep for j in range(k)], -1)    # distinct per token
    w = torch.rand(T, k, generator=g, dtype=torch.float64) + 0.25
    return c, (x, idx, w), (x, idx, w), H, inter, k


def float64_reason(m: torch.nn.Module, lay: Dict[str, object]) -> Optional[str]:
    """None when the static form of ``m`` equals its own forward in float64 within the derived bound
    on the generated case, else the TS944 reason (prefixed ``[TS944]``). Cached (see module doc)."""
    try:
        key = _key(m, lay)
    except Exception:  # noqa: BLE001  (an unhashable attribute: no cache)
        key = None
    if key is not None:
        with _lock:
            if key in _cache:
                stats["hits"] += 1
                return _cache[key]
    why = _check(m, lay)
    with _lock:
        stats["checks"] += 1
        if key is not None:
            _cache[key] = why
    return why


def _check(m: torch.nn.Module, lay: Dict[str, object]) -> Optional[str]:
    from . import coverage as C
    from ..ir.reference import exact_float32_casts
    name = type(m).__name__
    try:
        c, a_orig, a_static, H, inter, k = _case(m, lay)
        # casts to float32 kept in float64 on both sides, as the reference interpreter reads them (a class
        # that accumulates its routes in float32 on purpose, Inkling 2 Loop, is compared in exact math)
        with torch.no_grad(), exact_float32_casts():
            want = type(c).forward(c, *a_orig)
            if lay.get("legacy_gptoss"):
                got = C._legacy_gptoss_forward(c, *a_static)
            else:
                got = C._static_forward(c, *a_static)
    except Exception as e:  # noqa: BLE001
        first = (str(e).strip().splitlines() or [type(e).__name__])[0][:200]
        return (f"[TS944] the float64 check of its static form could not run on a small generated case "
                f"({type(e).__name__}: {first}), so the lowering is not proven for {name}")
    if not (isinstance(want, torch.Tensor) and isinstance(got, torch.Tensor)) or want.shape != got.shape:
        return (f"[TS944] its own forward returns {_desc(want)} where the static form returns {_desc(got)} on the "
                f"float64 check, so the lowering does not compute what {name}.forward computes")
    want, got = want.to(torch.float64), got.to(torch.float64)
    if not (torch.isfinite(want).all() and torch.isfinite(got).all()):
        return f"[TS944] the float64 check of {name} gave a value that is not finite, so the lowering is not proven"
    scale = max(float(want.abs().max()), float(got.abs().max()), 1e-300)
    bound = 8 * (H + inter + k + 8) * 2.0 ** -53 * scale
    err = float((got - want).abs().max())
    if err > bound:
        return (f"[TS944] its static form differs from {name}.forward in float64 by {err / scale:.3g} of the "
                f"largest output (bound {bound / scale:.3g}) on a small generated case, so the forward computes "
                "steps the lowering does not read")
    return None


def _desc(v) -> str:
    if isinstance(v, torch.Tensor):
        return f"a tensor {tuple(v.shape)}"
    return type(v).__name__


def clear_cache() -> None:
    """Clear the cache of checked forwards and zero its counters."""
    with _lock:
        _cache.clear()
        stats["checks"] = stats["hits"] = 0
