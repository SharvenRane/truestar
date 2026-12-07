"""Reference arithmetic profiles: a checkpoint declares the accumulation its layers were trained with.

Some checkpoints only work in the arithmetic they were trained in. A model trained on a matrix unit
that truncates its accumulation (Hopper's fp8 path keeps 13 fraction bits) can lose its accuracy when
one projection runs with correct rounding instead (docs/TENSOR_CORE_MODELS.md, section 8). A profile
says, per layer name or per layer class, which matrix unit model the layer's accumulation followed;
it is stored as JSON in the safetensors ``__metadata__`` under ``truestar.arith_profile`` beside the
weights.

At load Truestar either runs every declared layer with an exact software emulation of the declared
unit model (the bit model of :mod:`truestar.devsim.tensorcore`, on the CPU), or refuses with a code:

* TS1104: the profile is malformed, of an unknown version, names an unknown unit, or declares
  parameters that differ from the encoded unit, or names a layer that is not a plain ``nn.Linear``;
* TS1105: the declared unit model was not validated against a device by Truestar (published only
  without the opt in, a hypothesis, or contradicted by a Truestar measurement);
* TS1106: this backend or path cannot run the emulation (a device other than the CPU, a traced or
  compiled forward, a backward pass, a target that is not a torch module);
* TS1107 (info): the named layers run with the emulation.

A checkpoint without the key loads exactly as before. A declared layer never runs in its normal
arithmetic. Names here are Truestar's own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .codes import CodedError

META_KEY = "truestar.arith_profile"
SCHEMA = "truestar.arith_profile"
VERSION = 1

CODE_INVALID = "TS1104"
CODE_UNVALIDATED = "TS1105"
CODE_CANNOT_HONOUR = "TS1106"
CODE_EMULATED = "TS1107"

# Words of the schema for the unit parameters, mapped to the tensor core model's own.
_CUT = {"truncate": "rz", "floor": "rd"}
_FINAL = {"truncate": "rz", "nearest_even": "rne"}
_FP8 = ("e4m3", "e5m2")
SCHEDULE = "k_order_chain_from_zero"
BIAS = "fp32_nearest_even_after"
CLASSES = ("Linear",)

# The paper's Ada fp8 model was contradicted by Truestar's L4 run (docs/TENSOR_CORE_MODELS.md 4.5).
_CONTRADICTED = {
    ("ada", "e4m3"): "the paper's Ada fp8 model reproduced 52,880 of 65,536 E4M3 dot products on an L4 "
                     "(docs/TENSOR_CORE_MODELS.md section 4.5)",
    ("ada", "e5m2"): "the paper's Ada fp8 model reproduced 55,801 of 65,536 E5M2 dot products on an L4 "
                     "(docs/TENSOR_CORE_MODELS.md section 4.5)",
}

VALIDATED, PUBLISHED, HYPOTHESIS, CONTRADICTED = "validated", "published", "hypothesis", "contradicted"


class ArithProfileError(CodedError, ValueError):
    """A reference arithmetic profile that cannot be honoured; ``code`` is TS1104, TS1105 or TS1106.

    Args:
        code: the TS code ("TS1104", "TS1105" or "TS1106").
        message: what was refused and why.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


# ----------------------------------------------------------------------------- the declared model


@dataclass(frozen=True)
class AccumModel:
    """The accumulation model one layer was trained with: a matrix unit of docs/TENSOR_CORE_MODELS.md.

    Every field is written to the file, so a reader checks the declaration against the encoded unit
    instead of trusting the name alone.

    Args:
        unit: the encoded unit as "generation:format", for example "sm120:fp16" or "h100:e4m3".
        inputs: the input format both operands are rounded to ("fp16", "bf16", "tf32", "e4m3", "e5m2").
        group: products summed in one fused step (the block size).
        frac_bits: fraction bits of the alignment grid below the largest exponent of a group.
        align_cut: how bits below the grid are dropped: "truncate" (toward zero) or "floor".
        final: how the group's sum is rounded to the accumulator: "truncate" or "nearest_even".
        exponent_floor: the lowest alignment exponent, or None.
        accumulator: the accumulator format, "fp32".
        input_scale: "none", or "pow2_per_tensor" for fp8 (each operand scaled by a power of two so its
            largest magnitude fits the format, the scale undone exactly on the output).
        schedule: "k_order_chain_from_zero", the only schedule modelled.
        bias: "fp32_nearest_even_after", the bias added after the product, rounded once.
    """

    unit: str
    inputs: str
    group: int
    frac_bits: int
    align_cut: str
    final: str
    exponent_floor: Optional[int]
    accumulator: str = "fp32"
    input_scale: str = "none"
    schedule: str = SCHEDULE
    bias: str = BIAS

    @staticmethod
    def of(gen: str, fmt: str) -> "AccumModel":
        """The declaration of the encoded unit of generation ``gen`` for input format ``fmt``.

        Args:
            gen: a tensor core generation of truestar.devsim.tensorcore ("sm120", "ada", "h100", ...).
            fmt: an input format of that generation ("fp16", "bf16", "tf32", "e4m3", "e5m2").
        Returns:
            an AccumModel whose parameters are the encoded unit's.
        Raises:
            ArithProfileError: TS1104 when the generation or the format is not encoded.
        Example:
            from truestar.arithprofile import AccumModel

            m = AccumModel.of("sm120", "fp16")
            assert (m.group, m.frac_bits, m.final) == (16, 25, "truncate")
        """
        u = _unit(gen, fmt)
        return AccumModel(f"{gen}:{fmt}", fmt, u.group, u.frac_bits,
                          {v: k for k, v in _CUT.items()}[u.cut], {v: k for k, v in _FINAL.items()}[u.final],
                          u.floor_exp, u.acc, "pow2_per_tensor" if fmt in _FP8 else "none")

    @property
    def gen(self) -> str:
        """The generation part of ``unit``."""
        return self.unit.split(":", 1)[0]

    @property
    def fmt(self) -> str:
        """The format part of ``unit``."""
        return self.unit.split(":", 1)[1] if ":" in self.unit else ""

    def to_dict(self) -> Dict[str, Any]:
        """The JSON form stored in the file.

        Returns:
            a dict of the fields.
        """
        return {"unit": self.unit, "inputs": self.inputs, "accumulator": self.accumulator, "group": self.group,
                "frac_bits": self.frac_bits, "align_cut": self.align_cut, "final": self.final,
                "exponent_floor": self.exponent_floor, "input_scale": self.input_scale,
                "schedule": self.schedule, "bias": self.bias}

    @staticmethod
    def from_dict(d: Any, where: str) -> "AccumModel":
        """Read the JSON form back, refusing unknown or missing fields.

        Args:
            d: the dict read from the file.
            where: the target it belongs to, for the message.
        Returns:
            an AccumModel.
        Raises:
            ArithProfileError: TS1104 when a field is missing, unknown or of the wrong type.
        """
        keys = set(AccumModel("", "", 0, 0, "", "", None).to_dict())
        if not isinstance(d, dict):
            raise ArithProfileError(CODE_INVALID, f"{where}: the model must be a JSON object, got {type(d).__name__}")
        if set(d) != keys:
            extra, missing = sorted(set(d) - keys), sorted(keys - set(d))
            raise ArithProfileError(CODE_INVALID, f"{where}: the model's fields differ from version {VERSION} "
                                    f"(unknown: {extra or 'none'}, missing: {missing or 'none'}); an unknown field "
                                    "could change the arithmetic, so it is not ignored")
        for k in ("group", "frac_bits"):
            if type(d[k]) is not int:
                raise ArithProfileError(CODE_INVALID, f"{where}: {k} must be an integer, got {d[k]!r}")
        if d["exponent_floor"] is not None and type(d["exponent_floor"]) is not int:
            raise ArithProfileError(CODE_INVALID, f"{where}: exponent_floor must be an integer or null")
        for k in keys - {"group", "frac_bits", "exponent_floor"}:
            if not isinstance(d[k], str):
                raise ArithProfileError(CODE_INVALID, f"{where}: {k} must be a string, got {d[k]!r}")
        return AccumModel(**d)


@dataclass
class ArithProfile:
    """A checkpoint's reference arithmetic: declared models per layer name and per layer class.

    Args:
        layers: module name (as in ``named_modules``) to the AccumModel of that layer.
        classes: layer class name to the AccumModel of every such layer not named in ``layers``; only
            "Linear" (torch.nn.Linear) is supported.
    Example:
        from truestar.arithprofile import AccumModel, ArithProfile

        p = ArithProfile(layers={"proj": AccumModel.of("sm120", "fp16")})
        assert ArithProfile.from_metadata(p.to_metadata()) == p
        assert ArithProfile.from_metadata({"format": "pt"}) is None   # no profile: load as before
    """

    layers: Dict[str, AccumModel] = field(default_factory=dict)
    classes: Dict[str, AccumModel] = field(default_factory=dict)

    def to_json(self) -> str:
        """The versioned JSON text stored under ``truestar.arith_profile``.

        Returns:
            a str.
        """
        targets = [{"layer": n, "model": m.to_dict()} for n, m in sorted(self.layers.items())]
        targets += [{"class": n, "model": m.to_dict()} for n, m in sorted(self.classes.items())]
        return json.dumps({"schema": SCHEMA, "version": VERSION, "targets": targets}, sort_keys=True,
                          separators=(",", ":"))

    def to_metadata(self) -> Dict[str, str]:
        """The safetensors ``__metadata__`` entry: ``{"truestar.arith_profile": <json>}``.

        Returns:
            a dict of str to str, to merge into the metadata passed to ``save_file`` or ``save_weights``.
        """
        return {META_KEY: self.to_json()}

    @staticmethod
    def from_json(text: str) -> "ArithProfile":
        """Parse the stored JSON.

        Args:
            text: the value stored under ``truestar.arith_profile``.
        Returns:
            an ArithProfile.
        Raises:
            ArithProfileError: TS1104 when the text is not a version 1 profile.
        """
        try:
            doc = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ArithProfileError(CODE_INVALID, f"{META_KEY} is not JSON: {exc}") from None
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            raise ArithProfileError(CODE_INVALID, f"{META_KEY} does not hold a {SCHEMA} document")
        if doc.get("version") != VERSION:
            raise ArithProfileError(CODE_INVALID, f"{META_KEY} is version {doc.get('version')!r}; this Truestar "
                                    f"reads version {VERSION} only (a newer writer may declare arithmetic this "
                                    "reader does not know)")
        if set(doc) != {"schema", "version", "targets"} or not isinstance(doc["targets"], list):
            raise ArithProfileError(CODE_INVALID, f"{META_KEY} must hold exactly schema, version and a list of "
                                    "targets")
        out = ArithProfile()
        for i, t in enumerate(doc["targets"]):
            if not isinstance(t, dict) or set(t) not in ({"layer", "model"}, {"class", "model"}):
                raise ArithProfileError(CODE_INVALID, f"target {i}: must be {{layer, model}} or {{class, model}}")
            kind = "layer" if "layer" in t else "class"
            name = t[kind]
            if not isinstance(name, str) or not name:
                raise ArithProfileError(CODE_INVALID, f"target {i}: the {kind} must be a non empty string")
            table = out.layers if kind == "layer" else out.classes
            if name in table:
                raise ArithProfileError(CODE_INVALID, f"{kind} {name!r} is declared twice")
            table[name] = AccumModel.from_dict(t["model"], f"{kind} {name!r}")
        return out

    @staticmethod
    def from_metadata(meta: Optional[Mapping[str, str]]) -> Optional["ArithProfile"]:
        """The profile of a file's ``__metadata__``, or None when it has none.

        Args:
            meta: the metadata dict of a safetensors file (or None).
        Returns:
            an ArithProfile, or None when the key is absent.
        Raises:
            ArithProfileError: TS1104 when the key holds no valid profile.
        """
        if not meta or META_KEY not in meta:
            return None
        return ArithProfile.from_json(meta[META_KEY])


# ----------------------------------------------------------------------------- what is honoured


def _unit(gen: str, fmt: str):
    from .devsim.tensorcore import GENERATIONS, UnmodelledFormat, unit_for

    try:
        return unit_for(gen, fmt)
    except (KeyError, UnmodelledFormat) as exc:
        raise ArithProfileError(CODE_INVALID, f"unknown unit model {gen}:{fmt}: {exc}; encoded generations: "
                                f"{', '.join(GENERATIONS)}") from None


def unit_status(gen: str, fmt: str) -> Tuple[str, str]:
    """How far the encoded unit ``gen:fmt`` is trusted, from the ``sim:`` tensor core profiles.

    Args:
        gen: a tensor core generation ("sm120", "ada", "h100", ...).
        fmt: an input format of it.
    Returns:
        (status, reason): "validated" (Truestar compared it bit for bit with a device), "published" (a
        paper measured it, Truestar did not), "hypothesis" (a rule of the unit is read off a figure)
        or "contradicted" (a Truestar measurement disagreed with it).
    Raises:
        ArithProfileError: TS1104 when the unit is not encoded.
    Example:
        from truestar.arithprofile import unit_status

        assert unit_status("sm120", "fp16")[0] == "validated"
        assert unit_status("h100", "e4m3")[0] == "published"
        assert unit_status("ada", "e4m3")[0] == "contradicted"
    """
    from .devsim.profiles import HYPOTHESIS as RULE_HYPOTHESIS, tensor_core_profiles

    u = _unit(gen, fmt)
    if (gen, fmt) in _CONTRADICTED:
        return CONTRADICTED, _CONTRADICTED[(gen, fmt)]
    profs = [p for p in tensor_core_profiles() if p.mma == gen and fmt in _unit(gen, p.mma_fmt).inputs]
    for p in profs:
        if p.validated:
            return VALIDATED, f"{p.name} was compared bit for bit with a device by Truestar"
    for p in profs:
        hyp = [r.what for r in p.rules if r.status == RULE_HYPOTHESIS]
        if hyp:
            return HYPOTHESIS, f"{p.name} rests on a hypothesis: {hyp[0]}"
    if u.pair_split or u.late_c:  # an encoded variant with no profile of its own: not trusted
        return HYPOTHESIS, f"{gen}:{fmt} is a variant no profile describes"
    names = ", ".join(p.name for p in profs) or f"{gen}:{fmt}"
    return PUBLISHED, f"{names} follows a published description; Truestar never ran it on such a device"


def _check_model(m: AccumModel, where: str, allow_published: bool) -> str:
    if m.unit.count(":") != 1:
        raise ArithProfileError(CODE_INVALID, f"{where}: unit {m.unit!r} must be 'generation:format'")
    status, reason = unit_status(m.gen, m.fmt)
    if status in (CONTRADICTED, HYPOTHESIS) or (status == PUBLISHED and not allow_published):
        hint = (" Pass allow_published_model=True to emulate the published description anyway (it carries "
                "TS1094)." if status == PUBLISHED else " It cannot be honoured: no option emulates it.")
        raise ArithProfileError(CODE_UNVALIDATED, f"{where}: the declared unit {m.unit} is {status}: {reason}."
                                f"{hint}")
    want = AccumModel.of(m.gen, m.fmt)
    diff = [f"{k} {v!r} (the encoded unit has {want.to_dict()[k]!r})" for k, v in m.to_dict().items()
            if want.to_dict()[k] != v]
    if diff:
        raise ArithProfileError(CODE_INVALID, f"{where}: the declaration differs from the encoded unit {m.unit}: "
                                + "; ".join(diff) + ". Only encoded units are emulated; a different model is "
                                "not guessed")
    return status


def _honours(device) -> bool:
    return torch.device(device).type == "cpu"


def _refuse_device(device, where: str) -> None:
    if not _honours(device):
        raise ArithProfileError(CODE_CANNOT_HONOUR, f"{where}: the declared arithmetic is emulated on the CPU "
                                f"only, and {torch.device(device)} cannot honour it: its own matmul kernels are "
                                "not shown to follow the declared unit under the library's schedule (TS1097), so "
                                "the layer would run in other arithmetic. Load on the CPU")


@dataclass
class ProfileReport:
    """What a profile did to a module: the layers that run with the emulation, and the codes.

    Args:
        layers: module name to the declared unit ("sm120:fp16").
        status: module name to the unit's status ("validated", or "published" with the opt in).
        codes: TS1107, plus TS1094 when a published model was emulated by opt in.
        notes: one line per code.
    """

    layers: Dict[str, str] = field(default_factory=dict)
    status: Dict[str, str] = field(default_factory=dict)
    codes: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """The report as a JSON ready dict.

        Returns:
            a dict with layers, status, codes and notes.
        """
        return {"layers": dict(self.layers), "status": dict(self.status), "codes": list(self.codes),
                "notes": list(self.notes)}


def plan(module: nn.Module, profile: ArithProfile, *, device="cpu",
         allow_published_model: bool = False) -> Dict[str, AccumModel]:
    """Check that ``profile`` can be honoured on ``module`` and ``device``, changing nothing.

    Args:
        module: the torch module the checkpoint is loaded into.
        profile: the checkpoint's ArithProfile.
        device: where the module runs, default "cpu" (the only device that honours a profile).
        allow_published_model: emulate a unit that follows a published description Truestar never
            validated (it then carries TS1094), default False (refused with TS1105).
    Returns:
        module name to the AccumModel its layer will be emulated with.
    Raises:
        ArithProfileError: TS1104, TS1105 or TS1106 as in the module docstring.
    """
    if not isinstance(module, nn.Module):
        raise ArithProfileError(CODE_CANNOT_HONOUR, f"the declared arithmetic is honoured for torch modules only; "
                                f"a {type(module).__name__} target would run its layers in its own arithmetic")
    _refuse_device(device, "the module")
    for c in profile.classes:
        if c not in CLASSES:
            raise ArithProfileError(CODE_INVALID, f"class {c!r}: only {', '.join(CLASSES)} layers can be declared")
    for name, m in list(profile.layers.items()) + list(profile.classes.items()):
        _check_model(m, f"{'layer' if name in profile.layers else 'class'} {name!r}", allow_published_model)
    mods = dict(module.named_modules())
    out: Dict[str, AccumModel] = {}
    for name, m in profile.layers.items():
        if name not in mods:
            raise ArithProfileError(CODE_INVALID, f"layer {name!r} is declared but the module has no such layer")
        out[name] = m
    if "Linear" in profile.classes:
        for name, mod in mods.items():
            if isinstance(mod, (nn.Linear, EmulatedLinear)) and name not in out:
                out[name] = profile.classes["Linear"]
    if "" in out:
        raise ArithProfileError(CODE_INVALID, "the root module itself cannot be declared; wrap it and name its layer")
    for name in out:
        mod = mods[name]
        if not (isinstance(mod, EmulatedLinear) or type(mod).forward is nn.Linear.forward and
                isinstance(mod, nn.Linear)):
            raise ArithProfileError(CODE_INVALID, f"layer {name!r} is a {type(mod).__name__}; only a torch.nn.Linear "
                                    "with its own forward can run the declared accumulation")
        for p in (mod.weight, mod.bias):
            if p is not None and not _honours(p.device):
                _refuse_device(p.device, f"layer {name!r}")
    return out


def apply(module: nn.Module, profile: ArithProfile, *, device="cpu",
          allow_published_model: bool = False) -> ProfileReport:
    """Replace every declared layer of ``module`` by an :class:`EmulatedLinear` that shares its parameters.

    Everything is checked first (``plan``); on a refusal the module is unchanged.

    Args:
        module: the torch module, changed in place.
        profile: the checkpoint's ArithProfile.
        device: where the module runs, default "cpu".
        allow_published_model: see ``plan``, default False.
    Returns:
        a ProfileReport.
    Raises:
        ArithProfileError: TS1104, TS1105 or TS1106.
    Example:
        import torch
        from torch import nn
        from truestar import arithprofile as ap

        net = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))
        rep = ap.apply(net, ap.ArithProfile(layers={"0": ap.AccumModel.of("sm120", "fp16")}))
        assert rep.layers == {"0": "sm120:fp16"} and isinstance(net[0], ap.EmulatedLinear)
        with torch.no_grad():
            assert net(torch.randn(3, 8)).shape == (3, 2)
    """
    todo = plan(module, profile, device=device, allow_published_model=allow_published_model)
    rep = ProfileReport()
    for name, m in sorted(todo.items()):
        parent, _, child = name.rpartition(".")
        owner = module.get_submodule(parent) if parent else module
        old = owner.get_submodule(child)
        base = old.linear_like() if isinstance(old, EmulatedLinear) else old
        setattr(owner, child, EmulatedLinear(base, m))
        rep.layers[name] = m.unit
        rep.status[name] = unit_status(m.gen, m.fmt)[0]
    rep.codes.append(CODE_EMULATED)
    rep.notes.append(f"{CODE_EMULATED}: {len(rep.layers)} layer(s) run with the CPU emulation of their declared "
                     f"unit: " + ", ".join(f"{n} ({u})" for n, u in sorted(rep.layers.items())))
    published = sorted(n for n, s in rep.status.items() if s == PUBLISHED)
    if published:
        rep.codes.append("TS1094")
        rep.notes.append("TS1094: emulated from a published description Truestar never validated on a device: "
                         + ", ".join(published))
    return rep


# ----------------------------------------------------------------------------- the emulated layer


@torch.compiler.disable
def _refuse_traced(message: str) -> None:
    """Raise TS1106 for a traced forward. Kept out of torch.compile's trace: Dynamo (torch 2.11) cannot trace
    the raise of an exception class with its own __init__ and replaced the TS1106 refusal with a bare
    AssertionError naming only the source line; a graph break here raises the refusal itself."""
    raise ArithProfileError(CODE_CANNOT_HONOUR, message)


def _tracing(x: torch.Tensor) -> Optional[str]:
    if torch.compiler.is_compiling():
        return "torch.compile or torch.export"
    if torch.jit.is_tracing():
        return "torch.jit.trace"
    if type(x) not in (torch.Tensor, nn.Parameter):
        return f"a {type(x).__name__} input"
    keys = torch._C._TorchDispatchModeKey
    for k in ("FAKE", "PROXY", "FUNCTIONAL"):
        if hasattr(keys, k) and torch._C._get_dispatch_mode(getattr(keys, k)) is not None:
            return f"a {k.lower()} tensor trace"
    from torch.fx import _symbolic_trace
    if getattr(_symbolic_trace, "_is_fx_tracing_flag", False):
        return "torch.fx tracing"
    return None


def emulate_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
                   model: AccumModel) -> torch.Tensor:
    """``x @ weight.T + bias`` with the declared unit's accumulation, bit exact to the unit model.

    The operands are rounded to the unit's input format (fp8: scaled per tensor by a power of two
    first), the product runs through ``truestar.devsim.tensorcore.unit_matmul`` (groups chained in K
    order from zero), the bias is added in fp32 with round to nearest even: the same bits as the
    matching ``sim:`` profile gives for the layer's addmm.

    Args:
        x: CPU float input [..., in_features].
        weight: CPU float weight [out_features, in_features].
        bias: CPU float bias [out_features] or None.
        model: the declared AccumModel.
    Returns:
        [..., out_features] in x's dtype: fp32 values exactly for float32 and float64 inputs, rounded once
        from fp32 for float16 and bfloat16.
    Raises:
        ArithProfileError: TS1106 for a tensor off the CPU, a non float tensor, or a traced forward.
    """
    from .devsim.tensorcore import matmul_op

    why = _tracing(x)
    if why is not None:
        _refuse_traced(f"{model.unit} layer under {why}: the emulation runs on concrete CPU tensors only; a trace "
                       "would record its result as a constant or the compiler would run the layer in other "
                       "arithmetic")
    for t, n in ((x, "input"), (weight, "weight"), (bias, "bias")):
        if t is None:
            continue
        _refuse_device(t.device, f"{model.unit} layer {n}")
        if not t.is_floating_point():
            raise ArithProfileError(CODE_CANNOT_HONOUR, f"{model.unit} layer {n} is {t.dtype}; the emulation takes "
                                    "floating point tensors")
    lead = tuple(x.shape[:-1])
    x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.float64)
    wt = weight.detach().to(torch.float64).t()
    notes: set = set()
    if bias is None:
        out = matmul_op("mm", {"self": x2, "mat2": wt}, model.gen, model.fmt, notes)
    else:
        out = matmul_op("addmm", {"self": bias.detach().to(torch.float64), "mat1": x2, "mat2": wt},
                        model.gen, model.fmt, notes)
    if notes:  # never expected: _check_model accepted the unit
        raise ArithProfileError(CODE_INVALID, f"{model.unit}: " + "; ".join(sorted(notes)))
    out = out.reshape(lead + (weight.shape[0],))
    if x.dtype in (torch.float16, torch.bfloat16):
        return out.to(torch.float32).to(x.dtype)
    return out.to(x.dtype)


class _Emulated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, model):
        ctx.unit = model.unit
        return emulate_linear(x, weight, bias, model)

    @staticmethod
    def backward(ctx, grad):
        raise ArithProfileError(CODE_CANNOT_HONOUR, f"{ctx.unit} layer: the backward pass of the declared "
                                "accumulation is not modelled (the unit models are forward only); it is refused "
                                "instead of differentiating other arithmetic")


class EmulatedLinear(nn.Module):
    """A ``torch.nn.Linear`` whose forward follows a declared matrix unit model, on the CPU.

    It holds the original layer's ``weight`` and ``bias`` Parameters (the same objects), so state dict
    names are unchanged. A forward on another device, under a trace or compile, or a backward pass
    raises TS1106; it never runs the layer in its normal arithmetic.

    Args:
        linear: the torch.nn.Linear to wrap.
        model: the AccumModel it follows.
    """

    def __init__(self, linear: nn.Linear, model: AccumModel):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.model = model

    def linear_like(self) -> nn.Linear:
        """A plain torch.nn.Linear holding the same Parameters (to re-declare a layer).

        Returns:
            an nn.Linear sharing ``weight`` and ``bias``.
        """
        lin = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, device="meta")
        lin.weight = self.weight
        lin.bias = self.bias
        return lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The declared accumulation of ``x @ weight.T + bias``.

        Args:
            x: CPU float input [..., in_features].
        Returns:
            the output [..., out_features].
        """
        if torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad):
            return _Emulated.apply(x, self.weight, self.bias, self.model)
        return emulate_linear(x, self.weight, self.bias, self.model)

    def extra_repr(self) -> str:
        """The sizes and the declared unit.

        Returns:
            a str.
        """
        return f"in_features={self.in_features}, out_features={self.out_features}, unit={self.model.unit}"


def refuse_if_declared(meta: Optional[Mapping[str, str]], where: str) -> None:
    """TS1106 when ``meta`` declares a profile on a load path that builds no torch modules.

    Args:
        meta: a safetensors ``__metadata__`` dict, or None.
        where: the load path, for the message.
    Raises:
        ArithProfileError: TS1106 when the key is present (TS1104 first when it is malformed).
    """
    prof = ArithProfile.from_metadata(meta)
    if prof is not None:
        names = sorted(prof.layers) + [f"every {c}" for c in sorted(prof.classes)]
        raise ArithProfileError(CODE_CANNOT_HONOUR, f"{where}: the checkpoint declares the arithmetic of "
                                f"{', '.join(names)}, which this load path cannot emulate (its layers compile to "
                                "Truestar kernels); load it into a torch module with "
                                "truestar.interop.safetensors.load_weights on the CPU")


__all__ = ["META_KEY", "SCHEMA", "VERSION", "AccumModel", "ArithProfile", "ArithProfileError", "EmulatedLinear",
           "ProfileReport", "apply", "emulate_linear", "plan", "refuse_if_declared", "unit_status"]
