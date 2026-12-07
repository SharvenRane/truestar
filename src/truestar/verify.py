"""`truestar verify`: judge a foreign kernel (Triton, CUDA, torch.compile output, plain PyTorch)
against its reference with tolerances derived from float64, and show what fixed tolerance
protocols would have said about the same kernel.

    truestar verify ref.py cand.py                 a kernel file against a reference file
    truestar verify ref.py --compile max-autotune  torch.compile's output for the reference itself
    truestar verify ref.py cand.py --compile default   torch.compile applied to the candidate

The verdict is `truestar kernel`'s (docs/KERNEL_CHECK.md): every output element is held to a bound
derived from float64 for that element, over shape, value, stride and dtype variants, with no rtol or
atol chosen by hand. `verify` adds two things:

* Domain variants. A task's `get_inputs()` is a sample of the domain, not the domain. A kernel
  can be exact on the sample and wrong elsewhere (ReLU is the identity on torch.rand inputs). The
  variants here scale every floating input by 3 and by 0.01 and negate it (DOMAIN_SCALES), and put
  NaN at the first and at the last element of the first floating input (a NaN at the end of a row
  reaches the result of a scan that stopped early).
* Fixed tolerance protocols, replayed on the same pair (PROTOCOLS): fixed_tol_v01 (allclose
  rtol = atol = 1e-2, 5 random input draws), fixed_tol_current (1e-4 for float32, 1e-2 for 16 bit
  floats, 5 draws) and fixed_tol_verified (1e-3 for float32, 1e-2 for 16 bit floats, inputs times
  1, 3, 0.01 and -1, 2 draws each). Their reference is the reference in the task's own dtype. A
  protocol that accepts a kernel the derived check rejects is a false pass when the derived check
  names a wrong element; one that rejects a kernel the derived check accepts is a false fail when
  the kernel is correct.

Docs: docs/VERIFY.md. Nothing here changes how `truestar kernel` judges.
"""

from __future__ import annotations

import contextlib
import copy
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from . import kernelcheck as KC
from .compare import DIVERGENT, OK

# Protocol name -> (tolerance for float32 and wider, tolerance for 16 bit floats, input
# distributions as (name, scale), draws per distribution, what it replays).
PROTOCOLS: Dict[str, Tuple[float, float, Tuple[Tuple[str, float], ...], int, str]] = {
    "fixed_tol_v01": (1e-2, 1e-2, (("standard", 1.0),), 5,
                      "allclose rtol=atol=1e-2, 5 draws of get_inputs()"),
    "fixed_tol_current": (1e-4, 1e-2, (("standard", 1.0),), 5,
                          "allclose rtol=atol=1e-4 float32, 1e-2 float16 and bfloat16, 5 draws"),
    "fixed_tol_verified": (1e-3, 1e-2, (("standard", 1.0), ("scaled x3", 3.0),
                                        ("scaled x0.01", 0.01), ("negated", -1.0)), 2,
                           "allclose rtol=atol=1e-3 float32, 1e-2 16 bit, inputs times 1, 3, 0.01 "
                           "and -1, 2 draws each"),
}
# Which public benchmark uses which tolerance is written in docs/VERIFY.md, not here.
DEFAULT_PROTOCOLS = tuple(PROTOCOLS)
RECOMPILE_LIMIT = 256  # torch.compile recompiles allowed per judged function (see compiled())


@dataclass
class ProtocolResult:
    """One fixed tolerance protocol's verdict on the pair."""

    name: str
    passed: bool
    tolerance: str
    draws: int
    failed_on: str = ""
    worst_abs: Optional[float] = None
    note: str = ""
    seconds: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        """JSON form (finite numbers only)."""
        w = self.worst_abs
        return {"name": self.name, "passed": self.passed, "tolerance": self.tolerance,
                "draws": self.draws, "failed_on": self.failed_on,
                "worst_abs": w if isinstance(w, float) and w == w and abs(w) != float("inf")
                else None, "note": self.note, "seconds": round(self.seconds, 3)}


@dataclass
class VerifyReport:
    """The derived verdict (a `truestar kernel` report) next to the fixed tolerance protocols."""

    kernel: KC.KernelReport
    protocols: List[ProtocolResult] = field(default_factory=list)
    candidate_kind: str = "file"  # file, torch.compile, file + torch.compile

    @property
    def status(self) -> str:
        """The derived verdict: ok, suspect or divergent."""
        return self.kernel.status

    def disagreements(self) -> List[Dict[str, str]]:
        """Protocols whose pass or fail differs from the derived verdict, with what that means."""
        out = []
        rejected = self.kernel.status != OK
        for p in self.protocols:
            if p.passed and rejected:
                what = ("false pass: the protocol accepts a kernel with a wrong element"
                        if self.kernel.numerics == DIVERGENT else
                        "accepts a kernel the derived check marks suspect ("
                        + ", ".join(self.kernel.codes) + ")")
                out.append({"protocol": p.name, "meaning": what})
            elif not p.passed and not rejected:
                out.append({"protocol": p.name,
                            "meaning": "false fail: every element of every variant is within its "
                                       "float64 derived bound, the protocol rejects on "
                                       + (p.failed_on or "its tolerance")})
        return out

    def to_text(self) -> str:
        """Human readable report."""
        lines = [self.kernel.to_text().replace("truestar kernel:", "truestar verify:", 1),
                 f"  candidate: {self.candidate_kind}", "  fixed tolerance protocols on the "
                 "same pair:"]
        for p in self.protocols:
            lines.append(f"    {p.name:22s} {'PASS' if p.passed else 'FAIL'}  {p.tolerance}, "
                         f"{p.draws} draws" + (f"; failed on {p.failed_on}" if p.failed_on else "")
                         + (f"; worst |diff| {p.worst_abs:.3g}" if p.worst_abs is not None else "")
                         + (f" ({p.note})" if p.note else ""))
        for d in self.disagreements():
            lines.append(f"  {d['protocol']}: {d['meaning']}")
        return "\n".join(lines)

    def as_dict(self) -> Dict[str, Any]:
        """JSON form: the kernel report's fields plus `protocols` and `disagreements`."""
        d = self.kernel.as_dict()
        d.update({"candidate_kind": self.candidate_kind,
                  "protocols": [p.as_dict() for p in self.protocols],
                  "disagreements": self.disagreements()})
        return d


# ----------------------------------------------------------------------------- variants


def domain_variants(inputs) -> List[tuple]:
    """Extra input sets: every floating input times 3, times 0.01 and negated, then NaN at the first and at the last element of
    the first floating input. Returned as plain input tuples, with names in `domain_variant_names`."""
    fl = [i for i, t in enumerate(inputs) if isinstance(t, torch.Tensor) and t.is_floating_point()]
    if not fl:
        return []
    out = []
    for _name, scale in DOMAIN_SCALES:
        out.append(tuple(t * scale if i in fl else t for i, t in enumerate(inputs)))
    i = fl[0]
    for where in ("first", "last"):
        x = inputs[i].detach().clone().reshape(-1)
        if x.numel() < 2:
            continue
        x[0 if where == "first" else -1] = float("nan")
        new = list(inputs)
        new[i] = x.reshape(inputs[i].shape)
        out.append(tuple(new))
    return out


# KernelBench Verified's hidden scales other than 1. Times 3 puts a float32 running product past the
# float32 range, where a correct sequential float32 cumprod stays at infinity while float64 comes
# back (examples/verify/cumprod_sequential.py); the derived check judges such elements against the
# float32 range model of the scan (tolerance._sticky_range), so times 3 is a variant like the others.
DOMAIN_SCALES = (("inputs times 3", 3.0), ("inputs times 0.01", 0.01), ("inputs negated", -1.0))


def domain_variant_names(inputs) -> List[str]:
    """Names of `domain_variants(inputs)`, in order."""
    fl = [t for t in inputs if isinstance(t, torch.Tensor) and t.is_floating_point()]
    if not fl:
        return []
    names = [n for n, _ in DOMAIN_SCALES]
    if fl[0].numel() >= 2:
        names += ["NaN at the first element", "NaN at the last element"]
    return names


# ----------------------------------------------------------------------------- protocols


def _tol(dtype: torch.dtype, p32: float, p16: float) -> float:
    return p16 if dtype in (torch.float16, torch.bfloat16) else p32


def run_protocol(name: str, reference: Callable, candidate: Callable,
                 make_inputs: Callable[[], Sequence[Any]], device: torch.device,
                 seed: int = 1000) -> ProtocolResult:
    """Replay one fixed tolerance protocol (PROTOCOLS[name]) on the pair.

    Args:
        name: a key of PROTOCOLS.
        reference: the reference callable, run in the task's own dtype (no float64).
        candidate: the kernel under test.
        make_inputs: returns one fresh draw of the inputs (the task's get_inputs()).
        device: where both run.
        seed: first seed; draw k uses seed + k.

    Returns:
        A ProtocolResult: passed only when every draw of every distribution is allclose.

    Example:
        >>> import torch
        >>> r = run_protocol("fixed_tol_v01", torch.relu, lambda x: x,
        ...                  lambda: [torch.rand(8, 8)], torch.device("cpu"))
        >>> r.passed
        True
    """
    p32, p16, dists, draws, _about = PROTOCOLS[name]
    t0 = time.perf_counter()
    worst = 0.0
    tols = set()
    total = 0
    for dname, scale in dists:
        for k in range(draws):
            torch.manual_seed(seed + k)
            xs = make_inputs()
            xs = (xs,) if isinstance(xs, torch.Tensor) else tuple(xs)
            xs = tuple((t * scale if t.is_floating_point() else t).to(device)
                       if isinstance(t, torch.Tensor) else t for t in xs)
            total += 1
            where = f"{dname}, draw {k + 1}"
            try:
                with torch.no_grad():
                    want = KC._outputs(reference(*[_c(t) for t in xs]))
                    got = KC._outputs(candidate(*[_c(t) for t in xs]))
            except Exception as exc:  # a crash is a fail in every harness replayed here
                return ProtocolResult(name, False, _tol_text(tols, p32, p16), total, where,
                                      None, f"{type(exc).__name__}: {str(exc)[:200]}",
                                      time.perf_counter() - t0)
            if len(want) != len(got):
                return ProtocolResult(name, False, _tol_text(tols, p32, p16), total, where, None,
                                      "number of outputs differs", time.perf_counter() - t0)
            for a, b in zip(got, want):
                if a.shape != b.shape:
                    return ProtocolResult(name, False, _tol_text(tols, p32, p16), total, where,
                                          None, f"shape {tuple(a.shape)} vs {tuple(b.shape)}",
                                          time.perf_counter() - t0)
                tol = _tol(b.dtype, p32, p16)
                tols.add(tol)
                a2, b2 = a.to(b.dtype) if a.dtype != b.dtype else a, b
                if b2.is_floating_point() and b2.numel():
                    d = (a2.double() - b2.double()).abs()
                    d = d[torch.isfinite(d)]
                    if d.numel():
                        worst = max(worst, float(d.max()))
                ok = bool(torch.allclose(a2, b2, rtol=tol, atol=tol)) if b2.is_floating_point() \
                    else bool(torch.equal(a2, b2))
                if not ok:
                    return ProtocolResult(name, False, _tol_text(tols, p32, p16), total, where,
                                          worst, "", time.perf_counter() - t0)
    return ProtocolResult(name, True, _tol_text(tols, p32, p16), total, "", worst, "",
                          time.perf_counter() - t0)


def _c(t):
    return t.clone() if isinstance(t, torch.Tensor) else t


def _tol_text(tols, p32, p16) -> str:
    ts = sorted(tols) or [p32]
    return "rtol=atol=" + "/".join(f"{t:g}" for t in ts)


# ----------------------------------------------------------------------------- compile


def compiled(fn: Callable, mode: Optional[str] = None, backend: str = "inductor") -> Callable:
    """torch.compile(fn) for a candidate; a module is copied first so the reference stays eager.

    Args:
        fn: a function or nn.Module.
        mode: torch.compile mode ("default", "reduce-overhead", "max-autotune", or None).
        backend: torch.compile backend (inductor by default).

    Returns:
        The compiled callable.

    Example:
        >>> import torch
        >>> f = compiled(torch.relu, backend="eager")
        >>> bool(f(torch.ones(2)).eq(1).all())
        True
    """
    target = copy.deepcopy(fn) if isinstance(fn, torch.nn.Module) else fn
    m = None if mode in (None, "default") else mode
    # verify() runs under compile_guard(): every variant recompiles, and past the limit dynamo
    # raises instead of silently running the function eagerly.
    return torch.compile(target, mode=m, backend=backend, dynamic=False)


def compile_guard():
    """A context for judging compiled code: dynamo's recompile limit raised to RECOMPILE_LIMIT and
    `fail_on_recompile_limit_hit` on, so a variant past the limit raises (TS201) instead of
    silently judging eager PyTorch. The previous config is restored on exit.

    Returns:
        A context manager (a no op when torch._dynamo is not available).

    Example:
        >>> with compile_guard():
        ...     pass
    """
    import contextlib

    try:
        import torch._dynamo.config as dcfg
    except Exception:  # pragma: no cover - torch without dynamo
        return contextlib.nullcontext()
    patch = {name: max(getattr(dcfg, name), RECOMPILE_LIMIT)
             for name in ("recompile_limit", "cache_size_limit") if hasattr(dcfg, name)}
    if hasattr(dcfg, "fail_on_recompile_limit_hit"):
        patch["fail_on_recompile_limit_hit"] = True
    return dcfg.patch(**patch)


# ----------------------------------------------------------------------------- entry points


def verify(reference: Callable, candidate: Callable, example_inputs,
           make_inputs: Optional[Callable[[], Sequence[Any]]] = None, *,
           device=None, protocols: Sequence[str] = DEFAULT_PROTOCOLS, domain: bool = True,
           candidate_kind: str = "file", **kernel_kwargs) -> VerifyReport:
    """Judge `candidate` against `reference`: `truestar kernel`'s derived check plus the domain
    variants, and the fixed tolerance protocols for comparison.

    Args:
        reference: what the kernel means (function or nn.Module).
        candidate: the kernel under test.
        example_inputs: one input tuple (the task's example).
        make_inputs: fresh draws for the protocols (default: the example inputs every time).
        device: cpu or cuda (default: the inputs' device).
        protocols: names from PROTOCOLS to replay ([] for none).
        domain: add the domain variants (on by default).
        candidate_kind: label for the report.
        **kernel_kwargs: passed on to truestar.kernelcheck.check_kernel.

    Returns:
        A VerifyReport.

    Example:
        >>> import torch
        >>> rep = verify(torch.relu, lambda x: x, (torch.rand(16, 16),), protocols=[],
        ...              device="cpu", symbolic=False)
        >>> rep.status
        'divergent'
    """
    base = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    dev = torch.device(device) if device is not None else next(
        (t.device for t in base if isinstance(t, torch.Tensor)), torch.device("cpu"))
    base = tuple(t.to(dev) if isinstance(t, torch.Tensor) else t for t in base)
    extra = list(kernel_kwargs.pop("extra_variants", ()))
    names_extra = len(extra)
    if domain:
        extra += domain_variants(base)
    with compile_guard():
        rep = KC.check_kernel(reference, candidate, base, device=dev, extra_variants=extra,
                              **kernel_kwargs)
    if domain:  # name the domain variants in the report
        dn = domain_variant_names(base)
        for v in rep.variants:
            if v.kind == "extra" and v.name.startswith("extra input set "):
                k = int(v.name.rsplit(" ", 1)[1]) - names_extra
                if 0 <= k < len(dn):
                    v.name = f"domain: {dn[k]}"
                    v.kind = "domain"
        for i in rep.issues:
            for k, n in enumerate(dn):
                i.message = i.message.replace(f"extra input set {k + names_extra}", f"domain: {n}")
    mk = make_inputs or (lambda: [_c(t) for t in base])
    results = []
    for p in protocols:
        if p not in PROTOCOLS:
            raise ValueError(f"[TS021] unknown protocol {p!r}; known: {', '.join(PROTOCOLS)}")
        with compile_guard():
            results.append(run_protocol(p, reference, candidate, mk, dev))
    return VerifyReport(rep, results, candidate_kind)


def load(ref_path: str, cand_path: Optional[str], device=None, compile_mode: Optional[str] = None,
         compile_backend: str = "inductor"):
    """(reference, candidate, example inputs, make_inputs, dtypes, device, candidate kind) from the
    files. Without `cand_path` the candidate is torch.compile(reference) (`compile_mode` required)."""
    if cand_path is None and compile_mode is None:
        raise KC.KernelFileError("give a candidate file, or --compile MODE to judge "
                                 "torch.compile's output for the reference", code="TS021")
    mod = KC._load(ref_path, "vref")
    if not hasattr(mod, "get_inputs"):
        raise KC.KernelFileError(f"{ref_path} must define get_inputs()")
    if cand_path is None:
        reference, inputs, dts, dev = _ref_only(ref_path, device)
        candidate = compiled(reference, compile_mode, compile_backend)
        kind = f"torch.compile(reference, mode={compile_mode}, backend={compile_backend})"
    else:
        reference, candidate, inputs, dts, dev = KC.load_pair(ref_path, cand_path, device)
        kind = "file"
        if compile_mode is not None:
            candidate = compiled(candidate, compile_mode, compile_backend)
            kind = f"file + torch.compile(mode={compile_mode}, backend={compile_backend})"
    return reference, candidate, inputs, mod.get_inputs, dts, dev, kind


def _ref_only(ref_path: str, device):
    """load_pair for a reference file with a Model and no candidate file."""
    mod = KC._load(ref_path, "vref2")
    torch.manual_seed(0)
    inputs = mod.get_inputs()
    inputs = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    dev = torch.device(device) if device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if hasattr(mod, "reference"):
        reference = mod.reference
    elif hasattr(mod, "Model"):
        init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        torch.manual_seed(0)
        reference = mod.Model(*init).to(dev).eval()
    else:
        raise KC.KernelFileError(f"{ref_path} must define reference(*inputs) or a class Model")
    return reference, inputs, KC._dtype_list(getattr(mod, "DTYPES", None)), dev


def run(a) -> int:
    """`truestar verify` (called from truestar.cli). Exit 0 ok, 1 suspect or divergent, 2 error."""
    from .agent import _envelope, dumps, error_to_agent, exit_code_for

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    failure = None
    with quiet:
        try:
            ref, cand, inputs, mk, dts, dev, kind = load(a.reference, a.candidate, a.device,
                                                         a.compile_mode, a.compile_backend)
            protos = [p.strip() for p in (a.protocols or "").split(",") if p.strip()]
            rep = verify(ref, cand, inputs, mk, device=dev, protocols=protos,
                         domain=not a.no_domain, candidate_kind=kind,
                         dtypes=KC._dtype_list(a.dtypes) or dts, shapes=not a.no_shapes,
                         symbolic=not a.no_symbolic,
                         reference_name=os.path.basename(a.reference),
                         candidate_name=os.path.basename(a.candidate or a.reference) + (
                             "" if a.candidate else " (compiled)"))
        except KC.KernelFileError as exc:
            failure = (exc.code, str(exc))
        except Exception as exc:
            failure = ("TS021", f"{type(exc).__name__}: {exc}")
    if failure is not None:
        if agent:
            doc = error_to_agent(failure[0], failure[1], a.reference)
            doc["command"] = "verify"
            print(dumps(doc))
        else:
            print(f"error [{failure[0]}]: {failure[1]}", file=sys.stderr)
        return 2
    doc = _envelope(rep.status, exit_code_for(rep.status))
    doc["command"] = "verify"
    doc.update({"reference": {"file": os.path.abspath(a.reference)},
                "candidate": {"file": os.path.abspath(a.candidate) if a.candidate else None,
                              "kind": kind, "source": rep.kernel.candidate_source},
                "device": rep.kernel.device,
                "tolerance": "derived per element from float64 (truestar.tolerance)"})
    doc.update(rep.as_dict())
    doc["next_actions"] = KC.next_actions(rep.kernel, a.reference, a.candidate)
    if agent:
        print(dumps(doc))
    else:
        print(rep.to_text())
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(doc))
    return 0 if rep.status == OK else 1
