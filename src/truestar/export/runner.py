"""Run a ``.tstar`` artifact with nothing but the file.

No torch.export, no model class, no model source: the artifact holds the whole program and its
weights. Execution goes through an executor chosen by name. Today the only executor is
``reference`` (the float64 IR reference interpreter, outputs cast to the declared dtypes); the
compiled executor plugs in through ``register_executor`` without changing callers.

Command line::

    python -m truestar.export.runner model.tstar inputs.safetensors [-o outputs.safetensors] [--info]

``inputs.safetensors`` holds a tensor, a list or a dict of tensors, written by
``truestar.interop.safeload.save_structured``. A pickle (``.pt``) inputs file is refused (TS1980)
unless ``--allow-pickle`` is given; it is then read in a separate process (docs/SAFE_LOADING.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from ..ir import Program, run as _reference_run
from ..ir.core import IRError
from ..ir.serialize import Artifact, load as _load

Executor = Callable[[Program, Sequence[torch.Tensor]], List[torch.Tensor]]
EXECUTORS: Dict[str, Executor] = {}


def register_executor(name: str, fn: Executor) -> None:
    """Add an executor: ``fn(program, inputs) -> outputs`` (outputs in any float precision).

    Args:
        name: the name the executor is registered under.
        fn: a callable ``fn(program, inputs)`` that returns the list of output tensors in any float precision.

    Returns:
        None.
    Example:
        import os
        import tempfile

        import torch
        from truestar import export, ir

        def float64_executor(program, inputs):
            return ir.run(program, *inputs)

        export.register_executor("plain_f64", float64_executor)
        model = torch.nn.Linear(4, 2).eval()
        x = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
        with tempfile.TemporaryDirectory() as d:
            path = export.export(model, x, os.path.join(d, "m.tstar")).path
            (y,) = export.load(path, executor="plain_f64")(x)
        assert torch.allclose(y, model(x), atol=1e-6)
        print(y.dtype)
    """
    EXECUTORS[name] = fn


def _reference(program: Program, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    return _reference_run(program, *inputs)


register_executor("reference", _reference)


COMPILED_EXECUTORS = ("cuda", "cpu", "cuda:float16", "cpu:float16")


def _ensure_executor(name: str) -> None:
    """The compiled executors (see docs/COMPILER.md) register themselves when first asked for, so
    running an artifact through the reference interpreter never imports the compiler."""
    if name not in EXECUTORS and name in COMPILED_EXECUTORS:
        from .. import compiler  # noqa: F401  (registers "cuda", "cpu" and their float16 forms)


class Runner:
    """A loaded artifact ready to run. ``runner(*inputs)`` returns a list of output tensors.

    Args:
        artifact: the loaded Artifact to run.
        executor: the name of a registered executor, "reference" by default.
        cast_outputs: True (default) casts every output to the dtype the artifact declares.
        fold_weights: True (default False) runs the artifact program as it is stored, with weights folded in, even for
            a native artifact.

    Raises:
        ValueError: ``executor`` is not a registered name.
    Example:
        import os
        import tempfile

        import torch
        from truestar import export

        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Tanh()).eval()
        x = torch.randn(2, 4, generator=torch.Generator().manual_seed(0))
        with tempfile.TemporaryDirectory() as d:
            path = export.export(model, x, os.path.join(d, "m.tstar")).path
            run = export.load(path)
            assert isinstance(run, export.Runner)
            (y,) = run(x)
        assert y.dtype == torch.float32 and torch.allclose(y, model(x), atol=1e-6)
        print(y.shape)
    """

    def __init__(self, artifact: Artifact, executor: str = "reference", cast_outputs: bool = True,
                 fold_weights: bool = False, verify_device: bool = False,
                 device_tolerance: Optional[float] = None):
        _ensure_executor(executor)
        if executor not in EXECUTORS:
            raise ValueError(f"[TS1812] unknown executor {executor!r}; available: {sorted(EXECUTORS)}")
        self.artifact = artifact
        self.program = artifact.program
        self.executor = executor
        self.cast_outputs = cast_outputs
        self.fold_weights = fold_weights
        self._native = None   # (program, assemble) of a native artifact run in its native form
        self.device_report = None
        if verify_device:
            self.verify_device(tolerance=device_tolerance)

    def verify_device(self, tolerance: Optional[float] = None):
        """Check that this executor, on this device, reproduces the probe stored in the artifact.

        The probe is an input the exporter ran through the float64 reference, stored with its
        outputs (format version 2). Three checks run, each listed in the report: the stored outputs
        against the float64 interpreter on this machine (bar: the export's own tolerance); for a
        compiled executor, a call on the probe through the compiler's first call check against
        float64, plus dtypes, shapes and NaN, inf and integer positions against the stored outputs;
        for any other registered executor, the stored outputs at ``tolerance`` (required).

        Args:
            tolerance: relative error (to each output's largest magnitude) allowed against the stored
                outputs; used for an executor that is neither "reference" nor compiled.
        Returns:
            a ``DeviceReport`` (also kept as ``self.device_report``).
        Raises:
            DeviceVerificationError: the artifact has no probe, or a check failed; the message lists
                every check.
        """
        from .probe import DeviceReport, DeviceVerificationError, device_name

        art = self.artifact
        if not art.probes:
            why = ((self.evidence or {}).get("device_probe") or {}).get("reason")
            raise DeviceVerificationError(
                f"{self.program.name} has no device probe ({'format version ' + str(art.format_version) + '; ' if art.format_version < 2 else ''}"
                + (why or "it was exported before probes existed") + "); export it again with this truestar")
        tol = float((self.evidence or {}).get("tolerance", 1e-9))
        checks: List[Dict[str, Any]] = []
        for k, probe in enumerate(art.probes):
            # the example first; then the other sizes the export checked (second batch, a named dim at
            # its second size), so every symbolic dim is checked here at two sizes
            self._verify_probe(probe, "" if k == 0 else f"[{probe['name']} {[list(t.shape) for t in probe['inputs']]}] ",
                               tol, checks, tolerance)
        names = ", ".join(p["name"] for p in art.probes)
        report = DeviceReport(self.executor, device_name(self.executor), names, checks)
        self.device_report = report
        if not report.passed:
            raise DeviceVerificationError(report.to_text())
        return report

    def _verify_probe(self, probe, prefix: str, tol: float, checks: List[Dict[str, Any]],
                      tolerance: Optional[float]) -> None:
        """The checks of verify_device on one probe, appended to ``checks`` (names start with ``prefix``)."""
        from .exporter import _compare
        from .probe import DeviceVerificationError

        ins, want = probe["inputs"], probe["outputs"]

        def add(name, passed, detail):
            checks.append({"name": prefix + name, "passed": bool(passed), "detail": detail})

        try:
            ref = _reference_run(self.program, *ins)
            max_abs, max_rel, problem = _compare(ref, want)
            add("stored outputs against the float64 interpreter here", not problem and max_rel <= tol,
                problem or f"max rel error {max_rel:.3e}, bar {tol:.0e}")
        except Exception as e:      # an interpreter failure is a failed check, not a crash
            add("stored outputs against the float64 interpreter here", False, f"{type(e).__name__}: {e}")
        if self.executor != "reference":
            _ensure_executor(self.executor)
            fn = EXECUTORS[self.executor]
            compiled = hasattr(fn, "compiled")
            try:
                saved, self.cast_outputs = self.cast_outputs, False    # the executor's own outputs, uncast
                try:
                    got = self._run_flat(list(ins))
                finally:
                    self.cast_outputs = saved
                declared = [v.type for v in self.program.outputs]
                shape_ok = len(got) == len(want) and all(
                    g.dtype.is_floating_point == t.dtype.is_floating_point and tuple(g.shape) == tuple(w.shape)
                    for g, t, w in zip(got, declared, want))
                if not shape_ok:
                    add(f"{self.executor} outputs have the declared kinds and shapes", False,
                        "kind (float or integer) or shape differs from the artifact's outputs")
                else:
                    max_abs, max_rel, problem = _compare(got, want)
                    if compiled:
                        cp = None
                        try:
                            prog = self._native[0] if self._native is not None else self.program
                            cp = fn.compiled(prog)
                        except KeyError:
                            pass
                        verified = bool(getattr(cp, "verified", False))
                        # a nonfinite or integer mismatch is a hard failure; the value error is the compiler's
                        # derived check against float64 (verified), reported next to the stored outputs
                        hard = problem if problem and (max_rel == float("inf")) else ""
                        add(f"{self.executor} first call checked against float64 by the compiler", verified,
                            f"max error {getattr(cp, 'max_error', float('nan')):.3e}" if verified else
                            "the first call check did not run (verification switched off?)")
                        add(f"{self.executor} outputs against the stored outputs", not hard,
                            hard or f"declared kinds and shapes, max rel error {max_rel:.3e} (reported, the bar is "
                                    "the compiler's derived check above)")
                    else:
                        if tolerance is None:
                            raise DeviceVerificationError(
                                f"executor {self.executor!r} is not compiled; pass tolerance= (relative to each "
                                "output's largest magnitude) for the check against the stored outputs")
                        add(f"{self.executor} outputs against the stored outputs", not problem and max_rel <= tolerance,
                            problem or f"max rel error {max_rel:.3e}, bar {tolerance:.0e}")
            except DeviceVerificationError:
                raise
            except Exception as e:
                add(f"{self.executor} runs the probe", False, f"{type(e).__name__}: {e}")

    @classmethod
    def load(cls, path: str, **kw: Any) -> "Runner":
        """Load an artifact file and build a runner for it.

        Args:
            path: the artifact file.
            **kw: keyword arguments of ``Runner``: ``executor`` (default "reference"), ``cast_outputs`` (default
                True) and ``fold_weights`` (default False).
        Returns:
            A ``Runner``.
        Raises:
            ArtifactError: when the file is damaged or of an unknown version.
        """
        return cls(_load(path), **kw)

    @property
    def metadata(self) -> Dict[str, Any]:
        """The metadata dict stored in the artifact."""
        return self.artifact.metadata

    @property
    def evidence(self) -> Optional[Dict[str, Any]]:
        """The verification evidence recorded at export (``truestar_export`` in the metadata), or None."""
        return self.artifact.metadata.get("truestar_export")

    def signature(self) -> str:
        """The program's typed signature as one line.

        Returns:
            Text of the form ``name(%x: type, ...) -> (types)``, followed by the symbol ranges (``B in [1, inf]``).
        """
        p = self.program
        ins = ", ".join(f"%{v.name}: {v.type}" for v in p.inputs)
        outs = ", ".join(str(v.type) for v in p.outputs)
        syms = "".join(f", {s} in [{lo}, {'inf' if hi is None else hi}]" for s, (lo, hi) in p.symbols.items())
        return f"{p.name}({ins}) -> ({outs}){syms}"

    def __call__(self, *inputs: Any, **kwargs: Any) -> Any:
        """Run the artifact. Called with plain tensors in the program's input order (the form every
        artifact accepts), it returns the flat list of output tensors. Called the way the model was
        exported, with keyword arguments or nested structures, it is ``call`` and returns the
        model's own output structure."""
        if kwargs or any(not isinstance(t, torch.Tensor) for t in inputs):
            return self.call(*inputs, **kwargs)
        return self._run_flat(inputs)

    def _run_flat(self, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        p = self.program
        if len(inputs) != len(p.inputs):
            raise IRError(f"{p.name} takes {len(p.inputs)} inputs ({self.signature()}), got {len(inputs)}",
                          code="TS2167")
        for v, t in zip(p.inputs, inputs):
            if not isinstance(t, torch.Tensor):
                raise IRError(f"input %{v.name} must be a tensor, got {type(t).__name__}", code="TS2167")
            if t.dtype != v.type.dtype:
                raise IRError(f"input %{v.name} is {t.dtype} but the artifact declares {v.type}; cast it with "
                              f".to({v.type.dtype})", code="TS2167")
        order = (self.evidence or {}).get("native_inputs")
        if order and self.executor != "reference" and not self.fold_weights:
            # a native artifact: compile the native function's own program (weights as inputs), so a
            # compiled executor gives the same bits as the native function compiled for it
            if self._native is None:
                from .native import native_form
                self._native = native_form(p, order)
            prog, assemble = self._native
            outs = EXECUTORS[self.executor](prog, assemble(list(inputs)))
        else:
            outs = EXECUTORS[self.executor](p, inputs)
        if self.cast_outputs:
            outs = [o.to(v.type.dtype) for o, v in zip(outs, p.outputs)]
        return outs

    @property
    def io(self) -> Optional[Dict[str, Any]]:
        """The stored input and output structures (artifacts exported since 2026-11-24)."""
        return (self.evidence or {}).get("io")

    def call(self, *args: Any, **kwargs: Any) -> Any:
        """Run with the arguments structured as at export (nested dicts, lists, tuples, NamedTuples,
        dataclasses, keyword arguments); returns the model's output structure. A structure that
        differs names the exact leaf, for example ``params['w']: missing key 'w'``.

        Args:
            args: the positional arguments, structured as at export.
            kwargs: the keyword arguments, structured as at export.

        Returns:
            The model's output structure, with tensors as leaves.

        Raises:
            StructureError: the structure, dtype or shape of an argument differs from the artifact, naming the leaf.
            IRError: an input is not a tensor or has another dtype than the artifact declares, or keyword arguments
                are passed to an artifact stored without an input structure.
        """
        from .. import pytree

        io = self.io
        if io is None:
            if kwargs:
                raise IRError(f"{self.program.name} was exported without a stored input structure; pass its "
                              f"{len(self.program.inputs)} input tensors positionally", code="TS2167")
            return self._run_flat(args)
        args_spec, kw_spec = io["inputs"]["children"]
        names = io.get("arg_names") or []
        want_pos = len(args_spec["children"])
        if len(args) != want_pos:
            raise pytree.StructureError("", f"{self.program.name} was exported with {want_pos} positional "
                                            f"argument(s) ({', '.join(names) or '...'}), got {len(args)}",
                                            code="TS2167")
        inputs = self.program.inputs

        def check(path, t, i):
            v = inputs[i]
            if t.dtype != v.type.dtype:
                raise pytree.StructureError(path, f"is {t.dtype} but the artifact declares {v.type}; cast it "
                                                  f"with .to({v.type.dtype})", code="TS2167")
            if t.dim() != v.type.rank or any(isinstance(d, int) and d != s for d, s in zip(v.type.shape, t.shape)):
                raise pytree.StructureError(path, f"has shape {list(t.shape)} but the artifact declares {v.type}",
                                            code="TS2167")

        is_t = lambda x: isinstance(x, torch.Tensor)  # noqa: E731
        count = [0]
        leaves: List[torch.Tensor] = []
        for i, (spec, a) in enumerate(zip(args_spec["children"], args)):
            leaves += pytree.match(spec, a, is_t, names[i] if i < len(names) else f"args[{i}]", check, count)
        want_kw, got_kw = list(kw_spec.get("keys", [])), list(kwargs)
        missing = [k for k in want_kw if k not in kwargs]
        extra = [k for k in got_kw if k not in want_kw]
        if missing or extra:
            parts = ([f"missing keyword argument{'s' if len(missing) > 1 else ''} {', '.join(missing)}"] if missing else [])                 + ([f"unexpected keyword argument{'s' if len(extra) > 1 else ''} {', '.join(extra)}"] if extra else [])
            raise pytree.StructureError(missing[0] if missing else extra[0],
                                        "; ".join(parts) + f" (exported with keywords: {', '.join(want_kw) or 'none'})",
                                        code="TS2167")
        for k, spec in zip(want_kw, kw_spec.get("children", [])):
            leaves += pytree.match(spec, kwargs[k], is_t, k, check, count)
        return pytree.unflatten(io["outputs"], self._run_flat(leaves))


def load(path: str, **kw: Any) -> Runner:
    """Load an artifact for running. Raises ArtifactError if the file is damaged or of an unknown version."""
    return Runner.load(path, **kw)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry of ``truestar run``: run a ``.tstar`` artifact on inputs, or print its signature.

    Args:
        argv: the arguments; None reads ``sys.argv``.

    Returns:
        0 when run, 1 when device verification fails, 2 for an unreadable artifact or inputs.
    """
    p = argparse.ArgumentParser(prog="truestar run", description="run a .tstar artifact")
    p.add_argument("artifact")
    p.add_argument("inputs", nargs="?", help="a .safetensors file with a tensor, a list or a dict of tensors "
                   "(truestar.interop.safeload.save_structured), or a .pt file with --allow-pickle")
    p.add_argument("--allow-pickle", action="store_true",
                   help="read a .pt inputs file you trust (in a separate process); refused by default (TS1980)")
    p.add_argument("-o", "--output", help="write the outputs (a list of tensors) here: safetensors for a "
                   ".safetensors name (safeload.save_structured), else torch.save")
    p.add_argument("--info", action="store_true", help="print the signature and the verification evidence")
    p.add_argument("--executor", default="reference", choices=sorted(set(EXECUTORS) | set(COMPILED_EXECUTORS)))
    p.add_argument("--verify-device", action="store_true",
                   help="run the probe stored in the file on this executor and device before anything else")
    a = p.parse_args(argv)
    from .probe import DeviceVerificationError
    try:
        r = load(a.artifact, executor=a.executor)
        if a.verify_device:
            print(r.verify_device().to_text())
    except DeviceVerificationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (IRError, OSError, ImportError) as e:  # ImportError: MissingDependencyError (TS022)
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.info or not a.inputs:
        print(r.signature())
        print(f"program hash {r.artifact.program_hash}, format version {r.artifact.format_version}")
        if r.evidence:
            print(json.dumps(r.evidence, indent=2, sort_keys=True))
        if not a.inputs:
            return 0
    from ..interop import safeload
    try:
        x = safeload.load_structured(a.inputs, allow_pickle=a.allow_pickle)
    except (safeload.SafeLoadError, OSError) as e:   # a folder or an unreadable file: a usage error
        print(f"error: {e}", file=sys.stderr)
        return 2
    from .. import pytree
    try:
        if isinstance(x, dict):            # keyword arguments, as exported
            outs = r.call(**x)
        else:
            x = [x] if isinstance(x, torch.Tensor) else list(x)
            outs = r(*x)
    except (IRError, ImportError, pytree.StructureError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    leaves, spec = pytree.flatten(outs, lambda t: isinstance(t, torch.Tensor))
    paths = pytree.leaf_paths(spec) if not isinstance(outs, list) else [f"output {i}" for i in range(len(leaves))]
    for pth, o in zip(paths, leaves):
        print(f"{pth or 'output'}: {str(o.dtype).replace('torch.', '')}{list(o.shape)}")
    if a.output:
        if a.output.endswith(".safetensors"):
            safeload.save_structured(list(outs) if isinstance(outs, tuple) else outs, a.output)
        else:
            torch.save(outs, a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
