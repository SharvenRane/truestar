"""Export a native Truestar model (``@truestar.native`` over ``truestar.nn`` layers) to a ``.tstar`` file.

No torch.export and no PyTorch module are involved. The program comes straight from the native
function's own IR: the parameters named in ``weights`` become the artifact's params (their values
are taken from the example call and stored in the file), every other tensor parameter stays an
input, and static parameters are fixed at the values of the example call.

The artifact that is checked is the artifact that ships. The program is serialized and parsed back
from those bytes, and the parsed program is what every check runs:

1. **bitwise**: on the example call, the parsed program and the native function's own compiled
   program (weights as inputs) give identical outputs in the float64 reference interpreter;
2. **float64**: the parsed program in float64 against the function's Python source run eagerly in
   float64 through PyTorch (the native front end runs the same source both ways), relative error at
   most ``tolerance``; on the example call and, for every symbolic dim of the inputs, at a second
   size of that dim;
3. **executors** (optional): for each name in ``executors`` (for example "cpu"), the artifact as
   loaded by ``truestar.export.load(path, executor=name)`` and the native program compiled for the
   same executor give bit identical outputs on the example call.

If any check fails nothing is written. See docs/EXPORT.md, section "Native models".
"""

from __future__ import annotations

import copy
import datetime as _dt
import os
import platform
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..ir import serialize
from ..ir.core import Program
from .exporter import (CAPTURE, DEFAULT_TOLERANCE, EVIDENCE_KEY, INTEGRITY, ExportError, ExportResult,
                       VerificationError, _BranchRecorder, _compare, _resize_axis, _walk_conds, _weakness, inputs_sha256)


def is_native(obj: Any) -> bool:
    """True when ``obj`` is a native function (``@truestar.native``)."""
    from ..frontend.function import NativeFunction
    return isinstance(obj, NativeFunction)


def _strip(spec: Dict[str, Any]) -> Dict[str, Any]:
    """An annotation tree as plain JSON: the TensorSpec of each leaf and the class objects dropped."""
    out = {k: v for k, v in spec.items() if k not in ("spec", "cls", "children")}
    if "children" in spec:
        out["children"] = [_strip(c) for c in spec["children"]]
    return out


def _leaf_spec_tree(fn, name: str) -> Dict[str, Any]:
    tree = fn.trees.get(name)
    return {"kind": "leaf"} if tree is None else _strip(tree)


def _is_tensor(x) -> bool:
    return isinstance(x, torch.Tensor)


def _to64_tree(obj):
    from torch.utils._pytree import tree_map
    return tree_map(lambda t: (t.detach().cpu().double() if t.is_floating_point() else t.detach().cpu())
                    if isinstance(t, torch.Tensor) else t, obj)


def _bake(prog: Program, baked: Sequence[Tuple[int, torch.Tensor, str]]) -> Program:
    """A copy of ``prog`` whose inputs at the given positions are params holding the given data."""
    p = copy.deepcopy(prog)
    take = {i: (t, path) for i, t, path in baked}
    inputs, params, data = [], list(p.params), dict(p.param_data)
    for i, v in enumerate(p.inputs):
        if i not in take:
            inputs.append(v)
            continue
        t, path = take[i]
        if not all(isinstance(d, int) for d in v.type.shape):
            raise ExportError(f"export refused: weight {path} has a symbolic shape {v.type} in the signature; "
                              "a stored weight needs a fixed shape. Keep it an input (leave it out of weights=)",
                              code="TS2180")
        if tuple(t.shape) != tuple(v.type.shape) or t.dtype != v.type.dtype:
            raise ExportError(f"export refused: weight {path} is {str(t.dtype).replace('torch.', '')}"
                              f"{list(t.shape)} but the signature declares {v.type}", code="TS2180")
        v.kind = "param"
        params.append(v)
        data[v.name] = t.detach().cpu().contiguous().clone()
    p.inputs, p.params, p.param_data = inputs, params, data
    p.verify()
    return p


def native_form(program: Program, order: Sequence[str]):
    """The artifact's program in the native function's own form: the stored weights back as inputs,
    in the order ``order`` (evidence ``native_inputs``). Returns ``(program, assemble)``, where
    ``assemble(inputs)`` turns the artifact's inputs into the full input list. A compiled executor
    given this form compiles the very program the native function compiled, so the two give the
    same bits; compiled with the weights as params, the compiler may specialize on their values."""
    p = copy.deepcopy(program)
    byname = {v.name: v for v in list(p.inputs) + list(p.params)}
    missing = [n for n in order if n not in byname]
    if missing:
        raise ExportError(f"the artifact's native input order names {missing}, which the program does not have")
    user = {v.name for v in p.inputs}
    moved = [byname[n] for n in order if n not in user]
    data = {}
    for v in moved:
        v.kind = "input"
        data[v.name] = p.param_data.pop(v.name)
    p.params = [v for v in p.params if v.kind == "param"]
    p.inputs = [byname[n] for n in order]
    user_order = [v.name for v in program.inputs]

    on_device: Dict[Any, Dict[str, torch.Tensor]] = {}   # the weights, copied once per device

    def assemble(inputs):
        given = dict(zip(user_order, inputs))
        dev = inputs[0].device if inputs else torch.device("cpu")
        if dev not in on_device:
            on_device[dev] = {k: t.to(dev) for k, t in data.items()}
        return [given[n] if n in given else on_device[dev][n] for n in order]

    p.verify()
    return p, assemble


def _symbol_axes(prog: Program) -> Dict[str, List[Tuple[int, int]]]:
    """symbol -> [(input index, axis)] for axes that are exactly that symbol. A symbol that also
    appears inside an expression (``T - 1``) of an input is left out: it cannot be resized alone."""
    import sympy

    plain: Dict[str, List[Tuple[int, int]]] = {}
    compound = set()
    for i, v in enumerate(prog.inputs):
        for ax, d in enumerate(v.type.shape):
            if isinstance(d, sympy.Symbol):
                plain.setdefault(str(d), []).append((i, ax))
            elif isinstance(d, sympy.Basic):
                compound |= {str(s) for s in d.free_symbols}
    return {s: axes for s, axes in plain.items() if s not in compound}


def _new_size(sym: str, cur: int, lo: int, hi: Optional[int], want: Optional[int]) -> Optional[int]:
    if want is not None:
        return want
    for n in ((7,) if sym == "B" else ()) + (cur + 3, cur - 1, cur + 1):
        if n != cur and n >= max(lo, 1) and (hi is None or n <= hi):
            return n
    return None


def export_native(fn, args: Any = (), output: Optional[str] = None, *, kwargs: Optional[Dict[str, Any]] = None,
                  weights: Sequence[str] = (), sizes: Optional[Dict[str, Optional[int]]] = None,
                  reference_fn=None, executors: Sequence[str] = (), tolerance: float = DEFAULT_TOLERANCE,
                  name: Optional[str] = None) -> ExportResult:
    """Export a native function, called as ``fn(*args, **kwargs)``, to a verified ``.tstar`` artifact.

    The program is the native function's own IR; torch.export is never called. ``truestar.export.load``
    runs the file with no model source, no layer classes and no weights file.

    Args:
        fn: a function decorated with ``@truestar.native``.
        args, kwargs: the example call. Static (non tensor) parameters take their values from it.
        weights: names of tensor parameters to store in the artifact (usually the parameter tree,
            ``weights=["p"]``). Their values are the ones in the example call; they must have fixed
            shapes. Every other tensor parameter stays an input of the artifact, in signature order.
        sizes: second sizes for the symbolic dims, ``{"B": 5}``; None for a symbol skips its second
            check. Default: 7 for ``B``, else the example size plus 3 (or a nearby size in range).
        reference_fn: a callable taking the same arguments as ``fn`` in float64 and returning the float64
            result. Default: ``fn.python``, the function's own source run eagerly through PyTorch.
        executors: runner executor names ("cpu", "cuda", ...) whose artifact run must be bit identical
            to the native program compiled for that executor, on the example call.
        tolerance: maximum relative error (per output, against its largest magnitude) between the
            artifact in float64 and the float64 reference.
        output: path to write; None runs every check and returns the bytes without writing.
        name: program name in the evidence (default: the function name).
    Returns:
        An ``ExportResult`` (path, program, program hash, evidence, artifact bytes).
    Raises:
        ExportError: a refusal (unknown weight name, random draws, symbolic weight shape); nothing is
            written.
        VerificationError: a check failed (the message lists every check); nothing is written.
    Example:
        import os
        import tempfile

        import torch
        import truestar
        from truestar import Tensor, nn
        from truestar.export import export, load

        net = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 3))

        @truestar.native
        def predict(p: net.spec, x: Tensor["B", 8]) -> Tensor["B", 3]:
            return net(p, x)

        p = net.init(seed=0)
        path = os.path.join(tempfile.mkdtemp(), "mlp.tstar")
        export(predict, (p, torch.randn(4, 8)), path, weights=["p"])   # no torch.export
        runner = load(path)
        x = torch.randn(5, 8)
        assert torch.equal(runner(x)[0], predict(p, x).float())       # bit for bit
    """
    from .. import pytree
    from ..frontend.function import source_mode
    from ..ir import reference as ref

    if not is_native(fn):
        raise ExportError(f"export_native takes a native function (@truestar.native), got {type(fn).__name__}",
                          code="TS2180")
    args = (args,) if isinstance(args, torch.Tensor) else tuple(args)
    kwargs = dict(kwargs or {})
    name = name or fn.name
    try:
        bound = fn.py_signature.bind(*args, **kwargs)
    except TypeError as e:
        raise ExportError(f"export refused: the example call does not match {fn.name}: {e}", code="TS2180") from None
    bound.apply_defaults()
    tensor_params = [n for n in fn.py_signature.parameters if n in fn.specs or n in fn.trees]
    unknown = [w for w in weights if w not in tensor_params]
    if unknown:
        raise ExportError(f"export refused: weights names {unknown}, which {'is' if len(unknown) == 1 else 'are'} "
                          f"not tensor parameters of {fn.name} (tensor parameters: {tensor_params})", code="TS2180")
    static = {n: bound.arguments[n] for n in fn.static_params}
    c = fn.specialize(**static)
    if c.key_input or c.program.key is not None:
        raise ExportError(f"export refused: {name} draws random numbers; an artifact with a key input is not "
                          "supported yet. Pass the noise in as an input.\nNo artifact was written.", CAPTURE)
    if c.program.state:
        raise ExportError(f"export refused: {name} carries state between calls (a training program); export "
                          "the forward function instead.\nNo artifact was written.", CAPTURE)
    full_dev = fn._flat_arguments(c, bound)   # program order, checked against the signature
    full = [t.detach().cpu() for t in full_dev]   # the checks run on the CPU; executors on the given device

    # positions of each parameter's leaves in the program inputs
    spans: Dict[str, Tuple[int, int]] = {}
    pos = 0
    for n in tensor_params:
        k = len(pytree.leaf_paths(fn.trees[n], n)) if n in fn.trees else 1
        spans[n] = (pos, pos + k)
        pos += k
    if pos != len(c.program.inputs):
        raise ExportError(f"internal error: {fn.name} has {len(c.program.inputs)} program inputs, the signature "
                          f"gives {pos}", CAPTURE)
    paths = [p for p, _ in c.signature.params]
    baked = [(i, full[i], paths[i]) for w in weights for i in range(*spans[w])]
    kept_params = [n for n in tensor_params if n not in weights]
    kept_idx = [i for n in kept_params for i in range(*spans[n])]
    prog = _bake(c.program, baked)
    order = [v.name for v in c.program.inputs]   # the native function's own input order, weights included
    prog.name = name

    blob = serialize.dumps(prog)
    shipped = serialize.loads(blob).program
    phash = serialize.program_hash(shipped)
    kept = [full[i] for i in kept_idx]
    kept_dev = [full_dev[i] for i in kept_idx]

    # 1. bitwise: the parsed artifact against the native program itself, both in the reference
    want_bits = ref.run(c.program, *full)
    got_bits = ref.run(shipped, *kept)
    bit_problem = ""
    if len(want_bits) != len(got_bits):
        bit_problem = f"{len(got_bits)} outputs against {len(want_bits)}"
    else:
        for i, (g, w) in enumerate(zip(got_bits, want_bits)):
            if g.dtype != w.dtype or g.shape != w.shape or not torch.equal(g, w):
                same_nan = g.is_floating_point() and torch.equal(torch.isnan(g), torch.isnan(w)) and \
                    torch.equal(torch.where(torch.isnan(g), 0, g), torch.where(torch.isnan(w), 0, w))
                if not same_nan:
                    bit_problem = f"output {i} differs"
                    break

    # 2. float64 against the source run eagerly
    ref_fn = reference_fn or fn.python
    axes = _symbol_axes(shipped)
    sizes = dict(sizes or {})
    gen = torch.Generator().manual_seed(0)
    check_sets = [("example", list(kept), {})]
    for sym in sorted(axes):
        if sym in sizes and sizes[sym] is None:
            continue
        i0, ax0 = axes[sym][0]
        cur = kept[i0].shape[ax0]
        lo, hi = shipped.symbols.get(sym, (1, None))
        new = _new_size(sym, cur, lo, hi, sizes.get(sym))
        if new is None or new == cur:
            continue
        varied = list(kept)
        for i, ax in axes[sym]:
            varied[i] = _resize_axis(varied[i], ax, new, gen)
        check_sets.append((f"second_{sym}", varied, {sym: new}))

    def call_args(flat_kept):
        """The full call with ``flat_kept`` in place of the kept inputs (weights from the example)."""
        values = dict(bound.arguments)
        it = iter(flat_kept)
        for n in kept_params:
            if n in fn.trees:
                k = spans[n][1] - spans[n][0]
                values[n] = pytree.unflatten(_strip_for_unflatten(fn.trees[n]), [next(it) for _ in range(k)])
            else:
                values[n] = next(it)
        return values

    checks = []
    recorder = _BranchRecorder()
    for label, inputs, at in check_sets:
        values = _to64_tree(call_args(inputs))
        problem = ""
        casts = ref.exact_float32_casts()
        try:
            with torch.no_grad(), casts, source_mode():
                want = pytree.flatten(ref_fn(**values), _is_tensor)[0]
        except Exception as e:  # the user's source, any exception type
            want, problem = [], f"the float64 reference failed: {type(e).__name__}: {e}"
        got = []
        if not problem:
            prev_trace = ref.set_cond_trace(recorder)
            try:
                got = ref.run(shipped, *[t.double() if t.is_floating_point() else t for t in inputs])
            except Exception as e:
                problem = f"the program cannot run on these inputs: {type(e).__name__}: {e}"
            finally:
                ref.set_cond_trace(prev_trace)
        if problem:
            max_abs = max_rel = float("inf")
        else:
            max_abs, max_rel, problem = _compare(got, want)
        passed = not problem and max_rel <= tolerance
        checks.append({"name": label, "sizes": at, "input_shapes": [list(t.shape) for t in inputs],
                       "input_dtypes": [str(t.dtype).replace("torch.", "") for t in inputs],
                       "inputs_sha256": inputs_sha256(inputs), "max_abs_error": max_abs,
                       "max_rel_error": max_rel, "passed": passed, "problem": problem,
                       "weak": _weakness(want, tolerance) if passed else "",
                       "float32_casts_kept_float64": casts.count})

    # branch coverage (the native front end has no second implementation of a side to check against)
    branches, warnings = [], []
    for n in _walk_conds(shipped):
        r = recorder.seen.get(id(n.attrs["then_branch"]), {"then": 0, "else": 0})
        where = n.source or f"%{n.output.name}"
        branches.append({"where": where, "then_taken": r["then"], "else_taken": r["else"]})
        if not r["then"] or not r["else"]:
            side = "then" if not r["then"] else "else"
            warnings.append(f"the {side} side of the branch at {where} never ran in any check")

    # 3. executors: the artifact as loaded against the native program compiled for the same executor
    exec_checks = []
    if not bit_problem and not any(not ch["passed"] for ch in checks):
        from .runner import EXECUTORS, _ensure_executor
        for ex_name in executors:
            _ensure_executor(ex_name)
            if ex_name not in EXECUTORS:
                raise ExportError(f"unknown executor {ex_name!r}; available: {sorted(EXECUTORS)}", code="TS2180")
            run = EXECUTORS[ex_name]
            first = {}
            try:
                loaded, assemble = native_form(serialize.loads(blob).program, order)
                a = run(loaded, assemble(kept_dev))
                b = run(c.program, full_dev)
                same = len(a) == len(b) and all(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
                                                for x, y in zip(a, b))
                problem = "" if same else "outputs differ"
                cp = run.compiled(loaded) if hasattr(run, "compiled") else None
                if cp is not None:   # the compiled program's own first call check against float64
                    first = {"first_call_verified": bool(cp.verified), "first_call_max_error": cp.max_error}
                    if not cp.verified:
                        same, problem = False, "the first call was not verified against float64"
            except Exception as e:
                same, problem = False, f"{type(e).__name__}: {e}"
            exec_checks.append({"executor": ex_name, "bitwise": same, "problem": problem, **first})

    failed = [ch for ch in checks if not ch["passed"]]
    bad_exec = [e for e in exec_checks if not e["bitwise"]]
    if bit_problem or failed or bad_exec:
        lines = [f"export refused: the exported program of {name} failed its checks, so no artifact was written."]
        lines.append(f"  bitwise against the native program: {'FAIL (' + bit_problem + ')' if bit_problem else 'PASS'}")
        for ch in checks:
            detail = ch["problem"] or f"max rel error {ch['max_rel_error']:.3e}, bar {tolerance:.0e}"
            lines.append(f"  {ch['name']} {ch['input_shapes']}: {'PASS' if ch['passed'] else 'FAIL'} ({detail})")
        for e in exec_checks:
            lines.append(f"  executor {e['executor']}: {'PASS' if e['bitwise'] else 'FAIL (' + e['problem'] + ')'}")
        raise VerificationError("\n".join(lines), checks)

    from .. import __version__
    from .probe import make_probes
    batch_rows = {i for i, ax in axes.get("B", []) if ax == 0}
    probes, probe_record = make_probes(shipped, [(lab, ins) for lab, ins, _ in check_sets],
                                       batch_slicable=batch_rows == set(range(len(kept))))
    if not probes:
        warnings.append(f"no device probe stored: {probe_record['reason']}; load(..., verify_device=True) is "
                        "not available for this file")
    dyn_dims: Dict[str, Dict[str, str]] = {}   # input path -> axis -> symbol, the batch symbol left out
    for sym, at in axes.items():
        for i, ax in at:
            if sym != "B":
                dyn_dims.setdefault(paths[kept_idx[i]], {})[str(ax)] = sym
    out_spec = copy.deepcopy(c.signature.out_tree)
    pytree._drop_classes(out_spec)
    in_spec = {"kind": "tuple", "children": [
        {"kind": "tuple", "children": [_leaf_spec_tree(fn, n) for n in kept_params]},
        {"kind": "dict", "keys": [], "children": []}]}
    evidence = {
        "warnings": sorted({f"{ch['name']}: {ch['weak']}" for ch in checks if ch["weak"]}) + warnings,
        "verified": True,
        "model": name,
        "model_class": f"{fn.python.__module__}.{fn.python.__qualname__}",
        "source": "native",
        "reference": ("truestar.ir.reference float64 against the function's Python source run eagerly in float64"
                      if reference_fn is None else "truestar.ir.reference float64 against the given reference_fn"),
        "tolerance": tolerance,
        "bitwise_native": True,
        "checks": checks,
        "executor_checks": exec_checks,
        "branches": branches,
        "weights": list(weights),
        "native_inputs": order,
        "static": {k: repr(v) for k, v in static.items()},
        "batch_symbol": "B" if "B" in shipped.symbols else None,
        "batch_range": list(shipped.symbols["B"]) if "B" in shipped.symbols else None,
        "dynamic_dims": dyn_dims,
        "io": {"inputs": in_spec, "outputs": out_spec, "arg_names": kept_params},
        "graph": "native",
        "device_probe": probe_record,
        "program_hash": phash,
        "torch_version": torch.__version__,
        "truestar_version": __version__,
        "python_version": platform.python_version(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
    }
    artifact = serialize.dumps(shipped, {EVIDENCE_KEY: evidence}, probes or None)
    if serialize.loads(artifact, verify=False).program_hash != phash:
        raise ExportError("internal error: the artifact's program hash changed after verification", INTEGRITY)
    path = None
    if output:
        serialize.write_bytes(artifact, output)
        path = os.path.abspath(output)
        with open(path, "rb") as f:
            if f.read() != artifact:
                raise ExportError(f"internal error: {path} does not hold the bytes that were written", INTEGRITY)
    def eager(flat_kept):
        """The function's source run eagerly through PyTorch in the inputs' own dtype (the weights
        of the example call)."""
        with torch.no_grad(), source_mode():
            return pytree.flatten(ref_fn(**call_args([t.detach().cpu() for t in flat_kept])), _is_tensor)[0]

    return ExportResult(path, shipped, phash, evidence, artifact, inputs=list(kept), eager=eager)


def _strip_for_unflatten(tree: Dict[str, Any]) -> Dict[str, Any]:
    """An annotation tree usable by ``pytree.unflatten`` (classes kept, leaf specs dropped)."""
    out = {k: v for k, v in tree.items() if k not in ("spec", "children")}
    if "children" in tree:
        out["children"] = [_strip_for_unflatten(ch) for ch in tree["children"]]
    return out


