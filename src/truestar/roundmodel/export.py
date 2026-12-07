"""Export where a Truestar program rounds: the ``truestar.rounding_model`` JSON document.

Docs: docs/ROUNDING_MODEL.md. Author: Sharven Rane, 2026-12-05. Plan 0.4 item 16.

A neural network verifier proves a property of some arithmetic. When it assumes real arithmetic, or
a float32 sum in an order it guesses, its proof does not cover the bits that run (Szasz et al.,
ICML 2025, built networks that exploit exactly that gap). Truestar fixes its summation orders and
accumulators, so it can write them down: per op, which sums are exact, in which order and format
the others accumulate, and every named rounding point. The document is versioned JSON with its own
schema (``evaluate.SCHEMA``, version 1) and is read by the independent evaluator in
``roundmodel/evaluate.py`` (standard library only).

What is exported, and from what:

* :func:`export_program` takes an imported IR program (``truestar.ir.import_module``) and the
  target the compiled program runs on. Version 1 exports the CPU executor (Truestar's numba
  kernels, kernel/cpu_backend.py) in float32 (the default mode), whose contract is
  stated in docs/BACKENDS.md and the backend's docstring: a float32 accumulator starting at +0
  adding each exact product of the float32 operands with one rounding (a fused multiply add) in
  increasing index order (TRUESTAR_CPU_ACC=float64: a float64 accumulator, rounded once to float32
  at the store), the bias added in float64, one rounding to float32 at the store; float32 elementwise
  arithmetic rounded once to float32 (numba computes some of it in float64 first, which gives the
  same value for +, -, *: binary64 has at least 2p + 2 bits for p = 24); ReLU exact; row sums
  sequential in float64.
* :func:`export_compiled` takes a ``CompiledProgram`` and reads its target from it, refusing one
  with fallbacks or library ops (they run other code).
* :func:`exact_blocks_sum` describes the portable tensor core contraction (kernel/tcexact.py),
  backend independent by construction: exact integer digit sums, then named float32 roundings.
  :func:`order_free_row_sum` describes the order free sum (kernel/ordersum.py): one rounding per
  term to a grid, an exact integer total, one rounding. Both are GPU kernel modes, so they are
  exported as one op documents (:func:`single_op_model`) and checked against their definitions.
* :func:`generic_float32` rewrites a document to the generic float32 model a verifier assumes when
  it knows nothing (float32 products, float32 accumulation in increasing order), for contrast.

Anything else is refused with TS1960 (the op, and why), never described approximately.
:func:`verify_export` runs the independent evaluator on given inputs and compares the bits with
the compiled program's outputs (TS1961 on any difference).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

from . import evaluate as E

FORMATS = {
    "binary64": {"precision": 53, "emin": -1022, "emax": 1023},
    "binary32": {"precision": 24, "emin": -126, "emax": 127},
    "binary16": {"precision": 11, "emin": -14, "emax": 15},
    "bfloat16": {"precision": 8, "emin": -126, "emax": 127},
    "tf32": {"precision": 11, "emin": -126, "emax": 127},
}
RNE = "nearest_even"
ROUND_ONCE_FUNCTIONS = ("exp", "log", "tanh", "erf", "rsqrt", "sigmoid")


class RoundingModelError(ValueError):
    """TS1960: no published rounding model for this op, mode or target; nothing is exported."""

    code = "TS1960"

    def __init__(self, msg: str):
        super().__init__(f"TS1960: {msg}")


class RoundingModelMismatch(AssertionError):
    """TS1961: the independent evaluation of the exported model differs from the compiled bits."""

    code = "TS1961"


def _r(fmt: str) -> Dict[str, str]:
    return {"format": fmt, "mode": RNE}


def cpu_dot_sum() -> Dict[str, Any]:
    """The CPU executor's contraction, in order from +0: by default (kernel/cpu_backend.acc_mode
    "float32") a binary32 accumulator adding each exact product with one rounding (a fused
    multiply add); under TRUESTAR_CPU_ACC=float64 exact products into a binary64 accumulator."""
    from ..kernel import cpu_backend
    acc = "binary32" if cpu_backend.acc_mode() == "float32" else "binary64"
    return {"kind": "sequential", "order": "ascending", "init": "+0", "product": "exact",
            "accumulator": _r(acc)}


def cpu_row_sum() -> Dict[str, Any]:
    """The CPU executor's row sum: a binary64 accumulator from +0, in order."""
    return {"kind": "sequential", "order": "ascending", "init": "+0", "accumulator": _r("binary64")}


def order_free_row_sum() -> Dict[str, Any]:
    """kernel/ordersum.py: grid anchored at the row's largest binary32 exponent field."""
    from ..kernel import ordersum
    return {"kind": "order_free", "anchor_format": "binary32", "kept_bits": ordersum.PRECISION_BITS,
            "anchor": "largest biased exponent field among the finite terms, at least 1",
            "grid": "step 2**L, L = anchor - 126 - kept_bits",
            "term_rounding": {"to": "integer multiples of 2**L", "mode": RNE},
            "total": "exact integer",
            "result": _r("binary32"),
            "result_steps": "R32(R32(total) * 2**L): the second rounding is exact unless the result is subnormal",
            "zero": "+0", "max_terms": ordersum.MAX_TERMS,
            "specials": "any NaN, or both infinities: NaN; else any +inf: +inf; any -inf: -inf"}


def exact_blocks_sum(tf32: bool = False, kb: Optional[int] = None) -> Dict[str, Any]:
    """The portable tensor core contraction of kernel/tcexact.py (one K block of kb columns)."""
    from ..kernel import tcexact as T
    kb = T.PORTABLE_BK if kb is None else int(kb)
    T.engine_for(kb)
    return {"kind": "exact_blocks", "block": kb,
            "operand_rounding": _r("tf32") if tf32 else None,
            "rounding_format": "binary32",
            "scale": {"top": T.TOP, "headroom": T.HEADROOM, "clamp": [T.EXP_LO, T.EXP_HI],
                      "rule": "e = clamp(exponent_field(R32(max|v| * headroom)) - 126); t = R32(v * 2**(top - e))"},
            "digits": {"count": T.DIGITS, "bits": T.DIGIT_BITS, "weights": 3,
                       "rule": "d0 = rn(t), t1 = (t - d0) * 2**bits, d1 = rn(t1), t2 = ..., rn ties to even; every step exact"},
            "integer_sums": "I_w = sum over the block of d_p(a) d_q(b), p + q = w, exact integers below 2**22",
            "combine": "s = R32(R32(R32(I_2) * 2**-7) + R32(I_1)); s = R32(R32(s * 2**-7) + R32(I_0)); "
                       "r = R32(R32(s * 2**(ea - top)) * 2**(eb - top))",
            "blocks": {"order": "ascending", "init": "+0", "accumulator": _r("binary32"),
                       "padding": "the last block is padded with zeros"},
            "specials": "a dot with a non finite operand takes its IEEE value (NaN, or the infinity's sign)"}


def _producer() -> Dict[str, str]:
    from .. import __version__
    try:
        import torch
        tv = torch.__version__
    except ImportError:  # pragma: no cover
        tv = None
    return {"tool": "truestar", "truestar_version": __version__, "torch_version": tv}


def _shape(v) -> List[int]:
    out = []
    for d in v.type.shape:
        if not isinstance(d, int):
            raise RoundingModelError(f"value {v.name!r} has a symbolic dim {d!r}: version 1 exports "
                                     "static shapes only (import the program at the shape you verify)")
        out.append(int(d))
    return out


def _fmt_of(v) -> str:
    import torch
    if v.type.dtype == torch.float32:
        return "binary32"
    raise RoundingModelError(f"value {v.name!r} is {v.type.dtype}: version 1 exports float32 "
                             "programs only (16 bit values are rounded outside the CPU kernels)")


def export_program(prog, backend: str = "cpu", dtype: str = "float32") -> Dict[str, Any]:
    """The rounding model of an IR program compiled for ``backend`` and ``dtype``.

    Raises RoundingModelError (TS1960) for any op, dtype or target without a published model."""
    if backend != "cpu":
        raise RoundingModelError(f"backend {backend!r}: version 1 exports the CPU executor only; the "
                                 "GPU contractions follow launch configs this exporter does not read "
                                 "(the portable tensor core sum is exportable alone: exact_blocks_sum)")
    if dtype != "float32":
        raise RoundingModelError(f"dtype {dtype!r}: version 1 exports float32 programs only")
    ops: List[Dict[str, Any]] = []
    for n in prog.nodes:
        src = str(n.source) if getattr(n, "source", None) is not None else None
        ins = [None if i is None else i.name for i in n.inputs]
        out = n.output
        entry: Dict[str, Any] = {"op": n.op, "inputs": ins, "output": out.name, "shape": _shape(out)}
        for i in n.inputs:
            if i is not None:
                _fmt_of(i)
        _fmt_of(out)
        if n.op == "linear":
            entry.update(sum=cpu_dot_sum(), store=_r("binary32"),
                         terms="x[..., k] * w[n, k] for k = 0 .. K - 1")
            if len(ins) > 2 and ins[2] is not None:
                entry["bias"] = _r("binary64")
                entry["bias_rule"] = "y = R32(R64(acc + b))"
            else:
                entry["inputs"] = ins[:2]
        elif n.op == "matmul":
            if len(n.inputs[0].type.shape) != 2 or len(n.inputs[1].type.shape) != 2:
                raise RoundingModelError(f"matmul {out.name!r}: version 1 exports 2 dim matmuls only")
            entry.update(sum=cpu_dot_sum(), store=_r("binary32"), terms="a[i, k] * b[k, j]")
        elif n.op == "relu":
            entry.update(store=_r("binary32"), rule="max(x, +0), NaN kept: exact")
        elif n.op in ("add", "sub", "mul"):
            if len(ins) != 2 or any(i is None for i in ins) or n.attrs.get("alpha", 1) != 1:
                raise RoundingModelError(f"{n.op} {out.name!r}: version 1 exports the two tensor form only "
                                         "(no scalar operand, no alpha)")
            entry.update(rounding=_r("binary32"), store=_r("binary32"))
        elif n.op == "neg":
            entry.update(store=_r("binary32"), rule="exact")
        elif n.op == "reshape":
            entry.update(store=_r("binary32"), rule="row major reshape to shape: exact")
        elif n.op == "sum":
            dims = n.attrs.get("dims")
            rank = len(n.inputs[0].type.shape)
            if dims not in ([-1], [rank - 1]):
                raise RoundingModelError(f"sum {out.name!r} over dims {dims}: version 1 exports sums over the "
                                         "last dim only")
            entry.update(dims=[-1], keepdim=bool(n.attrs.get("keepdim", False)),
                         sum=cpu_row_sum(), store=_r("binary32"))
        elif n.op in ROUND_ONCE_FUNCTIONS:
            raise RoundingModelError(f"{n.op} {out.name!r}: the CPU executor calls the host's math library "
                                     "here, whose rounding is not published (round once math, "
                                     "docs/ROUND_ONCE.md, is a kernel option, not a CPU program mode)")
        else:
            raise RoundingModelError(f"op {n.op!r} ({out.name}, {src}) has no published rounding model in "
                                     "version 1 (exported: linear, matmul, relu, add, sub, mul, neg, reshape, "
                                     "sum over the last dim)")
        if src:
            entry["source"] = src
        ops.append(entry)
    used = {"binary32", "binary64"}
    return {
        "schema": E.SCHEMA, "version": E.VERSION,
        "producer": _producer(),
        "target": {"backend": "cpu", "executor": "Truestar CPU kernels (numba, kernel/cpu_backend.py)",
                   "dtype": "float32",
                   "contract": _cpu_contract()},
        "formats": {k: dict(FORMATS[k]) for k in sorted(used)},
        "inputs": [{"name": v.name, "shape": _shape(v), "format": _fmt_of(v)} for v in prog.inputs],
        "params": [{"name": v.name, "shape": _shape(v), "format": _fmt_of(v)} for v in prog.params],
        "outputs": [{"name": v.name, "shape": _shape(v), "format": _fmt_of(v)} for v in prog.outputs],
        "ops": ops,
        "nan": "every NaN result is the canonical quiet NaN of its format",
        "scope": ("This model states where the named target rounds, for these shapes. It holds for "
                  "the Truestar version in producer; it is not a proof about any other executor."),
    }


def _cpu_contract() -> Dict[str, str]:
    from ..kernel import cpu_backend
    return {"cpu_product_version": cpu_backend.product_version()}


def export_compiled(cp) -> Dict[str, Any]:
    """The rounding model of a CompiledProgram (its program and its compile options)."""
    o = cp.opts
    if o.device != "cpu":
        raise RoundingModelError(f"a program compiled for {o.device!r}: version 1 exports the CPU executor only")
    if getattr(o, "mixed", False):
        raise RoundingModelError("a mixed precision program: version 1 exports float32 programs only")
    rep = cp.report
    if rep.fallbacks or rep.of_kind("library"):
        names = [f.get("name") for f in rep.fallbacks] + [f.get("name") for f in rep.of_kind("library")]
        raise RoundingModelError(f"ops {names} run through the float64 reference or a library kernel, "
                                 "not the CPU kernels this model describes")
    if getattr(o, "same_bits", False) or getattr(o, "portable_tensor_cores", False) or getattr(o, "policy_invariant", False):
        raise RoundingModelError("same_bits, portable tensor core and policy invariant programs are GPU modes; "
                                 "version 1 exports the default CPU executor")
    return export_program(cp.program, "cpu", o.dtype)


def export_module(model, inputs: Sequence) -> Dict[str, Any]:
    """Import an nn.Module at the shapes of inputs and export its CPU rounding model."""
    from .. import ir
    return export_program(ir.import_module(model, tuple(inputs)), "cpu", "float32")


def single_op_model(op: str, shapes: Dict[str, Sequence[int]], out_shape: Sequence[int], sum_spec: Dict[str, Any],
                    **extra) -> Dict[str, Any]:
    """A one op document (a matmul or a row sum) for a sum descriptor on its own: the portable tensor
    core contraction (exact_blocks_sum) or the order free row sum (order_free_row_sum), which are
    defined by their math and not by a CPU program. ``shapes``: input name to shape, in order."""
    names = list(shapes)
    entry = {"op": op, "inputs": names, "output": "y", "shape": list(out_shape), "sum": sum_spec,
             "store": _r("binary32")}
    entry.update(extra)
    used = {"binary32", "binary64"} | ({"tf32"} if (sum_spec.get("operand_rounding") or {}).get("format") == "tf32" else set())
    return {"schema": E.SCHEMA, "version": E.VERSION, "producer": _producer(),
            "target": {"backend": "definition", "dtype": "float32"},
            "formats": {k: dict(FORMATS[k]) for k in sorted(used)},
            "inputs": [{"name": n, "shape": list(s), "format": "binary32"} for n, s in shapes.items()],
            "params": [], "outputs": [{"name": "y", "shape": list(out_shape), "format": "binary32"}],
            "ops": [entry]}


def generic_float32(model: Dict[str, Any]) -> Dict[str, Any]:
    """The same program under the generic float32 model a verifier assumes without an exported
    model: every product rounded to float32, every sum a float32 accumulator in increasing order
    (bias added last, in float32). A contrast, not a Truestar target."""
    m = copy.deepcopy(model)
    m["target"] = {"backend": "generic_float32", "dtype": "float32",
                   "note": "float32 products and float32 accumulation in increasing order"}
    m["formats"]["binary32"] = dict(FORMATS["binary32"])
    for op in m["ops"]:
        if "sum" in op:
            s = {"kind": "sequential", "order": "ascending", "init": "+0", "accumulator": _r("binary32")}
            if op["op"] in ("linear", "matmul"):
                s["product"] = _r("binary32")
            op["sum"] = s
        if "bias" in op:
            op["bias"] = _r("binary32")
            op["bias_rule"] = "y = R32(acc + b)"
    return m


# --------------------------------------------------------------------------- tensors and checks


def tensors_doc(tensors: Dict[str, Any]) -> Dict[str, Any]:
    """Named float32 tensors as a ``truestar.rounding_model.tensors`` document (bit exact hex)."""
    import torch
    out = {}
    for name, t in tensors.items():
        t = t.detach().to("cpu").contiguous()
        if t.dtype != torch.float32:
            raise RoundingModelError(f"tensor {name!r} is {t.dtype}: version 1 stores float32 tensors")
        bits = t.reshape(-1).view(torch.int32).numpy().astype(">u4").tobytes().hex()
        out[name] = {"shape": list(t.shape), "format": "binary32", "bits": bits}
    return {"schema": E.TENSORS_SCHEMA, "version": E.VERSION, "tensors": out}


def weights_doc(prog) -> Dict[str, Any]:
    """The program's weights as a tensors document."""
    return tensors_doc({p.name: prog.param_data[p.name] for p in prog.params})


def inputs_doc(prog, inputs: Sequence) -> Dict[str, Any]:
    """Inputs named as the program names them, as a tensors document."""
    return tensors_doc({v.name: x for v, x in zip(prog.inputs, inputs)})


def evaluate_torch(model: Dict[str, Any], weights: Dict[str, Any], inputs: Dict[str, Any], functions=None):
    """Evaluate a model from its documents and return the outputs as float32 torch tensors."""
    import numpy as np
    import torch
    ts = E.load_tensors(weights)
    ts.update(E.load_tensors(inputs))
    outs = E.evaluate(model, ts, functions)
    res = {}
    for k, t in outs.items():
        a = np.frombuffer(bytes.fromhex(E.encode_bits(t.data, "binary32")), dtype=">u4").astype(np.uint32)
        res[k] = torch.from_numpy(a.view(np.int32).copy()).view(torch.float32).reshape(t.shape)
    return res


def bit_differences(a, b) -> int:
    """Number of elements whose float32 bits differ."""
    import torch
    a = a.detach().contiguous().view(torch.int32)
    b = b.detach().contiguous().view(torch.int32)
    return int((a != b).sum())


def verify_export(model, weights, inputs, outputs: Sequence, functions=None) -> Dict[str, Any]:
    """Evaluate the exported model independently on ``inputs`` and compare its bits with the compiled
    program's ``outputs``. Returns {output name: differing elements}; raises TS1961 on any."""
    got = evaluate_torch(model, weights, inputs, functions)
    diff = {}
    for spec, want in zip(model["outputs"], outputs):
        diff[spec["name"]] = bit_differences(got[spec["name"]], want)
    if any(diff.values()):
        raise RoundingModelMismatch(f"TS1961: the exported rounding model's independent evaluation differs "
                                    f"from the compiled program's bits: {diff}")
    return diff
