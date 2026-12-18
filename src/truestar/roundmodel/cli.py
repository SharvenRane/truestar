"""`truestar roundmodel model.py -o model.rounding.json`: export the rounding model of a model compiled
for the CPU executor, checked bit for bit by the independent evaluator before anything is written.

The model file is the one `truestar check` takes (get_model, get_inputs; get_kwargs is refused).
Writes three files: the rounding model, the weights and the example inputs (``-o mlp.rounding.json``
also writes ``mlp.weights.json`` and ``mlp.inputs.json``), all JSON with bit exact hex values. Exit codes: 0 written and
verified, 1 the independent evaluation differs from the compiled bits (TS1961, nothing written),
2 usage error or an op without a published rounding model (TS1960, nothing written).
Docs: docs/ROUNDING_MODEL.md.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from ..outflags import add_json_out as _add_json_out

EXIT_OK, EXIT_FINDING, EXIT_USAGE = 0, 1, 2


def add_parser(sub) -> None:
    """Add `truestar roundmodel` to the `truestar` parser (no torch import here).

    Args:
        sub: the subparsers object of the `truestar` parser.
    """
    r = sub.add_parser("roundmodel", help="export where a CPU compiled model rounds (exact products, "
                                          "accumulation order and format, named rounding points) for a "
                                          "verifier, checked bit for bit by an independent evaluator")
    r.add_argument("model", help="python file defining get_model() and get_inputs()")
    r.add_argument("-o", "--out", required=True, help="rounding model JSON to write")
    _add_json_out(r, help="also write the agent JSON here")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="agent: one JSON document on stdout (docs/AGENT_INTERFACE.md); text: plain lines")


def _paths(out: str):
    """(model, weights, inputs) paths: mlp.rounding.json gives mlp.weights.json and mlp.inputs.json."""
    stem = out
    for ext in (".rounding.json", ".json"):
        if stem.endswith(ext):
            stem = stem[:-len(ext)]
            break
    return out, stem + ".weights.json", stem + ".inputs.json"


def _evaluator_path() -> str:
    from . import evaluate
    return os.path.abspath(evaluate.__file__)


def _export(path: str):
    """(model doc, weights doc, inputs doc, outputs, per output differences), or (status, exit code,
    (code, message)) when it cannot export."""
    from ..cli import ModelFileError, _load
    try:
        model, inputs, kwargs = _load(path)
    except ModelFileError as exc:
        return "error", EXIT_USAGE, ("TS020", str(exc))
    if kwargs:
        return "error", EXIT_USAGE, ("TS021", "truestar roundmodel takes positional tensor inputs only; "
                                              "get_kwargs() is not supported")
    import torch

    from .. import ir
    from ..compiler import compile_program
    from .export import (RoundingModelError, RoundingModelMismatch, export_compiled, inputs_doc,
                         verify_export, weights_doc)

    xs = list(inputs) if isinstance(inputs, (tuple, list)) else [inputs]
    if not all(isinstance(x, torch.Tensor) and x.dtype == torch.float32 for x in xs):
        return "error", EXIT_USAGE, ("TS1960", "version 1 exports float32 programs: every input must be a "
                                               "float32 tensor")
    model = model.eval().float()
    try:
        prog = ir.import_module(model, tuple(xs))
        cp = compile_program(prog, "cpu", "float32")
        mdoc = export_compiled(cp)
        outs = cp(xs)
        wdoc, idoc = weights_doc(prog), inputs_doc(prog, xs)
        diff = verify_export(mdoc, wdoc, idoc, outs)
    except RoundingModelError as exc:
        return "error", EXIT_USAGE, ("TS1960", str(exc).replace("TS1960: ", "", 1))
    except RoundingModelMismatch as exc:
        return "finding", EXIT_FINDING, ("TS1961", str(exc).replace("TS1961: ", "", 1))
    except Exception as exc:  # import or compile errors name the op and line themselves
        return "error", EXIT_USAGE, ("TS021", f"{type(exc).__name__}: {exc}")
    return mdoc, wdoc, idoc, outs, diff


def run(a) -> int:
    """Run `truestar roundmodel` from parsed arguments; returns the exit code.

    Args:
        a: the parsed arguments (model, out, json_path, format).
    """
    from ..agent import _envelope, dumps
    from ..codes import Issue

    agent = a.format == "agent"
    paths = _paths(a.out)
    doc = _envelope("error", EXIT_USAGE)
    doc.update(command="roundmodel",
               model={"name": os.path.splitext(os.path.basename(a.model))[0],
                      "file": os.path.abspath(a.model), "dtype": "float32"},
               codes=[], issues=[], files=None, rounding_model=None, next_actions=[])

    def finish(status: str, code: int, issue=None, extra=None) -> int:
        doc["status"], doc["exit_code"] = status, code
        if issue:
            doc["codes"] = [issue[0]]
            doc["issues"] = [Issue(issue[0], issue[1]).as_dict()]
        if extra:
            doc.update(extra)
        if agent:
            print(dumps(doc))
        elif issue:
            print(f"error [{issue[0]}]: {issue[1]}", file=sys.stderr)
        else:
            rm = doc["rounding_model"]
            print(f"rounding model written: {paths[0]} ({rm['ops']} ops, schema {rm['schema']} "
                  f"version {rm['version']}); weights {paths[1]}, inputs {paths[2]}")
            print(f"independent evaluation equals the compiled CPU bits on the inputs: "
                  f"{rm['verified_elements']} output elements")
            print(f"evaluate it yourself: {doc['next_actions'][0]['command']}")
        if a.json_path:
            with open(a.json_path, "w", encoding="utf-8") as fh:
                fh.write(dumps(doc))
        return code

    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    with quiet:
        res = _export(a.model)
    if len(res) == 3 and isinstance(res[0], str):
        return finish(*res[:2], res[2])
    mdoc, wdoc, idoc, outs, diff = res
    for p, d in zip(paths, (mdoc, wdoc, idoc)):
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1 if d is mdoc else None)
    q = lambda p: f'"{os.path.abspath(p)}"'  # noqa: E731
    cmd = f"python -I {q(_evaluator_path())} {q(paths[0])} {q(paths[1])} {q(paths[2])}"
    extra = {"files": {"rounding_model": os.path.abspath(paths[0]), "weights": os.path.abspath(paths[1]),
                       "inputs": os.path.abspath(paths[2])},
             "rounding_model": {"schema": mdoc["schema"], "version": mdoc["version"], "ops": len(mdoc["ops"]),
                                "target": mdoc["target"], "verified_outputs": sorted(diff),
                                "verified_elements": int(sum(o.numel() for o in outs))},
             "next_actions": [{"kind": "evaluate_independently",
                               "description": "Run the standard library evaluator on the three files; it prints "
                                              "the output bits as JSON.",
                               "command": cmd}]}
    return finish("ok", EXIT_OK, None, extra)
