"""`truestar bounds export|certify|slopes`: the command line side of truestar.bounds
(docs/VERIFIER_BOUNDS.md).

* ``export model.py -o model.rounding.json``: compile the model for the CPU, write its rounding model,
  re-execute it from the written file with NumPy and compare with the compiled bits. Exit 0 written
  and replayed (bit equal for an "exact" model), 1 a finding (a rule check differs, or the replay of
  an exact model differs: TS2144), 2 usage error (TS020, TS021, TS2143).
* ``certify model.py --eps 0,1e-3``: interval certification of a Linear and ReLU network at each input
  row of ``get_inputs()``, with Truestar's exact model and the generic float32 model, and a check of
  the compiled outputs on corners and random points of every box. Exit 0 every sampled output is
  inside its exact interval, 1 one is not (TS2145), 2 usage error (TS2146 for another network).
* ``slopes``: the slope tests of the bounded tier claims. Exit 0 every fitted slope is within its
  claimed exponent, 1 one exceeds it (TS2147).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional
from ..outflags import add_json_out as _add_json_out

EXIT_USAGE = 2


def add_parser(sub) -> None:
    """Register ``truestar bounds`` and its subcommands.

    Args:
        sub: the subparsers object of the ``truestar`` parser.
    """
    b = sub.add_parser("bounds", help="the per op rounding model a verifier can use: export it, certify a ReLU "
                                      "network with it, slope test the bounded tiers (docs/VERIFIER_BOUNDS.md)")
    bs = b.add_subparsers(dest="bounds_cmd", required=True)
    e = bs.add_parser("export", help="write the rounding model of the model compiled for the CPU")
    e.add_argument("model", help="python file defining get_model() and get_inputs()")
    e.add_argument("-o", "--output", required=True, help="the JSON file to write (model.rounding.json)")
    e.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"),
                   help="the dtype the model is compiled and exported in")
    e.add_argument("--policy-invariant", action="store_true",
                   help="compile with order free row sums (SEM-OSUM-1)")
    e.add_argument("--no-params", action="store_true", help="list constants by hash instead of embedding them")
    e.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    c = bs.add_parser("certify", help="interval certification of a Linear and ReLU network, exact rounding model "
                                      "against the generic float32 model")
    c.add_argument("model", help="python file defining get_model() and get_inputs() (the centres, one per row)")
    c.add_argument("--eps", default="0,1e-4,1e-3,1e-2", help="comma separated radii for the widths (default "
                                                              "0,1e-4,1e-3,1e-2)")
    c.add_argument("--samples", type=int, default=256, help="random points per centre and radius (corners on top)")
    _add_json_out(c, help="also write the JSON here")
    c.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    s = bs.add_parser("slopes", help="sweep K for every bounded tier claim and fit the log log slope")
    s.add_argument("--claims", default=None, help="comma separated claim names (default all)")
    s.add_argument("--trials", type=int, default=6, help="trials per K (the largest error is kept)")
    s.add_argument("--no-round-once", action="store_true", help="skip the round once claims (they need mpmath)")
    _add_json_out(s, help="also write the JSON here")
    s.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def _envelope(sub: str, status: str, code: int) -> Dict[str, Any]:
    from .. import __version__
    from ..agent import SCHEMA_VERSION, _torch_version
    return {"schema_version": SCHEMA_VERSION, "tool": "truestar", "command": f"bounds {sub}",
            "truestar_version": __version__, "torch_version": _torch_version(), "status": status,
            "exit_code": code}


def _issue(code: str, message: str) -> Dict[str, Any]:
    from ..codes import Issue
    return Issue(code, message).as_dict()


def _fail(a, code: str, msg: str) -> int:
    from ..agent import dumps, error_to_agent
    if a.format == "agent":
        doc = error_to_agent(code, msg, getattr(a, "model", None))
        doc["command"] = f"bounds {a.bounds_cmd}"
        print(dumps(doc))
    else:
        print(f"error [{code}]: {msg}", file=sys.stderr)
    return EXIT_USAGE


def _load(a):
    from ..cli import ModelFileError, _load as load
    try:
        model, inputs, kwargs = load(a.model)
    except ModelFileError as exc:
        return None, ("TS020", str(exc))
    if kwargs:
        return None, ("TS021", f"truestar bounds {a.bounds_cmd} takes positional tensor inputs only; get_kwargs() "
                               "is not supported")
    import torch
    args = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    return (model, args), None


def run(a) -> int:
    """Run a ``truestar bounds`` subcommand.

    Args:
        a: the parsed arguments.

    Returns:
        The exit code.
    """
    quiet = contextlib.redirect_stdout(sys.stderr) if a.format == "agent" else contextlib.nullcontext()
    with quiet:
        if a.bounds_cmd == "export":
            out = _export(a)
        elif a.bounds_cmd == "certify":
            out = _certify(a)
        else:
            out = _slopes(a)
    if len(out) == 2:      # (code, message): a usage error
        return _fail(a, *out)
    doc, text, code = out
    from ..agent import dumps
    if a.format == "agent":
        print(dumps(doc))
    else:
        print(text)
    if getattr(a, "json_path", None):
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=2, allow_nan=False))
    return code


def _stored(o) -> str:
    f = o["formula"]
    for r in o["store"]["rounds"]:
        f = f"rnd{ {'float32': 32, 'float16': 16, 'bfloat16': 'bf16'}.get(r, r) }({f})"
    return f"{o['name']} = {f}"


def _export(a):
    import numpy as np

    from .emulate import emulate
    from .rounding import BoundsError, rounding_model
    loaded, err = _load(a)
    if err:
        return err
    model, args = loaded
    try:
        doc, cp = rounding_model(model, args, a.dtype, policy_invariant=a.policy_invariant, params=not a.no_params)
    except BoundsError as e:
        return ("TS2143", str(e).split("] ", 1)[-1])
    except Exception as e:     # an import or compile refusal names its own code and line
        return ("TS021", f"{type(e).__name__}: {e}")
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    with open(a.output, "r", encoding="utf-8") as f:
        reread = json.load(f)
    tally = {"consistent": 0, "differs": 0, "not_checked": 0}
    differs = []
    for st in doc["steps"]:
        for o in st["ops"]:
            for c in o["rule_checks"]:
                tally[c["verdict"]] += 1
                if c["verdict"] == "differs":
                    differs.append({"step": st["index"], "op": o["op"], "rule": c["rule"], "reason": c["reason"]})
    replay: Dict[str, Any] = {"ran": False}
    issues = []
    codes = []
    if doc["emulation"] != "partial" and not a.no_params:
        import torch
        outs = cp(list(args))
        got = emulate(reread, [t.detach().to(torch.float64).numpy() if t.dtype.is_floating_point else t.numpy()
                               for t in args])
        n_eq, n_all, worst = 0, 0, 0
        for y, e in zip(outs, got):
            yv = y.detach().float().numpy() if y.dtype.is_floating_point else y.numpy()
            if yv.dtype == np.float32:
                yb, eb = yv.view(np.int32).astype(np.int64), np.asarray(e, dtype=np.float32).view(np.int32)
                fin = np.isfinite(yv) & np.isfinite(e)
                d = np.abs(yb - eb)[fin]
                n_eq += int((d == 0).sum()) + int((~fin & (np.isnan(yv) == np.isnan(e))).sum())
                n_all += int(yv.size)
                worst = max(worst, int(d.max()) if d.size else 0)
        replay = {"ran": True, "elements": n_all, "bit_equal": n_eq, "max_ulps": worst}
        if doc["emulation"] == "exact" and n_eq != n_all:
            codes.append("TS2144")
            issues.append(_issue("TS2144", f"the NumPy replay of the exported model differs from the compiled bits "
                                           f"in {n_all - n_eq} of {n_all} elements (up to {worst} ulps)"))
    for d in differs:
        codes.append("TS2144")
        issues.append(_issue("TS2144", f"step {d['step']} {d['op']}: the derived model differs from {d['rule']}: "
                                       f"{d['reason']}"))
    code = 1 if issues else 0
    steps = [{"index": st["index"], "kind": st["kind"], "ops": [o["op"] for o in st["ops"]],
              "rules": sorted({r for o in st["ops"] for r in o["rules"]}),
              "formula": [_stored(o) for o in st.get("outputs", [])], "emulation": st["emulation"]}
             for st in doc["steps"]]
    agent = _envelope("export", "finding" if code else "ok", code)
    agent.update({"model": {"file": os.path.abspath(a.model), "dtype": a.dtype}, "output": os.path.abspath(a.output),
                  "schema": doc["schema"], "model_schema_version": doc["schema_version"],
                  "emulation": doc["emulation"], "rule_checks": tally, "replay": replay, "steps": steps,
                  "codes": sorted(set(codes)), "issues": issues,
                  "next_actions": ([{"kind": "report_bug", "description": "The exported model does not reproduce the "
                                     "compiled bits or contradicts a SEMANTICS.md rule: a Truestar bug; attach the JSON.",
                                     "command": None}] if code else [])})
    lines = [f"rounding model of {doc['program']} on cpu ({a.dtype}) written to {a.output}",
             f"  schema {doc['schema']} {doc['schema_version']}, {len(doc['steps'])} steps, emulation {doc['emulation']}",
             f"  rule checks: {tally['consistent']} consistent, {tally['differs']} differ, "
             f"{tally['not_checked']} not checked"]
    for st in steps:
        for f_ in st["formula"]:
            lines.append(f"  step {st['index']} {' + '.join(st['ops'])} [{', '.join(st['rules'])}]: {f_}")
        if not st["formula"]:
            lines.append(f"  step {st['index']} {st['kind']} {' + '.join(st['ops'])} [{', '.join(st['rules'])}]")
    if replay["ran"]:
        lines.append(f"  replay from the file (NumPy): {replay['bit_equal']} of {replay['elements']} elements bit equal "
                     f"to the compiled run (max {replay['max_ulps']} ulps)")
    for i in issues:
        lines.append(f"  {i['code']}: {i['message']}")
    return agent, "\n".join(lines), code


def _certify(a):
    import numpy as np
    import torch

    from .rounding import BoundsError, float64_contract, rounding_model
    from .verifier import certify
    loaded, err = _load(a)
    if err:
        return err
    model, args = loaded
    try:
        eps = [float(x) for x in a.eps.split(",") if x.strip()]
    except ValueError:
        return ("TS021", f"--eps takes comma separated numbers, got {a.eps!r}")
    if not eps or any(e < 0 or not math.isfinite(e) for e in eps):
        return ("TS021", "--eps needs one or more finite radii >= 0")
    if len(args) != 1 or args[0].dim() != 2:
        return ("TS2146", "certify takes one input tensor [centres, features]")
    x = args[0].detach().to(torch.float32)
    try:
        doc, cp = rounding_model(model, (x,), "float32")
    except BoundsError as e:
        return (e.code, str(e).split("] ", 1)[-1])
    except Exception as e:
        return ("TS021", f"{type(e).__name__}: {e}")
    B = x.shape[0]

    def run_compiled(pts):
        out = []
        for i in range(0, len(pts), B):
            n = min(B, len(pts) - i)
            chunk = np.zeros((B, pts.shape[1]), np.float32)
            chunk[:n] = pts[i:i + n]
            with float64_contract():
                out.append(cp([torch.from_numpy(chunk)])[0].numpy()[:n])
        return np.concatenate(out)

    try:
        res = certify(doc, x.numpy(), eps=eps, run=run_compiled, n_random=a.samples)
    except BoundsError as e:
        return (e.code, str(e).split("] ", 1)[-1])
    code = 1 if res.outside else 0
    issues = [] if not res.outside else [_issue("TS2145", f"{res.outside} of {res.samples} compiled outputs lie "
                                                          f"outside the exact model's interval (up to {res.worst:.3g} "
                                                          "ulps)")]
    agent = _envelope("certify", "finding" if code else "ok", code)
    agent.update({"model": {"file": os.path.abspath(a.model)}, **res.as_dict(),
                  "codes": ["TS2145"] if code else [], "issues": issues, "next_actions": []})
    lines = [f"certify {os.path.basename(a.model)}: {B} centres, Linear and ReLU layers from the rounding model",
             f"  at eps 0 the exact model pins {res.bit_exact_at_0 * 100:.1f}% of the outputs to one float32 value",
             "  centre class  radius exact     radius generic   gain"]
    for r in res.rows:
        gain = "-" if r["radius_gain"] is None else f"{r['radius_gain']:.2e}"
        lines.append(f"  {r['centre']:6d} {r['class']:5d}  {r['radius_exact']:.9e}  {r['radius_generic']:.9e}  {gain}")
    for e in eps:
        k = repr(float(e))
        ex = np.mean([r["widths"][k]["exact_mean"] for r in res.rows])
        ge = np.mean([r["widths"][k]["generic_mean"] for r in res.rows])
        lines.append(f"  eps {e:g}: mean output interval width exact {ex:.6g}, generic {ge:.6g}"
                     + (f" ({ge / ex:.4f}x)" if ex > 0 else ""))
    if res.boundary:
        lines.append(f"  near the decision boundary between centres {res.boundary[0]['between'][0]} and "
                     f"{res.boundary[0]['between'][1]}:")
        lines.append("  offset   radius exact     radius generic")
        for r in res.boundary:
            lines.append(f"  {r['offset']:.0e}  {r['radius_exact']:.9e}  {r['radius_generic']:.9e}"
                         + ("  (exact certifies, generic does not)" if r["certified_exact"] and not r["certified_generic"]
                            else ""))
    lines.append(f"  compiled outputs on corners and random points: {res.samples - res.outside} of {res.samples} "
                 "inside the exact intervals")
    for i in issues:
        lines.append(f"  {i['code']}: {i['message']}")
    return agent, "\n".join(lines), code


def _slopes(a):
    from .slope import run_all
    names = [n.strip() for n in a.claims.split(",")] if a.claims else None
    try:
        res = run_all(trials=a.trials, include_round_once=not a.no_round_once, names=names)
    except ImportError as e:
        return ("TS022", f"{e}")
    if names and not res:
        return ("TS021", f"no claim named {names}; run `truestar bounds slopes --format agent` for the list")
    bad = [r for r in res if not r.within]
    code = 1 if bad else 0
    issues = [_issue("TS2147", f"{r.claim} on {r.kind} inputs: fitted slope {r.slope:.3f} over the claimed exponent "
                               f"{r.exponent}" + (f", over the bound at K = {r.over_bound}" if r.over_bound else "")
                               + (f" (the claim assumes {r.premise})" if r.premise else "")) for r in bad]
    agent = _envelope("slopes", "finding" if code else "ok", code)
    agent.update({"results": [r.as_dict() for r in res], "codes": ["TS2147"] if code else [], "issues": issues,
                  "next_actions": []})
    lines = ["claim                        inputs       slope  claimed  within  over the bound at K"]
    for r in res:
        lines.append(f"{r.claim:28s} {r.kind:12s} {r.slope:6.3f}  {r.exponent:6.2f}  {'yes' if r.within else 'NO ':6s}  "
                     f"{r.over_bound if r.over_bound else '-'}")
    for i in issues:
        lines.append(f"{i['code']}: {i['message']}")
    return agent, "\n".join(lines), code
