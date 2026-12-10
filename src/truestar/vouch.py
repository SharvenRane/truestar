"""``truestar vouch``: a CPU self check of this install in 20 to 40 seconds, one JSON verdict (docs/VOUCH.md).

Three steps, each built on what ``truestar selftest`` already proves:

1. ``native``: compile one native function (the selftest case ``arith``: add, sub, mul, div and sqrt
   fused) for the CPU, run it twice, check it against the float64 reference and the bits shipped with
   this version.
2. ``model``: import a small torch model (Linear 24 to 32, ReLU, Linear 32 to 8, weights and inputs built
   from integers), compile it for the CPU in float32, and require a verified first call and a result
   within 1e-5 of the float64 run of the same model.
3. ``certify``: run the compiled model twice more and certify that both runs gave the same bits
   (``truestar.manifest.certify``), and record the kernel set ID of this install.

The verdict (schema ``truestar.vouch/1``) is ``pass`` only when every step passed; a failed step carries
its own code and, for a raised error, the agent error contract v2 object (docs/ERROR_CONTRACT.md).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from typing import Any, Callable, Dict, List, Optional

SCHEMA = "truestar.vouch/1"
MODEL_BOUND = 1e-5          # |compiled - float64| / max(1, |float64|), the selftest measure
STEPS = ("native", "model", "certify")


def _tiny_model():
    """The small model and its input: every weight and input is k / 2**10 with integer k, so they have the
    same bits on every machine and torch version."""
    import torch

    from .selftest.cases import values

    model = torch.nn.Sequential(torch.nn.Linear(24, 32), torch.nn.ReLU(), torch.nn.Linear(32, 8)).eval()
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            p.copy_(values(tuple(p.shape), 101 + i, scale_bits=10, span=1 << 9))
    return model, values((4, 24), 201, scale_bits=8, span=1 << 9)


def _rel_err(got, want) -> float:
    g, w = got.detach().double(), want.detach().double()
    if g.shape != w.shape or not bool(g.isfinite().all()):
        return float("inf")
    return float(((g - w).abs() / w.abs().clamp(min=1.0)).max())


def _step(name: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """Run one step; an exception is a failed step with its error contract object."""
    t0 = time.perf_counter()
    try:
        rec = fn()
    except Exception as e:  # noqa: BLE001 - any refusal or crash fails this step, named
        from .errcontract import error_dict
        err = error_dict(e, default_code="TS2441")
        rec = {"status": "fail", "code": err["code"], "detail": f"{type(e).__name__}: {err['message']}"[:600],
               "error": err}
    rec = {"name": name, **rec, "seconds": round(time.perf_counter() - t0, 3)}
    return rec


def _native() -> Dict[str, Any]:
    from .selftest import run as run_selftest

    doc = run_selftest(device="cpu", cases=["arith"])
    case = doc["cases"][0]
    ok = doc["verdict"] == "pass"
    return {"status": "pass" if ok else "fail", "code": case["code"], "case": case["name"],
            "verified": case.get("verified"), "max_rel_err": case.get("max_rel_err"),
            "sha256": case.get("sha256"), "expected_sha256": case.get("expected_sha256"),
            "detail": case.get("error") or case.get("detail") or ""}


def run(budget_seconds: float = 40.0) -> Dict[str, Any]:
    """Run the three steps on the CPU and return the verdict.

    Args:
        budget_seconds: the time the check is meant to take; a slower run still gives its verdict and
            says ``over_budget`` (a cold compile cache on a loaded machine), default 40.
    Returns:
        a dict: "schema", "truestar", "device", "verdict" ("pass" or "fail"), "code" (TS2440 or TS2441),
        "failed_step" (None or a step name), "seconds", "over_budget", "steps" (one dict per step:
        name, status, code, seconds and what it measured), "digest" (the certified output sha256, or
        None), "environment" (python, platform, torch, numba).
    Example:
        from truestar import vouch

        doc = vouch.run()
        assert doc["verdict"] in ("pass", "fail") and [s["name"] for s in doc["steps"]] == list(vouch.STEPS)
    """
    import truestar

    t0 = time.perf_counter()
    state: Dict[str, Any] = {}
    steps: List[Dict[str, Any]] = [_step("native", _native)]

    def model_step() -> Dict[str, Any]:
        import torch

        from . import ir
        from .compiler.executor import compile_program

        model, x = _tiny_model()
        prog = ir.import_module(model, (x,), name="vouch_mlp")
        cp = compile_program(prog, "cpu", "float32", deterministic=True)
        out = cp([x])
        out = out[0] if isinstance(out, (list, tuple)) else out
        with torch.no_grad():
            want = model.double()(x.double())
        err = _rel_err(out, want)
        verified = bool(getattr(cp, "verified", False))
        state.update(cp=cp, x=x)
        ok = verified and err <= MODEL_BOUND
        detail = "" if ok else ("the first call was not verified against float64" if not verified else
                                f"{err:.3g} from the float64 run, bound {MODEL_BOUND:g}")
        return {"status": "pass" if ok else "fail", "code": "TS2100" if ok else "TS2102",
                "layers": "Linear(24, 32), ReLU, Linear(32, 8)", "verified": verified,
                "max_error": getattr(cp, "max_error", None), "max_rel_err": err if err != float("inf") else None,
                "bound": MODEL_BOUND, "detail": detail}

    def certify_step() -> Dict[str, Any]:
        from .manifest import certify

        if "cp" not in state:
            return {"status": "fail", "code": "TS2441", "detail": "the model step did not compile a program"}
        cp, x = state["cp"], state["x"]
        cert = certify(lambda: cp([x]), runs=2, label="vouch_mlp")
        ok = bool(cert["bit_equal"])
        state["digest"] = cert["digest"]
        return {"status": "pass" if ok else "fail", "code": "TS2100" if ok else "TS1990", "runs": len(cert["runs"]),
                "bit_equal": ok, "digest": cert["digest"], "first_difference": cert["first_difference"],
                "kernelset_id": ((cert.get("manifest") or {}).get("kernelset") or {}).get("id"),
                "detail": "" if ok else "the two runs gave different bits"}

    steps.append(_step("model", model_step))
    steps.append(_step("certify", certify_step))
    failed = next((s["name"] for s in steps if s["status"] != "pass"), None)
    seconds = round(time.perf_counter() - t0, 3)
    env: Dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(terse=True)}
    try:
        import torch
        env["torch"] = torch.__version__
    except ImportError:  # pragma: no cover - torch is a dependency
        env["torch"] = None
    try:
        import numba
        env["numba"] = numba.__version__
    except ImportError:
        env["numba"] = None
    return {"schema": SCHEMA, "truestar": truestar.__version__, "device": "cpu",
            "verdict": "pass" if failed is None else "fail", "code": "TS2440" if failed is None else "TS2441",
            "failed_step": failed, "seconds": seconds, "budget_seconds": budget_seconds,
            "over_budget": seconds > budget_seconds, "steps": steps, "digest": state.get("digest"),
            "environment": env}


# --------------------------------------------------------------------------- command line


def add_parser(sub) -> None:
    """Register ``truestar vouch`` on the CLI subparsers ``sub``.

    Args:
        sub: the argparse subparsers object.
    """
    p = sub.add_parser("vouch", help="CPU self check of this install in 20 to 40 s: one native function, one small "
                                     "model against float64, two runs with the same bits; one JSON verdict "
                                     "(docs/VOUCH.md)")
    p.add_argument("-o", "--output", metavar="PATH", help="also write the verdict here")
    p.add_argument("--budget", type=float, default=40.0, metavar="SECONDS",
                   help="the time the check is meant to take (default 40); slower runs say over_budget")


def run_cli(a) -> int:
    """Run ``truestar vouch``: print one JSON verdict on stdout.

    Args:
        a: the parsed arguments.
    Returns:
        the exit code: 0 pass, 1 a step failed.
    """
    from .errcontract import _json_value

    doc = run(budget_seconds=a.budget)
    text = json.dumps(_json_value(doc), indent=1, allow_nan=False)   # strict JSON: no NaN or Infinity
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.stdout.write(text + "\n")
    return 0 if doc["verdict"] == "pass" else 1


__all__ = ["run", "SCHEMA", "STEPS", "MODEL_BOUND"]
