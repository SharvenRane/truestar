"""The qualification kit record: ``truestar selftest --kit DIR`` (docs/QUALIFICATION.md).

The kit joins three things into one sealed record, ``DIR/kit.json`` (schema ``truestar.qualkit/1``):

* the tool operational requirements shipped with this version (``requirements.json``): each claim
  with its rules, test ids, selftest cases, the devices it is made for (``scope``) and the devices
  it is owed on (``owed``, with the reason);
* a selftest record of this stack (run now, or an earlier sealed record given with ``--selftest``);
* with ``--tests ROOT`` (a source checkout of the same version), the result of every listed test,
  run once through pytest.

Each requirement gets one status on the record's device: ``met`` (in scope, every listed test
passed and every listed selftest case passed), ``failed`` (a check failed, or a listed test does not
exist: TS2200, TS2203), ``not_run`` (no checkout given, or a test was skipped: TS2202) or ``owed``
(not claimed on this device in this version, with the reason: TS2201). The kit verdict is
``all_met``, ``incomplete`` or ``failed``. ``DIR/requirements.md`` is the traceability table a
reviewer reads. The record binds to the Truestar version and the stack; nothing carries over to
another version.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REQUIREMENTS_PATH = Path(__file__).with_name("requirements.json")
KIT_SCHEMA = "truestar.qualkit/1"


def load_requirements(path: Optional[Path] = None) -> Dict[str, Any]:
    """The requirements document shipped with this version (or the one at ``path``)."""
    with open(path or REQUIREMENTS_PATH, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != "truestar.requirements/1" or not isinstance(doc.get("requirements"), list):
        raise ValueError(f"[TS2205] {path or REQUIREMENTS_PATH} is not a truestar.requirements/1 document")
    seen = set()
    for r in doc["requirements"]:
        for k in ("id", "claim", "tests", "selftest", "scope", "owed"):
            if k not in r:
                raise ValueError(f"[TS2205] requirement {r.get('id', '?')} has no {k!r}")
        if r["id"] in seen:
            raise ValueError(f"[TS2205] requirement {r['id']} is listed twice")
        seen.add(r["id"])
    return doc


def _split(test_id: str):
    path, _, func = test_id.partition("::")
    return path, (func.split("[")[0] or None)


def missing_tests(root: str, requirements: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """Every listed test id that does not exist in the checkout at ``root`` (read, not run).

    A folder must exist and hold test files; a file must exist; ``file::function`` must name a
    module level ``test_`` function (or a method of a ``Test`` class) of that file.

    Args:
        root: the source checkout.
        requirements: the requirements document (default: the shipped one).

    Returns:
        One ``{"requirement", "test", "why"}`` per missing id.
    """
    req = requirements or load_requirements()
    out: List[Dict[str, str]] = []
    cache: Dict[str, Optional[set]] = {}
    for r in req["requirements"]:
        for t in r["tests"]:
            path, func = _split(t)
            p = os.path.join(root, *path.split("/"))
            why = None
            if func is None:
                if os.path.isdir(p):
                    if not any(n.startswith("test_") and n.endswith(".py") for _, _, fs in os.walk(p) for n in fs):
                        why = "the folder holds no test file"
                elif not os.path.isfile(p):
                    why = "no such file or folder"
            else:
                if p not in cache:
                    try:
                        tree = ast.parse(Path(p).read_text(encoding="utf-8"))
                        names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
                        for c in tree.body:
                            if isinstance(c, ast.ClassDef):
                                names |= {f"{c.name}::{n.name}" for n in c.body if isinstance(n, ast.FunctionDef)}
                        cache[p] = names
                    except (OSError, SyntaxError):
                        cache[p] = None
                if cache[p] is None:
                    why = "the file cannot be read"
                elif func not in cache[p]:
                    why = f"the file has no function {func}"
            if why:
                out.append({"requirement": r["id"], "test": t, "why": why})
    return out


def _junit_results(xml_path: str) -> List[Dict[str, str]]:
    """(file, function, outcome) of every test case in a pytest junit XML file."""
    rows = []
    for tc in ET.parse(xml_path).getroot().iter("testcase"):
        cls, name = tc.get("classname", ""), tc.get("name", "")
        parts = cls.split(".")
        # a method of a test class: classname ends with the class name
        if parts and parts[-1][:1].isupper():
            func = parts[-1] + "::" + name.split("[")[0]
            parts = parts[:-1]
        else:
            func = name.split("[")[0]
        outcome = "passed"
        if tc.find("failure") is not None or tc.find("error") is not None:
            outcome = "failed"
        elif tc.find("skipped") is not None:
            outcome = "skipped"
        rows.append({"file": "/".join(parts) + ".py", "function": func, "outcome": outcome})
    return rows


def _outcome(test_id: str, rows: List[Dict[str, str]]) -> Dict[str, Any]:
    path, func = _split(test_id)
    if func is None and not path.endswith(".py"):
        hit = [r for r in rows if r["file"].startswith(path.rstrip("/") + "/")]
    elif func is None:
        hit = [r for r in rows if r["file"] == path]
    else:
        hit = [r for r in rows if r["file"] == path and r["function"] == func]
    n = {k: sum(1 for r in hit if r["outcome"] == k) for k in ("passed", "failed", "skipped")}
    if not hit:
        status = "missing"
    elif n["failed"]:
        status = "failed"
    elif n["passed"]:
        status = "passed"
    else:
        status = "skipped"
    return {"status": status, **n}


def run_tests(root: str, test_ids: Sequence[str], python: Optional[str] = None,
              extra_args: Sequence[str] = ()) -> Dict[str, Dict[str, Any]]:
    """Run the listed tests once through pytest in ``root`` and return each id's outcome.

    Args:
        root: the source checkout.
        test_ids: the ids (folders, files, file::function).
        python: the interpreter (default: this one).
        extra_args: more pytest arguments.

    Returns:
        ``{test id: {"status": passed|failed|skipped|missing, "passed", "failed", "skipped"}}``.
    """
    uniq = sorted(set(test_ids))
    args = []
    for t in uniq:
        path, func = _split(t)
        args.append(path if func is None else f"{path}::{func}")
    with tempfile.TemporaryDirectory() as d:
        xml = os.path.join(d, "junit.xml")
        cmd = [python or sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}",
               *extra_args, *sorted(set(args))]
        subprocess.run(cmd, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rows = _junit_results(xml) if os.path.isfile(xml) else []
    return {t: _outcome(t, rows) for t in uniq}


def evaluate(requirements: Dict[str, Any], selftest_record: Dict[str, Any],
             tests: Optional[Dict[str, Dict[str, Any]]] = None,
             missing: Sequence[Dict[str, str]] = ()) -> List[Dict[str, Any]]:
    """The status of every requirement on the selftest record's device.

    Args:
        requirements: the requirements document.
        selftest_record: a selftest record (its device and case results are used).
        tests: test outcomes from :func:`run_tests`, or None when no checkout was given.
        missing: test ids that do not exist (:func:`missing_tests`).

    Returns:
        One row per requirement: id, claim, status, code, detail, tests, selftest.
    """
    device = selftest_record.get("device", "cpu")
    cases = {c["name"]: c for c in selftest_record.get("cases", [])}
    gone = {m["test"] for m in missing}
    rows = []
    for r in requirements["requirements"]:
        row: Dict[str, Any] = {"id": r["id"], "claim": r["claim"], "rules": r.get("rules", []),
                               "tests": {}, "selftest": {}}
        if device in r["owed"] or device not in r["scope"]:
            row.update(status="owed", code="TS2201",
                       detail=r["owed"].get(device, f"not claimed on {device} in this version"))
            rows.append(row)
            continue
        names = sorted(cases) if r["selftest"] == ["*"] else list(r["selftest"])
        bad, unrun = [], []
        for n in names:
            c = cases.get(n)
            row["selftest"][n] = None if c is None else c.get("status")
            if c is None:
                bad.append(f"selftest case {n} is not in the record")
            elif c.get("status") != "pass":
                bad.append(f"selftest case {n}: {c.get('code')}")
        for t in r["tests"]:
            if t in gone:
                row["tests"][t] = "missing"
                bad.append(f"{t} does not exist")
                continue
            o = (tests or {}).get(t)
            row["tests"][t] = "not_run" if o is None else o["status"]
            if o is None or o["status"] == "skipped":
                unrun.append(t)
            elif o["status"] != "passed":
                bad.append(f"{t} {o['status']}")
        if bad:
            code = "TS2203" if any("does not exist" in b for b in bad) else "TS2200"
            row.update(status="failed", code=code, detail="; ".join(bad))
        elif unrun:
            row.update(status="not_run", code="TS2202",
                       detail=f"{len(unrun)} of {len(r['tests'])} tests not run or skipped")
        else:
            row.update(status="met", code="TS2100", detail="every listed check passed")
        rows.append(row)
    return rows


def build(out_dir: str, selftest_record: Dict[str, Any], tests_root: Optional[str] = None,
          key: Optional[bytes] = None, requirements: Optional[Dict[str, Any]] = None,
          pytest_args: Sequence[str] = ()) -> Dict[str, Any]:
    """Write the kit to ``out_dir`` (kit.json, selftest.json, requirements.json, requirements.md).

    Args:
        out_dir: the kit directory (created).
        selftest_record: the selftest record of this stack (sealed; it is copied in).
        tests_root: a source checkout of the same version whose listed tests are run, or None.
        key: seal key (HMAC, or ``b"ed25519:" + hex``); None: digest only.
        requirements: the requirements document (default: the shipped one).
        pytest_args: more pytest arguments for the test run.

    Returns:
        The kit record (also written as kit.json).
    """
    import truestar
    from ..changepack.pack import _sign
    req = requirements or load_requirements()
    missing = missing_tests(tests_root, req) if tests_root else []
    tests = None
    if tests_root:
        device = selftest_record.get("device", "cpu")
        ids = [t for r in req["requirements"] if device in r["scope"] and device not in r["owed"]
               for t in r["tests"] if t not in {m["test"] for m in missing}]
        tests = run_tests(tests_root, ids, extra_args=pytest_args)
    rows = evaluate(req, selftest_record, tests, missing)
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    verdict = "failed" if counts.get("failed") else ("incomplete" if counts.get("not_run") else "all_met")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "selftest.json"), "w", encoding="utf-8") as f:
        json.dump(selftest_record, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "requirements.json"), "w", encoding="utf-8") as f:
        json.dump(req, f, indent=1)
        f.write("\n")
    body = {"schema": KIT_SCHEMA, "truestar": truestar.__version__, "device": selftest_record.get("device"),
            "dtype": selftest_record.get("dtype"), "environment": selftest_record.get("environment"),
            "selftest_verdict": selftest_record.get("verdict"), "selftest_seal": selftest_record.get("seal"),
            "tests_run": tests is not None, "requirements": rows, "counts": dict(sorted(counts.items())),
            "verdict": verdict, "version_scope": (f"Truestar {truestar.__version__} on the stack in 'environment' "
                                                   "only; a record of another version or stack proves nothing here"),
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    body["seal"] = _sign(body, key)
    with open(os.path.join(out_dir, "kit.json"), "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "requirements.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(body))
    return body


def to_markdown(kit: Dict[str, Any]) -> str:
    """The traceability table of a kit record."""
    lines = [f"# Qualification record: Truestar {kit['truestar']} on {kit['device']} ({kit['dtype']})", "",
             f"Verdict: **{kit['verdict']}** ({', '.join(f'{v} {k}' for k, v in kit['counts'].items())}). "
             f"Selftest: {kit['selftest_verdict']}. Tests run: {'yes' if kit['tests_run'] else 'no'}.", "",
             kit["version_scope"] + ".", "",
             "| id | claim | status | code | checks | detail |", "|---|---|---|---|---|---|"]
    for r in kit["requirements"]:
        checks = [f"{t}: {s}" for t, s in r["tests"].items()] + [f"selftest {n}: {s}" for n, s in r["selftest"].items()]
        lines.append(f"| {r['id']} | {r['claim']} | {r['status']} | {r['code']} | {'<br>'.join(checks)} | "
                     f"{r['detail']} |")
    return "\n".join(lines) + "\n"


def stack_fingerprint(env: Dict[str, Any], device: str, dtype: str) -> str:
    """The hash of what a selftest result depends on: the environment, device, precision, Truestar
    version and the shipped hashes. Equal fingerprints mean nothing a selftest checks has changed."""
    import hashlib
    import truestar
    from .run import EXPECTED_PATH
    exp = hashlib.sha256(Path(EXPECTED_PATH).read_bytes()).hexdigest()
    body = {"environment": env, "device": device, "dtype": dtype, "truestar": truestar.__version__, "expected": exp}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def default_state_path() -> str:
    """Where ``--on-change`` keeps the last passing record: ~/.cache/truestar/selftest/last-<device>.json."""
    return os.path.join(os.path.expanduser("~"), ".cache", "truestar", "selftest")
