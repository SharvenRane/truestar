"""Nightly quotable gate (roadmap 04-31): fail when a bench group drops from QUOTABLE to PROVISIONAL.

A bench group (S1 to S8, A1, A2, A8: benchspec.GATE "group") is QUOTABLE in a pass when the pass has
at least one file of the group and every such file is QUOTABLE under scripts/benchspec.py. The last
recorded pass is the newest folder under results/bench/ with an INDEX.json (benchspec.py --publish
writes it). The gate compares a pass with it and exits 1 when a group that was QUOTABLE there is now
PROVISIONAL, or is missing (unless the pass says it skipped that group, or --allow-missing). New
groups and PROVISIONAL to QUOTABLE moves are reported, never a failure.

    PYTHONPATH=src python scripts/quotable_gate.py check out/                  # a fresh pass folder
    PYTHONPATH=src python scripts/quotable_gate.py check latest --revalidate --baseline self
    PYTHONPATH=src python scripts/quotable_gate.py replay --out out/ [--only S4,A2] [--dry-run]

``check PASS``: PASS is a folder of result files, an INDEX.json, or ``latest`` (the newest recorded
pass). A folder without INDEX.json is rated file by file with benchspec's own rules; with --revalidate
a published folder is rated again under the rules of this checkout (so a rule change that would demote
a recorded group fails too). ``--baseline`` picks another recorded pass (a folder or its INDEX.json),
or ``self`` (PASS as it was recorded); by default it is the newest recorded pass that is not PASS.

``replay``: reruns every file of the baseline pass with the arguments it recorded (benchspec.argv),
each through scripts/bench_run.py --result, into --out. A GPU file is skipped on a machine without an
NVIDIA GPU and listed in OUT/SKIPPED.json, which check then honours, so a CPU runner gates only the
groups it can run. Nothing here rents a machine or picks one: it runs where it is started.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import benchspec  # noqa: E402

RECORDED_ROOT = os.path.join(ROOT, "results", "bench")
INDEX = "INDEX.json"
SKIPPED = "SKIPPED.json"
GROUP_RE = re.compile(r"^([SA]\d+)_")
# groups that carry no rubric weight (benchspec.GATE marks them EXTRA): reported, never gated
UNGATED = ("EXTRA",)
LOCAL_PATH = getattr(benchspec, "LOCAL_PATH", "<local path>")


def group_of(entry: Dict[str, Any]) -> Optional[str]:
    """The bench group of one file entry: its script's GATE group, else the file name prefix (S4_...)."""
    g = (benchspec.GATE.get(entry.get("script") or "") or {}).get("group")
    if g:
        return g
    m = GROUP_RE.match(os.path.basename(entry.get("file") or ""))
    return m.group(1) if m else None


def _result_files(folder: str) -> List[str]:
    """Result files of a pass folder: every *.json except the index, the skip list and sidecars."""
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*.json"))):
        name = os.path.basename(p)
        if name in (INDEX, SKIPPED) or name.endswith(".spec.json") or ".prev-" in name:
            continue
        out.append(p)
    return out


def rate_files(paths: List[str]) -> List[Dict[str, Any]]:
    """File entries ({file, script, verdict, reasons}) rated by benchspec's rules."""
    entries = []
    for p in paths:
        doc, why = benchspec._load_checked(p)
        spec = doc.get("benchspec") if isinstance(doc, dict) else None
        script = spec.get("script") if isinstance(spec, dict) else None
        if not script:
            scripts = sorted({e.get("script") for e in benchspec._envs(doc) if e.get("script")}) if doc else []
            script = scripts[0] if scripts else None
        entries.append({"file": os.path.basename(p), "script": script,
                        "verdict": "QUOTABLE" if not why else "PROVISIONAL", "reasons": why})
    return entries


def load_pass(path: str, revalidate: bool = False) -> Dict[str, Any]:
    """{"label", "entries", "skipped"} of a pass: a folder (rated from its INDEX.json, or file by file
    when it has none or with revalidate) or an INDEX.json."""
    if os.path.isfile(path):
        folder, index = os.path.dirname(path), path
    else:
        folder, index = path, os.path.join(path, INDEX)
    if not os.path.isdir(folder or "."):
        raise FileNotFoundError(f"no pass at {path}")
    skipped: Dict[str, str] = {}
    sk = os.path.join(folder, SKIPPED)
    if os.path.exists(sk):
        with open(sk, encoding="utf-8") as f:
            skipped = {str(k): str(v) for k, v in (json.load(f) or {}).items()}
    if os.path.exists(index) and not revalidate:
        with open(index, encoding="utf-8") as f:
            doc = json.load(f)
        entries = [{"file": e.get("file"), "script": e.get("script"), "verdict": e.get("verdict"),
                    "reasons": list(e.get("reasons") or [])} for e in doc.get("files", [])]
        label = doc.get("label") or os.path.basename(os.path.normpath(folder))
    else:
        entries = rate_files(_result_files(folder))
        label = os.path.basename(os.path.normpath(folder))
    return {"label": label, "path": folder, "entries": entries, "skipped": skipped}


def group_verdicts(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """{group: {"verdict", "files", "reasons"}}: QUOTABLE only when every file of the group is."""
    groups: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        g = group_of(e)
        if g is None:
            continue
        rec = groups.setdefault(g, {"verdict": "QUOTABLE", "files": [], "reasons": []})
        rec["files"].append(e.get("file"))
        if e.get("verdict") != "QUOTABLE":
            rec["verdict"] = "PROVISIONAL"
            rec["reasons"] += [f"{e.get('file')}: {r}" for r in (e.get("reasons") or ["rated PROVISIONAL"])]
    return groups


def recorded_passes(root: str = RECORDED_ROOT) -> List[str]:
    """Recorded pass folders (with an INDEX.json), oldest first by folder name (<date>_<commit>)."""
    if not os.path.isdir(root):
        return []
    return [os.path.join(root, d) for d in sorted(os.listdir(root))
            if os.path.isfile(os.path.join(root, d, INDEX))]


def last_recorded(root: str = RECORDED_ROOT, exclude: Optional[str] = None) -> Optional[str]:
    """The newest recorded pass folder that is not `exclude`."""
    ex = os.path.normcase(os.path.abspath(exclude)) if exclude else None
    for p in reversed(recorded_passes(root)):
        if ex is None or os.path.normcase(os.path.abspath(p)) != ex:
            return p
    return None


def compare(base: Dict[str, Any], cur: Dict[str, Any], allow_missing: bool = False) -> Dict[str, Any]:
    """The gate's verdict: drops (failures), gains, new groups and skipped groups."""
    bg, cg = group_verdicts(base["entries"]), group_verdicts(cur["entries"])
    drops, gains, skipped, kept = [], [], [], []
    for g in sorted(bg):
        if g in UNGATED or bg[g]["verdict"] != "QUOTABLE":
            continue
        if g not in cg:
            if g in cur["skipped"]:
                skipped.append({"group": g, "why": cur["skipped"][g]})
            elif not allow_missing:
                drops.append({"group": g, "now": "MISSING", "reasons": ["no file of this group in the pass"]})
            continue
        if cg[g]["verdict"] == "QUOTABLE":
            kept.append(g)
        else:
            drops.append({"group": g, "now": "PROVISIONAL", "reasons": cg[g]["reasons"]})
    for g in sorted(cg):
        if g in bg and bg[g]["verdict"] != "QUOTABLE" and cg[g]["verdict"] == "QUOTABLE":
            gains.append(g)
    new = sorted(g for g in cg if g not in bg)
    return {"baseline": base["label"], "pass": cur["label"], "ok": not drops, "drops": drops,
            "kept": kept, "gains": gains, "new": new, "skipped": skipped,
            "groups": {g: v["verdict"] for g, v in sorted(cg.items())}}


def report_lines(res: Dict[str, Any]) -> List[str]:
    lines = [f"quotable gate: {res['pass']} against {res['baseline']}: "
             f"{'PASS' if res['ok'] else 'FAIL'}"]
    for d in res["drops"]:
        lines.append(f"  DROP {d['group']}: QUOTABLE -> {d['now']}")
        lines += [f"    - {r}" for r in d["reasons"][:12]]
    if res["kept"]:
        lines.append(f"  still QUOTABLE: {', '.join(res['kept'])}")
    if res["gains"]:
        lines.append(f"  now QUOTABLE (was PROVISIONAL): {', '.join(res['gains'])}")
    if res["new"]:
        lines.append(f"  groups not in the baseline: {', '.join(res['new'])}")
    for s in res["skipped"]:
        lines.append(f"  skipped {s['group']}: {s['why']}")
    return lines


# ------------------------------------------------------------------------------------------ replay


def has_gpu() -> bool:
    """An NVIDIA GPU this process can time on: nvidia-smi lists one and CUDA_VISIBLE_DEVICES does not
    hide every device (empty or -1)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) in ("", "-1"):
        return False
    if shutil.which("nvidia-smi") is None:
        return False
    return benchspec.gpu_listed()


def needs_gpu(doc: Any, script: Optional[str]) -> bool:
    """A recorded file needs a GPU unless its script's kind is the CPU kind."""
    kind = (benchspec.GATE.get(script or "") or {}).get("kind")
    return kind != "cpu"


def replay_plan(base_folder: str, out: str, python: Optional[str] = None) -> List[Dict[str, Any]]:
    """One command per recorded file: the same script and arguments, written to OUT/<same name>. A
    recorded output path (published as LOCAL_PATH) becomes the new file's path."""
    py = python or sys.executable
    plan = []
    for p in _result_files(base_folder):
        doc, _ = benchspec._load_checked(p)
        spec = doc.get("benchspec") if isinstance(doc, dict) else None
        if not isinstance(spec, dict) or not spec.get("script"):
            continue
        script = spec["script"]
        name = os.path.basename(p)
        g = group_of({"file": name, "script": script})
        target = os.path.join(out, name)
        argv = [target if a == LOCAL_PATH else a for a in (spec.get("argv") or [])]
        cmd = [py, os.path.join(HERE, "bench_run.py"), "--result", target, "--",
               os.path.join(HERE, script)] + argv
        plan.append({"file": name, "group": g, "script": script, "gpu": needs_gpu(doc, script), "cmd": cmd})
    return plan


def replay(base_folder: str, out: str, only=None, dry_run: bool = False, gpu: Optional[bool] = None,
           python: Optional[str] = None, runner=subprocess.call) -> int:
    """Run the plan; GPU files are skipped when this machine has no GPU, and groups outside `only`
    are not run; both are listed in OUT/SKIPPED.json. Returns the number of commands that failed."""
    os.makedirs(out, exist_ok=True)
    gpu = has_gpu() if gpu is None else gpu
    skipped: Dict[str, str] = {}
    failed = 0
    plan = replay_plan(base_folder, out, python)
    ran_groups = set()
    for step in plan:
        if only and step["group"] not in only:
            skipped.setdefault(step["group"], f"not selected (--only {','.join(only)})")
            continue
        if step["gpu"] and not gpu:
            skipped.setdefault(step["group"], "needs an NVIDIA GPU; this runner has none")
            print(f"[quotable_gate] skip {step['file']} (no GPU)", flush=True)
            continue
        ran_groups.add(step["group"])
        print("[quotable_gate] " + " ".join(step["cmd"]), flush=True)
        if dry_run:
            continue
        env = dict(os.environ)
        env.setdefault("PYTHONPATH", os.path.join(ROOT, "src"))
        rc = runner(step["cmd"], cwd=ROOT, env=env)
        if rc != 0:
            failed += 1
            print(f"[quotable_gate] {step['file']} exited {rc}", flush=True)
    # a group is skipped only when none of its files ran here (a half run group is rated, not excused)
    skipped = {g: why for g, why in skipped.items() if g not in ran_groups}
    with open(os.path.join(out, SKIPPED), "w", encoding="utf-8") as f:
        json.dump(skipped, f, indent=1, sort_keys=True)
    return failed


# ------------------------------------------------------------------------------------------ command line


def _resolve_baseline(arg: Optional[str], cur_path: str, root: str) -> Optional[str]:
    if arg == "self":    # the pass as it was recorded (with --revalidate: did a rule change demote it?)
        return cur_path
    if arg:
        return arg
    cur_folder = os.path.dirname(cur_path) if os.path.isfile(cur_path) else cur_path
    return last_recorded(root, exclude=cur_folder)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="gate one pass against the last recorded pass")
    c.add_argument("pass_path", metavar="PASS", help="a pass folder or its INDEX.json; 'latest' is the newest recorded pass")
    c.add_argument("--baseline", help="a recorded pass folder or INDEX.json, or 'self' for PASS as recorded "
                   "(default: the newest recorded pass other than PASS)")
    c.add_argument("--root", default=RECORDED_ROOT, help="where recorded passes live (default results/bench)")
    c.add_argument("--revalidate", action="store_true", help="rate PASS's files under this checkout's rules")
    c.add_argument("--allow-missing", action="store_true", help="a group absent from PASS is not a drop")
    c.add_argument("--json", help="also write the verdict as JSON here")
    r = sub.add_parser("replay", help="rerun the baseline pass's files with their recorded arguments")
    r.add_argument("--out", required=True)
    r.add_argument("--baseline", help="a recorded pass folder (default: the newest)")
    r.add_argument("--root", default=RECORDED_ROOT)
    r.add_argument("--only", help="comma separated groups (S4,A2)")
    r.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    r.add_argument("--python", help="interpreter for the bench processes (default: this one)")
    a = ap.parse_args(argv)

    if a.cmd == "replay":
        base = a.baseline or last_recorded(a.root)
        if base is None:
            print(f"[quotable_gate] no recorded pass under {a.root}", file=sys.stderr)
            return 2
        if os.path.isfile(base):
            base = os.path.dirname(base)
        only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
        failed = replay(base, a.out, only, a.dry_run, python=a.python)
        return 1 if failed else 0

    cur_path = a.pass_path
    if cur_path == "latest":
        cur_path = last_recorded(a.root)
        if cur_path is None:
            print(f"[quotable_gate] no recorded pass under {a.root}", file=sys.stderr)
            return 2
    base_path = _resolve_baseline(a.baseline, cur_path, a.root)
    if base_path is None:
        print(f"[quotable_gate] no recorded pass to compare with under {a.root}", file=sys.stderr)
        return 2
    try:
        cur = load_pass(cur_path, revalidate=a.revalidate)
        base = load_pass(base_path)
    except FileNotFoundError as exc:
        print(f"[quotable_gate] {exc}", file=sys.stderr)
        return 2
    res = compare(base, cur, allow_missing=a.allow_missing)
    print("\n".join(report_lines(res)))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
