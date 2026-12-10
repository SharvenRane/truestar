"""The "bits unchanged" CI gate (`truestar bits`) and numerics bisect (`truestar bisect`).

    truestar bits record model.py -o BITS.json --dump      fingerprint (and dump) a model's outputs
    truestar bits check BITS.json                           exit 1 when the bits changed, unless acked
    truestar bisect --good v1 --bad HEAD -- python make_dump.py {out}
    truestar bisect --pythons envA/python,envB/python -- {python} make_dump.py {out}

The gate. `record` runs the model file (the `truestar check` contract) and stores the sha256 of
every output; with `--dump` it also saves the outputs and every module's output in execution order
to a .safetensors file next to it (a .pt pickle before 0.5; `check --allow-pickle` reads such an old
dump, docs/SAFE_LOADING.md). `check` reruns and compares bit for bit. A changed fingerprint fails the
gate unless the acknowledgement file (default BITS_ACK.txt next to BITS.json) holds a line with the
new fingerprint, so a pull request that changes numerics must say so in a reviewed file. With a
dump on record, the check names the first module whose output changed (`truestar firstdiff`).
`--engine truestar` (the default where it compiles) runs the model compiled by Truestar, whose
bits are stable run to run and across batch sizes, so any change is a real change; `--engine
eager` fingerprints plain PyTorch, which is only meaningful on one machine with deterministic
flags.

Bisect. Points are git commits (`--good`, `--bad`, every first parent commit between them) or an
ordered list of Python interpreters (`--pythons`, for library versions in separate environments).
At each point the command runs with `{out}` replaced by a dump path (and `{python}` by the
interpreter); the dump's bits are compared with the good point's dump. A binary search finds the
first point whose dump differs, then `firstdiff` names the first tensor that differs in it. The
predicate is exact bit equality: with Truestar's deterministic kernels a changed bit is never
noise. Commits are checked out in temporary `git worktree`s (registered under .git/worktrees while
they exist, removed after); the working tree and the branches are not changed.

Which model file runs on `bits check`: the one given with --model, else the path BITS.json stores,
and only when it is relative and inside the BITS.json folder (record stores no path, and says
so, when the model lives elsewhere or on another drive: then check needs --model).
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

FORMAT = "truestar-bits"
VERSION = 1


def _sha_tensors(ts) -> str:
    import torch

    h = hashlib.sha256()
    for t in ts:
        t = t.detach().contiguous().cpu()
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def dump_sha(path: str, *, allow_pickle: bool = False) -> str:
    """sha256 over every tensor of a dump file (names and bits, in file order).

    Args:
        path: a dump file readable by truestar.firstdiff.load_dump.
        allow_pickle: keyword, see truestar.firstdiff.load_dump; default False.

    Returns:
        A hex digest.
    """
    from .firstdiff import load_dump

    d = load_dump(path, allow_pickle=allow_pickle)
    h = hashlib.sha256()
    for k, v in d.items():
        h.update(k.encode())
        h.update(_sha_tensors([v]).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- the gate


def _run_model(model_file: str, device: str, engine: str, dump: bool):
    """(outputs, dump dict or None, engine actually used)."""
    import copy
    from collections import OrderedDict

    import torch

    from .capture import flatten_tensors
    from .cli import _load

    model, inputs, kwargs = _load(model_file)
    inputs = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    used = engine
    if engine == "truestar":
        from . import ir
        from .check import _model_dtype
        from .compiler import compile_program

        if kwargs or not all(isinstance(t, torch.Tensor) for t in inputs):
            raise ValueError("[TS021] --engine truestar compiles positional tensor inputs only; use "
                             "--engine eager")
        dtype = str(_model_dtype(model)).replace("torch.", "")
        prog = ir.import_module(copy.deepcopy(model).cpu().eval(), tuple(t.cpu() for t in inputs))
        gpu = device.startswith("cuda")
        cp = compile_program(prog, "cuda" if gpu else "cpu", dtype,
                             **(dict(same_bits=True) if gpu else dict(deterministic=True)))
        with torch.no_grad():
            outs = [o.detach().cpu() for o in cp([t.to(device) for t in inputs])]
        d = OrderedDict((f"output{i}", o) for i, o in enumerate(outs)) if dump else None
        return outs, d, used
    m = copy.deepcopy(model).to(device).eval()
    d: "OrderedDict[str, Any]" = OrderedDict()
    hooks = []
    if dump:
        for name, sub in m.named_modules():
            if not name:
                continue

            def hook(mod, args, out, _n=name):
                for i, t in enumerate(flatten_tensors(out)):
                    if isinstance(t, torch.Tensor):
                        key = f"{_n}.out{i}"
                        k, j = key, 1
                        while k in d:  # a module called more than once
                            j += 1
                            k = f"{key}.call{j}"
                        d[k] = t.detach().cpu().clone()
            hooks.append(sub.register_forward_hook(hook))
    try:
        with torch.no_grad():
            out = m(*[t.to(device) if isinstance(t, torch.Tensor) else t for t in inputs],
                    **(kwargs or {}))
    finally:
        for h in hooks:
            h.remove()
    outs = [t.detach().cpu() for t in flatten_tensors(out) if isinstance(t, torch.Tensor)]
    if dump:
        for i, o in enumerate(outs):
            d[f"output{i}"] = o
    return outs, (d if dump else None), used


def record_bits(model_file: str, out: str, device: str = "cpu", engine: str = "truestar",
                dump: bool = False) -> Dict[str, Any]:
    """Fingerprint a model's outputs and write BITS.json (plus BITS.safetensors with `dump`).

    Args:
        model_file: the model file (get_model(), get_inputs()).
        out: the JSON path.
        device: cpu or cuda.
        engine: "truestar" (compiled) or "eager".
        dump: also save outputs and module outputs for `firstdiff`.

    Returns:
        The document written.
    """
    import torch

    outs, d, used = _run_model(model_file, device, engine, dump)
    rel = rel_inside(model_file, os.path.dirname(os.path.abspath(out)))
    if rel is None:
        print(f"truestar bits: {model_file} is not inside the folder of {out}; BITS.json stores no "
              f"model path, so `bits check` will need --model", file=sys.stderr)
    doc = {"format": FORMAT, "version": VERSION, "model_file": rel,
        "engine": used, "device": device,
        "fingerprint": _sha_tensors(outs),
        "outputs": [{"shape": list(o.shape), "dtype": str(o.dtype).replace("torch.", ""),
                     "sha256": _sha_tensors([o])} for o in outs],
        "torch": torch.__version__, "toolchain": _toolchain(), "dump": None}
    if d is not None:
        from .interop.safetensors import save_file

        p = os.path.splitext(out)[0] + ".safetensors"
        save_file({k: v.detach().contiguous() for k, v in d.items()}, p)
        doc["dump"] = os.path.basename(p)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return doc


def _toolchain() -> Dict[str, Any]:
    """The installed Triton build, JAX, jaxlib, JAX plugin and HIP versions (truestar.toolchain):
    a `check` that sees other bits names which of them moved since `record`."""
    from . import toolchain
    return toolchain.versions()


def rel_inside(path: str, root: str) -> Optional[str]:
    """`path` relative to `root` with forward slashes, or None when it is not inside `root`
    (including another Windows drive, where a relative path does not exist).

    Args:
        path: a file path.
        root: a directory.

    Returns:
        The relative path, or None.

    Example:
        >>> rel_inside("/a/b/m.py", "/a") in ("b/m.py", None)
        True
    """
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    except ValueError:  # another drive
        return None
    if os.path.isabs(rel) or rel == ".." or rel.startswith(".." + os.sep) or rel.startswith("../"):
        return None
    return rel.replace(os.sep, "/")


class UnsafePath(ValueError):
    """A path read from a data file points outside the directory it is allowed in (code TS2261)."""

    code = "TS2261"


def recorded_model_path(rel: str, root: str) -> str:
    """The model file a record names, resolved inside `root` only.

    A record (BITS.json, a .tsmig) may come from someone else, and the model file it names is
    executed, so an absolute path, a path with '..' or one that resolves outside `root` is refused.

    Args:
        rel: the path stored in the record.
        root: the directory it must stay in.

    Returns:
        The absolute path.

    Example:
        >>> import os
        >>> os.path.basename(recorded_model_path("model.py", "."))
        'model.py'
    """
    parts = rel.replace("\\", "/").split("/") if rel else []
    if not rel or os.path.isabs(rel) or os.path.splitdrive(rel)[0] or ".." in parts:
        raise UnsafePath(f"the record names the model file {rel!r}: only a relative path inside "
                         f"{root} is run; pass the model file explicitly")
    full = os.path.realpath(os.path.join(root, rel))
    r = os.path.realpath(root)
    if os.path.commonpath([full, r]) != r:
        raise UnsafePath(f"the record's model file {rel!r} resolves outside {root}")
    return full


def check_bits(bits_path: str, model_file: Optional[str] = None, ack: Optional[str] = None,
               device: Optional[str] = None, *, allow_pickle: bool = False) -> Dict[str, Any]:
    """Rerun and compare with BITS.json. status: unchanged, acknowledged or changed.

    Args:
        bits_path: BITS.json from record_bits.
        model_file: the model file (default: the recorded relative path).
        ack: acknowledgement file (default BITS_ACK.txt next to BITS.json).
        device: default: the recorded device.
        allow_pickle: keyword, True reads a BITS.pt dump recorded before 0.5 (pickle) in a separate
            process; default False refuses it with TS1980 (record again to get BITS.safetensors).

    Returns:
        A dict with status, both fingerprints, and `first_divergent` when a dump exists.
    """
    with open(bits_path, encoding="utf-8") as f:
        want = json.load(f)
    if want.get("format") != FORMAT:
        raise ValueError(f"[TS065] {bits_path} was not written by truestar bits record")
    base = os.path.dirname(os.path.abspath(bits_path))
    if model_file is None:
        if not want.get("model_file"):
            raise UnsafePath(f"{bits_path} stores no model path (the model was outside its folder "
                             f"when recorded); pass --model")
        model_file = recorded_model_path(want["model_file"], base)
    device = device or want["device"]
    outs, d, _ = _run_model(model_file, device, want["engine"], bool(want.get("dump")))
    fp = _sha_tensors(outs)
    import torch

    res: Dict[str, Any] = {"recorded": want["fingerprint"], "current": fp,
                           "engine": want["engine"], "device": device,
                           "torch_recorded": want.get("torch"), "torch_current": torch.__version__}
    if "toolchain" in want:      # a BITS.json older than the toolchain record has none to compare
        now = _toolchain()
        res["toolchain_recorded"], res["toolchain_current"] = want["toolchain"], now
        res["toolchain_changed"] = sorted(k for k in set(now) | set(want["toolchain"])
                                          if now.get(k) != want["toolchain"].get(k))
    if fp == want["fingerprint"]:
        res["status"] = "unchanged"
        return res
    ack = ack or os.path.join(base, "BITS_ACK.txt")
    acked = False
    if os.path.isfile(ack):
        with open(ack, encoding="utf-8") as f:
            acked = any(fp in line for line in f)
    res["status"] = "acknowledged" if acked else "changed"
    res["ack_file"] = os.path.abspath(ack)
    if d is not None:
        from .firstdiff import first_divergence, load_dump
        from .interop.safetensors import save_file

        new = os.path.splitext(bits_path)[0] + ".current.safetensors"
        save_file({k: v.detach().contiguous() for k, v in d.items()}, new)
        old = load_dump(os.path.join(base, want["dump"]), allow_pickle=allow_pickle)
        rep = first_divergence(old, d, path_a=want["dump"], path_b=os.path.basename(new))
        res["first_divergent"] = None if rep.first is None else rep.first.as_dict()
        res["current_dump"] = new
    return res


# ----------------------------------------------------------------------------- bisect


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo] + list(args), check=True, capture_output=True,
                          text=True).stdout.strip()


def git_points(repo: str, good: str, bad: str) -> List[str]:
    """[good, first parent commits after it ..., bad] as full hashes."""
    g, b = _git(repo, "rev-parse", good), _git(repo, "rev-parse", bad)
    mid = _git(repo, "rev-list", "--reverse", "--first-parent", f"{g}..{b}").split()
    return [g] + mid


def _run_point(cmd: Sequence[str], out: str, cwd: str, python: Optional[str],
               timeout: float) -> Tuple[bool, str]:
    args = [c.replace("{out}", out).replace("{python}", python or sys.executable) for c in cmd]
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout:.0f} s"
    except OSError as exc:
        return False, str(exc)
    if p.returncode != 0 or not os.path.isfile(out):
        return False, f"exit {p.returncode}: {(p.stderr or p.stdout)[-400:]}"
    return True, ""


def bisect(cmd: Sequence[str], *, repo: Optional[str] = None, good: Optional[str] = None,
           bad: Optional[str] = None, pythons: Optional[Sequence[str]] = None,
           workdir: Optional[str] = None, timeout: float = 1800.0,
           log: Callable[[str], None] = lambda s: None) -> Dict[str, Any]:
    """Find the first point whose dump bits differ from the first (good) point's.

    Args:
        cmd: the command; {out} is the dump path, {python} the interpreter.
        repo: git repository (commit mode).
        good: the good commit.
        bad: the bad commit.
        pythons: ordered interpreters (environment mode), the first is good.
        workdir: where to keep dumps (default: a temporary directory).
        timeout: seconds per point.
        log: progress callback.

    Returns:
        A dict: points, first_bad (label), runs, first_divergent (from firstdiff).
    """
    from .firstdiff import compare_files

    if pythons:
        points = list(pythons)
        label = [os.path.abspath(p) for p in points]
    else:
        points = git_points(repo, good, bad)
        label = points
    base = workdir or tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    # A fresh directory per run: a dump from an earlier run in a reused --workdir is never read.
    work = tempfile.mkdtemp(prefix="truestar_bisect_run_", dir=base)
    cache: Dict[int, Tuple[Optional[str], str]] = {}

    def dump_at(i: int) -> Tuple[Optional[str], str]:
        if i in cache:
            return cache[i]
        out = os.path.join(work, f"point{i}.pt")
        if os.path.exists(out):
            os.remove(out)
        if pythons:
            ok, err = _run_point(cmd, out, os.getcwd(), points[i], timeout)
        else:
            wt = os.path.join(work, f"wt{i}")
            _git(repo, "worktree", "add", "--detach", "-f", wt, points[i])
            try:
                ok, err = _run_point(cmd, out, wt, None, timeout)
            finally:
                _git(repo, "worktree", "remove", "--force", wt)
        # the dump is written by the user's own command into a folder made for this run
        cache[i] = (dump_sha(out, allow_pickle=True) if ok else None, err if not ok else out)
        log(f"point {i} {label[i][:12]}: " + (cache[i][0][:12] if ok else "FAILED " + err[:200]))
        return cache[i]

    good_sha, good_info = dump_at(0)
    if good_sha is None:
        raise RuntimeError(f"[TS002] the good point failed: {good_info}")
    last = len(points) - 1
    res: Dict[str, Any] = {"points": len(points), "good": label[0], "bad": label[last],
                           "workdir": work, "skipped": []}
    bad_sha, bad_info = dump_at(last)
    if bad_sha is None:
        raise RuntimeError(f"[TS002] the bad point fails to run: {bad_info}")
    if bad_sha == good_sha:
        res.update(first_bad=None, runs=len(cache),
                   note="the bad point gives the same bits as the good one")
        return res
    # Invariant: lo has the good bits, hi has other bits; points that fail to run are skipped
    # (git bisect skip): the search tries the nearest other point in (lo, hi) instead.
    lo, hi = 0, last
    failed = set()
    while True:
        inner = [i for i in range(lo + 1, hi) if i not in failed]
        if not inner:
            break
        mid = (lo + hi) // 2
        order = sorted(inner, key=lambda i: (abs(i - mid), i))
        s = None
        for i in order:
            s, _ = dump_at(i)
            if s is None:
                failed.add(i)
                continue
            if s == good_sha:
                lo = i
            else:
                hi = i
            break
        else:
            break
    res["skipped"] = [label[i] for i in sorted(failed)]
    res["first_bad"] = label[hi]
    res["last_good"] = label[lo]
    res["runs"] = len(cache)
    between = [i for i in range(lo + 1, hi)]
    if between:
        res["note"] = (f"{len(between)} point(s) between the last good and the first bad one fail "
                       f"to run, so the change is somewhere in that range")
    s, info = cache[hi]
    rep = compare_files(cache[lo][1], info, allow_pickle=True)
    res["first_divergent"] = None if rep.first is None else rep.first.as_dict()
    if not pythons:
        res["subject"] = _git(repo, "log", "-1", "--format=%s", label[hi])
    return res


# ----------------------------------------------------------------------------- CLI


def run(a) -> int:
    """`truestar bits` and `truestar bisect` (called from truestar.cli)."""
    from .agent import _envelope, dumps, error_to_agent, exception_code

    agent = getattr(a, "format", "text") == "agent"
    try:
        if a.cmd == "bisect":
            cmd = list(a.command)
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                raise ValueError("give the command after --, with {out} for the dump path")
            pys = [p for p in (a.pythons or "").split(",") if p.strip()] or None
            if not pys and not (a.good and a.bad):
                raise ValueError("give --good and --bad commits, or --pythons")
            res = bisect(cmd, repo=a.repo, good=a.good, bad=a.bad, pythons=pys,
                         workdir=a.workdir, timeout=a.timeout,
                         log=(lambda s: print(s, file=sys.stderr, flush=True)))
            code = 1 if res.get("first_bad") else 0
            status = "divergent" if code else "ok"
        elif a.bits_cmd == "record":
            dev = a.device or "cpu"
            res = record_bits(a.model, a.output, dev, a.engine, a.dump)
            code, status = 0, "ok"
            _note_receipt({"fingerprint": res["fingerprint"], "engine": res["engine"], "device": res["device"],
                           "outputs": res["outputs"]},
                          [os.path.join(os.path.dirname(os.path.abspath(a.output)), res["dump"])] if res["dump"] else [])
        else:
            res = check_bits(a.bits, a.model, a.ack, a.device, allow_pickle=getattr(a, "allow_pickle", False))
            code = 0 if res["status"] in ("unchanged", "acknowledged") else 1
            status = "ok" if code == 0 else "divergent"
            _note_receipt({"bits_status": res["status"], "recorded": res["recorded"], "current": res["current"],
                           "engine": res["engine"], "device": res["device"],
                           "first_divergent": res.get("first_divergent")},
                          [res["current_dump"]] if res.get("current_dump") else [])
    except Exception as exc:
        name = "bisect" if a.cmd == "bisect" else "bits"
        if agent:
            d = error_to_agent(*exception_code(exc), None)
            d["command"] = name
            print(dumps(d))
        else:
            print("error [{}]: {}".format(*exception_code(exc)), file=sys.stderr)
        return 2
    env = _envelope(status, code)
    env["command"] = "bisect" if a.cmd == "bisect" else "bits " + a.bits_cmd
    env.update({k: v for k, v in res.items() if k != "status"})
    if "status" in res:  # unchanged, acknowledged or changed; `status` keeps the agent meaning
        env["bits_status"] = res["status"]
    if agent:
        print(dumps(env))
    else:
        print(_text(a, res))
    if getattr(a, "json_path", None):
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(env))
    return code


def _note_receipt(result: Dict[str, Any], written: Sequence[str]) -> None:
    """Hand the verdict to a PR receipt (`--receipt`; nothing happens without it)."""
    from .prreceipt import note

    note(json.loads(json.dumps(result, default=str)), written)


def _fd(f: Optional[Dict[str, Any]]) -> str:
    if not f:
        return ""
    return (f"first tensor that differs: {f['name']} ({f['n_diff']} of {f['numel']} elements, "
            f"max {f['max_ulp']} ulp, max |a-b| {f['max_abs']})")


def _text(a, res: Dict[str, Any]) -> str:
    if a.cmd == "bisect":
        if not res.get("first_bad"):
            return f"truestar bisect: no change: {res.get('note', '')}"
        lines = [f"truestar bisect: first point with different bits: {res['first_bad']}"
                 + (f" ({res['subject']})" if res.get("subject") else ""),
                 f"  last point with the good bits: {res['last_good']} ({res['runs']} of "
                 f"{res['points']} points run)"]
        if res.get("first_divergent"):
            lines.append("  " + _fd(res["first_divergent"]))
        if res.get("note"):
            lines.append("  " + res["note"])
        return "\n".join(lines)
    if a.bits_cmd == "record":
        return (f"truestar bits: recorded {a.output}: fingerprint {res['fingerprint'][:16]}... "
                f"({res['engine']} on {res['device']}, {len(res['outputs'])} outputs"
                + (f", dump {res['dump']}" if res["dump"] else "") + ")")
    lines = [f"truestar bits check: {res['status'].upper()}"]
    if res["status"] != "unchanged":
        lines.append(f"  recorded {res['recorded'][:16]}..., now {res['current']}")
        if res.get("torch_recorded") != res.get("torch_current"):
            lines.append(f"  torch {res.get('torch_recorded')} when recorded, "
                         f"{res.get('torch_current')} now")
        for k in res.get("toolchain_changed") or ():
            lines.append(f"  {k} {res['toolchain_recorded'].get(k)} when recorded, "
                         f"{res['toolchain_current'].get(k)} now")
        if res.get("first_divergent"):
            lines.append("  " + _fd(res["first_divergent"]))
        if res["status"] == "changed":
            lines.append(f"  to accept the change, add a line with the new fingerprint and the "
                         f"reason to {res['ack_file']}")
    return "\n".join(lines)
