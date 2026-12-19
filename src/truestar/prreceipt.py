"""PR receipts: a small JSON record of one Truestar command, to attach to a pull request.

    truestar bits check BITS.json --receipt receipt.json      # any of check, certify, bits, export
    truestar receipt verify receipt.json                      # rerun here and compare
    truestar receipt render receipt.json -o receipt.md        # Markdown to paste into a PR

`--receipt PATH` on `check`, `certify`, `bits record`, `bits check` and `export` writes, after the
command ran, a receipt: the Truestar version, the command line (paths relative to the working
folder), the sha256 of every input file the command read by its contract (the model file, a
BITS.json and its acknowledgement file and dump, a certificate under `--verify`), the files it wrote
and their sha256, the verdict (status and exit code), the command's result (the part that decides
the verdict: statuses and codes, digests, fingerprints, the program hash) with its sha256, and an
environment summary (Python, platform, torch, NumPy, the toolchain versions, the device and the
kernel set ID). The JSON is sorted, holds no time stamps and no absolute path of a file inside the
working folder, so the same command on the same tree writes the same bytes.

The receipt carries a sha256 over its own canonical JSON. That makes an edited receipt detectable
(TS2471); it is not a signature: a receipt rewritten as a whole, hash included, passes the hash
check, and `receipt verify` (which reruns) is what proves the claim. To sign a receipt, wrap it with
`truestar attest wrap` (docs/ATTEST.md).

`truestar receipt verify` checks the receipt's hash, rehashes its input files (a changed input is
TS2473, and nothing is rerun), then reruns the same command from the same folder with its outputs
written to a temporary folder and compares the verdict and the result hash (a difference is TS2472;
the changed result fields and the environment fields that differ are listed). `--no-rerun` stops
after the input hashes. Exit 0 the same, 1 a difference, 2 an unreadable or edited receipt.

Which files count as inputs: the files named on the command line that the command reads (and, for
`bits check`, the files BITS.json names). A model file that loads further files reads them outside
the receipt: a change there is caught by the rerun (TS2472), not by the input hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .codes import CodedError
from .outflags import add_json_out as _add_json_out

FORMAT = "truestar.pr-receipt"
VERSION = 1
CODE_UNREADABLE, CODE_EDITED, CODE_DIFFERS, CODE_INPUT_CHANGED = "TS2470", "TS2471", "TS2472", "TS2473"
COMMANDS = ("check", "certify", "bits record", "bits check", "export")

# The output flags of each command: (dest, option strings, default written when the flag is absent).
_OUTPUTS: Dict[str, Tuple[Tuple[str, Tuple[str, ...], Optional[str]], ...]] = {
    "check": (("json_path", ("--json", "--json-out"), None),),
    "certify": (("output", ("-o", "--output"), None),),
    "bits record": (("output", ("-o", "--output"), "BITS.json"),),
    "bits check": (("json_path", ("--json", "--json-out"), None),),
    "export": (("output", ("-o", "--output"), None), ("json_path", ("--json", "--json-out"), None)),
}

_SINK: List[Dict[str, Any]] = []

# Keys outside a receipt's sha256: its own hash, and ``timing``, the wall clock key of agent JSON
# (truestar.agent.add_timing), which differs from run to run while the evidence stays the same. A receipt
# never stores timing (the same command writes the same bytes); a document that carries it still hashes
# as if it did not.
UNHASHED = ("sha256", "timing")


def receipt_hash(doc: Dict[str, Any]) -> str:
    """The sha256 a receipt carries: over every key but the UNHASHED ones (its own hash and the timing).

    Args:
        doc: the receipt (with or without its sha256 and timing).

    Returns:
        64 hex digits.

    Example:
        from truestar.prreceipt import receipt_hash

        doc = {"format": "truestar.pr-receipt", "verdict": {"status": "ok"}}
        assert receipt_hash({**doc, "timing": {"elapsed_s": 1.0}}) == receipt_hash({**doc, "timing": {"elapsed_s": 9.0}})
    """
    return _sha(canonical({k: v for k, v in doc.items() if k not in UNHASHED}))


class ReceiptError(CodedError, ValueError):
    """A receipt that cannot be read (TS2470) or whose hash is not its content's (TS2471).

    Args:
        code: the TS code.
        message: what is wrong, naming the file.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


def command_name(a) -> str:
    """The receipt's name of a parsed command: check, certify, bits record, bits check or export.

    Args:
        a: the parsed arguments.

    Returns:
        The name.
    """
    return f"bits {a.bits_cmd}" if a.cmd == "bits" else a.cmd


def note(result: Dict[str, Any], written: Sequence[str] = ()) -> None:
    """Hand the command's result to the receipt being captured; nothing happens without --receipt.

    Args:
        result: the part of the command's report that decides its verdict (JSON compatible).
        written: further files the command wrote (beside its output flags), e.g. a BITS.pt dump.
    """
    if _SINK:
        _SINK[-1]["result"] = result
        _SINK[-1]["written"] = list(written)


def canonical(doc: Any) -> bytes:
    """The canonical JSON bytes a receipt's hashes are taken over (sorted keys, no spaces, ASCII).

    Args:
        doc: a JSON compatible value.

    Returns:
        The bytes.

    Example:
        from truestar.prreceipt import canonical

        assert canonical({"b": 1, "a": [1.5, None]}) == b'{"a":[1.5,null],"b":1}'
    """
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: str) -> Optional[str]:
    """sha256 of a file's bytes, None when it does not exist.

    Args:
        path: the file.

    Returns:
        A hex digest or None.
    """
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: str, root: str) -> Tuple[str, bool]:
    """(path relative to root with forward slashes, True) when inside root; else (path as given, False)."""
    from .bits import rel_inside

    r = rel_inside(path, root)
    if r is None:
        return path, False
    return r, True


def _split_eq(argv: Sequence[str]) -> List[str]:
    """--flag=value becomes --flag value (a value starting with '-' stays joined: argparse needs it so)."""
    out: List[str] = []
    for t in argv:
        if t.startswith("--") and "=" in t:
            k, v = t.split("=", 1)
            if not v.startswith("-"):
                out += [k, v]
                continue
        out.append(t)
    return out


def strip_receipt(argv: Sequence[str]) -> List[str]:
    """The command line without its --receipt PATH.

    Args:
        argv: the arguments after `truestar`.

    Returns:
        The arguments, `--flag=value` split in two.

    Example:
        from truestar.prreceipt import strip_receipt

        assert strip_receipt(["bits", "check", "B.json", "--receipt=r.json"]) == ["bits", "check", "B.json"]
    """
    argv = _split_eq(argv)
    out, skip = [], False
    for t in argv:
        if skip:
            skip = False
        elif t == "--receipt":
            skip = True
        else:
            out.append(t)
    return out


def _relative_argv(argv: Sequence[str], root: str) -> Tuple[List[str], List[str]]:
    """Absolute paths inside root made relative; returns (argv, arguments left absolute)."""
    out, outside = [], []
    for t in argv:
        if os.path.isabs(t) and not t.startswith("-"):
            r, inside = _rel(t, root)
            out.append(r)
            if not inside:
                outside.append(t)
        else:
            out.append(t)
    return out, outside


def _inputs(a, name: str) -> List[str]:
    """The files the command reads by its contract."""
    files = [a.model] if name != "bits check" and getattr(a, "model", None) else []
    if name == "certify" and getattr(a, "verify", None):
        files.append(a.verify)
    if name == "bits check":
        files.append(a.bits)
        base = os.path.dirname(os.path.abspath(a.bits))
        try:
            with open(a.bits, encoding="utf-8") as f:
                want = json.load(f)
        except (OSError, ValueError):
            want = {}
        if a.model:
            files.append(a.model)
        elif isinstance(want, dict) and want.get("model_file"):
            files.append(os.path.join(base, want["model_file"]))
        if isinstance(want, dict) and want.get("dump"):
            files.append(os.path.join(base, os.path.basename(str(want["dump"]))))
        ack = a.ack or os.path.join(base, "BITS_ACK.txt")
        if os.path.isfile(ack) or a.ack:
            files.append(ack)
    return files


def environment(device: Optional[str]) -> Dict[str, Any]:
    """The environment summary a receipt holds. It never initializes a GPU: the GPU's name is read
    only when the command already used CUDA.

    Args:
        device: the device the command ran on, or None.

    Returns:
        A dict: truestar, python, platform, machine, torch, numpy, toolchain, device, gpu, kernelset.
    """
    from . import __version__

    env: Dict[str, Any] = {"truestar": __version__, "python": platform.python_version(),
                           "platform": f"{platform.system()} {platform.release()}",
                           "machine": platform.machine(), "device": device, "gpu": None}
    try:
        import numpy
        import torch

        env["torch"], env["numpy"] = torch.__version__, numpy.__version__
        if torch.cuda.is_initialized():
            env["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
    except ImportError:
        env["torch"] = env["numpy"] = None
    try:
        from . import toolchain

        env["toolchain"] = toolchain.versions()
    except Exception:  # noqa: BLE001  an environment summary never fails the command
        env["toolchain"] = None
    try:
        from . import kernelset

        rec = kernelset.record()
        env["kernelset"] = {"id": rec["id"], "effective_id": rec["effective_id"]}
    except Exception:  # noqa: BLE001
        env["kernelset"] = None
    return env


def _device(a, name: str) -> Optional[str]:
    if name == "check":
        return a.backends or "all"
    if name == "export":
        return "cpu"
    return getattr(a, "device", None)


def capture(a, argv: Sequence[str], run: Callable[[], int], root: Optional[str] = None) -> int:
    """Run a command and write its receipt to ``a.receipt``.

    Args:
        a: the parsed arguments (a.receipt is the receipt path).
        argv: the command line after `truestar`.
        run: runs the command, returns its exit code.
        root: the working folder paths are relative to (default the current one).

    Returns:
        The command's exit code (writing the receipt does not change it).
    """
    name = command_name(a)
    root = os.path.abspath(root or os.getcwd())
    ins = _inputs(a, name)
    in_hashes = {_rel(p, root)[0]: file_sha(p) for p in ins}
    _SINK.append({})
    try:
        code = run()
    finally:
        got = _SINK.pop()
    clean, outside = _relative_argv(strip_receipt(argv), root)
    outputs = []
    for dest, flags, default in _OUTPUTS[name]:
        val = getattr(a, dest, None)
        if not val:
            continue
        idx = next((i + 1 for i, t in enumerate(clean[:-1]) if t in flags), None)
        rel, inside = _rel(val, root)
        if not inside and rel not in outside:
            outside.append(rel)
        outputs.append({"flag": flags[-1], "index": idx, "path": rel, "sha256": file_sha(val),
                        "default": default if idx is None else None})
    for p in got.get("written", []):
        rel, _ = _rel(p, root)
        outputs.append({"flag": None, "index": None, "path": rel, "sha256": file_sha(p), "default": None})
    result = got.get("result")
    rpath = os.path.abspath(a.receipt)
    try:
        root_rel = os.path.relpath(root, os.path.dirname(rpath)).replace(os.sep, "/")
    except ValueError:  # the receipt on another drive than the working folder
        root_rel = None
    doc = {"format": FORMAT, "version": VERSION, "command": name, "argv": clean, "root": root_rel,
           "portable": not outside, "inputs": [{"path": k, "sha256": v} for k, v in in_hashes.items()],
           "outputs": outputs,
           "verdict": {"status": "ok" if code == 0 else ("finding" if code == 1 else "error"), "exit_code": code},
           "result": result, "result_sha256": _sha(canonical(result)),
           "environment": environment(_device(a, name) or (result or {}).get("device"))}
    doc["sha256"] = receipt_hash(doc)  # no wall clock field: the same command gives the same bytes
    os.makedirs(os.path.dirname(rpath) or ".", exist_ok=True)
    with open(rpath, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False) + "\n")
    if outside:
        print(f"truestar: receipt {a.receipt}: {', '.join(outside)} lie outside the working folder, so "
              "the receipt holds them as given and `receipt verify` needs the same paths", file=sys.stderr)
    if getattr(a, "format", "text") != "agent":
        print(f"truestar: receipt written to {a.receipt}", file=sys.stderr)
    return code


def load(path: str) -> Dict[str, Any]:
    """Read a receipt and check its own hash.

    Args:
        path: the receipt JSON.

    Returns:
        The receipt.

    Raises:
        ReceiptError: TS2470 when it is not a receipt this version reads, TS2471 when its hash is not
            its content's (the file was edited).
    """
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:
        raise ReceiptError(CODE_UNREADABLE, f"{path}: {type(exc).__name__}: {exc}") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ReceiptError(CODE_UNREADABLE, f"{path} is not a Truestar PR receipt (format "
                                            f"{doc.get('format') if isinstance(doc, dict) else None!r})")
    if doc.get("version") != VERSION or doc.get("command") not in COMMANDS:
        raise ReceiptError(CODE_UNREADABLE, f"{path}: receipt version {doc.get('version')!r} or command "
                                            f"{doc.get('command')!r} is not one this Truestar reads")
    if doc.get("sha256") != receipt_hash(doc):
        raise ReceiptError(CODE_EDITED, f"{path}: its sha256 is not the hash of its content (the file was edited)")
    if doc.get("result_sha256") != _sha(canonical(doc.get("result"))):
        raise ReceiptError(CODE_EDITED, f"{path}: its result_sha256 is not the hash of its result")
    return doc


def _root(doc: Dict[str, Any], path: str, root: Optional[str]) -> str:
    if root:
        return os.path.abspath(root)
    if doc.get("root") is None:
        return os.getcwd()
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), doc["root"]))


def _rerun_argv(doc: Dict[str, Any], tmp: str) -> List[str]:
    argv = list(doc["argv"])
    for i, o in enumerate(doc["outputs"]):
        new = os.path.join(tmp, f"out{i}_" + os.path.basename(o["path"]))
        if o["index"] is not None and o["index"] < len(argv):
            argv[o["index"]] = new
        elif o.get("default") is not None:
            flag = o["flag"]
            argv += [flag, new]
    if doc["command"] == "check":
        argv += ["--repro-dir", os.path.join(tmp, "repro")]
    return argv + ["--receipt", os.path.join(tmp, "rerun.json")]


def rerun_env() -> Dict[str, str]:
    """The environment of the rerun: this process's, with the folder holding the Truestar package that verifies
    put first on PYTHONPATH, so the rerun runs that same Truestar (a source checkout or a test tree), not another
    install the interpreter would find first.

    Returns:
        The environment variables.
    """
    from . import __file__ as pkg_init

    parent = os.path.dirname(os.path.dirname(os.path.abspath(pkg_init)))
    env = dict(os.environ)
    env["PYTHONPATH"] = parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _diff(old: Any, new: Any, prefix: str = "") -> List[str]:
    """The dotted names of the fields that differ between two JSON values."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            out += _diff(old.get(k), new.get(k), f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        out = []
        for i, (x, y) in enumerate(zip(old, new)):
            out += _diff(x, y, f"{prefix}[{i}]")
        return out
    return [] if old == new else [prefix or "(value)"]


def _flat(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """{"a": {"b": 1}} -> {"a.b": 1}."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def verify(path: str, rerun: bool = True, root: Optional[str] = None,
           timeout: float = 3600.0) -> Dict[str, Any]:
    """Check a receipt's hash and inputs, then rerun its command and compare.

    Args:
        path: the receipt JSON.
        rerun: rerun the command (default); False stops after the input hashes.
        root: the folder the command runs in (default: the one the receipt records, relative to it).
        timeout: seconds the rerun may take.

    Returns:
        A dict: status (same, inputs_changed, differs or checked), exit_code (0, 1), codes, command,
        root, input_changes {path: [receipt, now]}, result_changes (dotted field names),
        verdict [receipt, now], environment_changes {field: [receipt, now]}, rerun_stderr (tail).

    Raises:
        ReceiptError: TS2470 or TS2471 from ``load``.
    """
    doc = load(path)
    base = _root(doc, path, root)
    res: Dict[str, Any] = {"command": doc["command"], "argv": doc["argv"], "root": base, "codes": [],
                           "input_changes": {}, "result_changes": [], "environment_changes": {}}
    for i in doc["inputs"]:
        now = file_sha(os.path.join(base, i["path"]))
        if now != i["sha256"]:
            res["input_changes"][i["path"]] = [i["sha256"], now]
    if res["input_changes"]:
        res.update(status="inputs_changed", exit_code=1, codes=[CODE_INPUT_CHANGED])
        return res
    if not rerun:
        res.update(status="checked", exit_code=0)
        return res
    tmp = tempfile.mkdtemp(prefix="truestar_receipt_")
    try:
        argv = _rerun_argv(doc, tmp)
        t0 = time.perf_counter()
        try:
            p = subprocess.run([sys.executable, "-m", "truestar", *argv], cwd=base, capture_output=True, text=True,
                               timeout=timeout, stdin=subprocess.DEVNULL, env=rerun_env())
            err = p.stderr
        except subprocess.TimeoutExpired:
            err = f"the rerun timed out after {timeout:.0f} s"
        res["elapsed_s"] = round(time.perf_counter() - t0, 3)
        res["rerun_stderr"] = err[-2000:]
        new_path = os.path.join(tmp, "rerun.json")
        new = load(new_path) if os.path.isfile(new_path) else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if new is None:
        res.update(status="differs", exit_code=1, codes=[CODE_DIFFERS], verdict=[doc["verdict"], None])
        res["result_changes"] = ["(the rerun wrote no receipt)"]
        return res
    res["verdict"] = [doc["verdict"], new["verdict"]]
    res["result_changes"] = _diff(doc["result"], new["result"], "result")
    env_old, env_new = _flat(doc.get("environment") or {}), _flat(new.get("environment") or {})
    res["environment_changes"] = {k: [env_old.get(k), env_new.get(k)] for k in sorted(set(env_old) | set(env_new))
                                  if env_old.get(k) != env_new.get(k)}
    same = (doc["verdict"] == new["verdict"] and doc["result_sha256"] == new["result_sha256"])
    res.update(status="same" if same else "differs", exit_code=0 if same else 1,
               codes=[] if same else [CODE_DIFFERS])
    return res


# --------------------------------------------------------------------------- Markdown


def _short(h: Optional[str]) -> str:
    return f"`{h[:16]}`" if h else "missing"


def headline(doc: Dict[str, Any]) -> str:
    """One line saying what the command found, from its result.

    Args:
        doc: a receipt.

    Returns:
        The line, without Markdown.
    """
    r, cmd, code = doc.get("result") or {}, doc["command"], doc["verdict"]["exit_code"]
    if cmd == "check":
        bk = ", ".join(f"{b['name']} {b['status']}" for b in r.get("backends", []))
        return f"check {str(r.get('status', 'error')).upper()}" + (f" ({bk})" if bk else "")
    if cmd == "certify":
        if "same_bits" in r:
            return f"certificate rerun: {'same bits' if r['same_bits'] else 'other bits'}, digest {str(r.get('digest'))[:16]}"
        return (f"{r.get('runs')} runs: {'same bits' if r.get('bit_equal') else 'different bits'}"
                + (f", digest {str(r.get('digest'))[:16]}" if r.get("digest") else ""))
    if cmd == "bits record":
        return f"bits recorded, fingerprint {str(r.get('fingerprint'))[:16]} ({r.get('engine')} on {r.get('device')})"
    if cmd == "bits check":
        return f"bits {str(r.get('bits_status', 'error')).upper()}, fingerprint {str(r.get('current'))[:16]}"
    if cmd == "export":
        if r.get("program_hash"):
            return f"export verified, program hash {r['program_hash'][:16]}"
        return f"export to {r.get('to')}: {r.get('status', 'error')}"
    return f"exit {code}"


def render_markdown(doc: Dict[str, Any], receipt_path: str = "receipt.json") -> str:
    """A receipt as Markdown to paste into a pull request.

    Args:
        doc: a receipt (from ``load``).
        receipt_path: the path the verify line names.

    Returns:
        The Markdown text.
    """
    v, env = doc["verdict"], doc.get("environment") or {}
    mark = {"ok": "PASS", "finding": "FINDING", "error": "ERROR"}.get(v["status"], v["status"])
    cmd = " ".join(["truestar", *doc["argv"]])
    ks = env.get("kernelset") or {}
    lines = [f"### Truestar receipt: {mark}", "", f"`{cmd}`", "",
             f"**{headline(doc)}** (exit {v['exit_code']})", "",
             "| field | value |", "|---|---|",
             f"| result sha256 | {_short(doc['result_sha256'])} |",
             f"| truestar | {env.get('truestar')} |",
             f"| torch | {env.get('torch')} |",
             f"| python | {env.get('python')} |",
             f"| platform | {env.get('platform')} {env.get('machine')} |",
             f"| device | {env.get('device')}" + (f" ({env['gpu']})" if env.get("gpu") else "") + " |",
             f"| kernel set | {_short(ks.get('effective_id'))} |", ""]
    if doc["inputs"]:
        lines += ["| input | sha256 |", "|---|---|"]
        lines += [f"| `{i['path']}` | {_short(i['sha256'])} |" for i in doc["inputs"]]
        lines.append("")
    written = [o for o in doc["outputs"] if o["sha256"]]
    if written:
        lines += ["| written | sha256 |", "|---|---|"]
        lines += [f"| `{o['path']}` | {_short(o['sha256'])} |" for o in written]
        lines.append("")
    lines += [f"Check it: `truestar receipt verify {receipt_path}` reruns the command and compares "
              f"(receipt {_short(doc['sha256'])}).", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- command line


def add_flag(p) -> None:
    """Add --receipt PATH to a command's parser.

    Args:
        p: the argparse parser of check, certify, bits record, bits check or export.
    """
    p.add_argument("--receipt", metavar="PATH", default=None,
                   help="also write a PR receipt here: command, input and output hashes, verdict, "
                        "environment (docs/RECEIPTS.md)")


def add_parser(sub) -> None:
    """`truestar receipt verify|render`.

    Args:
        sub: the argparse subparsers object.
    """
    p = sub.add_parser("receipt", help="verify a PR receipt by rerunning its command, or render it as "
                                       "Markdown (docs/RECEIPTS.md)")
    s2 = p.add_subparsers(dest="receipt_cmd", required=True)
    v = s2.add_parser("verify", help="check the receipt's hash and inputs, rerun its command and compare")
    v.add_argument("receipt", help="the receipt JSON")
    v.add_argument("--no-rerun", action="store_true", help="stop after the hash and the input hashes")
    v.add_argument("--root", default=None, help="the folder the command runs in (default: the one "
                                                "the receipt records)")
    v.add_argument("--timeout", type=float, default=3600.0, help="seconds the rerun may take (default 3600)")
    _add_json_out(v, help="also write the agent JSON here")
    v.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    r = s2.add_parser("render", help="the receipt as Markdown for a pull request")
    r.add_argument("receipt", help="the receipt JSON")
    r.add_argument("-o", "--output", default=None, help="write the Markdown here (default: print it)")


def run_cli(a) -> int:
    """Run `truestar receipt verify` or `truestar receipt render`.

    Args:
        a: the parsed arguments.

    Returns:
        The exit code: 0 the same (or rendered), 1 a difference, 2 an unreadable or edited receipt.
    """
    from .agent import _envelope, dumps, error_to_agent

    agent = getattr(a, "format", "text") == "agent"
    try:
        if a.receipt_cmd == "render":
            text = render_markdown(load(a.receipt), a.receipt.replace(os.sep, "/"))
            if a.output:
                with open(a.output, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
            else:
                print(text)
            return 0
        res = verify(a.receipt, rerun=not a.no_rerun, root=a.root, timeout=a.timeout)
    except ReceiptError as exc:
        if agent:
            d = error_to_agent(exc.code, str(exc), None)
            d["command"] = f"receipt {a.receipt_cmd}"
            print(dumps(d))
        else:
            print(f"error {exc}", file=sys.stderr)
        return 2
    env = _envelope("ok" if res["exit_code"] == 0 else "divergent", res["exit_code"])
    env["command"] = "receipt verify"
    env.update({k: v for k, v in res.items() if k not in ("exit_code", "status")})
    env["receipt_status"] = res["status"]   # same, checked, inputs_changed or differs
    if agent:
        print(dumps(env))
    else:
        print(_text(res))
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(dumps(env))
    return res["exit_code"]


def _text(res: Dict[str, Any]) -> str:
    head = {"same": "SAME: the rerun gives the receipt's verdict and result",
            "checked": "CHECKED: hash and inputs match (not rerun)",
            "inputs_changed": f"INPUTS CHANGED [{CODE_INPUT_CHANGED}]: not rerun",
            "differs": f"DIFFERS [{CODE_DIFFERS}]: the rerun's verdict or result is not the receipt's"}[res["status"]]
    lines = [f"truestar receipt verify: {head}", f"  command: truestar {' '.join(res['argv'])}"]
    for p, (old, new) in res["input_changes"].items():
        lines.append(f"  input {p}: {str(old)[:16]} in the receipt, {str(new)[:16] if new else 'missing'} now")
    if res.get("verdict") and res["verdict"][0] != res["verdict"][1]:
        lines.append(f"  verdict: {res['verdict'][0]} in the receipt, {res['verdict'][1]} now")
    for f in res["result_changes"][:20]:
        lines.append(f"  changed: {f}")
    for k, (old, new) in res["environment_changes"].items():
        lines.append(f"  environment {k}: {old} in the receipt, {new} now")
    tail = (res.get("rerun_stderr") or "").strip()
    if res["status"] == "differs" and tail:
        lines.append("  rerun stderr (last line): " + tail.splitlines()[-1][:300])
    return "\n".join(x for x in lines if x)


__all__ = ["FORMAT", "VERSION", "ReceiptError", "capture", "note", "load", "verify", "render_markdown", "headline",
           "canonical", "file_sha", "strip_receipt", "rerun_env", "environment", "command_name", "add_flag", "add_parser",
           "run_cli"]
