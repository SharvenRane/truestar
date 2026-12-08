"""Run one benchmark script inside the bench gate of the fair benchmark spec (docs/BENCHMARKING.md).

    PYTHONPATH=src python scripts/bench_run.py --result OUT.json -- scripts/bench_cpu.py --json OUT.json
    PYTHONPATH=src python scripts/bench_run.py --result OUT.json -- tools/fpstrict_run.py on scripts/bench_x.py ...

Every row of a gate pass starts through this harness. It

1. refuses to start (exit status benchspec.REFUSE_EXIT, a clear message, nothing written) when the
   GPU is more than benchspec.IDLE_UTIL percent busy or another process holds it (nvidia-smi; the
   bench's own processes excluded), after waiting up to TRUESTAR_BENCH_SETTLE_S seconds for idle;
2. moves an OUT.json left by an earlier run aside (NAME.prev-<time>-<nonce>.json) and gives this run a
   nonce (benchspec.NONCE_ENV, recorded in every environment of the run);
3. runs the script in a child process of the same interpreter that pins TF32 off ONCE (cuBLAS and
   cuDNN flags, float32 matmul precision 'highest') before the script's first line, records the
   spec's environment (versions, flags, clock lock, GPU sample) right before it and, after an end of
   run idle check (benchspec.end_check), right after it, and sets the gate for the script and its own
   children: every truestar_bench_stop.Row and every benchspec.gate_case then repeats the refusal
   check at its own start and RECORDS the flags it runs under (never changes them: a TF32 row keeps
   the TF32 setting its script made, and declares it);
4. writes OUT.json as ONE JSON object: the script's own object (only if written during this run), or
   its list / JSON lines / printed JSON rows under ``rows``, plus ``benchspec`` (environment before
   and after, preflight, end check, run nonce, gate entry, exit status) and a compact ``gate_env`` in
   every row (clock lock, versions, harness start flags, run nonce).

A row refused inside the script (a later Row, a case, or a case child: exit status REFUSE_EXIT, the
refusal message in the output, or a row recording "exit code 69") ends the run with REFUSE_EXIT, and
the harness removes whatever the script wrote to OUT.json during this run. A script that writes no
file and prints no rows leaves no OUT.json (exit status 1 when the script itself exited 0).
``--out NAME.spec.json`` still writes the older sidecar (the environment next to an unchanged result
file).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchspec  # noqa: E402

RUNNERS = ("fpstrict_run.py", "bench_run.py")


def bench_script(cmd) -> str:
    """The benchmark script of a command line: the last .py before the first option, skipping runners
    (``tools/fpstrict_run.py on scripts/bench_x.py --json a`` is bench_x.py)."""
    name = None
    for tok in cmd:
        if tok.startswith("-"):
            break
        if tok.endswith(".py") and os.path.basename(tok) not in RUNNERS:
            name = os.path.basename(tok)
    return name or os.path.basename(cmd[0])


def _json_rows(text: str) -> list:
    """JSON objects printed one per line (a ``RESULT `` prefix is allowed)."""
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("RESULT "):
            s = s[len("RESULT "):].strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                rows.append(json.loads(s))
            except ValueError:
                pass
    return rows


def one_object(path: str, printed: list) -> dict:
    """The result as one JSON object: the file's object as it is, a list or JSON lines under ``rows``,
    and without a file the rows the script printed."""
    obj = None
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        try:
            obj = json.loads(text)
        except ValueError:
            obj = _json_rows(text)
    if isinstance(obj, dict):
        doc = obj
        if printed and "printed_rows" not in doc:
            doc["printed_rows"] = printed
    elif isinstance(obj, list):
        doc = {"rows": obj}
    elif obj is None:
        doc = {"rows": list(printed)}
    else:
        doc = {"rows": [obj]}
    return doc


def compact_env(env) -> dict:
    """What every row carries next to its numbers (the full record is in ``benchspec``)."""
    env = env or {}
    flags = env.get("flags") or {}
    engines = {k: env[k] for k in benchspec.ENGINE_VERSION_KEYS if k in env}   # 04-35
    return {**engines, "clock_lock_mhz": env.get("clock_lock_mhz"), "torch": env.get("torch"),
            "triton": env.get("triton"), "cuda_runtime": env.get("cuda_runtime"),
            "driver": env.get("driver"), "gpu": env.get("gpu"), "git_commit": env.get("git_commit"),
            "matmul.allow_tf32": flags.get("matmul.allow_tf32"),
            "cudnn.allow_tf32": flags.get("cudnn.allow_tf32"),
            "float32_matmul_precision": flags.get("float32_matmul_precision"),
            "run_nonce": (env.get("truestar_switches") or {}).get(benchspec.NONCE_ENV)}


def _tag_rows(doc: dict, env) -> None:
    rows = doc.get("rows")
    if isinstance(rows, list):
        for r in rows:
            if isinstance(r, dict):
                r.setdefault("gate_env", compact_env(env))


def _write_json(path: str, doc) -> None:
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, default=str)
    os.replace(tmp, path)


def child(envfile: str, cmd) -> int:
    """The script's own process: pin TF32, record the environment, run the script, record again."""
    import runpy
    sys.argv = list(cmd)
    sys.path.insert(0, os.path.dirname(os.path.abspath(cmd[0])))
    benchspec.register_gate_process()
    pinned = benchspec.pin_fp32()       # once, here; rows never change the flags afterwards
    os.environ[benchspec.PINNED_PID_ENV] = str(os.getpid())
    rec = {"env_start": benchspec.environment(), "tf32_pinned_off": pinned is not None}
    _write_json(envfile, rec)
    code = 0
    try:
        runpy.run_path(cmd[0], run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        rec["end_check"] = benchspec.end_check()   # the bench's own load drained, then idle and unshared?
        rec["env_end"] = benchspec.environment()
        _write_json(envfile, rec)
    return code


def set_aside(path: str, nonce: str) -> None:
    """Move a result file left by an earlier run to NAME.prev-<time>-<nonce>.json before the script
    starts (kept, never deleted): a script that writes nothing, or appends JSON lines, cannot pass the
    old rows off as this run's."""
    if os.path.exists(path):
        stem, ext = os.path.splitext(path)
        old = f"{stem}.prev-{time.strftime('%Y%m%d%H%M%S')}-{nonce[:8]}{ext or '.json'}"
        os.replace(path, old)
        print(f"[benchgate] an earlier result was moved aside: {old}", file=sys.stderr, flush=True)


def _written_since(path: str, start_ns: int) -> bool:
    """The file exists and was modified after the run started (2 s of slack for coarse file times)."""
    try:
        return os.stat(path).st_mtime_ns >= start_ns - 2_000_000_000
    except OSError:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--result", help="the script's result file, rewritten as one stamped JSON object")
    ap.add_argument("--out", help="also write the older sidecar NAME.spec.json")
    ap.add_argument("--exec", dest="exec_envfile", help=argparse.SUPPRESS)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- script.py [args]")
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("give the script after --")
    if a.exec_envfile:
        return child(a.exec_envfile, cmd)
    if not (a.result or a.out):
        ap.error("give --result (and or --out)")
    script = bench_script(cmd)
    os.environ[benchspec.GATE_SCRIPT_ENV] = script
    benchspec.register_gate_process()
    try:
        pre = benchspec.preflight()
    except benchspec.GpuBusy:
        return benchspec.REFUSE_EXIT
    pre["tf32_pinned_off"] = True
    nonce = uuid.uuid4().hex
    os.environ[benchspec.NONCE_ENV] = nonce      # recorded in every environment of this run
    if a.result:
        set_aside(a.result, nonce)               # R21-M2: an older file can never pass as this run's
    run_start_ns = time.time_ns()
    fd, envfile = tempfile.mkstemp(prefix="benchgate_", suffix=".json")
    os.close(fd)
    log = os.path.splitext(a.result or a.out)[0] + ".log"
    rows = []
    t0 = time.perf_counter()
    try:
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--exec", envfile, "--"] + cmd,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            rc = p.wait()
        with open(log, encoding="utf-8") as f:
            text = f.read()
        rows = _json_rows(text)
        written = bool(a.result) and _written_since(a.result, run_start_ns)
        refused = rc == benchspec.REFUSE_EXIT or benchspec.REFUSE_MARK in text
        if not refused and written:      # R21-M3: a case child refused and the script carried on
            refused = bool(benchspec._refused_rows(one_object(a.result, rows)))
        if not refused and rows:
            refused = bool(benchspec._refused_rows({"rows": rows}))
        if refused:
            if a.result and os.path.exists(a.result):
                os.remove(a.result)   # a row refused mid run: nothing of this run stays as a result
            print(f"[benchgate] {script}: a row refused to start (busy or shared GPU; exit status {rc}); "
                  "no result written", file=sys.stderr, flush=True)
            return benchspec.REFUSE_EXIT
        try:
            with open(envfile, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            rec = {}
    finally:
        try:
            os.remove(envfile)
        except OSError:
            pass
    start, end = rec.get("env_start"), rec.get("env_end")
    spec = {"version": benchspec.SPEC_VERSION, "script": script, "argv": cmd[1:],
            "env": start, "env_start": start, "env_end": end, "preflight": pre,
            "end_check": rec.get("end_check"),
            "tf32_pinned_off": bool(rec.get("tf32_pinned_off")),
            "gate": benchspec._gate_json(script), "exit_status": rc, "run_nonce": nonce,
            "result_written_this_run": written if a.result else None,
            "wall_s": round(time.perf_counter() - t0, 3)}
    if a.result:
        if not written and not rows:
            print(f"[benchgate] {script}: the script wrote no result file and printed no rows in this run; "
                  "nothing written", file=sys.stderr, flush=True)
            if a.out:
                _write_json(a.out, {"benchspec": spec, "printed_rows": rows})
            return rc or 1
        doc = one_object(a.result if written else None, rows)
        spec["result_written_this_run"] = True   # the script's file (newer than the run start) or its printed rows
        spec["rows_from"] = "file" if written else "printed"
        doc["benchspec"] = spec
        _tag_rows(doc, start)
        _write_json(a.result, doc)
    if a.out:
        _write_json(a.out, {"benchspec": spec, "printed_rows": rows})
    return rc


if __name__ == "__main__":
    sys.exit(main())
