"""Shared timing, row record and gate plumbing of the scoring v2 three framework benches
(scripts/bench_v2_s4.py, bench_v2_s5.py, bench_v2_s6.py; the v2 scoring method).

A v2 group script runs in two ways:

* one framework (``--framework truestar|torch|jax``): times that framework's sides and appends JSON
  lines to ``--out``;
* the gate pass (no ``--framework``): run through scripts/bench_run.py, it starts one child process per
  framework (JAX in its own interpreter, ``--jax-python`` or V2_JAX_PYTHON), each child appends its rows,
  and the script writes all of them to ``--out``. bench_run.py turns that file into one stamped JSON
  object, so ``benchspec.py --check`` sees every side of a row (Truestar, the PyTorch baselines its
  kind requires, JAX) in one file under one environment, clock lock and run nonce.

Inside the gate every timed side starts with ``benchspec.gate_case`` (refuses a busy or shared GPU,
records the precision flags), and the record is kept with the side's row as ``preflight``. A side's raw
round values are kept as ``raw`` (what benchspec reads) next to ``rounds``.

Every framework is timed the same way so no side gets a different clock:

* warmup calls (compile, autotune, graph capture all happen here and are never timed);
* ROUNDS rounds, each of REPS reps; one rep = INNER back to back calls ended by ONE device sync,
  divided by INNER (INNER is chosen once per side so a rep lasts at least MIN_REP_MS, capped at 200);
* a round's value is the median of its reps; the side's time is the median of the round values.

That is the official shape (rounds 5 x reps 5). Row records are JSON lines (one per side):

    {"group", "set", "row", "class", "framework", "side", "ms", "rounds": [...], "inner", "reps",
     "error" (only when the side failed or refused), "check" (optional sanity numbers), "versions",
     "flags", "notes"}

``set``: "ts" Truestar contributed row, "pt" PyTorch favoured, "jx" JAX favoured (SCORING_V2.md 2.3).
``class``: "default" or "deterministic" (2.4). ``ms`` is a time, except A2 rows where it is peak MiB
(``unit`` says which).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchspec  # noqa: E402

FRAMEWORKS = ("truestar", "torch", "jax")
_PENDING = {"preflight": None}   # the gate record of the side being timed, kept with its row

ROUNDS = int(os.environ.get("V2_ROUNDS", "5"))
REPS = int(os.environ.get("V2_REPS", "5"))
MIN_REP_MS = float(os.environ.get("V2_MIN_REP_MS", "20"))
WARMUP = int(os.environ.get("V2_WARMUP", "5"))
SMOKE = os.environ.get("V2_SMOKE") == "1"
if SMOKE:
    ROUNDS, REPS, MIN_REP_MS, WARMUP = 2, 2, 2.0, 2


def gate_case(label="v2 side"):
    """Inside the gate: refuse a busy or shared GPU before a side is timed (benchspec.GpuBusy, a
    SystemExit, so no ``except Exception`` turns it into a failed row) and keep the record for the
    side's row. Outside the gate: nothing."""
    _PENDING["preflight"] = benchspec.gate_case(label)
    return _PENDING["preflight"]


def timed(call, sync, inner=None, warmup=None):
    """(median ms per call, list of round medians, inner). ``call()`` runs one step, ``sync(out)``
    waits for the device (out = the last call's return value). Inside the gate the side's preflight
    runs first (gate_case), before warmup and compile."""
    gate_case()
    w = WARMUP if warmup is None else warmup
    out = None
    for _ in range(max(1, w)):
        out = call()
    sync(out)
    if inner is None:
        t0 = time.perf_counter()
        out = call()
        sync(out)
        one = (time.perf_counter() - t0) * 1e3
        inner = int(min(200, max(1, MIN_REP_MS / max(one, 1e-3))))
    rounds = []
    for _ in range(ROUNDS):
        reps = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            for _ in range(inner):
                out = call()
            sync(out)
            reps.append((time.perf_counter() - t0) * 1e3 / inner)
        rounds.append(statistics.median(reps))
    return statistics.median(rounds), rounds, inner


def variance(rounds):
    """The spread of a side's round values (information for the reader of a result; benchspec --check
    does not gate on it): n, the median, cv (sample standard deviation over the mean) and rel_range
    ((max - min) over the median), both as fractions. None for an empty or non numeric list."""
    vals = [float(v) for v in (rounds or []) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not vals:
        return None
    med = statistics.median(vals)
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"n": len(vals), "median": med, "cv": (sd / mean) if mean else None,
            "rel_range": ((max(vals) - min(vals)) / med) if med else None}


def torch_sync(_out=None):
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def jax_sync(out):
    import jax
    jax.block_until_ready(out)


def loaded_libs():
    """Paths of the CUDA math libraries this process actually mapped (proves which cuDNN / cuBLAS ran),
    plus LD_LIBRARY_PATH as the process saw it."""
    libs = set()
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
            for line in f:
                p = line.split()[-1] if line.strip() else ""
                if any(k in p for k in ("libcudnn", "libcublas", "libnccl", "libcudart")):
                    libs.add(p)
    except OSError:
        pass
    return {"LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"), "mapped": sorted(libs)}


def versions(framework):
    v = {"python": platform.python_version(), "machine": platform.machine(), "libs": loaded_libs()}
    if framework in ("torch", "truestar"):
        import torch
        v["torch"] = torch.__version__
        v["cuda"] = torch.version.cuda
        try:
            v["cudnn"] = torch.backends.cudnn.version()
        except Exception:  # noqa: BLE001
            pass
        try:
            import triton
            v["triton"] = triton.__version__
        except Exception:  # noqa: BLE001
            pass
        if torch.cuda.is_available():
            v["gpu"] = torch.cuda.get_device_name()
    if framework == "truestar":
        import truestar
        v["truestar"] = getattr(truestar, "__version__", None)
        v["truestar_commit"] = os.environ.get("V2_TRUESTAR_COMMIT")
    if framework == "jax":
        import jax
        import jaxlib
        v["jax"] = jax.__version__
        v["jaxlib"] = jaxlib.__version__
        try:
            from importlib.metadata import version as _ver
            for p in ("jax-cuda13-plugin", "jax-cuda13-pjrt", "jax-cuda12-plugin", "jax-cuda12-pjrt"):
                try:
                    v[p] = _ver(p)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        v["device"] = str(jax.devices()[0].device_kind)
        v["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "")
        v["jax_default_matmul_precision"] = str(jax.config.jax_default_matmul_precision)   # None = per dtype default
    return v


class Out:
    """Writes row records as JSON lines to ``path`` and echoes them to stdout."""

    def __init__(self, path, group, framework):
        self.path, self.group, self.framework = path, group, framework
        self.f = open(path, "a", encoding="utf-8")
        self._v = None

    def v(self):
        if self._v is None:
            try:
                self._v = versions(self.framework)
            except Exception as e:  # noqa: BLE001
                self._v = {"unreadable": repr(e)}   # not an arm error: the side itself ran
        return self._v

    def row(self, set_, row, cls, side, ms=None, rounds=None, inner=None, error=None, unit="ms", **extra):
        rec = {"group": self.group, "set": set_, "row": row, "class": cls, "framework": self.framework,
               "side": side, "unit": unit, "ms": ms, "rounds": rounds, "inner": inner, "reps": REPS,
               "versions": self.v()}
        ll = loaded_libs()
        rec["cuda_libs"] = {"LD_LIBRARY_PATH": ll["LD_LIBRARY_PATH"],
                            "mapped": [p for p in ll["mapped"] if "cudnn" in p or "cublas" in p][:12]}
        if rounds is not None:
            rec["raw"] = list(rounds)          # the samples benchspec reads (one value per round)
            rec["variance"] = variance(rounds)  # information only: benchspec --check does not read it
        if _PENDING["preflight"] is not None:
            rec["preflight"] = _PENDING["preflight"]
            _PENDING["preflight"] = None
        if error is not None:
            rec["error"] = str(error)[:800]
        rec.update(extra)
        line = json.dumps(rec, default=str)
        self.f.write(line + "\n")
        self.f.flush()
        print("V2ROW " + line, flush=True)
        return rec

    def run(self, set_, row, cls, side, build, sync, unit="ms", **extra):
        """build() -> call (a zero arg step). Times it; any exception becomes an error row."""
        try:
            call = build()
            ms, rounds, inner = timed(call, sync)
            return self.row(set_, row, cls, side, ms=ms, rounds=rounds, inner=inner, unit=unit, **extra)
        except SystemExit:
            raise
        except BaseException as e:  # noqa: BLE001 (a failed or refused side is a LOSS row, not a crash)
            tb = traceback.format_exc()
            print(tb[-2000:], file=sys.stderr, flush=True)
            return self.row(set_, row, cls, side, error=f"{type(e).__name__}: {e}", unit=unit, **extra)


# ------------------------------------------------------------------- memory and process isolation
# JAX preallocates 75% of the card by default (docs.jax.dev gpu_memory_allocation); a JAX user whose row
# needs more raises the pool with XLA_PYTHON_CLIENT_MEM_FRACTION (newer jax also reads XLA_CLIENT_MEM_FRACTION;
# jax 0.12.1 refuses the two together and then falls back to the CPU, so only one is ever set). The bench gives
# the JAX child 0.95 (on the L40S a 43.4 GB pool, where the default 0.75 gives 35.8 GB): JAX is alone on the GPU
# in its own process, and the rest is left to the CUDA libraries' own workspaces. A caller's value wins.
JAX_MEM_FRACTION = "0.95"
JAX_MEM_NAMES = ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_CLIENT_MEM_FRACTION")
JAX_ALLOCATOR_NAMES = JAX_MEM_NAMES + ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR")


def jax_memory_env(default=JAX_MEM_FRACTION):
    """The JAX pool fraction, set before jax is imported: the caller's value under either name, else
    ``default`` under XLA_PYTHON_CLIENT_MEM_FRACTION alone. Returns the value in force."""
    for n in JAX_MEM_NAMES:
        if os.environ.get(n):
            return os.environ[n]
    os.environ[JAX_MEM_NAMES[0]] = default
    return default


def jax_on_gpu(jax):
    """A GPU group's JAX child stops when JAX is not on the GPU (jax 0.12.1 falls back to the CPU with only a
    warning, for example when the GPU backend cannot take its pool): CPU times are not this row's."""
    d = jax.devices()[0]
    if d.platform != "gpu":
        raise SystemExit(f"JAX is on {d.platform}, not the GPU (allocator settings {jax_memory_flags()}): "
                         "this JAX child writes no row")
    return d


def jax_memory_flags():
    """The JAX allocator settings in force, for a side's flags."""
    return {n: os.environ[n] for n in JAX_ALLOCATOR_NAMES if os.environ.get(n)}


SPANS = ("all", "short")
LONG_ROW_NOTE = "own process (long row)"
SHORT_ROWS_NOTE = "one process for the short rows"


def row_process_commands(base, long_keys, short=True):
    """One framework child split for isolation, the same for every framework: one process for the short
    rows (``--span short``), then one process per long row (``--row-key``), so a long row starts on a
    fresh allocator with nothing of an earlier row alive."""
    cmds = [list(base) + ["--span", "short"]] if short else []
    return cmds + [list(base) + ["--row-key", k] for k in long_keys]


def run_row_processes(cmds, run=subprocess.call):
    """Runs the row processes one after the other; a refused one refuses the run (benchspec.check_child).
    Returns the first nonzero exit status, else 0."""
    if os.environ.get(benchspec.GATE_ENV) == "1":
        benchspec.register_gate_process()
    rc = 0
    for cmd in cmds:
        r = run(cmd)
        benchspec.check_child(r, " ".join([os.path.basename(cmd[1])] + list(cmd[2:])))
        rc = rc or r
    return rc


def row_wanted(span, row_key, key, long):
    """Whether a row process takes the row ``key`` (``long``: it is a long row)."""
    if row_key:
        return key == row_key
    if span == "short":
        return not long
    return True


def orchestrating(argv) -> bool:
    """True when a v2 group script was started without ``--framework``: the gate pass of all three."""
    return not any(a == "--framework" or a.startswith("--framework=") for a in argv[1:])


def child_command(python, script, framework, sets, out, rows=None):
    """The command line of one framework's child process."""
    cmd = [python, script, "--framework", framework, "--sets", sets, "--out", out]
    if rows:
        cmd += ["--rows", rows]
    return cmd


def merge_rows(paths, out):
    """Append the JSON lines of every child file to ``out`` in order; returns the number of rows."""
    n = 0
    with open(out, "a", encoding="utf-8") as f:
        for p in paths:
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as g:
                for line in g:
                    if line.strip():
                        f.write(line if line.endswith("\n") else line + "\n")
                        n += 1
    return n


def orchestrate(script, argv=None, run=subprocess.call) -> int:
    """The gate pass of one v2 group: one child process per framework, in order, each writing its own
    JSON lines; then every row goes to ``--out``. A child the gate refused (benchspec.REFUSE_EXIT)
    refuses the whole run (benchspec.check_child raises GpuBusy), so bench_run.py writes no result. A
    child that fails otherwise leaves its rows out, and benchspec names the sides that are missing."""
    ap = argparse.ArgumentParser(description="scoring v2 gate pass: every framework of one group")
    ap.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    ap.add_argument("--jax-python", default=os.environ.get("V2_JAX_PYTHON") or sys.executable,
                    help="the interpreter of the JAX environment (JAX runs in its own venv)")
    ap.add_argument("--sets", default="pt,jx")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.environ.get(benchspec.GATE_ENV) == "1":
        benchspec.register_gate_process()     # the children count this process as the bench's own
    if os.path.exists(a.out):
        os.remove(a.out)                 # bench_run.py moved an older result aside already
    tmp = tempfile.mkdtemp(prefix="v2gate_")
    parts, codes = [], {}
    try:
        for fw in a.frameworks.split(","):
            if fw not in FRAMEWORKS:
                raise SystemExit(f"unknown framework {fw!r} (one of {', '.join(FRAMEWORKS)})")
            part = os.path.join(tmp, f"{fw}.jsonl")
            py = a.jax_python if fw == "jax" else sys.executable
            rc = run(child_command(py, script, fw, a.sets, part, a.rows))
            benchspec.check_child(rc, f"{os.path.basename(script)} --framework {fw}")
            codes[fw] = rc
            parts.append(part)
        n = merge_rows(parts, a.out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)    # the children's part files live only for this pass
    print(f"v2 gate pass: {n} rows from {', '.join(f'{k} rc {v}' for k, v in codes.items())}", flush=True)
    return 0 if n and all(c == 0 for c in codes.values()) else 1
