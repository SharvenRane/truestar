"""The cost table of the request log and of standalone verify, measured on this machine.

For each cell (ops in the program, rows, width) ``measure_cell`` writes a log of one request of
``chain_spec(ops, width)`` on ``device`` (the worker: "cpu" or "cuda[:i]"), then measures, as medians
over ``repeats``, with every verify replaying on ``verify_device`` (the auditor, default the same):

* the request line's bytes (inputs inline) and the input bytes alone;
* ``first_record_s``: the first record at this shape in the process (kernel compile and Truestar's
  float64 first call check at the new shape included), then ``record_s``: the worker's same bits
  run plus the commitment (warm kernels);
* ``verify_cold_s``: the first verify in this process, program build and kernel compile included,
  and ``verify_fresh_s`` the same in a fresh process (no kernel compiled before it);
* ``verify_agree_s``: a verify that agrees (warm), the full replay;
* ``verify_diverge_s``: a verify of the same request with one ulp of one element changed at the
  middle op (warm): replay, bisection and the one op CPU rerun; its ``rounds``, ``hashes`` and
  ``referee_s`` (the one op rerun alone);
* ``peak_rss_mb``: the peak resident memory of a fresh process that imports truestar, verifies the
  log once and exits, and ``base_rss_mb`` of one that only imports (Linux and macOS; None elsewhere);
  ``peak_gpu_mb``: the peak CUDA memory torch's allocator held in that process (None for a CPU replay).
* ``honest_replay``: "agree", or where the replay of the honest request diverged when it runs on
  another device than the recording (a cross device bit difference; the divergent request is then
  named at the earlier of that op and the changed one).

``truestar referee cost`` prints the table (docs/REFEREE.md has the measured one).
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_CELLS = ((4, 64, 1000), (16, 64, 1000), (64, 64, 1000), (16, 1024, 1000), (16, 4096, 4096))


def _median(xs: Sequence[float]) -> float:
    return float(statistics.median(xs))


def _child(code: str) -> Optional[Dict[str, float]]:
    """Peak RSS in MB (key "rss") of a fresh python process running ``code``, plus every "KEY value"
    line it prints; None without ``resource``."""
    try:
        import resource  # noqa: F401  (not on Windows)
    except ImportError:
        return None
    # Linux keeps ru_maxrss across exec, so a child started from a big parent reports the parent's
    # peak; VmHWM belongs to the new process image. macOS reports ru_maxrss in bytes.
    wrapper = ("import resource, sys\n" + code + "\n"
               "r = None\n"
               "try:\n"
               "    for ln in open('/proc/self/status'):\n"
               "        if ln.startswith('VmHWM:'):\n"
               "            r = int(ln.split()[1]) / 1024\n"
               "except OSError:\n"
               "    pass\n"
               "if r is None:\n"
               "    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
               "    r = m / (1024 * 1024) if sys.platform == 'darwin' else m / 1024\n"
               "print('RSS', r)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run([sys.executable, "-c", wrapper], capture_output=True, text=True, env=env, timeout=1800)
    got = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isupper():
            got[parts[0].lower()] = float(parts[1])
    if "rss" in got:
        return got
    raise RuntimeError(f"memory probe failed (rc {out.returncode}): {out.stderr[-2000:]}")


def measure_cell(n_ops: int, rows: int, width: int, repeats: int = 3, memory: bool = True,
                 workdir: Optional[str] = None, device: str = "cpu",
                 verify_device: Optional[str] = None, dtype: str = "float32") -> Dict[str, Any]:
    """One row of the cost table (see the module docstring).

    Args:
        n_ops: ops in the program.
        rows: rows of the input.
        width: the program's width.
        repeats: timed repeats per measurement (the median is reported).
        memory: also measure peak RSS in fresh processes.
        workdir: where the logs are written, default a temporary folder.
        device: where the request is recorded (the worker), "cpu" or "cuda[:i]".
        verify_device: where every verify replays (the auditor), default ``device``.
        dtype: the chain's input dtype (float32, float16 or bfloat16).
    """
    import torch

    from ..fingerprint.models import portable_normal
    from .core import trace
    from .log import RequestLog, one_ulp
    from .spec import build, chain_spec
    from .verify import verify_log

    vdev = verify_device or device
    sync = _syncer(device, vdev)
    tmp = workdir or tempfile.mkdtemp(prefix="ts_referee_cost_")
    spec = chain_spec(n_ops, width, dtype)
    x = {"x": portable_normal(n_ops, 0, (rows, width)).to(getattr(torch, dtype))}
    tag = f"{n_ops}_{rows}_{width}_{device.replace(':', '')}_{dtype}"
    good, bad = os.path.join(tmp, f"good_{tag}.jsonl"), os.path.join(tmp, f"bad_{tag}.jsonl")
    for p in (good, bad):
        for q in (p, p + ".data"):
            if os.path.isfile(q):
                os.remove(q)
    t0 = time.perf_counter()
    RequestLog(good, inline_limit=1 << 62).record(spec, x, device, request_id="q")
    sync()
    first_record = time.perf_counter() - t0
    RequestLog(bad, inline_limit=1 << 62).record(spec, x, device, request_id="q", tamper=one_ulp(n_ops // 2))
    with open(good, encoding="utf-8") as fh:
        line_bytes = len(fh.read().splitlines()[-1].encode("utf-8"))
    input_bytes = sum(t.numel() * t.element_size() for t in x.values())

    t0 = time.perf_counter()
    (cold,) = verify_log(good, vdev)
    sync()
    verify_cold = time.perf_counter() - t0
    # on the recording device an honest request must agree; across devices the table records what
    # the replay found (an honest request that diverges is a cross device bit difference, docs/REFEREE.md)
    same = vdev == device
    assert cold.status == "agree" or not same, cold.text()

    prog = build(spec)
    trace(prog, x, device)  # compile this program object's kernels once
    rec, agree, div = [], [], []
    last = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        trace(prog, x, device)
        sync()
        rec.append(time.perf_counter() - t0)
    for _ in range(repeats):
        t0 = time.perf_counter()
        (r,) = verify_log(good, vdev)
        sync()
        agree.append(time.perf_counter() - t0)
        assert r.status == "agree" or not same, r.text()
        t0 = time.perf_counter()
        (last,) = verify_log(bad, vdev)
        sync()
        div.append(time.perf_counter() - t0)
        first = n_ops // 2 if cold.status == "agree" else min(n_ops // 2, cold.op_index)
        assert last.status == "diverges" and last.op_index == first and last.culprit == "log", last.text()
    row: Dict[str, Any] = {
        "device": device, "verify_device": vdev, "dtype": dtype, "ops": n_ops, "rows": rows, "width": width,
        "input_bytes": input_bytes, "line_bytes": line_bytes,
        "first_record_s": round(first_record, 4), "record_s": round(_median(rec), 4),
        "verify_cold_s": round(verify_cold, 4), "verify_agree_s": round(_median(agree), 4),
        "verify_diverge_s": round(_median(div), 4), "rounds": last.rounds, "hashes": last.hashes_exchanged,
        "referee_s": round(last.referee_seconds, 4),
        "honest_replay": cold.status if cold.status == "agree" else f"diverges at op {cold.op_index}",
        "peak_rss_mb": None, "base_rss_mb": None, "peak_gpu_mb": None,
    }
    row["verify_fresh_s"] = None
    if memory:
        base = _child("import torch, truestar.referee.verify")
        peak = _child("import time\nfrom truestar.referee.verify import verify_log\n"
                      "t0 = time.perf_counter()\n"
                      f"(r,) = verify_log({good!r}, {vdev!r})\n"
                      "print('FRESH', time.perf_counter() - t0)\n"
                      + _gpu_peak_code(vdev) +
                      "assert r.status == " + repr(cold.status) + ", r.text()")
        if base and peak:
            row["base_rss_mb"], row["peak_rss_mb"] = round(base["rss"], 1), round(peak["rss"], 1)
            row["verify_fresh_s"] = round(peak["fresh"], 4)
            if "gpu" in peak:
                row["peak_gpu_mb"] = round(peak["gpu"], 3)
    return row


def _syncer(*devices: str):
    """A function that waits for queued CUDA work on the devices used, so wall times cover it."""
    if not any(d.startswith("cuda") for d in devices):
        return lambda: None
    import torch

    return torch.cuda.synchronize


def _gpu_peak_code(device: str) -> str:
    """Child code printing "GPU <MB>": the peak CUDA memory torch's allocator held (CUDA replays only)."""
    if not device.startswith("cuda"):
        return ""
    return "import torch\nprint('GPU', torch.cuda.max_memory_allocated() / (1024 * 1024))\n"


def machine() -> Dict[str, Any]:
    """The machine a table was measured on: CPU, logical cores, threads torch uses, versions, load."""
    import torch

    from .. import __version__
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        load = None
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "numba_threads": os.environ.get("NUMBA_NUM_THREADS"), "load_1min": load,
            "truestar": __version__, "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def cost_table(cells: Sequence[Sequence[int]] = DEFAULT_CELLS, repeats: int = 3, memory: bool = True,
               device: str = "cpu", verify_device: Optional[str] = None, dtype: str = "float32") -> Dict[str, Any]:
    """Measure every cell; returns ``{"machine": ..., "rows": [...]}``.

    Args:
        cells: (ops, rows, width) per row.
        repeats: timed repeats per measurement.
        memory: also measure peak RSS.
        device: where requests are recorded.
        verify_device: where verifies replay, default ``device``.
        dtype: the chains' input dtype.
    """
    m = machine()
    rows = [measure_cell(int(o), int(r), int(w), repeats, memory, None, device, verify_device, dtype)
            for o, r, w in cells]
    m["load_1min_after"] = machine()["load_1min"]
    return {"machine": m, "rows": rows}


def render(table: Dict[str, Any]) -> str:
    """The table as Markdown."""
    m = table["machine"]
    head = (f"Measured on {m['cpu']}, {m['logical_cores']} logical cores, torch {m['torch']} "
            f"({m['torch_threads']} threads), truestar {m['truestar']}, python {m['python']}; load "
            f"{m['load_1min']} before, {m.get('load_1min_after')} after"
            + (f"; GPU {m['gpu']}" if m.get("gpu") else "") + ".\n\n")
    cols = ["device", "verify_device", "dtype", "ops", "rows", "width", "input_bytes", "line_bytes", "first_record_s",
            "record_s", "verify_fresh_s",
            "verify_cold_s",
            "verify_agree_s",
            "verify_diverge_s", "rounds", "hashes", "referee_s", "peak_rss_mb", "base_rss_mb", "peak_gpu_mb",
            "honest_replay"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table["rows"]:
        out.append("| " + " | ".join("n/a" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return head + "\n".join(out) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    """``python -m truestar.referee.cost [--quick] [--json PATH]``: measure and print the table.

    Args:
        argv: the arguments, default sys.argv[1:].
    """
    import argparse

    ap = argparse.ArgumentParser(prog="truestar referee cost")
    ap.add_argument("--quick", action="store_true", help="one small cell, one repeat (a smoke run)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--device", default="cpu", help="where requests are recorded: cpu or cuda[:i]")
    ap.add_argument("--verify-device", default=None, help="where verifies replay, default --device")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    from ..outflags import add_json_out

    add_json_out(ap, help="also write the cost table as JSON here")
    a = ap.parse_args(argv)
    return run_cost(a.quick, a.repeats, not a.no_memory, a.json_path, a.device, a.verify_device, a.dtype)


def run_cost(quick: bool = False, repeats: int = 3, memory: bool = True, json_path: Optional[str] = None,
             device: str = "cpu", verify_device: Optional[str] = None, dtype: str = "float32") -> int:
    """Measure, print the Markdown table, optionally write the JSON; returns 0.

    Args:
        quick: one small cell and one repeat.
        repeats: timed repeats per measurement.
        memory: also measure peak RSS.
        json_path: where to write the JSON, or None.
        device: where requests are recorded, "cpu" or "cuda[:i]".
        verify_device: where verifies replay, default ``device``.
        dtype: the chains' input dtype.
    """
    cells = ((4, 64, 1000),) if quick else DEFAULT_CELLS
    t = cost_table(cells, 1 if quick else repeats, memory, device, verify_device, dtype)
    print(render(t))
    if json_path:
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(t, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
