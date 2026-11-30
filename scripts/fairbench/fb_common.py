"""Shared pieces of the fair benchmark: GPU idle gate, clock sampler, statistics, error metrics.

No framework is imported here, so the JAX and TensorFlow workers (WSL) use this file too.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import subprocess
import threading
import time

ROUNDS = 5
CALLS = 50
WARMUP = 10

# Process names that may hold a GPU context without doing compute work (desktop, browser).
_DESKTOP = ("dwm.exe", "explorer.exe", "shellhost.exe", "searchhost.exe", "chrome.exe", "msedgewebview2.exe",
            "windowsterminal.exe", "textinputhost.exe", "startmenuexperiencehost.exe", "crossdeviceresume.exe",
            "shellexperiencehost.exe", "bitwarden.exe", "vgtray.exe", "azvpnappx.exe", "code.exe", "steam",
            "nvcontainer", "nvidia", "phoneexperiencehost", "widgets", "lockapp", "applicationframehost",
            "systemsettings", "teams", "outlook", "olk.exe", "slack", "discord", "spotify", "onedrive")


def smi() -> str:
    """nvidia-smi on Windows, or the Windows binary through WSL interop (it sees every process)."""
    for c in ("nvidia-smi.exe", "/mnt/c/Windows/System32/nvidia-smi.exe", "nvidia-smi"):
        if shutil.which(c) or os.path.exists(c):
            return c
    return "nvidia-smi"


def _q(args):
    try:
        return subprocess.run([smi()] + args, capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return ""


def gpu_state() -> dict:
    line = _q(["--query-gpu=utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
               "clocks.max.sm,driver_version", "--format=csv,noheader,nounits"]).strip().splitlines()
    out = {}
    if line:
        v = [x.strip() for x in line[0].split(",")]
        keys = ("util_pct", "mem_used_mib", "sm_mhz", "mem_mhz", "temp_c", "power_w", "max_sm_mhz", "driver")
        for k, x in zip(keys, v):
            try:
                out[k] = float(x) if k != "driver" else x
            except ValueError:
                out[k] = x
    return out


def foreign_compute(own_pids=()) -> list:
    """Processes other than the desktop and ``own_pids`` that hold a GPU context.
    FB_NO_GATE=1 turns every idle check off (smoke tests of the scripts only, never for numbers)."""
    if os.environ.get("FB_NO_GATE") == "1":
        return []
    rows = _q(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]).strip().splitlines()
    bad = []
    for r in rows:
        parts = [p.strip() for p in r.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        name = parts[1].lower().replace("\\", "/").rsplit("/", 1)[-1]
        if pid in own_pids or any(d in name for d in _DESKTOP):
            continue
        # A WSL process shows up on the Windows side as pid 4 with no readable name. Inside a WSL
        # worker that entry is the worker itself (FB_IN_WSL=1); everywhere else it is another job.
        if os.environ.get("FB_IN_WSL") == "1" and "insufficient permissions" in name:
            continue
        bad.append({"pid": pid, "name": parts[1], "mem": parts[2] if len(parts) > 2 else ""})
    return bad


def tolerated() -> set:
    """pids the orchestrator found holding a GPU context while the GPU sat idle (FB_TOLERATE)."""
    return {int(x) for x in os.environ.get("FB_TOLERATE", "").split(",") if x.strip().isdigit()}


def wait_idle(own_pids=(), util_max=10.0, samples=3, poll=5.0, log=print, max_wait=4 * 3600,
              quiet_samples=10, quiet_util=2.0) -> dict:
    """Block until the GPU is idle. Idle means either no foreign compute process and utilization
    <= util_max for ``samples`` one second samples, or (for processes that keep a CUDA context open
    without working, such as a long lived server) utilization <= quiet_util for ``quiet_samples``
    consecutive one second samples; those processes are then returned as ``tolerated``."""
    t0 = time.time()
    waits = 0
    if os.environ.get("FB_NO_GATE") == "1":
        return {"waited_s": 0, "waits": 0, "util_samples": [], "tolerated": [], "state": {}, "gate": "off"}
    own = set(own_pids) | tolerated()
    while True:
        bad = foreign_compute(own)
        utils = []
        n = quiet_samples if bad else samples
        lim = quiet_util if bad else util_max
        for _ in range(n):
            utils.append(gpu_state().get("util_pct", 100.0))
            if utils[-1] > lim:
                break
            time.sleep(1.0)
        if len(utils) == n and max(utils) <= lim:
            now = foreign_compute(own)
            if {b["pid"] for b in now} <= {b["pid"] for b in bad}:
                return {"waited_s": round(time.time() - t0, 1), "waits": waits, "util_samples": utils,
                        "tolerated": [{"pid": b["pid"], "name": b["name"]} for b in bad], "state": gpu_state()}
        waits += 1
        if waits == 1 or waits % 15 == 0:
            log(f"[idle gate] GPU busy (foreign={[(b['pid'], b['name'][-40:]) for b in bad]}, util={utils}); waiting")
        if time.time() - t0 > max_wait:
            raise RuntimeError("GPU never became idle")
        time.sleep(poll)


class Clocks:
    """Samples SM clock, memory clock, power, temperature and utilization every 250 ms."""

    def __init__(self):
        self.rows, self.proc = [], None

    def __enter__(self):
        try:
            self.proc = subprocess.Popen([smi(), "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                                          "utilization.gpu", "--format=csv,noheader,nounits", "-lms", "250"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._read, daemon=True).start()
        except OSError:
            self.proc = None
        return self

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.rows.append([float(v) for v in line.strip().split(",")])
            except ValueError:
                pass

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except Exception:
                pass
        return False

    def summary(self) -> dict:
        if not self.rows:
            return {}
        names = ("sm_mhz", "mem_mhz", "power_w", "temp_c", "util_pct")
        return {n: {"min": min(c), "median": statistics.median(c), "max": max(c)}
                for n, c in zip(names, zip(*self.rows))}


def pct(xs, q):
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stats(xs) -> dict:
    return {"median": statistics.median(xs), "p10": pct(xs, 0.10), "p90": pct(xs, 0.90),
            "min": min(xs), "max": max(xs), "n": len(xs)}


def measure(call, sync, flush, own_pids, rounds=ROUNDS, calls=CALLS, event_timer=None, log=print,
            latency_calls=20):
    """Time ``call`` after the caller's warm up. Two numbers, the same method for every framework:

    * ``pipelined_ms`` (the headline): ``rounds`` x ``calls`` samples; each sample is G calls issued
      back to back followed by one device sync, divided by G. G is chosen once so that a sample
      lasts about 50 ms, which makes the host sync cost (about 0.02 ms on native Windows, 0.25 to
      1 ms through WSL's GPU paravirtualization) under 2% of every sample. Back to back calls see
      whatever the previous call left in L2, as a serving or training loop does.
    * ``latency_ms``: ``rounds`` x ``latency_calls`` single calls, each after an L2 flush (a 128 MiB
      write) and a sync, wall clock around ``call(); sync()``. This includes one host sync per call,
      so it is not comparable between native Windows and WSL processes. ``event_timer`` (PyTorch
      only) adds the CUDA event time of the same calls.

    Before each round the GPU is checked for foreign compute processes; a round during which one
    appeared is thrown away and run again once the GPU is free."""
    import math
    pid_set = set(own_pids) | tolerated()
    sync()
    t0 = time.perf_counter()
    for _ in range(5):
        call()
    sync()
    est = max((time.perf_counter() - t0) / 5, 1e-6)
    G = int(min(500, max(1, math.ceil(0.050 / est))))
    pipe, wall, dev, redone = [], [], [], 0
    tolerated_late = []
    r = 0
    with Clocks() as clk:
        while r < rounds:
            if foreign_compute(pid_set):
                redone += 1
                log(f"[measure] foreign GPU process; waiting before round {r}")
                g = wait_idle(pid_set, util_max=100.0, samples=1, log=log)
                pid_set |= {t["pid"] for t in g.get("tolerated", [])}     # it sat idle: tolerate it
                tolerated_late.extend(g.get("tolerated", []))
                continue
            p, w, d = [], [], []
            for _ in range(calls):
                sync()
                t0 = time.perf_counter()
                for _ in range(G):
                    call()
                sync()
                p.append((time.perf_counter() - t0) * 1e3 / G)
            for _ in range(latency_calls):
                flush()
                sync()
                t0 = time.perf_counter()
                if event_timer is not None:
                    d.append(event_timer(call))
                else:
                    call()
                    sync()
                w.append((time.perf_counter() - t0) * 1e3)
            if foreign_compute(pid_set):       # someone started during the round: discard it
                redone += 1
                continue
            pipe += p
            wall += w
            dev += d
            r += 1
    out = {"pipelined_ms": stats(pipe), "calls_per_sample": G, "latency_ms": stats(wall), "rounds": rounds,
           "samples_per_round": calls, "latency_calls_per_round": latency_calls, "rounds_redone": redone,
           "tolerated_during_run": tolerated_late,
           "clocks": clk.summary()}
    out["wall_ms"] = out["pipelined_ms"]       # the headline number used by the report
    if dev:
        out["cuda_event_ms"] = stats(dev)
    return out


def errors(out, ref) -> dict:
    """numpy arrays (float64) -> max abs error, max abs error / max |ref|, relative L2."""
    import numpy as np
    out = np.asarray(out, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if out.shape != ref.shape:
        return {"shape_mismatch": [list(out.shape), list(ref.shape)]}
    d = np.abs(out - ref)
    finite = bool(np.isfinite(out).all())
    mref = float(np.abs(ref).max()) or 1e-300
    return {"max_abs": float(d.max()), "max_rel_to_max": float(d.max()) / mref,
            "rel_l2": float(np.linalg.norm(out - ref) / max(np.linalg.norm(ref), 1e-300)), "finite": finite}


def peak_memory(call, sync=None, calls: int = 1) -> dict:
    """PyTorch CUDA only (imported here, so the JAX and TensorFlow workers never load it): the peak
    of ``torch.cuda.max_memory_allocated`` during ``calls`` calls of ``call`` after the caller's warm
    up, in MiB, as the peak above what was allocated before the first call (``peak_extra_mib``:
    the call's own temporaries and outputs) and in total (``peak_total_mib``: inputs, weights and
    anything the process still holds included). Only allocations through PyTorch's caching
    allocator count, which is every Truestar and PyTorch tensor."""
    import torch
    sync = sync or torch.cuda.synchronize
    sync()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for _ in range(calls):
        r = call()
        sync()
        del r
    peak = torch.cuda.max_memory_allocated()
    return {"peak_extra_mib": (peak - base) / 2 ** 20, "peak_total_mib": peak / 2 ** 20,
            "base_mib": base / 2 ** 20}


def host_info() -> dict:
    return {"platform": platform.platform(), "python": platform.python_version(), "node": platform.node(),
            "gpu_state_at_start": gpu_state()}


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)
