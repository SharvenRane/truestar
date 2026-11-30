"""The deterministic PyTorch baseline: an extra, informational column for the benchmarks.

Truestar's compiled programs are bitwise reproducible by default; PyTorch's fastest mode is not.
The gate of every benchmark stays the fastest baseline. This module adds the answer to "what does
PyTorch cost when it must also be reproducible": the same baseline arms under

* ``torch.use_deterministic_algorithms(True)`` (an op without a deterministic implementation
  raises, and that arm is reported as not available with the message),
* ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (cuBLAS needs it to be reproducible; torch refuses to run a
  cuBLAS product in deterministic mode without it),
* ``torch.backends.cudnn.deterministic = True`` and ``cudnn.benchmark = False``,

eager and, where it compiles and runs under those settings, ``torch.compile(mode="max-autotune")``.
The fastest of the arms that ran is the column "best deterministic baseline".

cuBLAS reads its workspace variable when a handle is created, so the deterministic arms run in a
child process of the benchmark script (the script itself started again with ``--deterministic``
and only its torch arms): the fast baseline of the parent is measured exactly as before. The child
belongs to the same GPU lock job (truestar_bench_lock); the parent hands its claim over, so the
child times inside its own timed region while the parent only waits.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys

COLUMN = "best deterministic baseline"
ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def enable() -> dict:
    """Switch this process to deterministic PyTorch. Call before the first CUDA product (the child
    is started with the variable already set; a late call cannot change a live cuBLAS handle and
    raises instead of measuring a mix)."""
    import torch
    want = ENV["CUBLAS_WORKSPACE_CONFIG"]
    have = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if have not in (":4096:8", ":16:8"):
        if torch.cuda.is_initialized():
            raise RuntimeError("deterministic baseline: CUBLAS_WORKSPACE_CONFIG must be set before CUDA starts; "
                               "start the script through truestar_bench_det.run_child or set it in the shell")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = want
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return settings()


def settings() -> dict:
    import torch
    return {"use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark}


def attempt(name: str, fn):
    """Run ``fn()`` (build and time one arm). Returns (value, None) or (None, short reason): a
    deterministic arm that cannot run is a result, not a crash."""
    try:
        return fn(), None
    except Exception as e:  # noqa: BLE001  the refusal is the result
        msg = " ".join(f"{type(e).__name__}: {e}".split())[:240]
        print(f"[det] {name}: not available under deterministic settings: {msg}", flush=True)
        return None, msg


def same_bits(fn, n: int = 2):
    """Whether ``fn()`` returns the same bits ``n`` times (tensors or tuples of tensors): what the
    deterministic settings are for, checked on the arm that is timed."""
    import torch

    def flat(o):
        return [o.detach().clone()] if isinstance(o, torch.Tensor) else [t for x in o for t in flat(x)]
    first = flat(fn())
    for _ in range(n - 1):
        again = flat(fn())
        if len(again) != len(first) or not all(torch.equal(a, b) for a, b in zip(first, again)):
            return False
    return True


def run_child(script: str, args: list, timeout: float | None = None) -> dict:
    """Start ``script`` again as the deterministic child and collect its ``DETROW {json}`` lines.

    Returns {"rows": [...], "error": None or text}. Every row is a dict the child printed with
    ``emit``; the child's other output is passed through with a ``[det] `` prefix."""
    env = dict(os.environ, **ENV)
    cmd = [sys.executable, os.path.abspath(script)] + [str(a) for a in args]
    print(f"[det] child: {' '.join(cmd[1:])}", flush=True)
    try:
        import truestar_bench_lock as BL
        turn = BL.hand_over("the deterministic child")
    except ImportError:          # loaded alone, without the scripts folder on sys.path
        turn = contextlib.nullcontext()
    try:
        with turn:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"rows": [], "error": f"deterministic child timed out after {timeout} s"}
    rows = []
    for line in p.stdout.splitlines():
        if line.startswith("DETROW "):
            rows.append(json.loads(line[7:]))
        elif line.strip():
            print(f"[det] {line[:300]}", flush=True)
    err = None
    if p.returncode != 0:
        err = "deterministic child failed: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300]
        print(f"[det] {err}", flush=True)
    return {"rows": rows, "error": err}


def emit(row: dict) -> None:
    print("DETROW " + json.dumps(row), flush=True)


def best(arms: dict):
    """(name, value) of the smallest finite positive time among ``arms`` (name -> time or None),
    or (None, None) when no deterministic arm ran."""
    ok = {k: v for k, v in arms.items() if isinstance(v, (int, float)) and v == v and 0 < v < float("inf")}
    if not ok:
        return None, None
    k = min(ok, key=ok.get)
    return k, ok[k]
