"""Where the GPU memory of a training step's first call goes: the compile, the program, and each part
of the float64 check (kernel checks, region checks, the end to end run, the comparisons and the lean
test). One process, one GPU, no collectives: the step of one data parallel rank (its share of the batch).

    PYTHONPATH=src python scripts/first_call_memory.py --model gpt --batch 2 --out first_call.json

Each wrapped function reports the peak GPU memory it reached above what was allocated when it was
entered (nested calls are counted in their callers too). The top entries by peak say which check
needs the memory. An out of memory error is caught and reported with the frame stack at the fault.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))


class Meter:
    """Peak GPU memory per wrapped call, nested calls folded into their callers' peaks."""

    def __init__(self, dev):
        import torch
        self.torch, self.dev = torch, dev
        self.frames = [[0, 0, "top"]]        # [carry peak, allocated at entry, label]
        self.rows = {}
        self.fault_stack = None

    def wrap(self, owner, attr, label=None, shape_arg=None):
        fn = getattr(owner, attr)
        meter = self
        name = label or f"{getattr(owner, '__name__', owner)}.{attr}"

        def wrapped(*a, **k):
            T = meter.torch
            top = meter.frames[-1]
            top[0] = max(top[0], T.cuda.max_memory_allocated(meter.dev))
            T.cuda.reset_peak_memory_stats(meter.dev)
            now = T.cuda.memory_allocated(meter.dev)
            tag = name
            if shape_arg is not None and len(a) > shape_arg and hasattr(a[shape_arg], "shape"):
                tag = f"{name} {tuple(a[shape_arg].shape)}"
            meter.frames.append([0, now, tag])
            ok = False
            try:
                r = fn(*a, **k)
                ok = True
                return r
            except T.cuda.OutOfMemoryError:
                if meter.fault_stack is None:
                    meter.fault_stack = [f[2] for f in meter.frames]
                raise
            finally:
                fr = meter.frames.pop()
                peak = max(fr[0], T.cuda.max_memory_allocated(meter.dev))
                meter.frames[-1][0] = max(meter.frames[-1][0], peak)
                row = meter.rows.setdefault(tag, {"calls": 0, "max_extra_mb": 0.0, "max_peak_mb": 0.0, "failed": 0})
                row["calls"] += 1
                row["failed"] += 0 if ok else 1
                row["max_extra_mb"] = max(row["max_extra_mb"], (peak - fr[1]) / 2 ** 20)
                row["max_peak_mb"] = max(row["max_peak_mb"], peak / 2 ** 20)
        setattr(owner, attr, wrapped)

    def peak(self):
        return max(self.frames[0][0], self.torch.cuda.max_memory_allocated(self.dev))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt", choices=("mlp", "gpt"))
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--vocab", type=int, default=50304)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2, help="the batch of this one rank")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--out", default="first_call_memory.json")
    ap.add_argument("--max-seconds", type=float, default=0, help="write what was measured and exit after this long")
    a = ap.parse_args(argv)
    import native_dp_bench as B
    B._det()
    import torch
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)

    from truestar.kernel import compiler as KC, verify as KV, reference as KR
    from truestar import bias as BI
    from truestar.compiler import runtime as RT
    from truestar.ir import reference as IR

    m = Meter(dev)
    m.wrap(KC.CompiledKernel, "check", "kernel check")
    m.wrap(KR, "run_reference_torch", "kernel reference on GPU")
    m.wrap(KR, "run_reference", "kernel reference on CPU")
    for f in ("compare_torch", "compare_numpy", "compare_chunked"):
        if hasattr(KV, f):
            m.wrap(KV, f, f, shape_arg=1)
    m.wrap(BI, "lean_test", "lean_test", shape_arg=1)
    m.wrap(RT.GroupCheck, "run", "region check")
    for f in ("_derived_verdict", "_end_to_end_device"):
        if hasattr(RT.CompiledProgram, f):
            m.wrap(RT.CompiledProgram, f, f)
    m.wrap(IR, "run", "program reference run")
    decisions = []          # the room rule's answers and the whole program estimate, in call order

    def logged(owner, attr, tag):
        fn = getattr(owner, attr)

        def w(*a, **k):
            try:
                r = fn(*a, **k)
            except Exception as exc:  # noqa: BLE001
                decisions.append([tag, f"raised {type(exc).__name__}: {exc}"[:200]])
                raise
            arg = a[0] if a and isinstance(a[0], (int, float)) else None
            decisions.append([tag, None if arg is None else round(arg / 2 ** 20, 1), r if not isinstance(r, int) or
                              isinstance(r, bool) else round(r / 2 ** 20, 1)])
            return r
        setattr(owner, attr, w)
    logged(IR, "device_peak_bytes", "program estimate MB")
    logged(RT, "gpu_room", "gpu_room MB")

    a.batch_total = a.batch
    ns = argparse.Namespace(**{**vars(a), "device": "cuda", "threads": 1})
    res = {"args": vars(a), "torch": torch.__version__, "device": torch.cuda.get_device_name(dev),
           "total_mb": torch.cuda.get_device_properties(dev).total_memory / 2 ** 20}
    t0 = time.perf_counter()

    def dump(note):
        res["note"] = note
        res["wall_s"] = time.perf_counter() - t0
        res["peak_mb"] = m.peak() / 2 ** 20
        res["fault_stack"] = m.fault_stack
        res["decisions"] = [d for d in decisions if d[0] != "gpu_room MB" or (d[1] or 0) > 256][:80]
        res["rows"] = dict(sorted(m.rows.items(), key=lambda kv: -kv[1]["max_extra_mb"])[:40])
        res["open_frames"] = [f[2] for f in m.frames]
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=str)
    if a.max_seconds:
        import threading

        def stop():
            dump(f"stopped after {a.max_seconds} s")
            print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, default=str), flush=True)
            os._exit(124)
        timer = threading.Timer(a.max_seconds, stop)
        timer.daemon = True
        timer.start()
    try:
        arm = B.TsArm(ns, dev, None, None, True, whole=True)
        data = [tuple(x.to(dev) for x in b) for b in B.batches(ns, 2)]
        res["after_init_mb"] = torch.cuda.memory_allocated(dev) / 2 ** 20
        times = []
        for i in range(a.steps):
            torch.cuda.synchronize(dev)
            t = time.perf_counter()
            arm(data[i % len(data)])
            torch.cuda.synchronize(dev)
            times.append(time.perf_counter() - t)
            res[f"peak_after_step{i}_mb"] = m.peak() / 2 ** 20
        res["step_s"] = times
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001
        res["ok"] = False
        res["error"] = f"{type(exc).__name__}: {exc}"[:800]
        res["trace"] = traceback.format_exc()[-3000:]
    res["wall_s"] = time.perf_counter() - t0
    res["peak_mb"] = m.peak() / 2 ** 20
    res["fault_stack"] = m.fault_stack
    res["decisions"] = [d for d in decisions if d[0] != "gpu_room MB" or (d[1] or 0) > 256][:60]
    res["estimates"] = [d for d in decisions if d[0] != "gpu_room MB"]
    res["large_room_asks"] = [d for d in decisions if d[0] == "gpu_room MB" and (d[1] or 0) >= 2048]
    res["rows"] = dict(sorted(m.rows.items(), key=lambda kv: -kv[1]["max_extra_mb"])[:40])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    short = {k: v for k, v in res.items() if k != "rows"}
    print(json.dumps(short, indent=1, default=str))
    for k, v in list(res["rows"].items())[:20]:
        print(f"{v['max_extra_mb']:10.1f} MB extra {v['max_peak_mb']:10.1f} MB peak {v['calls']:5d} calls "
              f"{v['failed']:3d} failed  {k}")
    return res


if __name__ == "__main__":
    main()
