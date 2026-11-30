"""Host side of truestar serve decode: time per step end to end against the replayed step alone,
host syncs per step, and the GPU clock while it runs.

    python D:/dev/truestar-research/tools/gpulock.py -- env PYTHONPATH=src python \
        scripts/profile_serve_host.py --preset bench --json out.json

For B = 1, 8, 32 requests (--prompt tokens each, --new greedy tokens), with and without logprobs
(without, greedy rows read no logits on the host):

* ms per engine step, median of --rounds runs after one warm up run;
* host syncs per step: the run is repeated once under torch.cuda.set_sync_debug_mode("warn") and
  the synchronizing calls are counted (each is a point where the host waits for the GPU);
* the GPU graphics clock (nvidia-smi clocks.current.graphics, sampled every 0.25 s on a thread)
  during the timed runs: a step that waits on the host each token can let the clock fall, which
  would slow every tool measured after it.

The replayed step alone is timed by scripts/profile_b32_step.py; the difference is host time.
"""

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import torch


class Clock:
    def __init__(self):
        self.samples, self.stop = [], False
        self.t = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.current.graphics,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                mhz, util = (v.strip() for v in out.stdout.strip().splitlines()[0].split(","))
                self.samples.append((float(mhz), float(util)))
            except Exception:  # noqa: BLE001 (a field this driver does not report: no samples)
                pass
            time.sleep(0.25)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop = True
        self.t.join(timeout=15)

    def summary(self):
        if not self.samples:
            return None
        mhz = [s[0] for s in self.samples]
        return dict(n=len(mhz), min_mhz=min(mhz), median_mhz=statistics.median(mhz), max_mhz=max(mhz),
                    median_util=statistics.median(s[1] for s in self.samples))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="bench")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--prompt", type=int, default=32)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--json")
    a = ap.parse_args()
    from truestar.serve.engine import Engine, Request, StepRunner
    from truestar.serve.model import TinyLM, config

    c = config(a.preset)
    m = TinyLM(c)
    runner = StepRunner(m, "cuda")
    eager = StepRunner(m, "eager-cuda")
    g = np.random.Generator(np.random.PCG64(5))
    batches = [int(b) for b in a.batches.split(",")]
    prompts = [[int(x) for x in g.integers(0, 256, a.prompt)] for _ in range(max(batches))]

    def run(r, b, logprobs):
        eng = Engine(m, runner=r, max_batch=b, prefix_cache=False, max_rows=512)
        kw = {} if logprobs else {"logprobs": False}
        seqs = [eng.submit(Request(prompts[i], max_tokens=a.new, **kw)) for i in range(b)]
        torch.cuda.synchronize()
        t = time.perf_counter()
        eng.run_until_idle()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / eng.steps * 1e3, eng.steps, [s.out for s in seqs]

    out = {"preset": a.preset, "gpu": torch.cuda.get_device_name(0), "rows": []}
    print(f"GPU {out['gpu']}; preset {a.preset}; {a.prompt} prompt tokens, {a.new} new tokens", flush=True)
    for b in batches:
        for name, r in (("truestar serve", runner), ("eager step in the same engine", eager)):
            for logprobs in (True, False):
                run(r, b, logprobs)                       # warm up (first calls, graphs)
                with Clock() as ck:
                    ms = [run(r, b, logprobs)[0] for _ in range(a.rounds)]
                torch.cuda.set_sync_debug_mode("warn")
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    _, steps, _ = run(r, b, logprobs)
                torch.cuda.set_sync_debug_mode("default")
                syncs = sum(1 for x in w if "synchron" in str(x.message).lower())
                row = dict(batch=b, tool=name, logprobs=logprobs, ms_per_step=statistics.median(ms),
                           ms_min=min(ms), ms_max=max(ms), steps=steps, syncs_per_step=syncs / steps,
                           clock=ck.summary())
                out["rows"].append(row)
                ckt = row["clock"]
                print(f"B {b:2d} {name:30s} logprobs {str(logprobs):5s}: {row['ms_per_step']:.3f} ms per step "
                      f"({row['ms_min']:.3f} to {row['ms_max']:.3f}), {row['syncs_per_step']:.1f} host syncs per step, "
                      f"clock {ckt['min_mhz']:.0f} to {ckt['max_mhz']:.0f} MHz (median {ckt['median_mhz']:.0f}), "
                      f"util {ckt['median_util']:.0f}%" if ckt else
                      f"B {b:2d} {name:30s} logprobs {str(logprobs):5s}: {row['ms_per_step']:.3f} ms per step, "
                      f"{row['syncs_per_step']:.1f} host syncs per step, no clock samples", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
