"""Decode buckets against power of two padding in `truestar serve`: the same bits, and the time.

    PYTHONPATH=src python scripts/bench_decode_buckets.py [--device cpu|cuda] [--preset tiny|bench]
                                                          [--buckets 1,2,4,8,12,16,20,24,28,32]
                                                          [--requests 32] [--steps 64] [--rounds 3]

``--requests`` greedy requests of 8 random tokens start together; request i generates
``steps * (i + 1) / requests`` tokens, so the live decode batch shrinks from ``requests`` to 1 and
passes every size in between. Both engines run the same schedule with ``max_rows`` equal to the
largest bucket: one pads each step's rows to the next power of two (the default), the other to the
smallest declared bucket, each on its own compiled runner. Reported per engine: first warm up seconds (one first call check per row count,
and on CUDA one graph recording each), the median over rounds of the decode run's milliseconds per
step, and the pad rows computed. ``same_bits`` says whether every request got the same tokens and
logprob bits from both. One JSON document on stdout.

A CPU run is labelled "CPU dev box only, not a ranking number"; the ranking machine is the L40S
(OWED_GPU.md).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from truestar.serve.buckets import DecodeBuckets  # noqa: E402
from truestar.serve.engine import Engine, Request, StepRunner  # noqa: E402
from truestar.serve.model import TinyLM, config  # noqa: E402


def _requests(n, steps, vocab, seed=5):
    g = np.random.Generator(np.random.PCG64(seed))
    return [Request([int(t) for t in g.integers(0, min(vocab, 256), 8)], max_tokens=max(1, steps * (i + 1) // n),
                    rid=f"r{i}") for i in range(n)]


def _run(model, runner, reqs, max_rows, buckets):
    eng = Engine(model, runner=runner, prefix_cache=False, max_batch=len(reqs), max_rows=max_rows, buckets=buckets)
    t0 = time.perf_counter()
    eng.warmup()
    warm = time.perf_counter() - t0
    seqs = [eng.submit(Request(list(r.prompt), max_tokens=r.max_tokens, rid=r.rid)) for r in reqs]
    eng.step()                                   # the prefill step, outside the decode timing
    _sync(runner)
    padded, steps = 0, 0
    t0 = time.perf_counter()
    while eng.running or eng.waiting:
        real = eng.step()
        nb = buckets.size_for(real) if buckets is not None else 1 << max(0, (real - 1).bit_length())
        padded += nb - real
        steps += 1
    _sync(runner)
    dt = time.perf_counter() - t0
    key = [(s.out, [float(x).hex() for x in s.logprobs]) for s in seqs]
    return {"warmup_s": warm, "step_ms": 1e3 * dt / max(steps, 1), "steps": steps, "pad_rows": padded}, key


def _sync(runner):
    if runner.device == "cuda":
        import torch
        torch.cuda.synchronize()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--preset", default="tiny", choices=("tiny", "bench"))
    ap.add_argument("--buckets", default="1,2,4,8,12,16,20,24,28,32")
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args(argv)
    b = DecodeBuckets.parse(a.buckets)
    model = TinyLM(config(a.preset, max_len=max(128, 8 + a.steps + 8)))
    # one runner per engine, so each warm up pays its own first call checks (and graph recordings)
    runners = {"power_of_two": StepRunner(model, a.device), "bucketed": StepRunner(model, a.device)}
    reqs = _requests(a.requests, a.steps, model.c.vocab)
    rows = {"power_of_two": [], "bucketed": []}
    keys = {}
    for _ in range(a.rounds):
        for name, bk in (("power_of_two", None), ("bucketed", b)):
            r, keys[name] = _run(model, runners[name], reqs, b.largest, bk)
            rows[name].append(r)
    out = {"device": a.device, "preset": a.preset, "buckets": list(b.sizes), "requests": a.requests,
           "steps": a.steps, "rounds": a.rounds, "same_bits": keys["power_of_two"] == keys["bucketed"]}
    for name, rs in rows.items():
        out[name] = {"warmup_s": rs[0]["warmup_s"], "step_ms": statistics.median(r["step_ms"] for r in rs),
                     "decode_steps": rs[0]["steps"], "pad_rows": rs[0]["pad_rows"]}
    if a.device == "cpu":
        out["label"] = "CPU dev box only, not a ranking number"
    else:
        import torch
        out["label"] = f"measured on {torch.cuda.get_device_name()}; the ranking machine is the L40S"
    print(json.dumps(out, indent=1))
    return 0 if out["same_bits"] else 1


if __name__ == "__main__":
    sys.exit(main())
