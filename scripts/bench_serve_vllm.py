"""The vLLM baseline for scripts/bench_serve_real.py: the same prompts (PCG64(5) token ids), the same
fixed lengths and the same timing rules, through vLLM's offline engine in its default mode (CUDA
graphs, prefix caching off so a repeated prompt is computed again, like the Truestar rows).

    python scripts/bench_serve_vllm.py --dtype bfloat16|float32 [--model HuggingFaceTB/SmolLM2-360M]
        [--batches 1,8,32] [--prompt 128] [--new 128] [--reps 20]

tokens/s = B * new / wall time of ``llm.generate`` over B prompts (greedy, ignore_eos, exactly ``new``
tokens); time to first token = the wall time of the same batch with max_tokens 1. Median and spread
over ``--reps`` runs, each after a 0.5 s warm up. Baseline only; no Truestar code is imported.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np


def spread(ts):
    return {"median": statistics.median(ts), "min": min(ts), "max": max(ts),
            "iqr": float(np.percentile(ts, 75) - np.percentile(ts, 25)), "n": len(ts)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args(argv)
    import vllm
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    folder = snapshot_download(a.model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    with open(f"{folder}/config.json") as f:
        vocab = json.load(f)["vocab_size"]
    batches = [int(x) for x in a.batches.split(",")]
    g = np.random.Generator(np.random.PCG64(5))
    prompts = [[int(x) for x in g.integers(0, vocab, a.prompt)] for _ in range(max(batches))]
    llm = LLM(model=folder, dtype=a.dtype, seed=0, enable_prefix_caching=False, gpu_memory_utilization=0.8,
              max_model_len=max(256, a.prompt + a.new), max_num_seqs=max(32, max(batches)))

    def run(b, n):
        sp = SamplingParams(temperature=0.0, max_tokens=n, min_tokens=n, ignore_eos=True)
        inp = [{"prompt_token_ids": p} for p in prompts[:b]]
        t = time.perf_counter()
        o = llm.generate(inp, sp, use_tqdm=False)
        return time.perf_counter() - t, list(o[0].outputs[0].token_ids)

    def warm(b):
        t = time.perf_counter()
        while time.perf_counter() - t < 0.5:
            run(b, 2)

    for b in batches:
        run(b, 4)
    rows, alone = [], None
    name = f"vLLM {vllm.__version__} ({a.dtype}, CUDA graphs)"
    for b in batches:
        tps, ttft, toks0 = [], [], None
        for _ in range(a.reps):
            warm(b)
            dt, toks0 = run(b, a.new)
            tps.append(b * a.new / dt)
            dt1, _ = run(b, 1)
            ttft.append(dt1 * 1e3)
        if alone is None:
            alone = toks0
        row = {"batch": b, "method": name, "tokens_per_s": spread(tps), "ttft_ms": spread(ttft),
               "request0_tokens_equal_batch1": toks0 == alone, "request0_tokens": toks0[:16]}
        rows.append(row)
        print(f"| {b} | {name} | {row['tokens_per_s']['median']:.0f} (iqr {row['tokens_per_s']['iqr']:.0f}) | "
              f"{row['ttft_ms']['median']:.1f} (iqr {row['ttft_ms']['iqr']:.1f}) | {toks0 == alone} |", flush=True)
    print("JSON_BEGIN")
    print(json.dumps({"vllm": rows, "version": vllm.__version__, "dtype": a.dtype}))
    print("JSON_END")


if __name__ == "__main__":
    main()
