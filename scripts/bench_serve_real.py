"""truestar serve with a real checkpoint on a GPU: greedy text against transformers float32, a host
profile of the step, and tokens per second and time to first token at fixed lengths.

    PYTHONPATH=src python scripts/bench_serve_real.py [--model HuggingFaceTB/SmolLM2-360M] [--check]
        [--profile] [--bench] [--batches 1,8,32] [--prompt 128] [--new 128] [--reps 20] [--hf]
        [--json out.json]

* ``--check``: the checkpoint loaded by truestar.serve.pretrained (Truestar's own safetensors loader;
  transformers is imported only for the reference), five text prompts, 48 greedy tokens each, served
  together on cuda; each must equal transformers' float32 ``generate`` (sdpa, greedy) token for token.
  Also each request alone against the batched run (bitwise tokens and logprobs).
* ``--profile``: cProfile of B = 32 decode steps, and the GPU time of one replayed step (CUDA events).
* ``--bench``: B requests of ``--prompt`` random token ids, ``--new`` greedy tokens each (no stop,
  no logprobs), all submitted at once. tokens/s = B * new / wall time; time to first token = the wall
  time of the same batch with max_tokens 1 (the prefill of all B prompts plus one sampled token).
  Median and spread over ``--reps`` runs, each after a 0.5 s warm up, the methods interleaved in a
  shuffled order. ``--hf`` adds transformers ``generate`` (float32 and bfloat16, sdpa, static batch).
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import random
import statistics
import time

import numpy as np
import torch

PROMPTS = ["The capital of France is", "def fibonacci(n):\n    ", "Once upon a time, in a small village,",
           "The three laws of thermodynamics state that", "Q: What is 17 times 23?\nA:"]


def sync():
    torch.cuda.synchronize()


def spread(ts):
    return {"median": statistics.median(ts), "min": min(ts), "max": max(ts),
            "iqr": float(np.percentile(ts, 75) - np.percentile(ts, 25)), "n": len(ts)}


def load(model_id, max_len, max_batch):
    from truestar.serve.pretrained import fetch, load as load_serve

    t = time.perf_counter()
    folder = fetch(model_id)
    t1 = time.perf_counter()
    model, tok = load_serve(folder, max_len=max_len, max_batch=max_batch)
    t2 = time.perf_counter()
    print(f"fetch {t1 - t:.1f} s, load {t2 - t1:.1f} s: {model.c.layers} layers, width {model.c.dim}, "
          f"vocab {model.c.vocab}, tie {model.c.tie}, bias {model.c.qkv_bias}", flush=True)
    return folder, model, tok


def runner_for(model):
    from truestar.serve.engine import StepRunner

    t = time.perf_counter()
    r = StepRunner(model, "cuda")
    print(f"import + compile {time.perf_counter() - t:.1f} s, fallbacks {r.fallbacks}", flush=True)
    return r


def check(out, folder, model, tok, runner, new=48):
    import transformers

    from truestar.serve.check import drive
    from truestar.serve.engine import Engine, Request

    hf = transformers.AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32,
                                                           attn_implementation="sdpa").cuda().eval()
    rows = []
    reqs = [Request(tok.encode(p), max_tokens=new, rid=f"p{i}") for i, p in enumerate(PROMPTS)]
    eng = Engine(model, runner=runner, max_batch=8, tokenizer=tok)
    batched = drive(eng, [(0, r) for r in reqs])
    for r, s in zip(reqs, batched):
        with torch.no_grad():
            o = hf.generate(torch.tensor([r.prompt], device="cuda"), max_new_tokens=new, min_new_tokens=new,
                            do_sample=False, pad_token_id=0, eos_token_id=None, output_scores=True,
                            return_dict_in_generate=True)
        ref = o.sequences[0, len(r.prompt):].tolist()
        first = next((i for i, (a, b) in enumerate(zip(s.out, ref)) if a != b), None)
        alone = drive(Engine(model, runner=runner, max_batch=8, tokenizer=tok),
                      [(0, Request(list(r.prompt), max_tokens=new, rid="alone"))])[0]
        row = {"prompt": PROMPTS[int(r.rid[1:])], "tokens_equal_hf_f32": first is None, "first_difference": first,
               "alone_bitwise_vs_batched": (alone.out, alone.logprobs) == (s.out, s.logprobs),
               "text": tok.decode(s.out).decode("utf-8", "replace")}
        if first is not None:
            sc = o.scores[first][0].double()
            row["hf_gap_at_difference"] = float(sc[ref[first]] - sc[s.out[first]])
        rows.append(row)
        print(json.dumps(row), flush=True)
    out["check"] = rows
    del hf
    torch.cuda.empty_cache()


def profile(out, model, runner, b=32, prompt=128, steps=64):
    from truestar.serve.engine import Engine, Request

    g = np.random.Generator(np.random.PCG64(11))
    eng = Engine(model, runner=runner, max_batch=b, prefix_cache=False, max_rows=512)
    for _ in range(b):
        eng.submit(Request([int(x) for x in g.integers(0, model.c.vocab, prompt)], max_tokens=steps + 8,
                           logprobs=False))
    while any(s.prefilling for s in eng.running) or eng.waiting:
        eng.step()
    for _ in range(4):
        eng.step()
    sync()
    pr = cProfile.Profile()
    t = time.perf_counter()
    pr.enable()
    for _ in range(steps):
        eng.step()
    pr.disable()
    sync()
    wall = (time.perf_counter() - t) / steps
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(25)
    # the GPU time of one replayed step at this row count
    from truestar.serve.engine import bucket

    n = bucket(b)
    ids = torch.zeros(n, 1, dtype=torch.int64, device="cuda")
    pos = torch.full((n, 1), prompt, dtype=torch.int64, device="cuda")
    slots = (eng.pad_base + torch.arange(n, device="cuda")).reshape(n, 1)
    table = torch.zeros(n, model.c.width, dtype=torch.int64, device="cuda")
    a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    gpu = []
    for _ in range(20):
        a.record()
        runner.call([ids, pos, slots, table, eng.kp, eng.vp])
        z.record()
        sync()
        gpu.append(a.elapsed_time(z))
    out["profile"] = {"batch": b, "ms_per_step_wall": wall * 1e3, "ms_per_step_gpu_replay": statistics.median(gpu),
                      "top": s.getvalue()[-6000:]}
    print(f"profile b={b}: {wall * 1e3:.2f} ms per decode step wall, replay alone {statistics.median(gpu):.2f} ms",
          flush=True)
    print(s.getvalue()[:5000], flush=True)


def bench(out, folder, model, runner, batches, prompt, new, reps, hf_on):
    from truestar.serve.engine import Engine, Request

    g = np.random.Generator(np.random.PCG64(5))
    prompts = [[int(x) for x in g.integers(0, model.c.vocab, prompt)] for _ in range(max(batches))]

    def ts_run(b, n):
        eng = Engine(model, runner=runner, max_batch=max(32, b), prefix_cache=False, max_rows=512)
        seqs = [eng.submit(Request(prompts[i], max_tokens=n, logprobs=False)) for i in range(b)]
        sync()
        t = time.perf_counter()
        eng.run_until_idle()
        sync()
        return time.perf_counter() - t, seqs[0].out

    methods = {"truestar serve (cuda, float32, deterministic)": ts_run}
    if hf_on:
        import transformers

        hfs = {}
        for dt in (torch.float32, torch.bfloat16):
            hfs[dt] = transformers.AutoModelForCausalLM.from_pretrained(
                folder, torch_dtype=dt, attn_implementation="sdpa").to("cuda", dt).eval()

        def hf_run(b, n, dt):
            p = torch.tensor(prompts[:b], device="cuda")
            sync()
            t = time.perf_counter()
            with torch.no_grad():
                o = hfs[dt].generate(p, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0,
                                     eos_token_id=None)
            sync()
            return time.perf_counter() - t, o[0, prompt:].tolist()

        methods["transformers generate (float32, sdpa)"] = lambda b, n: hf_run(b, n, torch.float32)
        methods["transformers generate (bfloat16, sdpa)"] = lambda b, n: hf_run(b, n, torch.bfloat16)

    def warm(fn, b):
        t = time.perf_counter()
        while time.perf_counter() - t < 0.5:
            fn(b, 2)

    for fn in methods.values():
        for b in batches:
            fn(b, 4)
    rows = []
    alone = {}
    for b in batches:
        res = {k: {"tps": [], "ttft": []} for k in methods}
        toks0 = {}
        order = list(methods)
        for _ in range(reps):
            random.shuffle(order)
            for k in order:
                warm(methods[k], b)
                dt, t0 = methods[k](b, new)
                res[k]["tps"].append(b * new / dt)
                toks0[k] = t0
                dt1, _ = methods[k](b, 1)
                res[k]["ttft"].append(dt1 * 1e3)
        for k in methods:
            if b == batches[0]:
                alone[k] = toks0[k]
            row = {"batch": b, "method": k, "tokens_per_s": spread(res[k]["tps"]), "ttft_ms": spread(res[k]["ttft"]),
                   "request0_tokens_equal_batch1": toks0[k] == alone.get(k)}
            rows.append(row)
            print(f"| {b} | {k} | {row['tokens_per_s']['median']:.0f} (iqr {row['tokens_per_s']['iqr']:.0f}) | "
                  f"{row['ttft_ms']['median']:.1f} (iqr {row['ttft_ms']['iqr']:.1f}) | "
                  f"{row['request0_tokens_equal_batch1']} |", flush=True)
    out["bench"] = rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = {"env": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "model": a.model,
                   "prompt": a.prompt, "new": a.new, "reps": a.reps}}
    folder, model, tok = load(a.model, max_len=max(256, a.prompt + a.new), max_batch=max(32, *map(int, a.batches.split(","))))
    runner = runner_for(model)
    from truestar.serve.engine import Engine

    t = time.perf_counter()
    Engine(model, runner=runner, max_rows=512).warmup()
    print(f"warm up (every row bucket, first call checks and graph recording) {time.perf_counter() - t:.1f} s",
          flush=True)
    if a.check:
        check(out, folder, model, tok, runner)
    if a.profile:
        profile(out, model, runner)
    if a.bench:
        bench(out, folder, model, runner, [int(x) for x in a.batches.split(",")], a.prompt, a.new, a.reps, a.hf)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)
    print("JSON_BEGIN")
    print(json.dumps(out, default=str))
    print("JSON_END")


if __name__ == "__main__":
    main()
