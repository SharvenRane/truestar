"""GPT 2 small (124M) training on one GPU: Truestar's compiled train step against PyTorch eager and torch.compile.

    PYTHONPATH=src python scripts/bench_gpt124m.py --phase smoke --preset tiny --device cpu
    PYTHONPATH=src python scripts/bench_gpt124m.py --phase timing --precision fp16 --out t.json
    PYTHONPATH=src python scripts/bench_gpt124m.py --phase curve --precision fp16 --steps 2000 --sides truestar,truestar,eager,eager,compile,autotune --out c.json

Model: the GPT 2 small layout written here with torch.nn (token and learned position embeddings,
12 pre norm blocks of LayerNorm, causal self attention through F.scaled_dot_product_attention with
12 heads of 64, LayerNorm, a 4x MLP with tanh GELU; final LayerNorm; the head tied to the token
embedding). d 768, vocabulary 50304 (50257 padded to a multiple of 64, as is usual for speed),
dropout 0. Init: normal(0, 0.02), residual projections normal(0, 0.02 / sqrt(2 * layers)), biases 0.

Data: GPT 2 BPE tokens (tiktoken "gpt2") of the start of TinyStoriesV2-GPT4-train.txt
(CDLA Sharing 1.0), one token stream with <|endoftext|> between stories, cut into consecutive
windows: step k reads rows k*B .. k*B+B-1, each of `seq` tokens; the same order on every side.

Step: forward, causal LM loss (mean over B*(T-1) next token predictions), backward, global norm
clipping at 1.0, AdamW (lr 3e-4 constant, betas 0.9 and 0.95, eps 1e-8, weight decay 0.1 on every
param). fp16: autocast float16 (linear and attention in float16, LayerNorm, softmax and the loss in
float32) with dynamic loss scaling (GradScaler defaults: 65536, growth every 2000 finite steps);
float32 master weights and optimizer state. fp32: IEEE float32 everywhere (TF32 off).

Sides:
  truestar  CompiledTrainStep(build_train_step(...), graph=True): one compiled IR program per step,
            replayed from a CUDA graph after its checked calls; default verification (every kernel and
            region against float64 and the whole step end to end on the first call)
  eager     PyTorch eager, torch.optim.AdamW(fused=True), torch.amp.GradScaler for fp16
  compile   forward plus loss under torch.compile (default mode); fp32 also compiles opt.step
            (with a GradScaler the optimizer step runs through scaler.step, uncompiled)
  autotune  the same with mode="max-autotune" (CUDA graphs on)

Phases: smoke (a few steps of every side, checks the pieces run), timing (sides interleaved in
shuffled order per round, median and spread of per step CUDA event times), curve (each side
alone for --steps steps from the same init on the same batches; every loss kept; final carried
state hashed for the bitwise determinism check). Results: one JSON file.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

sys.path.insert(0, os.environ.get("TRUESTAR_SRC") or os.path.join(os.path.dirname(__file__), "..", "src"))

LR, BETAS, EPS, WD, CLIP = 3e-4, (0.9, 0.95), 1e-8, 0.1, 1.0
DATA_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
PRESETS = {"gpt124m": dict(layers=12, heads=12, d=768, vocab=50304, seq=512, batch=8),
           "tiny": dict(layers=2, heads=2, d=64, vocab=512, seq=32, batch=2)}
PEAK_TFLOPS = {"fp16": 65.0, "fp32": 8.1}   # T4 data sheet: float16 tensor cores, float32


class Block(nn.Module):
    def __init__(self, d, heads, layers):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.c_attn, self.attn_proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.c_fc, self.mlp_proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        for m in (self.attn_proj, self.mlp_proj):
            nn.init.normal_(m.weight, 0.0, 0.02 / math.sqrt(2 * layers))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.c_attn(self.ln1(x)).split(D, dim=2)
        q = q.view(B, T, self.h, D // self.h).transpose(1, 2)
        k = k.view(B, T, self.h, D // self.h).transpose(1, 2)
        v = v.view(B, T, self.h, D // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp_proj(F.gelu(self.c_fc(self.ln2(x)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self, layers, heads, d, vocab, seq):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([Block(d, heads, layers) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        for n, p in self.named_parameters():
            if p.dim() == 2 and "proj" not in n:
                nn.init.normal_(p, 0.0, 0.02)
            elif n.endswith(".bias"):
                nn.init.zeros_(p)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for b in self.blocks:
            x = b(x)
        return F.linear(self.ln_f(x), self.wte.weight)     # head tied to the token embedding


def lm_loss(logits, y):
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), y[:, 1:].reshape(-1))


def flops_per_token(cfg, n_params):
    # 6 N (matmul forward and backward) + 12 L T d (attention scores and values, forward and backward);
    # N counts every param once (the tied head is a matmul, the embeddings' lookups are not, close enough
    # at this size: stated in the doc). Causal masking halves the useful attention work; not discounted.
    return 6 * n_params + 12 * cfg["layers"] * cfg["seq"] * cfg["d"]


# -- data

def load_tokens(path, need, cfg):
    if cfg["vocab"] < 50257:     # tiny preset: synthetic ids
        g = torch.Generator().manual_seed(7)
        return torch.randint(0, cfg["vocab"], (need,), generator=g).numpy().astype(np.int64), {"source": "synthetic"}
    if not os.path.exists(path):
        raw_path = path + ".txt"
        if not os.path.exists(raw_path):
            req = urllib.request.Request(DATA_URL, headers={"Range": "bytes=0-79999999"})
            with urllib.request.urlopen(req, timeout=600) as r, open(raw_path, "wb") as f:
                f.write(r.read())
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        text = open(raw_path, "rb").read().decode("utf-8", errors="ignore")
        stories = [s.strip() for s in text.split("<|endoftext|>")][:-1]    # the last one is cut by the range
        ids = []
        for s in stories:
            ids.extend(enc.encode_ordinary(s))
            ids.append(enc.eot_token)
        np.asarray(ids, dtype=np.uint16).tofile(path)
    toks = np.fromfile(path, dtype=np.uint16)
    meta = {"source": DATA_URL, "bytes_range": "0-79999999", "tokenizer": "tiktoken gpt2", "tokens": int(toks.size),
            "sha256": hashlib.sha256(toks.tobytes()).hexdigest()}
    if toks.size < need:
        raise SystemExit(f"need {need} tokens, have {toks.size}")
    return toks[:need].astype(np.int64), meta


class Batches:
    def __init__(self, toks, cfg, device):
        self.t = torch.from_numpy(toks).view(-1, cfg["seq"])
        self.b, self.device = cfg["batch"], device

    def __call__(self, k):
        x = self.t[k * self.b:(k + 1) * self.b].to(self.device, non_blocking=True)
        return x, x


# -- sides

class TruestarSide:
    def __init__(self, model, cfg, precision, device):
        from truestar import ir, train as T
        from truestar.train.compiled import CompiledTrainStep
        t0 = time.perf_counter()
        ex = torch.zeros(2, cfg["seq"], dtype=torch.int64)
        prog = ir.import_module(copy.deepcopy(model).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=64)},))
        amp = T.AutocastPolicy.cuda(torch.float16) if precision == "fp16" else None
        self.step = T.build_train_step(prog, T.CausalLM(), T.AdamW(LR, betas=BETAS, eps=EPS, weight_decay=WD),
                                       params=model, clip_grad_norm=CLIP, amp=amp)
        self.build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.cs = CompiledTrainStep(self.step, device, graph=device == "cuda")
        self.compile_s = time.perf_counter() - t0

    def __call__(self, x, y):
        return self.cs(x, y, lr=LR)[0]

    def info(self):
        cp = self.cs.cp
        out = {"build_s": round(self.build_s, 2), "compile_s": round(self.compile_s, 2),
               "verify_s": round(getattr(cp, "verify_seconds", float("nan")), 2),
               "kernels": getattr(cp, "num_kernels", None),
               "fallbacks": sum(1 for _, s in cp.plan.all_steps() if s.kind == "fallback"),
               "graph_captured": self.cs._g is not None, "copied_back": list(self.cs.copied_back)}
        mb = getattr(cp, "mixed_bounds", None) or []
        out["near_ties"] = sum(1 for b in mb if b and b.get("near_tie"))
        out["worst_bar_ratio"] = max((b["error"] / b["bar"] for b in mb if b and "error" in b and b.get("bar")),
                                     default=None)
        cond = getattr(cp, "conditioning", None)
        out["ill_conditioned_accepted"] = len(cond) if cond else 0
        return out

    def state(self):
        return self.cs.carried_state()


class TorchSide:
    def __init__(self, model, cfg, precision, device, mode=None):
        t0 = time.perf_counter()
        self.m = copy.deepcopy(model).to(device).eval()
        self.fp16 = precision == "fp16"
        self.opt = torch.optim.AdamW(self.m.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD,
                                     fused=device == "cuda")
        self.scaler = torch.amp.GradScaler(device, enabled=self.fp16)
        m, fp16, dev = self.m, self.fp16, device

        def fwd(x, y):
            with torch.autocast(dev, dtype=torch.float16, enabled=fp16):
                out = m(x)
            return lm_loss(out, y)
        self.f = fwd if mode is None else torch.compile(fwd, mode=mode)
        self.ostep = self.opt.step if (mode is None or fp16) else torch.compile(self.opt.step, mode=mode)
        self.build_s = time.perf_counter() - t0

    def __call__(self, x, y):
        loss = self.f(x, y)
        self.scaler.scale(loss).backward()
        if self.fp16:
            self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.m.parameters(), CLIP, foreach=True)
        if self.fp16:
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            self.ostep()
        self.opt.zero_grad(set_to_none=True)
        return loss.detach()

    def info(self):
        return {"build_s": round(self.build_s, 2)}

    def state(self):
        st = {n: p.detach() for n, p in self.m.named_parameters()}
        for n, p in self.m.named_parameters():
            s = self.opt.state.get(p, {})
            for k in ("exp_avg", "exp_avg_sq"):
                if k in s:
                    st[f"{n}.{k}"] = s[k]
        return st


def make_side(kind, model, cfg, precision, device):
    if kind == "truestar":
        return TruestarSide(model, cfg, precision, device)
    return TorchSide(model, cfg, precision, device, {"eager": None, "compile": "default", "autotune": "max-autotune"}[kind])


def state_hash(st):
    h = hashlib.sha256()
    for n in sorted(st):
        t = st[n].detach().contiguous().cpu()
        h.update(n.encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def first_call(side, batches, device):
    """Construct-to-first-step timing and the peak memory of the first steps (side alone on the GPU)."""
    x, y = batches(0)
    t0 = time.perf_counter()
    loss = side(x, y)
    sync(device)
    first = time.perf_counter() - t0
    return first, float(loss)


# -- phases

def run_smoke(a, cfg, model, batches, device):
    rows = []
    for kind in a.sides.split(","):
        side = make_side(kind, model, cfg, a.precision, device)
        first, l0 = first_call(side, batches, device)
        ls = [l0] + [float(side(*batches(k))) for k in range(1, a.steps)]
        rows.append({"side": kind, "first_call_s": round(first, 2), "losses": ls, **side.info()})
        print(json.dumps(rows[-1]), flush=True)
        del side
    return {"smoke": rows}


def run_timing(a, cfg, model, batches, device, n_params):
    sides, info = {}, {}
    for kind in a.sides.split(","):
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        try:
            side = make_side(kind, model, cfg, a.precision, device)
            first, l0 = first_call(side, batches, device)
            for k in range(1, 4):         # the graph capture and autotune's CUDA graph happen here
                side(*batches(k))
            sync(device)
        except Exception as e:  # noqa: BLE001 (a refused side is a row)
            info[kind] = {"failed": f"{type(e).__name__}: {str(e)[:1500]}"}
            print(json.dumps({"side": kind, **info[kind]}), flush=True)
            continue
        info[kind] = {"construct_to_step4_s": round(time.perf_counter() - t0, 2),
                      "first_call_s": round(first, 2), "first_loss": l0, **side.info()}
        if device == "cuda":
            info[kind]["peak_mib_alone"] = round((torch.cuda.max_memory_allocated() - base) / 2**20, 1)
            info[kind]["reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20, 1)
        print(json.dumps({"side": kind, **info[kind]}), flush=True)
        sides[kind] = side
    x, y = batches(4)
    times = {k: [] for k in sides}
    order = list(sides)
    rnd = random.Random(0)
    for r in range(a.rounds):
        rnd.shuffle(order)
        for k in order:
            f = sides[k]
            t_end = time.perf_counter() + 0.5        # about 0.5 s of warm up right before the timed reps
            while time.perf_counter() < t_end:
                f(x, y)
            sync(device)
            for _ in range(a.reps):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                f(x, y)
                e1.record()
                e1.synchronize()
                times[k].append(e0.elapsed_time(e1))
    tok = cfg["batch"] * cfg["seq"]
    fpt = flops_per_token(cfg, n_params)
    rows = []
    for k, t in times.items():
        med = statistics.median(t)
        q = np.percentile(t, [10, 90])
        tps = tok / (med / 1e3)
        rows.append({"side": k, "median_ms": round(med, 2), "p10_ms": round(float(q[0]), 2), "p90_ms": round(float(q[1]), 2),
                     "min_ms": round(min(t), 2), "n": len(t), "tokens_per_s": round(tps, 1),
                     "achieved_tflops": round(tps * fpt / 1e12, 2),
                     "mfu": round(tps * fpt / (PEAK_TFLOPS[a.precision] * 1e12), 4), **info.get(k, {})})
        print(json.dumps(rows[-1]), flush=True)
    failed = [{"side": k, **v} for k, v in info.items() if "failed" in v]
    return {"timing": rows, "failed": failed}


def run_curve(a, cfg, model, batches, device):
    rows = []
    for i, kind in enumerate(a.sides.split(",")):
        if device == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(1234)          # nothing in a step draws, but every run starts from the same RNG state
        t0 = time.perf_counter()
        try:
            side = make_side(kind, model, cfg, a.precision, device)
            losses = torch.empty(a.steps, dtype=torch.float32, device=device)
            ev = []
            for k in range(a.steps):
                if k % 100 == 0:
                    e = torch.cuda.Event(enable_timing=True)
                    e.record()
                    ev.append(e)
                losses[k] = side(*batches(k)).float()
                if k == 0:
                    sync(device)
                    first = time.perf_counter() - t0
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            ev.append(e)
            sync(device)
        except Exception as e:  # noqa: BLE001
            rows.append({"side": kind, "run": i, "failed": f"{type(e).__name__}: {str(e)[:1500]}"})
            print(json.dumps(rows[-1]), flush=True)
            continue
        wall = time.perf_counter() - t0
        # per step ms over each block of 100 steps, the first block (compile, checks, capture) left out
        seg = [ev[j].elapsed_time(ev[j + 1]) / 100 for j in range(1, len(ev) - 1)] if a.steps % 100 == 0 else []
        ls = losses.cpu()
        row = {"side": kind, "run": i, "steps": a.steps, "first_call_s": round(first, 2), "wall_s": round(wall, 1),
               "median_step_ms_per100": round(statistics.median(seg), 2) if seg else None,
               "losses": [float(v) for v in ls], "loss_bits_sha256": hashlib.sha256(ls.numpy().tobytes()).hexdigest(),
               "state_sha256": state_hash(side.state()), "nonfinite_losses": int((~torch.isfinite(ls)).sum()),
               **side.info()}
        if isinstance(side, TorchSide):
            row["final_scale"] = float(side.scaler.get_scale()) if side.fp16 else None
        print(json.dumps({k: v for k, v in row.items() if k != "losses"}), flush=True)
        rows.append(row)
        del side, losses
    return {"curves": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["smoke", "timing", "curve"])
    ap.add_argument("--preset", default="gpt124m", choices=sorted(PRESETS))
    ap.add_argument("--seq", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--sides", default="truestar,eager,compile,autotune")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", default="tinystories_gpt2.u16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = dict(PRESETS[a.preset])
    cfg["seq"] = a.seq or cfg["seq"]
    cfg["batch"] = a.batch or cfg["batch"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = a.device
    steps_needed = max(a.steps, 8)
    toks, dmeta = load_tokens(a.tokens, steps_needed * cfg["batch"] * cfg["seq"], cfg)
    batches = Batches(toks, cfg, device)
    torch.manual_seed(0)
    model = GPT(cfg["layers"], cfg["heads"], cfg["d"], cfg["vocab"], cfg["seq"])
    n_params = sum(p.numel() for p in model.parameters())
    env = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu", "cfg": cfg, "precision": a.precision,
           "n_params": n_params, "flops_per_token": flops_per_token(cfg, n_params), "data": dmeta,
           "optimizer": {"lr": LR, "betas": BETAS, "eps": EPS, "weight_decay": WD, "clip": CLIP},
           "phase": a.phase, "commit": os.environ.get("TRUESTAR_GIT_COMMIT"),
           "init_sha256": state_hash(dict(model.named_parameters()))}
    try:
        import triton
        env["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps(env), flush=True)
    t0 = time.perf_counter()
    if a.phase == "smoke":
        res = run_smoke(a, cfg, model, batches, device)
    elif a.phase == "timing":
        res = run_timing(a, cfg, model, batches, device, n_params)
    else:
        res = run_curve(a, cfg, model, batches, device)
    res = {"env": env, "elapsed_s": round(time.perf_counter() - t0, 1), **res}
    with open(a.out, "w") as f:
        json.dump(res, f)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
