"""Scoring v2, group S1 (train step), all three frameworks in one gate pass: the Truestar contributed
rows of bench_train_amp.py (ts) and the PyTorch favoured / JAX favoured rows of SCORING_V2.md 2.3
(pt, jx). Port of the research harness bench_v2/g_S1.py (NOTES_S1_S6.md). Unit: ms per step.

    python scripts/bench_v2_s1.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl [--rows a|b]
    python scripts/bench_v2_s1.py --prep DIR      # pt/jx initial weights and inputs as .npz (torch init, CPU)
    python scripts/bench_run.py --result R.json -- scripts/bench_v2_s1.py --out R.json   # the gate pass

The gate pass (no ``--framework``) runs ``--prep`` first in this interpreter (the JAX venv has no
torch) into V2_S1_DATA (default: <tmp>/v2_s1_data, files already there are kept), then one child per
framework (bench_v2_common.orchestrate). Default sets: ts,pt,jx. ``--rows``: substrings joined by "|".

ts rows (16): mlp, tel, llama, resnet18 x bfloat16, float16 x sgd, adamw, named
"S1_train_<opt>.json <model> <dtype>". Truestar and PyTorch sides reuse bench_train_amp.py (make_case,
TruestarStep, torch_step, eager_graph_step, with_capture_retry): Truestar ``truestar`` (CompiledTrainStep)
and ``graph`` (its graphed step); torch ``eager``, ``eager_graph`` (the eager AMP step captured whole in
one CUDA graph), ``compile`` (torch.compile default), ``compile_max_autotune``. JAX mirrors the model in
plain jax (eval form, float32 master weights, 16 bit compute as autocast, float16 dynamic loss scaling
with GradScaler defaults): ``jit`` (mlp, resnet18), ``jit_xla`` and ``jit_cudnn`` (tel, llama).

pt / jx rows (7): models written here in torch (torch side and Truestar import) and in plain jax
(weights and inputs from the .npz the torch prep wrote, so all three start from the same numbers).
Torch sides ``eager``, ``eager_graph``, ``compile``, ``compile_max_autotune``. The flex row (pt gpt124m
flex causal) times FlexAttention compiled (``compile_flex``, ``compile_flex_max_autotune``); its eager
classes are ``eager_sdpa`` and ``eager_graph_sdpa``: the same causal attention through SDPA
(is_causal=True), PyTorch's own eager kernel for it, since flex_attention outside torch.compile runs
its unfused reference path (it is meant to run compiled). Truestar: ``graph`` (CompiledTrainStep
graph=True, SDPA causal import); the two GPT rows are the same Truestar step, measured once and
written on both rows (notes say so).

Sides that cannot exist are not attempted, and the row's notes say why: JAX cuDNN fused attention has
no training kernel for an odd sequence length (ViT B/16 at 224: 197 tokens), see
cudnn_attention_unsupported.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
from bench_v2_common import Out, timed, torch_sync, jax_sync  # noqa: E402

GROUP = "S1"
LR = 1e-3
DATA_ENV = "V2_S1_DATA"
DEFAULT_SETS = "ts,pt,jx"


def data_dir():
    """Where --prep writes and the JAX child reads the pt/jx initial weights and inputs."""
    return os.environ.get(DATA_ENV) or os.path.join(tempfile.gettempdir(), "v2_s1_data")


def wanted(row, rows):
    """``rows``: empty (every row) or substrings joined by "|"; a row runs when one of them is in it."""
    return not rows or any(s and s in row for s in rows.split("|"))


def ts_row(opt, model, dts):
    return f"S1_train_{opt}.json {model} {dts}"


def cudnn_attention_unsupported(seq_q, seq_kv, training=True):
    """Why JAX's cuDNN fused attention cannot run a shape, or None. jax 0.12.1
    (jax/_src/cudnn/fused_attention_stablehlo.py, check_is_flash_attention): a training call with a bias
    needs even sequence lengths, and jax.nn.dot_product_attention always hands the cuDNN path a bias
    operand (an empty placeholder when there is none), so every training call with an odd length raises
    NotImplementedError "Unsupported sequence length Q .., KV ..". The 0.5 run hit it on the ViT row."""
    if training and (seq_q % 2 or seq_kv % 2):
        return (f"jit_cudnn not attempted: JAX cuDNN fused attention has no training kernel for an odd "
                f"sequence length (Q {seq_q}, KV {seq_kv}; check_is_flash_attention refuses it), so jit_xla "
                f"is this row's JAX attention")
    return None
# ----------------------------------------------------------------------------- row table
TS_MODELS = ("mlp", "tel", "llama", "resnet18")
TS_DTYPES = ("bfloat16", "float16")
TS_OPTS = ("sgd", "adamw")

# pt/jx rows: name -> (set, model key, config)
PJ_ROWS = [   # cheapest first (a time limited run measures as many rows as it can)
    ("jx", "jx mixed_mlp bf16 pet_f32 adamw B4096 2048-8192-8192-2048", "mmlp", dict(B=4096)),
    ("pt", "pt llama1b_block bf16 fused_adamw B4 T1024", "lblock", dict(B=4, T=1024)),
    ("jx", "jx llama1b_block jit donate bf16 adamw B8 T1024", "lblock", dict(B=8, T=1024)),
    ("pt", "pt llama1b_block bf16 fused_adamw B16 T1024", "lblock", dict(B=16, T=1024)),
    ("pt", "pt gpt124m flex causal bf16 adamw B8 T1024", "gpt", dict(B=8, T=1024, attn="flex")),
    ("jx", "jx gpt124m scan bf16 adamw B8 T1024", "gpt", dict(B=8, T=1024, attn="sdpa")),
    ("pt", "pt vit_b16 bf16 adamw B32", "vit", dict(B=32)),
]
GPT = dict(layers=12, heads=12, d=768, vocab=50304)
LB = dict(d=2048, heads=32, kv=8, ff=8192, theta=500000.0)
VIT = dict(d=768, heads=12, layers=12, mlp=3072, patch=16, img=224, classes=1000)


def npz_name(model, cfg):
    if model == "gpt":
        return f"gpt_B{cfg['B']}_T{cfg['T']}.npz"
    if model == "lblock":
        return f"lblock_B{cfg['B']}_T{cfg['T']}.npz"
    if model == "vit":
        return f"vit_B{cfg['B']}.npz"
    return f"mmlp_B{cfg['B']}.npz"


# ============================================================================= torch models (pt/jx)

def torch_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMS(nn.Module):
        def __init__(self, d, eps=1e-5):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class GPTBlock(nn.Module):
        def __init__(self, d, h, attn):
            super().__init__()
            self.h, self.attn_kind = h, attn
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.fc, self.fcp = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
            self.block_mask = None

        def forward(self, x):
            B, T, D = x.shape
            q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
            q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
            if self.attn_kind == "flex":
                from torch.nn.attention.flex_attention import flex_attention
                a = flex_attention(q, k, v, block_mask=self.block_mask)
            else:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
            return x + self.fcp(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))

    class GPTm(nn.Module):
        def __init__(self, T, attn="sdpa"):
            super().__init__()
            c = GPT
            self.wte, self.wpe = nn.Embedding(c["vocab"], c["d"]), nn.Embedding(T, c["d"])
            self.blocks = nn.ModuleList([GPTBlock(c["d"], c["heads"], attn) for _ in range(c["layers"])])
            self.ln_f = nn.LayerNorm(c["d"])
            for n, p in self.named_parameters():
                if p.dim() == 2:
                    nn.init.normal_(p, 0.0, 0.02)
                elif n.endswith(".bias"):
                    nn.init.zeros_(p)
            self.register_buffer("pos", torch.arange(T), persistent=False)

        def forward(self, idx):
            x = self.wte(idx) + self.wpe(self.pos)
            for b in self.blocks:
                x = b(x)
            return F.linear(self.ln_f(x), self.wte.weight)

    class LBlock(nn.Module):
        def __init__(self, T):
            super().__init__()
            c = LB
            d, self.h, self.kv = c["d"], c["heads"], c["kv"]
            self.hd = d // self.h
            self.n1, self.n2 = RMS(d), RMS(d)
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, self.kv * self.hd, bias=False)
            self.v = nn.Linear(d, self.kv * self.hd, bias=False)
            self.o = nn.Linear(d, d, bias=False)
            self.gate = nn.Linear(d, c["ff"], bias=False)
            self.up = nn.Linear(d, c["ff"], bias=False)
            self.down = nn.Linear(c["ff"], d, bias=False)
            inv = 1.0 / (c["theta"] ** (torch.arange(0, self.hd, 2).float() / self.hd))
            ang = torch.arange(T).float()[:, None] * inv[None, :]
            self.register_buffer("cos", torch.cat([ang.cos(), ang.cos()], -1), persistent=False)
            self.register_buffer("sin", torch.cat([ang.sin(), ang.sin()], -1), persistent=False)

        def rope(self, x):
            a, b = x[..., : self.hd // 2], x[..., self.hd // 2:]
            return x * self.cos + torch.cat([-b, a], -1) * self.sin

        def forward(self, x):
            B, S, D = x.shape
            h = self.n1(x)
            q = self.rope(self.q(h).view(B, S, self.h, self.hd).transpose(1, 2))
            k = self.rope(self.k(h).view(B, S, self.kv, self.hd).transpose(1, 2))
            v = self.v(h).view(B, S, self.kv, self.hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            x = x + self.o(a.transpose(1, 2).reshape(B, S, D))
            h = self.n2(x)
            return x + self.down(F.silu(self.gate(h)) * self.up(h))

    class ViTBlock(nn.Module):
        def __init__(self, d, h, m):
            super().__init__()
            self.h = h
            self.ln1, self.ln2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.fc1, self.fc2 = nn.Linear(d, m), nn.Linear(m, d)

        def forward(self, x):
            B, T, D = x.shape
            q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
            q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v)
            x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            c = VIT
            n = (c["img"] // c["patch"]) ** 2
            self.patch = nn.Conv2d(3, c["d"], c["patch"], c["patch"])
            self.cls = nn.Parameter(torch.randn(1, 1, c["d"]) * 0.02)
            self.pos = nn.Parameter(torch.randn(1, n + 1, c["d"]) * 0.02)
            self.blocks = nn.ModuleList([ViTBlock(c["d"], c["heads"], c["mlp"]) for _ in range(c["layers"])])
            self.ln = nn.LayerNorm(c["d"], eps=1e-6)
            self.head = nn.Linear(c["d"], c["classes"])

        def forward(self, x):
            p = self.patch(x).flatten(2).transpose(1, 2)
            x = torch.cat([self.cls.expand(p.shape[0], -1, -1).to(p.dtype), p], 1) + self.pos
            for b in self.blocks:
                x = b(x)
            return self.head(self.ln(x)[:, 0])

    class MMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0, self.l1, self.l2 = nn.Linear(2048, 8192), nn.Linear(8192, 8192), nn.Linear(8192, 2048)

        def forward(self, x):
            h = F.gelu(self.l0(x), approximate="tanh")
            h = F.gelu(self.l1(h), approximate="tanh")
            return self.l2(h)

    return dict(GPT=GPTm, LBlock=LBlock, ViT=ViT, MMLP=MMLP)


def torch_case(model, cfg, device="cuda"):
    """(module, batch tensors (x, y), loss fn on float32 output, truestar loss)."""
    import torch
    import torch.nn.functional as F
    M = torch_models()
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    if model == "gpt":
        m = M["GPT"](cfg["T"], cfg.get("attn", "sdpa"))
        x = torch.randint(0, GPT["vocab"], (cfg["B"], cfg["T"]), generator=g)
        y = x.clone()

        def lf(out, y):
            return F.cross_entropy(out[:, :-1].reshape(-1, out.shape[-1]).float(), y[:, 1:].reshape(-1))
        tl = "CausalLM"
    elif model == "lblock":
        m = M["LBlock"](cfg["T"])
        x = torch.randn(cfg["B"], cfg["T"], LB["d"], generator=g)
        y = torch.randn(cfg["B"], cfg["T"], LB["d"], generator=g)

        def lf(out, y):
            return F.mse_loss(out.float(), y)
        tl = "MSE"
    elif model == "vit":
        m = M["ViT"]()
        x = torch.randn(cfg["B"], 3, VIT["img"], VIT["img"], generator=g)
        y = torch.randint(0, VIT["classes"], (cfg["B"],), generator=g)

        def lf(out, y):
            return F.cross_entropy(out.float(), y)
        tl = "CrossEntropy"
    else:
        m = M["MMLP"]()
        x = torch.randn(cfg["B"], 2048, generator=g)
        y = torch.randn(cfg["B"], 2048, generator=g)

        def lf(out, y):
            return F.mse_loss(out.float(), y)
        tl = "MSE"
    return m.eval(), (x, y), lf, tl


def seq_len(model, cfg):
    """Attention sequence length of a pt/jx row's model (None: no attention)."""
    if model in ("gpt", "lblock"):
        return cfg["T"]
    if model == "vit":
        return (VIT["img"] // VIT["patch"]) ** 2 + 1      # patches plus the cls token
    return None


def prep(outdir):
    """Write every pt/jx row's initial weights and inputs (torch default init, torch.manual_seed(0),
    on the CPU) as .npz; a file already there is kept. Written to a temporary name, then renamed, so
    a broken run never leaves a half file that a later run would keep."""
    os.makedirs(outdir, exist_ok=True)
    done = set()
    for _, _, model, cfg in PJ_ROWS:
        fn = npz_name(model, cfg)
        dst = os.path.join(outdir, fn)
        if fn in done or os.path.exists(dst):
            done.add(fn)
            continue
        m, (x, y), _, _ = torch_case(model, cfg, "cpu")
        arrs = {"p:" + n: p.detach().numpy() for n, p in m.named_parameters()}
        arrs["x"], arrs["y"] = x.numpy(), y.numpy()
        tmp = dst + ".part.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, dst)
        done.add(fn)
        print("prep", fn, sum(a.size for k, a in arrs.items() if k.startswith("p:")), flush=True)
    return sorted(done)


def missing_data(outdir):
    """The .npz files of the pt/jx rows not yet in ``outdir``."""
    names = sorted({npz_name(model, cfg) for _, _, model, cfg in PJ_ROWS})
    return [n for n in names if not os.path.exists(os.path.join(outdir, n))]


# ============================================================================= torch side

def _log(line):
    print(line, flush=True)


def _reset_torch():
    import torch
    torch._dynamo.reset()
    torch.cuda.empty_cache()


def run_torch_ts(out, rows):
    """The ts rows' PyTorch baselines, built by bench_train_amp.py (as its gate sides)."""
    import torch
    import bench_train_amp as A
    for opt in TS_OPTS:
        for model in TS_MODELS:
            for dts in TS_DTYPES:
                row = ts_row(opt, model, dts)
                if not wanted(row, rows):
                    continue
                A._fresh_compile()
                dtype = getattr(torch, dts)
                torch.manual_seed(0)
                m, ex, data, tloss, loss_fn = A.make_case(model)
                g = torch.Generator().manual_seed(1)
                x, y = (t.cuda() for t in data(g))
                base = (f"bench_train_amp.py sides, autocast {dts}, {opt} fused=True, tf32 off, cudnn.benchmark"
                        + (", GradScaler (dynamic loss scale)" if dts == "float16" else ""))
                for side, mode in (("eager", None), ("compile", "default"), ("compile_max_autotune", "max-autotune")):
                    def build(side=side, mode=mode):
                        def mk():
                            f, _m = A.torch_step(m, loss_fn, dtype, mode, opt_kind=opt)
                            t0 = time.perf_counter()
                            l0 = float(f(x, y))
                            first = round(time.perf_counter() - t0, 2)
                            for _ in range(2):      # max-autotune records its CUDA graphs in these calls
                                f(x, y)
                            torch.cuda.synchronize()
                            return f, l0, first
                        (f, l0, first), retried = A.with_capture_retry(
                            mk, side, model, dts, reset=A._fresh_compile if mode else None, log=_log)
                        return (lambda: f(x, y)), {"loss0": l0, "first_call_s": first,
                                                   "capture_retries": len(retried)}
                    side_run(out, "ts", row, side, build, torch_sync, flags=f"{base}, torch.compile mode={mode}")
                    _reset_torch()

                def build_graph():
                    def mk():
                        rep, _m = A.eager_graph_step(m, loss_fn, dtype, x, y, opt_kind=opt)
                        return rep, float(rep())
                    (rep, l0), retried = A.with_capture_retry(mk, "eager_graph", model, dts, log=_log)
                    return rep, {"loss_first_replay": l0, "capture_retries": len(retried)}
                side_run(out, "ts", row, "eager_graph", build_graph, torch_sync,
                         flags=f"{base}, eager_graph_step: the eager step captured whole in one CUDA graph"
                               + (f" ({A.EAGER_GRAPH_LOSS_SCALE})" if dts == "float16" else ""))
                _reset_torch()


def run_truestar_ts(out, rows):
    """The ts rows' Truestar sides, built by bench_train_amp.py (TruestarStep, plain and graphed)."""
    import torch
    import bench_train_amp as A
    for opt in TS_OPTS:
        for model in TS_MODELS:
            for dts in TS_DTYPES:
                row = ts_row(opt, model, dts)
                if not wanted(row, rows):
                    continue
                dtype = getattr(torch, dts)
                torch.manual_seed(0)
                m, ex, data, tloss, loss_fn = A.make_case(model)
                g = torch.Generator().manual_seed(1)
                x, y = (t.cuda() for t in data(g))
                for side in ("truestar", "graph"):
                    def build(side=side):
                        def mk():
                            ts = A.TruestarStep(m, ex, tloss, dtype, graph=side == "graph", opt=opt)
                            t0 = time.perf_counter()
                            l0 = float(ts(x, y))
                            first = round(time.perf_counter() - t0, 2)
                            if side == "graph":     # the capture runs at the third call
                                for _ in range(3):
                                    ts(x, y)
                            torch.cuda.synchronize()
                            return ts, l0, first
                        (ts, l0, first), retried = A.with_capture_retry(mk, side, model, dts, log=_log)
                        return (lambda: ts(x, y)), {"loss0": l0, "first_call_s": first,
                                                    "verify_s": round(ts.cs.cp.verify_seconds, 2),
                                                    "capture_retries": len(retried)}
                    side_run(out, "ts", row, side, build, torch_sync,
                             flags=f"bench_train_amp.TruestarStep(amp=AutocastPolicy.cuda({dts}), {opt}), "
                                   f"CompiledTrainStep(graph={side == 'graph'}), default verification")
                    torch.cuda.empty_cache()


def run_torch(out, rows, sets):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    if "ts" in sets:
        run_torch_ts(out, rows)
    for set_, row, model, cfg in PJ_ROWS:
        if set_ not in sets or not wanted(row, rows):
            continue
        flex = model == "gpt" and cfg.get("attn") == "flex"
        if flex:
            sides = [("eager_sdpa", None), ("compile_flex", "default"), ("compile_flex_max_autotune", "max-autotune")]
            gside = "eager_graph_sdpa"
        else:
            sides = [("eager", None), ("compile", "default"), ("compile_max_autotune", "max-autotune")]
            gside = "eager_graph"
        for side, mode in sides:
            c = dict(cfg, attn="sdpa") if mode is None else cfg
            side_run(out, set_, row, side, lambda c=c, mode=mode: torch_build(model, c, mode), torch_sync,
                     flags=f"autocast bf16, AdamW(fused=True), mode={mode}, tf32 off, cudnn.benchmark"
                           + (", attention SDPA is_causal=True (eager class of the flex row)" if flex and mode is None
                              else ", flex_attention causal block mask" if flex else ""))
            _reset_torch()
        side_run(out, set_, row, gside, lambda: torch_graph_build(model, dict(cfg, attn="sdpa")), torch_sync,
                 flags="autocast bf16, AdamW(fused=True, capturable=True), bench_train_amp.eager_graph_step: "
                       "the eager step captured whole in one CUDA graph, tf32 off"
                       + (", attention SDPA is_causal=True (eager class of the flex row)" if flex else ""))
        _reset_torch()


def torch_build(model, cfg, mode):
    import torch
    m, (x, y), lf, _ = torch_case(model, cfg)
    m = m.cuda()
    x, y = x.cuda(), y.cuda()
    if model == "gpt" and cfg.get("attn") == "flex":
        from torch.nn.attention.flex_attention import create_block_mask

        def causal(b, h, qi, ki):
            return qi >= ki
        bm = create_block_mask(causal, None, None, cfg["T"], cfg["T"], device="cuda")
        for b in m.blocks:
            b.block_mask = bm
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, fused=True)

    def fwd(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
        return lf(o, y)
    f = fwd if mode is None else torch.compile(fwd, mode=mode)
    ostep = opt.step if mode is None else torch.compile(opt.step, mode=mode)

    def call():
        loss = f(x, y)
        loss.backward()
        ostep()
        opt.zero_grad(set_to_none=True)
        return loss
    t0 = time.perf_counter()
    l0 = float(call())
    first = time.perf_counter() - t0
    return call, {"loss0": l0, "first_call_s": round(first, 2)}


def torch_graph_build(model, cfg):
    """eager_cuda_graph of a pt/jx row: bench_train_amp.eager_graph_step with AdamW (wd 0.01, fused,
    capturable), autocast bf16, the row's own model, batch and loss."""
    import torch
    import bench_train_amp as A
    m, (x, y), lf, _ = torch_case(model, cfg)
    x, y = x.cuda(), y.cuda()

    def mk():
        rep, _m = A.eager_graph_step(m, lf, torch.bfloat16, x, y, opt_kind="adamw")
        return rep, float(rep())
    (rep, l0), retried = A.with_capture_retry(mk, "eager_graph", model, "bfloat16", log=_log)
    return rep, {"loss_first_replay": l0, "capture_retries": len(retried)}


# ============================================================================= truestar side

def run_truestar(out, rows, sets):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if "ts" in sets:
        run_truestar_ts(out, rows)
    memo = {}
    for set_, row, model, cfg in PJ_ROWS:
        if set_ not in sets or not wanted(row, rows):
            continue
        key = (model, cfg["B"], cfg.get("T"))
        if key in memo:      # the gpt pt and jx rows are the same step for Truestar: measured once
            rec = dict(memo[key])
            extra = {"preflight": rec["preflight"]} if "preflight" in rec else {}
            out.row(set_, row, "default", rec["side"], ms=rec.get("ms"), rounds=rec.get("rounds"),
                    inner=rec.get("inner"), error=rec.get("error"), check=rec.get("check"),
                    flags=rec.get("flags"), notes=f"same measurement as row {rec['row']!r} (identical step)",
                    **extra)
            continue
        rec = side_run(out, set_, row, "graph", lambda: ts_build(model, dict(cfg, attn="sdpa")), torch_sync,
                       flags="build_train_step(amp=AutocastPolicy.cuda(bf16), AdamW(1e-3, wd 0.01)), "
                             "CompiledTrainStep(graph=True), default verification")
        memo[key] = rec
        torch.cuda.empty_cache()


def ts_build(model, cfg):
    import torch
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    m, (x, y), _, tl = torch_case(model, cfg)
    x, y = x.cuda(), y.cuda()
    t0 = time.perf_counter()
    prog = ir.import_module(copy.deepcopy(m).eval(), (x.cpu(),))
    loss = getattr(T, tl)()
    step = T.build_train_step(prog, loss, T.AdamW(LR, weight_decay=0.01), params=m,
                              amp=T.AutocastPolicy.cuda(torch.bfloat16))
    cs = CompiledTrainStep(step, "cuda", graph=True)

    def call():
        return cs(x, y, lr=LR)[0]
    l0 = float(call())
    return call, {"loss0": l0, "first_call_s": round(time.perf_counter() - t0, 2)}


# ============================================================================= shared side runner

def side_run(out, set_, row, side, build, sync, flags="", cls="default", inner=None, **extra):
    """Build, time (bench_v2_common.timed: the gate case first) and write one side. A failure is an
    error row; a gate refusal (SystemExit) is not caught."""
    try:
        call, check = build()
        ms, rounds, inn = timed(call, sync, inner=inner)
        try:
            check["loss_after"] = float(np.asarray(_host(call())))
        except Exception:  # noqa: BLE001
            pass
        return out.row(set_, row, cls, side, ms=ms, rounds=rounds, inner=inn, check=check, flags=flags, **extra)
    except Exception as e:  # noqa: BLE001 (a failed side is a row; never BaseException: a refusal exits)
        print(traceback.format_exc()[-3000:], file=sys.stderr, flush=True)
        return out.row(set_, row, cls, side, error=f"{type(e).__name__}: {e}", flags=flags, **extra)


def _host(v):
    if isinstance(v, tuple):
        v = v[-1]
    torch = sys.modules.get("torch")        # never imported here: the JAX child has no torch
    if torch is not None and isinstance(v, torch.Tensor):
        return v.detach().float().cpu().numpy()
    return np.asarray(v, dtype=np.float32)


# ============================================================================= JAX side

def jax_lib():
    import jax
    import jax.numpy as jnp
    from jax import lax

    f32 = jnp.float32

    def lin(w, b, x, dt):
        """torch layout weight [out, in]; autocast: inputs and weight to dt, output dt."""
        y = lax.dot_general(x.astype(dt), w.astype(dt), (((x.ndim - 1,), (1,)), ((), ())))
        return y if b is None else y + b.astype(dt)

    def layer_norm(x, w, b, eps=1e-5):
        x = x.astype(f32)
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) * lax.rsqrt(var + eps) * w + b

    def rms(x, w, eps):
        x = x.astype(f32)
        return x * lax.rsqrt((x * x).mean(-1, keepdims=True) + eps) * w

    def ce(logits, y):
        logits = logits.astype(f32)
        lse = jax.nn.logsumexp(logits, -1)
        pick = jnp.take_along_axis(logits, y[..., None], -1)[..., 0]
        return (lse - pick).mean()

    def attn(q, k, v, impl, causal):
        """q [B,T,N,H], k/v [B,S,K,H] in the compute dtype."""
        if impl == "einsum":
            B, T, N, H = q.shape
            K = k.shape[2]
            qg = q.reshape(B, T, K, N // K, H)
            s = jnp.einsum("btkgh,bskh->bkgts", qg, k, preferred_element_type=f32) / math.sqrt(H)
            if causal:
                msk = jnp.tril(jnp.ones((T, k.shape[1]), bool))
                s = jnp.where(msk, s, -jnp.inf)
            p = jax.nn.softmax(s, -1).astype(q.dtype)
            o = jnp.einsum("bkgts,bskh->btkgh", p, v)
            return o.reshape(B, T, N, H)
        return jax.nn.dot_product_attention(q, k, v, is_causal=causal, implementation=impl)

    # ---- optimizers (float32 master weights and state)
    def sgd_init(p):
        return {"buf": jax.tree.map(jnp.zeros_like, p)}

    def sgd_upd(p, g, s, t):
        buf = jax.tree.map(lambda b, gg: 0.9 * b + gg, s["buf"], g)
        return jax.tree.map(lambda pp, b: pp - LR * b, p, buf), {"buf": buf}

    def adamw_init(p):
        z = jax.tree.map(jnp.zeros_like, p)
        return {"m": z, "v": jax.tree.map(jnp.zeros_like, p)}

    def adamw_upd(p, g, s, t, b1=0.9, b2=0.999, eps=1e-8, wd=0.01):
        tt = t.astype(f32)
        bc1 = 1 - b1 ** tt
        bc2 = 1 - b2 ** tt
        m = jax.tree.map(lambda a, gg: b1 * a + (1 - b1) * gg, s["m"], g)
        v = jax.tree.map(lambda a, gg: b2 * a + (1 - b2) * gg * gg, s["v"], g)
        newp = jax.tree.map(lambda pp, mm, vv: pp * (1 - LR * wd) - (LR / bc1) * mm / (jnp.sqrt(vv) / jnp.sqrt(bc2) + eps),
                            p, m, v)
        return newp, {"m": m, "v": v}

    def make_step(loss_fn, opt, fp16):
        """loss_fn(params, x, y) -> float32 loss. State (params, opt state, t, scaler). Returns jitted
        step(state, x, y) -> (state, loss), state donated."""
        init, upd = (sgd_init, sgd_upd) if opt == "sgd" else (adamw_init, adamw_upd)

        def init_state(params):
            sc = {"scale": jnp.asarray(2.0 ** 16, f32), "tracker": jnp.asarray(0, jnp.int32)}
            return (params, init(params), jnp.asarray(0, jnp.int32), sc)

        def step(state, x, y):
            params, os_, t, sc = state
            t = t + 1
            if not fp16:
                loss, g = jax.value_and_grad(loss_fn)(params, x, y)
                params, os_ = upd(params, g, os_, t)
                return (params, os_, t, sc), loss

            def scaled(p):
                l = loss_fn(p, x, y)
                return l * sc["scale"], l
            (_, loss), g = jax.value_and_grad(scaled, has_aux=True)(params)
            inv = 1.0 / sc["scale"]
            g = jax.tree.map(lambda a: a * inv, g)
            finite = jnp.all(jnp.asarray([jnp.all(jnp.isfinite(a)) for a in jax.tree.leaves(g)]))
            np_, nos = upd(params, g, os_, t)
            params = jax.tree.map(lambda a, b: jnp.where(finite, a, b), np_, params)
            os_ = jax.tree.map(lambda a, b: jnp.where(finite, a, b), nos, os_)
            t = jnp.where(finite, t, t - 1)       # a skipped step does not advance AdamW's count
            tr = jnp.where(finite, sc["tracker"] + 1, 0)
            grow = tr >= 2000
            scale = jnp.where(finite, jnp.where(grow, sc["scale"] * 2.0, sc["scale"]), sc["scale"] * 0.5)
            tr = jnp.where(grow, 0, tr)
            return (params, os_, t, {"scale": scale, "tracker": tr}), loss
        return init_state, jax.jit(step, donate_argnums=(0,))

    return dict(jax=jax, jnp=jnp, lax=lax, lin=lin, layer_norm=layer_norm, rms=rms, ce=ce, attn=attn,
                make_step=make_step, f32=f32)


def jax_ts_case(L, model, dt, impl, seed=0):
    """(params, x, y, loss_fn(params, x, y)) of the official ts model in plain jax (torch layout weights)."""
    jnp, lax, jax = L["jnp"], L["lax"], L["jax"]
    lin, ln, rms, ce, attn = L["lin"], L["layer_norm"], L["rms"], L["ce"], L["attn"]
    rng = np.random.default_rng(seed)
    f32 = np.float32

    def W(o, i, *k):
        fan = i * int(np.prod(k)) if k else i
        bd = 1 / math.sqrt(fan)
        return rng.uniform(-bd, bd, (o, i) + tuple(k)).astype(f32)

    def Bv(o, fan):
        bd = 1 / math.sqrt(fan)
        return rng.uniform(-bd, bd, (o,)).astype(f32)
    if model == "mlp":
        dims, B = (1024, 4096, 4096, 1024), 512
        p = {f"w{i}": W(dims[i + 1], dims[i]) for i in range(3)}
        p.update({f"b{i}": Bv(dims[i + 1], dims[i]) for i in range(3)})
        x = rng.standard_normal((B, 1024)).astype(f32)
        y = rng.integers(0, 1024, (B,)).astype(np.int32)

        def fwd(p, x):
            h = jax.nn.relu(lin(p["w0"], p["b0"], x, dt))
            h = jax.nn.gelu(lin(p["w1"], p["b1"], h, dt), approximate=False)
            return lin(p["w2"], p["b2"], h, dt)

        def loss(p, x, y):
            return ce(fwd(p, x), y)
    elif model == "tel":
        d, h, ff, s, B = 512, 8, 2048, 256, 32
        p = {"in_w": W(3 * d, d), "in_b": np.zeros(3 * d, f32), "out_w": W(d, d), "out_b": np.zeros(d, f32),
             "l1_w": W(ff, d), "l1_b": Bv(ff, d), "l2_w": W(d, ff), "l2_b": Bv(d, ff),
             "n1_w": np.ones(d, f32), "n1_b": np.zeros(d, f32), "n2_w": np.ones(d, f32), "n2_b": np.zeros(d, f32)}
        x = rng.standard_normal((B, s, d)).astype(f32)
        y = rng.standard_normal((B, s, d)).astype(f32)

        def fwd(p, x):
            Bn, S, D = x.shape
            qkv = lin(p["in_w"], p["in_b"], x, dt).reshape(Bn, S, 3, h, D // h)
            a = attn(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], impl, False).reshape(Bn, S, D)
            x = ln(x + lin(p["out_w"], p["out_b"], a, dt), p["n1_w"], p["n1_b"])
            f = lin(p["l2_w"], p["l2_b"], jax.nn.relu(lin(p["l1_w"], p["l1_b"], x, dt)), dt)
            return ln(x + f, p["n2_w"], p["n2_b"])

        def loss(p, x, y):
            return ((fwd(p, x).astype(jnp.float32) - y) ** 2).mean()
    elif model == "llama":
        d, H, K, ff, s, V, B = 512, 8, 2, 1408, 256, 4096, 8
        hd = d // H
        p = {}
        for i in range(2):
            p.update({f"b{i}.n1": np.ones(d, f32), f"b{i}.n2": np.ones(d, f32), f"b{i}.q": W(d, d),
                      f"b{i}.k": W(K * hd, d), f"b{i}.v": W(K * hd, d), f"b{i}.o": W(d, d),
                      f"b{i}.gate": W(ff, d), f"b{i}.up": W(ff, d), f"b{i}.down": W(d, ff)})
        p["norm"] = np.ones(d, f32)
        p["head"] = W(V, d)
        inv = 1.0 / (10000 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        ang = np.arange(s)[:, None] * inv[None, :]
        cos = jnp.asarray(np.concatenate([np.cos(ang)] * 2, -1).astype(f32))[None, :, None, :]
        sin = jnp.asarray(np.concatenate([np.sin(ang)] * 2, -1).astype(f32))[None, :, None, :]
        x = rng.standard_normal((B, s, d)).astype(f32)
        y = rng.integers(0, V, (B, s)).astype(np.int32)

        def rope(t):
            a, b = t[..., : hd // 2], t[..., hd // 2:]
            return t * cos + jnp.concatenate([-b, a], -1) * sin   # float32 (cos is float32), as autocast

        def fwd(p, x):
            Bn, S, D = x.shape
            for i in range(2):
                hh = rms(x, p[f"b{i}.n1"], 1e-6)
                q = rope(lin(p[f"b{i}.q"], None, hh, dt).reshape(Bn, S, H, hd)).astype(dt)
                k = rope(lin(p[f"b{i}.k"], None, hh, dt).reshape(Bn, S, K, hd)).astype(dt)
                v = lin(p[f"b{i}.v"], None, hh, dt).reshape(Bn, S, K, hd)
                a = attn(q, k, v, impl, True).reshape(Bn, S, D)
                x = x + lin(p[f"b{i}.o"], None, a, dt)
                hh = rms(x, p[f"b{i}.n2"], 1e-6)
                x = x + lin(p[f"b{i}.down"], None, jax.nn.silu(lin(p[f"b{i}.gate"], None, hh, dt))
                            * lin(p[f"b{i}.up"], None, hh, dt), dt)
            return lin(p["head"], None, rms(x, p["norm"], 1e-6), dt)

        def loss(p, x, y):
            o = fwd(p, x)
            return ce(o[:, :-1], y[:, 1:])
    elif model == "resnet18":
        B = 32
        p = {"stem": W(64, 3, 7, 7), "stem_bn_w": np.ones(64, f32), "stem_bn_b": np.zeros(64, f32)}
        blocks, cin = [], 64
        for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            for j in range(2):
                st = stride if j == 0 else 1
                n = f"l{len(blocks)}"
                p[n + ".c1"] = W(cout, cin, 3, 3)
                p[n + ".c2"] = W(cout, cout, 3, 3)
                for bn in ("bn1", "bn2"):
                    p[f"{n}.{bn}_w"], p[f"{n}.{bn}_b"] = np.ones(cout, f32), np.zeros(cout, f32)
                down = st != 1 or cin != cout
                if down:
                    p[n + ".dc"] = W(cout, cin, 1, 1)
                    p[n + ".dbn_w"], p[n + ".dbn_b"] = np.ones(cout, f32), np.zeros(cout, f32)
                blocks.append((n, st, down))
                cin = cout
        p["fc_w"], p["fc_b"] = W(1000, 512), Bv(1000, 512)
        x = rng.standard_normal((B, 224, 224, 3)).astype(f32)      # NHWC (XLA's preferred layout)
        y = rng.integers(0, 1000, (B,)).astype(np.int32)
        inv_std = 1.0 / math.sqrt(1.0 + 1e-5)       # eval batch norm, running mean 0 and var 1

        def conv(x, w, s, pad):
            return lax.conv_general_dilated(x.astype(dt), w.astype(dt), (s, s), [(pad, pad), (pad, pad)],
                                            dimension_numbers=("NHWC", "OIHW", "NHWC"))

        def bn(x, w, b):
            return (x.astype(jnp.float32) * (w * inv_std) + b).astype(dt)

        def fwd(p, x):
            h = jax.nn.relu(bn(conv(x, p["stem"], 2, 3), p["stem_bn_w"], p["stem_bn_b"]))
            # max pool 3x3 stride 2 pad 1: the max of 9 strided slices of the -inf padded map
            # (differentiable everywhere; a generic reduce_window had no reverse rule here)
            hp = jnp.pad(h, [(0, 0), (1, 1), (1, 1), (0, 0)], constant_values=-jnp.inf)
            Ho, Wo = (h.shape[1] + 2 - 3) // 2 + 1, (h.shape[2] + 2 - 3) // 2 + 1
            m = None
            for di in range(3):
                for dj in range(3):
                    s = lax.slice(hp, (0, di, dj, 0), (hp.shape[0], di + 2 * (Ho - 1) + 1, dj + 2 * (Wo - 1) + 1,
                                                       hp.shape[3]), (1, 2, 2, 1))
                    m = s if m is None else jnp.maximum(m, s)
            h = m
            for n, st, down in blocks:
                yy = jax.nn.relu(bn(conv(h, p[n + ".c1"], st, 1), p[n + ".bn1_w"], p[n + ".bn1_b"]))
                yy = bn(conv(yy, p[n + ".c2"], 1, 1), p[n + ".bn2_w"], p[n + ".bn2_b"])
                sc = h if not down else bn(conv(h, p[n + ".dc"], st, 0), p[n + ".dbn_w"], p[n + ".dbn_b"])
                h = jax.nn.relu(yy + sc)
            return lin(p["fc_w"], p["fc_b"], h.mean((1, 2)), dt)

        def loss(p, x, y):
            return ce(fwd(p, x), y)
    else:
        raise SystemExit(model)
    return p, x, y, loss


def run_jax_ts(out, rows):
    L = jax_lib()
    jax, jnp = L["jax"], L["jnp"]
    for opt in TS_OPTS:
        for model in TS_MODELS:
            for dts in TS_DTYPES:
                row = ts_row(opt, model, dts)
                if not wanted(row, rows):
                    continue
                dt = getattr(jnp, dts)
                impls = [("jit_xla", "xla"), ("jit_cudnn", "cudnn")] if model in ("tel", "llama") else [("jit", None)]
                for side, impl in impls:
                    def build(model=model, dt=dt, impl=impl, dts=dts, opt=opt):
                        p, x, y, loss = jax_ts_case(L, model, dt, impl)
                        p = jax.tree.map(jnp.asarray, p)
                        x, y = jnp.asarray(x), jnp.asarray(y)
                        with jax.default_matmul_precision("highest"):
                            ref = float(jax.jit(jax_ts_case(L, model, jnp.float32, "xla" if impl else None)[3])(p, x, y))
                        init_state, step = L["make_step"](loss, opt, dts == "float16")
                        st = [init_state(p)]

                        def call():
                            st[0], l = step(st[0], x, y)
                            return (st[0], l)
                        t0 = time.perf_counter()
                        l0 = float(call()[1])
                        chk = {"loss0": l0, "loss0_f32_ref": ref, "rel": abs(l0 - ref) / max(abs(ref), 1e-9),
                               "first_call_s": round(time.perf_counter() - t0, 2)}
                        return call, chk
                    side_run(out, "ts", row, side, build, jax_sync,
                             flags=f"jax.jit donate_argnums=(0,), {dts} compute float32 master, "
                                   f"attention implementation={impl}, opt={opt}"
                                   + (", dynamic loss scale (GradScaler defaults)" if dts == "float16" else ""))


# ---- JAX pt/jx models (weights from the torch prep npz, torch layout)

def jax_pj_case(L, model, cfg, impl, scan=False):
    jax, jnp, lax = L["jax"], L["jnp"], L["lax"]
    lin, ln, rms, ce, attn = L["lin"], L["layer_norm"], L["rms"], L["ce"], L["attn"]
    z = np.load(os.path.join(data_dir(), npz_name(model, cfg)))
    P = {k[2:]: z[k] for k in z.files if k.startswith("p:")}
    x, y = z["x"], z["y"]
    dt = jnp.bfloat16
    if model == "gpt":
        nl, H = GPT["layers"], GPT["heads"]
        T = cfg["T"]
        keys = ("ln1.weight", "ln1.bias", "qkv.weight", "qkv.bias", "proj.weight", "proj.bias",
                "ln2.weight", "ln2.bias", "fc.weight", "fc.bias", "fcp.weight", "fcp.bias")
        if scan:
            p = {"blocks": {k: np.stack([P[f"blocks.{i}.{k}"] for i in range(nl)]) for k in keys}}
        else:
            p = {"blocks": [{k: P[f"blocks.{i}.{k}"] for k in keys} for i in range(nl)]}
        p.update(wte=P["wte.weight"], wpe=P["wpe.weight"], lnf_w=P["ln_f.weight"], lnf_b=P["ln_f.bias"])
        x = x.astype(np.int32)
        y = y.astype(np.int32)

        def block(xx, b):
            Bn, S, D = xx.shape
            qkv = lin(b["qkv.weight"], b["qkv.bias"], ln(xx, b["ln1.weight"], b["ln1.bias"]), dt)
            qkv = qkv.reshape(Bn, S, 3, H, D // H)
            a = attn(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], impl, True).reshape(Bn, S, D)
            xx = xx + lin(b["proj.weight"], b["proj.bias"], a, dt)
            hh = jax.nn.gelu(lin(b["fc.weight"], b["fc.bias"], ln(xx, b["ln2.weight"], b["ln2.bias"]), dt),
                             approximate=True)
            return xx + lin(b["fcp.weight"], b["fcp.bias"], hh, dt)

        def fwd(p, idx):
            h = p["wte"][idx] + p["wpe"][None, :T]
            if scan:
                h, _ = lax.scan(lambda c, b: (block(c, b), None), h, p["blocks"])
            else:
                for b in p["blocks"]:
                    h = block(h, b)
            return lin(p["wte"], None, ln(h, p["lnf_w"], p["lnf_b"]), dt)

        def loss(p, idx, tok):
            o = fwd(p, idx)
            return ce(o[:, :-1], tok[:, 1:])
    elif model == "lblock":
        c = LB
        d, Hh, K = c["d"], c["heads"], c["kv"]
        hd = d // Hh
        T = cfg["T"]
        p = {k: v for k, v in P.items()}
        inv = 1.0 / (c["theta"] ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
        ang = np.arange(T, dtype=np.float32)[:, None] * inv[None, :]
        cos = jnp.asarray(np.concatenate([np.cos(ang)] * 2, -1))[None, :, None, :]
        sin = jnp.asarray(np.concatenate([np.sin(ang)] * 2, -1))[None, :, None, :]

        def rope(t):
            a, b = t[..., : hd // 2], t[..., hd // 2:]
            return t * cos + jnp.concatenate([-b, a], -1) * sin

        def fwd(p, x):
            Bn, S, D = x.shape
            hh = rms(x, p["n1.weight"], 1e-5)
            q = rope(lin(p["q.weight"], None, hh, dt).reshape(Bn, S, Hh, hd)).astype(dt)
            k = rope(lin(p["k.weight"], None, hh, dt).reshape(Bn, S, K, hd)).astype(dt)
            v = lin(p["v.weight"], None, hh, dt).reshape(Bn, S, K, hd)
            a = attn(q, k, v, impl, True).reshape(Bn, S, D)
            x = x + lin(p["o.weight"], None, a, dt)
            hh = rms(x, p["n2.weight"], 1e-5)
            return x + lin(p["down.weight"], None, jax.nn.silu(lin(p["gate.weight"], None, hh, dt))
                           * lin(p["up.weight"], None, hh, dt), dt)

        def loss(p, x, y):
            return ((fwd(p, x).astype(jnp.float32) - y) ** 2).mean()
    elif model == "vit":
        c = VIT
        nl, H = c["layers"], c["heads"]
        keys = ("ln1.weight", "ln1.bias", "qkv.weight", "qkv.bias", "proj.weight", "proj.bias",
                "ln2.weight", "ln2.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")
        p = {"blocks": [{k: P[f"blocks.{i}.{k}"] for k in keys} for i in range(nl)]}
        p.update(patch_w=P["patch.weight"], patch_b=P["patch.bias"], cls=P["cls"], pos=P["pos"],
                 ln_w=P["ln.weight"], ln_b=P["ln.bias"], head_w=P["head.weight"], head_b=P["head.bias"])
        x = np.ascontiguousarray(x.transpose(0, 2, 3, 1))      # NHWC for XLA (same numbers)

        def fwd(p, x):
            pt = lax.conv_general_dilated(x.astype(dt), p["patch_w"].astype(dt), (16, 16), "VALID",
                                          dimension_numbers=("NHWC", "OIHW", "NHWC")) + p["patch_b"].astype(dt)
            Bn = pt.shape[0]
            pt = pt.reshape(Bn, -1, c["d"])
            h = jnp.concatenate([jnp.broadcast_to(p["cls"].astype(dt), (Bn, 1, c["d"])), pt], 1) + p["pos"]
            for b in p["blocks"]:
                _, S, D = h.shape
                qkv = lin(b["qkv.weight"], b["qkv.bias"], ln(h, b["ln1.weight"], b["ln1.bias"], 1e-6), dt)
                qkv = qkv.reshape(Bn, S, 3, H, D // H)
                a = attn(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], impl, False).reshape(Bn, S, D)
                h = h + lin(b["proj.weight"], b["proj.bias"], a, dt)
                hh = jax.nn.gelu(lin(b["fc1.weight"], b["fc1.bias"], ln(h, b["ln2.weight"], b["ln2.bias"], 1e-6), dt),
                                 approximate=False)
                h = h + lin(b["fc2.weight"], b["fc2.bias"], hh, dt)
            return lin(p["head_w"], p["head_b"], ln(h, p["ln_w"], p["ln_b"], 1e-6)[:, 0], dt)

        def loss(p, x, y):
            return ce(fwd(p, x), y)
        y = y.astype(np.int32)
    else:   # mixed precision MLP: bf16 operands, float32 results (preferred_element_type)
        p = dict(P)

        def plin(w, b, x):
            return lax.dot_general(x.astype(dt), w.astype(dt), (((x.ndim - 1,), (1,)), ((), ())),
                                   preferred_element_type=jnp.float32) + b

        def fwd(p, x):
            h = jax.nn.gelu(plin(p["l0.weight"], p["l0.bias"], x), approximate=True)
            h = jax.nn.gelu(plin(p["l1.weight"], p["l1.bias"], h), approximate=True)
            return plin(p["l2.weight"], p["l2.bias"], h)

        def loss(p, x, y):
            return ((fwd(p, x) - y) ** 2).mean()
    return p, x, y, loss


def run_jax_pj(out, rows, sets):
    L = jax_lib()
    jax, jnp = L["jax"], L["jnp"]
    for set_, row, model, cfg in PJ_ROWS:
        if set_ not in sets or not wanted(row, rows):
            continue
        if model == "gpt":
            variants = [("jit_scan_xla", "xla", True), ("jit_scan_cudnn", "cudnn", True),
                        ("jit_unrolled_xla", "xla", False), ("jit_unrolled_cudnn", "cudnn", False)]
        elif model in ("lblock", "vit"):
            variants = [("jit_xla", "xla", False), ("jit_cudnn", "cudnn", False)]
        else:
            variants = [("jit", None, False)]
        S = seq_len(model, cfg)
        why = cudnn_attention_unsupported(S, S) if S else None
        if why:     # not attempted: the reason goes in the notes of the row's XLA side(s)
            variants = [v for v in variants if v[1] != "cudnn"]
        for side, impl, scan in variants:
            extra = {"notes": why} if why and impl == "xla" else {}

            def build(model=model, cfg=cfg, impl=impl, scan=scan):
                p, x, y, loss = jax_pj_case(L, model, cfg, impl, scan)
                p = jax.tree.map(jnp.asarray, p)
                x, y = jnp.asarray(x), jnp.asarray(y)
                init_state, step = L["make_step"](loss, "adamw", False)
                st = [init_state(p)]

                def call():
                    st[0], l = step(st[0], x, y)
                    return (st[0], l)
                t0 = time.perf_counter()
                l0 = float(call()[1])
                return call, {"loss0": l0, "first_call_s": round(time.perf_counter() - t0, 2)}
            side_run(out, set_, row, side, build, jax_sync,
                     flags=f"jax.jit donate_argnums=(0,), bf16 compute float32 master weights, plain jax AdamW, "
                           f"attention implementation={impl}, lax.scan={scan}"
                           + (", dot_general preferred_element_type=float32" if model == "mmlp" else ""),
                     **extra)
            jax.clear_caches()


# ============================================================================= main

def with_default_sets(argv, sets=DEFAULT_SETS):
    """The gate pass of S1 runs every set (ts, pt, jx) unless --sets says otherwise."""
    if any(a == "--sets" or a.startswith("--sets=") for a in argv):
        return list(argv)
    return ["--sets", sets] + list(argv)


def gate_pass(argv, run=subprocess.call):
    """The gate pass: --prep in this interpreter (torch) when the JAX child needs pt/jx data, then
    bench_v2_common.orchestrate (one child per framework, one result)."""
    argv = with_default_sets(argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--sets", default=DEFAULT_SETS)
    ap.add_argument("--frameworks", default=",".join(C.FRAMEWORKS))
    a, _ = ap.parse_known_args(argv)
    d = data_dir()
    os.environ[DATA_ENV] = d            # the children read the same folder
    if "jax" in a.frameworks.split(",") and ({"pt", "jx"} & set(a.sets.split(","))) and missing_data(d):
        rc = run([sys.executable, os.path.abspath(__file__), "--prep", d])
        if rc != 0 or missing_data(d):
            raise SystemExit(f"bench_v2_s1.py --prep {d} failed (rc {rc}; missing {missing_data(d)})")
    return C.orchestrate(os.path.abspath(__file__), argv, run=run)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if any(a == "--prep" or a.startswith("--prep=") for a in argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--prep", required=True)
        prep(ap.parse_args(argv).prep)
        return 0
    if C.orchestrating(["bench_v2_s1.py"] + argv):     # the gate pass: every framework, one result file
        return gate_pass(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=["torch", "jax", "truestar"], required=True)
    ap.add_argument("--sets", default=DEFAULT_SETS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="")
    a = ap.parse_args(argv)
    out = Out(a.out, GROUP, a.framework)
    sets = a.sets.split(",")
    if a.framework == "jax":
        if "ts" in sets:
            run_jax_ts(out, a.rows)
        if "pt" in sets or "jx" in sets:
            run_jax_pj(out, a.rows, sets)
    elif a.framework == "torch":
        run_torch(out, a.rows, sets)
    else:
        run_truestar(out, a.rows, sets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
