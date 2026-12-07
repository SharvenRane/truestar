"""Decode attention and one Llama style decode block: Truestar against cuDNN / flash SDPA and
torch.compile max-autotune, on one idle GPU, same process, interleaved rounds.

    PYTHONPATH=src python scripts/bench_decode_gap.py --json out.json
    PYTHONPATH=src python scripts/bench_decode_gap.py --what attn --batches 1 --contexts 8192

Cases: q [B, 16, 1, 128], K and V [B, 4, N, 128] (grouped query attention 4:1, the fair bench
shapes), and the fair bench decode block (d 2048, 16 q heads, 4 KV heads, SwiGLU 5632, the KV cache
written at position N - 1 and fully live). Tools:

* ``sdpa_<backend>``: eager F.scaled_dot_product_attention with each backend forced (flash,
  efficient, cudnn), and ``sdpa_default`` with PyTorch's own choice; the fastest forced one is also
  timed replayed from a CUDA graph (``sdpa_graph``).
* ``compile_maxat``: torch.compile(mode="max-autotune") (CUDA graphs included).
* ``compile_ro``: torch.compile(mode="reduce-overhead"): default inductor kernels replayed from CUDA
  graph trees, PyTorch's own low launch overhead mode (``--tools`` ``ro``). For both compiled sides
  ``cudagraph_skips`` records how many graphs inductor declined (an in place cache write can make
  it skip; the side then runs ungraphed and the row says so).
* ``truestar``: compile_program, default mode, called as a user does (automatic graphs from the
  second call); ``truestar_graph``: cp.graphed(); ``truestar_det``: deterministic=True, graphed
  (fixed split KV chunk of DET_KV_CHUNK keys). Every Truestar first call is checked against float64
  by Truestar itself (TRUESTAR_VERIFY default).
* Output semantics (``--tools static``, on by default): sdpa_graph returns its CUDA graph's own
  output buffer, overwritten by the next replay. The attention rows time each Truestar graphed side
  that way too (``truestar_graph_static``, ``truestar_det_static``, ``truestar_lumen_graph_static``:
  ``cp.graphed(outputs="static")``), and sdpa_graph with a fresh output tensor per call
  (``sdpa_graph_copy``), the semantics of ``truestar_graph`` (``outputs="ring"``).

Timing: per case, every tool is warmed up, then ``--rounds`` rounds; in each round the tools run in
a shuffled order, each warmed for about 0.5 s right before its samples; a sample is G calls issued
back to back and one device sync, divided by G (G fixed per tool, a sample about 5 ms). Reported:
median, p10 and p90 over all samples. Errors: max |out - ref| / max |ref| against a float64 run of
the same math on the same inputs. Roofline: bytes the step must read (K, V, weights) over the
median time, against the GPU's peak bandwidth.
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import truestar_bench_stop as ST  # noqa: E402
import bench_compile_state as CS  # noqa: E402
LAST_STOP = {}
import torch.nn.functional as F
import warnings

warnings.filterwarnings("ignore")

PEAK_GBS = {"L4": 300.0, "RTX 5070 Ti": 896.0, "A10G": 600.0, "T4": 320.0, "L40S": 864.0}
H, KV, HD, DIM, FFN = 16, 4, 128, 2048, 5632
# Each Truestar attention side also replayed with outputs="static": the graph's own output buffer,
# what sdpa_graph returns (its pair with a fresh output tensor is sdpa_graph_copy).
STATIC_SIDE = {"truestar": "truestar_graph_static", "truestar_det": "truestar_det_static",
               "truestar_lumen": "truestar_lumen_graph_static"}



def peak_gbs(gpu_name):
    """The published DRAM bandwidth of the GPU, by the longest table key in its name ("L4" is in
    "NVIDIA L40S" too: the first match gave the L40S 300 GB/s and rooflines over 200%)."""
    keys = [k for k in PEAK_GBS if k in gpu_name]
    return PEAK_GBS[max(keys, key=len)] if keys else None


class DecodeAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class DecodeBlock(nn.Module):
    """The fair bench block: caches written with index_copy (functional) at pos."""

    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(DIM), RMSNorm(DIM)
        self.wq = nn.Linear(DIM, H * HD, bias=False)
        self.wk = nn.Linear(DIM, KV * HD, bias=False)
        self.wv = nn.Linear(DIM, KV * HD, bias=False)
        self.wo = nn.Linear(H * HD, DIM, bias=False)
        self.w1 = nn.Linear(DIM, FFN, bias=False)
        self.w3 = nn.Linear(DIM, FFN, bias=False)
        self.w2 = nn.Linear(FFN, DIM, bias=False)

    @staticmethod
    def rot(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    def qkv(self, x, cos, sin):
        B = x.shape[0]
        a = self.n1(x)
        q = self.rot(self.wq(a).view(B, 1, H, HD).transpose(1, 2), cos, sin)
        k = self.rot(self.wk(a).view(B, 1, KV, HD).transpose(1, 2), cos, sin)
        v = self.wv(a).view(B, 1, KV, HD).transpose(1, 2)
        return q, k, v

    def tail(self, x, o):
        B = x.shape[0]
        x = x + self.wo(o.transpose(1, 2).reshape(B, 1, H * HD))
        b = self.n2(x)
        return x + self.w2(F.silu(self.w1(b)) * self.w3(b))

    def forward(self, x, cos, sin, pos, kc, vc):
        q, k, v = self.qkv(x, cos, sin)
        kc = kc.index_copy(2, pos, k)
        vc = vc.index_copy(2, pos, v)
        o = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)
        return self.tail(x, o), kc, vc


class DecodeBlockInplace(DecodeBlock):
    def forward(self, x, cos, sin, pos, kc, vc):
        q, k, v = self.qkv(x, cos, sin)
        kc.index_copy_(2, pos, k)
        vc.index_copy_(2, pos, v)
        o = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)
        return self.tail(x, o)


def _fresh_compile():
    """every case starts from a clean torch.compile state (scripts/bench_compile_state.py),
    before its torch.compile sides are built and outside every timer."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()


def rope(pos, hd=HD, theta=10000.0):
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    f = torch.tensor([float(pos)], dtype=torch.float64)[:, None] * inv[None]
    f = torch.cat((f, f), dim=-1)
    return f.cos(), f.sin()


def sync():
    torch.cuda.synchronize()


def rel(out, ref):
    out, ref = out.double(), ref.double()
    return float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def timer_g(call, warm_calls=40, looks=3):
    """Calls per sample, G: about 5 ms of calls. Estimated on warm calls, the fastest of ``looks``
    batches of 5 after ``warm_calls`` calls, the same for every tool: a tool whose first calls do
    one time work (a graph recording its output slots, a lazy tune) once got G from those calls
    (2026-12-06, S4 on the L40S: every Truestar side G 1 to 10 against 8 to 300 for the baselines,
    so its samples carried a device sync per one to ten calls the baselines spread over hundreds)."""
    for _ in range(warm_calls):
        call()
    sync()
    est = float("inf")
    for _ in range(looks):
        t0 = time.perf_counter()
        for _ in range(5):
            call()
        sync()
        est = min(est, (time.perf_counter() - t0) / 5)
    est = max(est, 1e-6)
    return int(min(2000, max(1, math.ceil(0.005 / est))))


def warm(call, seconds):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(20):
            call()
        sync()


def run_rounds(tools, rounds, samples, warm_s, seed):
    gs = {n: timer_g(c) for n, c in tools.items()}
    # rounds through truestar_bench_stop: every Truestar tool vs every baseline, early stop only when decisive
    row = ST.Row(list(tools), truestar=[n for n in tools if n.startswith("truestar")], max_rounds=rounds,
                 seed=seed, label="decode")
    for order in row.rounds(seed=seed):
        got = {}
        for n in order:
            c, G = tools[n], gs[n]
            warm(c, warm_s)
            got[n] = []
            for _ in range(samples):
                sync()
                t0 = time.perf_counter()
                for _ in range(G):
                    c()
                sync()
                got[n].append((time.perf_counter() - t0) * 1e3 / G)
        row.add_round(got)
    res = row.samples()
    LAST_STOP.clear()
    LAST_STOP.update(row.result())
    out = {}
    for n, xs in res.items():
        xs = sorted(xs)
        q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
        out[n] = dict(median_ms=statistics.median(xs), p10_ms=q(0.1), p90_ms=q(0.9), n=len(xs), G=gs[n])
    return out


def sdpa_call(xs, backend):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    be = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}[backend]

    def f():
        with sdpa_kernel([be]):
            return F.scaled_dot_product_attention(*xs, enable_gqa=True)
    return f


def graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    sync()

    def replay():
        g.replay()
        return out
    return replay


class lumen_env:
    """TRUESTAR_LUMEN_DECODE=1 while a truestar_lumen side compiles and makes its first call (the
    route is chosen at kernel compile time); other sides compile with it unset."""

    def __init__(self, name):
        self.on = "lumen" in name

    def __enter__(self):
        self.prev = os.environ.pop("TRUESTAR_LUMEN_DECODE", None)
        if self.on:
            os.environ["TRUESTAR_LUMEN_DECODE"] = "1"

    def __exit__(self, *exc):
        os.environ.pop("TRUESTAR_LUMEN_DECODE", None)
        if self.prev is not None:
            os.environ["TRUESTAR_LUMEN_DECODE"] = self.prev


def lumen_launches():
    try:
        from truestar.lumen import decode
        return decode.stats["launches"]
    except Exception:
        return None


def compiled_side(make, mode, call_args, ref, info, tools, key):
    """torch.compile(make(), mode=mode) as side ``key``: static shapes on a code object of this side's
    own (bench_compile_state.strict_compile), two warm calls, error against ``ref`` and
    the CUDA graph skips inductor counted while it compiled."""
    from torch._dynamo.utils import counters
    skips0 = counters["inductor"].get("cudagraph_skips", 0)
    t0 = time.perf_counter()
    cf = CS.strict_compile(make(), mode)

    def cc():
        torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad():
            return cf(*call_args)
    cc()
    o = cc()
    o = (o[0] if isinstance(o, tuple) else o).clone()
    sync()
    info[key] = {"err": rel(o, ref), "compile_s": time.perf_counter() - t0, "mode": mode,
                 "cudagraph_skips": counters["inductor"].get("cudagraph_skips", 0) - skips0}
    tools[key] = cc


def forced_failure(e):
    """A forced SDPA backend that failed: torch's "No available kernel" (no kernel for this GPU or
    these inputs) is "not available on this GPU", not an error (the attention gate's rule, R21-L21);
    any other failure stays "failed" (benchspec: arm error, PROVISIONAL)."""
    msg = str(e).splitlines()[0][:120] if str(e) else type(e).__name__
    if "No available kernel" in str(e):
        return {"not_available": f"not available on this GPU: {msg}"}
    return {"failed": msg}


def eager_graph_side(make, call_args, ref, info, tools, key="eager_graph"):
    """The eager decode block (``make()``, the in place KV cache form) captured whole in one CUDA graph
    and replayed: PyTorch's eager CUDA graph baseline for the block rows (the attention rows replay
    the fastest eager SDPA backend as sdpa_graph). Error against ``ref`` from an uncaptured call."""
    t0 = time.perf_counter()
    m = make()

    def call():
        with torch.no_grad():
            return m(*call_args)
    o = call()
    o = (o[0] if isinstance(o, tuple) else o).clone()
    sync()
    tools[key] = graph_of(call)
    info[key] = {"err": rel(o, ref), "build_s": time.perf_counter() - t0}


def bitwise_same(a, b):
    return a.shape == b.shape and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def attn_case(B, N, dtype, a, log):
    from truestar import ir
    from truestar.compiler import compile_program
    _fresh_compile()
    g = torch.Generator().manual_seed(1234 + B * 7 + N)
    ex = (torch.randn(B, H, 1, HD, generator=g), torch.randn(B, KV, N, HD, generator=g),
          torch.randn(B, KV, N, HD, generator=g))
    xs = [t.to("cuda", dtype) for t in ex]
    ref = F.scaled_dot_product_attention(*[t.to("cuda", torch.float64) for t in xs], enable_gqa=True)
    tools, info = {}, {}
    for be in ("flash", "efficient", "cudnn"):
        f = sdpa_call(xs, be)
        try:
            o = f()
            sync()
            info[f"sdpa_{be}"] = {"err": rel(o, ref)}
            tools[f"sdpa_{be}"] = f
        except RuntimeError as e:
            info[f"sdpa_{be}"] = forced_failure(e)
    tools["sdpa_default"] = lambda: F.scaled_dot_product_attention(*xs, enable_gqa=True)   # PyTorch's own pick
    info["sdpa_default"] = {"err": rel(tools["sdpa_default"](), ref)}
    for tool, key, mode in (("compile", "compile_maxat", "max-autotune"), ("ro", "compile_ro", "reduce-overhead")):
        if tool in a.tools.split(","):
            compiled_side(DecodeAttn, mode, xs, ref, info, tools, key)
    prog = ir.import_module(DecodeAttn(), tuple(t.float() for t in ex), name=f"kvattn_b{B}_n{N}")
    tsdt = str(dtype).replace("torch.", "")
    sides = (("truestar", None), ("truestar_det", True)) + ((("truestar_lumen", None),) if a.lumen else ())
    for name, det in sides:
        t0 = time.perf_counter()
        with lumen_env(name):
            cp = compile_program(prog, "cuda", tsdt, deterministic=det)
            o1 = cp(xs)[0]          # Truestar's float64 check of the first call (raises on a mismatch)
        sync()
        o2 = cp(xs)[0].clone()
        o3 = cp(xs)[0].clone()
        info[name] = {"err": rel(o1, ref), "first_call_s": time.perf_counter() - t0,
                      "bitwise_run_to_run": bitwise_same(o1, o2) and bitwise_same(o1, o3),
                      "auto_graph_refusals": {str(k): v for k, v in cp.auto_graph_refusals.items()},
                      "kernels": [e["name"] for e in cp.report.entries if e["kind"] == "kernel"]}
        gp = cp.graphed()
        og = gp(xs)[0]
        og2 = gp(xs)[0]
        og3 = gp(xs)[0]
        info[name]["graph_bitwise"] = bitwise_same(og, o1) and bitwise_same(og3, o1)
        if name == "truestar":
            tools["truestar"] = (lambda cp=cp: cp(xs))
            tools["truestar_graph"] = (lambda gp=gp: gp(xs))
        elif name == "truestar_lumen":
            info[name]["lumen_launches"] = lumen_launches()
            tools["truestar_lumen"] = (lambda cp=cp: cp(xs))
            tools["truestar_lumen_graph"] = (lambda gp=gp: gp(xs))
        else:
            tools["truestar_det"] = (lambda gp=gp: gp(xs))
        if "static" in a.tools:     # the graph's own output buffer, as sdpa_graph returns it (no copy)
            with lumen_env(name):
                gs = cp.graphed(outputs="static")
                gs(xs)
            sname = STATIC_SIDE[name]
            info[sname] = {"graph_bitwise": bitwise_same(gs(xs)[0], o1)}
            tools[sname] = (lambda gs=gs: gs(xs))
    # the fastest eager SDPA backend, replayed from a CUDA graph (PyTorch's best mode for one op)
    eager = {n: v for n, v in tools.items() if n.startswith("sdpa_")}
    if eager:
        quick = run_rounds(eager, 2, 3, 0.1, 0)
        best = min(quick, key=lambda n: quick[n]["median_ms"])
        tools["sdpa_graph"] = graph_of(tools[best])
        info["sdpa_graph"] = {"backend": best}
        if "static" in a.tools:     # and with a fresh output tensor, as truestar_graph returns it
            tools["sdpa_graph_copy"] = (lambda r=tools["sdpa_graph"]: r().clone())
    t = run_rounds(tools, a.rounds, a.samples, a.warm, 1)
    bytes_ = 2 * B * KV * N * HD * xs[1].element_size() + 2 * B * H * HD * xs[0].element_size()
    return t, info, bytes_


def block_case(B, N, dtype, a, log):
    from truestar import ir
    from truestar.compiler import compile_program
    _fresh_compile()
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(4321 + B * 7 + N)
    m64 = DecodeBlock().double().eval()
    with torch.no_grad():
        for p in m64.parameters():
            if p.dim() == 2:
                p.mul_(1.5)
        for p in m64.parameters():
            p.copy_(p.to(dtype).double())
    cos, sin = rope(N - 1)
    ex = [torch.randn(B, 1, DIM, generator=g, dtype=torch.float64), cos, sin, torch.tensor([N - 1]),
          torch.randn(B, KV, N, HD, generator=g, dtype=torch.float64),
          torch.randn(B, KV, N, HD, generator=g, dtype=torch.float64)]
    ex = [t.to(dtype).double() if t.is_floating_point() else t for t in ex]
    with torch.no_grad():
        ref = m64.to("cuda")(*[t.to("cuda") for t in ex])[0]
    m64 = m64.cpu()

    def dev_in():
        return [t.to("cuda", dtype) if t.is_floating_point() else t.to("cuda") for t in ex]
    tools, info = {}, {}
    def inplace_block():
        mi = DecodeBlockInplace()
        mi.load_state_dict(m64.state_dict())
        return mi.to("cuda", dtype).eval()
    for tool, key, mode in (("compile", "compile_maxat", "max-autotune"), ("ro", "compile_ro", "reduce-overhead")):
        if tool in a.tools.split(","):
            compiled_side(inplace_block, mode, dev_in(), ref, info, tools, key)
    eager_graph_side(inplace_block, dev_in(), ref, info, tools)     # the required eager CUDA graph side
    m32 = DecodeBlock()
    m32.load_state_dict(m64.state_dict())
    m32 = m32.float().eval()
    prog = ir.import_module(m32, tuple(t.float() if t.is_floating_point() else t for t in ex),
                            name=f"decode_b{B}_n{N}")
    tsdt = str(dtype).replace("torch.", "")
    upd = {4: 1, 5: 2}
    sides = (("truestar_graph", None), ("truestar_det", True)) + ((("truestar_lumen_graph", None),) if a.lumen else ())
    for name, det in sides:
        xs_t = dev_in()
        t0 = time.perf_counter()
        with lumen_env(name):
            cp = compile_program(prog, "cuda", tsdt, deterministic=det)
            gp = cp.graphed(update=upd)
            o1 = gp(xs_t)[0].clone()
        sync()
        info[name] = {"err": rel(o1, ref), "first_call_s": time.perf_counter() - t0,
                      "kernels": len([e for e in cp.report.entries if e["kind"] == "kernel"])}
        o2 = gp(xs_t)[0]
        info[name]["bitwise_run_to_run"] = bitwise_same(o1, o2)
        tools[name] = (lambda gp=gp, xs_t=xs_t: gp(xs_t))
    t = run_rounds(tools, a.rounds, a.samples, a.warm, 2)
    wbytes = (DIM * (H * HD + 2 * KV * HD) + H * HD * DIM + 3 * DIM * FFN) * torch.finfo(dtype).bits // 8
    bytes_ = wbytes + 2 * B * KV * N * HD * torch.finfo(dtype).bits // 8
    return t, info, bytes_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="attn,block")
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--contexts", default="1024,2048,4096,8192,16384")
    ap.add_argument("--dtypes", default="bfloat16,float16")
    ap.add_argument("--tools", default="compile,ro,static",
                    help="compile (max-autotune), ro (reduce-overhead): the torch.compile sides; static: the "
                    "attention rows also time each graphed side with its graph's own output (Truestar "
                    "outputs=\"static\", sdpa_graph) and with a fresh one (truestar_graph, sdpa_graph_copy)")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--warm", type=float, default=0.5)
    ap.add_argument("--json")
    ap.add_argument("--lumen", type=int, default=1, help="1: add the Lumen decode attention sides "
                    "(truestar_lumen, truestar_lumen_graph; TRUESTAR_LUMEN_DECODE=1 at their compile)")
    a = ap.parse_args()
    props = torch.cuda.get_device_properties(0)
    name = props.name
    peak = peak_gbs(name)
    print(f"gpu {name} sms {props.multi_processor_count} peak {peak} GB/s torch {torch.__version__}", flush=True)
    rows = []
    for what in a.what.split(","):
        for dts in a.dtypes.split(","):
            dtype = getattr(torch, dts)
            for B in map(int, a.batches.split(",")):
                for N in map(int, a.contexts.split(",")):
                    fn = attn_case if what == "attn" else block_case
                    try:
                        with CS.CompileGuard() as guard:     # a degraded compiled side fails the row
                            t, info, by = fn(B, N, dtype, a, print)
                        if guard.problems:
                            raise RuntimeError("compiled baseline degraded: " + "; ".join(guard.problems))
                    except Exception as e:      # one failing case is recorded, the rest still run
                        print(f"{what} {dts} B{B} N{N} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
                        rows.append(dict(what=what, dtype=dts, B=B, N=N, failed=f"{type(e).__name__}: {e}"[:600]))
                        continue
                    base = {n: v["median_ms"] for n, v in t.items() if not n.startswith("truestar")}
                    bn = min(base, key=base.get) if base else None
                    print(f"{what} {dts} B{B} N{N} {by / 2**20:.1f}MiB best={bn} (us median [p10,p90])", flush=True)
                    for n, v in sorted(t.items(), key=lambda kv: kv[1]["median_ms"]):
                        gbs = by / (v["median_ms"] * 1e-3) / 1e9
                        sp = base[bn] / v["median_ms"] if bn else float("nan")
                        extra = info.get(n, {})
                        print(f"  {n:22s}{v['median_ms'] * 1e3:8.1f} [{v['p10_ms'] * 1e3:.1f},{v['p90_ms'] * 1e3:.1f}]"
                              f" {gbs:5.0f}GB/s"
                              f"{'' if peak is None else f'({100 * gbs / peak:.0f}%)'} x{sp:.2f}"
                              f" e{extra.get('err', float('nan')):.1e}", flush=True)
                    flags = {n: [int(bool(info[n].get(k))) for k in ("bitwise_run_to_run", "graph_bitwise")
                                 if k in info[n]] for n in ("truestar", "truestar_graph", "truestar_det", "truestar_lumen",
                                                       "truestar_lumen_graph") if n in info}
                    print("  bitwise run to run / graph:", flags, {n: info[n].get("kernels") for n in flags
                                                                  if isinstance(info[n].get("kernels"), int)}
                          or "", flush=True)
                    rows.append(dict(what=what, dtype=dts, B=B, N=N, bytes=by, times=t, info=info, best=bn,
                                     stop=dict(LAST_STOP)))
                    torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(gpu=name, torch=torch.__version__, rows=rows), f, indent=1, default=str)


if __name__ == "__main__":
    main()
