"""Mixed precision training steps: Truestar compiled (mixed=True) against PyTorch AMP and torch.compile AMP.

    PYTHONPATH=src python scripts/bench_train_amp.py --model mlp --dtype bfloat16
    PYTHONPATH=src python scripts/bench_train_amp.py --model tel --dtype float16 --parity 200 --bitwise 20
    PYTHONPATH=src python scripts/bench_train_amp.py --model llama --dtype bfloat16 --tools truestar,graph,eager

One step is forward, loss, backward and SGD with momentum 0.9 (default; --opt adamw: AdamW, weight decay 0.01), lr 1e-3, on the GPU, with
float32 master weights and optimizer state on every side. Low precision matmuls, convolutions and
attention accumulate in float32 on every side.

Sides:
  truestar   CompiledTrainStep on build_train_step(amp=AutocastPolicy.cuda(dtype)), compiled with
             mixed=True (default verification: every kernel and the step end to end on the first
             call, end to end bars derived for the declared mixed precision, TS1480)
  graph      the same step replayed from one CUDA graph after its checked calls (Truestar's own
             graphed step: a measured side, not a baseline)
  eager      torch.autocast(dtype) forward and loss, torch.amp.GradScaler for float16 (disabled for
             bfloat16), the --opt optimizer: torch.optim.SGD(momentum=0.9) by default or AdamW,
             fused=True on CUDA
  eager_graph  the eager AMP step (autocast forward and loss, backward, the fused --opt optimizer,
             capturable=True for AdamW) captured whole into one torch.cuda.graph after warm up steps
             on a side stream, then replayed: PyTorch's eager CUDA graph baseline (as bench_train.py).
             autocast runs with cache_enabled=False inside the graph. float16: dynamic loss
             scaling on device inside the graph, the work GradScaler does without its host syncs:
             the loss times a device scale tensor, torch._amp_foreach_non_finite_check_and_unscale_
             (found_inf), the fused optimizer step reading found_inf (optimizer.found_inf, the
             attribute GradScaler sets; it skips the update on an inf), torch._amp_update_scale_
             (GradScaler's defaults: 2**16, growth 2, backoff 0.5, interval 2000). bfloat16 has no
             loss scale, as on the eager side
  compile    the same step with the forward plus loss under torch.compile (default) and the
             optimizer step compiled, as the torch.compile docs train
  autotune   the same under torch.compile(mode="max-autotune") (CUDA graphs on)

--tools (default truestar,graph,eager,eager_graph,compile,autotune: every side the bench gate
requires for a training row, benchspec.SIDES) picks the sides; a run without one of the required
baselines (eager, eager_graph, compile, autotune) gives rows benchspec rates PROVISIONAL.

Models (the fair benchmark sizes, docs FAIR_BENCH_2026_11): mlp 1024-4096-4096-1024 batch 512,
cross entropy; tel TransformerEncoderLayer d512 h8 ff2048 batch 32 x 256, MSE; llama two Llama
style decoder blocks (d512, 8 query and 2 KV heads, SwiGLU 1408, RMSNorm, rotary) batch 8 x 256,
causal LM loss over a 4096 vocabulary; resnet18 at 224 batch 32, cross entropy. Eval form models
(batch norm with running statistics, dropout 0) on every side, as bench_train.py.

Timing as bench_train.py: warmup, then rounds in which each side runs reps steps, each timed with
its own CUDA events, sides interleaved; median and min. ``--parity N``: N steps from the same
weights on a fixed cycle of 8 batches, Truestar against eager AMP, losses printed every 10 steps and
the largest relative difference. ``--bitwise N``: two Truestar runs of N steps, every carried value
compared bit for bit. Results are JSON lines. GPU memory per side (MiB above what was allocated before
the side was built): ``first_call_peak_mib`` (the build and the checked first call), ``capture_peak_mib``
(graph side: the calls that capture and replay the graph), ``step_peak_mib`` (one warm step, above the
memory before it) and ``held_mib`` (what the side keeps between steps: state, a graph's pool).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import sys
import time

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import truestar_bench_stop as ST  # noqa: E402
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("TRUESTAR_SRC") or os.path.join(os.path.dirname(__file__), "..", "src"))

LR = 1e-3


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    """A Llama style decoder block: RMSNorm, grouped query attention with rotary positions, SwiGLU."""

    def __init__(self, d=512, heads=8, kv=2, ff=1408, seq=256):
        super().__init__()
        self.h, self.kv, self.hd = heads, kv, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)
        inv = 1.0 / (10000 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        ang = torch.arange(seq).float()[:, None] * inv[None, :]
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
        rep = self.h // self.kv
        k = k[:, :, None].expand(B, self.kv, rep, S, self.hd).reshape(B, self.h, S, self.hd)
        v = v[:, :, None].expand(B, self.kv, rep, S, self.hd).reshape(B, self.h, S, self.hd)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, S, D))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Llama(nn.Module):
    def __init__(self, d=512, layers=2, vocab=4096, seq=256):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, seq=seq) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return torch.relu(y + (x if self.down is None else self.down(x)))


class ResNet18(nn.Module):
    """The ResNet-18 layout (the Modal image has no torchvision): 7x7 stem, max pool, four stages of
    two basic blocks (64, 128, 256, 512 channels), global average pool, a 1000 way head."""

    def __init__(self, classes=1000):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
                                  nn.MaxPool2d(3, 2, 1))
        blocks, cin = [], 64
        for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            blocks += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(512, classes)

    def forward(self, x):
        return self.fc(self.blocks(self.stem(x)).mean((2, 3)))


def _fresh_compile():
    """every case starts from a clean torch.compile state (scripts/bench_compile_state.py),
    before its torch.compile sides are built and outside every timer."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()


def make_case(name, batch=None, small=False):
    """(model, example input, batch generator g -> (x, y), truestar loss, torch loss fn, dynamic shapes)."""
    from truestar import train as T
    if name == "mlp":
        dims = (64, 128, 128, 64) if small else (1024, 4096, 4096, 1024)
        batch = batch or (16 if small else 512)
        model = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.ReLU(), nn.Linear(dims[1], dims[2]), nn.GELU(),
                              nn.Linear(dims[2], dims[3]))

        def data(g):
            return torch.randn(batch, dims[0], generator=g), torch.randint(0, dims[3], (batch,), generator=g)
        return model, torch.randn(2, dims[0]), data, T.CrossEntropy(), F.cross_entropy
    if name == "tel":
        d, h, ff, s = (64, 4, 128, 16) if small else (512, 8, 2048, 256)
        batch = batch or (4 if small else 32)
        model = nn.TransformerEncoderLayer(d, h, ff, dropout=0.0, batch_first=True)

        def data(g):
            return torch.randn(batch, s, d, generator=g), torch.randn(batch, s, d, generator=g)
        return model, torch.randn(2, s, d), data, T.MSE(), F.mse_loss
    if name == "llama":
        d, s, vocab = (64, 16, 128) if small else (512, 256, 4096)
        batch = batch or (2 if small else 8)
        model = Llama(d, 2, vocab, s)

        def data(g):
            return torch.randn(batch, s, d, generator=g), torch.randint(0, vocab, (batch, s), generator=g)

        def lm_loss(out, y):
            return F.cross_entropy(out[:, :-1].reshape(-1, out.shape[-1]), y[:, 1:].reshape(-1))
        return model, torch.randn(2, s, d), data, T.CausalLM(), lm_loss
    if name == "resnet18":
        model = ResNet18()
        px = 32 if small else 224
        batch = batch or (2 if small else 32)

        def data(g):
            return torch.randn(batch, 3, px, px, generator=g), torch.randint(0, 1000, (batch,), generator=g)
        return model, torch.randn(2, 3, px, px), data, T.CrossEntropy(), F.cross_entropy
    raise SystemExit(f"unknown model {name!r}")


class TruestarStep:
    def __init__(self, model, ex, loss, dtype, graph=False, device="cuda", opt="sgd", weight_copies=None):
        from truestar import ir, train as T
        from truestar.train.compiled import CompiledTrainStep
        t0 = time.perf_counter()
        prog = ir.import_module(copy.deepcopy(model).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=1024)},))
        o = T.SGD(LR, momentum=0.9) if opt == "sgd" else T.AdamW(LR, weight_decay=0.01)
        self.step = T.build_train_step(prog, loss, o, params=model,
                                       amp=T.AutocastPolicy.cuda(dtype), weight_copies=weight_copies)
        self.build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.cs = CompiledTrainStep(self.step, device, graph=graph)
        self.compile_s = time.perf_counter() - t0

    def __call__(self, x, y):
        return self.cs(x, y, lr=LR)[0]

    def breakdown(self, x, y, iters=1):
        """GPU time by category of one step (bench_train_llama.py's categories)."""
        import bench_train_llama as BL
        self.cp = self.cs.cp
        st = self.cs.carried_state()
        b = {self.step.batch_inputs[0]: x, self.step.batch_inputs[1]: y}
        lr = torch.tensor(LR, dtype=torch.float32, device=x.device)
        ins = [b[n] if n in b else lr if n == "lr" else st[n].clone() for n in self.cs.names]
        self.inputs_for_profile = lambda: ins
        bd = BL.truestar_breakdown(self, iters)
        return {k: (v[:25] if k == "groups" else v) for k, v in bd.items() if k != "top"}


def torch_step(model, loss_fn, dtype, mode=None, device="cuda", opt_kind="sgd"):
    m = copy.deepcopy(model).to(device).eval()
    opt = (torch.optim.SGD(m.parameters(), lr=LR, momentum=0.9, fused=device == "cuda") if opt_kind == "sgd"
           else torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, fused=device == "cuda"))
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)

    def fwd(x, y):
        with torch.autocast(device, dtype=dtype):
            out = m(x)
        return loss_fn(out.float(), y)
    f = fwd if mode is None else torch.compile(fwd, mode=mode)
    ostep = opt.step if mode is None else torch.compile(opt.step, mode=mode)

    def step(x, y):
        loss = f(x, y)
        scaler.scale(loss).backward()
        if dtype == torch.float16:
            scaler.step(opt)        # unscales, skips on inf; the compiled opt.step is used for bfloat16
            scaler.update()
        else:
            ostep()
        opt.zero_grad(set_to_none=True)
        return loss
    return step, m


EAGER_GRAPH_LOSS_SCALE = "dynamic loss scale, on device"   # what the float16 eager_graph row records
SCALE_INIT, SCALE_GROWTH, SCALE_BACKOFF, SCALE_INTERVAL = 2.0 ** 16, 2.0, 0.5, 2000   # GradScaler defaults


def eager_graph_step(model, loss_fn, dtype, x, y, opt_kind="sgd", warm_steps=3, device="cuda",
                     init_scale=SCALE_INIT, growth_interval=SCALE_INTERVAL):
    """The eager AMP training step captured whole into one CUDA graph. Returns (replay, module): the
    warm up steps run for real on a side stream (optimizer state, cuDNN and cuBLAS picks), the
    capture runs nothing, every replay is one more step on the same parameters from the static batch
    (the replay ignores its arguments, like bench_train.py's eager_graph). Gradients live in the
    graph's pool (zero_grad(set_to_none=True) right before the capture). float16: dynamic loss
    scaling with the scale, growth tracker and found_inf as device tensors (``replay.amp``), all
    inside the graph. Off the GPU (tests) the same body runs uncaptured."""
    m = copy.deepcopy(model).to(device).eval()
    cap = device == "cuda"
    opt = (torch.optim.SGD(m.parameters(), lr=LR, momentum=0.9, fused=True) if opt_kind == "sgd"
           else torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, fused=True, capturable=cap))
    params = [p for p in m.parameters() if p.requires_grad]
    sx, sy = x.clone(), y.clone()          # static inputs the graph reads
    dynamic = dtype == torch.float16
    amp = None
    if dynamic:
        amp = {"scale": torch.full((), init_scale, dtype=torch.float32, device=device),
               "growth_tracker": torch.zeros((), dtype=torch.int32, device=device),
               "found_inf": torch.zeros((), dtype=torch.float32, device=device),
               "inv_scale": torch.zeros((), dtype=torch.float32, device=device)}

    def body():
        with torch.autocast(device, dtype=dtype, cache_enabled=False):
            out = m(sx)
        loss = loss_fn(out.float(), sy)
        if not dynamic:
            loss.backward()
            opt.step()
            return loss
        (loss * amp["scale"]).backward()
        amp["found_inf"].zero_()
        torch.reciprocal(amp["scale"], out=amp["inv_scale"])
        grads = [p.grad for p in params if p.grad is not None]
        torch._amp_foreach_non_finite_check_and_unscale_(grads, amp["found_inf"], amp["inv_scale"])
        # the gradients are unscaled already: grad_scale None, found_inf makes the fused step skip
        # on an inf (exactly what GradScaler.step sets for a fused optimizer after unscale_)
        opt.grad_scale, opt.found_inf = None, amp["found_inf"]
        opt.step()
        torch._amp_update_scale_(amp["scale"], amp["growth_tracker"], amp["found_inf"],
                                 SCALE_GROWTH, SCALE_BACKOFF, growth_interval)
        return loss

    if device != "cuda":                    # no graph off the GPU (tests): the same body, called
        def call(_x=None, _y=None):
            opt.zero_grad(set_to_none=True)
            return body()
        call.amp = amp
        return call, m
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warm_steps):
            opt.zero_grad(set_to_none=True)
            body()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        static_loss = body()
    torch.cuda.synchronize()

    def replay(_x=None, _y=None):
        g.replay()
        return static_loss
    # the graph reads sx and sy by address: they must outlive it
    replay.graph, replay.static_inputs, replay.amp = g, (sx, sy), amp
    return replay, m


def time_sides(sides, x, y, rounds, reps, stop=None):
    """{side: [ms]}: ``rounds`` rounds, each side ``reps`` steps per round (fixed side order, as
    before). Rounds go through truestar_bench_stop: below its minimum of 6 rounds (the default 4 or
    5) it runs every round; with more it stops early only when every pair is decisive."""
    row = ST.Row(list(sides), truestar=[k for k in sides if k in ("graph", "truestar")], max_rounds=rounds,
                 label="train step")
    for order in row.rounds(shuffle=False):
        got = {}
        for k in order:
            f = sides[k]
            got[k] = []
            for _ in range(reps):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                f(x, y)
                b.record()
                b.synchronize()
                got[k].append(a.elapsed_time(b))
        row.add_round(got)
    if stop is not None:
        stop.update(row.result())
    return row.samples()


def autocast_lists(dtype):
    """What torch.autocast("cuda") does to the ops the policy names (checked live, printed)."""
    x = torch.randn(4, 8, device="cuda")
    out = {}
    with torch.autocast("cuda", dtype=dtype):
        out["linear"] = F.linear(x, torch.randn(8, 8, device="cuda")).dtype
        h = x.to(dtype)
        out["softmax"] = torch.softmax(h, -1).dtype
        out["log_softmax"] = torch.log_softmax(h, -1).dtype
        out["layer_norm"] = F.layer_norm(h, (8,)).dtype
        out["gelu"] = F.gelu(h).dtype
        out["silu"] = F.silu(h).dtype
        out["rsqrt"] = torch.rsqrt(h).dtype
        out["mean"] = h.mean(-1).dtype
        out["pow"] = h.pow(2).dtype
    return {k: str(v).replace("torch.", "") for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="one or more of mlp, tel, llama, resnet18 (comma separated)")
    ap.add_argument("--dtype", default="bfloat16", help="bfloat16, float16 or both (comma separated)")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--opt", default="sgd", choices=["sgd", "adamw"])
    ap.add_argument("--tools", default="truestar,graph,eager,eager_graph,compile,autotune",
                    help="sides to run (the default is every side the bench gate requires)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--parity", type=int, default=0)
    ap.add_argument("--bitwise-verify-both", action="store_true",
                    help="verify the second --bitwise build against float64 too (default: it must equal the verified first build bit for bit)")
    ap.add_argument("--bitwise", type=int, default=0)
    ap.add_argument("--breakdown", action="store_true", help="GPU time by category, Truestar and torch sides")
    ap.add_argument("--no-extra", default="", help="models that skip --parity and --bitwise (comma separated)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    t0 = time.perf_counter()
    models, dtypes = a.model.split(","), a.dtype.split(",")   # run_case overwrites a.model and a.dtype
    for name in models:
        for dt in dtypes:
            try:
                run_case(a, name, dt, name not in a.no_extra.split(","))
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"model": name, "dtype": dt, "case_failed": f"{type(e).__name__}: {str(e)[:800]}"}),
                      flush=True)
            torch.cuda.empty_cache()
            print(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)


def _mem_base() -> int:
    """Start of a GPU memory window: peak statistics reset, the bytes allocated now."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


# Declared bench change (2026-12-06): one retry of a side whose CUDA graph capture fails. torch's
# own capture of a float16 encoder layer step fails in a few percent of processes with no other code
# loaded (cudaErrorStreamCaptureInvalidated: a compiled Triton kernel that garbage collection
# unloads inside the recording; measured 2 of 100 pure torch runs on an A10G, torch 2.14.1), and the
# case then printed case_failed and lost every row. Every side, Truestar's and the baselines', gets
# the same single retry for this error class only; each retry prints a capture_retry line and the
# side's row carries capture_retries (0 when none). A second failure fails the side as before.
CAPTURE_RETRIES = 1
_CAPTURE_ERRORS = ("during capture", "stream is capturing", "StreamCaptureInvalidated",
                   "capture sequence", "Invalid stream capture status")


def is_capture_error(e: BaseException) -> bool:
    """A CUDA graph capture that the driver invalidated (not any other failure of a side)."""
    text = f"{type(e).__name__}: {e}"
    return any(k in text for k in _CAPTURE_ERRORS)


def _drain_capture_error() -> None:
    """After an invalidated capture the next device call can raise the deferred error once: take it
    here (a synchronize and one throwaway read), so the retry starts clean."""
    for _ in range(2):
        try:
            torch.cuda.synchronize()
            torch.zeros(1, device="cuda").item()
        except Exception:  # noqa: BLE001 (the deferred error, taken on purpose)
            pass


def with_capture_retry(build, side, model, dtype, retries=CAPTURE_RETRIES, reset=None, log=print):
    """build() -> anything, retried up to ``retries`` times when it fails with a capture error.
    Returns (result, [error texts of the retried attempts]). ``reset`` runs before each retry."""
    errs = []
    while True:
        try:
            return build(), errs
        except Exception as e:  # noqa: BLE001
            if len(errs) >= retries or not is_capture_error(e):
                raise
            errs.append(f"{type(e).__name__}: {str(e)[:300]}")
            log(json.dumps({"model": model, "dtype": dtype, "side": side, "capture_retry": len(errs),
                            "retry_reason": errs[-1]}))
            _drain_capture_error()
            if reset is not None:
                reset()


def _mem_peak_mib(base: int) -> float:
    torch.cuda.synchronize()
    return round((torch.cuda.max_memory_allocated() - base) / 2 ** 20, 1)


def _log(line: str) -> None:
    print(line, flush=True)


def run_case(a, model_name, dtype_name, extra):
    _fresh_compile()
    dtype = getattr(torch, dtype_name)
    a.model, a.dtype = model_name, dtype_name
    torch.manual_seed(0)
    model, ex, data, tloss, loss_fn = make_case(a.model, a.batch)
    g = torch.Generator().manual_seed(1)
    batches = [tuple(t.cuda() for t in data(g)) for _ in range(8)]
    x, y = batches[0]
    print(json.dumps({"autocast_cuda": autocast_lists(dtype), "gpu": torch.cuda.get_device_name(),
                      "torch": torch.__version__, "model": a.model, "dtype": a.dtype}), flush=True)
    tools = a.tools.split(",")
    sides, info = {}, {}
    for side in [t for t in ("truestar", "graph") if t in tools]:
        try:
            mb = _mem_base()

            def build_ts():
                ts = TruestarStep(model, ex, tloss, dtype, graph=side == "graph", opt=a.opt)
                t0 = time.perf_counter()
                ts(x, y)
                torch.cuda.synchronize()
                first = (round(time.perf_counter() - t0, 2), _mem_peak_mib(mb))
                if side == "graph":     # the capture runs at the third call (warmup 2)
                    mc = _mem_base()
                    for _ in range(3):
                        ts(x, y)
                    torch.cuda.synchronize()
                    return ts, first, _mem_peak_mib(mc)
                return ts, first, None
            (ts, (first_s, first_mib), cap_mib), retried = with_capture_retry(build_ts, side, a.model, a.dtype,
                                                                              log=_log)
            info[side] = {"build_s": round(ts.build_s, 2), "compile_s": round(ts.compile_s, 2),
                          "first_call_s": first_s,
                          "verify_s": round(ts.cs.cp.verify_seconds, 2),
                          "fallbacks": sum(1 for _, s in ts.cs.cp.plan.all_steps() if s.kind == "fallback"),
                          "kernels": ts.cs.cp.num_kernels,
                          "near_ties": sum(1 for b in ts.cs.cp.mixed_bounds if b and b.get("near_tie")),
                          "worst_bar_ratio": max((b["error"] / b["bar"] for b in ts.cs.cp.mixed_bounds
                                                  if b and "error" in b and not b.get("near_tie")), default=0.0),
                          "first_call_peak_mib": first_mib, "capture_retries": len(retried)}
            if retried:
                info[side]["capture_retry_errors"] = retried
            if side == "graph":
                info[side]["capture_peak_mib"] = cap_mib
            ms = _mem_base()
            ts(x, y)
            info[side]["step_peak_mib"] = _mem_peak_mib(ms)
            info[side]["held_mib"] = round((torch.cuda.memory_allocated() - mb) / 2 ** 20, 1)
            if a.breakdown and side == "truestar":
                print(json.dumps({"model": a.model, "dtype": a.dtype, "side": side,
                                  "breakdown": ts.breakdown(x, y)}), flush=True)
            sides[side] = ts
        except Exception as e:  # noqa: BLE001 (a refused or failed side is a row, not a crash)
            print(json.dumps({"model": a.model, "dtype": a.dtype, "side": side,
                              "failed": f"{type(e).__name__}: {str(e)[:600]}"}), flush=True)
    for name, mode in (("eager", None), ("compile", "default"), ("autotune", "max-autotune")):
        if name not in tools:
            continue
        mb = _mem_base()

        def build_torch():
            t0 = time.perf_counter()
            f, m = torch_step(model, loss_fn, dtype, mode, opt_kind=a.opt)
            f(x, y)
            torch.cuda.synchronize()
            first = round(time.perf_counter() - t0, 2)
            for _ in range(2):      # max-autotune records its CUDA graphs in these calls
                f(x, y)
            torch.cuda.synchronize()
            return f, m, first
        (f, m, first), retried = with_capture_retry(build_torch, name, a.model, a.dtype, log=_log,
                                                    reset=_fresh_compile if mode else None)
        info[name] = {"first_call_s": first, "first_call_peak_mib": _mem_peak_mib(mb),
                      "capture_retries": len(retried)}
        if retried:
            info[name]["capture_retry_errors"] = retried
        ms = _mem_base()
        f(x, y)
        info[name]["step_peak_mib"] = _mem_peak_mib(ms)
        info[name]["held_mib"] = round((torch.cuda.memory_allocated() - mb) / 2 ** 20, 1)
        if a.breakdown and name in ("compile", "autotune"):
            import bench_train_llama as BL
            bd = BL.torch_breakdown(lambda: f(x, y), 1)
            print(json.dumps({"model": a.model, "dtype": a.dtype, "side": name,
                              "breakdown": {k: (v[:12] if k == "top" else v) for k, v in bd.items()}}), flush=True)
        sides[name] = f
    if "eager_graph" in tools:
        try:
            mb = _mem_base()

            def build_eg():
                t0 = time.perf_counter()
                f, m = eager_graph_step(model, loss_fn, dtype, x, y, opt_kind=a.opt)
                f(x, y)
                torch.cuda.synchronize()
                return f, m, round(time.perf_counter() - t0, 2)
            (f, m, first), retried = with_capture_retry(build_eg, "eager_graph", a.model, a.dtype, log=_log)
            info["eager_graph"] = {"first_call_s": first,
                                   "first_call_peak_mib": _mem_peak_mib(mb),
                                   "loss_scale": EAGER_GRAPH_LOSS_SCALE if dtype == torch.float16 else None,
                                   "capture_retries": len(retried)}
            if retried:
                info["eager_graph"]["capture_retry_errors"] = retried
            info["eager_graph"]["held_mib"] = round((torch.cuda.memory_allocated() - mb) / 2 ** 20, 1)
            sides["eager_graph"] = f
        except Exception as e:  # noqa: BLE001 (a failed side is a row: benchspec reads it PROVISIONAL)
            print(json.dumps({"model": a.model, "dtype": a.dtype, "side": "eager_graph",
                              "failed": f"{type(e).__name__}: {str(e)[:600]}"}), flush=True)
    for f in sides.values():
        for _ in range(a.warmup):
            f(x, y)
    stop = {}
    times = time_sides(sides, x, y, a.rounds, a.reps, stop)
    print(json.dumps({"model": a.model, "dtype": a.dtype, "stop": {k: v for k, v in stop.items() if k != "raw"},
                      "raw": stop.get("raw")}), flush=True)
    for k, t in times.items():
        print(json.dumps({"model": a.model, "dtype": a.dtype, "side": k, "median_ms": round(statistics.median(t), 3),
                          "min_ms": round(min(t), 3), "n": len(t), **info.get(k, {})}), flush=True)
    del sides
    torch.cuda.empty_cache()
    if a.parity and extra:
        ts = TruestarStep(model, ex, tloss, dtype, graph=True, opt=a.opt)
        f, m = torch_step(model, loss_fn, dtype, None, opt_kind=a.opt)
        lt, le = [], []
        for k in range(a.parity):
            bx, by = batches[k % len(batches)]
            lt.append(ts(bx, by).item())
            le.append(f(bx, by).item())
        rel = [abs(u - v) / max(abs(v), 1e-12) for u, v in zip(lt, le)]
        got = ts.cs.params()
        prel = max(((got[n].float() - p.detach().float()).norm() / p.detach().float().norm()).item()
                   for n, p in m.named_parameters())
        print(json.dumps({"model": a.model, "dtype": a.dtype, "parity_steps": a.parity,
                          "loss_truestar_every10": [round(v, 5) for v in lt[::10]],
                          "loss_eager_every10": [round(v, 5) for v in le[::10]],
                          "max_rel_loss_diff": max(rel), "mean_rel_loss_diff_last50": statistics.mean(rel[-50:]),
                          "final_param_rel_l2_diff": prel,
                          "loss_drop_truestar": lt[0] - statistics.mean(lt[-8:]),
                          "loss_drop_eager": le[0] - statistics.mean(le[-8:])}), flush=True)
        del ts
    if a.bitwise and extra:
        runs = []
        for i in range(2):
            # The first build is verified against float64 on its first call as usual. The second
            # build of the same program skips that check (TRUESTAR_VERIFY=0 for it alone): its
            # losses and final state must equal the verified build's bit for bit, which is a
            # stronger check than the float64 bar, and a mismatch fails the row below.
            prev = os.environ.get("TRUESTAR_VERIFY")
            if i == 1 and not a.bitwise_verify_both:
                os.environ["TRUESTAR_VERIFY"] = "0"
            try:
                ts = TruestarStep(model, ex, tloss, dtype, graph=True, opt=a.opt)
                losses = [ts(*batches[k % len(batches)]).item() for k in range(a.bitwise)]
            finally:
                if prev is None:
                    os.environ.pop("TRUESTAR_VERIFY", None)
                else:
                    os.environ["TRUESTAR_VERIFY"] = prev
            st = {n: t.clone() for n, t in ts.cs.carried_state().items()}
            runs.append((losses, st))
            del ts
        (la, sa), (lb, sb) = runs
        same = all(torch.equal(sa[n].reshape(-1).view(torch.uint8), sb[n].reshape(-1).view(torch.uint8)) for n in sa)
        print(json.dumps({"model": a.model, "dtype": a.dtype, "bitwise_steps": a.bitwise,
                          "losses_equal": la == lb, "state_bitwise_equal": same, "values": len(sa),
                          "second_build_verified": "float64" if a.bitwise_verify_both else "bitwise equal to the verified first build"}), flush=True)


if __name__ == "__main__":
    main()
