"""Attention forward plus backward: Truestar against FlashAttention 2 and torch SDPA, time and memory.

    PYTHONPATH=src python scripts/bench_attention_fwdbwd.py --S 1024,4096,16384 --D 64,128 \\
        --dtypes bfloat16,float16 --out results.json

Shapes: B x S = 16384 tokens, heads of D with H x D = 1024 (16 heads of 64, 8 of 128), causal and
not. Sides, each given its inputs in the layout it prefers (same values):

* ``truestar``: the forward is a compiled one op program (``compile_program`` of
  ``F.scaled_dot_product_attention``, Truestar's online softmax kernel), the backward
  ``attention_grad`` (compiler/attention_bwd.py), which recomputes the row log sum exp;
* ``truestar_bwd_lse``: the backward alone given the forward's log sum exp (what a forward that
  returns it would let the step do; backward rows only);
* ``truestar_step``: forward and backward as one compiled program (``ir.grad`` of the attention
  with a cotangent input), which is what a training step runs: the forward kernel stores its rows'
  log sum exp and the backward reads it. Its backward row is the same call (the two are one program);
* ``truestar_before`` and ``truestar_before_bwd_lse``: the backward kernel before a change, from an
  uncommitted copy at scripts/_tmp/attention_bwd_before.py, without and with the log sum exp;
* ``sdpa_best``: torch SDPA with torch's default dispatch choice (not timed: torch picks the backend
  by its own rules, not by measuring; no backend forced, no deterministic flag), the gate's required
  SDPA baseline; the row records which backend that was (``backend``);
* ``sdpa_flash``, ``sdpa_cudnn``, ``sdpa_efficient``: torch SDPA with that backend forced, autograd
  (optional sides);
  ``sdpa_det``: torch's own backend choice under ``torch.use_deterministic_algorithms(True)``;
* ``fa2`` and ``fa2_det``: ``flash_attn_func`` (FlashAttention 2), the second with
  ``deterministic=True``, if a wheel installs (optional sides).

Optional sides (OPTIONAL_SIDES: FlashAttention 2 and the forced SDPA backends) that this GPU or this
install cannot run (torch's "No available kernel", no flash_attn wheel) are recorded as
``{"not_available": "not available on this GPU: ..."}``, not as an error: the row stays judgeable
against its required baselines (sdpa_best, sdpa_det, flex). FlashAttention 2 does not run on the
RTX 5070 Ti (sm_120): no row from it claims anything against FlashAttention 2. Any other failure of
an optional side is still an ``error`` (benchspec reads that row PROVISIONAL).
* ``flex``: FlexAttention (``torch.nn.attention.flex_attention``) under ``torch.compile`` with
  ``--flex-mode`` (default ``max-autotune-no-cudagraphs``: inductor searches the kernel options, block
  sizes, warps and stages, of the forward and backward kernels), a causal block mask built once
  outside the timer, autograd for the backward. Its compile and search time is ``compile_s``.

Each case runs in its own process under a host memory cap (``--cap-gb``, default 12, at most
MAX_CAP_GB = 20: the float32 flex rows commit 12.6 to 13.9 GB on the 31 GB reference PC) and prints
its host peak; every row records the cap it ran under (``host_cap_gb``).
Timing: every side of a case in the same process on the same GPU; 5 rounds, the side order shuffled in each
round, about 0.5 s of warm up calls right before each side's timed calls, 5 timed calls per round
(25 per side), each timed with CUDA events; median and p10 / p90. Memory: peak
``torch.cuda.max_memory_allocated`` of one call above what was allocated before it, plus what the
side holds from its build (a compiled program's arena). Error: relative L2 of o, dq, dk and dv
against float64 attention on two heads (computed in float64 on the GPU, blocked), and whether two
calls give the same bits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "fairbench"))

from fb_common import peak_memory  # noqa: E402
import truestar_bench_stop as ST  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchspec as BS  # noqa: E402  (bench gate: per case preflight, child refusals)
import bench_compile_state as CS  # noqa: E402

FA2_WHEEL = ("https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.22/"
             "flash_attn-2.8.3+cu130torch2.11-cp312-cp312-linux_x86_64.whl")


def _fresh_compile():
    """every case starts from a clean torch.compile state (scripts/bench_compile_state.py),
    before its torch.compile sides are built and outside every timer."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()


def try_fa2(install: bool):
    try:
        from flash_attn import flash_attn_func  # noqa: F401
        return flash_attn_func, None
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    if install:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", FA2_WHEEL],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return None, "pip: " + r.stderr[-400:]
        try:
            from flash_attn import flash_attn_func
            return flash_attn_func, None
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    return None, err


def ref64(q, k, v, do, scale, causal, block=1024):
    """o, dq, dk, dv of one head ([S, D] float64), blocked over query rows."""
    S = q.shape[0]
    o = torch.empty_like(q)
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    for m0 in range(0, S, block):
        m1 = min(S, m0 + block)
        hi = m1 if causal else S
        s = (q[m0:m1] @ k[:hi].T) * scale
        if causal:
            r = torch.arange(m0, m1, device=q.device)[:, None]
            c = torch.arange(hi, device=q.device)[None, :]
            s = s.masked_fill(c > r, -math.inf)
        p = torch.softmax(s, dim=-1)
        o[m0:m1] = p @ v[:hi]
        dob = do[m0:m1]
        dv[:hi] += p.T @ dob
        dp = dob @ v[:hi].T
        ds = p * (dp - (dp * p).sum(-1, keepdim=True))
        dq[m0:m1] = (ds @ k[:hi]) * scale
        dk[:hi] += (ds.T @ q[m0:m1]) * scale
    return o, dq, dk, dv


def rel(a, b):
    return float((a.double() - b).norm() / b.norm())


class Side:
    def __init__(self, name):
        self.name = name
        self.resident = 0
        self.note = None

    def fwdbwd(self):          # returns (o, dq, dk, dv) as [B, H, S, D] views
        raise NotImplementedError

    def bwd(self):             # the backward alone (forward state ready), returns grads
        raise NotImplementedError


OPTIONAL_SIDES = ("fa2", "fa2_det", "sdpa_flash", "sdpa_cudnn", "sdpa_efficient", "sdpa_flash_det",
                  "sdpa_cudnn_det", "sdpa_efficient_det")
# R21-L21: only these mark an optional side unavailable (an ImportError too); anything else is an error
UNAVAILABLE_MARKS = ("No available kernel",)


def fa2_record(err):
    """The run header's FlashAttention 2 field: a missing flash_attn package (ModuleNotFoundError /
    ImportError) or torch's "No available kernel" is ``fa2_not_available`` (R21-L21), anything else
    ``fa2_error`` (an arm error: PROVISIONAL)."""
    if not err:
        return {}
    if err.startswith(("ModuleNotFoundError", "ImportError")) or any(m in err for m in UNAVAILABLE_MARKS):
        return {"fa2_not_available": f"not available on this GPU: {err}"}
    return {"fa2_error": err}


MAX_CAP_GB = 20.0


def side_failure(name, exc):
    """The record of a side that failed to build or to run: ``not_available`` for an optional side
    this GPU or install cannot run, else ``error``. The flex side whose Triton autotune configs all
    exceed the GPU's shared memory (NoValidChoicesError, e.g. D=128 fp32) is a hardware limit, not
    an error: the row stays judgeable against the other baselines."""
    msg = f"{type(exc).__name__}: {str(exc)[:300]}"
    if name in OPTIONAL_SIDES and (any(m in str(exc) for m in UNAVAILABLE_MARKS) or isinstance(exc, ImportError)):
        return {"not_available": f"not available on this GPU: {msg}"}
    if name == "flex" and ("NoValidChoicesError" in str(exc) or "out of resource" in str(exc)
                           or "shared memory" in str(exc).lower()):
        return {"not_available": f"not available on this GPU (shared memory): {msg}"}
    return {"error": msg}


def sdpa_backend_choice(q, k, v, causal, scale):
    """The SDPA backend torch's dispatch picks for these inputs with nothing forced (its name)."""
    try:
        from torch.nn.attention import SDPBackend
        i = torch._fused_sdp_choice(q, k, v, None, 0.0, causal, scale=scale)
        return SDPBackend(i).name
    except Exception as e:  # noqa: BLE001 (recorded as unknown, never guessed)
        return f"unknown ({type(e).__name__})"


def build_sides(names, q, k, v, do, scale, causal, dt, fa2):
    """q, k, v, do: [B, S, H, D] contiguous in dt."""
    sides = []
    bhsd = [t.transpose(1, 2).contiguous() for t in (q, k, v, do)]     # [B, H, S, D]
    for name in names:
        if name == "truestar_step":
            sides.append(_truestar_step_side(*bhsd, scale, causal, dt))
        elif name in ("truestar", "truestar_bwd_lse", "truestar_before", "truestar_before_bwd_lse"):
            sides.append(_truestar_side(name, *bhsd, scale, causal, dt))
        elif name.startswith("sdpa_"):
            sides.append(_sdpa_side(name, *(t.transpose(1, 2) for t in (q, k, v, do)), scale, causal))
        elif name in ("fa2", "fa2_det"):
            if fa2 is None:
                raise ImportError("flash_attn is not installed or has no kernel for this GPU")
            sides.append(_fa2_side(name, fa2, q, k, v, do, scale, causal))
        elif name == "flex":
            sides.append(_flex_side(*bhsd, scale, causal))
    return sides


FLEX_MODE = ["max-autotune-no-cudagraphs"]   # --flex-mode


def _flex_side(q, k, v, do, scale, causal):
    """FlexAttention compiled with autotuned kernel options (the spec's ``flex_attention_autotuned``
    baseline). q, k, v, do: [B, H, S, D] contiguous. The causal block mask is built once, outside every
    timer (a training loop builds it once per sequence length); a full row passes no mask."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    S = Side("flex")
    B, H, T, _ = q.shape
    mode = FLEX_MODE[0]
    t0 = time.perf_counter()
    bm = None
    if causal:
        bm = create_block_mask(lambda b, h, qi, ki: qi >= ki, None, None, T, T, device=q.device)
    fx = CS.strict_compile(flex_attention, mode)   # own code object, static shapes
    ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))

    def fwdbwd():
        o = fx(ql, kl, vl, block_mask=bm, scale=scale)
        g = torch.autograd.grad(o, (ql, kl, vl), do)
        return (o.detach(),) + g

    o0 = fx(ql, kl, vl, block_mask=bm, scale=scale)
    torch.autograd.grad(o0, (ql, kl, vl), do, retain_graph=True)   # compiles the backward too
    torch.cuda.synchronize()
    S.compile_s = time.perf_counter() - t0
    S.note = f"torch.compile(flex_attention, mode={mode!r}), block mask " + ("causal" if causal else "none")
    S.state = (o0,)
    S.bwd = lambda: torch.autograd.grad(o0, (ql, kl, vl), do, retain_graph=True)
    S.fwdbwd = fwdbwd

    def fwd():
        with torch.no_grad():
            return fx(q, k, v, block_mask=bm, scale=scale)
    S.fwd = fwd
    return S


def _truestar_side(name, q, k, v, do, scale, causal, dt):
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.compiler.attention_bwd import attention_grad
    if name.startswith("truestar_before"):   # the kernel before this work (scripts/_tmp copy, never committed)
        import importlib.util
        spec = importlib.util.spec_from_file_location("ab_before", os.path.join(HERE, "_tmp", "attention_bwd_before.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        attention_grad = mod.attention_grad  # noqa: F811

    class Attn(torch.nn.Module):
        def forward(self, q_, k_, v_):
            return F.scaled_dot_product_attention(q_, k_, v_, is_causal=causal, scale=scale)

    S = Side(name)
    before = torch.cuda.memory_allocated()
    prog = ir.import_module(Attn(), tuple(torch.zeros(q.shape) for _ in range(3)))
    tsdt = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32"}[dt]
    t0 = time.perf_counter()
    cp = compile_program(prog, "cuda", tsdt)
    xs = [q, k, v]
    try:
        o = cp(xs)[0]
        S.note = "compiled forward verified against float64 on its first call"
    except Exception as e:  # noqa: BLE001 (the first call check did not fit the GPU)
        cp = compile_program(prog, "cuda", tsdt, verify="off")
        o = cp(xs)[0]
        S.note = f"first call check failed ({type(e).__name__}: {str(e)[:120]}); verify off, float64 checked here"
    S.compile_s = time.perf_counter() - t0
    torch.cuda.synchronize()
    S.resident = torch.cuda.memory_allocated() - before - o.numel() * o.element_size()
    s2 = scale

    def fwdbwd():
        o_ = cp(xs)[0]
        g = attention_grad(q, k, v, o_, do, s2, causal)
        return o_, g[0], g[1], g[2]

    S.fwdbwd = fwdbwd
    if name in BWD_ONLY:
        lse = _lse(q, k, scale, causal)
        S.state = (o, lse)
        S.bwd = lambda: attention_grad(q, k, v, o, do, s2, causal, lse=lse)
    else:
        S.state = (o,)
        S.bwd = lambda: attention_grad(q, k, v, o, do, s2, causal)
    S.fwd = lambda: cp(xs)[0]
    return S


BWD_ONLY = ("truestar_bwd_lse", "truestar_before_bwd_lse")


def _truestar_step_side(q, k, v, do, scale, causal, dt):
    """Forward plus backward as one compiled program: attention and its gradient for a cotangent
    input, the forward kernel storing the log sum exp the backward reads."""
    from truestar import ir
    from truestar.compiler import compile_program

    class Attn(torch.nn.Module):
        def forward(self, q_, k_, v_):
            return F.scaled_dot_product_attention(q_, k_, v_, is_causal=causal, scale=scale)

    S = Side("truestar_step")
    before = torch.cuda.memory_allocated()
    prog = ir.import_module(Attn(), tuple(torch.zeros(q.shape) for _ in range(3)))
    gp = ir.grad(prog, [x.name for x in prog.inputs], seed="input")
    tsdt = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32"}[dt]
    t0 = time.perf_counter()
    xs = [q, k, v, do]
    cp = compile_program(gp, "cuda", tsdt)
    try:
        r = cp(xs)
        S.note = "compiled program verified against float64 on its first call"
    except Exception as e:  # noqa: BLE001 (the first call check did not fit or refused)
        cp = compile_program(gp, "cuda", tsdt, verify="off")
        r = cp(xs)
        S.note = f"first call check failed ({type(e).__name__}: {str(e)[:120]}); verify off, float64 checked here"
    S.compile_s = time.perf_counter() - t0
    # dq, dk and dv are views of one stacked buffer; a program output that is a view is copied out for
    # the caller (33 MiB each at 16384 tokens, about 0.35 ms in all). A training step hands the views
    # to its next kernels and copies nothing, so the timed calls here return the views as they are.
    S.copied_out = bool(getattr(cp, "_clone", False))
    cp._clone = False
    S.note += "; steps: " + ", ".join(sorted({st.kind + ":" + "+".join(sorted({n.op for n in st.nodes}))
                                              for _, st in cp.plan.all_steps()}))[:300]
    torch.cuda.synchronize()
    S.resident = max(0, torch.cuda.memory_allocated() - before - sum(t.numel() * t.element_size() for t in r))
    del r
    S.fwdbwd = lambda: tuple(cp(xs))
    S.bwd = S.fwdbwd
    S.state = ()
    return S


def _lse(q, k, scale, causal, block=1024):
    """Natural log sum exp per query row in float32 from float32 scores (outside every timer)."""
    B, H, T, D = q.shape
    out = torch.empty((B, H, T), dtype=torch.float32, device=q.device)
    kf = k.float()
    for m0 in range(0, T, block):
        m1 = min(T, m0 + block)
        s = (q[:, :, m0:m1].float() @ kf.transpose(-1, -2)) * scale
        if causal:
            r = torch.arange(m0, m1, device=q.device)[:, None]
            c = torch.arange(T, device=q.device)[None, :]
            s = s.masked_fill(c > r, -math.inf)
        out[:, :, m0:m1] = torch.logsumexp(s, dim=-1)
    return out


class _Deterministic:
    """torch.use_deterministic_algorithms(True) for the duration of a call (``sdpa_det``)."""

    def __init__(self, on):
        self.on = on

    def __enter__(self):
        self.prev = torch.are_deterministic_algorithms_enabled()
        if self.on:
            torch.use_deterministic_algorithms(True)

    def __exit__(self, *exc):
        torch.use_deterministic_algorithms(self.prev)
        return False


def _sdpa_side(name, q, k, v, do, scale, causal):
    """``sdpa_det``: SDPA with torch's default backend choice under
    ``torch.use_deterministic_algorithms(True)``, the deterministic baseline (the bitwise column
    says whether it was). ``sdpa_flash_det``, ``sdpa_cudnn_det``, ``sdpa_efficient_det``: that one
    backend forced, under the same flag (torch refuses or warns where the backend has no
    deterministic backward; the row then records the error)."""
    import contextlib
    from torch.nn.attention import SDPBackend, sdpa_kernel
    base = name[:-4] if name.endswith("_det") and name != "sdpa_det" else name
    be = {"sdpa_flash": SDPBackend.FLASH_ATTENTION, "sdpa_cudnn": SDPBackend.CUDNN_ATTENTION,
          "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION, "sdpa_best": None,
          "sdpa_det": [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                       SDPBackend.MATH]}[base]
    if be is None:                        # sdpa_best: torch's own dispatch, nothing forced
        sdpa_kernel = lambda _be: contextlib.nullcontext()   # noqa: E731,F811
    det = _Deterministic(name.endswith("_det"))
    S = Side(name)
    if name == "sdpa_best":
        S.backend = sdpa_backend_choice(q, k, v, causal, scale)
        S.note = f"torch SDPA default dispatch choice (not timed): {S.backend}"
    ql, kl, vl = (t.detach().requires_grad_() for t in (q, k, v))

    def fwdbwd():
        with det:
            with sdpa_kernel(be):
                o = F.scaled_dot_product_attention(ql, kl, vl, is_causal=causal, scale=scale)
            g = torch.autograd.grad(o, (ql, kl, vl), do)
        return (o.detach(),) + g

    with det, sdpa_kernel(be):
        o0 = F.scaled_dot_product_attention(ql, kl, vl, is_causal=causal, scale=scale)

    def bwd():
        with det:
            return torch.autograd.grad(o0, (ql, kl, vl), do, retain_graph=True)
    S.state = (o0,)
    S.bwd = bwd
    S.fwdbwd = fwdbwd

    def fwd():
        with det, sdpa_kernel(be), torch.no_grad():
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    S.fwd = fwd
    return S


def _fa2_side(name, fa2, q, k, v, do, scale, causal):
    S = Side(name)
    det = name == "fa2_det"
    ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))

    def fwdbwd():
        o = fa2(ql, kl, vl, softmax_scale=scale, causal=causal, deterministic=det)
        g = torch.autograd.grad(o, (ql, kl, vl), do)
        return tuple(t.transpose(1, 2) for t in (o.detach(),) + g)

    o0 = fa2(ql, kl, vl, softmax_scale=scale, causal=causal, deterministic=det)
    S.state = (o0,)
    S.bwd = lambda: torch.autograd.grad(o0, (ql, kl, vl), do, retain_graph=True)
    S.fwdbwd = fwdbwd

    def fwd():
        with torch.no_grad():
            return fa2(q, k, v, softmax_scale=scale, causal=causal)
    S.fwd = fwd
    return S


def time_sides(sides, what, rounds=5, per_round=5, warm_s=0.5, stops=None):
    """{side: [ms]}: rounds of the sides in a shuffled order, each warmed then sampled. The rounds
    go through truestar_bench_stop (stops early only when every Truestar side vs baseline pair is
    decisive; with 5 rounds, below its minimum of 6, it runs the 5 rounds as before)."""
    live = [s for s in sides if getattr(s, what) is not None]
    by = {s.name: s for s in live}
    row = ST.Row(list(by), truestar=[n for n in by if n.startswith("truestar") and "_before" not in n],
                 baselines=[n for n in by if not n.startswith("truestar")],
                 max_rounds=rounds, label=what)
    for order in row.rounds(seed=random.randrange(1 << 30)):
        got = {}
        for n in order:
            fn = getattr(by[n], what)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < warm_s:
                fn()
                torch.cuda.synchronize()
            got[n] = []
            for _ in range(per_round):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                fn()
                b.record()
                b.synchronize()
                got[n].append(a.elapsed_time(b))
        row.add_round(got)
    if stops is not None:
        stops[what] = row.result()
    return row.samples()


def pct(xs, p):
    """The p quantile of xs, linear between order statistics (the row's median, p10 and p90)."""
    xs = sorted(xs)
    i = (len(xs) - 1) * p
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def run_case(B, S, H, D, dt, causal, names, fa2, check_heads=2):
    _fresh_compile()
    g = torch.Generator(device="cuda").manual_seed(S * 7 + D)
    q, k, v, do = (torch.randn((B, S, H, D), generator=g, device="cuda", dtype=torch.float32).to(dt)
                   for _ in range(4))
    scale = D ** -0.5
    sides = []
    row = {"B": B, "S": S, "H": H, "D": D, "dtype": str(dt).split(".")[-1], "causal": causal, "sides": {}}
    for name in names:
        try:
            sides += build_sides([name], q, k, v, do, scale, causal, dt, fa2)
        except Exception as e:  # noqa: BLE001
            row["sides"][name] = side_failure(name, e)
    ok = []
    for s in sides:    # one call each: errors and bitwise repeat
        try:
            r = s.fwdbwd() if s.name not in BWD_ONLY else (s.state[0],) + tuple(s.bwd())
            r2 = s.fwdbwd() if s.name not in BWD_ONLY else (s.state[0],) + tuple(s.bwd())
            torch.cuda.synchronize()
            s.first = [t[0, :check_heads] for t in r]       # every side returns [B, H, S, D]
            s.bitwise = all(torch.equal(a, b) for a, b in zip(r, r2))
            del r, r2
            ok.append(s)
        except Exception as e:  # noqa: BLE001
            row["sides"][s.name] = side_failure(s.name, e)
    # float64 reference on heads 0..check_heads-1 of batch 0
    errs = {s.name: [] for s in ok}
    for h in range(check_heads):
        ref = ref64(*(t[0, :, h].double() for t in (q, k, v, do)), scale, causal)
        for s in ok:
            got = [t[h] for t in s.first]                       # [S, D]
            errs[s.name].append([rel(a, b) for a, b in zip(got, ref)])
        del ref
    for s in ok:
        s.first = None
    stops = {}
    tf = time_sides([s for s in ok if s.name not in BWD_ONLY], "fwdbwd", stops=stops)
    tb = time_sides([s for s in ok if s.name != "truestar_step"], "bwd", stops=stops)
    row["stop"] = stops
    flops_f = 4.0 * B * H * S * S * D * (0.5 if causal else 1.0)
    for s in ok:
        mem_fb = peak_memory(s.fwdbwd) if s.name not in BWD_ONLY else None
        e = errs[s.name]
        d = {"bitwise_repeat": s.bitwise,
             "rel_err_vs_f64_max": {n: max(x[i] for x in e) for i, n in enumerate(("o", "dq", "dk", "dv"))},
             "resident_mib": s.resident / 2 ** 20}
        if s.name in tb:
            mem_b = peak_memory(s.bwd)
            d["bwd_ms"] = {"median": pct(tb[s.name], .5), "p10": pct(tb[s.name], .1), "p90": pct(tb[s.name], .9),
                           "n": len(tb[s.name])}
            d["bwd_peak_extra_mib"] = mem_b["peak_extra_mib"]
            d["bwd_tflops"] = 2.5 * flops_f / (d["bwd_ms"]["median"] * 1e-3) / 1e12
        if s.name in tf:
            ms = pct(tf[s.name], .5)
            d["fwdbwd_ms"] = {"median": ms, "p10": pct(tf[s.name], .1), "p90": pct(tf[s.name], .9),
                              "n": len(tf[s.name])}
            d["fwdbwd_tflops"] = 3.5 * flops_f / (ms * 1e-3) / 1e12
            d["fwdbwd_peak_extra_mib"] = mem_fb["peak_extra_mib"]
        if s.note:
            d["note"] = s.note
        if getattr(s, "backend", None):
            d["backend"] = s.backend
        if hasattr(s, "compile_s"):
            d["compile_s"] = s.compile_s
        row["sides"][s.name] = d
    del sides, ok
    torch.cuda.empty_cache()
    return row


def compact(row) -> str:
    """One line per side: fwd+bwd and bwd median (p10 to p90) ms, peak extra MiB, bitwise, error."""
    lines = [f"case {row['dtype']} D{row['D']} S{row['S']} B{row['B']} H{row['H']} "
             f"{'causal' if row['causal'] else 'full'}"]
    for n, s in row["sides"].items():
        if "error" in s:
            lines.append(f"  {n}: ERROR {s['error'][:200]}")
            continue
        if "not_available" in s:
            lines.append(f"  {n}: {s['not_available'][:200]}")
            continue
        parts = []
        for key, mem in (("fwdbwd_ms", "fwdbwd_peak_extra_mib"), ("bwd_ms", "bwd_peak_extra_mib")):
            if key in s:
                m = s[key]
                parts.append(f"{key[:-3]} {m['median']:.4f} ({m['p10']:.4f}..{m['p90']:.4f}) n{m['n']} "
                             f"{s[mem]:.1f}MiB")
        e = s["rel_err_vs_f64_max"]
        parts.append("err " + ",".join(f"{k}={v:.2e}" for k, v in e.items()))
        parts.append("bitwise" if s["bitwise_repeat"] else "NOT_bitwise")
        if s.get("resident_mib"):
            parts.append(f"resident {s['resident_mib']:.1f}MiB")
        if s.get("note") and "failed" in s["note"]:
            parts.append(s["note"][:150])
        lines.append(f"  {n}: " + " | ".join(parts))
    return chr(10).join(lines)


def run_isolated(spec, argv, cap_gb):
    """The cases of ``spec`` (one, or several joined by ";") in their own process, so nothing of a case (float64 check values, compiled programs,
    cached blocks) is held by the next one. The child is killed when its committed host memory
    passes ``cap_gb`` or the machine has under 3 GB free: a case that does not fit is a failed row,
    never a paging machine. (All 16 cases in one process reached 74 GB on 2026-11-28; the float64
    reference has worked in row blocks since, so cases are grouped per dtype by default, and a group
    that fails reruns its unfinished cases one per process, as before.) Returns (rows finished, peak
    GB, failure or None): the child writes after every case, so a kill keeps the finished rows."""
    import psutil
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "row.json")
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), *argv, "--one-case", spec,
                                  "--out", out])
        proc, peak, why = psutil.Process(child.pid), 0.0, None
        while child.poll() is None:
            try:
                procs = [proc] + proc.children(recursive=True)
                used = sum(getattr(m, "private", m.rss) for m in (q.memory_info() for q in procs)) / 2 ** 30
            except psutil.Error:
                break
            peak = max(peak, used)
            free = psutil.virtual_memory().available / 2 ** 30
            if used > cap_gb or free < 3:
                why = f"killed: {used:.1f} GB committed (cap {cap_gb} GB), {free:.1f} GB free on the host"
                for q in reversed(procs):
                    try:
                        q.kill()
                    except psutil.Error:
                        pass
                break
            time.sleep(0.25)
        child.wait()
        BS.check_child(child.returncode, f"case {spec}")   # refused: the whole run is
        rows = []
        if os.path.exists(out):
            try:
                with open(out) as f:
                    rows = json.load(f)["rows"]
            except (OSError, ValueError, KeyError):
                rows = []
        if why is None and len(rows) < len(spec.split(";")):
            why = f"exit code {child.returncode}"
        return rows, round(peak, 2), why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one-case", default=None, help="internal: dtype,D,S,causal in this process")
    ap.add_argument("--cap-gb", type=float, default=12.0, help="committed host memory one case may reach")
    ap.add_argument("--per-process", choices=("case", "dtype"), default="dtype",
                    help="cases per child process: one, or every case of one dtype (default; a failed "
                         "group reruns its unfinished cases one per process)")
    ap.add_argument("--S", default="1024,2048,4096,8192,16384")
    ap.add_argument("--D", default="64,128")
    ap.add_argument("--dtypes", default="bfloat16,float16")
    ap.add_argument("--causal", default="1,0")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--sides", default="truestar,truestar_bwd_lse,truestar_step,sdpa_best,sdpa_det,sdpa_flash,"
                                       "sdpa_cudnn,sdpa_efficient,fa2,fa2_det,flex")
    ap.add_argument("--flex-mode", default=FLEX_MODE[0],
                    help="torch.compile mode of the flex side: max-autotune-no-cudagraphs (default), "
                         "max-autotune or default")
    ap.add_argument("--install-fa2", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not 0 < a.cap_gb <= MAX_CAP_GB:
        ap.error(f"--cap-gb must be in (0, {MAX_CAP_GB:g}] GB")
    if a.one_case is None:
        argv = ["--tokens", str(a.tokens), "--sides", a.sides, "--flex-mode", a.flex_mode] +             (["--install-fa2"] if a.install_fa2 else [])
        rows = []
        specs = [f"{dt},{D},{S},{c}" for dt in a.dtypes.split(",") for D in a.D.split(",")
                 for S in a.S.split(",") for c in a.causal.split(",")]
        groups = [[x] for x in specs] if a.per_process == "case" else \
            [[x for x in specs if x.split(",")[0] == dt] for dt in a.dtypes.split(",")]
        for group in (g for g in groups if g):
            t0 = time.perf_counter()
            got, peak, failed = run_isolated(";".join(group), argv, a.cap_gb)
            print(f"  host peak {peak} GB committed, {time.perf_counter() - t0:.0f} s, {len(group)} case(s) "
                  f"{group[0]}..{group[-1]}" + (f": FAILED after {len(got)}, {failed}" if failed else ""), flush=True)
            for row in got:
                rows.append({**row, "host_peak_gb": peak, "host_cap_gb": a.cap_gb, "process_cases": len(group)})
            for spec in group[len(got):]:          # the rest of a failed group: one per process
                t0 = time.perf_counter()
                one, peak, why = run_isolated(spec, argv, a.cap_gb)
                print(f"  host peak {peak} GB committed, {time.perf_counter() - t0:.0f} s, case {spec}"
                      + (f": FAILED, {why}" if why else ""), flush=True)
                rows.append({**(one[0] if one else {"case": spec, "failed": why}), "host_peak_gb": peak,
                             "host_cap_gb": a.cap_gb, "process_cases": 1})
        if a.out:
            with open(a.out, "w") as f:
                json.dump({"rows": rows}, f, indent=1)
        return
    cases = [c.split(",") for c in a.one_case.split(";")]
    FLEX_MODE[0] = a.flex_mode
    fa2, fa2_err = try_fa2(a.install_fa2)
    head = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "fa2": None if fa2 is None else __import__("flash_attn").__version__, **fa2_record(fa2_err),
            "method": "same process, shuffled side order per round, 0.5 s warm up per side per round, "
                      "5 rounds x 5 calls, CUDA events; flops 4 B H S^2 D (half when causal), x3.5 fwd+bwd, x2.5 bwd",
            "cases_in_process": len(cases), "flex_mode": a.flex_mode}
    print(json.dumps(head), flush=True)
    rows = []
    names = a.sides.split(",")
    for dts, Ds, Ss, cs in cases:
        for dt in (getattr(torch, x) for x in dts.split(",")):
            for D in (int(x) for x in Ds.split(",")):
                for S in (int(x) for x in Ss.split(",")):
                    for causal in (c == "1" for c in cs.split(",")):
                        B = max(1, a.tokens // S)
                        H = 1024 // D
                        with CS.CompileGuard() as guard:    # a degraded flex side fails the row
                            row = run_case(B, S, H, D, dt, causal, names, fa2)
                        if guard.problems:
                            row["failed"] = "compiled baseline degraded: " + "; ".join(guard.problems)
                            if "flex" in row["sides"]:
                                row["sides"]["flex"] = {"error": row["failed"]}
                        print(compact(row), flush=True)
                        rows.append(row)
                        if a.out:              # after every case: a later kill keeps the finished rows
                            with open(a.out + ".tmp", "w") as f:
                                json.dump({"head": head, "rows": rows}, f, indent=1)
                            os.replace(a.out + ".tmp", a.out)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"head": head, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
