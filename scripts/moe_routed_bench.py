"""Routed MoE layer speed: Truestar against transformers eager, its grouped_mm, and torch.compile.

    PYTHONPATH=src python scripts/moe_routed_bench.py [--json out.json] [--quick] [--only mixtral,qwen3]

One MoE block of transformers (MixtralSparseMoeBlock, Qwen3MoeSparseMoeBlock: router plus routed
experts), random weights, inputs [1, T, H]. Candidates, all on the same GPU in the same process:

* ``hf_eager``: the block as transformers runs it (its default experts implementation);
* ``hf_grouped_mm``: the block with ``experts_implementation="grouped_mm"``, when it runs here;
* ``hf_compile``: ``torch.compile`` of the eager block in its fastest mode that works here:
  "max-autotune", else the same with ``torch.compiler.cudagraph_mark_step_begin()`` before every
  call, else "max-autotune-no-cudagraphs" (``compiled_side``: every mode is run 8 times and compared
  with the eager block first; the row names the mode and why the others were rejected);
* ``ts_compiled``: ``ir.import_module`` of the block, ``compile_program`` (the routed ``moe_experts``
  op, the router as IR ops), CUDA graphs on (the default);
* ``ts_kernel``: the eager block with its experts call replaced by ``truestar.moe.routed_experts``
  (float32 rows add ``ts_kernel_segments_cublas``, the cuBLAS per expert form that was the float32
  default before 2026-11-28, and ``ts_kernel_tf32`` / ``hf_eager_tf32`` with TF32 allowed).

Forward: the block's output. Training step: forward and the gradient of every parameter and of x for
a fixed cotangent (``torch.autograd.grad``; Truestar: ``ir.autodiff.grad`` compiled). TF32 off.
Timing: each round warms a candidate for about 0.5 s and then times ``--reps`` calls with CUDA
events; rounds are interleaved in a shuffled order; median and the 10th to 90th percentile spread
over every timed call. Verification at the smallest T of each row: the forward and every gradient
of ts_compiled against the float64 block (transformers in float64), relative max error, also
against the float64 block on the experts transformers eager chose (``hf_eager_fp64_same_routes_rel_out``:
in bfloat16 a few tokens on near ties take other experts than float64; Truestar's own number on its own
routes is ``ts_forward_verified`` / ``ts_train_verified``, from the verifier); ``--verify-all`` verifies every
T; and two runs of ts_compiled bitwise equal at every T. Every candidate of a row reads the same
weight tensors (one copy on the GPU), a candidate that fails is dropped from the row and named, and
the forward results are printed before the training step runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import statistics
import subprocess
import sys
import time


def _fresh_compile():
    """every case starts from a clean torch.compile state (scripts/bench_compile_state.py),
    before its torch.compile sides are built and outside every timer."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()


def _ensure_transformers():
    try:
        import transformers  # noqa: F401
        from transformers.models.qwen3_moe import modeling_qwen3_moe  # noqa: F401
        if int(transformers.__version__.split(".")[0]) >= 5:
            return
    except Exception:  # noqa: BLE001
        pass
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5"], check=True)


_ensure_transformers()

import torch  # noqa: E402
import transformers  # noqa: E402

from truestar import ir  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.ir.autodiff import grad  # noqa: E402
from truestar.moe import routed as R  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchspec as BS  # noqa: E402  (bench gate: per case preflight)

PEAK = {"bfloat16": 121e12, "float32": 30.3e12}   # L4 dense tensor (bf16) and FP32 peaks, NVIDIA's sheet
BW = 300e9                                          # L4 memory bandwidth, bytes/s

FAMILIES = {
    # name: (model type, E, k, H, I)
    "mixtral": ("mixtral", 8, 2, 1024, 3584),
    "qwen3": ("qwen3_moe", 64, 8, 2048, 768),
}


def build_block(fam, dtype, impl="eager", seed=0):
    from transformers import AutoConfig
    kind, E, k, H, I = FAMILIES[fam]
    if kind == "mixtral":
        from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock as Block
        cfg = AutoConfig.for_model("mixtral", hidden_size=H, intermediate_size=I, num_local_experts=E,
                                   num_experts_per_tok=k, router_jitter_noise=0.0, experts_implementation=impl)
    else:
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock as Block
        cfg = AutoConfig.for_model("qwen3_moe", hidden_size=H, moe_intermediate_size=I, num_experts=E,
                                   num_experts_per_tok=k, norm_topk_prob=True, experts_implementation=impl)
    torch.manual_seed(seed)
    blk = Block(cfg)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in blk.named_parameters():
            fan = p.shape[-1]
            p.copy_(torch.randn(p.shape, generator=g) / fan ** 0.5)
    return blk.eval().to("cuda", dtype)


def first(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def experts_of(blk):
    return next(m for m in blk.modules() if hasattr(m, "gate_up_proj"))


def shared_copy(blk):
    """A copy of the module tree on the same parameter and buffer tensors (no GPU memory)."""
    keep = list(blk.parameters()) + list(blk.buffers())
    return copy.deepcopy(blk, {id(t): t for t in keep})


def agrees(got, want):
    """(largest relative error over the tokens that agree, fraction of tokens that do not) of a
    compiled baseline against the eager block, or (None, fraction) when it is not the same block.
    Whole tensors cannot be compared in bfloat16: a few tokens on router near ties take other
    experts under another matmul rounding (Qwen3 MoE at 512 tokens: 0.22 of the output whole), as
    between Truestar and float64. So the first tensor (the output, or dx of a training step) is
    compared row by row: at most 10% of the tokens may differ, the others within 5e-2 (bfloat16)
    or 1e-4 (float32) of the largest eager value; every tensor must be finite."""
    if not all(bool(torch.isfinite(t).all()) for t in got):
        return None, 1.0
    g, w = got[0].double(), want[0].double()
    g, w = g.reshape(-1, g.shape[-1]), w.reshape(-1, w.shape[-1])
    tol = 5e-2 if want[0].dtype == torch.bfloat16 else 1e-4
    row = (g - w).abs().amax(-1) / w.abs().max().clamp(min=1e-300)
    bad = row > tol
    off = float(bad.double().mean())
    if off > 0.1:
        return None, off
    return float(row[~bad].max()) if bool((~bad).any()) else 0.0, off


def compiled_side(make_call, want, res, key):
    """torch.compile as a baseline that really repeats. ``make_call(module wrapper) -> f``, ``f() ->
    tensors``; ``want``: the eager results. Measured on the RTX 5070 Ti (repro, bfloat16, 512 tokens,
    60 training calls each): Mixtral under max-autotune dies at call 4 with "Trying to backward
    through the graph a second time", at call 2 with cudagraph_mark_step_begin(); Qwen3 runs 60 calls
    plain and dies at call 2 with the mark; without CUDA graphs both run 60 calls and match eager
    (2.6e-3, 1.1e-3). The CUDA graph path is the cause; which tensor carries the stale history was not
    traced. So each mode runs 8 calls and must match the eager block before it is timed."""
    tried = {}
    for mode, mark in (("max-autotune", False), ("max-autotune", True), ("max-autotune-no-cudagraphs", False)):
        label = mode + (" + cudagraph_mark_step_begin" if mark else "")
        t0 = time.perf_counter()
        try:
            f = make_call(lambda m, mode=mode: torch.compile(m, mode=mode))

            def call(f=f, mark=mark):
                if mark:
                    torch.compiler.cudagraph_mark_step_begin()
                return f()
            for _ in range(8):
                got = [t.detach().clone() for t in call()]
            err, off = agrees(got, want)
            if err is None:
                raise RuntimeError(f"differs from the eager block on {off:.1%} of the tokens")
            res[f"{key}_mode"], res[f"{key}_rel_to_eager"] = label, err
            res[f"{key}_tokens_off_eager"] = off
            res[f"{key}_compile_s"] = time.perf_counter() - t0
            res[f"{key}_rejected"] = tried
            return call
        except Exception as e:  # noqa: BLE001
            tried[label] = f"{type(e).__name__}: {str(e)[:200]}"
            torch.cuda.empty_cache()
    res[key] = f"not run: {tried}"
    return None


def patch_routed(blk):
    ex = experts_of(blk)
    act = R.act_name(ex.act_fn)

    def fwd(hidden_states, top_k_index, top_k_weights):
        return R.routed_experts(hidden_states, top_k_index, top_k_weights, ex.gate_up_proj, ex.down_proj, act)
    ex.forward = fwd
    return blk


def timed(fn, reps):
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return out


def warm(fn, seconds=0.5):
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < seconds or n < 2:
        fn()
        n += 1
    torch.cuda.synchronize()


def measure(cands, rounds, reps):
    times = {k: [] for k in cands}       # one list of reps per round (the Row raw layout)
    failed = {}
    for _ in range(rounds):
        order = [k for k in cands if k not in failed]
        random.shuffle(order)
        for k in order:
            try:
                warm(cands[k])
                times[k].append(timed(cands[k], reps))
            except Exception as e:  # noqa: BLE001 (one side never costs the row the others)
                failed[k] = f"{type(e).__name__}: {str(e)[:200]}"
                torch.cuda.empty_cache()
    res = {}
    for k, rounds_ in times.items():
        if k in failed:
            res[k] = dict(error=failed[k])
            continue
        ts = sorted(v for r in rounds_ for v in r)
        q = lambda p: ts[min(len(ts) - 1, int(p * len(ts)))]  # noqa: E731
        res[k] = dict(median=statistics.median(ts), p10=q(0.1), p90=q(0.9), n=len(ts),
                      raw=[[float(v) for v in r] for r in rounds_], raw_unit="ms")
    return res


def rel(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-300)).item()


def ts_programs(blk, x):
    prog = ir.import_module(shared_copy(blk), (x,))
    assert any(n.op == "moe_experts" for n in prog.nodes), "the block did not lower to moe_experts"
    names = [v.name for v in prog.params if v.name in dict(blk.named_parameters())]
    step = grad(prog, wrt=[prog.inputs[0].name] + names, of=[0], seed="input")
    return prog, step, names


def row(fam, T, dtype, rounds, reps, verify):
    _fresh_compile()
    dts = str(dtype).replace("torch.", "")
    kind, E, k, H, I = FAMILIES[fam]
    res = {"family": fam, "T": T, "E": E, "k": k, "H": H, "I": I, "dtype": dts}
    blk = build_block(fam, dtype)
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(1, T, H, generator=g)).to("cuda", dtype)
    cot = (torch.randn(1, T, H, generator=g) / T ** 0.5).to("cuda", dtype)
    params = list(blk.parameters())

    # Truestar compiled forward and training step
    t0 = time.perf_counter()
    prog, step, names = ts_programs(blk, x)
    mixed = dtype != torch.float32     # the router keeps float32 islands (its softmax): mixed precision
    def build(p, args, name):
        """Compile and make the first (verified) call. A refusal of the end to end check is recorded
        (the row is then REFUSED) and the program is compiled again without checks for timing."""
        cp = compile_program(p, "cuda", dts, allow_tf32=False, verify="first" if verify else "off", mixed=mixed)
        try:
            out = cp(args)
            if verify:
                res[f"ts_{name}_verified"] = dict(max_error=cp.max_error, bar=cp.end_to_end_tolerance(), near_ties=[
                    {k: t[k] for k in ("op", "count", "max_margin", "noise")} for t in cp.near_ties])
            return cp, out
        except Exception as e:  # noqa: BLE001
            if "end to end" not in str(e):
                raise
            res[f"ts_{name}_end_to_end_refusal"] = str(e)[-600:]
            cp = compile_program(p, "cuda", dts, allow_tf32=False, verify="off", mixed=mixed)
            return cp, cp(args)

    cp_f, o1 = build(prog, [x], "forward")
    o1 = o1[0]
    cp_b, gb1 = build(step, [x, cot], "train")
    res["ts_compile_s"] = time.perf_counter() - t0
    o2 = cp_f([x])[0]
    gb2 = cp_b([x, cot])
    res["ts_bitwise_two_runs"] = bool(torch.equal(o1, o2) and all(torch.equal(p, q) for p, q in zip(gb1, gb2)))
    # the second call of a CUDA program replays a CUDA graph checked bitwise against the first
    o3 = cp_f([x])[0]
    gb3 = cp_b([x, cot])
    res["ts_bitwise_graph_replay"] = bool(torch.equal(o1, o3) and all(torch.equal(p, q) for p, q in zip(gb1, gb3)))

    # float64: transformers' own block in float64 on the same weights. Above 512 tokens it runs on the
    # CPU: on an 8 GB card the float64 Qwen3 block at 2048 tokens ran out of memory, and that CUDA error
    # left the process unusable for every later row (G14 11-29). Truestar's own check is not affected.
    if verify:
        d64 = x.device if T <= 512 else torch.device("cpu")
        b64 = copy.deepcopy(blk).to(d64, torch.float64)
        x64 = x.to(d64, torch.float64).requires_grad_(True)
        out64 = first(b64(x64))
        g64 = torch.autograd.grad(out64, [x64] + list(b64.parameters()), cot.to(d64, torch.float64))
        res["ts_fp64_rel_out"] = rel(o1, out64)
        pn = [n for n, _ in b64.named_parameters()]
        by = dict(zip(["x"] + pn, g64))
        got = dict(zip(["x"] + names, gb1[len(prog.outputs):]))
        res["ts_fp64_rel_grads"] = {n: rel(got[n], by[n]) for n in got}
        picks = []
        hooks = [experts_of(m).register_forward_pre_hook(lambda _m, a: picks.append(a[1].sort(-1).values.cpu()))
                 for m in (blk, b64)]
        with torch.no_grad():
            hf_o = first(blk(x))
            first(b64(x.to(d64, torch.float64)))
        for h_ in hooks:
            h_.remove()
        # the float64 block on the experts the bfloat16 router chose: what is left is rounding
        from truestar.ir.moe_ops import definition
        with torch.no_grad():
            ex = experts_of(b64)
            x0 = x.to(d64, torch.float64)[0]
            s64 = torch.softmax(x0 @ b64.gate.weight.T, -1)
            ri = torch.sort(torch.softmax((x[0] @ blk.gate.weight.T).float(), -1), dim=-1, descending=True,
                            stable=True).indices[:, :k].to(d64)
            rv = s64.gather(1, ri)
            forced = definition(x0, ri, rv / rv.sum(-1, keepdim=True), ex.gate_up_proj, ex.down_proj,
                                R.act_name(ex.act_fn))
        res["hf_eager_fp64_same_routes_rel_out"] = rel(hf_o.reshape(forced.shape), forced)
        del forced, s64
        res["routing_tokens_differing_from_fp64"] = int((picks[0] != picks[1]).any(-1).sum())
        res["hf_eager_fp64_rel_out"] = rel(hf_o, out64)
        xx = x.clone().requires_grad_(True)
        hg = torch.autograd.grad(first(blk(xx)), [xx] + params, cot)
        res["hf_eager_fp64_rel_grads"] = {n: rel(a, by[n]) for n, a in zip(["x"] + pn, hg)}
        same = [first(blk(x)) for _ in range(2)]
        res["hf_eager_bitwise_two_runs"] = bool(torch.equal(same[0], same[1]))
        del b64, x64, out64, g64

    fwd = {"ts_compiled": lambda: cp_f([x]), }
    trn = {"ts_compiled": lambda: cp_b([x, cot])}

    def hf_train(m):
        xx = x.detach().requires_grad_(True)
        ps = list(m.parameters()) if not hasattr(m, "_orig_mod") else list(m._orig_mod.parameters())

        def f():
            return torch.autograd.grad(first(m(xx)), [xx] + ps, cot)
        return f

    with torch.no_grad():
        fwd["hf_eager"] = lambda: blk(x)
    trn["hf_eager"] = hf_train(blk)
    kb = patch_routed(shared_copy(blk))
    fwd["ts_kernel"] = lambda: kb(x)
    trn["ts_kernel"] = hf_train(kb)
    if dtype == torch.float32:
        # ts_kernel is Truestar's own grouped kernels in strict float32 (the default since 2026-11-28).
        # Before / vendor baseline: one cuBLAS matmul per expert (TRUESTAR_MOE_METHOD=segments).
        def forced(f):
            def g():
                os.environ["TRUESTAR_MOE_METHOD"] = "segments"
                try:
                    return f()
                finally:
                    os.environ.pop("TRUESTAR_MOE_METHOD", None)
            return g

        def tf32(f):       # PyTorch's TF32 policy on for this candidate only (eager calls follow it)
            def g():
                torch.backends.cuda.matmul.allow_tf32 = True
                try:
                    return f()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = False
            return g
        fwd["ts_kernel_segments_cublas"] = forced(lambda: kb(x))
        trn["ts_kernel_segments_cublas"] = forced(hf_train(kb))
        fwd["ts_kernel_tf32"] = tf32(lambda: kb(x))
        trn["ts_kernel_tf32"] = tf32(hf_train(kb))
        fwd["hf_eager_tf32"] = tf32(lambda: blk(x))
        trn["hf_eager_tf32"] = tf32(hf_train(blk))
    try:
        gm = build_block(fam, dtype, impl="grouped_mm")
        own = dict(blk.named_parameters())
        for mod in gm.modules():              # the same weight tensors as every other candidate
            for nm in list(mod._parameters):
                full = next(n for n, q in gm.named_parameters() if q is mod._parameters[nm])
                mod._parameters[nm] = own[full]
        with torch.no_grad():
            first(gm(x))
        fwd["hf_grouped_mm"] = lambda: gm(x)
        trn["hf_grouped_mm"] = hf_train(gm)
        if verify:
            res["hf_grouped_mm_bitwise_two_runs"] = bool(torch.equal(first(gm(x)), first(gm(x))))
    except Exception as e:  # noqa: BLE001
        res["hf_grouped_mm"] = f"not run: {type(e).__name__}: {str(e)[:160]}"
    torch.cuda.empty_cache()
    if os.environ.get("MOE_BENCH_NO_COMPILE"):
        res["hf_compile"] = "not run: torch.compile skipped (--no-compile)"
    else:
        def fwd_call(wrap):
            m = wrap(shared_copy(blk))

            def f():
                with torch.no_grad():
                    return [first(m(x))]
            return f
        with torch.no_grad():
            want = [first(blk(x))]
        f = compiled_side(fwd_call, want, res, "hf_compile_fwd")
        if f is not None:
            fwd["hf_compile"] = f
    with torch.no_grad():
        res["forward"] = measure(fwd, rounds, reps)
    print(json.dumps({"partial": "forward", "family": fam, "T": T, "dtype": dts, "forward": res["forward"]}),
          flush=True)
    if not os.environ.get("MOE_BENCH_NO_COMPILE"):
        fwd.pop("hf_compile", None)           # its graphs and pools go before the training step
        torch.cuda.empty_cache()
        f = compiled_side(lambda wrap: hf_train(wrap(shared_copy(blk))), list(hf_train(blk)()), res,
                          "hf_compile_train")
        if f is not None:
            trn["hf_compile"] = f
    res["train"] = measure(trn, rounds, reps)
    fl = R.flops(T, k, H, I)
    by = 2 if dtype == torch.bfloat16 else 4
    wbytes = E * 3 * H * I * by
    for part, f in (("forward", fl), ("train", 3 * fl)):
        ts = [v["median"] for k, v in res[part].items() if k.startswith("ts_") and "median" in v]
        if not ts:                  # every Truestar side failed (its error is in the row): no roofline line
            continue
        best = min(ts) * 1e-3
        res[f"{part}_roofline"] = dict(expert_flops=f, ts_tflops=f / best / 1e12, peak_frac=f / best / PEAK[dts],
                                       weight_bytes=wbytes, min_time_ms_compute=f / PEAK[dts] * 1e3,
                                       min_time_ms_weights=wbytes * (1 if part == "forward" else 3) / BW * 1e3)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default="")
    p.add_argument("--only", default="mixtral,qwen3")
    p.add_argument("--tokens", default="512,2048,8192")
    p.add_argument("--dtypes", default="bfloat16,float32")
    p.add_argument("--rounds", type=int, default=BS.MIN_ROUNDS,
                   help="interleaved rounds per side (default benchspec.MIN_ROUNDS: fewer is PROVISIONAL)")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--budget-s", dest="budget_s", type=float, default=2400.0,
                   help="start no new row after this many seconds (the Modal run must return its output)")
    p.add_argument("--no-compile", dest="no_compile", action="store_true",
                   help="skip the torch.compile max-autotune candidate")
    p.add_argument("--verify-all", dest="verify_all", action="store_true",
                   help="float64 checks at every T, not only the smallest")
    a = p.parse_args()
    if a.no_compile:
        os.environ["MOE_BENCH_NO_COMPILE"] = "1"
    os.environ.setdefault("TRUESTAR_VERIFY_DEVICE", "gpu")
    random.seed(0)
    out = {"torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0), "rows": []}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    t_start = time.perf_counter()
    for dts in a.dtypes.split(","):
        for fam in a.only.split(","):
            toks = [int(t) for t in a.tokens.split(",")]
            for i, T in enumerate(toks):
                if time.perf_counter() - t_start > a.budget_s:
                    out["rows"].append({"family": fam, "T": T, "dtype": dts, "error": "skipped: time budget"})
                    print(json.dumps(out["rows"][-1]), flush=True)
                    continue
                pre = BS.gate_case(f"{fam} T{T} {dts}")   # inside the gate: refuse / record per row
                try:
                    r = row(fam, T, getattr(torch, dts), a.rounds, a.reps, verify=(i == 0 or a.verify_all))
                except Exception as e:  # noqa: BLE001
                    import traceback
                    r = {"family": fam, "T": T, "dtype": dts, "error": traceback.format_exc()[-1500:]}
                if pre is not None:
                    r["preflight"], r["precision_state"] = pre, BS.precision_state()
                out["rows"].append(r)
                print(json.dumps(r, default=str), flush=True)
                torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
