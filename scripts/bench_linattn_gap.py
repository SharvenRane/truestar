"""Imported hybrid and SSM models and their linear attention layer against PyTorch and fla, on CUDA.

Two parts, both on one GPU in one process, every arm interleaved in a shuffled order per round,
about 0.5 s of warm up of that arm right before each timed round, median and spread over
``--rounds`` rounds (each round is the mean of ``--inner`` calls):

* ``model``: the test zoo families of ``truestar.testing_hf.LOWERED_2026`` (batch 4, 256 tokens,
  float32, TF32 off): transformers eager, the same model under torch.compile mode="max-autotune",
  and the Truestar program compiled for CUDA (its first call is checked against the float64
  reference; the timed calls replay its verified CUDA graph). Bitwise determinism: two Truestar
  calls on the same input are compared bit for bit.
* ``op``: the recurrence alone at the zoo shapes and at one realistic shape per rule, prefill
  (T tokens, no state) and decode (one token from a given state, final state returned):
  Truestar ``linear_attention`` (strict float32, and TF32; on prefill also the two pass kernels
  with both carries), fla's chunk and fused recurrent
  kernels when fla imports (fla's float32 dots are TF32), transformers' own PyTorch functions and
  the same under torch.compile. Every arm's error against the float64 sequential recurrence is
  printed; each arm is timed plain and replayed from a CUDA graph.

    python scripts/bench_linattn_gap.py --part all --out results/linattn_import/gap_l4.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import statistics
import time

import subprocess
import sys

if os.environ.get("BENCH_HIDE_FLA") == "1":   # transformers then runs its own PyTorch functions
    sys.modules["fla"] = None

import torch


def _smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:   # noqa: BLE001
        return None


def _sync():
    torch.cuda.synchronize()


WARM_S = 0.5
DRY = False


def _time_arms(arms, rounds, inner, warm_s=None, seed=0):
    """{name: fn} -> {name: {median_ms, min_ms, max_ms, iqr_ms}}; interleaved, shuffled rounds."""
    if DRY:   # --dry: every arm runs once, nothing is timed (a correctness run on a busy GPU)
        for fn in arms.values():
            fn()
        _sync()
        return {}
    rng = random.Random(seed)
    warm_s = WARM_S if warm_s is None else warm_s
    times = {n: [] for n in arms}
    names = list(arms)
    for _ in range(rounds):
        rng.shuffle(names)
        for n in names:
            fn = arms[n]
            t_end = time.perf_counter() + warm_s
            while time.perf_counter() < t_end:
                fn()
            _sync()
            t = time.perf_counter()
            for _ in range(inner):
                fn()
            _sync()
            times[n].append(1e3 * (time.perf_counter() - t) / inner)
    out = {}
    for n, ts in times.items():
        ts = sorted(ts)
        q1, q3 = ts[len(ts) // 4], ts[(3 * len(ts)) // 4]
        out[n] = {"median_ms": statistics.median(ts), "min_ms": ts[0], "max_ms": ts[-1], "iqr_ms": q3 - q1}
    return out


def _graphed(fn):
    """fn replayed from a CUDA graph (captured after 3 warm calls on a side stream)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def _rel(got, want):
    want = want.double()
    scale = want.abs().max().item() or 1.0
    return (got.double() - want).abs().max().item() / scale


# ---------------------------------------------------------------- model part

def model_part(families, rounds, inner, seq, batch, compile_families):
    from truestar import ir
    from truestar import testing_hf as th
    from truestar.compiler import compile_program
    rows = {}
    for name in families:
        r = {"seq": seq, "batch": batch}
        torch.manual_seed(0)
        model, _ = th.build(name, batch=batch)
        ids = torch.randint(3, th.VOCAB, (batch, seq), generator=torch.Generator().manual_seed(1))
        prog = ir.import_module(copy.deepcopy(model).double(), (ids,))
        eager = model.cuda()
        x = ids.cuda()
        arms = {}
        with torch.no_grad():
            want = eager(x)[0]
            arms["eager"] = lambda: eager(x)
            if name in compile_families:
                try:
                    t0 = time.perf_counter()
                    comp = torch.compile(copy.deepcopy(eager), mode="max-autotune", dynamic=False)
                    got_c = comp(x)[0]
                    comp(x)
                    r["compile_s"] = time.perf_counter() - t0
                    r["compile_rel_err_vs_eager"] = _rel(got_c, want)
                    arms["torch_compile_max_autotune"] = lambda: comp(x)
                except Exception as e:   # noqa: BLE001
                    r["torch_compile_max_autotune"] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
            cp = compile_program(prog, "cuda", "float32")
            try:
                out = cp([x])[0]                        # first call: checked against float64
            except Exception as e:   # noqa: BLE001
                r["truestar"] = f"refused: {str(e).splitlines()[0][:200]}"
                rows[name] = r
                print(name, json.dumps(r), flush=True)
                continue
            r["truestar_fallbacks"] = len(cp.report.fallbacks)
            r["truestar_rel_err_vs_eager"] = _rel(out, want)
            a = cp([x])[0].clone()
            b = cp([x])[0].clone()
            r["truestar_bitwise_repeat"] = bool(torch.equal(a, b))
            arms["truestar"] = lambda: cp([x])
            r["times"] = _time_arms(arms, rounds, inner)
        t = r["times"]
        for base in ("eager", "torch_compile_max_autotune"):
            if base in t:
                r[f"speedup_vs_{base}"] = t[base]["median_ms"] / t["truestar"]["median_ms"]
        rows[name] = r
        print(name, json.dumps(r), flush=True)
        del eager, cp, prog
        torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------- op part

SHAPES = {
    # name: (rule, B, T, H, dk, dv)
    "ssd_zoo": ("add", 4, 256, 8, 4, 8),            # Mamba 2 / Bamba / Zamba 2 zoo layer (state 4, head 8)
    "gdn_zoo": ("delta", 4, 256, 4, 8, 8),          # Qwen3.5 zoo layer (key 8, value 8, 4 value heads)
    "ssd_real": ("add", 2, 2048, 32, 128, 64),      # a Mamba 2 class layer: state 128, head 64
    "gdn_real": ("delta", 2, 2048, 16, 128, 128),   # a Qwen3.5 class layer: key 128, value 128
}


def _inputs(rule, B, T, H, dk, dv, seed=0, dev="cuda"):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(B, T, H, dk, generator=gen)
    k = torch.randn(B, T, H, dk, generator=gen)
    v = torch.randn(B, T, H, dv, generator=gen)
    if rule == "delta":
        q = q / q.norm(dim=-1, keepdim=True)
        k = k / k.norm(dim=-1, keepdim=True)
        beta = torch.rand(B, T, H, generator=gen)
    else:
        q, k = q / dk ** 0.5, k / dk ** 0.5
        beta = None
    g = -torch.rand(B, T, H, generator=gen) * 0.5 - 0.01      # log decays in [-0.51, -0.01]
    s0 = torch.randn(B, H, dk, dv, generator=gen) * 0.1
    mv = lambda t: None if t is None else t.to(dev)  # noqa: E731
    return tuple(mv(t) for t in (q, k, v, g, beta, s0))


def _fla():
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        from fla.ops.simple_gla import chunk_simple_gla, fused_recurrent_simple_gla
        return {"chunk_delta": chunk_gated_delta_rule, "rec_delta": fused_recurrent_gated_delta_rule,
                "chunk_add": chunk_simple_gla, "rec_add": fused_recurrent_simple_gla}
    except Exception as e:   # noqa: BLE001
        return f"fla not importable: {type(e).__name__}: {e}"


def _hf_fns():
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
        from transformers.models.mamba2 import modeling_mamba2 as mm
        return {"chunk_delta": mq.torch_chunk_gated_delta_rule, "rec_delta": mq.torch_recurrent_gated_delta_rule,
                "ssd_chunk": mm.mamba2_chunk_scan}
    except Exception as e:   # noqa: BLE001
        return f"transformers functions not importable: {e}"


def _torch_add_step(q, k, v, g, s0, scale):
    """One decode step of the add rule in plain PyTorch (the selective state update)."""
    S = s0 * g[:, 0, :, None, None].exp() + k[:, 0, :, :, None] * v[:, 0, :, None, :]
    return torch.einsum("bhk,bhkv->bhv", q[:, 0], S)[:, None] * scale, S


def op_part(shapes, rounds, inner, compile_baseline):
    from truestar.linattn import linear_attention, reference
    fla = _fla()
    hf = _hf_fns()
    rows = {"fla": fla if isinstance(fla, str) else "imported", "hf": hf if isinstance(hf, str) else "imported"}
    for sname in shapes:
        rule, B, T, H, dk, dv = SHAPES[sname]
        for mode in ("prefill", "decode"):
            TT = T if mode == "prefill" else 1
            q, k, v, g, beta, s0 = _inputs(rule, B, TT, H, dk, dv)
            st = s0 if mode == "decode" else None
            with torch.no_grad():
                o64, S64 = reference.recurrent(*(None if t is None else t.double() for t in (q, k, v, g, beta)),
                                               rule=rule, scale=1.0,
                                               initial_state=None if st is None else st.double())
            arms, errs, notes = {}, {}, {}

            def ts(tf32, passes=1, carry=None):
                return lambda: linear_attention(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=st,
                                                allow_tf32=tf32, output_final_state=True, passes=passes, carry=carry)
            kinds = [("truestar", False, 1, None), ("truestar_tf32", True, 1, None)]
            if mode == "prefill":   # the two pass prefill (2026-11-28), both carries
                kinds += [(f"truestar_2pass_{c}{'_tf32' if t else ''}", t, 2, c)
                          for t in (False, True) for c in ("state", "proj")]
            for nm, tf32, passes, carry in kinds:
                fn = ts(tf32, passes, carry)
                o, S = fn()
                errs[nm] = {"o": _rel(o, o64), "S": _rel(S, S64)}
                o2, S2 = fn()
                notes[nm + "_bitwise_repeat"] = bool(torch.equal(o, o2) and torch.equal(S, S2))
                arms[nm] = fn
            if not isinstance(fla, str):
                key = ("chunk_" if mode == "prefill" else "rec_") + rule
                f = fla[key]
                if rule == "delta":
                    fn = (lambda f=f: f(q, k, v, g=g, beta=beta, scale=1.0, initial_state=st, output_final_state=True))
                else:
                    fn = (lambda f=f: f(q, k, v, g=g, scale=1.0, initial_state=st, output_final_state=True))
                try:
                    o, S = fn()
                    errs["fla"] = {"o": _rel(o, o64), "S": _rel(S, S64)}
                    arms["fla"] = fn
                except Exception as e:   # noqa: BLE001
                    notes["fla"] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            # transformers' own PyTorch functions (the eager path the models run without fla)
            base = None
            if not isinstance(hf, str):
                if rule == "delta":
                    # the PyTorch function itself (with fla installed transformers' module function
                    # calls fla); it scales q by 1/sqrt(dk), so q is passed scaled up by sqrt(dk)
                    f = hf["chunk_delta"] if mode == "prefill" else hf["rec_delta"]
                    f = getattr(f, "__wrapped__", f)
                    qs = q * dk ** 0.5
                    base = (lambda f=f: f(qs, k, v, g, beta, initial_state=st, output_final_state=True))
                elif mode == "prefill":
                    # mamba2_chunk_scan in SSD form: x = v / dt with dt = 1 so v stays v, A per head = g
                    # is not per step there, so the eager SSD baseline is timed on its own inputs:
                    # hidden_states [B, T, H, dv], dt [B, T, H], A [H], B and C [B, T, 1, dk]
                    f = getattr(hf["ssd_chunk"], "__wrapped__", hf["ssd_chunk"])
                    xs = v
                    dt = torch.ones(B, TT, H, device="cuda") * 0.3
                    A = -torch.rand(H, device="cuda")
                    Bm = k[:, :, :1].contiguous()
                    Cm = q[:, :, :1].contiguous()
                    base = (lambda f=f: f(xs, dt, A, Bm, Cm, chunk_size=256, D=None, return_final_states=True))
                    notes["eager_note"] = "eager SSD timed on equivalent shapes (group 1), error not compared"
                else:
                    base = (lambda: _torch_add_step(q, k, v, g, st, 1.0))
            if base is not None:
                try:
                    with torch.no_grad():
                        o, S = base()
                    if "eager_note" not in notes:
                        errs["eager"] = {"o": _rel(o, o64), "S": _rel(S, S64)}
                    arms["eager"] = base
                    if compile_baseline:
                        cb = torch.compile(base, mode="max-autotune", dynamic=False)
                        cb()
                        cb()
                        arms["torch_compile_max_autotune"] = cb
                except Exception as e:   # noqa: BLE001
                    notes["eager"] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
            # graphed variants (GPU time without the per call host cost)
            for nm in list(arms):
                try:
                    arms[nm + "_graph"] = _graphed(arms[nm])
                except Exception as e:   # noqa: BLE001
                    notes[nm + "_graph"] = f"capture failed: {type(e).__name__}: {str(e).splitlines()[0][:160]}"
            with torch.no_grad():
                times = _time_arms(arms, rounds, inner)
            row = {"shape": dict(zip(("rule", "B", "T", "H", "dk", "dv"), (rule, B, TT, H, dk, dv))),
                   "err_vs_float64": errs, "notes": notes, "times": times}
            rows[f"{sname}/{mode}"] = row
            print(sname, mode, json.dumps(row), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("all", "model", "op"))
    ap.add_argument("--families", default="mamba2,falcon_h1,qwen3_5,bamba,zamba2")
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--no-compile", action="store_true", help="no torch.compile arm in the op part")
    ap.add_argument("--compile-families", default="mamba2,falcon_h1,qwen3_5,bamba,zamba2")
    ap.add_argument("--warm", type=float, default=0.5, help="seconds of warm up before each timed round")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model-nofla", action="store_true", help="also run the model part with fla hidden")
    ap.add_argument("--dry", action="store_true", help="op part only: run every arm and its checks once, time nothing")
    a = ap.parse_args()
    global WARM_S, DRY
    WARM_S = a.warm
    DRY = a.dry
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import transformers
    meta = {"transformers": transformers.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "tf32_torch": False, "smi_before": _smi(),
            "fla_hidden": os.environ.get("BENCH_HIDE_FLA") == "1"}
    try:
        import fla
        meta["fla"] = getattr(fla, "__version__", "?")
    except Exception:   # noqa: BLE001
        meta["fla"] = None
    try:
        import nvidia_smi  # noqa: F401
    except Exception:   # noqa: BLE001
        pass
    print("meta", json.dumps(meta), flush=True)
    res = {"meta": meta}
    if a.part in ("all", "op"):
        res["op"] = op_part(a.shapes.split(","), a.rounds, a.inner, not a.no_compile)
    if a.part in ("all", "model"):
        res["model"] = model_part(a.families.split(","), a.rounds, a.inner, a.seq, a.batch, a.compile_families.split(","))
    if a.model_nofla and a.part in ("all", "model"):
        cmd = [sys.executable, __file__, "--part", "model", "--families", a.families, "--rounds", str(a.rounds),
               "--inner", str(a.inner), "--seq", str(a.seq), "--batch", str(a.batch)] + (["--no-compile"] if a.no_compile else [])
        p = subprocess.run(cmd, env=dict(os.environ, BENCH_HIDE_FLA="1"), capture_output=True, text=True)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
        res["model_nofla"] = json.loads(line[-1][12:])["model"] if line else {"failed": p.stderr[-2000:]}
    meta["smi_after"] = _smi()
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("RESULT_JSON", json.dumps(res))


if __name__ == "__main__":
    main()
