"""Scoring v2, group S7 (CPU, 2 threads, kind cpu): Truestar, PyTorch and JAX in one gate pass.

    PYTHONPATH=src python scripts/bench_run.py --result OUT/v2_S7.json -- \\
        scripts/bench_v2_s7.py --out OUT/v2_S7.json [--sets ts,pt,jx] [--rows substr,...]
    python scripts/bench_v2_s7.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl

ts rows (``cpu <case>``): the cases of scripts/bench_cpu.py --threads 2, their Truestar and PyTorch sides
built by that script's own case functions (bench_cpu.CASES):
  cpu mlp_fwd    Linear 256-1024 GELU 1024-1024 GELU 1024-10, batch 64, float32 forward
  cpu mlp_train  the same sizes, one step: forward, cross entropy, backward, AdamW (lr 1e-3, wd 0.01)
  cpu decode     one greedy dense KV cache decode step of examples/llama_paged_decode.py
  cpu resnet18   torchvision resnet18 forward, batch 1, 3x64x64, eval
  sides: torch eager (eager), torch.compile default mode (compile_default, Inductor C++), Truestar
  compile_program(prog, "cpu", "float32") (truestar_cpu); JAX jit on the CPU device.
pt rows (PyTorch proposed): S7_pt cpu mlp B32 1024-4096-1024 gelu fp32, S7_pt cpu resnet18 B1 224 fp32
jx rows (JAX proposed):     S7_jx cpu mlp B256 784-2048-2048-10 relu fp32, S7_jx cpu resnet18 B4 112 fp32
  sides: eager, compile_default, compile_max_autotune; truestar_cpu; JAX xla_cpu_jit (NHWC for resnet).

Threads (every framework alike): each child pins itself to 2 CPUs (V2_S7_CPUS, default the first two of
its affinity mask) before torch or JAX loads, torch.set_num_threads(2), numba 2 threads, OMP and MKL 2
threads, TORCHINDUCTOR_COMPILE_THREADS=1; XLA's CPU client sizes its pools from the affinity mask. No
GPU: CUDA_VISIBLE_DEVICES="" and JAX_PLATFORMS=cpu. Weights and inputs: bench_v2_s2s7a8_prep.py s7_*
files (the ts ones with bench_cpu.py's seeds). Every side is timed by bench_v2_common.timed (gate case
first, rounds 5 x reps 5).
"""

from __future__ import annotations

import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
import bench_v2_s2s7a8_common as K  # noqa: E402
import bench_v2_s2s7a8_prep as P  # noqa: E402

GROUP = "S7"
PREP = ("s7",)
THREADS = 2

ROWS = [  # (set, row label, data file, kind, bench_cpu case)
    ("ts", "cpu mlp_fwd", "s7_mlp_fwd", "mlp_gelu", "mlp_fwd"),
    ("ts", "cpu mlp_train", "s7_mlp_train", "mlp_train", "mlp_train"),
    ("ts", "cpu decode", "s7_decode", "decode", "decode"),
    ("ts", "cpu resnet18", "s7_resnet18", "resnet", "resnet18"),
    ("pt", "S7_pt cpu mlp B32 1024-4096-1024 gelu fp32", "s7_pt_mlp", "mlp_gelu", None),
    ("pt", "S7_pt cpu resnet18 B1 224 fp32", "s7_pt_resnet18", "resnet", None),
    ("jx", "S7_jx cpu mlp B256 784-2048-2048-10 relu fp32", "s7_jx_mlp", "mlp_relu", None),
    ("jx", "S7_jx cpu resnet18 B4 112 fp32", "s7_jx_resnet18", "resnet", None),
]
# bench_cpu.py arm name -> v2 side of the torch and truestar children
TS_ARMS = {"torch": (("torch eager", "eager"), ("torch.compile", "compile_default")),
           "truestar": (("truestar", "truestar_cpu"),)}
DEC_CFG = dict(vocab=2048, dim=256, heads=8, kv_heads=2, head_dim=32, layers=4, ffn=704, eps=1e-6)


def choose_cpus(spec, current, n=THREADS):
    """The CPUs a child pins itself to: ``spec`` (comma separated ids) when given, else the first ``n``
    of its current affinity."""
    if spec:
        return sorted({int(c) for c in spec.split(",") if c.strip()})
    return sorted(current)[:n]


def cpu_setup():
    """Before torch, numba or JAX loads: 2 CPUs, 2 threads, no GPU. Returns the affinity set."""
    for k, v in (("OMP_NUM_THREADS", str(THREADS)), ("MKL_NUM_THREADS", str(THREADS)),
                 ("NUMBA_NUM_THREADS", str(THREADS)), ("TORCHINDUCTOR_COMPILE_THREADS", "1"),
                 ("CUDA_VISIBLE_DEVICES", ""), ("JAX_PLATFORMS", "cpu")):
        os.environ[k] = v
    try:
        cpus = choose_cpus(os.environ.get("V2_S7_CPUS", ""), os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus)
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):      # no affinity call on this OS: threads only
        return None


def affinity():
    try:
        return sorted(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return None


def rows_of(sets, rows):
    return [r for r in ROWS if r[0] in sets and K.want(rows, r[1])]


# ============================================================================= JAX
def run_jax(out, sets, rows):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_default_matmul_precision", "highest")
    import bench_v2_s2s7a8_jax as J
    cpu = jax.devices("cpu")[0]
    flags = {"platform": jax.default_backend(), "devices": str(jax.devices()), "affinity": affinity(),
             "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""), "precision": "highest", "jit": True}
    for set_, row, data, kind, _case in rows_of(sets, rows):
        d = P.load(data)
        p = J.load_params(d, device=cpu)
        if kind in ("mlp_gelu", "mlp_relu"):
            act = (lambda h: jax.nn.gelu(h, approximate=False)) if kind == "mlp_gelu" else jax.nn.relu

            def build(act=act, d=d, p=p):
                x = jax.device_put(d["x"], cpu)
                f = jax.jit(lambda p, x: J.mlp(p, x, act))
                return (lambda: f(p, x)), {"rel_err_vs_f64": J.rel_err(f(p, x), d["ref"])}
            K.run_side(out, set_, row, "xla_cpu_jit", build, C.jax_sync, flags=flags)
        elif kind == "resnet":
            def build(d=d, p=p):
                x = jax.device_put(J.nchw_to_nhwc(d["x"]), cpu)
                f = jax.jit(lambda p, x: J.resnet(p, x))
                return (lambda: f(p, x)), {"rel_err_vs_f64": J.rel_err(f(p, x), d["ref"])}
            K.run_side(out, set_, row, "xla_cpu_jit_nhwc", build, C.jax_sync, flags=flags)
        elif kind == "mlp_train":
            def build(d=d, p=p):
                x = jax.device_put(d["x"], cpu)
                y = jax.device_put(d["y"].astype(np.int32), cpu)
                act = lambda h: jax.nn.gelu(h, approximate=False)  # noqa: E731

                def loss(p, x, y):
                    return J.cross_entropy(J.mlp(p, x, act), y)

                def step(p, m, v, t, x, y):
                    l, g = jax.value_and_grad(loss)(p, x, y)
                    p, m, v, t = J.adamw(p, g, m, v, t, lr=1e-3, wd=0.01)
                    return p, m, v, t, l
                fs = jax.jit(step, donate_argnums=(0, 1, 2, 3))
                st = [p, jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p), jnp.zeros((), jnp.float32)]
                *st2, l0 = fs(*st, x, y)
                st[:] = st2
                ref = float(d["ref_loss"])

                def call():
                    *s, l = fs(*st, x, y)
                    st[:] = s
                    return l
                return call, {"first_loss": float(l0), "ref_loss_f64": ref, "rel_err_loss": abs(float(l0) - ref) / abs(ref)}
            K.run_side(out, set_, row, "xla_cpu_jit_donate", build, C.jax_sync,
                       flags={**flags, "optimizer": "plain jax AdamW (torch semantics), state donated"})
        elif kind == "decode":
            ids = jax.device_put(d["ids"].astype(np.int32), cpu)
            pos = jax.device_put(d["pos"].astype(np.int32), cpu)
            kc = jax.device_put(d["kc"], cpu)
            vc = jax.device_put(d["vc"], cpu)

            def chk_of(f, d=d):
                lg, k2, _v2 = f(p, ids, pos, kc, vc)
                return {"rel_err_logits_vs_f64": J.rel_err(lg, d["ref_logits"]), "rel_err_kc": J.rel_err(k2, d["ref_kc"])}

            def build_fresh():
                f = jax.jit(lambda p, ids, pos, kc, vc: J.llama_dense_step(p, ids, pos, kc, vc, DEC_CFG))
                return (lambda: f(p, ids, pos, kc, vc)), chk_of(f)
            K.run_side(out, set_, row, "xla_cpu_jit", build_fresh, C.jax_sync, flags=flags)

            def build_donated():
                f = jax.jit(lambda p, ids, pos, kc, vc: J.llama_dense_step(p, ids, pos, kc, vc, DEC_CFG))
                chk = chk_of(f)
                fd = jax.jit(lambda p, ids, pos, kc, vc: J.llama_dense_step(p, ids, pos, kc, vc, DEC_CFG),
                             donate_argnums=(3, 4))
                st = [jnp.array(kc), jnp.array(vc)]

                def dcall():
                    lg, a, b = fd(p, ids, pos, st[0], st[1])
                    st[0], st[1] = a, b
                    return lg
                return dcall, chk
            K.run_side(out, set_, row, "xla_cpu_jit_donate_cache", build_donated, C.jax_sync,
                       flags={**flags, "donate": "caches carried (same position rewritten each call)"})


# ============================================================================= torch and truestar
def torch_model(kind, d):
    import torch
    import torch.nn as nn
    sd = {k[3:]: torch.from_numpy(np.array(d[k])) for k in d.files if k.startswith("w__")}
    if kind == "resnet":
        import torchvision
        m = torchvision.models.resnet18(weights=None)
    elif kind == "mlp_gelu":
        shapes = [sd[f"{i}.weight"].shape for i in (0, 2, 4) if f"{i}.weight" in sd]
        layers = []
        for n, (o, i_) in enumerate(shapes):
            layers.append(nn.Linear(i_, o))
            if n < len(shapes) - 1:
                layers.append(nn.GELU())
        m = nn.Sequential(*layers)
    elif kind == "mlp_relu":
        m = nn.Sequential(nn.Linear(784, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 10))
    else:
        raise ValueError(kind)
    m.load_state_dict(sd)
    return m.eval()


def rel(a, ref):
    a = np.asarray(a.detach().double().numpy() if hasattr(a, "detach") else a, dtype=np.float64)
    return float(np.abs(a - ref).max() / max(np.abs(ref).max(), 1e-300))


def ts_case_sides(out, row, case, fw, flags):
    """A ts row: bench_cpu.py builds the case (every arm), this child times its own framework's arms. An
    arm the case could not build (bench_cpu gives its reason as a string) is an error row: on a machine
    with a C++ compiler and Python.h every arm exists."""
    import bench_cpu as BCPU
    BCPU._fresh_compile()
    try:
        shape, arms, _refs = BCPU.CASES[case](False)
    except Exception as e:  # noqa: BLE001
        for _arm, side in TS_ARMS[fw]:
            out.row("ts", row, K.CLS, side, error=f"{type(e).__name__}: {e}", flags=flags)
        return
    for arm, side in TS_ARMS[fw]:
        f = arms.get(arm)
        if not callable(f):
            out.row("ts", row, K.CLS, side, error=f"bench_cpu.py could not build {arm!r}: {f}", flags=flags)
            continue
        K.run_side(out, "ts", row, side, lambda f=f: f, K.no_sync,
                   flags={**flags, "script": f"bench_cpu.py case {case}, arm {arm!r}", "shape": shape})


def run_torch(out, sets, rows):
    import torch
    torch.set_num_threads(THREADS)
    import bench_cpu as BCPU
    flags = {"threads": torch.get_num_threads(), "affinity": affinity(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
             "device": "cpu", "cxx": BCPU.cxx_compiler(), "python_h": BCPU.python_headers()}
    for set_, row, data, kind, case in rows_of(sets, rows):
        if set_ == "ts":
            ts_case_sides(out, row, case, "torch", flags)
            continue
        d = P.load(data)
        m = torch_model(kind, d)
        x = torch.from_numpy(np.array(d["x"]))

        def eager(m=m, x=x):
            with torch.no_grad():
                return m(x)
        K.run_side(out, set_, row, "eager", lambda eager=eager, d=d: (eager, {"rel_err_vs_f64": rel(eager(), d["ref"])}),
                   K.no_sync, flags=flags)
        for mode in ("default", "max-autotune"):
            def build(mode=mode, m=m, x=x, d=d):
                K.fresh_compile()
                cm = torch.compile(m, mode=mode)

                def f():
                    with torch.no_grad():
                        return cm(x)
                return f, {"rel_err_vs_f64": rel(f(), d["ref"])}
            K.run_side(out, set_, row, f"compile_{mode.replace('-', '_')}", build, K.no_sync,
                       flags={**flags, "torch.compile": mode, "backend": "inductor cpp"})


def run_truestar(out, sets, rows):
    import numba
    import torch
    torch.set_num_threads(THREADS)
    numba.set_num_threads(THREADS)
    from truestar import ir
    from truestar.compiler import compile_program
    flags = {"numba_threads": numba.get_num_threads(), "torch_threads": torch.get_num_threads(),
             "affinity": affinity(), "path": "ir.import_module(float64) + compile_program(prog, 'cpu', 'float32')"}
    for set_, row, data, kind, case in rows_of(sets, rows):
        if set_ == "ts":
            ts_case_sides(out, row, case, "truestar", flags)
            continue
        d = P.load(data)
        m = torch_model(kind, d)
        x = torch.from_numpy(np.array(d["x"]))

        def build(m=m, x=x, d=d):
            prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
            cp = compile_program(prog, "cpu", "float32")
            o = cp([x])[0]           # first call: compiled and checked against float64
            return (lambda: cp([x])), {"rel_err_vs_f64": rel(o, d["ref"])}
        K.run_side(out, set_, row, "truestar_cpu", build, K.no_sync, flags=flags)


def main():
    if C.orchestrating(sys.argv):     # the gate pass: prep, then every framework, one result file
        K.prep_before_children(PREP)
        sys.exit(C.orchestrate(os.path.abspath(__file__), K.with_all_sets(sys.argv[1:])))
    cpus = cpu_setup()
    a = K.child_args()
    out = C.Out(a.out, GROUP, a.framework)
    if a.framework != "jax":
        P.ensure(PREP)
    print("S7 child", a.framework, "affinity", cpus, "smoke", C.SMOKE, flush=True)
    {"jax": run_jax, "torch": run_torch, "truestar": run_truestar}[a.framework](out, a.set_list, a.rows)


if __name__ == "__main__":
    main()
