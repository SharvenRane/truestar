"""Scoring v2, group A1 (time to first result, seconds, lower is better) for all three frameworks in
one gate pass (ported from the research harness bench_v2/g_A1.py; the v2 scoring method).

    python scripts/bench_run.py --result A1.json -- scripts/bench_v2_a1.py --out A1.json     # gate pass
    python scripts/bench_v2_a1.py --framework truestar|torch|jax --sets ts,pt,jx --out F.jsonl [--rows substr]
    python scripts/bench_v2_a1.py --prep DIR      # the npz inputs of the JAX sides (torch venv, CPU)

Rows (SCORING_V2.md 2.3), for each workload of bench_compile_cold.py (mlp, encoder, resnet18 batch 2,
decode; float32):

* ts ``<workload> cold`` and ``<workload> warm``: Truestar and torch.compile through
  bench_compile_cold.py's own one process measurement (``--one``): every round a new process on a
  new, empty TRUESTAR_CACHE_DIR (Truestar) or empty TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR
  (torch.compile ``default`` and ``max-autotune``), then the warm process on the caches the cold one
  filled; the clock runs from compile_program / torch.compile to the synced first result. JAX ``jit``:
  a new process per value, the clock from jax.jit to the synced first result; cold on an empty
  persistent compilation cache (min compile time 0, every entry kept, the XLA per fusion autotune cache
  in it), warm a second process on the folder the cold one filled.
* pt ``<workload> package load``: a new process loads the framework's saved precompiled artifact and
  returns the first result (clock from the load call to the synced first result; a preparing process
  wrote the artifact and filled every cache first). torch: AOTInductor package, torch.compile
  aot_compile package, torch.compiler.precompile package, torch.compile on its filled caches; JAX:
  jit on a filled persistent cache, a jax.export artifact on a filled cache; Truestar: its serialized
  program (truestar.ir.serialize) compiled on a filled kernel cache, and import_module +
  compile_program on a filled cache.
* jx ``<workload> export load``: the same from a portable exported program: JAX export deserialize +
  first call; torch torch.export save/load + torch.compile; Truestar serialized IR program.

Baselines of the kind (benchspec REQUIRED["compile_time"]): every row carries the torch.compile
cold ``compile_default`` and ``compile_max_autotune`` sides and a warm cache side (``*warm_cache``).
The cold torch sides are one measurement per workload (the ts pairs) written to each row of that
workload; on a row whose quantity is another one (the warm cold pair on a cold row, the cold sides on a
warm or load row) they carry ``"info": true`` with the reason, so the scorer leaves them out of the
best of while --check sees every required class measured in the same pass.

Every timed child starts with the gate's per case preflight (bench_v2_common.gate_case, run in this
process right before the child), and the side keeps it with its raw rounds (one value per process).
Each measuring process checks its first result against the float64 eager reference of the official
model (the prep npz), or, for the bench_compile_cold.py children, records its output sha256 and its
max |diff| to eager.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
import benchspec as BS  # noqa: E402
import bench_compile_cold as BCC  # noqa: E402  (the v1 A1 gate script: its --one cold / warm processes)

GROUP = "A1"
WORKLOADS = BCC.WORKLOADS
DATA_ENV = "V2_A12_DATA"
NO_PARAMS_DONATE = {"decode": (5, 6)}   # jax arg positions of the KV caches (params first)
# bench_compile_cold.py torch.compile modes -> the side names (cold, warm)
TORCH_MODES = {"default": ("compile_default", "compile_default_warm_cache"),
               "max-autotune": ("compile_max_autotune", "compile_max_autotune_warm_cache")}
TF = {"matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}
TS_NOTE = "0.4 prebuilt kernel library not used: stale on torch 2.15 / Triton 3.9, not rebuilt"


def data_dir() -> str:
    """The prep folder (scripts/bench_v2_a12.py dump): V2_A12_DATA, else under the system temp dir."""
    return os.environ.get(DATA_ENV) or os.path.join(tempfile.gettempdir(), "truestar_v2_a12data")


def row_names(w):
    return {"cold": f"{w} cold", "warm": f"{w} warm", "pt": f"{w} package load", "jx": f"{w} export load"}


def _gate(label):
    """The gate's per case preflight, kept by the caller for one side (not left pending for Out.row)."""
    rec = C.gate_case(label)
    C._PENDING["preflight"] = None
    return rec

# ============================================================================ measuring children


def _ref(data, w):
    import numpy as np
    z = np.load(os.path.join(data, f"a1_{w}.npz"))
    return [z[f"ref/{i}"] for i in range(sum(1 for k in z.files if k.startswith("ref/")))]


def _err(outs, refs):
    import numpy as np
    errs = []
    for o, r in zip(outs, refs):
        o = np.asarray(o, dtype=np.float64)
        errs.append(float(np.abs(o - r).max() / max(1e-30, np.abs(r).max())))
    return max(errs) if errs else None


def _jax_setup(cache):
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    if cache:
        jax.config.update("jax_compilation_cache_dir", cache)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")
    return jax


def _jax_fn(data, w):
    """(fn(params, *inputs), params (numpy pytree), inputs (numpy, jax layout), donate argnums)."""
    import functools
    import numpy as np
    import bench_v2_a12_jax as J
    sd, ins, _, _ = J.load(os.path.join(data, f"a1_{w}.npz"))
    if w == "mlp":
        return J.mlp_a1, J.mlp_a1_params(sd), ins, ()
    if w == "encoder":
        return J.enc_layer, J.enc_params(sd), ins, ()
    if w == "resnet18":
        p, strides = J.resnet_params(sd, "seq")
        x = np.ascontiguousarray(ins[0].transpose(0, 2, 3, 1))       # NHWC, the layout XLA prefers
        return functools.partial(J.resnet18, strides=strides), p, [x], ()
    if w == "decode":
        x, cos, sin, pos, kc, vc = ins
        return J.decode, J.decode_params(sd), [x, cos, sin, pos.astype(np.int32), kc, vc], NO_PARAMS_DONATE[w]
    raise ValueError(w)


def _count(d):
    if not d or not os.path.isdir(d):
        return 0
    return sum(len(fs) for _, _, fs in os.walk(d))


def child_jax(c):
    t_proc0 = time.perf_counter()
    jax = _jax_setup(c.get("cache"))
    import numpy as np
    fn, params, ins, donate = _jax_fn(c["data"], c["w"])
    dev = jax.devices()[0]
    params = jax.device_put(params, dev)
    xs = [jax.device_put(a, dev) for a in ins]
    jax.block_until_ready((params, xs))
    kind = c["kind"]
    res = {"setup_s": time.perf_counter() - t_proc0}
    if kind == "jit":
        t1 = time.perf_counter()
        f = jax.jit(fn, donate_argnums=donate)
        out = f(params, *xs)
        jax.block_until_ready(out)
        t3 = time.perf_counter()
    elif kind in ("export_prep", "export_load"):
        from jax import export
        path = c["artifact"]
        if kind == "export_prep":
            spec = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), (params, *xs))
            exp = export.export(jax.jit(fn))(*spec)
            with open(path, "wb") as f:
                f.write(exp.serialize())
        t1 = time.perf_counter()
        with open(path, "rb") as f:
            exp = export.deserialize(bytearray(f.read()))
        out = exp.call(params, *xs)
        jax.block_until_ready(out)
        t3 = time.perf_counter()
    else:
        raise ValueError(kind)
    outs = list(out) if isinstance(out, (tuple, list)) else [out]
    res.update({"first_result_s": t3 - t1, "rel_err_vs_f64": _err([np.asarray(o) for o in outs], _ref(c["data"], c["w"])),
                "cache_files": _count(c.get("cache"))})
    return res


def _torch_setup():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch


def child_torch(c):
    """The torch package / export sides. aot_compile package: torch.compile of the module level step
    ``bench_v2_a12.a1_step(model, *xs)`` with the model's module tree passed as external data at save
    and at load (the 0.5 run compiled the bound forward and saved it without external data, so the
    pickler reached the module tree and refused it for encoder and resnet18)."""
    torch = _torch_setup()
    import bench_v2_a12 as M
    w, kind = c["w"], c["kind"]
    m, ins, _ = M.mine_a1(w)
    dev = torch.device("cuda")
    m = m.to(dev)
    xs = [t.to(dev) for t in ins]
    sync = torch.cuda.synchronize
    path = c.get("artifact")
    if kind == "aoti_prep":
        with torch.no_grad():
            ep = torch.export.export(m, tuple(xs))
            torch._inductor.aoti_compile_and_package(ep, package_path=path)
    if kind == "aotc_prep":
        with torch.no_grad():
            fn = torch.compile(M.a1_step, fullgraph=True).aot_compile(((m, *xs), {}))
            fn.save_compiled_function(path, external_data=M.module_table(m))
    if kind == "texport_prep":
        ep = torch.export.export(m, tuple(xs))
        torch.export.save(ep, path)
    if kind in ("precomp_prep", "precomp_load") and not hasattr(torch.compiler, "precompile"):
        raise RuntimeError(f"torch.compiler.precompile is not in torch {torch.__version__}")
    if kind == "precomp_prep":
        with torch.no_grad(), torch.compiler.precompile.capture(M.a1_step, artifact_path=path,
                                                                cache_path=path + ".cache") as cap:
            cap(m, *xs)
    sync()
    with torch.no_grad():
        t1 = time.perf_counter()
        if kind in ("aoti_prep", "aoti_load"):
            f = torch._inductor.aoti_load_package(path)
            out = f(*xs)
        elif kind in ("aotc_prep", "aotc_load"):
            with open(path, "rb") as fh:
                f = torch.compiler.load_compiled_function(fh, external_data=M.module_table(m))
            out = f(m, *xs)
        elif kind in ("compile_prep", "compile_load"):
            f = torch.compile(m)
            out = f(*xs)
        elif kind in ("precomp_prep", "precomp_load"):
            f = torch.compiler.precompile.load(path, path + ".cache")
            out = f(m, *xs)
        elif kind in ("texport_prep", "texport_load"):
            ep = torch.export.load(path)
            f = torch.compile(ep.module())
            out = f(*xs)
        else:
            raise ValueError(kind)
        sync()
        t3 = time.perf_counter()
    outs = list(out) if isinstance(out, (tuple, list)) else [out]
    res = {"first_result_s": t3 - t1,
           "rel_err_vs_f64": _err([o.detach().double().cpu().numpy() for o in outs], _ref(c["data"], w))}
    try:
        from torch._dynamo.utils import counters
        res["fx_graph_cache_hit"] = counters["inductor"].get("fxgraph_cache_hit", 0)
        res["fx_graph_cache_miss"] = counters["inductor"].get("fxgraph_cache_miss", 0)
    except Exception:  # noqa: BLE001
        pass
    return res


def child_truestar(c):
    torch = _torch_setup()
    import bench_v2_a12 as M
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.ir import serialize
    w, kind, path = c["w"], c["kind"], c["artifact"]
    m, ins, upd = M.mine_a1(w)
    if kind == "ts_prep":
        serialize.save(ir.import_module(m, ins, name=w), path)
    xs = [t.to("cuda") for t in ins]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    if kind == "ts_mod_load":
        prog = ir.import_module(m, ins, name=w)
    else:
        prog = serialize.load(path).program
    cp = compile_program(prog, "cuda", "float32")
    outs = cp(xs, update=upd)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    return {"first_result_s": t3 - t1,
            "rel_err_vs_f64": _err([o.detach().double().cpu().numpy() for o in outs[:1]], _ref(c["data"], w)[:1])}


def child_main(spec):
    c = json.loads(spec)
    res = {"jax": child_jax, "torch": child_torch, "truestar": child_truestar}[c["fw"]](c)
    res["libs"] = C.loaded_libs()      # the CUDA math libraries this measuring process mapped
    with open(c["result"], "w") as f:
        json.dump(res, f)

# ============================================================================ per framework pass


def _tail(p):
    t = ((p.stderr or "") + (p.stdout or "")).strip()
    return t.splitlines()[-1][:600] if t else f"exit status {p.returncode}"


def run_proc(cmd, env, what):
    """One measuring process (bench_compile_cold.py's own runner: the lock turn on the reference PC,
    the time of the last exit for the end of run drain). A refused child refuses the whole pass."""
    p = BCC._run(cmd, env)
    BS.check_child(p.returncode, what)
    if p.returncode:
        print(f"CHILD FAIL {what}:\n{(p.stderr or '')[-3000:]}", file=sys.stderr, flush=True)
        raise RuntimeError(f"{what}: {_tail(p)}")
    return p


def run_child(c, env_extra, work, label):
    """A measuring child of this script (``--child``); returns its result dict."""
    d = tempfile.mkdtemp(prefix="a1res_", dir=work)
    c = dict(c, result=os.path.join(d, "r.json"))
    try:
        run_proc([sys.executable, os.path.abspath(__file__), "--child", json.dumps(c)],
                 dict(os.environ, **env_extra), label)
        with open(c["result"], encoding="utf-8") as f:
            r = json.load(f)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print(f"{c['fw']} {c['w']} {c['kind']}: first result {r['first_result_s']:.3f} s  err {r.get('rel_err_vs_f64')}",
          flush=True)
    return r


def _libs(vals):
    """Union of the libraries the measuring children mapped, and the LD_LIBRARY_PATH values they saw."""
    mapped, ld = set(), set()
    for v in vals:
        lb = v.get("libs") or {}
        mapped.update(lb.get("mapped") or [])
        ld.add(str(lb.get("LD_LIBRARY_PATH")))
    return {"LD_LIBRARY_PATH": sorted(ld), "mapped": sorted(mapped)}


def emit(out, set_, row, side, vals, pre, flags, notes="", check=None, info=None):
    """One side: raw = the first result seconds of each measuring process, with its first preflight."""
    extra = {"preflight": pre} if pre is not None else {}
    if info:
        extra.update(info=True, info_reason=info)
    return out.row(set_, row, "default", side, ms=statistics.median(v["first_result_s"] for v in vals),
                   rounds=[v["first_result_s"] for v in vals], inner=1, unit="s", check=check, flags=flags,
                   notes=notes, child_libs=_libs(vals), **extra)


def emit_error(out, set_, row, side, err, flags, info=None):
    extra = {"info": True, "info_reason": info} if info else {}
    return out.row(set_, row, "default", side, error=f"{type(err).__name__}: {err}", unit="s", flags=flags, **extra)


def measured_side(out, fw, set_, row, side, flags, prep, load, rounds, work, notes=""):
    """prep: (child spec, env) run once (writes the artifact, fills the caches); load: ``rounds`` fresh
    measuring processes, each right after its own gate preflight. A failure is the side's error row."""
    try:
        if prep is not None:
            run_child(dict(prep[0], fw=fw), prep[1], work, f"{fw} {row} {side} prep")
        vals, pre = [], None
        for r in range(rounds):
            p = _gate(f"{row} {fw} {side} round {r}")
            pre = pre or p
            vals.append(run_child(dict(load[0], fw=fw), load[1], work, f"{fw} {row} {side} round {r}"))
        check = {"rel_err_vs_f64_max": max((v.get("rel_err_vs_f64") or 0.0) for v in vals)}
        return emit(out, set_, row, side, vals, pre, flags, notes, check)
    except Exception as e:  # noqa: BLE001 (a gate refusal is a SystemExit and passes)
        print(traceback.format_exc()[-2000:], file=sys.stderr, flush=True)
        return emit_error(out, set_, row, side, e, flags)


def bcc_pairs(w, arms, rounds, work):
    """bench_compile_cold.py's cold and warm processes: every round each arm runs in a new, empty cache
    folder (cold), then a new process on the caches it filled (warm), arms in a shuffled order per round
    as that script does. arms: [(name, torch.compile mode or None for Truestar)]. Returns {name: {"cold":
    [res], "warm": [res], "pre": {phase: first preflight}, "error": exception or None}}."""
    got = {n: {"cold": [], "warm": [], "pre": {}, "error": None} for n, _ in arms}
    for r in range(rounds):
        order = list(arms)
        random.Random(r).shuffle(order)
        for name, mode in order:
            st = got[name]
            if st["error"] is not None:
                continue
            d = tempfile.mkdtemp(prefix=f"a1cold_{w}_", dir=work)
            env = dict(os.environ, TRUESTAR_CACHE_DIR=d)
            env.pop("TRITON_CACHE_DIR", None)
            if mode is not None:      # inductor's own caches, empty and private to this arm and round
                env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(d, "inductor")
                env["TRITON_CACHE_DIR"] = os.path.join(d, "triton")
                env.pop("TORCHINDUCTOR_FORCE_DISABLE_CACHES", None)
            try:
                for ph in ("cold", "warm"):          # warm: a new process on the caches the cold one filled
                    res_path = os.path.join(d, f"_{ph}.json")
                    cmd = [sys.executable, BCC.__file__, "--one", w, "--device", "cuda", "--dtype", "float32",
                           "--out", res_path]
                    if mode is not None:
                        cmd += ["--torch-mode", mode]
                    pre = _gate(f"{w} {name} {ph} round {r}")
                    st["pre"].setdefault(ph, pre)
                    run_proc(cmd, env, f"bench_compile_cold.py --one {w} {name} {ph}")
                    with open(res_path, encoding="utf-8") as f:
                        res = json.load(f)
                    st[ph].append(res)
                    print(f"{w} {name} {ph} round {r}: first result {res['first_result_s']:.3f} s "
                          f"sha {str(res.get('out_sha256'))[:12]}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(traceback.format_exc()[-2000:], file=sys.stderr, flush=True)
                st["error"] = e
            finally:
                shutil.rmtree(d, ignore_errors=True)
    return got


def _bcc_check(vals):
    shas = sorted({str(v.get("out_sha256")) for v in vals})
    chk = {"out_sha256": shas, "bitwise_stable": len(shas) == 1}
    diffs = [v["max_abs_diff_vs_eager"] for v in vals if isinstance(v.get("max_abs_diff_vs_eager"), (int, float))]
    if diffs:
        chk["max_abs_diff_vs_eager_max"] = max(diffs)
    return chk


def _bcc_side(out, set_, row, side, st, ph, flags, notes, info=None):
    if st["error"] is not None and len(st[ph]) < C.ROUNDS:
        return emit_error(out, set_, row, side, st["error"], flags, info)
    return emit(out, set_, row, side, st[ph], st["pre"].get(ph), flags, notes, _bcc_check(st[ph]), info)


BCC_NOTE = ("bench_compile_cold.py --one: a new process per value; cold on new, empty caches; warm a second "
            "process on the caches the cold one filled; clock from the compile call to the synced first result")


def torch_compile_sides(out, w, want_rows, rounds, work):
    """The cold and warm torch.compile sides of a workload (default, max-autotune), one measurement
    written to every selected row of the workload (benchspec REQUIRED["compile_time"])."""
    got = bcc_pairs(w, [(f"torch_{m}", m) for m in TORCH_MODES], rounds, work)
    names = row_names(w)
    for mode, (cold_side, warm_side) in TORCH_MODES.items():
        st = got[f"torch_{mode}"]
        flags = {"torch_compile_mode": mode, "script": "bench_compile_cold.py --one --torch-mode",
                 "precision_note": "the bench_compile_cold.py child keeps its own flags, as the v1 A1 rows"}
        for key, set_ in (("cold", "ts"), ("warm", "ts"), ("pt", "pt"), ("jx", "jx")):
            row = names[key]
            if row not in want_rows:
                continue
            if key == "cold":
                _bcc_side(out, set_, row, cold_side, st, "cold", flags, BCC_NOTE)
                _bcc_side(out, set_, row, warm_side, st, "warm", flags, BCC_NOTE,
                          info="warm cache baseline of the compile_time kind; this row times a cold start")
            elif key == "warm":
                _bcc_side(out, set_, row, warm_side, st, "warm", flags, BCC_NOTE)
                _bcc_side(out, set_, row, cold_side, st, "cold", flags, BCC_NOTE,
                          info="cold torch.compile baseline of the compile_time kind; this row times a warm cache")
            else:
                _bcc_side(out, set_, row, cold_side, st, "cold", flags, BCC_NOTE,
                          info="cold torch.compile baseline of the compile_time kind; this row loads a saved "
                               "artifact on filled caches")


def truestar_ts_sides(out, w, want_rows, rounds, work):
    got = bcc_pairs(w, [("truestar", None)], rounds, work)["truestar"]
    names = row_names(w)
    flags = dict(TF, script="bench_compile_cold.py --one", note=TS_NOTE)
    for key, side in (("cold", "cold"), ("warm", "warm_cache")):
        if names[key] in want_rows:
            _bcc_side(out, "ts", names[key], side, got, key, flags, BCC_NOTE)


def jax_ts_sides(out, w, want_rows, rounds, work, data, jflags):
    names = row_names(w)
    runs, pre, err = {"cold": [], "warm": []}, {}, None
    for r in range(rounds):
        d = tempfile.mkdtemp(prefix=f"a1jax_{w}_", dir=work)
        try:
            for ph in ("cold", "warm"):
                p = _gate(f"{w} jax jit {ph} round {r}")
                pre.setdefault(ph, p)
                runs[ph].append(run_child({"fw": "jax", "w": w, "kind": "jit", "cache": d, "data": data}, {}, work,
                                          f"jax {w} jit {ph} round {r}"))
        except Exception as e:  # noqa: BLE001
            print(traceback.format_exc()[-2000:], file=sys.stderr, flush=True)
            err = e
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if err is not None:
            break
    for ph in ("cold", "warm"):
        if names[ph] not in want_rows:
            continue
        fl = dict(jflags, donate_argnums=list(NO_PARAMS_DONATE.get(w, ())))
        if err is not None and len(runs[ph]) < rounds:
            emit_error(out, "ts", names[ph], "jit", err, fl)
            continue
        emit(out, "ts", names[ph], "jit", runs[ph], pre.get(ph), fl,
             f"a new process per value; {'empty' if ph == 'cold' else 'filled'} persistent compilation cache; "
             "clock from jax.jit to the synced first result (inputs and params on the device before)",
             {"rel_err_vs_f64_max": max((v.get("rel_err_vs_f64") or 0.0) for v in runs[ph])})


def load_sides(out, fw, w, set_, row, rounds, work, data, jflags):
    """The pt package load / jx export load sides of one framework."""
    d = tempfile.mkdtemp(prefix=f"a1{fw}_{set_}_{w}_", dir=work)
    base = {"w": w, "data": data}
    try:
        if fw == "jax":
            sides = []
            if set_ == "pt":
                c1 = os.path.join(d, "c1")
                sides.append(("jit_warm_cache", dict(base, kind="jit", cache=c1), dict(base, kind="jit", cache=c1)))
            art, c2 = os.path.join(d, "exp.bin"), os.path.join(d, "c2")
            sides.append(("export_warm_cache", dict(base, kind="export_prep", cache=c2, artifact=art),
                          dict(base, kind="export_load", cache=c2, artifact=art)))
            for side, prep, load in sides:
                measured_side(out, fw, set_, row, side, jflags, (prep, {}), (load, {}), rounds, work)
        elif fw == "torch":
            if set_ == "pt":
                sides = [("aoti_package", "aoti_prep", "aoti_load", "pkg.pt2"),
                         ("aot_compile_package", "aotc_prep", "aotc_load", "aotc.bin"),
                         ("compile_warm_cache", "compile_prep", "compile_load", None),
                         ("precompile_package", "precomp_prep", "precomp_load", "pre.py")]
            else:
                sides = [("export_compile_warm_cache", "texport_prep", "texport_load", "ep.pt2")]
            for side, pk, lk, an in sides:
                art = os.path.join(d, an) if an else None
                env = {"TORCHINDUCTOR_CACHE_DIR": os.path.join(d, "inductor_" + side),
                       "TRITON_CACHE_DIR": os.path.join(d, "triton_" + side)}
                note = ("aot_compile of the module level step (model as an argument), the module tree passed as "
                        "external_data at save and load" if side == "aot_compile_package" else "")
                measured_side(out, fw, set_, row, side, dict(TF, torch_compile_mode="default"),
                              (dict(base, kind=pk, artifact=art), env), (dict(base, kind=lk, artifact=art), env),
                              rounds, work, note)
        else:
            art = os.path.join(d, "prog.tsir")
            env = {"TRUESTAR_CACHE_DIR": os.path.join(d, "tscache")}
            measured_side(out, fw, set_, row, "serialized_warm_cache", dict(TF, note=TS_NOTE),
                          (dict(base, kind="ts_prep", artifact=art), env), (dict(base, kind="ts_load", artifact=art), env),
                          rounds, work)
            if set_ == "pt":   # the official warm start: import_module + compile_program on a filled cache
                measured_side(out, fw, set_, row, "module_warm_cache", dict(TF, note=TS_NOTE), None,
                              (dict(base, kind="ts_mod_load", artifact=art), env), rounds, work)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_framework(a):
    fw = a.framework
    out = C.Out(a.out, GROUP, fw)
    sets = a.sets.split(",")
    rounds = C.ROUNDS
    data = data_dir()
    if fw != "jax":
        import bench_v2_a12 as M      # the torch venv: write the prep when it is missing
        M.ensure_prep(data)
    elif not os.path.exists(os.path.join(data, "MANIFEST.json")):
        raise SystemExit(f"no A1/A2 prep in {data}: run scripts/bench_v2_a1.py --prep {data} in the torch venv "
                         "(the gate pass does it)")
    work = tempfile.mkdtemp(prefix="v2a1_")
    jflags = {"jax_default_matmul_precision": "highest", "persistent_cache": "min_compile_time 0, min_entry_size -1, "
              "xla caches xla_gpu_per_fusion_autotune_cache_dir", "XLA_FLAGS": os.environ.get("XLA_FLAGS", "")}
    try:
        for w in WORKLOADS:
            names = row_names(w)
            want = {names[k] for k, s in (("cold", "ts"), ("warm", "ts"), ("pt", "pt"), ("jx", "jx"))
                    if s in sets and (not a.rows or a.rows in names[k])}
            if not want:
                continue
            if fw == "torch":
                torch_compile_sides(out, w, want, rounds, work)
            elif fw == "truestar" and want & {names["cold"], names["warm"]}:
                truestar_ts_sides(out, w, want, rounds, work)
            elif fw == "jax" and want & {names["cold"], names["warm"]}:
                jax_ts_sides(out, w, want, rounds, work, data, jflags)
            for key in ("pt", "jx"):
                if names[key] in want:
                    load_sides(out, fw, w, key, names[key], rounds, work, data, jflags)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if os.environ.get(BS.GATE_ENV) == "1" and BCC._LAST_EXIT[0] is not None:   # the harness checks the end
        d = BCC.drain_own_children(BCC._LAST_EXIT[0])
        print(f"own GPU load drained {d['waited_s']:.1f} s after the last child (utilization {d['util_pct']}%)",
              flush=True)


def gate_argv(argv):
    """The gate pass runs every set unless --sets says otherwise."""
    argv = list(argv)
    if not any(x == "--sets" or x.startswith("--sets=") for x in argv):
        argv += ["--sets", "ts,pt,jx"]
    return argv


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child_main(sys.argv[2])
        return
    if len(sys.argv) > 2 and sys.argv[1] == "--prep":
        import bench_v2_a12 as M
        M.ensure_prep(sys.argv[2])
        return
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file
        import bench_v2_a12 as M      # the prep the JAX child reads, written once before the children
        M.ensure_prep(data_dir())
        sys.exit(C.orchestrate(os.path.abspath(__file__), gate_argv(sys.argv[1:])))
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=["torch", "jax", "truestar"], required=True)
    ap.add_argument("--sets", default="ts,pt,jx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="")
    run_framework(ap.parse_args())


if __name__ == "__main__":
    main()
