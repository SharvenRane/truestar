"""Scoring v2, group A2 (peak device memory of one step, MiB, lower is better) for all three frameworks
in one gate pass (ported from the research harness bench_v2/g_A2.py; the v2 scoring method).

    python scripts/bench_run.py --result A2.json -- scripts/bench_v2_a2.py --out A2.json     # gate pass
    python scripts/bench_v2_a2.py --framework truestar|torch|jax --sets ts,pt,jx --out F.jsonl [--rows substr]
    python scripts/bench_v2_a2.py --prep DIR      # the npz inputs of the JAX sides (torch venv, CPU)

How peak is counted (as bench_memory.py counts it): bytes allocated at the highest point of the call
above what was allocated just before it (params, optimizer state and inputs already on the device),
outputs included.

* ts rows (the 17 rows of the A2 spec, benchspec MEMORY_EXPECTED_ROWS), labels ``<part> <case>
  B<batch>`` plus `` <budget>`` on the recompute part: the Truestar sides and the PyTorch baselines
  are bench_memory.py's own parts (part_plan, part_donate, part_recompute) run in the Truestar child,
  one process, the sides of a round in a shuffled order, the per part preflight of that script; each
  side is written as its own line (framework truestar for its truestar_* sides, torch for its eager*
  sides). JAX sides: ``jit`` (and ``jit_donate``, ``jit_checkpoint``), one fresh process per value
  (``peak_bytes_in_use`` cannot be reset), XLA_PYTHON_CLIENT_PREALLOCATE=false, the executable
  loaded from a private persistent cache a preparing process filled (no autotuning allocations in the
  measured process), peak_bytes_in_use minus bytes_in_use before the step.
* pt rows ``llama d512 L8 S512 B{4,8,16} adamw fp32`` and jx rows ``llama d512 L8 S1024 B{4,8,16} sgdm
  fp32`` (one training step: forward, next token cross entropy, backward, optimizer update): torch
  ``eager`` (no checkpoint, fused optimizer), ``eager_optim_in_backward`` (the optimizer step of each
  parameter run from its register_post_accumulate_grad_hook, which frees that gradient at once),
  ``eager_ckpt`` and ``compile_ckpt`` (torch.utils.checkpoint per block, eager and torch.compile);
  Truestar ``donate``, ``donate_nomonitor``, ``recompute_min_donate_nomonitor``; JAX
  ``jit_remat_donate``, ``jit_donate``.

The memory scheme of benchspec (SIDES per_row_kind, _memory_rows, _memory_reasons): every row also gets
one memory record (written by the gate pass after the children, memory_records()) with ``row_kind``
(plan rows infer, the donate row train_step, the recompute rows train with no budget and recompute
with one, the Llama rows train_step), part, case, batch, budget and ``raw`` {framework@side: [MiB per
round]}, plus the row facts bench_memory.py records (budget_peak_mib, a TS420 refusal, bitwise
checks). --check rates each record by the baselines its row kind requires (MEMORY_ROW_KINDS), the
same rules as bench_memory.py's rows.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
import benchspec as BS  # noqa: E402

GROUP = "A2"
DATA_ENV = "V2_A12_DATA"
MiB = 2 ** 20
PLAN = [("MLP 1024-2048x2-1000", "mlp", (1024,), [1, 64, 256]),
        ("TransformerEncoderLayer d256 seq128", "transformerencoderlayer", (128, 256), [1, 8, 64]),
        ("resnet18 224px", "resnet18", (3, 224, 224), [1, 16, 64]),
        ("causal attention d256 h8 seq512", "causal", (512, 256), [1, 8, 32])]
DONATE_CASE = "MLP 1024-4096-1024 SGD momentum B64"
LM_CASE = "LM 6 layers d256 B16 seq128"
BUDGETS = ("none", "75% of the peak", "50% of the peak", "35% of the peak")
LLAMA = [  # (set, label, batch, seq, optimizer): the same list as bench_v2_a12.A2_LLAMA_ROWS
    *[("pt", f"llama d512 L8 S512 B{b} adamw fp32", b, 512, "adamw") for b in (4, 8, 16)],
    *[("jx", f"llama d512 L8 S1024 B{b} sgdm fp32", b, 1024, "sgdm") for b in (4, 8, 16)]]
# bench_memory.py row facts kept in the memory record (benchspec reads budget_peak_mib, refused and the
# bitwise checks; the rest is information)
FACTS = ("budget_peak_mib", "refused", "bitwise_equal", "gradients_bitwise_equal_to_no_recompute", "planned_mib",
         "recompute_min", "recomputed", "compile_seconds", "split_rows", "optim_in_backward_bitwise_equal_to_eager",
         "params_and_state_mib")


def data_dir() -> str:
    """The prep folder (scripts/bench_v2_a12.py dump): V2_A12_DATA, else under the system temp dir."""
    return os.environ.get(DATA_ENV) or os.path.join(tempfile.gettempdir(), "truestar_v2_a12data")


def label(part, case, batch, budget=None):
    return f"{part} {case} B{batch}" + (f" {budget}" if budget else "")


def ts_rows():
    """[(label, spec)] of the 17 rows of the A2 spec; spec drives the JAX child and names the memory key."""
    rows = []
    for case, tag, shape, batches in PLAN:
        for b in batches:
            rows.append((label("plan", case, b), {"part": "plan", "case": case, "tag": tag, "shape": list(shape),
                                                  "b": b, "kind": "infer"}))
    rows.append((label("donate", DONATE_CASE, 64), {"part": "donate", "case": DONATE_CASE, "b": 64, "kind": "train_step"}))
    for bud in BUDGETS:
        rows.append((label("recompute", LM_CASE, 16, bud), {"part": "recompute", "case": LM_CASE, "b": 16, "budget": bud,
                                                            "kind": "train" if bud == "none" else "recompute"}))
    return rows


def llama_memory(b, seq, opt):
    return {"part": "llama", "case": f"llama d512 L8 S{seq} {opt} fp32", "batch": b, "budget": None,
            "kind": "train_step"}


def _mem(spec):
    """The ``memory`` field of a side line (no ``row_kind`` key: only the memory record carries it)."""
    return {"part": spec["part"], "case": spec["case"], "batch": spec.get("b", spec.get("batch")),
            "budget": spec.get("budget"), "kind": spec["kind"]}

# ============================================================================ memory records


def memory_records(lines):
    """One memory record per v2 row from its side lines (benchspec _memory_rows / _memory_reasons):
    raw {framework@side: rounds} of the sides with samples, ms_raw where a side timed its step, and the
    row facts the side lines carry. Side lines with an error or without samples add no raw entry (the
    error stays on the side line, where --check names it)."""
    recs = {}
    for ln in lines:
        mem = ln.get("memory") if isinstance(ln, dict) else None
        if not isinstance(mem, dict) or "row_kind" in ln:
            continue
        key = (ln.get("group"), ln.get("set"), ln.get("row"), ln.get("class"))
        r = recs.get(key)
        if r is None:
            r = recs[key] = {"group": ln.get("group"), "set": ln.get("set"), "row": ln.get("row"),
                             "class": ln.get("class"), "memory_record": True, "part": mem.get("part"),
                             "case": mem.get("case"), "batch": mem.get("batch"), "row_kind": mem.get("kind"),
                             "unit": "MiB", "raw": {}}
            if mem.get("budget"):
                r["budget"] = mem["budget"]
        side = f"{ln.get('framework')}@{ln.get('side')}"
        raw = ln.get("raw")
        if isinstance(raw, list) and raw and not ln.get("error"):
            r["raw"][side] = list(raw)
            if isinstance(mem.get("ms_per_step"), list) and mem["ms_per_step"]:
                r.setdefault("ms_raw", {})[side] = list(mem["ms_per_step"])
        for k, v in (mem.get("facts") or {}).items():
            if k not in FACTS:
                continue
            if isinstance(v, dict) and isinstance(r.get(k), dict):
                r[k].update(v)
            else:
                r[k] = v
    return list(recs.values())


def append_memory_records(path):
    """The gate pass, after the children: the memory records of every row, appended to ``path``."""
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(s) for s in f if s.strip()]
    recs = memory_records(lines)
    with open(path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    return len(recs)

# ============================================================================ JAX child


def _jax_setup(cache):
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_compilation_cache_dir", cache)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    return jax


def _relerr(a, r):
    import numpy as np
    a, r = np.asarray(a, np.float64), np.asarray(r, np.float64)
    return float(np.abs(a - r).max() / max(1e-30, np.abs(r).max()))


def _jax_case(spec, side, data):
    """(fn, donate_argnums, make_args(batch) -> numpy args, check() -> dict)."""
    import functools
    import numpy as np
    import jax
    import jax.numpy as jnp
    import bench_v2_a12_jax as J
    rng = np.random.default_rng(1234)
    part = spec["part"]
    if part == "plan":
        tag = spec["tag"]
        sd, ins, ref, _ = J.load(os.path.join(data, f"a2_plan_{tag}.npz"))
        if tag == "mlp":
            fn, p = J.mlp_plan, J.mlp_plan_params(sd)
        elif tag == "transformerencoderlayer":
            fn, p = J.enc_layer, J.enc_params(sd)
        elif tag == "resnet18":
            p, strides = J.resnet_params(sd, "tv")
            fn = functools.partial(J.resnet18, strides=strides)
        else:
            fn, p = J.attn_block, J.attn_params(sd)
        nhwc = tag == "resnet18"

        def lay(x):
            return np.ascontiguousarray(x.transpose(0, 2, 3, 1)) if nhwc else x

        def make(b):
            return [p, lay(rng.standard_normal((b, *spec["shape"]), dtype=np.float32))]

        def check():
            return {"rel_err_vs_f64": _relerr(jax.jit(fn)(p, lay(ins[0])), ref["0"])}
        return fn, (), make, check
    if part == "donate":
        sd, ins, ref, _ = J.load(os.path.join(data, "a2_donate.npz"))
        p = [(J.T(sd["0.weight"]), sd["0.bias"]), (J.T(sd["2.weight"]), sd["2.bias"])]

        def loss(p, x, y):
            return ((J.lin(jnp.tanh(J.lin(x, *p[0])), *p[1]) - y) ** 2).mean()

        def step(p, buf, x, y):
            l, g = jax.value_and_grad(loss)(p, x, y)
            p, buf = J.sgdm_update(p, g, buf)
            return p, buf, l
        donate = (0, 1) if side == "jit_donate" else ()

        def make(b):
            buf = jax.tree.map(np.zeros_like, p)
            return [p, buf, rng.standard_normal((b, 1024), dtype=np.float32),
                    rng.standard_normal((b, 1024), dtype=np.float32)]

        def check():
            f = jax.jit(step)
            q, buf = p, jax.tree.map(np.zeros_like, p)
            for _ in range(2):
                q, buf, _ = f(q, buf, ins[0], ins[1])
            e = max(_relerr(q[0][0], ref["0.weight"].T), _relerr(q[1][0], ref["2.weight"].T),
                    _relerr(q[0][1], ref["0.bias"]), _relerr(q[1][1], ref["2.bias"]))
            return {"params_after_2_steps_rel_err_vs_f64": e}
        return step, donate, make, check
    if part == "recompute":
        sd, ins, ref, grads = J.load(os.path.join(data, "a2_lm.npz"))
        p = J.lm_params(sd)
        remat = side == "jit_checkpoint"
        gfn = jax.grad(functools.partial(J.lm_loss, remat=remat))

        def make(b):
            return [p, rng.standard_normal((b, 128, 256), dtype=np.float32),
                    rng.integers(0, 512, (b, 128)).astype(np.int32)]

        def check():
            g = jax.jit(gfn)(p, ins[0], ins[1].astype(np.int32))
            l = jax.jit(functools.partial(J.lm_loss, remat=remat))(p, ins[0], ins[1].astype(np.int32))
            return {"loss_rel_err_vs_f64": _relerr(l, ref["loss"]),
                    "grad_head_w_rel_err": _relerr(g["head"][0], grads["head.weight"].T),
                    "grad_l0_qkv_rel_err": _relerr(g["layers"][0]["qkv"][0],
                                                   grads["layers.0.self_attn.in_proj_weight"].T)}
        return gfn, (), make, check
    if part == "llama":
        seq, opt = spec["seq"], spec["opt"]
        sd, ins, ref, _ = J.load(os.path.join(data, f"a2_llama_s{seq}.npz"))
        p = J.llama_params(sd)
        cos, sin = J.rope_tables(seq, J.LL["hd"])
        lf = functools.partial(J.llama_loss, remat=side.startswith("jit_remat"))

        def step(p, st, tokens, cos, sin):
            l, g = jax.value_and_grad(lf)(p, tokens, cos, sin)
            if opt == "adamw":
                p, st = J.adamw_update(p, g, st)
            else:
                p, st = J.sgdm_update(p, g, st)
            return p, st, l
        donate = (0, 1) if side.endswith("donate") else ()

        def state():
            z = jax.tree.map(np.zeros_like, p)
            return (z, jax.tree.map(np.zeros_like, p), np.zeros((), np.int32)) if opt == "adamw" else z

        def make(b):
            return [p, state(), rng.integers(0, J.LL["vocab"], (b, seq)).astype(np.int32), cos, sin]

        def check():
            return {"loss_rel_err_vs_f64": _relerr(jax.jit(lf)(p, ins[0].astype(np.int32), cos, sin), ref["loss"])}
        return step, donate, make, check
    raise ValueError(part)


def child_jax(c):
    jax = _jax_setup(c["cache"])
    import numpy as np
    fn, donate, make, check = _jax_case(c["spec"], c["side"], c["data"])
    res = {}
    args = make(c["spec"]["b"])
    specs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(np.shape(a), np.asarray(a).dtype), args)
    t = time.perf_counter()
    compiled = jax.jit(fn, donate_argnums=donate).lower(*specs).compile()
    res["compile_s"] = time.perf_counter() - t
    try:
        ma = compiled.memory_analysis()
        res["xla_memory_analysis_mib"] = {k: getattr(ma, k) / MiB for k in (
            "temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes")}
    except Exception as e:  # noqa: BLE001
        res["xla_memory_analysis_mib"] = repr(e)
    if c["kind"] == "prep":
        res["check"] = check()
        res["peak_mib"] = None
        return res
    dev = jax.devices()[0]
    dargs = jax.device_put(args, dev)
    jax.block_until_ready(dargs)
    st = dev.memory_stats()
    base, before = st["bytes_in_use"], st["peak_bytes_in_use"]
    out = compiled(*dargs)
    jax.block_until_ready(out)
    st = dev.memory_stats()
    peak = st["peak_bytes_in_use"]
    res.update({"peak_mib": (peak - base) / MiB, "base_mib": base / MiB, "peak_before_mib": before / MiB,
                "masked": bool(peak == before and before > base), "after_mib": (st["bytes_in_use"] - base) / MiB})
    return res


def run_jax_child(c, work):
    d = tempfile.mkdtemp(prefix="a2res_", dir=work)
    c = dict(c, result=os.path.join(d, "r.json"))
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", json.dumps(c)],
                           env=env, capture_output=True, text=True, timeout=1800)
        BS.check_child(p.returncode, f"jax {c['side']} {c['kind']}")
        if p.returncode != 0 or not os.path.exists(c["result"]):
            tail = (p.stderr or "").strip()
            print(f"CHILD FAIL {c['side']} {c['spec']}: {tail[-3000:]}", file=sys.stderr, flush=True)
            raise RuntimeError(tail.splitlines()[-1][:600] if tail else f"exit status {p.returncode}")
        with open(c["result"], encoding="utf-8") as f:
            r = json.load(f)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print(f"jax {c['spec'].get('part')} B{c['spec'].get('b')} {c['side']} {c['kind']}: peak {r.get('peak_mib')} MiB "
          f"{r.get('check', '')} masked {r.get('masked')}", flush=True)
    return r


def jax_rows(out, rows, flags, data):
    """rows: [(set, [(label, memory)], spec, [sides])]; per side one prep process and ROUNDS measuring
    processes, each right after its own gate preflight; one measurement may serve several labels (the
    recompute rows: JAX takes no budget)."""
    for set_, labels, spec, sides in rows:
        for side in sides:
            work = tempfile.mkdtemp(prefix="a2jax_")
            cache = os.path.join(work, "cache")
            try:
                prep = run_jax_child({"spec": spec, "side": side, "kind": "prep", "cache": cache, "data": data}, work)
                vals, pre = [], None
                for r in range(C.ROUNDS):
                    p = C.gate_case(f"{labels[0][0]} jax {side} round {r}")
                    C._PENDING["preflight"] = None
                    pre = pre or p
                    vals.append(run_jax_child({"spec": spec, "side": side, "kind": "mem", "cache": cache,
                                               "data": data}, work))
                libs = {"LD_LIBRARY_PATH": sorted({str((v.get("libs") or {}).get("LD_LIBRARY_PATH")) for v in vals}),
                        "mapped": sorted({m for v in vals for m in (v.get("libs") or {}).get("mapped", [])})}
                notes = {"base_mib": vals[0]["base_mib"], "peak_before_mib": vals[0]["peak_before_mib"],
                         "any_masked": any(v["masked"] for v in vals), "compile_s_from_cache": vals[0]["compile_s"],
                         "xla_memory_analysis_mib": vals[0].get("xla_memory_analysis_mib")}
                for lab, mem in labels:
                    out.row(set_, lab, "default", side, ms=statistics.median(v["peak_mib"] for v in vals),
                            rounds=[v["peak_mib"] for v in vals], inner=1, unit="MiB", check=prep.get("check"),
                            flags=flags, child_libs=libs, notes=notes, memory=mem,
                            **({"preflight": pre} if pre is not None else {}))
            except Exception as e:  # noqa: BLE001 (a gate refusal is a SystemExit and passes)
                print(traceback.format_exc()[-2000:], file=sys.stderr, flush=True)
                for lab, mem in labels:
                    out.row(set_, lab, "default", side, error=f"{type(e).__name__}: {e}", unit="MiB", flags=flags,
                            memory=mem)
            finally:
                shutil.rmtree(work, ignore_errors=True)


def run_jax(out, sets, want, data):
    flags = {"jax_default_matmul_precision": "highest", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
             "allocator": "BFC default", "XLA_FLAGS": os.environ.get("XLA_FLAGS", "")}
    rows = []
    if "ts" in sets:
        rec = []
        for lab, spec in ts_rows():
            if not want(lab):
                continue
            if spec["part"] == "recompute":
                rec.append((lab, _mem(spec)))
                continue
            rows.append(("ts", [(lab, _mem(spec))], spec, ["jit", "jit_donate"] if spec["part"] == "donate" else ["jit"]))
        if rec:
            rows.append(("ts", rec, {"part": "recompute", "b": 16}, ["jit", "jit_checkpoint"]))
    for set_, lab, b, seq, opt in LLAMA:
        if set_ in sets and want(lab):
            rows.append((set_, [(lab, _mem(llama_memory(b, seq, opt)))],
                         {"part": "llama", "b": b, "seq": seq, "opt": opt}, ["jit_remat_donate", "jit_donate"]))
    jax_rows(out, rows, flags, data)

# ============================================================================ Truestar child: bench_memory.py parts


def _ts_side_framework(side):
    return "truestar" if side.startswith("truestar") else "torch"


def bm_side_lines(outs, bm_row, preflight, flags):
    """The side lines of one bench_memory.py row: every raw side as its own line (framework truestar or
    torch), the memory key and the row facts on each; a refused or failed budget row gets its Truestar
    side as a line with no samples (refused: the TS420 record; failed: the error)."""
    lab = label(bm_row["part"], bm_row["case"], bm_row["batch"], bm_row.get("budget"))
    mem = {"part": bm_row["part"], "case": bm_row["case"], "batch": bm_row["batch"], "budget": bm_row.get("budget"),
           "kind": bm_row["row_kind"], "facts": {k: bm_row[k] for k in FACTS if k in bm_row}}
    written = []
    pre = {"preflight": preflight} if preflight is not None else {}
    for side, vals in bm_row.get("raw", {}).items():
        m = dict(mem)
        ms = (bm_row.get("ms_raw") or {}).get(side)
        if ms:
            m["ms_per_step"] = ms
        written.append(outs[_ts_side_framework(side)].row(
            "ts", lab, "default", side, ms=statistics.median(vals), rounds=list(vals), inner=1, unit="MiB",
            flags=flags, memory=m, notes="bench_memory.py " + bm_row["part"], **pre))
    if bm_row.get("refused") or bm_row.get("error"):
        pct = str(bm_row.get("budget", "")).split("%")[0]
        side = f"truestar_recompute_{pct}"
        if bm_row.get("refused"):
            extra = {"refused": bm_row["refused"], "notes": "bench_memory.py recompute: a budget the planner "
                     "refuses (TS420) is a row with no Truestar sample, scored LOSS"}
        else:
            extra = {"error": bm_row["error"], "notes": "bench_memory.py recompute: the budget's compile failed"}
        written.append(outs["truestar"].row("ts", lab, "default", side, unit="MiB", flags=flags, memory=mem,
                                            **pre, **extra))
    return written


def run_bench_memory(outs, want):
    """bench_memory.py's parts for the wanted ts rows; its own per part preflight kept on every side line."""
    import bench_memory as BM
    flags = {"script": "bench_memory.py", "rounds": C.ROUNDS, "matmul.allow_tf32": False,
             "graphs": "off (Truestar sides, as bench_memory.py)"}
    labs = [lab for lab, _ in ts_rows() if want(lab)]
    parts = [p for p in ("plan", "donate", "recompute") if any(lab.startswith(p + " ") for lab in labs)]
    for part in parts:
        fn = {"plan": BM.part_plan, "donate": BM.part_donate, "recompute": BM.part_recompute}[part]
        before = len(BM.GATE_CASES)
        try:
            rows = fn(rounds=C.ROUNDS)
        except Exception as e:  # noqa: BLE001 (a gate refusal is a SystemExit and passes)
            print(traceback.format_exc()[-3000:], file=sys.stderr, flush=True)
            for lab, spec in ts_rows():
                if spec["part"] == part and want(lab):
                    outs["truestar"].row("ts", lab, "default", "bench_memory_" + part,
                                         error=f"{type(e).__name__}: {e}", unit="MiB", flags=flags, memory=_mem(spec))
            continue
        cases = {g["case"]: g["preflight"] for g in BM.GATE_CASES[before:]}
        for r in rows:
            lab = label(r["part"], r["case"], r["batch"], r.get("budget"))
            if not want(lab):
                continue
            note = {"plan": f"plan {r['case']} B{r['batch']}", "donate": f"donate B{r['batch']}",
                    "recompute": f"recompute LM B{r['batch']}"}[r["part"]]
            bm_side_lines(outs, r, cases.get(note), flags)

# ============================================================================ Llama rows (torch, Truestar)


def _torch_setup():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch


def _optimizer(torch, params, opt, **kw):
    if opt == "adamw":
        return torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, **kw)
    return torch.optim.SGD(params, lr=1e-3, momentum=0.9, **kw)


def hooked_optimizer(torch, model, opt):
    """The optimizer fused into backward: one optimizer per parameter, stepped from the parameter's
    register_post_accumulate_grad_hook, which then frees that gradient (bench_memory.py's
    eager_optim_in_backward, here with the row's optimizer)."""
    per = {p: _optimizer(torch, [p], opt, foreach=False) for p in model.parameters()}

    def hook(p):
        per[p].step()
        per[p].zero_grad(set_to_none=True)
    for p in model.parameters():
        p.register_post_accumulate_grad_hook(hook)
    return per


TORCH_LLAMA = (  # side, torch.compile, checkpoint per block, optimizer in backward
    ("eager", False, False, False), ("eager_optim_in_backward", False, False, True),
    ("eager_ckpt", False, True, False), ("compile_ckpt", True, True, False))


def torch_llama(out, rows):
    torch = _torch_setup()
    import bench_memory as BM
    import bench_v2_a12 as M
    flags = {"PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
             "matmul.allow_tf32": False, "float32_matmul_precision": "highest"}
    for set_, lab, b, seq, opt in rows:
        mem = _mem(llama_memory(b, seq, opt))
        tok = M.llama_tokens(b, seq).cuda()
        with torch.no_grad():
            m2 = M.llama_init(seq).cuda()
            ref_loss = float(M.causal_lm_loss(m2(tok), tok))
            del m2
        for side, comp, ckpt, hooked in TORCH_LLAMA:
            fl = dict(flags, torch_compile="mode default" if comp else "none",
                      checkpoint="per block, use_reentrant=False" if ckpt else "none",
                      optimizer=f"{opt} " + ("per parameter from register_post_accumulate_grad_hook, foreach=False"
                                             if hooked else "fused=True"))
            try:
                m = M.llama_init(seq, ckpt=ckpt).cuda().train()
                f = torch.compile(m) if comp else m
                o = hooked_optimizer(torch, m, opt) if hooked else _optimizer(torch, m.parameters(), opt, fused=True)
                losses = []

                def step(f=f, o=o, hooked=hooked):
                    loss = M.causal_lm_loss(f(tok), tok)
                    loss.backward()
                    if not hooked:
                        o.step()
                    losses.append(loss.detach())

                def zero(o=o, hooked=hooked):
                    if not hooked:
                        o.zero_grad(set_to_none=True)     # outside the call: its gradients count inside it
                for _ in range(3):
                    zero()
                    step()
                C.gate_case(f"{lab} torch {side}")
                vals = []
                for _ in range(C.ROUNDS):
                    zero()
                    vals.append(BM.peak_mib(step))
                out.row(set_, lab, "default", side, ms=statistics.median(vals), rounds=vals, inner=1, unit="MiB",
                        check={"first_step_loss": float(losses[0]), "eager_fp32_loss": ref_loss,
                               "rel_diff": abs(float(losses[0]) - ref_loss) / abs(ref_loss)}, flags=fl, memory=mem)
                del m, f, o, losses
            except Exception as e:  # noqa: BLE001 (a gate refusal is a SystemExit and passes)
                print(traceback.format_exc()[-3000:], file=sys.stderr, flush=True)
                out.row(set_, lab, "default", side, error=f"{type(e).__name__}: {e}", unit="MiB", flags=fl, memory=mem)
            torch.cuda.empty_cache()
            torch._dynamo.reset()


def truestar_llama(out, rows):
    torch = _torch_setup()
    import bench_memory as BM
    import bench_v2_a12 as M
    from truestar import ir
    from truestar import train as T
    from truestar.compiler import compile_program
    flags = {"matmul.allow_tf32": False, "float32_matmul_precision": "highest"}
    for set_, lab, b, seq, opt in rows:
        mem = _mem(llama_memory(b, seq, opt))
        tok = M.llama_tokens(b, seq)
        m = M.llama_init(seq).eval()
        sides = (("donate", True, {}), ("donate_nomonitor", False, {}),
                 ("recompute_min_donate_nomonitor", False, {"memory_budget": "min", "recompute": True, "memory_dims": {}}))
        try:
            prog = ir.import_module(m, (tok,), name=f"llama_s{seq}_b{b}")
        except Exception as e:  # noqa: BLE001
            for side, _, _ in sides:
                out.row(set_, lab, "default", side, error=f"import_module: {type(e).__name__}: {e}", unit="MiB",
                        flags=flags, memory=mem)
            continue
        with torch.no_grad():
            m2 = M.llama_init(seq).cuda()
            ref_loss = float(M.causal_lm_loss(m2(tok.cuda()), tok.cuda()))
            del m2
        for side, monitor, kw in sides:
            fl = dict(flags, monitor=monitor, donate=True, graphs="off", compile_kwargs=str(kw), optimizer=opt)
            try:
                o = T.AdamW(1e-4, weight_decay=0.01) if opt == "adamw" else T.SGD(1e-3, momentum=0.9)
                st = T.build_train_step(prog, T.CausalLM(), o, params=m, monitor=monitor)
                t0 = time.perf_counter()
                cp = compile_program(st.program, "cuda", "float32", graphs="off", accept_ill_conditioned=True, **kw)
                comp_s = time.perf_counter() - t0
                lr = 1e-4 if opt == "adamw" else 1e-3
                base = []
                for v in st.program.inputs:
                    if v.name in st.initial:
                        t = st.initial[v.name].clone()
                        t = t.to("cuda", torch.float32) if t.is_floating_point() else t.cuda()
                    elif v.name == "lr":
                        t = torch.tensor(lr, dtype=torch.float32, device="cuda")
                    else:
                        t = tok.cuda()
                    base.append(t)
                first = cp([t.clone() for t in base], donate=True)
                loss0 = float(first[0])
                del first
                for _ in range(2):
                    r = cp([t.clone() for t in base], donate=True)
                    del r
                C.gate_case(f"{lab} truestar {side}")
                vals = []
                for _ in range(C.ROUNDS):
                    ins = [t.clone() for t in base]          # a fresh copy outside the measured call
                    vals.append(BM.peak_mib(lambda: cp(ins, donate=True)))
                    del ins
                out.row(set_, lab, "default", side, ms=statistics.median(vals), rounds=vals, inner=1, unit="MiB",
                        check={"first_step_loss": loss0, "eager_fp32_loss": ref_loss,
                               "rel_diff": abs(loss0 - ref_loss) / abs(ref_loss)}, flags=fl, memory=mem,
                        notes=f"compile {comp_s:.1f} s")
                del cp, base
            except Exception as e:  # noqa: BLE001 (a gate refusal is a SystemExit and passes)
                print(traceback.format_exc()[-3000:], file=sys.stderr, flush=True)
                out.row(set_, lab, "default", side, error=f"{type(e).__name__}: {str(e)[:600]}", unit="MiB", flags=fl,
                        memory=mem)
            torch.cuda.empty_cache()

# ============================================================================ main


def run_framework(a):
    fw = a.framework
    sets = a.sets.split(",")
    data = data_dir()

    def want(row):
        return not a.rows or a.rows in row
    llama = [r for r in LLAMA if r[0] in sets and want(r[1])]
    if fw == "jax":
        if not os.path.exists(os.path.join(data, "MANIFEST.json")):
            raise SystemExit(f"no A1/A2 prep in {data}: run scripts/bench_v2_a2.py --prep {data} in the torch "
                             "venv (the gate pass does it)")
        run_jax(C.Out(a.out, GROUP, "jax"), sets, want, data)
    elif fw == "torch":
        if llama:
            torch_llama(C.Out(a.out, GROUP, "torch"), llama)
    else:
        outs = {"truestar": C.Out(a.out, GROUP, "truestar"), "torch": C.Out(a.out, GROUP, "torch")}
        if "ts" in sets:
            run_bench_memory(outs, want)
        if llama:
            truestar_llama(outs["truestar"], llama)


def gate_argv(argv):
    """The gate pass runs every set unless --sets says otherwise."""
    argv = list(argv)
    if not any(x == "--sets" or x.startswith("--sets=") for x in argv):
        argv += ["--sets", "ts,pt,jx"]
    return argv


def _out_arg(argv):
    for i, x in enumerate(argv):
        if x == "--out" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--out="):
            return x.split("=", 1)[1]
    return None


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        c = json.loads(sys.argv[2])
        res = child_jax(c)
        res["libs"] = C.loaded_libs()
        with open(c["result"], "w", encoding="utf-8") as f:
            json.dump(res, f, default=str)
        return
    if len(sys.argv) > 2 and sys.argv[1] == "--prep":
        import bench_v2_a12 as M
        M.ensure_prep(sys.argv[2])
        return
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file, then the memory records
        import bench_v2_a12 as M      # the prep the JAX child reads, written once before the children
        M.ensure_prep(data_dir())
        argv = gate_argv(sys.argv[1:])
        rc = C.orchestrate(os.path.abspath(__file__), argv)
        out = _out_arg(argv)
        n = append_memory_records(out) if out else 0
        print(f"v2 A2: {n} memory records", flush=True)
        sys.exit(rc)
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=["torch", "jax", "truestar"], required=True)
    ap.add_argument("--sets", default="ts,pt,jx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="")
    run_framework(ap.parse_args())


if __name__ == "__main__":
    main()
