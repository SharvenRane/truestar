"""Old against new verdicts of the per kernel checks (the size check and the lean test).

    PYTHONPATH=src python scripts/verifycost_corpus.py --old-bias OLD/bias.py --old-verify OLD/verify.py \
        DUMP_DIR [DUMP_DIR ...] [--plants all|few] [--json out.json]

OLD/*.py: the two modules at the commit before the change (``git show fe18bd5:src/truestar/bias.py``).
DUMP_DIR: the call arguments saved by ``scripts/verifycost_profile.py --dump``. Every saved call is
run as it was (good outputs of a correct step), and again with planted outputs:

* wrong (the size check must fail): one element off by 1.5 and by 10 times the tolerance, a row of
  the output swapped with another (an indexing bug), a NaN where the reference has none, a sign flip;
* lean (the lean test must decide): every error moved by k times the effect floor of the lean test
  (k = 0.5, 1, 2, 10; up and outward), the output truncated toward zero to float32 and to
  bfloat16 (the bug of the module docstring of truestar.bias), and a lean set from the output's
  own noise so that t lands near the significance bar (the knife edge cases).

For each case it compares the old and the new verdict (size check: passes or not, and the worst
element; lean test: biased or not, and which directions fire), and the statistics (relative change
of the size check error, of each lean mean and t, absolute change of log10 p). Any verdict that
differs is printed and the exit code is 1.
"""

import argparse
import ast
import glob
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np


def load_old(bias_path, verify_path):
    spec = importlib.util.spec_from_file_location("bias_old", bias_path)
    bias_old = importlib.util.module_from_spec(spec)
    sys.modules["bias_old"] = bias_old
    spec.loader.exec_module(bias_old)
    from truestar.kernel import verify as V
    src = open(verify_path, encoding="utf-8").read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("compare_numpy", "compare_torch")]
    ns = {"np": np, "math": math, "OutputCheck": V.OutputCheck, "_where": V._where, "SCALE_FLOOR": V.SCALE_FLOOR,
          "FLOOR_DEFAULT": V.FLOOR_DEFAULT}
    exec(compile(ast.Module(body=keep, type_ignores=[]), verify_path, "exec"), ns)
    return bias_old, ns["compare_numpy"], ns["compare_torch"]


def trunc32(x):
    """Round toward zero to float32."""
    f = x.astype(np.float32)
    over = np.abs(f.astype(np.float64)) > np.abs(x)
    f[over] = np.nextafter(f[over], np.float32(0))
    return f.astype(np.float64)


def truncbf16(x):
    f = trunc32(x).astype(np.float32)
    b = f.view(np.uint32) & np.uint32(0xFFFF0000)
    return b.view(np.float32).astype(np.float64)


def den_of(ref, floor):
    a = np.abs(np.where(np.isfinite(ref), ref, 0.0))
    fin = np.isfinite(ref)
    rms = math.sqrt(float((a * a).sum()) / max(int(fin.sum()), 1))
    lo = max(min(floor * rms, float(a.max()) if a.size else 0.0), 1e-6)
    return np.maximum(a, lo)


def wrong_plants(out, ref, tol, floor, rng):
    den = den_of(ref, floor)
    flat = out.reshape(-1)
    i = int(rng.integers(flat.size))
    for k in (1.5, 10.0):
        o = flat.copy()
        o[i] = ref.reshape(-1)[i] + k * tol * den.reshape(-1)[i]
        yield f"elem_{k}tol", o.reshape(out.shape)
    if out.ndim >= 1 and out.shape[0] >= 2:
        o = out.copy()
        o[[0, 1]] = o[[1, 0]]
        if not np.array_equal(o, out):
            yield "row_swap", o
    o = flat.copy()
    o[i] = np.nan
    yield "nan", o.reshape(out.shape)
    yield "sign_flip", -out


def lean_plants(out, ref, floor_frac, eff, rng):
    den = den_of(ref, floor_frac)
    s = np.sign(np.where(np.isfinite(ref), ref, 0.0))
    for k in (0.5, 1.0, 2.0, 10.0):
        yield f"up_{k}x", out + k * eff * den
        yield f"toward0_{k}x", out - k * eff * den * s
    yield "trunc_f32", trunc32(out)
    yield "trunc_bf16", truncbf16(out)
    w = np.where(np.isfinite(out) & np.isfinite(ref), (out - ref) / den, 0.0)
    n = max(int(np.isfinite(w).sum()), 2)
    sd = float(np.std(w)) / math.sqrt(n)       # naive standard error: the knife edge near 4.9 of it
    for z in (4.5, 4.9, 5.3):
        yield f"edge_{z}se", out + max(z * sd, 1.01 * eff) * den


def cmp_compare(old, new):
    d = {"ok_old": old.ok, "ok_new": new.ok, "same": old.ok == new.ok and old.detail == new.detail}
    if old.detail == "" and new.detail == "" and math.isfinite(old.error):
        d["rel"] = abs(new.error - old.error) / max(abs(old.error), 1e-300)
        d["same_at"] = old.at == new.at
    return d


def cmp_lean(old, new):
    fo = sorted((l.direction, l.mean > 0) for l in old.fired)
    fn = sorted((l.direction, l.mean > 0) for l in new.fired)
    d = {"biased_old": old.biased, "biased_new": new.biased, "same": fo == fn and old.note == new.note}
    rel_m = rel_t = dlogp = d_floor = 0.0
    same_g = True
    for a, b in zip(old.leans, new.leans):
        rel_m = max(rel_m, abs(a.mean - b.mean) / max(abs(a.mean), 1e-300))
        d_floor = max(d_floor, abs(a.mean - b.mean) / old.floor if old.floor > 0 else 0.0)
        if math.isfinite(a.t) and math.isfinite(b.t):
            rel_t = max(rel_t, abs(a.t - b.t) / max(abs(a.t), 1e-300))
        elif a.t != b.t:
            rel_t = math.inf
        dlogp = max(dlogp, abs(math.log10(max(a.p, 1e-300)) - math.log10(max(b.p, 1e-300))))
        same_g = same_g and a.grouping == b.grouping and a.groups == b.groups
    d.update(rel_mean=rel_m, mean_per_floor=d_floor, rel_t=rel_t, dlogp=dlogp, same_grouping=same_g, margin=old.margin())
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--old-bias", required=True)
    ap.add_argument("--old-verify", required=True)
    ap.add_argument("--plants", default="all", choices=["all", "few", "none"])
    ap.add_argument("--big", type=int, default=2_000_000, help="calls above this many elements get few plants")
    ap.add_argument("--json")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch default)")
    a = ap.parse_args()

    import torch
    from truestar import bias as B
    from truestar.kernel import verify as V
    if a.threads:
        torch.set_num_threads(a.threads)
    bias_old, compare_numpy_old, compare_torch_old = load_old(a.old_bias, a.old_verify)
    rng = np.random.default_rng(0)
    tally = {}
    worst = {"compare_rel": 0.0, "lean_rel_mean": 0.0, "lean_mean_per_floor": 0.0, "lean_rel_t": 0.0, "lean_dlogp": 0.0}
    diffs = []
    t_old = t_new = t_route = 0.0
    files = sorted(f for d in a.dirs for f in glob.glob(os.path.join(d, "*.npz")))
    for fi, f in enumerate(files):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        out, ref = z["out"].astype(np.float64), z["ref"].astype(np.float64)
        mag = z["mag"] if "mag" in z.files else None
        few = a.plants == "few" or out.size > a.big
        tag = os.path.basename(os.path.dirname(f))
        if meta["kind"] == "lean":
            eff, frac = meta["args"][0], (meta["args"][1] if len(meta["args"]) > 1 else 1.0)
            groups = [tuple(g) for g in meta["groupings"]] if meta.get("groupings") else None
            cases = [("good", out)]
            if a.plants != "none":
                pl = list(lean_plants(out, ref, frac, eff, rng))
                cases += [pl[i] for i in ((0, 3, 7, 8, 9, 11) if few else range(len(pl)))]
            for cname, o in cases:
                o = np.array(o, dtype=np.float64)
                t = time.perf_counter()
                ro = bias_old.lean_test(meta["name"], o, ref, eff, frac, groups, mag=mag)
                t_old += time.perf_counter() - t
                t = time.perf_counter()
                rn = B.lean_test(meta["name"], o, ref, eff, frac, groups, mag=mag)
                t_new += time.perf_counter() - t
                variants = [("lean_test", rn)]
                if mag is None:   # the route of check_outputs: the size check hands its errors over
                    kp = {}
                    t = time.perf_counter()
                    V.compare_numpy("x", o, ref, 1.0, frac, None, kp)
                    if "w" in kp:
                        variants.append(("handover", B.lean_from_errors(meta["name"], kp["w"], kp["ref"], kp["n"],
                                                                        eff, groups)))
                    t_route += time.perf_counter() - t
                for route, r in variants:
                    c = cmp_lean(ro, r)
                    key = f"lean/{cname.split('_')[0]}"
                    s = tally.setdefault(key, {"cases": 0, "fired_old": 0, "fired_new": 0, "differ": 0})
                    s["cases"] += 1
                    s["fired_old"] += c["biased_old"]
                    s["fired_new"] += c["biased_new"]
                    worst["lean_rel_mean"] = max(worst["lean_rel_mean"], c["rel_mean"])
                    worst["lean_rel_t"] = max(worst["lean_rel_t"], c["rel_t"])
                    worst["lean_mean_per_floor"] = max(worst["lean_mean_per_floor"], c["mean_per_floor"])
                    worst["lean_dlogp"] = max(worst["lean_dlogp"], c["dlogp"])
                    if not c["same"] or not c["same_grouping"]:
                        s["differ"] += 1
                        diffs.append({"file": f, "case": cname, "route": route, **c})
        else:
            tol, floor = meta["args"][0], (meta["args"][1] if len(meta["args"]) > 1 else V.FLOOR_DEFAULT)
            cases = [("good", out)]
            if a.plants != "none":
                pl = list(wrong_plants(out, ref, tol, floor, rng))
                cases += pl[:2] if few else pl
            for cname, o in cases:
                o = np.array(o, dtype=np.float64)
                t = time.perf_counter()
                co = compare_numpy_old(meta["name"], o, ref, tol, floor, mag)
                t_old += time.perf_counter() - t
                t = time.perf_counter()
                cn = V.compare_numpy(meta["name"], o, ref, tol, floor, mag)
                t_new += time.perf_counter() - t
                checks = [("numpy", co, cn)]
                if not few:
                    ot, rt = torch.from_numpy(np.array(o, dtype=np.float32)), torch.from_numpy(np.array(ref))
                    mt = None if mag is None else torch.from_numpy(np.asarray(mag, dtype=np.float64))
                    checks.append(("torch", compare_torch_old(meta["name"], ot, rt, tol, floor, mt),
                                   V.compare_torch(meta["name"], ot, rt, tol, floor, mt)))
                for route, x, y in checks:
                    c = cmp_compare(x, y)
                    key = f"size/{cname.split('_')[0]}"
                    s = tally.setdefault(key, {"cases": 0, "fail_old": 0, "fail_new": 0, "differ": 0, "at_differ": 0})
                    s["cases"] += 1
                    s["fail_old"] += not c["ok_old"]
                    s["fail_new"] += not c["ok_new"]
                    worst["compare_rel"] = max(worst["compare_rel"], c.get("rel", 0.0))
                    if not c.get("same_at", True):
                        s["at_differ"] += 1
                    if not c["same"]:
                        s["differ"] += 1
                        diffs.append({"file": f, "case": cname, "route": route, **c})
        if fi % 50 == 0:
            print(f"[corpus] {fi + 1}/{len(files)} {tag} old {t_old:.1f} s new {t_new:.1f} s", flush=True)
    summary = {"files": len(files), "tally": tally, "worst": worst, "differ": len(diffs),
               "seconds_old": round(t_old, 2), "seconds_new": round(t_new, 2), "seconds_handover": round(t_route, 2),
               "diffs": diffs[:50]}
    print("SUMMARY " + json.dumps(summary), flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
