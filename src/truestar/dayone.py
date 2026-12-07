"""Day one result row: one command on a new chip gives a verified, bitwise checked, timed row.

    PYTHONPATH=src python scripts/dayone.py --platform cuda   --out dayone-h100     # A100, H100, L4 ...
    PYTHONPATH=src python scripts/dayone.py --platform rocm   --out dayone-mi300x   # MI300X, Radeon
    PYTHONPATH=src python scripts/dayone.py --platform metal  --out dayone-m2       # Apple GPU
    PYTHONPATH=src python scripts/dayone.py --platform tpu    --out dayone-tpu      # TPU through JAX
    PYTHONPATH=src python scripts/dayone.py --platform cpu    --out dayone-cpu      # this machine's CPU

For cuda, rocm, metal and cpu, three small models (an MLP, a two layer pre norm transformer and a
small CNN) are imported and compiled by Truestar for the device, in float32 and in the device's 16
bit types. For each one the row records:

* verified: the compiled program's first call was checked against float64 by the executor (an
  error raises, so a passing row cannot hide one), and the fallbacks count (ops not on our kernels);
* bitwise repeat: three more calls on the same input give the same bytes;
* batch invariant: compiled deterministic, every row of a batch of 8 has the same bytes as that row
  computed alone at batch 1;
* speed: median time per call of the compiled program and of eager PyTorch on the same device and
  dtype, after warm up.

For tpu there is no Truestar kernel path: the fixed numerics battery (conform/tpu_battery.py) runs
under JAX on the TPU and on JAX's CPU, and the judge (conform/tpu.py) scores it against float64.

Every row is written to ``<out>/dayone.json`` and one Markdown table line to ``<out>/ROW.md``.
Exit 0 when every case passed, 1 when one failed, 2 when the platform is not here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform as _platform
import statistics
import sys
import time
import traceback
from typing import Callable, Dict, List, Optional, Tuple

PLATFORMS = ("cuda", "rocm", "metal", "cpu", "tpu")


# ----------------------------------------------------------------------------- environment

def probe(platform: str) -> Tuple[bool, str, Dict]:
    """(available, why not, facts) for a platform on this machine. Never raises."""
    facts: Dict = {"python": sys.version.split()[0], "os": _platform.platform(), "machine": _platform.machine()}
    if platform == "tpu":
        try:
            import jax
            facts["jax"] = jax.__version__
            devs = jax.devices()
            facts["devices"] = [str(d) for d in devs]
            kinds = {getattr(d, "platform", "") for d in devs}
            facts["device_kind"] = getattr(devs[0], "device_kind", "") if devs else ""
            if "tpu" not in kinds:
                return False, f"JAX sees no TPU (platforms {sorted(kinds)})", facts
            return True, "", facts
        except Exception as e:
            return False, f"JAX is not usable here ({type(e).__name__}: {e})", facts
    try:
        import torch
    except Exception as e:
        return False, f"torch is not importable ({e})", facts
    facts["torch"] = torch.__version__
    try:
        import triton
        facts["triton"] = triton.__version__
    except Exception:
        facts["triton"] = None
    hip = getattr(torch.version, "hip", None)
    if platform in ("cuda", "rocm"):
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return False, "no GPU visible to torch", facts
        if platform == "cuda" and hip:
            return False, f"this torch is a ROCm build (HIP {hip}); use --platform rocm", facts
        if platform == "rocm" and not hip:
            return False, "this torch is a CUDA build; use --platform cuda", facts
        p = torch.cuda.get_device_properties(0)
        facts.update(device=torch.cuda.get_device_name(0), memory_gib=round(p.total_memory / 2 ** 30, 1),
                     units=p.multi_processor_count)
        if hip:
            facts.update(hip=hip, arch=getattr(p, "gcnArchName", "").split(":")[0])
        else:
            facts.update(cuda=torch.version.cuda, arch=f"sm_{p.major}{p.minor}")
        return True, "", facts
    if platform == "metal":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            return False, "no Apple GPU (torch.backends.mps is not available)", facts
        facts.update(device="Apple GPU", arch=_platform.machine())
        try:
            from .kernel import metal_backend
            metal_backend.require("day one on metal")
        except Exception as e:
            return False, f"the Metal backend refused: {e}", facts
        return True, "", facts
    if platform == "cpu":
        facts.update(device=_platform.processor() or _platform.machine(), arch=_platform.machine())
        try:
            import numba  # noqa: F401
        except Exception:
            return False, "the compiled executor on 'cpu' needs numba", facts
        return True, "", facts
    return False, f"unknown platform {platform!r}; one of {', '.join(PLATFORMS)}", facts


def commit() -> Dict:
    """The git commit and dirty state of this checkout, as the fingerprint records it."""
    import importlib
    fprun = importlib.import_module("truestar.fingerprint.run")
    return fprun._git()


# ----------------------------------------------------------------------------- models

def models():
    """(name, module, input shape at batch 1, batch dim) for the three day one models; seeded."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, d, heads, ff):
            super().__init__()
            self.h, self.dh = heads, d // heads
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)

        def forward(self, x):
            B, T, D = x.shape
            q, k, v = self.qkv(self.n1(x)).reshape(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
            return x + self.f2(torch.nn.functional.gelu(self.f1(self.n2(x))))

    class Encoder(nn.Module):
        def __init__(self, d=64, heads=4, ff=256, layers=2, vocab_in=32, classes=16):
            super().__init__()
            self.inp = nn.Linear(vocab_in, d)
            self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
            self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, classes)

        def forward(self, x):
            h = self.inp(x)
            for b in self.blocks:
                h = b(h)
            return self.head(self.norm(h))

    torch.manual_seed(11)
    mlp = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 64)).eval()
    torch.manual_seed(12)
    enc = Encoder().eval()
    torch.manual_seed(13)
    cnn = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 8 * 8, 10)).eval()
    return [("mlp", mlp, (1, 256)), ("transformer", enc, (1, 64, 32)), ("cnn", cnn, (1, 3, 16, 16))]


def dtypes_for(platform: str) -> List[str]:
    """The dtypes a platform's day one row runs.

    Args:
        platform: ``cuda``, ``rocm``, ``metal`` or ``cpu``.
    """
    return {"cuda": ["float32", "float16", "bfloat16"], "rocm": ["float32", "float16", "bfloat16"],
            "metal": ["float32", "float16"], "cpu": ["float32"]}[platform]


# ----------------------------------------------------------------------------- one case

def _digest(ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        t = t.detach().contiguous().cpu()
        h.update(str(t.dtype).encode())
        h.update(t.view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def _sync(platform: str) -> Callable[[], None]:
    import torch
    if platform in ("cuda", "rocm"):
        return torch.cuda.synchronize
    if platform == "metal":
        return torch.mps.synchronize
    return lambda: None


def _median_s(fn, sync, reps: int, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def run_case(platform: str, name: str, model, shape, dtype: str, *, reps: int = 20,
             bench_batch: int = 32) -> Dict:
    """One model in one dtype on one platform: verify, bitwise repeat, batch invariance, speed."""
    import torch
    from . import ir
    from .compiler import compile_program

    device = {"cuda": "cuda", "rocm": "rocm", "metal": "metal", "cpu": "cpu"}[platform]
    tdev = {"cuda": "cuda", "rocm": "cuda", "metal": "mps", "cpu": "cpu"}[platform]
    tdt = getattr(torch, dtype)
    sync = _sync(platform)
    row: Dict = {"model": name, "dtype": dtype, "shape": list(shape)}
    B = torch.export.Dim("B", min=1, max=256)
    g = torch.Generator().manual_seed(7)
    x8 = torch.randn(8, *shape[1:], generator=g)
    prog = ir.import_module(model.float().eval(), (x8,), dynamic_shapes=({0: B},))

    # verified first call (the executor checks against float64 and raises on a miss)
    t0 = time.perf_counter()
    cp = compile_program(prog, device, dtype, deterministic=True)
    xin = x8.to(tdev)
    y = cp([xin])[0]
    sync()
    row["first_call_s"] = round(time.perf_counter() - t0, 3)
    # the checks ran (a miss raises): time spent in them is the evidence, zero means none ran
    row["verify_s"] = round(cp.verify_seconds + getattr(cp, "kernel_verify_seconds", 0.0), 4)
    row["verified"] = row["verify_s"] > 0
    rep = cp.report
    row["kernels"] = len(getattr(rep, "kernels", []) or [])
    row["fallbacks"] = len(getattr(rep, "fallbacks", []) or [])
    with torch.no_grad():
        ref = model.double()(x8.double())
        model.float()
    err = (y.detach().cpu().double() - ref).abs().max().item()
    row["max_abs_err_vs_float64"] = err
    row["ref_max_abs"] = ref.abs().max().item()

    # bitwise repeat
    d0 = _digest([y])
    ds = {_digest([cp([xin])[0]]) for _ in range(3)}
    row["bitwise_repeat"] = ds == {d0}

    # batch invariance: each row alone at batch 1 against the same row inside the batch of 8
    same = True
    for i in range(8):
        yi = cp([x8[i:i + 1].to(tdev)])[0]
        if _digest([yi]) != _digest([y[i:i + 1]]):
            same = False
            break
    row["batch_invariant"] = same
    row["digest_b8"] = d0

    # speed at a larger batch, compiled (default mode, deterministic) and eager on the device
    xb = torch.randn(bench_batch, *shape[1:], generator=g).to(tdev)
    with torch.no_grad():
        em = model.to(tdev).to(tdt)
        xe = xb.to(tdt)
        row["eager_ms"] = round(1e3 * _median_s(lambda: em(xe), sync, reps), 4)
        row["truestar_ms"] = round(1e3 * _median_s(lambda: cp([xb]), sync, reps), 4)
    model.float().cpu()
    row["speedup_vs_eager"] = round(row["eager_ms"] / row["truestar_ms"], 3) if row["truestar_ms"] else None
    row["passed"] = bool(row["verified"] and row["bitwise_repeat"] and row["batch_invariant"])
    return row


# ----------------------------------------------------------------------------- tpu

def run_tpu(out_dir: str) -> List[Dict]:
    """The numerics battery under JAX on the TPU and on JAX's CPU, judged against float64."""
    from .conform import tpu as judge
    from .conform import tpu_battery
    bundle = os.path.join(out_dir, "battery")
    tpu_battery.main([bundle, "--runner", "jax"])
    verdicts, top = judge.check(bundle)
    return tpu_rows([v.as_dict() for v in verdicts], top)


# A TPU row is a measurement of the chip, not of Truestar: a float32 matmul at JAX's DEFAULT
# precision running as one bfloat16 pass (TS902, reduced_precision) is what the TPU does and is
# reported, not failed. A case fails when it is divergent, raised, ran unstable, or was refused.
TPU_PASS = ("ok", "reduced_precision", "ulp_high")


def tpu_rows(verdicts: List[Dict], top) -> List[Dict]:
    """Day one rows from the TPU battery verdicts, top level issues added as failing rows.

    Args:
        verdicts: the case verdicts.
        top: the top level (code, message) issues.

    Returns:
        The rows.
    """
    rows = []
    for v in verdicts:
        m = v.get("metrics") or {}
        rows.append({"model": v["case"], "backend": v["backend"], "verdict": v["verdict"],
                     "verified": v["verdict"] not in ("failed", "missing"),
                     "bitwise_repeat": bool(m.get("bitwise_stable")), "batch_invariant": None,
                     "codes": [i["code"] for i in v.get("issues", [])],
                     "passed": v["verdict"] in TPU_PASS and bool(m.get("bitwise_stable"))})
    for code, msg in top:
        rows.append({"model": "bundle", "verdict": "refused", "codes": [code], "message": msg,
                     "verified": False, "passed": False})
    return rows


# ----------------------------------------------------------------------------- row

def geomean(xs: List[float]) -> Optional[float]:
    """The geometric mean of the positive values, rounded to 3 places; None when there are none.

    Args:
        xs: the values.
    """
    xs = [x for x in xs if x and x > 0]
    return round(math.exp(sum(math.log(x) for x in xs) / len(xs)), 3) if xs else None


def summarize(platform: str, facts: Dict, rows: List[Dict], git: Dict) -> Dict:
    """The summary of a day one run: cases passed, verified, bitwise repeatable and batch invariant,
    fallbacks, the speedup geomean and the commit.

    Args:
        platform: the platform.
        facts: the device facts.
        rows: the rows.
        git: the commit info.

    Returns:
        The summary.
    """
    n = len(rows)
    ok = sum(bool(r.get("passed")) for r in rows)
    s = {"platform": platform, "device": facts.get("device") or facts.get("device_kind"),
         "arch": facts.get("arch"), "cases": n, "passed": ok,
         "verified": sum(bool(r.get("verified")) for r in rows),
         "bitwise_repeat": sum(bool(r.get("bitwise_repeat")) for r in rows),
         "batch_invariant": (None if all(r.get("batch_invariant") is None for r in rows)
                             else sum(bool(r.get("batch_invariant")) for r in rows)),
         "fallbacks": sum(int(r.get("fallbacks") or 0) for r in rows),
         "speedup_geomean": geomean([r.get("speedup_vs_eager") for r in rows]),
         "commit": (git.get("commit") or "")[:10] + ("+dirty" if git.get("dirty") is True else ""),
         "date": time.strftime("%Y-%m-%d")}
    return s


def row_markdown(s: Dict) -> str:
    """The summary as one row of the day one Markdown table.

    Args:
        s: the summary.
    """
    sp = "n/a" if s.get("speedup_geomean") is None else f"{s['speedup_geomean']}x"
    bi = "n/a" if s.get("batch_invariant") is None else f"{s['batch_invariant']}/{s['cases']}"
    return (f"| {s['date']} | {s['platform']} | {s.get('device')} | {s.get('arch')} | {s['passed']}/{s['cases']} | "
            f"{s['verified']}/{s['cases']} | {s['bitwise_repeat']}/{s['cases']} | "
            f"{bi} | {s['fallbacks']} | {sp} | {s['commit']} |")


ROW_HEADER = ("| date | platform | device | arch | passed | verified vs float64 | bitwise repeat | "
              "batch invariant | fallbacks | speed vs eager (geomean) | commit |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|")


def main(argv=None) -> int:
    """Command line entry: run the day one cases on a platform and write ``dayone.json`` and ``ROW.md``.

    Args:
        argv: the arguments; None reads ``sys.argv``.

    Returns:
        0 when every case passed, else 1.
    """
    import argparse
    ap = argparse.ArgumentParser(prog="dayone", description=__doc__.split("\n")[0])
    ap.add_argument("--platform", required=True, choices=PLATFORMS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--models", help="comma separated subset of mlp,transformer,cnn")
    ap.add_argument("--dtypes", help="comma separated subset of the platform's dtypes")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args(argv)
    out = a.out or f"dayone-{a.platform}"
    os.makedirs(out, exist_ok=True)
    ok, why, facts = probe(a.platform)
    git = commit()
    result = {"platform": a.platform, "facts": facts, "commit": git, "rows": []}
    if not ok:
        result["refused"] = why
        print(f"{a.platform} is not available here: {why}")
        with open(os.path.join(out, "dayone.json"), "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1, default=str)
        return 2
    print(f"{a.platform}: {json.dumps(facts, default=str)}", flush=True)
    rows: List[Dict] = []
    if a.platform == "tpu":
        rows = run_tpu(out)
    else:
        want_m = set(a.models.split(",")) if a.models else None
        want_d = a.dtypes.split(",") if a.dtypes else dtypes_for(a.platform)
        for name, model, shape in models():
            if want_m and name not in want_m:
                continue
            for dt in want_d:
                try:
                    r = run_case(a.platform, name, model, shape, dt, reps=a.reps)
                except Exception as e:
                    r = {"model": name, "dtype": dt, "passed": False, "verified": False,
                         "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
                rows.append(r)
                print(json.dumps({k: v for k, v in r.items() if k != "trace"}, default=str), flush=True)
    result["rows"] = rows
    s = summarize(a.platform, facts, rows, git)
    result["summary"] = s
    with open(os.path.join(out, "dayone.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=str)
    line = row_markdown(s)
    with open(os.path.join(out, "ROW.md"), "w", encoding="utf-8") as fh:
        fh.write(ROW_HEADER + "\n" + line + "\n")
    print(ROW_HEADER)
    print(line)
    return 0 if s["passed"] == s["cases"] and s["cases"] else 1
