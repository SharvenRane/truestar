"""Agreement versus correctness, in about 30 seconds on a CPU.

    python examples/agreement/demo.py                       # every device this machine has
    python examples/agreement/demo.py --devices cpu --out r.json

1. Run the model of model.py on every device and thread count here and hash the output bits.
   The hashes agree: the planted kernel bug is deterministic and gives the same bits everywhere.
2. Run ``truestar.check`` on the same devices: it compares every module with float64, refuses the
   model (DIVERGENT) and names the module ``fc2`` and the op ``agreement_demo.tiled_linear.default``.
3. Print the cost of each step beside its result: the forward pass, the hashing, the check.

Set AGREEMENT_DEMO_FIXED=1 to run the same model with the kernel fixed: the hashes still agree
(with other bits) and the check passes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load_model_module():
    """model.py, loaded once per process (it registers a custom op)."""
    name = "agreement_demo_model"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "model.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def output_hash(out: torch.Tensor) -> str:
    """SHA256 of the output's bytes (CPU, contiguous)."""
    return hashlib.sha256(out.detach().to("cpu").contiguous().numpy().tobytes()).hexdigest()


def _time(fn, repeats: int) -> float:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def devices_here(asked) -> list:
    """(label, device, threads) runs: the CPU at 1 thread and at every thread, then each GPU."""
    n = torch.get_num_threads()
    runs = [("cpu, 1 thread", "cpu", 1), (f"cpu, {n} threads", "cpu", n)]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            runs.append((f"cuda:{i} ({torch.cuda.get_device_name(i)})", f"cuda:{i}", n))
    if asked:
        keep = set(asked)
        runs = [r for r in runs if r[1].split(":")[0] in keep or r[1] in keep]
    return runs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--devices", default=None, help="comma separated: cpu, cuda, cuda:1 (default: all here)")
    p.add_argument("--repeats", type=int, default=20, help="forward passes timed per device (median)")
    p.add_argument("--out", default=None, help="write the measured record as JSON here")
    a = p.parse_args(argv)
    m = load_model_module()
    import truestar

    asked = a.devices.split(",") if a.devices else None
    runs = devices_here(asked)
    model, x = m.get_model(), m.get_inputs()
    threads0 = torch.get_num_threads()
    rows = []
    for label, dev, threads in runs:
        torch.set_num_threads(threads)
        md, xd = model.to(dev), x.to(dev)
        with torch.no_grad():
            out = md(xd)
            fwd = _time(lambda: (md(xd), torch.cuda.synchronize() if dev.startswith("cuda") else None), a.repeats)
        t0 = time.perf_counter()
        h = output_hash(out)
        rows.append({"run": label, "device": dev, "threads": threads, "sha256": h, "forward_s": fwd,
                     "hash_s": time.perf_counter() - t0})
    torch.set_num_threads(threads0)
    model = model.to("cpu")
    agree = len({r["sha256"] for r in rows}) == 1

    print(f"1. output hashes ({'kernel fixed' if m.FIXED else 'planted tail bug in agreement_demo::tiled_linear'})")
    print(f"   {'run':<44} {'sha256 (first 16)':<18} {'forward':>10} {'hash':>9}")
    for r in rows:
        print(f"   {r['run']:<44} {r['sha256'][:16]:<18} {r['forward_s'] * 1e3:>8.3f} ms {r['hash_s'] * 1e3:>6.3f} ms")
    print(f"   hashes agree on all {len(rows)} runs: {'YES' if agree else 'NO'}")

    backends = sorted({r["device"].split(":")[0] for r in rows})
    t0 = time.perf_counter()
    rep = truestar.check(model, x, backends=backends, repro_dir=None)
    check_s = time.perf_counter() - t0
    verdicts = []
    for res in rep.results:
        fd, op = res.first_divergent, res.first_divergent_op
        verdicts.append({
            "backend": res.backend.name, "status": res.status,
            "module": fd.name if fd else None, "module_error": fd.isolated.rel_err if fd and fd.isolated else None,
            "threshold": fd.threshold if fd else None, "op": op.op if op else None,
            "codes": [i.code for i in res.issues],
        })
    print(f"2. truestar check against float64 ({check_s:.2f} s for {len(rep.results)} backend(s))")
    for v in verdicts:
        line = f"   {v['backend']}: {v['status'].upper()}"
        if v["module"]:
            line += (f", module {v['module']} own error {v['module_error']:.2e} vs threshold {v['threshold']:.1e}"
                     f", op {v['op']}")
        print(line)
    fwd_cpu = rows[0]["forward_s"]
    print("3. cost of each result")
    print(f"   {'result':<44} {'cost':>12} {'x one forward':>14}")
    print(f"   {'forward pass (cpu, 1 thread, median)':<44} {fwd_cpu * 1e3:>9.3f} ms {1.0:>14.1f}")
    hash_total = sum(r["hash_s"] for r in rows)
    print(f"   {'hash agreement (' + str(len(rows)) + ' runs, hashing only)':<44} {hash_total * 1e3:>9.3f} ms "
          f"{hash_total / fwd_cpu:>14.1f}")
    print(f"   {'truestar check (all modules, float64)':<44} {check_s * 1e3:>9.1f} ms {check_s / fwd_cpu:>14.1f}")
    refused = all(v["status"] == "divergent" for v in verdicts)
    print(f"agreement: {'YES' if agree else 'NO'}; correctness: {'REFUSED' if refused else 'passed'}"
          + (f" (op {verdicts[0]['op']})" if refused and verdicts[0]["op"] else ""))
    if a.out:
        rec = {"schema": "truestar.agreement_demo/1", "fixed": bool(m.FIXED), "torch": torch.__version__,
               "truestar": getattr(truestar, "__version__", None), "platform": platform.platform(),
               "processor": platform.processor() or platform.machine(), "runs": rows, "hashes_agree": agree,
               "check": verdicts, "check_s": check_s, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
    return 0 if (agree and (refused != bool(m.FIXED))) else 1


if __name__ == "__main__":
    sys.exit(main())
