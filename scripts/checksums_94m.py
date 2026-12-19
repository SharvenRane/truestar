"""Checksums and tripwires on the 94M Llama, and a GPU fault drill (ROADMAP 04-20, owed: 94M checksums, GPU
fault drill, AMD run).

    python scripts/checksums_94m.py --out checksums_94m_<gpu>.json [--preset 94m] [--batch 4] [--trials 20]

Three parts, one compiled forward program (``compile_program(..., "cuda", "float32")`` of the Llama of
scripts/bench_train_llama.py on token batches):

1. no bit change: the outputs with TRUESTAR_CHECKSUMS=all equal the outputs with it off, bit for bit, and no
   check breaches (gated);
2. cost: the forward call with the switch off and with ``all``, interleaved, median of --reps each, and the
   coverage (kernels per kind) and the per kind check totals (recorded);
3. fault drill: a single bit flip is put into the output of one checked GEMM call after the kernel and before
   its check (the check reads the GPU tensor the kernel wrote; this stands in for a silent data corruption in
   the kernel), at a random element of a random GEMM call, --trials times per bit. High bits (exponent, 30 and
   29 by default) must be caught as TS2310 every time (gated); low mantissa bits (--low-bits) are below the
   derived tolerance by design and their catch rate is recorded only.

Exit 0 when parts 1 and 3 pass, 1 otherwise, 2 when no GPU is visible.
"""
import argparse
import copy
import json
import os
import platform
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def _flat(outs):
    if isinstance(outs, (list, tuple)):
        return [t for o in outs for t in _flat(o)]
    return [outs]


def _equal(a, b):
    a, b = _flat(a), _flat(b)
    return len(a) == len(b) and all(
        x.shape == y.shape and x.dtype == y.dtype and torch.equal(x.contiguous().view(-1).view(torch.uint8),
                                                                  y.contiguous().view(-1).view(torch.uint8))
        for x, y in zip(a, b))


class Drill:
    """Wraps checksums.check_call: on the armed GEMM call, flips one bit of its output, then checks."""

    def __init__(self, CS, projcheck):
        self.CS, self.projcheck, self.orig = CS, projcheck, CS.check_call
        self.arm, self.count, self.bit, self.gen, self.hit = None, 0, 0, None, None

    def __call__(self, k, inputs, outs, *a, **kw):
        f = self.projcheck.gemm_form(k)
        if f is None:
            bf = self.CS.biased_gemm_form(k)
            f = None if bf is None else bf.gemm
        if f is not None:
            if self.arm is not None and self.count == self.arm:
                t = outs[f.out]
                w = t.view(-1).view(torch.int32)
                i = int(torch.randint(0, w.numel(), (1,), generator=self.gen))
                w[i] ^= (1 << self.bit) if self.bit < 31 else -(1 << 31)   # bit 31: the sign
                self.hit = {"kernel": k.name, "index": i, "shape": list(t.shape)}
            self.count += 1
        return self.orig(k, inputs, outs, *a, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="94m")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--high-bits", default="30,29")
    ap.add_argument("--low-bits", default="3")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        print("no GPU visible to torch")
        return 2
    from bench_train_llama import PRESETS, Llama
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import checksums as CS
    from truestar.kernel import projcheck

    d, layers, heads, ffn, vocab, seq = PRESETS[a.preset]
    torch.manual_seed(0)
    model = Llama(d, layers, heads, ffn, vocab, seq).eval()
    g = torch.Generator().manual_seed(1)
    toks = torch.randint(0, vocab, (a.batch, seq), generator=g)
    os.environ["TRUESTAR_CHECKSUMS"] = "off"
    t0 = time.perf_counter()
    cp = compile_program(ir.import_module(copy.deepcopy(model), (toks,)), "cuda", "float32",
                         accept_ill_conditioned=True)
    x = toks.cuda()
    ref = cp([x])
    torch.cuda.synchronize()
    rec = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "hip": getattr(torch.version, "hip", None), "host": platform.node(), "preset": a.preset,
           "batch": a.batch, "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
           "compile_and_first_call_s": round(time.perf_counter() - t0, 1),
           "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    # 1. no bit change
    os.environ["TRUESTAR_CHECKSUMS"] = "all"
    CS.reset_total()
    got = cp([x])
    tot = CS.total()
    rec["no_bit_change"] = {"outputs_equal": _equal(ref, got), "breaches": tot.get("breaches"),
                            "checked": tot.get("checked")}
    print("no bit change:", rec["no_bit_change"], flush=True)
    # 2. cost
    times = {"off": [], "all": []}
    for _ in range(a.reps):
        for m in ("off", "all"):
            os.environ["TRUESTAR_CHECKSUMS"] = m
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            cp([x])
            torch.cuda.synchronize()
            times[m].append(time.perf_counter() - t1)
    cost = {k: statistics.median(v) for k, v in times.items()}
    cost["overhead"] = cost["all"] / cost["off"] - 1
    cost["coverage"] = {k: len(v) for k, v in CS.coverage(cp).items()}
    rec["cost"] = cost
    print("cost:", {k: v for k, v in cost.items() if k != "coverage"}, cost["coverage"], flush=True)
    # 3. fault drill
    os.environ["TRUESTAR_CHECKSUMS"] = "all"
    drill = Drill(CS, projcheck)
    CS.check_call = drill
    drill.gen = torch.Generator().manual_seed(a.seed)
    try:
        drill.arm = None
        drill.count = 0
        cp([x])
        n_gemm = drill.count
        rec["gemm_calls_per_forward"] = n_gemm
        bits = {"high": [int(b) for b in a.high_bits.split(",") if b], "low": [int(b) for b in a.low_bits.split(",") if b]}
        res = {}
        for cls, bl in bits.items():
            for bit in bl:
                caught, rows = 0, []
                for _ in range(a.trials if n_gemm else 0):
                    drill.arm = int(torch.randint(0, n_gemm, (1,), generator=drill.gen))
                    drill.count, drill.bit, drill.hit = 0, bit, None
                    try:
                        cp([x])
                        ok, code = False, None
                    except CS.ChecksumBreachError as e:
                        ok, code = True, "TS2310"
                        loc = getattr(getattr(e, "result", None), "located", None)
                        drill.hit["located"] = None if loc is None else list(loc)
                    caught += ok
                    rows.append({**(drill.hit or {}), "caught": ok, "code": code})
                res[f"bit{bit}"] = {"class": cls, "trials": len(rows), "caught": caught, "rows": rows}
                print(f"fault drill bit {bit} ({cls}): caught {caught} of {len(rows)}", flush=True)
        rec["fault_drill"] = res
    finally:
        CS.check_call = drill.orig
        os.environ["TRUESTAR_CHECKSUMS"] = "off"
    high_ok = bool(rec.get("gemm_calls_per_forward")) and all(
        v["caught"] == v["trials"] and v["trials"] > 0 for v in rec["fault_drill"].values() if v["class"] == "high")
    nb = rec["no_bit_change"]
    rec["pass"] = bool(nb["outputs_equal"] and not nb["breaches"] and high_ok)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(f"checksums on {rec['device']} ({a.preset}): {'PASS' if rec['pass'] else 'FAIL'}, overhead "
          f"{cost['overhead'] * 100:.1f}%")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
