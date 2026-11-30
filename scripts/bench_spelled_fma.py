"""Step time of deterministic attention with its fused multiply adds spelled out (the default since
2026-11-25) against the compiler's own fusion (``_sched={"spelled_fma": False}``, the code before).

    python scripts/bench_spelled_fma.py [--rounds 15]

Deterministic programs (scaled_dot_product_attention, the encoder layer and the prefill block of
bench_dynshape.py) in float16 and bfloat16; both arms compiled in one process and timed
interleaved, median of rounds of 20 calls each (CUDA graphs off, so a call is its launches)."""
import argparse
import os
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--dtypes", nargs="*", default=["float16", "bfloat16"])
    a = ap.parse_args()
    os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="tsfma_"))
    sys.path.insert(0, HERE)
    import torch
    from torch import nn
    from bench_dynshape import build
    from truestar.compiler import compile_program
    from truestar.ir.importer import import_module

    class SDPA(nn.Module):
        def __init__(self, causal):
            super().__init__()
            self.causal = causal

        def forward(self, q, k, v):
            return nn.functional.scaled_dot_product_attention(q, k, v, is_causal=self.causal)

    g = torch.Generator().manual_seed(1)
    cases = []
    for causal in (False, True):
        for (B, H, T, D) in ((4, 8, 1024, 64), (1, 16, 4096, 128)):
            xs = tuple(torch.randn(B, H, T, D, generator=g) for _ in range(3))
            cases.append((f"sdpa {'causal' if causal else 'full'} {B}x{H}x{T}x{D}", SDPA(causal), xs))
    for name, T in (("encoder", 384), ("prefill", 384)):
        m, _, _, shape = build(name)
        cases.append((f"{name} T={T}", m, (torch.randn(*shape(T), generator=g),)))
    for dt in a.dtypes:
        for label, m, xs in cases:
            prog = import_module(m.eval(), xs)
            arms = {}
            for arm, hidden in (("compiler fused", {"_sched": {"spelled_fma": False}}), ("spelled", {})):
                cp = compile_program(prog, "cuda", dt, deterministic=True, graphs="off", **hidden)
                x = [t.cuda() for t in xs]
                out = cp(x)[0]
                torch.cuda.synchronize()
                arms[arm] = (cp, x, out)
            ts = {k: [] for k in arms}
            for _ in range(a.rounds):
                for k, (cp, x, _) in arms.items():
                    for _ in range(3):
                        cp(x)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(20):
                        cp(x)
                    torch.cuda.synchronize()
                    ts[k].append((time.perf_counter() - t) / 20 * 1e3)
            med = {k: statistics.median(v) for k, v in ts.items()}
            o1, o2 = arms["compiler fused"][2], arms["spelled"][2]
            diff = int((o1.view(torch.int16) != o2.view(torch.int16)).sum())
            print(f"{dt:9s} {label:32s} fused {med['compiler fused']:.4f} ms  spelled {med['spelled']:.4f} ms  "
                  f"ratio {med['spelled'] / med['compiler fused']:.3f}  bits differing {diff} of {o1.numel()}",
                  flush=True)


if __name__ == "__main__":
    main()
