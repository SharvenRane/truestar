"""Estimates (formulas, not measurements) of context parallel training at 1M tokens: per rank memory and
exchange bytes per step for 1B and 8B class decoders at cp 8 to 64 (docs/CONTEXT_PARALLEL.md).

Model shapes are assumed (Llama 3.2 1B and Llama 3 8B class: layers, width, heads, kv heads, head dim,
parameters). Activation memory uses full recompute per layer: the bf16 layer input of every layer is kept
(2 d bytes per token per layer) plus one layer's working set (34 d bytes per token, the usual estimate
for a transformer layer with a fused attention kernel). Optimizer state: 16 bytes per parameter (bf16
weight and gradient, float32 master and two Adam moments), sharded over the cp group (and dp).

Exchange per layer and rank, from the schedule in truestar.parallel.context:
  forward: the worst rank (rank 0) receives the k and v of 2 cp - 2 chunks: (2cp-2)/(2cp) S tokens of
           2 Hkv dh bf16 values;
  backward: the dk, dv chain brings k, v (bf16) and dk, dv (float32 accumulators) into rank 0's late chunk
           from every earlier chunk: (2cp-1)/(2cp) S tokens of 2 Hkv dh (2 + 4) bytes; plus the recompute
           forward (same as forward) and the final dk, dv of its own 2 chunks (S/cp tokens, float32).
Usage: python scripts/cp_long_context_estimate.py [--seq 1048576]
"""

import argparse

MODELS = {  # layers, width, heads, kv heads, head dim, parameters (assumed shapes)
    "1B class": (16, 2048, 32, 8, 64, 1.24e9),
    "8B class": (32, 4096, 32, 8, 128, 8.03e9),
}
GB = 1e9


def rows(S):
    out = []
    for name, (nl, d, H, Hkv, dh, P) in MODELS.items():
        for cp in (8, 16, 32, 64):
            T = S / cp
            act = T * (nl * 2 * d + 34 * d)
            opt = 16 * P / cp
            kv = 2 * Hkv * dh
            fwd = (2 * cp - 2) / (2 * cp) * S * kv * 2
            bwd = (2 * cp - 1) / (2 * cp) * S * kv * (2 + 4) + T * kv * 4
            step = nl * (2 * fwd + bwd)                  # forward + recompute forward + backward
            flops = nl * 3.5 * 4 * (S * S / 2) * H * dh / cp + 8 * P * T
            out.append((name, cp, T, act / GB, opt / GB, nl * fwd / GB, step / GB, flops))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=1 << 20)
    a = ap.parse_args()
    print(f"seq {a.seq} tokens; ESTIMATES from formulas")
    print("| model | cp | tokens per rank | activations GB | optimizer GB (sharded over cp) | fwd exchange GB | "
          "step exchange GB | step TFLOP per rank | exchange s at 400 GB/s | compute s at 400 TFLOP/s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, cp, T, act, opt, f, s, fl in rows(a.seq):
        print(f"| {name} | {cp} | {T:,.0f} | {act:.1f} | {opt:.1f} | {f:.0f} | {s:.0f} | {fl / 1e12:,.0f} | "
              f"{s / 400:.1f} | {fl / 4e14:.0f} |")


if __name__ == "__main__":
    main()
