"""Projection checks of GEMMs against the full float64 reference, on the CPU (docs/VERIFY_COST.md,
Projection checks). CPU dev box only, not a ranking number.

    PYTHONPATH=src python scripts/projcheck_bench.py --out results/projcheck/cpu.jsonl
    PYTHONPATH=src python scripts/projcheck_bench.py --only resnet18 --batch 8
    PYTHONPATH=src python scripts/projcheck_bench.py --bare     # the residual alone, three shapes

For every GEMM: the float32 product (torch, CPU), the full float64 reference (A @ B in float64, the
contraction the kernel check's reference computes), the float projection with k = 5, 8 and 10, the
prefilter's decision (``projcheck.prefilter`` on the same GEMM as a kernel), and the numbers that say
why a float GEMM cannot be accepted: per row, the clean projection |res| of the correct float32 GEMM
over the smallest per element bar of that row (``verify.sum_bound``, the bar the full check holds a
float32 sum to), and the false accept bound sqrt(2 / pi) |res| / bar per vector it would imply. The
same GEMMs with integer valued operands (int8 range) measure the exact modular accept.

GEMMs:

* resnet18 stem weight gradient at batch B: dW[64, 147] = dY[64, B*112*112] @ X[B*112*112, 147]
  (the im2col form of ``%4.conv1.weight_new``, docs/VERIFY_COST.md), Gaussian operands.
* the 94M Llama of scripts/bench_train_llama.py (d 1024, ffn 2816, vocab 8192, seq 512, batch 8,
  random init as there): the forward, input gradient and weight gradient GEMM of every linear of the
  first block and of the head, operands captured from one float32 forward and backward on the CPU.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from truestar.kernel import ir as kir, projcheck as P, verify  # noqa: E402

LABEL = "CPU dev box only, not a ranking number"


def timed(fn, reps=1):
    best = math.inf
    out = None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return out, best


def gemm_kernel(name, M, Kd, N):
    x, w = kir.Buffer("x", (M, Kd)), kir.Buffer("w", (Kd, N))
    i, j, r = kir.Axis("i", M), kir.Axis("j", N), kir.Axis("r", Kd)
    return kir.Kernel(name, [kir.Output("y", (i, j), kir.Reduce("sum", r, kir.Binary("mul", x[i, r], w[r, j])))])


def measure(name, A32: torch.Tensor, B32: torch.Tensor, ks=(5, 8, 10), integer=False):
    """One GEMM row: A32 [M, K], B32 [K, N] float32 CPU tensors."""
    M, Kd = A32.shape
    N = B32.shape[1]
    C32, t32 = timed(lambda: A32 @ B32)
    A, B, C = A32.double().numpy(), B32.double().numpy(), C32.double().numpy()
    ref, t64 = timed(lambda: A @ B)
    row = {"gemm": name, "M": M, "K": Kd, "N": N, "integer": integer, "label": LABEL,
           "threads": torch.get_num_threads(), "f32_s": t32, "full_f64_s": t64}
    rng = np.random.default_rng(0)
    for k in ks:
        fr, tp = timed(lambda: P.float_projection(A[None], B[None], C[None], "float32", k, rng))
        row[f"proj_k{k}_s"] = tp
        row[f"proj_k{k}_consistent"] = fr.consistent
        row[f"proj_k{k}_stat_ratio"] = fr.stat_ratio
        row[f"proj_k{k}_worst_ratio"] = fr.worst_ratio
        row[f"full_over_proj_k{k}"] = t64 / tp
    if integer:
        # the integer path of the sliced float64 reference (int8 digits, exact int64 sums): the exact
        # modular check of that integer product against its full product (exact in float64 here)
        assert float(np.abs(A).sum(1).max() * np.abs(B).max()) < 2.0 ** 53
        mr, tm = timed(lambda: P.modular_check(A, B, ref, np.random.default_rng(2)))
        bad = ref.copy()
        bad[M // 2, N // 3] += 1
        mb = P.modular_check(A, B, bad, np.random.default_rng(3))
        row.update(modular_s=tm, modular_equal=mr.equal, modular_miss_log2=mr.miss_log2,
                   modular_off_by_one_caught=not mb.equal, full_over_modular=t64 / tm)
    k = gemm_kernel(name.replace("/", "_"), M, Kd, N)
    d = P.prefilter(k, {"x": A32, "w": B32}, {"y": C32}, kproj=8)
    row.update(prefilter_accept=d.accept, prefilter_reason=d.reason, prefilter_s=d.seconds,
               prefilter_miss_log2=d.miss_log2)
    if not integer:
        # why no float accept: clean block projection |res| (k = 8) against the row's smallest bar
        sq = (A * A) @ (B * B)
        bar = verify.sum_bound(ref, sq, Kd)
        R = P.block_signs(N, 8, np.random.default_rng(1))
        res = np.abs((C - ref) @ R)                       # the projection of the true error
        tmin = np.stack([np.min(np.where(R[:, c] != 0, bar, np.inf), axis=1) for c in range(R.shape[1])], 1)
        ratio = res / tmin
        fa = math.sqrt(2 / math.pi) * ratio               # per vector false accept bound at tau = |res|
        e = np.abs(C - ref) / bar
        # a randomized accept needs every element's bar; the bar a float32 sum is held to needs q = (A^2)(B^2),
        # a GEMM itself. Its O(n^2) lower bound keeps only the drift term lambda (u / sqrt 3) sqrt(K / 3) |c|
        # (plus half an ulp), which goes to 0 with the element: the bound per dense Gaussian vector
        n_el = ref.size
        lam = math.sqrt(2.0 * math.log(2.0 * n_el / verify.SUM_FAMILY_ALPHA))
        lb = lam * (2.0 ** -24 / math.sqrt(3.0)) * math.sqrt(Kd / 3.0) * np.abs(C) + \
            0.5 * np.spacing(np.abs(C).astype(np.float32)).astype(np.float64)
        gv = np.random.default_rng(4).standard_normal(N)
        dense = np.abs((C - ref) @ gv)
        fa_lb = math.sqrt(2 / math.pi) * dense / lb.min(axis=1)
        row.update(lb_false_accept_bound_median=float(np.median(fa_lb)),
                   lb_rows_with_bound_below_1=int((fa_lb < 1).sum()), lb_rows=int(fa_lb.size),
                   bar_over_lower_bound_median=float(np.median(bar.min(1) / lb.min(1))))
        row.update(element_err_over_bar_median=float(np.median(e)), element_err_over_bar_max=float(e.max()),
                   clean_proj_over_bar_median=float(np.median(ratio)), clean_proj_over_bar_min=float(ratio.min()),
                   false_accept_bound_median=float(np.median(fa)), false_accept_bound_min=float(fa.min()),
                   rows_with_bound_below_1=int((fa < 1).sum()), rows=int(fa.size))
    return row


def resnet18_rows(batch):
    Kd = batch * 112 * 112
    g = torch.Generator().manual_seed(0)
    dY = torch.randn(64, Kd, generator=g)
    X = torch.randn(Kd, 147, generator=g)
    yield measure(f"resnet18_b{batch}_stem_wgrad", dY, X)
    yield measure(f"resnet18_b{batch}_stem_wgrad_int8", torch.randint(-127, 128, (64, Kd), generator=g).float(),
                  torch.randint(-127, 128, (Kd, 147), generator=g).float(), integer=True)
    # a K the float32 accumulator holds exactly for int4 values (K 49 <= 2**23): the prefilter's accept
    yield measure(f"resnet18_b{batch}_int4_k4096", torch.randint(-7, 8, (64, 4096), generator=g).float(),
                  torch.randint(-7, 8, (4096, 147), generator=g).float(), integer=True)


def llama_rows(batch, layers_used=("wq", "wk", "wv", "wo", "gate", "up", "down")):
    import bench_train_llama as BTL
    d, layers, heads, ffn, vocab, seq = BTL.PRESETS["94m"]
    model = BTL.Llama(d, layers, heads, ffn, vocab, seq)
    nparams = sum(p.numel() for p in model.parameters())
    caps = {}

    def hook(name):
        def fwd(mod, inp, out):
            caps.setdefault(name, {})["x"] = inp[0].detach().reshape(-1, inp[0].shape[-1])
            out.register_hook(lambda g: caps[name].__setitem__("dy", g.detach().reshape(-1, g.shape[-1])))
        return fwd
    mods = {f"block0.{n}": getattr(model.blocks[0], n) for n in layers_used}
    mods["head"] = model.head
    for n, m in mods.items():
        m.register_forward_hook(hook(n))
    g = torch.Generator().manual_seed(1)
    tok = torch.randint(0, vocab, (batch, seq), generator=g)
    loss = BTL.lm_loss(model(tok), tok)
    loss.backward()
    for n, m in mods.items():
        W = m.weight.detach()                       # [out, in]
        x, dy = caps[n]["x"], caps[n]["dy"]
        base = f"llama94m({nparams / 1e6:.0f}M)_b{batch}_{n}"
        yield measure(base + "_fwd", x.contiguous(), W.t().contiguous())
        yield measure(base + "_dgrad", dy.contiguous(), W.contiguous())
        yield measure(base + "_wgrad", dy.t().contiguous(), x.contiguous())
    x = caps["block0.wq"]["x"]
    q = torch.clamp(torch.round(x * 64), -127, 127)
    wq = torch.clamp(torch.round(model.blocks[0].wq.weight.detach() * 4096), -127, 127)
    yield measure(f"llama94m_b{batch}_block0.wq_fwd_int8", q.contiguous(), wq.t().contiguous(), integer=True)
    q4, w4 = torch.clamp(q, -7, 7), torch.clamp(wq, -7, 7)
    yield measure(f"llama94m_b{batch}_block0.wq_fwd_int4", q4.contiguous(), w4.t().contiguous(), integer=True)


def bare_rows(threads):
    """The residual C R - A (B R) alone (k = 8) against the float64 product and the screened projection,
    best of 3, Gaussian float64 operands."""
    rng = np.random.default_rng(0)
    for (M, Kd, N) in ((64, 401408, 147), (4096, 1024, 1024), (4096, 1024, 8192)):
        A, B = rng.standard_normal((M, Kd)), rng.standard_normal((Kd, N))
        C = (torch.from_numpy(A).float() @ torch.from_numpy(B).float()).double().numpy()
        R = P.block_signs(N, 8, rng)
        _, tf = timed(lambda: A @ B, 3)
        _, tb = timed(lambda: C @ R - A @ (B @ R), 3)
        _, tp = timed(lambda: P.float_projection(A[None], B[None], C[None], "float32", 8, rng), 3)
        yield {"gemm": f"bare_{M}x{Kd}x{N}", "M": M, "K": Kd, "N": N, "label": LABEL, "threads": threads,
               "full_f64_s": tf, "bare_k8_s": tb, "screened_k8_s": tp, "full_over_bare": tf / tb,
               "flop_ratio_k8": M * N * Kd / (8 * (M * N + Kd * N + M * Kd))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="resnet18,llama")
    ap.add_argument("--batch", type=int, default=32, help="resnet18 batch")
    ap.add_argument("--llama-batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bare", action="store_true", help="only the bare residual timing rows")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    rows = []
    gens = []
    if a.bare:
        gens.append(bare_rows(a.threads))
    elif "resnet18" in a.only:
        gens.append(resnet18_rows(a.batch))
    if "llama" in a.only and not a.bare:
        gens.append(llama_rows(a.llama_batch))
    f = open(a.out, "a", encoding="utf-8") if a.out else None
    for gen in gens:
        for row in gen:
            rows.append(row)
            line = json.dumps(row)
            print(line, flush=True)
            if f:
                f.write(line + "\n")
                f.flush()
    if f:
        f.close()


if __name__ == "__main__":
    main()
