"""CPU stand ins for the held out derived bound misses (docs/KERNEL_CHECK.md, held out section).

The held out kernels behind the misses sum in float32 one term after another (one thread per row
of a cumsum or a sum) or compute an instance norm in two passes. On the constant tensor family
every step of a sequential sum adds the same value (or zero, under a mask), so its rounding
errors repeat instead of averaging out; instance norm (aten.native_batch_norm on the instance view) had no reduction model.

Norm cases (third round, KB level 1 tasks 35 and 40, level 2 tasks 17 and 65, METR level 1 task
91): the held out kernels sum x and x^2 one term after another in float32 (one thread per group,
or atomicAdd onto one address) over 900 to 4 million terms; a sum of squares loses its squares
below one ulp of the running sum. The sums here are numpy's float32 accumulate, which is that
sequential order.

    python -I scripts/repro_heldout_misses.py [--norms [--families] [--atomic]]

--atomic sums the one pass norms with CUDA atomicAdd (index_add_) as KB tasks 17 and 40 do.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from truestar.kernelcheck import check_kernel, family_variants  # noqa: E402
from truestar.tolerance import clear_cache, derive  # noqa: E402


def seq_cumsum(x):
    """One thread per row, float32 running sum (KernelBench level 1 task 89 samples)."""
    out = torch.empty_like(x)
    s = torch.zeros(x.shape[0], dtype=x.dtype)
    for i in range(x.shape[1]):
        s = s + x[:, i]
        out[:, i] = s
    return out


def seq_sum(x):
    return seq_cumsum(x)[:, -1:]


def seq_mean(x):
    return seq_sum(x) / x.shape[1]


def inorm_two_pass(x):
    mu = x.mean((2, 3), keepdim=True)
    var = ((x - mu) ** 2).mean((2, 3), keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5)


def seq32(x, dim=-1):
    """Sequential float32 running sums along dim (numpy accumulate keeps the float32 order;
    torch's CPU cumsum accumulates float32 in double)."""
    a = np.add.accumulate(x.movedim(dim, -1).contiguous().numpy(), axis=-1, dtype=np.float32)
    return torch.from_numpy(a).movedim(-1, dim)


ATOMIC = False  # --atomic: the sums by CUDA atomicAdd onto one address per row (index_add_)


def row_sum32(xr):
    """Float32 row sums [R, 1], sequential, or by CUDA atomics in the order the GPU picks."""
    if not ATOMIC:
        return seq32(xr)[:, -1:]
    xc = xr.cuda()
    idx = torch.arange(xr.shape[0], device="cuda").repeat_interleave(xr.shape[1])
    out = torch.zeros(xr.shape[0], device="cuda").index_add_(0, idx, xc.reshape(-1))
    return out.cpu()[:, None]


def one_pass_norm(xr, eps=1e-5):
    """rows [R, K]: mean and E[x^2] by float32 sums one term after another, as the held out
    kernels do."""
    k = xr.shape[-1]
    mu = row_sum32(xr) / k
    var = row_sum32(xr * xr) / k - mu * mu
    return (xr - mu) * torch.rsqrt(var.clamp_min(0) + eps)


def two_pass_norm(xr, eps=1e-5):
    """rows [R, K]: the stable algorithm with the same sequential float32 sums."""
    k = xr.shape[-1]
    mu = seq32(xr)[:, -1:] / k
    d = xr - mu
    return d * torch.rsqrt(seq32(d * d)[:, -1:] / k + eps)


def gn_one_pass(x, w, b, groups=8):
    n = x.shape[0]
    y = one_pass_norm(x.reshape(n * groups, -1)).reshape(x.shape)
    return y * w.reshape(1, -1, 1, 1) + b.reshape(1, -1, 1, 1)


def ln_atomic(x, w, b):
    y = one_pass_norm(x.reshape(x.shape[0], -1)).reshape(x.shape)
    return y * w + b


conv = torch.nn.functional.conv2d


def inorm_div_ref(x, w, b):
    return torch.nn.functional.instance_norm(conv(x, w, b)) / 2.0


def inorm_div_one_pass(x, w, b):
    y = conv(x, w, b)
    n, c = y.shape[:2]
    return one_pass_norm(y.reshape(n * c, -1)).reshape(y.shape) / 2.0


def inorm_div_two_pass(x, w, b):
    y = conv(x, w, b)
    n, c = y.shape[:2]
    return two_pass_norm(y.reshape(n * c, -1)).reshape(y.shape) / 2.0


def pool_sigmoid_sum_ref(x, w, b):
    return torch.sigmoid(torch.nn.functional.avg_pool2d(conv(x, w, b), 2)).sum((1, 2, 3))


def pool_sigmoid_sum_seq(x, w, b):
    s = torch.sigmoid(torch.nn.functional.avg_pool2d(conv(x, w, b), 2))
    return seq32(s.reshape(s.shape[0], -1))[:, -1]


def reverse_cumsum_total_minus_prefix(x):
    """METR level 1 task 91's kernel: out[i] = total - prefix(i - 1), which cancels at the tail."""
    pre = seq32(x)
    tot = pre[:, -1:]
    return torch.cat([tot, tot - pre[:, :-1]], 1)


def norm_cases(small=False):
    """small: the conv cases only, at batch 8 (for the tests)."""
    g = torch.Generator().manual_seed(1)
    torch.manual_seed(1)
    c17, c65 = torch.nn.Conv2d(3, 16, 3), torch.nn.Conv2d(3, 16, 3)  # default init
    w17, b17 = c17.weight.detach(), c17.bias.detach()
    w65, b65 = c65.weight.detach(), c65.bias.detach()
    nb = 8 if small else 32
    x17 = torch.randn(nb, 3, 32, 32, generator=g)
    x65 = torch.randn(nb, 3, 32, 32, generator=g)
    cases = {
        "instance norm, one pass, x / 128": (inorm_div_ref, inorm_div_one_pass, (x17 / 128, w17, b17)),
        "sum after sigmoid, constant tensor": (pool_sigmoid_sum_ref, pool_sigmoid_sum_seq,
                                               const(x65) + (w65, b65)),
    }
    if small:
        return cases
    x35 = torch.randn(2, 64, 256, 256, generator=g)  # KB task 35 at batch 2 (group of 524288)
    x40 = torch.randn(2, 64, 256, 256, generator=g)  # KB task 40 at batch 2 (row of 4194304)
    w35, b35 = torch.ones(64), torch.zeros(64)
    w40, b40 = torch.ones(64, 256, 256), torch.zeros(64, 256, 256)
    cases["group norm, one pass"] = (lambda x, w, b: torch.nn.functional.group_norm(x, 8, w, b),
                                     gn_one_pass, (x35, w35, b35))
    cases["layer norm, one pass"] = (lambda x, w, b: torch.nn.functional.layer_norm(x, x.shape[1:], w, b),
                                     ln_atomic, (x40, w40, b40))
    cases["reverse cumsum, total - prefix"] = (lambda x: torch.cumsum(x.flip(1), 1).flip(1),
                                               reverse_cumsum_total_minus_prefix,
                                               (torch.randn(128, 4000, generator=g),))
    return cases


def const(x):
    return next(v.inputs for v in family_variants((x,)) if v.name.startswith("constant"))


def cases():
    g = torch.Generator().manual_seed(0)
    r = torch.randn(64, 4000, generator=g)
    return {
        "sum, constant tensor": (lambda x: x.sum(1, keepdim=True), seq_sum, const(r)),
        "mean, constant tensor": (lambda x: x.mean(1, keepdim=True), seq_mean, const(r + 0.3)),
        "cumsum, constant tensor": (lambda x: torch.cumsum(x, 1), seq_cumsum, const(r - 0.2)),
        "masked cumsum, constant tensor": (lambda x, m: torch.cumsum(x * m, 1),
                                           lambda x, m: seq_cumsum(x * m),
                                           const(r - 0.2) + (torch.rand(64, 4000, generator=g)
                                                             > 0.5,)),
        "instance norm": (lambda x: torch.nn.functional.instance_norm(x), inorm_two_pass,
                          (torch.randn(8, 16, 32, 32, generator=g) * 3 + 1,)),
    }


def _ratio(ref, cand, x):
    clear_cache()
    out = cand(*x)
    rep = derive(ref, x, like=out).check(out)
    return rep.ok, rep.worst.worst_ratio


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--norms" not in argv:
        for name, (ref, cand, x) in cases().items():
            ok, r = _ratio(ref, cand, x)
            print(f"{name:34s} ok={ok} worst={r:.3g}x of the bound")
            rk = check_kernel(ref, cand, x, drill_ops=False, shapes=False, strides=False)
            print(f"{'':34s} check_kernel over the families: {rk.status} {rk.codes}")
        return
    global ATOMIC
    ATOMIC = "--atomic" in argv
    for name, (ref, cand, x) in norm_cases().items():
        if ATOMIC and cand not in (gn_one_pass, ln_atomic, inorm_div_one_pass):
            continue
        ok, r = _ratio(ref, cand, x)
        print(f"{name:34s} ok={ok} worst={r:.3g}x of the bound", flush=True)
        if "--families" in argv:
            # the held out harness varies the model input only (weights stay)
            for v in family_variants((x[0],)):
                if v.name.startswith("NaN") or v.name.startswith("constant") and "constant" in name:
                    continue
                ok, r = _ratio(ref, cand, tuple(v.inputs) + tuple(x[1:]))
                print(f"{'':36s}{v.name}: ok={ok} {r:.3g}x", flush=True)


if __name__ == "__main__":
    main()
