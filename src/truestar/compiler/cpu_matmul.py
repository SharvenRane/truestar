"""Matrix products of CPU tensors whose bits do not depend on any thread count.

``matmul(a, b)`` is ``a @ b`` for CPU float tensors ``[..., M, K]`` and ``[..., K, N]`` (the batch
dims broadcast as torch.matmul's do) under the CPU executor's contraction contract
(kernel/cpu_backend.acc_mode, docs/SEMANTICS.md SEM-MATMUL-4): float32 operands under the float32
contract run in kernel/cpu_mm32.mm32 (one float32 accumulator per element from +0.0, one fused
multiply add per product, k in increasing order); every other case runs in kernel/cpu_shared.contract
(float64 accumulators, k in order) and is rounded once to the operands' promoted dtype. Only output
rows are split between threads, so the bits are the same at any torch or numba thread count.

torch.matmul on the CPU is MKL (or OpenBLAS), which splits long sums between its threads when the
batch is small: on the CPU test box the attention backward's dq of one head (1 x 1 x 1500 x 64)
differed between 1 and 2 torch threads, so did the CPU MLA step at one batch row and one head
(tests/test_cpu_thread_bits.py, 2026-12-09).
"""

from __future__ import annotations

import torch

_NATIVE = (torch.float32, torch.float64)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b of two CPU float tensors of at least 2 dims, in the fixed order of the module docstring. Operands
    whose inner dims differ fail in torch's expand below, as torch.matmul refuses them."""
    import numpy as np
    from numpy.lib.stride_tricks import as_strided
    from ..kernel import cpu_backend, cpu_mm32, cpu_shared

    if (a.dim() == 2 and b.dim() == 2 and a.dtype == b.dtype == torch.float32 and a.shape[1] == b.shape[0]
            and a.numel() and b.numel() and cpu_backend.acc_mode() == "float32"):
        # two float32 matrices (the CPU linear cross entropy's three products): the views and the
        # mm32 call of the general path below, without its broadcast steps (about 75 us of a 64 x
        # 1024 x 10 product's 0.13 ms on the EPYC 7R13; the product itself took 0.05)
        an, bn = a.detach().numpy(), b.detach().numpy()
        M, K = an.shape
        N = bn.shape[1]
        A = as_strided(an, (1, 1, M, K), (0, 0, an.strides[0], an.strides[1]))
        B = as_strided(bn, (1, 1, M, K, N), (0, 0, 0, bn.strides[0], bn.strides[1]))
        C = np.empty((M, N), dtype=np.float32)
        cpu_mm32.mm32(A, B, C, 0, M)
        return torch.from_numpy(C)
    dt = torch.promote_types(a.dtype, b.dtype)
    M, K = a.shape[-2], a.shape[-1]
    N = b.shape[-1]
    batch = tuple(torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]))
    nb = 1
    for s in batch:
        nb *= s
    if M == 0 or N == 0 or K == 0 or nb == 0:
        return torch.zeros(batch + (M, N), dtype=dt)
    # the operands in one dtype: both float32 (float32 contract) or float64 when either is; other
    # float types widen exactly to float32 and take float64 accumulators
    f32 = a.dtype == b.dtype == torch.float32 and cpu_backend.acc_mode() == "float32"
    od = dt if dt in _NATIVE else torch.float32
    a, b = a.detach().to(od), b.detach().to(od)
    a = a.expand(batch + (M, K))
    b = b.expand(batch + (K, N))
    if len(batch) > 2:          # two batch dims at most in the kernels' views: the rest folded (a copy)
        a, b = a.reshape((-1, M, K)), b.reshape((-1, K, N))
    while a.dim() < 4:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    an, bn = a.numpy(), b.numpy()
    b0, b1 = a.shape[0], a.shape[1]
    # a batch dim of one entry gets stride 0, as in the views the executor builds (cpu_backend)
    sa = [0 if a.shape[i] == 1 else an.strides[i] for i in (0, 1)]
    sb = [0 if b.shape[i] == 1 else bn.strides[i] for i in (0, 1)]
    A = as_strided(an, (b0, b1, M, K), (sa[0], sa[1], an.strides[2], an.strides[3]))
    B = as_strided(bn, (b0, b1, M, K, N), (sb[0], sb[1], 0, bn.strides[2], bn.strides[3]))
    rows = b0 * b1 * M
    if f32:
        C = np.empty((rows, N), dtype=np.float32)
        cpu_mm32.mm32(A, B, C, 0, rows)
    else:
        C = np.empty((rows, N), dtype=np.float64)
        cpu_shared.contract(A, B, C, 0, rows)
    return torch.from_numpy(C).reshape(batch + (M, N)).to(dt)


def matmul_for(x: torch.Tensor):
    """The matrix product for operands on x's device: ``matmul`` on the CPU, torch.matmul elsewhere."""
    return matmul if x.device.type == "cpu" else torch.matmul
