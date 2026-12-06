"""The fused tensor parallel tree and residual kernel (truestar.onpolicy.tp.tree_residual), Triton.

Each program adds the rank partials of BLOCK elements in the fixed tree ``p0``, ``p0 + p1`` or
``(p0 + p1) + (p2 + p3)`` and then the residual ``x``. Every add is one float32 add; for bfloat16 the
result is rounded to bfloat16 after each add, as the separate bfloat16 ops round (torch computes a
bfloat16 add in float32 and rounds once). No fused multiply add can form: there is no multiply.
"""

import triton
import triton.language as tl


@triton.jit
def _rnd(v, BF16: tl.constexpr):
    if BF16:
        v = v.to(tl.bfloat16).to(tl.float32)
    return v


@triton.jit
def ts_tp_tree_residual(p0, p1, p2, p3, x, out, N, NP: tl.constexpr, BF16: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    a = tl.load(p0 + i, mask=m, other=0.0).to(tl.float32)
    if NP >= 2:
        b = tl.load(p1 + i, mask=m, other=0.0).to(tl.float32)
        a = _rnd(a + b, BF16)
    if NP == 4:
        c = tl.load(p2 + i, mask=m, other=0.0).to(tl.float32)
        d = tl.load(p3 + i, mask=m, other=0.0).to(tl.float32)
        a = _rnd(a + _rnd(c + d, BF16), BF16)
    y = tl.load(x + i, mask=m, other=0.0).to(tl.float32) + a
    tl.store(out + i, y.to(out.dtype.element_ty), mask=m)
