"""How float32 tile products run when TF32 is not allowed (TRUESTAR_ATTENTION_F32). Its own module,
importing nothing but os: the kernel layer reads it for every float32 kernel it compiles, and the
torch free runtime (truestar.runtime, docs/RUNTIME.md) compiles kernels in a process without torch,
so it must not be reached through truestar.compiler (whose package imports torch)."""

import os


def f32_products() -> str:
    """How float32 tile products run when TF32 is not allowed: "x3" (default) three float16 tensor
    core products of power of two scaled operands (``_x3``), or "ieee" (FMA units, the kernels
    before 0.3) with TRUESTAR_ATTENTION_F32=ieee. Never a function of the data, the batch or the
    GPU, so the summation contract is fixed by the dtype and this switch."""
    return "ieee" if os.environ.get("TRUESTAR_ATTENTION_F32", "x3") == "ieee" else "x3"
