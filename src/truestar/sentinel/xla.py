"""The same cases through XLA (JAX on its default backend: CPU, CUDA, ROCm or TPU).

JAX is imported only here, only when ``device="xla"`` is asked for. Every dot and convolution runs
with ``precision=HIGHEST`` (float32 accumulation: JAX's default on GPUs and TPUs is a reduced
precision pass, a setting and not a bug); the user's default is recorded in the run.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from .cases import Case


def available() -> bool:
    """True when JAX imports."""
    try:
        import jax  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def info() -> Dict[str, Any]:
    """JAX's backend, devices and default matmul precision."""
    import jax

    return {"backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
            "default_matmul_precision": str(jax.config.jax_default_matmul_precision)}


def _to_jax(t: torch.Tensor):
    import jax.numpy as jnp

    want = {torch.float32: jnp.float32, torch.float16: jnp.float16, torch.bfloat16: jnp.bfloat16}[t.dtype]
    # every value is representable in its dtype, so the float32 hop is exact
    return jnp.asarray(t.to(torch.float32).numpy(), dtype=want)


def _from_jax(x, dtype: torch.dtype) -> torch.Tensor:
    import numpy as np

    return torch.from_numpy(np.asarray(x.astype("float32"))).to(dtype)


def call(case: Case, inputs: List[torch.Tensor]) -> torch.Tensor:
    """Run ``case`` through XLA on ``inputs`` (CPU tensors in the case dtype); a CPU tensor back."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    hi = lax.Precision.HIGHEST
    xs = [_to_jax(t) for t in inputs]
    dt = inputs[0].dtype
    if case.op == "gemm":
        out = jnp.matmul(xs[0], xs[1], precision=hi)
    elif case.op == "bmm":
        out = jnp.matmul(xs[0], jnp.swapaxes(xs[1], 1, 2), precision=hi)
    elif case.op == "conv2d":
        st, pad = case.extra["stride"], case.extra["pad"]
        out = lax.conv_general_dilated(xs[0], xs[1], (st, st), [(pad, pad), (pad, pad)],
                                       dimension_numbers=("NCHW", "OIHW", "NCHW"), precision=hi)
    elif case.op == "softmax":
        out = jax.nn.softmax(xs[0], axis=-1)
    elif case.op == "sum":
        out = jnp.sum(xs[0], axis=-1)
    elif case.op == "sdpa":
        if not hasattr(jax.nn, "dot_product_attention"):
            raise NotImplementedError("this JAX has no jax.nn.dot_product_attention")
        q, k, v = (jnp.swapaxes(x, 1, 2) for x in xs)  # (B, H, S, D) to JAX's (B, S, H, D)
        out = jnp.swapaxes(jax.nn.dot_product_attention(q, k, v, is_causal=bool(case.extra["causal"])), 1, 2)
    else:
        raise NotImplementedError(case.op)
    return _from_jax(jax.block_until_ready(out), dt)
