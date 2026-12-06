"""Helper for tests/test_runtime_native.py (not collected): float32 causal attention (d 64) at
several lengths through the torch free runtime (torch blocked, "native") or the torch executor
("torch"); each output is saved as OUTDIR/<N>.npy.

    python tests/_native_attn_run.py native|torch OUTDIR

TRUESTAR_SIM_T4=1 plans both paths for a simulated T4 (sm_75, 40 SMs, 64 KiB shared memory per block)
on this GPU: the runtime through its own device description (triton_launch._limits and
_cc, so its target_limits planning is what is checked); the torch path through device_limits and the
planning device's capability. The kernels still compile for and run on this GPU.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

LENGTHS = (70, 1024, 2048)


def main():
    mode, outdir = sys.argv[1], sys.argv[2]
    import _torchfree_scan as S
    if mode == "native":
        sys.meta_path.insert(0, S._BlockTorch())
    import numpy as np
    from truestar import kernel as K
    if os.environ.get("TRUESTAR_SIM_T4") == "1":
        _sim_t4(mode)
    ck = K.compile(S._attention("float32"), "cuda", tune=False)
    for n in LENGTHS:
        rs = np.random.RandomState(n)
        arrs = {k: rs.standard_normal((1, 2, n, 64)).astype("float32") for k in "qkv"}
        if mode == "native":
            from truestar.runtime import tensor as T
            from truestar.runtime.triton_launch import run_kernel_ir
            out = run_kernel_ir(ck, {k: T.from_numpy(a, "cuda") for k, a in arrs.items()})
            got = next(iter(out.values())).numpy()
        else:
            import torch
            res = ck(**{k: torch.from_numpy(a).cuda() for k, a in arrs.items()})
            got = (next(iter(res.values())) if isinstance(res, dict) else res).cpu().numpy()
        np.save(os.path.join(outdir, f"{n}.npy"), got)
    print("torch_loaded", "torch" in sys.modules)


T4 = (40, 65536, 15 * 1024 ** 3)


def _sim_t4(mode):
    from truestar.kernel import triton_backend as tb
    if mode == "native":
        from truestar.runtime import triton_launch as tl
        tl._limits = lambda dev: T4
        tl._cc = lambda dev: (7, 5)     # absent before the reviewed fix: the runtime then planned no sm_75
    else:
        tb.device_limits = lambda: T4
        tb._device_cc = lambda: (7, 5)
        if not hasattr(tb, "_TARGET_CC"):      # before the fix _sm75 read torch's current device directly
            tb._sm75 = lambda: tb._TARGET_LIMITS.get() is None


if __name__ == "__main__":
    main()
