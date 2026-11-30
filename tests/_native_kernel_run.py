"""Helper for tests/test_runtime_native.py (not collected by pytest): run real Truestar kernel IR
kernels on the GPU and save their outputs, either on the torch free runtime with torch blocked
from importing ("native") or through the existing torch executor ("torch").

    python tests/_native_kernel_run.py native OUTDIR
    python tests/_native_kernel_run.py torch OUTDIR
    python tests/_native_kernel_run.py stream OUTDIR   # torch blocked: which stream kernels use

Prints one JSON line: {"torch_loaded": bool, "cases": [...]} (stream mode: the stream handles seen).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))


class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"torch is blocked in this process (import of {name})")
        return None


def kernels():
    from truestar import kernel as K
    out = {}
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    out["softmax"] = K.kernel("softmax", [K.output("y", (i, j), K.softmax_weight(x[i, j], over=j))])
    A, B = K.sym("A"), K.sym("B")
    R = K.sym("R")
    a = K.buffer("a", (A, R))
    b = K.buffer("b", (R, B))
    ia, jb, r = K.axis("i", A), K.axis("j", B), K.axis("r", R)
    out["matmul"] = K.kernel("matmul", [K.output("c", (ia, jb), K.reduce_sum(r, a[ia, r] * b[r, jb]))])
    a16 = K.buffer("a", (A, R), dtype="float16")
    b16 = K.buffer("b", (R, B), dtype="float16")
    out["matmul_f16"] = K.kernel("matmul_f16", [K.output("c", (ia, jb), K.reduce_sum(r, a16[ia, r] * b16[r, jb]))])
    return out


CASES = [
    ("softmax", {"x": ((37, 1000), "float32")}),
    ("softmax", {"x": ((64, 128), "float32")}),
    ("matmul", {"a": ((96, 200), "float32"), "b": ((200, 72), "float32")}),
    ("matmul", {"a": ((128, 512), "float32"), "b": ((512, 64), "float32")}),
    ("matmul_f16", {"a": ((64, 256), "float16"), "b": ((256, 48), "float16")}),
]


def inputs(case_no):
    import numpy as np
    rs = np.random.RandomState(1234 + case_no)
    name, spec = CASES[case_no]
    return name, {k: rs.standard_normal(shape).astype(dt) for k, (shape, dt) in spec.items()}


def stream_check():
    """Launch a small Triton kernel through the runtime and record the stream handle Triton's
    launcher received (launch_enter_hook): it must be Truestar's stream, not the legacy default
    stream (handle 0)."""
    import numpy as np
    import triton
    import triton.language as tl
    from triton import knobs
    from truestar.runtime import cuda, tensor as T
    from truestar.runtime.triton_launch import PreparedKernel, launch, use_stream

    @triton.jit
    def add_one(x_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=m) + 1.0, mask=m)

    seen = []
    knobs.runtime.launch_enter_hook = lambda meta: seen.append(int(meta.get()["stream"]))
    dev = cuda.device(0)
    x = T.from_numpy(np.zeros(1000, np.float32), "cuda")
    launch(add_one, (8,), x, 1000, BLOCK=128)
    side = dev.new_stream()
    x.wait_on(side)
    with use_stream(side):
        add_one[(8,)](x, 1000, BLOCK=128)
    x.record(side)
    pk = PreparedKernel(add_one, (8,), [x, 1000], {"BLOCK": 128})
    pk(x.data_ptr(), 1000, stream=side)
    x.record(side)
    knobs.runtime.launch_enter_hook = None
    return {"seen": seen, "compute": dev.stream().handle, "side": side.handle,
            "values_ok": bool((x.numpy() == 3.0).all())}


def main():
    mode, outdir = sys.argv[1], sys.argv[2]
    if mode in ("native", "stream"):
        sys.meta_path.insert(0, _BlockTorch())
    if mode == "stream":
        rep = stream_check()
        rep["torch_loaded"] = "torch" in sys.modules
        print(json.dumps(rep))
        return
    import numpy as np
    from truestar import kernel as K
    ks = kernels()
    report = {"cases": []}
    for n in range(len(CASES)):
        name, arrs = inputs(n)
        ck = K.compile(ks[name], "cuda", tune=False)
        if mode == "native":
            from truestar.runtime import tensor as T
            from truestar.runtime.triton_launch import run_kernel_ir
            tin = {k: T.from_numpy(v, "cuda") for k, v in arrs.items()}
            for raw in (True, False):
                res = run_kernel_ir(ck, tin, raw=raw)
                for k, t in res.items():
                    np.save(os.path.join(outdir, f"{n}_{k}_{'raw' if raw else 'jit'}.npy"), t.numpy())
        else:
            import torch
            tin = {k: torch.from_numpy(v).cuda() for k, v in arrs.items()}
            res = ck(**tin)
            res = res if isinstance(res, dict) else {ks[name].outputs[0].name: res}
            for k, t in res.items():
                np.save(os.path.join(outdir, f"{n}_{k}_torch.npy"), t.cpu().numpy())
        report["cases"].append(name)
    report["torch_loaded"] = "torch" in sys.modules
    print(json.dumps(report))


if __name__ == "__main__":
    main()
