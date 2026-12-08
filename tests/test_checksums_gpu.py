"""The GPU half of the per call checksums and tripwires (docs/CHECKSUMS.md, plan 0.4 insert 11b).
Owed rows in OWED_GPU.md ("Checksums and tripwires"). Skips without CUDA (ROCm builds report CUDA
too).

TRUESTAR_OWED_OUT=file.json writes the measured cost."""

import json
import os
import statistics
import time

import pytest
import torch

from truestar.kernel import checksums as CS

OWED = "owed: needs a CUDA or ROCm GPU (OWED_GPU.md, Checksums and tripwires)"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason=OWED)


def _model():
    import torch.nn as nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(256)
            self.l1 = nn.Linear(256, 1024)
            self.l2 = nn.Linear(1024, 256, bias=False)

        def forward(self, x):
            h = self.l1(self.ln(x))
            return torch.softmax(self.l2(torch.tanh(h)), dim=-1), h

    torch.manual_seed(0)
    return M()


def test_gemm_check_on_the_device():
    """The check runs on the GPU tensors (no host copy of A, B or C): a float32 cuBLAS GEMM with TF32
    off passes, the same with TF32 on passes when told, an exponent flip is located."""
    g = torch.Generator().manual_seed(0)
    A = torch.randn(1, 512, 768, generator=g).cuda()
    B = torch.randn(1, 768, 384, generator=g).cuda()
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        C = A @ B
        assert not CS.gemm_check(A, B, C).breach
        torch.backends.cuda.matmul.allow_tf32 = True
        C32 = A @ B
        assert not CS.gemm_check(A, B, C32, tf32=True).breach
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    C2 = C.clone()
    C2.view(torch.int32)[0, 100, 200] ^= (1 << 29)
    r = CS.gemm_check(A, B, C2)
    assert r.breach and r.located == (0, 100, 200)


def test_compiled_cuda_program_checked_without_a_bit_change(monkeypatch):
    from truestar import ir
    from truestar.compiler import compile_program

    m = _model()
    x = torch.randn(64, 256, generator=torch.Generator().manual_seed(1))
    prog = ir.import_module(m, (x,))
    monkeypatch.delenv("TRUESTAR_CHECKSUMS", raising=False)
    cp0 = compile_program(prog, "cuda", "float32")
    ref = [cp0([(x * (k + 1)).cuda()]) for k in range(3)]
    monkeypatch.setenv("TRUESTAR_CHECKSUMS", "all")
    CS.reset_total()
    cp = compile_program(prog, "cuda", "float32")
    got = [cp([(x * (k + 1)).cuda()]) for k in range(3)]
    for a, b in zip(ref, got):
        for u, v in zip(a, b):
            assert torch.equal(u.view(torch.int32), v.view(torch.int32))
    t = CS.total()
    assert not t["breaches"] and sum(t["checked"].values()) > 0, (t, CS.coverage(cp))


def test_cost_measurement(monkeypatch):
    """A measurement, no bound: one forward call of the model at batch 4096 with the switch off and
    with all, median of 20 calls each, interleaved."""
    from truestar import ir
    from truestar.compiler import compile_program

    m = _model()
    x = torch.randn(4096, 256, generator=torch.Generator().manual_seed(2)).cuda()
    cp = compile_program(ir.import_module(m, (x.cpu(),)), "cuda", "float32")
    cp([x])
    times = {"off": [], "all": []}
    for _ in range(20):
        for mode in ("off", "all"):
            monkeypatch.setenv("TRUESTAR_CHECKSUMS", mode)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cp([x])
            torch.cuda.synchronize()
            times[mode].append(time.perf_counter() - t0)
    row = {k: statistics.median(v) for k, v in times.items()}
    row["overhead"] = row["all"] / row["off"] - 1
    row["coverage"] = {k: len(v) for k, v in CS.coverage(cp).items()}
    out = os.environ.get("TRUESTAR_OWED_OUT")
    if out:
        with open(out, "w") as f:
            json.dump({"device": torch.cuda.get_device_name(0), "checksums": row}, f, indent=1)
    print("checksums cost:", row)
    assert row["off"] > 0
