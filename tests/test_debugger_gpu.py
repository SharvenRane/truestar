"""NaN and Inf provenance and splice bisection on a GPU (docs/DEBUGGER.md, "GPU rows").

On CUDA the autograd engine runs the backward pass on its own device thread, not the thread that
called backward(); the watch's dispatch mode reaches that thread through the engine's thread local
state, and each backward op is named with the node and the forward module, op and line that made it.
The forward and backward origins, the masked case and half precision overflow are checked on the
GPU here; splice tests on the GPU are in tests/test_debugger_splice.py.
"""

import inspect

import pytest
import torch
from torch import nn

import truestar.recdiff as R
from truestar.recdiff.provenance import NonfiniteWatch, describe, describe_backward

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm GPU")
DEV = "cuda"


class SqrtBlock(nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        h = self.fc(x)
        return torch.sqrt(h.abs())  # GPU_BACKWARD_LINE: finite forward, an infinite slope at h == 0


class SqrtChain(nn.Module):
    def __init__(self, dead=1, n=3, width=4):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList([SqrtBlock(width) for _ in range(n)])
        self.head = nn.Linear(width, 1)
        with torch.no_grad():
            self.layers[dead].fc.weight.zero_()
            self.layers[dead].fc.bias.zero_()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _line(marker):
    src, start = inspect.getsourcelines(SqrtBlock)
    return next(start + i for i, ln in enumerate(src) if marker in ln)


def test_cuda_backward_runs_on_the_engine_thread_and_its_origin_is_named():
    import threading

    threads = set()

    class Tap(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            threads.add(threading.get_ident())
            return g

    m = SqrtChain(dead=1).to(DEV)
    with NonfiniteWatch(m, backward=True) as w:
        Tap.apply(m(torch.randn(2, 4, device=DEV))).sum().backward()
    torch.cuda.synchronize()
    assert threads and threading.get_ident() not in threads      # the backward ran on another thread
    s = w.summary()
    assert s["output_nonfinite"] is False and describe(s) is None
    bw = s["backward"]
    o = bw["named_origin"]
    assert bw["origins_total"] == 1 and o["node"] == "SqrtBackward0" and o["kind"] == "inf"
    assert o["op"] == "aten.div.Tensor" and o["module"] == "layers.1#0" and o["forward_op"] == "sqrt"
    assert o["source"] == f"test_debugger_gpu.py:{_line('GPU_BACKWARD_LINE')}"
    assert set(bw["grads_nonfinite"]) == {"layers.0.fc.weight", "layers.0.fc.bias",
                                          "layers.1.fc.weight", "layers.1.fc.bias"}
    assert "SqrtBackward0" in describe_backward(s)


def test_cuda_masked_sqrt_gradient_names_the_forward_op():
    class Masked(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)

        def forward(self, x):
            h = self.fc(x)
            return torch.where(h > 0, torch.sqrt(h), torch.zeros_like(h)).sum()

    torch.manual_seed(1)
    m = Masked().to(DEV)
    with NonfiniteWatch(m, backward=True) as w:
        m(torch.randn(3, 4, device=DEV)).backward()
    bw = w.summary()["backward"]
    assert bw["named_origin"] is None and "fc.weight" in bw["grads_nonfinite"]
    assert bw["forward_origin"]["op"] == "aten.sqrt.default"


def test_cuda_clean_backward_has_no_origin():
    m = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.LayerNorm(8), nn.Linear(8, 1)).to(DEV)
    with NonfiniteWatch(m, backward=True) as w:
        m(torch.randn(4, 8, device=DEV)).sum().backward()
    s = w.summary()
    assert s["backward"]["ops_checked"] > 0 and s["backward"]["named_origin"] is None
    assert s["backward"]["grads_nonfinite"] == []


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_half_precision_backward_overflow_is_named(dtype):
    """exp's backward multiplies the incoming gradient by exp(x): exp(9) = 8103 is finite in the
    forward, a gradient seed of 1e4 times it (8.1e7) overflows float16 (max 65504), not bfloat16."""

    class Exp(nn.Module):
        def forward(self, x):
            return torch.exp(x).sum()

    m = Exp()
    x = torch.full((1,), 9.0, device=DEV, dtype=dtype, requires_grad=True)
    with NonfiniteWatch(m, backward=True) as w:
        m(x).backward(torch.tensor(1e4, device=DEV, dtype=dtype))
    s = w.summary()
    assert s["output_nonfinite"] is False
    o = s["backward"]["named_origin"]
    if dtype == torch.float16:
        assert o is not None and o["kind"] == "inf" and o["dtype"] == "float16", s["backward"]
        assert o["node"] == "ExpBackward0" and o["forward_op"] == "exp"
        assert not torch.isfinite(x.grad).all()
    else:
        assert o is None and torch.isfinite(x.grad).all()


def test_cuda_forward_recording_names_the_injected_nan_and_matches_the_cpu_record():
    from torch.utils._python_dispatch import TorchDispatchMode

    class NanRsqrt(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.rsqrt.default and args[0].dtype == torch.float32:
                out = torch.where(args[0] >= 1024.0, torch.full_like(out, float("nan")), out)
            return out

    class ISRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x):
            y = self.fc(x)
            return y * torch.rsqrt(1.0 + y * y)

    torch.manual_seed(0)
    model = nn.Sequential(*[ISRU() for _ in range(12)]).eval()
    with torch.no_grad():
        for layer in model:
            nn.init.normal_(layer.fc.weight, std=0.5)
        model[7].fc.weight.mul_(100.0)
    x = torch.randn(8, 16)
    names = {}
    for dev in ("cpu", DEV):
        with NanRsqrt():
            rec = R.record(model, x, device=dev)
        o = rec.nonfinite["named_origin"]
        names[dev] = (o["op"], o["module"], rec.nonfinite["origins_total"])
    assert names["cpu"] == names[DEV] == ("aten.rsqrt.default", "7#0", 1)
