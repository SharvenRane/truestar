"""Two batch norms over one incoming gradient: one row program (compiler/lower.py _norm_twins).

A resnet block with a downsample branch adds the main path's second batch norm and the downsample
batch norm, so in the backward both read one gradient g. _split_rows made one row program over
(B, C) rows of H * W pixels that writes the four first stage sums of both and the input gradient
of one; the input gradient of the other (g * weight / sqrt(var + eps)) was a pointwise kernel of
its own that read g again. It is now a second output of the row program: one launch and one
float32 read of g fewer per such block (resnet18: layers 2, 3 and 4). Each output is computed on
its own loads, as in its own kernel, so the bits stay; the GPU tests compare whole train steps
with the part on and off (TRUESTAR_FUSE_SKIP=normtwin)."""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
import tempfile
import warnings
from pathlib import Path

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar.kernel import compiler as kcompiler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    elif t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return t.reshape(-1).numpy().tobytes()


class _DownBlock(torch.nn.Module):
    """A stem conv, then a resnet basic block with a stride 2 downsample branch."""

    def __init__(self, c):
        super().__init__()
        nn = torch.nn
        self.c0 = nn.Conv2d(3, c, 3, padding=1, bias=False)
        self.c1, self.n1 = nn.Conv2d(c, 2 * c, 3, 2, 1, bias=False), nn.BatchNorm2d(2 * c)
        self.c2, self.n2 = nn.Conv2d(2 * c, 2 * c, 3, 1, 1, bias=False), nn.BatchNorm2d(2 * c)
        self.dc, self.dn = nn.Conv2d(c, 2 * c, 1, 2, bias=False), nn.BatchNorm2d(2 * c)
        self.fc = nn.Linear(2 * c, 10)

    def forward(self, x):
        x = self.c0(x)
        y = torch.relu(self.n1(self.c1(x)))
        y = torch.relu(self.n2(self.c2(y)) + self.dn(self.dc(x)))
        return self.fc(y.mean(dim=(2, 3)))


def _model(c, seed=0):
    torch.manual_seed(seed)
    m = _DownBlock(c)
    g = torch.Generator().manual_seed(seed + 1)
    for n in (m.n1, m.n2, m.dn):
        n.running_mean.copy_(torch.randn(n.running_mean.shape, generator=g) * 0.1)
        n.running_var.copy_(torch.rand(n.running_var.shape, generator=g) + 0.5)
    return m.eval()


def _step(model, size, amp, opt="sgd"):
    from torch.export import Dim
    from truestar import ir, train as T
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, size, size),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    kw = {"amp": T.AutocastPolicy.cuda(torch.bfloat16)} if amp else {}
    o = T.SGD(0.05, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
    return T.build_train_step(prog, T.CrossEntropy(), o, params=model, **kw)


def _kernel_diff():
    spec = importlib.util.spec_from_file_location("kernel_diff_norm_twins", ROOT / "scripts" / "kernel_diff.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _row_programs(size, amp):
    """[(outputs over [B, C, H, W], first stage sums)] of every row program of the block's
    backward, and the number of kernel steps, lowered for "cuda" on the host (no GPU)."""
    from truestar.compiler import runtime
    KD = _kernel_diff()
    st = _step(_model(8), size, amp)
    out, kernels = [], 0
    with warnings.catch_warnings(), KD.Capture():
        warnings.simplefilter("ignore")
        opts = KD._host_options("bfloat16" if amp else "float32", **({"mixed": True} if amp else {}))
        cp = runtime.CompiledProgram(st.program, opts)
        for _, s in KD._walk(cp.plan):
            ck = getattr(s, "ck", None)
            if s.kind != "kernel" or ck is None or not hasattr(ck, "kernel"):
                continue
            kernels += 1
            outs = ck.kernel.outputs
            full = [o for o in outs if len(o.axes) == 4 and all(str(a.size) != "1" for a in o.axes[2:])]
            rows = [o for o in outs if len(o.axes) == 4 and all(str(a.size) == "1" for a in o.axes[2:])]
            if full and rows:
                out.append((len(full), len(rows)))
    return out, kernels


@pytest.mark.parametrize("amp", [True, False], ids=["bf16_amp", "fp32"])
def test_the_downsample_input_gradient_is_an_output_of_the_row_program(amp, monkeypatch):
    """The row program of the two batch norms over one gradient writes both input gradients and
    the four first stage sums; with the part off it writes one input gradient and the other is
    a kernel of its own."""
    monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    on, k_on = _row_programs(16, amp)
    assert (2, 4) in on, on
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "normtwin")
    off, k_off = _row_programs(16, amp)
    assert (2, 4) not in off and (1, 4) in off, off
    assert k_on == k_off - 1


def _run(model, size, amp, opt, data, twin, monkeypatch):
    from truestar.train.compiled import CompiledTrainStep
    if twin:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "normtwin")
    with kcompiler._lock:
        kcompiler._memory.clear()
    cs = CompiledTrainStep(_step(model, size, amp, opt), "cuda", verify="all")
    head = []
    for x, y in data:
        loss, norm, bad = cs(x.cuda(), y.cuda(), lr=0.05 if opt == "sgd" else 1e-3)
        head.append((_bits(loss), _bits(norm), bool(bad.item())))
    twins = 0
    for _, s in cs.cp.plan.all_steps():
        ck = getattr(s, "ck", None)
        if s.kind == "kernel" and hasattr(ck, "kernel"):
            full = [o for o in ck.kernel.outputs if len(o.axes) == 4 and all(str(a.size) != "1" for a in o.axes[2:])]
            rows = [o for o in ck.kernel.outputs if len(o.axes) == 4 and all(str(a.size) == "1" for a in o.axes[2:])]
            twins += len(full) == 2 and len(rows) == 4
    return head, cs.carried_state(), twins


@gpu
@pytest.mark.parametrize("size,c", [(28, 16), (56, 8), (14, 32), (160, 4)])
@pytest.mark.parametrize("amp,opt", [(True, "sgd"), (True, "adamw"), (False, "sgd")],
                         ids=["bf16_amp_sgd", "bf16_amp_adamw", "fp32_sgd"])
def test_gpu_one_row_program_for_two_norms_keeps_the_bits_of_a_train_step(size, c, amp, opt, monkeypatch):
    """Every loss, gradient norm, flag and carried tensor of 3 train steps verified against
    float64 on every call is bitwise equal with the part on and off. Sizes: the single pass row
    program (14 x 14 to 28 x 28 pixels after the stride) and the looped one (80 x 80 = 6400 pixels)."""
    model = _model(c)
    g = torch.Generator().manual_seed(size)
    data = [(torch.randn(8, 3, size, size, generator=g), torch.randint(0, 10, (8,), generator=g))
            for _ in range(3)]
    h_off, s_off, t_off = _run(model, size, amp, opt, data, False, monkeypatch)
    h_on, s_on, t_on = _run(model, size, amp, opt, data, True, monkeypatch)
    assert t_off == 0 and t_on == 1, (t_off, t_on)
    assert h_off == h_on
    assert s_off.keys() == s_on.keys()
    for k in s_off:
        assert _bits(s_off[k]) == _bits(s_on[k]), k
