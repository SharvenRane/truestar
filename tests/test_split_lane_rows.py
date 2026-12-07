"""Rows per program of a split lane batch norm backward (triton_backend.split_lane_rows).

A batch norm backward in eval form is a row program over (B, C) rows of H * W pixels
(triton_backend._lane_split): two sums per row and the input gradient over the row. Single pass
row reductions took 4096 elements per program, 16 rows of 196 pixels for resnet18's layer 3, and
that kernel ran at 260 GB/s on an L40S. It now takes SPLIT_LANE_ELEMS elements per program where
the rows per program provably do not change a row's sums (each row has the same layout on the
threads and warps for every BR), and the former BR elsewhere (7 x 7 pixels, where the measured
bits do follow BR). The GPU tests compare the bits of whole train steps with the rule on and off."""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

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


class _Block(torch.nn.Module):
    """conv, batch norm, ReLU, conv, batch norm, residual add, ReLU: a resnet basic block whose
    backward has the two batch norm backward shapes of resnet18 (with and without the ReLU mask)."""

    def __init__(self, c):
        super().__init__()
        nn = torch.nn
        self.c0 = nn.Conv2d(3, c, 3, padding=1, bias=False)
        self.c1, self.n1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.n2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.fc = nn.Linear(c, 10)

    def forward(self, x):
        x = self.c0(x)
        y = torch.relu(self.n1(self.c1(x)))
        y = torch.relu(self.n2(self.c2(y)) + x)
        return self.fc(y.mean(dim=(2, 3)))


def _model(c, seed=0):
    torch.manual_seed(seed)
    m = _Block(c)
    g = torch.Generator().manual_seed(seed + 1)
    for n in (m.n1, m.n2):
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
    spec = importlib.util.spec_from_file_location("kernel_diff_split_lane", ROOT / "scripts" / "kernel_diff.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _split_plans(size, amp):
    """(H * W, plan, default config at batch 32) of every single pass split lane kernel of the
    block's train step, lowered for "cuda" on the host (scripts/kernel_diff.py, no GPU needed)."""
    from truestar.compiler import runtime
    KD = _kernel_diff()
    st = _step(_model(16), size, amp)
    out = []
    with warnings.catch_warnings(), KD.Capture():
        warnings.simplefilter("ignore")
        opts = KD._host_options("bfloat16" if amp else "float32", **({"mixed": True} if amp else {}))
        cp = runtime.CompiledProgram(st.program, opts)
        for _, s in KD._walk(cp.plan):
            ck = getattr(s, "ck", None)
            if s.kind != "kernel" or ck is None or not hasattr(ck, "kernel"):
                continue
            k = kir.canonicalize(ck.kernel)[0]
            p = tb.plan(k)
            if getattr(p, "lane_split", None):
                env = {n: 32 for n in tb.batch_symbols(p)} | {n: 32 for n in KD._symbols(k)}
                out.append((p.rsize, p, tb.default_config(p, env)))
    return out


@pytest.mark.parametrize("amp", [True, False], ids=["bf16_amp", "fp32"])
def test_a_batch_norm_backward_row_program_takes_1024_elements_per_program(amp):
    """The batch norm backward kernels of a basic block (with and without the ReLU mask): at
    14 x 14 pixels (BC 256, 4 warps) 4 rows per program (was 16), at 28 x 28 (BC 1024) one row (was
    4), at 56 x 56 (BC 4096, 8 warps) one row as before; at 7 x 7 (BC 64, 4 warps) 16 rows as before,
    because there the bits follow BR."""
    want = {14: (256, 4), 28: (1024, 1), 56: (4096, 1), 7: (64, 16)}
    for size, (bc, br) in want.items():
        plans = _split_plans(size, amp)
        assert len(plans) >= 2, (size, plans)      # the masked and the unmasked batch norm backward
        for rsize, p, cfg in plans:
            assert rsize == size * size
            assert tb.config_kind(p, {}) == "tile_single"
            assert cfg["BR"] == br, (size, cfg)
            assert cfg["num_warps"] == (8 if bc >= 2048 else 4)


def test_split_lane_rows_rule():
    """The rule itself: the run of consecutive addresses of a lane over H * W is the largest power
    of two dividing W (at most 16), and BR moves only where BC holds 32 * warps * that run."""
    def plan(w):
        return NS(lane_split=(kir.axis("h", 3), kir.axis("w", w)))
    assert tb.split_lane_rows(plan(14), 256, 4) == 4
    assert tb.split_lane_rows(plan(28), 1024, 4) == 1
    assert tb.split_lane_rows(plan(56), 4096, 8) == 1
    assert tb.split_lane_rows(plan(7), 64, 4) is None          # 64 < 32 * 4
    assert tb.split_lane_rows(plan(14), 128, 4) is None        # 128 < 32 * 4 * 2
    assert tb.split_lane_rows(plan(12), 256, 4) is None        # 256 < 32 * 4 * 4
    assert tb.split_lane_rows(plan(12), 512, 4) == 2
    assert tb.split_lane_rows(plan(112), 2048, 8) is None      # 2048 < 32 * 8 * 16
    assert tb.split_lane_rows(NS(lane_split=()), 256, 4) is None
    assert tb.split_lane_rows(NS(), 256, 4) is None


def test_other_single_pass_row_reductions_keep_their_rows_per_program():
    """A row reduction whose lane is one axis (a softmax or layer norm row of 196) keeps BR 16."""
    r, l = kir.axis("r", 4096), kir.axis("l", 196)
    a = kir.buffer("a", (4096, 196), "float32")
    x = kir.Load(a, (r, l))
    k = kir.kernel("rows", [kir.output("y", (r, l), x / kir.Reduce("sum", l, x), "float32")])
    p = tb.plan(kir.canonicalize(k)[0])
    assert not p.lane_split
    assert tb.default_config(p, {})["BR"] == 16


def _run(model, size, amp, opt, data, rule, monkeypatch):
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.setattr(tb, "SPLIT_LANE_BR", rule)
    with kcompiler._lock:
        kcompiler._memory.clear()
    cs = CompiledTrainStep(_step(model, size, amp, opt), "cuda", verify="all")
    head = []
    for x, y in data:
        loss, norm, bad = cs(x.cuda(), y.cuda(), lr=0.05 if opt == "sgd" else 1e-3)
        head.append((_bits(loss), _bits(norm), bool(bad.item())))
    brs = []
    for _, s in cs.cp.plan.all_steps():
        ck = getattr(s, "ck", None)
        p = getattr(getattr(ck, "art", None), "plan", None)
        if s.kind == "kernel" and getattr(p, "lane_split", None):
            brs += [c.get("BR") for _, c, _ in ck.launch_configs()]
    return head, cs.carried_state(), brs


@gpu
@pytest.mark.parametrize("size,c", [(14, 32), (28, 16), (7, 64), (12, 16)])
@pytest.mark.parametrize("amp,opt", [(True, "sgd"), (True, "adamw"), (False, "sgd")],
                         ids=["bf16_amp_sgd", "bf16_amp_adamw", "fp32_sgd"])
def test_gpu_rows_per_program_keep_the_bits_of_a_train_step(size, c, amp, opt, monkeypatch):
    """Every loss, gradient norm, flag and carried tensor (weights, momenta, moments) of 3 train
    steps verified against float64 on every call is bitwise equal with the rule on and off, at batch
    32; where the rule applies the batch norm backward kernels ran another BR."""
    model = _model(c)
    g = torch.Generator().manual_seed(size)
    data = [(torch.randn(32, 3, size, size, generator=g), torch.randint(0, 10, (32,), generator=g))
            for _ in range(3)]
    h_off, s_off, br_off = _run(model, size, amp, opt, data, False, monkeypatch)
    h_on, s_on, br_on = _run(model, size, amp, opt, data, True, monkeypatch)
    assert br_off and br_on
    if size in (14, 28):
        assert br_on != br_off, (br_off, br_on)
    else:
        assert br_on == br_off
    assert h_off == h_on
    assert s_off.keys() == s_on.keys()
    for k in s_off:
        assert _bits(s_off[k]) == _bits(s_on[k]), k
