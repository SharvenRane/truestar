"""Optimizer updates of params of one shape in one kernel (2026-12-06, compiler/lower.py
_update_bundles). A ResNet-18 step updated each of its 40 batch norm weights and biases in a kernel
of its own (64 to 512 elements each, launch bound); bundled, one kernel per channel count. Every
output is elementwise over one shape, so each element has the bits it had in its own kernel.
TRUESTAR_FUSE_SKIP=updbundles keeps the kernels apart."""

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_updbundles_resnet_"))

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cuda"] if _has_gpu() else []


class _Net(nn.Module):
    """Three batch norms of 16 channels (6 params of shape [16]) and two 16 x 16 x 3 x 3
    convolutions, next to params of other shapes."""

    def __init__(self):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.c2, self.n2 = nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.c3, self.n3 = nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = torch.relu(self.n1(self.c1(x)))
        x = torch.relu(self.n2(self.c2(x))) + x
        x = torch.relu(self.n3(self.c3(x))) + x
        return self.fc(x.mean(dim=(2, 3)))


def _tails(cs):
    from truestar.compiler.runtime import ConvTailStep
    return len([s for _, s in cs.cp.plan.all_steps() if isinstance(s, ConvTailStep) and s.conv is not None])


def _run(device, opt, amp, skip, monkeypatch, data, tail="0", out=None):
    # lower.CONV_TAIL off: the bundles alone, as counted below; a momentum update of a native conv
    # weight gradient otherwise runs in that gradient's last pass (runtime.ConvTailStep), not bundled
    monkeypatch.setattr("truestar.compiler.lower.CONV_TAIL", tail != "0")
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    torch.manual_seed(0)
    model = _Net().eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    o = T.SGD(0.05, momentum=0.9) if opt == "sgd" else T.AdamW(0.01, weight_decay=0.01)
    st = T.build_train_step(prog, T.CrossEntropy(), o, params=model,
                            amp=T.AutocastPolicy.cuda(torch.bfloat16) if amp else None)
    cs = CompiledTrainStep(st, device, verify="all")
    head = []
    for x, y in data:
        loss, norm, bad = cs(x.to(device), y.to(device), lr=0.05 if opt == "sgd" else 0.01)
        head.append((loss.item(), norm.item(), bool(bad.item())))
    kernels = [s for _, s in cs.cp.plan.all_steps() if s.kind == "kernel"]
    if out is not None:
        out.append(_tails(cs))
    return len(kernels), head, cs.carried_state()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("opt,amp", [("sgd", True), ("adamw", True), ("sgd", False)])
def test_updates_of_one_shape_share_a_kernel_and_keep_the_bits(device, opt, amp, monkeypatch):
    """3 verified steps (float64 first call check on). Fails before: TRUESTAR_FUSE_SKIP=updbundles
    is not read and no update joins another, so both builds have the same kernels. After: the six
    batch norm updates are one kernel (5 fewer) and the two convolution weight updates one more
    (at least 6 fewer in all), with every loss, gradient norm, flag and carried tensor (params,
    optimizer state) bitwise equal to the build with the kernels apart."""
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(4, 3, 16, 16, generator=g), torch.randint(0, 10, (4,), generator=g)) for _ in range(3)]
    k_off, h_off, s_off = _run(device, opt, amp, "updbundles", monkeypatch, data)
    k_on, h_on, s_on = _run(device, opt, amp, "", monkeypatch, data)
    assert k_on <= k_off - 6, (k_off, k_on)
    assert h_off == h_on
    assert s_off.keys() == s_on.keys()
    for k in s_off:
        a, b = s_off[k], s_on[k]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), k


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("opt,amp", [("sgd", True), ("adamw", True), ("sgd", False)])
def test_conv_tails_and_bundles_together(device, opt, amp, monkeypatch):
    """With the conv tails on (the default): an SGD momentum update of each of the 3 conv weights
    runs in its gradient's last pass (3 ConvTailSteps), the other updates still bundle (at least
    5 fewer kernels: the six batch norm updates in one), and the launches left (kernels less the
    tails) are fewer than with the tails off and the conv updates bundled. Any other update
    (AdamW) is no tail and bundles exactly as with the tails off: an update moved for a tail the
    runtime then refuses lost its bundle (35 to 36 kernels, 0 tails). Every loss, gradient norm,
    flag and carried tensor bitwise equal to the tails off build."""
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(4, 3, 16, 16, generator=g), torch.randint(0, 10, (4,), generator=g)) for _ in range(3)]
    t_off, t_on = [], []
    k_base, h_base, s_base = _run(device, opt, amp, "", monkeypatch, data, "0")
    k_off, _, _ = _run(device, opt, amp, "updbundles", monkeypatch, data, "1", t_off)
    k_on, h_on, s_on = _run(device, opt, amp, "", monkeypatch, data, "1", t_on)
    if opt == "sgd":
        assert t_off == t_on == [3], (t_off, t_on)
        assert k_on <= k_off - 5, (k_off, k_on)
        assert k_on - t_on[0] < k_base, (k_base, k_on, t_on)
    else:
        assert t_on == [0] and k_on == k_base, (k_base, k_on, t_on)
    assert h_base == h_on
    assert s_base.keys() == s_on.keys()
    for k in s_base:
        a, b = s_base[k], s_on[k]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), k
