"""Two reductions of one loop shape computed by one kernel (2026-12-01, compiler/lower.py
_reduction_pairs). A batch norm backward sums the incoming gradient (the bias gradient) and the
gradient times the normalized input (the weight gradient) over the same axes, each in two stages:
four kernels per batch norm before, two after (the first stages read the gradient once, the second
stages are one launch), with every sum in the order it had alone, so the same bits.
TRUESTAR_FUSE_SKIP=redpairs keeps the four kernels."""

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_redpairs_"))

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


# the pairs form where the row outputs do: on CUDA (the CPU backend forms no multi output kernels)
DEVICES = ["cuda"] if _has_gpu() else []
N_NORMS = 3


class _ConvNormNet(nn.Module):
    """conv, batch norm, relu three times, then a mean over the pixels and a linear head: the
    shape of a ResNet stage, small."""

    def __init__(self):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.c2, self.n2 = nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.c3, self.n3 = nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = torch.relu(self.n1(self.c1(x)))
        x = torch.relu(self.n2(self.c2(x))) + x
        x = torch.relu(self.n3(self.c3(x)))
        return self.fc(x.mean(dim=(2, 3)))


def _net():
    torch.manual_seed(0)
    m = _ConvNormNet()
    g = torch.Generator().manual_seed(3)
    for n in (m.n1, m.n2, m.n3):      # stored statistics that are not the identity
        n.running_mean.copy_(torch.randn(n.running_mean.shape, generator=g) * 0.1)
        n.running_var.copy_(torch.rand(n.running_var.shape, generator=g) + 0.5)
    return m.eval()


def _build(model, device, pairs, monkeypatch):
    if pairs:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "normfold")    # the norm row program counts apart (below)
    else:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "redpairs,normfold")
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=model,
                            amp=T.AutocastPolicy.cuda(torch.bfloat16))
    return CompiledTrainStep(st, device, verify="all")


def _kernels(cs):
    return sum(1 for _, s in cs.cp.plan.all_steps() if s.kind == "kernel")


@pytest.mark.parametrize("device", DEVICES)
def test_batch_norm_backward_sums_pair_and_keep_the_bits(device, monkeypatch):
    """bfloat16 AMP on CUDA. Fails
    before: TRUESTAR_FUSE_SKIP=redpairs is not read and nothing pairs, so both builds
    have the same kernels. After: two kernels fewer per batch norm, and the same bits for every
    loss, gradient norm and carried tensor (parameters, momentum buffers, 16 bit weight copies)
    over 3 verified SGD momentum steps (float64 first call check on)."""
    model = _net()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 3, 16, 16, generator=g), torch.randint(0, 10, (4,), generator=g)) for _ in range(3)]
    res = {}
    for pairs in (False, True):
        cs = _build(model, device, pairs, monkeypatch)
        head = []
        for x, y in data:
            loss, norm, bad = cs(x.to(device), y.to(device), lr=0.05)
            head.append((loss.item(), norm.item(), bool(bad.item())))
        res[pairs] = (_kernels(cs), head, cs.carried_state())
    (k0, h0, s0), (k1, h1, s1) = res[False], res[True]
    assert k1 <= k0 - 2 * N_NORMS, (k0, k1)
    assert h0 == h1
    assert s0.keys() == s1.keys()
    for k in s0:
        a, b = s0[k], s1[k]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), k


class _TwinNet(nn.Module):
    """Two convolutions of one weight shape (16 x 16 x 3 x 3) next to others: their gradients'
    row flags and row sums run as one kernel (Lowering._row_bundles)."""

    def __init__(self):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.c2, self.n2 = nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.c3, self.n3 = nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16)
        self.c4, self.n4 = nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = torch.relu(self.n1(self.c1(x)))
        x = torch.relu(self.n2(self.c2(x))) + x
        x = torch.relu(self.n3(self.c3(x))) + x
        x = torch.relu(self.n4(self.c4(x)))
        return self.fc(x.mean(dim=(2, 3)))


def _run(model, device, skip, monkeypatch, data):
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=model,
                            amp=T.AutocastPolicy.cuda(torch.bfloat16))
    cs = CompiledTrainStep(st, device, verify="all")
    head = []
    for x, y in data:
        loss, norm, bad = cs(x.to(device), y.to(device), lr=0.05)
        head.append((loss.item(), norm.item(), bool(bad.item())))
    multi = [s for _, s in cs.cp.plan.all_steps() if s.kind == "kernel"]
    return _kernels(cs), head, cs.carried_state(), multi


@pytest.mark.parametrize("device", DEVICES)
def test_monitor_tail_pairs_and_row_bundles_keep_the_bits(device, monkeypatch):
    """bfloat16 AMP on CUDA, SGD momentum, 3 verified steps (float64 first call check on). The
    monitor's flag and sum of one row length are one kernel (the scalar chains pair in
    _reduction_pairs), and the row flags and row sums of the two 16 x 144 convolution gradients
    are one kernel (_row_bundles). Fails before: TRUESTAR_FUSE_SKIP=rowbundles is not read and
    the scalar chains do not pair, so the counts do not drop. After: fewer kernels with each part,
    and every loss, gradient norm, flag and carried tensor bitwise equal with both parts off."""
    torch.manual_seed(0)
    model = _TwinNet().eval()
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(4, 3, 16, 16, generator=g), torch.randint(0, 10, (4,), generator=g)) for _ in range(3)]
    k_off, h_off, s_off, _ = _run(model, device, "redpairs,rowbundles,normfold", monkeypatch, data)
    k_rp, h_rp, s_rp, _ = _run(model, device, "rowbundles,normfold", monkeypatch, data)
    k_on, h_on, s_on, _ = _run(model, device, "normfold", monkeypatch, data)
    # the batch norm pairs (2 per norm) and at least one monitor length pair
    assert k_rp <= k_off - 2 * 4 - 1, (k_off, k_rp)
    assert k_on <= k_rp - 1, (k_rp, k_on)
    assert h_off == h_rp == h_on
    for s in (s_rp, s_on):
        assert s_off.keys() == s.keys()
        for k in s_off:
            a, b = s_off[k], s[k]
            assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                      b.view(torch.uint8) if b.dim() else b), k


# the first stages as a pair of their own (the norm row program takes them otherwise, _split_rows)
PAIRS_ONLY = {"TRUESTAR_FUSE_SKIP": "normfold"}


def test_a_stored_value_is_never_paired_with_an_unstored_partial():
    """the runtime checks a kernel of several outputs with each IR value's own bound,
    but carries the head's bound to its reader when the head stores no IR value; a stored value
    next to an unstored partial sum would skip its float64 check. same_storage refuses such a
    member list (pairs and bundles), and _fuse raises if one reaches it: here a batch norm's paired
    first stages (no IR value) are forced into one group with a monitor row pair (IR values)."""
    from types import SimpleNamespace as NS
    from truestar.compiler import lower as LW
    from truestar.ir.core import IRError
    import test_view_fusion as V

    assert LW.same_storage([NS(value=1), NS(value=2)]) and LW.same_storage([NS(value=None), NS(value=None)])
    assert not LW.same_storage([NS(value=1), NS(value=None)])

    model = _net()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=model,
                            amp=T.AutocastPolicy.cuda(torch.bfloat16))
    V._specs(st, env=PAIRS_ONLY)       # the CUDA plan forms without a GPU (planning only)
    orig = LW.Lowering._row_bundles
    forced = []

    def mixed(self, mat, groups, rowpos, runs_at):
        orig(self, mat, groups, rowpos, runs_at)
        bare = next(h for h, (ids, outs) in groups.items() if all(self.lvs[x].value is None for x in outs))
        held = next(h for h, (ids, outs) in groups.items() if len(outs) == 2 and h != bare
                    and all(self.lvs[x].value is not None and self.lvs[x].kind in "fb" for x in outs)
                    and all(self.lvs[x].heavy for x in outs))
        ids, outs = groups.pop(held)
        groups[bare] = (groups[bare][0] + ids, groups[bare][1] + outs)
        forced.append((bare, held))

    LW.Lowering._row_bundles = mixed
    try:
        with pytest.raises(IRError, match="same_storage"):
            V._specs(st, env=PAIRS_ONLY)
    finally:
        LW.Lowering._row_bundles = orig
    assert forced


class _PixelNet(nn.Module):
    """Batch norms over channels of 14 x 14 (196 pixels, a masked lane), 7 x 7 (49) and 72 x 72
    pixels (5184, more than one block: the looped row program)."""

    def __init__(self):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(3, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4)
        self.c2, self.n2 = nn.Conv2d(4, 8, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(8)
        self.c3, self.n3 = nn.Conv2d(8, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8)
        self.fc = nn.Linear(8, 10)

    def forward(self, x):
        x = torch.relu(self.n1(self.c1(x)))
        x = torch.relu(self.n2(self.c2(x)))
        x = torch.relu(self.n3(self.c3(x))) + x
        return self.fc(x.mean(dim=(2, 3)))


def _relu_backward_stores(cs):
    """Stored relu backwards ``where(x > 0, g, 0)`` (a where on a ``gt`` mask) over an image
    (rank 4): values the plan's kernels write, counted per value, so one stored next to another
    value in a kernel with several outputs counts too. A momentum update's where on the first
    step flag is not one."""
    out = 0
    for _, s in cs.cp.plan.all_steps():
        spec = getattr(s, "spec", None)
        if s.kind != "kernel" or spec is None:
            continue
        for lv in (spec.roots or [spec.root]):
            if lv.node is not None and lv.node.op == "where" and lv.shape is not None and len(lv.shape) == 4 \
                    and any(a.node is not None and a.node.op == "gt" for a in lv.args):
                out += 1
    return out


def _pixel_run(model, device, skip, monkeypatch, data, size):
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, size, size),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=model,
                            amp=T.AutocastPolicy.cuda(torch.bfloat16))
    cs = CompiledTrainStep(st, device, verify="all")
    head = []
    for x, y in data:
        loss, norm, bad = cs(x.to(device), y.to(device), lr=0.05)
        head.append((loss.item(), norm.item(), bool(bad.item())))
    # row programs that write first stage sums (no IR value) next to an output over every element
    split = [s for _, s in cs.cp.plan.all_steps() if s.kind == "kernel" and getattr(s, "spec", None) is not None
             and s.spec.rows and any(r.value is None for r in s.spec.rows)]
    return _kernels(cs), head, cs.carried_state(), len(split), _relu_backward_stores(cs)


@pytest.mark.parametrize("size", [14, 72])
@pytest.mark.parametrize("device", DEVICES)
def test_norm_input_gradient_and_first_stage_sums_are_one_kernel(device, size, monkeypatch):
    """bfloat16 AMP on CUDA, SGD momentum, 3 verified steps (float64 first call check on). Each
    batch norm backward with stored statistics writes its input gradient and the first stages of
    its bias and weight gradients (sums over each channel's H * W pixels) from one row program
    whose lane runs over H * W (Lowering._split_rows, triton_backend._lane_split), and its second
    stages stay one kernel (_reduction_pairs over the row program's sums); the relu backward the
    three read is computed in that program, not stored (Lowering._fold_inline). Fails before:
    TRUESTAR_FUSE_SKIP=normfold and foldinline are not read and no row program forms, so the
    counts are equal. After: one kernel fewer per norm with the row program; with the relu
    backward inside, no kernel writes a relu backward (one per norm is stored with foldinline
    off) and the step has fewer kernels; and every loss, gradient norm, flag and carried tensor
    bitwise equal with both parts off. The relu backward is counted as a stored value, not as a
    kernel: with a 16 bit batch norm result (AutocastPolicy low_result_ops) the mean's gradient
    is a 16 bit broadcast that the row programs do not compute (Lowering._broadcast_rounding): a
    kernel of its own with foldinline on, computed in the stored relu backwards with it off, so
    the kernel difference is 2 here, not 3."""
    torch.manual_seed(0)
    model = _PixelNet()
    g = torch.Generator().manual_seed(7)
    for n in (model.n1, model.n2, model.n3):      # stored statistics that are not the identity
        n.running_mean.copy_(torch.randn(n.running_mean.shape, generator=g) * 0.1)
        n.running_var.copy_(torch.rand(n.running_var.shape, generator=g) + 0.5)
    model.eval()
    data = [(torch.randn(3, 3, size, size, generator=g), torch.randint(0, 10, (3,), generator=g)) for _ in range(3)]
    k_off, h_off, s_off, n_off, w_off = _pixel_run(model, device, "normfold", monkeypatch, data, size)
    k_mid, h_mid, s_mid, n_mid, w_mid = _pixel_run(model, device, "foldinline", monkeypatch, data, size)
    k_on, h_on, s_on, n_on, w_on = _pixel_run(model, device, "", monkeypatch, data, size)
    assert (n_off, n_mid, n_on) == (0, 3, 3)
    assert k_mid <= k_off - 3 and k_on <= k_mid - 2, (k_off, k_mid, k_on)
    # each norm's relu backward is stored with the fold off and computed in its row program with
    # it on: no kernel writes one
    assert w_mid >= 3 and w_on == 0, (w_off, w_mid, w_on)
    assert h_off == h_mid == h_on
    for s in (s_mid, s_on):
        assert s_off.keys() == s.keys()
        for k in s_off:
            a, b = s_off[k], s[k]
            assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                      b.view(torch.uint8) if b.dim() else b), k
