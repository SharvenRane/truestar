"""Small optimizer updates of one shape (a model's biases and norm weights) written by one pointwise
kernel (Lowering._update_bundles), and a float32 reader of a LayerNorm's normalized output joined to
the norm's row program (Lowering._row_head_readers), a row sum of a kernel's own output computed
in that kernel (Lowering._row_sums_in), an RMSNorm's mean of squares computed in the kernel of
its 16 bit output (Lowering._row_groups, rowcasts), the 16 bit copies of params of one shape
in one kernel (castbundles), an elementwise reader of a product in its epilogue (epireaders), an RMSNorm backward's row
sum in the kernel that reads it (rowloads, 16 bit loads only): fewer launches, the same bits."""

import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _tel():
    torch.manual_seed(0)
    return nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True).eval()


def _step(model, dtype, opt):
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 64),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.MSE(), opt, params=model, amp=T.AutocastPolicy(dtype))


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_small_updates_of_one_shape_share_a_kernel_same_bits(dtype, opt, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=updatebundles changes nothing, so both builds have the same
    kernels. After: the encoder layer's six [64] updates (out_proj and linear2 biases, both norms'
    weights and biases) are one kernel, at least 4 launches fewer, and 3 steps (every kernel checked
    against float64 on every call) give the same losses and carried values bit for bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    for skip in ("updatebundles", ""):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        o = T.SGD(1e-3, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
        cs = CompiledTrainStep(_step(model, dtype, o), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["updatebundles"], res[""]
    assert k1 <= k0 - 4, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mse_difference_joins_the_last_norm_row_program_same_bits(dtype, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=rowreaders changes nothing. After: the MSE difference of
    the encoder layer's output (float32, read with the target) is computed in the row program of its
    last LayerNorm, one kernel fewer, and 3 SGD steps (every kernel checked against float64 on every
    call) give the same losses and carried values bit for bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    # rowchain joins the norm's centering into the same kernel by its own rule: left out on both sides
    for skip in ("rowreaders,rowchain", "rowchain"):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        cs = CompiledTrainStep(_step(model, dtype, T.SGD(1e-3, momentum=0.9)), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowreaders,rowchain"], res["rowchain"]
    assert k1 == k0 - 1, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_layer_norm_centering_joins_the_norm_row_program_same_bits(dtype, opt, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=rowchain changes nothing. After: each of the encoder layer's
    LayerNorm forwards centers its rows (the residual add and the row mean) in the row program that
    computes the variance and the normalized output, the centered rows stored once and not read
    back: a kernel fewer per joined norm (both norms of the S1 layer, 512 wide; at least the first
    of this 64 wide one), and 3 steps (every kernel checked against float64 on every call) give the
    same losses and carried values bit for bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    monkeypatch.setattr("truestar.compiler.lower.ROW_JOINS", "on")    # on whatever GPU runs the test (sm_86 only by default)
    for skip in ("rowchain", ""):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        o = T.SGD(1e-3, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
        cs = CompiledTrainStep(_step(model, dtype, o), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowchain"], res[""]
    assert k1 < k0, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_norm_backward_input_gradient_and_its_copy_join_the_row_sum_kernel_same_bits(dtype, opt, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=rowtail changes nothing. After: the last LayerNorm
    backward's input gradient (float32, for the residual) and its 16 bit copy (for the feed forward
    backward product) read the gradient's last term and that term's row sum, both in one row
    program once ``_row_sums_in`` has joined them, and are computed there, and the norm's first row
    sum joins that kernel too (``_row_producers`` run again): one kernel for the whole input
    gradient at the S1 size (three before), at least one fewer at this one, and 3 steps (every
    kernel checked against float64 on every call) give the same losses and carried values bit for
    bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    monkeypatch.setattr("truestar.compiler.lower.ROW_JOINS", "on")    # on whatever GPU runs the test (sm_86 only by default)
    for skip in ("rowtail", ""):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        o = T.SGD(1e-3, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
        cs = CompiledTrainStep(_step(model, dtype, o), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowtail"], res[""]
    assert k1 < k0, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_layer_norm_output_and_its_16_bit_copy_join_the_norm_row_program_same_bits(dtype, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=rowcopies changes nothing. After: the first LayerNorm's
    float32 output and its 16 bit copy for the feed forward product are computed in the norm's row
    program, the copy stored in vectors of 4 (ir.Output.vec), one kernel fewer, and 3 SGD steps
    (every kernel checked against float64 on every call) give the same losses and carried values bit
    for bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    # rowtail joins the pair again after _row_sums_in by the same rule: left out on both sides
    for skip in ("rowcopies,rowtail", "rowtail"):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        cs = CompiledTrainStep(_step(model, dtype, T.SGD(1e-3, momentum=0.9)), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowcopies,rowtail"], res["rowtail"]
    assert k1 == k0 - 1, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_row_sums_of_a_kernels_own_output_join_that_kernel_same_bits(dtype, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=rowsums changes nothing. After: the MSE loss's row sums of
    squares of the difference and the last LayerNorm backward's row sum of its first term are
    computed in the kernels that store the values they read, two kernels fewer, and 3 SGD steps
    (every kernel checked against float64 on every call) give the same losses and carried values bit
    for bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    # rowtail and rowchain join more into these row programs by their own rules: left out on both sides
    for skip in ("rowsums,rowtail,rowchain", "rowtail,rowchain"):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        cs = CompiledTrainStep(_step(model, dtype, T.SGD(1e-3, momentum=0.9)), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowsums,rowtail,rowchain"], res["rowtail,rowchain"]
    assert k1 == k0 - 2, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


class _RMSNet(nn.Module):
    """An RMSNorm then a linear layer: under autocast the norm writes its output in 16 bits."""

    def __init__(self, d=256):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return self.lin(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rms_norm_mean_joins_the_kernel_of_its_16_bit_output_same_bits(dtype, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=rowcasts changes nothing. After: the RMSNorm's mean of
    squares is computed in the kernel that writes the norm's 16 bit output, that output stored in
    vectors of 4 (ir.Output.vec), one kernel fewer, and 3 SGD steps (every kernel checked against
    float64 on every call) give the same losses and carried values bit for bit."""
    torch.manual_seed(0)
    model = _RMSNet()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 64, 256, generator=g), torch.randn(4, 64, 256, generator=g)) for _ in range(3)]
    res = {}
    # rowcasts is measured with rowloads left out on both sides (rowloads leaves a norm that
    # stores 16 bits alone since 2026-12-16, so this pair is rowcasts' only)
    for skip in ("rowcasts,rowloads", "rowloads"):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 64, 256),),
                                dynamic_shapes=({0: Dim("B", max=64)},))
        step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model,
                                  amp=T.AutocastPolicy(dtype))
        cs = CompiledTrainStep(step, "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowcasts,rowloads"], res["rowloads"]
    assert k1 == k0 - 1, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rowloads_leaves_a_norm_that_stores_16_bits_8_wide_alone(dtype, monkeypatch):
    """Fails before: with rowcasts left out, rowloads joined the RMSNorm forward's mean of squares to
    the kernel that writes the norm's 16 bit output 8 wide (one kernel fewer); that block sums the
    row 8 elements per thread where the mean's own kernel, reading float32 rows, sums 4 per thread
    (on an A10G the losses of _RMSStack's 3 SGD steps below differed in the last bits). After: rowloads takes 16 bit
    loads only, so the pair stays two kernels and the bits are those of rowloads left out."""
    torch.manual_seed(0)
    model = _RMSNet()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 64, 256, generator=g), torch.randn(4, 64, 256, generator=g)) for _ in range(3)]
    res = {}
    for skip in ("rowcasts,rowloads", "rowcasts"):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 64, 256),),
                                dynamic_shapes=({0: Dim("B", max=64)},))
        step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model,
                                  amp=T.AutocastPolicy(dtype))
        cs = CompiledTrainStep(step, "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowcasts,rowloads"], res["rowcasts"]
    assert k1 == k0, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


class _Stack(nn.Module):
    """Four linear layers of one shape: under autocast each weight and bias is cast to 16 bits."""

    def __init__(self, d=128):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(d, d) for _ in range(4))

    def forward(self, x):
        for lin in self.layers:
            x = torch.tanh(lin(x))
        return x


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_16_bit_copies_of_params_of_one_shape_share_a_kernel_same_bits(dtype, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=castbundles changes nothing. After: the four weights' 16 bit
    copies are one kernel and the four biases' another, 6 launches fewer, and 3 SGD steps (every
    kernel checked against float64 on every call) give the same losses and carried values bit for
    bit."""
    torch.manual_seed(0)
    model = _Stack()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 32, 128, generator=g), torch.randn(4, 32, 128, generator=g)) for _ in range(3)]
    res = {}
    for skip in ("castbundles", ""):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32, 128),),
                                dynamic_shapes=({0: Dim("B", max=64)},))
        # without weight copies (on by default for bfloat16 since 2026-12-08): with them the update
        # writes each 16 bit copy and no cast kernel is left to bundle (28 kernels either way)
        step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model,
                                  amp=T.AutocastPolicy(dtype), weight_copies=False)
        cs = CompiledTrainStep(step, "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["castbundles"], res[""]
    assert k1 == k0 - 6, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


class _SwiGLU(nn.Module):
    """A SwiGLU feed forward: down(silu(gate(x)) * up(x)), as in a Llama block."""

    def __init__(self, d=128, h=352):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_swiglu_products_compute_their_elementwise_readers_in_the_epilogue_same_bits(dtype, monkeypatch):
    """Fails before: TRUESTAR_FUSE_SKIP=epireaders changes nothing. After: ``silu(gate) * up`` is
    computed in the up projection's epilogue and the SwiGLU backward's two gradients in the epilogue
    of the down projection's data gradient, two kernels fewer, and 3 SGD steps (every kernel
    checked against float64 on every call) give the same losses and carried values bit for bit."""
    torch.manual_seed(0)
    model = _SwiGLU()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 32, 128, generator=g), torch.randn(4, 32, 128, generator=g)) for _ in range(3)]
    res = {}
    for skip in ("epireaders", ""):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32, 128),),
                                dynamic_shapes=({0: Dim("B", max=64)},))
        step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model,
                                  amp=T.AutocastPolicy(dtype))
        cs = CompiledTrainStep(step, "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["epireaders"], res[""]
    assert k1 == k0 - 2, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


class _RMSStack(nn.Module):
    """Two RMSNorm and linear layers: the second norm's backward reads the 16 bit gradient the
    first layer's product writes."""

    def __init__(self, d=256):
        super().__init__()
        self.n1, self.n2 = _RMSNet(d), _RMSNet(d)

    def forward(self, x):
        return self.n2(self.n1(x) + x)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rms_norm_stack_takes_the_same_bits_with_rowloads_on_or_off(dtype, monkeypatch):
    """TEST CHANGE 2026-12-16 (was test_rms_norm_backward_row_sum_joins_the_kernel_that_reads_it_same_bits,
    which asserted fewer kernels with rowloads on). Measured on an A10G and an L40S at fafeb5a4d,
    each variant in its own process: the two kernels rowloads removed were the two RMSNorm FORWARD
    pairs (mean of squares joined to the kernel that writes the 16 bit output 8 wide), not a
    backward row sum, and the losses differed (step 2: 0x1.55db400000000p+0 against
    0x1.55db4c0000000p+0, bfloat16, on both GPUs). It passed inside some full suite runs (state
    other tests left in the worker process; not traced further). Now rowloads takes 16 bit loads only
    (test_rowloads_leaves_a_norm_that_stores_16_bits_8_wide_alone): no rowloads join forms in this
    step, the kernel count is the same, and 3 SGD steps (every kernel checked against float64 on
    every call) give the same losses and carried values bit for bit. Fails before: the losses
    differ (A10G under pytest), or they match there and the kernel count drops (L40S under pytest)."""
    torch.manual_seed(0)
    model = _RMSStack()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 64, 256, generator=g), torch.randn(4, 64, 256, generator=g)) for _ in range(3)]
    res = {}
    # rowcasts joins the forward pair by its own rule: left out on both sides, the difference is rowloads
    for skip in ("rowcasts,rowloads", "rowcasts"):
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 64, 256),),
                                dynamic_shapes=({0: Dim("B", max=64)},))
        step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model,
                                  amp=T.AutocastPolicy(dtype))
        cs = CompiledTrainStep(step, "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[skip] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["rowcasts,rowloads"], res["rowcasts"]
    assert l0 == l1
    assert k1 == k0, (k0, k1)
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n


def test_an_output_store_vector_cap_is_part_of_the_kernel():
    """Fails before: ir.Output takes no vec. After: the cap shows in the kernel text (so in its cache
    key) and survives canonicalize; an output without one prints as before."""
    from truestar.kernel import ir as kir
    a = kir.Buffer("a", (8, 16), "float32")
    i, j = kir.Axis("i", 8), kir.Axis("j", 16)
    plain = kir.Output("o", (i, j), a[i, j] * 2.0, "bfloat16")
    capped = kir.Output("o", (i, j), a[i, j] * 2.0, "bfloat16", vec=4)
    assert "/vec" not in repr(plain) and "/vec4" in repr(capped)
    ck = kir.canonicalize(kir.Kernel("k", [capped]))[0]
    assert ck.outputs[0].vec == 4
    assert kir.canonicalize(kir.Kernel("k", [plain]))[0].outputs[0].vec == 0
