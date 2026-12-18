"""Layout copies of a training step removed with the same bits (2026-12-06, compiler/layout_chain.py
``choose_source_orders`` and compiler/lower.py ``Lowering._view_ends_copy``).

* The attention backward's stacked dq, dk and dv are stored in the dim order their layout readers
  view without a copy (an encoder layer: [3, S, B, H, D]); layout_chain.SOURCE_ORDER off keeps [3, B, H, S, D].
* A permute and reshape chain over an inlined elementwise value whose last reshape torch cannot view
  is stored at that reshape by the value's own kernel; lower.VIEW_STORE off stores the value and copies.

Every kernel and library step sees the tensors it saw before (shapes and strides), so the losses and
every carried value are the same bits; only copies of entries are gone."""

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_srcorder_"))

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import runtime as RT  # noqa: E402
from truestar.compiler.layout_chain import choose_source_orders, compose_layout_chains  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")
LAYOUT = ("reshape", "permute", "select", "slice", "expand")


def _tel():
    torch.manual_seed(0)
    return nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True).eval()


def _step(model, dtype=torch.bfloat16, opt=None):
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 64),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.MSE(), opt or T.AdamW(1e-3, weight_decay=0.01), params=model,
                              amp=T.AutocastPolicy(dtype))


def test_attention_grad_of_an_encoder_layer_is_stored_sequence_first():
    """Fails before: there is no choose_source_orders. After: the encoder layer's attention_grad is
    stored [3, S, B, H, D] (dims 0, 3, 1, 2, 4 of its [3, B, H, S, D] result), its attention output
    [S, B, H, D], and with the switch off nothing changes."""
    prog = compose_layout_chains(_step(_tel()).program)
    got = choose_source_orders(prog)
    ag = [n for n in got.nodes if n.op == "attention_grad"]
    assert len(ag) == 1 and ag[0].attrs.get("out_order") == [0, 3, 1, 2, 4], [n.attrs for n in ag]
    # the forward's output [B, H, S, D] stored [S, B, H, D]: its reshape to [S * B, E] is a view, and
    # it has the strides of the backward's output gradient, so the backward copies neither
    at = [n for n in got.nodes if n.op == "attention"]
    assert len(at) == 1 and at[0].attrs.get("out_order") == [2, 0, 1, 3], [n.attrs for n in at]
    assert all("out_order" not in n.attrs for n in prog.nodes)      # the input program is not edited
    from truestar.compiler import layout_chain
    layout_chain.SOURCE_ORDER = False
    try:
        assert choose_source_orders(prog) is prog
    finally:
        layout_chain.SOURCE_ORDER = True


@gpu
@pytest.mark.parametrize("order", [(0, 3, 1, 2, 4), (0, 1, 3, 2, 4), (3, 0, 1, 2, 4)])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_grad_out_order_is_the_same_bits(order, causal):
    """Fails before: attention_grad takes no out_order. After: any storage order gives the result
    stored in that order, bit for bit the contiguous one."""
    from truestar.compiler.attention_bwd import attention_grad
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, o, do = (torch.randn(2, 4, 48, 32, generator=g, device="cuda").to(torch.bfloat16) for _ in range(5))
    a = attention_grad(q, k, v, o, do, 0.125, causal)
    b = attention_grad(q, k, v, o, do, 0.125, causal, out_order=order)
    assert a.is_contiguous() and not b.is_contiguous()
    phys = b.permute(*order)
    assert phys.is_contiguous()
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def _count_copies(cs, monkeypatch, run):
    copies = []
    orig = RT.ImplStep.run

    def counted(self, env, rt):
        orig(self, env, rt)
        if self.nodes[0].op in LAYOUT:
            x, out = env[self.in_slots[0]], env[self.out]
            if out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr():
                copies.append(self.nodes[0].output.name)

    monkeypatch.setattr(RT.ImplStep, "run", counted)
    try:
        run()
    finally:
        monkeypatch.setattr(RT.ImplStep, "run", orig)
    return copies


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_encoder_layer_step_copies_less_with_the_same_bits(dtype, monkeypatch):
    """Fails before: layout_chain.SOURCE_ORDER and lower.VIEW_STORE are not read, so the step makes the
    same copies either way. After: the three dq, dk, dv copies, the in_proj gradient's copy and the
    attention output's copy are gone, and 3 AdamW steps (every kernel checked against float64 on every call) give the same
    losses and carried values bit for bit. The zero padded sum of dq, dk and dv stays a sum here
    (layout_chain.ZERO_CAT_VIEW off): as a view it would take those copies away in both builds."""
    monkeypatch.setattr("truestar.compiler.layout_chain.ZERO_CAT_VIEW", False)
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    for on in (False, True):
        monkeypatch.setattr("truestar.compiler.layout_chain.SOURCE_ORDER", on)
        monkeypatch.setattr("truestar.compiler.lower.VIEW_STORE", on)
        cs = CompiledTrainStep(_step(model, dtype), "cuda", verify="all")
        losses = []

        def run():
            for x, y in data:
                losses.append(cs(x.cuda(), y.cuda(), lr=1e-3)[0].item())
        copies = _count_copies(cs, monkeypatch, run)
        res[on] = (len(copies) // len(data), losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (c0, l0, s0), (c1, l1, s1) = res[False], res[True]
    assert c1 <= c0 - 5, (c0, c1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for k in s0:
        a, b = s0[k], s1[k]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), k


@gpu
def test_kernel_output_in_another_order_is_the_same_bits():
    """Fails before: a compiled kernel has no out_orders. After: an elementwise kernel told to store
    its output [A, B, C] in order (2, 0, 1) returns that layout with the contiguous kernel's bits."""
    from truestar import kernel as K
    from truestar.kernel import ir as kir
    a = kir.Buffer("a", (8, 12, 16), "float32")
    i, j, m = kir.Axis("i", 8), kir.Axis("j", 12), kir.Axis("m", 16)
    k = kir.Kernel("ord", [kir.Output("o", (i, j, m), kir.exp(a[i, j, m]) * 3.0, "float32")])
    x = torch.randn(8, 12, 16, device="cuda")
    plain = K.compile(k, "cuda")(a=x)
    ck = K.compile(k, "cuda")
    ck.out_orders = [[2, 0, 1]]
    got = ck(a=x)
    assert got.permute(2, 0, 1).is_contiguous() and not got.is_contiguous()
    assert torch.equal(plain.view(torch.int32), got.view(torch.int32))


def _launches(fn):
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_linear_cross_entropy_scalars_in_one_launch_same_bits(dtype, monkeypatch):
    """Fails before: fused_ce has no _ce_count. After: a mean loss's count, reciprocal, gradient
    coefficient and scale are one launch (at least 5 launches fewer) and the loss and gradients are
    the bits of the torch ops (fused_ce.CE_SCALARS off), with ignored rows and counts that do not
    divide evenly."""
    from truestar.compiler import fused_ce as FC
    assert FC._ce_count is not None
    g = torch.Generator(device="cuda").manual_seed(0)
    for n in (7, 300, 2040):
        x = torch.randn(n, 64, generator=g, device="cuda").to(dtype)
        w = (torch.randn(96, 64, generator=g, device="cuda") * 0.1).to(dtype)
        t = torch.randint(0, 96, (n,), generator=g, device="cuda")
        t[::3] = -100
        res, count = {}, {}
        for on in ("0", "1"):
            monkeypatch.setattr("truestar.compiler.fused_ce.CE_SCALARS", on != "0")
            res[on] = FC.linear_cross_entropy(x, w, None, t, "mean", -100, grads=True)
            count[on] = _launches(lambda: FC.linear_cross_entropy(x, w, None, t, "mean", -100, grads=True))
        for a, b in zip(res["0"], res["1"]):
            assert a.dtype == b.dtype and torch.equal(a, b) and torch.equal(a.view(-1).view(torch.uint8),
                                                                           b.view(-1).view(torch.uint8))
        assert count["1"] <= count["0"] - 5, count


@gpu
def test_target_range_check_in_one_launch():
    """Fails before: fused_ce has no check_targets_into. After: the flag is the torch ops' verdict,
    cleared on the first run of a call and ORed after."""
    from truestar.compiler.fused_ce import check_targets_into
    flag = torch.zeros(1, dtype=torch.bool, device="cuda")
    ok = torch.tensor([0, 5, -100, 9], device="cuda")
    bad = torch.tensor([0, 10, -100, 3], device="cuda")
    neg = torch.tensor([-1, 2], device="cuda")
    assert check_targets_into(bad, 10, -100, flag, True) and bool(flag)
    assert check_targets_into(ok, 10, -100, flag, False) and bool(flag)      # sticky within a call
    assert check_targets_into(ok, 10, -100, flag, True) and not bool(flag)   # a new call clears it
    assert check_targets_into(neg, 10, -100, flag, False) and bool(flag)
    big = torch.randint(0, 50, (5000,), device="cuda")
    assert check_targets_into(big, 50, -100, flag, True) and not bool(flag)
    big[4321] = 50
    assert check_targets_into(big, 50, -100, flag, True) and bool(flag)


def _cast_orders(prog):
    return {n.output.name: n.attrs["out_order"] for n in prog.nodes
            if n.op == "cast" and n.attrs.get("out_order") is not None}


def test_layer_norm_backward_cast_is_stored_in_its_permuted_order(monkeypatch):
    """Fails before: only attention sources take an order. After: in a batch first encoder layer's
    step, the 16 bit cast of a LayerNorm backward's output, read only by the permute to [S, B, E] and
    the merge of S with B, is stored in order (1, 0, 2); layout_chain.CAST_ORDER off keeps every cast plain."""
    prog = compose_layout_chains(_step(_tel(), opt=T.SGD(1e-3, momentum=0.9)).program)
    got = _cast_orders(choose_source_orders(prog))
    assert [1, 0, 2] in got.values(), got
    monkeypatch.setattr("truestar.compiler.layout_chain.CAST_ORDER", False)
    assert _cast_orders(choose_source_orders(prog)) == {}


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cast_stored_in_order_drops_the_permute_kernel_same_bits(dtype, monkeypatch):
    """Fails before: layout_chain.CAST_ORDER is not read, so both builds have the same kernels. After: the
    cast's kernel stores in the permuted order, the permute kernel is gone, and 3 SGD steps (every
    kernel checked against float64 on every call) give the same losses and carried values bit for bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    for on in ("0", "1"):
        monkeypatch.setattr("truestar.compiler.layout_chain.CAST_ORDER", on != "0")
        cs = CompiledTrainStep(_step(model, dtype, T.SGD(1e-3, momentum=0.9)), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[on] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["0"], res["1"]
    assert k1 < k0, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for k in s0:
        a, b = s0[k], s1[k]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), k
