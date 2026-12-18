"""The attention backward's dq, dk and dv summed into zero padded pieces of one tensor (the gradient of
a fused in projection split three ways) are read as a view of the stacked result
(layout_chain.merge_zero_cats); the attention backward stores +0.0 for -0.0 there
(attention_grad(pos_zero=True)), the entries the zero padded sum has, so the step keeps its bits."""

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
from truestar.compiler import attention_bwd  # noqa: E402
from truestar.compiler import layout_chain as LC  # noqa: E402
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


def _step(model, dtype=torch.bfloat16, opt=None):
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 64),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.MSE(), opt or T.SGD(1e-3, momentum=0.9), params=model,
                              amp=T.AutocastPolicy(dtype))


def _ops(prog, op):
    return [n for n in prog.nodes if n.op == op]


def test_encoder_layer_in_projection_gradient_becomes_a_view_of_the_stacked_result(monkeypatch):
    """Fails before: there is no merge_zero_cats. After: the encoder layer's three zero padded cats
    and their sum are gone, the attention_grad node stores +0.0 for -0.0, its result is stored
    [S, B, 3, H, D] so the in projection's gradient [S, B, 3E] is a view, and with
    layout_chain.ZERO_CAT_VIEW off the program is the same object."""
    prog = _step(_tel()).program
    assert len(_ops(prog, "cat")) >= 3
    got = LC.merge_zero_cats(prog)
    assert len(_ops(got, "cat")) == len(_ops(prog, "cat")) - 3
    ag = _ops(got, "attention_grad")
    assert len(ag) == 1 and ag[0].attrs.get("pos_zero") is True
    ordered = LC.choose_source_orders(LC.compose_layout_chains(got))
    assert _ops(ordered, "attention_grad")[0].attrs.get("out_order") == [3, 1, 0, 2, 4]
    assert not any(n.attrs.get("pos_zero") for n in _ops(prog, "attention_grad"))
    monkeypatch.setattr("truestar.compiler.layout_chain.ZERO_CAT_VIEW", False)
    assert LC.merge_zero_cats(prog) is prog


def test_a_sum_with_another_reader_of_the_stacked_result_is_left_alone():
    """The +0.0 entries would reach a reader that read -0.0 before: no rewrite."""
    prog = _step(_tel()).program
    ag = _ops(prog, "attention_grad")[0]
    from truestar.ir.core import Program
    extra = Program(prog.name, prog.inputs, prog.params, prog.param_data, prog.nodes,
                    list(prog.outputs) + [ag.output], prog.symbols, prog.state, prog.state_init, prog.key)
    assert LC.merge_zero_cats(extra) is extra


def test_a_negative_zero_fill_is_not_a_zero_piece():
    """-0.0 + -0.0 keeps its sign: only a +0.0 fill counts as padding."""
    from types import SimpleNamespace as NS
    assert LC._plus_zero(NS(op="full", extra_outputs=(), attrs={"value": 0.0}))
    assert LC._plus_zero(NS(op="full", extra_outputs=(), attrs={"value": 0}))
    assert not LC._plus_zero(NS(op="full", extra_outputs=(), attrs={"value": -0.0}))
    assert not LC._plus_zero(NS(op="full", extra_outputs=(), attrs={"value": 1.0}))


def _signed_zero_case(device):
    g = torch.Generator().manual_seed(3)
    q, k, v, o, do = (torch.randn(2, 2, 32, 16, generator=g).to(device, torch.float16) for _ in range(5))
    return q, k, v, o, do


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if _has_gpu() else []))
def test_pos_zero_stores_zero_plus_x(device):
    """Fails before: attention_grad takes no pos_zero. After: with a scale small enough that float16
    dq and dk underflow, the plain result holds -0.0 entries and the pos_zero result is exactly
    0 + plain, bit for bit (no -0.0 left, every other entry the same)."""
    q, k, v, o, do = _signed_zero_case(device)
    scale = 1e-9
    plain = attention_bwd.attention_grad(q, k, v, o, do, scale, False)
    pz = attention_bwd.attention_grad(q, k, v, o, do, scale, False, pos_zero=True)
    neg0 = (plain == 0) & torch.signbit(plain)
    assert bool(neg0.any())
    assert not bool(((pz == 0) & torch.signbit(pz)).any())
    assert torch.equal((plain + 0.0).view(torch.int16), pz.view(torch.int16))


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_zero_cat_view_drops_the_merge_kernel_same_bits(dtype, monkeypatch):
    """Fails before: layout_chain.ZERO_CAT_VIEW is not read, so both builds have the same kernels. After:
    the kernel that summed the zero padded pieces is gone, and 3 SGD steps (every kernel checked
    against float64 on every call) give the same losses and carried values bit for bit."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    for on in ("0", "1"):
        monkeypatch.setattr("truestar.compiler.layout_chain.ZERO_CAT_VIEW", on != "0")
        cs = CompiledTrainStep(_step(model, dtype), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-3)[0].item() for x, y in data]
        res[on] = (cs.cp.num_kernels, losses, {n: t.clone() for n, t in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["0"], res["1"]
    assert k1 < k0, (k0, k1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n
