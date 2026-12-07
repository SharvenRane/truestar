"""A float32 value computed from float32 values only is computed inside the kernel that reduces it
(compiler/lower.py, Lowering._same_width_loads; docs/COMPILER.md, rounding inside the reader): a LayerNorm weight
gradient's product ``dy * xhat`` is no longer stored for its column sum. The step keeps the bits of
the plan that stores it (TRUESTAR_FUSE_SKIP=reduce_same) in every carried value and every loss.
"""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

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


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _run(monkeypatch, skip: str, dtype, opt: str, steps: int = 3):
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", skip)
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    torch.manual_seed(0)
    model = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True)
    ex = torch.randn(2, 16, 64)
    prog = ir.import_module(copy.deepcopy(model).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=64)},))
    o = T.SGD(1e-3, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
    step = T.build_train_step(prog, T.MSE(), o, params=model, amp=T.AutocastPolicy.cuda(dtype))
    cs = CompiledTrainStep(step, "cuda")
    g = torch.Generator().manual_seed(1)
    losses = []
    for _ in range(steps):
        x, y = torch.randn(8, 16, 64, generator=g).cuda(), torch.randn(8, 16, 64, generator=g).cuda()
        losses.append(_bits(cs(x, y, lr=1e-3)[0]))
    kernels = [s for _, s in cs.cp.plan.all_steps() if s.kind == "kernel"]
    sums = [s.ops() for s in kernels if "sum" in s.ops()]
    return cs.cp.num_kernels, sums, losses, {n: _bits(t) for n, t in cs.carried_state().items()}


@gpu
@pytest.mark.parametrize("dtype,opt", [(torch.bfloat16, "adamw"), (torch.float16, "sgd")])
def test_float32_product_inside_its_column_sum_same_bits(monkeypatch, dtype, opt):
    n_new, sums_new, loss_new, st_new = _run(monkeypatch, "", dtype, opt)
    n_old, sums_old, loss_old, st_old = _run(monkeypatch, "reduce_same", dtype, opt)
    # the LayerNorm weight gradients' products are computed inside their sums: fewer kernels, and a
    # sum kernel that multiplies
    assert n_new < n_old
    assert sum(1 for ops in sums_new if "mul" in ops) > sum(1 for ops in sums_old if "mul" in ops)
    assert loss_new == loss_old
    assert st_new.keys() == st_old.keys()
    assert [n for n in st_new if st_new[n] != st_old[n]] == []


@gpu
@pytest.mark.parametrize("dtype,opt", [(torch.bfloat16, "sgd"), (torch.float16, "adamw")])
def test_residual_add_of_16_bit_product_inside_layer_norm_statistics_same_bits(monkeypatch, dtype, opt):
    """The encoder layer's residual adds (float32 input plus a 16 bit product, cast up) join the
    LayerNorm mean kernels: their 16 bit loads go 4 wide (ir.Buffer.vec), the float32 vector, so
    the mean sums in the order of the kernel that read the stored sum."""
    # rowchain and rowtail join these norm kernels by their own rules: left out on both sides
    n_new, _, loss_new, st_new = _run(monkeypatch, "rowchain,rowtail", dtype, opt)
    n_old, _, loss_old, st_old = _run(monkeypatch, "reduce_vec,rowchain,rowtail", dtype, opt)
    assert n_new < n_old
    assert loss_new == loss_old
    assert [n for n in st_new if st_new[n] != st_old[n]] == []


def test_vec_buffer_is_part_of_the_kernel_text():
    from truestar.kernel import ir as kir
    a, b = kir.Buffer("x", (4, 8), "bfloat16"), kir.Buffer("x", (4, 8), "bfloat16", 4)
    assert a != b and repr(a) != repr(b) and "vec4" in repr(b)
    assert kir.Buffer("x", (4, 8), "bfloat16") == a and hash(kir.Buffer("x", (4, 8), "bfloat16")) == hash(a)


@gpu
@pytest.mark.parametrize("dtype,opt", [(torch.bfloat16, "adamw"), (torch.float16, "sgd")])
def test_layer_norm_statistic_as_row_output_of_float32_kernel_same_bits(monkeypatch, dtype, opt):
    """With TRUESTAR_ROW_FUSION off, a row value joins a row program whose loads and stores are all
    float32 (or 16 bit loads read 4 wide): the LayerNorm variance is stored by the kernel that
    normalizes, with the bits of the kernel that computed it alone (Lowering._float32_only)."""
    n_new, _, loss_new, st_new = _run(monkeypatch, "", dtype, opt)
    n_old, _, loss_old, st_old = _run(monkeypatch, "rows_same", dtype, opt)
    assert n_new < n_old
    assert loss_new == loss_old
    assert [n for n in st_new if st_new[n] != st_old[n]] == []


@gpu
@pytest.mark.parametrize("dtype,opt", [(torch.bfloat16, "sgd"), (torch.float16, "adamw")])
def test_layer_norm_row_sum_inside_the_centering_kernel_same_bits(monkeypatch, dtype, opt):
    """A row value only one float32 row program reads is computed inside it and stored nowhere
    (rowonly_same): the LayerNorm row sum of the residual add inside the kernel that centers the
    rows. Not next to a 16 bit cast of the head (Lowering._has_16bit_copy)."""
    n_new, _, loss_new, st_new = _run(monkeypatch, "", dtype, opt)
    n_old, _, loss_old, st_old = _run(monkeypatch, "rowonly_same", dtype, opt)
    assert n_new < n_old
    assert loss_new == loss_old
    assert [n for n in st_new if st_new[n] != st_old[n]] == []


@gpu
@pytest.mark.parametrize("dtype,opt", [(torch.bfloat16, "sgd"), (torch.float16, "adamw")])
def test_rounded_product_read_by_one_add_becomes_its_epilogue_same_bits(monkeypatch, dtype, opt):
    """A 16 bit product stored only to be cast up and added (the encoder layer's input gradient of
    its first feed forward linear plus the residual gradient) is the epilogue of the product's
    kernel, rounded there as its store rounded it (epi_round): one launch and one 16 bit round
    trip less, every value with the bits of the stored product.

    The epilogue reader rule (Lowering._epilogue_readers, TRUESTAR_FUSE_SKIP=epireaders) takes the
    same reader into the same product's epilogue when epi_round is left out, so the stored plan is
    the one with both left out; epi_round alone is checked against it with epireaders left out
    (by default epi_round runs first and makes the default plan, measured on the RTX 5070 Ti)."""
    n_new, _, loss_new, st_new = _run(monkeypatch, "", dtype, opt)
    n_old, _, loss_old, st_old = _run(monkeypatch, "epi_round,epireaders", dtype, opt)
    n_rnd, _, loss_rnd, st_rnd = _run(monkeypatch, "epireaders", dtype, opt)
    assert n_new < n_old
    assert n_rnd < n_old
    assert loss_new == loss_old and loss_rnd == loss_old
    assert [n for n in st_new if st_new[n] != st_old[n]] == []
    assert [n for n in st_rnd if st_rnd[n] != st_old[n]] == []
