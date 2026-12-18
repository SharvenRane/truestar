"""linear_cross_entropy (ir/fused_ce.py, compiler/fused_ce.py): a language model head and its loss as
one op that walks the rows in blocks and never holds the [N, C] logits.

Covered: the float64 reference against torch.autograd (loss, dx, dw, db; mean and sum; ignored rows;
several blocks); the loss of a model that ends in a linear head becomes the op and the step program
holds no value of logits size; the reverse pass turns the forward node into its grads form (one pass
for the loss and the gradients) and gives torch's gradients; forward mode reads the lowering; the
CPU blocks and the CUDA kernels against float64 in float32, bfloat16 and float16 over several
blocks; bitwise repeatable; a row's loss and dx do not depend on the batch; a compiled training step
on the CPU and on CUDA.
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

import truestar.train  # noqa: F401  registers log_softmax
from truestar import ir
from truestar import train as T
from truestar.compiler import fused_ce as CE
from truestar.ir import fused_ce as IRCE
from truestar.ir.forward import pushforward

F64 = torch.float64
CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _data(n=37, c=29, d=11, bias=True, seed=0, dtype=F64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=F64)
    w = torch.randn(c, d, generator=g, dtype=F64) * 0.5
    b = torch.randn(c, generator=g, dtype=F64) if bias else None
    t = torch.randint(0, c, (n,), generator=g)
    t[0] = -100
    t[n // 2] = -100
    return x.to(dtype), w.to(dtype), None if b is None else b.to(dtype), t


def _torch(x, w, b, t, reduction, ignore_index=-100):
    x, w = x.double().requires_grad_(), w.double().requires_grad_()
    b = None if b is None else b.double().requires_grad_()
    loss = F.cross_entropy(F.linear(x, w, b), t.long(), reduction=reduction, ignore_index=ignore_index)
    gs = torch.autograd.grad(loss, [x, w] + ([b] if b is not None else []))
    return [loss.detach()] + [g.detach() for g in gs]


def _rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-300))


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("bias", [True, False])
def test_reference_matches_torch_autograd(reduction, bias):
    x, w, b, t = _data(bias=bias)
    want = _torch(x, w, b, t, reduction)
    for block in (IRCE.REF_BLOCK_ELEMENTS, 29 * 5):          # one block, and 8 blocks of 5 rows
        got = IRCE.linear_reference(x, w, b, t, reduction, -100, True, block_elements=block)
        assert len(got) == len(want)
        for g_, w_ in zip(got, want):
            assert g_.shape == w_.shape and _rel(g_, w_) < 1e-12
        (loss,) = IRCE.linear_reference(x, w, b, t, reduction, -100, False, block_elements=block)
        assert _rel(loss, want[0]) < 1e-12


def test_reference_every_row_ignored():
    x, w, b, _ = _data()
    t = torch.full((x.shape[0],), -100)
    loss, dx, dw, db = IRCE.linear_reference(x, w, b, t, "mean", -100, True)
    assert torch.isnan(loss) and not dx.any() and not dw.any() and not db.any()     # as torch: NaN loss, zero grads


class _Head(nn.Module):
    def __init__(self, d=12, vocab=40, bias=False, tied=True):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.mid = nn.Linear(d, d)
        self.head = None if tied else nn.Linear(d, vocab, bias=bias)

    def forward(self, idx):
        h = torch.tanh(self.mid(self.emb(idx)))
        return F.linear(h, self.emb.weight) if self.head is None else self.head(h)   # tied: the embedding is the head


def _step(m, idx, opt=None, **kw):
    prog = ir.import_module(copy.deepcopy(m).eval(), (idx[:2],), dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.CausalLM(), opt or T.SGD(0.1), params=m, **kw)


def _logit_sized(prog, rows, vocab):
    """Names of the values of at least rows * vocab elements (symbolic dims taken at their bound)."""
    out = []
    for n in prog.nodes:
        for o in n.outputs:
            if len(o.type.shape) >= 2 and o.type.shape[-1] == vocab:
                lead = 1
                for d in o.type.shape[:-1]:
                    lead *= d if isinstance(d, int) else rows
                if lead >= rows:
                    out.append(o.name)
    return out


@pytest.mark.parametrize("bias,tied", [(False, True), (True, False)])
def test_step_program_holds_no_logits(bias, tied, monkeypatch):
    torch.manual_seed(0)
    m = _Head(bias=bias, tied=tied)
    idx = torch.randint(0, 40, (3, 10))
    step = _step(m, idx)
    counts = step.program.op_counts()
    assert counts.get("linear_cross_entropy") == 1 and "fused_cross_entropy" not in counts
    node = next(n for n in step.program.nodes if n.op == "linear_cross_entropy")
    assert node.attrs["grads"] is True and len(node.outputs) == (4 if bias else 3)
    assert _logit_sized(step.program, 10, 40) == []
    # the switch restores the logits (the program before this op)
    monkeypatch.setattr("truestar.ir.fused_ce.LINEAR", False)
    old = _step(m, idx)
    assert "linear_cross_entropy" not in old.program.op_counts() and _logit_sized(old.program, 10, 40)


def _loss_prog(n, c, d, bias, reduction="mean", dtype=F64):
    b = ir.Builder("lce")
    x = b.input("x", dtype, (n, d))
    w = b.input("w", dtype, (c, d))
    bb = b.input("b", dtype, (c,)) if bias else None
    t = b.input("t", torch.int64, (n,))
    y = b.op("linear_cross_entropy", x, w, bb, t, reduction=reduction, ignore_index=-100)
    return b.build([y])


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("bias", [True, False])
def test_reverse_pass_gives_torch_gradients(reduction, bias):
    x, w, b, t = _data(bias=bias)
    prog = _loss_prog(x.shape[0], w.shape[0], x.shape[1], bias, reduction)
    wrt = ["x", "w"] + (["b"] if bias else [])
    g = ir.grad(prog, wrt=wrt)
    node = next(n for n in g.nodes if n.op == "linear_cross_entropy")
    assert node.attrs["grads"] is True
    assert sum(n.op == "linear_cross_entropy" for n in g.nodes) == 1      # one pass: loss and gradients
    ins = [x, w] + ([b] if bias else []) + [t]
    got = ir.run(g, *ins)
    for a, e in zip(got, _torch(x, w, b, t, reduction)):
        assert _rel(a, e) < 1e-12


def test_forward_mode_reads_the_lowering():
    x, w, b, t = _data()
    prog = _loss_prog(x.shape[0], w.shape[0], x.shape[1], True)
    tx = torch.randn_like(x)
    loss, dl = ir.run(pushforward(prog, ["x"]), x, w, b, t, tx)[:2]
    want = _torch(x, w, b, t, "mean")
    assert _rel(loss, want[0]) < 1e-12
    assert abs(float(dl) - float((want[1] * tx).sum())) < 1e-12 * max(1.0, abs(float(dl)))


@pytest.mark.parametrize("bias", [True, False])
def test_cpu_blocks_match_float64(bias, monkeypatch):
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 29 * 8)          # 5 blocks of 8 rows
    x, w, b, t = _data(bias=bias)
    want = _torch(x, w, b, t, "mean")
    got = CE.linear_cross_entropy(x.float(), w.float(), None if b is None else b.float(), t, "mean", -100, grads=True)
    for a, e in zip(got, want):
        assert a.dtype == torch.float32 and _rel(a, e) < 2e-6
    (loss,) = CE.linear_cross_entropy(x.float(), w.float(), None if b is None else b.float(), t, "mean", -100)
    assert _rel(loss, want[0]) < 2e-6
    got64 = CE.linear_cross_entropy(x, w, b, t, "sum", -100, grads=True)
    for a, e in zip(got64, _torch(x, w, b, t, "sum")):
        assert a.dtype == F64 and _rel(a, e) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("bias,tied", [(False, True), (True, False)])
def test_compiled_train_step(device, bias, tied):
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    m = _Head(bias=bias, tied=tied)
    idx = torch.randint(0, 40, (4, 24))
    step = _step(m, idx, T.SGD(0.1, momentum=0.9))
    cs = CompiledTrainStep(step, device, "float32")
    x = idx.to(device)
    losses = [float(cs(x, x, lr=0.1)[0]) for _ in range(3)]     # the first call is checked against float64
    ref = copy.deepcopy(m).double()
    opt = torch.optim.SGD(ref.parameters(), lr=0.1, momentum=0.9)
    want = []
    for _ in range(3):
        loss = F.cross_entropy(ref(idx)[:, :-1].reshape(-1, 40), idx[:, 1:].reshape(-1))
        want.append(float(loss))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert max(abs(a - b) / abs(b) for a, b in zip(losses, want)) < 1e-5


# ----------------------------------------------------------------------------- CUDA kernels

@gpu
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 3e-6), (torch.bfloat16, 3e-2), (torch.float16, 6e-3),
                                       (torch.float64, 1e-12)])
@pytest.mark.parametrize("bias", [True, False])
def test_cuda_kernels_match_float64_over_several_blocks(dtype, tol, bias, monkeypatch):
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1003 * 70)        # blocks of 64 rows: 3 full and a tail of 5
    x, w, b, t = _data(n=197, c=1003, d=80, bias=bias, seed=1)
    xs, ws = x.to(dtype), w.to(dtype)
    bs = None if b is None else b.to(dtype)
    want = _torch(xs, ws, bs, t, "mean")                       # float64 math on the rounded operands
    args = (xs.cuda(), ws.cuda(), None if bs is None else bs.cuda(), t.cuda(), "mean", -100)
    got = CE.linear_cross_entropy(*args, grads=True)
    assert len(got) == len(want)
    for a, e in zip(got, want):
        assert a.dtype == dtype and a.shape == e.shape
        assert _rel(a.cpu(), e) < tol
    (loss,) = CE.linear_cross_entropy(*args)
    assert _rel(loss.cpu(), want[0]) < tol
    again = CE.linear_cross_entropy(*args, grads=True)
    assert all(torch.equal(a, c) for a, c in zip(got, again))  # bitwise repeatable


@gpu
def test_cuda_rows_do_not_depend_on_the_batch(monkeypatch):
    """dx of a row is that row's own sum over the classes times a count: with reduction 'sum' the
    first rows of a large batch have the bits they have alone (blocks and tiles never mix rows)."""
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1003 * 70)
    x, w, _, t = _data(n=197, c=1003, d=80, bias=False, seed=2, dtype=torch.float32)
    full = CE.linear_cross_entropy(x.cuda(), w.cuda(), None, t.cuda(), "sum", -100, grads=True)
    part = CE.linear_cross_entropy(x[:70].cuda(), w.cuda(), None, t[:70].cuda(), "sum", -100, grads=True)
    assert torch.equal(full[1][:70], part[1])


@gpu
def test_cuda_strided_operands_and_nan_logits():
    x, w, b, t = _data(n=70, c=130, d=24, seed=3, dtype=torch.float32)
    wide = torch.randn(70, 48)
    wide[:, ::2] = x
    got = CE.linear_cross_entropy(wide.cuda()[:, ::2], w.cuda(), b.cuda(), t.cuda(), "mean", -100, grads=True)
    for a, e in zip(got, _torch(x, w, b, t, "mean")):
        assert _rel(a.cpu(), e) < 3e-6
    x[3, 0] = float("nan")
    loss, dx, dw, db = CE.linear_cross_entropy(x.cuda(), w.cuda(), b.cuda(), t.cuda(), "mean", -100, grads=True)
    assert torch.isnan(loss) and torch.isnan(dx[3]).all() and torch.isfinite(dx[4]).all()


# ----------------------------------------------------------------------------- mixed precision

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias,tied", [(False, True), (True, False)])
def test_mixed_precision_step(device, dtype, bias, tied, monkeypatch):
    """An autocast step: 16 bit x and w, a float32 loss and float32 gradients out of the op (the
    reverse pass casts them to the operands' dtype), the logits' 16 bit overflow kept. (The fused
    head is opt in for 16 bit logits: fused_ce.LINEAR on.)"""
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.setattr("truestar.ir.fused_ce.LINEAR", True)
    torch.manual_seed(0)
    m = _Head(bias=bias, tied=tied)
    idx = torch.randint(0, 40, (4, 24))
    step = _step(m, idx, T.SGD(0.05), amp=T.AutocastPolicy(dtype))
    node = next(n for n in step.program.nodes if n.op == "linear_cross_entropy")
    assert node.attrs["grads"] is True and node.attrs["out_dtype"] == torch.float32
    assert node.attrs["logits_dtype"] == dtype and node.inputs[0].type.dtype == dtype
    assert all(o.type.dtype == torch.float32 for o in node.outputs)
    assert _logit_sized(step.program, 24, 40) == []
    cs = CompiledTrainStep(step, device)                         # mixed=True: checked against its declared bars
    x = idx.to(device)
    losses = [float(cs(x, x, lr=0.05)[0]) for _ in range(3)]
    ref = copy.deepcopy(m).double()
    opt = torch.optim.SGD(ref.parameters(), lr=0.05)
    want = []
    for _ in range(3):
        loss = F.cross_entropy(ref(idx)[:, :-1].reshape(-1, 40), idx[:, 1:].reshape(-1))
        want.append(float(loss))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert max(abs(a - b) / abs(b) for a, b in zip(losses, want)) < 2e-2


def test_logits_overflow_where_the_declared_dtype_overflows():
    x, w, b, t = _data(n=6, c=5, d=3)
    x[2] *= 1e7                                                  # row 2: logits far beyond the range of float16
    plain = IRCE.linear_reference(x, w, b, t, "sum", -100, True)
    over = IRCE.linear_reference(x, w, b, t, "sum", -100, True, logits_dtype=torch.float16)
    assert torch.isfinite(plain[0]) and not torch.isfinite(over[0])
    assert torch.isnan(over[1][2]).all() and torch.equal(over[1][3], plain[1][3])    # only that row's dx
    got = CE.linear_cross_entropy(x.float(), w.float(), b.float(), t, "sum", -100, grads=True,
                                  logits_dtype=torch.float16)
    assert not torch.isfinite(got[0]) and torch.isnan(got[1][2]).all() and torch.isfinite(got[1][3]).all()
    assert IRCE.overflow_threshold(torch.float16) == 65520.0


@gpu
@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 3e-2), (torch.float16, 6e-3)])
def test_cuda_float32_results_from_16_bit_operands(dtype, tol, monkeypatch):
    """out_dtype=float32 (the mixed precision form): float32 loss and gradients, a tiny probability
    over many rows is not lost (float16 stores the logits' gradient scaled, not divided by the count)."""
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1003 * 70)
    x, w, b, t = _data(n=197, c=1003, d=80, seed=4)
    xs, ws, bs = x.to(dtype), w.to(dtype), b.to(dtype)
    want = _torch(xs, ws, bs, t, "mean")
    got = CE.linear_cross_entropy(xs.cuda(), ws.cuda(), bs.cuda(), t.cuda(), "mean", -100, grads=True,
                                  out_dtype=torch.float32, logits_dtype=dtype)
    for a, e in zip(got, want):
        assert a.dtype == torch.float32 and _rel(a.cpu(), e) < tol
    # rows far from their target: probabilities near 1e-6, gradients near 5e-9 per element after / count
    xs2 = (x * 4).to(dtype)
    want2 = _torch(xs2, ws, bs, t, "mean")
    got2 = CE.linear_cross_entropy(xs2.cuda(), ws.cuda(), bs.cuda(), t.cuda(), "mean", -100, grads=True,
                                   out_dtype=torch.float32, logits_dtype=dtype)
    assert _rel(got2[2].cpu(), want2[2]) < tol
    x[5] *= 1e4
    xo = x.to(dtype)
    if dtype == torch.float16:
        xo[5] = xo[5].clamp(-6e4, 6e4)
        over = CE.linear_cross_entropy(xo.cuda(), ws.cuda(), bs.cuda(), t.cuda(), "mean", -100, grads=True,
                                       out_dtype=torch.float32, logits_dtype=dtype)
        assert not torch.isfinite(over[0]) and torch.isnan(over[1][5]).all() and torch.isfinite(over[1][6]).all()


@gpu
@pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0),
                    reason="counts Lumen GEMM launches; below sm_80 Lumen refuses (TS1600) and Triton runs "
                           "every product (tests/test_lumen_sm75.py)")
@pytest.mark.parametrize("bias", [True, False])
def test_cuda_float32_products_on_lumen_when_the_program_follows_pytorch(bias, monkeypatch):
    """A float32 program that follows PyTorch's precision (cublas=True, the old name) runs the op's
    three strict products on Lumen's GEMM where it takes the operands, block by block (C = 1003 is
    not a multiple of 4: Lumen takes none and the result is Triton's, bit for bit); the result is
    the same op (float64 within the float32 bar); cublas=False keeps Triton's kernels."""
    from truestar.lumen import gemm_f32
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1003 * 70)
    x, w, b, t = _data(n=197, c=1003, d=80, bias=bias, seed=5, dtype=torch.float32)
    args = (x.cuda(), w.cuda(), None if b is None else b.cuda(), t.cuda(), "mean", -100)
    assert not hasattr(CE, "library_products")                          # the cuBLAS products are gone
    own = CE.linear_cross_entropy(*args, grads=True)
    for o, e in zip(own, _torch(x, w, b, t, "mean")):
        assert _rel(o.cpu(), e) < 3e-6
    off = CE.linear_cross_entropy(*args, grads=True, cublas=True)       # C = 1003: Lumen takes none
    assert all(torch.equal(a, o) for a, o in zip(off, own))
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1004 * 70)
    x, w, b, t = _data(n=197, c=1004, d=80, bias=bias, seed=6, dtype=torch.float32)
    args = (x.cuda(), w.cuda(), None if b is None else b.cuda(), t.cuda(), "mean", -100)
    before = gemm_f32.stats["launches"]
    lum = CE.linear_cross_entropy(*args, grads=True, cublas=True)
    # 4 blocks (64, 64, 64, 5 rows): every product on Lumen but the last block's dw (K = 5)
    assert gemm_f32.stats["launches"] == before + 11
    for a, e in zip(lum, _torch(x, w, b, t, "mean")):
        assert _rel(a.cpu(), e) < 3e-6
    again = CE.linear_cross_entropy(*args, grads=True, cublas=True)
    assert all(torch.equal(a, o) for a, o in zip(again, lum))           # run to run: the same bits


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_every_logits_dtype_fuses_the_head_by_default(dtype, monkeypatch):
    """Pinned default: a training step fuses its head and loss for 16 bit and float32 logits alike
    (16 bit logits were opt in while the mixed precision bar was unstable, TS1492, 2026-11-28);
    fused_ce.LINEAR off fuses nothing."""
    monkeypatch.setattr("truestar.ir.fused_ce.LINEAR", True)
    torch.manual_seed(0)
    m = _Head(bias=False, tied=False)
    idx = torch.randint(0, 40, (4, 24))
    amp = None if dtype == torch.float32 else T.AutocastPolicy(dtype)

    def fused():
        return any(n.op == "linear_cross_entropy" for n in _step(m, idx, T.SGD(0.05), amp=amp).program.nodes)
    assert fused()
    monkeypatch.setattr("truestar.ir.fused_ce.LINEAR", False)
    assert not fused()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA path")
def test_the_planned_peak_covers_the_lumen_weight_gradient_split():
    """The strict float32 weight gradient of a head block runs on Lumen split along the block's
    rows (more than 256): its partials are one planned buffer, not a temporary per block the memory
    plan misses (2 MiB over the plan on the LM step of bench_memory, 2026-12-06)."""
    from truestar import ir, train as T
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 512)).eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 64, 64),), dynamic_shapes=({0: Dim("B", max=64)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    g = torch.Generator().manual_seed(1)
    inputs = [torch.randn(32, 64, 64, generator=g).cuda(), torch.randint(0, 512, (32, 64), generator=g).cuda()]
    inputs += [dict(model.named_parameters())[n].detach().cuda() for n in names]
    cp = compile_program(gp, "cuda", "float32", accept_ill_conditioned=True, graphs="off")
    ref = cp(inputs)
    cp(inputs)
    planned = cp.memory_plan({"B": 32}).peak_bytes
    torch.cuda.synchronize()
    b0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    got = cp(inputs)
    torch.cuda.synchronize()
    over = torch.cuda.max_memory_allocated() - b0 - planned
    assert over <= 64 * 1024, f"the call peaks {over} bytes over its plan"
    assert all(torch.equal(a, c) for a, c in zip(got, ref))


# ----------------------------------------------------------------------------- 16 bit gradients stored by the op

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("blocks", [1, 3])
def test_grad_dtype_is_the_cast_of_the_float32_gradients_bit_for_bit(device, dtype, blocks, monkeypatch):
    """grad_dtype (ir/fused_ce.py): dx, dw and db rounded to the 16 bit dtype by the op are the float32
    gradients cast to it, bit for bit, over one block of rows (dw stored 16 bit by its product) and
    over several (dw summed in float32, then rounded); the loss stays float32."""
    if blocks > 1:
        monkeypatch.setattr(CE, "WORK_ELEMENTS", 1003 * 70)
    x, w, b, t = _data(n=197, c=1003, d=80, seed=4)
    xs, ws, bs = (v.to(dtype).to(device) for v in (x, w, b))
    t = t.to(device)
    f32 = CE.linear_cross_entropy(xs, ws, bs, t, "mean", -100, grads=True, out_dtype=torch.float32,
                                  logits_dtype=dtype)
    low = CE.linear_cross_entropy(xs, ws, bs, t, "mean", -100, grads=True, out_dtype=torch.float32,
                                  logits_dtype=dtype, grad_dtype=dtype)
    assert low[0].dtype == torch.float32 and torch.equal(low[0], f32[0])
    for a, e in zip(low[1:], f32[1:]):
        assert a.dtype == dtype and torch.equal(a.view(torch.int16), e.to(dtype).view(torch.int16))
    types = IRCE._linear_shape([ir.TensorType(dtype, (197, 80)), ir.TensorType(dtype, (1003, 80)),
                                ir.TensorType(dtype, (1003,)), ir.TensorType(torch.int64, (197,))],
                               {"reduction": "mean", "grads": True, "out_dtype": torch.float32, "grad_dtype": dtype})
    assert [tt.dtype for tt in types] == [torch.float32, dtype, dtype, dtype]


def test_the_head_gradients_casts_move_into_the_op():
    """merge_grad_casts (compiler/layout_chain.py): in an autocast step the casts of the op's float32
    dx and dw to 16 bits are the op's grad_dtype, the casts' values its results; nothing else changes.
    layout_chain.CE_GRAD_CAST off keeps the program."""
    from truestar.compiler.layout_chain import merge_grad_casts
    torch.manual_seed(0)
    m = _Head(bias=True, tied=False)
    idx = torch.randint(0, 40, (4, 24))
    prog = _step(m, idx, T.SGD(0.05), amp=T.AutocastPolicy(torch.bfloat16)).program
    old = next(n for n in prog.nodes if n.op == "linear_cross_entropy")
    casts = [n for n in prog.nodes if n.op == "cast" and n.inputs[0] in old.extra_outputs]
    assert len(casts) == 3
    new_prog = merge_grad_casts(prog)
    new = next(n for n in new_prog.nodes if n.op == "linear_cross_entropy")
    assert new.attrs["grad_dtype"] == torch.bfloat16 and new.output is old.output
    assert list(new.extra_outputs) == [c.output for c in casts]
    assert len(new_prog.nodes) == len(prog.nodes) - 3
    # float16: the loss scale multiplies each gradient before its cast, so nothing moves
    fp16 = _step(m, idx, T.SGD(0.05), amp=T.AutocastPolicy(torch.float16)).program
    assert merge_grad_casts(fp16) is fp16
    from truestar.compiler import layout_chain
    layout_chain.CE_GRAD_CAST = False
    try:
        assert merge_grad_casts(prog) is prog
    finally:
        layout_chain.CE_GRAD_CAST = True


@gpu
def test_mixed_precision_step_stores_the_head_gradients_in_16_bits_same_bits(monkeypatch):
    """Fails before: layout_chain.CE_GRAD_CAST off changes nothing. After: the bfloat16 step's head dx, dw
    and db are stored in 16 bits by the op, three cast kernels fewer, and 3 SGD steps (every step
    checked against float64 on every call) give the same losses and carried values bit for bit."""
    dtype = torch.bfloat16
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    m = _Head(bias=True, tied=False)
    idx = torch.randint(0, 40, (4, 24))
    res = {}
    for on in ("0", "1"):
        monkeypatch.setattr("truestar.compiler.layout_chain.CE_GRAD_CAST", on != "0")
        step = _step(m, idx, T.SGD(0.05, momentum=0.9), amp=T.AutocastPolicy(dtype))
        cs = CompiledTrainStep(step, "cuda", verify="all")
        x = idx.cuda()
        losses = [cs(x, x, lr=0.05)[0].item() for _ in range(3)]
        res[on] = (cs.cp.num_kernels, losses, {n: v.clone() for n, v in cs.carried_state().items()})
    (k0, l0, s0), (k1, l1, s1) = res["0"], res["1"]
    assert k1 == k0 - 3, (k0, k1)
    assert l0 == l1 and s0.keys() == s1.keys()
    for n in s0:
        a, b = s0[n], s1[n]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), n
