"""Fail before, pass after tests for the 0.4 items DONE_V04GPU listed without one (2 GPU guard, 8a, 13,
16, 16a). Every import is inside its test, so this one file runs unchanged at the commit before each
feature (where that item's test fails) and at the head (where all pass). The evidence of each run is
in the development notes of that branch.

* item 2 (guard 6ed5b811): an int8 W8A8 call whose int32 accumulator would wrap is refused (TS1341)
  or exact. Before the guard it wrapped silently: a wrong result, the test fails on the value.
* item 8a (merge 5b303d4e): the MXFP4 training linear with ``mx_int8=True`` takes the int8 row path
  on CUDA with the default path's bits, a span 4 row stays off it, and a wrong row form is refused on
  the first CUDA step. Before: no such option.
* item 13 (merge 0aa64740): ``TRUESTAR_SCATTER_ORDER=order_free`` gives an embedding gradient whose
  bits do not depend on the order of the ids. Before: the switch did not exist, the position order
  sum ran, and a permutation of the ids changes the bits: the test fails on the value.
* item 16 (merge 61b28197): ``bounds.verifier.certify`` accepts the GPU program as run and refuses a
  run whose outputs were moved by 1e-3. Before: no verifier.
* item 16a (merge 22d7e728): ``gemmbound.enclose_matmul`` encloses a CUDA float32 GEMM (TF32 off)
  and an output moved past its radius falls outside [lo, hi]. Before: no gemmbound.
"""

import os

import pytest
import torch

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")


@needs_cuda
def test_item2_int8_call_that_would_wrap_is_refused_or_exact():
    from truestar.quant import formats as F
    from truestar.quant import kernels as Q
    K = 140_000                                            # 127 * 127 * K > 2^31 - 1
    w = torch.full((16, K), 127, dtype=torch.int8, device="cuda")
    x = torch.full((16, K), -127, dtype=torch.int8, device="cuda")
    qw = F.QuantWeight(F.parse("int8_dyn"), (16, K), w, torch.ones(16, device="cuda"))
    xa = F.QuantAct(F.parse("int8_dyn"), x, torch.ones(16, device="cuda"))
    try:
        y = Q.matmul_i8(xa, qw, torch.float32)
    except Exception as e:                                 # noqa: BLE001
        assert "TS1341" in str(e), e
        return
    want = torch.full((16, 16), float(-127 * 127 * K), dtype=torch.float32)
    assert torch.equal(y.cpu(), want), f"wrapped: got {y[0, 0].item()}, exact {want[0, 0].item()}"


@needs_cuda
def test_item8a_mx_int8_training_linear_on_cuda_has_the_default_bits():
    from torch import nn

    from truestar.quant import fp4train as T

    def run(mx_int8):
        T._SEEN.keys.clear()
        torch.manual_seed(0)
        m = T.FP4TrainLinear(nn.Linear(128, 64), "mxfp4", seed=4, mx_int8=mx_int8).cuda()
        x = torch.randn(64, 128, generator=torch.Generator().manual_seed(0)).cuda().requires_grad_(True)
        y = m(x)
        (y ** 2).mean().backward()
        return m, [t.detach().cpu() for t in (y, x.grad, m.weight.grad)]

    _, ref = run(False)
    m, got = run(True)
    assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(ref, got))
    assert m.int8_stats and all(s["outputs_int8"] > 0 for s in m.int8_stats.values())
    from truestar.quant import mxint8 as X
    from truestar.quant.formats import e8m0_decode
    codes = torch.full((2, 64), 7)
    bs = e8m0_decode(torch.tensor([[100, 103], [100, 104]]))
    a = T.Operand(T.recipe("mxfp4"), codes.long(), bs, 1.0, torch.zeros(2, 64, dtype=torch.float64), False)
    assert X.row_form(a).ok.tolist() == [True, False]     # span 3 takes the int8 rows, span 4 does not
    real = X.row_form

    def forced(op):                                        # a wrong row form: read one binade high
        f = real(op)
        f.e = f.e + 1
        return f

    X.row_form = forced
    try:
        with pytest.raises(T.FP4TrainCheckError, match="int8 row path"):
            run(True)
    finally:
        X.row_form = real


def test_item13_order_free_scatter_bits_do_not_depend_on_the_id_order(monkeypatch):
    pytest.importorskip("numba")
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.ir.autodiff import grad
    g = torch.Generator().manual_seed(1)
    b = ir.Builder("emb")
    ids_in = b.input("ids", torch.int64, ("M",))
    w = b.param("w", torch.randn(200, 16, generator=g, dtype=torch.float64))
    prog = grad(b.build([b.op("index_select", w, ids_in, dim=0)]), ["w"], seed="input")
    ids = torch.randint(0, 200, (900,), generator=g)
    d = (torch.randn(900, 16, generator=g, dtype=torch.float64)
         * torch.exp(8 * torch.randn(900, 16, generator=g, dtype=torch.float64))).to(torch.float32)
    perm = torch.randperm(900, generator=g)
    monkeypatch.setenv("TRUESTAR_SCATTER_ORDER", "order_free")
    cp = compile_program(prog, "cpu", "float32")
    a = cp([ids, d])[1]
    p = cp([ids[perm], d[perm]])[1]
    assert torch.equal(a.view(torch.int32), p.view(torch.int32))


@needs_cuda
def test_item16_certify_accepts_the_gpu_run_and_refuses_a_moved_one():
    import numpy as np
    from torch import nn

    import truestar.bounds as B
    from truestar import ir
    from truestar.bounds import verifier as V
    from truestar.compiler import CompiledExecutor
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4)).eval()
    x = torch.randn(3, 8, generator=torch.Generator().manual_seed(2))
    doc, _ = B.rounding_model(m, (x,))
    gcp = CompiledExecutor("cuda", "float32").prepare(ir.import_module(m, (torch.randn(1, 8),)))

    def gpu_run(a, scale=1.0):
        a = torch.as_tensor(np.asarray(a, dtype=np.float32))
        y = np.concatenate([gcp([a[i:i + 1].cuda()])[0].float().cpu().numpy() for i in range(a.shape[0])], 0)
        return (y * np.float32(scale)).astype(np.float32)

    # The generic model (any order, any width) holds for the Triton program as run. The exact model
    # is the CPU executor's operation order, and Triton's differs by up to 2 ulps (DONE_V04FIX2.md).
    good = V.certify(doc, x.numpy(), run=gpu_run, n_random=16, eps=(0.0, 1e-3), boundary=())
    assert good.samples > 0 and good.generic_outside == 0
    bad = V.certify(doc, x.numpy(), run=lambda a: gpu_run(a, 1.001), n_random=16, eps=(0.0, 1e-3), boundary=())
    assert bad.generic_outside > 0


@needs_cuda
def test_item16a_enclosure_holds_for_a_cuda_gemm_and_a_moved_output_falls_outside():
    from truestar import gemmbound as G
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(16, 1024, generator=g), torch.randn(1024, 8, generator=g)
    exact = (a.double() @ b.double())                     # within 1e-12 relative of the exact sum here
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        c = (a.cuda() @ b.cuda())
        enc = G.enclose_matmul(a.cuda(), b.cuda(), c)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    lo, hi, r = enc.lo.cpu().double(), enc.hi.cpu().double(), enc.radius.cpu().double()
    assert bool(((lo <= exact) & (exact <= hi)).all())
    moved = c.cpu().double() + 2.0 * r + 1e-30
    assert bool((moved - r > exact).all())                # the moved output's enclosure misses the exact value
