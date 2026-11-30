"""KV pools in the float64 reference without a whole float64 copy (ir/rowpatch.py, docs/VERIFY_COST.md).

The serve token step writes a few rows of each KV pool per layer. The reference used to widen each
pool whole to float64 and copy it at every index_copy (about six float64 copies of a 680 MB pool on
the host for SmolLM2-360M). A RowPatch keeps the caller's pool and the written rows; its values are
the dense reference's, element for element.

* RowPatch reshape, index_copy, gather and dense against dense tensors, bitwise;
* the serve step: the reference with and without RowPatch gives the same bits; the compiled step's
  first call passes, and a wrong pool write is still refused;
* memory: a pool program under a job object commit limit (Windows) runs instead of stopping.
"""

import subprocess
import sys
import textwrap

import pytest
import torch

from truestar import ir
from truestar.ir import reference as iref
from truestar.ir.core import Builder


def test_rowpatch_ops_equal_the_dense_ops_bitwise():
    from truestar.ir import rowpatch as RP
    g = torch.Generator().manual_seed(0)
    base = torch.randn(12, 3, 2, 5, generator=g)                      # [P, L, HKV, D] float32
    want = base.double()
    p = RP.RowPatch(base, base.shape)
    flat_p, flat_w = p.reshape((-1, 2, 5)), want.reshape(-1, 2, 5)
    for idx in ([3, 7], [7, 0, 35], [3]):
        src = torch.randn(len(idx), 2, 5, generator=g, dtype=torch.float64)
        i = torch.tensor(idx)
        flat_p = flat_p.index_copy(i, src)
        flat_w = flat_w.index_copy(0, i, src)
    assert torch.equal(flat_p.dense(), flat_w)
    back_p, back_w = flat_p.reshape((12, 3, 2, 5)), flat_w.reshape(12, 3, 2, 5)
    assert torch.equal(back_p.dense(), back_w)
    rows = torch.tensor([[0, 5], [71, 14]])
    assert torch.equal(back_p.gather(rows), back_w.reshape(-1, 5)[rows])
    for lo, n in ((0, 360), (7, 23), (355, 5), (60, 1)):
        assert torch.equal(back_p.flat_chunk(lo, n), back_w.reshape(-1)[lo:lo + n])
    assert not back_p.keeps_rows((12, 30)) and torch.equal(back_p.reshape((12, 30)), back_w.reshape(12, 30))


def _serve():
    pytest.importorskip("numba")
    from truestar.serve.engine import import_token_step
    from truestar.serve.model import TinyLM, config
    model = TinyLM(config("tiny"))
    c = model.c
    prog = import_token_step(model, fused=True)
    g = torch.Generator().manual_seed(1)
    n, P = 3, c.n_blocks * c.block + 16
    kp = torch.randn(P, c.layers, c.kv_heads, c.head_dim, generator=g)
    vp = torch.randn(P, c.layers, c.kv_heads, c.head_dim, generator=g)
    ids = torch.randint(0, c.vocab, (n, 1), generator=g)
    pos = torch.tensor([[5], [0], [17]])
    slots = torch.tensor([[5], [16], [33]])
    table = torch.tensor([[0, 1], [1, 0], [2, 3]])[:, :c.width] if c.width <= 2 else \
        torch.arange(n * c.width).reshape(n, c.width) % c.n_blocks
    return prog, [ids, pos, slots, table, kp, vp]


def test_the_serve_reference_with_patches_gives_the_same_bits(monkeypatch):
    from truestar.ir import rowpatch as RP
    prog, args = _serve()
    monkeypatch.setattr(RP, "MIN_BYTES", 1 << 60)
    dense = iref.run(prog, *args)
    monkeypatch.setattr(RP, "MIN_BYTES", 0)
    seen = []
    real = RP.RowPatch.index_copy
    monkeypatch.setattr(RP.RowPatch, "index_copy", lambda self, i, s: seen.append(1) or real(self, i, s))
    patched = iref.run(prog, *args)
    kept = iref.run(prog, *args, keep_patches=True)
    assert seen, "the pools were not held as patches"
    for a, b, k in zip(dense, patched, kept):
        assert torch.equal(a, b) and torch.equal(a, RP.dense(k))
    assert isinstance(kept[1], RP.RowPatch) and isinstance(kept[2], RP.RowPatch)


def test_the_compiled_serve_step_passes_and_a_wrong_pool_write_is_refused(monkeypatch):
    from truestar.ir import rowpatch as RP
    from truestar.compiler import ProgramMismatchError, compile_program
    prog, args = _serve()
    monkeypatch.setattr(RP, "MIN_BYTES", 0)
    cp = compile_program(prog, "cpu", "float32")
    cp([t.clone() for t in args])
    assert cp.verified
    bad = compile_program(prog, "cpu", "float32")
    step = next(s for s in bad.plan.steps if "index_copy" in s.ops())
    real = step.run

    def run(env, rt):
        real(env, rt)
        out = env[step.out].clone()
        out[0] += 1.0                       # a row the step never writes
        env[step.out] = out
    step.run = run
    with pytest.raises(ProgramMismatchError):
        bad([t.clone() for t in args])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows commit accounting")
def test_a_pool_update_fits_where_whole_float64_pools_do_not():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location('cg', os.path.join(os.path.dirname(__file__), 'test_commit_guard.py'))
    cg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cg)
    body = cg.CAP + textwrap.dedent('''
        import torch
        from truestar import ir
        from truestar.ir.core import Builder
        import inspect
        P = 1 << 20                           # [P, 4, 64] float32: 1 GB; float64 copies: 2 GB each
        b = Builder("pool")
        kp = b.input("kp", torch.float32, (P, 4, 64))
        i = b.input("i", torch.int64, (3,))
        s = b.input("s", torch.float32, (3, 4, 64))
        flat = b.op("reshape", kp, shape=[-1, 64])
        rows = b.op("reshape", b.op("index_copy", b.op("reshape", flat, shape=[P, 4, 64]), i, s, dim=0),
                    shape=[P, 4, 64])
        prog = b.build([rows])
        x = torch.zeros(P, 4, 64)
        try:
            kw = {"keep_patches": True} if "keep_patches" in inspect.signature(ir.run).parameters else {}
            (out,) = ir.run(prog, x, torch.tensor([1, 5, 9]), torch.ones(3, 4, 64), **kw)
            print("RAN", type(out).__name__, float(out.gather(torch.tensor([20, 0])).sum()), flush=True)
        except MemoryError as e:
            print("STOPPED", type(e).__name__, str(e)[:80], flush=True)
    ''')
    r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "RAN RowPatch 64.0" in r.stdout, (r.returncode, r.stdout, r.stderr[-800:])
