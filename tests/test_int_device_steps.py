"""A require of one bool (the count check of a traced nonzero) and a flip of a bool or integer tensor
compile to exact device steps (the reference implementation on the executor's own tensors, checked
exactly), not float64 fallbacks: Kolibri 1.1's indexer on transformers 5.25 has both
(testing_hf.FALLBACK_GAPS_2026)."""

import pytest
import torch

from truestar import ir

pytest.importorskip("numba")


class _FlipCount(torch.nn.Module):
    def forward(self, x):
        mask = torch.flip(x > 0, dims=[1])                       # a bool flip
        pos = torch.flip(torch.cumsum(mask.long(), 1), dims=[0])  # an integer flip
        keep = torch.nonzero(mask.reshape(-1))[:, 0]              # a traced count, checked by a require
        return x.reshape(-1).index_select(0, keep) * 2.0, pos.to(x.dtype)


def _x(seed):
    return torch.randn(3, 5, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_scalar_require_and_integer_flips_compile_without_fallback(device):
    from truestar.compiler import compile_program

    x = _x(0)
    prog = ir.import_traced(_FlipCount().eval(), (x.double(),))
    assert {"require", "flip"} <= {n.op for n in prog.nodes}
    cp = compile_program(prog, device, "float32", allow_fallback=False)
    got = cp([x.to(device)])
    want = _FlipCount()(x)
    assert all(torch.equal(g.cpu(), w) for g, w in zip(got, want))
    assert not cp.report.fallbacks
    other = next(y for y in (_x(s) for s in range(1, 20)) if int((y > 0).sum()) != int((x > 0).sum()))
    with pytest.raises(Exception, match="TS505"):
        cp([other.to(device)])
