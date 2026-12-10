"""Boolean mask indexing whose mask the input reaches (cov80, 2026-12-08): ``x[mask]`` imports as a
chain of programs split at the mask (ir/split_import.py, torch's own definition
x[mask.nonzero().unbind(1)]), ``x[mask] = values`` with one values row per kept entry imports as a
checked masked scatter (importer._masked_rows_put), and the vision language splice of InternVL's
Hub code (image rows picked by flags, written into the image tokens of the text) imports as a chain
whose last stage holds the traced count (TS2254 for another). Values equal torch's in float64."""

import pytest
import torch

from truestar import ir
from truestar.ir.core import UnsupportedOpError
from truestar.ir.split_import import ProgramChain

F64 = torch.float64


class _Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *xs):
        return self.fn(*xs)


def _close(got, want):
    assert got.shape == want.shape, (got.shape, want.shape)
    if want.numel():
        assert (got.to(want.dtype) - want).abs().max() <= 1e-12 * max(want.abs().max().item(), 1.0)


ROWS = {
    "rows_kept": lambda x: x[x[:, 0] > 0] * 2.0 + 1.0,
    "rows_then_reduce": lambda x: x[x[:, 1] < 0.2].exp().sum(0),
    "full_mask": lambda x: x[x > 0.1] - 0.5,
}


@pytest.mark.parametrize("name", sorted(ROWS))
def test_a_mask_the_input_reaches_imports_as_a_chain_equal_to_torch(name):
    """Fail before: TS860 (boolean mask indexing has a data dependent shape)."""
    fn = ROWS[name]
    x = torch.randn(6, 5, generator=torch.Generator().manual_seed(3), dtype=F64)
    prog = ir.import_module(_Call(fn), (x,))
    assert isinstance(prog, ProgramChain)
    g = torch.Generator().manual_seed(4)
    for t in (x, -x, x.abs() + 1.0, torch.randn(6, 5, generator=g, dtype=F64)):
        _close(ir.run(prog, t)[0], fn(t))


def test_an_index_with_a_mask_of_sizes_only_is_still_folded():
    """A mask no input reaches keeps its one program form (ir/mask_fold.py), as before."""
    w = torch.nn.Parameter(torch.randn(4, 3, dtype=F64))

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = w

        def forward(self, x):
            keep = torch.arange(x.shape[1]) % 2 == 0
            return x[:, keep] @ self.w[: (x.shape[1] + 1) // 2]

    x = torch.randn(2, 7, dtype=F64)
    prog = ir.import_module(M(), (x,))
    assert not isinstance(prog, ProgramChain)
    _close(ir.run(prog, x)[0], M()(x))


def _put(x, v):
    x = x.clone()
    x[x[:, 0] > 0] = v
    return x


def test_masked_rows_put_is_one_checked_program():
    """Fail before: TS860 (x[mask] = values with more than one value)."""
    x = torch.randn(5, 3, generator=torch.Generator().manual_seed(5), dtype=F64)
    x[:, 0] = torch.tensor([1.0, -1.0, 2.0, -3.0, 0.5], dtype=F64)        # 3 kept
    v = torch.randn(3, 3, generator=torch.Generator().manual_seed(6), dtype=F64)
    prog = ir.import_module(_Call(_put), (x, v))
    assert not isinstance(prog, ProgramChain)
    _close(ir.run(prog, x, v)[0], _put(x, v))
    y = x.clone()
    y[:, 0] = torch.tensor([-1.0, 4.0, 2.0, 1.0, -0.5], dtype=F64)       # 3 kept, other rows
    _close(ir.run(prog, y, v)[0], _put(y, v))
    z = x.clone()
    z[:, 0] = 1.0                                                          # 5 kept: torch raises too
    with pytest.raises(RuntimeError):
        _put(z, v)
    with pytest.raises(Exception) as e:
        ir.run(prog, z, v)
    assert "rows of values" in str(e.value)


class _Splice(torch.nn.Module):
    """InternVL's splice: image features of the flagged images written into the image tokens."""

    TOK = 7

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(8)
        self.emb = torch.nn.Embedding(16, 6).double()
        self.proj = torch.nn.Linear(5, 6).double()
        self.head = torch.nn.Linear(6, 4).double()
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g, dtype=F64)

    def forward(self, pix, ids, flags):
        vit = self.proj(pix)[flags == 1]                     # [kept images, tokens, C]
        e = self.emb(ids)
        b, n, c = e.shape
        e = e.reshape(b * n, c)
        sel = ids.reshape(b * n) == self.TOK
        e[sel] = e[sel] * 0.0 + vit.reshape(-1, c)
        return self.head(e.reshape(b, n, c))


def _splice_inputs(seed, flags, starts):
    g = torch.Generator().manual_seed(seed)
    pix = torch.randn(2, 3, 5, generator=g, dtype=F64)
    ids = torch.randint(0, 6, (2, 6), generator=g)
    for row, s in enumerate(starts):
        if s is not None:
            ids[row, s:s + 3] = _Splice.TOK
    return pix, ids, torch.tensor(flags).reshape(2, 1).squeeze(-1)


def test_the_vision_language_splice_imports_and_holds_its_count():
    """Fail before: TS860 at vit[flags == 1]. Other token positions at the traced count match torch;
    another image count stops with TS2254 (the last stage holds the traced count)."""
    m = _Splice().eval()
    args = _splice_inputs(9, [1, 1], [1, 2])
    prog = ir.import_module(m, args)
    assert isinstance(prog, ProgramChain)
    with torch.no_grad():
        _close(ir.run(prog, *args)[0], m(*args))
        moved = _splice_inputs(10, [1, 1], [3, 0])
        _close(ir.run(prog, *moved)[0], m(*moved))
        one = _splice_inputs(11, [1, 0], [2, None])
        m(*one)                                              # torch runs it: one image, 3 tokens
    with pytest.raises(UnsupportedOpError) as e:
        ir.run(prog, *one)
    assert e.value.code == "TS2254"


def test_mask_chains_keep_dynamic_shapes_refused():
    x = torch.randn(6, 5, dtype=F64)
    with pytest.raises(UnsupportedOpError) as e:
        ir.import_module(_Call(ROWS["rows_kept"]), (x,), dynamic_shapes=(({0: torch.export.Dim("n", min=2)},),))
    assert "data dependent shape" in str(e.value) and not isinstance(e.value, ProgramChain)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_compiled_mask_chain_is_bitwise_on_rerun(device):
    from truestar.compiler import compile_program

    m = _Splice().eval()
    args = _splice_inputs(9, [1, 1], [1, 2])
    prog = ir.import_module(m, args)
    cp = compile_program(prog, device, "float32")
    xs = [a.float().to(device) if a.is_floating_point() else a.to(device) for a in args]
    a, b = (cp(xs)[0].cpu() for _ in range(2))
    with torch.no_grad():
        want = m(*args)
    assert torch.equal(a, b) and a.shape == want.shape
    assert (a.double() - want).abs().max() <= 1e-5 * max(want.abs().max().item(), 1.0)
