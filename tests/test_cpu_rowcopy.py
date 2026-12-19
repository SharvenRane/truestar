"""The flat form's row copies (cpu_backend._Gen.copy_plan, cpu_shared.rowcopy32 / rowcopy64): a
kernel whose element is, under conditions on the row alone, a load of an input of the output's
dtype along the last axis (torch.cat and torch.stack lower to wheres on the row index over such
loads) stores each row by a copy of addresses. Its bits must be the plain loop nest's
(cpu_backend.TILE off): every value as itself, a NaN as the canonical quiet NaN, -0, infinities and
subnormals kept, on contiguous and strided inputs, symbolic sizes, and a pad value where a strided
index falls outside its input."""

import math

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar import ir  # noqa: E402
from truestar import kernel as K  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402


SPECIAL = [math.inf, -math.inf, math.nan, -0.0, 1e-40, -1e-45, 3e38, 0.0]


def _special(shape, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(shape, generator=g).to(dtype)
    flat = t.view(-1)
    for i, v in enumerate(SPECIAL * 3):
        flat[(i * 7919) % flat.numel()] = v
    # NaNs with payloads, a signaling one and a negative one: stored as the canonical NaN
    iv = flat.view(torch.int32 if dtype == torch.float32 else torch.int64)
    pays = (0x7F800001, -0x3FFFFF) if dtype == torch.float32 else (0x7FF0000000000001, -0x7FFFFFFFFFFFF)
    for i, p in enumerate(pays):
        iv[(i * 104729 + 3) % flat.numel()] = p
    return t


class Stack(torch.nn.Module):
    def forward(self, a, b, c, d):
        return torch.stack([a, b, c, d]), torch.cat([a, d], dim=2)


def _same(got, want, canonical=True):
    """want's bits (the plain loop nest), up to the NaN: a NaN of got is the canonical one (the
    store of the generated kernels; an output torch writes keeps its NaN, canonical False)."""
    iv = torch.int32 if got.dtype == torch.float32 else torch.int64
    canon = 0x7FC00000 if got.dtype == torch.float32 else 0x7FF8000000000000
    nan = torch.isnan(want)
    assert torch.equal(torch.isnan(got), nan)
    assert torch.equal(got[~nan].view(iv), want[~nan].view(iv))
    if canonical:
        assert (got[nan].view(iv) == canon).all()


def _compiled(tile, dtype, monkeypatch):
    from torch.export import Dim
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
    x = torch.zeros(1, 2, 16, 40, dtype=torch.float64)
    S = Dim("S", min=2, max=4096)
    prog = ir.import_module(Stack().double(), (x, x.clone(), x.clone(), x.clone()),
                            dynamic_shapes=({2: S}, {2: S}, {2: S}, {2: S}), name="stack_rows")
    return compile_program(prog, "cpu", dtype)


def _sources(cp):
    return "\n".join(st.ck.art.source for st in cp.plan.steps if getattr(st, "ck", None) is not None
                     and getattr(st.ck, "art", None) is not None)


@pytest.mark.parametrize("dtype", ["float32"])
def test_stack_and_cat_take_row_copies_with_the_loop_nest_bits(dtype, monkeypatch):
    tdt = torch.float32 if dtype == "float32" else torch.float64
    old = _compiled("0", dtype, monkeypatch)
    new = _compiled("1", dtype, monkeypatch)
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    w = "32" if dtype == "float32" else "64"
    assert f"_rowcopy{w}(" in _sources(new) and "_rowcopy" not in _sources(old)
    iv = torch.int32 if dtype == "float32" else torch.int64
    for s, seed in ((16, 1), (37, 2), (256, 3)):
        args = [_special((1, 2, s, 40), seed + 10 * i, tdt) for i in range(4)]
        # strided inputs: a view of every other row of a wider buffer, and a transposed copy
        wide = _special((1, 2, 2 * s, 40), seed + 99, tdt)
        args[1] = wide[:, :, ::2]
        args[2] = _special((1, 2, 40, s), seed + 77, tdt).transpose(2, 3)
        got, want = new(list(args)), old(list(args))
        for n_, (g_, w_) in enumerate(zip(got, want)):
            assert g_.shape == w_.shape
            _same(g_, w_, canonical=n_ == 0)
        ref = torch.stack(args)
        ok = ~torch.isnan(ref)
        assert torch.equal(got[0][ok].view(iv), ref[ok].view(iv))
        assert torch.isnan(got[0][~ok]).all()


def _both(k):
    from truestar.kernel import cpu_backend
    fs = []
    for tile in (False, True):
        cpu_backend.TILE = tile
        try:
            fs.append(K.compile(k, "cpu"))
        finally:
            cpu_backend.TILE = True
    return fs


def test_float64_rows_and_a_plain_load_take_row_copies():
    """float64 buffers (rowcopy64), a where on the row between two inputs, one of them read with
    a stride of two along the row (the strided element loop of the copy)."""
    R, N = K.sym("R"), 19
    x, z = K.buffer("x", (R, N), "float64"), K.buffer("z", (R, N), "float64")
    i, j = K.axis("i", R), K.axis("j", N)
    k = K.kernel("rows64", [K.output("y", (i, j), K.where(K.index(i) < 3, x[i, j], z[i, j]), "float64")])
    old, new = _both(k)
    assert "_rowcopy64(" in new.art.source and "_rowcopy" not in old.art.source
    for r in (1, 4, 11):
        a = _special((r, N), r, torch.float64)
        b = _special((r, 2 * N), r + 5, torch.float64)[:, ::2]
        got, want = new(x=a, z=b), old(x=a, z=b)
        _same(got, want)


def test_a_pad_value_outside_the_input_is_stored_rounded():
    """A strided load with a pad (a shifted read, as conv padding lowers): rows whose index falls
    outside the input store the pad value rounded to float32, as the generated store rounds it."""
    R, N = K.sym("R"), 24
    x = K.buffer("x", (R, N))
    i, j = K.axis("i", R), K.axis("j", N)
    ld = K.Load(x, [K.strided([(i, 1)], offset=-2), j], pad=0.1)
    k = K.kernel("shift_pad", [K.output("y", (i, j), K.where(K.index(i) < 5, ld, x[i, j]))])
    old, new = _both(k)
    assert "_rowfill32(" in new.art.source and "_rowcopy32(" in new.art.source
    for r in (1, 3, 9):
        a = _special((r, N), r)
        got, want = new(x=a), old(x=a)
        _same(got, want)
        assert got[0, 0].item() == float(np.float32(0.1))
