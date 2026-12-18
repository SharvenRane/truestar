"""An interpolation of a float32 value inside a float64 import (the model's own ``.float()``) keeps its
table exact: the importer contracts with a float64 table between casts, which the reference keeps
exact, as it keeps the ``.float()`` (ir.reference.exact_float32_casts). C-RADIOv2's 128 to 4
align_corners resize in Nemotron Parse was 3.5e-8 off its float64 PyTorch copy with the weights
rounded to float32 (hf top 80 row nemotron_parse). Every other table is stored as before: a float32
import, a float64 value, and a table float32 holds exactly."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from truestar import ir
from truestar.ir import reference as iref


class _Resize(nn.Module):
    def __init__(self, size, mode="bilinear", align=True, cast=True):
        super().__init__()
        self.size, self.mode, self.align, self.cast = size, mode, align, cast

    def forward(self, x):
        y = x.float() if self.cast else x
        return F.interpolate(y, size=self.size, mode=self.mode, align_corners=self.align).to(x.dtype)


def _tables(prog):
    return {p.name: (p.type.dtype, prog.param_data[p.name].dtype) for p in prog.params
            if prog.param_data[p.name].dim() > 0}


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_a_float32_resize_in_a_float64_import_is_exact(mode):
    """Fails before: the table was rounded to float32 (about 1e-8 off)."""
    torch.manual_seed(0)
    m = _Resize((4, 5), mode).eval()
    x = torch.randn(1, 2, 128, 96, dtype=torch.float64)
    prog = ir.import_module(m, (x,))
    with torch.no_grad(), iref.exact_float32_casts():
        want = m(x)
    got = iref.run(prog, x)[0]
    assert float((got - want).abs().max()) < 1e-13
    # 128 to 4 rounds in float32 (steps of 127 / 3); 96 to 5 does not (steps of 23.75), so it stays float32
    assert sorted(_tables(prog).values(), key=str) == [(torch.float32, torch.float32), (torch.float64, torch.float64)]


def test_other_tables_are_stored_as_before():
    """A float32 import and a float64 value keep their declared table; a table float32 holds
    exactly (a 2x align_corners=False resize: weights of quarters) takes no casts."""
    torch.manual_seed(0)
    x32 = torch.randn(1, 2, 16, 12)
    prog = ir.import_module(_Resize((4, 5)).eval(), (x32,))
    assert all(t == (torch.float32, torch.float32) for t in _tables(prog).values())
    x64 = x32.double()
    prog = ir.import_module(_Resize((4, 5), cast=False).eval(), (x64,))
    assert all(t == (torch.float64, torch.float64) for t in _tables(prog).values())
    prog = ir.import_module(_Resize((32, 24), align=False).eval(), (x64,))
    assert not _tables(prog) or all(t == (torch.float32, torch.float32) for t in _tables(prog).values())
    casts = [n for n in prog.nodes if n.op == "cast" and n.output.type.dtype == torch.float64]
    assert len(casts) == 1                    # the model's own .to(x.dtype) only


def test_the_float32_compile_of_the_float64_import_still_matches():
    """compile in float32: the float64 table is read in float32, the result is within the float32 bar."""
    pytest.importorskip("numba")
    from truestar.compiler import compile_program

    torch.manual_seed(0)
    m = _Resize((4, 5)).eval()
    x = torch.randn(1, 2, 128, 96, dtype=torch.float64)
    prog = ir.import_module(m, (x,))
    cp = compile_program(prog, "cpu", "float32", allow_fallback=False)
    (got,) = cp([x.float()])
    want = m(x.float())
    assert torch.allclose(got.float(), want, rtol=1e-5, atol=1e-5)
