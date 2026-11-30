"""The ``require`` IR op and the Idefics padding image (truestar.ir.require, truestar.ir.hf_vision).

The model below has the image path of transformers 5.24's Idefics2 and Idefics3: images that are all
0.0 are dropped with a boolean selection and the features are split by the number of images left per
row, then merged into the positions of the prompt's image tokens. It lives in a module of its own
with the class and module name the lowering matches, so the test needs no transformers; the real
models run in tests/test_hf_text.py.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from truestar import ir
from truestar.compiler import compile_program
from truestar.ir.autodiff import grad
try:
    from truestar.ir.require import RuntimeRequirementError
except ImportError:                     # before the op: the tests below fail on what the program does
    RuntimeRequirementError = RuntimeError

F64 = torch.float64
_SRC = '''
import torch
import torch.nn as nn


class Idefics3Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Linear(12, 8)

    def get_image_features(self, pixel_values):
        b, n = pixel_values.shape[:2]
        pixel_values = pixel_values.view(b * n, *pixel_values.shape[2:])
        values = pixel_values.shape[1:].numel()
        real = (pixel_values == 0.0).sum(dim=(-1, -2, -3)) != values
        per_row = real.view(b, n).sum(dim=1)
        pixel_values = pixel_values[real].contiguous()
        features = self.vision(pixel_values.flatten(1)).unsqueeze(1)
        return [f.reshape(-1, f.shape[-1]) for f in features.split(per_row.tolist())]

    def forward(self, text, pixel_values):
        features = torch.cat(self.get_image_features(pixel_values), 0)
        # the image token positions: the first n of each row (the real models compare the ids)
        mask = (torch.arange(text.shape[1]) < pixel_values.shape[1])[None, :, None].expand_as(text)
        return text.masked_scatter(mask, features)
'''


@pytest.fixture(scope="module")
def model():
    mod = types.ModuleType("transformers.models.truestar_test_idefics3")
    exec(compile(_SRC, "truestar_test_idefics3.py", "exec"), mod.__dict__)
    sys.modules[mod.__name__] = mod
    torch.manual_seed(0)
    yield mod.Idefics3Model().eval().double()
    sys.modules.pop(mod.__name__, None)


def _inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(3, 4, 8, dtype=F64, generator=g), torch.randn(3, 2, 3, 2, 2, dtype=F64, generator=g)


def test_every_image_real_is_the_model(model):
    text, pixels = _inputs()
    prog = ir.import_module(model, (text, pixels))
    assert prog.op_counts().get("require") == 1, prog.op_counts()
    with torch.no_grad():
        assert (ir.run(prog, text, pixels)[0] - model(text, pixels)).abs().max() < 1e-14
    almost = pixels.clone()
    almost[2, 0] = 0.0
    almost[2, 0, 1, 1, 1] = 5e-324          # one subnormal pixel: a real image for the model too
    with torch.no_grad():
        assert (ir.run(prog, text, almost)[0] - model(text, almost)).abs().max() < 1e-14


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_an_image_of_zeros_raises_where_the_model_raises(model, zero, monkeypatch):
    """Until this op the row came back as NaN without a word."""
    text, pixels = _inputs()
    prog = ir.import_module(model, (text, pixels))
    zeroed = pixels.clone()
    zeroed[1, 1] = zero                     # image 3 of 6
    with torch.no_grad(), pytest.raises(RuntimeError):
        model(text, zeroed)                 # masked_scatter: fewer features than image tokens
    with pytest.raises(RuntimeRequirementError, match=r"an input image is all zero.*index \(3,\) of \(6,\)"):
        ir.run(prog, text, zeroed)
    for verify in ("first", "0"):           # it is the model's condition, not a check of the arithmetic
        monkeypatch.setenv("TRUESTAR_VERIFY", verify)
        cp = compile_program(prog, "cpu", "float32")
        assert not cp.report.fallbacks, cp.report.fallbacks
        with pytest.raises(RuntimeRequirementError, match="all zero"):      # also as the first call
            cp([text.float(), zeroed.float()])
        good = cp([text.float(), pixels.float()])[0]
        assert torch.isfinite(good).all()
        with pytest.raises(RuntimeRequirementError, match="all zero"):
            cp([text.float(), zeroed.float()])
        assert torch.equal(cp([text.float(), pixels.float()])[0], good)     # usable after the error


def test_the_gradient_is_the_models_and_its_program_raises_too(model):
    text, pixels = _inputs()
    prog = ir.import_module(model, (text, pixels))
    names = [v.name for v in prog.params if v.type.dtype.is_floating_point]
    step = grad(prog, wrt=names, of=[0], seed="ones")
    got = dict(zip(names, ir.run(step, text, pixels)[1:]))
    model.zero_grad(set_to_none=True)
    model(text, pixels).sum().backward()
    for n, p in model.named_parameters():
        assert (got[n] - p.grad).abs().max() < 1e-13, n
    pixels[0, 0] = 0.0
    with pytest.raises(RuntimeRequirementError):
        ir.run(step, text, pixels)


def test_the_exported_artifact_raises(model, tmp_path):
    from truestar import export
    text, pixels = _inputs()
    path = tmp_path / "m.tsx"
    export.export(model, (text, pixels), output=str(path), dynamic_batch=False)
    runner = export.load(str(path))
    runner(text, pixels)
    with pytest.raises(RuntimeRequirementError, match="all zero"):
        runner(text, torch.zeros_like(pixels))


def test_the_error_carries_its_registered_code():
    from truestar.codes import CODES
    from truestar.ir import require  # noqa: F401
    assert CODES["TS505"][:2] == ("error", "runtime_requirement_failed")
    with pytest.raises(RuntimeRequirementError) as info:
        torch.ops.truestar.require(torch.tensor([True, False]), "x must be positive")
    assert info.value.code == "TS505" and str(info.value).startswith("[TS505] x must be positive")


def test_the_op_takes_a_bool_and_a_message():
    from truestar.ir import require  # noqa: F401
    from truestar.ir.core import TensorType
    from truestar.ir.shapes import ShapeError, infer_outputs
    with pytest.raises(ShapeError, match="bool tensor"):
        infer_outputs("require", [TensorType(F64, (2,))], {"message": "m"})
    with pytest.raises(ShapeError, match="message"):
        infer_outputs("require", [TensorType(torch.bool, (2,))], {})
    with pytest.raises(RuntimeRequirementError, match=r"index \(1, 0\) of \(2, 2\)"):
        torch.ops.truestar.require(torch.tensor([[True, True], [False, False]]), "m")
    assert torch.ops.truestar.require(torch.zeros(0, dtype=torch.bool), "m").shape == (0,)
    assert torch.ops.truestar.require(torch.tensor(True), "m").item() is True


class _ScatteredMask(torch.nn.Module):
    """A bool mask built by select_scatter (SmolVLM's per image check writes one row of it), then
    required: the compiled select_scatter stored the bool as float32 0/1, and require's ``~`` raised
    TypeError instead of the model's error (test_hf_text padding_image[smolvlm], cover4 11-29)."""

    def forward(self, x):
        ok = torch.ones(x.shape[0], dtype=torch.bool)
        ok = ok.select_scatter(x[1].abs().sum() > 0, 0, 1)
        ok = torch.ops.truestar.require(ok, "an input row is all zero")
        return torch.where(ok[:, None], x, torch.nan)


def test_a_mask_written_by_select_scatter_stays_bool_when_compiled():
    import truestar.ir.require  # noqa: F401  (registers torch.ops.truestar.require)

    x = torch.randn(3, 4, dtype=F64)
    prog = ir.import_module(_ScatteredMask(), (x,))
    cp = compile_program(prog, "cpu", "float32")
    assert torch.equal(cp([x.float()])[0], x.float())
    bad = x.clone()
    bad[1] = 0.0
    with pytest.raises(RuntimeRequirementError, match="all zero"):
        cp([bad.float()])
