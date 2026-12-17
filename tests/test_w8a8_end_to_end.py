"""W8A8 programs (formats that quantize their activations at run time: block FP8 and ``int8_dyn``)
are judged end to end against a float64 reference that takes each ``quant_linear`` boundary from the
activations the device really fed it (compiler/runtime.py ``Runtime.quant_boundary``).

Before that rule (b7402d53 and earlier) the whole program reference quantized activations that
differ from the device's by upstream rounding, so codes moved at ties and a correct compiled model
was refused end to end (0.149 against the 0.046 bar for block FP8 in float16). The rule must not
open a hole: a quantized kernel whose scale is 1% off, with its own first call check switched off,
is still refused by the program checks.

``int8_dyn`` has no checkpoint format to import, so its model is the block FP8 test folder with each
linear's weight requantized to ``int8_dyn`` while it loads."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from truestar import models
from truestar.quant import ckpt
from truestar.quant import formats as F
from truestar.quant import native as QN

from test_quant_native import V, _fp8_folder, _ids

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")
SPECS = ["fp8_e4m3:b128", "int8_dyn"]


def _folder(tmp_path, spec, monkeypatch):
    """The quantized test folder; for ``int8_dyn`` every block FP8 weight is requantized as it loads."""
    qdir, _ = _fp8_folder(str(tmp_path))
    if spec != "fp8_e4m3:b128":
        real = ckpt.from_fp8

        def as_spec(*a, **kw):
            w = real(*a, **kw)
            return F.quantize_weight(w.dequantize().float(), spec)
        monkeypatch.setattr(ckpt, "from_fp8", as_spec)
    return qdir


def _fp8_refused_here(spec):
    """True on a GPU below sm_89 for an fp8 spec: the activation quantizer runs on the e4m3 hardware
    path and refuses there by name (TS1890, no other format is run in its place), so the end to end
    runs below assert that refusal instead of a model result."""
    return spec == "fp8_e4m3:b128" and torch.cuda.get_device_capability() < (8, 9)


def _assert_fp8_refused(tmp_path, monkeypatch, spec, dt, exdt):
    from truestar.compiler import CompiledExecutor
    from truestar.quant.kernels import QuantKernelError
    with pytest.raises(QuantKernelError, match="TS1890"):
        qdir = _folder(tmp_path, spec, monkeypatch)
        lm = models.from_pretrained(qdir, dtype=dt, executor=CompiledExecutor("cuda", exdt))
        lm(_ids())


def _scale_off(monkeypatch, rel=0.01):
    """A wrong quantized kernel: its scales are ``rel`` off, and its own first call check is off."""
    real = QN.run

    def wrong(x, qw, bias=None, verify=True):
        bad = dataclasses.replace(qw, scale=qw.scale * (1.0 + rel))
        return real(x, bad, bias, verify=False)
    monkeypatch.setattr(QN, "run", wrong)


@cuda
@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("dt,exdt", [("f16", "float16"), ("bf16", "bfloat16")])
def test_a_correct_w8a8_model_passes_end_to_end_on_cuda(tmp_path, monkeypatch, spec, dt, exdt):
    from truestar.compiler import CompiledExecutor
    if _fp8_refused_here(spec):
        return _assert_fp8_refused(tmp_path, monkeypatch, spec, dt, exdt)
    qdir = _folder(tmp_path, spec, monkeypatch)
    lm = models.from_pretrained(qdir, dtype=dt, executor=CompiledExecutor("cuda", exdt))
    assert lm.info.quant == spec
    logits = lm(_ids())
    assert logits.shape == (2, 6, V) and torch.isfinite(logits).all()


@cuda
@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("dt,exdt", [("f16", "float16"), ("bf16", "bfloat16")])
def test_a_w8a8_kernel_with_a_1pct_scale_error_is_refused_on_cuda(tmp_path, monkeypatch, spec, dt, exdt):
    from truestar.compiler import CompiledExecutor
    from truestar.compiler.runtime import ProgramMismatchError
    if _fp8_refused_here(spec):
        return _assert_fp8_refused(tmp_path, monkeypatch, spec, dt, exdt)
    qdir = _folder(tmp_path, spec, monkeypatch)
    _scale_off(monkeypatch)
    lm = models.from_pretrained(qdir, dtype=dt, executor=CompiledExecutor("cuda", exdt))
    with pytest.raises(ProgramMismatchError):
        lm(_ids())


@pytest.mark.parametrize("spec", SPECS)
def test_a_correct_w8a8_model_passes_end_to_end_on_the_cpu(tmp_path, monkeypatch, spec):
    """On the CPU the quant_linear step is the float64 reference rounded once, fed float32
    activations: the end to end reference must take the codes of those, not of its own float64
    activations."""
    from truestar.compiler import CompiledExecutor
    qdir = _folder(tmp_path, spec, monkeypatch)
    lm = models.from_pretrained(qdir, dtype="f32", executor=CompiledExecutor("cpu", "float32"))
    logits = lm(_ids())
    assert logits.shape == (2, 6, V) and torch.isfinite(logits).all()


@pytest.mark.parametrize("spec", SPECS)
def test_a_w8a8_step_with_a_1pct_scale_error_is_refused_on_the_cpu(tmp_path, monkeypatch, spec):
    from truestar.compiler import CompiledExecutor
    from truestar.compiler.runtime import ProgramMismatchError
    qdir = _folder(tmp_path, spec, monkeypatch)
    _scale_off(monkeypatch)
    lm = models.from_pretrained(qdir, dtype="f32", executor=CompiledExecutor("cpu", "float32"))
    with pytest.raises(ProgramMismatchError):
        lm(_ids())


@pytest.mark.parametrize("spec", ["int8_dyn"])
def test_a_cpu_step_with_a_1e5_scale_error_is_refused_by_the_kernel_bound(tmp_path, monkeypatch, spec):
    """float32 on the CPU: a quant_linear step 1e-5 off (about 170 units of float32) is under the
    fixed float32 region tolerance (2e-5) but far over the int8_dyn kernel bound (quant/verify.py
    bound: exact int32 sums, so only the scale and output roundings), which now judges every
    quant_linear output of a region check. Block FP8's bound keeps a 16 sqrt(K) float32 accumulation
    term (about 1.1e-5 of sum |terms| at K 128), so 1e-5 is inside it in float32."""
    from truestar.compiler import CompiledExecutor
    from truestar.compiler.runtime import ProgramMismatchError
    qdir = _folder(tmp_path, spec, monkeypatch)
    _scale_off(monkeypatch, 1e-5)
    lm = models.from_pretrained(qdir, dtype="f32", executor=CompiledExecutor("cpu", "float32"))
    with pytest.raises(ProgramMismatchError, match="quantized kernel bound"):
        lm(_ids())
