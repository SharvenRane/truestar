"""A crash inside the float64 checks is named, never read as "no derivation" (TS1655).

Until 2026-11-28 every evaluation the checks fall back from (the derived bound of a region, of the
program, its cut verdict, the float32 reference, the decision replay) caught any exception as "not
available". A device mismatch in every CUDA region derivation then refused correct kernels with no
word about the verifier (resnet18's AdamW step). Here a region value is pushed over the fixed bar
(tolerance 0) so its derived bound runs, and the derivation is planted with a fault: a plain
RuntimeError must surface as VerifierFaultWarning naming the region value, appear in the refusal,
and raise with TRUESTAR_VERIFY_FAULTS=raise; an op the error model does not cover (IRError) stays a
quiet "not available".
"""

import os
import tempfile
import warnings

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar import tolerance as TL  # noqa: E402
from truestar.compiler import ProgramMismatchError, compile_program  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.ir.core import IRError  # noqa: E402


def _program(scale):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(32, 48), nn.Tanh(), nn.Linear(48, 16)).eval()
    with torch.no_grad():
        m[0].weight.mul_(scale)      # each test its own kernels (a verified binary is not checked again)
    x = torch.randn(8, 32, generator=torch.Generator().manual_seed(1))
    return ir.import_module(m, (x,), name=f"faults{scale}"), x


def _force_region_over_bar(monkeypatch):
    forced = []
    real = R._compare

    def compare(name, out, ref, tol, mag=None):
        if not forced and tol > 0 and mag is None and out.is_floating_point():
            forced.append(name)
            return real(name, out, ref, 0.0, mag)
        return real(name, out, ref, tol, mag)
    monkeypatch.setattr(R, "_compare", compare)
    # the term magnitude measure would accept a sum first; this test is about the derived bound
    monkeypatch.setattr(R.GroupCheck, "_within_term_magnitude", lambda *a, **k: False)
    return forced


@pytest.mark.parametrize("planted", ["runtime", "irerror"])
def test_a_planted_fault_in_the_region_derivation_surfaces(monkeypatch, planted):
    """Fails on the code before: the RuntimeError was swallowed and the refusal said nothing of it."""
    monkeypatch.delenv("TRUESTAR_VERIFY_FAULTS", raising=False)
    prog, x = _program(1.0 if planted == "runtime" else 1.25)
    forced = _force_region_over_bar(monkeypatch)

    def broken(*a, **kw):
        raise (RuntimeError("planted verifier bug") if planted == "runtime" else IRError("op not modeled"))
    monkeypatch.setattr(TL, "close_report", broken)
    cp = compile_program(prog, "cpu", "float32")
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        with pytest.raises(ProgramMismatchError) as e:
            cp([x])
    faults = [w for w in got if issubclass(w.category, R.VerifierFaultWarning)]
    assert forced
    if planted == "runtime":
        assert len(faults) >= 1 and "TS1655" in str(faults[0].message) and "planted verifier bug" in str(faults[0].message)
        assert f"%{forced[0]}" in str(faults[0].message)
        assert "TS1655" in str(e.value)
    else:
        assert not faults and "TS1655" not in str(e.value)


def test_verify_faults_raise_mode_raises_the_planted_fault(monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY_FAULTS", "raise")
    prog, x = _program(1.5)
    _force_region_over_bar(monkeypatch)

    def broken(*a, **kw):
        raise RuntimeError("planted verifier bug")
    monkeypatch.setattr(TL, "close_report", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="planted verifier bug"):
            compile_program(prog, "cpu", "float32")([x])
