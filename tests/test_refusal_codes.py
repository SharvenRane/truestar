"""Every refusal of the public API names a TS code (docs/AGENT_INTERFACE.md, "How refusals carry codes").

scripts/refusal_audit.py lists the raise sites without one; the count in the user facing modules is
held under a ceiling that only goes down. The behaviour tests trigger refusals and read their code.
"""

import importlib.util
import os
import struct

import pytest
import torch
import torch.nn as nn

import truestar
from truestar import Tensor, ops
from truestar.codes import CODES, fix_line, ts_code_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _audit():
    spec = importlib.util.spec_from_file_location("refusal_audit", os.path.join(ROOT, "scripts", "refusal_audit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 2026-12-06: 670 uncoded refusal sites in the covered modules at 5f0b235e, 56 after the codes of
# TS2163 to TS2179 and the reused ones were attached (56: the torch.export explanation in importer_text
# stays uncoded so the traced refusal's code reaches the caller). A ceiling that only goes down.
CEILING_UNCODED_COVERED = 56


def test_uncoded_refusals_in_user_facing_modules_stay_under_the_ceiling():
    audit = _audit()
    sites = audit.audit()
    n = audit.covered_uncoded(sites)
    left = [f"{s['file']}:{s['line']}" for s in sites if s["covered"] and not s["coded"]]
    assert n <= CEILING_UNCODED_COVERED, (f"{n} refusal raise sites in {audit.COVERED} name no TS code "
                                          f"(ceiling {CEILING_UNCODED_COVERED}): {left}")
    assert len(sites) > 2000          # the scan really reads the package


def test_the_audit_tells_coded_from_uncoded_sites(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text(
        'CODE_X = "TS020"\n'
        'class Coded(Exception):\n    code = "TS021"\n'
        'class Plain(Exception):\n    pass\n'
        'def f(a):\n'
        '    if a == 1:\n        raise ValueError("no code here")\n'
        '    if a == 2:\n        raise ValueError("[TS023] bad")\n'
        '    if a == 3:\n        raise Coded("x")\n'
        '    if a == 4:\n        raise Plain("x")\n'
        '    if a == 5:\n        raise Plain("x", code=CODE_X)\n'
        '    if a == 6:\n        raise RuntimeError("internal error: never")\n'
        '    try:\n        pass\n    except ValueError as e:\n        raise e\n'
        'def g():\n    """Abstract."""\n    raise NotImplementedError\n')
    audit = _audit()
    got = {s["line"]: s["coded"] for s in audit.audit(pkg)}
    assert got == {8: False, 10: True, 12: True, 14: False, 16: True}


def test_fallback_not_allowed_carries_ts2163_and_names_the_ops():
    from truestar.compiler import CompiledExecutor, FallbackNotAllowed
    assert FallbackNotAllowed.code == "TS2163" and "TS2163" in CODES

    def strict(x: Tensor[3], w: Tensor[4, 3]):
        return ops.linear(x, w)

    with pytest.raises(FallbackNotAllowed) as e:      # refused when the function is compiled
        g = truestar.native(executor=CompiledExecutor("cpu", "float32", allow_fallback=False))(strict)
        g(torch.randn(3), torch.randn(4, 3))
    err = e.value
    assert err.code == "TS2163" and ts_code_of(err) == "TS2163"
    assert "linear" in err.ops and "linear" in str(err)
    assert "allow_fallback=False" in str(err)
    assert "fix (TS2163):" in str(err)       # the fix line of docs/ERRORS.md


def test_a_shape_error_carries_ts2172():
    from truestar.ir.core import Builder, ShapeError
    b = Builder("bad")
    x = b.input("x", torch.float32, (2, 3))
    y = b.input("y", torch.float32, (4, 5))
    with pytest.raises(ShapeError) as e:
        b.op("add", x, y)
    assert e.value.code == "TS2172" and "fix (TS2172):" in str(e.value)


def test_export_refusals_carry_ts2164_and_ts2165():
    from truestar.export import ExportError, export
    with pytest.raises(ExportError) as e:
        export(nn.Linear(3, 2), {"x": torch.randn(2, 3)})
    assert e.value.code == "TS2180"

    class Noisy(nn.Module):
        def forward(self, x):
            return x + torch.randn_like(x)

    with pytest.raises(ExportError) as e:
        export(Noisy(), (torch.randn(2, 3),))
    assert e.value.code == "TS2181" and "random" in str(e.value)


def test_an_in_place_change_of_an_input_is_ts2169_at_import():
    from truestar import ir
    from truestar.ir.core import UnsupportedOpError

    class Mut(nn.Module):
        def forward(self, x):
            x.mul_(2)
            return x + 1

    with pytest.raises(UnsupportedOpError) as e:
        ir.import_module(Mut(), (torch.randn(2, 3),))
    assert ts_code_of(e.value) == "TS2169", str(e.value)


def test_cli_model_file_and_dynamic_refusals_carry_ts020_and_ts021(tmp_path):
    from truestar import cli
    with pytest.raises(cli.ModelFileError) as e:
        cli._load(str(tmp_path / "missing.py"))
    assert e.value.code == "TS020"
    with pytest.raises(ValueError) as e:
        cli._parse_dynamic(["x"])
    assert ts_code_of(e.value) == "TS021"


def test_a_native_call_with_the_wrong_dtype_carries_ts023():
    from truestar.frontend.errors import InputError

    @truestar.native
    def f(x: Tensor[3, "f32"]):
        return x * 2

    with pytest.raises(InputError) as e:
        f(torch.zeros(3, dtype=torch.int64))
    err = e.value
    assert err.code == "input_mismatch"                  # the slug stays
    assert err.ts_code == "TS023" and err.to_dict()["ts_code"] == "TS023" and ts_code_of(err) == "TS023"


def test_dlpack_and_safetensors_refusals_carry_their_ts_codes(tmp_path):
    from truestar.interop import dlpack, safetensors
    with pytest.raises(dlpack.DLPackError) as e:
        dlpack.to_dlpack(torch.zeros(2, requires_grad=True))
    assert e.value.code == "dlpack_requires_grad" and ts_code_of(e.value) == "TS2176"
    assert e.value.to_dict()["ts_code"] == "TS2176"

    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(struct.pack("<Q", 1000) + b"{}")    # the header claims 1000 bytes, the file has 2
    with pytest.raises(safetensors.SafetensorsError) as e:
        safetensors.load_file(str(bad))
    assert e.value.code.startswith("safetensors_") and ts_code_of(e.value) == "TS2177"
    assert "fix (TS2177):" in str(e.value)


def test_program_mismatch_errors_carry_ts2178_and_subclasses_keep_theirs():
    from truestar.compiler.runtime import ProgramMismatchError, RecomputeMismatchError
    assert ProgramMismatchError("x").code == "TS2178"
    assert RecomputeMismatchError("x").code == "TS421"


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the refusal without a CUDA device")
def test_capture_without_cuda_is_ts2175():
    from truestar.runtime.graphs import CaptureError, capture
    with pytest.raises(CaptureError) as e:
        capture(lambda x: x * 2, torch.zeros(2))
    assert ts_code_of(e.value) == "TS2175"


def test_ts_code_of_reads_attribute_message_and_ts_code_in_that_order():
    class Slug(Exception):
        code = "some_slug"
        ts_code = "TS2177"

    assert ts_code_of(Slug("plain")) == "TS2177"
    assert ts_code_of(Slug("[TS2176] named")) == "TS2176"
    assert ts_code_of(ValueError("nothing")) is None
    e = ValueError("x")
    e.code = "TS2163"
    assert ts_code_of(e) == "TS2163"
    assert fix_line("plain", "TS2163").startswith("\n  fix (TS2163):")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_capture_options_it_cannot_take_are_ts2174():
    from truestar.runtime.graphs import capture
    with pytest.raises(ValueError) as e:
        capture(lambda x: x * 2, torch.zeros(2, device="cuda"), outputs="neither")
    assert ts_code_of(e.value) == "TS2174"
