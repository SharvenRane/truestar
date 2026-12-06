"""Export and conform targets: a device that is missing is reported as unavailable (TS621), never
as a divergence (docs/EXPORT_TARGETS.md)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conform_models as cm  # noqa: E402

from truestar.conform import conform  # noqa: E402
from truestar.conform import runtimes as R  # noqa: E402

# what LiteRT 2.4 logs on a Linux box with no GPU when a CompiledModel asks for the GPU accelerator
_LOG_NO_GPU = ("INFO: [environment.cc:36] Creating LiteRT environment with options\n"
               "ERROR: [delegate_webgpu.cc:363] Failed to initialize WebGPU environment: INTERNAL: "
               "No adapters found\n")


def test_litert_log_without_a_gpu_adapter_is_named():
    why = R._no_gpu_adapter(_LOG_NO_GPU)
    assert why and "no GPU adapter" in why and "No adapters found" in why
    assert R._no_gpu_adapter("ERROR: [compiled_model.cc:1424] unsupported op CUMSUM") is None
    assert R._no_gpu_adapter("") is None


def _tstar(tmp_path):
    from truestar.export import export

    m, x = cm.make_classifier(), cm.example()
    p = str(tmp_path / "m.tstar")
    export(m, x, p)
    return m, x, p


def test_runtime_that_finds_no_device_at_open_is_unavailable_not_divergent(tmp_path, monkeypatch):
    m, x, p = _tstar(tmp_path)

    real = R.TstarRuntime.open

    def no_device(self, data, artifact, *, profile=False):
        if self.target == "reference":
            return real(self, data, artifact, profile=profile)
        raise R.RuntimeUnavailable("found no GPU adapter on this machine")

    monkeypatch.setattr(R.TstarRuntime, "open", no_device)
    rep = conform(m, x, p, runtimes=["tstar:cpu"])
    r = rep.results[0]
    assert r.status == "unavailable" and [c for c, _ in r.issues] == ["TS621"], r.issues
    assert "TS636" not in [c for c, _ in r.issues]
    # a default run (no runtime named) skips it and the others decide the verdict
    monkeypatch.setattr(R, "DEFAULTS", {**R.DEFAULTS, "tstar": ["tstar:reference", "tstar:cpu"]})
    rep = conform(m, x, p)
    st = {r.runtime: r.status for r in rep.results}
    assert st.get("tstar:reference") == "ok" and rep.status == "ok", rep.to_text()


def test_runtime_that_fails_to_load_is_still_a_failure(tmp_path, monkeypatch):
    m, x, p = _tstar(tmp_path)

    def broken(self, data, artifact, *, profile=False):
        raise R.RuntimeFailed("the executor could not load the file")

    monkeypatch.setattr(R.TstarRuntime, "open", broken)
    r = conform(m, x, p, runtimes=["tstar:cpu"]).results[0]
    assert r.status == "failed" and "TS636" in [c for c, _ in r.issues]


def test_native_log_is_captured_while_a_test_runner_replaces_stderr(tmp_path, monkeypatch):
    """LiteRT writes its log to descriptor 2; the capture must take that descriptor even when
    sys.stderr is some other file (pytest's capture is one), or the no adapter line is lost."""
    import io

    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(open(tmp_path / "other", "wb")))
    log = str(tmp_path / "native.log")
    with R._quiet_fd2(log):
        os.write(2, b"ERROR: Failed to initialize WebGPU environment: INTERNAL: No adapters found\n")
    assert "No adapters found" in open(log, encoding="utf-8").read()


def test_no_adapter_is_remembered_for_later_silent_compiles(monkeypatch):
    monkeypatch.setattr(R, "_LITERT_ENV", {})
    assert R._note_gpu_log("ERROR: [compiled_model.cc:1424]") is None
    first = R._note_gpu_log(_LOG_NO_GPU)
    assert first and R._note_gpu_log("ERROR: [compiled_model.cc:1424]") == first


# ----------------------------------------------------------------------------- .tstar refusal codes

import torch  # noqa: E402
from torch import nn  # noqa: E402

from truestar.export import ExportError, VerificationError, export  # noqa: E402


class _ValueBranch(nn.Module):
    def forward(self, x):
        if x.mean() > 0:
            return x * 2
        return x


class _BatchBranch(nn.Module):
    def forward(self, x):
        if x.shape[0] > 4:
            return x * 2
        return x + 1


class _FixedLen(nn.Module):
    def forward(self, x):
        return x.reshape(x.shape[0], 2, 3).sum(1)


class _Noise(nn.Module):
    def forward(self, x):
        return x + torch.randn_like(x)


def _code(fn):
    with pytest.raises(ExportError) as e:
        fn()
    return e.value.code


def test_every_tstar_refusal_carries_a_code(tmp_path):
    lin = nn.Linear(3, 2)
    assert _code(lambda: export(lin, torch.randn(1, 3))) == "TS2180"                  # batch 1
    assert _code(lambda: export(lin, (torch.randn(2, 3), torch.randn(2, 3)))) == "TS2180"   # call mismatch
    assert _code(lambda: export(lin, torch.randn(2, 3), dynamic_dims={"y": {1: "T"}})) == "TS2180"
    assert _code(lambda: export(_ValueBranch(), torch.full((2, 3), 3.0))) == "TS2181"
    assert _code(lambda: export(_Noise(), torch.randn(2, 3))) == "TS2181"
    assert _code(lambda: export(_BatchBranch(), torch.full((2, 3), 3.0))) == "TS2183"
    assert _code(lambda: export(_FixedLen(), torch.randn(2, 6), dynamic_dims={"x": {1: "T"}})) == "TS2183"
    assert _code(lambda: export(lambda x: x, torch.randn(2, 3))) == "TS023"
    assert not list(tmp_path.iterdir())


def test_verification_failure_is_ts2182(tmp_path, monkeypatch):
    from truestar.ir import reference

    orig = reference.IMPLS["relu"]
    monkeypatch.setitem(reference.IMPLS, "relu", lambda attrs, args, shape: orig(attrs, args, shape) * 1.001)
    m = nn.Sequential(nn.Linear(3, 4), nn.ReLU())
    with pytest.raises(VerificationError) as e:
        export(m, torch.randn(2, 3), str(tmp_path / "bad.tstar"))
    assert e.value.code == "TS2182" and not list(tmp_path.iterdir())


def test_cli_export_refusal_prints_its_code(tmp_path, capsys):
    from truestar.cli import main

    f = tmp_path / "branch.py"
    f.write_text("import torch\nfrom torch import nn\n\n\nclass M(nn.Module):\n    def forward(self, x):\n"
                 "        if x.mean() > 0:\n            return x * 2\n        return x\n\n\n"
                 "def get_model():\n    return M()\n\n\ndef get_inputs():\n    return torch.full((2, 3), 3.0)\n")
    out = tmp_path / "m.tstar"
    assert main(["export", str(f), "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert "\nerror: TS2181: export refused:" in "\n" + err and not out.exists()


def test_new_codes_are_registered_with_a_fix():
    from truestar.code_fixes import FIXES
    from truestar.codes import CODES

    for c in ("TS2180", "TS2181", "TS2182", "TS2183", "TS2184"):
        assert c in CODES and c in FIXES


def test_deploy_runtime_without_its_device_is_pending_not_refused(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from truestar.export.deploy import export_to

    def no_device(self, data, artifact, *, profile=False):
        raise R.RuntimeUnavailable("found no GPU adapter on this machine")

    monkeypatch.setattr(R.OrtRuntime, "open", no_device)
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).eval()
    out = str(tmp_path / "m.onnx")
    r = export_to(m, torch.randn(4, 8), out, to="onnx")
    assert r.status == "pending" and r.written and "TS1413" in r.codes, r.to_text()
    assert "TS1414" not in r.codes and "TS1781" not in r.codes


def test_matrix_names_real_tests():
    """docs/EXPORT_TARGETS.md names test ids and codes; each must exist, so the matrix cannot keep a
    row for a test that was renamed or deleted."""
    import re

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "docs", "EXPORT_TARGETS.md"), encoding="utf-8").read()
    ids = re.findall(r"`(tests/test_[a-z0-9_]+\.py)(?:::(test_[a-z0-9_]+))?`", text)
    assert len(ids) >= 30
    for path, name in ids:
        f = os.path.join(root, path)
        assert os.path.isfile(f), path
        if name:
            src = open(f, encoding="utf-8").read()
            assert re.search(rf"^def {name}\(", src, re.M), f"{path}::{name} is not defined"
    from truestar.codes import CODES

    for code in set(re.findall(r"\bTS\d{3,4}\b", text)):
        assert code in CODES, code
