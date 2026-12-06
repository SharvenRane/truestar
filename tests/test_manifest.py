"""Run manifests and bit equality certificates (docs/RELEASES.md)."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), CUDA_VISIBLE_DEVICES="-1")
numba = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="the CPU compiled executor needs numba")

MODEL = '''
import torch

def get_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4))

def get_inputs():
    torch.manual_seed(1)
    return torch.randn(5, 8)
'''


def _cli(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "truestar", *args], capture_output=True, text=True, env=ENV,
                          cwd=cwd, timeout=900)


def test_manifest_names_versions_kernels_switches_and_input_hashes(tmp_path, monkeypatch):
    import hashlib

    from truestar import manifest
    f = tmp_path / "data.bin"
    f.write_bytes(b"abc")
    monkeypatch.setenv("TRUESTAR_TUNE", "0")
    monkeypatch.chdir(tmp_path)
    m = manifest.run_manifest(files=[str(f)], tensors={"x": torch.arange(3.0)}, seed=7)
    assert m["inputs"]["files"] == {"data.bin": hashlib.sha256(b"abc").hexdigest()}
    assert m["inputs"]["tensors"]["x"]["dtype"] == "float32" and m["seed"] == 7
    assert m["kernels"]["codegen"] and m["kernels"]["tsx_format"] >= 1
    assert m["switches"].get("TRUESTAR_TUNE") == "0"
    assert {"truestar", "torch", "python", "gpu"} <= set(m["environment"])
    json.dumps(m)                                   # JSON ready


def test_a_one_bit_change_in_one_output_breaks_the_certificate():
    from truestar import manifest
    x = torch.linspace(-1, 1, 64)
    cert = manifest.certify(lambda: (x * 2, x.sum()), runs=3)
    assert cert["bit_equal"] and len(cert["runs"]) == 3
    flip = x.clone()
    flip[17] = torch.nextafter(flip[17], torch.tensor(2.0))      # one ulp in one input value
    # x * 2 is exact, so the ulp reaches output 0; the sum may absorb it in rounding (the certificate
    # judges outputs, not inputs: input changes are listed separately)
    v = manifest.verify_certificate(cert, lambda: (flip * 2, flip.sum()))
    assert not v["same_bits"] and v["differing_outputs"][0] == 0
    assert manifest.verify_certificate(cert, lambda: (x * 2, x.sum()))["same_bits"]
    with pytest.raises(ValueError, match="TS1990"):
        bad = dict(cert, bit_equal=False)
        manifest.verify_certificate(bad, lambda: x)


def test_m1_an_edited_certificate_is_refused_and_input_changes_are_listed(tmp_path):
    import copy

    from truestar import manifest
    x = torch.arange(4.0)
    f = tmp_path / "in.bin"
    f.write_bytes(b"a")
    cert = manifest.certify(lambda: x * 2, runs=2, files=[str(f)])
    edited = copy.deepcopy(cert)
    edited["digest"] = "0" * 64
    with pytest.raises(ValueError, match="TS1991"):
        manifest.verify_certificate(edited, lambda: x * 2)
    mixed = copy.deepcopy(cert)
    mixed["runs"][1] = manifest.certify(lambda: x * 3, runs=2)["runs"][0]
    with pytest.raises(ValueError, match="TS1990"):
        manifest.verify_certificate(mixed, lambda: x * 2)
    f.write_bytes(b"b")
    v = manifest.verify_certificate(cert, lambda: x * 2, files=[str(f)])
    (old_sha, new_sha), = v["input_changes"].values()
    assert v["same_bits"] and old_sha and new_sha and old_sha != new_sha


def test_h1_scalar_outputs_certify():
    from truestar import manifest
    x = torch.arange(8.0)
    cert = manifest.certify(lambda: x.sum(), runs=2)
    assert cert["bit_equal"] and cert["runs"][0]["outputs"][0]["shape"] == []
    assert manifest.tensor_digest(torch.tensor(3))["sha256"]


def test_certificate_lists_environment_and_kernel_changes():
    from truestar import manifest
    x = torch.ones(3)
    cert = manifest.certify(lambda: x * 2, runs=2)
    cert["manifest"]["environment"]["torch"] = "0.0.0-old"
    cert["manifest"]["kernels"]["codegen"] = "0"
    v = manifest.verify_certificate(cert, lambda: x * 2)
    assert v["same_bits"] and v["environment_changes"]["torch"][0] == "0.0.0-old"
    assert v["kernel_changes"]["codegen"][0] == "0"


@numba
def test_certify_and_verify_a_compiled_model_from_the_command_line(tmp_path):
    (tmp_path / "m.py").write_text(MODEL)
    cert = tmp_path / "cert.json"
    p = _cli("certify", str(tmp_path / "m.py"), "--device", "cpu", "--runs", "3", "-o", str(cert))
    assert p.returncode == 0, p.stderr[-2000:]
    doc = json.loads(cert.read_text())
    assert doc["bit_equal"] and doc["manifest"]["receipts"] and doc["manifest"]["receipts"][0]["verified"]
    p = _cli("certify", str(tmp_path / "m.py"), "--device", "cpu", "--verify", str(cert))   # another process
    assert p.returncode == 0 and json.loads(p.stdout)["same_bits"], p.stderr[-2000:]
    doc["digest"] = "0" * 64                     # an edited file: refused, the digest is recomputed
    cert.write_text(json.dumps(doc))
    p = _cli("certify", str(tmp_path / "m.py"), "--device", "cpu", "--verify", str(cert))
    assert p.returncode == 2 and "TS1991" in p.stderr


def test_manifest_command(tmp_path):
    f = tmp_path / "w.txt"
    f.write_text("x")
    p = _cli("manifest", str(f), "-o", str(tmp_path / "m.json"))
    assert p.returncode == 0, p.stderr
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["schema"] == "truestar.manifest/1" and len(m["inputs"]["files"]) == 1
    assert list(m["inputs"]["files"])[0].endswith("w.txt")


def test_release_workflow_is_pinned_attested_and_publishes_only_on_a_tag():
    """The release workflow (prepared, not run before the owner's yes): trusted publishing with PEP 740
    attestations, a CycloneDX SBOM, build provenance, every action pinned to a commit."""
    import re
    text = open(os.path.join(ROOT, ".github", "workflows", "release.yml"), encoding="utf-8").read()
    uses = re.findall(r"uses:\s*(\S+)", text)
    assert uses and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses), uses
    assert "id-token: write" in text and "attestations: true" in text
    assert "cyclonedx-py" in text and "attest-build-provenance" in text
    # strict semver tags only (a stray "vtest" tag publishes nothing), never by hand
    assert re.search(r'tags:\s*\[\s*"v\[0-9\]\+\.\[0-9\]\+\.\[0-9\]\+"\s*\]', text), "strict v1.2.3 tags only"
    assert "workflow_dispatch" not in text.split("jobs:")[0]
    assert "environment: pypi" in text
    assert "password:" not in text and "PYPI_TOKEN" not in text      # no long lived token


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_certify_and_verify_a_compiled_model_on_cuda(tmp_path):
    """GPU proof: the deterministic compiled program gives the same bits on 3 runs, and a rerun in a new
    process verifies against the certificate."""
    (tmp_path / "m.py").write_text(MODEL)
    cert = tmp_path / "cert.json"
    env = dict(ENV)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    run = lambda *a: subprocess.run([sys.executable, "-m", "truestar", *a], capture_output=True,  # noqa: E731
                                    text=True, env=env, cwd=ROOT, timeout=900)
    p = run("certify", str(tmp_path / "m.py"), "--device", "cuda", "--runs", "3", "-o", str(cert))
    assert p.returncode == 0, p.stderr[-2000:]
    doc = json.loads(cert.read_text())
    assert doc["bit_equal"] and doc["manifest"]["receipts"][0]["verified"]
    assert doc["manifest"]["environment"]["gpu"]
    p = run("certify", str(tmp_path / "m.py"), "--device", "cuda", "--verify", str(cert))
    assert p.returncode == 0 and json.loads(p.stdout)["same_bits"], p.stderr[-2000:]


def test_l_input_files_are_keyed_by_their_real_path(tmp_path, monkeypatch):
    from truestar import manifest
    f = tmp_path / "in.bin"
    f.write_bytes(b"a")
    monkeypatch.chdir(tmp_path)
    x = torch.ones(2)
    cert = manifest.certify(lambda: x * 2, runs=2, files=["in.bin"])          # relative
    v = manifest.verify_certificate(cert, lambda: x * 2, files=[str(f)])     # absolute, same file
    assert v["same_bits"] and v["input_changes"] == {}



def test_l3_same_name_files_in_two_folders_and_identical_bytes_stay_separate(tmp_path, monkeypatch):
    from truestar import manifest
    monkeypatch.chdir(tmp_path)
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    (tmp_path / "a" / "data.bin").write_bytes(b"one")
    (tmp_path / "b" / "data.bin").write_bytes(b"two")
    (tmp_path / "x.bin").write_bytes(b"same")
    (tmp_path / "y.bin").write_bytes(b"same")
    files = ["a/data.bin", "b/data.bin", "x.bin", "y.bin"]
    x = torch.ones(2)
    cert = manifest.certify(lambda: x * 2, runs=2, files=files)
    assert sorted(cert["manifest"]["inputs"]["files"]) == ["a/data.bin", "b/data.bin", "x.bin", "y.bin"]
    (tmp_path / "b" / "data.bin").write_bytes(b"TWO")
    (tmp_path / "y.bin").write_bytes(b"diff")
    v = manifest.verify_certificate(cert, lambda: x * 2, files=files)
    assert sorted(v["input_changes"]) == ["b/data.bin", "y.bin"]          # two changes, never merged
    assert all(old and new and old != new for old, new in v["input_changes"].values())
