"""Roadmap row 04-34: the installed Triton build, JAX, jaxlib and HIP versions are part of the program
record key, the tune key, the cross chip fingerprint, the recording fingerprint and BITS.json.

``triton.__version__`` says ``3.7.1`` for every ``triton-windows 3.7.1.postN`` build, and Triton 3.9.0
(RDNA bf16 rounding) and JAX 0.12.1 (``lax.logistic``) moved bits, so a record keyed on the module
version alone could be reused, or a hash claimed, across a toolchain change. Each test swaps the
installed distributions the toolchain scan sees, or the HIP version, and checks that the key or the
record moves. CPU only.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from truestar import compile_cache as CC
from truestar.fingerprint import compare
from truestar.kernel import tune

# the packages export functions named like these modules
fprun = importlib.import_module("truestar.fingerprint.run")


def _forget():
    try:
        from truestar import toolchain
    except ImportError:          # before 04-34 there is no scan to drop
        return
    toolchain.forget()


@pytest.fixture
def installed(monkeypatch):
    """Call with {distribution: version}: the toolchain scan then sees exactly those. Before 04-34
    nothing read the distributions, so the call changes nothing and every key test is red."""
    def use(dists):
        try:
            from truestar import toolchain
        except ImportError:
            return
        monkeypatch.setattr(toolchain, "_installed", lambda: {toolchain._norm(n): v for n, v in dists.items()})
        _forget()
    yield use
    _forget()


BASE = {"triton-windows": "3.7.1.post21", "torch": "2.11.0", "numpy": "2.3.0"}


def _env(installed, dists):
    installed(dists)
    return CC.environment("cpu")


def test_record_key_moves_with_the_triton_build(installed):
    a = _env(installed, BASE)
    b = _env(installed, dict(BASE, **{"triton-windows": "3.7.1.post27"}))
    assert a != b


def test_record_key_moves_with_jax_and_jaxlib(installed):
    a = _env(installed, dict(BASE, jax="0.12.0", jaxlib="0.12.0"))
    b = _env(installed, dict(BASE, jax="0.12.1", jaxlib="0.12.0"))
    c = _env(installed, dict(BASE, jax="0.12.1", jaxlib="0.12.1"))
    d = _env(installed, dict(BASE, jax="0.12.1", jaxlib="0.12.1", **{"jax-cuda13-plugin": "0.12.1"}))
    assert len({repr(e) for e in (a, b, c, d)}) == 4


def test_record_key_moves_with_the_hip_runtime(installed, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "10.2.0", raising=False)
    a = _env(installed, BASE)
    monkeypatch.setattr(torch.version, "hip", "10.3.0", raising=False)
    b = _env(installed, BASE)
    assert a != b


def test_record_key_is_stable_for_one_toolchain(installed):
    assert _env(installed, BASE) == _env(installed, dict(BASE))


def test_tune_key_moves_with_the_triton_build(installed):
    installed(BASE)
    a = tune.tune_key("k" * 32, {"M": 64}, ["float32"], "cuda")
    installed(dict(BASE, **{"triton-windows": "3.7.1.post27"}))
    b = tune.tune_key("k" * 32, {"M": 64}, ["float32"], "cuda")
    assert a != b


def test_fingerprint_records_the_toolchain(installed, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    installed(dict(BASE, jax="0.12.1", jaxlib="0.12.1"))
    env = fprun.environment()
    assert env["triton_build"] == "triton-windows 3.7.1.post21"
    assert env["jax"] == "jax 0.12.1" and env["jaxlib"] == "jaxlib 0.12.1"
    assert env["hip"] is None and env["jax_plugins"] is None


def _doc(**env):
    row = {"batch": 7, "outputs": ["aa" * 32], "again": ["aa" * 32], "run_to_run_equal": True, "row0": ["aa" * 32]}
    return {"schema": "truestar.fingerprint/1", "fresh_cache": True,
            "env": dict({"gpu": "G", "triton": "3.7.1", "git": {"commit": "c"}}, **env), "settings": {},
            "data": {"mlp": {"weights_sha256": "w", "input_tensor_sha256": ["i"]}},
            "groups": [{"case": "mlp", "dtype": "float32", "arm": "truestar_det", "claim": "bitwise",
                        "settings": {}, "truestar_deterministic": True, "rows": [row], "error": None}]}


@pytest.mark.parametrize("key,a,b", [("triton_build", "triton-windows 3.7.1.post21", "triton-windows 3.7.1.post27"),
                                     ("jax", "jax 0.12.0", "jax 0.12.1"),
                                     ("jaxlib", "jaxlib 0.12.0", "jaxlib 0.12.1"),
                                     ("hip", "10.2.0", "10.3.0")])
def test_fingerprint_compare_names_a_toolchain_change(key, a, b):
    cmp = compare(_doc(**{key: a}), _doc(**{key: b}))
    assert [d["key"] for d in cmp.env_diff] == [key]
    assert "TS747" in {i["code"] for i in cmp.issues}


def test_fingerprint_compare_says_a_broken_claim_crossed_a_toolchain_change():
    a = _doc(triton_build="triton 3.7.1")
    b = _doc(triton_build="triton 3.9.0")
    b["groups"][0]["rows"][0]["outputs"] = ["bb" * 32]
    cmp = compare(a, b)
    msg = " ".join(i["message"] for i in cmp.issues if i["code"] == "TS743")
    assert "triton_build" in msg and not cmp.claim_ok


def test_recording_fingerprint_lists_jax_as_a_version(installed):
    rf = importlib.import_module("truestar.recdiff.fingerprint")
    installed(dict(BASE, jax="0.12.1", jaxlib="0.12.1"))
    fp = rf.fingerprint()
    assert fp["jax"] == "jax 0.12.1" and fp["jaxlib"] == "jaxlib 0.12.1"
    assert rf.kind("jax") == rf.VERSION and rf.kind("jaxlib") == rf.VERSION


MODEL = """import torch

def get_model():
    torch.manual_seed(0)
    return torch.nn.Linear(4, 3)

def get_inputs():
    return torch.arange(8.0).reshape(2, 4)
"""


def test_bits_record_keeps_the_toolchain_and_check_names_its_change(installed, tmp_path):
    from truestar import bits
    (tmp_path / "m.py").write_text(MODEL)
    installed(BASE)
    doc = bits.record_bits(str(tmp_path / "m.py"), str(tmp_path / "BITS.json"), engine="eager")
    assert doc["toolchain"]["triton"] == "triton-windows 3.7.1.post21"
    installed(dict(BASE, **{"triton-windows": "3.7.1.post27"}))
    res = bits.check_bits(str(tmp_path / "BITS.json"))
    assert res["status"] == "unchanged"
    assert res["toolchain_changed"] == ["triton"]


def test_the_real_scan_finds_the_installed_triton_build():
    from truestar import toolchain
    toolchain.forget()
    try:
        import triton
    except ImportError:
        assert toolchain.versions()["triton"] is None
        return
    got = toolchain.versions()["triton"]
    assert got is not None and triton.__version__ in got, got
