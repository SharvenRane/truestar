"""Upgrade without revalidation pack (docs/CHANGE_PACK.md): an environment change gives IDENTICAL,
BOUNDED (rounding, within the derived float64 bound) or REVALIDATE (a real error), and sealed
manifests detect edits."""

import importlib.util
import json
import sys

import pytest
import torch
from torch import nn

from truestar import changepack as cp
from truestar.changepack.__main__ import main as cli

# Saving outputs (outputs_path) writes safetensors, an optional dependency (truestar[serving]).
needs_safetensors = pytest.mark.skipif(importlib.util.find_spec("safetensors") is None,
                                       reason="the safetensors package (truestar[serving]) is not installed")


class _Net(nn.Module):
    """``impl`` stands for the software stack: ``a`` one summation order, ``b`` another (split K, a
    correct kernel of a newer library), ``bad`` a kernel off by 1e-5 relative (about 10x the
    float32 rounding of a 256 term dot)."""

    def __init__(self, impl="a"):
        super().__init__()
        torch.manual_seed(0)
        self.l1 = nn.Linear(256, 256)
        self.l2 = nn.Linear(256, 16)
        self.impl = impl

    def lin(self, layer, x):
        if self.impl == "a" or x.dtype == torch.float64:
            return layer(x)
        if self.impl == "b":
            w = layer.weight
            y = sum(x[:, i:i + 64] @ w[:, i:i + 64].T for i in range(0, x.shape[1], 64)[::-1])
            return y + layer.bias
        return layer(x) * (1 + 1e-5)

    def forward(self, x):
        return self.lin(self.l2, torch.tanh(self.lin(self.l1, x)))


def _ref(x):
    return _Net("a").to(x.dtype)(x)


def _batches():
    g = torch.Generator().manual_seed(1)
    return [(torch.randn(32, 256, generator=g),) for _ in range(2)]


KEY = b"change-control-key"


def _pair(after_impl, tmp_path):
    before = cp.manifest(_Net("a"), _batches(), "before", reference=_ref, key=KEY,
                         outputs_path=str(tmp_path / "b.safetensors"))
    after = cp.manifest(_Net(after_impl), _batches(), "after", reference=_ref, key=KEY,
                        outputs_path=str(tmp_path / "a.safetensors"))
    return before, after, cp.compare(before, after, key=KEY, before_outputs=str(tmp_path / "b.safetensors"),
                                     after_outputs=str(tmp_path / "a.safetensors"))


@needs_safetensors
def test_same_stack_is_identical(tmp_path):
    _, _, rep = _pair("a", tmp_path)
    assert rep.verdict == "IDENTICAL"
    assert rep.weights_same and rep.inputs_same
    assert rep.counts() == {"IDENTICAL": 2}


@needs_safetensors
def test_reordered_sum_is_bounded_with_ulps(tmp_path):
    _, _, rep = _pair("b", tmp_path)
    assert rep.verdict == "BOUNDED", rep.markdown()
    assert all(o.status == "BOUNDED" for o in rep.outputs)
    assert all(o.diff_ulps is not None and 0 < o.diff_ulps < 1e4 for o in rep.outputs)


@needs_safetensors
def test_planted_kernel_error_must_revalidate(tmp_path):
    """A hash diff alone cannot tell this from the reordered sum above (both change bits); the
    float64 bound can."""
    _, _, rep = _pair("bad", tmp_path)
    assert rep.verdict == "REVALIDATE"
    assert any(o.status == "BEYOND_BOUND" for o in rep.outputs)
    assert "Verdict REVALIDATE" in rep.markdown()


def test_weight_change_is_not_an_environment_change(tmp_path):
    before = cp.manifest(_Net("a"), _batches(), reference=_ref, bounds=False)
    m = _Net("a")
    with torch.no_grad():
        m.l2.bias[0] += 1.0
    rep = cp.compare(before, cp.manifest(m, _batches(), reference=_ref, bounds=False), integrity_only=True)
    assert rep.verdict == "MODEL_CHANGED" and rep.weights_changed == ["l2.bias"]


@needs_safetensors
def test_edited_manifest_fails_its_seal(tmp_path):
    before, after, _ = _pair("a", tmp_path)
    after["runs"][0]["outputs"][0]["within_bound"] = True
    after["runs"][0]["outputs"][0]["sha"] = "0" * 64
    rep = cp.compare(before, after, key=KEY)
    assert rep.verdict == "REVALIDATE"
    assert any("digest" in n for n in rep.notes)
    with pytest.raises(cp.SignatureError, match="HMAC"):
        doc = dict(before)
        cp.verify(doc, key=b"wrong")


def test_ed25519_seal():
    pytest.importorskip("cryptography")
    key = b"ed25519:" + ("11" * 32).encode()
    doc = cp.manifest(_Net("a"), _batches()[:1], reference=_ref, key=key, bounds=False)
    assert doc["seal"]["scheme"] == "ed25519"
    cp.verify(doc)
    doc["name"] = "edited"
    with pytest.raises(cp.SignatureError):
        cp.verify(doc)


@needs_safetensors
def test_cli_exit_codes(tmp_path, capsys):
    before, after, _ = _pair("bad", tmp_path)
    cp.save(before, str(tmp_path / "before.json"))
    cp.save(after, str(tmp_path / "after.json"))
    (tmp_path / "k").write_bytes(KEY)
    rc = cli(["compare", str(tmp_path / "before.json"), str(tmp_path / "after.json"), "--key", str(tmp_path / "k"),
              "--md", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json")])
    assert rc == 1
    assert json.loads((tmp_path / "r.json").read_text())["verdict"] == "REVALIDATE"
    assert "| item | before | after |" in (tmp_path / "r.md").read_text() or "Nothing." in (tmp_path / "r.md").read_text()


# ---------------------------------------------------------------- review fixes forgeries


def _forge(doc, seal_key=None):
    """An attacker's edit: every output marked within bound, then the seal rebuilt."""
    from truestar.changepack.pack import _sign
    body = {k: v for k, v in doc.items() if k != "seal"}
    body = json.loads(json.dumps(body))
    for r in body["runs"]:
        for o in r["outputs"]:
            o["within_bound"] = True
    body["seal"] = _sign({k: v for k, v in body.items()}, seal_key)
    return body


@needs_safetensors
def test_stripped_hmac_seal_is_refused(tmp_path):
    """H1: before, a digest only seal passed verify(key) and the forgery compared BOUNDED."""
    before, after, rep = _pair("bad", tmp_path)
    assert rep.verdict == "REVALIDATE"
    forged = _forge(after, None)
    with pytest.raises(cp.SignatureError, match="digest only"):
        cp.verify(forged, key=KEY)
    assert cp.compare(before, forged, key=KEY).verdict == "REVALIDATE"


def test_attacker_resigned_ed25519_is_refused():
    """H2: before, a manifest re-signed with the attacker's own key passed."""
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    good = b"ed25519:" + ("11" * 32).encode()
    pub = Ed25519PrivateKey.from_private_bytes(bytes.fromhex("11" * 32)).public_key().public_bytes(
        ser.Encoding.Raw, ser.PublicFormat.Raw).hex()
    before = cp.manifest(_Net("a"), _batches(), reference=_ref, key=good)
    after = cp.manifest(_Net("bad"), _batches(), reference=_ref, key=good)
    assert cp.compare(before, after, public_key=pub).verdict == "REVALIDATE"
    forged = _forge(after, b"ed25519:" + ("22" * 32).encode())
    with pytest.raises(cp.SignatureError, match="another key"):
        cp.verify(forged, public_key=pub)
    assert cp.compare(before, forged, public_key=pub).verdict == "REVALIDATE"
    cp.verify(before, public_key=pub)


class _Two(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.l = nn.Linear(256, 4)
        self.n = n

    def forward(self, x):
        y = self.l(x)
        return (y, y * 2) if self.n == 2 else (y,)


def test_dropped_output_is_not_identical():
    """H3: before, zip() truncated the lists and two outputs vs one compared IDENTICAL."""
    torch.manual_seed(0)
    a = _Two(2)
    b = _Two(1)
    b.load_state_dict(a.state_dict())
    rep = cp.compare(cp.manifest(a, _batches(), bounds=False), cp.manifest(b, _batches(), bounds=False),
                     integrity_only=True)
    assert rep.verdict == "REVALIDATE"
    assert any("output count" in n for n in rep.notes)


def test_unreadable_outputs_refused():
    class Weird(nn.Module):
        def forward(self, x):
            return {"scores": [object()]}
    with pytest.raises(ValueError, match="no tensor"):
        cp.manifest(Weird(), _batches(), bounds=False)


def test_environment_survives_cudnn_failure(monkeypatch):
    """The fingerprint fix: a cudnn.version() that raises (CUDA built in, no GPU visible) no
    longer breaks environment()."""
    def boom():
        raise RuntimeError("no device")
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "version", boom)
    env = cp.environment()
    assert env["cudnn"] is None



@needs_safetensors
def test_no_key_never_passes_silently(tmp_path):
    """Round 2 review finding (probes c1, c2): with no key, an edited HMAC manifest (digest recomputed)
    compared BOUNDED and the CLI exited 0. Now: REVALIDATE, status unsigned."""
    before, after, _ = _pair("bad", tmp_path)
    forged = _forge(after, None)
    rep = cp.compare(before, forged)
    assert rep.verdict == "REVALIDATE" and any("unsigned" in n for n in rep.notes)
    honest = cp.compare(before, before)
    assert honest.verdict == "REVALIDATE" and any("unsigned" in n for n in honest.notes)
    assert cp.compare(before, before, integrity_only=True).verdict == "IDENTICAL"
    cp.save(before, str(tmp_path / "b.json"))
    cp.save(forged, str(tmp_path / "f.json"))
    assert cli(["compare", str(tmp_path / "b.json"), str(tmp_path / "f.json")]) == 1
    with pytest.raises(ValueError, match="not both"):
        cp.compare(before, before, key=KEY, public_key="00" * 32)



def test_plain_callable_needs_weights():
    """a plain callable's weights cannot be found reliably. Before
    (87cb05da) a function reading a global model and a closure scale hashed only the closure, and a
    swapped global model compared BOUNDED. Now a plain callable needs weights=."""
    torch.manual_seed(0)
    G = {"m": nn.Linear(256, 4)}
    scale = torch.tensor(2.0)

    def f(x):
        return G["m"](x) * scale
    b = _batches()
    with pytest.raises(ValueError, match="pass weights="):
        cp.manifest(f, b, bounds=False)
    before = cp.manifest(f, b, bounds=False, weights=G["m"])
    G["m"] = nn.Linear(256, 4)  # the global swap
    after = cp.manifest(f, b, bounds=False, weights=G["m"])
    assert cp.compare(before, after, integrity_only=True).verdict == "MODEL_CHANGED"
    with pytest.raises(ValueError, match="pass weights="):
        cp.manifest(_Net("a").forward, b, bounds=False)
    assert cp.manifest(lambda x: x * 2.0, b, bounds=False, weights={"scale": torch.tensor(2.0)})["weights"]


def test_outputs_without_safetensors_name_the_extra(tmp_path, monkeypatch):
    """Without safetensors, saving or loading outputs says which extra to install (runs on the public CI,
    where safetensors is not installed; here it is hidden)."""
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    net = _Net("a")
    with pytest.raises(ImportError, match=r'pip install "truestar\[serving\]"'):
        cp.manifest(net, _batches(), name="a", key=KEY, outputs_path=str(tmp_path / "a.safetensors"))
    doc = cp.manifest(net, _batches(), name="a", key=KEY)
    with pytest.raises(ImportError, match=r'pip install "truestar\[serving\]"'):
        cp.compare(doc, doc, key=KEY, before_outputs=str(tmp_path / "b.safetensors"),
                   after_outputs=str(tmp_path / "a.safetensors"))
