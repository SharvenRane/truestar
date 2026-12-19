"""Numerics receipts, the CycloneDX 1.6 ML-BOM and the SPDX 3.0.1 AI profile check (docs/ATTEST.md,
"numerics v1" and "ML BOM and SPDX AI").

Fail before (59a1238e4): truestar.attest.numerics, truestar.attest.mlbom and truestar.attest.spdx do not
exist, `truestar attest numerics|mlbom|spdx` are not commands, and verify does not know the numerics
predicate type."""

import base64
import hashlib
import json
import os
import shutil

import pytest
import torch

import truestar
from truestar import attest
from truestar.attest import ed25519 as E
from truestar.attest import mlbom, numerics, spdx
from truestar.attest.envelope import AttestError, _canon, sign_payload
from truestar.cli import main as cli_main
from truestar.export import export
from truestar.interop import safeload

SEED = bytes.fromhex("33" * 32)
PUB = E.public_from_seed(SEED)
OTHER = E.public_from_seed(bytes.fromhex("44" * 32))
KID = "ab" * 32
BOUND = 1e-5


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A tiny exported model and inputs, built once (copied per test before anything edits them)."""
    d = tmp_path_factory.mktemp("numerics_src")
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    export(model, torch.randn(2, 4), str(d / "m.tstar"))
    safeload.save_structured(torch.randn(2, 4), str(d / "x.safetensors"))
    return d


@pytest.fixture
def work(made, tmp_path):
    for f in ("m.tstar", "x.safetensors"):
        shutil.copy(made / f, tmp_path / f)
    return tmp_path


def _receipt(d, bound=BOUND):
    outs = str(d / "out.safetensors")
    m = numerics.measure(str(d / "m.tstar"), str(d / "x.safetensors"), outs)
    pred = numerics.predicate(str(d / "m.tstar"), str(d), bound=bound, per_output=m["per_output"],
                              executor=m["executor"], device=m["device"], kernelset_id=KID)
    return outs, pred, numerics.wrap_numerics([outs], pred, SEED, str(d))


def _statement(env):
    return json.loads(base64.b64decode(env["payload"]))


def _code(fn):
    with pytest.raises(AttestError) as e:
        fn()
    return e.value.code


def _keyfile(d):
    p = d / "k.key"
    p.write_text("ed25519:" + SEED.hex() + "\n")
    return str(p)


# ----------------------------------------------------------------------------- the numerics predicate


def test_receipt_signs_and_verifies(work):
    outs, pred, env = _receipt(work)
    st = attest.verify(env, PUB, root=str(work))
    assert st["predicateType"] == attest.PREDICATE_TYPES["numerics"]
    assert [s["name"] for s in st["subject"]] == ["out.safetensors"]
    assert st["subject"][0]["digest"]["sha256"] == attest.file_sha256(outs)
    p = st["predicate"]
    assert p["model"] == {"name": "m.tstar", "sha256": attest.file_sha256(str(work / "m.tstar")),
                          "program_hash": mlbom.read_header(str(work / "m.tstar"))["header"]["program_hash"]}
    assert p["contract"]["kernelset_id"] == KID and p["contract"]["truestar_version"] == truestar.__version__
    k = p["check"]
    assert k["reference"] == "float64" and k["bound"] == BOUND and k["verdict"] == "PASS"
    assert len(k["per_output"]) == 1
    # float64 cast to float32 rounds: a real, nonzero error well inside the bound
    assert 0 < k["worst_error"] <= BOUND
    assert p["executor"] == "reference" and p["device"] == "cpu"


def test_receipt_tampering_is_refused(work):
    outs, pred, env = _receipt(work)
    # an edited payload no longer carries the signature
    st = _statement(env)
    st["predicate"]["check"]["worst_error"] = 0.0
    forged = dict(env, payload=base64.b64encode(_canon(st)).decode())
    assert _code(lambda: attest.verify(forged, PUB, root=str(work))) == "TS2120"
    # another key
    assert _code(lambda: attest.verify(env, OTHER, root=str(work))) == "TS2120"
    # a verdict that does not follow from its numbers, even when signed
    st = _statement(env)
    st["predicate"]["check"]["bound"] = 0.0
    assert _code(lambda: attest.verify(sign_payload(_canon(st), SEED), PUB, root=str(work))) == "TS2128"
    st = _statement(env)
    st["predicate"]["check"]["worst_error"] = 2 * st["predicate"]["check"]["worst_error"]
    assert _code(lambda: attest.verify(sign_payload(_canon(st), SEED), PUB, root=str(work))) == "TS2128"
    # an edited output file
    with open(outs, "ab") as f:
        f.write(b"\0")
    assert _code(lambda: attest.verify(env, PUB, root=str(work))) == "TS2123"
    assert attest.verify(env, PUB, root=str(work), files=False)["predicate"]["check"]["verdict"] == "PASS"


def test_receipt_names_the_model_by_digest(work):
    outs, pred, env = _receipt(work)
    with open(work / "m.tstar", "ab") as f:
        f.write(b"\0")
    assert _code(lambda: attest.verify(env, PUB, root=str(work))) == "TS2123"
    os.remove(work / "m.tstar")       # a verifier holding only the outputs still checks them
    assert attest.verify(env, PUB, root=str(work))["subject"][0]["name"] == "out.safetensors"


def test_a_bound_below_the_error_signs_fail(work):
    outs, pred, env = _receipt(work, bound=0.0)
    assert pred["check"]["verdict"] == "FAIL"
    assert attest.verify(env, PUB, root=str(work))["predicate"]["check"]["verdict"] == "FAIL"
    assert numerics.verdict_of(None, 1.0, "output 0 has NaN in different places") == "FAIL"


def test_cli_numerics_pass_and_fail(work, capsys):
    key = _keyfile(work)
    base = ["attest", "numerics", str(work / "m.tstar"), str(work / "x.safetensors"), "--key", key, "--format", "agent"]
    assert cli_main(base + ["--bound", "1e-5"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["verdict"] == "PASS" and doc["executor"] == "reference"
    from truestar import kernelset
    assert doc["kernelset_id"] == kernelset.record()["id"]
    env_path = str(work / "m.outputs.numerics.dsse.json")
    assert doc["written"].replace("\\", "/").endswith("m.outputs.numerics.dsse.json")
    assert attest.verify(env_path, PUB)["predicate"]["check"]["verdict"] == "PASS"
    assert cli_main(base + ["--bound", "0", "--kernelset-id", KID]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["verdict"] == "FAIL" and doc["issues"][0]["code"] == "TS2780" and doc["next_actions"]
    assert attest.verify(env_path, PUB)["predicate"]["check"]["verdict"] == "FAIL"


# ----------------------------------------------------------------------------- CycloneDX ML-BOM


def _props(doc):
    return {p["name"]: p["value"] for p in doc["components"][0]["properties"]}


def test_mlbom_from_a_receipt(work):
    outs, pred, env = _receipt(work)
    doc = mlbom.bom(str(work / "m.tstar"), env, PUB)
    assert doc["bomFormat"] == "CycloneDX" and doc["specVersion"] == "1.6" and doc["version"] == 1
    assert mlbom.check_shape(doc) == []
    (c,) = doc["components"]
    assert c["type"] == "machine-learning-model"
    assert c["hashes"] == [{"alg": "SHA-256", "content": attest.file_sha256(str(work / "m.tstar"))}]
    card = c["modelCard"]
    assert card["modelParameters"]["inputs"] == [{"format": "input: f32[B,4]"}]   # the exported batch dim is B
    assert card["modelParameters"]["outputs"] == [{"format": "output 0: f32[B,3]"}]
    metrics = card["quantitativeAnalysis"]["performanceMetrics"]
    assert metrics[0] == {"type": "max relative error against float64",
                          "value": repr(pred["check"]["worst_error"]), "slice": "all outputs"}
    assert card["considerations"]["technicalLimitations"]
    p = _props(doc)
    payload = base64.b64decode(env["payload"])
    assert p["truestar:kernelset:id"] == KID
    assert p["truestar:contract:version"] == truestar.__version__
    assert p["truestar:check:verdict"] == "PASS" and p["truestar:check:bound"] == repr(BOUND)
    assert p["truestar:check:source"] == "numerics receipt"
    assert p["truestar:predicate:type"] == attest.PREDICATE_TYPES["numerics"]
    assert p["truestar:predicate:sha256"] == hashlib.sha256(payload).hexdigest()
    # deterministic: same inputs, same bytes
    assert mlbom.dumps(doc) == mlbom.dumps(mlbom.bom(str(work / "m.tstar"), env, PUB))


def test_mlbom_from_the_export_check_and_cli_is_deterministic(work, capsys):
    doc = mlbom.bom(str(work / "m.tstar"))
    assert mlbom.check_shape(doc) == []
    p = _props(doc)
    assert p["truestar:check:source"] == "export check" and p["truestar:check:verdict"] == "PASS"
    assert "truestar:kernelset:id" not in p and "truestar:predicate:sha256" not in p
    out = str(work / "a.cdx.json")
    assert cli_main(["attest", "mlbom", str(work / "m.tstar"), "-o", out, "--format", "agent"]) == 0
    first = open(out, "rb").read()
    assert json.loads(capsys.readouterr().out)["shape_problems"] == []
    assert cli_main(["attest", "mlbom", str(work / "m.tstar"), "-o", out]) == 0
    assert open(out, "rb").read() == first
    assert json.loads(first) == doc


def test_mlbom_refusals(work):
    outs, pred, env = _receipt(work)
    assert _code(lambda: mlbom.bom(str(work / "m.tstar"), env, OTHER)) == "TS2120"
    st = _statement(env)
    st["predicate"]["model"]["sha256"] = "0" * 64
    other = sign_payload(_canon(st), SEED)
    assert _code(lambda: mlbom.bom(str(work / "m.tstar"), other, PUB)) == "TS2782"
    (work / "junk.tstar").write_bytes(b"not an artifact" * 8)
    assert _code(lambda: mlbom.bom(str(work / "junk.tstar"))) == "TS2781"
    bad = mlbom.bom(str(work / "m.tstar"))
    bad["components"][0]["properties"].append({"name": "truestar:bad_name", "value": "x"})
    bad["components"][0]["modelCard"]["extra"] = 1
    assert len(mlbom.check_shape(bad)) == 2


# ----------------------------------------------------------------------------- SPDX 3.0.1 AI profile


def _fixture():
    """A hand written SPDX 3.0.1 document: one AI package with five AI fields and no releaseTime."""
    ci = {"type": "CreationInfo", "@id": "_:ci", "specVersion": "3.0.1", "created": "2026-12-01T00:00:00Z",
          "createdBy": ["urn:example:person"]}
    person = {"type": "Person", "spdxId": "urn:example:person", "creationInfo": "_:ci", "name": "A Person"}
    pkg = {"type": "ai_AIPackage", "spdxId": "urn:example:model", "creationInfo": "_:ci", "name": "classifier",
           "suppliedBy": "urn:example:person", "software_downloadLocation": "https://example.org/m",
           "software_packageVersion": "1.0", "software_primaryPurpose": "model",
           "ai_typeOfModel": ["mlp"], "ai_domain": ["vision"], "ai_autonomyType": "no",
           "ai_safetyRiskAssessment": "low",
           "ai_metric": [{"type": "DictionaryEntry", "key": "accuracy", "value": "0.9"}]}
    return {"@context": spdx.CONTEXT, "@graph": [ci, person, pkg]}


def test_spdx_check_reports_present_and_missing():
    rep = spdx.check(_fixture())
    assert rep["spec_version"] == "3.0.1" and not rep["complete"]
    (p,) = rep["packages"]
    assert p["present"] == ["ai_autonomyType", "ai_domain", "ai_metric", "ai_safetyRiskAssessment", "ai_typeOfModel"]
    assert len(p["missing"]) == 10 and "ai_limitation" in p["missing"] and "ai_metricDecisionThreshold" in p["missing"]
    assert p["required_missing"] == ["releaseTime"] and p["problems"] == []
    assert p["truestar_fields"]["ai_metric"]["filled"] is False       # accuracy is not Truestar's metric
    assert set(p["truestar_fields"]) == {"ai_metric", "ai_metricDecisionThreshold", "ai_standardCompliance",
                                         "ai_limitation"}
    doc = _fixture()
    doc["@graph"][2].update(releaseTime="2026-12-01T00:00:00Z")
    assert spdx.check(doc)["complete"]
    doc["@graph"][2].update(ai_autonomyType="maybe", ai_metric=[{"key": "a"}], releaseTime="2026-12-01")
    probs = spdx.check(doc)["packages"][0]["problems"]
    assert len(probs) == 3 and any(s.startswith("ai_autonomyType") for s in probs)
    assert spdx.check(doc["@graph"][2])["packages"][0]["spdxId"] == "urn:example:model"   # a bare element


def test_spdx_refuses_other_documents():
    assert _code(lambda: spdx.check({"spdxVersion": "SPDX-2.3", "packages": []})) == "TS2783"
    doc = _fixture()
    doc["@graph"] = doc["@graph"][:2]
    assert _code(lambda: spdx.check(doc)) == "TS2783"


def test_spdx_emitted_aipackage_passes_the_check(work):
    outs, pred, env = _receipt(work)
    doc = spdx.aipackage(str(work / "m.tstar"), env, PUB, release_time="2026-12-16T00:00:00Z")
    rep = spdx.check(doc)
    assert rep["complete"], rep
    (p,) = rep["packages"]
    assert {"ai_metric", "ai_metricDecisionThreshold", "ai_standardCompliance", "ai_limitation"} <= set(p["present"])
    assert all(t["filled"] for t in p["truestar_fields"].values())
    pkg = next(e for e in doc["@graph"] if e["type"] == "ai_AIPackage")
    assert pkg["ai_metricDecisionThreshold"] == [{"type": "DictionaryEntry", "key": spdx.METRIC_KEY,
                                                  "value": repr(BOUND)}]
    assert pkg["ai_standardCompliance"] == [attest.PREDICATE_TYPES["numerics"]]
    assert pkg["verifiedUsing"][0]["hashValue"] == attest.file_sha256(str(work / "m.tstar"))
    plain = spdx.aipackage(str(work / "m.tstar"))      # export check, release time from the file
    assert spdx.check(plain)["complete"]
    assert next(e for e in plain["@graph"] if e["type"] == "ai_AIPackage")["ai_standardCompliance"] == \
        [spdx.EXPORT_CHECK]


def test_cli_spdx_check_and_emit(work, capsys):
    fx = work / "fx.spdx.json"
    fx.write_text(json.dumps(_fixture()))
    assert cli_main(["attest", "spdx", str(fx), "--format", "agent"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["issues"][0]["code"] == "TS2784" and "releaseTime" in doc["issues"][0]["message"]
    out = str(work / "m.spdx.json")
    assert cli_main(["attest", "spdx", str(work / "m.tstar"), "--emit", "-o", out, "--format", "agent"]) == 0
    assert json.loads(capsys.readouterr().out)["report"]["complete"]
    assert cli_main(["attest", "spdx", out]) == 0
    assert "complete" in capsys.readouterr().out
