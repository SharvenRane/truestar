"""Agent error contract v2 (docs/ERROR_CONTRACT.md): one JSON object per error, over every registered code,
with the 0.4 text form of str(err) kept."""

import importlib.util
import json
import os
import re

import pytest

from truestar import codes, errcontract
from truestar.code_fixes import FIXES
from truestar.code_meta import CATEGORIES, META
from truestar.codes import CODES, CodedError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = sorted(CODES, key=lambda c: int(c[2:]))


class _Err(CodedError, ValueError):
    pass


def _types(t):
    return t if isinstance(t, list) else [t]


def _is(value, t):
    return {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
            "integer": isinstance(value, int) and not isinstance(value, bool), "boolean": isinstance(value, bool),
            "null": value is None, "number": isinstance(value, (int, float)) and not isinstance(value, bool)}[t]


def _validate(value, schema, path="$"):
    """The subset of JSON schema ERROR_SCHEMA uses: type, const, enum, pattern, required, properties,
    additionalProperties false, items. Returns a list of problems."""
    out = []
    if "const" in schema and value != schema["const"]:
        out.append(f"{path}: {value!r} is not {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: {value!r} not in {schema['enum']}")
    if "type" in schema and not any(_is(value, t) for t in _types(schema["type"])):
        return out + [f"{path}: {type(value).__name__} is not {schema['type']}"]
    if "pattern" in schema and isinstance(value, str) and not re.search(schema["pattern"], value):
        out.append(f"{path}: {value!r} does not match {schema['pattern']}")
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                out.append(f"{path}: missing {k}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            out += [f"{path}: unexpected {k}" for k in value if k not in props]
        for k, sub in props.items():
            if k in value:
                out += _validate(value[k], sub, f"{path}.{k}")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            out += _validate(v, schema["items"], f"{path}[{i}]")
    return out


def _check(doc):
    problems = _validate(doc, errcontract.ERROR_SCHEMA)
    json.dumps(doc, allow_nan=False)                       # strict JSON
    return problems


def test_the_validator_catches_a_bad_object():
    doc = errcontract.build("TS010", "x")
    bad = dict(doc, category="weather", extra=1)
    assert any("category" in p for p in _check(bad)) and any("unexpected extra" in p for p in _check(bad))


def test_every_code_has_a_category_row():
    spec = importlib.util.spec_from_file_location("gen_code_meta", os.path.join(ROOT, "scripts", "gen_code_meta.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.missing() == [], "run: PYTHONPATH=src python scripts/gen_code_meta.py"
    assert set(META) == set(CODES)
    for c, (cat, retry) in META.items():
        assert cat in CATEGORIES and isinstance(retry, bool), c
        if CODES[c][0] == "info":
            assert cat == "report", c


@pytest.mark.parametrize("code", ALL)
def test_every_registered_code_round_trips(code):
    """For every code: the raised error keeps its 0.4 text (message first, then its fix line with docs paths as site URLs), the code
    parses back, and to_dict() is one valid contract object carrying the code's table entries."""
    msg = f"[{code}] something specific happened"
    try:
        raise _Err(msg)
    except _Err as e:
        err = e
    text = str(err)
    assert text.splitlines()[0] == msg and f"\n  fix ({code}): {codes.with_doc_urls(FIXES[code])}" in text
    assert codes.ts_code_of(err) == code
    d = err.to_dict()
    assert _check(d) == [], (code, _check(d))
    sev, slug, meaning = CODES[code]
    assert (d["code"], d["slug"], d["severity"], d["category"], d["retryable"]) == (code, slug, sev, *META[code])
    assert d["message"] == msg and d["diagnosis"] == {"summary": msg, "detail": [], "meaning": meaning}
    assert d["fix"]["text"] == FIXES[code] and d["doc_url"].endswith(f"#{code.lower()}")
    assert d["doc_path"] == f"docs/ERRORS.md#{code.lower()}" and d["exception"] == "_Err"
    assert d["location"]["file"] == __file__ and d["location"]["user_code"] is True


def test_location_points_at_the_user_frame_not_the_package():
    from truestar.ir.core import ShapeError

    def user_code():
        raise ShapeError("matmul", "inner dims differ", [("a", "f32[2, 3]"), ("b", "f32[4, 5]")], source="model.py:7")

    with pytest.raises(ShapeError) as ei:
        user_code()
    d = ei.value.to_dict()
    assert d["code"] == "TS2172" and d["category"] == "input"
    loc = d["location"]
    assert loc["function"] == "user_code" and loc["file"] == __file__ and loc["user_code"]
    assert loc["op"] == "matmul" and loc["source"] == "model.py:7"
    assert d["diagnosis"]["summary"] == "shape error in matmul: inner dims differ"
    assert d["diagnosis"]["detail"] == ["  a: f32[2, 3]", "  b: f32[4, 5]", "  at: model.py:7"]


def test_an_error_that_was_never_raised_has_no_location():
    d = _Err("[TS010] built, not raised").to_dict()
    assert d["location"] is None and _check(d) == []


def test_expected_and_actual_are_json_safe():
    import torch

    e = _Err("[TS010] wrong value")
    e.expected, e.actual = torch.tensor(1.5), {"rel_err": float("nan"), "values": [1.0, float("inf")]}
    d = e.to_dict()
    assert d["expected"] == {"dtype": "float32", "shape": [], "value": 1.5}
    assert d["actual"] == {"rel_err": None, "values": [1.0, None]} and _check(d) == []


def test_a_single_did_you_mean_becomes_an_edit():
    d = errcontract.build("TS021", "argument command: invalid choice: 'chek'; did you mean 'check'?")
    assert d["fix"]["edits"] == [{"kind": "replace_text", "old": "chek", "new": "check"}]
    assert d["fix"]["applicability"] == "review" and _check(d) == []
    several = errcontract.build("TS021", "no attribute 'fitt'; did you mean 'fit', 'fit2'?")
    assert several["fix"]["edits"] == [] and several["fix"]["applicability"] == "manual"


def test_edits_the_error_proposes_win():
    e = _Err("[TS021] --dtype f33 is not a dtype")
    e.fix_edits = [{"kind": "set_argument", "name": "--dtype", "old": "f33", "new": "float32"}, {"kind": "bogus"}]
    e.fix_applicability = "machine"
    d = e.to_dict()
    assert d["fix"]["edits"] == [{"kind": "set_argument", "name": "--dtype", "old": "f33", "new": "float32"}]
    assert d["fix"]["applicability"] == "machine" and _check(d) == []


def test_fix_commands_are_the_truestar_commands_the_fix_names():
    d = errcontract.build("TS001", "no such backend")
    assert "truestar backends" in d["fix"]["commands"]
    assert all(c.startswith("truestar ") for c in d["fix"]["commands"])


def test_retryable_follows_the_table_and_the_error():
    assert errcontract.build("TS1821", "rank 1 timed out")["retryable"] is True
    assert errcontract.build("TS010", "diverged")["retryable"] is False
    e = _Err("[TS010] diverged")
    e.retryable = True
    assert e.to_dict()["retryable"] is True


def test_plain_exceptions_and_key_errors():
    from truestar.nn.core import ParamTreeError

    d = errcontract.error_dict(ValueError("[TS023] bad layer size"))
    assert d["code"] == "TS023" and d["exception"] == "ValueError"
    assert errcontract.error_dict(RuntimeError("no code at all"))["code"] == "TS021"
    assert errcontract.error_dict(RuntimeError("no code"), default_code="TS2441")["code"] == "TS2441"
    k = ParamTreeError("[TS023] missing key 'w'")
    assert k.to_dict()["message"] == "[TS023] missing key 'w'"


def test_build_refuses_an_unknown_code_and_normalizes():
    with pytest.raises(KeyError):
        errcontract.build("TS99999", "x")
    assert errcontract.build("ts10", "x")["code"] == "TS010"


def test_framed_style_is_opt_in(monkeypatch):
    monkeypatch.delenv("TRUESTAR_ERROR_STYLE", raising=False)
    plain = str(_Err("[TS010] output 0 diverged"))
    assert plain.startswith("[TS010] output 0 diverged\n  fix (TS010): ")
    monkeypatch.setenv("TRUESTAR_ERROR_STYLE", "framed")
    text = str(_Err("[TS010] output 0 diverged"))
    head = text.splitlines()[0]
    assert head.startswith("== DIVERGENCE ") and head.endswith(" TS010 error") and len(head) == 78
    assert "[TS010] output 0 diverged" in text and "Fix: " in text and "Docs: https://" in text
    assert codes.ts_code_of(_Err("[TS010] output 0 diverged")) == "TS010"   # the code still parses
    assert _Err("[TS010] x").render() == text.replace("output 0 diverged", "x")


def test_the_agent_error_document_carries_the_object():
    from truestar.agent import error_to_agent

    doc = error_to_agent("TS020", "model.py not found", "model.py")
    assert doc["issues"][0]["code"] == "TS020" and doc["error"]["code"] == "TS020"
    assert doc["error"]["message"] == "model.py not found" and _check(doc["error"]) == []


def test_the_docs_page_prints_the_schema():
    with open(os.path.join(ROOT, "docs", "ERROR_CONTRACT.md"), encoding="utf-8") as f:
        page = f.read()
    m = re.search(r"<!-- schema -->\n```json\n(.*?)\n```", page, re.S)
    assert m, "docs/ERROR_CONTRACT.md lost its schema block"
    assert json.loads(m.group(1)) == errcontract.ERROR_SCHEMA
    for field in errcontract.ERROR_SCHEMA["required"]:
        assert f"`{field}`" in page, field
    for cat in CATEGORIES:
        assert f"`{cat}`" in page, cat
