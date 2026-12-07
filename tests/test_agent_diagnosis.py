"""The agent JSON carries the diagnosis the text report prints (the formula that loses its digits at
an op), its first next action follows from it, and TS020's next action matches its cause."""

import json
import os

from truestar.agent import diagnosis, error_to_agent
from truestar.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "examples", "check_model.py")


def test_ill_conditioned_example_gets_rewrite_formula_first(capsys):
    assert main(["check", EXAMPLE, "--backends", "cpu", "--no-repro", "--format", "agent"]) == 1
    doc = json.loads(capsys.readouterr().out)
    cpu = doc["backends"][0]
    assert any("loses its digits" in n for n in cpu["notes"])
    ill = [d for d in cpu["diagnosis"] if d["kind"] == "ill_conditioned_formula"]
    assert ill and ill[0]["op"].startswith("aten.") and ill[0]["amplification"] > 1e3
    first = doc["next_actions"][0]
    assert first["kind"] == "rewrite_formula" and first["op"] == ill[0]["op"]
    assert first["line"] == 17 and "behaves differently" not in first["description"]
    assert first["command"].startswith("truestar check ") and first["command"].endswith("--format agent")


def test_diagnosis_parses_both_drilldown_conclusions():
    notes = [
        "op drilldown on norm#0: no single ATen op was confirmed wrong for its own inputs; the formula "
        "loses its digits at aten.sub.Tensor (op 5 of 10, amplification 9.1e+06), so the module's own "
        "math is what to change, not that op.",
        "op drilldown on blk#1: no single ATen op was confirmed wrong for its own inputs, and the module "
        "runs different ops on this backend, so its own code (for example a device specific branch) is "
        "the likely cause. Ops only here: aten.add; only in the reference: none.",
        "precision: something else",
    ]
    d = diagnosis(notes)
    assert [x["kind"] for x in d] == ["ill_conditioned_formula", "different_ops"]
    assert d[0]["module"] == "norm#0" and d[0]["op_index"] == 5 and d[0]["amplification"] == 9.1e6
    assert d[1]["module"] == "blk#1"


def test_ts020_next_action_follows_the_cause(tmp_path):
    def kind(message, path="m.py"):
        return error_to_agent("TS020", message, path)["next_actions"][0]["kind"]

    assert kind("nofile.py not found", "nofile.py") == "fix_path"
    assert kind("importing m.py failed: NameError: x") == "fix_import"
    assert kind("calling get_model() / get_inputs() in m.py failed: ValueError: y") == "fix_model_build"
    assert kind("m.py must define get_model(): ...") == "fix_model_file"


def test_missing_file_from_the_cli_says_the_file_is_missing(capsys, tmp_path):
    missing = str(tmp_path / "nofile.py")
    assert main(["check", missing, "--format", "agent"]) == 2
    act = json.loads(capsys.readouterr().out)["next_actions"][0]
    assert act["kind"] == "fix_path" and "does not exist" in act["description"]
    assert "get_model" not in act["description"]


def test_paths_inside_the_working_directory_are_relative(capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("TRUESTAR_PATHS", raising=False)
    model = os.path.join("examples", "check_model.py")
    assert main(["check", EXAMPLE, "--backends", "cpu", "--no-repro", "--format", "agent"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["model"]["file"] == model
    assert doc["backends"][0]["blamed_module"]["user_source"]["file"] == model
    assert doc["next_actions"][0]["file"] == model and f'"{model}"' in doc["next_actions"][0]["command"]
    assert main(["check", EXAMPLE, "--backends", "cpu", "--no-repro"]) == 1
    assert f"  source: {model}:17 " in capsys.readouterr().out


def test_paths_outside_or_with_the_switch_stay_absolute(monkeypatch, tmp_path):
    from truestar.agent import display_path

    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("TRUESTAR_PATHS", raising=False)
    outside = str(tmp_path / "m.py")
    assert display_path(outside) == os.path.abspath(outside)
    monkeypatch.setenv("TRUESTAR_PATHS", "absolute")
    assert display_path(EXAMPLE) == os.path.abspath(EXAMPLE)


def test_mcp_children_keep_absolute_paths():
    from truestar.mcp_server import _child_env

    assert _child_env()["TRUESTAR_PATHS"] == "absolute"
