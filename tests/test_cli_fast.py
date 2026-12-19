"""`truestar --version`, the top level help and the reference commands answer without torch, and
the command table they use (truestar._commands) holds exactly the parser's subcommands."""

import argparse
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "src"))

# run main() with any import of torch raising, and report whether torch got loaded
_RUN = r"""
import sys
sys.path.insert(0, {src!r})

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch blocked: " + name)
        return None

sys.meta_path.insert(0, _Block())
from truestar.cli import main
try:
    code = main({argv!r})
except SystemExit as e:
    code = e.code
sys.stdout.flush()
print("EXIT", code, "torch" in sys.modules, file=sys.stderr)
"""


def _run(argv):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-c", _RUN.format(src=SRC, argv=list(argv))], capture_output=True,
                       text=True, timeout=120, env=env)
    last = [l for l in r.stderr.splitlines() if l.startswith("EXIT ")]
    assert last, r.stderr[-2000:]
    _, code, torch_loaded = last[-1].split()
    return int(code), torch_loaded == "True", r.stdout, r.stderr


def test_version_prints_the_package_version_without_torch():
    import truestar

    for flag in ("--version", "-V"):
        code, loaded, out, _ = _run([flag])
        assert code == 0 and not loaded
        assert out.strip() == f"truestar {truestar.__version__}"


def test_top_level_help_is_short_grouped_and_torch_free():
    code, loaded, out, _ = _run(["--help"])
    assert code == 0 and not loaded
    assert out.startswith("usage: truestar [-h] [-V] COMMAND")
    assert "compiler and runtime" in out.splitlines()[2]  # leads with the destination, not checking
    assert "start here:" in out and "truestar check model.py" in out
    assert "check" in out and "export" in out and "--format text|json" in out
    assert len(out) < 6000


def test_no_arguments_prints_the_help_on_stderr_with_exit_2():
    code, loaded, out, err = _run([])
    assert code == 2 and not loaded and out == "" and "usage: truestar [-h] [-V] COMMAND" in err
    assert "start here:" in err and "{check," not in err.splitlines()[0]


@pytest.mark.parametrize("argv", [["explain", "TS010"], ["codes"], ["switches"],
                                  ["explain", "TS010", "--format", "agent"]])
def test_reference_commands_do_not_import_torch(argv):
    code, loaded, out, _ = _run(argv)
    assert code == 0 and not loaded and out.strip()


def test_reference_usage_error_is_still_exit_2(capsys):
    from truestar.cli import main

    assert main(["explain"]) == 2
    assert "required: code" in capsys.readouterr().err


def test_command_table_matches_the_parser():
    from truestar import _commands
    from truestar.cli import _build_parser

    p = _build_parser()
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    assert sorted(_commands.COMMANDS) == sorted(sub.choices)
    assert len(set(_commands.COMMANDS)) == len(_commands.COMMANDS)


def _json_out(capsys, argv, code=0):
    import json

    from truestar.cli import main

    assert main(argv) == code
    return json.loads(capsys.readouterr().out)


def test_codes_is_compact_by_default_and_full_keeps_the_old_document(capsys):
    import json

    from truestar.agent import code_table
    from truestar.cli import main

    assert main(["codes"]) == 0
    out = capsys.readouterr().out
    doc = json.loads(out)
    assert set(doc["codes"][0]) == {"code", "severity", "slug"} and len(doc["codes"]) == len(code_table())
    assert len(out) < 80_000  # the full table is about 320 KB
    assert main(["codes", "--full"]) == 0
    assert capsys.readouterr().out == json.dumps({"codes": code_table()}, indent=2) + "\n"


def test_codes_filters(capsys):
    doc = _json_out(capsys, ["codes", "TS010", "ts20", "divergence"])
    assert [r["code"] for r in doc["codes"]] == ["TS010", "TS020"]
    doc = _json_out(capsys, ["codes", "--prefix", "ts02"])
    assert doc["codes"] and all(r["code"].startswith("TS02") for r in doc["codes"])
    doc = _json_out(capsys, ["codes", "--search", "MODEL_FILE"])
    assert "TS020" in [r["code"] for r in doc["codes"]]
    doc = _json_out(capsys, ["codes", "--prefix", "TS01", "--full"])
    assert "meaning" in doc["codes"][0] and "more" not in doc
    doc = _json_out(capsys, ["codes", "TS9999x"], code=2)
    assert doc["unknown"] == ["TS9999x"] and doc["codes"] == []


def test_explain_takes_any_case_padding_or_slug_and_reports_unknown_on_stderr(capsys):
    from truestar import codes
    from truestar.cli import main

    for spelling in ("ts10", "TS010", "10", "[ts010]:", "divergence", "ts0010"):
        assert codes.explain(spelling)["code"] == "TS010", spelling
    assert codes.explain("ts1060")["code"] == "TS1060"
    assert main(["explain", "ts10", "nope"]) == 2
    cap = capsys.readouterr()
    assert cap.out.startswith("TS010 error divergence") and "nope" not in cap.out
    assert "nope: not a truestar code" in cap.err


def test_truestar_format_agent_makes_agent_json_the_default(capsys, monkeypatch):
    """TRUESTAR_FORMAT=agent: commands that take --format agent print one JSON document without the flag,
    an explicit --format text still wins, a usage error is agent JSON too, and an unknown value is
    ignored with one warning. Before: the switch did nothing and the text report came out."""
    import json

    from truestar.cli import _build_parser, _format_from_env, main

    monkeypatch.setenv("TRUESTAR_FORMAT", "agent")
    assert main(["explain", "ts10"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["code"] for r in doc["codes"]] == ["TS010"]
    assert main(["explain", "ts10", "--format", "text"]) == 0
    assert capsys.readouterr().out.startswith("TS010 error divergence")
    assert main(["check"]) == 2                                 # no model: a usage error, as agent JSON
    doc = json.loads(capsys.readouterr().out)
    assert doc["exit_code"] == 2 and "TS021" in doc["codes"]

    # every --format that takes agent defaults to it, and nothing else changes
    parser = _format_from_env(_build_parser())
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    with_agent = [n for n, p in sub.choices.items()
                  for a in p._actions if a.dest == "format" and a.choices and "agent" in a.choices]
    assert len(with_agent) >= 20
    assert all(a.default == "agent" for p in sub.choices.values() for a in p._actions
               if a.dest == "format" and a.choices and "agent" in a.choices)

    monkeypatch.setenv("TRUESTAR_FORMAT", "yaml")
    assert main(["explain", "ts10"]) == 0
    cap = capsys.readouterr()
    assert cap.out.startswith("TS010 error divergence") and "TRUESTAR_FORMAT='yaml'" in cap.err
