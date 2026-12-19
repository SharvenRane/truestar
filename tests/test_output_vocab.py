"""One output vocabulary (roadmap row 05-19, QOL B1-7, B1-9, B1-10, B1-11, B2-8, B2-10, B2-11): --format
text|json|agent|auto on every reporting command, --json-out PATH with the old --json PATH warned for one
release (TS2720), CheckReport._repr_html_ for notebooks, TRUESTAR_LOG in place of the old progress switch,
wall clock timing outside every hash, the sandbox profile (TS2721, TS2722) and the typed public signatures.
CPU only."""

import argparse
import ast
import itertools
import json
import os
import socket
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

MODEL = '''import torch


def get_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))


def get_inputs():
    return torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
'''

REAL_CLOCK = time.perf_counter

SLOW = '''import time
import torch


def get_model():
    time.sleep(60)
    return torch.nn.Linear(2, 2)


def get_inputs():
    return torch.randn(1, 2)
'''


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRUESTAR_")}
    env.update(PYTHONPATH=SRC, PYTHONIOENCODING="utf-8", **extra)
    return env


def _run(args, cwd, timeout=300, **env):
    return subprocess.run([sys.executable, "-m", "truestar", *args], cwd=cwd, env=_env(**env), capture_output=True,
                          text=True, encoding="utf-8", timeout=timeout, stdin=subprocess.DEVNULL)


def _tree(parser):
    stack, seen = [parser], []
    while stack:
        p = stack.pop()
        seen.append(p)
        for a in p._actions:
            if isinstance(a, argparse._SubParsersAction):
                stack.extend(a.choices.values())
    return seen


@pytest.fixture
def work(tmp_path, monkeypatch):
    (tmp_path / "model.py").write_text(MODEL)
    monkeypatch.chdir(tmp_path)
    for k in [k for k in os.environ if k.startswith("TRUESTAR_")]:
        monkeypatch.delenv(k)
    return tmp_path


# ---------------------------------------------------------------------------------------------- --json-out

def test_no_command_takes_a_bare_json_path_flag_any_more():
    """Every output file flag is --json-out with --json as its warned old spelling (one shared helper).
    Before: 40 commands took --json PATH and none took --json-out."""
    from truestar.cli import _build_parser
    from truestar.outflags import _JsonOut

    found = 0
    for p in _tree(_build_parser()):
        for a in p._actions:
            if "--json" in a.option_strings:
                assert "--json-out" in a.option_strings and isinstance(a, _JsonOut), p.prog
                found += 1
    assert found >= 30


def test_json_out_writes_the_report_and_the_old_spelling_warns(work, capsys):
    from truestar.cli import main

    assert main(["check", "model.py", "--backends", "cpu", "--no-repro", "--json-out", "new.json"]) == 0
    assert "TS2720" not in capsys.readouterr().err
    assert json.loads((work / "new.json").read_text())["status"] == "ok"
    assert main(["check", "model.py", "--backends", "cpu", "--no-repro", "--json", "old.json"]) == 0
    err = capsys.readouterr().err
    assert "warning [TS2720]: --json is renamed --json-out" in err and err.count("TS2720") == 1
    assert json.loads((work / "old.json").read_text())["status"] == "ok"
    assert main(["check", "model.py", "--backends", "cpu", "--no-repro", "--json=eq.json"]) == 0
    assert "TS2720" in capsys.readouterr().err and (work / "eq.json").is_file()


def test_changepack_compare_takes_json_out_and_format_json(tmp_path, capsys):
    import torch

    from truestar import changepack
    from truestar.changepack.__main__ import main

    m = torch.nn.Linear(2, 2).eval()
    for name in ("a.json", "b.json"):
        changepack.save(changepack.manifest(m, [torch.ones(1, 2)], key=b"k"), str(tmp_path / name))
    key = tmp_path / "key"
    key.write_bytes(b"k")
    args = ["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--key", str(key)]
    assert main(args + ["--format", "json", "--json-out", str(tmp_path / "r.json")]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["verdict"] == "IDENTICAL" and json.loads((tmp_path / "r.json").read_text()) == doc


# ---------------------------------------------------------------------------------------------- --format

def test_every_format_flag_takes_text_json_agent_and_auto():
    """Before: 46 commands took text|agent and refused json, 3 took text|json and refused agent, and
    no command took auto."""
    from truestar.cli import _build_parser

    n = 0
    for p in _tree(_build_parser()):
        for a in p._actions:
            if a.dest == "format" and a.option_strings:
                for word in ("text", "json", "agent", "auto"):
                    assert word in a.choices, (p.prog, a.choices)
                machine = a.type("json")
                assert machine in ("json", "agent") and a.type("agent") in ("json", "agent"), p.prog
                n += 1
    assert n >= 40


def test_format_json_is_agent_and_agent_is_json(capsys):
    from truestar.cli import main

    assert main(["explain", "ts10", "--format", "json"]) == 0
    a = json.loads(capsys.readouterr().out)
    assert main(["explain", "ts10", "--format", "agent"]) == 0
    assert json.loads(capsys.readouterr().out) == a and a["codes"][0]["code"] == "TS010"
    from truestar.cli import _build_parser

    p = _build_parser()
    assert p.parse_args(["selftest", "--format", "agent"]).format == "json"    # a json command takes agent
    assert p.parse_args(["port", "a.py", "b.py", "--format", "json"]).format == "agent"
    # fix, diff and splice always had both: json stays the full report, agent the envelope
    assert p.parse_args(["fix", "m.py", "--format", "json"]).format == "json"
    assert p.parse_args(["fix", "m.py", "--format", "agent"]).format == "agent"


def test_format_auto_follows_whether_stdout_is_a_terminal(capsys, monkeypatch):
    from truestar import outflags
    from truestar.cli import main

    monkeypatch.setattr(outflags, "stdout_is_terminal", lambda: False)
    assert main(["explain", "ts10", "--format", "auto"]) == 0
    assert json.loads(capsys.readouterr().out)["codes"][0]["code"] == "TS010"
    monkeypatch.setattr(outflags, "stdout_is_terminal", lambda: True)
    assert main(["explain", "ts10", "--format", "auto"]) == 0
    assert capsys.readouterr().out.startswith("TS010 error divergence")


@pytest.mark.parametrize("value", ["json", "auto"])
def test_truestar_format_json_and_auto(value, capsys, monkeypatch):
    """TRUESTAR_FORMAT=json or auto (stdout not a terminal under pytest): JSON without the flag, usage
    errors included. Before: only agent and text were read; json and auto warned and were ignored."""
    from truestar import outflags
    from truestar.cli import main

    monkeypatch.setattr(outflags, "stdout_is_terminal", lambda: False)
    monkeypatch.setenv("TRUESTAR_FORMAT", value)
    assert main(["explain", "ts10"]) == 0
    assert json.loads(capsys.readouterr().out)["codes"][0]["code"] == "TS010"
    assert main(["check"]) == 2
    doc = json.loads(capsys.readouterr().out)
    assert "TS021" in doc["codes"]
    assert main(["explain", "ts10", "--format", "text"]) == 0
    assert capsys.readouterr().out.startswith("TS010 error divergence")


def test_usage_error_with_format_json_is_one_json_document(capsys):
    from truestar.cli import main

    assert main(["check", "--format", "json"]) == 2
    doc = json.loads(capsys.readouterr().out)
    assert doc["exit_code"] == 2 and "TS021" in doc["codes"]


# ---------------------------------------------------------------------------------------------- notebook

def test_check_report_has_a_compact_escaped_html_and_markdown_view():
    """Before: CheckReport had no _repr_html_ and its repr was the whole dataclass (every layer)."""
    import torch

    import truestar

    torch.manual_seed(0)
    rep = truestar.check(torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh()), torch.randn(3, 4),
                         backends=["cpu"], model_name="<script>alert(1)</script>")
    html = rep._repr_html_()
    assert "<table>" in html and "<script>" not in html and "&lt;script&gt;" in html
    for col in ("backend", "status", "worst error", "bound", "output error"):
        assert f"<th>{col}</th>" in html
    assert "<td>cpu</td>" in html and "<td>OK</td>" in html
    row = rep.summary_rows()[0]
    assert row["backend"] == "cpu" and row["worst_error"] is not None and row["bound"] > row["worst_error"]
    md = rep._repr_markdown_()
    assert "| backend | status |" in md and "| cpu | OK |" in md
    r = repr(rep)
    assert r.startswith("CheckReport(model='<script>") and "cpu=ok" in r and len(r) < 200


# ---------------------------------------------------------------------------------------------- TRUESTAR_LOG

def test_truestar_log_levels_and_the_old_name(monkeypatch):
    from truestar import progress

    monkeypatch.delenv("TRUESTAR_LOG", raising=False)
    monkeypatch.delenv("TRUESTAR_PROGRESS", raising=False)
    assert progress.log_level() == ""
    for v, level, on in (("info", "info", True), ("debug", "debug", True), ("off", "off", False)):
        monkeypatch.setenv("TRUESTAR_LOG", v)
        assert progress.log_level() == level and progress.stage_enabled() is on
    monkeypatch.delenv("TRUESTAR_LOG")
    monkeypatch.setenv("TRUESTAR_PROGRESS", "1")          # the old name, read through switches.RENAMED
    assert progress.log_level() == "info" and progress.stage_enabled()
    monkeypatch.setenv("TRUESTAR_PROGRESS", "0")
    assert progress.log_level() == "off" and not progress.stage_enabled()
    monkeypatch.setenv("TRUESTAR_LOG", "info")             # the new name wins
    assert progress.log_level() == "info"


def test_truestar_log_info_sends_the_truestar_loggers_to_stderr():
    code = ("import logging\nfrom truestar.progress import setup_logging\n"
            "assert setup_logging()\nlogging.getLogger('truestar.verify').info('note one')\n"
            "logging.getLogger('truestar.verify').debug('note two')\n")
    for level, want, not_want in (("info", "note one", "note two"), ("debug", "note two", None)):
        p = subprocess.run([sys.executable, "-c", code], env=_env(TRUESTAR_LOG=level), capture_output=True,
                           text=True, timeout=120)
        assert p.returncode == 0, p.stderr
        assert f"truestar: truestar.verify: {want}" in p.stderr and p.stdout == ""
        if not_want:
            assert not_want not in p.stderr
    p = subprocess.run([sys.executable, "-c", code.replace("assert setup_logging()", "assert not setup_logging()")],
                       env=_env(), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "note one" not in p.stderr, p.stderr


def test_switches_reports_the_old_progress_name_as_renamed_not_unknown(tmp_path):
    """Before: the old name was its own switch row; now it is a renamed spelling of TRUESTAR_LOG that the
    strict kernel set gate accepts, and the switch count did not grow."""
    from truestar import kernelset, switches

    assert "TRUESTAR_LOG" in switches.SWITCHES and "TRUESTAR_PROGRESS" not in switches.SWITCHES
    assert switches.RENAMED["TRUESTAR_PROGRESS"][0] == "TRUESTAR_LOG"
    assert kernelset.gate({"TRUESTAR_PROGRESS": "1"}, strict=True)["unknown"] == []
    p = _run(["switches", "--id", "--strict"], tmp_path, TRUESTAR_PROGRESS="1")
    assert p.returncode == 0, p.stderr
    doc = json.loads(p.stdout)
    assert doc["unknown"] == [] and doc["renamed"] == {"TRUESTAR_PROGRESS": "TRUESTAR_LOG"}
    row = next(r for r in doc["set"] if r["name"] == "TRUESTAR_PROGRESS")
    assert row["renamed_to"] == "TRUESTAR_LOG" and row["code"] == "TS2720" and row["value"] == "1"
    assert "TRUESTAR_PROGRESS is renamed TRUESTAR_LOG" in p.stderr


# ---------------------------------------------------------------------------------------------- timing

def test_timing_sits_outside_every_hash(work, monkeypatch, capsys):
    """Agent JSON carries timing.elapsed_s; two runs whose clocks differ give receipts with the same bytes
    and the same sha256, and a document with a timing key hashes as one without it."""
    from truestar import prreceipt
    from truestar.cli import main

    docs = []
    for i, step in enumerate((0.25, 7.5)):
        clock = itertools.count()
        monkeypatch.setattr(time, "perf_counter", lambda: next(clock) * step)
        assert main(["check", "model.py", "--backends", "cpu", "--no-repro", "--format", "agent",
                     "--receipt", f"r{i}.json"]) == 0
        docs.append(json.loads(capsys.readouterr().out))
    monkeypatch.setattr(time, "perf_counter", REAL_CLOCK)
    assert docs[0]["timing"]["elapsed_s"] != docs[1]["timing"]["elapsed_s"]
    assert set(docs[0]["timing"]["stages"]) == {"load", "check"}
    strip = [{k: v for k, v in d.items() if k != "timing"} for d in docs]
    assert strip[0] == strip[1]
    assert (work / "r0.json").read_bytes() == (work / "r1.json").read_bytes()
    rec = prreceipt.load(str(work / "r0.json"))
    assert "timing" not in rec
    assert prreceipt.receipt_hash({**rec, "timing": {"elapsed_s": 99.0}}) == rec["sha256"]


# ---------------------------------------------------------------------------------------------- sandbox

def test_sandbox_flag_parsing():
    from truestar.sandbox import DEFAULT_SECONDS, split_flag

    assert split_flag(["--sandbox", "check", "m.py"]) == (["check", "m.py"], DEFAULT_SECONDS)
    assert split_flag(["--sandbox=30", "explain", "ts10"]) == (["explain", "ts10"], 30.0)
    assert split_flag(["check", "--sandbox"]) == (["check", "--sandbox"], None)   # only before the command
    with pytest.raises(ValueError):
        split_flag(["--sandbox=0", "check"])


def test_sandbox_refuses_writes_outside_and_gpu_requests(tmp_path):
    from truestar.sandbox import refusal

    root = tmp_path / "root"
    root.mkdir()
    ns = argparse.Namespace
    assert refusal(ns(json_path="out/r.json", backends="cpu,sim:a100"), str(root)) is None
    assert refusal(ns(json_path=str(root / "x.json")), str(root)) is None
    assert "outside the working directory" in refusal(ns(json_path=str(tmp_path / "x.json")), str(root))
    assert "outside" in refusal(ns(output="../escape.tstar"), str(root))
    assert "asks for a GPU" in refusal(ns(backends="cpu,cuda"), str(root))
    assert "asks for a GPU" in refusal(ns(device="cuda:0"), str(root))


def test_sandbox_network_guard_and_caches(tmp_path):
    from truestar import sandbox

    env = {}
    try:
        set_ = sandbox.enter(str(tmp_path), environ=env)
        assert env["TRUESTAR_CACHE_DIR"] == os.path.join(str(tmp_path), ".truestar", "cache")
        assert env["CUDA_VISIBLE_DEVICES"] == "" and set_["HF_HUB_OFFLINE"] == "1"
        with pytest.raises(sandbox.SandboxRefused) as e:
            socket.getaddrinfo("example.com", 443)
        assert e.value.code == "TS2721" and "[TS2721]" in str(e.value)
        with pytest.raises(OSError):                           # libraries see a network error
            socket.create_connection(("192.0.2.1", 80), timeout=1)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        with pytest.raises(sandbox.SandboxRefused):
            s.connect(("192.0.2.1", 80))
        s.close()
        assert socket.getaddrinfo("localhost", 80)             # the local machine stays reachable
    finally:
        sandbox.leave()
    socket.getaddrinfo("localhost", 80)


def test_sandbox_cli_refuses_with_a_json_document(work):
    outside = os.path.join(os.path.dirname(str(work)), "outside.json")
    p = _run(["--sandbox", "check", "model.py", "--json-out", outside, "--format", "json"], work)
    assert p.returncode == 2, p.stderr
    doc = json.loads(p.stdout)
    assert doc["codes"] == ["TS2721"] and not os.path.exists(outside)
    p = _run(["--sandbox", "check", "model.py", "--backends", "cuda"], work)
    assert p.returncode == 2 and "error [TS2721]: sandbox: --backends cuda asks for a GPU" in p.stderr
    p = _run(["--sandbox", "check", "model.py", "--backends", "cpu", "--no-repro", "--format", "json"], work)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["status"] == "ok"


def test_sandbox_wall_clock_cap_stops_the_command(work):
    (work / "slow.py").write_text(SLOW)
    t = time.time()
    p = _run(["--sandbox=3", "check", "slow.py", "--backends", "cpu", "--format", "json"], work, timeout=120)
    assert p.returncode == 2 and time.time() - t < 50, p.stderr
    doc = json.loads(p.stdout)
    assert doc["codes"] == ["TS2722"] and doc["exit_code"] == 2


# ---------------------------------------------------------------------------------------------- typed surface

_TYPED = {"backends.py": ("Backend",), "fitting.py": ("train_step",), "parallel/pipeline.py": ("pipeline_step",),
          "tolerance.py": ("close_report", "assert_derived_close"), "autotune.py": ("verified_autotune",),
          "compiler/executor.py": ("CompiledExecutor",), "check.py": ("check", "CheckReport")}


def _missing(fn):
    a = fn.args
    params = [x for i, x in enumerate(a.posonlyargs + a.args + a.kwonlyargs)
              if not (i == 0 and x.arg in ("self", "cls"))]
    out = [x.arg for x in params if x.annotation is None]
    out += ["*" + x.arg for x in (a.vararg, a.kwarg) if x is not None and x.annotation is None]
    if fn.returns is None and fn.name != "__init__":
        out.append("return")
    return out


def test_the_public_top_level_signatures_are_fully_annotated():
    """pyright --verifytypes saw these public names as partially unknown (unannotated parameters and
    returns). Before: 12 of them missed an annotation."""
    bad = {}
    for rel, names in _TYPED.items():
        tree = ast.parse(open(os.path.join(SRC, "truestar", rel), encoding="utf-8").read())
        for node in tree.body:
            if getattr(node, "name", None) not in names:
                continue
            fns = [node] if isinstance(node, ast.FunctionDef) else [
                b for b in node.body if isinstance(b, ast.FunctionDef) and (not b.name.startswith("_")
                                                                             or b.name == "__init__")]
            for fn in fns:
                miss = _missing(fn)
                if miss:
                    bad[f"{rel}:{node.name}.{fn.name}"] = miss
    assert bad == {}
