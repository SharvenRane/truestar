"""`truestar bugreport`: versions, platform, switches set and the last error, with no personal data and
no environment variables other than TRUESTAR_* switches; the default run imports no torch."""

import json
import os
import subprocess
import sys

import pytest

from truestar import bugreport
from truestar.cli import main

SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache" / "kernels"))
    return tmp_path / "cache"


def _report(capsys):
    assert main(["bugreport", "-o", "-"]) == 0
    text = capsys.readouterr().out
    body = text.split("```json\n", 1)[1].split("\n```", 1)[0]
    return text, json.loads(body)


def test_report_holds_versions_switches_and_no_other_environment(state, capsys, monkeypatch):
    import truestar

    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    monkeypatch.setenv("TRUESTAR_HUB_TOKEN", "abc123")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "do-not-print")
    text, doc = _report(capsys)
    assert doc["truestar"] == truestar.__version__ and doc["python"] == sys.version.split()[0]
    assert doc["switches_set"]["TRUESTAR_VERIFY"] == "all"
    assert doc["switches_set"]["TRUESTAR_HUB_TOKEN"] == "<redacted>" and "abc123" not in text
    assert "do-not-print" not in text and "AWS_SECRET" not in text
    assert doc["last_error"] is None and "last error: none recorded" in text


def test_home_and_user_name_are_scrubbed(state, capsys, monkeypatch):
    home = os.path.expanduser("~")
    monkeypatch.setenv("TRUESTAR_AOT_DIR", os.path.join(home, "work", "aot"))
    text, doc = _report(capsys)
    assert home not in text and home.replace("\\", "/") not in text
    assert doc["switches_set"]["TRUESTAR_AOT_DIR"].startswith("~")


def test_usage_error_is_remembered_without_argument_values(state, capsys):
    assert main(["check", "--backends", "cuda", "--nonsense"]) == 2
    capsys.readouterr()
    err = bugreport.last_error()
    assert err["kind"] == "usage" and err["code"] == "TS021"
    assert err["command"] == ["check", "--backends", "--nonsense"] and "cuda" not in err["command"]
    text, doc = _report(capsys)
    assert doc["last_error"]["code"] == "TS021" and "last error: TS021" in text


def test_uncaught_exception_is_remembered_with_package_frames(state):
    try:
        raise RuntimeError(f"[TS1353] cache at {os.path.expanduser('~')} is read only")
    except RuntimeError as exc:
        bugreport.remember_exception(exc, ["run", "model.tstar", "--device", "cpu"])
    err = bugreport.last_error()
    assert err["code"] == "TS1353" and err["command"] == ["run", "--device"]
    assert os.path.expanduser("~") not in err["message"] and "~" in err["message"]
    assert err["frames"] and all(":" in f for f in err["frames"])


def test_default_run_writes_a_file_and_imports_no_torch(tmp_path):
    out = tmp_path / "report.md"
    code = ("import sys\n"
            "class B:\n"
            "    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'torch' or n.startswith('torch.'): raise ImportError(n)\n"
            "sys.meta_path.insert(0, B())\n"
            f"sys.path.insert(0, {SRC!r})\n"
            "from truestar.cli import main\n"
            f"raise SystemExit(main(['bugreport', '-o', {str(out)!r}]))\n")
    env = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / "c" / "k"))
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr
    assert out.read_text(encoding="utf-8").startswith("## Truestar bug report")
