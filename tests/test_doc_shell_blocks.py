"""The shell commands of every page run, with the output the page shows (scripts/check_docs_snippets.py).

Every ``truestar`` and ``python`` line of the plain, ``sh``, ``bash``, ``shell`` and ``console``
blocks of README.md and docs/**/*.md runs here on a CPU, in page order, in one directory with a copy
of examples/ (after the page's setup code in SHELL_PAGES, if any), and must exit with the code the
page gives it (0 unless an ``# exit N`` comment or SHELL_EXITS says otherwise). Where the page shows
the command's output (the lines under a ``$ `` line of a transcript, or a ``text`` block right after
the shell block) every shown line must appear in the output in that order, ``...`` skipping lines
(0.6 row A10d; before, only the 24 pages of SHELL_PAGES ran and only their exit codes counted). A
line that needs a GPU or a model the reader brings is a listed skip with its reason; a page whose
every line is skipped is a pytest skip with the first reason, never a pass.
docs/FIRST_TEN_MINUTES.md is run whole by tests/test_first_ten_minutes.py (SHELL_COVERED).
"""

import importlib.util
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _runner():
    spec = importlib.util.spec_from_file_location("check_docs_snippets",
                                                  os.path.join(ROOT, "scripts", "check_docs_snippets.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _runner()
ITEMS = {it["rel"]: it for it in R.collect() if it["kind"] == "shell"}
SLOW = {"README.md", "docs/TASKS.md"}    # README: a training step compiled, 60 s; TASKS: 18 tasks, 92 s


def test_every_page_with_commands_runs():
    pages = ["README.md"] + [os.path.relpath(os.path.join(d, n), ROOT).replace(os.sep, "/")
                             for d, _, fs in os.walk(os.path.join(ROOT, "docs")) for n in fs if n.endswith(".md")]
    for rel in pages:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            if R.shell_lines(f.read()):
                assert rel in ITEMS or rel in R.SHELL_COVERED, rel
    assert set(R.SHELL_PAGES) <= set(ITEMS)
    assert not set(R.SHELL_COVERED) & set(ITEMS)
    for rel in R.SHELL_PAGES:
        it = ITEMS[rel]
        # a line waiting for Triton counts: the GPU suite has it and runs the line (docs/ROCM.md has no other)
        runs = [ln for _, ln in it["lines"]
                if not R.skip_reason(rel, ln) and R.shell_needs(rel, ln) in (None, "triton")]
        assert runs, rel
    debugger = [ln for _, ln in ITEMS["docs/DEBUGGER.md"]["lines"]]
    assert any("truestar splice" in ln for ln in debugger)
    assert any(ln.startswith("truestar export") for _, ln in ITEMS["docs/EXPORT.md"]["lines"])
    # pages that show output for a command (measured in 0.6: README.md's transcript, and in a development
    # checkout README_DRAFT.md's text block right after a shell block; the public tree has no draft); the
    # guard is against the reader silently finding none
    assert ITEMS["README.md"].get("expect"), "README.md shows command output and the reader must find it"
    assert sum(len(it.get("expect", {})) for it in ITEMS.values()) >= (2 if "README_DRAFT.md" in ITEMS else 1)


def test_shell_blocks_read_the_output_a_page_shows():
    text = ("```console\n$ truestar diff a b\ntruestar diff: 3 outputs\n...\n  o0 same\n$ ls\nx\n"
            "$ python c.py\n```\n\n"
            "```sh\ntruestar check m.py   # exit 1\n```\n\n```text\nFAIL o0\n...\n```\n\n"
            "```sh\npython d.py\n```\n\nprose between\n\n```text\nnot this one's output\n```\n")
    got = R.shell_blocks(text)
    assert got == [(2, "truestar diff a b", ["truestar diff: 3 outputs", "...", "o0 same"]),
                   (8, "python c.py", []),
                   (12, "truestar check m.py   # exit 1", ["FAIL o0", "..."]),
                   (21, "python d.py", [])]
    assert R.missing_output(["truestar diff: 3 outputs", "...", "o0 same"],
                            "truestar diff:   3 outputs\nnoise\n  o0 same\n") is None
    assert R.missing_output(["o0 same", "truestar diff: 3 outputs"],
                            "truestar diff: 3 outputs\no0 same\n") == "truestar diff: 3 outputs"
    assert R.missing_output(["loss ... ok"], "loss 0.25 after 3 steps ok\n") is None
    assert R.missing_output(["loss 0.25"], "loss 0.26\n") == "loss 0.25"


def test_a_line_whose_shown_output_is_missing_fails():
    item = {"id": "x.md:shell", "kind": "shell", "rel": "x.md", "text": "", "setup": "",
            "lines": [(1, 'python -c "print(\'alpha\'); print(\'beta\')"')], "expect": {1: ["alpha", "...", "beta"]}}
    assert R.run_item(item, timeout=60.0)["status"] == "pass"
    item["expect"] = {1: ["beta", "alpha"]}
    r = R.run_item(item, timeout=60.0)
    assert r["status"] == "fail" and "missing 'alpha'" in r["reason"]


def test_every_skip_and_exit_entry_names_a_real_line():
    for path, needle, _code in R.SHELL_EXITS:
        assert any(needle in ln for _, ln in ITEMS[path]["lines"]), (path, needle)
    for path, needle, _mod in R.SHELL_NEEDS:
        assert any(needle in ln for _, ln in ITEMS[path]["lines"]), (path, needle)
    for path, needle, _cat, _why in R.SKIP:
        if path in ITEMS:                        # a skip on a shell page names a command line or a block
            blocks = [it["text"] for it in R.collect(path) if it["rel"] == path and it["kind"] != "shell"]
            assert any(needle in t for t in [ln for _, ln in ITEMS[path]["lines"]] + blocks), (path, needle)


def test_shell_lines_reads_plain_sh_and_transcript_blocks():
    text = ("```\npip install x\ntruestar check a.py   # exit 1\n```\n\n"
            "```python\ntruestar_not_a_command = 1\n```\n\n"
            "```sh\nPYTHONPATH=dir python b.py\n```\n\n"
            "```\n$ truestar diff r.tsrec\ntruestar diff: output line, not a command\n```\n\n"
            "```\ntruestar port: reference a.py vs candidate b.py\ntruestar bits check: UNCHANGED\n```\n")
    assert R.shell_lines(text) == [(3, "truestar check a.py   # exit 1"), (11, "PYTHONPATH=dir python b.py"),
                                   (15, "truestar diff r.tsrec")]
    assert R.shell_exit("x.md", "truestar check a.py   # exit 1") == 1
    assert R.shell_exit("x.md", "truestar check a.py") == 0
    env, argv = R.to_argv(["PYTHONPATH=dir", "python", "b.py"])
    assert env["PYTHONPATH"] == os.pathsep.join(["dir", R.SRC]) and argv[1:] == ["b.py"]
    assert R.to_argv(["PYTHONPATH=src", "python", "b.py"])[0] == {}


def test_a_line_with_the_wrong_exit_code_fails():
    item = {"id": "x.md:shell", "kind": "shell", "rel": "x.md", "text": "", "setup": "",
            "lines": [(1, 'python -c "print(1)"'), (2, 'python -c "raise SystemExit(1)"'),
                      (3, 'python -c "raise SystemExit(1)"   # exit 1')]}
    r = R.run_item(item, timeout=60.0)
    assert r["status"] == "fail" and "line 2" in r["reason"] and "the page says 0" in r["reason"]
    item["lines"] = [item["lines"][0], item["lines"][2]]
    assert R.run_item(item, timeout=60.0)["status"] == "pass"


def test_a_line_that_needs_a_missing_tool_is_a_listed_skip(monkeypatch):
    # a TOOL_NEEDS need (here the C++ compiler torch.compile uses on a CPU) is looked up on PATH; a line
    # waiting for a missing one is a listed skip with its reason, and the other lines still run and count
    monkeypatch.setenv("CXX", os.path.join(ROOT, "no-such-compiler"))
    assert not R.have_cxx()
    monkeypatch.setattr(R, "SHELL_NEEDS", R.SHELL_NEEDS + [("x.md", "# compiles", "@cxx")])
    item = {"id": "x.md:shell", "kind": "shell", "rel": "x.md", "text": "", "setup": "",
            "lines": [(1, 'python -c "print(1)"'), (2, 'python -c "raise SystemExit(3)"   # compiles')]}
    r = R.run_item(item, timeout=60.0)
    assert r["status"] == "pass" and [s["line"] for s in r["skipped"]] == [2], r
    assert r["skipped"][0]["category"] == "tool" and "C++ compiler" in r["skipped"][0]["reason"]
    monkeypatch.delenv("CXX")
    assert R.have_cxx() == any(shutil.which(n) for n in (("cl",) if sys.platform == "win32" else ("g++", "c++", "clang++")))


@pytest.mark.parametrize("rel", [pytest.param(rel, marks=[pytest.mark.slow] if rel in SLOW else [], id=rel)
                                 for rel in sorted(ITEMS)])
def test_the_page_commands_run(rel):
    pytest.importorskip("numba")                 # the compiled CPU executor (quickstart, splice, export)
    r = R.run_item(ITEMS[rel], timeout=600.0)
    if r["status"] == "skip":                    # every line is a listed skip or waits for a missing package
        assert not r["steps"] and len(r["skipped"]) == len(ITEMS[rel]["lines"]), rel
        assert all(s["reason"] for s in r["skipped"]), rel
        pytest.skip(r["reason"])
    assert r["status"] == "pass", f"{r.get('reason')}\n{r.get('tail', '')[-2000:]}"
    assert r["steps"], rel


def test_every_task_in_the_agents_table_has_a_tasks_section():
    """Each command of the AGENTS.md task table (and the README feature list) is on docs/TASKS.md."""
    import re

    with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
        agents = f.read()
    with open(os.path.join(ROOT, "docs", "TASKS.md"), encoding="utf-8") as f:
        tasks = f.read()
    table = [ln for ln in agents.splitlines() if ln.startswith("| ") and "`truestar " in ln]
    cmds = {m for ln in table for m in re.findall(r"`truestar ([a-z-]+)", ln)}
    assert len(cmds) >= 12, cmds
    missing = sorted(c for c in cmds if f"truestar {c}" not in tasks)
    assert not missing, missing
    assert len(re.findall(r"^## ", tasks, re.M)) >= 15


def test_a_command_continued_with_a_backslash_is_one_command():
    """0.6: a continued line was read as several commands, the first cut short and a continuation
    that starts with a command word run alone (shlex refused its trailing backslash)."""
    bs = chr(92)
    text = ("```\npython -m pytest -q a.py " + bs + "\n  b.py " + bs + "\n  c.py\n"
            "truestar check m.py\n```\n")
    assert R.shell_lines(text) == [(2, "python -m pytest -q a.py b.py c.py"), (5, "truestar check m.py")]


def test_no_page_line_installs_packages_into_the_suite_environment():
    """A page's install line would change the environment the suite runs in (docs/ROCM.md's ROCm
    torch wheel replaced the test box's CPU torch in the middle of a full suite), so every line the
    installer pattern matches must be a listed skip, and the runner refuses an unlisted one unrun."""
    assert R.INSTALLS.search('python -m pip install --index-url https://x/ "torch==2.15.0"')
    assert R.INSTALLS.search("pip3 install numpy") and R.INSTALLS.search("uv pip install truestar")
    assert R.INSTALLS.search("sudo apt-get install -y g++") and R.INSTALLS.search("conda install numba")
    assert not R.INSTALLS.search("truestar check model.py --pip-installed")
    unlisted = [(rel, n, line) for rel, it in ITEMS.items() for n, line in it["lines"]
                if R.INSTALLS.search(line) and not R.skip_reason(rel, line)]
    assert not unlisted, unlisted
    item = {"rel": "docs/NOT_A_PAGE.md", "lines": [(1, "python -m pip install torch")], "expect": {}}
    res = R._run_shell(item, ROOT, 5.0, {})
    assert res["status"] == "fail" and "installs packages" in res["reason"] and not res["steps"]
