"""The shell commands of the most read pages run (scripts/check_docs_snippets.py SHELL_PAGES).

README.md, docs/GETTING_STARTED.md, docs/DEBUGGER.md, docs/EXPORT.md, docs/TASKS.md, docs/RECORD_DIFF.md,
docs/RANGE.md, docs/INVARIANCE.md, docs/GRAD_CHECK.md and the reference pages in SHELL_PAGES (kernel,
port, profile, bisect, evalcert, conform, change pack, errors, switches, rounding model, migrate
check, releases, intref, tensor core models, devices) show their commands in plain fenced blocks.
Every ``truestar`` and ``python`` line of those blocks runs here on a CPU, in page order, in one directory with a copy of examples/, and must exit with the code the page gives
it (0 unless an ``# exit N`` comment or SHELL_EXITS says otherwise). A line that needs a GPU or a
model the reader brings is a listed skip with its reason.
"""

import importlib.util
import os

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


def test_every_shell_page_has_runnable_lines():
    assert set(ITEMS) == set(R.SHELL_PAGES)
    for rel, it in ITEMS.items():
        runs = [ln for _, ln in it["lines"] if not R.skip_reason(rel, ln) and not R.shell_needs(rel, ln)]
        assert runs, rel
    debugger = [ln for _, ln in ITEMS["docs/DEBUGGER.md"]["lines"]]
    assert any("truestar splice" in ln for ln in debugger)
    assert any(ln.startswith("truestar export") for _, ln in ITEMS["docs/EXPORT.md"]["lines"])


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


@pytest.mark.parametrize("rel", [pytest.param(rel, marks=[pytest.mark.slow] if rel in SLOW else [], id=rel)
                                 for rel in sorted(R.SHELL_PAGES)])
def test_the_page_commands_run(rel):
    pytest.importorskip("numba")                 # the compiled CPU executor (quickstart, splice, export)
    r = R.run_item(ITEMS[rel], timeout=600.0)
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
