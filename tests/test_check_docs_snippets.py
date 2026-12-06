"""scripts/check_docs_snippets.py: it finds every Python block and example command, and grades runs.

Fast: one run is a two line snippet in a fresh process; nothing imports torch in a child.
"""

import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    path = os.path.join(ROOT, "scripts", "check_docs_snippets.py")
    spec = importlib.util.spec_from_file_location("check_docs_snippets", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MD = """# Title

```python
x = 1
```

```
truestar check model.py
```

* a list item with an indented block:

  ```py
  y = 2
      z = 3
  ```

````python
s = '''
```
'''
````

```json
{"a": 1}
```
"""


def test_extracts_python_blocks_only_with_their_line_and_indent():
    c = load()
    blocks = c.extract_blocks(MD)
    assert [line for line, _ in blocks] == [4, 14, 19]
    assert blocks[0][1] == "x = 1\n"
    assert blocks[1][1] == "y = 2\n    z = 3\n"       # the fence's indent is removed, the rest kept
    assert "```" in blocks[2][1]                       # a longer fence holds a shorter one


def test_docstring_commands_inline_wrapped_and_env_prefix():
    c = load()
    src = '''"""`truestar parallel examples/m.py --layout tp=2
--kernels rl`: wrapped over two lines. A mention of `truestar kernel` is not a command.

    truestar record examples/m.py -o before.tsrec      # comment
    TRUESTAR_X=1 truestar diff before.tsrec --replay
Run: ``PYTHONPATH=src python examples/m.py``
"""
'''
    cmds = c.docstring_commands(src)
    assert cmds == [
        ["truestar", "parallel", "examples/m.py", "--layout", "tp=2", "--kernels", "rl"],
        ["truestar", "record", "examples/m.py", "-o", "before.tsrec"],
        ["TRUESTAR_X=1", "truestar", "diff", "before.tsrec", "--replay"],
        ["PYTHONPATH=src", "python", "examples/m.py"],
    ]
    env, argv = c.to_argv(cmds[2])
    assert c.to_argv(cmds[3])[0] == {}                 # PYTHONPATH=src is the checkout, set already
    assert env == {"TRUESTAR_X": "1"} and argv[1:] == ["-m", "truestar", "diff", "before.tsrec",
                                                         "--replay"]


def test_skip_table_entries_point_at_real_text():
    c = load()
    items = c.collect()
    shipped = {it["rel"] for it in items}
    for path, needle, category, reason in c.SKIP:
        assert reason and category, (path, needle)
        if path not in shipped:          # a doc kept out of the public repo
            continue
        assert any(it["rel"] == path and needle in it["text"] for it in items), (path, needle)


def test_run_grades_pass_fail_and_reruns_after_earlier_blocks():
    c = load()
    ok = c.run_item({"id": "a:1", "kind": "doc", "rel": "a", "text": "", "code": "print(1)\n",
                     "before": []})
    assert ok["status"] == "pass", ok
    bad = c.run_item({"id": "a:2", "kind": "doc", "rel": "a", "text": "",
                      "code": "raise SystemExit('boom')\n", "before": []})
    assert bad["status"] == "fail" and "boom" in bad["tail"]
    later = c.run_item({"id": "a:3", "kind": "doc", "rel": "a", "text": "", "code": "print(v)\n",
                        "before": ["v = 5\n"]})
    assert later["status"] == "pass" and later["with_earlier_blocks"]


def test_a_sketch_with_a_wrong_truestar_name_fails_and_names_it():
    c = load()
    code = ("import truestar\nimport truestar.fix\nfrom truestar.export import export, laod\n"
            "truestar.fix.fixx(model)\ntruestar.check(model, inputs, backendz=['cpu'])\n")
    r = c.run_item({"id": "a:4", "kind": "doc", "rel": "a", "text": code, "code": code, "before": []})
    assert r["status"] == "fail", r
    for needle in ("has no laod", "has no attribute fixx", "no keyword 'backendz'"):
        assert needle in r["reason"], r["reason"]
    good = "import truestar\nreport = truestar.check(model, inputs)\n"
    r = c.run_item({"id": "a:5", "kind": "doc", "rel": "a", "text": good, "code": good, "before": []})
    assert r["status"] == "fragment" and r["missing"] == "model", r


def test_a_block_that_forgets_an_import_fails():
    c = load()
    code = "import truestar\ny = torch.zeros(3)\n"
    r = c.run_item({"id": "a:6", "kind": "doc", "rel": "a", "text": code, "code": code, "before": []})
    assert r["status"] == "fail" and "missing import: 'torch'" in r["reason"], r


ONBOARDING = ("README.md:", "docs/GETTING_STARTED.md:", "docs/index.md:", "docs/SWITCHES.md:", "examples/quickstart.py")


@pytest.mark.slow
def test_the_onboarding_pages_and_the_quickstart_run():
    pytest.importorskip("numba")
    c = load()
    items = [it for it in c.collect() if it["id"].startswith(ONBOARDING)
             and it["kind"] != "shell"]                # tests/test_doc_shell_blocks.py
    assert any(it["id"] == "examples/quickstart.py" for it in items)
    results = [c.run_item(it, timeout=300.0) for it in items]
    bad = [(r["id"], r["status"], r.get("reason") or r.get("tail", "")[-400:]) for r in results
           if r["status"] in ("fail", "timeout")]
    assert not bad, bad


def test_grading_skips_fix_lines_and_knows_placeholder_paths():
    c = load()
    err = ("Traceback (most recent call last):\n  File \"s.py\", line 3\n"
           "truestar.models.config.ModelLoadError: 'path/to/folder' is not a local folder\n"
           "  fix (TS1397): download the checkpoint first. More: `truestar explain TS1397`.\n")
    assert c.last_error_line(err).endswith("is not a local folder")
    code = 'lm = models.from_pretrained("path/to/folder")\n'
    assert c._placeholder_path(c.last_error_line(err), code) == "path/to/folder"
    assert c._placeholder_path(c.last_error_line(err), 'lm = load(name)\n') is None
    assert "No module named 'triton'" in " ".join(c.CUDA_ERRORS)


def test_page_scripts_are_one_item_each():
    c = load()
    pages = [it for it in c.collect() if it["kind"] == "page"]
    assert {it["rel"] for it in pages} >= {"docs/PORTING.md", "docs/tutorials/train.md"}
    assert not [it for it in c.collect() if it["kind"] == "doc" and c.is_page_script(it["rel"])]
    ok = c.run_item({"id": "p", "kind": "page", "rel": "p", "text": "", "code": "x = 1\nassert x == 1\n"})
    bad = c.run_item({"id": "p", "kind": "page", "rel": "p", "text": "", "code": "print(undefined_name)\n"})
    assert ok["status"] == "pass" and bad["status"] == "fail" and "NameError" in bad["reason"]


def test_a_block_that_needs_an_absent_optional_package_is_a_skip_naming_it(monkeypatch):
    """A minimal install (the public CI install job: torch, numpy, sympy, the wheel) has no onnx,
    safetensors or transformers; a docs block stopped only by one of those is a skip that names the
    package and how to get it. Any other missing module, or an optional package that IS installed
    but fails to import, stays a fail."""
    c = load()
    monkeypatch.setitem(c.OPTIONAL_MODULES, "ts_absent_extra_pkg", "pip install ts_absent_extra_pkg")
    monkeypatch.setitem(c.OPTIONAL_MODULES, "json", "pip install json")
    for kind in ("doc", "page"):
        need = c.run_item({"id": "x", "kind": kind, "rel": "x", "text": "", "before": [],
                           "code": "import ts_absent_extra_pkg.sub\n"})
        assert need["status"] == "skip" and need["category"] == "extra", need
        assert "'ts_absent_extra_pkg'" in need["reason"] and "pip install ts_absent_extra_pkg" in need["reason"]
        other = c.run_item({"id": "x", "kind": kind, "rel": "x", "text": "", "before": [],
                            "code": "import ts_not_an_optional_pkg\n"})
        assert other["status"] != "skip", other
        installed = c.run_item({"id": "x", "kind": kind, "rel": "x", "text": "", "before": [],
                                "code": "raise ModuleNotFoundError(\"No module named 'json'\")\n"})
        assert installed["status"] != "skip", installed
