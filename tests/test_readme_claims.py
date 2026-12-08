"""README claims stay inside what was measured (backlog items 12 and 13, ADVERSARIAL_REVIEW 1 and 2).

* The speed section is either backed by a published pass under docs/BENCHMARKING.md (a
  results/bench/<label>/INDEX.json whose every file is QUOTABLE) or says PROVISIONAL with the
  commit and date it came from.
* Numbers the review showed do not hold (and the retired 2026-11-24 table) are not quoted as current.
* "The same answer on every chip" is never stated as a claim, and a cross chip statement names the
  GPUs, dtype and versions it rests on.

Each assertion fails on the README of 0.2.1 (tagline, retired table), which is how it was checked.
"""

import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _readme():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        return f.read()


def _section(text, title, nxt):
    a = text.index(title)
    b = text.index(nxt, a)
    return text[a:b]


# a local absolute path (any drive letter path, /home/, /srv/, /Users/): scripts/benchspec.py
# LOCAL_PATH_RE, which publish() redacts; repeated here so this test needs nothing outside tests/
_LOCAL_PATH = re.compile(r"(?<![A-Za-z0-9/])[A-Za-z]:[\\/]|(?<![A-Za-z0-9_.-])/(?:home|srv|Users)/")
# R21-M14: the public author's first name and this machine's login never ship in a bench folder
_GENERIC = {"root", "ubuntu", "runner", "user", "admin", "administrator", "ec2-user", "debian"}


def _private_names():
    import getpass
    names = {"Sharven"}
    try:
        names.add(getpass.getuser())
    except Exception:
        pass
    return [n for n in names if len(n) >= 3 and n.lower() not in _GENERIC]


def check_speed_section(text, root):
    """The Measured section's rows against the folders they cite under <root>/results/bench/. A
    quotable folder ships its INDEX.json (scripts/benchspec.py --publish writes it) with every file
    QUOTABLE, in the public tree as in the repo; no file of a cited folder holds a local path."""
    sec = _section(text, "## Measured", "## Correctness evidence")
    labels = set(re.findall(r"results/bench/([0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9a-f]{7,40}(?:_provisional)?)/", sec))
    quotable = [lab for lab in labels if not lab.endswith("_provisional")]
    for lab in quotable:
        p = os.path.join(root, "results", "bench", lab, "INDEX.json")
        assert os.path.exists(p), (
            f"README quotes results/bench/{lab}/ but that folder has no INDEX.json: publish the pass with "
            f"`python scripts/benchspec.py --publish {lab} <files>` and commit the whole folder (it ships "
            "in the public tree), or label the rows PROVISIONAL")
        with open(p, encoding="utf-8") as f:
            idx = json.load(f)
        assert idx["files"], lab
        assert all(f["verdict"] == "QUOTABLE" for f in idx["files"]), \
            (lab, [(f["file"], f["reasons"]) for f in idx["files"] if f["verdict"] != "QUOTABLE"])
    if not quotable:
        assert "PROVISIONAL" in sec
        assert re.search(r"commit [0-9a-f]{7,40}", sec) and re.search(r"20\d\d-\d\d-\d\d", sec)
        # review 03 M7: the provisional rows link the pass they come from
        provisional = [lab for lab in labels if lab.endswith("_provisional")]
        assert provisional, "PROVISIONAL rows must link their source folder under results/bench/"
        for lab in provisional:
            with open(os.path.join(root, "results", "bench", lab, "README.md"), encoding="utf-8") as f:
                assert "PROVISIONAL" in f.read()
    for lab in labels:
        d = os.path.join(root, "results", "bench", lab)
        # a supplement published inside a pass folder (benchspec --publish <pass>/<sub>) ships too, so
        # every file below the folder is read, and a supplement's INDEX.json must be all QUOTABLE as well
        names = sorted(os.path.relpath(os.path.join(w, f), d).replace(os.sep, "/")
                       for w, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else []
        for name in names:
            if name.endswith("/INDEX.json") and not lab.endswith("_provisional"):
                with open(os.path.join(d, name), encoding="utf-8") as f:
                    sub = json.load(f)
                assert sub["files"] and all(x["verdict"] == "QUOTABLE" for x in sub["files"]), (lab, name)
            with open(os.path.join(d, name), encoding="utf-8", errors="replace") as f:
                body = f.read()
            m = _LOCAL_PATH.search(body)
            assert m is None, f"results/bench/{lab}/{name} holds a local path ({m.group(0)!r})"
            hit = [n for n in _private_names() if re.search(r"(?i)(?<![A-Za-z0-9])" + re.escape(n), body)]
            assert not hit, f"results/bench/{lab}/{name} holds a private name"
    assert "docs/BENCHMARKING.md" in sec


def test_speed_section_is_published_or_labelled_provisional():
    check_speed_section(_readme(), ROOT)


_FIXTURE_README = ("## Measured\n\nSpeed numbers follow [docs/BENCHMARKING.md](docs/BENCHMARKING.md). Rows: "
                   "[results/bench/2026-12-04_abcdef12/](results/bench/2026-12-04_abcdef12/INDEX.md)\n\n"
                   "## Correctness evidence\n")


def _publish_fixture(tmp_path, row):
    """A pass published the way the bench runner does it: scripts/benchspec.py publish()."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("benchspec_fixture", os.path.join(ROOT, "scripts", "benchspec.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    src = tmp_path / "out"
    src.mkdir()
    (src / "row.json").write_text(json.dumps(row), encoding="utf-8")
    B.publish("2026-12-04_abcdef12", [str(src / "row.json")], root=str(tmp_path / "results" / "bench"))
    return B


def test_a_quoted_pass_needs_its_index_in_the_tree(tmp_path):
    """public CI repro (AWS run 2): the README quoted a folder whose INDEX.json was never committed,
    so the public tree failed with a bare FileNotFoundError. The test now names the fix."""
    import pytest
    (tmp_path / "results" / "bench" / "2026-12-04_abcdef12").mkdir(parents=True)
    with pytest.raises(AssertionError, match="has no INDEX.json"):
        check_speed_section(_FIXTURE_README, str(tmp_path))


def test_a_published_pass_ships_without_local_paths(tmp_path):
    """publish() writes the folder the public tree ships: a TRUESTAR_ switch or log line that names a
    local path is redacted whole (spaces included, R21-M14; the numbers are untouched) and the
    verdicts read from INDEX.json."""
    import pytest
    bs = chr(92) * 2                                    # one backslash as JSON writes it
    spaced = "C:" + bs + "Use" + "rs" + bs + "First Last" + bs + "cache dir" + bs + "k.py"
    row = {"rows": [{"median_ms": 1.5}],
           "env": {"spaced": json.loads('"' + spaced + '"'), "drive": "E:/cache",
                   "fwd": "D:/some folder/run 1/out.json", "srv": "/s" + "rv/app/x y/z",
                   "home": "/ho" + "me/a/b c", "ok": "https://example.org/a:/b"}}
    B = _publish_fixture(tmp_path, row)
    folder = tmp_path / "results" / "bench" / "2026-12-04_abcdef12"
    text = (folder / "row.json").read_text(encoding="utf-8")
    pub = json.loads(text)
    assert pub["rows"] == row["rows"]
    assert pub["env"] == {"spaced": B.LOCAL_PATH, "drive": B.LOCAL_PATH, "fwd": B.LOCAL_PATH,
                          "srv": B.LOCAL_PATH, "home": B.LOCAL_PATH, "ok": "https://example.org/a:/b"}
    assert "First" not in text and "Last" not in text and "folder" not in text
    idx = json.loads((folder / "INDEX.json").read_text(encoding="utf-8"))
    assert idx["files"][0]["redacted"] == 5
    # this fixture row has no benchspec record, so it is PROVISIONAL: the quoted README must fail on it
    with pytest.raises(AssertionError, match="row.json"):
        check_speed_section(_FIXTURE_README, str(tmp_path))
    # a local path written into the folder after publish is caught too
    (folder / "INDEX.md").write_text("see " + "E:" + "/cache/x\n", encoding="utf-8")
    idx["files"][0]["verdict"] = "QUOTABLE"
    (folder / "INDEX.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(AssertionError, match="holds a local path"):
        check_speed_section(_FIXTURE_README, str(tmp_path))
    (folder / "INDEX.md").write_text("by Sharven\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="holds a private name"):
        check_speed_section(_FIXTURE_README, str(tmp_path))
    (folder / "INDEX.md").write_text("clean\n", encoding="utf-8")
    check_speed_section(_FIXTURE_README, str(tmp_path))


@pytest.mark.parametrize("field", ["owner", "login"])
def test_publish_refuses_a_private_name_and_writes_nothing(tmp_path, monkeypatch, field):
    """R21-M14: the public author's first name or this machine's login outside a path (a note, a
    switch value) refuses the whole publish before any file is written."""
    import getpass
    monkeypatch.setattr(getpass, "getuser", lambda: "qzlogin")
    value = "run by Sharven" if field == "owner" else "QZLogin's box"
    with pytest.raises(ValueError, match="private name"):
        _publish_fixture(tmp_path, {"rows": [{"median_ms": 1.0}], "note": value})
    assert not (tmp_path / "results" / "bench" / "2026-12-04_abcdef12").exists()


def test_retired_numbers_are_not_quoted_as_current():
    sec = _section(_readme(), "## Measured", "## Correctness evidence")
    # the 2026-11-24 table: resnet18 1.26x, attention 1.17x, matmul tie 0.99x as a current row,
    # and the review's flagged ratios (Flex 2.14x, graphs 3.2x, warm start 0.15 s)
    for gone in ("1.26x", "**1.17x**", "5.62 ms", "0.379 ms", "2.14x", "3.2x", "0.15 s"):
        assert gone not in sec, gone


def test_no_every_chip_claim():
    text = _readme()
    for m in re.finditer(r"same answer[^.]*every chip", text, flags=re.I):
        around = text[max(0, m.start() - 10): m.end() + 40]
        assert "goal, not the claim" in around, around
    head = text[:text.index("## Install")]
    assert "every chip:" not in head.lower()


def test_a_win_row_comes_with_its_pass_s_refusals():
    """review 03 M7: a MoE win quoted from a pass that also refused and failed rows of the same
    workload shows those rows next to it."""
    sec = _section(_readme(), "## Measured", "## Correctness evidence")
    if "MoE forward" in sec:
        assert "refused" in sec and "failed to compile" in sec


def test_cross_chip_evidence_names_what_it_rests_on():
    ev = _section(_readme(), "## Correctness evidence", "## Limits")
    for must in ("float32", "deterministic=True", "PyTorch 2.11", "Triton 3.7.1", "Not run"):
        assert must in ev, must
    assert "every NVIDIA generation" not in _readme()


def test_differential_attention_is_not_called_inexpressible_in_one_flex_call():
    """ADVERSARIAL_REVIEW 1.2: FlexAttention runs differential attention as one call over 2H heads plus a
    combine; the kernel docs may say Truestar fuses the combine, not that Flex cannot do it in one call."""
    with open(os.path.join(ROOT, "docs", "KERNEL_IR.md"), encoding="utf-8") as f:
        text = " ".join(f.read().split())
    assert "cannot express it in one call" not in text
    assert "one call over 2H heads" in text
