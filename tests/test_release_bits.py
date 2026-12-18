"""scripts/release_bits.py and docs/BITS_SCOPE.md: release to release output hashes, and the table of
what keeps Truestar's output bits identical (every "identical" cell points at a test or a file)."""

import copy
import importlib.util
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    spec = importlib.util.spec_from_file_location("release_bits", os.path.join(ROOT, "scripts", "release_bits.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = _load()

CHANGELOG = """# Changelog

## Unreleased

### Release bits

- `mlp_gelu`, `softmax_head`: the exp sequence changed
- `conv_pool`: weight layout

## 0.3.1

### Release bits

- `*`: every case moved once

## 0.3.0

### Release bits

- `layernorm_tanh`: before 0.3.0, so never counted against 0.3.0

### Fixed

- `causal_attention`: a fix line outside the release bits heading
"""


def _env(os_name="Linux", machine="x86_64"):
    return {"os": os_name, "machine": machine, "python": "3.12.0", "torch": "2.11.0"}


def _doc(*entries):
    return {"schema": 1, "corpus_version": rb.CORPUS_VERSION, "entries": list(entries)}


def _entry(label, kind, hashes, env=None):
    return {"label": label, "kind": kind, "source": "test", "runs": [{"env": env or _env(), "hashes": hashes}]}


def _current(hashes, env=None):
    return {"corpus_version": rb.CORPUS_VERSION, "env": env or _env(), "hashes": hashes, "errors": {}}


def test_draws_are_exact_and_the_same_every_call():
    import torch
    a, b = rb.draw(5, (3, 7), -2), rb.draw(5, (3, 7), -2)
    assert a.dtype == torch.float32 and torch.equal(a, b)
    assert float(a.abs().max()) <= 0.25
    # exact: k / 2**22 - 1 times a power of two, so scaling back gives integers
    k = (a.double() * 4.0 + 1.0) * 2 ** 22
    assert torch.equal(k, k.round())
    assert not torch.equal(a, rb.draw(6, (3, 7), -2))


def test_digest_sees_one_bit_dtype_and_shape():
    import torch
    x = torch.arange(6, dtype=torch.float32)
    y = x.clone()
    y.view(torch.int32)[3] ^= 1
    assert rb.digest([x]) == rb.digest([x.clone()])
    assert rb.digest([x]) != rb.digest([y])
    assert rb.digest([x]) != rb.digest([x.reshape(2, 3)])
    assert rb.digest([x]) != rb.digest([x.double()])


def test_declarations_are_read_per_section_from_the_release_bits_heading_only():
    d = rb.declarations(CHANGELOG)
    assert [s for s, _ in d] == ["Unreleased", "0.3.1", "0.3.0"]
    assert d[0][1] == {"mlp_gelu": "the exp sequence changed", "softmax_head": "the exp sequence changed",
                       "conv_pool": "weight layout"}
    assert d[1][1] == {"*": "every case moved once"}
    assert "causal_attention" not in d[2][1]
    since_030 = rb.declared_since(d, "0.3.0")
    assert set(since_030) == {"mlp_gelu", "softmax_head", "conv_pool", "*"}
    assert set(rb.declared_since(d, "0.3.1")) == {"mlp_gelu", "softmax_head", "conv_pool"}


def test_compare_match_declared_undeclared_and_tree_entries():
    doc = _doc(_entry("0.3.0", "release", {"mlp_gelu": "a", "causal_attention": "b", "conv_pool": "c"}),
               _entry("tree-x", "tree", {"mlp_gelu": "zz", "causal_attention": "b"}))
    changelog = "## Unreleased\n\n### Release bits\n\n- `mlp_gelu`: exp changed\n\n## 0.3.0\n"
    res = rb.compare(_current({"mlp_gelu": "A", "causal_attention": "b", "conv_pool": "C"}), doc, changelog)
    cells = {r["case"]: r["cells"] for r in res["rows"]}
    assert cells["causal_attention"]["0.3.0"]["state"] == "match"
    assert cells["mlp_gelu"]["0.3.0"] == {"state": "differs", "recorded": "a", "reason": "Unreleased: exp changed"}
    assert cells["conv_pool"]["0.3.0"]["state"] == "differs" and cells["conv_pool"]["0.3.0"]["reason"] is None
    assert res["undeclared"] == [("conv_pool", "0.3.0")]
    # a tree snapshot is reported, never judged
    assert cells["mlp_gelu"]["tree-x"]["state"] == "differs"
    assert cells["conv_pool"]["tree-x"]["state"] == "no record here"
    text = rb.table(res)
    assert "differs (UNDECLARED)" in text and "differs (Unreleased: exp changed)" in text
    assert "differs (not a release)" in text


def test_another_platform_is_never_judged():
    doc = _doc(_entry("0.3.0", "release", {"mlp_gelu": "a"}, env=_env("Windows", "AMD64")))
    res = rb.compare(_current({"mlp_gelu": "b"}, env=_env("Linux", "x86_64")), doc, "")
    assert res["rows"][0]["cells"]["0.3.0"] == {"state": "no record here"}
    assert res["undeclared"] == []


def test_main_exit_codes(tmp_path):
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps(_doc(_entry("0.3.0", "release", {"mlp_gelu": "a"}))))
    cur = tmp_path / "cur.json"
    cur.write_text(json.dumps(_current({"mlp_gelu": "a"})))
    log = tmp_path / "CHANGELOG.md"
    log.write_text("## 0.3.0\n")
    args = ["check", "--file", str(rec), "--from-json", str(cur), "--changelog", str(log)]
    assert rb.main(args) == 0
    cur.write_text(json.dumps(_current({"mlp_gelu": "b"})))
    assert rb.main(args) == 1
    log.write_text("## Unreleased\n\n### Release bits\n\n- `mlp_gelu`: declared\n\n## 0.3.0\n")
    summary = tmp_path / "summary.md"
    assert rb.main(args + ["--summary", str(summary)]) == 0
    assert "differs (Unreleased: declared)" in summary.read_text()


def test_record_adds_runs_per_platform_and_replaces_the_same_platform(tmp_path):
    doc = _doc()
    rb.add_run(doc, "0.3.0", "release", "public main", _current({"mlp_gelu": "a"}))
    rb.add_run(doc, "0.3.0", "release", "public main", _current({"mlp_gelu": "a"}, env=_env("Windows", "AMD64")))
    rb.add_run(doc, "0.3.0", "release", "public main", _current({"mlp_gelu": "b"}))
    (e,) = doc["entries"]
    assert len(e["runs"]) == 2
    assert {rb.platform_key(r["env"]): r["hashes"]["mlp_gelu"] for r in e["runs"]} == {
        "linux-x86_64": "b", "windows-amd64": "a"}
    bad = _current({"mlp_gelu": "a"})
    bad["corpus_version"] = rb.CORPUS_VERSION + 1
    with pytest.raises(ValueError):
        rb.add_run(doc, "0.3.0", "release", "x", bad)
    p = tmp_path / "r.json"
    rb.save_recorded(doc, str(p))
    assert rb.load_recorded(str(p)) == doc


def test_the_recorded_file_holds_0_3_0_and_the_tree_with_every_cpu_case():
    doc = rb.load_recorded()
    assert doc["corpus_version"] == rb.CORPUS_VERSION
    labels = {e["label"]: e for e in doc["entries"]}
    assert labels["0.3.0"]["kind"] == "release" and "67a81ba" in labels["0.3.0"]["source"]
    cpu = {c[0] for c in rb.cases_of("cpu")}
    for e in doc["entries"]:
        for r in e["runs"]:
            assert set(r["hashes"]) | set(r.get("errors", {})) >= cpu, (e["label"], rb.platform_key(r["env"]))


def test_the_recorded_file_holds_0_5_0_and_the_0_6_tree_on_linux():
    """05-08: the 0.5.0 release and the 0.6 tree are recorded, and their CPU set keeps 0.4.0's bits."""
    doc = rb.load_recorded()
    labels = {e["label"]: e for e in doc["entries"]}
    assert labels["0.5.0"]["kind"] == "release" and "c826d827" in labels["0.5.0"]["source"]
    assert "59a1238e4" in labels["tree"]["source"]
    linux = {lab: [r for r in labels[lab]["runs"] if r["env"]["os"] == "Linux"] for lab in ("0.4.0", "0.5.0", "tree")}
    assert all(linux.values()), linux.keys()
    assert linux["0.5.0"][-1]["hashes"] == linux["0.4.0"][-1]["hashes"] == linux["tree"][-1]["hashes"]
    assert [r["env"]["os"] for r in labels["tree"]["runs"]] == ["Linux"]


def test_every_cpu_difference_from_a_recorded_release_is_declared():
    """The recorded runs against each other, through the CHANGELOG of this tree (no corpus run)."""
    doc = rb.load_recorded()
    with open(rb.CHANGELOG, encoding="utf-8") as f:
        text = f.read()
    tree = [e for e in doc["entries"] if e["kind"] == "tree"]
    assert tree, "no tree snapshot recorded"
    for run in tree[-1]["runs"]:
        res = rb.compare(_current(run["hashes"], env=run["env"]), doc, text)
        assert res["undeclared"] == [], res["undeclared"]


@pytest.mark.parametrize("case", ["mlp_gelu", "softmax_head"])
def test_two_corpus_cases_match_this_trees_record_on_this_platform(case, monkeypatch, tmp_path):
    """Runs two small cases for real; skipped where no run of this platform is recorded."""
    pytest.importorskip("numba")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    doc = rb.load_recorded()
    key = rb.platform_key(rb.environment())
    tree = [e for e in doc["entries"] if e["kind"] == "tree"][-1]
    runs = [r for r in tree["runs"] if rb.platform_key(r["env"]) == key]
    if not runs:
        pytest.skip(f"no recorded run for {key}")
    got = rb.run_case(next(c for c in rb.CASES if c[0] == case))
    assert got["repeat_equal"]
    assert got["hash"] == runs[-1]["hashes"][case]


# ----------------------------------------------------------------------------- docs/BITS_SCOPE.md

_LINK = re.compile(r"\]\(([^)#]+)(?:#[^)]*)?\)")


def _scope_rows():
    with open(os.path.join(ROOT, "docs", "BITS_SCOPE.md"), encoding="utf-8") as f:
        text = f.read()
    start = text.index("<!-- scope table -->")
    end = text.index("<!-- end scope table -->")
    rows = [l for l in text[start:end].splitlines() if l.startswith("|") and not l.startswith("|---")]
    return rows[1:]


def test_every_identical_cell_points_at_a_file_that_exists():
    rows = _scope_rows()
    assert len(rows) >= 12
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        for cell in cells[1:]:
            if cell.lower().startswith("identical"):
                links = _LINK.findall(cell)
                assert links, f"identical without a source: {cell}"
                for link in links:
                    path = os.path.normpath(os.path.join(ROOT, "docs", link))
                    assert os.path.exists(path), (link, cell)


def test_the_release_row_makes_no_promise():
    rows = [r for r in _scope_rows() if "release to release" in r.lower()]
    assert len(rows) == 1
    cells = [c.strip().lower() for c in rows[0].strip("|").split("|")][1:]
    assert len(cells) == 3 and all(c.startswith("no promise") for c in cells), cells
