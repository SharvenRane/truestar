"""tools/fill_release_numbers.py: the README, CHANGELOG and release notes placeholders fill from one
ranking, all or nothing, and the filled README passes the README claim checks."""

import copy
import importlib.util
import json
import os
import re
import shutil

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel.split("/")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _load("fill_release_numbers_t", "tools/fill_release_numbers.py")

# Once the release commit fills README.md and CHANGELOG.md, the tests that fill the shipped texts have
# nothing left to fill and skip; the rules (refusals, parsing, all or nothing) are tested either way.
_FILLED = not any(F.remaining([os.path.join(ROOT, "README.md")]).values())
needs_placeholders = pytest.mark.skipif(_FILLED, reason="README.md is already filled (release commit)")

RANKING = {
    "pass": {"date": "2026-12-05", "gpu": "one NVIDIA L40S", "clock_mhz": 1500, "os": "Linux",
             "torch": "2.11.0", "triton": "3.6.0", "cuda": "12.8", "driver": "570.00",
             "commit": "abcdef1234", "results_label": "2026-12-05_abcdef12"},
    "groups": {
        "S1": {"quotable": True, "win": 2, "tie": 4, "loss": 2, "min": 0.80, "max": 1.40, "geomean": 1.02},
        "S2": {"quotable": True, "win": 26, "tie": 26, "loss": 12, "min": 0.50, "max": 2.10},
        "S3": {"quotable": True, "win": 40, "tie": 0, "loss": 0, "min": 1.45, "max": 14.84, "geomean": 3.68},
        "S4": {"quotable": True, "win": 34, "tie": 4, "loss": 2, "geomean": 1.9},
        "S5": {"quotable": True, "win": 7, "tie": 1, "loss": 0, "min": 1.0, "max": 2.0},
        "S6": {"quotable": True, "win": 1, "tie": 0, "loss": 2, "min": 0.49, "max": 1.25},
        "S7": {"quotable": True, "win": 0, "tie": 0, "loss": 4, "min": 0.48, "max": 0.77},
        "S8": {"quotable": False, "reason": "no QUOTABLE file"},
        "A1": {"quotable": True, "win": 4, "tie": 0, "loss": 4, "min": 0.22, "max": 8.17},
        "A2": {"quotable": True, "win": 6, "tie": 7, "loss": 4, "min": 0.36, "max": 2.5},
        "A8": {"quotable": True, "win": 11, "tie": 1, "loss": 0, "min": 1.06, "max": 23.7},
    },
    "fa2": {"win": 0, "tie": 5, "loss": 75},
    "refusals": ["A2: recompute at 50% and 35% of the peak refused (TS420)"],
    "a2_refusals_scored_loss": True,
}


def _tree(tmp_path):
    for name in ("README.md", "CHANGELOG.md"):
        shutil.copyfile(os.path.join(ROOT, name), tmp_path / name)
    notes = tmp_path / "NOTES.md"
    notes.write_bytes(b"Speed: {{TOTAL_WTL}} on {{GPU}}.\r\nWeakest: {{WEAKEST_GROUPS}}\r\n")
    return [str(tmp_path / "README.md"), str(tmp_path / "CHANGELOG.md"), str(notes)]


@needs_placeholders
def test_the_shipped_texts_carry_the_placeholders():
    left = F.remaining([os.path.join(ROOT, "README.md"), os.path.join(ROOT, "CHANGELOG.md")])
    readme = set(left[os.path.join(ROOT, "README.md")])
    for k in F.GROUPS:
        assert {f"{k}_WTL", f"{k}_RANGE"} <= readme, k
    assert {"FA2_WTL", "COMMIT", "RESULTS_LABEL", "REFUSALS", "WEAKEST_GROUPS"} <= readme
    assert {"RELEASE_DATE", "KNOWN_ISSUES_SPEED"} <= set(left[os.path.join(ROOT, "CHANGELOG.md")])


@needs_placeholders
def test_fill_leaves_no_placeholder_and_keeps_line_endings(tmp_path):
    paths = _tree(tmp_path)
    crlf = {p: b"\r\n" in open(p, "rb").read() for p in paths}
    vals = F.values(copy.deepcopy(RANKING), "2026-12-05")
    F.fill_files(paths, vals)
    for p in paths:
        raw = open(p, "rb").read()
        text = raw.decode("utf-8")
        assert not F.TOKEN_RE.search(text), p
        assert (b"\r\n" in raw) == crlf[p]
        if crlf[p]:
            assert b"\n" not in raw.replace(b"\r\n", b"")
    readme = open(paths[0], encoding="utf-8").read()
    assert "| S3 | attention forward and backward | PyTorch deterministic SDPA | 40 / 0 / 0 of 40 rows | 1.45x to 14.84x (geomean 3.68x) |" in readme
    assert "| S8 | mixture of experts, forward and training" in readme and "not measured in this pass" in readme
    assert "wins, ties and losses:\n0 / 5 / 75" in readme.replace("\r\n", "\n")
    assert "results/bench/2026-12-05_abcdef12/" in readme and "commit abcdef12)" in readme
    assert "S7 CPU executor (0 of 4 rows win)" in readme
    ch = open(paths[1], encoding="utf-8").read()
    assert "## 0.3.0 (2026-12-05)" in ch
    assert "- S7 CPU executor: 4 of 4 rows lose to the best baseline, down to 0.48x." in ch
    assert "- S8 mixture of experts: not measured in the official pass" in ch


@needs_placeholders
def test_filled_readme_passes_the_claim_checks(tmp_path):
    rc = _load("readme_claims_t", "tests/test_readme_claims.py")
    paths = _tree(tmp_path)
    F.fill_files(paths, F.values(copy.deepcopy(RANKING), "2026-12-05"))
    folder = tmp_path / "results" / "bench" / "2026-12-05_abcdef12"
    folder.mkdir(parents=True)
    (folder / "INDEX.json").write_text(json.dumps({"files": [{"file": "S3.json", "verdict": "QUOTABLE",
                                                              "reasons": []}]}), encoding="utf-8")
    text = open(paths[0], encoding="utf-8").read()
    rc.check_speed_section(text, str(tmp_path))
    sec = rc._section(text, "## Measured", "## Correctness evidence")
    assert "MoE forward" not in sec or ("refused" in sec and "failed to compile" in sec)
    for gone in ("3599dbcc", "aec312c3", "2392 MHz", "has no kernel on the RTX 5070 Ti"):
        assert gone not in sec, gone


@pytest.mark.parametrize("break_it, match", [
    (lambda d: d["groups"].pop("S4"), "groups missing"),
    (lambda d: d["fa2"].update(win=1), "FA2 shows a win"),
    (lambda d: d.update(a2_refusals_scored_loss=False), "A2 is quotable only"),
    (lambda d: d["groups"]["S1"].update(min=2.0), "above max"),
    (lambda d: d["groups"]["S1"].update(win=0, tie=0, loss=0), "no rows"),
    (lambda d: d["pass"].update(results_label="2026-12-04_abcdef12"), "pass date"),
    (lambda d: d["pass"].pop("commit"), "pass block lacks"),
    (lambda d: d.pop("refusals"), "refusals"),
])
def test_a_bad_ranking_is_refused_and_nothing_is_written(tmp_path, break_it, match):
    paths = _tree(tmp_path)
    before = {p: open(p, "rb").read() for p in paths}
    d = copy.deepcopy(RANKING)
    break_it(d)
    with pytest.raises(F.FillError, match=match):
        F.fill_files(paths, F.values(d, "2026-12-05"))
    assert {p: open(p, "rb").read() for p in paths} == before


def test_an_unknown_placeholder_stops_every_file(tmp_path):
    paths = _tree(tmp_path)
    with open(paths[2], "ab") as f:
        f.write(b"{{NOT_A_VALUE}}\r\n")
    before = {p: open(p, "rb").read() for p in paths}
    with pytest.raises(F.FillError, match="NOT_A_VALUE"):
        F.fill_files(paths, F.values(copy.deepcopy(RANKING), "2026-12-05"))
    assert {p: open(p, "rb").read() for p in paths} == before


def test_ranking_markdown_rows_parse():
    md = "\n".join([
        "| S1 | LLM training step | 6 | 4.3 | **3.0** | 1 quotable file: llama 0.920x LOSS | 0W/0T/1L |",
        "| S3 | attention fwd+bwd | 4 | 2.9 | **3.0** | bf16 20/20 WIN vs det, geomean 3.68x, range 1.45x to 14.81x. fp16 1.46x to 14.84x | 40W/0T/0L (vs det) |",
        "| S4 | decode / serve | 6 | 4.0 | **EXCLUDED** | 0 quotable files. | (none) |",
        "| A8 | data / IO | 3 | 2.7 | **2.7** | 1 file. 11W 1T 0L (1.06x to 23.7x vs torch DataLoader). |",
    ])
    g = F.parse_ranking_md(md)
    assert g["S1"] == {"quotable": True, "win": 0, "tie": 0, "loss": 1}
    assert g["S3"]["win"] == 40 and g["S3"]["min"] == 1.45 and g["S3"]["max"] == 14.84 and g["S3"]["geomean"] == 3.68
    assert g["S4"]["quotable"] is False
    assert (g["A8"]["win"], g["A8"]["tie"], g["A8"]["loss"]) == (11, 1, 0) and g["A8"]["max"] == 23.7


@needs_placeholders
def test_cli_check_and_fill(tmp_path, capsys):
    paths = _tree(tmp_path)
    rk = tmp_path / "ranking.json"
    rk.write_text(json.dumps(RANKING), encoding="utf-8")
    assert F.main(["--root", str(tmp_path), "--notes", paths[2], "--check"]) == 1
    assert F.main(["--root", str(tmp_path), "--notes", paths[2], "--ranking", str(rk), "--check"]) == 0
    assert all(F.TOKEN_RE.search(open(p, encoding="utf-8").read()) for p in paths[:2])
    assert F.main(["--root", str(tmp_path), "--notes", paths[2], "--ranking", str(rk),
                   "--release-date", "2026-12-05"]) == 0
    assert F.main(["--root", str(tmp_path), "--notes", paths[2], "--check"]) == 0
    assert "Speed: 131 / 43 / 30 of 204 rows on one NVIDIA L40S." in open(paths[2], encoding="utf-8").read()
