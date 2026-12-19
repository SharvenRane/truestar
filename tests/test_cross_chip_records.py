"""The same vendor records of docs/CROSS_CHIP.md ("A10G, L4 and L40S at one commit") say what the page says.

The page's table gives, per case and dtype, how many of the four batch rows gave the same output hashes on all
three GPUs for each arm. This file recomputes every count from the committed fingerprints
(docs/cross_chip/fp05_*.json) and checks the table cell by cell, so a claim the files do not carry fails in CI. It
also checks the conditions the page states (one commit, clean tree, fresh caches, the toolchain) and that the
three hash runs of tests/test_xnvidia_default.py (xnvidia_default_*_run.json) agree with the committed pin.
CPU only: it reads files."""

import json
import os
import re

from truestar.fingerprint.compare import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "docs", "cross_chip")
GPUS = {"a10g": ("NVIDIA A10G", "8.6"), "l4": ("NVIDIA L4", "8.9"), "l40s": ("NVIDIA L40S", "8.9")}
ARMS = ("truestar_det", "truestar_default", "eager", "inductor")
HEADING = "## Same vendor records at one commit: A10G, L4, L40S"


def _files():
    return {t: load(os.path.join(D, f"fp05_{t}.json")) for t in GPUS}


def _hashes(doc):
    out = {}
    for g in doc["groups"]:
        for r in g["rows"]:
            out[(g["case"], g["dtype"], g["arm"], r["batch"])] = tuple(r["outputs"]) if r.get("outputs") else None
    return out


def _doc_table():
    with open(os.path.join(ROOT, "docs", "CROSS_CHIP.md"), encoding="utf-8") as f:
        text = f.read()
    assert HEADING in text, "the section is gone from docs/CROSS_CHIP.md"
    sec = text.split(HEADING, 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in sec.splitlines():
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[1] in ("float32", "tf32", "float16", "bfloat16"):
            rows[(cells[0], cells[1])] = [int(re.fullmatch(r"(\d) of 4", c).group(1)) for c in cells[2:]]
    return rows


def test_the_three_files_are_one_commit_one_toolchain_fresh_caches():
    files = _files()
    commits = {f["env"]["git"]["commit"] for f in files.values()}
    assert len(commits) == 1 and next(iter(commits)).startswith("76189fc8")
    for t, f in files.items():
        e = f["env"]
        assert (e["gpu"], e["capability"]) == GPUS[t], t
        assert e["git"]["dirty"] is False and f["fresh_cache"] is True, t
        assert (e["torch"], e["triton"], e["cuda_runtime"], e["driver"]) == ("2.11.0+cu128", "3.7.1", "12.8", "620.70.06"), t
        assert f["issues"] == [], t
        assert all(f["data"][c]["golden_match"] for c in ("mlp", "transformer", "resnet18", "llama_step")), t
        for g in f["groups"]:
            assert g.get("error") is None, (t, g["case"], g["dtype"], g["arm"])
            if g["arm"] == "truestar_det":
                assert all(r["run_to_run_equal"] for r in g["rows"]), (t, g["case"], g["dtype"])


def test_the_doc_table_counts_are_the_files_counts():
    """Every cell of the page's table: rows of 4 whose output hashes are equal on all three GPUs."""
    table = _doc_table()
    assert len(table) == 16, sorted(table)
    h = {t: _hashes(f) for t, f in _files().items()}
    for (case, dtype), counts in table.items():
        for arm, claimed in zip(ARMS, counts):
            got = 0
            for b in (1, 7, 64, 256):
                v = [h[t].get((case, dtype, arm, b)) for t in GPUS]
                got += v[0] is not None and v[0] == v[1] == v[2]
            assert got == claimed, f"{case} {dtype} {arm}: the page says {claimed} of 4, the files give {got}"
    # the page's claim column: every deterministic row equal on all three
    assert all(c[0] == 4 for c in table.values())


def test_the_hash_runs_agree_with_the_committed_pin():
    """Five cases equal the pin made on sm_120 and sm_75; float32 attention equals its own sm_86 / sm_89 hash."""
    with open(os.path.join(D, "xnvidia_default.json"), encoding="utf-8") as f:
        pin = json.load(f)
    for t, (gpu, cc) in GPUS.items():
        with open(os.path.join(D, f"xnvidia_default_{t}_run.json"), encoding="utf-8") as f:
            run = json.load(f)
        assert run["gpu"] == gpu and run["codegen"] == "27", t
        for name, w in pin["cases"].items():
            g = run["cases"][name]
            assert g["inputs"] == w["inputs"] and g["run_to_run"] and "error" not in g, (t, name)
            other = w.get("other_bits_on_cc", {}).get(cc)
            assert g["sha"] == (other["sha"] if other else w["sha"]), (t, name)
            if name != "attention_d64_float32":
                assert other is None and g["sha"] == w["sha"], (t, name)
    att = pin["cases"]["attention_d64_float32"]
    assert att["sha"] == "eb60507a4b2c536c" and att["other_bits_on_cc"]["8.6"]["sha"] != att["sha"]


def test_the_h100_same_bits_records_equal_the_sm_120_records():
    """The H100 session of 2026-12-10 (sm_90, Triton 3.9.0, every Truestar dot on mma.sync): the same bits
    mode of scripts/xvendor_bits.py gave the RTX 5060's (sm_120) hash for every case, run to run equal, and
    every case of the H100 file is one of the committed cases (docs/CROSS_CHIP.md, H100)."""
    for h100, ref in (("xvendor_h100_06.json", "xvendor_rtx5060.json"),
                      ("xvendor_causal32_h100_06.json", "xvendor_causal32_rtx5060.json")):
        with open(os.path.join(D, h100), encoding="utf-8") as f:
            got = json.load(f)
        with open(os.path.join(D, ref), encoding="utf-8") as f:
            want = json.load(f)["cases"]
        assert got["gpu"] == "NVIDIA H100 80GB HBM3" and got["triton"] == "3.9.0" and not got["hip"], h100
        assert set(got["cases"]) == set(want), h100
        for name, g in got["cases"].items():
            s = g["same_bits"]
            assert g["inputs"] == want[name]["inputs"] and s["run_to_run"], (h100, name)
            assert s["sha"] == want[name]["same_bits"]["sha"], (h100, name)


# --------------------------------------------- the torch 2.15 records (2026-12-10, fp06_*.json)

GPUS06 = dict(GPUS, h100=("NVIDIA H100 80GB HBM3", "9.0"))
HEADING06 = "## Same vendor records at one commit on torch 2.15: A10G, L4, L40S, H100"


def _files06():
    return {t: load(os.path.join(D, f"fp06_{t}.json")) for t in GPUS06}


def test_the_torch_2_15_files_are_one_tree_one_toolchain_fresh_caches():
    for t, f in _files06().items():
        e = f["env"]
        assert e["git"]["commit"].startswith("45388195") and e["git"]["dirty"] is False, t
        assert (e["gpu"], e["capability"]) == GPUS06[t] and f["fresh_cache"] is True, t
        assert (e["torch"], e["triton"], e["cuda_runtime"], e["driver"]) == ("2.15.0+cu132", "3.9.0", "13.2", "620.70.06"), t
        assert f["issues"] == [], t
        assert all(f["data"][c]["golden_match"] for c in ("mlp", "transformer", "resnet18", "llama_step")), t
        for g in f["groups"]:
            assert g.get("error") is None, (t, g["case"], g["dtype"], g["arm"])
            assert all(r["run_to_run_equal"] for r in g["rows"]), (t, g["case"], g["dtype"], g["arm"])


def test_the_torch_2_15_doc_table_counts_are_the_files_counts():
    """Every cell of the torch 2.15 table: rows of 4 equal on the A10G, the L4 and the L40S. Every Truestar
    row is (both arms), and the H100 (another architecture) equals them in 12 of the 67 deterministic rows,
    as the page says."""
    with open(os.path.join(ROOT, "docs", "CROSS_CHIP.md"), encoding="utf-8") as f:
        text = f.read()
    assert HEADING06 in text, "the section is gone from docs/CROSS_CHIP.md"
    sec = text.split(HEADING06, 1)[1].split("\n## ", 1)[0]
    table = {}
    for line in sec.splitlines():
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[1] in ("float32", "tf32", "float16", "bfloat16"):
            table[(cells[0], cells[1])] = [int(re.fullmatch(r"(\d) of 4", c).group(1)) for c in cells[2:]]
    assert len(table) == 16, sorted(table)
    h = {t: _hashes(f) for t, f in _files06().items()}
    three = ("a10g", "l4", "l40s")
    for (case, dtype), counts in table.items():
        for arm, claimed in zip(ARMS, counts):
            got = 0
            for b in (1, 7, 64, 256):
                v = [h[t].get((case, dtype, arm, b)) for t in three]
                got += v[0] is not None and v[0] == v[1] == v[2]
            assert got == claimed, f"{case} {dtype} {arm}: the page says {claimed} of 4, the files give {got}"
    assert all(c[0] == 4 and c[1] == 4 for c in table.values())
    det = [k for k in h["a10g"] if k[2] == "truestar_det"]
    assert len(det) == 67 and all(h[t][k] == h["a10g"][k] for t in three for k in det)
    assert sum(h["h100"][k] == h["a10g"][k] for k in det) == 12, "the page says 12 of 67 on the H100"
