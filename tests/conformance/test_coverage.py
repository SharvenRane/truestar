"""Every rule of docs/SEMANTICS.md has a conformance test, and every test names a real rule."""

import json
import re

import pytest

import semcoverage as cov


def test_every_rule_has_a_test_and_every_mark_a_rule():
    missing, unknown, dup = cov.check()
    assert not dup, f"rule ids defined twice in SEMANTICS.md: {dup}"
    assert not missing, f"rules without a test: {sorted(missing)}"
    assert not unknown, f"tests name rules SEMANTICS.md does not define: {sorted(unknown)}"
    assert len(cov.doc_rules()) > 0


def test_rule_ids_are_numbered_from_one_without_gaps():
    by_group = {}
    for r in cov.doc_rules():
        group, n = r.rsplit("-", 1)
        by_group.setdefault(group, []).append(int(n))
    bad = {g: ns for g, ns in by_group.items() if sorted(ns) != list(range(1, len(ns) + 1))}
    assert not bad, f"rule numbers with gaps or out of order: {bad}"


def test_the_coverage_table_is_current():
    assert cov.TABLE.read_text(encoding="utf-8") == cov.table(), (
        "docs/SEMANTICS_COVERAGE.md is stale; run python scripts/gen_conformance.py --table")


@pytest.mark.semantics("SEM-GEN-9")
def test_goldens_are_well_formed_and_used():
    """Every golden is a SHA256 recorded by a case id that its test file still names."""
    for stem, cases in cov.golden_cases().items():
        src = (cov.HERE / f"{stem}.py")
        assert src.exists(), f"golden file {stem}.json has no test file"
        text = src.read_text(encoding="utf-8")
        data = json.loads((cov.HERE / "golden" / f"{stem}.json").read_text())
        for case in cases:
            assert re.fullmatch(r"[0-9a-f]{64}", data[case]), (stem, case)
            prefix = case.split("[")[0]
            assert prefix in text or prefix.rsplit("/", 1)[0] in text, f"{stem}: case {case} is not named in the test"


def test_semantics_mentions_resolve_to_rules():
    """A rule id cited anywhere in SEMANTICS.md (cross references) is a defined rule."""
    text = cov.DOC.read_text(encoding="utf-8")
    defined = set(cov.doc_rules(text))
    cited = set(cov.RULE_ANY.findall(text))
    assert cited <= defined, f"cited but not defined: {sorted(cited - defined)}"
