"""The 217 common torch functions (truestar.testing_functions): each imports and matches PyTorch in
float64, or is refused on purpose with the reason below. scripts/function_coverage.py prints the
same count; docs/MODEL_COVERAGE.md has the table."""

import pytest

from truestar.testing_functions import FUNCTIONS, check

# refused on purpose: the reason, and a part of the refusal message that names it
REFUSED = {}     # nonzero and masked_select import as a chain of programs since 2026-11-29 (ir/split_import.py)


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_function_imports_and_matches_torch_float64(name):
    r = check(name)
    if name in REFUSED:
        assert r["stage"] == "refused", r
        assert REFUSED[name][1] in r["msg"], r
        return
    assert r["stage"] == "pass", r


def test_the_list_is_the_217():
    assert len(FUNCTIONS) == 217
