"""Every TS code that the source names is registered in truestar.codes (r4 review: TS1590 to TS1597
and TS1600 to TS1611 were raised but not registered). The upper end of a reserved range
("TS1600 to TS1619") is a range marker, not a code."""

import os
import re

import pytest

from truestar import codes

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "truestar")
_LIT = re.compile(r"\bTS\d{3,4}\b")
_RANGE_END = re.compile(r"\bTS\d{3,4}\s+to\s+(TS\d{3,4})\b")


def _literals():
    found = {}
    for d, _, files in os.walk(SRC):
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(d, f)
            with open(p, encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    ends = {m.start(1) for m in _RANGE_END.finditer(line)}
                    for m in _LIT.finditer(line):
                        if m.start() not in ends:
                            found.setdefault(m.group(), f"{os.path.relpath(p, SRC)}:{i}")
    return found


def test_every_ts_literal_in_src_is_registered():
    found = _literals()
    assert len(found) > 400  # the scan really reads the package
    missing = {k: v for k, v in sorted(found.items()) if k not in codes.CODES}
    assert not missing, f"TS codes named in src but not in truestar/codes.py: {missing}"


def test_lumen_and_runtime_codes_match_the_registry():
    from truestar.lumen import errors as lerr
    for c in lerr.CODES:
        assert c in codes.CODES and codes.slug(c).startswith("lumen_"), c
    for n in range(1590, 1598):
        assert codes.slug(f"TS{n}").startswith("runtime_")


def test_lumen_error_refuses_an_unknown_code_without_assert():
    from truestar.lumen.errors import LumenError, Unsupported
    with pytest.raises(ValueError, match="unknown Lumen code"):
        LumenError("TS1699", "x")
    e = Unsupported("TS1600", "shape")
    assert e.code == "TS1600" and "[TS1600]" in str(e)


def test_slugs_stay_unique():
    slugs = [v[1] for v in codes.CODES.values()]
    dup = sorted({s for s in slugs if slugs.count(s) > 1})
    assert not dup, dup
