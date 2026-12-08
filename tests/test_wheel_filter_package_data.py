"""The CI wheel inspection (ci.yml "Inspect the wheel") accepts every package data file pyproject ships.

The release job fails on any "unexpected files in wheel"; a package data file the filter does not know
(truestar/selftest/expected.json after the 0.4 merge onto 0.3.1) would stop the tagged release.
"""
import glob
import os
import re
import textwrap

import pytest

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # Python 3.10: the backport, when installed
    tomllib = pytest.importorskip("tomli")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _wheel_filter():
    text = open(os.path.join(ROOT, ".github", "workflows", "ci.yml"), encoding="utf-8").read()
    # the list comprehension from "bad = [" to its closing "]" at the end of a line
    m = re.search(r"^( *)bad = \[.*?\"truestar_repro\" in n[^\n]*\]\n", text, re.S | re.M)
    assert m, "ci.yml lost the wheel filter this test reads"
    code = textwrap.dedent(m.group(0))

    def bad(names):
        scope = {"names": names}
        exec(code, scope)
        return scope["bad"]
    return bad


def _shipped_package_data():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        data = tomllib.load(f)["tool"]["setuptools"]["package-data"]
    out = []
    for pkg, patterns in data.items():
        base = os.path.join(ROOT, "src", *pkg.split("."))
        for pat in patterns:
            for p in glob.glob(os.path.join(base, pat)):
                if os.path.isfile(p):
                    out.append(os.path.relpath(p, os.path.join(ROOT, "src")).replace(os.sep, "/"))
    return sorted(out)


def test_every_package_data_file_passes_the_wheel_filter():
    names = _shipped_package_data()
    assert any(n.startswith("truestar/selftest/") for n in names)
    assert _wheel_filter()(names) == []


def test_the_filter_still_refuses_stray_json():
    assert _wheel_filter()(["truestar/selftest/stray.json", "truestar/kernel/x.json"]) == [
        "truestar/selftest/stray.json", "truestar/kernel/x.json"]
