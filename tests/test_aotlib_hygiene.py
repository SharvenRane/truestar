"""The shipped kernel library holds no build machine paths.

Every file of kernel/aotlib/ (binaries, their metadata, entry records) and lumen/shipped/ goes into
the wheel. A binary built with Triton's line info carries the builder's file paths, and a kernel's
metadata the path of the libdevice it linked; scripts/build_aot_library.py builds with
TRITON_DISABLE_LINE_INFO=1 and aotlib.record keeps each library by file name only. This test fails
on a library built any other way.
"""

from __future__ import annotations

import json
from pathlib import Path

import truestar

PKG = Path(truestar.__file__).parent
DIRS = (PKG / "kernel" / "aotlib", PKG / "lumen" / "shipped")
MARKERS = (b"/home/", b"/tmp/", b"ubuntu")


def test_no_shipped_library_file_names_a_build_path():
    found = []
    n = 0
    for d in DIRS:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            n += 1
            data = p.read_bytes()
            hits = [m.decode() for m in MARKERS if m in data or m in data.lower()]
            if hits:
                found.append(f"{p.relative_to(PKG).as_posix()}: {', '.join(hits)}")
    assert not found, f"{len(found)} of {n} shipped files name a build path, first: {found[:5]}"


def test_record_keeps_library_paths_by_file_name():
    from truestar.kernel import aotlib
    meta = {"name": "k", "extern_libs": [["libdevice", "/" + "home/someone/venv/triton/lib/libdevice.10.bc"]],
            "num_warps": 4}
    out = aotlib.scrub_meta(meta)
    assert out["extern_libs"] == [["libdevice", "libdevice.10.bc"]]
    assert out["num_warps"] == 4 and meta["extern_libs"][0][1].startswith("/home/")    # a copy
    assert "/home/" not in json.dumps(out)
    assert aotlib.scrub_meta({"name": "k"}) == {"name": "k"}


def test_line_info_switch_is_not_part_of_the_key():
    from truestar.kernel import aotlib
    assert "TRITON_DISABLE_LINE_INFO" in aotlib.KEY_IGNORED_ENV
