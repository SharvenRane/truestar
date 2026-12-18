"""Which GPU arch each shipped Lumen validation belongs to (src/truestar/lumen/shipped/VALIDATION_ARCHS.json).

A validation is keyed on its PTX text (lumen/gemm.validated), and that text starts with
``.target sm_XX``: a validation recorded on an sm_86 machine is never the one an sm_89 machine looks
up, and the other way round. The files themselves carry no arch (their body is what validated()
writes, and gemm.py is a proof source, so its format stays), so the library builder and the rekey
script keep this record: ``{arch: [key, ...]}``. A build on one arch then replaces only that arch's
validations and keeps every other arch's (2026-12-15: an A10G gate rebuild with ``--clean`` removed
every sm_89 validation of the L40S release library and recorded sm_86 ones in their place).

A validation file listed under no arch is of the format before this record; ``--clean`` removes it
as before, and the rekey check counts it for every arch, so a stale one is still found.
"""

from __future__ import annotations

import json
import os
import re

RECORD = "VALIDATION_ARCHS.json"


def arch_of_sub(lumen_sub: str) -> str:
    """The arch of a Lumen cubin directory name (lumen/gemm._stack_sub: ``ptxas-<version>_<arch>``)."""
    m = re.search(r"_(sm_\d+[a-z]?)$", lumen_sub)
    if not m:
        raise ValueError(f"no arch in the Lumen cubin directory name {lumen_sub!r}")
    return m.group(1)


def read(directory: str) -> dict:
    """{arch: set of keys}; empty when the directory has no record."""
    try:
        with open(os.path.join(directory, RECORD)) as f:
            raw = json.load(f)
    except FileNotFoundError:
        return {}
    return {a: set(keys) for a, keys in raw.items()}


def write(directory: str, record: dict) -> None:
    body = {a: sorted(keys) for a, keys in sorted(record.items()) if keys}
    path = os.path.join(directory, RECORD)
    if not body:
        if os.path.exists(path):
            os.remove(path)
        return
    tmp = path + ".tmp"
    with open(tmp, "w", newline="\n") as f:
        f.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def validation_keys(directory: str) -> list:
    if not os.path.isdir(directory):
        return []
    return sorted(f[2:-5] for f in os.listdir(directory) if f.startswith("v_") and f.endswith(".json"))


def of_other_archs(directory: str, arch: str) -> set:
    """The keys the record lists under any arch but ``arch``."""
    return set().union(*[k for a, k in read(directory).items() if a != arch])
