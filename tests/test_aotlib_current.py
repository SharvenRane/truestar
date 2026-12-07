"""The shipped ahead of time library is current for this tree (scripts/build_aot_library.py --check).

The library's keys cover the generated kernel sources, the fixed kernel modules and the Lumen
validator sources, so a merge that changes any of them turns entries into misses: still correct
(they compile and validate as before), but the cold first result loses what the library bought. At
integ033 the A1 workloads missed 62 Triton binaries and rebuilt 114 Lumen validations, and
resnet18's cold first result went from 3.6 s back to 8.9 s on 8 CPUs (2026-12-06). This test runs
the A1 workloads as a user would and fails while anything misses: rebuild the library with
``PYTHONPATH=src python scripts/build_aot_library.py --clean`` (on the L40S, sm_89)."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sm89():
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _sm89(), reason="the shipped library is built for sm_89 (L40S)")
def test_the_a1_workloads_build_nothing_the_library_ships():
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_aot_library.py"), "--check", "--a1"],
                       env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
