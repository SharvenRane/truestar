"""scripts/bench_cpu.py run as pytest items, one per case, for machines reached only through a test
runner (the OVH box). One case per call keeps every job short:
    tools/ovh_test.sh <branch> -n 0 -s --timeout 3000 scripts/bench_cpu_pytest.py -k mlp_fwd
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("case", ["mlp_fwd", "mlp_train", "decode", "resnet18"])
def test_bench_cpu(tmp_path, case):
    os.environ["TRUESTAR_CACHE_DIR"] = str(tmp_path / "kernels")   # cold: the compile column is a first compile
    import bench_cpu
    bench_cpu.main(["--ab", "--rounds", "21", "--reps", "2", "--cases", case])
    bench_cpu.main(["--ab", "--compile-only", "--cases", case])
