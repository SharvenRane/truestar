"""The CPU compile workers (kernel/cpu_procs.py) run at the lowest CPU priority (nice 19 on POSIX).

A worker compiles ahead of the calls (cpu_shared.warm_start starts the matmul kernels most float32
programs call first, whether or not this program calls them). Before, the workers ran at the
program's own priority and on its own cores (they inherit its CPU affinity), so a program timed
right after its first call shared its cores with compiles still running: on the AMD EPYC 7R13 with
2 cores (taskset 0,1, a cold cache), the S7 pt MLP row took 8.26 ms per call against 3.5 ms once the
compiles were done. At nice 19 a worker takes a core only when the program's threads leave it idle
(when the program waits for that very job, it runs at full speed). The compiled code is the same
whichever process and priority compiles it, so the bits do not change.
"""

import os

import pytest

from test_cpu_procs_idle import _WAIT, _py

pytestmark = pytest.mark.skipif(not hasattr(os, "getpriority"), reason="POSIX priorities only")


def test_workers_run_at_the_lowest_priority(tmp_path):
    """Fails before: the workers inherited the parent's niceness (0)."""
    got, _ = _py(_WAIT + """
    import json, os
    job("no_such_kernel")
    pids = [w.proc.pid for w in P._pool.ws]
    print(json.dumps({"parent": os.getpriority(os.PRIO_PROCESS, 0),
                      "workers": [os.getpriority(os.PRIO_PROCESS, p) for p in pids], "nice": P.NICE}))
    """, tmp_path, TRUESTAR_CPU_COMPILE_WORKERS=2, TRUESTAR_CPU_COMPILE_IDLE=0)
    assert got["nice"] == 19
    assert len(got["workers"]) == 2
    assert all(n == max(got["parent"], 19) for n in got["workers"]), got
