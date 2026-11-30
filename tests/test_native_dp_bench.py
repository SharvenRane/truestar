"""scripts/native_dp_bench.py: every rank runs the same number of steps (the 2x T4 gapdist runs hung
because each rank warmed for 0.5 s of its own clock), and the CPU gloo mode runs end to end with the
data parallel step bitwise equal to one process accumulating the replicas in rank order."""

import math
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import native_dp_bench as B  # noqa: E402


class _Cpu:
    type = "cpu"


def _two_ranks(agreed: bool):
    """Two thread ranks whose steps take 1 and 3 units of a fake clock: the warm loop's step counts."""
    lock = threading.Lock()
    seen, out = {}, {}
    bar = threading.Barrier(2)

    def agree(rank):
        def f(n):
            with lock:
                seen[rank] = n
            bar.wait()
            m = max(seen.values())
            bar.wait()
            return m
        return f

    def run(rank):
        now = [0.0]
        calls = [0]

        def clock():
            return now[0]

        def arm(_):
            calls[0] += 1
            now[0] += 0.01 * (1 + 2 * rank)

        B.time_arm(arm, [None], _Cpu(), 4, warm_s=0.5, agree=agree(rank) if agreed else (lambda n: n), clock=clock)
        out[rank] = calls[0]

    ts = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    return out


def test_every_rank_runs_the_same_number_of_steps():
    counts = _two_ranks(agreed=True)
    assert counts[0] == counts[1], counts
    assert counts[0] >= 2 + 4 + math.ceil((0.5 - 0.02) / 0.01) - 1     # the fast rank's warm need wins


def test_own_clock_warm_counts_differ():
    """The mechanism of the hang: with each rank's own count the step counts differ."""
    counts = _two_ranks(agreed=False)
    assert counts[0] != counts[1], counts


def test_cpu_gloo_two_ranks_run_and_are_bitwise(tmp_path):
    out = tmp_path / "dp.json"
    res = B.main(["--device", "cpu", "--model", "mlp", "--dim", "64", "--batch", "32", "--worlds", "1,2",
                  "--reps", "3", "--check-steps", "2", "--threads", "1", "--out", str(out)])
    w1, w2 = res["w1"], res["w2"]
    for arm in ("ts_single", "torch_single"):
        assert not w1[arm]["errors"] and w1[arm]["ms"] == w1[arm]["ms"], (arm, w1[arm])
    for arm in ("ts", "ts_nooverlap", "ts_native", "ddp"):
        assert not w2[arm]["errors"] and w2[arm]["ms"] == w2[arm]["ms"], (arm, w2[arm])
    assert w2["bitwise_vs_one_gpu_accumulate"] is True, w2.get("max_abs_diff")
    assert w2["mode"] == "cpu"


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
def test_shared_gpu_two_ranks_are_bitwise(tmp_path):
    """Two gloo ranks on one GPU (simulated ranks): the compiled CUDA data parallel step is bitwise
    equal to one process accumulating both replicas in rank order. Times from this mode mean nothing.
    torch DDP is left out: on Windows its gloo bucket all reduce of CUDA tensors aborts the process."""
    res = B.main(["--device", "shared", "--model", "mlp", "--dim", "64", "--batch", "32", "--worlds", "2",
                  "--reps", "3", "--check-steps", "2", "--arms", "ts,ts_nooverlap,ts_native",
                  "--join-timeout", "600", "--out", str(tmp_path / "dp.json")])
    w2 = res["w2"]
    assert "error" not in w2, w2
    for arm in ("ts", "ts_nooverlap", "ts_native"):
        assert not w2[arm]["errors"], (arm, w2[arm]["errors"])
    assert w2["bitwise_vs_one_gpu_accumulate"] is True, w2.get("max_abs_diff")
    assert w2["mode"] == "shared"
