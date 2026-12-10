"""Min cut recompute and host offload (truestar.compiler.mincut_offload, docs/MEMORY.md, P55)."""

import os
import sys

import pytest
import torch

from truestar import codes
from truestar.compiler import mincut_offload as RM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def test_codes_exist():
    for c in ("TS1110", "TS1111", "TS1112", "TS1113"):
        assert c in codes.CODES


def test_min_cut_stores_the_cheap_side():
    """Chain a -> b -> c, backward reads c. Recomputing c from a needs b too.
    With recompute cheap (lambda small) the cut keeps only the small value a and recomputes b and c;
    with recompute dear everything backward reads is stored (c only, b and a are not needed)."""
    nodes = [1, 2, 3]
    store = {1: 10.0, 2: 1000.0, 3: 1000.0}
    work = {1: 5.0, 2: 5.0, 3: 5.0}
    reads = {2: [1], 3: [2]}
    needed = {3}
    assert RM.min_cut(nodes, store, work, set(), reads, needed, 1e-6) == {1, 2, 3} or \
        RM.min_cut(nodes, store, work, set(), reads, needed, 1e-6) == {2, 3}
    cheap = RM.min_cut(nodes, store, work, {1}, reads, needed, 1e-6)
    assert cheap == {2, 3}                 # a fixed (must be stored), b and c replayed from it
    assert RM.min_cut(nodes, store, work, set(), reads, needed, 1e6) == set()


def test_min_cut_respects_values_that_cannot_be_rerun():
    nodes = [1, 2]
    store = {1: 100.0, 2: 100.0}
    work = {1: 1.0, 2: 1.0}
    got = RM.min_cut(nodes, store, work, {2}, {2: [1]}, {2}, 1e-6)
    assert 2 not in got                     # a library step's value is stored, never replayed


def test_prune_keeps_only_what_backward_reaches():
    reads = {3: [2], 2: [1], 5: [4]}
    assert RM._prune({1, 2, 3, 4, 5}, reads, {3}) == {1, 2, 3}


def test_offload_refused_off_cuda():
    from test_memory import TinyLM  # noqa: F401  (same small model as the recompute tests)
    import copy

    from torch.export import Dim

    from truestar import ir, train as T
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    model = TinyLM().eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32, 64),), dynamic_shapes=({0: Dim("B", max=16)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    with pytest.raises(Exception, match="TS1113"):
        compile_program(gp, "cpu", "float32", memory_budget=1, memory_dims={"B": 8}, recompute="offload")


def test_unknown_mode_refused():
    from test_memory import _prog
    from truestar.compiler import compile_program
    _, _, prog = _prog("mlp")
    with pytest.raises(ValueError, match="mincut"):
        compile_program(prog, "cpu", "float32", memory_budget="1 GiB", memory_dims={"B": 4}, recompute="optimal")


def _budget(frac):
    from test_memory import _lm
    from truestar.compiler import compile_program
    gp, inputs = _lm()
    base = compile_program(gp, "cuda", "float32")
    ref = base(inputs)
    mp0 = base.memory_plan({"B": 8})
    return gp, inputs, ref, mp0.resident_bytes + int(mp0.peak_bytes * frac)


@gpu
# The budget is a fraction of the plain program's peak. The compiled training work (relu gradient
# read from its output) lowered that peak from 4.32 MB to 3.64 MB. Since the relu gradient's zero is
# a scalar (2026-11-25) it fuses into the matmul that produces the cotangent: the plain peak is
# 3.53 MB, and the greedy offload pass around the new peak kernel fits 0.7 of it (0.9 and 0.7 fit,
# 0.8, 0.75 and 0.65 to 0.35 do not); mincut+offload fits 0.45, still tighter than mincut's 0.5.
# With the fused attention backward (attention_grad, 2026-11-25) the plain peak is 3.34 MB and the
# greedy offload pass fits 0.8 and above (L4: 0.75 to 0.35 do not); mincut 0.5, mincut+offload 0.45.
# 2026-11-30: the 0.2.1 merge raised the recompute floor (integ-next: mincut+offload needs 2.15 MiB
# against 2.09 at 0.45) and this branch lowered the plain peak to 3.05 MiB: mincut+offload needs
# 0.483 of it (2.14 MiB), so 0.49, still tighter than mincut's 0.5.
@pytest.mark.parametrize("mode,frac", [("mincut", 0.5), ("offload", 0.8), ("mincut+offload", 0.49)])
def test_mode_fits_the_budget_bitwise(mode, frac):
    from test_memory import _measure
    from truestar.compiler import compile_program
    gp, inputs, ref, budget = _budget(frac)
    cp = compile_program(gp, "cuda", "float32", memory_budget=budget, memory_dims={"B": 8}, recompute=mode)
    assert cp.recompute_report
    kinds = cp.report.counts()
    assert kinds["recompute"] + kinds["reload"] >= 1
    assert all(r["code"] in ("TS1110", "TS1111") for r in cp.recompute_report)
    mp = cp.memory_plan({"B": 8})
    assert mp.total_bytes <= budget
    out = cp(inputs)              # check run: every recomputed and reloaded value compared bit for bit
    assert all(torch.equal(a, b) for a, b in zip(out, ref))
    cp(inputs)
    _, req, out = _measure(lambda: cp(inputs))
    # planned equals measured given the tensors (their alignment known); from the dims alone a library
    # step reading a program input plans the aligned copy of a misaligned one as a bound (memory.py
    # dry_run ``loose``): since the float32 x3 attention backward stores its score gradients (12-06)
    # the 0.5 budget leaves such a step (layers.2.linear1, 64 KiB bound) 1 KiB over the true peak
    assert req == cp.memory_plan(inputs, rounding=False).peak_bytes
    assert req <= cp.memory_plan({"B": 8}, rounding=False).peak_bytes
    assert all(torch.equal(a, b) for a, b in zip(out, ref))


@gpu
# greedy needs 2.51 MiB of a 3.04 MiB plain peak since the 0.2.1 merge (0.606): 0.62, as test_memory
@pytest.mark.parametrize("mode,frac", [("greedy", 0.62), ("mincut", 0.5)])
def test_a_kernel_with_several_outputs_is_rerun_whole_with_the_same_bits(mode, frac):
    """The attention kernels of the LM step also store their rows' log sum exp (two outputs). The
    recompute passes may rerun such a kernel: every output is written again, the check run compares
    each with the stored one (TS421), and the gradients equal the plain program's bit for bit.
    Before (2026-11-29) recompute= turned that output off, so the backward computed the log sum exp
    itself and 26 of 39 gradients differed from the plain program."""
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    gp, inputs, ref, budget = _budget(frac)
    cp = compile_program(gp, "cuda", "float32", memory_budget=budget, memory_dims={"B": 8}, recompute=mode)
    multi = [s for s in cp.plan.steps if isinstance(s, R.MultiKernelStep)]
    assert multi and cp.opts.attention_lse
    rerun = [s for s in cp.plan.steps if isinstance(s, R.RecomputeStep) and isinstance(s.producer, R.MultiKernelStep)]
    assert rerun, [s.name for s in cp.plan.steps if isinstance(s, R.RecomputeStep)]
    out = cp(inputs)
    assert all(torch.equal(a, b) for a, b in zip(out, ref))


@gpu
def test_mincut_recomputes_no_more_work_than_needed_to_fit():
    """Every value the refined cut recomputes is needed: storing any one recomputed step again
    breaks the budget (that is what the refinement checks), so the report is not empty and fits."""
    from truestar.compiler import compile_program
    gp, inputs, ref, budget = _budget(0.75)
    cp = compile_program(gp, "cuda", "float32", memory_budget=budget, memory_dims={"B": 8}, recompute="mincut")
    s = cp.recompute_summary
    assert s["fits"] and s["planned_peak"] <= s["target"] and s["cuts"] >= 2


@gpu
def test_mincut_cuts_again_at_the_peak_its_first_cut_moves_to():
    """At half the plain peak one cut at the forward's peak leaves the plan over the budget: the peak
    moves to the last layer's attention backward, where earlier layers' values are still stored.
    A second cut there fits (2026-12-07: before it, mincut stopped after one cut, TS420 at 0.5).

    The fraction where one cut stops short is the chip's: the plain plan's peak step and the cut's
    reach follow the chip's tiles and library sides. On the L40S one cut leaves 0.5 over; on the
    A10G (2026-12-09, torch 2.14.1) the plain peak is the linear cross entropy step (2968576 bytes)
    and one cut reaches 1457152 bytes, under half (1484288), so 0.5 tested nothing there. The
    budget is the largest of these fractions one round measurably cannot reach (asserted), and the
    same second cut is then required at it on every chip."""
    from truestar.compiler import compile_program
    from truestar.compiler import mincut_offload as RM
    one = None
    for frac in (0.5, 0.49, 0.48, 0.47, 0.46, 0.45, 0.44, 0.43, 0.42, 0.41):
        gp, inputs, ref, budget = _budget(frac)
        one = compile_program(gp, "cuda", "float32")
        RM.mincut_recompute(one, budget, {"B": 8}, rounds=1)
        if not one.recompute_summary["fits"]:
            break
    assert not one.recompute_summary["fits"], one.recompute_summary   # a target one round cannot reach
    cp = compile_program(gp, "cuda", "float32", memory_budget=budget, memory_dims={"B": 8}, recompute="mincut")
    s = cp.recompute_summary
    assert s["fits"] and s["rounds"] >= 2 and s["planned_peak"] <= s["target"]
    assert s["boundary_step"] != one.recompute_summary["boundary_step"]


@gpu
def test_offload_check_catches_a_corrupted_reload():
    from truestar.compiler import compile_program, runtime as R
    gp, inputs, ref, budget = _budget(0.8)
    cp = compile_program(gp, "cuda", "float32", memory_budget=budget, memory_dims={"B": 8}, recompute="offload")
    victim = next(s for s in cp.plan.steps if isinstance(s, R.ReloadStep))
    run = victim.run

    def corrupted(env, rt):
        run(env, rt)
        victim.sync(env)
        env[victim.slot] = env[victim.slot] + 1.0      # what a reused host block would hand back
    victim.run = corrupted
    with pytest.raises(R.RecomputeMismatchError) as e:
        cp(inputs)
    assert "[TS1112]" in str(e.value) and e.value.stage == "offload"
