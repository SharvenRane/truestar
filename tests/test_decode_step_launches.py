"""Launches of a graphed decode step around its KV cache writes (S4 decode block on the L40S,
2026-12-06: about 15 us of a 283 us batch 8 step were small launches the compiled baseline does
not have):

* compiler/gather_native.py index_copy_rows: up to INDEX_CHECK_ONE_ROWS rows check their indices
  and copy in one launch (ts_index_check_copy) instead of a check launch and a copy launch;
  TRUESTAR_INDEX_COPY_FUSED=0 keeps two.
* compiler/graphs.py _copy_verdicts: a recording copies up to VERDICT_COPY_MAX one byte index
  verdicts to the host one by one, with no kernel (a stack and an int32 cast were two launches).

The cache contents, the outputs and the refusal of a bad index are unchanged
(tests/test_native_index_copy.py, tests/test_graph_early_verdict.py)."""

import os
import sys

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(__file__))
import test_graph_early_verdict as EV  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _kernels(fn, n=5):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    names = [e.name for e in p.events() if e.device_type.name == "CUDA"]
    return names, n


def _in_fresh_process(call: str) -> None:
    """Run ``call`` (a function of this module) in a new Python process. These tests count kernels
    with torch.profiler, and on torch 2.11 (CUDA 12.8) a profile taken after other GPU tests in the
    same process can come back without any kernel record: after
    tests/test_source_order.py's cross entropy launch counts and its verify="all" training steps,
    the profile here held no CUDA event at all, while the same tests pass alone, on torch 2.15
    (CUDA 13.2), and in any other order measured. That matches CUPTI dropping records
    (pytorch#192021, fixed in CUDA 13.1; docs/PROFILE.md). A fresh process counts every time; the
    assertions are unchanged."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    code = (f"import sys; sys.path.insert(0, {here!r}); import test_decode_step_launches as D; D.{call}; "
            "print('FRESH OK')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    if "FRESH OK" not in r.stdout:
        raise AssertionError(f"{call} in a fresh process:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}")


@gpu
@pytest.mark.parametrize("fused,want", [("1", 1), ("0", 2)])
def test_one_launch_checks_and_copies_a_decode_row(fused, want):
    _in_fresh_process(f"_one_launch_checks_and_copies_a_decode_row({fused!r}, {want})")


def _one_launch_checks_and_copies_a_decode_row(fused, want):
    from truestar.compiler import gather_native as GN
    os.environ["TRUESTAR_INDEX_COPY_FUSED"] = fused      # a fresh process of its own
    x = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
    src = torch.randn(2, 4, 1, 64, device="cuda", dtype=torch.bfloat16)
    i = torch.tensor([77], device="cuda")
    names, n = _kernels(lambda: GN.index_copy_rows(x, 2, i, src))
    ts = [k for k in names if k.startswith("ts_index")]
    assert len(ts) == want * n, ts
    ref = x.clone().index_copy_(2, i, src)
    assert int(GN.index_copy_rows(x, 2, i, src).item()) == 0
    assert torch.equal(x.view(torch.uint8), ref.view(torch.uint8))
    bad = torch.tensor([128], device="cuda")
    keep = x.clone()
    assert int(GN.index_copy_rows(x, 2, bad, src).item()) == 1
    assert torch.equal(x, keep)
    rep = torch.tensor([3, 3], device="cuda")
    src2 = torch.randn(2, 4, 2, 64, device="cuda", dtype=torch.bfloat16)
    assert int(GN.index_copy_rows(x, 2, rep, src2).item()) == 1
    assert torch.equal(x, keep)


@gpu
def test_a_graphed_decode_step_copies_its_verdicts_without_a_kernel():
    _in_fresh_process("_a_graphed_decode_step_copies_its_verdicts_without_a_kernel()")


def _a_graphed_decode_step_copies_its_verdicts_without_a_kernel():
    from truestar.compiler import graphs as GR
    GR.EARLY_VERDICT = True                               # a fresh process of its own
    cp, xs = EV._setup()
    gp = cp.graphed(update={2: 1, 3: 2})
    for p in (37, 38, 39, 39, 39, 39, 39, 39):     # past the calls that record output slots
        xs[1].fill_(p)
        gp(xs)
    names, n = _kernels(lambda: gp(xs))
    small = [k for k in names if "CatArrayBatchedCopy" in k or "direct_copy" in k]
    assert not small, small
    # both cache writes' one byte verdicts sit side by side in the call's flag arena
    # (runtime._flag_slot): one copy per replay for the two
    assert sum("Memcpy DtoH" in k for k in names) == n
    e = next(iter(gp._entries.values()))
    assert e.host.dtype == torch.int8
    xs[1].fill_(10 ** 6)
    from truestar import ir
    with pytest.raises(ir.IRError, match="index_copy: an index is out of range"):
        gp(xs)
