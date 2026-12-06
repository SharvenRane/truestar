"""A GPU bound training step keeps the plain step's memory under automatic graphs (CompiledProgram.
_auto_too_big, docs/COMPILER.md Automatic graphs). Before: the 124M GPT class step (2 blocks, batch
2 x 1024, vocab 50304) was recorded at its second call and its steady peak went from 2682 MB to 7966 MB
on an RTX 5070 Ti, 9359 MB on the 8 GB RTX 5060 (spilled to host memory, 6.7x slower than torch)."""

import importlib.util
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
HERE = os.path.dirname(os.path.abspath(__file__))


def _bench():
    spec = importlib.util.spec_from_file_location("native_dp_bench", os.path.join(os.path.dirname(HERE), "scripts",
                                                                                  "native_dp_bench.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["native_dp_bench"] = m
    spec.loader.exec_module(m)
    return m


class _A:
    model, dim, depth, heads, vocab, ctx, batch = "gpt", 768, 2, 12, 50304, 1024, 2


def _steady_peak(graphs, monkeypatch):
    monkeypatch.setenv("TRUESTAR_GRAPHS", graphs)
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")       # memory only; the checks have their own tests
    B = _bench()
    dev = torch.device("cuda", 0)
    data = [tuple(t.to(dev) for t in b) for b in B.batches(_A, 3)]
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(dev)
    arm = B.TsArm(_A, dev, None, None, True, whole=True)
    for b in data:                    # ordinary, timed, (recorded when not GPU bound)
        arm(b)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    losses = [float(arm(b)) for b in data]
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(dev) - base
    why = dict(arm.step._run.auto_graph_refusals) if graphs == "auto" else {}
    del arm
    torch.cuda.empty_cache()
    return peak, losses, why


def test_gpu_bound_step_keeps_the_plain_step_memory_cuda(monkeypatch):
    plain, l_off, _ = _steady_peak("off", monkeypatch)     # runs on a T4 too: TILES_SM75
    auto, l_on, why = _steady_peak("auto", monkeypatch)
    print(f"steady peak MB: graphs off {plain >> 20}, auto {auto >> 20}; {why}")
    assert l_on == l_off
    assert auto <= 1.1 * plain, (auto >> 20, plain >> 20, why)
    assert any(v.startswith("working set") for v in why.values()), why
