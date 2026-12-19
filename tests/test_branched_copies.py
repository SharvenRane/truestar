"""Copy nodes outside the plan's steps in a branched replay (compiler/branched.py copy_accesses).

The rule under test: a plain copy node captured outside the plan's steps (the index check flags copied
to pinned host memory, the held values copied back) is ordered on the bytes it reads and writes,
not as a barrier, so the next step of a repeat=N graph starts its products while the last step's
tail still runs. The replay stays the plain call's bits, and a bad target in any step still raises.
Fails before: copy_accesses did not exist, and the S6 step graph had a barrier at every step's end.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.compiler import branched as B
from truestar.train.compiled import CompiledTrainStep

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _graph_of(fn):
    """The nodes, in capture order, of fn() captured on a side stream."""
    g = torch.cuda.CUDAGraph(keep_graph=True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        g.capture_begin()
        fn()
        g.capture_end()
    torch.cuda.current_stream().wait_stream(s)
    return g, B.chain_nodes(g.raw_cuda_graph())


@cuda
def test_copy_nodes_read_and_write_their_exact_bytes_cuda():
    src = torch.arange(64, dtype=torch.float32, device="cuda")
    dst = torch.empty(64, dtype=torch.float32, device="cuda")
    flag = torch.zeros(4, dtype=torch.bool, device="cuda")
    host = torch.zeros(4, dtype=torch.bool, pin_memory=True)
    out = torch.empty(64, device="cuda")

    def work():
        dst[8:24].copy_(src[8:24])                 # device to device, an offset into both
        host.copy_(flag, non_blocking=True)        # device to pinned host
        torch.add(src, 1.0, out=out)               # a kernel

    g, nodes = _graph_of(work)
    kinds = [B.node_type(n) for n in nodes]
    assert kinds == [1, 1, 0], kinds
    d2d, d2h, kern = nodes
    s, d = src.data_ptr() + 32, dst.data_ptr() + 32
    assert B.copy_accesses(d2d) == [(s, s + 64, False), (d, d + 64, True)]
    f = flag.data_ptr()
    assert B.copy_accesses(d2h) == [(f, f + 4, False), (B.HOST_RANGE[0], B.HOST_RANGE[1], True)]
    assert B.copy_accesses(kern) is None
    # ordered on those bytes: a later kernel reading only src waits for neither copy's write
    deps = B.unit_deps([B.copy_accesses(d2d), B.copy_accesses(d2h),
                        [(src.data_ptr(), src.data_ptr() + 256, False)],
                        [(d, d + 4, False)]])
    assert deps == [[], [], [], [0]], deps
    del g


def _mlp(dims=(32, 64, 64, 10)):
    torch.manual_seed(0)
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers).eval()


def _step(model, opt):
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    return T.build_train_step(prog, T.CrossEntropy(), opt, params=model)


def _bits(t):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


@cuda
@pytest.mark.parametrize("kind", ["adamw", "sgd"])
def test_a_repeat_graph_has_no_barrier_and_the_plain_bits_cuda(kind):
    model = _mlp()
    opt = T.AdamW(1e-3, weight_decay=0.01) if kind == "adamw" else T.SGD(1e-3, momentum=0.9)
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(16, 32, generator=g).cuda(), torch.randint(0, 10, (16,), generator=g).cuda()
    one = CompiledTrainStep(_step(model, opt), "cuda", graph=False)
    rep = CompiledTrainStep(_step(model, opt), "cuda", graph=True, branched=True, repeat=4)
    for _ in range(5):
        head = rep(x, y, lr=1e-3)
        for _ in range(4):
            want = one(x, y, lr=1e-3)
    assert rep._g is not None
    # the index check flag copy and the held value copies are ordered on their bytes, not barriers
    assert rep.branch_summary["barriers"] == 0, rep.branch_summary
    assert torch.equal(_bits(head[0]), _bits(want[0]))
    sa, sb = one.carried_state(), rep.carried_state()
    for n in sa:
        assert torch.equal(_bits(sa[n]), _bits(sb[n])), n


@cuda
def test_a_bad_target_in_a_repeat_graph_still_raises_cuda():
    from truestar.compiler.checks import SentinelError
    model = _mlp()
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(16, 32, generator=g).cuda(), torch.randint(0, 10, (16,), generator=g).cuda()
    rep = CompiledTrainStep(_step(model, T.SGD(1e-3, momentum=0.9)), "cuda", graph=True, branched=True, repeat=3)
    for _ in range(4):
        rep(x, y, lr=1e-3)
    assert rep._g is not None and rep.branch_summary["barriers"] == 0
    y[5] = 10                                   # one class past the last, in the bound batch tensor
    with pytest.raises(SentinelError, match="out of range"):
        rep(x, y, lr=1e-3)
