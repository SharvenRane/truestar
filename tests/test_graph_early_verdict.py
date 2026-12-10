"""A graphed call waits for its index verdicts, not for the end of the graph (compiler/graphs.py
_early_verdict): the verdicts are copied to the host right after the last top level step that
checks an index, and a replay syncs on an event recorded there. A bad index still raises before
the call returns, the buffers it would write keep their values, and the outputs are the bits of
the call that waited for the whole graph (graphs.EARLY_VERDICT = False)."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Blk(nn.Module):
    """A decode step: caches written at pos (dim 2), attention over them, then a long tail (an MLP)
    the call no longer waits for."""

    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(64, 4 * 16, bias=False)
        self.wk = nn.Linear(64, 2 * 16, bias=False)
        self.wv = nn.Linear(64, 2 * 16, bias=False)
        self.w1 = nn.Linear(64, 256, bias=False)
        self.w2 = nn.Linear(256, 64, bias=False)

    def forward(self, x, pos, kc, vc):
        B = x.shape[0]
        q = self.wq(x).view(B, 1, 4, 16).transpose(1, 2)
        k = self.wk(x).view(B, 1, 2, 16).transpose(1, 2)
        v = self.wv(x).view(B, 1, 2, 16).transpose(1, 2)
        kc = kc.index_copy(2, pos, k)
        vc = vc.index_copy(2, pos, v)
        o = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True).transpose(1, 2).reshape(B, 1, 64)
        return x + self.w2(F.silu(self.w1(o))), kc, vc


def _setup():
    from truestar import ir
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    ex = [torch.randn(2, 1, 64), torch.tensor([37]), torch.randn(2, 2, 64, 16), torch.randn(2, 2, 64, 16)]
    prog = ir.import_module(_Blk().eval(), tuple(ex), name="early_blk")
    cp = compile_program(prog, "cuda", "bfloat16")
    xs = [t.cuda().to(torch.bfloat16) if t.is_floating_point() else t.cuda() for t in ex]
    return cp, xs


def _run(monkeypatch, early: bool):
    from truestar.compiler import graphs as GR
    monkeypatch.setattr(GR, "EARLY_VERDICT", early)
    cp, xs = _setup()
    gp = cp.graphed(update={2: 1, 3: 2})
    got = []
    for p in (37, 38, 39):
        xs[1].fill_(p)
        o = gp(xs)[0].clone()
        got.append(o.cpu().view(torch.uint8))
    got += [xs[2].cpu().view(torch.uint8), xs[3].cpu().view(torch.uint8)]
    return gp, xs, got


@gpu
def test_graphed_call_syncs_on_the_verdict_event_recorded_in_the_graph(monkeypatch):
    gp, _, _ = _run(monkeypatch, True)
    es = list(gp._entries.values())
    assert es and all(e.early is not None and e.done is e.early for e in es)
    gp2, _, _ = _run(monkeypatch, False)
    assert all(e.early is None and e.done is not None for e in gp2._entries.values())


@gpu
def test_early_verdict_gives_the_same_bits_as_the_end_of_graph_sync(monkeypatch):
    _, _, a = _run(monkeypatch, True)
    _, _, b = _run(monkeypatch, False)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


@gpu
@pytest.mark.parametrize("bad", [64, -65, 10 ** 9])
def test_a_bad_index_in_a_replay_still_raises_and_writes_nothing(monkeypatch, bad):
    from truestar import ir
    gp, xs, _ = _run(monkeypatch, True)
    kc, vc = xs[2].clone(), xs[3].clone()
    xs[1].fill_(bad)
    with pytest.raises(ir.IRError, match="index_copy: an index is out of range"):
        gp(xs)
    torch.cuda.synchronize()
    assert torch.equal(xs[2], kc) and torch.equal(xs[3], vc)
    # and the next good call replays as before
    xs[1].fill_(40)
    gp(xs)
    torch.cuda.synchronize()
    assert not torch.equal(xs[2], kc)
