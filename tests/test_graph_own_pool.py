"""Output slots in a memory pool of their own (compiler/graphs.py, module docstring, Outputs).

A program whose outputs are most of its memory (weight gradients) used to copy every output into a
slot's buffers inside the graph on every call: 352 MB per call for a Mixtral expert layer's backward.
Such a slot is now recorded in a pool of its own and returns the graph's own output memory, no copy.
What must hold: no copy kernel in the slot's replay, bits equal to the ordinary call, and an output
the caller holds is never written by a later call, in any form it is held; an output that is not
the pool's memory (an input returned as it is) is still copied.
"""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import graphs as G

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

R, C = 2048, 4096            # 32 MiB of float32 per output: above OWN_POOL_MIN


class Two(nn.Module):
    def forward(self, x):
        y = torch.tanh(x) * 3.0
        return y, y.sum(dim=-1)


class Echo(nn.Module):
    def forward(self, x):
        return x, x * 2.0


def _prog(mod):
    return ir.import_module(mod, (torch.randn(R, C, dtype=torch.float64),))


def _kernels(fn):
    """Names of the GPU kernels and memcpys one call of fn launches (graph replays included)."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type.name == "CUDA"]


def test_large_outputs_take_slots_of_their_own_pool_and_no_copy():
    cp = compile_program(_prog(Two()), "cuda", "float32")
    off = compile_program(_prog(Two()), "cuda", "float32", graphs="off")
    g = cp.graphed()
    gen = torch.Generator(device="cuda").manual_seed(1)
    xs = [torch.randn(R, C, device="cuda", generator=gen) for _ in range(8)]
    a = None
    for x in xs:
        a = g([x])                     # the loop holds the last result while it makes the next
        want = off([x])
        assert all(torch.equal(p, q) for p, q in zip(a, want))
    assert g.ring_slots == 2 and g.own_pool_slots == 2 and g.slot_copied == 0 and g.ring_copies == 0
    e = next(iter(g._entries.values()))
    for s in e.ring:
        mine = G._pool_ranges(s.graph.pool())
        assert s.own_pool and all(any(lo <= h[0].data_ptr() < hi for lo, hi in mine) for h in s.hand)
    # a call served by a slot launches exactly what a launch of the first recording does (the input
    # copy and the program's kernels): no output copy step
    x = xs[0]
    base = _kernels(lambda: g._launch(e, [x]))
    del a
    slot = _kernels(lambda: g([x]))
    assert len(slot) == len(base), (base, slot)


def _held(outputs):
    cp = compile_program(_prog(Two()), "cuda", "float32")
    off = compile_program(_prog(Two()), "cuda", "float32", graphs="off")
    g = cp.graphed(outputs=outputs)
    gen = torch.Generator(device="cuda").manual_seed(3)
    xs = [torch.randn(R, C, device="cuda", generator=gen) for _ in range(9)]
    want = [off([x])[0].clone() for x in xs[:5]]
    g([xs[0]])
    held = {"list": g([xs[1]])}
    out = g([xs[2]])
    held["view"] = out[0][3:]
    del out
    out = g([xs[3]])
    held["dlpack"] = torch.utils.dlpack.to_dlpack(out[0])
    del out
    out = g([xs[4]])
    held["storage"] = (out[0].untyped_storage(), out[0].shape, out[0].stride())
    del out
    for x in xs[5:]:
        g([x])
    st, shape, stride = held["storage"]
    rows = [("list", held["list"][0], want[1]), ("view", held["view"], want[2][3:]),
            ("dlpack", torch.utils.dlpack.from_dlpack(held["dlpack"]), want[3]),
            ("storage", torch.empty(0, device="cuda").set_(st, 0, shape, stride), want[4])]
    return rows, g


def test_a_held_output_of_an_own_pool_slot_is_never_overwritten():
    rows, g = _held("ring")
    assert g.own_pool_slots == G.RING_MAX and g.ring_copies > 0
    for how, now, want in rows:
        assert torch.equal(now, want), f"an output held as {how} was written by a later call"


def test_the_large_held_scenario_sees_an_overwrite_of_static_outputs():
    rows, _ = _held("static")
    assert sum(not torch.equal(now, want) for _, now, want in rows) >= 3


def test_an_input_returned_as_it_is_is_still_copied():
    cp = compile_program(_prog(Echo()), "cuda", "float32")
    g = cp.graphed()
    gen = torch.Generator(device="cuda").manual_seed(5)
    xs = [torch.randn(R, C, device="cuda", generator=gen) for _ in range(6)]
    kept = []
    for x in xs:
        o = g([x])
        kept.append((o[0], x.clone()))
    assert g.own_pool_slots >= 1 and g.slot_copied == g.own_pool_slots
    for got, want in kept:
        assert torch.equal(got, want)


def test_a_working_set_much_larger_than_the_outputs_keeps_copying_slots(monkeypatch):
    """y.sum alone is returned: the outputs are tiny, so slots stay copying (no pool per slot),
    once the working set is past OWN_POOL_SMALL (set to 0 here: this one's fits under it)."""
    monkeypatch.setattr(G, "OWN_POOL_SMALL", 0)
    class Sum(nn.Module):
        def forward(self, x):
            return (torch.tanh(x) * 3.0).sum(dim=-1)
    cp = compile_program(_prog(Sum()), "cuda", "float32")
    g = cp.graphed()
    x = torch.randn(R, C, device="cuda")
    a = None
    for _ in range(5):
        a = g([x])
    assert g.ring_slots >= 1 and g.own_pool_slots == 0 and a is not None


def test_a_small_working_set_takes_slots_of_their_own_pool_and_no_copy():
    """A decode sized program (a working set far under OWN_POOL_SMALL, outputs of a few KiB) records
    its slots in pools of their own too: no copy launch per call, the bits of the ordinary call, and
    the outputs the caller holds are never written by a later call."""
    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(256, 256)

        def forward(self, x):
            return torch.tanh(self.lin(x)) * 2.0

    torch.manual_seed(0)
    prog = ir.import_module(Step(), (torch.randn(8, 256, dtype=torch.float64),))
    cp = compile_program(prog, "cuda", "float32")
    off = compile_program(prog, "cuda", "float32", graphs="off")
    g = cp.graphed()
    gen = torch.Generator(device="cuda").manual_seed(7)
    xs = [torch.randn(8, 256, device="cuda", generator=gen) for _ in range(6)]
    kept = []
    for x in xs:
        o = g([x])
        kept.append((o[0], off([x])[0].clone()))
    assert g.ring_slots >= 1 and g.own_pool_slots == g.ring_slots and g.slot_copied == 0
    for got, want in kept:
        assert torch.equal(got, want)
    e = next(iter(g._entries.values()))
    base = _kernels(lambda: g._launch(e, [xs[0]]))
    del kept, o
    slot = _kernels(lambda: g([xs[0]]))
    assert len(slot) == len(base), (base, slot)


def test_views_of_one_stacked_output_are_returned_without_a_copy():
    """An attention training step returns o and dq, dk, dv, the last three views of one stacked
    attention_grad result. Its slots in pools of their own return those views with no copy (they were
    copied before: 0.14 ms of a 1.8 ms step on an L40S), with the bits of the call without a graph, and
    a caller holding only one of the three keeps all three from being written by a later call."""
    import torch.nn.functional as F

    class Attn(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    B, H, S, D = 4, 8, 1024, 64          # 16 MiB per 16 bit gradient: past OWN_POOL_MIN together
    shape = (B, H, S, D)
    prog = ir.import_module(Attn(), tuple(torch.zeros(shape) for _ in range(3)))
    gp = ir.grad(prog, [x.name for x in prog.inputs[:3]], seed="input")
    cp = compile_program(gp, "cuda", "bfloat16")
    off = compile_program(gp, "cuda", "bfloat16", graphs="off")
    g = cp.graphed()
    gen = torch.Generator(device="cuda").manual_seed(11)
    calls = [[torch.randn(shape, device="cuda", generator=gen).to(torch.bfloat16) for _ in range(4)]
             for _ in range(7)]
    held = None
    for i, xs in enumerate(calls):
        o = g(xs)
        want = off(xs)
        assert all(torch.equal(a, b) for a, b in zip(o, want))
        if i == 2:
            held = (o[2], [w.clone() for w in want[1:]])       # dk alone: dq and dv are views of its storage
        del o
    assert g.own_pool_slots == g.ring_slots >= 1 and g.slot_copied == 0, (g.own_pool_slots, g.slot_copied)
    dk, want = held
    assert torch.equal(dk, want[1])
    base = dk.untyped_storage()
    views = [torch.empty(0, device="cuda", dtype=dk.dtype).set_(base, dk.storage_offset() + j * dk.numel(), dk.shape)
             for j in (-1, 1)]
    assert torch.equal(views[0], want[0]) and torch.equal(views[1], want[2]), "a held view's siblings were written"
