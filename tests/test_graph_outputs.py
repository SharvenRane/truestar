"""Outputs of ``cp.graphed()`` (compiler/graphs.py, module docstring, Outputs).

The default (``outputs="ring"``) returns views of output slots recorded inside the graph instead of
cloning every output after each replay. A tensor the caller still refers to, in any form, is never
written by a later call; every replay is bitwise the ordinary call. Also: an adopted recording made
during a call with ``update=`` applies the step once (it used to replay it a second time).
"""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import graphs as G

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Accumulate(nn.Module):
    def forward(self, x, s):
        return x * 2.0, s + x


class Two(nn.Module):
    def forward(self, x):
        y = torch.tanh(x) * 3.0
        return y, y.sum(dim=-1)


def _acc():
    return ir.import_module(Accumulate(), (torch.randn(4, 8, dtype=torch.float64),
                                           torch.zeros(4, 8, dtype=torch.float64)))


def _two():
    return ir.import_module(Two(), (torch.randn(16, 32, dtype=torch.float64),))


@pytest.mark.parametrize("outputs", ["copy", "ring"])
def test_adoption_with_an_update_applies_the_step_once(outputs):
    """x comes as the same memory on every call, so its copy is adopted on the fourth call; the
    state s must still get exactly one x per call."""
    cp = compile_program(_acc(), "cuda", "float32")
    g = cp.graphed(update={1: 1}, outputs=outputs)
    x = torch.randn(4, 8, device="cuda")
    s = torch.zeros(4, 8, device="cuda")
    ref = s.clone()
    for n in range(8):
        outs = g([x, s])
        ref = ref + x
        assert torch.equal(s, ref), f"call {n}: the state is not one step per call"
        assert outs[1] is s and torch.equal(outs[0], x * 2.0)
    assert g.adopted == 1 and g.adopt_refusals == []


def test_ring_outputs_match_copy_mode_and_alternate_two_slots():
    cp = compile_program(_two(), "cuda", "float32")
    ring, copy = cp.graphed(), cp.graphed(outputs="copy")
    assert ring.outputs == "ring"
    ptrs = set()
    a = None
    for n in range(12):
        x = torch.randn(16, 32, device="cuda")
        b = copy([x])
        a = ring([x])              # the loop holds the last result while it makes the next
        assert all(torch.equal(p, q) for p, q in zip(a, b)), n
        if n:
            ptrs.add(a[0].data_ptr())
    assert ring.ring_slots == 2 and ring.ring_copies == 0 and ring.ring_refusals == []
    assert len(ptrs) == 2 and ring.captures == 1
    e = next(iter(ring._entries.values()))
    assert {h[0].data_ptr() for s in e.ring for h in s.hand} >= ptrs


def _held_scenario(outputs):
    """Outputs kept in five ways while more calls run; returns [(how, now, want)]."""
    cp = compile_program(_two(), "cuda", "float32")
    off = compile_program(_two(), "cuda", "float32", graphs="off")
    g = cp.graphed(outputs=outputs)
    gen = torch.Generator(device="cuda").manual_seed(3)
    xs = [torch.randn(16, 32, device="cuda", generator=gen) for _ in range(12)]
    want = [off([x])[0].clone() for x in xs]
    g([xs[0]])                                         # the ordinary call; recorded
    held = {}
    held["list"] = g([xs[1]])
    out = g([xs[2]])
    held["view"] = out[0][3:]
    del out
    out = g([xs[3]])
    held["dlpack"] = torch.utils.dlpack.to_dlpack(out[0])
    del out
    out = g([xs[4]])
    w = torch.ones(16, 32, device="cuda", requires_grad=True)
    held["autograd"] = (out[0] * w).sum()               # mul saves out[0] for w's gradient
    del out
    out = g([xs[5]])
    held["storage"] = (out[0].untyped_storage(), out[0].shape, out[0].stride())
    del out
    for x in xs[6:]:
        g([x])
    rows = [("list", held["list"][0], want[1]), ("view", held["view"], want[2][3:]),
            ("dlpack", torch.utils.dlpack.from_dlpack(held["dlpack"]), want[3])]
    held["autograd"].backward()
    rows.append(("autograd", w.grad, want[4]))
    st, shape, stride = held["storage"]
    rows.append(("storage", torch.empty(0, device="cuda").set_(st, 0, shape, stride), want[5]))
    return rows, g


def test_a_held_output_is_never_overwritten():
    rows, g = _held_scenario("ring")
    for how, now, want in rows:
        assert torch.equal(now, want), f"an output held as {how} was written by a later call"
    assert g.ring_slots == G.RING_MAX and g.ring_copies > 0


def test_the_held_scenario_sees_an_overwrite_of_static_outputs():
    """The scenario above is able to see a write: with outputs="static" the holds are overwritten."""
    rows, _ = _held_scenario("static")
    assert sum(not torch.equal(now, want) for _, now, want in rows) >= 4


def test_a_slot_that_cannot_be_recorded_leaves_cloned_outputs_and_one_step(monkeypatch):
    real = G.GraphedProgram._capture

    def capture(self, *a, share=None, **k):
        if share is not None:
            raise RuntimeError("planted slot failure")
        return real(self, *a, share=share, **k)

    monkeypatch.setattr(G.GraphedProgram, "_capture", capture)
    cp = compile_program(_acc(), "cuda", "float32")
    g = cp.graphed(update={1: 1}, adopt=False)
    s = torch.zeros(4, 8, device="cuda")
    ref = s.clone()
    kept = []
    for n in range(5):
        x = torch.randn(4, 8, device="cuda")
        outs = g([x, s])
        ref = ref + x
        kept.append((outs[0], x * 2.0))
        assert torch.equal(s, ref) and outs[1] is s, n
    assert all(torch.equal(a, b) for a, b in kept)
    assert g.ring_slots == 0 and len(g.ring_refusals) == 1 and "planted" in g.ring_refusals[0]
    assert g.ring_copies == 3                         # calls 3 to 5 clone; call 2 tried the slot


def test_outputs_argument_is_checked():
    cp = compile_program(_two(), "cuda", "float32")
    with pytest.raises(ValueError):
        cp.graphed(outputs="fresh")


def test_a_fresh_input_on_a_recycled_address_is_not_adopted():
    """x is made for each call and freed after it, so the allocator often hands its block to the
    next call's x: the same address, but not the same memory kept by the caller. Binding it
    churned recordings (up to ADOPT_MAX per signature, test_kvquant_decode's fixed capacity step);
    a tensor the caller keeps is still adopted."""
    cp = compile_program(_acc(), "cuda", "float32")
    g = cp.graphed(update={1: 1})
    s = torch.zeros(4, 8, device="cuda")
    ref = s.clone()
    gen = torch.Generator(device="cuda").manual_seed(5)
    for n in range(12):
        outs = g([torch.randn(4, 8, device="cuda", generator=gen), s])
        ref = ref + outs[0] / 2.0
        assert torch.equal(s, ref), n
    assert g.adopted == 0 and g.captures == 1
    x = torch.randn(4, 8, device="cuda")            # kept by the caller: adopted after three calls
    for _ in range(5):
        g([x, s])
    assert g.adopted == 1 and g.captures == 2
