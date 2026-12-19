"""CPU tapes (compiler/cpu_tape.py): the ordinary call of a CPU plan replayed from a list made
once per input signature gives the ordinary loop's bits, never returns a buffer the next call
writes, and stays off where it does not apply."""

import copy

import pytest
import torch

from truestar import ir
from truestar.compiler import compile_program


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(24, 32)
        self.b = torch.nn.Linear(32, 16)

    def forward(self, x):
        h = torch.nn.functional.gelu(self.a(x))
        v = h.reshape(x.shape[0], 4, 8).permute(0, 2, 1)       # a view of an intermediate
        y = self.b(h)
        z = torch.cat([y, y * 2.0], dim=1)
        return z.sum(-1), v, y


def _prog():
    torch.manual_seed(0)
    m = _Net().eval()
    x = torch.randn(5, 24)
    return ir.import_module(copy.deepcopy(m).double(), (x.double(),))


def _bits(ts):
    return [t.detach().contiguous().reshape(-1).view(torch.uint8).clone() for t in ts]


def test_tape_is_made_on_the_second_unchecked_call_and_keeps_the_bits(monkeypatch):
    prog = _prog()
    g = torch.Generator().manual_seed(3)
    xs = [torch.randn(5, 24, generator=g) for _ in range(6)]
    monkeypatch.setattr("truestar.compiler.cpu_tape.ENABLED", False)      # read on a plan's first call
    plain = compile_program(prog, "cpu", "float32")
    plain([xs[0]])
    monkeypatch.setattr("truestar.compiler.cpu_tape.ENABLED", True)
    taped = compile_program(prog, "cpu", "float32")
    taped([xs[0]])            # first call: verified, no tape
    held = []
    for i, x in enumerate(xs):
        want = plain([x])
        got = taped([x])
        held.append((x, _bits(got)))
        for a, b in zip(_bits(want), _bits(got)):
            assert torch.equal(a, b)
    tapes = taped.plan._tapes
    assert tapes and any(type(t).__name__ == "Tape" for t in tapes.values()), getattr(taped.plan, "tape_refusals", None)
    assert plain.plan._tapes is False
    # a later call never wrote over the tensors an earlier call returned
    outs = [taped([x]) for x in xs]
    for (x, bits), o in zip(held, outs):
        for a, b in zip(bits, _bits(o)):
            assert torch.equal(a, b)
    o1, o2 = taped([xs[0]]), taped([xs[1]])
    for a, b in zip(o1, o2):
        assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()


def test_tape_per_signature(monkeypatch):
    monkeypatch.setattr("truestar.compiler.cpu_tape.ENABLED", True)
    prog = ir.import_module(torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU()).double(),
                            (torch.randn(3, 8, dtype=torch.float64),),
                            dynamic_shapes=({0: torch.export.Dim("B", min=1, max=64)},))
    cp = compile_program(prog, "cpu", "float32")
    cp([torch.randn(2, 8)])         # tapes are decided on the first call
    monkeypatch.setattr("truestar.compiler.cpu_tape.ENABLED", False)
    ref = compile_program(prog, "cpu", "float32")
    for b in (1, 3, 1, 3, 1, 3, 7):
        x = torch.randn(b, 8)
        assert torch.equal(cp([x])[0], ref([x])[0])
    kinds = sorted(type(t).__name__ for t in cp.plan._tapes.values())
    assert kinds.count("Tape") == 2


def test_tape_off_for_a_call_that_checks(monkeypatch):
    monkeypatch.setattr("truestar.compiler.cpu_tape.ENABLED", True)
    cp = compile_program(_prog(), "cpu", "float32", verify="all")
    x = torch.randn(5, 24)
    for _ in range(3):
        cp([x])
    assert not cp.plan._tapes


def test_concurrent_calls_keep_the_bits(monkeypatch):
    """Calls of one program from several threads at once (a tape's kept buffers serve one call at
    a time; the others take the ordinary loop) give the bits of single threaded calls."""
    import threading
    monkeypatch.setattr("truestar.compiler.cpu_tape.ENABLED", True)
    cp = compile_program(_prog(), "cpu", "float32")
    g = torch.Generator().manual_seed(7)
    xs = [torch.randn(5, 24, generator=g) for _ in range(8)]
    for x in xs[:3]:
        cp([x])                                  # verified call, then the tape is made
    assert any(type(t).__name__ == "Tape" for t in cp.plan._tapes.values())
    want = [_bits(cp([x])) for x in xs]          # single threaded
    bad = []

    def worker(k):
        for r in range(40):
            i = (k + r) % len(xs)
            got = _bits(cp([xs[i]]))
            if not all(torch.equal(a, b) for a, b in zip(want[i], got)):
                bad.append((k, r, i))
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad, bad[:5]


def test_lean_ops_read_a_constant_as_its_view_only_when_no_step_writes_its_slot():
    """cpu_tape._lean_ops: a template tensor no step writes is read as its numpy view found once
    (and checked on every replay); a slot a step writes is read from the call's values."""
    import types

    import numpy as np

    from truestar.compiler import cpu_tape as CT
    w, v = torch.randn(3, 4), torch.randn(3, 4)
    plan = types.SimpleNamespace(in_slots=[0], template=[None, w, v, None, None],
                                 steps=[types.SimpleNamespace(out=2), types.SimpleNamespace(out=3)])
    out = np.empty((3, 4), np.float32)
    tape = CT.Tape()
    kern = object()
    tape.ops = [(1, kern, [1, 2], (out, torch.from_numpy(out)), [], 3)]
    CT._lean_ops(tape, plan)
    assert [c[0] for c in tape.consts] == [1]
    op = tape.lean[0]
    assert op[0] == 1 and op[2][1] == 2 and op[2][0] is not None and op[2][0].ctypes.data == w.data_ptr()
    env = list(plan.template)
    assert CT.consts_hold(tape, env)
    env[1] = w.clone()
    assert not CT.consts_hold(tape, env)
