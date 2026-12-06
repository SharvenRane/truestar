"""Sort and argsort orders are decisions: the first call check judges them like topk routes.

Two values within rounding of each other may come out in either order: the float32 run and the
float64 reference disagree on a near tie without either being wrong. A near tie flip is accepted and
named; a far flip (a wrong order, a kernel bug) is refused.
"""
import pytest
import torch

from truestar import ir
from truestar.compiler import compile_program

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
F32 = torch.float32
U = 2.0 ** -23                         # one float32 unit in the last place at 1.0


def _prog(op, n=4):
    b = ir.Builder(f"{op}_tie")
    x = b.input("x", F32, (2, n))
    y = b.input("y", F32, (2, n))
    h = b.op("add", x, y)              # float32 rounds 1 + 1.4u and 1 + 1.2u to the same 1 + u
    v, i = b.op_multi("sort", h, dim=-1, descending=False, stable=True)
    return b.build([v, i] if op == "sort" else [i])   # argsort imports onto the index output of sort


def _near_tie_inputs():
    x = torch.tensor([[1.0, 1.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=F32)
    y = torch.tensor([[1.4 * U, 1.2 * U, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=F32)
    return x, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", ["sort", "argsort"])
def test_a_near_tie_flipped_by_rounding_is_accepted_and_named(device, op):
    prog = _prog(op)
    x, y = _near_tie_inputs()
    ref = ir.run(prog, x.double(), y.double())
    idx_ref = ref[-1]
    assert idx_ref[0, :2].tolist() == [1, 0]          # float64: 1 + 1.2u < 1 + 1.4u
    cp = compile_program(prog, device, "float32")
    outs = cp([x.to(device), y.to(device)])
    assert outs[-1].cpu()[0, :2].tolist() == [0, 1]   # float32: a tie, the stable order keeps 0 first
    assert any(t.get("op") in ("sort", "argsort") for t in cp.near_ties), cp.near_ties


def _adjudicate(x64, x32, nat, got):
    """CompiledProgram._noise_flip on one sort node, fed the float64 and float32 scores and the two
    orders directly: what the end to end verdict decides for a run that took ``got`` where float64
    took ``nat``. (A wrong order made by the device sort itself is caught earlier, by the region check
    of its step; this reaches the adjudicator that judges orders taken on rounded scores.)"""
    b = ir.Builder("sort_adj")
    x = b.input("x", torch.float64, tuple(x64.shape))
    v, i = b.op_multi("sort", x, dim=-1, descending=False, stable=True)
    prog = b.build([v, i])
    cp = compile_program(prog, "cpu", "float32")
    n = next(nd for nd in prog.nodes if nd.op == "sort")
    o = n.outputs[1]
    cap64 = {id(n.inputs[0]): x64, id(o): nat}
    cap32 = {id(n.inputs[0]): x32}
    return cp._noise_flip(n, {id(o): got}, cap64, cap32, {})


def test_a_large_imprecise_value_does_not_widen_the_band_of_two_small_ones():
    """Review 11-30: the band was the row's largest float32 error, so the 1e6 entry (its float32
    evaluation 1 off) let 1 and 3, three times apart and computed exactly, come out swapped. Each
    place is now judged by its own two values' errors."""
    x64 = torch.tensor([[1e6, 1.0, 3.0, 0.5]], dtype=torch.float64)
    x32 = x64.clone()
    x32[0, 0] += 1.0                                   # the large value's own rounding
    nat = torch.tensor([[3, 1, 2, 0]])                 # float64: 0.5, 1, 3, 1e6
    got = torch.tensor([[3, 2, 1, 0]])                 # planted: 3 before 1
    f = _adjudicate(x64, x32, nat, got)
    assert f is not None and not f["near"], f


def test_a_sort_whose_indices_are_not_a_permutation_is_refused():
    x64 = torch.tensor([[1e6, 1.0, 3.0, 0.5]], dtype=torch.float64)
    nat = torch.tensor([[3, 1, 2, 0]])
    for got in (torch.tensor([[3, 1, 1, 0]]), torch.tensor([[3, 1, 2, 7]])):   # duplicate, out of range
        f = _adjudicate(x64, x64.clone(), nat, got)
        assert f is not None and not f["near"] and "permutation" in f.get("detail", ""), f


def test_a_true_near_tie_is_still_near_with_a_large_value_in_the_row():
    u = 2.0 ** -23
    x64 = torch.tensor([[1e6, 1.0 + 1.4 * u, 1.0 + 1.2 * u, 0.5]], dtype=torch.float64)
    x32 = torch.tensor([[1e6 + 1.0, 1.0 + u, 1.0 + u, 0.5]], dtype=torch.float64)
    nat = torch.tensor([[3, 2, 1, 0]])
    got = torch.tensor([[3, 1, 2, 0]])
    f = _adjudicate(x64, x32, nat, got)
    assert f is not None and f["near"], f
