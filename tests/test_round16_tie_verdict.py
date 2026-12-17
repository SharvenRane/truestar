
"""The noise verdict's 16 bit rounding decisions (0.6, local_agents/DONE_06_L9.md, Muon on arm64).

A cast of a float32 value to bfloat16 or float16 picks a grid point. A correct float32 operand within
rounding noise of the edge of a point's interval (the midpoint, between two neighbours) may pick
another point than float64's operand, and every later value then moves by 16 bit steps (a Muon Newton
Schulz step was refused end to end, %sub_7 3e-4 against 1.9e-6, while every region matched its own
reference). The verified call records the run's pick, and _noise_flip judges it like a comparison:
within NOISE_FACTOR times the float32 evaluation's noise (relative to the operand's rms) of the edge
of the picked value's interval it is a near tie (named, replayed), farther it is refused. These tests
feed _noise_flip directly, as the topk and max pool tie tests do."""

import pytest
import torch

from truestar.compiler import compile_program
from truestar.compiler import runtime as R
from truestar.compiler.runtime import ProgramMismatchError
from truestar.ir.core import Builder

BF16_STEP = 2.0 ** -7          # bfloat16 spacing in [1, 2)


def _adjudicate(x64, x32, nat, got, dtype=torch.bfloat16):
    b = Builder("round16_adj")
    x = b.input("x", torch.float32, tuple(x64.shape))
    y = b.op("cast", x, dtype=dtype)
    prog = b.build([b.op("cast", y, dtype=torch.float32)])
    cp = compile_program(prog, "cpu", "float32")
    n = next(nd for nd in prog.nodes if nd.op == "cast" and nd.attrs.get("dtype") == dtype)
    assert R._round16(n)
    o = n.outputs[0]
    return cp._noise_flip(n, {id(o): got}, {id(n.inputs[0]): x64, id(o): nat}, {id(n.inputs[0]): x32}, {})


def _row(mid_offset):
    """Eight operands near 1.5, the first at ``mid_offset`` above the midpoint 1.5 + 2^-8 between the
    bfloat16 neighbours 1.5 and 1.5 + 2^-7; float64 rounds it up."""
    x64 = torch.full((8,), 1.25, dtype=torch.float64)
    x64[0] = 1.5 + BF16_STEP / 2 + mid_offset
    return x64


def test_a_pick_across_the_midpoint_within_float32_noise_is_a_near_tie():
    x64 = _row(2.0 ** -20)
    x32 = x64.clone()
    x32[3] += 2.0 ** -20                      # the float32 evaluation's noise elsewhere in the tensor
    nat = x64.to(torch.bfloat16).to(torch.float64)
    got = nat.clone()
    got[0] = 1.5                              # this run's operand was just below the midpoint
    f = _adjudicate(x64, x32, nat, got)
    assert f is not None and f["near"] and f["count"] == 1 and f["at"] == [0], f


def test_a_pick_farther_from_the_midpoint_than_the_noise_is_refused():
    x64 = _row(2.0 ** -12)                    # 2^-12 above the midpoint: far beyond 8x the noise
    x32 = x64.clone()
    x32[3] += 2.0 ** -20
    nat = x64.to(torch.bfloat16).to(torch.float64)
    got = nat.clone()
    got[0] = 1.5
    f = _adjudicate(x64, x32, nat, got)
    assert f is not None and not f["near"], f


def test_a_pick_two_steps_away_beyond_the_noise_is_refused():
    x64 = _row(2.0 ** -20)
    x32 = x64.clone()
    x32[3] += 2.0 ** -20
    nat = x64.to(torch.bfloat16).to(torch.float64)
    got = nat.clone()
    got[0] = 1.5 - BF16_STEP                  # two steps from float64's pick, 2^-7 against noise 2^-20
    f = _adjudicate(x64, x32, nat, got)
    assert f is not None and not f["near"], f


def test_the_same_picks_and_two_nans_are_no_decision():
    x64 = _row(2.0 ** -20)
    x64[5] = float("nan")
    nat = x64.to(torch.bfloat16).to(torch.float64)
    assert _adjudicate(x64, x64.clone(), nat, nat.clone()) is None


@pytest.mark.parametrize("attrs", [{"toward_zero": True}])
def test_an_emulated_rounding_is_not_a_decision(attrs):
    b = Builder("round16_emul")
    x = b.input("x", torch.float32, (4,))
    y = b.op("cast", x, dtype=torch.bfloat16, **attrs)
    prog = b.build([y])
    assert not R._round16(next(nd for nd in prog.nodes if nd.op == "cast"))


def test_a_cast_between_16_bit_formats_or_from_an_integer_is_not_a_decision():
    b = Builder("round16_other")
    h = b.input("h", torch.float16, (4,))
    i = b.input("i", torch.int32, (4,))
    prog = b.build([b.op("cast", h, dtype=torch.bfloat16), b.op("cast", i, dtype=torch.bfloat16)])
    assert not any(R._round16(nd) for nd in prog.nodes)


def test_far_round16_flips_are_refused_by_name():
    """_refuse_far_flips raises for a far 16 bit pick as for any far decision."""
    x64 = _row(2.0 ** -12)
    nat = x64.to(torch.bfloat16).to(torch.float64)
    got = nat.clone()
    got[0] = 1.5
    f = _adjudicate(x64, x64.clone(), nat, got)
    b = Builder("round16_far")
    x = b.input("x", torch.float32, (8,))
    cp = compile_program(b.build([b.op("cast", x, dtype=torch.bfloat16)]), "cpu", "float32")
    rt = type("RT", (), {"stats": {"max_error": 0.0, "checks": 1}})()
    with pytest.raises(ProgramMismatchError):
        cp._refuse_far_flips([f], rt)


def test_a_tiny_element_is_judged_by_the_noise_of_its_tensor_not_by_its_own_grid_step():
    """y = x / ||x|| in Muon: an element 1e-6 of the rms has a bfloat16 step far below the float32
    error of the elements around it, so a correct float32 operand can round to a value several of
    its own steps from float64's. The margin is the distance to the edge of the picked value's
    interval, relative to the rms, as for a comparison (measured on the Graviton Muon inputs)."""
    x64 = torch.full((8,), 1.25, dtype=torch.float64)
    x64[0] = -1.1101e-06
    x32 = x64.clone()
    x32[3] += 2.0 ** -20
    nat = x64.to(torch.bfloat16).to(torch.float64)
    got = nat.clone()
    got[0] = float(torch.nextafter(torch.nextafter(nat[0:1].to(torch.bfloat16), torch.tensor([-1.0], dtype=torch.bfloat16)),
                                   torch.tensor([-1.0], dtype=torch.bfloat16)).double())
    f = _adjudicate(x64, x32, nat, got)
    assert f is not None and f["near"] and f["count"] == 1, f


def test_a_value_off_the_grid_is_no_pick():
    x64 = _row(2.0 ** -20)
    x32 = x64.clone()
    x32[3] += 2.0 ** -20
    nat = x64.to(torch.bfloat16).to(torch.float64)
    got = nat.clone()
    got[0] = 1.5 + 2.0 ** -20                 # not a bfloat16 value
    f = _adjudicate(x64, x32, nat, got)
    assert f is not None and not f["near"], f
