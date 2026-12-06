"""The program's own float dtype comes from its weights, not from state inputs a module keeps in
another dtype (Falcon H1 CUDA cached decode, falcon_h1_step:%mul_7).

transformers' Falcon H1 keeps its SSM state in float32 in a float64 model. The step program of the
float64 test model reads two such states (524288 float32 elements) next to 296230 float64 weight
elements, so nominal_float took the step program as float32, and every float64 value in it became a
float64 island when compiled in float32: in_proj times mup_vector was a float64 kernel, checked at
1.25e-9, and its contraction ran on float32 tensor core free dots (4.3e-7 off on CUDA). The prefill
program (token ids in) had no island. The model here has the same shape of problem without
transformers: float64 weights, a larger float32 state input.
"""
import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler.lower import nominal_float

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class StateStep(nn.Module):
    """A projection scaled by a vector (in_proj times mup_vector) and a float32 state the step
    updates, as a recurrent cache does."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 96, bias=False)
        self.register_buffer("scale", torch.linspace(0.5, 1.5, 96).reshape(1, 1, 96))

    def forward(self, x, state):
        y = self.proj(x) * self.scale
        new = state * 0.5 + y.sum(-1, keepdim=True).unsqueeze(-1).to(state.dtype)
        return y, new


def _program():
    from torch.export import Dim
    m = StateStep().double().eval()
    B = Dim("B", min=1, max=64)
    x = torch.randn(3, 1, 32, dtype=torch.float64)
    st = torch.zeros(3, 1, 128, 64, dtype=torch.float32)      # 8192 float32 elements per row
    return m, ir.import_module(m, (x, st), dynamic_shapes=({0: B}, {0: B}))


def test_the_weights_decide_the_nominal_dtype_not_a_larger_float32_state():
    """Fail before: float32 (the state's 8192 elements outweigh 32 x 96 + 96 float64 elements)."""
    _, prog = _program()
    w64 = sum(v.type.shape[-2] * v.type.shape[-1] for v in prog.params
              if v.type.dtype == torch.float64 and len(v.type.shape) >= 2)
    assert w64 < 128 * 64, w64
    assert nominal_float(prog) == torch.float64


class NoWeights(nn.Module):
    def forward(self, a, b):
        return a * 2.0 + b.sum().double()


def test_a_program_without_weights_still_counts_its_inputs():
    prog = ir.import_module(NoWeights(), (torch.randn(64, 64, dtype=torch.float64), torch.randn(4)))
    assert not [v for v in prog.params if v.type.shape]
    assert nominal_float(prog) == torch.float64


@pytest.mark.parametrize("device", DEVICES)
def test_a_float64_model_with_a_float32_state_compiles_in_float32_without_islands(device):
    """Fail before: every float64 value of the program was a float64 island (report.islands), and
    on CUDA the island's contraction was refused by its own float64 check."""
    m, prog = _program()
    cp = compile_program(prog, device, "float32")
    assert cp.report.islands == [], cp.report.islands[:4]
    g = torch.Generator().manual_seed(1)
    x = torch.randn(3, 1, 32, generator=g, dtype=torch.float64)
    st = torch.randn(3, 1, 128, 64, generator=g, dtype=torch.float32)
    y, new = cp([x.to(device), st.to(device)])
    want_y, want_new = m(x, st.double())
    assert y.dtype == torch.float32
    assert float((y.double().cpu() - want_y).abs().max() / want_y.abs().max()) < 1e-5
    assert float((new.double().cpu() - want_new.double()).abs().max() / want_new.abs().max()) < 1e-5


# ----------------------------------------------------------------------------- a real float64 island


class Float64Projection(nn.Module):
    """A float32 model that projects in float64 on purpose (an explicit .double(), as rotary angles
    at long positions are): the product is a float64 island of the float32 program."""

    def __init__(self, k=32, n=96):
        super().__init__()
        self.proj = nn.Linear(k, n, bias=False)
        self.register_buffer("scale", torch.linspace(0.5, 1.5, n).reshape(1, 1, n))

    def forward(self, x):
        y = torch.nn.functional.linear(x.double(), self.proj.weight.double()) * self.scale.double()
        return y.float() + 1.0, y


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("rows", [3, 64])
def test_a_float64_island_contraction_computes_in_float64_on_cuda(rows):
    """Fail before: the Triton contraction converted the float64 operands to float32 and summed in
    float32, so the island kernel came back about 1e-7 off and its own float64 check refused it
    (ProgramMismatchError). After: float64 dots and accumulator, inside the float64 bound."""
    from torch.export import Dim
    torch.manual_seed(0)
    m = Float64Projection().eval()
    B = Dim("B", min=1, max=256)
    prog = ir.import_module(m, (torch.randn(3, 1, 32),), dynamic_shapes=({0: B},))
    assert nominal_float(prog) == torch.float32
    cp = compile_program(prog, "cuda", "float32")
    assert cp.report.islands, "the float64 product must be an island of the float32 program"
    g = torch.Generator().manual_seed(2)
    x = torch.randn(rows, 1, 32, generator=g)
    y32, y64 = cp([x.cuda()])
    _, want = m(x)
    assert y64.dtype == torch.float64
    err = float((y64.cpu() - want).abs().max() / want.abs().max())
    assert err < 1e-13, err
    again = cp([x.cuda()])
    assert torch.equal(again[1], y64) and torch.equal(again[0], y32)
