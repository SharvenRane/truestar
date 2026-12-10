"""Exact arithmetic equivalence (truestar.symeq, TS1570 to TS1572)."""

import pytest
import torch
import torch.nn.functional as F

from truestar import kernelcases as kb
from truestar.symeq import EQUIVALENT, NOT_EQUIVALENT, UNKNOWN, check_equivalence


def _case(name):
    return next(c for c in kb.cases() if c.name == name)


def _inputs(c):
    return c.make_inputs(c.dims, c.dtype, torch.Generator().manual_seed(0))


@pytest.mark.parametrize("name", ["mm_scale_1e-3_fp16", "mm_last_row_tile_scale_bf16",
                                  "mm_last_row_tile_scale_fp16"])
def test_below_resolution_faults_are_not_equivalent(name):
    """The documented false passes below dtype resolution: proved different, with a witness."""
    c = _case(name)
    r = check_equivalence(c.reference, c.candidate, _inputs(c))
    assert r.verdict == NOT_EQUIVALENT and r.code == "TS1570", r.reason
    w = r.witness
    assert w["reference_residue"] != w["candidate_residue"]
    if "tile" in name:  # only the last tile of 1024 rows
        assert w["element"][0] >= 3 * kb.TILE_ROWS
        assert w["elements_differing"] == kb.TILE_ROWS * 64


# Correct self set kernels whose agreement rests on a max taken in another grouping: symeq keeps
# selections uninterpreted, so the honest verdict is unknown (never "not equivalent").
SELECTION_REGROUPED = {"rowmax_blocks_fp32"}


@pytest.mark.parametrize("name", [c.name for c in kb.cases() if c.correct and c.name not in SELECTION_REGROUPED])
def test_correct_self_set_kernels_are_equivalent(name):
    c = _case(name)
    r = check_equivalence(c.reference, c.candidate, _inputs(c))
    assert r.verdict == EQUIVALENT and r.code == "TS1571", r.reason


@pytest.mark.parametrize("name", sorted(SELECTION_REGROUPED))
def test_correct_regrouped_max_is_unknown_never_different(name):
    c = _case(name)
    assert c.correct
    r = check_equivalence(c.reference, c.candidate, _inputs(c))
    assert r.verdict == UNKNOWN and "selection" in r.reason, (r.verdict, r.reason)


def _x(*shape, seed=0, dtype=torch.float32):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


# Correct rewrites a tolerance would accept and that must not be called different.
REWRITES = [
    ("division by 6 as multiplication by 1/6", lambda x: x / 6, lambda x: x * (1 / 6)),
    ("sigmoid as 1 / (1 + exp(-x))", torch.sigmoid, lambda x: 1 / (1 + torch.exp(-x))),
    ("tanh as 2 sigmoid(2x) - 1", torch.tanh, lambda x: 2 * torch.sigmoid(2 * x) - 1),
    ("silu as x sigmoid(x) in float32", F.silu, lambda x: (x.float() * torch.sigmoid(x.float()))
     .to(x.dtype)),
    ("logits minus a constant shift", lambda x: torch.softmax(x, -1),
     lambda x: torch.softmax(x - 3.0, -1)),
    ("softmax with the max as a running max", lambda x: torch.softmax(x, -1),
     lambda x: torch.exp(x - x.amax(-1, keepdim=True))
     / torch.exp(x - x.amax(-1, keepdim=True)).sum(-1, keepdim=True)),
    ("mean as sum over n", lambda x: x.mean(-1), lambda x: x.sum(-1) / x.shape[-1]),
    ("rsqrt as 1 / sqrt", lambda x: torch.rsqrt(x * x + 1), lambda x: 1 / torch.sqrt(x * x + 1)),
    ("square as pow 2", lambda x: x ** 2, lambda x: x * x),
    ("reversed reduction", lambda x: x.sum(-1), lambda x: x.flip(-1).cumsum(-1)[..., -1]),
]


@pytest.mark.parametrize("what,ref,cand", REWRITES, ids=[r[0] for r in REWRITES])
def test_correct_rewrites_are_equivalent(what, ref, cand):
    r = check_equivalence(ref, cand, (_x(8, 33),))
    assert r.verdict == EQUIVALENT, (what, r.reason)


def test_attention_scale_written_two_ways():
    """1 / sqrt(48) from the SDPA default and 48 ** -0.5 written by hand are the same number."""
    q, k, v = (_x(1, 2, 40, 48, seed=i) for i in range(3))

    def cand(q, k, v):
        s = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
        return torch.softmax(s, -1) @ v
    r = check_equivalence(F.scaled_dot_product_attention, cand, (q, k, v))
    assert r.verdict == EQUIVALENT, r.reason


def test_linear_and_im2col_convolution():
    x, w, b = _x(4, 16), _x(8, 16, seed=1), _x(8, seed=2)
    r = check_equivalence(F.linear, lambda x, w, b: x @ w.t() + b, (x, w, b))
    assert r.verdict == EQUIVALENT, r.reason
    img, ker = _x(2, 3, 9, 9), _x(5, 3, 3, 3, seed=3)

    def im2col(img, ker):
        cols = F.unfold(img, 3, padding=1)                       # (N, C*9, L)
        out = ker.reshape(5, -1) @ cols                          # (N, 5, L)
        return out.reshape(2, 5, 9, 9)
    r = check_equivalence(lambda i, k: F.conv2d(i, k, padding=1), im2col, (img, ker))
    assert r.verdict in (EQUIVALENT, UNKNOWN), r.reason


def test_constant_rounded_to_float32_is_not_equivalent():
    """x / 6 against x times a float32 rounded 1/6: a different function, though below fp32
    resolution (the Gimlet case)."""
    sixth = torch.tensor(1 / 6, dtype=torch.float32)
    r = check_equivalence(lambda x: x / 6, lambda x: x * sixth, (_x(4, 5),))
    assert r.verdict == NOT_EQUIVALENT, r.reason


def test_selections_are_uninterpreted():
    """relu and clamp_min(0) are the same selection; relu and (x + |x|) / 2 agree only through
    an identity of max, which the check does not know: UNKNOWN, not a false alarm."""
    r = check_equivalence(torch.relu, lambda x: x.clamp_min(0), (_x(4, 5),))
    assert r.verdict == EQUIVALENT, r.reason
    r = check_equivalence(torch.relu, lambda x: (x + x.abs()) / 2, (_x(4, 5),))
    assert r.verdict == UNKNOWN and r.code == "TS1572"
    assert "selection" in r.reason
    r = check_equivalence(lambda x: torch.relu(x) * 2, lambda x: torch.relu(x) * 3, (_x(4, 5),))
    assert r.verdict == UNKNOWN, r.reason  # differs only through a selection: no proof


def test_values_written_outside_aten_are_unknown():
    """A custom kernel writes its output without an ATen op (simulated through numpy)."""
    def cand(x):
        out = torch.empty_like(x)
        out.numpy()[...] = (x * 2).numpy()
        return out
    r = check_equivalence(lambda x: x * 2, cand, (_x(4, 5),))
    assert r.verdict == UNKNOWN and "outside any ATen op" in r.reason, r.reason


def test_bit_tricks_are_unknown():
    c = _case("mm_tf32_fp32")
    r = check_equivalence(c.reference, c.candidate, _inputs(c))
    assert r.verdict == UNKNOWN


def test_data_read_into_python_is_unknown():
    def cand(x):
        return x * 2 if float(x.sum()) > -1e9 else x
    r = check_equivalence(lambda x: x * 2, cand, (_x(3, 3),))
    assert r.verdict == UNKNOWN and "Python" in r.reason


def test_too_large_is_unknown():
    r = check_equivalence(torch.mm, torch.mm, (_x(64, 64), _x(64, 64)), max_macs=1000)
    assert r.verdict == UNKNOWN and "too large" in r.reason


def test_eval_batch_norm_module():
    ref = torch.nn.BatchNorm2d(3).eval()
    ref.running_mean.uniform_(-1, 1)
    ref.running_var.uniform_(0.5, 2)

    class Hand(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight, self.bias = ref.weight, ref.bias
            self.register_buffer("running_mean", ref.running_mean.clone())
            self.register_buffer("running_var", ref.running_var.clone())

        def forward(self, x):
            s = (self.running_var + 1e-5).rsqrt().reshape(1, -1, 1, 1)
            return (x - self.running_mean.reshape(1, -1, 1, 1)) * s * \
                self.weight.reshape(1, -1, 1, 1) + self.bias.reshape(1, -1, 1, 1)
    r = check_equivalence(ref, Hand().eval(), (_x(2, 3, 4, 4),))
    assert r.verdict == EQUIVALENT, r.reason
