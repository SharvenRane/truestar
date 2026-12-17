"""CompiledTrainStep(repeat=N): N steps per call, recorded in one CUDA graph with graph=True.

The rule under test: every step of a repeat call launches the kernels of a single step on the values
the previous step left, so N steps of one call equal N calls of a repeat=1 step bit for bit (params,
optimizer state, the step count and the last step's loss), on the plain path and on the graph path,
with the same batch for every step or a stacked batch (step k reads [k]) and per step learning rates.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.train.compiled import CompiledTrainStep

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _mlp(dims=(32, 64, 64, 10)):
    torch.manual_seed(0)
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers).eval()


def _step(model, opt, **kw):
    d = model[0].in_features
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, d),), dynamic_shapes=({0: Dim("B", max=128)},))
    return T.build_train_step(prog, T.CrossEntropy(), opt, params=model, **kw)


def _batch(n=16, d=32, classes=10, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g), torch.randint(0, classes, (n,), generator=g)


def _bits(t):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _same_state(a: CompiledTrainStep, b: CompiledTrainStep):
    sa, sb = a.carried_state(), b.carried_state()
    assert sorted(sa) == sorted(sb)
    for n in sa:
        assert sa[n].dtype == sb[n].dtype and sa[n].shape == sb[n].shape, n
        assert torch.equal(_bits(sa[n]), _bits(sb[n])), n


def _opt(kind):
    return T.AdamW(1e-3, weight_decay=0.01) if kind == "adamw" else T.SGD(1e-3, momentum=0.9)


def test_repeat_must_be_a_positive_int():
    step = _step(_mlp(), _opt("sgd"))
    for bad in (0, -1, 2.0, True, "4"):
        with pytest.raises(ValueError, match="TS1811"):
            CompiledTrainStep(step, "cpu", repeat=bad)


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_plain_repeat_equals_single_steps_bit_for_bit(opt):
    model = _mlp()
    one = CompiledTrainStep(_step(model, _opt(opt)), "cpu")
    rep = CompiledTrainStep(_step(model, _opt(opt)), "cpu", repeat=4)
    x, y = _batch()
    for _ in range(8):
        la = one(x, y, lr=1e-3)
    for _ in range(2):
        lb = rep(x, y, lr=1e-3)
    assert torch.equal(_bits(la[0]), _bits(lb[0]))
    _same_state(one, rep)


def test_plain_repeat_stacked_batch_and_per_step_lr():
    model = _mlp()
    one = CompiledTrainStep(_step(model, _opt("adamw")), "cpu")
    rep = CompiledTrainStep(_step(model, _opt("adamw")), "cpu", repeat=4)
    bs = [_batch(seed=k) for k in range(4)]
    lrs = [1e-2, 5e-3, 2e-3, 1e-3]
    for (x, y), lr in zip(bs, lrs):
        la = one(x, y, lr=lr)
    xs, ys = torch.stack([b[0] for b in bs]), torch.stack([b[1] for b in bs])
    lb = rep(xs, ys, lr=lrs)
    assert torch.equal(_bits(la[0]), _bits(lb[0]))
    _same_state(one, rep)


def test_repeat_refuses_a_batch_or_lr_of_another_shape():
    rep = CompiledTrainStep(_step(_mlp(), _opt("sgd")), "cpu", repeat=4)
    x, y = _batch()
    with pytest.raises(TypeError, match="TS1811"):
        rep(torch.stack([x] * 3), y, lr=1e-3)           # leading dim 3, not 4
    with pytest.raises(TypeError, match="TS1811"):
        rep(x[None, None], y, lr=1e-3)                  # rank 4
    with pytest.raises(TypeError, match="TS1811"):
        rep(x, y, lr=[1e-3] * 3)


# ------------------------------------------------------------------------------------------ CUDA


def _cuda_pair(opt, n, branched, **kw):
    """(single step, repeat=n graph step) of the S6 training MLP 256-512-512-10, float32."""
    model = _mlp((256, 512, 512, 10))
    one = CompiledTrainStep(_step(model, _opt(opt), **kw), "cuda", "float32")
    rep = CompiledTrainStep(_step(model, _opt(opt), **kw), "cuda", "float32", graph=True, repeat=n,
                            branched=branched)
    return one, rep


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("branched", [None, False])
def test_graph_repeat_equals_single_steps_bit_for_bit_cuda(opt, branched):
    """Fails before (no repeat): 4 calls of a repeat=10 graph step (2 plain warmup calls, the
    capture call, one replay) leave the bits of 40 single plain steps, same batch every step, as
    the S6 rows run it."""
    torch.backends.cuda.matmul.allow_tf32 = False
    n = 10
    one, rep = _cuda_pair(opt, n, branched)
    x, y = _batch(64, 256, seed=8)
    x, y = x.cuda(), y.cuda()
    for _ in range(4 * n):
        la = one(x, y, lr=1e-3)
    for _ in range(4):
        lb = rep(x, y, lr=1e-3)
    torch.cuda.synchronize()
    assert rep._g is not None and set(rep.bound_batch) == set(rep.step_def.batch_inputs)
    assert torch.equal(_bits(la[0]), _bits(lb[0]))
    _same_state(one, rep)
    # one more replay: still the same as ten more single steps
    for _ in range(n):
        la = one(x, y, lr=1e-3)
    lb = rep(x, y, lr=1e-3)
    assert torch.equal(_bits(la[0]), _bits(lb[0]))
    _same_state(one, rep)


@gpu
def test_graph_repeat_stacked_batches_and_lr_schedule_cuda():
    """Stacked batches (step k reads [k]), refilled in place between calls (the graph reads them
    where they are), and a per step learning rate: equal to single steps on the same slices."""
    torch.backends.cuda.matmul.allow_tf32 = False
    n = 5
    one, rep = _cuda_pair("adamw", n, None)
    xs = torch.empty(n, 64, 256, device="cuda")
    ys = torch.empty(n, 64, dtype=torch.int64, device="cuda")
    for call in range(4):
        bs = [_batch(64, 256, seed=100 * call + k) for k in range(n)]
        lrs = [1e-3 * (1 + call + k) / 8 for k in range(n)]
        for (x, y), lr in zip(bs, lrs):
            la = one(x.cuda(), y.cuda(), lr=lr)
        xs.copy_(torch.stack([b[0] for b in bs]))
        ys.copy_(torch.stack([b[1] for b in bs]))
        lb = rep(xs, ys, lr=lrs)
        assert torch.equal(_bits(la[0]), _bits(lb[0])), call
        _same_state(one, rep)
    assert rep._g is not None and set(rep.bound_batch) == set(rep.step_def.batch_inputs)


@gpu
def test_graph_repeat_mixed_precision_and_weight_copies_cuda():
    """A bfloat16 policy step (float32 master weights, 16 bit weight copies carried): repeat=6 graph
    calls equal single steps bit for bit."""
    n = 6
    model = _mlp((256, 512, 512, 10))
    amp = dict(amp=T.AutocastPolicy.cuda(torch.bfloat16))
    one = CompiledTrainStep(_step(model, _opt("adamw"), **amp), "cuda")
    rep = CompiledTrainStep(_step(model, _opt("adamw"), **amp), "cuda", graph=True, repeat=n)
    x, y = _batch(64, 256, seed=3)
    x, y = x.cuda(), y.cuda()
    for _ in range(4 * n):
        la = one(x, y, lr=1e-3)
    for _ in range(4):
        lb = rep(x, y, lr=1e-3)
    assert rep._g is not None
    assert torch.equal(_bits(la[0]), _bits(lb[0]))
    _same_state(one, rep)


@gpu
def test_graph_repeat_keeps_the_stochastic_rounding_key_schedule_cuda():
    """weights="bfloat16_sr": step k of the run rounds with call_key(sr_seed, k) whether the steps
    come one per call or n per call."""
    n = 4
    model = _mlp((256, 512, 512, 10))
    kw = dict(amp=T.AutocastPolicy.cuda(torch.bfloat16), weights="bfloat16_sr", sr_seed=11)
    one = CompiledTrainStep(_step(model, _opt("adamw"), **kw), "cuda")
    rep = CompiledTrainStep(_step(model, _opt("adamw"), **kw), "cuda", graph=True, repeat=n)
    x, y = _batch(64, 256, seed=4)
    x, y = x.cuda(), y.cuda()
    for _ in range(4 * n):
        la = one(x, y, lr=1e-3)
    for _ in range(4):
        lb = rep(x, y, lr=1e-3)
    assert rep._g is not None
    assert torch.equal(_bits(la[0]), _bits(lb[0]))
    _same_state(one, rep)
