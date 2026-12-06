"""Checks beyond the first call, opt in (docs/VERIFY_COST.md, Projection checks): a hash compare of
every recomputed value on later calls (TRUESTAR_RECOMPUTE_HASH=1, TS1950) and canary hashes saved with
a training checkpoint and checked at load (TS1951, TS1952)."""

import copy

import pytest
import torch
import torch.nn as nn
from torch.export import Dim

from truestar import codes, ir
from truestar import train as T
from truestar.data.errors import DataError


def test_codes_registered():
    assert codes.CODES["TS1950"][1] == "recompute_hash_mismatch"
    assert codes.CODES["TS1951"][1] == "canary_mismatch"
    assert codes.CODES["TS1952"][1] == "canary_unavailable"
    from truestar.compiler import runtime as R
    assert R.RecomputeHashMismatchError.code == "TS1950"
    assert issubclass(R.RecomputeHashMismatchError, R.RecomputeMismatchError)


def test_value_hash_is_exact_on_bits():
    from truestar.compiler.runtime import value_hash
    a = torch.tensor([0.0, 1.0, float("nan")])
    b = a.clone()
    assert value_hash(a) == value_hash(b)
    b[0] = -0.0                     # equal as numbers, other bits
    assert value_hash(a) != value_hash(b)
    assert value_hash(a.reshape(3, 1)) != value_hash(a)
    assert value_hash(torch.tensor(1.5, dtype=torch.bfloat16)) != value_hash(torch.tensor(1.5))
    x = torch.randn(4, 5)
    assert value_hash(x.t()) == value_hash(x.t().contiguous())


# ----------------------------------------------------------------------------- recompute hashes


class TinyLM(nn.Module):
    def __init__(self, d=32, vocab=48):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(d, 2, 2 * d, dropout=0.0, batch_first=True)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        return self.head(self.layer(x))


def _recompute_program():
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    model = TinyLM().eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 32),), dynamic_shapes=({0: Dim("B", max=16)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    inputs = [torch.randn(4, 16, 32), torch.randint(0, 48, (4, 16))] + \
        [dict(model.named_parameters())[n].detach() for n in names]
    mp0 = compile_program(gp, "cpu", "float32").memory_plan({"B": 4})
    cp = compile_program(gp, "cpu", "float32", memory_budget=mp0.resident_bytes + int(mp0.peak_bytes * 0.8),
                         memory_dims={"B": 4}, recompute=True)
    return cp, inputs


@pytest.mark.slow
def test_recompute_hash_catches_a_corrupted_later_recompute(monkeypatch):
    """The first call compares every recomputed value bitwise (TS421); later calls compare nothing,
    so a recompute corrupted on a later call goes through. With TRUESTAR_RECOMPUTE_HASH=1 each later
    call compares a hash of the recomputed value's bits with the stored one's and raises TS1950."""
    from truestar.compiler import runtime as R
    monkeypatch.delenv("TRUESTAR_RECOMPUTE_HASH", raising=False)
    cp, inputs = _recompute_program()
    rec = [s for s in cp.plan.steps if isinstance(s, R.RecomputeStep)]
    assert rec, "the budget must make the plan recompute something"
    ref = cp(inputs)                                  # first call: the bitwise check
    hashed = []
    real_hash = R.value_hash
    monkeypatch.setattr(R, "value_hash", lambda t: hashed.append(1) or real_hash(t))
    out = cp(inputs)
    assert hashed == [] and all(torch.equal(a, b) for a, b in zip(ref, out))    # default: no hashing
    monkeypatch.setenv("TRUESTAR_RECOMPUTE_HASH", "1")
    out = cp(inputs)
    assert hashed and all(torch.equal(a, b) for a, b in zip(ref, out))          # same bits, hashes agree
    assert cp.plan.recompute_hashes >= len(rec)
    victim = next(s for s in rec if s.producer.kind == "kernel")
    run = victim.producer.run

    def corrupted(env, rt):
        s = victim.producer.in_slots[0]
        env[s] = env[s] * 1.5 + 0.25          # a stale or reused buffer handed to the recompute
        run(env, rt)
    monkeypatch.setattr(victim, "run", corrupted)
    monkeypatch.setenv("TRUESTAR_RECOMPUTE_HASH", "0")
    bad = cp(inputs)                                  # today: a later call returns the wrong result
    assert not all(torch.equal(a, b) for a, b in zip(ref, bad))
    monkeypatch.setenv("TRUESTAR_RECOMPUTE_HASH", "1")
    with pytest.raises(R.RecomputeHashMismatchError) as e:
        cp(inputs)
    assert "[TS1950]" in str(e.value) and e.value.stage == "recompute_hash"


# ----------------------------------------------------------------------------- checkpoint canaries


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 16)
        self.b = nn.Linear(16, 4)

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


def _trainer():
    torch.manual_seed(0)
    model = MLP().double().eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(4, 8, dtype=torch.float64),),
                            dynamic_shapes=({0: Dim("B", min=1, max=64)},))
    return T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), model), lr=1e-2)


def _batch(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(6, 8, generator=g, dtype=torch.float64), torch.randn(6, 4, generator=g, dtype=torch.float64)


def test_canary_saved_and_checked_at_load(tmp_path):
    tr = _trainer()
    for s in range(3):
        tr.train_step(*_batch(s))
    plain = tr.checkpoint_bytes()
    path = str(tmp_path / "c.tstar")
    tr.save(path, canary=_batch(99))
    assert tr.step_count == 3 and plain == tr.checkpoint_bytes()   # the canary step was not applied
    assert open(path, "rb").read() != plain                        # opt in: only then other bytes
    _, meta = T.checkpoint.loads(path)
    hashes = meta["canary"]["hashes"]
    assert {"loss", "grad_norm"} <= set(hashes) and len(hashes) >= 3 + len(tr.step_def.carried)
    other = _trainer()
    other.load(path, check_canary=True)
    assert other.step_count == 3 and all(torch.equal(other.state[n], tr.state[n]) for n in tr.state)
    # a checkpoint without a canary: check_canary refuses, the plain load still works
    plain_path = str(tmp_path / "p.tstar")
    tr.save(plain_path)
    with pytest.raises(DataError) as e:
        _trainer().load(plain_path, check_canary=True)
    assert e.value.code == "TS1952"
    _trainer().load(plain_path)


def test_canary_mismatch_names_the_layers(tmp_path, monkeypatch):
    """A step that computes one layer differently at load (here: the executor perturbs one output)
    is refused with TS1951 naming it, and nothing is loaded."""
    tr = _trainer()
    tr.train_step(*_batch(0))
    path = str(tmp_path / "c.tstar")
    tr.save(path, canary=_batch(5))
    other = _trainer()
    before = {n: t.clone() for n, t in other.state.items()}
    real = other._run
    target = 3 + list(other.step_def.carried).index("b.weight")

    def drift(inputs):
        outs = list(real(inputs))
        outs[target] = outs[target] + 2.0 ** -40     # one ulp scale change in one layer's new weight
        return outs
    monkeypatch.setattr(other, "_run", drift)
    with pytest.raises(DataError) as e:
        other.load(path, check_canary=True)
    assert e.value.code == "TS1951" and "b.weight" in str(e.value)
    assert other.step_count == 0 and all(torch.equal(before[n], other.state[n]) for n in before)


def test_canary_from_another_device_or_version_is_not_compared(tmp_path, monkeypatch):
    tr = _trainer()
    path = str(tmp_path / "c.tstar")
    tr.save(path, canary=_batch(1))
    import truestar
    monkeypatch.setattr(truestar, "__version__", "9.9.9")
    with pytest.raises(DataError) as e:
        _trainer().load(path, check_canary=True)
    assert e.value.code == "TS1952" and "9.9.9" in str(e.value)


CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_gpu_recompute_hash_on_a_cuda_program(monkeypatch):
    """The same check on a CUDA program (the hash reads each recomputed value back to the host)."""
    from truestar.compiler import compile_program, runtime as R
    torch.manual_seed(0)
    model = TinyLM().eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 32),), dynamic_shapes=({0: Dim("B", max=16)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    inputs = [torch.randn(4, 16, 32, device="cuda"), torch.randint(0, 48, (4, 16), device="cuda")] + \
        [dict(model.named_parameters())[n].detach().cuda() for n in names]
    mp0 = compile_program(gp, "cuda", "float32").memory_plan({"B": 4})
    # 0.9: at 0.8 the peak sits at the attention_grad library step, which recompute cannot shrink
    cp = compile_program(gp, "cuda", "float32", memory_budget=mp0.resident_bytes + int(mp0.peak_bytes * 0.9),
                         memory_dims={"B": 4}, recompute=True)
    ref = cp(inputs)
    monkeypatch.setenv("TRUESTAR_RECOMPUTE_HASH", "1")
    assert all(torch.equal(a, b) for a, b in zip(ref, cp(inputs)))
    victim = next(s for s in cp.plan.steps if isinstance(s, R.RecomputeStep) and s.producer.kind == "kernel")
    run = victim.producer.run

    def corrupted(env, rt):
        s = victim.producer.in_slots[0]
        env[s] = env[s] * 1.5 + 0.25
        run(env, rt)
    monkeypatch.setattr(victim, "run", corrupted)
    with pytest.raises(R.RecomputeHashMismatchError):
        cp(inputs)
