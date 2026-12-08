"""Item 10 (cross machine attestation): a training record binds to what the step computes, not to the
traced provenance of its import, and the verifier recomputes from the record's own inputs.

At fbf8d64c a same_bits AdamW record made under torch 2.11 (L40S, RTX 5070 Ti: step program b6db7a96)
was refused on the A10G (torch 2.14.1: 7436fd6f) with TS1388 before a bit was compared. The two imports
differ only in the source text of 4 nodes (torch's activation.py moved Tanh.forward from line 432 to
433). These tests rewrite that text the same way on the CPU. Imports are inside each test so the file
runs unchanged at fbf8d64c, where the semantic hash does not exist and the provenance change refuses.
"""
import copy
import dataclasses
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _moved(prog):
    """``prog`` as another torch release imports it: the traced line numbers moved, nothing else."""
    out = copy.copy(prog)
    nodes = []
    for n in prog.nodes:
        if n.source and not n.source.startswith("truestar."):
            n = dataclasses.replace(n, source=n.source.replace(".py:", ".py:1"))
        nodes.append(n)
    out.nodes = nodes
    return out


def _step(moved=False, weight_decay=None):
    from torch.export import Dim
    from truestar import ir, train as T
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).to(torch.float64)
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 6, dtype=torch.float64),),
                            dynamic_shapes=({0: Dim("B", min=1, max=64)},))
    if moved:
        prog = _moved(prog)
    opt = T.AdamW(1e-2) if weight_decay is None else T.AdamW(1e-2, weight_decay=weight_decay)
    return T.Trainer(T.build_train_step(prog, T.MSE(), opt, model), lr=1e-2)


def _batches(n):
    g = torch.Generator().manual_seed(7)
    return [(torch.randn(8, 6, generator=g, dtype=torch.float64), torch.randn(8, 3, generator=g, dtype=torch.float64))
            for _ in range(n)]


def test_semantic_hash_ignores_only_traced_provenance():
    from truestar.ir import serialize
    a, b = _step(), _step(moved=True)
    pa, pb = a.step_def.program, b.step_def.program
    assert serialize.program_hash(pa) != serialize.program_hash(pb)      # the full hash names the provenance
    assert serialize.semantic_hash(pa) == serialize.semantic_hash(pb)
    # what the step computes still counts: an optimizer constant, and a Truestar marker source
    assert serialize.semantic_hash(_step(weight_decay=0.5).step_def.program) != serialize.semantic_hash(pa)
    pc = copy.copy(pa)
    i = next(i for i, n in enumerate(pa.nodes) if n.source.startswith("truestar."))
    pc.nodes = list(pa.nodes)
    pc.nodes[i] = dataclasses.replace(pa.nodes[i], source="truestar.train something else")
    assert serialize.semantic_hash(pc) != serialize.semantic_hash(pa)


def test_checkpoint_loads_across_provenance_and_keeps_bits():
    """Fails at fbf8d64c with TS1388 (the A10G refusal), passes after."""
    a, b = _step(), _step(moved=True)
    for x, y in _batches(3):
        a.train_step(x, y)
    b.load(a.checkpoint_bytes())
    for x, y in _batches(6)[3:]:
        ra, rb = a.train_step(x, y), b.train_step(x, y)
        assert float(ra.loss).hex() == float(rb.loss).hex()
    for n in a.step_def.carried:
        assert torch.equal(a.state[n].view(-1).view(torch.uint8), b.state[n].view(-1).view(torch.uint8)), n


def test_other_step_still_refused():
    from truestar.data.errors import DataError
    a = _step()
    a.train_step(*_batches(1)[0])
    with pytest.raises(DataError) as e:
        _step(weight_decay=0.5).load(a.checkpoint_bytes())
    assert e.value.code == "TS1388"


def test_checkpoint_without_semantic_hash_keeps_the_full_hash_check():
    """A checkpoint written before the semantic hash existed loads only into the very same program."""
    from truestar.data.errors import DataError
    from truestar.train import checkpoint as ckpt
    a = _step()
    a.train_step(*_batches(1)[0])
    t, m = ckpt.loads(a.checkpoint_bytes())
    m.pop("step_semantic_hash")
    old = ckpt.dumps(t, m)
    _step().load(old)
    with pytest.raises(DataError) as e:
        _step(moved=True).load(old)
    assert e.value.code == "TS1388"


def _script():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import attest_cross_machine as A
    return A


def _record(tmp_path, A, steps=6):
    from truestar.cli import main as cli
    key = str(tmp_path / "signer")
    assert cli(["attest", "keygen", "-o", key]) == 0
    out = str(tmp_path / "runA")
    assert A.main(["record", "--out", out, "--device", "cpu", "--key", key, "--steps", str(steps), "--k", "3"]) == 0
    return out, key


def _verify(A, out, key, steps=6):
    return A.main(["verify", "--run", out, "--device", "cpu", "--pubkey", key + ".pub", "--steps", str(steps),
                   "--k", "3", "--nonce", "00" * 16])


def test_verify_accepts_a_record_from_another_import(tmp_path, monkeypatch, capsys):
    """Record, then verify with a step imported as another torch release imports it. Fails at
    fbf8d64c (TS1388 in Trainer.load), passes after with every bit compared."""
    A = _script()
    out, key = _record(tmp_path, A)
    capsys.readouterr()
    real = A.ir.import_module
    monkeypatch.setattr(A.ir, "import_module", lambda *a, **k: _moved(real(*a, **k)))
    assert _verify(A, out, key) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["passed"] and d["checkpoint_bits_equal"] and d["recompute_first_mismatch"] is None
    assert d["checkpoint_differences"] == []


def test_verify_refuses_a_flipped_bit_and_another_step(tmp_path, monkeypatch, capsys):
    A = _script()
    from truestar import attest
    from truestar.train import checkpoint as ckpt
    out, key = _record(tmp_path, A)
    assert _verify(A, out, key) == 0
    # the prover signs a checkpoint with one bit flipped: the recompute catches it
    p = os.path.join(out, "checkpoint_6.bin")
    t, m = ckpt.loads(open(p, "rb").read())
    w = t["2.weight"].clone()
    w.view(-1).view(torch.int64)[3] ^= 1
    t["2.weight"] = w
    open(p, "wb").write(ckpt.dumps(t, m))
    env = attest.wrap(os.path.join(out, "challenge.json"), open(key).read(),
                      artifacts=[p, os.path.join(out, "record.json"),
                                 os.path.join(out, "run", "branches", "main", "log.jsonl")])
    attest.save(env, os.path.join(out, "challenge.dsse.json"))
    capsys.readouterr()
    assert _verify(A, out, key) == 1
    d = json.loads(capsys.readouterr().out)
    assert not d["passed"] and d["checkpoint_differences"] == ["2.weight"]
    # another step (an optimizer constant differs): refused before anything runs
    real = A.T.AdamW
    monkeypatch.setattr(A.T, "AdamW", lambda lr: real(lr, weight_decay=0.5))
    assert _verify(A, out, key) == 1
    d = json.loads(capsys.readouterr().out)
    assert "step_semantic_hash" in d["refused"] and "challenge_passed" not in d


def test_same_bits_record_needs_a_gpu_engine(tmp_path):
    """A GPU same_bits record names its contract; the CPU reference cannot claim it."""
    A = _script()
    with pytest.raises(SystemExit):
        A._trainer("cpu", True)
    assert A._contract("cuda", True) != A._contract("cpu", False)
