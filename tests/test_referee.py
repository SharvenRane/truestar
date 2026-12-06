"""CPU referee (docs/REFEREE.md): a cheating worker is named by bisection plus a one op CPU rerun,
an honest one is never blamed, and a GPU trace equals the CPU trace bit for bit."""

import pytest
import torch

from truestar import referee as R
from truestar.fingerprint.models import portable_normal


@pytest.fixture(scope="module")
def setup():
    prog = R.demo_program()
    x = {"x": portable_normal(0, 0, (64, 1000)) * 3}
    return prog, x, R.trace(prog, x, "cpu")


def _flip(at):
    def t(i, y):
        if i != at:
            return y
        y = y.clone()
        y.reshape(-1).view(torch.int32)[7] ^= 1  # one ulp of one element: no tolerance would see it
        return y
    return t


def test_honest_traces_agree(setup):
    prog, x, honest = setup
    again = R.trace(prog, x, "cpu")
    assert again.root == honest.root
    assert R.dispute(prog, honest, again, x).wrong == "none"


@pytest.mark.parametrize("at", [0, 1, 2, 3])
def test_cheating_claimer_is_named_at_its_op(setup, at):
    """Fail before: the cheat is one ulp in one element, well inside any allclose tolerance
    (checked below). Pass after: the referee names the claimer and the exact op."""
    prog, x, honest = setup
    cheat = R.trace(prog, x, "cpu", tamper=_flip(at))
    y_h, y_c = honest.values[prog.ops[at].writes], cheat.values[prog.ops[at].writes]
    assert torch.allclose(y_h, y_c, rtol=1e-5, atol=1e-6)
    v = R.dispute(prog, cheat, honest, x)
    assert (v.op_index, v.wrong) == (at, "claimer")
    assert v.rounds <= 2 and v.hashes_exchanged < 80  # bisection plus the producer segment checks
    # and the challenger role: a cheating challenger is named, the honest claimer is not
    v2 = R.dispute(prog, honest, cheat, x)
    assert (v2.op_index, v2.wrong) == (at, "challenger")


def test_forged_leaf_fails_merkle_proof(setup):
    prog, x, honest = setup
    cheat = R.trace(prog, x, "cpu", tamper=_flip(2))
    cheat.leaves[1] = "0" * 64  # revealed leaf no longer matches the committed root
    v = R.dispute(prog, cheat, honest, x)
    assert v.wrong == "claimer" and "Merkle" in v.detail


def test_merkle_proofs():
    leaves = [f"{i:064x}" for i in range(7)]
    root = R.merkle_root(leaves)
    for i in range(7):
        assert R.verify_proof(root, leaves[i], R.merkle_proof(leaves, i))
    assert not R.verify_proof(root, "f" * 64, R.merkle_proof(leaves, 3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_claim_equals_cpu_referee(setup):
    """The property the referee rests on: a GPU worker's trace equals the CPU trace bit for bit,
    and a GPU worker that cheats is named by the CPU referee."""
    prog, x, honest = setup
    gpu = R.trace(prog, x, "cuda:0")
    assert [r["out"] for r in gpu.records] == [r["out"] for r in honest.records]
    assert gpu.root == honest.root
    bad = R.trace(prog, x, "cuda:0", tamper=_flip(1))
    v = R.dispute(prog, bad, honest, x)
    assert (v.op_index, v.wrong) == (1, "claimer")
    print("REFEREE_GPU", torch.cuda.get_device_name(0), v.text())


# ---------------------------------------------------------------- review fixes adversarial cases

from truestar.referee import core as C  # noqa: E402


def _recommit(tr, prog, x, records):
    """A trace whose leaves and root are rebuilt from ``records`` (a self consistent forgery)."""
    prev, leaves = C.start_hash(prog, x), []
    for i, r in enumerate(records):
        prev = C._leaf_hash(prev, i, r["op"], r["in"], r["out"])
        leaves.append(prev)
    return R.Trace(tr.device, [dict(r) for r in records], leaves, R.merkle_root(leaves), dict(tr.values))


def test_revealed_record_must_rebuild_committed_leaf(setup):
    """H1 (probe A): the claimer commits a cheat at op 2, then reveals the honest record. Before:
    "wrong: none" with differing roots."""
    prog, x, honest = setup
    cheat = R.trace(prog, x, "cpu", tamper=_flip(2))
    liar = R.Trace(cheat.device, [dict(r) for r in honest.records], cheat.leaves, cheat.root, dict(honest.values))
    v = R.dispute(prog, liar, honest, x)
    assert v.wrong == "claimer" and "rebuild" in v.detail


def test_garbage_leaf_in_one_op_program_is_not_none():
    """H2 (probe B): one op, honest records, one garbage leaf. Before: "none"."""
    full = R.demo_program()
    prog = R.Program(full.ops[:1], full.inputs)
    x = {"x": portable_normal(0, 0, (8, 1000))}
    honest = R.trace(prog, x, "cpu")
    bad = R.Trace("cpu", [dict(r) for r in honest.records], ["0" * 64], R.merkle_root(["0" * 64]), dict(honest.values))
    v = R.dispute(prog, bad, honest, x)
    assert v.wrong == "claimer"


def test_false_input_hashes_blame_only_their_author(setup):
    """H3 (probe C): a self consistent claimer trace whose op 2 record lists a wrong input hash.
    Before: "both", so the honest challenger was blamed too."""
    prog, x, honest = setup
    recs = [dict(r) for r in honest.records]
    recs[2] = dict(recs[2], **{"in": ["f" * 64] + recs[2]["in"][1:]})
    forged = _recommit(honest, prog, x, recs)
    v = R.dispute(prog, forged, honest, x)
    assert (v.op_index, v.wrong) == (2, "claimer")
    v2 = R.dispute(prog, honest, forged, x)
    assert (v2.op_index, v2.wrong) == (2, "challenger")


def test_claimer_on_other_program_input_is_named(setup):
    """M4 (probe D): a claimer that ran another program input. Before: "both" at op 0."""
    prog, x, honest = setup
    other = R.trace(prog, {"x": x["x"] + 1.0}, "cpu")
    v = R.dispute(prog, other, honest, x)
    assert v.wrong == "claimer"


def test_proof_is_bound_to_its_index():
    leaves = [f"{i:064x}" for i in range(6)]
    root = R.merkle_root(leaves)
    p3 = R.merkle_proof(leaves, 3)
    assert R.verify_proof(root, leaves[3], p3, 3, 6)
    assert not R.verify_proof(root, leaves[3], p3, 2, 6)
    assert not R.verify_proof(root, leaves[3], p3[:-1], 3, 6)


def test_differing_roots_never_end_in_none(setup):
    prog, x, honest = setup
    for at in range(4):
        cheat = R.trace(prog, x, "cpu", tamper=_flip(at))
        for a, b in ((cheat, honest), (honest, cheat)):
            assert R.dispute(prog, a, b, x).wrong != "none"


def _skip_program(width=1000):
    """a = silu(x), b = silu(a), c = b * a: op 2 reads a value from two ops back."""
    from truestar.kernel.graph import Graph
    from truestar.kernel.ir import sym

    def one(fn, names):
        g = Graph()
        ins = [g.input(n, (sym("M"), width), "float32") for n in names]
        (_, k), = g.fuse({"y": fn(g, *ins)})
        return k
    silu = lambda g, v: v * g.sigmoid(v)  # noqa: E731
    return R.Program([R.Op("silu_a", one(silu, ["x"]), ("x",), "a"),
                      R.Op("silu_b", one(silu, ["a"]), ("a",), "b"),
                      R.Op("mul", one(lambda g, b, a: b * a, ["b", "a"]), ("b", "a"), "c")], ("x",))


def test_two_ops_back_dependency_blames_only_the_cheater():
    """Round 2 review finding (probe ref_probe2): the challenger keeps honest leaves 0 and 1 but forges its
    op 0 record and cheats at op 2 with matching input hashes. Before: the honest claimer was blamed
    too ("both")."""
    prog = _skip_program()
    x = {"x": portable_normal(0, 0, (16, 1000))}
    honest = R.trace(prog, x, "cpu")
    cheat = R.trace(prog, x, "cpu", tamper=_flip(2))
    recs = [dict(r) for r in honest.records]
    recs[0] = dict(recs[0], out="e" * 64)                     # forged producer record of `a`
    recs[2] = dict(cheat.records[2], **{"in": [recs[2]["in"][0], "e" * 64]})
    prev, leaves = honest.leaves[1], list(honest.leaves[:2])  # leaves 0 and 1 kept honest
    leaves.append(C._leaf_hash(prev, 2, recs[2]["op"], recs[2]["in"], recs[2]["out"]))
    forged = R.Trace("cpu", recs, leaves, R.merkle_root(leaves), dict(cheat.values))
    v = R.dispute(prog, honest, forged, x)
    assert (v.op_index, v.wrong) == (2, "challenger"), v.text()
    v2 = R.dispute(prog, forged, honest, x)
    assert (v2.op_index, v2.wrong) == (2, "claimer"), v2.text()
    # and an honest skip connection dispute: a plain cheat at op 2 names the cheater
    assert R.dispute(prog, cheat, honest, x).wrong == "claimer"
    assert R.dispute(prog, honest, cheat, x).wrong == "challenger"
