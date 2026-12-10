"""DeepSeek Sparse Attention (DeepSeek V3.2, GLM 5.2): the indexer keeps the top k keys per query, an IR
topk that the end to end verdict adjudicates as a route (ir/refusals.py SPARSE_ADJUDICATED; refused with
TS1202 before cover4). The models match transformers in float64 with torch's topk on the IR's tie rule;
a selection changed by a near tie of the indexer scores is named and replayed (TS783), one changed away
from a near tie is refused; the other indexers stay refused."""

import copy

import pytest
import torch

from truestar import ir
from truestar.compiler import ProgramMismatchError, compile_program
from truestar.compiler import runtime as R
from truestar.moe import stable_topk

F64 = torch.float64


class _Indexed(torch.nn.Module):
    """The DSA pattern: indexer scores q k^T, ReLU, the top 2 keys per query, attention over them only."""

    def forward(self, q, k, v):
        scores = torch.relu(q @ k.transpose(-1, -2))
        keep = scores.topk(2, dim=-1).indices
        mask = torch.ones_like(scores, dtype=torch.bool).scatter(-1, keep, False)
        logits = (q @ k.transpose(-1, -2)).masked_fill(mask, float("-inf"))
        return torch.softmax(logits, -1) @ v


def _inputs(gap):
    """Query 0 scores key 1 at 3.0 and key 3 at 3.0 - gap, behind key 0 at 5.0 (the k = 2 boundary)."""
    g = torch.Generator().manual_seed(0)
    q = torch.zeros(4, 4)
    q[:, 0] = 1.0
    q[1:] += torch.rand(3, 4, generator=g) * 0.1
    k = torch.randn(5, 4, generator=g) * 0.2
    k[:, 0] = torch.tensor([0.5, 0.2, -1.0, 0.1, -1.0])
    k[0, 0], k[1, 0], k[3, 0] = 5.0, 3.0, 3.0 - gap
    k[:3, 1:] = 0.0
    k[3, 1:] = 0.0
    v = torch.randn(5, 4, generator=g)
    v[1], v[3] = 1.0, -1.0
    return q, k, v


def _nudge(cp, by):
    step = next(s for s in cp.plan.steps if "matmul" in s.ops())
    real = step.run

    def run(env, rt):
        real(env, rt)
        out = env[step.out].clone()
        out[0, 3] += by
        env[step.out] = out
    step.run = run


def test_the_selection_matches_torch_float64():
    q, k, v = (t.double() for t in _inputs(0.25))
    prog = ir.import_module(_Indexed(), (q, k, v))
    assert any(n.op == "topk" for n in prog.nodes)
    with stable_topk():
        want = _Indexed()(q, k, v)
    assert (ir.run(prog, q, k, v)[0] - want).abs().max() < 1e-14


def test_a_selection_changed_on_a_near_tie_is_adjudicated_not_refused():
    gap = 2.0 ** -22
    q, k, v = _inputs(gap)
    prog = ir.import_module(_Indexed(), (q.double(), k.double(), v.double()))
    cp = compile_program(prog, "cpu", "float32")
    _nudge(cp, 2 * gap)
    with pytest.warns(R.NearTieWarning, match="TS783"):
        cp([q, k, v])
    assert cp.verified and cp.near_ties and cp.near_ties[0]["op"] == "topk"


def test_a_selection_changed_away_from_a_near_tie_is_refused():
    gap = 2.0 ** -14
    q, k, v = _inputs(gap)
    prog = ir.import_module(_Indexed(), (q.double(), k.double(), v.double()))
    cp = compile_program(prog, "cpu", "float32")
    _nudge(cp, 2 * gap)
    with pytest.raises(ProgramMismatchError):
        cp([q, k, v])
    assert not cp.verified


def test_only_the_adjudicated_indexers_are_lifted():
    from truestar.ir.refusals import SPARSE_ADJUDICATED, refusal_for
    # DeepSeek V4, Qwen4 exp QSA and GLM 5 next since import03 (12-01), Mistral Large 4 since hf525
    # (12-03; planted tie tests in test_hf_models), Qwen4 and Qwen4 MoE QSA since row 05-21 (12-08, same tests)
    assert SPARSE_ADJUDICATED == {"DeepseekV32Indexer", "GlmMoeDsaIndexer", "DeepseekV4Indexer",
                                  "Qwen4ExpTextQSAIndexer", "Glm5NextTextIndexer", "MistralLarge4TextIndexer",
                                  "Qwen4TextQSAIndexer", "Qwen4MoeTextQSAIndexer"}
    for lifted in SPARSE_ADJUDICATED:
        assert refusal_for([("model.layers.0.self_attn.indexer", lifted)]) is None
    got = refusal_for([("model.layers.0.self_attn.indexer", "HYV4Indexer")])
    assert got is not None and got[0] == "TS1202"


@pytest.mark.parametrize("name", ["deepseek_v32", "glm_moe_dsa"])
def test_the_families_import_and_match_float64(name):
    pytest.importorskip("transformers")
    from truestar import testing_hf
    if name not in testing_hf.available(testing_hf.MOE_2026):
        pytest.skip("this transformers has no such family")
    model, args = testing_hf.build(name)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() if a.is_floating_point() else a for a in args)
    prog = ir.import_module(m64, a64)
    with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():
        want = m64(*a64)[0]
    got = ir.run(prog, *a64)[0]
    assert (got - want).abs().max() / want.abs().max() < 1e-12


# batch rows are independent: a planted exact tie in ONE row, the others tie free (the 11-29 compat rows
# failed at batch 2: torch's topk order on exact ReLU zeros is not the tie rule, and the verdict, the export
# verify and the gradient compared against it)
class _BatchedIndexed(torch.nn.Module):
    def forward(self, q, k, v):
        scores = torch.relu(q @ k.transpose(-1, -2))
        keep = scores.topk(8, dim=-1).indices
        mask = torch.ones_like(scores, dtype=torch.bool).scatter(-1, keep, False)
        logits = (q @ k.transpose(-1, -2)).masked_fill(mask, float("-inf"))
        return torch.softmax(logits, -1) @ v


def _batched(batch, seed=0, tie_row=0):
    """(B, 64, 4) q and k, v: every row has distinct positive scores per query, except row ``tie_row``,
    where keys 2 to 63 all score exactly 0 after the ReLU (a 62 way tie at the k = 8 boundary)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.rand(batch, 64, 4, generator=g, dtype=F64) + 0.5
    k = torch.rand(batch, 64, 4, generator=g, dtype=F64) + 0.5
    k[tie_row, 2:] = -k[tie_row, 2:]
    k[tie_row, 0] = k[tie_row, 0] + 1.0
    k[tie_row, 1] = k[tie_row, 1] + 2.0
    v = torch.randn(batch, 64, 4, generator=g, dtype=F64)
    return q, k, v


def _tie_rule_ref(model, *xs):
    with torch.no_grad(), stable_topk():
        return model(*xs)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_each_batch_row_follows_the_tie_rule_alone_and_in_the_batch(batch):
    model = _BatchedIndexed()
    q, k, v = _batched(batch)
    q2, k2, v2 = _batched(2)       # traced at batch 2 (torch.export specializes a traced batch of 1)
    prog = ir.import_module(model, (q2, k2, v2), dynamic_shapes=({0: torch.export.Dim("B", min=1, max=64)},) * 3)
    got = ir.run(prog, q, k, v)[0]
    assert (got - _tie_rule_ref(model, q, k, v)).abs().max() < 1e-14
    for b in range(batch):      # row b alone gives the same bits as row b inside the batch
        alone = ir.run(prog, q[b:b + 1], k[b:b + 1], v[b:b + 1])[0]
        assert torch.equal(alone[0], got[b])


@pytest.mark.parametrize("batch", [2, 4])
def test_export_verifies_a_batch_with_a_planted_tie_in_one_row(batch, tmp_path):
    from truestar import export
    q, k, v = _batched(batch, seed=3)
    export.export(_BatchedIndexed(), (q.float(), k.float(), v.float()), output=str(tmp_path / "m.tstar"),
                  dynamic_batch=True)
