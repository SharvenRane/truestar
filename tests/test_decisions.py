"""Exact decision certificates (docs/DECISIONS.md): fragile decisions are found and recomputed, so
every returned decision equals the float64 one; the bounds are valid; certificates detect edits."""

import copy

import pytest
import torch
from torch import nn

from truestar import decisions
from truestar.decisions import Certificate, Perturb, certify_bound, certify_shadow, float64_run, head_bound

BF = torch.bfloat16


def _mlp(seed=0, dt=BF):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, 50)).to(dt).eval()


class _TinyLM(nn.Module):
    def __init__(self, v=97, d=32):
        super().__init__()
        self.emb = nn.Embedding(v, d)
        self.att = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, v, bias=False)

    def forward(self, ids):
        h = self.emb(ids)
        a, _ = self.att(h, h, h, need_weights=False)
        return self.head(self.norm(h + a))


def test_plain_bf16_flips_and_certified_run_matches_float64():
    """Fail before: the plain bfloat16 arg max differs from float64 on some rows. Pass after: every
    decision decisions.run returns equals the float64 one, and the flipped rows are marked exact."""
    m = _mlp()
    x = torch.randn(512, 64, generator=torch.Generator().manual_seed(1)).to(BF)
    d64 = float64_run(m, (x,)).argmax(-1)
    with torch.no_grad():
        plain = m(x).argmax(-1)
    flipped = torch.nonzero(plain != d64)[:, 0]
    assert flipped.numel() > 0, "fixture lost its point: no bfloat16 flip to catch"
    r = decisions.run(m, (x,), samples=8)
    assert torch.equal(r.decisions, d64)
    assert r.caught == flipped.numel()
    kinds = {it.index[0]: it.kind for it in r.certificate.items}
    assert all(kinds[int(i)] == "exact" for i in flipped)
    assert not (r.test.certified & (plain != d64)).any(), "a wrong plain decision was certified"
    assert 0.3 < r.rate < 1.0


def test_lm_rows_recompute_whole_sequence():
    torch.manual_seed(3)
    m = _TinyLM().to(BF).eval()
    ids = torch.randint(0, 97, (6, 12), generator=torch.Generator().manual_seed(4))
    r = decisions.run(m, (ids,), samples=8)
    d64 = float64_run(m, (ids,)).argmax(-1)
    assert r.decisions.shape == (6, 12)
    assert torch.equal(r.decisions, d64)
    for b in r.recomputed:
        assert all(it.kind == "exact" for it in r.certificate.items if it.index[0] == b)


def test_float64_run_is_float64_and_restores_weights():
    m = _mlp()
    ptrs = [(p.dtype, p.data_ptr()) for p in m.parameters()]
    x = torch.randn(8, 64).to(BF)
    z = float64_run(m, (x,))
    ref = copy.deepcopy(m).double()(x.double())
    assert z.dtype == torch.float64
    assert torch.equal(z, ref)
    assert [(p.dtype, p.data_ptr()) for p in m.parameters()] == ptrs


def test_perturb_leaves_exact_ops_alone_and_moves_rounded_ones():
    x = torch.randn(64, 64).to(BF)
    g = torch.Generator().manual_seed(0)
    with Perturb(g) as p:
        v = x.t().contiguous().reshape(-1)
        mx = torch.relu(x).amax(dim=1)
        y = x @ x
    assert torch.equal(v, x.t().contiguous().reshape(-1))
    assert torch.equal(mx, torch.relu(x).amax(dim=1))
    assert not torch.equal(y, x @ x)
    assert p.counts.get("mm", 0) == 1 and "amax" not in p.counts and "relu" not in p.counts
    # about one unit roundoff: a bfloat16 neighbour at most
    rel = ((y.float() - (x @ x).float()).abs() / (x @ x).float().abs().clamp_min(1e-6))
    assert float(rel.max()) <= 2 * 2 ** -7 + 1e-6


def test_shadow_gap_must_clear_lambda_sigma():
    """Planted: a gap below the rounding spread is fragile, ten times above it certifies."""
    g = torch.Generator().manual_seed(0)
    base = torch.zeros(4, 10, dtype=torch.float64)
    base[:, 3] = torch.tensor([1e-6, 5e-4, 1.0, 10.0])
    shadows = [base + 1e-4 * torch.randn(4, 10, generator=g, dtype=torch.float64) for _ in range(8)]
    t = certify_shadow(base, shadows)
    assert t.certified.tolist() == [False, False, True, True]
    assert t.decision.tolist() == [3, 3, 3, 3]
    assert t.lam >= 8.0


def test_shadow_floor_when_runs_do_not_move():
    """Before the storage term, bfloat16 scores whose shadow runs never moved (spread 0) certified
    any positive gap, even one ulp. Now the gap must also clear the storage rounding of both scores
    (u |z_i| + u |z_k|, about 7.8 here)."""
    z = torch.tensor([[1000.0, 1004.0, 0.0]], dtype=BF)  # gap of one bfloat16 ulp at 1000
    t = certify_shadow(z, [z.clone() for _ in range(4)])
    assert not bool(t.certified[0])
    z2 = torch.tensor([[1000.0, 2000.0, 0.0]], dtype=BF)
    moved = [z2.clone() for _ in range(4)]
    moved[0][0, 2] = 1.0  # some spread somewhere (identical shadows certify nothing)
    assert bool(certify_shadow(z2, moved).certified[0])


def test_head_bound_holds_and_is_not_vacuous():
    g = torch.Generator().manual_seed(5)
    W = torch.randn(300, 512, generator=g).to(BF)
    h = torch.randn(40, 512, generator=g).to(BF)
    z = h @ W.T  # bfloat16 output, float32 accumulation on the CPU
    exact = h.double() @ W.double().T
    b = head_bound(W, h, BF)
    err = (z.double() - exact).abs()
    assert bool((err <= b).all())
    assert float((b / exact.abs().clamp_min(1e-9)).median()) < 0.05
    # planted: an error of ten times the rounding is outside the bound somewhere
    bad = z.double() + 10 * b
    assert bool(((bad - exact).abs() > b).any())
    d = certify_bound(z, b)
    assert not (d.certified & (z.double().argmax(-1) != exact.argmax(-1))).any()


def test_certificate_roundtrip_and_tamper(tmp_path):
    m = _mlp()
    x = torch.randn(16, 64).to(BF)
    r = decisions.run(m, (x,), samples=8)
    p = r.certificate.save(str(tmp_path / "c.json"))
    c = Certificate.load(p)
    assert c.digest == r.certificate.digest and len(c.items) == 16
    text = open(p, encoding="utf-8").read().replace('"kind": "probable"', '"kind": "exact"', 1)
    text = text.replace('"kind": "fragile"', '"kind": "exact"', 1)
    if '"kind": "probable"' not in open(p, encoding="utf-8").read():
        text = text.replace('"decision": ', '"decision": 1', 1)
    open(p, "w", encoding="utf-8").write(text)
    with pytest.raises(ValueError, match="digest"):
        Certificate.load(p)


def test_float32_model_certifies_nearly_everything():
    m = _mlp(dt=torch.float32)
    x = torch.randn(256, 64)
    r = decisions.run(m, (x,), samples=8)
    assert r.rate > 0.95
    assert torch.equal(r.decisions, float64_run(m, (x,)).argmax(-1))


def test_perturb_keeps_infinities():
    """An attention mask of -inf must stay -inf under a shadow run, never become NaN."""
    x = torch.tensor([[0.5, float("-inf"), 2.0], [float("inf"), 1.0, -3.0]], dtype=BF)
    with Perturb(torch.Generator().manual_seed(0)):
        y = x * 1.0 + 0.0
        sm = torch.softmax(x[:1].float(), -1)
    assert torch.isinf(y[0, 1]) and y[0, 1] < 0 and torch.isinf(y[1, 0]) and y[1, 0] > 0
    assert not torch.isnan(y).any() and not torch.isnan(sm).any()
