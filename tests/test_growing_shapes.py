"""Shapes and branches beyond what was declared (compiler/growing.py, docs/DYNAMIC_SHAPES.md): one
handle compiles a new range segment, a new static shape or a new traced Python branch on first use;
every result has the bits of the static compile of its shape and matches float64."""

import os
import tempfile

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar.compiler.dynamic import DynamicShapeError, compile_dynamic  # noqa: E402
from truestar.compiler.growing import compile_growing  # noqa: E402
from truestar.ir.core import UnsupportedOpError  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
g = torch.Generator().manual_seed(0)


def rnd(*shape, device="cpu"):
    return torch.randn(*shape, generator=g).to(device)


def _rel(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return (a - b).abs().max().item() / max(b.abs().max().item(), 1e-6)


def _mlp(device):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16), nn.Softmax(-1)).eval().to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_undeclared_batch_sizes_grow_a_range_and_keep_static_bits(device):
    m = _mlp(device)
    gp = compile_growing(m, (rnd(4, 16, device=device),), device=device)
    assert (gp.stats.statics, gp.stats.segments) == (1, 0)
    sizes = [4, 7, 30, 2, 120, 1]
    xs = [(rnd(n, 16, device=device),) for n in sizes]
    for x in xs:
        y = gp(list(x))[0]
        assert y.shape == (x[0].shape[0], 16)
        assert _rel(y, m.double()(x[0].double())) < 1e-5
        m.float()
    # 7 starts [2, 8] (2 then runs there), 30 grows [2, 32], 120 grows [2, 128]; 1 is a size
    # torch.export specializes, so it compiles statically
    assert gp.stats.segments == 3, gp.stats
    assert gp.stats.statics == 2 and (1, 16) in [k[0] for k in gp.statics]
    rows = gp.prove(xs)                       # TS1426 on any differing bit
    assert [r["differing"] for r in rows] == [0] * len(sizes)


@pytest.mark.parametrize("device", DEVICES)
def test_a_size_beyond_the_declared_range_compiles_a_segment_instead_of_ts1420(device):
    torch.manual_seed(0)
    enc = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True).eval().to(device)
    x = rnd(2, 8, 32, device=device)
    dp = compile_dynamic(enc, (x,), axes=[{1: "T"}], dims={"T": (2, 32)}, device=device)
    with pytest.raises(DynamicShapeError, match=r"\[TS1420\]"):     # the declared handle refuses it
        dp([rnd(2, 40, 32, device=device)])
    gp = compile_growing(enc, (x,), axes=[{1: "T"}], dims={"T": (2, 32)}, device=device)
    sizes = [8, 40, 64, 100, 17]
    xs = [(rnd(2, n, 32, device=device),) for n in sizes]
    for (xi,) in xs:
        y = gp([xi])[0]
        with torch.no_grad():
            want = enc.double()(xi.double())
        enc.float()
        assert _rel(y, want) < 1e-4
    # declared [2, 32], then [33, 64] holds 40 and 64, then [65, 128] holds 100; 17 is declared
    assert gp.stats.segments == 3 and gp.stats.statics == 0, gp.stats
    assert sorted(r["T"] for _, r in gp.segments) == [(2, 32), (33, 64), (65, 128)]
    assert [r["differing"] for r in gp.prove(xs)] == [0] * len(sizes)


def test_max_programs_bounds_the_compiles_and_refuses_past_it():
    m = _mlp("cpu")
    gp = compile_growing(m, (rnd(4, 16),), device="cpu", max_programs=2)
    gp([rnd(9, 16)])                          # segment [2, 16]
    gp([rnd(12, 16)])                         # inside it: no compile
    with pytest.raises(DynamicShapeError, match=r"\[TS1420\].*max_programs=2"):
        gp([rnd(100, 16)])


class _Branchy(nn.Module):
    """A Python branch on a tensor value (the Longformer pattern: `if is_global_attn:`)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)

    def forward(self, x, mask):
        h = self.a(x)
        if mask.any().item():
            return self.b(h) * mask.unsqueeze(-1)
        return torch.tanh(h)


@pytest.mark.parametrize("device", DEVICES)
def test_a_branch_no_example_took_is_traced_on_first_use(device):
    torch.manual_seed(0)
    m = _Branchy().eval().to(device)
    x = rnd(2, 3, 4, device=device)
    on = torch.tensor([[True, False, True], [False, False, True]], device=device)
    off = torch.zeros(2, 3, dtype=torch.bool, device=device)
    strict = compile_growing(m, (x, off), device=device, learn_branches=False)
    with pytest.raises(UnsupportedOpError, match=r"\[TS1771\]"):    # the traced import alone refuses it
        strict([x, on])
    gp = compile_growing(m, (x, off), device=device)
    for mask in (off, on, off, on):
        y = gp([x, mask])[0]
        with torch.no_grad():
            want = m.double()(x.double(), mask)
        m.float()
        assert _rel(y, want) < 1e-5
    assert gp.stats.branches == 1
    # another batch size: torch.export cannot trace the model, so the shape compiles statically and
    # learns its branches the same way
    x5 = rnd(5, 3, 4, device=device)
    on5 = torch.ones(5, 3, dtype=torch.bool, device=device)
    off5 = torch.zeros(5, 3, dtype=torch.bool, device=device)
    for mask in (on5, off5):
        y = gp([x5, mask])[0]
        with torch.no_grad():
            want = m.double()(x5.double(), mask)
        m.float()
        assert _rel(y, want) < 1e-5
    assert gp.stats.statics == 2 and gp.stats.branches == 2 and gp.stats.segments == 0
    assert gp.stats.refusals, "the range compile that fell back must say why"
    rows = gp.prove([(x, on), (x, off), (x5, on5), (x5, off5)])
    assert [r["differing"] for r in rows] == [0, 0, 0, 0]
    assert torch.equal(gp([x, on])[0], gp([x, on])[0])


def test_max_branches_bounds_the_traced_paths():
    torch.manual_seed(0)
    m = _Branchy().eval()
    x = rnd(2, 3, 4)
    off = torch.zeros(2, 3, dtype=torch.bool)
    gp = compile_growing(m, (x, off), device="cpu", max_branches=1)
    with pytest.raises(UnsupportedOpError, match=r"(?s)\[TS1771\].*max_branches=1"):
        gp([x, torch.ones(2, 3, dtype=torch.bool)])


def test_longformer_global_attention_and_new_lengths_through_one_handle():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "LongformerModel"):
        pytest.skip("needs transformers' Longformer")
    torch.manual_seed(0)
    cfg = transformers.LongformerConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                        intermediate_size=32, attention_window=4, max_position_embeddings=40,
                                        pad_token_id=0)
    model = transformers.LongformerModel(cfg).eval()

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, ids, glob):
            return self.m(input_ids=ids, global_attention_mask=glob).last_hidden_state

    w = Wrap().eval()
    gen = torch.Generator().manual_seed(2)

    def case(n, first_global):
        ids = torch.randint(3, 60, (2, n), generator=gen)
        glob = torch.zeros(2, n, dtype=torch.long)
        if first_global:
            glob[:, 0] = 1
        return ids, glob

    gp = compile_growing(w, case(8, False), device="cpu")
    cases = [case(8, False), case(8, True), case(12, True), case(12, False), case(16, True)]
    for ids, glob in cases:
        y = gp([ids, glob])[0]
        with torch.no_grad():
            want = w.double()(ids, glob)
        w.float()
        assert _rel(y, want) < 1e-4
    # three lengths, each with the branches it was called with: global attention learned on first use
    assert gp.stats.statics == 3 and gp.stats.branches == 2, gp.stats
    assert [r["differing"] for r in gp.prove(cases)] == [0] * len(cases)
