"""Layout chains over a stored result written as one strided view before lowering (2026-11-30,
compiler/layout_chain.py). An encoder layer's MultiheadAttention merges B with the heads and splits
them again for each of q, k and v: one torch copy each before, plain views after, with the same
bits (layout_chain.COMPOSE off keeps the chains as imported)."""

import copy
import os
import random
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_layoutchain_"))

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import runtime as RT  # noqa: E402
from truestar.compiler.layout_chain import _Chain, _Refused  # noqa: E402
from truestar.ir import reference as iref  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
LAYOUT = ("reshape", "permute", "select", "slice", "expand")


# ----------------------------------------------------------------------------- the atom algebra


def _factors(n):
    out, p = [], 2
    while n > 1:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    return out


def _random_chain(rng, x):
    """A random chain of layout ops on ``x``: (op, args) list, applied by torch as the reference."""
    ops = []
    for _ in range(rng.randint(2, 7)):
        k = rng.choice(["reshape", "reshape", "permute", "permute", "select", "slice", "expand"])
        if k == "reshape":
            fs = [f for d in x.shape for f in _factors(d)]
            groups, cur = [], 1
            for f in fs:
                cur *= f
                if rng.random() < 0.5:
                    groups.append(cur)
                    cur = 1
            if cur != 1 or not groups:
                groups.append(cur)
            if rng.random() < 0.3:
                groups.insert(rng.randrange(len(groups) + 1), 1)
            ops.append(("reshape", groups))
            x = x.reshape(groups)
        elif k == "permute" and x.dim() > 1:
            p = list(range(x.dim()))
            rng.shuffle(p)
            ops.append(("permute", p))
            x = x.permute(*p)
        elif k == "select" and x.dim() > 1:
            d = rng.randrange(x.dim())
            i = rng.randrange(-x.shape[d], x.shape[d])
            ops.append(("select", (d, i)))
            x = x.select(d, i)
        elif k == "slice" and x.dim() > 0:
            d = rng.randrange(x.dim())
            n = x.shape[d]
            s = rng.randrange(n)
            st = rng.choice([1, 1, 2, 3])
            e = rng.randrange(s + 1, n + 1)
            ops.append(("slice", (d, s, e, st)))
            idx = [slice(None)] * x.dim()
            idx[d] = slice(s, e, st)
            x = x[tuple(idx)]
        elif k == "expand":
            ones = [d for d in range(x.dim()) if x.shape[d] == 1]
            shape = list(x.shape)
            for d in ones:
                shape[d] = rng.choice([1, 3])
            if rng.random() < 0.3:
                shape = [2] + shape
            ops.append(("expand", shape))
            x = x.expand(*shape)
    return ops, x


def _replay(ch, ops):
    for k, a in ops:
        if k == "reshape":
            ch.reshape(list(a))
        elif k == "permute":
            ch.permute(list(a))
        elif k == "select":
            ch.select(*a)
        elif k == "slice":
            ch.slice(*a)
        elif k == "expand":
            ch.expand(list(a))


def test_composed_views_equal_torch_on_random_chains():
    """2000 random chains of reshape, permute, select, slice and expand over a contiguous source:
    whenever the pass writes one strided view, it holds the same elements as the chain and shares
    the source's storage (no copy). The MultiheadAttention q chain is among the accepted ones."""
    rng = random.Random(0)
    accepted = 0
    for _ in range(2000):
        shape = rng.choice([(4, 6, 8), (2, 3, 12), (16, 3, 2, 4), (6, 10), (1, 8, 3, 1, 4)])
        src = torch.arange(int(torch.tensor(shape).prod())).reshape(shape)
        ops, want = _random_chain(rng, src)
        ch = _Chain(list(shape))
        try:
            _replay(ch, ops)
            views = ch.views(list(shape))
        except _Refused:
            continue
        got = src
        for op, attrs in views:
            got = iref.IMPLS[op](attrs, [got], tuple(_shape_after(op, attrs, got)))
        assert got.shape == want.shape and torch.equal(got, want), (shape, ops, views)
        assert got.untyped_storage().data_ptr() == src.untyped_storage().data_ptr(), (ops, views)
        accepted += 1
    assert accepted > 300, accepted
    # the in_proj split of an encoder layer: [S, B, 3E] -> q [B, H, S, D] through a merge of B and H
    S, B, H, D = 5, 3, 4, 2
    src = torch.arange(S * B * 3 * H * D).reshape(S, B, 3 * H * D)
    ops = [("reshape", [S, B, 3, H * D]), ("reshape", [1, S, B, 3, H * D]), ("permute", [3, 1, 2, 0, 4]),
           ("reshape", [3, S, B, H * D]), ("select", (0, 1)), ("reshape", [S, B * H, D]),
           ("permute", [1, 0, 2]), ("reshape", [B, H, S, D])]
    want = src.reshape(S, B, 3, H * D)[:, :, 1].reshape(S, B * H, D).permute(1, 0, 2).reshape(B, H, S, D)
    ch = _Chain([S, B, 3 * H * D])
    _replay(ch, ops)
    views = ch.views([S, B, 3 * H * D])
    assert [op for op, _ in views] == ["reshape", "select", "permute"]
    got = src
    for op, attrs in views:
        got = iref.IMPLS[op](attrs, [got], tuple(_shape_after(op, attrs, got)))
    assert torch.equal(got, want) and got.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()


def _shape_after(op, attrs, x):
    if op in ("reshape", "expand"):
        return attrs["shape"]
    return ()


def test_merge_of_dims_apart_in_memory_is_refused():
    """A result whose merged dims are not adjacent in memory is no strided view: refused, the chain
    stays (transpose then flatten)."""
    ch = _Chain([4, 6])
    ch.permute([1, 0])
    ch.reshape([24])
    with pytest.raises(_Refused):
        ch.views([4, 6])


# ----------------------------------------------------------------------------- an encoder layer step


def _tel():
    torch.manual_seed(0)
    return nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True).eval()


def _build(model, device, compose, monkeypatch):
    monkeypatch.setattr("truestar.compiler.layout_chain.COMPOSE", "1" if compose else "0" != "0")
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 64),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.MSE(), T.AdamW(1e-3, weight_decay=0.01), params=model,
                            amp=T.AutocastPolicy(torch.bfloat16))
    return CompiledTrainStep(st, device, verify="all")


def _count_copies(cs, monkeypatch, run):
    """Layout steps of the plan, and how many of them produced a copy instead of a view in ``run``."""
    copies = []
    orig = RT.ImplStep.run

    def counted(self, env, rt):
        orig(self, env, rt)
        if self.nodes[0].op in LAYOUT:
            x, out = env[self.in_slots[0]], env[self.out]
            if out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr():
                copies.append(self.nodes[0].output.name)

    monkeypatch.setattr(RT.ImplStep, "run", counted)
    try:
        run()
    finally:
        monkeypatch.setattr(RT.ImplStep, "run", orig)
    layout = [s for _, s in cs.cp.plan.all_steps() if s.kind == "layout"]
    return layout, copies


@pytest.mark.parametrize("device", DEVICES)
def test_encoder_layer_q_k_v_are_views_and_keep_the_bits(device, monkeypatch):
    """Fails before: layout_chain.COMPOSE is not read, so the q, k, v copies of the merge of B
    and the heads run either way. After: three copies fewer per step, fewer layout steps, and the
    same bits for every loss and carried tensor over 3 verified AdamW steps (float64 first call
    check on)."""
    model = _tel()
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)) for _ in range(3)]
    res = {}
    for compose in (False, True):
        cs = _build(model, device, compose, monkeypatch)
        losses = []

        def run():
            for x, y in data:
                losses.append(cs(x.to(device), y.to(device), lr=1e-3)[0].item())
        layout, copies = _count_copies(cs, monkeypatch, run)
        res[compose] = (len(layout), len(copies) // len(data), losses, cs.carried_state())
    (n0, c0, l0, s0), (n1, c1, l1, s1) = res[False], res[True]
    assert c1 <= c0 - 3, (c0, c1)
    assert n1 < n0, (n0, n1)
    assert l0 == l1
    assert s0.keys() == s1.keys()
    for k in s0:
        a, b = s0[k], s1[k]
        assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.dim() else a,
                                                  b.view(torch.uint8) if b.dim() else b), k
