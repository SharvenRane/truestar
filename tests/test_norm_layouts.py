"""The default gradient norm against the canonical norm (every tensor's stored share added in parameter
order), the only norm a step with sharded gradients can compute. With canonical_norm on by default (0.3)
a step's bits do not depend on whether its state is sharded (ZeRO 1 to 3)."""

import pytest
import torch

import truestar
from truestar import Tensor, nn, optim


def _gpt(depth=2, dim=64, heads=4, vocab=97, ctx=16):
    @nn.layer
    class G(nn.Layer):
        def children(self):
            out = {"tok": nn.Embedding(vocab, dim, std=0.02)}
            for i in range(depth):
                out[f"b{i}"] = nn.TransformerBlock(dim, heads)
            out["norm"] = nn.LayerNorm(dim)
            out["head"] = nn.Linear(dim, vocab, bias=False)
            return out

        def forward(self, p, ids):
            x = self.tok(p["tok"], ids)
            for i in range(depth):
                x = self.parts["b" + str(i)](p["b" + str(i)], x)
            return self.head(p["head"], self.norm(p["norm"], x))

    net = G()
    globals().update(net=net)

    @truestar.native
    def loss(p: net.spec, ids: Tensor["B", "T", "i64"], tgt: Tensor["B", "T", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, ids), tgt)

    g = torch.Generator().manual_seed(4)
    data = [(torch.randint(0, vocab, (4, ctx), generator=g), torch.randint(0, vocab, (4, ctx), generator=g))
            for _ in range(3)]
    return net, loss, data


def _run(executor, dev, **kw):
    net, loss, data = _gpt()
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=0.05, executor=executor, **kw)
    ts = step.init({k: v for k, v in net.init(seed=0).items()} if dev == "cpu" else
                   _to(net.init(seed=0), dev))
    norms = []
    for ids, tgt in data:
        ts, r = step(ts, ids.to(dev), tgt.to(dev))
        norms.append(float(r.grad_norm))
    return norms, [t.detach().cpu() for t in _leaves(ts.params)]


def _to(t, dev):
    return {k: _to(v, dev) for k, v in t.items()} if isinstance(t, dict) else t.to(dev)


def _leaves(t):
    return [x for k in sorted(t) for x in _leaves(t[k])] if isinstance(t, dict) else [t]


@pytest.mark.parametrize("executor,dev", [("cpu", "cpu"),
                                          pytest.param("cuda", "cuda", marks=pytest.mark.skipif(
                                              not torch.cuda.is_available(), reason="cuda"))])
def test_default_step_is_bitwise_the_canonical_norm_step(executor, dev):
    a = _run(executor, dev)
    b = _run(executor, dev, canonical_norm=True)
    assert a[0] == b[0], (a[0], b[0])
    assert all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
