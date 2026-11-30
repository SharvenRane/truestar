"""A compiled training step with dropout is replayed from a CUDA graph (its key never read on the
host) with the same bits as the ordinary call; the device key gives the host key's draws."""

import pytest
import torch

import truestar
from truestar import Tensor, lora, nn, ops, optim, rng
from truestar.nn.llama import Llama

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="needs CUDA")


@pytest.mark.parametrize("dist,dtype,kw", [("uniform", torch.float32, {}), ("uniform", torch.float64, {}),
                                           ("bernoulli", torch.bool, {"p": 0.9}),
                                           ("randint", torch.int64, {"low": -3, "high": 11}),
                                           ("normal", torch.float32, {}), ("normal", torch.float16, {})])
def test_device_key_draws_equal_host_key_draws(dist, dtype, kw):
    for key, site, streams in ((7, "dropout", ()), (-(1 << 62) - 5, 3, (4, -2))):
        want = rng.generate(dist, (37, 129), dtype, key, site, streams, device="cuda", backend="triton", **kw)
        kt = rng.stream_key_tensor(torch.tensor(key, device="cuda"), site,
                                   [torch.tensor(s, device="cuda") for s in streams])
        assert int(kt) == rng.as_i64(rng.stream_key(rng.as_u64(key), site, streams))
        got = rng.generate_triton(dist, (37, 129), dtype, kt, kw.get("p"), kw.get("low", 0), kw.get("high"), "cuda")
        assert torch.equal(got, want)


def _step(lm, V):
    from truestar.compiler import CompiledExecutor

    @truestar.native(seed=11)
    def loss(a: lm.spec, p: lm.base_spec, ids: Tensor["B", "T", "i64"], y: Tensor["B", "T", "i64"],
             training: bool = False) -> Tensor[()]:
        return nn.cross_entropy(ops.reshape(lm(p, a, ids, training=training), [-1, V]), ops.reshape(y, [-1]))
    return truestar.train_step(loss, optim.AdamW(lr=3e-3, weight_decay=0.0), params="a", static={"training": True},
                               executor=CompiledExecutor("cuda", accept_ill_conditioned=True))


@pytest.mark.parametrize("quant", [pytest.param("", marks=pytest.mark.slow), "int4:g32"])
def test_lora_step_replays_from_a_graph_bitwise(quant):
    V = 64
    net = Llama(V, 64, 2, 4, 2, 128)
    p = net.init(seed=0)
    lm = lora.wrap(net, targets=("q_proj", "v_proj"), rank=4, alpha=8.0, dropout=0.1, **({"quant": quant} if quant else {}))
    base = {k: v for k, v in lm.prepare_base(p).items()}
    g = torch.Generator().manual_seed(0)
    data = [(torch.randint(0, V, (4, 16), generator=g).cuda(), torch.randint(0, V, (4, 16), generator=g).cuda())
            for _ in range(5)]
    runs = []
    for graphs in (True, False):
        step = _step(lm, V)
        step._run.auto_graphs = graphs
        st = step.init(_to(lm.init(seed=1)))
        bd = _to(base)
        losses = []
        for x, y in data:
            st, r = step(st, bd, x, y)
            losses.append(r.loss)
        runs.append((losses, st.params))
        if graphs:
            assert step._run.auto_graph_replays >= 3, step._run.auto_graph_refusals
    assert runs[0][0] == runs[1][0]
    lora.assert_bitwise(runs[0][1], runs[1][1])


def _to(tree):
    if isinstance(tree, dict):
        return {k: _to(v) for k, v in tree.items()}
    return tree.cuda() if isinstance(tree, torch.Tensor) else tree
