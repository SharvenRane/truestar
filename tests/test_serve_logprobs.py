"""The float64 log softmax of truestar serve (serve/engine.py logprobs_device): one definition from
round once exp and log and a balanced pairwise sum, so a CUDA server and a CPU server give the same
logprob bits for the same logits, and a row's bits do not depend on the rows around it."""

import math

import numpy as np
import pytest
import torch

from truestar.serve.engine import Engine, Request, StepRunner, logprobs_device, logprobs_f64, logprobs_rows

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def logits(r, v, scale, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(r, v, generator=g) * scale).float()


@pytest.mark.parametrize("v", [1, 2, 7, 320, 1000, 8192])
@pytest.mark.parametrize("scale", [1.0, 30.0, 500.0])
def test_logprobs_are_the_float64_log_softmax(v, scale):
    x = logits(3, v, scale).numpy()
    got = logprobs_rows(x)
    for row, out in zip(x.astype(np.float64), got):
        d = row - row.max()
        want = d - math.log(math.fsum(math.exp(t) for t in d))
        assert np.max(np.abs(out - want)) <= 4e-13 * max(1.0, float(np.max(np.abs(want))))
    assert got.dtype == np.float64 and np.all(got <= 0.0)


@pytest.mark.parametrize("v", [7, 320, 1000, 8192])
def test_a_row_alone_has_the_bits_of_the_row_in_a_batch(v):
    x = logits(33, v, 8.0, seed=v).numpy()
    rows = logprobs_rows(x)
    for i in (0, 1, 17, 32):
        assert np.array_equal(logprobs_f64(x[i]), rows[i])
        assert np.array_equal(logprobs_rows(x[i:i + 1])[0], rows[i])
    assert np.array_equal(logprobs_rows(x[::-1].copy())[::-1], rows)


@pytest.mark.parametrize("r,v", [(1, 1), (1, 7), (5, 320), (32, 1000), (32, 8192), (3, 49152)])
@pytest.mark.parametrize("scale", [1.0, 30.0, 500.0])
def test_the_numpy_and_the_torch_form_give_the_same_bits(r, v, scale):
    x = logits(r, v, scale, seed=3 * r + v)
    if v > 2:
        x[0, 1] = float("-inf")
        x[-1, 2] = 1e30
    from truestar.serve.engine import logprobs_numpy
    want = logprobs_device(x).numpy().tobytes()
    assert logprobs_numpy(x.numpy()).tobytes() == want
    assert logprobs_rows(x.numpy()).tobytes() == want


def test_edge_values():
    x = np.array([[0.0, -np.inf, 3.0, -1e30], [5.0, 5.0, 5.0, 5.0], [1e30, 0.0, -1e30, 7.0]], dtype=np.float32)
    lp = logprobs_rows(x)
    assert lp[0, 1] == -np.inf and np.isfinite(lp[0, 0]) and -0.1 < lp[0, 2] < 0.0 and lp[0, 3] < -1e29
    assert np.array_equal(lp[1], np.full(4, lp[1, 0])) and abs(lp[1, 0] + math.log(4.0)) < 1e-15
    assert lp[2, 0] == 0.0 and lp[2, 1] < -1e29
    assert not np.isnan(lp).any()


@gpu
@pytest.mark.parametrize("r,v", [(1, 7), (5, 320), (32, 1000), (32, 8192), (8, 49152)])
@pytest.mark.parametrize("scale", [1.0, 30.0, 500.0])
def test_cuda_and_cpu_give_the_same_logprob_bits(r, v, scale):
    x = logits(r, v, scale, seed=r + v)
    x[0, 0] = float("-inf")
    cpu = logprobs_device(x)
    cuda = logprobs_device(x.cuda())
    assert cuda.is_cuda and cuda.dtype == torch.float64
    assert cpu.numpy().tobytes() == cuda.cpu().numpy().tobytes()
    assert torch.equal(logprobs_device(x.cuda()), cuda)                # run to run
    assert logprobs_device(x[:1].cuda()).cpu().numpy().tobytes() == cpu[:1].numpy().tobytes()


@gpu
def test_the_device_logprob_path_gives_the_host_path_bits(monkeypatch):
    from truestar.serve import engine as E
    from truestar.serve.model import TinyLM, config
    monkeypatch.setenv("TRUESTAR_LOGPROB_KERNEL", "0")   # the torch device form, without the one kernel
    monkeypatch.setattr(E, "DEVICE_LOGPROB_MIN", 0)      # the tiny vocabulary is under the size rule
    seen = []
    real = E.logprobs_device
    monkeypatch.setattr(E, "logprobs_device", lambda t: (seen.append(t.is_cuda), real(t))[1])
    m = TinyLM(config("tiny"))
    runner = StepRunner(m, "cuda")
    prompts = [[3, 7, 11, 200], [5, 9], [1, 2, 3, 4, 5, 6]]

    def run(device_logprobs, top=0):
        eng = Engine(m, runner=runner, max_batch=4, prefix_cache=False)
        eng.device_logprobs = device_logprobs
        seqs = [eng.submit(Request(p, max_tokens=12, top_logprobs=top)) for p in prompts]
        eng.run_until_idle()
        return [(s.out, s.logprobs) for s in seqs]
    on_device = run(True)
    on_host = run(False)
    with_top = run(True, top=3)       # top logprobs take the host path whatever the switch says
    assert on_device == on_host == with_top
    assert any(seen)                                     # the device form did run
    # under the size rule a small step stays on the host, with the same bits again
    monkeypatch.setattr(E, "DEVICE_LOGPROB_MIN", 10 ** 9)
    seen.clear()
    assert run(True) == on_device and not any(seen)
    assert all(len(lp) == 12 and all(v <= 0.0 for v in lp) for _, lp in on_device)


def edge_logits(r, v, scale, seed):
    """Random rows with ties, infinities, huge and subnormal values where the row is long enough."""
    x = logits(r, v, scale, seed=seed)
    if v > 8:
        x[0, 1] = float("-inf")
        x[-1, 2] = 1e30
        x[r // 2, 3:7] = x[r // 2].max() + 1.0          # a tie for the largest logit
        x[0, 4:8] = x[0, 4]                             # a tie below it
        x[-1, 5] = 1e-42
    return x


@gpu
@pytest.mark.parametrize("r,v", [(1, 1), (1, 2), (2, 3), (1, 7), (5, 320), (8, 1024), (3, 1025), (32, 8192),
                                 (3, 49152), (33, 50257)])
@pytest.mark.parametrize("scale", [1.0, 30.0, 500.0])
def test_the_logprob_kernel_gives_the_host_bits(r, v, scale):
    from truestar.serve.logprob_kernel import row_stats, row_stats_host
    x = edge_logits(r, v, scale, seed=r + 7 * v)
    for k in (0, 1, 5, 20):
        want = row_stats_host(x.numpy(), k)
        got = row_stats(x.cuda(), k)
        assert got.shape == want.shape == (r, 3 + 2 * min(k, v))
        assert got.tobytes() == want.tobytes()
    # any token's logprob from the row's max and normalizer has the bits of the full log softmax
    full = logprobs_rows(x.numpy())
    assert ((x.numpy().astype(np.float64) - got[:, 1:2]) - got[:, 2:3]).tobytes() == full.tobytes()
    # a row alone, and in another order, keeps its bits; run to run too
    assert row_stats(x[-1:].cuda(), 20).tobytes() == got[-1:].tobytes()
    assert row_stats(x.flip(0).cuda(), 20)[::-1].tobytes() == got.tobytes()
    assert row_stats(x.cuda(), 20).tobytes() == got.tobytes()


@gpu
def test_the_logprob_kernel_on_rows_without_a_distribution_and_on_strided_rows():
    from truestar.serve.logprob_kernel import row_stats, row_stats_host
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([[1.0, nan, 3.0, nan], [-inf, -inf, -inf, -inf], [1.0, inf, 0.0, inf], [0.0, -0.0, 0.0, -0.0],
                      [2.0, -inf, -inf, 2.0], [1.0, 2.0, 3.0, 4.0]])
    want, got = row_stats_host(x.numpy(), 3), row_stats(x.cuda(), 3)
    np.testing.assert_array_equal(got, want)            # NaN equals NaN here; every other entry exactly
    assert got[3:].tobytes() == want[3:].tobytes()
    assert got[:, 0].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 3.0] and np.isnan(got[:3, 2]).all()
    wide = torch.full((6, 9), 99.0).cuda()
    wide[:, 2:6] = x.cuda()
    np.testing.assert_array_equal(row_stats(wide[:, 2:6], 3), want)
    for dt in (torch.float16, torch.bfloat16):
        y = logits(4, 300, 5.0).to(dt)
        assert row_stats(y.cuda(), 4).tobytes() == row_stats_host(y.double().numpy(), 4).tobytes()


@gpu
def test_the_logprob_kernel_agrees_with_float64():
    from truestar.serve.logprob_kernel import row_stats
    x = logits(8, 8192, 6.0, seed=11)
    st = row_stats(x.cuda(), 5)
    for row, s in zip(x.numpy().astype(np.float64), st):
        d = row - row.max()
        t = math.log(math.fsum(math.exp(v) for v in d))
        assert abs(s[2] - t) <= 4e-13
        order = np.argsort(-row, kind="stable")[:5]
        assert s[3:8].tolist() == order.tolist() and np.max(np.abs(s[8:] - (d[order] - t))) <= 4e-13


@gpu
def test_a_cuda_step_with_logprobs_takes_no_host_log_softmax(monkeypatch):
    """Greedy, sampled and top logprob rows in one batch: one kernel launch per step that ends a
    token, no host log softmax and no torch device form, and the bits of the host path."""
    from truestar.serve import engine as E
    from truestar.serve.model import TinyLM, config
    m = TinyLM(config("tiny"))
    runner = StepRunner(m, "cuda")
    reqs = [dict(prompt=[3, 7, 11, 200]), dict(prompt=[5, 9], top_logprobs=4),
            dict(prompt=[1, 2, 3], temperature=0.9, seed=5), dict(prompt=[8, 8], temperature=0.7, top_logprobs=2, seed=1),
            dict(prompt=[4, 4, 4], logprobs=False), dict(prompt=[6], temperature=1.1, logprobs=False, seed=2)]

    def run(on_device, rs=reqs):
        eng = Engine(m, runner=runner, max_batch=8, prefix_cache=False)
        eng.device_logprobs = on_device
        seqs = [eng.submit(Request(r["prompt"], max_tokens=10, **{k: v for k, v in r.items() if k != "prompt"}))
                for r in rs]
        eng.run_until_idle()
        return [(s.out, s.logprobs, s.top) for s in seqs]
    want = run(False)

    def refuse(*a, **k):
        raise AssertionError("the step left the logprob kernel")
    monkeypatch.setattr(E, "logprobs_rows", refuse)
    monkeypatch.setattr(E, "logprobs_device", refuse)
    assert run(True) == want
    assert [run(True, [r])[0] for r in reqs] == want       # each request alone: the same bits
    assert len(want[0][1]) == 10 and want[4][1] == [] and len(want[3][2][0]) == 2
