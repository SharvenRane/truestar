"""The small row count rule of strict float32 contractions (triton_backend._small_m_config,
2026-11-29, reports/launchpath.md Follow up 3): rows up to 8 with K chunks take BN 64, one warp,
two stages and a split along the fixed K chunks, from N, K and the SM count alone. The rule moves
only parameters that keep the bits, so its outputs equal the bucket tile's bit for bit."""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_smallm_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

# (sms, N, K) -> SPLIT_K at every row count from 1 to 8
PINNED = {
    (26, 2048, 2048): 2, (26, 1000, 2048): 4, (26, 4096, 4096): 4, (26, 1024, 4096): 4,
    (70, 2048, 2048): 4, (70, 1000, 2048): 4, (70, 4096, 4096): 4, (70, 1024, 4096): 8,
}


def _linear(N, Kd, dtype="float32"):
    g = Graph()
    x = g.input("x", (K.sym("M"), Kd), dtype)
    w = g.input("w", (N, Kd), dtype)
    b = g.input("b", (N,), dtype)
    (_, kern), = g.fuse({"y": g.relu(x @ g.transpose(w, 0, 1) + b)})
    return kern


def _plan(N, Kd, dtype="float32"):
    return tb.generate(ir.canonicalize(_linear(N, Kd, dtype))[0], {})[1]


@pytest.mark.parametrize("sms,N,Kd", sorted(PINNED))
def test_the_rule_is_one_config_per_weight_and_gpu(sms, N, Kd):
    p = _plan(N, Kd)
    sym = tb.coarse_symbols(p)[0]
    with tb.target_limits(sms, 101376, 16 << 30):
        cfgs = [tb.default_config(p, {sym: M}) for M in range(1, tb.SMALL_M_ROWS + 1)]
        tb_old = tb.SMALL_M_RULE
        try:
            tb.SMALL_M_RULE = False
            old = tb.default_config(p, {sym: 3})
        finally:
            tb.SMALL_M_RULE = tb_old
    assert all(c == cfgs[0] for c in cfgs)
    c = cfgs[0]
    assert (c["BM"], c["BN"], c["num_warps"], c["num_stages"]) == tb.SMALL_M_TILE
    assert c["SPLIT_K"] == PINNED[(sms, N, Kd)]
    assert (c["BK"], c["KTAIL"]) == (old["BK"], old["KTAIL"])     # the K walk is the bucket tile's
    assert tb.order_key(p, {sym: 3}, {**c, "SPLIT_K": 1}) == tb.order_key(p, {sym: 3}, {**old, "SPLIT_K": 1})


def test_the_rule_leaves_one_chain_half_precision_and_more_rows_alone():
    for p, M in ((_plan(2048, 1024), 3), (_plan(2048, 2048, "bfloat16"), 3), (_plan(2048, 2048), 9)):
        sym = tb.coarse_symbols(p)[0]
        assert tb._small_m_config(p, {sym: M}, M, tb.frozen_walk(p, {})) is None


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")
@pytest.mark.parametrize("N,Kd", [(2048, 2048), (1000, 2048), (1024, 4096)])
def test_the_rule_keeps_the_bucket_tiles_bits(monkeypatch, N, Kd):
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    g = torch.Generator(device="cuda").manual_seed(N + Kd)
    A = torch.randn(8, Kd, device="cuda", generator=g)
    W = torch.randn(N, Kd, device="cuda", generator=g) / Kd ** 0.5
    b = torch.randn(N, device="cuda", generator=g)
    for M in (1, 3, 8):
        x = A[:M].contiguous()
        new = K.compile(_linear(N, Kd), "cuda", library=False, tune=False)
        y = new(x=x, w=W, b=b)                    # verified against float64 on the first call
        cfg = new.launch_configs()[0][1]
        assert cfg["SPLIT_K"] > 1 or Kd <= 2048
        monkeypatch.setattr(tb, "SMALL_M_RULE", False)
        old = K.compile(_linear(N, Kd), "cuda", library=False, tune=False)(x=x, w=W, b=b)
        monkeypatch.setattr(tb, "SMALL_M_RULE", True)
        assert torch.equal(y, old)


def test_a_long_k_takes_at_most_the_largest_split():
    """K = 32769 at 2 rows (the rival corpus case on CUDA, 04-43): the split doubled while a program
    summed more than SMALL_M_K_PER_PROGRAM, past MAX_SPLIT_K, and the launch refused its own default
    config (TS2212). The default config of every row count is valid."""
    p = _plan(3, 32769)
    sym = tb.coarse_symbols(p)[0]
    for sms in (26, 70, 80, 142):
        with tb.target_limits(sms, 101376, 16 << 30):
            for M in (1, 2, tb.SMALL_M_ROWS):
                c = tb.default_config(p, {sym: M})
                assert c["SPLIT_K"] <= tb.MAX_SPLIT_K, (sms, M, c)
                assert tb.check_config(p, {sym: M}, c) is None, (sms, M, c)
