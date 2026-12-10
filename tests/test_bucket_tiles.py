"""Row bucket tile tables with a frozen K walk (docs/KERNEL_IR.md 6b, 2026-11-28).

A deterministic contraction walks K the same way (BK, KTAIL, the deterministic K chunks) for every
row count of a weight; only the tile (BM, BN, warps, stages) follows the row bucket 1, 2-4, 5-8,
9-16, 17-32, 33-64. So a row computed alone has the bits of the same row inside a batch of 32 by
construction, and deterministic tuning can only pick among tiles.

CPU tests check the table and the tuning space; the CUDA tests check the bits, float64 agreement
and run to run determinism.
"""

import json
import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_bucket_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

ROWS = (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 512)
# SmolLM2-360M (width 960, MLP 2560, 5 KV heads of 64, vocab 49152) and a 4096 wide model
WEIGHTS = ((960, 960), (320, 960), (2560, 960), (960, 2560), (49152, 960), (4096, 4096), (200, 1000))
GPUS = ((26, 101376), (58, 101376), (70, 101376))   # RTX 5060 Laptop, L4, RTX 5070 Ti


def linear(N, Kd, dtype="float32", fold=False, residual=False):
    """x @ w.T with a symbolic row count; fold: x is [M, 1, K] as a decode step imports it."""
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, Kd) if fold else (K.sym("M"), Kd), dtype)
    w = g.input("w", (N, Kd), dtype)
    y = x @ g.transpose(w, 0, 1)
    if residual:
        y = y + g.input("r", (K.sym("M"), 1, N) if fold else (K.sym("M"), N), dtype)
    (_, kern), = g.fuse({"y": y})
    return kern


def det_plan(kern, **opts):
    return tb.generate(ir.canonicalize(kern)[0], dict(deterministic=True, **opts))[1]


def walk(c):
    return c["BK"], c["KTAIL"]


def tile(c):
    """c without SPLIT_K: decode rows of a contraction with deterministic K chunks run programs along
    the chunks (a launch choice with the same bits, codegen 17 for half precision)."""
    return {k: v for k, v in c.items() if k != "SPLIT_K"}


@pytest.mark.parametrize("dtype,tf32", [("float32", False), ("float32", True), ("bfloat16", False)])
@pytest.mark.parametrize("fold", [False, True])
def test_k_walk_is_one_per_weight_for_every_row_count_and_gpu(dtype, tf32, fold, monkeypatch):
    # every row count of a symbolic kernel; the default stops at the 64 row bucket (next test)
    monkeypatch.setattr(tb, "FROZEN_ABOVE_BUCKETS", True)
    for N, Kd in WEIGHTS:
        p = det_plan(linear(N, Kd, dtype, fold), **({"allow_tf32": True} if tf32 else {}))
        assert p.deterministic and bool(p.fold) == fold
        walks = set()
        for sms, smem in GPUS:
            with tb.target_limits(sms, smem, 16 << 30):
                for M in ROWS:
                    c = tb.default_config(p, {"s0": M})
                    assert tb.check_config(p, {"s0": M}, c) is None, (N, Kd, M, c)
                    assert walk(c) == walk(tb.frozen_walk(p, {"s0": M}))
                    walks.add(walk(c))
        assert len(walks) == 1, (N, Kd, walks)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_k_walk_is_one_per_weight_across_the_row_buckets(dtype):
    for N, Kd in WEIGHTS:
        for fold in (False, True):
            p = det_plan(linear(N, Kd, dtype, fold))
            walks = set()
            for sms, smem in GPUS:
                with tb.target_limits(sms, smem, 16 << 30):
                    for M in [m for m in ROWS if m <= 64]:
                        c = tb.default_config(p, {"s0": M})
                        assert tb.check_config(p, {"s0": M}, c) is None
                        walks.add(walk(c))
                    for M in (65, 128, 200, 512):
                        c = tb.default_config(p, {"s0": M})
                        assert tb.check_config(p, {"s0": M}, c) is None, (N, Kd, M, c)
                        if fold:     # folded rows: the one tile, and walk, of every row count above
                            walks.add(walk(c))     # the decode rows (DECODE_TILE)
                            assert tile(c) == tile(tb.default_config(p, {"s0": 64}))
                        else:        # above the buckets: the measured tile, on the frozen walk
                            walks.add(walk(c))
                            assert c == tb._fit_walk(p, dict(tb._contraction_heuristic(p, {"s0": M}),
                                                              **tb.frozen_walk(p, {})))
            assert walks == {walk(tb.frozen_walk(p, {}))}, (N, Kd, fold, walks)


def test_serve_step_rows_share_one_k_walk_by_default():
    """The serve engine runs up to 512 rows per step (decode rows and prefill chunk rows in one
    symbolic row kernel): a decode row must walk K the same way in a step of 8 rows and in a step
    of 128 rows, with the default flags (no monkeypatch)."""
    for dtype in ("float32", "bfloat16"):
        for N, Kd in ((960, 960), (2560, 960), (960, 2560), (49152, 960)):
            p = det_plan(linear(N, Kd, dtype, fold=True))
            for sms, smem in GPUS:
                with tb.target_limits(sms, smem, 16 << 30):
                    one = walk(tb._contraction_default(p, {"s0": 1}))
                    for M in (8, 64, 65, 128, 256, 512):
                        assert walk(tb._contraction_default(p, {"s0": M})) == one, (dtype, N, Kd, M)


def test_tiles_follow_the_row_bucket():
    p = det_plan(linear(960, 960))     # plain rows: folded ones take one tile (FOLDED_TILE)
    with tb.target_limits(58, 101376, 24 << 30):     # an L4
        small = [tb.default_config(p, {"s0": M}) for M in (1, 2, 4, 5, 8, 9, 16)]
        # up to 16 rows: one 16 row tile, BN narrowed until the SMs are full, one warp
        assert all(c == tb._cfg(16, 16, 64, 1, 3) for c in small)
        c32, c64 = tb.default_config(p, {"s0": 32}), tb.default_config(p, {"s0": 64})
        # the bucket's rows in one tile (the weight is read once), enough programs for the SMs
        assert c32["BM"] == 32 and c64["BM"] == 64
        for M, c in ((17, tb.default_config(p, {"s0": 17})), (32, c32), (64, c64)):
            assert tb._programs(M, 960, c["BM"], c["BN"]) >= tb._waves(64) // 2
        assert tb.default_config(p, {"s0": 17}) == c32 and tb.default_config(p, {"s0": 33}) == c64
    # a narrow weight cannot fill the SMs with whole bucket tiles: shorter tiles, same K walk
    kv = det_plan(linear(320, 960))
    with tb.target_limits(58, 101376, 24 << 30):
        c = tb.default_config(kv, {"s0": 32})
        assert c["BM"] == 16 and c["BN"] == 16 and walk(c) == (64, True)


@pytest.mark.parametrize("dtype,tf32", [("float32", False), ("float32", True), ("bfloat16", False)])
def test_folded_rows_take_one_tile_at_every_row_count(dtype, tf32, tmp_path, monkeypatch):
    """Another tile changed the bits of folded rows on an L4, so until bitwise evidence exists there
    a deterministic folded contraction has one launch config per GPU: no row count, no bucket and no
    TRUESTAR_BUCKET_TILES file moves it. Plain rows keep the bucket tiles."""
    f = tmp_path / "tiles.json"
    f.write_text(json.dumps({"ieee": {"8": [16, 32, 32, 1, 2], "32": [32, 32, 32, 2, 2]}}))
    opts = {"allow_tf32": True} if tf32 else {}
    for N, Kd in WEIGHTS:
        p = det_plan(linear(N, Kd, dtype, fold=True), **opts)
        assert p.fold
        for sms, smem in GPUS:
            with tb.target_limits(sms, smem, 16 << 30):
                monkeypatch.delenv("TRUESTAR_BUCKET_TILES", raising=False)
                cfgs = [tb.default_config(p, {"s0": M}) for M in ROWS]
                monkeypatch.setenv("TRUESTAR_BUCKET_TILES", str(f))
                cfgs += [tb.default_config(p, {"s0": M}) for M in ROWS]
                # half precision decode rows with K chunks take DECODE_TILE (order free: BN, warps
                # and stages, the K walk unchanged), every other row count the one FOLDED_TILE
                dec = [tile(c) for M, c in zip(ROWS + ROWS, cfgs) if tb._decode_tile(p, {"s0": M})]
                rest = [tile(c) for M, c in zip(ROWS + ROWS, cfgs) if not tb._decode_tile(p, {"s0": M})]
                assert rest and all(c == rest[0] for c in rest), (N, Kd, sms, cfgs)
                assert all(c == dec[0] for c in dec), (N, Kd, sms, cfgs)
                if dec:
                    assert dtype == "bfloat16" and p.kchunk
                    assert (dec[0]["BM"], dec[0]["BN"], dec[0]["num_warps"], dec[0]["num_stages"]) == tb.DECODE_TILE
                    assert walk(dec[0]) == walk(rest[0])
                if dtype == "bfloat16" and p.kchunk:
                    assert bool(dec) == (tb.DECODE_TILE is not None)
                assert walk(cfgs[0]) == walk(tb.frozen_walk(p, {}))
                nch = -(-Kd // p.kchunk) if p.kchunk else 1
                assert all(c["SPLIT_K"] <= nch for c in cfgs)
                for M in ROWS:
                    assert tb.check_config(p, {"s0": M}, tb.default_config(p, {"s0": M})) is None
                    # tuning (TRUESTAR_FOLDED_TUNE) may time other tiles on the same walk, and keeps
                    # one only when bitwise equal to this default; off, the default is the only one
                    dm = tb.default_config(p, {"s0": M})
                    cands = tb.order_candidates(p, {"s0": M})
                    assert cands[0] == dm
                    assert all(walk(c) == walk(dm) or tb.same_k_chain(p, {"s0": M}, dm, c) for c in cands)
                    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "0")
                    assert tb.order_candidates(p, {"s0": M}) == [dm]
                    monkeypatch.delenv("TRUESTAR_FOLDED_TUNE")
    monkeypatch.delenv("TRUESTAR_BUCKET_TILES", raising=False)
    plain = det_plan(linear(960, 960))
    with tb.target_limits(58, 101376, 24 << 30):
        assert tb.default_config(plain, {"s0": 1}) != tb.default_config(plain, {"s0": 64})


def test_m_bucket_edges():
    assert [tb.m_bucket(m) for m in (1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64)] == \
        [1, 4, 4, 8, 8, 16, 16, 32, 32, 64, 64]
    assert tb.m_bucket(65) is None and tb.m_bucket(4096) is None


def test_constant_row_count_above_the_buckets_keeps_its_measured_tile():
    g = Graph()
    a = g.input("a", (4096, 4096), "float32")
    b = g.input("b", (4096, 4096), "float32")
    (_, kern), = g.fuse({"c": a @ b})
    p = det_plan(kern)
    assert not tb.frozen_walk_applies(p, {})
    assert tb.default_config(p, {}) == tb._fit_shared(p, tb._contraction_heuristic(p, {}))
    # the default mode walks K the same way since 2026-11-29 (tests/test_batch_invariance.py): a
    # symbolic row count takes the frozen walk at every row count, as in deterministic mode
    q = tb.generate(ir.canonicalize(linear(960, 960))[0], {})[1]
    for M in ROWS:
        assert tb.frozen_walk_applies(q, {"s0": M})
        assert tb.default_config(q, {"s0": M}) == tb.default_config(det_plan(linear(960, 960)), {"s0": M})


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("fold", [False, True])
def test_deterministic_tuning_cannot_change_the_k_walk(dtype, fold):
    """The bits of a deterministic contraction follow its config (so tuning is restricted), and
    every config deterministic tuning may time has the default's BK and KTAIL, or is another K block
    of the same half precision tensor core chain (same_k_chain: every K slab full; such a pick runs
    only after its seeded bitwise check, kernel/compiler.py)."""
    for N, Kd in ((4096, 4096), (960, 2560)):
        p = det_plan(linear(N, Kd, dtype, fold))
        for M in (1, 32, 512, 4096):
            env = {"s0": M}
            assert tb.bits_follow_config(p, env)
            d = tb.default_config(p, env)
            cands = tb.order_candidates(p, env)
            assert cands[0] == d
            for c in cands:
                assert tb.check_config(p, env, c) is None
                if walk(c) != walk(d):
                    assert dtype == "bfloat16" and tb.same_k_chain(p, env, d, c), (N, Kd, M, c)
                    assert Kd % c["BK"] == 0 and Kd % d["BK"] == 0
                    continue
                assert tb.order_key(p, env, c) == tb.order_key(p, env, d)
            # a config with another K block is not in the order class of the default
            assert tb.order_key(p, env, dict(d, BK=d["BK"] // 2)) != tb.order_key(p, env, d)
            assert tb.order_key(p, env, dict(d, KTAIL=False)) != tb.order_key(p, env, d)
        # the tile is free on the default's K walk; folded batch axes only with TRUESTAR_FOLDED_TUNE
        # (other tiles changed their bits on an L4, so the tuner's bitwise order check decides)
        assert len(tb.order_candidates(p, {"s0": 4096})) > 1
        if fold:
            os.environ["TRUESTAR_FOLDED_TUNE"] = "0"
            try:
                assert len(tb.order_candidates(p, {"s0": 4096})) == 1
            finally:
                del os.environ["TRUESTAR_FOLDED_TUNE"]


def test_bucket_table_file_changes_tiles_never_the_walk(tmp_path, monkeypatch):
    p = det_plan(linear(4096, 960))
    f = tmp_path / "tiles.json"
    f.write_text(json.dumps({"ieee": {"32": [32, 32, 32, 2, 2]}}))
    with tb.target_limits(58, 101376, 24 << 30):
        before = tb.default_config(p, {"s0": 32})
        monkeypatch.setenv("TRUESTAR_BUCKET_TILES", str(f))
        after = tb.default_config(p, {"s0": 32})
        assert (after["BM"], after["BN"], after["num_warps"], after["num_stages"]) == (32, 32, 2, 2)
        assert walk(after) == walk(before) and after != before
        assert tb.default_config(p, {"s0": 8}) == tb._cfg(16, 32, 64, 1, 3)
        # a row for a small bucket replaces the measured tile there too
        h = tmp_path / "small.json"
        h.write_text(json.dumps({"ieee": {"8": [16, 32, 32, 1, 2]}}))
        monkeypatch.setenv("TRUESTAR_BUCKET_TILES", str(h))
        c8 = tb.default_config(p, {"s0": 8})
        assert (c8["BM"], c8["BN"], c8["num_warps"], c8["num_stages"]) == (16, 32, 1, 2) and walk(c8) == (64, True)
        for bad in ({"ieee": {"32": [32, 32, 32, 2]}}, {"ieee": {"48": [32, 32, 32, 2, 2]}},
                    {"ieee": {"32": [24, 32, 32, 2, 2]}}, {"fp8": {"32": [32, 32, 32, 2, 2]}},
                    {"ieee": {"32": [32, 16, 32, 2, 2]}}):
            g = tmp_path / f"bad{len(str(bad))}_{sorted(bad)[0]}_{abs(hash(json.dumps(bad))) % 9973}.json"
            g.write_text(json.dumps(bad))
            monkeypatch.setenv("TRUESTAR_BUCKET_TILES", str(g))
            with pytest.raises(ValueError, match="TRUESTAR_BUCKET_TILES"):
                tb.default_config(p, {"s0": 32})


def test_serve_row_padding_stays_inside_one_tile_bucket():
    """The server pads a step's rows to a power of two and replays one CUDA graph per padded
    count; padding never moves a step into another tile bucket."""
    from truestar.serve.engine import bucket
    for n in range(1, 65):
        assert tb.m_bucket(bucket(n)) == tb.m_bucket(n)


# ------------------------------------------------------------------ CUDA: the bits


def _data(N, Kd, dtype, rows=64, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, Kd, device="cuda", generator=gen).to(dtype)
    w = (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dtype)
    r = torch.randn(rows, N, device="cuda", generator=gen).to(dtype)
    return x, w, r


@gpu
@pytest.mark.parametrize("dtype,N,Kd,tol", [("float32", 960, 960, 1e-5), ("float32", 320, 2560, 1e-5),
                                            ("float32", 4160, 1000, 1e-5), ("bfloat16", 960, 960, 2e-2),
                                            ("bfloat16", 1024, 4096, 2e-2), ("float16", 3000, 4096, 4e-3)])
@pytest.mark.parametrize("fold", [False, True])
def test_a_row_alone_equals_the_row_inside_every_bucket_bitwise(dtype, N, Kd, tol, fold):
    """Row r computed alone, and inside 2, 4, 5, 8, 16, 17, 32, 33 and 64 rows: the same bits, with
    the tile changing between buckets; float64 agreement; the same bits on a second run."""
    dt = getattr(torch, dtype)
    x, w, r = _data(N, Kd, dt)
    kern = linear(N, Kd, dtype, fold, residual=True)
    f = K.compile(kern, "cuda", deterministic=True)

    def run(xs, rs):
        if fold:
            return f(x=xs[:, None, :].contiguous(), w=w, r=rs[:, None, :].contiguous()).reshape(len(xs), N)
        return f(x=xs.contiguous(), w=w, r=rs.contiguous())
    alone = torch.cat([run(x[i:i + 1], r[i:i + 1]) for i in (0, 1, 31, 63)])
    ref = (x.double() @ w.double().T + r.double())
    for M in (2, 4, 5, 8, 16, 17, 32, 33, 64):
        out = run(x[:M], r[:M])
        assert torch.equal(out, run(x[:M], r[:M])), M                     # run to run
        err = ((out.double() - ref[:M]).abs().max() / ref[:M].abs().max()).item()
        assert err < tol, (M, err)
        for j, i in enumerate((0, 1, 31, 63)):
            if i < M:
                assert torch.equal(out[i], alone[j]), (M, i)
        # the batch's last rows placed first: a row's bits do not follow its position either
        back = run(x[:M].flip(0), r[:M].flip(0))
        assert torch.equal(back.flip(0), out), M
    by_rows = {L.env["s0"]: L.config for L in f._fast.values() if L.config is not None}
    assert len({walk(c) for c in by_rows.values()}) == 1
    assert by_rows[1]["BM"] == 16 and by_rows[32]["BM"] in (16, 32) and by_rows[64]["BM"] in (16, 32, 64)
    # (a narrow weight takes the narrowest tile in every bucket, so the tiles need not differ here;
    # test_every_tile_deterministic_tuning_may_pick_gives_the_default_bits compares distinct tiles)


@gpu
@pytest.mark.parametrize("dtype,N,Kd", [("float32", 960, 960), ("float32", 320, 2560), ("bfloat16", 960, 960),
                                         ("bfloat16", 1024, 4096), ("float16", 3000, 4096)])
def test_folded_tiles_are_row_count_independent_on_cuda(dtype, N, Kd, monkeypatch):
    """Every launch of a folded deterministic contraction, from 1 to 256 rows, really uses one
    config (two for half precision with K chunks: DECODE_TILE up to DECODE_SPLIT_ROWS rows, then
    FOLDED_TILE, on one K walk), and a row has the bits it has alone. The K 4096 weights reach
    FOLDED_TUNE_WORK at many rows, whose tuned tile is checked bitwise elsewhere
    (tests/test_folded_tune.py): tuning is off for them here, so the default tiles are compared."""
    if Kd > 1024:
        monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "0")
    dt = getattr(torch, dtype)
    x, w, r = _data(N, Kd, dt, rows=256)
    f = K.compile(linear(N, Kd, dtype, fold=True, residual=True), "cuda", deterministic=True)

    def run(M, at=0):
        return f(x=x[at:at + M, None, :].contiguous(), w=w, r=r[at:at + M, None, :].contiguous()).reshape(M, N)
    alone = {i: run(1, i)[0].clone() for i in (0, 1, 31, 63, 200)}
    for M in (2, 4, 5, 8, 16, 17, 32, 33, 64, 65, 128, 256):
        out = run(M)
        for i, a in alone.items():
            if i < M:
                assert torch.equal(out[i], a), (M, i)
    by_rows = {L.env["s0"]: L.config for L in f._fast.values() if L.config is not None}
    assert len(by_rows) >= 13
    small = [tile(c) for M, c in by_rows.items() if M <= tb.DECODE_SPLIT_ROWS]
    big = [c for M, c in by_rows.items() if M > tb.DECODE_SPLIT_ROWS]
    assert all(c == big[0] for c in big), by_rows
    assert len({walk(c) for c in by_rows.values()}) == 1, by_rows
    if dtype == "float32" or Kd <= 1024:
        assert all(c == tile(big[0]) for c in small), by_rows
    else:     # the decode tile, on the same K walk
        assert all(c == small[0] for c in small) and small[0]["BN"] == tb.DECODE_TILE[1], by_rows


@gpu
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_every_tile_deterministic_tuning_may_pick_gives_the_default_bits(dtype):
    dt = getattr(torch, dtype)
    N, Kd = 960, 2560 if dtype == "float32" else 960
    x, w, _ = _data(N, Kd, dt, rows=32)
    kern = linear(N, Kd, dtype, fold=False)   # folded rows tune nothing (order_candidates)
    xs = x.contiguous()
    f = K.compile(kern, "cuda", deterministic=True)
    ref = f(x=xs, w=w)
    p, env = f.art.plan, {"s0": 32}
    cands = tb.order_candidates(p, env)
    assert len(cands) > 1
    for c in cands:
        out = K.compile(kern, "cuda", deterministic=True, _config=c)(x=xs, w=w)
        assert torch.equal(out, ref), c


@gpu
def test_forced_tuning_of_a_deterministic_contraction_keeps_the_walk_and_the_bits(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    K.clear_memory_cache()
    x, w, _ = _data(2048, 1024, torch.float32, rows=64)
    kern = linear(2048, 1024)
    ref = K.compile(kern, "cuda", deterministic=True, tune=False)(x=x, w=w)
    ck = K.compile(kern, "cuda", deterministic=True, tune=True)
    out = ck(x=x, w=w)
    (_, cfg, src), = ck.launch_configs()
    p, env = ck.art.plan, {"s0": 64}
    assert src in ("order tuned", "pinned")
    assert walk(cfg) == walk(tb.default_config(p, env)) == walk(tb.frozen_walk(p, env))
    assert torch.equal(out, ref)
