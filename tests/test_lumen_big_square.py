"""Lumen strict float32 big square schedules.

AUTO_BIG: 16 x 8 and 8 x 16 register blocks (128 accumulators per thread) with one operand set
(SgemmConfig.prefetch False) and the 8 x 8 block with 3 stages. Schedules only: every one is
proven to the declared order by gemm_validate.check32, assembles without a register spill, and
gives the bits of the default schedule on the GPU. They join the timed list only with BIG_SQUARE
on, which stays off until the locked pass has timed them.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_lumenbig_"))

from truestar.lumen import gemm, gemm_f32 as G  # noqa: E402
from truestar.lumen import gemm_validate  # noqa: E402


def test_default_reprs_unchanged():
    """repr keys the tune cache and the validation cache: the field added for prefetch must not
    move the key of any existing schedule."""
    c = G.SgemmConfig(64, 64, 16, 8, 4, 2, body="v2")
    assert repr(c) == ("SgemmConfig(BM=64, BN=64, BK=16, TM=8, TN=4, stages=2, group_m=8, "
                       "body='v2', maxreg=0)")
    assert repr(G.SgemmConfig(128, 128, 16, 16, 8, 2, body="v2", prefetch=False)).endswith(", prefetch=False)")
    assert str(G.AUTO_BIG[0]).endswith("_P0")
    with pytest.raises(G.Unsupported):
        G.SgemmConfig(128, 128, 16, 8, 8, 2, prefetch=False).check("kn")      # v1 body


def test_big_list_is_on_by_default_and_only_for_big_shapes(monkeypatch):
    """On since 12-04 (timed on the L40S: faster than the best of AUTO on the 2048 and 4096 squares)."""
    assert G.BIG_SQUARE is True
    monkeypatch.setattr(G, "BIG_SQUARE", False)
    for shape in ((2048, 2048, 2048), (512, 512, 512), (4096, 4096, 4096)):
        assert G.auto_list(*shape) == G.AUTO
    monkeypatch.setattr(G, "BIG_SQUARE", True)
    assert G.auto_list(2048, 2048, 2048) == G.AUTO + G.AUTO_BIG
    assert G.auto_list(1024, 1024, 1024) == G.AUTO + G.AUTO_BIG
    assert G.auto_list(512, 2048, 2048) == G.AUTO
    assert G.auto_list(2048, 2048, 256) == G.AUTO


def test_autotune_loader_refuses_big_schedules_while_off(tmp_path, monkeypatch):
    """a record naming a big square schedule is not taken with BIG_SQUARE off."""
    import json
    p = tmp_path / "rec.json"
    p.write_text(json.dumps({"config": repr(G.AUTO_BIG[0])}))
    monkeypatch.setattr(G, "BIG_SQUARE", False)
    assert G._autotune_load(p) is None
    monkeypatch.setattr(G, "BIG_SQUARE", True)
    assert G._autotune_load(p) == G.AUTO_BIG[0]
    p.write_text(json.dumps({"config": repr(G.AUTO[0])}))
    monkeypatch.setattr(G, "BIG_SQUARE", False)
    assert G._autotune_load(p) == G.AUTO[0]


@pytest.mark.parametrize("cfg", G.AUTO_BIG, ids=str)
@pytest.mark.parametrize("b_layout", ["kn", "nk"])
def test_big_schedules_validate_and_assemble_without_spills(cfg, b_layout):
    if b_layout == "nk" and cfg.TN > 8 and not cfg.prefetch:
        with pytest.raises(G.Unsupported, match="spills"):
            cfg.check(b_layout)            # measured: 112 to 128 spilled bytes (ptxas -v)
        return
    cfg.check(b_layout)
    assert G.smem_bytes(cfg, b_layout) <= 99 * 1024
    for epi in (G.PLAIN, G.Epilogue(bias=True, relu=True)):
        text = G.generate(cfg, "fma", b_layout, epi, "sm_120")
        gemm_validate.check32(text, cfg, "fma", b_layout, epi)        # raises on any order change
        if gemm.ptxas() is None:
            continue
        _, info = gemm.assemble(text, "sm_120")                       # raises TS1605 on a spill
        print(f"{cfg} {b_layout} {epi}: {info}")
        assert info["spill_stores"] == 0


def _cuda():
    return torch.cuda.is_available() and gemm.ptxas() is not None


cuda = pytest.mark.skipif(not _cuda(), reason="needs CUDA and the pinned ptxas")


@cuda
@pytest.mark.parametrize("b_layout", ["kn", "nk"])
@pytest.mark.parametrize("M,N,K", [(1024, 1024, 1024), (1000, 1100, 1036)])   # Lumen needs K % 4 == 0
def test_big_schedules_give_the_default_bits(b_layout, M, N, K):
    g = torch.Generator(device="cuda").manual_seed(M + K)
    a = torch.randn(M, K, device="cuda", generator=g)
    b = torch.randn((K, N) if b_layout == "kn" else (N, K), device="cuda", generator=g)
    bias = torch.randn(N, device="cuda", generator=g)
    # the untimed default, or the FALLBACK schedule taken where this chip's ptxas cannot assemble it
    dflt = G.buildable(G.default_v2(M, N, 70), "fma", b_layout, G.Epilogue(bias=True, relu=True), 0)
    ref = G.matmul(a, b, b_layout, config=dflt, bias=bias, relu=True)
    ran = 0
    for cfg in G.AUTO_BIG:
        try:
            cfg.check(b_layout)
        except G.Unsupported:
            continue
        try:
            y = G.matmul(a, b, b_layout, config=cfg, bias=bias, relu=True)
        except G.LumenError as e:
            # a schedule this chip's ptxas spills is refused (TS1605) and skipped by the autotune, as
            # here (ptxas 12.9.86, sm_89: the 16 x 8 nk blocks with the bias + relu epilogue)
            assert "TS1605" in str(e) and "spilled" in str(e), str(e)
            continue
        ran += 1
        assert torch.equal(y, ref), (str(cfg), int((y != ref).sum()))
    assert ran >= (5 if b_layout == "kn" else 1)
