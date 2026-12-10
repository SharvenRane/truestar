"""The float32 split product attention backward (compiler/attention_bwd.py, PREC "x3") at its 2026-12-06
table: 32 keys per dk and dv program and one pipeline stage. Both are launch choices: each key still
walks the queries in steps of 32 and each query the keys in steps of 32, so the gradients must equal
the earlier table's (64 keys per program, two stages) bit for bit."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("T", [256, 200, 1024])
@pytest.mark.parametrize("causal", [True, False])
def test_the_new_float32_tiles_give_the_old_bits(T, causal):
    from truestar.compiler import attention_bwd as AB
    if AB.precision(torch.float32, False) != "x3":
        pytest.skip("float32 products are not split on this setup")
    assert AB.configs(64, torch.float32, "x3")["kv"] == (32, 32, 4)
    assert AB.stages(64, torch.float32, 101376, "x3") == 1
    g = torch.Generator().manual_seed(T + causal)
    q, k, v, do = (torch.randn((2, 3, T, 64), generator=g).cuda() for _ in range(4))
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal).contiguous()
    new = AB._triton(q, k, v, o, do, 0.125, causal, False).clone()
    old = AB._triton(q, k, v, o, do, 0.125, causal, False, cfg={"kv": (32, 64, 4)}, num_stages=2)
    assert torch.equal(new.view(torch.int32), old.view(torch.int32))


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("T", [200, 1024])
@pytest.mark.parametrize("causal", [True, False])
def test_the_recompute_schedule_takes_32_key_programs_with_the_bits_of_64(D, T, causal):
    """The recompute schedule (the one the dk and dv tile drives; past X3_DS_MAX_T tokens, or with
    TRUESTAR_ATTENTION_X3_STORED=0) at 32 keys per dk and dv program equals 64 keys per program bit
    for bit. Head dim 128 took 64 until 2026-12-09, which Triton 3.8.0 compiles to 106496 B of shared
    memory, over the 101376 B of an A10G: the table's tile must fit there."""
    from truestar.compiler import attention_bwd as AB
    if AB.precision(torch.float32, False) != "x3":
        pytest.skip("float32 products are not split on this setup")
    assert AB.configs(D, torch.float32, "x3")["kv"] == (32, 32, 4)
    g = torch.Generator().manual_seed(T + D + causal)
    q, k, v, do = (torch.randn((2, 3, T, D), generator=g).cuda() for _ in range(4))
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal).contiguous()
    new = AB._triton(q, k, v, o, do, D ** -0.5, causal, False, use_ds=False).clone()
    try:
        old = AB._triton(q, k, v, o, do, D ** -0.5, causal, False, cfg={"kv": (32, 64, 4)}, use_ds=False)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ != "OutOfResources":
            raise
        pytest.skip(f"the 64 key tile is over this GPU's shared memory ({e}); compared where it fits")
    assert torch.equal(new.view(torch.int32), old.view(torch.int32))
