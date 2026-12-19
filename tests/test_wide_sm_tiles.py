"""Strict float32 contractions on GPUs with more SMs than the reference take smaller tiles when the
reference tile leaves most SMs idle (kernel/triton_backend._wide_sm_ieee): the rule on CPU, and on
CUDA the outputs equal the reference tile's bit for bit."""

import pytest
import torch

from truestar.kernel import triton_backend as tb


def _progs(M, N):
    return lambda bm, bn: tb._programs(M, N, bm, bn)


def test_a_quarter_wave_launch_shrinks_to_one_wave():
    c = tb._cfg(128, 64, 16, 4, 3)
    got = tb._wide_sm_ieee(c, _progs(512, 512), 142)          # 32 programs on 142 SMs
    assert (got["BK"], got["KTAIL"], got["SPLIT_K"], got["num_stages"]) == (16, True, 1, 3)
    assert tb._programs(512, 512, got["BM"], got["BN"]) >= 142
    assert (got["BM"], got["BN"], got["num_warps"]) == (32, 32, 2)
    got = tb._wide_sm_ieee(c, _progs(512, 256), 142)          # 16 programs
    assert (got["BM"], got["BN"]) == (16, 32) and got["num_warps"] == 1


def test_launches_with_enough_programs_keep_their_tile():
    c2 = tb._cfg(128, 64, 16, 4, 3)
    assert tb._wide_sm_ieee(c2, _progs(4096, 4096), 142) is c2   # 2048 programs
    assert tb._wide_sm_ieee(c2, _progs(1024, 512), 142) is c2    # 64 programs, 64 * 4 > 142


def test_tiny_outputs_stop_at_16():
    c = tb._cfg(128, 64, 16, 4, 3)
    got = tb._wide_sm_ieee(c, _progs(16, 16), 142)
    assert (got["BM"], got["BN"]) == (16, 16)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_wide_sm_tiles_give_the_reference_tile_bits_cuda(opt):
    """The S6 training step (MLP 256-512-512-10, B64, float32: its weight gradients with the update
    in the epilogue are 512 x 512 and 512 x 256 over 64 rows) compiled for this GPU and compiled as
    on the 70 SM reference: three steps leave bit equal params, state and loss. On a GPU with more
    than REF_SMS SMs the two compiles must also have launched different tiles (else nothing was
    compared)."""
    from torch import nn
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).eval()
    g = torch.Generator().manual_seed(8)
    x = torch.randn(64, 256, generator=g).cuda()
    y = torch.randint(0, 10, (64,), generator=g).cuda()
    tiles = []
    orig = tb.prepare

    def spy(module, k, p, env, config=None, tickets=True):
        out = orig(module, k, p, env, config, tickets)
        if p.kind == "contraction":
            c = config or tb.default_config(p, env)
            tiles.append((c["BM"], c["BN"]))
        return out

    def run():
        prog = ir.import_module(m, (torch.randn(2, 256),), dynamic_shapes=({0: Dim("B", max=128)},))
        o = T.AdamW(1e-3, weight_decay=0.01) if opt == "adamw" else T.SGD(1e-3, momentum=0.9)
        cs = CompiledTrainStep(T.build_train_step(prog, T.CrossEntropy(), o, params=m), "cuda")
        for _ in range(3):
            loss = cs(x, y, lr=1e-3)[0]
        torch.cuda.synchronize()
        return loss, {n: t.clone() for n, t in cs.carried_state().items()}
    monkey = pytest.MonkeyPatch()
    monkey.setattr(tb, "prepare", spy)
    try:
        here = run()
        mine = sorted(set(tiles))
        tiles.clear()
        _, smem, mem = tb.device_limits()
        with tb.target_limits(tb.REF_SMS, smem, mem, nvidia=True):
            ref = run()
        theirs = sorted(set(tiles))
    finally:
        monkey.undo()
    if tb.device_limits()[0] >= 32 * tb.WIDE_SM_IDLE:     # the 512 x 512 product: 32 reference programs
        assert mine != theirs, (mine, theirs)
    assert torch.equal(here[0].view(torch.int32), ref[0].view(torch.int32))
    for n in here[1]:
        a, b = here[1][n], ref[1][n]
        assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)), n
