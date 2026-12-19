"""The serial chunk weight gradient (conv_bwd.WG_SERIAL, _wgrad_cl_kernel's SER): one program per output
tile sums every image chunk of wgrad_split in order and adds the chunks' float32 sums left to right in
registers, so the float32 partials and their ordered sum launch go away. Speed only: the chunks, the
order of k inside each and the adds over the chunks are the split's. The config tests pin the table
entries (they fail on the earlier tables); the GPU tests require the bits of the split path on every
resnet18 weight gradient shape, on the table entry and on a forced serial run of every layer."""

import pytest
import torch

from truestar.compiler import conv_bwd as CB


def _has_gpu():
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return torch.cuda.is_available()


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")

# resnet18's per tap weight gradients (C, O, K, stride, pad, H): layer key (C, O, K, K, stride, OH, OW)
LAYERS = [(64, 64, 3, 1, 1, 56), (64, 128, 3, 2, 1, 56), (64, 128, 1, 2, 0, 56), (128, 128, 3, 1, 1, 28),
          (128, 256, 3, 2, 1, 28), (128, 256, 1, 2, 0, 28), (256, 256, 3, 1, 1, 14), (256, 512, 3, 2, 1, 14),
          (256, 512, 1, 2, 0, 14), (512, 512, 3, 1, 1, 7)]

# the table entries this change adds: dtype class -> {layer key: serial config}
NEW = {
    "b16": {(256, 512, 1, 1, 2, 7, 7): (32, 32, 64, 4, 3, True, True)},
}


def _key(C, O, K, s, p, H):
    OH = (H + 2 * p - K) // s + 1
    return (C, O, K, K, s, OH, OH)


def test_serial_table_has_the_measured_entries():
    for kind, rows in NEW.items():
        dt = torch.bfloat16 if kind == "b16" else torch.float32
        for key, cfg in rows.items():
            assert CB.wgrad_serial_config(dt, False, key) == cfg, (kind, key)


def test_the_switch_turns_the_serial_plan_off(monkeypatch):
    key = (128, 256, 1, 1, 2, 14, 14)
    monkeypatch.setitem(CB.WG_SERIAL, "b16", {key: (32, 32, 32, 4, 3, False, False)})
    assert CB.wgrad_serial_config(torch.bfloat16, False, key) is not None
    monkeypatch.setattr("truestar.compiler.conv_bwd.WGRAD_SERIAL", False)
    assert CB.wgrad_serial_config(torch.bfloat16, False, key) is None


def test_the_workspace_estimate_covers_the_serial_and_the_split_plan(monkeypatch):
    """The memory planner's workspace for a layer with a serial entry is never below the split's:
    the switch is read per call, so the estimate holds the larger plan."""
    key = (64, 128, 3, 3, 2, 28, 28)
    x = torch.empty(32, 64, 56, 56, dtype=torch.bfloat16, device="meta")
    g = torch.empty(32, 128, 28, 28, dtype=torch.bfloat16, device="meta")
    monkeypatch.setitem(CB.WG_SERIAL, "b16", {})
    split = sum(CB.output_and_workspace("conv2d_weight_grad", x, g, (3, 3), 2, 1)[2])
    monkeypatch.setitem(CB.WG_SERIAL, "b16", {key: (32, 32, 32, 4, 3, True, True)})
    both = sum(CB.output_and_workspace("conv2d_weight_grad", x, g, (3, 3), 2, 1)[2])
    assert both >= split


def _operands(C, O, K, s, p, H, N, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(N, C, H, H, device="cuda", generator=gen).to(dtype)
    OH = (H + 2 * p - K) // s + 1
    g = torch.randn(N, O, OH, OH, device="cuda", generator=gen).to(dtype)
    return x, g


class _Count:
    def __init__(self, k):
        self.k, self.n = k, 0

    def __getitem__(self, grid):
        self.n += 1
        return self.k[grid]


@needs_gpu
@pytest.mark.parametrize("dtype,N", [(torch.bfloat16, 32), (torch.float32, 16), (torch.bfloat16, 5)])
@pytest.mark.parametrize("layer", LAYERS)
def test_serial_chunks_give_the_bits_of_the_split(layer, dtype, N, monkeypatch):
    """Every resnet18 per tap weight gradient at its training batch (and an odd one): the serial plan on
    the layer's split config and on the table entry (if any) is bitwise the two launch split path."""
    C, O, K, s, p, H = layer
    key = _key(*layer)
    x, g = _operands(C, O, K, s, p, H, N, dtype, 41)
    S = CB.wgrad_split(dtype, False, C * K * K, O, N * key[5] * key[6], key)[0]
    monkeypatch.setattr("truestar.compiler.conv_bwd.WGRAD_SERIAL", False)
    ref = CB.conv_weight_grad(x, g, (K, K), s, p)
    monkeypatch.setattr("truestar.compiler.conv_bwd.WGRAD_SERIAL", True)
    img = CB.wgrad_image_blocks(dtype, False, key)
    cfgs = [CB.wgrad_cl_config(dtype, False, key)]
    if CB.wgrad_serial_config(dtype, False, key) is not None:
        cfgs.append(CB.wgrad_serial_config(dtype, False, key))
    for cfg in cfgs:
        out = CB.conv_weight_grad(x, g, (K, K), s, p, cl_tiles=tuple(cfg[:7]) + (img, True))
        assert torch.equal(out, ref), (key, cfg, S)
    assert torch.equal(CB.conv_weight_grad(x, g, (K, K), s, p), ref)


@needs_gpu
@pytest.mark.parametrize("K", [1, 3])
def test_a_serial_plan_has_no_float32_partials_and_no_ordered_sum(K, monkeypatch):
    """Fails before (every chunk split wrote S float32 partials and ran the ordered sum): a WG_SERIAL
    layer launches the product kernel once with one chunk slot, no _ordered_sum, and for 3 x 3 the tap
    reorder of one partial only; the result is the split's bitwise."""
    layer = (128, 256, K, 2, K // 2, 28)
    key = _key(*layer)
    x, g = _operands(*layer, 32, torch.bfloat16, 42)
    monkeypatch.setattr("truestar.compiler.conv_bwd.WGRAD_SERIAL", False)
    ref = CB.conv_weight_grad(x, g, (K, K), 2, K // 2)
    monkeypatch.setattr("truestar.compiler.conv_bwd.WGRAD_SERIAL", True)
    cfg = CB.wgrad_cl_config(torch.bfloat16, False, key)
    monkeypatch.setitem(CB.WG_SERIAL, "b16", {key: tuple(cfg)})
    assert CB.wgrad_split(torch.bfloat16, False, 128 * K * K, 256, 32 * 196, key)[0] > 1
    real = CB._wgrad_cl_kernel
    grids = []

    class Seen:
        def __getitem__(self, grid):
            grids.append(grid)
            return real[grid]
    sums, taps = _Count(CB._ordered_sum), _Count(CB._ordered_sum_taps)
    monkeypatch.setattr(CB, "_wgrad_cl_kernel", Seen())
    monkeypatch.setattr(CB, "_ordered_sum", sums)
    monkeypatch.setattr(CB, "_ordered_sum_taps", taps)
    out = CB.conv_weight_grad(x, g, (K, K), 2, K // 2)
    assert torch.equal(out, ref)
    assert len(grids) == 1 and grids[0][2] == 1
    assert sums.n == 0 and taps.n == (1 if K > 1 else 0)
    plan = list(CB._PLANS.values())[-1]
    assert all(dt != torch.float32 for _, _, dt in plan.bufs), plan.bufs


@needs_gpu
def test_serial_plan_replays_in_a_cuda_graph_with_the_same_bits(monkeypatch):
    layer = (256, 256, 3, 1, 1, 14)
    key = _key(*layer)
    x, g = _operands(*layer, 32, torch.bfloat16, 43)
    monkeypatch.setattr("truestar.compiler.conv_bwd.WGRAD_SERIAL", False)
    ref = CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    monkeypatch.setattr("truestar.compiler.conv_bwd.WGRAD_SERIAL", True)
    monkeypatch.setitem(CB.WG_SERIAL, "b16", {key: tuple(CB.wgrad_cl_config(torch.bfloat16, False, key))})
    CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    torch.cuda.synchronize()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    torch.cuda.current_stream().wait_stream(st)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref)


# ----------------------------------------------------------------------------- the sum launches' blocks

def _has_triton():
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


needs_triton = pytest.mark.skipif(not _has_triton(), reason="needs Triton")


def _plan(N, layer, dtype, monkeypatch):
    C, O, K, s, p, H = layer
    OH = (H + 2 * p - K) // s + 1
    x = torch.empty(N, C, H, H, dtype=dtype, device="meta")
    g = torch.empty(N, O, OH, OH, dtype=dtype, device="meta")
    return CB._wgrad_build(x, g, (K, K), (s, s), (p, p), (1, 1), False, None, None, None)


def _runs(plan, fn):
    return [r for r in plan.runs if r.fn is fn]


@needs_triton
def test_a_small_ordered_sum_runs_blocks_of_128(monkeypatch):
    """Fails before (every _ordered_sum ran blocks of 1024: bfloat16 l2_1x1s2 at batch 32, 8192 values
    of 32 partials, took 8 programs and 6.4 us; 3.0 us at 128): at least 256 programs down to 128."""
    sums = _runs(_plan(32, (64, 128, 1, 2, 0, 56), torch.bfloat16, monkeypatch), CB._ordered_sum)
    assert len(sums) == 1 and sums[0].meta["BE"] == 128 and sums[0].grid == (64,)
    sums = _runs(_plan(16, (256, 512, 1, 2, 0, 14), torch.float32, monkeypatch), CB._ordered_sum)
    assert sums[0].meta["BE"] == 512


@needs_triton
def test_one_partial_is_turned_in_rows_of_128_channels(monkeypatch):
    """Fails before (the turn of one tap major partial ran 8 o x 32 c blocks: bfloat16 l4_3x3, 10.9 us;
    6.7 at 1 x 128): one partial of a layer with 512 or more such rows takes BO 1, BC 128."""
    taps = _runs(_plan(32, (512, 512, 3, 1, 1, 7), torch.bfloat16, monkeypatch), CB._ordered_sum_taps)
    assert len(taps) == 1 and (taps[0].meta["BO"], taps[0].meta["BC"]) == (1, 128)
    taps = _runs(_plan(32, (256, 256, 3, 1, 1, 14), torch.bfloat16, monkeypatch), CB._ordered_sum_taps)
    assert (taps[0].meta["BO"], taps[0].meta["BC"]) == (4, 32)      # 8 partials: the earlier blocks


@needs_gpu
@pytest.mark.parametrize("dtype,N,layer", [
    (torch.bfloat16, 32, (64, 128, 1, 2, 0, 56)), (torch.bfloat16, 32, (128, 256, 1, 2, 0, 28)),
    (torch.float32, 16, (256, 512, 1, 2, 0, 14)), (torch.float32, 16, (64, 128, 1, 2, 0, 56)),
    (torch.bfloat16, 32, (512, 512, 3, 1, 1, 7)), (torch.bfloat16, 32, (256, 512, 3, 2, 1, 14)),
    (torch.float32, 16, (512, 512, 3, 1, 1, 7))])
def test_the_sum_blocks_keep_the_bits_of_the_earlier_blocks(dtype, N, layer):
    """The new blocks of _ordered_sum and of the one partial turn give the earlier blocks' bits (each
    value's adds are its own, in chunk order, whatever the block)."""
    C, O, K, s, p, H = layer
    x, g = _operands(C, O, K, s, p, H, N, dtype, 44)
    out = CB.conv_weight_grad(x, g, (K, K), s, p)
    plan = CB._wgrad_build(x, g, (K, K), (s, s), (p, p), (1, 1), False, None, None, None)
    old = []
    for r in plan.runs:
        if r.fn is CB._ordered_sum:
            E = r.args[3]
            r = CB._Run(r.fn, (-(-E // 1024),), r.args, dict(r.meta, BE=1024))
        elif r.fn is CB._ordered_sum_taps:
            BOs, KKP = 4096 // (32 * r.meta["KKP"]), r.meta["KKP"]
            while BOs > 1 and -(-O // BOs) * -(-C // 32) < 512:
                BOs //= 2
            r = CB._Run(r.fn, (-(-O // BOs) * -(-C // 32),), r.args, dict(r.meta, BO=BOs, BC=32, KKP=KKP))
        old.append(r)
    assert old != plan.runs
    plan.runs = old
    assert torch.equal(plan(x, g), out)
