"""A mean over a symbolic dim whose sum is stored before the division (2026-11-30): the kernel that
divides by dim(B) reads only the stored sum (shape [1]), so no input carried B and the kernel could
not bind it (ShapeError "symbol B is not the size of any input dim"). Seen in the MSE loss of an
encoder layer training step with a dynamic batch, on the CPU and CUDA."""

import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_meansym_"))

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402
from truestar.ir import reference as iref  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reduce_merge", ["1", "0"])
def test_mean_over_a_symbolic_batch_binds_the_batch(device, reduce_merge, monkeypatch):
    """The mean of [B, 16, 64] over every dim, compiled with B symbolic, run at two batch sizes:
    the values of the float64 reference within the float32 bar (fails before with ShapeError)."""
    monkeypatch.setenv("TRUESTAR_REDUCE_MERGE", reduce_merge)
    b = Builder("mean_sym")
    x = b.input("x", torch.float32, ("B", 16, 64))
    y = b.op("mean", x, dims=[0, 1, 2], keepdim=False)
    prog = b.build([y])
    cp = compile_program(prog, device, "float32")
    for n in (3, 5):
        xs = torch.randn(n, 16, 64, generator=torch.Generator().manual_seed(n))
        got = cp([xs.to(device)])[0].cpu().double()
        want = iref.run(prog, xs)[0]
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-7), (n, got, want)


@pytest.mark.parametrize("device", DEVICES)
def test_encoder_layer_mse_step_with_a_dynamic_batch(device):
    """The case that found it: an encoder layer AdamW bf16 step with MSE and a symbolic batch,
    first call verified."""
    torch.manual_seed(0)
    model = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True).eval()
    prog = ir.import_module(model, (torch.randn(2, 16, 64),), dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.MSE(), T.AdamW(1e-3, weight_decay=0.01), params=model,
                            amp=T.AutocastPolicy(torch.bfloat16))
    cs = CompiledTrainStep(st, device, verify="all")
    g = torch.Generator().manual_seed(1)
    for n in (4, 3):
        x, y = torch.randn(n, 16, 64, generator=g), torch.randn(n, 16, 64, generator=g)
        loss = cs(x.to(device), y.to(device), lr=1e-3)[0]
        assert torch.isfinite(loss).all()


@pytest.mark.parametrize("device", DEVICES)
def test_rewritten_mean_keeps_the_bits_of_the_kernel_division(device, monkeypatch):
    """Where the kernel rule could bind B (the sum inlined in the mean's kernel), the sum divided by
    a dim_scalar tensor gives the same bits as dividing by dim(B) inside the kernel."""
    from truestar.compiler import coverage_rules as CR
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")      # the two plans differ by this pass only
    b = Builder("mean_bits")
    x = b.input("x", torch.float32, ("B", 16, 64))
    y = b.op("mean", x, dims=[0, 1, 2], keepdim=False)
    z = b.op("mean", x, dims=[0], keepdim=True)
    prog = b.build([y, z])
    new = compile_program(prog, device, "float32")
    monkeypatch.setattr(CR, "mean_symbolic_divisors", lambda p, opts=None: p)
    old = compile_program(prog, device, "float32")
    xs = torch.randn(7, 16, 64, generator=torch.Generator().manual_seed(3)).to(device)
    for a, c in zip(new([xs]), old([xs])):
        assert torch.equal(a, c)



@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_pure_16_bit_mean_divides_by_the_exact_batch(device, dtype):
    """a pure 16 bit compile stored the dim_scalar divisor in 16 bits, so B = 257
    divided by 256 (0.4% off). Fails before, passes after: the mean of 255/128 over [257, 4, 8] is
    255/128 exactly with the right divisor and 2.0 with 256."""
    b = Builder("mean16")
    x = b.input("x", torch.float32, ("B", 4, 8))
    y = b.op("mean", x, dims=[0, 1, 2], keepdim=False)
    z = b.op("mean", x, dims=[0], keepdim=False)
    prog = b.build([y, z])
    cp = compile_program(prog, device, dtype)
    td = getattr(torch, dtype)
    c = 255 / 128                    # exact in both: c * 257 / 256 rounds to 2.0, c * 257 / 257 is c
    xs = torch.full((257, 4, 8), c)
    got = cp([xs.to(device, td)])
    assert float(got[0].float()) == c, float(got[0].float())
    assert bool((got[1].float() == c).all()), got[1].float().unique()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_pure_16_bit_step_with_a_stored_loss_sum_binds_the_batch(device, dtype):
    """A pure 16 bit training step with an MSE loss over a symbolic batch: the loss sum is stored
    before the division, so the dividing kernel read only the sum ([1]) and could not bind B
    ('symbol B is not the size of any input dim'). After: the divisor is an exact integer scalar
    input on the device, widened inside the kernel; two batch sizes, first call verified."""
    torch.manual_seed(0)
    model = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True).eval()
    prog = ir.import_module(model, (torch.randn(2, 16, 64),), dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.MSE(), T.SGD(1e-2), params=model)
    cs = CompiledTrainStep(st, device, dtype=dtype, verify="all")
    g = torch.Generator().manual_seed(1)
    for n in (4, 3):
        x, y = torch.randn(n, 16, 64, generator=g), torch.randn(n, 16, 64, generator=g)
        loss = cs(x.to(device), y.to(device), lr=1e-2)[0]
        assert torch.isfinite(loss).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_pure_16_bit_symbolic_mean_has_the_bits_of_the_static_one(device, dtype):
    """The int32 divisor widened in the kernel gives the bits of a program whose batch is static
    (dim(B) a constant in the kernel), for the full mean and the mean over the batch."""
    def prog(batch):
        b = Builder("mean_static" if isinstance(batch, int) else "mean_sym16")
        x = b.input("x", torch.float32, (batch, 4, 8))
        return b.build([b.op("mean", x, dims=[0, 1, 2], keepdim=False),
                        b.op("mean", x, dims=[0], keepdim=False)])
    td = getattr(torch, dtype)
    xs = torch.randn(257, 4, 8, generator=torch.Generator().manual_seed(5)).to(device, td)
    sym = compile_program(prog("B"), device, dtype)([xs])
    fixed = compile_program(prog(257), device, dtype)([xs])
    for a, c in zip(sym, fixed):
        assert torch.equal(a, c)


SEEDS = range(24)
CASES = [("float32", False), ("bfloat16", False), ("float16", False), ("bfloat16", True), ("float16", True)]
CAP_UNDER = (1, 273)      # 273 * 60 = 16380: the merged axis stays within lower.REDUCE_MERGE_MAX (16384)
CAP_OVER = (274, 600)     # 274 * 60 = 16440: never merged, at any size of the range
CAP_ACROSS = (1, 600)     # merged at 273 and below, apart at 274 and above: no one plan matches


def _two_means(batch, rng=CAP_UNDER):
    b = Builder("mean_static" if isinstance(batch, int) else "mean_sym")
    if not isinstance(batch, int):
        b.symbol(batch, *rng)
    x = b.input("x", torch.float32, (batch, 6, 10))
    return b.build([b.op("mean", x, dims=[0, 1, 2], keepdim=False),
                    b.op("mean", x, dims=[0], keepdim=False)])


def _mismatches(device, dtype, mixed, batches, rng=CAP_UNDER, seeds=SEEDS):
    td = getattr(torch, dtype)
    sym = compile_program(_two_means("B", rng), device, dtype, mixed=mixed)
    bad = []
    for n in batches:
        fixed = compile_program(_two_means(n), device, dtype, mixed=mixed)
        for seed in seeds:
            g = torch.Generator().manual_seed(1000 * n + seed)
            xs = (torch.randn(n, 6, 10, generator=g) * 3 + 0.5).to(device, td)
            for k, (a, c) in enumerate(zip(sym([xs]), fixed([xs]))):
                if not torch.equal(a, c):
                    bad.append((n, seed, k))
    return bad


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,mixed", CASES)
def test_symbolic_batch_mean_divides_once_like_the_static_program(device, dtype, mixed, monkeypatch):
    """the full mean over a symbolic batch divided twice (sum / B / 60) while the
    static program divides its sum once by the whole count (B * 60), so the bits differed on most
    seeds, float32 too (60 is not a power of two, so the second rounding shows). After: one exact
    integer divisor, B * 60, divided once. With one reduced axis per kernel
    (TRUESTAR_REDUCE_MERGE=0) the division is all that differed: 24 seeds, B in 3, 7, 9, 257, the
    full mean and the mean over the batch, torch.equal against the program compiled with B fixed."""
    monkeypatch.setenv("TRUESTAR_REDUCE_MERGE", "0")
    assert not _mismatches(device, dtype, mixed, (3, 7, 9, 257))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,mixed", CASES)
def test_symbolic_batch_mean_has_the_static_bits_under_the_merge_cap(device, dtype, mixed):
    """The summation order: B declared 1 to 273, so [B, 6, 10] is one merged axis of
    B * 60 terms at every size, as the static program merges it (lower._reduce_runs); and a batch
    of at most 8 (the mean over dim 0) is added first to last at run time, as the static kernel
    writes it out (triton_backend.unrolled_when_short). Before: 60 then B, and a tree sum at B = 7.
    24 seeds, B in 1 to 9, 100, 257, 273, both means, torch.equal."""
    assert not _mismatches(device, dtype, mixed, tuple(range(1, 10)) + (100, 257, 273))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,mixed", [("float32", False), ("bfloat16", True)])
def test_symbolic_batch_mean_has_the_static_bits_over_the_merge_cap(device, dtype, mixed):
    """B declared 274 to 600: never merged, at any size of the range, in either program (8 seeds,
    B in 274, 275, 600)."""
    assert not _mismatches(device, dtype, mixed, (274, 275, 600), rng=CAP_OVER, seeds=range(8))


@pytest.mark.parametrize("device", DEVICES)
def test_bitwise_static_refuses_a_range_across_the_merge_cap(device):
    """B declared 1 to 600: a static compile merges [B, 6, 10] at 273 and below but not above, so no
    one plan sums in the static order at every size: compile_dynamic(bitwise_static=True) refuses
    with TS1429, and accepts the ranges on either side of the cap."""
    from truestar.compiler.dynamic import DynamicShapeError, compile_dynamic
    with pytest.raises(DynamicShapeError) as e:
        compile_dynamic(_two_means("B", CAP_ACROSS), device=device)
    assert e.value.code == "TS1429", str(e.value)
    for rng in (CAP_UNDER, CAP_OVER):
        compile_dynamic(_two_means("B", rng), device=device)
