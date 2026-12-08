"""The int32 grid of the exact gradient sum (``ExactDataParallel(grid="int32")``, fixedpoint.GRID_BITS):
30 bits of headroom in place of 62, so the integer sum travels as int32 (4 bytes per entry, DDP's float32
bytes). Checked here: the shifts and their refusals, the error bound against exact rationals, that the
wire is int32, that the bits are the same at W = 1, 2 and 4 over gloo on the flat and the overlapped path,
and that a checkpoint records its grid."""

from __future__ import annotations

import os
from fractions import Fraction

import pytest
import torch

from truestar.parallel import fixedpoint as fp
from truestar.parallel.exact_dp import ExactDataParallel, RankError, run_world
from truestar.parallel.fixedpoint import FixedPointError
from truestar.parallel.transport import LoopbackTransport, Transport

from test_exact_dp import _OneThread, batch, build, loss_fn  # noqa: E402  (the exact dp tests' model)

UNITS, STEPS = 8, 3


def test_shifts_of_the_int32_grid():
    e = torch.tensor([0, 5, -40], dtype=torch.int64)
    assert torch.equal(fp.shifts(e, 8, 30), fp.shifts(e, 8) - 32)
    assert fp.GRID_DTYPE["int32"] == torch.int32 and fp.GRID_BITS == {"int64": 62, "int32": 30}
    fp.shifts(e, 2 ** fp.MAX_C_INT32, 30)
    with pytest.raises(FixedPointError, match="TS1941"):
        fp.shifts(e, 2 ** fp.MAX_C_INT32 + 1, 30)
    fp.shifts(e, 2 ** fp.MAX_C_INT32 + 1)                  # the int64 grid takes it
    with pytest.raises(FixedPointError, match="TS1944"):
        fp.shifts(e, 8, 31)


@pytest.mark.parametrize("n", [1, 7, 256])
def test_int32_sums_fit_and_stay_within_the_error_bound(n):
    """n summands at the block maximum's edge: every encoded value and every partial sum fits int32 (the
    headroom lemma with 30 bits), and the decoded sum is within error_bound of the exact rational sum."""
    g = torch.Generator().manual_seed(n)
    plan = fp.ScalePlan((300,), 64)
    vals = []
    for k in range(n):
        v = torch.randn(300, generator=g, dtype=torch.float64) * torch.exp2(torch.randint(-30, 30, (300,), generator=g))
        v[::64] = torch.where(v[::64] >= 0, 1.0, -1.0) * torch.exp2(torch.tensor(20.0, dtype=torch.float64)) * (1 - 2 ** -52)
        vals.append(v)
    e = fp.block_exponents([vals[0]], plan)
    for v in vals[1:]:
        e = torch.maximum(e, fp.block_exponents([v], plan))
    s = fp.shifts(e, n, 30)
    total = torch.zeros(300, dtype=torch.int64)
    lim = 2 ** 31
    for v in vals:
        q = fp.encode([v], plan, s)
        assert int(q.abs().max()) < lim
        total += q
        assert int(total.abs().max()) < lim                 # every partial sum
    assert torch.equal(total.to(torch.int32).to(torch.int64), total)
    got = fp.decode(total, plan, s)[0]
    bound = fp.error_bound(plan, s, n)
    for i in range(300):
        exact = sum(Fraction(float(v[i])) for v in vals)
        assert abs(Fraction(float(got[i])) - exact) <= Fraction(float(bound[i])) + abs(exact) * Fraction(1, 2 ** 52), i


class _Wire(Transport):
    """Loopback that records the dtypes of the integer sums."""

    def __init__(self):
        self.inner = LoopbackTransport()
        self.rank, self.world = 0, 1
        self.dtypes = []

    def all_gather_bytes(self, buf):
        return self.inner.all_gather_bytes(buf)

    def all_reduce_int64(self, t, op):
        self.dtypes.append((t.dtype, op))
        return self.inner.all_reduce_int64(t, op)


def _run(tr, grid="int64", mode="bytes", overlap=False, buckets=None, steps=STEPS):
    net, o = build("adamw")
    dp = ExactDataParallel(net, o, loss_fn, units=UNITS, transport=tr, mode=mode, overlap=overlap,
                           bucket_entries=buckets, grid=grid)
    out = []
    for k in range(steps):
        r = dp.step(batch(k))
        out.append((r.loss.hex(), r.grads_sha256, r.params_sha256))
    return out


@pytest.mark.parametrize("mode", ["bytes", "native"])
def test_the_int32_grid_sends_int32_and_has_bits_of_its_own(mode):
    with _OneThread():
        w = _Wire()
        a = _run(w, "int32", mode=mode)
        b = _run(LoopbackTransport(), "int64", mode=mode)
    sums = [d for d, op in w.dtypes if op == "sum"]
    if mode == "bytes":
        assert sums == [], w.dtypes                          # the bytes mode sums the gathered bytes
    else:
        assert sums and set(sums) == {torch.int32}, w.dtypes
    assert a != b                                            # a coarser grid rounds the gradients otherwise
    assert a[0][0] == b[0][0]                                # the first loss comes before any update


def _world_case(tr, mode, overlap, buckets):
    return _run(tr, "int32", mode=mode, overlap=overlap, buckets=buckets)


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("mode,overlap,buckets", [("bytes", False, None), ("native", False, 64),
                                                   ("native", True, None), ("native", True, 64)])
def test_one_set_of_int32_bits_at_every_world_size(world, mode, overlap, buckets):
    """The int32 grid's sums are exact in any order: W = 2 and 4 over gloo, flat or overlapped (whose
    exchange of float unit gradients the int32 grid replaces by its int32 reduce scatter), give the
    losses, gradient digests and parameters of W = 1."""
    with _OneThread():
        ref = _run(LoopbackTransport(), "int32")
        got = run_world(_world_case, world, mode, overlap, buckets, timeout=240.0)
    for r, g in enumerate(got):
        assert not isinstance(g, RankError), g
        assert g == ref, (world, r)


def test_the_trainer_refuses_a_bad_grid_and_too_many_units():
    net, o = build("sgd")
    for bad in ("int16", "", None, 32):
        with pytest.raises(FixedPointError, match="TS1944"):
            ExactDataParallel(net, o, loss_fn, units=UNITS, grid=bad)
    with pytest.raises(FixedPointError, match="TS1941"):
        ExactDataParallel(net, o, loss_fn, units=512, grid="int32")


def test_a_checkpoint_records_its_grid(tmp_path):
    p = str(tmp_path / "ck.pt")
    with _OneThread():
        net, o = build("adamw")
        dp = ExactDataParallel(net, o, loss_fn, units=UNITS, grid="int32")
        dp.step(batch(0))
        dp.save(p)
        net2, o2 = build("adamw")
        dp2 = ExactDataParallel.load(p, net2, o2, loss_fn)
        assert dp2.grid == "int32"
        assert dp.step(batch(1)).params_sha256 == dp2.step(batch(1)).params_sha256
        net3, o3 = build("adamw")
        with pytest.raises(FixedPointError, match="TS1946"):
            ExactDataParallel.load(p, net3, o3, loss_fn, grid="int64")
        sd = torch.load(p, weights_only=True)
        del sd["grid"]                                       # a checkpoint from before the int32 grid
        net4, o4 = build("adamw")
        d4 = ExactDataParallel(net4, o4, loss_fn, units=UNITS, grid="int32")
        with pytest.raises(FixedPointError, match="TS1946"):
            d4.load_state_dict(sd)


def test_bench_side_names_carry_the_grid():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bench_dist_scaling", os.path.join(os.path.dirname(__file__), "..", "scripts", "bench_dist_scaling.py"))
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    n = "truestar_u4_ovl_c1_i32_fp_cta1"
    assert b.parse_side(n) == ("truestar", 4, "ovl", 1)
    assert b.side_grid(n) == "int32" and b.side_check(n) == "fingerprint" and b.side_ctas(n) == 1
    assert b.side_grid("truestar_u4_ovl_c1_i32") == "int32" and b.side_check("truestar_u4_ovl_c1_i32") == "sha256"
    assert b.side_grid("truestar_u4_ovl_c1_fp") == "int64" and b.side_grid("ddp") == "int64"
