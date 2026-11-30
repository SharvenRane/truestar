"""The fixed order sum over two ranks by the backend's own all reduce (`DeviceComm(pair_native=True)`,
the default): one in place collective, bitwise the rank order sum (every entry is one addition, and
IEEE addition is commutative). 16 bit floats and three or more ranks keep the all to all path.
Real gloo processes on the CPU."""

import os

import pytest
import torch

needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")

SIZES = (1, 7, 1000, 4099)
DTYPES = ("float32", "float64", "int64", "bfloat16")


def _piece(rank, size, k, dtype):
    g = torch.Generator().manual_seed(1000 * k + rank)
    x = torch.randn(size, generator=g, dtype=torch.float64) * torch.exp(4 * torch.randn(size, generator=g, dtype=torch.float64))
    if dtype == "int64":
        return (x * 1000).clamp(-2 ** 40, 2 ** 40).to(torch.int64)
    return x.to(getattr(torch, dtype))


def _rank(rank, world, d):
    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel import devices as D

    info = D.join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", timeout=60)
    g = tuple(range(world))
    groups = {g: dist.new_group(list(g))}
    calls = {"all_to_all_single": 0, "all_reduce": 0}
    for name in calls:
        real = getattr(dist, name)

        def counted(*a, _real=real, _name=name, **k):
            calls[_name] += 1
            return _real(*a, **k)
        setattr(dist, name, counted)
    pair = D.DeviceComm(rank, world, "cpu", info.backend, groups, order="fixed")
    fixed = D.DeviceComm(rank, world, "cpu", info.backend, groups, order="fixed", pair_native=False)
    out = {}
    for dt in DTYPES:
        for k, size in enumerate(SIZES):
            x = _piece(rank, size, k, dt)
            before = x.clone()
            c0 = dict(calls)
            out[f"pair_{dt}_{size}"] = pair.all_reduce(x, g, "t")
            out[f"start_{dt}_{size}"] = pair.all_reduce_start(x.clone(), g, "t", donate=True).wait()
            out[f"calls_{dt}_{size}"] = {n: calls[n] - c0[n] for n in calls}
            out[f"fixed_{dt}_{size}"] = fixed.all_reduce(x, g, "t")
            out[f"kept_{dt}_{size}"] = bool(x.equal(before))
    torch.save(out, os.path.join(d, f"r{rank}.pt"))
    D.leave()


@needs_gloo
@pytest.mark.parametrize("world", [2, 3])
def test_pair_sum_is_one_all_reduce_and_the_rank_order_bits(tmp_path, world):
    import torch.multiprocessing as mp

    ps = [mp.get_context("spawn").Process(target=_rank, args=(r, world, str(tmp_path))) for r in range(world)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(180)
    assert [p.exitcode for p in ps] == [0] * world
    got = [torch.load(os.path.join(tmp_path, f"r{r}.pt")) for r in range(world)]
    for dt in DTYPES:
        for k, size in enumerate(SIZES):
            pieces = [_piece(r, size, k, dt) for r in range(world)]
            ref = pieces[0].clone()
            for p in pieces[1:]:
                ref = ref + p
            native = world == 2 and dt != "bfloat16"
            for r in range(world):
                o = got[r]
                assert o[f"pair_{dt}_{size}"].equal(ref), (world, dt, size, r)
                assert o[f"start_{dt}_{size}"].equal(ref)
                assert o[f"fixed_{dt}_{size}"].equal(ref)
                assert o[f"kept_{dt}_{size}"]
                c = o[f"calls_{dt}_{size}"]
                if native:      # one all reduce per sum, no all to all
                    assert c == {"all_to_all_single": 0, "all_reduce": 2}, (dt, size, c)
                else:
                    assert c["all_to_all_single"] == 2 and c["all_reduce"] == 0, (world, dt, size, c)
