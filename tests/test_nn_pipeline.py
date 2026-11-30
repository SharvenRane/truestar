"""The torch.nn to native function bridge (interop/torch_module.py, parallel/nn_pipeline.py): a torch
module called inside a native function, and an nn.Sequential run by ``truestar.pipeline_step`` on gloo
ranks. The pipeline is bitwise the single device step of the bridged loss, and that step equals
PyTorch's own float64 SGD step on the original module."""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_multirank import _spawn, needs_gloo  # noqa: E402

F64 = torch.float64
ROWS, LR = 12, 0.05


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(6, 10), torch.nn.GELU(), torch.nn.LayerNorm(10),
                               torch.nn.Linear(10, 10), torch.nn.Tanh(), torch.nn.Linear(10, 3)).double()


def _data():
    g = torch.Generator().manual_seed(3)
    return torch.randn(ROWS, 6, generator=g, dtype=F64), torch.randn(ROWS, 3, generator=g, dtype=F64)


def _mse(out, y):
    return ((out - y) ** 2).mean()


def _tree(t):
    return [x for k in sorted(t) for x in _tree(t[k])] if isinstance(t, dict) else [t]


def test_a_torch_module_inside_a_native_function_has_torch_values_and_gradients(tmp_path):
    from truestar.parallel.nn_pipeline import sequential_stages
    import truestar

    model = _model()
    x, y = _data()
    whole, stages, init = sequential_stages(model, 3, [x], y, _mse, directory=str(tmp_path))
    assert [k for k, _ in stages] == ["s0", "s1", "s2"]
    got = whole(init, x, y)
    want = _mse(model(x), y)
    assert abs(float(got) - float(want)) <= 1e-15 * abs(float(want))
    grads = truestar.grad(whole, wrt="p")(init, x, y)
    grads = next(v for v in grads if isinstance(v, dict)) if isinstance(grads, tuple) else grads
    model.zero_grad()
    want.backward()
    by_stage = {}
    from truestar.parallel.runtime import split_stages
    for s, names in enumerate(split_stages(model, 3)):
        for n in names:
            for pn, p in getattr(model, n).named_parameters():
                by_stage.setdefault(s, []).append(p.grad)
    for s in range(3):
        mine = _tree(grads[f"s{s}"])
        assert len(mine) == len(by_stage.get(s, []))
        # leaves are sorted by key; compare as sets of tensors by matching shapes and values
        for g in by_stage.get(s, []):
            assert any(m.shape == g.shape and float((m - g).abs().max()) <= 1e-14 * float(g.abs().max())
                       for m in mine)


def test_the_single_device_step_is_pytorchs_sgd_step(tmp_path):
    from truestar import optim
    from truestar.parallel.nn_pipeline import sequential_stages
    import truestar

    model = _model()
    x, y = _data()
    whole, stages, init = sequential_stages(model, 2, [x], y, _mse, directory=str(tmp_path))
    step = truestar.train_step(whole, optim.SGD(lr=LR))
    ts, r = step(step.init(init), x, y)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss = _mse(model(x), y)
    loss.backward()
    opt.step()
    assert abs(r.loss - float(loss)) <= 1e-15
    want = [(tuple(p.shape), p.detach()) for p in model.parameters()]
    for leaf in _tree(ts.params):
        assert any(s == tuple(leaf.shape) and float((leaf - w).abs().max()) <= 1e-14 for s, w in want)


def _rank(rank, world, d, micro):
    from truestar import optim
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave, make_pipeline_groups
    from truestar.parallel.nn_pipeline import sequential_stages
    import truestar

    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", timeout=60)
    comm = DeviceComm(rank, world, "cpu", info.backend, make_pipeline_groups(world))
    x, y = _data()
    whole, stages, init = sequential_stages(_model(), world, [x], y, _mse, directory=os.path.join(d, f"src{rank}"))
    step = truestar.pipeline_step(whole, stages, optim.SGD(lr=LR), comm, micro_batches=micro, clip=0.5)
    ts = step.init(init)
    res = []
    for _ in range(2):
        batch = (x,) if rank == 0 else (y,) if rank == world - 1 else ()
        ts, r = step(ts, *batch)
        res.append((r.loss, r.grad_norm))
    whole_ts = step.gather_state(ts)
    torch.save({"params": _tree(whole_ts.params), "res": res}, os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("world,micro", [(2, 2), (3, 4)])
def test_a_torch_sequential_on_pipeline_step_is_bitwise_the_accumulated_step(tmp_path, world, micro):
    os.makedirs(tmp_path / "src", exist_ok=True)
    for r in range(world):
        os.makedirs(tmp_path / f"src{r}", exist_ok=True)
    codes = _spawn(_rank, world, str(tmp_path), micro)
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    from truestar import optim
    from truestar.parallel.nn_pipeline import sequential_stages
    import truestar

    x, y = _data()
    whole, _, init = sequential_stages(_model(), world, [x], y, _mse, directory=str(tmp_path / "src"))
    step = truestar.train_step(whole, optim.SGD(lr=LR), clip=0.5, accumulate=micro)
    ts = step.init(init)
    res = []
    for _ in range(2):
        ts, r = step(ts, x, y)
        res.append((r.loss, r.grad_norm))
    params = _tree(ts.params)
    for g in got:
        assert g["res"] == res, (g["res"], res)
        assert all(torch.equal(a, b) for a, b in zip(g["params"], params))
