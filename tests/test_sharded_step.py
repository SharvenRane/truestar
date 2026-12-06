"""Sharded state in the native training step (`truestar.train_step(..., data_parallel=comm, shard=1)`,
docs/history/TRAINING_LOG.md, Sharded state): 2, 3 and 4 real gloo processes on the CPU.

Each replica owns whole parameter tensors, keeps optimizer slots for those only and updates only
those. Checked: the sharded step is bitwise the unsharded data parallel step and the one process step
with the same micro batch order (parameters, optimizer state, loss, the clipping norm), with the
gradient sum as an all reduce and as a reduce scatter; the bytes a replica holds are its share.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_multirank import _join, _spawn, needs_gloo  # noqa: E402


def _data(rows):
    g = torch.Generator().manual_seed(3)
    return [(torch.randn(rows, 8, generator=g), torch.randint(0, 3, (rows,), generator=g)) for _ in range(3)]


def _tree(t):
    return [x for k in sorted(t) for x in _tree(t[k])] if isinstance(t, dict) else [t]


MODES = {"replicated": dict(), "state": dict(shard=1), "grads": dict(shard=1, shard_gradients=True),
         "grads_noclip": dict(shard=1, shard_gradients=True, clip=None),
         # parameters sharded between steps, gathered for the step's compute
         "params": dict(shard=2), "params_grads": dict(shard=2, shard_gradients=True)}


def _rank(rank, world, d, executor, norm_type, opt_name):
    import test_multigpu as T
    from truestar.parallel.devices import leave

    comm = _join(rank, world, d)
    truestar, optim, net, loss, _ = T._native()
    out = {}
    for mode, kw in MODES.items():
        opt = optim.AdamW(lr=1e-2) if opt_name == "adamw" else optim.SGD(lr=1e-2, momentum=0.9)
        kw = dict(dict(clip=0.05), **kw)
        step = truestar.train_step(loss, opt, clip_norm_type=norm_type, executor=executor,
                                   data_parallel=comm, bucket_bytes=200, check_replicas=1, **kw)
        ts = step.init(net.init(seed=0))
        res = []
        for x, y in _data(24):
            ts, r = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
            res.append((r.loss, r.grad_norm))
        held = step.state_bytes(ts)
        error = None
        if "shard" in kw:
            try:
                step.save(os.path.join(d, f"no{rank}.safetensors"), ts)
            except Exception as e:  # noqa: BLE001
                error = str(e)
        whole = step.gather_state(ts)
        resumed = None
        if "shard" in kw:
            # a checkpoint of the gathered state loads into the same sharded step and goes on bitwise
            path = os.path.join(d, f"ck_{mode}.safetensors")
            if rank == 0:
                step.save(path, whole)
            comm.all_reduce(torch.zeros(1), tuple(range(world)), "barrier: checkpoint written")
            back = step.shard_state(step.load(path))
            x, y = _data(24)[0]
            a, _ = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
            b, _ = step(back, x.chunk(world)[rank], y.chunk(world)[rank])
            resumed = _same(_tree(step.gather_state(a).params), _tree(step.gather_state(b).params))
        out[mode] = {"params": _tree(whole.params), "opt": {s: _tree(v) for s, v in whole.opt.items()}, "res": res,
                     "bytes": held, "owner": step._owner, "save_error": error, "resumed": resumed,
                     "held_params": [t.numel() for t in step._leaves_of(ts.params)],   # step leaf order
                     "log": [c.purpose if hasattr(c, "purpose") else str(c) for c in comm.log][-12:]}
    torch.save(out, os.path.join(d, f"r{rank}.pt"))
    leave()


def _one_process(world, executor, norm_type, opt_name, clip=0.05, canonical=False):
    """canonical: True or False is passed as canonical_norm; None builds the step with the default."""
    import test_multigpu as T

    truestar, optim, net, loss, _ = T._native()
    opt = optim.AdamW(lr=1e-2) if opt_name == "adamw" else optim.SGD(lr=1e-2, momentum=0.9)
    kw = {} if canonical is None else dict(canonical_norm=canonical)
    step = truestar.train_step(loss, opt, clip=clip, clip_norm_type=norm_type, executor=executor, accumulate=world,
                               **kw)
    ts = step.init(net.init(seed=0))
    res = []
    for x, y in _data(24):
        ts, r = step(ts, x, y)
        res.append((r.loss, r.grad_norm))
    return _tree(ts.params), {s: _tree(v) for s, v in ts.opt.items()}, res


def _same(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))


@needs_gloo
@pytest.mark.parametrize("world,executor,norm_type,opt_name", [
    (2, None, 2.0, "adamw"), (3, None, 2.0, "adamw"), (4, "cpu", 2.0, "adamw"), (2, "cpu", 1.0, "sgd"),
    (3, None, float("inf"), "adamw")])
def test_sharded_step_is_bitwise_the_unsharded_and_the_one_process_step(tmp_path, world, executor, norm_type,
                                                                        opt_name):
    codes = _spawn(_rank, world, str(tmp_path), executor, norm_type, opt_name)
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    ref = {(clip, canon): _one_process(world, executor, norm_type, opt_name, clip=clip, canonical=canon)
           for clip in (0.05, None) for canon in (False, True)}
    assert all(n > 0.05 for _, n in ref[(0.05, False)][2])          # every step did clip (norm before clipping)
    if executor is None:    # one op at a time: the canonical norm is the default norm, bit for bit
        assert ref[(0.05, True)][2] == ref[(0.05, False)][2]
        assert _same(ref[(0.05, True)][0], ref[(0.05, False)][0])
    for mode, kw in MODES.items():
        # Sharded gradients compute the canonical norm (every tensor's stored share, combined in
        # parameter order): bitwise the single device step with canonical_norm=True on every executor.
        params, opt, res = ref[(kw.get("clip", 0.05), bool(kw.get("shard_gradients")))]
        for g in got:
            assert g[mode]["res"] == res, (mode, g[mode]["res"], res)   # loss and the clipping norm
            assert _same(g[mode]["params"], params), mode              # parameters: the one process bits
            for s in opt:
                assert _same(g[mode]["opt"][s], opt[s]), (mode, s)      # gathered optimizer state
    clipped = ref[(0.05, False)]
    params, opt, res = clipped
    # what a replica holds
    whole = got[0]["replicated"]["bytes"]
    assert whole["optimizer"] == whole["optimizer_whole"] > 0
    largest = max(t.numel() * t.element_size() for t in params)
    slots = len(opt)
    for mode in ("state", "grads", "grads_noclip", "params", "params_grads"):
        assert all(g[mode]["resumed"] for g in got), mode          # save, load, shard_state, one more step
        owner = got[0][mode]["owner"]
        assert all(g[mode]["owner"] == owner for g in got) and set(owner) <= set(range(world))
        held = [g[mode]["bytes"]["optimizer"] for g in got]
        assert sum(held) == whole["optimizer_whole"], held          # every slot lives on exactly one replica
        assert max(held) <= whole["optimizer_whole"] // world + slots * largest, held
        assert max(held) < whole["optimizer_whole"]
        kept = [g[mode]["bytes"]["gradient_entries_after_sum"] for g in got]
        if MODES[mode].get("shard_gradients"):
            assert sum(kept) == whole["gradient_entries_whole"] and max(kept) < sum(kept), kept
            assert any("reduce scatter" in line for line in got[0][mode]["log"]), got[0][mode]["log"]
        else:
            assert kept == [whole["gradient_entries_whole"]] * world
        assert all("TS826" in (g[mode]["save_error"] or "") for g in got), got[0][mode]["save_error"]
        # parameters held between steps: all of them with shard=1, the owned tensors only with shard=2
        held_p = [g[mode]["bytes"]["params"] for g in got]
        whole_p = got[0][mode]["bytes"]["params_whole"]
        if MODES[mode]["shard"] == 1:
            assert held_p == [whole_p] * world
        else:
            assert sum(held_p) == whole_p and max(held_p) <= whole_p // world + largest, held_p
            for r, g in enumerate(got):        # the step gathered everything this replica does not own
                assert g[mode]["bytes"]["gathered_peak"] == whole_p - held_p[r]
                own = [i for i, o in enumerate(owner) if o == r]
                assert [i for i, n in enumerate(g[mode]["held_params"]) if n] == own


def test_owner_table_is_balanced_and_the_same_for_any_caller():
    from truestar.parallel.sharded import assign_owners

    sizes = [38_597_376, 786_432] + [2_359_296, 3072, 1_769_472, 2304, 768, 768] * 12 + [768, 768]
    for world in (1, 2, 3, 4, 8):
        owner = assign_owners(sizes, world)
        assert owner == assign_owners(list(sizes), world)
        load = [sum(s for s, o in zip(sizes, owner) if o == r) for r in range(world)]
        assert sum(load) == sum(sizes) and max(load) <= sum(sizes) // world + max(sizes)
    assert assign_owners([], 3) == [] and assign_owners([5, 5, 5], 3) == [0, 1, 2]


def test_shard_settings_that_cannot_run_are_refused():
    import test_multigpu as T
    from truestar.fitting import FitError

    truestar, optim, net, loss, _ = T._native()
    with pytest.raises(FitError, match="TS826|data_parallel"):
        truestar.train_step(loss, optim.AdamW(lr=1e-2), shard=1)
    with pytest.raises(FitError, match="shard=2 shards state over data parallel replicas"):
        truestar.train_step(loss, optim.AdamW(lr=1e-2), shard=2)
    with pytest.raises(FitError, match="shard=3"):
        truestar.train_step(loss, optim.AdamW(lr=1e-2), shard=3)
    with pytest.raises(FitError, match="layers is for shard=2"):
        truestar.train_step(loss, optim.AdamW(lr=1e-2), shard=1, layers=[])


def _layer_rank(rank, world, d, executor, accumulate):
    """shard=2 with layers against the data parallel step with sharded gradients, same processes."""
    import test_pipeline_step as P
    from truestar.parallel.devices import leave

    P._SRC_DIR = os.path.join(d, f"src{rank}")
    os.makedirs(P._SRC_DIR, exist_ok=True)
    comm = _join(rank, world, d)
    truestar, optim, whole, layers, init = P._model(3)
    out = {}
    # real liveness, not the step's own counters: the storage of every gathered parameter buffer, and at
    # each new gather the bytes of the earlier ones that some tensor still keeps alive
    from torch.multiprocessing.reductions import StorageWeakRef

    seen, alive_at_gather, plain = [], [], comm.all_gather

    def watched(t, group, dim, purpose):
        if "parameter all gather (sharded parameters)" not in purpose:
            return plain(t, group, dim, purpose)
        alive_at_gather.append(sum(n for w, n in seen if not w.expired()))
        got = plain(t, group, dim, purpose)
        seen.append((StorageWeakRef(got.untyped_storage()), got.untyped_storage().nbytes()))
        return got
    comm.all_gather = watched
    for mode in ("layers", "dp"):
        kw = dict(shard=2, layers=layers) if mode == "layers" else dict(shard=1, shard_gradients=True)
        step = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=0.05, executor=executor, data_parallel=comm,
                                   accumulate=accumulate, **kw)
        ts = step.init(init)
        res = []
        for x, y in _data(24):
            ts, r = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
            res.append((r.loss, r.grad_norm))
        if mode == "layers":
            import gc

            before_gc = sum(n for w, n in seen if not w.expired())
            gc.collect()
            live = {"after_steps": before_gc, "after_gc": sum(n for w, n in seen if not w.expired()),
                    "at_gather": list(alive_at_gather), "buffers": len(seen)}
        g = step.gather_state(ts)
        inner = step.step if mode == "layers" else step
        out[mode] = {"params": _tree(g.params), "opt": {s: _tree(v) for s, v in g.opt.items()}, "res": res,
                     "bytes": step.state_bytes(ts), "owner": step.step._owner if mode == "layers" else step._owner,
                     "layer_of": getattr(step, "layer_of", None), "gathers": getattr(step, "gathers", 0),
                     "held": [t.numel() for t in inner._leaves_of(ts.params)], "live": live,
                     "whole_leaves": [(t.numel(), t.element_size()) for t in inner._leaves_of(g.params)]}
    torch.save(out, os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("world,executor,accumulate", [(2, None, 1), (3, None, 2), (4, None, 1), (2, "cpu", 1)])
def test_layer_sharded_parameters_are_bitwise_the_data_parallel_step(tmp_path, world, executor, accumulate):
    import test_pipeline_step as P

    codes = _spawn(_layer_rank, world, str(tmp_path), executor, accumulate)
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    P._SRC_DIR = str(tmp_path)
    truestar, optim, whole, layers, init = P._model(3)
    one = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=0.05, executor=executor,
                              accumulate=world * accumulate, canonical_norm=True)
    ts = one.init(init)
    for x, y in _data(24):
        ts, r = one(ts, x, y)
    for g in got:
        a, b = g["layers"], g["dp"]
        assert all(n > 0.05 for _, n in b["res"]), b["res"]
        assert a["res"] == b["res"], (a["res"], b["res"])
        assert _same(a["params"], b["params"])
        for s in b["opt"]:
            assert _same(a["opt"][s], b["opt"][s]), s
        if accumulate == 1:      # one micro batch per replica: the one process step's additions too
            assert _same(a["params"], _tree(ts.params))
    # memory: between steps a replica holds its own tensors; a step gathers one layer at a time
    lay = got[0]["layers"]
    owner, layer_of = lay["owner"], lay["layer_of"]
    leaves = got[0]["layers"]["whole_leaves"]          # in the step leaf order, as owner and layer_of
    nb = [n * e for n, e in leaves]
    whole_p = sum(nb)
    for r, g in enumerate(got):
        by = g["layers"]["bytes"]
        live = g["layers"]["live"]
        assert live["buffers"] == g["layers"]["gathers"]
        assert live["after_steps"] == 0 and live["after_gc"] == 0, live     # nothing gathered outlives the step
        assert set(live["at_gather"]) == {0}, live       # every earlier layer is freed before the next gather
        own = [i for i, o in enumerate(owner) if o == r]
        assert [i for i, n in enumerate(g["layers"]["held"]) if n] == own
        assert by["params"] == sum(nb[i] for i in own) and by["params_whole"] == whole_p
        others = [sum(nb[i] for i in range(len(nb)) if layer_of[i] == j and owner[i] != r) for j in range(3)]
        assert by["gathered_peak"] == max(others), (by["gathered_peak"], others)
        assert by["gathered_peak"] <= whole_p - by["params"]
        # one forward gather per layer but the last, one backward gather per layer, per micro batch
        assert g["layers"]["gathers"] == len(_data(24)) * accumulate * (2 * 3 - 1)
        grads = [sum(leaves[i][0] for i in range(len(nb)) if layer_of[i] == j) for j in range(3)]
        if accumulate == 1:      # a layer's gradients go to their owners as soon as its backward is done
            assert by["gradient_entries_peak"] == max(grads), (by["gradient_entries_peak"], grads)
        else:                    # the micro batch sums of every layer wait for the last micro batch
            assert by["gradient_entries_peak"] == sum(grads)
    # against gathering the whole model for the step (shard=2 without layers): less on the replicas together
    peaks = [g["layers"]["bytes"]["gathered_peak"] for g in got]
    assert sum(peaks) < sum(whole_p - g["layers"]["bytes"]["params"] for g in got), peaks


@needs_gloo
@pytest.mark.parametrize("world,norm_type", [(2, 2.0), (3, 1.0)])
def test_zero_stages_are_bitwise_the_default_single_device_step(tmp_path, world, norm_type):
    """ZeRO 1, 2 and 3 (shard=1, shard_gradients=True, shard=2) on the compiled CPU executor, every step
    built with the DEFAULT arguments: bitwise the default one process step (parameters, optimizer state,
    loss, clipping norm). The default norm once fused into one kernel, so ZeRO 2 and 3 changed
    the last bits (0.36662933 against 0.36662936, docs/history/TRAINING_LOG.md); equal since (CPU here,
    CUDA in tests/test_norm_layouts.py), and these tests keep it so."""
    codes = _spawn(_rank, world, str(tmp_path), "cpu", norm_type, "adamw")
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    for clip in (0.05, None):
        params, opt, res = _one_process(world, "cpu", norm_type, "adamw", clip=clip, canonical=None)
        for mode, kw in MODES.items():
            if kw.get("clip", 0.05) != clip:
                continue
            for g in got:
                assert g[mode]["res"] == res, (mode, g[mode]["res"], res)
                assert _same(g[mode]["params"], params), mode
                for s in opt:
                    assert _same(g[mode]["opt"][s], opt[s]), (mode, s)

