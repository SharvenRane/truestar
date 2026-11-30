"""Exact resume beyond the Trainer: the native step's checkpoints carry the loader position, replica
checkpoints save a sharded state with no gather and load on any number of replicas, Hugging Face
sharded checkpoints load into a native function or module, and the stream loader shards, shuffles
and resumes bit for bit (docs/DATA.md)."""

import hashlib
import json
import os
import sys

import numpy as np
import pytest
import torch

import truestar
from truestar import Tensor, nn, optim
from truestar.data import ArraySource, DataError, Loader, StreamLoader, json_lines, npy_rows

HERE = os.path.dirname(os.path.abspath(__file__))
F64 = torch.float64

MLP = nn.Sequential(nn.Linear(6, 16, dtype="f64"), nn.GELU(), nn.Dropout(0.25), nn.Linear(16, 4, dtype="f64"))


@truestar.native(seed=5)
def mlp_loss(p: MLP.spec, x: Tensor["B", 6, "f64"], y: Tensor["B", "i64"], training: bool = False):
    return nn.cross_entropy(MLP(p, x, training=training), y)


def _xy(n=40):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 6, generator=g, dtype=F64)
    return x, (x[:, 0] > 0).long() + 2 * (x[:, 1] > 0).long()


def _leaves(t):
    return [x for k in sorted(t) for x in _leaves(t[k])] if isinstance(t, dict) else [t]


def _same(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))


def _step():
    return truestar.train_step(mlp_loss, optim.AdamW(lr=1e-2), clip=1.0, static={"training": True})


def _loader(src):
    return Loader(src, 6, seed=3, workers=2, mode="thread")


# ----------------------------------------------------------------------------- native step + loader


def test_fit_takes_no_batch_it_does_not_train_on():
    """fit(steps=k) over a loader used to pull batch k + 1 before stopping, so the loader position (and
    a checkpoint of it) skipped one batch the resumed run never trained on."""
    x, y = _xy()
    loader = _loader(ArraySource(x, y))
    step = _step()
    truestar.fit(step, step.init(MLP.init(0)), loader, steps=3)
    assert loader.position == 3 * 6 and loader.epoch == 0


def test_native_fit_resume_with_the_loader_equals_the_uninterrupted_run(tmp_path):
    x, y = _xy()                            # 40 rows, batches of 6: 7 batches, the last of 4
    src = ArraySource(x, y)
    step = _step()
    straight, h1 = truestar.fit(step, step.init(MLP.init(0)), _loader(src), checkpoint=str(tmp_path / "a.st"))
    assert len(h1) == 7
    ck = str(tmp_path / "half.st")
    truestar.fit(step, step.init(MLP.init(0)), _loader(src), steps=3, checkpoint=ck)
    # a new process in effect: a new step object and a new loader
    step2, loader2 = _step(), _loader(src)
    state = step2.load(ck, loader=loader2)
    assert state.step == 3 and loader2.position == 18
    resumed, h2 = truestar.fit(step2, state, loader2, checkpoint=str(tmp_path / "b.st"))
    assert [r.loss for r in h2] == [r.loss for r in h1[3:]]
    assert _same(_leaves(resumed.params), _leaves(straight.params))
    assert all(_same(_leaves(resumed.opt[s]), _leaves(straight.opt[s])) for s in straight.opt)
    # same state, same loader position: the same bytes
    assert (tmp_path / "a.st").read_bytes() == (tmp_path / "b.st").read_bytes()
    # a checkpoint without a position refuses a loader instead of restarting the epoch silently
    bare = step.save(str(tmp_path / "bare.st"), state)
    with pytest.raises(DataError) as ei:
        step.load(bare, loader=_loader(src))
    assert ei.value.code == "TS1389"
    # another dataset under the same position: refused by the loader's own check
    with pytest.raises(DataError) as ei:
        step.load(ck, loader=_loader(ArraySource(x[:30], y[:30])))
    assert ei.value.code == "TS1383"


# ----------------------------------------------------------------------------- replica checkpoints

REPLICA_MODES = {"replicated": dict(), "state": dict(shard=1), "params": dict(shard=2)}


def _replica_rank(rank, world, d):
    sys.path.insert(0, HERE)
    import test_multigpu as T
    from test_multirank import _join
    from truestar.parallel.devices import leave

    comm = _join(rank, world, d)
    truestar_, optim_, net, loss, data = T._native()
    out = {}
    for mode, kw in REPLICA_MODES.items():
        step = truestar_.train_step(loss, optim_.AdamW(lr=1e-2), clip=0.05, data_parallel=comm, bucket_bytes=200,
                                    **kw)
        ts = step.init(net.init(seed=0))
        for x, y in data[:2]:
            ts, _ = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
        folder = os.path.join(d, mode)
        step.save_replica(folder, ts)              # no gather, no collective
        comm.all_reduce(torch.zeros(1), tuple(range(world)), "barrier: every part written")
        whole = step.gather_state(ts)
        back = step.load_replicas(folder)          # this replica's share when sharded
        x, y = data[2]
        a, _ = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
        b, _ = step(back, x.chunk(world)[rank], y.chunk(world)[rank])
        ga, gb = step.gather_state(a), step.gather_state(b)    # collectives: every rank calls both
        out[mode] = {"params": _leaves(whole.params), "opt": {s: _leaves(v) for s, v in whole.opt.items()},
                     "step": whole.step,
                     "resumed": _same(_leaves(ga.params), _leaves(gb.params))
                     and all(_same(_leaves(ga.opt[s]), _leaves(gb.opt[s])) for s in ga.opt),
                     "held": [t.numel() for t in step._leaves_of(back.params)]}
    torch.save(out, os.path.join(d, f"r{rank}.pt"))
    leave()


@pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                    reason="needs torch.distributed with gloo")
def test_replica_checkpoints_save_shares_and_load_on_any_replica_count(tmp_path):
    sys.path.insert(0, HERE)
    import test_multigpu as T
    from test_multirank import _spawn

    world = 2
    codes = _spawn(_replica_rank, world, str(tmp_path))
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    truestar_, optim_, net, loss, _ = T._native()
    one = truestar_.train_step(loss, optim_.AdamW(lr=1e-2), clip=0.05)     # one process, no data parallel
    for mode in REPLICA_MODES:
        assert all(g[mode]["resumed"] for g in got), mode                   # save, load, one more step: bitwise
        whole = one.load_replicas(str(tmp_path / mode))                    # written by 2 replicas, read by 1
        assert whole.step == got[0][mode]["step"] == 2
        assert _same(_leaves(whole.params), got[0][mode]["params"]), mode   # bitwise the gathered state
        for s in whole.opt:
            assert _same(_leaves(whole.opt[s]), got[0][mode]["opt"][s]), (mode, s)
    # each replica wrote only its share: the parts hold every tensor once
    parts = sorted(os.listdir(tmp_path / "state"))
    assert parts == ["replica-00000-of-00002.safetensors", "replica-00001-of-00002.safetensors"]
    from truestar.interop.safetensors import read_header
    names = [set(read_header(str(tmp_path / "state" / p))[0]) for p in parts]
    assert names[0] and names[1] and not names[0] & names[1]
    # sharded params on load: a replica keeps its own tensors only
    assert any(n == 0 for n in got[0]["params"]["held"]) and any(n == 0 for n in got[1]["params"]["held"])

    # refusals: another optimizer setting, a lost part, a changed byte
    other = truestar_.train_step(loss, optim_.AdamW(lr=1e-2, b2=0.99), clip=0.05)
    with pytest.raises(DataError) as ei:
        other.load_replicas(str(tmp_path / "state"))
    assert ei.value.code == "TS1702"
    os.remove(tmp_path / "replicated" / "replica-00001-of-00002.safetensors")
    with pytest.raises(DataError) as ei:
        one.load_replicas(str(tmp_path / "replicated"))
    assert ei.value.code == "TS1700" and "replicas [1] of 2" in str(ei.value)
    p = tmp_path / "params" / parts[1]
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises(DataError) as ei:
        one.load_replicas(str(tmp_path / "params"))
    assert ei.value.code == "TS1701"


def test_replica_checkpoint_of_one_process_with_its_loader(tmp_path):
    """One replica writes one part; the loader position goes with it and the resume is exact."""
    x, y = _xy()
    src = ArraySource(x, y)
    step = _step()
    straight, _ = truestar.fit(step, step.init(MLP.init(0)), _loader(src))
    loader = _loader(src)
    half, _ = truestar.fit(step, step.init(MLP.init(0)), loader, steps=4)
    step.save_replica(str(tmp_path / "ck"), half, loader=loader)
    loader2 = _loader(src)
    back = _step().load_replicas(str(tmp_path / "ck"), loader=loader2)
    assert loader2.position == 24
    done, _ = truestar.fit(step, back, loader2)
    assert _same(_leaves(done.params), _leaves(straight.params))


# ----------------------------------------------------------------------------- Hugging Face sharded weights


def test_load_weights_reads_a_sharded_index_with_renamed_names(tmp_path):
    from truestar.interop import load_weights
    from truestar.interop.safetensors import SafetensorsError, save_file

    torch.manual_seed(0)
    src = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.GELU(), torch.nn.Linear(7, 3))
    sd = {f"model.{k}": v.detach().clone() for k, v in src.state_dict().items()}
    names = sorted(sd)
    shards = {"model-00001-of-00002.safetensors": names[:2], "model-00002-of-00002.safetensors": names[2:]}
    wm = {}
    for f, ns in shards.items():
        save_file({n: sd[n] for n in ns}, str(tmp_path / f))
        wm.update({n: f for n in ns})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    dst = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.GELU(), torch.nn.Linear(7, 3))
    out = load_weights(str(tmp_path), dst, rename={"model.": ""})
    assert out.report.tensors == 4
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v), k
    # the index file itself, and a callable rename
    dst2 = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.GELU(), torch.nn.Linear(7, 3))
    load_weights(str(tmp_path / "model.safetensors.index.json"), dst2, rename=lambda n: n[len("model."):])
    assert all(torch.equal(dst2.state_dict()[k], v) for k, v in src.state_dict().items())
    # without the rename every name is reported, nothing loaded
    with pytest.raises(SafetensorsError) as ei:
        load_weights(str(tmp_path), torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.GELU(), torch.nn.Linear(7, 3)))
    assert len(ei.value.problems) == 8
    # a rename that maps two names to one
    with pytest.raises(SafetensorsError, match="both renamed"):
        load_weights(str(tmp_path), dst, rename=lambda n: "w")
    # an index that names a tensor in the wrong shard: TS1395 before anything is read
    wm[names[0]] = "model-00002-of-00002.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    with pytest.raises(ValueError) as ei:
        load_weights(str(tmp_path), dst, rename={"model.": ""})
    assert "TS1395" in str(ei.value) or getattr(ei.value, "ts_code", None) == "TS1395"


# ----------------------------------------------------------------------------- stream loader


def _shards(tmp_path, sizes=(7, 3, 11, 5, 9)):
    paths, n = [], 0
    for s, k in enumerate(sizes):
        p = tmp_path / f"part{s}.jsonl"
        p.write_text("".join(json.dumps({"id": n + i, "v": [float(n + i), -1.0]}) + "\n" for i in range(k)))
        paths.append(str(p))
        n += k
    return paths, n


def _ids(batches):
    return [b["id"].tolist() for b in batches]


@pytest.mark.parametrize("world", [1, 2, 3])
def test_stream_ranks_cover_every_record_once(tmp_path, world):
    paths, n = _shards(tmp_path)
    seen = []
    for r in range(world):
        seen += [i for b in _ids(StreamLoader(paths, 4, seed=7, window=5, rank=r, world=world)) for i in b]
    assert sorted(seen) == list(range(n))
    a = [i for b in _ids(StreamLoader(paths, 4, seed=7, window=5)) for i in b]
    assert a != sorted(a)                                             # shuffled
    s = StreamLoader(paths, 4, seed=7, window=5)
    e0 = _ids(s)
    e1 = _ids(s)
    assert e0 != e1 and s.epoch == 2                                  # every epoch its own order
    assert e0 == _ids(StreamLoader(paths, 4, seed=7, window=5))       # same seed, same batches
    assert [i for b in _ids(StreamLoader(paths, 4, shuffle=False)) for i in b] == list(range(n))


@pytest.mark.parametrize("reader", ["iterable", "sequence"])
def test_stream_resume_at_every_batch_equals_the_uninterrupted_epoch(tmp_path, reader):
    paths, _ = _shards(tmp_path)
    if reader == "sequence":                 # npy rows: a resume seeks instead of reading
        npaths = []
        for i, p in enumerate(paths):
            rows = np.asarray([[r["id"], r["v"][0]] for r in json_lines(p)], dtype=np.float64)
            q = str(tmp_path / f"part{i}.npy")
            np.save(q, rows)
            npaths.append(q)
        paths, kw = npaths, dict(reader=npy_rows)
    else:
        kw = {}

    def row(rec, key):
        r = [rec["id"], rec["v"][0]] if isinstance(rec, dict) else rec
        return np.asarray(r, dtype=np.float64), np.int64(key)

    def make(b=3):
        return StreamLoader(paths, b, seed=11, window=4, rank=1, world=2, transform=row, **kw)

    def digest(bs):
        h = hashlib.sha256()
        for b in bs:
            for t in b:
                h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    full = list(make())
    for cut in range(len(full) + 1):
        a = make()
        it = iter(a)
        head = [next(it) for _ in range(cut)]
        state = json.loads(json.dumps(a.state_dict()))
        b = make()
        b.load_state_dict(state)
        assert digest(head + list(b)) == digest(full), cut
        assert b.epoch == 1
    # keys belong to the record, not to its batch: a different batch size serves the same pairs
    pairs = {tuple(r.tolist()): int(k) for bt in full for r, k in zip(*bt)}
    assert {tuple(r.tolist()): int(k) for bt in make(5) for r, k in zip(*bt)} == pairs


def test_stream_refuses_other_settings_and_bad_configs(tmp_path):
    paths, _ = _shards(tmp_path)
    s = StreamLoader(paths, 4, seed=1, window=8)
    next(iter(s))
    state = s.state_dict()
    for kw in (dict(seed=2), dict(window=4), dict(batch_size=3)):
        args = dict(dict(batch_size=4, seed=1, window=8), **kw)
        b = StreamLoader(paths, args.pop("batch_size"), **args)
        with pytest.raises(DataError) as ei:
            b.load_state_dict(state)
        assert ei.value.code == "TS1704", kw
    with pytest.raises(DataError) as ei:
        StreamLoader(paths[:4], 4, seed=1, window=8).load_state_dict(state)
    assert ei.value.code == "TS1704"
    for bad in (dict(world=6), dict(window=0), dict(rank=2, world=2)):
        with pytest.raises(DataError) as ei:
            StreamLoader(paths, 4, **bad)
        assert ei.value.code == "TS1703", bad
    with pytest.raises(DataError) as ei:
        StreamLoader(paths + [str(tmp_path / "gone.jsonl")], 4)
    assert ei.value.code == "TS1703"


def test_native_fit_resume_over_a_stream_equals_the_uninterrupted_run(tmp_path):
    x, y = _xy(36)
    paths = []
    for s in range(4):
        p = tmp_path / f"p{s}.npy"
        np.save(p, np.concatenate([x[s * 9:(s + 1) * 9].numpy(), y[s * 9:(s + 1) * 9, None].double().numpy()], 1))
        paths.append(str(p))

    def make():
        return StreamLoader(paths, 5, reader=npy_rows, seed=2, window=7,
                            collate=lambda rows: (np.stack([r[:6] for r in rows]),
                                                  np.asarray([int(r[6]) for r in rows], dtype=np.int64)))

    step = _step()
    straight, h1 = truestar.fit(step, step.init(MLP.init(0)), make())
    s = make()
    truestar.fit(step, step.init(MLP.init(0)), s, steps=3, checkpoint=str(tmp_path / "c.st"))
    s2 = make()
    back = step.load(str(tmp_path / "c.st"), loader=s2)
    done, h2 = truestar.fit(step, back, s2)
    assert [r.loss for r in h2] == [r.loss for r in h1[3:]]
    assert _same(_leaves(done.params), _leaves(straight.params))
