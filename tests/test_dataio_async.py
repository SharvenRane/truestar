"""Asynchronous checkpoint writes and sharded safetensors writes (docs/DATA.md, Checkpoints).

Every test fails on the tree before this change: there was no ``save_file_async``, ``save_sharded``,
``Step.save_async``, ``Step.save_replica_async`` or ``fit(async_checkpoint=...)``.
"""

import hashlib
import json
import os
import threading

import pytest
import torch

import truestar
from truestar import Tensor, nn, optim
from truestar.data import ArraySource, Loader
from truestar.interop import safetensors as st

F64 = torch.float64
MLP = nn.Sequential(nn.Linear(6, 16, dtype="f64"), nn.GELU(), nn.Linear(16, 4, dtype="f64"))


@truestar.native
def mlp_loss(p: MLP.spec, x: Tensor["B", 6, "f64"], y: Tensor["B", "i64"]):
    return nn.cross_entropy(MLP(p, x), y)


def _xy(n=40):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 6, generator=g, dtype=F64)
    return x, (x[:, 0] > 0).long() + 2 * (x[:, 1] > 0).long()


def _step():
    return truestar.train_step(mlp_loss, optim.AdamW(lr=1e-2), clip=1.0)


def _loader(src):
    return Loader(src, 6, seed=3, workers=2, mode="thread")


def _bytes(path):
    with open(path, "rb") as f:
        return f.read()


def _tensors(seed=0, n=5):
    g = torch.Generator().manual_seed(seed)
    out = {f"layer{i}.weight": torch.randn(8 + i, 8, generator=g) for i in range(n)}
    out["ids"] = torch.arange(10)
    out["half"] = torch.randn(4, 4, generator=g).half()
    return out


# ----------------------------------------------------------------------------- async file writes


def test_async_file_is_byte_for_byte_the_sync_file(tmp_path):
    t = _tensors()
    st.save_file(t, str(tmp_path / "a.safetensors"), {"k": "v"})
    h = st.save_file_async(t, str(tmp_path / "b.safetensors"), {"k": "v"})
    assert h.result() == str(tmp_path / "b.safetensors") and h.done()
    assert _bytes(tmp_path / "a.safetensors") == _bytes(tmp_path / "b.safetensors")


def test_the_state_is_copied_before_save_async_returns(tmp_path):
    """The writer is held until the originals are overwritten in place: the file still has the old values."""
    t = {"w": torch.ones(64, 64)}
    gate = threading.Event()
    blocker = st._submit(gate.wait, "blocker")       # the one writer thread is busy until the gate opens
    h = st.save_file_async(t, str(tmp_path / "x.safetensors"))
    t["w"].fill_(7.0)                                # the training loop updates its state in place
    gate.set()
    blocker.result()
    h.result()
    assert torch.equal(st.load_file(str(tmp_path / "x.safetensors"))["w"], torch.ones(64, 64))


def test_saves_finish_in_the_order_they_started(tmp_path):
    gate = threading.Event()
    blocker = st._submit(gate.wait, "blocker")
    path = str(tmp_path / "o.safetensors")
    handles = [st.save_file_async({"v": torch.full((3,), float(i))}, path) for i in range(20)]
    gate.set()
    blocker.result()
    [h.result() for h in handles]
    assert st.load_file(path)["v"].tolist() == [19.0] * 3


def test_validation_errors_are_raised_at_the_call_and_write_errors_at_result(tmp_path):
    with pytest.raises(st.SafetensorsError, match="not a tensor"):
        st.save_file_async({"a": 3}, str(tmp_path / "bad.safetensors"))
    with pytest.raises(st.SafetensorsError, match="metadata must map strings"):
        st.save_file_async({"a": torch.ones(1)}, str(tmp_path / "bad.safetensors"), {"k": 1})
    blocked = tmp_path / "file"
    blocked.write_bytes(b"x")
    h = st.save_file_async({"a": torch.ones(1)}, str(blocked / "inside.safetensors"))    # a file is not a folder
    with pytest.raises(OSError):
        h.result()
    assert isinstance(h.exception(), OSError)
    with pytest.raises(OSError):                     # a dropped handle's failure is still reported
        st.flush_saves()
    assert st.flush_saves() == 0


def test_flush_saves_waits_and_counts(tmp_path):
    for i in range(3):
        st.save_file_async({"a": torch.full((2,), float(i))}, str(tmp_path / f"{i}.safetensors"))
    assert st.flush_saves() >= 0
    assert all(os.path.exists(tmp_path / f"{i}.safetensors") for i in range(3))


# ----------------------------------------------------------------------------- sharded writes


def _size(t):
    return sum(x.numel() * x.element_size() for x in t.values())


def test_sharded_save_splits_by_size_and_reads_back_bit_for_bit(tmp_path):
    t = _tensors()
    folder = str(tmp_path / "ck")
    written = st.save_sharded(t, folder, max_shard_bytes=600, metadata={"format": "pt"})
    index = json.load(open(os.path.join(folder, "model.safetensors.index.json")))
    files = sorted(set(index["weight_map"].values()))
    assert len(files) >= 3 and files[0] == "model-00001-of-%05d.safetensors" % len(files)
    assert index["metadata"]["total_size"] == _size(t) and set(index["weight_map"]) == set(t)
    assert written == [os.path.join(folder, f) for f in files] + [os.path.join(folder, "model.safetensors.index.json")]
    for f in files:        # a shard holds at most the budget, unless one tensor is larger than it
        names = [k for k, v in index["weight_map"].items() if v == f]
        assert len(names) == 1 or _size({k: t[k] for k in names}) <= 600
    from truestar.interop.safetensors_np import open_checkpoint
    got = st._read_checkpoint(folder, "cpu", True, st.LoadReport(folder))
    assert set(got) == set(t) and all(got[k].dtype == t[k].dtype and torch.equal(got[k], t[k]) for k in t)
    assert len(open_checkpoint(folder).files) == len(files)


def test_the_shard_plan_is_the_same_whatever_the_dict_order(tmp_path):
    t = _tensors()
    rev = dict(reversed(list(t.items())))
    st.save_sharded(t, str(tmp_path / "a"), max_shard_bytes=600)
    st.save_sharded(rev, str(tmp_path / "b"), max_shard_bytes=600)
    names = sorted(os.listdir(tmp_path / "a"))
    assert names == sorted(os.listdir(tmp_path / "b"))
    assert all(_bytes(tmp_path / "a" / n) == _bytes(tmp_path / "b" / n) for n in names)


def test_one_shard_is_a_plain_file_and_a_tensor_over_the_budget_has_its_own_shard(tmp_path):
    t = {"a": torch.ones(4), "big": torch.ones(100), "c": torch.ones(4)}
    st.save_sharded(t, str(tmp_path / "one"), max_shard_bytes=10_000)
    assert sorted(os.listdir(tmp_path / "one")) == ["model.safetensors"]
    st.save_sharded(t, str(tmp_path / "two"), max_shard_bytes=64)
    idx = json.load(open(tmp_path / "two" / "model.safetensors.index.json"))["weight_map"]
    assert idx["big"] not in (idx["a"], idx["c"]) and len(set(idx.values())) == 3


def test_a_resave_removes_the_shards_and_index_of_the_earlier_save(tmp_path):
    folder = str(tmp_path / "ck")
    st.save_sharded(_tensors(), folder, max_shard_bytes=1000)
    many = sorted(os.listdir(folder))
    st.save_sharded(_tensors(), folder, max_shard_bytes=10**9)
    assert sorted(os.listdir(folder)) == ["model.safetensors"] and len(many) > 2
    st.save_sharded(_tensors(), folder, max_shard_bytes=1000)
    files = sorted(os.listdir(folder))
    assert "model.safetensors" not in files and "model.safetensors.index.json" in files


def test_the_index_and_the_shards_are_checked_against_each_other_on_read(tmp_path):
    folder = str(tmp_path / "ck")
    st.save_sharded(_tensors(), folder, max_shard_bytes=600)
    victim = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))[1]
    os.remove(os.path.join(folder, victim))
    from truestar.interop.safetensors_np import SafetensorsError as ShardError
    with pytest.raises(ShardError, match="named by the index but not found"):
        st._read_checkpoint(folder, "cpu", True, st.LoadReport(folder))


def test_max_shard_bytes_must_be_a_positive_int(tmp_path):
    with pytest.raises(st.SafetensorsError, match="positive int"):
        st.save_sharded({"a": torch.ones(1)}, str(tmp_path / "x"), max_shard_bytes=0)


def test_sharded_files_are_readable_by_the_safetensors_package(tmp_path):
    sf = pytest.importorskip("safetensors.torch")
    t = _tensors()
    folder = str(tmp_path / "ck")
    st.save_sharded(t, folder, max_shard_bytes=600)
    idx = json.load(open(os.path.join(folder, "model.safetensors.index.json")))["weight_map"]
    for f in sorted(set(idx.values())):
        got = sf.load_file(os.path.join(folder, f))
        assert all(torch.equal(got[k], t[k]) for k in got) and {k for k in got} == {k for k, v in idx.items() if v == f}


def test_sharded_async_matches_sync_and_copies_first(tmp_path):
    t = _tensors()
    st.save_sharded(t, str(tmp_path / "s"), max_shard_bytes=600)
    gate = threading.Event()
    blocker = st._submit(gate.wait, "blocker")
    h = st.save_sharded_async(t, str(tmp_path / "a"), max_shard_bytes=600)
    for v in t.values():
        v.zero_()
    gate.set()
    blocker.result()
    h.result()
    names = sorted(os.listdir(tmp_path / "s"))
    assert names == sorted(os.listdir(tmp_path / "a"))
    assert all(_bytes(tmp_path / "s" / n) == _bytes(tmp_path / "a" / n) for n in names)


# ----------------------------------------------------------------------------- training step


def test_step_save_async_is_the_sync_file_and_the_next_step_cannot_change_it(tmp_path):
    x, y = _xy()
    step = _step()
    state = step.init(MLP.init(0))
    state, _ = step(state, x[:6], y[:6])
    loader = _loader(ArraySource(x, y))
    next(iter(loader))
    step.save(str(tmp_path / "sync.st"), state, loader=loader)
    gate = threading.Event()
    blocker = st._submit(gate.wait, "blocker")
    h = step.save_async(str(tmp_path / "async.st"), state, loader=loader)
    state2, _ = step(state, x[6:12], y[6:12])      # training goes on while the writer is busy
    next(iter(loader))
    gate.set()
    blocker.result()
    assert h.result() == str(tmp_path / "async.st")
    assert _bytes(tmp_path / "sync.st") == _bytes(tmp_path / "async.st")
    back = _step().load(str(tmp_path / "async.st"))
    assert back.step == 1


def test_fit_with_async_checkpoints_writes_the_same_files_as_fit(tmp_path):
    x, y = _xy()
    src = ArraySource(x, y)
    step = _step()
    s1, h1 = truestar.fit(step, step.init(MLP.init(0)), _loader(src), checkpoint=str(tmp_path / "s.st"),
                          checkpoint_every=2)
    step2 = _step()
    s2, h2 = truestar.fit(step2, step2.init(MLP.init(0)), _loader(src), checkpoint=str(tmp_path / "a.st"),
                          checkpoint_every=2, async_checkpoint=True)
    assert [r.loss for r in h1] == [r.loss for r in h2]
    assert _bytes(tmp_path / "s.st") == _bytes(tmp_path / "a.st")      # fit waited for the last write
    # resume from the async file equals the uninterrupted run
    ck = str(tmp_path / "half.st")
    step3 = _step()
    truestar.fit(step3, step3.init(MLP.init(0)), _loader(src), steps=3, checkpoint=ck, async_checkpoint=True)
    step4, loader4 = _step(), _loader(src)
    state = step4.load(ck, loader=loader4)
    resumed, h3 = truestar.fit(step4, state, loader4)
    assert [r.loss for r in h3] == [r.loss for r in h1[3:]]


def test_a_failing_async_checkpoint_is_raised_by_fit(tmp_path):
    x, y = _xy()
    blocked = tmp_path / "file"
    blocked.write_bytes(b"x")
    step = _step()
    with pytest.raises(OSError):
        truestar.fit(step, step.init(MLP.init(0)), _loader(ArraySource(x, y)), steps=2,
                     checkpoint=str(blocked / "in.st"), async_checkpoint=True)


def test_replica_async_is_the_sync_part(tmp_path):
    x, y = _xy()
    step = _step()
    state, _ = step(step.init(MLP.init(0)), x[:6], y[:6])
    loader = _loader(ArraySource(x, y))
    next(iter(loader))
    p1 = step.save_replica(str(tmp_path / "s"), state, loader=loader)
    p2 = step.save_replica_async(str(tmp_path / "a"), state, loader=loader).result()
    assert os.path.basename(p1) == os.path.basename(p2)
    assert _bytes(p1) == _bytes(p2)
    loader2 = _loader(ArraySource(x, y))
    back = _step().load_replicas(str(tmp_path / "a"), loader=loader2)
    assert back.step == 1 and loader2.position == loader.position
