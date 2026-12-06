"""Fixed size decode buckets (serve/buckets.py, docs/SERVE.md, Decode buckets): a live row's bits do not
depend on the bucket it is padded into, on what the pad rows hold or on where in the bucket it sits,
and the default (power of two) path is unchanged when buckets are off."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("numba")

from truestar.serve.buckets import BucketError, DecodeBuckets  # noqa: E402
from truestar.serve.check import _requests, check_invariance, drive  # noqa: E402
from truestar.serve.engine import Engine, Request, StepRunner  # noqa: E402
from truestar.serve.model import TinyLM, config  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def model():
    return TinyLM(config("tiny"))


@pytest.fixture(scope="module")
def cpu(model):
    return StepRunner(model, "cpu")


class Recorder:
    """Wraps a runner; records every call's inputs and logits (as host copies)."""

    def __init__(self, inner):
        self.inner, self.c, self.executor = inner, inner.c, inner.executor
        self.calls = []

    def pools(self, n):
        return self.inner.pools(n)

    def __call__(self, ids, pos, slots, table, kp, vp):
        lg, kp, vp = self.inner(ids, pos, slots, table, kp, vp)
        self.calls.append({"ids": ids.reshape(-1).numpy().copy(), "pos": pos.reshape(-1).numpy().copy(),
                           "slots": slots.reshape(-1).numpy().copy(), "table": table.numpy().copy(),
                           "logits": lg.detach().cpu().numpy().copy()})
        return lg, kp, vp


def _arrivals(c):
    targets, others, _ = _requests(c)
    return [(0, o) for o in others[:3]] + [(0, targets[0]), (0, targets[1])] + \
        [(2, others[3]), (4, others[4]), (5, others[5]), (9, others[6])]


def _live_bits(rec, pad_base):
    """Per call: {slot: logits row bytes} of the live rows (a live row writes a slot below pad_base)."""
    out = []
    for call in rec.calls:
        live = np.flatnonzero(call["slots"] < pad_base)
        out.append({int(call["slots"][i]): call["logits"][i].tobytes() for i in live})
    return out


SETS = [(16,), (1, 2, 4, 8, 16), (3, 7, 16), (5, 16)]


def test_live_row_logits_keep_their_bits_across_buckets_pads_and_layouts(model, cpu):
    """Every step of a mixed decode and chunked prefill run, the same schedule (max_rows 16, chunk 4)
    in the unbucketed engine and under 4 bucket sets x 3 pad contents x 3 layouts: every live row's
    logits are the same bytes. The pad rows really held NaN (their logits are NaN) and the live rows
    really moved (spread puts some off the front)."""
    c = model.c
    arrivals = _arrivals(c)

    def run(buckets):
        rec = Recorder(cpu)
        eng = Engine(model, runner=rec, prefix_cache=False, chunk=4, max_batch=8, max_rows=16, buckets=buckets)
        seqs = drive(eng, arrivals)
        return rec, eng, [(tuple(s.out), tuple(s.logprobs), tuple(map(tuple, s.top))) for s in seqs]

    base_rec, base_eng, base_out = run(None)
    base = _live_bits(base_rec, base_eng.pad_base)
    assert all(len(np.flatnonzero(cl["slots"] < base_eng.pad_base)) >= 1 for cl in base_rec.calls)
    seen_nan_pad = seen_moved = False
    sizes_seen = set()
    for sizes in SETS:
        for pad in ("zeros", "random", "nan"):
            for layout in ("front", "back", "spread"):
                b = DecodeBuckets(sizes, pad=pad, layout=layout, seed=3)
                rec, eng, out = run(b)
                assert out == base_out, (sizes, pad, layout)
                assert _live_bits(rec, eng.pad_base) == base, (sizes, pad, layout)
                for cl in rec.calls:
                    n = len(cl["slots"])
                    assert n in sizes
                    sizes_seen.add(n)
                    live = cl["slots"] < eng.pad_base
                    if pad == "nan" and (~live).any():
                        seen_nan_pad |= bool(np.isnan(cl["logits"][~live]).any())
                    if layout == "spread" and not live[:live.sum()].all():
                        seen_moved = True
                    if layout == "back":
                        assert live[n - live.sum():].all()
    assert seen_nan_pad and seen_moved
    assert sizes_seen >= {1, 2, 3, 4, 5, 7, 8, 16}


def test_bucket_scenarios_of_the_guarantee_check_hold(model, cpu):
    """check_invariance with buckets 1,4,8: both requests, batched in every pad content and layout,
    give the unbucketed alone run's tokens, logprobs and top logprobs."""
    rep = check_invariance(model, cpu, buckets=(1, 4, 8))
    rows = [r for r in rep["rows"] if r["scenario"].startswith("decode buckets 1,4,8")]
    assert len(rows) == 2 * 9 and all(r["bitwise"] for r in rows), rows
    assert rep["invariant"] and rep["codes"] == ["TS1400"]


class BatchReduce:
    """A planted fault: every row's logits pick up 0 times the sum over all rows of the call (a
    reduction across the batch). Finite pad rows leave the bits alone; a NaN pad row poisons them."""

    def __init__(self, inner):
        self.inner, self.c, self.executor = inner, inner.c, "planted"

    def pools(self, n):
        return self.inner.pools(n)

    def __call__(self, *a):
        lg, kp, vp = self.inner(*a)
        return lg + 0.0 * lg.sum(dim=0, keepdim=True), kp, vp


def test_a_reduction_across_the_batch_is_caught_by_the_nan_pad(model, cpu):
    rep = check_invariance(model, BatchReduce(cpu), buckets=(1, 4, 8))
    bad = {r["scenario"] for r in rep["rows"] if not r["bitwise"]}
    assert "TS1401" in rep["codes"]
    assert any("pad nan" in s for s in bad)
    assert not any("pad zeros" in s for s in bad)


def test_default_path_keeps_power_of_two_padding(model, cpu):
    """Buckets off: rows padded to the next power of two, pad rows token 0 at position 0 with table
    row 0 and scratch slots pad_base onward, live rows first; warm up runs every power of two."""
    rec = Recorder(cpu)
    eng = Engine(model, runner=rec, prefix_cache=False, max_batch=8, max_rows=64)
    assert eng.buckets is None
    drive(eng, _arrivals(model.c))
    for cl in rec.calls:
        n = len(cl["slots"])
        live = int((cl["slots"] < eng.pad_base).sum())
        assert n == 1 << max(0, (live - 1).bit_length())
        assert (cl["slots"][:live] < eng.pad_base).all()
        assert (cl["ids"][live:] == 0).all() and (cl["pos"][live:] == 0).all() and (cl["table"][live:] == 0).all()
        assert (cl["slots"][live:] == eng.pad_base + np.arange(n - live)).all()
    rec.calls.clear()
    eng.warmup()
    assert [len(cl["slots"]) for cl in rec.calls] == [1, 2, 4, 8, 16, 32, 64]


def test_warmup_runs_the_declared_buckets_only(model, cpu):
    rec = Recorder(cpu)
    eng = Engine(model, runner=rec, max_rows=24, buckets="24,1,6")
    eng.warmup()
    assert [len(cl["slots"]) for cl in rec.calls] == [1, 6, 24]


def test_bucket_declarations_are_refused_by_code(model, cpu):
    bad = [lambda: DecodeBuckets(()), lambda: DecodeBuckets((0, 4)), lambda: DecodeBuckets((4, 4)),
           lambda: DecodeBuckets((1.5,)), lambda: DecodeBuckets((True,)), lambda: DecodeBuckets((4,), pad="ones"),
           lambda: DecodeBuckets((4,), layout="middle"), lambda: DecodeBuckets.parse("1,a"),
           lambda: Engine(model, runner=cpu, max_rows=16, buckets=(1, 8)),
           lambda: Engine(model, runner=cpu, max_rows=8, buckets=(1, 16))]
    for f in bad:
        with pytest.raises(BucketError) as e:
            f()
        assert e.value.code == "TS1439" and "[TS1439]" in str(e.value)
    b = DecodeBuckets((8, 1, 3))
    assert b.sizes == (1, 3, 8) and [b.size_for(n) for n in (1, 2, 3, 4, 8)] == [1, 3, 3, 8, 8]
    with pytest.raises(BucketError):
        b.size_for(9)


def test_cli_refuses_bad_buckets_with_one_json_document():
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    p = subprocess.run([sys.executable, "-m", "truestar", "serve", "--check", "--decode-buckets", "0,4",
                        "--format", "agent"], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 2, p.stderr
    doc = json.loads(p.stdout)
    assert doc["codes"] == ["TS1439"] and doc["status"] == "error"


# ----------------------------------------------------------------------------- CUDA (owed, OWED_GPU.md)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_one_graph_per_bucket_and_the_unbucketed_bits():
    """On CUDA every declared bucket is recorded once as a graph (after its verified first call) and
    replayed; the live rows give the unbucketed engine's tokens and logprob bits for every pad content
    and layout."""
    m = TinyLM(config("tiny"))
    cuda = StepRunner(m, "cuda")
    arrivals = _arrivals(m.c)
    base = [(s.out, [float(x).hex() for x in s.logprobs], s.top)
            for s in drive(Engine(m, runner=cuda, prefix_cache=False, chunk=4, max_batch=8, max_rows=16), arrivals)]
    for pad in ("zeros", "random", "nan"):
        for layout in ("front", "spread"):
            g0 = cuda.call.num_graphs
            eng = Engine(m, runner=cuda, prefix_cache=False, chunk=4, max_batch=8, max_rows=16,
                         buckets=DecodeBuckets((1, 4, 16), pad=pad, layout=layout))
            eng.warmup()
            replays = cuda.call.replays
            out = [(s.out, [float(x).hex() for x in s.logprobs], s.top) for s in drive(eng, arrivals)]
            assert out == base, (pad, layout)
            assert cuda.call.replays - replays == eng.steps          # every step a replay, no new recording
            assert cuda.call.num_graphs - g0 <= 3
    shapes = {k[2][0][0][0] for k in cuda.call._entries}
    assert {1, 4, 16} <= shapes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_bucket_bench_runs_and_labels_its_numbers():
    """scripts/bench_decode_buckets.py on CUDA: the bucketed and the power of two engine give the same
    bits, and the report holds both step times (the A/B owed to the L40S, OWED_GPU.md)."""
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "bench_decode_buckets.py"), "--device", "cuda",
                        "--steps", "20"], capture_output=True, text=True, timeout=1800,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")))
    assert p.returncode == 0, p.stderr
    rep = json.loads(p.stdout)
    assert rep["same_bits"] and rep["bucketed"]["step_ms"] > 0 and rep["power_of_two"]["step_ms"] > 0
