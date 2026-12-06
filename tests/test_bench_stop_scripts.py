"""The timing loops of the gate benchmarks run through truestar_bench_stop (CPU only: the CUDA
event and sync calls are replaced by a fake clock; nothing touches a GPU)."""

import importlib
import os
import sys

import pytest

torch = pytest.importorskip("torch")
HERE = os.path.join(os.path.dirname(__file__), os.pardir, "scripts")
sys.path.insert(0, HERE)


class FakeClock:
    """Each call of a side advances a fake clock by that side's cost; events read it."""
    now = 0.0

    class Event:
        def __init__(self, enable_timing=False):
            self.t = None

        def record(self):
            self.t = FakeClock.now

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.t - self.t

    @staticmethod
    def side(cost):
        def f(*a, **k):
            FakeClock.now += cost
        return f


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", FakeClock.Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    FakeClock.now = 0.0
    return FakeClock


def _load(name):
    return importlib.import_module(name)


def test_train_amp_loop_runs_every_round_below_the_minimum(fake_cuda):
    m = _load("bench_train_amp")
    sides = {"graph": fake_cuda.side(1.0), "autotune": fake_cuda.side(2.0), "eager": fake_cuda.side(3.0)}
    stop = {}
    t = m.time_sides(sides, None, None, rounds=4, reps=5, stop=stop)
    assert {k: len(v) for k, v in t.items()} == {"graph": 20, "autotune": 20, "eager": 20}
    assert stop["rounds_used"] == 4 and not stop["stopped_early"]
    assert stop["pairs"]["graph|autotune"]["ratio"] == pytest.approx(2.0)


def test_train_amp_loop_stops_early_on_a_clear_row(fake_cuda):
    m = _load("bench_train_amp")
    sides = {"graph": fake_cuda.side(1.0), "autotune": fake_cuda.side(2.0)}
    stop = {}
    t = m.time_sides(sides, None, None, rounds=20, reps=5, stop=stop)
    # constant costs: zero spread, decisive at the first look
    assert stop["rounds_used"] == 6 and stop["stopped_early"] and len(t["graph"]) == 30


def test_attention_loop_keeps_its_sides_and_records_the_stop(fake_cuda):
    m = _load("bench_attention_fwdbwd")

    class S:
        def __init__(self, name, cost):
            self.name, self.fwdbwd = name, fake_cuda.side(cost)
    stops = {}
    t = m.time_sides([S("truestar", 1.0), S("sdpa_cudnn", 0.9), S("truestar_before", 1.1)], "fwdbwd",
                     warm_s=0.0, stops=stops)
    assert sorted(t) == ["sdpa_cudnn", "truestar", "truestar_before"]
    assert all(len(v) == 25 for v in t.values())
    assert list(stops["fwdbwd"]["pairs"]) == ["truestar|sdpa_cudnn"]


def test_gapinfer_and_decode_loops(fake_cuda, monkeypatch):
    gi = _load("bench_gapinfer")
    out = gi.interleaved({"truestar": lambda: None, "eager": lambda: None}, rounds=8, warm_s=0.0)
    assert out["truestar"]["samples"] >= 6 and "async" in gi.LAST_STOP
    dg = _load("bench_decode_gap")
    monkeypatch.setattr(dg, "warm", lambda c, s: None)
    res = dg.run_rounds({"truestar": lambda: None, "sdpa_cudnn": lambda: None}, rounds=8, samples=2, warm_s=0.0, seed=1)
    assert res["truestar"]["n"] in (12, 16) and dg.LAST_STOP["max_rounds"] == 8


def test_lumen_measure(fake_cuda, monkeypatch):
    lg = pytest.importorskip("bench_lumen_gemm")
    monkeypatch.setattr(lg, "_warm", lambda fn, s: None)
    monkeypatch.setattr(lg, "_reps", lambda fn: 3)
    res = lg.measure({"lumen": fake_cuda.side(1.0), "cublas": fake_cuda.side(1.5)}, rounds=20)
    assert res["lumen"]["rounds"] == 6 and lg.LAST_STOP["stopped_early"]
    assert lg.LAST_STOP["pairs"]["lumen|cublas"]["verdict"] == "WIN"


# bench_lumen_gemm: raw rounds of the torch.compile max-autotune side, its compile kept out of the
# timed rounds and under a timeout (the S5 rows read PROVISIONAL without it) ------------------------

def _gemm_judge(rows):
    import benchspec as B
    env = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA GeForce RTX 5070 Ti",
           "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": "bench_lumen_gemm.py",
           "clock_lock_mhz": 2400.0, "verify_mode": "first", "torch": "2.11.0", "triton": "3.7.1",
           "driver": "591.44", "gpu_sample": {"sm_mhz": 2392.0, "util_pct": 0.0}}
    pre = {"ok": True, "gpu": True, "util_pct": 1.0, "other_holders": [],
           "gpulock": {"held": True, "exclusive": True}, "pc_free_mode": {"enabled": False}}
    for r in rows:
        r["stop"] = {k: v for k, v in r["stop"].items() if k not in ("env", "env_start")}
        r["stop"]["preflight"] = dict(pre)
    doc = {"rows": rows, "benchspec": {"script": "bench_lumen_gemm.py", "env_start": env, "preflight": dict(pre),
                                       "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                       "end_check": {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": []}}}
    import json as _j
    return B.validate(_j.loads(_j.dumps(doc, default=str)))


def test_lumen_rows_carry_raw_rounds_of_the_compile_side(fake_cuda, monkeypatch):
    lg = pytest.importorskip("bench_lumen_gemm")
    monkeypatch.setattr(lg, "_warm", lambda fn, s: None)
    monkeypatch.setattr(lg, "_reps", lambda fn: 3)
    sides = {"lumen": fake_cuda.side(1.0), "cublas": fake_cuda.side(1.5), "triton": fake_cuda.side(1.4),
             "compile_max_autotune": fake_cuda.side(1.3)}
    lg.measure(sides, rounds=6)
    raw = lg.LAST_STOP["raw"]
    assert set(raw) == set(sides) and all(len(v) == 6 and all(len(r) == 1 for r in v) for v in raw.values())
    why = _gemm_judge([{"kind": "square", "stop": dict(lg.LAST_STOP)}])
    assert not any("required side" in w or "raw samples" in w or "too few rounds" in w for w in why), why
    del sides["compile_max_autotune"]                       # a row without the compiled side
    lg.measure(sides, rounds=6)
    why = _gemm_judge([{"kind": "square", "stop": dict(lg.LAST_STOP)}])
    assert any("required side(s): compile_max_autotune" in w for w in why), why
    lg.measure(sides, rounds=6)                             # its compile timed out: named, row kept
    why = _gemm_judge([{"kind": "square", "stop": dict(lg.LAST_STOP),
                        "compile_max_autotune_error": "compile timeout after 900 s (child killed)"}])
    assert any(w.startswith("an arm recorded an error") for w in why), why


def test_lumen_compile_is_warmed_in_a_child_under_a_timeout_before_timing():
    lg = pytest.importorskip("bench_lumen_gemm")
    calls = []
    fn = lambda x, y: torch.matmul(x, y)          # noqa: E731
    a, b = torch.randn(8, 4), torch.randn(4, 6)
    spec = lg.warm_spec(8, 6, 4, "float32", "kn", device="cpu", mode="default")
    side, rec = lg.compile_baseline(fn, (a, b), spec, timeout=600, sync=lambda: calls.append("sync"))
    assert side is not None and calls == ["sync"], rec       # compiled and called once, before any timing
    assert rec["compile_warm_s"] >= 0 and rec["compile_s"] >= 0 and "compile_max_autotune_error" not in rec
    assert torch.allclose(side(), a @ b)
    side, rec = lg.compile_baseline(fn, (a, b), spec, timeout=0.01)      # a compile that runs too long
    assert side is None and rec["compile_max_autotune_error"].startswith("compile timeout after 0.01 s")
    bad = dict(spec, dtype="no_such_dtype")                              # a child that fails
    side, rec = lg.compile_baseline(fn, (a, b), bad, timeout=600)
    assert side is None and rec["compile_max_autotune_error"].startswith("compile child exit")


def test_lumen_fused_and_nk_warm_specs_build_the_cases_call(monkeypatch):
    """The child's call for the fused (relu(addmm), bias) and nk (transposed view) cases, with
    torch.compile recorded instead of run (CPU Inductor codegen for these needs a C++ toolchain
    this box does not have; the GPU child runs in the bench rerun)."""
    lg = pytest.importorskip("bench_lumen_gemm")
    seen = []

    def fake_compile(fn, mode=None, dynamic=None):
        def call(*args):
            seen.append((mode, dynamic, [tuple(t.shape) for t in args], [t.stride() for t in args],
                         [t.dtype for t in args]))
            return fn(*args)
        return call
    monkeypatch.setattr(torch, "compile", fake_compile)
    lg.warm_compile(lg.warm_spec(8, 6, 4, "float32", "nk", fused=True, device="cpu", mode="max-autotune"))
    lg.warm_compile(lg.warm_spec(8, 6, 4, "bfloat16", "nk", device="cpu", mode="max-autotune"))
    (m1, d1, shp1, st1, dt1), (m2, d2, shp2, st2, dt2) = seen
    assert m1 == m2 == "max-autotune" and d1 is d2 is False
    assert shp1 == [(8, 4), (4, 6), (6,)] and st1[1] == (1, 4) and dt1 == [torch.float32] * 3   # w.T view, bias
    assert shp2 == [(8, 4), (4, 6)] and st2[1] == (1, 4) and dt2 == [torch.bfloat16] * 2
    assert lg.warm_spec(8, 6, 4, "float32", "kn", tf32=True)["tf32"] is True


def test_lumen_half_rows_print_their_raw_rounds_and_every_case_compiles_by_default():
    src = open(os.path.join(HERE, "bench_lumen_gemm.py"), encoding="utf-8").read().replace("\r\n", "\n")
    i, j = src.index('out["stop"] = dict(LAST_STOP)\n    short = dict(out)'), src.index('print("RESULT " + json.dumps(short')
    assert i < j                                   # the printed half row carries stop (with raw)
    assert "not args.compile_subset or in_subset" in src and "not args.compile_subset or c in COMPILE_SUBSET" in src


def test_gapinfer_launch_rows_time_every_side_an_inference_row_requires(monkeypatch):
    """A launch row with only eager as its baseline read PROVISIONAL (no eager_cuda_graph or
    compile_max_autotune samples): the row now times both, the compile built before any timing."""
    import fnmatch
    import benchspec as B
    gi = _load("bench_gapinfer")
    built = []

    def fake_compile(m, mode=None, dynamic=None):
        built.append(mode)
        return m
    monkeypatch.setattr(gi.torch, "compile", fake_compile)
    monkeypatch.setattr(gi, "eager_graph", lambda fn: fn)
    monkeypatch.setattr(gi, "_fresh_compile", lambda: None)
    model = torch.nn.Linear(4, 3)
    xc = [torch.randn(2, 4)]
    tools, out = gi.launch_tools(lambda xs: None, lambda xs: None, model, xc)
    assert built == ["max-autotune"] and out.shape == (2, 3)
    with torch.no_grad():
        assert torch.equal(out, model(xc[0]))     # a copy (a graph replay would overwrite its output)
    pats = B.SIDES["bench_gapinfer.py"]
    for cls in B.REQUIRED[B.GATE["bench_gapinfer.py"]["kind"]]:
        assert any(fnmatch.fnmatch(n, p) for n in tools for p in pats[cls]), cls
    assert any(fnmatch.fnmatch(n, p) for n in tools for p in pats["measured"])
def test_lumen_strict_decode_rows_time_what_the_product_autotune_times():
    """For M <= SMALL_M the product's strict autotune times the GEMV and the 8 row blocks
    (gemm_f32.autotune); the bench's tuned list has them too (12-05: it had neither, so the M = 1
    strict decode row timed tiled schedules only). Rows above SMALL_M and TF32 rows are unchanged."""
    lg = pytest.importorskip("bench_lumen_gemm")
    from truestar.lumen import gemm_f32 as g32
    from truestar.lumen.gemv_f32 import GemvConfig
    one = lg.candidates32("fma", 1)
    assert one[0] == GemvConfig(1) and all(c in one for c in g32.AUTO_SMALL)
    assert not any(isinstance(c, GemvConfig) for c in lg.candidates32("fma", 16))
    assert not any(isinstance(c, GemvConfig) for c in lg.candidates32("tf32", 1))
    # 12-05: the TF32 decode rows time the 16 row blocks with more K in flight (TCONFIGS["decode"])
    assert g32.TCONFIGS["decode"] in lg.candidates32("tf32", 1)
