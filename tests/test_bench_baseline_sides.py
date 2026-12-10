"""The baseline sides the fair benchmark spec requires (docs/BENCHMARKING.md, backlog 11) run and give
correct results, at smoke sizes. These are correctness smokes of the bench scripts, not timings: every
number they print is thrown away; the locked bench pass runs the real rows.

* bench_attention_fwdbwd.py ``flex``: FlexAttention under torch.compile max-autotune, causal block mask;
* bench_decode_gap.py ``compile_ro``: torch.compile reduce-overhead decode attention and decode block;
* bench_train.py ``eager_graph``: the eager step captured whole in one CUDA graph (same parameters as
  the eager step after the same number of steps);
* bench_cpu.py ``--require-compile``: torch.compile on the CPU (a machine with a C++ compiler);
* bench_compile_cold.py ``torch_default`` / ``torch_max-autotune``, cold and ``--warm``.

GPU smokes: PC gpulock or the G14 queue. CPU smokes: OVH (g++ there; the PC has no C++ compiler).
"""

import copy
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")


def _cxx():
    """A C++ compiler and Python.h (inductor's CPU build needs both), found without the scripts."""
    import shutil
    import sysconfig
    if sys.platform == "win32":
        # inductor on Windows builds with CXX or else cl (MSVC) and nothing else: a g++ on PATH
        # (the runners' MinGW) does not count
        want = os.environ.get("CXX") or "cl"
        cc = want if shutil.which(want) else None
    else:
        cc = next((n for n in (os.environ.get("CXX") or "", "g++", "clang++") if n and shutil.which(n)), None)
    dirs = [sysconfig.get_paths().get("include") or ""] + (os.environ.get("CPATH") or "").split(os.pathsep)
    return cc if any(d and os.path.isfile(os.path.join(d, "Python.h")) for d in dirs) else None


needs_cxx = pytest.mark.skipif(_cxx() is None, reason="torch.compile on the CPU needs a C++ compiler and Python.h")


def _env(**extra):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), SCRIPTS]))
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    env.update(extra)
    return env


def _run(args, timeout=1800, **extra):
    p = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=_env(**extra),
                       timeout=timeout, cwd=ROOT)
    out = p.stdout + p.stderr
    print(out[-4000:])
    return p.returncode, out


# ------------------------------------------------------------------------------------------ GPU


@needs_cuda
@pytest.mark.slow
# measured alone on the A10G (torch 2.14.1, 12-09, twice): MemAvailable fell 1.84 and 2.17 GB, the
# pytest process and its bench child peaked at 2.78 to 2.83 GB rss (1.79 to 1.87 GB uss). The bench
# script kills its child below 3 GB free on the host (run_isolated), so the test waits for room
# (tests/conftest.py) rather than start next to other marked tests (A10G full suite 12-09: killed at
# 3.0 GB free with 2 workers on 32 GB)
@pytest.mark.host_memory(2.9)
def test_flex_attention_side_runs_on_cuda_and_matches_float64(tmp_path):
    out = tmp_path / "attn.json"
    sides = ["--tokens", "512", "--sides", "truestar_step,sdpa_flash,flex"]
    try:        # the script's per case child processes watch host memory with psutil
        import psutil  # noqa: F401
        how = ["--S", "256", "--D", "64", "--dtypes", "float16", "--causal", "1,0", "--per-process", "dtype"]
    except ImportError:   # a box without psutil (the G14 venv): both cases in this one child, same sides
        how = ["--one-case", "float16,64,256,1;float16,64,256,0"]
    rc, log = _run([os.path.join(SCRIPTS, "bench_attention_fwdbwd.py"), *how, *sides, "--out", str(out)])
    assert rc == 0, log[-3000:]
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 2, rows
    for row in rows:
        # a case the script could not finish is {"case", "failed"} with the reason (the host memory
        # guard of run_isolated, a crash), with no sides: name it (A10G full suite 12-08: KeyError)
        assert "failed" not in row and "sides" in row, row
        flex = row["sides"]["flex"]
        assert "error" not in flex, flex
        assert flex["fwdbwd_ms"]["n"] > 0 and flex["bwd_ms"]["n"] > 0, flex
        assert "max-autotune" in flex["note"], flex["note"]
        err = flex["rel_err_vs_f64_max"]
        assert set(err) == {"o", "dq", "dk", "dv"} and max(err.values()) < 2e-2, err
        assert "flex" in row["stop"]["fwdbwd"]["raw"] and "flex" in row["stop"]["bwd"]["raw"], row["stop"].keys()


@needs_cuda
@pytest.mark.slow
def test_reduce_overhead_decode_side_runs_on_cuda(tmp_path):
    out = tmp_path / "dec.json"
    rc, log = _run([os.path.join(SCRIPTS, "bench_decode_gap.py"), "--what", "attn,block", "--batches", "1",
                    "--contexts", "256", "--dtypes", "float16", "--tools", "ro", "--rounds", "2", "--samples", "1",
                    "--warm", "0.05", "--lumen", "0", "--json", str(out)])
    assert rc == 0, log[-3000:]
    rows = json.loads(out.read_text())["rows"]
    assert [r["what"] for r in rows] == ["attn", "block"], rows
    for r in rows:
        assert "failed" not in r, r
        assert "compile_ro" in r["times"] and "compile_maxat" not in r["times"], r["times"].keys()
        info = r["info"]["compile_ro"]
        assert info["mode"] == "reduce-overhead" and info["err"] < 2e-2, info
        assert isinstance(info["cudagraph_skips"], int)


@needs_cuda
@pytest.mark.parametrize("opt_kind", ["sgd", "adamw"])
def test_eager_graph_train_side_matches_the_eager_step_cuda(opt_kind):
    """The captured eager step updates the parameters exactly as the eager step does (same kernels,
    replayed): after the same number of steps, the parameters are equal."""
    sys.path.insert(0, SCRIPTS)
    import bench_train as BT
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10))
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, 64, generator=g).cuda()
    y = torch.randint(0, 10, (16,), generator=g).cuda()
    loss_fn = torch.nn.functional.cross_entropy
    replay, gm, _, done = BT.eager_graph_step(model, x, y, loss_fn, opt_kind)
    # reuse every free cached block, as the bench does after building its other sides: a graph whose
    # static inputs were freed would now read this junk (the bench_train smoke failed so first)
    torch.cuda.synchronize()
    junk = [torch.full((n_,), -7, dtype=torch.int64, device="cuda") for n_ in (16, 64, 512, 2048) for _ in range(32)]
    n = 6
    for _ in range(n - done):
        loss_g = replay()
    torch.cuda.synchronize()
    del junk

    em = copy.deepcopy(model).cuda().eval()
    opt = BT.torch_opt(opt_kind, em.parameters(), capturable=True)
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        loss_e = loss_fn(em(x), y)
        loss_e.backward()
        opt.step()
    torch.cuda.synchronize()
    for (name, a), b in zip(gm.named_parameters(), em.parameters()):
        assert torch.allclose(a, b, rtol=1e-6, atol=1e-7), (name, float((a - b).abs().max()))
    assert torch.allclose(loss_g, loss_e.detach(), rtol=1e-6, atol=1e-7)
    # and the parameters moved: the replays are real steps, not the captured warm up state
    assert any(not torch.equal(a.cpu(), b) for a, b in zip(gm.parameters(), model.parameters()))


@needs_cuda
@pytest.mark.slow
def test_bench_train_eager_graph_side_prints_a_row_cuda(tmp_path):
    out = tmp_path / "train.jsonl"
    rc, log = _run([os.path.join(SCRIPTS, "bench_train.py"), "--model", "mlp", "--batch", "8", "--opt", "adamw",
                    "--tools", "eager,eager_graph", "--rounds", "1", "--reps", "2", "--warmup", "1",
                    "--json", str(out)])
    assert rc == 0, log[-3000:]
    rows = {r["side"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert set(rows) == {"eager", "eager_graph"}, rows
    assert rows["eager_graph"]["n"] == 2 and rows["eager_graph"]["median_ms"] > 0
    assert rows["eager_graph"]["peak_mib"] is None          # a graph pool is reserved at capture


@needs_cuda
@pytest.mark.slow
def test_compile_cold_torch_sides_cold_and_warm_cuda(tmp_path):
    _compile_cold(tmp_path, "cuda")


# ------------------------------------------------------------------------------------------ CPU


def test_bench_cpu_require_compile_refuses_without_a_compiler(monkeypatch, capsys):
    sys.path.insert(0, SCRIPTS)
    import bench_cpu
    monkeypatch.setattr(bench_cpu, "cxx_compiler", lambda: None)
    assert bench_cpu.main(["--cases", "mlp_fwd", "--require-compile"]) == 3
    assert "no C++ compiler" in capsys.readouterr().out
    monkeypatch.setattr(bench_cpu, "cxx_compiler", lambda: "/usr/bin/g++")
    monkeypatch.setattr(bench_cpu, "python_headers", lambda: None)
    assert bench_cpu.main(["--cases", "mlp_fwd", "--require-compile"]) == 3
    assert "no Python.h" in capsys.readouterr().out


@needs_cxx
@pytest.mark.slow
def test_bench_cpu_torch_compile_side_runs_on_the_cpu(tmp_path):
    out = tmp_path / "cpu.json"
    # --threads 2 needs a numba pool of 2: a NUMBA_NUM_THREADS=1 inherited from a test box caps the
    # pool at 1 and numba.set_num_threads(2) raises (seen on the shared CPU box and in CI runners)
    rc, log = _run([os.path.join(SCRIPTS, "bench_cpu.py"), "--cases", "mlp_fwd", "--threads", "2", "--rounds", "1",
                    "--reps", "1", "--require-compile", "--json", str(out)], CUDA_VISIBLE_DEVICES="",
                   NUMBA_NUM_THREADS="2")
    assert rc == 0, log[-3000:]
    rows = {r["arm"]: r for r in json.loads(out.read_text())}
    tc = rows["torch.compile"]
    assert tc["ms"] is not None and tc["err"] < 1e-3, tc
    assert rows["truestar"]["bits"] is True and rows["truestar"]["err"] < 1e-3, rows["truestar"]
    if hasattr(os, "getloadavg"):       # the shared box's load is in every row
        assert len(tc["load"]["start"]["loadavg"]) == 3 and tc["load"]["end"]["cpus"] >= 1, tc["load"]


@needs_cxx
@pytest.mark.slow
def test_compile_cold_torch_sides_cold_and_warm_cpu(tmp_path):
    _compile_cold(tmp_path, "cpu")


def _compile_cold(tmp_path, device):
    out = tmp_path / "cold.json"
    rc, log = _run([os.path.join(SCRIPTS, "bench_compile_cold.py"), "--device", device, "--workloads", "mlp",
                    "--rounds", "1", "--no-lock", "--json", str(out)], timeout=3000)
    assert rc == 0, log[-3000:]
    rows = {(r["src"], r["phase"]): r for r in json.loads(out.read_text())}
    assert set(rows) == {(a, p) for a in ("this", "torch_default", "torch_max-autotune") for p in ("cold", "warm")}, rows
    for arm in ("torch_default", "torch_max-autotune"):
        cold, warm = rows[(arm, "cold")]["runs"][0], rows[(arm, "warm")]["runs"][0]
        assert cold["mode"] == arm[len("torch_"):]
        assert cold["fx_graph_cache_miss"] > 0 and cold["fx_graph_cache_hit"] == 0, cold
        assert warm["fx_graph_cache_hit"] > 0, warm                 # the warm process read the cold one's cache
        assert cold["cache_dir"] == warm["cache_dir"]
        assert cold["no_lock"] is True and warm["no_lock"] is True       # smoke rows say so
        for r in (cold, warm):
            assert r["first_result_s"] > 0 and r["max_abs_diff_vs_eager"] < 1e-3, r
    ts_cold, ts_warm = rows[("this", "cold")], rows[("this", "warm")]
    assert ts_cold["sha256"] == ts_warm["sha256"], "Truestar's warm cache must give the cold run's bits"
    assert "every Truestar tree, phase and round bitwise equal: True" in log


# ------------------------------------------------- every case compiles from a clean state


def _entries(fn):
    """dynamo cache entries on a function's (or a module class's forward's) code object."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    return len(_debug_get_cache_entry_list(getattr(fn, "__code__", fn)))


@needs_cuda
def test_decode_cases_do_not_inherit_compile_entries_cuda(monkeypatch):
    """bench_decode_gap: the second case's torch.compile side starts with no entries of the first
    (the same DecodeAttn.forward code object in both). No timing: run_rounds is a stub."""
    import argparse
    sys.path.insert(0, SCRIPTS)
    import bench_decode_gap as BD
    monkeypatch.setattr(BD, "run_rounds", lambda tools, *a, **k: {
        n: {"median_ms": 1.0, "p10_ms": 1.0, "p90_ms": 1.0, "n": 1, "G": 1} for n in tools})
    a = argparse.Namespace(tools="ro", rounds=1, samples=1, warm=0.0, lumen=0)
    torch._dynamo.reset()
    _, info1, _ = BD.attn_case(1, 256, torch.float16, a, print)
    n1 = _entries(BD.DecodeAttn.forward)
    _, info2, _ = BD.attn_case(1, 512, torch.float16, a, print)
    n2 = _entries(BD.DecodeAttn.forward)
    assert "compile_ro" in info1 and "compile_ro" in info2
    assert n2 == n1, f"compiled entries on the shared forward after case 1: {n1}, after case 2: {n2}"


@needs_cuda
def test_attention_cases_do_not_inherit_compile_entries_cuda(monkeypatch):
    """bench_attention_fwdbwd: the flex side of the second case starts with no entries of the
    first (flex_attention's code object in both). No timing: time_sides is a stub."""
    sys.path.insert(0, SCRIPTS)
    import bench_attention_fwdbwd as BA
    from torch.nn.attention.flex_attention import flex_attention

    def no_timing(sides, what, rounds=5, per_round=5, warm_s=0.5, stops=None):
        live = [s for s in sides if getattr(s, what, None) is not None]
        if stops is not None:
            stops[what] = {}
        return {s.name: [1.0] for s in live}
    monkeypatch.setattr(BA, "time_sides", no_timing)
    monkeypatch.setattr(BA, "FLEX_MODE", ["default"])
    torch._dynamo.reset()
    counts = []
    for S in (128, 256):
        row = BA.run_case(1, S, 2, 64, torch.float16, True, ["flex"], None)
        assert "error" not in row["sides"]["flex"], row["sides"]["flex"]
        counts.append(_entries(flex_attention))
    assert counts[1] == counts[0], f"compiled entries on flex_attention per case: {counts}"


def test_every_multi_case_gate_script_starts_each_case_clean():
    """The gate scripts that build torch.compile sides for several cases in one process call the
    clean state helper; bench_train.py and bench_compile_cold.py run one case per process."""
    many = ("bench_decode_gap.py", "bench_attention_fwdbwd.py", "bench_train_amp.py", "bench_cpu.py",
            "bench_gapinfer.py", "bench_lumen_gemm.py", "bench_launchpath.py", "bench_hostpath.py",
            "moe_routed_bench.py")
    for name in many:
        with open(os.path.join(SCRIPTS, name), encoding="utf-8") as f:
            src = f.read()
        assert "fresh_compile_state()" in src and src.count("_fresh_compile()") >= 2, name   # its def + a call per case


def _cs():
    sys.path.insert(0, SCRIPTS)
    import bench_compile_state as CS
    return CS


def test_strict_compile_gives_every_side_its_own_entries():
    """Ten sides of one module class at ten shapes: each side compiles its own static graph on its own
    code object; the class's forward and the other sides gain nothing (CPU, backend eager)."""
    CS = _cs()

    class M(torch.nn.Module):
        def forward(self, x):
            return x.sin() * 2

    sides = []
    for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        c = CS.strict_compile(M(), backend="eager")
        c(torch.randn(n))
        with torch.no_grad():
            c(torch.randn(n))
        sides.append(c)
    assert [CS.compiled_entries(c) for c in sides] == [2] * 10       # grad on / off, nothing else
    assert CS.compiled_entries(M.forward) == 0


def test_compile_guard_fails_a_row_on_a_recompile_limit_hit():
    CS = _cs()

    def f(x):
        return x.cos() + 1

    c = torch.compile(f, backend="eager", dynamic=False)
    torch._dynamo.reset()
    with pytest.raises(Exception):
        with CS.CompileGuard() as g:
            for n in range(1, 12):              # 11 shapes on one code object, limit 8
                c(torch.randn(n))
    assert any("recompile limit" in p for p in g.problems), g.problems
    torch._dynamo.reset()


def test_compile_guard_fails_a_row_on_eager_flex_attention():
    """FlexAttention warns once per process when it runs unfused; the guard re-arms it per row."""
    CS = _cs()
    from torch.nn.attention.flex_attention import flex_attention
    q = torch.randn(1, 1, 16, 16)
    for _ in range(2):                         # the second row is caught too
        with CS.CompileGuard() as g:
            flex_attention(q, q, q)
        assert any("unfused" in p for p in g.problems), g.problems
