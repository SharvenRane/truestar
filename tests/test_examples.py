"""Every example in examples/ runs, gives the result its docstring promises, and stays under a minute.

Each example runs through the real command line in a fresh process, from a temporary directory,
so repros, recordings and artifacts never land in the checkout.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import pytest
import platform as _platform

# torch's own CPU kernels on arm64 (torch 2.15 on a Graviton3, 0.6 J4, local_agents/DONE_06_L9.md):
# strict, so a torch that fixes them fails here and the mark is removed
_TORCH_ARM64 = pytest.mark.xfail(_platform.machine().lower() in ("arm64", "aarch64"), strict=True,
                                 reason="torch on arm64: " + "float32 tanh up to 1324 ulp off (0.56 on x86_64)")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from library_caches import library_caches  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
EXAMPLES = os.path.join(ROOT, "examples")
BUDGET_S = 60.0         # wall seconds an example may take on a machine where it gets its CPUs
MAX_SLOWDOWN = 3.0      # the most the budget stretches on a loaded machine: past it, a failure
SPIN_S = 0.02           # CPU seconds of one share sample
SAMPLE_EVERY_S = 0.5
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _spin_ratio():
    """Wall seconds over CPU seconds of a SPIN_S busy loop on this thread: 1.0 when the thread runs
    whenever it is ready, 1.6 when it waits for a CPU 0.6 s per second of work (a box running 1.6
    ready threads per core: the shared CPU test box with four suites at once)."""
    w0, c0 = time.perf_counter(), time.thread_time()
    while time.thread_time() - c0 < SPIN_S:
        pass
    return (time.perf_counter() - w0) / max(time.thread_time() - c0, 1e-9)


def _load_share():
    """The one minute run queue length per logical CPU (os.getloadavg), 0 where it is not available.

    The spin ratio sees only waiting for a CPU. A box with free logical CPUs whose cores and memory
    are shared with other suites gives a spin ratio of 1.0 and still runs the cold cache quickstart
    at 64 s against 34 to 42 s alone (CPU test box, 64 logical CPUs, four suites): the work runs
    slower, it does not wait. 1 plus this share is the estimate for that case; it is about 1.0 on an
    idle machine."""
    try:
        return os.getloadavg()[0] / (os.cpu_count() or 1)
    except (AttributeError, OSError):
        return 0.0


class _CpuShare:
    """While the example runs, a thread of this process samples _spin_ratio and _load_share every
    SAMPLE_EVERY_S (4% of one core). ``slowdown`` is the larger of the median spin ratio and 1 plus
    the median load share, at least 1 and at most MAX_SLOWDOWN: how much longer the same work takes
    here and now than on a machine where it gets its CPUs.

    Why a ratio measured during the run and not a fixed budget: the quickstart takes 34 to 42 s alone
    on the shared CPU test box and 63 to 76 s while other suites load it (docs/FLAKY_TESTS.md), and
    wall time is what the docs promise. The ratio is measured, not assumed: on an idle machine it is 1.0
    and the budget is the 60 s of the promise, so a real regression still fails there."""

    def __init__(self):
        import threading
        self.samples, self.loads, self._stop = [], [], threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            self.samples.append(_spin_ratio())
            self.loads.append(_load_share())
            self._stop.wait(SAMPLE_EVERY_S)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def slowdown(self):
        s = sorted(self.samples) or [1.0]
        load = sorted(self.loads) or [0.0]
        return min(MAX_SLOWDOWN, max(1.0, s[len(s) // 2], 1.0 + load[len(load) // 2]))


def run(tmp_path, *argv, env=None, module=True):
    """Run `python -m truestar argv` (or `python argv` with module=False) in tmp_path, within BUDGET_S
    wall seconds stretched by the CPU share measured during the run (_CpuShare).

    The child starts with an empty kernel cache of its own (unless ``env`` names one), the first run
    of the example on an installed Truestar, whatever ran before it in this process. A run that also
    compiled the library's own numba functions (it wrote numba cache files of the library:
    tests/library_caches.py) paid a one time cost of the checkout, not of the example, so it runs
    again with a new empty kernel cache and the second run is the one judged."""
    cmd = [sys.executable] + (["-m", "truestar"] if module else []) + list(argv)
    for attempt in (1, 2):
        kernels = tempfile.mkdtemp(prefix="truestar_example_kernels_")
        e = dict(os.environ, PYTHONPATH=SRC, PYTHONIOENCODING="utf-8", TRUESTAR_CACHE_DIR=kernels)
        e.update(env or {})
        before = library_caches(SRC)
        try:
            with _CpuShare() as share:
                t0 = time.perf_counter()
                p = subprocess.run(cmd, cwd=tmp_path, env=e, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=300)
                took = time.perf_counter() - t0
        finally:
            shutil.rmtree(kernels, ignore_errors=True)
        budget = BUDGET_S * share.slowdown
        filled = len(library_caches(SRC) - before)
        if took < budget or not filled:
            break
    assert took < budget, (f"{argv} took {took:.1f} s, budget {budget:.1f} s ({BUDGET_S:g} s times the "
                           f"measured slowdown {share.slowdown:.2f} of this machine during the run; run "
                           f"{attempt}, {filled} library numba cache files written during it)")
    return p


def test_the_budget_stretches_by_the_measured_slowdown_only(tmp_path, monkeypatch):
    """A child that takes 0.6 s against a 0.4 s budget fails on an idle machine (ratio 1.0), passes
    when the machine was measured 3x slower during the run, and fails again past MAX_SLOWDOWN."""
    monkeypatch.setattr(sys.modules[__name__], "BUDGET_S", 0.4)
    child = ("-c", "import time; time.sleep(0.6)")
    monkeypatch.setattr(sys.modules[__name__], "_spin_ratio", lambda: 1.0)
    monkeypatch.setattr(sys.modules[__name__], "_load_share", lambda: 0.0)
    with pytest.raises(AssertionError, match="slowdown 1.00"):
        run(tmp_path, *child, module=False)
    monkeypatch.setattr(sys.modules[__name__], "_load_share", lambda: 1.9)   # busy cores, no queue
    assert run(tmp_path, *child, module=False).returncode == 0
    monkeypatch.setattr(sys.modules[__name__], "_load_share", lambda: 0.0)
    monkeypatch.setattr(sys.modules[__name__], "_spin_ratio", lambda: 3.0)
    assert run(tmp_path, *child, module=False).returncode == 0
    monkeypatch.setattr(sys.modules[__name__], "MAX_SLOWDOWN", 1.2)
    with pytest.raises(AssertionError, match="slowdown 1.20"):
        run(tmp_path, *child, module=False)


def ex(name):
    return os.path.join(EXAMPLES, name)


def test_every_example_is_tested():
    tested = {"cpu_check.py", "fault_demo.py", "check_model.py", "backward_model.py",
              "record_diff_model.py", "invariance_model.py", "port_reference.py",
              "port_candidate.py", "export_model.py", "native_function.py", "custom_op.py",
              "fix_demo.py", "llama_kv_decode.py", "rl_kernels_pair.py", "llama_paged_decode.py",
              "range_model.py", "roundmodel_mlp.py", "kernel_reference.py", "kernel_candidate.py", "device_softplus.py",
              "size_cliff.py", "parallel_model.py", "spike_demo.py", "precision_model.py", "nn_mlp.py",
              "nn_cnn.py", "nn_gpt.py", "llama_kvquant_decode.py", "quickstart.py", "compiled_native.py",
              "rng_keyed.py", "referee_dispute.py", "changepack_upgrade.py", "train_replay.py",
              "evalcert_mlp.py", "exact_dp_train.py", "splice_model.py", "bounds_mlp.py"}
    assert {f for f in os.listdir(EXAMPLES) if f.endswith(".py")} == tested


def test_cpu_check_is_clean(tmp_path):
    p = run(tmp_path, "check", ex("cpu_check.py"), "--backends", "cpu")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "overall: OK" in p.stdout


def test_check_blames_the_one_pass_variance(tmp_path):
    p = run(tmp_path, "check", ex("check_model.py"), "--backends", "cpu")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "first divergent module: norm#0 (OnePassNorm)" in p.stdout
    assert "check_model.py:17" in p.stdout
    # The module is wrong, the subtraction is not: aten.sub is correctly rounded and its inputs cancel
    # (TS015's conditioning test per op, 8faecb9). The report names the op where the formula loses
    # its digits and writes no single op repro, which would accuse a correct PyTorch op.
    assert "first divergent op" not in p.stdout
    assert "no single ATen op was confirmed wrong for its own inputs" in p.stdout
    assert "the formula loses its digits at aten.sub.Tensor (op 5 of 10, amplification " in p.stdout
    repro = tmp_path / ".truestar" / "repro" / "cpu_norm_0" / "repro.py"
    assert repro.is_file() and not (repro.parent / "op_repro.py").exists()
    assert "[DIVERGENT] cpu" in p.stdout and "TS015" not in p.stdout     # the norm itself is well conditioned


@needs_cuda
def test_check_on_cuda_too(tmp_path):
    p = run(tmp_path, "check", ex("check_model.py"), "--backends", "cpu,cuda", "--no-repro")
    assert p.returncode == 1, p.stdout + p.stderr
    assert p.stdout.count("first divergent module: norm#0 (OnePassNorm)") == 2


@needs_cuda
def test_fault_demo_blames_the_cuda_only_layer(tmp_path):
    pytest.importorskip("torchvision")
    p = run(tmp_path, "check", ex("fault_demo.py"), "--backends", "cpu,cuda", "--no-repro")
    assert p.returncode == 1, p.stdout + p.stderr
    gpu = "rocm" if getattr(torch.version, "hip", None) else "cuda"   # backends.py names the platform
    assert "[OK] cpu" in p.stdout and f"[DIVERGENT] {gpu}" in p.stdout, p.stdout
    assert "layer3.1.bn2.1" in p.stdout


@_TORCH_ARM64
def test_backward_check_finds_what_the_forward_check_cannot(tmp_path):
    fwd = run(tmp_path, "check", ex("backward_model.py"), "--backends", "cpu", "--no-repro")
    assert fwd.returncode == 0, fwd.stdout + fwd.stderr
    p = run(tmp_path, "check", ex("backward_model.py"), "--backward", "--backends", "cpu")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "TS180 first divergent backward: module act#0 (ScaledTanh)" in p.stdout
    assert "so the backward itself is wrong" in p.stdout
    assert (tmp_path / ".truestar" / "repro" / "cpu_act_0_backward" / "grad_repro.py").is_file()


def test_record_then_diff(tmp_path):
    p = run(tmp_path, "record", ex("record_diff_model.py"), "-o", "before.tsrec",
            "--backend", "cpu", "--ops", "all")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "before.tsrec").is_file()
    same = run(tmp_path, "diff", "before.tsrec", "--replay")
    assert same.returncode == 0, same.stdout + same.stderr
    assert "Verdict: IDENTICAL" in same.stdout
    moved = run(tmp_path, "diff", "before.tsrec", "--replay",
                env={"TRUESTAR_EXAMPLE_UPGRADE": "1"})
    assert moved.returncode == 1, moved.stdout + moved.stderr
    assert "Verdict: DIVERGENT" in moved.stdout
    assert "First module whose own result changed: norm#0 (Norm)" in moved.stdout


def test_splice_finds_the_broken_rsqrt_layer_and_the_repro_reproduces(tmp_path):
    p = run(tmp_path, "record", ex("splice_model.py"), "-o", "good.tsrec", "--backend", "cpu")
    assert p.returncode == 0, p.stdout + p.stderr
    same = run(tmp_path, "splice", "good.tsrec", "--backend", "cpu")
    assert same.returncode == 0 and "Verdict: MATCH" in same.stdout, same.stdout + same.stderr
    bad_build = {"PYTHONPATH": SRC + os.pathsep + ex("splice_bad_build")}
    bad = run(tmp_path, "splice", "good.tsrec", "--backend", "cpu", "--format", "agent",
              env=bad_build)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    doc = json.loads(bad.stdout)
    assert doc["first_culprit"]["layer"] == "layers.13" and doc["codes"] == ["TS2110"]
    assert doc["replays"] <= 9 and doc["expected_replays_one_culprit"] == 9
    assert doc["blamed_op"]["op"] == "aten.rsqrt.default"
    script = doc["op_repro"]["path"]
    assert run(tmp_path, script, module=False, env=bad_build).returncode == 1
    assert run(tmp_path, script, module=False).returncode == 0


def test_invariance_names_the_batch_dependent_module(tmp_path):
    p = run(tmp_path, "invariance", ex("invariance_model.py"), "--backends", "cpu")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "first batch dependent module: norm#0 (Standardize)" in p.stdout
    assert "op: aten.mean.dim in norm#0" in p.stdout and "[TS052]" in p.stdout


def test_port_names_the_module_and_the_constant(tmp_path):
    p = run(tmp_path, "port", ex("port_reference.py"), ex("port_candidate.py"))
    assert p.returncode == 1, p.stdout + p.stderr
    assert "DIVERGENT: candidate blocks.0.norm (Norm)" in p.stdout
    assert "constant 1e-06 instead of 1e-05" in p.stdout


def test_kernel_names_the_shape_a_single_allclose_misses(tmp_path):
    p = run(tmp_path, "kernel", ex("kernel_reference.py"), ex("kernel_candidate.py"),
            "--device", "cpu")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "[TS200] wrong result beyond the derived tolerance on d1=1025 (was 1024)" in p.stdout
    assert "right on its own inputs" in p.stdout


def test_export_then_run(tmp_path):
    p = run(tmp_path, "export", ex("export_model.py"), "-o", "small_cnn.tstar")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "check second_batch: shapes [[7, 3, 16, 16]]" in p.stdout
    mk = run(tmp_path, ex("export_model.py"), "inputs.safetensors", module=False)
    assert mk.returncode == 0, mk.stderr
    r = run(tmp_path, "run", "small_cnn.tstar", "inputs.safetensors", "-o", "outputs.safetensors")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "output 0: float32[3, 10]" in r.stdout
    # The artifact's output matches the model it came from, without its code.
    sys.path.insert(0, EXAMPLES)
    try:
        import export_model
    finally:
        sys.path.remove(EXAMPLES)
    from truestar.interop.safeload import load_structured
    outs = load_structured(str(tmp_path / "outputs.safetensors"))
    out = outs[0] if isinstance(outs, (list, tuple)) else outs
    with torch.no_grad():
        want = export_model.get_model()(load_structured(str(tmp_path / "inputs.safetensors")))
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)
    info = run(tmp_path, "run", "small_cnn.tstar", "--info")
    assert info.returncode == 0 and "B in [1, inf]" in info.stdout  # unbounded since 2026-11-24


def test_native_function(tmp_path):
    p = run(tmp_path, ex("native_function.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "rnn(x: f32[B, T, 16]" in p.stdout
    assert "shape bug caught at decoration: shape mismatch in matmul" in p.stdout


def _worst(stdout: str) -> float:
    return float(re.search(r"worst relative difference to PyTorch ([0-9.e+-]+)", stdout).group(1))


def test_nn_mlp_trains_like_pytorch(tmp_path):
    p = run(tmp_path, ex("nn_mlp.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _worst(p.stdout) < 1e-9, p.stdout


def test_nn_cnn_trains_like_pytorch_with_batch_norm_state(tmp_path):
    p = run(tmp_path, ex("nn_cnn.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _worst(p.stdout) < 1e-9, p.stdout
    assert float(re.search(r"running variance ([0-9.e+-]+)", p.stdout).group(1)) < 1e-9


def test_nn_gpt_trains_like_pytorch_and_decodes_with_one_compile(tmp_path):
    p = run(tmp_path, ex("nn_gpt.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _worst(p.stdout) < 1e-9, p.stdout
    assert "1 compile for prompt and 15 decode steps; equals full recomputation: True" in p.stdout


def test_custom_op_on_cpu(tmp_path):
    p = run(tmp_path, ex("custom_op.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "torch.library.opcheck: passed" in p.stdout


@needs_cuda
def test_custom_op_on_cuda(tmp_path):
    p = run(tmp_path, ex("custom_op.py"), "cuda", module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "torch.library.opcheck: passed" in p.stdout


@needs_cuda
def test_fix_demo_finds_and_verifies_a_remedy(tmp_path):
    p = run(tmp_path, "fix", ex("fix_demo.py"), "--backends", "cuda", "--format", "agent")
    import json

    doc = json.loads(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr
    text = json.dumps(doc)
    assert "aten.addmm" in text and "mm_add" in text, text[:2000]


def test_llama_kv_decode_runs(tmp_path):
    """The native decoder's 16 cached steps give the torch.nn model's tokens, logits within 1e-12
    of its float64 full recomputation, with no compile during the calls (docs/MODEL_ZOO.md)."""
    p = run(tmp_path, ex("llama_kv_decode.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    m = re.search(r"tokens equal: (\w+), logits max relative error ([0-9.e+-]+), compiles during the 16 calls: (\d+)",
                  p.stdout)
    assert m, p.stdout
    assert m.group(1) == "True" and float(m.group(2)) < 1e-12 and m.group(3) == "0", p.stdout


def test_rlpair_refuses_the_removed_rl_kernels(tmp_path):
    """--kernels rl ran the pair inside PyTorch (rl_mode, removed in 0.3): refused, naming the native path."""
    p = run(tmp_path, "rlpair", ex("rl_kernels_pair.py"), "--device", "cpu", "--kernels", "rl", "--strict")
    assert p.returncode != 0, p.stdout + p.stderr
    assert "policy_invariant=True" in p.stdout + p.stderr, p.stdout + p.stderr


@needs_cuda
def test_rlpair_names_the_gap_on_pytorch_kernels(tmp_path):
    p = run(tmp_path, "rlpair", ex("rl_kernels_pair.py"), "--device", "cuda", "--strict")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "bitwise no" in p.stdout


def test_llama_paged_decode_runs(tmp_path):
    p = run(tmp_path, ex("llama_paged_decode.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "tokens equal: True, logits bitwise equal: True" in p.stdout, p.stdout


def test_range_example_finds_the_residual_overflow_and_rescales(tmp_path):
    p = run(tmp_path, "range", ex("range_model.py"), "--target", "fp16")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "status: REMEDIED" in p.stdout
    assert "TS301 add %add_9 in blocks.9 (Block) overflows" in p.stdout
    assert "range_model.py:33" in p.stdout
    assert "chosen: rescale" in p.stdout


def test_roundmodel_example_writes_a_verified_rounding_model(tmp_path):
    p = run(tmp_path, "roundmodel", ex("roundmodel_mlp.py"), "-o", "mlp.rounding.json")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "independent evaluation equals the compiled CPU bits on the inputs: 12 output elements" in p.stdout
    for f in ("mlp.rounding.json", "mlp.weights.json", "mlp.inputs.json"):
        assert (tmp_path / f).is_file()
    e = os.path.join(SRC, "truestar", "roundmodel", "evaluate.py")
    q = run(tmp_path, "-I", e, "mlp.rounding.json", "mlp.weights.json", "mlp.inputs.json", module=False)
    assert q.returncode == 0, q.stderr
    assert '"imported": []' in q.stdout
def test_bounds_example_exports_certifies_and_proves(tmp_path):
    # fails on c2971d7e: no `truestar bounds` command and no `range --declare`
    p = run(tmp_path, "bounds", "export", ex("bounds_mlp.py"), "-o", "m.rounding.json")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "3 steps, emulation exact" in p.stdout and "32 of 32 elements bit equal" in p.stdout
    p = run(tmp_path, "bounds", "certify", ex("bounds_mlp.py"), "--samples", "32")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "exact certifies, generic does not" in p.stdout
    p = run(tmp_path, "range", ex("bounds_mlp.py"), "--target", "fp16", "--declare", ex("bounds_mlp.ranges.json"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "fp16: proved: all 5 float values" in p.stdout


@needs_cuda
def test_precision_example_keeps_the_planted_norm_in_float32(tmp_path):
    p = run(tmp_path, "compile", ex("precision_model.py"), "--max-flips", "1%", "--plan", "plan.json")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "plan (met)" in p.stdout and "[TS660]" in p.stdout
    assert "norm (OnePassNorm): fp32" in p.stdout
    assert "precision_loss at norm (OnePassNorm), aten.sub.Tensor, precision_model.py:22" in p.stdout
    assert (tmp_path / "plan.json").exists()


def test_device_softplus_on_the_simulated_ane(tmp_path):
    p = run(tmp_path, "check", ex("device_softplus.py"), "--backends", "cpu,sim:ieee-f16,sim:ane")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "[OK] cpu" in p.stdout and "[OK] sim:ieee-f16" in p.stdout
    assert "[DIVERGENT] sim:ane" in p.stdout
    assert "first divergent module: act#0 (Act)" in p.stdout
    assert "first divergent op: aten.softplus.default" in p.stdout
    repro = tmp_path / ".truestar" / "repro" / "sim_ane_act_0"
    assert run(tmp_path, str(repro / "repro.py"), module=False).returncode == 1  # the simulation
    assert run(tmp_path, str(repro / "repro.py"), "cpu", module=False).returncode == 0  # control
    assert run(tmp_path, str(repro / "op_repro.py"), module=False).returncode == 1


def test_size_cliff_sweep(tmp_path):
    p = run(tmp_path, "check", ex("size_cliff.py"), "--backends",
            "cpu,sim:ieee-f16,sim:openvino-gpu-f16", "--sweep", "n:512..8192")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "[OK] cpu: clean at every size" in p.stdout
    assert "[OK] sim:ieee-f16: clean at every size" in p.stdout
    assert "sim:openvino-gpu-f16: clean up to n=2058; SUSPECT from n=2059" in p.stdout
    assert "op aten.bmm.default" in p.stdout


def test_probe_specials_cli(tmp_path):
    p = run(tmp_path, "probe", "--specials", "--backends", "cpu,sim:ane", "--format", "agent")
    import json

    doc = json.loads(p.stdout)
    assert p.returncode == 1 and doc["status"] == "divergent" and "TS523" in doc["codes"]
    ane = [r for r in doc["probe"]["rows"] if r["backend"] == "sim:ane" and r["case"] == "add_nan"]
    assert ane and ane[0]["got"] == "inf"


def test_parallel_layout_is_clean_and_names_an_injected_missing_sync(tmp_path):
    p = run(tmp_path, "parallel", ex("parallel_model.py"), "--layout", "tp=2,dp=2,ga=2,sp=1")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "overall: OK" in p.stdout
    p = run(tmp_path, "parallel", ex("parallel_model.py"), "--layout", "tp=2,dp=2,ga=2,sp=1",
            "--inject", "missing_tp_sync")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "TS684 [blocks.0.norm1]" in p.stdout and "their sum over tp equals the single device gradient" in p.stdout


def test_spike_demo_replay_says_numerics(tmp_path):
    p = run(tmp_path, ex("spike_demo.py"), "run", module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "step 45:" in p.stdout and "TS691" in p.stdout
    p = run(tmp_path, "replay", "run", "--step", "45")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "verdict: NUMERICS [TS692] the spike vanishes in float64" in p.stdout and "first split norm" in p.stdout


@pytest.mark.slow
@needs_cuda
def test_llama_kvquant_decode_runs(tmp_path):
    p = run(tmp_path, ex("llama_kvquant_decode.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    fp8 = torch.cuda.get_device_capability() >= (8, 9)
    if not fp8:     # the float8 E4M3 cache needs sm_89 (an A10G is sm_86): refused, never run as another format
        assert "fp8: refused on this GPU" in p.stdout and "TS1890" in p.stdout, p.stdout
    for fmt in ("int8", "fp8") if fp8 else ("int8",):
        line = next(l for l in p.stdout.splitlines() if l.startswith(fmt + ":"))
        assert "fallbacks 0" in line
        assert int(line.split("%")[0].split()[-1]) >= 90      # greedy tokens equal to float32


@pytest.mark.slow
def test_quickstart_trains_verified_and_serves(tmp_path):
    pytest.importorskip("numba")
    p = run(tmp_path, ex("quickstart.py"), env={"CUDA_VISIBLE_DEVICES": "-1"}, module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "train: step program verified against float64 on its first call: True" in p.stdout
    assert "serve: step program verified against float64: True; the same request again gives the same bits: True" \
        in p.stdout
    assert "export: verified .tstar written" in p.stdout and "at batch 5: True" in p.stdout
    assert p.stdout.rstrip().endswith("OK")


def test_exact_dp_train_same_bits_at_every_world_size(tmp_path):
    p = run(tmp_path, ex("exact_dp_train.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "same bits at every world size" in p.stdout
    hashes = {line.split()[-1] for line in p.stdout.splitlines() if line.startswith("W=")}
    assert len(hashes) == 1


def test_compiled_native_runs_verified_on_cpu(tmp_path):
    pytest.importorskip("numba")
    p = run(tmp_path, ex("compiled_native.py"), env={"CUDA_VISIBLE_DEVICES": "-1"}, module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "mlp(x: f32[B, 16], w1: f32[16, 64], w2: f32[64, 4]) -> f32[B, 4]" in p.stdout
    assert "compiled programs: 1; verified against float64 on its first call: True" in p.stdout


def test_rng_keyed_same_bits_on_reference_and_compiled_cpu(tmp_path):
    pytest.importorskip("numba")
    p = run(tmp_path, ex("rng_keyed.py"), env={"CUDA_VISIBLE_DEVICES": "-1"}, module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "random sites: noisy/dropout#0, noisy/randn#0" in p.stdout
    assert "keep the same elements and draw the same noise bits: True" in p.stdout
    assert "eager randn with key_for(0) gives the same noise bits: True" in p.stdout


def test_referee_names_the_one_ulp_cheat(tmp_path):
    p = run(tmp_path, ex("referee_dispute.py"), env={"CUDA_VISIBLE_DEVICES": "-1"}, module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "cheat passes allclose: True" in p.stdout
    assert "referee: op 2 (mul) disputed" in p.stdout and "wrong: claimer" in p.stdout


def test_changepack_verdicts_and_cli(tmp_path):
    p = run(tmp_path, ex("changepack_upgrade.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "same stack: IDENTICAL; reordered sum: BOUNDED; kernel off by 1e-5: REVALIDATE" in p.stdout
    ok = run(tmp_path, "-m", "truestar.changepack", "compare", "before.json", "after_reorder.json",
             "--key", "key.txt", module=False)
    assert ok.returncode == 0 and "**Verdict: BOUNDED**" in ok.stdout, ok.stdout + ok.stderr
    bad = run(tmp_path, "-m", "truestar.changepack", "compare", "before.json", "after_bad.json",
              "--key", "key.txt", module=False)
    assert bad.returncode == 1 and "**Verdict: REVALIDATE**" in bad.stdout, bad.stdout + bad.stderr


def test_train_replay_rewinds_replays_and_diffs_a_branch(tmp_path):
    p = run(tmp_path, ex("train_replay.py"), module=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "state hash equals the recorded one: True" in p.stdout
    assert "replay: 16 of 16 recorded steps, every one reproduced its recorded bits" in p.stdout
    assert "diff: first divergent step 8 (of 16 common)" in p.stdout and "inputs that differ: lr" in p.stdout


def test_evalcert_certificate_on_cpu_reproduces(tmp_path):
    pytest.importorskip("numba")
    cpu = {"CUDA_VISIBLE_DEVICES": "-1"}
    p = run(tmp_path, "evalcert", "run", ex("evalcert_mlp.py"), "-o", "cert.json", "--device", "cpu",
            "--batch-sizes", "1,3,8", env=cpu)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "WRITTEN cert.json: 40 examples, mode cpu_deterministic" in p.stdout
    assert "batch sizes [1, 3, 8]: same bits" in p.stdout and "argmax equal 40 of 40" in p.stdout
    c = run(tmp_path, "evalcert", "check", "cert.json", ex("evalcert_mlp.py"), "--device", "cpu", env=cpu)
    assert c.returncode == 0 and "REPRODUCED bit for bit" in c.stdout, c.stdout + c.stderr
