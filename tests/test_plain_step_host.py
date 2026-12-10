"""Host work of a plain (no CUDA graph) compiled training step, counted, never timed.

A ``CompiledTrainStep(graph=False)`` issues every kernel of the step from Python on every call. The
work it does per call is counted here with a deterministic tracer: the number of Python function calls
and C function calls (``sys.setprofile`` events) of one steady state step, after its verified first call.
The counts depend only on the code path, not on the machine or its load, so they can gate a change in
CI where a timing could not.

The bits are checked too: a step taken on the lean path equals, bit for bit, the same step taken with
the bound launches switched off (every output and every carried value).
"""

from __future__ import annotations

import collections
import copy
import os
import sys

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.train.compiled import CompiledTrainStep

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _mlp(width=64, depth=3):
    torch.manual_seed(0)
    layers = [nn.Linear(32, width), nn.ReLU()]
    for _ in range(depth - 2):
        layers += [nn.Linear(width, width), nn.GELU()]
    layers += [nn.Linear(width, 10)]
    return nn.Sequential(*layers).eval()


def _step(model, opt, amp=None):
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    return T.build_train_step(prog, T.CrossEntropy(), opt, params=model,
                              amp=None if amp is None else T.AutocastPolicy(amp))


def _batch(n=16, seed=1, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 32, generator=g).to(device), torch.randint(0, 10, (n,), generator=g).to(device)


def _count_one_step(cs, x, y, lr):
    """(python calls, C calls, per function python counts) of one call of ``cs``."""
    py = collections.Counter()
    c = [0]

    def prof(frame, event, arg):
        if event == "call":
            co = frame.f_code
            py[(os.path.basename(co.co_filename), co.co_name)] += 1
        elif event == "c_call":
            c[0] += 1

    sys.setprofile(prof)
    try:
        cs(x, y, lr=lr)
    finally:
        sys.setprofile(None)
    return sum(py.values()), c[0], py


CASES = {
    "f32-adamw": (dict(width=64, depth=3), lambda: T.AdamW(1e-3, weight_decay=0.01), None),
    "bf16-adamw": (dict(width=64, depth=3), lambda: T.AdamW(1e-3, weight_decay=0.01), torch.bfloat16),
    "f32-sgd": (dict(width=64, depth=4), lambda: T.SGD(1e-2, momentum=0.9), None),
}


def _steady(case, warm=3):
    kw, opt, amp = CASES[case]
    cs = CompiledTrainStep(_step(_mlp(**kw), opt(), amp), "cuda")
    x, y = _batch()
    for _ in range(warm):
        cs(x, y, lr=1e-3)
    torch.cuda.synchronize()
    return cs, x, y


@gpu
@pytest.mark.parametrize("case", sorted(CASES))
def test_report_host_calls(case):
    """Prints the per step counts (run with -s); always passes. The gates are below."""
    cs, x, y = _steady(case)
    n_py, n_c, per = _count_one_step(cs, x, y, 1e-3)
    n_steps = len(cs.cp.plan._ops)
    kinds = collections.Counter(type(s).__name__ for s, *_ in cs.cp.plan._ops)
    print(f"\n[hostcount] {case}: steps {n_steps} {dict(kinds)} python calls {n_py} C calls {n_c} "
          f"python per step {n_py / max(1, n_steps):.1f}")
    for (f, fn), k in per.most_common(45):
        print(f"[hostcount]   {k:6d} {f}:{fn}")


def _bits(t):
    t = t.detach().cpu().contiguous()
    if t.dtype.is_floating_point:
        t = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
    return t.flatten().tolist()


def _run_steps(case, n=4):
    kw, opt, amp = CASES[case]
    cs = CompiledTrainStep(_step(_mlp(**kw), opt(), amp), "cuda")
    heads = []
    for k in range(n):
        x, y = _batch(seed=k)
        heads.append([_bits(t) for t in cs(x, y, lr=1e-3)])
    torch.cuda.synchronize()
    return cs, heads, {k: _bits(v) for k, v in cs.carried_state().items()}


@gpu
@pytest.mark.parametrize("case", sorted(CASES))
def test_plain_steps_keep_the_bits_of_the_unbound_launches(case):
    """Four plain steps on the bound launches give every loss, grad norm, flag and carried value bit
    for bit as the same steps with every launch through ``__call__``/``call_into`` and Triton's JIT."""
    from truestar.kernel import compiler as KC
    torch.backends.cuda.matmul.allow_tf32 = False
    _, on_heads, on_state = _run_steps(case)
    KC._LEAN[0] = False
    try:
        _, off_heads, off_state = _run_steps(case)
    finally:
        KC._LEAN[0] = True
    assert on_heads == off_heads
    assert on_state.keys() == off_state.keys()
    for k in on_state:
        assert on_state[k] == off_state[k], k


def _bound_steps(cp):
    """(in place kernel steps, of them the ones whose launches are bound, multi output kernel steps,
    of them the ones bound) after a steady state call."""
    from truestar.compiler.runtime import KernelStep, MultiKernelStep
    into = into_bound = multi = multi_bound = 0
    for st, frees, ip, ipd, dfirst in cp.plan._ops:
        if not isinstance(st, KernelStep):
            continue
        Ls = list(getattr(st.ck, "_fast", {}).values())
        if (ip.__class__ is tuple) or ip >= 0 or ipd >= 0:
            into += 1
            into_bound += any(getattr(L, "into", None) for L in Ls)
        elif isinstance(st, MultiKernelStep):
            multi += 1
            # a step that writes a weight copy over the old copy launches through its bound target
            # launch (kernel/compiler.py _bind_targets, kept in L.into), never through L.go
            multi_bound += any(getattr(L, "go", None) is not None
                               or any(callable(v) for v in (getattr(L, "into", None) or {}).values()) for L in Ls)
    return into, into_bound, multi, multi_bound


@gpu
@pytest.mark.parametrize("case", ["f32-adamw", "bf16-adamw"])
def test_in_place_and_multi_output_steps_launch_bound(case):
    """Every kernel step that writes over an input, and every fused update that writes several
    values, launches through a bound launch from its second verified call on: none of them
    re-derives its launch from the kernel's names, signature and verify key on every step."""
    cs, x, y = _steady(case)
    cs(x, y, lr=1e-3)
    into, into_bound, multi, multi_bound = _bound_steps(cs.cp)
    assert into > 0, "the case has no in place step"
    assert into_bound == into, (into_bound, into)
    assert multi_bound == multi, (multi_bound, multi)


# Python calls per plan step of one steady state plain training step (sys.setprofile "call" events),
# RTX 5070 Ti, triton 3.x, 2026-12-01: before the bound in place and multi output launches 32.9 to
# 37.5 (bf16 AdamW 1054 calls for 32 steps, f32 AdamW 975 for 26, f32 SGD 1081 for 31); after 15.3 to
# 18.7 (489, 485, 520). The bar sits between the two.
PY_CALLS_PER_STEP = 24


@gpu
@pytest.mark.parametrize("case", sorted(CASES))
def test_plain_step_python_calls_per_plan_step_stay_under_the_bar(case):
    cs, x, y = _steady(case)
    n_py, _, per = _count_one_step(cs, x, y, 1e-3)
    n_steps = len(cs.cp.plan._ops)
    assert n_py <= PY_CALLS_PER_STEP * n_steps, (n_py, n_steps, per.most_common(12))
    # the same step again costs the same: nothing is built per call that a later call reuses
    assert _count_one_step(cs, x, y, 1e-3)[0] == n_py


def _llama_step(small=True):
    """The bench Llama (scripts/bench_train_amp.py: two blocks, RMSNorm, GQA with rotary, SwiGLU, causal LM
    loss), bfloat16 autocast, AdamW, as the trainprof profile ran it; ``small`` the same graph at toy sizes."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "scripts"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import bench_train_amp as BA
    from truestar.compiler import runtime  # noqa: F401  (import order as the bench script)
    torch.manual_seed(0)      # make_case draws the weights and the example from the global generator
    model, ex, data, loss, _ = BA.make_case("llama", small=small)
    prog = ir.import_module(copy.deepcopy(model).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=1024)},))
    step = T.build_train_step(prog, loss, T.AdamW(1e-3, weight_decay=0.01), params=model,
                              amp=T.AutocastPolicy.cuda(torch.bfloat16))
    x, y = data(torch.Generator().manual_seed(1))
    return CompiledTrainStep(step, "cuda"), x.cuda(), y.cuda()


def _llama_steady(small=True, warm=3):
    cs, x, y = _llama_step(small)
    for _ in range(warm):
        cs(x, y, lr=1e-3)
    torch.cuda.synchronize()
    return cs, x, y


@gpu
@pytest.mark.parametrize("small", [True, False], ids=["llama-small", "llama-bench"])
def test_report_llama_host_calls(small):
    """Prints the per step counts of the bench Llama step (run with -s); always passes."""
    cs, x, y = _llama_steady(small)
    n_py, n_c, per = _count_one_step(cs, x, y, 1e-3)
    n_steps = len(cs.cp.plan._ops)
    kinds = collections.Counter(type(s).__name__ for s, *_ in cs.cp.plan._ops)
    print(f"\n[hostcount] llama small={small}: steps {n_steps} {dict(kinds)} python calls {n_py} C calls {n_c} "
          f"python per step {n_py / max(1, n_steps):.1f}")
    for (f, fn), k in per.most_common(45):
        print(f"[hostcount]   {k:6d} {f}:{fn}")


class _FakeRun:
    """Stands in for a Triton launcher with no scratch (a review finding tests); its class is named like the CUDA one."""

    global_scratch_size = 0
    profile_scratch_size = 0
    launch = launch_cooperative_grid = launch_pdl = arg_annotations = kernel_signature = None

    def __call__(self, gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata,
                 launch_enter_hook, launch_exit_hook, *args):
        pass


_FakeRun.__name__ = "CudaLauncher"


class _FakeKernel:
    def __init__(self, run):
        self.run = run


def _direct_with(monkeypatch, version, run):
    pytest.importorskip("triton")
    import triton
    from truestar.kernel import compiler as KC
    monkeypatch.setattr(triton, "__version__", version)
    monkeypatch.setattr(KC, "_DIRECT_OK", [])
    return KC._direct_launch(_FakeKernel(run))


def test_direct_launch_is_off_with_one_warning_on_another_triton_version(monkeypatch):
    """the direct C launch is recognized by the Triton version and the launcher's call, not by
    its class name alone: another version keeps Triton's launcher and warns once per process."""
    from truestar.kernel import compiler as KC
    with pytest.warns(KC.DirectLaunchOff, match="9.9.9"):
        assert _direct_with(monkeypatch, "9.9.9", _FakeRun()) is None
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # decided once: no second warning
        assert KC._direct_launch(_FakeKernel(_FakeRun())) is None


def test_direct_launch_is_off_when_the_launcher_call_differs(monkeypatch):
    from truestar.kernel import compiler as KC

    class Other(_FakeRun):
        def __call__(self, gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata,
                     launch_enter_hook, launch_exit_hook, scratch, *args):
            pass
    Other.__name__ = "CudaLauncher"
    with pytest.warns(KC.DirectLaunchOff, match="scratch"):
        assert _direct_with(monkeypatch, KC.DIRECT_LAUNCH_VERSIONS[0], Other()) is None


def test_direct_launch_is_on_for_the_version_it_was_written_for(monkeypatch):
    from truestar.kernel import compiler as KC
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _direct_with(monkeypatch, KC.DIRECT_LAUNCH_VERSIONS[0], _FakeRun())
    assert got is not None and len(got) == 5


def test_direct_launch_on_triton_3_8_unless_its_sanitizer_is_on(monkeypatch):
    """Triton 3.8.0's launcher issues the same C launch as 3.7.1's when it has no scratch and its
    sanitizer is off; with the sanitizer on (gsan_enabled) it adds an argument and a sync, so the
    lean path keeps Triton's launcher."""
    from truestar.kernel import compiler as KC
    assert "3.8.0" in KC.DIRECT_LAUNCH_VERSIONS
    got = _direct_with(monkeypatch, "3.8.0", _FakeRun())
    assert got is not None and len(got) == 5

    class Gsan(_FakeRun):
        gsan_enabled = True
    Gsan.__name__ = "CudaLauncher"
    assert _direct_with(monkeypatch, "3.8.0", Gsan()) is None


def test_direct_launch_on_triton_3_9_unless_its_sanitizer_is_on(monkeypatch):
    """Fails before (3.9.0 was not in DIRECT_LAUNCH_VERSIONS: every launch of the torch 2.15 stack
    took the launcher's call, a DirectLaunchOff warning and the L40S plain step over its bar): Triton
    3.9.0's launcher issues 3.8.0's C launch when it has no scratch and its sanitizer is off."""
    from truestar.kernel import compiler as KC
    assert "3.9.0" in KC.DIRECT_LAUNCH_VERSIONS
    got = _direct_with(monkeypatch, "3.9.0", _FakeRun())
    assert got is not None and len(got) == 5

    class Gsan(_FakeRun):
        gsan_enabled = True
    Gsan.__name__ = "CudaLauncher"
    assert _direct_with(monkeypatch, "3.9.0", Gsan()) is None


@gpu
def test_llama_plain_steps_keep_the_bits_of_the_unbound_launches():
    """The bench Llama (fused cross entropy head, attention, in place AdamW): four plain steps on the
    bound launches (and the fused cross entropy's lean launches) equal, bit for bit, the same steps
    with every launch through Triton's JIT call."""
    from truestar.kernel import compiler as KC
    from truestar.compiler import fused_ce

    def run():
        cs, x, y = _llama_step(True)
        heads = [[_bits(t) for t in cs(x, y, lr=1e-3)] for _ in range(4)]
        torch.cuda.synchronize()
        return heads, {k: _bits(v) for k, v in cs.carried_state().items()}
    on = run()
    assert fused_ce._SLOTS, "the fused cross entropy did not launch through the lean path"
    KC._LEAN[0] = False
    try:
        off = run()
    finally:
        KC._LEAN[0] = True
    assert on[0] == off[0]
    for k in on[1]:
        assert on[1][k] == off[1][k], k


# The bench Llama step (bf16 AdamW, 234 plan steps at toy sizes, 239 at the bench sizes): Python calls per
# plan step 18.7 on integ-next 6d00ce67 (4380 calls), 6.2 after (1456); bench sizes 4475 -> 1481.
LLAMA_PY_CALLS_PER_STEP = 10


@gpu
def test_llama_plain_step_python_calls_stay_under_the_bar():
    cs, x, y = _llama_steady(True)
    n_py, _, per = _count_one_step(cs, x, y, 1e-3)
    n_steps = len(cs.cp.plan._ops)
    assert n_py <= LLAMA_PY_CALLS_PER_STEP * n_steps, (n_py, n_steps, per.most_common(12))


AFTER_NATIVE = r'''
import json, os, sys
import torch
sys.path.insert(0, sys.argv[1])
import test_plain_step_host as H
from truestar.runtime import cuda, triton_launch as TL
drv = TL.install_driver()                     # what a torch free launch test leaves in its process
torch.zeros(1, device="cuda")
s = cuda.device(0).stream()
with TL.use_stream(s):
    inside = drv.get_current_stream(0) == s.handle
cs, x, y = H._steady("f32-adamw")
n_py, _, per = H._count_one_step(cs, x, y, 1e-3)
print(json.dumps({"inside": inside, "n_py": n_py, "steps": len(cs.cp.plan._ops),
                  "raw": drv.get_current_stream is torch._C._cuda_getCurrentRawStream,
                  "same": drv.get_current_stream(0) == torch.cuda.current_stream(0).cuda_stream,
                  "top": per.most_common(6)}))
'''


@gpu
def test_a_plain_step_after_a_torch_free_launch_stays_under_the_bar():
    """Fails before (A10G suite: the torch free driver a native launch test installed stayed active
    for the process, and its current stream answer added Python calls to every later launch, 702 for
    24 plan steps): once torch's CUDA is initialized and no use_stream block is open, the installed
    driver answers with torch's own raw stream getter, as Triton's driver does; inside a block it
    still answers the block's stream."""
    import json
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(here), "src"))
    r = subprocess.run([sys.executable, "-c", AFTER_NATIVE, here], capture_output=True, text=True, env=env,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["inside"] and got["raw"] and got["same"], got
    assert got["n_py"] <= PY_CALLS_PER_STEP * got["steps"], got
