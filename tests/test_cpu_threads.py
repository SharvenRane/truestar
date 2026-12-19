"""Compiled CPU programs called from several threads at once, on every numba threading layer
(kernel/cpu_threads.py, TS1835, review R21-H5).

numba's workqueue layer aborts the process (SIGABRT) when two threads launch parallel kernels at
the same time, and numba falls back to it when neither TBB nor OpenMP loads. Fail before (release
head b30ce044): the concurrent calls below, forced onto workqueue, killed the worker process
(rc -6). After: Truestar asks numba for a thread safe layer, and on workqueue serializes the
launches with one process wide lock, with the same bits on every layer.

Each case runs in its own process, since numba picks its layer once per process."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

pytest.importorskip("numba")

WORKER = r'''
import hashlib, json, sys, threading, warnings
import torch
from truestar import ir
from truestar.compiler import compile_program

warnings.simplefilter("always")
caught = []
_show = warnings.showwarning
warnings.showwarning = lambda m, c, *a, **k: caught.append(str(m))

class Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(24, 32)
        self.b = torch.nn.Linear(32, 16)
    def forward(self, x):
        h = torch.nn.functional.gelu(self.a(x))
        return torch.softmax(self.b(h), dim=-1), h.sum(-1)

class Attn(torch.nn.Module):
    def forward(self, q):
        s = torch.softmax(q @ q.transpose(-1, -2) * 0.25, dim=-1)
        return s @ q

class Conv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(3, 8, 3, padding=1)
    def forward(self, x):
        return torch.nn.functional.max_pool2d(torch.relu(self.c(x)), 2)

class Gather(torch.nn.Module):
    def forward(self, x, i):
        g = torch.gather(x, 1, i)
        return g, torch.argmax(x, dim=1), x.index_select(0, i[:, 0])

def build():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    cases = []
    for name, m, xs in [
            ("mlp", Mlp().eval(), (torch.randn(7, 24, generator=g),)),
            ("attn", Attn(), (torch.randn(2, 9, 16, generator=g),)),
            ("conv", Conv().eval(), (torch.randn(2, 3, 10, 10, generator=g),)),
            ("gather", Gather(), (torch.randn(6, 11, generator=g), torch.randint(0, 6, (6, 4), generator=g)))]:
        prog = ir.import_module(m, xs)
        cp = compile_program(prog, "cpu", "float32")
        cases.append((name, cp, list(xs)))
    return cases

def digest(outs):
    h = hashlib.sha256()
    for t in outs:
        t = t.detach().contiguous()
        h.update(str(t.dtype).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]

def layer():
    try:
        from truestar.kernel import cpu_threads
        return cpu_threads.state()
    except ImportError:          # a checkout without kernel/cpu_threads.py (fail before)
        import numba
        return {"layer": numba.threading_layer(), "chosen": None, "serial": None}

mode = sys.argv[1]
if sys.argv[-1] == "lock":        # cpu_threads.LAUNCH_LOCK forced on, before the first compiled call
    from truestar.kernel import cpu_threads as _ct
    _ct.LAUNCH_LOCK = True
cases = build()
want = {}
for name, cp, xs in cases:
    for _ in range(3):            # verified first call, then the tape is made and replayed
        want[name] = digest(cp(xs))
res = {"digests": want}
if mode == "concurrent":
    nthreads, rounds = int(sys.argv[2]), int(sys.argv[3])
    bad, errs = [], []
    start = threading.Barrier(nthreads)
    def work(k):
        try:
            start.wait(60)
            for r in range(rounds):
                name, cp, xs = cases[(k + r) % len(cases)]
                if digest(cp(xs)) != want[name]:
                    bad.append((k, r, name))
        except BaseException as e:    # noqa: BLE001
            errs.append(repr(e))
    ts = [threading.Thread(target=work, args=(k,)) for k in range(nthreads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(600)
    res.update(bad=bad[:5], errs=errs[:3])
res["state"] = layer()
res["ts1835"] = sum("[TS1835]" in w for w in caught)
print("RESULT " + json.dumps(res))
'''


def _loads(layer: str) -> bool:
    mod = {"workqueue": "workqueue", "omp": "omppool", "tbb": "tbbpool"}[layer]
    code = ("import sys\nfrom numba.np.ufunc import parallel as P\n"
            + ("P._check_tbb_version_compatible()\n" if layer == "tbb" else "")
            + f"import numba.np.ufunc.{mod}\n")
    return subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def _run(tmp_path, args, layer=None, extra=None, timeout=900):
    script = tmp_path / "cpu_threads_worker.py"
    script.write_text(WORKER)
    env = {k: v for k, v in os.environ.items()
           if k not in ("NUMBA_THREADING_LAYER", "NUMBA_THREADING_LAYER_PRIORITY")}
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    env["NUMBA_NUM_THREADS"] = env.get("NUMBA_NUM_THREADS") or "4"
    if layer is not None:
        env["NUMBA_THREADING_LAYER"] = layer
    env.update(extra or {})
    r = subprocess.run([sys.executable, str(script), *args], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=timeout)
    out = r.stdout + r.stderr
    assert r.returncode == 0, f"layer={layer} rc={r.returncode}\n{out[-2500:]}"
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, out[-2500:]
    return json.loads(line[-1][len("RESULT "):])


LAYERS = ["workqueue", "omp", "tbb"]


@pytest.mark.parametrize("layer", LAYERS)
def test_concurrent_calls_survive_the_layer_and_keep_the_bits(tmp_path, layer):
    """Six threads call four compiled CPU programs (contractions, attention, a convolution with
    pooling, gathers) 24 times each, all started together. Fail before on workqueue: rc -6
    (SIGABRT). After: rc 0 and every call has the bits of the same program called alone."""
    if not _loads(layer):
        pytest.skip(f"numba's {layer} threading layer does not load here")
    res = _run(tmp_path, ["concurrent", "6", "24"], layer=layer)
    assert not res["errs"], res["errs"]
    assert not res["bad"], res["bad"]
    st = res["state"]
    assert st["layer"] == layer
    # the lock is taken on workqueue only, and the note says so exactly once
    assert st["serial"] is (layer == "workqueue")
    assert res["ts1835"] == (1 if layer == "workqueue" else 0)


def test_bits_are_the_same_on_every_layer(tmp_path):
    """The output bytes of the same programs and inputs under each layer that loads here (and the
    default choice) are equal: the layer decides which thread runs a parallel iteration, never the
    order of a sum."""
    got = {}
    for layer in [None] + LAYERS:
        if layer is not None and not _loads(layer):
            continue
        got[layer or "default"] = _run(tmp_path, ["bits"], layer=layer)["digests"]
    assert len(got) >= 2, got
    first = next(iter(got.values()))
    for k, v in got.items():
        assert v == first, (k, v, first)


def test_the_default_choice_is_a_thread_safe_layer(tmp_path):
    """With NUMBA_THREADING_LAYER unset, Truestar asks numba for its thread safe layer (TBB, then
    OpenMP) and takes no lock; only where neither loads does it fall back to workqueue plus the lock."""
    res = _run(tmp_path, ["bits"])
    st = res["state"]
    if _loads("tbb") or _loads("omp"):
        assert st["chosen"] == "threadsafe" and st["layer"] in ("tbb", "omp") and st["serial"] is False
        assert res["ts1835"] == 0
    else:
        assert st["layer"] == "workqueue" and st["serial"] is True and res["ts1835"] == 1


def test_the_lock_can_be_forced_on_a_thread_safe_layer(tmp_path):
    """cpu_threads.LAUNCH_LOCK = True serializes on any layer (same bits, no note); the flag is how
    the lock's cost is measured on a machine with OpenMP or TBB."""
    if not (_loads("omp") or _loads("tbb")):
        pytest.skip("no thread safe layer loads here")
    res = _run(tmp_path, ["concurrent", "4", "8", "lock"])
    assert not res["errs"] and not res["bad"]
    assert res["state"]["serial"] is True and res["ts1835"] == 0


def test_the_note_is_a_documented_info_code():
    from truestar import codes
    from truestar.kernel.cpu_threads import CpuThreadingNote
    assert codes.severity("TS1835") == "info" and codes.slug("TS1835") == "cpu_launches_serialized"
    assert issubclass(CpuThreadingNote, UserWarning)


NODES = ["tests/test_cpu_tape.py::test_concurrent_calls_keep_the_bits",
         "tests/test_reference_threads.py::test_first_call_checks_of_several_steps_at_once_in_one_process[2]"]


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("node", NODES)
def test_the_threaded_suite_tests_pass_on_the_layer(node, layer):
    """The two suite tests that aborted on AWS (reports/aws_cpu_suite_cf6ce4b1 chunk_06, chunk_30), run
    in a fresh process with the layer forced. Fail before on workqueue: rc -6 (SIGABRT)."""
    if not _loads(layer):
        pytest.skip(f"numba's {layer} threading layer does not load here")
    env = dict(os.environ)
    env.update(PYTHONPATH=os.path.join(ROOT, "src") + os.pathsep + HERE, NUMBA_THREADING_LAYER=layer)
    env["NUMBA_NUM_THREADS"] = env.get("NUMBA_NUM_THREADS") or "4"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:xdist", "-p", "no:cacheprovider",
                        "-p", "no:randomly", node], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, f"layer={layer} rc={r.returncode}\n{(r.stdout + r.stderr)[-2500:]}"
