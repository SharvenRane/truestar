"""The dry run warms the native index_copy kernels (compiler/gather_native.prefetch_index_copy, and
compiler/index_copy_strided.prefetch for the one launch write whose verdict goes to the call's flag arena).

A decode step's KV cache write runs two fixed Truestar Triton kernels (gather_native). Their host C
launchers took a 0.3 s compile on the calling thread at the step's first launch (decode cold first
result, L40S, 2026-12-06). The dry run now compiles and builds them in the prefetch threads; the step
waits for that and builds nothing itself, and the cache gets the same entries."""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r'''
import json, threading
import torch, torch.nn as nn
from triton.runtime import build
from truestar import ir
from truestar.compiler import compile_program, gather_native, index_copy_strided


class Step(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = nn.Linear(64, 64, bias=False)

    def forward(self, x, pos, kc):
        return kc.index_copy(2, pos, self.k(x).view(2, 1, 1, 64).transpose(1, 2))


inside = [False]
main_builds = []
orig_build = build._build          # the host C compile itself (a cache miss of compile_module_from_src)
def counted(name, *a, **k):
    if inside[0] and threading.current_thread() is threading.main_thread():
        main_builds.append(name)
    return orig_build(name, *a, **k)
build._build = counted
orig_rows = gather_native.index_copy_rows
def rows(*a, **k):
    inside[0] = True
    try:
        return orig_rows(*a, **k)
    finally:
        inside[0] = False
gather_native.index_copy_rows = rows
orig_srows = index_copy_strided.index_copy_rows
def srows(*a, **k):      # the one launch path a call's flag arena takes (runtime._flag_slot)
    inside[0] = True
    try:
        return orig_srows(*a, **k)
    finally:
        inside[0] = False
index_copy_strided.index_copy_rows = srows

torch.manual_seed(0)
g = torch.Generator().manual_seed(1)
ins = (torch.randn(2, 1, 64, generator=g), torch.tensor([5]), torch.randn(2, 1, 16, 64, generator=g))
m = Step().eval()
want = m(*ins)
cp = compile_program(ir.import_module(m, ins, name="kv"), "cuda", "float32")
xs = [t.cuda() for t in ins]
out = cp(xs, update={2: 0})
out = out[0] if isinstance(out, (list, tuple)) else out
print(json.dumps({"main_builds": main_builds, "equal": bool(torch.allclose(out.cpu(), want, rtol=1e-5, atol=1e-6)),
                  "native": bool(gather_native._K.get("ic") or index_copy_strided._K.get("k"))}))
'''


def _has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA")
def test_the_index_copy_step_builds_no_launcher_on_the_calling_thread(tmp_path):
    env = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / "c"), PYTHONPATH=os.path.join(ROOT, "src"))
    env.pop("TRITON_CACHE_DIR", None)
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["native"] and got["equal"], got
    assert got["main_builds"] == [], got
