"""kernel.clear_memory_cache gives back the generated kernel modules: kernel/compiler._load_module put
each one in sys.modules and nothing took it out, so every module loaded in a process (with its compiled
kernels) stayed reachable after the cache that used it was cleared. A pytest worker of the A10G suite
grew to about 14 GB of host memory; in a third of the GPU tests on the L40S the count of truestar
modules in sys.modules went from 514 to 1633 while the kernel cache was cleared several times, and
clearing it at the end gave back nothing (2026-12-09, DONE_06_L7_A2.md). Now clearing drops them, they
are collected, and the next compile loads them again with the same bits."""

import gc
import sys
import weakref

import pytest
import torch
import torch.nn as nn

from truestar import ir
from truestar import kernel as K
from truestar.compiler import compile_program

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(16, 32), nn.Linear(32, 8)

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


def _bits(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize("dev", DEVICES)
def test_clearing_the_kernel_cache_releases_the_generated_modules(dev, monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(4, 16)
    prog = ir.import_module(_Net().eval(), (x,), name="releasenet")
    K.clear_memory_cache()
    before = {n for n in sys.modules if n.startswith("truestar_kernel_")}
    cp = compile_program(prog, dev, "float32")
    want = _bits(cp([x.to(dev)])[0])
    loaded = {n for n in sys.modules if n.startswith("truestar_kernel_")} - before
    assert loaded, "the program loaded no generated kernel module"
    refs = [weakref.ref(sys.modules[n]) for n in loaded]
    del cp
    K.clear_memory_cache()
    gc.collect()
    assert not loaded & set(sys.modules)
    assert all(r() is None for r in refs), "a cleared kernel module is still reachable"
    # the clear recorded the queued program image; images off, so the recompile loads the modules
    # again instead of mapping that image (compiler/image.py)
    monkeypatch.setenv("TRUESTAR_IMAGES", "0")
    cp = compile_program(prog, dev, "float32")
    assert _bits(cp([x.to(dev)])[0]) == want
    assert loaded <= set(sys.modules)
