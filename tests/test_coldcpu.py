"""A new user's first compiled CPU call (2026-12-06: 96 to 119 s on a fresh install, 17 to 37 s on every
later run of the quickstart): what numba compiles and what it keeps on disk.

* The shared kernels are one cfunc per dtype form (kernel/cpu_shared.py, contract_c0 .. c3): a float32
  program compiles the float32 form of contract alone, not all four.
* A generated kernel with row copies stays in numba's disk cache (it asked numba.get_num_threads,
  a ctypes call numba bakes in as a "dynamic global", so numba refused to cache it).
* The compile worker processes (kernel/cpu_procs.py) write numba's cache; the calling process loads
  from it and gets the same bits as compiling everything itself.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

numba = pytest.importorskip("numba")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_MLP = textwrap.dedent("""
    import hashlib, json, sys, time
    import torch
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor
    from truestar.kernel import cpu_procs as P, cpu_shared as S

    t0 = time.perf_counter()
    ex = CompiledExecutor("cpu", "float32")

    @truestar.native(executor=ex)
    def mlp(x: Tensor["B", 16], w1: Tensor[16, 64], w2: Tensor[64, 4]) -> Tensor["B", 4]:
        return ops.tanh(x @ w1) @ w2

    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(8, 16, generator=g), torch.randn(16, 64, generator=g),
                 torch.randn(64, 4, generator=g))
    y = mlp(x, w1, w2)
    print(json.dumps({"bits": hashlib.sha256(y.numpy().tobytes()).hexdigest(),
                      "verified": bool(ex.programs[0].verified),
                      "contract_forms": len(S._impl_contract.overloads),
                      "shared": sorted(S._REG), "jobs": P.jobs_sent[0], "kjobs": len(P._kernel_jobs),
                      "seconds": time.perf_counter() - t0}))
""")


def _run(tmp_path, workers, cache="c"):
    env = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / cache / "k"),
               NUMBA_CACHE_DIR=str(tmp_path / cache / "n"), TRUESTAR_CPU_COMPILE_WORKERS=str(workers))
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), env.get("PYTHONPATH", "")])
    probe = tmp_path / "mlp.py"
    probe.write_text(_MLP, encoding="utf-8")
    r = subprocess.run([sys.executable, str(probe)], env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_float32_program_compiles_one_contract_form(tmp_path):
    """Before: the shared cfunc held all four dtype forms, so a float32 program's first call compiled
    _impl_contract four times (and linked all four into the cfunc)."""
    got = _run(tmp_path, 0)
    assert got["verified"]
    assert got["contract_forms"] <= 2, got        # the float32 form (and contract32's own buffer form)
    assert "contract_c3" not in got["shared"] and "contract_c1" not in got["shared"], got


def test_compile_workers_give_the_same_bits(tmp_path):
    """The worker processes compile and the calling process loads from numba's cache: same output
    bits as compiling in the calling process, and a second process loads everything from disk."""
    alone = _run(tmp_path, 0, "alone")
    pooled = _run(tmp_path, 3, "pooled")
    again = _run(tmp_path, 3, "pooled")
    assert alone["bits"] == pooled["bits"] == again["bits"]
    assert pooled["verified"] and again["verified"]
    assert again["contract_forms"] == 0     # loaded from the cache: _impl_contract itself never compiled
    # a warm run compiles no kernel (the head start of cpu_shared.warm_start may still build a
    # matmul kernel this small program never called)
    assert pooled["jobs"] > 0 and again["kjobs"] == 0


def test_row_copy_kernel_is_disk_cacheable():
    """Before: the row copy loop asked numba.get_num_threads(), whose ctypes address numba bakes in
    as a dynamic global, so numba could not cache the kernel and every process compiled it again."""
    from truestar import ir
    from truestar.compiler import compile_program

    class Cat(torch.nn.Module):
        def forward(self, a, b):
            return torch.cat([a, b], dim=1)

    x = torch.randn(4, 3, 40)
    prog = ir.import_module(Cat(), (x, x.clone()), name="cat_rows")
    cp = compile_program(prog, "cpu", "float32")
    out = cp([x, x + 1])
    want = torch.cat([x, x + 1], dim=1)
    got = out[0] if isinstance(out, (list, tuple)) else out
    assert torch.equal(got, want)
    srcs = [st.ck for st in cp.plan.steps if getattr(st, "ck", None) is not None
            and getattr(getattr(st.ck, "art", None), "backend", None) == "numba"]
    rows = [ck for ck in srcs if "_rowcopy" in ck.art.source]
    assert rows, "no row copy kernel"
    for ck in rows:
        assert "numba.get_num_threads" not in ck.art.source
        kern = ck.art.module.kern
        assert kern.overloads, "not compiled"
        for cres in kern.overloads.values():
            assert not cres.library.has_dynamic_globals
