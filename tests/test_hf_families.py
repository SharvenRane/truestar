"""Every family of truestar.testing_hf.FAMILIES (the family registry) that the installed transformers
has: import, a CPU run checked against the float64 reference, and two runs with the same bits. A
family Truestar refuses (Family.refusal) is checked for that refusal; the measured gaps of
testing_hf (FALLBACK_GAPS_2026, CPU_COMPILE_GAPS_2026) are checked exactly.

Add a family with ``testing_hf.register_family(Family(...))``; it is picked up here with no change.
Run one: ``pytest tests/test_hf_families.py -k "[llama]"``.
"""

import copy
import os
import subprocess
import sys

import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import ir  # noqa: E402
from truestar import testing_hf  # noqa: E402
from truestar.ir.core import UnsupportedOpError  # noqa: E402
from truestar.moe import stable_topk  # noqa: E402
from truestar.testing_hf import Family, build_family, register_family  # noqa: E402

NAMES = sorted(testing_hf.registered_families())


def _rel(got, want):
    scale = want.abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


def _f64(xs):
    return tuple(x.double() if x.is_floating_point() else x for x in xs)


def _outs(r):
    return list(r) if isinstance(r, (list, tuple)) else [r]


def _fallback_ops(cp):
    reports = [p.report for p in cp.parts] if hasattr(cp, "parts") else [cp.report]   # a chain: each program
    return {op for r in reports for f in r.fallbacks for op in f["ops"]}


@pytest.mark.parametrize("name", NAMES)
def test_family_imports_matches_float64_and_repeats_bitwise_on_cpu(name):
    pytest.importorskip("numba")
    from truestar.compiler import FallbackNotAllowed, compile_program

    fam = testing_hf.FAMILIES[name]
    model, xs = build_family(name, batch=2, seed=0)
    m64 = copy.deepcopy(model).double()
    if fam.refusal is not None:     # refused by design: the code, every named op, nothing imported
        code, names = fam.refusal
        with pytest.raises(UnsupportedOpError) as info:
            ir.import_module(m64, _f64(xs))
        assert info.value.code == code, str(info.value)
        assert [n for n in names if n not in str(info.value)] == [], str(info.value)
        return
    prog = ir.import_module(m64, _f64(xs))     # a Program, or a ProgramChain (host decisions)

    # the imported program against the float64 PyTorch model (top k ties broken as the IR breaks them)
    with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():
        want = m64(*_f64(xs))
    ref = _outs(ir.run(prog, *_f64(xs)))
    assert len(ref) == len(want)
    for r, w in zip(ref, want):
        assert r.shape == w.shape and _rel(r, w) < 1e-10, (name, _rel(r, w))
    assert all(torch.equal(a, b) for a, b in zip(ref, _outs(ir.run(prog, *_f64(xs))))), name

    if name in testing_hf.CPU_COMPILE_GAPS_2026:   # never compiled in this process: see the capped test below
        return
    # the CPU float32 program: checked against float64 on its first call, same bits twice, and no
    # fallback but the measured gaps (refused by name with allow_fallback=False)
    cp = compile_program(prog, "cpu", "float32")
    first = [t.clone() for t in cp(list(xs))]
    second = cp(list(xs))
    gaps = set(testing_hf.FALLBACK_GAPS_2026.get(name, ()))
    assert _fallback_ops(cp) == gaps, sorted(_fallback_ops(cp))
    for a, b, w in zip(first, second, want):
        assert _rel(a.cpu(), w) < 1e-4, (name, _rel(a.cpu(), w))
        assert torch.equal(a, b), name
    if gaps:
        with pytest.raises(FallbackNotAllowed) as info:
            compile_program(prog, "cpu", "float32", allow_fallback=False)
        assert all(op in str(info.value) for op in gaps), str(info.value)


# The CPU float32 compile of a family in testing_hf.CPU_COMPILE_GAPS_2026 runs in a child process whose
# data segment is capped at 2 GB (the compile of every other family here stays under 0.6 GB), so the
# gap fails fast with a MemoryError instead of taking the box down. Strict: when the compiler fix
# lands the test passes, and the strict xfail fails until the gap is removed from the table.
_CAPPED_COMPILE = r"""
import copy, resource, sys
cap = int(sys.argv[2]) << 20
resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
import torch
from truestar import ir
from truestar.compiler import compile_program
from truestar.moe import stable_topk
from truestar.testing_hf import build_family
model, xs = build_family(sys.argv[1], batch=2, seed=0)
m64 = copy.deepcopy(model).double()
x64 = tuple(x.double() if x.is_floating_point() else x for x in xs)
prog = ir.import_module(m64, x64)
with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():
    want = m64(*x64)
try:
    cp = compile_program(prog, "cpu", "float32")
    first = [t.clone() for t in cp(list(xs))]
    second = cp(list(xs))
except MemoryError:
    print("MemoryError under the cap", flush=True)
    sys.exit(3)
reports = [p.report for p in cp.parts] if hasattr(cp, "parts") else [cp.report]
assert not any(r.fallbacks for r in reports), [f["ops"] for r in reports for f in r.fallbacks]
for a, b, w in zip(first, second, want):
    assert (a.double() - w).abs().max().item() / w.abs().max().item() < 1e-4
    assert torch.equal(a, b)
"""

COMPILE_GAPS = [pytest.param(n, marks=pytest.mark.xfail(strict=True, raises=MemoryError,
                                                        reason=testing_hf.CPU_COMPILE_GAPS_2026[n]))
                for n in NAMES if n in testing_hf.CPU_COMPILE_GAPS_2026]


@pytest.mark.parametrize("name", COMPILE_GAPS)
def test_family_cpu_compile_fits_in_2gb_and_repeats_bitwise(name):
    pytest.importorskip("numba")
    r = subprocess.run([sys.executable, "-c", _CAPPED_COMPILE, name, "2048"], capture_output=True, text=True,
                       timeout=900, env=os.environ.copy())
    if r.returncode == 3:
        raise MemoryError(f"{name}: the CPU float32 compile went past 2 GB ({r.stdout.strip()})")
    assert r.returncode == 0, r.stderr[-3000:]


def test_registry_refuses_a_name_twice_and_skips_a_missing_class(monkeypatch):
    monkeypatch.setattr(testing_hf, "FAMILIES", dict(testing_hf.FAMILIES))
    with pytest.raises(ValueError, match="registered already"):
        register_family(testing_hf.FAMILIES["llama"])
    register_family(Family("not_a_family", lambda: None, "NoSuchModelClass", lambda b, s: ()))
    register_family(Family("future_family", testing_hf.FAMILIES["llama"].config, "LlamaForCausalLM",
                           lambda b, s: (), min_version=(99, 0)))
    have = testing_hf.registered_families()
    assert "llama" in have and "not_a_family" not in have and "future_family" not in have
