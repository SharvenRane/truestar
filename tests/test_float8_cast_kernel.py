"""A model's cast to float8 E4M3 FN compiles to a kernel op (rnd_float8_e4m3fn, kernel/ir.py) on the
CPU and in Triton, not a float64 fallback: Kolibri 1.1's indexer on transformers 5.25 casts float32 to
float8 and back (testing_hf.FALLBACK_GAPS_2026). The rounding is the IR's cast rule (ir/reference.py:
nearest even, a finite value past 448 saturates to +-448, an infinity or NaN gives NaN), checked bit for
bit over a table of float32 edge values: every float8 value and midpoint with the float32 values next
to them, the subnormals, the saturation range, both zeros, infinities and NaN."""

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from truestar import ir


def _table() -> torch.Tensor:
    """float32 values, both signs: each float8 value and midpoint and the 3 float32 values on either
    side of it (ties both ways), the subnormal edge, 448 to 480, huge values, the float32 subnormals,
    infinity, NaN, and 4000 magnitudes spread over 2**-26 to 2**14."""
    grid = torch.arange(0, 256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float()
    grid = torch.unique(grid[torch.isfinite(grid) & (grid >= 0)])
    mids = (grid[1:] + grid[:-1]) / 2                          # float32 exact: at most 5 significant bits
    marks = torch.tensor([2.0 ** -10, 2.0 ** -6, 448.0, 464.0, 480.0, 512.0])
    bits = torch.cat([grid, mids, marks]).view(torch.int32)
    near = (bits[:, None] + torch.arange(-3, 4, dtype=torch.int32)[None, :]).reshape(-1)
    near = near[near >= 0].view(torch.float32)
    extra = torch.tensor([0.0, 1e-45, 1e-40, 2.0 ** -126, 449.0, 1000.0, 3.0e38, float("inf"), float("nan")])
    g = torch.Generator().manual_seed(0)
    spread = torch.exp2(torch.rand(4000, generator=g) * 40 - 26)
    v = torch.cat([near, extra, spread])
    return torch.cat([v, -v])


def _rule(x: torch.Tensor) -> torch.Tensor:
    """The IR's cast rule on float32 x, as float32 (ir/reference.py: saturate, then torch's cast)."""
    y = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return torch.where(torch.isfinite(x), y, torch.full_like(y, float("nan")))


def _bad(got: torch.Tensor, want: torch.Tensor) -> int:
    """Elements whose float32 bits differ (signs of zero included); a NaN only has to stay a NaN."""
    got, want = got.float().reshape(-1), want.float().reshape(-1)
    nan = torch.isnan(want)
    return int(((got.view(torch.int32) != want.view(torch.int32)) & ~nan).sum() + (~torch.isnan(got[nan])).sum())


def test_the_table_rule_is_the_format_codec():
    """torch's cast below the saturation agrees with Truestar's own E4M3 codec (quant.formats) in
    value, so the table is not only torch checked against torch (the codec's decode gives +0 for
    the code of -0, so values are compared, and the signs of zero against torch alone)."""
    from truestar.quant import formats as F

    x = _table()
    fin = torch.isfinite(x)
    want = _rule(x)
    codec = F.E4M3.decode(F.E4M3.encode(x[fin].double().clamp(-448.0, 448.0)))
    assert int((codec != want[fin].double()).sum()) == 0
    assert bool(torch.isnan(want[~fin]).all())
    assert x.numel() > 9000


def test_the_kernel_references_round_by_the_rule():
    """The float64 kernel reference (NumPy) and its torch twin compute the rounding exactly."""
    from truestar.kernel import reference as R

    x = _table()
    want = _rule(x)
    got = torch.from_numpy(np.asarray(R.round_to_f8e4m3(x.double().numpy())))
    assert _bad(got, want) == 0
    assert _bad(R._t_unary()["rnd_float8_e4m3fn"](x.double()), want) == 0


def test_the_cpu_helper_rounds_by_the_rule(tmp_path):
    """The numba helper the CPU backend adds to a kernel that casts (cpu_backend._F8_HEADER)."""
    pytest.importorskip("numba")
    from truestar.kernel import cpu_backend as C

    src = ("import math\nimport numba\nimport numpy as np\n" + C._F8_HEADER
           + "@numba.njit\ndef run(x, y):\n    for i in range(x.shape[0]):\n        y[i] = _rnd_f8e4m3(x[i])\n")
    path = tmp_path / "f8_helper.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("f8_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x = _table()
    y = np.empty(x.numel(), dtype=np.float64)
    mod.run(x.numpy(), y)
    assert _bad(torch.from_numpy(y), _rule(x)) == 0


class _CastBack(torch.nn.Module):
    """Kolibri's indexer pattern: a float32 value cast to float8 and back, then used."""

    def forward(self, x):
        return x.to(torch.float8_e4m3fn).to(x.dtype) * 0.5


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_a_float8_cast_compiles_to_a_kernel_with_the_rule(device):
    """Before the op this cast was refused (NotLowerable: a cast to torch.float8_e4m3fn rounds), so
    with allow_fallback=False the program did not compile.

    On CUDA the signs of zero are not compared: the Triton emitter broadcasts a kernel's result to its
    tile with ``+ tl.zeros(...)`` before the store, and -0 + 0 is +0, for every op (measured on the
    L40S 12-16: the 1631 differing elements were all a -0 stored as +0; the helper alone keeps -0,
    test_the_triton_helper_rounds_by_the_rule). Values are compared bit for bit everywhere else."""
    pytest.importorskip("numba")
    from truestar.compiler import compile_program

    x = _table()
    x = x[torch.isfinite(x)]
    prog = ir.import_traced(_CastBack().eval(), (x.double(),))
    cp = compile_program(prog, device, "float32", allow_fallback=False)
    (got,) = cp([x.to(device)])
    assert not cp.report.fallbacks
    want = _rule(x) * 0.5
    got = got.cpu()
    if device == "cuda":
        zero = (got == 0) & (want == 0)
        got, want = got[~zero], want[~zero]
    assert _bad(got, want) == 0


_TRITON_SCRIPT = r'''
import importlib.util, sys, torch, triton
from truestar.kernel.triton_backend import F8_SOURCE

src = ("import triton\nimport triton.language as tl\n\n\n" + F8_SOURCE
       + "@triton.jit\ndef run(x_ptr, y_ptr, n, B: tl.constexpr):\n"
       "    r = tl.program_id(0) * B + tl.arange(0, B)\n"
       "    x = tl.load(x_ptr + r, mask=r < n, other=0.0)\n"
       "    tl.store(y_ptr + r, _ts_f8e4m3(x), mask=r < n)\n")
path = sys.argv[1]
open(path, "w").write(src)
spec = importlib.util.spec_from_file_location("f8_triton", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
x = torch.load(sys.argv[2])
dev = "cuda" if torch.cuda.is_available() and not __import__("os").environ.get("TRITON_INTERPRET") else "cpu"
x = x.to(dev)
y = torch.empty_like(x)
mod.run[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), B=1024)
torch.save(y.cpu(), sys.argv[3])
'''


@pytest.mark.parametrize("interpret", [True, pytest.param(False, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))], ids=["interpreter", "cuda"])
def test_the_triton_helper_rounds_by_the_rule(tmp_path, interpret):
    """triton_backend.F8_SOURCE in Triton's interpreter (CPU) and compiled on the GPU at hand."""
    pytest.importorskip("triton")
    script = tmp_path / "f8_triton_check.py"
    script.write_text(_TRITON_SCRIPT)
    x = _table()
    torch.save(x, tmp_path / "x.pt")
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, PYTHONPATH=src)
    if interpret:
        env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, str(script), str(tmp_path / "f8_triton.py"), str(tmp_path / "x.pt"),
                        str(tmp_path / "y.pt")], env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _bad(torch.load(tmp_path / "y.pt"), _rule(x)) == 0
