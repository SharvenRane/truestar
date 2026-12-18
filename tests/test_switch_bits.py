"""The bits column of docs/SWITCHES.md, measured: each switch on against off on a representative
program, compared bit for bit (truestar/switches.py says which result each row records).

* compiler.lower ROW_OUTPUTS and MULTI_OUTPUT (module flags since 0.7): three steps of a Llama style
  training step (bfloat16
  autocast, AdamW; RMSNorm, grouped query attention with rotary positions, SwiGLU), the heads and the
  carried state after them; on CUDA with the default against 0, on the CPU backend with all
  against 0 (row outputs there with view fusion and several outputs all on both sides).
* TRUESTAR_ATTENTION_LSE: three steps of a float32 training step whose attention backward reads the
  forward's log sum exp (tests/test_attention_lse.py), 1 against 0.
* TRUESTAR_DECODE_FUSION: the decode block of tests/test_twin_contraction.py (RMSNorm, query
  projection, SwiGLU with residual) at 1 to 64 rows, deterministic and not, each fusion against 0.
* TRUESTAR_LIBRARY: removed in a development branch (the library slot is Lumen's float32 GEMM).

The Metal switches have no CPU path (the kernels run only on MPS): their rows say "needs Apple"
where nothing measured them.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_switchbits_"))

from truestar import switches as sw  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


CUDA = _has_gpu()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
SWITCHES = ("TRUESTAR_ATTENTION_LSE", "TRUESTAR_DECODE_FUSION", "TRUESTAR_ROW_FUSION", "TRUESTAR_FUSE_SKIP")
# module flags of compiler/lower.py, "1" by default (environment switches until 0.7)
FLAGS = ("ROW_OUTPUTS", "MULTI_OUTPUT", "VIEW_FUSION")


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for k in SWITCHES:
        monkeypatch.delenv(k, raising=False)
    for k in FLAGS:
        monkeypatch.setattr("truestar.compiler.lower." + k, "1")


def _words(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous()
    if t.dtype.is_floating_point:
        t = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
    return t.cpu()


def _diff(a, b) -> str:
    """'' when every tensor pair has the same bits, else which ones differ and by how much."""
    bad = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x.shape != y.shape or not torch.equal(_words(x), _words(y)):
            d = (x.double() - y.double()).abs().max().item() if x.shape == y.shape else float("nan")
            bad.append(f"#{i} {tuple(x.shape)} max abs diff {d:.3e}")
    if len(a) != len(b):
        bad.append(f"{len(a)} against {len(b)} tensors")
    return "; ".join(bad)


def _train(make, data, device, env, monkeypatch):
    """``env``: TRUESTAR_ switches and FLAGS names (set on compiler.lower) for this build."""
    for k, v in env.items():
        if k in FLAGS:
            monkeypatch.setattr("truestar.compiler.lower." + k, v)
        else:
            monkeypatch.setenv(k, v)
    cs = CompiledTrainStep(make(), device)
    heads = []
    for x, y in data:
        heads += [h.clone() for h in cs(x.to(device), y.to(device), lr=1e-3)]
    state = [t.clone() for _, t in sorted(cs.carried_state().items())]
    for k in env:
        if k in FLAGS:
            monkeypatch.setattr("truestar.compiler.lower." + k, "1")
        else:
            monkeypatch.delenv(k)
    return heads + state, cs


def _multi(cs):
    return sum(1 for _, s in cs.cp.plan.all_steps() if isinstance(s, R.MultiKernelStep))


def _kernels(cs):
    return sum(1 for _, s in cs.cp.plan.all_steps() if s.kind == "kernel")


def _llama(layers=1):
    from test_view_fusion import _data, _llama_step
    return (lambda: _llama_step(torch.bfloat16, "adamw", layers=layers)), _data(3)


# ----------------------------------------------------------------------------- row outputs, several outputs


@gpu
def test_row_outputs_keep_the_bits_cuda(monkeypatch):
    make, data = _llama(layers=2)
    on, cs_on = _train(make, data, "cuda", {}, monkeypatch)
    off, cs_off = _train(make, data, "cuda", {"ROW_OUTPUTS": "0"}, monkeypatch)
    assert _kernels(cs_on) < _kernels(cs_off)            # the flag changed the plan
    assert _diff(on, off) == ""


def test_row_outputs_keep_the_bits_on_the_cpu_backend(monkeypatch):
    make, data = _llama(layers=1)
    views = {"VIEW_FUSION": "all", "MULTI_OUTPUT": "all"}   # what row outputs need on the CPU
    on, cs_on = _train(make, data[:2], "cpu", {**views, "ROW_OUTPUTS": "all"}, monkeypatch)
    off, cs_off = _train(make, data[:2], "cpu", {**views, "ROW_OUTPUTS": "0"}, monkeypatch)
    assert _kernels(cs_on) < _kernels(cs_off)
    assert _diff(on, off) == ""


@gpu
def test_several_outputs_keep_the_bits_cuda(monkeypatch):
    make, data = _llama(layers=2)
    on, cs_on = _train(make, data, "cuda", {}, monkeypatch)
    off, cs_off = _train(make, data, "cuda", {"MULTI_OUTPUT": "0"}, monkeypatch)
    assert _multi(cs_on) > _multi(cs_off)
    assert _diff(on, off) == ""


def test_several_outputs_keep_the_bits_on_the_cpu_backend(monkeypatch):
    make, data = _llama(layers=1)
    on, cs_on = _train(make, data[:2], "cpu", {"MULTI_OUTPUT": "all"}, monkeypatch)
    off, cs_off = _train(make, data[:2], "cpu", {"MULTI_OUTPUT": "0"}, monkeypatch)
    assert _multi(cs_on) > _multi(cs_off) == 0
    assert _diff(on, off) == ""


# ----------------------------------------------------------------------------- attention log sum exp


@gpu
@pytest.mark.parametrize("causal", [True, False])
def test_attention_lse_bits_cuda(causal, monkeypatch):
    from test_attention_lse import _batch, _lse_steps, _step
    torch.backends.cuda.matmul.allow_tf32 = False
    data = [_batch(k) for k in range(3)]
    make = lambda: _step(causal)            # noqa: E731
    on, cs_on = _train(make, data, "cuda", {}, monkeypatch)
    off, cs_off = _train(make, data, "cuda", {"TRUESTAR_ATTENTION_LSE": "0"}, monkeypatch)
    assert len(_lse_steps(cs_on.cp)) == 1 and _lse_steps(cs_off.cp) == []
    # measured 2026-11-28 (RTX 5070 Ti): the backward reading the stored log sum exp rounds the
    # loss and some gradients and state differently (up to 3.7e-9 absolute); within float32
    assert _diff(on, off) != ""
    for a, b in zip(on, off):
        assert torch.allclose(a.double(), b.double(), rtol=1e-5, atol=1e-6)
    assert sw.SWITCHES["TRUESTAR_ATTENTION_LSE"].bits == "other"


# ----------------------------------------------------------------------------- decode step fusions


@gpu
@pytest.mark.parametrize("deterministic", [True, False], ids=["det", "default"])
@pytest.mark.parametrize("fusion", ["twin", "norm", "all"])
def test_decode_fusion_bits_cuda(fusion, deterministic, monkeypatch):
    from test_twin_contraction import block_program, kernels
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", fusion)
    cp = compile_program(block_program()[1], "cuda", "float32", deterministic=deterministic)
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", "0")
    off = compile_program(block_program()[1], "cuda", "float32", deterministic=deterministic)
    assert len(kernels(cp)) < len(kernels(off))
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(64, 1, 96, generator=gen)
    x[5] *= 1e3
    x[6] *= 1e-3
    xc = x.cuda()
    bad = {}
    for rows in (1, 2, 5, 8, 17, 32, 64):
        d = _diff(cp([xc[:rows].contiguous()]), off([xc[:rows].contiguous()]))
        if d:
            bad[rows] = d
    if fusion == "twin":            # the default: each accumulator is its own kernel's chain
        assert bad == {}
    else:                           # the norm prologue folds the row statistic in another order
        assert bad, "norm prologue measured to change bits at 8 rows and more (2026-11-28)"
        for rows in (8, 64):
            a, b = cp([xc[:rows].contiguous()]), off([xc[:rows].contiguous()])
            for u, v in zip(a, b):
                scale = v.double().abs().amax(dim=(1, 2), keepdim=True)
                assert ((u.double() - v.double()).abs() / scale).max().item() < 2e-5
    assert sw.SWITCHES["TRUESTAR_DECODE_FUSION"].bits == "other"


# ----------------------------------------------------------------------------- the library slot


def test_the_cublas_switch_is_gone():
    """TRUESTAR_LIBRARY (the TEMPORARY cuBLAS slot) was removed in a development branch; program records key
    the Lumen slot, so a record of the cuBLAS or the Triton only era is never reused."""
    from truestar import compile_cache
    assert "TRUESTAR_LIBRARY" not in sw.SWITCHES and not hasattr(kcompiler, "library_disabled")
    assert compile_cache._flags()["library"] == "lumen"


@gpu
def test_a_compiled_float32_program_runs_no_cublas_by_default(monkeypatch):
    """The float32 MLP whose contractions cuBLAS used to win: no launch is a cuBLAS call; the
    library slot, where the duel picks it, is Lumen's GEMM (verified)."""
    import torch.nn as nn
    from truestar import ir
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 512)).eval()
    prog = ir.import_module(m, (torch.randn(4, 512),),
                            dynamic_shapes=({0: torch.export.Dim("B", min=1, max=4096)},))
    x = torch.randn(1024, 512)
    ref = m.double()(x.double())
    cp = compile_program(prog, "cuda", "float32")
    y = cp([x.cuda()])[0]
    assert torch.allclose(y.double().cpu(), ref, rtol=1e-4, atol=1e-5)
    libs = [src for _, s in cp.plan.all_steps() if s.kind == "kernel" for _, c, src in s.ck.launch_configs()
            if c and c.get("LIB")]
    assert "library" not in libs          # the slot, where the duel picks it, is Lumen's
    assert set(libs) <= {"library (Lumen only)"}


@gpu
@pytest.mark.parametrize("deterministic", [True, False], ids=["det", "default"])
@pytest.mark.parametrize("fusion", ["twin", "norm", "all"])
def test_decode_fusion_rows_are_batch_invariant_cuda(fusion, deterministic, monkeypatch):
    """A row's bits must not depend on the batch it runs in: the same row at batch 1, 7, 8 and 32
    (row bucket tiles change between them) gives identical bits under each fusion."""
    from test_twin_contraction import block_program
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", fusion)
    cp = compile_program(block_program()[1], "cuda", "float32", deterministic=deterministic)
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(32, 1, 96, generator=gen)
    x[0] *= 1e3
    xc = x.cuda()
    bad = []
    for r in (0, 5):
        alone = cp([xc[r:r + 1].contiguous()])
        for b in (7, 8, 32):
            got = cp([xc[:b].contiguous()])
            for k, (u, v) in enumerate(zip(got, alone)):
                if not torch.equal(_words(u[r:r + 1]), _words(v)):
                    d = (u[r:r + 1].double() - v.double()).abs().max().item()
                    bad.append(f"row {r} batch {b} output {k}: max abs diff {d:.3e}")
    assert bad == [], "; ".join(bad)
