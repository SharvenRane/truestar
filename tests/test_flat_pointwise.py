"""A pointwise tile kernel whose last axis is short and not a power of two runs flat
(triton_backend.flat_lanes, _gen_flat_pointwise): each program takes BR * BC consecutive elements of
the (rows, lanes) index space instead of a (BR, BC) block whose lanes are padded to a power of two.
A 3 x 3 convolution weight (lanes 3, BC 4) left a quarter of every thread masked off: ResNet-18's
weight casts and SGD updates ran at 380 to 830 GB/s. A pointwise kernel's bits do not follow its
launch, so the flat program gives the bits of the block program."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_flatpw_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return t.reshape(-1).numpy().tobytes()


def _update(shape, gdt="bfloat16"):
    """An SGD momentum step over a weight of ``shape``: buf' = buf * 0.9 + g, p' = p - lr * buf',
    and the weight's 16 bit copy (two outputs of one shape)."""
    axes = [K.axis(f"a{i}", n) for i, n in enumerate(shape)]
    p, g, b = K.buffer("p", shape, "float32"), K.buffer("g", shape, gdt), K.buffer("b", shape, "float32")
    lr = K.buffer("lr", (1,), "float32")
    gi = kir.Load(g, tuple(axes))
    nb = kir.Load(b, tuple(axes)) * 0.9 + gi
    np_ = kir.Load(p, tuple(axes)) - nb * kir.Load(lr, (0,))
    return K.kernel("upd", [K.output("nb", axes, nb, "float32"), K.output("np", axes, np_, "float32")])


def _cast(shape):
    axes = [K.axis(f"a{i}", n) for i, n in enumerate(shape)]
    w = K.buffer("w", shape, "float32")
    return K.kernel("cast16", [K.output("w16", axes, kir.Load(w, tuple(axes)), "bfloat16")])


def _plan(k):
    return tb.plan(kir.canonicalize(k)[0])


def test_short_lanes_run_flat():
    """Fails before: flat_lanes does not exist. Lanes of 3, 7 and 9 run flat; 4, 1 and 64 (a power
    of two: no padding) and 49 (long enough) keep the block program."""
    for shape, flat in (((512, 512, 3, 3), 3), ((64, 3, 7, 7), 7), ((100, 9), 9)):
        k = _cast(shape)
        assert tb.flat_lanes(_plan(k)) == flat, shape
        src, _ = tb.generate(kir.canonicalize(k)[0], {})
        assert "flat = tl.program_id(0) * (BR * BC) + tl.arange(0, BR * BC)" in src
    for shape in ((128, 4), (512, 1), (8, 64), (10, 49)):
        assert tb.flat_lanes(_plan(_cast(shape))) is None, shape


@gpu
def test_the_flat_launch_covers_every_element_once():
    import triton
    k = _update((512, 512, 3, 3))
    ck = kir.canonicalize(k)[0]
    p = tb.plan(ck)

    class M:
        kern = object()
    fn, grid, args, meta = tb.prepare(M, ck, p, {})
    n = 512 * 512 * 3 * 3
    assert grid == (triton.cdiv(n, meta["BR"] * meta["BC"]), 1), grid


def _run(k, inputs, flat, monkeypatch):
    monkeypatch.setattr(tb, "FLAT_POINTWISE", flat)
    with kcompiler._lock:
        kcompiler._memory.clear()           # the in process artifacts are keyed by the kernel, not the source
    ck = K.compile(k, "cuda")
    assert ("flat = tl.program_id(0)" in ck.art.source) == flat      # the program under test
    out = ck(**inputs)
    torch.cuda.synchronize()
    if isinstance(out, dict):
        return tuple(out[n] for n in sorted(out))
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


SHAPES = [(512, 512, 3, 3), (64, 3, 7, 7), (5, 3, 3), (1001, 7)]


@gpu
@pytest.mark.parametrize("shape", SHAPES, ids=[str(s) for s in SHAPES])
def test_gpu_flat_pointwise_keeps_the_bits_of_the_block_program(shape, monkeypatch):
    g = torch.Generator().manual_seed(3)
    p = torch.randn(shape, generator=g).cuda()
    gr = (torch.randn(shape, generator=g) * 1e-2).to(torch.bfloat16).cuda()
    b = (torch.randn(shape, generator=g) * 1e-2).cuda()
    lr = torch.tensor([0.05]).cuda()
    for k, ins in ((_update(shape), dict(p=p, g=gr, b=b, lr=lr)), (_cast(shape), dict(w=p))):
        block = _run(k, ins, False, monkeypatch)
        flat = _run(k, ins, True, monkeypatch)
        assert len(block) == len(flat)
        for x, y in zip(block, flat):
            assert _bits(x) == _bits(y), (k.name, shape)
    # the kernels were checked against float64 on their first call; the 16 bit copy is exact here
    assert torch.equal(_run(_cast(shape), dict(w=p), True, monkeypatch)[0], p.to(torch.bfloat16))
