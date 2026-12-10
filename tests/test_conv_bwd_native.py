"""The native convolution gradient kernels (compiler/conv_bwd.py) against float64, bitwise repeat."""

import pytest
import torch

from truestar.compiler import conv_bwd as CB


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")

# (N, C, O, H, W, kh, kw, stride, pad, dilation)
CASES = [
    (2, 5, 7, 9, 8, 3, 2, 1, 1, 1),
    (2, 6, 8, 16, 16, 3, 3, 2, 1, 1),
    (3, 4, 6, 11, 13, 1, 1, 2, 0, 1),
    (2, 3, 16, 23, 23, 7, 7, 2, 3, 1),
    (2, 8, 4, 10, 9, 4, 4, (2, 1), (2, 1), 1),
    (1, 3, 5, 12, 12, 3, 3, 3, 1, 1),
    (2, 4, 4, 9, 9, 3, 3, 1, 2, 2),       # dilated (weight gradient only)
    (4, 70, 33, 6, 6, 3, 3, 1, 1, 1),     # ragged tiles
]


def _ref(x, g, w, s, p, d, mask):
    return torch.ops.aten.convolution_backward(g.double(), x.double(), w.double(), None, list(CB._pair(s)),
                                               list(CB._pair(p)), list(CB._pair(d)), False, [0, 0], 1, mask)


def _data(case, dtype, gen):
    N, C, O, H, W, kh, kw, s, p, d = case
    (sh, sw), (ph, pw), (dh, dw) = CB._pair(s), CB._pair(p), CB._pair(d)
    OH = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    OW = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    x = torch.randn(N, C, H, W, generator=gen)
    g = torch.randn(N, O, OH, OW, generator=gen)
    w = torch.randn(O, C, kh, kw, generator=gen)
    return [t.to("cuda", dtype) for t in (x, g, w)]


def _rel(out, ref):
    return float((out.double().cpu() - ref.cpu()).abs().max() / ref.abs().max().cpu().clamp_min(1e-30))


TOL = {torch.float32: 2e-6, "tf32": 4e-3, torch.bfloat16: 2e-2}


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("case", CASES)
def test_weight_grad_matches_float64(case, mode):
    gen = torch.Generator().manual_seed(1)
    dtype = torch.float32 if mode == "tf32" else mode
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    out = CB.conv_weight_grad(x, g, w.shape[2:], s, p, d, tf32=mode == "tf32")
    assert out.dtype == dtype and out.shape == w.shape
    ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
    assert _rel(out, ref) < TOL[mode] * max(1, case[0] * case[3])
    assert torch.equal(out, CB.conv_weight_grad(x, g, w.shape[2:], s, p, d, tf32=mode == "tf32"))


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("case", [c for c in CASES if c[9] == 1])
def test_input_grad_matches_float64(case, mode):
    gen = torch.Generator().manual_seed(2)
    dtype = torch.float32 if mode == "tf32" else mode
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    out = CB.conv_input_grad(g, w, x.shape[2:], s, p, d, tf32=mode == "tf32")
    assert out.dtype == dtype and out.shape == x.shape
    ref = _ref(x, g, w, s, p, d, [True, False, False])[0]
    assert _rel(out, ref) < TOL[mode] * 16
    assert torch.equal(out, CB.conv_input_grad(g, w, x.shape[2:], s, p, d, tf32=mode == "tf32"))


@needs_gpu
def test_strided_operands_read_in_place():
    """Channels last and sliced operands give the same bits as their contiguous copies."""
    gen = torch.Generator().manual_seed(3)
    x, g, w = _data((2, 6, 8, 16, 16, 3, 3, 2, 1, 1), torch.float32, gen)
    xc, gc = x.to(memory_format=torch.channels_last), g.to(memory_format=torch.channels_last)
    assert torch.equal(CB.conv_weight_grad(x, g, (3, 3), 2, 1), CB.conv_weight_grad(xc, gc, (3, 3), 2, 1))
    assert torch.equal(CB.conv_input_grad(g, w, (16, 16), 2, 1), CB.conv_input_grad(gc, w, (16, 16), 2, 1))


def test_split_plan_depends_on_shapes_only():
    for CKK, O, K in ((576, 64, 50176), (147, 64, 200704), (4608, 512, 784), (4, 4, 10), (9, 3, 35)):
        a = CB.wgrad_plan(CKK, O, K, 64, 64, 32)
        assert a == CB.wgrad_plan(CKK, O, K, 64, 64, 32)
        S, chunk = a
        assert 1 <= S <= CB.WG_MAX_SPLITS and chunk % 32 == 0 and (S - 1) * chunk < K <= S * chunk
    assert CB.wgrad_plan(4608, 512, 784, 64, 64, 32) == (1, 800)     # 576 tiles: no split
    assert CB.wgrad_plan(576, 64, 50176, 64, 64, 32)[0] > 1


def test_native_reason():
    attrs = dict(groups=1, dilation=1)
    assert CB.native_reason("conv2d_weight_grad", (2, 3, 8, 8), (2, 4, 8, 8), attrs) is None or CB.triton is None
    assert CB.native_reason("conv2d_weight_grad", (2, 3, 8, 8), (2, 4, 8, 8), dict(groups=3)) is not None
    assert CB.native_reason("conv2d_input_grad", (2, 3, 8, 8), (2, 4, 8, 8), dict(dilation=2)) is not None
    assert CB.native_reason("conv2d_weight_grad", (2, 3, 8), (2, 4, 8, 8), attrs) is not None
    assert not CB._big(torch.empty(0, 4)) and not CB._big(torch.empty(1).expand(2 ** 31))
    assert CB._big(torch.empty(2 ** 31, device="meta")) and not CB._big(torch.empty(2 ** 31 - 1, device="meta"))


# ----------------------------------------------------------------------------- through the compiler


def _grad_prog(op, shapes, **attrs):
    from truestar.ir.core import Builder
    b = Builder(op)
    vals = [b.input(f"x{i}", torch.float32, s) for i, s in enumerate(shapes)]
    return b.build([b.op(op, *vals, **attrs)])


GRAD_PROGS = {
    "wgrad_s2": ("conv2d_weight_grad", [(2, 6, 16, 16), (2, 8, 8, 8)],
                 dict(kernel_size=[3, 3], stride=2, padding=1, dilation=1, groups=1)),
    "wgrad_long": ("conv2d_weight_grad", [(8, 16, 28, 28), (8, 16, 28, 28)],
                   dict(kernel_size=[3, 3], stride=1, padding=1, dilation=1, groups=1)),
    "dgrad_s2": ("conv2d_input_grad", [(2, 8, 8, 8), (8, 6, 3, 3)],
                 dict(input_size=[16, 16], stride=2, padding=1, dilation=1, groups=1)),
    "dgrad_1x1_s2": ("conv2d_input_grad", [(2, 8, 7, 7), (8, 6, 1, 1)],
                     dict(input_size=[14, 14], stride=2, padding=0, dilation=1, groups=1)),
}


@needs_gpu
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("case", sorted(GRAD_PROGS))
def test_compiled_gradient_runs_the_native_kernel(case, dtype, monkeypatch):
    monkeypatch.setenv("TRUESTAR_NATIVE_CONV_GRAD", "1")
    from truestar import ir
    from truestar.compiler import compile_program
    op, shapes, attrs = GRAD_PROGS[case]
    prog = _grad_prog(op, shapes, **attrs)
    gen = torch.Generator().manual_seed(4)
    inputs = [torch.randn(*s, generator=gen) for s in shapes]
    cp = compile_program(prog, "cuda", dtype)
    out = cp([t.cuda() for t in inputs])[0]
    assert cp.verified
    lib = cp.report.library
    assert len(lib) == 1 and lib[0]["impl"].startswith(f"truestar {op}") and cp.report.fallbacks == []
    want = ir.run(prog, *[t.double() for t in inputs])[0]
    assert _rel(out, want) < (3e-6 if dtype == "float32" else 3e-2)
    assert torch.equal(out, cp([t.cuda() for t in inputs])[0])


@needs_gpu
def test_native_kernel_off_keeps_the_kernel_rules(monkeypatch):
    """With the flag at 0: the kernel rules, no library step."""
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_NATIVE_CONV_GRAD", "0")
    op, shapes, attrs = GRAD_PROGS["wgrad_s2"]
    cp = compile_program(_grad_prog(op, shapes, **attrs), "cuda")
    cp([torch.randn(*s).cuda() for s in shapes])
    assert cp.report.library == [] and cp.report.kernels


@needs_gpu
@pytest.mark.parametrize("case", sorted(GRAD_PROGS))
def test_native_kernel_is_the_default(case, monkeypatch):
    """No flag set: every convolution gradient the native kernel takes runs it, checked against float64."""
    from truestar.compiler import compile_program
    monkeypatch.delenv("TRUESTAR_NATIVE_CONV_GRAD", raising=False)
    op, shapes, attrs = GRAD_PROGS[case]
    cp = compile_program(_grad_prog(op, shapes, **attrs), "cuda")
    cp([torch.randn(*s).cuda() for s in shapes])
    assert cp.verified
    lib = cp.report.library
    assert len(lib) == 1 and lib[0]["impl"].startswith(f"truestar {op}")


def test_native_switch_reason_by_default(monkeypatch):
    """CPU side of the default: the switch no longer refuses an unset environment."""
    from truestar.compiler.lower import conv_grad_native
    monkeypatch.delenv("TRUESTAR_NATIVE_CONV_GRAD", raising=False)

    class N:
        op = "conv2d_weight_grad"
        inputs = (None, None)
        attrs = {}

    class O:
        device, platform, portable_tensor_cores, mixed, dtype = "cuda", "cuda", False, False, "float32"
    assert "TRUESTAR_NATIVE_CONV_GRAD" not in (conv_grad_native(N(), O()) or "")
    monkeypatch.setenv("TRUESTAR_NATIVE_CONV_GRAD", "0")
    assert "TRUESTAR_NATIVE_CONV_GRAD=0" in conv_grad_native(N(), O())


@needs_gpu
@pytest.mark.parametrize("case", ["wgrad_long", "dgrad_s2"])
def test_a_broken_native_kernel_is_caught(case, monkeypatch):
    """A native kernel that drops the last split chunk (or a residue class) is refused by the
    float64 check of the step."""
    from truestar.compiler import ProgramMismatchError, compile_program
    monkeypatch.setenv("TRUESTAR_NATIVE_CONV_GRAD", "1")
    op, shapes, attrs = GRAD_PROGS[case]
    if op == "conv2d_weight_grad":
        real = CB.wgrad_split

        def short(*a, **k):     # one chunk too few: the last images are never summed
            S, chunk = real(*a, **k)
            assert S > 1
            return S - 1, chunk
        monkeypatch.setattr(CB, "wgrad_split", short)
    else:
        for name in ("_dgrad_kernel", "_dgrad_pair_kernel", "_dgrad_fwd_kernel", "_dgrad_fwd_pair_kernel"):
            class Skip:
                real = getattr(CB, name)

                def __getitem__(self, grid):
                    return self.real[(grid[0], grid[1], grid[2] - 1)]
            monkeypatch.setattr(CB, name, Skip())
    cp = compile_program(_grad_prog(op, shapes, **attrs), "cuda")
    with pytest.raises(ProgramMismatchError) as e:
        cp([torch.randn(*s).cuda() for s in shapes])
    assert e.value.op == op


@needs_gpu
@pytest.mark.parametrize("case", [c for c in CASES if c[9] == 1])
def test_input_grad_tiles_across_images_with_the_same_bits(case):
    """Tiling the pixel axis across images changes which program owns an output, not its sum."""
    gen = torch.Generator().manual_seed(5)
    x, g, w = _data(case, torch.float32, gen)
    s, p, d = case[7:]
    a = CB.conv_input_grad(g, w, x.shape[2:], s, p, d, across=True)
    b = CB.conv_input_grad(g, w, x.shape[2:], s, p, d, across=False)
    assert torch.equal(a, b)


# ----------------------------------------------------------------------------- tiles never move the bits

TILE_SET = [(64, 64, 32, 4, 3), (128, 64, 16, 4, 3), (64, 128, 16, 4, 3), (128, 128, 16, 8, 2), (32, 64, 32, 4, 3)]
FMA_TILES = [(128, 128, 32, 8, 2), (64, 64, 64, 4, 2)]     # float32 only (bfloat16 would not fit shared memory)


def _tiles(dtype):
    return TILE_SET + (FMA_TILES if dtype == torch.float32 else [])
# (N, C, O, H, W, kh, kw, stride, pad, dilation): a split K weight gradient (S > 1 at every tile) and
# a strided one, both with ragged tiles
TILE_CASES = [(4, 24, 40, 30, 30, 3, 3, 1, 1, 1), (16, 20, 36, 33, 33, 3, 3, 2, 1, 1)]


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", TILE_CASES)
def test_weight_grad_tiles_keep_the_bits(case, dtype):
    """The split (its chunk boundaries and count) comes from the shapes and the dtype, never from the
    launch tile, so every tile of the table gives the same bits (before: the chunk was a multiple
    of the tile's BK and the count followed its BM x BN, so a retuned tile moved the bits)."""
    gen = torch.Generator().manual_seed(6)
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    N, C, O, H, W, kh, kw = case[:7]
    OH, OW = g.shape[2:]
    assert CB.wgrad_split(dtype, False, C * kh * kw, O, N * OH * OW, (C, O, kh, kw, s, OH, OW))[0] > 1
    outs = [CB.conv_weight_grad(x, g, (kh, kw), s, p, d, tiles=t) for t in _tiles(dtype)]
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", TILE_CASES)
def test_input_grad_tiles_keep_the_bits_and_the_batch(case, dtype):
    """Every tile sums each input gradient entry over (taps, channels) in the same order, and one
    image's result does not depend on the batch around it."""
    gen = torch.Generator().manual_seed(7)
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    outs = [CB.conv_input_grad(g, w, x.shape[2:], s, p, d, tiles=t) for t in _tiles(dtype)]
    for o in outs[1:]:
        assert torch.equal(o, outs[0])
    for i in range(g.shape[0]):
        one = CB.conv_input_grad(g[i:i + 1].contiguous(), w, x.shape[2:], s, p, d)
        assert torch.equal(one[0], outs[0][i])


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", [c for c in CASES if c[9] == 1 and CB._pair(c[7])[1] == 2] + TILE_CASES[1:])
def test_input_grad_column_pairs_keep_the_bits(case, dtype):
    """Column stride 2: the program that sums both column residues and stores them interleaved
    gives the bits of one residue per program."""
    gen = torch.Generator().manual_seed(8)
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    a = CB.conv_input_grad(g, w, x.shape[2:], s, p, d, pair=True)
    b = CB.conv_input_grad(g, w, x.shape[2:], s, p, d, pair=False)
    assert torch.equal(a, b)


@needs_gpu
def test_a_symbolic_length_input_gradient_runs_every_length(monkeypatch):
    """A transposed convolution over a symbolic length (a vocoder's upsampler) lowers to
    conv2d_input_grad whose output size is symbolic. The native kernel step read it with int() at
    compile time and raised "Cannot convert symbols to int" (since native gradients became the
    default, cnnspeed a6ea9df9); now the size is read per call."""
    from truestar import ir
    from truestar.compiler import compile_program
    monkeypatch.delenv("TRUESTAR_NATIVE_CONV_GRAD", raising=False)
    torch.manual_seed(0)
    m = torch.nn.ConvTranspose1d(4, 3, 4, stride=2, padding=1).eval()
    T = torch.export.Dim("T", min=2, max=64)
    prog = ir.import_module(m, (torch.randn(2, 4, 8),), dynamic_shapes=({2: T},))
    cp = compile_program(prog, "cuda", "float32")
    for t in (8, 5, 21):
        x = torch.randn(2, 4, t, generator=torch.Generator().manual_seed(t))
        out = cp([x.cuda()])[0].cpu()
        want = ir.run(prog, x.double())[0]
        assert out.shape == want.shape
        assert ((out.double() - want).abs().max() <= 1e-4 * want.abs().max()).item()
    assert any("conv2d_input_grad" in str(e) for e in cp.report.library), cp.report.library


# ----------------------------------------------------------------------------- forward convolution input gradient

FWD_CONFIGS = [(64, 64, 32, 4, 3, False, False, False), (128, 64, 16, 4, 3, False, True, True),
               (64, 128, 16, 4, 3, True, False, False), (32, 64, 32, 4, 4, False, False, True),
               (64, 32, 64, 4, 4, True, False, True), (64, 64, 32, 4, 3, False, True, False)]
FWD_FMA = [(128, 128, 32, 8, 2, False, False, True), (64, 64, 64, 4, 2, False, True, False),
           (128, 64, 16, 8, 3, True, False, True)]     # float32 only (bfloat16 would not fit shared memory)


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("case", [c for c in CASES if c[9] == 1] + TILE_CASES)
def test_fwd_input_grad_has_the_residue_kernels_bits(case, mode):
    """The forward convolution kernel (one flat K loop, impl fwd) sums every entry in the residue
    kernels' order, so it gives their bits at every config of its table: pair, across and BK too."""
    gen = torch.Generator().manual_seed(9)
    dtype = torch.float32 if mode == "tf32" else mode
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    tf32 = mode == "tf32"
    old = CB.conv_input_grad(g, w, x.shape[2:], s, p, d, tf32=tf32, impl="residue")
    configs = FWD_CONFIGS + (FWD_FMA if mode == torch.float32 else [])
    for t in [None] + configs:
        new = CB.conv_input_grad(g, w, x.shape[2:], s, p, d, tf32=tf32, tiles=t)
        assert torch.equal(new, old), t
    ref = _ref(x, g, w, s, p, d, [True, False, False])[0]
    assert _rel(new, ref) < TOL[mode] * 16


@needs_gpu
def test_fwd_input_grad_is_batch_invariant_on_the_table():
    """The table key has no batch: one image alone gives the bits it gets inside a batch of 8, for
    every resnet18 layer shape class the table holds (3 x 3 stride 1 and 2, 1 x 1 stride 2)."""
    gen = torch.Generator().manual_seed(10)
    for case in [(8, 32, 64, 14, 14, 3, 3, 1, 1, 1), (8, 32, 64, 14, 14, 3, 3, 2, 1, 1),
                 (8, 32, 64, 14, 14, 1, 1, 2, 0, 1), (8, 64, 64, 7, 7, 3, 3, 1, 1, 1)]:
        for dtype in (torch.float32, torch.bfloat16):
            x, g, w = _data(case, dtype, gen)
            s, p, d = case[7:]
            full = CB.conv_input_grad(g, w, x.shape[2:], s, p, d)
            for i in (0, 5):
                one = CB.conv_input_grad(g[i:i + 1].contiguous(), w, x.shape[2:], s, p, d)
                assert torch.equal(one[0], full[i]), (case, dtype, i)


def test_fwd_table_is_keyed_by_shape_and_dtype_only():
    for kind, table in CB.FWD_DGRAD_TILES.items():
        assert kind in CB._TILES
        for key, t in table.items():
            assert len(key) == 7 and len(t) == 8
            assert all(isinstance(v, bool) for v in t[5:])
            assert not t[5] or key[4] == 2, "pair is for column stride 2 only"
            if kind == "b16":
                assert t[2] >= 16, "16 bit dots need BK >= 16 to keep the bits"
    t = CB.fwd_dgrad_config(torch.float32, False, (5, 7, 3, 3, 1, 9, 9), 3, 1)
    assert t == tuple(CB._TILES["f32"]) + (False, False, False)
    for kind, key in CB.FWD_DGRAD_RESIDUE:
        assert kind in CB._TILES and len(key) == 7


def test_fixed_chunk_split_covers_the_sum():
    """WG_FIXED_CHUNK: m whole images per chunk, so S = ceil(N / m) and the chunks tile K exactly."""
    for kind, table in CB.WG_FIXED_CHUNK.items():
        dt, tf32 = {"f32": (torch.float32, False), "tf32": (torch.float32, True), "b16": (torch.bfloat16, False)}[kind]
        for key, m in table.items():
            C, O, KH, KW, s, OH, OW = key
            P = OH * OW
            for N in (1, 3, 16, 32):
                S, chunk = CB.wgrad_split(dt, tf32, C * KH * KW, O, N * P, key)
                assert chunk == m * P and S == -(-N // m) and (S - 1) * chunk < N * P <= S * chunk


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_weight_grad_fixed_chunks_match_float64(m, dtype):
    """Fixed chunks of m images: float64 within the bar, the same bits on a repeat and for every tile,
    and a chunk that drops its last image is caught by the same comparison (planted)."""
    gen = torch.Generator().manual_seed(11)
    case = TILE_CASES[1]
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    N, C, O, H, W, kh, kw = case[:7]
    ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
    outs = [CB.conv_weight_grad(x, g, (kh, kw), s, p, d, tiles=t, chunk_images=m) for t in TILE_SET[:3]]
    for o in outs[1:]:
        assert torch.equal(o, outs[0])
    tol = TOL[dtype] * max(1, N * H)
    assert _rel(outs[0], ref) < tol
    short = CB.conv_weight_grad(x[:-1].contiguous(), g[:-1].contiguous(), (kh, kw), s, p, d, chunk_images=m)
    assert _rel(short, ref) > 10 * _rel(outs[0], ref)


# ----------------------------------------------------------------------------- channels last weight gradient

@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("case", CASES)
def test_channels_last_weight_grad_is_the_default_and_layout_free(case, mode, monkeypatch):
    """The weight gradient runs the per tap channels last kernel by default (fails before: the gather
    kernel ran, the patched one raises); NCHW and channels last inputs give the same bits; float64
    agrees as for the gather kernel; TRUESTAR_WGRAD_CL=0 runs the gather kernel again."""
    gen = torch.Generator().manual_seed(11)
    dtype = torch.float32 if mode == "tf32" else mode
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    tf32 = mode == "tf32"
    gather = CB._wgrad_kernel

    class _Refuse:
        def __getitem__(self, grid):
            raise AssertionError("the gather weight gradient kernel ran")

    monkeypatch.setattr(CB, "_wgrad_kernel", _Refuse())
    monkeypatch.setattr(CB, "WGRAD_CL_MIN_C", 0)     # these cases have few channels: the kernel itself
    out = CB.conv_weight_grad(x, g, w.shape[2:], s, p, d, tf32=tf32)
    cl = CB.conv_weight_grad(x.contiguous(memory_format=torch.channels_last), g, w.shape[2:], s, p, d, tf32=tf32)
    assert torch.equal(out, cl)
    ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
    assert _rel(out, ref) < TOL[mode] * max(1, case[0] * case[3])
    monkeypatch.setattr(CB, "_wgrad_kernel", gather)
    monkeypatch.setenv("TRUESTAR_WGRAD_CL", "0")
    old = CB.conv_weight_grad(x, g, w.shape[2:], s, p, d, tf32=tf32)
    assert _rel(old, ref) < TOL[mode] * max(1, case[0] * case[3])


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_channels_last_weight_grad_refuses_a_planted_tap_error(dtype, monkeypatch):
    """A tap read one pixel off (the bug size of a wrong (u, v) decode) is far outside the bar: the
    float64 comparison of the test above can catch the kind of error this kernel could have."""
    case = (2, 6, 8, 16, 16, 3, 3, 1, 1, 1)
    gen = torch.Generator().manual_seed(12)
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
    monkeypatch.setattr(CB, "WGRAD_CL_MIN_C", 0)     # the channels last kernel at 6 channels
    good = CB.conv_weight_grad(x, g, w.shape[2:], s, p, d)
    shifted = CB.conv_weight_grad(torch.roll(x, 1, dims=3), g, w.shape[2:], s, p, d)
    assert _rel(good, ref) < TOL[dtype] * case[0] * case[3]
    assert _rel(shifted, ref) > 0.1 > 10 * TOL[dtype] * case[0] * case[3] / 100


class _Count:
    """A Triton kernel stand in that counts its launches and runs the kernel."""

    def __init__(self, k):
        self.k, self.n = k, 0

    def __getitem__(self, grid):
        self.n += 1
        return self.k[grid]


# resnet18 batch 16 float32 (12-03 bench pass, S2): the training step slowed from 15.85 to 20.54 ms on
# the PC when the channels last weight gradient became the default; on the G14 the stem's weight
# gradient took 28.5 ms on it against 1.5 ms on the gather kernel (C 3: per tap programs of a 16 or
# more channel tile, the whole cotangent read 49 times). (C, O, K, stride, pad, H)
RESNET18_WGRAD = [(3, 64, 7, 2, 3, 224), (64, 64, 3, 1, 1, 56), (64, 128, 3, 2, 1, 56), (64, 128, 1, 2, 0, 56),
                  (128, 256, 3, 2, 1, 28), (256, 512, 1, 2, 0, 14), (512, 512, 3, 1, 1, 7)]


@needs_gpu
@pytest.mark.parametrize("layer", RESNET18_WGRAD)
def test_few_channel_weight_grad_takes_the_gather_kernel_with_the_same_bits(layer, monkeypatch):
    """Fails before: the stem (3 channels) ran the channels last kernel. A layer below WGRAD_CL_MIN_C
    channels runs the gather kernel, the others the channels last kernel, and on every resnet18
    weight gradient layer both kernels give the same bits (batch 4), so the route moves no bit."""
    C, O, K, s, p, H = layer
    gen = torch.Generator(device="cuda").manual_seed(C + O + K)
    x = torch.randn(4, C, H, H, device="cuda", generator=gen)
    OH = (H + 2 * p - K) // s + 1
    g = torch.randn(4, O, OH, OH, device="cuda", generator=gen)
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        gk, ck = _Count(CB._wgrad_kernel), _Count(CB._wgrad_cl_kernel)
        monkeypatch.setattr(CB, "_wgrad_kernel", gk)
        monkeypatch.setattr(CB, "_wgrad_cl_kernel", ck)
        out = CB.conv_weight_grad(x, g, K, s, p)
        if C < 16:
            assert gk.n > 0 and ck.n == 0, (gk.n, ck.n)
        else:
            assert ck.n > 0 and gk.n == 0, (gk.n, ck.n)
        monkeypatch.setenv("TRUESTAR_WGRAD_CL", "0")
        gather = CB.conv_weight_grad(x, g, K, s, p)
        monkeypatch.setenv("TRUESTAR_WGRAD_CL", "1")
        monkeypatch.setattr(CB, "WGRAD_CL_MIN_C", 0, raising=False)
        cl = CB.conv_weight_grad(x, g, K, s, p)
        assert torch.equal(out, gather) and torch.equal(out, cl)
    finally:
        torch.backends.cuda.matmul.fp32_precision = prev


# ----------------------------------------------------------------------------- sample split (item 8)
# The weight gradient's K = (image, pixel) is cut into chunks of m whole images, m from one image's
# shapes and the dtype (wgrad_images): S = ceil(N / m) grows with the batch, and chunk s is the same
# sum whatever the batch around it.

_KINDS = {"f32": (torch.float32, False), "tf32": (torch.float32, True), "b16": (torch.bfloat16, False)}
# resnet18's weight gradient layers at 224 x 224 plus small and ragged ones: (C, O, KH, KW, stride, OH, OW)
SPLIT_KEYS = [(3, 64, 7, 7, 2, 112, 112), (64, 64, 3, 3, 1, 56, 56), (64, 128, 3, 3, 2, 28, 28),
              (64, 128, 1, 1, 2, 28, 28), (128, 128, 3, 3, 1, 28, 28), (128, 256, 3, 3, 2, 14, 14),
              (256, 256, 3, 3, 1, 14, 14), (256, 512, 3, 3, 2, 7, 7), (512, 512, 3, 3, 1, 7, 7),
              (5, 7, 3, 2, 1, 9, 9), (4, 6, 3, 3, 1, 23, 23), (70, 33, 3, 3, 1, 6, 6), (8, 8, 1, 1, 1, 1, 1)]


def _derived_images(kind, key):
    """wgrad_images written out again from its docstring (the test's own copy of the rule)."""
    C, O, KH, KW, _, OH, OW = key
    BM, BN = CB._TILES[kind][:2]
    tiles = -(-(C * KH * KW) // BM) * -(-O // BN)
    terms = CB.WG_IMAGE_TERMS * max(1, -(-tiles // CB.WG_TARGET_PROGRAMS))
    return max(1, -(-terms // (OH * OW)))


def test_sample_split_is_a_function_of_shapes_only():
    """Fails before (the plan split cut K = N P into S <= 64 equal chunks that ignore image
    boundaries): the chunk is m whole images with m the same for every batch, S = ceil(N / m) (a
    large batch runs past the old cap of 64 partials), and m's only inputs are the dtype and the
    layer key, which has no batch."""
    import inspect
    assert list(inspect.signature(CB.wgrad_images).parameters) == ["dtype", "tf32", "key"]
    wide = 0
    for kind, (dt, tf32) in _KINDS.items():
        for key in SPLIT_KEYS:
            C, O, KH, KW, s, OH, OW = key
            P, CKK = OH * OW, C * KH * KW
            m = CB.wgrad_images(dt, tf32, key)
            assert m >= 1 and m == CB.wgrad_images(dt, tf32, list(key))
            want = CB.WG_FIXED_CHUNK.get(kind, {}).get(key) or _derived_images(kind, key)
            assert m == want, (kind, key)
            for N in (1, 2, 3, 7, 16, 31, 32, 33, 64, 100, 256, 1000):
                S, chunk = CB.wgrad_split(dt, tf32, CKK, O, N * P, key)
                assert chunk == m * P, (kind, key, N)
                assert S == -(-N // m) and (S - 1) * chunk < N * P <= S * chunk
                wide += S > CB.WG_MAX_SPLITS
    assert wide > 0
    # one image problem that already fills the GPU keeps its gradient in one chunk at batch 32
    m = CB.wgrad_images(torch.float32, False, (512, 512, 3, 3, 1, 7, 7))
    assert m >= 32 and CB.wgrad_split(torch.float32, False, 4608, 512, 32 * 49, (512, 512, 3, 3, 1, 7, 7)) == (1, m * 49)


def test_pass_size_is_bounded_and_shapes_only():
    """Fails before (no passes: S partials held at once). The chunks of one pass hold at most
    WG_PART_BYTES of float32 partials (at least one chunk), from S and the output size only."""
    for S in (1, 2, 5, 64, 1000):
        for E in (1, 9408, 2359296, 40 << 20):
            G = CB.wgrad_pass_chunks(S, E)
            assert 1 <= G <= S and (G == 1 or G * 4 * E <= CB.WG_PART_BYTES)
    shape, dt, ws = CB.output_and_workspace("conv2d_weight_grad", torch.empty(4096, 512, 7, 7, device="meta"),
                                            torch.empty(4096, 512, 7, 7, device="meta"), (3, 3), 1, 1)
    assert shape == (512, 512, 3, 3) and max(ws[2:]) <= max(CB.WG_PART_BYTES, 4 * 512 * 4608)


# (N, C, O, H, W, kh, kw, stride, pad, dilation): m = 4 (529 pixels, last group of 1), m = 10 (225
# pixels, last group of 5), a strided layer (m = 8) and one with the gather kernel's ragged tiles (m = 4)
# (the expected m is written out so the bitwise part runs on a base without wgrad_images too)
GROUP_CASES = [((9, 4, 6, 23, 23, 3, 3, 1, 1, 1), 4), ((25, 5, 7, 15, 15, 3, 3, 1, 1, 1), 10),
               ((18, 6, 8, 33, 33, 3, 3, 2, 1, 1), 8), ((9, 70, 33, 25, 25, 3, 3, 1, 1, 1), 4)]


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32"])
@pytest.mark.parametrize("case", GROUP_CASES)
@pytest.mark.parametrize("cl", ["1", "0"])
def test_weight_grad_is_the_ordered_sum_of_its_image_groups(case, mode, cl, monkeypatch):
    case, m = case
    """The documented batch property (fails before: the plan split's chunks crossed image
    boundaries): a float32 weight gradient over N images is bitwise the left to right float32 sum
    of the weight gradients of its consecutive groups of m images, each group computed alone."""
    monkeypatch.setenv("TRUESTAR_WGRAD_CL", cl)
    gen = torch.Generator().manual_seed(21)
    tf32 = mode == "tf32"
    x, g, w = _data(case, torch.float32, gen)
    s, p, d = case[7:]
    N, C, O, kh, kw = case[0], case[1], case[2], case[5], case[6]
    OH, OW = g.shape[2:]
    assert -(-N // m) > 1, "the case must have more than one chunk"
    full = CB.conv_weight_grad(x, g, (kh, kw), s, p, d, tf32=tf32)
    acc = None
    for i in range(0, N, m):
        part = CB.conv_weight_grad(x[i:i + m], g[i:i + m], (kh, kw), s, p, d, tf32=tf32)
        acc = part if acc is None else acc + part
    assert torch.equal(full, acc)
    assert torch.equal(full, CB.conv_weight_grad(x, g, (kh, kw), s, p, d, tf32=tf32))
    if mode == torch.float32:
        ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
        assert _rel(full, ref) < TOL[mode] * max(1, N * case[3])
    assert CB.wgrad_images(torch.float32, tf32, (C, O, kh, kw, s, OH, OW)) == m


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("cl", ["1", "0"])
def test_passes_keep_the_bits_and_a_wide_batch_matches_float64(mode, cl, monkeypatch):
    """Fails before (no WG_PART_BYTES). 80 images of 46 x 46 run 80 chunks (past the old cap of 64);
    holding 1, 3 or 7 partials per pass gives the bits of holding all 80 (the running float32 sum
    makes the same adds), the result agrees with float64, and repeats are bitwise."""
    monkeypatch.setenv("TRUESTAR_WGRAD_CL", cl)
    case = (80, 4, 6, 46, 46, 3, 3, 1, 1, 1)
    gen = torch.Generator().manual_seed(22)
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    S, _ = CB.wgrad_split(dtype, tf32, 4 * 9, 6, 80 * 46 * 46, (4, 6, 3, 3, 1, 46, 46))
    assert S == 80 > CB.WG_MAX_SPLITS
    one = CB.conv_weight_grad(x, g, (3, 3), s, p, d, tf32=tf32)
    E = 6 * 4 * 9
    for G in (1, 3, 7):
        monkeypatch.setattr(CB, "WG_PART_BYTES", G * 4 * E)
        assert CB.wgrad_pass_chunks(S, E) == G
        assert torch.equal(CB.conv_weight_grad(x, g, (3, 3), s, p, d, tf32=tf32), one), G
    ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
    assert _rel(one, ref) < TOL[mode] * 80 * 46
    assert torch.equal(one, CB.conv_weight_grad(x, g, (3, 3), s, p, d, tf32=tf32))


@needs_gpu
def test_a_pass_that_drops_the_running_sum_is_caught(monkeypatch):
    """Planted: with one partial per pass, a sum pass that restarts from its own partial instead of
    the running sum (every pass FIRST) keeps only the last image; the step's float64 first call
    check refuses it, and the same program without the plant then passes."""
    from truestar.compiler import ProgramMismatchError, compile_program
    monkeypatch.setenv("TRUESTAR_NATIVE_CONV_GRAD", "1")
    op, shapes, attrs = GRAD_PROGS["wgrad_long"]
    E = 16 * 16 * 9
    monkeypatch.setattr(CB, "WG_PART_BYTES", 4 * E)
    gen = torch.Generator().manual_seed(23)
    inputs = [torch.randn(*s, generator=gen).cuda() for s in shapes]
    real = CB._ordered_sum

    class Restart:
        def __getitem__(self, grid):
            def launch(*a, **k):
                k["FIRST"] = True
                return real[grid](*a, **k)
            return launch
    monkeypatch.setattr(CB, "_ordered_sum", Restart())
    bad = compile_program(_grad_prog(op, shapes, **attrs), "cuda")
    with pytest.raises(ProgramMismatchError) as e:
        bad(inputs)
    assert e.value.op == op
    monkeypatch.setattr(CB, "_ordered_sum", real)
    cp = compile_program(_grad_prog(op, shapes, **attrs), "cuda")
    cp(inputs)
    assert cp.verified


# ----------------------------------------------------------------------------- launch path

def _count_jit_runs(monkeypatch):
    """Counts launches that go through Triton's JIT run (argument binding, cache lookup)."""
    from triton.runtime import jit
    real = jit.JITFunction.run
    n = [0]

    def run(self, *a, **k):
        n[0] += 1
        return real(self, *a, **k)
    monkeypatch.setattr(jit.JITFunction, "run", run)
    return n


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("case", [CASES[1], CASES[2], CASES[3], CASES[7]])
def test_a_repeat_call_launches_cached_binaries_with_the_same_bits(case, mode, monkeypatch):
    """Fails before (every launch bound its arguments through Triton's JIT run, most of a small
    layer's time): a second call with the same shapes launches the binaries the first one found,
    with no JIT run, and gives the same bits for both gradients and both input gradient kernels."""
    gen = torch.Generator().manual_seed(31)
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    if CB._pair(d) != (1, 1):
        pytest.skip("dilated")
    calls = [lambda: CB.conv_weight_grad(x, g, w.shape[2:], s, p, d, tf32=tf32),
             lambda: CB.conv_input_grad(g, w, x.shape[2:], s, p, d, tf32=tf32),
             lambda: CB.conv_input_grad(g, w, x.shape[2:], s, p, d, tf32=tf32, impl="residue")]
    first = [f() for f in calls]
    n = _count_jit_runs(monkeypatch)
    again = [f() for f in calls]
    assert n[0] == 0, n[0]
    for a, b in zip(first, again):
        assert torch.equal(a, b)
    # new pointers (other buffers, same shapes and alignment) hit the same binaries and follow them
    x2, g2, w2 = (t.clone() * 2 for t in (x, g, w))
    out = CB.conv_weight_grad(x2, g2, w.shape[2:], s, p, d, tf32=tf32)
    assert n[0] == 0
    want = first[0] * 4 if dtype == torch.float32 else None
    if want is not None:
        assert torch.equal(out, want)       # power of two scaling is exact in float32


@needs_gpu
def test_a_launch_hook_keeps_tritons_own_launch(monkeypatch):
    """With a Triton launch hook set (a profiler), every launch goes through Triton's JIT run, so the
    hook sees it; the bits do not change."""
    from triton import knobs
    gen = torch.Generator().manual_seed(32)
    x, g, w = _data(CASES[1], torch.float32, gen)
    base = CB.conv_weight_grad(x, g, (3, 3), 2, 1)
    seen = []
    knobs.runtime.launch_enter_hook.add(seen.append)
    try:
        n = _count_jit_runs(monkeypatch)
        out = CB.conv_weight_grad(x, g, (3, 3), 2, 1)
    finally:
        knobs.runtime.launch_enter_hook.remove(seen.append)
    assert n[0] > 0 and len(seen) == n[0]
    assert torch.equal(out, base)


@needs_gpu
def test_a_one_chunk_16_bit_weight_grad_is_one_launch_with_the_bits_of_its_float32_sum(monkeypatch):
    """Fails before (a 16 bit weight gradient always wrote a float32 partial and ran the ordered sum
    to round it): with one chunk (S = 1) and one tap the product kernel rounds its float32 sum in the
    store, one launch per call, and the result is bitwise that float32 sum rounded to bfloat16."""
    key = (256, 512, 1, 1, 2, 7, 7)
    assert CB.wgrad_split(torch.bfloat16, False, 256, 512, 8 * 49, key)[0] == 1
    gen = torch.Generator(device="cuda").manual_seed(33)
    x = torch.randn(8, 256, 14, 14, device="cuda", generator=gen).bfloat16()
    g = torch.randn(8, 512, 7, 7, device="cuda", generator=gen).bfloat16()
    real = CB._wgrad_cl_kernel
    seen = {}

    class Into32:
        """Runs the product kernel into a float32 buffer of the output's shape instead."""

        def __getitem__(self, grid):
            def launch(*a, **k):
                seen["f32"] = torch.empty(a[2].shape, dtype=torch.float32, device="cuda")
                return real[grid](a[0], a[1], seen["f32"], *a[3:], **k)
            return launch
    sums = _Count(CB._ordered_sum)
    monkeypatch.setattr(CB, "_ordered_sum", sums)
    out = CB.conv_weight_grad(x, g, (1, 1), 2, 0)
    assert sums.n == 0 and out.dtype == torch.bfloat16
    monkeypatch.setattr(CB, "_wgrad_cl_kernel", Into32())
    CB.conv_weight_grad(x, g, (1, 1), 2, 0)
    assert torch.equal(out, seen["f32"].to(torch.bfloat16))


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("N", [16, 3])
def test_per_tap_partials_are_tap_major_and_reordered_with_the_same_bits(dtype, N, monkeypatch):
    """Fails before (the per tap kernel stored its tile KH KW apart in the [O, C, KH, KW] order, the
    stores of a 3 x 3 layer half its time): the product kernel writes [KH KW, O, C] partials and the
    last pass of the ordered sum (_ordered_sum_taps, one launch) turns them; one chunk (N = 3) keeps
    one partial in x's dtype. The bits are those of the gather kernel (same chunks, same order)."""
    gen = torch.Generator(device="cuda").manual_seed(34)
    x = torch.randn(N, 32, 9, 9, device="cuda", generator=gen).to(dtype)
    g = torch.randn(N, 24, 9, 9, device="cuda", generator=gen).to(dtype)
    monkeypatch.setattr(CB, "WG_FIXED_CHUNK", {k: {} for k in CB.WG_FIXED_CHUNK})
    real = CB._wgrad_cl_kernel
    seen = {}

    class Keep:
        def __getitem__(self, grid):
            def launch(*a, **k):
                r = real[grid](*a, **k)
                seen["part"] = a[2]
                return r
            return launch
    taps = _Count(CB._ordered_sum_taps)
    monkeypatch.setattr(CB, "_ordered_sum_taps", taps)
    monkeypatch.setattr(CB, "_wgrad_cl_kernel", Keep())
    S = CB.wgrad_split(dtype, False, 32 * 9, 24, N * 81, (32, 24, 3, 3, 1, 9, 9))[0]
    out = CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    assert taps.n == 1
    part = seen["part"]
    assert part.dtype == (dtype if S == 1 else torch.float32)
    if S == 1:
        assert torch.equal(part.reshape(9, 24, 32).permute(1, 2, 0).reshape(24, 32, 3, 3), out)
    monkeypatch.setattr(CB, "_wgrad_cl_kernel", real)
    monkeypatch.setattr(CB, "WGRAD_CL_MIN_C", 10 ** 6)       # the gather kernel: [O, C, KH, KW] partials
    assert torch.equal(CB.conv_weight_grad(x, g, (3, 3), 1, 1), out)


# ----------------------------------------------------------------------------- per tap operand layouts
# _wgrad_cl_kernel reads both operands through their strides: NCHW in place, or the channels last
# copies a layer's config asks for (wgrad_cl_config). Same chunks and order of k, so the same bits.
LAYOUTS = [(True, True), (False, True), (True, False), (False, False)]


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("case", [CASES[1], CASES[2], CASES[4], CASES[7]])
def test_per_tap_weight_grad_layouts_keep_the_bits(case, mode, monkeypatch):
    """Fails before (the kernel took channels last copies only, no cl_tiles): every operand layout,
    on NCHW, channels last and sliced operands, gives the class default's bits; float64 agrees."""
    gen = torch.Generator().manual_seed(41)
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    monkeypatch.setattr(CB, "WGRAD_CL_MIN_C", 0)
    base = CB.conv_weight_grad(x, g, w.shape[2:], s, p, d, tf32=tf32)
    ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
    assert _rel(base, ref) < TOL[mode] * max(1, case[0] * case[3])
    tile = tuple(CB.WGRAD_CL_TILES[CB._kind(dtype, tf32)])
    # a sliced (non contiguous) x and g: every other image of a doubled batch
    x2 = torch.cat([x, x]).reshape(2, *x.shape).transpose(0, 1).reshape(2 * x.shape[0], *x.shape[1:])[::2]
    g2 = torch.cat([g, g]).reshape(2, *g.shape).transpose(0, 1).reshape(2 * g.shape[0], *g.shape[1:])[::2]
    assert not x2.is_contiguous() and torch.equal(x2, x)
    operands = [(x, g), (x.contiguous(memory_format=torch.channels_last), g.contiguous(memory_format=torch.channels_last)),
                (x2, g2)]
    for lay in LAYOUTS:
        for xa, ga in operands:
            out = CB.conv_weight_grad(xa, ga, w.shape[2:], s, p, d, tf32=tf32, cl_tiles=tile + lay)
            assert torch.equal(out, base), (lay, xa.stride(), ga.stride())


def _plan_of(x, g, ks, s, p):
    CB._PLANS.clear()
    CB.conv_weight_grad(x, g, ks, s, p, 1)
    (plan,) = CB._PLANS.values()
    return plan


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_an_in_place_layer_config_makes_no_copy(dtype):
    """Fails before (every per tap call copied g and x channels last, two copy kernels and their host
    time): resnet18's 1 x 1 stride 2 layers read both operands in place, so the plan's operand preps
    return the operands themselves; a 3 x 3 layer keeps its channels last copies."""
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(2, 128, 28, 28, device="cuda", generator=gen).to(dtype)
    g = torch.randn(2, 256, 14, 14, device="cuda", generator=gen).to(dtype)
    key = (128, 256, 1, 1, 2, 14, 14)
    assert CB.wgrad_cl_config(dtype, False, key)[5:] == (False, False)
    plan = _plan_of(x, g, (1, 1), 2, 0)
    assert not plan.preps and not plan.bufs[1:]
    assert CB._permute_copy not in [r.fn for r in plan.runs]
    assert plan.runs[0].args[:2] == ("a", "b")
    x3 = torch.randn(2, 256, 14, 14, device="cuda", generator=gen).to(dtype)
    g3 = torch.randn(2, 256, 14, 14, device="cuda", generator=gen).to(dtype)
    assert CB.wgrad_cl_config(dtype, False, (256, 256, 3, 3, 1, 14, 14))[5:] == (True, True)
    plan = _plan_of(x3, g3, (3, 3), 1, 1)
    assert plan.runs[0].fn is CB._permute_copy and plan.runs[0].meta["TWO"]     # both copies, one launch
    assert plan.runs[1].args[:2] == ("xc", "gt")
    # channels last operands are read in place: no copy
    plan = _plan_of(x3.contiguous(memory_format=torch.channels_last), g3.contiguous(memory_format=torch.channels_last),
                    (3, 3), 1, 1)
    assert CB._permute_copy not in [r.fn for r in plan.runs] and plan.runs[0].args[:2] == ("a", "b")


def test_per_tap_layer_configs_are_keyed_by_shape_and_dtype_only():
    """WGRAD_CL_LAYER: dtype class -> {(C, O, KH, KW, stride, OH, OW): 7 tuple}; a missing key takes the
    class tile and layout. 16 bit dots need BK >= 16."""
    for kind, table in CB.WGRAD_CL_LAYER.items():
        assert kind in CB._TILES
        for key, t in table.items():
            assert len(key) == 7 and all(isinstance(v, int) for v in key)
            assert len(t) == 7 and all(isinstance(v, int) for v in t[:5]) and all(isinstance(v, bool) for v in t[5:])
            assert t[2] >= 16
    t = CB.wgrad_cl_config(torch.float32, False, (5, 7, 3, 3, 1, 9, 9))
    assert t == tuple(CB.WGRAD_CL_TILES["f32"]) + tuple(CB.WGRAD_CL_LAYOUT["f32"])


def _layer_entries():
    return [(kind, key) for kind, table in sorted(CB.WGRAD_CL_LAYER.items()) for key in sorted(table)]


@needs_gpu
@pytest.mark.parametrize("kind,key", _layer_entries())
def test_per_tap_layer_configs_keep_the_class_defaults_bits(kind, key):
    """Each WGRAD_CL_LAYER entry on its own layer (batch 3: one chunk boundary or more) gives the bits of
    the class tile and layout, so the table moves the speed only."""
    dt, tf32 = {"f32": (torch.float32, False), "tf32": (torch.float32, True), "b16": (torch.bfloat16, False)}[kind]
    C, O, KH, KW, s, OH, OW = key
    p = (KH - 1) // 2
    H = (OH - 1) * s + KH - 2 * p
    gen = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn(3, C, H, H, device="cuda", generator=gen).to(dt)
    g = torch.randn(3, O, OH, OW, device="cuda", generator=gen).to(dt)
    out = CB.conv_weight_grad(x, g, (KH, KW), s, p, 1, tf32=tf32)
    base = CB.conv_weight_grad(x, g, (KH, KW), s, p, 1, tf32=tf32,
                               cl_tiles=tuple(CB.WGRAD_CL_TILES[kind]) + tuple(CB.WGRAD_CL_LAYOUT[kind]))
    assert torch.equal(out, base)


# ----------------------------------------------------------------------------- one workspace, one copy launch

@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_layout_copies_are_one_exact_launch(dtype):
    """Fails before (each operand copy was a torch permute and contiguous, a dispatch and a kernel
    each, and every buffer its own allocation): a call's layout copies are one _permute_copy launch
    that moves the values exactly, into one workspace allocation; the gradients keep their bits."""
    gen = torch.Generator(device="cuda").manual_seed(44)
    for shape, perm in [((3, 70, 9, 11), (0, 2, 3, 1)), ((70, 33, 3, 3), (2, 3, 0, 1)), ((2, 5, 1, 300), (0, 2, 3, 1))]:
        t = torch.randn(shape, device="cuda", generator=gen).to(dtype)
        for src in (t, t[:, :, :, :].transpose(2, 3).contiguous().transpose(2, 3)):
            want = src.permute(*perm).contiguous()
            dst = torch.empty_like(want)
            st = [src.stride(i) for i in perm]
            ca = CB._copy_args(src, dst, want.shape, st)
            for big in (False, True):
                dst.zero_()
                CB._copy_run([ca], big)({}, (torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream, False))
                assert torch.equal(dst, want)
    # the weight as [KH KW, O C] and two copies in one launch
    w = torch.randn(33, 70, 3, 3, device="cuda", generator=gen).to(dtype)
    g = torch.randn(3, 33, 9, 11, device="cuda", generator=gen).to(dtype)
    wt, gc = torch.empty(3, 3, 33, 70, device="cuda", dtype=dtype), torch.empty(3, 9, 11, 33, device="cuda", dtype=dtype)
    run = CB._copy_run([CB._copy_args(w, wt, (1, 1, 9, 33 * 70), (0, 0, 1, 9)),
                        CB._copy_args(g, gc, (3, 9, 11, 33), (g.stride(0), g.stride(2), g.stride(3), g.stride(1)))], False)
    run({}, (torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream, False))
    assert torch.equal(wt, w.permute(2, 3, 0, 1).contiguous()) and torch.equal(gc, g.permute(0, 2, 3, 1).contiguous())
    # a planned input gradient with both copies: one launch before the product, one workspace
    x = torch.randn(3, 70, 9, 11, device="cuda", generator=gen).to(dtype)
    CB._PLANS.clear()
    a = CB.conv_input_grad(g, w, x.shape[2:], 1, 1, 1, tiles=(64, 64, 16, 4, 3, False, False, True))
    (plan,) = CB._PLANS.values()
    assert plan.runs[0].fn is CB._permute_copy and plan.runs[0].meta["TWO"] and not plan.preps
    assert [nm for nm, _, _ in plan.bufs] == ["wt", "gc"]
    b = CB.conv_input_grad(g, w, x.shape[2:], 1, 1, 1, tiles=(64, 64, 16, 4, 3, False, False, False))
    assert torch.equal(a, b)
    ref = _ref(x, g, w, 1, 1, 1, [True, False, False])[0]
    assert _rel(a, ref) < TOL[dtype] * 30


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
def test_gather_weight_grad_reads_g_in_place_with_the_same_bits(mode):
    """Fails before (the gather kernel always read a channels last copy of g): with g in place (a
    tiles 6th entry, or WGRAD_GATHER_G_IN_PLACE: resnet18's TF32 stem) it gives the copy's bits."""
    gen = torch.Generator().manual_seed(45)
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    case = CASES[3]                       # 3 channels, 7 x 7 stride 2: the gather kernel
    x, g, w = _data(case, dtype, gen)
    s, p, d = case[7:]
    t = tuple(CB.wgrad_tiles(dtype, tf32))
    cp = CB.conv_weight_grad(x, g, (7, 7), s, p, d, tf32=tf32, tiles=t + (False,))
    inp = CB.conv_weight_grad(x, g, (7, 7), s, p, d, tf32=tf32, tiles=t + (True,))
    assert torch.equal(cp, inp)
    assert torch.equal(CB.conv_weight_grad(x, g, (7, 7), s, p, d, tf32=tf32), cp)
    ref = _ref(x, g, w, s, p, d, [False, True, False])[1]
    assert _rel(inp, ref) < TOL[mode] * case[0] * case[3]
    assert CB.wgrad_gather_g_in_place(torch.float32, True, (3, 64, 7, 7, 2, 112, 112))
    assert not CB.wgrad_gather_g_in_place(torch.float32, False, (3, 64, 7, 7, 2, 112, 112))


@needs_gpu
def test_a_repeat_call_skips_the_launcher_wrapper(monkeypatch):
    """Fails before (every cached launch went through CudaLauncher.__call__, which builds two scratch
    allocators per launch): a repeat call of kernels without scratch calls the C launch directly;
    the bits are the same."""
    from triton.backends.nvidia import driver as nvd
    gen = torch.Generator().manual_seed(46)
    x, g, w = _data(CASES[7], torch.bfloat16, gen)
    calls = [lambda: CB.conv_weight_grad(x, g, (3, 3), 1, 1), lambda: CB.conv_input_grad(g, w, x.shape[2:], 1, 1)]
    first = [f() for f in calls]
    real = nvd.CudaLauncher.__call__
    n = [0]

    def counted(self, *a, **k):
        n[0] += 1
        return real(self, *a, **k)
    monkeypatch.setattr(nvd.CudaLauncher, "__call__", counted)
    again = [f() for f in calls]
    assert n[0] == 0
    for a, b in zip(first, again):
        assert torch.equal(a, b)


# ----------------------------------------------------------------------------- per image k blocks
# WG_IMAGE_BLOCKS: the per tap kernel's k blocks start at every image's first pixel (IMG), so an NCHW
# cotangent is read in place with loads contiguous along k (FLAT_G). A bits rule per layer key and dtype
# (like the chunk's m); every config gives the same bits on it.
IMG_KEY = (32, 24, 3, 3, 1, 13, 13)          # 169 pixels: no BK divides an image, the last block is masked


def _img_data(dtype, N=5, seed=47):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(N, 32, 13, 13, device="cuda", generator=gen).to(dtype)
    g = torch.randn(N, 24, 13, 13, device="cuda", generator=gen).to(dtype)
    return x, g


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
def test_per_image_blocks_keep_the_bits_of_every_config_and_the_image_groups(mode, monkeypatch):
    """Fails before (no IMG: the blocks ran from the chunk's first k across image boundaries, and an
    NCHW cotangent was read with one address per k): on a layer in WG_IMAGE_BLOCKS every tile, stage
    count and operand layout, on NCHW, channels last and sliced operands, gives one set of bits; a
    float32 or TF32 result is the left to right sum of its image groups' results; float64 agrees."""
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    kind = CB._kind(dtype, tf32)
    monkeypatch.setattr(CB, "WG_IMAGE_BLOCKS", {kind: {IMG_KEY}})
    monkeypatch.setattr(CB, "WG_FIXED_CHUNK", {kind: {IMG_KEY: 2}})
    assert CB.wgrad_image_blocks(dtype, tf32, IMG_KEY) and CB.wgrad_images(dtype, tf32, IMG_KEY) == 2
    x, g = _img_data(dtype)
    base = CB.conv_weight_grad(x, g, (3, 3), 1, 1, tf32=tf32)
    x2 = torch.stack([x, x], 2).flatten(1, 2)[:, ::2]
    g2 = torch.stack([g, g], 2).flatten(1, 2)[:, ::2]
    assert not x2.is_contiguous() and torch.equal(x2, x)
    operands = [(x, g), (x.contiguous(memory_format=torch.channels_last), g.contiguous(memory_format=torch.channels_last)),
                (x2, g2)]
    tiles = [(64, 64, 32, 4, 3), (32, 32, 16, 4, 2), (128, 64, 32, 8, 3), (64, 128, 32, 8, 4)]
    for t in tiles:
        for lay in LAYOUTS:
            for xa, ga in operands:
                out = CB.conv_weight_grad(xa, ga, (3, 3), 1, 1, tf32=tf32, cl_tiles=t + lay)
                assert torch.equal(out, base), (t, lay, xa.stride(), ga.stride())
    w = torch.empty(24, 32, 3, 3, device="cuda", dtype=dtype)
    ref = _ref(x, g, w, 1, 1, 1, [False, True, False])[1]
    assert _rel(base, ref) < TOL[mode] * 5 * 13
    if dtype == torch.float32:
        acc = None
        for i in range(0, 5, 2):
            part = CB.conv_weight_grad(x[i:i + 2], g[i:i + 2], (3, 3), 1, 1, tf32=tf32)
            acc = part if acc is None else acc + part
        assert torch.equal(base, acc)
    assert torch.equal(base, CB.conv_weight_grad(x, g, (3, 3), 1, 1, tf32=tf32))


@needs_gpu
def test_float32_per_image_blocks_have_the_bits_of_the_chunk_blocks(monkeypatch):
    """An IEEE float32 dot adds its products one k after another, so where its blocks start does not
    move a bit: IMG on and off give the same float32 weight gradient (TF32 and 16 bit dots round per
    block, which is why WG_IMAGE_BLOCKS is part of their bits rule)."""
    x, g = _img_data(torch.float32)
    t = (64, 64, 32, 4, 3, True, True)
    off = CB.conv_weight_grad(x, g, (3, 3), 1, 1, cl_tiles=t + (False,))
    on = CB.conv_weight_grad(x, g, (3, 3), 1, 1, cl_tiles=t + (True,))
    assert torch.equal(on, off)


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_per_image_blocks_read_an_nchw_cotangent_in_place(dtype, monkeypatch):
    """Fails before (an in place NCHW cotangent decoded n, i, j per k): with IMG and a config that
    keeps g in place the plan copies x only, and the kernel takes the flat address n sgn + p."""
    kind = CB._kind(dtype, False)
    monkeypatch.setattr(CB, "WG_IMAGE_BLOCKS", {kind: {IMG_KEY}})
    monkeypatch.setattr(CB, "WGRAD_CL_LAYER", {kind: {IMG_KEY: (64, 64, 32, 4, 3, False, True)}})
    x, g = _img_data(dtype)
    plan = _plan_of(x, g, (3, 3), 1, 1)
    assert [nm for nm, _, _ in plan.bufs if nm in ("gt", "xc")] == ["xc"]
    (run,) = [r for r in plan.runs if r.fn is CB._wgrad_cl_kernel]
    assert run.meta["IMG"] and run.meta["FLAT_G"] and run.args[:2] == ("xc", "b")
    assert run.args[9:11] == (5, CB.wgrad_images(dtype, False, IMG_KEY))     # KTOT = N, CHUNK = m (images)
    out = CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    assert torch.equal(out, CB.conv_weight_grad(x, g, (3, 3), 1, 1, cl_tiles=(64, 64, 32, 4, 3, True, True)))



def test_image_block_layers_are_keyed_by_shape_and_dtype_only():
    """Fails before (no WG_IMAGE_BLOCKS): the r2 L40S entries, keyed by (C, O, KH, KW, stride, OH, OW)
    per dtype class, with no batch, GPU or timing input; resnet18's TF32 l2_3x3 blocks per image and reads
    its NCHW cotangent in place, a key not in the table keeps the chunk blocks."""
    import inspect
    assert list(inspect.signature(CB.wgrad_image_blocks).parameters) == ["dtype", "tf32", "key"]
    for kind, keys in CB.WG_IMAGE_BLOCKS.items():
        assert kind in CB._TILES
        for key in keys:
            assert len(key) == 7 and all(isinstance(v, int) for v in key) and key[0] >= CB.WGRAD_CL_MIN_C
    l2 = (128, 128, 3, 3, 1, 28, 28)
    assert CB.wgrad_image_blocks(torch.float32, True, l2) and CB.wgrad_image_blocks(torch.float32, True, list(l2))
    assert CB.wgrad_cl_config(torch.float32, True, l2)[5:] == (False, True)
    assert not CB.wgrad_image_blocks(torch.float32, True, (5, 7, 3, 3, 1, 9, 9))
    assert not CB.wgrad_image_blocks(torch.float32, True, None)


# ----------------------------------------------------------------------------- the turned gather kernel
STEM_KEY = (3, 64, 7, 7, 2, 112, 112)


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
def test_the_turned_gather_kernel_has_the_gather_kernels_bits(mode, monkeypatch):
    """Fails before (no _wgrad_gt_kernel): with the cotangent as A read in place and x gathered as B,
    on one image chunks (m = 1, OH OW = 529 that no BK divides) and on m = 4 chunks of 16 x 16 images (BK
    divides 256), every tile gives the gather kernel's bits; where its blocks would differ (m = 4, 529
    pixels) the plan keeps the gather kernel."""
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    gen = torch.Generator(device="cuda").manual_seed(48)
    for (N, H, m) in ((3, 46, 1), (9, 32, 4)):
        x = torch.randn(N, 3, H, H, device="cuda", generator=gen).to(dtype)
        OH = (H + 6 - 7) // 2 + 1
        g = torch.randn(N, 16, OH, OH, device="cuda", generator=gen).to(dtype)
        gather = CB.conv_weight_grad(x, g, (7, 7), 2, 3, tf32=tf32, tiles=tuple(CB.wgrad_tiles(dtype, tf32)), chunk_images=m)
        for t in ((64, 16, 32, 4, 3), (16, 32, 32, 4, 2), (32, 64, 16, 8, 3)):
            out = CB.conv_weight_grad(x, g, (7, 7), 2, 3, tf32=tf32, tiles=t + (True, True), chunk_images=m)
            assert torch.equal(out, gather), (N, H, t)
        w = torch.empty(16, 3, 7, 7, device="cuda", dtype=dtype)
        ref = _ref(x, g, w, 2, 3, 1, [False, True, False])[1]
        assert _rel(gather, ref) < TOL[mode] * N * H
    # m = 4 on 529 pixels: the turned kernel's per image blocks are not the gather kernel's, so not taken
    x = torch.randn(9, 3, 46, 46, device="cuda", generator=gen).to(dtype)
    g = torch.randn(9, 16, 23, 23, device="cuda", generator=gen).to(dtype)
    CB._PLANS.clear()
    CB.conv_weight_grad(x, g, (7, 7), 2, 3, tf32=tf32, tiles=(64, 16, 32, 4, 3, True, True), chunk_images=4)
    (plan,) = CB._PLANS.values()
    assert CB._wgrad_gt_kernel not in [r.fn for r in plan.runs] and CB._wgrad_kernel in [r.fn for r in plan.runs]


@needs_gpu
@pytest.mark.parametrize("mode", ["tf32", torch.bfloat16])
def test_resnet18s_stem_runs_the_turned_kernel_with_g_in_place(mode):
    """Fails before (the bfloat16 stem copied g channels last for the gather kernel, 0.31 ms a call on
    the L40S; TF32 read it in place there at 0.28): WGRAD_GATHER_T sends resnet18's stem to the turned
    kernel, g read in place (no copy, no conversion), one chunk per image; the bits are the gather
    kernel's on the same call."""
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    assert CB.wgrad_gather_t_config(dtype, tf32, STEM_KEY) is not None
    assert CB.wgrad_gather_t_config(torch.float32, False, STEM_KEY) is None
    assert CB.wgrad_images(dtype, tf32, STEM_KEY) == 1
    gen = torch.Generator(device="cuda").manual_seed(49)
    x = torch.randn(2, 3, 224, 224, device="cuda", generator=gen).to(dtype)
    g = torch.randn(2, 64, 112, 112, device="cuda", generator=gen).to(dtype)
    CB._PLANS.clear()
    out = CB.conv_weight_grad(x, g, (7, 7), 2, 3, tf32=tf32)
    (plan,) = CB._PLANS.values()
    fns = [r.fn for r in plan.runs]
    assert CB._wgrad_gt_kernel in fns and CB._permute_copy not in fns and CB._wgrad_kernel not in fns
    run = plan.runs[fns.index(CB._wgrad_gt_kernel)]
    assert run.args[1] == "gt" and run.meta["FLAT_G"]
    assert [nm for nm, _, _ in plan.bufs] == ["part"]
    gather = CB.conv_weight_grad(x, g, (7, 7), 2, 3, tf32=tf32, tiles=tuple(CB.wgrad_tiles(dtype, tf32, STEM_KEY)))
    assert torch.equal(out, gather)
    shape, dt, ws = CB.output_and_workspace("conv2d_weight_grad", x, g, (7, 7), 2, 3, 1, tf32=tf32)
    assert ws == [2 * 64 * 3 * 49 * 4]          # the float32 partials only: no cotangent copy


@needs_gpu
def test_the_output_is_allocated_after_a_product_kernel_that_runs_ahead_of_it(monkeypatch):
    """Fails before (the output was the first allocation of every call): a per tap weight gradient
    launches its layout copy and its product kernel, then allocates the output, then runs the ordered
    sum into it; an input gradient, whose first launch that takes the output follows only a layout
    copy, still allocates the output first. The bits are those of the plain calls."""
    x, g = _img_data(torch.float32, N=3)
    w = torch.randn(24, 32, 3, 3, device="cuda")
    want = CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    want_dx = CB.conv_input_grad(g, w, x.shape[2:], 1, 1, tiles=(64, 64, 16, 4, 3, False, False, True))
    order = []

    class Rec:
        def __init__(self, real, name):
            self.real, self.name = real, name

        def __getitem__(self, grid):
            def launch(*a, **k):
                order.append(self.name)
                return self.real[grid](*a, **k)
            return launch
    for nm in ("_permute_copy", "_wgrad_cl_kernel", "_ordered_sum_taps", "_dgrad_fwd_kernel"):
        monkeypatch.setattr(CB, nm, Rec(getattr(CB, nm), nm))
    real_empty = torch.empty

    def empty(*a, **k):
        shape = tuple(a[0]) if a and isinstance(a[0], (tuple, list, torch.Size)) else a
        order.append(("empty", shape))
        return real_empty(*a, **k)
    monkeypatch.setattr(torch, "empty", empty)
    out = CB.conv_weight_grad(x, g, (3, 3), 1, 1)
    wg_order, order[:] = list(order), []
    dx = CB.conv_input_grad(g, w, x.shape[2:], 1, 1, tiles=(64, 64, 16, 4, 3, False, False, True))
    monkeypatch.setattr(torch, "empty", real_empty)
    nm = lambda o, oshape: o if isinstance(o, str) else ("out" if o[1] == oshape else "ws")   # noqa: E731
    assert [nm(o, (24, 32, 3, 3)) for o in wg_order] == ["ws", "_permute_copy", "_wgrad_cl_kernel", "out",
                                                          "_ordered_sum_taps"], wg_order
    assert [nm(o, (3, 32, 13, 13)) for o in order] == ["out", "ws", "_permute_copy", "_dgrad_fwd_kernel"], order
    assert torch.equal(out, want) and torch.equal(dx, want_dx)


# ------------------------------------------------- mixed precision (mixed=True) and portable tensor cores


def _grad_node(op, dtypes):
    """A convolution gradient node of a 3 x 3 stride 1 layer with operands and result declared in ``dtypes``."""
    from types import SimpleNamespace as NS
    x, g, w = (2, 8, 8, 8), (2, 8, 8, 8), (8, 8, 3, 3)
    shapes = (x, g, w) if op == "conv2d_weight_grad" else (g, w, x)
    vals = [NS(type=NS(dtype=d, shape=s)) for d, s in zip(dtypes, shapes)]
    attrs = dict(stride=1, padding=1, dilation=1, groups=1)
    attrs.update(kernel_size=[3, 3]) if op == "conv2d_weight_grad" else attrs.update(input_size=[8, 8])
    return NS(op=op, inputs=tuple(vals[:2]), output=vals[2], attrs=attrs)


@pytest.mark.parametrize("op", ["conv2d_weight_grad", "conv2d_input_grad"])
def test_mixed_precision_takes_the_native_kernel_and_portable_tensor_cores_keep_the_rule(op, monkeypatch):
    """CPU side of the rule. Fails before (mixed=True was refused outright): a mixed program's 16 bit
    gradient, and its float32 island one, run the native kernel; operands stored in two dtypes, and
    portable tensor cores (same_bits included, mixed or not), keep the kernel rule."""
    import types
    from truestar.compiler.lower import Options, conv_grad_native
    monkeypatch.delenv("TRUESTAR_NATIVE_CONV_GRAD", raising=False)
    if CB.triton is None:
        # a CPU box without Triton: native_reason answers "Triton is not installed" before the rule
        # under test; a stand in module lets the rule itself be checked on such a box too
        monkeypatch.setattr(CB, "triton", types.ModuleType("triton"))
    bf, f32 = torch.bfloat16, torch.float32
    mixed = Options(device="cuda", dtype="bfloat16", mixed=True)
    assert conv_grad_native(_grad_node(op, (bf, bf, bf)), mixed) is None
    assert conv_grad_native(_grad_node(op, (f32, f32, f32)), mixed) is None        # a float32 island
    assert conv_grad_native(_grad_node(op, (torch.float16, bf, bf)), mixed) is None  # both stored bfloat16
    why = conv_grad_native(_grad_node(op, (bf, f32, f32)), mixed)
    assert why is not None and "bfloat16 and float32" in why and "kernel rule" in why
    for kw in (dict(mixed=True), dict(mixed=False), dict(mixed=True, same_bits=True)):
        portable = Options(device="cuda", dtype="bfloat16", portable_tensor_cores=True, **kw)
        why = conv_grad_native(_grad_node(op, (bf, bf, bf)), portable)
        assert why is not None and "portable tensor cores" in why


def _amp_conv_step(opt="sgd"):
    import copy
    from torch import nn
    from torch.export import Dim
    from truestar import ir, train as T
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                          nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
                          nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))
    prog = ir.import_module(copy.deepcopy(model).eval(), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    o = T.SGD(1e-2, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
    return T.build_train_step(prog, T.CrossEntropy(), o, params=model, amp=T.AutocastPolicy.cuda(torch.bfloat16))


def _amp_batches(k=3):
    g = torch.Generator().manual_seed(7)
    return [(torch.randn(8, 3, 16, 16, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(k)]


def _conv_impls(cs):
    return sorted(e["impl"] for e in cs.cp.report.library if "conv2d_" in e["impl"])


@needs_gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_a_mixed_precision_conv_train_step_runs_the_native_kernels(opt, monkeypatch):
    """Fails before (the bfloat16 autocast step lowered every convolution gradient to its kernel
    rule): the compiled mixed precision step runs its three weight gradients and two input gradients
    on conv_bwd.py's kernels with bfloat16 operands, passes every first call float64 check and the
    end to end bars of the declared precision (TS1480) on every verified call, and gives the same
    bits run to run and in a second compile."""
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.delenv("TRUESTAR_NATIVE_CONV_GRAD", raising=False)
    runs = []
    for _ in range(2):
        cs = CompiledTrainStep(_amp_conv_step(opt), "cuda", verify="all")
        losses = [cs(x.cuda(), y.cuda(), lr=1e-2)[0].item() for x, y in _amp_batches()]
        runs.append((cs, losses))
    (a, la), (b, lb) = runs
    impls = _conv_impls(a)
    assert impls.count("truestar conv2d_weight_grad (triton implicit GEMM, compiler/conv_bwd.py)") == 3, impls
    assert impls.count("truestar conv2d_input_grad (triton implicit GEMM, compiler/conv_bwd.py)") == 2, impls
    assert a.cp.verified and a.cp.report.fallbacks == []
    assert a.cp.mixed_bounds and all(bd is None or bd["error"] <= bd["bar"] for bd in a.cp.mixed_bounds)
    assert la == lb
    sa, sb = a.carried_state(), b.carried_state()
    for n, t in sa.items():
        w = {2: torch.int16, 4: torch.int32, 8: torch.int64}.get(t.element_size()) if t.dtype.is_floating_point else None
        assert torch.equal(t.view(w), sb[n].view(w)) if w else torch.equal(t, sb[n]), n


@needs_gpu
def test_a_mixed_precision_native_conv_gradient_matches_float64_within_its_bar():
    """The native kernel's gradients of the bfloat16 step's own operands, against the float64
    convolution gradient of the same bfloat16 values: bfloat16 operands, float32 accumulation, one
    rounding to bfloat16 (well within the step check's bar), and bitwise repeatable."""
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(8, 16, 16, 16, generator=gen).to(torch.bfloat16).cuda()
    w = torch.randn(32, 16, 3, 3, generator=gen).to(torch.bfloat16).cuda()
    g = torch.randn(8, 32, 8, 8, generator=gen).to(torch.bfloat16).cuda()
    wg = CB.conv_weight_grad(x, g, (3, 3), 2, 1)
    dx = CB.conv_input_grad(g, w, (16, 16), 2, 1)
    assert wg.dtype == dx.dtype == torch.bfloat16
    ref = torch.ops.aten.convolution_backward(g.double(), x.double(), w.double(), None, [2, 2], [1, 1], [1, 1],
                                              False, [0, 0], 1, [True, True, False])
    for got, want in ((dx, ref[0]), (wg, ref[1])):
        # one bfloat16 rounding of a float32 sum: half an ulp of bfloat16 (2**-9) plus float32 noise
        err = ((got.double() - want).abs() / want.abs().clamp_min(want.abs().max() * 1e-3)).max().item()
        assert err <= 2.0 ** -8, err
    assert torch.equal(wg, CB.conv_weight_grad(x, g, (3, 3), 2, 1))
    assert torch.equal(dx, CB.conv_input_grad(g, w, (16, 16), 2, 1))


@needs_gpu
def test_a_portable_mixed_precision_conv_train_step_keeps_the_kernel_rules(monkeypatch):
    """Portable tensor cores (the same bits on every GPU) keep every convolution gradient on its
    kernel rule in a mixed precision step too: no native kernel runs."""
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.delenv("TRUESTAR_NATIVE_CONV_GRAD", raising=False)
    cs = CompiledTrainStep(_amp_conv_step(), "cuda", portable_tensor_cores=True)
    x, y = _amp_batches(1)[0]
    cs(x.cuda(), y.cuda(), lr=1e-2)
    assert cs.cp.verified and _conv_impls(cs) == []


@pytest.mark.parametrize("version,on", [("3.6.0", False), ("3.8.0", False), ("3.9.0", True), ("3.10.1", True),
                                        ("4.0.0+git1234", True), ("garbage", False)])
def test_rows_last_follows_the_triton_version(version, on, monkeypatch):
    """Fails before (no rows_last): the conv gradient kernels turn their tie broken loads and stores
    around from Triton 3.9 (its layout tie rule runs a tile's last axis fastest, 3.6 its first);
    TRUESTAR_CONV_ROWS_LAST forces either way, and ROWS_LAST pins it."""
    import types
    monkeypatch.delenv("TRUESTAR_CONV_ROWS_LAST", raising=False)
    monkeypatch.setattr(CB, "ROWS_LAST", None)
    monkeypatch.setattr(CB, "triton", types.SimpleNamespace(__version__=version))
    assert CB.rows_last() is on
    monkeypatch.setenv("TRUESTAR_CONV_ROWS_LAST", "0")
    assert CB.rows_last() is False
    monkeypatch.setenv("TRUESTAR_CONV_ROWS_LAST", "1")
    assert CB.rows_last() is True
    monkeypatch.delenv("TRUESTAR_CONV_ROWS_LAST")
    monkeypatch.setattr(CB, "ROWS_LAST", not on)
    assert CB.rows_last() is (not on)


# (N, C, O, H, kernel, stride, pad): the kernels the rows last switch touches. A stride 2 3 x 3 input
# gradient (column pairs), a stride 1 one (stored over all images), a per tap weight gradient on NCHW
# and channels last operands, resnet18's stem (the turned gather kernel for 16 bit and TF32, the gather
# kernel for float32), and a ragged one
RL_CASES = [
    (4, 32, 32, 14, 3, 1, 1),
    (4, 32, 64, 14, 3, 2, 1),
    (2, 64, 64, 7, 3, 1, 1),
    (2, 3, 64, 64, 7, 2, 3),
    (3, 40, 24, 9, 3, 2, 1),
]


@needs_gpu
@pytest.mark.parametrize("mode", [torch.float32, "tf32", torch.bfloat16])
@pytest.mark.parametrize("case", RL_CASES)
def test_rows_last_kernels_keep_the_bits(case, mode, monkeypatch):
    """Fails before (no RL launch flag): the input and weight gradient plans pass the rows last switch
    to their kernels, set only where a tile is a tie (a gather, a store over all images, an NCHW operand
    read in place), and turned around and plain loads and stores give the same bits on both layouts of
    the operands and on the in place, over all images and default plans (the same elements, the same
    dots), within the float64 bar."""
    N, C, O, H, k, s, p = case
    dtype = torch.float32 if mode == "tf32" else mode
    tf32 = mode == "tf32"
    gen = torch.Generator(device="cuda").manual_seed(61)
    x = torch.randn(N, C, H, H, device="cuda", generator=gen).to(dtype)
    w = torch.randn(O, C, k, k, device="cuda", generator=gen).to(dtype)
    OH = (H + 2 * p - k) // s + 1
    g = torch.randn(N, O, OH, OH, device="cuda", generator=gen).to(dtype)
    monkeypatch.delenv("TRUESTAR_CONV_ROWS_LAST", raising=False)
    cl_kernel = C >= CB.WGRAD_CL_MIN_C
    outs = {}
    for rl in (False, True):
        monkeypatch.setattr(CB, "ROWS_LAST", rl)
        for layout in ("nchw", "cl"):
            xl, gl = (x, g) if layout == "nchw" else (x.to(memory_format=torch.channels_last),
                                                      g.to(memory_format=torch.channels_last))
            CB._PLANS.clear()
            got = [CB.conv_weight_grad(xl, gl, (k, k), s, p, tf32=tf32),
                   CB.conv_input_grad(gl, w, (H, H), s, p, tf32=tf32)]
            if layout == "nchw":
                # NCHW operands read in place by the per tap kernel, and an input gradient over all images
                if cl_kernel:
                    got.append(CB.conv_weight_grad(x, g, (k, k), s, p, tf32=tf32,
                                                   cl_tiles=(32, 32, 32, 4, 2, False, False)))
                got.append(CB.conv_input_grad(g, w, (H, H), s, p, tf32=tf32, across=True))
            runs = [r for plan in CB._PLANS.values() for r in plan.runs if "RL" in r.meta]
            assert runs, (case, layout)
            if not rl:
                assert not any(r.meta["RL"] for r in runs), (case, layout)
            elif layout == "nchw":
                assert any(r.meta["RL"] for r in runs), (case, layout)
            outs[(rl, layout)] = got
    for (rl, layout), got in outs.items():
        for a, b in zip(got, outs[(False, layout)]):
            assert torch.equal(a, b), (rl, layout)
    for layout in ("nchw", "cl"):
        assert torch.equal(outs[(True, layout)][0], outs[(True, "nchw")][0])
    ref = _ref(x, g, w, s, p, 1, [True, True, False])
    for t in (outs[(True, "nchw")][1], outs[(True, "nchw")][-1]):
        assert _rel(t, ref[0]) < TOL[mode] * 16
    for t in [outs[(True, "nchw")][0]] + (outs[(True, "nchw")][2:3] if cl_kernel else []):
        assert _rel(t, ref[1]) < TOL[mode] * max(1, N * H)


class _CountedVersion(str):
    """A version string that counts its split() calls (how often the version is parsed)."""
    splits = 0

    def split(self, *a, **k):
        type(self).splits += 1
        return super().split(*a, **k)


def test_the_triton_version_is_parsed_once(monkeypatch):
    """Fails before (no _TRITON_AT_LEAST: the version string was split and parsed on every call, and a
    plan build asks once per launch it writes): the answer for a version string is kept."""
    import types
    monkeypatch.setattr(CB, "_TRITON_AT_LEAST", {})
    monkeypatch.setattr(_CountedVersion, "splits", 0)
    monkeypatch.setattr(CB, "triton", types.SimpleNamespace(__version__=_CountedVersion("3.9.0")))
    assert [CB._triton_at_least(3, 9) for _ in range(5)] == [True] * 5
    assert _CountedVersion.splits == 1
    monkeypatch.setattr(CB, "triton", types.SimpleNamespace(__version__=_CountedVersion("3.6.0")))
    assert CB._triton_at_least(3, 9) is False


@needs_gpu
def test_a_planned_call_does_not_read_the_rows_last_switch(monkeypatch):
    """Fails before (rows_last() was part of both plan keys: an environment read and a version parse
    on every call, about 1 us of a small layer's host time): the switch is read when a plan is built
    only, and a repeat call gives the same bits."""
    gen = torch.Generator().manual_seed(62)
    x, g, w = _data(CASES[7], torch.bfloat16, gen)
    calls = [lambda: CB.conv_weight_grad(x, g, (3, 3), 1, 1), lambda: CB.conv_input_grad(g, w, x.shape[2:], 1, 1)]
    first = [f() for f in calls]
    real = CB.rows_last
    n = [0]

    def counted():
        n[0] += 1
        return real()
    monkeypatch.setattr(CB, "rows_last", counted)
    again = [f() for f in calls]
    assert n[0] == 0
    for a, b in zip(first, again):
        assert torch.equal(a, b)


@needs_gpu
def test_the_per_tap_kernel_with_rl_0_does_not_spill():
    """Fails before (the per tap chunk loaded its tiles through a called jit helper; that helper's
    inlining debug info moved ptxas's register allocation of the RL 0 kernel to 128 registers and 4
    spills, 12% slower on resnet18's float32 1 x 1 stride 2 weight gradients): the float32 per tap
    kernel compiles without spills, as before RL."""
    gen = torch.Generator(device="cuda").manual_seed(63)
    x = torch.randn(16, 128, 28, 28, device="cuda", generator=gen)
    g = torch.randn(16, 256, 14, 14, device="cuda", generator=gen)
    CB._PLANS.clear()
    CB.conv_weight_grad(x, g, (1, 1), 2, 0)
    torch.cuda.synchronize()
    plan = next(iter(CB._PLANS.values()))
    runs = [r for r in plan.runs if r.fn is CB._wgrad_cl_kernel]
    assert runs and not any(r.meta["RL"] for r in runs)
    # the binaries this plan launches (other specializations in the process may spill: not these)
    kernels = [b[0] for r in runs for b in r.bins.values()]
    assert kernels
    for k in kernels:
        if hasattr(k, "_init_handles"):
            k._init_handles()
        assert k.n_spills == 0, (k.n_regs, k.n_spills)
