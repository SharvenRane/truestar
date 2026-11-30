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
        real = CB.wgrad_plan

        def short(*a):     # one chunk too few: the last terms are never summed
            S, chunk = real(*a)
            assert S > 1
            return S - 1, chunk
        monkeypatch.setattr(CB, "wgrad_plan", short)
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
TILE_CASES = [(4, 24, 40, 30, 30, 3, 3, 1, 1, 1), (8, 20, 36, 33, 33, 3, 3, 2, 1, 1)]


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
    assert CB.wgrad_plan(C * kh * kw, O, N * OH * OW, 128, 64, 32)[0] > 1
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
