"""Complex values, the FFT, stft and istft in the IR (ir/fft.py, ir/importer_complex.py, docs/IR.md).

Checked against PyTorch in float64:

1. the reference DFT (the ``fft`` op) against torch.fft for lengths 1 to 1024 including primes and
   mixed radix lengths, both directions (bar 1e-13 relative to the largest entry);
2. bitwise determinism: the same result in two runs and with 1 or 4 torch threads;
3. every torch.fft function the importer converts, every stft and istft setting it converts, in the
   default and the core ATen (decomposed) graph, with complex inputs, outputs and buffers;
4. gradients of imported programs against torch.autograd, forward mode against finite differences
   and the dot product test, vmap against the per element loop;
5. the edge cases of abs and angle (zero, signed zero, inf, nan, 1e200), and the refusals;
6. an iSTFT vocoder head in the style of iSTFTNet (Kokoro's decoder ends in one): conv, then
   magnitude exp(x) and phase sin(x), then torch.istft, at Kokoro's n_fft=20, hop=5;
7. the compiled path;
8. the real transform ops and their cheaper lowering, stft and istft of a symbolic length, and the
   float32 accuracy of the stage tables against the stated bound.
"""

import copy
import math
import warnings

import pytest
import torch

import test_forward as tf
from truestar import ir
from truestar.ir import fft as F
from truestar.ir.autodiff import grad
from truestar.ir.core import UnsupportedOpError
from truestar.ir.vmap import vmap

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

F64 = torch.float64
C128 = torch.complex128
VALUE_TOL = 1e-12
DFT_TOL = 1e-13
GRAD_TOL = 1e-10
VMAP_TOL = 1e-12


def _rel(got, want):
    got, want = torch.as_tensor(got).to(torch.complex128), torch.as_tensor(want).to(torch.complex128)
    scale = want.abs().max().item() if want.numel() else 0.0
    err = (got - want).abs().max().item() if want.numel() else 0.0
    return err if scale == 0.0 else err / scale


def _outs(v):
    return [t for t in torch.utils._pytree.tree_leaves(v) if torch.is_tensor(t)]


def _as_ir(t):
    return torch.view_as_real(t.resolve_conj()).contiguous() if t.is_complex() else t


def _as_torch(t, like):
    return torch.view_as_complex(t.contiguous()) if like.is_complex() else t


# ----------------------------------------------------------------------------- 1, 2: the reference DFT


LENGTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 20, 25, 30, 49, 97, 128, 210, 256, 360, 1009, 1024]


@pytest.mark.parametrize("n", LENGTHS)
def test_reference_dft_matches_torch_fft(n):
    z = torch.randn(3, n, dtype=C128, generator=torch.Generator().manual_seed(n))
    assert _rel(F.reference_dft(z), torch.fft.fft(z)) < DFT_TOL
    assert _rel(F.reference_dft(z, inverse=True), torch.fft.ifft(z) * n) < DFT_TOL


def test_quarter_and_half_turn_twiddles_are_exact():
    """A length 4 transform of the unit impulses is exactly 1, -i, -1, i: no 1e-16 residue."""
    eye = torch.eye(4, dtype=C128)
    got = F.reference_dft(eye)
    want = torch.tensor([[(-1j) ** (j * k) for k in range(4)] for j in range(4)], dtype=C128)
    assert torch.equal(torch.view_as_real(got), torch.view_as_real(want))


def _fft_program(n):
    b = ir.Builder("dft")
    x = b.input("x", F64, (4, n, 2))
    return b.build([b.op("fft", x, inverse=False), b.op("fft", x, inverse=True)])


@pytest.mark.parametrize("n", [12, 97, 360])
def test_fft_op_is_bitwise_deterministic_across_runs_and_threads(n):
    prog = _fft_program(n)
    x = torch.randn(4, n, 2, dtype=F64, generator=torch.Generator().manual_seed(1))
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        a = ir.run(prog, x)
        b = ir.run(prog, x)
        torch.set_num_threads(4)
        c = ir.run(prog, x)
    finally:
        torch.set_num_threads(old)
    for p, q, r in zip(a, b, c):
        assert torch.equal(p, q) and torch.equal(p, r)


def test_fft_op_refuses_a_non_pair_input():
    b = ir.Builder("bad")
    x = b.input("x", F64, (4, 3))
    with pytest.raises(ir.ShapeError, match="last dim of 2"):
        b.op("fft", x, inverse=False)


# ----------------------------------------------------------------------------- 3: import


class Fn(torch.nn.Module):
    def __init__(self, fn, buffers=None):
        super().__init__()
        self.fn = fn
        for k, v in (buffers or {}).items():
            self.register_buffer(k, v)

    def forward(self, *xs):
        return self.fn(self, *xs)


def _r(*s, seed=0):
    return torch.randn(*s, dtype=F64, generator=torch.Generator().manual_seed(seed))


def _c(*s, seed=0):
    return torch.randn(*s, dtype=C128, generator=torch.Generator().manual_seed(seed))


HANN16 = torch.hann_window(16, dtype=F64)
HANN12 = torch.hann_window(12, dtype=F64)

CASES = {
    "fft": (lambda m, x: torch.fft.fft(x), [_c(3, 10)]),
    "fft_real_input_n_pad": (lambda m, x: torch.fft.fft(x, n=16, dim=0), [_r(5, 4)]),
    "fft_trim_ortho": (lambda m, x: torch.fft.fft(x, n=6, norm="ortho"), [_c(2, 9)]),
    "ifft_forward_norm": (lambda m, x: torch.fft.ifft(x, norm="forward"), [_c(2, 7)]),
    "rfft": (lambda m, x: torch.fft.rfft(x), [_r(3, 15)]),
    "rfft_n_dim0": (lambda m, x: torch.fft.rfft(x, n=8, dim=0), [_r(5, 3)]),
    "irfft_even": (lambda m, x: torch.fft.irfft(x), [_c(2, 9)]),
    "irfft_odd_n": (lambda m, x: torch.fft.irfft(x, n=11, norm="ortho"), [_c(2, 6)]),
    "irfft_n_shorter": (lambda m, x: torch.fft.irfft(x, n=6), [_c(2, 9)]),
    "fft2": (lambda m, x: torch.fft.fft2(x), [_c(2, 4, 6)]),
    "ifft2_s": (lambda m, x: torch.fft.ifft2(x, s=(3, 8)), [_c(2, 4, 6)]),
    "fftn_dims": (lambda m, x: torch.fft.fftn(x, dim=(0, 2)), [_c(3, 2, 5)]),
    "ifftn": (lambda m, x: torch.fft.ifftn(x), [_c(3, 4, 2)]),
    "rfft2": (lambda m, x: torch.fft.rfft2(x), [_r(2, 6, 8)]),
    "irfft2": (lambda m, x: torch.fft.irfft2(x, s=(6, 8)), [_c(2, 6, 5)]),
    "rfftn": (lambda m, x: torch.fft.rfftn(x, norm="forward"), [_r(3, 4, 5)]),
    "irfftn": (lambda m, x: torch.fft.irfftn(x), [_c(3, 4, 5)]),
    "complex_arith": (lambda m, x, y: (x * y + x / (y + 2) - 3 * x.conj() + (1 + 2j)) * (0.5 - 1j), [_c(3, 4), _c(4, seed=1)]),
    "complex_with_real": (lambda m, x, r: x * r + r - x / r.abs().add(1) + r * 1j, [_c(3, 4), _r(3, 4, seed=1)]),
    "abs_angle_exp_polar": (lambda m, x: (x.abs(), x.angle(), torch.exp(x), torch.polar(x.abs(), x.angle())), [_c(5, 3)]),
    "real_imag_view": (lambda m, x: (x.real, x.imag, torch.view_as_complex(torch.view_as_real(x) * 2)), [_c(2, 3)]),
    "layout_ops": (lambda m, x: torch.cat([x.permute(1, 0)[1:], x.t().flip(0)[:2]], 0).reshape(-1).unsqueeze(0).sum(1), [_c(3, 4)]),
    "complex_buffer": (lambda m, x: torch.fft.ifft(torch.fft.fft(x) * m.h), [_r(2, 8)], {"h": _c(8, seed=3)}),
    "to_complex": (lambda m, x: torch.fft.fft(x.to(C128) + torch.complex(x, -x)), [_r(2, 6)]),
    "real_angle_atan2": (lambda m, x, y: (torch.angle(x), torch.atan2(x, y)), [_r(3, 4), _r(3, 4, seed=1)]),
    "stft_center_reflect": (lambda m, x: torch.stft(x, 16, 4, window=m.w, return_complex=True), [_r(2, 64)], {"w": HANN16}),
    "stft_no_center": (lambda m, x: torch.stft(x, 16, 5, window=m.w, center=False, return_complex=True), [_r(2, 60)], {"w": HANN16}),
    "stft_constant_pad_normalized": (lambda m, x: torch.stft(x, 16, 4, window=m.w, pad_mode="constant", normalized=True,
                                                              return_complex=True), [_r(3, 40)], {"w": HANN16}),
    "stft_short_window_no_window": (lambda m, x: (torch.stft(x, 16, 4, win_length=12, window=m.w, return_complex=True),
                                                  torch.stft(x, 16, 4, return_complex=True)), [_r(1, 50)], {"w": HANN12}),
    "stft_two_sided_1d": (lambda m, x: torch.stft(x, 8, 2, window=torch.hann_window(8, dtype=F64), onesided=False,
                                                  return_complex=True), [_r(30)]),
    "stft_complex_input": (lambda m, x: torch.stft(x, 8, 2, window=torch.hann_window(8, dtype=F64), return_complex=True),
                           [_c(2, 30)]),
    "stft_return_real": (lambda m, x: torch.stft(x, 8, 2, window=torch.hann_window(8, dtype=F64), return_complex=False),
                         [_r(2, 30)]),
    "istft": (lambda m, z: torch.istft(z, 16, 4, window=m.w), [_c(2, 9, 12)], {"w": HANN16}),
    "istft_length_shorter": (lambda m, z: torch.istft(z, 16, 4, window=m.w, length=37), [_c(2, 9, 12)], {"w": HANN16}),
    "istft_no_center_normalized": (lambda m, z: torch.istft(z, 16, 4, window=m.w, center=False, normalized=True),
                                   [_c(9, 12)], {"w": HANN16 + 0.1}),   # no zero at the ends: NOLA holds uncentered
    "istft_short_window_hop3": (lambda m, z: torch.istft(z, 16, 3, win_length=12, window=m.w, length=40),
                                [_c(1, 9, 15)], {"w": HANN12}),
    "stft_roundtrip_magnitude_phase": (lambda m, x: torch.istft(
        torch.polar(*(lambda s: (s.abs(), s.angle()))(torch.stft(x, 16, 4, window=m.w, return_complex=True))),
        16, 4, window=m.w, length=x.shape[-1]), [_r(2, 64)], {"w": HANN16}),
}
NAMES = sorted(CASES)


def _case(name):
    fn, args, *rest = CASES[name]
    return Fn(fn, rest[0] if rest else None), args


_CACHE = {}


def _program(name, decompose):
    key = (name, decompose)
    if key not in _CACHE:
        m, args = _case(name)
        _CACHE[key] = (m, args, ir.import_module(m, tuple(args), decompose=decompose))
    return _CACHE[key]


@pytest.mark.parametrize("decompose", [False, True], ids=["export", "core_aten"])
@pytest.mark.parametrize("name", NAMES)
def test_import_matches_torch_float64(name, decompose):
    m, args, prog = _program(name, decompose)
    with torch.no_grad():
        want = _outs(m(*args))
    got = ir.run(prog, *[_as_ir(a) for a in args])
    assert len(got) == len(want)
    for g, w in zip(got, want):
        g = _as_torch(g, w)
        assert tuple(g.shape) == tuple(w.shape), name
        assert _rel(g, w) < VALUE_TOL, (name, _rel(g, w))


def test_imported_fft_ops_are_listed_in_the_program():
    _, _, prog = _program("stft_roundtrip_magnitude_phase", False)
    counts = prog.op_counts()
    assert counts["rfft"] == counts["irfft"] == 1 and counts["atan2"] >= 1


def test_stft_program_is_bitwise_deterministic():
    _, args, prog = _program("stft_roundtrip_magnitude_phase", False)
    a, b = ir.run(prog, *args), ir.run(prog, *args)
    assert all(torch.equal(p, q) for p, q in zip(a, b))


# ----------------------------------------------------------------------------- 4: transforms


def _float_names(prog, args):
    return [v.name for v, a in zip(prog.inputs, args) if a.is_floating_point() or a.is_complex()]


SMOOTH = [n for n in NAMES if n not in ("abs_angle_exp_polar", "real_angle_atan2", "stft_roundtrip_magnitude_phase")]


@pytest.mark.parametrize("name", NAMES)
def test_gradient_matches_torch_autograd(name):
    m, args, prog = _program(name, False)
    names = _float_names(prog, args)
    leaves = [a.clone().requires_grad_(True) for a in args]
    out0 = _outs(m(*leaves))[0]
    cot = torch.randn(out0.shape, dtype=out0.dtype, generator=torch.Generator().manual_seed(7))
    out0.backward(cot)
    got = ir.run(grad(prog, wrt=names, of=[0], seed="input"), *[_as_ir(a) for a in args], _as_ir(cot))
    got = got[len(prog.outputs):]
    for g, leaf in zip(got, leaves):
        w = leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)
        assert _rel(_as_torch(g, w), w) < GRAD_TOL, (name, _rel(_as_torch(g, w), w))


@pytest.mark.parametrize("name", SMOOTH)
def test_forward_mode_matches_finite_differences_and_reverse_mode(name):
    _, args, prog = _program(name, False)
    ins = [_as_ir(a) for a in args]
    fd, ts, jt, fouts = tf.fd_jvp_error(prog, ins)
    assert fd < tf.FD_TOL, (name, fd)
    assert tf.dot_error(prog, ins, ts, jt, fouts) < tf.DOT_TOL


@pytest.mark.parametrize("name", ["fft2", "irfft_odd_n", "stft_center_reflect", "istft_short_window_hop3",
                                  "abs_angle_exp_polar"])
def test_vmap_equals_the_per_element_loop(name):
    _, args, prog = _program(name, False)
    ins = [_as_ir(a) for a in args]
    gen = torch.Generator().manual_seed(11)
    batched = [torch.stack([a] + [torch.randn(a.shape, generator=gen, dtype=F64) for _ in range(2)]) for a in ins]
    got = ir.run(vmap(prog), *batched)
    per = [ir.run(prog, *[b[k] for b in batched]) for k in range(3)]
    for j, g in enumerate(got):
        assert _rel(g, torch.stack([p[j] for p in per])) < VMAP_TOL


# ----------------------------------------------------------------------------- 5: edge cases, refusals


def test_abs_and_angle_edge_cases_match_torch():
    inf, nan = math.inf, math.nan
    vals = [0j, complex(-0.0, 0.0), complex(-0.0, -0.0), complex(0.0, -0.0), complex(-1.0, -0.0), complex(inf, inf),
            complex(inf, nan), complex(nan, 1.0), complex(1e200, 1e200), complex(3e-320, 4e-320), complex(-1e300, 2.0)]
    z = torch.tensor(vals, dtype=C128)
    m = Fn(lambda m, x: (x.abs(), x.angle()))
    prog = ir.import_module(m, (z,))
    got_abs, got_ang = ir.run(prog, _as_ir(z))
    want_abs, want_ang = z.abs(), z.angle()
    assert torch.equal(got_abs.isnan(), want_abs.isnan()) and torch.equal(got_ang.isnan(), want_ang.isnan())
    ok = ~want_abs.isnan()
    assert torch.allclose(got_abs[ok], want_abs[ok], rtol=1e-15, atol=0)
    ok = ~want_ang.isnan()
    assert torch.equal(got_ang[ok], want_ang[ok])       # atan2 itself: exact, signed zeros included


def test_abs_and_angle_gradient_at_zero_is_zero_like_torch():
    z = torch.zeros(3, dtype=C128)
    m = Fn(lambda m, x: x.abs() + x.angle())
    prog = ir.import_module(m, (z,))
    g = ir.run(grad(prog, wrt=[prog.inputs[0].name], seed="ones"), _as_ir(z))[-1]
    assert torch.equal(g, torch.zeros(3, 2, dtype=F64))


def _istft_builder(**kw):
    b = ir.Builder("istft")
    E = F.builder_ops(b)
    z = b.input("z", F64, (2, 9, 12, 2))
    return F.istft(E, z, 16, 4, window=E.table("w", HANN16, F64), **kw)


def test_istft_refuses_a_two_sided_spectrum():
    with pytest.raises(UnsupportedOpError, match="onesided=False"):
        _istft_builder(onesided=False)


def test_istft_refuses_a_window_that_vanishes_at_a_kept_sample_as_torch_does():
    with pytest.raises(RuntimeError, match="window overlap add min"):
        torch.istft(_c(2, 9, 12), 16, 4, window=HANN16, center=False)
    with pytest.raises(UnsupportedOpError, match="overlap added squared window is 0"):
        _istft_builder(center=False)
    _istft_builder(center=True)


def test_refusals_name_the_op():
    with pytest.raises(UnsupportedOpError, match="istft with return_complex=True is not supported"):
        ir.import_module(Fn(lambda m, z: torch.istft(z, 8, 2, window=torch.hann_window(8, dtype=F64), onesided=False,
                                                     return_complex=True)), (_c(8, 9),))
    with pytest.raises(UnsupportedOpError, match="on complex values"):
        ir.import_module(Fn(lambda m, z: torch.cumsum(z, 0)), (_c(4),))


def test_istft_length_longer_than_the_frames_pads_zeros_like_torch_eager():
    """torch.export cannot trace this setting (torch 2.11's istft reference narrows past the end),
    so the Builder path is checked against eager torch.istft."""
    z = _c(2, 9, 12)
    b = ir.Builder("istft_long")
    E = F.builder_ops(b)
    zi = b.input("z", F64, (2, 9, 12, 2))
    w = E.table("w", HANN16, F64)
    prog = b.build([F.istft(E, zi, 16, 4, window=w, length=60)])
    got = ir.run(prog, _as_ir(z))[0]
    want = torch.istft(z, 16, 4, window=HANN16, length=60)
    assert got.shape == want.shape and _rel(got, want) < VALUE_TOL
    assert torch.equal(got[:, 52:], torch.zeros(2, 8, dtype=F64))


# ----------------------------------------------------------------------------- 6: an iSTFT vocoder head


class ISTFTHead(torch.nn.Module):
    """The last block of an iSTFTNet style vocoder: conv to n_fft + 2 channels, magnitude exp(x) on
    the first n_fft // 2 + 1, phase sin(x) on the rest, complex spectrum, torch.istft."""

    def __init__(self, channels=8, n_fft=20, hop=5):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.post = torch.nn.Conv1d(channels, n_fft + 2, 7, padding=3)
        self.window = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)   # a plain float32 attribute

    def forward(self, x):
        x = self.post(torch.nn.functional.leaky_relu(x, 0.1))
        bins = self.n_fft // 2 + 1
        spec = torch.exp(x[:, :bins, :])
        phase = torch.sin(x[:, bins:, :])
        y = torch.istft(spec * torch.exp(phase * 1j), self.n_fft, self.hop, self.n_fft, window=self.window)
        return y.unsqueeze(-2)


def test_istft_vocoder_head_imports_and_matches_torch_float64():
    torch.manual_seed(0)
    head = ISTFTHead().double()
    x = _r(1, 8, 30)
    prog = ir.import_module(head, (x,))
    assert prog.op_counts()["irfft"] == 1
    got = ir.run(prog, x)[0]
    # torch.istft with a float32 window on float64 data computes its window envelope in float32
    # (measured: 2.8e-8 relative, and a hand written float32 envelope reproduces it bitwise); the IR squares the window's float32 values exactly in float64,
    # which is torch with the same window values held in float64
    ref = copy.deepcopy(head)
    ref.window = head.window.double()
    with torch.no_grad():
        want = ref(x)
        loose = head(x)
    assert _rel(got, want) < VALUE_TOL
    assert 1e-10 < _rel(got, loose) < 1e-6
    # and the gradient of the whole head (conv weights through the istft) against torch.autograd
    tparams = dict(ref.named_parameters())
    names = [p.name for p in prog.params if p.name in tparams]
    assert sorted(names) == ["post.bias", "post.weight"]
    cot = _r(*want.shape, seed=5)
    gs = ir.run(grad(prog, wrt=names, seed="input"), x, cot)[1:]
    ref.zero_grad()
    ref(x).backward(cot)
    for n, g in zip(names, gs):
        assert _rel(g, tparams[n].grad) < GRAD_TOL, n


# ----------------------------------------------------------------------------- 7: the compiled path


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])


@pytest.mark.parametrize("n", [1, 2, 7, 20, 64, 65, 97, 128, 360, 1009, 1024])
def test_lowered_matmul_stages_equal_the_reference_dft(n):
    """The compiler's rewrite of fft (compiler/coverage_rules.py, lower_composites) is the same
    transform: run in float64 it matches the reference to rounding, for small, composite, prime
    and large lengths."""
    from truestar.compiler.coverage_rules import lower_composites

    prog = _fft_program(n)
    x = torch.randn(4, n, 2, dtype=F64, generator=torch.Generator().manual_seed(n))
    low = lower_composites(prog)
    low.verify()
    assert "fft" not in low.op_counts()
    for g, w in zip(ir.run(low, x), ir.run(prog, x)):
        assert _rel(g, w) < 1e-13


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [20, 65, 360, 1009])
def test_compiled_fft_runs_on_kernels_and_is_deterministic(device, n):
    from truestar.compiler import compile_program

    b = ir.Builder("f")
    xv = b.input("x", torch.float32, (4, n, 2))
    prog = b.build([b.op("fft", xv, inverse=False), b.op("fft", xv, inverse=True)])
    cp = compile_program(prog, device=device, dtype="float32")
    assert [f for f in cp.report.fallbacks if "fft" in f["ops"]] == []
    x = torch.randn(4, n, 2, dtype=torch.float32, generator=torch.Generator().manual_seed(n))
    a, b2 = cp([x]), cp([x])
    ref = ir.run(prog, x.double())
    bars = _float32_fft_bars(prog, x, ref)
    for p, q, w, bar in zip(a, b2, ref, bars):
        assert torch.equal(p, q)
        assert _rel(p.cpu().double(), w) <= bar, (_rel(p.cpu().double(), w), bar)


def _ordered_matmul(reverse):
    """A float32 matmul that adds the K terms one at a time, in index order or reversed."""
    def mm(a, b):
        acc = None
        for k in (range(a.shape[-1] - 1, -1, -1) if reverse else range(a.shape[-1])):
            t = a[..., k:k + 1] * b[..., k, :].unsqueeze(-2)
            acc = t if acc is None else acc + t
        return acc
    return mm


FFT_BAR_ORDERS = {"blas": None, "index order": _ordered_matmul(False), "reversed": _ordered_matmul(True)}
FFT_BAR_FACTOR = 4


def _float32_fft_bars(prog, x, ref):
    """Per output, the bar for a compiled float32 transform: FFT_BAR_FACTOR times the largest error
    (max abs over max abs, as _rel) of the same lowered stages evaluated in float32 on the CPU with
    three summation orders of every matmul (BLAS, terms added in index order, reversed).

    Derived as the mixed precision bars are (a multiple of the distance from float64 of the declared
    precision evaluation, compiler/runtime.py _mixed_bars), not a constant: the yardsticks round the
    same tables and the same products, so the bar follows n and the input. The orders bracket how a
    GPU kernel may add the K terms; at n 1009 the index order evaluation gives 1.37e-6, the value the
    Radeon 780M gave, and the reversed order 1.77e-6, so the bar there
    is about 7e-6. The worst case bound (ir/fft.py error_bound, 5.4e-3 at n 1009) is far too wide to
    catch a wrong result and is not used."""
    from truestar.compiler.coverage_rules import lower_composites
    low = lower_composites(prog)
    worst = [0.0] * len(ref)
    for mm in FFT_BAR_ORDERS.values():
        for j, (g, w) in enumerate(zip(_run_float32(low, x, matmul=mm, all_outputs=True), ref)):
            worst[j] = max(worst[j], _rel(g.double(), w))
    return [FFT_BAR_FACTOR * e for e in worst]


def test_the_fft_bar_accepts_the_780m_result_and_refuses_a_planted_1e5_error():
    """n 1009: the index order float32 evaluation (rel 1.37e-6, as on the Radeon 780M) passes; the same
    result with an error of 1e-5 (times the scale of the output) planted in one element is refused."""
    n = 1009
    b = ir.Builder("f")
    xv = b.input("x", torch.float32, (4, n, 2))
    prog = b.build([b.op("fft", xv, inverse=False), b.op("fft", xv, inverse=True)])
    x = torch.randn(4, n, 2, dtype=torch.float32, generator=torch.Generator().manual_seed(n))
    ref = ir.run(prog, x.double())
    bars = _float32_fft_bars(prog, x, ref)
    from truestar.compiler.coverage_rules import lower_composites
    seen = _run_float32(lower_composites(prog), x, matmul=_ordered_matmul(False), all_outputs=True)
    for g, w, bar in zip(seen, ref, bars):
        err = _rel(g.double(), w)
        assert 1.3e-6 < err <= bar < 1e-5, (err, bar)
        bad = g.double().clone()
        bad[2, n // 3, 1] += 1e-5 * w.abs().max().item()
        assert _rel(bad, w) > bar


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_vocoder_head_has_no_fallback(device):
    from truestar.compiler import compile_program

    torch.manual_seed(0)
    head = ISTFTHead().float()
    x = torch.randn(1, 8, 30, generator=torch.Generator().manual_seed(3))
    prog = ir.import_module(head, (x,))
    cp = compile_program(prog, device=device, dtype="float32", allow_fallback=False)
    out = cp([x])[0]
    assert torch.equal(out, cp([x])[0])
    assert _rel(out.cpu().double(), ir.run(prog, x.double())[0]) < 1e-5


def test_compiled_fft_inside_cond_has_no_fallback():
    from truestar.compiler import compile_program

    m = Fn(lambda m, x: torch.cond(x.sum() > 0, lambda x: torch.fft.irfft(torch.fft.rfft(x) * 2, n=8),
                                   lambda x: x * 3, (x,)))
    x = torch.rand(2, 8, generator=torch.Generator().manual_seed(0))
    cp = compile_program(ir.import_module(m, (x,)), device="cpu", dtype="float32", allow_fallback=False)
    assert _rel(cp([x])[0], 2 * x.double()) < 1e-6


def test_exported_program_round_trips():
    from truestar.ir import serialize

    prog = ir.import_module(ISTFTHead().double(), (_r(1, 8, 30),))
    art = serialize.loads(serialize.dumps(prog))
    x = _r(1, 8, 30, seed=2)
    assert torch.equal(ir.run(art.program, x)[0], ir.run(prog, x)[0])


# ----------------------------------------------------------------------------- 8: real transforms, any length, float32


def _real_program(op, n, dtype=F64, lead=(4,)):
    b = ir.Builder("f")
    if op == "fft":
        return b.build([b.op("fft", b.input("x", dtype, lead + (n, 2)), inverse=False)])
    if op == "rfft":
        return b.build([b.op("rfft", b.input("x", dtype, lead + (n,)))])
    return b.build([b.op("irfft", b.input("x", dtype, lead + (n // 2 + 1, 2)), n=n)])


def _real_input(op, n, dtype=F64, lead=(4,)):
    shape = {"fft": (n, 2), "rfft": (n,), "irfft": (n // 2 + 1, 2)}[op]
    return torch.randn(*lead, *shape, dtype=dtype, generator=torch.Generator().manual_seed(n))


REAL_LENGTHS = [1, 2, 3, 7, 20, 64, 65, 66, 97, 128, 130, 360, 1024]


@pytest.mark.parametrize("n", REAL_LENGTHS)
def test_real_ops_match_torch_and_their_lowering_matches_them(n):
    from truestar.compiler.coverage_rules import lower_composites

    x = _real_input("rfft", n)
    z = _real_input("irfft", n)
    want = {"rfft": torch.view_as_real(torch.fft.rfft(x)),
            "irfft": torch.fft.irfft(torch.view_as_complex(z), n=n, norm="forward")}
    for op, arg in (("rfft", x), ("irfft", z)):
        prog = _real_program(op, n)
        got = ir.run(prog, arg)[0]
        assert _rel(got, want[op]) < 1e-13
        low = lower_composites(prog)
        low.verify()
        assert not {"fft", "rfft", "irfft"} & set(low.op_counts())
        assert _rel(ir.run(low, arg)[0], got) < 1e-13


@pytest.mark.parametrize("n", [20, 64, 65, 128])
def test_imaginary_parts_a_real_transform_does_not_have_are_plus_zero_and_ignored(n):
    """angle(-1 + 0i) is pi and angle(-1 - 0i) is -pi, so the sign of that zero is part of the value."""
    from truestar.compiler.coverage_rules import lower_composites

    edges = [0] + ([n // 2] if n % 2 == 0 else [])
    for prog in (_real_program("rfft", n), lower_composites(_real_program("rfft", n))):
        for x in (-torch.ones(4, n, dtype=F64), torch.full((4, n), math.inf, dtype=F64), _real_input("rfft", n)):
            im = ir.run(prog, x)[0][..., edges, 1]
            assert torch.equal(im, torch.zeros_like(im)) and not torch.signbit(im).any()
    z = _real_input("irfft", n)
    bad = z.clone()
    bad[..., edges, 1] = math.nan
    for prog in (_real_program("irfft", n), lower_composites(_real_program("irfft", n))):
        assert torch.equal(ir.run(prog, bad)[0], ir.run(prog, z)[0])


@pytest.mark.parametrize("n", [1, 2, 7, 20, 66, 97])
def test_real_op_gradients_match_torch_autograd(n):
    for op, fn in (("rfft", lambda t: torch.view_as_real(torch.fft.rfft(t))),
                   ("irfft", lambda t: torch.fft.irfft(torch.view_as_complex(t), n=n, norm="forward"))):
        b = ir.Builder("g")
        x = _real_input(op, n)
        xv = b.input("x", F64, tuple(x.shape))
        y = b.op("rfft", xv) if op == "rfft" else b.op("irfft", xv, n=n)
        w = torch.randn(*y.type.shape, dtype=F64, generator=torch.Generator().manual_seed(1))
        prog = b.build([b.op("sum", b.op("mul", y, b.param("w", w)), dims=None, keepdim=False)])
        t = x.clone().requires_grad_()
        (fn(t) * w).sum().backward()
        assert _rel(ir.run(grad(prog, wrt=["x"]), x)[-1], t.grad) < 1e-12


def test_real_transforms_need_smaller_matrices_than_the_complex_form():
    from truestar.compiler.coverage_rules import lower_composites

    def entries(prog):
        low = lower_composites(prog)
        return sum(low.param_data[p.name].numel() for p in low.params if "dft" in p.name)

    assert entries(_real_program("rfft", 20)) == 20 * 22          # the complex matrix has 40 * 40
    assert entries(_real_program("irfft", 20)) == 22 * 20
    assert entries(_real_program("fft", 20)) == 40 * 40


class _Spectro(torch.nn.Module):
    def __init__(self, n_fft, hop, win, center, pad_mode):
        super().__init__()
        self.kw = dict(n_fft=n_fft, hop_length=hop, win_length=win, center=center)
        self.pad_mode = pad_mode
        self.register_buffer("window", torch.hann_window(win, dtype=F64) + 0.1)

    def forward(self, x):
        z = torch.stft(x, window=self.window, return_complex=True, pad_mode=self.pad_mode, **self.kw)
        return torch.view_as_real(z), torch.istft(z * 2, window=self.window, **self.kw)


SYMBOLIC = [(20, 5, 20, True, "reflect"), (16, 4, 12, True, "constant"), (16, 5, 16, True, "replicate"),
            (12, 7, 12, True, "circular"), (16, 4, 16, False, "reflect"), (18, 6, 18, True, "reflect")]


@pytest.mark.parametrize("decompose", [False, True], ids=["export", "core_aten"])
@pytest.mark.parametrize("n_fft,hop,win,center,pad_mode", SYMBOLIC)
def test_stft_and_istft_of_a_symbolic_length_match_torch(n_fft, hop, win, center, pad_mode, decompose):
    m = _Spectro(n_fft, hop, win, center, pad_mode)
    L = torch.export.Dim("L", min=2 * n_fft, max=100000)
    if decompose and pad_mode == "circular":      # torch decomposes it to writes into symbolic slices
        with pytest.raises(UnsupportedOpError, match="slice with symbolic bounds"):
            ir.import_module(m, (_r(2, 64),), dynamic_shapes={"x": {1: L}}, decompose=True)
        return
    prog = ir.import_module(m, (_r(2, 64),), dynamic_shapes={"x": {1: L}}, decompose=decompose)
    assert "L" in prog.symbols
    for length in (2 * n_fft, 2 * n_fft + 1, 64, 101, 237):
        x = _r(2, length, seed=length)
        for g, w in zip(ir.run(prog, x), m(x)):
            assert g.shape == w.shape and _rel(g, w) < VALUE_TOL


@pytest.mark.parametrize("length", [40, 97])
def test_istft_length_with_a_symbolic_frame_count(length):
    b = ir.Builder("i")
    T = ir.symbol("T")
    z = b.input("z", F64, (2, 11, T, 2))
    w = b.param("w", torch.hann_window(20, dtype=F64))
    prog = b.build([F.istft(F.builder_ops(b), z, 20, 5, 20, w, length=length)])
    for frames in (9, 12, 30):
        zz = _c(2, 11, frames, seed=frames)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = torch.istft(zz, 20, 5, 20, torch.hann_window(20, dtype=F64), length=length)
        assert _rel(ir.run(prog, torch.view_as_real(zz))[0], want) < VALUE_TOL


def test_a_signal_too_short_for_its_reflect_padding_fails_the_run():
    m = _Spectro(20, 5, 20, True, "reflect")
    b = ir.Builder("s")
    x = b.input("x", F64, (ir.symbol("L"),))
    prog = b.build([F.stft(F.builder_ops(b), x, 20, 5, 20, b.param("w", m.window), center=True)])
    ir.run(prog, _r(11))
    with pytest.raises(ir.IRError, match="out of range"):
        ir.run(prog, _r(10))       # PyTorch: padding size should be less than the input dimension


def test_symbolic_istft_refuses_a_window_that_vanishes_at_a_kept_sample():
    b = ir.Builder("i")
    z = b.input("z", F64, (11, ir.symbol("T"), 2))
    with pytest.raises(UnsupportedOpError, match="overlap added squared window"):
        F.istft(F.builder_ops(b), z, 20, 5, 20, b.param("w", torch.hann_window(20, dtype=F64)), center=False)


def test_gradient_of_a_symbolic_stft_istft_matches_torch():
    m = _Spectro(16, 4, 16, True, "reflect")

    class Loss(torch.nn.Module):
        def forward(self, x):
            z, y = m(x)
            return (z ** 2).sum() + (y ** 3).sum()

    prog = ir.import_module(Loss(), (_r(2, 64),), dynamic_shapes={"x": {1: torch.export.Dim("L", min=32, max=999)}})
    g = grad(prog, wrt=["x"])
    for length in (32, 51):
        x = _r(2, length, seed=length)
        t = x.clone().requires_grad_()
        Loss()(t).backward()
        assert _rel(ir.run(g, x)[-1], t.grad) < GRAD_TOL


@pytest.mark.parametrize("mode", ["reflect", "replicate", "circular"])
def test_padding_and_interpolation_of_a_symbolic_dim_match_torch(mode):
    ip = torch.nn.functional.interpolate

    class M(torch.nn.Module):
        def forward(self, x):
            p = torch.nn.functional.pad(x, (3, 2), mode=mode)
            return p, ip(x, scale_factor=4.0), ip(x, scale_factor=4.0, mode="linear"), \
                ip(x, scale_factor=3.0, mode="linear"), x.unfold(2, 4, 3)

    prog = ir.import_module(M(), (_r(2, 3, 9),), dynamic_shapes={"x": {2: torch.export.Dim("L", min=7, max=999)}})
    for length in (7, 9, 50):
        x = _r(2, 3, length, seed=length)
        for g, w in zip(ir.run(prog, x), M()(x)):
            assert g.shape == w.shape and _rel(g, w) < VALUE_TOL


@pytest.mark.parametrize("k", [2, 5, 10])
def test_linear_interpolation_down_by_a_whole_factor_of_a_symbolic_dim(k):
    class M(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.interpolate(x, scale_factor=1 / k, mode="linear")

    prog = ir.import_module(M(), (_r(2, 3, 40),), dynamic_shapes={"x": {2: torch.export.Dim("L", min=20, max=999)}})
    for length in (20, 47, 101):
        x = _r(2, 3, length, seed=length)
        assert _rel(ir.run(prog, x)[0], M()(x)) < VALUE_TOL


def test_a_long_fixed_interpolation_has_no_dense_matrix():
    class M(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.interpolate(x, scale_factor=30.0, mode="linear")

    x = _r(1, 2, 100)
    prog = ir.import_module(M(), (x,))
    assert max(d.numel() for d in prog.param_data.values()) <= 30
    assert _rel(ir.run(prog, x)[0], M()(x)) < VALUE_TOL


def _run_float32(prog, x, matmul=None, all_outputs=False):
    """Every op of a lowered transform in float32 arithmetic, tables as stored. ``matmul``: another
    float32 matmul (another summation order); ``all_outputs``: every output, not the first."""
    env = {prog.inputs[0].name: x}
    for p in prog.params:
        d = prog.param_data[p.name]
        env[p.name] = d.float() if d.dtype.is_floating_point else d
    mm = matmul or (lambda p, q: p @ q)
    fns = {"matmul": lambda a, t: mm(a[0], a[1]), "reshape": lambda a, t: a[0].reshape(list(t["shape"])),
           "permute": lambda a, t: a[0].permute(list(t["dims"])).contiguous(),
           "full_like": lambda a, t: torch.full_like(a[0], t["value"]), "where": lambda a, t: torch.where(*a),
           "index_select": lambda a, t: a[0].index_select(t["dim"], a[1]),
           "select": lambda a, t: a[0].select(t["dim"], t["index"]), "cat": lambda a, t: torch.cat(a, t["dim"]),
           "slice": lambda a, t: a[0].narrow(t["dim"], t["start"], t["end"] - t["start"]),
           "neg": lambda a, t: -a[0], "flip": lambda a, t: a[0].flip(list(t["dims"])), "add": lambda a, t: a[0] + a[1], "sub": lambda a, t: a[0] - a[1],
           "mul": lambda a, t: a[0] * a[1]}
    for n in prog.nodes:
        env[n.output.name] = fns[n.op]([env[v.name] for v in n.inputs], n.attrs)
        assert env[n.output.name].dtype != F64
    if all_outputs:
        return [env[v.name] for v in prog.outputs]
    return env[prog.outputs[0].name]


@pytest.mark.parametrize("op", ["fft", "rfft", "irfft"])
@pytest.mark.parametrize("n", [2, 3, 20, 64, 65, 128, 400, 512, 1024, 2048])
def test_float32_stage_tables_stay_inside_the_stated_bound(op, n):
    """docs/IR.md: float32 tables alone cost less than one float32 rounding of the result (u = 6e-8),
    float32 tables and arithmetic stay under 5 u; both far inside the proved worst case."""
    from truestar.compiler.coverage_rules import lower_composites

    def rel2(a, b):
        return float((a.double() - b).norm() / b.norm())

    x = _real_input(op, n, torch.float32, (8,))
    if op == "irfft":
        x = x * (F.real_bin_weights(n) != 0)      # the ignored parts do not count in the norm of the input
    want = ir.run(_real_program(op, n, F64, (8,)), x.double())[0]
    low = lower_composites(_real_program(op, n, torch.float32, (8,)))
    u = 2.0 ** -24
    tables = rel2(ir.run(low, x.double())[0], want)          # float64 arithmetic on the float32 tables
    both = rel2(_run_float32(low, x), want)
    assert tables <= min(F.error_bound(op, n, tables_only=True), u)
    assert both <= min(F.error_bound(op, n), 5 * u)


@pytest.mark.parametrize("n", [1009, 360, 12])
def test_the_float64_reference_tables_do_not_follow_the_default_device(n):
    """The tables are cached. They were built on the default device of the first caller (the GPU
    reference runs under ``torch.device(device)``), so the next caller on another device got them
    there: "Expected all tensors to be on the same device" at n = 1009 on CUDA. No GPU needed: the
    first caller here runs under the meta device."""
    x = _r(2, n, 2, seed=n)
    F._square_table.cache_clear()
    F._twiddle_table.cache_clear()
    with torch.device("meta"):
        first = F._dft(x[..., 0], x[..., 1], False)
    again = F._dft(x[..., 0], x[..., 1], False)
    want = torch.fft.fft(torch.view_as_complex(x))
    for re, im in (first, again):
        assert re.device.type == im.device.type == "cpu"
        assert _rel(re, want.real) < 1e-12 and _rel(im, want.imag) < 1e-12
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
