"""Random ops of an eval mode model as keyed draws (ir/importer_random.py, docs/RANDOM.md), and a
vocoder of any length (noise, stft, transposed conv, istft) imported once.

1. the promise, bit for bit: same key same bits across runs, batch sizes, batch positions (row keys),
   lengths, graph forms (export and core ATen) and the compiled step; other keys and sites differ;
2. the imported program against PyTorch float64 with the draws fixed on both sides;
3. refusals: a draw inside control flow, row keys without a batch dim, export of a keyed program;
4. a vocoder in the style of iSTFTNet (Kokoro's decoder ends in one), symbolic batch and length.
"""

import warnings

import pytest
import torch

from truestar import ir, rng
from truestar.ir.core import UnsupportedOpError
from truestar.ir.importer_random import keyed_draw, keyed_torch_random

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

F64 = torch.float64
KEY = torch.tensor(7)


def _g(seed):
    return torch.Generator().manual_seed(seed)


def _rel(got, want):
    return float((got.double() - want.double()).abs().max() / want.double().abs().max())


class Noise(torch.nn.Module):
    def forward(self, x):
        return x + torch.randn_like(x)


class Noisy(torch.nn.Module):
    """Every random op the importer converts, in two modules, one under no_grad, one unused."""

    def __init__(self):
        super().__init__()
        self.a, self.b = Noise(), Noise()

    def forward(self, x):
        with torch.no_grad():
            phase = torch.rand(x.shape[0], x.shape[2], dtype=x.dtype)
            phase[:, 0] = 0
            inner = self.a(x)
        unused = torch.randn_like(x) * 3  # noqa: F841  (dropped by decomposition, still owns its site)
        y = self.b(self.b(inner)) + phase[:, None, :]
        y = y + torch.randn(x.shape[0], x.shape[1], x.shape[2], dtype=x.dtype) * torch.rand_like(x)
        return y + torch.randint(0, 5, (x.shape[0], 1, 1)) + torch.randint(-3, 3, (x.shape[0], x.shape[1], 1)), \
            torch.randint_like(x, 9)


SITES = ["uniform#0", "a/normal#0", "normal#0", "b/normal#0", "b/normal#1", "normal#1", "uniform#1", "randint#0",
         "randint#1", "randint#2"]


def _x(b=2, t=5, c=3, seed=0, dtype=F64):
    return torch.randn(b, t, c, dtype=dtype, generator=_g(seed))


def _draws(prog):
    return {n.attrs["site_name"]: n for n in prog.nodes if n.op in ("random", "random_batched")}


# ----------------------------------------------------------------------------- 1, 2


@pytest.mark.parametrize("b", [1, 3])
@pytest.mark.parametrize("decompose", [False, True], ids=["export", "core_aten"])
def test_keyed_import_matches_torch_float64_with_the_draws_fixed_on_both_sides(b, decompose):
    m, x = Noisy().eval(), _x(b)
    prog = ir.import_module(m, (x,), decompose=decompose)
    assert prog.key == "rng_key" and prog.inputs[-1].type.shape == () and prog.inputs[-1].type.dtype == torch.int64
    got = ir.run(prog, x, KEY)
    with keyed_torch_random(m, 7) as draws:
        want = m(x)
    assert [s for s, _ in draws] == SITES
    for g, w in zip(got, want):
        assert _rel(g, w) < 1e-15


def test_sites_do_not_depend_on_the_graph_form():
    m, x = Noisy().eval(), _x()
    export, core = (_draws(ir.import_module(m, (x,), decompose=d)) for d in (False, True))
    # the unused draw is gone from both forms (no output reads it), and no other name moved
    assert list(export) == list(core) == [s for s in SITES if s != "normal#0"]
    assert all(core[s].attrs["site"] == export[s].attrs["site"] == rng.site_id(s) for s in core)


class LayerDropInEval(torch.nn.Module):
    """transformers 5.0 to 5.22 wav2vec2 and HuBERT: a draw made in every call, read only in training."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 3)

    def forward(self, x):
        for _ in range(2):
            p = torch.rand([])
            skip = self.training and p < 0.1
            if not skip:
                x = self.lin(x)
        return x


@pytest.mark.parametrize("decompose", [False, True], ids=["export", "core_aten"])
def test_a_draw_no_output_reads_needs_no_key(decompose):
    m, x = LayerDropInEval().eval().double(), _x()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prog = ir.import_module(m, (x,), decompose=decompose)
    assert prog.key is None and len(prog.inputs) == 1
    assert not any(n.op in ("random", "random_batched") for n in prog.nodes)
    with torch.no_grad():
        assert _rel(ir.run(prog, x)[0], m(x)) < 1e-15
    fixed = ir.import_module(m, (x,), seed=7, decompose=decompose)       # no unused key constant either
    assert not any("rng_seed" in v.name for v in fixed.params)


def test_same_key_same_bits_other_key_other_bits():
    m, x = Noisy().eval(), _x()
    prog = ir.import_module(m, (x,))
    torch.manual_seed(1)
    a = ir.run(prog, x, KEY)
    torch.manual_seed(2)      # PyTorch's global generator plays no part
    b = ir.run(ir.import_module(m, (x,)), x, KEY)
    assert all(torch.equal(p, q) for p, q in zip(a, b))
    assert not torch.equal(a[0], ir.run(prog, x, torch.tensor(8))[0])


def test_two_calls_of_one_module_draw_different_numbers():
    x = torch.zeros(2, 4, 3, dtype=F64)
    with keyed_torch_random(m := Noisy().eval(), 7) as draws:
        m(x)
    d = dict(draws)
    assert not torch.equal(d["b/normal#0"], d["b/normal#1"])


def test_seed_at_import_is_the_key_as_a_constant():
    m, x = Noisy().eval(), _x()
    fixed = ir.import_module(m, (x,), seed=7)
    assert fixed.key is None and len(fixed.inputs) == 1
    assert torch.equal(ir.run(fixed, x)[0], ir.run(ir.import_module(m, (x,)), x, KEY)[0])


def _dynamic():
    B, T = torch.export.Dim("B", min=1, max=16), torch.export.Dim("T", min=2, max=64)
    return {"x": {0: B, 1: T}}


def test_a_row_and_a_prefix_do_not_change_when_the_batch_or_the_length_grows():
    m = Noise().eval()
    prog = ir.import_module(m, (_x(2, 5),), dynamic_shapes=_dynamic())
    big = ir.run(prog, torch.zeros(4, 9, 3, dtype=F64), KEY)[0]
    for b, t in ((1, 9), (2, 9), (4, 5), (3, 2), (1, 2)):
        assert torch.equal(ir.run(prog, torch.zeros(b, t, 3, dtype=F64), KEY)[0], big[:b, :t])
    static = ir.import_module(m, (torch.zeros(1, 9, 3, dtype=F64),))     # dim 0 fixed to 1: the plain random op
    assert static.op_counts()["random"] == 1
    assert torch.equal(ir.run(static, torch.zeros(1, 9, 3, dtype=F64), KEY)[0], big[:1])
    assert len({tuple(r.flatten().tolist()) for r in big}) == 4          # rows differ from each other


def test_row_keys_make_a_request_independent_of_its_place_in_the_batch():
    m = Noisy().eval()
    prog = ir.import_module(m, (_x(2, 5),), dynamic_shapes=_dynamic(), row_keys=True)
    assert [str(d) for d in prog.inputs[-1].type.shape] == ["B"]
    alone = ir.import_module(m, (_x(1, 5),))
    x = _x(4, 5)
    keys = torch.tensor([11, -5, 11, 2 ** 62])
    out = ir.run(prog, x, keys)
    for r in range(4):
        one = ir.run(alone, x[r:r + 1], keys[r])
        assert all(torch.equal(o[r:r + 1], p) for o, p in zip(out, one))
    perm = torch.tensor([2, 0, 3, 1])
    assert all(torch.equal(p, o[perm]) for p, o in zip(ir.run(prog, x[perm], keys[perm]), out))
    with keyed_torch_random(m, keys.tolist()):
        want = m(x)
    assert all(_rel(g, w) < 1e-15 for g, w in zip(out, want))


@pytest.mark.parametrize("dist,dtype,kw", [("uniform", torch.float32, {}), ("normal", torch.float32, {}),
                                           ("normal", F64, {}), ("randint", torch.int64, dict(low=-2, high=9))])
def test_generate_batch_with_a_key_per_row_is_row_zero_of_each_key(dist, dtype, kw):
    keys = [3, -1, 2 ** 63 - 1]
    got = rng.generate_batch(dist, (3, 4, 2), dtype, torch.tensor(keys), "s", [5], **kw)
    for r, k in enumerate(keys):
        assert torch.equal(got[r], rng.generate(dist, (4, 2), dtype, k, "s", [5, 0], backend="python", **kw))
    with pytest.raises(ValueError, match="needs 3 keys"):
        rng.generate_batch(dist, (3, 4), dtype, torch.tensor([1, 2]), "s", **kw)


def test_empty_and_rank_one_draws():
    class M(torch.nn.Module):
        def forward(self, x):
            return torch.rand(x.shape[0]) + x[:, 0], torch.randn(0, 3), torch.rand(())

    x = torch.zeros(3, 2)
    prog = ir.import_module(M().eval(), (x,))
    a, empty, scalar = ir.run(prog, x, KEY)
    assert torch.equal(a.float(), keyed_draw("uniform", (3,), torch.float32, 7, "uniform#0"))
    assert empty.shape == (0, 3)
    assert torch.equal(scalar.float(), keyed_draw("uniform", (), torch.float32, 7, "uniform#1"))


def test_a_gradient_flows_around_a_keyed_draw():
    from truestar.ir.autodiff import grad

    class M(torch.nn.Module):
        def forward(self, x):
            return (x * torch.randn_like(x)).sum()

    x = _x(3)
    prog = ir.import_module(M().eval(), (x,))
    g = ir.run(grad(prog, wrt=["x"]), x, KEY)[-1]
    assert torch.equal(g, keyed_draw("normal", (3, 5, 3), F64, 7, "normal#0"))


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("b,row_keys", [(1, False), (3, False), (3, True)])
def test_the_compiled_step_draws_the_reference_bits(device, b, row_keys):
    from truestar.compiler import compile_program

    x = torch.zeros(b, 5, 3)
    prog = ir.import_module(Noise().eval(), (x,), row_keys=row_keys)
    key = torch.tensor([4, 5, 6]) if row_keys else KEY
    cp = compile_program(prog, device=device, dtype="float32", allow_fallback=False)
    out = cp([x, key])[0]
    assert torch.equal(out.cpu().double(), ir.run(prog, x, key)[0])


def test_round_trip_through_the_serializer_keeps_the_key():
    from truestar.ir import serialize

    x = _x()
    prog = ir.import_module(Noisy().eval(), (x,))
    back = serialize.loads(serialize.dumps(prog)).program
    assert back.key == prog.key
    assert torch.equal(ir.run(back, x, KEY)[0], ir.run(prog, x, KEY)[0])


# ----------------------------------------------------------------------------- 3: refusals


def test_a_draw_inside_control_flow_is_refused():
    class M(torch.nn.Module):
        def forward(self, x):
            return torch.cond(x.sum() > 0, lambda x: x + torch.randn_like(x), lambda x: x * 1, (x,))

    with pytest.raises(UnsupportedOpError, match="random draw inside torch.cond"):
        ir.import_module(M().eval(), (_x(),))


def test_row_keys_refusals():
    class Scalar(torch.nn.Module):
        def forward(self, x):
            return x + torch.rand(())

    class OtherDim(torch.nn.Module):
        def forward(self, x):
            return x + torch.randn_like(x) + torch.rand(5, 3)

    with pytest.raises(UnsupportedOpError, match="needs a batch dim"):
        ir.import_module(Scalar().eval(), (_x(),), row_keys=True)
    with pytest.raises(UnsupportedOpError, match="must have the batch as dim 0"):
        ir.import_module(OtherDim().eval(), (_x(),), row_keys=True)
    with pytest.raises(UnsupportedOpError, match="cannot be combined"):
        ir.import_module(Noise().eval(), (_x(),), row_keys=True, seed=1)


def test_an_explicit_generator_is_still_refused():
    class M(torch.nn.Module):
        def forward(self, x):
            return x + torch.rand(2, generator=torch.Generator())[:, None, None]

    with pytest.raises(Exception, match="[Gg]enerator"):
        ir.import_module(M().eval(), (_x(),))


# ----------------------------------------------------------------------------- 4: a vocoder of any length


class Vocoder(torch.nn.Module):
    """Pitch to harmonics plus noise, their stft as conditioning, upsampling by a transposed conv, an
    istft head. Written for this test; the op mix is the one an iSTFTNet generator exports."""

    def __init__(self, n_fft=20, hop=5, up=3, ch=6):
        super().__init__()
        self.n_fft, self.hop, self.up = n_fft, hop, up
        self.scale = up * hop
        self.register_buffer("window", torch.hann_window(n_fft, dtype=F64))
        self.mix = torch.nn.Linear(3, 1)
        self.cond = torch.nn.Conv1d(n_fft + 2, ch, 1)
        self.upconv = torch.nn.ConvTranspose1d(ch, ch, 2 * up, up, padding=(up + 1) // 2, output_padding=up % 2)
        self.norm = torch.nn.InstanceNorm1d(ch, affine=True)
        self.post = torch.nn.Conv1d(ch, n_fft + 2, 7, padding=3)
        self.pad = torch.nn.ReflectionPad1d((1, 0))

    def forward(self, x, f0):
        interp = torch.nn.functional.interpolate
        with torch.no_grad():
            pitch = interp(f0[:, None], scale_factor=float(self.scale)).transpose(1, 2)
            rate = pitch * torch.arange(1, 4, dtype=x.dtype) / 1000
            start = torch.rand(x.shape[0], 3, dtype=x.dtype)
            frame = interp(rate.transpose(1, 2), scale_factor=1 / self.scale, mode="linear")
            turns = torch.cumsum(frame, dim=2) * self.scale + start[:, :, None]
            turns = interp(turns, scale_factor=float(self.scale), mode="linear")
            wave = torch.sin(2 * torch.pi * turns).transpose(1, 2)
            wave = wave + 0.1 * torch.randn_like(wave)
            z = torch.stft(self.mix(wave).squeeze(2), self.n_fft, self.hop, self.n_fft, window=self.window,
                           return_complex=True)
            cond = torch.cat([z.abs(), z.real], dim=1)      # not the angle: frame 0 sits on its branch cut
        h = self.norm(self.pad(self.upconv(x)) + self.cond(cond))
        h = self.post(torch.nn.functional.leaky_relu(h, 0.1))
        bins = self.n_fft // 2 + 1
        mag, ph = torch.exp(h[:, :bins]), torch.sin(h[:, bins:])
        return torch.istft(mag * torch.exp(1j * ph), self.n_fft, self.hop, self.n_fft, window=self.window)


def _vocoder(dtype=F64):
    torch.manual_seed(0)
    m = Vocoder().eval().to(dtype)
    return m


def _vocoder_args(b, t, seed=0, dtype=F64):
    g = _g(seed)
    return torch.randn(b, 6, t, dtype=dtype, generator=g), torch.rand(b, t, dtype=dtype, generator=g) * 200 + 100


def _vocoder_dims():
    B, T = torch.export.Dim("B", min=1, max=16), torch.export.Dim("T", min=4, max=5000)
    return {"x": {0: B, 2: T}, "f0": {0: B, 1: T}}


@pytest.fixture(scope="module")
def any_length():
    return ir.import_module(_vocoder(), _vocoder_args(2, 8), dynamic_shapes=_vocoder_dims())


@pytest.mark.parametrize("b,t", [(1, 4), (2, 8), (3, 5), (1, 37)])
def test_vocoder_of_any_batch_and_length_matches_torch_float64(any_length, b, t):
    m, args = _vocoder(), _vocoder_args(b, t, seed=t)
    with torch.no_grad(), keyed_torch_random(m, 7):
        want = m(*args)
    got = ir.run(any_length, *args, KEY)[0]
    assert got.shape == want.shape == (b, 15 * t)
    assert _rel(got, want) < 1e-11
    static = ir.import_module(m, args)
    assert _rel(ir.run(static, *args, KEY)[0], want) < 1e-11
    assert _rel(ir.run(ir.specialize(any_length, B=b, T=t), *args, KEY)[0], got) < 1e-12


def test_specialize_fixes_dims_and_refuses_sizes_outside_the_range(any_length):
    p = ir.specialize(any_length, T=9)
    assert set(p.symbols) == {"B"} and p.key == any_length.key
    assert [str(d) for d in p.outputs[0].type.shape] == ["B", "135"]
    with pytest.raises(ir.IRError, match="outside its range"):
        ir.specialize(any_length, T=3)
    with pytest.raises(ir.IRError, match="no symbolic dim"):
        ir.specialize(any_length, Q=3)


@pytest.mark.parametrize("device", DEVICES)
def test_one_compiled_vocoder_runs_every_length(device):
    from truestar.compiler import compile_program

    m = _vocoder(torch.float32)
    prog = ir.import_module(m, _vocoder_args(2, 8, dtype=torch.float32), dynamic_shapes=_vocoder_dims())
    cp = compile_program(prog, device=device, dtype="float32")
    for b, t in ((2, 8), (1, 5), (3, 21)):
        args = _vocoder_args(b, t, seed=t, dtype=torch.float32)
        out = cp([*args, KEY])[0]
        assert torch.equal(out, cp([*args, KEY])[0])
        assert _rel(out.cpu(), ir.run(prog, *args, KEY)[0]) < 1e-4


def test_a_float_size_that_rounds_across_an_integer_is_refused():
    from truestar.ir.importer import whole_sizes
    from torch.utils._sympy.functions import ToFloat, TruncToInt

    T = ir.symbol("T")
    expr = TruncToInt(0.1 * ToFloat(10 * T))
    assert whole_sizes(expr, {"T": (1, 100000)}, "here") == T
    assert int((1 / 161) * 161.0) == 0      # so interpolate(scale_factor=1 / 161) of 161 samples is empty
    with pytest.raises(UnsupportedOpError, match="rounds across an integer"):
        whole_sizes(TruncToInt((1 / 161) * ToFloat(161 * T)), {"T": (1, 100000)}, "here")
    with pytest.raises(UnsupportedOpError, match="give its dim a max"):
        whole_sizes(expr, {"T": (1, None)}, "here")
    with pytest.raises(UnsupportedOpError, match="whole factor"):
        whole_sizes(TruncToInt(0.3 * ToFloat(T)), {"T": (1, 10)}, "here")


class _Join(torch.nn.Module):
    """A draw in a submodule, then the input joined on: by ``hstack`` (no handler: torch's decomposition
    rewrites the exported program) or by ``cat`` (imported as exported)."""

    def __init__(self, join):
        super().__init__()
        self.a, self.join = Noise(), join

    def forward(self, x):
        return self.join(self.a(x), x)


def test_the_decomposition_fallback_keeps_the_seed_the_row_keys_and_the_draw_sites():
    """An op without a handler sends the import through a second pass over the decomposed program.
    The seed, the row keys and the sites of the program as written go with it: the draws are the
    bits of the same model written with a known op."""
    x = _x()
    stacked = _Join(lambda u, v: torch.hstack([u, v])).eval()
    joined = _Join(lambda u, v: torch.cat([u, v], 1)).eval()
    a, b = ir.import_module(stacked, (x,), seed=7), ir.import_module(joined, (x,), seed=7)
    assert a.key is None and len(a.inputs) == 1 and b.key is None
    assert torch.equal(ir.run(a, x)[0], ir.run(b, x)[0])
    a, b = ir.import_module(stacked, (x,)), ir.import_module(joined, (x,))
    assert torch.equal(ir.run(a, x, KEY)[0], ir.run(b, x, KEY)[0])
    keys = torch.tensor([3, 4])
    a, b = ir.import_module(stacked, (x,), row_keys=True), ir.import_module(joined, (x,), row_keys=True)
    for prog in (a, b):
        assert [tuple(v.type.shape) for v in prog.inputs if v.name == prog.key] == [(2,)]
    assert torch.equal(ir.run(a, x, keys)[0], ir.run(b, x, keys)[0])
