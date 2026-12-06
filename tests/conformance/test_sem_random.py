"""Conformance tests for the random family of docs/SEMANTICS.md (SEM-RANDOM-*, SEM-RAND-*, SEM-RANDN-*,
SEM-BERNOULLI-*, SEM-RANDINT-*, SEM-DROPOUT-*, SEM-MULTINOMIAL-*, SEM-TOP_P_FILTER-*, SEM-CHECKPOINT-*,
SEM-DEBUG_PRINT-*).

The generator is checked against an independent restatement of its definition written here (SplitMix64,
BLAKE2b site ids, the bit recipes), and every compiled program is a few random steps or a small kernel,
so the file compiles little. Bit patterns at the edges of each distribution are reached by inverting
SplitMix64: ``_index_for(K, h)`` is the element index whose 64 bits are ``h``.
"""

from __future__ import annotations

import functools
import hashlib
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import semharness as sh
import truestar
from truestar import Tensor, ir, ops, rng
from truestar.ir.reference import uniform01

M64 = (1 << 64) - 1
_G, _M1, _M2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB

# Keys found by a search over keys 0..2**27 (element 0 of the named site):
KEY_F64_NEAR_ONE = 14455339     # site "t/u": the float64 uniform is 1 - 2.0e-9, which rounds to 1.0 in float32
KEY_NORMAL_NEG_ZERO = 52611261  # site "t/n": the float32 normal is -0.0


# ----------------------------------------------------------------------------- an independent definition

def _mix(z):
    z = (z + _G) & M64
    z = ((z ^ (z >> 30)) * _M1) & M64
    z = ((z ^ (z >> 27)) * _M2) & M64
    return z ^ (z >> 31)


def _unxorshift(z, s):
    r = z
    for _ in range(64 // s + 1):
        r = z ^ (r >> s)
    return r & M64


def _unmix(h):
    z = _unxorshift(h, 31)
    z = (z * pow(_M2, -1, 1 << 64)) & M64
    z = _unxorshift(z, 27)
    z = (z * pow(_M1, -1, 1 << 64)) & M64
    z = _unxorshift(z, 30)
    return (z - _G) & M64


def _site(name):
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")


def _fold(a, b):
    return _mix(_mix(a & M64) ^ (b & M64))


def _K(key, site, streams=()):
    k = _fold(key, _site(site))
    for s in streams:
        k = _fold(k, s)
    return k


def _h(key, site, i, streams=()):
    return _mix(_K(key, site, streams) ^ i)


def _index_for(K, h):
    """The element index whose bits are h at stream key K."""
    return _unmix(h) ^ K


def _at(dist, dtype, h, backend, **kw):
    """The value a draw makes from the 64 bits h, through one rng backend."""
    K = rng.stream_key(7, "edge")
    i = _index_for(K, h)
    start = i - (1 << 64) if (backend == "torch" and i >> 63) else i
    return rng.generate(dist, (1,), dtype, 7, "edge", backend=backend, start=start, **kw)[0]


BACKENDS = ("python", "torch", "numba")
EDGE_H = [0, M64, 1 << 63, (1 << 63) - 1, ((1 << 52) - 1) << 11, (1 << 63) | (((1 << 52) - 1) << 11)]


def _f64(t):
    return t.double() if t.is_floating_point() else t


# ----------------------------------------------------------------------------- compiled programs (cached)

def _draws(x):
    return (ops.rand([64], key=7, name="u32"), ops.rand([64], "f64", key=7, name="u64"),
            ops.rand([64], "f16", key=7, name="u16"), ops.randn([64], key=7, name="z32"),
            ops.randn([64], "f64", key=7, name="z64"), ops.bernoulli([64], 0.3, key=7, name="b"),
            ops.bernoulli([64], 0.3, "f32", key=7, name="bf"), ops.randint(-3, 5, [64], key=7, name="i"),
            ops.randint(-(1 << 31), 0, [64], "i32", key=7, name="i32"), ops.rand_like(x, key=7, name="ul"),
            ops.randn_like(x, key=7, name="zl"), ops.rand([2, 3, 5], key=7, name="u3"))


_DRAW_EAGER = [lambda: ops.rand([64], key=7, name="_draws/u32"), lambda: ops.rand([64], "f64", key=7, name="_draws/u64"),
               lambda: ops.rand([64], "f16", key=7, name="_draws/u16"), lambda: ops.randn([64], key=7, name="_draws/z32"),
               lambda: ops.randn([64], "f64", key=7, name="_draws/z64"),
               lambda: ops.bernoulli([64], 0.3, key=7, name="_draws/b"),
               lambda: ops.bernoulli([64], 0.3, "f32", key=7, name="_draws/bf"),
               lambda: ops.randint(-3, 5, [64], key=7, name="_draws/i"),
               lambda: ops.randint(-(1 << 31), 0, [64], "i32", key=7, name="_draws/i32"),
               lambda: ops.rand_like(torch.zeros(4, 8), key=7, name="_draws/ul"),
               lambda: ops.randn_like(torch.zeros(4, 8), key=7, name="_draws/zl"),
               lambda: ops.rand([2, 3, 5], key=7, name="_draws/u3")]


@functools.lru_cache(maxsize=None)
def _draws_on(ex):
    return sh.run(_draws, torch.zeros(4, 8), executor=ex)


def _drop(x):
    return (ops.dropout(x, 0.1, key=9, name="a"), ops.dropout(x, 0.5, key=9, name="b"),
            ops.dropout(x, 0.3, key=9, name="c"), ops.normal([64], 1.3, 0.7, key=9, name="n"))


@functools.lru_cache(maxsize=None)
def _drop_input():
    sp = sh.tensor_from_bits([0x7FC00001, 0xFFC12345, 0x80000000, 0, 0x7F800000, 0xFF800000, 1, 0x3F800000,
                              0x007FFFFF, 0xBF800000, 0x3DCCCCCD])
    return torch.cat([sp.repeat(8), sh.seeded(160, seed=3)])


@functools.lru_cache(maxsize=None)
def _drop_on(ex):
    return sh.run(_drop, _drop_input(), executor=ex)


def _topp(x):
    return (ops.top_p_filter(x, 0.5), ops.top_p_filter(x, 0.5, min_keep=2), ops.top_p_filter(x, 1.0),
            ops.top_p_filter(x, 0.8))


NINF = float("-inf")


@functools.lru_cache(maxsize=None)
def _topp_input():
    rows = [[0.0, 0.0, 0.0, 0.0], [NINF, 1.0, NINF, 0.0], [NINF] * 4, [10.0, 0.0, 0.0, 0.0],
            [-1000.0, 0.0, 1.0, 2.0], [2.0, 1.0, 0.0, -1.0]]
    return torch.cat([torch.tensor(rows), sh.seeded(9, 4, seed=5, scale=2.0)])


@functools.lru_cache(maxsize=None)
def _topp_on(ex):
    return sh.run(_topp, _topp_input(), executor=ex)


def t(x):  # the function name is the site path "t"
    return ops.rand([1], "f64", key=KEY_F64_NEAR_ONE, name="u"), ops.randn([1], key=KEY_NORMAL_NEG_ZERO, name="n")


# ============================================================================= keying

@pytest.mark.semantics("SEM-RANDOM-1")
def test_every_value_is_the_documented_function_of_key_site_and_index():
    for key, site, streams in [(7, "f/u", ()), (0, "x", ()), (M64, "a.b", (3,)), (-5, "s", (0, 1 << 40))]:
        K = _K(key, site, streams)
        assert rng.stream_key(rng.as_u64(key), site, streams) == K
        got = rng.generate("uniform", (40,), torch.float64, key, site, streams, backend="torch")
        want = [(_mix(K ^ i) >> 11) * 2.0 ** -53 for i in range(40)]
        assert got.tolist() == want
    # an int site passes through; the key's int64 pattern and its unsigned value are one key
    assert torch.equal(ops.rand([8], key=-1, name="s"), ops.rand([8], key=M64, name="s"))
    assert torch.equal(rng.generate("uniform", (8,), torch.float32, 3, _site("s")),
                       rng.generate("uniform", (8,), torch.float32, 3, "s"))
    # the sampling op's uniform01 is the float64 uniform at stream_key(seed, offset)
    for seed, off, c in [(0, 0, 0), (5, 3, 17), (M64, 1 << 40, 9)]:
        assert uniform01(seed, off, c) == (_mix(_fold(seed, off) ^ c) >> 11) * 2.0 ** -53


@pytest.mark.semantics("SEM-RANDOM-2")
def test_site_names_in_a_native_function():
    @truestar.native
    def inner(x: Tensor[4]):
        return ops.rand([4], key=1) + x

    def outer(x):
        s = inner(x) + inner(x)
        for i in range(2):
            s = s + ops.randn([4], key=1)
        return s + ops.rand([4], key=1, name="named") + ops.dropout(x, 0.0) + F.dropout(x, 0.5, training=False)

    nf = sh.native(outer, torch.zeros(4))
    assert nf.sites == ("outer/inner#0/rand#0", "outer/inner#1/rand#0", "outer/randn#0[0]", "outer/randn#0[1]",
                        "outer/named")
    got = nf(torch.zeros(4))
    want = sum(ops.rand([4], key=1, name=s).double() if "rand#" in s or s.endswith("named")
               else ops.randn([4], key=1, name=s).double() for s in nf.sites)
    assert torch.equal(got, want)


@pytest.mark.semantics("SEM-RANDOM-2")
@pytest.mark.parametrize("name", ["a/b", ""])
def test_bad_site_name_is_type_error(name):
    def f(x):
        return ops.rand([3], key=1, name=name)
    with sh.raises_code("type_error"):
        sh.run(f, torch.zeros(3))


@pytest.mark.semantics("SEM-RANDOM-2")
def test_duplicate_site_is_refused():
    def f(x):
        return ops.rand([3], key=1, name="a") + ops.randn([3], key=1, name="a")
    with sh.raises_code("duplicate_site"):
        sh.run(f, torch.zeros(3))


@pytest.mark.semantics("SEM-RANDOM-3")
def test_implicit_key_is_the_call_key():
    @truestar.native(seed=42)
    def imp(x: Tensor[4]):
        return ops.randn([4]) + x

    a, b = imp(torch.zeros(4)), imp(torch.zeros(4))
    assert imp.sites == ("imp/randn#0",)
    assert imp.key_for(3) == _fold(42, 3)
    assert torch.equal(a, ops.randn([4], key=imp.key_for(0), name="imp/randn#0").double())
    assert torch.equal(b, ops.randn([4], key=imp.key_for(1), name="imp/randn#0").double())
    assert not torch.equal(a, b)

    def kt(x, k):
        return ops.rand([4], key=k)
    assert torch.equal(sh.run(kt, torch.zeros(4), torch.tensor(5)), ops.rand([4], key=5, name="kt/rand#0").double())
    assert torch.equal(ops.rand([4], key=torch.tensor(5)), ops.rand([4], key=5))


@pytest.mark.semantics("SEM-RANDOM-3")
def test_key_refusals():
    with sh.raises_code("TS1813"):
        ops.rand([3])
    with pytest.raises(TypeError):
        ops.dropout(torch.ones(3), 0.5)
    for bad in (1.5, 1 << 64):
        def g(x):
            return ops.rand([3], key=bad)
        with sh.raises_code("type_error"):
            sh.run(g, torch.zeros(3))
    with pytest.raises(ValueError):
        ops.rand([3], key=1 << 64)


@pytest.mark.semantics("SEM-RANDOM-3")
def test_torch_global_generator_is_refused():
    def g(x):
        return torch.rand(3)

    def k(x):
        return torch.randn_like(x)
    for f in (g, k):
        with sh.raises_code("unsupported_construct"):
            sh.run(f, torch.ones(3))

    def h(x):
        return torch.multinomial(x, 1)
    with sh.raises_code("unsupported_construct"):
        sh.run(h, torch.ones(3))


@pytest.mark.semantics("SEM-RANDOM-4")
def test_same_bits_on_every_backend_and_executor():
    ref, cpu = _draws_on("ref"), _draws_on("cpu")
    for k, (mk, r, c) in enumerate(zip(_DRAW_EAGER, ref, cpu)):
        e = mk()
        assert r.shape == e.shape and c.shape == e.shape
        # the reference holds float draws exactly in float64; integer and bool draws keep their dtype
        assert r.dtype == (torch.float64 if e.is_floating_point() else e.dtype)
        assert torch.equal(r, _f64(e)), k
        if e.dtype in (torch.float32, torch.float16, torch.bool, torch.int64, torch.int32):
            assert c.dtype == (torch.float32 if e.is_floating_point() else e.dtype)
            assert torch.equal(c, e.to(c.dtype)), k
    for dist, dt, kw in [("uniform", torch.float32, {}), ("uniform", torch.bfloat16, {}), ("normal", torch.float32, {}),
                         ("normal", torch.float64, {}), ("normal", torch.bfloat16, {}), ("bernoulli", torch.bool, {"p": 0.7}),
                         ("randint", torch.int64, {"low": 0, "high": 50257})]:
        outs = [rng.generate(dist, (4099,), dt, 2026, "bk", backend=b, **kw) for b in BACKENDS]
        assert all(sh.bits(o) == sh.bits(outs[0]) for o in outs), (dist, dt)
        # a draw made in pieces (start=) is the same draw
        a = rng.generate(dist, (100,), dt, 2026, "bk", start=3999, **kw)
        assert torch.equal(a, outs[0][3999:])
    sh.golden("random/draws_cpu", *cpu)


@pytest.mark.semantics("SEM-RANDOM-5")
def test_value_depends_on_flat_index_only():
    flat = ops.randn([30], key=4, name="s")
    assert torch.equal(ops.randn([2, 3, 5], key=4, name="s").flatten(), flat)
    assert torch.equal(ops.randn([7], key=4, name="s"), flat[:7])
    assert torch.equal(ops.randn([0, 3], key=4, name="s").flatten(), flat[:0])
    # another draw in the same program changes nothing
    def one(x):
        return ops.randn([30], key=4, name="s")

    def two(x):
        a = ops.rand([500], key=4, name="other")
        return ops.randn([30], key=4, name="s"), a
    a = sh.native(one, torch.zeros(1))(torch.zeros(1))
    one.__name__ = two.__name__ = "same"
    b = sh.native(one, torch.zeros(1))(torch.zeros(1))
    c = sh.native(two, torch.zeros(1))(torch.zeros(1))[0]
    assert torch.equal(b, c) and torch.equal(a, ops.randn([30], key=4, name="one/s").double())


@pytest.mark.semantics("SEM-RANDOM-6")
def test_batched_rows_are_streams():
    def g(x):
        return ops.rand([3, 2], key=11, name="u") + x

    prog = sh.native(g, torch.zeros(3, 2)).program
    bp = ir.batched(prog, in_axes=0)
    assert [n.op for n in bp.nodes][0] == "random_batched"
    out5 = ir.run(bp, torch.zeros(5, 3, 2, dtype=torch.float64))[0]
    out2 = ir.run(bp, torch.zeros(2, 3, 2, dtype=torch.float64))[0]
    assert torch.equal(out5[:2], out2)
    for k in range(5):
        assert torch.equal(out5[k], rng.generate("uniform", (3, 2), torch.float32, 11, "g/u", [k]).double())

    def mn(w):
        return ops.multinomial(w, num_samples=4, seed=3)
    w = torch.tensor([1.0, 2.0, 3.0, 4.0])
    bp = ir.batched(sh.native(mn, w).program, in_axes=0)
    rows = ir.run(bp, w.repeat(3, 1).double())[0]
    for k in range(3):
        assert torch.equal(rows[k], ops.multinomial(w.double(), 4, seed=3, offset=k * (1 << 40)))


@pytest.mark.semantics("SEM-RANDOM-7")
def test_imported_model_draws():
    from truestar.ir.importer_random import keyed_torch_random

    class Noise(torch.nn.Module):
        def forward(self, x):
            return (torch.rand_like(x), torch.bernoulli(torch.full_like(x, 0.3)), torch.randn(1, 4),
                    F.dropout(x, 0.5, training=self.training))

    class Top(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n = Noise()

        def forward(self, x):
            return self.n(x)

    m = Top().eval()
    x = torch.ones(3, 4)
    prog = ir.import_module(m, (x,))
    assert [v.name for v in prog.inputs] == ["x", "rng_key"]
    sites = [(n.op, n.attrs.get("site_name")) for n in prog.nodes if n.op.startswith("random")]
    assert sites == [("random_batched", "n/uniform#0"), ("random_batched", "n/bernoulli#0"), ("random", "n/normal#0")]
    a = ir.run(prog, x, torch.tensor(7))
    for r in range(3):
        assert torch.equal(a[0][r], rng.generate("uniform", (4,), torch.float32, 7, "n/uniform#0", [r]).double())
    u = rng.generate_batch("uniform", (3, 4), torch.float32, 7, "n/bernoulli#0")
    assert torch.equal(a[1], (u < torch.tensor(0.3)).double())
    assert torch.equal(a[2], rng.generate("normal", (1, 4), torch.float32, 7, "n/normal#0", [0]).double())
    assert torch.equal(a[3], x.double())                       # eval mode dropout is the identity
    with keyed_torch_random(m, 7):
        want = m(x)
    assert all(torch.equal(p.double(), q) for p, q in zip(want, a))
    fixed = ir.import_module(m, (x,), seed=7)
    assert [v.name for v in fixed.inputs] == ["x"]
    assert all(torch.equal(p, q) for p, q in zip(ir.run(fixed, x), a))
    with pytest.raises(ir.UnsupportedOpError):
        ir.import_module(Top().train(), (x,))


# ============================================================================= rand

@pytest.mark.semantics("SEM-RAND-1")
def test_rand_inputs_and_refusals():
    assert ops.rand(5, key=1).shape == (5,) and ops.rand(5, key=1).dtype == torch.float32
    assert ops.rand([0, 3], "f64", key=1).shape == (0, 3)
    for dt, want in [("f16", torch.float16), ("bf16", torch.bfloat16), ("f64", torch.float64)]:
        assert ops.rand([3], dt, key=1).dtype == want
    x = torch.zeros(2, 3, dtype=torch.float64)
    assert ops.rand_like(x, key=1).dtype == torch.float64 and ops.rand_like(x, key=1).shape == (2, 3)
    assert torch.equal(ops.rand_like(x + 5, key=1), ops.rand([2, 3], "f64", key=1, name="rand_like"))

    def neg(x):
        return ops.rand([-1], key=1)

    def intd(x):
        return ops.rand([3], "i64", key=1)

    def like_int(x):
        return ops.rand_like(x, key=1)
    for f, inp in [(neg, torch.zeros(1)), (intd, torch.zeros(1)), (like_int, torch.zeros(3, dtype=torch.int64))]:
        with sh.raises_code("shape_mismatch"):
            sh.run(f, inp)
    with pytest.raises(ValueError):
        ops.rand([3], "i64", key=1)

    def empty(x):
        return ops.rand([0, 3], key=1)
    assert sh.run(empty, torch.zeros(1)).shape == (0, 3)


@pytest.mark.semantics("SEM-RAND-2")
@pytest.mark.parametrize("backend", BACKENDS)
def test_uniform_bits_and_endpoints(backend):
    for dt, p in [(torch.float32, 24), (torch.float64, 53), (torch.float16, 11), (torch.bfloat16, 8)]:
        for h in EDGE_H + [0x0123456789ABCDEF, (1 << (64 - p)) - 1]:
            got = float(_at("uniform", dt, h, backend))
            assert got == (h >> (64 - p)) * 2.0 ** -p, (dt, hex(h))
        assert float(_at("uniform", dt, 0, backend)) == 0.0
        assert float(_at("uniform", dt, M64, backend)) == 1.0 - 2.0 ** -p
    big = ops.rand([1 << 16], "f16", key=3)
    assert float(big.min()) >= 0.0 and float(big.max()) < 1.0
    assert ((big.double() * 2 ** 11) == (big.double() * 2 ** 11).floor()).all()   # multiples of 2**-11


@pytest.mark.semantics("SEM-RAND-3")
def test_compiled_draw_is_rounded_to_the_working_dtype():
    def u64(x):
        return ops.rand([4096], "f64", key=11, name="w")
    r = sh.run(u64, torch.zeros(1), executor="cpu")
    want = rng.generate("uniform", (4096,), torch.float64, 11, "u64/w")
    assert r.dtype == torch.float32 and torch.equal(r, want.float())   # round to nearest even of the float64 draw
    edge = sh.run(t, torch.zeros(1), executor="cpu")[0]                 # rounds to 1.0: the value below 1.0
    assert float(rng.generate("uniform", (1,), torch.float64, KEY_F64_NEAR_ONE, "t/u").float()) == 1.0
    assert float(edge) == 1.0 - 2.0 ** -24


@pytest.mark.semantics("SEM-RAND-4")
def test_compiled_uniform_stays_below_one():
    r = sh.run(t, torch.zeros(1), executor="cpu")[0]
    assert float(r.max()) < 1.0


@pytest.mark.semantics("SEM-RAND-4")
def test_bf16_program_uniform_stays_below_one():
    def u16(x):
        return ops.rand([1 << 14], "f16", key=7, name="v")
    r = sh.run(u16, torch.zeros(1, dtype=torch.bfloat16), executor="cpubf16")
    assert float(r.max()) < 1.0


# ============================================================================= randn / normal

@pytest.mark.semantics("SEM-RANDN-1")
def test_randn_inputs_and_refusals():
    assert ops.randn([3], key=1).dtype == torch.float32
    assert ops.randn_like(torch.zeros(2, 2, dtype=torch.float16), key=1).dtype == torch.float16

    def intd(x):
        return ops.randn([3], "i32", key=1)
    with sh.raises_code("shape_mismatch"):
        sh.run(intd, torch.zeros(1))
    with pytest.raises(ValueError):
        ops.randn([3], "bool", key=1)
    z = ops.randn([16], key=2, name="normal")
    assert torch.equal(ops.normal([16], 1.5, 2.0, key=2), z * 2.0 + 1.5)


@pytest.mark.semantics("SEM-RANDN-2")
def test_normal_definition_and_accuracy():
    n = 1 << 18
    K = rng.stream_key(3, "acc")
    h = rng._mix_t(torch.arange(n, dtype=torch.int64) ^ rng.as_i64(K))
    m = rng._shr(h, 11) & ((1 << 52) - 1)
    qq = (m * 2 + 1).double() * 2.0 ** -54
    flip = h < 0                                               # bit 63
    z64 = rng.generate("normal", (n,), torch.float64, 3, "acc")
    want = torch.where(flip, -torch.special.ndtri(qq), torch.special.ndtri(qq))
    assert float(((z64 - want).abs() / want.abs()).max()) <= 1.13e-9
    q32 = qq.float().double()
    w32 = torch.where(flip, -torch.special.ndtri(q32), torch.special.ndtri(q32))
    z32 = rng.generate("normal", (n,), torch.float32, 3, "acc")
    nz = w32 != 0
    ulp = torch.from_numpy(np.spacing(np.abs(w32.float().numpy())).astype(np.float64))
    assert float(((z32.double() - w32).abs() / ulp)[nz].max()) <= 5.6
    assert torch.equal(torch.signbit(z32), ~flip)              # bit 63 set: positive, zeros included
    for dt in (torch.float16, torch.bfloat16):
        assert torch.equal(rng.generate("normal", (n,), dt, 3, "acc"), z32.to(dt))


@pytest.mark.semantics("SEM-RANDN-3")
@pytest.mark.parametrize("backend", BACKENDS)
def test_normal_range_and_zeros(backend):
    vals32 = [float(_at("normal", torch.float32, h, backend)) for h in EDGE_H]
    vals64 = [float(_at("normal", torch.float64, h, backend)) for h in EDGE_H]
    assert vals32[0] == -8.29236125946045 and vals32[2] == 8.29236125946045
    assert vals64[0] == -8.292361069819783 and vals64[2] == 8.292361069819783
    assert [math.copysign(1, v) for v in vals32[3:]] == [1, 1, -1] and vals32[3:] == [0.0, 0.0, 0.0]
    assert math.copysign(1, vals32[1]) == -1 and vals32[1] == 0.0
    assert all(v != 0 and abs(v) == 1.3914582139058713e-16 for v in vals64[3:] + [vals64[1]])
    big = rng.generate("normal", (1 << 20,), torch.float32, 1, "r", backend=backend)
    assert bool(torch.isfinite(big).all()) and float(big.abs().max()) <= 8.29236125946045


@pytest.mark.semantics("SEM-RANDN-4")
def test_compiled_normal_is_mul_then_add_rounded():
    cpu, ref = _drop_on("cpu")[3], _drop_on("ref")[3]
    z = ops.randn([64], key=9, name="_drop/n")
    # the constants keep their float64 value; each op rounds once to float32
    assert torch.equal(cpu, ((z.double() * 0.7).float().double() + 1.3).float())
    assert torch.equal(ref, z.double() * 0.7 + 1.3)
    # eager PyTorch rounds the constants to float32 first, so the last bit can differ
    e = ops.normal([64], 1.3, 0.7, key=9, name="_drop/n")
    assert torch.equal(e, z * torch.tensor(0.7) + torch.tensor(1.3))
    assert (cpu.double() - e.double()).abs().max() <= 2 * float(torch.finfo(torch.float32).eps) * 3
    sh.golden("normal/scaled_cpu", cpu)


@pytest.mark.semantics("SEM-RANDN-5")
def test_normal_zero_mean_sign_matches_eager():
    def t(x):   # site "t/n": the standard normal draw is -0.0 (KEY_NORMAL_NEG_ZERO)
        return ops.normal([1], 0.0, 1.0, key=KEY_NORMAL_NEG_ZERO, name="n")
    assert torch.signbit(ops.randn([1], key=KEY_NORMAL_NEG_ZERO, name="t/n")).all()
    eager = ops.normal([1], 0.0, 1.0, key=KEY_NORMAL_NEG_ZERO, name="t/n")
    assert not torch.signbit(eager).any()
    for ex in ("cpu", "ref"):
        got = sh.run(t, torch.zeros(1), executor=ex)
        assert got.item() == 0.0 and not torch.signbit(got).any(), ex


# ============================================================================= bernoulli

@pytest.mark.semantics("SEM-BERNOULLI-1")
def test_bernoulli_inputs_and_refusals():
    assert ops.bernoulli([3], key=1).dtype == torch.bool
    f = ops.bernoulli([64], 0.5, "f64", key=1)
    assert f.dtype == torch.float64 and set(f.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(f, ops.bernoulli([64], 0.5, key=1).double())
    for p in (1.5, -0.1):
        def g(x):
            return ops.bernoulli([3], p, key=1)
        with sh.raises_code("shape_mismatch"):
            sh.run(g, torch.zeros(1))
        with pytest.raises(ValueError):
            ops.bernoulli([3], p, key=1)
    with pytest.raises(ValueError):
        ops.bernoulli([3], 0.5, "i64", key=1)


@pytest.mark.semantics("SEM-BERNOULLI-2")
@pytest.mark.parametrize("backend", BACKENDS)
def test_bernoulli_threshold_rule(backend):
    for p in (0.0, 1.0, 0.3, 2.0 ** -60, 0.5):
        T = math.ceil(p * 2.0 ** 53)
        for h in EDGE_H + [(T << 11) - 1 if T else 0, (T << 11) & M64, 1 << 11]:
            got = bool(_at("bernoulli", torch.bool, h, backend, p=p))
            assert got == ((h >> 11) < T), (p, hex(h))
    # p = 0 never, p = 1 always; p at or below 2**-53 is drawn with probability 2**-53
    assert bool(_at("bernoulli", torch.bool, 0, backend, p=2.0 ** -60))
    assert not bool(_at("bernoulli", torch.bool, 0, backend, p=0.0))
    assert bool(_at("bernoulli", torch.bool, M64, backend, p=1.0))


# ============================================================================= randint

@pytest.mark.semantics("SEM-RANDINT-1")
def test_randint_inputs_and_refusals():
    assert ops.randint(0, 5, [3], key=1).dtype == torch.int64
    assert ops.randint(0, 5, [3], "i32", key=1).dtype == torch.int32
    for lo, hi, dt in [(5, 5, "i64"), (0, (1 << 31) + 1, "i64"), (-(1 << 31), 1 << 31, "i32"), (0, 5, "f32"),
                       ((1 << 31) - 1, (1 << 31) + 1, "i32")]:
        def g(x):
            return ops.randint(lo, hi, [3], dt, key=1)
        with sh.raises_code("shape_mismatch"):
            sh.run(g, torch.zeros(1))
        with pytest.raises(ValueError):
            ops.randint(lo, hi, [3], dt, key=1)
    a = ops.randint(-(1 << 40), -(1 << 40) + (1 << 31), [8], key=1)
    assert int(a.min()) >= -(1 << 40)


@pytest.mark.semantics("SEM-RANDINT-2")
@pytest.mark.parametrize("backend", BACKENDS)
def test_randint_bits_and_endpoints(backend):
    for lo, hi, dt in [(-5, 7, torch.int64), (-(1 << 31), 0, torch.int32), (0, 1, torch.int64),
                       (0, 1 << 31, torch.int64), (100, 50357, torch.int32)]:
        for h in EDGE_H + [0xFFFFFFFF, 0x0123456789ABCDEF]:
            got = int(_at("randint", dt, h, backend, low=lo, high=hi))
            assert got == lo + (((h >> 32) * (hi - lo)) >> 32), (lo, hi, hex(h))
        assert int(_at("randint", dt, 0, backend, low=lo, high=hi)) == lo
        assert int(_at("randint", dt, M64, backend, low=lo, high=hi)) == hi - 1


# ============================================================================= dropout

@pytest.mark.semantics("SEM-DROPOUT-1")
def test_dropout_identity_cases_and_refusals():
    x = sh.seeded(16)
    assert ops.dropout(x, 0.0) is x and ops.dropout(x, 0.5, training=False) is x
    assert ops.dropout(x, 0.0, key=1) is x

    def ident(x):
        return ops.dropout(x, 0.0) + F.dropout(x, 0.9, training=False) + ops.dropout(x, 0.7, training=False)
    nf = sh.native(ident, x)
    assert nf.sites == () and torch.equal(nf(x), (x.double() * 3))
    for p in (1.0, -0.1):
        def g(x):
            return ops.dropout(x, p)
        with sh.raises_code("type_error"):
            sh.run(g, x)
        with pytest.raises(ValueError):
            ops.dropout(x, p, key=1)

    def intx(x):
        return ops.dropout(x, 0.5, key=1)
    xi = torch.arange(8, dtype=torch.int64)
    assert sh.native(intx, xi).program.outputs[0].type.dtype == torch.float32
    assert ops.dropout(xi, 0.5, key=1).dtype == torch.float32

    def fdrop(x):
        return F.dropout(x, 0.25)
    assert torch.equal(sh.run(fdrop, x), sh.run(lambda_free_dropout, x))


def lambda_free_dropout(x):
    return ops.dropout(x, 0.25, name="dropout#0")


lambda_free_dropout.__name__ = "fdrop"


@pytest.mark.semantics("SEM-DROPOUT-2")
def test_dropout_mask_scale_and_specials():
    x = _drop_input()
    cpu, ref = _drop_on("cpu"), _drop_on("ref")
    for out_c, out_r, p, name in zip(cpu, ref, (0.1, 0.5, 0.3), "abc"):
        keep = rng.generate("bernoulli", tuple(x.shape), torch.bool, 9, f"_drop/{name}", p=1.0 - p)
        c = 1.0 / (1.0 - p)
        want = torch.where(keep, (x.double() * c).float(), torch.zeros(()))   # float64 c, one rounding
        assert sh.bits(out_c) == sh.bits(want)                               # NaN payloads, -0, inf kept as computed
        assert sh.bits(out_r.float()) == sh.bits(out_c)                      # the reference rounded once
        e = ops.dropout(x, p, key=9, name=f"_drop/{name}")                    # eager: c rounded to float32 first
        assert sh.bits(e) == sh.bits(torch.where(keep, x * torch.tensor(c, dtype=torch.float32), torch.zeros(())))
        fin = torch.isfinite(x)
        assert torch.equal(torch.isnan(e), torch.isnan(out_c))
        assert float((e[fin].double() - out_c[fin].double()).abs().max()) <= float(x[fin].abs().max()) * 2.4e-7
        assert sh.as_bits(out_c[~keep]) == [0] * int((~keep).sum())          # dropped: +0.0 for every input
        assert bool(keep.any()) and bool((~keep).any())
    sh.golden("dropout/specials_cpu", *cpu[:3])


@pytest.mark.semantics("SEM-DROPOUT-2")
def test_dropout_overflow_is_the_correctly_rounded_infinity():
    def big(x):
        return ops.dropout(x, 0.1, key=9, name="a")
    x = sh.tensor_from_bits([0x7F7FFFFF] * 16)
    eager = ops.dropout(x, 0.1, key=9, name="big/a")
    assert bool(torch.isinf(eager).any())
    got = sh.run(big, x, executor="cpu")        # the kept x * c is past float32: +inf, as eagerly
    assert torch.equal(got, eager)


@pytest.mark.semantics("SEM-DROPOUT-3")
def test_dropout_gradient_uses_the_same_mask():
    def loss(x: Tensor[64, "f64"]) -> Tensor["f64"]:
        return ops.sum(ops.dropout(x, 0.3, key=5, name="d"))
    f = truestar.native(loss)
    x = sh.seeded(64, dtype=torch.float64)
    _, g = truestar.grad(f, wrt="x")(x)
    keep = rng.generate("bernoulli", (64,), torch.bool, 5, "loss/d", p=0.7)
    c = torch.tensor(1.0 / (1.0 - 0.3), dtype=torch.float64)
    assert torch.equal(g, torch.where(keep, c, torch.zeros((), dtype=torch.float64)))


# ============================================================================= multinomial

@pytest.mark.semantics("SEM-MULTINOMIAL-1")
def test_multinomial_inputs_and_refusals():
    def mn(w):
        return ops.multinomial(w, num_samples=2)
    assert sh.run(mn, torch.ones(2, 5)).dtype == torch.int64 and sh.run(mn, torch.ones(2, 5)).shape == (2, 2)
    assert sh.run(mn, torch.ones(5)).shape == (2,)
    for w in (torch.ones(2, 2, 3), torch.ones(3, dtype=torch.int64)):
        with sh.raises_code("shape_mismatch"):
            sh.run(mn, w)
    for w in (torch.zeros(4), torch.tensor([1.0, -1.0, 2.0]), torch.tensor([1.0, float("inf")]),
              torch.tensor([1.0, float("nan")]), torch.tensor([[1.0, 1.0], [0.0, 0.0]])):
        with pytest.raises(ir.IRError):
            sh.run(mn, w)

    def bad_n(w):
        return ops.multinomial(w, 0)

    def bad_seed(w):
        return ops.multinomial(w, 1, seed=-1)

    def int_off(w):
        return ops.multinomial(w, 1, offset=3)
    for f, code in [(bad_n, "shape_mismatch"), (bad_seed, "shape_mismatch"), (int_off, "type_error")]:
        with sh.raises_code(code):
            sh.run(f, torch.ones(3))


@pytest.mark.semantics("SEM-MULTINOMIAL-1")
def test_eager_multinomial_refuses_what_the_compiled_op_refuses():
    for w, kw in ((torch.tensor([-1.0, 2.0]), {}), (torch.tensor([1.0, float("nan")]), {}), (torch.zeros(3), {}),
                  (torch.ones(3), {"seed": -1}), (torch.ones(2, 2, 2), {}), (torch.ones(3, dtype=torch.int64), {})):
        with pytest.raises((ValueError, ir.IRError)):
            ops.multinomial(w, 2, **kw)
    with pytest.raises((ValueError, ir.IRError)):
        ops.multinomial(torch.ones(3), 0)


@pytest.mark.semantics("SEM-MULTINOMIAL-2")
def test_multinomial_inverse_cdf_rule():
    w = torch.tensor([[0.0, 1.0, 0.0, 2.0, 0.0], [3.0, 0.0, 0.0, 0.0, 1e-30], [1.0, 1.0, 1.0, 1.0, 0.0],
                      [0.25, 0.5, 0.125, 0.125, 0.0]], dtype=torch.float64)
    n = 64
    got = ops.multinomial(w, n, seed=5, offset=2)
    for r in range(4):
        cum = torch.cumsum(w[r], 0).tolist()
        last = max(k for k in range(5) if w[r, k] > 0)
        for s in range(n):
            target = uniform01(5, 2, r * n + s) * cum[-1]
            want = min(sum(1 for c in cum if c <= target), last)
            assert int(got[r, s]) == want
            assert w[r, want] > 0                                   # a zero weight is never drawn
    # target exactly on a running sum: the next category
    seed = next(s for s in range(100) if uniform01(s, 0, 0) >= 0.5)
    u = uniform01(seed, 0, 0)
    w2 = torch.tensor([u, 1.0 - u], dtype=torch.float64)
    assert float(w2.sum()) == 1.0
    assert int(ops.multinomial(w2, 1, seed=seed)[0]) == 1

    def mn(w):
        return ops.multinomial(w, num_samples=1, seed=seed)
    assert int(sh.run(mn, w2)[0]) == 1


@pytest.mark.semantics("SEM-MULTINOMIAL-3")
def test_multinomial_same_on_eager_reference_and_cpu():
    w = torch.cat([torch.tensor([[0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0], [1e-30, 1.0, 1e30, 0.0, 0.0, 0.0, 0.0, 3.0]]),
                   sh.seeded(6, 8, seed=2).abs()])

    def mn(w, o):
        return ops.multinomial(w, num_samples=16, seed=11, offset=o)
    off = torch.tensor(4)
    ref, cpu = sh.run(mn, w, off), sh.run(mn, w, off, executor="cpu")
    eager = ops.multinomial(w, 16, seed=11, offset=4)
    assert torch.equal(ref, eager) and torch.equal(cpu, eager) and cpu.dtype == torch.int64
    assert not torch.equal(eager, ops.multinomial(w, 16, seed=11, offset=5))
    sh.golden("multinomial/mixed_cpu", cpu)


# ============================================================================= top_p_filter

@pytest.mark.semantics("SEM-TOP_P_FILTER-1")
def test_top_p_inputs():
    out = _topp_on("ref")
    x = _topp_input()
    assert all(o.shape == x.shape and o.dtype == torch.float64 for o in out)
    assert all(o.dtype == torch.float32 for o in _topp_on("cpu"))
    for o in out:   # every entry is the input entry or -inf
        same = (o == x.double()) | (torch.isnan(o) & torch.isnan(x.double()))
        assert bool((same | (o == NINF)).all())
    td = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    assert ops.top_p_filter(td, 0.5).dtype == torch.float64

    def sym(x: Tensor[2, "V"]):
        return ops.top_p_filter(x, 0.5)
    with sh.raises_code("fixed size last dim"):
        truestar.native(sym, dims={"V": (1, None)})


@pytest.mark.semantics("SEM-TOP_P_FILTER-2")
def test_top_p_rule_on_reference_matches_eager_recipe():
    x = _topp_input().double()
    for out, (p, mk) in zip(_topp_on("ref"), [(0.5, 1), (0.5, 2), (1.0, 1), (0.8, 1)]):
        assert torch.equal(out, ops.top_p_filter(x, p, min_keep=mk))
        sv, order = torch.sort(x, dim=-1, stable=True)
        cum = sv.softmax(-1).cumsum(-1)
        drop = cum <= 1 - p
        drop[..., x.shape[-1] - mk:] = False
        want = x.masked_fill(drop.scatter(-1, order, drop), NINF)
        assert torch.equal(out, want)


@pytest.mark.semantics("SEM-TOP_P_FILTER-3")
def test_top_p_ties_and_special_rows():
    for ex in ("ref", "cpu"):
        h, h2, one, _ = [o.double() for o in _topp_on(ex)]
        assert h[0].tolist() == [NINF, NINF, 0.0, 0.0]                  # ties: the lower index goes first
        assert h2[3].tolist() == [10.0, NINF, NINF, 0.0]               # min_keep keeps the last sorted (highest index tie)
        assert h[1].tolist() == [NINF, 1.0, NINF, NINF]
        assert h[2].tolist() == [NINF] * 4 and one[2].tolist() == [NINF] * 4   # all -inf: softmax NaN, nothing removed
        assert one[4].tolist() == [NINF, 0.0, 1.0, 2.0]                # p = 1 removes zero probability tokens
    # whether a probability underflows is decided in the executor's dtype: float64 keeps exp(-202)
    row = torch.tensor([[-200.0, 0.0, 1.0, 2.0]])
    assert sh.run(_topp_p1, row).tolist() == [[-200.0, 0.0, 1.0, 2.0]]
    nanrow = torch.tensor([[float("nan"), 1.0, 2.0], [float("inf"), 1.0, 2.0]])
    for row in (ops.top_p_filter(nanrow, 0.5), sh.run(_topp_one, nanrow)):
        assert torch.equal(torch.isnan(row), torch.isnan(nanrow)) and torch.equal(row[1].double(), nanrow[1].double())


def _topp_one(x):
    return ops.top_p_filter(x, 0.5)


def _topp_p1(x):
    return ops.top_p_filter(x, 1.0)


@pytest.mark.semantics("SEM-TOP_P_FILTER-4")
def test_top_p_compiled_cpu():
    cpu, ref = _topp_on("cpu"), _topp_on("ref")
    for c, r in zip(cpu, ref):
        assert torch.equal(c.double(), r)
    sh.golden("top_p_filter/rows_cpu", *cpu)
    # float32 underflows exp(-202) to 0 and removes the token, float64 keeps it: the first call check
    # refuses the compiled result instead of returning it
    from truestar.compiler.runtime import ProgramMismatchError
    with pytest.raises(ProgramMismatchError):
        sh.run(_topp_p1, torch.tensor([[-200.0, 0.0, 1.0, 2.0]]), executor="cpu")


@pytest.mark.semantics("SEM-TOP_P_FILTER-5")
def test_top_p_min_keep_zero_same_eager_and_compiled():
    lg = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)

    def tp(x):
        return ops.top_p_filter(x, 0.5, min_keep=0)
    assert torch.equal(sh.run(tp, lg), ops.top_p_filter(lg, 0.5, min_keep=0))


# ============================================================================= checkpoint

@truestar.native
def _ck_block(x: Tensor[4, 3, "f64"], w: Tensor[3, 3, "f64"]):
    return ops.dropout(ops.tanh(x @ w), 0.5)


@truestar.native
def _ck_block32(x: Tensor[4, 3], w: Tensor[3, 3]):
    return ops.dropout(ops.tanh(x @ w), 0.5)


def ck_loss(x: Tensor[4, 3, "f64"], w: Tensor[3, 3, "f64"], ck: bool = True) -> Tensor["f64"]:
    if ck:
        y = ops.checkpoint(_ck_block, x, w)
    else:
        y = _ck_block(x, w)
    return ops.sum(y * y)


def ck_loss32(x: Tensor[4, 3], w: Tensor[3, 3], ck: bool = True) -> Tensor[()]:
    if ck:
        y = ops.checkpoint(_ck_block32, x, w)
    else:
        y = _ck_block32(x, w)
    return ops.sum(y * y)


@pytest.mark.semantics("SEM-CHECKPOINT-1")
def test_checkpoint_inputs():
    def blk(x, w):
        return ops.tanh(x @ w)
    x, w = sh.seeded(2, 3), sh.seeded(3, 3, seed=1)
    assert torch.equal(ops.checkpoint(blk, x, w), blk(x, w))

    def bad(x):
        return ops.checkpoint(blk, x, x)
    with sh.raises_code("type_error"):
        sh.run(bad, sh.seeded(3, 3))
    prog = truestar.native(ck_loss).specialize(ck=True).program
    assert [n.op for n in prog.nodes][0] == "custom_grad"


@pytest.mark.semantics("SEM-CHECKPOINT-2")
def test_checkpoint_values_and_gradients_identical_on_reference():
    x, w = sh.seeded(4, 3, dtype=torch.float64), sh.seeded(3, 3, seed=1, dtype=torch.float64)
    f1, f2 = truestar.native(ck_loss), truestar.native(ck_loss)
    assert f1.specialize(ck=True).sites == ("ck_loss/_ck_block#0/dropout#0",) * 2   # forward and recompute
    a = truestar.grad(f1, wrt=["x", "w"])(x, w, ck=True)
    b = truestar.grad(f2, wrt=["x", "w"])(x, w, ck=False)
    assert sh.bits(a[0]) == sh.bits(b[0])
    assert all(sh.bits(p) == sh.bits(q) for p, q in zip(a[1], b[1]))


@pytest.mark.semantics("SEM-CHECKPOINT-3")
def test_checkpoint_compiled_cpu_within_rounding():
    from truestar.compiler import CompiledExecutor
    ex = CompiledExecutor("cpu", "float32")
    x, w = sh.seeded(4, 3), sh.seeded(3, 3, seed=1)
    g1, g2 = truestar.native(executor=ex)(ck_loss32), truestar.native(executor=ex)(ck_loss32)
    a = truestar.grad(g1, wrt=["x", "w"])(x, w, ck=True)
    b = truestar.grad(g2, wrt=["x", "w"])(x, w, ck=False)
    ref = truestar.grad(truestar.native(ck_loss32), wrt=["x", "w"])(x, w, ck=False)
    for p, q, r in zip([a[0], *a[1]], [b[0], *b[1]], [ref[0], *ref[1]]):
        assert torch.allclose(p.double(), q.double(), rtol=1e-5, atol=1e-6)
        assert torch.allclose(p.double(), r, rtol=1e-5, atol=1e-6)
        assert torch.equal((p == 0), (q == 0))                  # the same dropout mask


# ============================================================================= debug_print

SPECIAL_BITS = [0x7FC00001, 0xFFC12345, 0x80000000, 0, 0x7F800000, 0xFF800000, 1, 0x007FFFFF, 0x3F800000]


def _dp(x):
    return ops.debug_print(x, "v")


@pytest.mark.semantics("SEM-DEBUG_PRINT-1")
def test_debug_print_is_the_identity():
    x = sh.tensor_from_bits(SPECIAL_BITS)
    assert ops.debug_print(x, "e") is x
    with truestar.debug.capture():
        ref = sh.run(_dp, x)
        cpu = sh.run(_dp, x, executor="cpu")
    assert sh.as_bits(ref.float()) == SPECIAL_BITS and sh.as_bits(cpu) == SPECIAL_BITS
    sh.golden("debug_print/specials_cpu", cpu)

    def bad(x):
        return ops.debug_print(x, 3)
    with sh.raises_code("type_error"):
        sh.run(bad, x)

    def loss(x: Tensor[5, "f64"]) -> Tensor["f64"]:
        return ops.sum(ops.debug_print(x, "g") * x)
    xs = sh.seeded(5, dtype=torch.float64)
    with truestar.debug.capture():
        _, g = truestar.grad(truestar.native(loss), wrt="x")(xs)
    assert torch.equal(g, 2 * xs)


@pytest.mark.semantics("SEM-DEBUG_PRINT-2")
def test_debug_print_records_once_per_run():
    x = sh.tensor_from_bits(SPECIAL_BITS)
    nf = sh.native(_dp, x, executor="cpu")
    with truestar.debug.capture() as got:
        nf(x)
        nf(x)
    assert len(got) == 2 and all(lbl == "v" for lbl, _ in got)
    assert all(v.dtype == torch.float64 and sh.as_bits(v.float()) == SPECIAL_BITS for _, v in got)
    with truestar.debug.capture() as got:
        ops.debug_print(x, "e", summary=True)
    assert len(got) == 1 and got[0][0] == "e"
