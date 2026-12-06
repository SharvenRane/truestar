"""Every random stream is keyed by logical coordinates only: (key, site, streams, flat element index).

No bit may depend on a launch setting (block size, warp count, grid size, SM count, the torch chunk
size), on where a size falls against a block boundary (sizes straddle 40,960 = 40 x 1024 elements,
where a sampler seeded per thread changes between a 40 SM and a 58 SM GPU), on the GPU vendor (one
committed hash per draw, checked on the CPU, an NVIDIA GPU and an AMD GPU), or on the host's
library exp (keyed token sampling). See docs/RANDOM.md.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
import torch

from truestar import rng

CUDA = torch.cuda.is_available()
try:
    import triton  # noqa: F401
    TRITON = CUDA
except ImportError:  # pragma: no cover
    TRITON = False

SIZES = (40_959, 40_960, 40_961, 81_921)
CASES = [
    ("uniform", torch.float32, {}), ("uniform", torch.float64, {}), ("uniform", torch.float16, {}),
    ("uniform", torch.bfloat16, {}), ("normal", torch.float32, {}), ("normal", torch.float64, {}),
    ("normal", torch.float16, {}), ("normal", torch.bfloat16, {}),
    ("bernoulli", torch.bool, {"p": 0.3}), ("bernoulli", torch.float32, {"p": 0.9}),
    ("randint", torch.int64, {"low": -5, "high": 17}), ("randint", torch.int32, {"low": 0, "high": 1000}),
]
IDS = [f"{d}-{str(t)[6:]}" for d, t, _ in CASES]
KEY, SITE, STREAMS = 2 ** 63 + 11, "keying", (3, 40_960)


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return t.view(torch.uint8).numpy().tobytes()


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(_bits(t)).hexdigest()[:16]


def _ref(dist, n, dtype, kw, start=0):
    return rng.generate(dist, (n,), dtype, KEY, SITE, STREAMS, device="cpu", backend="torch", start=start, **kw)


# ----------------------------------------------------------------------------- CPU (any host)

def test_definition_holds_on_both_sides_of_40960():
    """The python definition (one element at a time) equals the vectorized draw at the indices
    around 40,960 and 81,920, where a per thread or per block seeding would switch streams."""
    K = rng.stream_key(KEY, SITE, STREAMS)
    for dist, dtype, kw in CASES:
        whole = _ref(dist, 81_925, dtype, kw)
        for i in list(range(40_955, 40_966)) + list(range(81_915, 81_925)):
            want = rng.element(dist, K, i, dtype, kw.get("p"), kw.get("low", 0), kw.get("high"))
            got = whole[i].item()
            assert got == want or (got != got and want != want), (dist, dtype, i, got, want)


@pytest.mark.parametrize("chunk", [1000, 40_960, 40_961])
def test_torch_chunk_size_does_not_change_bits(monkeypatch, chunk):
    """The torch path works in chunks (rng._CHUNK); any chunk size gives the same bits, for single
    draws and for batched draws (one stream per row)."""
    want = {(d, t): _ref(d, 81_921, t, kw) for d, t, kw in CASES}
    wantb = {(d, t): rng.generate_batch(d, (3, 27_307), t, KEY, SITE, STREAMS, **kw) for d, t, kw in CASES}
    monkeypatch.setattr(rng, "_CHUNK", chunk)
    for d, t, kw in CASES:
        assert _bits(_ref(d, 81_921, t, kw)) == _bits(want[(d, t)]), (d, t, chunk)
        got = rng.generate_batch(d, (3, 27_307), t, KEY, SITE, STREAMS, **kw)
        assert _bits(got) == _bits(wantb[(d, t)]), (d, t, chunk, "batch")


def test_pieces_compose_across_the_block_boundary():
    """A draw made in pieces that split at 40,959 / 40,960 / 40,961 equals the draw made at once."""
    for d, t, kw in CASES:
        whole = _ref(d, 81_921, t, kw)
        for cut in (40_959, 40_960, 40_961):
            a = _ref(d, cut, t, kw)
            b = _ref(d, 81_921 - cut, t, kw, start=cut)
            assert _bits(torch.cat([a, b])) == _bits(whole), (d, t, cut)


# Committed hashes of each draw (sha256 of the little endian bytes, first 16 hex digits). Every
# backend on every device must give them: the torch and numba CPU paths on any host, torch on a GPU
# and the Triton kernel on an NVIDIA and an AMD GPU.
# Taken from the Radeon 780M run of d8079663 (CPU torch, CPU numba, GPU torch, Triton all equal),
# equal to the RTX 5060 run of d8079663 (the same four paths) before this commit.
EXPECTED = {
    'uniform-float32/40959': 'f9096abaa496f20e',
    'uniform-float32/40960': 'c183fdc8877c9149',
    'uniform-float32/40961': 'e51812daf90fbdf7',
    'uniform-float32/81921': '78ec1909da289d4b',
    'uniform-float64/40959': '32b524885a0237b5',
    'uniform-float64/40960': '08268eba57b792cf',
    'uniform-float64/40961': '132b2287d08af1d2',
    'uniform-float64/81921': 'd15942c1d8b0b3d9',
    'uniform-float16/40959': 'a295d74d5684465a',
    'uniform-float16/40960': 'a47c83534d79219f',
    'uniform-float16/40961': 'ff5c2fbd272561d5',
    'uniform-float16/81921': 'ccacfb981cac5818',
    'uniform-bfloat16/40959': 'dc2010dac4758059',
    'uniform-bfloat16/40960': '56054a77641c1e7c',
    'uniform-bfloat16/40961': '7f0194bedd4f1434',
    'uniform-bfloat16/81921': '2569f45316c67bde',
    'normal-float32/40959': '7e3981c6dbc73bed',
    'normal-float32/40960': '54e87bbdae8b3d31',
    'normal-float32/40961': '1dce724ae58aad2e',
    'normal-float32/81921': '19cd49851b9aeeb7',
    'normal-float64/40959': 'd6224587a60fa70c',
    'normal-float64/40960': '002968c2a66dc174',
    'normal-float64/40961': '93e7ff5f57bcd4c2',
    'normal-float64/81921': 'e4888c4c2fd6cba8',
    'normal-float16/40959': 'bae9bddb474b6f36',
    'normal-float16/40960': 'df6a6ea8abec8833',
    'normal-float16/40961': '133dd872ef97f489',
    'normal-float16/81921': '7d39e134fb1cde02',
    'normal-bfloat16/40959': '51da2fca3b5b1bc8',
    'normal-bfloat16/40960': 'ae25995547c6133d',
    'normal-bfloat16/40961': '29ed17d34d09fe14',
    'normal-bfloat16/81921': 'f883dc5353c28a8a',
    'bernoulli-bool/40959': '01cb07d2e32f3686',
    'bernoulli-bool/40960': 'f3b324b92225bb0e',
    'bernoulli-bool/40961': '5645335935acf8c5',
    'bernoulli-bool/81921': 'e650e00eec047adb',
    'bernoulli-float32/40959': '490c25920cf46573',
    'bernoulli-float32/40960': 'db50b43a78744b34',
    'bernoulli-float32/40961': 'bcc14d94e1269a1a',
    'bernoulli-float32/81921': '7280f6746f7cc8d0',
    'randint-int64/40959': 'febe08422f14eff2',
    'randint-int64/40960': 'e96db22906b5b335',
    'randint-int64/40961': '834ae67ebc87c17a',
    'randint-int64/81921': '38ba6fd2787f5b6e',
    'randint-int32/40959': 'bade0bcbdcb290ee',
    'randint-int32/40960': 'fb5653239910d8d4',
    'randint-int32/40961': '728be2a80a24abe2',
    'randint-int32/81921': 'b6a668d97fdbeeb2',
}


def _all_hashes(device: str, backend: str):
    out = {}
    for (d, t, kw), name in zip(CASES, IDS):
        for n in SIZES:
            g = rng.generate(d, (n,), t, KEY, SITE, STREAMS, device=device, backend=backend, **kw)
            out[f"{name}/{n}"] = _sha(g)
    return out


def _cpu_backends():
    out = ["torch"]
    try:
        import numba  # noqa: F401
        out.append("numba")
    except ImportError:  # pragma: no cover
        pass
    return out


@pytest.mark.parametrize("backend", _cpu_backends())
def test_cpu_draws_match_the_committed_hashes(backend):
    got = _all_hashes("cpu", backend)
    assert got == EXPECTED, f"hashes on this host ({backend}): {got}"


# ----------------------------------------------------------------------------- GPU (any vendor)

class _Forced:
    """Stands in for the Triton element kernel and launches it with a forced block and warp count
    (and the grid that block size needs), whatever generate_triton asked for."""

    def __init__(self, kernel, block, warps):
        self.kernel, self.block, self.warps = kernel, block, warps

    def __getitem__(self, grid):
        def launch(*args, **kw):
            n = int(args[1])
            kw["BLOCK"], kw["num_warps"] = self.block, self.warps
            return self.kernel[((n + self.block - 1) // self.block,)](*args, **kw)
        return launch


ELEM_LAUNCH = [(128, 1), (256, 2), (1024, 4), (4096, 8)]


@pytest.mark.skipif(not TRITON, reason="needs a GPU and Triton")
@pytest.mark.parametrize("block,warps", ELEM_LAUNCH)
def test_triton_element_kernel_bits_do_not_depend_on_block_or_warps(monkeypatch, block, warps):
    real = rng._triton_kernel()
    monkeypatch.setitem(rng._TRITON, "k", _Forced(real, block, warps))
    monkeypatch.setitem(rng.NORMAL_LAUNCH, False, (block, warps))
    for d, t, kw in CASES:
        if d == "normal" and t == torch.float64:
            continue   # the persistent float64 kernel: next test
        for n in SIZES:
            got = rng.generate(d, (n,), t, KEY, SITE, STREAMS, device="cuda", backend="triton", **kw)
            assert _bits(got) == _bits(_ref(d, n, t, kw)), (d, t, n, block, warps)
        # the device key path (a compiled step's key never read on the host)
        if rng.device_key_ok(d, t):
            kt = rng.stream_key_tensor(torch.tensor(rng.as_i64(KEY), device="cuda"), SITE,
                                       [torch.tensor(s, device="cuda") for s in STREAMS])
            got = rng.generate_triton(d, (40_961,), t, kt, kw.get("p"), kw.get("low", 0), kw.get("high"))
            assert _bits(got) == _bits(_ref(d, 40_961, t, kw)), (d, t, "device key", block, warps)


@pytest.mark.skipif(not TRITON, reason="needs a GPU and Triton")
@pytest.mark.parametrize("sms", [1, 40, 58, 80])
def test_float64_normal_bits_do_not_depend_on_the_sm_count(monkeypatch, sms):
    """The float64 normal kernel sizes its persistent grid from the SM count: 40 (T4) and 58 (L4)
    must give the bits 1 and 80 give, for each launch table setting."""
    dev = str(torch.device("cuda", torch.cuda.current_device()))
    monkeypatch.setitem(rng._SM_COUNT, dev, sms)
    for launch in [(2048, 256, 4), (512, 16, 1), (1024, 32, 2)]:
        monkeypatch.setitem(rng.NORMAL_LAUNCH, True, launch)
        for n in SIZES:
            got = rng.generate("normal", (n,), torch.float64, KEY, SITE, STREAMS, device=dev, backend="triton")
            assert _bits(got) == _bits(_ref("normal", n, torch.float64, {})), (n, sms, launch)


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
@pytest.mark.parametrize("backend", ["torch", "triton"] if TRITON else ["torch"])
def test_gpu_draws_match_the_committed_hashes(backend):
    """The same hashes as the CPU: equal on NVIDIA and AMD GPUs (the cross vendor check)."""
    got = _all_hashes("cuda", backend)
    assert got == EXPECTED, f"hashes on {torch.cuda.get_device_name(0)} ({backend}): {got}"


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_dropout_and_batched_draws_match_the_cpu_on_this_gpu():
    x = torch.linspace(-3.0, 3.0, 81_921, dtype=torch.float32)
    want = rng.dropout(x, 0.25, KEY, "keying.dropout", STREAMS, backend="torch")
    got = rng.dropout(x.cuda(), 0.25, KEY, "keying.dropout", STREAMS)
    assert _bits(got) == _bits(want)
    for d, t, kw in CASES:
        a = rng.generate_batch(d, (3, 40_961), t, KEY, SITE, STREAMS, **kw)
        b = rng.generate_batch(d, (3, 40_961), t, KEY, SITE, STREAMS, device="cuda", **kw)
        assert _bits(a) == _bits(b), (d, t)


# ----------------------------------------------------------------------------- keyed token sampling

def _other_host_exp(real):
    """np.exp as another host's math library may round it: one ulp up (NumPy dispatches exp to an
    AVX512F kernel on some CPUs and to the C library on others; neither is correctly rounded)."""
    def exp(x, *a, **k):
        return np.nextafter(real(x, *a, **k), np.inf)
    return exp


def _flips(pick, u: float, monkeypatch) -> list:
    """Logits [a, 0] with a scanned ulp by ulp across the CDF boundary of the draw u: the a whose
    token changes when only the host's exp changes."""
    a = math.log(u / (1.0 - u))
    cands = []
    for _ in range(1500):
        a = np.nextafter(a, -np.inf)
    for _ in range(3000):
        cands.append(float(a))
        a = np.nextafter(a, np.inf)
    base = [pick(np.array([c, 0.0])) for c in cands]
    assert len(set(base)) == 2, "the scan does not cross the boundary"
    real = np.exp
    monkeypatch.setattr(np, "exp", _other_host_exp(real))
    try:
        other = [pick(np.array([c, 0.0])) for c in cands]
    finally:
        monkeypatch.setattr(np, "exp", real)
    return [c for c, x, y in zip(cands, base, other) if x != y]


def test_serve_sampling_does_not_depend_on_the_host_exp(monkeypatch):
    """serve.engine.sample: the token for (logits, seed, index) is the same on any host."""
    from truestar.ir.reference import uniform01
    from truestar.serve.engine import sample
    seed, index = 1234, 7
    flips = _flips(lambda x: sample(x, 1.0, 1.0, seed, index), uniform01(seed, index, 0), monkeypatch)
    assert not flips, f"{len(flips)} logits change token with the host's exp, e.g. {flips[:3]}"


def test_onpolicy_draw_does_not_depend_on_the_host_exp(monkeypatch):
    """onpolicy.sampling.draw: the token for (logits, seed, row, step) is the same on any host."""
    from truestar.onpolicy.sampling import draw
    seed, row, step = 99, 2, 5
    u = np.random.default_rng([seed, row, step]).random()
    flips = _flips(lambda x: draw(x, None, 1.0, seed, row, step), u, monkeypatch)
    assert not flips, f"{len(flips)} logits change token with the host's exp, e.g. {flips[:3]}"


def test_onpolicy_top_p_mask_does_not_depend_on_the_host_exp(monkeypatch):
    """onpolicy.sampling.sampling_mask: the nucleus is cut from round once probabilities."""
    from truestar.onpolicy.sampling import sampling_mask
    top_p = 0.7
    flips = _flips(lambda x: int(sampling_mask(x, 1.0, 0, top_p).sum()), top_p, monkeypatch)
    assert not flips, f"{len(flips)} logits change the nucleus with the host's exp, e.g. {flips[:3]}"
