"""No timing chooses bits (R21-H4, 2026-12-03).

In the default mode a float32 contraction ran on Lumen's GEMM or on the Triton launch by a timed
duel whose winner the tune cache kept, and the two give other bits (kernel/library.py): the same
program on the same GPU changed its output bits when the cache was cleared, after a codegen bump, or
when a noisy round flipped the duel (the B64 MLP: Lumen on an RTX 5060, Triton on an RTX 5070 Ti,
both sm_120). The default mode also timed every launch config of an attention, a convolution and a
row reduction, whose block sizes and warps set the summation order.

Now (kernel/compiler.py, kernel/library.py covers, kernel/triton_backend.py order_candidates):
* the library slot's side is the route rule library.covers (Lumen whenever it takes the operands),
  never timed, never read from the tune cache;
* in every mode a search times only the default and the configs that differ from it in order free
  parameters (ORDER_FREE), and a cached config with another order is refused.

Each test runs a program under several cache and timing states and asks for the same bits.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_bitsrule_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as KC  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import (
    library,  # noqa: E402
    tune,  # noqa: E402
)
from truestar.kernel import triton_backend as tb  # noqa: E402

from _backend_flags import backend_flags  # noqa: E402, F401  (a fixture)


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


@pytest.fixture(autouse=True)
def _precision():
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    yield
    torch.backends.cuda.matmul.fp32_precision = prev


def _fresh(monkeypatch, tag):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix=f"truestar_bitsrule_{tag}_"))


def _bits(t):
    return t.detach().contiguous().view(torch.int32).cpu() if t.dtype == torch.float32 else t.cpu()


# ------------------------------------------------------------------------------- states to compare


def _timing_says(monkeypatch, side):
    """Every timing of the library duel (tune._bench with stat "min") reports ``side`` ten times
    faster: the order of the calls is Triton then Lumen per round (the duel's), so the first of each
    pair is Triton. Other timings run for real."""
    real, n = tune._bench, [0]

    def bench(fn, rep_ms, stat="median"):
        if stat != "min":
            return real(fn, rep_ms, stat)
        n[0] += 1
        triton_call = n[0] % 2 == 1
        fast = (side == "triton") == triton_call
        return 0.1 if fast else 1.0
    monkeypatch.setattr(tune, "_bench", bench)
    return n


def _stale_cache(monkeypatch):
    """A tune cache written by an older version: every lookup whose check accepts a stale entry gets
    it. The library duel's stored choice {"LIB": 0} (Triton) and, for a launch config, the
    candidate of the full search space whose summation order differs most from the default's."""
    real_load, real_peek = tune.load, tune.peek
    stale = [{"LIB": 0}]

    def pick(key, check, real):
        for c in stale:
            if check(c) is None:
                return dict(c)
        return real(key, check)
    monkeypatch.setattr(tune, "load", lambda key, check=None: pick(key, check, real_load))
    monkeypatch.setattr(tune, "peek", lambda key, check=None: pick(key, check, real_peek))
    return stale


def _search_picks_another_order(monkeypatch):
    """tune.search returns the first candidate whose summation order differs from the first (the
    default), as if it had timed fastest; with no such candidate, the last one."""
    real = tune.search

    def search(make_launch, cands):
        best, rec = real(make_launch, list(cands)[:1])
        d = cands[0]
        other = [c for c in cands[1:] if sorted(c.items()) != sorted(d.items())
                 and any(c.get(k) != d.get(k) for k in ("BK", "BC", "BN", "BM", "SPLIT", "KV_CHUNK",
                                                       "num_warps", "SPLIT_K", "KTAIL", "BLOCK"))]
        pickc = other[0] if other else cands[-1]
        try:      # the picked config alone, so a config over this GPU's resources is not returned
            best, rec = real(make_launch, [pickc])
        except Exception:   # noqa: BLE001 (the real search would have skipped it: the default)
            return best, rec
        return dict(best), dict(rec, picked_by_test=dict(pickc))
    monkeypatch.setattr(tune, "search", search)


# ---------------------------------------------------------------------- the library slot (kernel)


def _linear(n, k, tag):
    x, w, b = (kir.buffer("x", (K.sym("M"), k), "float32"), kir.buffer("w", (n, k), "float32"),
               kir.buffer("bias", (n,), "float32"))
    m_, n_, k_ = K.axis("m", K.sym("M")), K.axis("n", n), K.axis("k", k)
    s = kir.maximum(kir.reduce_sum(k_, x[m_, k_] * w[n_, k_]) + b[n_], 0.0)
    return kir.kernel(f"bitsrule_{tag}_{n}_{k}", [kir.output("y", (m_, n_), s)])


def _lin_operands(n, k, M=64, seed=7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(M, k, device="cuda", generator=g), torch.randn(n, k, device="cuda", generator=g),
            torch.randn(n, device="cuda", generator=g))


@cuda
@pytest.mark.parametrize("state", ["cold", "warm", "timed_triton", "timed_lumen", "stale", "tune_off"])
def test_the_library_slot_side_is_a_rule(monkeypatch, state):
    """Fails before: a timing that favours Triton, a stale cached {"LIB": 0} or tuning off ran the
    Triton launch, whose bits differ from Lumen's. Now every state runs Lumen (it takes these
    operands) with Lumen's bits, and the library duel's timing is never called."""
    n, k = 256, 2048          # K above one 512 chunk: the Triton walk adds chunk sums, Lumen does not
    args = _lin_operands(n, k)
    ref = K.compile(_linear(n, k, "ref"), "cuda", _config={"LIB": 1})(*args)
    tri = K.compile(_linear(n, k, "tri"), "cuda", library=False, tune=False)(*args)
    assert not torch.equal(ref, tri), "the two sides happen to agree here: the test proves nothing"
    _fresh(monkeypatch, state)
    calls = _timing_says(monkeypatch, "triton" if state != "timed_lumen" else "lumen")
    if state == "stale":
        _stale_cache(monkeypatch)
    opts = {"library": True}
    if state == "tune_off":
        opts["tune"] = False
    if state == "warm":
        K.compile(_linear(n, k, state), "cuda", **opts)(*args)       # writes the cache
    fn = K.compile(_linear(n, k, state), "cuda", **opts)
    y = fn(*args)
    assert torch.equal(y, ref), state
    srcs = {src for _, c, src in fn.launch_configs() if c and c.get("LIB")}
    assert srcs == {"library (Lumen only)"}, (state, list(fn.launch_configs()))
    assert calls[0] == 0, f"{calls[0]} duel timings ran ({state})"


@cuda
def test_operands_lumen_does_not_take_run_triton_in_every_state(monkeypatch):
    """N 62 (not a multiple of 4): the rule gives the Triton launch, the same bits as a compile
    without the slot, in every state."""
    n, k = 62, 256
    args = _lin_operands(n, k, seed=11)
    ref = K.compile(_linear(n, k, "nref"), "cuda", library=False, tune=False)(*args)
    for state in ("cold", "timed_lumen", "warm"):
        _fresh(monkeypatch, "n62" + state)
        if state == "timed_lumen":
            _timing_says(monkeypatch, "lumen")
        fn = K.compile(_linear(n, k, "n62"), "cuda", library=True)
        if state == "warm":
            fn(*args)
            fn = K.compile(_linear(n, k, "n62"), "cuda", library=True)
        assert torch.equal(fn(*args), ref), state


@cuda
@pytest.mark.parametrize("M,K_,N,b_t,ok", [
    (64, 512, 256, False, True), (3, 512, 256, False, True), (64, 510, 256, False, False),
    (64, 512, 254, False, False), (64, 512, 256, True, True), (1, 4, 4, False, True)])
def test_covers_agrees_with_what_lumen_runs(M, K_, N, b_t, ok):
    """library.covers (shapes and strides only) says True exactly where library.run computes the
    call on Lumen, on real CUDA operands, a base 4 bytes off the 16 byte alignment included."""
    g = torch.Generator(device="cuda").manual_seed(M + K_ + N)
    m_, k_, n_ = K.axis("m", M), K.axis("k", K_), K.axis("n", N)
    form = library.LibForm("a", (m_, k_), "b", (k_, n_), (m_,), n_, k_)
    big = torch.randn(M * K_ + 1, device="cuda", generator=g)
    W = torch.randn(K_, N, device="cuda", generator=g)
    B = W.t().contiguous().t() if b_t else W
    for A in (big[:M * K_].view(M, K_), big[1:].view(M, K_)):
        canon = {"a": A, "b": B}
        out = torch.empty(M, N, device="cuda")
        ran = library.run(form, canon, out) is not None
        assert library.covers(form, canon) == ran == ok, (M, K_, N, b_t, A.data_ptr() % 16)
        meta = {"a": torch.empty_strided(A.shape, A.stride(), device="meta"),
                "b": torch.empty_strided(B.shape, B.stride(), device="meta")}
        assert library.covers(form, meta) == ok            # the memory planner's question


# ------------------------------------------------------------- launch configs in the default mode


def _row_sum(n, tag):
    x = kir.buffer("x", (K.sym("R"), n), "float32")
    r_, c_ = K.axis("r", K.sym("R")), K.axis("c", n)
    return kir.kernel(f"bitsrule_sum_{tag}_{n}", [kir.output("y", (r_,), kir.reduce_sum(c_, x[r_, c_] * x[r_, c_]))])


@cuda
@pytest.mark.parametrize("n", [8192, 600])
@pytest.mark.parametrize("state", ["timed_other_order", "stale"])
def test_a_row_reduction_keeps_the_default_order_in_the_default_mode(monkeypatch, n, state):
    """Fails before (default mode): the search timed every candidate of a row reduction (block
    columns and warps, which set tl.sum's tree and the looped order), so the one timed fastest, or
    one read back from an older cache, gave other bits than the default. Now only order free
    parameters are timed and a cached config with another order is refused."""
    g = torch.Generator(device="cuda").manual_seed(n)
    x = torch.randn(4096, n, device="cuda", generator=g)
    _fresh(monkeypatch, f"sum{n}ref")
    ref = K.compile(_row_sum(n, "ref"), "cuda", tune=False)(x)
    _fresh(monkeypatch, f"sum{n}{state}")
    if state == "timed_other_order":
        _search_picks_another_order(monkeypatch)
    else:
        kern = _row_sum(n, "probe")
        probe = K.compile(kern, "cuda", tune=True)
        probe(x)
        plan = probe.art.plan
        env = next(iter(probe._fast.values())).env
        d = tb.default_config(plan, env)
        others = [c for c in tb.candidates(plan, env) if tb.order_key(plan, env, c) != tb.order_key(plan, env, d)]
        if not others:
            pytest.skip("no candidate with another order at this size")
        st = _stale_cache(monkeypatch)
        st.append(others[0])
    fn = K.compile(_row_sum(n, state), "cuda", tune=True)
    assert torch.equal(fn(x), ref), state


def _attention_prog():
    from truestar.ir.core import Builder
    b = Builder("bitsrule_attention")
    q = b.input("q", torch.float32, ("B", 4, "S", 64))
    k = b.input("k", torch.float32, ("B", 4, "S", 64))
    v = b.input("v", torch.float32, ("B", 4, "S", 64))
    return b.build([b.op("attention", q, k, v, None, scale=None, is_causal=True)])


@cuda
@pytest.mark.parametrize("state", ["timed_other_order", "warm"])
def test_attention_keeps_the_default_order_in_the_default_mode(monkeypatch, state):
    """Fails before: the default mode's search could pick an attention config with another key
    block, query block, warps or split (each sets the online softmax order). Now its search moves
    only LPT and num_stages, so the bits are tuning off's."""
    from truestar.compiler import compile_program
    g = torch.Generator(device="cuda").manual_seed(5)
    qkv = [torch.randn(2, 4, 1024, 64, device="cuda", generator=g) for _ in range(3)]
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "1")
    _fresh(monkeypatch, "attref")
    monkeypatch.setenv("TRUESTAR_TUNE", "off")
    ref = compile_program(_attention_prog(), "cuda", "float32", graphs="off")(qkv)[0]
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    _fresh(monkeypatch, "att" + state)
    if state == "timed_other_order":
        _search_picks_another_order(monkeypatch)
    else:
        compile_program(_attention_prog(), "cuda", "float32", graphs="off")(qkv)
    y = compile_program(_attention_prog(), "cuda", "float32", graphs="off")(qkv)[0]
    assert torch.equal(y, ref), state


# -------------------------------------------------------------------- a whole program, every state


def _mlp():
    """The benchmark MLP (scripts/bench_compiler.py "mlp"): three 2048 wide GEMMs and a 1000 wide
    head, the rows whose bits followed the PC's tune cache."""
    import torch.nn as nn

    from truestar import ir
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(1024, 2048), nn.GELU(approximate="tanh"), nn.Linear(2048, 2048),
                      nn.GELU(approximate="tanh"), nn.Linear(2048, 2048), nn.ReLU(),
                      nn.Linear(2048, 1000)).eval()
    return ir.import_module(m, (torch.randn(4, 1024),),
                            dynamic_shapes=({0: torch.export.Dim("B", min=1, max=4096)},))


@cuda
def test_the_b64_mlp_has_one_set_of_bits_in_every_state(monkeypatch):
    """Fails before: the B64 MLP's bits followed the duel (Triton favoured, a stale {"LIB": 0},
    tuning off: Triton's bits; Lumen favoured, cold on an idle GPU: Lumen's). Now one digest in every
    state: cold, warm, timing favouring either side, stale cache, tuning off."""
    import hashlib

    from truestar.compiler import compile_program
    x = torch.randn(64, 1024, generator=torch.Generator().manual_seed(1)).cuda()
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "1")
    digests = {}
    for state in ("cold", "warm", "timed_triton", "timed_lumen", "stale", "tune_off"):
        with monkeypatch.context() as mp:
            _fresh(mp, "mlp" + state)
            if state.startswith("timed"):
                _timing_says(mp, state.split("_")[1])
            if state == "stale":
                _stale_cache(mp)
            if state == "tune_off":
                mp.setenv("TRUESTAR_TUNE", "off")
            if state == "warm":
                compile_program(_mlp(), "cuda", "float32", graphs="off")([x])
            y = compile_program(_mlp(), "cuda", "float32", graphs="off")([x])[0]
            digests[state] = hashlib.sha256(_bits(y).numpy().tobytes()).hexdigest()[:8]
    assert len(set(digests.values())) == 1, digests


# ----------------------------------------------------------------- bit neutral choices, as a rule


def _prog_run(monkeypatch, build, inputs, tag, state):
    """Output 0 of a fresh compile of ``build()`` on ``inputs`` in a fresh cache under ``state``
    (tune_off, timed_other_order, warm)."""
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "1")
    with monkeypatch.context() as mp:
        _fresh(mp, tag + state)
        mp.setenv("TRUESTAR_TUNE", "off" if state == "tune_off" else "on")
        if state == "timed_other_order":
            _search_picks_another_order(mp)
        if state == "warm":
            compile_program(build(), "cuda", "float32", graphs="off")(inputs)
        return compile_program(build(), "cuda", "float32", graphs="off")(inputs)[0]


@cuda
def test_a_pooling_window_has_one_set_of_bits(monkeypatch):
    """A pooling window is config free (CONFIG_FREE_KINDS: each output is a sequential loop over its
    taps on its own lane), so its search may time any BLOCK and warps: a search that picks another
    candidate gives tuning off's bits."""
    from truestar.ir.core import Builder

    def build():
        b = Builder("bitsrule_pool")
        x = b.input("x", torch.float32, ("B", 16, 64, 64))
        return b.build([b.op("avg_pool2d", x, kernel_size=[3, 3], stride=[2, 2], padding=[1, 1],
                             ceil_mode=False, count_include_pad=False, divisor_override=None)])
    xx = torch.randn(8, 16, 64, 64, device="cuda", generator=torch.Generator(device="cuda").manual_seed(2))
    ref = _prog_run(monkeypatch, build, [xx], "pool", "tune_off")
    assert torch.equal(_prog_run(monkeypatch, build, [xx], "pool", "timed_other_order"), ref)


@cuda
@pytest.mark.parametrize("tf32", [False, True])
def test_a_convolution_has_one_set_of_bits(monkeypatch, backend_flags, tf32):
    """A convolution's search moves only its tile (BM, BN, warps, stages) on the default's K block,
    each pick checked bitwise against the default: a search that picks another candidate, or a warm
    cache, gives tuning off's bits."""
    from truestar.ir.core import Builder
    backend_flags.set(torch.backends.cuda.matmul, "fp32_precision", "tf32" if tf32 else "ieee")
    backend_flags.set(torch.backends.cudnn.conv, "fp32_precision", "tf32" if tf32 else "ieee")

    def build():
        b = Builder("bitsrule_conv")
        x = b.input("x", torch.float32, ("B", 64, 28, 28))
        w = b.param("w", torch.randn(128, 64, 3, 3, generator=torch.Generator().manual_seed(3)))
        return b.build([b.op("conv2d", x, w, None, stride=1, padding=1, dilation=1, groups=1)])
    xx = torch.randn(16, 64, 28, 28, device="cuda", generator=torch.Generator(device="cuda").manual_seed(4))
    ref = _prog_run(monkeypatch, build, [xx], f"conv{int(tf32)}", "tune_off")
    for state in ("timed_other_order", "warm"):
        assert torch.equal(_prog_run(monkeypatch, build, [xx], f"conv{int(tf32)}", state), ref), state


def test_every_order_candidate_keeps_the_default_order_key():
    """Static: the conv branch and the generic branch of order_candidates only move ORDER_FREE
    parameters, and the default mode's search uses them (no mode condition left)."""
    import inspect
    src = inspect.getsource(KC.CompiledKernel._choose_triton_config)
    assert "ordered = tb.bits_follow_config(p, env)" in src
    assert 'self.opts.get("deterministic") or _row_invariant(p)) and tb.bits_follow_config' not in src
    assert not hasattr(KC, "DUEL_ROWS") and not hasattr(KC.CompiledKernel, "_duel")
    assert "conv" in tb.ORDER_FREE and "window" in tb.CONFIG_FREE_KINDS


@pytest.mark.parametrize("M,K_,N,layout,ok", [
    (64, 512, 256, "kn", True), (64, 510, 256, "kn", False), (64, 512, 254, "kn", False),
    (64, 512, 256, "nk", True), (3, 8, 4, "kn", True), (6, 64, 32, "km", True), (8, 64, 32, "km", True),
    (9, 512, 32, "km", True)])
def test_the_route_rule_reads_shapes_and_strides_only(M, K_, N, layout, ok):
    """CPU, meta tensors (the memory planner's question): K and N multiples of 4, B a [K, N] or
    [N, K] matrix; an A stored [K, M] at every M (copied to row order where Lumen would refuse or
    split it, R21-M8, so the rule never reads M). A storage offset off the 16 byte
    alignment never changes the answer (run copies such an operand)."""
    m_, k_, n_ = K.axis("m", M), K.axis("k", K_), K.axis("n", N)
    a_axes = (k_, m_) if layout == "km" else (m_, k_)
    form = library.LibForm("a", a_axes, "b", (k_, n_), (m_,), n_, k_)
    a = torch.empty((K_, M) if layout == "km" else (M, K_), device="meta")
    b = torch.empty(N, K_, device="meta").t() if layout == "nk" else torch.empty(K_, N, device="meta")
    assert library.covers(form, {"a": a, "b": b}) == ok
    off = torch.empty(a.numel() + 1, device="meta")[1:].view(a.shape)
    assert library.covers(form, {"a": off, "b": b}) == ok
