"""Chunked linear attention and SSM kernels (truestar.linattn, pain P53, docs/LINEAR_ATTENTION.md).

* (a) The float64 reference is the recurrence one step at a time (reference.recurrent).
* (b) Chunk size invariance: the chunked form equals the recurrence for every chunk size in exact
  arithmetic; in float64 every chunk size from 1 to 100 agrees with it to about 1e-15. In float32
  the chunk sizes 16, 32 and 64 give different bits; the tests bound how far apart they are and
  check each is as close to float64 as the verification tolerance demands.
* (c) Deterministic mode: the launch config depends on the dims only, so a 26 SM and a 70 SM GPU
  run the same config; the value block and the forward warps are shown not to change the bits,
  and a row computed alone and in a batch, and two runs, are bitwise equal.
* (d) Gradients: float64 gradients of the chunked form equal those of the recurrence for q, k, v,
  g, beta and the initial state; the Triton op's float32 gradients are within tolerance of float64.
* The first call check catches a deliberately broken kernel (TS1060), refusals carry TS1061 and
  TS1063, and the refusal hook stays closed until an importer lowering is registered.
"""

import pathlib

import pytest
import torch

from truestar import linattn as LA
from truestar.agent import code_table
from truestar.codes import CODES
from truestar.linattn import coverage, op
from truestar.linattn import triton_kernels as TK
from truestar.linattn.chunked import chunked
from truestar.linattn.reference import LinAttnError, recurrent

CUDA = LA.available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")


def make(B, T, H, dk, dv, rule, kind, *, dtype=torch.float64, device="cpu", gscale=0.3, seed=0, s0=False):
    gen = torch.Generator().manual_seed(seed)
    f = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)  # noqa: E731
    q = f(B, T, H, dk) * dk ** -0.5
    k = torch.nn.functional.normalize(f(B, T, H, dk), dim=-1)
    v = f(B, T, H, dv)
    if kind == "none":
        g = None
    elif kind == "scalar":
        g = -torch.rand(B, T, H, generator=gen, dtype=torch.float64) * gscale
    else:
        g = -torch.rand(B, T, H, dk, generator=gen, dtype=torch.float64) * gscale
    beta = torch.sigmoid(f(B, T, H)) if rule == "delta" else None
    init = f(B, H, dk, dv) * 0.1 if s0 else None
    mv = lambda x, d=dtype: None if x is None else x.to(device=device, dtype=d)  # noqa: E731
    # decays and beta stay float32 or float64: the models compute them in float32
    gd = torch.float64 if dtype == torch.float64 else torch.float32
    return mv(q), mv(k), mv(v), mv(g, gd), mv(beta, gd), mv(init, gd)


CASES = [(r, kd) for r in ("add", "delta") for kd in ("none", "scalar", "channel")]


# ------------------------------------------------------------------ (a, b) the math, in float64

@pytest.mark.parametrize("rule,kind", CASES)
def test_chunked_equals_recurrence_for_every_chunk_size_float64(rule, kind):
    q, k, v, g, beta, s0 = make(2, 101, 3, 16, 8, rule, kind, s0=True)
    o_ref, s_ref = recurrent(q, k, v, g, beta, rule=rule, scale=0.5, initial_state=s0)
    for c in (1, 2, 3, 7, 16, 64, 100, 128):
        o, s = chunked(q, k, v, g, beta, rule=rule, chunk=c, scale=0.5, initial_state=s0)
        assert (o - o_ref).abs().max() <= 1e-13 * o_ref.abs().max(), (c, rule, kind)
        assert (s - s_ref).abs().max() <= 1e-13 * s_ref.abs().max(), (c, rule, kind)


def test_strong_decay_never_overflows():
    """A log decay of -30 per step: exp(c_i - c_j) is formed only where j <= i, so nothing overflows."""
    for rule in ("add", "delta"):
        for kind in ("scalar", "channel"):
            q, k, v, g, beta, _ = make(1, 70, 2, 16, 16, rule, kind, gscale=60.0)
            o_ref, _ = recurrent(q, k, v, g, beta, rule=rule)
            o, _ = chunked(q, k, v, g, beta, rule=rule, chunk=64)
            assert torch.isfinite(o).all()
            assert (o - o_ref).abs().max() <= 1e-12 * o_ref.abs().max()


def test_lengths_shorter_than_a_chunk_and_one_step():
    for T in (1, 5, 16, 17):
        q, k, v, g, beta, s0 = make(1, T, 2, 8, 4, "delta", "scalar", s0=True)
        o_ref, s_ref = recurrent(q, k, v, g, beta, rule="delta", initial_state=s0)
        o, s = chunked(q, k, v, g, beta, rule="delta", chunk=16, initial_state=s0)
        assert torch.allclose(o, o_ref, rtol=0, atol=1e-13) and torch.allclose(s, s_ref, rtol=0, atol=1e-13)


@pytest.mark.parametrize("rule,kind", CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_batched_chunk_form_gives_the_loop_bits(rule, kind, dtype):
    """The CPU form batches every product that does not need the state over all chunks; the
    shipped call returns the plain per chunk loop's bits on every call (first call: both run and
    are compared; afterwards the batched form only where they matched)."""
    import importlib
    CH = importlib.import_module("truestar.linattn.chunked")
    for shape, c in (((4, 256, 8, 4, 8), 16), ((2, 77, 3, 16, 32), 16), ((1, 200, 2, 64, 64), 64)):
        q, k, v, g, beta, s0 = make(*shape, rule, kind, dtype=dtype, s0=True, seed=4)
        want = CH.chunk_loop(q, k, v, g, beta, rule=rule, chunk=c, scale=0.7, initial_state=s0)
        bat = CH.chunk_loop(q, k, v, g, beta, rule=rule, chunk=c, scale=0.7, initial_state=s0, batched=True)
        assert torch.equal(bat[0], want[0]) and torch.equal(bat[1], want[1]), (shape, c)
        for _ in range(2):   # first call compares, second runs the batched form
            o, s = chunked(q, k, v, g, beta, rule=rule, chunk=c, scale=0.7, initial_state=s0)
            assert torch.equal(o, want[0]) and torch.equal(s, want[1]), (shape, c)


def test_batched_chunk_form_falls_back_to_the_loop_when_bits_differ(monkeypatch):
    import importlib
    CH = importlib.import_module("truestar.linattn.chunked")
    real = CH._batched

    def off(*a):   # a batched form one ulp away from the loop somewhere
        o, s = real(*a)
        return o.clone().index_put_((torch.tensor([0]),) * 4, o.reshape(-1)[:1] * (1 + 2 ** -40)), s

    monkeypatch.setattr(CH, "_batched", off)
    monkeypatch.setattr(CH, "_batched_ok", {})
    q, k, v, g, beta, s0 = make(2, 40, 2, 8, 4, "add", "scalar", seed=6)
    want = CH.chunk_loop(q, k, v, g, beta, rule="add", chunk=16)
    for _ in range(3):
        o, s = chunked(q, k, v, g, beta, rule="add", chunk=16)
        assert torch.equal(o, want[0]) and torch.equal(s, want[1])
    assert list(CH._batched_ok.values()) == [False]


def test_tracked_calls_run_the_loop(monkeypatch):
    import importlib
    CH = importlib.import_module("truestar.linattn.chunked")
    monkeypatch.setattr(CH, "_batched", lambda *a: (_ for _ in ()).throw(AssertionError("batched under autograd")))
    q, k, v, g, beta, s0 = make(1, 40, 2, 8, 4, "delta", "channel", seed=7)
    o, s = chunked(q.requires_grad_(True), k, v, g, beta, rule="delta", chunk=16)
    o.sum().backward()
    assert q.grad is not None


# ------------------------------------------------------------------ (d) gradients in float64

@pytest.mark.parametrize("rule,kind", CASES)
def test_float64_gradients_equal_the_recurrence(rule, kind):
    ins = make(1, 45, 2, 8, 6, rule, kind, s0=True, seed=3)
    names = ["q", "k", "v", "g", "beta", "s0"]
    do = torch.randn(1, 45, 2, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    dS = torch.randn(1, 2, 8, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(10))
    grads = []
    for fn in (lambda *a, s0: recurrent(*a, rule=rule, initial_state=s0),
               lambda *a, s0: chunked(*a, rule=rule, chunk=16, initial_state=s0)):
        leaves = [None if x is None else x.clone().requires_grad_(True) for x in ins]
        o, S = fn(*leaves[:5], s0=leaves[5])
        torch.autograd.backward([o, S], [do, dS])
        grads.append([None if x is None else x.grad for x in leaves])
    for n, a, b in zip(names, *grads):
        if a is None:
            continue
        assert (a - b).abs().max() <= 1e-11 * max(1.0, b.abs().max().item()), (n, rule, kind)


def test_check_gradients_chunked_float64():
    q, k, v, g, beta, s0 = make(1, 33, 2, 8, 8, "delta", "channel", s0=True)
    res = LA.check_gradients(q, k, v, g, beta, rule="delta", initial_state=s0, impl="chunked", chunk=16)
    tol = res.pop("tol")
    assert set(res) == {"q", "k", "v", "g", "beta", "initial_state"}
    assert max(res.values()) <= tol and max(res.values()) < 1e-11


# ------------------------------------------------------------------ refusals, codes, hook

def test_refusals_have_codes():
    q, k, v, g, beta, _ = make(1, 8, 1, 4, 4, "delta", "scalar")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, None, rule="delta")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="add")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v[:, :4], g, beta, rule="delta")
    with pytest.raises(LinAttnError, match="TS1063"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", chunk=64, deterministic=True)
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", impl="triton")   # CPU tensors


def test_codes_registered_documented_and_sorted_numerically():
    for c in ("TS1060", "TS1061", "TS1062", "TS1063"):
        assert c in CODES
    path = pathlib.Path(__file__).resolve().parents[1] / "docs" / "AGENT_INTERFACE.md"
    if path.exists():   # a runner that uploads only src and tests has no docs (test_agent checks them too)
        doc = path.read_text(encoding="utf-8")
        for c in ("TS1060", "TS1061", "TS1062", "TS1063"):
            assert f"| {c} |" in doc
    table = [r["code"] for r in code_table()]
    nums = [int(c[2:]) for c in table]
    assert nums == sorted(nums) and table.index("TS1060") > table.index("TS886")


def test_first_call_check_catches_a_broken_chunked_form(monkeypatch):
    op.reset()
    real = op.chunked

    def broken(*a, **kw):
        o, s = real(*a, **kw)
        o = o.clone()
        o[:, -1] *= 1.001     # the last step 0.1% off
        return o, s

    monkeypatch.setattr(op, "chunked", broken)
    q, k, v, g, beta, _ = make(1, 40, 2, 8, 8, "add", "scalar")
    with pytest.raises(LA.LinAttnMismatchError, match="TS1060"):
        LA.linear_attention(q, k, v, g, rule="add", impl="chunked")
    op.reset()


def test_refusal_hook_open_exactly_for_the_registered_lowerings():
    """hf_linattn registers its lowerings when imported (P60): those classes, and no others, lift
    their refusal. Saved and restored, so the registry other tests see is unchanged."""
    from truestar.ir import hf_linattn
    saved = dict(coverage._LOWERINGS)
    try:
        for cls, (kind, rule, decay, _) in coverage.LAYERS.items():
            assert coverage.kernel_ready(cls), cls
            assert LA.refusal_lifted(kind, cls) == (cls in hf_linattn.SPECS), cls
        assert not LA.refusal_lifted("moe", "Qwen3MoeSparseMoeBlock")
        coverage._LOWERINGS.clear()
        assert not any(LA.refusal_lifted(kind, cls) for cls, (kind, *_r) in coverage.LAYERS.items())
        coverage.register_lowering("Qwen3NextGatedDeltaNet", lambda m: None)
        assert LA.refusal_lifted("linear", "Qwen3NextGatedDeltaNet")
        assert not LA.refusal_lifted("ssm", "Qwen3NextGatedDeltaNet")   # wrong kind
    finally:
        coverage._LOWERINGS.clear()
        coverage._LOWERINGS.update(saved)
    with pytest.raises(KeyError):
        coverage.register_lowering("NotALayer", lambda m: None)


# ------------------------------------------------------------------ Triton kernels on CUDA

TOL_CASES = [(r, kd, dt) for r in ("add", "delta") for kd in ("none", "scalar")
             for dt in (torch.float32, torch.float16, torch.bfloat16)]


@needs_cuda
@pytest.mark.parametrize("rule,kind,dtype", TOL_CASES)
def test_triton_matches_float64(rule, kind, dtype):
    op.reset()
    for (B, T, H, dk, dv) in [(2, 77, 3, 48, 40), (1, 300, 2, 128, 64)]:
        q, k, v, g, beta, s0 = make(B, T, H, dk, dv, rule, kind, dtype=dtype, device="cuda", s0=True)
        o, S = LA.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0, output_final_state=True)
        last = LA.last_call()
        assert last["impl"] == "triton" and last["checked"]
        assert o.dtype == dtype and S.dtype == torch.float32
        assert last["errors"]["o"] < 1e-5 if dtype == torch.float32 else True


@needs_cuda
def test_value_block_and_warps_do_not_change_bits():
    for rule in ("add", "delta"):
        q, k, v, g, beta, _ = make(2, 200, 2, 64, 64, rule, "scalar", dtype=torch.float32, device="cuda")
        outs = []
        for bv in (16, 32, 64):
            for w in (4, 8):
                cfg = {"CHUNK": 16, "BK": 64, "BV": bv, "num_warps": w}
                outs.append(TK.forward(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=None, cfg=cfg))
        for o, s in outs[1:]:
            assert torch.equal(o, outs[0][0]) and torch.equal(s, outs[0][1]), rule


def test_tf32_tile_depends_on_dims_and_precision_only():
    # the TF32 dots run 16 value columns on 2 warps at key widths 64 and 128 (2x faster at 128,
    # 2026-11-30); strict float32 keeps 32 columns and 4 or 8 warps; nothing reads the batch or the GPU
    for B, H in ((1, 1), (4, 32)):
        assert TK.config(B, H, 128, 128, deterministic=True, allow_tf32=True) == \
            {"CHUNK": 16, "BK": 128, "BV": 16, "num_warps": 2}
        assert TK.config(B, H, 64, 64, deterministic=True, allow_tf32=True)["BV"] == 16
        assert TK.config(B, H, 128, 128, deterministic=True) == {"CHUNK": 16, "BK": 128, "BV": 32, "num_warps": 8}
        # a per key channel decay keeps its tile: there the tile sets the order of the sums over the channels
        assert TK.config(B, H, 128, 128, deterministic=True, allow_tf32=True, decay="channel")["BV"] == 32


@needs_cuda
@pytest.mark.parametrize("rule,kind", [("delta", "scalar"), ("add", "scalar"), ("add", "none")])
def test_tf32_tile_changes_no_bits(rule, kind):
    q, k, v, g, beta, s0 = make(2, 70, 2, 128, 128, rule, kind, dtype=torch.float32, device="cuda", s0=True)
    outs = []
    for bv, w in ((16, 2), (32, 8), (64, 4)):
        cfg = {"CHUNK": 16, "BK": 128, "BV": bv, "num_warps": w}
        outs.append(TK.forward(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=s0, cfg=cfg, allow_tf32=True))
    for o, s in outs[1:]:
        assert torch.equal(o, outs[0][0]) and torch.equal(s, outs[0][1])
    o = LA.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0, allow_tf32=True)
    assert LA.last_call()["config"]["BV"] == 16 and torch.equal(o, outs[0][0])


@needs_cuda
def test_deterministic_bitwise_across_sm_counts_batches_and_runs():
    from truestar.kernel.triton_backend import target_limits
    for rule in ("add", "delta"):
        q, k, v, g, beta, _ = make(3, 150, 2, 32, 32, rule, "scalar", dtype=torch.float32, device="cuda")
        cfgs, outs = [], []
        for sms in (26, 70, 132):
            with target_limits(sms, 101376, 16 << 30):
                cfgs.append(TK.config(3, 2, 32, 32, deterministic=True))
                outs.append(LA.linear_attention(q, k, v, g, beta, rule=rule, deterministic=True))
        assert cfgs[0] == cfgs[1] == cfgs[2]
        assert all(torch.equal(o, outs[0]) for o in outs)
        sl = lambda x: None if x is None else x[1:2]  # noqa: E731
        alone = LA.linear_attention(sl(q), sl(k), sl(v), sl(g), sl(beta), rule=rule, deterministic=True)
        assert torch.equal(alone, outs[0][1:2]), "a row alone and in a batch differ"


@needs_cuda
@pytest.mark.parametrize("rule,kind", CASES)
def test_decode_step_kernel_matches_float64_and_is_bitwise_stable(rule, kind, monkeypatch):
    # one token from a given state (generation): the step kernel, checked against float64 on its
    # first call, the final state returned, bitwise equal run to run and for a row alone
    monkeypatch.setattr(TK, "STEP_MAX_T", 1)
    op.reset()
    for (B, H, dk, dv) in [(3, 4, 8, 8), (2, 16, 128, 128), (2, 5, 48, 40)]:
        q, k, v, g, beta, s0 = make(B, 1, H, dk, dv, rule, kind, dtype=torch.float32, device="cuda", s0=True,
                                    gscale=3.0)
        o, S = LA.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0, output_final_state=True)
        last = LA.last_call()
        assert last["impl"] == "triton" and last["config"].get("STEP") == 1 and last["checked"]
        assert last["errors"]["o"] < 1e-5 and last["errors"]["final_state"] < 1e-5, last["errors"]
        o2, S2 = LA.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0, output_final_state=True)
        assert torch.equal(o, o2) and torch.equal(S, S2)
        sl = lambda x: None if x is None else x[1:2]  # noqa: E731
        oa, Sa = LA.linear_attention(sl(q), sl(k), sl(v), sl(g), sl(beta), rule=rule, initial_state=sl(s0),
                                     output_final_state=True)
        assert torch.equal(oa, o[1:2]) and torch.equal(Sa, S[1:2]), "a row alone and in a batch differ"


@needs_cuda
def test_decode_steps_chain_like_one_long_call(monkeypatch):
    # 40 decode steps, each from the last step's state, against the float64 recurrence of all 40
    monkeypatch.setattr(TK, "STEP_MAX_T", 1)
    for rule in ("add", "delta"):
        q, k, v, g, beta, s0 = make(2, 40, 4, 32, 32, rule, "scalar", dtype=torch.float32, device="cuda", s0=True)
        S, outs = s0, []
        for t in range(40):
            sl = lambda x: None if x is None else x[:, t:t + 1]  # noqa: E731
            o, S = LA.linear_attention(sl(q), sl(k), sl(v), sl(g), sl(beta), rule=rule, initial_state=S,
                                       output_final_state=True)
            assert LA.last_call()["config"].get("STEP") == 1
            outs.append(o)
        o64, S64 = recurrent(*(None if x is None else x.double() for x in (q, k, v, g, beta)), rule=rule,
                             initial_state=s0.double())
        assert (torch.cat(outs, 1).double() - o64).abs().max().item() < 1e-5 * max(1.0, o64.abs().max().item())
        assert (S.double() - S64).abs().max().item() < 1e-5 * max(1.0, S64.abs().max().item())


@needs_cuda
def test_decode_step_gradients_against_float64(monkeypatch):
    monkeypatch.setattr(TK, "STEP_MAX_T", 1)
    for rule in ("add", "delta"):
        q, k, v, g, beta, s0 = make(2, 1, 3, 16, 16, rule, "scalar", dtype=torch.float32, device="cuda", s0=True)
        errs = LA.check_gradients(q, k, v, g, beta, rule=rule, initial_state=s0)
        assert LA.last_call()["config"].get("STEP") == 1
        tol = errs.pop("tol")
        assert all(e < tol for e in errs.values()), (rule, errs, tol)


@needs_cuda
def test_decode_runs_the_step_kernel_by_default_and_the_chunk_kernels_in_trainer_mode():
    # since 2026-12-01 the fast decode mode (the default) runs a one token call on the step kernel;
    # the trainer mode (keyword or truestar.options) keeps the chunk kernels
    import truestar
    q, k, v, g, beta, s0 = make(2, 1, 3, 16, 16, "delta", "scalar", dtype=torch.float32, device="cuda", s0=True)
    LA.linear_attention(q, k, v, g, beta, rule="delta", initial_state=s0)
    assert LA.last_call()["config"].get("STEP") == 1 and LA.last_call()["decode"] == "fast"
    LA.linear_attention(q, k, v, g, beta, rule="delta", initial_state=s0, decode="trainer")
    assert "STEP" not in LA.last_call()["config"] and LA.last_call()["config"]["CHUNK"] == TK.DET_CHUNK
    with truestar.options(linattn_decode="trainer"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", initial_state=s0)
    assert "STEP" not in LA.last_call()["config"] and LA.last_call()["decode"] == "trainer"


@needs_cuda
def test_chunk_sizes_differ_only_by_rounding_float32():
    for rule in ("add", "delta"):
        q, k, v, g, beta, _ = make(2, 512, 2, 64, 64, rule, "scalar", dtype=torch.float32, device="cuda")
        rep = LA.chunk_invariance(q, k, v, g, beta, rule=rule, chunks=(16, 32, 64))
        for c, e in rep["vs_float64"].items():
            assert e["o"] < 2e-5 and e["final_state"] < 2e-5, (rule, c, e)
        for pair, d in rep["pairs"].items():
            assert d["per_element"] < 2e-5, (rule, pair, d)
            assert not d["bitwise_equal"]     # different chunk sizes: different bits, as in other libraries


@needs_cuda
def test_error_does_not_grow_along_the_chunk_chain():
    for rule in ("add", "delta"):
        q, k, v, g, beta, _ = make(1, 4096, 2, 64, 64, rule, "scalar", dtype=torch.float32, device="cuda", gscale=0.05)
        rep = LA.chain_error(q, k, v, g, beta, rule=rule, chunk=16)
        assert rep["worst"] < 2e-5 and rep["last_over_first"] < 4, (rule, rep["worst"], rep["last_over_first"])


@needs_cuda
@pytest.mark.parametrize("rule", ["add", "delta"])
def test_triton_gradients_against_float64(rule):
    q, k, v, g, beta, s0 = make(1, 100, 2, 32, 32, rule, "scalar", dtype=torch.float32, device="cuda", s0=True)
    res = LA.check_gradients(q, k, v, g, beta, rule=rule, initial_state=s0)
    tol = res.pop("tol")
    assert max(res.values()) <= tol, res
    assert LA.last_call()["impl"] == "triton"


@needs_cuda
@pytest.mark.parametrize("rule", ["add", "delta"])
@pytest.mark.parametrize("dk,dv,gscale", [(16, 16, 0.3), (64, 32, 1.0), (128, 64, 13.0)])
def test_channel_decay_triton_kernel_against_float64(rule, dk, dv, gscale):
    """Per key channel decay (GLA, Kimi Delta Attention) runs the Triton kernels since 2026-11-25:
    checked against the float64 recurrence, also with decays down to -13 per step and channel, and
    bitwise equal run to run and between a batch row alone and in the batch."""
    q, k, v, g, beta, s0 = make(3, 70, 2, dk, dv, rule, "channel", dtype=torch.float32, device="cuda",
                                gscale=gscale, s0=True)
    o, S = LA.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0, deterministic=True,
                               output_final_state=True)
    info = LA.last_call()
    assert info["impl"] == "triton" and info["decay"] == "channel"
    c = lambda x: None if x is None else x.double().cpu()  # noqa: E731
    ref, sref = recurrent(c(q), c(k), c(v), c(g), c(beta), rule=rule, initial_state=c(s0))
    assert (o.double().cpu() - ref).abs().max() <= 5e-6 * ref.abs().max()
    assert (S.double().cpu() - sref).abs().max() <= 5e-6 * sref.abs().max()
    o2 = LA.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0, deterministic=True)
    assert torch.equal(o, o2)
    sl = lambda x: None if x is None else x[1:2]  # noqa: E731
    alone = LA.linear_attention(sl(q), sl(k), sl(v), sl(g), sl(beta), rule=rule, initial_state=sl(s0),
                                deterministic=True)
    assert torch.equal(alone, o[1:2])


@needs_cuda
@pytest.mark.parametrize("rule", ["add", "delta"])
def test_channel_decay_triton_gradients_against_float64(rule):
    q, k, v, g, beta, s0 = make(1, 50, 2, 16, 16, rule, "channel", dtype=torch.float32, device="cuda", s0=True)
    res = LA.check_gradients(q, k, v, g, beta, rule=rule, initial_state=s0)
    tol = res.pop("tol")
    assert max(res.values()) <= tol, res
    assert LA.last_call()["impl"] == "triton"


@needs_cuda
def test_first_call_check_catches_a_broken_kernel(monkeypatch):
    op.reset()
    real = TK.forward

    def broken(*a, **kw):
        o, s = real(*a, **kw)
        o[:, 40:41, 0, 3] += 1e-3 * o.abs().max()    # one element of one step
        return o, s

    monkeypatch.setattr(TK, "forward", broken)
    q, k, v, g, beta, _ = make(1, 64, 2, 32, 32, "delta", "scalar", dtype=torch.float32, device="cuda")
    with pytest.raises(LA.LinAttnMismatchError, match="TS1060"):
        LA.linear_attention(q, k, v, g, beta, rule="delta")
    op.reset()


# ------------------------------------------------------------------ two pass prefill (2026-11-28)

_sl = lambda x, i: None if x is None else x[i:i + 1]  # noqa: E731


def _f64(q, k, v, g, beta, s0, rule, scale=1.0):
    d = lambda x: None if x is None else x.double()  # noqa: E731
    return recurrent(d(q), d(k), d(v), d(g), d(beta), rule=rule, scale=scale, initial_state=d(s0))


def _rel(a, b):
    return ((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


@needs_cuda
@pytest.mark.parametrize("rule,kind", CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_two_pass_prefill_matches_float64_and_is_bitwise_stable(rule, kind, dtype):
    """Pass 1 carries the state, pass 2 writes every chunk's outputs in parallel: checked against
    float64 on its first call, the same bits run to run, for a row alone and in a batch, and for
    both carries; with no or a per head decay also the one pass kernel's bits, output and state."""
    op.reset()
    for (B, T, H, dk, dv) in [(3, 77, 2, 48, 40), (2, 300, 2, 128, 128), (2, 150, 3, 64, 64)]:
        q, k, v, g, beta, s0 = make(B, T, H, dk, dv, rule, kind, dtype=dtype, device="cuda", s0=True, seed=T)
        kw = dict(rule=rule, scale=0.7, initial_state=s0, output_final_state=True)
        o64, S64 = _f64(q, k, v, g, beta, s0, rule, 0.7)
        got = {}
        for carry in TK.CARRIES:
            o, S = LA.linear_attention(q, k, v, g, beta, passes=2, carry=carry, **kw)
            last = LA.last_call()
            assert last["impl"] == "triton" and last["checked"], last
            assert last["config"]["PASSES"] == 2 and last["config"]["QS1"] == int(carry == "proj")
            assert o.dtype == dtype and S.dtype == torch.float32
            assert _rel(S, S64) < 1e-5, (carry, _rel(S, S64))
            if dtype == torch.float32:
                assert last["errors"]["o"] < 1e-5 and _rel(o, o64) < 1e-5, (carry, last["errors"])
            o2, S2 = LA.linear_attention(q, k, v, g, beta, passes=2, carry=carry, **kw)
            assert torch.equal(o, o2) and torch.equal(S, S2), "two runs differ"
            oa, Sa = LA.linear_attention(_sl(q, 1), _sl(k, 1), _sl(v, 1), _sl(g, 1), _sl(beta, 1), rule=rule,
                                         scale=0.7, initial_state=_sl(s0, 1), output_final_state=True, passes=2,
                                         carry=carry)
            assert torch.equal(oa, o[1:2]) and torch.equal(Sa, S[1:2]), "a row alone and in a batch differ"
            got[carry] = (o, S)
        o1, S1 = LA.linear_attention(q, k, v, g, beta, passes=1, **kw)
        assert "PASSES" not in LA.last_call()["config"]
        if kind != "channel":
            for o, S in got.values():
                assert torch.equal(o, o1) and torch.equal(S, S1), "not the one pass kernel's bits"
        else:   # the per channel sums run in each launch's own layout: equal to rounding, not to the bit
            for o, S in got.values():
                assert _rel(S, S1.double()) < 1e-6
                if dtype == torch.float32:
                    assert _rel(o, o1.double()) < 1e-6


@needs_cuda
@pytest.mark.parametrize("rule", ["add", "delta"])
def test_two_pass_prefill_tf32_dots(rule):
    """TF32 dots (opt in): inside the TF32 tolerance of the first call check, the same bits run to
    run and for a row alone, and the one pass kernel's TF32 bits."""
    op.reset()
    for (B, T, H, dk, dv) in [(2, 300, 2, 128, 128), (2, 150, 3, 64, 64)]:
        q, k, v, g, beta, s0 = make(B, T, H, dk, dv, rule, "scalar", dtype=torch.float32, device="cuda", s0=True)
        kw = dict(rule=rule, initial_state=s0, output_final_state=True, allow_tf32=True)
        o, S = LA.linear_attention(q, k, v, g, beta, passes=2, **kw)
        assert LA.last_call()["checked"] and LA.last_call()["config"]["PASSES"] == 2
        o2, S2 = LA.linear_attention(q, k, v, g, beta, passes=2, **kw)
        assert torch.equal(o, o2) and torch.equal(S, S2)
        oa = LA.linear_attention(_sl(q, 1), _sl(k, 1), _sl(v, 1), _sl(g, 1), _sl(beta, 1), rule=rule,
                                 initial_state=_sl(s0, 1), allow_tf32=True, passes=2)
        assert torch.equal(oa, o[1:2])
        o1, S1 = LA.linear_attention(q, k, v, g, beta, passes=1, **kw)
        assert torch.equal(o, o1) and torch.equal(S, S1)
        strict = LA.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0, passes=2)
        assert not torch.equal(strict, o), "TF32 was not used"


@needs_cuda
def test_strict_and_tf32_calls_are_checked_separately():
    """A strict float32 call must not mark the TF32 call of the same shapes as verified."""
    op.reset()
    q, k, v, g, beta, _ = make(1, 64, 2, 32, 32, "delta", "scalar", dtype=torch.float32, device="cuda")
    for passes in (1, 2):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=passes)
        assert LA.last_call()["checked"]
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=passes, allow_tf32=True)
        assert LA.last_call()["checked"], "the TF32 call rode on the strict call's check"
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=passes, allow_tf32=True)
        assert not LA.last_call()["checked"]


@needs_cuda
@pytest.mark.parametrize("d", [64, 128])
def test_two_pass_tiles_do_not_change_bits(d):
    """The value blocks and warps of both passes (the tile choices of triton_kernels.TILES) are
    free: every choice gives the same bits, at key and value widths 64 and 128, with a per head and
    a per key channel decay."""
    for rule, kind in [("add", "scalar"), ("delta", "scalar"), ("add", "channel"), ("delta", "channel")]:
        q, k, v, g, beta, s0 = make(2, 100, 2, d, d, rule, kind, dtype=torch.float32, device="cuda", s0=True)
        outs = []
        for bv, w, bv2, w2, qs1 in [(32, 4, 32, 4, 0), (16, 8, 32, 4, 0), (64, 4, 32, 8, 1), (32, 8, 16, 4, 1),
                                    (32, 4, 64, 8, 0), (32, 4, d, 4, 0)]:
            cfg = {"PASSES": 2, "CHUNK": 16, "BK": d, "BV": bv, "num_warps": w, "BV2": bv2, "warps2": w2, "QS1": qs1}
            TK.check_two_pass_config(cfg, d, d, True)
            outs.append(TK.forward2(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=s0, cfg=cfg))
        for o, s in outs[1:]:
            assert torch.equal(o, outs[0][0]) and torch.equal(s, outs[0][1]), rule


@needs_cuda
def test_two_pass_deterministic_config_is_dims_only_and_bitwise_across_sm_counts():
    from truestar.kernel.triton_backend import target_limits
    for rule in ("add", "delta"):
        q, k, v, g, beta, _ = make(3, 150, 2, 32, 32, rule, "scalar", dtype=torch.float32, device="cuda")
        cfgs, outs = [], []
        for sms in (26, 70, 132):
            with target_limits(sms, 101376, 16 << 30):
                cfgs.append(TK.two_pass_config(32, 32, deterministic=True))
                outs.append(LA.linear_attention(q, k, v, g, beta, rule=rule, deterministic=True, passes=2))
        assert cfgs[0] == cfgs[1] == cfgs[2] and cfgs[0]["CHUNK"] == TK.DET_CHUNK
        assert all(torch.equal(o, outs[0]) for o in outs)
        # batch splits: the rows one at a time, and two and one, give the batch's bits
        parts = [LA.linear_attention(*(None if x is None else x[a:b] for x in (q, k, v, g, beta)), rule=rule,
                                     deterministic=True, passes=2) for a, b in ((0, 1), (1, 3))]
        assert torch.equal(torch.cat(parts), outs[0]), "a batch split changed the bits"
    with pytest.raises(LinAttnError, match="TS1063"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", deterministic=True, passes=2, chunk=64)


@needs_cuda
def test_two_pass_chunk_sizes_differ_only_by_rounding_and_error_does_not_grow():
    for rule in ("add", "delta"):
        q, k, v, g, beta, _ = make(2, 512, 2, 64, 64, rule, "scalar", dtype=torch.float32, device="cuda")
        for carry in TK.CARRIES:
            rep = LA.chunk_invariance(q, k, v, g, beta, rule=rule, chunks=(16, 32, 64), passes=2, carry=carry)
            for c, e in rep["vs_float64"].items():
                assert e["o"] < 2e-5 and e["final_state"] < 2e-5, (rule, c, e)
            for pair, d in rep["pairs"].items():
                assert d["per_element"] < 2e-5, (rule, pair, d)
        q, k, v, g, beta, _ = make(1, 4096, 2, 64, 64, rule, "scalar", dtype=torch.float32, device="cuda", gscale=0.05)
        rep = LA.chain_error(q, k, v, g, beta, rule=rule, chunk=16, passes=2)
        assert rep["worst"] < 2e-5 and rep["last_over_first"] < 4, (rule, rep["worst"], rep["last_over_first"])


@needs_cuda
def test_two_pass_short_lengths_strong_decay_and_non_finite_inputs(monkeypatch):
    op.reset()
    for T in (1, 5, 16, 17):     # below a chunk, one chunk, one step into the second
        q, k, v, g, beta, s0 = make(2, T, 2, 16, 24, "delta", "scalar", dtype=torch.float32, device="cuda", s0=True)
        o64, S64 = _f64(q, k, v, g, beta, s0, "delta")
        for carry in TK.CARRIES:
            o, S = LA.linear_attention(q, k, v, g, beta, rule="delta", initial_state=s0, output_final_state=True,
                                       passes=2, carry=carry)
            assert o.shape == (2, T, 2, 24) and _rel(o, o64) < 1e-5 and _rel(S, S64) < 1e-5, (T, carry)
    # head dims under a tile (4, 8), a key width that is no power of two, a wide value, T 0 and 1
    for (B, T, H, dk, dv) in [(3, 50, 4, 4, 8), (2, 40, 2, 17, 200), (2, 70, 1, 256, 256), (2, 0, 2, 32, 32),
                              (2, 1, 2, 64, 64)]:
        for rule, kind in (("add", "channel"), ("delta", "scalar")):
            q, k, v, g, beta, s0 = make(B, T, H, dk, dv, rule, kind, dtype=torch.float32, device="cuda", s0=True)
            o64, S64 = _f64(q, k, v, g, beta, s0, rule)
            for carry in TK.CARRIES:
                kw = dict(rule=rule, output_final_state=True, passes=2, carry=carry)
                o, S = LA.linear_attention(q, k, v, g, beta, initial_state=s0, **kw)
                assert o.shape == (B, T, H, dv) and _rel(S, S64) < 1e-5 and (T == 0 or _rel(o, o64) < 1e-5)
                o2, S2 = LA.linear_attention(q, k, v, g, beta, initial_state=s0, **kw)
                oa, Sa = LA.linear_attention(_sl(q, 1), _sl(k, 1), _sl(v, 1), _sl(g, 1), _sl(beta, 1),
                                             initial_state=_sl(s0, 1), **kw)
                assert torch.equal(o, o2) and torch.equal(S, S2), (dk, dv, rule, carry)
                assert torch.equal(oa, o[1:2]) and torch.equal(Sa, S[1:2]), (dk, dv, rule, carry)
    for kind in ("scalar", "channel"):   # log decays down to -60 per step: nothing overflows
        q, k, v, g, beta, _ = make(1, 70, 2, 16, 16, "delta", kind, dtype=torch.float32, device="cuda", gscale=60.0)
        o64, _ = _f64(q, k, v, g, beta, None, "delta")
        o = LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2)
        assert torch.isfinite(o).all() and _rel(o, o64) < 1e-5
    # a nan or inf value at one step: that step's output is not finite, no other value column is
    # touched, and no chunk before its own is (inside its own chunk the masked scores multiply it by
    # zero, so earlier steps of that chunk are not finite either, as in the one pass kernel)
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")   # the check compares finite values; this is propagation
    q, k, v, g, beta, _ = make(1, 64, 1, 16, 16, "add", "scalar", dtype=torch.float32, device="cuda")
    for bad in (float("nan"), float("inf")):
        vb = v.clone()
        vb[0, 40, 0, 3] = bad
        for passes in (1, 2):
            o = LA.linear_attention(q, k, vb, g, rule="add", passes=passes)
            assert torch.isfinite(o[0, :32]).all() and not torch.isfinite(o[0, 40, 0, 3]), (bad, passes)
            assert torch.isfinite(o[0, :, 0, :3]).all() and torch.isfinite(o[0, :, 0, 4:]).all(), (bad, passes)


@needs_cuda
def test_two_pass_gradients_and_the_default_rule(monkeypatch):
    """Off by default (TWO_PASS_MIN_T = 0: the one pass kernel); with a threshold, calls of at least
    that many steps run the two pass kernels, and their gradients (the chunked form's autograd)
    match float64 for every input."""
    q, k, v, g, beta, s0 = make(1, 100, 2, 32, 32, "delta", "scalar", dtype=torch.float32, device="cuda", s0=True)
    assert TK.TWO_PASS_MIN_T == 0
    LA.linear_attention(q, k, v, g, beta, rule="delta")
    assert "PASSES" not in LA.last_call()["config"]
    monkeypatch.setattr(TK, "TWO_PASS_MIN_T", 64)
    LA.linear_attention(q[:, :63], k[:, :63], v[:, :63], g[:, :63], beta[:, :63], rule="delta")
    assert "PASSES" not in LA.last_call()["config"]
    for rule in ("add", "delta"):
        q, k, v, g, beta, s0 = make(1, 100, 2, 32, 32, rule, "scalar", dtype=torch.float32, device="cuda", s0=True)
        res = LA.check_gradients(q, k, v, g, beta, rule=rule, initial_state=s0)
        assert LA.last_call()["config"].get("PASSES") == 2
        tol = res.pop("tol")
        assert max(res.values()) <= tol, res


@needs_cuda
def test_two_pass_refusals_and_the_first_call_check(monkeypatch):
    q, k, v, g, beta, _ = make(1, 64, 2, 32, 32, "delta", "scalar", dtype=torch.float32, device="cuda")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=3)
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2, carry="both")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=1, carry="proj")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2, impl="chunked")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), rule="delta", passes=2)
    # the default carry is "proj", whose scratch is the output's size whatever the call; the per
    # chunk states of carry "state" are bounded, and a call that names it above the bound is refused
    want = LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2, carry="state")
    assert LA.last_call()["config"]["QS1"] == 0
    assert TK.state_scratch_bytes(1, 64, 2, 32, 32, 16) == 4 * 2 * 4 * 32 * 32
    monkeypatch.setattr(TK, "STATE_SCRATCH_MAX", 4 * 2 * 4 * 32 * 32 - 1)
    with pytest.raises(LinAttnError, match="TS1061.*carry='proj'"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2, carry="state")
    got = LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2)
    assert LA.last_call()["config"]["QS1"] == 1 and torch.equal(got, want)
    monkeypatch.undo()
    op.reset()
    real = TK.forward2

    def broken(*a, **kw):
        o, s = real(*a, **kw)
        o[:, 40:41, 0, 3] += 1e-3 * o.abs().max()    # one element of one step
        return o, s

    monkeypatch.setattr(TK, "forward2", broken)
    with pytest.raises(LA.LinAttnMismatchError, match="TS1060"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2)
    op.reset()


def test_two_pass_options_are_refused_off_cuda():
    q, k, v, g, beta, _ = make(1, 8, 1, 4, 4, "delta", "scalar")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=2)
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", carry="state")
    with pytest.raises(LinAttnError, match="TS1061"):
        LA.linear_attention(q, k, v, g, beta, rule="delta", passes=0)
    cfg = TK.two_pass_config(128, 128, deterministic=True)
    assert cfg == TK.two_pass_config(128, 128, deterministic=True, chunk=16) and cfg["PASSES"] == 2
    assert all(TK.two_pass_config(d, d, deterministic=False, allow_tf32=t)["BK"] == d
               for d in (64, 128) for t in (False, True))
    # scratch buffers are indexed with 32 bit offsets: what would wrap is refused, never run
    TK._check_offsets(2 ** 31 - 1, "x", (1,))
    with pytest.raises(LinAttnError, match="TS1061.*32 bit"):
        TK._check_offsets(2 ** 31, "x", (1,))


MPS = torch.backends.mps.is_available()


@pytest.mark.skipif(not MPS, reason="needs an MPS device")
@pytest.mark.parametrize("rule,kind", [("add", "none"), ("add", "scalar"), ("delta", "none"), ("add", "channel")])
def test_mps_runs_the_chunked_form_checked_against_float64_on_the_cpu(rule, kind):
    """MPS has no float64: the first call check runs the float64 recurrence on the CPU (it failed
    with a float64 conversion error on the device before 2026-11-25)."""
    op.reset()
    q, k, v, g, beta, _ = make(2, 64, 2, 16, 8, rule, kind, dtype=torch.float32, seed=3)
    dev = [None if t is None else t.to("mps") for t in (q, k, v, g, beta)]
    o, S = LA.linear_attention(*dev, rule=rule, output_final_state=True)
    info = LA.last_call()
    assert info["impl"] == ("chunked" if kind == "channel" else "metal") and info["checked"]
    assert o.device.type == "mps"
    assert info["errors"]["o"] < 1e-5 and info["errors"]["final_state"] < 1e-5
    o_cpu = LA.linear_attention(q, k, v, g, beta, rule=rule)
    assert torch.allclose(o.cpu(), o_cpu, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not MPS, reason="needs an MPS device")
@pytest.mark.parametrize("rule,kind", [("add", "none"), ("add", "scalar"), ("delta", "none"), ("delta", "scalar")])
@pytest.mark.parametrize("T,dk,dv", [(37, 16, 8), (200, 64, 64), (65, 128, 96)])
def test_metal_kernels_match_float64_bitwise_run_to_run_and_batch_invariant(rule, kind, T, dk, dv):
    op.reset()
    q, k, v, g, beta, s0 = make(3, T, 2, dk, dv, rule, kind, dtype=torch.float32, seed=T + dk, s0=True)
    dev = [None if t is None else t.to("mps") for t in (q, k, v, g, beta, s0)]
    o1, S1 = LA.linear_attention(*dev[:5], rule=rule, initial_state=dev[5], scale=0.7, output_final_state=True)
    info = LA.last_call()
    assert info["impl"] == "metal" and info["checked"]
    o64, s64 = recurrent(*(None if t is None else t.double() for t in (q, k, v, g, beta)), rule=rule,
                         scale=0.7, initial_state=s0.double())
    assert float((o1.cpu().double() - o64).abs().max() / o64.abs().max()) < 1e-5
    assert float((S1.cpu().double() - s64).abs().max() / s64.abs().max()) < 1e-5
    o2, S2 = LA.linear_attention(*dev[:5], rule=rule, initial_state=dev[5], scale=0.7, output_final_state=True)
    assert torch.equal(o1.cpu(), o2.cpu()) and torch.equal(S1.cpu(), S2.cpu())
    one = [None if t is None else t[1:2] for t in dev]
    o3 = LA.linear_attention(*one[:5], rule=rule, initial_state=one[5], scale=0.7)
    assert torch.equal(o1[1:2].cpu(), o3.cpu())


@pytest.mark.skipif(not MPS, reason="needs an MPS device")
def test_metal_kernels_half_inputs_and_gradients():
    op.reset()
    q, k, v, g, beta, _ = make(2, 50, 2, 32, 16, "delta", "scalar", dtype=torch.float32, seed=9)
    dev = [None if t is None else t.to("mps").requires_grad_(True) for t in (q, k, v)] +           [g.to("mps"), beta.to("mps")]
    o = LA.linear_attention(*dev, rule="delta")
    assert LA.last_call()["impl"] == "metal"
    o.square().sum().backward()
    ref = [t.clone().requires_grad_(True) for t in (q, k, v)]
    LA.linear_attention(*ref, g, beta, rule="delta").square().sum().backward()
    for a, b in zip(dev[:3], ref):
        assert torch.allclose(a.grad.cpu(), b.grad, rtol=1e-3, atol=1e-4)
    oh = LA.linear_attention(*(t.detach().half() for t in dev[:3]), dev[3], dev[4], rule="delta")
    assert oh.dtype == torch.float16 and LA.last_call()["checked"]


@pytest.mark.skipif(not MPS, reason="needs an MPS device")
def test_metal_value_block_width_does_not_change_bits(monkeypatch):
    from truestar.linattn import metal_kernels as MKm
    q, k, v, g, beta, _ = make(1, 70, 2, 32, 48, "delta", "scalar", dtype=torch.float32, seed=4)
    dev = [t.to("mps") for t in (q, k, v, g, beta)]
    outs = []
    for cap in ("4", "16", "64"):
        monkeypatch.setattr("truestar.linattn.metal_kernels.BV_CAP", int(cap))
        outs.append(MKm.forward(*dev, rule="delta", scale=1.0, initial_state=None))
    assert all(torch.equal(outs[0][0].cpu(), o.cpu()) and torch.equal(outs[0][1].cpu(), s.cpu()) for o, s in outs[1:])


# ----------------------------------------------------------------------------- the IR op with a state
# linear_attention_state (ir/linattn_ops.py, docs/LINEAR_ATTENTION.md section 13): two results, the
# output and the state after the last step. Its reverse, forward and batching rules are checked by
# finite differences in tests/test_autodiff.py, test_forward.py and test_batched.py; here the op
# itself, compiled.


def _state_program(rule, T, dtype, with_s0=True, B=2, H=3, dk=4, dv=5):
    from truestar import ir
    b = ir.Builder(f"state_{rule}_{T}")
    q, k = b.input("q", dtype, (B, T, H, dk)), b.input("k", dtype, (B, T, H, dk))
    v, g = b.input("v", dtype, (B, T, H, dv)), b.input("g", dtype, (B, T, H))
    beta = b.input("beta", dtype, (B, T, H)) if rule == "delta" else None
    s0 = b.input("s0", dtype, (B, H, dk, dv)) if with_s0 else None
    return b.build(list(b.op_multi("linear_attention_state", q, k, v, g, beta, s0, rule=rule, scale=0.5)))


def _state_inputs(rule, T, dtype, with_s0=True, seed=0, B=2, H=3, dk=4, dv=5):
    q, k, v, g, beta, s0 = make(B, T, H, dk, dv, rule, "scalar", dtype=dtype, seed=seed, s0=True)
    return [x for x in (q, k, v, g, beta if rule == "delta" else None, s0 if with_s0 else None) if x is not None]


@pytest.mark.parametrize("rule", ["add", "delta"])
def test_state_op_reference_chains_exactly_like_one_long_call(rule):
    """The definition of the state result: running steps 1 to 7 and then steps 8 to 12 from the
    returned state is the run of all 12, to float64 rounding, and a step from no state is a step
    from zeros."""
    from truestar import ir
    xs = _state_inputs(rule, 12, torch.float64)
    seq, s0 = xs[:-1], xs[-1]
    whole_o, whole_s = ir.run(_state_program(rule, 12, torch.float64), *xs)
    o1, s1 = ir.run(_state_program(rule, 7, torch.float64), *[x[:, :7] for x in seq], s0)
    o2, s2 = ir.run(_state_program(rule, 5, torch.float64), *[x[:, 7:] for x in seq], s1)
    assert (torch.cat([o1, o2], 1) - whole_o).abs().max() < 1e-13
    assert (s2 - whole_s).abs().max() < 1e-13
    none_o, none_s = ir.run(_state_program(rule, 12, torch.float64, with_s0=False), *seq)
    zero_o, zero_s = ir.run(_state_program(rule, 12, torch.float64), *seq, torch.zeros_like(s0))
    assert torch.equal(none_o, zero_o) and torch.equal(none_s, zero_s)
    assert (none_o - whole_o).abs().max() > 1e-3          # the state is read


@pytest.mark.parametrize("rule", ["add", "delta"])
@pytest.mark.parametrize("T", [1, 20])
def test_state_op_compiles_on_the_cpu_and_both_results_are_checked(rule, T):
    """float32 on the CPU (the chunked form with an initial state): the first call is checked
    against the float64 recurrence for both results, nothing falls back, the state is float32 and
    two calls give the same bits. One token (a decode step) and 20 (crosses a chunk border)."""
    from truestar import ir
    from truestar.compiler import compile_program

    prog = _state_program(rule, T, torch.float32)
    assert [str(o.type.dtype) for o in prog.outputs] == ["torch.float32", "torch.float32"]
    xs = _state_inputs(rule, T, torch.float32)
    cp = compile_program(prog, "cpu", "float32")
    o, s = cp(list(xs))
    want_o, want_s = ir.run(prog, *xs)
    assert o.shape == want_o.shape and s.shape == want_s.shape == (2, 3, 4, 5)
    assert (o.double() - want_o).abs().max() < 1e-5 and (s.double() - want_s).abs().max() < 1e-5
    assert not cp.report.fallbacks, [f["ops"] for f in cp.report.fallbacks]
    o2, s2 = cp(list(xs))
    assert torch.equal(o, o2) and torch.equal(s, s2)


def test_state_op_shape_rule_refuses_a_wrong_state():
    from truestar import ir
    from truestar.ir.core import ShapeError
    b = ir.Builder("bad")
    q, k = b.input("q", torch.float32, (2, 3, 2, 4)), b.input("k", torch.float32, (2, 3, 2, 4))
    v, g = b.input("v", torch.float32, (2, 3, 2, 5)), b.input("g", torch.float32, (2, 3, 2))
    with pytest.raises(ShapeError, match="state before the first step"):
        b.op_multi("linear_attention_state", q, k, v, g, None, b.input("s", torch.float32, (2, 2, 5, 4)),
                   rule="add", scale=1.0)
    with pytest.raises(ShapeError, match="state before the first step"):     # the state of float32 operands is float32
        b.op_multi("linear_attention_state", q, k, v, g, None, b.input("t", torch.float64, (2, 2, 4, 5)),
                   rule="add", scale=1.0)
    with pytest.raises(ShapeError, match="both are absent"):
        b.op("linear_attention_state_vjp", q, k, v, g, None, None, None, None, rule="add", scale=1.0, wrt=0)


@needs_cuda
@pytest.mark.parametrize("rule", ["add", "delta"])
def test_state_op_compiled_on_cuda_runs_the_kernels_and_chains(rule):
    """On CUDA the op runs the Triton kernels with their initial and final state: one token steps
    chained from the state against the float64 recurrence of the whole sequence, bitwise stable."""
    from truestar import ir
    from truestar.compiler import compile_program

    T = 10
    xs = _state_inputs(rule, T, torch.float32)
    seq, s0 = xs[:-1], xs[-1]
    want_o, want_s = ir.run(_state_program(rule, T, torch.float32), *xs)
    step = compile_program(_state_program(rule, 1, torch.float32), "cuda", "float32")
    runs = []
    for _ in range(2):
        state, outs = s0.cuda(), []
        for t in range(T):
            o, state = step([x[:, t:t + 1].cuda() for x in seq] + [state])
            outs.append(o)
        runs.append((torch.cat(outs, 1), state))
    assert op.last_call()["impl"] == "triton"
    assert (runs[0][0].double().cpu() - want_o).abs().max() < 2e-5
    assert (runs[0][1].double().cpu() - want_s).abs().max() < 2e-5
    assert torch.equal(runs[0][0], runs[1][0]) and torch.equal(runs[0][1], runs[1][1])
    assert not step.report.fallbacks
