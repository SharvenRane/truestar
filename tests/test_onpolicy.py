"""truestar.onpolicy: one native DecoderLM for the RL trainer and sampler, bitwise (docs/ONPOLICY.md).

The trainer's teacher forced logits (right padded batch) and the sampler's (left padded masked
prefill, whole or in pieces, then decode steps against the KV cache, rows in lockstep) must be
bitwise equal for every token, every batch size and row position, float32 and bfloat16, dense and
routed. The baseline (the same model source run eagerly through PyTorch) is measured beside it.
Every check prints a ROW line (tee the run, grep ROW).
"""

import numpy as np
import pytest
import torch

from truestar import onpolicy as OP
from truestar.models import build_model, decoder_config

V = 1000


def _row(msg):
    """A measured row, printed and warned: a plain UserWarning reaches the run summary through pytest's
    worker processes (a warning class defined here cannot be unpickled by the xdist controller)."""
    import warnings
    print(msg)
    warnings.warn(msg, UserWarning)

V = 1000
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _model(fam, dt, vocab=V, dim=128, depth=2):
    raw = dict(model_type=fam, vocab_size=vocab, hidden_size=dim, intermediate_size=2 * dim, num_hidden_layers=depth,
               num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=512,
               rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False)
    if fam == "qwen3_moe":
        raw.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=dim // 2, norm_topk_prob=True)
    return build_model(decoder_config(raw), dt)


def _params(m, dev, seed=3):
    p = m.init(seed)
    return _to(p, dev)


def _to(p, dev):
    if isinstance(p, dict):
        return {k: _to(v, dev) for k, v in p.items()}
    return p.to(dev)


def _rows(n=8, seed=5, lo=20, hi=70, vocab=V):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(lo, hi, (n,), generator=g).tolist()
    rows = [torch.randint(0, vocab, (k,), generator=g) for k in lens]
    plen = [max(3, k // 2 - int(x)) for k, x in zip(lens, torch.randint(0, 8, (n,), generator=g))]
    return rows, plen


_INT = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16,
        torch.float64: torch.int64}


def _bits_differ(a, b):
    """Per row of [..., V]: True where any element's bits differ (integer views; no bar, no tolerance)."""
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    return (a.contiguous().view(_INT[a.dtype]) != b.contiguous().view(_INT[b.dtype])).any(-1)


CASES = [("train", [0]), ("train", [0, 1, 2]), ("train", list(range(8))), ("train", [5, 0]),
         ("sample", [0]), ("sample", [0, 1, 2]), ("sample", list(range(8))), ("sample", [7, 3, 0]),
         ("chunk3", [2, 0, 4]), ("chunk7", list(range(8)))]


def _measure(pm, p, rows, plen):
    """(tokens differing, tokens compared, max abs difference) of every case against each row's
    trainer logits at batch 1."""
    ref = {}
    for i in range(len(rows)):
        ref[i] = pm.train_logits(p, [rows[i]])[0]
    nd = tot = 0
    mx = 0.0
    per = {}
    for kind, idx in CASES:
        sub = [rows[i] for i in idx]
        if kind == "train":
            got = pm.train_logits(p, sub)
        else:
            chunk = int(kind[5:]) if kind.startswith("chunk") else 0
            got, _ = pm.sampler_logits(p, sub, [plen[i] for i in idx], chunk=chunk)
        d = 0
        for i, g in zip(idx, got):
            d += int(_bits_differ(g, ref[i]).sum())
            tot += len(rows[i])
            mx = max(mx, float((g.double() - ref[i].double()).abs().max()))
        per[f"{kind}B{len(idx)}"] = d
        nd += d
    return nd, tot, mx, per


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", ["f32", "bf16"])
@pytest.mark.parametrize("fam", ["qwen3", "llama", "qwen3_moe"])
def test_trainer_and_sampler_logits_are_bitwise_equal(fam, dt, dev):
    m = _model(fam, dt)
    p = _params(m, dev)
    rows, plen = _rows()
    nd, tot, mx, per = _measure(OP.PolicyModel(m, device=dev), p, rows, plen)
    _row(f"ROW onpolicy compiled invariant {fam} {dt} {dev}: {nd}/{tot} tokens differ, max {mx:.3g} {per}")
    assert nd == 0, per


def _executor(dev, dt, **kw):
    from truestar.compiler import CompiledExecutor
    return CompiledExecutor(dev, {"f32": "float32", "bf16": "bfloat16"}[dt], **kw)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_default_executor_measured(dt, dev):
    """The before row: the default compiled executor (cuBLAS float32 contractions, attention tiles by query and
    key count, split KV decodes). On CUDA float32 it is not bitwise (G14 11-30, commit 84aa25dd)."""
    m = _model("qwen3", dt)
    p = _params(m, dev)
    rows, plen = _rows()
    try:
        nd, tot, mx, per = _measure(OP.PolicyModel(m, _executor(dev, dt), device=dev), p, rows, plen)
    except Exception as e:      # noqa: BLE001  the before row records a crash as what it is
        if type(e).__name__ != "OutOfResources":
            raise
        _row(f"ROW onpolicy compiled default qwen3 {dt} {dev}: the default attention tile does not fit: {e}")
        return
    _row(f"ROW onpolicy compiled default qwen3 {dt} {dev}: {nd}/{tot} tokens differ, max {mx:.3g} {per}")
    if dev == "cuda" and dt == "f32":
        assert nd > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA: split KV decodes start above 256 keys")
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_long_contexts_split_kv_only_in_the_default_mode(dt):
    """Rows of 300 to 420 tokens: the sampler's decode steps run over more than 256 cache slots, where the
    default executor splits the keys into chunks and merges them (another order than the trainer's one
    pass). The policy invariant mode never splits."""
    m = _model("qwen3", dt, vocab=500, dim=128, depth=1)
    p = _params(m, "cuda")
    rows, plen = _rows(n=3, vocab=500, lo=300, hi=420)
    plen = [k - 24 for k in (len(r) for r in rows)]
    res = {}
    for mode, ex in (("default", _executor("cuda", dt)), ("invariant", _executor("cuda", dt, policy_invariant=True))):
        pm = OP.PolicyModel(m, ex, device="cuda")
        try:
            ref = pm.train_logits(p, rows)
            got, _ = pm.sampler_logits(p, rows, plen)
        except Exception as e:      # noqa: BLE001  a default tile that does not fit is the before row
            if mode != "default" or type(e).__name__ != "OutOfResources":
                raise
            res[mode] = "crash (OutOfResources)"
            continue
        res[mode] = sum(int(_bits_differ(a, b).sum()) for a, b in zip(got, ref))
    _row(f"ROW onpolicy long context {dt} cuda: tokens differing default {res['default']}, invariant "
         f"{res['invariant']} (of {sum(len(r) for r in rows)})")
    assert res["invariant"] == 0


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_eager_pytorch_baseline_measured(dt, dev):
    """The same source eagerly through PyTorch: measured, not required (the before row)."""
    m = _model("qwen3", dt)
    p = _params(m, dev)
    rows, plen = _rows()
    nd, tot, mx, per = _measure(OP.PolicyModel(m, executor="torch", device=dev), p, rows, plen)
    _row(f"ROW onpolicy eager {dt} {dev}: {nd}/{tot} tokens differ, max {mx:.3g} {per}")
    if dev == "cuda":
        assert nd > 0, "eager CUDA is expected to differ between the trainer and the sampler paths"


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("fam", ["qwen3", "qwen3_moe"])
def test_generate_then_score_is_bitwise_with_masks(fam, dev):
    m = _model(fam, "bf16", vocab=400, dim=64)
    p = _params(m, dev)
    rows, plen = _rows(n=4, vocab=400, lo=10, hi=30)
    pm = OP.PolicyModel(m, device=dev)
    clock = OP.PolicyClock(p, max_lag=0)
    rolls = pm.generate(p, [r[:q] for r, q in zip(rows, plen)], 8, temperature=0.8, top_k=40, top_p=0.9, seed=7,
                        chunk=5, version=clock.current)
    sc = pm.score(p, rolls, clock=clock)
    assert OP.rollouts_equal([r.logprobs for r in rolls], sc)
    assert all(r.masks is not None and r.version == clock.current for r in rolls)
    # the mask matters: the trainer's full vocabulary logprob is another number (the bug it removes)
    full = [OP.policy_logprobs(lg[len(r.prompt) - 1:len(r.prompt) - 1 + len(r.tokens)], r.tokens, r.temperature)
            for r, lg in zip(rolls, pm.train_logits(p, [np.concatenate([r.prompt, r.tokens]) for r in rolls]))]
    off = sum(int((a != b).sum()) for a, b in zip(full, sc))
    _row(f"ROW onpolicy masks {fam} {dev}: {off}/{sum(len(x) for x in sc)} logprobs differ without the mask")
    assert off > 0
    # a rerun with the same seed draws the same tokens
    again = pm.generate(p, [r[:q] for r, q in zip(rows, plen)], 8, temperature=0.8, top_k=40, top_p=0.9, seed=7)
    assert all(np.array_equal(a.tokens, b.tokens) for a, b in zip(rolls, again))


@pytest.mark.parametrize("dev", DEVICES)
def test_routes_are_returned_and_replayed(dev):
    m = _model("qwen3_moe", "f32", vocab=400, dim=64)
    p = _params(m, dev)
    rows, plen = _rows(n=3, vocab=400, lo=10, hi=24)
    pm = OP.PolicyModel(m, device=dev)
    rolls = pm.generate(p, [r[:q] for r, q in zip(rows, plen)], 6, temperature=1.0, seed=2)
    full = [np.concatenate([r.prompt, r.tokens]) for r in rolls]
    own = pm.train_routes(p, full)
    for b, r in enumerate(rolls):
        assert r.routes.shape == (m.routed_layers, len(full[b]) - 1, 2)
        assert np.array_equal(own[:, b, :r.routes.shape[1]].numpy(), r.routes)
    assert OP.rollouts_equal([r.logprobs for r in rolls], pm.score(p, rolls, replay=True))
    # replay is really used: other experts give other logprobs
    for r in rolls:
        r.routes = (r.routes + 1) % 4
    wrong = pm.score(p, rolls, replay=True)
    assert not OP.rollouts_equal([r.logprobs for r in rolls], wrong)


def test_a_router_change_flips_routes_that_replay_keeps():
    """A trainer whose router differs a little from the sampler's (a weight change between sampling and
    training) picks other experts for some tokens; with replay it uses the sampler's."""
    m = _model("qwen3_moe", "f32", vocab=400, dim=64)
    p = _params(m, "cpu")
    rows, plen = _rows(n=3, vocab=400, lo=10, hi=24)
    pm = OP.PolicyModel(m, device="cpu")
    rolls = pm.generate(p, [r[:q] for r, q in zip(rows, plen)], 6, temperature=1.0, seed=2)
    q = _to(p, "cpu")
    g = torch.Generator().manual_seed(9)
    w = q["l0"]["mlp"]["gate"]["w"]
    q["l0"]["mlp"]["gate"]["w"] = w + 0.05 * torch.randn(w.shape, generator=g)
    full = [np.concatenate([r.prompt, r.tokens]) for r in rolls]
    own = pm.train_routes(q, full)
    flips = sum(int((own[:, b, :r.routes.shape[1]].numpy() != r.routes).any(-1).sum()) for b, r in enumerate(rolls))
    _row(f"ROW onpolicy route flips after a router change: {flips}")
    assert flips > 0


def test_staleness_and_foreign_digests_are_refused():
    m = _model("qwen3", "f32", vocab=100, dim=32)
    p = m.init(1)
    clock = OP.PolicyClock(p, max_lag=1)
    v0 = clock.current
    q = {k: v for k, v in p.items()}
    q["norm"] = {"w": p["norm"]["w"] + 1.0}
    v1 = clock.advance(q)
    clock.check([v0, v1])
    q2 = {k: v for k, v in q.items()}
    q2["norm"] = {"w": q["norm"]["w"] + 1.0}
    clock.advance(q2)
    with pytest.raises(OP.PolicyError) as e:
        clock.check([v0])
    assert e.value.code == "TS1830"
    with pytest.raises(OP.PolicyError) as e:
        clock.check([OP.PolicyVersion(2, v1.digest)])
    assert e.value.code == "TS1831"
    with pytest.raises(OP.PolicyError) as e:
        clock.check([None])
    assert e.value.code == "TS1830"


def _adam_steps(dt_sampler, steps=4, lr=1e-4):
    """Real optimizer steps (torch AdamW on float32 masters of the native model, a next token loss through
    the eager source); the sampler holds the masters cast to its dtype."""
    m = _model("qwen3", "f32", vocab=200, dim=64)
    p = m.init(4)
    leaves = []

    def walk(t):
        for k, v in t.items():
            if isinstance(v, dict):
                walk(v)
            elif v.is_floating_point() and k != "inv":
                v.requires_grad_(True)
                leaves.append(v)
    walk(p)
    opt = torch.optim.AdamW(leaves, lr=lr)
    ids = torch.randint(0, 200, (4, 16), generator=torch.Generator().manual_seed(1))
    cast = {"bf16": torch.bfloat16, "f32": torch.float32}[dt_sampler]

    def snap():
        return _cast(p, cast)
    out = [snap()]
    for _ in range(steps):
        lg = m(p, ids[:, :-1], torch.arange(15))
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 200), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        out.append(snap())
    return out


def _cast(p, dt):
    if isinstance(p, dict):
        return {k: _cast(v, dt) for k, v in p.items()}
    return p.detach().to(dt).clone() if p.is_floating_point() else p.detach().clone()


@pytest.mark.parametrize("dt", ["bf16", "f32"])
def test_delta_sync_sends_changed_bytes_and_hash_checks(dt):
    seq = _adam_steps(dt)
    sender = OP.DeltaSender(seq[0])
    sampler = _cast(seq[0], seq[0]["norm"]["w"].dtype)
    sent = full = 0
    for new in seq[1:]:
        d = sender.encode(new)
        OP.apply_delta(sampler, d)
        assert OP.param_digest(sampler) == OP.param_digest(new)
        sent += d.nbytes
        full += d.full
    _row(f"ROW onpolicy delta {dt}: {sent} of {full} bytes ({sent / full:.4f})")
    assert sent < full
    # a corrupted word is caught by the digest
    d = sender.encode(_cast(seq[0], seq[0]["norm"]["w"].dtype))
    name = next(n for n, (f, a) in d.parts.items() if f != "same")
    form, arrays = d.parts[name]
    arrays = tuple(a.copy() for a in arrays)
    arrays[-1][0] ^= 1
    d.parts[name] = (form, arrays)
    with pytest.raises(OP.PolicyError) as e:
        OP.apply_delta(sampler, d)
    assert e.value.code == "TS1832"


def test_logprobs_ignore_masked_entries_exactly():
    x = np.random.default_rng(0).standard_normal((3, 37))
    m = np.zeros((3, 37), bool)
    m[:, :5] = True
    a = OP.policy_logprobs(x, [1, 2, 3], 0.7, m)
    b = OP.policy_logprobs(x[:, :5], [1, 2, 3], 0.7)
    assert a.tobytes() == b.tobytes() and np.isfinite(a).all()


def test_a_bfloat16_cpu_check_compares_through_torch():
    """kernel.verify.compare_numpy on a CPU bfloat16 tensor (NumPy has no bfloat16): it raised TypeError
    for a bfloat16 program on the CPU executor whose float64 check ran in torch (11-30)."""
    from truestar.kernel import verify
    out = torch.randn(4, 8).to(torch.bfloat16)
    c = verify.compare_numpy("y", out, out.double(), 1e-2)
    assert c.ok


# ---------------------------------------------------------------------------- tensor parallel

def _segmented(m, segs):
    return m.__class__(**{**{f: getattr(m, f) for f in m.__dataclass_fields__}, "row_segments": segs})


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_tp_2_and_4_logits_equal_tp_1_bitwise(dt, dev):
    """TP 2 and TP 4 equal TP 1 (the same rank programs at one rank) bitwise in both dtypes. In float32 TP 1
    also equals the whole trainer program, so TP n equals the trainer and the sampler; in bfloat16 the whole
    program fuses the segment contractions, their adds and the residual into kernels that round otherwise
    (measured, tests/test_onpolicy_diag.py), and that gap is a measured row."""
    from truestar.onpolicy.tp import tp_train_logits
    m = _segmented(_model("qwen3", dt, vocab=500), 4)
    p = _params(m, dev)
    rows, plen = _rows(n=3, vocab=500, lo=12, hi=40)
    pm = OP.PolicyModel(m, device=dev)
    whole = pm.train_logits(p, rows)
    sl, _ = pm.sampler_logits(p, rows, plen, chunk=5)
    assert not any(bool(_bits_differ(a, b).any()) for a, b in zip(whole, sl))   # segmented: trainer == sampler
    tp1 = tp_train_logits(m, p, rows, 1, device=dev, ranks="inline")
    res = {}
    for tp in (2, 4):
        got = tp_train_logits(m, p, rows, tp, device=dev, ranks="inline")
        res[tp] = sum(int(_bits_differ(a, b).sum()) for a, b in zip(got, tp1))
    gap = sum(int(_bits_differ(a, b).sum()) for a, b in zip(tp1, whole))
    _row(f"ROW onpolicy tp inline {dt} {dev}: tokens differing from TP 1 {res}; TP 1 rank path vs whole program "
         f"{gap} of {sum(len(r) for r in rows)}")
    assert res == {2: 0, 4: 0}
    if dt == "f32":
        assert gap == 0


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_ranks_in_processes_with_a_real_all_gather(tp):
    from truestar.onpolicy.tp import tp_train_logits
    m = _segmented(_model("qwen3", "f32", vocab=300, dim=64), 4)
    p = _params(m, "cpu")
    rows, _ = _rows(n=2, vocab=300, lo=10, hi=20)
    ref = OP.PolicyModel(m, device="cpu").train_logits(p, rows)
    got = tp_train_logits(m, p, rows, tp, device="cpu", ranks="process")
    nd = sum(int(_bits_differ(a, b).sum()) for a, b in zip(got, ref))
    _row(f"ROW onpolicy tp processes gloo tp{tp} cpu: {nd} tokens differ from TP 1")
    assert nd == 0


@pytest.mark.parametrize("dev", DEVICES)
def test_tp_without_the_segment_tree_is_not_bitwise(dev):
    """Control: a plain model (one contraction per row projection) against ranks that each contract their half
    and add the halves, as a TP run of the plain model does."""
    from truestar.onpolicy.tp import tp_train_logits
    plain = _model("qwen3", "f32", vocab=500)
    halves = _segmented(plain, 2)
    p = _params(plain, dev)
    rows, _ = _rows(n=3, vocab=500, lo=12, hi=40)
    ref = OP.PolicyModel(plain, device=dev).train_logits(p, rows)
    got = tp_train_logits(halves, p, rows, 2, device=dev, ranks="inline")
    nd = sum(int(_bits_differ(a, b).sum()) for a, b in zip(got, ref))
    _row(f"ROW onpolicy tp control plain vs halves {dev}: {nd} tokens differ")
    assert nd > 0


def _prompts(n=3, seed=9, vocab=500):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (int(k),), generator=g).numpy() for k in torch.randint(4, 11, (n,), generator=g)]


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_tp_sampler_logprobs_equal_the_trainer_bitwise(dt, dev):
    """Rollouts sampled at TP 2 and TP 4 (tp_generate) are scored by the trainer at TP 1 and at the
    sampler's TP with the same bits, draw the same tokens as TP 1, and in float32 equal the whole
    trainer program (PolicyModel.score) too."""
    from truestar.onpolicy.tp import tp_generate, tp_score
    m = _segmented(_model("qwen3", dt, vocab=500), 4)
    p = _params(m, dev)
    prompts = _prompts()
    kw = dict(temperature=0.9, top_k=40, top_p=0.95, seed=11, device=dev)
    ref = tp_generate(m, p, prompts, 6, 1, **kw)
    res = {}
    for tp in (2, 4):
        rolls = tp_generate(m, p, prompts, 6, tp, **kw)
        same_tokens = all(np.array_equal(a.tokens, b.tokens) for a, b in zip(rolls, ref))
        lp1 = tp_score(m, p, rolls, 1, device=dev)
        lpn = tp_score(m, p, rolls, tp, device=dev)
        res[tp] = (same_tokens, OP.rollouts_equal([r.logprobs for r in rolls], lp1),
                   OP.rollouts_equal([r.logprobs for r in rolls], lpn))
    whole = OP.rollouts_equal([r.logprobs for r in ref], OP.PolicyModel(m, device=dev).score(p, ref))
    _row(f"ROW onpolicy tp sampler {dt} {dev}: (same tokens as TP 1, == trainer TP 1, == trainer same TP) {res}; "
         f"TP 1 sampler == whole trainer program {whole}; {sum(len(r.tokens) for r in ref)} tokens per TP")
    assert res == {2: (True, True, True), 4: (True, True, True)}
    if dt == "f32":
        assert whole


def test_tp_sampler_in_processes_with_a_real_all_gather():
    from truestar.onpolicy.tp import tp_generate, tp_score
    m = _segmented(_model("qwen3", "f32", vocab=300, dim=64), 4)
    p = _params(m, "cpu")
    prompts = _prompts(n=2, vocab=300)
    kw = dict(temperature=1.0, top_p=0.9, seed=4, row_ids=[7, 3])
    inline = tp_generate(m, p, prompts, 4, 2, **kw)
    proc = tp_generate(m, p, prompts, 4, 2, ranks="process", **kw)
    assert all(np.array_equal(a.tokens, b.tokens) for a, b in zip(proc, inline))
    assert OP.rollouts_equal([r.logprobs for r in proc], [r.logprobs for r in inline])
    assert OP.rollouts_equal([r.logprobs for r in proc], tp_score(m, p, proc, 1))


def test_tp_sampler_without_the_segment_tree_is_not_bitwise():
    """Control: TP 2 sampling of a model whose row projections are halves (what a plain model's TP does),
    scored by the plain trainer: the logprobs differ."""
    from truestar.onpolicy.tp import tp_generate
    plain = _model("qwen3", "f32", vocab=500)
    halves = _segmented(plain, 2)
    p = _params(plain, "cpu")
    rolls = tp_generate(halves, p, _prompts(), 6, 2, temperature=1.0, seed=2)
    lp = OP.PolicyModel(plain).score(p, rolls)
    nd = sum(int((a != b).sum()) for a, b in zip([r.logprobs for r in rolls], lp))
    _row(f"ROW onpolicy tp sampler control plain vs halves: {nd} of {sum(len(r.tokens) for r in rolls)} differ")
    assert nd > 0


def test_tp_sampler_refuses_bad_arguments():
    from truestar.onpolicy.tp import tp_generate
    m = _segmented(_model("qwen3", "f32", vocab=300, dim=64), 4)
    p = _params(m, "cpu")
    with pytest.raises(ValueError, match="TS023"):
        tp_generate(m, p, _prompts(n=2, vocab=300), 2, 2, row_ids=[1])
    with pytest.raises(ValueError, match="TS023"):
        tp_generate(m, p, _prompts(n=2, vocab=300), 2, 2, ranks="threads")
    with pytest.raises(ValueError, match="TS023"):
        tp_generate(m, p, _prompts(n=2, vocab=300), 2, 2, ranks="process", backend="mpi")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPUs")
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_tp_sampler_on_two_gpus_over_nccl(dt):
    """Rank r on cuda:r, segment results all gathered over NCCL: the rollouts equal the trainer at TP 1
    on one GPU bitwise."""
    from truestar.onpolicy.tp import tp_generate, tp_score
    m = _segmented(_model("qwen3", dt, vocab=500), 4)
    p = _params(m, "cpu")
    prompts = _prompts(n=4)
    rolls = tp_generate(m, p, prompts, 8, 2, device="cuda", ranks="process", backend="nccl", temperature=1.0,
                        top_p=0.95, seed=5)
    lp = tp_score(m, _to(p, "cuda"), rolls, 1, device="cuda")
    ok = OP.rollouts_equal([r.logprobs for r in rolls], lp)
    _row(f"ROW onpolicy tp sampler nccl tp2 {dt}: {sum(len(r.tokens) for r in rolls)} tokens, == trainer TP 1 {ok}")
    assert ok


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_fused_tree_kernel_matches_the_ops(n, dt):
    from truestar.onpolicy.tp import tree_residual
    g = torch.Generator(device="cuda").manual_seed(n)
    parts = [torch.randn(3, 17, 129, device="cuda", generator=g).to(dt) * 10 ** i for i in range(n)]
    x = torch.randn(3, 17, 129, device="cuda", generator=g).to(dt)
    a = tree_residual(parts, x, fused=True)
    b = tree_residual(parts, x, fused=False)
    assert not bool(_bits_differ(a, b).any())
    # planted: another order of the tree changes the bits (the kernel's order is what is tested)
    if n == 4:
        c = x + ((parts[0] + parts[2]) + (parts[1] + parts[3]))
        assert not torch.equal(a, c)


def test_demo_script_runs_bitwise_steps():
    import os
    import subprocess
    import sys
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "rl_bitwise_demo.py"), "--device", "cpu",
                        "--dtype", "bf16", "--size", "tiny", "--steps", "2", "--batch", "3", "--prompt", "12",
                        "--gen", "6", "--chunk", "5", "--moe"], capture_output=True, text=True, env=env, timeout=1500)
    assert r.returncode == 0, r.stderr[-3000:]
    lines = [x for x in r.stdout.splitlines() if "bitwise" in x and "invariant" in x]
    assert len(lines) == 2 and all("bitwise: True" in x for x in lines), r.stdout
    for x in r.stdout.splitlines():
        if "overhead" in x or "delta sync total" in x or "end to end" in x:
            _row("ROW onpolicy demo cpu tiny moe bf16: " + x.strip())


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_a_one_ulp_difference_is_refused(dt):
    """The bitwise checks compare bits: one ulp in one logit, or in one float64 logprob, is a difference
    (planted; no bar can absorb it)."""
    x = torch.randn(5, 33, generator=torch.Generator().manual_seed(0)).to(dt)
    y = x.clone()
    y.view(_INT[dt])[2, 7] += 1
    assert torch.equal(_bits_differ(x, x), torch.zeros(5, dtype=torch.bool))
    assert _bits_differ(x, y).tolist() == [False, False, True, False, False]
    lp = np.random.default_rng(1).standard_normal(9)
    lq = lp.copy()
    lq.view(np.int64)[4] += 1
    assert OP.rollouts_equal([lp], [lp.copy()]) and not OP.rollouts_equal([lp], [lq])


def _windowed(dt, window):
    raw = dict(model_type="mistral", vocab_size=V, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=512,
               rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False, sliding_window=window)
    return build_model(decoder_config(raw), dt)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("seed", [5, 6, 7, 11, 23])
@pytest.mark.parametrize("dt", ["f32", "bf16"])
@pytest.mark.parametrize("window", [0, 5, 16])
def test_sliding_window_trainer_equals_sampler(window, dt, seed, dev):
    """Reviewer probe a review finding (114abbda): with a sliding window the kernel anchored at the
    program's first attendable key, which depends on the query tile, so the trainer (64 row tiles) and the
    sampler (one row decodes) grouped keys differently (262 of 393 tokens differ at 9acc0eae, fp32, G14).
    Now the anchor is the sequence's first real key (the anchor query row), never the window start. Residual
    a review finding (fde6561c): window 5, bf16, seed 23 differed on 1 of 472 tokens because a tensor
    core dot accumulating into the running sum changed a row's bits on blocks masked for it; each block's
    products now start from zero and enter the sum by one IEEE fused multiply add."""
    m = _windowed(dt, window)
    p = _params(m, dev)
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(40, 100, (6,), generator=g).tolist()
    rows = [torch.randint(0, V, (k,), generator=g) for k in lens]
    plen = [k // 3 for k in lens]
    pm = OP.PolicyModel(m, device=dev)
    ref = [pm.train_logits(p, [r])[0] for r in rows]
    got_train = pm.train_logits(p, rows)
    got_samp, _ = pm.sampler_logits(p, rows, plen)
    got_chunk, _ = pm.sampler_logits(p, rows, plen, chunk=7)
    nd = {k: sum(int(_bits_differ(a, b).sum()) for a, b in zip(ref, got)) for k, got in
          (("train B6", got_train), ("sampler", got_samp), ("sampler chunk 7", got_chunk))}
    _row(f"ROW onpolicy window {window} {dt} seed {seed} {dev}: tokens differing {nd} of {sum(lens)}")
    assert all(v == 0 for v in nd.values()), nd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA: the layout Triton picks for the block row sum")
@pytest.mark.parametrize("dt", ["f32", "bf16"])
@pytest.mark.parametrize("shape", [(92, 91, 5), (200, 199, 48)])
def test_policy_attention_bits_do_not_follow_the_mask_layout(dt, shape):
    """Residual (window 5, bf16, seed 23, 1 of 472 sampler tokens): the trainer's and the step's
    attention kernels differ only in how they index the mask ([T + 1, S] against [B, 1, T + 1, S]), yet with equal
    q, k, v and mask one output element differed (reports/rl03/pc_tap4.log). Their TTGIR on the 5070 Ti gave the
    key block row sum tl.sum(p) different layouts (sizePerThread [1, 8] against [1, 1], following the mask load's
    divisibility), so the sum's tree followed the program. The policy invariant row sum is now the order free fixed
    point sum _ts_psum. Guard: the same operands through a 2D and a 4D bool mask at several addresses and row
    strides (shape: queries, keys, window). On its own this did NOT reproduce the layout switch on the 5070 Ti
    (0 rows before the fix too: the programs' masks are bfloat16 buffers placed by the memory plan); the fail
    before / pass after proof is test_sliding_window_trainer_equals_sampler[5-bf16-23-cuda] and the review's
    probe (reports/rl03/pc_fix.log)."""
    from truestar.compiler import CompiledExecutor
    from truestar.frontend.function import NativeFunction
    from truestar.frontend.types import Tensor
    from truestar.models.decoder import ScoreAttention
    tdt = {"f32": torch.float32, "bf16": torch.bfloat16}[dt]
    ex = CompiledExecutor("cuda", {"f32": "float32", "bf16": "bfloat16"}[dt], policy_invariant=True)
    core = ScoreAttention(4, 2, 32 ** -0.5, 0.0, "f32")
    Q, S, W = shape
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 4, Q, 32, generator=g).to(tdt).cuda()
    k = torch.randn(1, 2, S, 32, generator=g).to(tdt).cuda()
    v = torch.randn(1, 2, S, 32, generator=g).to(tdt).cuda()
    i = torch.arange(S)
    keep = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - W)
    keep = torch.cat([torch.ones(1, S, dtype=torch.bool), keep], 0).cuda()

    def f2(q: Tensor["B", 4, "Q", 32, dt], k: Tensor["B", 2, "S", 32, dt], v: Tensor["B", 2, "S", 32, dt],
           keep: Tensor["Q", "S", "bool"]):
        return core(q, k, v, keep)

    def f4(q: Tensor["B", 4, "Q", 32, dt], k: Tensor["B", 2, "S", 32, dt], v: Tensor["B", 2, "S", 32, dt],
           keep: Tensor["B", 1, "Q", "S", "bool"]):
        return core(q, k, v, keep)
    a2 = NativeFunction(f2, executor=ex, eager=False)
    a4 = NativeFunction(f4, executor=ex, eager=False)

    def at(t, off, width=None):
        # t stored off elements into a fresh buffer, its last axis padded to width
        w = width or t.shape[-1]
        buf = torch.zeros(off + t[..., :1].numel() * w, dtype=t.dtype, device=t.device)
        view = buf[off:].view(*t.shape[:-1], w)[..., :t.shape[-1]]
        view.copy_(t)
        return view
    base = a2(q, k, v, keep).cpu()
    out = {}
    w16 = -(-S // 16) * 16
    for off in (0, 1, 3, 8):
        out[f"2D +{off}"] = int(_bits_differ(a2(q, k, v, at(keep, off)).cpu(), base).sum())
        out[f"2D +{off} stride {w16}"] = int(_bits_differ(a2(q, k, v, at(keep, off, w16)).cpu(), base).sum())
        out[f"4D +{off}"] = int(_bits_differ(a4(q, k, v, at(keep[None, None], off)).cpu(), base).sum())
        out[f"4D +{off} qkv +1"] = int(_bits_differ(a4(at(q, 1), at(k, 1), at(v, 1), at(keep[None, None], off)).cpu(),
                                                    base).sum())
    _row(f"ROW onpolicy attention bits by mask layout {dt} {shape}: rows differing {out} of {4 * Q}")
    assert all(n == 0 for n in out.values()), out


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_window_mask_is_exact_at_long_positions(dt, dev):
    """A sliding window mask built the way DecoderLM builds it (slot positions, rws - w, the anchor row) on a
    policy invariant executor, at positions up to 4100: bfloat16 holds integers exactly only up to 256 (spacing
    32 near 4096), so a position or rws - w kept in bfloat16 would move the window edge. Compared with the
    same mask built by torch in int64. Guard, not a fix: it passed before any change (PC 5070 Ti and OVH,
    12-01). Reading the launch dtypes in order, the positions and rws - w are float32 buffers (exact to 2**24)
    and only the boolean masks are bfloat16 (0 and 1, exact); the rl03 note that called them bfloat16 positions
    misread a dtype list."""
    from truestar import ops as O
    from truestar.compiler import CompiledExecutor
    from truestar.frontend.function import NativeFunction
    from truestar.frontend.types import Tensor
    ex = CompiledExecutor(dev, {"f32": "float32", "bf16": "bfloat16"}[dt], policy_invariant=True)
    W = 5

    def mask(x: Tensor["T", 4, dt], pos: Tensor["T", "i64"], valid: Tensor[1, "S", "bool"]):
        T = pos.shape[0]
        S = valid.shape[1]
        rws = O.reshape(pos, [T, 1])
        cols = O.reshape(O.arange(S), [1, S])
        causal = cols <= rws
        keep = O.where(causal, cols > rws - W, causal)
        keep = O.where(keep, O.reshape(valid, [1, S]), keep)
        return O.cat([cols >= 0, keep], dim=0), x * 1.0
    f = NativeFunction(mask, executor=ex, eager=False)
    S = 4100
    pos = torch.arange(S - 40, S)
    valid = torch.ones(1, S, dtype=torch.bool)
    x = torch.zeros(40, 4, dtype={"f32": torch.float32, "bf16": torch.bfloat16}[dt])
    got = f(x.to(dev), pos.to(dev), valid.to(dev))[0].cpu().bool()
    c = torch.arange(S)[None, :]
    r = pos[:, None]
    want = torch.cat([torch.ones(1, S, dtype=torch.bool), (c <= r) & (c > r - W)], 0)
    bad = int((got != want).sum())
    _row(f"ROW onpolicy window mask at positions {S - 40} to {S - 1} {dt} {dev}: {bad} of {want.numel()} entries wrong")
    assert bad == 0


@pytest.mark.parametrize("dev", DEVICES)
def test_a_float64_island_row_sum_runs_under_policy_invariant(dev):
    """a policy invariant executor makes row reduction sums order free, but the order free sum
    is a float32 algorithm. A float32 program with a float64 island (row sum and softmax in float64) must keep
    its float64 sums: forced through osum its own float64 first call check refused it (relative error 4.6e-08
    against a bar of 2.1e-09, ProgramMismatchError)."""
    from torch import nn

    from truestar import ir
    from truestar.compiler import CompiledExecutor

    class F64Island(nn.Module):
        def forward(self, x):
            d = x.double()
            return x * (d * d).sum(-1, keepdim=True).float() + torch.softmax(d, -1).float()

    m = F64Island()
    x = torch.randn(6, 300, generator=torch.Generator().manual_seed(0))
    fn = CompiledExecutor(dev, "float32", policy_invariant=True).prepare(ir.import_module(m, (x,)))
    got = fn([x.to(dev)])
    got = got[0] if isinstance(got, (list, tuple)) else got
    want = m(x)
    err = float((got.cpu().double() - want.double()).abs().max() / want.abs().max())
    _row(f"ROW onpolicy float64 island under policy_invariant {dev}: relative error {err:.3e}")
    assert err < 1e-5
