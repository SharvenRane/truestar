"""Exact RL rollout pool (ROADMAP 06-02, NVIDIA phase): `truestar serve --rollout` servers sample, a trainer
recomputes, and every sampled logprob equals the trainer's recomputation bit for bit (docs/ONPOLICY.md,
Rollout servers).

Covers the weight sync wire form and its refusals (a delta made from other weights is refused before
anything is written), gathering tensor parallel shards and expert parallel ranks into the one tree a
sampler runs (replicas checked bitwise, TS1834), rollout servers over HTTP (full sync, delta sync, policy
versions, masks and routes returned, a server that missed a sync refused with TS1831), a pool of two
servers giving the same bits as one, and the CLI server plus the end to end script on a tiny checkpoint.
"""

import json
import os
import re
import subprocess
import sys
import threading

import numpy as np
import pytest
import torch

from truestar import onpolicy as OP
from truestar.models import build_model, decoder_config
from truestar.serve.rollout import RolloutService, serve_rollouts

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
V = 300


def _model(fam="qwen3", dt="f32", vocab=V, dim=64, depth=2, heads=4, kv=2):
    raw = dict(model_type=fam, vocab_size=vocab, hidden_size=dim, intermediate_size=2 * dim, num_hidden_layers=depth,
               num_attention_heads=heads, num_key_value_heads=kv, head_dim=dim // heads, max_position_embeddings=256,
               rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False)
    if fam == "qwen3_moe":
        raw.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=dim // 2, norm_topk_prob=True)
    return build_model(decoder_config(raw), dt)


def _clone(p):
    return {k: _clone(v) for k, v in p.items()} if isinstance(p, dict) else p.detach().clone()


def _nudge(p, seed, frac=0.05):
    """A copy of p with a fraction of the float words changed (what an optimizer step does to bf16 weights)."""
    g = torch.Generator().manual_seed(seed)

    def f(t, k):
        t = t.detach().clone()
        if t.is_floating_point() and k != "inv":
            hit = torch.rand(t.shape, generator=g) < frac
            t[hit] = t[hit] + 0.01 * torch.randn(int(hit.sum()), generator=g).to(t.dtype)
        return t

    def walk(x):
        return {k: walk(v) if isinstance(v, dict) else f(v, k) for k, v in x.items()}
    return walk(p)


# ---------------------------------------------------------------------------- the weight sync

@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_wire_round_trip_applies_bitwise(dt):
    m = _model(dt=dt)
    p0 = m.init(1)
    p1 = _nudge(p0, 1)
    p2 = _nudge(p1, 2)
    sampler = _clone(p0)
    sender = OP.DeltaSender(p0)
    for new in (p1, p2):
        d = OP.unpack_delta(OP.pack_delta(sender.encode(new, OP.PolicyVersion(1, OP.param_digest(new)))))
        OP.apply_delta(sampler, d)
        assert OP.param_digest(sampler) == OP.param_digest(new)
        assert d.version.digest == d.digest and d.nbytes < d.full
    f = OP.unpack_delta(OP.pack_delta(OP.full_delta(p0)))
    OP.apply_delta(sampler, f)
    assert OP.param_digest(sampler) == OP.param_digest(p0) and f.base is None


def test_json_arrays_keep_float64_bits():
    from truestar.onpolicy.wire import from_json, to_json
    a = np.array([-0.0, 1e-310, np.nextafter(1.0, 2.0), -np.inf, -3.25], dtype=np.float64)
    nan = np.frombuffer(np.uint64(0x7FF8000000000123).tobytes(), dtype=np.float64)
    a = np.concatenate([a, nan])
    b = json.loads(json.dumps(to_json(a)))
    assert from_json(b).tobytes() == a.tobytes()
    r = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
    assert np.array_equal(from_json(to_json(r)), r) and from_json(None) is None


def test_a_delta_from_other_weights_is_refused_before_writing():
    """Fail before: a delta applied to weights it was not made from was written, then refused by the digest,
    leaving the sampler with a mix of two policies. Now the base digest refuses it with nothing written."""
    m = _model(dt="bf16")
    p0 = m.init(1)
    p1 = _nudge(p0, 1)
    p2 = _nudge(p1, 2)
    sender = OP.DeltaSender(p0)
    sender.encode(p1)                     # the sampler misses this one
    d2 = sender.encode(p2)
    sampler = _clone(p0)
    before = OP.param_digest(sampler)
    with pytest.raises(OP.PolicyError) as e:
        OP.apply_delta(sampler, d2)
    assert e.value.code == "TS1832" and "nothing was written" in str(e.value)
    assert OP.param_digest(sampler) == before


def test_malformed_sync_messages_are_refused():
    m = _model()
    p = m.init(0)
    data = OP.pack_delta(OP.full_delta(p))
    for bad in (b"nope" + data[4:], data[:40], data[:-8]):
        with pytest.raises(OP.PolicyError) as e:
            OP.apply_delta(_clone(p), OP.unpack_delta(bad))
        assert e.value.code == "TS1832"
    # leaves of another model: refused before any write
    other = _model(dim=32).init(0)
    keep = _clone(other)
    with pytest.raises(OP.PolicyError) as e:
        OP.apply_delta(other, OP.full_delta(p))
    assert e.value.code == "TS1832" and OP.param_digest(other) == OP.param_digest(keep)


# ---------------------------------------------------------------------------- gathered weights

@pytest.mark.parametrize("tp", [2, 4])
def test_tp_shards_gather_to_the_tree_bitwise(tp):
    from truestar.onpolicy.tp import TPPolicy
    m = _model(dt="bf16")
    m = m.__class__(**{**{f: getattr(m, f) for f in m.__dataclass_fields__}, "row_segments": 4})
    p = m.init(5)
    pol = TPPolicy(m, tp)
    shards = [pol.shard(p, r) for r in range(tp)]
    g = OP.gather_tp(pol, shards)
    assert OP.param_digest(g) == OP.param_digest(p)
    # a replica that drifted on one rank is refused, never picked
    shards[tp - 1]["layers"][1][1]["ln"] = {k: v.clone() for k, v in shards[tp - 1]["layers"][1][1]["ln"].items()}
    w = shards[tp - 1]["layers"][1][1]["ln"]["w"]
    w.view(torch.int16)[0] ^= 1
    with pytest.raises(OP.GatherError) as e:
        OP.gather_tp(pol, shards)
    assert e.value.code == "TS1834"
    with pytest.raises(OP.GatherError):
        OP.gather_tp(pol, shards[:1])


def test_tp4_replicated_key_heads_must_agree():
    """heads 4, kv heads 2 at TP 4: ranks 0 and 1 both hold key head 0; a difference between them is refused."""
    from truestar.onpolicy.tp import TPPolicy
    m = _model(dt="f32")
    m = m.__class__(**{**{f: getattr(m, f) for f in m.__dataclass_fields__}, "row_segments": 4})
    p = m.init(6)
    pol = TPPolicy(m, 4)
    shards = [pol.shard(p, r) for r in range(4)]
    assert OP.param_digest(OP.gather_tp(pol, shards)) == OP.param_digest(p)
    k = shards[1]["layers"][0][0]["a"]["k_proj"]["w"].clone()
    k.view(torch.int32)[0, 0] ^= 1
    shards[1]["layers"][0][0]["a"]["k_proj"]["w"] = k
    with pytest.raises(OP.GatherError, match="TS1834"):
        OP.gather_tp(pol, shards)


@pytest.mark.parametrize("ep", [2, 4])
def test_expert_parallel_ranks_gather_to_the_tree_bitwise(ep):
    m = _model("qwen3_moe", "bf16")
    p = m.init(7)
    ranks = [OP.shard_experts(p, ep, r) for r in range(ep)]
    held = sorted(ranks[0]["l0"]["mlp"]["experts"])
    assert len(held) == 4 // ep
    assert OP.param_digest(OP.gather_experts(ranks)) == OP.param_digest(p)
    # an expert no rank holds
    short = [dict(t) for t in ranks]
    short[-1] = OP.shard_experts(p, ep, ep - 1)
    del short[-1]["l1"]["mlp"]["experts"][max(short[-1]["l1"]["mlp"]["experts"], key=int)]
    with pytest.raises(OP.GatherError, match="TS1834"):
        OP.gather_experts(short, experts={"l0.mlp.experts": 4, "l1.mlp.experts": 4})
    # a router replica that differs
    bad = [OP.shard_experts(p, ep, r) for r in range(ep)]
    gate = bad[0]["l1"]["mlp"]["gate"]["w"].clone()
    gate.view(torch.int16)[0, 0] ^= 1
    bad[0]["l1"]["mlp"]["gate"] = {**bad[0]["l1"]["mlp"]["gate"], "w": gate}
    with pytest.raises(OP.GatherError, match="TS1834"):
        OP.gather_experts(bad)


# ---------------------------------------------------------------------------- rollout servers

class _Servers:
    def __init__(self, model, params, n, synced=False):
        self.svcs = [RolloutService(model, _clone(params), synced=synced, name="tiny") for _ in range(n)]
        self.srvs = [serve_rollouts(s, "127.0.0.1", 0) for s in self.svcs]
        self.threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in self.srvs]
        for t in self.threads:
            t.start()
        self.urls = [f"http://127.0.0.1:{s.server_address[1]}" for s in self.srvs]

    def close(self):
        for s in self.srvs:
            s.shutdown()
            s.server_close()


def _prompts(n, seed=3, vocab=V):
    g = np.random.default_rng(seed)
    return [g.integers(0, vocab, size=int(g.integers(4, 15))).astype(np.int64) for _ in range(n)]


def test_rollout_servers_equal_the_trainer_bitwise_across_a_delta_sync():
    m = _model(dt="bf16")
    start = m.init(11)                            # what the servers hold before the trainer's first sync
    p0 = m.init(12)
    srv = _Servers(m, start, 2)
    try:
        pool = OP.RolloutPool(srv.urls)
        with pytest.raises(OP.PolicyError) as e:      # no policy before the first sync
            pool.rollouts(_prompts(2), 3)
        assert e.value.code == "TS1832"
        clock = OP.PolicyClock(p0)
        pool.sync(OP.full_delta(p0, clock.current))
        pm = OP.PolicyModel(m)
        prompts = _prompts(6)
        nd = tot = 0
        sender = OP.DeltaSender(p0)
        p = p0
        for step in range(2):
            rolls = pool.rollouts(prompts, 7, temperature=1.0, top_k=40, top_p=0.9, seed=step, chunk=4)
            assert all(r.version == clock.current for r in rolls) and all(r.masks is not None for r in rolls)
            lps = pm.score(p, rolls, clock=clock)
            nd += sum(int((a.view(np.int64) != b.view(np.int64)).sum()) for a, b in zip(lps, [r.logprobs for r in rolls]))
            tot += sum(len(x) for x in lps)
            p = _nudge(p, 20 + step)
            d = sender.encode(p, clock.advance(p))
            res = pool.sync(d)
            assert all(x["step"] == step + 1 and x["digest"] == d.digest for x in res)
            assert d.nbytes < d.full
        print(f"ROW rlpool cpu bf16 servers 2: {nd} of {tot} tokens differ, trainer vs rollout server")
        assert nd == 0 and tot == 2 * 6 * 7
    finally:
        srv.close()


def test_a_pool_of_two_servers_gives_one_servers_bits():
    m = _model(dt="f32")
    p = m.init(13)
    two, one = _Servers(m, p, 2, synced=True), _Servers(m, p, 1, synced=True)
    try:
        a, b = OP.RolloutPool(two.urls), OP.RolloutPool(one.urls)
        assert a.adopt()["digest"] == b.adopt()["digest"] == OP.param_digest(p)
        prompts = _prompts(5, seed=9)
        ra = a.rollouts(prompts, 6, temperature=0.9, top_k=20, seed=4)
        rb = b.rollouts(prompts, 6, temperature=0.9, top_k=20, seed=4)
        for x, y in zip(ra, rb):
            assert np.array_equal(x.tokens, y.tokens) and x.logprobs.tobytes() == y.logprobs.tobytes()
            assert x.masks.tobytes() == y.masks.tobytes()
        # in process sampling of the whole batch gives the same bits too
        loc = OP.PolicyModel(m).generate(p, prompts, 6, temperature=0.9, top_k=20, seed=4)
        assert all(np.array_equal(x.tokens, y.tokens) and x.logprobs.tobytes() == y.logprobs.tobytes()
                   for x, y in zip(ra, loc))
    finally:
        two.close()
        one.close()


def test_a_server_that_missed_a_sync_is_refused():
    m = _model(dt="bf16")
    p0 = m.init(14)
    srv = _Servers(m, p0, 2, synced=True)
    try:
        pool = OP.RolloutPool(srv.urls)
        pool.adopt()
        sender = OP.DeltaSender(p0)
        p1 = _nudge(p0, 31)
        d1 = sender.encode(p1, OP.PolicyVersion(1, OP.param_digest(p1)))
        pool.clients[0].sync(d1)                    # server 1 misses it
        pool.digest = d1.digest
        with pytest.raises(OP.PolicyError) as e:
            pool.rollouts(_prompts(4), 2)
        assert e.value.code == "TS1831"
        p2 = _nudge(p1, 32)
        d2 = sender.encode(p2, OP.PolicyVersion(2, OP.param_digest(p2)))
        before = pool.clients[1].policy()
        with pytest.raises(OP.PolicyError) as e:      # a delta made from weights server 1 never had
            pool.clients[1].sync(d2)
        assert e.value.code == "TS1832"
        assert pool.clients[1].policy()["digest"] == before["digest"]
        pool.clients[1].sync(OP.full_delta(p2, d2.version))   # the resync
        pool.clients[0].sync(d2)
        pool.digest = d2.digest
        assert len(pool.rollouts(_prompts(4), 2)) == 4
    finally:
        srv.close()


def test_routes_come_back_from_the_server_and_replay():
    m = _model("qwen3_moe", "f32")
    p = m.init(15)
    srv = _Servers(m, p, 1, synced=True)
    try:
        pool = OP.RolloutPool(srv.urls)
        pool.adopt()
        rolls = pool.rollouts(_prompts(3), 5, temperature=1.0, seed=2)
        assert all(r.routes is not None and r.routes.shape[0] == 2 and r.routes.shape[2] == 2 for r in rolls)
        lps = OP.PolicyModel(m).score(p, rolls)
        assert OP.rollouts_equal([r.logprobs for r in rolls], lps)
    finally:
        srv.close()


def test_unknown_rollout_fields_are_refused():
    m = _model()
    srv = _Servers(m, m.init(0), 1, synced=True)
    try:
        c = OP.RolloutClient(srv.urls[0] + "/v1")
        with pytest.raises(OP.RolloutError) as e:
            c._call("/v1/rollouts", json.dumps({"prompts": [[1, 2]], "steps": 2, "n": 4}).encode())
        assert e.value.code == "TS1404"
        with pytest.raises(OP.RolloutError):
            c._call("/v1/rollouts", json.dumps({"prompts": [[V + 5]], "steps": 2}).encode())
    finally:
        srv.close()


# ---------------------------------------------------------------------------- the CLI and the script

def _tiny_folder(tmp_path, tied=True):
    from truestar.interop.safetensors import save_file
    D, I, H, KV, HD = 32, 64, 4, 2, 8
    cfg = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I, "num_hidden_layers": 2,
           "num_attention_heads": H, "num_key_value_heads": KV, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
           "hidden_act": "silu", "tie_word_embeddings": tied, "max_position_embeddings": 128, "torch_dtype": "bfloat16"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    g = torch.Generator().manual_seed(0)

    def rnd(*s):
        return (torch.randn(*s, generator=g) * 0.2).to(torch.bfloat16)
    w = {"model.embed_tokens.weight": rnd(V, D), "model.norm.weight": 1 + rnd(D)}
    for i in range(2):
        a, mm = f"model.layers.{i}.self_attn.", f"model.layers.{i}.mlp."
        w.update({f"model.layers.{i}.input_layernorm.weight": 1 + rnd(D),
                  f"model.layers.{i}.post_attention_layernorm.weight": 1 + rnd(D),
                  a + "q_proj.weight": rnd(H * HD, D), a + "k_proj.weight": rnd(KV * HD, D),
                  a + "v_proj.weight": rnd(KV * HD, D), a + "o_proj.weight": rnd(D, H * HD),
                  mm + "gate_proj.weight": rnd(I, D), mm + "up_proj.weight": rnd(I, D), mm + "down_proj.weight": rnd(D, I)})
    if not tied:
        w["lm_head.weight"] = rnd(V, D)
    save_file(w, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def test_truestar_serve_rollout_cli_matches_the_trainer(tmp_path):
    from truestar.models.loader import from_pretrained
    folder = _tiny_folder(tmp_path)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), PYTHONUNBUFFERED="1")
    p = subprocess.Popen([sys.executable, "-m", "truestar", "serve", "--rollout", "--model", folder, "--dtype", "bf16",
                          "--device", "cpu", "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=env)
    try:
        line = p.stdout.readline()
        mt = re.search(r"(http://[0-9.]+:\d+)/v1 policy step 0 digest ([0-9a-f]{32})", line)
        assert mt, (line, p.stderr.read() if p.poll() is not None else "")
        lm = from_pretrained(folder, dtype="bf16")
        assert mt.group(2) == OP.param_digest(lm.params)        # the server holds the folder's weights, step 0
        pool = OP.RolloutPool([mt.group(1)])
        pool.adopt()
        rolls = pool.rollouts(_prompts(3), 5, temperature=1.0, top_p=0.9, seed=6)
        lps = OP.PolicyModel(lm.model).score(lm.params, rolls, clock=OP.PolicyClock(lm.params))
        assert OP.rollouts_equal([r.logprobs for r in rolls], lps)
    finally:
        p.terminate()
        p.wait(30)


def _e2e(tmp_path, folder, device, dtype, tag, steps=1, extra=()):
    out = tmp_path / f"e2e_{dtype}.json"
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "rl_pool_e2e.py"), "--model", folder,
                        "--device", device, "--dtype", dtype, "--servers", "2", "--steps", str(steps),
                        "--json", str(out), "--log-dir", str(tmp_path), *extra],
                       capture_output=True, text=True, env=env, timeout=3000)
    for line in r.stdout.splitlines():
        if line.startswith(("STEP", "RESULT", "  update", "full sync")):
            print(f"ROW rlpool e2e {tag}: " + line.strip())
    if r.returncode != 0:
        logs = "".join(f"\n--- {f.name}\n" + f.read_text()[-4000:] for f in sorted(tmp_path.glob("server*.log")))
        raise AssertionError(r.stdout[-3000:] + r.stderr[-1500:] + logs)
    res = json.loads(out.read_text())
    assert res["bitwise"] and res["refused_before_sync"] and len(res["steps"]) == steps + 1
    assert all(s["differ"] == 0 and s["ratio_min"] == 1.0 == s["ratio_max"] and s["k3_kl"] == 0.0 for s in res["steps"])
    assert all(s["delta_bytes"] < s["delta_full"] for s in res["steps"][:-1])
    assert [s["policy_step"] for s in res["steps"]] == list(range(steps + 1))
    return res


def test_end_to_end_script_on_a_tiny_checkpoint(tmp_path):
    _e2e(tmp_path, _tiny_folder(tmp_path), "cpu", "bf16", "cpu tiny bf16",
         extra=("--prompts", "2", "--group", "2", "--gen", "4"))


CUDA = torch.cuda.is_available()
REAL = os.environ.get("TRUESTAR_RLPOOL_MODEL")   # a Hugging Face folder or Hub id, e.g. HuggingFaceTB/SmolLM2-135M


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
def test_rollout_servers_on_cuda_equal_the_trainer(tmp_path):
    _e2e(tmp_path, _tiny_folder(tmp_path), "cuda", "bf16", "cuda tiny bf16",
         extra=("--prompts", "2", "--group", "4", "--gen", "8"))


@pytest.mark.skipif(not (CUDA and REAL), reason="needs a CUDA device and TRUESTAR_RLPOOL_MODEL")
@pytest.mark.parametrize("dt", ["bf16", "f32"])
def test_real_model_rl_steps_on_cuda_are_bitwise(tmp_path, dt):
    """The proof row: a real checkpoint, two `truestar serve --rollout` processes, GRPO style updates, delta
    syncs, and the trainer's recomputation equal to every sampled logprob bit for bit, on the GPU."""
    res = _e2e(tmp_path, REAL, "cuda", dt, f"cuda {os.path.basename(REAL.rstrip('/'))} {dt}", steps=2,
               extra=("--prompts", "2", "--group", "4", "--gen", "16"))
    print(f"ROW rlpool e2e json {dt}: " + json.dumps(res))


def test_tp_end_to_end_script_on_a_tiny_checkpoint(tmp_path):
    """scripts/rl_tp_e2e.py on the CPU (gloo ranks): sampler at TP 2, trainer at TP 1, one GRPO update."""
    (tmp_path / "m").mkdir()
    folder = _tiny_folder(tmp_path / "m", tied=False)
    out = tmp_path / "tp.json"
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), PYTHONUNBUFFERED="1")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "rl_tp_e2e.py"), "--model", folder,
                        "--device", "cpu", "--dtype", "f32", "--tp", "2", "--steps", "1", "--prompts", "2",
                        "--group", "2", "--gen", "4", "--json", str(out)], capture_output=True, text=True, env=env,
                       timeout=1200)
    for ln in r.stdout.splitlines():
        if ln.startswith(("STEP", "RESULT")):
            print("ROW rlpool tp e2e cpu f32:", ln)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads(out.read_text())
    assert res["bitwise"] and len(res["steps"]) == 2
    assert all(s["differ"] == 0 and s["ratio_min"] == s["ratio_max"] == 1.0 for s in res["steps"])
    assert [s["policy_step"] for s in res["steps"]] == [0, 1]
