"""Tensor parallel trainer forward with the same bits as one device (TP 1, 2 and 4).

The model is built with ``row_segments=S`` (S = 4): every row parallel projection (o_proj, the dense
down_proj) is a ``models.TreeLinear``, ``(s0 + s1) + (s2 + s3)`` over four fixed contiguous segments
of its input features. TP n (n dividing S) gives rank r the contiguous query heads, MLP features
and therefore segments ``r S / n`` to ``(r + 1) S / n - 1``; the rank's programs compute the subtree
of its segments (a ``TreeLinear`` with ``S / n`` segments, or one plain contraction at n = S). The
ranks all gather the subtree roots and every rank finishes the same tree in rank order fused with
the residual add (``tree_residual``; on CUDA one Triton kernel). Each segment is contracted by its own
program call and returned as its own value, so every TP level adds the same S results in the same
tree: TP 1, 2 and 4 are bitwise equal by construction. In float32 the whole trainer program computes
the same segment values and adds (measured equal); in bfloat16 it fuses them with other rounding. Column parallel projections (q, k, v, gate, up) change no reduction. Key
value heads are replicated when there are fewer of them than ranks.

The rank programs are Truestar native functions on the compiled executor (embedding, attention
half, MLP half, head), compiled once per process. ``tp_train_logits(..., ranks="process")`` runs
every rank in its own process with a real torch.distributed gloo all gather; ``ranks="inline"`` runs
the ranks one after another in this process with the gather as a list (the same arithmetic).

Scope: dense blocks with pre norms, full attention, no biases on the row projections, no final
softcap. ``tp_generate`` samples at TP n through the same rank programs (a fixed right padded buffer
recomputed every step, no KV cache) and ``tp_score`` is the trainer side: equal at TP 1, 2 and 4.
"""

# no "from __future__ import annotations": the rank programs' annotations are evaluated specs

import os
from typing import List, Sequence

import numpy as np
import torch

_KERN = {}


def tree_sum(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pairwise in rank order: ``p0`` / ``p0 + p1`` / ``(p0 + p1) + (p2 + p3)``, in the parts' dtype.

    Args:
        parts: one or more tensors of the same shape, in rank order; odd counts above 1 are not supported.
    """
    parts = list(parts)
    while len(parts) > 1:
        parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
    return parts[0]


def tree_residual(parts: Sequence[torch.Tensor], x: torch.Tensor, fused: bool = True) -> torch.Tensor:
    """``x + tree_sum(parts)``. On CUDA (n = 1, 2 or 4, float32 or bfloat16) one Triton kernel does the
    tree and the residual add with each add rounded to the dtype, as the separate ops round; the
    torch form is the reference (``fused=False`` selects it)."""
    n = len(parts)
    if fused and x.is_cuda and n in (1, 2, 4) and x.dtype in (torch.float32, torch.bfloat16):
        k = _kernel()
        if k is not None:
            ps = [p.contiguous() for p in parts] + [parts[0]] * (4 - n)
            x = x.contiguous()
            out = torch.empty_like(x)
            N = x.numel()
            k[(_cdiv(N, 1024),)](ps[0], ps[1], ps[2], ps[3], x, out, N, NP=n,
                                 BF16=x.dtype == torch.bfloat16, BLOCK=1024, enable_fp_fusion=False)
            return out
    return x + tree_sum(parts)


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _kernel():
    if "k" not in _KERN:
        try:
            from . import _tp_kernel
            _KERN["k"] = _tp_kernel.ts_tp_tree_residual
        except ImportError:
            _KERN["k"] = None
    return _KERN["k"]


class TPPolicy:
    """The rank programs of one ``DecoderLM`` built with ``row_segments`` S at TP ``tp``.

    Args:
        model: the DecoderLM (row_segments 2 or 4, tp dividing it).
        tp: 1, 2 or 4.
        executor: where the rank programs run; default a CompiledExecutor(device, model dtype).
        device: "cpu" (default) or "cuda".
    """

    def __init__(self, model, tp: int, executor=None, device: str = "cpu"):
        from ..compiler import CompiledExecutor
        from .programs import _EXDT
        m = model
        S = m.row_segments
        bad = []
        if S not in (2, 4) or S % tp:
            bad.append(f"row_segments {S} with tp {tp} (tp must divide row_segments 2 or 4)")
        if m.heads % tp or m.hidden % tp:
            bad.append(f"heads {m.heads} and hidden {m.hidden} must divide by tp {tp}")
        if m.moe or m.mla or m.sandwich or m.o_bias or m.mlp_bias or m.qk_norm_full or m.final_softcap or \
                any(m.windows) or m.has_local or m.has_long or m.tie or m.quant:
            bad.append("dense pre norm blocks with full attention, no row biases, an untied head only")
        if bad:
            raise ValueError("[TS023] TPPolicy: " + "; ".join(bad))
        self.model, self.tp, self.S, self.device = m, tp, S, device
        self.executor = executor if executor is not None else CompiledExecutor(device, _EXDT[m.dtype],
                                                                                   policy_invariant=True)
        self.hn = m.heads // tp
        g = m.heads // m.kv_heads
        self.kvn = max(1, self.hn // g)
        self.fn = m.hidden // tp
        self._fns = None

    def _layers(self):
        from ..models.decoder import DecoderAttention, DecoderMLP, DecoderNorm, RopeTable
        from ..nn.layers import Embedding, Linear
        m = self.model
        segs = self.S // self.tp
        attn = DecoderAttention(m.dim, self.hn, self.kvn, m.head_dim, m.rot, m.scale, m.qkv_bias, False, m.qk_norm,
                                m.norm_kind, m.eps, m.attn_softcap, False, m.clip_qkv, m.upcast, m.dtype, segs=segs)
        mlp = DecoderMLP(m.dim, self.fn, m.act, False, m.dtype, segs=segs)
        norm = DecoderNorm(m.dim, m.eps, m.norm_kind, m.upcast, m.dtype)
        rope = RopeTable(m.rot // 2, m.upcast, m.rope_att, "f32")
        emb = Embedding(m.vocab, m.dim, m.embed_std, m.dtype)
        head = Linear(m.dim, m.vocab, False, m.dtype)
        return attn, mlp, norm, rope, emb, head

    def programs(self):
        """The five native functions (embed, attention half, MLP half, one segment contraction, head),
        built on first use. The halves return the input of the row parallel projection; each of the
        rank's segments is contracted by ``tp_seg`` on its own and returned as its own value, so every
        TP level adds the same S segment results in the same host tree."""
        if self._fns is not None:
            return self._fns
        from ..frontend import ops
        from ..frontend.function import NativeFunction
        from ..frontend.types import Tensor
        attn, mlp, norm, rope, emb, head = self._layers()
        m = self.model
        X = Tensor["B", "T", m.dim, m.dtype]
        sc = m.embed_scale

        def tp_embed(p: {"e": emb.spec}, ids: Tensor["B", "T", "i64"]):
            x = emb(p["e"], ids)
            if sc != 0.0:
                x = x * sc
            return x

        def tp_attn(p: {"ln": norm.spec, "a": attn.spec, "rope": rope.spec}, x: X, pos: Tensor["T", "i64"]):
            T = x.shape[1]
            cos, sin = rope(p["rope"], pos, x, False)
            keep = ops.reshape(ops.arange(T), [1, T]) <= ops.reshape(pos, [T, 1])
            return attn(p["a"], norm(p["ln"], x), cos, sin, keep, None, None, True)

        def tp_mlp(p: {"ln": norm.spec, "m": mlp.spec}, x: X):
            return mlp(p["m"], norm(p["ln"], x), True)

        def tp_seg(x: Tensor["B", "T", "K", m.dtype], w: Tensor[m.dim, "K", m.dtype]):
            return ops.linear(x, w)

        def tp_head(p: {"n": norm.spec, "h": head.spec}, x: X):
            return head(p["h"], norm(p["n"], x))

        fns = []
        for f in (tp_embed, tp_attn, tp_mlp, tp_seg, tp_head):
            if self.executor == "torch":
                fns.append(_eager(f, self.device))
                continue
            nf = NativeFunction(f, executor=self.executor, eager=False)
            nf.name = f"onpolicy.tp{self.tp}.{f.__name__}"
            fns.append(nf)
        self._fns = fns
        return fns

    def shard(self, params, r: int):
        """Rank r's parameters: per layer (attention tree, MLP tree, o_proj segments, down_proj segments),
        plus the embed and head trees.

        Args:
            params: the full DecoderLM parameter tree.
            r: rank index in [0, tp).

        Returns:
            dict with ``layers``, ``embed`` and ``head``.
        """
        m = self.model
        hd = m.head_dim
        g = m.heads // m.kv_heads
        q0, q1 = r * self.hn * hd, (r + 1) * self.hn * hd
        k0 = (r * self.hn) // g * hd
        k1 = k0 + self.kvn * hd
        f0, f1 = r * self.fn, (r + 1) * self.fn

        def rows(lin, a, b):
            out = {"w": lin["w"][a:b].contiguous()}
            if "b" in lin:
                out["b"] = lin["b"][a:b].contiguous()
            return out

        layers = []
        for i in range(m.depth):
            L = params[f"l{i}"]
            a = L["self_attn"]
            at = {"q_proj": rows(a["q_proj"], q0, q1), "k_proj": rows(a["k_proj"], k0, k1),
                  "v_proj": rows(a["v_proj"], k0, k1), "o_proj": {"w": a["o_proj"]["w"][:, q0:q1].contiguous()}}
            ka, kf = (q1 - q0) * self.tp // self.S, (f1 - f0) * self.tp // self.S   # features per segment
            for n in ("q_norm", "k_norm"):
                if n in a:
                    at[n] = a[n]
            ml = L["mlp"]
            mt = {"gate_proj": rows(ml["gate_proj"], f0, f1), "up_proj": rows(ml["up_proj"], f0, f1),
                  "down_proj": {"w": ml["down_proj"]["w"][:, f0:f1].contiguous()}}
            wo = [a["o_proj"]["w"][:, q0 + j * ka:q0 + (j + 1) * ka].contiguous() for j in range(self.S // self.tp)]
            wd = [ml["down_proj"]["w"][:, f0 + j * kf:f0 + (j + 1) * kf].contiguous() for j in range(self.S // self.tp)]
            layers.append(({"ln": L["input_layernorm"], "a": at, "rope": params["rope"]},
                           {"ln": L["post_attention_layernorm"], "m": mt}, wo, wd))
        return {"layers": layers, "embed": {"e": params["embed_tokens"]},
                "head": {"n": params["norm"], "h": params["lm_head"]}}

    def forward(self, shard, ids: torch.Tensor, gather) -> torch.Tensor:
        """One rank's teacher forced logits; ``gather(t)`` returns every rank's ``t`` in rank order.

        Args:
            shard: this rank's parameters from :meth:`shard`.
            ids: int64 token ids [B, T].
            gather: function from this rank's tensor to the list of every rank's tensor.
        """
        emb, attn, mlp, seg, head = self.programs()
        d = self.device
        ids = ids.to(d)
        T = ids.shape[1]
        pos = torch.arange(T, device=d)
        x = emb(shard["embed"], ids)
        for pa, pm, wo, wd in shard["layers"]:
            x = tree_residual(_flat(gather(torch.stack(_segments(seg, attn(pa, x, pos), wo)))), x)
            x = tree_residual(_flat(gather(torch.stack(_segments(seg, mlp(pm, x), wd)))), x)
        return head(shard["head"], x)


def _segments(seg, h, ws):
    """The rank's segment contractions of h (its features in contiguous segments), each its own value."""
    k = h.shape[-1] // len(ws)
    return [seg(h[..., j * k:(j + 1) * k].contiguous(), w) for j, w in enumerate(ws)]


def _flat(stacks):
    return [t for st in stacks for t in st.unbind(0)]


def _eager(f, dev):
    def run(*args):
        with torch.no_grad(), torch.device(dev):
            return f(*args)
    return run


def _right(rows):
    from .programs import _right_padded
    return _right_padded(rows)


def tp_train_logits(model, params, rows, tp: int, device: str = "cpu", ranks: str = "inline",
                    executor=None) -> List[torch.Tensor]:
    """Teacher forced logits of each row at TP ``tp`` (module text).

    Args:
        model: a DecoderLM with row_segments 4 (or 2).
        params: its full parameter tree.
        rows: int64 token sequences.
        tp: 1, 2 or 4.
        device: "cpu" or "cuda".
        ranks: "inline" (ranks in turn in this process) or "process" (one process per rank, gloo all gather).
        executor: optional executor for the inline ranks ("torch" for the eager baseline).
    Returns:
        one float tensor [len(row), V] per row, on the host (rank 0's).
    """
    ids, _ = _right(rows)
    if ranks == "inline":
        pol = TPPolicy(model, tp, executor, device)
        shards = [pol.shard(params, r) for r in range(tp)]
        # every rank's program runs at a layer before the gather: run ranks in lockstep per layer
        lg = _inline(pol, shards, ids)
    elif ranks == "process":
        lg = _processes(model, params, ids, tp, device)
    else:
        raise ValueError("[TS023] ranks must be 'inline' or 'process'")
    lg = lg.detach().cpu()
    return [lg[b, :len(r)] for b, r in enumerate(rows)]


def _inline(pol: TPPolicy, shards, ids):
    emb, attn, mlp, seg, head = pol.programs()
    d = pol.device
    ids = ids.to(d)
    pos = torch.arange(ids.shape[1], device=d)
    x = emb(shards[0]["embed"], ids)
    for i in range(pol.model.depth):
        parts = []
        for s in shards:
            pa, _, wo, _ = s["layers"][i]
            parts += _segments(seg, attn(pa, x, pos), wo)
        x = tree_residual(parts, x)
        parts = []
        for s in shards:
            _, pm, _, wd = s["layers"][i]
            parts += _segments(seg, mlp(pm, x), wd)
        x = tree_residual(parts, x)
    return head(shards[0]["head"], x)


def _processes(model, params, ids, tp: int, device: str):
    import tempfile

    import torch.multiprocessing as mp

    from ..parallel.comm import file_init_method
    with tempfile.TemporaryDirectory() as tmp:
        init = file_init_method(os.path.join(tmp, "store"))
        out = os.path.join(tmp, "logits.pt")
        mp.start_processes(_rank_main, args=(tp, init, model, params, ids, device, out), nprocs=tp, join=True,
                           start_method="spawn")
        return torch.load(out)


def _rank_main(r: int, tp: int, init: str, model, params, ids, device: str, out: str):
    import torch.distributed as dist
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=r, world_size=tp)
    try:
        pol = TPPolicy(model, tp, None, device)
        shard = pol.shard(params, r)

        def gather(t):
            host = t.detach().cpu().contiguous()
            got = [torch.empty_like(host) for _ in range(tp)]
            dist.all_gather(got, host)
            return [g.to(t.device) for g in got]

        lg = pol.forward(shard, ids, gather)
        if r == 0:
            torch.save(lg.detach().cpu(), out)
        dist.barrier()
    finally:
        dist.destroy_process_group()


# --------------------------------------------------------------------------- the sampler at TP n


def _tree_to(t, dev):
    if isinstance(t, dict):
        return {k: _tree_to(v, dev) for k, v in t.items()}
    if isinstance(t, (list, tuple)):
        return type(t)(_tree_to(v, dev) for v in t)
    if isinstance(t, torch.Tensor):
        return t.to(dev)
    return t


def _sample(fwd, prompts, steps: int, temperature: float, top_k: int, top_p: float, seed: int, keys, vocab: int):
    """Decode ``steps`` tokens per row by teacher forced forwards of one fixed right padded buffer
    [B, max prompt + steps]: the logits of a slot depend on the slots up to it only (causal), and the
    buffer's shape never changes, so a token is drawn from the bits the trainer's own forward of the
    finished rows gives that slot. Returns the draws of each row (``draw_token`` results)."""
    from .programs import draw_token
    plen = [len(p) for p in prompts]
    L = max(plen) + steps
    ids = torch.zeros(len(prompts), L, dtype=torch.long)
    for b, p in enumerate(prompts):
        ids[b, :plen[b]] = torch.as_tensor(p, dtype=torch.long)
    got = [[] for _ in prompts]
    for j in range(steps):
        lg = fwd(ids).detach().cpu()
        for b in range(len(prompts)):
            d = draw_token(lg[b, plen[b] + j - 1], temperature, top_k, top_p, seed, keys[b], j)
            got[b].append(d)
            ids[b, plen[b] + j] = int(d[0])
    return got


def tp_generate(model, params, prompts, steps: int, tp: int, device: str = "cpu", ranks: str = "inline",
                temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0, seed: int = 0, row_ids=None,
                version=None, backend: str = "gloo"):
    """Sample with the model split over ``tp`` ranks: every forward is ``TPPolicy.forward`` (the rank
    programs, the all gather of segment results and the fixed tree), so the rollouts' logprobs equal
    ``tp_score`` at TP 1, 2 or 4 bitwise. Draws are keyed like ``PolicyModel.generate`` (seed, row,
    step). The decode recomputes the whole fixed buffer every step (no KV cache): an exactness
    reference, not a fast sampler.

    Args:
        model: a DecoderLM built with row_segments 4 (or 2).
        params: its full parameter tree.
        prompts: int64 prompt sequences (>= 1 token each).
        steps: tokens to generate per row.
        tp: 1, 2 or 4.
        device: "cpu" or "cuda" (ranks="process" with backend "nccl" puts rank r on cuda:r).
        ranks: "inline" (ranks in turn, gather as a list) or "process" (one process per rank).
        temperature, top_k, top_p, seed: as ``PolicyModel.generate``.
        row_ids: optional draw key per prompt, default 0, 1, ...
        version: the PolicyVersion tagged on every rollout.
        backend: for ranks="process": "gloo" (gather through the host) or "nccl" (on the GPUs).
    Returns:
        one ``Rollout`` per prompt.
    """
    from .programs import make_rollout
    prompts = [np.asarray(p, dtype=np.int64) for p in prompts]
    keys = list(range(len(prompts))) if row_ids is None else [int(i) for i in row_ids]
    if len(keys) != len(prompts):
        raise ValueError(f"[TS023] {len(keys)} row_ids for {len(prompts)} prompts")
    if any(len(p) < 1 for p in prompts):
        raise ValueError("[TS023] tp_generate needs at least one prompt token per row")
    args = (steps, temperature, top_k, top_p, seed, keys, model.vocab)
    if ranks == "inline":
        pol = TPPolicy(model, tp, None, device)
        shards = [pol.shard(params, r) for r in range(tp)]
        got = _sample(lambda ids: _inline(pol, shards, ids), prompts, *args)
    elif ranks == "process":
        got = _spawn(_gen_rank_main, model, params, tp, device, backend, (prompts,) + args)
    else:
        raise ValueError("[TS023] ranks must be 'inline' or 'process'")
    return [make_rollout(p, g, model.vocab, temperature, version) for p, g in zip(prompts, got)]


def tp_score(model, params, rollouts, tp: int = 1, device: str = "cpu", ranks: str = "inline", clock=None):
    """The trainer's logprob of every generated token at TP ``tp`` over the sampler's masks and
    temperature: the rows are right padded to the sampler's buffer (longest prompt plus tokens), as
    ``tp_generate`` sampled them.

    Args:
        model, params: as ``tp_generate``.
        rollouts: from ``tp_generate`` (all with the same number of tokens).
        tp: 1, 2 or 4, default 1.
        device, ranks: as ``tp_train_logits``.
        clock: optional PolicyClock; its ``check`` runs first (TS1830, TS1831).
    Returns:
        one float64 array [n] per rollout.
    """
    from . import sampling as SP
    if clock is not None:
        clock.check(rollouts)
    rows = [np.concatenate([r.prompt, r.tokens]) for r in rollouts]
    lgs = tp_train_logits(model, params, rows, tp, device, ranks)
    out = []
    for r, lg in zip(rollouts, lgs):
        P, n = len(r.prompt), len(r.tokens)
        out.append(SP.policy_logprobs(lg[P - 1:P - 1 + n], r.tokens, r.temperature,
                                      SP.unpack_mask(r.masks, model.vocab)))
    return out


def _spawn(main, model, params, tp: int, device: str, backend: str, job):
    import pickle
    import tempfile

    import torch.multiprocessing as mp

    from ..parallel.comm import file_init_method
    if backend not in ("gloo", "nccl"):
        raise ValueError("[TS023] backend must be 'gloo' or 'nccl'")
    if backend == "nccl" and (device != "cuda" or torch.cuda.device_count() < tp):
        raise ValueError(f"[TS023] backend nccl needs device 'cuda' and {tp} GPUs "
                         f"({torch.cuda.device_count()} visible)")
    with tempfile.TemporaryDirectory() as tmp:
        init = file_init_method(os.path.join(tmp, "store"))
        out = os.path.join(tmp, "out.pkl")
        mp.start_processes(main, args=(tp, init, model, params, device, backend, job, out), nprocs=tp, join=True,
                           start_method="spawn")
        with open(out, "rb") as f:
            return pickle.load(f)


def _gen_rank_main(r: int, tp: int, init: str, model, params, device: str, backend: str, job, out: str):
    import pickle

    import torch.distributed as dist
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    torch.set_num_threads(1)
    if backend == "nccl":
        torch.cuda.set_device(r)
    dist.init_process_group(backend, init_method=init, rank=r, world_size=tp)
    try:
        pol = TPPolicy(model, tp, None, device)
        dev = torch.device("cuda", r) if backend == "nccl" else torch.device(device)
        shard = _tree_to(pol.shard(params, r), dev)

        def gather(t):
            if backend == "nccl":
                t = t.contiguous()
                got = [torch.empty_like(t) for _ in range(tp)]
                dist.all_gather(got, t)
                return got
            host = t.detach().cpu().contiguous()
            got = [torch.empty_like(host) for _ in range(tp)]
            dist.all_gather(got, host)
            return [g.to(t.device) for g in got]

        prompts, rest = job[0], job[1:]
        # every rank runs the same loop: the head is replicated, so every rank has the same logits and
        # draws the same keyed tokens; rank 0 writes them
        got = _sample(lambda ids: pol.forward(shard, ids, gather), prompts, *rest)
        if r == 0:
            with open(out, "wb") as f:
                pickle.dump(got, f)
        dist.barrier()
    finally:
        dist.destroy_process_group()
