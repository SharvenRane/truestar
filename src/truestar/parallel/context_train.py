"""A training step of a small causal transformer under context parallel, bitwise equal at every cp.

One block (RMSNorm, attention, RMSNorm, ReLU MLP, residuals) between a token embedding and an output
projection, with a hand written forward and backward so every sum has a fixed order:

* every per token op runs on tiles of ``layout.block`` tokens (fixed matmul shapes, the same tiles
  at every cp);
* attention is ``context.cp_attention_forward`` / ``cp_attention_backward`` (canonical fold);
* every weight gradient and the loss are per tile partials summed by ``context.tree_over_tiles``
  (the pairwise tree over the global tile index);
* the update is elementwise SGD on the same gradient bits on every rank.

So the loss, every gradient and every updated weight at cp = 2 and 4 are the bits of cp = 1.
``reference_step`` is the same model in plain torch with autograd over the whole sequence, for the
float64 check of the hand written backward.

``run_gloo`` starts cp gloo processes (torch.multiprocessing, file store) that each run
``rank_job``: the dense and sparse attention forward and backward and the training step, saving
their shards; the parent puts the shards back in sequence order.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import torch

from .context import (ContextLayout, GlooLinks, Links, cp_attention_backward, cp_attention_forward,
                      select_topk_keys, tree_over_tiles)

PARAMS = ("emb", "g1", "wq", "wk", "wv", "wo", "g2", "w1", "w2", "wout")


def init_params(vocab: int, dim: int, ffn: int, seed: int = 0, dtype=torch.float32) -> Dict[str, torch.Tensor]:
    """Random weights of the model.

    Args:
        vocab: vocabulary size.
        dim: model width (a multiple of the head count).
        ffn: MLP width.
        seed: generator seed.
        dtype: parameter dtype.
    """
    g = torch.Generator().manual_seed(seed)

    def w(*shape, s=None):
        return (torch.randn(*shape, generator=g, dtype=torch.float64) * (s or shape[0] ** -0.5)).to(dtype)

    p = {"emb": w(vocab, dim, s=1.0), "g1": 1 + 0.1 * w(dim, s=1.0), "wq": w(dim, dim), "wk": w(dim, dim),
         "wv": w(dim, dim), "wo": w(dim, dim), "g2": 1 + 0.1 * w(dim, s=1.0), "w1": w(dim, ffn),
         "w2": w(ffn, dim), "wout": w(dim, vocab)}
    return p


def _rms(x, g, eps):
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    return x * r * g, r


def _rms_bwd(x, r, g, dy):
    gdy = g * dy
    dx = r * gdy - x * (r * r * r) * ((gdy * x).sum(-1, keepdim=True) / x.shape[-1])
    return dx, (dy * x * r).sum(0)


def _heads(x, H):
    B, d = x.shape
    return x.reshape(B, H, d // H).transpose(0, 1)


def _unheads(x):
    H, B, dh = x.shape
    return x.transpose(0, 1).reshape(B, H * dh)


def cp_train_step(params: Dict[str, torch.Tensor], tokens: torch.Tensor, targets: torch.Tensor, lay: ContextLayout,
                  links: Links, *, heads: int, lr: float = 0.1, eps: float = 1e-6):
    """One SGD step on this rank's tokens; returns (loss, grads, updated params), the same on every rank.

    Args:
        params: the weights (``init_params``), replicated on every rank.
        tokens: this rank's input token ids, [seq / cp] in local order (``ContextLayout.shard``).
        targets: this rank's target ids, same layout.
        lay: the layout; seq / block must be a power of two.
        links: this rank's links.
        heads: attention heads.
        lr: SGD step size.
        eps: RMSNorm epsilon.
    """
    P = params
    B, S = lay.block, lay.seq
    n = tokens.shape[0] // B
    inv = 1.0 / S
    cache = []
    qs, ks, vs = [], [], []
    for t in range(n):
        ids = tokens[t * B:(t + 1) * B]
        x0 = P["emb"][ids].contiguous()
        a, r1 = _rms(x0, P["g1"], eps)
        q, k, v = a @ P["wq"], a @ P["wk"], a @ P["wv"]
        qs.append(_heads(q, heads))
        ks.append(_heads(k, heads))
        vs.append(_heads(v, heads))
        cache.append((ids, x0, a, r1))
    o, _, saved = cp_attention_forward(torch.cat(qs, 1), torch.cat(ks, 1), torch.cat(vs, 1), lay, links)
    parts: Dict[str, List[torch.Tensor]] = {k: [] for k in PARAMS + ("loss",)}
    dos = []
    post = []
    for t in range(n):
        ids, x0, a, r1 = cache[t]
        ot = _unheads(o[:, t * B:(t + 1) * B])
        h1 = x0 + ot @ P["wo"]
        b, r2 = _rms(h1, P["g2"], eps)
        pre = b @ P["w1"]
        u = torch.relu(pre)
        h2 = h1 + u @ P["w2"]
        logits = h2 @ P["wout"]
        lz = torch.logsumexp(logits, -1)
        tg = targets[t * B:(t + 1) * B]
        parts["loss"].append((lz - logits.gather(1, tg.unsqueeze(1)).squeeze(1)).sum())
        p = torch.exp(logits - lz.unsqueeze(1))
        dlog = (p - torch.nn.functional.one_hot(tg, logits.shape[1]).to(p.dtype)) * inv
        parts["wout"].append(h2.transpose(0, 1) @ dlog)
        dh2 = dlog @ P["wout"].transpose(0, 1)
        parts["w2"].append(u.transpose(0, 1) @ dh2)
        dpre = (dh2 @ P["w2"].transpose(0, 1)) * (pre > 0).to(dh2.dtype)
        parts["w1"].append(b.transpose(0, 1) @ dpre)
        db = dpre @ P["w1"].transpose(0, 1)
        dh1r, gg2 = _rms_bwd(h1, r2, P["g2"], db)
        parts["g2"].append(gg2)
        dh1 = dh2 + dh1r
        parts["wo"].append(ot.transpose(0, 1) @ dh1)
        dos.append(_heads(dh1 @ P["wo"].transpose(0, 1), heads))
        post.append(dh1)
    dq, dk, dv = cp_attention_backward(torch.cat(dos, 1), saved, links)
    V = P["emb"].shape[0]
    for t in range(n):
        ids, x0, a, r1 = cache[t]
        dqt, dkt, dvt = (_unheads(z[:, t * B:(t + 1) * B]) for z in (dq, dk, dv))
        aT = a.transpose(0, 1)
        parts["wq"].append(aT @ dqt)
        parts["wk"].append(aT @ dkt)
        parts["wv"].append(aT @ dvt)
        da = dqt @ P["wq"].transpose(0, 1) + dkt @ P["wk"].transpose(0, 1) + dvt @ P["wv"].transpose(0, 1)
        dx0r, gg1 = _rms_bwd(x0, r1, P["g1"], da)
        parts["g1"].append(gg1)
        dx0 = post[t] + dx0r
        onehot = torch.nn.functional.one_hot(ids, V).to(dx0.dtype)
        parts["emb"].append(onehot.transpose(0, 1) @ dx0)
    loss = tree_over_tiles(parts["loss"], lay, links) * inv
    grads = {k: tree_over_tiles(parts[k], lay, links) for k in PARAMS}
    new = {k: P[k] - lr * grads[k] for k in PARAMS}
    return loss, grads, new


def reference_step(params: Dict[str, torch.Tensor], tokens: torch.Tensor, targets: torch.Tensor, *, heads: int,
                   eps: float = 1e-6):
    """The same model over the whole sequence in plain torch with autograd: (loss, grads). For the float64
    check of ``cp_train_step``'s hand written backward.

    Args:
        params: the weights.
        tokens: input ids [seq].
        targets: target ids [seq].
        heads: attention heads.
        eps: RMSNorm epsilon.
    """
    P = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    x0 = P["emb"][tokens]
    a = x0 * torch.rsqrt((x0 * x0).mean(-1, keepdim=True) + eps) * P["g1"]
    q, k, v = (_heads(a @ P[w], heads) for w in ("wq", "wk", "wv"))
    S, dh = q.shape[1], q.shape[2]
    s = (q @ k.transpose(-1, -2)) * dh ** -0.5
    s = s.masked_fill(~torch.ones(S, S, dtype=torch.bool).tril(), float("-inf"))
    o = _unheads(torch.softmax(s, -1) @ v)
    h1 = x0 + o @ P["wo"]
    b = h1 * torch.rsqrt((h1 * h1).mean(-1, keepdim=True) + eps) * P["g2"]
    h2 = h1 + torch.relu(b @ P["w1"]) @ P["w2"]
    loss = torch.nn.functional.cross_entropy(h2 @ P["wout"], targets)
    loss.backward()
    return loss.detach(), {k: P[k].grad for k in PARAMS}


# ----------------------------------------------------------------------------- one rank's job, gloo processes


def rank_job(links: Links, pay: dict) -> dict:
    """Everything the proof compares, on one rank: dense causal attention forward and backward, the top k
    sparse variant (and its dense masked visit), and one training step. Returns this rank's shards.

    Args:
        links: this rank's links.
        pay: the payload (``make_payload``).
    """
    torch.set_num_threads(1)
    dev = pay.get("device", "cpu")
    lay = ContextLayout(pay["seq"], pay["cp"], pay["block"])
    r = links.rank
    sh = lambda x, dim: lay.shard(x, r, dim).to(dev)  # noqa: E731
    out: dict = {}
    q, k, v, do = (sh(pay[n], 1) for n in ("q", "k", "v", "do"))
    for kind in pay.get("kinds", ("dense", "sparse", "masked", "step")):
        before = links.sent_bytes
        if kind == "step":
            loss, grads, new = cp_train_step({n: t.to(dev) for n, t in pay["params"].items()}, sh(pay["tokens"], 0),
                                             sh(pay["targets"], 0), lay, links, heads=pay["heads"])
            out["step"] = {"loss": loss.cpu(), "grads": {n: g.cpu() for n, g in grads.items()},
                           "new": {n: g.cpu() for n, g in new.items()}}
        else:
            select = None
            if kind in ("sparse", "masked"):
                ik = pay["index_k"].to(dev)
                select = select_topk_keys(sh(pay["index_q"], 1), ik, sh(pay["index_w"], 1),
                                          lay.positions(r).to(dev), pay["topk"], lay.block)
            o, lse, saved = cp_attention_forward(q, k, v, lay, links, select=select, visit_all=(kind == "masked"),
                                                 order=pay.get("order", "canonical"))
            dq, dk, dv = cp_attention_backward(do, saved, links)
            out[kind] = {"o": o.cpu(), "lse": lse.cpu(), "dq": dq.cpu(), "dk": dk.cpu(), "dv": dv.cpu()}
            out.setdefault("visits", {})[kind] = saved.visits
        out.setdefault("bytes", {})[kind] = links.sent_bytes - before
    return out


def make_payload(*, seq=64, block=8, heads=2, dim=16, vocab=11, ffn=24, topk=6, index_heads=2, index_dim=8,
                 seed=0, dtype=torch.float32) -> dict:
    """Random inputs for ``rank_job``: attention q, k, v, do [heads, seq, dim / heads], indexer inputs with
    many exact ties (ReLU zeros), and the model's tokens and weights.

    Args:
        seq: tokens.
        block: tile size.
        heads: attention heads.
        dim: model width.
        vocab: vocabulary.
        ffn: MLP width.
        topk: keys per query of the sparse variant.
        index_heads: indexer heads.
        index_dim: indexer width.
        seed: generator seed.
        dtype: float dtype of every float input.
    """
    g = torch.Generator().manual_seed(seed)
    dh = dim // heads
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64).to(dtype)  # noqa: E731
    pay = {"seq": seq, "block": block, "heads": heads, "topk": topk,
           "q": rn(heads, seq, dh), "k": rn(heads, seq, dh), "v": rn(heads, seq, dh), "do": rn(heads, seq, dh),
           "index_q": rn(index_heads, seq, index_dim), "index_k": rn(seq, index_dim),
           "index_w": rn(index_heads, seq).abs(),
           "tokens": torch.randint(0, vocab, (seq,), generator=g),
           "targets": torch.randint(0, vocab, (seq,), generator=g),
           "params": init_params(vocab, dim, ffn, seed=seed + 1, dtype=dtype)}
    return pay


def merge(lay: ContextLayout, outs: List[dict]) -> dict:
    """Put every rank's shards back in sequence order (the training step is replicated: rank 0's).

    Args:
        lay: the layout.
        outs: ``rank_job`` results in rank order.
    """
    res: dict = {"bytes": [o.get("bytes", {}) for o in outs], "visits": [o.get("visits", {}) for o in outs]}
    for kind in ("dense", "sparse", "masked"):
        if kind in outs[0]:
            res[kind] = {n: lay.unshard([o[kind][n] for o in outs], 1) for n in outs[0][kind]}
    if "step" in outs[0]:
        res["step"] = outs[0]["step"]
        res["step_ranks"] = [o["step"] for o in outs]
    return res


def _rss_now() -> Optional[int]:
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        try:
            import psutil

            return int(psutil.Process().memory_info().rss)
        except Exception:  # noqa: BLE001
            return None


def _reset_peak() -> None:
    try:
        with open("/proc/self/clear_refs", "w") as fh:     # Linux: "5" resets the high water mark VmHWM
            fh.write("5")
    except OSError:
        pass


def _rss_peak() -> Optional[int]:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024     # Linux: kB
    except (ImportError, AttributeError):
        try:
            import psutil

            return int(psutil.Process().memory_info().peak_wset)
        except Exception:  # noqa: BLE001
            return None


def memory_job(links: Links, pay: dict) -> dict:
    """Peak host memory of one rank's dense causal attention forward and backward at ``pay["seq"]`` tokens:
    the rank draws only its own shard (seeded by rank), so the baseline holds no full sequence tensor.
    Returns the resident set before the run, the peak during it (Linux VmHWM reset just before the run, or
    psutil's peak working set on Windows), the wall seconds and the bytes this rank sent.

    Args:
        links: this rank's links.
        pay: {"seq", "cp", "block", "heads", "dh"}.
    """
    import time

    torch.set_num_threads(1)
    lay = ContextLayout(pay["seq"], pay["cp"], pay["block"])
    g = torch.Generator().manual_seed(1000 + links.rank)
    n = pay["seq"] // pay["cp"]
    q, k, v, do = (torch.randn(pay["heads"], n, pay["dh"], generator=g) for _ in range(4))
    before = _rss_now()
    _reset_peak()
    t0 = time.time()
    o, lse, saved = cp_attention_forward(q, k, v, lay, links)
    dq, dk, dv = cp_attention_backward(do, saved, links)
    sec = time.time() - t0
    return {"rss_before": before, "rss_peak": _rss_peak(), "seconds": sec, "sent": links.sent_bytes,
            "messages": links.sent_messages}


def _gloo_rank(rank: int, world: int, payload_path: str, init: str, directory: str) -> None:
    import datetime

    import torch.distributed as dist

    path = os.path.join(directory, f"rank{rank}.pt")
    try:
        pay = torch.load(payload_path, weights_only=False)
        if str(pay.get("device", "cpu")).startswith("cuda"):
            torch.cuda.set_device(torch.device(pay["device"]))
        dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world,
                                timeout=datetime.timedelta(seconds=pay.get("timeout", 600)))
        out = (memory_job if pay.get("job") == "memory" else rank_job)(GlooLinks(), pay)
    except BaseException as exc:  # noqa: BLE001 - reported by the parent
        out = {"error": f"{type(exc).__name__}: {exc}"}
    torch.save(out, path)
    try:
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass
    sys.stdout.flush()
    os._exit(0 if "error" not in out else 3)


def run_gloo(pay: dict, cp: int, timeout: float = 600.0, devices: Optional[List[str]] = None) -> List[dict]:
    """Run ``rank_job`` (or ``memory_job`` when ``pay["job"] == "memory"``) on cp gloo processes; returns
    their results in rank order.

    Args:
        pay: the payload (``make_payload``), cp is set here.
        cp: ranks.
        timeout: seconds to wait for each process.
        devices: one device per rank (default cpu for all); two ranks may share one GPU.
    """
    import tempfile

    import torch.multiprocessing as mp

    from .comm import file_init_method

    outs = []
    with tempfile.TemporaryDirectory(prefix="truestar_cp_") as d:
        pays = []
        for r in range(cp):
            p = dict(pay, cp=cp, device=(devices[r] if devices else "cpu"), timeout=timeout)
            f = os.path.join(d, f"payload{r}.pt")
            torch.save(p, f)
            pays.append(f)
        ctx = mp.get_context("spawn")
        init = file_init_method(os.path.join(d, "init"))
        procs = [ctx.Process(target=_gloo_rank, args=(r, cp, pays[r], init, d)) for r in range(cp)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout)
            if p.is_alive():
                p.kill()
        for r in range(cp):
            f = os.path.join(d, f"rank{r}.pt")
            o = torch.load(f, weights_only=False) if os.path.exists(f) else {
                "error": f"rank {r} wrote no result (exit {procs[r].exitcode})"}
            if "error" in o:
                raise RuntimeError(f"[TS1794] context parallel gloo rank {r} of {cp}: {o['error']}")
            outs.append(o)
    return outs


__all__ = ["PARAMS", "init_params", "cp_train_step", "reference_step", "rank_job", "memory_job", "make_payload",
           "merge", "run_gloo"]
