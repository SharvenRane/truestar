"""Gather a trainer's sharded weights into the one tree a rollout sampler runs, bit for bit.

A trainer that holds its weights in pieces (tensor parallel shards from ``tp.TPPolicy.shard``, or
expert parallel ranks that each hold some of the experts) must send the sampler the tree the
pieces came from, before ``DeltaSender.encode`` and ``param_digest``. Gathering is pure copying, so
the result is bitwise the unsharded tree, and every piece held by more than one rank (norms, the
rotary table, the embedding and head, key and value heads replicated across ranks, the router and
the shared expert) must be bitwise the same on every rank that holds it. A replica that differs,
an expert no rank holds, or ranks that do not fit together is refused with TS1834 (a
``GatherError``), never averaged or picked.

* ``gather_tp(policy, shards)``: the inverse of ``TPPolicy.shard`` for every rank's shard.
* ``shard_experts(params, ep, r)``: rank r's tree when the experts of every routed layer are split
  into ``ep`` contiguous blocks (rank r holds experts ``r n / ep`` to ``(r + 1) n / ep - 1``);
  everything else is replicated.
* ``gather_experts(trees)``: the inverse: the union of the ranks' experts, replicas checked.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

from ..codes import CodedError

_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


class GatherError(CodedError, ValueError):
    """Sharded weights that do not assemble one tree; ``code`` is TS1834.

    Args:
        message: what does not fit.
    """

    def __init__(self, message: str):
        super().__init__(f"TS1834: {message}")
        self.code = "TS1834"


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    a, b = a.detach().contiguous().cpu(), b.detach().contiguous().cpu()
    if a.numel() == 0:
        return True
    w = _INT[a.element_size()]
    return torch.equal(a.view(w), b.view(w))


def _replica(name: str, items: Sequence) -> object:
    """The one value every rank holds for ``name`` (a tensor or a tree), checked bitwise equal."""
    first = items[0]
    for r, x in enumerate(items[1:], 1):
        _check_equal(f"{name}", first, x, r)
    return first


def _check_equal(name, a, b, r):
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            raise GatherError(f"{name}: rank {r} holds another tree than rank 0")
        for k in a:
            _check_equal(f"{name}.{k}", a[k], b[k], r)
        return
    if not _same_bits(a, b):
        raise GatherError(f"{name}: the replica on rank {r} is not bitwise the replica on rank 0")


def _cat_rows(name: str, pieces: List[tuple], n: int, dim: int) -> torch.Tensor:
    """Rows [0, n) along ``dim`` from (start, tensor) pieces; overlapping rows must agree bitwise and
    every row must be held by some rank."""
    first = pieces[0][1]
    shape = list(first.shape)
    shape[dim] = n
    out = torch.empty(shape, dtype=first.dtype, device=first.device)
    held = torch.zeros(n, dtype=torch.bool)
    for r, (s, t) in enumerate(pieces):
        k = t.shape[dim]
        if s < 0 or s + k > n:
            raise GatherError(f"{name}: rank {r}'s rows {s}..{s + k - 1} lie outside 0..{n - 1}")
        dst = out.narrow(dim, s, k)
        if bool(held[s:s + k].any()):
            seen = held[s:s + k]
            idx = torch.nonzero(seen).flatten()
            old, new = dst.index_select(dim, idx.to(dst.device)), t.index_select(dim, idx.to(t.device))
            if not _same_bits(old, new):
                raise GatherError(f"{name}: rows held by rank {r} and an earlier rank differ")
        dst.copy_(t)
        held[s:s + k] = True
    if not bool(held.all()):
        miss = torch.nonzero(~held).flatten()[:3].tolist()
        raise GatherError(f"{name}: no rank holds rows {miss}...")
    return out


def gather_tp(policy, shards: Sequence[dict]) -> Dict:
    """The full DecoderLM tree of every rank's ``TPPolicy.shard`` (rank order), bitwise the tree the
    shards were cut from.

    Args:
        policy: the ``tp.TPPolicy`` the shards belong to.
        shards: one shard per rank, ``policy.tp`` of them, in rank order.
    Returns:
        the parameter tree.
    Raises:
        TS1834: the shard count is not the policy's TP, or a replica differs between ranks (GatherError).
    """
    m, tp = policy.model, policy.tp
    if len(shards) != tp:
        raise GatherError(f"{len(shards)} shards for TP {tp}")
    hd = m.head_dim
    g = m.heads // m.kv_heads
    out = {"embed_tokens": _replica("embed_tokens", [s["embed"]["e"] for s in shards]),
           "norm": _replica("norm", [s["head"]["n"] for s in shards]),
           "lm_head": _replica("lm_head", [s["head"]["h"] for s in shards])}
    out["rope"] = _replica("rope", [s["layers"][0][0]["rope"] for s in shards]) if m.depth else None
    if out["rope"] is None:
        del out["rope"]
    for i in range(m.depth):
        name = f"l{i}"
        pa = [s["layers"][i][0] for s in shards]
        pm = [s["layers"][i][1] for s in shards]
        _replica(f"{name}.rope", [p["rope"] for p in pa])
        at = [p["a"] for p in pa]
        q0 = [r * policy.hn * hd for r in range(tp)]
        k0 = [(r * policy.hn) // g * hd for r in range(tp)]
        f0 = [r * policy.fn for r in range(tp)]
        attn = {}
        for proj, starts, n in (("q_proj", q0, m.heads * hd), ("k_proj", k0, m.kv_heads * hd),
                                ("v_proj", k0, m.kv_heads * hd)):
            attn[proj] = {k: _cat_rows(f"{name}.self_attn.{proj}.{k}", [(starts[r], at[r][proj][k]) for r in range(tp)],
                                       n, 0) for k in at[0][proj]}
        attn["o_proj"] = {"w": _cat_rows(f"{name}.self_attn.o_proj.w", [(q0[r], at[r]["o_proj"]["w"])
                                                                         for r in range(tp)], m.heads * hd, 1)}
        for nk in ("q_norm", "k_norm"):
            if nk in at[0]:
                attn[nk] = _replica(f"{name}.self_attn.{nk}", [a[nk] for a in at])
        ml = [p["m"] for p in pm]
        mlp = {proj: {k: _cat_rows(f"{name}.mlp.{proj}.{k}", [(f0[r], ml[r][proj][k]) for r in range(tp)], m.hidden, 0)
                      for k in ml[0][proj]} for proj in ("gate_proj", "up_proj")}
        mlp["down_proj"] = {"w": _cat_rows(f"{name}.mlp.down_proj.w", [(f0[r], ml[r]["down_proj"]["w"])
                                                                        for r in range(tp)], m.hidden, 1)}
        out[name] = {"input_layernorm": _replica(f"{name}.input_layernorm", [p["ln"] for p in pa]),
                     "self_attn": attn,
                     "post_attention_layernorm": _replica(f"{name}.post_attention_layernorm", [p["ln"] for p in pm]),
                     "mlp": mlp}
    return out


def _expert_dict(k: str, v) -> bool:
    return k == "experts" and isinstance(v, dict) and len(v) > 0 and all(x.isdigit() for x in v)


def shard_experts(params: Dict, ep: int, r: int) -> Dict:
    """Rank r's tree under expert parallelism ``ep``: in every routed layer only the experts of the
    rank's contiguous block (the tensors shared, not copied); every other leaf replicated.

    Args:
        params: the full parameter tree.
        ep: ranks, an int that divides every routed layer's expert count.
        r: the rank, in [0, ep).
    Returns:
        the rank's tree.
    Raises:
        TS1834: ``ep`` does not divide a layer's expert count (GatherError).
    """
    def walk(t, path):
        out = {}
        for k, v in t.items():
            if _expert_dict(k, v):
                n = len(v)
                if n % ep:
                    raise GatherError(f"{path}{k}: {n} experts do not split into {ep} ranks")
                b = n // ep
                out[k] = {str(e): v[str(e)] for e in range(r * b, (r + 1) * b)}
            elif isinstance(v, dict):
                out[k] = walk(v, f"{path}{k}.")
            else:
                out[k] = v
        return out
    return walk(params, "")


def gather_experts(trees: Sequence[Dict], experts: Optional[Dict[str, int]] = None) -> Dict:
    """The full tree of expert parallel ranks: every ``experts`` dict the union of the ranks'
    experts (each held by exactly one rank, or by several with the same bits), every other leaf
    checked bitwise equal across the ranks.

    Args:
        trees: one tree per rank.
        experts: optional path of each ``experts`` dict (``"l0.mlp.experts"``) to its expert count;
            default: experts 0 .. the largest id any rank holds.
    Returns:
        the parameter tree.
    Raises:
        TS1834: a replica differs between ranks, an expert is held by no rank, or two ranks hold one
            expert with other bits (GatherError).
    """
    if not trees:
        raise GatherError("no ranks to gather")

    def walk(ts, path):
        keys = set(ts[0])
        for r, t in enumerate(ts[1:], 1):
            if set(t) != keys:
                raise GatherError(f"{path or 'the root'}: rank {r} holds other entries than rank 0")
        out = {}
        for k in sorted(keys):
            vs = [t[k] for t in ts]
            p = f"{path}{k}"
            if all(_expert_dict(k, v) for v in vs):
                held = {}
                for r, v in enumerate(vs):
                    for e, sub in v.items():
                        if e in held:
                            _check_equal(f"{p}.{e}", held[e], sub, r)
                        else:
                            held[e] = sub
                n = experts.get(p) if experts else None
                n = (max(int(e) for e in held) + 1) if n is None else int(n)
                miss = [e for e in range(n) if str(e) not in held]
                extra = [e for e in held if int(e) >= n]
                if miss or extra:
                    raise GatherError(f"{p}: experts {miss[:4]} are held by no rank" if miss else
                                      f"{p}: experts {extra[:4]} are past the layer's {n}")
                out[k] = {str(e): held[str(e)] for e in range(n)}
            elif all(isinstance(v, dict) for v in vs):
                out[k] = walk(vs, p + ".")
            else:
                out[k] = _replica(p, vs)
        return out
    return walk(list(trees), "")
