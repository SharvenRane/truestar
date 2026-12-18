"""One model definition for the trainer and the sampler, on Truestar's compiled programs.

``PolicyModel(model)`` holds three native functions of one ``DecoderLM``, compiled once each for every
batch, length, position and cache capacity:

* ``train``: the teacher forced forward of a right padded batch (causal, no mask: a real token never
  sees the padding after it), optionally with routes replayed into every routed layer;
* ``step``: a masked call through the KV cache: the left padded prompt prefill (whole, or in pieces)
  and each decode step, rows in lockstep, finished rows fed a masked pad. A routed model also
  returns the experts each layer chose.

The trainer's and the sampler's logits of a token are bitwise equal when every op of the compiled
programs gives a row the same bits whatever the batch, the row's place in it, the padding and the
cache capacity around it (measured per op and dtype in docs/ONPOLICY.md). The logprob of a token is
``sampling.policy_logprobs`` of those logits, so equal logits give equal logprobs.
"""

# no "from __future__ import annotations": the native functions' annotations are evaluated specs

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch

from . import sampling as SP
from .version import PolicyVersion

_EXDT = {"f32": "float32", "bf16": "bfloat16", "f16": "float16"}


@dataclass
class Rollout:
    """One sampled sequence.

    Args:
        prompt: int64 [P] prompt ids.
        tokens: int64 [n] generated ids.
        logprobs: float64 [n], each token's logprob under its mask and temperature.
        masks: uint8 [n, ceil(V / 8)] packed sampling masks, or None (every entry kept).
        routes: int64 [routed layers, P + n - 1, k] experts per position (the last token never ran),
            or None for a dense model.
        version: the PolicyVersion that sampled it, or None.
        temperature: the sampling temperature.
    """

    prompt: np.ndarray
    tokens: np.ndarray
    logprobs: np.ndarray
    masks: Optional[np.ndarray]
    routes: Optional[np.ndarray]
    version: Optional[PolicyVersion]
    temperature: float


def rollouts_equal(a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> bool:
    """True when every pair of float64 arrays is bitwise equal (NaN payloads included).

    Args:
        a: first sequence of arrays.
        b: second sequence of arrays; a length or shape mismatch gives False.
    """
    return len(a) == len(b) and all(x.shape == y.shape and x.tobytes() == y.tobytes() for x, y in zip(a, b))


class PolicyModel:
    """The trainer's and the sampler's programs of one DecoderLM (module text).

    Args:
        model: a ``truestar.models.DecoderLM``.
        executor: where the programs run; default ``CompiledExecutor(device, model dtype, policy_invariant=True)``;
            "torch" runs the same source eagerly through PyTorch (the baseline; params on ``device``).
        device: "cpu" (default) or "cuda", used when ``executor`` is None and for the cache.
    """

    def __init__(self, model, executor=None, device: str = "cpu"):
        from ..compiler import CompiledExecutor
        if not model.pad_attend_valid:
            # padding queries attend their row's real keys (their outputs are never read), so every
            # query of a row anchors its attention at the row's first real key
            model = with_fields(model, pad_attend_valid=True)
        self.model = model
        self.device = device
        if executor is None:
            executor = CompiledExecutor(device, _EXDT[model.dtype], policy_invariant=True)
        self.executor = executor
        self.routed = model.routed_layers
        self.k = model.moe[1] if self.routed else 0
        self._fns = {}

    # ------------------------------------------------------------------ programs
    def _fn(self, name: str):
        if name in self._fns:
            return self._fns[name]
        from ..frontend.function import NativeFunction
        from ..frontend.types import Tensor
        m = self.model
        spec = m.spec
        cspec = m.cache_spec()
        if name == "train":
            def train(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"]):
                return m(p, ids, pos)
            f = train
        elif name == "replay":
            rspec = Tensor[self.routed, "B", "T", self.k, "i64"]

            def replay(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"], routes: rspec):
                return m(p, ids, pos, None, None, None, routes)
            f = replay
        elif name == "train_routes":
            def train_routes(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"]):
                return m(p, ids, pos, None, None, None, None, True)
            f = train_routes
        elif name == "step":
            if self.routed:
                def step(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"], cache: cspec,
                         valid: Tensor["B", "S", "bool"], rpos: Tensor["B", "T", "i64"]):
                    return m(p, ids, pos, cache, valid, rpos, None, True)
            else:
                def step(p: spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"], cache: cspec,
                         valid: Tensor["B", "S", "bool"], rpos: Tensor["B", "T", "i64"]):
                    return m(p, ids, pos, cache, valid, rpos)
            f = step
        else:
            raise KeyError(name)
        if self.executor == "torch":      # the baseline: the same source run eagerly through PyTorch
            dev = self.device

            def eager(*args):
                with torch.no_grad(), torch.device(dev):     # the source's arange and full follow the device
                    return f(*args)
            self._fns[name] = eager
            return eager
        nf = NativeFunction(f, executor=self.executor, eager=False)
        nf.name = f"{m.__class__.__name__}.onpolicy.{name}"
        self._fns[name] = nf
        return nf

    def _d(self, t: torch.Tensor) -> torch.Tensor:
        return _dev(t, self.device)

    def _cache(self, batch: int, capacity: int):
        c = self.model.init_cache(batch, capacity)
        if self.device != "cpu":
            c = {k: {n: t.to(self.device) for n, t in v.items()} for k, v in c.items()}
        return c

    # ------------------------------------------------------------------ trainer
    def train_logits(self, params, rows: Sequence, routes: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """The trainer's teacher forced logits of each row, from one right padded batch.

        Args:
            params: the parameter tree.
            rows: int64 token sequences (lists, arrays or tensors) of any lengths.
            routes: optional int64 [routed layers, B, T, k] experts to replay (T the longest row).
        Returns:
            one float tensor [len(row), V] per row, on the host.
        """
        ids, T = _right_padded(rows)
        pos = torch.arange(T)
        if routes is not None:
            lg = self._fn("replay")(params, self._d(ids), self._d(pos), self._d(routes))
        else:
            lg = self._fn("train")(params, self._d(ids), self._d(pos))
        lg = lg.detach().cpu()
        return [lg[b, :len(r)] for b, r in enumerate(rows)]

    def train_routes(self, params, rows: Sequence):
        """The experts the trainer's own forward chooses, int64 [routed layers, B, T, k] on the host.

        Args:
            params: the parameter tree.
            rows: int64 token sequences of any lengths, right padded into one batch (T the longest).
        """
        ids, T = _right_padded(rows)
        _, rt = self._fn("train_routes")(params, self._d(ids), self._d(torch.arange(T)))
        return rt.detach().cpu()

    def score(self, params, rollouts: Sequence[Rollout], replay: bool = True, clock=None) -> List[np.ndarray]:
        """The trainer's logprob of every generated token, over the sampler's mask and temperature, with
        the sampler's routes replayed (``replay``) in a routed model.

        Args:
            params: the trainer's parameters.
            rollouts: from ``generate``.
            replay: replay the recorded routes, default True (a dense model has none).
            clock: optional PolicyClock; its ``check`` runs first (TS1830, TS1831).
        Returns:
            one float64 array [n] per rollout.
        """
        if clock is not None:
            clock.check(rollouts)
        rows = [np.concatenate([r.prompt, r.tokens]) for r in rollouts]
        routes = None
        if replay and self.routed:
            routes = self._routes_for(rollouts, max(len(x) for x in rows))
        lgs = self.train_logits(params, rows, routes)
        out = []
        V = self.model.vocab
        for r, lg in zip(rollouts, lgs):
            P, n = len(r.prompt), len(r.tokens)
            x = lg[P - 1:P - 1 + n]
            masks = SP.unpack_mask(r.masks, V)
            out.append(SP.policy_logprobs(x, r.tokens, r.temperature, masks))
        return out

    def _routes_for(self, rollouts, T: int) -> torch.Tensor:
        R, k = self.routed, self.k
        rt = torch.from_numpy(np.broadcast_to(np.arange(k, dtype=np.int64), (R, len(rollouts), T, k)).copy())
        for b, r in enumerate(rollouts):
            if r.routes is None:
                raise ValueError("[TS023] a rollout without routes cannot be replayed (sampled by a dense model?)")
            n = r.routes.shape[1]
            rt[:, b, :n] = torch.from_numpy(r.routes)
        return rt

    # ------------------------------------------------------------------ sampler
    def sampler_logits(self, params, rows: Sequence, prompt_lens: Sequence[int], chunk: int = 0):
        """The sampler's logits of every token of each row, the rest of each row fed one token per step
        after its prompt (teacher forced decode): what ``generate`` computes for these tokens.

        Args:
            params: the parameter tree.
            rows: int64 token sequences.
            prompt_lens: prompt length of each row (>= 1).
            chunk: prefill the prompts this many slots at a time, default 0 (in one call).
        Returns:
            (logits, routes): one float tensor [len(row), V] per row on the host, and per row int64
            [routed layers, len(row), k] (None for a dense model).
        """
        rows = [torch.as_tensor(np.asarray(r), dtype=torch.long) for r in rows]
        res = self._run(params, [r[:q] for r, q in zip(rows, prompt_lens)],
                        [len(r) - q for r, q in zip(rows, prompt_lens)],
                        lambda b, j, lg: int(rows[b][prompt_lens[b] + j]), chunk, keep_logits=True)
        return res["logits"], res["routes"]

    def generate(self, params, prompts: Sequence, steps: int, temperature: float = 1.0, top_k: int = 0,
                 top_p: float = 1.0, seed: int = 0, chunk: int = 0, eos: Optional[int] = None,
                 version: Optional[PolicyVersion] = None, logits_out: Optional[dict] = None,
                 row_ids: Optional[Sequence[int]] = None) -> List[Rollout]:
        """Sample ``steps`` tokens after each prompt, rows in lockstep.

        Args:
            params: the sampler's parameters.
            prompts: int64 prompt sequences (>= 1 token each).
            steps: tokens to generate per row, an int.
            temperature: a float; 0 or below is greedy.
            top_k: keep the k largest logits, default 0 (all).
            top_p: nucleus mass, default 1.0 (all).
            seed: the draw key, an int.
            chunk: prefill in pieces of this many slots, default 0 (one call).
            eos: optional token id that ends a row.
            version: the PolicyVersion of ``params``, tagged on every rollout.
            logits_out: optional dict; entry b becomes the list of the logits [V] row b's tokens were
                drawn from, on the host (``truestar rlpair --rollout`` checks them on another machine).
            row_ids: optional int per prompt, the row each draw is keyed by (default 0, 1, ...): a pool
                that splits one batch over several samplers passes each prompt's index in the whole
                batch, so a prompt draws the same tokens whichever sampler runs it.
        Returns:
            one Rollout per prompt.
        """
        prompts = [torch.as_tensor(np.asarray(p), dtype=torch.long) for p in prompts]
        keys = list(range(len(prompts))) if row_ids is None else [int(i) for i in row_ids]
        if len(keys) != len(prompts):
            raise ValueError(f"[TS023] {len(keys)} row_ids for {len(prompts)} prompts")
        info = {}

        def pick(b, j, lg):
            got = draw_token(lg, temperature, top_k, top_p, seed, keys[b], j)
            info.setdefault(b, []).append(got)
            if logits_out is not None:
                logits_out.setdefault(b, []).append(lg)
            return got[0]

        res = self._run(params, prompts, [steps] * len(prompts), pick, chunk, eos=eos)
        out = []
        for b, p in enumerate(prompts):
            rt = res["routes"][b] if res["routes"] is not None else None
            n = len(info.get(b, []))
            if rt is not None:
                rt = rt[:, :len(p) + n - 1].numpy()
            out.append(make_rollout(p, info.get(b, []), self.model.vocab, temperature, version, rt))
        return out

    def _run(self, params, prompts, steps: Sequence[int], feed: Callable, chunk: int, eos=None,
             keep_logits: bool = False):
        """Prefill the left padded prompts, then decode in lockstep; ``feed(row, j, logits)`` gives the
        row's j-th token after its prompt from the logits of the slot before it."""
        from ..models.runner import positions
        B = len(prompts)
        plen = [len(p) for p in prompts]
        P = max(plen)
        G = max(steps) if steps else 0
        S = P + G
        cache = self._cache(B, max(S, 1))
        valid = torch.zeros(B, S, dtype=torch.bool)
        ids = torch.zeros(B, P, dtype=torch.long)
        for b, p in enumerate(prompts):
            ids[b, P - plen[b]:] = p
            valid[b, P - plen[b]:P] = True
        rpos = positions(valid)
        logits = [[] for _ in range(B)]
        routes = [[] for _ in range(B)] if self.routed else None
        step = self._fn("step")
        last = [None] * B
        c = chunk if chunk and chunk > 0 else P
        for s0 in range(0, P, c):
            s1 = min(P, s0 + c)
            out = step(params, self._d(ids[:, s0:s1]), self._d(torch.arange(s0, s1)), cache, self._d(valid),
                       self._d(rpos[:, s0:s1]))
            lg, cache = out[0], out[1]
            lg = lg.detach().cpu()
            rt = out[2].detach().cpu() if self.routed else None
            for b in range(B):
                lo = max(s0, P - plen[b])
                if lo >= s1:
                    continue
                if keep_logits:
                    logits[b].append(lg[b, lo - s0:])
                if self.routed:
                    routes[b].append(rt[:, b, lo - s0:])
                if s1 == P:
                    last[b] = lg[b, -1]
        made = [0] * B
        alive = [steps[b] > 0 for b in range(B)]
        nxt = [None] * B
        for b in range(B):
            if alive[b]:
                nxt[b] = feed(b, 0, last[b])
                made[b] = 1
                if eos is not None and nxt[b] == eos:
                    alive[b] = False
        for g in range(G):
            # rows whose token g exists and whose output is needed (to pick token g + 1, or kept)
            run = [b for b in range(B) if alive[b] and made[b] == g + 1 and (made[b] < steps[b] or keep_logits)]
            if not run:
                break
            slot = P + g
            tok = torch.zeros(B, 1, dtype=torch.long)
            rp = torch.zeros(B, 1, dtype=torch.long)
            for b in run:
                tok[b, 0] = nxt[b]
                valid[b, slot] = True
                rp[b, 0] = plen[b] + g
            out = step(params, self._d(tok), self._d(torch.tensor([slot])), cache, self._d(valid), self._d(rp))
            lg, cache = out[0], out[1]
            lg = lg.detach().cpu()
            rt = out[2].detach().cpu() if self.routed else None
            for b in run:
                if keep_logits:
                    logits[b].append(lg[b])
                if self.routed:
                    routes[b].append(rt[:, b])
                if made[b] < steps[b]:
                    nxt[b] = feed(b, made[b], lg[b, 0])
                    made[b] += 1
                    if eos is not None and nxt[b] == eos:
                        alive[b] = False
        res = {"logits": None, "routes": None}
        if keep_logits:
            res["logits"] = [torch.cat(x, dim=0) for x in logits]
        if self.routed:
            res["routes"] = [torch.cat(x, dim=1) for x in routes]
        return res


def with_fields(model, **changes):
    """A copy of a ``truestar.nn`` layer (for example a DecoderLM) with some fields changed; the
    parameter tree is unchanged when the changed fields add no parameters."""
    return model.__class__(**{**{f: getattr(model, f) for f in model.__dataclass_fields__}, **changes})


def draw_token(lg: torch.Tensor, temperature: float, top_k: int, top_p: float, seed: int, row: int, step: int):
    """One keyed draw from a row's logits [V]: (token, its logprob under the mask, the mask or None).
    Shared by every sampler (``PolicyModel.generate``, ``tp.tp_generate``), so equal logits draw equal
    tokens with equal logprobs."""
    x = lg.double().numpy()
    m = SP.sampling_mask(x, temperature, top_k, top_p) if temperature > 0 else _greedy_mask(x)
    t = SP.draw(x, m, temperature, seed, row, step)
    lp = SP.policy_logprobs(x[None, :], [t], temperature if temperature > 0 else 1.0,
                            None if m is None else m[None, :])[0]
    return t, lp, m


def make_rollout(prompt, got, vocab: int, temperature: float, version, routes=None) -> "Rollout":
    """A Rollout from a prompt and its draws (``draw_token`` results in order)."""
    p = torch.as_tensor(np.asarray(prompt), dtype=torch.long)
    toks = np.array([t for t, _, _ in got], dtype=np.int64)
    lps = np.array([lp for _, lp, _ in got], dtype=np.float64)
    ms = [m for _, _, m in got]
    masks = None
    if any(m is not None for m in ms):
        masks = SP.pack_mask(np.stack([np.ones(vocab, bool) if m is None else m for m in ms]))
    return Rollout(p.numpy().astype(np.int64), toks, lps, masks, routes, version,
                   temperature if temperature > 0 else 1.0)


def _greedy_mask(x: np.ndarray) -> np.ndarray:
    m = np.zeros(x.shape[0], dtype=bool)
    m[int(np.argmax(x))] = True
    return m


def _dev(t: torch.Tensor, device: str) -> torch.Tensor:
    return t if device == "cpu" else t.to(device)


def _right_padded(rows):
    rows = [torch.as_tensor(np.asarray(r), dtype=torch.long) for r in rows]
    T = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), T, dtype=torch.long)
    for b, r in enumerate(rows):
        ids[b, :len(r)] = r
    return ids, T
