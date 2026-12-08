"""Speculative decoding whose tokens are bitwise those of plain greedy decoding.

    from truestar import specdec as SD
    inv = SD.check_rows(target, prompt, cache, rows=k + 1)       # TS706, or TS705 when it fails
    toks, stats = SD.speculative(target, draft, prompt, steps, k, target_cache, draft_cache)

A small draft model proposes ``k`` tokens; the target model checks them in one call over ``k + 1``
query rows and keeps the longest prefix it agrees with, plus its own next token. In exact arithmetic
the kept tokens are the target's greedy tokens. In floating point they are only if the target's
logits for a row do not depend on how many query rows the call has: a kernel that splits or tiles
its reduction by the row count gives the verify call other bits than the one row decode, an argmax
near a tie flips, and the output changes (arXiv 2510.22876, 2607.17283, 2609.15504 measure this).

``check_rows`` runs the target both ways on the same prefix (``rows`` tokens as one call, then the
same tokens one at a time) and compares logits and caches bitwise: TS706 when they are equal, TS705
when they are not (the first row and the largest difference are named). With a row invariant target
(Truestar deterministic mode: no split K, and per row reductions over keys, docs/PREFIX_CHECK.md)
``speculative`` returns bitwise the tokens of ``greedy``; the same ties break the same way because
the same logits reach the same argmax.

Steps are dense cache callables ``step(ids [B, T], pos [T], kc, vc) -> (logits [B, T, V], kc, vc)``
(examples/llama_paged_decode.py), whose cache rows beyond the current position are masked by
position: a rejected draft token's K and V stay in the cache, masked, until a later token at that
position overwrites them. Batch size 1 (each sequence keeps its own count of accepted tokens).

Limits: greedy only. Speculative *sampling* (Leviathan et al. 2023, Chen et al. 2023) keeps the
target's distribution, not its samples: the accept test draws extra random numbers, so even with a
fixed seed the sampled tokens are not those of plain sampling. A keyed sampler (one random number
per position, drawn from the position and a key) would make the accepted tokens equal to plain
keyed sampling; not done here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch

Step = Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass
class RowCheck:
    """The result of ``check_rows``.

    Args:
        invariant: True when the logits and both caches were bitwise equal both ways.
        rows: the rows fed as one call.
        first_row: the first row whose logits differ, None when invariant.
        max_abs: the largest absolute logit difference.
        codes: ``["TS706"]`` when invariant, else ``["TS705"]``.
    """

    invariant: bool
    rows: int
    first_row: Optional[int]
    max_abs: float
    codes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """The fields as a JSON ready dict."""
        return {"invariant": self.invariant, "rows": self.rows, "first_row": self.first_row,
                "max_abs": self.max_abs, "codes": self.codes}


def _pos(lo: int, hi: int, device) -> torch.Tensor:
    return torch.arange(lo, hi, device=device)


def check_rows(step: Step, prompt: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, rows: int,
               tokens: Optional[torch.Tensor] = None) -> RowCheck:
    """Prefill ``prompt``, then feed ``rows`` tokens as one call and one at a time from the same cache;
    compare the logits and the caches bitwise. The caches passed in are not changed.

    Args:
        step: the target step, ``step(ids [B, T], pos [T], kc, vc) -> (logits [B, T, V], kc, vc)``.
        prompt: int64 ids [B, T0].
        kc: the K cache before the prompt.
        vc: the V cache before the prompt.
        rows: tokens fed after the prompt.
        tokens: ids [B, rows] to feed; None repeats the reversed prompt.
    """
    dev = kc.device
    t0 = prompt.shape[1]
    _, k0, v0 = step(prompt.to(dev), _pos(0, t0, dev), kc.clone(), vc.clone())
    if tokens is None:              # any valid tokens: the check is about the rows, not the text
        tokens = prompt.flip(1).repeat(1, -(-rows // t0))[:, :rows]
    tokens = tokens.to(dev)
    many, km, vm = step(tokens, _pos(t0, t0 + rows, dev), k0.clone(), v0.clone())
    k1, v1, one = k0.clone(), v0.clone(), []
    for r in range(rows):
        lg, k1, v1 = step(tokens[:, r:r + 1], _pos(t0 + r, t0 + r + 1, dev), k1, v1)
        one.append(lg)
    one = torch.cat(one, 1)
    diff = (many.double() - one.double()).abs()
    same = torch.equal(many, one) and torch.equal(km, k1) and torch.equal(vm, v1)
    first = None
    if not same:
        bad = torch.nonzero(diff.amax(dim=(0, 2)) > 0)
        first = int(bad[0]) if len(bad) else 0
    return RowCheck(same, rows, first, diff.max().item(), ["TS706" if same else "TS705"])


def greedy(step: Step, prompt: torch.Tensor, steps: int, kc: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
    """Plain greedy decoding: ``steps`` new tokens [B, steps].

    Args:
        step: ``step(ids [B, T], pos [T], kc, vc) -> (logits [B, T, V], kc, vc)``.
        prompt: int64 ids [B, T0].
        steps: new tokens to generate (at least 1).
        kc: the K cache; passed to ``step``, which may update it in place.
        vc: the V cache.
    """
    dev = kc.device
    t0 = prompt.shape[1]
    lg, kc, vc = step(prompt.to(dev), _pos(0, t0, dev), kc, vc)
    nxt = lg[:, -1].argmax(-1)
    out = [nxt]
    for s in range(1, steps):
        lg, kc, vc = step(nxt[:, None], _pos(t0 + s - 1, t0 + s, dev), kc, vc)
        nxt = lg[:, -1].argmax(-1)
        out.append(nxt)
    return torch.stack(out, 1)


def speculative(target: Step, draft: Step, prompt: torch.Tensor, steps: int, k: int,
                tk: torch.Tensor, tv: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
                verify: Optional[Step] = None) -> Tuple[torch.Tensor, Dict]:
    """Greedy speculative decoding, batch 1: ``steps`` new tokens and statistics.

    ``verify`` is the target called with ``k + 1`` rows (default ``target``; a separately graphed
    callable for that shape is the fast path). Per round: the draft proposes ``d1..dk`` from the
    last token ``x``; the target scores ``[x, d1..dk]``; ``n`` proposals agree with its argmax and the
    round emits ``n + 1`` target tokens.

    Args:
        target: the target step.
        draft: the draft step.
        prompt: int64 ids [1, T0].
        steps: new tokens to return.
        k: draft proposals per round.
        tk: the target's K cache.
        tv: the target's V cache.
        dk: the draft's K cache.
        dv: the draft's V cache.
        verify: the target step for the ``k + 1`` row call; None uses ``target``.

    Returns:
        (tokens [1, steps], ``{"rounds", "accepted", "proposed", "acceptance", "tokens_per_round"}``).

    Raises:
        ValueError: a batch other than 1.
    """
    if prompt.shape[0] != 1:
        raise ValueError("[TS023] speculative(): batch 1 only")
    verify = verify or target
    dev = tk.device
    t0 = prompt.shape[1]
    p = prompt.to(dev)
    lg, tk, tv = target(p, _pos(0, t0, dev), tk, tv)
    _, dk, dv = draft(p, _pos(0, t0, dev), dk, dv)
    x = lg[:, -1].argmax(-1)                     # the first new token, at position t0
    out: List[torch.Tensor] = [x]
    pos = t0                                     # position of x (not yet in either cache)
    rounds = accepted = 0
    dpending: Optional[torch.Tensor] = None      # a draft token the draft cache still lacks
    while len(out) < steps:
        props = []
        if dpending is not None:                 # all k accepted last round: feed d_k first
            _, dk, dv = draft(dpending[:, None], _pos(pos - 1, pos, dev), dk, dv)
            dpending = None
        y = x
        for i in range(k):
            dl, dk, dv = draft(y[:, None], _pos(pos + i, pos + i + 1, dev), dk, dv)
            y = dl[:, -1].argmax(-1)
            props.append(y)
        cand = torch.stack([x] + props, 1)       # [1, k + 1]
        vl, tk, tv = verify(cand, _pos(pos, pos + k + 1, dev), tk, tv)
        g = vl[0].argmax(-1)                     # target tokens after each row
        d = torch.stack(props, 1)[0]
        agree = (d == g[:k]).int()
        n = int(agree.cumprod(0).sum())
        rounds += 1
        accepted += n
        new = g[: n + 1]
        out.extend(new[i:i + 1] for i in range(len(new)))
        if n == k:
            dpending = d[k - 1:k]
        x = new[-1:]
        pos += n + 1
    toks = torch.cat(out)[:steps][None]
    return toks, {"rounds": rounds, "accepted": accepted, "proposed": rounds * k,
                  "acceptance": accepted / max(1, rounds * k), "tokens_per_round": (steps - 1) / max(1, rounds)}


@dataclass
class CertifyStats:
    """What ``certified_greedy`` did.

    Args:
        windows: exact verify calls after the prefill.
        proposed: fast path tokens offered for certification.
        accepted: of those, the ones the exact path agreed with.
        agreement: accepted / proposed (1.0 when nothing was proposed).
        rejected_windows: windows with at least one refused proposal (their rows were rolled back).
        rows_rolled_back: cache rows restored after a refusal.
        fast_calls: one row calls of the fast path.
        exact_calls: calls of the exact path, the prefill included.
    """

    windows: int = 0
    proposed: int = 0
    accepted: int = 0
    agreement: float = 1.0
    rejected_windows: int = 0
    rows_rolled_back: int = 0
    fast_calls: int = 0
    exact_calls: int = 0

    def to_dict(self) -> Dict:
        """The fields as a JSON ready dict."""
        return dict(self.__dict__)


def certified_greedy(fast: Step, exact: Step, prompt: torch.Tensor, steps: int, window: int,
                     kc: torch.Tensor, vc: torch.Tensor, *, logits: bool = False,
                     check: bool = False) -> Tuple:
    """Greedy decoding by the exact path, sped up by a fast path that guesses ahead: batch 1,
    ``steps`` new tokens [1, steps], bitwise the tokens and the cache of ``greedy(exact, ...)``.

    Both paths are steps of the same model over one shared dense cache [L, 1, HKV, S, HD] (rows by
    position on dim 3): ``exact`` is the program whose bits are the contract (``same_bits=True`` or
    deterministic), ``fast`` is any cheaper compile of it (TF32, split K, vendor kernels). Per window
    of ``w = window`` positions (fewer only where the cache ends) starting at the last emitted token
    ``x``:

    1. the rows the window may write are copied aside;
    2. the fast path decodes ``w - 1`` guesses one row at a time from ``x`` (writing its own K and V);
    3. the exact path runs once over the ``w`` rows ``[x, guesses]``, writing exact K and V over every
       fast row, and its argmax per row is the exact greedy token after that row;
    4. the guesses the exact path agrees with, in order, are kept with its next token; rows after the
       last kept one are restored from the copy (rollback), so the cache never holds a fast bit or a
       refused token. The last window may run past ``steps``: the tokens past it are dropped and
       their rows restored the same way.

    Every exact call after the prefill has ``window`` rows and every fast call one, so a caller that
    replays CUDA graphs needs one graph per path (plus the prefill's).

    The exact tokens and rows are the ones one row decoding gives only when the exact step is row
    invariant (its bits for a row do not depend on how many rows the call has; ``check_rows``,
    TS706). ``check=True`` runs ``check_rows`` at ``window`` rows on a copy of the cache first and
    refuses a variant step (TS705). The fast path's bits never reach an output: it only decides how
    many rows each exact call covers, so a fast path that is wrong everywhere costs speed, never bits.
    A step that returns new caches may rewrite any row (the exact call starts from the cache before
    the guesses); a step that updates the cache in place must write its own rows only, as a compiled
    dense step's ``index_copy`` does.

    Args:
        fast: the guessing step, ``step(ids [1, T], pos [T], kc, vc) -> (logits, kc, vc)``.
        exact: the certifying step, same signature; called with the prompt, then with ``window`` rows.
        prompt: int64 ids [1, T0].
        steps: new tokens to return (at least 1).
        window: rows per exact call (1 is plain exact greedy decoding).
        kc: the K cache (zero or any fill past the prompt); steps may update it in place.
        vc: the V cache.
        logits: also return the exact logits of every emitted token [1, steps, V] (the rows plain
            greedy decoding computes, for consumers of log probabilities).
        check: run ``check_rows`` first and refuse a row variant exact step.

    Returns:
        (tokens [1, steps], K cache, V cache, CertifyStats), plus the logits when ``logits=True``.
        The caches hold rows [0, T0 + steps - 1) as plain greedy decoding leaves them and every other
        row as it was passed in.

    Raises:
        ValueError: TS023 for a batch other than 1, a window below 1 or a cache too short; TS705 when
            ``check=True`` finds the exact step row variant.
    """
    if prompt.shape[0] != 1:
        raise ValueError("[TS023] certified_greedy(): batch 1 only")
    if window < 1 or steps < 1:
        raise ValueError(f"[TS023] certified_greedy(): window {window} and steps {steps} must be at least 1")
    dev = kc.device
    t0 = prompt.shape[1]
    if t0 + steps - 1 > kc.shape[3]:
        raise ValueError(f"[TS023] certified_greedy(): the cache holds {kc.shape[3]} positions, the prompt and "
                         f"{steps} tokens need {t0 + steps - 1}")
    if check and window > 1:
        r = check_rows(exact, prompt, kc.clone(), vc.clone(), rows=window)
        if not r.invariant:
            raise ValueError(f"[TS705] certified_greedy(): the exact step is not row invariant at {window} rows "
                             f"(first row {r.first_row}, largest logit difference {r.max_abs:.3g}); its window "
                             "would not give the tokens of one row decoding")
    st = CertifyStats()
    p = prompt.to(dev)
    lg, kc, vc = exact(p, _pos(0, t0, dev), kc, vc)
    st.exact_calls += 1
    x = lg[:, -1].argmax(-1)
    out: List[torch.Tensor] = [x]
    rows: List[torch.Tensor] = [lg[:, -1].clone()] if logits else []     # a graph may reuse its outputs
    pos = t0                                     # position of x (not yet in the cache)
    end = t0 + steps - 1                         # rows plain greedy decoding leaves filled
    while len(out) < steps:
        w = min(window, kc.shape[3] - pos)
        keep_k = kc[:, :, :, pos:pos + w].clone()
        keep_v = vc[:, :, :, pos:pos + w].clone()
        guesses = []
        fk, fv, y = kc, vc, x
        for i in range(w - 1):
            fl, fk, fv = fast(y[:, None], _pos(pos + i, pos + i + 1, dev), fk, fv)
            y = fl[:, -1].argmax(-1)
            guesses.append(y)
        st.fast_calls += w - 1
        cand = torch.stack([x] + guesses, 1)     # [1, w]
        # the exact call starts from the cache as it was before the guesses (the same buffer when the steps
        # update it in place): a fast path that rewrote other rows could not leak into it
        vl, kc, vc = exact(cand, _pos(pos, pos + w, dev), kc, vc)
        st.exact_calls += 1
        st.windows += 1
        g = vl[0].argmax(-1)                     # exact token after each row
        if w > 1:
            agree = (torch.stack(guesses, 1)[0] == g[:w - 1]).int()
            n = int(agree.cumprod(0).sum())
        else:
            n = 0
        st.proposed += w - 1
        st.accepted += n
        if n + 1 < w:
            st.rejected_windows += 1
            st.rows_rolled_back += w - n - 1
        take = min(n + 1, steps - len(out))      # tokens past ``steps`` are dropped
        cut = min(pos + n + 1, end) - pos        # rows kept: accepted ones the plain decode also fills
        if cut < w:                              # refused guesses and rows past the end: back as they were
            kc[:, :, :, pos + cut:pos + w] = keep_k[:, :, :, cut:]
            vc[:, :, :, pos + cut:pos + w] = keep_v[:, :, :, cut:]
        out.extend(g[i:i + 1] for i in range(take))
        if logits:
            rows.extend(vl[:, i].clone() for i in range(take))
        x = g[n:n + 1]
        pos += n + 1
    st.agreement = st.accepted / st.proposed if st.proposed else 1.0
    toks = torch.cat(out)[None]
    if logits:
        return toks, kc, vc, st, torch.stack(rows, 1)
    return toks, kc, vc, st
