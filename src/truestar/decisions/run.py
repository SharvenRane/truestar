"""Certified predictions: plain run, shadow runs, certificate, float64 recompute of fragile rows."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from .core import Certificate, Decisions, Item, certify_shadow, state_sha, tensor_sha
from .shadow import Perturb, float64_run


def scores_of(out: Any) -> torch.Tensor:
    """The score tensor of a model output: ``.logits`` when present, a tensor, or the first tensor
    of a tuple or list (or ``out["logits"]`` for a dict).

    Args:
        out: the model output.

    Returns:
        the score tensor. Raises TypeError when none is found.
    """
    if isinstance(out, torch.Tensor):
        return out
    lg = getattr(out, "logits", None)
    if isinstance(lg, torch.Tensor):
        return lg
    if isinstance(out, dict) and isinstance(out.get("logits"), torch.Tensor):
        return out["logits"]
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"decisions: [TS023] cannot find scores in a {type(out).__name__}; pass scores=")


Key = Union[int, str]  # a positional index or a keyword name


def _tensors(obj: Any) -> List[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (list, tuple)):
        return [t for x in obj for t in _tensors(x)]
    if isinstance(obj, dict):
        return [t for x in obj.values() for t in _tensors(x)]
    return []


def _batch_plan(args: Tuple, kwargs: Dict[str, Any], batch_args: Sequence[Key],
                unbatched_args: Sequence[Key]) -> int:
    """Check the declared batch layout and return B, the batch size.

    Every argument named in ``batch_args`` (positional index or keyword name) must be a tensor
    with leading dim B (B from the first of them). Every other argument holding a tensor with
    leading dim B must be named in ``unbatched_args``: an undeclared one could be batched (a per row
    mask, cut with the rows) or not (a table, passed whole), and guessing either way gave wrong
    "exact" decisions, so it is refused and the caller names it."""
    batch_args = list(batch_args)
    if not batch_args:
        raise ValueError("decisions: [TS023] batch_args must name at least one batched input")
    items = {i: a for i, a in enumerate(args)}
    items.update(kwargs)
    for k in batch_args:
        if k not in items:
            raise ValueError(f"decisions: [TS023] batch_args names {k!r}, which is not an argument of this call")
        if not isinstance(items[k], torch.Tensor) or not items[k].dim():
            raise ValueError(f"decisions: [TS023] batched argument {k!r} must be a tensor with a batch dim")
    B = items[batch_args[0]].shape[0]
    for k in batch_args:
        if items[k].shape[0] != B:
            raise ValueError(f"decisions: [TS023] batched argument {k!r} has leading dim {items[k].shape[0]}, not {B}")
    declared = set(batch_args) | set(unbatched_args)
    for k, v in items.items():
        if k in declared:
            continue
        if any(t.dim() and t.shape[0] == B for t in _tensors(v)):
            where = f"args[{k}]" if isinstance(k, int) else f"keyword {k!r}"
            raise ValueError(f"decisions: [TS023] {where} holds a tensor with leading dim {B} (the batch size) and is not "
                             f"declared: name it in batch_args (cut with the rows, like a mask) or in "
                             f"unbatched_args (passed whole, like a table)")
    return B


def _rows_of(args: Tuple, kwargs: Dict[str, Any], rows: torch.Tensor,
             batch_args: Sequence[Key]) -> Tuple[Tuple, Dict[str, Any]]:
    """The inputs restricted to ``rows`` of the batch: every declared batched argument is cut,
    everything else passes whole (``_batch_plan`` has checked the declaration)."""
    def cut(t):
        return t.index_select(0, rows.to(t.device))
    sub_args = tuple(cut(a) if i in batch_args else a for i, a in enumerate(args))
    sub_kwargs = {k: (cut(v) if k in batch_args else v) for k, v in kwargs.items()}
    return sub_args, sub_kwargs


def _hash_into(h, obj) -> None:
    if isinstance(obj, torch.Tensor):
        h.update(b"T" + tensor_sha(obj).encode())
    elif isinstance(obj, (list, tuple)):
        h.update(f"S{type(obj).__name__}{len(obj)}".encode())
        for x in obj:
            _hash_into(h, x)
    elif isinstance(obj, dict):
        h.update(f"D{len(obj)}".encode())
        for k in sorted(obj, key=str):
            h.update(b"K" + str(k).encode())
            _hash_into(h, obj[k])
    else:
        h.update(b"V" + f"{type(obj).__name__}:{obj!r}".encode())


def _input_sha(args, kwargs) -> str:
    import hashlib
    h = hashlib.sha256()
    _hash_into(h, tuple(args))
    _hash_into(h, dict(kwargs))
    return h.hexdigest()


@dataclass
class CertifiedPrediction:
    """Result of :func:`run`.

    ``decisions``: final decisions, shape of the scores without the last dim: recomputed rows
    equal the float64 decision exactly, certified rows equal it with probability at least
    1 - alpha under the stochastic rounding model; ``plain``: the
    working precision decisions; ``test``: the shadow test per row; ``recomputed``: batch entries
    recomputed in float64; ``certificate``; ``seconds``: wall time per phase.

    Args:
        decisions: final decisions, scores shape without the last dim.
        plain: working precision decisions, same shape.
        scores: the plain run's score tensor.
        test: the shadow test per row (:class:`~truestar.decisions.core.Decisions`).
        recomputed: batch entries recomputed in float64.
        certificate: the :class:`~truestar.decisions.core.Certificate`.
        seconds: wall time in seconds per phase (``plain``, ``shadow``, ``recompute``).
    """

    decisions: torch.Tensor
    plain: torch.Tensor
    scores: torch.Tensor
    test: Decisions
    recomputed: List[int]
    certificate: Certificate
    seconds: Dict[str, float] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        """Share of decisions certified without a float64 recompute."""
        return self.test.rate

    @property
    def caught(self) -> int:
        """Decisions where the plain run disagreed with float64 and the recompute fixed it."""
        return int((self.decisions != self.plain).sum())


MIN_SAMPLES = 8  # the 1B run: with 4 shadows one rival had zero spread and a real error


def run(model: nn.Module, args: Tuple, kwargs: Optional[Dict[str, Any]] = None, samples: int = 16,
        alpha: float = 1e-3, seed: int = 0, scores: Callable[[Any], torch.Tensor] = scores_of,
        recompute: bool = True, lam: Optional[float] = None, batch_args: Sequence[Key] = (0,),
        unbatched_args: Sequence[Key] = ()) -> CertifiedPrediction:
    """Run ``model(*args, **kwargs)`` and certify every arg max decision of its scores.

    1. Plain run in the model's own dtype. 2. ``samples`` shadow runs under
    :class:`~truestar.decisions.shadow.Perturb`. 3. :func:`~truestar.decisions.core.certify_shadow`.
    4. With ``recompute``, every batch entry holding a fragile decision is rerun in float64
    (streamed, :func:`~truestar.decisions.shadow.float64_run`) and its decisions replaced by the
    float64 ones. ``batch_args`` names the batched inputs (positional indices or keyword names,
    default ``args[0]``); they are cut to the fragile rows for the recompute. Any other input that
    holds a tensor with leading dim B must be named in ``unbatched_args`` (passed whole), or the
    call is refused before any run. The recompute's scores must have exactly one row per fragile
    row with the plain scores' trailing shape, or the call raises instead of returning a decision
    computed from mismatched rows. If no op was perturbed (nothing went through aten dispatch),
    nothing is certified.

    Args:
        model: the module, in its working dtype.
        args: positional inputs.
        kwargs: keyword inputs, or None.
        samples: number of shadow runs (at least 8, else ValueError).
        alpha: two sided error level of the shadow test.
        seed: seed of the shadow run generators.
        scores: function from the model output to the score tensor.
        recompute: rerun batch entries with a fragile decision in float64.
        lam: multiple of sigma to clear; overrides the value from ``alpha`` when given.
        batch_args: positional indices or keyword names of the batched inputs.
        unbatched_args: inputs with leading dim B that are passed whole.

    Returns:
        :class:`CertifiedPrediction`. Raises ValueError on an undeclared batch layout or a recompute
        whose scores do not match the fragile rows.
    """
    kwargs = kwargs or {}
    B_in = _batch_plan(args, kwargs, batch_args, unbatched_args)
    if samples < MIN_SAMPLES:
        raise ValueError(f"decisions: [TS023] samples={samples} is below {MIN_SAMPLES}: with fewer shadow runs the spread "
                         "estimate is unreliable (docs/DECISIONS.md)")
    t = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        plain_scores = scores(model(*args, **kwargs)).detach()
    t["plain"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    shadows = []
    perturbed = 0
    for s in range(samples):
        g = torch.Generator().manual_seed(seed * 1000003 + s)
        with torch.no_grad(), Perturb(g) as p:
            shadows.append(scores(model(*args, **kwargs)).detach())
        perturbed += sum(p.counts.values())
    t["shadow"] = time.perf_counter() - t0
    test = certify_shadow(plain_scores, shadows, alpha=alpha, lam=lam)
    if perturbed == 0:
        # no op went through aten dispatch: the shadows are not evidence, certify nothing
        test.certified = torch.zeros_like(test.certified)
        test.method = "shadow (no op perturbed: nothing certified)"
    lead = plain_scores.shape[:-1]
    B = lead[0] if len(lead) else 1
    if B != B_in:
        raise ValueError(f"decisions: [TS023] the scores' leading dim {B} is not the batch size {B_in} of the batched inputs")
    per = max(1, test.decision.numel() // max(1, B))
    final = test.decision.clone()
    kinds = ["probable" if bool(c) else "fragile" for c in test.certified]
    recomputed: List[int] = []
    t0 = time.perf_counter()
    if recompute and not bool(test.certified.all()):
        bad = torch.unique(torch.nonzero(~test.certified)[:, 0] // per)
        recomputed = [int(b) for b in bad]
        # only the batch argument (and named batch keywords) are cut to the fragile rows: slicing every
        # tensor whose first dim equals B also cut a non batch table and gave a wrong exact decision
        #
        sub_args, sub_kwargs = _rows_of(args, kwargs, bad, batch_args)
        z64 = scores(float64_run(model, sub_args, sub_kwargs))
        want = (len(recomputed),) + tuple(plain_scores.shape[1:])
        if tuple(z64.shape) != want:
            # a batched input left whole broadcasts against the cut rows: never return decisions
            # from such scores
            raise ValueError(f"decisions: [TS023] the float64 recompute of {len(recomputed)} rows returned scores of shape "
                             f"{tuple(z64.shape)}, not {want}: an input is batched but not named in batch_args")
        z64 = z64.reshape(len(recomputed), per, -1)
        d64 = torch.argmax(z64, dim=-1)
        for j, b in enumerate(recomputed):
            final[b * per:(b + 1) * per] = d64[j].to(final.device)
            for r in range(b * per, (b + 1) * per):
                kinds[r] = "exact"
    t["recompute"] = time.perf_counter() - t0
    items = []
    for r in range(final.numel()):
        idx = list(torch.unravel_index(torch.tensor(r), lead)) if len(lead) else []
        items.append(Item([int(x) for x in idx], int(final[r]), int(test.rival[r]), float(test.gap[r]),
                          float(test.bound[r]), kinds[r], int(test.decision[r])))
    n = final.numel()
    summary = {"decisions": n, "certified": int(test.certified.sum()), "rate": test.rate,
               "recomputed_rows": len(recomputed), "fragile_left": kinds.count("fragile"),
               "caught_flips": int((final != test.decision).sum())}
    cert = Certificate(state_sha(model), _input_sha(args, kwargs), str(plain_scores.dtype).replace("torch.", ""),
                       {"test": test.method, "perturbed_ops": perturbed, "samples": samples, "alpha": alpha, "lambda": test.lam,
                        "seed": seed, "recompute": "float64" if recompute else "none"},
                       items, summary)
    return CertifiedPrediction(final.reshape(lead), test.decision.reshape(lead), plain_scores, test,
                               recomputed, cert, t)


@dataclass
class AuditSample:
    """Result of :func:`audit`: ``rows`` (batch entries audited, sorted), the certified run on
    them (``result``), and ``flips``: audited rows whose plain working precision decision differed
    from the float64 one somewhere (each caught by the recompute).

    Args:
        rows: audited batch entries, sorted.
        result: the :class:`CertifiedPrediction` on those rows.
        batch: batch size B of the full input.
    """

    rows: List[int]
    result: CertifiedPrediction
    batch: int

    @property
    def flips(self) -> int:
        """Decisions in the sample where the plain run disagreed with float64."""
        return self.result.caught


def audit(model: nn.Module, args: Tuple, kwargs: Optional[Dict[str, Any]] = None, rate: float = 0.05,
          seed: int = 0, batch_args: Sequence[Key] = (0,), unbatched_args: Sequence[Key] = (),
          **run_kwargs) -> AuditSample:
    """Opt in sampled audit mode (the 0.3 default way to use decision certificates): certify a
    random share ``rate`` of the batch entries (at least one) with :func:`run` and leave the rest
    alone. ``batch_args`` and ``unbatched_args`` declare the inputs as in :func:`run`; the declared
    batched inputs are cut to the sampled rows. A decision certificate costs many plain runs
    (docs/DECISIONS.md, data cert_tinyllama_bf16_v3.json; GPU cost comes from the 0.3 bench pass),
    so serving every request this way is not the intended use; a sample tracks how often working
    precision flips decisions against float64.

    Args:
        model: the module, in its working dtype.
        args: positional inputs of the full batch.
        kwargs: keyword inputs, or None.
        rate: share of batch entries to audit, in (0, 1] (ValueError otherwise).
        seed: seed of the row sample and of the shadow runs.
        batch_args: positional indices or keyword names of the batched inputs.
        unbatched_args: inputs with leading dim B that are passed whole.
        run_kwargs: further keyword arguments passed to :func:`run`.

    Returns:
        :class:`AuditSample`; its certificate's ``method["audit"]`` records rate, rows and batch.
    """
    kwargs = kwargs or {}
    if not 0.0 < rate <= 1.0:
        raise ValueError(f"decisions: [TS023] audit rate {rate} must be in (0, 1]")
    B = _batch_plan(args, kwargs, batch_args, unbatched_args)
    k = max(1, int(round(rate * B)))
    g = torch.Generator().manual_seed(seed)
    rows = sorted(int(i) for i in torch.randperm(B, generator=g)[:k])
    idx = torch.tensor(rows)
    sub_args, sub_kwargs = _rows_of(args, kwargs, idx, batch_args)
    # inside the sample an unbatched input of size B no longer matches the new batch size k; the
    # declaration carries over unchanged
    res = run(model, sub_args, sub_kwargs, seed=seed, batch_args=batch_args, unbatched_args=unbatched_args,
              **run_kwargs)
    res.certificate.method["audit"] = {"rate": rate, "rows": rows, "batch": B}
    return AuditSample(rows, res, B)
