"""Decision certificates: is the arg max of these scores the one float64 arithmetic gives?

A decision (a class, a greedy token) is the arg max ``i`` of a score vector ``z``. It equals the
decision of the exact (float64) scores ``z64`` whenever every competitor ``k`` stays below ``i``
after both move by their largest possible error. Two ways to know that error are offered
(docs/DECISIONS.md):

* a **bound** per score, ``|z_k - z64_k| <= b_k`` (:func:`certify_bound`): certified when
  ``z_i - b_i > z_k + b_k`` for every ``k != i``. Exact when ``b`` is rigorous (for example
  :func:`head_bound`, the last matmul's rounding given its input).
* **shadow runs** (:func:`certify_shadow`): S runs where every op's result got a random error of one
  unit roundoff (:class:`truestar.decisions.shadow.Perturb`). For each competitor the gap
  ``D_k = z_i - z_k`` is measured in the plain run and in every shadow run; the spread of the
  shadow gaps estimates the standard deviation of the plain gap's rounding error, and the decision
  is certified when ``D_k > lambda * sigma_k + u (|z_i| + |z_k|)`` for every ``k != i`` (the last
  term is the storage rounding of the two scores in their dtype, a hard bound). ``lambda`` is the two sided
  Student t quantile with S - 1 degrees of freedom at ``alpha / (V - 1)`` (Bonferroni over every
  competitor), never below 8 (``tolerance.element_lambda``). This tier is **probable**, not
  proved: it holds under the stochastic rounding model (errors of the plain run distributed like
  those of the shadow runs, zero mean); the certify rate experiment measures how often it is wrong.

Decisions that do not certify are fragile: :func:`truestar.decisions.run` recomputes them in float64.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch

from ..tolerance import element_lambda

F64 = torch.float64
CHUNK_ELEMENTS = 1 << 22
SCORE_ROUNDOFF = {torch.float32: 2.0 ** -24, torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8}  # rows x vocabulary x samples per chunk of the shadow test


def shadow_lambda(samples: int, competitors: int, alpha: float = 1e-3) -> float:
    """Multiples of the shadow sigma a gap must clear: t quantile with ``samples - 1`` degrees of
    freedom at two sided level ``alpha / competitors``, at least 8.

    Args:
        samples: number of shadow runs S (at least 2, else ValueError).
        competitors: number of rivals the decision is tested against (Bonferroni divisor).
        alpha: two sided error level shared by all competitors.
    """
    if samples < 2:
        raise ValueError("decisions: [TS023] shadow certificates need at least 2 shadow runs")
    return element_lambda(samples - 1, max(1, competitors), alpha)


@dataclass
class Decisions:
    """Per row result of a certification test (rows are flattened leading dims).

    ``decision``: arg max of the plain scores; ``rival``: the competitor closest to flipping it
    (smallest gap minus bound); ``gap``: plain score gap to that rival; ``bound``: the error the gap
    must clear (lambda sigma for shadow, b_i + b_k for a bound); ``certified``: gap > bound for
    every competitor.

    Args:
        decision: arg max index per row.
        rival: index of the closest competitor per row.
        gap: plain score gap to the rival per row.
        bound: error the gap must clear per row.
        certified: bool per row, gap > bound for every competitor.
        method: ``"bound"``, ``"shadow"`` or ``"shadow (no spread: nothing certified)"``.
        lam: lambda used by the shadow test, None for a bound test.
    """

    decision: torch.Tensor
    rival: torch.Tensor
    gap: torch.Tensor
    bound: torch.Tensor
    certified: torch.Tensor
    method: str
    lam: Optional[float] = None

    @property
    def rate(self) -> float:
        """Share of rows certified."""
        n = self.certified.numel()
        return float(self.certified.sum()) / n if n else 1.0


def _rows(z: torch.Tensor) -> torch.Tensor:
    return z.reshape(-1, z.shape[-1])


def _top(z: torch.Tensor) -> torch.Tensor:
    return torch.argmax(z, dim=-1)


def certify_bound(scores: torch.Tensor, bound: torch.Tensor) -> Decisions:
    """Certify arg max decisions of ``scores`` [..., V] given an elementwise error bound of the same
    shape: certified when ``z_i - b_i > z_k + b_k`` for every ``k != i``.

    Args:
        scores: score tensor [..., V]; leading dims are flattened into rows.
        bound: elementwise bound on ``|z - z64|``, same shape as ``scores`` (ValueError otherwise).

    Returns:
        :class:`Decisions` with ``method="bound"``. A row with V == 1 is always certified.
    """
    z = _rows(scores).to(F64)
    b = _rows(bound).to(F64)
    if z.shape != b.shape:
        raise ValueError(f"decisions: [TS023] bound shape {tuple(bound.shape)} != scores {tuple(scores.shape)}")
    i = _top(z)
    zi = z.gather(1, i[:, None])
    bi = b.gather(1, i[:, None])
    slack = (zi - bi) - (z + b)  # > 0 for a competitor that cannot overtake
    slack.scatter_(1, i[:, None], math.inf)
    k = torch.argmin(slack, dim=1)
    gap = (zi[:, 0] - z.gather(1, k[:, None])[:, 0])
    need = bi[:, 0] + b.gather(1, k[:, None])[:, 0]
    cert = slack.gather(1, k[:, None])[:, 0] > 0
    if z.shape[1] == 1:
        cert = torch.ones_like(cert)
    return Decisions(i, k, gap, need, cert, "bound")


def certify_shadow(plain: torch.Tensor, shadows: Sequence[torch.Tensor], alpha: float = 1e-3,
                   lam: Optional[float] = None) -> Decisions:
    """Certify arg max decisions of ``plain`` [..., V] from S >= 2 shadow runs of the same shape.

    For every competitor k of the plain decision i, the shadow gaps ``z_i - z_k`` give a sample
    standard deviation sigma_k (S - 1 degrees of freedom); the decision is certified when the plain
    gap exceeds ``lam * sigma_k`` plus the storage rounding ``u (|z_i| + |z_k|)`` for every k.
    Competitors at -inf in every run are ignored. If every shadow equals the plain run bit for bit,
    nothing is certified.

    Args:
        plain: scores of the unperturbed run [..., V].
        shadows: S >= 2 perturbed runs, each the same shape as ``plain`` (ValueError otherwise).
        alpha: two sided error level passed to :func:`shadow_lambda`.
        lam: multiple of sigma to clear; overrides the value from ``alpha`` when given.

    Returns:
        :class:`Decisions` with ``method`` starting with ``"shadow"`` and ``lam`` set.
    """
    S = len(shadows)
    z0 = _rows(plain)
    V = z0.shape[1]
    lam = shadow_lambda(S, V - 1, alpha) if lam is None else float(lam)
    zs = [_rows(s) for s in shadows]
    for s in zs:
        if s.shape != z0.shape:
            raise ValueError(f"decisions: [TS023] shadow shape {tuple(s.shape)} != plain {tuple(z0.shape)}")
    N = z0.shape[0]
    u_out = SCORE_ROUNDOFF.get(z0.dtype, 0.0)
    # shadows that equal the plain run bit for bit carry no evidence (the noise never reached the
    # scores: compiled programs, custom kernels or numpy outside aten dispatch): certify nothing
    no_spread = all(torch.equal(s, z0) for s in zs)
    step = max(1, CHUNK_ELEMENTS // max(1, V * (S + 1)))
    out_i, out_k, out_gap, out_b, out_c = [], [], [], [], []
    for a in range(0, N, step):
        z = z0[a:a + step].to(F64)
        i = _top(z)
        gap0 = z.gather(1, i[:, None]) - z  # [n, V]
        g = torch.stack([(s[a:a + step].to(F64).gather(1, i[:, None]) - s[a:a + step].to(F64))
                         for s in zs])  # [S, n, V]
        sigma = g.std(dim=0, unbiased=True)
        need = lam * sigma
        if u_out:
            # the scores are stored in their dtype: each carries up to one rounding, a hard bound
            # added in full (it also covers shadow runs that never moved a score)
            need = need + u_out * (z.gather(1, i[:, None]).abs() + z.abs())
        slack = gap0 - need
        # a competitor at -inf in the plain run and every shadow (a masked vocabulary entry) can
        # never win; its gap and spread are inf and NaN, so drop it explicitly
        dead = torch.isneginf(z)
        for s_ in zs:
            dead &= torch.isneginf(s_[a:a + step])
        slack = torch.where(dead, torch.full_like(slack, math.inf), slack)
        if no_spread:
            slack = torch.full_like(slack, -math.inf)
        slack.scatter_(1, i[:, None], math.inf)
        k = torch.argmin(slack, dim=1)
        out_i.append(i)
        out_k.append(k)
        out_gap.append(gap0.gather(1, k[:, None])[:, 0])
        out_b.append(need.gather(1, k[:, None])[:, 0])
        c = slack.gather(1, k[:, None])[:, 0] > 0
        if V == 1:
            c = torch.ones_like(c)
        out_c.append(c)
    cat = torch.cat
    return Decisions(cat(out_i), cat(out_k), cat(out_gap), cat(out_b), cat(out_c),
                     "shadow (no spread: nothing certified)" if no_spread else "shadow", lam)


def head_bound(weight: torch.Tensor, hidden: torch.Tensor, out_dtype: torch.dtype,
               acc_dtype: torch.dtype = torch.float32, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Rigorous bound on ``|fl(hidden @ weight.T + bias) - (hidden @ weight.T + bias)|`` for a
    linear layer computed with ``acc_dtype`` accumulation and one rounding to ``out_dtype``, the
    input taken as given (conditional on the hidden state). Classic first order:
    ``gamma_{K+1}(u_acc) (|h| |W|^T + |bias|) + u_out |z| / (1 - u_out)``.

    Args:
        weight: linear weight [V, K].
        hidden: input to the layer [..., K].
        out_dtype: dtype the output is rounded to once.
        acc_dtype: dtype of the matmul accumulation.
        bias: optional bias [V].

    Returns:
        float64 tensor [..., V], the elementwise bound.
    """
    from .shadow import UNIT_ROUNDOFF
    K = hidden.shape[-1] + (1 if bias is not None else 0)
    ua = UNIT_ROUNDOFF[acc_dtype]
    uo = UNIT_ROUNDOFF[out_dtype]
    gamma = K * ua / (1 - K * ua)
    absum = hidden.to(F64).abs() @ weight.to(F64).abs().T
    if bias is not None:
        absum = absum + bias.to(F64).abs()
    exact = hidden.to(F64) @ weight.to(F64).T + (bias.to(F64) if bias is not None else 0.0)
    rounded_mag = exact.abs() + gamma * absum
    return gamma * absum + uo * rounded_mag / (1 - uo)


def tensor_sha(t: torch.Tensor) -> str:
    """sha256 of a tensor's raw bytes (dtype and shape are hashed too).

    Args:
        t: tensor to hash; it is detached, made contiguous and moved to the CPU first.

    Returns:
        hex digest string.
    """
    t = t.detach().contiguous().cpu()
    h = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
    flat = t.reshape(-1)
    if flat.numel():
        h.update(flat.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def state_sha(module: torch.nn.Module) -> str:
    """sha256 over every parameter and buffer of ``module`` (names, dtypes, shapes, bytes).

    Args:
        module: module whose named parameters and buffers are hashed in order.

    Returns:
        hex digest string.
    """
    h = hashlib.sha256()
    for name, t in list(module.named_parameters()) + list(module.named_buffers()):
        h.update(name.encode())
        h.update(tensor_sha(t).encode())
    return h.hexdigest()


@dataclass
class Item:
    """One decision. ``kind``: ``probable`` (the shadow test passed: equal to the float64 decision
    with probability at least 1 - alpha under the stochastic rounding model), ``exact`` (recomputed
    in float64 under the float64 guard) or ``fragile`` (neither: only when recompute is off).

    Args:
        index: position of the decision in the leading dims of the scores.
        decision: the shipped decision (class or token index).
        rival: closest competitor index.
        gap: plain score gap to the rival.
        bound: error the gap had to clear.
        kind: ``"probable"``, ``"exact"`` or ``"fragile"``.
        plain_decision: arg max of the plain run (:func:`~truestar.decisions.run` always sets it), or None.
    """

    index: List[int]
    decision: int
    rival: int
    gap: float
    bound: float
    kind: str
    plain_decision: Optional[int] = None


@dataclass
class Certificate:
    """What a certified prediction ships with: hashes of the weights and inputs, the method, one
    item per decision, and a summary. ``digest`` is an integrity checksum (sha256 of everything
    else, no key): it shows accidental change, it does not authenticate the author.

    Args:
        model_sha: :func:`state_sha` of the model.
        input_sha: hash of the inputs.
        dtype: working dtype of the model, as a string.
        method: parameters of the test (samples, alpha, lambda and so on).
        items: one :class:`Item` per decision.
        summary: counts and rates over the items.
    """

    model_sha: str
    input_sha: str
    dtype: str
    method: Dict[str, Any]
    items: List[Item] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def body(self) -> Dict[str, Any]:
        """The certificate as plain data, without the digest."""
        d = asdict(self)
        return d

    @property
    def digest(self) -> str:
        """sha256 of the canonical JSON body."""
        return hashlib.sha256(json.dumps(self.body(), sort_keys=True).encode()).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Body plus digest, ready for JSON."""
        d = self.body()
        d["digest"] = self.digest
        return d

    def save(self, path: str) -> str:
        """Write the certificate as JSON (body plus digest); returns the path.

        Args:
            path: file to write; overwritten if it exists.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1, sort_keys=True)
        return path

    @staticmethod
    def load(path: str) -> "Certificate":
        """Read a certificate written by :meth:`save` and check its digest (ValueError if changed).

        Args:
            path: JSON file written by :meth:`save`.
        """
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        dig = d.pop("digest", None)
        d["items"] = [Item(**it) for it in d.get("items", [])]
        c = Certificate(**d)
        if dig != c.digest:
            raise ValueError(f"decisions: [TS2234] certificate {path} was changed after it was written (digest mismatch)")
        return c
