"""Lean test: do a result's errors against float64 lean one way?

The size checks (kernel/verify.py, compare.py) bound how large each error is. A kernel whose errors
are all small but all on one side (truncation instead of round to nearest, round toward zero
accumulation, an exp approximation that is always low, a low precision softmax whose rounding
leans) passes them, yet that is the failure that broke low precision flash attention training
(Qiu and Yao, ICLR 2026, arXiv 2510.04212): a training run adds the same small push thousands of
times. This module measures the sign of the errors, not their size.

Statistic
---------
Each finite element gets a normalized error ``w_i = (out_i - ref_i) / den_i``, with the
denominator of the size check (``max(|ref_i|, floor * rms(ref))``), so ``w`` is in the units the
tolerance is written in. Two directions are tested:

* ``up``: ``w_i`` itself (errors lean toward plus infinity, or minus);
* ``outward``: ``w_i * sign(ref_i)`` (results lean away from zero, or toward it: truncation).

The bias is the mean ``b`` of the directed errors over the ``N`` finite elements.

Null distribution under unbiased round to nearest
-------------------------------------------------
Round to nearest is unbiased: an exact value inside a rounding interval is rounded up or down with
equal weight, and ties go to even. So each element's error has mean zero, and the mean of N of them
is zero up to sampling noise. The noise is not independent across elements, though: a row of a
softmax shares one rounded denominator, a normalization shares one rounded scale per row or
channel. Elements that share a rounded intermediate have correlated errors. The test therefore
groups elements by the indices of the dims that such a shared value depends on (a *grouping*, a
set of output dims held fixed: every row, every channel, every element), treats the G groups as
independent and the elements inside a group as arbitrarily correlated, and uses the cluster robust
standard error of the ratio mean:

    V = G / (G - 1) * sum_g (S_g - b * n_g)^2 / N^2,     t = b / sqrt(V)

where ``S_g`` is the sum of the directed errors in group g and ``n_g`` its element count. Under the
null, t follows Student's t with G - 1 degrees of freedom whenever the groups really are
independent (the usual cluster robust result), whatever the correlation inside each group. Every
grouping that may carry shared rounding is tested and the largest p value is kept, so the test is
valid as long as one of them matches the real dependence; a finer guess only costs power.

* Truestar kernels know their dependence exactly: every rounding node of the kernel IR depends on a
  set of output axes, and elements that agree on those axes share that node's rounding
  (``kernel.verify.error_groupings``).
* ``truestar check`` sees modules as black boxes, so it tests every set of dims with at least
  ``MIN_GROUPS_BLACKBOX`` groups. A rounding shared by fewer groups than that (one scale per sample
  at batch 4) is not modelled; the effect floor below bounds what it can do.

Two conditions, both required
-----------------------------
1. Significance: the largest p over the groupings is below ``ALPHA`` (1e-6, about 4.9 standard
   errors for many groups), for one direction. Two directions per output, so at most 2e-6 false
   alarms per output from noise alone.
2. Effect: ``|b|`` exceeds the effect floor, ``BIAS_FRACTION`` (1/64) of the size tolerance. A
   correct kernel can still lean by a fixed amount: a constant such as 1/sqrt(d) or the GELU
   coefficients is rounded once to float32 and that relative error, up to one unit roundoff u
   (2^-24 in float32), is shared by every element, so no grouping can tell it from bias. The
   smallest tolerance per precision divided by 64 is 3.1e-7 in float32 (5.2 u: room for five such
   shared roundings in a row), and for float16 and bfloat16 outputs (kernels compute in float32 and
   round once at the store) 0.064 of the output's unit roundoff, which no float32 constant reaches.
   Truncation to the output precision leans by about 0.72 of the unit roundoff on average (the
   discarded fraction is uniform, divided by a mantissa in [1, 2)), 11 times that floor in float16
   and bfloat16.

A strict float32 store that truncates (0.72 u) is below the float32 floor and is not caught; a
float32 kernel that leans by more than 5 u (round toward zero accumulation over a few dozen terms,
a biased exp or division approximation) is.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

ALPHA = 1e-6
BIAS_FRACTION = 1.0 / 64.0
MIN_GROUPS_BLACKBOX = 16
DEN_FLOOR = 1e-6  # the smallest denominator, as kernel.verify.SCALE_FLOOR

UP, OUTWARD = "up", "outward"


# ----------------------------------------------------------------------------- Student t tail


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz evaluation)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        num = m * (b - m) * x / ((a - 1.0 + m2) * (a + m2))
        d = 1.0 + num * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + num / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + 1.0 + m2))
        d = 1.0 + num * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + num / c
        c = c if abs(c) > tiny else tiny
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-15:
            break
    return h


def _ibeta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lead = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                    + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return lead * _betacf(a, b, x) / a
    return 1.0 - lead * _betacf(b, a, 1.0 - x) / b


def t_pvalue(t: float, df: float) -> float:
    """Two sided p value of Student's t with ``df`` degrees of freedom (normal above 1e7)."""
    if t != t:
        return 1.0
    t = abs(t)
    if math.isinf(t):
        return 0.0
    if df <= 0:
        return 1.0
    if df > 1e7:
        return math.erfc(t / math.sqrt(2.0))
    return min(1.0, _ibeta(df / 2.0, 0.5, df / (df + t * t)))


# ----------------------------------------------------------------------------- result types


@dataclass
class Lean:
    """One direction of the test on one output."""

    direction: str        # UP or OUTWARD
    mean: float           # b: mean directed error, in the units of the size check
    t: float              # at the deciding grouping (the one with the largest p)
    p: float
    groups: int           # G of the deciding grouping
    grouping: str         # its dims held fixed, for example "dims (0,)" or "every element"

    def as_dict(self):
        """The lean as a dict.

        Returns:
            The dict.
        """
        return {"direction": self.direction, "mean": self.mean, "t": self.t, "p": self.p,
                "groups": self.groups, "grouping": self.grouping}


@dataclass
class LeanResult:
    """The lean test on one output. ``fired`` lists the directions over both conditions."""

    name: str
    n: int
    floor: float
    alpha: float
    leans: List[Lean] = field(default_factory=list)
    note: str = ""

    @property
    def fired(self) -> List[Lean]:
        """The leans that are significant (p below alpha) and larger than the effect floor."""
        return [l for l in self.leans if l.p < self.alpha and abs(l.mean) > self.floor]

    @property
    def biased(self) -> bool:
        """True when any lean fired."""
        return bool(self.fired)

    def margin(self) -> float:
        """How close the output came to firing: the largest, over directions, of the smaller of
        |b| / floor and log(p) / log(alpha). Below 1 means it did not fire; a correct kernel's
        margin is the false positive headroom."""
        best = 0.0
        for l in self.leans:
            eff = abs(l.mean) / self.floor if self.floor > 0 else math.inf
            sig = (math.log(max(l.p, 1e-300)) / math.log(self.alpha)) if l.p < 1.0 else 0.0
            best = max(best, min(eff, sig))
        return best

    def describe(self) -> str:
        """The leans that fired, in words: direction, mean, t, groups and p.

        Returns:
            The text.
        """
        parts = []
        for l in self.fired:
            way = {(UP, True): "toward plus infinity", (UP, False): "toward minus infinity",
                   (OUTWARD, True): "away from zero", (OUTWARD, False): "toward zero"}[
                (l.direction, l.mean > 0)]
            parts.append(f"{self.name}: errors lean {way}, mean {l.mean:.3g} per element over {self.n} "
                         f"elements (effect floor {self.floor:.2g}), t {l.t:.3g} with {l.groups} groups "
                         f"({l.grouping}), p {l.p:.2g} < {self.alpha:.0e}")
        return "; ".join(parts)

    def as_dict(self):
        """The result as a dict, the margin included.

        Returns:
            The dict.
        """
        return {"name": self.name, "n": self.n, "floor": self.floor, "alpha": self.alpha,
                "biased": self.biased, "margin": self.margin(), "note": self.note,
                "leans": [l.as_dict() for l in self.leans]}


# ----------------------------------------------------------------------------- the test


def _as_f64(x, device=None):
    import numpy as np
    import torch
    if isinstance(x, torch.Tensor):
        t = x.detach()
        if t.device.type == "mps":
            t = t.cpu()
        t = t.to(torch.float64)
        return t if device is None else t.to(device)
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(x, dtype=np.float64)))
    return t if device is None else t.to(device)


def _label(dims: Tuple[int, ...], nd: int) -> str:
    if len(dims) == nd:
        return "every element"
    return f"dims {dims}"


def all_groupings(shape: Sequence[int], min_groups: int = MIN_GROUPS_BLACKBOX) -> List[Tuple[int, ...]]:
    """Every set of dims (held fixed) with at least ``min_groups`` groups, plus every element."""
    nd = len(shape)
    out = []
    for r in range(1, nd + 1):
        for dims in itertools.combinations(range(nd), r):
            g = 1
            for d in dims:
                g *= int(shape[d])
            if g >= min_groups or r == nd:
                out.append(dims)
    return out


def normalized_errors(out, ref, floor_frac: float, mag=None, bar=None):
    """``(w, n)``: the errors ``(out - ref) / den`` of the size check and of the lean test, as one
    float64 tensor on ``ref``'s device, and the element count; or None when any value of ``out``,
    ``ref`` or ``mag`` is not finite (NaN, infinity, or a sum of squares that overflows). Callers
    then take the general path, which masks element by element.

    ``out`` and ``ref``: torch tensors of one shape on one device (``ref`` float64, ``out`` any float
    dtype: the subtraction widens it exactly). ``den`` is ``max(|ref|, lo)`` with ``lo`` the floor
    ``floor_frac * rms(ref)``, never above ``max |ref|``, never below ``DEN_FLOOR``, raised to
    ``|mag|`` when given. With every value finite this is the general path's ``w`` element for
    element; only the order of the two sums behind ``lo`` (rms) differs. Every whole array pass is
    one read or one write: the finiteness of all three arrays comes from three sums (an infinity or
    NaN anywhere makes its sum infinite or NaN), not from masks.

    ``bar``: the magnitude past which the output's stored dtype overflows (kernel.verify._overflow_bar),
    or None. Reference elements at or past it are left out of rms(ref): the output holds an infinity
    there (judged by the overflow rule), and a reference of 9.7e11 beside float16 values of size 1 made
    the floor about 1e10 and normalized every other element's error away (05-39, DONE_05_37.md)."""
    import torch
    n = int(ref.numel())
    if n < 2 or ref.dim() == 0:
        return None
    r = ref.contiguous().reshape(-1)
    o = out.contiguous().reshape(-1)
    if not o.is_floating_point():
        o = o.to(torch.float64)
    d = torch.sub(o, r)
    if d.dtype != torch.float64:
        d = d.to(torch.float64)
    mg = None
    parts = [d.sum(), torch.dot(r, r), *torch.aminmax(r)]
    if mag is not None:
        mg = torch.abs(torch.as_tensor(mag, dtype=torch.float64, device=r.device)).reshape(-1)
        if mg.numel() != n:
            return None
        parts.append(mg.sum())
    vals = torch.stack(parts).tolist()      # one device sync
    if not all(math.isfinite(x) for x in vals):
        return None
    big = max(-vals[2], vals[3])
    if bar is not None and big >= bar:
        inr = torch.abs(r) < bar            # finite in the stored dtype
        cnt, sq = torch.stack([inr.sum().to(torch.float64), torch.where(inr, r * r, 0.0).sum()]).tolist()
        rms = math.sqrt(sq / cnt) if cnt else 0.0
    else:
        rms = math.sqrt(vals[1] / n)
    lo = max(min(floor_frac * rms, big), DEN_FLOOR)
    den = torch.abs(r).clamp_(min=lo)
    if mg is not None:
        torch.maximum(den, mg, out=den)
    return d.div_(den).reshape(ref.shape), n


def _group_sums(vs, shape, dims_list):
    """{dims: [2, *sizes]} sums of the two directed error tensors ``vs`` over every dim outside each
    ``dims``. A grouping whose dims sit inside a finer one already summed is summed from those sums,
    so each whole array pass serves the finest grouping only."""
    import torch
    nd = len(shape)
    done = {}
    for dims in sorted(dims_list, key=lambda ds: (-len(ds), ds)):
        src, src_dims = None, tuple(range(nd))
        for have, s in done.items():
            if set(dims) <= set(have) and (src is None or s.numel() < src.numel()):
                src, src_dims = s, have
        if src is None:
            others = tuple(d for d in range(nd) if d not in dims)
            done[dims] = torch.stack([v.sum(dim=others) for v in vs])
        else:
            drop = tuple(1 + i for i, d in enumerate(src_dims) if d not in dims)
            done[dims] = src.sum(dim=drop)
    return done


def lean_from_errors(name: str, w, ref, n: int, effect_floor: float,
                     groupings: Optional[Iterable[Tuple[int, ...]]] = None,
                     min_groups: int = MIN_GROUPS_BLACKBOX, alpha: float = ALPHA) -> LeanResult:
    """The lean test from errors every one of which is finite: ``w`` from ``normalized_errors`` (the
    size check computes the same tensor and hands it over), ``ref`` float64 on ``w``'s device,
    ``n`` = numel. The statistic of ``lean_test``: with every element finite each group's count is
    ``n / G`` and every group counts, so no mask is built; the every element grouping's sum of
    squared residuals comes from one subtraction and one dot product."""
    import torch
    res = LeanResult(name, n, float(effect_floor), alpha)
    shape = tuple(ref.shape)
    nd = len(shape)
    wo = torch.sign(ref).mul_(w)
    vs = (w, wo)
    if groupings is None:
        gl = all_groupings(shape, min_groups)
    else:
        gl = sorted({tuple(sorted(set(int(d) for d in g))) for g in groupings} | {tuple(range(nd))})
    # Groupings that differ only by dims of size 1 are one partition: one computation serves them
    # all, so their statistics are equal bit for bit and a tie goes to the first, as element by element.
    def canon(dims):
        return tuple(d for d in dims if int(shape[d]) > 1)
    full = canon(range(nd))
    G_of = {}
    for dims in gl:
        g = 1
        for d in dims:
            g *= int(shape[d])
        G_of[canon(dims)] = g
    tot = torch.stack([w.sum(), wo.sum()])
    b = tot / n                                                             # [2]
    sse = {}
    q = None
    for k, v in enumerate(vs):
        q = torch.sub(v.reshape(-1), b[k], out=q)
        sse.setdefault(full, []).append(torch.dot(q, q))
    mid = sorted({c for c in (canon(dims) for dims in gl) if c and c != full and G_of[c] >= 2})
    for dims, S in _group_sums(vs, shape, mid).items():
        resid = S.reshape(2, -1) - b.reshape(2, 1) * (n / G_of[dims])
        sse[dims] = list((resid * resid).sum(dim=1))
    keys = list(sse)
    flat = torch.stack([b[0], b[1]] + [x for c in keys for x in sse[c]]).tolist()   # one sync
    bk = flat[:2]
    got = {c: flat[2 + 2 * i: 4 + 2 * i] for i, c in enumerate(keys)}
    best = [None, None]
    for dims in gl:
        c = canon(dims)
        G = G_of[c] if c else 1
        if G < 2 or c not in got:
            stats = [(0.0, 1.0)] * 2
        else:
            stats = []
            for k in range(2):
                vk = (G / (G - 1.0)) * got[c][k] / (float(n) ** 2)
                if vk > 0:
                    t = bk[k] / math.sqrt(vk)
                else:
                    t = 0.0 if bk[k] == 0 else math.copysign(math.inf, bk[k])
                stats.append((t, t_pvalue(t, G - 1)))
        for k in range(2):
            t, p = stats[k]
            cand = (p, -G, t, G, _label(dims, nd))
            if best[k] is None or cand[:2] > best[k][:2]:
                best[k] = cand
    for k, direction in enumerate((UP, OUTWARD)):
        p, _, t, G, lab = best[k]
        res.leans.append(Lean(direction, float(bk[k]), float(t), float(p), G, lab))
    return res


def lean_test(name: str, out, ref, effect_floor: float, floor_frac: float = 1.0,
              groupings: Optional[Iterable[Tuple[int, ...]]] = None,
              min_groups: int = MIN_GROUPS_BLACKBOX, alpha: float = ALPHA, mag=None) -> LeanResult:
    """The lean test of ``out`` against ``ref`` (same shape; NumPy arrays or torch tensors, any
    device; computed in float64 where ``ref`` lives). ``effect_floor``: the smallest |mean| that may
    fire. ``floor_frac``: the denominator floor as a fraction of rms(ref), as in the size check.
    ``groupings``: the dims sets to test (each a tuple of dims held fixed); None tests every set with
    at least ``min_groups`` groups. Every element is always one grouping. ``mag``: each element's
    sum of term magnitudes (kernel.verify.magnitude_kernel); it raises that element's denominator,
    as in the size check's second measure.

    When every value is finite the test runs on ``normalized_errors`` (``lean_from_errors``);
    otherwise every element is masked by its finiteness (``_lean_test_masked``). Same statistic.
    An output of more than two LEAN_CHUNK_ELEMENTS is tested in slices (_lean_test_chunked): the
    same statistics, a working set of a few slices."""
    if _numel(ref) > 2 * LEAN_CHUNK_ELEMENTS:
        return _lean_test_chunked(name, out, ref, effect_floor, floor_frac, groupings, min_groups, alpha, mag)
    r = _as_f64(ref)
    o = _as_f64(out, r.device) if not _is_torch(out) else _on_device(out, r.device)
    if tuple(o.shape) == tuple(r.shape):
        got = normalized_errors(o, r, floor_frac, mag)
        if got is not None:
            return lean_from_errors(name, got[0], r, got[1], effect_floor, groupings, min_groups, alpha)
    return _lean_test_masked(name, o, r, effect_floor, floor_frac, groupings, min_groups, alpha, mag)


def _is_torch(x) -> bool:
    import torch
    return isinstance(x, torch.Tensor)


def _on_device(t, device):
    """``t`` (a torch tensor) on ``device`` without widening it: the subtraction against the float64
    reference widens each element exactly. MPS goes through the CPU as in ``_as_f64``."""
    t = t.detach()
    if t.device.type == "mps":
        t = t.cpu()
    return t if t.device == device else t.to(device)


def _lean_test_masked(name: str, out, ref, effect_floor: float, floor_frac: float = 1.0,
                      groupings: Optional[Iterable[Tuple[int, ...]]] = None,
                      min_groups: int = MIN_GROUPS_BLACKBOX, alpha: float = ALPHA, mag=None) -> LeanResult:
    """``lean_test`` element by element: non finite elements leave the statistic (the path for
    outputs that hold a NaN or an infinity)."""
    import torch
    r = _as_f64(ref)
    o = _as_f64(out, r.device)
    res = LeanResult(name, 0, float(effect_floor), alpha)
    if tuple(o.shape) != tuple(r.shape):
        res.note = "shapes differ"
        return res
    if r.numel() == 0:
        res.note = "empty"
        return res
    fin = torch.isfinite(r) & torch.isfinite(o)
    n = int(fin.sum().item())
    res.n = n
    if n < 2:
        res.note = "fewer than 2 finite elements"
        return res
    a = torch.abs(torch.where(fin, r, 0.0))
    rms = math.sqrt(float((a * a).sum().item()) / n)
    big = float(a.max().item())
    lo = max(min(floor_frac * rms, big), DEN_FLOOR)
    den = torch.clamp(a, min=lo)
    if mag is not None:
        mg = torch.abs(_as_f64(mag, r.device)).reshape(den.shape)
        den = torch.maximum(den, torch.where(torch.isfinite(mg), mg, 0.0))
    w = torch.where(fin, o - r, 0.0) / den
    v = torch.stack([w, w * torch.sign(r.nan_to_num(0.0, 0.0, 0.0))])     # [2, *shape]
    m = fin.to(torch.float64)
    shape = tuple(r.shape)
    nd = len(shape)
    if nd == 0:
        v, m, shape, nd = v.reshape(2, 1), m.reshape(1), (1,), 1
    if groupings is None:
        gl = all_groupings(shape, min_groups)
    else:
        gl = sorted({tuple(sorted(set(int(d) for d in g))) for g in groupings} | {tuple(range(nd))})
    tot = v.reshape(2, -1).sum(dim=1)                                       # [2]
    b = tot / n
    best = [None, None]   # per direction: (p, -G, t, G, label)
    for dims in gl:
        others = tuple(d for d in range(nd) if d not in dims)
        if dims:
            S = v.sum(dim=tuple(d + 1 for d in others)) if others else v
            ng = m.sum(dim=others) if others else m
            S = S.reshape(2, -1)
            ng = ng.reshape(-1)
        else:
            S = tot.reshape(2, 1)
            ng = torch.tensor([float(n)], dtype=torch.float64, device=v.device)
        keep = ng > 0
        G = int(keep.sum().item())
        if G < 2:
            stats = [(0.0, 1.0)] * 2
        else:
            S, ng = S[:, keep], ng[keep]
            resid = S - b.reshape(2, 1) * ng.reshape(1, -1)
            stats = _t_stats(b, (resid * resid).sum(dim=1), G, n)
        for k in range(2):
            t, p = stats[k]
            cand = (p, -G, t, G, _label(dims, nd))
            if best[k] is None or cand[:2] > best[k][:2]:
                best[k] = cand
    for k, direction in enumerate((UP, OUTWARD)):
        p, _, t, G, lab = best[k]
        res.leans.append(Lean(direction, float(b[k].item()), float(t), float(p), G, lab))
    return res


def _t_stats(b, rss, G: int, n: int):
    """(t, p) per direction from the mean ``b`` [2], the residual sum of squares over the groups
    ``rss`` [2], the group count G (at least 2) and the element count n."""
    var = (G / (G - 1.0)) * rss / (float(n) ** 2)
    stats = []
    for k in range(2):
        bk, vk = float(b[k].item()), float(var[k].item())
        if vk > 0:
            t = bk / math.sqrt(vk)
        else:
            t = 0.0 if bk == 0 else math.copysign(math.inf, bk)
        stats.append((t, t_pvalue(t, G - 1)))
    return stats


LEAN_CHUNK_ELEMENTS = 1 << 22   # _lean_test_chunked: elements widened to float64 at a time (32 MB)


def _numel(x) -> int:
    n = getattr(x, "numel", None)
    if callable(n):
        return int(n())
    import numpy as np
    return int(np.size(x))


def _raw(x):
    """``x`` as a torch tensor of its own dtype (no float64 copy of the whole), MPS read on the CPU."""
    import numpy as np
    import torch
    if isinstance(x, torch.Tensor):
        t = x.detach()
        return t.cpu() if t.device.type == "mps" else t
    return torch.from_numpy(np.ascontiguousarray(np.asarray(x)))


def _lean_test_chunked(name, out, ref, effect_floor, floor_frac, groupings, min_groups, alpha, mag,
                       chunk: Optional[int] = None) -> LeanResult:
    """lean_test of a large output in slices along its longest dim, about ``chunk`` elements each,
    in float64 on ``ref``'s device. Three passes give the statistics of the whole test: the rms and
    the largest reference; then the mean error and the group sums of the groupings whose groups
    span every slice; then the residuals of the groupings whose groups each slice holds whole.
    About ten float64 copies of the output at once become a few slices (the logits gradient of a
    GPT 2 small step on a T4 ran out of memory here). Sums are added slice by slice, so a mean or a
    variance can differ from the whole tensor's in its last bits; every element, grouping and group
    is still tested, with the same effect floor and alpha."""
    import torch
    chunk = LEAN_CHUNK_ELEMENTS if chunk is None else int(chunk)
    R, O = _raw(ref), _raw(out)
    dev = R.device
    M = None if mag is None else _raw(mag)
    res = LeanResult(name, 0, float(effect_floor), alpha)
    if tuple(O.shape) != tuple(R.shape):
        res.note = "shapes differ"
        return res
    shape = tuple(R.shape)
    nd = len(shape)
    if nd == 0 or R.numel() == 0:
        return lean_test(name, _as_f64(out), _as_f64(ref), effect_floor, floor_frac, groupings, min_groups, alpha, mag)
    if M is not None:
        M = M.reshape(shape)
    s = max(range(nd), key=lambda d: (shape[d], -d))       # the longest dim, the first of equal ones
    per = max(1, R.numel() // max(1, shape[s]))
    step = max(1, chunk // per)
    spans = [(lo, min(shape[s], lo + step)) for lo in range(0, shape[s], step)]

    def piece(t, lo, hi):
        return t.narrow(s, lo, hi - lo).to(dev, torch.float64)

    n, sumsq, big = 0, 0.0, 0.0
    for lo, hi in spans:
        r, o = piece(R, lo, hi), piece(O, lo, hi)
        fin = torch.isfinite(r) & torch.isfinite(o)
        a = torch.abs(torch.where(fin, r, 0.0))
        n += int(fin.sum().item())
        sumsq += float((a * a).sum().item())
        big = max(big, float(a.max().item()))
    res.n = n
    if n < 2:
        res.note = "fewer than 2 finite elements"
        return res
    rms = math.sqrt(sumsq / n)
    lo_den = max(min(floor_frac * rms, big), DEN_FLOOR)

    def vm(lo, hi):
        r, o = piece(R, lo, hi), piece(O, lo, hi)
        fin = torch.isfinite(r) & torch.isfinite(o)
        den = torch.clamp(torch.abs(torch.where(fin, r, 0.0)), min=lo_den)
        if M is not None:
            mg = torch.abs(piece(M, lo, hi))
            den = torch.maximum(den, torch.where(torch.isfinite(mg), mg, 0.0))
        w = torch.where(fin, o - r, 0.0) / den
        return torch.stack([w, w * torch.sign(r.nan_to_num(0.0, 0.0, 0.0))]), fin.to(torch.float64)

    if groupings is None:
        gl = all_groupings(shape, min_groups)
    else:
        gl = sorted({tuple(sorted(set(int(d) for d in g))) for g in groupings} | {tuple(range(nd))})
    across = [g for g in gl if g and s not in g]       # each group spans every slice: sums kept whole
    within = [g for g in gl if s in g]                 # each slice holds its groups whole
    acc = {}
    tot = torch.zeros(2, dtype=torch.float64, device=dev)
    for lo, hi in spans:
        v, m = vm(lo, hi)
        tot += v.reshape(2, -1).sum(dim=1)
        for dims in across:
            others = tuple(d for d in range(nd) if d not in dims)
            S = v.sum(dim=tuple(d + 1 for d in others))
            ng = m.sum(dim=others)
            if dims in acc:
                acc[dims][0].add_(S)
                acc[dims][1].add_(ng)
            else:
                acc[dims] = [S, ng]
    b = tot / n
    part = {}       # dims -> [G, residual sum of squares per direction]

    def add(dims, S, ng):
        S, ng = S.reshape(2, -1), ng.reshape(-1)
        keep = ng > 0
        S, ng = S[:, keep], ng[keep]
        resid = S - b.reshape(2, 1) * ng.reshape(1, -1)
        g, rss = part.get(dims, (0, 0.0))
        part[dims] = (g + int(keep.sum().item()), rss + (resid * resid).sum(dim=1))

    for dims in across:
        add(dims, *acc[dims])
    if within:
        for lo, hi in spans:
            v, m = vm(lo, hi)
            for dims in within:
                others = tuple(d for d in range(nd) if d not in dims)
                add(dims, v.sum(dim=tuple(d + 1 for d in others)) if others else v,
                    m.sum(dim=others) if others else m)
    best = [None, None]   # per direction: (p, -G, t, G, label)
    for dims in gl:
        G, rss = part.get(dims, (1, None))      # the empty set: one group, as lean_test
        stats = [(0.0, 1.0)] * 2 if G < 2 else _t_stats(b, rss, G, n)
        for k in range(2):
            t, p = stats[k]
            cand = (p, -G, t, G, _label(dims, nd))
            if best[k] is None or cand[:2] > best[k][:2]:
                best[k] = cand
    for k, direction in enumerate((UP, OUTWARD)):
        p, _, t, G, lab = best[k]
        res.leans.append(Lean(direction, float(b[k].item()), float(t), float(p), G, lab))
    return res
