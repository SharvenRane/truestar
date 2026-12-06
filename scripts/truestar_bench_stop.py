"""Adaptive stopping for interleaved benchmark rows, with the rule fixed before the first sample.

A benchmark row compares one or more Truestar sides with baselines. Each ROUND runs every side once
(in a shuffled order, each side warmed and then sampled), so the sides of one round share the GPU's
state at that moment: drift between rounds cancels in the per round ratio. A row used to run a fixed
number of rounds. With this module it runs at least ``min_rounds`` and at most ``max_rounds`` (the old
fixed count), and stops in between only when every (Truestar side, baseline) pair is DECISIVE:

* the speed ratio of a pair is baseline time / Truestar time (above 1: Truestar is faster), the gate's
  statistic: median of all the pair's baseline samples over median of all its Truestar samples;
* at each planned look (``look_schedule``: min_rounds, then about 25 percent more rounds each time,
  and max_rounds) two intervals are computed at level 1 - alpha / (number of looks) (Bonferroni over
  the looks, so peeking does not raise the error rate above ``alpha``):
  - a Student t interval on the mean of the per round log ratios (paired by round);
  - a cluster bootstrap interval of the gate statistic (whole rounds resampled, seeded);
* a pair is decisive when BOTH intervals and the point estimate fall in the same zone between the
  thresholds (default 0.95, 1.0, 1.15: LOSS, TIE behind, TIE ahead, WIN). One interval touching a
  threshold keeps the row running. A decisive row guarantees its zone, not the quoted number: a
  clear WIN can stop at 2.1x where the full run would print 2.6x (replay, round10). A row whose
  number is quoted passes rel_precision (for example 0.03): it also waits until the wider
  interval is within that relative half width, or runs to max_rounds.

The row stops at the first look where every pair is decisive, else at max_rounds. A row that reaches
max_rounds undecided is marked ``ambiguous_at_max``: it is exactly what the fixed rule measured, so
its numbers stand as before, but a gate claim that depends on which side of a threshold it is must
say so. A row can never stop early while ambiguous (``claimable`` checks this again).

Decisive for every pair also covers "best of a subset of baselines" (the attention row is judged
against the deterministic baselines only): the best baseline's ratio is the minimum of the pair
ratios, and the minimum of values that each sit in one zone sits in the lowest of those zones.

Every round's raw samples are kept (``raw``) and written with the result, so later passes can replay
the rule (scripts/bench_stop_replay.py). TRUESTAR_BENCH_ADAPTIVE=0 (or ``adaptive=False``) runs the
fixed max_rounds with the same bookkeeping.

Usage::

    import truestar_bench_stop as ST
    row = ST.Row(sides, truestar=["truestar"], max_rounds=args.rounds)
    for order in row.rounds(seed=1):              # stops by itself
        row.add_round({n: sample_side(n) for n in order})
    times = row.samples()                        # {side: flat list}, as the old loop returned
    out["stop"] = row.result()
"""

from __future__ import annotations

import math
import os
import random
import sys

THRESHOLDS = (0.95, 1.0, 1.15)       # the gate's two lines plus "ahead or behind"
GATE_THRESHOLDS = (0.95, 1.15)       # only the lines that change a WIN / TIE / LOSS verdict
DEFAULT_MIN_ROUNDS = 6
DEFAULT_ALPHA = 0.01
GROWTH = 1.25


def verdict(ratio: float) -> str:
    """The gate verdict of a speed ratio (baseline time / Truestar time)."""
    return "WIN" if ratio >= 1.15 else ("TIE" if ratio >= 0.95 else "LOSS")


def zone(x: float, thresholds=THRESHOLDS) -> int:
    """Index of the interval between ``thresholds`` that holds ``x`` (a value on a threshold counts above it)."""
    return sum(1 for t in thresholds if x >= t)


def look_schedule(min_rounds: int, max_rounds: int, growth: float = GROWTH) -> list:
    """The planned round counts at which the rule may stop: min_rounds, then about ``growth`` times
    more each time, and always max_rounds last. Fixed by the two counts alone."""
    if max_rounds <= min_rounds:
        return [max_rounds]
    looks, n = [], min_rounds
    while n < max_rounds:
        looks.append(n)
        n = max(n + 1, int(math.ceil(n * growth)))
    looks.append(max_rounds)
    return looks


# Student t quantiles without scipy: regularized incomplete beta by a continued fraction (modified
# Lentz), the t distribution function from it, and the quantile by bisection.

def _beta_cf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        for num in (m * (b - m) * x / ((a + m2 - 1.0) * (a + m2)),
                    -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln) * _beta_cf(a, b, x) / a
    return 1.0 - math.exp(ln) * _beta_cf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_ppf(q: float, df: float) -> float:
    """Quantile of Student's t with ``df`` degrees of freedom (bisection, error below 1e-9)."""
    if not 0.0 < q < 1.0:
        raise ValueError(q)
    if q < 0.5:
        return -t_ppf(1.0 - q, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < q:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


def _median(xs) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _quantile(sorted_xs, q: float) -> float:
    """Linear interpolation quantile of an already sorted list."""
    if not sorted_xs:
        return float("nan")
    p = q * (len(sorted_xs) - 1)
    i = int(math.floor(p))
    j = min(i + 1, len(sorted_xs) - 1)
    return sorted_xs[i] + (sorted_xs[j] - sorted_xs[i]) * (p - i)


def adaptive_default() -> bool:
    return os.environ.get("TRUESTAR_BENCH_ADAPTIVE", "1") not in ("0", "", "off", "no")


def pair_stats(t_rounds, b_rounds, level: float, thresholds=THRESHOLDS, n_boot: int = 4000, seed: int = 0,
               rel_precision: float | None = None) -> dict:
    """Interval check of one pair from per round sample lists (Truestar ``t_rounds``, baseline
    ``b_rounds``, same length, round i of both taken back to back). ``level``: two sided coverage."""
    n = len(t_rounds)
    pooled_t = [x for r in t_rounds for x in r]
    pooled_b = [x for r in b_rounds for x in r]
    ratio = _median(pooled_b) / _median(pooled_t)
    d = [math.log(_median(b) / _median(t)) for t, b in zip(t_rounds, b_rounds)]
    mean = sum(d) / n
    out = {"ratio": ratio, "verdict": verdict(ratio), "rounds": n}
    if n < 2:
        out.update(t_lo=float("nan"), t_hi=float("nan"), boot_lo=float("nan"), boot_hi=float("nan"), decisive=False)
        return out
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    half = t_ppf(0.5 + level / 2.0, n - 1) * sd / math.sqrt(n)
    t_lo, t_hi = math.exp(mean - half), math.exp(mean + half)
    boots = _bootstrap(t_rounds, b_rounds, max(n_boot, int(math.ceil(20.0 / (1.0 - level)))), seed)
    a = (1.0 - level) / 2.0
    b_lo, b_hi = _quantile(boots, a), _quantile(boots, 1.0 - a)
    zs = {zone(v, thresholds) for v in (t_lo, t_hi, b_lo, b_hi, ratio)}
    half_width = max(t_hi / t_lo, b_hi / b_lo) ** 0.5 - 1.0     # relative half width of the wider interval
    precise = rel_precision is None or half_width <= rel_precision
    out.update(t_lo=t_lo, t_hi=t_hi, boot_lo=b_lo, boot_hi=b_hi, geo_ratio=math.exp(mean), half_width=half_width,
               decisive=len(zs) == 1 and precise)
    return out


def _bootstrap(t_rounds, b_rounds, n_boot: int, seed: int) -> list:
    """Sorted gate statistics of ``n_boot`` cluster resamples (whole rounds drawn with replacement)."""
    n = len(t_rounds)
    try:
        import numpy as np
        kt = {len(r) for r in t_rounds}
        kb = {len(r) for r in b_rounds}
        if len(kt) == 1 and len(kb) == 1:
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, n, size=(n_boot, n))
            T = np.asarray(t_rounds, dtype=np.float64)[idx].reshape(n_boot, -1)
            B = np.asarray(b_rounds, dtype=np.float64)[idx].reshape(n_boot, -1)
            return sorted((np.median(B, axis=1) / np.median(T, axis=1)).tolist())
    except ImportError:
        pass
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        out.append(_median([x for i in idx for x in b_rounds[i]]) / _median([x for i in idx for x in t_rounds[i]]))
    return sorted(out)


class Row:
    """One benchmark row: rounds of interleaved samples and the stopping rule (see the module text)."""

    def __init__(self, sides, truestar, baselines=None, pairs=None, min_rounds: int = DEFAULT_MIN_ROUNDS,
                 max_rounds: int = 20, alpha: float = DEFAULT_ALPHA, thresholds=THRESHOLDS, n_boot: int = 4000,
                 seed: int = 0, adaptive: bool | None = None, label: str = "", rel_precision: float | None = None,
                 tf32: bool | None = None, side_precision: dict | None = None):
        self.sides = list(sides)
        # What the row declares: tf32 True for a TF32 row (the script turned TF32 on for it), else
        # float32 math runs with TF32 off. side_precision names how a side multiplies by its own
        # argument (Lumen precision="tf32", Triton input_precision="tf32"); torch sides follow the flags.
        self.tf32 = tf32
        self.side_precision = dict(side_precision or {})
        self.tf32_seen = {s: [] for s in self.sides}   # side -> TF32 state per round (recorded, never set)
        self.preflight = _gate(tf32)  # inside the gate: refuses a busy or shared GPU, records the flags
        self.env_start = _spec_env()  # the fair benchmark spec's environment (scripts/benchspec.py)
        self.truestar = [s for s in truestar if s in self.sides]
        self.baselines = [s for s in (baselines if baselines is not None else self.sides)
                          if s in self.sides and s not in self.truestar]
        self.pairs = list(pairs) if pairs is not None else [(t, b) for t in self.truestar for b in self.baselines]
        self.max_rounds = int(max_rounds)
        self.min_rounds = max(2, min(int(min_rounds), self.max_rounds))
        self.adaptive = adaptive_default() if adaptive is None else bool(adaptive)
        self.alpha = float(alpha)
        self.thresholds = tuple(sorted(thresholds))
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.label = label
        if rel_precision is None:            # a whole bench pass sets it once (TRUESTAR_BENCH_REL_PRECISION=0.03)
            env = os.environ.get("TRUESTAR_BENCH_REL_PRECISION", "").strip()
            rel_precision = float(env) if env else None
        self.rel_precision = rel_precision   # also require this relative half width (a quoted number, not only a verdict)
        self.looks = look_schedule(self.min_rounds, self.max_rounds) if self.adaptive else [self.max_rounds]
        self.level = 1.0 - self.alpha / len(self.looks)
        self.raw = {s: [] for s in self.sides}        # side -> [round samples]
        self.checks = []                              # what each look saw
        self.stopped = None                           # reason, once done
        self.last = {}

    # rounds -------------------------------------------------------------------------------------
    def rounds_done(self) -> int:
        return min((len(v) for v in self.raw.values()), default=0)

    @property
    def done(self) -> bool:
        return self.stopped is not None

    def add_round(self, samples: dict) -> None:
        """Record one round: {side: [samples]} (or one number). Every side of the row must be present."""
        if self.done:
            raise RuntimeError(f"[benchstop] {self.label}: round added after the row stopped")
        missing = [s for s in self.sides if s not in samples]
        if missing:
            raise ValueError(f"[benchstop] {self.label}: round without samples for {missing}")
        for s in self.sides:
            v = samples[s]
            v = [float(v)] if isinstance(v, (int, float)) else [float(x) for x in v]
            if not v:
                raise ValueError(f"[benchstop] {self.label}: empty round for {s}")
            self.raw[s].append(v)
            st = _tf32_now()
            if st is not None and st not in self.tf32_seen[s]:
                self.tf32_seen[s].append(st)
        self._check()

    def rounds(self, seed: int | None = None, shuffle: bool = True):
        """Yield the side order of each round until the row stops (the caller adds the round)."""
        rng = random.Random(self.seed if seed is None else seed)
        while not self.done:
            n0 = self.rounds_done()
            order = list(self.sides)
            if shuffle:
                rng.shuffle(order)
            yield order
            if self.rounds_done() == n0:
                raise RuntimeError(f"[benchstop] {self.label}: the caller did not add the round")

    def _check(self) -> None:
        n = self.rounds_done()
        if n >= self.max_rounds:
            self.last = self._stats()
            self.stopped = "decisive" if self._all_decisive() else "max_rounds"
            self.checks.append({"rounds": n, "decisive": self.stopped == "decisive"})
            return
        if not self.adaptive or n not in self.looks or not self.pairs:
            return
        self.last = self._stats()
        ok = self._all_decisive()
        self.checks.append({"rounds": n, "decisive": ok})
        if ok:
            self.stopped = "decisive"

    def _stats(self) -> dict:
        n = self.rounds_done()
        return {f"{t}|{b}": pair_stats(self.raw[t][:n], self.raw[b][:n], self.level, self.thresholds,
                                        self.n_boot, self.seed + n, self.rel_precision) for t, b in self.pairs}

    def _all_decisive(self) -> bool:
        return bool(self.last) and all(p["decisive"] for p in self.last.values())

    # results ------------------------------------------------------------------------------------
    def precision(self) -> dict:
        """The TF32 state each side's rounds ran under (torch's flags, read after each round) with what
        the row declares. tf32_matches: a declared TF32 row saw TF32 on (matmul or cuDNN) in every
        round of every side, a float32 row saw it off; None when nothing was recorded."""
        sides = {s: {"tf32_matmul_cudnn": self.tf32_seen[s], "own_precision": self.side_precision.get(s)}
                 for s in self.sides}
        ons = [True if True in st else (None if None in st else False)
               for s in self.sides for st in self.tf32_seen[s]]
        if not ons or None in ons:
            match = None
        else:
            match = all(ons) if self.tf32 else not any(ons)
        return {"tf32_declared": self.tf32, "sides": sides, "tf32_matches": match}

    def samples(self) -> dict:
        """{side: flat list of every sample}, in round order: what the fixed loops returned."""
        n = self.rounds_done()
        return {s: [x for r in self.raw[s][:n] for x in r] for s in self.sides}

    def result(self, keep_raw: bool = True) -> dict:
        n = self.rounds_done()
        if not self.last and self.pairs and n >= 2:
            self.last = self._stats()
        decisive = self._all_decisive()
        early = self.stopped == "decisive" and n < self.max_rounds
        out = {"rule": "adaptive" if self.adaptive else "fixed", "rounds_used": n, "max_rounds": self.max_rounds,
               "min_rounds": self.min_rounds, "looks": self.looks, "alpha": self.alpha, "level_per_look": self.level,
               "thresholds": list(self.thresholds), "rel_precision": self.rel_precision, "stopped": self.stopped or "running", "stopped_early": early,
               "decisive": decisive, "ambiguous_at_max": (not decisive) and n >= self.max_rounds,
               "pairs": {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                         for k, v in self.last.items()},
               "checks": self.checks}
        if keep_raw:
            out["raw"] = {s: self.raw[s][:n] for s in self.sides}
        out["env_start"], out["env"] = self.env_start, _spec_env()
        if self.preflight is not None:
            out["preflight"] = self.preflight
        out["precision"] = self.precision()
        assert claimable(out), "a row stopped early while ambiguous"
        return out


def _gate(tf32=None):
    """Inside the bench gate (benchspec.GATE_ENV set by scripts/bench_run.py --result): refuse a busy
    or shared GPU before the row's first sample (benchspec.gate_row, which exits with
    benchspec.REFUSE_EXIT and writes nothing) and record the precision flags the row starts under.
    The row never changes the flags (the harness pinned TF32 off once, before the script). Outside
    the gate: None. Never silently skipped inside."""
    if os.environ.get("TRUESTAR_BENCH_GATE") != "1":
        return None
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import benchspec
    return benchspec.gate_row(tf32)


def _tf32_now():
    """(matmul, cudnn) TF32 on now, from torch's flag values (benchspec.tf32_state); None when torch
    is not loaded or benchspec is not importable. Read between samples, never inside a timing."""
    if "torch" not in sys.modules:
        return None
    try:
        import benchspec
    except ImportError:
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        try:
            import benchspec
        except ImportError:
            return None
    st = benchspec.tf32_state(benchspec._flags())
    return [st["matmul"], st["cudnn"]]


def _spec_env():
    """benchspec.environment() when scripts/benchspec.py is importable (it is next to this file),
    else None; never fails a benchmark."""
    try:
        import benchspec
    except ImportError:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import benchspec
        except ImportError:
            return None
    try:
        return benchspec.environment()
    except Exception:
        return None


def claimable(result: dict) -> bool:
    """True when a gate claim may use this row: decisive, or measured to the full fixed count. A row
    that stopped early is always decisive by construction; this is the check that it stays so."""
    if result.get("stopped_early"):
        return bool(result.get("decisive"))
    return result.get("rounds_used", 0) >= result.get("max_rounds", 0) or bool(result.get("decisive"))


def simulate(t_rounds, b_rounds, **kw) -> dict:
    """Replay the rule on recorded rounds of one pair (in their recorded order): the result it would
    have reached and the rounds it would have used. ``kw`` as for Row (max_rounds = recorded rounds)."""
    kw.setdefault("max_rounds", len(t_rounds))
    row = Row(["t", "b"], truestar=["t"], adaptive=True, **kw)
    for i in range(min(len(t_rounds), row.max_rounds)):
        row.add_round({"t": t_rounds[i], "b": b_rounds[i]})
        if row.done:
            break
    return row.result(keep_raw=False)
