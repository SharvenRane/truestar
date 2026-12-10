"""Interval certification of a ReLU network with the rounding model it runs (docs/VERIFIER_BOUNDS.md).

Interval bound propagation (IBP) certifies a classifier at an input x0 and a radius eps when, for
every input in the box ``|x - x0| <= eps``, the lower bound of the predicted class's logit exceeds
the upper bound of every other logit. A sound verifier must also bound the float error of the
deployed arithmetic. Two models of that error, per layer ``y = round(W x + b)`` with K inputs:

* **exact** (Truestar's, read from the exported rounding model): the kernel forms ``S``, the
  float64 sum in index order of the exact products plus the bias (SEM-LINEAR-4), so
  ``|S - z| <= gamma_{K+1}(2^-53) (|W| |x| + |b|)``, and stores ``rnd32(S)``. Round to nearest is
  monotone, so the stored value lies in ``[rnd32(lo), rnd32(hi)]`` for any real bounds ``lo <= S <=
  hi``: the float32 rounding is taken exactly, not as an error term.
* **generic** (what a verifier must assume when the order is not fixed): any summation order and a
  float32 rounding at every product and add, ``|y - z| <= gamma_{K+1}(2^-24) (|W| |x| + |b|) +
  (1 + gamma_{K+1}(2^-24)) K 2^-150`` (a product below the float32 normal range is off by up to
  2^-150), with y some float32 value in that interval.

Every bound below is computed in float64 with its own rounding covered (each float64 evaluation of
a dot product gets a ``gamma_{K+2}(2^-53)`` term and the endpoints move one float64 ulp outward),
so both models are sound for real inputs in the box. ``check_samples`` runs the compiled program on
points of the box (corners and random points) and checks every output lies inside the exact model's
interval, which is the claim a verifier's proof rests on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .emulate import decode, round_to
from .rounding import BoundsError

U64 = 2.0 ** -53
U32 = 2.0 ** -24


def gamma(n: int, u: float) -> float:
    """``n u / (1 - n u)``, the classic bound factor of an n step recursive sum.

    Args:
        n: the number of rounded steps.
        u: the unit roundoff.

    Returns:
        The factor, a float (inf when ``n u >= 1``).
    """
    return math.inf if n * u >= 1 else n * u / (1 - n * u)


ETA32 = 2.0 ** -149       # the smallest float32 subnormal: a product below the normal range is off by at most half


def sum_error_coeffs(K: int, model: str, exact: bool = False):
    """``(cA, c0)``: the sum of one layer's K products and bias is within ``cA A + c0`` of the exact
    ``W x + b``, where ``A`` bounds ``|W| |x| + |b|``.

    exact: the float64 sum in index order of exact products, ``gamma_{K+1}(2^-53)``, no underflow (a
    product of two float32 values is far above float64's range limit). generic: float32 products and
    adds in any order, ``gamma_{K+1}(2^-24)``, and each of the K products may land below the float32
    normal range with an absolute error of up to ``ETA32 / 2`` (Higham 3.1 with gradual underflow; until
    2026-12-09 that term was missing, and four products of 0.625 2^-149 each, which round to 2^-149,
    summed to 4 2^-149 outside the generic interval [2, 3] 2^-149). Plain arithmetic: floats here,
    exact fractions from the certificate checker (proofs/certs/ibp_generic.json).

    Args:
        K: the number of products.
        model: "exact" or "generic".
        exact: evaluate in fractions (the certificate checker) instead of float64.
    """
    if exact:
        from fractions import Fraction
        u64, u32, eta = Fraction(U64), Fraction(U32), Fraction(ETA32)
    else:
        u64, u32, eta = U64, U32, ETA32
    if model == "exact":
        return gamma(K + 1, u64), 0 * u64
    g = gamma(K + 1, u32)
    return g, (1 + g) * K * (eta / 2)


@dataclass
class Layer:
    """One affine layer of the certified network, read from a kernel step of the rounding model.

    Args:
        W: the weight as float64, shape [out, in].
        b: the bias as float64 [out], or None.
        relu: True when the kernel applies max(., 0) to its stored value.
        narrowings: the roundings from the float64 sum to the stored value, in order ("float32", ...).
        accumulator: the sum's accumulator per the model ("float64").
        step: the step index in the rounding model.
    """

    W: np.ndarray
    b: Optional[np.ndarray]
    relu: bool
    narrowings: List[str]
    accumulator: str
    step: int

    @property
    def K(self) -> int:
        """The number of inputs of the layer (the length of each dot product)."""
        return int(self.W.shape[1])


def layers_from_model(doc: Dict[str, Any]) -> List[Layer]:
    """The affine and ReLU layers of a rounding model, in order.

    Args:
        doc: a rounding model of a float32 program whose steps are linear kernels (optionally with a
            fused ReLU) and reshapes.

    Returns:
        A list of Layer.

    Raises:
        BoundsError: TS2146 when a step is not such a layer or the program is not float32.
    """
    if doc.get("dtype") != "float32":
        raise BoundsError("TS2146", f"certify takes a float32 rounding model, not {doc.get('dtype')!r}")
    slots = {s["slot"]: s for s in doc["slots"]}
    if len(doc["inputs"]) != 1 or len(doc["outputs"]) != 1:
        raise BoundsError("TS2146", "certify takes a network with one input and one output")
    cur = doc["inputs"][0]
    layers: List[Layer] = []
    for st in doc["steps"]:
        if st.get("op") == "reshape" and st["inputs"] == [cur]:
            cur = st["out"]
            continue
        if "nodes" not in st or len(st["outputs"]) != 1:
            raise BoundsError("TS2146", f"step {st['index']} ({st['name']}, {st['kind']}) is not a linear layer; "
                                        "certify handles chains of Linear and ReLU")
        layer = _parse_linear(st, slots, cur)
        layers.append(layer)
        cur = st["outputs"][0]["slot"]
    if cur != doc["outputs"][0]:
        raise BoundsError("TS2146", "the chain of linear layers does not end at the program output")
    if not layers:
        raise BoundsError("TS2146", "the program has no linear layer")
    return layers


def _parse_linear(st, slots, cur) -> Layer:
    nodes = st["nodes"]
    out = st["outputs"][0]
    bad = BoundsError("TS2146", f"step {st['index']} computes {out['formula']}, not round(W x + b) with an "
                                "optional ReLU")
    i = out["expr"]
    relu = False
    n = nodes[i]
    if n["kind"] == "binary" and n["op"] == "maximum" and nodes[n["b"]]["kind"] == "const" \
            and float.fromhex(nodes[n["b"]]["value"]) == 0.0:
        relu, i = True, n["a"]
        n = nodes[i]
    if n["kind"] == "unary" and n["op"] == "round32":
        i = n["x"]
        n = nodes[i]
    bias_slot = None
    if n["kind"] == "binary" and n["op"] == "add" and n.get("rounds") == ["float64"]:
        a, b = nodes[n["a"]], nodes[n["b"]]
        red, other = (a, b) if a["kind"] == "reduce" else (b, a)
        if other["kind"] != "load":
            raise bad
        bias_slot = st["buffers"][other["buffer"]]["slot"]
        n = red
    if n["kind"] != "reduce" or n["op"] != "sum" or n["terms"] != "exact_products":
        raise bad
    r_axis = n["axis"]
    body = nodes[n["body"]]
    la, lb = nodes[body["a"]], nodes[body["b"]]
    if la["kind"] != "load" or lb["kind"] != "load":
        raise bad
    sa, sb = st["buffers"][la["buffer"]]["slot"], st["buffers"][lb["buffer"]]["slot"]
    if sa == cur:
        act, wload, wslot = la, lb, sb
    elif sb == cur:
        act, wload, wslot = lb, la, sa
    else:
        raise bad
    wmeta = slots[wslot]
    if wmeta["role"] != "constant" or len(wmeta["shape"]) != 2:
        raise bad
    W = decode(wmeta["data"], wmeta["dtype"], wmeta["shape"]).astype(np.float64)
    ix = [a.get("axis") for a in wload["index"]]
    if ix[1] == r_axis:
        pass
    elif ix[0] == r_axis:
        W = W.T
    else:
        raise bad
    if [a.get("axis") for a in act["index"]][-1] != r_axis:
        raise bad
    b = None
    if bias_slot is not None:
        bm = slots[bias_slot]
        b = decode(bm["data"], bm["dtype"], bm["shape"]).astype(np.float64).reshape(-1)
    summ = st["summary"]
    nar = summ["outputs"][0]["narrowings_after_last_reduce"]
    acc = n["accumulator"]
    if acc != "float64" or n["order"] != "index_increasing":
        raise bad
    return Layer(W=np.ascontiguousarray(W), b=b, relu=relu, narrowings=list(nar), accumulator=acc, step=st["index"])


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def _ceil32(v: np.ndarray) -> np.ndarray:
    """The smallest float32 >= v (as float64)."""
    with np.errstate(over="ignore", invalid="ignore"):
        f = v.astype(np.float32)
        low = f.astype(np.float64) < v
        f = np.where(low, np.nextafter(f, np.float32(np.inf)), f)
    return f.astype(np.float64)


def _floor32(v: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        f = v.astype(np.float32)
        high = f.astype(np.float64) > v
        f = np.where(high, np.nextafter(f, np.float32(-np.inf)), f)
    return f.astype(np.float64)


def propagate(layers: Sequence[Layer], lo: np.ndarray, hi: np.ndarray, model: str = "exact",
              keep: bool = False):
    """Interval bounds of every layer's stored output for inputs in the box [lo, hi].

    Args:
        layers: from ``layers_from_model``.
        lo: lower corners, float64 [B, in] (float32 values: the program's inputs are float32).
        hi: upper corners, same shape.
        model: "exact" (the exported rounding model) or "generic" (any order, float32 at every step).
        keep: True also returns the bounds of every layer.

    Returns:
        (lo, hi) of the network output, float64 [B, out]; with ``keep`` a list of (lo, hi) per layer.
    """
    if model not in ("exact", "generic"):
        raise ValueError(f"model must be 'exact' or 'generic', not {model!r}")
    per = []
    L, H = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    for ly in layers:
        W, b, K = ly.W, ly.b, ly.K
        Wp, Wn = np.maximum(W, 0.0), np.minimum(W, 0.0)
        bb = np.zeros(W.shape[0]) if b is None else b
        zlo = L @ Wp.T + H @ Wn.T + bb
        zhi = H @ Wp.T + L @ Wn.T + bb
        M = np.maximum(np.abs(L), np.abs(H))
        A = (M @ np.abs(W).T + np.abs(bb)) * (1.0 + gamma(K + 2, U64)) + K * 2.0 ** -1074
        ev = gamma(K + 2, U64) * A          # this float64 evaluation of zlo and zhi (any order)
        ca, c0 = sum_error_coeffs(K, model)  # exact: the kernel's float64 sum in index order; generic: any order
        err = ca * A + c0
        vlo = _down(_down(zlo - ev) - err)
        vhi = _up(_up(zhi + ev) + err)
        if model == "exact":
            ylo, yhi = vlo, vhi
            for f in ly.narrowings:          # monotone roundings: the endpoints map exactly
                ylo, yhi = round_to(ylo, f).astype(np.float64), round_to(yhi, f).astype(np.float64)
        else:
            ylo, yhi = _ceil32(vlo), _floor32(vhi)
            ylo, yhi = np.minimum(ylo, yhi), np.maximum(ylo, yhi)
        if ly.relu:
            ylo, yhi = np.maximum(ylo, 0.0), np.maximum(yhi, 0.0)
        per.append((ylo, yhi))
        L, H = ylo, yhi
    return (L, H, per) if keep else (L, H)


def input_box(x0: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """The float32 inputs within ``eps`` (L infinity) of x0: [ceil32(x0 - eps), floor32(x0 + eps)].

    Args:
        x0: centres, any float array [B, in].
        eps: the radius, >= 0.

    Returns:
        (lo, hi) as float64 arrays of float32 values.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    if eps == 0:
        c = x0.astype(np.float32).astype(np.float64)
        return c, c.copy()
    return _ceil32(_down(x0 - eps)), _floor32(_up(x0 + eps))


def certified(layers, x0: np.ndarray, eps: float, model: str = "exact") -> np.ndarray:
    """Per centre, whether the predicted class (argmax of the float64 forward at x0) is certified
    at ``eps``.

    Args:
        layers: from ``layers_from_model``.
        x0: centres [B, in].
        eps: the radius.
        model: "exact" or "generic".

    Returns:
        A bool array [B].
    """
    c = predicted(layers, x0)
    lo, hi = propagate(layers, *input_box(x0, eps), model=model)
    B = lo.shape[0]
    ok = np.ones(B, dtype=bool)
    for i in range(B):
        others = np.delete(hi[i], c[i])
        ok[i] = bool(others.size == 0 or lo[i, c[i]] > others.max())
    return ok


def predicted(layers, x0: np.ndarray) -> np.ndarray:
    """argmax of the exact model's output interval at eps 0 (its midpoint).

    Args:
        layers: from ``layers_from_model``.
        x0: centres [B, in].

    Returns:
        An int array [B].
    """
    lo, hi = propagate(layers, *input_box(x0, 0.0), model="exact")
    return np.argmax(0.5 * (lo + hi), axis=1)


def radius(layers, x0: np.ndarray, model: str = "exact", hi_eps: float = 1.0, iters: int = 48) -> np.ndarray:
    """The largest certified eps per centre, by bisection (0 when not certified at eps 0).

    Args:
        layers: from ``layers_from_model``.
        x0: centres [B, in].
        model: "exact" or "generic".
        hi_eps: the bisection's upper end.
        iters: bisection steps.

    Returns:
        A float64 array [B].
    """
    x0 = np.asarray(x0, dtype=np.float64)
    out = np.zeros(x0.shape[0])
    for i in range(x0.shape[0]):
        xi = x0[i:i + 1]
        if not certified(layers, xi, 0.0, model)[0]:
            continue
        a, b = 0.0, hi_eps
        if certified(layers, xi, b, model)[0]:
            out[i] = b
            continue
        for _ in range(iters):
            m = 0.5 * (a + b)
            if certified(layers, xi, m, model)[0]:
                a = m
            else:
                b = m
        out[i] = a
    return out


def box_points(x0: np.ndarray, eps: float, n_random: int, seed: int = 0, corners_max: int = 1024) -> np.ndarray:
    """Float32 points of the box around one centre: every corner (when there are at most
    ``corners_max``) and ``n_random`` uniform points, rounded inside the box.

    Args:
        x0: one centre [in].
        eps: the radius.
        n_random: random points to draw.
        seed: the generator seed.
        corners_max: corner count above which corners are sampled instead of enumerated.

    Returns:
        float32 array [N, in].
    """
    lo, hi = input_box(np.asarray(x0)[None], eps)
    lo, hi = lo[0], hi[0]
    d = lo.shape[0]
    rng = np.random.default_rng(seed)
    pts = []
    if 2 ** d <= corners_max:
        idx = ((np.arange(2 ** d)[:, None] >> np.arange(d)) & 1).astype(bool)
    else:
        idx = rng.random((corners_max, d)) < 0.5
    pts.append(np.where(idx, hi, lo))
    r = lo + (hi - lo) * rng.random((n_random, d))
    pts.append(np.clip(r.astype(np.float32).astype(np.float64), lo, hi))
    return np.concatenate(pts).astype(np.float32)


def boundary_points(layers, a: np.ndarray, b: np.ndarray, offsets: Sequence[float], iters: int = 60) -> np.ndarray:
    """Points on the segment from ``a`` to ``b`` just before the predicted class changes.

    Bisection finds the fraction t* where the class of the exact model at eps 0 stops being the
    class at ``a``; the points are ``a + (t* - d)(b - a)`` for each offset d. Close to a decision
    boundary two logits nearly tie, which is where the float error model decides a certificate.

    Args:
        layers: from ``layers_from_model``.
        a: one centre [in].
        b: another centre [in] of a different predicted class.
        offsets: fractions of the segment before the boundary.
        iters: bisection steps.

    Returns:
        float64 array [len(offsets), in].
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ca = predicted(layers, a[None])[0]
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        t = 0.5 * (lo + hi)
        if predicted(layers, (a + t * (b - a))[None])[0] == ca:
            lo = t
        else:
            hi = t
    return np.stack([a + max(lo - d, 0.0) * (b - a) for d in offsets])


@dataclass
class CertifyResult:
    """What ``certify`` measured.

    Args:
        eps: the radii widths were measured at.
        rows: per centre: class, radii and widths per model.
        samples: compiled outputs checked against the exact model's intervals.
        outside: how many fell outside (0 for a sound model).
        worst: the largest distance outside, in float32 ulps (0 when none).
    """

    eps: List[float]
    rows: List[Dict[str, Any]] = field(default_factory=list)
    samples: int = 0
    outside: int = 0
    generic_outside: int = 0
    worst: float = 0.0
    bit_exact_at_0: float = 0.0
    boundary: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """JSON ready form."""
        return {"eps": self.eps, "rows": self.rows, "samples": self.samples, "outside": self.outside,
                "generic_outside": self.generic_outside, "bit_exact_at_0": self.bit_exact_at_0,
                "boundary": self.boundary}


def certify(doc: Dict[str, Any], centres: np.ndarray, eps: Sequence[float] = (0.0, 1e-4, 1e-3, 1e-2),
            run=None, n_random: int = 256, seed: int = 0,
            boundary: Sequence[float] = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)) -> CertifyResult:
    """Certify a Linear and ReLU network at each centre with both error models, and check the
    exact model against the compiled program.

    Args:
        doc: the float32 rounding model (bounds.export_rounding_model, params embedded).
        centres: input points [B, in].
        eps: radii at which output interval widths are reported.
        run: a function from a float32 array [N, in] to the compiled outputs [N, out] (the compiled
            program, one row per point), or None to skip the sample check.
        n_random: random points per centre and radius for the sample check (corners come on top).
        seed: the sampling seed.
        boundary: offsets of the near boundary points (``boundary_points``) between centre 0 and
            the first centre of another class; their radii are reported per model and the compiled
            outputs at them are checked too. Empty skips them.

    Returns:
        A CertifyResult.

    Raises:
        BoundsError: TS2146 when the model is not a Linear and ReLU chain.
    """
    layers = layers_from_model(doc)
    centres = np.asarray(centres, dtype=np.float64)
    res = CertifyResult(eps=[float(e) for e in eps])
    rad_e = radius(layers, centres, "exact")
    rad_g = radius(layers, centres, "generic")
    cls = predicted(layers, centres)
    widths = {}
    for e in eps:
        for m in ("exact", "generic"):
            lo, hi = propagate(layers, *input_box(centres, e), model=m)
            widths[(e, m)] = hi - lo
    lo0, hi0 = propagate(layers, *input_box(centres, 0.0), model="exact")
    res.bit_exact_at_0 = float(np.mean(lo0 == hi0))
    for i in range(centres.shape[0]):
        row = {"centre": i, "class": int(cls[i]), "radius_exact": float(rad_e[i]), "radius_generic": float(rad_g[i]),
               "radius_gain": (float(rad_e[i] / rad_g[i] - 1.0) if rad_g[i] > 0 else None), "widths": {}}
        for e in eps:
            we, wg = widths[(e, "exact")][i], widths[(e, "generic")][i]
            row["widths"][repr(float(e))] = {"exact_mean": float(we.mean()), "generic_mean": float(wg.mean()),
                                             "generic_over_exact": (float(wg.mean() / we.mean()) if we.mean() > 0
                                                                    else None)}
        res.rows.append(row)
    other = [j for j in range(1, centres.shape[0]) if cls[j] != cls[0]]
    near = None
    if boundary and other:
        near = boundary_points(layers, centres[0], centres[other[0]], boundary)
        re_, rg_ = radius(layers, near, "exact"), radius(layers, near, "generic")
        for d, p, x, g in zip(boundary, near, re_, rg_):
            res.boundary.append({"offset": float(d), "between": [0, other[0]], "radius_exact": float(x),
                                 "radius_generic": float(g), "certified_exact": bool(x > 0),
                                 "certified_generic": bool(g > 0)})
    if run is not None:
        worst = 0.0
        for i in range(centres.shape[0]):
            for j, e in enumerate(eps):
                pts = box_points(centres[i], e, n_random, seed=seed + 1000 * i + j)
                ys = np.asarray(run(pts), dtype=np.float32).astype(np.float64)
                lo, hi = propagate(layers, *input_box(centres[i:i + 1], e), model="exact")
                glo, ghi = propagate(layers, *input_box(centres[i:i + 1], e), model="generic")
                out = (ys < lo) | (ys > hi)
                res.samples += int(ys.size)
                res.outside += int(out.sum())
                res.generic_outside += int(((ys < glo) | (ys > ghi)).sum())
                if out.any():
                    d = np.maximum(lo - ys, ys - hi)[out]
                    ulp = np.spacing(np.abs(ys[out]).astype(np.float32)).astype(np.float64)
                    worst = max(worst, float((d / ulp).max()))
        if near is not None:     # the near boundary points at eps 0: one compiled output each
            ys = np.asarray(run(near.astype(np.float32)), dtype=np.float32).astype(np.float64)
            lo, hi = propagate(layers, *input_box(near, 0.0), model="exact")
            out = (ys < lo) | (ys > hi)
            res.samples += int(ys.size)
            res.outside += int(out.sum())
        res.worst = worst
    return res
