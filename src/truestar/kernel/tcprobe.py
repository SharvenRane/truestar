"""Probe records: a device run that confirms or contradicts a matrix instruction's published model.

The window lemma (kernel/tcwindow.py) is about a model. Before the AMD route would ever leave the int8
engine, a run on the device itself must agree with that model, instruction by instruction. This
module holds the probe (vectors, the record, its checks); ``scripts/tc_probe_amd.py`` runs it on a
ROCm machine. A "device" here is a function ``tile(A, B, C) -> D`` over a batch of tiles
(``A`` [T, M, K], ``B`` [T, K, M], ``C`` [T, M, M], float64 values exact in the operand format and
in float32), computing ``D = A B + C`` with one chain of the instruction under test.
``triton_device`` in scripts/tc_probe_amd.py is the GPU one (kept out of the package, so no
kernel Truestar ships changes); ``model_device`` stands in for it with the published model
(records it writes are marked simulated and are never accepted by the route).

What one probe run measures, per instruction:

1. **Truncation sweep** (the method of the PyTorch blog "Some matrix multiplication engines are not
   as accurate as we thought", in Truestar's own form): run a random ensemble once, then clear the
   lowest ``b`` fraction bits of every float32 output for ``b = 0 .. 23`` and count the outputs that
   did not change. The largest ``b`` that changes nothing is the number of low bits the unit never
   produced, so ``23 - b`` is the accumulator's effective fraction width. A unit that rounds its
   sum to nearest float32 uses all 23.
2. **Feature vectors**: hand built dot products aimed at each published parameter (the product
   window edge, the group of 8, c added after the products, both round down stages, the final
   rounding, cancellation, unnormalized products, a zero product's exponent), each compared bit for
   bit with the model; and a window sweep (one product 1 plus seven products 2**-k, k = 20 .. 34)
   whose last surviving k is the product window.
3. **Digit chains**: the fp16 engine's own computation (integer digits, chains of three instructions
   from C = 1.5 * 2**23, worst and random digits, K = 16, 64, 128), compared with the exact integer
   sums. This is the route's claim measured directly.
4. **Random ensemble**: at least ``PROBE_MIN_RANDOM`` outputs from five kinds of inputs (normal,
   normal with a nonzero C, wide exponent spread, nearly cancelling pairs, subnormal products),
   compared bit for bit with the model.

Measured but not compared (the publications do not state them, tcwindow.UNKNOWN): the sign of a zero
result. Those rows carry ``"compare": false``.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from ..devsim import tensorcore as tc
from . import tcexact as X
from . import tcwindow as W

SCHEMA = "truestar.tcprobe/1"
PROBE_MIN_RANDOM = 1_000_000
SWEEP_K = tuple(range(20, 35))

Device = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _hex(x: float) -> str:
    return float(x).hex()


def digest(rec: Dict) -> str:
    """sha256 of a record's canonical JSON, the ``digest`` field left out."""
    body = {k: v for k, v in rec.items() if k != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- devices


def model_device(ins: W.Instruction) -> Device:
    """The published model of ``ins`` as a device (for the CPU self test and for comparisons)."""
    unit = W.rule_unit(ins)

    def run(a, b, c):
        return tc.unit_matmul(a, b, c, unit, ins.fmt)
    return run


# ----------------------------------------------------------------------------- vectors


@dataclass
class Feature:
    """One feature vector: ``a . b + c`` in the first output of a tile."""
    name: str
    a: List[float]
    b: List[float]
    c: float
    compare: bool = True     # False: the property is unknown (measured, recorded, not compared)


def features(fmt: str) -> List[Feature]:
    """Feature vectors (K = 16, the rest zero) for each published parameter, in Truestar's words."""
    m = 2.0 ** -12
    out = [
        Feature("window_edge_cut_toward_zero", [1.0, 1.5 * m], [1.0, m], 0.0),
        Feature("window_edge_cut_toward_zero_neg", [-1.0, -1.5 * m], [1.0, m], 0.0),
        Feature("final_round_to_nearest", [1.0, 1.5 * m], [1.0, 2 * m], 0.0),
        Feature("unnormalized_product_kept", [1.5, m, m, m], [1.5, 2 * m, m, m], 0.0),
        Feature("unnormalized_product_cut", [2.25, m, m, m], [1.0, 2 * m, m, m], 0.0),
        Feature("c_after_products", [m / 2, m / 2, m], [m, m, m], 1.0),
        Feature("c_rounded_down_pos", [1.0], [1.0], 2.0 ** -24 + 2.0 ** -26),
        Feature("c_rounded_down_neg", [-1.0], [1.0], -(2.0 ** -24 + 2.0 ** -26)),
        Feature("cancellation_drops_c_pos", [2.0 ** 15, -(2.0 ** 15)], [2.0 ** 14, 2.0 ** 14], 16.0),
        Feature("cancellation_drops_c_neg", [2.0 ** 15, -(2.0 ** 15)], [2.0 ** 14, 2.0 ** 14], -16.0),
        Feature("product_sum_round_down_32", [-(2.0 ** -13), 2.0 ** -17], [2.0 ** -12, -(2.0 ** -16)], 1.0),
        Feature("normalized_round_down_31", [2.0 ** -11, (1 + 2.0 ** -8) * m], [2.0 ** -11, 2.0 ** -11],
                2 - 2.0 ** -22),
        Feature("zero_product_reads_no_exponent", [0.0, 2.0 ** -14], [2.0 ** 15, 2.0 ** -14], 0.0),
        Feature("zero_result_sign_cancel", [1.0, -1.0], [1.0, 1.0], 0.0, compare=False),
        Feature("zero_result_sign_cut", [2.0 ** 15, -(2.0 ** 15)], [2.0 ** 14, 2.0 ** 14], 16.0, compare=False),
    ]
    for j in (2, 8, 9, 16):
        a = [0.0] * 16
        a[0] = a[j - 1] = m
        out.append(Feature(f"group_of_8_j{j}", list(a), list(a), 1.0))
    for k in SWEEP_K:
        h = k // 2
        out.append(Feature(f"window_sweep_k{k}", [1.0] + [2.0 ** -h] * 7, [1.0] + [2.0 ** -(k - h)] * 7, 0.0))
    if fmt == "bf16":
        out += [Feature(f"subnormal_norm_j{j}", [2.0 ** -70, 2.0 ** -75, 2.0 ** -77],
                        [2.0 ** -70, 2.0 ** -75, 2.0 ** -(77 + j)], 2.0 ** -127 - 2.0 ** -140) for j in (3, 4)]
        out += [Feature("zero_c_exponent_minus_126", [2.0 ** -75, 2.0 ** -76], [2.0 ** -75, 2.0 ** -82], 0.0),
                Feature("product_overflow", [1.5 * 2.0 ** 64, 1.5 * 2.0 ** 64], [1.5 * 2.0 ** 63, -1.5 * 2.0 ** 63],
                        0.0)]
    return out


def _tiles_of(feats: List[Feature], m: int, k: int = 16):
    T = len(feats)
    a = np.zeros((T, m, k))
    b = np.zeros((T, k, m))
    c = np.zeros((T, m, m))
    for t, f in enumerate(feats):
        a[t, 0, :len(f.a)] = f.a
        b[t, :len(f.b), 0] = f.b
        c[t, 0, 0] = f.c
    return a, b, c


def _repr(x: np.ndarray, fmt: str) -> np.ndarray:
    import torch
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[fmt]
    return torch.tensor(x).to(dt).double().numpy()


def random_tiles(fmt: str, n_out: int, m: int = 16, k: int = 16, seed: int = 20261205):
    """At least ``n_out`` outputs in five ensemble kinds; values exact in ``fmt``, C in float32."""
    rs = np.random.RandomState(seed)
    T = max(5, -(-n_out // (m * m)))
    spread = 6 if fmt == "fp16" else 30
    a = rs.standard_normal((T, m, k))
    b = rs.standard_normal((T, k, m))
    c = np.zeros((T, m, m))
    kind = np.arange(T) % 5
    c[kind == 1] = rs.standard_normal((int((kind == 1).sum()), m, m))
    wide = kind == 2
    a[wide] *= 2.0 ** rs.randint(-spread, spread + 1, size=(int(wide.sum()), m, k))
    b[wide] *= 2.0 ** rs.randint(-spread, spread + 1, size=(int(wide.sum()), k, m))
    can = kind == 3
    a[can, :, 1::2] = -a[can, :, 0::2] * (1 + 2.0 ** -8 * rs.randint(-3, 4, size=a[can, :, 1::2].shape))
    b[can, 1::2, :] = b[can, 0::2, :]
    c[can] = rs.standard_normal((int(can.sum()), m, m)) * 2.0 ** -10
    sub = kind == 4
    lo = -12 if fmt == "fp16" else -70
    a[sub] *= 2.0 ** lo
    b[sub] *= 2.0 ** lo
    lim = 6e4 if fmt == "fp16" else 1e30
    a, b = _repr(np.clip(a, -lim, lim), fmt), _repr(np.clip(b, -lim, lim), fmt)
    return a, b, np.float32(c).astype(np.float64)


def digit_tiles(m: int = 16, seed: int = 9):
    """The fp16 engine's digit planes: (A planes, B planes) per case, worst and random, K 16 to 128."""
    rs = np.random.RandomState(seed)
    out = []
    for kb in (16, 64, 128):
        worst_a = [np.full((m, kb), 127.0), np.full((m, kb), -64.0), np.full((m, kb), 64.0)]
        worst_b = [np.full((kb, m), 127.0), np.full((kb, m), 64.0), np.full((kb, m), -64.0)]
        rnd_a = [rs.randint(-X.TOP_MAX, X.TOP_MAX + 1, size=(m, kb)).astype(float)] + \
            [rs.randint(-X.LOW_MAX, X.LOW_MAX + 1, size=(m, kb)).astype(float) for _ in range(2)]
        rnd_b = [rs.randint(-X.TOP_MAX, X.TOP_MAX + 1, size=(kb, m)).astype(float)] + \
            [rs.randint(-X.LOW_MAX, X.LOW_MAX + 1, size=(kb, m)).astype(float) for _ in range(2)]
        out += [(worst_a, worst_b), (rnd_a, rnd_b)]
    return out


# ----------------------------------------------------------------------------- the run


def sweep(d: np.ndarray) -> Dict:
    """Truncation sweep over float32 outputs ``d``: per b, how many outputs keep their bits when the
    lowest b fraction bits are cleared."""
    bits = np.asarray(d, dtype=np.float32).view(np.uint32)
    fin = np.isfinite(np.asarray(d, dtype=np.float32))
    rows, unchanged = [], 0
    for nb in range(24):
        cut = bits & np.uint32((0xFFFFFFFF << nb) & 0xFFFFFFFF)
        eq = int(((cut == bits) | ~fin).sum())
        rows.append({"bits": nb, "unchanged": eq, "n": int(bits.size)})
        if eq == bits.size:
            unchanged = nb
    return {"never_set_low_bits": unchanged, "effective_fraction_bits": 23 - unchanged, "per_bits": rows}


def run_probe(ins: W.Instruction, device: Device, *, observed: Optional[Callable[[], Dict]] = None,
              n_random: int = PROBE_MIN_RANDOM, tile: int = 16, simulated: bool = False,
              meta: Optional[Dict] = None) -> Dict:
    """Run every probe of the module docstring on ``device`` and return the record (digest set)."""
    model = model_device(ins) if ins.gen else None
    seen: Dict[str, int] = {}

    def dev(a, b, c):
        d = device(a, b, c)
        if observed:
            for name, n in observed().items():
                seen[W.canon(name)] = seen.get(W.canon(name), 0) + n
        return d

    feats = features(ins.fmt)
    fa, fb, fc = _tiles_of(feats, tile)
    fd = dev(fa, fb, fc)[:, 0, 0]
    fm = model(fa, fb, fc)[:, 0, 0] if model else [None] * len(feats)
    rows = []
    for f, d, mo in zip(feats, fd, fm):
        match = None if mo is None or not f.compare else bool(
            np.float32(d).view(np.uint32) == np.float32(mo).view(np.uint32) or (np.isnan(d) and np.isnan(mo)))
        rows.append({"name": f.name, "a": [_hex(x) for x in f.a], "b": [_hex(x) for x in f.b], "c": _hex(f.c),
                     "device": _hex(d), "model": None if mo is None else _hex(mo), "compare": f.compare,
                     "match": match})
    kept = [k for k in SWEEP_K for f, d in zip(feats, fd) if f.name == f"window_sweep_k{k}" and d > 1.0]
    window = max(kept) if kept else None     # the last k whose seven 2**-k products survive
    # digit chains of the fp16 engine (fp16 and bf16 hold the digits exactly)
    n_chain = exact_chain = 0
    for da, db in digit_tiles(tile):
        for pairs in (((0, 0),), ((0, 1), (1, 0)), ((0, 2), (1, 1), (2, 0))):
            acc = np.full((1, tile, tile), X._RN)
            ex = 0
            for p, q in pairs:
                acc = dev(da[p][None], db[q][None], acc)
                ex = ex + da[p].astype(np.int64) @ db[q].astype(np.int64)
            n_chain += ex.size
            exact_chain += int((acc[0] - X._RN == ex).sum())
    # random ensemble
    ra, rb, rc = random_tiles(ins.fmt, n_random, tile)
    rd = dev(ra, rb, rc)
    rand = {"n": int(rd.size), "equal": None, "first_mismatch": None}
    if model:
        rm = model(ra, rb, rc)
        same = (np.float32(rd).view(np.uint32) == np.float32(rm).view(np.uint32)) | (np.isnan(rd) & np.isnan(rm))
        rand["equal"] = int(same.sum())
        if not same.all():
            t, i, j = (int(v) for v in np.argwhere(~same)[0])
            rand["first_mismatch"] = {"tile": t, "row": i, "col": j, "device": _hex(rd[t, i, j]),
                                      "model": _hex(rm[t, i, j])}
    compared = [r for r in rows if r["compare"]]
    if not ins.gen:
        verdict = "no_model"
    elif (all(r["match"] for r in compared) and exact_chain == n_chain and rand["equal"] == rand["n"]
          and (simulated or W.canon(ins.name) in seen)):
        verdict = "confirms"
    else:
        verdict = "contradicts"
    rec = {
        "schema": SCHEMA, "arch": ins.arch, "instruction": W.canon(ins.name), "fmt": ins.fmt, "k": ins.k,
        "rule": ins.gen, "rule_digest": W.rule_digest(ins), "simulated": bool(simulated),
        "date": datetime.date.today().isoformat(), "tile": tile,
        "observed_instructions": seen, "sweep": sweep(rd), "product_window_from_sweep": window,
        "features": rows, "digit_chains": {"n": n_chain, "exact": exact_chain}, "random": rand,
        "verdict": verdict, **(meta or {}),
    }
    rec["digest"] = digest(rec)
    return rec


def record_problems(rec: Dict, ins: W.Instruction) -> List[str]:
    """Why a record does not confirm ``ins`` under the current rule (empty: it does)."""
    p = []
    if rec.get("schema") != SCHEMA:
        p.append(f"schema {rec.get('schema')!r} is not {SCHEMA}")
    if rec.get("digest") != digest(rec):
        p.append("digest does not match the record's content")
    if rec.get("simulated", True):
        p.append("simulated record (the model stood in for the device)")
    if rec.get("arch") != ins.arch or W.canon(str(rec.get("instruction", ""))) != W.canon(ins.name):
        p.append(f"record is for {rec.get('arch')} {rec.get('instruction')}")
    if rec.get("rule_digest") != W.rule_digest(ins):
        p.append("rule digest differs: the record was made for another version of the rule")
    if W.canon(ins.name) not in {W.canon(k) for k in (rec.get("observed_instructions") or {})}:
        p.append(f"{ins.name} was not seen in the probed kernels' assembly")
    feats = rec.get("features") or []
    bad = [f.get("name") for f in feats if f.get("compare") and not f.get("match")]
    if not feats or bad:
        p.append(f"feature vectors differ from the model: {', '.join(map(str, bad[:5])) or 'none recorded'}")
    ch = rec.get("digit_chains") or {}
    if not ch.get("n") or ch.get("exact") != ch.get("n"):
        p.append(f"digit chains exact {ch.get('exact')} of {ch.get('n')}")
    rnd = rec.get("random") or {}
    if (rnd.get("n") or 0) < PROBE_MIN_RANDOM or rnd.get("equal") != rnd.get("n"):
        p.append(f"random ensemble equal {rnd.get('equal')} of {rnd.get('n')} (at least {PROBE_MIN_RANDOM} needed)")
    if rec.get("verdict") != "confirms":
        p.append(f"verdict {rec.get('verdict')!r}")
    return p
