"""The GELU recount of row 04-01 (docs/ROUND_ONCE.md, "Derived bounds"): how many erf and tanh inputs of a
GELU the fast pairs do not certify, under FAST_BOUND (the measured default) and DERIVED_CERT (the derived
opt in), on synthetic pre activations. The counts run through the NumPy mirror of the generated Triton
pairs (kernel/pairmirror.py), so they are the GPU source's counts without a GPU; docs/data/gelu_uncertified.json
records them and this file recomputes every draw.

Inputs: draw d is numpy.random.default_rng(d).standard_normal(524288) times 2, rounded to float32 (x).
The erf form's argument is the float32 quotient x / RN32(sqrt 2); the tanh form's is
RN32(sqrt(2 / pi)) (x + 0.044715 x x x), every product and sum a float32 operation, left to right."""

import json
import math
import os

import numpy as np
import pytest

from truestar.kernel import pairmirror as M
from truestar.kernel import roundonce as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "docs", "data", "gelu_uncertified.json")
DRAWS, N, STD = 16, 524288, 2.0


def _record():
    with open(RECORD, encoding="utf-8") as f:
        return json.load(f)


def arguments(draw: int):
    """(erf argument, tanh argument) of draw ``draw``, float32."""
    x = (np.random.default_rng(draw).standard_normal(N) * STD).astype(np.float32)
    s2 = np.float32(math.sqrt(2.0))
    c, k = np.float32(math.sqrt(2.0 / math.pi)), np.float32(0.044715)
    with np.errstate(all="ignore"):
        a_erf = (x / s2).astype(np.float32)
        cube = ((k * x).astype(np.float32) * x).astype(np.float32) * x
        a_tanh = (c * (x + cube.astype(np.float32)).astype(np.float32)).astype(np.float32)
    return a_erf, a_tanh


def counts(name: str, a) -> dict:
    """Elements in the pair's certified range (live), and those of them the certificate does not pass
    under FAST_BOUND and under DERIVED_CERT (each takes the float64 sequence)."""
    ns = M.module([name])
    h, l, live = M.call(ns, f"_ro_{name}_pair", a)
    h, l, live = np.asarray(h), np.asarray(l), np.asarray(live).astype(bool)
    sure = ns["_ro_sure"]
    out = {"live": int(live.sum())}
    with np.errstate(all="ignore"):
        for key, b in (("fast", R.FAST_BOUND[name]), ("derived", R.DERIVED_CERT[name])):
            ok = np.asarray(sure(M._arr(h), M._arr(l), b)).astype(bool)
            out[key] = int((live & ~ok).sum())
    return out


@pytest.mark.parametrize("draw", range(DRAWS))
def test_gelu_uncertified_counts_match_the_record(draw):
    a_erf, a_tanh = arguments(draw)
    got = {"erf": counts("erf", a_erf), "tanh": counts("tanh", a_tanh)}
    rec = _record()["draws"]
    want = rec[draw] if draw < len(rec) else None
    assert want == {"draw": draw, **got}, json.dumps({"draw": draw, **got})


def test_the_record_summary_and_the_doc_agree():
    rec = _record()
    assert rec["inputs_per_draw"] == N and rec["std"] == STD and len(rec["draws"]) == DRAWS
    assert rec["bounds"] == {f: {"fast": R.FAST_BOUND[f], "derived": R.DERIVED_CERT[f]} for f in ("erf", "tanh")}
    for f in ("erf", "tanh"):
        for key in ("fast", "derived"):
            tot = sum(d[f][key] for d in rec["draws"])
            assert rec["summary"][f][key] == {"total": tot, "per_draw": round(tot / DRAWS, 2)}, (f, key)
    with open(os.path.join(ROOT, "docs", "ROUND_ONCE.md"), encoding="utf-8") as fh:
        doc = fh.read()
    s = rec["summary"]
    for f in ("erf", "tanh"):
        assert f"{s[f]['fast']['per_draw']:.2f}" in doc and f"{s[f]['derived']['per_draw']:.2f}" in doc, f
    assert "docs/data/gelu_uncertified.json" in doc
