"""Fit and measure sim:hexagon against real Snapdragon NPU outputs (docs/DEVICES.md section 7, P59).

Inputs are saved Qualcomm AI Hub battery runs (docs/QAIHUB.md). A set is one input seed:

    --set NAME=BUILD_DIR,RUNS_DIR,PREFIX

``BUILD_DIR/inputs_float.npz`` holds the inputs, ``RUNS_DIR/<PREFIX>float__<run>.npz`` the device
outputs. The shipped fit used three sets: FIT (seed 20261124), A (seed 20261128) and B (seed
20261129 with the MLP input times 2.5, which pushes the GELU input into the clamp region).

    python scripts/hexagon_sim_fit.py fit --set FIT=... --set A=... --set B=...
    python scripts/hexagon_sim_fit.py measure --set FIT=... --set A=... --set B=...
    python scripts/hexagon_sim_fit.py fixture tests/data/hexagon_npu_taps.npz --set FIT=... --set A=... --set B=...

``fit`` prints the constants of ``truestar.devsim.hexagon`` and their fit and held out scores:

* GELU: the device output is ``x * phi(x)`` rounded toward zero, x the linear layer's unrounded
  accumulator. Train: every point of the first set plus every other point (sorted by x) of the last
  set. Held out: the middle sets whole and the other half of the last set. One quadratic through
  zero for |x| < 0.6, a degree 5 polynomial of |x| for phi per sign above.
* softmax: the row normaliser is ``(1 + G) / s``, G a curve of the mantissa of s (the sum of
  exp(x - max)), 24 knots, fitted on the S26 rows of the first set only. Held out: every other set
  and both X Elite runs.

``measure`` prints, per set, run and tap, the error of sim:ieee-f16 and sim:hexagon against the
device and the ratio the conformance report uses (device error over simulated error, to float64).
``fixture`` writes the device taps the tests read.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

from truestar.conform import qaihub_battery as B
from truestar.conform.qaihub import _to_shape, match_outputs
from truestar.devsim import hexagon as H

RUNS = ("s26__tflite__npu", "s26__dlc__npu", "xelite__onnx__npu", "xelite__dlc__npu")
S26, XELITE = RUNS[0], RUNS[3]
BREAK = H.BREAK
GELU_DEGREE = 5
# the device's own scatter on the negative side is about 2e-5 (measured), so finer output steps
# carry no more weight than that
NEG_NOISE = 1e-5
KNOTS = 24


def r16(v):
    return np.asarray(v, np.float64).astype(np.float16).astype(np.float64)


def toward_zero16(v):
    return H.toward_zero16(torch.from_numpy(np.asarray(v, np.float64))).numpy()


def rel_l2(a, ref):
    n = np.linalg.norm(ref)
    return float(np.linalg.norm(a - ref) / n) if n else float(np.linalg.norm(a - ref))


class Set:
    def __init__(self, spec: str):
        self.name, rest = spec.split("=", 1)
        build, self.runs_dir, self.prefix = rest.split(",")
        self.arrs = dict(np.load(os.path.join(build, "inputs_float.npz")))
        self.f64 = B.float_reference(self.arrs)
        self._dev = {}

    def dev(self, run: str):
        if run not in self._dev:
            shapes = {t: self.f64[t].shape for t in B.FLOAT_TAPS}
            z = dict(np.load(os.path.join(self.runs_dir, f"{self.prefix}float__{run}.npz")))
            m = match_outputs(z, "float", shapes)
            self._dev[run] = {t: r16(_to_shape(m[t], shapes[t])) for t in B.FLOAT_TAPS if t in m}
        return self._dev[run]

    def fused_preactivation(self):
        """fc1 of the battery MLP on float16 rounded input, weight and bias, summed exactly."""
        fc1 = B.float_model().mlp.fc1
        return (r16(self.arrs["x_mlp"]) @ r16(fc1.weight.detach().numpy()).T
                + r16(fc1.bias.detach().numpy()))

    def softmax_input(self):
        """The encoder's attention scores as the device reads them: float16 q and k, an exact
        matmul rounded to float16, times the scale and not rounded again (folded into softmax)."""
        m = B.float_model().enc
        x = r16(self.arrs["x_enc"])
        bn, t, d = x.shape
        hd = d // m.h

        def lin(layer):
            y = x @ r16(layer.weight.detach().numpy()).T + r16(layer.bias.detach().numpy())
            return r16(y).reshape(bn, t, m.h, hd).transpose(0, 2, 1, 3)

        return r16(lin(m.q) @ lin(m.k).transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(hd))


# ----------------------------------------------------------------------------- GELU


def gelu_split(sets):
    """(x, device output, train mask, set index) over all sets (see the module docstring)."""
    xs, gs, tr, ix = [], [], [], []
    for i, s in enumerate(sets):
        x = s.fused_preactivation().ravel()
        t = np.zeros(x.size, bool)
        if i == 0:
            t[:] = True
        elif i == len(sets) - 1:
            t[np.argsort(x, kind="stable")[::2]] = True
        xs.append(x), gs.append(s.dev(S26)["mlp.fc1_gelu"].ravel()), tr.append(t)
        ix.append(np.full(x.size, i))
    return np.concatenate(xs), np.concatenate(gs), np.concatenate(tr), np.concatenate(ix)


def gelu_fit(x, g, train):
    ulp = np.spacing(np.abs(g).astype(np.float16)).astype(np.float64)
    mid = np.abs(g) + ulp / 2  # the middle of the values that round toward zero to g
    s = train & (np.abs(x) < BREAK) & (x != 0)
    v = np.stack([x[s], x[s] ** 2], 1) / ulp[s][:, None]
    out = {"mid": np.linalg.lstsq(v, np.sign(g[s]) * mid[s] / ulp[s], rcond=None)[0]}
    for side, sg, top in (("neg", -1, 3.03), ("pos", 1, 3.0)):
        s = train & (x * sg >= BREAK) & (x * sg < top)
        a = np.abs(x[s])
        out[side] = np.polyfit(a, mid[s] / a, GELU_DEGREE, w=a / np.maximum(ulp[s], NEG_NOISE))
    return out


def gelu_predict(coef, x):
    old = (H.MID, H.NEG_CURVE, H.POS_CURVE, H.NEG_ZERO, H.POS_ONE)
    try:
        H.MID, H.NEG_CURVE, H.POS_CURVE = (tuple(coef[k]) for k in ("mid", "neg", "pos"))
        H.NEG_ZERO, H.POS_ONE = H._root(H.NEG_CURVE, 0.0), H._root(H.POS_CURVE, 1.0)
        return H.gelu(torch.from_numpy(x)).numpy()
    finally:
        H.MID, H.NEG_CURVE, H.POS_CURVE, H.NEG_ZERO, H.POS_ONE = old


REGIONS = (("|x| < 0.6", lambda v: np.abs(v) < 0.6), ("0.6 <= |x| < 3", lambda v: (np.abs(v) >= 0.6) & (np.abs(v) < 3)),
           ("x >= 3", lambda v: v >= 3), ("x <= -3", lambda v: v <= -3), ("all", lambda v: v == v))


def gelu_scores(y, x, g, parts):
    rows = {}
    for name, m in parts.items():
        row = {"points": int(m.sum()), "rel_l2": rel_l2(y[m], g[m]), "max_abs": float(np.abs(y[m] - g[m]).max())}
        for rn, rf in REGIONS:
            k = m & rf(x)
            row[rn] = {"points": int(k.sum()), "bit_equal": float(np.mean(y[k] == g[k])) if k.any() else None}
        rows[name] = row
    return rows


# ----------------------------------------------------------------------------- softmax


def softmax_exact(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    s = e.sum(-1, keepdims=True)
    return e / s, s


def softmax_fit(sets):
    z = sets[0].softmax_input()
    pe, s = softmax_exact(z)
    factor = np.median(sets[0].dev(S26)["enc.softmax"] / pe, -1).ravel() - 1.0
    u = np.log2(np.frexp(s.ravel())[0] * 2.0) * KNOTS
    i = np.floor(u).astype(int) % KNOTS
    w = u - np.floor(u)
    a = np.zeros((u.size, KNOTS))
    a[np.arange(u.size), i] += 1 - w
    a[np.arange(u.size), (i + 1) % KNOTS] += w
    return np.linalg.lstsq(a, factor, rcond=None)[0]


def softmax_predict(knots, z):
    old = H.SOFTMAX_KNOTS
    try:
        H.SOFTMAX_KNOTS = tuple(knots)
        return r16(H.softmax(torch.from_numpy(z), -1).numpy())
    finally:
        H.SOFTMAX_KNOTS = old


def softmax_scores(knots, sets):
    rows = {}
    for i, s in enumerate(sets):
        z = s.softmax_input()
        ours, plain, ref = softmax_predict(knots, z), r16(softmax_exact(r16(z))[0]), s.f64["enc.softmax"]
        for run in (S26, XELITE):
            dev = s.dev(run)["enc.softmax"]
            rows[f"{s.name} {run} ({'fit' if i == 0 and run == S26 else 'held out'})"] = {
                "bit_equal": float(np.mean(ours == dev)), "bit_equal_plain_float16": float(np.mean(plain == dev)),
                "device_over_sim": rel_l2(dev, ref) / rel_l2(ours, ref),
                "device_over_plain_float16": rel_l2(dev, ref) / rel_l2(plain, ref),
                "rel_l2_to_device": rel_l2(ours, dev), "rel_l2_plain_to_device": rel_l2(plain, dev)}
    return rows


# ----------------------------------------------------------------------------- commands


def _fmt(c):
    return "(" + ", ".join(repr(float(v)) for v in c) + ")"


def cmd_fit(args):
    sets = [Set(s) for s in args.set]
    x, g, train, ix = gelu_split(sets)
    coef = gelu_fit(x, g, train)
    print("MID =", _fmt(coef["mid"]))
    print("NEG_CURVE =", _fmt(coef["neg"]))
    print("POS_CURVE =", _fmt(coef["pos"]))
    parts = {"fit": train}
    for i, s in enumerate(sets):
        if (~train & (ix == i)).any():
            parts[f"held out {s.name}"] = ~train & (ix == i)
    exact = r16(torch.nn.functional.gelu(torch.from_numpy(r16(x))).numpy())
    print(json.dumps({"gelu": {"refit": gelu_scores(gelu_predict(coef, x), x, g, parts),
                               "shipped": gelu_scores(H.gelu(torch.from_numpy(x)).numpy(), x, g, parts),
                               "exact_gelu_of_float16_input": gelu_scores(exact, x, g, parts)}}, indent=1))
    knots = softmax_fit(sets)
    print("SOFTMAX_KNOTS =", _fmt(knots))
    print(json.dumps({"softmax": {"refit": softmax_scores(knots, sets),
                                  "shipped": softmax_scores(H.SOFTMAX_KNOTS, sets)}}, indent=1))


def cmd_measure(args):
    rows = []
    for s in (Set(v) for v in args.set):
        sims = {p: B.simulated(p, s.arrs) for p in ("sim:ieee-f16", "sim:hexagon")}
        for run in RUNS:
            if not os.path.exists(os.path.join(s.runs_dir, f"{s.prefix}float__{run}.npz")):
                continue
            dev = s.dev(run)
            for t in B.FLOAT_TAPS:
                row = {"set": s.name, "run": run, "tap": t, "device_to_f64": rel_l2(dev[t], s.f64[t])}
                for p, out in sims.items():
                    row[p] = {"to_device": rel_l2(r16(out[t]), dev[t]),
                              "bit_equal": float(np.mean(r16(out[t]) == dev[t])),
                              "device_over_sim": row["device_to_f64"] / rel_l2(out[t], s.f64[t])}
                rows.append(row)
    print(json.dumps(rows, indent=1))


def cmd_fixture(args):
    sets = {s.name: s for s in (Set(v) for v in args.set)}
    fit, a, b = sets["FIT"], sets["A"], sets["B"]
    s26, xe = fit.dev(S26), fit.dev(XELITE)
    f16 = np.float16
    np.savez_compressed(
        args.out,
        s26_fc1_gelu=s26["mlp.fc1_gelu"].astype(f16), s26_fc2_relu=s26["mlp.fc2_relu"].astype(f16),
        s26_enc_out=s26["enc.out"].astype(f16), s26_conv_stem_c01=s26["conv.stem"][:, :2].astype(f16),
        s26_conv_out=s26["conv.out"].astype(f16), xelite_fc1_gelu=xe["mlp.fc1_gelu"].astype(f16),
        s26_softmax=s26["enc.softmax"].astype(f16),
        a_s26_fc1_gelu=a.dev(S26)["mlp.fc1_gelu"].astype(f16), b_s26_fc1_gelu=b.dev(S26)["mlp.fc1_gelu"].astype(f16),
        b_xelite_fc1_gelu=b.dev(XELITE)["mlp.fc1_gelu"].astype(f16),
        a_s26_softmax=a.dev(S26)["enc.softmax"].astype(f16), a_xelite_softmax=a.dev(XELITE)["enc.softmax"].astype(f16),
        b_s26_softmax=b.dev(S26)["enc.softmax"].astype(f16), a_s26_attn_out=a.dev(S26)["enc.attn_out"].astype(f16),
        a_s26_enc_out=a.dev(S26)["enc.out"].astype(f16),
        seeds=np.array([B.SEED, 20261128, 20261129]), b_mlp_scale=np.array(2.5),
    )
    print(args.out, os.path.getsize(args.out), "bytes")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "measure", "fixture"):
        p = sub.add_parser(name)
        if name == "fixture":
            p.add_argument("out")
        p.add_argument("--set", action="append", required=True, metavar="NAME=BUILD_DIR,RUNS_DIR,PREFIX")
    args = ap.parse_args(argv)
    {"fit": cmd_fit, "measure": cmd_measure, "fixture": cmd_fixture}[args.cmd](args)


if __name__ == "__main__":
    main()
