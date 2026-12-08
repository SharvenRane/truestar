"""Per call GEMM checksums and softmax and layer norm tripwires (kernel/checksums.py,
docs/CHECKSUMS.md, plan 0.4 insert 11b).

CPU tests. Each fails on the base commit (no truestar.kernel.checksums, no TRUESTAR_CHECKSUMS) and
passes here. What they show:

* soundness: kernels emulated at the edge of the premise (sequential, pairwise, split and truncating
  accumulation; 16 bit stores; an exp, a division and an rsqrt off by the most the premise allows) on
  adversarial inputs never breach;
* the tolerance is the derived one, not padded: an output moved just past it breaches, just inside it
  does not;
* detection: flips of exponent and high mantissa bits breach;
* the kernel layer runs the checks on later calls, refuses a breach with its code, and changes no
  output bit.
"""

import math

import numpy as np
import pytest
import torch

from truestar.codes import ts_code_of
from truestar.kernel import checksums as CS


# ----------------------------------------------------------------------------- emulated GEMM kernels


def _rz32(x: np.ndarray) -> np.ndarray:
    """float64 values truncated toward zero to float32 (a 24 bit significand that drops bits)."""
    r = x.astype(np.float32)
    over = np.abs(r.astype(np.float64)) > np.abs(x)
    r[over] = np.nextafter(r[over], np.float32(0))
    return r


def _seq(A, B, rnd):
    """C[i, j] = rnd(... rnd(rnd(0 + a0 b0) + a1 b1) ...): one rounding per fused multiply add."""
    A64, B64 = A.astype(np.float64), B.astype(np.float64)
    acc = np.zeros((A.shape[0], B.shape[1]), dtype=np.float32)
    for k in range(A.shape[1]):
        acc = rnd(acc.astype(np.float64) + np.outer(A64[:, k], B64[k]))
    return acc


def _pairwise(A, B):
    """Products rounded to float32, then a float32 pairwise tree over k."""
    P = (A[:, :, None].astype(np.float32) * B[None, :, :].astype(np.float32)).astype(np.float32)
    while P.shape[1] > 1:
        if P.shape[1] % 2:
            P = np.concatenate([P, np.zeros_like(P[:, :1])], axis=1)
        P = (P[:, 0::2] + P[:, 1::2]).astype(np.float32)
    return P[:, 0]


def _split(A, B, parts=4):
    """K split in parts, each a sequential float32 sum, the parts added in reverse order."""
    K = A.shape[1]
    cs = [_seq(A[:, i * K // parts:(i + 1) * K // parts], B[i * K // parts:(i + 1) * K // parts], lambda v: v.astype(np.float32))
          for i in range(parts)]
    acc = np.zeros_like(cs[0])
    for c in reversed(cs):
        acc = (acc + c).astype(np.float32)
    return acc


def _rn32(v):
    return v.astype(np.float32)


def _operands(kind, M, K, N, seed):
    g = np.random.default_rng(seed)
    if kind == "normal":
        return g.standard_normal((M, K)).astype(np.float32), g.standard_normal((K, N)).astype(np.float32)
    if kind == "scales":        # magnitudes over 40 binades, signs mixed
        A = (g.standard_normal((M, K)) * 2.0 ** g.integers(-20, 20, (M, K))).astype(np.float32)
        B = (g.standard_normal((K, N)) * 2.0 ** g.integers(-20, 20, (K, N))).astype(np.float32)
        return A, B
    if kind == "drift":         # every add of a truncating sum loses almost a full unit the same way
        A = np.full((M, K), 0.99 * 2.0 ** -24, dtype=np.float32)
        A[:, 0] = 1.0
        return A, np.ones((K, N), dtype=np.float32)
    if kind == "cancel":        # large terms that cancel, a small remainder
        A = g.standard_normal((M, K)).astype(np.float32) * np.float32(1e6)
        A[:, 1::2] = -A[:, 0::2]
        A[:, -1] = 1e-3
        return A, np.ones((K, N), dtype=np.float32)
    if kind == "tiny":          # products below the float32 normal range
        return (g.standard_normal((M, K)) * 1e-25).astype(np.float32), (g.standard_normal((K, N)) * 1e-20).astype(np.float32)
    raise ValueError(kind)


def _t(x):
    return torch.from_numpy(np.ascontiguousarray(x))[None]


KINDS = ("normal", "scales", "drift", "cancel", "tiny")
EMUL = {
    "seq_rn": lambda A, B: _seq(A, B, _rn32),
    "seq_rz": lambda A, B: _seq(A, B, _rz32),
    "pairwise": _pairwise,
    "split": _split,
    "torch": lambda A, B: (torch.from_numpy(A) @ torch.from_numpy(B)).numpy(),
}


@pytest.mark.parametrize("kind", KINDS)
def test_gemm_checksum_never_breaches_on_kernels_within_the_premise(kind):
    """Five accumulation orders and roundings (the truncating one at the premise's edge), float32,
    float16 and bfloat16 stores, with and without a bias: no breach, ratio at most 1."""
    worst = 0.0
    for seed in range(3):
        A, B = _operands(kind, 8, 192, 6, seed)
        bias = np.random.default_rng(seed + 9).standard_normal(6).astype(np.float32)
        for name, f in EMUL.items():
            C = f(A, B)
            for od, tdt in (("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)):
                Ct = _t(C).to(tdt)
                if od != "float32" and not torch.isfinite(Ct).all():
                    continue
                r = CS.gemm_check(_t(A), _t(B), Ct, od)
                assert not r.breach and r.ratio <= 1.0, (kind, name, od, r.worst)
                worst = max(worst, r.ratio)
            Cb = _seq(np.concatenate([A, np.ones((8, 1), np.float32)], 1), np.concatenate([B, bias[None]], 0), _rz32) \
                if name == "seq_rz" else f(A, B) + bias
            rb = CS.gemm_check(_t(A), _t(B), _t(Cb.astype(np.float32)), "float32", bias=torch.from_numpy(bias).reshape(1, 1, -1))
            assert not rb.breach, (kind, name, "bias", rb.worst)
    if kind == "drift":
        # the truncating sum loses K * 0.99 * 2**-24 of every row: the bound (2**-23 per add) is
        # within a factor of about 2 of that error, so it is not padding
        assert worst > 0.3


def test_gemm_tolerance_is_the_derived_one():
    """An element moved so that its row sum is just past the derived tolerance breaches; just inside,
    it does not. The located element is the moved one."""
    A, B = _operands("normal", 16, 128, 12, 3)
    C = _t(EMUL["seq_rn"](A, B))
    d = {}
    CS.gemm_check(_t(A), _t(B), C, detail=d)
    i, j = 5, 7
    room = float(d["row_tol"][0, i] - d["row_diff"][0, i])
    sign = 1.0 if float(C[0, i].double().sum() - torch.from_numpy(A[i]).double() @ torch.from_numpy(B).double().sum(-1)) >= 0 else -1.0
    for f, breach in ((1.02, True), (0.98, False)):
        C2 = C.clone().double()
        C2[0, i, j] += sign * room * f
        C2 = C2.float()
        r = CS.gemm_check(_t(A), _t(B), C2)
        assert r.breach == breach, (f, r.ratio)
        if breach:
            assert (0, i) in r.rows


@pytest.mark.parametrize("bit", list(range(23, 31)))
def test_gemm_checksum_catches_exponent_bit_flips(bit):
    """A flip of any exponent bit of one element of a 32 x 256 x 24 float32 GEMM breaches, with the
    element located (one row and one column breach). Bit 30 down to 23 on 20 random elements."""
    A, B = _operands("normal", 32, 256, 24, 4)
    C = torch.from_numpy(A) @ torch.from_numpy(B)
    g = np.random.default_rng(bit)
    for _ in range(20):
        i, j = int(g.integers(32)), int(g.integers(24))
        C2 = C.clone()
        C2.view(torch.int32)[i, j] ^= (1 << bit)
        r = CS.gemm_check(_t(A), _t(B), C2[None])
        if not torch.isfinite(C2[i, j]) or abs(float(C2[i, j]) - float(C[i, j])) > 1e-3 * float(C.abs().sum(1)[i]):
            assert r.breach and r.located == (0, i, j), (bit, i, j, float(C[i, j]), float(C2[i, j]))


def test_gemm_detection_rate_by_mantissa_bit():
    """A measurement, recorded in docs/CHECKSUMS.md: the share of single bit flips caught per bit
    position of a 64 x 1024 x 64 float32 GEMM of normal operands. A flip is caught when it moves
    the element by more than the row's tolerance (about K 2**-23 times the row's |A||B| sum, here
    about 5 against elements of size about 32): bit 22 (half the element) in most draws, the low
    bits (ulp drift, which the premise allows) never."""
    A, B = _operands("normal", 64, 1024, 64, 5)
    C = torch.from_numpy(A) @ torch.from_numpy(B)
    g = np.random.default_rng(0)
    rate = {}
    for bit in (22, 20, 18, 16, 14, 8, 0):
        hit = 0
        for _ in range(40):
            i, j = int(g.integers(64)), int(g.integers(64))
            C2 = C.clone()
            C2.view(torch.int32)[i, j] ^= (1 << bit)
            hit += CS.gemm_check(_t(A), _t(B), C2[None]).breach
        rate[bit] = hit / 40
    print("detection rate by bit:", rate)
    assert rate[22] >= 0.5 and rate[16] == rate[14] == rate[8] == rate[0] == 0.0, rate


def test_gemm_nonfinite_rules():
    A, B = _operands("normal", 4, 32, 4, 1)
    C = torch.from_numpy(A) @ torch.from_numpy(B)
    C2 = C.clone()
    C2[1, 2] = float("inf")
    r = CS.gemm_check(_t(A), _t(B), C2[None])
    assert r.breach and (0, 1) in r.rows                     # an overflow these operands cannot reach
    C2[1, 3] = float("-inf")                                # +inf and -inf in one row: its sum is NaN
    r = CS.gemm_check(_t(A), _t(B), C2[None])
    assert r.breach and (0, 1) in r.rows and r.ratio == math.inf
    big = np.full((4, 32), 3e37, np.float32)
    Cb = torch.from_numpy(big) @ torch.from_numpy(np.ones((32, 4), np.float32))   # a real overflow
    assert not torch.isfinite(Cb).all()
    assert not CS.gemm_check(_t(big), _t(np.ones((32, 4), np.float32)), Cb[None]).breach
    An = A.copy()
    An[0, 0] = np.nan
    r = CS.gemm_check(_t(An), _t(B), C[None])                 # row 0 has a NaN operand: not judged
    assert not r.breach and r.skipped.startswith("1 of 4 rows"), r.skipped


# ----------------------------------------------------------------------------- softmax


def _softmax_emul(x: np.ndarray, exp_rel=0.0, div_rel=0.0, rz=False, recompute=True):
    """exp(x - m) / sum exp(x - m) in float32 with the exp of the numerator off by exp_rel relative
    from the one in the sum, the division off by div_rel, the sum truncating when rz."""
    x = x.astype(np.float32)
    m = x.max(-1, keepdims=True)
    a = (x - m).astype(np.float32)
    e = np.exp(a.astype(np.float64)).astype(np.float32)
    S = np.zeros(x.shape[:-1] + (1,), np.float32)
    for k in range(x.shape[-1]):
        v = S.astype(np.float64) + e[..., k:k + 1]
        S = _rz32(v) if rz else v.astype(np.float32)
    num = (e.astype(np.float64) * (1 + exp_rel)).astype(np.float32) if recompute else e
    q = num.astype(np.float64) / S.astype(np.float64) * (1 + div_rel)
    return q


@pytest.mark.parametrize("od,tdt", [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)])
def test_softmax_tripwire_never_breaches_within_the_premise(od, tdt):
    g = np.random.default_rng(0)
    rows = [g.standard_normal((6, 512)) * 30, g.standard_normal((4, 7)), np.zeros((2, 64)),
            g.standard_normal((3, 1)), np.r_[[0.0], np.full(999, -200.0)][None]]
    masked = g.standard_normal((3, 33))
    masked[:, 5:] = -np.inf
    rows.append(masked)
    for x in rows:
        for er in (0.0, CS.EXP_REL * 0.999, -CS.EXP_REL * 0.999):
            for dr in (0.0, CS.DIV_REL * 0.999, -CS.DIV_REL * 0.999):
                for rz in (False, True):
                    q = _softmax_emul(x, er, dr, rz)
                    p = torch.from_numpy(q).to(tdt)
                    r = CS.softmax_tripwire(p, od)
                    assert not r.breach, (od, x.shape, er, dr, rz, r.why)
        p = torch.softmax(torch.from_numpy(x).float(), -1).to(tdt)
        assert not CS.softmax_tripwire(p, od).breach


def test_softmax_tripwire_rules():
    x = torch.randn(8, 300)
    p = torch.softmax(x, -1)
    nanrow = torch.softmax(torch.tensor([[0.0, float("nan"), 1.0]]), -1)        # all NaN: not judged
    r = CS.softmax_tripwire(nanrow)
    assert torch.isnan(nanrow).all() and not r.breach and r.skipped_rows == 1
    for mutate, why in ((lambda q: q.__setitem__((2, 3), float("nan")), "NaN"),
                        (lambda q: q.__setitem__((2, 3), float("inf")), "infinite"),
                        (lambda q: q.__setitem__((2, 3), -q[2, 3]), "negative"),
                        (lambda q: q.__setitem__((2, 3), 0.5 + q[2, 3]), "sums")):
        q = p.clone()
        mutate(q)
        r = CS.softmax_tripwire(q)
        assert r.breach and r.rows == [2] and why in r.why, r.why
    q = p.clone()
    q[2, 3] = -0.0 if q[2, 3] == 0 else q[2, 3]
    q2 = p.clone()
    q2[2, 3] = -0.0                                          # a sign bit no softmax sets
    assert CS.softmax_tripwire(q2).breach


def test_softmax_bound_is_the_derived_one():
    """A row sum moved just past the bound breaches; just inside, it does not."""
    n = 256
    lo, hi, top = CS.softmax_bounds(n)
    p = torch.full((1, n), 1.0 / n, dtype=torch.float64)
    gs = CS.gamma(n, CS.U64)
    for target, breach in ((hi * (1 + gs) * 1.0001, True), (hi * 0.99999 + 0 * lo, False), (lo * (1 - gs) * 0.9999, True)):
        q = p * (target / float(p.sum()))
        assert CS.softmax_tripwire(q, "float64").breach == breach, target
    assert hi - 1 < 2e-4 and 1 - lo < 2e-4


# ----------------------------------------------------------------------------- layer norm


def _ln_emul(x, eps, w=None, b=None, rs_rel=0.0, rz=False, order="fwd"):
    """Layer norm in float32 ops: mean and variance as sequential float32 sums (truncating when rz,
    in reverse order when order is "rev"), rsqrt off by rs_rel, then (x - mean) * r * w + b."""
    x = x.astype(np.float32)
    n = x.shape[-1]
    idx = range(n) if order == "fwd" else range(n - 1, -1, -1)
    rnd = _rz32 if rz else _rn32
    s = np.zeros(x.shape[0], np.float32)
    for k in idx:
        s = rnd(s.astype(np.float64) + x[:, k])
    mean = rnd(s.astype(np.float64) / n)
    d = rnd(x.astype(np.float64) - mean[:, None].astype(np.float64))
    v = np.zeros(x.shape[0], np.float32)
    for k in idx:
        v = rnd(v.astype(np.float64) + rnd(d[:, k].astype(np.float64) ** 2))
    var = rnd(v.astype(np.float64) / n)
    a = rnd(var.astype(np.float64) + eps)
    r = (1.0 / np.sqrt(a.astype(np.float64)) * (1 + rs_rel)).astype(np.float32)
    z = rnd(d.astype(np.float64) * r[:, None])
    if w is not None:
        z = rnd(z.astype(np.float64) * w)
    if b is not None:
        z = rnd(z.astype(np.float64) + b)
    return z


@pytest.mark.parametrize("od,tdt", [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)])
def test_layer_norm_tripwire_never_breaches_within_the_premise(od, tdt):
    g = np.random.default_rng(1)
    n = 96
    w = (g.standard_normal(n) * 3).astype(np.float32)
    b = (g.standard_normal(n) * 5).astype(np.float32)
    rows = np.concatenate([
        g.standard_normal((4, n)),
        1e4 + g.standard_normal((4, n)) * 1e-3,          # a large offset, a tiny spread (cancellation)
        np.full((2, n), 7.25),                            # a constant row
        g.standard_normal((2, n)) * 1e-4,                 # a spread below sqrt(eps)
        g.standard_normal((2, n)) * 1e5,
    ]).astype(np.float32)
    for eps in (1e-5, 1e-12):
        for rs in (0.0, CS.RSQRT_REL * 0.999, -CS.RSQRT_REL * 0.999):
            for rz in (False, True):
                for order in ("fwd", "rev"):
                    for ww, bb in ((None, None), (w, b)):
                        y = _ln_emul(rows, eps, ww, bb, rs, rz, order)
                        yt = torch.from_numpy(y).to(tdt)
                        r = CS.layer_norm_tripwire(torch.from_numpy(rows), yt, eps,
                                                   None if ww is None else torch.from_numpy(ww),
                                                   None if bb is None else torch.from_numpy(bb), od)
                        assert not r.breach, (od, eps, rs, rz, order, ww is None, r.why)
        yt = torch.nn.functional.layer_norm(torch.from_numpy(rows), (n,), torch.from_numpy(w), torch.from_numpy(b), eps)
        assert not CS.layer_norm_tripwire(torch.from_numpy(rows), yt.to(tdt), eps, torch.from_numpy(w),
                                          torch.from_numpy(b), od).breach


def test_layer_norm_tripwire_catches_high_bit_flips_and_nonfinite():
    g = np.random.default_rng(2)
    x = torch.from_numpy(g.standard_normal((16, 128)).astype(np.float32))
    y = torch.nn.functional.layer_norm(x, (128,))
    caught = 0
    for t in range(64):
        i, j, bit = t % 16, (7 * t) % 128, 21 + t % 10      # bits 21 to 30
        y2 = y.clone()
        y2.view(torch.int32)[i, j] ^= (1 << bit)
        r = CS.layer_norm_tripwire(x, y2, 1e-5)
        caught += r.breach
        assert r.breach or abs(float(y2[i, j]) - float(y[i, j])) < 1e-4, (bit, float(y[i, j]), float(y2[i, j]))
    assert caught >= 60
    y3 = y.clone()
    y3[4, 4] = float("nan")
    assert CS.layer_norm_tripwire(x, y3, 1e-5).rows == [4]
    x4 = x.clone()
    x4[4, 0] = float("inf")
    assert not CS.layer_norm_tripwire(x4, y3, 1e-5).breach     # a non finite input row is not judged


# ----------------------------------------------------------------------------- the switch and the kernel layer


def test_switch_values(monkeypatch):
    monkeypatch.delenv("TRUESTAR_CHECKSUMS", raising=False)
    assert CS.mode() == "off" and not CS.enabled()
    for v, m in (("gemm", "gemm"), ("all", "all"), ("1", "all"), ("tripwires", "tripwires"), ("OFF", "off")):
        monkeypatch.setenv("TRUESTAR_CHECKSUMS", v)
        assert CS.mode() == m
    monkeypatch.setenv("TRUESTAR_CHECKSUMS", "loose")
    with pytest.raises(CS.ChecksumsSwitchError) as e:
        CS.mode()
    assert ts_code_of(e.value) == "TS2313"


def _program():
    import torch.nn as nn

    from truestar import ir

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(16, 32)
            self.l2 = nn.Linear(32, 8, bias=False)
            self.ln = nn.LayerNorm(16)

        def forward(self, x):
            h = self.l1(self.ln(x))               # an output of its own: the biased GEMM is stored
            return torch.softmax(self.l2(torch.tanh(h)), dim=-1), x @ x.t(), h

    torch.manual_seed(0)
    m = M()
    x = torch.randn(4, 16)
    return ir.import_module(m, (x,)), x


def test_kernel_layer_runs_the_checks_and_changes_no_bit(monkeypatch):
    """With TRUESTAR_CHECKSUMS=all, later calls of a compiled CPU program get the GEMM checksums
    (the linear with its bias, the one without, the matmul), the softmax tripwire and the layer norm
    tripwire; every output bit equals the run with the switch off."""
    from truestar.compiler import compile_program

    prog, x = _program()
    monkeypatch.delenv("TRUESTAR_CHECKSUMS", raising=False)
    cp0 = compile_program(prog, "cpu", "float32")
    ref = [cp0([x * (k + 1)]) for k in range(3)]
    monkeypatch.setenv("TRUESTAR_CHECKSUMS", "all")
    CS.reset_total()
    cp = compile_program(prog, "cpu", "float32")
    got = [cp([x * (k + 1)]) for k in range(3)]
    for a, b in zip(ref, got):
        for u, v in zip(a, b):
            assert torch.equal(u.view(torch.int32), v.view(torch.int32))
    t = CS.total()
    assert t["checked"].get("gemm", 0) >= 2 * 2 and t["checked"].get("softmax", 0) >= 2, t
    assert t["checked"].get("layer_norm", 0) >= 2 and not t["breaches"], t
    assert max(t["worst_ratio"].values()) <= 1.0


def test_kernel_layer_refuses_a_breach(monkeypatch):
    """A fault injected into a GEMM output on a later call is refused with TS2310 by the program call."""
    from truestar.compiler import compile_program

    prog, x = _program()
    monkeypatch.setenv("TRUESTAR_CHECKSUMS", "gemm")
    cp = compile_program(prog, "cpu", "float32")
    cp([x])
    real = CS.check_call

    def faulty(k, inputs, outs, **kw):
        from truestar.kernel import projcheck

        if projcheck.gemm_form(k) is not None or CS.biased_gemm_form(k) is not None:
            o = dict(outs)
            name = k.outputs[0].name
            o[name] = outs[name].clone()
            o[name].reshape(-1).view(torch.int32)[0] ^= (1 << 29)
            outs = o
        return real(k, inputs, outs, **kw)

    monkeypatch.setattr(CS, "check_call", faulty)
    with pytest.raises(Exception) as e:
        cp([x])
    assert ts_code_of(e.value) == "TS2310", repr(e.value)


def test_kernel_forms_are_matched():
    from truestar.compiler import compile_program
    from truestar.kernel import projcheck

    prog, x = _program()
    cp = compile_program(prog, "cpu", "float32")
    cp([x])
    kinds = set()
    for _, s in cp.plan.all_steps():
        ck = getattr(s, "ck", None)
        if s.kind == "kernel" and ck is not None:
            k = ck.kernel
            if projcheck.gemm_form(k) is not None:
                kinds.add("gemm")
            elif CS.biased_gemm_form(k) is not None:
                kinds.add("biased_gemm")
            elif CS.softmax_form(k) is not None:
                kinds.add("softmax")
            elif CS.layer_norm_form(k) is not None:
                kinds.add("layer_norm")
    assert {"gemm", "biased_gemm", "softmax", "layer_norm"} <= kinds, kinds


def test_coverage_names_the_contractions_it_does_not_check():
    """A GEMM with an activation fused after its sum is a contraction no check reads (its plain sum
    is never stored); kernel_kind says so instead of passing it silently."""
    import torch.nn as nn

    from truestar import ir
    from truestar.compiler import compile_program

    m = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
    x = torch.randn(3, 8)
    cp = compile_program(ir.import_module(m, (x,)), "cpu", "float32")
    cp([x])
    cov = CS.coverage(cp)
    assert cov.get("contraction, not covered") and (cov.get("gemm") or cov.get("gemm+bias")), cov


def test_residual_gemm_is_checked(monkeypatch):
    """x + x W^T (a residual added in the GEMM's kernel, after the sum is rounded) is checked as a
    GEMM plus an addend over all its output axes; a fault in its output is refused."""
    import torch.nn as nn

    from truestar import ir
    from truestar.compiler import compile_program

    class Res(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(24, 24, bias=False)

        def forward(self, x):
            return x + self.l(x)

    torch.manual_seed(1)
    m, x = Res(), torch.randn(2, 5, 24)
    monkeypatch.setenv("TRUESTAR_CHECKSUMS", "gemm")
    cp = compile_program(ir.import_module(m, (x,)), "cpu", "float32")
    assert CS.coverage(cp).get("gemm+bias"), CS.coverage(cp)
    CS.reset_total()
    for k in range(3):
        cp([x * (k + 1)])
    t = CS.total()
    assert t["checked"].get("gemm", 0) >= 2 and not t["breaches"], t
    real = CS.check_call

    def faulty(k, inputs, outs, **kw):
        if CS.biased_gemm_form(k) is not None:
            o = {n: v.clone() for n, v in outs.items()}
            next(iter(o.values())).reshape(-1).view(torch.int32)[7] ^= (1 << 28)
            outs = o
        return real(k, inputs, outs, **kw)

    monkeypatch.setattr(CS, "check_call", faulty)
    with pytest.raises(Exception) as e:
        cp([x])
    assert ts_code_of(e.value) == "TS2310" and "single faulty element" in str(e.value), repr(e.value)
