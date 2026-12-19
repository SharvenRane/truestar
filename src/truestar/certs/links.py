"""Links from certificates to the running code: the bound the code actually uses, read from the code.

Each link takes one grid point of a certificate and returns the code's bound there as forms over the
certificate's scales, computed by calling the code's own functions (or reading its constants) and
evaluating the result exactly: a float constant is taken at its exact binary value, an IR expression
the code builds is evaluated over ``Fraction``. ``slack`` is the relative amount the code's float64
evaluation of the bound can lose, when the code claims to cover it; the checker then needs
``proven <= code * (1 - slack)``.

A link raises ``CertError`` (TS222) when the code no longer applies the bound the certificate is about
(a renamed constant, a rule that no longer fires): the certificate then needs updating with the code.
"""

from __future__ import annotations

import importlib
from fractions import Fraction
from typing import Any, Callable, Dict, Mapping, Tuple

from .forms import CertError, Form, gamma, ln2_enclosure

DRIFT = "TS222"
U53 = Fraction(1, 2 ** 53)


def _attr(ref: str):
    mod, _, name = ref.partition(":")
    try:
        obj = importlib.import_module(mod)
        for part in name.split("."):
            obj = getattr(obj, part) if not isinstance(obj, dict) else obj[part]
    except (ImportError, AttributeError, KeyError) as e:
        raise CertError(DRIFT, "code", f"{ref} is not in the code any more ({e})") from None
    return obj


def const(ref: str) -> Fraction:
    """The exact value of a code constant ``module:name`` (a dict entry as ``module:NAME.key``)."""
    v = _attr(ref)
    if isinstance(v, bool) or not isinstance(v, (int, float, Fraction)):
        raise CertError(DRIFT, "code", f"{ref} is {type(v).__name__}, not a number")
    return Fraction(v)


def enclosure(value: str, env: Mapping[str, Fraction]) -> Tuple[Fraction, Fraction]:
    """Exact enclosure [lo, hi] of a named constant: ``ln2``, ``log2e``, ``code:module:name``, or
    ``expr:<expression over the environment>``."""
    if value == "ln2":
        return ln2_enclosure()
    if value == "log2e":
        lo, hi = ln2_enclosure()
        return 1 / hi, 1 / lo
    if value.startswith("code:"):
        v = const(value[5:])
        return v, v
    if value.startswith("expr:"):
        from .forms import evaluate
        v = evaluate(value[5:], env)
        return v, v
    raise CertError("TS223", "model", f"unknown constant {value!r}")


# ----------------------------------------------------------------------------- exact IR evaluation

def _ir_value(e, sizes: Mapping[str, int], leaf: Callable[[Any], Any] = None):
    """``e`` (an IR expression of Const, Dim and Binary add/sub/mul/div/maximum/minimum, Unary abs and
    neg) evaluated exactly: a Fraction, or a Form when ``leaf`` maps other nodes to scale forms."""
    from ..kernel import ir
    if leaf is not None:
        got = leaf(e)
        if got is not None:
            return got
    if isinstance(e, ir.Const):
        return Fraction(e.value)
    if isinstance(e, ir.Dim):
        s = e.size
        return Fraction(s if isinstance(s, int) else sizes[s.name])
    if isinstance(e, ir.Binary):
        a, b = _ir_value(e.a, sizes, leaf), _ir_value(e.b, sizes, leaf)
        if e.op == "add":
            if isinstance(a, Form) or isinstance(b, Form):
                a = a if isinstance(a, Form) else Form.const(a)
                b = b if isinstance(b, Form) else Form.const(b)
            return a + b
        if e.op == "mul":
            if isinstance(a, Form):
                return a * b
            return b * a if isinstance(b, Form) else a * b
        if e.op == "div" and isinstance(a, Form) and isinstance(b, Fraction) and b > 0:
            return a * (1 / b)
        if isinstance(a, Fraction) and isinstance(b, Fraction):
            if e.op == "sub":
                return a - b
            if e.op == "div":
                return a / b
            if e.op == "maximum":
                return max(a, b)
            if e.op == "minimum":
                return min(a, b)
    raise CertError(DRIFT, "link", f"the code's bound holds {type(e).__name__} "
                                   f"{getattr(e, 'op', '')!s}, which the link does not evaluate")


# ----------------------------------------------------------------------------- links

def _acc16_kernel(case: str):
    from ..kernel import ir
    din, dout, body = case.split("_")
    n, m = ir.sym("N"), ir.sym("M")
    x, y = ir.buffer("x", (n, m), din), ir.buffer("y", (n, m), din)
    i, r = ir.axis("i", n), ir.axis("r", m)
    t = ir.Load(x, (i, r)) if body == "load" else ir.Load(x, (i, r)) * ir.Load(y, (i, r))
    return ir.kernel("acc16", [ir.output("o", [i], ir.reduce_sum(r, t), dout)])


def acc16_sum(env, pt) -> Dict[str, Any]:
    """kernel/verify.py, the 05-37 bound of a 16 bit kernel's sum of exact terms (``ACC_MARGIN``,
    ``ACC_ULP``, ``_own_sum_scale``): the output passes when ``|o - ref| <= tol max(|ref|, M)`` with
    ``M = c S``, ``c`` the factor ``_own_sum_scale`` builds (``bias.normalized_errors``: the denominator
    is at least ``|ref|`` and ``M``). Forms over R = |ref| and S = sum |terms|."""
    from ..kernel import verify
    k = _acc16_kernel(pt["case"])
    K = int(pt["K"])
    sizes = {"M": K, "N": 4}
    tol = verify.output_tolerances(k, sizes)["o"]
    rho = verify._accumulation_ratio(verify.output_kernels(k)["o"], False)
    red = k.outputs[0].expr
    if not rho < 1.0 or not verify._unrounded_terms(red.body, False):
        raise CertError(DRIFT, "link", f"case {pt['case']}: the code no longer sizes this sum by its "
                                       f"accumulation (rho {rho}, exact terms "
                                       f"{verify._unrounded_terms(red.body, False)})")
    scale = verify._own_sum_scale(tol, tol * rho, False)(red)
    if scale is None:
        raise CertError(DRIFT, "link", "_own_sum_scale gives no factor for exact terms")
    c = _ir_value(scale, sizes)
    t = Fraction(tol)
    # float64: M is a K term sum times the factor, then max, a subtraction and a division (K + 6 roundings)
    return {"fact": ("dist", ("o", "ref")), "forms": [Form.scale("R", t), Form.scale("S", t * c)],
            "slack": gamma(K + 6, U53)}


def _gemm(env, pt, model: str, roundings: int) -> Dict[str, Any]:
    from .. import gemmbound as G
    K, bias = int(pt["K"]), bool(pt.get("bias", 0))
    n, c1, c0 = G.constants(K, model, bias)
    if c1 is None:
        raise CertError(DRIFT, "link", f"gemmbound claims no bound at K = {K}")
    kh = Fraction(float(K * G.ETA / 2))
    s = Fraction(G.SAFETY)
    form = Form({("PH",): Fraction(c1) * s, (): (Fraction(c1) * kh + Fraction(c0)) * s})
    if model == "cpu_executor_float64":
        form = form + Form.scale("CH", Fraction(float(G.U32)) * s)
    return {"fact": ("dist", ("c_hat", "C")), "forms": [form], "slack": 1 - (1 - U53) ** roundings}


def gemm_any_order(env, pt):
    """gemmbound.constants and enclose_matmul under ``any_order_float32``: ``r = (c1 (P_hat + K eta / 2)
    + c0) SAFETY`` in float64 (four roundings, each at most 2^-53 low)."""
    return _gemm(env, pt, "any_order_float32", 4)


def gemm_cpu_f64(env, pt):
    """The same under ``cpu_executor_float64``: ``+ u |c_hat|`` (CH), five roundings."""
    return _gemm(env, pt, "cpu_executor_float64", 5)


def _opb(pt):
    from .. import opbounds as O
    acc, out = pt["case"].split("__")
    u = Fraction(O.UNIT_ROUNDOFF[acc])
    uo = Fraction(O.UNIT_ROUNDOFF[out]) if out != "none" else Fraction(0)
    return O, u, uo


def opbounds_matmul(env, pt):
    """opbounds.bound_matmul, the worst case: per element ``cS S + cY |y|`` from ``opbounds.worst_terms``."""
    O, u, uo = _opb(pt)
    if not hasattr(O, "worst_terms"):
        raise CertError(DRIFT, "link", "opbounds.worst_terms is missing (the worst case formula is inline)")
    n = int(pt["n"]) + (1 if pt.get("bias") else 0)
    g = O.gamma(n, u)
    if g == float("inf"):
        return {"vacuous": True}
    cs, cy = O.worst_terms(g, uo)
    return {"fact": ("dist", ("o", "y")), "forms": [Form({("S",): Fraction(cs), ("Y",): Fraction(cy)})]}


def opbounds_sum(env, pt):
    """opbounds.bound_sum (mean=False), the worst case."""
    O, u, uo = _opb(pt)
    if not hasattr(O, "worst_terms"):
        raise CertError(DRIFT, "link", "opbounds.worst_terms is missing (the worst case formula is inline)")
    g = O.gamma(int(pt["n"]), u)
    if g == float("inf"):
        return {"vacuous": True}
    cs, cy = O.worst_terms(g, uo)
    return {"fact": ("dist", ("o", "y")), "forms": [Form({("S",): Fraction(cs), ("Y",): Fraction(cy)})]}


def opbounds_mean(env, pt):
    """opbounds.bound_sum (mean=True), the worst case, over S = sum |x| and Y = |mean|."""
    O, u, uo = _opb(pt)
    if not hasattr(O, "worst_terms"):
        raise CertError(DRIFT, "link", "opbounds.worst_terms is missing (the worst case formula is inline)")
    n = int(pt["n"])
    g = O.gamma(n, u)
    if g == float("inf"):
        return {"vacuous": True}
    cs, cy = O.worst_terms(g / n, uo, mean_u=u)
    return {"fact": ("dist", ("o", "y")), "forms": [Form({("S",): Fraction(cs), ("Y",): Fraction(cy)})]}


_FMT_DTYPE = {"float32": "float32", "fp32": "float32", "float16": "float16", "fp16": "float16",
              "bfloat16": "bfloat16", "bf16": "bfloat16", "fp8": "float8_e4m3fn", "float64": "float64",
              "fp64": "float64", "tf32": None, "fp4": None}


UNIT_TABLES = {"opbounds": "truestar.opbounds:UNIT_ROUNDOFF", "errbudget": "truestar.errbudget.formats:UNIT_ROUNDOFF",
               "reference": "truestar.kernel.reference:U16", "verify": "truestar.kernel.verify:_U"}


def e2m1_max_rel() -> Fraction:
    """The largest relative error of rounding to nearest onto errbudget's E2M1 grid over its normal
    range [1, 6]: between neighbours g < h it is (h - g) / (h + g), at the midpoint."""
    from ..errbudget import formats
    grid = sorted(Fraction(float(v)) for v in formats._E2M1.tolist() if v >= 1)
    return max((h - g) / (h + g) for g, h in zip(grid, grid[1:]))


def unit_roundoff(env, pt):
    """A table of unit roundoffs at a format (case ``table:fmt``, UNIT_TABLES); the format's precision p is
    checked against torch.finfo where torch has the dtype (eps = 2^(1 - p)), and for fp4 against the
    E2M1 grid errbudget rounds to."""
    table, fmt = pt["case"].split(":")
    ref = UNIT_TABLES[table]
    u = const(ref) if table == "verify" else const(f"{ref}.{fmt}")
    if fmt == "fp4" and e2m1_max_rel() > Fraction(1, 2 ** int(env["p"])):
        raise CertError(DRIFT, "link", f"the E2M1 grid rounds by up to {e2m1_max_rel()}, above 2^-p")
    dt = _FMT_DTYPE.get(fmt)
    if dt is not None:
        import torch
        eps = Fraction(torch.finfo(getattr(torch, dt)).eps)
        if eps != 2 * Fraction(1, 2 ** int(env["p"])):
            raise CertError(DRIFT, "link", f"{fmt}: torch eps {eps} is not 2^(1 - p) with p = {env['p']}")
    return {"fact": ("dist", ("v", "x")), "forms": [Form.scale("X", u)]}


def exp_term(env, pt):
    """kernel/verify.py ``_TermError`` for exp: ``2 TRANSCENDENTAL_ULPS u`` plus ``(_U + _LOG2E_REL) |x|``,
    relative to the size of exp(x) (forms over X = |x| and 1)."""
    from ..kernel import verify
    from .. import tolerance
    ct = 2 * Fraction(tolerance.TRANSCENDENTAL_ULPS) * Fraction(verify._U)
    cx = Fraction(verify._U + verify._LOG2E_REL)
    return {"fact": ("rel", ("y", "expx")), "forms": [Form({(): ct, ("X",): cx})]}


def _magnitude_poly(op: str, t: Fraction, dev):
    """The rescue magnitude ``_magnitude_of`` builds for ``sum_a op sum_b``, as a form over A = |a|,
    B = |b|, MA, MB (each sum's own magnitude, sum |terms|)."""
    from ..kernel import ir, verify
    n, m = ir.sym("N"), ir.sym("M")
    x, y = ir.buffer("x", (n, m), "float32"), ir.buffer("y", (n, m), "float32")
    i, r = ir.axis("i", n), ir.axis("r", m)
    sa, sb = ir.reduce_sum(r, ir.Load(x, (i, r))), ir.reduce_sum(r, ir.Load(y, (i, r)))
    e = {"mul": sa * sb, "add": sa + sb, "sub": sa - sb}[op]
    mag = verify._magnitude_of(e, float(t), None if dev is None else float(dev))
    if mag is None:
        raise CertError(DRIFT, "link", "_magnitude_of gives no magnitude for a product of sums")

    def leaf(nd):
        if isinstance(nd, ir.Unary) and nd.op == "abs":
            if nd.x is sa:
                return Form.scale("A")
            if nd.x is sb:
                return Form.scale("B")
            if isinstance(nd.x, ir.Load):
                return Form.scale("_load_" + nd.x.buffer.name)
        if isinstance(nd, ir.Reduce) and nd.op == "sum":
            body = _ir_value(nd.body, {}, leaf)
            if isinstance(body, Form) and list(body.c) == [("_load_x",)]:
                return Form.scale("MA")
            if isinstance(body, Form) and list(body.c) == [("_load_y",)]:
                return Form.scale("MB")
        return None
    return _ir_value(mag, {}, leaf)


def magnitude_rule(env, pt):
    """kernel/verify.py ``_magnitude_of`` (the K-04 interval rescue): the allowed error of ``a op b`` is
    ``tol M`` with M the expression the code builds for it."""
    t = Fraction(env["t"])
    dev = env.get("dev")
    dev = None if dev is None or dev >= t else dev
    m = _magnitude_poly(pt["case"], t, dev)
    if not isinstance(m, Form):
        m = Form.const(m)
    return {"fact": ("dist", ("ab_hat", "ab")), "forms": [m * t]}


def ibp_sum(env, pt):
    """bounds/verifier.py ``sum_error_coeffs`` (``propagate``): a layer's sum is within ``cA A + c0`` of
    ``W x + b``, over AC = the A the code computes; evaluated by the code in fractions."""
    from ..bounds import verifier as V
    ca, c0 = V.sum_error_coeffs(int(pt["K"]), pt["case"], exact=True)
    return {"fact": ("dist", ("y", "z")), "forms": [Form({("AC",): Fraction(ca), (): Fraction(c0)})]}


def ro_pair_cert(env, pt):
    """kernel/roundonce.py, the certificate of a round once float32 pair (case = the function):
    ``_ro_sure(h, l, B)`` passes only if ``|l| + RN(|h| B) < hs``, so the code allows ``|f - (h + l)|``
    up to ``RN(|h| B) >= B (1 - 2^-24) |h|`` (slack 2^-24; ``|h| B`` is normal since the certificate
    needs ``|h| >= 2^-101`` and B >= 2^-50). B is the smaller of FAST_BOUND and DERIVED_CERT (the two
    TRUESTAR_RO_BOUNDS modes); the generated source must charge fast_bound, and the derivation on
    record (pairbound.RECORDED, the certificate's hypothesis D) must be for the current pair source."""
    from ..kernel import pairbound as P
    from ..kernel import roundonce as R
    name = pt["case"]
    b_meas, b_der = Fraction(R.FAST_BOUND[name]), Fraction(R.DERIVED_CERT[name])
    b = min(b_meas, b_der)
    if not (Fraction(1, 2 ** 50) <= b <= Fraction(1, 2 ** 26)):
        raise CertError(DRIFT, "link", f"{name}: the constant {float(b)!r} is outside [2^-50, 2^-26], where "
                                       "the other side of h is not covered by the half spacing argument")
    charged = R.fast_bound(name)
    want = f"_ro_sure(h, l, {R._lit32(charged)})"
    if Fraction(charged) not in (b_meas, b_der) or want not in R._fast_triton(name):
        raise CertError(DRIFT, "link", f"{name}: the generated source does not charge {want}")
    if P.pair_sha256(name) != P.RECORDED[name]["pair_sha256"]:
        raise CertError(DRIFT, "link", f"{name}: pairbound.RECORDED is the derivation of another pair "
                                       "source (rerun pairbound.derive)")
    return {"fact": ("dist", ("f", "s")), "forms": [Form.scale("H", b)], "slack": Fraction(1, 2 ** 24)}


LINKS: Dict[str, Callable] = {
    "verify.acc16_sum": acc16_sum, "gemmbound.any_order": gemm_any_order, "gemmbound.cpu_f64": gemm_cpu_f64,
    "opbounds.matmul": opbounds_matmul, "opbounds.sum": opbounds_sum, "opbounds.mean": opbounds_mean,
    "units.table": unit_roundoff, "verify.exp_term": exp_term, "verify.magnitude_rule": magnitude_rule,
    "bounds.ibp_sum": ibp_sum, "roundonce.pair_cert": ro_pair_cert,
}


def link(name: str, env, pt) -> Dict[str, Any]:
    """Evaluate the running code's bound named `name` at parameter point `pt` (exact where the code allows)."""
    if name not in LINKS:
        raise CertError("TS223", "conclusion", f"unknown link {name!r}; links: {', '.join(sorted(LINKS))}")
    try:
        return LINKS[name](env, pt)
    except CertError:
        raise
    except Exception as e:      # the code changed shape under the link: a drift, not a crash
        raise CertError(DRIFT, "link", f"{name}: {type(e).__name__}: {e}") from None
