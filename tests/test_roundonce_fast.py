"""Certified float32 pair exp and log (docs/ROUND_ONCE.md, "Certified float32 pairs").

The Triton forms of round once exp and log run a float32 pair evaluation, certify per element that
its rounding is the correctly rounded float32, and take the float64 sequence only for the elements
they cannot certify. The bits must be exactly the float64 sequence's. The proof is exhaustive:
test_all_float32_inputs runs every one of the 2^32 float32 bit patterns through both forms on the
GPU (only with TRUESTAR_RO_EXHAUSTIVE=1 or when named, about 5 seconds per function on an RTX 5060 Laptop); the other GPU tests
here check random and edge inputs, and attention, in seconds.
"""
import json
import math
import os
from fractions import Fraction

import pytest

torch = pytest.importorskip("torch")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import roundonce as R  # noqa: E402

GPU = torch.cuda.is_available()
HIP = bool(getattr(torch.version, "hip", None))
needs_gpu = pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm GPU")
EXHAUSTIVE = os.environ.get("TRUESTAR_RO_EXHAUSTIVE", "") not in ("", "0")
FAST = ("exp", "log", "erf", "tanh")


# ----------------------------------------------------------------------------- source and constants

def test_constants_split_ln2_and_the_coefficients():
    import decimal
    ln2 = Fraction(decimal.Context(prec=90).ln(decimal.Decimal(2)))
    l1, l2, l3 = (Fraction(R.FC[k]) for k in ("F_LN2_1", "F_LN2_2", "F_LN2_3"))
    assert (l1 * 2 ** 16).denominator == 1 and l1.numerator.bit_length() <= 16   # k * L1 exact, |k| < 2^8
    assert abs(ln2 - l1 - l2 - l3) < Fraction(1, 2 ** 64)
    for n, (hi, lo) in enumerate(R.FC["F_EXP"]):
        c = Fraction(1, math.factorial(n))
        assert abs(c - Fraction(hi) - Fraction(lo)) <= c * Fraction(1, 2 ** 48), n
    for n, (hi, lo) in enumerate(R.FC["F_LOG"]):
        c = Fraction(1, 2 * n + 1)
        assert abs(c - Fraction(hi) - Fraction(lo)) <= c * Fraction(1, 2 ** 48), n
    for v in (R.FAST_EXP_LO, R.FAST_EXP_HI, R.FAST_EXP_ZERO, R.FAST_EXP_INF):
        R._lit32(v)


def test_fast_source_keeps_the_float64_sequence_as_fallback():
    src = R.triton_source(["exp", "log", "erf", "tanh", "sigmoid"])
    for n in FAST:
        assert f"def _ro_{n}_f64(x):" in src and f"def _ro_{n}(x):" in src and f"def _ro_{n}_pair(x):" in src
        assert f"_ro_{n}_f64(x)" in src.split(f"def _ro_{n}(x):")[1].split("@triton.jit")[0]
    assert "def _ro_sigmoid(x):" in src and "_ro_sigmoid_f64" not in src     # the other functions are unchanged
    assert src.count("def _ro_exp_pair(x):") == 1 and R.triton_source(["tanh"]).count("def _ro_exp_pair(x):") == 1
    old = R.triton_source(["exp", "log", "erf"], fast=False)
    assert "_ro_exp_f64" not in old and "_ro_sure" not in old and "def _ro_exp(x):" in old
    # the fallback is the old helper, line for line
    assert old.split("def _ro_exp(x):")[1].split("\n\n")[0] in src.split("def _ro_exp_f64(x):")[1]
    # the fast path is float32 IEEE arithmetic only: no float64, no vendor math, no libdevice
    fast = "".join(src.split(f"def _ro_{n}_pair(x):")[1].split("@triton.jit")[0] for n in FAST)
    for bad in ("float64", "libdevice", "tl.exp", "tl.log", "tl.math.exp", "tl.math.log", "tl.erf", "tl.math.erf",
                "tl.tanh", "tl.math.tanh", "fast_"):
        assert bad not in fast, bad
    assert R.triton_source(["exp"], hip=True).count("def _ro_exp(x):") == 1


# ----------------------------------------------------------------------------- the check kernel

_CHECK = None


def _check_module():
    """A Triton module: per program of BLOCK float32 bit patterns, the number of inputs whose fast
    result differs from the float64 sequence's, the number the pair did not certify, and the largest
    relative error of the pair (h + l) against the float64 value, over certified range inputs."""
    global _CHECK
    if _CHECK is not None:
        return _CHECK
    import importlib.util
    import tempfile
    tr = {}
    for name in FAST:
        t = R._Trace("hip" if HIP else "triton")
        x = t.emit("x.to(tl.float64)")
        y = R.evaluate(t, name, x, patched=False)
        tr[name] = "@triton.jit\ndef _v64_%s(x):\n%s\n    return %s\n" % (name, "\n".join(t.lines), y.v)
    body = ("import triton\nimport triton.language as tl\nfrom triton.language.extra import libdevice\n\n\n"
            + R.triton_source(list(FAST), hip=HIP) + "\n\n" + "\n\n".join(tr[n] for n in FAST) + '''

@triton.jit
def check_exp(start, p_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    bits = start + pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    x = bits.to(tl.int32).to(tl.float32, bitcast=True)
    y = _ro_exp(x)
    y0 = _ro_exp_f64(x)
    diff = y.to(tl.int32, bitcast=True) != y0.to(tl.int32, bitcast=True)
    h, l, k, live = _ro_exp_pair(x)
    ok = live & _ro_sure(h, l, %r)
    v = _v64_exp(x) * (((-k).to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)
    err = tl.where(live, tl.abs((h.to(tl.float64) - v) + l.to(tl.float64)) / v, 0.0)
    tl.store(p_out + pid * 5 + 0, tl.sum(diff.to(tl.float64)))
    tl.store(p_out + pid * 5 + 1, tl.sum((live & (ok == 0)).to(tl.float64)))
    tl.store(p_out + pid * 5 + 2, tl.max(err))
    tl.store(p_out + pid * 5 + 3, tl.sum(live.to(tl.float64)))
    tl.store(p_out + pid * 5 + 4, tl.max(tl.where(diff, bits, -1)).to(tl.float64))
''' % (R.FAST_BOUND["exp"],))
    for name, arg in (("log", "x"), ("erf", "tl.abs(x)"), ("tanh", "tl.abs(x)")):
        body += '''

@triton.jit
def check_%(n)s(start, p_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    bits = start + pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    x = bits.to(tl.int32).to(tl.float32, bitcast=True)
    y = _ro_%(n)s(x)
    y0 = _ro_%(n)s_f64(x)
    diff = y.to(tl.int32, bitcast=True) != y0.to(tl.int32, bitcast=True)
    h, l, live = _ro_%(n)s_pair(x)
    ok = live & _ro_sure(h, l, %(b)r)
    v = _v64_%(n)s(%(a)s)
    err = tl.where(live, tl.abs((h.to(tl.float64) - v) + l.to(tl.float64)) / tl.abs(tl.where(live, v, 1.0)), 0.0)
    tl.store(p_out + pid * 5 + 0, tl.sum(diff.to(tl.float64)))
    tl.store(p_out + pid * 5 + 1, tl.sum((live & (ok == 0)).to(tl.float64)))
    tl.store(p_out + pid * 5 + 2, tl.max(err))
    tl.store(p_out + pid * 5 + 3, tl.sum(live.to(tl.float64)))
    tl.store(p_out + pid * 5 + 4, tl.max(tl.where(diff, bits, -1)).to(tl.float64))
''' % {"n": name, "b": R.FAST_BOUND[name], "a": arg}
    body += '''

@triton.jit
def apply_both(p_x, p_y, p_y0, n, WHICH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(p_x + i, mask=m, other=1.0)
    if WHICH == 0:
        y = _ro_exp(x)
        y0 = _ro_exp_f64(x)
    elif WHICH == 1:
        y = _ro_log(x)
        y0 = _ro_log_f64(x)
    elif WHICH == 2:
        y = _ro_erf(x)
        y0 = _ro_erf_f64(x)
    else:
        y = _ro_tanh(x)
        y0 = _ro_tanh_f64(x)
    tl.store(p_y + i, y, mask=m)
    tl.store(p_y0 + i, y0, mask=m)
'''
    d = tempfile.mkdtemp(prefix="ro_fast_")
    path = os.path.join(d, "ro_fast_check.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    spec = importlib.util.spec_from_file_location("ro_fast_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CHECK = mod
    return mod


def _apply(name, x):
    mod = _check_module()
    x = x.contiguous()
    y, y0 = torch.empty_like(x), torch.empty_like(x)
    n = x.numel()
    BLOCK = 1024
    mod.apply_both[((n + BLOCK - 1) // BLOCK,)](x, y, y0, n, WHICH=FAST.index(name), BLOCK=BLOCK,
                                                  enable_fp_fusion=False)
    return y, y0


def _edges(name):
    """Thresholds of the certified range and the specials, with float32 neighbours."""
    base = [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan, 2.0 ** -126, 2.0 ** -149, 3.4028234663852886e38,
            R.FAST_EXP_LO, R.FAST_EXP_HI, R.FAST_EXP_ZERO, R.FAST_EXP_INF, 88.72283935546875, -87.33654022216797,
            -103.27892303466797, 2.0 ** -26, -2.0 ** -26, 2.0 ** -25, 0.34657359, -0.34657359, 1.4142135381698608,
            0.7071067690849304, 0.5, 2.0, 1e-30, 1e30,
            0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.0, 3.92, 0.25, 10.0, 9.01, R.FAST_TINY, -R.FAST_TINY]
    x = torch.tensor(base, dtype=torch.float32)
    near = torch.arange(-64, 65, dtype=torch.int32)
    b = x.view(torch.int32)[:, None] + near[None, :]
    k = torch.arange(-130, 131, dtype=torch.float64) * math.log(2)        # exp: x near k ln 2
    kb = k.to(torch.float32).view(torch.int32)[:, None] + near[None, :]
    return torch.cat([b.flatten(), kb.flatten()]).view(torch.float32)


@needs_gpu
@pytest.mark.parametrize("name", list(FAST))
def test_fast_bits_equal_the_float64_sequence(name):
    g = torch.Generator().manual_seed(5)
    rnd = torch.randint(-(1 << 31), 1 << 31, (1 << 22,), generator=g, dtype=torch.int64).to(torch.int32)
    normals = torch.randn(1 << 22, generator=g) * 30.0
    for x in (_edges(name), rnd.view(torch.float32), normals, normals.abs() + 1.0):
        y, y0 = _apply(name, x.cuda())
        d = y.view(torch.int32) != y0.view(torch.int32)
        assert not bool(d.any()), (name, [hex(v & 0xFFFFFFFF) for v in x.cuda().view(torch.int32)[d][:8].tolist()],
                                    [hex(v & 0xFFFFFFFF) for v in y.view(torch.int32)[d][:8].tolist()],
                                    [hex(v & 0xFFFFFFFF) for v in y0.view(torch.int32)[d][:8].tolist()])
        # and the torch evaluator's bits (the definition), with signed zeros equal
        want = R.apply(name, x, torch.float32)
        got = y.cpu()
        same = (got.view(torch.int32) == want.view(torch.int32)) | ((got == 0) & (want == 0))
        assert bool(same.all()), (name, x[~same][:5])


@needs_gpu
@pytest.mark.parametrize("name", list(FAST))
def test_half_inputs_keep_the_canonical_nan(name, monkeypatch):
    """Found on an RTX 5070 Ti and an RTX 5060: in a float16 input kernel every NaN result (exp 2,046
    inputs, log 33,790 with the negatives) came out 0x7FFFFFFF instead of the canonical 0x7FC00000.
    The kernel adds a zero block after the function (its broadcast); with the float64 helper that
    add folds into the helper's final select, whose NaN arm is a constant, but after the fast form's
    branch it ran on the GPU, and an NVIDIA add returns 0x7FFFFFFF for a NaN. The fast form now ends
    with the same select. Every float16 and bfloat16 input, through a compiled kernel."""
    from truestar.kernel import ir
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")   # exp overflows float32 where float64 does not
    N = K.sym("N")
    i = K.axis("i", N)
    for fmt in ("float16", "bfloat16"):
        xb = K.buffer("x", (N,), fmt)
        k = K.kernel(f"rof_{name}_{fmt}", [K.output("y", (i,), getattr(ir, name)(xb[i]), "float32")])
        x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(getattr(torch, fmt))
        got = K.compile(k, "cuda", math="round_once", tune=False)(x=x.cuda()).cpu()
        want = R.apply(name, x, torch.float32)
        same = (got.view(torch.int32) == want.view(torch.int32)) | ((got == 0) & (want == 0))
        assert bool(same.all()), (name, fmt, int((~same).sum()))


@needs_gpu
def test_fallback_blocks_are_bit_exact_whatever_their_mix():
    """One uncertified element sends its block through the float64 sequence; the certified ones in
    that block keep their bits. Blocks of NaN, out of range and ordinary inputs mixed every way."""
    x = torch.tensor([float("nan"), -95.0, 88.6, 0.5, -1.25, 3.0, 2.0 ** -140, -0.0], dtype=torch.float32)
    x = x.repeat(4096)[torch.randperm(8 * 4096, generator=torch.Generator().manual_seed(2))]
    for name in FAST:
        y, y0 = _apply(name, x.cuda())
        d = y.view(torch.int32) != y0.view(torch.int32)
        assert not bool(d.any()), (name, [hex(v & 0xFFFFFFFF) for v in x.cuda().view(torch.int32)[d][:8].tolist()],
                                    [hex(v & 0xFFFFFFFF) for v in y.view(torch.int32)[d][:8].tolist()],
                                    [hex(v & 0xFFFFFFFF) for v in y0.view(torch.int32)[d][:8].tolist()])


@needs_gpu
def test_few_uncertified_elements_take_the_float64_sequence_one_value_at_a_time():
    """Blocks of 1,024 with 0 to 2 * FALLBACK_SINGLES uncertified elements (NaN payloads, signed
    zeros, out of range values, repeats of one value), at random places among certified ones: up to
    FALLBACK_SINGLES the block runs the float64 sequence per distinct value, above it on the whole
    block. Every result equals the float64 sequence's bits either way."""
    g = torch.Generator().manual_seed(11)
    odd = torch.tensor([0x7FC00000, 0x7FC00001, 0xFFC00123, 0x7F800001, 0x80000000, 0x00000000, 0x00000001,
                        0x80000005, 0x7F7FFFFF, 0xFF7FFFFF, 0xC2DE0000, 0x42B20000], dtype=torch.int64)
    blocks = []
    for n in range(0, 2 * R.FALLBACK_SINGLES + 2):
        for rep in (False, True):
            x = (torch.rand(1024, generator=g) * 1.5 + 0.25)           # certified for all four functions
            pos = torch.randperm(1024, generator=g)[:n]
            pick = odd[torch.randint(0, len(odd), (n,), generator=g)]
            if rep:
                pick[:] = pick[0] if n else 0
            xb = x.view(torch.int32).clone()
            xb[pos] = pick.to(torch.int32)
            blocks.append(xb.view(torch.float32))
    x = torch.cat(blocks).cuda()
    for name in FAST:
        y, y0 = _apply(name, x)
        d = y.view(torch.int32) != y0.view(torch.int32)
        assert not bool(d.any()), (name, [hex(v & 0xFFFFFFFF) for v in x.view(torch.int32)[d][:8].tolist()])


def _sweep(name, out_json=None):
    mod = _check_module()
    fn = getattr(mod, f"check_{name}")
    BLOCK = 1024
    chunk = 1 << 24
    progs = chunk // BLOCK
    out = torch.empty(progs * 5, dtype=torch.float64, device="cuda")
    diff = unsure = live = 0
    bad = []
    emax = 0.0
    import time
    t0 = time.time()
    for start in range(0, 1 << 32, chunk):
        fn[(progs,)](start, out, BLOCK=BLOCK, enable_fp_fusion=False)
        o = out.view(progs, 5)
        if len(bad) < 20:
            bad += [hex(int(v)) for v in o[:, 4][o[:, 4] >= 0].tolist()[:20]]
        diff += int(o[:, 0].sum().item())
        unsure += int(o[:, 1].sum().item())
        emax = max(emax, float(o[:, 2].max().item()))
        live += int(o[:, 3].sum().item())
    torch.cuda.synchronize()
    rec = {"function": name, "inputs": 1 << 32, "certified_range_inputs": live, "uncertified": unsure,
           "uncertified_rate": unsure / live, "differences": diff, "difference_inputs": bad[:20],
           "max_rel_error_pair": emax, "max_rel_error_pair_log2": math.log2(emax) if emax > 0 else None,
           "bound": R.FAST_BOUND[name], "bound_log2": math.log2(R.FAST_BOUND[name]),
           "gpu": torch.cuda.get_device_name(0), "seconds": round(time.time() - t0, 1),
           "dialect": "hip" if HIP else "cuda", "source_sha256": R.fast_source_sha256(name, hip=HIP),
           "triton": _triton_version(), "torch": torch.__version__}
    if out_json:
        prev = {}
        if os.path.exists(out_json):
            prev = json.load(open(out_json, encoding="utf-8"))
        prev[f"{name}@{rec['gpu']}"] = rec
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(prev, fh, indent=1)
    print(json.dumps(rec), flush=True)
    return rec


def _triton_version():
    try:
        import triton
        return triton.__version__
    except ImportError:
        return None


RECORD = os.path.join(os.path.dirname(__file__), "..", "docs", "data", "roundonce_fast_sweep.json")


def _records():
    with open(RECORD, encoding="utf-8") as fh:
        return [r for r in json.load(fh)["records"] if r["differences"] == 0 and r["inputs"] == 1 << 32]


def test_sweep_record_matches_this_source():
    """The generated fast helpers of every dialect have an exhaustive 0 difference sweep on record. A
    change to the pair, the certificate, the bounds or the float64 fallback changes the hash: rerun
    the sweep (TRUESTAR_RO_EXHAUSTIVE=1 ... test_all_float32_inputs) on a GPU of that dialect and add
    the printed records to docs/data/roundonce_fast_sweep.json."""
    recs = _records()
    for name in R.fast_functions():       # with TRUESTAR_RO_BOUNDS / TRUESTAR_RO_PAIRS, their sources
        for dialect in ("cuda", "hip"):
            sha = R.fast_source_sha256(name, hip=dialect == "hip")
            assert any(r["function"] == name and r["dialect"] == dialect and r["source_sha256"] == sha
                       for r in recs), (name, dialect, sha, "no exhaustive sweep record for this source")


@needs_gpu
def test_sweep_record_covers_this_triton():
    """On a machine that runs the kernels, the installed Triton version has a sweep record for this
    source and dialect: another Triton may compile the same source to other instructions (the
    release checklist reruns the sweep when Triton differs)."""
    tv = _triton_version()
    if tv is None:
        pytest.skip("no Triton")
    dialect = "hip" if HIP else "cuda"
    recs = _records()
    for name in R.fast_functions():
        sha = R.fast_source_sha256(name, hip=HIP)
        assert any(r["function"] == name and r["dialect"] == dialect and r["source_sha256"] == sha
                   and r["triton"] == tv for r in recs), (name, dialect, tv, "no exhaustive sweep record for this Triton")


def _named(config) -> bool:
    args = [str(a) for a in list(config.args) + list(config.invocation_params.args)]
    return any("test_all_float32_inputs" in a for a in args)


@needs_gpu
@pytest.mark.parametrize("name", list(FAST))
def test_all_float32_inputs(name, request):
    """Every float32 bit pattern: the fast form's bits equal the float64 sequence's (0 differences),
    and the measured pair error stays at least 4 times below the certification bound (the float64
    reference's own error is a few 2^-53, the bound 2^-43 or 2^-42)."""
    if not (EXHAUSTIVE or _named(request.config)):
        pytest.skip("all 2^32 inputs: TRUESTAR_RO_EXHAUSTIVE=1, or name this test")
    rec = _sweep(name, os.environ.get("TRUESTAR_RO_EXHAUSTIVE_JSON"))
    assert rec["differences"] == 0, rec
    assert rec["max_rel_error_pair"] * 4 <= R.FAST_BOUND[name], rec


# ----------------------------------------------------------------------------- inside kernels

@needs_gpu
@pytest.mark.parametrize("fmt", ["float32", "float16", "bfloat16"])
def test_round_once_attention_bits_are_unchanged(monkeypatch, tmp_path, fmt):
    """The online softmax's exp (and the log sum exp's log) in fast form give the float64 form's
    bits for a whole attention, causal and not, with masked (-inf) scores."""
    import truestar.kernel.roundonce as RO
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    gen = torch.Generator().manual_seed(3)
    S, D = 333, 32
    dt = getattr(torch, fmt)
    xs = {n: (torch.randn(2, S, D, generator=gen) * 2.0).to(dt).cuda() for n in "qkv"}
    outs = []
    for fast in (True, False):
        monkeypatch.setattr(RO, "FAST_FUNCTIONS", FAST if fast else ())
        g = K.Graph()
        q, kk, v = (g.input(n, (2, K.sym("S"), D), fmt) for n in "qkv")
        cg = g.compile({"o": g.softmax((q @ kk.T) * 0.25) @ v}, "cuda", math="round_once", tune=False)
        outs.append(cg(**xs)["o"])
    assert torch.equal(outs[0].view(torch.int16 if fmt != "float32" else torch.int32),
                       outs[1].view(torch.int16 if fmt != "float32" else torch.int32))


@needs_gpu
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_bits_are_unchanged(monkeypatch, tmp_path, approximate):
    """GELU in the same bits mode (erf form and tanh form), fast against float64 only."""
    import truestar.kernel.roundonce as RO
    from truestar import ir as tir
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    m = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(approximate=approximate)).eval()
    gen = torch.Generator().manual_seed(4)
    x = torch.randn(32, 64, generator=gen) * 3.0
    prog = tir.import_module(m, (x,))
    outs = []
    for fast in (True, False):
        monkeypatch.setattr(RO, "FAST_FUNCTIONS", FAST if fast else ())
        cp = compile_program(prog, "cuda", "float32", same_bits=True)
        outs.append(cp([x.cuda()])[0])
    assert torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32))



# ----------------------------------------------------------------------------- opt in: derived bounds, rsqrt and sigmoid
# docs/ROUND_ONCE.md "Derived bounds": TRUESTAR_RO_BOUNDS=derived and TRUESTAR_RO_PAIRS=all. These run
# on a GPU only; OWED_GPU.md lists them with what to record.

ALL6 = ("exp", "log", "erf", "tanh", "rsqrt", "sigmoid")
_OPT = {}


@pytest.fixture
def opt_in(monkeypatch):
    monkeypatch.setenv("TRUESTAR_RO_BOUNDS", "derived")
    monkeypatch.setenv("TRUESTAR_RO_PAIRS", "all")
    yield


def _opt_module():
    """Triton module of the opt in helpers (derived certificate constants, all six pairs), per
    program of BLOCK float32 bit patterns: the check kernels of _check_module, and pair_<f> kernels
    storing each pair's outputs (h, l, scale, live) for the mirror comparison."""
    import importlib.util
    import tempfile
    key = (os.environ.get("TRUESTAR_RO_BOUNDS"), os.environ.get("TRUESTAR_RO_PAIRS"))
    if key in _OPT:
        return _OPT[key]
    tr = {}
    for name in ALL6:
        t = R._Trace("hip" if HIP else "triton")
        x = t.emit("x.to(tl.float64)")
        y = R.evaluate(t, name, x, patched=False)
        tr[name] = "@triton.jit\ndef _v64_%s(x):\n%s\n    return %s\n" % (name, "\n".join(t.lines), y.v)
    body = ("import triton\nimport triton.language as tl\nfrom triton.language.extra import libdevice\n\n\n"
            + R.triton_source(list(ALL6), hip=HIP) + "\n\n" + "\n\n".join(tr[n] for n in ALL6))
    # unpack: (h, l, scale, live) for every pair; v is the float64 value scaled like h + l
    spec = {"exp": ("h, l, sc, live", "_v64_exp(x) * (((-sc).to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)", "sc"),
            "log": ("h, l, live", "_v64_log(x)", "tl.zeros_like(h)"),
            "erf": ("h, l, live", "_v64_erf(tl.abs(x))", "tl.zeros_like(h)"),
            "tanh": ("h, l, live", "_v64_tanh(tl.abs(x))", "tl.zeros_like(h)"),
            "rsqrt": ("h, l, sc, live", "_v64_rsqrt(x) * ((sc.to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)", "sc.to(tl.float32)"),
            "sigmoid": ("h, l, sc, live", "_v64_sigmoid(x) * ((sc.to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)", "sc.to(tl.float32)")}
    for name in ALL6:
        outs, v, sc = spec[name]
        body += f"""

@triton.jit
def check_{name}(start, p_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    bits = start + pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    x = bits.to(tl.int32).to(tl.float32, bitcast=True)
    y = _ro_{name}(x)
    y0 = _ro_{name}_f64(x)
    diff = y.to(tl.int32, bitcast=True) != y0.to(tl.int32, bitcast=True)
    {outs} = _ro_{name}_pair(x)
    ok = live & _ro_sure(h, l, {R.fast_bound(name)!r})
    v = {v}
    err = tl.where(live, tl.abs((h.to(tl.float64) - v) + l.to(tl.float64)) / tl.abs(tl.where(live, v, 1.0)), 0.0)
    tl.store(p_out + pid * 5 + 0, tl.sum(diff.to(tl.float64)))
    tl.store(p_out + pid * 5 + 1, tl.sum((live & (ok == 0)).to(tl.float64)))
    tl.store(p_out + pid * 5 + 2, tl.max(err))
    tl.store(p_out + pid * 5 + 3, tl.sum(live.to(tl.float64)))
    tl.store(p_out + pid * 5 + 4, tl.max(tl.where(diff, bits, -1)).to(tl.float64))


@triton.jit
def pair_{name}(p_x, p_h, p_l, p_s, p_live, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(p_x + i, mask=m, other=1.0)
    {outs} = _ro_{name}_pair(x)
    tl.store(p_h + i, h, mask=m)
    tl.store(p_l + i, l, mask=m)
    tl.store(p_s + i, ({sc}).to(tl.float32), mask=m)
    tl.store(p_live + i, live.to(tl.int32), mask=m)
"""
    d = tempfile.mkdtemp(prefix="ro_opt_")
    path = os.path.join(d, "ro_opt_check.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    sp = importlib.util.spec_from_file_location("ro_opt_check", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    _OPT[key] = mod
    return mod


@needs_gpu
@pytest.mark.parametrize("name", ALL6)
def test_mirror_equals_the_triton_pair(name, opt_in):
    """The NumPy mirror (kernel/pairmirror.py) executes the generated pair source on the CPU; the
    derivation and the CPU sweep rest on it. On 2^22 random bit patterns plus every threshold's
    neighbours, the Triton pair's h, l, scale and live are bitwise the mirror's (IEEE float32
    operations, fused multiply add tl.fma, launched without fp fusion). The mirror runs in the
    launch's blocks: a pair skips a branch for a block with no live element, which leaves the outputs
    of the elements that are not live at zero there."""
    import numpy as np
    from truestar.kernel import pairmirror as M
    mod = _opt_module()
    g = torch.Generator().manual_seed(9)
    rnd = torch.randint(-(1 << 31), 1 << 31, (1 << 22,), generator=g, dtype=torch.int64).to(torch.int32)
    x = torch.cat([rnd.view(torch.float32), _edges(name), torch.randn(1 << 20, generator=g) * 20.0]).contiguous()
    n = x.numel()
    xs = x.cuda()
    outs = [torch.empty_like(xs) for _ in range(3)] + [torch.empty(n, dtype=torch.int32, device="cuda")]
    BLOCK = 1024
    getattr(mod, f"pair_{name}")[((n + BLOCK - 1) // BLOCK,)](xs, *outs, n, BLOCK=BLOCK, enable_fp_fusion=False)
    ns = M.module([name], functions=R.fast_functions())
    mo = M.call(ns, f"_ro_{name}_pair", x.numpy(), block=BLOCK)    # block level branches as launched
    mh, ml, ml_live = np.asarray(mo[0]), np.asarray(mo[1]), np.asarray(mo[-1]).astype(np.int32)
    ms = np.asarray(mo[2]).astype(np.float32) if len(mo) == 4 else np.zeros(n, np.float32)
    for got, want, what in ((outs[0], mh, "h"), (outs[1], ml, "l"), (outs[2], ms, "scale")):
        g32 = got.cpu().numpy().view(np.int32)
        bad = g32 != want.view(np.int32)
        assert not bad.any(), (name, what, int(bad.sum()), [hex(v) for v in x.numpy().view(np.uint32)[bad][:8]])
    assert np.array_equal(outs[3].cpu().numpy(), ml_live), name


@needs_gpu
@pytest.mark.parametrize("name", ALL6)
def test_all_float32_inputs_opt_in(name, request, opt_in):
    """Every float32 bit pattern under TRUESTAR_RO_BOUNDS=derived and TRUESTAR_RO_PAIRS=all: the fast
    form's bits equal the float64 sequence's (0 differences) and the measured pair error is at most
    the derived bound (kernel/pairbound.py). Records as test_all_float32_inputs, with "settings"."""
    if not (EXHAUSTIVE or any("test_all_float32_inputs_opt_in" in str(a) for a in
                              list(request.config.args) + list(request.config.invocation_params.args))):
        pytest.skip("all 2^32 inputs: TRUESTAR_RO_EXHAUSTIVE=1, or name this test")
    import time
    from truestar.kernel import pairbound as PB
    mod = _opt_module()
    fn = getattr(mod, f"check_{name}")
    BLOCK = 1024
    chunk = 1 << 24
    progs = chunk // BLOCK
    out = torch.empty(progs * 5, dtype=torch.float64, device="cuda")
    diff = unsure = live = 0
    bad, emax, t0 = [], 0.0, time.time()
    for start in range(0, 1 << 32, chunk):
        fn[(progs,)](start, out, BLOCK=BLOCK, enable_fp_fusion=False)
        o = out.view(progs, 5)
        if len(bad) < 20:
            bad += [hex(int(v)) for v in o[:, 4][o[:, 4] >= 0].tolist()[:20]]
        diff += int(o[:, 0].sum().item())
        unsure += int(o[:, 1].sum().item())
        emax = max(emax, float(o[:, 2].max().item()))
        live += int(o[:, 3].sum().item())
    rec = {"function": name, "settings": "TRUESTAR_RO_BOUNDS=derived TRUESTAR_RO_PAIRS=all", "inputs": 1 << 32,
           "certified_range_inputs": live, "uncertified": unsure, "uncertified_rate": unsure / max(live, 1),
           "differences": diff, "difference_inputs": bad[:20], "max_rel_error_pair": emax,
           "max_rel_error_pair_log2": math.log2(emax) if emax > 0 else None, "bound": R.fast_bound(name),
           "bound_log2": math.log2(R.fast_bound(name)), "gpu": torch.cuda.get_device_name(0),
           "seconds": round(time.time() - t0, 1), "dialect": "hip" if HIP else "cuda",
           "source_sha256": R.fast_source_sha256(name, hip=HIP), "triton": _triton_version(), "torch": torch.__version__}
    print(json.dumps(rec), flush=True)
    assert rec["differences"] == 0, rec
    assert rec["max_rel_error_pair"] <= PB.RECORDED[name]["bound"], rec
