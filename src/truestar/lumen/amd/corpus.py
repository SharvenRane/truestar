"""The Kiln case set and its bitwise CPU reference corpus (ROADMAP 06-05 device bring up, 06-07 gate).

One list of tile programs (`CASES`: pointwise, single pass and looped row reductions, and the layer
norm family) serves three users:

* the CPU tests (tests/test_lumen_amd.py) interpret Kiln's IR with irsim and compare it with the
  spec emulator, in wave32 and wave64;
* `build` (run on a CPU box that has the pinned ROCm LLVM) writes a corpus folder: per case the
  input bit patterns, the expected output bit patterns (the spec emulator under the device rules,
  checked equal to irsim in the target's wave size), the launch record (kernel arguments in order,
  grid, work group size) and one code object per target, each checked by the sieve. A manifest holds
  the SHA256 of every file, the toolchain hashes and the source commit;
* `check` (run on the AMD machine, `scripts/amd_corpus_check.py`) loads each code object through the
  HIP module API (`hip.py`), runs it on the stored inputs and compares the device bits with the
  stored reference, bit for bit.

The device rules (findings F1 and F2 of the P0 lane): the spec emulator's max and min take numpy's
operand order for a tie of opposite signed zeros and its narrowing returns +0.0 for a negative that
rounds to zero; Kiln follows the device (PTX max.NaN, cvt.rn keeps the sign). `device_rule_spec`
applies both rules to the spec while the corpus is built.

Inputs come from a generator seeded by the CRC32 of the case name, so every host builds the same
bits (no Python hash seed enters).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import zlib
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ... import kernel as K
from ...kernel import ir, triton_backend as tb
from .. import ptx, spec, tile
from . import irsim, kiln

TS = ptx.TileSchedule
ESIZE_NP = {"float32": np.uint32, "float16": np.uint16, "bfloat16": np.uint16}
TARGETS = ["gfx942", "gfx950", "gfx1100", "gfx1103", "gfx1200", "gfx1201"]
# the corpus targets: the 06-07 gate device (780M), CDNA3 and CDNA4 (MI300X, MI355X), and gfx1100
# (a discrete RDNA3 such as the free Radeon Test Drive W7900)
CORPUS_TARGETS = ["gfx1103", "gfx942", "gfx950", "gfx1100"]
FORMAT = "truestar-kiln-corpus-1"


# ------------------------------------------------------------------ programs


def prog(k, looped=False, fusion=None):
    """The tile program of kernel ``k`` for one mode, with ``sym_names`` {canonical: user symbol}."""
    ck, im, _ = ir.canonicalize(k)
    P = tile.for_mode(tile.lower_tile(ck, tb.plan(ck)), looped, fusion=fusion)
    canon = {b.name: b for b in ck.inputs}
    P.sym_names = {}
    for b in k.inputs:
        for su, sc in zip(b.shape, canon[im[b.name]].shape):
            if not isinstance(sc, int):
                P.sym_names[sc.name] = su.name
    P.kernel = k                                     # the user kernel (K.compile runs it on Triton)
    P.looped_mode, P.fusion = looped, fusion
    P.user_names = {im[b.name]: b.name for b in k.inputs}   # {canonical buffer: user buffer}
    return P


def _mn():
    M, N = K.sym("M"), K.sym("N")
    return M, N, K.axis("i", M), K.axis("j", N), K.axis("r", N)


def case_affine(dt_in="float32", dt_out="float32", fusion=None):
    """Pointwise affine x * w + b (an explicit fma under ``fusion``), with a float16 or bfloat16 input or output."""
    M, N, i, j, _ = _mn()
    x = K.buffer("x", (M, N), dt_in); w = K.buffer("w", (N,)); b = K.buffer("b", (N,))
    v = x[i, j]
    y = K.maximum(v * w[j] + b[j], K.minimum(v, w[j])) - K.where(v > b[j], v / (w[j] + 3.0), K.sqrt(K.abs_(v)))
    return prog(K.kernel("aff", [K.output("y", (i, j), y, dtype=dt_out)]), fusion=fusion)


def case_copy(dt_out):
    """A copy that narrows float32 to ``dt_out`` (the integer round to nearest even store)."""
    M, N, i, j, _ = _mn()
    x = K.buffer("x", (M, N))
    return prog(K.kernel("cp", [K.output("y", (i, j), x[i, j] * 1.0, dtype=dt_out)]))


def case_transposed():
    """A pointwise kernel that reads its input transposed (a strided lane axis)."""
    M, N, i, j, _ = _mn()
    x = K.buffer("x", (N, M)); w = K.buffer("w", (N,))
    return prog(K.kernel("tr", [K.output("y", (i, j), x[j, i] * w[j] + 1.0)]))


def case_rowreduce(kind, looped=False, dt_in="float32"):
    """A row sum, max or min (``kind``), single pass or looped, over a float32 or 16 bit input."""
    M, N, i, _, r = _mn()
    x = K.buffer("x", (M, N), dt_in)
    red = {"sum": K.reduce_sum, "max": K.reduce_max, "min": K.reduce_min}[kind]
    return prog(K.kernel("rr", [K.output("y", (i,), red(r, x[i, r] * 2.0 - 0.5))]), looped)


def case_layernorm(looped=False, dt_out="float32", dt_in="float32", affine=True):
    """Mean and variance by two row sums, then (x - mean) / sqrt(var + eps) * w + b: declared ops only
    (div_rn and sqrt_rn), the layer norm family of 06-05."""
    M, N, i, j, r = _mn()
    x = K.buffer("x", (M, N), dt_in)
    n = K.reduce_sum(r, x[i, r] * 0.0 + 1.0)
    mean = K.reduce_sum(r, x[i, r]) / n
    var = K.reduce_sum(r, (x[i, r] - mean) * (x[i, r] - mean)) / n
    y = (x[i, j] - mean) / K.sqrt(var + 1e-5)
    if affine:
        w = K.buffer("w", (N,)); b = K.buffer("b", (N,))
        y = y * w[j] + b[j]
    return prog(K.kernel("ln", [K.output("y", (i, j), y, dtype=dt_out)]), looped)


def case_rmsnorm(looped=False, dt_in="float32", dt_out="float32"):
    """Root mean square norm, x / sqrt(mean(x^2) + eps) * w, with the declared division and square
    root (no reciprocal square root approximation): the decoder norm of the layer norm family."""
    M, N, i, j, r = _mn()
    x = K.buffer("x", (M, N), dt_in); w = K.buffer("w", (N,))
    n = K.reduce_sum(r, x[i, r] * 0.0 + 1.0)
    ms = K.reduce_sum(r, x[i, r] * x[i, r]) / n
    y = x[i, j] / K.sqrt(ms + 1e-6) * w[j]
    return prog(K.kernel("rms", [K.output("y", (i, j), y, dtype=dt_out)]), looped)


def case_ln_stats(looped=False):
    """Layer norm forward statistics, the G0 forward kernel: per row mean and 1 / sqrt(var + eps)."""
    M, N, i, _, r = _mn()
    x = K.buffer("x", (M, N))
    n = K.reduce_sum(r, x[i, r] * 0.0 + 1.0)
    mean = K.reduce_sum(r, x[i, r]) / n
    var = K.reduce_sum(r, (x[i, r] - mean) * (x[i, r] - mean)) / n
    return prog(K.kernel("lnst", [K.output("mean", (i,), mean), K.output("rstd", (i,), 1.0 / K.sqrt(var + 1e-5))]),
                looped)


def case_ln_dmean(looped=False):
    """The d_mean kernel of the layer norm backward (the G0 backward kernel): per row mean of dy * w."""
    M, N, i, _, r = _mn()
    dy = K.buffer("dy", (M, N)); w = K.buffer("w", (N,))
    n = K.reduce_sum(r, dy[i, r] * 0.0 + 1.0)
    return prog(K.kernel("lndm", [K.output("dmean", (i,), K.reduce_sum(r, dy[i, r] * w[r]) / n)]), looped)


def case_ln_dx(looped=False):
    """Layer norm input gradient from the saved statistics: g = dy * w, xh = (x - mean) * rstd,
    dx = (g - mean(g) - xh * mean(g * xh)) * rstd."""
    M, N, i, j, r = _mn()
    x = K.buffer("x", (M, N)); dy = K.buffer("dy", (M, N)); w = K.buffer("w", (N,))
    mean = K.buffer("mu", (M,)); rstd = K.buffer("rs", (M,))
    n = K.reduce_sum(r, x[i, r] * 0.0 + 1.0)
    gm = K.reduce_sum(r, dy[i, r] * w[r]) / n
    gx = K.reduce_sum(r, dy[i, r] * w[r] * ((x[i, r] - mean[i]) * rstd[i])) / n
    xh = (x[i, j] - mean[i]) * rstd[i]
    dx = (dy[i, j] * w[j] - gm - xh * gx) * rstd[i]
    return prog(K.kernel("lndx", [K.output("dx", (i, j), dx)]), looped)


def case_rows3():
    """A row sum over the last axis of a three axis buffer (two row axes flattened)."""
    A, B, N = K.sym("A"), K.sym("B"), K.sym("N")
    x = K.buffer("x", (A, B, N))
    a, bb, r = K.axis("a", A), K.axis("b", B), K.axis("r", N)
    return prog(K.kernel("r3", [K.output("y", (a, bb), K.reduce_sum(r, x[a, bb, r]))]))


def case_softmax():
    """The softmax weight of each row (max, exp and sum reductions)."""
    M, N, i, j, _ = _mn()
    x = K.buffer("x", (M, N))
    return prog(K.kernel("sm", [K.output("y", (i, j), K.softmax_weight(x[i, j], over=j))]))


# (name, program builder, schedule, sizes): pointwise, single pass and looped row reductions; the
# schedules cover lanes below 32 with replicated rows, several warps per row, and v > 1. The last
# block is the layer norm family of 06-05: float16 inputs, no affine, the root mean square norm in
# single and looped form, and looped rows whose length is not a multiple of 16 (the open NVIDIA
# divergence of docs/LUMEN.md section 7a, item 1).
CASES: List[Tuple[str, Callable, TS, Dict[str, int]]] = [
    ("affine", case_affine, TS("pointwise", 8, 64, 2, 2), {"M": 37, "N": 150}),
    ("affine_fma", lambda: case_affine(fusion=True), TS("pointwise", 4, 128, 4, 1), {"M": 9, "N": 300}),
    ("affine_f16_bf16", lambda: case_affine("float16", "bfloat16"), TS("pointwise", 8, 64, 2, 2), {"M": 21, "N": 99}),
    ("affine_bf16_f16", lambda: case_affine("bfloat16", "float16"), TS("pointwise", 2, 32, 1, 1), {"M": 5, "N": 70}),
    ("transposed", case_transposed, TS("pointwise", 8, 64, 2, 1), {"M": 19, "N": 77}),
    ("rowsum_single", lambda: case_rowreduce("sum"), TS("single", 4, 256, 4, 2, "pairwise"), {"M": 11, "N": 200}),
    ("rowsum_single_seq", lambda: case_rowreduce("sum"), TS("single", 4, 256, 2, 4, "seq"), {"M": 6, "N": 256}),
    ("rowsum_small_lanes", lambda: case_rowreduce("sum"), TS("single", 2, 16, 4, 1), {"M": 7, "N": 13}),
    ("rowmax_single", lambda: case_rowreduce("max"), TS("single", 2, 128, 4, 1), {"M": 9, "N": 100}),
    ("rowmin_f16", lambda: case_rowreduce("min", dt_in="float16"), TS("single", 2, 64, 2, 1), {"M": 5, "N": 64}),
    ("rowsum_looped", lambda: case_rowreduce("sum", True), TS("looped", 1, 128, 4, 1, "pairwise"), {"M": 5, "N": 1000}),
    ("rowmax_looped", lambda: case_rowreduce("max", True), TS("looped", 1, 64, 2, 1), {"M": 3, "N": 333}),
    ("layernorm_single", case_layernorm, TS("single", 2, 128, 4, 1, "pairwise"), {"M": 7, "N": 96}),
    ("layernorm_looped", lambda: case_layernorm(True), TS("looped", 1, 256, 4, 2, "pairwise"), {"M": 4, "N": 777}),
    ("layernorm_single_bf16", lambda: case_layernorm(dt_out="bfloat16"), TS("single", 1, 64, 2, 1), {"M": 3, "N": 64}),
    ("rows3", case_rows3, TS("single", 4, 64, 4, 1), {"A": 3, "B": 5, "N": 50}),
    # the layer norm family (06-05)
    ("layernorm_f16_in_out", lambda: case_layernorm(dt_in="float16", dt_out="float16"),
     TS("single", 1, 256, 4, 2, "pairwise"), {"M": 5, "N": 192}),
    ("layernorm_plain", lambda: case_layernorm(affine=False), TS("single", 4, 64, 2, 1), {"M": 9, "N": 50}),
    ("layernorm_looped_unaligned", lambda: case_layernorm(True), TS("looped", 1, 256, 4, 2, "pairwise"),
     {"M": 3, "N": 4100}),
    ("rmsnorm_single", case_rmsnorm, TS("single", 2, 128, 4, 1, "pairwise"), {"M": 6, "N": 128}),
    ("rmsnorm_looped_f16", lambda: case_rmsnorm(True, "float16", "float16"), TS("looped", 1, 256, 4, 2, "pairwise"),
     {"M": 3, "N": 1100}),
    ("rmsnorm_bf16_out", lambda: case_rmsnorm(dt_out="bfloat16"), TS("single", 1, 64, 2, 1, "seq"), {"M": 4, "N": 64}),
    # the G0 kernels: forward statistics, the d_mean backward kernel, and the input gradient
    ("ln_stats_single", case_ln_stats, TS("single", 2, 256, 4, 1, "pairwise"), {"M": 9, "N": 200}),
    ("ln_stats_looped", lambda: case_ln_stats(True), TS("looped", 1, 256, 4, 2, "pairwise"), {"M": 3, "N": 2050}),
    ("ln_dmean_single", case_ln_dmean, TS("single", 2, 128, 4, 1, "pairwise"), {"M": 7, "N": 128}),
    ("ln_dmean_looped", lambda: case_ln_dmean(True), TS("looped", 1, 256, 4, 1, "seq"), {"M": 3, "N": 1500}),
    ("ln_dx_single", case_ln_dx, TS("single", 2, 128, 4, 1, "pairwise"), {"M": 5, "N": 96}),
]


def lumen_route(name: str, bld: Callable, sizes: Dict[str, int], fold: str):
    """The case as Lumen's NVIDIA routing would schedule it (``LumenKernel._schedule``: Triton's default
    config for the sizes, vector width only when every row is 16 byte aligned) with the thread fold
    ``fold`` of a given Triton ("seq" through 3.7, "pairwise" from 3.8): the schedule under which Kiln
    must equal the Triton same bits path on the device (06-07 G0 bits half).

    Returns:
        (name@lumen_<fold>, builder, schedule, sizes), or None when Lumen routes no tile kernel for it.
    """
    from .. import backend
    from ..errors import Unsupported
    P = bld()
    try:
        lk = backend.LumenKernel(P.kernel, validate=False)
    except Unsupported:
        return None
    env = case_env(P, sizes)
    dts = [dt for _, _, dt in P.inputs] + [o.dtype for o in P.outputs]
    esize = min(ptx.ESIZE[d] for d in dts)
    ext = sizes.get("N", 1)
    aligned = all((ext * ptx.ESIZE[d]) % 16 == 0 for d in dts)
    S = lk._schedule(env, esize, aligned)
    v = S.v if (S.v > 1 and aligned and ext % S.v == 0) else 1
    S = TS(S.mode, S.BR, S.BC, S.W, v, fold)
    looped = S.mode == "looped"

    def build_routed():
        Q = bld()
        return Q if Q.looped_mode == looped else prog(Q.kernel, looped, Q.fusion)
    try:
        kiln.emit(build_routed(), S, "gfx1103")
    except Unsupported:
        return None
    return (f"{name}@lumen_{fold}", build_routed, S, sizes)


def routed_cases(fold: str, names: Optional[List[str]] = None):
    """``lumen_route`` of every case that Lumen routes and Kiln emits (optionally only ``names``); the
    transposed case is left out (a strided lane axis stays on Triton, docs/LUMEN.md 6)."""
    out = []
    for name, bld, _, sizes in CASES:
        if (names and name not in names) or name == "transposed":
            continue
        r = lumen_route(name, bld, sizes, fold)
        if r is not None:
            out.append(r)
    return out


# ------------------------------------------------------------------ inputs, bits, launch record


def seed_of(name: str, salt: int = 0) -> int:
    """A host independent seed for a case (CRC32 of its name plus a salt)."""
    return (zlib.crc32(name.encode()) + salt) & 0xFFFFFFFF


def case_env(P, sizes: Dict[str, int]) -> Dict[str, int]:
    """{canonical symbol: value} from the case's {user symbol: value}."""
    return {c: sizes[u] for c, u in P.sym_names.items()}


def unit_spec(P) -> Dict[str, bool]:
    """Unit stride specializations of every buffer's last dimension."""
    s = {}
    for name, shape, _ in P.inputs:
        s[f"unit_{name}_{len(shape) - 1}"] = True
    for o in P.outputs:
        s[f"unit_{o.name}_{len(o.index) - 1}"] = True
    return s


def make_inputs(P, env, rng, nan_frac=0.0) -> Dict[str, np.ndarray]:
    """Random inputs over 12 binades with a subnormal, a negative zero and a negative subnormal up
    front; float16 and bfloat16 inputs hold values of their format."""
    out = {}
    for name, shape, dt in P.inputs:
        dims = tuple(s if isinstance(s, int) else env[s.name] for s in shape)
        x = rng.standard_normal(dims) * np.exp2(rng.integers(-6, 6, dims))
        x = x.astype(np.float32)
        if x.size > 4:
            flat = x.reshape(-1)
            flat[0], flat[1], flat[2] = np.float32(1e-40), np.float32(-0.0), np.float32(-3e-39)
            if nan_frac:
                flat[rng.random(flat.size) < nan_frac] = np.nan
        if dt == "float16":
            x = x.astype(np.float16)
        elif dt == "bfloat16":
            x = (x.view(np.uint32) & 0xFFFF0000).view(np.float32)
        out[name] = x
    return out


def to_bits(x, dt) -> np.ndarray:
    """Flat bit patterns of values of format ``dt`` (uint32 for float32, uint16 otherwise)."""
    if dt == "float32":
        return np.ascontiguousarray(x, dtype=np.float32).reshape(-1).view(np.uint32).copy()
    if dt == "float16":
        return np.ascontiguousarray(x, dtype=np.float16).reshape(-1).view(np.uint16).copy()
    return (np.ascontiguousarray(x, dtype=np.float32).reshape(-1).view(np.uint32) >> 16).astype(np.uint16)


def from_bits(b, dt) -> np.ndarray:
    """float64 values of flat bit patterns of format ``dt``."""
    if dt == "float32":
        return np.asarray(b, np.uint32).view(np.float32).astype(np.float64)
    if dt == "float16":
        return np.asarray(b, np.uint16).view(np.float16).astype(np.float64)
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _strides(dims):
    st = [1] * len(dims)
    for d in range(len(dims) - 2, -1, -1):
        st[d] = st[d + 1] * dims[d + 1]
    return st


def sentinel(dt: str) -> int:
    """The pattern an output buffer holds before the launch (a signalling NaN the kernel never writes)."""
    return 0x7FBADBAD if dt == "float32" else 0x7DAD


def launch_record(P, S, env, inputs) -> Dict:
    """Everything a launch needs, in the kernel's parameter order (``kiln._Kiln.params``).

    Returns:
        {"args": [[name, "ptr" | "i32", int value or None]], "buffers": {name: {"dtype", "size",
        "role"}}, "grid": [x, y], "threads": work items per group, "out_shapes": {name: dims},
        "bits": {buffer name: numpy bits}} (the bits of inputs, and the sentinel filled outputs).
    """
    R = 1
    rows = [s if isinstance(s, int) else env[s.name] for s in P.rows]
    for s in rows:
        R *= s
    ext = P.lane if P.lane is not None else P.rsize
    L = 1 if ext is None else (ext if isinstance(ext, int) else env[ext.name])
    ints = {"ROWS": R, "LANES": L}
    for s in P.symbols:
        ints[f"S_{s}"] = env[s]
    bits, buffers, out_shapes = {}, {}, {}
    for name, shape, dt in P.inputs:
        dims = [s if isinstance(s, int) else env[s.name] for s in shape]
        bits[f"p_{name}"] = to_bits(inputs[name], dt)
        buffers[f"p_{name}"] = {"dtype": dt, "size": int(np.prod(dims)), "role": "in"}
        for d, st in enumerate(_strides(dims)):
            ints[f"st_{name}_{d}"] = st
    for o in P.outputs:
        dims = [rows[ix[1]] if ix[0] == "row" else L for ix in o.index]
        out_shapes[o.name] = dims
        n = int(np.prod(dims))
        bits[f"p_{o.name}"] = np.full(n, sentinel(o.dtype), dtype=ESIZE_NP[o.dtype])
        buffers[f"p_{o.name}"] = {"dtype": o.dtype, "size": n, "role": "out"}
        for d, st in enumerate(_strides(dims)):
            ints[f"st_{o.name}_{d}"] = st
    params = kiln._Kiln(P, S, {}, kiln.target("gfx942"), "k").params()
    args = [[n, ty, None if ty == "ptr" else int(ints[n])] for n, ty in params]
    gx = -(-R // S.BR)
    gy = -(-L // S.BC) if S.mode == "pointwise" else 1
    return {"args": args, "buffers": buffers, "grid": [gx, gy], "threads": S.W * 32, "out_shapes": out_shapes,
            "bits": bits}


def run_ir(P, S, text, env, inputs, wave) -> Dict[str, np.ndarray]:
    """Interpret Kiln's ``text`` over the whole grid with irsim: {output name: float64 array}."""
    rec = launch_record(P, S, env, inputs)
    args = {n: (rec["bits"][n] if ty == "ptr" else v) for n, ty, v in rec["args"]}
    mem = irsim.launch(text, args, tuple(rec["grid"]), wave)
    return {o.name: from_bits(mem[f"p_{o.name}"], o.dtype).reshape(rec["out_shapes"][o.name]) for o in P.outputs}


def same_bits(a, b) -> Tuple[bool, int]:
    """(every element has the same bits, the count that differ); NaN equals NaN (canonical on both)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    nan = np.isnan(a) & np.isnan(b)
    eq = (a == b) & (np.signbit(a) == np.signbit(b))
    return bool(np.all(nan | eq)), int(np.sum(~(nan | eq)))


# ------------------------------------------------------------------ the device rules on the spec


class PtxMaxMinNumpy:
    """numpy with maximum and minimum replaced by the PTX max.NaN / min.NaN rule (a NaN operand gives
    NaN; a tie of zeros gives +0.0 for max unless both are -0.0, and -0.0 for min unless both are
    +0.0). Finding F1 of DONE_06_AMDEMIT_P0."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def _tie(a, b, r, keep_neg_when):
        a, b = np.asarray(a), np.asarray(b)
        z = (a == 0) & (b == 0)
        neg = keep_neg_when(np.signbit(a), np.signbit(b))
        zero = np.where(neg, -0.0, 0.0).astype(np.asarray(r).dtype)
        return np.where(z, zero, r)

    def maximum(self, a, b):
        """Elementwise max under the PTX max.NaN rule, zeros ordered by sign."""
        return self._tie(a, b, np.maximum(a, b), np.logical_and)

    def minimum(self, a, b):
        """Elementwise min under the PTX min.NaN rule, zeros ordered by sign."""
        return self._tie(a, b, np.minimum(a, b), np.logical_or)


_ORIG_ROUND = spec.round_to


def round_keeping_zero_sign(t, x, mode="rne"):
    """types.round_to with the sign of a zero result taken from the input, as cvt.rn.f16.f32 and
    cvt.rn.bf16.f32 do (finding F2 of DONE_06_AMDEMIT_P0)."""
    r = _ORIG_ROUND(t, x, mode)
    x = np.asarray(x, dtype=np.float64)
    return np.where((r == 0) & ~np.isnan(x), np.copysign(0.0, x), r)


@contextlib.contextmanager
def device_rule_spec():
    """The spec emulator with the two device rules, restored on exit."""
    from .. import trees
    saved = (spec.np, trees.np, spec.round_to)
    shim = PtxMaxMinNumpy()
    spec.np, trees.np, spec.round_to = shim, shim, round_keeping_zero_sign
    try:
        yield spec
    finally:
        spec.np, trees.np, spec.round_to = saved


# ------------------------------------------------------------------ the corpus


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def reference(name: str, build: Callable, S: TS, sizes: Dict[str, int]):
    """(program, env, inputs, expected {output: float64 array}) of one case under the device rules."""
    P = build()
    kiln.emit(P, S, "gfx942", unit_spec(P))          # sets the schedule's tree on every reduction
    env = case_env(P, sizes)
    rng = np.random.default_rng(seed_of(name))
    inputs = make_inputs(P, env, rng, nan_frac=0.01 if "max" in name or "min" in name else 0.0)
    with device_rule_spec():
        want, exact = spec.emulate(P, inputs, env)
    if not exact:
        raise ValueError(f"TS1601: case {name}: the spec emulator is not exact for it (a native approximation)")
    return P, env, inputs, want


def build(outdir: str, targets: Optional[List[str]] = None, tc=None, cases=None, commit: str = "",
          check_irsim: bool = True) -> Dict:
    """Write the corpus folder: per case ``<case>/case.json``, ``<case>/bits.npz`` (inputs, the
    sentinel filled outputs and the expected outputs) and ``<case>/<gfx>.hsaco`` (plus the IR text
    ``<gfx>.ll``), and ``manifest.json`` with the SHA256 of every file.

    Every code object passes the sieve (IR, ISA, descriptor); with ``check_irsim`` the IR of every
    target is interpreted in the target's wave size and must give the expected bits.

    Args:
        outdir: the corpus folder (created).
        targets: AMD processors (default ``CORPUS_TARGETS``).
        tc: a ``toolchain.Toolchain`` (default: the pin, ``toolchain.find()``).
        cases: a subset of ``CASES`` (default all).
        commit: the source commit, recorded in the manifest.
        check_irsim: interpret every target's IR (slow for big cases, exact).
    Returns:
        the manifest dict.
    Raises:
        LumenError: TS1612 when a code object fails the sieve, TS1613 for the toolchain.
        AssertionError: irsim and the spec disagree (a Kiln bug: nothing is written for that case).
    """
    from ..errors import LumenError
    from . import sieve, toolchain
    targets = targets or CORPUS_TARGETS
    tc = tc or toolchain.find(strict=True)
    os.makedirs(outdir, exist_ok=True)
    files: Dict[str, str] = {}
    entries = []
    for name, bld, S, sizes in (cases or CASES):
        P, env, inputs, want = reference(name, bld, S, sizes)
        rec = launch_record(P, S, env, inputs)
        exp = {f"want_{o.name}": to_bits(want[o.name], o.dtype) for o in P.outputs}
        d = os.path.join(outdir, name)
        os.makedirs(d, exist_ok=True)
        arrays = dict(rec["bits"])
        arrays.update(exp)
        np.savez(os.path.join(d, "bits.npz"), **arrays)
        objs = {}
        for gfx in targets:
            t = kiln.target(gfx)
            text = kiln.emit(P, S, gfx, unit_spec(P), name="lumen_kern")
            if check_irsim:
                got = run_ir(P, S, text, env, inputs, t.wave)
                for o in P.outputs:
                    ok, bad = same_bits(got[o.name], want[o.name])
                    assert ok, f"{name} {gfx}: irsim differs from the spec in {bad} outputs"
            b = tc.build(text, gfx)
            errs = sieve.errors(sieve.check_build(b))
            if errs:
                raise LumenError("TS1612", f"{name} {gfx}: " + "; ".join(str(f) for f in errs))
            for fn, data in ((f"{gfx}.hsaco", b.hsaco), (f"{gfx}.ll", text.encode())):
                with open(os.path.join(d, fn), "wb") as f:
                    f.write(data)
            (kd,) = b.descriptors.values()
            objs[gfx] = {"hsaco": f"{gfx}.hsaco", "sha256": _sha(b.hsaco), "wave": t.wave,
                         "kernarg_size": int(kd.kernarg_size), "lds_bytes": int(kd.group_segment_fixed_size),
                         "rsrc1": int(kd.rsrc1), "properties": int(kd.properties),
                         "ir_asks": sorted(sieve.ir_asks(text)),
                         "mnemonics": sorted(set(sieve.mnemonics(b.disasm)))}
        case = {"name": name, "schedule": str(S), "sizes": sizes, "kernel": "lumen_kern",
                "args": rec["args"], "buffers": rec["buffers"], "grid": rec["grid"], "threads": rec["threads"],
                "outputs": [[o.name, o.dtype, rec["out_shapes"][o.name]] for o in P.outputs], "objects": objs}
        with open(os.path.join(d, "case.json"), "w", newline="\n") as f:
            json.dump(case, f, indent=1, sort_keys=True)
        for fn in sorted(os.listdir(d)):
            with open(os.path.join(d, fn), "rb") as f:
                files[f"{name}/{fn}"] = _sha(f.read())
        entries.append(name)
    manifest = {"format": FORMAT, "commit": commit, "targets": targets, "cases": entries,
                "toolchain": {"version": tc.version_text.splitlines()[0], "hashes": tc.hashes},
                "files": files}
    manifest["digest"] = _sha(json.dumps(files, sort_keys=True).encode())
    with open(os.path.join(outdir, "manifest.json"), "w", newline="\n") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return manifest


def verify_files(corpus: str) -> List[str]:
    """Files of the corpus whose SHA256 differs from the manifest (empty when intact)."""
    with open(os.path.join(corpus, "manifest.json")) as f:
        m = json.load(f)
    bad = []
    for rel, h in sorted(m["files"].items()):
        p = os.path.join(corpus, *rel.split("/"))
        if not os.path.isfile(p):
            bad.append(f"{rel}: missing")
            continue
        with open(p, "rb") as f:
            if _sha(f.read()) != h:
                bad.append(f"{rel}: sha256 differs")
    return bad


def rebuild_compare(corpus: str, tc, targets: Optional[List[str]] = None) -> Dict:
    """Rebuild every stored IR text with toolchain ``tc`` and compare the code object bytes with the
    corpus (the 06-07 leg "the pinned toolchain runs on the Windows 780M box": the Windows build of the
    same ROCm LLVM must write the same bytes as the Linux one that built the corpus).

    Returns:
        {"toolchain": version line, "hashes": tool hashes, "same": n, "total": n,
        "differ": [[case, gfx, corpus sha256, rebuilt sha256]], "sieve": [[case, gfx, finding]]}.
    """
    from . import sieve
    with open(os.path.join(corpus, "manifest.json")) as f:
        m = json.load(f)
    out = {"toolchain": tc.version_text.splitlines()[0], "hashes": tc.hashes, "same": 0, "total": 0,
           "differ": [], "sieve": []}
    for name in m["cases"]:
        with open(os.path.join(corpus, name, "case.json")) as f:
            c = json.load(f)
        for gfx, obj in sorted(c["objects"].items()):
            if targets and gfx not in targets:
                continue
            with open(os.path.join(corpus, name, f"{gfx}.ll")) as f:
                text = f.read()
            b = tc.build(text, gfx)
            h = _sha(b.hsaco)
            out["total"] += 1
            if h == obj["sha256"]:
                out["same"] += 1
            else:
                out["differ"].append([name, gfx, obj["sha256"], h])
            out["sieve"] += [[name, gfx, str(x)] for x in sieve.errors(sieve.check_build(b))]
    return out


def check(corpus: str, arch: str, run_kernel: Callable, cases: Optional[List[str]] = None) -> Dict:
    """Run every case's code object for ``arch`` and compare the device bits with the reference.

    Args:
        corpus: the corpus folder.
        arch: the device's processor (``gfx1103`` etc.); a case without that object is reported missing.
        run_kernel: ``f(hsaco bytes, kernel name, args [[name, type, value]], buffers {name: numpy
            bits}, grid, threads) -> {name: numpy bits after the launch}`` (``hip.run_kernel``).
        cases: names to run (default all).
    Returns:
        {"arch", "cases": {name: {"equal": bool, "differ": int, "of": int, "first": [...]}},
        "equal": n, "total": n, "files_bad": [...]}.
    """
    with open(os.path.join(corpus, "manifest.json")) as f:
        m = json.load(f)
    report = {"arch": arch, "manifest_digest": m.get("digest"), "commit": m.get("commit"),
              "files_bad": verify_files(corpus), "cases": {}}
    for name in (cases or m["cases"]):
        d = os.path.join(corpus, name)
        with open(os.path.join(d, "case.json")) as f:
            c = json.load(f)
        obj = c["objects"].get(arch)
        if obj is None:
            report["cases"][name] = {"equal": False, "error": f"no code object for {arch}"}
            continue
        with open(os.path.join(d, obj["hsaco"]), "rb") as f:
            code = f.read()
        z = np.load(os.path.join(d, "bits.npz"))
        bufs = {k: z[k].copy() for k in c["buffers"]}
        try:
            got = run_kernel(code, c["kernel"], c["args"], bufs, c["grid"], c["threads"])
        except Exception as e:          # one failing launch must not hide the other cases
            report["cases"][name] = {"equal": False, "error": f"{type(e).__name__}: {e}"}
            continue
        entry = {"equal": True, "differ": 0, "of": 0, "first": []}
        for oname, dt, _ in c["outputs"]:
            g = np.asarray(got[f"p_{oname}"])
            w = z[f"want_{oname}"]
            ok, bad = same_bits(from_bits(g, dt), from_bits(w, dt))
            entry["of"] += int(w.size)
            entry["differ"] += bad
            if not ok:
                entry["equal"] = False
                idx = np.nonzero(g != w)[0][:8]
                entry["first"] += [[oname, int(i), int(g[i]), int(w[i])] for i in idx]
        report["cases"][name] = entry
    report["total"] = len(report["cases"])
    report["equal"] = sum(1 for v in report["cases"].values() if v.get("equal"))
    return report


def builder_of(name: str):
    """The program builder of a corpus case name (a plain case, or ``<case>@lumen_<fold>``)."""
    base, _, route = name.partition("@lumen_")
    for n, bld, S, sizes in CASES:
        if n == base:
            if not route:
                return bld
            r = lumen_route(n, bld, sizes, route)
            return r[1] if r else None
    return None


SAME_BITS_OPTS = {"math": "round_once", "deterministic": True}   # cpu_backend.same_bits_mode: the same bits path


def triton_check(corpus: str, cases: Optional[List[str]] = None, device: str = "cuda", same_bits: bool = True) -> Dict:
    """Run every case's kernel through the Triton same bits path (``K.compile(kernel, device,
    math="round_once", deterministic=True)``, cpu_backend.same_bits_mode; ``same_bits=False`` gives the default
    path) on the stored inputs and compare with the stored reference bits: the "Triton same bits path" side
    of the 06-07 G0 bits half, on whatever torch device runs it (the 780M under the ROCm torch build, an
    NVIDIA GPU under CUDA).

    Returns:
        {"triton": version, "cases": {name: {"equal", "differ", "of"} or {"error"}}, "equal", "total"}.
    """
    import torch
    try:
        import triton
        tv = triton.__version__
    except ImportError:
        tv = None
    TD = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    WIDE = {"float32": torch.int32, "float16": torch.int16, "bfloat16": torch.int16}
    with open(os.path.join(corpus, "manifest.json")) as f:
        m = json.load(f)
    rep = {"triton": tv, "torch": torch.__version__, "same_bits": same_bits, "cases": {}}
    for name in (cases or m["cases"]):
        with open(os.path.join(corpus, name, "case.json")) as f:
            c = json.load(f)
        bld = builder_of(name)
        if bld is None:
            rep["cases"][name] = {"equal": False, "error": "no builder for this case name"}
            continue
        P = bld()
        z = np.load(os.path.join(corpus, name, "bits.npz"))
        ins = {}
        for cname, shape, dt in P.inputs:
            dims = [s if isinstance(s, int) else c["sizes"][P.sym_names[s.name]] for s in shape]
            raw = np.ascontiguousarray(z[f"p_{cname}"]).view(np.int32 if dt == "float32" else np.int16).copy()
            t = torch.from_numpy(raw).view(TD[dt])
            ins[P.user_names[cname]] = t.reshape(dims).to(device)
        try:
            from ... import kernel as Kmod
            r = Kmod.compile(P.kernel, device, tune=False, **(SAME_BITS_OPTS if same_bits else {}))(**ins)
        except Exception as e:
            rep["cases"][name] = {"equal": False, "error": f"{type(e).__name__}: {e}"[:400]}
            continue
        outs = r if isinstance(r, dict) else {P.kernel.outputs[0].name: r}
        entry = {"equal": True, "differ": 0, "of": 0}
        for (oname, dt, _), o in zip(c["outputs"], P.kernel.outputs):
            g = outs[o.name].detach().to(TD[dt]).contiguous().view(WIDE[dt]).cpu().numpy().reshape(-1)
            g = g.astype(np.uint32 if dt == "float32" else np.uint16)
            ok, bad = same_bits(from_bits(g, dt), from_bits(z[f"want_{oname}"], dt))
            entry["of"] += int(g.size)
            entry["differ"] += bad
            entry["equal"] = entry["equal"] and ok
        rep["cases"][name] = entry
    rep["total"] = len(rep["cases"])
    rep["equal"] = sum(1 for v in rep["cases"].values() if v.get("equal"))
    return rep
