"""Derived tolerances: `truestar.assert_derived_close(fn, inputs, out)` with no rtol or atol to guess.

The question a tolerance answers is "how far from exact can a correct implementation of fn be, on
these inputs, in this precision?". Truestar answers it per element, from fn itself:

1. Reference: fn in float64 on the inputs widened exactly (on the device of `out`).
2. Rounded run: fn in float64 with every op result rounded to the working dtype (and the inputs of
   matmuls and convolutions rounded to TF32 when the device policy allows TF32). This is what a
   correct kernel that rounds once per op computes; the backward check uses the same run.
3. Error model runs: fn in float64 where every op result gets a random error of the size a correct
   kernel can make: about one unit roundoff of the result for arithmetic, four for transcendental
   functions (fast GPU math), and for an op that reduces (matmul, convolution, sum, mean, softmax,
   norms) sqrt(K) unit roundoffs of the accumulation precision times the sum of the absolute terms
   (computed by the op on |inputs|). Errors propagate through the rest of fn as they would in a real
   kernel. The spread over these runs gives a standard deviation per output element.

An element passes when |out - ref| <= LAMBDA * sigma + |rounded - ref| + 1 ulp (+ a tiny absolute
floor), and the whole output passes when its RMS error is at most LAMBDA_RMS times the RMS of sigma.
LAMBDA is a floor: sigma is estimated from SAMPLES runs, so an element's error over it is Student t
with SAMPLES degrees of freedom, and the multiple is that distribution's quantile at FAMILY_ALPHA /
elements (element_lambda: 8 for small outputs, larger for outputs of many elements). So the rounded run itself always passes, a near tie that the rounded run flips is allowed, and a
broad accuracy loss (float16 accumulation, TF32 where IEEE float32 was required) fails even when
each element alone is small. The model is conservative (unit roundoff as the standard deviation of
a rounding error whose true deviation is u / sqrt(3)), so LAMBDA = 8 sits far out in the tail. The
running sums of a round to nearest accumulation (sums, norms, float32 matmuls without TF32) take
u / sqrt(3) per step in their probabilistic tier (NEAREST_STEP), the step model of the kernel
check's sum bound; their rigorous tier and every other op keep u.

Failures say which elements, by how much (also in ulps), whether the error looks like reordering
noise, where in the tensor the bad elements sit (a tail, one index, a diagonal), and which policy
would explain them (float16 accumulation, TF32).
"""

from __future__ import annotations

import contextlib
import copy
import functools
import itertools
import math
import time
import types
import weakref
from collections import OrderedDict
from collections.abc import Sequence as _SequenceABC
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from .capture import flatten_tensors, map_tensors

LAMBDA = 8.0  # per element: allowed multiples of the error model's standard deviation (at least)
FAMILY_ALPHA = 1e-3  # per output: chance that a correct output has any element over its bound
LAMBDA_RMS = 2.0  # whole output: allowed RMS error over the RMS of the standard deviation
SAMPLES = 8  # error model runs per derived tolerance
ABS_FLOOR = 1e-3  # times unit roundoff times the RMS of the reference: floor for exact zeros

UNIT_ROUNDOFF = {torch.float64: 2.0 ** -53, torch.float32: 2.0 ** -24,
                 torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8}
MANTISSA = {torch.float64: 53, torch.float32: 24, torch.float16: 11, torch.bfloat16: 8}
MIN_EXP = {torch.float64: -1021, torch.float32: -125, torch.float16: -13, torch.bfloat16: -125}
TF32_U = 2.0 ** -11
RPR_FACTOR = 2.0  # split K partial sums rounded to the working dtype (see _matmul_sigma)

def _t_two_sided_tail(x: float, nu: int) -> float:
    """P(|T| > x) for Student's t with nu degrees of freedom, by the closed forms in theta =
    atan(x / sqrt(nu)) (Abramowitz and Stegun 26.7.3 and 26.7.4)."""
    th = math.atan(x / math.sqrt(nu))
    s, c = math.sin(th), math.cos(th)
    if nu % 2 == 0:
        term, acc = 1.0, 1.0
        for k in range(1, nu // 2):
            term *= (2 * k - 1) / (2 * k) * c * c
            acc += term
        inside = s * acc
    elif nu == 1:
        inside = 2.0 * th / math.pi
    else:
        term, acc = c, c
        for k in range(1, (nu - 1) // 2):
            term *= (2 * k) / (2 * k + 1) * c * c
            acc += term
        inside = 2.0 / math.pi * (th + s * acc)
    return max(0.0, 1.0 - inside)


def element_lambda(samples: int, elements: int, alpha: float = FAMILY_ALPHA) -> float:
    """Multiples of the estimated sigma an element may be off.

    sigma is estimated from ``samples`` zero mean error model runs, so sigma_hat^2 / sigma^2 is
    chi^2(samples) / samples, and a correct element's error over sigma_hat is Student t with ``samples``
    degrees of freedom, not a normal deviate. With 8 samples P(|t| > 8) is 4.4e-5: an output of a
    million correct elements would have about 40 over 8 sigma_hat (the fair benchmark's encoder
    layer: 2 of 786432 at 10 sigma_hat, with an independent float32 evaluation at the same places).
    The bound is the two sided t quantile at alpha / elements (Bonferroni: a correct output fails
    with probability at most alpha), and never below LAMBDA."""
    p = alpha / max(1, int(elements))
    if _t_two_sided_tail(LAMBDA, samples) <= p:
        return LAMBDA
    lo, hi = LAMBDA, LAMBDA
    while _t_two_sided_tail(hi, samples) > p:
        lo, hi = hi, hi * 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _t_two_sided_tail(mid, samples) > p:
            lo = mid
        else:
            hi = mid
    return hi


_PRECISION_ORDER = [torch.float64, torch.float32, torch.bfloat16, torch.float16]


class ToleranceError(AssertionError):
    """`truestar.assert_derived_close` failed: the output is further off than a correct implementation of
    fn can be on these inputs. `report` holds the full CloseReport. Code TS2264."""

    code = "TS2264"

    def __init__(self, message: str, report: "CloseReport"):
        super().__init__(message)
        self.report = report


# ----------------------------------------------------------------------------- policy


@dataclass(frozen=True)
class Policy:
    """How a correct implementation computes: working dtype, accumulation dtype inside one op's
    reduction, TF32 for matmuls and convolutions, and cuBLAS reduced precision split K."""

    dtype: torch.dtype
    accumulate: torch.dtype
    tf32_mm: bool = False
    tf32_conv: bool = False
    reduced_precision_reduction: bool = False

    @property
    def u(self) -> float:
        """Unit roundoff of the working dtype, from UNIT_ROUNDOFF."""
        return UNIT_ROUNDOFF[self.dtype]

    @property
    def u_acc(self) -> float:
        """Unit roundoff of the accumulation dtype, from UNIT_ROUNDOFF."""
        return UNIT_ROUNDOFF[self.accumulate]

    def describe(self) -> str:
        """A comma separated sentence fragment naming the result dtype, the accumulation dtype and,
        when set, TF32 matmuls or convolutions and reduced precision split K."""
        d = _name(self.dtype)
        parts = [f"{d} results", f"{_name(self.accumulate)} accumulation"]
        if self.tf32_mm or self.tf32_conv:
            which = " and ".join(w for w, on in (("matmuls", self.tf32_mm),
                                                 ("convolutions", self.tf32_conv)) if on)
            parts.append(f"TF32 {which}")
        if self.reduced_precision_reduction:
            parts.append("reduced precision split K")
        return ", ".join(parts)

    def as_dict(self) -> Dict[str, Any]:
        """The policy as a JSON ready dict: dtype names as strings and the three boolean flags."""
        return {"dtype": _name(self.dtype), "accumulate": _name(self.accumulate),
                "tf32_matmul": self.tf32_mm, "tf32_conv": self.tf32_conv,
                "reduced_precision_reduction": self.reduced_precision_reduction}


def _name(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def _dtype(x) -> Optional[torch.dtype]:
    if x is None or isinstance(x, torch.dtype):
        return x
    return getattr(torch, str(x).replace("torch.", ""))


def policy_for(dtype: torch.dtype, device: Union[str, torch.device] = "cpu",
               tf32: Optional[bool] = None, accumulate=None) -> Policy:
    """The device policy for `dtype` on `device`: half types accumulate in float32; TF32 follows
    torch's flags on CUDA (`torch.backends.cuda.matmul.allow_tf32`, the float32 matmul precision,
    `torch.backends.cudnn.allow_tf32`) unless `tf32` says otherwise; never on the CPU."""
    dtype = _dtype(dtype)
    dev = torch.device(device).type
    acc = _dtype(accumulate) or (torch.float64 if dtype == torch.float64 else torch.float32)
    cuda = dev == "cuda"
    if dtype != torch.float32:
        tf_mm = tf_conv = False
    elif tf32 is not None:
        tf_mm = tf_conv = bool(tf32)
    else:
        mm, conv = tf32_flags()
        tf_mm, tf_conv = cuda and mm, cuda and conv
    rpr = False
    if cuda and dtype == torch.float16:
        rpr = bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    elif cuda and dtype == torch.bfloat16:
        rpr = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    return Policy(dtype, acc, tf_mm, tf_conv, rpr)


def tf32_flags() -> Tuple[bool, bool]:
    """(TF32 matmuls, TF32 convolutions) as torch's flags stand now. Reads the legacy flags
    (allow_tf32, the float32 matmul precision) and the fp32_precision ones; torch raises on a read
    once both kinds were set, so each read is guarded and any one that says TF32 counts."""
    def read(get) -> bool:
        try:
            return bool(get())
        except Exception:
            return False

    m, c = torch.backends.cuda.matmul, torch.backends.cudnn
    mm = (read(lambda: m.allow_tf32) or read(lambda: torch.get_float32_matmul_precision() != "highest")
          or read(lambda: getattr(m, "fp32_precision", "") == "tf32"))
    conv = read(lambda: c.allow_tf32) or read(
        lambda: getattr(getattr(c, "conv", None), "fp32_precision", "") == "tf32")
    return mm, conv


@dataclass(frozen=True)
class Exceedance:
    """Bounded exceedance, a named policy that `Tolerance.check` applies only when asked.

    At most `per_million` elements per million of an output (and at least `minimum`) may be over
    their bound, each by at most `cap` times it, and only where a kernel bug does not sit: never on
    a tile edge (index 0 or tile - 1 modulo `tile`, in any dim or in the flat index), the first or
    last index of a dim, the partial last tile of a dim, or within one of the diagonal of the last
    two dims. Any excused element on one of those places, any over the cap, more than allowed, a
    non finite mismatch or an RMS error over LAMBDA_RMS keeps the strict verdict. Every excused
    element is named, with its ratio, in the report. Default values: the owner's call
    (2026-11-27)."""

    per_million: float = 1.0
    minimum: int = 1
    cap: float = 1.5
    tile: int = 16

    def allowed(self, n: int) -> int:
        """How many elements of an output may be excused.

        Args:
            n: number of elements in the output.

        Returns:
            0 when n is 0 or less, else the larger of `minimum` and floor(n * per_million / 1e6).
        """
        return max(int(self.minimum), int(math.floor(n * self.per_million / 1e6))) if n > 0 else 0

    def describe(self) -> str:
        """One line naming the per million rate, the minimum, the cap and the tile of this policy."""
        return (f"bounded exceedance: at most {self.per_million:g} per million elements (at least "
                f"{self.minimum}) up to {self.cap:g}x their bound, never on tile edges (every "
                f"{self.tile}), heads, tails or the diagonal")

    def as_dict(self) -> Dict[str, Any]:
        """The four fields as a dict: per_million, minimum, cap and tile."""
        return {"per_million": self.per_million, "minimum": self.minimum, "cap": self.cap,
                "tile": self.tile}


def _guarded(flat: torch.Tensor, shape: Tuple[int, ...], tile: int) -> torch.Tensor:
    """For flat element indices of a tensor of `shape`: True where an excused element may not sit
    (see Exceedance)."""
    flat = flat.to(torch.int64)
    n = 1
    for s in shape:
        n *= s

    def edge(i: torch.Tensor, size: int) -> torch.Tensor:
        r = i % tile
        g = (i == 0) | (i == size - 1) | (r == 0) | (r == tile - 1)
        if size % tile:
            g |= i >= size - size % tile
        return g

    hit = edge(flat, max(1, n))
    idx = []
    stride = n
    for s in shape:
        stride //= max(1, s)
        i = (flat // max(1, stride)) % max(1, s)
        idx.append(i)
        if s > 1:
            hit |= edge(i, s)
    if len(shape) >= 2 and shape[-1] > 1 and shape[-2] > 1:
        hit |= (idx[-1] - idx[-2]).abs() <= 1
    return hit


def lowest_precision(dtypes) -> torch.dtype:
    """The dtype with the largest unit roundoff among those in UNIT_ROUNDOFF.

    Args:
        dtypes: iterable of torch dtypes; ones missing from UNIT_ROUNDOFF are ignored.

    Returns:
        The dtype with the largest unit roundoff, or torch.float32 when none is in UNIT_ROUNDOFF.
    """
    fl = [d for d in dtypes if d in UNIT_ROUNDOFF]
    if not fl:
        return torch.float32
    return max(fl, key=lambda d: UNIT_ROUNDOFF[d])


# ----------------------------------------------------------------------------- error model

_EXACT = {
    # data movement, selection and sign changes: a correct kernel computes these exactly
    "aten.view", "aten._unsafe_view", "aten.reshape", "aten.permute", "aten.transpose", "aten.t",
    "aten.expand", "aten.squeeze", "aten.unsqueeze", "aten.slice", "aten.select", "aten.as_strided",
    "aten.clone", "aten.contiguous", "aten._to_copy", "aten.to", "aten.copy", "aten.copy_",
    "aten.cat", "aten.stack", "aten.split", "aten.split_with_sizes", "aten.chunk", "aten.unbind",
    "aten.index", "aten.index_select", "aten.gather", "aten.take", "aten.where", "aten.masked_fill",
    "aten.masked_fill_", "aten.neg", "aten.abs", "aten.relu", "aten.relu_", "aten.threshold",
    "aten.threshold_", "aten.maximum", "aten.minimum", "aten.max", "aten.min", "aten.amax",
    "aten.amin", "aten.clamp", "aten.clamp_", "aten.clamp_min", "aten.clamp_max", "aten.sort",
    "aten.topk", "aten.flip", "aten.roll", "aten.repeat", "aten.constant_pad_nd", "aten.zeros",
    "aten.zeros_like", "aten.ones", "aten.ones_like", "aten.full", "aten.full_like",
    "aten.empty", "aten.empty_like", "aten.fill", "aten.fill_", "aten.zero_", "aten.new_zeros",
    "aten.new_empty", "aten.new_full", "aten.new_ones", "aten.scalar_tensor", "aten.lift_fresh",
    "aten.detach", "aten.alias", "aten.unfold", "aten.max_pool2d_with_indices", "aten.tril",
    "aten.triu", "aten.sign", "aten.floor", "aten.ceil", "aten.round", "aten.trunc",
    "aten.hardtanh", "aten.hardtanh_", "aten.index_put", "aten.index_put_", "aten.scatter",
    "aten.diagonal", "aten.narrow", "aten.movedim", "aten.flatten", "aten.unflatten",
    "aten.view_as_real", "aten.arange", "aten.eye", "aten.cummax", "aten.cummin",
}
# Correctly rounded arithmetic: one rounding of the result.
_ARITH = {"aten.add", "aten.add_", "aten.sub", "aten.sub_", "aten.rsub", "aten.mul", "aten.mul_",
          "aten.div", "aten.div_", "aten.reciprocal", "aten.square", "aten.lerp", "aten.addcmul",
          "aten.addcdiv", "aten.sqrt", "aten.leaky_relu", "aten.hardsigmoid", "aten.hardswish",
          "aten.true_divide", "aten.fmod", "aten.remainder", "aten._native_batch_norm_legit_no_training",
          "aten.native_batch_norm", "aten.batch_norm", "aten.dropout", "aten.native_dropout"}
_CORRECTLY_ROUNDED = {"aten.add", "aten.add_", "aten.sub", "aten.sub_", "aten.rsub", "aten.mul",
                      "aten.mul_", "aten.div", "aten.div_", "aten.true_divide", "aten.sqrt",
                      "aten.square"}
TRANSCENDENTAL_ULPS = 4.0  # fast GPU exp, log, tanh, erf and rsqrt are a few ulps off

_MATMUL = {"aten.mm", "aten.bmm", "aten.addmm", "aten.baddbmm", "aten.addbmm", "aten.matmul",
           "aten.dot", "aten.mv", "aten.addmv", "aten.linear"}
_CONV = {"aten.convolution", "aten._convolution", "aten.conv2d", "aten.conv1d", "aten.conv3d"}
_SUM = {"aten.sum", "aten.mean", "aten.nansum", "aten.cumsum", "aten.logsumexp"}
# A running product: element i of the scan is i multiplies of the prefix (_cumprod_sigma).
_CUMPROD = {"aten.cumprod"}
_SOFTMAX = {"aten._softmax", "aten._log_softmax", "aten.softmax", "aten.log_softmax",
            "aten._safe_softmax"}
_NORM = {"aten.native_layer_norm", "aten.native_group_norm", "aten._fused_rms_norm"}
# Batch norm (also instance norm, which runs it on an (1, N C, ...) view): batch statistics in
# training mode, an affine map of the running statistics otherwise.
_BATCH_NORM = {"aten.native_batch_norm", "aten._native_batch_norm_legit",
               "aten._native_batch_norm_legit_functional", "aten.cudnn_batch_norm",
               "aten.miopen_batch_norm", "aten._native_batch_norm_legit_no_training"}
_VAR = {"aten.var", "aten.std", "aten.var_mean", "aten.std_mean", "aten.norm",
        "aten.linalg_vector_norm"}

# The error model memo (derive(memo=True)): the sigma of an op call from the first run, reused by
# the others. Only contractions and reductions are kept (their sigma costs several times the op:
# chunked partial sums, |x| |w| products); an elementwise sigma is a multiple of |out|, as cheap to
# recompute as to read back. The kept tensors are capped at TRUESTAR_VERIFY_MEMO_MB (default 1024)
# per derivation; calls past the cap recompute their sigma in every run from that run's own
# inputs, the rule derive(memo=False) applies to every call (docs/VERIFY_COST.md). Before the cap
# the memo of a resnet18 training step at batch 32 held about 20 GB (one tensor per op call).
_MEMO_PACKETS = _MATMUL | _CONV | _SUM | _CUMPROD | _NORM | _BATCH_NORM | _VAR | _SOFTMAX
MEMO_MB = 1024
_RECOMPUTE = object()


# ----------------------------------------------------------------------------- memory guard

RESERVE_MB = 1024  # TRUESTAR_VERIFY_RESERVE_MB: host memory the derivation leaves free
GUARD_MIN_BYTES = 1 << 22  # op results of at least this size trigger a guard check
GUARD_INTERVAL = 0.005     # seconds between two guard checks (each reads the host memory)


class VerifyMemoryError(MemoryError):
    """[TS1650] The float64 derivation (derive, the end to end bound of a compiled program) would
    not fit in memory: its estimate or its growth passed the host memory left free
    (TRUESTAR_VERIFY_RESERVE_MB), the budget TRUESTAR_VERIFY_MEM_MB, or an allocation failed. It
    stops with this error before the allocator or the operating system takes the process down.
    `needed` and `available` are in bytes (0 when unknown)."""

    code = "TS1650"

    def __init__(self, message: str, needed: int = 0, available: int = 0):
        super().__init__(f"[TS1650] {message}")
        self.needed, self.available = int(needed), int(available)


def _env_mb(name: str, default: Optional[float]) -> Optional[int]:
    import os
    v = os.environ.get(name)
    if v is None or not v.strip():
        return None if default is None else int(default * 2 ** 20)
    try:
        return int(max(0.0, float(v)) * 2 ** 20)
    except ValueError:
        return None if default is None else int(default * 2 ** 20)


_GUARD: Dict[str, Any] = {"depth": 0}


CGROUP_ROOT = "/sys/fs/cgroup"
CGROUP_SELF = "/proc/self/cgroup"
CGROUP_V1_UNLIMITED = 1 << 60   # cgroup v1 writes "no limit" as a page rounded LONG_MAX


def _cgroup_left() -> Optional[int]:
    """Bytes this process may still allocate under its Linux cgroup memory limits, or None without a
    limit. cgroup v2 (the "0::" line of /proc/self/cgroup): memory.max less memory.current, for its
    own cgroup and every parent that sets one. cgroup v1 (a line whose controllers include
    "memory"), when no v2 limit is found: memory.limit_in_bytes less memory.usage_in_bytes under
    CGROUP_ROOT/memory, again for the cgroup and its parents. The smallest of them is what is left.
    A job under a hard cap (systemd-run -p MemoryMax, a container) is killed by the kernel at the
    cap while the host still reports plenty available, so the guards read the cap too (2026-11-30:
    the 94M Llama first call under an 8 GB cap was killed instead of refused with TS1650)."""
    try:
        with open(CGROUP_SELF) as f:
            lines = [ln.rstrip("\n") for ln in f]
    except OSError:
        return None
    v2 = v1 = None
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            v2 = parts[2].strip()
        elif "memory" in parts[1].split(","):
            v1 = parts[2].strip()
    left = None
    if v2 is not None:
        left = _cgroup_walk(CGROUP_ROOT, v2, "memory.max", "memory.current")
    if left is None and v1 is not None:
        import os
        left = _cgroup_walk(os.path.join(CGROUP_ROOT, "memory"), v1, "memory.limit_in_bytes",
                            "memory.usage_in_bytes")
    return left


def _cgroup_walk(root: str, rel: str, cap_file: str, use_file: str) -> Optional[int]:
    """The smallest (cap less use plus reclaimable page cache) over the cgroup ``rel`` under ``root``
    and its parents that set a cap ("max" or a v1 value of CGROUP_V1_UNLIMITED or more is no cap),
    None when none does. The use counts the group's page cache, and the kernel drops its inactive
    file pages before it kills anything under the cap, so they are room, as MemAvailable counts
    them for the whole host (2026-12-01, found by a development branch: pytest workers sharing one 8 GB
    scope were refused with TS1650 at 0.16 GB 'left' after reading files)."""
    import os
    left = None
    path = rel
    while True:
        d = os.path.join(root, path.lstrip("/"))
        try:
            with open(os.path.join(d, cap_file)) as f:
                cap = f.read().strip()
            if cap != "max" and int(cap) < CGROUP_V1_UNLIMITED:
                with open(os.path.join(d, use_file)) as f:
                    cur = int(f.read().strip())
                v = max(0, int(cap) - cur + _cgroup_inactive_file(d))
                left = v if left is None else min(left, v)
        except (OSError, ValueError):
            pass
        if path in ("", "/"):
            break
        path = os.path.dirname(path.rstrip("/")) or "/"
    return left


def _cgroup_inactive_file(d: str) -> int:
    """Inactive file page bytes of the cgroup at ``d`` from its memory.stat: cgroup v2's
    inactive_file, or v1's total_inactive_file (its subtree, as usage_in_bytes is) and else
    inactive_file. 0 when the file or the field is missing or unreadable."""
    import os
    found: Dict[str, int] = {}
    try:
        with open(os.path.join(d, "memory.stat")) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[0] in ("inactive_file", "total_inactive_file"):
                    found[parts[0]] = max(0, int(parts[1]))
    except (OSError, ValueError):
        return 0
    return found.get("total_inactive_file", found.get("inactive_file", 0))


def _host_available() -> Optional[int]:
    """Bytes of host memory available: the smaller of what the system reports (_system_available)
    and what the process's cgroup memory limit leaves (_cgroup_left)."""
    sys_avail = _system_available()
    left = _cgroup_left()
    if left is None:
        return sys_avail
    return left if sys_avail is None else min(sys_avail, left)


def _system_available() -> Optional[int]:
    """Bytes of host memory available. psutil when installed, else the system's own query
    (Windows GlobalMemoryStatusEx, Linux /proc/meminfo): without one the TS1650 host guards were
    silently off (a G14 environment without psutil, 2026-11-28). None only when no query works."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        pass
    import sys
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes as w

            class Status(ctypes.Structure):
                _fields_ = [("length", w.DWORD), ("load", w.DWORD)] + [
                    (n, ctypes.c_uint64) for n in ("phys", "phys_free", "commit", "commit_free", "virt",
                                                   "virt_free", "ext")]
            st = Status()
            st.length = ctypes.sizeof(st)
            if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.phys_free)
            return None
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:  # noqa: BLE001
        return None
    return None


def _rss() -> Optional[int]:
    """This process's resident set in bytes: psutil, else the system's own query (as above)."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001
        pass
    import sys
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes as w

            class Counters(ctypes.Structure):
                _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("sizes", ctypes.c_size_t * 8)]
            c = Counters()
            c.cb = ctypes.sizeof(c)
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = w.HANDLE
            k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
            if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return int(c.sizes[1])      # WorkingSetSize
            return None
        import os
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:  # noqa: BLE001
        return None


@contextlib.contextmanager
def _memory_guard():
    """While derive runs: _guard_memory checks the host memory left (TRUESTAR_VERIFY_RESERVE_MB,
    default 1024) and the process growth since the start (TRUESTAR_VERIFY_MEM_MB, default no
    limit), and an allocation failure of the CPU allocator becomes VerifyMemoryError. Nested
    derivations share the outermost guard."""
    outer = _GUARD["depth"] == 0
    if outer:
        _GUARD.update(reserve=_env_mb("TRUESTAR_VERIFY_RESERVE_MB", RESERVE_MB),
                      budget=_env_mb("TRUESTAR_VERIFY_MEM_MB", None), start=_rss() or 0)
    _GUARD["depth"] += 1
    try:
        yield
    except VerifyMemoryError:
        raise
    except torch.cuda.OutOfMemoryError:
        raise                      # the device is full: callers fall back to the CPU
    except (MemoryError, RuntimeError) as e:
        if isinstance(e, MemoryError) or _alloc_failure(e):
            avail = _host_available() or 0
            raise VerifyMemoryError(
                f"float64 verification ran out of host memory: {str(e).splitlines()[0][:200]} "
                f"({avail / 2 ** 30:.1f} GB available). {_MEMORY_HELP}", 0, avail) from e
        raise
    finally:
        _GUARD["depth"] -= 1


_MEMORY_HELP = ("Run the first call on a machine with more memory, or on a CUDA device "
                "(TRUESTAR_VERIFY_DEVICE=gpu), lower TRUESTAR_VERIFY_MEMO_MB or "
                "TRUESTAR_VERIFY_BLOCK_MB, or set TRUESTAR_VERIFY=0 to skip verification "
                "(docs/VERIFY_COST.md).")


def _alloc_failure(e: BaseException) -> bool:
    s = str(e).lower()
    return ("not enough memory" in s or "can't allocate memory" in s or "cannot allocate memory" in s
            or "defaultcpuallocator" in s or "out of memory" in s and "cuda" not in s)


def _guard_memory(extra: int = 0) -> None:
    """Raise VerifyMemoryError when the host has less than the reserve left (after `extra` more
    bytes), or the process grew past TRUESTAR_VERIFY_MEM_MB since derive started. A no op outside
    derive."""
    if not _GUARD["depth"]:
        return
    now = time.perf_counter()
    if not extra and now - _GUARD.get("last", 0.0) < GUARD_INTERVAL:
        return
    _GUARD["last"] = now
    reserve, budget = _GUARD.get("reserve") or 0, _GUARD.get("budget")
    avail = _host_available()
    if avail is not None and reserve and avail - extra < reserve:
        raise VerifyMemoryError(
            f"float64 verification stopped before the host runs out of memory: "
            f"{avail / 2 ** 30:.2f} GB available{f', {extra / 2 ** 30:.2f} GB more needed' if extra else ''}, "
            f"reserve {reserve / 2 ** 30:.2f} GB (TRUESTAR_VERIFY_RESERVE_MB). {_MEMORY_HELP}",
            extra, avail)
    if budget:
        rss = _rss()
        if rss is not None and rss + extra - _GUARD.get("start", 0) > budget:
            raise VerifyMemoryError(
                f"float64 verification passed its memory budget: the process grew "
                f"{(rss + extra - _GUARD.get('start', 0)) / 2 ** 30:.2f} GB, budget "
                f"{budget / 2 ** 30:.2f} GB (TRUESTAR_VERIFY_MEM_MB). {_MEMORY_HELP}",
                rss + extra - _GUARD.get("start", 0), budget)


def _nbytes64(obj) -> int:
    return sum(t.numel() * 8 for t in flatten_tensors(obj) if isinstance(t, torch.Tensor))


def _input_copy_bytes(fn, args, kwargs, device) -> int:
    """Bytes of the float64 copy of the inputs a CPU derivation makes per run: none when fn widens
    each input itself at its first reader (``fn.lazy_inputs``, the reference interpreter: derive
    hands it the caller's tensors, which the host already holds), else every input in float64."""
    if getattr(fn, "lazy_inputs", False) and torch.device(device).type == "cpu":
        return 0
    return _nbytes64((args, kwargs))


def _preflight(args, kwargs, likes, device, fn=None) -> None:
    """The derivation holds at least four float64 copies of the outputs (reference, rounded run,
    the sum of squares that becomes sigma, the run in flight) and one of the inputs on top of what
    the program itself needs: refuse at once when the host cannot hold that (CPU derivations).
    The inputs are not counted when fn widens them itself (_input_copy_bytes)."""
    if torch.device(device).type != "cpu" or not likes:
        return
    need = 4 * _nbytes64(likes) + _input_copy_bytes(fn, args, kwargs, device) + block_budget_bytes()
    _guard_memory(need)


def _guarded_run_mode():
    """A dispatch mode for the plain float64 runs of derive that checks memory after each large
    op result (the error model mode checks on its own)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class GuardMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.numel() * out.element_size() >= GUARD_MIN_BYTES:
                _guard_memory()
            return out
    return GuardMode()


def memo_budget_bytes(device=None) -> int:
    """TRUESTAR_VERIFY_MEMO_MB (default 1024); on a CUDA device also at most a quarter of its free
    memory, so the memo never pushes the derivation off a shared GPU. Not sized from the host's
    free memory (2026-11-30): a sigma past the budget is recomputed from that run's own inputs,
    within 1e-3 but not bitwise the same (tests/test_verifycost.py), so a memory sized memo would
    make a bound depend on what else the host was running."""
    import os
    try:
        b = int(float(os.environ.get("TRUESTAR_VERIFY_MEMO_MB", MEMO_MB)) * 2 ** 20)
    except ValueError:
        b = MEMO_MB * 2 ** 20
    if device is not None and torch.device(device).type == "cuda":
        try:
            b = min(b, torch.cuda.mem_get_info(torch.device(device))[0] // 4)
        except Exception:  # noqa: BLE001
            pass
    return max(0, b)


class _Memo(list):
    """The error model memo with its byte count (see _MEMO_PACKETS). `clean_used` counts the
    bytes of the clean pass sigmas (_CLEAN_SIGMA), which are kept past the budget."""

    def __init__(self, budget: int):
        super().__init__()
        self.budget, self.used, self.recomputed, self.clean_used = budget, 0, 0, 0


def _memo_keep(memo, func, val):
    """What the memo keeps for this call's sigma: the tensor, or _RECOMPUTE.

    A sum's or norm's sigma (_CLEAN_SIGMA) is always kept, whatever the budget, also under
    derive(memo=False): it comes from the clean pass, whose tier tests see the exact terms, and no
    later run can recompute it (their terms carry the model's noise; a constant no longer looks
    constant, held out KB level 2 task 65)."""
    if val is None or not isinstance(val, torch.Tensor):
        return val
    packet = str(func.overloadpacket)
    if packet in _CLEAN_SIGMA:
        memo.clean_used = getattr(memo, "clean_used", 0) + val.numel() * val.element_size()
        return val
    if packet not in _MEMO_PACKETS:
        return _RECOMPUTE
    size = val.numel() * val.element_size()
    budget = getattr(memo, "budget", None)
    if budget is not None and memo.used + size > budget:
        memo.recomputed += 1
        return _RECOMPUTE
    if budget is not None:
        memo.used += size
    return val


def _reduced_count(x: torch.Tensor, dims, keepdim_unused=None) -> int:
    if dims is None or (isinstance(dims, (list, tuple)) and len(dims) == 0):
        return max(1, x.numel())
    if isinstance(dims, int):
        dims = [dims]
    n = 1
    for d in dims:
        n *= x.shape[d] if x.dim() else 1
    return max(1, n)


def _tf32_sq(t: torch.Tensor) -> torch.Tensor:
    return t * t


CHUNK = 32  # partial sums are checkpointed every CHUNK terms of a reduction
# Standard deviation of one round to nearest step of a running sum, over u_acc |s|: the discarded
# part is uniform over the ulp, |d| <= u_acc |s|, so its variance is at most u_acc^2 s^2 / 3. This is
# the step model the kernel check's sum bound uses (kernel/verify.py sum_bound: "variance at most
# u^2 / 3"); the probabilistic tiers below share it where the accumulator rounds to nearest.
NEAREST_STEP = 1.0 / math.sqrt(3.0)


def _independent(n_nz: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor,
                 smax: torch.Tensor, u_acc: float) -> torch.Tensor:
    """The cheap test of the probabilistic tier's assumption, per output element: the rounding
    errors of a running sum are independent with mean zero only when the added terms vary below
    one ulp of the running sum, so that each step's discarded bits are spread over the ulp. Here:
    at least two nonzero terms whose standard deviation (from the count n_nz, the sum s1 and the
    sum of squares s2 of the nonzero terms) is at least one ulp, 2 u_acc, of the largest running
    sum smax. Repeated values (a constant, a masked constant, a one hot row) fail it."""
    n = n_nz.clamp_min(1.0)
    mean = s1 / n
    var = (s2 / n - mean * mean).clamp_min(0.0)
    return (n_nz >= 2) & (torch.sqrt(var) >= 2.0 * u_acc * smax)


def _partial_sum_sigma(x: torch.Tensor, y: torch.Tensor, u_acc: float,
                       want_sq: bool = False, nearest: bool = False):
    """Accumulation error of sum_k x[..., k] y[..., k, :], in two tiers.

    Rigorous (running error analysis, Wilkinson; Higham, Accuracy and Stability, sec. 3.3):
    rounding the running sum s_k at each of the K steps adds at most u_acc |s_k|, so the error is
    at most u_acc sum_k |s_k|, whatever the order of a sequential or tiled sum and with no
    assumption on the data. The running sum is evaluated every CHUNK terms (s_b), and inside a
    chunk |s_k| is at most |s_b| plus that chunk's absolute sum (a_b), so
    R = u_acc sum_b CHUNK (|s_b| + a_b) bounds it.

    Probabilistic (Higham and Mary 2019): when the step errors are independent with mean zero,
    the error has standard deviation about u_acc sqrt(sum_k s_k^2), bounded the same way by
    u_acc sqrt(CHUNK sum_b (|s_b| + a_b)^2): about sqrt(K) times tighter than R on random data.
    `nearest` (the accumulator rounds to nearest: IEEE float32 or float64 FMA, no TF32, no 16 bit
    tensor core products, which truncate): each step's deviation is NEAREST_STEP u_acc |s_k|, the
    shared step model of the kernel check's sum bound, so the probabilistic tier is NEAREST_STEP
    times the one above. Truncating accumulators keep the step u_acc (their error is not mean zero).

    The probabilistic tier is used where `_independent` says its assumption holds; elsewhere R
    (a constant tensor, where every step rounds the same way, needs it: held out sums, means and
    cumsums of a constant failed the probabilistic bound by 1.2x to 6x).

    Memory: every quantity of an output element depends only on its row of x and its column of y,
    so the output is computed in tiles (rows of x, columns of y) whose float64 working set stays
    within block_budget_bytes() (TRUESTAR_VERIFY_BLOCK_MB); the same numbers as one tile up to
    float64 rounding. `want_sq`: also return sum_k (x_k y_k)^2 (the TF32 and split K terms of
    _matmul_sigma), which the tier test computes anyway."""
    m, k, n = x.shape[-2], x.shape[-1], y.shape[-1]
    batch = torch.broadcast_shapes(x.shape[:-2], y.shape[:-2])
    nbatch = max(1, math.prod(batch))
    elems = max(1, block_budget_bytes() // (8 * _TILE_ARRAYS))
    # operand copies of a tile (|x|, x != 0, x * x over the whole K) stay within the budget too
    ops = max(1, block_budget_bytes() // (8 * 4))
    xb_n, yb_n = max(1, math.prod(x.shape[:-2])), max(1, math.prod(y.shape[:-2]))
    tn = max(1, min(n, ops // max(1, yb_n * k), elems // nbatch))
    tm = max(1, min(m, ops // max(1, xb_n * k), elems // max(1, nbatch * tn)))
    if tm >= m and tn >= n:
        return _partial_sum_tile(x, y, u_acc, want_sq, nearest)
    sig = torch.empty(batch + (m, n), dtype=x.dtype, device=x.device)
    sq = torch.empty_like(sig) if want_sq else None
    for m0 in range(0, m, tm):
        for n0 in range(0, n, tn):
            r = _partial_sum_tile(x[..., m0:m0 + tm, :], y[..., :, n0:n0 + tn], u_acc, want_sq, nearest)
            if want_sq:
                sig[..., m0:m0 + tm, n0:n0 + tn] = r[0]
                sq[..., m0:m0 + tm, n0:n0 + tn] = r[1]
            else:
                sig[..., m0:m0 + tm, n0:n0 + tn] = r
            del r
            _guard_memory()
    return (sig, sq) if want_sq else sig


SIGMA_BLOCK_ELEMENTS = 1 << 24   # chunk partial products held at once by _partial_sum_sigma_blocked
BLOCK_MB = 256       # TRUESTAR_VERIFY_BLOCK_MB: float64 working set of one sigma block
_TILE_ARRAYS = 10    # output sized float64 arrays a tile holds at once (running sums, bounds, buffers)


def block_budget_bytes() -> int:
    """TRUESTAR_VERIFY_BLOCK_MB (default 256, at least 1): the float64 working set one sigma block
    (a tile of a contraction's output, a row block of a sum) may hold."""
    import os
    try:
        b = float(os.environ.get("TRUESTAR_VERIFY_BLOCK_MB", BLOCK_MB))
    except ValueError:
        b = BLOCK_MB
    return int(max(1.0, b) * 2 ** 20)


def _partial_sum_tile(x: torch.Tensor, y: torch.Tensor, u_acc: float, want_sq: bool, nearest: bool = False):
    """_partial_sum_sigma on one output tile: the chunks one by one with the running sum and both
    bounds updated in place (no output sized temporary per chunk), or, when the tile is small, a
    block of chunks at once (_partial_sum_sigma_blocked)."""
    k = x.shape[-1]
    if k == 0:   # an empty sum is exactly 0
        z = torch.zeros(torch.broadcast_shapes(x.shape[:-2], y.shape[:-2]) + (x.shape[-2], y.shape[-1]),
                        dtype=x.dtype, device=x.device)
        return (z, z.clone()) if want_sq else z
    per = max(1, math.prod(torch.broadcast_shapes(x.shape[:-2], y.shape[:-2]))) * x.shape[-2] * y.shape[-1]
    cap = min(SIGMA_BLOCK_ELEMENTS, max(1, block_budget_bytes() // (8 * _TILE_ARRAYS)))
    if k > CHUNK and cap // per >= 2:
        s, acc, lin, smax, ex = _partial_sum_sigma_blocked(x, y, cap)
    else:
        s = acc = lin = smax = p = a = t = ex = None
        fused = _fused_ok(x, y)
        css = _fused().css_pass if fused else _chunk_square_sum
        for k0 in range(0, k, CHUNK):
            xb, yb = x[..., k0:k0 + CHUNK], y[..., k0:k0 + CHUNK, :]
            w = float(xb.shape[-1])
            qb = torch.matmul(xb * xb, yb * yb)
            if s is None:
                s = torch.matmul(xb, yb)
                p, a, t = torch.empty_like(s), torch.empty_like(s), torch.empty_like(s)
                acc, lin = torch.zeros_like(s), torch.zeros_like(s)
                ex = css(w, torch.zeros_like(s), s, qb)
            else:
                torch.matmul(xb, yb, out=p)
                ex.add_(css(w, s, p, qb))
                s.add_(p)
            del qb
            torch.matmul(xb.abs(), yb.abs(), out=a)
            torch.abs(s, out=t)
            smax = t.clone() if smax is None else torch.maximum(smax, t, out=smax)
            a.add_(t)                                    # |s_b| + a_b
            lin.add_(a, alpha=w)
            acc.addcmul_(a, a, value=w)
        del p, a, t
    nz = torch.matmul((x != 0).to(x.dtype), (y != 0).to(y.dtype))
    sq = torch.matmul(x * x, y * y)
    ok = _independent(nz, s, sq, smax, u_acc)
    prob = torch.minimum(acc, ex).sqrt_().mul_(u_acc * (NEAREST_STEP if nearest else 1.0))
    del nz, s, smax, ex
    sig = torch.where(ok, prob, lin.mul_(u_acc))
    return (sig, sq) if want_sq else sig


def _fused():
    from . import tolerance_fused
    return tolerance_fused


def _fused_ok(*ts: torch.Tensor) -> bool:
    """The numba passes of tolerance_fused apply (float64 CPU operands, numba present, its bit check
    passed once in this process); TRUESTAR_VERIFY_FUSED=0 keeps the torch expressions."""
    import os
    if os.environ.get("TRUESTAR_VERIFY_FUSED", "1") == "0":
        return False
    return _fused().usable(*ts)


def _chunk_square_sum(w, s0: torch.Tensor, c: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Expected sum_j (s0 + P_j)^2 over the w steps of one chunk, P_j the partial sums of its terms taken in
    random order (terms with sum c and sum of squares q): w s0^2 + s0 c (w + 1) + w c^2 / 3 + max(w q / 2 - c^2 / 2,
    0) (E P_j = j c / w; E sum_j P_j^2 is the exchangeable running sum model of the kernel check's sum bound,
    kernel/verify.py sum_bound). The running sum s0 entering the chunk is the true one (checkpointed every CHUNK
    terms), so an order that grows and then cancels keeps its large partial sums; only the order inside a chunk
    is modelled. The older chunk term w (|s_b| + a_b)^2 replaces every partial sum by the chunk's absolute sum:
    about 4x this at K = 64, so a float32 row 10x the rounding passed (credibility_0.3 GAP)."""
    cc = c * c
    return (w * s0 * s0 + s0 * c * (w + 1) + w * cc / 3.0 + (w * q / 2.0 - cc / 2.0).clamp_min(0.0)).clamp_min(0.0)


def _partial_sum_sigma_blocked(x: torch.Tensor, y: torch.Tensor, cap: int = 0):
    """The chunk loop of _partial_sum_tile with a block of chunks evaluated together: the chunk
    products of a block are one batched matmul and the running sums one cumsum (the sequential sum
    of the loop: the block starts from the previous block's last running sum), instead of a Python
    loop of small matmuls (651 such calls took half of a resnet18 step's derivation on the CPU).
    At most `cap` chunk products are held at once. Returns (s, acc, lin, smax, ex): the final running
    sum, sum_b w_b m_b^2, sum_b w_b m_b and max_b |s_b| (m_b = |s_b| + a_b), and ex = sum_b of _chunk_square_sum."""
    k = x.shape[-1]
    nb = -(-k // CHUNK)
    pad = nb * CHUNK - k
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
        y = torch.nn.functional.pad(y.transpose(-1, -2), (0, pad)).transpose(-1, -2)
    X = x.reshape(*x.shape[:-1], nb, CHUNK).movedim(-2, -3)          # (..., nb, M, CHUNK)
    Y = y.reshape(*y.shape[:-2], nb, CHUNK, y.shape[-1])             # (..., nb, CHUNK, N)
    lens = torch.full((nb,), float(CHUNK), dtype=x.dtype, device=x.device)
    if pad:
        lens[-1] = CHUNK - pad
    out_shape = torch.broadcast_shapes(X.shape[:-3], Y.shape[:-3]) + (X.shape[-2], Y.shape[-1])
    per = max(1, math.prod(out_shape))
    step = max(1, (cap or SIGMA_BLOCK_ELEMENTS) // per)
    s = acc = lin = smax = ex = None
    fused = _fused_ok(x, y)
    for b0 in range(0, nb, step):
        xb, yb = X[..., b0:b0 + step, :, :], Y[..., b0:b0 + step, :, :]
        p = xb @ yb                                                  # (..., nbb, M, N)
        a = xb.abs() @ yb.abs()
        qb = (xb * xb) @ (yb * yb)
        if fused:
            # the elementwise passes below in one numba pass, the same bits (truestar/tolerance_fused.py);
            # the reductions over the chunk axis stay torch's, on tensors of the same shape and layout
            w = lens[b0:b0 + step].reshape(-1, 1, 1)
            s, ra, e1, e2, e3 = _fused().blocked_pass(p, a, qb, w, s)
            del p, a, qb
            acc_b, lin_b, smax_b, ex_b = e1.sum(-3), e2.sum(-3), ra.amax(-3), e3.sum(-3)
            del ra, e1, e2, e3
            acc = acc_b if acc is None else acc + acc_b
            ex = ex_b if ex is None else ex + ex_b
            lin = lin_b if lin is None else lin + lin_b
            smax = smax_b if smax is None else torch.maximum(smax, smax_b)
            continue
        p_chunks = p
        if s is not None:
            p = torch.cat([s.unsqueeze(-3), p], -3)
        run = torch.cumsum(p, -3)
        if s is not None:
            run = run[..., 1:, :, :]
        m = run.abs() + a
        w = lens[b0:b0 + step].reshape(-1, 1, 1)
        acc_b, lin_b = (m.pow(2) * w).sum(-3), (m * w).sum(-3)
        smax_b = run.abs().amax(-3)
        ex_b = _chunk_square_sum(w, run - p_chunks, p_chunks, qb).sum(-3)
        del qb, p_chunks
        s = run[..., -1, :, :].clone()
        acc = acc_b if acc is None else acc + acc_b
        ex = ex_b if ex is None else ex + ex_b
        lin = lin_b if lin is None else lin + lin_b
        smax = smax_b if smax is None else torch.maximum(smax, smax_b)
        del p, a, run, m
    return s, acc, lin, smax, ex


DUP_MAX = 0.5  # the probabilistic tier needs at most this share of nonzero terms to repeat a value


def _repeat_share(t: torch.Tensor) -> torch.Tensor:
    """Per row of t [..., K]: the share of nonzero terms equal to another term of the row. A value
    added again and again (a conv of a constant gives each channel one value) rounds the same way
    each time, so those steps' errors are correlated, not independent."""
    if t.shape[-1] < 2:
        return torch.zeros(t.shape[:-1], dtype=t.dtype, device=t.device)
    v = torch.sort(t, -1).values
    same = (v[..., 1:] == v[..., :-1]) & (v[..., 1:] != 0)
    nz = (t != 0).sum(-1).clamp_min(1)
    return same.sum(-1).to(t.dtype) / nz.to(t.dtype)


def _running_sigma(t: torch.Tensor, u_acc: float, nearest: bool = True) -> torch.Tensor:
    """Accumulation error of sum_k t[..., k], per row, for terms given one by one (sums, means and
    the statistics of a norm), in two tiers. With the terms at hand the running sums s_k are one
    cumsum, so no chunk checkpoints are needed (unlike _partial_sum_sigma's matmul).

    Rigorous: R = u_acc sum_k |s_k|, the running error bound of a sequential sum in this order
    (Wilkinson; proved as T5 in proofs/lean-analysis/TruestarAnalysis/RunningBound.lean, to first
    order: the exact factor is (1 + u_acc)^(K - 1)).

    Probabilistic, used where its assumption holds: P + B, with P = NEAREST_STEP u_acc sqrt(sum_k s_k^2)
    (Higham and Mary 2019; the round to nearest step deviation of the kernel check's sum model; `nearest`
    False keeps u_acc) and B the sum of |t_k| over the terms below one ulp, 2 u_acc
    (|s_k| + |t_k|), of the running sum. Round to nearest drops such a term or rounds it up by
    less than itself, with a sign the term sets, not at random (a sum of squares loses its small
    squares: held out layer and group norms of 0.5 to 4 million terms were 6x to 45x over P
    alone); a step's error is never above |t_k| (the old sum is a candidate), so B bounds that
    part with no assumption. The test: `_independent`, and at most DUP_MAX of the nonzero terms
    repeat a value (a repeated value rounds alike at every step). Never above R.

    Rows are independent: a tensor of many rows goes through in row blocks within
    block_budget_bytes() (the sort of _repeat_share and the cumsum hold several copies)."""
    k = t.shape[-1] if t.dim() else 1
    rows = t.numel() // max(1, k)
    tr = max(1, block_budget_bytes() // (8 * 12 * max(1, k)))
    if t.dim() >= 2 and rows > tr:
        flat = t.reshape(rows, k)
        out = torch.empty(rows, dtype=t.dtype, device=t.device)
        for r0 in range(0, rows, tr):
            out[r0:r0 + tr] = _running_sigma_rows(flat[r0:r0 + tr], u_acc, nearest)
            _guard_memory()
        return out.reshape(t.shape[:-1])
    return _running_sigma_rows(t, u_acc, nearest)


def _running_sigma_rows(t: torch.Tensor, u_acc: float, nearest: bool = True) -> torch.Tensor:
    s = torch.cumsum(t, -1)
    sa = s.abs()
    rig = u_acc * sa.sum(-1)
    prob = (u_acc * (NEAREST_STEP if nearest else 1.0)) * torch.sqrt((s * s).sum(-1))
    ta = t.abs()
    small = (ta * (ta < 2.0 * u_acc * (sa + ta))).sum(-1)
    nz = (t != 0).sum(-1).to(t.dtype)
    ok = _independent(nz, s[..., -1], (t * t).sum(-1), sa.amax(-1), u_acc)
    ok = ok & (_repeat_share(t) <= DUP_MAX)
    return torch.where(ok, torch.minimum(prob + small, rig), rig)


def _matmul_sigma(func, packet: str, args, kwargs, out: torch.Tensor, pol: Policy,
                  tf32: bool) -> torch.Tensor:
    """Accumulation error (see _partial_sum_sigma), TF32 operand rounding when the policy allows
    it (u_tf32 sqrt(sum_k (x_k y_k)^2)) and the rounding of an added bias term."""
    a = list(args)
    alpha, extra = 1.0, None
    if packet in ("aten.mm", "aten.bmm", "aten.matmul", "aten.dot", "aten.mv"):
        x, y = a[0], a[1]
    else:  # addmm(c, a, b, beta, alpha) and friends
        c, x, y = a[0], a[1], a[2]
        beta = kwargs.get("beta", a[3] if len(a) > 3 else 1)
        alpha = kwargs.get("alpha", a[4] if len(a) > 4 else 1)
        extra = abs(beta) * c.abs()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    yy = y.unsqueeze(-1) if y.dim() == 1 else y
    want = bool(tf32 or pol.reduced_precision_reduction)
    # Round to nearest accumulation: IEEE float32 / float64 FMA. TF32 and 16 bit operands run on tensor
    # cores, which add their products by truncation, so they keep the u_acc step.
    nearest = not want and pol.dtype in (torch.float32, torch.float64)
    sig = _partial_sum_sigma(x, yy, pol.u_acc, want_sq=want, nearest=nearest)
    if want:
        sig, sq = sig
    if packet == "aten.addbmm":
        sig = torch.sqrt(sig.pow(2).sum(0))
    if want:
        sq = sq.sqrt_()
        if packet == "aten.addbmm":
            sq = torch.sqrt(sq.pow(2).sum(0))
        if tf32:
            sig = sig + TF32_U * sq
        if pol.reduced_precision_reduction:
            # cuBLAS split K (allowed by allow_fp16/bf16_reduced_precision_reduction) rounds each
            # partial sum to the working dtype; a partial over K/s terms is about
            # sqrt(sum_k (x_k y_k)^2 / s), and s of them are rounded and added: about
            # u sqrt(sum_k (x_k y_k)^2) in all, large next to an output that cancels to near 0.
            sig = sig + RPR_FACTOR * pol.u * sq
    sig = abs(alpha) * sig
    if sig.numel() == out.numel() and tuple(sig.shape) != tuple(out.shape):
        sig = sig.reshape(out.shape)
    if extra is not None:
        sig = sig + pol.u * extra
    return sig


def _conv_sigma(args, kwargs, out: torch.Tensor, pol: Policy, tf32: bool) -> torch.Tensor:
    x, w = args[0], args[1]
    b = args[2] if len(args) > 2 else None
    rest = list(args[3:])
    absout = torch.ops.aten.convolution(x.abs(), w.abs(), None if b is None else b.abs(), *rest)
    k = w[0].numel()
    sig = math.sqrt(k) * pol.u_acc * absout
    if tf32:
        sig = sig + TF32_U * torch.sqrt(torch.ops.aten.convolution(x * x, w * w, None, *rest))
    return sig


def _sum_sigma(func, packet: str, args, kwargs, out: torch.Tensor, pol: Policy) -> torch.Tensor:
    x = args[0]
    if packet == "aten.cumsum":
        dim = args[1] if len(args) > 1 else kwargs["dim"]
        sig = math.sqrt(x.shape[dim]) * pol.u_acc * torch.cumsum(x.abs(), dim)
        if x.dim() > 0 and x.shape[dim] > 1:
            # The two tiers of _running_sigma along the scan: the running bound at position i is
            # u_acc sum_{j <= i} |s_j|; the probabilistic one also charges, up to i, the terms
            # below one ulp of the running sum; the assumption test is per scanned row.
            run = torch.cumsum(x, dim)
            rabs = torch.cumsum(run.abs(), dim)
            small = torch.cumsum(x.abs() * (x.abs() < 2.0 * pol.u_acc * (run.abs() + x.abs())), dim)
            nz = (x != 0).to(x.dtype).sum(dim, keepdim=True)
            ok = _independent(nz, x.sum(dim, keepdim=True), (x * x).sum(dim, keepdim=True),
                              run.abs().amax(dim, keepdim=True), pol.u_acc)
            ok = ok & (_repeat_share(x.movedim(dim, -1)).unsqueeze(-1).movedim(-1, dim) <= DUP_MAX)
            sig = torch.where(ok, sig + small, pol.u_acc * rabs)
        return sig
    dims = args[1] if len(args) > 1 else kwargs.get("dim")
    if packet == "aten.logsumexp":
        k = _reduced_count(x, dims)
        return (TRANSCENDENTAL_ULPS * pol.u + math.sqrt(k) * pol.u_acc) * (out.abs() + 1.0)
    if packet in ("aten.sum", "aten.mean") and x.dim() > 0:
        # Running sums over the reduced dims (_running_sigma).
        if dims is None or (isinstance(dims, (list, tuple)) and len(dims) == 0):
            rd = list(range(x.dim()))
        else:
            rd = sorted({d % x.dim() for d in ([dims] if isinstance(dims, int) else dims)})
        keep = [d for d in range(x.dim()) if d not in rd]
        xt = x.permute(keep + rd).reshape([x.shape[d] for d in keep] + [-1])
        sig = _running_sigma(xt, pol.u_acc)
        if packet == "aten.mean":
            sig = sig / max(1, xt.shape[-1])
        return sig.reshape(out.shape) if sig.numel() == out.numel() else sig.reshape(-1)[0]
    try:
        absout = func(x.abs(), *args[1:], **kwargs)
    except Exception:
        absout = out.abs()
    k = _reduced_count(x, dims)
    return math.sqrt(k) * pol.u_acc * absout


def _cumprod_sigma(args, kwargs, out: torch.Tensor, pol: Policy) -> torch.Tensor:
    """Error of a running product p_i = x_0 x_1 ... x_i in the accumulation precision. Element i is
    i multiplies of the prefix, each rounded once: p_i (1 + d_1) ... (1 + d_i) with |d_j| <= u_acc,
    so to first order its relative error is the sum of i step errors. Two tiers, as for cumsum:

    * rigorous: u_acc i |p_i| (the first order of ((1 + u_acc)^i - 1) |p_i|);
    * probabilistic, where the steps round independently: NEAREST_STEP u_acc sqrt(i) |p_i| (each
      round to nearest step has variance at most u_acc^2 / 3). The test is the cumsum one: at most
      DUP_MAX of the row's nonzero factors repeat a value (a repeated factor rounds alike).

    Element 0 is the input itself: no multiply, no error here. Before this rule a cumprod was an
    op without a rule (4 ulp): a correct sequential float32 running product of 4096 factors in
    [0, 3) was over it by 2.4x in RMS (examples/verify/cumprod_sequential.py, edge03 times 3)."""
    x = args[0]
    if x.dim() == 0:
        return torch.zeros_like(out)
    dim = (args[1] if len(args) > 1 else kwargs["dim"]) % x.dim()
    n = x.shape[dim]
    shape = [1] * x.dim()
    shape[dim] = n
    i = torch.arange(n, dtype=out.dtype, device=out.device).reshape(shape)
    mag = out.abs()
    rig = pol.u_acc * i * mag
    if n < 2:
        return rig
    prob = (NEAREST_STEP * pol.u_acc) * i.sqrt() * mag
    ok = (_repeat_share(x.movedim(dim, -1)) <= DUP_MAX).unsqueeze(-1).movedim(-1, dim)
    return torch.where(ok, prob, rig)


def _stats_sigma(xr: torch.Tensor, eps: float, u_acc: float, rms: bool = False) -> torch.Tensor:
    """Error of the normalized value x_hat = (x - mean) rsqrt(var + eps) per element of xr [R, K]
    (one normalization group per row), for a stable algorithm in the accumulation precision: two
    pass or Welford (the one pass E[x^2] - E[x]^2 cancels and is a fault, see
    kernelcases.ln_one_pass). First order, both sums with the two tier running bound
    (_running_sigma):

    * mean: d_mu = E(sum x) / K + u_acc |mu|;
    * variance: d_v = E(sum d^2) / K + 3 u_acc v (d = x - mu, d^2 and the division each round);
    * rsqrt of the rounded variance: relative 0.5 d_v / (v + eps) (rsqrt's own few ulps and the
      products after it are the TRANSCENDENTAL_ULPS u_acc |out| _op_sigma adds);
    * x_hat: r (d_mu + u_acc |d|) + |d| r (that relative error).

    RMS norm (rms=True) has no mean: v = mean(x^2), d = x."""
    k = xr.shape[-1]
    if rms:
        d, dmu = xr, 0.0
    else:
        mu = xr.mean(-1, keepdim=True)
        dmu = _running_sigma(xr, u_acc).unsqueeze(-1) / k + u_acc * mu.abs()
        d = xr - mu
    sq = d * d
    v = sq.mean(-1, keepdim=True)
    dv = _running_sigma(sq, u_acc).unsqueeze(-1) / k + 3.0 * u_acc * v
    r = torch.rsqrt(v + eps)
    rel = 0.5 * dv / (v + eps)
    return r * (dmu + u_acc * d.abs()) + d.abs() * r * rel


def _norm_sigma(packet: str, args, out: torch.Tensor, pol: Policy) -> torch.Tensor:
    """Layer, group and RMS norm: _stats_sigma over each normalization group, times |weight|."""
    x = args[0]
    if packet == "aten.native_group_norm":
        # (input, weight, bias, N, C, HxW, group, eps)
        n = x.shape[0]
        g = args[6] if len(args) > 6 else 1
        eps = args[7] if len(args) > 7 else 1e-5
        sig = _stats_sigma(x.reshape(n * g, -1), eps, pol.u_acc).reshape(x.shape)
        w = args[1]
        if isinstance(w, torch.Tensor):
            sig = sig * w.abs().reshape([1, -1] + [1] * (x.dim() - 2))
        return sig
    nshape = list(args[1])
    rows = x.reshape([-1] + [int(math.prod(nshape))]) if nshape else x.reshape(-1, 1)
    if packet == "aten.native_layer_norm":  # (input, normalized_shape, weight, bias, eps)
        w = args[2] if len(args) > 2 else None
        eps = args[4] if len(args) > 4 else 1e-5
        sig = _stats_sigma(rows, eps, pol.u_acc)
    else:  # _fused_rms_norm(input, normalized_shape, weight, eps)
        w = args[2] if len(args) > 2 else None
        eps = args[3] if len(args) > 3 and args[3] is not None else torch.finfo(torch.float32).eps
        sig = _stats_sigma(rows, eps, pol.u_acc, rms=True)
    sig = sig.reshape(x.shape)
    if isinstance(w, torch.Tensor):
        sig = sig * w.abs()
    return sig


def _batch_norm_sigma(packet: str, args, kwargs, out: torch.Tensor, pol: Policy) -> torch.Tensor:
    """Training mode: the batch statistics over every dim but 1 (_stats_sigma, one row per
    channel). Otherwise an affine map of the running statistics: the subtraction of the
    running mean is the step that loses precision, relative to |x| + |running mean|."""
    a = list(args)
    x, w = a[0], (a[1] if len(a) > 1 else None)
    if packet == "aten._native_batch_norm_legit_no_training":
        training = False
    elif packet == "aten._native_batch_norm_legit" and len(a) == 6:
        training = bool(a[3])  # (input, weight, bias, training, momentum, eps): no running stats
    else:
        training = bool(a[5]) if len(a) > 5 else bool(kwargs.get("training", True))
    shape = [1, -1] + [1] * (x.dim() - 2)
    wa = w.abs().reshape(shape) if isinstance(w, torch.Tensor) else 1.0
    eps = a[-1] if isinstance(a[-1], float) else kwargs.get("eps", 1e-5)
    if training or len(a) < 5 or not isinstance(a[3], torch.Tensor):
        xc = x.movedim(1, 0)
        sig = _stats_sigma(xc.reshape(x.shape[1], -1), eps, pol.u_acc).reshape(xc.shape)
        return sig.movedim(0, 1) * wa
    rm, rv = a[3].reshape(shape), a[4].reshape(shape)
    return pol.u * (x.abs() + rm.abs()) / torch.sqrt(rv + eps) * wa


def _out_round(mag: torch.Tensor, pol: Policy) -> torch.Tensor:
    """One rounding of a result computed in the accumulation precision to a narrower output
    dtype (softmax and norms of half types: PyTorch and the policy compute them in float32 and
    round once); nothing extra when the two are the same."""
    if pol.u <= pol.u_acc:
        return torch.zeros_like(mag)
    return pol.u * mag


def _op_sigma(func, args, kwargs, out: torch.Tensor, pol: Policy,
              unknown: Dict[str, int]) -> Optional[torch.Tensor]:
    """Standard deviation of a correct kernel's error on this op's first output, or None when the
    op is exact. `out` is the exact float64 result given these (already perturbed) inputs."""
    packet = str(func.overloadpacket)
    if packet in _EXACT:
        return None
    local = pol.u * out.abs()
    if packet in _MATMUL:
        s = _matmul_sigma(func, packet, args, kwargs, out, pol, pol.tf32_mm)
        return s + local
    if packet in _CONV:
        return _conv_sigma(args, kwargs, out, pol, pol.tf32_conv) + local
    if packet in _SUM:
        return _sum_sigma(func, packet, args, kwargs, out, pol) + local
    if packet in _CUMPROD:
        return _cumprod_sigma(args, kwargs, out, pol) + _out_round(out.abs(), pol)
    if packet in _SOFTMAX:
        x = args[0]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
        k = x.shape[dim] if x.dim() else 1
        probs = packet in ("aten._softmax", "aten.softmax", "aten._safe_softmax")
        base = out.abs() if probs else (out.abs() + 1.0)
        return ((TRANSCENDENTAL_ULPS * pol.u_acc + math.sqrt(k) * pol.u_acc) * base
                + _out_round(base, pol))
    if packet in _NORM:
        return (_norm_sigma(packet, args, out, pol) + TRANSCENDENTAL_ULPS * pol.u_acc * out.abs()
                + _out_round(out.abs(), pol))
    if packet in _BATCH_NORM:
        return (_batch_norm_sigma(packet, args, kwargs, out, pol)
                + TRANSCENDENTAL_ULPS * pol.u_acc * out.abs() + _out_round(out.abs(), pol))
    if packet in _VAR:
        x = args[0]
        k = max(1, x.numel() // max(1, out.numel()))
        return (math.sqrt(k) * pol.u_acc + TRANSCENDENTAL_ULPS * pol.u) * out.abs()
    if packet in _ARITH:
        if packet in _CORRECTLY_ROUNDED and pol.dtype != torch.float64:
            # IEEE add, sub, mul, div and sqrt are correctly rounded: where the exact result is
            # representable in the working dtype a correct kernel returns it exactly. Constant
            # arithmetic (an exponent 2 - 1 in a pow gradient) stays exact; perturbing it gave
            # pow(negative x, 1 + noise) = NaN and wiped out the whole error model run.
            exact = out == out.to(pol.dtype).to(out.dtype)
            return torch.where(exact, torch.zeros_like(local), local)
        return local
    if packet in _GATED:
        # x * g(x) activations: common formulas (0.5 x (1 + erf(x / sqrt 2)), x / (1 + exp(-x)))
        # cancel where the result is tiny next to x, so a correct kernel is a few u |x| off there
        # (PyTorch float32 GELU on the CPU: 3.7 u |x| measured at x = -3.3).
        x = args[0]
        return TRANSCENDENTAL_ULPS * (local + pol.u * x.abs())
    if packet in _TRANSCENDENTAL:
        return TRANSCENDENTAL_ULPS * local
    unknown[packet] = unknown.get(packet, 0) + 1
    if out.numel() < max((t.numel() for t in _floats(args)), default=0):
        k = max((t.numel() for t in _floats(args)), default=1) // max(1, out.numel())
        return (TRANSCENDENTAL_ULPS * pol.u + math.sqrt(k) * pol.u_acc) * out.abs()
    return TRANSCENDENTAL_ULPS * local


_GATED = {"aten.gelu", "aten.silu", "aten.mish", "aten.softplus", "aten.elu", "aten.selu",
          "aten.celu", "aten.hardswish"}
_TRANSCENDENTAL = {
    "aten.exp", "aten.exp2", "aten.expm1", "aten.log", "aten.log2", "aten.log10", "aten.log1p",
    "aten.tanh", "aten.sigmoid", "aten.erf", "aten.erfc", "aten.rsqrt", "aten.pow", "aten.sin",
    "aten.cos", "aten.tan", "aten.atan", "aten.atan2", "aten.gelu", "aten.silu", "aten.mish",
    "aten.softplus", "aten.elu", "aten.selu", "aten.celu", "aten.logit", "aten.asinh",
    "aten.acosh", "aten.atanh", "aten.sinh", "aten.cosh", "aten.xlogy", "aten.special_erf",
}


def _floats(obj) -> List[torch.Tensor]:
    return [t for t in flatten_tensors(obj) if t.is_floating_point()]


def _leaves(out) -> List[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for x in out for t in _leaves(x)]
    return []


_DEFER = object()  # a memo entry the first perturbed run fills (see _error_mode's `clean`)
# Ops whose sigma the clean pass sets (their tier tests look at the terms); every other op's sigma
# comes from the first perturbed run as before: the correctly rounded exactness rule must see the
# rounded inputs a real kernel has, not exact values that may happen to be representable.
_CLEAN_SIGMA = _SUM | _CUMPROD | _NORM | _BATCH_NORM


PREFETCH_MB = 64   # TRUESTAR_VERIFY_PREFETCH_MB: CPU noise drawn ahead of the error model run (0: off)
PREFETCH_MIN_BYTES = 1 << 24  # a run drawing less than this draws for itself (the thread costs more)


class _NoisePrefetch:
    """The normal draws of one CPU error model run, made ahead on a second thread.

    torch's CPU normal generator is one serial stream (mt19937) and took about half of a CPU
    derivation. Every error model run after the first draws the same sequence of shapes from the
    same generator (the program is deterministic: _check_deterministic), so a thread draws them in
    that order, ahead of the run, while the run computes: the very same numbers, in the very same
    order, as drawing each one when the run needs it. The generator state is saved before each
    draw; when a run asks for a shape out of the plan, the thread stops and the generator goes back
    to the state of the first draw the run did not use, so the stream stays exact in every case.
    At most `max_bytes` of drawn noise wait at once."""

    def __init__(self, g: torch.Generator, shapes: List[Tuple[int, ...]], max_bytes: int):
        import threading
        from collections import deque
        self.g, self.shapes, self.max_bytes = g, shapes, max(1, int(max_bytes))
        self.q, self.queued, self.next, self.stop = deque(), 0, 0, False
        self.done = False
        self.error: Optional[BaseException] = None
        self.fail_state = None
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._work, name="truestar-noise", daemon=True)
        self.thread.start()

    def _work(self) -> None:
        try:
            state = self.g.get_state()
            for j, shape in enumerate(self.shapes):
                size = 8 * max(1, math.prod(shape))
                with self.cond:
                    while not self.stop and self.q and self.queued + size > self.max_bytes:
                        self.cond.wait()
                    if self.stop:
                        return
                state = self.g.get_state()
                t = torch.randn(shape, generator=self.g, dtype=torch.float64)
                with self.cond:
                    self.q.append((j, state, t))
                    self.queued += size
                    self.cond.notify_all()
        except BaseException as e:  # noqa: BLE001 (the run then draws for itself)
            self.error = e
            self.fail_state = state
        finally:
            with self.cond:
                self.done = True
                self.cond.notify_all()

    def take(self, shape: Tuple[int, ...]) -> Optional[torch.Tensor]:
        """The next draw if it has this shape, else None (the stream is rewound and the caller
        draws for itself from then on)."""
        if self.next >= len(self.shapes):
            self.close()
            return None
        with self.cond:
            while not self.q and not self.done:
                self.cond.wait()
            if not self.q:
                item = None
            else:
                item = self.q[0]
                if tuple(item[2].shape) == tuple(shape):
                    self.q.popleft()
                    self.queued -= 8 * max(1, item[2].numel())
                    self.next += 1
                    self.cond.notify_all()
                    return item[2]
        self.close()
        return None

    def close(self) -> None:
        """Stop the thread and put the generator where the run left it: at the state before the
        first draw the run did not take."""
        if self.thread is None:
            return
        with self.cond:
            self.stop = True
            self.cond.notify_all()
        self.thread.join()
        self.thread = None
        if self.q:
            self.g.set_state(self.q[0][1])
        elif self.fail_state is not None:
            self.g.set_state(self.fail_state)
        self.q.clear()
        self.queued = 0
        self.next = len(self.shapes)       # from here on the run draws for itself


NOISE_CHUNK = 1 << 16  # normal draws per independent stream in TRUESTAR_VERIFY_NOISE=fast
_NOISE_POOL: List[Any] = []


def noise_mode() -> str:
    """TRUESTAR_VERIFY_NOISE: ``exact`` (default) draws the CPU error model noise from torch's
    generator, one serial stream (the numbers every earlier release drew); ``fast`` draws it from
    counter keyed PCG64 streams (NumPy, NOISE_CHUNK draws each) on several threads: other numbers
    of the same distribution, deterministic for a seed whatever the thread count. CUDA noise is
    torch's either way."""
    import os
    v = os.environ.get("TRUESTAR_VERIFY_NOISE", "exact").strip().lower()
    return "fast" if v == "fast" else "exact"


class _FastNoise:
    """Standard normal draws for TRUESTAR_VERIFY_NOISE=fast. A draw of at most NOISE_CHUNK numbers
    comes from one sequential PCG64 stream of the derivation; a larger one is split into chunks of
    NOISE_CHUNK, chunk c of large draw j from its own stream keyed (seed, j, c), filled in
    parallel."""

    def __init__(self, seed: int):
        import numpy as np
        self.np, self.seed, self.j = np, int(seed) % (2 ** 63), 0
        self.small = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, 0])))

    @staticmethod
    def _pool():
        if not _NOISE_POOL:
            import os
            from concurrent.futures import ThreadPoolExecutor
            try:
                n = int(os.environ.get("TRUESTAR_VERIFY_NOISE_THREADS", "0"))
            except ValueError:
                n = 0
            n = n if n > 0 else max(1, min(8, os.cpu_count() or 1))
            _NOISE_POOL.append(ThreadPoolExecutor(max_workers=n, thread_name_prefix="truestar-noise"))
        return _NOISE_POOL[0]

    def draw(self, shape: Tuple[int, ...]) -> torch.Tensor:
        np = self.np
        n = max(0, math.prod(shape))
        out = np.empty(n, dtype=np.float64)
        if n <= NOISE_CHUNK:
            if n:
                self.small.standard_normal(out=out)
        else:
            j, self.j = self.j, self.j + 1
            seed = self.seed

            def fill(c: int) -> None:
                g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1, j, c])))
                g.standard_normal(out=out[c * NOISE_CHUNK:(c + 1) * NOISE_CHUNK])
            list(self._pool().map(fill, range(-(-n // NOISE_CHUNK))))
        return torch.from_numpy(out).view(shape)


def prefetch_budget_bytes() -> int:
    """Bytes of CPU noise the error model may draw ahead: TRUESTAR_VERIFY_PREFETCH_MB (default
    PREFETCH_MB, negatives clamp to 0) times 2**20; an unparsable value falls back to PREFETCH_MB."""
    import os
    try:
        return int(max(0.0, float(os.environ.get("TRUESTAR_VERIFY_PREFETCH_MB", PREFETCH_MB))) * 2 ** 20)
    except ValueError:
        return PREFETCH_MB * 2 ** 20


def _error_mode(pol: Policy, gen: Dict[str, torch.Generator], seed: int,
                unknown: Dict[str, int], memo: Optional[list] = None, clean: bool = False,
                noise_plan: Optional[dict] = None):
    """Float64 math where each op result gets a random N(0, sigma) error, sigma from _op_sigma.

    `memo` holds the sigma of each op call from the first run, in call order; later runs reuse it
    (their inputs differ only by rounding size noise), so the error model costs one sigma pass.
    `clean`: add no error, only fill `memo` for the reductions in _CLEAN_SIGMA (derive does this
    first, so their tier tests see the exact values a correct kernel's terms round from: a
    constant stays a constant, where rounding size noise would make its terms look
    independent).

    `noise_plan` (shared by derive's runs): the first run records the shapes of its CPU normal
    draws; later runs draw them ahead on a second thread (_NoisePrefetch), the same numbers."""
    calls = [0]
    fast = noise_mode() == "fast"
    record: Optional[list] = None
    pf: List[Optional[_NoisePrefetch]] = [None]
    if noise_plan is not None and not clean:
        if noise_plan.get("shapes") is None:
            record = []
        elif (noise_plan["shapes"] and "cpu" in gen and prefetch_budget_bytes() > 0
              and 8 * sum(math.prod(sh) for sh in noise_plan["shapes"]) >= PREFETCH_MIN_BYTES):
            pf[0] = _NoisePrefetch(gen["cpu"], noise_plan["shapes"], prefetch_budget_bytes())

    def sigma(func, args, kwargs, t, first: bool):
        i = calls[0]
        calls[0] += 1
        if memo is not None and i < len(memo):
            name, shape, val = memo[i]
            if name == str(func) and shape == tuple(t.shape):
                if val is _DEFER:
                    val = (_op_sigma(func, args, kwargs, t, pol, unknown) if first
                           else TRANSCENDENTAL_ULPS * pol.u * t.abs())
                    memo[i] = (name, shape, _memo_keep(memo, func, val))
                    return val
                if val is not _RECOMPUTE:
                    return val
        if clean and str(func.overloadpacket) not in _CLEAN_SIGMA:
            val = _DEFER
        elif first:
            val = _op_sigma(func, args, kwargs, t, pol, unknown)
        else:
            val = TRANSCENDENTAL_ULPS * pol.u * t.abs()
        if memo is not None and i == len(memo):
            memo.append((str(func), tuple(t.shape), val if val is _DEFER else _memo_keep(memo, func, val)))
        return None if val is _DEFER else val
    from torch.utils._python_dispatch import TorchDispatchMode

    def noise_like(t: torch.Tensor) -> torch.Tensor:
        key = str(t.device)
        if record is not None:
            record.append(tuple(t.shape) if key == "cpu" and t.dtype == torch.float64 else None)
        if key == "cpu" and t.dtype == torch.float64 and fast:
            if "fast:cpu" not in gen:
                gen["fast:cpu"] = _FastNoise(seed)
            return gen["fast:cpu"].draw(tuple(t.shape))
        if pf[0] is not None:
            if key == "cpu" and t.dtype == torch.float64:
                n = pf[0].take(tuple(t.shape))
                if n is not None:
                    return n
            pf[0].close()
            pf[0] = None
        if key not in gen:
            gen[key] = torch.Generator(device=t.device).manual_seed(seed)
        return torch.randn(t.shape, generator=gen[key], dtype=t.dtype, device=t.device)

    def perturb(t: torch.Tensor, sig) -> torch.Tensor:
        if sig is None or clean:
            return t
        # sig is the error model's own tensor (fresh from _op_sigma or the memo, which only feeds
        # this): cleaned in place. The noise tensor takes the product and the sum in place, the
        # same numbers as t + sig * noise (both operations commute) without two more temporaries.
        sig = torch.nan_to_num_(sig, nan=0.0, posinf=0.0, neginf=0.0)
        if not t.is_contiguous():   # keep the layout of t + ... (strides follow the operands)
            return t + sig.expand_as(t) * noise_like(t) if sig.shape != t.shape else t + sig * noise_like(t)
        n = noise_like(t)
        n.mul_(sig.expand_as(t) if sig.shape != t.shape else sig)
        return n.add_(t)

    class ErrorModelMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            schema = func._schema
            leaves = _leaves(out)
            if not any(t.dtype == torch.float64 for t in leaves):
                if any(t.is_complex() for t in leaves) and not clean:
                    # a complex result (torch.fft) has no error model: count the op as unknown, so
                    # the derived bound is not applied, rather than taking it as exact (sigma 0
                    # made a correct float32 rfft SUSPECT at 4e-08, TS017)
                    packet = str(func.overloadpacket)
                    unknown[packet] = unknown.get(packet, 0) + 1
                return out
            if any(t.numel() * t.element_size() >= GUARD_MIN_BYTES for t in leaves):
                _guard_memory()
            if any(r.alias_info is not None for r in schema.returns):
                if schema.is_mutable:  # in place: perturb the written tensor in place
                    for t in leaves:
                        if t.dtype == torch.float64:
                            sig = sigma(func, args, kwargs, t, True)
                            if sig is not None:
                                with torch.no_grad():
                                    t.copy_(perturb(t, sig))
                return out
            if isinstance(out, torch.Tensor):
                return perturb(out, sigma(func, args, kwargs, out, True))
            if isinstance(out, (tuple, list)):
                res = []
                for i, t in enumerate(out):
                    if isinstance(t, torch.Tensor) and t.dtype == torch.float64:
                        sig = None if str(func.overloadpacket) in _EXACT else \
                            sigma(func, args, kwargs, t, i == 0)
                        t = perturb(t, sig)
                    res.append(t)
                return type(out)(res)
            return out

    class Mode(ErrorModelMode):
        def __exit__(self, *exc):
            try:
                return super().__exit__(*exc)
            finally:
                if pf[0] is not None:
                    pf[0].close()
                    pf[0] = None
                if record is not None and noise_plan is not None:
                    # only an all CPU float64 sequence is drawn ahead
                    noise_plan["shapes"] = [] if any(r is None for r in record) else record
    return Mode()


def _math_sdpa():
    """Run scaled_dot_product_attention as its math decomposition, so the error model sees the
    matmuls and the softmax inside it."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel([SDPBackend.MATH])
    except Exception:
        return contextlib.nullcontext()


# ----------------------------------------------------------------------------- derive


@dataclass
class Tolerance:
    """A derived tolerance for fn on one set of inputs; check any number of candidates with it."""

    policy: Policy
    device: torch.device
    reference: List[torch.Tensor]  # float64
    rounded: List[torch.Tensor]  # float64, the correctly rounded run
    sigma: List[torch.Tensor]  # float64 standard deviation of a correct kernel's error
    samples: int
    seconds: float
    unknown_ops: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def bound(self, i: int = 0) -> torch.Tensor:
        """Per element allowed |out - reference| for output i (float64, on the device)."""
        ref, rnd, sig = self.reference[i], self.rounded[i], self.sigma[i]
        out_dt = self.policy.dtype
        lam = element_lambda(self.samples, int(torch.isfinite(ref).sum()) if ref.numel() else 0)
        return (lam * sig + _nan0((rnd - ref).abs()) + _ulp(ref, out_dt)
                + _abs_floor(ref, self.policy))

    def check(self, out, explain: bool = True, fn=None, inputs=None, kwargs=None,
              exceedance: Optional[Exceedance] = None) -> "CloseReport":
        """Judge `out`. `exceedance` (an Exceedance, default None: strict) excuses a bounded
        number of elements slightly over their bound away from tile edges, heads, tails and the
        diagonal; each excused element is named in the report."""
        return _check(self, out, explain, fn, inputs, kwargs, exceedance)


def _nan0(t: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def _ulp(ref: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """One unit in the last place of `dt` at |ref| (subnormal spacing at the bottom)."""
    p, emin = MANTISSA.get(dt, 24), MIN_EXP.get(dt, -125)
    a = _nan0(ref.abs())
    _, e = torch.frexp(a)
    e = torch.clamp(e.to(torch.float64), min=float(emin))
    return torch.pow(torch.tensor(2.0, dtype=torch.float64, device=ref.device), e - p)


def _abs_floor(ref: torch.Tensor, pol: Policy) -> torch.Tensor:
    """ABS_FLOOR u times the RMS of the reference over the elements the working dtype can hold:
    a float64 value past the dtype's largest finite value is no output of that dtype, and its size
    would lift the floor of every other element (a running product of 4096 factors in [0, 3)
    reaches 1e175 in float64, which made the floor about 1e164 for elements near 1)."""
    big = torch.finfo(pol.dtype).max if pol.dtype.is_floating_point else math.inf
    fin = ref[torch.isfinite(ref) & (ref.abs() <= big)]
    rms = float(fin.pow(2).mean().sqrt()) if fin.numel() else 0.0
    return torch.tensor(ABS_FLOOR * pol.u * rms, dtype=torch.float64, device=ref.device)


# key -> (token, weak ref to fn, weak refs to the input tensors, tolerance). The cache never keeps
# a caller's function, module or tensors alive: an entry can only be hit with those very objects, so
# once one of them is gone the entry is dropped at once (weakref callback), with its float64
# reference tensors. Holding them strongly pinned up to 16 inputs and their references on the
# device for the life of the process, which code that lists live CUDA tensors then saw.
_CACHE: "OrderedDict[Tuple, Tuple[object, Callable[[], Any], Tuple[weakref.ref, ...], Tolerance]]" = OrderedDict()
_CACHE_SIZE = 16


def _weak(obj, callback) -> Callable[[], Any]:
    """A weak reference to obj (a bound method by its object and function), or a strong stand in
    when obj cannot be weakly referenced."""
    if isinstance(obj, types.MethodType):
        return weakref.WeakMethod(obj, callback)
    try:
        return weakref.ref(obj, callback)
    except TypeError:
        return lambda: obj


def _evicter(key, token) -> Callable[[Any], None]:
    # holds the key and a plain token only: no path back to the entry, so no reference cycle
    def evict(_ref) -> None:
        entry = _CACHE.get(key)
        if entry is not None and entry[0] is token:
            del _CACHE[key]
    return evict


def _cache_put(key, fn, objs, tol: Tolerance) -> None:
    token = object()
    evict = _evicter(key, token)
    refs = tuple(weakref.ref(t, evict) for t in flatten_tensors(objs))
    _CACHE[key] = (token, _weak(fn, evict), refs, tol)
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)


def _cache_get(key, fn, objs) -> Optional[Tolerance]:
    entry = _CACHE.get(key)
    if entry is None:
        return None
    _, fn_ref, refs, tol = entry
    ts = flatten_tensors(objs)
    if fn_ref() is not fn or len(ts) != len(refs) or any(r() is not t for r, t in zip(refs, ts)):
        return None
    _CACHE.move_to_end(key)
    return tol


_INT_VIEW = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}
_CONTENT_CHUNK = 1 << 24


def _content(t: torch.Tensor):
    """A checksum of t's bits. `_version` and the address miss writes through `.data` (and
    `.detach()`), which leave both unchanged (0.4 sweep, DUET-487), so the cache key carries the
    values too: a plain and a position weighted sum of the bits, both wrapping in int64."""
    if t.device.type == "meta" or t.layout != torch.strided or t.numel() == 0:
        return 0
    try:
        flat = t.detach().reshape(-1)
        if flat.is_complex():
            flat = torch.view_as_real(flat).reshape(-1)
        bits = flat.view(_INT_VIEW[flat.element_size()])
        plain = weighted = 0
        for s in range(0, bits.numel(), _CONTENT_CHUNK):
            c = bits[s:s + _CONTENT_CHUNK].to(torch.int64)
            w = torch.arange(s, s + c.numel(), dtype=torch.int64, device=c.device) % 65521 + 1
            plain += int(c.sum())
            weighted += int((c * w).sum())
        return (plain, weighted)
    except (RuntimeError, KeyError, TypeError):
        return _UNCACHEABLE


def _tsig(t: torch.Tensor) -> Tuple:
    return ("T", t.data_ptr(), t._version, tuple(t.shape), tuple(t.stride()), str(t.dtype),
            str(t.device), _content(t))


def _sig(x) -> Tuple:
    if isinstance(x, torch.Tensor):
        return _tsig(x)
    if isinstance(x, (list, tuple)):
        return tuple(_sig(v) for v in x)
    if isinstance(x, dict):
        return tuple((k, _sig(v)) for k, v in sorted(x.items()))
    return ("V", repr(x))


# nn.Module bookkeeping that cannot change what forward computes: the parameter, buffer and child
# registries (walked through named_parameters / named_buffers / named_modules instead) and the
# backward and state dict hooks. Every other entry of a module's __dict__ (eps, a float scale, an
# unregistered tensor, the training flag, forward hooks) is part of the key.
_MODULE_BOOKKEEPING = frozenset((
    "_parameters", "_buffers", "_modules", "_non_persistent_buffers_set", "_backward_pre_hooks",
    "_backward_hooks", "_is_full_backward_hook", "_state_dict_hooks", "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"))


def _is_library(obj) -> bool:
    mod = getattr(obj, "__module__", None) or type(obj).__module__ or ""
    return mod.split(".")[0] == "torch"


def _module_sig(fn, depth: int = 0, seen=None):
    """The key part of a module: every parameter and buffer (address, version, values), and every
    other attribute of the module and its submodules (training flags, eps, Python scalars,
    unregistered tensors, forward hooks), plus the globals a user defined forward reads.
    _UNCACHEABLE when one of them cannot be summarized, as for a plain function (DUET-487)."""
    if not isinstance(fn, nn.Module):
        return ()
    seen = (seen or set()) | {id(fn)}
    tensors = tuple((n,) + _tsig(t)
                    for n, t in itertools.chain(fn.named_parameters(), fn.named_buffers()))
    attrs = []
    for name, m in fn.named_modules():
        seen = seen | {id(m)}
        for k, v in vars(m).items():
            if k not in _MODULE_BOOKKEEPING:
                attrs.append((name, k, _state_sig(v, depth + 1, seen)))
        fwd = getattr(type(m), "forward", None)
        if isinstance(fwd, types.FunctionType) and not _is_library(fwd):
            attrs.append((name, "forward", _state_sig(fwd, depth + 1, seen)))
    if _has_uncacheable(tensors) or _has_uncacheable(attrs):
        return _UNCACHEABLE
    return (fn.training,) + tensors + tuple(attrs)


_UNCACHEABLE = object()
_STATE_DEPTH = 3


def _state_sig(obj, depth: int = 0, seen=None):
    """A signature of the state a callable can read besides its arguments (audit H1): tensors by
    identity, address and version, modules by _module_sig, plain values by repr, containers and
    nested callables recursively. _UNCACHEABLE when some state cannot be summarized (an object
    of unknown type, or nesting past _STATE_DEPTH): such a callable is not cached."""
    if seen is None:
        seen = set()
    if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes, torch.dtype,
                                       torch.device, type, types.ModuleType,
                                       types.BuiltinFunctionType)):
        return ("V", repr(obj))
    if isinstance(obj, torch.Tensor):
        return ("T", id(obj)) + _sig(obj)
    if id(obj) in seen:
        return ("R", id(obj))
    if depth > _STATE_DEPTH:
        return _UNCACHEABLE
    seen = seen | {id(obj)}
    if isinstance(obj, nn.Module):
        msig = _module_sig(obj, depth, seen)
        return _UNCACHEABLE if msig is _UNCACHEABLE else ("M", id(obj)) + msig
    if isinstance(obj, types.FunctionType) and _is_library(obj):
        return ("V", repr(obj))  # torch's own Python functions (F.relu as a module's activation)
    if isinstance(obj, (list, tuple)):
        parts = tuple(_state_sig(v, depth + 1, seen) for v in obj)
    elif isinstance(obj, dict):
        try:
            items = sorted(obj.items(), key=lambda kv: repr(kv[0]))
        except Exception:  # noqa: BLE001
            return _UNCACHEABLE
        parts = tuple((repr(k), _state_sig(v, depth + 1, seen)) for k, v in items)
    elif isinstance(obj, types.MethodType):
        parts = (_state_sig(obj.__self__, depth + 1, seen),
                 _state_sig(obj.__func__, depth + 1, seen))
    elif isinstance(obj, functools.partial):
        parts = (_state_sig(obj.func, depth + 1, seen), _state_sig(obj.args, depth + 1, seen),
                 _state_sig(obj.keywords, depth + 1, seen))
    elif isinstance(obj, types.FunctionType):
        cells = []
        for c in obj.__closure__ or ():
            try:
                cells.append(c.cell_contents)
            except ValueError:  # an empty cell
                cells.append(None)
        g = obj.__globals__
        names = sorted(n for n in obj.__code__.co_names if n in g)
        parts = (_state_sig(cells, depth + 1, seen),
                 _state_sig(obj.__defaults__, depth + 1, seen),
                 _state_sig(obj.__kwdefaults__, depth + 1, seen),
                 tuple((n, _state_sig(g[n], depth + 1, seen)) for n in names))
    elif callable(obj) and type(obj).__module__.split(".")[0] == "torch":
        return ("V", repr(obj))  # the library's own functions and op overloads
    else:
        return _UNCACHEABLE
    if _has_uncacheable(parts):
        return _UNCACHEABLE
    return (type(obj).__name__,) + parts


def _has_uncacheable(t) -> bool:
    for v in t:
        if v is _UNCACHEABLE or (isinstance(v, tuple) and _has_uncacheable(v)):
            return True
    return False


def _fn_sig(fn):
    """The cache key part for fn: _module_sig for a module (its parameters, buffers and mode), else
    the state the callable reads (_state_sig: closure cells, defaults, the globals its code names,
    a bound method's object, a partial's arguments). _UNCACHEABLE turns the cache off for fn."""
    if isinstance(fn, nn.Module):
        return _module_sig(fn)
    return _state_sig(fn)


def _as_tuple(inputs) -> tuple:
    if isinstance(inputs, torch.Tensor):
        return (inputs,)
    return tuple(inputs)


def _widen(obj, device):
    def f(t: torch.Tensor):
        if t.is_floating_point():
            return t.detach().to(device=device, dtype=torch.float64)
        return t.detach().to(device)
    return map_tensors(obj, f)


def _fn64(fn, device):
    if isinstance(fn, nn.Module):
        m = copy.deepcopy(fn).to(device)
        for t in list(m.parameters()) + list(m.buffers()):
            if t.is_floating_point():
                t.data = t.data.to(torch.float64)
        return m.eval() if not fn.training else m
    return fn


def _run(fn, args, kwargs) -> List[torch.Tensor]:
    guard = _guarded_run_mode() if _GUARD["depth"] else contextlib.nullcontext()
    with torch.no_grad(), _math_sdpa(), guard:
        return [t for t in flatten_tensors(fn(*args, **kwargs))]


def derive(fn: Callable, inputs, *, like=None, dtype=None, device=None, tf32: Optional[bool] = None,
           accumulate=None, samples: int = SAMPLES, seed: int = 0, kwargs=None,
           cache: bool = True, memo: bool = True, policy: Optional[Policy] = None) -> Tolerance:
    """Derive the per element tolerance of fn on `inputs`.

    Args:
        fn: a function of torch tensors (or an nn.Module) that computes the intended result. It
            is run in float64; it must not depend on the inputs' dtype for its meaning.
        inputs: a tensor or a sequence of positional arguments, in the candidate's precision.
        like: the candidate output (a tensor or a sequence); fixes dtype and device when given.
        dtype: working precision (default: the lowest floating precision among inputs and
            `like`). device: where the float64 runs happen (default: the device of `like`).
        tf32: force TF32 on or off for float32 matmuls and convolutions (default: torch's flags on
            CUDA, off on CPU). accumulate: accumulation dtype inside one reduction (default:
            float32 for half types). memo: keep every op's sigma from the first error model run
            for the others (faster; holds one sigma tensor per op call, so a large training step
            may not fit on its device without it). With memo=False the sigmas of sums and norms
            from the clean pass are still kept (their tier tests need the exact terms). policy: a
            ``Policy`` that replaces the one dtype, device, tf32 and accumulate would give (the
            check of a CUDA backend derives on the CPU under the CUDA policy); default None.
    """
    t0 = time.perf_counter()
    args = _as_tuple(inputs)
    kwargs = dict(kwargs or {})
    likes = [t for t in flatten_tensors(like)] if like is not None else []
    if device is None:
        device = likes[0].device if likes else next(
            (t.device for t in flatten_tensors(args) if isinstance(t, torch.Tensor)), "cpu")
    device = torch.device(device)
    if device.type == "mps":
        device = torch.device("cpu")    # MPS has no float64: the float64 runs are on the host
    if dtype is None:
        dtype = lowest_precision([t.dtype for t in flatten_tensors((args, kwargs)) + likes
                                  if t.is_floating_point()])
    pol = policy if policy is not None else policy_for(dtype, device, tf32, accumulate)
    key = None
    fsig = _fn_sig(fn) if cache else _UNCACHEABLE
    if fsig is not _UNCACHEABLE:
        key = (id(fn), fsig, _sig(args), _sig(kwargs), pol, str(device), samples, seed)
        if _has_uncacheable(key):
            key = None      # an input whose values cannot be summarized
    if key is not None:
        # a hit must be the very fn and input tensors the entry was derived for: a new tensor at a
        # freed one's address has the same signature (the entry was dropped when the old one died)
        hit = _cache_get(key, fn, (args, kwargs))
        if hit is not None:
            return hit
    with _memory_guard():
        _preflight(args, kwargs, likes, device, fn)
        info: dict = {}
        try:
            tol = _derive_runs(fn, args, kwargs, device, pol, samples, seed, memo, t0, likes, info=info)
        except torch.cuda.OutOfMemoryError:
            # a device hold that did not fit after all: once more with the held tensors on the host, before
            # the caller gives up on the device
            if device.type != "cuda" or _offload_mode() != "auto" or info.get("hold") == "host":
                raise
            torch.cuda.empty_cache()
            tol = _derive_runs(fn, args, kwargs, device, pol, samples, seed, memo, t0, likes, True, info)
    if key is not None:
        _cache_put(key, fn, (args, kwargs), tol)
    return tol


def _fresh64(obj, device):
    """A new float64 copy of the inputs on `device` (other tensors copied as they are): what fn gets
    for each run. Widening is exact, so every run sees the same values as a widened master copy
    and its clones did, without holding that master copy for the whole derivation."""
    def f(t: torch.Tensor):
        if t.is_floating_point() and t.device.type == "mps":   # no float64 on MPS: copy, then widen
            return t.detach().to(device).to(torch.float64, copy=True)
        if t.is_floating_point():
            return t.detach().to(device=device, dtype=torch.float64, copy=True)
        return t.detach().to(device, copy=True)
    return map_tensors(obj, f)


class _Compact(_SequenceABC):
    """The rounded run's outputs, each kept in the working dtype when that holds it exactly (every
    op of the rounded run rounds its result to it, so a float output usually is), widened back to
    float64 on access: the same values in half the memory for float32."""

    def __init__(self, items: List[torch.Tensor], dtype: torch.dtype):
        self._items = []
        for r in items:
            if r.is_floating_point() and r.dtype == torch.float64 and dtype in (torch.float32, torch.float16,
                                                                                torch.bfloat16):
                n = r.to(dtype)
                w = n.to(torch.float64)
                if bool(((w == r) | (torch.isnan(w) & torch.isnan(r))).all()) and bool(
                        (torch.signbit(w) == torch.signbit(r)).all()):
                    r = n
                del w
            self._items.append(r)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        t = self._items[i]
        return t.to(torch.float64) if t.is_floating_point() and t.dtype != torch.float64 else t

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class _Differs:
    """Where a second float64 run differs from the reference: flat indices and its values there
    (the whole run is not kept when the two agree almost everywhere)."""

    __slots__ = ("idx", "vals", "shape", "dtype")

    def __init__(self, idx, vals, shape, dtype):
        self.idx, self.vals, self.shape, self.dtype = idx, vals, shape, dtype


def _differences(r: torch.Tensor, o: torch.Tensor):
    """None when o equals r bitwise up to NaN, a _Differs for a few differing places, else o."""
    if o.shape != r.shape or o.dtype != r.dtype or not r.is_floating_point():
        return o
    same = (o == r) | (torch.isnan(o) & torch.isnan(r))
    if bool(same.all()):
        return None
    idx = torch.nonzero(~same.reshape(-1)).reshape(-1)
    if idx.numel() * 2 > r.numel():
        return o
    return _Differs(idx, o.reshape(-1)[idx].clone(), o.shape, o.dtype)


def _offload_mode() -> str:
    import os
    mode = os.environ.get("TRUESTAR_VERIFY_OFFLOAD", "auto").strip().lower()
    if mode in ("0", "off", "no", "false"):
        return "off"
    return "on" if mode in ("1", "on", "yes", "true") else "auto"


def _room_to_hold(free: int, total: int, rest: int, peak: int, memo_cap: int, block: int) -> bool:
    """Can a CUDA derivation keep its held tensors on the device? ``free``: bytes the device can still hand out
    (free memory plus torch's unused cache), after the reference run. ``rest``: the held tensors still to come (the
    rounded run and the sum of squares that becomes sigma); ``peak``: what the reference run needed beyond what
    was held before it (its inputs, its values and its outputs); an error model run needs that and its memo
    (``memo_cap``) and one sigma block (``block``). 25% on the run's peak, and the reserve of the GPU room rule
    (the larger of 1 GB and a tenth of the card) stay free."""
    need = rest + int(1.25 * peak) + memo_cap + block + max(1 << 30, total // 10)
    return need <= free


def _hold_plan(device, likes, force_host: bool = False):
    """(where derive keeps the tensors it holds across runs, whether that is decided after the reference
    run). The held tensors are the reference, the rounded run, the sum of squares that becomes sigma, and
    one run in flight. On the run's own device unless that is a CUDA device and the held tensors would take
    more than a quarter of its free memory: then ``auto`` (TRUESTAR_VERIFY_OFFLOAD, default) runs the
    reference on the device first, measures its peak and keeps everything there when the whole derivation
    fits (``_room_to_hold``), else on the host (the runs stay on the device; each run's outputs go to the host
    one at a time and are used there with the same IEEE arithmetic, so sigma is the same; only the final
    check's reductions run on the host). ``1`` always hosts for CUDA, ``0`` never; ``force_host`` is the
    retry after a device hold ran out of memory."""
    if torch.device(device).type != "cuda":
        return None, False
    mode = _offload_mode()
    if mode == "off":
        return None, False
    held = 3 * _nbytes64(likes)
    if mode == "auto" and not force_host:
        if not held:
            return None, False
        try:
            free = torch.cuda.mem_get_info(torch.device(device))[0]
        except Exception:  # noqa: BLE001
            return None, False
        if held <= free // 4:
            return None, False
    avail = _host_available()
    reserve = _env_mb("TRUESTAR_VERIFY_RESERVE_MB", RESERVE_MB) or 0
    if avail is not None and avail - held < reserve:
        return None, False
    if mode == "auto" and not force_host:
        return None, True
    return torch.device("cpu"), False


def _div_exact_(a: torch.Tensor, n: int) -> torch.Tensor:
    """``a.div_(n)``, the IEEE quotient on every device: torch's CUDA division by a Python number
    multiplies by its rounded reciprocal (one ulp off for a count that is not a power of two), while
    its CPU division divides. Dividing by a 0 dim tensor on ``a``'s own device divides on both, so a
    CUDA derivation held on the host gives the sigma of the same derivation held on the device."""
    return a.div_(torch.full((), float(n), dtype=a.dtype, device=a.device))


def _sqrt_exact_(a: torch.Tensor, held: bool) -> torch.Tensor:
    """``a.sqrt_()``, correctly rounded where torch is not: torch 2.11's CPU float64 sqrt (the AVX512
    path) is one ulp off on about 1.2% of elements (838 of 65536 on the G14, 2026-11-29), while CUDA's
    and NumPy's are exact. A CUDA derivation whose sigma is held on the host (``held``) takes NumPy's,
    so it gives the sigma of the same derivation held on the device, bit for bit. A CPU derivation
    keeps torch's, as before."""
    if held and a.device.type == "cpu" and a.dtype == torch.float64 and a.is_contiguous():
        import numpy as np
        x = a.numpy()
        np.sqrt(x, out=x)
        return a
    return a.sqrt_()


# Scans whose running value the range model follows (_range_scans_mode).
_RANGE_SCANS = {"aten.cumprod", "aten.cumsum"}


def _sticky_range(packet: str, x: torch.Tensor, r: torch.Tensor, dim: int,
                  dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The working dtype range model of a scan: `r` is the scan rounded per element (float64 holding
    `dtype` values), `x` its rounded input.

    cumprod: a kernel that keeps its running product in `dtype` rounds every step, and once the
    running value leaves the normal range it no longer carries the exact prefix: past the largest
    finite value it is an infinity that every later finite factor keeps (a zero factor makes it
    NaN); below the smallest normal value it keeps only the subnormal bits, and at 0 it stays 0
    whatever comes after (a correct product that underflows to 0 while its float64
    prefix comes back). So from the first element whose rounded value is outside [tiny, max] (or
    infinite) on, the model is that kernel itself: m_k = rnd(m_{k-1} x_k), the product of two
    `dtype` values being exact in float64, so one rounding to `dtype` is the correctly rounded
    multiply. Before that element the model is `r`.

    cumsum: past the largest finite value a sequential sum holds the infinity of the first one
    (inf plus a finite term keeps it). A tree scan can also add an infinity of the other sign
    (inf - inf = NaN) when some contiguous block of terms of the other sign can overflow; that is
    impossible when all of the row's terms of that sign add up, with every rounding (at most a
    factor exp(n u)), to at most the largest finite value. In those rows the model is the
    infinity; in the others it is NaN (any non finite value, a finite one judged by the bound)."""
    if r.dim() == 0 or r.shape[dim] < 2:
        return r
    fin = torch.finfo(dtype)
    if packet == "aten.cumprod":
        mag = r.abs()
        left = (torch.isinf(r) | (mag < fin.tiny)) & ~torch.isnan(r)
        if not bool(left.any()):
            return r
        started = torch.cumsum(left.to(torch.int32), dim) > 0
        rm, xm, sm = r.movedim(dim, -1), x.movedim(dim, -1), started.movedim(dim, -1)
        out = rm.clone()
        first = int(sm.reshape(-1, sm.shape[-1]).any(0).nonzero()[0])
        m = rm[..., first]
        for k in range(first + 1, rm.shape[-1]):
            nxt = (m * xm[..., k]).to(dtype).to(torch.float64)
            m = torch.where(sm[..., k - 1], nxt, rm[..., k])
            out[..., k] = torch.where(sm[..., k], m, rm[..., k])
        return out.movedim(-1, dim)
    over = torch.isinf(r) & torch.isfinite(x)
    if not bool(over.any()):
        return r
    started = torch.cumsum(over.to(torch.int32), dim) > 0
    inf = torch.tensor(math.inf, dtype=r.dtype, device=r.device)
    n = r.shape[dim]
    shape = [1] * r.dim()
    shape[dim] = n
    pos = torch.arange(n, device=r.device).reshape(shape).expand_as(r)
    first = torch.cummin(torch.where(over, pos, torch.full_like(pos, n)), dim).values.clamp_max(n - 1)
    sgn = torch.gather(torch.sign(r), dim, first)
    grow = math.exp(n * UNIT_ROUNDOFF.get(dtype, 2.0 ** -24))
    neg = (x.clamp_max(0.0).abs().sum(dim, keepdim=True) * grow) > fin.max
    pos_ = (x.clamp_min(0.0).sum(dim, keepdim=True) * grow) > fin.max
    other = torch.where(sgn > 0, neg.expand_as(r), pos_.expand_as(r))
    model = torch.where(other, torch.full_like(r, math.nan), sgn * inf)
    return torch.where(started, model, r)


def _range_scans_mode(dtype: torch.dtype = torch.float32):
    """Entered inside gradcheck._rounding_mode for derive's rounded run: each cumprod and cumsum
    result (already rounded per element) becomes its range model (_sticky_range). The check
    (_check_one) then accepts, where the model is not finite but float64 is, either the model's
    infinity or a finite value within the derived bound, and refuses an infinity of the other sign."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class RangeScans(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if (str(func.overloadpacket) in _RANGE_SCANS and func._overloadname == "default"
                    and isinstance(out, torch.Tensor) and out.dtype == torch.float64
                    and isinstance(args[0], torch.Tensor) and args[0].dtype == torch.float64):
                dim = (args[1] if len(args) > 1 else kwargs["dim"]) % max(1, out.dim())
                return _sticky_range(str(func.overloadpacket), args[0], out, dim, dtype)
            return out

    return RangeScans()


def _derive_runs(fn, args, kwargs, device, pol: Policy, samples: int, seed: int, memo: bool,
                 t0: float, likes=(), force_host: bool = False, info: Optional[dict] = None) -> Tolerance:
    """The float64 runs of derive. Memory: the reference, the rounded run (compact), the sum of
    squares that becomes sigma, and one run in flight (its own fresh inputs and outputs); the
    second reference run keeps only where it differs, and every run's inputs and outputs are
    dropped as soon as they are used. A large CUDA derivation keeps the held tensors on the host
    (_hold_plan)."""
    cell = [None]
    cell[0], defer = _hold_plan(device, likes, force_host)
    if getattr(fn, "lazy_inputs", False) and torch.device(device).type == "cpu":
        # fn widens each input at its first reader and never writes one (the reference interpreter,
        # 2026-11-30): no float64 copy of every input per run. Widening is exact, so each run sees
        # the values the copies held; the rounded run gets the inputs rounded to the working dtype.
        def fresh(obj, device):
            return map_tensors(obj, lambda t: t.detach())

        def _rounded_inputs(obj):
            return map_tensors(obj, lambda t: t.detach().to(pol.dtype) if t.is_floating_point() else t.detach())
    else:
        fresh = _fresh64

        def _rounded_inputs(obj):
            return map_tensors(_fresh64(obj, device),
                               lambda t: t.to(pol.dtype).to(torch.float64) if t.is_floating_point() else t)

    def keep(ts):
        return ts if cell[0] is None else [t.to(cell[0]) for t in ts]
    f64 = _fn64(fn, device)
    if defer:       # a large CUDA derivation: measure the reference run, then place the held tensors
        dev = torch.device(device)
        torch.cuda.synchronize(dev)
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        ref = _run(f64, *fresh((args, kwargs), device))
        peak = max(0, torch.cuda.max_memory_allocated(dev) - base)
        free = torch.cuda.mem_get_info(dev)[0] + max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
        total = torch.cuda.get_device_properties(dev).total_memory
        if not _room_to_hold(free, total, 2 * _nbytes64(likes), peak, memo_budget_bytes(device) if memo else 0,
                             block_budget_bytes()):
            cell[0] = torch.device("cpu")
        ref = keep(ref)
    else:
        ref = keep(_run(f64, *fresh((args, kwargs), device)))
    hold = cell[0]
    if info is not None:
        info["hold"] = "host" if hold is not None else "device"
    from .gradcheck import _rounding_mode

    if pol.dtype == torch.float64:
        rounded = [r.clone() for r in ref]
    else:
        ar, kr = _rounded_inputs((args, kwargs))
        with _rounding_mode(pol.dtype, pol.tf32_conv, pol.tf32_mm), _range_scans_mode(pol.dtype):
            rounded = keep(_run(f64, ar, kr))
        del ar, kr
        rounded = _Compact(rounded, pol.dtype)
    unknown: Dict[str, int] = {}
    acc = [torch.zeros_like(r, dtype=torch.float64) if not r.is_floating_point() else torch.zeros_like(r)
           for r in ref]
    gen: Dict[str, torch.Generator] = {}
    # memo=False is a memo with no budget: every sigma is recomputed in each run except the clean
    # pass sigmas of sums and norms, which only the clean pass can set (see _memo_keep).
    memo_list: list = _Memo(memo_budget_bytes(device) if memo else 0)
    with _error_mode(pol, gen, seed * 1000003, unknown, memo_list, clean=True):
        again = keep(_run(f64, *fresh((args, kwargs), device)))  # no error: a second float64 run (audit H2)
    if len(again) == len(ref):
        again = [_differences(r, o) for r, o in zip(ref, again)]
    plan: dict = {}
    for s in range(samples):
        with _error_mode(pol, gen, seed * 1000003 + s, unknown, memo_list, noise_plan=plan):
            outs = _run(f64, *fresh((args, kwargs), device))
        seen = set()
        for i, (o, r) in enumerate(zip(outs, ref)):
            if hold is not None:    # one output at a time: the device copy is freed as soon as the host has it
                o = o.to(hold) if o.device != hold else o.clone()
                outs[i] = None
            if not o.is_floating_point():
                acc[i] += 0
                continue
            try:
                key = o.untyped_storage().data_ptr()
            except Exception:  # noqa: BLE001
                key = None
            if (key is not None and key not in seen and o.is_contiguous() and o.dtype == r.dtype
                    and o.shape == r.shape and o.dtype == torch.float64):
                seen.add(key)
                d = torch.nan_to_num_(o.sub_(r), nan=0.0, posinf=0.0, neginf=0.0)
                acc[i] += d.mul_(d)        # (o - r)^2, in the run's own output tensor
            else:
                acc[i] += _nan0(o - r).pow(2)
        outs = o = d = None
        _guard_memory()
    n = max(1, samples)
    sigma = [_sqrt_exact_(_div_exact_(a, n), hold is not None) if a.is_floating_point() else torch.sqrt(a / n)
             for a in acc]
    del acc
    _check_deterministic(ref, again, sigma)
    del again
    notes = []
    if unknown:
        notes.append("ops without an error rule (taken as 4 ulp elementwise or a plain "
                     "reduction): " + ", ".join(f"{k} x{v}" for k, v in sorted(unknown.items())))
    return Tolerance(pol, device, ref, rounded, sigma, samples, time.perf_counter() - t0,
                     {k: v for k, v in unknown.items()}, notes)


class NondeterministicReferenceError(ValueError):
    """derive: two float64 runs of fn on the same inputs differ by more than rounding can explain
    (random numbers, dropout in training mode, state that fn updates): a tolerance derived from
    such runs would absorb that difference and pass almost anything (audit H2). Code TS2263."""

    code = "TS2263"


# Two float64 runs of a deterministic fn may still differ by float64 rounding (atomics on a GPU),
# far below the derived sigma of any narrower dtype; a difference over sigma / 4 plus 2^-30 of the
# output's largest magnitude is not rounding.
_NONDET_SIGMA_FRACTION = 0.25
_NONDET_REL = 2.0 ** -30


def _check_deterministic(ref, again, sigma) -> None:
    """`again`: the second float64 run, each output as a tensor, None (equal to the reference
    bitwise) or a _Differs (only where it differs, see _differences)."""
    if len(again) != len(ref):
        raise NondeterministicReferenceError(
            f"fn returned {len(ref)} tensors on one float64 run and {len(again)} on another")
    for i, (r, o, sg) in enumerate(zip(ref, again, sigma)):
        if o is None:
            continue
        if o.shape != r.shape or o.dtype != r.dtype:
            raise NondeterministicReferenceError(
                f"output {i} of fn has shape {tuple(r.shape)} {r.dtype} on one float64 run and "
                f"{tuple(o.shape)} {o.dtype} on another")
        if not r.is_floating_point():
            if not torch.equal(o, r):
                raise NondeterministicReferenceError(
                    f"output {i} of fn ({r.dtype}) differs between two runs on the same inputs")
            continue
        if isinstance(o, _Differs):
            idx = o.idx
            rv, ov = r.reshape(-1)[idx], o.vals
            sgv = sg.reshape(-1)[idx] if sg.shape == r.shape else sg.expand_as(r).reshape(-1)[idx]
        else:
            same = (o == r) | (torch.isnan(o) & torch.isnan(r))
            if bool(same.all()):
                continue
            idx = torch.nonzero(~same.reshape(-1)).reshape(-1)
            rv, ov = r.reshape(-1)[idx], o.reshape(-1)[idx]
            sgv = sg.reshape(-1)[idx] if sg.shape == r.shape else sg.expand_as(r).reshape(-1)[idx]
            del same
        # the elements where the runs agree add 0 to the difference and never pass the limit
        d = torch.nan_to_num((ov - rv).abs(), nan=math.inf)
        fin = r[torch.isfinite(r)]
        scale = float(fin.abs().max()) if fin.numel() else 0.0
        del fin
        lim = _NONDET_SIGMA_FRACTION * torch.nan_to_num(sgv, nan=0.0) + _NONDET_REL * scale
        over = d > lim
        if bool(over.any()):
            raise NondeterministicReferenceError(
                f"fn is not deterministic: output {i} differs between two float64 runs on the same "
                f"inputs at {int(over.sum())} of {r.numel()} elements (largest difference "
                f"{float(d.max()):.3e}, output scale {scale:.3e}), more than rounding explains. "
                "A tolerance derived from it would absorb that difference: fix the random seed "
                "inside fn, put the module in eval mode, or pass a deterministic reference.")


def clear_cache() -> None:
    """Drop every cached Tolerance from the process wide derive cache."""
    _CACHE.clear()


# ----------------------------------------------------------------------------- check


@dataclass
class OutputReport:
    """The check verdict for one output tensor: whether it passed, the worst element with its error,
    ratio to its bound and ulps, the RMS ratio, counts of bad, non finite mismatched and unresolved
    elements, and the elements excused under bounded exceedance."""

    index: int
    shape: Tuple[int, ...]
    ok: bool
    max_err: float = 0.0
    worst_index: Optional[Tuple[int, ...]] = None
    worst_value: Optional[float] = None
    worst_reference: Optional[float] = None
    worst_ratio: float = 0.0  # |out - ref| / bound at the worst element
    max_ulps: float = 0.0  # in ulps of the working dtype at |ref|
    rms_ratio: float = 0.0  # RMS error over RMS sigma
    bad: int = 0
    total: int = 0
    nonfinite_mismatch: int = 0
    shape_mismatch: bool = False
    unresolved: int = 0  # elements the working dtype cannot represent (rounded run overflows)
    location: str = ""
    detail: str = ""
    excused: List[Tuple[Tuple[int, ...], float]] = field(default_factory=list)  # (index, ratio)

    def as_dict(self) -> Dict[str, Any]:
        """The report as a JSON ready dict; non finite floats become None and tuples become lists."""
        def num(x):
            return x if isinstance(x, (int, float)) and math.isfinite(x) else None
        return {"index": self.index, "shape": list(self.shape), "ok": self.ok,
                "max_err": num(self.max_err), "worst_index": list(self.worst_index)
                if self.worst_index is not None else None,
                "worst_value": num(self.worst_value), "worst_reference": num(self.worst_reference),
                "worst_ratio": num(self.worst_ratio), "max_ulps": num(self.max_ulps),
                "rms_ratio": num(self.rms_ratio), "bad": self.bad, "total": self.total,
                "nonfinite_mismatch": self.nonfinite_mismatch,
                "shape_mismatch": self.shape_mismatch, "unresolved": self.unresolved,
                "location": self.location, "detail": self.detail,
                "excused": [{"index": list(i), "ratio": num(r)} for i, r in self.excused]}


@dataclass
class CloseReport:
    """The result of checking every output against a Tolerance: the overall verdict, the policy, one
    OutputReport per output, timings, notes and the exceedance policy applied, if any."""

    ok: bool
    policy: Policy
    outputs: List[OutputReport]
    hint: str = ""
    consistent_with_noise: bool = True
    derive_seconds: float = 0.0
    check_seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    exceedance: Optional[Exceedance] = None

    def excused_note(self) -> str:
        """The excused elements under the bounded exceedance policy, or ""."""
        parts = []
        for o in self.outputs:
            if o.excused:
                tag = f"output {o.index}" if len(self.outputs) > 1 else "output"
                where = ", ".join(f"{list(i)} at {r:.3f}x" for i, r in o.excused[:8])
                more = f" and {len(o.excused) - 8} more" if len(o.excused) > 8 else ""
                parts.append(f"{tag}: {len(o.excused)} of {o.total} elements over their bound "
                             f"excused ({where}{more})")
        if not parts:
            return ""
        cap = self.exceedance.cap if self.exceedance is not None else float("nan")
        return "; ".join(parts) + f" under the bounded exceedance policy (cap {cap:g}x)"

    @property
    def worst(self) -> Optional[OutputReport]:
        """The failing output ranked by shape mismatch, then non finite mismatches, then worst ratio;
        among all outputs when none fails; None when there are no outputs."""
        bad = [o for o in self.outputs if not o.ok]
        pool = bad or self.outputs
        return max(pool, key=lambda o: (o.shape_mismatch, o.nonfinite_mismatch, o.worst_ratio)) \
            if pool else None

    def message(self) -> str:
        """A human readable verdict: on a pass, the worst element's ratio, ulps and RMS ratio; on a
        failure, each failing output's mismatch, bad element counts, RMS excess and location, then the
        hint and the policy."""
        if self.ok:
            w = self.worst
            extra = "" if w is None else (f" (worst element {w.worst_ratio:.2f} of its bound, "
                                          f"{w.max_ulps:.1f} ulp, RMS {w.rms_ratio:.2f} of a "
                                          f"correct kernel's)")
            note = self.excused_note()
            return f"close to float64 within the derived tolerance{extra}" + (
                f"; {note}" if note else "")
        parts = []
        for o in self.outputs:
            if o.ok:
                continue
            tag = f"output {o.index}" if len(self.outputs) > 1 else "output"
            if o.shape_mismatch:
                parts.append(f"{tag}: {o.detail}")
                continue
            if o.nonfinite_mismatch:
                parts.append(f"{tag}: NaN or infinity at {o.nonfinite_mismatch} places where the "
                             f"float64 reference has none, or the other way round")
            if o.bad and o.worst_value is None:  # integer or boolean output
                parts.append(f"{tag}: {o.detail}")
            elif o.bad:
                parts.append(
                    f"{tag}: {o.bad} of {o.total} elements beyond the derived bound; worst at "
                    f"{list(o.worst_index) if o.worst_index is not None else '?'}: "
                    f"{o.worst_value:.6g} vs float64 {o.worst_reference:.6g} "
                    f"(error {o.max_err:.3g}, {o.worst_ratio:.1f}x its bound, "
                    f"{o.max_ulps:.0f} ulp of {_name(self.policy.dtype)})")
            if o.rms_ratio > LAMBDA_RMS:
                parts.append(f"{tag}: overall error is {o.rms_ratio:.1f}x what a correct "
                             f"{_name(self.policy.dtype)} implementation shows (limit "
                             f"{LAMBDA_RMS:g}x)")
            if o.location:
                parts.append(f"{tag}: bad elements {o.location}")
        msg = "; ".join(parts)
        msg += (". Not reordering noise." if not self.consistent_with_noise else "")
        if self.hint:
            msg += f" {self.hint}"
        msg += f" Policy: {self.policy.describe()}."
        return msg

    def as_dict(self) -> Dict[str, Any]:
        """The report as a JSON ready dict, including every output's dict and `message()`."""
        return {"ok": self.ok, "policy": self.policy.as_dict(),
                "outputs": [o.as_dict() for o in self.outputs], "hint": self.hint,
                "consistent_with_noise": self.consistent_with_noise,
                "derive_seconds": self.derive_seconds, "check_seconds": self.check_seconds,
                "notes": list(self.notes), "message": self.message(),
                "exceedance": None if self.exceedance is None else self.exceedance.as_dict()}


def _check(tol: Tolerance, out, explain: bool, fn, inputs, kwargs,
           exceedance: Optional[Exceedance] = None) -> CloseReport:
    t0 = time.perf_counter()
    outs = [t for t in flatten_tensors(out)]
    reports: List[OutputReport] = []
    if len(outs) != len(tol.reference):
        r = OutputReport(0, (), False, shape_mismatch=True,
                         detail=f"{len(outs)} output tensors vs {len(tol.reference)} from fn")
        return CloseReport(False, tol.policy, [r], derive_seconds=tol.seconds,
                           check_seconds=time.perf_counter() - t0, notes=list(tol.notes),
                           consistent_with_noise=False)
    for i, (o, ref) in enumerate(zip(outs, tol.reference)):
        reports.append(_check_one(i, o, ref, tol, exceedance))
    ok = all(r.ok for r in reports)
    noise = all(r.rms_ratio <= 1.0 and not r.nonfinite_mismatch and not r.shape_mismatch
                for r in reports)
    rep = CloseReport(ok, tol.policy, reports, consistent_with_noise=noise,
                      derive_seconds=tol.seconds, notes=list(tol.notes), exceedance=exceedance)
    if not ok and explain and fn is not None and inputs is not None:
        rep.hint = _explain(fn, inputs, out, tol, kwargs)
    rep.check_seconds = time.perf_counter() - t0
    return rep


def _check_one(i: int, o: torch.Tensor, ref: torch.Tensor, tol: Tolerance,
               exceedance: Optional[Exceedance] = None) -> OutputReport:
    shape = tuple(ref.shape)
    if tuple(o.shape) != shape:
        return OutputReport(i, shape, False, shape_mismatch=True,
                            detail=f"shape {tuple(o.shape)} vs float64 reference {shape}")
    if not ref.is_floating_point():
        same = bool(torch.equal(o.detach().to(ref.device), ref.to(o.dtype).to(ref.device)))
        return OutputReport(i, shape, same, bad=0 if same else 1, total=ref.numel(),
                            detail="" if same else "integer or boolean values differ")
    if o.device.type == "mps":      # MPS has no float64: copy first, then widen (exact) on the reference's device
        x = o.detach().to(ref.device).to(torch.float64)
    else:
        x = o.detach().to(device=ref.device, dtype=torch.float64)
    rnd = tol.rounded[i]
    n = ref.numel()
    fin_ref, fin_x = torch.isfinite(ref), torch.isfinite(x)
    # Where the rounded run (with its range model of scans, _sticky_range) is not finite but
    # float64 is, the working dtype itself leaves its range: a correct kernel may or may not (it
    # can keep a wider intermediate). Accept both, each judged: a finite value against the derived
    # bound like any other element, a non finite one only as the model's infinity where the model is
    # infinite (an infinity of the other sign or a NaN is refused: a review finding, no correct kernel of the
    # model gives NaN there), any non finite value where the model is NaN.
    unres = fin_ref & ~torch.isfinite(rnd)
    # Non finite pattern: where float64 is NaN or infinite, the output must be the same value.
    nf_bad = (~fin_ref) & ~(torch.isnan(ref) & torch.isnan(x)) & ~(torch.isinf(ref) & (x == ref))
    # an infinity of the reference's sign where float64 itself is past the dtype's largest finite
    # value is that value correctly rounded: right whatever the model holds there (a float32 cumprod
    # model that underflowed to 0 stays 0 while a kernel with a wider running value rounds to inf)
    big = torch.finfo(tol.policy.dtype).max if tol.policy.dtype.is_floating_point else math.inf
    rounded_inf = fin_ref & torch.isinf(x) & (ref.abs() > big) & (torch.sign(x) == torch.sign(ref))
    nf_bad |= fin_ref & ~fin_x & ~unres & ~rounded_inf
    nf_bad |= unres & ~fin_x & torch.isinf(rnd) & (x != rnd) & ~rounded_inf
    nonfinite = int(nf_bad.sum())
    use = fin_ref & fin_x
    rep = OutputReport(i, shape, True, total=n, unresolved=int(unres.sum()),
                       nonfinite_mismatch=nonfinite)
    if bool(use.any()):
        err = torch.where(use, (x - ref).abs(), torch.zeros_like(ref))
        bnd = tol.bound(i)
        ratio = torch.where(use, err / bnd.clamp_min(1e-300), torch.zeros_like(ref))
        bad = ratio > 1.0
        rep.bad = int(bad.sum())
        flat = int(torch.argmax(ratio))
        idx = tuple(int(v) for v in torch.unravel_index(torch.tensor(flat), shape)) if shape else ()
        rep.worst_index = idx
        rep.worst_ratio = float(ratio.reshape(-1)[flat])
        rep.worst_value = float(x.reshape(-1)[flat])
        rep.worst_reference = float(ref.reshape(-1)[flat])
        rep.max_err = float(err.max())
        ulps = err / _ulp(ref, tol.policy.dtype)
        rep.max_ulps = float(torch.where(use, ulps, torch.zeros_like(ulps)).max())
        sig = tol.sigma[i]
        floor = (sig + _ulp(ref, tol.policy.dtype) / 2 + _nan0((tol.rounded[i] - ref).abs()))
        num = float(err[use].pow(2).mean().sqrt())
        den = float(floor[use].pow(2).mean().sqrt())
        rep.rms_ratio = num / den if den > 0 else (0.0 if num == 0 else math.inf)
        if rep.bad:
            rep.location = _locate(bad, shape)
        if (exceedance is not None and rep.bad and not nonfinite
                and rep.rms_ratio <= LAMBDA_RMS
                and rep.bad <= exceedance.allowed(int(use.sum()))):
            flat_bad = torch.nonzero(bad.reshape(-1)).reshape(-1)
            r_bad = ratio.reshape(-1)[flat_bad]
            if bool((r_bad <= exceedance.cap).all()) and not bool(
                    _guarded(flat_bad.cpu(), shape, exceedance.tile).any()):
                rep.excused = [(tuple(int(v) for v in torch.unravel_index(f.cpu(), shape))
                                if shape else (), float(r)) for f, r in zip(flat_bad, r_bad)]
    rep.ok = (rep.bad == len(rep.excused) and rep.nonfinite_mismatch == 0
              and rep.rms_ratio <= LAMBDA_RMS)
    if nonfinite and not rep.location:
        rep.location = _locate(nf_bad, shape)
    return rep


def _locate(bad: torch.Tensor, shape: Tuple[int, ...]) -> str:
    """Where the bad elements sit: a tail or head of one dim, a few indices, a diagonal."""
    if not shape or not bool(bad.any()):
        return ""
    idx = torch.nonzero(bad).cpu()
    n = idx.shape[0]
    total = bad.numel()
    found = []
    for d, size in enumerate(shape):
        if size <= 1:
            continue
        vals = torch.unique(idx[:, d])
        lo, hi = int(vals.min()), int(vals.max())
        if len(vals) == size:
            continue
        if hi == size - 1 and lo > 0 and len(vals) > 3:
            found.append(f"in the tail of dim {d} (indices {lo} to {size - 1} of {size})")
        elif lo == 0 and hi < size - 1 and len(vals) > 3:
            found.append(f"in the head of dim {d} (indices 0 to {hi} of {size})")
        elif len(vals) > 3 and hi - lo + 1 <= size // 2:
            found.append(f"only in indices {lo} to {hi} of dim {d} (size {size})")
        elif len(vals) <= 3:
            found.append(f"only at index {', '.join(str(int(v)) for v in vals)} of dim {d} "
                         f"(size {size})")
    if len(shape) >= 2 and shape[-1] > 1 and shape[-2] > 1:
        off = idx[:, -1] - idx[:, -2]
        offs = torch.unique(off)
        if len(offs) <= 2:
            o = ", ".join(str(int(v)) for v in offs)
            found.append(f"on diagonal offset {o} of the last two dims (a mask edge?)")
    frac = n / max(1, total)
    head = f"({n} of {total}, {frac:.1%})"
    if not found:
        return f"spread over the tensor {head}"
    return "; ".join(found) + f" {head}"


def _explain(fn, inputs, out, tol: Tolerance, kwargs) -> str:
    """Name a policy under which the output would pass: float16 accumulation, TF32, a wider
    working dtype. Only runs on failure."""
    pol = tol.policy
    tries = []
    if pol.dtype in (torch.float16, torch.bfloat16) and pol.accumulate != pol.dtype:
        tries.append((f"{_name(pol.dtype)} accumulation (the policy accumulates in "
                      f"{_name(pol.accumulate)})", dict(accumulate=pol.dtype)))
    if pol.dtype == torch.float32 and not (pol.tf32_mm or pol.tf32_conv):
        tries.append(("TF32 matmuls or convolutions (the policy says IEEE float32)",
                      dict(tf32=True)))
    for what, kw in tries:
        try:
            alt = derive(fn, inputs, like=out, dtype=pol.dtype, device=tol.device,
                         samples=tol.samples, kwargs=kwargs,
                         **{"tf32": kw.get("tf32"), "accumulate": kw.get("accumulate")})
            r = alt.check(out, explain=False)
            if r.ok:
                return f"The error is consistent with {what}."
        except Exception:
            continue
    return ""


# ----------------------------------------------------------------------------- public API


def close_report(fn: Callable, inputs: Any, out: Any, *, dtype: Optional[torch.dtype] = None,
                 tf32: Optional[bool] = None, accumulate: Optional[torch.dtype] = None, samples: int = SAMPLES,
                 seed: int = 0, kwargs: Optional[Dict[str, Any]] = None, explain: bool = True, memo: bool = True) -> CloseReport:
    """Compare `out` with fn(*inputs) under a derived tolerance; never raises on a mismatch.

    Args:
        fn: the function (or module) that computes the intended result from torch tensors; it is run in float64.
        inputs: a tensor or a sequence of positional arguments, in the candidate's precision.
        out: the candidate output to judge, a tensor or a sequence of tensors.
        dtype: the working precision, or None (default) for the lowest floating precision among the inputs and
            ``out``.
        tf32: True or False forces TF32 for float32 matmuls and convolutions; None (default) follows torch's flags on
            CUDA and is off on CPU.
        accumulate: the accumulation dtype inside one reduction; None (default) is float32 for half types.
        samples: how many error model runs derive the tolerance (default 8).
        seed: the seed of those runs (default 0).
        kwargs: keyword arguments for ``fn``, a dict, or None (default).
        explain: True (default) names a policy (such as TF32 or half precision accumulation) that would explain a
            failure.
        memo: True (default) keeps every op's sigma from the first error model run for the others; False saves memory.

    Returns:
        A CloseReport with ``ok``, the derived policy and a report per output.
    Example:
        import torch
        import truestar

        x = torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
        good = truestar.close_report(torch.tanh, x, torch.tanh(x))
        assert good.ok
        bad = truestar.close_report(torch.tanh, x, torch.tanh(x) * 1.01)
        assert not bad.ok                          # never raises; the report says why
        print(good.ok, bad.ok)
    """
    outs = [t for t in flatten_tensors(out)]
    groups = _output_groups(fn, _as_tuple(inputs), dict(kwargs or {}), outs)
    if groups is None:
        tol = derive(fn, inputs, like=out, dtype=dtype, tf32=tf32, accumulate=accumulate,
                     samples=samples, seed=seed, kwargs=kwargs, memo=memo)
        return tol.check(out, explain=explain, fn=fn, inputs=inputs, kwargs=kwargs)
    return _grouped_report(fn, inputs, outs, groups, dtype, tf32, accumulate, samples, seed, kwargs, memo)


GROUP_ENV = "TRUESTAR_VERIFY_GROUP_MB"


def _output_groups(fn, args, kwargs, outs) -> Optional[List[List[int]]]:
    """Output index groups for a CPU derivation that cannot hold four float64 copies of all its
    outputs (_preflight): runs of consecutive outputs whose own four copies fit what the host leaves
    after the reserve, the inputs and the block budget. None (one derivation, as before) when the
    whole fits, on a device, or for one output. TRUESTAR_VERIFY_GROUP_MB sets the group size
    instead. Without ``fn.subset`` (fn of the selected outputs only) a run still has every output in
    flight, so a group then counts three copies plus all the outputs. Inputs fn widens itself
    (``fn.lazy_inputs``) are not counted: no float64 copy of them is made (_input_copy_bytes)."""
    if len(outs) < 2:
        return None
    sizes = [_nbytes64(t) for t in outs]
    sub = callable(getattr(fn, "subset", None))
    forced = _env_mb(GROUP_ENV, None)
    if forced:
        budget = forced
    else:
        if any(t.device.type != "cpu" for t in outs):
            return None
        avail = _host_available()
        if avail is None:
            return None
        reserve = _env_mb("TRUESTAR_VERIFY_RESERVE_MB", RESERVE_MB) or 0
        free = avail - reserve - _input_copy_bytes(fn, args, kwargs, "cpu") - block_budget_bytes()
        if 4 * sum(sizes) <= free:
            return None
        budget = free // 4 if sub else (free - sum(sizes)) // 3
        if budget < max(sizes):
            return None         # not even one output fits: derive refuses with TS1650 as before
    groups: List[List[int]] = []
    cur: List[int] = []
    tot = 0
    for k, n in enumerate(sizes):
        if cur and tot + n > budget:
            groups.append(cur)
            cur, tot = [], 0
        cur.append(k)
        tot += n
    groups.append(cur)
    return groups if len(groups) > 1 else None


def _subset_fn(fn, keep: List[int]):
    """fn returning only the outputs ``keep``: ``fn.subset(keep)`` when fn offers it (a program whose
    other outputs are dropped as they are computed), else the full call, the others dropped on
    return."""
    sub = getattr(fn, "subset", None)
    if callable(sub):
        return sub(list(keep))

    def picked(*a, **k):
        r = fn(*a, **k)
        r = list(r) if isinstance(r, (list, tuple)) else [r]
        return tuple(r[i] for i in keep)
    return picked


def _grouped_report(fn, inputs, outs, groups, dtype, tf32, accumulate, samples, seed, kwargs,
                    memo) -> CloseReport:
    """close_report one output group at a time (_output_groups): each group is derived from the
    same float64 runs of fn (every op runs and draws its noise as in one derivation of all outputs;
    only the group's outputs are kept), checked, and dropped before the next. Every output gets the
    bound one derivation of all outputs gives it, so the verdicts are the same; the float64 runs
    repeat once per group."""
    args = _as_tuple(inputs)
    if dtype is None:
        dtype = lowest_precision([t.dtype for t in flatten_tensors((args, dict(kwargs or {}))) + outs
                                  if t.is_floating_point()])
    device = outs[0].device
    reports: List[OutputReport] = []
    notes: List[str] = []
    policy = None
    secs = [0.0, 0.0]
    for g in groups:
        part = [outs[k] for k in g]
        tol = derive(_subset_fn(fn, g), inputs, like=part, dtype=dtype, device=device, tf32=tf32,
                     accumulate=accumulate, samples=samples, seed=seed, kwargs=kwargs, cache=False,
                     memo=memo)
        rep = tol.check(part, explain=False)
        del tol
        policy = rep.policy
        for k, o in zip(g, rep.outputs):
            o.index = k
            reports.append(o)
        notes = notes or list(rep.notes)
        secs[0] += rep.derive_seconds
        secs[1] += rep.check_seconds
    ok = all(r.ok for r in reports)
    noise = all(r.rms_ratio <= 1.0 and not r.nonfinite_mismatch and not r.shape_mismatch for r in reports)
    notes = notes + [f"derived in {len(groups)} output groups (host memory, {GROUP_ENV})"]
    return CloseReport(ok, policy, reports, consistent_with_noise=noise, derive_seconds=secs[0],
                       check_seconds=secs[1], notes=notes)


def assert_derived_close(fn: Callable, inputs: Any, out: Any, *, dtype: Optional[torch.dtype] = None,
                         tf32: Optional[bool] = None, accumulate: Optional[torch.dtype] = None,
                         samples: int = SAMPLES, seed: int = 0, kwargs: Optional[Dict[str, Any]] = None,
                         msg: Optional[str] = None) -> CloseReport:
    """Assert that ``out`` is what a correct implementation of ``fn`` returns on ``inputs``.

    No rtol or atol: the tolerance is derived per element from a float64 run of ``fn``, a correctly rounded run and an
    error model of the working precision (see the module docstring). A correct kernel passes, and a wrong one fails
    with a message naming the bad elements, their error in ulps, where they sit, and a policy that would explain them.

    Args:
        fn: a function of torch tensors (or an nn.Module) that computes the intended result. It is run in float64.
        inputs: a tensor or a sequence of positional arguments, in the candidate's precision.
        out: the candidate's output, a tensor or a sequence of tensors.
        dtype: default None, the lowest floating precision among the inputs and ``out``; the working precision.
        tf32: default None; force TF32 on or off for float32 matmuls and convolutions (torch's flags on CUDA,
            off on CPU).
        accumulate: default None; the accumulation dtype inside one reduction (float32 for half types).
        samples: default 8; the number of error model runs used to derive the tolerance.
        seed: default 0; the seed of those runs.
        kwargs: default None; keyword arguments for ``fn``.
        msg: default None; a prefix for the failure message.
    Returns:
        The ``CloseReport`` when it passes (``ok``, ``policy``, ``outputs``, ``worst``).
    Raises:
        ToleranceError: (an AssertionError) when ``out`` is further off than a correct implementation can be; its
            ``report`` holds the full ``CloseReport``.
    Example:
        import torch
        import truestar
        from truestar.tolerance import ToleranceError

        torch.manual_seed(0)
        x = torch.randn(8, 32)

        def softmax(t):
            return torch.softmax(t, -1)

        good = softmax(x)
        report = truestar.assert_derived_close(softmax, x, good)
        assert report.ok
        bad = good * 1.001                      # a 0.1% scale error is thousands of float32 ulps
        try:
            truestar.assert_derived_close(softmax, x, bad, msg="softmax")
        except ToleranceError as e:
            assert not e.report.ok and str(e).startswith("softmax:"), e
        else:
            raise AssertionError("a wrong result passed")
    """
    rep = close_report(fn, inputs, out, dtype=dtype, tf32=tf32, accumulate=accumulate,
                       samples=samples, seed=seed, kwargs=kwargs)
    if not rep.ok:
        text = rep.message()
        raise ToleranceError(f"{msg}: {text}" if msg else text, rep)
    return rep
