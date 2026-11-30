"""Built in verification: compare a compiled kernel's outputs with the float64 reference.

The error measure is per element: |out_i - ref_i| divided by max(|ref_i|, floor), where the floor is
a fraction of the output's rms (never above its largest magnitude, never below 1e-6), and the check
fails when the worst element is over the tolerance. The fraction is FLOOR_ELEMENTWISE for a kernel
with no reduction (each element is judged on its own magnitude down to 1/8 of the rms) and
FLOOR_REDUCE for one with a reduction (a sum that cancels to near zero carries the rounding of its
terms, on the scale of the output's rms). Checks that do not know the kernel (the compiled
executor's region and end to end checks) use FLOOR_DEFAULT. Before 2026-11-24 every element was
divided by the largest magnitude, so a small element could be completely wrong and pass. NaN and
infinity must appear at exactly the same places.

A kernel with a sum reduction whose element fails that measure is measured once more with each
element's denominator raised to the sum of its terms' magnitudes (``magnitude_kernel``): the
rounding error of a float32 sum is bounded by its length times the unit roundoff times the sum of
the absolute terms, so a sum whose terms cancel (a bias gradient summed over the batch, zero in
exact math behind batch norm) is judged by the size of what it added, element by element, while
an element whose terms are small is still judged on its own magnitude (2026-11-24, found by
training steps of docs/OPTIM.md).

The tolerance depends on the kernel's compute
precision (the lowest precision among its inputs and outputs, and TF32 when allowed) and grows
slowly with the length of the longest single reduction (log2 of its size, divided by 4).

The floors were measured on the 5455 passing checks of the kernel, compiler and executor tests
(docs/KERNEL_IR.md, Verification): the largest fraction a correct kernel needed was 0.011 without a
reduction, 0.52 with one and 1.29 in region checks.

Besides the size of the errors, their sign is tested (``truestar.bias``, docs/BIAS.md): after every
output passes the size check, an output whose errors lean one way beyond what unbiased round to
nearest allows (cluster robust t test over the groupings from ``error_groupings``, p below 1e-6,
and a mean lean above 1/64 of the tolerance) raises ``KernelBiasError`` (TS960).
``TRUESTAR_VERIFY_BIAS``: ``on`` (default) raises, ``warn`` warns, ``off`` skips the test;
``TRUESTAR_BIAS_LOG`` names a file that gets one JSON line per tested output (the false positive
survey of docs/BIAS.md reads it).
"""

from __future__ import annotations

import threading
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import ir

BASE_TOL = {"float64": 1e-9, "float32": 2e-5, "float16": 2e-3, "bfloat16": 1.6e-2}
TF32_TOL = 2e-3
SCALE_FLOOR = 1e-6
# Element floor as a fraction of rms(ref), see the module docstring.
FLOOR_ELEMENTWISE = 0.125
FLOOR_REDUCE = 2.0
FLOOR_DEFAULT = 4.0


class KernelMismatchError(AssertionError):
    """A compiled kernel disagrees with the float64 reference. Never silently ignored."""


class KernelBiasError(KernelMismatchError):
    """A compiled kernel's errors are within the size tolerance but lean one way (TS960)."""

    code = "TS960"


class KernelBiasWarning(UserWarning):
    """TRUESTAR_VERIFY_BIAS=warn: the TS960 finding as a warning instead of an error."""


@dataclass
class OutputCheck:
    name: str
    error: float
    tol: float
    detail: str = ""
    at: str = ""  # the worst element's index, for example "[3, 17]"

    @property
    def ok(self) -> bool:
        return not self.detail and self.error <= self.tol


def rounded_dtypes(k: ir.Kernel) -> List[str]:
    """The 16 bit dtypes kernel k rounds a value to inside an expression (ir.ROUND_OPS): such a
    kernel is judged like one that reads or writes a buffer of that dtype."""
    memo = k.__dict__.get("_rounded_dtypes")
    if memo is None:
        memo = k.__dict__["_rounded_dtypes"] = sorted({ir.ROUND_OPS[n.op] for o in k.outputs for n in ir.walk(o.expr)
                                                       if isinstance(n, ir.Unary) and n.op in ir.ROUND_OPS})
    return list(memo)


def tolerance(k: ir.Kernel, env: Optional[Dict[str, int]] = None,
              allow_tf32: bool = False) -> float:
    """Tolerance for k given bound sizes env (symbols without a value count as 1024)."""
    dtypes = [b.dtype for b in k.inputs] + [o.dtype for o in k.outputs] + rounded_dtypes(k)
    prec = ir.lowest_precision(dtypes)
    base = BASE_TOL[prec]
    if allow_tf32 and prec == "float32":
        base = TF32_TOL
    env = env or {}
    length = 1
    for r in k.reduces():
        s = r.axis.size
        length = max(length, s if isinstance(s, int) else env.get(s.name, 1024))
    growth = max(1.0, math.log2(length) / 4.0)
    return base * growth


def output_kernels(k: ir.Kernel) -> Dict[str, ir.Kernel]:
    """{output name: the kernel that computes that output alone}. A one output kernel is itself.
    Each output of a kernel with several outputs is judged as its own kernel would be: by the
    precision of the buffers it reads and of what it stores, and by its own reductions, never by
    a sibling output's (a sibling's long sum or 16 bit store must not widen its bound)."""
    if len(k.outputs) == 1:
        return {k.outputs[0].name: k}
    memo = k.__dict__.get("_output_kernels")
    if memo is None:
        memo = k.__dict__["_output_kernels"] = {o.name: ir.Kernel(k.name, [o]) for o in k.outputs}
    return memo


def output_tolerances(k: ir.Kernel, env: Optional[Dict[str, int]] = None,
                      allow_tf32: bool = False) -> Dict[str, float]:
    """{output name: tolerance}: ``tolerance`` of each output's own kernel (``output_kernels``)."""
    return {n: tolerance(sub, env, allow_tf32) for n, sub in output_kernels(k).items()}


def element_floor(k: ir.Kernel) -> float:
    """The element floor fraction for k: FLOOR_REDUCE when it reduces, else FLOOR_ELEMENTWISE."""
    return FLOOR_REDUCE if list(k.reduces()) else FLOOR_ELEMENTWISE


def _where(i: int, shape) -> str:
    idx = []
    for size in reversed(tuple(shape)):
        idx.append(i % size)
        i //= size
    return "[" + ", ".join(str(x) for x in reversed(idx)) + "]"


def compare(name: str, out, ref, tol: float, floor: float = FLOOR_DEFAULT, mag=None, _keep=None) -> OutputCheck:
    """Compare one output with its reference. Torch tensors on one device are compared there
    (compare_torch, the same rules); anything else goes through NumPy on the CPU. `floor` is the
    element floor as a fraction of rms(ref) (module docstring). `mag`, when given, has the output's
    shape and holds each element's sum of term magnitudes; it raises that element's denominator."""
    if _both_device_tensors(out, ref):
        return compare_torch(name, out, ref, tol, floor, mag, _keep)
    if _numel(out) > 2 * CHUNK_ELEMENTS:     # host memory: chunks of float64, not six whole copies
        return compare_chunked(name, out, ref, tol, floor, chunk=CHUNK_ELEMENTS, mag=mag)
    return compare_numpy(name, out, ref, tol, floor, mag, _keep)


def _compare_finite(name: str, o, r, tol: float, floor: float, mag, keep) -> Optional[OutputCheck]:
    """The size check when every value is finite, or None (then the caller masks element by
    element). ``o`` and ``r``: torch tensors of one shape on one device, ``r`` float64. The errors
    are ``truestar.bias.normalized_errors`` (the same ``|out - ref| / den``, signed); the worst
    element is the larger of the largest and of minus the smallest error, at its first index (the
    first index of the largest ``|w|``, as argmax of the general path). ``keep``: a dict that gets
    ``w``, ``ref`` and ``n`` for the lean test of the same output (check_outputs)."""
    import torch
    from .. import bias as B
    got = B.normalized_errors(o, r, floor, mag)
    if got is None:
        return None
    w, n = got
    flat = w.reshape(-1)
    hi, ihi = torch.max(flat, 0)
    lo, ilo = torch.min(flat, 0)
    e_hi, e_lo = torch.stack([hi, lo]).tolist()
    i_hi, i_lo = torch.stack([ihi, ilo]).tolist()
    if e_hi > -e_lo or (e_hi == -e_lo and i_hi < i_lo):
        err, i = abs(e_hi), i_hi
    else:
        err, i = abs(e_lo), i_lo
    if keep is not None:
        keep.update(w=w, ref=r, n=n)
    return OutputCheck(name, err, tol, at=_where(i, w.shape))


def _numel(x) -> int:
    n = getattr(x, "numel", None)
    if callable(n):
        return int(n())
    return int(np.size(x))


def magnitude_kernel(k: ir.Kernel) -> Optional[ir.Kernel]:
    """``k`` with the body of every sum reduction replaced by its absolute value, or None when k has
    no sum. Its outputs bound the size of what each sum added up."""
    memo: Dict = {}
    found = [False]

    def go(n):
        if n in memo:
            return memo[n]
        if isinstance(n, ir.Reduce):
            body = go(n.body)
            if n.op == "sum":
                found[0] = True
                body = ir.Unary("abs", body)
            r = ir.Reduce(n.op, n.axis, body)
        elif isinstance(n, ir.Unary):
            r = ir.Unary(n.op, go(n.x))
        elif isinstance(n, ir.Binary):
            r = ir.Binary(n.op, go(n.a), go(n.b))
        elif isinstance(n, ir.Where):
            r = ir.Where(go(n.cond), go(n.a), go(n.b))
        else:
            r = n
        memo[n] = r
        return r

    outs = [ir.Output(o.name, o.axes, go(o.expr), o.dtype) for o in k.outputs]
    return ir.Kernel(f"{k.name}.magnitude", outs) if found[0] else None


def _both_device_tensors(out, ref) -> bool:
    try:
        import torch
    except ImportError:
        return False
    return (isinstance(out, torch.Tensor) and isinstance(ref, torch.Tensor)
            and out.device == ref.device and out.device.type != "cpu")


def compare_torch(name: str, out, ref, tol: float, floor: float = FLOOR_DEFAULT, mag=None,
                  _keep=None) -> OutputCheck:
    """compare_numpy on torch tensors, step for step, in float64 on their device. An output of more
    than two chunks is compared a chunk at a time on the same device (compare_chunked): the same
    verdict with a working set of a few chunks instead of about eight float64 copies of it (the
    lean test of the same output then slices too, without the kept errors)."""
    import torch
    if out.numel() > 2 * CHUNK_ELEMENTS:
        return compare_chunked(name, out, ref, tol, floor, chunk=CHUNK_ELEMENTS, mag=mag, device=ref.device)
    if tuple(out.shape) != tuple(ref.shape):
        return OutputCheck(name, math.inf, tol,
                           f"shape {tuple(out.shape)} != reference {tuple(ref.shape)}")
    ref = ref.detach().to(torch.float64)
    fast = _compare_finite(name, out.detach(), ref, tol, floor, mag, _keep)
    if fast is not None:
        return fast
    out = out.detach().to(torch.float64)
    nan_o, nan_r = torch.isnan(out), torch.isnan(ref)
    n = int((nan_o != nan_r).sum().item())
    if n:
        return OutputCheck(name, math.inf, tol, f"NaN at {n} places that differ from the reference")
    inf_o, inf_r = torch.isinf(out), torch.isinf(ref)
    if bool((inf_o != inf_r).any().item()) or bool((out[inf_r] != ref[inf_r]).any().item()):
        return OutputCheck(name, math.inf, tol, "infinities differ from the reference")
    fin = ~(nan_r | inf_r)
    if not bool(fin.any().item()):
        return OutputCheck(name, 0.0, tol)
    r = torch.abs(torch.where(fin, ref, 0.0))
    diff = torch.abs(torch.where(fin, out - ref, 0.0))
    big = float(r.max().item())
    rms = math.sqrt(float((r * r).sum().item()) / int(fin.sum().item()))
    lo = max(min(floor * rms, big), SCALE_FLOOR)
    den = torch.clamp(r, min=lo)
    if mag is not None:
        den = torch.maximum(den, torch.abs(torch.as_tensor(mag, dtype=torch.float64, device=den.device))
                            .reshape(den.shape))
    e = diff / den
    i = int(torch.argmax(e).item())
    return OutputCheck(name, float(e.reshape(-1)[i].item()), tol, at=_where(i, e.shape))


CHUNK_ELEMENTS = 1 << 22    # compare_chunked: elements widened to float64 at a time (32 MB)


def _flat_tensor(x):
    """A NumPy array or torch tensor as a flat torch tensor of its own dtype and device, without a
    copy where the layout allows (MPS is read on the CPU, see to_host_f64)."""
    import torch
    if isinstance(x, torch.Tensor):
        t = x.detach()
        if t.device.type == "mps":
            t = t.cpu()
        return t.reshape(-1)
    return torch.from_numpy(np.ascontiguousarray(np.asarray(x))).reshape(-1)


def compare_chunked(name: str, out, ref, tol: float, floor: float = FLOOR_DEFAULT,
                    chunk: int = CHUNK_ELEMENTS, mag=None, device=None) -> OutputCheck:
    """compare_numpy for a large output, ``chunk`` elements at a time: the same rules, the same
    verdict, the same worst element (the first of equal ones), holding about four chunks of float64
    instead of six float64 copies of the whole output. A KV pool of 680 MB in float64 took about
    4 GB of host memory to compare whole; the logits of a GPT 2 small step (4096 x 50304) took about
    eight float64 copies of 1.5 GiB on a 15 GiB T4 in compare_torch. The rms over the elements is
    summed by chunk, so it can differ from one whole sum in its last bits (it only sets the floor
    of the denominator). ``mag``: as in compare_numpy. ``device``: where the float64 chunks are
    made (default the CPU); compare_torch passes the tensors' own GPU."""
    import torch
    dev = torch.device("cpu") if device is None else torch.device(device)
    if tuple(out.shape) != tuple(ref.shape):
        return OutputCheck(name, math.inf, tol, f"shape {tuple(out.shape)} != reference {tuple(ref.shape)}")
    shape = tuple(out.shape)
    o_all = _flat_tensor(out)
    r_all = ref if hasattr(ref, "flat_chunk") else _flat_tensor(ref)    # a RowPatch: read by chunk
    m_all = None if mag is None else _flat_tensor(mag)
    n = o_all.numel()

    def piece(t, lo):
        if hasattr(t, "flat_chunk"):
            return t.flat_chunk(lo, min(chunk, n - lo)).to(dev, torch.float64)
        return t[lo:lo + chunk].to(dev, torch.float64)
    nan_bad = inf_bad = count = 0
    big = sumsq = 0.0
    for lo in range(0, n, chunk):
        o, r = piece(o_all, lo), piece(r_all, lo)
        nan_bad += int((o.isnan() != r.isnan()).sum())
        if nan_bad or inf_bad:
            continue        # NaN differences are counted over the whole output, as compare_numpy does
        inf_r = r.isinf()
        if bool((o.isinf() != inf_r).any()) or bool((o[inf_r] != r[inf_r]).any()):
            inf_bad = 1
            continue
        fin = ~(r.isnan() | inf_r)
        a = r[fin].abs()
        if a.numel():
            big = max(big, float(a.max()))
            sumsq += float((a * a).sum())
            count += a.numel()
    if nan_bad:
        return OutputCheck(name, math.inf, tol, f"NaN at {nan_bad} places that differ from the reference")
    if inf_bad:
        return OutputCheck(name, math.inf, tol, "infinities differ from the reference")
    if not count:
        return OutputCheck(name, 0.0, tol)
    rms = math.sqrt(sumsq / count)
    low = max(min(floor * rms, big), SCALE_FLOOR)
    worst, at = -1.0, 0
    for lo in range(0, n, chunk):
        o, r = piece(o_all, lo), piece(r_all, lo)
        fin = ~(r.isnan() | r.isinf())
        r0 = torch.where(fin, r, torch.zeros_like(r))
        diff = torch.where(fin, o - r0, torch.zeros_like(r)).abs()
        den = torch.clamp(r0.abs(), min=low)
        if m_all is not None:
            den = torch.maximum(den, piece(m_all, lo).abs())
        e = diff / den
        i = int(torch.argmax(e))
        if float(e[i]) > worst:
            worst, at = float(e[i]), lo + i
    return OutputCheck(name, worst, tol, at=_where(at, shape))


def compare_numpy(name: str, out: np.ndarray, ref: np.ndarray, tol: float,
                  floor: float = FLOOR_DEFAULT, mag=None, _keep=None) -> OutputCheck:
    out = np.asarray(out, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if out.shape != ref.shape:
        return OutputCheck(name, math.inf, tol, f"shape {out.shape} != reference {ref.shape}")
    # torch on the CPU: the same element math in fewer passes and on several threads (the NumPy
    # code below stays the path without torch, the kernel layer's torch free tier)
    if _have_torch():
        fast = _compare_finite(name, _cpu_tensor(out), _cpu_tensor(ref), tol, floor, mag, _keep)
        if fast is not None:
            return fast
    nan_o, nan_r = np.isnan(out), np.isnan(ref)
    if (nan_o != nan_r).any():
        n = int((nan_o != nan_r).sum())
        return OutputCheck(name, math.inf, tol, f"NaN at {n} places that differ from the reference")
    inf_o, inf_r = np.isinf(out), np.isinf(ref)
    if (inf_o != inf_r).any() or (out[inf_r] != ref[inf_r]).any():
        return OutputCheck(name, math.inf, tol, "infinities differ from the reference")
    fin = ~(nan_r | inf_r)
    if not fin.any():
        return OutputCheck(name, 0.0, tol)
    r = np.abs(np.where(fin, ref, 0.0))
    diff = np.abs(np.subtract(out, ref, out=np.zeros_like(ref), where=fin))   # never inf - inf
    big = float(r.max())
    rms = math.sqrt(float((r * r).sum()) / int(fin.sum()))
    lo = max(min(floor * rms, big), SCALE_FLOOR)
    den = np.maximum(r, lo)
    if mag is not None:
        den = np.maximum(den, np.abs(np.asarray(mag, dtype=np.float64)).reshape(den.shape))
    e = diff / den
    i = int(np.argmax(e))
    return OutputCheck(name, float(e.reshape(-1)[i]), tol, at=_where(i, e.shape))


_TORCH_OK: list = []


def _have_torch() -> bool:
    if not _TORCH_OK:
        try:
            import torch  # noqa: F401
            _TORCH_OK.append(True)
        except ImportError:
            _TORCH_OK.append(False)
    return _TORCH_OK[0]


def _cpu_tensor(a: np.ndarray):
    """A float64 NumPy array as a CPU tensor sharing its memory (a copy only when it is read only)."""
    import torch
    if not a.flags.writeable:
        a = a.copy()
    return torch.from_numpy(a)


def check_outputs(k: ir.Kernel, backend: str, outs: Dict, refs: Dict, tol: float, magnitude=None,
                  tf32: bool = False, rounded=None):
    """Raise KernelMismatchError naming every output over ``tol``. ``magnitude``: a callable that
    returns the outputs of ``magnitude_kernel(k)`` on the same inputs; it is called only when an
    output fails without a NaN, infinity or shape difference, and that output is measured again
    against the magnitude of its sums' terms. ``rounded``: a callable returning the rounded run
    (reference.RoundedEvaluator) as NumPy arrays; for a kernel that computes in float32, an output over
    ``tol`` (no NaN, infinity or shape difference) that is within ``tol`` of the rounded run passes:
    the kernel computes the formula as a correct float32 kernel does, and the formula cancels.

    ``tol``: one number for every output, or {output name: tolerance} (``output_tolerances``: each
    output of a kernel with several outputs against its own bound). The element floor is each
    output's own too (``output_kernels``)."""
    bad = []
    keep = {} if bias_mode() != "off" and not getattr(k, "directed_rounding", False) else None
    for o in k.outputs:
        kp = keep.setdefault(o.name, {}) if keep is not None and o.dtype in _FLOAT_OUT else None
        c = compare(o.name, outs[o.name], refs[o.name], _tol_of(tol, o.name), _floor_of(k, o.name), _keep=kp)
        if not c.ok:
            bad.append(c)
    f32_math = not any(o.dtype == "float64" for o in k.outputs)
    if bad and rounded is not None and f32_math and not any(c.detail for c in bad):
        derived = rounded()            # (rounded run, sigma) per output, docs/TOLERANCE.md
        if derived is not None:
            still = []         # not ``keep``: that one holds the lean check's errors (check_lean below)
            for c in bad:
                dt = next(o.dtype for o in k.outputs if o.name == c.name)
                if not _within_derived(outs[c.name], refs[c.name], *derived[c.name], dtype=dt):
                    still.append(c)
            bad = still
    if bad and magnitude is not None and not any(c.detail for c in bad):
        mags = magnitude()
        if mags is not None:
            again = []
            for c in bad:
                c2 = compare(c.name, outs[c.name], refs[c.name], _tol_of(tol, c.name), _floor_of(k, c.name),
                             mags[c.name])
                if not c2.ok:
                    again.append(OutputCheck(c.name, c.error, c.tol,
                                             f"relative error {c.error:.3g} at element {c.at} > tolerance "
                                             f"{c.tol:.3g}, and {c2.error:.3g} at element {c2.at} against the "
                                             f"magnitude of its sums' terms", c.at))
            bad = again
    if bad:
        parts = []
        for c in bad:
            why = c.detail or (f"relative error {c.error:.3g} at element {c.at} > tolerance "
                               f"{c.tol:.3g}")
            parts.append(f"output {c.name}: {why}")
        raise KernelMismatchError(
            f"kernel {k.name!r} on {backend} does not match the float64 reference: "
            + "; ".join(parts)
            + f".\n{k.to_text()}\nThis is a bug in the Truestar code generator; the result was "
              f"not used. Set TRUESTAR_VERIFY=0 only to debug.")
    check_lean(k, backend, outs, refs, tol, magnitude, tf32, _errors=keep)


def split_product_epilogue(k: ir.Kernel):
    """(product kernel, epilogue kernel, product output, stored product buffer) of a contraction
    kernel whose other outputs are epilogues of its one product (the optimizer update in the weight
    gradient kernel, compiler/lower.py _wgrad_groups), or None.

    The fused kernel is checked as the separate kernels are: the product against its own float64
    sum, and the epilogue against a float64 reference that reads the product the kernel stored
    (the separate update kernel loads that same stored value). Checked as one formula, the
    reference recomputes the product in float64 and the epilogue amplifies its rounding: AdamW
    divides by the square root of the second moment, so the product's relative error (bounded by
    its sums' terms) becomes an error of the update that no bound of the update covers (a GPT step
    on an RTX 5060: 1.6e-4 against 5e-5, with bits equal to the separate kernels)."""
    prod = None
    for o in k.outputs:
        e = o.expr
        while isinstance(e, ir.Unary):
            e = e.x
        if isinstance(e, ir.Reduce):
            if prod is not None:
                return None
            prod = (o, e)
    if prod is None or len(k.outputs) < 2:
        return None
    o, red = prod
    buf = ir.Buffer(f"{o.name}__stored", tuple(a.size for a in o.axes), o.dtype)
    load = buf[tuple(o.axes)]
    rest = []
    for x in k.outputs:
        if x is o:
            continue
        e = ir.substitute_reduces(x.expr, lambda r: load if r == red else r)
        if ir.contains_reduce(e):
            return None                  # a reduction of its own: not an epilogue of the product
        rest.append(ir.Output(x.name, x.axes, e, x.dtype))
    return ir.Kernel(f"{k.name}:product", [o]), ir.Kernel(f"{k.name}:epilogue", rest), o.name, buf.name


def _tol_of(tol, name: str) -> float:
    return tol[name] if isinstance(tol, dict) else tol


def _tol_text(tol) -> str:
    if isinstance(tol, dict):
        return ", ".join(f"{n}: {t:.3g}" for n, t in tol.items())
    return f"{tol:.3g}"


def _floor_of(k: ir.Kernel, name: str) -> float:
    return element_floor(output_kernels(k)[name])


def _within_derived(out, ref, rounded, sigma, dtype: str = "float32") -> bool:
    """The verdict of docs/TOLERANCE.md for one output: every element within lambda sigma + |rounded - ref|
    + 1 ulp (+ 1e-3 u rms(ref)), and the RMS error within 2 times the RMS of sigma + ulp/2 +
    |rounded - ref|. NaN and infinity must match float64 exactly.

    The ulp is that of float32, or of the output's ``dtype`` when it is 16 bits: the rounded run
    stops at the float32 value, and storing it to a 16 bit output rounds once more. That rounding
    is what the fixed bar of a 16 bit kernel allows for; the derived bound must allow it too once
    the kernel rounds inside (``rnd``, ``rounded_dtypes``) and the formula cancels after it: a
    rotary backward ``rnd(dy * cos) + cat(...)`` whose terms nearly cancel is off from the float64
    formula by the inner rounding (in ``|rounded - ref|``) and by the store's (this ulp)."""
    o = to_host_f64(out).numpy() if hasattr(out, "detach") else np.asarray(out, dtype=np.float64)
    r = to_host_f64(ref).numpy() if hasattr(ref, "detach") else np.asarray(ref, dtype=np.float64)
    if o.shape != r.shape:
        return False
    fin = np.isfinite(r)
    if not np.array_equal(np.isfinite(o), fin) or not np.array_equal(np.isnan(o), np.isnan(r)):
        return False
    u = 2.0 ** -24
    a = np.abs(np.where(fin, r, 0.0))
    ulp = np.where(a > 0, np.spacing(a.astype(np.float32)).astype(np.float64), 2.0 ** -149)
    if dtype in ("bfloat16", "float16"):
        big = np.maximum(a, np.abs(np.where(fin, o, 0.0))).astype(np.float32)
        if dtype == "float16":
            with np.errstate(over="ignore"):
                u16 = np.nan_to_num(np.spacing(big.astype(np.float16)).astype(np.float64), nan=0.0, posinf=0.0)
        else:       # bfloat16 keeps float32's exponent and 16 fewer significand bits
            u16 = np.where(big > 0, np.spacing(big).astype(np.float64) * 2.0 ** 16, 2.0 ** -133)
        ulp = np.maximum(ulp, u16)
    rms_ref = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
    dr = np.abs(np.where(fin, rounded - r, 0.0))
    err = np.abs(np.where(fin, o - r, 0.0))
    from ..tolerance import element_lambda          # sigma from 8 runs: Student t, docs/TOLERANCE.md
    bound = element_lambda(8, int(fin.sum())) * sigma + dr + ulp + 1e-3 * u * rms_ref
    if np.any(err > bound):
        return False
    if err.size == 0:
        return True
    lim = 2.0 * float(np.sqrt(np.mean((sigma + ulp / 2 + dr) ** 2)))
    return float(np.sqrt(np.mean(err ** 2))) <= lim


_FLOAT_OUT = ("float64", "float32", "float16", "bfloat16")


def bias_mode() -> str:
    """'on' (default): a biased kernel raises KernelBiasError. 'warn': it warns. 'off': no test."""
    v = os.environ.get("TRUESTAR_VERIFY_BIAS", "on").strip().lower()
    if v in ("0", "off", "false", "no"):
        return "off"
    if v in ("warn", "warning"):
        return "warn"
    return "on"


def error_groupings(k: ir.Kernel, o: ir.Output) -> List[Tuple[int, ...]]:
    """The output dims each rounding of ``o`` is shared along, as sets of dims held fixed.

    Every node of the expression that rounds (an arithmetic op, a reduction, a load of a float64
    buffer into a lower precision kernel) depends on some of the output's axes; output elements that
    agree on those axes read the same rounded value, so their errors may be correlated. The lean
    test treats each such set as a grouping (docs/BIAS.md). Pure constant arithmetic (Const and Dim
    only) is left out: its single rounding is shared by every element and is what the effect floor
    allows for. A non constant node that depends on no output axis (a global sum broadcast to every
    element) gives the empty set: one group, so that output is never called biased."""
    prec = ir.lowest_precision([b.dtype for b in k.inputs] + [x.dtype for x in k.outputs] + rounded_dtypes(k))
    pos = {a: i for i, a in enumerate(o.axes)}
    data: Dict = {}

    def has_data(n) -> bool:
        if n not in data:
            if isinstance(n, (ir.Load, ir.Index, ir.Placeholder)):
                data[n] = True
            else:
                data[n] = any(has_data(c) for c in n.children())
        return data[n]

    out = {tuple(range(len(o.axes)))}
    for n in ir.walk(o.expr):
        if isinstance(n, (ir.Const, ir.Dim, ir.Index, ir.Placeholder)):
            continue
        if isinstance(n, ir.Load):
            if not (n.buffer.dtype == "float64" and prec != "float64"):
                continue    # a load in the kernel's precision (or a widening one) is exact
        elif isinstance(n, ir.Where) or (isinstance(n, ir.Unary) and n.op in ("neg", "abs", "not")):
            continue        # selects or flips a sign: no rounding of its own
        elif not has_data(n):
            continue        # constant arithmetic: covered by the effect floor
        out.add(tuple(sorted(pos[a] for a in ir.free_axes(n) if a in pos)))
    return sorted(out)


def _is_rounded_copy(out, ref, dtype: str, frac: float = 0.0) -> bool:
    """Every element of ``out`` (all but a fraction ``frac``: the float32 math before the rounding can
    cross a midpoint) equals its float64 reference rounded to nearest even in ``dtype``. A rounding
    that truncates or leans differs on about half of the elements."""
    import torch
    o = torch.as_tensor(out).detach().cpu().to(torch.float64)
    r = torch.as_tensor(ref).detach().cpu().to(torch.float64)
    if o.shape != r.shape:
        return False
    rr = r.to(getattr(torch, dtype)).to(torch.float64)
    same = (o == rr) | (torch.isnan(o) & torch.isnan(rr))
    return bool(same.all()) if frac == 0.0 else float((~same).float().mean()) <= frac


def check_lean(k: ir.Kernel, backend: str, outs: Dict, refs: Dict, tol: float, magnitude=None,
               tf32: bool = False, _errors=None) -> list:
    """The lean test (truestar.bias) on every float output of ``k``; raise KernelBiasError (or warn,
    by ``bias_mode``) naming every output whose errors lean. Returns the LeanResults.

    An output that leans is measured once more with each element's denominator raised to the
    magnitude of its sums' terms (``magnitude``, as in check_outputs): rounding in a sum scales with
    what it added, so a sum whose terms cancel (crafted inputs such as the order probe's, or a bias
    gradient behind batch norm) is judged in those units, and only a lean there is refused.

    ``tf32``: the kernel was compiled with allow_tf32. TF32 tensor cores on the GPUs measured here
    truncate float32 operands to 10 bits instead of rounding them, so a TF32 contraction leans
    toward zero by itself (docs/BIAS.md, measured 6.2e-4 on a positive 1024 long matmul). That is
    the precision the caller chose, not a code generator bug: it is reported once per kernel as a
    KernelBiasWarning with code TS966 and the kernel is not refused.

    ``_errors``: {output name: {w, ref, n}} from the size checks of check_outputs (the normalized
    errors of an output whose values are all finite); the lean test then starts from them instead
    of computing them again."""
    mode = bias_mode()
    if mode == "off" or getattr(k, "directed_rounding", False):
        # directed_rounding: the kernel holds a cast the program marked as leaning on purpose (the
        # neighbour search of truestar.train stochastic rounding); its size check above still runs
        return []
    from .. import bias as B
    results, memo = [], []
    for o in k.outputs:
        if o.dtype not in _FLOAT_OUT:
            continue
        pre = (_errors or {}).get(o.name) or {}
        if "w" in pre:
            r = B.lean_from_errors(o.name, pre["w"], pre["ref"], pre["n"], _tol_of(tol, o.name) * B.BIAS_FRACTION,
                                   error_groupings(k, o))
        else:
            r = B.lean_test(o.name, outs[o.name], refs[o.name], _tol_of(tol, o.name) * B.BIAS_FRACTION,
                            _floor_of(k, o.name), error_groupings(k, o))
        if r.biased and magnitude is not None:
            if not memo:
                memo.append(magnitude())
            mags = memo[0]
            if mags is not None and o.name in mags:
                r = B.lean_test(o.name, outs[o.name], refs[o.name], _tol_of(tol, o.name) * B.BIAS_FRACTION,
                                _floor_of(k, o.name), error_groupings(k, o), mag=mags[o.name])
                r.note = "measured against the magnitude of its sums' terms"
        if r.biased and o.dtype in ("float16", "bfloat16") and _is_rounded_copy(
                outs[o.name], refs[o.name], o.dtype, 0.0 if isinstance(o.expr, ir.Load) else 1e-3):
            # every element (a pure cast) or all but 0.1% (float32 math before the rounding can cross
            # a midpoint) is the round to nearest even of its float64 reference: the rounding is
            # correct and the lean is the data's (values just under midpoints, such as sums of two
            # bfloat16 numbers scaled by a batch norm's 1 / sqrt(1 + eps)). A truncating rounding
            # differs on about half of the elements and stays refused.
            r.note = ("lean of the data, not the rounding: the output is the round to nearest even of its "
                      "reference (" + r.describe() + ")")
            r.leans = []
        results.append(r)
    log = os.environ.get("TRUESTAR_BIAS_LOG", "").strip()
    if log:
        import json
        with open(log, "a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps({"kernel": k.name, "backend": backend, "tol": tol, **r.as_dict()}) + "\n")
    bad = [r for r in results if r.biased]
    if bad:
        msg = (f"kernel {k.name!r} on {backend}: errors against the float64 reference are within the "
               f"size tolerance {_tol_text(tol)} but lean one way (TS960): " + "; ".join(r.describe() for r in bad)
               + f".\n{k.to_text()}\nUnbiased round to nearest gives a mean error of zero up to the "
               f"stated noise; a lean adds up over training steps. The result was not used. "
               f"TRUESTAR_VERIFY_BIAS=warn reports it without refusing (docs/BIAS.md).")
        if tf32:
            if k.name not in _tf32_warned:
                _tf32_warned.add(k.name)
                import warnings
                warnings.warn(f"kernel {k.name!r} on {backend} (TS966, TF32): " + "; ".join(r.describe() for r in bad)
                              + ". TF32 operands are truncated to 10 bits on this GPU, so TF32 contractions lean "
                                "toward zero; compile without allow_tf32 where that matters (training). Not "
                                "refused (docs/BIAS.md).", KernelBiasWarning, stacklevel=3)
        elif mode == "warn":
            import warnings
            warnings.warn(msg, KernelBiasWarning, stacklevel=3)
        else:
            raise KernelBiasError(msg)
    return results


_tf32_warned: set = set()


def verify_mode() -> str:
    """'first' (default): check each compiled kernel on its first call per shape signature.
    'all': check every call. 'off': never (debugging only)."""
    v = os.environ.get("TRUESTAR_VERIFY", "first").strip().lower()
    if v in ("0", "off", "false", "no"):
        return "off"
    if v in ("all", "always", "2"):
        return "all"
    return "first"


_ROOM = threading.local()


def set_gpu_room(fn):
    """Install the rule that says whether a check of so many bytes fits on a GPU beside the program
    running there (``fn(nbytes, device) -> bool``, or None for no rule). The compiler installs its
    ``runtime.gpu_room`` around a call, so a kernel's first launch check follows the same headroom
    as the region and end to end checks. Returns the rule that was installed before."""
    prev = getattr(_ROOM, "fn", None)
    _ROOM.fn = fn
    return prev


def fits_gpu(nbytes: int, device) -> bool:
    fn = getattr(_ROOM, "fn", None)
    return True if fn is None else bool(fn(nbytes, device))


def verify_device() -> str:
    """Where the float64 reference of a GPU kernel runs. 'auto' (default): on the kernel's own
    CUDA device when the check is big enough to gain from it (reference.GPU_MIN_WORK), else the
    NumPy interpreter on the CPU. 'gpu': on the device for every CUDA kernel. 'cpu': always the
    NumPy interpreter, as before 2026-11-24. On the device, an op torch lacks in float64 falls back
    to the CPU for that op only. Either way the math, the tolerances and the schedule are the same."""
    v = os.environ.get("TRUESTAR_VERIFY_DEVICE", "auto").strip().lower()
    if v in ("cpu", "numpy", "host"):
        return "cpu"
    if v in ("gpu", "cuda", "device"):
        return "gpu"
    return "auto"


# ----------------------------------------------------------------------------- Windows commit guard
#
# On Windows the CPU allocator of torch 2.11 (c10.dll) does not always report that the system is out
# of commit memory: for blocks of about 16 to 200 MB its segment commit fails and it writes to the
# segment anyway, so the process dies with an access violation (0xC0000005 at c10.dll+0x8EC04, the
# fault of the 94M Llama step and of the SmolLM2-360M serve warm up on a 16 GB laptop; smaller and
# larger blocks raise RuntimeError as they should). Reproduced with nothing but torch under a job
# object memory limit (tests/test_commit_guard.py). Verification is what allocates such blocks by
# the hundred (float64 copies of weights and activations on the host), so it asks first.

COMMIT_RESERVE_MB = 768     # TRUESTAR_VERIFY_COMMIT_RESERVE_MB: commit left free; above the faulting sizes
COMMIT_MIN_BYTES = 1 << 22  # smaller allocations are not asked about
_job_limit = None           # this process's job object commit limit in bytes (0: none), read once


def commit_available():
    """Bytes this process can still commit on Windows: what the system has left (RAM plus page file)
    and what the job object of the process allows. None on other systems."""
    global _job_limit
    import sys
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32")
    try:
        class Status(ctypes.Structure):
            _fields_ = [("length", w.DWORD), ("load", w.DWORD)] + [
                (n, ctypes.c_uint64) for n in ("phys", "phys_free", "commit", "commit_free", "virt", "virt_free",
                                               "ext")]
        st = Status()
        st.length = ctypes.sizeof(st)
        if not k.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        free = int(st.commit_free)
        if _job_limit is None:
            class Limits(ctypes.Structure):
                _fields_ = [("t", ctypes.c_int64 * 2), ("flags", w.DWORD), ("ws", ctypes.c_size_t * 2),
                            ("active", w.DWORD), ("affinity", ctypes.c_size_t), ("cls", w.DWORD * 2),
                            ("io", ctypes.c_uint64 * 6), ("process", ctypes.c_size_t), ("job", ctypes.c_size_t),
                            ("peaks", ctypes.c_size_t * 2)]
            lim = Limits()
            k.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD,
                                                    ctypes.c_void_p]
            ok = k.QueryInformationJobObject(None, 9, ctypes.byref(lim), ctypes.sizeof(lim), None)
            _job_limit = int(lim.process) if ok and lim.flags & 0x100 else 0
        if _job_limit:
            class Counters(ctypes.Structure):
                _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("sizes", ctypes.c_size_t * 8)]
            c = Counters()
            c.cb = ctypes.sizeof(c)
            k.GetCurrentProcess.restype = w.HANDLE
            k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
            if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
                free = min(free, max(0, _job_limit - int(c.sizes[6])))      # PagefileUsage: committed bytes
        return free
    except Exception:  # noqa: BLE001 (no answer: no guard)
        return None


def commit_guard(nbytes: int) -> None:
    """Raise VerifyMemoryError ([TS1650]) when a host allocation of ``nbytes`` for a float64 check would
    leave less than the commit reserve (Windows only, see above). The allocator commits up to 1.4 times
    what is asked (measured), counted here as 1.5."""
    if nbytes < COMMIT_MIN_BYTES:
        return
    free = commit_available()
    if free is None:
        return
    import os
    try:
        reserve = int(float(os.environ.get("TRUESTAR_VERIFY_COMMIT_RESERVE_MB", COMMIT_RESERVE_MB)) * 2 ** 20)
    except ValueError:
        reserve = COMMIT_RESERVE_MB * 2 ** 20
    if reserve and free - nbytes * 3 // 2 < reserve:
        from ..tolerance import _MEMORY_HELP, VerifyMemoryError
        raise VerifyMemoryError(
            f"float64 verification stopped before Windows runs out of commit memory (RAM plus page file): "
            f"{free / 2 ** 30:.2f} GB left to commit, {nbytes / 2 ** 30:.2f} GB more needed, reserve "
            f"{reserve / 2 ** 30:.2f} GB (TRUESTAR_VERIFY_COMMIT_RESERVE_MB). Past this point the CPU "
            f"allocator faults instead of raising. A larger page file also helps. {_MEMORY_HELP}", nbytes, free)


def to_host_f64(t):
    """A tensor as float64 on the CPU, for the reference and the comparison. An MPS tensor is copied
    to the CPU first and widened there: on torch 2.14.1 the combined device and dtype copy
    ``t.to("cpu", torch.float64)`` from MPS gave values no float32 can hold (docs/METAL.md)."""
    import torch
    t = t.detach()
    if t.device.type == "mps":
        return t.cpu().to(torch.float64)
    if t.device.type != "cpu" or t.dtype != torch.float64:
        commit_guard(t.numel() * 8)
    return t.to("cpu", torch.float64)


def to_device(t, device, dtype=None):
    """``t.to(device, dtype)``, in two steps when MPS is on either side (the cast on the CPU side
    of the copy), never one combined device and dtype copy; see to_host_f64."""
    import torch
    dev = torch.device(device)
    if dev.type != "mps" and t.device.type != "mps":
        return t.to(dev, dtype) if dtype is not None else t.to(dev)
    if dtype is None or t.dtype == dtype:
        return t.to(dev)
    if t.device.type == "mps":
        return t.to(dtype).to(dev) if dev.type == "mps" else t.to(dev).to(dtype)
    return t.to(dtype).to(dev)


# ----------------------------------------------------------------------------- streamed check (G19)

STREAM_PASSES = 3   # the float64 reference is computed this many times, a block at a time


def stream_block_elements(k: ir.Kernel, inputs: Dict, device) -> int:
    """The largest reference block (peak elements, a power of two from reference.GPU_CHUNK_ELEMENTS
    down to 2**16) whose streamed check fits beside the program on ``device`` (``fits_gpu``), or 0.
    The working set: the non floating inputs in float64 (floating ones stay in their dtype) and
    about 12 float64 values of the block's peak size (the block's intermediates, the reference
    block, the output block widened, masks, errors)."""
    from . import reference
    fixed = 0
    for v in inputs.values():
        if hasattr(v, "is_floating_point") and not v.is_floating_point():
            fixed += 8 * int(v.numel())
    n = reference.GPU_CHUNK_ELEMENTS
    while n >= 1 << 16:
        if fits_gpu(fixed + 12 * 8 * n, device):
            return n
        n //= 2
    return 0


def check_streamed(k: ir.Kernel, outs: Dict, inputs: Dict, device, tol, max_elements: int,
                   lean: bool = True) -> bool:
    """The size check and the lean test of every output of ``k`` with its float64 reference made a
    block at a time on ``device`` (reference.reference_blocks, floating inputs widened per loaded
    window) and never held whole: one pass gives the rms, the largest reference and the NaN and
    infinity agreement, one the worst relative error, the mean error and the group sums of the
    groupings whose groups span blocks, one the residuals of the groupings each block holds whole.

    True: every output passes both, by the rules of compare_numpy and bias.lean_test (sums added
    block by block, so a floor or a variance can differ in its last bits). False: an output fails
    or the test cannot decide (a NaN or infinity difference, an error over its tolerance, a lean, a
    grouping too large to hold); the caller then runs the whole check, whose magnitude, derived and
    rounding rules decide. A pass here is never a looser verdict than the whole check's."""
    import torch
    from . import reference
    from .. import bias as B
    env = reference.bind_sizes(k, {n: tuple(v.shape) for n, v in inputs.items()})
    ev = reference.device_inputs(inputs, device, lazy=True)
    do_lean = lean and bias_mode() != "off" and not getattr(k, "directed_rounding", False)
    for o in k.outputs:
        out = outs[o.name]
        tol_o, floor_o = _tol_of(tol, o.name), _floor_of(k, o.name)

        def blocks():
            for sl, r in reference.reference_blocks(o, ev, env, device, max_elements, lazy=True):
                ob = out if sl is None else out[sl]
                yield sl, ob.detach().to(device, torch.float64), r
        shape = tuple(out.shape)
        if shape != tuple(reference.size_of(a.size, env) for a in o.axes):
            return False
        nd = len(shape)
        # pass 1: NaN and infinity agreement, the rms and largest |ref| of each test
        cnt = n_l = 0
        sumsq = sumsq_l = big = big_l = 0.0
        for _, ob, r in blocks():
            if bool((ob.isnan() != r.isnan()).any()):
                return False
            inf_r = r.isinf()
            if bool((ob.isinf() != inf_r).any()) or bool((ob[inf_r] != r[inf_r]).any()):
                return False
            a = r[~(r.isnan() | inf_r)].abs()
            if a.numel():
                cnt += a.numel()
                sumsq += float((a * a).sum())
                big = max(big, float(a.max()))
            fin = torch.isfinite(r) & torch.isfinite(ob)
            al = torch.abs(torch.where(fin, r, 0.0))
            n_l += int(fin.sum())
            sumsq_l += float((al * al).sum())
            big_l = max(big_l, float(al.max())) if al.numel() else big_l
        if not cnt:
            continue
        low = max(min(floor_o * math.sqrt(sumsq / cnt), big), SCALE_FLOOR)
        lean_o = do_lean and o.dtype in _FLOAT_OUT and n_l >= 2 and nd > 0
        if lean_o:
            lo_den = max(min(floor_o * math.sqrt(sumsq_l / n_l), big_l), B.DEN_FLOOR)
            gl = sorted({tuple(sorted(set(int(d) for d in g))) for g in error_groupings(k, o)} | {tuple(range(nd))})
            lead = set()
            whole_block = True

        def vm(ob, r):
            fin = torch.isfinite(r) & torch.isfinite(ob)
            den = torch.clamp(torch.abs(torch.where(fin, r, 0.0)), min=lo_den)
            w = torch.where(fin, ob - r, 0.0) / den
            return torch.stack([w, w * torch.sign(r.nan_to_num(0.0, 0.0, 0.0))]), fin.to(torch.float64)
        # pass 2: the worst relative error; the lean test's mean and spanning group sums
        worst = 0.0
        tot = torch.zeros(2, dtype=torch.float64, device=device)
        acc = {}
        for sl, ob, r in blocks():
            fin = ~(r.isnan() | r.isinf())
            r0 = torch.where(fin, r, torch.zeros_like(r))
            e = torch.where(fin, ob - r0, torch.zeros_like(r)).abs() / torch.clamp(r0.abs(), min=low)
            worst = max(worst, float(e.max()))
            if worst > tol_o:
                return False
            if not lean_o:
                continue
            if sl is not None and whole_block:
                whole_block = False
                lead = set(range(len(sl)))
            v, m = vm(ob, r)
            tot += v.reshape(2, -1).sum(dim=1)
            for dims in gl:
                if not dims or lead <= set(dims):
                    continue        # one group, or groups each block holds whole: pass 3
                others = tuple(d for d in range(nd) if d not in dims)
                S = v.sum(dim=tuple(d + 1 for d in others), keepdim=True)
                ng = m.sum(dim=others, keepdim=True)
                if dims not in acc:
                    size = 1
                    for d in dims:
                        size *= shape[d]
                    if 2 * size > (1 << 25):
                        return False                # a grouping too large to hold: the whole check
                    gshape = tuple(shape[d] if d in dims else 1 for d in range(nd))
                    acc[dims] = [torch.zeros((2,) + gshape, dtype=torch.float64, device=device),
                                 torch.zeros(gshape, dtype=torch.float64, device=device)]
                idx = tuple((sl[d] if (sl is not None and d < len(sl)) else slice(None)) if d in dims
                            else slice(None) for d in range(nd))
                acc[dims][0][(slice(None),) + idx] += S
                acc[dims][1][idx] += ng
        if not lean_o:
            continue
        b = tot / n_l
        part = {}

        def add(dims, S, ng):
            S, ng = S.reshape(2, -1), ng.reshape(-1)
            keep = ng > 0
            S, ng = S[:, keep], ng[keep]
            resid = S - b.reshape(2, 1) * ng.reshape(1, -1)
            g, rss = part.get(dims, (0, 0.0))
            part[dims] = (g + int(keep.sum()), rss + (resid * resid).sum(dim=1))
        for dims, (S, ng) in acc.items():
            add(dims, S, ng)
        within = [g for g in gl if g and g not in acc]
        if within:          # pass 3
            for _, ob, r in blocks():
                v, m = vm(ob, r)
                for dims in within:
                    others = tuple(d for d in range(nd) if d not in dims)
                    add(dims, v.sum(dim=tuple(d + 1 for d in others)) if others else v,
                        m.sum(dim=others) if others else m)
        floor_eff = tol_o * B.BIAS_FRACTION
        for k2 in range(2):
            if abs(float(b[k2])) <= floor_eff:
                continue
            for dims in gl:
                G, rss = part.get(dims, (1, None))
                p = 1.0 if G < 2 else B._t_stats(b, rss, G, n_l)[k2][1]
                if p >= B.ALPHA:
                    break           # the deciding grouping (largest p) does not fire
            else:
                return False        # every grouping significant and the effect over the floor: a lean
    return True
