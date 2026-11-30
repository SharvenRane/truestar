"""Lumen's own float32 GEMM as one more implementation of a float32 contraction kernel.

Triton's IEEE float32 ``tl.dot`` runs on the FMA units from a generic block layout, and in strict
float32 the contractions are most of a transformer layer's time. So for a contraction kernel whose
epilogue the Lumen GEMM (``lumen/gemm_f32.py``) can apply itself, the launch config ``{"LIB": 1}``
runs it as one Lumen launch with the epilogue fused:

=====================================  =============================================
kernel IR output expression            Lumen epilogue
=====================================  =============================================
``sum[k](A * B)``                      none
``sum[k](A * B) + bias[n]``            ``(acc + bias[j])``
``maximum(sum + bias[n], 0)``          ``relu((acc + bias[j]))``
``R + sum``                            ``(acc + res[i, j])``
``R + (sum + bias[n])``                ``((acc + bias[j]) + res[i, j])``
``gelu_tanh(sum + bias[n])``           ``gelu_tanh((acc + bias[j]))`` (GELU_TANH)
=====================================  =============================================

``gelu_tanh`` is any expression of the one value ``sum + bias[n]`` that equals the tanh
approximation of GELU, ``0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))``: the expression is
evaluated in float64 at 129 points over [-12, 12] (and at 0) and must agree with that formula to
1e-12 relative. Lumen computes it as its declared IEEE function GELU_TANH. Either way the launch is
a config like any other: checked against the float64 reference at its first call per shape signature.

A and B must be plain loads (B viewable as a ``[K, N]`` matrix; A is copied into row order when its
strides do not allow a view, and the duel then times the copy too), and the output's axes must be the
rows then N. Anything else keeps the Triton kernel; so do operands Lumen does not take (K or N not a
multiple of 4, strides, alignment).

Whether it runs is measured, not assumed: the first launch of each shape bucket times the Triton
config against this one and keeps the faster (``CompiledKernel._choose_config``); the choice is
cached with the tuned configs. Like every launch config it is a different binary, so it is checked
against the float64 reference on its first call at every new shape signature. The cuBLAS call that
used to fill this slot (its TEMPORARY switch) was removed in wt/gemm32 once Lumen's GEMM measured at
parity or better on the float32 MLP and Llama rows (reports/gemm32.md).

Precision: only float32 kernels, and only when PyTorch's float32 matmul precision at the call is
the one the kernel was compiled for (strict IEEE or TF32); otherwise the Triton launch runs.
Deterministic kernels do not take the slot (library_form): their order is Triton's pinned one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .ir import Axis, Binary, Const, Load, Reduce


@dataclass(frozen=True)
class LibForm:
    a: str                      # canonical buffer name of the left factor
    a_axes: Tuple[Axis, ...]    # its index axes, in buffer dim order
    b: str
    b_axes: Tuple[Axis, ...]
    rows: Tuple[Axis, ...]      # output row axes (folded batch axes, then m)
    n: Axis
    k: Axis
    bias: Optional[str] = None  # [N] vector added to every row
    res: Optional[str] = None   # [rows..., N] matrix added (same axes as the output)
    relu: bool = False
    gelu: bool = False          # the tanh approximation of GELU of (sum + bias)


def _plain(e, want: set) -> Optional[Tuple[str, Tuple[Axis, ...]]]:
    if not isinstance(e, Load):
        return None
    idx = tuple(e.index)
    if not all(isinstance(a, Axis) for a in idx) or len(set(idx)) != len(idx) or set(idx) != want:
        return None
    return e.buffer.name, idx


def _is_zero(e) -> bool:
    return isinstance(e, Const) and float(e.value) == 0.0


_PROBE = None


def _probe_points():
    global _PROBE
    if _PROBE is None:
        import numpy as np
        _PROBE = np.concatenate([np.linspace(-12.0, 12.0, 129), [0.0, 1e-3, -1e-3, 0.5, -0.5]])
    return _PROBE


def _eval(e, x):
    """float64 value of an expression of the placeholder ``x`` alone (numpy array), or None."""
    import math
    import numpy as np
    from .ir import Placeholder, Unary
    if isinstance(e, Placeholder):
        return x
    if isinstance(e, Const):
        return np.full_like(x, float(e.value))
    if isinstance(e, Unary):
        v = _eval(e.x, x)
        if v is None:
            return None
        fns = {"neg": np.negative, "exp": np.exp, "tanh": np.tanh, "abs": np.abs, "sqrt": np.sqrt,
               "sigmoid": lambda t: 1.0 / (1.0 + np.exp(-t)), "expm1": np.expm1,
               "erf": np.vectorize(math.erf)}
        f = fns.get(e.op)
        return None if f is None else f(v)
    if isinstance(e, Binary):
        a, b = _eval(e.a, x), _eval(e.b, x)
        if a is None or b is None:
            return None
        fns = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
               "maximum": np.maximum, "minimum": np.minimum}
        f = fns.get(e.op)
        return None if f is None else f(a, b)
    return None


def _gelu_tanh_of(e, is_red) -> Optional[object]:
    """The argument s of ``e = gelu_tanh(s)``, where s is the reduction or the reduction plus one
    other term, or None."""
    import numpy as np
    from .ir import Placeholder, contains_reduce, substitute, walk
    cands = [n for n in walk(e) if is_red(n) or
             (isinstance(n, Binary) and n.op == "add" and (is_red(n.a) or is_red(n.b)))]
    x = _probe_points()
    want = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
    for c in reversed(cands):          # the largest candidate first (post order: parents last)
        f = substitute(e, {c: Placeholder("library_gelu_x")})
        if contains_reduce(f) or any(isinstance(n, Load) for n in walk(f)):
            continue
        with np.errstate(all="ignore"):
            got = _eval(f, x)
        if got is None or not np.all(np.isfinite(got)):
            continue
        if float(np.max(np.abs(got - want) / (1.0 + np.abs(want)))) <= 1e-12:
            return c
    return None


def library_form(k, p) -> Optional[LibForm]:
    """The library slot form of contraction kernel ``k`` (canonical) with plan ``p``, or None."""
    # deterministic mode keeps every launch on Truestar's Triton kernels (the slot's choice is timed);
    # every contraction walks K as that mode does (p.deterministic), so the mode is read from det_mode
    if p.kind != "contraction" or p.batch or getattr(p, "det_mode", getattr(p, "deterministic", False)):
        return None
    if len(k.outputs) != 1:
        return None
    o = k.outputs[0]
    rows = tuple(p.fold) + (p.m,)
    if tuple(o.axes) != rows + (p.n,) or o.dtype != "float32":
        return None
    a = _plain(p.a, set(rows) | {p.k})
    b = _plain(p.b, {p.k, p.n})
    if a is None or b is None or a[0] == b[0]:
        return None
    for buf in (a[0], b[0]):
        if next(x for x in k.inputs if x.name == buf).dtype != "float32":
            return None
    red = p.red
    e = o.expr
    relu = gelu = False
    if isinstance(e, Binary) and e.op == "maximum" and _is_zero(e.b):
        relu, e = True, e.a
    from .ir import to_text
    rt = to_text(red)
    is_red = lambda t: isinstance(t, Reduce) and (t is red or to_text(t) == rt)  # noqa: E731
    if not relu and not (isinstance(e, Reduce) or (isinstance(e, Binary) and e.op == "add")):
        arg = _gelu_tanh_of(e, is_red)
        if arg is None:
            return None
        gelu, e = True, arg
    res = bias = None

    def split_add(x):
        if isinstance(x, Binary) and x.op == "add":
            return [x.a, x.b]
        return [x]
    terms = []
    for t in split_add(e):
        terms += split_add(t) if not isinstance(t, Reduce) else [t]
    if sum(1 for t in terms if is_red(t)) != 1:
        return None
    for t in terms:
        if is_red(t):
            continue
        v = _plain(t, {p.n})
        if v is not None and len(v[1]) == 1 and bias is None:
            bias = v[0]
            continue
        r = _plain(t, set(o.axes))
        if r is not None and r[1] == tuple(o.axes) and res is None:
            res = r[0]
            continue
        return None
    if relu and res is not None:
        return None
    if gelu and (res is not None or bias is None):
        return None
    if len(terms) > 3:
        return None
    return LibForm(a[0], a[1], b[0], b[1], rows, p.n, p.k, bias, res, relu, gelu)


def _matrix(t, axes: Tuple[Axis, ...], order: Tuple[Axis, ...], last: Axis):
    """t (indexed by ``axes``) as a 2D view [prod(order) , size(last)] without a copy, or None."""
    perm = [axes.index(a) for a in order] + [axes.index(last)]
    v = t.permute(perm)
    rows = 1
    for d in v.shape[:-1]:
        rows *= int(d)
    shape, strides = list(v.shape[:-1]), list(v.stride()[:-1])
    # merge the leading dims: each must step by the next one's extent times its stride
    st = None
    for d in range(len(shape) - 1, -1, -1):
        if shape[d] == 1:
            continue
        if st is None:
            st, span = strides[d], shape[d] * strides[d]
        elif strides[d] != span:
            return None
        else:
            span = shape[d] * strides[d]
    st = 1 if st is None else st
    return t.as_strided((rows, int(v.shape[-1])), (st if rows > 1 else 1, v.stride()[-1]), t.storage_offset())


def views(form: LibForm, by_canon: Dict[str, object]):
    """(A [rows, K], B [K, N]) of the input tensors: views where the strides allow, else a copy
    of the left factor in row order (an attention projection on [T, B, C] activations whose rows
    are not one stride apart). The copy is part of what the duel times."""
    t = by_canon[form.a]
    A = _matrix(t, form.a_axes, form.rows, form.k)
    if A is None:
        perm = [form.a_axes.index(a) for a in form.rows] + [form.a_axes.index(form.k)]
        v = t.permute(perm)
        A = v.reshape(-1, v.shape[-1])
    B = _matrix(by_canon[form.b], form.b_axes, (form.k,), form.n)
    if B is None:
        return None
    return A, B


def views_of_signature(form: LibForm, by_canon: Dict[str, object], launch):
    """``views(form, by_canon)`` for one input signature of the kernel layer (``launch`` has a
    ``lib_geom`` attribute). The views' sizes and strides follow from the inputs' shapes and strides
    alone, so they are found once per signature; later calls build the same two views with one
    ``as_strided`` each (only the storage offsets are read again). A left factor that needs a copy
    (``lib_geom`` False) takes ``views`` every call."""
    g = launch.lib_geom
    if g:
        sa, ta, sb, tb = g
        a, b = by_canon[form.a], by_canon[form.b]
        return a.as_strided(sa, ta, a.storage_offset()), b.as_strided(sb, tb, b.storage_offset())
    mats = views(form, by_canon)
    if g is None and mats is not None:
        viewed = _matrix(by_canon[form.a], form.a_axes, form.rows, form.k) is not None
        A, B = mats
        launch.lib_geom = (tuple(A.shape), A.stride(), tuple(B.shape), B.stride()) if viewed else False
    return mats


def run(form: LibForm, by_canon: Dict[str, object], out, mats=None, reserve: int = 0):
    """Compute the kernel's output into ``out`` (contiguous, the output's shape) on Lumen's GEMM and
    return ``out``; return None, ``out`` untouched, where Lumen does not take the operands (the
    caller then runs the Triton launch). ``reserve``: float32 elements of the step's workspace
    (``reserve_elems``), allocated here whatever Lumen uses of it, so the memory plan holds
    whichever side of the duel runs."""
    A, B = views(form, by_canon) if mats is None else mats
    o2 = out.view(A.shape[0], B.shape[1])
    bias = by_canon[form.bias] if form.bias else None
    R2 = None
    if form.res is not None:
        R = by_canon[form.res]
        if R.is_contiguous():
            R2 = R.view(A.shape[0], B.shape[1])
        else:
            R2 = R.reshape(A.shape[0], B.shape[1])
    ws = None
    if reserve:
        import torch
        ws = torch.empty(reserve, dtype=torch.float32, device=out.device)
    if _lumen(A, B, o2, bias, R2, form.relu, form.gelu, ws):
        return out
    # Lumen refused this call's operands. Where only their placement is the reason (a base not 16
    # bytes aligned, as a row slice of a larger tensor is), the slot still runs Lumen on aligned
    # copies: the Triton launch would give other bits, so a row's bits would follow where its
    # memory happened to be allocated (tests/test_batch_invariance.py). The copies of A, the bias
    # and the residual sit in the step's reservation after Lumen's split partials (reserve_elems
    # counts them); a misaligned weight gets a buffer of its own.
    re = _realigned(A, B, bias, R2, ws, lumen_workspace_elems(A, B, torch_precision_is(True)))
    if re is None:
        return None
    A2, B2, b2, R3 = re
    return out if _lumen(A2, B2, o2, b2, R3, form.relu, form.gelu, ws) else None


def _misaligned(t, align: int) -> bool:
    return t is not None and t.numel() > 0 and t.data_ptr() % align != 0


def _realigned(A, B, bias, R2, ws, skip: int):
    """(A, B, bias, residual) with every operand Lumen needs aligned copied to an aligned place,
    the same shape and strides (so the same layout and the same launch), or None when every operand
    already is aligned (the refusal has another reason)."""
    import torch
    need = [(A, 16), (B, 16), (bias, 4), (R2, 4)]
    if not any(_misaligned(t, a) for t, a in need):
        return None
    pos = [_pad4(skip)]

    def place(t, align):
        if not _misaligned(t, align):
            return t
        n = _span(t)
        if ws is not None and t is not B and t.dtype == ws.dtype and pos[0] + n <= ws.numel():
            base = ws.view(-1)[pos[0]: pos[0] + n]       # 16 byte aligned: offsets are multiples of 4
            pos[0] += _pad4(n)
        else:
            base = torch.empty(n, dtype=t.dtype, device=t.device)
        c = base.as_strided(tuple(t.shape), tuple(t.stride()), 0)
        c.copy_(t)
        return c
    return place(A, 16), place(B, 16), place(bias, 4), place(R2, 4)


def _span(t) -> int:
    """Elements a tensor's strides reach from its first element (its storage span)."""
    if t.numel() == 0:
        return 0
    return 1 + sum((d - 1) * abs(st) for d, st in zip(t.shape, t.stride()))


def _pad4(n: int) -> int:
    return -(-int(n) // 4) * 4


def lumen_workspace_elems(A, B, tf32: bool) -> int:
    """float32 elements Lumen's GEMM writes as split partials for these operands (0: no split)."""
    from ..lumen import gemm_f32
    if tf32:
        return 0
    return gemm_f32.split_workspace_elems(int(A.shape[0]), int(B.shape[1]), int(A.shape[1]),
                                          gemm_f32.a_layout_of(A))


def reserve_elems(A, B, tf32: bool, triton_ws: int) -> int:
    """The workspace of a library slot step, known from the shapes alone: the larger of Lumen's
    split partials and the Triton launch's workspace, whichever side the duel picks."""
    return max(int(triton_ws), _pad4(lumen_workspace_elems(A, B, tf32)) + realign_elems(A, B))


def realign_elems(A, B) -> int:
    """float32 elements of the aligned copies ``run`` may place in the reservation: the left factor,
    the bias and the residual (a misaligned weight gets a buffer of its own)."""
    M, N = int(A.shape[0]), int(B.shape[1])
    return _pad4(_span(A)) + _pad4(N) + _pad4(M * N)


def _lumen(A, B, o2, bias, R2, relu: bool, gelu: bool = False, workspace=None) -> bool:
    """Compute the form on Lumen's own float32 GEMM with the fused epilogue (lumen/gemm_f32.py).
    Strict IEEE float32 in a declared order unless PyTorch's float32 matmul precision is TF32
    now, which callers have already matched to the precision the kernel was compiled for; so TF32
    runs only where the program asked for it. Returns False when the operands are outside what
    the Lumen kernels take (not CUDA, strides, alignment, K or N not a multiple of 4)."""
    if A.device.type != "cuda":
        return False
    from ..lumen import gemm_f32
    from ..lumen.errors import LumenError
    if B.shape[1] == 1 or B.stride(1) == 1:
        Bm, layout = B, "kn"
    elif B.stride(0) == 1:
        Bm, layout = B.t(), "nk"
    else:
        return False
    try:
        gemm_f32.matmul(A, Bm, b_layout=layout,
                        precision="tf32" if torch_precision_is(True) else "strict",
                        bias=bias, residual=R2, relu=bool(relu), gelu=bool(gelu), out=o2,
                        workspace=workspace)
    except LumenError:
        return False
    return True


def _lumen_requested() -> bool:
    """TRUESTAR_LUMEN=1 (kernel/compiler._call_env reads it once per program call)."""
    import os
    return os.environ.get("TRUESTAR_LUMEN", "0") == "1"


def torch_precision_is(tf32: bool) -> bool:
    """True when PyTorch's float32 matmul precision right now is TF32 exactly when ``tf32``."""
    import torch
    getter = getattr(torch._C, "_get_fp32_precision_getter", None)
    if getter is not None:
        try:
            return (getter("cuda", "matmul") == "tf32") == bool(tf32)
        except RuntimeError:
            pass
    try:
        return bool(torch.backends.cuda.matmul.allow_tf32) == bool(tf32)
    except RuntimeError:
        return False
