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

Whether it runs is a fixed rule, never a timing (``covers``, since 2026-12-03, R21-H4): Lumen
whenever it takes the call's operands (shapes, strides, dtypes; a misaligned base is copied), the
Triton launch otherwise. The two sides give different bits, so a timed choice made a program's bits
follow its tune cache: until 2026-12-03 the first launch of each weight timed the two and the tune
cache kept the winner. Nothing about the route is read from the tune cache now. Like every launch
config it is a different binary, so it is checked against the float64 reference on its first call
at every new shape signature. The cuBLAS call that
used to fill this slot (its TEMPORARY switch) was removed in a development branch once Lumen's GEMM measured at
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
    """A kernel recognized as a library GEMM: the factors and their axes, the row, column and summed
    axes, and the epilogue (bias, residual, ReLU or tanh GELU).
    """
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
    # (None, B) where the left factor needs a row order copy: ``run`` writes it into the step's
    # reservation (2026-11-30: a fresh copy beside the reservation put a linear step 64 KiB above its
    # memory plan, TinyLM in_proj at B 8)
    B = _matrix(by_canon[form.b], form.b_axes, (form.k,), form.n)
    if B is None:
        return None
    A = _matrix(by_canon[form.a], form.a_axes, form.rows, form.k)
    if g is None:
        launch.lib_geom = (tuple(A.shape), A.stride(), tuple(B.shape), B.stride()) if A is not None else False
    return A, B


def _row_copy(form: LibForm, by_canon: Dict[str, object], ws, skip: int):
    """The left factor [rows, K] copied in row order (as ``views`` does) into ``ws`` from float32
    element ``skip`` on, and the next free element; a buffer of its own when ``ws`` has no room or
    another dtype. The same values either way."""
    t = by_canon[form.a]
    perm = [form.a_axes.index(a) for a in form.rows] + [form.a_axes.index(form.k)]
    v = t.permute(perm)
    n = v.numel()
    if ws is not None and v.dtype == ws.dtype and skip + n <= ws.numel():
        dst = ws.view(-1)[skip: skip + n].view(v.shape)
        dst.copy_(v)
        return dst.view(-1, v.shape[-1]), skip + _pad4(n)
    return v.reshape(-1, v.shape[-1]), skip


def run(form: LibForm, by_canon: Dict[str, object], out, mats=None, reserve: int = 0):
    """Compute the kernel's output into ``out`` (contiguous, the output's shape) on Lumen's GEMM and
    return ``out``; return None, ``out`` untouched, where Lumen does not take the operands (the
    caller then runs the Triton launch). ``reserve``: float32 elements of the step's workspace
    (``reserve_elems``), the memory plan's upper bound for whichever side of the duel runs. Lumen's
    side allocates only its split partials (none for a one pass GEMM); the aligned copies of a
    refused call get buffers of their own when they are made. Allocating the whole reservation on
    every call held the room of a 64 MiB copy of the left factor that an aligned call never makes
    (2026-12-01: an encoder layer's first call capped at 1.2x eager's steady peak ran out of GPU
    memory on an 82 MiB reservation, tests/test_memory_rows.py). The split order is fixed by the
    shapes (lumen/gemm_f32.py), so the bits do not depend on the workspace's size."""
    A, B = views(form, by_canon) if mats is None else mats
    import torch
    if _km_copy(A):          # a buffer of its own (call_elems counts it), always 16 byte aligned
        A = A.contiguous()
    ws = None
    skip = split = 0
    if A is None:       # views_of_signature: the left factor is copied into the workspace, after
        t = by_canon[form.a]    # Lumen's split partials
        rows = 1
        for a in form.rows:
            rows *= int(t.shape[form.a_axes.index(a)])
        shape_a = torch.empty((rows, int(B.shape[0])), dtype=t.dtype, device="meta")
        split = _pad4(lumen_workspace_elems(shape_a, B, torch_precision_is(True))) if reserve else 0
        if reserve:
            ws = torch.empty(split + _pad4(rows * int(B.shape[0])), dtype=torch.float32, device=out.device)
        A, skip = _row_copy(form, by_canon, ws, split)
    elif reserve:
        split = _pad4(lumen_workspace_elems(A, B, torch_precision_is(True)))
        if split:
            ws = torch.empty(split, dtype=torch.float32, device=out.device)
    o2 = out.view(A.shape[0], B.shape[1])
    bias = by_canon[form.bias] if form.bias else None
    R2 = None
    if form.res is not None:
        R = by_canon[form.res]
        if R.is_contiguous():
            R2 = R.view(A.shape[0], B.shape[1])
        else:
            R2 = R.reshape(A.shape[0], B.shape[1])
    if _lumen(A, B, o2, bias, R2, form.relu, form.gelu, ws):
        return out
    # Lumen refused this call's operands. Where only their placement is the reason (a base not 16
    # bytes aligned, as a row slice of a larger tensor is), the slot still runs Lumen on aligned
    # copies: the Triton launch would give other bits, so a row's bits would follow where its
    # memory happened to be allocated (tests/test_batch_invariance.py). The copies of A, the bias
    # and the residual get buffers of their own when they are made (the plan's reservation,
    # reserve_elems, counts them; see the docstring).
    re = _realigned(A, B, bias, R2, ws, max(skip, split))
    if re is None:
        return None
    A2, B2, b2, R3 = re
    return out if _lumen(A2, B2, o2, b2, R3, form.relu, form.gelu, ws) else None


def covers(form: LibForm, by_canon: Dict[str, object], mats=None) -> bool:
    """The route rule of a library slot (R21-H4, 2026-12-03): True when Lumen's GEMM takes this
    call's operands, decided from their shapes, strides and dtypes and PyTorch's float32 matmul
    precision alone (``gemm_f32.takes``: B a [K, N] or [N, K] matrix with a contiguous axis, K and
    N multiples of 4, row strides multiples of 4, offsets within 32 bits; a call past those offsets
    only on its rows is taken in row blocks, _row_blocks). An A stored [K, M] is
    read in place only where that gives the row order bits, else copied to row order (_km_copy), so
    the rule never reads the row count M (R21-M8). Where an operand's base is off Lumen's alignment ``run``
    copies it to an aligned place, so the address is never a reason. Meta tensors are fine.

    The slot's two sides give different bits (Lumen's declared order against the Triton launch's), so
    which side runs is this rule and never a timing: a timed duel stored its winner in the tune cache,
    and the same program on the same GPU changed bits when the cache was cleared, the codegen
    version moved or one noisy round flipped the choice (the B64 MLP on an RTX 5070 Ti went from
    Lumen to Triton, while an RTX 5060 kept Lumen)."""
    m = views(form, by_canon) if mats is None else mats
    if m is None:
        return False
    A, B = m
    import torch
    K, N = int(B.shape[0]), int(B.shape[1])
    if A is None:                                   # the row order copy (views_of_signature)
        t = by_canon[form.a]
        rows = 1
        for a in form.rows:
            rows *= int(t.shape[form.a_axes.index(a)])
        A = torch.empty((rows, K), dtype=t.dtype, device="meta")
    if _km_copy(A):          # run reads a row order copy
        A = torch.empty(tuple(A.shape), dtype=A.dtype, device="meta")
    M = int(A.shape[0])
    if B.shape[1] == 1 or B.stride(1) == 1:
        Bm, layout = B, "kn"
    elif B.stride(0) == 1:
        Bm, layout = B.t(), "nk"
    else:
        return False
    bias = by_canon[form.bias] if form.bias else None
    R2 = None
    if form.res is not None:
        R = by_canon[form.res]
        R2 = R.view(M, N) if R.is_contiguous() else torch.empty((M, N), dtype=R.dtype, device="meta")
    out = torch.empty((M, N), dtype=torch.float32, device="meta")
    from ..lumen import gemm_f32
    prec = "tf32" if torch_precision_is(True) else "strict"
    if gemm_f32.takes(A, Bm, layout, prec, bias, R2, out, form.gelu):
        return True
    blocks = _row_blocks(A, B, R2)
    if not blocks:
        return False
    Ab, rows = blocks
    rb = None if R2 is None else torch.empty((rows, N), dtype=R2.dtype, device="meta")
    return gemm_f32.takes(Ab[:rows], Bm, layout, prec, bias, rb,
                          torch.empty((rows, N), dtype=torch.float32, device="meta"), form.gelu)


def prefetch_lumen(form: LibForm, by_canon: Dict[str, object], mats=None) -> bool:
    """The dry run of a launch ``covers`` gives to Lumen (CompiledKernel.prefetch): start building
    the schedules its first call times, from the operands ``run`` would pass (shapes, strides and
    dtypes only; meta tensors are fine). Nothing is launched, timed or chosen (gemm_f32.prefetch_tune)."""
    m = views(form, by_canon) if mats is None else mats
    if m is None:
        return False
    A, B = m
    import torch
    K, N = int(B.shape[0]), int(B.shape[1])
    if A is None or _km_copy(A):        # run reads a row order copy
        t = by_canon[form.a]
        rows = 1
        for a in form.rows:
            rows *= int(t.shape[form.a_axes.index(a)])
        A = torch.empty((rows, K), dtype=t.dtype, device="meta")
    M = int(A.shape[0])
    if B.shape[1] == 1 or B.stride(1) == 1:
        Bm, layout = B, "kn"
    elif B.stride(0) == 1:
        Bm, layout = B.t(), "nk"
    else:
        return False
    bias = by_canon[form.bias] if form.bias else None
    R2 = None
    if form.res is not None:
        R2 = torch.empty((M, N), dtype=by_canon[form.res].dtype, device="meta")
    from ..lumen import gemm_f32
    return gemm_f32.prefetch_tune(A, Bm, layout, "tf32" if torch_precision_is(True) else "strict", bias, R2,
                                  form.relu, form.gelu)



def _km_copy(A, tf32=None) -> bool:
    """True when the left factor ``A`` [M, K] is stored [K, M] (a transposed view, unit stride along
    M: Lumen's km layout, strict float32) and is copied to row order before Lumen runs. Lumen reads a
    km factor in place only with M a multiple of 4 and K up to one split chunk (gemm_f32.SPLIT_KM):
    there its bits are the row order product's. Elsewhere it refused (M % 4) or split K into chunks
    (K > SPLIT_KM), other bits than row order, and at one row a transposed view IS row order. So the
    side and a row's bits followed the batch size (R21-M8, 2026-12-03: 8 rows ran Lumen, 6, 7 and 9
    the Triton launch). Copied, every batch size and both layouts give the row order bits.
    ``tf32``: the precision the GEMM runs at (None: PyTorch's float32 matmul precision now)."""
    if A is None or A.dim() != 2 or A.numel() == 0 or A.shape[1] <= 1 or A.stride(1) == 1:
        return False
    if not (A.shape[0] == 1 or A.stride(0) == 1) or (torch_precision_is(True) if tf32 is None else tf32):
        return False
    from ..lumen import gemm_f32
    return int(A.shape[0]) % 4 != 0 or int(A.shape[1]) > gemm_f32.SPLIT_KM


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


def call_elems(form: LibForm, by_canon: Dict[str, object], reserve: int, loose=()) -> int:
    """float32 elements one ``run`` call allocates beside its output, from the inputs' shapes,
    strides and storage offsets alone (meta tensors are fine): what the memory plan of a step the
    duel gave to the library holds. Lumen's split partials (when ``reserve``), the row order copy of
    a left factor without a 2D view, the row order copy of a left factor not stored in row order
    when the call passes Lumen's 32 bit offsets and is cut into row blocks (``_row_blocks``,
    R21-L13), a reshaped residual that is not contiguous, and the buffers of
    the aligned copies when an operand's storage offset leaves it off Lumen's alignment (inputs
    start on the caching allocator's 512 byte blocks, so the offset decides). The reservation
    (``reserve_elems``) stays the bound before the duel has picked a side (2026-12-01: run stopped
    allocating the whole reservation, a development branch, while the plan still held it: a library linear
    planned 197376 bytes it never allocates, tests/test_memory.py left factor copy). ``loose``:
    canonical names of inputs whose storage offset the plan cannot know (a program input may be a
    slice 4 bytes into a buffer); an operand read in place from one of them gets
    its aligned copy planned as a bound, whatever offset its meta tensor shows."""
    import torch
    B = _matrix(by_canon[form.b], form.b_axes, (form.k,), form.n)
    if B is None:
        return int(reserve)
    t = by_canon[form.a]
    A = _matrix(t, form.a_axes, form.rows, form.k)
    tf32 = torch_precision_is(True)
    K, N = int(B.shape[0]), int(B.shape[1])
    if A is None:                                   # the row order copy (_row_copy)
        rows = 1
        for a in form.rows:
            rows *= int(t.shape[form.a_axes.index(a)])
        shape_a = torch.empty((rows, K), dtype=t.dtype, device="meta")
        n = _pad4(lumen_workspace_elems(shape_a, B, tf32)) + _pad4(rows * K) if reserve else rows * K
        A_left = None                               # the copy is aligned: never realigned
        M = rows
    else:
        copied = _km_copy(A)                        # a row order copy of a km factor (run)
        if copied:
            A = torch.empty(tuple(A.shape), dtype=A.dtype, device="meta")
        n = _pad4(lumen_workspace_elems(A, B, tf32)) if reserve else 0
        A_left, M = (None if copied else A), int(A.shape[0])
    loose = set(loose)
    extra = 0                                       # bytes of buffers of their own
    if A is not None and A_left is None:            # the km row order copy (aligned, never realigned)
        extra += int(A.numel()) * A.element_size()
    R2, r_name = None, None
    if form.res is not None:
        R = by_canon[form.res]
        if R.is_contiguous():
            R2, r_name = R.view(M, N), form.res
        else:
            R2 = torch.empty((M, N), dtype=R.dtype, device="meta")
            extra += M * N * R.element_size()
    if A_left is not None and _split_copies(A_left, B, R2):    # _lumen's row block split (R21-L13)
        extra += int(A_left.numel()) * A_left.element_size()
    bias = by_canon[form.bias] if form.bias else None

    def off(x, align, name):
        if x is None or x.numel() == 0 or align <= x.element_size():
            return False        # a pointer to an element is always aligned to the element's size
        return name in loose or (x.storage_offset() * x.element_size()) % align != 0
    need = [(A_left, 16, form.a), (B, 16, form.b), (bias, 4, form.bias), (R2, 4, r_name)]
    if any(off(x, a, nm) for x, a, nm in need):
        extra += sum(_span(x) * x.element_size() for x, a, nm in need if off(x, a, nm))
    return n + -(-extra // 4)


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
    prec = "tf32" if torch_precision_is(True) else "strict"
    parts = [(A, R2, o2, workspace)]
    if _past_offsets(A, B, R2, o2):
        blocks = _row_blocks(A, B, R2)
        if not blocks:
            return False
        A, rows = blocks
        M = int(A.shape[0])
        parts = [(A[r:r + rows], None if R2 is None else R2[r:r + rows], o2[r:r + rows], None)
                 for r in range(0, M, rows)]
    try:
        for a_, r_, o_, ws_ in parts:
            gemm_f32.matmul(a_, Bm, b_layout=layout, precision=prec, bias=bias, residual=r_,
                            relu=bool(relu), gelu=bool(gelu), out=o_, workspace=ws_)
    except LumenError:
        return False
    return True


# Outputs past Lumen's 32 bit element offsets (R21-L13, 2026-12-07). Lumen's PTX addresses each
# operand with 32 bit element offsets, so it refuses an M x N output (or a left factor, or a
# residual) that reaches 2**31 elements. The route rule then sent such a weight to the Triton launch,
# and a batch that pushed one output over the limit got other bits than the same rows in a smaller
# batch. Lumen's order is per row (each output row is the row order fma chain of its own A row with B,
# whatever the row count, tile or schedule: tests/test_batch_invariance.py), so the call is cut into
# row blocks that each fit 32 bit offsets and every row keeps the bits of the unsplit GEMM. A left
# factor stored [K, M] is copied to row order first (a [K, M] view spans about M K elements whatever
# the rows); row order is the order Lumen's km form gives at the sizes it reads it in place
# (_km_copy). B is not split: a weight past the limit still goes to the Triton launch. The limit is
# gemm_f32.I32_MAX, read at each call (the tests lower it).


def _span_elems(t) -> int:
    return 0 if t is None else _span(t)


def _past_offsets(A, B, R2, o2) -> bool:
    """True when the call passes Lumen's 32 bit offsets on its rows (outputs, left factor, residual)."""
    from ..lumen import gemm_f32
    lim = gemm_f32.I32_MAX
    M, N = int(A.shape[0]), int(B.shape[1])
    return (M * N > lim or _span_elems(A) > lim or _span_elems(R2) > lim
            or (o2 is not None and _span_elems(o2) > lim))


def _not_row_order(A) -> bool:
    """True when ``_row_blocks`` copies the left factor to row order before cutting it."""
    return A.dim() != 2 or bool(A.numel() and A.shape[1] > 1 and A.stride(1) != 1)


def _split_copies(A, B, R2) -> bool:
    """True when ``_lumen`` copies the left factor ``A`` to row order for its row block split: the
    call passes Lumen's 32 bit offsets on its rows, B fits them (else no split is tried) and ``A`` is
    not in row order (a [K, M] factor Lumen would read in place under the limit). The memory plan
    (``call_elems``) counts that copy; shapes, strides and the limit only (meta tensors are fine)."""
    from ..lumen import gemm_f32
    if not _past_offsets(A, B, R2, None):
        return False
    if _span_elems(B) > gemm_f32.I32_MAX or int(B.shape[1]) == 0:
        return False
    return _not_row_order(A)


def _row_blocks(A, B, R2):
    """(A in row order, rows per block) so that each block's outputs, left factor and residual fit
    Lumen's 32 bit offsets, or None when no block does (B itself past the limit, or one row too long)."""
    from ..lumen import gemm_f32
    lim = gemm_f32.I32_MAX
    K, N = int(B.shape[0]), int(B.shape[1])
    if _span_elems(B) > lim or N == 0:
        return None
    if _not_row_order(A):          # call_elems counts this copy (_split_copies)
        A = A.contiguous()
    lda = int(A.stride(0)) if A.shape[0] > 1 else K
    rows = lim // N
    if lda > 0 and K > 0:
        rows = min(rows, (lim - K) // lda + 1)
    if R2 is not None and R2.shape[0] > 1:
        rows = min(rows, (lim - N) // max(int(R2.stride(0)), 1) + 1)
    if rows < 1:
        return None
    return A, rows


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
