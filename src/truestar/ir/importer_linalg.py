"""Dense linear algebra of small fixed size matrices as programs of existing IR ops (cover4, 2026-11-28).

``linalg.inv``, ``solve``, ``det``, ``cholesky``, ``qr``, ``eigvalsh`` (``eigh`` with the eigenvalues
read), ``svdvals`` and ``matrix_exp``, batched over the leading dims. Every algorithm is unrolled
over the matrix size, so the size must be fixed (TS861) and is capped at ``MAX_N`` rows (the
program grows with n squared or cubed). Each step is a vector op over the whole batch, so the
float64 reference, the reverse, forward and batching rules and the kernels are those of the existing
ops, and the gradient is the derivative of the algorithm (that of the function where it is smooth).
Each step's matrix is a stored value (a sum over an axis of size 1), so a compiled kernel never
inlines the whole unrolled chain (an unstored 64 step matrix_exp did not compile within 8 GB).

* inv, solve, det: Gauss Jordan elimination with partial pivoting (the first row of largest
  magnitude, as LAPACK's pivot search). inv and solve stop the program (``require``, TS505) on an
  exactly zero pivot, where PyTorch raises that the matrix is singular; det multiplies the pivots
  and the sign of the row swaps and is 0 there.
* cholesky: column by column; a pivot that is not positive (or NaN) stops the program, as PyTorch
  raises that the matrix is not positive definite. ``upper=True`` is the transpose.
* qr (reduced and complete): Householder reflections with LAPACK's sign rule (the reflected entry is
  ``-sign(alpha) |x|``, sign(0) = +; a column already zero below the diagonal is left as it is), so Q
  and R have PyTorch's signs.
* eigvalsh: cyclic Jacobi rotations in the round robin order (all disjoint pairs of a round in one
  orthogonal matrix, ``JACOBI_SWEEPS`` sweeps), the diagonal sorted ascending. The eigenvectors are
  refused: their signs are the LAPACK routine's choice, not a documented rule.
* svdvals: the eigenvalues of the symmetric ``[[0, A], [A^T, 0]]`` are plus and minus the singular
  values (no squaring of the condition number), the k largest in descending order.
* matrix_exp: scaling and squaring. s = the number of k in 0..63 with ``|A|_1 > 2^(k-1)``, the Taylor
  series of degree 18 of ``A / 2^s`` (remainder below 2^-70 for a norm of 1/2), then s squarings,
  each written as ``where(k < s, X X, X)``. A norm above 2^62 stops the program; NaN stays NaN.
"""

from __future__ import annotations

import math

import torch

from .core import Value
from .importer import aten
from .importer_current import _static, _stored
from .importer_extra import _f, _op, _reshape, _t, _unsupported

MAX_N = 64
JACOBI_SWEEPS = 12
TAYLOR_DEGREE = 18
MAX_SQUARINGS = 64


def _require(c, ok: Value, message: str) -> Value:
    from .require import OP
    return _op(c, OP, ok, message=message)


def _square(c, A: Value, what: str) -> int:
    if A.type.rank < 2:
        _unsupported(c, f"{what} of a tensor of rank {A.type.rank}")
    if not A.type.dtype.is_floating_point:
        _unsupported(c, f"{what} of a {A.type.dtype} tensor")
    n = _static(c, A, A.type.rank - 1, what)
    m = _static(c, A, A.type.rank - 2, what)
    if n != m:
        _unsupported(c, f"{what} of a {m} by {n} matrix (square only)")
    if n > MAX_N:
        _unsupported(c, f"{what} of a {n} by {n} matrix: the unrolled program is capped at {MAX_N} rows", "TS861")
    return n


def _rows(c, M: Value, i: int, j: int = None) -> Value:
    r = M.type.rank
    return _op(c, "slice", M, dim=r - 2, start=i, end=i + 1 if j is None else j, step=1)


def _cols(c, M: Value, i: int, j: int = None) -> Value:
    r = M.type.rank
    return _op(c, "slice", M, dim=r - 1, start=i, end=i + 1 if j is None else j, step=1)


def _const(c, base: str, data: torch.Tensor, like: Value) -> Value:
    return _t(c, base, data.to(torch.float64), like.type.dtype)


def _eye(c, n: int, like: Value) -> Value:
    return _const(c, "eye", torch.eye(n), like)


def _first_max_row(c, col: Value, k: int, n: int) -> Value:
    """[..., 1, 1] int64: the first row r >= k of the largest |col[r]| (col is [..., n, 1])."""
    r = col.type.rank
    mag = _op(c, "abs", col)
    below = _t(c, "pivot_rows", (torch.arange(n) >= k).reshape(n, 1), torch.bool)
    mag = _op(c, "where", below, mag, _f(c, -1.0, col))
    top = _op(c, "amax", mag, dims=[r - 2], keepdim=True)
    rows = _t(c, "rows", torch.arange(n, dtype=torch.int64).reshape(n, 1), torch.int64)
    hit = _op(c, "logical_and", _op(c, "eq", mag, top), below)
    # a NaN column has no largest entry: keep the diagonal row
    pick = _op(c, "amin", _op(c, "where", hit, rows, c.const(n, rows)), dims=[r - 2], keepdim=True)
    return _op(c, "where", _op(c, "lt", pick, c.const(n, pick)), pick, c.const(k, pick))


def _swap_rows(c, M: Value, k: int, p: Value, n: int):
    """M with rows k and p exchanged (p a [..., 1, 1] int64), and whether they differ."""
    rows = _t(c, "rows", torch.arange(n, dtype=torch.int64).reshape(n, 1), torch.int64)
    kk = c.const(k, rows)
    order = _op(c, "where", _op(c, "eq", rows, kk), p, _op(c, "where", _op(c, "eq", rows, p), kk, rows))
    idx = _op(c, "expand", order, shape=list(M.type.shape[:-1]) + [M.type.shape[-1]])
    return _op(c, "gather", M, idx, dim=M.type.rank - 2), _op(c, "ne", p, kk)


def _eliminate(c, M: Value, n: int, jordan: bool, singular_message=None):
    """Gauss (Jordan) elimination with partial pivoting of the first n columns of M [..., n, n + k].
    Returns (M, product of the pivots [..., 1, 1], sign of the swaps [..., 1, 1])."""
    r = M.type.rank
    det, sign = None, None
    rows = _t(c, "rows", torch.arange(n, dtype=torch.int64).reshape(n, 1), torch.int64)
    for k in range(n):
        p = _first_max_row(c, _cols(c, M, k), k, n)
        M, swapped = _swap_rows(c, M, k, p, n)
        flip = _op(c, "where", swapped, _f(c, -1.0, M), _f(c, 1.0, M))
        sign = flip if sign is None else _op(c, "mul", sign, flip)
        piv = _op(c, "slice", _rows(c, M, k), dim=r - 1, start=k, end=k + 1, step=1)      # [..., 1, 1]
        det = piv if det is None else _op(c, "mul", det, piv)
        zero = _op(c, "eq", piv, _f(c, 0.0, piv))
        if singular_message is not None:
            ok = _require(c, _op(c, "logical_not", zero), singular_message)
            piv = _op(c, "where", ok, piv, _f(c, math.nan, piv))
        safe = _op(c, "where", zero, _f(c, 1.0, piv), piv)
        col = _cols(c, M, k)                                                                 # [..., n, 1]
        others = _op(c, "ne", rows, c.const(k, rows)) if jordan else _op(c, "gt", rows, c.const(k, rows))
        factor = _op(c, "where", _op(c, "logical_and", others, _op(c, "logical_not", zero)),
                     _op(c, "div", col, safe), _f(c, 0.0, col))
        row = _rows(c, M, k)                                                                 # [..., 1, n + k]
        M = _op(c, "sub", M, _op(c, "mul", factor, row))
        if jordan:      # the pivot row divided by its pivot
            M = _op(c, "where", _op(c, "eq", rows, c.const(k, rows)), _op(c, "div", M, safe), M)
        M = _stored(c, M)      # one stored matrix per step: the kernels never inline the whole elimination
    return M, det, sign


def _solve(c, A: Value, B: Value, n: int, message: str) -> Value:
    M = _op(c, "cat", A, B, dim=A.type.rank - 1)
    M, _, _ = _eliminate(c, M, n, True, message)
    return _cols(c, M, n, M.type.shape[-1])


_SINGULAR = "linalg: the matrix is singular (a pivot of the elimination is exactly zero)"


@aten("aten.linalg_inv.default", "aten.inverse.default")
def _inv(c, a):
    A = c.tensor(a["A"] if "A" in a else a["self"])
    n = _square(c, A, "linalg.inv")
    eye = _op(c, "expand", _eye(c, n, A), shape=list(A.type.shape))
    return _solve(c, A, eye, n, _SINGULAR)


@aten("aten.linalg_inv_ex.default")
def _inv_ex(c, a):
    A = c.tensor(a["A"])
    out = _inv(c, a)
    return out, _op(c, "full", shape=list(A.type.shape[:-2]), value=0, dtype=torch.int32)


@aten("aten.linalg_solve.default")
def _linalg_solve(c, a):
    A, B = c.tensor(a["A"]), c.tensor(a["B"])
    n = _square(c, A, "linalg.solve")
    left = bool(a.get("left", True))
    if B.type.dtype != A.type.dtype:
        _unsupported(c, f"linalg.solve of {A.type.dtype} and {B.type.dtype}")
    vector = B.type.rank == 1 or (B.type.rank == A.type.rank - 1 and tuple(B.type.shape) == tuple(A.type.shape[:-1]))
    if not left:            # X A = B  <=>  A^T X^T = B^T
        if vector:
            _unsupported(c, "linalg.solve with left=False of a vector")
        r = A.type.rank
        At = _op(c, "permute", A, dims=list(range(r - 2)) + [r - 1, r - 2])
        Bt = _op(c, "permute", B, dims=list(range(B.type.rank - 2)) + [B.type.rank - 1, B.type.rank - 2])
        X = _solve_any(c, At, Bt, n)
        return _op(c, "permute", X, dims=list(range(X.type.rank - 2)) + [X.type.rank - 1, X.type.rank - 2])
    if vector:
        Bm = _reshape(c, B, list(B.type.shape) + [1])
        X = _solve_any(c, A, Bm, n)
        return _reshape(c, X, list(X.type.shape[:-1]))
    return _solve_any(c, A, B, n)


def _solve_any(c, A: Value, B: Value, n: int) -> Value:
    lead_a, lead_b = list(A.type.shape[:-2]), list(B.type.shape[:-2])
    if lead_a != lead_b:      # broadcast the batch dims
        lead = list(torch.broadcast_shapes(tuple(lead_a), tuple(lead_b)))
        A = _op(c, "expand", A, shape=lead + list(A.type.shape[-2:]))
        B = _op(c, "expand", B, shape=lead + list(B.type.shape[-2:]))
    return _solve(c, A, B, n, _SINGULAR)


@aten("aten.linalg_det.default", "aten.det.default")
def _det(c, a):
    A = c.tensor(a["A"] if "A" in a else a["self"])
    n = _square(c, A, "linalg.det")
    if n == 0:
        return _op(c, "full", shape=list(A.type.shape[:-2]), value=1.0, dtype=A.type.dtype)
    _, det, sign = _eliminate(c, A, n, False)
    return _reshape(c, _op(c, "mul", det, sign), list(A.type.shape[:-2]))


@aten("aten._linalg_det.default")
def _det_parts(c, a):
    _unsupported(c, "_linalg_det (the LU factors as outputs); linalg.det is lowered")


def _cholesky_lower(c, A: Value, n: int) -> Value:
    r = A.type.rank
    cols = []
    L = None        # [..., n, j] the columns so far
    for j in range(n):
        a_col = _cols(c, A, j)                                            # [..., n, 1]
        if L is None:
            s = a_col
        else:
            Lj = _rows(c, L, j)                                           # [..., 1, j]
            s = _op(c, "sub", a_col, _op(c, "matmul", L, _op(c, "permute", Lj, dims=list(range(r - 2)) + [r - 1, r - 2])))
        d = _op(c, "slice", s, dim=r - 2, start=j, end=j + 1, step=1)    # [..., 1, 1]
        ok = _require(c, _op(c, "gt", d, _f(c, 0.0, d)),
                      "linalg.cholesky: the matrix is not positive definite (a pivot is not positive)")
        root = _op(c, "sqrt", _op(c, "where", ok, d, _f(c, math.nan, d)))
        rows = _t(c, "rows", torch.arange(n, dtype=torch.int64).reshape(n, 1), torch.int64)
        col = _op(c, "where", _op(c, "lt", rows, c.const(j, rows)), _f(c, 0.0, s), _op(c, "div", s, root))
        cols.append(col)
        L = _stored(c, col if L is None else _op(c, "cat", L, col, dim=r - 1))
    return L


@aten("aten.linalg_cholesky.default", "aten.cholesky.default")
def _cholesky(c, a):
    A = c.tensor(a["self"] if "self" in a else a["A"])
    n = _square(c, A, "linalg.cholesky")
    L = _cholesky_lower(c, A, n)
    if bool(a.get("upper", False)):
        r = L.type.rank
        return _op(c, "permute", L, dims=list(range(r - 2)) + [r - 1, r - 2])
    return L


@aten("aten.linalg_cholesky_ex.default")
def _cholesky_ex(c, a):
    A = c.tensor(a["self"])
    return _cholesky(c, a), _op(c, "full", shape=list(A.type.shape[:-2]), value=0, dtype=torch.int32)


@aten("aten.linalg_qr.default")
def _qr(c, a):
    A = c.tensor(a["A"])
    mode = a.get("mode", "reduced")
    if mode not in ("reduced", "complete", "r"):
        _unsupported(c, f"linalg.qr mode {mode!r}")
    if A.type.rank < 2 or not A.type.dtype.is_floating_point:
        _unsupported(c, f"linalg.qr of {A.type}")
    r = A.type.rank
    m, n = _static(c, A, r - 2, "linalg.qr"), _static(c, A, r - 1, "linalg.qr")
    if max(m, n) > MAX_N:
        _unsupported(c, f"linalg.qr of a {m} by {n} matrix: the unrolled program is capped at {MAX_N} rows", "TS861")
    k = min(m, n)
    lead = list(A.type.shape[:-2])
    T = list(range(r - 2)) + [r - 1, r - 2]
    rows = _t(c, "rows", torch.arange(m, dtype=torch.int64).reshape(m, 1), torch.int64)
    R = A
    vs, taus = [], []
    for j in range(k):
        x = _cols(c, R, j)                                                      # [..., m, 1]
        below = _op(c, "gt", rows, c.const(j, rows))
        tail = _op(c, "where", below, x, _f(c, 0.0, x))
        alpha = _op(c, "slice", x, dim=r - 2, start=j, end=j + 1, step=1)       # [..., 1, 1]
        tn = _op(c, "vector_norm", tail, ord=2.0, dims=[r - 2], keepdim=True)
        norm = _op(c, "vector_norm", _op(c, "cat", alpha, tn, dim=r - 2), ord=2.0, dims=[r - 2], keepdim=True)
        neg = _op(c, "lt", alpha, _f(c, 0.0, alpha))
        beta = _op(c, "where", neg, norm, _op(c, "neg", norm))                 # -sign(alpha) |x|
        still = _op(c, "eq", tn, _f(c, 0.0, tn))                                # nothing to reflect
        denom = _op(c, "where", still, _f(c, 1.0, alpha), _op(c, "sub", alpha, beta))
        bsafe = _op(c, "where", still, _f(c, 1.0, beta), beta)
        tau = _op(c, "where", still, _f(c, 0.0, alpha), _op(c, "div", _op(c, "sub", beta, alpha), bsafe))
        at_j = _op(c, "eq", rows, c.const(j, rows))
        v = _op(c, "where", at_j, _f(c, 1.0, x), _op(c, "div", tail, denom))   # [..., m, 1], v_j = 1
        # R <- (I - tau v v^T) R
        vt = _op(c, "permute", v, dims=T)
        R = _stored(c, _op(c, "sub", R, _op(c, "mul", tau, _op(c, "matmul", v, _op(c, "matmul", vt, R)))))
        vs.append(v)
        taus.append(tau)
    upper = _t(c, "upper", torch.ones(m, n).triu().bool(), torch.bool)
    R = _op(c, "where", upper, R, _f(c, 0.0, R))       # the reflected entries are zero up to rounding
    if mode == "r":
        Rk = _rows(c, R, 0, k)
        return _op(c, "full", shape=[0], value=0.0, dtype=A.type.dtype), Rk
    qcols = k if mode == "reduced" else m
    Q = _op(c, "expand", _const(c, "eye", torch.eye(m, qcols), A), shape=lead + [m, qcols])
    for v, tau in reversed(list(zip(vs, taus))):
        vt = _op(c, "permute", v, dims=T)
        Q = _stored(c, _op(c, "sub", Q, _op(c, "mul", tau, _op(c, "matmul", v, _op(c, "matmul", vt, Q)))))
    return Q, (_rows(c, R, 0, k) if mode == "reduced" else R)


def _round_robin(n: int):
    """The rounds of disjoint pairs that meet every pair once (n even; a bye for odd n)."""
    m = n + (n % 2)
    ring = list(range(m))
    rounds = []
    for _ in range(m - 1):
        pairs = [(ring[i], ring[m - 1 - i]) for i in range(m // 2)]
        rounds.append([(min(p, q), max(p, q)) for p, q in pairs if p < n and q < n])
        ring = [ring[0], ring[-1]] + ring[1:-1]
    return rounds


def _jacobi_eigenvalues(c, A: Value, n: int) -> Value:
    """The eigenvalues of the symmetric A [..., n, n] (its lower triangle is read, as PyTorch's
    default), ascending, [..., n]."""
    r = A.type.rank
    T = list(range(r - 2)) + [r - 1, r - 2]
    low = _t(c, "lower", torch.ones(n, n).tril().bool(), torch.bool)
    strict = _t(c, "strict_lower", torch.ones(n, n).tril(-1).bool(), torch.bool)
    Lw = _op(c, "where", low, A, _f(c, 0.0, A))
    S = _op(c, "add", Lw, _op(c, "permute", _op(c, "where", strict, A, _f(c, 0.0, A)), dims=T))
    lead = list(A.type.shape[:-2])
    flat = n * n
    for _ in range(JACOBI_SWEEPS):
        for pairs in _round_robin(n):
            if not pairs:
                continue
            P = len(pairs)
            ip = torch.tensor([p * n + p for p, q in pairs])
            iq = torch.tensor([q * n + q for p, q in pairs])
            ipq = torch.tensor([p * n + q for p, q in pairs])
            Sf = _reshape(c, S, lead + [flat])
            app = _op(c, "index_select", Sf, _t(c, "jac_pp", ip, torch.int64), dim=len(lead))
            aqq = _op(c, "index_select", Sf, _t(c, "jac_qq", iq, torch.int64), dim=len(lead))
            apq = _op(c, "index_select", Sf, _t(c, "jac_pq", ipq, torch.int64), dim=len(lead))
            # t = tan of the angle that zeroes apq: 2 apq sign(d) / (|d| + hypot(d, 2 apq)), d = aqq - app,
            # sign(0) = +; no division by apq, so a converged (tiny) apq keeps a finite gradient
            d = _op(c, "sub", aqq, app)
            two_a = _op(c, "mul", apq, _f(c, 2.0, apq))
            ad = _op(c, "abs", d)
            big = _op(c, "maximum", ad, _op(c, "abs", two_a))
            none = _op(c, "eq", big, _f(c, 0.0, big))
            bs = _op(c, "where", none, _f(c, 1.0, big), big)
            u, v = _op(c, "div", d, bs), _op(c, "div", two_a, bs)
            inner = _op(c, "add", _op(c, "mul", u, u), _op(c, "mul", v, v))          # in [1, 2] unless none
            hyp = _op(c, "mul", bs, _op(c, "sqrt", _op(c, "where", none, _f(c, 1.0, inner), inner)))
            den = _op(c, "where", none, _f(c, 1.0, big), _op(c, "add", ad, hyp))
            signed = _op(c, "where", _op(c, "lt", d, _f(c, 0.0, d)), _op(c, "neg", two_a), two_a)
            t = _op(c, "where", none, _f(c, 0.0, apq), _op(c, "div", signed, den))
            cs = _op(c, "rsqrt", _op(c, "add", _f(c, 1.0, t), _op(c, "mul", t, t)))
            sn = _op(c, "mul", t, cs)
            cs, sn = (_reshape(c, v, lead + [1, P]) for v in (cs, sn))
            # G = I + sum_i (c_i - 1)(E_pp + E_qq) + s_i (E_pq - E_qp), as [P] x [P, n n] tables
            diag = torch.zeros(P, flat)
            off = torch.zeros(P, flat)
            keep = torch.eye(n).reshape(flat).clone()
            for i, (p, q) in enumerate(pairs):
                diag[i, p * n + p] = diag[i, q * n + q] = 1.0
                off[i, p * n + q], off[i, q * n + p] = 1.0, -1.0
                keep[p * n + p] = keep[q * n + q] = 0.0
            G = _op(c, "add", _op(c, "add", _op(c, "matmul", cs, _const(c, "jac_diag", diag, A)),
                                  _op(c, "matmul", sn, _const(c, "jac_off", off, A))),
                    _const(c, "jac_keep", keep, A))
            G = _reshape(c, G, lead + [n, n])
            S = _stored(c, _op(c, "matmul", _op(c, "permute", G, dims=T), _op(c, "matmul", S, G)))
    ev = _reshape(c, _op(c, "index_select", _reshape(c, S, lead + [flat]),
                         _t(c, "jac_diag_idx", torch.arange(n) * (n + 1), torch.int64), dim=len(lead)), lead + [n])
    from .importer import _emit_multi
    return _emit_multi(c, "sort", [ev], dim=len(lead), descending=False, stable=True)[0]


def _vectors_unused(c) -> bool:
    import operator
    return not any(u.target is operator.getitem and u.args[1] == 1 and u.users for u in c.node.users)


@aten("aten.linalg_eigh.default", "aten._linalg_eigh.default")
def _eigh(c, a):
    A = c.tensor(a["A"] if "A" in a else a["self"])
    n = _square(c, A, "linalg.eigh")
    if str(a.get("UPLO", "L")).upper() != "L":
        r = A.type.rank
        A = _op(c, "permute", A, dims=list(range(r - 2)) + [r - 1, r - 2])
    from .importer import _Missing
    if not _vectors_unused(c) and a.get("compute_v", True):
        _unsupported(c, "linalg.eigh eigenvectors: their signs are the LAPACK routine's choice, not a documented "
                        "rule; linalg.eigvalsh (the eigenvalues) is lowered")
    return _jacobi_eigenvalues(c, A, n), _Missing("the eigenvectors of linalg.eigh")


@aten("aten.linalg_eigvalsh.default")
def _eigvalsh(c, a):
    A = c.tensor(a["self"])
    n = _square(c, A, "linalg.eigvalsh")
    if str(a.get("UPLO", "L")).upper() != "L":
        r = A.type.rank
        A = _op(c, "permute", A, dims=list(range(r - 2)) + [r - 1, r - 2])
    return _jacobi_eigenvalues(c, A, n)


@aten("aten.linalg_svdvals.default")
def _svdvals(c, a):
    A = c.tensor(a["A"])
    if A.type.rank < 2 or not A.type.dtype.is_floating_point:
        _unsupported(c, f"linalg.svdvals of {A.type}")
    r = A.type.rank
    m, n = _static(c, A, r - 2, "linalg.svdvals"), _static(c, A, r - 1, "linalg.svdvals")
    if m + n > MAX_N:
        _unsupported(c, f"linalg.svdvals of a {m} by {n} matrix: the unrolled program is capped at m + n = {MAX_N}", "TS861")
    lead = list(A.type.shape[:-2])
    T = list(range(r - 2)) + [r - 1, r - 2]
    top = _op(c, "cat", _op(c, "full", shape=lead + [m, m], value=0.0, dtype=A.type.dtype), A, dim=r - 1)
    bot = _op(c, "cat", _op(c, "permute", A, dims=T), _op(c, "full", shape=lead + [n, n], value=0.0, dtype=A.type.dtype),
              dim=r - 1)
    ev = _jacobi_eigenvalues(c, _op(c, "cat", top, bot, dim=r - 2), m + n)
    k = min(m, n)
    ev = _op(c, "slice", ev, dim=len(lead), start=m + n - k, end=m + n, step=1)
    flipped = _op(c, "flip", ev, dims=[len(lead)])
    return _op(c, "maximum", flipped, _f(c, 0.0, flipped))        # no negative zero rounding


@aten("aten.linalg_matrix_exp.default", "aten.matrix_exp.default")
def _matrix_exp(c, a):
    A = c.tensor(a["self"])
    n = _square(c, A, "linalg.matrix_exp")
    r = A.type.rank
    lead = list(A.type.shape[:-2])
    norm = _op(c, "amax", _op(c, "sum", _op(c, "abs", A), dims=[r - 2], keepdim=True), dims=[r - 1], keepdim=True)
    ok = _require(c, _op(c, "logical_not", _op(c, "gt", norm, _f(c, 2.0 ** 62, norm))),
                  "linalg.matrix_exp: the 1 norm is above 2^62, beyond the squarings of this program")
    norm = _op(c, "where", ok, norm, _f(c, math.nan, norm))
    edges = _const(c, "expm_edges", torch.tensor([2.0 ** (k - 1) for k in range(MAX_SQUARINGS)]), A)
    s = _op(c, "sum", _op(c, "cast", _op(c, "gt", norm, edges), dtype=torch.int64), dims=[r - 1], keepdim=True)
    scale = _op(c, "pow", _f(c, 0.5, A), _op(c, "cast", s, dtype=A.type.dtype))       # 2^-s, exact
    X = _op(c, "mul", A, scale)
    eye = _op(c, "expand", _eye(c, n, A), shape=lead + [n, n])
    E = eye
    for k in range(TAYLOR_DEGREE, 0, -1):          # Horner: I + X/1 (I + X/2 (I + ...))
        E = _stored(c, _op(c, "add", eye, _op(c, "mul", _op(c, "matmul", X, E), _f(c, 1.0 / k, A))))
    for k in range(MAX_SQUARINGS):
        E = _stored(c, _op(c, "where", _op(c, "gt", s, c.const(k, s)), _op(c, "matmul", E, E), E))
    return E
