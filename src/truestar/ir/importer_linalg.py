"""Dense linear algebra of fixed size matrices as IR loops (cover4 2026-11-28, native loops 2026-12-01).

``linalg.inv``, ``solve``, ``det``, ``cholesky``, ``qr``, ``eigvalsh`` (``eigh`` with the eigenvalues
read), ``svdvals`` and ``matrix_exp``, batched over the leading dims. Every algorithm is one IR
``loop`` over its pivot, column, rotation or series index: the body is one step written with
existing IR ops that reads the index as a value (``select_dynamic``, comparisons against an index
table), so the program has the same size at every matrix size and there is no row cap. The size
must still be fixed (TS861 for a symbolic one): the index tables are built at import. The float64
reference, the reverse, forward and batching rules and the kernels are those of the existing ops and
of ``loop`` (ir/autodiff_cf.py), and the gradient is the derivative of the algorithm (that of the
function where it is smooth). A compiled loop launches the body's kernels once per step.

* inv, solve, det: Gauss Jordan elimination with partial pivoting (the first row of largest
  magnitude, as LAPACK's pivot search). inv and solve stop the program (``require``, TS505) on an
  exactly zero pivot, where PyTorch raises that the matrix is singular; det multiplies the pivots
  and the sign of the row swaps and is 0 there.
* cholesky: column by column into a carried n by n factor; a pivot that is not positive (or NaN)
  stops the program, as PyTorch raises that the matrix is not positive definite. ``upper=True`` is
  the transpose.
* qr (reduced and complete): Householder reflections with LAPACK's sign rule (the reflected entry is
  ``-sign(alpha) |x|``, sign(0) = +; a column already zero below the diagonal is left as it is), so Q
  and R have PyTorch's signs. A first loop reflects R and keeps every reflector, a second applies
  them to the identity in reverse order.
* eigvalsh: cyclic Jacobi rotations (small angle) in the round robin order, a while loop that ends
  when every matrix converged (_jacobi_converged: the off diagonal norm below 2^-16 of the norm and
  a sweep no longer lowering it, or below 2^-45 one sweep earlier); a matrix still not converged
  after jacobi_sweep_cap(n) sweeps stops the program (TS505), so a
  spectrum is converged or not returned. The diagonal is put in ascending
  order by an odd even min / max network (continuous in the input). A step applies one round (all
  its disjoint pairs) as two gathers: column j of
  S G is ``c_j S[:, j] + w_j S[:, partner(j)]`` and row j of G^T X the same over rows, so a step costs
  n^2, not a dense n by n product. The eigenvectors are refused: their signs are the LAPACK routine's
  choice, not a documented rule.
* svdvals: the eigenvalues of the symmetric ``[[0, A], [A^T, 0]]`` are plus and minus the singular
  values (no squaring of the condition number), the k largest in descending order.
* matrix_exp: scaling and squaring. s = the number of k in 0..63 with ``|A|_1 > 2^(k-1)``, the Taylor
  series of degree 18 of ``A / 2^s`` (remainder below 2^-70 for a norm of 1/2), then s squarings,
  each written as ``where(k < s, X X, X)``. A norm above 2^62 stops the program; NaN stays NaN.
"""

from __future__ import annotations

import math
from typing import Callable, List, Sequence

import torch

from .core import Program, TensorType, Value
from .importer import aten
from .importer_current import _static
from .importer_extra import _f, _op, _reshape, _t, _unsupported

JACOBI_TOL = 2.0 ** -16     # Off(S) / ||A||_F below which the stop test may end the sweeps
# Off(S) / ||A||_F after which one more sweep ends them: under float32's rounding floor (so only a
# float64 run gets there), and a Weyl bound |error| <= Off <= 2^-45 sqrt(n) max|lambda| under 1e-12
# relative up to n = 1000; the quadratic sweep after it reaches float64's floor
JACOBI_FINE = 2.0 ** -45
TAYLOR_DEGREE = 18
MAX_SQUARINGS = 64


def _require(c, ok: Value, message: str) -> Value:
    from .require import OP
    return _op(c, OP, ok, message=message)


def _region(c, label: str, carried: Sequence[Value], captures: Sequence[Value], fn: Callable, index: bool):
    """A region whose inputs are [k] (when ``index``) + carried + captures, written by
    ``fn(s, [k,] carried, captures)`` with the importer helpers over ``s`` (a region context: its
    constants are the region's params)."""
    from .importer import _Ctx
    s = _Ctx(c.ep, label, c.check)
    s.sym_map, s.region, s.ranges, s.node = c.sym_map, True, c.ranges, c.node
    k = [Value(s.fresh("k"), TensorType(torch.int64, ()), "input")] if index else []
    cin = [Value(s.fresh(f"carried{i}"), v.type, "input") for i, v in enumerate(carried)]
    pin = [Value(s.fresh(f"capture{i}"), v.type, "input") for i, v in enumerate(captures)]
    s.inputs.extend(k + cin + pin)
    outs = list(fn(s, *k, cin, pin))
    return Program(label, s.inputs, s.params, s.param_data, s.nodes, outs, {})


def _loop(c, label: str, trips: int, carried: Sequence[Value], captures: Sequence[Value],
          step: Callable, cond: Callable = None) -> List[Value]:
    """One IR ``loop``. ``step(s, k, carried, captures)`` reads the step index ``k`` (int64, 0 dim)
    and returns the next carried values. Without ``cond`` it runs ``trips`` steps; with it, while
    ``cond(s, carried, captures)`` (one bool value) holds."""
    from .importer import _emit_multi
    body = _region(c, label, carried, captures, step, True)
    attrs = dict(trip_count=trips) if cond is None else dict(cond=_region(c, label + "_cond", carried, captures,
                                                                           cond, False))
    return list(_emit_multi(c, "loop", list(carried) + list(captures), n_carried=len(carried), body=body, **attrs))


def _square(c, A: Value, what: str) -> int:
    if A.type.rank < 2:
        _unsupported(c, f"{what} of a tensor of rank {A.type.rank}")
    if not A.type.dtype.is_floating_point:
        _unsupported(c, f"{what} of a {A.type.dtype} tensor")
    n = _static(c, A, A.type.rank - 1, what)
    m = _static(c, A, A.type.rank - 2, what)
    if n != m:
        _unsupported(c, f"{what} of a {m} by {n} matrix (square only)")
    return n


def _at(c, M: Value, k: Value, dim: int) -> Value:
    """M's entries at the index value k along dim, that dim kept with size 1."""
    d = dim % M.type.rank
    x = _op(c, "select_dynamic", M, k, dim=d)
    return _reshape(c, x, list(M.type.shape[:d]) + [1] + list(M.type.shape[d + 1:]))


def _iota(c, n: int, column: bool = True) -> Value:
    """0..n-1 as int64, [n, 1] (or [1, n])."""
    return _t(c, "iota", torch.arange(n, dtype=torch.int64).reshape((n, 1) if column else (1, n)), torch.int64)


def _const(c, base: str, data: torch.Tensor, like: Value) -> Value:
    return _t(c, base, data.to(torch.float64), like.type.dtype)


def _eye(c, n: int, like: Value) -> Value:
    return _const(c, "eye", torch.eye(n), like)


def _full(c, shape, value: float, like: Value) -> Value:
    return _op(c, "full", shape=list(shape), value=value, dtype=like.type.dtype)


def _first_max_row(c, col: Value, k: Value, n: int) -> Value:
    """[..., 1, 1] int64: the first row r >= k of the largest |col[r]| (col is [..., n, 1])."""
    r = col.type.rank
    rows = _iota(c, n)
    below = _op(c, "ge", rows, k)
    mag = _op(c, "where", below, _op(c, "abs", col), _f(c, -1.0, col))
    top = _op(c, "amax", mag, dims=[r - 2], keepdim=True)
    hit = _op(c, "logical_and", _op(c, "eq", mag, top), below)
    # a NaN column has no largest entry: keep the diagonal row
    pick = _op(c, "amin", _op(c, "where", hit, rows, c.const(n, rows)), dims=[r - 2], keepdim=True)
    return _op(c, "where", _op(c, "lt", pick, c.const(n, pick)), pick, k)


def _swap_rows(c, M: Value, k: Value, p: Value, n: int):
    """M with rows k and p exchanged (k an index value, p a [..., 1, 1] int64), and whether they differ."""
    rows = _iota(c, n)
    order = _op(c, "where", _op(c, "eq", rows, k), p, _op(c, "where", _op(c, "eq", rows, p), k, rows))
    idx = _op(c, "expand", order, shape=list(M.type.shape[:-1]) + [M.type.shape[-1]])
    return _op(c, "gather", M, idx, dim=M.type.rank - 2), _op(c, "ne", p, k)


def _eliminate(c, M: Value, n: int, jordan: bool, singular_message=None):
    """Gauss (Jordan) elimination with partial pivoting of the first n columns of M [..., n, n + k].
    Returns (M, product of the pivots [..., 1, 1], sign of the swaps [..., 1, 1])."""
    r = M.type.rank
    one = _full(c, list(M.type.shape[:-2]) + [1, 1], 1.0, M)

    def step(s, k, cur, caps):
        M, det, sign = cur
        rows = _iota(s, n)
        p = _first_max_row(s, _at(s, M, k, r - 1), k, n)
        M, swapped = _swap_rows(s, M, k, p, n)
        sign = _op(s, "mul", sign, _op(s, "where", swapped, _f(s, -1.0, M), _f(s, 1.0, M)))
        row = _at(s, M, k, r - 2)                                                  # [..., 1, n + k]
        piv = _at(s, row, k, r - 1)                                                # [..., 1, 1]
        det = _op(s, "mul", det, piv)
        zero = _op(s, "eq", piv, _f(s, 0.0, piv))
        if singular_message is not None:
            ok = _require(s, _op(s, "logical_not", zero), singular_message)
            piv = _op(s, "where", ok, piv, _f(s, math.nan, piv))
        safe = _op(s, "where", zero, _f(s, 1.0, piv), piv)
        col = _at(s, M, k, r - 1)                                                  # [..., n, 1]
        others = _op(s, "ne", rows, k) if jordan else _op(s, "gt", rows, k)
        factor = _op(s, "where", _op(s, "logical_and", others, _op(s, "logical_not", zero)),
                     _op(s, "div", col, safe), _f(s, 0.0, col))
        M = _op(s, "sub", M, _op(s, "mul", factor, row))
        if jordan:      # the pivot row divided by its pivot
            M = _op(s, "where", _op(s, "eq", rows, k), _op(s, "div", M, safe), M)
        return [M, det, sign]

    return tuple(_loop(c, "elimination", n, [M, one, one], [], step))


def _solve(c, A: Value, B: Value, n: int, message: str) -> Value:
    M = _op(c, "cat", A, B, dim=A.type.rank - 1)
    M, _, _ = _eliminate(c, M, n, True, message)
    r = M.type.rank
    return _op(c, "slice", M, dim=r - 1, start=n, end=M.type.shape[-1], step=1)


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
    T = list(range(r - 2)) + [r - 1, r - 2]

    def step(s, j, cur, caps):
        (L,), (A,) = cur, caps                     # L [..., n, n]: the columns before j, zeros after
        a_col = _at(s, A, j, r - 1)                                       # [..., n, 1]
        Lj = _at(s, L, j, r - 2)                                          # [..., 1, n]
        sj = _op(s, "sub", a_col, _op(s, "matmul", L, _op(s, "permute", Lj, dims=T)))
        d = _at(s, sj, j, r - 2)                                          # [..., 1, 1]
        ok = _require(s, _op(s, "gt", d, _f(s, 0.0, d)),
                      "linalg.cholesky: the matrix is not positive definite (a pivot is not positive)")
        root = _op(s, "sqrt", _op(s, "where", ok, d, _f(s, math.nan, d)))
        col = _op(s, "where", _op(s, "lt", _iota(s, n), j), _f(s, 0.0, sj), _op(s, "div", sj, root))
        return [_op(s, "where", _op(s, "eq", _iota(s, n, column=False), j), col, L)]

    return _loop(c, "cholesky", n, [_full(c, A.type.shape, 0.0, A)], [A], step)[0]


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


def _reflect(c, v: Value, tau: Value, X: Value, T) -> Value:
    """(I - tau v v^T) X."""
    return _op(c, "sub", X, _op(c, "mul", tau, _op(c, "matmul", v, _op(c, "matmul", _op(c, "permute", v, dims=T), X))))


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
    k = min(m, n)
    lead = list(A.type.shape[:-2])
    T = list(range(r - 2)) + [r - 1, r - 2]

    def reflect(s, j, cur, caps):
        R, V, TAU = cur                    # V [..., m, k] and TAU [..., 1, k]: the reflectors so far
        rows = _iota(s, m)
        x = _at(s, R, j, r - 1)                                                 # [..., m, 1]
        tail = _op(s, "where", _op(s, "gt", rows, j), x, _f(s, 0.0, x))
        alpha = _at(s, x, j, r - 2)                                             # [..., 1, 1]
        tn = _op(s, "vector_norm", tail, ord=2.0, dims=[r - 2], keepdim=True)
        norm = _op(s, "vector_norm", _op(s, "cat", alpha, tn, dim=r - 2), ord=2.0, dims=[r - 2], keepdim=True)
        neg = _op(s, "lt", alpha, _f(s, 0.0, alpha))
        beta = _op(s, "where", neg, norm, _op(s, "neg", norm))                 # -sign(alpha) |x|
        still = _op(s, "eq", tn, _f(s, 0.0, tn))                                # nothing to reflect
        denom = _op(s, "where", still, _f(s, 1.0, alpha), _op(s, "sub", alpha, beta))
        bsafe = _op(s, "where", still, _f(s, 1.0, beta), beta)
        tau = _op(s, "where", still, _f(s, 0.0, alpha), _op(s, "div", _op(s, "sub", beta, alpha), bsafe))
        v = _op(s, "where", _op(s, "eq", rows, j), _f(s, 1.0, x), _op(s, "div", tail, denom))   # v_j = 1
        at_j = _op(s, "eq", _iota(s, k, column=False), j)
        return [_reflect(s, v, tau, R, T), _op(s, "where", at_j, v, V), _op(s, "where", at_j, tau, TAU)]

    R, V, TAU = _loop(c, "householder", k, [A, _full(c, lead + [m, k], 0.0, A), _full(c, lead + [1, k], 0.0, A)],
                      [], reflect)
    upper = _t(c, "upper", torch.ones(m, n).triu().bool(), torch.bool)
    R = _op(c, "where", upper, R, _f(c, 0.0, R))       # the reflected entries are zero up to rounding
    Rk = _op(c, "slice", R, dim=r - 2, start=0, end=k, step=1)
    if mode == "r":
        return _op(c, "full", shape=[0], value=0.0, dtype=A.type.dtype), Rk
    qcols = k if mode == "reduced" else m

    def apply(s, i, cur, caps):            # the reflectors last first: j = k - 1 - i
        (Q,), (V, TAU) = cur, caps
        j = _op(s, "sub", s.const(k - 1, i), i)
        return [_reflect(s, _at(s, V, j, r - 1), _at(s, TAU, j, r - 1), Q, T)]

    Q0 = _op(c, "expand", _const(c, "eye", torch.eye(m, qcols), A), shape=lead + [m, qcols])
    Q = _loop(c, "householder_q", k, [Q0], [V, TAU], apply)[0]
    return Q, (Rk if mode == "reduced" else R)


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


def _jacobi_tables(n: int):
    """Per round of _round_robin(n), int64 [R, P] flat indices of (p, p), (q, q), (p, q) and, per index
    j, [R, n]: its partner (itself on a bye), its pair, whether it is the pair's p, whether it has a bye."""
    rounds = _round_robin(n)
    R, P = len(rounds), n // 2
    ip, iq, ipq = (torch.zeros(R, P, dtype=torch.int64) for _ in range(3))
    partner = torch.arange(n, dtype=torch.int64).repeat(R, 1)
    pair = torch.zeros(R, n, dtype=torch.int64)
    first = torch.zeros(R, n, dtype=torch.bool)
    bye = torch.ones(R, n, dtype=torch.bool)
    for r, pairs in enumerate(rounds):
        assert len(pairs) == P
        for i, (p, q) in enumerate(pairs):
            ip[r, i], iq[r, i], ipq[r, i] = p * n + p, q * n + q, p * n + q
            partner[r, p], partner[r, q] = q, p
            pair[r, p] = pair[r, q] = i
            first[r, p] = True
            bye[r, p] = bye[r, q] = False
    return R, P, (ip, iq, ipq, partner, pair, first, bye)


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
    if n >= 2:
        S = _jacobi_converged(c, S, n)
    ev = _reshape(c, _op(c, "index_select", _reshape(c, S, lead + [flat]),
                         _t(c, "jac_diag_idx", torch.arange(n) * (n + 1), torch.int64), dim=len(lead)), lead + [n])
    return _ascending(c, ev, n)


def jacobi_sweep_cap(n: int) -> int:
    """The most sweeps a matrix of n rows gets before eigvalsh refuses (TS505).

    Off(S) is the Frobenius norm of the off diagonal part. Before the asymptotic phase a sweep of
    n (n - 1) / 2 rotations lowers Off^2 by about (1 - 2 / (n (n - 1)))^(n (n - 1) / 2) <= 1/e, the
    bound of the classical method that the cyclic order follows in practice: from Off = ||A|| to
    JACOBI_TOL ||A|| = 2^-16 ||A|| that is ceil(32 ln 2) = 23 sweeps. Then the convergence is
    quadratic (Henrici; Wilkinson for multiple eigenvalues): 2^-16 -> 2^-32 -> 2^-64, below float64's
    2^-53, in ceil(log2(53 / 16)) = 2 sweeps. At the rounding floor Off goes up or down by rounding,
    so a sweep that does not lower it (the stop test) comes with even odds per sweep: 4 sweeps there
    leave 1/16 of runs still going, which the last ceil(log2 n) sweeps of margin (also for the cyclic
    order's sweep growing with n) cover."""
    return math.ceil(32 * math.log(2)) + math.ceil(math.log2(53 / 16)) + 4 + max(1, math.ceil(math.log2(n)))


def _jacobi_converged(c, S: Value, n: int) -> Value:
    """Cyclic Jacobi (round robin order, small angle rotations) on the symmetric S [..., n, n] until
    each matrix converged: Off(S) <= JACOBI_TOL ||A||_F and the last sweep did not lower Off(S) (it
    sits at the rounding floor of the working precision, float32 or float64 alike) or the sweep
    before ended below JACOBI_FINE ||A||_F. A
    converged matrix is frozen (later rounds leave it as it is), so each matrix's result depends on
    its own entries only (batch invariant). A matrix not converged after jacobi_sweep_cap(n) sweeps
    (NaN entries never converge) stops the program (TS505): eigenvalues are either converged or
    not returned."""
    r = S.type.rank
    lead = list(S.type.shape[:-2])
    flat = n * n
    R, P, tables = _jacobi_tables(n)
    cap = jacobi_sweep_cap(n)
    both = [r - 2, r - 1]
    norm = _op(c, "vector_norm", S, ord=2.0, dims=both, keepdim=True)                     # [..., 1, 1]
    tol = _op(c, "mul", norm, _f(c, JACOBI_TOL, norm))
    fine = _op(c, "mul", norm, _f(c, JACOBI_FINE, norm))

    def off_norm(s, S):
        offd = _t(s, "off_diagonal", ~torch.eye(n, dtype=torch.bool), torch.bool)
        return _op(s, "vector_norm", _op(s, "where", offd, S, _f(s, 0.0, S)), ord=2.0, dims=both, keepdim=True)

    def step(s, k, cur, caps):
        t, S, prev, done = cur
        tol, fine = caps
        rr = _op(s, "remainder", t, s.const(R, t))
        ip, iq, ipq, partner, pair, first, bye = (
            _op(s, "select_dynamic", _t(s, nm, tab, tab.dtype), rr, dim=0)
            for nm, tab in zip(("jac_pp", "jac_qq", "jac_pq", "jac_partner", "jac_pair", "jac_first", "jac_bye"),
                               tables))
        Sf = _reshape(s, S, lead + [flat])
        app, aqq, apq = (_op(s, "index_select", Sf, ix, dim=len(lead)) for ix in (ip, iq, ipq))
        # tan of the small angle (|theta| <= pi/4) that zeroes apq: 2 apq sign(d) / (|d| + hypot(d, 2 apq)),
        # d = aqq - app, sign(0) = +; no division by apq, so a converged (tiny) apq keeps a finite gradient.
        # Only the small angle rule converges quadratically; the diagonal place an eigenvalue ends in
        # is then a rounding choice, so the result is put in order by _ascending (continuous).
        d = _op(s, "sub", aqq, app)
        two_a = _op(s, "mul", apq, _f(s, 2.0, apq))
        ad = _op(s, "abs", d)
        big = _op(s, "maximum", ad, _op(s, "abs", two_a))
        none = _op(s, "eq", big, _f(s, 0.0, big))
        bs = _op(s, "where", none, _f(s, 1.0, big), big)
        u, v = _op(s, "div", d, bs), _op(s, "div", two_a, bs)
        inner = _op(s, "add", _op(s, "mul", u, u), _op(s, "mul", v, v))          # in [1, 2] unless none
        hyp = _op(s, "mul", bs, _op(s, "sqrt", _op(s, "where", none, _f(s, 1.0, inner), inner)))
        den = _op(s, "where", none, _f(s, 1.0, big), _op(s, "add", ad, hyp))
        signed = _op(s, "where", _op(s, "lt", d, _f(s, 0.0, d)), _op(s, "neg", two_a), two_a)
        tan = _op(s, "where", none, _f(s, 0.0, apq), _op(s, "div", signed, den))
        cs = _op(s, "rsqrt", _op(s, "add", _f(s, 1.0, tan), _op(s, "mul", tan, tan)))
        sn = _op(s, "mul", tan, cs)
        # G[p, p] = G[q, q] = c, G[p, q] = s, G[q, p] = -s: per index j, G[j, j] = c_j and
        # G[partner(j), j] = w_j (s for a q, -s for a p); 1 and 0 on a bye
        cj = _op(s, "index_select", cs, pair, dim=len(lead))
        sj = _op(s, "index_select", sn, pair, dim=len(lead))
        cj = _op(s, "where", bye, _f(s, 1.0, cj), cj)
        wj = _op(s, "where", bye, _f(s, 0.0, sj), _op(s, "where", first, _op(s, "neg", sj), sj))
        c_col, w_col = _reshape(s, cj, lead + [1, n]), _reshape(s, wj, lead + [1, n])
        X = _op(s, "add", _op(s, "mul", S, c_col),
                _op(s, "mul", _op(s, "index_select", S, partner, dim=r - 1), w_col))       # S G
        c_row, w_row = _reshape(s, cj, lead + [n, 1]), _reshape(s, wj, lead + [n, 1])
        rotated = _op(s, "add", _op(s, "mul", X, c_row),
                      _op(s, "mul", _op(s, "index_select", X, partner, dim=r - 2), w_row))   # G^T X
        S2 = _op(s, "where", done, S, rotated)                    # a converged matrix stays as it is
        # at the end of each sweep: converged = Off <= tol and either the sweep did not lower Off at all
        # (the rounding floor of the working precision; "no longer halving" stopped a cluster of close
        # eigenvalues, still converging, at 1e-10) or the sweep before already ended below `fine` (a
        # float64 run whose Off keeps shrinking under rounding, svdvals 150 x 120, is done there)
        end = _op(s, "eq", rr, s.const(R - 1, rr))
        off = off_norm(s, S2)
        conv = _op(s, "logical_and", _op(s, "le", off, tol),
                   _op(s, "logical_or", _op(s, "ge", off, prev), _op(s, "le", prev, fine)))
        done2 = _op(s, "logical_or", done, _op(s, "logical_and", end, conv))
        prev2 = _op(s, "where", _op(s, "logical_and", end, _op(s, "logical_not", done)), off, prev)
        return [_op(s, "add", t, s.const(1, t)), S2, prev2, done2]

    def going(s, cur, caps):
        t, S, prev, done = cur
        left = _op(s, "amin", _op(s, "cast", done, dtype=torch.int64), dims=list(range(r)), keepdim=False)
        return [_op(s, "logical_and", _op(s, "eq", left, s.const(0, left)), _op(s, "lt", t, s.const(cap * R, t)))]

    t0 = _t(c, "jac_step", torch.tensor(0, dtype=torch.int64), torch.int64)
    prev0 = _op(c, "full", shape=lead + [1, 1], value=math.inf, dtype=S.type.dtype)
    done0 = _op(c, "full", shape=lead + [1, 1], value=False, dtype=torch.bool)
    _, S, _, done = _loop(c, "jacobi", 0, [t0, S, prev0, done0], [tol, fine], step, cond=going)
    ok = _require(c, done, f"linalg eigvalsh/svdvals: the Jacobi iteration did not converge in {cap} sweeps "
                           f"(n = {n}; NaN or infinite entries never do)")
    return _op(c, "where", ok, S, _f(c, math.nan, S))


def _ascending(c, v: Value, n: int) -> Value:
    """v [..., n] in ascending order by an odd even transposition network (n rounds of min / max of
    neighbours): a continuous function of v, so a float32 run whose Jacobi left the eigenvalues in
    other diagonal places than float64 gives the same order (a sort's choices are not continuous)."""
    if n < 2:
        return v
    d = v.type.rank - 1
    partner = torch.arange(n, dtype=torch.int64).repeat(2, 1)
    low = torch.ones(2, n, dtype=torch.bool)
    for par in (0, 1):
        for i in range(par, n - 1, 2):
            partner[par, i], partner[par, i + 1] = i + 1, i
            low[par, i + 1] = False

    def step(s, k, cur, caps):
        (v,) = cur
        par = _op(s, "remainder", k, s.const(2, k))
        part = _op(s, "select_dynamic", _t(s, "oe_partner", partner, torch.int64), par, dim=0)
        lo = _op(s, "select_dynamic", _t(s, "oe_low", low, torch.bool), par, dim=0)
        w = _op(s, "index_select", v, part, dim=d)
        return [_op(s, "where", lo, _op(s, "minimum", v, w), _op(s, "maximum", v, w))]

    return _loop(c, "ascending", n, [v], [], step)[0]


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

    def horner(st, i, cur, caps):          # I + X/1 (I + X/2 (I + ...)): step i multiplies by 1/(18 - i)
        (E,), (X, eye) = cur, caps
        coef = _op(st, "select_dynamic", _const(st, "expm_coef", torch.tensor(
            [1.0 / k for k in range(TAYLOR_DEGREE, 0, -1)], dtype=torch.float64), X), i, dim=0)
        return [_op(st, "add", eye, _op(st, "mul", _op(st, "matmul", X, E), coef))]

    E = _loop(c, "expm_series", TAYLOR_DEGREE, [eye], [X, eye], horner)[0]

    def square(st, i, cur, caps):
        (E,), (s,) = cur, caps
        return [_op(st, "where", _op(st, "gt", s, i), _op(st, "matmul", E, E), E)]

    return _loop(c, "expm_squarings", MAX_SQUARINGS, [E], [s], square)[0]
