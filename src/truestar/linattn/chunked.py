"""The chunked form of the recurrence in plain PyTorch, written from the math (docs/LINEAR_ATTENTION.md).

The sequence is cut into chunks of ``chunk`` steps. Inside a chunk everything is a matrix product;
only the state is carried from chunk to chunk. With ``c_i`` the running sum of the log decays
inside the chunk (``c_i = g_1 + ... + g_i``, per head or per key channel) and S the state before
the chunk:

* every step's own contribution decays to step i by ``exp(c_i - c_j)`` (never above 1, since every
  g is at most 0), and the start state by ``exp(c_i)``;
* rule ``add``: ``o_i = scale * ((q_i * exp(c_i)) S + sum_{j <= i} A_ij v_j)`` with
  ``A_ij = sum_d q_id k_jd exp(c_id - c_jd)``;
* rule ``delta``: the step is an ``add`` step with the pseudo value
  ``u_i = beta_i (v_i - k_i^T D_i S_{i-1})``. Writing ``D_i S_{i-1}`` out gives the unit lower
  triangular system ``(I + M) U = diag(beta) (V - Kc S)`` with
  ``M_ij = beta_i sum_d k_id k_jd exp(c_id - c_jd)`` for ``j < i`` and ``Kc_i = k_i * exp(c_i)``,
  so ``U = Wv - Wk S`` where ``Wv`` and ``Wk`` solve that system for ``beta V`` and ``beta Kc``.
  ``Wv`` and ``Wk`` depend on the chunk's own inputs only;
* the next state is ``exp(c_C) S + sum_j (k_j * exp(c_C - c_j)) u_j^T``.

Each identity is exact in real arithmetic for every chunk size, so the output does not depend on
``chunk`` except through rounding (tests/test_linattn.py measures how much it does). The state is
carried in float32 for 16 and 32 bit inputs and in float64 for float64 inputs. Everything here is
differentiable by autograd; it is the CPU path, the backward of the Triton kernels, and the
"eager PyTorch" speed baseline.
"""

from __future__ import annotations

from typing import Optional

import torch

from .reference import LinAttnError, check_args, decay_kind


def _state_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _parts(q, k, v, g, beta, rule, chunk, state_dtype=None):
    """Everything that depends on a chunk's own inputs only (no state), for all chunks at once."""
    if not isinstance(chunk, int) or chunk < 1:
        raise LinAttnError(f"[TS1061] chunk must be a positive int, got {chunk!r}")
    B, T, H = q.shape[0], q.shape[1], q.shape[2]
    dv = v.shape[-1]
    kind = decay_kind(g, k)
    sd = state_dtype or _state_dtype(v.dtype)
    C = chunk
    N = -(-T // C) if T else 0
    pad = N * C - T

    def prep(x):  # [B, T, H, ...] -> [B, H, N, C, ...] in the state dtype, zero padded at the end
        x = x.to(sd).transpose(1, 2)
        if pad:
            x = torch.nn.functional.pad(x, (0, 0) * (x.dim() - 3) + (0, pad))
        return x.reshape(B, H, N, C, *x.shape[3:])

    # padding steps have k = v = 0 and g = 0: they leave the state unchanged and only add outputs
    # that are cut off below, so padding is exact
    qc, kc, vc = prep(q), prep(k), prep(v)
    if kind == "none":
        cum = torch.zeros(B, H, N, C, dtype=sd, device=q.device)
    elif kind == "scalar":
        cum = torch.cumsum(prep(g[..., None])[..., 0], dim=3)         # [B, H, N, C]
    else:
        cum = torch.cumsum(prep(g), dim=3)                            # [B, H, N, C, dk]
    if kind == "channel":
        decay_q = torch.exp(cum)                                      # [B, H, N, C, dk]
        decay_end = torch.exp(cum[:, :, :, -1:, :] - cum)             # to the chunk's end
        diff = cum[:, :, :, :, None, :] - cum[:, :, :, None, :, :]    # c_i - c_j, [.., C, C, dk]
    else:
        decay_q = torch.exp(cum)[..., None]
        decay_end = torch.exp(cum[:, :, :, -1:] - cum)[..., None]
        diff = (cum[:, :, :, :, None] - cum[:, :, :, None, :])[..., None]
    idx = torch.arange(C, device=q.device)
    lower = idx[:, None] >= idx[None, :]                              # j <= i
    strict = idx[:, None] > idx[None, :]                              # j < i
    # exp only where j <= i, so a masked entry can never overflow and give inf * 0
    neg = torch.tensor(float("-inf"), dtype=sd, device=q.device)
    pair = torch.exp(torch.where(lower[..., None], diff, neg))        # [B, H, N, C, C, dk or 1]
    if kind == "channel":
        A = torch.einsum("bhnid,bhnjd,bhnijd->bhnij", qc, kc, pair)
    else:
        A = torch.einsum("bhnid,bhnjd->bhnij", qc, kc) * pair[..., 0]
    q_start = qc * decay_q                                            # q_i * exp(c_i)
    k_end = kc * decay_end                                            # k_j * exp(c_C - c_j)
    if kind == "channel":
        state_decay = torch.exp(cum[:, :, :, -1, :])[..., None]       # [B, H, N, dk, 1]
    else:
        state_decay = torch.exp(cum[:, :, :, -1])[..., None, None]    # [B, H, N, 1, 1]

    if rule == "delta":
        bc = prep(beta[..., None])                                    # [B, H, N, C, 1]
        if kind == "channel":
            kk = torch.einsum("bhnid,bhnjd,bhnijd->bhnij", kc, kc, pair)
        else:
            kk = torch.einsum("bhnid,bhnjd->bhnij", kc, kc) * pair[..., 0]
        M = torch.where(strict, kk, torch.zeros((), dtype=sd, device=q.device)) * bc
        eye = torch.eye(C, dtype=sd, device=q.device)
        rhs = torch.cat([bc * vc, bc * (kc * decay_q)], dim=-1)       # [B, H, N, C, dv + dk]
        W = torch.linalg.solve_triangular(eye + M, rhs, upper=False, unitriangular=True)
        Wv, Wk = W[..., :dv], W[..., dv:]

    out = dict(sd=sd, N=N, vc=vc, A=A, q_start=q_start, k_end=k_end, state_decay=state_decay)
    if rule == "delta":
        out.update(Wv=Wv, Wk=Wk)
    return out


def _loop(p, S, rule, scale, B, H, T, C, dv, out_dtype):
    """The plain per chunk loop: four (add: three) small products per chunk."""
    N = p["N"]
    outs = []
    for n in range(N):
        U = p["vc"][:, :, n] if rule == "add" else p["Wv"][:, :, n] - p["Wk"][:, :, n] @ S
        outs.append((p["q_start"][:, :, n] @ S + p["A"][:, :, n] @ U) * scale)
        S = p["state_decay"][:, :, n] * S + p["k_end"][:, :, n].transpose(-1, -2) @ U
    o = torch.stack(outs, dim=2).reshape(B, H, N * C, dv)[:, :, :T]
    return o.transpose(1, 2).to(out_dtype), S


def _stack_like(xs, dim):
    """torch.stack, keeping the layout of the last two axes of the pieces (a column major piece stays
    column major inside the stack), so a batched product sees the same matrices as the per piece ones."""
    x0 = xs[0]
    if x0.dim() >= 2 and x0.stride(-2) == 1 and x0.stride(-1) != 1:
        return torch.stack([x.transpose(-1, -2) for x in xs], dim=dim).transpose(-1, -2)
    return torch.stack(xs, dim=dim)


def _batched(p, S, rule, scale, B, H, T, C, dv, out_dtype):
    """Only the state is sequential: every product that does not need the state of its own chunk runs
    once for all N chunks as one batched product (add: 1 product per chunk in the loop instead of 3,
    and that one became an elementwise update; delta: 2 instead of 4)."""
    N = p["N"]
    states = [S]
    if rule == "add":
        U = p["vc"]
        kv = p["k_end"].transpose(-1, -2) @ U                         # [B, H, N, dk, dv]
        for n in range(N):
            S = p["state_decay"][:, :, n] * S + kv[:, :, n]
            states.append(S)
    else:
        us = []
        for n in range(N):
            Un = p["Wv"][:, :, n] - p["Wk"][:, :, n] @ S
            us.append(Un)
            S = p["state_decay"][:, :, n] * S + p["k_end"][:, :, n].transpose(-1, -2) @ Un
            states.append(S)
        U = _stack_like(us, 2)
    S_before = _stack_like(states[:-1], 2)                            # the state entering each chunk
    o = ((p["q_start"] @ S_before + p["A"] @ U) * scale).reshape(B, H, N * C, dv)[:, :, :T]
    return o.transpose(1, 2).to(out_dtype), S


# Signature -> True when the batched form gave the loop's bits on its first call. Batched products go
# through the BLAS's batched kernels, whose choice (and so the summation order inside one small
# matrix product) may depend on the batch count; it does not for most shapes measured (2026-11-25)
# but does for some (float64 with a 256 wide key). So equality is never assumed: the first call of
# every signature (shapes, strides, dtypes, rule, chunk, thread count) runs both forms and compares
# them bit for bit, and only a signature that matched runs the batched form afterwards. The output
# is therefore always the loop's bits.
_batched_ok: dict = {}


def _sig(p, S, rule, chunk):
    ts = [p[k] for k in ("vc", "A", "q_start", "k_end", "state_decay", "Wv", "Wk") if k in p]
    return (rule, chunk, str(S.dtype), tuple(S.shape), tuple(S.stride()), torch.get_num_threads(), str(S.device),
            tuple((tuple(t.shape), t.stride()) for t in ts))


def chunked(q, k, v, g=None, beta=None, *, rule: str = "add", chunk: int = 64, scale: float = 1.0,
            initial_state: Optional[torch.Tensor] = None, state_dtype: Optional[torch.dtype] = None):
    """Chunked recurrence. Returns (o [B, T, H, dv] in v's dtype, final state [B, H, dk, dv]).

    The first call per signature runs both the per chunk loop and the batched form and returns the
    loop's result; the batched form is used afterwards only when it matched bit for bit.

    Args:
        q: queries [B, T, H, dk].
        k: keys [B, T, H, dk].
        v: values [B, T, H, dv].
        g: log decay, [B, T, H] (scalar per head) or [B, T, H, dk] (per key channel); None for no decay.
        beta: delta rule write strengths [B, T, H]; None for the add rule.
        rule: ``"add"`` or ``"delta"``.
        chunk: chunk size.
        scale: factor on the outputs.
        initial_state: state [B, H, dk, dv] before the first token; None is zeros.
        state_dtype: dtype of the state; None is float64 for float64 values, else float32.
    """
    B, T, H, dk, dv = check_args(q, k, v, g, beta, rule, initial_state)
    p = _parts(q, k, v, g, beta, rule, chunk, state_dtype)
    sd = p["sd"]
    S = (torch.zeros(B, H, dk, dv, dtype=sd, device=q.device) if initial_state is None
         else initial_state.to(sd))
    if not p["N"]:
        return torch.zeros(B, H, 0, dv, dtype=sd, device=q.device).transpose(1, 2).to(v.dtype), S
    args = (p, S, rule, scale, B, H, T, chunk, dv, v.dtype)
    # under autograd the loop runs, so the backward graph (and its bits) is the loop's
    tracked = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state))
    if tracked:
        return _loop(*args)
    sig = _sig(p, S, rule, chunk)
    ok = _batched_ok.get(sig)
    if ok:
        return _batched(*args)
    if ok is None:
        lo, ls = _loop(*args)
        bo, bs = _batched(*args)
        _batched_ok[sig] = bool(torch.equal(lo, bo) and torch.equal(ls, bs))
        return lo, ls
    return _loop(*args)


def chunk_loop(q, k, v, g=None, beta=None, *, rule: str = "add", chunk: int = 64, scale: float = 1.0,
               initial_state: Optional[torch.Tensor] = None, batched: bool = False):
    """One form only, without the first call comparison: the plain per chunk loop (the yardstick of
    ``chunked``) or, with ``batched=True``, the batched form. Same arguments and results as ``chunked``."""
    B, T, H, dk, dv = check_args(q, k, v, g, beta, rule, initial_state)
    p = _parts(q, k, v, g, beta, rule, chunk)
    S = (torch.zeros(B, H, dk, dv, dtype=p["sd"], device=q.device) if initial_state is None
         else initial_state.to(p["sd"]))
    if not p["N"]:
        return torch.zeros(B, H, 0, dv, dtype=p["sd"], device=q.device).transpose(1, 2).to(v.dtype), S
    return (_batched if batched else _loop)(p, S, rule, scale, B, H, T, chunk, dv, v.dtype)
