"""Anchored decode: token by token outputs that are bitwise the outputs of the whole sequence call.

``linear_attention`` over a whole sequence (training, the trainer's log probabilities) cuts the
sequence into chunks of C steps counted from its first token. A decode that runs the recurrence one
token at a time sums in another order, so its outputs differ from the trainer's in the last bits.
The anchored decode keeps the chunks where the whole sequence call has them:

* the state at the last chunk boundary (a multiple of C tokens from the start) and the inputs of the
  r < C tokens since it (the tail, float32: every input dtype the kernels take converts to float32
  exactly, and the kernels compute in float32);
* a call with T new tokens runs the chunk kernel on the tail followed by the new tokens, from the
  boundary state. Row i of a chunk depends only on rows 0 .. i of that chunk (every masked score is
  an exact zero), so the new rows get exactly the bits the whole sequence call gives them; every
  chunk the call completes is folded into the boundary state by the chunk kernel's own update, and
  the rows after the last full chunk become the next tail.

The whole sequence call and the anchored call run one compiled kernel (triton_kernels._la_fwd, or
_la_fwd_split at key width 128, and _la_prep; every flag that tells them apart is a runtime
value and nothing is specialized on the length, the strides or the alignment), so the reduction
orders are the same by construction, not by coincidence of two binaries. Rows of a batch may sit at different positions (one tail length per
row); a row's bits never depend on the other rows. Each call may bring any number of tokens per row
(a prompt, one token, a multi token piece), the same number for every row of the call.

Equality holds against ``linear_attention(..., impl="triton", passes=1)`` (the default for every
call that is not a decode of at most ``STEP_MAX_T`` steps) at the same chunk, the same dot precision
(``allow_tf32``) and the same initial state, for every rule and decay kind, docs/LINEAR_ATTENTION.md
section 15. A trainer that left pads its sequences moves the chunk anchors and loses the equality;
pad on the right. No gradient: the anchored decode samples, the trainer differentiates.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from ..kernel import verify as KV
from . import triton_kernels as TK
from .op import LinAttnMismatchError, tolerance
from .reference import LinAttnError, check_args, decay_kind, recurrent

_verified: set = set()
STATS = {"checks": 0}


class AnchoredState:
    """The decode state of one layer: the boundary state ``S`` [B, H, dk, dv] float32, the tail
    (two buffers, read one, write the other) and the tail length per row ``n`` (int32 [B]).

    Args:
        B: batch rows.
        H: heads.
        dk: key width.
        dv: value width.
        rule: ``"add"`` or ``"delta"``.
        decay: ``"none"``, ``"scalar"`` or ``"channel"``.
        device: a CUDA device; any other device raises LinAttnError (TS1061), as does a missing Triton.
        initial_state: state [B, H, dk, dv] before the first token (copied as float32); None is zeros.
        chunk: chunk size C of the Triton config; None lets ``triton_kernels.config`` choose.
        deterministic: pin the deterministic config; None follows
            ``torch.are_deterministic_algorithms_enabled()``.
        allow_tf32: run the dot products in TF32.

    Raises:
        LinAttnError: TS1061 for a bad rule, decay, device, head dims or initial state shape.
    """

    def __init__(self, B: int, H: int, dk: int, dv: int, *, rule: str, decay: str, device,
                 initial_state: Optional[torch.Tensor] = None, chunk: Optional[int] = None,
                 deterministic: Optional[bool] = None, allow_tf32: bool = False):
        if rule not in ("add", "delta"):
            raise LinAttnError(f"[TS1061] rule must be 'add' or 'delta', got {rule!r}")
        if decay not in ("none", "scalar", "channel"):
            raise LinAttnError(f"[TS1061] decay must be 'none', 'scalar' or 'channel', got {decay!r}")
        device = torch.device(device)
        if device.type != "cuda" or not TK.available():
            raise LinAttnError("[TS1061] the anchored decode runs the Triton chunk kernels (CUDA); elsewhere "
                               "run linear_attention over the whole sequence")
        if TK.kernel_supports(decay, dk, dv) is not None:
            raise LinAttnError(f"[TS1061] {TK.kernel_supports(decay, dk, dv)}")
        if deterministic is None:
            deterministic = torch.are_deterministic_algorithms_enabled()
        self.B, self.H, self.dk, self.dv = B, H, dk, dv
        self.rule, self.decay, self.allow_tf32 = rule, decay, bool(allow_tf32)
        self.cfg = TK.config(B, H, dk, dv, deterministic=deterministic, chunk=chunk, allow_tf32=allow_tf32,
                             decay=decay)
        TK.check_config(self.cfg, dk, dv, deterministic)
        C, BK = self.cfg["CHUNK"], self.cfg["BK"]
        self.TW = TK.tail_width(BK, TK._pow2(dv))
        self.S = torch.zeros(B, H, dk, dv, dtype=torch.float32, device=device)
        if initial_state is not None:
            if tuple(initial_state.shape) != (B, H, dk, dv):
                raise LinAttnError(f"[TS1061] initial_state must be [B={B}, H={H}, dk={dk}, dv={dv}], got "
                                   f"{tuple(initial_state.shape)}")
            self.S.copy_(initial_state.to(torch.float32))
        self.tails = torch.zeros(2, B * H * C * self.TW, dtype=torch.float32, device=device)
        self.ns = torch.zeros(2, B, dtype=torch.int32, device=device)
        self.cur = 0
        self.tokens = 0          # tokens seen per row (the same for every row of a state built by calls)
        self.last: Dict[str, object] = {}

    @property
    def chunk(self) -> int:
        """The chunk size C of the kernel config."""
        return self.cfg["CHUNK"]

    @property
    def n(self) -> torch.Tensor:
        """Tokens since the last chunk boundary, per row."""
        return self.ns[self.cur]

    def tail(self) -> torch.Tensor:
        """The tail buffer read by the next call, as [B, H, C, TW]."""
        return self.tails[self.cur].view(self.B, self.H, self.chunk, self.TW)

    @staticmethod
    def cat(states) -> "AnchoredState":
        """One state with the rows of several (same layer kind and dims), in order: rows that sit at
        different positions decode together, each with its own tail.

        Args:
            states: a non empty sequence of ``AnchoredState`` with equal H, dk, dv, rule, decay,
                ``allow_tf32`` and config; otherwise LinAttnError (TS1061).
        """
        s0 = states[0]
        for s in states[1:]:
            if (s.H, s.dk, s.dv, s.rule, s.decay, s.allow_tf32, s.cfg) != (s0.H, s0.dk, s0.dv, s0.rule, s0.decay,
                                                                          s0.allow_tf32, s0.cfg):
                raise LinAttnError("[TS1061] anchored states of different layers or configs cannot be joined")
        out = object.__new__(AnchoredState)
        out.__dict__.update(s0.__dict__)
        out.B = sum(s.B for s in states)
        out.S = torch.cat([s.S for s in states], 0).contiguous()
        out.tails = torch.stack([torch.cat([s.tails[s.cur] for s in states]),
                                 torch.zeros_like(torch.cat([s.tails[s.cur] for s in states]))])
        out.ns = torch.stack([torch.cat([s.ns[s.cur] for s in states]), torch.zeros(out.B, dtype=torch.int32,
                                                                                     device=s0.S.device)])
        out.cur = 0
        out.tokens = max(s.tokens for s in states)
        out.last = {}
        return out

    def select(self, rows) -> "AnchoredState":
        """A new state holding the given rows (a LongTensor or list of row indices), in that order:
        regroup a batch however the sampler likes; each row keeps its own bits.

        Args:
            rows: row indices into this state; a row may repeat.
        """
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.S.device)
        out = object.__new__(AnchoredState)
        out.__dict__.update(self.__dict__)
        out.B = int(rows.numel())
        out.S = self.S.index_select(0, rows).contiguous()
        t = self.tails.view(2, self.B, -1).index_select(1, rows)
        out.tails = t.reshape(2, -1).contiguous()
        out.ns = self.ns.index_select(1, rows).contiguous()
        out.cfg = dict(self.cfg)          # the launch config depends on the head dims only
        out.last = {}
        return out


def _reference_check(st: AnchoredState, q, k, v, g, beta, scale, S_before, tail_before, n_before, o):
    """Float64 recurrence of every row's tail plus new tokens from the boundary state it started
    from; compares the new outputs and the new boundary state per element."""
    STATS["checks"] += 1
    C, BK, dk, dv = st.chunk, st.cfg["BK"], st.dk, st.dv
    BDV = TK._pow2(dv)
    T = q.shape[1]
    errors = {"o": 0.0, "boundary_state": 0.0}
    tb = tail_before.view(st.B, st.H, C, st.TW).transpose(1, 2).double()       # [B, C, H, TW]
    for b in range(st.B):
        rb = int(n_before[b])
        L = rb + T
        cat = lambda tcols, x: torch.cat([tb[b:b + 1, :rb, :, tcols], x[b:b + 1].double()], 1)  # noqa: E731
        qq = cat(slice(0, dk), q)
        kk = cat(slice(BK, BK + dk), k)
        vv = cat(slice(3 * BK, 3 * BK + dv), v)
        gg = None
        if st.decay == "scalar":
            gg = cat(2 * BK, g)
        elif st.decay == "channel":
            gg = cat(slice(2 * BK, 2 * BK + dk), g)
        bb = cat(3 * BK + BDV, beta) if st.rule == "delta" else None
        nt = L // C
        sl = lambda x, a, z: None if x is None else x[:, a:z]  # noqa: E731
        s0 = S_before[b:b + 1].double()
        o1, s1 = recurrent(sl(qq, 0, nt * C), sl(kk, 0, nt * C), sl(vv, 0, nt * C), sl(gg, 0, nt * C),
                           sl(bb, 0, nt * C), rule=st.rule, scale=scale, initial_state=s0)
        o2, _ = recurrent(sl(qq, nt * C, L), sl(kk, nt * C, L), sl(vv, nt * C, L), sl(gg, nt * C, L),
                          sl(bb, nt * C, L), rule=st.rule, scale=scale, initial_state=s1)
        o_ref = torch.cat([o1, o2], 1)[:, rb:]
        tol = tolerance(v.dtype, max(L, st.tokens + T), dk, C, st.allow_tf32)
        checks = [("o", o[b:b + 1], o_ref)]
        if nt:
            checks.append(("boundary_state", st.S[b:b + 1], s1))
        for what, out, ref in checks:
            c = KV.compare_torch(what, out, ref, tol, KV.FLOOR_REDUCE)
            errors[what] = max(errors[what], c.error)
            if not c.ok:
                raise LinAttnMismatchError(
                    f"[TS1060] anchored decode (rule {st.rule}, decay {st.decay}, config {st.cfg}): {what} of row "
                    f"{b} differs from the float64 recurrence by {c.error:.3e} at {c.at} (tolerance {tol:.3e}).")
    return errors


def anchored_step(st: AnchoredState, q, k, v, g=None, beta=None, *, scale: Optional[float] = None) -> torch.Tensor:
    """Feed T >= 0 new tokens per row (q, k [B, T, H, dk], v [B, T, H, dv], g [B, T, H] or
    [B, T, H, dk], beta [B, T, H] for the delta rule) and return their outputs [B, T, H, dv] in v's
    dtype: bitwise the rows the whole sequence call gives these positions. The state advances in
    place. The first call per signature is checked against the float64 recurrence (TS1060).

    Args:
        st: the state of this layer; advanced in place.
        q: queries [B, T, H, dk].
        k: keys [B, T, H, dk].
        v: values [B, T, H, dv].
        g: log decay, [B, T, H] (scalar per head) or [B, T, H, dk] (per key channel); None for no decay.
        beta: delta rule write strengths [B, T, H]; None for the add rule.
        scale: factor on the outputs; None is 1.

    Raises:
        LinAttnError: TS1061 when the shapes, decay kind, device or dtype do not match the state, or an
            input requires grad.
        LinAttnMismatchError: TS1060 when the checked call differs from the float64 recurrence.
    """
    B, T, H, dk, dv = check_args(q, k, v, g, beta, st.rule, None)
    if (B, H, dk, dv) != (st.B, st.H, st.dk, st.dv):
        raise LinAttnError(f"[TS1061] this anchored state is for B={st.B}, H={st.H}, dk={st.dk}, dv={st.dv}; "
                           f"got B={B}, H={H}, dk={dk}, dv={dv}")
    if decay_kind(g, k) != st.decay:
        raise LinAttnError(f"[TS1061] this anchored state has decay {st.decay!r}, the call gives {decay_kind(g, k)!r}")
    if not q.is_cuda or q.device != st.S.device:
        raise LinAttnError(f"[TS1061] the anchored state lives on {st.S.device}; got inputs on {q.device}")
    if q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise LinAttnError(f"[TS1061] the Triton kernels take float32, float16 or bfloat16, got {q.dtype}")
    if torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in (q, k, v, g, beta)):
        raise LinAttnError("[TS1061] the anchored decode has no backward (it samples); the trainer runs "
                           "linear_attention over the whole sequence")
    scale = 1.0 if scale is None else float(scale)
    mode = KV.verify_mode()
    sig = (B, T, H, dk, dv, str(q.dtype), str(v.dtype), st.rule, st.decay, tuple(sorted(st.cfg.items())),
           st.allow_tf32, str(q.device))
    check = mode == "all" or (mode == "first" and sig not in _verified)
    if check:
        S_before, tail_before, n_before = st.S.clone(), st.tails[st.cur].clone(), st.n.cpu()
    c = st.cur
    anch = {"tail": st.tails[c], "tout": st.tails[1 - c], "n": st.ns[c], "nout": st.ns[1 - c], "sb": st.S}
    o, _ = TK._launch(q, k, v, g, beta, rule=st.rule, scale=scale, initial_state=st.S, cfg=st.cfg,
                      allow_tf32=st.allow_tf32, store_state=False, anch=anch)
    st.cur = 1 - c
    errors = {}
    if check:
        errors = _reference_check(st, q, k, v, g, beta, scale, S_before, tail_before, n_before, o)
        _verified.add(sig)
    st.tokens += T
    st.last = {"impl": "triton anchored", "config": dict(st.cfg), "checked": check, "errors": errors}
    return o


def anchored_final_state(st: AnchoredState) -> torch.Tensor:
    """The state ``linear_attention(..., output_final_state=True)`` returns for the whole sequence
    so far, bitwise: the boundary state with the tail folded in by the chunk kernel's update (a
    padded last chunk, exactly as the whole sequence call folds it). The anchored state is not
    changed.

    Args:
        st: the anchored state.

    Returns:
        The state [B, H, dk, dv], float32.
    """
    dev = st.S.device
    B, H, dk, dv = st.B, st.H, st.dk, st.dv
    z = torch.zeros(B, 0, H, dk, dtype=torch.float32, device=dev)
    zv = torch.zeros(B, 0, H, dv, dtype=torch.float32, device=dev)
    g = None if st.decay == "none" else (torch.zeros(B, 0, H, device=dev) if st.decay == "scalar" else z)
    beta = torch.zeros(B, 0, H, device=dev) if st.rule == "delta" else None
    c = st.cur
    S = st.S.clone()
    tout = st.tails[1 - c].clone()
    nout = st.ns[1 - c].clone()
    anch = {"tail": st.tails[c], "tout": tout, "n": st.ns[c], "nout": nout, "sb": S}
    _, sf = TK._launch(z, z, zv, g, beta, rule=st.rule, scale=1.0, initial_state=S, cfg=st.cfg,
                       allow_tf32=st.allow_tf32, store_state=True, anch=anch)
    return sf


def reset() -> None:
    _verified.clear()
    _call_verified.clear()


__all__ = ["AnchoredState", "anchored_step", "anchored_final_state", "LinAttnDecoder", "anchored_call",
           "anchored_reference", "tail_shape"]


class LinAttnDecoder:
    """One layer's decode state in the decode mode of ``op.decode_mode`` (fixed when it is built).

    * ``"trainer"``: an ``AnchoredState``; every output is bitwise the whole sequence call's (CUDA).
    * ``"fast"``: the running state; calls of at most ``triton_kernels.STEP_MAX_T`` tokens run the one
      step kernel (CUDA), longer ones the chunk kernels from the state, the CPU the chunked form.
      Deterministic and batch invariant, not the whole sequence call's bits.

    A policy invariant executor builds its decoders inside ``truestar.options(linattn_decode="trainer")``
    (or passes ``mode="trainer"``); plain generation leaves the default.

    Example:
        import torch
        from truestar.linattn import LinAttnDecoder

        dec = LinAttnDecoder(1, 2, 4, 4, rule="add", decay="none", device="cpu")
        o = dec.step(torch.randn(1, 3, 2, 4), torch.randn(1, 3, 2, 4), torch.randn(1, 3, 2, 4))
        assert o.shape == (1, 3, 2, 4) and dec.mode == "fast"

    Args:
        B: batch rows.
        H: heads.
        dk: key width.
        dv: value width.
        rule: ``"add"`` or ``"delta"``.
        decay: ``"none"``, ``"scalar"`` or ``"channel"``.
        device: device of the state (trainer mode needs CUDA).
        initial_state: state [B, H, dk, dv] before the first token; None is zeros.
        allow_tf32: run the dot products in TF32.
        mode: ``"fast"`` or ``"trainer"``; None is ``decode_mode()`` at construction.
    """

    def __init__(self, B: int, H: int, dk: int, dv: int, *, rule: str, decay: str, device,
                 initial_state: Optional[torch.Tensor] = None, allow_tf32: bool = False, mode: Optional[str] = None):
        from .op import decode_mode
        self.mode = decode_mode(mode)
        self.rule, self.decay, self.allow_tf32 = rule, decay, bool(allow_tf32)
        self.anchored: Optional[AnchoredState] = None
        self.S = None
        if self.mode == "trainer":
            self.anchored = AnchoredState(B, H, dk, dv, rule=rule, decay=decay, device=device,
                                          initial_state=initial_state, allow_tf32=allow_tf32)
        elif initial_state is not None:
            self.S = initial_state.to(device)

    def step(self, q, k, v, g=None, beta=None, *, scale: Optional[float] = None) -> torch.Tensor:
        """Feed T new tokens per row and return their outputs [B, T, H, dv]; the state advances.

        Args:
            q: queries [B, T, H, dk].
            k: keys [B, T, H, dk].
            v: values [B, T, H, dv].
            g: log decay, [B, T, H] (scalar per head) or [B, T, H, dk] (per key channel); None for no decay.
            beta: delta rule write strengths [B, T, H]; None for the add rule.
            scale: factor on the outputs; None is 1.
        """
        if self.anchored is not None:
            return anchored_step(self.anchored, q, k, v, g, beta, scale=scale)
        from .op import linear_attention
        o, self.S = linear_attention(q, k, v, g, beta, rule=self.rule, scale=scale, initial_state=self.S,
                                     allow_tf32=self.allow_tf32, output_final_state=True, decode="fast")
        return o

    def final_state(self) -> torch.Tensor:
        """The state after every token so far (trainer mode: bitwise the whole sequence call's)."""
        if self.anchored is not None:
            return anchored_final_state(self.anchored)
        return self.S


# ----------------------------------------------------------------------------- as one functional op
# ``anchored_call`` is the anchored decode as a pure function of tensors, for programs: the imported
# Hugging Face hybrids (truestar.ir.hf_cache in decode mode "trainer") carry the boundary state, the
# tail and the tail length of each recurrent layer as plain tensors between their prefill and step
# programs, and the IR op ``linear_attention_anchored`` (truestar.ir.linattn_ops) runs this function.


def tail_shape(dk: int, dv: int):
    """(C, TW): the tail of one row and head is C rows of TW float columns (the chunk kernels' own
    layout, a function of the head dims only, ``triton_kernels.tail_width``)."""
    return TK.DET_CHUNK, TK.tail_width(TK._pow2(dk), TK._pow2(dv))


def _tail_state_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _check_anchors(v, sb, tail, n, B, H, dk, dv):
    C, TW = tail_shape(dk, dv)
    sd = _tail_state_dtype(v.dtype)
    if sb is None or tuple(sb.shape) != (B, H, dk, dv) or sb.dtype != sd:
        raise LinAttnError(f"[TS1061] the boundary state must be [B={B}, H={H}, dk={dk}, dv={dv}] {sd}, got "
                           f"{None if sb is None else (tuple(sb.shape), sb.dtype)}")
    if tail is None or tuple(tail.shape) != (B, H, C, TW) or tail.dtype != sd:
        raise LinAttnError(f"[TS1061] the tail must be [B={B}, H={H}, {C}, {TW}] {sd}, got "
                           f"{None if tail is None else (tuple(tail.shape), tail.dtype)}")
    if n is None or tuple(n.shape) != (B,) or n.dtype != torch.int32:
        raise LinAttnError(f"[TS1061] the tail length must be int32 [B={B}], got "
                           f"{None if n is None else (tuple(n.shape), n.dtype)}")


def _columns(rule: str, decay: str, dk: int, dv: int):
    """(name, column slice or index) of each input in a tail row (triton_kernels.tail_width)."""
    BK, BDV = TK._pow2(dk), TK._pow2(dv)
    cols = [("q", slice(0, dk)), ("k", slice(BK, BK + dk))]
    if decay == "scalar":
        cols.append(("g", 2 * BK))
    elif decay == "channel":
        cols.append(("g", slice(2 * BK, 2 * BK + dk)))
    cols.append(("v", slice(3 * BK, 3 * BK + dv)))
    if rule == "delta":
        cols.append(("beta", 3 * BK + BDV))
    return cols


def _rowwise(q, k, v, g, beta, sb, tail, n, rule, run, sd):
    """Row by row: the tail rows and the call's rows from the boundary state, split after the last
    full chunk (``run(q, k, v, g, beta, s0) -> (o, S)``: the float64 recurrence or the chunked form).
    Returns (o, boundary state, tail, n) with the tail in the kernels' layout (zeros elsewhere)."""
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    decay = decay_kind(g, k)
    C = TK.DET_CHUNK
    cols = _columns(rule, decay, dk, dv)
    ins = {"q": q, "k": k, "g": g, "v": v, "beta": beta}
    outs, sbs = [], []
    tail2 = torch.zeros(tail.shape, dtype=sd, device=tail.device)
    n2 = torch.zeros(B, dtype=torch.int32, device=n.device)
    for b in range(B):
        rb = int(n[b])
        if not 0 <= rb < C:
            raise LinAttnError(f"[TS1061] the tail length of row {b} is {rb}; it is 0 to {C - 1}")
        tb = tail[b, :, :rb].transpose(0, 1).to(sd)                       # [rb, H, TW]
        rows = {}
        for name, col in cols:
            rows[name] = torch.cat([tb[..., col], ins[name][b].to(sd)], 0)[None]    # [1, L, H(, d)]
        L = rb + T
        nt = L // C

        def part(a, z):
            return [None if rows.get(x) is None else rows[x][:, a:z] for x in ("q", "k", "v", "g", "beta")]
        s0 = sb[b:b + 1].to(sd)
        if nt:
            o1, s1 = run(*part(0, nt * C), s0)
        else:
            o1, s1 = rows["v"][:, :0], s0
        o2, _ = run(*part(nt * C, L), s1)
        outs.append(torch.cat([o1.to(sd), o2.to(sd)], 1)[:, rb:])
        sbs.append(s1.to(sd))
        for name, col in cols:
            tail2[b, :, :L - nt * C, col] = rows[name][0, nt * C:L].transpose(0, 1)
        n2[b] = L - nt * C
    o = torch.cat(outs, 0) if outs else torch.zeros(v.shape, dtype=sd, device=v.device)
    S = torch.cat(sbs, 0) if sbs else sb.to(sd)
    return o, S, tail2, n2


def anchored_reference(q, k, v, g, beta, sb, tail, n, *, rule: str, scale: float):
    """The float64 definition of ``anchored_call``: the sequential recurrence of each row's tail and
    new rows from its boundary state; (o, boundary state, tail, n), every float result float64."""
    def f64(x):
        return None if x is None else x.to(torch.float64)

    def run(q, k, v, g, beta, s0):
        return recurrent(q, k, v, g, beta, rule=rule, scale=scale, initial_state=s0)
    return _rowwise(f64(q), f64(k), f64(v), f64(g), f64(beta), f64(sb), f64(tail), n, rule, run, torch.float64)


_call_verified: set = set()


def anchored_call(q, k, v, g, beta, sb, tail, n, *, rule: str, scale: float = 1.0,
                  deterministic: Optional[bool] = None):
    """The anchored decode of one layer as a function: T >= 0 new tokens per row (q, k [B, T, H, dk],
    v [B, T, H, dv], g and beta as for ``linear_attention``) from the boundary state ``sb``
    [B, H, dk, dv], the tail ``tail`` [B, H, C, TW] (``tail_shape``) and its length per row ``n``
    (int32 [B]). Returns ``(o, sb', tail', n')``: the outputs [B, T, H, dv] in v's dtype and the new
    anchors (the tail holds the inputs after the last full chunk, zeros elsewhere). The inputs are
    not changed. A prompt starts from zeros everywhere.

    CUDA (float32, float16, bfloat16): the chunk kernels' anchored launch, so ``o`` is bitwise the
    rows ``linear_attention`` over the whole sequence gives these positions (the trainer's call: the
    one pass kernel, chunk 16, IEEE dots) and ``sb'`` its state at the last full chunk. Elsewhere:
    the chunked form at chunk 16 on the tail and the new rows (correct to rounding, not bitwise:
    the bitwise contract is a kernel property). The first call per signature is checked against the
    float64 recurrence (TS1060), the new tail and lengths exactly."""
    B, T, H, dk, dv = check_args(q, k, v, g, beta, rule, None)
    _check_anchors(v, sb, tail, n, B, H, dk, dv)
    decay = decay_kind(g, k)
    scale = 1.0 if scale is None else float(scale)
    sd = _tail_state_dtype(v.dtype)
    kernels = (q.is_cuda and TK.available() and TK.kernel_supports(decay, dk, dv) is None
               and q.dtype in (torch.float32, torch.float16, torch.bfloat16))
    if deterministic is None:
        deterministic = torch.are_deterministic_algorithms_enabled()
    if kernels:
        cfg = TK.config(B, H, dk, dv, deterministic=bool(deterministic), allow_tf32=False, decay=decay)
        S = sb.to(torch.float32).clone().contiguous()
        tin = tail.contiguous()
        tout = torch.zeros_like(tin)
        nout = torch.zeros(B, dtype=torch.int32, device=q.device)
        anch = {"tail": tin.view(-1), "tout": tout.view(-1), "n": n.contiguous(), "nout": nout, "sb": S}
        if B * H:
            o, _ = TK._launch(q, k, v, g, beta, rule=rule, scale=scale, initial_state=S, cfg=cfg, allow_tf32=False,
                              store_state=False, anch=anch)
        else:
            o = torch.zeros(v.shape, dtype=v.dtype, device=v.device)
        impl = "triton anchored"
    else:
        from .chunked import chunked

        def run(q, k, v, g, beta, s0):
            return chunked(q, k, v, g, beta, rule=rule, chunk=TK.DET_CHUNK, scale=scale, initial_state=s0)
        o, S, tout, nout = _rowwise(q, k, v, g, beta, sb, tail, n, rule, run, sd)
        o = o.to(v.dtype)
        cfg = {"CHUNK": TK.DET_CHUNK}
        impl = "chunked anchored"
    mode = KV.verify_mode()
    sig = (impl, B, T, H, dk, dv, str(q.dtype), str(v.dtype), rule, decay, str(q.device), tuple(sorted(cfg.items())))
    if mode == "all" or (mode == "first" and sig not in _call_verified):
        STATS["checks"] += 1
        with torch.no_grad():
            o_ref, s_ref, t_ref, n_ref = anchored_reference(q, k, v, g, beta, sb, tail, n, rule=rule, scale=scale)
        if not torch.equal(nout.cpu(), n_ref.cpu()):
            raise LinAttnMismatchError(f"[TS1060] anchored call ({impl}): new tail lengths {nout.tolist()}, the "
                                       f"definition gives {n_ref.tolist()}")
        if not torch.equal(tout.cpu().double(), t_ref.cpu()):
            raise LinAttnMismatchError(f"[TS1060] anchored call ({impl}): the new tail is not the inputs after the "
                                       "last full chunk")
        L = (int(n.max()) if B else 0) + T
        tol = tolerance(v.dtype, max(L, 2), dk, TK.DET_CHUNK, False)
        for what, out, ref in (("o", o, o_ref), ("boundary_state", S, s_ref)):
            c = KV.compare_torch(what, out, ref, tol, KV.FLOOR_REDUCE)
            if not c.ok:
                raise LinAttnMismatchError(
                    f"[TS1060] anchored call ({impl}, rule {rule}, decay {decay}, config {cfg}): {what} differs from "
                    f"the float64 recurrence by {c.error:.3e} at {c.at} (tolerance {tol:.3e}).")
        _call_verified.add(sig)
    return o, S.to(sd), tout, nout
