"""Expert parallel routed experts: the experts of a routed MoE layer placed on the ranks of an
expert group, each token sent to its experts' ranks and its output summed back in slot order
(docs/MOE.md, Expert parallel).

Placement: with ``n`` ranks in the group (``members``, in group order) and ``E`` experts, member
``p`` holds experts ``p E / n`` to ``(p + 1) E / n - 1`` (``E`` must divide by ``n``). Every member
holds its own tokens ``x [T_p, H]`` with their routing ``idx, w [T_p, k]`` (the router runs on the
token's rank, under ``moe.TIE_RULE``).

One call, on every member at once:

1. **Meet**: one all gather of a small header (tokens, k, H, I, local experts, dtypes, activation,
   whether gradients are wanted, an expert index out of range, and the pair counts for every
   member). A layout the members do not share is refused on every member (TS680), an index
   outside ``0..E-1`` on every member (TS1180), before any row moves.
2. **Dispatch**: the T k (token, slot) pairs, grouped by destination member with a stable sort, so
   each destination gets its pairs in (token, slot) order; an all to all with the exchanged counts
   moves the token rows, the local expert index and the routing weight.
3. **Experts**: each member runs its local experts on the rows it received, through the single
   device routed path (``moe.routed`` on CUDA, the grouped torch form elsewhere), with the block
   sizes the single device call over the whole group's tokens would pick.
4. **Return and combine**: the unweighted expert outputs go back by the reverse all to all and the
   token's rank sums ``w[t, j] y[t, j]`` over ``j = 0, 1, ..., k - 1``, slot order, the single device
   combine (on CUDA the same combine kernel, float32 accumulation).

Why it is bitwise the single device call over the group's tokens (members' tokens concatenated in
group order): a member receives from the members in group order and every sender sends in (token,
slot) order, so the rows of expert ``e`` reach its member in exactly the order the single device
call sorts them into (a stable sort of the global (token, slot) pairs). The expert kernels then see
the same rows, in the same tiles, with the same block sizes: every ``y`` row, every ``dx`` row and
every expert weight gradient (one program walking the expert's rows in order) has the single device
bits. The combine and ``dw`` read the same values in slot order. Nothing depends on arrival order.

Backward is the reverse exchange: the output gradient rows go to the experts' members, the input
gradient rows come back and are summed over the k slots in slot order. Expert weight gradients stay
on the member that holds the expert. With data parallel over groups (``expert_parallel_groups``)
the same expert's gradient is summed over the groups by the fixed rank order all reduce, as every
replicated parameter is (the router, for one, with the rest of the data parallel step).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..codes import CodedError
from . import routed as R

_FLOATS = (torch.float32, torch.float64, torch.bfloat16, torch.float16)
_INT_OF = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32,
           torch.float64: torch.int64}
# The header every member sends before any row moves: the fields from "k" to "members" must agree;
# "tokens", the verdict flags and the pair counts (appended) are per member.
_HEAD = ("tokens", "k", "hidden", "intermediate", "local experts", "x dtype", "w dtype", "gate_up dtype",
         "down dtype", "activation", "gradients", "device type", "TF32", "Triton kernels", "method", "members",
         "refusal", "bad index")
_AGREE = range(1, 16)
_METHOD, _REFUSAL, _BAD = 14, 16, 17


class ExpertParallelError(CodedError, ValueError):
    """An expert parallel layout this path does not run (TS680); raised on every member alike."""

    code = "TS680"


class ExpertIndexError(CodedError, ValueError):
    """An expert index outside 0..E-1 on some member (TS1180); raised on every member alike."""

    code = "TS1180"


def _refuse(msg: str) -> None:
    raise ExpertParallelError(f"[TS680] expert parallel: {msg}")


def expert_parallel_groups(world: int, ep: int) -> Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]:
    """(expert groups, data parallel groups) of ``world`` ranks with expert groups of ``ep``: expert
    group g is ranks ``g ep .. g ep + ep - 1``; data parallel group p holds member p of every expert
    group (the ranks holding the same experts). TS680 when ``ep`` does not divide ``world``."""
    if ep < 1 or world < 1 or world % ep:
        _refuse(f"an expert group of {ep} ranks does not divide a world of {world} ranks; use an ep that "
                f"divides it ({', '.join(str(d) for d in range(1, world + 1) if world % d == 0)})")
    eg = [tuple(range(g * ep, g * ep + ep)) for g in range(world // ep)]
    dg = [tuple(range(p, world, ep)) for p in range(ep)]
    return eg, dg


def make_expert_parallel_groups(world: int, ep: int) -> Dict[Tuple[int, ...], object]:
    """The process groups of ``expert_parallel_groups(world, ep)`` plus the group of all ranks, made
    in one order on every rank (new_group is collective); a one rank group needs none. For
    ``parallel.devices.DeviceComm``'s ``groups``."""
    from ..parallel.devices import subgroup

    eg, dg = expert_parallel_groups(world, ep)
    out: Dict[Tuple[int, ...], object] = {}
    for g in [tuple(range(world))] + eg + dg:
        if g not in out:
            out[g] = subgroup(g) if len(g) > 1 else None
    return out


class ExpertGroup:
    """This rank's place in an expert group: ``comm`` (a ``parallel.devices.DeviceComm`` whose
    groups include ``members``), the members in group order, and the layer's expert count.

    ``timing=True`` adds each exchange's wall seconds (device synchronized) to ``stats``."""

    def __init__(self, comm, members: Sequence[int], num_experts: int, timing: bool = False) -> None:
        members = tuple(int(m) for m in members)
        if comm.rank not in members:
            _refuse(f"rank {comm.rank} is not in the expert group {members}")
        if len(set(members)) != len(members):
            _refuse(f"the expert group {members} names a rank twice")
        if list(members) != sorted(members):
            _refuse(f"the expert group {members} is not in ascending rank order (a process group orders its "
                    f"members by rank, so the all to all would deliver rows to the wrong members); pass "
                    f"{tuple(sorted(members))}")
        n = len(members)
        # an expert count only this member got wrong is refused at the first call, with the others
        # (raising here alone would leave them waiting in that call's header exchange)
        self.problem = "" if (num_experts >= 1 and num_experts % n == 0) else (
            f"{num_experts} experts do not split evenly over the {n} ranks of the expert group {members}; use a "
            f"group size that divides the expert count")
        if self.problem:
            num_experts = n * max(1, -(-max(num_experts, 1) // n))
        self.comm, self.members, self.n = comm, members, n
        self.pos = members.index(comm.rank)
        self.num_experts = num_experts
        self.per = num_experts // n
        self.first = self.pos * self.per
        self.timing = bool(timing)
        self.stats = {"exchange_s": 0.0, "exchanges": 0, "rows_sent": 0}

    def local(self) -> slice:
        """The slice of the stacked expert weights [E, ...] this member holds."""
        return slice(self.first, self.first + self.per)

    # ---------------------------------------------------------------- collectives

    def _sync(self, dev: torch.device) -> None:
        if self.timing and dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def _gather_head(self, head: torch.Tensor) -> torch.Tensor:
        if self.n == 1:
            return head.view(1, -1)
        return self.comm.all_gather(head, self.members, 0, "expert parallel header").view(self.n, -1).cpu()

    def _messages(self, mine: str) -> List[str]:
        """Every member's text (group order), for a refusal some member reported."""
        if self.n == 1:
            return [mine]
        import torch.distributed as dist

        out: List[object] = [None] * self.n
        dist.all_gather_object(out, mine, group=self.comm._pg(self.members))
        return [str(m or "") for m in out]

    def _verdict(self, problem: str, what: str) -> None:
        """Meet after a step that can fail on one member only (the local experts): every member
        sends a flag, and when any member failed every member raises, naming each failure, instead
        of the others waiting in the next exchange forever."""
        if self.n > 1:
            flags = self._gather_head(torch.tensor([1 if problem else 0], dtype=torch.int64))
            if not bool(flags.any()):
                return
            msgs = self._messages(problem)
        elif not problem:
            return
        else:
            msgs = [problem]
        raise RuntimeError(f"[TS2265] expert parallel {what} failed on " + "; ".join(
            f"rank {m}: {t}" for m, t in zip(self.members, msgs) if t) + " (raised on every member)")

    def _a2a(self, t: torch.Tensor, send: List[int], recv: List[int], purpose: str) -> torch.Tensor:
        """Rows of ``t`` (grouped by destination, ``send[d]`` rows for member d) to their members;
        returns the received rows, member 0's first (``recv[s]`` rows from member s). Every row
        travels as its bytes (uint8), bit for bit, whatever its dtype: gloo has no 16 bit integer
        all to all, and a byte view needs no dtype support at all."""
        t = t.detach().contiguous()
        if self.n == 1:
            return t
        import torch.distributed as dist

        dev, dt = t.device, t.dtype
        self._sync(dev)
        t0 = time.perf_counter()
        comm = self.comm
        tail = tuple(t.shape[1:])
        width = 1
        for s_ in tail:
            width *= s_
        x = t.reshape(t.shape[0], width).view(torch.uint8).to(comm.wire)
        out = torch.empty((sum(recv), x.shape[1]), dtype=torch.uint8, device=comm.wire)
        comm._note("all_to_all", purpose, self.members, t)
        dist.all_to_all_single(out, x, output_split_sizes=list(recv), input_split_sizes=list(send),
                               group=comm._pg(self.members))
        res = out.to(dev).view(dt).reshape((sum(recv),) + tail)
        self._sync(dev)
        self.stats["exchange_s"] += time.perf_counter() - t0
        self.stats["exchanges"] += 1
        self.stats["rows_sent"] += int(sum(send))
        return res


def _code(dt: torch.dtype) -> int:
    return _FLOATS.index(dt) if dt in _FLOATS else -1


def _combine(y: torch.Tensor, w: Optional[torch.Tensor], T: int, k: int, out_dtype: torch.dtype,
             cuda_kernels: bool) -> torch.Tensor:
    """sum_j w[t, j] y[t k + j] over j = 0..k-1 in slot order (no weights: the plain slot sum), the
    single device combine: the routed combine kernel on CUDA, the grouped form's expression else."""
    H = y.shape[1]
    if cuda_kernels:
        out = torch.empty(T, H, device=y.device, dtype=out_dtype)
        if T:
            ident = torch.arange(T * k, device=y.device, dtype=torch.int64)
            wf = w.reshape(-1).contiguous() if w is not None else ident
            R._combine_kernel[(T, R.triton.cdiv(H, 256))](y, ident, wf, out, H, y.stride(0), out.stride(0), KS=k,
                                                          HAS_W=w is not None, BH=256, num_warps=4,
                                                          enable_fp_fusion=False)
        return out
    yv = y.view(T, k, H)
    out = yv[:, 0] * w[:, 0, None]
    for j in range(1, k):
        out = out + yv[:, j] * w[:, j, None]
    return out.to(out_dtype)


def _local_problems(x, idx, w, gate_up, down, act, group) -> List[str]:
    """What this member alone can see is wrong (shapes, dtypes, activation, its expert count,
    devices), as text; nothing is raised here, so every member reaches the header."""
    if not all(isinstance(t, torch.Tensor) for t in (x, idx, w, gate_up, down)):
        return ["x, idx, w, gate_up and down must be tensors"]
    bad: List[str] = []
    if x.dim() != 2 or idx.dim() != 2 or idx.shape[0] != x.shape[0] or w.shape != idx.shape:
        bad.append(f"wants x [T, H], idx and w [T, k]; got {tuple(x.shape)}, {tuple(idx.shape)}, {tuple(w.shape)}")
    if x.dtype not in _FLOATS or w.dtype not in _FLOATS:
        bad.append(f"x and w must be floating point; got {x.dtype}, {w.dtype}")
    if idx.dtype.is_floating_point or idx.dtype.is_complex or idx.dtype == torch.bool:
        bad.append(f"idx must hold integers; got {idx.dtype}")
    if act not in R._ACT_ID:
        bad.append(f"unknown activation {act!r}; known: {R.ACTS}")
    if gate_up.dim() != 3 or down.dim() != 3:
        bad.append(f"gate_up and down must be [E / n, 2I, H] and [E / n, H, I]; got {tuple(gate_up.shape)}, "
                   f"{tuple(down.shape)}")
    else:
        if gate_up.shape[0] != group.per or down.shape[0] != group.per:
            bad.append(f"this member holds {gate_up.shape[0]} experts' weights; the group places {group.per} of "
                       f"{group.num_experts} on each of its {group.n} members (pass weights[{group.first}:"
                       f"{group.first + group.per}])")
        if x.dim() == 2 and (gate_up.shape[2] != x.shape[1] or down.shape[1] != x.shape[1]
                             or gate_up.shape[1] != 2 * down.shape[2]):
            bad.append(f"weights {tuple(gate_up.shape)} and {tuple(down.shape)} do not fit tokens of width "
                       f"{x.shape[1]} (gate_up [E / n, 2I, H], down [E / n, H, I])")
        if gate_up.dtype not in _FLOATS or down.dtype not in _FLOATS:
            bad.append(f"expert weights must be floating point; got {gate_up.dtype}, {down.dtype}")
    devs = sorted({str(t.device) for t in (x, idx, w, gate_up, down)})
    if len(devs) != 1:
        bad.append(f"x, idx, w and the expert weights are on different devices: {devs}")
    return bad


def _header(x, idx, w, gate_up, down, act, group, need: bool, problems: List[str]):
    """This member's header (``_HEAD`` then the pair count per member), the pair expert indices and
    destinations, the counts, and whether the Triton kernels and TF32 run. Zeros where its own
    inputs are unusable (it refuses then, with every other member)."""
    n, per, E = group.n, group.per, group.num_experts
    ok = not problems
    T, H = (int(x.shape[0]), int(x.shape[1])) if ok else (0, 0)
    k = int(idx.shape[1]) if ok else 0
    I = int(down.shape[2]) if ok else 0
    flat = idx.reshape(-1).to(torch.int64) if ok else torch.zeros(0, dtype=torch.int64)
    bad = bool(((flat < 0) | (flat >= E)).any().item()) if flat.numel() else False
    dest = torch.div(flat, per, rounding_mode="floor").clamp(0, n - 1)
    send = torch.bincount(dest, minlength=n)[:n].tolist() if (flat.numel() and not bad) else [0] * n
    cuda = bool(ok and R.kernels_take(x, act))
    tf32 = bool(ok and R._tf32_allowed(x))
    meth = (1 if R.method(x.dtype, max(T, 1), max(k, 1), E, H, I) == "tiles" else 2) if cuda else 0
    members = 0
    for i, m in enumerate(group.members):
        members = (members * 1000003 + (m + 1) * (i + 1)) % (1 << 61)
    dev = {"cpu": 0, "cuda": 1}.get(x.device.type, 2) if isinstance(x, torch.Tensor) else -1
    vals = [T, k, H, I, int(gate_up.shape[0]) if ok else 0, _code(x.dtype) if ok else -1,
            _code(w.dtype) if ok else -1, _code(gate_up.dtype) if ok else -1, _code(down.dtype) if ok else -1,
            R._ACT_ID.get(act, -1), int(need), dev, int(tf32), int(cuda), meth, members, int(not ok), int(bad)]
    head = torch.tensor(vals + send, dtype=torch.int64)
    return head, flat, dest, send, cuda, tf32


class _EPRouted(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, w, gate_up, down, act, group, problems):
        per, E = group.per, group.num_experts
        need = any(ctx.needs_input_grad[i] for i in (0, 2, 3, 4))
        head, flat, dest, send, cuda, tf32 = _header(x, idx, w, gate_up, down, act, group, need, problems)
        heads = group._gather_head(head)
        nh = len(_HEAD)
        # every verdict below reads the same gathered header, so every member raises alike
        if heads[:, _REFUSAL].any():
            msgs = group._messages("; ".join(problems))
            _refuse("refused on every member; " + "; ".join(
                f"rank {m}: {t}" for m, t in zip(group.members, msgs) if t))
        for c in _AGREE:
            col = heads[:, c].tolist()
            if len(set(col)) != 1:
                _refuse(f"the members disagree on the {_HEAD[c]}: " + ", ".join(
                    f"rank {m} {v}" for m, v in zip(group.members, col)))
        if heads[:, _BAD].any():
            who = [m for m, b in zip(group.members, heads[:, _BAD].tolist()) if b]
            raise ExpertIndexError(f"[TS1180] expert indices outside 0..{E - 1} on rank(s) {who} of the expert "
                                   "group; no member ran")
        if int(heads[0, _METHOD]) == 2:
            _refuse("TRUESTAR_MOE_METHOD=segments (the cuBLAS baseline) is not run expert parallel: its bits depend "
                    "on the batch; unset it on every rank")
        T, H = x.shape
        k = idx.shape[1]
        I = down.shape[2]
        Tg = int(heads[:, 0].sum())
        recv = heads[:, nh + group.pos].tolist()
        # dispatch: pairs grouped by destination member, (token, slot) order within one
        flat, dest = flat.to(x.device), dest.to(x.device)
        order = torch.sort(dest, stable=True).indices
        lid = (flat - dest * per).index_select(0, order)
        xs = x.index_select(0, torch.div(order, k, rounding_mode="floor"))
        ws = w.reshape(-1).index_select(0, order)
        xr = group._a2a(xs, send, recv, "expert parallel dispatch: token rows")
        meta = torch.stack([lid, ws.contiguous().view(_INT_OF[w.dtype]).to(torch.int64)], 1)
        mr = group._a2a(meta, send, recv, "expert parallel dispatch: expert index and weight")
        lr = mr[:, 0].contiguous()
        wr = mr[:, 1].contiguous().to(_INT_OF[w.dtype]).view(w.dtype)
        # local experts on the received rows, with the single device call's block sizes. A member
        # that received no rows runs nothing and still joins every exchange.
        Rn = int(xr.shape[0])
        yr = x.new_empty(0, H)
        ctx.remote = None
        problem = ""
        try:
            if Rn and cuda:
                cfg = R.config(x.dtype, Tg, k, E, H, I, R._prec(x.dtype, tf32) == "tf32", device=x.device)
                _, _, saved = R.forward(xr, lr[:, None], wr[:, None], gate_up, down, act, save=True, tf32=tf32,
                                        cfg=cfg)
                inv_r, y_sorted = saved.tensors[1], saved.tensors[7]
                yr = y_sorted.index_select(0, inv_r)
                ctx.remote = (xr, lr, wr, saved, tf32, cfg, gate_up.detach(), down.detach())
            elif Rn:
                from .experts import grouped_experts_unchecked
                with torch.enable_grad():
                    xl = xr.detach().requires_grad_(need)
                    gl = gate_up.detach().requires_grad_(need)
                    dl = down.detach().requires_grad_(need)
                    ones = torch.ones(Rn, 1, dtype=w.dtype, device=xr.device)
                    yg = grouped_experts_unchecked(xl, lr[:, None], ones, gl, dl, R.act_fn(act))
                yr = yg.detach()
                ctx.remote = (xl, gl, dl, yg)
        except Exception as exc:  # noqa: BLE001 (every member raises together in _verdict)
            problem = f"{type(exc).__name__}: {exc}"
        group._verdict(problem, "forward (local experts)")
        # return and combine on the token's rank, slot order
        yb = group._a2a(yr, recv, send, "expert parallel return: expert outputs")
        y = torch.empty(T * k, H, device=x.device, dtype=yb.dtype)
        y[order] = yb
        out = _combine(y, w, T, k, x.dtype, cuda)
        ctx.group, ctx.act, ctx.cuda, ctx.need = group, act, cuda, need
        ctx.plan = (order, send, recv, T, k, Rn)
        ctx.dtypes = (w.dtype, gate_up.dtype, down.dtype)
        ctx.shapes = (tuple(gate_up.shape), tuple(down.shape), gate_up.device)
        if need:
            ctx.save_for_backward(w, y)
        return out

    @staticmethod
    def backward(ctx, dout, *_):
        group, cuda = ctx.group, ctx.cuda
        order, send, recv, T, k, Rn = ctx.plan
        w, y = ctx.saved_tensors
        H = y.shape[1]
        gshape, dshape, wdev = ctx.shapes
        wdt, gdt, ddt = ctx.dtypes
        dout = (dout if dout is not None else torch.zeros(T, H, dtype=y.dtype, device=y.device)).contiguous()
        kq = torch.div(order, k, rounding_mode="floor")
        if cuda:
            dout = dout.to(y.dtype)
            dw = torch.empty(T, k, device=y.device, dtype=w.dtype)
            if T:
                ident = torch.arange(T * k, device=y.device, dtype=torch.int64)
                R._rowdot_kernel[(T,)](dout, y, ident, dw, H, dout.stride(0), y.stride(0), KS=k, BH=256,
                                       num_warps=4, enable_fp_fusion=False)
            dr = group._a2a(dout.index_select(0, kq), send, recv, "expert parallel backward: output gradients")
        else:
            # the grouped form's combine, rebuilt: the same graph gives the same dy and dw bits
            with torch.enable_grad():
                yl = y.detach().requires_grad_(True)
                wl = w.detach().requires_grad_(True)
                out = _combine(yl, wl, T, k, dout.dtype, False)
                dy, dw = torch.autograd.grad(out, (yl, wl), dout)
            dr = group._a2a(dy.index_select(0, order), send, recv, "expert parallel backward: output gradients")
        # a member that received no rows has nothing to differentiate: zero expert gradients (as the
        # single device call gives an expert no token reached) and no input gradient rows
        dxr = y.new_empty(0, H)
        dgu = torch.zeros(gshape, dtype=gdt, device=wdev)
        ddn = torch.zeros(dshape, dtype=ddt, device=wdev)
        problem = ""
        try:
            if Rn and cuda:
                xr, lr, wr, saved, tf32, cfg, gu, dn = ctx.remote
                dxr, _, dgu, ddn = R.backward(dr, xr, lr[:, None], wr[:, None], gu, dn, ctx.act, saved, tf32, cfg=cfg)
            elif Rn:
                xl, gl, dl, yg = ctx.remote
                with torch.enable_grad():
                    got = torch.autograd.grad(yg, (xl, gl, dl), dr, allow_unused=True)
                dxr = got[0] if got[0] is not None else torch.zeros_like(xl)
                dgu = got[1] if got[1] is not None else torch.zeros_like(gl)
                ddn = got[2] if got[2] is not None else torch.zeros_like(dl)
        except Exception as exc:  # noqa: BLE001 (every member raises together in _verdict)
            problem = f"{type(exc).__name__}: {exc}"
        group._verdict(problem, "backward (local experts)")
        db = group._a2a(dxr, recv, send, "expert parallel backward: input gradients")
        dxs = torch.empty(T * k, H, device=y.device, dtype=db.dtype)
        dxs[order] = db
        if cuda:
            dx = _combine(dxs, None, T, k, y.dtype, True)
        else:
            dx = dxs.view(T, k, H).sum(1, keepdim=True).view(T, H)
        return dx, None, dw.to(wdt), dgu.to(gdt), ddn.to(ddt), None, None, None


class _RefusalOnly:
    """The autograd context stand in for a call that only meets the others to refuse together."""

    needs_input_grad = (False,) * 8

    def save_for_backward(self, *tensors):
        pass


def ep_routed_experts(x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, gate_up_local: torch.Tensor,
                      down_local: torch.Tensor, act: str, group: ExpertGroup) -> torch.Tensor:
    """The routed experts output [T, H] for this member's tokens, with the experts spread over
    ``group`` (module docstring): ``idx, w [T, k]`` index the whole layer's ``E`` experts,
    ``gate_up_local [E / n, 2I, H]`` and ``down_local [E / n, H, I]`` are this member's slice
    (``group.local()``). Every member calls it at once. Bitwise equal, forward and every gradient,
    to ``routed.routed_experts`` (CUDA) or the grouped torch form (elsewhere) over the group's
    tokens in group order with all E experts.

    Every refusal is raised on every member together: a member's own problems (shapes, dtypes,
    activation, expert count, devices) travel in the header with the fields all must share
    (dtypes, device type, TF32, Triton, method, members), and a failure inside the local experts is
    met with a flag before the next exchange, so no member waits in a collective the others left.
    Not checked against float64 here, as ``routed.routed_experts`` is not (``grouped_experts`` and
    the compiled ``moe_experts`` step check). Every member must run the backward of every call it
    ran forward: a member that skips it leaves the others waiting in its exchanges.

    Args:
        x: this member's tokens [T, H].
        idx: their expert indices [T, k] into all E experts.
        w: their routing weights [T, k].
        gate_up_local: this member's experts' gate and up rows [E / n, 2I, H].
        down_local: this member's experts' down rows [E / n, H, I].
        act: the activation name, one of ``routed.ACTS``.
        group: this member's ``ExpertGroup``.
    Returns:
        the output [T, H] in x's dtype, with autograd."""
    problems = ([group.problem] if group.problem else []) + _local_problems(x, idx, w, gate_up_local, down_local,
                                                                            act, group)
    if problems:   # unusable inputs: meet the others only to refuse with them
        with torch.no_grad():
            return _EPRouted.forward(_RefusalOnly(), x, idx, w, gate_up_local, down_local, act, group, problems)
    return _EPRouted.apply(x, idx, w, gate_up_local, down_local, act, group, problems)


__all__ = ["ExpertGroup", "ExpertParallelError", "ExpertIndexError", "ep_routed_experts", "expert_parallel_groups",
           "make_expert_parallel_groups"]
