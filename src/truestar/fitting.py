"""One compiled, verified program per training step, built from a native loss function.

    net = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1))

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 16], y: Tensor["B", 1]) -> Tensor[()]:
        return nn.mse(net(p, x), y)

    step = truestar.train_step(loss, optim.AdamW(lr=1e-3), clip=1.0)
    ts = step.init(net.init(seed=0))
    for x, y in batches:
        ts, r = step(ts, x, y)          # r.loss, r.grad_norm, r.lr
    step.save("run.safetensors", ts)    # later: ts = step.load("run.safetensors")

``train_step`` composes, in IR, the loss program, its gradient (the autodiff pass), the non finite
check, the global norm and clipping, the optimizer's per step scalars and per tensor update, and
with float16 the loss scale update, into one program. Each step is one call of that program; no
Python runs between its ops. The program is whatever executor runs it: the float64 reference
interpreter by default, or ``executor="cpu"`` / ``"cuda"`` for the compiled executor, which checks
the compiled program against the reference on its first call (docs/COMPILER.md).

Everything a step reads is an explicit input: parameters, optimizer slots, model state (batch norm
statistics), the batch, the learning rate and update number (computed on the host from the step
count, so a schedule never recompiles), and the random key (``rng.call_key(seed, step)``, so step n
draws the same dropout masks after a resume and on every backend). See docs/OPTIM.md.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

from . import pytree, rng
from .frontend.function import Executor, NativeFunction, ReferenceExecutor, emit_call
from .ir.core import IRError, Program, Value
from .train.edit import Editor
from .train.optim import any_nonfinite, monitor

# safetensors metadata key of the data loader position in a step checkpoint (docs/DATA.md)
LOADER_KEY = "truestar.loader"
# config keys that say how the step is laid out over replicas, not what it computes
_LAYOUT_KEYS = ("accumulate", "data_parallel", "shard")


def _tensors_digest(tensors: Dict[str, torch.Tensor]) -> str:
    """sha256 over names, dtypes, shapes and bytes of ``tensors`` in name order."""
    h = hashlib.sha256()
    for k in sorted(tensors):
        t = tensors[k].detach().to("cpu").contiguous()
        h.update(f"{k}|{t.dtype}|{list(t.shape)}|".encode("utf-8"))
        if t.numel():
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _copy_tree(x: Any, device=None) -> Any:
    """``x`` with every tensor copied (to ``device`` when given), dicts, lists and tuples kept."""
    if isinstance(x, torch.Tensor):
        return x.clone() if device is None else x.to(device, copy=True)
    if isinstance(x, dict):
        return {k: _copy_tree(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_copy_tree(v, device) for v in x)
    return x


class FitError(IRError):
    """A training step could not be built or run; the message says what to change. ``code`` is one
    of TS760 to TS766 (``truestar codes``)."""

    def __init__(self, message: str, code: str = "TS762"):
        super().__init__(f"[{code}] {message}")
        self.code = code


class NonFiniteStep(FitError):
    """A NaN or Inf in the loss or a gradient (TS763). The step was not applied; ``report`` names the
    first op whose result is not finite (its operands are finite)."""

    def __init__(self, message: str, report: Optional[Dict[str, Any]] = None):
        super().__init__(message, "TS763")
        self.report = report or {}


@dataclasses.dataclass
class TrainState:
    """Everything a step carries to the next one. Nothing else is hidden anywhere."""

    params: Any
    opt: Dict[str, Any]
    step: int = 0
    model_state: Any = None
    amp: Optional[Dict[str, torch.Tensor]] = None   # {"scale": f32[], "growth": f64[]} with float16


@dataclasses.dataclass
class StepResult:
    """What one training step did.

    Args:
        step: the step index, counted from 0, an int.
        loss: the loss, a float.
        grad_norm: the gradient norm the step program returned, a float.
        lr: the learning rate used, a float.
        skipped: the update was skipped (a non finite step under loss scaling), a bool, default False.
        aux: the loss function's extra outputs, default None.
        seconds: wall time of the step, a float, default 0.0.
    """

    step: int
    loss: float
    grad_norm: float
    lr: float
    skipped: bool = False
    aux: Any = None
    seconds: float = 0.0


class _StepEditor(Editor):
    """An editor that the front end's translator can emit into (it expects a builder's names)."""

    def _fresh(self, base: str) -> str:
        return self.fresh(base)

    def op_multi(self, *a, **k):
        raise FitError("control flow inside an optimizer rule is not supported")


def _resolve_executor(executor) -> Executor:
    if executor is None or executor == "reference":
        return ReferenceExecutor()
    if isinstance(executor, str):
        from .compiler import CompiledExecutor
        dev, _, prec = executor.partition(":")
        return CompiledExecutor(dev, dtype=prec or "float32")
    if hasattr(executor, "prepare"):
        return executor
    raise FitError(f"executor must be 'reference', 'cpu', 'cuda' (optionally ':float16' or ':bfloat16') or an "
                   f"Executor, got {executor!r}")


def _leaf_indices(sig, name: str) -> List[int]:
    return [i for i, (path, _) in enumerate(sig.params)
            if path == name or path.startswith(name + ".") or path.startswith(name + "[")]


def _is_t(x) -> bool:
    return isinstance(x, torch.Tensor)


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _prune(prog: Program, name: str, outputs: Optional[Sequence[Value]] = None) -> Program:
    """`prog` (or the part of it that computes `outputs`) without the nodes, params and inputs its
    outputs do not read."""
    outputs = list(prog.outputs if outputs is None else outputs)
    need = {id(v) for v in outputs}
    keep = []
    for node in reversed(prog.nodes):
        if any(id(o) in need for o in node.outputs):
            keep.append(node)
            need.update(id(x) for x in node.inputs if x is not None)
    keep.reverse()
    params = [v for v in prog.params if id(v) in need]
    inputs = [v for v in prog.inputs if id(v) in need]
    used = {str(d) for v in inputs + params + [o for n in keep for o in n.outputs] for d in v.type.shape
            if not isinstance(d, int)}
    syms = {k: v for k, v in prog.symbols.items() if k in used}  # the update program has no batch size
    out = Program(name, inputs, params, {v.name: prog.param_data[v.name] for v in params}, keep,
                  outputs, syms)
    out.verify()
    return out


FIRST_CALL_WAIT_S = 6 * 3600.0   # how long replicas wait for each other's first call checks


class ReplicaRefused(FitError):
    """Another data parallel replica's first call raised (its float64 check refused the step, for
    example): this replica raises the same code at once instead of waiting for it. ``replica`` is the
    rank that refused; the message carries its error."""

    def __init__(self, message: str, code: str, replica: int):
        super().__init__(message, code)
        self.replica = replica


def _code_of(exc: BaseException) -> str:
    """The TS code an error carries (its ``code``, or the first ``TS<number>`` in its text), else its
    type name."""
    import re
    c = getattr(exc, "code", None)
    if isinstance(c, str) and c:
        return c
    m = re.search(r"TS\d{3,4}", str(exc))
    return m.group(0) if m else type(exc).__name__


class Step:
    """A training step program built from a native loss function (see the module docstring)."""

    def __init__(self, loss_fn: NativeFunction, optimizer, *, params: str = "p", state: Optional[str] = None,
                 clip: Optional[float] = None, precision: Optional[str] = None, loss_scale="auto",
                 clip_value: Optional[float] = None, clip_norm_type: float = 2.0, executor=None,
                 static: Optional[Dict[str, Any]] = None, loop_memory: str = "auto",
                 data_parallel=None, accumulate: int = 1, bucket_bytes: int = 25 << 20, check_replicas: int = 0,
                 overlap="auto", shard: int = 0, shard_gradients: bool = False,
                 canonical_norm: bool = False,
                 _owner: Optional[Sequence[int]] = None, _prepare_grad: bool = True):
        from . import optim as _optim
        from .nn.core import native_method
        from .train import ops as train_ops

        if not isinstance(loss_fn, NativeFunction):
            raise FitError(f"train_step needs a @truestar.native loss function, got {type(loss_fn).__name__}", "TS760")
        if not isinstance(optimizer, _optim.Optimizer):
            raise FitError(f"optimizer must be a truestar.optim optimizer, got {type(optimizer).__name__}")
        if clip is not None and not clip > 0:
            raise FitError(f"clip must be a positive max norm, got {clip}")
        if clip_value is not None and not clip_value > 0:
            raise FitError(f"clip_value must be positive, got {clip_value}")
        if clip_value is not None and clip is not None:
            raise FitError("pass clip (a max gradient norm) or clip_value (an entry bound), not both")
        if float(clip_norm_type) not in (1.0, 2.0, math.inf):
            raise FitError(f"clip_norm_type must be 1, 2 or inf, got {clip_norm_type}")
        self.loss_fn, self.optimizer, self.clip = loss_fn, optimizer, clip
        self.clip_value, self.clip_norm_type = clip_value, float(clip_norm_type)
        if int(accumulate) < 1:
            raise FitError(f"accumulate must be at least 1, got {accumulate}")
        self.dp, self.accumulate = data_parallel, int(accumulate)
        self.bucket_bytes, self.check_replicas = int(bucket_bytes), int(check_replicas)
        if overlap != "auto" and not isinstance(overlap, bool):
            raise FitError(f"overlap={overlap!r}: True, False or 'auto'")
        self.overlap = overlap
        self._sums = None
        self.split = data_parallel is not None or self.accumulate > 1
        if shard not in (0, 1, 2):
            raise FitError(f"shard={shard!r}: 1 shards the optimizer state over the replicas (whole tensors), 2 "
                           "the parameters between steps too (docs/history/TRAINING_LOG.md, Sharded state)", "TS826")
        if shard and data_parallel is None:
            raise FitError(f"shard={shard} shards state over data parallel replicas: pass "
                           "data_parallel=<communicator>", "TS826")
        # one replica owns everything: nothing to shard, the step is the plain data parallel step
        self.shard = int(shard) if (data_parallel is not None and data_parallel.world > 1) else 0
        self.shard_gradients = bool(shard_gradients) and bool(self.shard)
        # sharded gradients compute the canonical norm by construction (each part where its tensor lives)
        self.canonical_norm = bool(canonical_norm) or self.shard_gradients
        norm_fn = _optim.canonical_norm if self.canonical_norm else _optim.global_norm
        self._owner: Optional[List[int]] = None
        self._parts_run = None
        self.params_name, self.state_name = params, state
        self.static = dict(static or {})
        c = loss_fn.specialize(**self.static)
        self.compiled_loss = c
        sig = c.signature
        if params not in loss_fn.trees and params not in loss_fn.specs:
            raise FitError(f"{loss_fn.name} has no tensor parameter {params!r} (its tensor parameters: "
                           f"{list(loss_fn.specs) + list(loss_fn.trees)}); pass params=<name>", "TS760")
        if state is not None and state not in loss_fn.trees:
            raise FitError(f"{loss_fn.name} has no structured parameter {state!r} for the model state", "TS761")
        P = c.program
        out0 = P.outputs[0]
        if out0.type.rank != 0 or not out0.type.dtype.is_floating_point:
            raise FitError(f"{loss_fn.name} must return the loss (a float scalar) first; its first result is {out0.type}", "TS760")
        p_idx = _leaf_indices(sig, params)
        s_idx = _leaf_indices(sig, state) if state is not None else []
        n_leaf_inputs = len(sig.params)
        self._p_names = [P.inputs[i].name for i in p_idx]
        self._s_names = [P.inputs[i].name for i in s_idx]
        self._param_tree = loss_fn.trees.get(params)
        self._state_tree = loss_fn.trees.get(state) if state is not None else None
        # results of the loss function: loss, then the new model state (when ``state``), then aux
        out_tree = sig.out_tree
        n_out = len(P.outputs)
        if state is not None:
            ok = (out_tree is not None and out_tree["kind"] == "tuple" and len(out_tree["children"]) >= 2
                  and pytree.describe(out_tree["children"][1]) == pytree.describe(self._state_tree))
            if not ok:
                raise FitError(f"with state={state!r}, {loss_fn.name} must return (loss, new {state}) with new "
                               f"{state} shaped like {pytree.describe(self._state_tree)}; it returns "
                               f"{pytree.describe(out_tree) if out_tree else 'one tensor'}", "TS761")
            n_state_out = len(s_idx)
            for j, i in enumerate(s_idx):
                if not P.outputs[1 + j].type.same_as(P.inputs[i].type):
                    raise FitError(f"new {sig.params[i][0]} is {P.outputs[1 + j].type}, the input is {P.inputs[i].type}", "TS761")
            aux_children = out_tree["children"][2:]
        else:
            n_state_out = 0
            aux_children = out_tree["children"][1:] if out_tree is not None and out_tree["kind"] == "tuple" else []
        self._aux_tree = {"kind": "tuple", "children": aux_children} if aux_children else None
        n_aux = n_out - 1 - n_state_out

        # mixed precision
        self.precision = precision
        self.scaler = None
        prog = P
        if precision not in (None, "f32", "float32"):
            from .train.amp import AutocastPolicy, LossScaler, autocast
            low = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "f16": torch.float16,
                   "float16": torch.float16}.get(precision)
            if low is None:
                raise FitError(f"precision must be 'f32', 'bf16' or 'f16', got {precision!r}")
            policy = AutocastPolicy(low, fp32_ops=frozenset({"log_softmax", "softmax", "layer_norm",
                                                             "fused_cross_entropy"}))
            try:
                prog = autocast(prog, policy)
            except IRError as e:
                raise FitError(f"mixed precision: {e}", "TS766") from None
            if loss_scale == "auto":
                loss_scale = LossScaler() if low == torch.float16 else None
            self.scaler = loss_scale if loss_scale and getattr(loss_scale, "enabled", True) else None
        scaled = self.scaler is not None
        if scaled:
            e0 = Editor(prog)
            sc = e0.input("amp_scale", torch.float32, ())
            e0.source = "truestar.fit loss scaling"
            s_loss = e0.op("mul", prog.outputs[0], e0.op("cast", sc, dtype=prog.outputs[0].type.dtype),
                           name="scaled_loss")
            prog = e0.build([s_loss] + list(prog.outputs))
        # nn.cross_entropy after a linear head: one op that never holds the [N, C] logits
        from .ir.fused_ce import fuse_linear_heads
        prog = fuse_linear_heads(prog)
        n_fwd = len(prog.outputs)
        G = train_ops.grad(prog, self._p_names, of=[0], loop_memory=loop_memory, name=f"grad_{P.name}")
        if self.split:
            why = []
            if state is not None:
                why.append(f"model state {state!r} (each replica's statistics would come from its own rows; a "
                           "synchronized statistic is not built)")
            if c.key_input:
                why.append("random ops (each replica would draw its own masks for its rows, not the single "
                           "device step's masks)")
            if scaled:
                why.append("float16 loss scaling (the skip decision is not synchronized over replicas yet)")
            if why:
                raise FitError("data parallel or accumulated steps refuse " + "; ".join(why) + ", because the "
                               "result would not be the single device step", "TS823")

        e = _StepEditor(G, f"train_step_{P.name}")
        e.source = "truestar.fit"
        by_name = {v.name: v for v in G.inputs}
        pvals = [by_name[n] for n in self._p_names]
        loss_v = G.outputs[1] if scaled else G.outputs[0]
        grads = list(G.outputs[n_fwd:])
        self.grad_program = None
        own = list(range(len(pvals)))     # the tensors this replica updates: all of them unless sharded
        if self.shard:
            from .parallel.sharded import assign_owners
            sizes = []
            for v in pvals:
                if not all(isinstance(d, int) for d in v.type.shape):
                    raise FitError(f"shard=1 needs fixed parameter shapes; {v.name} is {v.type}", "TS826")
                n = 1
                for d in v.type.shape:
                    n *= d
                sizes.append(n * torch.empty((), dtype=v.type.dtype).element_size())
            # a pipeline step (parallel/pipeline.py) passes the table: a rank owns the tensors of its stage
            self._owner = list(_owner) if _owner is not None else assign_owners(sizes, data_parallel.world)
            own = [i for i, r in enumerate(self._owner) if r == data_parallel.rank]
        self._own = own
        if self.split:
            # two programs: forward and backward per micro batch, then (after the sums over micro batches
            # and replicas) the update with the summed loss and gradients as inputs
            self.grad_program = G
            loss_v = e.input("sync_loss", loss_v.type.dtype, loss_v.type.shape)
            gtypes = [g.type for g in grads]
            held = set(own) if self.shard_gradients else set(range(len(grads)))
            grads = [e.input(f"sync_grad_{i}", g.type.dtype, g.type.shape) if i in held else None
                     for i, g in enumerate(grads)]
        lr = e.input("lr", torch.float64, ())
        t = e.input("t", torch.float64, ())
        slots = list(optimizer.slots)
        slot_vals = {s: [e.input(f"opt_{s}_{v.name}", v.type.dtype, optimizer.slot_shape(s, tuple(v.type.shape)))
                         for v in pvals] for s in slots}
        tracker = None
        # A single device step whose update reads neither the norm nor the non finite flag (no clipping
        # by norm, no loss scaling) computes both with ``train.optim.monitor``: each gradient's row flags
        # and row sums of squares come out of the kernel that reads it for its update, and the rest is
        # one reduction per distinct row count, not two to four kernels per parameter (the small flow
        # transformer step: 546 kernels before). The parameters and optimizer state are the same bits
        # (nothing they compute reads the norm); the flag is the same bool; the reported norm adds the
        # same per tensor sums in another fixed order, so its last bits may differ from ``global_norm``,
        # whose bits already depended on the executor's fusion. ``canonical_norm=True`` keeps the
        # parameter order norm.
        monitored = (not scaled and clip is None and not self.split and not self.shard
                     and not self.canonical_norm)
        if scaled:
            scale = by_name["amp_scale"]
            tracker = e.input("amp_growth", torch.float64, ())
            inv = e.op("div", e.const(1.0, torch.float32), scale, name="inv_scale")
            grads = [e.op("mul", g, e.op("cast", inv, dtype=g.type.dtype)) for g in grads]
            nonfinite = any_nonfinite(e, grads)
        elif not self.shard_gradients and not monitored:
            nonfinite = any_nonfinite(e, [loss_v] + grads)
        part_out = []
        # The clipping factor and the optimizer's per step scalars have several readers in the single
        # device program and one in the program of a replica that owns one tensor. The kernel compiler
        # stores them in the first and inlines them in the second, with the same bits: an inlined value
        # is rounded where the store would round it (docs/KERNEL_IR.md, section 4b).
        if self.shard_gradients:
            # Sharded gradients: a replica holds the summed gradient of its own tensors only. Each owner
            # computes its tensors' shares of the norm (and whether an entry is not finite) with the single
            # device ops, in a program of its own; the shares of all replicas come back as inputs and are
            # combined in parameter order, the order of the single device norm, so the norm, the clipping
            # factor and the update have the single device bits.
            own_g = [grads[i] for i in own]
            local_bad = any_nonfinite(e, [loss_v] + own_g)
            e.source = "truestar.fit gradient norm (this replica's shares)"
            part_out = [emit_call(e, _optim.norm_part, g, self.clip_norm_type) for g in own_g]
            nonfinite = e.input("sync_bad", torch.bool, ())
            parts = [e.input(f"norm_part_{i}", t.dtype, ()) for i, t in enumerate(gtypes)]
            e.source = "truestar.fit gradient norm"
            norm = emit_call(e, _optim.norm_of_parts, parts, self.clip_norm_type)
            if clip is not None:
                coef = emit_call(e, _optim.clip_coef, norm, float(clip))
                if own_g:
                    own_g = emit_call(e, _optim.scale_grads, own_g, coef)
            elif clip_value is not None and own_g:
                own_g = emit_call(e, _optim.clip_by_value, own_g, float(clip_value))
            for i, g in zip(own, own_g):
                grads[i] = g
        elif self.shard and clip is not None:
            e.source = "truestar.fit gradient norm"
            norm = emit_call(e, norm_fn, grads, self.clip_norm_type)
            coef = emit_call(e, _optim.clip_coef, norm, float(clip))
            for i, g in zip(own, emit_call(e, _optim.scale_grads, [grads[i] for i in own], coef) if own else []):
                grads[i] = g
        else:
            e.source = "truestar.fit gradient norm"
            if clip is not None:
                norm = emit_call(e, norm_fn, grads, self.clip_norm_type) if self.canonical_norm else None
                grads, norm = emit_call(e, _optim.clip_by_global_norm, grads, float(clip), norm, self.clip_norm_type)
            else:
                norm = None
                if monitored and self.clip_norm_type == 2.0:
                    monitor_grads = grads
                else:
                    norm = emit_call(e, norm_fn, grads, self.clip_norm_type)
                    if monitored:     # a reported 1 or inf norm keeps its own reduction
                        monitored = False
                        nonfinite = any_nonfinite(e, [loss_v] + grads)
                if clip_value is not None:
                    grads = emit_call(e, _optim.clip_by_value, grads, float(clip_value))
        ks = {}
        paths = pytree.leaf_paths(self._param_tree) if self._param_tree is not None else [""] * len(pvals)
        new_p, new_slots = [], {s: [] for s in slots}
        for i, (pv, g) in enumerate(zip(pvals, grads)):
            if self.shard and i not in own:
                continue                  # another replica owns this tensor and its optimizer state
            opt, lr_scale = optimizer.for_leaf(paths[i])   # parameter groups: per leaf config and lr scale
            if (id(opt), lr_scale) not in ks:
                lr_g = lr if lr_scale == 1.0 else e.op("mul", lr, e.const(float(lr_scale), torch.float64))
                ks[(id(opt), lr_scale)] = emit_call(e, native_method(type(opt), "scalars"), opt, t, lr_g)
            q, sl = emit_call(e, native_method(type(opt), "leaf"), opt, pv, g,
                              {s: slot_vals[s][i] for s in slots}, ks[(id(opt), lr_scale)])
            if not q.type.same_as(pv.type):
                raise FitError(f"internal: the update of {pv.name} is {q.type}, the param is {pv.type}")
            new_p.append(q)
            for s in slots:
                new_slots[s].append(sl[s])
        if monitored:
            # after the updates, so each gradient's row values follow its update kernel (compiler/lower.py
            # _row_groups); the flag and the norm read nothing the update wrote
            nonfinite, norm = monitor(e, [loss_v], monitor_grads)
        carried_new = new_p + [v for s in slots for v in new_slots[s]]
        carried_old = [pvals[i] for i in own] + [slot_vals[s][i] for s in slots for i in own]
        extra = []
        if scaled:
            from .train.step import _scale_update
            e.source = "truestar.fit skip the step on overflow"
            carried_new = [e.op("where", nonfinite, a, b) for a, b in zip(carried_old, carried_new)]
            extra = _scale_update(e, self.scaler, scale, tracker, nonfinite)
        state_out = list(G.outputs[(2 if scaled else 1):(2 if scaled else 1) + n_state_out])
        aux_out = list(G.outputs[(2 if scaled else 1) + n_state_out:(2 if scaled else 1) + n_state_out + n_aux])
        self._n_fwd = n_fwd
        self.parts_program = None
        if self.shard_gradients:
            n_up = 3 + len(carried_new)
            both = e.build([loss_v, norm, nonfinite] + carried_new + [local_bad] + part_out)
            self.program = _prune(both, f"update_{P.name}", both.outputs[:n_up])
            self.parts_program = _prune(both, f"norm_parts_{P.name}", both.outputs[n_up:])
        elif self.split:
            self.program = _prune(e.build([loss_v, norm, nonfinite] + carried_new + extra),
                                  f"update_{P.name}")
        else:
            self.program: Program = e.build([loss_v, norm, nonfinite] + carried_new + state_out + aux_out + extra)
        self._n_params, self._slots = len(pvals), slots
        self._n_state, self._n_aux = n_state_out, n_aux
        self._key_input = c.key_input
        self._n_leaf_inputs = n_leaf_inputs
        ident = self.program.to_text() + json.dumps(self.config(), sort_keys=True, default=str)
        if self.split:
            ident = G.to_text() + ident
        if self.shard:   # every replica's update program is its own; one hash, so a checkpoint loads on any
            ident = G.to_text() + json.dumps(self.config(), sort_keys=True, default=str)
        self.hash = hashlib.sha256(ident.encode("utf-8")).hexdigest()
        # the step's math without its layout (replicas, micro batches, sharding): replica checkpoints of
        # one model, loss and optimizer load into a step of any layout (docs/DATA.md, Replica checkpoints)
        math_cfg = {k: v for k, v in self.config().items() if k not in _LAYOUT_KEYS}
        self.math_hash = hashlib.sha256((G.to_text() + json.dumps(math_cfg, sort_keys=True, default=str))
                                        .encode("utf-8")).hexdigest()
        self.executor = _resolve_executor(executor)
        self._run = self.executor.prepare(self.program)
        plan = getattr(self._run, "plan", None)
        if monitored and plan is not None and hasattr(plan, "finite_flag"):
            # the monitor's flag (output 2) is False when the loss and the norm (outputs 0 and 1) are
            # finite: the norm adds the squares of every gradient entry the flag reads
            # (compiler/cpu_tape.py _flag_cone)
            plan.finite_flag = (2, (0, 1))
        if getattr(self._run, "end_to_end", None) == "auto":
            # a training step: its float32 first call is judged by the noise verdict, as a step called
            # with update= is (docs/history/TRAINING_LOG.md, Verified by default)
            self._run.end_to_end = "noise"
        self._grad_run = self.executor.prepare(G) if (self.split and _prepare_grad) else None
        if self.parts_program is not None:
            self._parts_run = self.executor.prepare(self.parts_program)
        self._p_shapes = [tuple(v.type.shape) for v in pvals]
        self._p_dtypes = [v.type.dtype for v in pvals]

    # ------------------------------------------------------------------ state

    def init(self, params, model_state=None) -> TrainState:
        """The state before the first step: optimizer slots are zeros, the step count 0."""
        if self.state_name is not None and model_state is None:
            raise FitError(f"this step carries model state {self.state_name!r}: pass init(params, model_state)", "TS761")
        amp = None
        if self.scaler is not None:
            amp = {"scale": torch.tensor(float(self.scaler.init_scale), dtype=torch.float32),
                   "growth": torch.tensor(0.0, dtype=torch.float64)}
        if self.shard:
            kept = self._own_params(params) if self.shard == 2 else params
            return TrainState(kept, self._owned_slots(params), 0, model_state, amp)
        return TrainState(params, self.optimizer.init(params), 0, model_state, amp)

    def _own_params(self, params):
        """shard=2: the tensors this replica owns; an empty tensor stands in every other place."""
        own = set(self._own)
        return self._unflatten_params([t if i in own else t.new_empty(0) for i, t in enumerate(self._leaves_of(params))])

    def _gather_params(self, ts: TrainState) -> TrainState:
        """shard=2: every parameter from its owner for the step's compute (one all gather per dtype,
        values copied). The bytes beyond this replica's own are counted in `gathered_peak`."""
        from .parallel.sharded import gather_owned

        leaves = self._leaves_of(ts.params)
        mine = [leaves[i] for i in self._own]
        dev = mine[0].device if mine else leaves[0].device
        full = gather_owned(self.dp, self._owner, self._p_shapes, self._p_dtypes, mine, dev,
                            "parameter all gather over replicas for the step (sharded parameters)")
        own = set(self._own)
        self._gathered_peak = sum(t.numel() * t.element_size() for i, t in enumerate(full) if i not in own)
        full = [leaves[i] if i in own else t for i, t in enumerate(full)]
        return TrainState(self._unflatten_params(full), ts.opt, ts.step, ts.model_state, ts.amp)

    # ------------------------------------------------------------------ sharded state

    def _leaves_of(self, params) -> List[torch.Tensor]:
        return pytree.match(self._param_tree, params, _is_t, "params") if self._param_tree else [params]

    def _state_inputs(self, ts: TrainState) -> Dict[str, torch.Tensor]:
        """The update program's inputs that come from the state alone: parameters, optimizer slots, the
        learning rate and the update number (a pipeline rank has no whole batch to bind the loss with)."""
        dev = getattr(self.executor, "device", None) if getattr(self.executor, "name", "").startswith("compiled:cuda") else None
        named = dict(zip(self._p_names, self._leaves_of(ts.params)))
        named["lr"] = torch.tensor(self.optimizer.lr_at(ts.step), dtype=torch.float64, device=dev)
        named["t"] = torch.tensor(float(ts.step + 1), dtype=torch.float64, device=dev)
        for s in self._slots:
            for n, x in zip(self._p_names, self._slot_leaves(ts, s)):
                named[f"opt_{s}_{n}"] = x
        return named

    def _slot_leaves(self, ts: TrainState, s: str) -> List[torch.Tensor]:
        return pytree.match(self._param_tree, ts.opt[s], _is_t, f"opt[{s!r}]") if self._param_tree else [ts.opt[s]]

    def _owned_slots(self, params) -> Dict[str, Any]:
        """Zeros for the optimizer slots of the tensors this replica owns; an empty tensor stands in
        every other place of the tree, so no replica ever allocates the whole state."""
        leaves = pytree.match(self._param_tree, params, _is_t, "params") if self._param_tree else [params]
        own = set(self._own)
        out = {}
        for s in self._slots:
            out[s] = self._unflatten_params([
                torch.zeros(self.optimizer.slot_shape(s, tuple(t.shape)), dtype=t.dtype, device=t.device) if i in own
                else torch.empty(0, dtype=t.dtype, device=t.device) for i, t in enumerate(leaves)])
        return out

    def shard_state(self, ts: TrainState) -> TrainState:
        """`ts` with this replica's share of the optimizer state only (after `load`, or to enter a
        sharded step from a whole state). No collective."""
        if not self.shard:
            return ts
        own = set(self._own)
        opt = {}
        for s in self._slots:
            opt[s] = self._unflatten_params([t if i in own else torch.empty(0, dtype=t.dtype, device=t.device)
                                             for i, t in enumerate(self._slot_leaves(ts, s))])
        params = self._own_params(ts.params) if self.shard == 2 else ts.params
        return TrainState(params, opt, ts.step, ts.model_state, ts.amp)

    def gather_state(self, ts: TrainState) -> TrainState:
        """The whole training state from the replicas' shares: one all gather per optimizer slot and
        dtype, called on every replica (it is a collective). The result is what the unsharded step
        holds, bit for bit, and is what `save` writes."""
        if not self.shard:
            return ts
        from .parallel.sharded import gather_owned
        dev = self._slot_leaves(ts, self._slots[0])[0].device if self._slots else None
        opt = {}
        for s in self._slots:
            leaves = self._slot_leaves(ts, s)
            shapes = [tuple(self.optimizer.slot_shape(s, sh)) for sh in self._p_shapes]
            full = gather_owned(self.dp, self._owner, shapes, [t.dtype for t in leaves],
                                [leaves[i] for i in self._own], dev, f"optimizer state {s} all gather over replicas")
            opt[s] = self._unflatten_params(full)
        params = ts.params
        if self.shard == 2:
            params = self._gather_params(ts).params
        return TrainState(params, opt, ts.step, ts.model_state, ts.amp)

    def state_bytes(self, ts: TrainState) -> Dict[str, int]:
        """What this replica holds: `optimizer` (bytes of the slots in `ts`), `optimizer_whole` (bytes
        of the unsharded state), `gradient_entries_after_sum` (entries of the summed gradients its last
        step kept; entries, because the reference executor computes in float64) and
        `gradient_entries_whole`."""
        el = [torch.empty((), dtype=d).element_size() for d in self._p_dtypes]
        whole_g = sum(_numel(sh) for sh in self._p_shapes)
        whole_o = sum(_numel(self.optimizer.slot_shape(s, sh)) * k for s in self._slots
                      for sh, k in zip(self._p_shapes, el))
        held = sum(t.numel() * t.element_size() for s in self._slots for t in self._slot_leaves(ts, s))
        kept = getattr(self._sums, "kept_entries", None)
        whole_p = sum(_numel(sh) * k for sh, k in zip(self._p_shapes, el))
        return {"optimizer": held, "optimizer_whole": whole_o,
                "gradient_entries_after_sum": whole_g if kept is None else kept, "gradient_entries_whole": whole_g,
                "params": sum(t.numel() * t.element_size() for t in self._leaves_of(ts.params)),
                "params_whole": whole_p, "gathered_peak": getattr(self, "_gathered_peak", 0)}

    # ------------------------------------------------------------------ one step

    def _inputs(self, ts: TrainState, args, kwargs) -> List[torch.Tensor]:
        named = self._named_inputs(ts, args, kwargs)
        return [named[v.name] for v in self.program.inputs]

    def _named_inputs(self, ts: TrainState, args, kwargs) -> Dict[str, torch.Tensor]:
        fn = self.loss_fn
        call = dict(kwargs)
        call[self.params_name] = ts.params
        if self.state_name is not None:
            call[self.state_name] = ts.model_state
        call.update(self.static)
        try:
            bound = fn.py_signature.bind(*args, **call) if not args else self._bind_positional(args, call)
        except TypeError as e:
            raise FitError(f"bad batch for {fn.name}: {e}", "TS760") from None
        bound.apply_defaults()
        calls = fn.calls
        try:
            tensors = fn._flat_arguments(self.compiled_loss, bound)
        finally:
            fn.calls = calls
        # the per step scalars live on the executor's device when it is CUDA: a compiled step whose inputs
        # are all CUDA tensors is replayed from a CUDA graph from its second call (docs/COMPILER.md,
        # Automatic graphs), which a host scalar input turned off
        dev = getattr(self.executor, "device", None) if getattr(self.executor, "name", "").startswith("compiled:cuda") else None
        if self._key_input:   # step n draws with call_key(seed, n), whatever ran before
            tensors[-1] = torch.tensor(rng.as_i64(rng.call_key(fn.seed, ts.step)), dtype=torch.int64, device=dev)
        named = {v.name: x for v, x in zip(self.compiled_loss.program.inputs, tensors)}
        named["lr"] = torch.tensor(self.optimizer.lr_at(ts.step), dtype=torch.float64, device=dev)
        named["t"] = torch.tensor(float(ts.step + 1), dtype=torch.float64, device=dev)
        pnames = self._p_names
        for s in self._slots:
            leaves = pytree.match(self._param_tree, ts.opt[s], _is_t, f"opt[{s!r}]") if self._param_tree else [ts.opt[s]]
            for n, x in zip(pnames, leaves):
                named[f"opt_{s}_{n}"] = x
        if self.scaler is not None:
            named["amp_scale"] = ts.amp["scale"]
            named["amp_growth"] = ts.amp["growth"]
        return named

    def _bind_positional(self, args, call):
        """Bind the batch positionally to the loss parameters that are neither params nor state."""
        names = [n for n in self.loss_fn.py_signature.parameters
                 if n not in (self.params_name, self.state_name) and n not in self.static]
        if len(args) > len(names):
            raise TypeError(f"[TS1811] {len(args)} batch values for {len(names)} batch parameters {names}")
        for n, a in zip(names, args):
            if n in call:
                raise TypeError(f"[TS1811] {n} given twice")
            call[n] = a
        return self.loss_fn.py_signature.bind(**call)

    def _micro_batches(self, batch, batch_kw):
        """The local batch split into `accumulate` equal micro batches along dim 0."""
        k = self.accumulate
        if k == 1:
            return [(batch, batch_kw)]

        def split(x, name):
            if not isinstance(x, torch.Tensor) or x.dim() == 0:
                return [x] * k
            if x.shape[0] % k:
                raise FitError(f"batch value {name} has {x.shape[0]} rows, which does not split into accumulate={k} "
                               "equal micro batches (the mean of micro batch means is the batch mean only when "
                               "they are equal)", "TS823")
            return list(x.chunk(k, dim=0))
        cols = [split(x, f"#{i}") for i, x in enumerate(batch)]
        kws = {n: split(x, n) for n, x in batch_kw.items()}
        return [(tuple(c[m] for c in cols), {n: v[m] for n, v in kws.items()}) for m in range(k)]

    def _replicas_hold_equal_batches(self, batch, batch_kw, wait: bool = True):
        """TS1210 when the replicas hold batches of different row counts. The sum over replicas is
        divided by accumulate * world, which is the whole batch mean only when every replica holds
        the same rows (a batch of 32 split over 3 ranks gives 11, 11 and 10). One small all gather per
        step, issued before any other collective of the step, so every replica raises the same error.

        ``wait=False`` with a communicator that can start it (``all_gather_start``): the gather starts
        now and the returned callable judges it later, before the update; the host then does not wait
        for the replicas' row counts before it launches the forward pass. Otherwise it judges now and
        returns None."""
        named = [(f"#{i}", x) for i, x in enumerate(batch)] + list(batch_kw.items())
        named = [(n, x) for n, x in named if isinstance(x, torch.Tensor) and x.dim() > 0]
        if not named:
            return None
        mine = torch.tensor([[x.shape[0] for _, x in named]], dtype=torch.int64)
        group = tuple(range(self.dp.world))
        purpose = "batch rows per replica (equal shards check)"
        start = getattr(self.dp, "all_gather_start", None)
        if start is not None and not wait:
            pend = start(mine, group, 0, purpose)
            return lambda: self._equal_rows_verdict(named, pend.wait())
        self._equal_rows_verdict(named, self.dp.all_gather(mine, group, 0, purpose))
        return None

    def _equal_rows_verdict(self, named, got) -> None:
        for r in range(1, got.shape[0]):
            bad = (got[r] != got[0]).nonzero()
            if bad.numel():
                i = int(bad[0])
                rows = [int(v) for v in got[:, i]]
                world, total = self.dp.world, sum(rows)
                fix = (f"give every replica {total // world} rows" if total % world == 0 else
                       f"{total} rows do not split into {world} equal shards: pad or drop {total % world} of them")
                raise FitError(f"replica {r} holds {rows[r]} rows of batch value {named[i][0]} but replica 0 holds "
                               f"{rows[0]} (rows per replica: {rows}). The data parallel step divides the sum over "
                               f"replicas by their count, which is the whole batch mean only for equal shards; {fix}",
                               "TS1210")

    def _run_split(self, ts: TrainState, batch, batch_kw):
        """Forward and backward per micro batch, sums over micro batches and replicas, then the update."""
        from .parallel.native import BucketSum, reduce_mean, replicas_agree

        dp = self.dp is not None and self.dp.world > 1
        # The check is judged first, before any compute. Judged before the update instead (all_gather_start),
        # reading the replicas' row counts synchronized the host with the backward pass mid step, and
        # the host work between the sums and the update was no longer hidden behind the GPU: 2 x T4
        # MLP 5.80 ms a step against 4.97 with the check first (Kaggle, 11-29, different trees). At the
        # start of a step the GPU is idle after the last step's read of its loss, so it costs one
        # small collective there.
        if dp and self._fresh_call("step start", ()):
            self._meet_first_step()
        verdict = self._replicas_hold_equal_batches(batch, batch_kw) if dp else None
        if self.shard == 2:
            ts = self._gather_params(ts)
        G = self.grad_program
        n_g = len(G.outputs) - self._n_fwd
        n_fwd = self._n_fwd
        loss_sum, grad_sums, aux = None, None, None
        named = None
        sums = self._sums
        if dp and sums is None:
            if self.shard_gradients:
                from .parallel.sharded import ShardSum
                sums = self._sums = ShardSum(self.dp, self._owner, self.accumulate)
            else:
                sums = self._sums = BucketSum(self.dp, self.bucket_bytes, self.accumulate)
        hookable = dp and getattr(self._grad_run, "accepts_on_output", False)
        for mb, (b, kw) in enumerate(self._micro_batches(batch, batch_kw)):
            named = self._named_inputs(ts, b, kw)
            gin = [named[v.name] for v in G.inputs]
            if getattr(self._grad_run, "binds_symbols", False):
                self._grad_run.bind(gin)
            fresh = dp and self._fresh_call("grad", gin)
            if dp and sums.ready:
                if mb == 0:
                    sums.begin()

                def put(j, t, mb=mb):
                    if j == 0:
                        sums.add(mb, -1, t)
                    elif j >= n_fwd:
                        sums.add(mb, j - n_fwd, t)
                # the last micro batch starts the buckets from inside the launch loop (overlap)
                if hookable and self._overlap_on(sums) and mb == self.accumulate - 1 and not fresh:
                    outs = self._grad_run(gin, on_output=put)
                else:
                    outs = self._met(fresh, "the backward pass's first call", lambda: self._grad_run(gin))
                    for j in [0] + list(range(n_fwd + n_g - 1, n_fwd - 1, -1)):
                        put(j, outs[j])
            else:
                outs = self._met(fresh, "the backward pass's first call", lambda: self._grad_run(gin))
            loss, grads = outs[0], list(outs[n_fwd:n_fwd + n_g])
            if mb == 0:
                aux = [o.detach() for o in outs[1:n_fwd]]
            if dp and not sums.ready:   # the first step lays the buckets out from its own results
                if mb == 0:   # one micro batch: its outputs are the sums (a later call could reuse them)
                    loss_sum, grad_sums = (loss, grads) if self.accumulate == 1 else                         (loss.clone(), [g.clone() for g in grads])
                else:
                    loss_sum = loss_sum + loss
                    grad_sums = [a + g for a, g in zip(grad_sums, grads)]
            elif not dp:
                if mb == 0:
                    loss_sum, grad_sums = (loss, grads) if self.accumulate == 1 else (loss.clone(), [g.clone() for g in grads])
                else:
                    loss_sum = loss_sum + loss
                    grad_sums = [a + g for a, g in zip(grad_sums, grads)]
        world = 1 if self.dp is None else self.dp.world
        count = float(self.accumulate * world)
        if dp:
            loss_shape = loss.shape
            if not sums.ready:
                sums.setup(loss_sum, grad_sums)
                sums.begin()
                sums.k, k = 1, sums.k     # one write of the micro batch sums, in bucket order
                for i in range(len(grad_sums) - 1, -1, -1):
                    sums.add(0, i, grad_sums[i])
                sums.add(0, -1, loss_sum)
                sums.k = k
            # Every gradient now sits in its bucket: the backward pass's own outputs are dropped before
            # the update runs, so a replica holds one gradient copy there (the buckets) instead of two
            # (2026-12-01, dist04: the update's peak was the new state plus both copies).
            outs = grads = loss = loss_sum = grad_sums = None
            loss_m, grad_m = sums.finish(count, loss_shape, n_g)
        else:
            loss_m, grad_m = reduce_mean(self.dp, loss_sum, grad_sums, count, self.bucket_bytes)
        if verdict is not None:
            verdict()           # TS1210 before the update, on every replica alike
        named["sync_loss"] = loss_m
        for i, g in enumerate(grad_m):
            if g is not None:
                named[f"sync_grad_{i}"] = g
        if self.shard_gradients:
            self._norm_parts(named, loss_m.device)
        uin = [named[v.name] for v in self.program.inputs]
        if getattr(self._run, "binds_symbols", False):
            self._run.bind(uin)
        fresh = dp and self._fresh_call("update", uin)
        outs = self._met(fresh, "the update's first call", lambda: self._run(uin))
        if self.shard:
            outs = self._whole_outputs(outs, named, loss_m.device, gather=self.shard == 1,
                                       keep_others=self.shard == 1)
        if self.dp is not None and self.check_replicas and self.shard != 2 and (ts.step + 1) % self.check_replicas == 0:
            replicas_agree(self.dp, self._p_names, outs[3:3 + self._n_params], ts.step)
        return outs, aux, uin

    def _meet_first_step(self) -> None:
        """Before the first collective of this step's first call, every replica meets the others
        through the key value store (``DeviceComm.rendezvous``, up to FIRST_CALL_WAIT_S). Replicas reach
        their first step at different times: a cold compile or a long load on one node, a warm cache on
        another. Without the meeting the first replica's equal shards all gather waited for the last
        one under the job's collective timeout (``join_from_env(timeout=...)``, 120 s by default),
        which is meant for steady steps, and a slow but healthy start failed the job. The
        meeting tells a slow replica from a dead one by its heartbeat: a replica that stopped answering
        fails the meeting within the job timeout. Steady steps keep the job timeout."""
        from .parallel.devices import meet_first_step

        meet_first_step(self.dp, self, "data parallel step")

    def _fresh_call(self, which: str, args) -> bool:
        """True the first time this step runs program ``which`` on these argument shapes and dtypes:
        the call that runs its first call float64 checks. Every replica sees the same shapes in the
        same order, so every replica gets the same answers."""
        key = (which, tuple((tuple(t.shape), str(t.dtype)) if isinstance(t, torch.Tensor) else type(t).__name__
                            for t in args))
        seen = self.__dict__.setdefault("_seen_calls", set())
        if key in seen:
            return False
        seen.add(key)
        return True

    def _met_fresh(self, which, args, what: str, call):
        """``call()`` of program ``which`` on ``args``, meeting the other replicas after it when it is a
        first call (``_fresh_call`` and ``_met``). For the programs whose next collective comes from
        outside ``_run_split``: the gradient norm shares (their all gather), the sharded update (the next
        step's first collective) and the layers of a layer sharded step (the next layer's all gather)."""
        fresh = self.dp is not None and self.dp.world > 1 and self._fresh_call(which, args)
        return self._met(fresh, what, call)

    def _met(self, fresh: bool, what: str, call):
        """``call()``; when ``fresh`` (a call that runs its first call checks), every replica then
        meets the others through the key value store (``DeviceComm.rendezvous``, up to
        FIRST_CALL_WAIT_S) before its next collective, and the meeting carries the verdict.

        One replica's checks can take far longer than another's; without the meeting the faster
        replica's next sum waited past NCCL's 600 s watchdog and both processes were ended (a 124M
        GPT step on 2 x T4, 2026-11-29). A replica whose call raised (a check refused its first call)
        posts its code and message and raises its own error; every other replica raises
        ReplicaRefused with that code as soon as it is posted, instead of waiting. Communicators
        without a store (the simulated ranks) do not meet."""
        meet = getattr(self.dp, "rendezvous", None) if fresh else None
        if meet is None:
            return call()
        purpose = f"{what} (data parallel step)"
        try:
            out = call()
        except BaseException as exc:
            meet(purpose, FIRST_CALL_WAIT_S, refusal=(_code_of(exc), f"{type(exc).__name__}: {exc}"))
            raise
        got = meet(purpose, FIRST_CALL_WAIT_S)
        if got is not None:
            r, code, msg = got
            raise ReplicaRefused(f"replica {r} refused {what}, so this replica stops too: {msg}", code, r)
        return out

    def _overlap_on(self, sums) -> bool:
        """Start gradient sums from inside the backward launch loop on this step? ``overlap='auto'``
        (default): only when the gradients fill two or more buckets. With one bucket its sum can start
        only when its last gradient is final, at the end of the backward pass, so starting it from the
        launch loop hides nothing and costs the backward pass its automatic CUDA graphs (measured on
        2 x T4, a 1.1M parameter MLP: 0.6 ms a step slower with the hook). The sums are the same bits
        either way."""
        if self.overlap != "auto":
            return bool(self.overlap)
        return len(getattr(sums, "buckets", ())) >= 2

    def _norm_parts(self, named: Dict[str, torch.Tensor], device, loss_from: Optional[int] = None) -> None:
        """Sharded gradients: this replica's shares of the gradient norm and its non finite flag, then
        one small all gather (float64: every float32, bfloat16 and float16 value is exact in it) that
        gives every replica every tensor's share. Fills the update program's `norm_part_i` and
        `sync_bad`. `loss_from`: the one rank that computed the loss (the last pipeline stage); every
        rank then takes the loss from that rank's row."""
        pin = [named[v.name] for v in self.parts_program.inputs]
        if getattr(self._parts_run, "binds_symbols", False):
            self._parts_run.bind(pin)
        pouts = self._met_fresh("parts", pin, "the gradient norm shares' first call", lambda: self._parts_run(pin))
        n = self._n_params
        row = torch.zeros(1, n + 2, dtype=torch.float64)
        row[0, 0] = 1.0 if bool(pouts[0]) else 0.0
        for a, i in enumerate(self._own):
            row[0, 1 + i] = pouts[1 + a].double()
        row[0, n + 1] = named["sync_loss"].double()
        got = self.dp.all_gather(row, tuple(range(self.dp.world)), 0,
                                 "gradient norm shares and non finite flags over replicas (sharded gradients)")
        named["sync_bad"] = torch.tensor(bool((got[:, 0] != 0).any()), device=device)
        for i in range(n):
            # the gradient dtype when that holds the share exactly (a compiled executor's float32 sum),
            # else float64 as it came (the reference executor computes in float64)
            v = got[self._owner[i], 1 + i].clone()
            c = v.to(self._p_dtypes[i])
            named[f"norm_part_{i}"] = (c if bool(c.double() == v) else v).to(device)
        if loss_from is not None and loss_from != self.dp.rank:
            # the declared dtype when that holds the value exactly (a compiled executor's float32 loss),
            # else float64 as it came (the reference executor computes the loss in float64)
            mine, v = named["sync_loss"], got[loss_from, n + 1].clone()
            c = v.to(mine.dtype)
            named["sync_loss"] = (c if bool(c.double() == v) else v).to(mine.device)

    def _whole_outputs(self, outs, named: Dict[str, torch.Tensor], device, gather: bool = True,
                       keep_others: bool = True) -> List[torch.Tensor]:
        """The update program of a sharded step returns this replica's tensors only. All gather the
        new parameters (every replica then holds all of them, bit for bit the owner's) and put the new
        slots of the owned tensors into the full tree; the result has the layout of an unsharded
        step's outputs."""
        from .parallel.sharded import gather_owned

        own, n = self._own, self._n_params
        n_car = len(own) * (1 + len(self._slots))
        got = [o.to(v.type.dtype) for o, v in zip(outs[3:3 + n_car], self.program.outputs[3:])]
        if gather:
            params = gather_owned(self.dp, self._owner, self._p_shapes, self._p_dtypes, got[:len(own)], device,
                                  "parameter all gather over replicas (sharded state)")
        else:   # pipeline stages: a rank holds its own tensors only, the other places keep their stand in
            # keep_others=False (shard=2): the gathered parameters of the other replicas are dropped
            params = [named[name] if keep_others else named[name].new_empty(0) for name in self._p_names]
            for i, t in zip(own, got):
                params[i] = t
        slots: List[torch.Tensor] = []
        for j, s in enumerate(self._slots):
            mine = dict(zip(own, got[len(own) * (j + 1):len(own) * (j + 2)]))
            for i, name in enumerate(self._p_names):
                old = named[f"opt_{s}_{name}"]
                # a whole state handed to a sharded step (after load): the other replicas' slots are dropped
                slots.append(mine[i] if i in mine else (old if old.numel() == 0 else old.new_empty(0)))
        return list(outs[:3]) + params + slots

    def __call__(self, ts: TrainState, *batch, **batch_kw) -> Tuple[TrainState, StepResult]:
        if not isinstance(ts, TrainState):
            raise FitError(f"a step is called as step(ts, *batch) with the TrainState that step.init(params) builds "
                           f"and the previous call returns; got {type(ts).__name__}", "TS023")
        t0 = time.perf_counter()
        if self.split:
            outs, aux_split, inputs = self._run_split(ts, batch, batch_kw)
        else:
            inputs = self._inputs(ts, batch, batch_kw)
            if getattr(self._run, "binds_symbols", False):
                self._run.bind(inputs)
            outs = self._run(inputs)
        loss, norm, bad = outs[0], outs[1], bool(outs[2])
        k = 3
        new_carried = list(outs[k:]) if self.shard else \
            [o if o.dtype is v.type.dtype else o.to(v.type.dtype) for o, v in zip(outs[k:], self.program.outputs[k:])]
        npar = self._n_params
        lr = self.optimizer.lr_at(ts.step)
        if bad and self.scaler is None:
            from .train.trainer import first_nonfinite
            report = first_nonfinite(self.program, [x.detach().cpu() for x in inputs])
            raise NonFiniteStep(f"training step {ts.step}: the loss or a gradient is not finite (loss "
                                f"{float(loss):.4g}, grad norm {float(norm):.4g}); the step was not applied. "
                                f"{report.get('message', '')}", report)
        params = self._unflatten_params(new_carried[:npar])
        opt = {}
        for j, s in enumerate(self._slots):
            opt[s] = self._unflatten_params(new_carried[npar * (j + 1):npar * (j + 2)])
        k2 = npar * (1 + len(self._slots))
        model_state = ts.model_state
        if self._n_state:
            model_state = pytree.unflatten(self._state_tree, new_carried[k2:k2 + self._n_state])
        k3 = k2 + self._n_state
        aux = None
        if self._n_aux:
            leaves = aux_split if self.split else [o.detach() for o in outs[k + k3:k + k3 + self._n_aux]]
            aux = pytree.unflatten(self._aux_tree, leaves)
            aux = aux[0] if len(aux) == 1 else aux
        amp = ts.amp
        if self.scaler is not None:
            amp = {"scale": new_carried[-2], "growth": new_carried[-1]}
        new = TrainState(params, opt, ts.step + 1, model_state, amp)
        return new, StepResult(ts.step, float(loss), float(norm), lr, bool(bad), aux, time.perf_counter() - t0)

    def _unflatten_params(self, leaves):
        return pytree.unflatten(self._param_tree, leaves) if self._param_tree is not None else leaves[0]

    # ------------------------------------------------------------------ checkpoints

    def _named(self, ts: TrainState) -> Dict[str, torch.Tensor]:
        out = {}

        def add(prefix, tree, spec):
            leaves = pytree.match(spec, tree, _is_t, prefix) if spec is not None else [tree]
            paths = pytree.leaf_paths(spec, prefix) if spec is not None else [prefix]
            for pth, x in zip(paths, leaves):
                out[pth] = x.detach().to("cpu").contiguous()

        add("params", ts.params, self._param_tree)
        for s in self._slots:
            add(f"opt.{s}", ts.opt[s], self._param_tree)
        if self.state_name is not None:
            add("model_state", ts.model_state, self._state_tree)
        if ts.amp is not None:
            out["amp.scale"] = ts.amp["scale"].detach().cpu()
            out["amp.growth"] = ts.amp["growth"].detach().cpu()
        return out

    def verification(self) -> Dict[str, Any]:
        """Did the step's compiled programs pass their float64 check? A dict with ``executor``,
        ``programs`` (how many compiled programs have run their first call), ``verified`` (True when
        at least one ran and every one that ran passed) and ``max_error`` (the largest end to end error
        against the float64 reference). On the reference executor the step is the float64 reference
        itself: ``verified`` is True and ``programs`` is 0. Call it after the first step; before it,
        ``verified`` is False. With an executor shared by several functions the programs of all of them
        are counted."""
        name = getattr(self.executor, "name", type(self.executor).__name__)
        if isinstance(self.executor, ReferenceExecutor):
            return {"executor": name, "programs": 0, "verified": True, "max_error": 0.0}
        # a program that has not run its first call yet has verified False and max_error 0.0
        ran = [cp for cp in (getattr(self.executor, "programs", None) or [])
               if getattr(cp, "verified", False) or getattr(cp, "max_error", 0.0)]
        return {"executor": name, "programs": len(ran), "verified": bool(ran) and all(cp.verified for cp in ran),
                "max_error": max((float(cp.max_error) for cp in ran), default=0.0)}

    def config(self) -> Dict[str, Any]:
        """The step's settings (loss, optimizer, clipping, precision, parameter names) as a JSON ready dict;
        checkpoints store it, and a load checks it matches.

        Returns:
            a dict.
        """
        cfg = {"loss": self.loss_fn.name, "optimizer": self.optimizer.config(), "clip": self.clip,
               "precision": self.precision, "params": self.params_name, "state": self.state_name}
        if self.clip_value is not None or self.clip_norm_type != 2.0:
            cfg["clip_value"], cfg["clip_norm_type"] = self.clip_value, self.clip_norm_type
        if self.split:
            cfg["accumulate"] = self.accumulate
            cfg["data_parallel"] = None if self.dp is None else self.dp.world
        if self.shard:
            cfg["shard"] = [self.shard, self.shard_gradients]
        if self.canonical_norm:
            cfg["canonical_norm"] = True
        return cfg

    def save(self, path: str, ts: TrainState, loader: Any = None) -> str:
        """A safetensors file with every carried tensor (params, optimizer slots, model state, loss
        scale) and, as metadata, the step count, the step program's hash and the configuration. With
        ``loader`` (a ``truestar.data.Loader``) its position too, so ``load(path, loader=...)`` makes the
        next batch the one the uninterrupted run would have taken."""
        from .interop.safetensors import save_file

        tensors, meta = self._save_payload(ts, loader)
        return save_file(tensors, path, meta)

    def save_async(self, path: str, ts: TrainState, loader: Any = None):
        """``save`` with the file written on a writer thread, so the training loop does not wait for the
        disk. The state is copied (and the loader position read) before this returns, so the next
        step may update it at once; the file is byte for byte what ``save`` writes, and the checks
        (TS826) run here. Returns a ``SaveHandle``: ``result()`` waits and returns the path or raises
        the writer's error; ``truestar.interop.safetensors.flush_saves()`` waits for all of them.
        Saves finish in the order they were started."""
        from .interop.safetensors import save_file_async

        tensors, meta = self._save_payload(ts, loader)
        return save_file_async(tensors, path, meta)

    def _save_payload(self, ts: TrainState, loader: Any = None):
        if self.shard and (any(t.numel() == 0 and _numel(self.optimizer.slot_shape(s, sh)) != 0 for s in self._slots
                               for t, sh in zip(self._slot_leaves(ts, s), self._p_shapes))
                           or any(t.numel() == 0 and _numel(sh) != 0
                                  for t, sh in zip(self._leaves_of(ts.params), self._p_shapes))):
            raise FitError("this state holds one replica's share of the optimizer state (or, with shard=2, of the "
                           "parameters); a checkpoint needs all of it: ts = step.gather_state(ts) on every replica "
                           "(a collective), then save on one",
                           "TS826")
        meta = {"truestar.kind": "train_state", "truestar.step": str(int(ts.step)), "truestar.program": self.hash,
                "truestar.config": json.dumps(self.config(), sort_keys=True, default=str)}
        if loader is not None:
            meta[LOADER_KEY] = json.dumps(loader.state_dict(), sort_keys=True)
        return self._named(ts), meta

    def load(self, path: str, device=None, loader: Any = None, weights_only: bool = False) -> TrainState:
        """Read a checkpoint written by ``save`` of the same step program. Refuses another program
        (different model, loss, optimizer settings or precision, or the same model saved by a Truestar
        version whose step program differs) and names every missing, extra, misshapen or mistyped
        tensor at once. With ``loader``, restores the loader position the checkpoint holds (TS1389 when
        it holds none; the loader's own checks give TS1382 and TS1383).

        Args:
            path: the checkpoint file.
            device: where to put the tensors (default None, as saved).
            loader: a data loader whose position to restore (default None).
            weights_only: True reads the parameters (and model state) of a checkpoint of another step
                program with the same parameter names, shapes and dtypes, and starts new optimizer state
                from them with ``init``; the step count is kept, so a schedule goes on where it was. Use
                it to move a run to a step whose program changed (default False).
        Returns:
            The TrainState.
        Raises:
            TS764 (FitError): the checkpoint was written by another step program (without ``weights_only``).
            TS765 (FitError): not a training checkpoint, or its tensors do not match this step.
        """
        from .interop.safetensors import LoadReport, load_file

        rep = LoadReport(path)
        data = load_file(path, mmap=False, report=rep)
        meta = rep.metadata or {}
        if meta.get("truestar.kind") != "train_state":
            raise FitError(f"{path} is not a truestar training checkpoint (no truestar.kind=train_state metadata)", "TS765")
        if weights_only:
            return self._load_weights(path, data, meta, device, loader)
        if meta.get("truestar.program") != self.hash:
            raise FitError(f"{path} was written by another step program (hash {meta.get('truestar.program', '?')[:12]}, "
                           f"this one {self.hash[:12]}); its config: {meta.get('truestar.config')}. The model, loss, "
                           "optimizer or precision differ, or another Truestar version built the step: to resume, "
                           "load it with the version that wrote it, or keep its weights and start new optimizer "
                           "state with step.load(path, weights_only=True)", "TS764")
        step = int(meta["truestar.step"])
        like = self._named(self._template())
        problems = []
        for k, ref in like.items():
            if k not in data:
                problems.append(f"missing {k}")
            elif data[k].dtype != ref.dtype or tuple(data[k].shape) != tuple(ref.shape):
                problems.append(f"{k}: {data[k].dtype} {list(data[k].shape)}, expected {ref.dtype} {list(ref.shape)}")
        problems += [f"unexpected {k}" for k in data if k not in like]
        if problems:
            raise FitError(f"{path} does not match this step: " + "; ".join(problems), "TS765")
        dev = device

        def get(k):
            x = data[k].clone()
            return x if dev is None else x.to(dev)

        def tree(prefix, spec):
            if spec is None:
                return get(prefix)
            return pytree.unflatten(spec, [get(pth) for pth in pytree.leaf_paths(spec, prefix)])

        params = tree("params", self._param_tree)
        opt = {s: tree(f"opt.{s}", self._param_tree) for s in self._slots}
        ms = tree("model_state", self._state_tree) if self.state_name is not None else None
        amp = {"scale": get("amp.scale"), "growth": get("amp.growth")} if "amp.scale" in data else None
        if loader is not None:
            if LOADER_KEY not in meta:
                from .data.errors import DataError
                raise DataError("TS1389", f"a loader was passed but {path} has no loader position (save it with "
                                          "step.save(path, state, loader=loader), or fit(..., checkpoint=path) "
                                          "over the loader)")
            loader.load_state_dict(json.loads(meta[LOADER_KEY]))
        return TrainState(params, opt, step, ms, amp)

    def _load_weights(self, path, data, meta, device, loader) -> TrainState:
        """``load(weights_only=True)``: the parameters and model state of the file, new optimizer state."""
        like = {k: v for k, v in self._named(self._template()).items()
                if k.startswith("params") or k.startswith("model_state")}
        problems = []
        for k, ref in like.items():
            if k not in data:
                problems.append(f"missing {k}")
            elif data[k].dtype != ref.dtype or tuple(data[k].shape) != tuple(ref.shape):
                problems.append(f"{k}: {data[k].dtype} {list(data[k].shape)}, expected {ref.dtype} {list(ref.shape)}")
        if problems:
            raise FitError(f"{path} has other weights than this step: " + "; ".join(problems), "TS765")

        def tree(prefix, spec):
            def get(k):
                x = data[k].clone()
                return x if device is None else x.to(device)
            if spec is None:
                return get(prefix)
            return pytree.unflatten(spec, [get(pth) for pth in pytree.leaf_paths(spec, prefix)])

        ms = tree("model_state", self._state_tree) if self.state_name is not None else None
        ts = self.init(tree("params", self._param_tree), ms)
        ts.step = int(meta.get("truestar.step", 0))
        if loader is not None and LOADER_KEY in meta:
            loader.load_state_dict(json.loads(meta[LOADER_KEY]))
        return ts

    # ------------------------------------------------------------------ replica checkpoints

    def _checkpoint_types(self) -> Dict[str, Tuple[torch.dtype, tuple]]:
        """Checkpoint name -> (dtype, shape) of the whole state, computed once."""
        if getattr(self, "_ck_types", None) is None:
            self._ck_types = {k: (t.dtype, tuple(t.shape)) for k, t in self._named(self._template()).items()}
        return self._ck_types

    def _leaf_owner(self) -> Dict[str, int]:
        """Checkpoint name -> the replica that writes it: a parameter and its optimizer slots go with
        the parameter's owner (replica 0 when the state is not sharded), model state and loss scale
        with replica 0."""
        owner = self._owner if self.shard else [0] * self._n_params
        out: Dict[str, int] = {}
        for prefix in ["params"] + [f"opt.{s}" for s in self._slots]:
            paths = pytree.leaf_paths(self._param_tree, prefix) if self._param_tree is not None else [prefix]
            for i, pth in enumerate(paths):
                out[pth] = owner[i]
        return out

    def save_replica(self, folder: str, ts: TrainState, loader: Any = None) -> str:
        """Write this replica's part of the training state to ``folder``; every replica calls it, with
        no collective and no gathered copy of the state. Returns the file written.

        A replica writes the parameters it owns and their optimizer slots (with an unsharded state,
        replica 0 writes everything and the others an empty part), each part atomically, with a sha256
        over its tensors, the step count, the step's hash and its layout free math hash. With ``loader``
        its position goes in too. ``load_replicas`` reads the folder back on any number of replicas.

        Args:
            folder: the checkpoint folder, created when missing; use one folder per saved step.
            ts: this replica's state, sharded or whole.
            loader: an optional ``truestar.data.Loader`` whose position is saved with the state.
        Returns:
            the path of ``replica-<rank>-of-<world>.safetensors`` in ``folder``.
        Raises:
            TS1700 (DataError): when ``ts`` lacks a tensor this replica owns.
        """
        from .interop.safetensors import save_file

        part, meta, path = self._replica_payload(folder, ts, loader)
        meta["truestar.sha256"] = _tensors_digest(part)
        return save_file(part, path, meta)

    def save_replica_async(self, folder: str, ts: TrainState, loader: Any = None):
        """``save_replica`` with the file written on a writer thread (see ``save_async``): this replica's
        tensors are copied and its loader position read before this returns, the checksum and the file
        come from the writer. The file is byte for byte what ``save_replica`` writes. Returns a
        ``SaveHandle`` whose ``result()`` is the path."""
        from .interop.safetensors import save_file_async

        part, meta, path = self._replica_payload(folder, ts, loader)
        return save_file_async(part, path, meta, prepare=lambda snap: {"truestar.sha256": _tensors_digest(snap)})

    def _replica_payload(self, folder: str, ts: TrainState, loader: Any = None):
        import os

        from .data.errors import DataError

        rank, world = (self.dp.rank, self.dp.world) if self.dp is not None else (0, 1)
        owner = self._leaf_owner()
        named = self._named(ts)
        like = self._checkpoint_types()
        part = {}
        for k, t in named.items():
            if owner.get(k, 0) != rank:
                continue
            if tuple(t.shape) != like[k][1]:
                raise DataError("TS1700", f"{k} is owned by replica {rank} but this state holds {list(t.shape)}, "
                                          f"not {list(like[k][1])}")
            part[k] = t
        meta = {"truestar.kind": "train_state_replica", "truestar.step": str(int(ts.step)),
                "truestar.program": self.hash, "truestar.math": self.math_hash,
                "truestar.config": json.dumps(self.config(), sort_keys=True, default=str),
                "truestar.replica": f"{rank}/{world}"}
        if loader is not None:
            meta[LOADER_KEY] = json.dumps(loader.state_dict(), sort_keys=True)
        os.makedirs(folder, exist_ok=True)
        return part, meta, os.path.join(folder, f"replica-{rank:05d}-of-{world:05d}.safetensors")

    def load_replicas(self, folder: str, device=None, loader: Any = None, share: Optional[bool] = None
                      ) -> TrainState:
        """Read a folder written by ``save_replica`` on any number of replicas into this step, whatever
        its own layout: the same model, loss and optimizer settings are enough (the math hash).

        Every part must be present, of the same step, with every tensor exactly once and its checksum
        intact. The whole state assembled from the parts is, bit for bit, what ``gather_state`` gave
        on the saving replicas.

        Args:
            folder: the folder ``save_replica`` wrote.
            device: where the tensors go; default None keeps them on the CPU.
            loader: an optional loader to restore; it takes the position saved by the replica of its
                own rank, or, saved with another number of replicas, the position of replica 0 as an
                elastic resume (docs/DATA.md).
            share: True returns only this replica's share (``shard_state``), False the whole state;
                default None shares when the step is sharded.
        Returns:
            the ``TrainState``.
        Raises:
            TS1700 (DataError): a part is missing, the parts mix steps or replica counts, or a tensor
                is missing or in two parts.
            TS1701 (DataError): a part is not a replica checkpoint or fails its checksum.
            TS1702 (DataError): the parts were written by a step with another model, loss or optimizer.
            TS1389 (DataError): a loader was passed but the parts hold no loader position.
        """
        import glob
        import os
        import re

        from .data.errors import DataError
        from .interop.safetensors import LoadReport, SafetensorsError, load_file

        pat = re.compile(r"replica-(\d+)-of-(\d+)\.safetensors$")
        found = {}
        for p in sorted(glob.glob(os.path.join(glob.escape(folder), "replica-*-of-*.safetensors"))):
            m = pat.search(os.path.basename(p))
            if m:
                found[(int(m.group(1)), int(m.group(2)))] = p
        if not found:
            raise DataError("TS1700", f"{folder} holds no replica-<rank>-of-<world>.safetensors part")
        worlds = sorted({w for _, w in found})
        if len(worlds) != 1:
            raise DataError("TS1700", f"{folder} mixes parts of {worlds} replicas; keep one folder per saved step")
        world = worlds[0]
        lost = [r for r in range(world) if (r, world) not in found]
        if lost:
            raise DataError("TS1700", f"{folder} lacks the parts of replicas {lost} of {world} (a replica did not "
                                      "finish save_replica)")
        data: Dict[str, torch.Tensor] = {}
        where: Dict[str, int] = {}
        metas = []
        problems = []
        for r in range(world):
            path = found[(r, world)]
            rep = LoadReport(path)
            try:
                part = load_file(path, mmap=True, report=rep)
            except SafetensorsError as e:
                raise DataError("TS1701", f"{path}: {e}") from None
            meta = rep.metadata or {}
            if meta.get("truestar.kind") != "train_state_replica" or meta.get("truestar.replica") != f"{r}/{world}":
                raise DataError("TS1701", f"{path} is not part {r} of {world} of a replica checkpoint")
            if meta.get("truestar.sha256") != _tensors_digest(part):
                raise DataError("TS1701", f"{path} fails its checksum: the file changed after it was written")
            if meta.get("truestar.math") != self.math_hash:
                raise DataError("TS1702", f"{path} was written by a step with another model, loss or optimizer "
                                          f"(math hash {str(meta.get('truestar.math'))[:12]}, this step "
                                          f"{self.math_hash[:12]}); its config: {meta.get('truestar.config')}")
            for k, t in part.items():
                if k in data:
                    problems.append(f"{k} in the parts of replicas {where[k]} and {r}")
                data[k], where[k] = t, r
            metas.append(meta)
        steps = sorted({m["truestar.step"] for m in metas})
        if len(steps) != 1:
            raise DataError("TS1700", f"{folder} mixes parts of steps {steps}")
        like = self._checkpoint_types()
        for k, (dt, shape) in like.items():
            if k not in data:
                problems.append(f"missing {k}")
            elif data[k].dtype != dt or tuple(data[k].shape) != shape:
                problems.append(f"{k}: {data[k].dtype} {list(data[k].shape)}, expected {dt} {list(shape)}")
        problems += [f"unexpected {k}" for k in data if k not in like]
        if problems:
            raise DataError("TS1700", f"{folder} does not hold this step's state exactly once: " + "; ".join(problems))

        def tree(prefix, spec):
            if spec is None:
                return data[prefix]
            return pytree.unflatten(spec, [data[q] for q in pytree.leaf_paths(spec, prefix)])

        params = tree("params", self._param_tree)
        opt = {s: tree(f"opt.{s}", self._param_tree) for s in self._slots}
        ms = tree("model_state", self._state_tree) if self.state_name is not None else None
        amp = {"scale": data["amp.scale"], "growth": data["amp.growth"]} if "amp.scale" in data else None
        ts = TrainState(params, opt, int(steps[0]), ms, amp)
        if self.shard if share is None else share:
            ts = self.shard_state(ts)
        # copies of what is kept, so no tensor holds the memory map (the folder can be deleted)
        ts = TrainState(_copy_tree(ts.params, device), _copy_tree(ts.opt, device), ts.step,
                        _copy_tree(ts.model_state, device), _copy_tree(ts.amp, device))
        if loader is not None:
            same = world == getattr(loader, "world", 1)
            m = metas[getattr(loader, "rank", 0) if same else 0]
            if LOADER_KEY not in m:
                raise DataError("TS1389", f"a loader was passed but {folder} holds no loader position (pass "
                                          "loader= to save_replica)")
            loader.load_state_dict(json.loads(m[LOADER_KEY]), elastic=not same)
        return ts

    def _template(self) -> TrainState:
        sig = self.compiled_loss.signature
        types = dict(sig.params)

        def zeros_tree(name, spec):
            if spec is None:
                t = types[name]
                return torch.zeros(tuple(int(d) for d in t.shape), dtype=t.dtype)
            paths = pytree.leaf_paths(spec, name)
            return pytree.unflatten(spec, [torch.zeros(tuple(int(d) for d in types[q].shape), dtype=types[q].dtype)
                                           for q in paths])

        p = zeros_tree(self.params_name, self._param_tree)
        ms = zeros_tree(self.state_name, self._state_tree) if self.state_name is not None else None
        if self.shard:   # a checkpoint holds the whole state (save refuses one replica's share)
            return TrainState(p, self.optimizer.init(p), 0, ms, None)
        return self.init(p, ms)


def train_step(loss_fn: NativeFunction, optimizer: Any, *, params: str = "p", state: Optional[str] = None,
               clip: Optional[float] = None, precision: Optional[str] = None, loss_scale: Any = "auto",
               executor: Any = None, static: Optional[Dict[str, Any]] = None, loop_memory: str = "auto",
               data_parallel: Any = None,
               accumulate: int = 1, bucket_bytes: int = 25 << 20, check_replicas: int = 0, shard: int = 0,
               shard_gradients: bool = False, canonical_norm: bool = False,
               clip_value: Optional[float] = None, clip_norm_type: float = 2.0, overlap: Union[str, bool] = "auto",
               layers: Optional[Sequence[Tuple[str, Any]]] = None) -> Step:
    """Build the one program training step of ``loss_fn``: forward, backward, clipping and the optimizer update.

    ``step.init(params)`` makes the state, ``step(ts, *batch)`` returns the next state and a ``StepResult``
    (``step``, ``loss``, ``grad_norm``, ``lr``, ``skipped``, ``aux``, ``seconds``), and ``step.save(path, ts)`` and
    ``step.load(path)`` write and read the whole state: parameters, optimizer slots, step count, model state and loss
    scale. Nothing is hidden inside the step, so a resumed run takes the same steps (see the module docstring).

    data_parallel: a communicator over the replicas (``truestar.parallel.devices.DeviceComm``, docs/TRAINING.md,
    Several devices): each rank passes its own rows, the step averages loss and gradients over ranks in fixed
    buckets before clipping and the update, so every replica takes the single device step of the whole
    batch. accumulate: split the batch into that many equal micro batches, one forward and backward each.
    check_replicas: every that many steps, compare parameter fingerprints across replicas (TS824).
    overlap: with data parallel on the compiled executor, start each gradient bucket's sum over
    replicas from inside the backward pass's launch loop, as soon as its gradients are final (the
    backward pass then runs without automatic CUDA graphs). False: after the backward pass, which keeps
    the graphs. "auto" (default): overlap only when the gradients fill two or more buckets (with one
    bucket nothing can start before the backward pass ends). The sums are the same bits either way.
    shard: 1 shards the optimizer state over the replicas by whole tensors: each replica owns some of the
    parameter tensors, keeps optimizer slots for those only, updates only those, and the new parameters
    are all gathered. The step is bitwise the unsharded data parallel step, the clipping norm included.
    shard_gradients=True: the gradient sum is a reduce scatter, so after it a replica holds the summed
    gradients of its own tensors only, and the norm is combined from every tensor's share in parameter
    order: the canonical norm.
    canonical_norm: compute the gradient norm as every tensor's stored share combined in parameter order
    (``optim.canonical_norm``), one tree on every executor and in every layout. The default norm has the
    same ops, but a compiled executor may fuse them into one reduction kernel with other last bits. A
    single device step without clipping by norm and without loss scaling (nothing in its update reads the
    norm or the non finite flag) computes both with ``train.optim.monitor`` by default: row values
    stored by the update kernels, then one reduction per distinct row count, so the reported norm adds
    the per tensor sums in that fixed order; the parameters and optimizer state are the same bits. A
    step with sharded gradients or pipeline stages always computes the canonical norm, so it is bitwise
    the single device step built with ``canonical_norm=True`` on every executor, and bitwise the default
    step on the reference executor (docs/history/TRAINING_LOG.md, Sharded state).
    shard=2: the parameters are sharded between steps too (a replica holds the tensors it owns); the step
    gathers all of them for its compute and keeps only its own after the update. With
    ``layers=[(key, layer_fn), ...]`` (the loss's ``params`` a dict with one entry per layer, the layers
    native functions in the form of pipeline stages) the step gathers one layer at a time, before its
    forward and again before its backward, frees it after, and reduces each layer's gradients to their
    owners as soon as they are final (``parallel.sharded.LayerShardStep``).

    Args:
        loss_fn: the native function that computes the loss from the parameter tree and the batch values.
        optimizer: the optimizer (from ``truestar.optim``) whose update is part of the step program.
        params: the name of the loss parameter that holds the trained tree, "p" by default.
        state: the name of a loss parameter that holds model state, or None (default) for a loss without state.
        clip: the maximum global gradient norm, or None (default) for no clipping.
        precision: "f32", "bf16" or "f16", or None (default) for float32.
        loss_scale: "auto" (default, dynamic scaling for "f16" only), a loss scaler, or None for no scaling.
        executor: "reference", "cpu", "cuda", "cuda:bfloat16" and so on, or an Executor; None (default) is the
            reference executor.
        static: values of the loss function's static parameters, a dict, or None (default).
        loop_memory: how the backward pass of loops keeps memory, "auto" by default.
        data_parallel: a communicator over the replicas, or None (default) for a single device step.
        accumulate: how many equal micro batches one batch is split into (default 1).
        bucket_bytes: the size in bytes of one gradient bucket for the sum over replicas (default 25 << 20).
        check_replicas: every that many steps compare parameter fingerprints across replicas; 0 (default) never.
        shard: 0 (default) keeps all optimizer state on every replica, 1 shards it over the replicas, 2 shards the
            parameters too.
        shard_gradients: True makes the gradient sum a reduce scatter (default False).
        canonical_norm: True computes the gradient norm in the canonical order (default False).
        clip_value: clamp every gradient entry to plus or minus this value, or None (default).
        clip_norm_type: the norm type of ``clip``, 2.0 by default (also 1 or inf).
        overlap: "auto" (default), True or False, whether gradient bucket sums start inside the backward pass.
        layers: a list of (key, layer_fn) pairs for ``shard=2`` layer by layer gathering, or None (default).

    Returns:
        The step (a ``Step``, or a ``LayerShardStep`` for ``shard=2`` with ``layers``); ``step.init(params)`` builds
        its
        TrainState and ``step(ts, *batch)`` returns the new TrainState and a StepResult.

    Raises:
        TS826: ``layers`` is given without ``shard=2``, or ``shard=2`` with ``layers`` is asked for a step with model
            state or another precision than float32.
    Example:
        import os
        import tempfile

        import torch
        import truestar
        from truestar import Tensor, nn, optim
        from truestar.fitting import FitError

        net = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 2))


        @truestar.native
        def loss(p: net.spec, x: Tensor["B", 6], y: Tensor["B", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, x), y)


        step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, accumulate=2)
        ts = step.init(net.init(seed=0))
        torch.manual_seed(0)
        x = torch.randn(16, 6)
        y = x[:, :2].argmax(-1)
        losses = []
        for _ in range(5):
            ts, r = step(ts, x, y)
            assert r.grad_norm > 0 and not r.skipped
            losses.append(r.loss)
        assert losses[-1] < losses[0] and ts.step == 5

        path = step.save(os.path.join(tempfile.mkdtemp(), "state.safetensors"), ts)
        back = step.load(path)
        assert back.step == 5 and torch.equal(back.opt["m"]["0"]["w"], ts.opt["m"]["0"]["w"])

        try:
            truestar.train_step(loss, optim.AdamW(), clip=-1.0)
        except FitError as e:
            assert e.code == "TS762", e
        else:
            raise AssertionError("a negative clip was accepted")
    """
    if layers is not None:
        if shard != 2:
            raise FitError(f"layers is for shard=2 (parameters gathered one layer at a time); shard={shard}",
                           "TS826")
        if state is not None or precision not in (None, "f32", "float32"):
            raise FitError("shard=2 with layers runs float32 steps without model state", "TS826")
        from .parallel.sharded import LayerShardStep
        return LayerShardStep(loss_fn, layers, optimizer, data_parallel, params=params, accumulate=accumulate,
                              clip=clip, clip_value=clip_value, clip_norm_type=clip_norm_type, executor=executor,
                              static=static)
    return Step(loss_fn, optimizer, params=params, state=state, clip=clip, precision=precision,
                loss_scale=loss_scale, executor=executor, static=static, loop_memory=loop_memory,
                data_parallel=data_parallel, accumulate=accumulate, bucket_bytes=bucket_bytes, shard=shard,
                shard_gradients=shard_gradients, canonical_norm=canonical_norm,
                check_replicas=check_replicas, clip_value=clip_value, clip_norm_type=clip_norm_type,
                overlap=overlap)


def fit(step: Step, state: TrainState, batches: Iterable, *, steps: Optional[int] = None, log_every: int = 0,
        checkpoint: Optional[str] = None, checkpoint_every: int = 0, async_checkpoint: bool = False,
        on_step: Optional[Callable[[TrainState, StepResult], None]] = None,
        callbacks: Optional[List[Any]] = None) -> Tuple[TrainState, List[StepResult]]:
    """Run ``step`` over ``batches`` (each a tuple of positional batch values or a dict of keyword
    ones) for at most ``steps`` steps. Writes ``checkpoint`` every ``checkpoint_every`` steps and at
    the end when given. Returns the final state and one StepResult per step.

    Args:
        step: a ``Step`` from ``truestar.train_step(loss, optimizer, ...)``.
        state: the ``TrainState`` to start from: ``step.init(params)`` or ``step.load(path)``.
        batches: an iterable of batches (a list, a generator, a ``truestar.data.Loader``). Each is a
            tuple or list of the loss function's batch values in order, a dict of them by name, or a
            single tensor for a loss with one batch parameter.
        steps: stop after this many batches; default None runs until ``batches`` ends.
        log_every: print step, loss, gradient norm and learning rate every that many steps; default
            0 prints nothing.
        checkpoint: a safetensors path written by ``step.save`` at the end (and every
            ``checkpoint_every`` steps); default None writes nothing. When ``batches`` is a
            loader (it has ``state_dict``), its position is saved too, so ``step.load(path,
            loader=batches)`` resumes with the next batch.
        checkpoint_every: also write ``checkpoint`` whenever the state's step count is a multiple of
            this; default 0, only at the end.
        async_checkpoint: True writes the checkpoints on a writer thread (``step.save_async``), so a
            step does not wait for the disk; the state is copied first, the files are byte for byte
            those of ``step.save``, and ``fit`` waits for the last write (and raises a write error)
            before it returns. Default False.
        on_step: called as ``on_step(state, result)`` after every step; default None.
        callbacks: objects with any of ``begin(run)``, ``after_step(run, result)``, ``after_save(run, path)``
            and ``end(run)`` (``truestar.track``: ``JsonlSink``, ``MLflowSink``, ``WandbSink`` or a
            ``track.Callback`` subclass); each runs on rank 0 only unless it sets ``every_rank = True``.
            ``end`` runs also when a step raises. ``after_save`` gets each checkpoint once it is on disk
            (with ``async_checkpoint`` only the final one). Default None.
    Returns:
        ``(state, history)``: the final ``TrainState`` (``params``, ``opt``, ``step``,
        ``model_state``, ``amp``) and a list with one ``StepResult`` per step (``step``, ``loss``,
        ``grad_norm``, ``lr``, ``skipped``, ``aux``, ``seconds``).
    Raises:
        TS760 (FitError): when a batch does not fit the loss function's batch parameters.
        TS763 (NonFiniteStep): when the loss or a gradient is not finite (without loss scaling); the
            step is not applied and ``report`` names the first op whose result is not finite.
        TS826 (FitError): when a checkpoint is written from a state that holds only one replica's
            share of a sharded optimizer state.
        TypeError: when a batch holds more values than the loss has batch parameters, or one twice.
    Example:
        import os
        import tempfile

        import torch
        import truestar
        from truestar import Tensor, nn, optim

        NET = nn.Sequential(nn.Linear(4, 8, dtype="f64"), nn.GELU(), nn.Linear(8, 3, dtype="f64"))

        @truestar.native
        def loss(p: NET.spec, x: Tensor["B", 4, "f64"], y: Tensor["B", "i64"]):
            return nn.cross_entropy(NET(p, x), y)

        g = torch.Generator().manual_seed(0)
        x = torch.randn(16, 4, dtype=torch.float64, generator=g)
        y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
        step = truestar.train_step(loss, optim.SGD(lr=0.1))
        path = os.path.join(tempfile.mkdtemp(), "run.safetensors")
        state, history = truestar.fit(step, step.init(NET.init(seed=0)), [(x, y)] * 30, steps=20,
                                      checkpoint=path)
        assert len(history) == 20 and state.step == 20
        assert history[-1].loss < history[0].loss
        assert os.path.isfile(path) and step.load(path).step == 20
    """
    history: List[StepResult] = []
    # a loader's position counts every batch it hands out, so the checkpoints carry it, and no batch
    # is taken that will not be trained on (a resumed run would skip it)
    loader = batches if hasattr(batches, "state_dict") and hasattr(batches, "load_state_dict") else None
    cbs = None
    if callbacks:
        from . import track
        rk, wd = track.rank_and_world()
        run = track.FitRun(step=step, state=state, history=history, rank=rk, world=wd,
                           config=track.environment(step), started=time.time())
        cbs = track.Callbacks(callbacks, run)
        cbs.call("begin")

    def saved(path):
        if cbs is not None:
            cbs.run.state = state
            cbs.call("after_save", path)

    it = iter(batches)
    i = -1
    try:
        while steps is None or i + 1 < steps:
            try:
                batch = next(it)
            except StopIteration:
                break
            i += 1
            if isinstance(batch, dict):
                state, r = step(state, **batch)
            else:
                state, r = step(state, *(batch if isinstance(batch, (tuple, list)) else (batch,)))
            history.append(r)
            if log_every and (r.step % log_every == 0):
                print(f"step {r.step:6d}  loss {r.loss:.6f}  grad norm {r.grad_norm:.4f}  lr {r.lr:.3g}"
                      + ("  skipped" if r.skipped else ""))
            if cbs is not None:
                cbs.run.state = state
                cbs.call("after_step", r)
            if checkpoint and checkpoint_every and state.step % checkpoint_every == 0:
                (step.save_async if async_checkpoint else step.save)(checkpoint, state, loader=loader)
                if not async_checkpoint:   # an async write may not be on disk yet: only the last one is reported
                    saved(checkpoint)
            if on_step is not None:
                on_step(state, r)
        if checkpoint:
            (step.save_async if async_checkpoint else step.save)(checkpoint, state, loader=loader)
        if async_checkpoint and checkpoint:
            from .interop.safetensors import flush_saves
            flush_saves()
        if checkpoint:
            saved(checkpoint)
    except BaseException as e:
        if cbs is not None:
            cbs.run.error = e
            cbs.call("end")
            cbs = None
        raise
    if cbs is not None:
        cbs.run.state = state
        cbs.call("end")
    return state, history


__all__ = ["Step", "TrainState", "StepResult", "FitError", "NonFiniteStep", "train_step", "fit"]
