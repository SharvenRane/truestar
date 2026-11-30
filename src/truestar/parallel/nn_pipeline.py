"""A torch.nn.Sequential as the native functions of ``truestar.pipeline_step`` (cover4, the TS680 bridge).

``sequential_stages(model, pp, inputs, targets, loss)`` splits the children of ``model`` into ``pp``
contiguous stages (``runtime.split_stages``, the split of the layout check) and writes, for each
stage, a native function that calls the stage's modules through ``interop.TorchModule`` (imported
to IR and inlined, one way), plus the single device loss that calls the stages in order:

    stage 0:    (p, x0, x1, ...) -> h          the model inputs
    stage s:    (p, h) -> h
    last stage: (p, h, y) -> loss              loss(stage(h), y), a float scalar mean
    whole:      (p, x0, ..., y) -> loss        p = {"s0": ..., "s1": ..., ...}

Every stage returns ``boundary(h)`` so the single device program stores the value between two
stages, as the hand written pipelines do. The batch dim of every input and of h is the symbol
``B``. The native functions are written as source to a private directory (the front end reads a
function's source) and executed there; nothing is written into the user's tree. The result runs
on the native step: ``pipeline_step(whole, stages, ...)`` on thread, gloo or device ranks, bitwise
``train_step(whole, accumulate=k)``.

``loss`` is a torch callable ``loss(out, y) -> scalar`` (the mean over the micro batch), or an
object with ``sum(out, y)`` and ``count(y)`` (the layout check's losses): then ``sum / count``.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

import torch

_DTYPE = {torch.float64: "f64", torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16",
          torch.int64: "i64", torch.int32: "i32", torch.bool: "bool"}


class _Mean(torch.nn.Module):
    def __init__(self, loss):
        super().__init__()
        self.loss = loss

    def forward(self, out, y):
        if hasattr(self.loss, "sum") and hasattr(self.loss, "count"):
            count = getattr(self.loss, "count_traced", self.loss.count)
            return self.loss.sum(out, y) / count(y).to(out.dtype)
        return self.loss(out, y)


class _Head(torch.nn.Module):
    """The last stage's modules and the loss, one module (so they import as one program)."""

    def __init__(self, body: torch.nn.Module, loss):
        super().__init__()
        self.body = body
        self.mean = _Mean(loss)

    def forward(self, h, y):
        return self.mean(self.body(h), y)


def _ann(t: torch.Tensor) -> str:
    if t.dtype not in _DTYPE:
        raise TypeError(f"no native annotation for dtype {t.dtype}")
    dims = ['"B"'] + [str(int(d)) for d in t.shape[1:]]
    return "Tensor[" + ", ".join(dims + [f'"{_DTYPE[t.dtype]}"']) + "]"


def sequential_stages(model: torch.nn.Sequential, pp: int, inputs: Sequence[torch.Tensor], targets: torch.Tensor,
                      loss, directory: str = "") -> Tuple[Any, List[Tuple[str, Any]], Dict[str, Dict[str, torch.Tensor]]]:
    """(whole loss, [(key, stage native function)], initial params {key: {leaf: tensor}})."""
    import truestar
    from truestar import Tensor
    from ..interop.torch_module import TorchModule
    from .pipeline import boundary
    from .runtime import split_stages

    groups = split_stages(model, pp)
    kids = dict(model.named_children())
    mods = [torch.nn.Sequential(*[kids[n] for n in g]) for g in groups]
    mods[-1] = _Head(mods[-1], loss)
    tms = [TorchModule(m, f"stage{s}") for s, m in enumerate(mods)]
    inputs = list(inputs)
    with torch.no_grad():         # the activation between stages, for its annotation
        hs, h = [], inputs
        for m in mods[:-1]:
            h = m(*h) if isinstance(h, list) else m(h)
            hs.append(h)
    keys = [f"s{s}" for s in range(len(mods))]
    env: Dict[str, Any] = {"truestar": truestar, "Tensor": Tensor, "boundary": boundary}
    lines = ["import truestar", "from truestar import Tensor", ""]
    xs = [f"x{i}" for i in range(len(inputs))]
    x_args = ", ".join(f"{n}: {_ann(t)}" for n, t in zip(xs, inputs))
    y_ann = _ann(targets)
    for s, tm in enumerate(tms):
        env[f"M{s}"] = tm
        if s == 0:
            sig, call = x_args, ", ".join(xs)
        else:
            sig, call = f"h: {_ann(hs[s - 1])}", "h"
        if s == len(tms) - 1:
            lines += ["@truestar.native", f"def stage{s}(p: M{s}.spec, {sig}, y: {y_ann}):",
                      f"    return M{s}(p, {call}, y)", ""]
        else:
            lines += ["@truestar.native", f"def stage{s}(p: M{s}.spec, {sig}):",
                      f"    return boundary(M{s}(p, {call}))", ""]
    env["WHOLE"] = {k: tm.spec for k, tm in zip(keys, tms)}
    body = [f"    h = stage0(p['s0'], {', '.join(xs)})"]
    body += [f"    h = stage{s}(p['s{s}'], h)" for s in range(1, len(tms) - 1)]
    last = len(tms) - 1
    body += [f"    return stage{last}(p['s{last}'], h, y)"]
    lines += ["@truestar.native", f"def whole(p: WHOLE, {x_args}, y: {y_ann}):"] + body + [""]
    src = "\n".join(lines)
    directory = directory or tempfile.mkdtemp(prefix="truestar_pipeline_")
    path = os.path.join(directory, f"pipeline_{os.getpid()}_{id(model):x}.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    exec(compile(src, path, "exec"), env)  # noqa: S102 (source written above from fixed templates)
    stages = [(k, env[f"stage{s}"]) for s, k in enumerate(keys)]
    init = {k: tm.init() for k, tm in zip(keys, tms)}
    return env["whole"], stages, init


__all__ = ["sequential_stages"]


def check_optimizer(name: str, lr: float):
    """The truestar optimizer equal to the layout check's torch optimizer (runtime.make_optimizer):
    SGD with momentum 0.9, AdamW with weight decay 0.01 and torch's betas and eps."""
    from .. import optim

    if name == "sgd":
        return optim.SGD(lr=lr, momentum=0.9)
    if name == "adamw":
        return optim.AdamW(lr=lr, weight_decay=0.01)
    raise ValueError(f"optimizer {name!r}: sgd or adamw")


def run_native_pipeline_rank(rank: int, world: int, device: str, backend: str, model: torch.nn.Module, inputs,
                             targets, loss, layout, optimizer: str, lr: float, clip: float, directory: str = "",
                             order: str = "fixed"):
    """One rank of the layout check's pp layout on the native step (``truestar.pipeline_step``), the
    model taken through the bridge (``sequential_stages``). Returns a RankRecord with this rank's
    stage parameters before and after the step (their names in the torch model), the loss (last
    stage) and the clipping norm. rank = replica * pp + stage, as the layout's ranks (tp = 1)."""
    import time

    from .devices import DeviceComm, make_pipeline_groups
    from .runtime import RankRecord, split_stages

    S, D = layout.pp, layout.dp
    s, d = rank % S, rank // S
    rec = RankRecord(rank, 0, d)
    cpu = model.to("cpu")
    stages_names = split_stages(cpu, S)
    xs = [x.to("cpu") for x in inputs]
    whole, stages, init = sequential_stages(cpu, S, xs, targets.to("cpu"), loss, directory=directory)
    comm = DeviceComm(rank, world, device, backend, make_pipeline_groups(world, S), order=order)
    step = __import__("truestar").pipeline_step(whole, stages, check_optimizer(optimizer, lr), comm,
                                                micro_batches=layout.ga, clip=clip if clip > 0 else None,
                                                data_parallel=D)
    ts = step.init(init)
    rows = xs[0].shape[0] // D
    sl = slice(d * rows, (d + 1) * rows)
    batch = tuple(x[sl] for x in xs) if s == 0 else (targets.to("cpu")[sl],) if s == S - 1 else ()
    t0 = time.perf_counter()
    ts, r = step(ts, *batch)
    rec.seconds = time.perf_counter() - t0
    rec.loss = float(r.loss)
    rec.clip_norm = float(r.grad_norm) if clip > 0 else None
    kids = dict(cpu.named_children())
    key = f"s{s}"
    tm_names = []      # the stage module's parameter names, in the bridge's key order
    for child in stages_names[s]:
        for pn, p in kids[child].named_parameters():
            tm_names.append(f"{child}.{pn}")
    from ..interop.torch_module import _key
    stage_mod = torch.nn.Sequential(*[kids[c] for c in stages_names[s]])
    names_in_stage = [n for n, _ in stage_mod.named_parameters()]
    prefix = "body." if s == S - 1 else ""
    for local, full in zip(names_in_stage, tm_names):
        k = _key(prefix + local)
        before, after = init[key][k], ts.params[key][k]
        mname, _, short = full.rpartition(".")
        rec.owner[full] = (mname, None, short)
        rec.init[full] = before.detach().clone()
        rec.updated[full] = after.detach().clone()
    return rec
