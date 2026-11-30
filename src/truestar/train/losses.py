"""Losses as IR builders.

A loss declares the target inputs it needs (``targets``) and emits its nodes onto an
:class:`~truestar.train.edit.Editor` (``emit``), returning a 0 dim loss value. Every loss is built
from IR ops, with ``log_softmax`` (one op, the stable ``x - max - log sum exp(x - max)`` form) for
the classification losses. Definitions follow PyTorch exactly, including how label smoothing and
``ignore_index`` interact with the mean:

* ``MSE``: ``mean((pred - target)^2)`` (or the sum), as ``F.mse_loss``.
* ``CrossEntropy``: logits ``[N, C]``, int64 class targets ``[N]``. Per row, ``nll = -log p[y]`` and
  ``smooth = -sum_c log p[c]``; rows whose target equals ``ignore_index`` count for nothing. With
  reduction "mean" the loss is ``(1 - eps) * sum(nll) / n + eps / C * sum(smooth) / n`` with ``n``
  the number of counted rows, which is what ``F.cross_entropy(..., label_smoothing=eps)`` computes.
* ``CausalLM``: logits ``[B, T, V]`` and int64 tokens ``[B, T]``; position ``t`` predicts token
  ``t + 1``: ``CrossEntropy`` of ``logits[:, :-1]`` against ``tokens[:, 1:]``, flattened.

Class targets are compared with an ``arange`` to build the one hot mask, so no gather op is needed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Sequence, Tuple

from .._sympy import sympy, is_a  # noqa: F401 (imported on first use)
import torch

from ..ir.core import IRError, Value, dims_equal

TargetSpec = Tuple[str, torch.dtype, Tuple]


class Loss:
    """Base class of training losses: ``targets`` declares the target inputs for the model outputs, ``emit``
    appends the loss to an Editor and returns its 0 dim value.

    Args:
        The base class takes none; a subclass declares its own fields.
    """
    def targets(self, outputs: Sequence[Value]) -> List[TargetSpec]:
        """Declare the target inputs the loss needs.

        Args:
            outputs: the model's output values.
        Returns:
            list of (name, dtype, shape) for each target input; subclasses define it.
        Raises:
            NotImplementedError: on the base class.
        """
        raise NotImplementedError

    def emit(self, e, outputs: Sequence[Value], targets: Sequence[Value]) -> Value:
        """Append the loss to a program.

        Args:
            e: the Editor to add nodes to.
            outputs: the model's output values.
            targets: the target input values declared by ``targets``.
        Returns:
            the 0 dim loss value; subclasses define it.
        Raises:
            NotImplementedError: on the base class.
        """
        raise NotImplementedError

    def config(self) -> dict:
        """The settings as a dict.

        Returns:
            dict {"loss": class name, plus the loss's fields}; it goes into the checkpoint.
        """
        return {"loss": type(self).__name__, **asdict(self)}


def _check_reduction(r):
    if r not in ("mean", "sum"):
        raise IRError(f"reduction must be 'mean' or 'sum', got {r!r}")


@dataclass
class MSE(Loss):
    """Squared error of model output number ``output`` against a target of the same type, reduced by
    ``reduction`` ("mean" or "sum").

    Args:
        reduction: "mean" (default) or "sum".
        output: index of the model output that is compared, an int, default 0.
    Raises:
        IRError: reduction is not "mean" or "sum".
    """

    reduction: str = "mean"
    output: int = 0

    def __post_init__(self):
        _check_reduction(self.reduction)

    def targets(self, outputs):
        """Declare the target input.

        Args:
            outputs: the model's output values.
        Returns:
            [("target", dtype, shape)] of the chosen output.
        """
        t = outputs[self.output].type
        return [("target", t.dtype, t.shape)]

    def emit(self, e, outputs, targets):
        """Append the squared error, reduced by ``reduction``.

        Args:
            e: the Editor to add nodes to.
            outputs: the model's output values.
            targets: the one target value.
        Returns:
            the 0 dim loss value.
        """
        pred, (y,) = outputs[self.output], targets
        d = e.op("sub", pred, y, name="mse_diff")
        sq = e.op("mul", d, d, name="mse_sq")
        return e.op(self.reduction, sq, dims=None, keepdim=False, name="mse_loss")


def cross_entropy(e, logits: Value, target: Value, label_smoothing: float = 0.0, reduction: str = "mean",
                  ignore_index: int = -100) -> Value:
    """Emit cross entropy of ``logits: [N, C]`` against int64 ``target: [N]``. Returns a 0 dim value.

    Args:
        e: the Editor to emit into.
        logits: a Value [N, C] with a fixed class count C.
        target: an int64 or int32 Value [N] of class indices.
        label_smoothing: smoothing in [0, 1], a float, default 0.0.
        reduction: "mean" (default) or "sum".
        ignore_index: target value that is left out, an int, default -100.
    Returns:
        a 0 dim Value holding the loss.
    Raises:
        IRError: logits is not rank 2 or has a symbolic class count, target is not an integer vector of length N, or label_smoothing is outside [0, 1].
    """
    _check_reduction(reduction)
    if logits.type.rank != 2:
        raise IRError(f"cross_entropy takes logits [N, C], got {logits.type}; reshape first")
    if target.type.rank != 1 or target.type.dtype not in (torch.int64, torch.int32):
        raise IRError(f"cross_entropy takes integer class targets [N], got {target.type}")
    n, c = logits.type.shape
    if not isinstance(c, int):
        raise IRError(f"cross_entropy needs a fixed class count, got {logits.type}")
    if not dims_equal(n, target.type.shape[0]):
        raise IRError(f"cross_entropy: logits {logits.type} and target {target.type} disagree on N")
    if not 0.0 <= label_smoothing <= 1.0:
        raise IRError(f"label_smoothing must be in [0, 1], got {label_smoothing}")

    from ..ir.fused_ce import eligible as _fused_eligible
    logits_from_cast = any(nd.output is logits and nd.op == "cast" for nd in e.nodes)
    if _fused_eligible(label_smoothing, ignore_index):
        from ..ir import fused_ce as _fce
        # The logits come straight from a linear head and the loss is their only reader (attach_loss
        # makes the loss the program's only output): the head and the loss become one op that walks
        # the rows in blocks and never holds the [N, C] logits (ir/fused_ce.py, 2026-11-28).
        head = _fce.linear_head(e.nodes, logits) if getattr(e, "loss_is_only_output", False) else None
        if head is not None and not _fce.linear_enabled(head[0].output.type.dtype):
            head = None
        if head is not None:
            lin, drop = head
            x, w, b = lin.inputs
            gone = {id(m) for m in drop}
            e.nodes[:] = [m for m in e.nodes if id(m) not in gone]
            if x.type.rank != 2:
                x = e.op("reshape", x, shape=[n, w.type.shape[1]], name="ce_head_rows", source=lin.source)
            attrs = {} if logits.type.dtype == x.type.dtype else {"out_dtype": logits.type.dtype}
            if torch.finfo(lin.output.type.dtype).bits < 32:     # the 16 bit logits' overflow is kept
                attrs["logits_dtype"] = lin.output.type.dtype
            return e.op("linear_cross_entropy", x, w, b, target, reduction=reduction,
                        ignore_index=ignore_index, name="ce_linear", source=lin.source, **attrs)
    if _fused_eligible(label_smoothing, ignore_index) and not logits_from_cast:
        return e.op("fused_cross_entropy", logits, target, reduction=reduction,
                     label_smoothing=label_smoothing, ignore_index=ignore_index,
                     name="ce_fused")

    dt = logits.type.dtype
    lsm = e.op("log_softmax", logits, dim=1, name="ce_log_softmax")
    classes = e.op("arange", start=0, end=c, step=1, dtype=target.type.dtype, name="ce_classes")
    col = e.op("reshape", target, shape=[n, 1], name="ce_target_col")
    onehot = e.op("eq", classes, col, name="ce_onehot")  # bool [N, C]
    zero, one = e.const(0.0, dt), e.const(1.0, dt)
    picked = e.op("where", onehot, lsm, zero, name="ce_picked")
    nll = e.op("neg", e.op("sum", picked, dims=[1], keepdim=False), name="ce_nll")  # [N]
    valid = e.op("ne", target, e.const(ignore_index, target.type.dtype), name="ce_valid")
    # 0 on ignored rows, also when ignore_index is a class (the one hot pick alone keeps those)
    nll = e.op("where", valid, nll, zero, name="ce_nll_valid")
    terms = [(1.0 - label_smoothing, nll)]
    if label_smoothing > 0.0:
        smooth = e.op("neg", e.op("sum", lsm, dims=[1], keepdim=False), name="ce_smooth")
        smooth = e.op("where", valid, smooth, zero, name="ce_smooth_valid")
        terms.append((label_smoothing / c, smooth))
    count = None
    if reduction == "mean":
        count = e.op("sum", e.op("where", valid, one, zero), dims=None, keepdim=False, name="ce_count")
    total = None
    for w, t in terms:
        s = e.op("sum", t, dims=None, keepdim=False)
        if count is not None:
            s = e.op("div", s, count)
        if w != 1.0:
            s = e.op("mul", s, e.const(w, dt))
        total = s if total is None else e.op("add", total, s)
    return total


@dataclass
class CrossEntropy(Loss):
    """Cross entropy of model output number ``output`` (logits [N, C]) against int64 targets [N], with
    ``label_smoothing``, ``reduction`` ("mean" or "sum") and ``ignore_index``.

    Args:
        label_smoothing: smoothing in [0, 1], a float, default 0.0.
        reduction: "mean" (default) or "sum".
        ignore_index: target value that is left out, an int, default -100.
        output: index of the model output holding the logits [N, C], an int, default 0.
    Raises:
        IRError: reduction is not "mean" or "sum".
    """

    label_smoothing: float = 0.0
    reduction: str = "mean"
    ignore_index: int = -100
    output: int = 0

    def __post_init__(self):
        _check_reduction(self.reduction)

    def targets(self, outputs):
        """Declare the class target input.

        Args:
            outputs: the model's output values.
        Returns:
            [("target", int64, (N,))] for logits [N, C].
        Raises:
            IRError: when the chosen output is not rank 2.
        """
        t = outputs[self.output].type
        if t.rank != 2:
            raise IRError(f"CrossEntropy takes model output [N, C], got {t}")
        return [("target", torch.int64, (t.shape[0],))]

    def emit(self, e, outputs, targets):
        """Append the cross entropy with label smoothing and ``ignore_index`` as F.cross_entropy defines them.

        Args:
            e: the Editor to add nodes to.
            outputs: the model's output values.
            targets: the one class target value.
        Returns:
            the 0 dim loss value.
        Raises:
            IRError: when the shapes or dtypes do not fit (see ``cross_entropy``).
        """
        return cross_entropy(e, outputs[self.output], targets[0], self.label_smoothing, self.reduction,
                             self.ignore_index)


@dataclass
class CausalLM(Loss):
    """Next token prediction: logits ``[B, T, V]``, tokens ``[B, T]``.

    Args:
        label_smoothing: smoothing in [0, 1], a float, default 0.0.
        ignore_index: target value that is left out, an int, default -100.
        output: index of the model output holding the logits [B, T, V], an int, default 0.
    """

    label_smoothing: float = 0.0
    ignore_index: int = -100
    output: int = 0

    def targets(self, outputs):
        """Declare the token input.

        Args:
            outputs: the model's output values.
        Returns:
            [("tokens", int64, (B, T))] for logits [B, T, V].
        Raises:
            IRError: when the chosen output is not rank 3.
        """
        t = outputs[self.output].type
        if t.rank != 3:
            raise IRError(f"CausalLM takes logits [B, T, V], got {t}")
        return [("tokens", torch.int64, t.shape[:2])]

    def emit(self, e, outputs, targets):
        """Append the next token loss: position t predicts token t + 1, and the last position is ignored.

        Args:
            e: the Editor to add nodes to.
            outputs: the model's output values.
            targets: the one tokens value.
        Returns:
            the 0 dim loss value (mean over the counted positions).
        Raises:
            IRError: when the sequence length is not fixed or is shorter than 2.
        """
        logits, tokens = outputs[self.output], targets[0]
        b, t, v = logits.type.shape
        if not isinstance(t, int) or t < 2:
            raise IRError(f"CausalLM needs a fixed sequence length of at least 2, got {logits.type}")
        # Every position predicts the next token; the last one has none, so its target is
        # ignore_index (no loss, no gradient, not counted by the mean). The logits are then read
        # as [B T, V] in place: slicing off the last position copied the logits (a slice cannot be
        # reshaped as a view) and its gradient padded them back with zeros, two passes over the
        # largest tensor of the step (2026-11-28).
        nxt = e.op("slice", tokens, dim=1, start=1, end=t, step=1, name="lm_next")
        pad = e.op("full", shape=[b, 1], value=self.ignore_index, dtype=tokens.type.dtype, name="lm_last")
        nxt = e.op("cat", nxt, pad, dim=1, name="lm_next_padded")
        rows = sympy.sympify(b) * t
        pred = e.op("reshape", logits, shape=[rows, v], name="lm_pred_rows")
        nxt = e.op("reshape", nxt, shape=[rows], name="lm_next_rows")
        return cross_entropy(e, pred, nxt, self.label_smoothing, "mean", self.ignore_index)


def attach_loss(prog, loss: Loss, cast_outputs_to=None, name=None):
    """``prog`` extended with the loss's target inputs and a scalar loss as its only output.

    ``cast_outputs_to``: cast float model outputs to this dtype before the loss (mixed precision runs
    the loss in float32, as torch's autocast does for ``mse_loss`` and ``cross_entropy``).
    Returns the program and the names of the target inputs.

    Args:
        prog: the forward Program.
        loss: the Loss to append.
        cast_outputs_to: dtype the float model outputs are cast to before the loss, default None (no cast).
        name: name of the result, default "loss_" plus the program name.
    Returns:
        the pair (a Program with the target inputs added and the scalar loss as its only output, the list of target input names).
    """
    from .edit import Editor

    e = Editor(prog, name or f"loss_{prog.name}")
    e.source = f"truestar.train loss {type(loss).__name__}"
    outs = list(prog.outputs)
    if cast_outputs_to is not None:
        outs = [e.op("cast", o, dtype=cast_outputs_to, name=f"{o.name}_loss_dtype")
                if o.type.dtype.is_floating_point and o.type.dtype != cast_outputs_to else o for o in outs]
    tvals = [e.input(n, dt, shape) for n, dt, shape in loss.targets(outs)]
    e.loss_is_only_output = True      # the model outputs are not program outputs after this
    value = loss.emit(e, outs, tvals)
    if value.type.rank != 0:
        raise IRError(f"internal error: {type(loss).__name__} produced {value.type}, not a scalar")
    return e.build([value]), [v.name for v in tvals]
