"""Classification metrics beyond accuracy (2026-11-25): top k accuracy, precision, recall, F1
(binary and macro), binary AUROC. Each is ``nn.inline``: eager through PyTorch, or compiled inside a
native function from the same source, so an evaluation step is one program. Values follow
scikit-learn's definitions (tests/test_nn_metrics.py checks them against it in float64), with a
class that has no predicted or no true rows scoring 0 (scikit-learn's ``zero_division=0``).

``logits`` [N, C] (or scores [N] for the binary ones), ``targets`` int64 [N]. Results are float
scalars in ``dtype`` of the scores.
"""

from __future__ import annotations

from ..frontend import ops
from .core import inline


@inline
def top_k_accuracy(logits, targets, k=5):
    """Fraction of rows whose target is among the ``k`` largest logits."""
    _, idx = ops.topk(logits, k, dim=-1)
    hit = ops.any(idx == targets.unsqueeze(-1), dim=-1)
    return ops.mean(ops.cast(hit, logits.dtype))


@inline
def _counts(pred, targets, num_classes, dtype):
    """Per class true positives, false positives and false negatives (float [C] each)."""
    cls = ops.reshape(ops.arange(num_classes), [1, num_classes])
    P = ops.cast(pred.unsqueeze(-1) == cls, dtype)
    T = ops.cast(targets.unsqueeze(-1) == cls, dtype)
    tp = ops.sum(P * T, dim=0)
    fp = ops.sum(P * (1.0 - T), dim=0)
    fn = ops.sum((1.0 - P) * T, dim=0)
    return tp, fp, fn


@inline
def _safe_div(a, b):
    zero = b == 0.0
    return ops.where(zero, 0.0, a / ops.where(zero, 1.0, b))


@inline
def precision_recall_f1(logits, targets, average="macro"):
    """(precision, recall, F1) of the argmax prediction. ``average="macro"``: the unweighted mean over
    the C classes; ``"binary"``: of class 1 only (C = 2)."""
    C = logits.shape[-1]
    tp, fp, fn = _counts(ops.argmax(logits, dim=-1), targets, C, logits.dtype)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
    if average == "binary":
        return prec[1], rec[1], f1[1]
    return ops.mean(prec), ops.mean(rec), ops.mean(f1)


@inline
def f1_score(logits, targets, average="macro"):
    """F1 of the argmax prediction (see precision_recall_f1)."""
    _, _, f1 = precision_recall_f1(logits, targets, average)
    return f1


@inline
def auroc(scores, targets):
    """Area under the ROC curve of binary ``targets`` (0 or 1) ranked by ``scores`` [N]: the fraction
    of (positive, negative) pairs ordered correctly, a tie counting one half (the Mann Whitney form,
    equal to scikit-learn's roc_auc_score). Builds the [N, N] pair table: for evaluation sets up to
    a few thousand rows per call. Targets of one class only (no pair) give NaN, eager and compiled;
    scikit-learn raises ValueError there instead.

    Args:
        scores: float tensor [N], higher means more likely class 1.
        targets: int64 tensor [N] of 0 and 1.
    Returns:
        A float scalar in [0, 1] of the dtype of ``scores``: 1.0 when every positive outranks every negative,
        0.5 for a random ranking, NaN when ``targets`` holds one class only.
    Example:
        import torch
        from truestar import nn

        scores = torch.tensor([0.1, 0.4, 0.35, 0.8], dtype=torch.float64)
        targets = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
        assert abs(float(nn.auroc(scores, targets)) - 0.75) < 1e-12

        tied = torch.tensor([0.5, 0.5], dtype=torch.float64)
        assert float(nn.auroc(tied, torch.tensor([0, 1], dtype=torch.int64))) == 0.5
        assert torch.isnan(nn.auroc(scores, torch.zeros(4, dtype=torch.int64)))   # one class: no pair
    """
    pos = ops.cast(targets == 1, scores.dtype)
    neg = 1.0 - pos
    si = scores.unsqueeze(-1)
    sj = scores.unsqueeze(0)
    win = ops.cast(si > sj, scores.dtype) + 0.5 * ops.cast(si == sj, scores.dtype)
    pair = pos.unsqueeze(-1) * neg.unsqueeze(0)
    return ops.sum(win * pair) / (ops.sum(pos) * ops.sum(neg))
