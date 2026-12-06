"""Exact decision certificates (docs/DECISIONS.md).

    from truestar import decisions
    res = decisions.run(model, (x,), samples=16)      # model in its working dtype (bfloat16, float32)
    res.decisions          # recomputed rows: the float64 arg max; certified rows: equal to it with
                           # probability >= 1 - alpha under the stochastic rounding model
    res.rate               # share certified without a float64 recompute
    res.certificate.save("pred.cert.json")

Opt in sampled audit mode (the intended 0.3 use): ``decisions.audit(model, (x,), rate=0.05)`` certifies
a random 5% of the batch entries. Every arg max decision (a class, a greedy token) ships with its gap to the closest rival and the
error that gap had to clear. Decisions whose gap is too small are recomputed in float64. A
certified decision is probable, not proved: see docs/DECISIONS.md for the model and its limits.
"""

from .core import (Certificate, Decisions, Item, certify_bound, certify_shadow, head_bound,
                   shadow_lambda, state_sha, tensor_sha)
from .run import AuditSample, CertifiedPrediction, audit, run, scores_of
from .shadow import (EXACT_OPS, Float64Error, Float64Guard, Perturb, float64_run, narrowing_allowed,
                     streamed_float64)

__all__ = ["AuditSample", "audit", "Certificate", "CertifiedPrediction", "Decisions", "EXACT_OPS", "Item", "Float64Error", "Float64Guard", "Perturb", "narrowing_allowed",
           "certify_bound", "certify_shadow", "float64_run", "head_bound", "run", "scores_of",
           "shadow_lambda", "state_sha", "streamed_float64", "tensor_sha"]
