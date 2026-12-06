"""Error budget profiler and certified low precision allocation (docs/ERROR_BUDGET.md).

    from truestar import errbudget
    prof = errbudget.profile(model, batches, formats=("bf16", "fp8", "fp4"))
    print(prof.text())
    plan = errbudget.allocate(prof, budget=1e-2, holdout=held_out_batches)
    with errbudget.emulate(model, plan.assign):
        ...
"""

from .formats import BITS, FORMATS, quantize, unit_roundoff
from .profile import (BudgetError, Plan, Profile, allocate, cost_of, emulate, measure, profile)

__all__ = ["BITS", "BudgetError", "FORMATS", "Plan", "Profile", "allocate", "cost_of", "emulate",
           "measure", "profile", "quantize", "unit_roundoff"]
