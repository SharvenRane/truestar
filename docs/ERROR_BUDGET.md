# Error budget profiler and certified low precision allocation (`truestar.errbudget`)

Written 2026-11-30. Code: `src/truestar/errbudget/` (`formats.py`,
`profile.py`); tests `tests/test_errbudget.py`; study `scripts/errbudget_study.py`. Edge research
bet 8. Builds on `truestar.decisions` (streamed float64 runs).

## What it does

```python
import torch
from truestar import errbudget

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(),
                            torch.nn.Linear(64, 10)).eval()
batches, held_out, x = [torch.randn(16, 32) for _ in range(2)], [torch.randn(16, 32)], torch.randn(4, 32)
prof = errbudget.profile(model, batches, formats=("bf16", "fp8", "fp4"))
print(prof.text())                      # flame table: error each layer adds alone, per format
plan = errbudget.allocate(prof, budget=0.05, holdout=held_out)
print(plan.text())                      # per layer format, predicted and measured error, CERTIFIED or not
with errbudget.emulate(model, plan.assign):
    y = model.double()(x.double())      # float64 emulation of the plan: model and input in float64
```

* **Units**: every Linear, Conv1d, Conv2d and Embedding.
* **Formats** (`formats.quantize`, exact emulation in float64): fp32, bf16, fp16 (one rounding);
  fp8 = OCP E4M3 with one float32 scale per tensor; fp4 = E2M1 elements in blocks of 16 with an
  E4M3 block scale and a float32 tensor scale (the two level NVFP4 layout), nearest, ties to the
  even code.
* **Running a unit in a format**: input and weight rounded to the format, exact product, output
  rounded once to the format's output dtype (bf16 for fp8 and fp4). Everything else runs in
  float64 under the float64 guard (`decisions.Float64Guard`): the model's own narrowing casts, such
  as an RMSNorm's `.to(torch.float32)`, are kept in float64 too.
* **Error**: `max |y - y64| / rms(y64)` over every output element and batch; infinite when an
  output holds a NaN or inf where float64 is finite.
* **Profile**: one float64 run per unit and format, that unit alone in the format: the error it
  adds, propagated through the rest of the model. The flame table ranks units by it.
* **Allocate**: greedy from the highest format, lowering the unit with the best cost saved per
  error added while the root sum of squares of the units' errors stays within 0.8 x budget (formats
  of equal bit cost: only the first, bf16 before fp16, is a step); then the whole plan is measured
  against float64 on the calibration and validation (`holdout`) batches, raised where it misses,
  and refined by measured lowerings. `test` batches, when given, are measured once at the end and
  never steer the search: that is the number to quote for unseen inputs. A plan is **certified**
  when its measured error is within the budget on every calibration, validation and test batch;
  `BudgetError` otherwise. The guarantee is the measurement on the batches given, not a bound over
  all inputs; per input guarantees at run time come from `truestar.decisions`.
* **Cost proxy**: MACs x bits of the format (tensor core throughput scales with 1 / bits), weight
  bits for embeddings. Real kernels for the chosen formats are the lpgemm recipes (nvfp4_fwd, fp8)
  and the precision planner (`truestar compile --precision auto`).

## Proof (tests/test_errbudget.py)

A three layer net whose middle layer reads an activation outlier channel every 16 inputs (the
classic LLM outlier). The tests assert: the profile blames that layer (over 3x the fp4 error of the
others); uniform fp4 misses a budget of 1.0 on held out batches while the allocated plan meets it
with the outlier layer kept in bf16 or fp8 and the two others in fp4, cheaper than all bf16 by the
cost proxy; an fp16 overflow that turns into NaN through a LayerNorm is an infinite error, never a
certified plan.

## Real model (SmolLM2 135M, 210 Linear units, Linux server CPU, 11-30)

Splits of 32 token sequences of the repo docs: calibration 2, validation 6, test 4. Data:
`docs/data/errbudget/errbudget_smollm135_v2.log` and `.json` (v1, 2 validation sequences and no
margin: `docs/data/errbudget/errbudget_smollm135_v1.log`).

| plan | test error | top 1 agreement with float64 (test) | cost proxy vs all bf16 |
|---|---|---|---|
| all bf16 | 1.47e-1 | 97.7% | 1.00x |
| all fp8 | 1.28 | 79.7% | 2.00x |
| all fp4 | 3.74 | 50.8% | 3.56x |
| budget 0.2, certified: 136 bf16, 70 fp8, 5 fp4 | 1.79e-1 | 89.8% | 1.24x |

Budget 0.5 is refused too: its plan measured 0.34 on calibration and validation but 0.504 on the
test split, just over. Budgets 0.05 and 0.1 are refused (all bf16 already measures 6.8e-2 on calibration and 2.5e-1 on
validation). Without the margin (v1), plans that met 0.1 and 0.2 on validation missed them on the
test split by about 1.4x and were refused; with the margin the 0.2 plan holds on the test split.
