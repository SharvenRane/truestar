# Decision certificates (`truestar.decisions`)

Written 2026-11-30, revised after an internal review the same day. Code:
`src/truestar/decisions/` (`core.py`, `shadow.py`, `run.py`); tests `tests/test_decisions.py`,
`tests/test_decisions_review.py`; experiment `scripts/decisions_rate_1b.py`.

## The problem

A classifier's class or a greedy decoder's token is an arg max. Run in bfloat16 it can differ from
the arg max the same weights give in float64: on TinyLlama 1.1B (bfloat16, CPU, 2048 teacher forced
positions of English text) 32 decisions, 1.6%, differ. Serving stacks flip tokens like this
silently, and nothing in the output says which ones.

## How to use it in 0.3: opt in sampled audit

```python
import torch
from truestar import decisions

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Embedding(100, 32), torch.nn.Linear(32, 100)).to(torch.bfloat16).eval()
ids = torch.randint(0, 100, (4, 8))                           # a toy bfloat16 next token scorer
a = decisions.audit(model, (ids,), rate=0.05, samples=16)   # certify a random 5% of the batch entries
a.rows, a.flips, a.result.certificate                         # which rows, how many flips caught, the certificate
```

A certificate costs many plain runs (below), so per request certification is not the default:
the audit samples a share of the traffic and reports how often working precision flips decisions
against float64. The GPU cost is measured in the one locked bench pass at the end of 0.3.

## What a certificate says

```python
from truestar import decisions
res = decisions.run(model, (ids,), samples=16)   # model in its working dtype; samples >= 8
res.decisions        # recomputed rows: the float64 arg max; certified rows: see below
res.rate             # share certified without a recompute
res.certificate.save("pred.cert.json")           # weights hash, input hash, one item per decision, checksum
```

Each decision ships with its gap to the closest rival, the error that gap had to clear, and a kind:

* `probable`: the shadow test passed (below). It equals the float64 decision with probability at
  least 1 - alpha under the stochastic rounding model. It is not proved.
* `exact`: the decision was fragile, so its batch row was recomputed in float64 and the float64
  decision is returned. The float64 run is streamed (one module's float64 weights at a time) and
  guarded (`Float64Guard`): the model's own narrowing casts (an RMSNorm's `.to(torch.float32)`,
  softmax `dtype=torch.float32`, rotary `.float()`) are kept in float64, constants made in Python
  are widened, and any floating result still narrower than float64 raises `Float64Error`.
* `fragile`: neither (only with `recompute=False`).

`certify_bound` with a rigorous per score bound (for example `head_bound`, the last matmul's
rounding given its input) is a separate tool: its result is conditional on its inputs, and the 1B
run below shows why that is not a float64 certificate.

The certificate's digest is an integrity checksum (sha256, no key): it shows accidental change, not
who wrote it.

## The shadow test

Run the model S more times under `decisions.Perturb`, a dispatch mode that gives every rounded op
result (matmuls, adds, norms, activations, attention; not views, copies, gathers, max or ReLU,
which are exact) a random relative error uniform on [-u, u] of its dtype (the factor formed in
float64). For the plain decision i and each competitor k the gap `D_k = z_i - z_k` is measured in
each shadow run; their spread sigma_k (S - 1 degrees of freedom) estimates the standard deviation
of the plain gap's rounding error. The decision is certified when, for every k,

    D_k > lambda * sigma_k + u (|z_i| + |z_k|)

where the last term is the storage rounding of the two scores (a hard bound) and lambda is the two
sided Student t quantile at `alpha / (V - 1)` (Bonferroni over the vocabulary, alpha 1e-3), never
below 8. Competitors at -inf in every run (masked entries) are dropped. Nothing certifies when the
shadows equal the plain run bit for bit or no op was perturbed (scores computed outside aten
dispatch: numpy, custom or compiled code): there is no evidence then, and every row is recomputed.

Every rounding op must go through aten dispatch: a model that is only partly torch (aten layers,
then a numpy or custom kernel head) gets shadow noise in the torch part only, so the head's own
rounding is not modelled and its rows can certify without it. Run such heads through torch, or
use the audit with `recompute` on every row. Limits: it also assumes the plain run's rounding errors are distributed like the shadow runs' (zero
mean, independent of the draws). The noise model puts one rounding on each op result, while a K
term reduction rounds up to K times, so sigma can underestimate reductions; the evidence that lambda
covers it is the calibration below, on one model. Pooled draws correlate noise slightly across ops.
It does not check that kernels are correct (the first call float64 check does that), only that
rounding did not change the decision.

## The 1B experiment (11-30, Linux server CPU, 2 threads, PROVISIONAL timings)

TinyLlama v1.1 (1.1B, Llama architecture), bfloat16 weights and compute, eager attention, 8
sequences x 256 positions of the repo's docs, next token decision at every position. Truth: the
streamed, guarded float64 run. File: `reports/edge_certs/cert_tinyllama_bf16_v3.json` (commit
fc339d5a, the same code as the renamed package).

| test | certified | certified but wrong |
|---|---|---|
| shadow S=16, Bonferroni lambda 10.4 | 58.0% | 0 |
| shadow S=8, Bonferroni lambda 26.1 | 29.4% | 0 |
| shadow S=4, Bonferroni lambda 413 | 0% | 0 |
| shadow S=16, lambda 8 | 64.7% | 0 |
| shadow S=8, lambda 8 | 64.8% | 0 |
| shadow S=4, lambda 8 | 65.4% | 0 (not safe: see calibration) |
| head only rigorous bound (conditional on the hidden state) | 93.9% | **1** |

The head only bound is rigorous for the last matmul but takes the hidden state as given; its one
wrong certification shows the error that flips decisions comes from the layers before the head.
Calibration: the largest observed `(|plain gap - float64 gap| - storage term) / sigma` on the 5
closest rivals of every position was 2.07 (S=16) and 2.77 (S=8), so lambda 8 has a measured margin
of about 3x on this model. With S=4 one rival had zero shadow spread and an error above the storage
term (ratio unbounded): four shadows are not enough, and `run` refuses fewer than 8. The certified
share stops near 65% at any S: about a third of the positions have a top two gap smaller than the
rounding the model really does.

Earlier runs measured against a reference that was float32 inside the model's own casts (before
the guard): 20 flips, 61.8% / 34.2% for the Bonferroni rows. Those are superseded.

Cost (CPU, 2 threads): a shadow run is 6.3x a plain bfloat16 run (the float64 noise factor), the
float64 run 7.9x. On this CPU recomputing every row in float64 is cheaper than any shadow test; the
shadow test pays only where float64 is expensive (consumer GPUs run float64 at 1/64 of float32 or
less) or as a sampled audit. Not measured on a GPU yet.

## Bugs fixed with fail before tests

* Noise written as `y + u y r` turned every `-inf` attention mask into NaN; `y * (1 + u r)` keeps
  infinities.
* Shadows that never move a score certified any positive gap (storage term, no spread rule).
* `nn.MultiheadAttention` reads `out_proj.weight` without calling `out_proj`: the streamed float64
  run widens a module's whole subtree.
* Internal review: the float64 reference was float32 inside model casts (guard); identical shadows and
  unperturbed models certified; one sided float32 noise; -inf competitors blocked certification;
  4 shadows allowed; the input hash ignored kwarg names and elided long tensors.
