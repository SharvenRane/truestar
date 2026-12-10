# Self check of an install (`truestar vouch`)

`truestar vouch` answers one question in well under a minute on a CPU: does this install compute what
this version of Truestar promises? It prints one JSON verdict on stdout and exits 0 (pass) or 1 (a step
failed). No GPU is used. For the full case list, sealed records and comparisons over time, use
[`truestar selftest`](SELFTEST.md), which this command builds on.

```
truestar vouch                     # one JSON verdict on stdout
truestar vouch -o vouch.json       # also write it to a file
truestar vouch --budget 30         # the time the check is meant to take (default 40 s)
```

## The three steps

| step | what it does | passes when |
|---|---|---|
| `native` | compiles one native function for the CPU (the selftest case `arith`: add, sub, mul, div and sqrt fused) and runs it twice | the two calls give the same bits, the first call was verified against float64, the result is within its bound, and the bits equal the hash shipped with this version |
| `model` | imports a small torch model (Linear 24 to 32, ReLU, Linear 32 to 8; every weight and input is an integer over a power of two, so they have the same bits on every machine), compiles it for the CPU in float32 and calls it | the first call was verified against float64 and the result is within 1e-5 of the float64 run of the same model (`|compiled - float64| / max(1, |float64|)`) |
| `certify` | runs the compiled model twice more through `truestar.manifest.certify` | both runs give the same bits; the step records their digest and the kernel set ID of this install |

A step that raises fails with the error's own code and its agent error contract v2 object
([ERROR_CONTRACT.md](ERROR_CONTRACT.md)) under `error`, and the steps after it still run.

## The verdict

Schema `truestar.vouch/1`. Strict JSON: a number that is not finite is `null`.

| field | meaning |
|---|---|
| `schema`, `truestar`, `device` | `truestar.vouch/1`, the installed version, `cpu` |
| `verdict` | `pass` when every step passed, else `fail` |
| `code` | `TS2440` (passed) or `TS2441` (a step failed) |
| `failed_step` | null, or the name of the earliest failed step |
| `seconds`, `budget_seconds`, `over_budget` | the time the steps took, the budget, and whether it was exceeded (a verdict past its budget is still the verdict) |
| `steps` | one object per step: `name`, `status`, `code` (TS2100 passed; TS2101, TS2102 or TS1990 for the failure it found; the raised code otherwise), `seconds`, `detail`, and what it measured (`verified`, `max_rel_err`, `sha256`, `digest`, `kernelset_id`, `error`) |
| `digest` | the certified sha256 of the model's output bits, or null |
| `environment` | `python`, `platform`, `torch`, `numba` |

## Time

Measured on 2026-12-08 at the 0.5 branch, CPU only, wall time of the whole command including Python and
torch import:

| machine | warm caches | fresh Truestar compile cache | fresh compile cache and numba cache (first run on the machine) |
|---|---|---|---|
| PC (Windows 11, Python 3.12, torch 2.11 CPU path) | 12 s | 21 s | 49 s |

The fresh compile cache column is the case the 20 to 40 s target is for: a new Truestar version or a
cleared `TRUESTAR_CACHE_DIR`. The last column also builds Truestar's shared CPU kernels with numba, which
happens once per machine and Python environment (the command says so on stderr).

## Codes

| code | meaning | exit |
|---|---|---|
| TS2440 | every step passed | 0 |
| TS2441 | a step failed; the verdict names it, with its own code | 1 |
