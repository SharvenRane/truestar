# Experiment tracking

Written 2026-11-30.

`truestar.fit` takes `callbacks=[...]`. `truestar.track` has three ready sinks and a base class.
Code: `src/truestar/track.py`, tests: `tests/test_track.py`.

```python
import truestar
from truestar import track

state, history = truestar.fit(step, step.init(params), batches, callbacks=[
    track.JsonlSink("run.jsonl"),                                         # no package needed
    track.MLflowSink(experiment="truestar", tracking_uri="sqlite:///mlflow.db"),  # pip install mlflow
    track.WandbSink(project="truestar", mode="offline"),                   # pip install wandb
])
```

## What is logged

| when | JsonlSink | MLflowSink | WandbSink |
|---|---|---|---|
| start | a `begin` line with the environment | `log_params` of the environment | `wandb.init(config=environment)` |
| every step (`every=N` thins it) | `step`, `loss`, `grad_norm`, `lr`, `skipped`, `step_seconds` | `log_metrics(..., step=)` | `run.log(..., step=)` |
| every step, compiled executors | `truestar/verified`, `truestar/max_error` | the same as metrics | the same |
| a checkpoint `fit` wrote | a `checkpoint` line | `log_artifact` with `log_checkpoints=True` | a `model` artifact with `log_checkpoints=True` |
| end | an `end` line with the error, if any | tag `truestar.verified`, `end_run(FINISHED or FAILED)` | the verdict in the run summary, `finish(exit_code)` |

The environment is the Truestar, torch and Python versions, the platform, the executor, the GPU
name for a CUDA executor, and the rank and world. `truestar/verified` is the outcome of the step
program's float64 check on its first call, and `truestar/max_error` its largest error against the
float64 reference: the one number in these dashboards that no other framework can log.
`StepResult.step` counts from 0, as `fit(log_every=)` prints it.

## Writing a callback

Any object with some of `begin(run)`, `after_step(run, result)`, `after_save(run, path)` and
`end(run)` works; `track.Callback` gives empty versions of all four. `run` is a `track.FitRun`:
`step`, `state` (current), `history`, `rank`, `world`, `config`, `error`, and `verification()`.
`end` runs also when a step raises, with `run.error` set, and then the exception propagates.
`after_save` gets a checkpoint once it is on disk: with `async_checkpoint=True` only the final one.

## Rank 0

Every callback runs on rank 0 only, so N processes of a data parallel run do not write N copies of
every metric. The rank comes from `TRUESTAR_RANK` and `TRUESTAR_WORLD`, then `RANK` and
`WORLD_SIZE`, then an initialized `torch.distributed`; with none of them it is rank 0 of 1. A
callback that must run everywhere (per rank memory, for example) sets `every_rank = True`.

## Not a plugin

These sinks send numbers out of a Truestar run. Truestar stays the training loop; nothing here
registers Truestar inside Lightning, Ray or another trainer.

## DLPack

Arrays move in and out without a copy through DLPack, checked before the memory is shared
(dtype, layout, device, read only, stream): `truestar.native` and `@truestar.native` functions
take NumPy, CuPy or JAX arrays directly, and their torch outputs go back with the other library's
own `from_dlpack` (`tests/test_dlpack.py::test_native_function_takes_numpy_inputs` checks both
pointers). Details: [INTEROP.md](INTEROP.md).

## Measured

`tests/test_track.py`: the hook order, rank 0 filtering, `end` after a failing step, the JSON lines
content, the float64 verdict of a compiled CPU step, the MLflow and W&B sinks against stand in
modules that record every call, TS022 when a package is missing, and the real packages (an MLflow
file store and an offline W&B run) where they are installed.

Real packages, 2026-11-30 on a 16 core Linux server (Python 3.12, torch 2.15.0+cpu, mlflow 3.18.0,
wandb 0.31.2): the W&B offline run passed; MLflow 3.18 refuses a `file:` tracking store (it is in
maintenance mode and raises unless `MLFLOW_ALLOW_FILE_STORE=true`), so the examples and the test use
a SQLite store (`sqlite:///mlflow.db`).
