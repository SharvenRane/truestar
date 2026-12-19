# How Truestar measures speed (the one benchmark spec)

Every speed or memory number Truestar quotes (README, CHANGELOG, docs, release notes, posts) comes
from a run that follows this page, and its raw rows are published under
[results/bench/](../results/bench/). A number that does not is labelled **PROVISIONAL** with its date
and commit, or it is not quoted. The spec is code as well as text: `scripts/benchspec.py` records the
environment and judges each result file, and `tests/test_benchspec.py` fails when a gate script
loses a required baseline or stops recording its environment.

Spec version 1 (2026-11-30). It answers the fair rerun list of the pre launch review
(ADVERSARIAL_REVIEW 1.9) point by point.

## 1. The machine

* **Idle GPU.** Nothing else computes on the GPU during a timed region: the reference PC runs gate
  benchmarks only through the GPU lock (one exclusive holder, tests and other benchmarks wait).
  Each row records the GPU's utilization and any other Python process on it when it starts and when
  it ends (`env_start`, `env`); a start sample over 5% busy makes the file PROVISIONAL (the end of a
  row is busy with the row itself). No setting turns this check off.
* **The gate refuses a busy or shared GPU.** Every row of a pass starts through
  `scripts/bench_run.py --result OUT.json -- <script> ...`. Before the script, and again at the start
  of every `truestar_bench_stop.Row` inside it (and of every case of a script that times rows without
  `Row`: `benchspec.gate_case`), the GPU must be at most 5% busy with no other process
  holding it (nvidia-smi: a compute context, any Python process, or memory in use; the bench's own
  processes excluded; desktop window processes are counted, not named). It waits up to
  `TRUESTAR_BENCH_SETTLE_S` (20 s) for that, then refuses: a message naming the cause, exit status 69,
  and no result file (what the script had written in that run is removed). A refusal in a case child
  process refuses the whole run too (exit status 69, the refusal message, or a row recording
  "exit code 69"). A file without the preflight record is PROVISIONAL, and so is a file from a
  script that times rows without `Row` and has no per case preflight.
* **The end of the run is checked.** After the script the harness waits up to
  `TRUESTAR_BENCH_END_SETTLE_S` (10 s) for the bench's own load to drain, then records whether the GPU
  is idle and unshared (`end_check`) and samples the end environment (`env_end`). A busy end sample
  or another process at the end makes the file PROVISIONAL.
* **Only this run's rows.** The harness moves a result file left by an earlier run aside
  (`NAME.prev-<time>-<nonce>.json`) before the script starts, and gives the run a nonce recorded in
  every environment record. It stamps the file only when the script wrote it during this run (or
  printed its rows); a script that writes nothing leaves no result file. A stamp without this run's
  nonce, or rows carrying another run's nonce, is PROVISIONAL.
* **Locked clock.** The reference RTX 5070 Ti runs with `nvidia-smi -lgc 2400,2400` and then reads
  2392 MHz. Windows cannot read the lock back, so the bench environment declares it
  (`TRUESTAR_BENCH_CLOCK_LOCK_MHZ=2400`); on a GPU listed in `benchspec.REFERENCE_LOCK_MHZ` the
  declared value must be that GPU's lock, and every sampled SM clock must be within 15 MHz of its
  locked reading (an unlocked boost near the lock is not a lock); otherwise PROVISIONAL. SM and memory
  clock, power, temperature and the Chicago time are in every record.
* **The reference PC is the bench's alone, at any hour.** A row on the reference PC is valid when its
  preflight records show all of: the GPU lock held exclusively (no shared test slot, no open phase), PC free
  mode off (`tools/pc_free_mode.json`: the owner released the PC), the idle and no other process check
  passed, and the declared clock lock confirmed by the sampled SM clock. Missing any one of them makes
  the row PROVISIONAL with that reason. The clock hour is not a rule: a full pass takes 10 to 14 h.
  The night (23:00 to 08:00 America/Chicago) stays the default schedule for starting a pass.
* **One commit.** All rows of a result come from one committed tree (`git_commit`, `git_dirty`
  false). The bench pass freezes its head: nothing merges into it while it runs.
* **Versions.** torch, Triton, CUDA runtime, cuDNN, driver, GPU, SM count and compute capability are
  recorded. Quoted numbers name the torch version; a result older than the newest supported torch
  says so next to the number.
* Other machines (a laptop, Kaggle T4, cloud L4) give second data points, labelled with the
  machine; they never replace a reference row.

## 2. Precision, pinned and printed

Both sides run the same math: the same shapes, weights, inputs and dtype. TF32 is off in float32
rows on every side (`torch.backends.cuda.matmul` and `torch.backends.cudnn` TF32 flags off, float32
matmul precision `highest`), unless the row is a TF32 row, where it is on everywhere: the cuBLAS or
cuDNN baseline runs under the same TF32 setting as the Truestar side.

* The harness pins TF32 off once, in the script's process, before its first line. A row never changes
  the flags afterwards: a script that runs TF32 rows turns TF32 on for them itself and declares them
  (`Row(tf32=True)`, or a row field `precision`/`mode` = `tf32`). A child process the script starts
  is pinned at its first gate entry only while it is still on torch's defaults (cuDNN TF32 on).
* Every `Row` records the TF32 state its rounds ran under, per side (`precision.sides`, read from
  torch's flags after each round), with each side's own precision argument (`own_precision`, e.g.
  Lumen `tf32`) and `tf32_matches` against the declaration. Cases timed without `Row` record the
  flags at their preflight and after their timing (`precision_state`).
* TF32 is judged from the flag VALUES torch reports (`matmul.allow_tf32`, `float32_matmul_precision`
  high or medium, `matmul.fp32_precision` / `cudnn.conv.fp32_precision` = `tf32`, `cudnn.allow_tf32`),
  never by searching for the string. A row's own label excuses only that row's records; a file level
  record (the harness environment) with TF32 on needs every row labelled. TF32 on in an unlabelled row,
  a TF32 row whose torch records show TF32 off, a `Row` whose record does not match its declaration,
  or an unreadable flag record makes the file PROVISIONAL.

The flags each process actually ran with are in its record (`flags`: TF32 for matmul and cuDNN, cuDNN benchmark and
deterministic, reduced precision reductions, deterministic algorithms). Note that
`torch.backends.cudnn.allow_tf32` is True by default: a float32 convolution row that does not set it
is a TF32 row.

## 3. Baselines at their best

Each workload kind has required baselines (`benchspec.REQUIRED`); a gate script either runs each one
or states why not (`benchspec.GATE`). A file from a script with any such gap is PROVISIONAL, with the
missing baselines named next to its verdict, so a WIN is never quoted against a baseline that was not
at its best. A file from a script that is not in `benchspec.GATE` (a study) is PROVISIONAL too.

| kind | required baselines |
|---|---|
| train | eager (fused optimizers, `cudnn.benchmark=True`), eager with the whole step in a CUDA graph, `torch.compile` default, `torch.compile` max-autotune |
| infer | eager, eager in a CUDA graph, `torch.compile` max-autotune |
| attention | PyTorch SDPA with torch's default dispatch choice (not timed; nothing forced; the row records which backend torch picked), the deterministic baselines (the gate judges attention against them), FlexAttention with autotuned kernel options. Optional, run where the GPU and install allow: SDPA with each backend forced and named (`sdpa_kernel`) and FlashAttention 2; where they cannot run (an ImportError, or torch's "No available kernel") the row records "not available on this GPU" and stays judgeable; any other failure is an error and the row is PROVISIONAL. FlashAttention 2 has no kernel on the reference RTX 5070 Ti (sm_120), so no row claims anything against FlashAttention 2 there |
| decode | eager in a CUDA graph, `torch.compile` max-autotune and reduce-overhead (vLLM and SGLang on Linux where they run) |
| gemm | cuBLAS (`F.linear`, `torch.mm`; cuBLASLt epilogue for a fused bias and activation), `torch.compile` max-autotune |
| conv backward | cuDNN |
| launch | eager, `torch.compile` reduce-overhead |
| moe | Hugging Face eager, `grouped_mm`, `torch.compile` max-autotune |
| compile time | `torch.compile` default and max-autotune cold, and with its warm caches |
| cpu | eager, `torch.compile` where a C compiler exists |
| data | `torch.utils.data.DataLoader` |
| same bits | the deterministic mode (`deterministic=True`, what the same bits mode builds on), eager (scripts/xvendor_programs.py) |
| data parallel training | PyTorch `DistributedDataParallel` (default gradient buckets) and FSDP2 (`fully_shard`) at the same world size, model, data and global batch, one process per GPU on NCCL (scripts/bench_dist_scaling.py) |
| memory (A2) | per row kind: eager under `torch.no_grad()` for inference, plain eager for a gradient program, plain eager (the optimizer updating in place) and eager with the optimizer step fused into backward (`register_post_accumulate_grad_hook`) for a training step, eager with `torch.utils.checkpoint` per layer for recompute (scripts/bench_memory.py, see "Memory" below) |

Every kind: a row with fewer than 5 raw rounds (`benchspec.MIN_ROUNDS`) is PROVISIONAL.

Data loaders (A8, `scripts/bench_v2_a8.py`): every way of feeding the batch that one framework is timed
with, the other two are timed with too, each built the same way and run in its own cell, and the row takes
each framework's best side. All sides of a row deliver the same bits, proved batch for batch by
`scripts/bench_a8_bitset.py`.

* JPEG rows: one decode function for every framework (Pillow, the JPEG decoder named, no colour
  conversion for an image that already is RGB). Each framework has a float side (the worker decodes and
  scales to float32) and a uint8 side (the worker ships the decoded uint8 image, the GPU scales it by
  float32(1/255)).
* ts `image` rows: each framework has a per sample side (the map style dataset scales every sample) and a
  whole batch side (the batch's uint8 images are gathered and scaled in one multiply): torch through the
  dataset's `__getitems__`, Truestar through `ArraySource` with the `ScaleToFloat32` transform, JAX
  through its numpy pipeline filling the batch with one multiply.

Truestar runs as a user gets it: the first call float64 check on (`TRUESTAR_VERIFY` unset), tuning at
its default. A file measured with `TRUESTAR_VERIFY` set to anything but `first` is PROVISIONAL. Its
first call cost (compile and check) is reported apart from steady state time.

## 4. Timing

* **One statistic.** Rows are interleaved rounds (every side once per round, shuffled), with the
  adaptive stopping rule of `scripts/truestar_bench_stop.py`: at least 6 rounds, stop only when
  every Truestar side against every baseline is decisive at the gate's lines, else run to the fixed
  maximum. The quoted ratio is the median of all baseline samples over the median of all Truestar
  samples; the file keeps every raw sample, the rounds used and both intervals. A quoted number (not
  only a verdict) is run with `rel_precision` 0.03.
* **One warm process per side.** The float64 first call check is paid once per process, not per
  round.
* **Verdicts.** WIN at 1.15x the best baseline or more, TIE from 0.95x to 1.15x, LOSS under 0.95x.
* **Cache state.** Memory bound rows (decode, matrix vector, small M linear) run cold: enough
  distinct weight buffers to exceed the L2 cache, or an L2 flush between calls. A row says which
  (`l2`: cold, flushed or warm). Report achieved GB/s or TFLOPS and the percentage of the GPU's
  published peak; a number above about 90% of peak is checked with a profiler before it is quoted.
* **Realistic shapes.** Attention at batch x heads of at least 32 for every sequence length; Llama
  class linear shapes at decode (M 1 to 64) and prefill (M 2048 and up).
* **Smoke first.** One case with full output on the frozen tree before a long locked run.

### Memory

scripts/bench_memory.py is the A2 gate script. Its statistic is peak memory, not time:

* **Sample.** Peak MiB of one call above what was allocated before it
  (`torch.cuda.reset_peak_memory_stats`, then `torch.cuda.max_memory_allocated`), every side once per
  round in a shuffled order, at least 5 rounds (`--rounds`, `benchspec.MIN_ROUNDS`). Every round's
  value is kept in the row's `raw`.
* **Baselines by row kind** (`benchspec.MEMORY_ROW_KINDS`): inference rows (`infer`) against eager
  under `torch.no_grad()`; gradient programs (`train`) against plain eager; a training step with its
  optimizer (`train_step`) against plain eager with `torch.optim.SGD` and against eager with the
  optimizer step fused into backward (one optimizer per parameter, stepped from its
  `register_post_accumulate_grad_hook`, which frees each gradient once its parameter is updated; its
  parameters after two steps must be bitwise equal to plain eager's); recompute rows against eager
  with `torch.utils.checkpoint` per layer. A row that lacks the baseline of its kind is PROVISIONAL. When
  a row measures more baselines (the language model rows carry both eager and checkpointed eager),
  every one of them counts.
* **Ratio.** Per row: the lowest baseline median peak over the lowest Truestar median peak (above 1:
  Truestar needs less memory). WIN at 1.15 or more, TIE from 0.95 to 1.15, LOSS under 0.95, the
  speed lines (`benchspec.memory_ratings`).
* **Time cost.** A recompute row also times every side per round (`ms_raw`) and reports the Truestar
  side's time per step over each baseline's next to the memory ratio.
* **Every row.** The file holds every row of `benchspec.MEMORY_EXPECTED_ROWS` (17: 12 plan, 1
  donate, 4 recompute), or it is PROVISIONAL: a run of one part (`--part plan`) is never quoted.
* **Refusals.** A budget the planner cannot meet (TS420) is a row with a `refused` record and no
  Truestar side. It counts as run, is scored LOSS and is never dropped. Any other failure is an arm
  error, and the file is PROVISIONAL.
* **Invalid peaks.** A Truestar peak of 0 MiB is a broken measurement (an automatic CUDA graph holds
  the call's memory in its pool), never a WIN: the file is PROVISIONAL and the row is unrated.
* **Budgets.** A recompute row records its budget (`budget_peak_mib`). When its largest measured
  Truestar peak is over the budget, the row is LOSS whatever its ratio (the plan fit, the run did
  not). A recompute row without `budget_peak_mib` is PROVISIONAL.
* **Lowest peak.** Checkpointing every layer is PyTorch's way to the least memory whatever the
  budget, so the language model rows also measure Truestar's: `truestar_recompute_min`, the step
  compiled with `memory_budget="min"` (the recompute pass run to its lowest peak, gradients checked
  bitwise). It is in the train row, and in a budget row when its largest sample is under that
  row's budget; a refused budget keeps no Truestar side. Its time per step is in `ms_raw` like every
  side's.
* **Verdicts in the output.** `benchspec.py --check` prints each A2 row's verdict and ratio after the
  file's QUOTABLE or PROVISIONAL line, and `--publish` writes them into `INDEX.json` (the file's
  `memory` record) and a table per A2 file in `INDEX.md`, refusals as LOSS rows.
* **Bits.** A recompute or donation row whose gradients are not bitwise equal to the plain program's
  makes the file PROVISIONAL.

## 5. Publishing

The bench pass writes one JSON file per script, through `scripts/bench_run.py --result`: always one
JSON object (a script's list, JSON lines or printed JSON rows go under `rows`), with `benchspec`
(the script process's environment before and after, its pinned flags, the preflight, the end check,
the run nonce, the exit status) and a compact `gate_env` in every row (declared clock lock, torch,
Triton, CUDA runtime, driver, the harness start TF32 flags, the run nonce). The script runs in a child
process that pins TF32 off once before its first line; each row's own TF32 record is in the row.
`Row` records also carry the full environment in each row. A JSON lines file or a bare list is
PROVISIONAL ("not one JSON object"), as is a file missing torch, Triton or driver versions. A row
timed against SGLang records which SGLang it was (SGLang 1.0 changed the per request seed behaviour):
the environment carries `sglang` whenever the measuring process loaded it, a row may carry
`sglang_version` itself, and a file with an SGLang side and neither record is PROVISIONAL. Then

```
PYTHONPATH=src python scripts/benchspec.py --check out/*.json
PYTHONPATH=src python scripts/benchspec.py --publish <date>_<commit> out/*.json
```

copies the raw files into `results/bench/<date>_<commit>/` with `INDEX.md` and `INDEX.json`: per
file the script, QUOTABLE or PROVISIONAL with the reasons, and the baselines it did not run. Only
QUOTABLE rows are quoted without a label.

A file measured at another commit than the pass (a rerun after a fix that changes nothing but what the
file measures) is never mixed into the pass's INDEX: it is published in a folder of its own inside the
pass folder, `--publish <date>_<commit>/<name>_<its commit>`, with its own INDEX, and the README and
CHANGELOG name both commits. The 0.4 pass is the example: its A1 file ran on a stale prebuilt kernel
library at 88005e21, and A1 was run again at 39bd9b29 (88005e21 with only the library rebuilt), in
`results/bench/2026-12-08_88005e21/aotlib_39bd9b29/`; the 0.4 score counts that file for A1. A third
A1 run, from the installed 0.4.0 wheel at 0dbf2d33, is in `results/bench/2026-12-08_88005e21/wheel_0dbf2d33/` (the same 8 verdicts);
the README quotes it.

A group (S1 to S8, A1, A2, A8) is QUOTABLE in a pass when every one of its files is. The quotable gate
(`scripts/quotable_gate.py`, workflow `quotable-gate.yml`, nightly and on demand) fails when a group
that was QUOTABLE in the last recorded pass under `results/bench/` is PROVISIONAL or missing in the
pass it checks:

```
PYTHONPATH=src python scripts/quotable_gate.py check out/                                 # a fresh pass
PYTHONPATH=src python scripts/quotable_gate.py check latest --revalidate --baseline self  # rule drift
PYTHONPATH=src python scripts/quotable_gate.py replay --out out/ [--only S4,A2]           # rerun, then check
```

`replay` reruns the newest recorded pass's files with the arguments they recorded, each through
`scripts/bench_run.py --result`; on a machine without an NVIDIA GPU the GPU files are skipped and listed
in `SKIPPED.json`, and `check` gates only the groups that ran. The hosted nightly job only rates the
recorded files (no GPU); the rerun job runs on a self hosted runner labelled `gpu`, on demand or nightly
when the repository variable `TRUESTAR_GPU_GATE` is `1`.

## 6. Rerunning it yourself

On a machine with an NVIDIA GPU and Linux or Windows:

```
pip install "truestar[cpu-kernels]"            # plus the torch build for your CUDA
git clone https://github.com/SharvenRane/truestar && cd truestar
nvidia-smi -lgc <clock>,<clock>                 # optional, needs admin; then export TRUESTAR_BENCH_CLOCK_LOCK_MHZ=<clock>
PYTHONPATH=src python scripts/bench_lumen_gemm.py --precision fp32 --json gemm.json
PYTHONPATH=src python scripts/benchspec.py --check gemm.json
```

Ratios on another GPU will differ from ours; the environment record says what you measured on. An
outside rerun of the gate rows is planned before any speed claim is posted publicly.

## Limits

* The clock lock is declared by the operator and confirmed by samples taken at the start and end of
  each row, not sampled through the timed region.
* As of 2026-11-30 every wrapper script and every script with a baseline gap gives PROVISIONAL files:
  closing those gaps is what makes their rows quotable. Since 2026-12-01 no gate script has a gap
  (tests/test_benchspec.py checks it); wrapper scripts still need their sidecar from `bench_run.py`.
* `benchspec.GATE` covers the scripts of the gate's bench pass. Other `bench_*.py` scripts in
  `scripts/` are studies; their numbers are quoted only as PROVISIONAL until they are added there.
* The sides that closed the gaps of 2026-11-30: `flex` in `bench_attention_fwdbwd.py` (FlexAttention
  under torch.compile max-autotune, block mask built outside the timer), `compile_ro` in
  `bench_decode_gap.py` (torch.compile reduce-overhead, with the CUDA graphs inductor skipped
  recorded), `eager_graph` in `bench_train.py` (the eager step captured whole in one CUDA graph,
  fused optimizer, capturable AdamW), torch.compile cold and warm in `bench_compile_cold.py`
  (`--torch-modes`, `--warm`: empty inductor and Triton caches per arm, then a second process on
  them), and `bench_cpu.py --require-compile`, which runs on the Linux box because inductor's CPU
  backend needs a C++ compiler and the reference PC has none. CPU rows from that box are other
  hardware than the GPU rows; they compare Truestar's CPU executor with eager and torch.compile on
  the same box only.
