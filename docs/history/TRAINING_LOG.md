# Training on the IR

> History: the dated log this page held until 2026-11-28, kept as written (measurements, design notes, decisions). The current guide is [../TRAINING.md](../TRAINING.md). Numbers here are from their dates and may be superseded.

Author: Sharven Rane. First written 2026-11-24.

Training is built from the same IR programs as inference. Losses, optimizers, gradient clipping,
mixed precision and data parallel gradient averaging are all IR, and one training step is one IR
program: forward, loss, backward, all reduce, clipping, the optimizer update and loss scaling, with
no Python between ops. Code lives in `src/truestar/train/`, tests in `tests/test_train.py`.

## Use

```python
import copy
from torch.export import Dim
from truestar import ir, train as T

prog = ir.import_module(copy.deepcopy(model), (x,), dynamic_shapes=({0: Dim("B", max=64)},))
step = T.build_train_step(prog, T.CrossEntropy(label_smoothing=0.1), T.AdamW(3e-4, weight_decay=0.1),
                          params=model, clip_grad_norm=1.0)
trainer = T.Trainer(step, lr=T.WarmupCosine(3e-4, warmup_steps=100, total_steps=10_000), log_every=50)
for x, y in loader:
    trainer.train_step(x, y)
trainer.save("run.tsx")            # later: trainer.load("run.tsx")
```

`params` names the params to train, or is the module the program came from (its
`named_parameters`). The rest stay constants of the program.

## Pieces

| Module | What it holds |
|---|---|
| `losses.py` | `MSE`, `CrossEntropy(label_smoothing, reduction, ignore_index)`, `CausalLM` (logits `[B, T, V]`, position t predicts token t + 1), `attach_loss(program, loss)` |
| `optim.py` | `SGD(momentum, dampening, weight_decay, nesterov)`, `Adam`, `AdamW` (both with `amsgrad`), `Lion`, `clip_by_global_norm`, `any_nonfinite`, `update_program` (the optimizer alone as a program) |
| `step.py` | `build_train_step` (the one program per step) and `loss_and_grad` (forward, loss and backward alone) |
| `trainer.py` | `Trainer`, `WarmupCosine`, `Constant`, `first_nonfinite`, checkpoints |
| `amp.py` | `AutocastPolicy`, `autocast` (the policy as a program transformation), `LossScaler`, `emulate_precision`, `EmulatedReferenceExecutor` |
| `distributed.py` | the gradient bucket and its one `all_reduce` |
| `ops.py` | the three ops the IR lacked (`cast`, `log_softmax`, `all_reduce`) and their gradient rules |
| `edit.py` | `Editor` (append to an existing program, shape checked), `params_to_inputs`, `retype` |

### Losses

Every loss is IR. Cross entropy builds its one hot mask by comparing the targets with an `arange`,
so no gather op is needed, and uses `log_softmax`, one op computing `x - max - log(sum(exp(x - max)))`.
The forms follow PyTorch exactly, including label smoothing and `ignore_index` together: with
reduction "mean" the loss is `(1 - eps) * sum(nll) / n + eps / C * sum(smooth) / n` over the `n`
counted rows. The count is a sum over the batch inside the program, so one program serves every
batch size.

### Optimizers

An optimizer maps `(params, grads, state, lr)` to `(new params, new state)` with IR ops only. State
is explicit and carried as program inputs and outputs: `step`, `<param>.momentum_buffer`,
`<param>.exp_avg`, `<param>.exp_avg_sq`, `<param>.max_exp_avg_sq`. The learning rate is a 0 dim
input so a schedule never changes the program; every other hyperparameter is a constant inside it.
The update follows the torch.optim single tensor code line by line:

* SGD: weight decay added to the gradient; momentum buffer equal to the gradient on the first step
  (selected with `where` on the step count, so dampening behaves as in torch), then
  `momentum * buf + (1 - dampening) * g`; Nesterov uses `g + momentum * buf`.
* Adam and AdamW: `m` by lerp, `v = b2 v + (1 - b2) g^2`, bias corrections `1 - b^t`, update
  `(lr / c1) * m / (sqrt(v) / sqrt(c2) + eps)`. AdamW decays the param by `1 - lr * wd` first; Adam
  adds `wd * p` to the gradient. `b^t` is `exp(t ln b)` because the IR has no power op.
* Lion (Chen et al. 2023): `p *= 1 - lr * wd`, `p -= lr * sign(b1 m + (1 - b1) g)`,
  `m = b2 m + (1 - b2) g`. The sign is two `where` nodes.
* Clipping: `clip_grad_norm_` with norm type 2, `min(max_norm / (norm + 1e-6), 1)`.

### The step program

Layout: inputs are the model inputs, the loss targets, `lr`, every trainable param, every state
value. Outputs are `loss`, `grad_norm`, `nonfinite`, the new params and the new state in the same
order. Order of the parts inside: forward, loss, backward (the autodiff pass), then the data
parallel average, unscaling, the non finite check, clipping, the update, and with loss scaling the
skip and the scale update. The trainer prepares the program once and makes exactly one executor
call per step (a test counts them: one `prepare` and three calls for three batch sizes).

### Trainer

* **Executor seam.** Anything with `prepare(program)` (the `truestar.frontend.Executor` seam) or a
  plain `fn(program, inputs)`. Default: the float64 reference interpreter. Nothing in the package
  reaches into an executor, so the compiled executor plugs in unchanged.
* **Schedule.** `WarmupCosine(base_lr, warmup_steps, total_steps, min_lr, warmup_start_factor)`
  equals torch's `SequentialLR` of `LinearLR` and `CosineAnnealingLR` (tested to 1e-12 over 30 steps).
* **Logging.** `history` holds step, lr, loss, grad norm, skipped and scale for every step;
  `log_every=n` prints a line every n steps.
* **NaN and Inf.** The step program reports a NaN or Inf in the loss or any gradient. Without loss
  scaling the trainer then refuses the step (params and state stay as they were), reruns the same
  inputs on the reference interpreter keeping every value, and raises `NonFiniteError` naming the
  first node in program order whose result is not finite, so its operands are finite. Imported
  nodes carry the ATen op and the user's source line:

  ```
  training step 1: the loss is not finite (loss nan, grad norm nan); the step was not applied.
  First non finite value: %sqrt = sqrt(%linear) : f64[B, 4] is the first non finite value (1 NaN, 0 Inf of 12); its operands are finite
    at: aten.sqrt.default (node %sqrt), test_train.py:492 in forward: return torch.sqrt(h)
  ```

  A NaN already present in the batch is reported as that input instead.
* **Checkpoints.** A checkpoint is a `.tsx` file (docs/EXPORT.md format version 1): a program with
  no nodes whose params are the carried tensors in their declared dtypes, with the step count, the
  history, the configuration and the hash of the step program in the metadata. The format writes
  the same bytes for the same state. `load` refuses a checkpoint written by another step program
  (different model, loss, optimizer settings or policy) and says so. Resuming restores the exact
  tensors, so in float64 the continuation is bit identical to a run that never stopped (tested:
  3 plus 3 steps against 6 straight steps of the transformer with AdamW, clipping and a schedule;
  every tensor `torch.equal`, the history equal and the final checkpoint bytes equal).
  Checkpoint version 2 (2026-11-24) adds the RNG seed and the data loader position:
  `Trainer(..., seed=s)` fills the step's random key input with `rng.call_key(s, step)`, and
  `trainer.save(path, loader=loader)` / `trainer.load(path, loader=loader)` carry the loader's
  position, so a resume with shuffling and dropout is bit identical too (docs/DATA.md).

## Mixed precision

Two program transformations.

**The policy (`autocast`).** Ops in `low_ops` read float16 or bfloat16 casts of their float
operands; ops in `fp32_ops` read float32 casts; every other op runs in the dtype its operands
promote to. The default matches torch's CPU autocast as measured on torch 2.11: `linear`, `matmul`,
`conv2d` and `attention` run in half precision; `softmax`, `log_softmax`, `layer_norm`, `gelu`,
`tanh` and `relu` follow their input; the loss runs in float32 (model outputs are cast before it,
as autocast does for `mse_loss` and `cross_entropy`). Master weights stay float32 program inputs;
the cast of each weight is emitted once, like autocast's weight cache. The gradient rule of `cast`
casts the cotangent back to the operand's dtype, so master weight gradients arrive in float32.

**Dynamic loss scaling (`LossScaler`)** has `torch.amp.GradScaler`'s defaults and semantics, built
in IR: the loss is multiplied by `amp.scale` before the backward pass, gradients are multiplied by
`1 / scale` after it, a NaN or Inf in any gradient skips the step (every param and state value is
selected from its old value with `where`), the scale is halved and the growth counter reset; after
`growth_interval` finite steps the scale doubles. Default: on for float16, off for bfloat16.

**Running it on the reference interpreter (`emulate_precision`).** The interpreter computes every
float in float64 whatever the declared dtype. This pass inserts a `cast` to the declared dtype
after each op whose result is float32, float16 or bfloat16, so the run rounds and overflows where a
backend computing in those dtypes would. One refinement makes it match eager PyTorch: the nodes the
autodiff pass emits for one gradient rule (for tanh, `g * (1 - y * y)`) stand for one fused backward
kernel, which computes in float32 internally and rounds once, so only values that leave such a
group are rounded. Without that refinement about half of the float16 gradient entries differed
from torch by an ulp or more; with it, 0.4%. `EmulatedReferenceExecutor` applies the pass. A
compiled backend computes in the declared dtypes and needs neither.

### Mixed precision, compiled (2026-11-25, TS1480 to TS1482)

```python
step = T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-3, momentum=0.9), params=model,
                          amp=T.AutocastPolicy.cuda(torch.bfloat16))   # float16: a LossScaler by default
cs = CompiledTrainStep(step, "cuda", graph=True)   # compiles in bfloat16 with mixed=True
```

`compile_program(..., dtype="bfloat16" or "float16", mixed=True)` keeps every value in its
declared dtype: the policy's casts, contractions (Triton dots with float32 accumulation),
convolutions, attention and activations run in the 16 bit working precision; master weights,
gradients after their cast back, optimizer state, the loss, the loss scale and the growth tracker
are float32 islands. Without `mixed` the program's dtype is the one holding the most elements and
an autocast step either runs every value in 16 bits (master weights included) or takes a fallback
per cast. `CompiledTrainStep` turns `mixed` on for a step built with `amp`.
`AutocastPolicy.cuda(dtype)` is torch.autocast("cuda")'s lists for the IR's ops (softmax,
log_softmax, the norms including batch norm, exp, log, pow, rsqrt and sum in float32).

**Verification for the declared precision.** Kernel and region checks are unchanged (each kernel's
tolerance follows its own dtypes). A value declared in 16 bits may overflow where that dtype
overflows: the region check compares such a kernel with its reference sent through the same range.
End to end, the float64 reference is the program with a range check after every 16 bit value
(`emulate_precision(range_only=True)`: exact arithmetic that overflows where float16 overflows, so a
loss scaler skips the steps torch and the compiled step skip). Each float32 output gets its own
bar: `MIXED_FACTOR` (4) times the larger of (a) how far an independent float32 evaluation rounded to
the declared dtypes (`emulate_precision`, reference interpreter) is from float64, and (b) how far
the same evaluation moves when every 16 bit value rounds toward zero instead (one ulp of every
16 bit value: an output fed by few 16 bit values, a bias gradient, can land an ulp away in any
correct run); at least 4x the float32 kernel bar. An output still over its bar is accepted only if
the float64 reference taking this run's branch decisions matches every output within its bar and
every flipped decision is a near tie (a relu input within rounding of 0; TS1481,
`mixed_bounds[i]["near_tie"]`). An output whose bar exceeds 0.1 is ill conditioned in the declared
precision (a cancelling bias gradient behind batch norm) and listed (TS1482). Anything else is
TS1480. Before, the end to end bar of a 16 bit program was the working precision's for every
output: 0.1 for bfloat16, 0.06 for float16.

Caught (tests/test_train_amp_compiled.py, CPU kernels and CUDA): a master weight that comes back
rounded to bfloat16 or float16 after every region check passed (under the old 0.1 bar it passed),
and a missing unscale (gradients 2x with a scale of 2). Not caught by design: optimizer state
rounded to 16 bits on the first step (its error is the gradient's own 16 bit error).

Found and fixed on the way: the loss scaler's growth test compared with a float32 max constant
that a 16 bit working precision saturates to 65504, so a compiled float16 scaler never grew (now
`grown - grown == 0`); a keyed `random` draw declared float32 was made in the 16 bit working
precision; the pow gradient's computed exponent took a fallback (constant exponents now emit a
constant); a pure 16 bit cast kernel tripped the lean test (TS960) on structured inputs although
every element was exactly round to nearest even (now exempt when that holds bit for bit).

**bfloat16 weights with keyed stochastic rounding** (`weights="bfloat16_sr"`, `sr_seed`): params
are stored in bfloat16 with no float32 copy, gradients arrive in bfloat16, the optimizer state
stays float32 and the update is computed in float32; the new weight is
`amp.stochastic_round(v, key, site)`: rounded up with probability (|v| - lo) / spacing, the draw
from the keyed generator (docs/RANDOM.md) at a site per param under `sr.key =
rng.call_key(sr_seed, step)`. It is built from exact IEEE operations only (round to nearest casts,
products with at most 21 significant bits, Sterbenz differences, compares), so it is bitwise equal
between the reference interpreter and the compiled kernels and between runs, and unbiased. The
kernel that finds the next bfloat16 number rounds up on purpose (`cast(..., directed=True)`) and is
exempt from the lean test. Limits: no `param_group`, `data_parallel` or clipping yet; the random
step reads its key on the host (a sync per step, so no CUDA graph with it yet).

**Measured (2026-11-25, Modal L4, torch 2.11.0+cu130, `scripts/bench_train_amp.py`, SGD momentum
0.9, lr 1e-3, TF32 off, 4 rounds of 5 steps, median ms).** The fair benchmark sizes: MLP
1024-4096-4096-1024 batch 512 (cross entropy), TransformerEncoderLayer d512 h8 ff2048 batch
32 x 256 (MSE), two Llama style blocks d512 batch 8 x 256 (causal LM over 4096), ResNet-18 at 224
batch 8 (cross entropy, a small batch to keep the float64 check's host memory low).

| model, dtype | Truestar graph | eager AMP | torch.compile AMP (default mode) | graph / torch.compile default | first call (verified) |
|---|---|---|---|---|---|
| MLP, bfloat16 | 4.38 | 4.85 | 4.78 | 1.09x | 8.2 s |
| MLP, float16 (loss scaling) | 4.75 | 6.15 | 6.10 | 1.28x | 8.4 s |
| encoder layer, bfloat16 | 7.34 | 6.77 | 5.95 | 0.81x | 11.3 s |
| encoder layer, float16 | 7.38 | 6.90 | 6.14 | 0.83x | 12.8 s |
| Llama blocks, bfloat16 | 6.21 | 10.53 | 5.49 | 0.88x | 12.4 s |
| Llama blocks, float16 | 6.48 | 11.09 | 5.93 | 0.92x | 13.7 s |
| ResNet-18 batch 8, bfloat16 | 9.62 | 13.25 | 11.17 | 1.16x | 22.7 s |
| ResNet-18 batch 8, float16 | 10.44 | 13.76 | 12.20 | 1.17x | 23.2 s |

The torch.compile column is its default mode; a ratio above 1x is faster than that mode only.
max-autotune (the script's `autotune` side) was not part of this run, and the run's JSON was not
committed, so no row here claims a speed lead over torch.compile at its best setting.

Before this work the MLP rows were 5.72 and 7.29 ms (0.82x both) and the other models did not
finish their first call (the encoder layer's over 12 minutes). Every row: no fallback, no near tie,
every float32 output within 0.07 to 0.28 of its declared precision bar. Compile (`compile_program`)
is 0.2 to 4 s except ResNet-18: 21 s on the PC, 75 to 110 s on Modal's slower CPU.

Loss parity, 200 steps against eager torch.autocast (+ GradScaler for float16) from the same
weights on a fixed cycle of 8 batches (PC, RTX 5070 Ti): largest relative loss difference MLP
4.6e-6 / 1.0e-6 (bfloat16 / float16), encoder layer 9.5e-7 / 3.0e-7, Llama blocks 8.9e-6 / 1.4e-6,
ResNet-18 batch 4 2.3e-2 / 2.2e-3 (it fits the 8 batches from 6.9 to 3.7 and the two runs drift
apart in the steep part; loss drop 3.226 against 3.228 and 3.230 against 3.229). Bitwise run to
run: two runs of 20 graph replayed steps, losses and every carried value bit for bit, all four
models in both dtypes.

What the time went to, found with a per kernel profile (`truestar.compiler.profile`) against
torch.compile's kernels, and fixed:

* The tuner's GPU warm up launched a candidate in a 50 ms host loop without synchronizing, so it
  queued thousands of launches of the slowest kernel: 79 of the encoder layer's 114 s first call
  at batch 2. It now synchronizes each launch (first call 9 s).
* A full reduction (a mean's element count, a loss total) inlined into an elementwise reader was
  recomputed by every program of the grid: 53 ms of a 61 ms encoder layer step at batch 2. The
  tile planner refuses such a kernel over a large output, so the reduction is stored once; the
  mean gradient sums ones only over its symbolic dims (a constant factor for the rest).
* A cotangent kept the dtype of the op that produced it, so a bfloat16 value read by a float32
  residual add got a float32 cotangent and every backward matmul behind it ran as a float32
  product (3 ms each instead of 0.1), and `attention_grad`, which takes one dtype, could not be
  built at all (the encoder layer and the Llama blocks failed to build). A cotangent is now cast to
  its value's dtype, as torch's autograd casts on every edge.
* A float constant declared float32 was saturated to the 16 bit working dtype: a float16 step's
  mean count of 131072 became 65504 and doubled every gradient (refused by the end to end check,
  TS1480). It now saturates to float32 in a mixed program.
* Fusion stored every elementwise value read by two kernels. In a mixed program a value is now
  recomputed by each reader when that moves fewer bytes: the 16 bit weight gradient cast up to
  float32 is read as 16 bits by the update, the norm and the non finite check (no cast kernel),
  and a float16 step's unscaled gradient and new momentum are recomputed in the overflow skip and
  the param update (MLP float16: 2.8 to 2.1 ms of GPU time per step on the PC).
* The fusion pass rebuilt every kernel to recheck it after each split: ResNet-18's step built
  200 000 kernels (78 s). Verdicts are kept per (root, inlined values): 21 s.

Still slower than torch.compile: the encoder layer and the Llama blocks (0.81x to 0.92x). Open:
SGD's momentum and param update are two kernels (one kernel has one output, so the new momentum is
written and read again), the forward weight cast is its own kernel, and a full reduction runs in
one program (no split reduction).

Tried and not shipped: `accept_ill_conditioned=True` for the mixed AdamW first step. Measured on
CPU kernels (small MLP, bfloat16): the refused output is a zero initialized bias whose update has
the opposite sign in the compiled run (0.02646 against 0.02446, 2 lr apart) because its gradient
is a cancelling sum (exp_avg -1.5e-6 against +7.6e-7): the compiled run and the declared precision
evaluation agree on the gradient to 1e-10 elsewhere, but every independent evaluation available
(the reference interpreter in float32, with or without the 16 bit roundings, and the round toward
zero run) is within 1e-5 of float64 there, so a 4x allowance as in float32 accepts nothing
(0.0227 against 4 x 3.9e-7). The encoder layer in float16 fails the same way on the key part of
`in_proj_bias`, whose gradient is exactly zero in exact arithmetic (0.98 against 4 x 0.018).
Accepting these needs a measure of how far a correct run's sign of a cancelling sum can go, which
none of the evaluations gives; the check stays strict and the option has no effect in mixed mode.

## What is verified (2026-11-24, torch 2.11, CPU)

`tests/test_train.py`, 46 tests, about 70 s.

**Optimizers against torch.optim, float64, 20 steps, loss and every parameter after every step.**
Worst relative error (to the largest entry of each tensor) over all steps:

| Model (loss) | SGD momentum + dampening + decay | SGD Nesterov + decay | AdamW | Lion |
|---|---|---|---|---|
| MLP, tanh and gelu (MSE) | 6.6e-16 | 1.0e-15 | 2.3e-16 | 1.6e-16 |
| CNN, conv, max pool, gelu (cross entropy, label smoothing 0.1) | 9.7e-16 | 6.9e-16 | 4.5e-16 | 4.2e-16 |
| TransformerEncoderLayer plus a vocabulary head (causal LM loss) | 8.7e-16 | 9.3e-16 | 5.4e-15 | 3.6e-16 |

Also Adam with L2 decay, amsgrad and clipping at 0.5 on the CNN (4.2e-16), plain SGD with clipping
at 0.1 on the MLP (3.0e-16), and the standalone AdamW update program against `torch.optim.AdamW`
for 5 steps (below 1e-14). Every model is imported with `torch.export` and trained with one
program across batch sizes. The bar is 1e-10. Lion is not in torch.optim; the reference is the
paper's algorithm written in plain torch in the test.

One justified exclusion: the key part of the attention input projection bias (`in_proj_bias[16:32]`)
has a gradient that is exactly zero in exact arithmetic, because adding `q . b_k` to every score of
a row does not change a softmax. Both sides compute rounding noise there (1e-18 against 1e-2 for
the query bias, asserted in `test_key_bias_gradient_is_zero`), and Lion, which uses only the sign,
moves those 16 entries by plus or minus lr depending on the noise. They are left out of the
transformer comparison for every optimizer; with them, Lion differs by 2.0 and AdamW by 2.6e-10 (the
bias starts at zero, so its scale is tiny).

**Losses against torch.nn.functional, float64.** Cross entropy with label smoothing 0, 0.1 and 0.5,
reductions mean and sum, an ignored row, two batch sizes from one program; MSE; the causal LM loss
with label smoothing and a padding token; values and input gradients all below 1e-14. Logits of
1e4 give finite results equal to torch (the stable form). The gradient rule of `log_softmax` passes
the fourth order finite difference check of docs/AUTODIFF.md at the same 1e-8 bar.

**Mixed precision against `torch.autocast("cpu")` with `torch.amp.GradScaler`.** A float32 MLP
(linear, relu, linear, tanh, linear), batch 32, MSE, run with `EmulatedReferenceExecutor`.

| Check | float16 | bfloat16 |
|---|---|---|
| loss, same weights and batch, 10 points along a training run | 2.4e-7 | 9.8e-8 |
| (plain float32 against autocast, for scale) | 9.2e-6 | 3.8e-5 |
| scaled master weight gradient entries bit identical to torch | 99.6% | 100% |
| worst gradient error, relative to the tensor's largest entry | 4.2e-4 | 2.2e-4 |
| one step from torch's exact state, same gradients: new params (SGD, AdamW) | 1.0e-7, 1.2e-7 | 1.1e-7, 1.2e-7 |
| skip decision, scale and growth counter, 20 steps from torch's state | identical | (no scaler) |
| free run of 20 steps: skip pattern and scale sequence | identical | (no scaler) |
| free run of 20 steps with AdamW: worst param error | 6.4e-5 | 1.7e-5 |

Plain float32 gradients share no entry with autocast's, so the bit identity check separates a right
policy from a wrong one, which a tolerance at float16 precision cannot. The gradient entries that
differ do so where torch's half precision matmul accumulates in float32 in its own order and the
reference accumulates exactly: a sum near a rounding boundary rounds the other way (1 of 2048
entries of a 256 long dot product in a direct measurement) and that ulp spreads through the
backward pass; the bar is one low precision epsilon of the largest entry. The loss scaler test uses
`growth_interval=3` so the scale grows into overflow again and again (5 skips in 20 steps with AdamW, 6 with SGD), and
checks that the step is skipped exactly when torch's own gradients overflow, that skipped steps
leave every param untouched, and that the scale and counter equal torch's after every step. SGD
at lr 0.05 and momentum 0.9 amplifies the rare one ulp differences over a free run (0.3% float16,
25% bfloat16 after 20 steps), so its free run checks the skip pattern and scales only.

**Data parallel, 2 gloo ranks on CPU, float64.** Every rank runs the same step program on half of
each batch; the program averages loss and gradients with one `all_reduce` of a 436 entry bucket.
Against one rank on the whole batch (AdamW, clipping at 0.5, 6 steps): losses, grad norms, params
and Adam state agree to 6.2e-16, and the two ranks stay bit identical to each other. Run inside
the collective recorder, a rank that runs out of data after 2 steps is diagnosed:

```
verdict: rank 1 finished after 2 collectives. The other ranks wait in seq 2 all_reduce (436,) float64 at train_workers.py:25.
```

The recorded site is the user's `trainer.train_step(...)` line: `collectives.skip_frames_from` (a
small hook added to `diag/collectives.py`) lets the recorder skip truestar's own frames the way it
skips torch's.

**Structure.** The step program serializes as an ordinary artifact; the policy inserts exactly 7
casts into the MLP (input, three weights, three biases) and none on the activations; the global
gradient rule table is unchanged after the training package is imported.

## Multi GPU (real ranks, ledger row P39)

Added 2026-11-24. One process per GPU, joined by torch.distributed: NCCL between GPUs on Linux, gloo
on Windows and across machines. Code: `src/truestar/parallel/devices.py` (`join`, `DeviceComm`),
`gradsync.py`, `sharded.py`, `native.py`; the layout check on real ranks is docs/history/PARALLEL_LOG.md, Real
ranks. Measurements: `scripts/multigpu_verify.py`; the Kaggle run is the private kernel
`sharvenrane/truestar-multigpu-t4x2` built by `scripts/kaggle_multigpu.py`.

### Native training step

```python
from truestar.parallel.devices import DeviceComm, join, make_groups
info = join(rank, world, "tcp://192.0.2.10:29511", device="cuda")      # this process's GPU
comm = DeviceComm(rank, world, info.device, info.backend, {tuple(range(world)): torch.distributed.new_group(list(range(world)))})
step = truestar.train_step(loss, optim.AdamW(lr=1e-3), clip=1.0, executor="cuda",
                           data_parallel=comm, accumulate=2, check_replicas=100)
ts, r = step(ts, x_of_this_rank, y_of_this_rank)
```

With `data_parallel` or `accumulate` the step is two programs: forward and backward, run once per
micro batch, and the update (clipping, the optimizer), run once. Between them the micro batch
losses and gradients are summed in order into persistent bucket buffers, summed over replicas
bucket by bucket, and divided once (one in place division per bucket) by the number of micro
batches over all replicas. The buckets hold the gradients in reverse parameter order, the order the
backward pass finishes them in, and the loss rides in the last one, so the loss needs no collective
of its own. With
equal micro batches of a loss that is a mean over rows this is the whole batch mean, and every
replica runs the same update on the same inputs. `check_replicas=n` all gathers two float64
numbers per parameter every n steps and raises TS824 naming the first tensor where a replica
differs. Refused with TS823, because they would not compute the single device step: model state
(batch norm statistics per replica), random ops (each replica would draw its own masks), float16
loss scaling (the skip is not synchronized yet), and a batch that does not split into equal micro
batches.

Overlap (2026-11-27, `overlap=True`, the default): on the compiled executor the backward pass is
called with an `on_output` hook (`CompiledProgram.__call__`); the launch loop calls it right after
the step that finishes each gradient, the gradient is copied into its bucket there, and a bucket whose
gradients are all in starts its sum over replicas at once (buckets strictly in order on every rank).
The transfer of the late layers then runs while the early layers' kernels are still being launched
and computed. A hooked call is not replayed from an automatic CUDA graph (a replay has no launch loop
to call the hook from); `overlap=False` keeps the graphs and sums after the backward pass. Both give
the same bits: the hook changes when a bucket moves, not what is added to what.

Since 2026-11-29 the default is `overlap="auto"`: the hook is used only when the gradients fill two
or more buckets. With one bucket its sum can start only when its last gradient is final, which is
the end of the backward pass, so the hook hid nothing and cost the graphs (2 x T4, the 1.1M parameter
MLP of docs/PARALLEL.md: 0.6 ms a step slower with it). `overlap=True` forces the hook.

Two replicas (2026-11-29): the fixed order sum over a group of two is the backend's own in place all
reduce (`DeviceComm(pair_native=True)`, the default) for float32, float64 and integer tensors. Every
entry is one addition of the two ranks' values and IEEE addition is commutative, so any algorithm the
backend picks gives the rank order sum's bits; it replaces an all to all, a fold on a side stream and
an all gather by one collective. 16 bit floats and groups of three or more keep the all to all path.

Bitwise equality, stated exactly: with the fixed order and one micro batch per replica, W replicas
are bitwise one device with `accumulate=W` (the left to right sum of the same per replica
gradients). With `accumulate=k` above 1 per replica the replica first sums its own k micro batches,
so the association is (a + b) + (c + d), not ((a + b) + c) + d: equal to one device within float32
rounding (tests/test_multirank.py), not bitwise in general. A one dimensional batch input (a position vector of
length T) is split into micro batches along its only dim like any other batch value; give positions
per row (B x T) when accumulating.

### torch.nn modules

`GradientSync(model.named_parameters(), comm, group, bucket_bytes=25 << 20, overlap=True)` sums
gradients over replicas in fixed buckets started from `register_post_accumulate_grad_hook` while the
backward pass runs, in bucket order on every rank; `with sync.no_sync():` for accumulation micro
batches; `sync.finish()` before clipping. `FlatShard` keeps one slice of the parameters and of the
optimizer state per replica (reduce scatter, the optimizer on the slice, all gather). Both are
documented in docs/history/PARALLEL_LOG.md, Real ranks; none of this code comes from another framework.

### Sharded state in the native step (2026-11-28)

What existed before: `FlatShard` (`parallel/sharded.py`) for torch.nn parameters, used by the layout
check (`shard=1`, `shard=2` in docs/history/PARALLEL_LOG.md) and measured on 2 T4s. It cuts the flat parameter
vector into equal slices, reduce scatters the gradient, sums the squared norm of the slices and steps
each slice; it matches the single device step to 1e-9 in float64, not bit for bit (a cut tensor's
norm is two partial sums). The native step had no sharding. Added, in the same module:

```python
step = truestar.train_step(loss, optim.AdamW(lr=1e-3), clip=1.0, executor="cuda", data_parallel=comm, shard=1)
ts = step.init(params)                 # optimizer slots for this replica's tensors only
ts, r = step(ts, x_of_this_rank, y_of_this_rank)
step.save("run.safetensors", step.gather_state(ts))     # gather_state on every rank, save on one
```

* **Whole tensors.** A replica owns parameter tensors, not entries (`assign_owners`: largest first,
  each to the replica holding the fewest bytes; a pure function of the sizes and the replica count,
  so no collective). It keeps optimizer slots for those tensors only and updates only those, with the
  ops and shapes of the single device program; the new parameters are all gathered (`gather_owned`,
  one all gather per dtype, values copied and never added). Any optimizer works, also the ones that
  are not per element (Muon, factored statistics), because no tensor is cut. The price is balance:
  the largest share is at most total / replicas plus the largest tensor (GPT 124M on 4 replicas: the
  token embedding is 31% of the parameters, so one replica holds 31%, not 25%).
* **The clipping norm in the single device order.** With `shard=1` alone the gradients are still
  summed in the overlapped buckets of the unsharded step, every replica holds all of them, and the
  norm is the single device program's own ops on them. The step is bitwise the unsharded data
  parallel step: parameters, gathered optimizer state, loss and norm, on the reference executor and on
  the compiled CPU executor, 2, 3 and 4 replicas (tests/test_sharded_step.py).
* **Sharded gradients, `shard_gradients=True`, and the canonical norm.** The gradient sum is one
  reduce scatter (`ShardSum`): replica r receives the rank order sum of the gradients of its own
  tensors only, half the bytes of the all reduce. No replica holds all gradients then, so the norm is
  built from shares: each owner computes its tensors' shares (`optim.norm_part`: the sum of squares of
  one tensor, the op `global_norm` applies to it), one all gather of a float64 row per replica brings
  every share to every replica, and `optim.norm_of_parts` adds them in parameter order, the order of
  `global_norm`. On the reference executor (one op at a time) that is the default single device norm
  bit for bit. On the compiled executors it was not: the kernel compiler fuses the default norm into
  one reduction kernel whose result is not the per tensor sums added in order (measured on the
  compiled CPU executor: 0.36662933 against 0.36662936, parameters 6e-8 apart after three clipped
  steps). The difference came from the single device program, not from the collectives, so the
  definition is fixed there: `train_step(..., canonical_norm=True)` computes the norm as every
  tensor's share kept as a stored value (`optim.stored`, a fusion boundary made of two reshapes, no
  arithmetic) and combined in parameter order (`optim.canonical_norm`). A step with sharded gradients
  always computes that norm, and is bitwise the single device step with `canonical_norm=True` on the
  reference and the compiled CPU executor: parameters, optimizer state, loss and norm, with and
  without clipping, norm types 2, 1 and inf (tests/test_sharded_step.py). `canonical_norm` is off by
  default because it changes the last bits of the default compiled norm and the step program's hash
  (old checkpoints would be refused); making it the default is the owner's call.
* **What a replica holds** (`step.state_bytes(ts)`, counted in the tests): its share of the optimizer
  state (the shares add up to the whole state, each at most whole / replicas plus the largest
  tensor's slots), and with sharded gradients its share of the summed gradients. Not reduced: the
  parameters (every replica computes with all of them), and the local gradient buffer before the sum
  (a replica computes every gradient; with sharded gradients that buffer is padded to replicas times
  the largest share).
* **Scalars with one reader on compiled executors.** In the single device program the clipping factor
  and the optimizer's per step scalars have several readers, so the kernel compiler stores them. A
  replica that owns one tensor gives them one reader, and they are fused into that tensor's kernel.
  That changed the last bits on the compiled CPU executor (85 of 256 entries of a weight after one
  AdamW step) until 2026-11-28: a fused float32 value was a float64 register value there. The kernel
  compiler now rounds a fused value where its store would be (docs/KERNEL_IR.md, section 4b), the
  sharded update program returns no extra scalars, and the owner's kernels give the single device
  bits (tests/test_fusion_bits.py, tests/test_sharded_step.py).
* **Parameters sharded between steps, `shard=2`.** A replica holds the tensors it owns and an empty
  tensor in every other place. Without `layers` the step gathers all parameters for its compute and
  keeps its own after the update: less memory between steps, not during one. With
  `layers=[(key, layer_fn), ...]` (`LayerShardStep`; the loss's `params` is a dict with one entry per
  layer, the layers are written as pipeline stages) a layer's parameters are gathered before its
  forward, freed, gathered again before its backward and freed; a backward program recomputes the
  layer's forward, and with one micro batch a layer's gradients are reduce scattered to their owners
  right after its backward (with more, the micro batch sums of all layers wait for the last one).
  Bitwise the data parallel step with sharded gradients on the reference and the compiled CPU
  executor, 2, 3 and 4 gloo ranks (tests/test_sharded_step.py). The test watches the storage of every
  gathered buffer: at each gather none of the earlier ones is alive, and none after the step. Not
  measured: memory or speed on a GPU. The clipping norm is the canonical norm; float32, no model state.
* Refused with TS826: `shard` without `data_parallel`, `layers` without `shard=2`, sharded gradients of
  several dtypes, and `save` of one replica's share. A checkpoint written from a sharded step loads on any
  replica of a sharded step with the same settings (`step.shard_state(ts)` drops the other shares),
  not into an unsharded step: the program hash differs.

### Pipeline parallel (2026-11-28)

```python
@truestar.native
def loss(p: {"a": a.spec, "b": b.spec, "z": z.spec}, x: Tensor["B", 8], y: Tensor["B", "i64"]) -> Tensor[()]:
    return last(p["z"], middle(p["b"], first(p["a"], x)), y)       # the single device program

step = truestar.pipeline_step(loss, [("a", first), ("b", middle), ("z", last)], optim.AdamW(lr=1e-3), comm,
                              micro_batches=4, clip=1.0)           # comm: one rank per stage
ts = step.init(params)          # this rank keeps its stage's parameters and optimizer slots
ts, r = step(ts, x)             # rank 0 passes the inputs, the last rank the targets, the others nothing
```

Code: `src/truestar/parallel/pipeline.py`. The stages are native functions (`(p, batch...) -> h`,
`(p, h) -> h`, `(p, h, batch...) -> loss`), and the loss is the function that calls them in order;
rank s runs stage s. Every rank computes the same table (`schedule(stages, micro_batches)`): stage s
forwards min(stages - 1 - s, micro batches) micro batches, then alternates one forward and one
backward, then takes the remaining backwards; an op runs at the first tick after the tick that
produced what it reads. After a tick the activations and input gradients it produced move one rank
on, link by link, in one order all ranks share, so no two ranks wait for each other
(`DeviceComm.send` and `recv`: two broadcasts in the group of the two ranks, because NCCL has no
send; `make_pipeline_groups`). A stage keeps the inputs of the micro batches it has forwarded and not
yet taken back, at most stages - stage of them, and no activations: its backward program (the
autodiff of the stage with the cotangent of its output as an input) recomputes its forward. The
update is the sharded gradient update above with a rank owning the tensors of its stage, and no
parameter all gather.

Bitwise, stated exactly: on the reference executor the step is bitwise
`train_step(loss, ..., accumulate=micro_batches)` on one device: parameters, optimizer state, loss
and the clipping norm, for 2, 3 and 4 stages and 1, 4 and 6 micro batches, with a stage whose input
is read three times (tests/test_pipeline_step.py). Each rank runs ops of the single device program on
the same values, and adds its gradients in micro batch order. The condition is that the stages
compose to the loss; that is the caller's statement and is not checked.

On the compiled CPU executor the step is bitwise the single device step too (2 ranks and 3 ranks
with 2 micro batches in the tests), under two conditions that make the two programs the same ops on
the same values: a stage returns `truestar.parallel.pipeline.boundary(h)` (`optim.stored`), so the
single device program stores the value between two stages and fuses nothing across them, forward or
backward, and the reference is built with `canonical_norm=True`. The last difference, a weight
gradient `matmul(permute(cotangent), h)` 7.5e-9 apart, was not in that kernel: its two inputs
differed. A stage's forward program fused the linear layer into the GELU, the single device backward
program stored the pre activation (the GELU's gradient reads it), and on the CPU a fused value was
not rounded where the stored one was. Fixed in the kernel compiler (docs/KERNEL_IR.md, section 4b).
On a GPU executor the same test has not been run with several ranks.

Replicas of a stage: `pipeline_step(..., data_parallel=D)` on stages x D ranks (rank = replica *
stages + stage, `make_pipeline_groups(world, stages)`). The replicas of a stage add their micro batch
sums in replica order (one fixed order all reduce); the norm shares go round each pipeline, so the
norm is the canonical norm. Bitwise the data parallel step over D replicas, 2 stages x 2 replicas,
reference and compiled CPU executor (tests/test_pipeline_step.py).

Zero bubble: `schedule="zero_bubble"` splits the backward of every stage after the first into the input
gradient ("B") and the weight gradients ("W", run when the stage would wait). Same additions in the
same order, so the bits of the one forward one backward step (tested with 2, 3 and 4 stages). It is
not a speedup as built: stages store no activations, so "W" recomputes the forward and the
cotangent chain. On our counting model (`op_cost`, not a measurement; 2 to 8 stages, 1 to 24 micro
batches) the table is 1.07 to 1.61 times the one forward one backward table once there are at least
as many micro batches as stages. With stored activations, which are not built, it is 0.70 to 1.07
times: the placement loses for many micro batches (3 stages from 8 on). "1f1b" stays the default.

Limits: a non last stage runs its forward twice per micro batch; interleaved stages are not built;
stages take one tensor from the stage before; model state, random ops and mixed precision are
refused (TS827, TS823). No multi rank GPU run of any of this yet. The torch.nn layout check runs `pp`
with dp and ga (docs/history/PARALLEL_LOG.md).

### Several nodes: joining from the environment (2026-11-28)

```python
from truestar.parallel.devices import join_from_env
comm = join_from_env(device="cuda")        # the same line in every process of every node
```

`env_rank` reads what a launcher sets: `TRUESTAR_MASTER=host:port` or `MASTER_ADDR` and
`MASTER_PORT`, `TRUESTAR_RANK` or `RANK`, `TRUESTAR_WORLD` or `WORLD_SIZE`, and `LOCAL_RANK` (the GPU
of this process on its node). Every missing or unusable value is listed in one TS828 error before
any socket is opened, so a rank with a bad environment fails at once and does not time out in the
rendezvous. Tested with 3 gloo processes that meet over TCP on 127.0.0.1 and take sharded data
parallel steps bitwise equal to one process (tests/test_env_join.py). Not run: more than one physical
node with this entry point (the two machine runs above used `join` with an explicit address), and
multi node NCCL.

Fixed on the way: several ranks compiling the same kernel at the same moment raced on the kernel
cache on Windows (`os.replace` refused with WinError 5 while another rank held the target), which
killed 2 of 4 ranks of a compiled 4 rank step; the cache now keeps the copy that is already there
when it holds the same source (`kernel/compiler.py`, `_publish`).

### Verified on Kaggle GPU T4 x2 (2026-11-24, NCCL 2.28.9, torch 2.11.0+cu130)

Model: the pre norm transformer of examples/parallel_model.py at width 512, 4 blocks, 13.1M
parameters, float32, global batch 32 by 128 tokens, AdamW with weight decay, clipping at 1.0,
`torch.use_deterministic_algorithms(True)`, 4 steps. "Same tree" is one T4 computing each replica's
gradient (with its micro batches) and adding them in rank order, the order a 2 rank fixed sum uses.

| check | result |
|---|---|
| 2 T4 step against one T4, same tree: every parameter after every step, ga 1 and 2, fixed and native order, overlap on and off (8 runs) | **bitwise equal** in all 8 |
| 2 T4 step against one T4 on the whole batch | first step gradients 3.6e-7 (ga 1), 2.9e-7 (ga 2) relative to each tensor's largest entry; parameters after 4 steps 4.8e-6 and 3.7e-6; loss 1.0e-7 |
| the same 2 T4 run twice | bitwise equal |
| rank 0 against rank 1 after the run | bitwise equal |
| sharded optimizer state against replicated data parallel, 4 steps, without and with clipping | bitwise equal both; AdamW state per rank 52.5 MB against 105.0 MB |
| tensor parallel MLP block (4096 tokens, width 2048, hidden 8192, column then row, gelu) on 2 T4 against one T4 | output 4.4e-6, input gradient 2.2e-6, weight gradients 1.6e-6 and 9.9e-7 |
| native step (`train_step(executor="cuda", data_parallel=comm)`, 3 layer MLP width 1024, batch 512, AdamW, clip, 6 steps) against one T4 with `accumulate=2` | **bitwise equal**; replica check passed every step |
| native step against one T4 on the whole batch | parameters 1.2e-4 after 6 steps, loss 1.0e-7 |

When bitwise equality holds and when it does not: the 2 rank sum equals one device only if one
device adds the same per replica pieces in the same order (the same tree); the whole batch on one
device sums inside one matmul in cuBLAS's order, so it differs by float32 rounding (above). Native
order equals fixed order for 2 ranks (one addition per element) but not for 3 or more (TS825).
Different GPU models compute the per replica pieces with different kernels: the desktop RTX 5070 Ti
plus laptop RTX 5060 run was not bitwise equal to the same tree on the desktop (parameters 1.3e-5
after 3 steps), while its two ranks stayed bitwise equal to each other and the run was bitwise
equal to itself. Whole batch errors after several AdamW steps are larger than after one step
because AdamW divides by the root of the second moment, which magnifies differences in tiny
gradients.

### Speed (provisional: two runs on a shared free Kaggle machine, one run over the wireless network)

Median time per training step from step 3 on, both ranks synchronized, float32:

| setup | time per step | against one GPU |
|---|---|---|
| T4 x2: one T4, whole batch (13.1M transformer, 4096 tokens) | 115.7 ms (110.4 ms in the first run) | 1.00 |
| T4 x2: 2 ranks, native order, buckets of 1 MB (25 buckets), overlap on | 65.7 ms | **1.76x** faster |
| the same, overlap off | 69.2 ms | 1.67x |
| fixed order, 1 MB buckets, overlap on / off | 67.8 / 71.9 ms | 1.71x / 1.61x |
| 25 MB buckets (2 buckets), native, overlap on / off | 67.2 / 68.7 ms | 1.72x / 1.68x |
| T4 x2: tensor parallel MLP block above, one T4 / 2 T4 native / 2 T4 fixed | 206.3 / 104.7 / 110.8 ms | 1.97x / 1.86x |
| T4 x2: native step MLP above, one T4 whole batch / 2 T4 | 6.8 / 11.5 ms | 0.59x (slower) |
| desktop + laptop over the wireless network, gloo: 1.6M transformer, one RTX 5070 Ti / 2 ranks (best of 8 settings) | 12.0 ms / 905 ms | 75x slower |

Overlapping the bucket sums with the backward pass saved 3 to 6 ms of a 70 ms step; fixed order
cost about 2 ms over native for 2 ranks. The native step is slower than one GPU on this small MLP:
two executor calls, the host side sums and an NCCL call per bucket cost more than half a 6.8 ms
step saves; it was not measured on a larger model. Over the home wireless network the gloo transfers (about
6.6 MB of gradients per step, staged through host memory) dominate completely; that setup is a
correctness run, not a way to train faster. NVLink and InfiniBand were not measured; 4 GPUs and
torch DDP are in the next section.

### Scaling against torch DDP, FSDP2 and tensor parallel (4 x A10G, 2026-11-25)

`scripts/dp_scaling.py` on Modal, 4 x NVIDIA A10G in one machine (PCIe, NCCL 2.28.9, torch
2.11.0+cu130), 16 CPU cores for the container, float32 with TF32 off and deterministic algorithms
on, AdamW (foreach) and clipping in every arm. Strong scaling: the global batch stays the same, W
GPUs get 1 / W of it each. Median of 8 timed steps after 3 warm ones, slowest rank. Results:
`results/multigpu_scaling/full1/` (stdout.txt, dp_scaling.json).

Data parallel, the example transformer (`examples/parallel_model.py`). "small": width 512, 4
blocks, 13.1M parameters, 4096 tokens a step. "big": width 1024, 8 blocks, 103.3M parameters, 8192
tokens a step. Buckets of 25 MB; "4/1" is 4 MB buckets with a first bucket of 1 MB.

| arm | small, 1 / 2 / 4 GPUs (ms) | 4 GPU speedup | big, 1 / 2 / 4 GPUs (ms) | 4 GPU speedup |
|---|---|---|---|---|
| one GPU, whole batch | 45.3 | 1.00 | 545.0 | 1.00 |
| Truestar native order | 28.3 / 20.2 | 2.25x | 288.2 / 167.2 | 3.26x |
| Truestar fixed order (all to all, fold, all gather) | 29.4 / 21.2 | 2.14x | 295.0 / 171.3 | 3.18x |
| Truestar fixed order, previous gather fold | 30.4 / 27.7 | 1.64x | 300.6 / 223.2 | 2.44x |
| torch DDP (defaults, gradient_as_bucket_view) | 28.4 / 20.3 | 2.23x | 289.1 / 165.1 | 3.30x |
| torch FSDP2 (fully_shard per block and root) | 29.2 / 27.8 | 1.63x | 292.4 / 164.6 | 3.31x |
| Truestar native, 4/1 MB buckets | 27.1 / 19.2 | 2.36x | 290.1 / 167.0 | 3.26x |
| Truestar fixed, 4/1 MB buckets | 28.3 / 21.2 | 2.14x | 293.7 / 179.0 | 3.05x |

Truestar's native order is at DDP's speed (within 1.3% on the big model, faster with small buckets on
the small one). The fixed order sum costs 2.5% over native on the big model at 4 GPUs (4.1 ms) and
5% on the small one (1 ms); the gather fold it replaces cost 33% and 37%. In every fixed order run the
4 replicas ended bitwise equal and a second run was bitwise equal to the first, and
`multigpu_verify.py --phases dp` at 4 GPUs found the fixed order step bitwise equal to one GPU adding
the same per replica gradients in rank order (ga 1 and 2, overlap on and off).

Where the time goes (big model, 4 GPUs): the step without any gradient sum takes 159.5 ms (40.6 ms of
it host time to launch); the bucket sums alone take 47.4 ms native (13.1 GB/s ring bus bandwidth over
PCIe), 52.7 ms fixed and 111.8 ms with the gather fold. Overlap with backward hides 84% of the native
communication and 77% of the fixed. On the small model the step is host bound (14 ms of launches
for 16.7 ms of compute at 4 GPUs), so no arm passes 2.4x.

The 2026-11-25 tp4 run, where 4 GPUs were slower than one (dp4 native 59 ms against 41.5 ms), ran
with Modal's default CPU share: 4 Python ranks launching kernels and NCCL's proxy threads shared a
fraction of a core. The same code with that default share (`results/multigpu_scaling/smoke_a10gx4.log`,
2 timed steps) gave 41 ms native and 35.5 ms DDP at 4 GPUs; with 16 cores, 20.2 and 20.3 ms. A
multi GPU container needs at least a core per rank.

Tensor parallel, column then row MLP with gelu, forward and backward (Truestar `ToColumn` and
`FromRow`; torch `ColwiseParallel` and `RowwiseParallel` on the same shards):

| shape | one GPU | 2 GPUs: native / fixed / torch TP | 4 GPUs: native / fixed / gather fold / torch TP |
|---|---|---|---|
| 4096 tokens, 2048, 8192 | 62.1 ms | 36.0 / 36.2 / 36.9 ms | 22.0 / 22.1 / 32.0 / 22.1 ms |
| 8192 tokens, 4096, 16384 | 478.8 ms | 259.1 / 260.2 / 260.6 ms | 146.3 / 145.9 / 184.0 / 147.5 ms |

The fixed order tensor parallel sum is now at native speed and at torch tensor parallel's; with the
gather fold it took 1.45x and 1.26x native at 4 GPUs.

## Tests that prove the tests work

Permanent tests break a rule and assert the comparison fails: Adam without bias correction
(`b^t` replaced by 0) and SGD that ignores the Nesterov flag both differ from torch by more than
1e-3 within 3 steps.

Manual breaks on 2026-11-24, each restored afterwards:

| Break | Tests that failed |
|---|---|
| Adam step size `lr` instead of `lr / (1 - b1^t)` | 8: AdamW on all three models, Adam amsgrad with clipping, the standalone update program, the schedule test, both AdamW mixed precision tests |
| Lion without the decoupled weight decay | 3: Lion on all three models |
| the loss scaler never skips a step | 3: both float16 mixed precision training tests and the forced overflow test |

## Compiled (2026-11-24, ledger row P37)

`truestar.train.compiled.CompiledTrainStep` runs a step program through `truestar.compiler` with
the params and optimizer state kept on the device:

```python
from truestar.train.compiled import CompiledTrainStep

step = T.build_train_step(prog, T.CrossEntropy(), T.AdamW(3e-4, weight_decay=0.01), params=model,
                          param_group=True)
cs = CompiledTrainStep(step, "cuda", "float32", graph=True,
                       accept_ill_conditioned=True)   # AdamW's first step, see below
for x, y in loader:
    loss, grad_norm, nonfinite = cs(x, y, lr=3e-4)      # device tensors, no host sync
weights = cs.params()                                    # per param views, by model name
```

What makes it fast, and what each part costs in verification (nothing is skipped: the first call
of the program checks every kernel and region against float64 and the whole step end to end):

* **No fallback in a training step.** `log_softmax`, `erf` and `expm1` are kernels
  (docs/history/COMPILER_LOG.md, Training programs). Before, cross entropy and the exact gelu gradient each ran
  as a float64 host round trip.
* **Donation every step.** The carried params and state are handed to the program, which writes
  the new values over the old buffers. A program output prefers the donated input's buffer over an
  intermediate's (docs/MEMORY.md), so every carried value keeps its address.
* **CUDA graph replay (`graph=True`).** After `warmup` plain calls (the first is the checked call),
  the step is captured once and replayed: one launch per step instead of one per kernel. The first
  replay is compared bit for bit with a plain call on a copy of the same state (TS780 on any
  difference). Values the step cannot write in place (the 0 dim step count, a moment updated inside
  a reduction kernel) are copied back inside the graph (`cs.copied_back`). A batch of another shape
  raises TS781; build another step for it.
* **One parameter group (`param_group=True`).** Every param is a view of one flat buffer
  `params.flat`, the gradients are concatenated once, and the optimizer runs on flat buffers: the
  update is one kernel per carried value (params, each moment) for the whole model, plus one norm
  and one non finite reduction, instead of five kernels per param (74 params in the six layer
  transformer: 370 optimizer kernels). The float64 result equals the per param step to 1e-12
  (tests/test_train_compiled.py). State is named `params.flat.exp_avg` and so on;
  `TrainStep.unflatten` and `cs.params()` give the per param views.
* **Accurate bias correction.** `1 - b^t` is `-expm1(t ln b)` (it cancelled in float32 and failed
  the kernel check, so a compiled AdamW step did not run at all before).
* **AdamW's first step is accepted by its derived bound (2026-11-25).** The end to end check now
  judges a training step's outputs by the bound derived from the step itself (docs/COMPILER.md,
  Verification; docs/TOLERANCE.md), which follows the cancellation into the division by
  `sqrt(v) + eps`: correct AdamW and SGD steps pass with default verification and no option, and an
  optimizer bug (wrong decay sign, a missing bias correction, a gradient over n - 1, a wrong cast) is
  refused (tests/test_trainverify.py). The rest of this item describes the older opt in, which still
  works.
* **AdamW's first step and `accept_ill_conditioned`.** On the first step AdamW divides each
  gradient entry by its own magnitude, so an entry that cancels in its float32 sum moves its weight
  by a random plus or minus lr. Every correct float32 execution is then far from float64: eager
  float32 PyTorch is 6.8e-4 and 2.6e-3 off on two weights of the benchmark MLP, over the end to end
  bar of 6.25e-4. By default the compiled step is refused, and the error names the output, its
  error, the bar and how far an independent float32 evaluation of the same program is from float64
  (docs/COMPILER.md, Verification). Pass `accept_ill_conditioned=True` to `CompiledTrainStep` (or
  `compile_program`) when you train with Adam, AdamW or Lion in float32 and that error shows the
  float32 evaluation is itself over the bar: outputs within 4x of it are accepted, listed in
  `cs.cp.conditioning` and reported by a TS782 warning. Do not use it to silence an error where the
  float32 evaluation is within the bar: that is a real mismatch. `scripts/bench_train.py` passes it
  for its AdamW rows; SGD rows run strict.
* **Store less for the backward.** The relu gradient reads the relu output (docs/AUTODIFF.md).
* **Conv weight gradient in row chunks** with a fixed order sum (docs/COMPILER.md).

### Measured (2026-11-24, provisional: RTX 5070 Ti shared with other jobs, Windows, torch 2.11, Triton 3.7.1)

`scripts/bench_train.py`, one process per row, sides interleaved inside a round, every step timed
with its own CUDA events, 3 warmup steps, 20 to 30 timed steps (4 to 6 rounds of 5), median (min) in
ms. IEEE float32 on every side (`matmul.allow_tf32` and `cudnn.allow_tf32` off), `cudnn.benchmark`
on for eager, eval form models (batch norm with running statistics, dropout 0), one training step =
forward, loss, backward, AdamW (weight decay 0.01). Eager uses `torch.optim.AdamW(fused=True)`;
torch.compile compiles the forward plus loss and the optimizer step (the documented way; backward
through AOT autograd). "graph" is `CompiledTrainStep(graph=True)`; compare it with max-autotune,
which also replays CUDA graphs. Peak is `max_memory_allocated` during one step above params, state
and batch; graph replays (Truestar graph, max-autotune) allocate from a pool reserved at capture,
so no peak is given for them (the Truestar graph replays the plain Truestar schedule). SM clock
2.6 to 2.95 GHz in every row but the MLP at batch 256 (1.85 GHz in that run).

MLP 1024, 2048, 2048, 1000 (relu, gelu), cross entropy; six layer transformer LM (d 256, 4 heads,
feed forward 1024, sequence 128, vocabulary 512), causal LM loss; resnet18 at 224 px, cross entropy.

| model | batch | eager | torch.compile | max-autotune | Truestar | Truestar graph | peak eager / compile / Truestar (MiB) |
|---|---|---|---|---|---|---|---|
| MLP | 64 | 1.10 (0.71) | 1.18 (0.89) | 0.92 (0.58) | 2.01 (1.53) | **0.64 (0.60)** | 49.9 / 32.4 / 32.3 |
| MLP | 256 | 0.97 (0.95) | 0.99 (0.96) | **0.94 (0.93)** | 1.61 (1.44) | 1.15 (1.12) | 52.1 / 33.9 / 33.8 |
| LM | 8 | 8.19 (7.04) | 5.52 (4.24) | **2.84 (2.70)** | 26.36 (22.09) | 5.26 (5.20) | 113.8 / 91.0 / 104.0 |
| LM | 16 | | | | refused (below) | refused | |
| resnet18 | 8 | **6.94 (6.87)** | 9.85 (9.58) | 9.06 (8.91) | 20.84 (18.54) | 13.84 (13.77) | 240.5 / 216.7 / 190.1 |
| resnet18 | 16 | | | | refused (below) | refused | |

With `param_group=True` (separate processes, eager rerun as the anchor):

| model | batch | eager | Truestar group | Truestar group, graph | peak eager / Truestar group |
|---|---|---|---|---|---|
| MLP | 64 | 0.98 (0.73) | 1.73 (1.46) | 1.03 (1.00) | 32.8 / 72.1 |
| LM | 8 | 6.66 (5.90) | 15.21 (10.73) | 4.92 (4.87) | 91.7 / 104.1 |
| resnet18 | 8 | 6.92 (6.89) | 14.58 (14.38) | 13.59 (13.46) | 224.3 / 191.7 |
| resnet18 | 16 | 9.88 (9.82) | 23.21 (22.96) | 22.20 (22.06) | 401.5 / 336.8 |

(the resnet18 batch 16 group row ran while another benchmark process used the GPU.)

Before (main plus the native conv kernels, `a1423a9`) and after, SGD with momentum 0.9, Truestar
plain and graph, eager rerun in each process:

| model | batch | eager | Truestar before | Truestar after | Truestar graph after | peak before / after (MiB) |
|---|---|---|---|---|---|---|
| MLP | 64 | 0.98 / 0.71 | 3.63 | 1.56 | 0.55 | 32.5 / 32.5 |
| MLP | 256 | 0.93 / 1.19 | 4.06 | 2.13 | 1.07 | 34.0 / 34.0 |
| LM | 8 | 9.49 / 6.85 | 29.78 | 20.90 | 5.15 | 128.0 / 104.0 |
| resnet18 | 8 | 6.92 / 7.52 | 31.62 | 22.44 | 14.43 | 252.4 / 190.6 |
| resnet18 | 16 | 10.56 / 10.48 | 59.34 | 26.09 | 23.30 | 469.1 / 338.2 |

Before, a compiled AdamW step did not run at all (its bias correction failed the kernel check).

Wins:

* **Faster than eager** with the graph on the MLP at batch 64 (1.7x) and the LM at batch 8 (1.6x,
  group 1.4x against its own eager run), and ahead of torch.compile default on both (1.8x, 1.05x).
  Ahead of max-autotune on the MLP at batch 64 (1.4x).
* **Against the tree before:** 2.3x (MLP 64), 1.9x (MLP 256), 1.4x (LM 8), 1.4x (resnet18 8) and
  2.3x (resnet18 16) without a graph; 6.6x, 3.8x, 5.8x, 2.2x and 2.5x with one.
* **Memory at or below eager** on the MLP (32 against 50 MiB with AdamW) and resnet18 (190 against
  240 MiB at batch 8, 338 against 403 at batch 16), and below the tree before: LM 128 to 104 MiB,
  resnet18 252 to 191 and 469 to 338 MiB.

Losses, stated plainly:

* **max-autotune is 1.7x faster on the LM** (2.84 against 4.92 ms) and level on the MLP at batch 256;
  the LM's remaining time is GPU time in float32 contractions and layout copies (permutes of the
  attention backward), not launches.
* **resnet18 is 2x slower than eager and 1.4x slower than torch.compile.** The conv backward is
  still the cost: the split weight gradient is 1.7x to 5x behind cuDNN per layer, and the input
  gradient was not retiled in this work.
* **The LM's peak is above eager's** in one run (104 against 91.7 MiB; eager measured 113.8 in
  another process). The attention probabilities are still stored for the backward pass.
* **Without a graph Truestar stays host bound** on the LM (1170 steps per call, 48 ms of host issue
  in the profile); `param_group` halves it (26 to 15 ms) but adds a copy of every gradient (the
  concatenation), which costs the MLP 0.4 ms and 40 MiB: there it is a loss, so it stays opt in.
* **Refused at batch 16 (2026-11-24; passes since, see Verified by default below) (the LM with SGD and AdamW, before and after this work; resnet18 with AdamW and no group, not diagnosed separately):** the end to end check against
  float64 rejects the step: `layers.3.linear1.weight` momentum (the gradient) 1.3% off float64
  against a 0.21% bar, every one of 614 region checks passing. Eager float32 PyTorch is itself 1.5%
  off float64 on `layers.4.linear1.weight` at the same batch: relu masks of values within rounding
  of 0 decide differently. This is the near tie limit (docs/COMPILER.md), found and not fixed: the
  float32 conditioning allowance does not cover it, because a tie flips in a different layer in
  each float32 run. Nothing is returned in that case.
* **Compile time:** the LM step takes 60 s to compile and resnet18 281 s when its kernels are not
  in the disk cache (torch.compile 15.5 s and 28 s, max-autotune 89 s and 171 s); with the cache, 4
  s. The first call (Triton compile, tuning, float64 checks) adds 7.5 s and 74 s. (The 311.4 and
  281.0 in docs/history/COMPILER_LOG.md, Compile behaviour, are milliseconds of a resnet18 inference first call
  at batch 7, a different measurement.)

## Transformer training step, profiled (2026-11-25)

`scripts/bench_train_llama.py`: a Llama style decoder written with torch.nn (token embedding, 6
pre norm blocks of RMSNorm, causal multi head attention with rotary embeddings through
`F.scaled_dot_product_attention`, RMSNorm and a SwiGLU feed forward; d 1024, 16 heads of 64, feed
forward 2816, vocabulary 8192, untied head: 93.9M params), batch 8 x 512 tokens, causal LM loss,
AdamW (weight decay 0.01), IEEE float32 on every side (TF32 off). Modal L4 (58 SMs, 24 GB),
torch 2.11.0+cu130 with its bundled Triton. One process; sides interleaved, 20 timed steps each
(4 rounds of 5), median ms. Eager is `torch.optim.AdamW(fused=True)` with SDPA (the memory
efficient kernel in float32); torch.compile compiles the forward plus loss and the optimizer step.
`--breakdown` gives GPU time by category: Truestar from `profile_program` (each step's IR ops, the
phase taken from the step program's node order), torch from `torch.profiler` kernel names.

| side | step ms (median) | tokens/s |
|---|---|---|
| Truestar before (attention lowered to its parts), CUDA graph | 334.6 | 12241 |
| **Truestar after (`attention_grad`), CUDA graph** | **305.4** | **13412** |
| Truestar after, plain calls | 306.1 | 13380 |
| eager PyTorch | 277.8 | 14744 |
| torch.compile | 263.0 | 15572 |

Step time against torch.compile: 1.27x before, **1.16x after**; against eager 1.20x before, 1.10x
after. The CUDA graph no longer matters at this size: the GPU is busy for the whole step.

GPU time per step by category (ms; "before" is the profile of the tree before this work, a
separate run on the same GPU type):

| category | Truestar before | Truestar after | torch.compile | eager |
|---|---|---|---|---|
| matmuls, forward and backward (Truestar contraction kernels, cuBLAS) | 235.3 | 177 to 185 (the score matmuls are gone) | 197.0 | 190.2 |
| attention forward | 10.4 (scores, softmax, product) | 7.3 to 7.5 (one online softmax kernel) | 5.3 | 4.7 |
| attention backward | spread over matmul, softmax backward and elementwise kernels | 33 to 46 (`attention_grad`, 6 calls) | 15.1 | 15.0 |
| elementwise and layout (RoPE, SwiGLU, residuals, copies) | 51.9 | about 35 (without `attention_grad`) | 14.5 | 39.6 |
| norms (RMSNorm forward and backward) | in elementwise and reductions | same | 10.7 | 2.0 |
| reductions of the backward (softmax backward, sums) | 13.1 | 3.3 to 3.4 | | |
| optimizer (AdamW, grad norm, non finite check) | 16.2 (376 launches) | 15.9 to 16.0 | 11.4 | 22.6 (11.3 kernels) |
| embedding gradient (`scatter_add`, fixed order) | 3.0 | 2.8 to 2.9 | 0.04 | 0.2 |
| GPU busy per step | 330.2 | 288.7 | 255.7 (kernel sum) | 277.3 (kernel sum) |

The profiler did not attribute torch's matmul kernels to forward or backward, so only the matmul
total is compared. Host: without a graph Truestar issues one call (about 1000 steps) in 349 ms
before and 293 ms after, equal to its GPU time, which is why the graph buys nothing here.

### Attention backward: `attention_grad`

The gradient pass lowered `attention` to a score matmul, the causal `where`, `softmax` and a
matmul, so the forward stored the `[B, H, T, T]` probabilities (33.5M floats,
134 MB per layer here) and the backward was two batched score sized matmuls, a softmax backward
and several full passes over score sized values. Now plain self attention (q, k, v and the output
of one shape, no explicit mask, causal or not, head dim at most 128) is kept whole: its forward is
the online softmax kernel and stores nothing score sized, and its gradient is one op,
`attention_grad(q, k, v, o, do)` giving dq, dk and dv stacked (`src/truestar/ir/attention_grad.py`,
`src/truestar/compiler/attention_bwd.py`). On CUDA it is three Truestar Triton kernels: row
statistics (each query row's log sum of exponentials and `rowsum(do * o)`), then dk and dv per key
block looping over the query blocks in increasing order, then dq per query block looping over the
key blocks. Every output element is written by one program and every sum runs in an order fixed
by the block table, which depends on the head dim and dtype only (no atomics, no autotuning, no
split), so the result has the same bits on every call. On the CPU the same passes run in float32
torch blocks. The reference is the definition in float64 (it does not read `o`, so a wrong forward
cannot vouch for its own gradient), and the op is region checked against it on its first run like
every library step. Masked attention, cross attention and grouped query attention keep the
lowering; `TRUESTAR_FUSED_ATTENTION_GRAD=0` restores it everywhere.

Transforms that look inside the op see its definition: `attention_grad` has a lowering to the
reference's formulas in IR ops, so forward mode (a Hessian of a model with attention is forward
over reverse) and a second reverse pass differentiate through it, and vmap batches it with one
rule (operands expanded along the batch dim, the stacked result permuted). The softmax and
gate invariant checks (`truestar.invariants`, docs/TRAIN_NUMERICS.md) instrument the lowered
attention backward; the fused op has no delta of its own to go stale and is region checked
against its float64 definition instead.

One layer (`scripts/bench_attention_grad.py`, L4, `[8, 16, 512, 64]`, causal, float32): 5.4 ms
(row statistics 0.85, dk and dv 2.1, dq 1.7) against 2.0 ms for torch's memory efficient SDPA
backward; relative error against float64 4.5e-7 to 6.3e-7 (torch 6.7e-7 to 9.7e-7). Inside the
step it costs more (33 to 46 ms for 6 layers against 32 from the micro benchmark), most likely
because the micro benchmark's 80 MB of operands sit partly in the L4's 48 MB L2 (not isolated).
The first block table spilled registers (64 x 64 float32 tiles for dk and dv): 48 ms per layer.
The table now uses 32 x 32 tiles and one stage for dk, dv and dq, sized for 64 KiB of shared
memory so that no GPU needs another table.

Tests (`tests/test_attention_grad.py`): the reference equals torch.autograd in float64 (1e-12);
the kept node gives the same float64 gradients as the lowering (1e-12); CPU blocks and CUDA kernels
are within 2e-6 of float64 for odd lengths (77, 130, 200) and head dims 40, 64, 80 and 128; the
CUDA result is bitwise repeatable; strided `[B, T, H, D]` views are read in place; bfloat16
operands are within 2e-2; a compiled decoder step with the op passes every float64 check on the
CPU and CUDA and matches torch float64 within 1e-5 over 3 SGD steps.

### Attention backward without score sized memory (2026-11-28)

The kernel above stored the score gradients of every head (`[B * H, T, T]`, up to 256 MiB per
call) so that the dq pass did one product per tile instead of three. That buffer is gone: dk and
dv per key block and dq per query block both recompute the probabilities from q, k, v and the row
log sum exp, still with every output written by one program in a fixed order (no atomics), so the
bits are the same on every call. 16 bit operands use larger tiles (64 x 128 for dk and dv, 128 x 64
for dq at head dim 64) with two pipeline stages where the GPU's shared memory holds them; the
stage count changes how loads overlap, never a sum's order, and the tests check the bits at 1 and
2 stages. `attention_grad(..., lse=)` takes the forward's natural log sum exp (`[.., H, T]`
float32, padded rows allowed, the value torch's SDPA kernels return) and then skips the pass over
the keys that recomputes it. The compiled step passes it: on CUDA the attention forward kernel
stores each query row's log sum exp as a second output and the backward reads it (docs/history/COMPILER_LOG.md,
The attention forward's log sum exp; `TRUESTAR_ATTENTION_LSE=0` turns it off).

The 16 bit table tuned for the kernels before (32 x 64 dk and dv tiles and three stages at head dim
64, with dq from stored score gradients) does not map onto these kernels and is not kept;
`scripts/sweep_attention_grad.py` sweeps the new ones (kv and q tiles at 1, 2 and 3
stages) and is queued for an idle GPU.

Measured: the backward's peak above its operands at `[2, 4, 512, 64]` float32 is 3.03 MiB (the
gradients and two float32 rows per head) against 11.08 MiB before (the 8 MiB of score gradients
on top). Tests (`tests/test_attention_grad.py`, `tests/test_xfmr_train_perf.py`): float32, bfloat16
and float16 within 2e-6, 2e-2 and 4e-3 of float64 with and without `lse`, for T 96 to 1024 and head
dims 64, 80 and 128, causal and not; bitwise repeatable; nothing score sized allocated.

Speed is not measured yet: `scripts/bench_attention_fwdbwd.py` times forward plus backward against
FlashAttention 2 (`fa2`, `fa2_det`), the three SDPA backends and the kernel before, S 1k to 16k,
head dims 64 and 128, bfloat16 and float16, causal and not, with peak memory
(`scripts/fairbench/fb_common.peak_memory`), float64 error on two heads and a bitwise repeat check.
Its rows are pending an idle GPU.

### Since then: two kernels, a stored schedule for float32, one tile table (2026-11-28, later)

The section above describes the first recompute kernels. What runs now (compiler/attention_bwd.py,
its module docstring has the full account):

* With the forward's log sum exp (what a compiled step passes): two kernels, `_bwd_q` (owns its
  query rows: delta, dq, and the two float32 rows for the second kernel) and `_bwd_kv` (owns its
  keys: dk, dv). Without it a row statistics kernel runs first; folding it into `_bwd_q` measured
  4% to 9% slower.
* float32 up to 4096 tokens takes a stored schedule: dk and dv per key block also write the score
  gradients of a group of heads to a workspace of at most 64 MiB, then dq is one product per tile.
  On the CUDA cores the two saved products cost more than reading `ds` back. Which schedule runs
  depends on the dtype and the sequence length only, never on the batch, the data or the GPU.
  16 bit operands keep recompute (stored measured 15% to 20% slower there).
* One tile table (`TILES`, a row per dtype and head dim bucket) for every GPU: a table per GPU
  class would give each class its own bits.

float32, stored against recompute at the shipped tiles (RTX 5070 Ti, H 16, D 64, interleaved sides;
PROVISIONAL: measured while the host recovered from the out of memory episode below, to be rerun):
stored wins every full mask row (1.52x to 1.59x with the forward's log sum exp at 256 to
4096 tokens) and every causal row up to 2048 tokens (1.10x to 1.57x); at 4096 causal recompute is 3%
faster (20.0 against 20.7 ms). The per mask choice (stored for full, recompute for causal) is not
taken: causal also wins with the stored schedule below 4096 tokens. Speed against SDPA is pending
the night run (commands in the sprint report).

### GPU memory of a step against PyTorch (2026-11-28)

GPT 2 small (124M params, 8 x 512 tokens) ran out of a 15 GiB T4 in Truestar (12+ GiB) where
PyTorch eager peaks at 5.3 to 6.1 GiB. The test model of `tests/test_train_memory.py` (2 layers,
width 256, vocabulary 32768, 8 x 128 tokens; float32, AdamW; RTX 5070 Ti, empty kernel cache;
MiB above what was allocated before the step was built, allocator statistics):

| | first call (checked) | warm calls | graph: capture | graph: replays | held between steps |
|---|---|---|---|---|---|
| PyTorch eager | 552 (whole run) | | | | |
| before (wt/trainint) | 7064 | 1118 | 1357 | 829 | 819 |
| after | 559 | 253 | 377 | 124 | 115 |

What held the memory and what changed:

1. The `[rows, vocab]` logits, their gradient and the float64 copies of both in every check: gone
   with `linear_cross_entropy` (below), in the program and in its reference.
2. The float64 checks of the first call ran on the GPU beside the program. Now a check runs there
   only when it fits under the peak the process already reached plus a headroom
   (`runtime.gpu_room`: 15% of that peak or `TRUESTAR_VERIFY_HEADROOM_MB`, default 512 MiB and
   64 MiB for a call that writes the caller's state, that is a training step), else on the CPU with
   the same math and verdicts. Inside a checked call the peak it measures against is the program's
   own (`runtime.room_anchor`): before, each check's headroom came on top of the peak the checks
   before it had raised, and the same step's cold first call reached 1771 MiB with the logits
   already gone (559 with the anchor, warm calls 253 either way).
3. 1.04 GiB of float64 check values stayed allocated after the first call in reference cycles: the
   first call now collects them when its checks were large.
4. The CUDA graph capture held two extra copies of the carried state: now one at a time.
5. (2026-11-29, G19) The comparison and the lean test of an output above 8M elements work a slice
   at a time on the output's own device (`verify.compare_chunked`, `bias._lean_test_chunked`): a few
   32 MB float64 slices instead of about eight float64 copies of the output in `compare_torch` and
   ten in `lean_test`. A kernel check whose whole float64 reference does not fit beside the program
   makes it a block at a time on the GPU (`verify.check_streamed`), where before the NumPy reference
   ran on the CPU (one check of the 124M GPT step ran past 20 minutes); a failing or undecided output
   still gets the whole check. A whole program check whose estimate is missing or raises counts as
   not fitting and runs on the CPU (TS1655); before, it took the GPU, where the Windows driver spills
   a run too big for the card into host memory instead of failing (18 GB on a 16 GB card).

Checks that move to the CPU must fit the host too. The float64 reference of attention on the CPU
held the whole score matrix several times (3.9x to 4.5x one `[B * H, T, T]` float64 value,
measured; 8 GiB per value at B 4, H 16, T 4096): a benchmark's first call checks reached 74 GB of
committed memory on a 31 GB machine. The CPU now evaluates attention and `attention_grad` in
blocks of query rows, as the GPU reference already did (`ir/reference.py`, `ir/attention_grad.py`;
the same float64 math per row). `scripts/bench_attention_fwdbwd.py` runs each case in its own
process under a host memory cap (`--cap-gb`) and prints each case's host peak.

Tests: `tests/test_train_memory.py` (empty cache; the step within 1.2x of eager's peak in the
checked first call, the plain calls and the graph capture; nothing of the checks held after the
first call; the anchor keeps a check's own peak from widening the next check's room),
`tests/test_attention_grad.py::test_cpu_references_hold_no_score_sized_value` (no product of
`[.., T, T]` on the CPU, results equal the unblocked rules in float64),
`test_triton_backward_workspace_is_bounded` (requested bytes: the allocator hands out whole cached
blocks when the rest is too small to split, so `memory_allocated` depended on the tests before it).

Not done from this list: a static arena served as the CUDA graph's pool, recompute emitted as graph
nodes, and a comparison of `memory_plan` against the allocator's reserved bytes.

### The head and its loss without the logits: `linear_cross_entropy` (2026-11-28)

A language model step ends in `linear` then cross entropy, and the `[rows, vocab]` logits are its
largest value by far. When the loss reads logits that come straight from a `linear` and nothing else
reads them, the loss emits one op (`train/losses.py`, `ir/fused_ce.py`, `compiler/fused_ce.py`):
`linear_cross_entropy(x [N, D], w [C, D], b or None, target [N]) -> loss` (with `grads=True`, also
dx, dw, db). The reverse pass turns the forward node into its `grads=True` form, so one pass over the
logits gives the loss and the gradients. CUDA walks the rows in blocks of `block_rows(C)` rows (16.8M
logits); every output element is written by one program per launch in a fixed order (no atomics),
so the bits repeat and a row's loss and dx do not depend on its batch. 16 bit operands: float32
logits and accumulators, the logits' gradient stored in 16 bits (float16 scaled by 256), the
declared 16 bit logits' overflow kept. float32 products run through cuBLAS where the program may use
it (TEMPORARY, to be replaced by the strict float32 GEMM); deterministic programs, 16 bit operands
and float64 always run Truestar's own kernels.

Default: `TRUESTAR_LINEAR_CROSS_ENTROPY` unset (or `1`) fuses every step, 16 bit logits included; `0`
never. For a few hours on 2026-11-28 16 bit logits kept the separate head by default (`[TS1492]`):
the bfloat16 AdamW llama step of `scripts/bench_train_amp.py` failed its end to end check (TS1480)
with the fused head although its gradients are closer to float64 than the separate head's on every
param. The derived bar of one near quantized output (AdamW's first update is close to lr times the
sign of the gradient) came out 10x tighter than its peers, because both directed rounding
evaluations kept the sign of a gradient element that cancels to noise. The mixed precision bars now
also take evaluations that round every 16 bit value to a random neighbour (they flip such a sign as
a different correct evaluation order does), and a root mean square bar per output refuses a small
error on every element that the wider largest element bar would pass
(`tests/test_train_amp_llama.py`, `tests/test_train_amp_compiled.py`).

PROVISIONAL (RTX 5070 Ti, default 2^24 logits per block, measured while the host recovered, to be
rerun): 4096 x 768 x 50304 bfloat16 1.05x torch's head plus loss at 252 MiB against 2358 MiB peak;
4096 x 1024 x 8192 bfloat16 1.27x at 144 against 384 MiB. float32 on our own kernels 0.53x and
0.58x (the CUDA core products), through cuBLAS 0.89x and 1.05x. Errors against float64: bfloat16 dx
4.5e-5 and 1.8e-4 against torch's 3.0e-3 and 2.9e-3; every row bitwise repeatable.

### CUDA graph replay of a step with an embedding

`CompiledTrainStep(graph=True)` could not capture any model with an embedding: the token id range
check read its flag on the host after the call, which a capture refuses
(`cudaErrorStreamCaptureUnsupported`). During a capture the flags are now copied to pinned host
memory inside the graph and read after each replay (one host sync per step, only when the program
has index checks), so an out of range id in a replayed step still raises with the op and the bad
index. Tested: replays equal plain calls bit for bit, and an id equal to the vocabulary size raises.

### Backward matmuls against cuBLAS

`scripts/bench_bwd_gemm.py`, the decoder's linear layers (N = 4096 tokens), each GEMM as a one op
program, float32, ms Truestar / cuBLAS:

| layer (M x K) | forward x W^T | dX = dY W | dW = dY^T x |
|---|---|---|---|
| attention projection 1024 x 1024 | 0.97 / 0.69 (1.41x) | 0.95 / 0.72 (1.31x) | 0.83 / 0.54 (1.52x) |
| gate, up 2816 x 1024 | 2.80 / 2.49 (1.12x) | 2.34 / 1.96 (1.20x) | 2.27 / 1.92 (1.18x) |
| down 1024 x 2816 | 2.95 / 2.63 (1.12x) | 2.62 / 2.39 (1.10x) | 2.26 / 1.94 (1.16x) |
| head 8192 x 1024 | 8.68 / 7.55 (1.15x) | 7.14 / 5.85 (1.22x) | 6.79 / 5.57 (1.22x) |

The transposed backward layouts are not worse than the forward one: Truestar reaches 9.0 to 10.4
TFLOP/s on dX and dW against 7.9 to 8.8 on the forward; cuBLAS 9.9 to 15.8. The gap is in the tile
kernels (largest on the 1024 x 1024 projection: 4096 x 1024 outputs are few tiles for 58 SMs),
which belong to the matmul tile work, so no backward specific layout handling was added.

### Second pass on the step (2026-11-25)

Measured on the PC's RTX 5070 Ti (shared with other agents; every number below is from a run that
started with the GPU at 0 to 2 % utilization, and runs that started on a busy GPU were thrown away:
they inflated single categories up to 18 times), batch 4 x 512 tokens, the same model and
`scripts/bench_train_llama.py`, `TRUESTAR_VERIFY=off` for the timing runs only (the float64 checks
ran in the tests). Before is db59544, after is this pass, in the same session: medians of 15 to 20
steps, two runs each.

| side | before | after |
|---|---|---|
| Truestar, plain calls | 61.8, 62.5 ms | 57.5, 57.6 ms |
| Truestar, CUDA graph | 60.2 ms | 55.8, 56.2 ms |
| torch.compile (same runs) | 49.5, 49.9 ms | 50.0, 50.4 ms |
| **Truestar / torch.compile** | **1.25** (graph 1.21) | **1.14 to 1.15** (graph 1.11) |

GPU time per step by category (ms, `--breakdown --breakdown-iters 3`; `attention_grad` counted as
attention backward):

| category | before | after | torch.compile |
|---|---|---|---|
| matmuls, forward and backward | 37.4 | 37.4 | 37.6 |
| attention forward | 1.61 | 1.61 | 1.25 |
| attention backward | 8.85 | 6.24 | 3.95 |
| elementwise, layout, norms, backward reductions | 6.26 | 4.90 | 2.67 |
| optimizer (AdamW, gradient norm, non finite check) | 5.35 | 5.28 | 3.56 |
| embedding gradient | 0.90 | 0.13 | 0.02 |
| GPU busy | 60.7 | 57.5 | 48.6 to 49.3 (kernel sum) |

What changed, in measured order:

* **Attention backward, dq from stored score gradients.** `_dkdv` already computes the score
  gradients `ds` for its key block; it now stores them (`[B*H, T, T]` in the operand dtype, each
  entry written once, only up to the diagonal when causal) and the dq pass is one product per tile
  (`ds k`) instead of three (scores, `do v^T`, `ds k`). Micro benchmark `[4, 16, 512, 64]`: dq 0.52 to
  0.08 ms, the whole backward 1.55 to 1.03 ms (torch 0.79 to 0.86). The result is the same bits as
  the recomputing pass (tested for causal and not, odd lengths, head dims 40, 64, 128). The
  workspace is used up to 256 MiB per call (`DS_WORKSPACE_MAX`); longer sequences keep the
  recomputing pass. The memory planner counts it, with the row statistics and the copies of
  operands it cannot read in place (`attention_bwd.workspace_bytes`), so planned peaks still equal
  measured ones.
* **Elementwise and layout.** `cat` and constant `full` are kernel rules now (`coverage_rules.py`,
  tried before the old steps, `TRUESTAR_KERNEL_CAT=0` restores them): the rotary embedding is one
  neg and one fused kernel, each slice gradient `cat(dy, zeros)` and their sum is one kernel, and
  26 fills a step are gone. A cheap elementwise value read by several kernels is computed again in
  each reader instead of stored (`Lowering._recomputable`: at most four elementwise ops over at most
  one operand of its own size, no contraction among the readers; GPU only,
  `TRUESTAR_RECOMPUTE_CHEAP=0` turns it off): RMSNorm's `x / rms` is no longer written in the
  forward and read back three times, SwiGLU's `silu(gate)` is no longer stored. A shared reduction
  is materialized before the elementwise chain over it, so that chain can be recomputed.
* **Embedding gradient.** The `scatter_add` of an embedding (dim 0, one id per source row) ran in
  4 programs, one lane per column walking all 4096 ids. It is now Truestar's counting sort of the
  ids (integer atomics for the counts, one program placing every source row in increasing order)
  and one program per output row summing its rows in that order: the same additions in the same
  order, so the same bits as the column walker (tested in float32 and float64, with repeats,
  negative ids and an out of range id). 0.90 to 0.13 ms. Its int32 workspace is in the memory plan.
* **Gradient norm and non finite check.** Every matrix gradient is reduced over its trailing dims
  then its leading dim (two kernels, fixed order) instead of one program over the whole matrix; no
  reshape, so a gradient stored transposed is not copied. 1.64 to 1.42 ms here; the AdamW update
  kernels themselves are 3.68 ms against 3.56 for torch's fused multi tensor kernel.

Bits: the attention backward and the embedding gradient are unchanged bit for bit. The fusion
changes move roundings (a value computed in its reader can be contracted differently), so a step's
bits differ from db59544's; they are the same on every run (tested: two compiles of the same step
give the same parameter hash) and every kernel is checked against float64 on its first call as
before. A small decoder (`--preset small`) trained 3 AdamW steps matches torch float64 within
7.4e-5 before and after (the program's reported max error, 9.3e-4, unchanged).

CUDA graphs (a reported TS800 refusal of the Llama step, a CPU tensor copied to the GPU each step):
not reproduced. The graphed side of this benchmark records and replays before and after this pass
(`--tools graph`), and `scripts/trainverify_bench.py` llama with AdamW and SGD replays its automatic
graph (2 replays each) and passes `graphed()` with AdamW. The failing command is needed to go further.

L4: one Modal run of the full benchmark at batch 8 was started and hit the 30 minute limit before it
printed (the float64 first call checks at batch 8 plus two compiles); no L4 numbers for this pass.

### Small kernels of the mixed precision step (2026-11-28)

A CUPTI profile of the bfloat16 AdamW step of this model (2 blocks, d512, 8 query and 2 KV heads,
SwiGLU 1408, vocabulary 4096, batch 8 x 256; one CUDA graph replay per step) against
`torch.compile(mode="max-autotune")` on the same GPU in the same process put the whole gap in
small kernels: 273 launches against 116 and 0.77 ms more kernel time, with matrix products,
attention and the AdamW update at parity or ahead. This pass works on the parts of that list
that are not the cross entropy (the largest single item, the two 50 MB casts around the loss, is
separate work).

What changed, by cause (the mechanisms are in docs/history/COMPILER_LOG.md, "View fusion, inline rounding and
kept values that share a kernel", and docs/KERNEL_IR.md, section 6a):

| part of the step | before | now |
|---|---|---|
| every pointwise kernel (casts, SwiGLU, rotary, RMSNorm scale, the updates) | 4096 elements per program, 16 per thread | 512 per program, 2 per thread: about a third of the time on these sizes |
| rotary, forward | `neg` stored for the `cat`; the keys' expand a torch copy, then a cast kernel | one kernel per tensor; the keys are rotated, expanded and cast by one kernel |
| rotary, backward | 4 kernels per tensor (two products stored for slices and rounding, a `neg`, the `cat` kernel) | one kernel per tensor |
| GQA repeat backward | a cast kernel, then a block reduction over 4 terms (21 us each) | the cast inside the sum; the sum written out term by term |
| SwiGLU | `silu` and the product, forward and backward: 4 kernels per block | `silu(gate) * up` in one kernel; the backward's two products in one kernel with two outputs |
| RMSNorm forward | one row program that computes the mean of squares and the scale; the backward computes the mean again | the same by default; with `TRUESTAR_ROW_FUSION=1` it also stores the mean as a row output (other bits, docs/COMPILER.md) |
| RMSNorm backward | 5 kernels and a cast | one kernel writes dx in float32 and in 16 bits; with `TRUESTAR_ROW_FUSION=1` the row sum it reads is computed inside it |
| gradient norm and non finite check | 69 kernels: per gradient row flags, flag, row sums, sum, then the chains | per matrix gradient one row program for both row values, then one kernel per distinct row count: 23 kernels |

Kernels in the plan (bfloat16 AdamW): 232 before this pass, 158 now (146 with
`TRUESTAR_ROW_FUSION=1`); the step keeps the unfused plan's bits by default.

Measured with the trainprof script (CUDA graph replay against `max-autotune` in the same process,
12 steps per side), one GPU lock, RTX 5070 Ti clock locked at 2400 MHz, runs interleaved
before, after, after with row fusion, after, before (2026-11-28):

| tree | kernels per step (profiler) | kernel time ms | step median ms | max-autotune ms | ratio |
|---|---|---|---|---|---|
| before (wt/trainint e9e9eae), 2 runs | 273 | 3.24 | 3.36, 3.44 | 2.47, 2.50 | 0.73x |
| this pass, default, 2 runs | 197 | 2.51 | 2.63, 2.62 | 2.47, 2.56 | 0.95x |
| this pass, `TRUESTAR_ROW_FUSION=1` | 185 | 2.48 | 2.61 | 2.50 | 0.96x |

max-autotune runs 116 kernels in 2.30 ms. The kernel time gap fell from 0.94 to 0.20 ms; most
of what is left is the cross entropy and its casts (separate work).

Not done in this pass:

* The owner's first choice for the monitoring, extra outputs of the update kernel, is built
  (`TRUESTAR_ROW_OUTPUTS=update`) and is slower than the default (docs/history/COMPILER_LOG.md): the update
  would have to run as a row program.
* The update kernel does not write the 16 bit copy of the new weight. The copy would be a new
  carried value of the step (every linear weight twice in the state, the checkpoint and the
  trainer), which is a change of the step's interface, not of a kernel; the 15 weight casts
  are part of the 0.155 ms of forward cast kernels in the profile.
* The values' expand for attention stays a torch copy: the attention backward reads the expanded
  tensor.
* The three fusions that put a row reduction into a kernel with other work are opt in: they
  change the reduction's bits (docs/history/COMPILER_LOG.md, Bits).

### Tried, measured, not shipped or not done

* `param_group=True` on this model: 209.5 against 199.7 ms without it (2 layer run): the gradient
  concatenation and the group's update kernels cost more than the 140 small launches saved.
* A fused AdamW update (one kernel reading p, g, m, v and writing p, m, v): not built. The update is
  three kernels per param (m, v, p), 16 ms against 11.4 for torch's fused multi tensor kernel on the
  L4 (that 16 includes the gradient norm and non finite check). On the RTX 5070 Ti at batch 4 the
  three update kernels take 3.68 ms against 3.56 for torch's whole fused step, so a multi output
  kernel (multi output kernels in the compiler's fusion, in place writes of several outputs in the
  memory planner, the runtime guard and graph capture) would save at most the norm and check passes,
  about 1.4 ms; not worth that change yet.
* Fused norm and softmax backward: after `attention_grad` the softmax backward is gone from the step
  and the RMSNorm backward is a few small reductions (3.4 ms of backward reductions in all). The
  measured remaining cost is the elementwise and layout kernels (RoPE and SwiGLU products and their
  backward, `cat` and `reshape` copies), about 35 ms against 14.5 for torch.compile, decided by the
  compiler's fusion (one output per kernel), not by a norm rule.
* H100: not run. `tools/modal_gpu.py` allows T4, L4, A10G and L40S and asks for the owner's yes
  before an A100 or H100.
* bfloat16: the kernels take bfloat16 operands (tested), but the bfloat16 training step belongs to
  the mixed precision work; only float32 steps were measured.

## Verified by default (2026-11-27): the noise verdict

**Policy (flagged for the owner).** The first call of a float32 training step (`update=`,
`donate=True`, `CompiledTrainStep`, `truestar.train_step`) is judged end to end by
`end_to_end="noise"`, the new default for such calls (`compile_program(end_to_end=...)`; `"derived"`
and `"bar"` keep the older rules, other dtypes keep `"derived"`). No opt in is needed, and
`accept_ill_conditioned` has no effect on such a call.

1. **The decisions of this run.** The region checks record the decision each float comparison
   (`gt`, `ge`, `lt`, `le`, `eq`, `ne`: relu and clamp masks), each `argmax` and `argmin` and, since
   2026-11-28, each window of a `max_pool2d_grad` took (the cell that gets the window's cotangent). The
   float64 reference is run taking those decisions (`ir.reference.run(overrides=)`, now on the GPU
   too), and records what float64 itself would have decided there.
2. **The noise floor.** The reference interpreter runs the same step again computing in float32
   (torch's float32 kernels, never the compiled ones; TF32 exactly when the program uses it),
   taking the same decisions. Its distance from the float64 replay is the rounding a correct float32
   implementation of this step shows on each output.
3. **Near ties.** A decision that went the other way than float64 is accepted only when its float64
   operands are within 8 times the largest deviation the float32 evaluation shows on their
   difference (relative to their rms); each is named in `cp.near_ties` and a TS783 warning
   (`NearTieWarning`) with the comparison, source line, element and float64 operands. A decision
   farther from a tie is refused ("not a near tie").
4. **The bar.** Each float output must be within `8 x` the float32 evaluation's distance, at least 32
   float32 roundings (`NOISE_FLOOR`, 1.9e-6, for an exact output such as a step counter), at most
   0.1. An output with fewer than 256 elements that is not computed from other outputs (the loss,
   the gradient norm) also gets the fixed bar as a floor: one evaluation is one draw of its noise,
   too few to measure, so its bar is never looser than the fixed bar it had before. Integer and bool
   outputs must match exactly.
5. **Outputs computed from other outputs.** Walking up from an output, every other output met is a
   cut. A new weight (`p - lr m / (sqrt(v) + eps)`) is judged on that part of the step, run in float64
   and in float32 from the compiled new moments, after the moments pass their own bars. AdamW's first
   update divides by `|g|`, so a cancelling gradient entry moves its weight by about `lr` either way in
   every correct run; judged from its moments, the new weight's bar is a few roundings, and one
   element 1% off is refused.

Nothing is loosened without a measured floor behind it: where the evaluation gives no number (an
op without a float32 path, a non finite distance) the fixed bar stays. The constants are
`truestar.compiler.runtime.NOISE_FACTOR`, `NOISE_FLOOR`, `NOISE_SMALL`, `NOISE_CAP`.

**Measured** (`scripts/refuse_sweep.py`, one process per case, the compiled cache record bypassed so
every case is verified afresh; `scripts/refuse_sweep_summary.py` counts). The language model of
`scripts/bench_train.py` (six TransformerEncoderLayer, d 256, relu, sequence 128, causal LM loss) on
the RTX 5070 Ti, CUDA float32; the benchmark MLP (1024, 2048, 2048, 1000, relu and gelu) on the CPU.
Faults are injected after the region checks, into the outputs: `elem` the largest element of a
weight's gradient state times 1.01, `elem_rms` the element nearest its rms times 1.01, `f16` and
`bf16` that state rounded to float16 or bfloat16, `kacc` one contraction kernel's result rounded to
bfloat16 inside the step.

| sweep | cases | before: false refusals | before: false passes | before: largest error accepted | after: false refusals | after: false passes | after: largest error accepted |
|---|---|---|---|---|---|---|---|
| LM, CUDA, correct steps: batch 8, 16, 32; seeds 0, 1, 2; SGD and AdamW | 18 | 0 | | 1.98 (AdamW, batch 8) | 0 | | 2.07e-6 |
| LM, CUDA, faults: batch 16, seeds 0 and 1, SGD and AdamW, five faults | 20 | | 2 (`f16` on SGD, both seeds) | | | 0 | |
| MLP, CPU, correct steps: batch 16, 64, 256; seeds 0, 1, 2; SGD and AdamW | 18 | 0 | | 2.8e-4 | 0 | | 4.2e-7 |
| MLP, CPU, faults: batch 64, seeds 0 and 1, SGD and AdamW, five faults | 20 | | 0 | | | 0 | |

"Before" is this tree before the change (the derived bound judged training steps); its LM batch 16
correct rows ran on a Modal L4 (the same verdicts), every other row on the hardware named above.
`kacc` is refused by the region check of its kernel in every row, before and after; the other
faults reach only the end to end check. After the change the LM steps adjudicated 0 to 3 relu mask
decisions per step as near ties (TS783), each within float32 noise of its tie.

Margin behind the factor 8: over every correct case, the largest error over its bar was
0.197 on the LM and 0.070 on the MLP (so a correct step sits at least 5 times below its bar); on outputs whose bar comes
from the evaluation and not the floor, the compiled error was at most about 2.3x the float32
evaluation's. The faults land 10 to 5000 times above their bars (`f16` on a gradient state 4.7e-4
against 1.0e-5).

**What this changes.** The stale claim that the LM at batch 16 is refused (Measured, above) no longer
holds on this tree: since the derived bound (2026-11-25) it passes, but by a bound that accepted
outputs up to 1.98 relative error from float64 on correct AdamW steps of the LM (judged against plain
float64, where a cancelling gradient flips its update) and passed a gradient stored in float16. The noise verdict passes the
same steps with a largest error of about 2e-6, adjudicating 1 or 2 relu masks per step as near ties,
and refuses the 16 bit faults. It runs no error model runs (two reference runs instead of about
ten); first call time was not measured on an idle GPU.

**Fair benchmark training rows and recipes, default verification** (`scripts/trainverify_bench.py`,
RTX 5070 Ti, verdicts only, no timing):

| config | plain | graph |
|---|---|---|
| MLP 1024, 4096, 4096, 1024, AdamW / SGD | pass / pass | pass / pass |
| TransformerEncoderLayer d 512, AdamW / SGD | pass / pass | pass / pass |
| resnet18 batch 32, AdamW / SGD | pass / pass (refused before 2026-11-28, see below) | pass / pass |

The compiled full fine tuning step of `scripts/bench_lora.py` on CUDA passes by default and trains
(docs/LORA.md); the cookbook training recipes (`examples/cookbook/deterministic_training.py`,
`memory_recompute.py`, compiled CPU executor) pass.

**resnet18: a max pool near tie, not the weight gradient sum (2026-11-28).** The table above read
"refused" for all four resnet18 rows until this date: `conv1.weight` momentum or first moment was
1.2e-4 from float64 against 8.3e-7 for the float32 evaluation, and the first reading blamed the
accuracy of the compiled weight gradient of `conv1`, a sum over 32 x 112 x 112 = 401408 terms per
weight. Measured, that reading was wrong:

| what was measured (SGD row, RTX 5070 Ti) | result |
|---|---|
| the compiled `conv2d_weight_grad` kernel against a float64 convolution gradient of the cotangent it was given | 5.3e-7 |
| the same op alone on the float64 cotangent rounded to float32: Truestar, torch | 4.6e-7, 1.1e-6 |
| the same op alone on random data: Truestar, torch | 1.3e-6, 1.2e-6 |
| max pool windows whose winning cell differs between the compiled run and float64 | 1 of 6422528 (`[16, 38, 3, 3]`: 0.38875179961 against 0.38875178414, 4.0e-8 apart, both 0.388751... in float32) |
| the `conv1.weight` gradient moved by that one window alone, everything else float64 | 6.1e-5 of its largest entry |

The sum is already blocked: each program adds slabs of K inside the contraction, the 112 row chunks
are stored as partial sums (`channels_last_splits`) and added in a fixed order, and it is as close to
float64 as torch's convolution gradient. What moved the gradient is one decision: `max_pool2d_grad`
sends the cotangent of a window to its first maximal cell, two cells of one window were within one
float32 rounding of each other, and the compiled forward and float64 picked different ones. The
weight gradient of `conv1` then gains one whole term `x[patch] * g` at another patch. The batch norm
gradients behind the same pool hardly move (the two cells hold nearly the same value, and those sums
weigh the cotangent by that value), which is why they looked clean.

**The fix: window winners are decisions.** In a call judged by the noise verdict, each
`max_pool2d_grad` records the cell every window chose in this run (`ir.reference.max_pool2d_taps` on
the input its region received). The float64 reference and the float32 evaluation are replayed
sending each cotangent to those cells (`overrides=`), and a window whose winner differs from the one
float64 would choose is adjudicated by rule 3 above, the same rule as a relu mask or an argmax: the
two cells' float64 values must be within 8 times the float32 noise on them, else the call is refused
("not a near tie"); each accepted one is in `cp.near_ties` and the TS783 warning. For a max pool
window, an argmax or an argmin the noise is the one of the cells that decision is taken among (its
window or slice), and the floor is 2^-24 of the larger of the two values or of the rms, whichever is
smaller: one region of large or ill conditioned values does not widen the band of the others, and
the band is never wider than the tensor wide one used before. The recorded cell is the reference
tie rule on the stored float32 input the pool gradient kernel read, not a value read from the
kernel; tests/test_pool_tie_verdict.py holds the kernel's routing to it bit for bit (ties, one step
ties, infinities, NaN, signed zeros), and the region check refuses other routing. A window with no winner (a NaN maximum) is never a near tie. The older rules
(`end_to_end="derived"`, `"bar"`) do not record winners.

After the change (verified afresh, the program record bypassed), the SGD row: 128 outputs, largest
error over its bar 0.31 (`layer3.0.conv1.weight` momentum 2.3e-6 against a bar of 7.6e-6);
`conv1.weight` momentum 7.0e-7 from the replay against 8.7e-7 for the float32 evaluation (0.8x);
13 decisions adjudicated, 12 relu masks (15 elements) and the one max pool window, 5.6e-8 of the
rms apart against a noise of 7.4e-6. Tests: `tests/test_pool_tie_verdict.py` (a winner changed on a
near tie is adjudicated; one changed far from a tie, a wrong output next to a near tie and a
cotangent sent to a cell that did not win are refused; the 401408 term sum against float64 and
bitwise run to run).

**The older rules adjudicate pool winners the same way (2026-11-28).** `end_to_end="derived"`,
`"bar"` and `"auto"` on a call that writes no state did not record winners. Their derived bound
models a tie as either outcome, so it accepted any changed winner its error model could reach: on
the test program a winner changed between cells 2^-20 apart (4 float32 steps of 3.0, nowhere near
float32 noise) passed in all three modes with the output 0.77 off float64, silently. Every verified
float32 call now records the winners, and the older rules run the same code as the noise verdict
before they judge (`_replay_decisions`, `_noise_flip`, `_refuse_far_flips`): a winner changed away
from a near tie is refused with the same message, one changed on a near tie is named
(`cp.near_ties`, TS783), and the float64 reference, the derivation and the float32 reference all
take this run's winners, so the outputs are judged against the replay and no longer waved through
by the tie model. The float32 evaluation that measures the noise runs only when a winner differs;
where it cannot run (an op without a float32 path) only a gap within 8 x 2^-24 of the rms counts
as a near tie. Other dtypes and `mixed=True` are unchanged (float32 noise says nothing about them).
The program records of the compile cache made under the old rule are not reused (their key changed),
and a record now keeps the near ties of the call that made it: a later call accepted from the
record names them again (before, such a call returned with `near_ties` empty and no TS783).
Tests: the "older rules" part of `tests/test_pool_tie_verdict.py`.

**Timing against the best baseline.** `scripts/trainverify_bench.py --time` now also times the same
model under `torch.compile(mode="max-autotune")` (same weights, loss, optimizer and clock, the
compilation before the warm up) and ends each row with `speedup_vs_best`, the faster of eager and
max-autotune over Truestar. No numbers yet: the timed pass runs at sprint end.

**Not done.** Inference calls (no `update=` or `donate=`) keep the older rules;
`end_to_end="noise"` applies the verdict to them on request. `max_pool2d` (the forward value)
needs no decision: the value of a near tie is the same either way. A max pool
gradient whose region computes its own input (the pool fused behind the kernel that produces its
input) records the winners of the region's float64 reference, as a fused relu mask does.

## Limits

* `attention_grad` has no gradient rule of its own: a second derivative through a kept attention
  (a Hessian vector product) is refused by name; set `TRUESTAR_FUSED_ATTENTION_GRAD=0` to
  differentiate the lowering twice.
* The reference interpreter path (`Trainer`) is unchanged; `CompiledTrainStep` is the compiled
  path and is not yet wired into `Trainer` (checkpoints, the NaN report and schedules are
  `Trainer` features).
* The three new ops (`cast`, `log_softmax`, `all_reduce`) are registered from `train/ops.py`
  through the IR registries, and their gradient rules are installed only during `truestar.train`
  gradient calls. `truestar.ir.grad` alone fails loudly on them. Folding them into `shapes.py`,
  `reference.py` and `grad_rules.py`, and giving them compiled kernels, is merge work; a compiler
  coverage test that enumerates `shapes.RULES` will see three more ops.
* The autocast policy is checked against torch on linear, relu and tanh. Its lists for conv,
  attention and the norms follow the measured CPU autocast behaviour but have no amp training test.
  CUDA's lists differ (softmax and the norms run in float32 there) and are a policy argument.
* `emulate_precision` treats every imported forward node as its own kernel and every gradient rule
  as one kernel. Fused forward kernels that PyTorch splits differently would round differently.
* Training mode batch norm, dropout and running statistics are not expressible (the importer
  takes inference graphs), so models are trained in their eval form. Dropout set to 0 is fine.
* Lion has no torch.optim reference; it is checked against the paper's algorithm in plain torch.
* The IR level `data_parallel=True` of `build_train_step` (above) still averages one flat bucket
  inside the program; the bucketed, overlapped and real GPU paths are the native step and the
  torch.nn pieces of Multi GPU. Every data parallel path needs the batch to split evenly across
  ranks and micro batches for the mean of means to equal the global mean. The native step checks
  it every step (TS1210, one small all gather of the row counts before any compute, so every
  replica raises the same error); the IR level step and the torch.nn pieces do not.
* Multi GPU: up to 4 GPUs in one machine (4 x A10G over PCIe) and 2 machines with one GPU each were run;
  no NVLink, no multi node NCCL; the native data parallel step refuses model state, random ops and
  float16 loss scaling (TS823); sharded state gathers parameters for the whole step, not per layer.
  Sharded state of the native step shards by whole tensors (shares are not equal) and keeps every
  parameter on every replica (no per layer gather); with sharded gradients it is bitwise the single
  device step with `canonical_norm=True`, which is not the default norm on compiled executors. The
  pipeline step is bitwise only on the reference executor, has one rank per stage and runs a non last
  stage's forward twice (Sharded state, Pipeline parallel).
* Checkpoints hold carried tensors and trainer counters, not data loader position or random state.

## Pain ledger mapping

| Row | How this serves it | Still open |
|---|---|---|
| P5 graph breaks and recompiles | A whole training step is one program; batch size changes never rebuild it (tested at batch 4, 1 and 7) | Control flow inside a step |
| P7 the trained artifact is the deployed artifact | The step program and the checkpoint are `.tsx` artifacts like the inference program | A compiled backend |
| P10 hangs with no attribution | The gradient all reduce runs under the collective recorder; a rank that runs out of data is named with the user's line | NCCL hangs, multi node |
| P39 real multi GPU training | Data parallel, tensor parallel and sharded state on 2 real T4s (NCCL) and across 2 machines (gloo), bitwise equal to one GPU on the same reduction tree, 1.76x on 2 T4s | More than 2 GPUs, NVLink, per layer parameter gathering |
| Never introduce #1, no silent fallback | Unsupported settings, ops without gradient rules and a mixed precision request on non float32 weights raise by name | |
| Never introduce #3, no silent wrong results of our own | Every optimizer, loss and the amp policy is compared with PyTorch, and breaking a rule fails the tests | Compiled kernels |
| Never introduce #6, no cryptic errors | A NaN names the first op, its source line and the step, and the step is not applied | |
