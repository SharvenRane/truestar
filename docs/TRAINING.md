# Training

How to train with Truestar today: the native training step, what it checks, mixed precision, memory,
several devices, and training a model imported from PyTorch. The step by step version is
[tutorials/train.md](tutorials/train.md); the dated measurements and design notes that used to fill
this page are in [history/TRAINING_LOG.md](history/TRAINING_LOG.md).

## The model in one paragraph

A training step is one program: forward, loss, backward, the non finite check, gradient clipping and
the optimizer update, with every piece of state (parameters, optimizer slots, step count, loss scale,
random key) an explicit input and output. No Python runs between its ops. The learning rate and the
random key are computed on the host from the step count, so a schedule never recompiles and step n
draws the same dropout masks after a resume and on any device. A compiled step's first call is checked
against Truestar's float64 reference before its result is used.

## Two ways in

| you have | use | page section |
|---|---|---|
| a model written with `truestar.nn` (or a layer of your own with `@nn.layer`) | `truestar.train_step` and `truestar.fit` | [The native step](#the-native-step) |
| a `torch.nn.Module` you want to train without rewriting it | `truestar.train.build_train_step` on an imported program | [Training an imported PyTorch model](#training-an-imported-pytorch-model) |
| a Hugging Face decoder | `truestar.models.from_pretrained` builds it natively, then the native step; adapters with `truestar.lora` | [tutorials/finetune.md](tutorials/finetune.md) |

## The native step

```python
import torch

import truestar
from truestar import Tensor, nn, optim

net = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 4))


@truestar.native
def loss(p: net.spec, x: Tensor["B", 16], y: Tensor["B", "i64"], training: bool = False) -> Tensor[()]:
    return nn.cross_entropy(net(p, x, training=training), y)


opt = optim.AdamW(lr=optim.warmup_cosine(1e-2, warmup=2, total=20), weight_decay=0.01)
step = truestar.train_step(loss, opt, clip=1.0, static={"training": True}, executor="cpu")
ts = step.init(net.init(seed=0))
x = torch.randn(32, 16)
ts, history = truestar.fit(step, ts, [(x, x[:, :4].argmax(-1))] * 20)
print(history[-1].loss, step.verification())
```

`train_step(loss_fn, optimizer, **options)` returns a `Step`; `step.init(params)` returns the
`TrainState`; `ts, r = step(ts, *batch)` runs one step and returns the new state and a `StepResult`
(`step`, `loss`, `grad_norm`, `lr`, `skipped`). `truestar.fit(step, ts, batches)` runs it over any
iterable and can checkpoint as it goes. The options:

| option | default | what it does |
|---|---|---|
| `executor` | `"reference"` | where the program runs: `"reference"` (float64 interpreter, exact and slow), `"cpu"`, `"cuda"`, `"cuda:bfloat16"`, or an executor object |
| `params` | `"p"` | the loss argument that holds the trained tree; a second tree argument is read only (LoRA's frozen base) |
| `state`, `static` | none | a loss argument holding model state (the loss then returns `(loss, new_state)`); values for static arguments such as `{"training": True}` |
| `clip`, `clip_norm_type`, `clip_value` | none, 2.0, none | global gradient norm clipping (2, 1 or inf), or clamping each entry |
| `precision`, `loss_scale` | `"f32"`, `"auto"` | `"bf16"` or `"f16"` autocast of linear, matmul, conv and attention; dynamic loss scaling for float16 |
| `accumulate` | 1 | split the batch into that many equal micro batches, one forward and backward each |
| `data_parallel`, `check_replicas`, `overlap` | none, 0, `"auto"` | a communicator over replicas; parameter fingerprint comparison every n steps (TS824); start each gradient bucket's sum from inside the backward pass (`"auto"`: only when the gradients fill two or more buckets) |
| `shard`, `shard_gradients`, `layers` | 0, False, none | shard optimizer state (1) or parameters too (2) by whole tensors; reduce scatter the gradients; gather one layer at a time with `shard=2` |
| `canonical_norm` | False | compute the clipping norm as each tensor's share combined in parameter order, the same tree on every executor and layout |

Saving: `step.save(path, ts)` and `ts = step.load(path)` hold parameters, optimizer slots and the step
count, and resume bit for bit. `nn.save_params(path, ts.params)` saves the weights alone as plain
safetensors. With sharded state, call `step.gather_state(ts)` on every rank and save on one.

Optimizers (`truestar.optim`): `SGD`, `Adam`, `AdamW`, `Lion`, `RMSprop`, `Adagrad`, `Adafactor`,
`Muon` (with a float64 orthogonality verdict), `EMA`, parameter groups. Schedules: `constant`,
`warmup_cosine`, `warmup_linear`, `step_decay`, `multistep`, `exponential`, `polynomial`,
`cosine_restarts`, `one_cycle`, or any function of the step number. Details: [OPTIM.md](OPTIM.md).

## What is checked, and when

* **The first call of each compiled program** runs next to the float64 reference interpreter
  (`TRUESTAR_VERIFY=first`, the default). Each output must be within a bar measured for this step: a
  float32 evaluation of the same step taking the same decisions sets the noise floor, and the bar is a
  small multiple of it (the noise verdict; constants `NOISE_FACTOR`, `NOISE_FLOOR`, `NOISE_CAP` in
  `truestar.compiler.runtime`). Outputs computed from other outputs (a new weight from its new
  moments) are judged on that part of the step. A program that fails is refused with its code, never
  returned. `step.verification()` reports the outcome.
* **Decisions near a tie.** A relu mask, a max pool winner, an argmax, a top k route or a stored rounding
  to bfloat16 or float16 (which grid neighbour it picked) that went the
  other way than float64 is accepted only when its operands are within float32 noise of each other;
  each one is named in a TS783 warning. Anything farther from a tie is refused.
* **After a restart.** A program loaded from the compile cache is checked against float64 again on
  its first call in the new process. Only the first call per process and shape is checked; later
  calls run unchecked. `TRUESTAR_VERIFY=all` checks every call (slow, for debugging).
* **Every step**: a non finite gradient skips the update (float16 with loss scaling) or stops with
  the first op that produced it, its source line and the step (`NonFiniteStep`).
* **Determinism.** The same inputs give the same bits on every run; sums run in a fixed order, and
  data parallel gradient sums follow a fixed bucket order on every rank.

## Mixed precision

`train_step(..., precision="bf16")` (or `"f16"`) autocasts linear, matmul, conv2d and attention to
16 bits; master weights, optimizer state and the loss stay float32, and gradients arrive in float32.
Float16 gets dynamic loss scaling with `torch.amp.GradScaler`'s defaults (a step with a non finite
gradient is skipped and the scale halved). The compiled step keeps every value in its declared dtype
and is judged against float64 with a bar for the declared precision (TS1480 when an output is beyond
it, with the output named). On CUDA its 16 bit convolution gradients run Truestar's implicit GEMM
kernels (compiler/conv_bwd.py: 16 bit operands, float32 accumulation, one rounding to the 16 bit
result, fixed order sums), each checked against float64 on its first call; with portable tensor
cores they keep the kernel rules, whose exact tensor core blocks give the same bits on every GPU.

With a bfloat16 policy over float32 params, `build_train_step` keeps each weight's bfloat16 copy as
carried state by default (`weight_copies=None`; TRUESTAR_WEIGHT_COPIES=0 turns it off; float16 only
with `weight_copies=True`; not with bfloat16_sr weights, a param group or a data parallel average): the forward reads the copy, and the
update writes the next copy from the new weight in the same kernel, over the old copy's buffer. The
forward's casts go away and every value keeps its bits.

## Memory

* `accumulate=k` runs k micro batches per update, one forward and backward each.
* `truestar.ops.checkpoint(fn, ...)` recomputes `fn`'s intermediates in the backward pass instead of
  keeping them ([cookbook/memory_recompute.md](cookbook/memory_recompute.md)).
* A language model head followed by cross entropy is fused into one op that never materializes the
  `[rows, vocab]` logits (always; `ir.fused_ce.LINEAR = False` turns it off for timing).
* `shard=1` and `shard=2` spread optimizer state and parameters over data parallel replicas.
* The first call's float64 checks fit beside the program: large outputs are compared and lean tested
  a slice at a time, a kernel check whose whole reference does not fit streams it on the GPU, and a
  whole program check without an estimate runs on the CPU (TS1655 names why).

## Several devices

Data parallel: one process per device, joined by torch.distributed (NCCL between GPUs on Linux, gloo
on CPU, on Windows and across machines).

```python
from truestar.parallel.devices import join_from_env

comm = join_from_env(device="cuda")            # reads RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT
step = truestar.train_step(loss, opt, clip=1.0, executor="cuda", data_parallel=comm, check_replicas=100)
ts, r = step(ts, x_of_this_rank, y_of_this_rank)
```

Over two replicas the fixed order sum is the backend's own in place all reduce (float32, float64 and
integers: one addition per entry, the same bits as the rank order sum); three or more replicas and
16 bit floats use the all to all path. With one micro batch per replica, W replicas are bitwise one device with `accumulate=W`; the CPU
version of that check is [tutorials/distributed.md](tutorials/distributed.md). `join_from_env` lists
every missing launcher variable in one TS828 error before opening a socket.

Refused, because the result would no longer be the single device step: model state per replica (batch
norm statistics), random ops, float16 loss scaling and a batch that does not split into equal micro
batches (TS823), and replicas holding different row counts (TS1210).

Also available: sharded state (`shard=1`, `shard=2`, `shard_gradients=True`, bitwise the single
device step with `canonical_norm=True`, which measures equal to the default norm on the compiled CPU and
CUDA executors: tests/test_sharded_step.py, tests/test_norm_layouts.py); pipeline parallel with `truestar.pipeline_step(loss, stages,
optimizer, comm, micro_batches=...)`, one rank per stage, `"1f1b"` or `"zero_bubble"` schedules; and
`truestar parallel`, which checks a tensor or data parallel layout against the single device step on
simulated ranks ([PARALLEL.md](PARALLEL.md)).

## Training an imported PyTorch model

`truestar.train` builds the same kind of step from a program imported from a `torch.nn.Module`
(through `torch.export`), with losses and optimizers that mirror PyTorch's:

```python
import copy

import torch
from torch.export import Dim

from truestar import ir, train as T

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).eval()
x = torch.randn(8, 16)
loader = [(torch.randn(8, 16), torch.randint(0, 4, (8,))) for _ in range(5)]   # your DataLoader

prog = ir.import_module(copy.deepcopy(model), (x,), dynamic_shapes=({0: Dim("B", max=64)},))
step = T.build_train_step(prog, T.CrossEntropy(label_smoothing=0.1), T.AdamW(3e-4, weight_decay=0.1),
                          params=model, clip_grad_norm=1.0)
trainer = T.Trainer(step, lr=T.WarmupCosine(3e-4, warmup_steps=100, total_steps=10_000), log_every=50)
for xb, yb in loader:
    trainer.train_step(xb, yb)
trainer.save("run.tstar")
```

Losses: `MSE`, `CrossEntropy(label_smoothing, reduction, ignore_index)`, `CausalLM`. Optimizers:
`SGD`, `Adam`, `AdamW`, `Lion`. Mixed precision: `amp=T.AutocastPolicy.cuda(torch.bfloat16)` (batch norm of a 16 bit input computes in float32 and stores a 16 bit result, as torch.autocast on CUDA; TRUESTAR_BN_LOW_RESULT=0 keeps it float32).
`truestar.train.compiled.CompiledTrainStep(step, "cuda", graph=True, repeat=N)` runs N steps per call;
with `graph=True` the N steps are recorded in one CUDA graph, so a call is one replay with no Python
per step. Each step launches the kernels of a single step, so N steps of one call have the bits of N
calls of a `repeat=1` step (the capture check compares its first replay with N plain steps). A batch
tensor with the step's own rank is read by every step; one with a leading dim of N gives step k its
slice `[k]`; `lr` is a float or N values; a call returns the last step's loss, grad norm and flag.
`truestar.train.compiled.CompiledTrainStep(step, "cuda")` runs the step compiled; `Trainer` runs it on
the reference interpreter by default (`executor=CompiledExecutor("cpu")` runs it compiled) and adds checkpoints with the loader position (`trainer.save("run.tstar",
loader=loader)`), schedules and the NaN report. The importer takes inference graphs, so training mode
batch norm and dropout are not expressible on this path: train the model in its eval form, or port it
to `truestar.nn` ([PORTING.md](PORTING.md)).

## Attention backward visit order

The compiled attention backward is deterministic without serializing anything: on its recompute
schedule (16 bit operands, and float32 past the stored schedule) one kernel owns each query block and
writes its dq, a second owns each key block and writes its dk and dv, and each recomputes the
probabilities it needs (seven tile products per pair of tiles). Deterministic backwards that use one
kernel instead (five products) add each key block's dq share with atomics in arrival order, which is
not reproducible, or in a fixed order that makes programs wait; reordering their visits shortens the
waits (DASH, ICLR 2026, up to 1.28x over such a backward).

`TRUESTAR_ATTENTION_BWD_ORDER=onepass` (opt in; default `two`) runs that single kernel with an
order of its own: each program owns one or two key blocks, walks the query tiles upward, and adds a
tile's dq share to a float32 workspace when that tile's turn counter says every smaller key block has
added its share. Programs launch key block major with the batch row fastest, so key block n starts
after block n - 1 and reaches every shared tile later; a program only ever waits for one that started
first. The tiles are chosen so every sum keeps the two kernel order's sequence: each dk and dv entry
walks the queries in steps of the dk and dv kernel, each dq entry adds the key blocks of the dq
kernel's step in increasing order.

Contract (tests/test_attention_bwd_order.py): bitwise the same on every run (ten runs at
[4, 16, 1024, 64]); dk and dv bitwise the default's; dq bitwise the default's for bfloat16, float16
and IEEE float32 products (checked at head dims 64 and 128, causal and full, with and without the
forward's log sum exp, sequences that are not a multiple of a tile); under float32 x3 products dq
takes other bits within the float64 bar. Every launch setting tried (2, 4 or 8 warps, 1 to 3 stages,
one or two key blocks per program) gave the default's bits. The workspace adds B x H x T x 64 or 128
float32 values plus one counter per query tile (``workspace_bytes``).

Measured on the RTX 5070 Ti (2026-12-07, bfloat16 and float16, with the forward's log sum exp; dev measurement, result file not published yet):
the one pass order is **slower**, 0.68x to 0.89x of the default (default against one pass: causal [8, 16, 1024, 64] 0.94 ms
against 1.12; full 1.60 against 2.36; [2, 16, 4096, 64] causal 3.22 against 3.62), at every launch
setting. With the turn waits removed (a diagnostic build, not reproducible) it is no faster, so the
cost is the single kernel's register pressure and its dq workspace traffic, not waiting: the two
saved tile products per pair are cheaper to recompute on this GPU than to trade for a read and a
write of a float32 dq tile. The default stays `two`; the one pass order is kept for GPUs with more
tensor throughput per byte of L2 bandwidth, where it is owed a measurement.

## Codes you may meet

| code | meaning | first thing to try |
|---|---|---|
| TS762 | an optimizer, clipping, precision or executor setting is invalid | the message lists the accepted values |
| TS783 | a verified call took a decision at a near tie (warning) | nothing; the decision and its numbers are in `cp.near_ties` |
| TS823 | a data parallel step asked for something that would differ from one device | remove the named feature, or train on one device |
| TS824 | a replica's parameters drifted from the others | the message names the first tensor; check that every rank runs the same code and data split |
| TS826 | sharding options that do not go together | the message names the setting |
| TS1210 | replicas hold different row counts | pad or drop rows so every replica gets the same count |
| TS1480 | a mixed precision output is beyond the bar for its declared precision | `truestar explain TS1480` |

Every code with its fix: [ERRORS.md](ERRORS.md).

## Limits

* Several GPUs: up to 4 in one machine, and data parallel over NCCL across 8 machines with one L4 each
  (NCCL over TCP sockets, one parameter hash at W 1, 2, 4 and 8), have been run; no NVLink run yet.
* Sharded state shards whole tensors, so shares are uneven (the largest tensor sets the largest
  share). The pipeline step is bitwise only on the reference executor and runs a non last stage's
  forward twice.
* `attention_grad` has no gradient rule of its own, so a second derivative through attention is
  refused by name.
* On the imported path, training mode batch norm and dropout are not expressible, and the IR level
  `data_parallel=True` averages one flat bucket inside the program (the bucketed, overlapped path is
  the native step).

Measurements (speed against torch.compile, memory against PyTorch, scaling on 4 A10G, the T4 runs)
and the design history: [history/TRAINING_LOG.md](history/TRAINING_LOG.md).
