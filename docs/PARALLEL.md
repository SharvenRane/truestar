# Parallel layouts, real ranks and bitwise tensor parallel

A parallel layout can train a different model than one device does and raise no error: the loss falls,
only worse. A gradient divided twice, a missing all reduce, a bias added on every rank or a clipping
norm taken on one shard all look like a normal run. Truestar checks this at three levels, and this
page says which to use:

| you want to know | use | what you get |
|---|---|---|
| does my layout and plan compute the single device step? | `truestar parallel` or `parallel_check` | the module or collective that differs, in one step |
| does it still hold on real GPUs and real collectives? | the same command with `--ranks devices` | the same report with each rank's host, device and backend |
| can I train data parallel and match one device bit for bit? | `truestar.train_step(..., data_parallel=comm)` | a step bitwise equal to one process with `accumulate` set to the world size |
| can a tensor parallel float32 step match one device bit for bit? | `truestar.parallel.tree.tree_check` | bitwise equality of loss, outputs, gradients and updated weights |

The dated measurements, design notes and benchmark tables that used to fill this page are in
[history/PARALLEL_LOG.md](history/PARALLEL_LOG.md). The API page is [api/truestar_parallel.md](api/truestar_parallel.md)
and the training step options are in [TRAINING.md](TRAINING.md).

## Check a layout: `truestar parallel`

```
truestar parallel examples/parallel_model.py --layout tp=2,dp=2,ga=2,sp=1
truestar parallel model.py --layout tp=2,dp=2 --optimizer adamw --clip 1.0 --format agent
truestar parallel model.py --layout tp=2 --ranks gloo        # one CPU process per rank
```

The command runs one training step twice, in float64: as the single device program, and under the
layout on ranks. It compares every module output, the loss, every gradient and every updated weight
in a fixed order, so the first difference names its own cause. A correct layout differs from the
single device run only by the order of its sums, about 1e-16 relative, so one threshold (`TOL`, 1e-9)
separates a layout bug from noise without a calibration run.

Exit codes: 0 the layout computes the single device step, 1 a finding, 2 a usage error (TS680).

```python
import torch
from torch import nn

from truestar.parallel import parallel_check

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
x = torch.randn(8, 8)
r = parallel_check(model, x, "tp=2,dp=2", plan={"0": "column", "2": "row"})
print(r.to_text())
assert r.status == "ok" and r.worst and max(r.worst.values()) < 1e-9
doc = r.to_agent()          # the same result as a JSON document (see AGENT_INTERFACE.md)
```

The report has `status` ("ok" or "divergent"), `codes`, `first()` (the first finding), `findings`
(each with `code`, `message`, `module`, `collective`, `error`), the two losses, `worst` errors per
stage and `timings`. The model must return one tensor that the loss reads and every input must carry
the batch as dim 0.

### The model file

`truestar parallel model.py` reads the file as `truestar check` does (`get_model()`, `get_inputs()`),
plus three optional functions:

| function | default | meaning |
|---|---|---|
| `get_targets()` | a fixed random target of the output's shape | the targets |
| `get_loss()` | `truestar.parallel.MSE()` | an object with `sum(out, target)` and `count(target)`; `CrossEntropy(ignore_index=-100)` is built in |
| `get_parallel_plan(layout)` | the automatic plan | module name to style |

`get_kwargs()` is refused (TS021). `examples/parallel_model.py` is a small transformer that uses all of them.

### Options

| option | default | meaning |
|---|---|---|
| `--layout` | required | `tp=N,dp=N,ga=N,sp=0` or `1`, `pp=N`, and `shard=0`, `1` or `2` (needs dp of 2 or more) |
| `--optimizer`, `--lr`, `--clip` | `sgd`, 0.1, 0 | `sgd` or `adamw`; clip to this global norm, 0 is off |
| `--ranks` | `threads` | `threads` (one process), `gloo` (one CPU process per rank) or `devices` (one process per real device) |
| `--device` | `cuda` | with `--ranks devices`: a GPU per rank, or `cpu` processes |
| `--backend` | `auto` | `auto`, `nccl` or `gloo` |
| `--order` | `fixed` | sums over ranks: `fixed` (rank order, bitwise reproducible) or `native` (the backend's all reduce) |
| `--bucket-mb`, `--no-overlap` | 25, off | gradient bucket size, and reducing the buckets after the backward pass instead of during it |
| `--dist-master`, `--dist-world`, `--dist-rank` | none | spread real ranks over machines (below) |
| `--inject FAULT` | none | switch in one known bug (below); repeatable |
| `--timeout` | 60 | seconds a collective may wait |
| `--json-out PATH`, `--format` | none, `text` | write the agent JSON; `--format agent` prints it |

`parallel_check(model, inputs, layout, ...)` takes the same settings as keywords (`optimizer`, `lr`,
`clip`, `faults`, `ranks`, `device`, `backend`, `order`, `sync`, `dist`, `timeout`). `ranks="gloo"` and
`ranks="devices"` start new processes that build the model from its file, so they need
`model_file=`. A layout text is parsed by `parse_layout`; a layout that cannot run raises
`LayoutError` (TS680).

## Layouts and plans

`tp` tensor parallel ranks, `dp` data parallel replicas, `ga` micro batches per replica, `sp` sequence
parallel, `pp` pipeline stages, `shard` sharded state. The world size is `tp * dp * pp`; ranks are
numbered tp first (rank = (dp rank * pp + stage) * tp + tp rank). A layout is capped at 16 ranks, and
`sp=1` needs `tp` of 2 or more. The batch must divide by `dp * ga` and, with `sp=1`, the sequence (dim 1,
or `seq_dim=`) by `tp`.

A plan maps module names to a style:

| style | what each tp rank holds and does |
|---|---|
| `column` | a slice of the Linear's output features; its input gradient is summed over tp in backward |
| `column:K` | the same for a weight fused from K equal parts (gate and up, q k v): each part is sliced separately |
| `row` | a slice of the input features; partial outputs are summed over tp and the bias is added once after the sum |
| `scatter` | with sp: the output is split along the sequence (the residual stream enters the sequence parallel region) |
| `gather` | with sp: the output is gathered along the sequence (the stream leaves it) |
| unnamed | replicated: every tp rank holds the whole module |

With `sp=1` a column layer all gathers its input along the sequence and a row layer reduce scatters its
output; the plan must mark one `scatter` and one `gather`. Weights that run on a sequence piece (norms,
row biases) get partial gradients, which the step sums over tp.

Without a plan, only unambiguous MLP pairs are split: two `nn.Linear` leaves of the same parent,
consecutive among the leaves that own parameters, where the first widens and the second takes exactly
that width back. Square projections (attention q, k, v and out) are never guessed, because a wrong plan
made by Truestar would be a false alarm; name them in `get_parallel_plan`. `auto_plan(model, inputs, tp)`
shows what it would pick.

Pipeline stages: `pp` above 1 cuts the children of an `nn.Sequential` into contiguous stages and runs the
`ga` micro batches on the schedule of `truestar.pipeline_step`, with `dp` replicas of every stage.

```python
import torch
from torch import nn

from truestar.parallel import parallel_check

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
r = parallel_check(model, torch.randn(8, 8), "pp=2,ga=2")
print(r.layout.text(), r.status)
assert r.status == "ok"
```

## Injected faults

`--inject NAME` (or `faults=[...]`) switches one known bug into the layout arm so the report can be seen
on a known cause. The names are the keys of `truestar.parallel.FAULTS`.

| fault | the bug | first finding |
|---|---|---|
| `dp_sum_of_means` | each replica divides by its own count and the sum runs over dp | TS682 |
| `dp_average_twice` | the gradient sum averages over dp on top of the global count | TS683 |
| `ga_divided_twice` | accumulated gradients divided by ga again | TS683 |
| `ga_mean_of_means` | per micro batch means with unequal counts | TS682 |
| `missing_tp_sync` | sequence parallel norm gradients not summed over tp | TS684 |
| `column_input_grad_not_reduced` | a column layer's input gradient not summed over tp | TS685 |
| `row_bias_every_rank` | the row bias added on every rank before the sum | TS681 |
| `fused_split_as_block` | a fused weight split as one block | TS681 |
| `row_split_dim0` | a row weight split on the wrong dim | TS689 |
| `clip_local_norm` | clipping by the local shard norm | TS687 |
| `shard_stale_params` | with `shard`, the parameter all gather after the update left out | TS687 |
| `pp_input_grad_dropped` | with `pp`, a stage sends zeros back | TS685 |

When dp and ga are equal in the layout, a gradient scale fault is reported as "1/dp or 1/ga" with both
causes, never as one of them chosen at random. With `pp`, the faults allowed are
`pp_input_grad_dropped`, `dp_sum_of_means`, `dp_average_twice`, `ga_divided_twice`, `ga_mean_of_means`
and `clip_local_norm`. The fault model is Truestar's own runtime with one rule broken, not the code of
the frameworks whose issues describe the same class. The measured detection table is in the
[history page](history/PARALLEL_LOG.md).

```python
import torch
from torch import nn

from truestar.parallel import parallel_check

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
r = parallel_check(model, torch.randn(8, 8), "tp=2,dp=2", plan={"0": "column", "2": "row"},
                   faults=["dp_average_twice"])
f = r.first()
print(f.code, f.message)
assert r.status == "divergent" and f.code == "TS683"
```

## Real ranks: `--ranks devices`

```
truestar parallel examples/parallel_model.py --layout tp=2,ga=2,sp=1 --ranks devices        # one GPU per rank
truestar parallel examples/parallel_model.py --layout dp=2,shard=2 --ranks devices --order native
truestar parallel examples/parallel_model.py --layout dp=2 --ranks devices --device cpu    # CPU processes
# two machines: the same command on both, rank 0 listens on the port
truestar parallel examples/parallel_model.py --layout dp=2 --ranks devices --dist-master 192.0.2.10:29515 --dist-world 2 --dist-rank 0
truestar parallel examples/parallel_model.py --layout dp=2 --ranks devices --dist-master 192.0.2.10:29515 --dist-world 2 --dist-rank 1
```

With `threads` and `gloo` the arithmetic of the layout is real and an interconnect is not, and the report
carries TS690. With `devices` every rank is its own process on its own device, joined by
`torch.distributed` (NCCL between GPUs on Linux, gloo elsewhere), the collectives are real, and the
report carries TS820 with each rank's host, device, GPU model and backend. Both arms stay float64 and the
threshold stays 1e-9. Every finding, code and fault above holds unchanged.

* **Sum order.** `--order fixed` adds each element's pieces in rank order, so the result is bitwise the
  same on every rank and every run. `--order native` uses the backend's all reduce: with 2 ranks it equals
  the fixed order bitwise, with 3 or more NCCL's association can differ, and ranks on different GPU models
  can round differently; the report then adds TS825 (a warning).
* **Gradient buckets.** The dp gradient sum is cut into buckets (`--bucket-mb`, default 25) that start
  during the backward pass, in the same order on every rank. `--no-overlap` sums after the backward pass.
* **Sharded state.** `shard=1` shards optimizer state over the dp replicas (gradients reduce scattered,
  updated slices all gathered); `shard=2` also keeps only a slice of the parameters between steps. Both
  need `dp` of 2 or more.
* **Starting ranks.** Locally one process per GPU; asking for more ranks than GPUs is TS821 (two ranks never
  share a GPU). Across machines, `--dist-master HOST:PORT`, `--dist-world` and `--dist-rank` go together
  with `--ranks devices`; rank 0 sends the weights and the batch, gathers every rank's record and writes the
  report, and the others print a short note. A rendezvous that does not complete is TS822. With gloo the
  interface that routes to rank 0 is pinned (`GLOO_SOCKET_IFNAME`, which needs psutil, unless you set it).
* **Pipeline ranks.** `pp` with real ranks runs only with `--device cpu` on one machine, and runs the native
  `pipeline_step` through the torch.nn bridge; faults are not injected there.

## Native data parallel

Training itself needs no layout check: `truestar.train_step` takes a communicator, and with one micro batch
per replica, W replicas are bitwise one device with `accumulate=W`. Each process passes its own rows.

```python
import truestar
from truestar.parallel.devices import join_from_env

comm = join_from_env(device="cuda")            # reads RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT, LOCAL_RANK
step = truestar.train_step(loss, opt, clip=1.0, executor="cuda", data_parallel=comm, check_replicas=100)
ts, r = step(ts, x_of_this_rank, y_of_this_rank)
```

`loss` and `opt` are the native loss and optimizer of [TRAINING.md](TRAINING.md). The options that matter
for several devices:

| option | default | meaning |
|---|---|---|
| `data_parallel` | none | the communicator; `join_from_env(device=, backend=, timeout=, order=)` builds one |
| `bucket_bytes`, `overlap` | 25 MiB, True | the gradient bucket size; start each bucket's sum from inside the backward pass |
| `check_replicas` | 0 | every n steps compare parameter fingerprints across ranks (TS824) |
| `shard`, `shard_gradients`, `layers` | 0, False, none | sharded optimizer state, parameters and gradients; see TRAINING.md |
| `accumulate` | 1 | micro batches per replica |

`join_from_env` reads `TRUESTAR_MASTER` or `MASTER_ADDR` and `MASTER_PORT`, `TRUESTAR_RANK` or `RANK`,
`TRUESTAR_WORLD` or `WORLD_SIZE`, and optionally `LOCAL_RANK` (which picks the GPU). It checks all of them
before opening a socket and names every problem in one TS828 error:

```python
from truestar.parallel.devices import ProcessGroupEnvError, env_rank

print(env_rank({"RANK": "1", "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500"}))
try:
    env_rank({"RANK": "5", "WORLD_SIZE": "2"})
except ProcessGroupEnvError as e:
    print(e)
    assert "TS828" in str(e)
```

A runnable two process version on a CPU, with the bitwise comparison to one process, is
[tutorials/distributed.md](tutorials/distributed.md). The step refuses what would make it differ from the
single device step: model state per replica such as batch norm statistics, random ops, float16 loss
scaling and a batch that does not split into equal micro batches (TS823), and replicas holding different
row counts (TS1210). Measured throughput against torch DDP and FSDP2 on CPU gloo and on 2 x T4 is in the
[history page](history/PARALLEL_LOG.md) (Native step data parallel throughput, dated 2026-11-28); on that
MLP, two GPUs were slower than one for every arm, so read the rows as a correctness record, not a speed claim.

## Order free gradient all reduce (opt in, 2026-12-05)

The default gradient sum over data parallel replicas adds each element's pieces in rank order. That
is bitwise the same on every rank and every run, and bitwise one device with `accumulate=W` when each
replica holds one micro batch. It is not the same at another world size once a replica accumulates
more than one micro batch: one rank computes `((g0 + g1) + g2) + g3`, two ranks `(g0 + g1) + (g2 + g3)`.
The order free all reduce removes that dependence. Code: `src/truestar/parallel/gridsum.py`; tests:
`tests/test_gridsum.py`.

**How.** Per element of a bucket:

1. Each rank takes the largest exponent field among its finite summands for that element (one byte),
   and one MAX all reduce gives the anchor of the whole sum. A maximum is exact, so the anchor does
   not depend on any order.
2. Each rank writes every summand as an int64 integer on the anchor's grid (39 bits below the top of
   that element's range, round half to even, as in [ORDER_FREE_SUM.md](ORDER_FREE_SUM.md)) and adds its
   own integers.
3. One int64 SUM all reduce. Integer addition is associative, so the total is the same integer for
   any world size, arrival order, chunking or algorithm.
4. One rounding back to float32.

The anchor is per element, not per bucket. A per bucket anchor would cost 8 bytes per element instead
of 9, but every element would keep 39 bits below the bucket's largest gradient, not its own: a bias
gradient of 1e-8 in a bucket holding a 1e3 gradient would keep about 2 bits (the grid step is
2**-29), and anything below about 2**-40 of the bucket maximum would become zero. That is worse than the float32 sum it replaces. With
a per element anchor each element keeps 39 bits below its own largest summand, the result is
`ordersum.order_free_sum` of the stacked summands along the rank axis bit for bit, and bucket splits
cannot matter at all.

**What it equals.** It is a new sum, not the default's: the rank order float sum rounds after every
addition, this one rounds once. So it is opt in, and the default bits are unchanged (making it the
default is an owner decision). Against the exact sum the error is at most `N * 2**(L - 1)` from the
grid, `2**L <= 2 * max|g| * 2**-39` with `max|g|` the largest summand of that element and `N` the number of
summands over all ranks, plus half an ulp of the float32 result (a second rounding only when the
result is subnormal). `gridsum.error_bound` returns the first part; `test_error_bound_against_the_exact_sum`
checks every element against exact rational sums. The rank order float32 sum is only guaranteed
`(N - 1) * 2**-24 * sum|g|`.

**Headroom.** Every grid integer is at most `GRID_TOP = 2**39 - 2**15`, and `SUMMAND_LIMIT = 2**24 - 1`
summands times `GRID_TOP` stays below `2**63`, so the int64 total is exact. The count of summands
rides in the same int64 all reduce; above `SUMMAND_LIMIT` every rank refuses with TS1088 after the
sum (all ranks see the same count, so none waits). A total that may have wrapped is never returned and
nothing is clipped. The lemma is T11 in [PROOFS.md](PROOFS.md) (`proofs/lean/TruestarProofs/Headroom.lean`,
instantiated at the constants of gridsum.py; written in Lean, its `lake build` is owed, OWED_GPU.md),
and `tests/test_gridsum.py` checks it on the constants in Python.

**Special values.** One extra byte per rank in the anchor all reduce says whether the rank holds a
NaN or an infinity. Only then does one more MAX all reduce of three bytes per element run, and the
element follows the order free sum's rule: NaN for any NaN or for both infinities, else the
infinity. A zero total is +0.0, also when every summand is -0.0.

**Bytes on the wire.** 9 bytes per element (1 for the anchor, 8 for the integer) against 4 for
float32, so 2.25 times the bytes, plus 9 bytes per bucket and 3 bytes per element when a NaN or
infinity is present. A 25 MiB float32 bucket (6,553,600 entries) sends 58,982,409 bytes instead of
26,214,400. `gridsum.wire_bytes(n)` returns these numbers.

**Time.** CPU dev box only, not a ranking number (16 core Xeon shared with other jobs, gloo, one
thread per rank, `scripts/bench_order_free_allreduce.py`, `results/order_free_allreduce/cpu_gloo.json`),
median of 9 calls:

| ranks | entries | float32 all reduce | order free | ratio |
|---|---|---|---|---|
| 2 | 65,536 | 0.4 ms | 4.7 ms | 10.4x |
| 2 | 1,048,576 | 5.0 ms | 83.2 ms | 16.8x |
| 2 | 4,194,304 | 17.4 ms | 375.0 ms | 21.5x |
| 4 | 65,536 | 1.0 ms | 10.1 ms | 9.9x |
| 4 | 1,048,576 | 15.5 ms | 167.0 ms | 10.8x |
| 4 | 4,194,304 | 54.0 ms | 602.2 ms | 11.2x |

Most of that time is the encoding and rounding in torch elementwise ops on one CPU thread; the
collectives themselves (a uint8 MAX and an int64 SUM of 2**20 entries) took about 11 ms of the
83 ms at 2 ranks, against 2.8 ms for the float32 all reduce in that probe. A fused encoding
kernel is not written. NCCL and RCCL int64 all reduce throughput on GPUs is not measured.

**Use it.** `GradientSync(named_params, comm, group, sum_mode="order_free")`. Each backward pass is one contribution: a backward inside
`no_sync()` is set apart as its own float32 copy of the gradients (k micro batches hold k copies)
and added on the integer grid at `finish()`, so W ranks with k micro batches each give the bits of
one rank with W * k micro batches. Buckets are reduced in `finish()`, after the backward pass, not
overlapped with it. Float32 parameters only: float64 needs more grid bits than one int64 holds, and a
float16 or bfloat16 result would be rounded twice, so both are refused (TS1088). The layout check
(`truestar parallel`) runs float64 arms, so it keeps the rank order sum and has no switch for
this mode. Any communicator with an
all reduce and an all gather works; `ThreadComm`, `GlooComm` and `DeviceComm` (gloo, NCCL) use their
own MAX collective.

**Proof by schedules.** `src/truestar/parallel/schedsim.py` runs every rank's side of the reduction
in one thread under a seeded schedule: per collective each rank's simulated clock advances by a
random 0 to 20 ms sleep (simulated time, nothing sleeps), the buffer is cut into 1 to 8 chunks at
random boundaries, each chunk's ranks arrive in their own order and are combined by a random binary
tree, and half the time every rank folds with a tree of its own. Each case also cuts the vector into
random buckets, hands its 24 contributions to the ranks in a random partition (some ranks get none)
and shuffles each rank's order. The data mixes wide exponents, cancellation, subnormals, signed zeros,
grid ties, values near overflow and, in some cases, NaN and infinities.

```python
from truestar.parallel import gridsum, schedsim

hashes = schedsim.sweep_case(seed=7, worlds=(1, 2, 3, 4, 8))
print(len(set(hashes.values())))        # 1: the same bits at every world size
x = schedsim.case_data(7)
print(hashes[1] == schedsim.digest([gridsum.reference(x)]))   # True: the one process definition
print(gridsum.wire_bytes(6_553_600))     # a 25 MiB float32 bucket: 2.25x the bytes
```

Measured on this box (2026-12-05): 10,000 seeds at W = 1, 2, 3, 4 and 8, every hash equal to the one
process definition (`test_seeded_schedules_ten_thousand`, 20 slices of 500 seeds, marked slow; 300
seeds run by default). Under the same schedules a plain float32 sum gave other bits at another world
size for 60 of 60 seeds, and other bits on two ranks of one run at W = 8 for 45 of 60
(`test_the_schedules_change_float_bits` requires at least 50 and 10), so the schedules do reach
float bits. With real threads
that sleep 0 to 20 ms and sum in their true arrival order (`schedsim.ArrivalComm`), the result did not
move at W = 2, 3, 4, 8. With real gloo processes at W = 2 and 4 the hashes equal the one process
definition, and three AdamW steps of a small MLP through `GradientSync(sum_mode="order_free")` give
bitwise the parameters of one rank with four micro batches; on simulated ranks the same holds at
W = 1, 2 and 4, where the default rank order sum differs between W = 1 and 2.

## Mixed vendor all reduce: the transport only moves bytes (opt in, 2026-12-06)

The order free all reduce above asks the collective library for two reductions, a MAX of uint8
anchors and a SUM of int64 integers. Both are exact, so a correct library gives the same bits, but
that is still a claim about the library's arithmetic on every rank. Ranks of two vendors (an NVIDIA
GPU and an AMD GPU in one job) run two libraries whose reductions nobody has compared, and bridging
libraries for NCCL and RCCL make no bitwise claim (HetCCL, arXiv 2601.22585). The bytes only all
reduce takes the arithmetic away from the library. Code: `src/truestar/parallel/bytesreduce.py`;
tests: `tests/test_bytesreduce.py`.

**How.** Every rank all gathers (or broadcasts, one broadcast per rank) its anchors and its int64
partials as raw uint8 bytes. Then each rank takes the maximum of the anchors, adds the integers in
rank order and rounds back with its own torch code. The library moves bytes and nothing else, so the
result is gridsum's result bit for bit: the order free sum of every contribution. Three collectives
per call:

1. the anchors, n bytes plus one byte that says whether the rank holds a NaN or an infinity;
2. the n int64 partials and the int64 count as 8 (n + 1) bytes, plus 3 n flag bytes only when some
   rank holds a NaN or an infinity;
3. an agreement of 8 bytes per rank. Each rank checks that its own row came back unchanged in rounds
   1 and 2 (an echo), and every rank refuses with TS1084 when any rank's verdict is not the exact pass
   pattern, so all ranks stop together. The echo cannot see a change in another rank's row; the
   transparency test is what covers those.

The count is added in Python integers before any int64 addition, and gridsum's headroom refusal
(TS1088) applies unchanged. No message is longer than the longest message the transparency test sent
on that path in this process: a longer payload goes in pieces of that size.

**The transparency test.** `bytesreduce.verify_transport(comm, group, device)` runs on every rank
before the first such run. It sends known byte patterns through every identity path the run uses and
checks every byte:

* the patterns: all 256 byte values, int64 extremes, float32, float64, float16 and bfloat16 bit
  patterns of signalling and quiet NaNs with payloads, both signs, infinities, signed zeros and
  subnormals, odd lengths from 1 to 65,537 bytes, slices that start at byte offsets 1 to 7 of a larger
  buffer, and one message of 4 MiB and 5 bytes (`longest`). Each pattern is computed on the device by
  integer arithmetic, which is exact everywhere, and differs per rank; each rank computes every other
  rank's patterns to check what it receives.
* the paths: `view` (the packing into uint8, the int16, int32 and int64 views and float views with
  their copies), `d2h` (device to host copy), `h2d` (host to device copy), `all_gather` and
  `broadcast` (the transport, staged through the host when the communicator does that).

Then every rank all gathers a 32 byte verdict and a label naming its device. The record passes only
when every path passed on every rank and every verdict arrived as the exact pass pattern; a corrupted
verdict counts as a failure. The record names the path, the pattern, the sending rank and the first
changed byte. It lives in this process's memory only, per communicator object, group and device. It
is never written to or read from a file, and a run checks that it was made by this process id (a
forked child inherits its parent's memory and must run its own test). A run without a passing record
is refused with TS1087; a run on a failed record, or a run whose echo check fails, is refused with
TS1084 on every rank. Nothing falls back to the library's reductions or to a float sum.

```python
import torch

from truestar.parallel import bytesreduce, gridsum, schedsim
from truestar.parallel.comm import ThreadComm, _Hub

comm = ThreadComm(_Hub(10.0), 0, 1)                 # one simulated rank; real jobs pass their DeviceComm
record = bytesreduce.verify_transport(comm, (0,), "cpu")
print(record.ok, sorted(record.paths))               # True, every path of the test
x = schedsim.case_data(3)
out = bytesreduce.bytes_only_all_reduce(comm, x, (0,))
print(torch.equal(out.view(torch.int32), gridsum.reference(x).view(torch.int32)))   # True
print(round(bytesreduce.wire_bytes(6_553_600, 4)["ratio_to_int64_sum"], 3))         # 2.0
```

In training: `GradientSync(named_params, comm, group, sum_mode="order_free_bytes")` gives the bits of
`sum_mode="order_free"` and refuses at construction (TS1087) when the record is missing. The default
stays `"rank_order"`, and `"order_free"` is unchanged.

**Bytes on the wire.** An all gather hands the library the same 9 bytes per element as the int64 SUM
path (plus 8 to 22 bytes of padding and agreement per buffer), but every rank then receives every other
rank's row. In the textbook ring algorithms each rank sends W - 1 rows in an all gather against
2 (W - 1) / W of its buffer in an all reduce, so the bytes only path sends W / 2 times the bytes of
the int64 SUM path: the same at 2 ranks, twice at 4, four times at 8. These are the algorithm's
counts (`bytesreduce.wire_bytes`), not a measurement. For a 25 MiB float32 bucket (6,553,600 entries):

| ranks | float32 all reduce, sent per rank | int64 SUM path, sent per rank | bytes only, sent per rank | bytes only, gather buffer per rank |
|---|---|---|---|---|
| 2 | 26,214,400 | 58,982,409 | 58,982,424 | 117,964,848 |
| 4 | 39,321,600 | 88,473,613 | 176,947,272 | 235,929,696 |
| 8 | 45,875,200 | 103,219,215 | 412,876,968 | 471,859,392 |

So the bytes only path is for jobs whose ranks do not share one collective library, or whose library
is not trusted to add; ranks of one vendor keep `sum_mode="order_free"`.

**Time.** CPU dev box only, not a ranking number (16 core Xeon shared with other jobs, gloo, one
thread per rank, `scripts/bench_order_free_allreduce.py --bytes-only`,
`results/order_free_allreduce/cpu_gloo_bytes_only.json`), median of 9 calls:

| ranks | entries | float32 all reduce | int64 SUM path | bytes only |
|---|---|---|---|---|
| 2 | 65,536 | 0.3 ms | 1.7 ms | 2.7 ms |
| 2 | 1,048,576 | 3.5 ms | 63.6 ms | 88.9 ms |
| 2 | 4,194,304 | 14.6 ms | 381.2 ms | 488.3 ms |
| 4 | 65,536 | 0.6 ms | 3.1 ms | 5.1 ms |
| 4 | 1,048,576 | 5.0 ms | 82.9 ms | 171.3 ms |
| 4 | 4,194,304 | 20.3 ms | 430.2 ms | 705.8 ms |

The transparency test itself took 0.42 s at 2 gloo ranks on this box (4.3 MB of patterns per path,
once per process). No GPU number is measured: NCCL, RCCL and a two vendor job are owed (OWED_GPU.md).

**Proof on CPU.** At W = 1, 2 and 4 on thread ranks, with both movers, the result equals gridsum's
all reduce and the one process definition bit for bit (`test_equal_bits_to_the_int64_sum_all_reduce_on_threads`),
also with NaN, infinities, signed zeros and ranks that hold nothing. Real gloo processes at W = 2 and 4
pass the test with the default 4 MiB message and give the one process hashes with both movers, and
three AdamW steps through `sum_mode="order_free_bytes"` give the parameters of one rank with
`sum_mode="order_free"`. Under the seeded schedule fuzzer (`schedsim.Schedule.gather` delivers every
chunk of every row in its own seeded arrival order, with the item 5 buckets, partitions and local
orders) 10,000 seeds at W = 1, 2, 3, 4 and 8 give one hash each, the one process definition
(`test_seeded_schedules_ten_thousand`, slow; 200 seeds by default, also compared with gridsum's
program under the same schedules). A corrupting transport that flips one bit, drops one byte or
swaps two chunks in one call of one rank's all gather or broadcast was caught on every run where the
bytes really changed, on every rank (`test_a_corrupting_transport_is_caught_on_every_rank`), and so
were a corrupted host copy each way and a corrupted packing view.

## Bitwise tensor parallel: `tree_check`

The layout check compares in float64 within 1e-9, because a tensor parallel step adds its partial sums in
another order than one device. `tree_check` makes the order the same, so a float32 tp step is bitwise the
one device step. Every contraction of every `nn.Linear` (forward, input gradient, weight and bias
gradient) walks one canonical binary tree fixed by the full shapes: the reduction axis is cut into G equal
groups (G the largest power of two up to `cap` that divides its length), the group sums are added
pairwise, and a rank holding aligned groups walks exactly a subtree. The cross rank step all gathers the
subtree roots and finishes the same tree. The clipping norm uses the same grouping.

```python
import torch
from torch import nn

from truestar.parallel.tree import tree_check

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8))
x = torch.randn(4, 8)
r = tree_check(model, x, tp=2, plan={"0": "column", "2": "row"}, leaf="exact", optimizer="adamw", clip=1.0)
print(r.to_text())
assert r.bitwise and r.codes[0] == "TS1100"
```

`tree_check(model, inputs, *, tp=2, plan=None, targets=None, loss=None, optimizer="adamw", lr=1e-2,
clip=1.0, dtype=torch.float32, device="cpu", leaf="exact", cap=8, plain=True, ranks="threads",
model_file=None)`. `ranks="threads"` is CPU threads of this process; `ranks="gloo"` is one process per
rank, CPU or CUDA, and needs `model_file`. CUDA ranks run as processes, never threads. The report has
`bitwise`, `compared`, `differing`, `findings` and `codes`: TS1100 bitwise equal, TS1101 a value differs
(the first are named), TS1102 the layout cannot be split, TS1103 the plain step differs (recorded for
contrast when `plain=True`).

| `leaf` | how a group sum is formed | equal on every device? |
|---|---|---|
| `exact` | each product is one IEEE multiply, then a pairwise tree | yes, the proven mode; on CUDA float32 it runs a Triton kernel (`TRUESTAR_TREE_KERNEL=chunk` keeps the older chunk kernel, `0` the torch ops) |
| `tiled` | one batched matmul over canonical output tiles | only where the library's result does not depend on the batch count |
| `block` | one matmul per group | only where the kernel is shape stable; kept as the ablation |

Odd tp (3, 6) works: each split axis is cut into W equal blocks first, and a width that W does not divide
is refused with TS1102 naming the layer and the counts. The tree costs time, 5x to 6.5x `F.linear` on
the speed rows of 2026-11-25 and 2026-11-28 in the history page, because every product and sum is a
separate rounded operation.

One known source of a TS1101 on a CPU: torch's `silu`, `gelu` and `sigmoid` give other bits on a strided
view than on a contiguous tensor for some widths, and the gate half of a fused `gate_up` output is a
strided view. Apply the activation to `g.contiguous()`; the tree does not change your model.

Attention runs batched matmuls over the heads, and a rank of tp=4 on a model with 4 heads holds one.
torch's float32 batched matmul gives a head alone other bits than the same head among 4 on arm64, so
the tree step runs every batched matmul of the model (two tensors of 3 or more dims with one batch
shape) as `batched_tree` under `TreeBatchedMatmul`, forward and backward: each output a pairwise tree
of single multiplies, whose bits do not depend on the batch count. The plain step leaves them to torch.

## Tensor parallel layers at GEMM speed: `treedot` (2026-12-09)

`truestar.parallel.treedot` keeps a canonical tree above a tensor core leaf, so a sharded layer costs a
GEMM and its bits still do not depend on the GPU count. For one output element the tree depends only on
the full reduction length K:

* K is cut into G equal groups (`Canon.groups`, default 8). A group sum is one float32 accumulator from
  zero over the group's features in fixed steps through the tensor core dot: the same instructions in the
  same order for that element whatever M, N, the tile or the grid.
* The group sums are cut into B blocks (`Canon.blocks`). A block root is the pairwise tree of its groups,
  rounded once to the exchange type (`Canon.exchange`: float32 rounds nothing; bfloat16 at tp = B sends the bytes
  of a bfloat16 all reduce). The block roots are added pairwise in float32, then the bias, then one
  rounding to the output type.

A row layer at tp ranks (tp a power of two dividing B) holds aligned blocks, so its entries are subtrees
of the same tree. NCCL only moves them (an all gather, or an all to all and an all gather for large
outputs); Truestar's finish kernel does the adds. A column layer runs the whole tree for its own columns.
So tp 1, 2, 4 and 8 give the same bits, checked against float64 within a derived radius
(`check_linear`, `check_gated`).

```python
from truestar.parallel import treedot as TD

mlp = TD.TreeMLP(gate, up, down, tp=world, rank=rank, mover=TD.NcclMover(), canon_down=TD.Canon(8, 8))
y = mlp(x)        # full [M, d] on every rank, the bits of tp = 1
```

`TreeMLP` runs gate and up as one column GEMM over interleaved weights with silu(gate) * up in its
epilogue, and down through the tree. At 1024 rows or more it splits the rows into 8 pieces: piece c's
GEMMs run while piece c - 1's all to all does, then piece c - 1 is finished and its all gather starts.
A row's bits do not depend on the other rows, so the bits stay the same. `scripts/bench_tp_tree.py`
times it against PyTorch's own tensor parallel plan (`parallelize_module` with ColwiseParallel and
RowwiseParallel, eager and under torch.compile) under the official method, calls chained as in a stack
of blocks.

Measured 2026-12-09 on 4x A10G (g5.12xlarge, NCCL over PCIe without peer access, clocks locked at
1500 MHz, torch 2.15.0, rounds 5 x reps 5, QUOTABLE), gated MLP d 4096, ffn 14336, bfloat16. Ratio is
the faster PyTorch side (compiled, in every row) over the Truestar side; 0.95 to 1.15 is a tie:

| tokens | W | `Canon(8, 4, bf16)` | `Canon(8, 2, bf16)` | `Canon(8, 8)` |
|---|---|---|---|---|
| 16 | 1 | 0.974 | 0.976 | 0.977 |
| 16 | 2 | 0.982 | 1.077 | 0.996 |
| 16 | 4 | 0.954 | (W > B) | 0.769 |
| 2048 | 1 | 0.984 | 0.985 | 0.985 |
| 2048 | 2 | 0.966 | 1.134 | 0.999 |
| 2048 | 4 | 1.100 | (W > B) | 0.746 |

Every column gave one digest at every W it ran (both token counts), every rank agreed, and the float64
check passed (worst 0.20 of the radius). A tree moves the fewest bytes at tp = B: there each rank sends
one bfloat16 entry per row, the bytes of a bfloat16 all reduce; at tp < B it sends B / tp entries, and
float32 entries (`Canon(8, 8)`) cost twice the bytes, which is the W = 4 loss. Pick B as the largest tp
the model will run at.

One layer at a time: `TreeLinear(weight, bias, kind="row" | "column", tp=..., rank=..., mover=...,
canon=...)` holds one rank's piece of a single linear layer built from the full weight. A row layer takes
the rank's input features and returns the full output on every rank (the same tree as above); a column
layer takes the full input and returns the rank's own output columns, bitwise those columns of the one
GPU layer, with no bytes moved. Attention's projections are column layers (q, k, v) and a row layer (the
output); a plain MLP is a column then a row layer.

`capture(fn, x)` records a tree layer or `TreeMLP` call once as a CUDA graph, collectives included, and
returns `run(inp)`, which copies `inp` into the graph's input and replays the same kernels with the
same arguments, so the bits are those of the eager call. It removes the Python host cost, most of a
call at decode batch sizes. Every rank of the group captures together; the returned tensor is the
graph's own and the next replay overwrites it.

```python
import torch
from truestar.parallel import treedot as TD

lin = TD.TreeLinear(w_o, None, kind="row", tp=world, rank=rank, mover=TD.NcclMover(), canon=TD.Canon(8, 4, torch.bfloat16))
run = TD.capture(lin, h_local)      # h_local: [16, K / tp] this rank's features
y = run(h_local)                    # the full [16, N], the bits of lin(h_local) and of tp = 1
```

`scripts/bench_tp_tree.py --layer row` and `--layer column` time one layer of each split against
DTensor's `RowwiseParallel` and `ColwiseParallel` (eager, compiled, and compiled with
`mode="max-autotune"`, which records CUDA graphs itself); a side name ending in `_g` replays the
Truestar side through `capture`.

Measured 2026-12-16 on the same 4x A10G (dev numbers, rounds 5 x reps 5), same shapes, with the
max-autotune side added. Ratio is the fastest DTensor side (eager, compiled, max-autotune) over the fastest
Truestar side; each Truestar side gave one digest at every W and passed the float64 check:

| layer | tokens | W 1 | W 2 | W 4 |
|---|---|---|---|---|
| row (`down`, the reduction) | 16 | 1.057 | 1.075 | 1.039 |
| row | 2048 | 0.788 | 0.848 | 0.793 |
| column (`gate`) | 16 | 1.011 | 1.103 | 1.545 |
| column | 2048 | 0.722 | 0.725 | 0.746 |
| whole MLP | 16 | 0.917 | 0.995 | 0.906 |
| whole MLP | 2048 | 0.898 | 1.079 | 1.062 |

Max-autotune is the fastest PyTorch side in most rows at 2048 tokens, so the MLP rows read lower than
the table above at W = 1. A tile study of the GEMM alone (`scripts/tree_tile_study.py`, every tile the
bits of the default) puts the tree at 1.04x to 1.10x of `F.linear` on every per rank piece at tp 2 and 4
with 2048 tokens (0.81x to 0.90x with 16); at W 2 and 4 the 2048 token row layer loses on the exchange (partial sums move more bytes than one bfloat16
all reduce), and at W = 1 on the whole K = 14336 GEMM (0.78x of `F.linear`).

Measured again 2026-12-16 on 4x L40S (g6e.12xlarge, NCCL over PCIe, clocks locked at 1500 MHz, rounds 5
x reps 5, benchspec QUOTABLE), after whole layers from 256 rows run as G / 2 partial sum entries plus the
finish kernel, a rank holding 4 or more 16 bit blocks sends their float32 root, and the row layer runs in
4 row pieces from 1024 rows. Same ratio; every Truestar side gave one digest at every W, ranks agreed and
the float64 check passed (worst ratio to the bound 0.44):

| layer | tokens | W 1 | W 2 | W 4 |
|---|---|---|---|---|
| row (`down`, the reduction) | 16 | 0.980 | 1.454 | 1.385 |
| row | 2048 | 0.807 | 0.871 | 0.760 |
| column (`gate`) | 16 | 0.990 | 3.462 | 3.563 |
| column | 2048 | 0.683 | 0.734 | 0.894 |
| whole MLP | 16 | 0.974 | 0.985 | 1.244 |
| whole MLP | 2048 | 0.819 | 0.982 | 0.827 |

The 16 token gains over DTensor at W 2 and 4 come from replaying the layer as a CUDA graph (`_g` sides)
against DTensor's host cost. A hand written `F.linear` plus one eager `all_reduce` (the bench's `manual`
side, not part of the ratio) is much faster than DTensor there: against it the same rows read row 1.095
and 0.784, column 1.111 and 1.015, whole MLP at W 4 1.091. At 2048 tokens the tree GEMM itself stays
below `F.linear` on L40S: the tile study puts the default tile at 0.77x to 0.99x of `F.linear` on the per
rank pieces at tp 2 and 4 and at 0.67x to 0.82x on the whole layers at tp 1 (the split into G / 2 entries lifts W = 1 from 0.43x to 0.82x on the row layer and from
0.46x to 0.67x on the column layer), and no study tile beats the default by more than 0.06 there.

## Codes you may meet

| code | meaning | first thing to try |
|---|---|---|
| TS680 | the layout or plan cannot run | the message says what to change: a width or batch that does not divide, a `pp` with tp, sp or shard, a model that is not an `nn.Sequential` for `pp` |
| TS681 to TS689 | the layout differs from the single device step | the finding names the module or collective; `truestar explain TS683` and the fault table above show each class |
| TS690 | note: ranks were simulated on this CPU | nothing; use `--ranks devices` to check real collectives |
| TS820 | note: real ranks, with host, device and backend | nothing |
| TS821 | more ranks than devices, or the backend is missing | ask for fewer ranks, use `--device cpu` or `--backend gloo` |
| TS822 | the ranks could not rendezvous | make rank 0's address reachable and start every rank within `--timeout` |
| TS823, TS824, TS1210 | the native data parallel step was refused, or replicas drifted or differ in size | see the paragraph above and [TRAINING.md](TRAINING.md) |
| TS825 | warning: the reduction order or the devices do not allow bitwise equality | `--order fixed`, ranks on one GPU model |
| TS828 | the process group environment is incomplete | set the variables the message lists |
| TS1100 to TS1103 | `tree_check` results | TS1100 and TS1103 are information; for TS1101 start from the values named |
| TS1211 | a reduce scatter dim does not split evenly | pad the dim to a multiple of the group size |
| TS1088 | the order free gradient all reduce was refused: not float32, or more than 2**24 - 1 summands | keep `sum_mode="rank_order"` for those parameters, or add micro batches on each rank first |
| TS1084 | a bytes only all reduce was refused: a byte changed on an identity path in the transparency test or the run's echo check, or another rank said so | the record's `failures()` names the path, pattern and byte; fix that path, or keep `sum_mode="order_free"` on ranks of one vendor |
| TS1087 | a bytes only all reduce has no passing transparency record of this process for that communicator, group, device and path | call `bytesreduce.verify_transport(comm, group, device)` on every rank first |

Every code with its fix: [ERRORS.md](ERRORS.md).

## Launching (`truestar launch`, 2026-11-29)

`truestar launch` starts the rank processes of a training script on this node, watches them, and
restarts the job when one fails. Code: `src/truestar/parallel/launch.py`; tests: `tests/test_launch.py`.

```
truestar launch --nproc 2 train.py -- --lr 3e-4                       # -- before the script's own flags
truestar launch --nproc 2 --max-restarts 3 train.py                     # restart after a failure
truestar launch --nproc 2 --max-restarts 1 --restart-nproc 1 train.py   # elastic: go on with 1 rank
# two machines: the same line on both, each with its node rank
truestar launch --nproc 2 --nnodes 2 --node-rank 0 --master 192.0.2.10:29515 train.py
truestar launch --nproc 2 --nnodes 2 --node-rank 1 --master 192.0.2.10:29515 train.py
```

* Every rank gets `RANK`, `WORLD_SIZE`, `LOCAL_RANK` and `TRUESTAR_MASTER`, the variables
  `join_from_env` reads, plus `TRUESTAR_RESTART` (the attempt number) and `TRUESTAR_LOCAL_WORLD`.
* When one rank exits with an error, the launcher stops the others on its node and starts the job
  again. The script resumes itself: after each step every rank calls `step.save_replica(folder,
  ts)` (no gather, no collective), and at start `step.load_replicas(last_complete_folder)` reads the
  last complete folder on any number of ranks.
* `--restart-nproc N` restarts on N ranks per node, for a single node that lost a device. The script
  keeps its global batch by raising `accumulate`.
* Measured on a 16 core Linux server with real gloo processes, 5 passed:
  * A job whose rank 1 crashed at step 3 and restarted from step 2 ended bitwise equal to the
    uninterrupted job: every parameter and AdamW slot, sharded state (`shard=1`).
  * The same job restarted on one rank with accumulate 2 ended bitwise equal to the two rank job.
  * Two launchers as two nodes, one rank each, meeting at one master, ended bitwise equal to one
    node with two ranks.
* Across nodes each node runs its own launcher. A failing rank ends its node's ranks, and the other
  nodes' ranks fail at their next collective, so every node restarts. A script should end with
  `os._exit(0)` after `leave()`: under load a normal interpreter exit can abort in a gloo thread
  (exit -6), which the launcher would read as a failure.
* The other nodes' ranks fail within the job's timeout (`join_from_env(timeout=...)`): every group
  Truestar makes after a join carries it (`subgroup`), not torch's 30 minute default. On Linux a
  dead peer usually fails them at once; on Windows gloo reports no error and only the timeout ends
  the wait. A rank that reaches a previous attempt's store (its rank 0 still alive) waits for the
  new one instead of joining it.
* The job timeout is for steady steps. Before the first collective of its first call every parallel
  step (data parallel, pipeline, layer sharded, tensor parallel) meets every rank through the store
  with the first call wait (hours), so a slow but healthy start on one node (a cold compile, a long
  load) does not fail the job. Every rank beats a heartbeat in the store from its join on and
  publishes a count of the work it finished (kernels compiled, programs called, meetings reached).
  A meeting fails (TS1821) within the job timeout once a member's heartbeat stops (its process
  ended or stopped), and within `TRUESTAR_HANG_TIMEOUT` seconds (default 1800) once a member that
  has not arrived still beats but does no work (it hangs). A hang inside one long call, or one
  after the first step, is not seen there: `--attempt-timeout` ends it.
* Rank 0 marks the store it opens with its attempt, and a rank records its node and attempt in the
  store it joins: a rank lets go of a store of another attempt, or where its node holds another
  attempt (one that crashed during the rendezvous, or before it claimed anything).
* `--attempt-timeout S` stops an attempt still running after S seconds and counts it as a failure
  of the whole job (`timed_out`, no rank named; `truestar launch` exits 124). On Windows the ranks
  start suspended, join a job object that ends them with the launcher, however it ends, and then
  resume; a rank that could not join it is logged.

## Limits

* Real ranks: two GPUs in one machine (T4 x2, NCCL), four A10G GPUs in one machine (NCCL over PCIe,
  data parallel at world 1, 2 and 4 with bitwise equal replicas:
  [results/multigpu_scaling/smoke_a10gx4.log](../results/multigpu_scaling/smoke_a10gx4.log)) and two
  machines with one GPU each (gloo over wireless network) were run, and data parallel across 8 machines with
  one L4 each (NCCL over TCP sockets, one parameter hash at W 1, 2, 4 and 8; scripts/multinode_ranks.py);
  more than four GPUs in one machine, NVLink and InfiniBand were not. Gloo reduce
  scatter is an all reduce and a slice.
* The layout arm is Truestar's own: a user's Megatron, FSDP or DeepSpeed step is not run. The
  check tells whether the model and its plan compose into the single device program, and shows on
  known faults what each class of bug looks like; checking a third party step needs that step's
  per rank pieces, which is not built.
* Sharded state in this check gathers the parameters for the whole step, not layer by layer (the
  native step has `shard=2` with layers); vocabulary parallel embeddings and cross entropy, context parallel attention and expert parallel
  are not built. Pipeline stages (`pp`) run with dp and ga only, on simulated ranks; the native
  `pipeline_step` also runs on GPU ranks (`scripts/pp_gpu_check.py`, `executor="cuda"`): two ranks on
  a laptop GPU, every stage compiled for CUDA, 1F1B with 4 micro batches, bitwise the one GPU step
  with `accumulate=4` for stages written as native functions (loss, norm, every parameter and AdamW
  slot over 3 steps, max difference 0.0). A torch `nn.Sequential` through the TS680 bridge runs on
  GPU ranks too, but its stages run torch's own ops and inherit torch's op determinism: there it
  differed from the one GPU step by one float32 step (1.2e-7) at step 3.
* Four NCCL GPUs in one machine (4x A10G over PCIe, 2026-12-16): the native pipeline at 4 GPU ranks
  (`scripts/pp_gpu_check.py --world 4 --micro 8`) is bitwise the one GPU step with `accumulate=8`
  (max difference 0.0; the bridge 1.0e-7), and so is the native pipeline at 3 GPU ranks on 4x L40S
  (`--world 3`, max difference 0.0; the bridge 4.0e-6); context parallel attention (`scripts/cp_two_gpu_check.py
  --cp 2,4`) is bitwise cp = 1 at cp 2 and 4; expert parallel (`scripts/ep_dispatch_bench.py`) is
  bitwise the one GPU step at 2 and 4 ranks and slower than one GPU (0.56x and 0.81x: the all to all is
  60% to 69% of the step without NVLink). The bridge refuses a pipeline stage with no parameters (an
  activation only stage, TS1813): put each activation in a stage with a weight.
* The model must return one tensor that the loss reads, its last module must be replicated or row
  (a column output is not gathered for the loss), and every input must carry the batch as dim 0.
* Float64 only: precision effects of a layout in bfloat16 (reduction order inside a sum over tp)
  are not measured here; that is P14's question.
* Parameters used outside module forwards are matched by name only; a weight shared by two modules
  is checked as one parameter.
