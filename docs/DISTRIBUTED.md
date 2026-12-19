# Distributed training with the same bits at every world size

Truestar 0.4 sums data parallel gradients as integers. Each float summand is encoded onto an int64
grid that every rank agrees on, the integers are summed, and the exact sum is decoded once. Integer
addition does not depend on order, so the decoded gradient does not depend on the world size, the
communication buckets, the collective algorithm or the order in which messages arrive. The
`ExactDataParallel` trainer builds on that sum. On CPU ranks it gives the parameter bits of a single
process run of the same global batch, and a checkpoint resumed at another world size continues with
the same bits.

This page states what is supported, the exact guarantees, how to run it and its limits. Every
guarantee below names the test that checks it. Nothing on this page has run on a GPU yet; the GPU
tests are written and owed ([OWED_GPU.md](../OWED_GPU.md)).

Code: [fixedpoint.py](../src/truestar/parallel/fixedpoint.py) (the grid),
[transport.py](../src/truestar/parallel/transport.py) (byte transports and `exact_all_reduce`),
[exact_dp.py](../src/truestar/parallel/exact_dp.py) (the trainer),
[dsim.py](../src/truestar/parallel/dsim.py) (the schedule simulator). The design note for mixed
vendor jobs is [MIXED_VENDOR_ALLREDUCE.md](MIXED_VENDOR_ALLREDUCE.md). The older float paths (fixed
rank order buckets, `truestar parallel`) are in [PARALLEL.md](PARALLEL.md).

## What is supported

| piece | supported | checked by |
|---|---|---|
| integer all reduce (`exact_all_reduce`) | int64 SUM and MAX over any `Transport`, in `mode="bytes"` (the library moves bytes, Truestar adds) or `mode="native"` (the library's int64 SUM or MAX), any bucket split | `tests/test_exact_allreduce_sim.py`, `tests/test_transport_bits.py` |
| fixed point grid | float32, float16, bfloat16 and float64 summands, one exponent per scale block of 1024 entries (configurable), up to 2**24 summands | `tests/test_exact_allreduce_sim.py` |
| transports | `LoopbackTransport` (one rank), `TorchDistTransport` on gloo CPU process groups and subgroups, `dsim.SimTransport` (threads with a seeded schedule) | `tests/test_transport_bits.py`, `tests/test_exact_allreduce_sim.py` |
| bit transparency gate | `check_bit_transparency(tr)` over every identity path; TS1943 on any changed byte | `tests/test_transport_bits.py` |
| trainer | `ExactDataParallel` with any `torch.optim` optimizer whose step is deterministic on the CPU (tested: SGD with momentum, AdamW), dense gradients, dropout | `tests/test_exact_dp.py` |
| world sizes | any W that divides `units`; tested at W = 1, 2, 4 and 8 gloo processes on one 32 vCPU machine | `tests/test_exact_dp.py` |
| checkpoints | save at one W, resume at another | `tests/test_exact_dp.py` |
| NCCL, RCCL, mixed vendor | written, not run: owed to the multi GPU booking | `tests/test_transport_gpu.py`, `tests/test_exact_dp_gpu.py`, [OWED_GPU.md](../OWED_GPU.md) |

## The guarantees

**G1. The integer all reduce depends on its summands only.** For a fixed set of summands, the
decoded result has the same bits for every world size, every partition of the summands over ranks,
every bucket split and bucket order, ring, tree, recursive halving and doubling and arrival order
algorithms, both modes, and every message arrival order. The reason is arithmetic: integer
addition and max are associative and commutative, and the headroom lemma below keeps every partial
sum inside int64. The schedule simulator checks it (section "The proof by simulated schedules").

**G2. Headroom lemma.** With n summands in total and `c = ceil(log2 n)`, scale block b has the
exponent `e_b` (the largest frexp exponent of `|x|` in that block over every summand on every rank,
agreed by an exact MAX reduce) and the shift `s_b = 62 - c - e_b`. Every encoded summand satisfies
`|q| <= 2**(62 - c)`, so every partial sum of at most n of them satisfies `|S| <= 2**62 < 2**63`.
n counts the units of the global batch, never the world size, so the grid is the same at every W.
More than 2**24 summands is refused (TS1941). Checked with worst case summands (every value just below
`2**e_b`, all of one sign, n = 3, 2**c - 1 and 2**c, and at the 2**24 limit) in
`tests/test_exact_allreduce_sim.py`.

**G3. Error bound against the exact sum.** The decoded sum differs from the exact real sum of the
float summands by at most `n * 2**(-s_b - 1)` per entry (`fixedpoint.error_bound`), plus the final
rounding to the output dtype. For an entry near its block maximum this is about `2**(c - 63) * n`
relative, far below float32 resolution. An entry `2**k` times smaller than its block maximum keeps
`62 - c - k` bits, so an entry more than about `2**(38 - c)` times smaller than the largest value of its
block is rounded more coarsely than its own float32 spacing. That rounding is deterministic and
within the bound. A block of zeros never coarsens a peer's grid. The bound is checked against
`fractions.Fraction` sums in `tests/test_exact_allreduce_sim.py`.

**G4. Exact data parallel training equals the single process run.** `ExactDataParallel` cuts the
global batch of B rows into `units` equal units; rank r owns units `r * units / W` to
`(r + 1) * units / W - 1`. Each unit runs its forward and backward with the random generator seeded
from (seed, step, unit), so a unit's float work is the same at every W. The unit gradients and losses
go through the integer all reduce (G1) and are decoded as the mean over units, then every rank runs
the same optimizer step. The parameter bits, the gradient bits and the loss bits after every step
are equal at W = 1, 2, 4 and 8. This holds in bytes and native mode, with bucket splits of 7 and 100
entries, and with a seeded random sleep of 0 to 20 ms before every collective on every rank. The
model in the test is Linear, Embedding, LayerNorm, GELU, Dropout(0.1) and Linear, with SGD with
momentum and with AdamW (`tests/test_exact_dp.py::test_bits_equal_single_process`).

**G5. Resume at another world size.** A checkpoint holds the model and optimizer state, the step,
`units`, the global batch size, the scale block, the plan sizes, the seed, a fingerprint of the
parameter names, shapes and dtypes, the optimizer layout, the thread count and a sha256 of the
parameters. Two steps at W = 2 and two more after resuming at W = 4 give the bits of an uninterrupted
four step W = 1 run. Two steps at W = 8 resumed at W = 1 do too (`test_resume_w2_to_w4`,
`test_resume_w8_to_w1`).

**G6. Refusals happen on every rank together, and nothing hangs.** An inf or nan in any unit's
gradient or loss is carried to every rank by the exponent MAX reduce, and every rank refuses the step
with TS1940. The parameters, the optimizer state and the step counter stay as they were. Every
`check_every` steps (default 1) the ranks compare a sha256 of their parameters and buffers, and a
replica that differs stops every rank with TS1947 naming the rank (`test_replica_divergence_ts1947`).
`run_world` returns a `RankError` for a failed rank and ends its stuck peers in bounded time.

**G7. Transports only move bytes, and that is checked.** `check_bit_transparency(tr)` sends patterns
that a float path could canonicalise (every byte value, int64 extremes, negative zero, subnormals, nan
payloads, infinities, odd lengths) on every identity path. It raises TS1943 on every rank if one byte
differs. It passes on gloo at W = 2, 3, 4 and 8, and each of 4 injected faults on each of 5 paths is
caught (`tests/test_transport_bits.py`).

**G8. The int32 grid.** `grid="int32"` is G2 with 30 in place of 62: `s_b = 30 - c - e_b`, every
encoded summand satisfies `|q| <= 2**(30 - c)` and every partial sum `|S| <= 2**30 < 2**31`, so the
int32 sum is exact in any order and G1, G4, G5 and G6 hold as stated, with bits of their own. G3's
bound becomes `2**32` times larger: an entry near its block maximum keeps `30 - c` bits (22 at the
256 unit limit, 27 with 8 units; float32 has 24), and an entry `2**k` times smaller keeps `30 - c - k`.
So it is a coarser rounding of the mean gradient than float32 for small entries of a block, deterministic
and within the bound. Checked at W = 1, 2 and 4 over gloo, flat and overlapped, against `Fraction`
sums at 1, 7 and 256 summands, and on the wire dtype (`tests/test_int32_grid.py`).

## The proof by simulated schedules

`truestar.parallel.dsim` runs the network inside one process, and a seeded fuzzer picks every order.
A failing schedule replays from its seed. Each seed draws a case: a world size from
{1, 2, 3, 4, 5, 6, 7, 8, 16}, tensors of random shapes, and float32 unit gradients that mix
magnitudes, zeros, subnormals, values at power of two boundaries and negatives. It also draws a
partition of the units over ranks, a bucket split, a bucket order and an algorithm. Every rank's
decoded bits are compared with the single process reference, which encodes all units and sums them
at W = 1 in unit order. The same schedules run on float32 partial sums as a negative control: this
shows the simulator does see order dependence when it exists.

```
python -m truestar.parallel.dsim --seeds 10000 --json-out results/dist_sim_10000.json
```

Result of that command on this 32 vCPU CPU box, 2026-12-05 (`results/dist_sim_10000.json`, 1228 s
under load):

| measured | value |
|---|---|
| seeds (cases) | 10,000 |
| schedules | 42,000: 10,000 each of ring, tree, halving doubling and arrival order, 1,000 each of SimTransport bytes mode and native mode |
| schedules per world size | 4,558 to 4,817 for each of W = 1, 2, 3, 4, 5, 6, 7, 8 and 16 |
| integer path: schedules whose bits differ from the single process reference | 0 |
| integer path: distinct result hashes per case | 1 |
| float32 control: cases with more than one bit pattern | 8,088 of 10,000 |
| float32 control: schedules that differ from the unit order float sum | 27,458 of 40,000 |

The suite runs 520 seeds (over 2,000 schedules) in `tests/test_exact_allreduce_sim.py`, and the
10,000 seed run as a test marked `slow` (`test_ten_thousand_seeds`).

## How to run

The example trains one model at W = 1 in the calling process and at W = 2 and 4 on gloo processes,
then compares the hashes:

```
python examples/exact_dp_train.py
```

The trainer in your own code:

```python
import torch
from torch import nn

from truestar.parallel.exact_dp import ExactDataParallel
from truestar.parallel.transport import LoopbackTransport

torch.set_num_threads(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)


def loss_fn(m, batch):
    x, y = batch
    return ((m(x) - y) ** 2).mean()


dp = ExactDataParallel(model, opt, loss_fn, units=8, transport=LoopbackTransport())
x, y = torch.randn(16, 8), torch.randn(16, 1)
r = dp.step((x, y))
print(r.step, r.loss, r.params_sha256)
```

On real ranks, pass `transport=TorchDistTransport()` after `torch.distributed.init_process_group("gloo",
...)` on every rank, and give every rank the same global batch (each rank slices its own units).
`run_world(fn, world, *args)` in `exact_dp.py` spawns `world` gloo ranks on this machine with one
thread each, calls `fn(transport, *args)` on every rank and returns the results in rank order.

| option | default | meaning |
|---|---|---|
| `units` | required | the number of equal units of the global batch; the grid and the float work depend on it, W must divide it |
| `transport` | `LoopbackTransport()` | where the ranks are |
| `block` | 1024 | entries per scale block; smaller blocks keep small entries finer and send more exponents |
| `mode` | `"bytes"` | `"bytes"`: Truestar adds, the library moves bytes; `"native"`: the library's int64 SUM and MAX |
| `bucket_entries` | none (one bucket) | int64 entries per communication bucket; any split gives the same bits |
| `seed` | 0 | the seed of every unit's random stream |
| `overlap` | False | with `mode="native"` on torch.distributed: each bucket's exponent MAX and int64 reduce scatter start during the last unit's backward and the decoded float32 shards are all gathered; the same bits as the flat sum. The float kernels must be deterministic (`torch.use_deterministic_algorithms(True)`): NCCL shares the SMs with the backward, and a kernel with atomics changes its bits under that, so such a step stops with TS1948 before any work. At W = 2 with two units per rank the ranks exchange the float32 unit gradients (the earlier unit's all to all during the later unit's pass). At W = 1 it runs the flat path |
| `nccl_max_ctas` | None | with `overlap=True` on NCCL: the thread block (CTA) cap of the two communicators of the overlapped sum, so NCCL takes fewer SMs from the backward. On 4 A10G behind a host bridge (no P2P) 1 took the W = 4 step from 108.6 to 91.2 ms; with NVLink a low cap can cut the bandwidth, so it is off by default. The bits do not depend on it. Anything but a positive int, or a value without overlap, stops with TS1944 |
| `check_every` | 1 | steps between replica hash checks; 0 turns the check off. The step's `params_sha256` and `grads_sha256` are taken on checking steps only (None on the others): each costs a copy to the host and a CPU sha256 |
| `replica_check` | `"sha256"` | `"fingerprint"`: the replica check of G6 compares a 128 bit integer fingerprint computed on the parameters' device (`fingerprint.py`: a Triton kernel on CUDA, torch elsewhere, the same bits on both) instead of copying them to the host for a sha256; the step gives `params_fp` and `grads_fp` in place of the two sha256 fields. The training bits do not depend on it. It catches every difference in one 32 bit word and is a check against drift, not against an adversary. Anything else stops with TS1944 |
| `grid` | `"int64"` | `"int32"`: the sum on a 30 bit grid (G8) that travels as int32, 4 bytes per entry, the bytes of a float32 all reduce; with `overlap=True` it reduce scatters int32 sums and does not exchange unit gradients. Other bits than the int64 grid, the same at every W. At most 256 units (TS1941); a checkpoint records it (TS1946 on a mismatch) |

Checkpoints: `dp.save(path)` (rank 0 writes, every rank waits) and
`ExactDataParallel.load(path, model, optimizer, loss_fn, transport=...)` at any W that divides
`units`.

Codes: TS1940 non finite summand, TS1941 too many summands, TS1942 the ranks disagree on the plan or a
length, TS1943 a transport changed bytes, TS1944 a bad option, TS1945 the batch does not cut into
units or the units do not split over W, TS1946 a checkpoint does not match the run, TS1947 the
replicas differ, TS1948 an overlapped step on CUDA ranks without deterministic algorithms
(`truestar explain TS1945` prints the fix).

On CUDA under `torch.use_deterministic_algorithms(True)`, with `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or
`:16:8`) set before the process's first CUDA matmul, a rank's units run side by side on their own
streams: the same bits as units in turn (`test_units_side_by_side_on_streams_have_the_bits_of_units_in_turn`),
4 units of 8 rows of the 33.7M bench GPT in 143.3 ms instead of 163.7 ms on A10G (they alternate between
one side stream per device and the current one). Otherwise they run in turn. The variable must be set
before the first CUDA matmul of the process, on every rank (in the environment that starts it, or at the
top of the script): a cuBLAS handle created earlier does not see it. In a process whose first matmul ran
before it was set, units side by side gave other gradient bits run to run, and units in turn gave other
bits than a process that set it first, so such a run cannot be compared with fresh rank processes.
The first use of a side stream checks for this: weight gradients of a few backward passes on the side
stream beside the current one must equal the same passes in turn (on A10G 10 of 15 differed in such a
process, none in a process that set the variable first); if they differ the units of the process run
in turn and a RuntimeWarning names the variable
(`test_units_run_in_turn_with_a_warning_when_cublas_started_before_its_config`).

## Limits

* **Same bits needs the same float work.** G4 and G5 hold for one torch build, one CPU type and one
  intra op thread count. CPU kernels can depend on the thread count, so a checkpoint records it and
  a resume under another count is refused (TS1946). Changing `units`, `block` or `seed` changes the
  bits by design.
* **The unit is the float granule.** Bits equal "the single process run of the same global batch"
  means the same trainer at W = 1 with the same `units`. It is not equal to one backward over the
  whole batch at once: the units are summed as integers, not as floats.
* **Memory.** Each rank keeps one float copy of the gradients for every unit it owns (units / W copies)
  until the exponents are agreed, plus one int64 vector of the parameter count.
* **Wire bytes.** The sum moves int64, twice the bytes of float32 per entry, plus one int64 exponent per
  scale block (about 8.008 bytes per entry against 4 with the default block); `grid="int32"` moves
  about 4.008 at the cost of G8's coarser grid. Throughput on NCCL or
  RCCL is not measured; the measurement is owed ([OWED_GPU.md](../OWED_GPU.md)).
* **Buffers updated in the forward.** BatchNorm running statistics in training mode update from one
  rank's units only, so the replicas differ and the run stops with TS1947.
* **Not covered.** Tensor, sequence and pipeline parallel layouts still use the paths in
  [PARALLEL.md](PARALLEL.md). Sharded optimizer state, sparse gradients (refused, TS1944) and more
  than one machine are not tested with the integer sum. Every rank receives the whole global batch,
  and checkpoints assume a file system every rank can read.
* **GPUs.** No GPU has run the integer all reduce path on this page (the float data parallel
  path of [PARALLEL.md](PARALLEL.md) ran on 2 x T4 and 4 x A10G). NCCL, RCCL and the mixed vendor byte path are owed tests, listed
  with commands in [OWED_GPU.md](../OWED_GPU.md).
