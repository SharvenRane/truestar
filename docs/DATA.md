# Deterministic data loading and exact resume

First written 2026-11-24.

Code: `src/truestar/data/` (loader, sources, collate, keyed augmentation, error codes) and
`src/truestar/train/checkpoint.py` (the checkpoint file). Tests: `tests/test_dataio.py`. Evidence:
`scripts/data_vs_torch.py`, `results/data_loader/data_vs_torch.json`.

## The problem

A training run is only reproducible when its batches are. With `torch.utils.data.DataLoader` the
same seed gives other augmentations for another `num_workers` (each worker gets its own generator),
the sampler order is tied to torch's global generator, and resuming in the middle of an epoch means
replaying the sampler by hand. Measured here: with `torch.manual_seed(0)` and one fixed sampler
generator, one epoch of the same augmentation gave 3 different sha256 digests for 0, 2 and 4 workers.

## Use

```python
from truestar.data import Loader, ArraySource, RandomCropFlip
from truestar import train as T

loader = Loader(ArraySource(x, y), 256, seed=0, rank=rank, world=world, transform=RandomCropFlip(4),
                workers=4, mode="process", pin_memory=True, device="cuda")
trainer = T.Trainer(step, lr=sched, seed=11)        # fills the step's dropout key from (seed, step)
for batch in loader:                                 # one epoch from the current position
    trainer.train_step(*batch)
    if trainer.step_count % 1000 == 0:
        trainer.save("run.tstar", loader=loader)       # params, optimizer state, seed, loader position
# later, in a new process
trainer.load("run.tstar", loader=loader)               # the next batch is the one the old run would take
```

## What decides a batch

Every batch is a pure function of the seed, the epoch, the rank, the world size, the batch number
and the data. Nothing depends on workers, threads, the OS or the machine.

* **Order.** Epoch `e` sorts the indices by `mix(K ^ i)` with `K = rng.stream_key(seed,
  "truestar.data/order", [e])`, the element bits of the keyed RNG (docs/RANDOM.md), in uint64
  arithmetic, stable sort. `shuffle=False` keeps the index order.
* **Sharding.** Rank `r` of `W` takes positions `r, r + W, r + 2W, ...` of the order. The ranks
  never overlap and together serve every sample. By default nothing is dropped, so the last batch
  of a rank may be short and ranks may differ by one batch. `drop_last=True` serves only as many
  positions as fill whole batches on every rank.
* **Augmentation keys.** A transform is called as `transform(sample, key)` with `key =
  rng.stream_key(seed, "truestar.data/sample", [e, i])` for dataset index `i`, so a sample gets the
  same augmentation whatever its batch, rank or worker. A transform with a `batch(samples, keys)`
  method gets whole batches from sources that read batches at once; it must give the same bits as
  the per sample call (tested for `RandomCropFlip`).
* **Workers.** `workers=k` threads or processes (`mode`) compute batches ahead, at most
  `k * prefetch` in flight, and the loader hands them out in batch order whatever order they finish.
* **Shared memory.** Process workers write each batch of numeric arrays (tuples and dicts of
  them) into a slot of a ring of shared memory segments owned by the main process, which maps the
  arrays without a copy; only the structure, dtypes, shapes and offsets go through the pipe. A
  slot returns to the ring when the last array, view or tensor of its batch is gone, so a batch
  the caller keeps is never overwritten. Other batches (strings, objects, a custom collate giving
  lists) and batches larger than a slot are pickled as before; the first one sizes the slots.
  `shared_memory=False` turns it off. Only the main process creates and unlinks segments, so a
  worker that dies leaks nothing: the iteration raises TS1384, the workers stop and the next
  iteration starts new ones. `close()`, the loader's finalizer and interpreter exit unlink every
  segment; arrays still held stay readable until dropped. If the main process is killed, Windows
  frees the segments with the last handle and Python's resource tracker unlinks them on Linux.
* **Worker processes.** Each worker has its own pipe; a job goes to the worker with the fewest
  unanswered jobs, and the loader reads a job's answer from that worker's pipe (a worker answers in
  the order it got its jobs). There is no queue thread in the main process, which keeps its cost per
  batch low enough that 2 to 8 workers deliver about 2 million rows of 128 float32 features per
  second on 8 vCPUs. A worker that dies raises TS1384 as before; `close()` lets every worker answer
  the jobs it was already sent, then joins it.
* **Page locked slots.** With `pin_memory=True` and a `device` as well, each shared memory slot
  is page locked once when the ring makes it (CUDA host registration), and a batch is copied to the
  device straight from its slot: no staging copy in the main process, and the copy runs without
  blocking. The slot goes back to the ring only after an event recorded behind that copy says it is
  done, so workers never write a slot the device is still reading. A slot the driver refuses to lock
  stays ordinary memory and takes the pinned copy as before.
* **Scaling where the batch lands.** `device_scale={field: s}` (a tuple position, a dict key, or
  `None` for a batch that is one array) lets workers ship a uint8, int8 or int16 field as it is; it
  becomes float32 `field * float32(s)` after the move to `device` (on the CPU without a device).
  Every such integer is exact in float32 and its product with a float32 scale is exact in float64,
  so the float32 result has one rounding to nearest wherever it runs: the bits of
  `np.multiply(field, np.float32(s), dtype=np.float32)` in a worker. For uint8 images that is a
  quarter of the bytes through the slots and over the bus. Tests: every value of each dtype on the
  GPU against numpy (`tests/test_dataio_device.py`).
* **Next epoch.** Process workers start the next epoch's first batches (from position 0) while the
  current epoch drains, so they do not idle at the boundary. The next iteration uses those jobs only
  when it asks for exactly them (same epoch, position and settings); anything else (`set_epoch`,
  `load_state_dict`, `batches(e)`, a break) drops them. Process workers hold their own copy of the
  source, so the batches are the same bits either way; a memory mapped or folder source whose files
  change between epochs could be read early for the first few batches.
* **Position.** `state_dict()` holds the settings, the dataset length and fingerprint, the epoch
  and the number of order positions consumed across all ranks. Only batches handed to the caller
  count, not prefetched ones. `load_state_dict` refuses other settings (TS1382) or other data
  (TS1383). With `elastic=True` a run may resume with another world size: the rest of the epoch is
  re sharded, still with no overlap and no drop, but the batches then differ from the uninterrupted
  run.

## Sources

| Source | Sample `i` |
|---|---|
| `ArraySource(*arrays)` | `(a[i], b[i], ...)` of numpy arrays or torch tensors; batches read with one fancy index |
| `MemmapSource("x.npy", ...)` or `MemmapSource((path, dtype, shape))` | the same, read through numpy memory maps, reopened in each worker process |
| `FolderSource(root, suffixes, reader, labels)` | `reader(path)`, files in the byte order of their UTF-8 relative paths with `/`, so the same on every OS; `labels=True` adds the index of the top level folder |
| `LinesSource(path, parse)`, `JsonLinesSource(path)` | one line (UTF-8, `\r\n` or `\n`), indexed once by byte offset, read by seeking |

Any object with `len` and `[i]` works too. `collate` stacks tuples field by field, dicts key by key
and arrays with `np.stack`; Python ints become int64 on every OS. `to_torch` wraps the arrays
without a copy, pins them when `pin_memory=True` and CUDA is present (`loader.pinned` says whether
it did) and moves them with `non_blocking`.

## Checkpoints

A checkpoint is a `.tstar` file (docs/EXPORT.md format version 1, extended, not duplicated): the
carried tensors as params of a program with no nodes, and the JSON state under
`metadata["truestar_checkpoint"]`. Checkpoint version 2 holds the params, the optimizer state, the
step count, the history, the schedule and configuration, the hash of the step program, the RNG
seed and key input name, and the loader position. Version 1 files still load.

* **Checksums.** A sha256 per tensor and over the whole file, checked on every load (TS1386).
* **Atomic writes.** Temporary file in the target folder, flush, `fsync`, rename. A crash leaves the
  old file or the new one.
* **Same state, same bytes.** Two runs that reach the same state write identical files.
* **Step identity.** The checkpoint carries the step program's full hash and its semantic hash
  (`ir.serialize.semantic_hash`: the same encoding with the traced file and line text of each node
  cleared; sources Truestar writes, `truestar.*`, are kept). Load compares the semantic hash, so a
  step imported under another torch release, whose import moves only those line numbers (torch
  2.11 and 2.14.1 put `Tanh.forward` on lines 432 and 433), resumes the checkpoint. A checkpoint
  written before the semantic hash existed is compared by the full hash.
* **Refusals.** Another step program, names, dtypes or shapes: TS1388. Another seed, or a loader
  passed to a checkpoint saved without its position: TS1389. Unknown checkpoint version: TS1387.

`truestar.train.checkpoint.save(path, tensors, state)` and `load(path)` serve code that does not
use `Trainer`.

### Asynchronous and sharded writes

`step.save_async(path, state, loader=loader)`, `step.save_replica_async(folder, state, loader=loader)`
and `fit(..., async_checkpoint=True)` write the file on one writer thread, so a step does not wait for
the disk. The state is copied (and the loader position read) before the call returns, so the next
step may update it at once; the file is byte for byte what the synchronous call writes, and saves
finish in the order they were started. The call returns a `SaveHandle` (`result()` is the path or
the writer's error; `truestar.interop.flush_saves()` waits for all and raises the first error, also
one whose handle was dropped). `fit` waits for its last write and raises a write error before it
returns. A bad name, dtype or metadata is raised at the call.

`truestar.interop.save_sharded(tensors, folder, max_shard_bytes=...)` writes a Hugging Face style
sharded checkpoint: `model-00001-of-0000N.safetensors` files of at most the size given (a larger
tensor gets its own) and `model.safetensors.index.json`; what fits in one shard is a plain
`model.safetensors`. Tensors are placed in sorted name order, so the same tensors give the same
bytes. The index is written last and shards of an earlier save with other names are removed after
it, so a save that stops half way leaves no index. `load_weights`, `open_checkpoint` and the
`safetensors` package read it, the index and the shards checked against each other first.
`save_sharded_async` runs it on the writer thread.

### The native step (`truestar.train_step`, `truestar.fit`)

`step.save(path, state, loader=loader)` adds the loader position to the safetensors checkpoint
(metadata key `truestar.loader`) and `step.load(path, loader=loader)` restores it (TS1389 when the
file has none). `truestar.fit(step, state, loader, checkpoint=path)` saves it by itself, so

```python
state, _ = truestar.fit(step, step.init(p0), loader, steps=1000, checkpoint="run.safetensors")
# later, in a new process
state = step.load("run.safetensors", loader=loader)
state, _ = truestar.fit(step, state, loader)      # the batches the uninterrupted run would take
```

`fit(steps=k)` takes exactly `k` batches from the iterable. Before 2026-11-29 it took batch `k + 1`
and dropped it, so the loader position (and a checkpoint of it) skipped a batch no run trained on
(`test_fit_takes_no_batch_it_does_not_train_on` fails on the old code).

### Replica checkpoints (sharded state, no gather)

```python
step.save_replica("ck/step_1000", state, loader=loader)   # on every replica, no collective
state = step.load_replicas("ck/step_1000", loader=loader)  # this replica's share, any replica count
```

Each replica writes `replica-<rank>-of-<world>.safetensors` with the parameters it owns and their
optimizer slots (`shard=1` and `shard=2`; an unsharded state is written by replica 0, the others
write an empty part), so no replica ever holds the gathered state, which `step.save` needs. Every
part is atomic (fsync, then rename) and carries a sha256 over its tensors, the step count, the
step hash and a math hash: the hash of the gradient program and the config without the layout
(`data_parallel`, `accumulate`, `shard`). `load_replicas` accepts parts written by any number of
replicas into a step of any layout with the same math, and refuses a lost part or mixed steps
(TS1700), a changed byte (TS1701) and another model, loss or optimizer (TS1702). The whole state
assembled from the parts is bit for bit what `gather_state` gave on the saving replicas, and a
step from the loaded share equals a step from the share in memory, bit for bit (2 gloo processes,
replicated, `shard=1`, `shard=2`, then read by one process). A loader saved with another replica
count resumes as an elastic resume.

## Buckets (multi resolution, added 2026-11-30)

```python
import numpy as np
from truestar.data import ArraySource, BucketLoader

sizes = [(1, 64, 64), (17, 64, 96)] * 50                # one bucket key per item: frames, height, width
keys = [sizes[i] for i in range(100)]
loader = BucketLoader(ArraySource(np.arange(100)), {(1, 64, 64): 8, (17, 64, 96): 2}, keys, seed=0,
                      rank=0, world=2)
assert len(loader) == 3 + 12                             # 50 // (2 x 8) and 50 // (2 x 2) global batches
```
```

Code `src/truestar/data/buckets.py`, tests `tests/test_dataio_buckets.py`, bench
`scripts/bucket_loader_bench.py`. Every batch holds items of one bucket, so a step sees one latent
shape (and a compiled step with symbolic sizes, docs/NN.md "Flow transformers", serves them
all from one program). The plan of epoch `e` is a pure function of the seed, `e`, the world size,
the bucket of every item and the batch sizes:

* buckets are numbered in the sorted order of their keys; bucket `b` lists its items in index order
  and sorts them by `mix(K_b ^ i)`, `K_b = rng.stream_key(seed, "truestar.data/bucket", [e, b])`;
* the list is cut into global batches of `world * batch_size(b)` items; the rest of a bucket (fewer
  items than one global batch) is not served that epoch, a shuffled epoch leaving out other items;
* the global batches of all buckets are ordered by `mix(K ^ g)`, `K = rng.stream_key(seed,
  "truestar.data/bucket_order", [e])`, g the batch's place in the bucket major list;
* rank `r` takes positions `r, r + W, ...` of each global batch.

So every rank takes the same number of steps, and step k of every rank is from the same bucket
(collective steps never wait on a rank with an extra batch). `batch_size` may differ per bucket
(larger batches for small resolutions keep tokens per step near constant). Transforms get the
per sample keys of `Loader`. The position is the number of global batches served; `state_dict()`
adds the bucket fingerprint (keys, every item's bucket, the batch sizes), and a resume serves
exactly the batches the uninterrupted run would (tested at every batch boundary of an epoch, through
JSON, and with process workers). Refused: other buckets (TS1383), a plain `Loader` state, another
seed or world size, or `elastic=True` (TS1382). Process workers with shared memory, thread workers and
no workers give the same batches (tested); the shared memory slots size themselves on the first
batch and grow when a larger bucket comes (the larger batch is pickled once).

## Streams

```python
from truestar.data import StreamLoader, json_lines, npy_rows
loader = StreamLoader(shard_files, 256, reader=json_lines, seed=0, window=4096, rank=rank, world=world,
                      transform=tokenize)
```

For data stored as shard files and read as a stream of records (no length or random access needed).
Epoch `e` orders the shard files by a keyed order of its own (`truestar.data/shards`), and rank `r`
reads positions `r, r + W, ...` of it, so ranks never read the same file. A rank's records are cut
into consecutive windows of `window` records across file ends, and each window is served in a keyed
order (`truestar.data/window`, keyed by epoch, rank and window number): memory is one window. A
transform gets `rng.stream_key(seed, "truestar.data/record", [e, r, n])` for the record's place
`n` in the rank's unshuffled stream, so the same record gets the same augmentation whatever the
batch size. `state_dict()` holds the settings, the files' names and sizes, the epoch, the records
handed out in batches and where the current window starts (file and record): a resume opens that
file, skips to that record (by index for a reader that returns a sequence such as `npy_rows`, else
by reading) and serves exactly the batches of the uninterrupted run. Tested at every batch boundary
of an epoch, for both reader kinds, through JSON, and through `fit` with a native step. Refusals:
TS1703 (fewer files than ranks, a missing file, a bad size), TS1704 (other settings or files).

## Measured

**Exact resume** (`test_exact_resume_n_plus_m_equals_uninterrupted`): an MLP with dropout imported
with `training=True`, label smoothed cross entropy, AdamW with weight decay, clipping and a warmup
cosine schedule, a shuffled loader with 2 worker threads and 6 batches per epoch. 4 steps, save,
new trainer and new loader in fresh objects, load, 6 more steps, against 10 straight steps across
the epoch boundary: every param and optimizer tensor `torch.equal`, the history equal, the final
checkpoint bytes equal. Three mutations each break a test: not restoring the loader position,
keying augmentation by batch number instead of sample, and handing out batches out of order.

**Determinism** (`results/data_loader/data_vs_torch.json`, 8192 samples of `[3, 32, 32]`, pad 4
crop and flip, batch 256): the epoch digest is identical for 0, 1, 2 and 4 threads, 2, 4 and 8
processes with shared memory, 4 pickling processes, a second process, and a Linux machine (Modal, Python 3.12) against Windows 11 (Python
3.10): `dcd3b6da624d...`. The data tests (24 with the shared memory ones) pass on Linux with an L4, including the pinned memory
transfer being bitwise equal to the CPU batch. torch's DataLoader gave 3 different digests for 3
worker counts.

**Throughput** (Windows 11, 24 logical CPUs shared with other jobs at about 75 percent load,
50,000 samples, batch 256, samples per second, median of epochs 2 to 4; noisy within about 30
percent, so read the columns side by side). `shm` is the default process transfer, `pickle` is
`shared_memory=False`, the transfer before shared memory:

| case | workers | truestar shm | truestar pickle | torch DataLoader |
|---|---|---|---|---|
| plain, no per sample work | 0 | 378k | | 253k |
| plain | 2 processes | 393k | 106k | 156k |
| plain | 4 processes | 394k | 123k | 249k |
| plain | 8 processes | 599k | 114k | 469k |
| crop and flip (batched transform) | 0 | 117k | | 53k |
| crop and flip | 4 threads | 140k | | no thread mode |
| crop and flip | 2 processes | 179k | 76k | 62k |
| crop and flip | 4 processes | 190k | 90k | 102k |
| crop and flip | 8 processes | 185k | 90k | 175k |
| crop and flip (per sample calls) | 0 | 64k | | |
| crop and flip (per sample calls) | 2 processes | 91k | 68k | |
| crop and flip (per sample calls) | 4 processes | 252k | 106k | |
| crop and flip (per sample calls) | 8 processes | 203k | 97k | |

A second run under the same load gave the same picture (crop and flip, 2/4/8 processes: shm
155k/228k/186k, pickle 85k/100k/99k, torch 89k/142k/124k). Shared memory roughly doubles process
worker throughput: the pickled path is capped near 100k samples/s by pickling, the pipe and
unpickling about 3 MB per batch in the main process, whatever the worker count. The single process
paths are faster than torch's because whole batches are read with one index and keys are computed
per batch. Threads only help when the per sample work releases the GIL (file reads, numpy on large
arrays); with small per sample numpy calls 4 threads were slower than 0 workers. Beyond 4 workers
the shared machine was the limit in these runs.

## Limits

* Shared memory covers batches of numeric arrays in tuples and dicts; anything else is pickled.
  The default collate, whole batch reads of `ArraySource` and `RandomCropFlip.batch` build the batch
  in its slot; a custom collate or another transform's output is copied into the slot once.
* Without `drop_last`, ranks can differ by one batch per epoch. Collective training steps then need
  the caller to handle the extra batch, as with any no drop sharding.
* A source's fingerprint is cheap (array shapes, file names, file sizes), not a hash of the
  contents. Data changed in place with the same sizes is not detected.
* `elastic=True` resumes keep no overlap and no drop but are not batch for batch identical to the
  uninterrupted run, and are refused with `drop_last=True`.
* Streams: ranks read whole files, so they serve as many records as their files hold and can differ
  by more than one batch; collective steps need equal batch counts (drop or pad). A stream resume
  needs the same world size. No worker processes yet: records are read and transformed on the
  calling thread. Skipping to a record of a plain iterable reader reads the file up to it.
* Replica checkpoints are files on a shared or local file system, one folder per saved step; there
  is no object store writer. Asynchronous writes use one thread and copy the state in memory first, so
  they need room for a second copy of what they save.
