# Mixed vendor all reduce: the collective library moves bytes, Truestar does the arithmetic

Plan item 5b. Code: [src/truestar/parallel/transport.py](../src/truestar/parallel/transport.py) and
[src/truestar/parallel/fixedpoint.py](../src/truestar/parallel/fixedpoint.py). GPU tests owed:
[OWED_GPU.md](../OWED_GPU.md).

## The problem

A data parallel job whose ranks sit on NVIDIA and AMD GPUs needs one gradient sum that every rank
agrees on bit for bit. NCCL and RCCL do not share a reduction kernel, and a float sum depends on the
order of its additions: ring, tree and the chunking of each algorithm add the same summands in
different orders and round differently. So a float all reduce across vendors, or across two versions
of one library, gives no bitwise guarantee. HetCCL (arXiv 2601.22585) is a heterogeneous collective
library that makes no bitwise claim.

## The design

1. **An integer grid.** `fixedpoint.py` encodes every float summand onto an int64 grid that every rank
   agrees on (one exponent per scale block of 1024 entries, agreed by an int64 MAX reduce). Integer
   addition is associative and commutative, and the headroom lemma in `fixedpoint.py` keeps every
   partial sum inside int64, so the sum is the same integers in any order.
2. **Truestar does every arithmetic step.** `exact_all_reduce(t, tr, mode="bytes")` reduces by an all
   to all of byte chunks, an int64 fold of this rank's chunk in Truestar code, and an all gather of the
   folded chunks (`reduce_by_bytes`). The collective library moves `uint8` buffers and adds nothing.
   `mode="native"` hands the int64 SUM or MAX to the library instead; integer reduction is exact in
   any order, so both modes give the same bits on a correct transport, and the bytes mode keeps the
   result independent of which reduction kernels a vendor ships.
3. **A transport is trusted after a bit transparency gate.** `check_bit_transparency(tr)` runs every
   identity path of the transport and compares what arrives with what the sender built, byte for byte.
   Any difference raises TS1943 (`transport_not_bit_transparent`) on every rank. Bad options are TS1944.

## The identity paths and what the check sends on each

Payloads are built from (seed, path, source, destination, length) with no communication, so every
rank rebuilds every peer's payload and compares locally. Each payload longer than 560 bytes begins
with these patterns, each section on an 8 byte boundary; a shorter payload takes an 8 byte aligned
window of the 560 that depends on the sender, so short payloads of different ranks differ:

* all 256 byte values;
* int64 minimum, maximum, 0, -1, 1 and minimum + 1;
* for float64, float32, float16 and bfloat16 bit patterns: positive and negative zero, the smallest
  and largest subnormals, the smallest normal, the largest finite value, both infinities, the quiet
  nan, quiet nans with payloads, negative nans and signalling nans;

then seeded random bytes. The lengths default to 0, 1, 7, 8, 255, 4097 and 65537 bytes.

| path | what is checked |
|---|---|
| `all_gather_bytes` | every rank receives every rank's payload, in rank order |
| `all_to_all_bytes` | chunk j of rank s arrives at rank j as the chunk from s |
| `broadcast_bytes` | from every source rank; the receivers pass a buffer of other bytes, so an untouched input cannot pass |
| `send_bytes` / `recv_bytes` | every ordered pair of ranks up to 4 ranks, both directions of the ring above 4 (`pairs="all"` forces every pair); one pair at a time |
| `all_reduce_int64` SUM | against the exact Python integer sum of summands of magnitude up to `(2**63 - 1) // world`, the bounds included |
| `all_reduce_int64` MAX | against the Python max, with int64 minimum, maximum, 0 and -1 at the same positions on every rank |
| `reduce_by_bytes` SUM | the bytes mode reduce, against the same Python sum |

The verdict travels on two paths: an all gather of each rank's earliest failure (every field next to
its bitwise complement, so a record changed in transit shows as malformed), then an int64 MAX of a
failure flag. A failure seen on either path raises TS1943 on every rank; the message names the path,
source, destination, length and the offset of the earliest differing byte. On success every rank
returns the same report: paths, checks, bytes moved, world and transport name.

`FaultyTransport` wraps a transport and changes one path, on one rank or on all: flip one bit,
canonicalise float32 nan payloads, turn float32 negative zero positive, or drop the last byte.

## What is proven on CPU today

`tests/test_transport_bits.py`, on gloo processes at 2, 3, 4 and 8 ranks (one spawned group per world
size, all groups at once) and on `LoopbackTransport`:

* `check_bit_transparency` passes on `TorchDistTransport` (gloo), with the same report on every rank,
  at the default pairs and with every ordered pair; and on a subgroup without rank 0 (3 or more ranks).
* `exact_all_reduce` bytes mode, native mode and one bucket bytes mode all equal the exact Python
  integer sum and max for 4 random trials per op: up to 2999 int64 entries, random bucket splits with
  empty buckets, sum summands up to `(2**63 - 1) // world` in magnitude with the bounds among them.
* each of the 4 faults on each of the 5 fault paths (all gather, all to all, broadcast, recv, int64
  all reduce), applied on the last rank alone, raises TS1943 on every rank with the faulty path named.
* bytes mode calls no torch.distributed all reduce and moves `uint8` buffers; native mode calls an
  int64 all reduce and no float one.
* on `LoopbackTransport` the check passes and every fault on its 4 paths raises TS1943.

These prove the gate and the arithmetic on gloo over local TCP. They prove nothing about NCCL or RCCL.

## What is owed on GPUs

`tests/test_transport_gpu.py` holds the same checks on device buffers over NCCL and over RCCL, the
staged gloo path a mixed vendor job uses, a 1 NVIDIA + 1 AMD pair, and the int64 throughput
measurement. They skip on boxes with fewer than 2 GPUs. Node ids, hardware, commands and the meaning
of a pass or a fail are in [OWED_GPU.md](../OWED_GPU.md).

## Limits

* **Wire bytes.** An int64 entry is 8 bytes against 4 for float32, plus one int64 exponent per scale
  block of 1024 entries: 8 + 8 / 1024, about 8.008 bytes per entry against 4.
* **A bridge between vendors.** NCCL and RCCL do not join one communicator, so a byte path between
  vendors needs a bridge such as gloo over TCP or host staging. Its cost is not measured.
* **Throughput, NCCL on T4 only.** On 4x T4 (dev record, 2026-12-16, world 2, 2**24 entries, median
  of 3 runs) an int64 all reduce took 0.0341 s against 0.0168 s for float32 (2.03x), and the int64
  bytes mode 0.533 s (about 31x float32). RCCL and the mixed vendor bridge are still owed
  (OWED_GPU.md, "Ran on the wave 07 record boxes").
* **The gate covers what it sends.** A pass covers the check's payloads at its lengths on that
  transport, library version and topology; a transport that changed bytes in another case would not
  be caught by it.
