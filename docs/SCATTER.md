# Scatter add: the order rule and owner computes gather

`scatter_add(x, index, src) dim` adds `src[p]` at `x[p with dim replaced by index[p]]` for every
position `p` (the IR op, [AUTODIFF.md](AUTODIFF.md)). It is the backward of every op that moves
entries: `gather`, `index_select` (an embedding lookup), `index`, `sort` and `topk`.

## The order rule

When several positions name the same output entry, their terms are added one at a time, in
increasing position along `dim`, starting from the entry of `x`:

    out[r, c] = (((x[r, c] + src[m1, c]) + src[m2, c]) + ...)      m1 < m2 < ... the positions with index r

One rounding per add, in the input's dtype (float32 or float64). The float64 reference
(`ir/reference.py`) writes it the same way, the column walker of `compiler/gather_native.py` (one
lane per column walking the index in order) computes it on CUDA and on the CPU, and torch's CPU
`scatter_add_` gave the same bits on every row scatter tested. No atomics take part, so a run, a thread count or a device
never changes the order.

## Owner computes gather on the CPU

A scatter of whole rows (an embedding gradient or an `index_select` backward: `dim` 0, 2D, the
index the same along its columns, `index[m, c] = ids[m]`) runs as owner computes gather
(`compiler/scatter_owner.py`, since 2026-12-06):

1. one stable counting sort of the ids: count each id, take the exclusive scan of the counts (the
   segment offsets), then place every position at its id's cursor in increasing position, so
   segment `r` lists the positions with id `r` in increasing order;
2. each output row (its owner) copies its row of `x` and adds the source rows of its segment in
   that order. One parallel iteration per output row writes that row and nothing else.

The additions and their order are the column walker's, so the bits are the same. The tests compare
the two and torch bit for bit on random ids, 3 distinct ids over 1000 positions, a single id,
mostly empty segments, negative ids, every integer index type, strided operands, an index
narrower than `x`, NaN payloads (a quiet and a signalling one), +inf with -inf and -0 terms, and 1
against 2 threads (tests/test_scatter_owner.py). Where two NaNs meet, the sum is the first operand
(the running sum) quieted, on every platform; torch's Windows build adds the two the other way
round and keeps the second payload, so there the test checks Truestar's value directly. An id outside `[-rows, rows)` sets the same flag
as before and the call raises TS504 naming the op.

**One sort per id vector and call.** The order depends on the ids alone, so every row scatter of
one program call that reads the same ids (two tables indexed by one token tensor) reuses it: a per
call `SortCache` keeps each order with a copy of its ids and gives it back when a later scatter's ids are equal entry by entry. Equal entries, not the
tensor's identity, decide a hit, so a reused buffer cannot return a stale order. The order costs
`(2 * rows + 1 + 2 * M) * 8` bytes, in the memory plan as the step's workspace ("embedding gradient
id order") and kept to the end of the call.

**Where it runs.** Any 2D dim 0 scatter whose index repeats one id per row and is at most 64 times
longer than its column count. A longer index over few columns (token counts over a vocabulary)
keeps the torch step, as it did before: measured below, the owner form is 0.89x the torch step at
8 threads there. Every other scatter keeps the column walker. `gather_native.SCATTER_OWNER = False` keeps the
column walker for row scatters too, to time the two (same bits). The library step's report entry
names the form that ran (`owner rows` or `column walker`).

### Measured (dev only, CPU)

`scripts/bench_scatter_owner.py`, an Intel Xeon Platinum 8488C, torch 2.15.0 CPU, median of 15
calls, zeros `x` of `[V, H]` float32 as in an embedding gradient. Every form gave the same bits on
every shape.

| V | H | M (tokens) | threads | column walker ms | owner ms | speedup | torch `scatter_add_` ms |
|---|---|---|---|---|---|---|---|
| 32768 | 768 | 256 | 2 | 36.3 | 24.6 | 1.47x | 25.2 |
| 32768 | 768 | 2048 | 2 | 48.0 | 26.0 | 1.85x | 25.0 |
| 32768 | 768 | 8192 | 2 | 82.2 | 26.8 | 3.07x | 25.8 |
| 32768 | 512 | 32768 | 2 | 225.1 | 21.7 | 10.39x | 23.1 |
| 32768 | 768 | 256 | 8 | 12.8 | 9.9 | 1.30x | 9.8 |
| 32768 | 768 | 2048 | 8 | 17.1 | 10.7 | 1.60x | 10.6 |
| 32768 | 768 | 8192 | 8 | 25.9 | 11.1 | 2.33x | 11.7 |
| 32768 | 512 | 32768 | 8 | 58.8 | 7.9 | 7.40x | 8.5 |
| 64 | 768 | 16384 | 8 | 12.3 | 0.44 | 28.2x | 0.39 |
| 32768 | 64 | 32768 | 8 | (torch step) 0.42 | 0.48 | 0.89x | 0.39 |

The 32768 by 768 output is 96 MiB, and copying `x` into it is most of the owner time: the sort
alone is 0.04 to 0.20 ms. A whole compiled embedding gradient program (V 32768, H 768, M 8192,
`index_select` then its gradient) went from 110.8 to 52.1 ms per call at 2 threads and from 40.2
to 22.5 ms at 8 threads. Twelve scatters sharing one id vector (V 32768, H 64, M 8192) took 2.0 ms
with one sort and 3.0 ms with a sort each at 8 threads (5.9 and 7.2 ms at 2 threads).

## The order free variant (opt in)

`order="order_free"` (`scatter_owner.scatter_rows`), or `TRUESTAR_SCATTER_ORDER=order_free` for
compiled CPU programs, sums each owner's terms (its entry of `x` and its source entries) with the
order free sum of [ORDER_FREE_SUM.md](ORDER_FREE_SUM.md): every term becomes an exact integer on
the grid of the column's largest exponent, the integers are added, and the total is rounded to
float32 once. Any order of the ids gives the same bits. These are other bits than the position
order sum, usually closer to the exact sum, so it is never the default.

* float32 terms; float64 rows keep the position order (the step entry says `owner rows`), and the
  function refuses float64 with TS1080, as it does more than `2**24 - 2` source rows.
* NaN terms give the canonical NaN, +inf with -inf gives NaN, a zero total is +0 even from -0 terms
  (the order free sum's rules).
* Its own goldens: equal bit for bit to `order_free_sum_numpy` row by row, the same bits under 4
  permutations of the ids where the position order changes, and a SHA-256 digest of each variant
  on an integer generated case (tests/test_scatter_owner_order_free.py). A compiled program with
  the switch passes its float64 check on its opening call.
* Any other value of the switch is refused when compiling (TS2151).

## The GPU

On CUDA the embedding gradient already runs as a counting sort and one program per output row
(`gather_native._scatter_rows`, 2026-11, docs/history/TRAINING_LOG.md): integer atomics for the
counts (exact in any order), one program placing positions in increasing order, then the owner sum,
the same bits as the column walker. It sorts once per scatter; reusing the order across scatters
and the order free variant run on the CPU, not yet on CUDA. Under CUDA graph replay a sort cannot read its counts
back to size a launch, so its cost follows the buffers' capacity (all `rows` segments, all `M`
positions) and not the live ids; the replay timing is owed on a GPU and not measured yet.

Timing on the L40S (dev record, 2026-12-16, clocks locked at 1500 MHz, 32K vocabulary,
`scripts/bench_scatter_owner.py --device cuda --reps 30`,
[data/owed07/scatter_cuda_l40s.json](data/owed07/scatter_cuda_l40s.json)): the owner sum is SLOWER than
both torch paths at every size measured.

| H, positions M | Truestar owner sum | torch atomics | torch deterministic | Truestar / deterministic |
|---|---|---|---|---|
| 768, 8192 | 1.332 ms | 0.397 ms | 0.605 ms | 2.2x slower |
| 1024, 16384 | 2.334 ms | 0.677 ms | 0.920 ms | 2.5x slower |
| 512, 32768 | 3.797 ms | 0.392 ms | 0.482 ms | 7.9x slower |
| 64, 32768 | 3.522 ms | 0.046 ms | 0.175 ms | 20x slower |

Every repeat gave the same bits, and the largest error against float64 was 1.35e-06. In these four rows
the Truestar time follows M more than H.

## Codes and switches

| | |
|---|---|
| TS504 | an id out of range (the run raises after it, naming the op) |
| TS1080 | the order free variant on float64 or on too many rows |
| TS2150 | `scatter_owner` called on a layout, device or dtype it does not take |
| TS2151 | an unknown order in `TRUESTAR_SCATTER_ORDER` or the `order` argument |
| `gather_native.SCATTER_OWNER` | `True` (default) owner rows on the CPU, `False` the column walker (same bits); a module flag for timing, not an environment switch since 2026-12-09 |
| `TRUESTAR_SCATTER_ORDER` | `position` (default) or `order_free` (other bits) |
