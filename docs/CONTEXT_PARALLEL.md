# Context parallel and sparse attention: the same bits at every cp

`truestar.parallel.context` trains causal attention with the sequence sharded over a context parallel
(cp) group, and the loss, every gradient and every updated weight are bitwise the same at cp = 1, 2, 4.
It is a working design with a CPU proof (gloo processes) and a one GPU proof; the long context numbers
below are estimates from formulas.

```python
import torch
from truestar.parallel.context import ContextLayout, run_threads, cp_attention_forward, cp_attention_backward

lay = ContextLayout(seq=256, cp=4, block=32)          # seq a multiple of 2 * cp * block (4096 and 128 at scale)
Q, K, V, dO = (torch.randn(2, 256, 16) for _ in range(4))  # [heads, seq, head_dim]
def rank(links):
    r = links.rank
    q, k, v = (lay.shard(x, r, 1) for x in (Q, K, V))  # [heads, seq / cp, head_dim] each
    o, lse, saved = cp_attention_forward(q, k, v, lay, links)
    return cp_attention_backward(lay.shard(dO, r, 1), saved, links)
dq_dk_dv = run_threads(4, rank)                        # or one gloo process per rank: GlooLinks()
```

## Layout and causal balance

The S tokens are cut into 2 cp chunks of L = S / (2 cp) tokens; rank r holds chunk r and chunk
2 cp - 1 - r. Chunk c sees c + 1 chunks of keys, so every rank has (r + 1) + (2 cp - r) = 2 cp + 1 chunk
pairs of causal work. A chunk is cut into tiles of `block` tokens. The tile is the unit of every
product: every matmul has the shape [block, D] x [D, block] whatever cp is, so a tile computes the same
bits on whichever rank holds it.

## One canonical order

Floating point sums give different bits in a different order, so the result must not depend on which
rank holds a tile or when a message arrives. Everything folds in an order fixed by S and `block` only:

| quantity | fold order |
|---|---|
| forward state of query tile i (running max m, sum l, output acc) | key tiles j = 0, 1, ..., i, increasing |
| dq of query tile i | key tiles j increasing |
| dk, dv of key tile j | query tiles i = j, j + 1, ... increasing |
| weight gradients and the loss of a model | pairwise tree over the global tile index (`tree_over_tiles`) |

The forward update per tile is the online softmax with a guarded base:
`m' = max(m, rowmax s)`, `b = m' (0 where m' = -inf)`, `l' = l exp(m - b) + rowsum exp(s - b)`,
`acc' = acc exp(m - b) + exp(s - b) v`; at the end `o = acc / l` and `lse = b + log l`. The backward
recomputes `p = exp(s - lse)` from the saved log sum exp, with `delta = rowsum(do * o)` per query row.

A ring of ranks folds blocks in arrival order (own chunk first, then the neighbour's): at cp = 2 query
tiles see their keys in another order than at cp = 1, and the bits differ (504 of 512 output entries at
seq 64; `order="arrival"` keeps that fold as the tests' negative control).

## Schedule

**Forward.** Each rank walks the key tiles in increasing global order. Tile j's k and v are relayed from
the owner to the ranks whose chunks need it (owner, then the other ranks in the order of their chunks).
A rank folds tile j into each of its query tiles that sees it. A rank waits only for tile j, which
depends only on tiles before j, so there is no cycle. Memory: the rank's own q, k, v, the per query
tile state, and the tiles in flight.

**Backward.** The dk, dv accumulator of key tile j must fold the query tiles in increasing order, and
those live on several ranks. So the accumulator travels with k_j and v_j along the chain of chunks that
need tile j, in increasing chunk order. Each hop adds the chunk's query tiles in order. The last rank
sends dk_j, dv_j to the owner. Each rank runs its jobs (key tile j, own chunk c) sorted by
(j + c, c). A job waits only for the job (j, previous chunk), whose key is smaller, so no rank waits on
a cycle. The chain of a tile runs one step behind chunk by chunk while every rank works on other tiles.
The start up skew is 2 cp jobs out of about (2 cp + 1) L / block per rank. dq is local and folds in
increasing j, because a rank's jobs for one chunk run in increasing j. Messages are point to point
with tag 4 j + kind, unique per (source, destination, tag) (a chain visits a rank pair once per
direction), so the posting and arrival order never matter. A rank waits for its own sends once the
schedule passes the receiver's key for them, so their buffers are freed as the schedule runs. gloo
marks a send complete only in `wait`, and keeping every send until the end held O(S) per rank.
The wait closes no cycle: the rank with the smallest current key only waits for receivers that have
already passed that key.

Measured on a 16 core Linux server (CPU gloo, 2026-12-01), per rank peak memory growth in MB, heads 2, head dim 64,
block 128:

| seq | cp 1 | cp 2 | cp 4 |
|---|---|---|---|
| 16384 | 158.7 | 96.3 | 55.4 |
| 32768 | 320.1 | 180.7 | 97.8 |
| slope per 16384 tokens | 161.4 | 84.4 (0.52x) | 42.4 (0.26x) |

The slope falls as 1 / cp. The rest is a constant per process overhead.

**Weight gradients.** Per token layers run on tiles of `block` rows (the same matmul shapes at every
cp). Each tile's weight gradient partial is summed by the pairwise tree over the global tile index.
When seq / block is a power of two, a chunk is an aligned subtree: a rank sums its two subtrees, one
all gather brings the 2 cp roots, and every rank finishes the same tree top.
(A reduce scatter version cuts the parameter into element slices: each rank finishes the tree top for
its slice, then one all gather. Each element's tree is independent, so the bits are the same.)

## Sparse attention (indexer top k)

`select_topk_keys` scores keys like a token sparse indexer (DeepSeek V3.2, GLM 5.2):
`sum_h w_h relu(q_h . k)`, causal. It keeps the top k per query, ties by `truestar.moe.TIE_RULE` (larger
score first, equal scores to the lower key index, the rule the DSA importers use). Rows are scored one
tile at a time, so the selection has the same bits at every cp. The indexer keys are small (one head,
d_I values per token), so every rank all gathers them.

The attention reads only the selected keys:

* each rank computes which key tiles its two chunks need (one all gather of a [2 cp, S / block] bit
  table), and a tile is relayed only to those ranks; the dk, dv chain visits only those chunks;
* a (query tile, key tile) pair with no selected key is skipped.

The skip is exact. A row (or a key column in the backward) with no selected key in the tile keeps its
old state through `torch.where`, so visiting the tile changes no bit, signed zeros included. So the
sparse result is bitwise the dense masked computation that visits every causal tile (`visit_all=True`),
at cp 1, 2 and 4. The saving is compute (tile pairs visited) and, when selections are local, exchange:
measured 4 ranks, 128 tokens, a selection near the start: under half the bytes of the dense masked
visit. With a 2048 key selection spread over a 1M sequence, almost every tile holds a selected key for
some query of a chunk, so the exchange stays near dense. The win there is the S k instead of S^2 / 2
products. A row level gather (only the selected k and v rows) is the next step, and it keeps the
bits only if the gathered rows fold in the canonical key order.

## Composition with data parallel

The groups form a cp x dp grid. Inside a cp group the sums are the canonical tile order above, so the
step does not depend on cp. Across dp replicas the weight gradients use the existing fixed order rank sum
(`DeviceComm(order="fixed")`, docs/PARALLEL.md), which equals one device with gradient accumulation in
rank order. So (cp, dp) = (4, 2) equals (1, 2) bitwise, and (1, 2) equals one device with accumulation 2
by the data parallel proof. The optimizer state can be sharded over the cp x dp ranks, because the
update is elementwise.

## 1M tokens: memory and exchange (ESTIMATES)

`python scripts/cp_long_context_estimate.py` (formulas in its docstring). Model shapes are assumed:
1B class = 16 layers, width 2048, 32 heads, 8 kv heads, head dim 64; 8B class = 32 layers, width 4096,
32 heads, 8 kv heads, head dim 128. Full recompute per layer, bf16 values, float32 dk, dv accumulators.
The link and compute seconds assume 400 GB/s and 400 TFLOP/s.

| model | cp | tokens per rank | activations GB | optimizer GB (sharded over cp) | fwd exchange GB | step exchange GB | step TFLOP per rank | exchange s | compute s |
|---|---|---|---|---|---|---|---|---|---|
| 1B class | 8 | 131,072 | 17.7 | 2.5 | 30 | 165 | 32,825 | 0.4 | 82 |
| 1B class | 16 | 65,536 | 8.9 | 1.2 | 32 | 169 | 16,413 | 0.4 | 41 |
| 1B class | 32 | 32,768 | 4.4 | 0.6 | 33 | 170 | 8,206 | 0.4 | 21 |
| 1B class | 64 | 16,384 | 2.2 | 0.3 | 34 | 171 | 4,103 | 0.4 | 10 |
| 8B class | 8 | 131,072 | 52.6 | 16.1 | 120 | 661 | 134,521 | 1.7 | 336 |
| 8B class | 16 | 65,536 | 26.3 | 8.0 | 129 | 674 | 67,260 | 1.7 | 168 |
| 8B class | 32 | 32,768 | 13.2 | 4.0 | 133 | 681 | 33,630 | 1.7 | 84 |
| 8B class | 64 | 16,384 | 6.6 | 2.0 | 135 | 684 | 16,815 | 1.7 | 42 |

Memory per rank is O(S / cp). The exchange per rank and step is about S tokens of k and v per layer,
whatever cp is (any scheme that circulates keys has this property). Compute falls as S^2 / cp, so at
1M tokens the exchange is a small part of the step at every cp shown. With the top k = 2048 sparse
variant, attention products fall by about S / (2 k) = 256x, and the exchange then matters more.

## Limits (2026-11-30)

* The proof is CPU (gloo processes) and one GPU (two gloo ranks on one device). Messages go through
  host memory with gloo; NCCL ignores tags, so a NCCL path needs one communicator per message kind
  or a fixed pair order.
* Tiles are torch matmuls of fixed shape. The bits match across cp because the same shapes run on the
  same library and device. Equality across devices or libraries is the separate cross vendor question.
* `tree_over_tiles` needs seq / block to be a power of two.
* No fused kernel yet. The tile loop is Python, so the CPU and GPU timings are correctness runs, not
  speed claims.
