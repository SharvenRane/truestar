# Kernel IR

First written 2026-11-24. Code: `src/truestar/kernel/`.

The kernel IR is the loop level below the tensor IR. A tensor level lowering pass produces kernels
in this IR; this layer fuses them, generates GPU code (Triton for NVIDIA, Metal Shading Language
for Apple GPUs, docs/METAL.md) or CPU code (numba), caches the compiled result by a hash of the IR,
and checks every compiled kernel against a float64 reference.

## 1. Concepts

* **Size**: an `int`, or a `Sym` (symbolic size) bound from input shapes at call time. A kernel
  compiled with symbolic sizes is reused for every concrete size; nothing recompiles when a
  symbolic dim changes, apart from the Triton block size buckets noted under limits.
* **Axis**: a named iteration axis with a size. Output axes are iterated in parallel; reduction
  axes are bound by a `Reduce`.
* **Buffer**: a named input with a shape (sizes) and a dtype (`float16`, `bfloat16`, `float32`,
  `float64`). Any strides are accepted at run time.
* **Expr**: an immutable expression tree that compares structurally. Equal subtrees are shared,
  which gives common subexpression elimination for free and a stable text form for hashing.
* **Output**: `name[axes] = expr` with a dtype. The expr may only use its own axes freely; every
  other axis must be bound by a reduction.
* **Kernel**: a list of outputs. Its inputs are the buffers its expressions load.

A kernel means: for every point of the output axes, evaluate the expression. Reductions may nest
and may appear anywhere in an expression, so a softmax, a layer norm, a matmul with an epilogue
and a whole attention block are each one kernel.

## 2. Nodes

| Node | Meaning |
|---|---|
| `Const(v)` | float or bool constant |
| `Dim(size)` | the value of a size (an int, or a symbol bound at call time) |
| `Index(axis)` | the current index along an axis, as a number |
| `Load(buffer, index, pad=None)` | element of an input; each index entry is an `Axis`, an `int` (0 for a broadcast dim) or a strided index (below) |
| `Unary(op, x)` | `neg exp log sqrt rsqrt sigmoid tanh abs not erf cos sin expm1` (`expm1` added 2026-11-24: `np.expm1`, `torch.expm1`, `cpu_math.expm1` in numba (Truestar's own, kernel/cpu_math.py), `libdevice.expm1` in Triton), and `round32` (2026-11-28, section 4b: the rounding of a float32 store; `np.float32` in numba, nothing in a float32 Triton, Metal or Lumen kernel, the identity in the float64 references), and `rnd_bfloat16 rnd_float16` (2026-11-28, below), and `rnd_float8_e4m3fn` (2026-12-16: a model's cast to float8 E4M3 FN and back by the IR's cast rule, nearest even, a finite value past 448 saturates to +-448, an infinity or NaN gives NaN; computed exactly in the float64 references, so it takes no 16 bit tolerance; a helper on the bits in numba and in Triton, added to a kernel's source only where it is used; not on Metal or Lumen tiles) |
| `Binary(op, a, b)` | `add sub mul div maximum minimum`, comparisons `lt le gt ge eq ne`, logic `and or` |
| `Where(c, a, b)` | select |
| `Reduce(op, axis, body)` | `sum max min` of body over axis |

### Rounding to 16 bits inside a kernel (2026-11-28)

`K.rnd(x, "bfloat16")` (or `"float16"`) is the float32 value `x` rounded to that dtype and widened
again: what storing `x` in a buffer of that dtype and loading it back gives (round to nearest even,
overflow to infinity, the subnormals of the 16 bit dtype). A kernel computes in float32 and rounds
only when it stores, so before this op a 16 bit intermediate value needed a buffer, and a kernel,
of its own; the compiler uses the op to keep such a value inside its reader with the bits the
buffer held (docs/history/COMPILER_LOG.md, View fusion). Triton emits the store's own conversion and a widening
(`x.to(tl.bfloat16).to(tl.float32)`), the CPU backend rounds at the dtype's precision and exponent
range (`_rnd16`). The float64 reference reads the op as the identity: the rounding is an error of
the kernel there, so a kernel that contains it is judged with the tolerance of a kernel that reads
or writes a buffer of that dtype (`verify.rounded_dtypes`); the rounded run and the error model of
docs/TOLERANCE.md round and perturb at that node with the 16 bit unit roundoff. A value that
overflows the 16 bit dtype there fails the check as an overflowing 16 bit output does (infinities
differ from the reference). Round once math passes the op through (it is exact); Metal and Lumen
do not take it.

### Strided indices (2026-11-24)

Convolution and pooling read `x[i * stride + tap * dilation - pad]`, and the gradient of a strided
convolution reads `g[(h + pad - tap * dilation) / stride]` only where that division is exact. A load
index entry can therefore be a `Strided` index:

```
(sum over terms of coeff * (((axis * mul) // div) % mod) + offset) / exact
```

built with `K.strided([(i, 2), (u, 1)], -1)` (terms as `(axis, coeff)` pairs or `K.Term(axis, coeff,
mul, div, mod)`), `offset` and `exact` (1 means no division). `div` and `mod` serve grouped
convolution (`(o // out_per_group) * in_per_group + c`) and adaptive pooling (window start
`(i * H) // OH`). The index is valid when it divides exactly and falls inside the buffer dim. A load
whose strided index may be invalid must give `pad=`, the value it reads there (0 for zero padding,
minus infinity for max pooling); building one without it raises `IRError`. An index that is provably
valid for every axis value (static sizes) needs no pad and gets no mask. Axes are never negative,
so floor division and modulo of a term mean the same in every backend; the whole numerator can be
negative, and every backend first checks it is not before dividing.

The references gather with these rules (NumPy and torch, `reference.load_strided`), the numba
backend emits `(buf[...] if valid else pad)`, and Triton masks the load with `other=pad`. The
references also sum a chain of nested sums over a product (a convolution sums over channels and
both kernel taps) as one einsum, so the check of a batch 64 convolution never builds the unfolded
input.

Python operators build nodes: `+ - * /`, unary `-`, `< <= > >=`, `& | ~`. `==` stays structural
equality; use `K.eq(a, b)` for an elementwise comparison. Using an expression in `if` raises, so
data dependent control flow cannot hide in a kernel.

## 3. Builder API

```python
import torch
from truestar import kernel as K

M, N = K.sym("M"), K.sym("N")
x = K.buffer("x", (M, N), "float32")
i, j = K.axis("i", M), K.axis("j", N)
y = K.output("y", (i, j), K.softmax_weight(x[i, j] * 0.5, over=j))
fn = K.compile(K.kernel("softmax", [y]), "cuda")      # or "cpu"
out = fn(x=torch.randn(64, 1000, device="cuda"))
```

`K.softmax_weight(score, over=j)` writes the canonical softmax form
`exp(s - max_r s) / sum_r exp(s - max_r s)`; the attention scheduler recognizes that form.

The graph layer (`K.Graph`) builds kernels from tensor ops and fuses them:

```python
g = K.Graph()
B, H, S, D = 2, 16, K.sym("S"), 64
q, k, v = (g.input(n, (B, H, S, D), "float16") for n in "qkv")
s = (q @ k.T) * D ** -0.5
s = g.pointwise(lambda s, b, h, i, j: K.where(j <= i, s, K.NEG_INF), s, with_index=True)
fn = g.compile({"o": g.softmax(s) @ v}, "cuda")      # one fused attention kernel
o = fn(q=q_t, k=k_t, v=v_t)["o"]
```

Graph ops: `input`, `+ - * /` with NumPy broadcasting, `exp log sqrt rsqrt sigmoid tanh relu abs
maximum minimum scale where mask`, `pointwise(fn, *xs, with_index=...)` for any elementwise
Python function of IR expressions, `sum max min mean` over an axis, `softmax`, `layer_norm`,
`matmul` (`@`, batched, with batch broadcasting) and `transpose` / `.T`.

## 4. Lowering contract (for the tensor IR)

Each tensor op lowers to an index function: given one IR index per output dim (an `Axis`, or `0`
for a broadcast dim of size 1), return the IR expression for that element. `Graph.lower` in
`graph.py` is the reference implementation of this contract and the tensor IR can reuse it op
for op:

* elementwise ops call their operands' index functions at the broadcast index;
* a reduction over dim `d` creates a fresh reduction axis `r`, calls its operand at the index with
  `r` inserted at `d`, and wraps the result in `Reduce`;
* `matmul` is `Reduce("sum", r, a[..., i, r] * b[..., r, j])`;
* `softmax` and `layer_norm` expand to their reductions (see `graph.py`);
* a value that is not inlined becomes a `Buffer` and is read with `Load`.

Reduction axes must be deterministic per op instance (`graph.py` names them after the node id) so
that the same producer inlined twice yields equal subtrees.

Fusion is the choice of which values to inline. `Graph.fuse` inlines everything, asks the backend
scheduler whether the kernel fits a loop shape, and if not materializes the nearest reduction
producer and asks again. The tensor IR can call `triton_backend.plan(kernel)` the same way; it
raises `Unschedulable` with the reason.

## 4b. A fused value has the stored value's bits (2026-11-28)

The fusion pass of the tensor IR (`compiler/lower.py`) decides per program which values become
buffers: a value with one reader is inlined, the same value with two readers in two kernels is
stored, and `_unmaterialize` inlines stored values again. So two programs that share a subgraph
store different values of it: the update of one tensor in a replica that owns only that tensor
against the single device step, a pipeline stage's forward program against the whole model's
backward program. They give the same float32 bits only if inlining a value never changes a bit.

In a Triton kernel that holds by construction: a kernel with float32 outputs computes every value
in float32, so a register value is the number a store and a load would give. In a numba kernel it
did not hold. The generated loop computes two float32 loads in float32, but a float32 load against
a Python float literal, the result of the division helper and a reduction's accumulator are
float64, so an inlined float32 value stayed a float64 register value and no store ever rounded it.
Measured on the compiled CPU executor before the fix: 85 of 256 entries of a weight after one AdamW
step (the optimizer's float64 scalar chain and the float32 clipping factor fused into the update
kernel of a replica that owns one tensor), and 7.5e-9 in a weight gradient of a pipeline stage (the
stage's forward program fused the linear layer into the GELU, the whole backward program stored the
pre activation, so the two programs multiplied by activations that differed in the last bit).

The rule now: on the CPU the lowering wraps the expression of every inlined float32 value in
`round32` (`Lowering._as_stored`), and numba emits `np.float32(...)` for it: the value is rounded
once, to nearest, where its store would have rounded it. Constants, float32 loads and values already
rounded are left alone. The float64 references take `round32` as the identity, so verification
compares with the same unrounded float64 result as before, and the error model gives it no error of
its own (the op under it already has one unit roundoff). Tests: tests/test_fusion_bits.py.

Not covered: 16 bit programs on the CPU (a float16 value is stored through float32 and rounded
outside the kernel, which no numba expression reproduces, so there a fused value keeps float32
precision as before), and `kernel.Graph` on the CPU (it inlines everything but the outputs).

## 5. GPU loop shapes

The Triton scheduler (`triton_backend.plan`) chooses a shape from the IR structure only. Op names
never matter, so a new layer written with the plain ops above is fused if its structure fits.

| Shape | IR structure | Code |
|---|---|---|
| tile | no reductions, or reductions that all run over axes of one size and each give one value per row | 2D block of rows by lanes; whole row in registers up to 4096, looped above. Since 2026-11-28: a reduction over at most 8 static terms with one value per row is written out term by term, and a row reduction kernel may store outputs per row next to its outputs per element (both below) |
| contraction | one `sum` of a product whose factors split the output axes (matmul), any elementwise prologue on the factors and epilogue on the result | tiled `tl.dot` with grouped program order |
| attention | `sum_j W[i, j] * V[j, d]` where `W` is a linear combination of softmaxes over `j`, each softmax score any elementwise function of one dot product, indices and loads | one online softmax pass with one running max, sum and accumulator per softmax term |
| conv (2026-11-24) | a chain of two or more nested sums over a product `a * b` with a strided load, whose output axes split into M axes (only in `a`), N axes (only in `b`) and batch axes (in both); any elementwise epilogue | implicit GEMM: M axes flattened into rows (batch times output pixels), N into columns (output channels), the summed axes into K. No unfolded input is written; zero padding is the load mask |
| window (2026-11-24) | a kernel with a strided load whose reductions all have static sizes (at most 4096 steps per output element) and none is GEMM shaped | each program owns a block of output elements; every reduction is a loop inside it, nested as written. Pooling, depthwise and grouped convolution, the gather form of the max pooling gradient |

Tile details added 2026-11-28:

* **Short reductions are written out** (`triton_backend.unrolled`). A sum, max or min over a
  static axis of at most 8 entries, with one value per row and no output along the reduced size,
  used to be a block reduction: every row padded to 16 lanes, 16 rows per program. The sum over
  the 4 repeats of a grouped query attention's key gradient (262144 rows of 4) took 18.0 us on an
  RTX 5070 Ti that way. Now the program holds `BR` rows of one value each (512 by default, as a
  pointwise program) and adds the terms in the order of the source, `((t0 + t1) + t2) + ...`:
  its time is in the sprint end benchmark pass. The order is fixed, so the bits no longer follow the launch config (as a block
  reduction they changed with `BR` and the warps: 18 of 28 configs gave other float32 bits than
  the default) and such a kernel is tuned freely even when deterministic. A sum of terms that are
  all `-0.0` is `-0.0` (the padded block gave `+0.0`). Such kernels carry `unroll=v1` in their
  cache key.
* **Outputs per row** (`triton_backend._plan_tile_rows`). Output 0 is over (rows, lane) and decides
  the shape; every other output is over the same axes or over the rows alone (the same axis
  objects, then unit axes for kept dims), and a row output's expression may not depend on the
  lane. The program computes each reduction once and stores the row outputs from the values the
  lane outputs read: an RMSNorm forward is one program that writes the normalized output and the
  row's mean of squares (2.9 us for 8 x 256 x 512, against 2.3 us for the row kernel plus 3.8 us
  for the pointwise kernel that loads its result). Outputs of any other axis sets are refused as
  before. The CPU backend takes such a kernel as it takes any (one loop nest per output); Metal
  and Lumen refuse it.

Conv details (code in `kernel/triton_conv.py`, a kernel family of its own; it uses the shared
emitter and launch ABI of `triton_backend.py` but none of the contraction code):

* **Tap loop.** When the outermost summed axis is wide (channels, at least 16) and the others are
  fixed kernel taps (at most 64), K runs as one loop over (tap, channel block): per step only
  scalars are divided, the tap's spatial offsets and padding masks are per row of the tile, and the
  channel slab is contiguous K. Otherwise (the 3 channel stem, the weight gradient, whose sum runs
  over batch and pixels) K is one flat range, decomposed per block. On resnet18 layers the tap loop
  plus storing constant weights with the output channels contiguous (docs/COMPILER.md) took a batch 64 float16 3 x 3 conv from about 3x slower than cuDNN to
  0.6x to 1.5x of cuDNN conv plus relu.
* The conv and window shapes are tried after tile, contraction and attention and accept only
  kernels with a strided load, so no kernel that compiled before changes shape. The window shape
  refuses GEMM shaped sums, so fusion splits two convolutions into two conv kernels instead of
  running both element by element.
* Launch configs: conv `BM BN BK GROUP num_warps num_stages` (default by operand class, as the
  contraction: half, TF32 or strict float32), window `BLOCK num_warps`. The conv's M (batch times
  pixels) is part of the tune key, so a config is tuned per power of two bucket of it; window rows
  are batch like and are not.

Attention details:

* Score modifications are plain expressions: masks, softcapping, position biases, per head terms.
* Masks written as index comparisons (`j <= i`, `j > i - W`, combined with `&`) inside
  `where(cond, s, -inf)` are analysed, and key blocks that are fully masked for a query block are
  skipped. Causal attention therefore does half the work, with no block mask from the user.
* Several softmax terms fuse into one kernel that loads each key and value block once. Differential
  attention, `(softmax(Q1 K1) - lambda * softmax(Q2 K2)) V`, is two terms. FlexAttention's
  `score_mod` sees one score at a time, so it computes the two terms as one call over 2H heads (q1
  and q2 stacked along heads, v shared) followed by a separate combine; Truestar writes the combined
  output from the one kernel. No speed comparison is quoted for this until it is measured against
  that one call form (docs/BENCHMARKING.md).
* Epilogues such as a gate `o * sigmoid(g)` fuse after the normalization.
* Schedule (2026-11-24, each rule measured on its own, see the status log in QUALITY_BAR.md):
  query blocks run longest first (LPT: the last query block, which sees the most keys, starts
  first, with the batch index fastest so the first wave is all heavy blocks); key blocks that no
  analysed mask can touch run in their own loop with every index mask and bounds check removed,
  and only the diagonal, window edge and ragged tail blocks pay for masks (SPLIT); softmax uses
  `exp2` with log2(e) folded into the score's constants (`dot * 0.125` becomes
  `dot * 0.1803...`); the accumulator, running max and sum stay in float32. Operands that are
  plain loads go to `tl.dot` without an elementwise op in between, and pad masks are dropped when
  a head dim equals its block width. LPT and SPLIT are launch switches the autotuner can turn off.
* Split KV decode (`KV_CHUNK`, 2026-11-24): a launch of up to 16 query rows (one token of a decode
  per batch and head) runs one 16 row tile and, when its batch times heads leaves the SMs idle,
  splits the keys into chunks of `KV_CHUNK` (a power of two, at least BN) along grid axis 2. Each
  program stores its float32 running max, sum and accumulator to a workspace laid out [chunks,
  batch, query rows, terms, BD + 2]; a second generated kernel (`kern_splitkv`) merges the chunks
  in the fixed order 0, 1, 2, ... (a chunk whose keys are all masked stores max -inf and sum 0 and
  adds nothing) and applies the same epilogue. The chunk (`triton_backend.decode_kv_chunk`, since
  2026-11-28) is a pure function of the context length N: clamp(pow2(ceil(N / 16)), 256, 2048) keys,
  no split when one chunk holds every key (N up to 256). It is the same in the default and the
  deterministic mode, at every batch size and on every GPU, and the autotuner never changes it, so a
  request decoded alone has the bits it has in a batch (tests/test_decode_split_rule.py). Until
  2026-11-27 the default mode aimed at about one wave of programs of the GPU's SMs (so the chunk
  followed the SM count and the batch) and the deterministic one used 256 keys from 2048 keys on.
  Fused merge (2026-11-28, `FUSE_COMBINE`): the last program of a query block to store its partials
  (an acquire release ticket at gpu scope after a CTA barrier; one zeroed int32 ticket per batch
  entry and query block, in a buffer per device with a region per kernel plan) merges the chunks
  itself with the same code and order as `kern_splitkv`, loading through L2, runs the epilogue and
  sets its ticket back to zero. One launch per decode instead of two, the same bits (tested
  bitwise against the two kernel merge). AMD plans, the torch free runtime launcher and a launch
  whose tickets would first be allocated inside a graph capture keep the second kernel. A decode
  that does not split, and every
  prefill, keeps the blocks it had before split KV. Multi term (differential) attention splits every term. The workspace is allocated
  per call like the split K one, so CUDA graph capture works. The merge runs one program per 32
  value columns and loads chunk c + 1 while it merges chunk c (same order, same bits; a batch 1
  merge of 64 chunks went from 18 to 11 us). Paged KV caches reach the kernel already gathered.
  Leaves per program: the chunk of the rule is a leaf (`kv_leaf`, the `KV_LEAF`
  constexpr); `KV_CHUNK` may be any whole number of leaves. A program computes each of its leaves'
  partials from the leaf's own start and stores one record per leaf, or, when it runs every leaf of
  its rows (`KV_ALL`), merges them itself with the merge's own lines and runs the epilogue (no
  workspace, no second kernel). The bits are those of one leaf per program for every choice, so the
  leaves per program follow the batch and the SM count (`kv_span`, `DECODE_KV_PER_SM`;
  tests/test_kv_leaves.py). The deterministic check accepts any whole number of leaves.
* Grouped query attention (2026-11-27): q [B, KV, G, T, D] against k, v [B, KV, 1, N, D] (the
  importer's form, docs/LLM.md) is one attention kernel. Before, the planner found two query side
  axes and refused it, and the step ran as three kernels (scores, softmax, values). The query axis
  is the one an index mask compares with the keys, else the last; a decode (G x T at most 16 rows,
  static sizes, no index mask) folds G into the rows (`AttentionPlan.fold`), so one program reads
  its KV head's keys and values once for all G query heads; otherwise G stays a batch axis. The
  folded kernel gives the bits of the one program per head kernel over repeated K and V
  (tests/test_gqa_decode.py). The Metal backend unfolds the plan.

The Metal backend (`metal_backend.py`, docs/METAL.md) uses this scheduler's structure analysis and
maps tile kernels to a pointwise or a threadgroup per row shape, contractions to SIMD group matrix
tiles, and attention, conv and window kernels to one thread per output element with serial loops.

The CPU backend (`cpu_backend.py`) accepts every kernel: a numba loop nest per output, the
outermost loop in parallel, each reduction placed at the shallowest loop depth where its axes are
bound. It is the correctness backend, not a fast one. An expression is a graph (a value read
twice at one index is one node), printed into Python source as a tree; a statement that would print
more than `SHARE_NODES` (256) nodes first computes every node read from two places, and every node
that would still print more than `SHARE_CHUNK` (64) nodes, into a local. A local has the numba type
the inline expression had, so the bits are the same; the source is linear in the graph (Ergo's
learned residual gates printed one 14k character line before, and numba used over 8 GB on it).
tests/test_cpu_share.py checks the size and the bits.
The kernel text (`to_text`, the cache key) is shared the same way: an operation node read from two
or more places prints once as `#k=...` and as `#k` after that, so a 30 step chain prints under 10k
characters; a tree with no shared operation node prints as a plain tree.

## 6. Cache

`compile` canonicalizes the kernel (axes, buffers, symbols and outputs renamed by order of first
appearance), then hashes the canonical text together with the backend, the options and
`CODEGEN_VERSION`. Consequences:

* Kernels that differ only in names share one binary.
* An edit to one layer changes only the hashes of kernels whose IR changed; the rest hit the cache.
* In process hits cost a hash (graph build, fusion and cache hit for an attention block: 1.2 ms).
* Generated modules live in `TRUESTAR_CACHE_DIR` (default `~/.cache/truestar/kernels`). Triton
  and numba key their own binary caches on that source, so a new process skips codegen and the
  backend compiler.

## 6a. Launch configs and autotuning

Each GPU loop shape has a launch config, a flat dict chosen per call signature:

| shape | config keys |
|---|---|
| tile, pointwise | `BR BC num_warps` |
| tile, single pass reduction | `BR num_warps` (BC is the padded row) |
| tile, looped reduction (rows above 4096) | `BC num_warps` |
| contraction | `BM BN BK GROUP num_warps num_stages KTAIL SPLIT_K` |
| attention | `BM BN num_warps num_stages LPT SPLIT KV_CHUNK` |

**Pointwise programs take 512 elements with 8 warps (2026-11-28, `POINTWISE_ELEMS`).** The default
was 4096 elements with 8 warps, chosen on tensors far larger than the cache, where the DRAM bound
hides everything else. On the tensors of a training step (0.4 to 17 MB, in the L2 cache of an RTX
5070 Ti) a sweep of block shapes and warps with CUPTI kernel times showed one thing: a program is
fast while every thread holds at most two elements (four for 16 bit kernels) and about three times
slower beyond that, whatever the block shape. 512 elements with 8 warps is two per thread.

| kernel (RTX 5070 Ti, Triton 3.7.1, median of 40 launches) | 4096 elements, 8 warps | 512 elements, 8 warps |
|---|---|---|
| bfloat16 `a * b`, 8 x 256 x 1408 | 22.9 us | 10.0 us (8.9 with 1024 elements) |
| bfloat16 `silu`, 8 x 256 x 1408 | 25.2 us | 8.5 us |
| float32 to bfloat16 cast, 4096 x 512 | 21.3 us | 5.1 us |
| float32 to bfloat16 cast, 8 x 256 x 512 | 11.6 us | 3.0 us |
| float32 to bfloat16 cast, 8 x 8 x 256 x 64 | 11.6 us | 3.5 us |
| RMSNorm scale from a stored row sum, 8 x 256 x 512 | 13.9 us | 3.8 us |
| AdamW update (three float32 outputs), 1408 x 512 | 17.5 us | 6.7 us |
| float32 to bfloat16 cast, 2040 x 4096 (50 MB, DRAM bound) | 112 us (min 92) | 109 us (min 98) |

A pointwise kernel's bits do not depend on its launch config, so no result changed (every config of
the sweep gave the default's bits). The candidates of the autotuner keep the larger programs. Four
elements per thread, the best for 16 bit kernels, is not the default: a float32 update with three
outputs over 4096 x 512 took 125 us at 1024 elements against 67 us at 512.

`triton_backend.default_config` is the fixed heuristic, `candidates` the search space (default
first; contraction candidates are pruned by shape to at most 5 tiles plus split K neighbours),
`check_config` the validator. `compile(..., tune=None)` (additive
option; `Graph.compile` passes it through) picks the mode: `True` tunes every launch, `False` never
does, `None` follows `TRUESTAR_TUNE` (`auto` by default: tune launches whose work is big enough to
matter, `triton_backend.worth_tuning`; `0` off; `1` on).

* A search runs once per (kernel structure, shape bucket, input dtypes, device name, Triton
  version). The shape bucket rounds each symbolic size up to a power of two, and the row count of
  a contraction (batch times tokens in a linear layer) up to a power of four, so nearby batch
  sizes share one search. The kernel structure is the cache key with float constants blanked, so
  editing a scale reuses the tuned config while the new binary is still compiled and verified.
* Contractions also look up a shape key: the operand expressions and sizes without the epilogue
  (`CompiledKernel.tune_shape_key`). A config tuned for `linear + gelu` is used, without a search,
  by `linear + relu` with the same weights shape, in this process or a later one.
* Every candidate, the default included, compiles in one thread pool (`TRUESTAR_TUNE_WORKERS`),
  so a search costs about one Triton compile of wall time plus the timing; then candidates are
  timed one at a time with `triton.testing.do_bench`, best three timed again for longer.
  `TRUESTAR_TUNE_BUDGET` (default 30 s) bounds the compile phase; unfinished candidates are
  skipped and reported. A failing candidate (for example out of shared memory) is skipped. The
  record stores `compile_seconds` and `timing_seconds`.
* `auto` tunes a launch when its work reaches `WORTH_TUNING`: 2^24 elements for tile kernels,
  2^28 for attention and 2^32 multiply adds for contractions (since 2026-11-24; the contraction
  defaults came within 2.5% of the tuned configs on the transformer layer, see the status log).
* A launch not worth tuning normally takes the default config. When that default would be a new
  Triton variant while a config this kernel already compiled (at another batch size) is rated at
  most `REUSE_SLACK` (1.5) times the default by `triton_backend.estimate` (waves of programs times
  the work of one program, with a load overhead for thin tiles), that config is reused, so a new
  batch size compiles nothing; only for launches below `REUSE_MAX_WORK` (2^28 multiply adds),
  since a larger one repays its own compile. It is still verified at the new shape.
* The winner is written to `<cache>/triton/tune/<key>.json` with a digest and the timings. A later
  process reads it and does no search. A file that does not parse, has another version or key,
  fails its digest, or holds a config `check_config` rejects raises a `TuneCacheWarning` and is
  tuned again and rewritten.
* `CompiledKernel.launch_configs()` lists the config and its source (`default`, `tuned`, `cache`,
  `shape cache`, `reused`) per call signature, `CompiledKernel.tune_seconds` and `K.tune_stats` report the cost.
* Device limits (`triton_backend.device_limits`): the SM count, shared memory per program (opt in)
  and total memory of the GPU the inputs are on, read once per device from
  `torch.cuda.get_device_properties`; without a visible GPU, the values of the RTX 5070 Ti the
  defaults were measured on (70 SMs, 101376 bytes, 16 GB). Program count thresholds written for 70
  SMs are scaled by `sms / 70` (`_waves`), so a 70 SM GPU gets exactly the measured configs (a
  frozen table of 168 cases in tests/data/contraction_defaults_70sm.json). Strict float32 on fewer
  than `FEW_SMS` (48) SMs follows its own rules (`_few_sm_ieee`), measured on an RTX 5060 Laptop GPU
  with 26 SMs: about 4 waves of programs instead of about 1, so up to 16 rows get 16 x 128 x 32 tiles
  with 2 warps and 4 stages and split K to 4 waves in chunks of at least 128, 17 to 32 rows 32 x 64
  x 32, and 128 x 256 and 128 x 128 tiles only from 5 and 2 waves. float16, bfloat16 and TF32 below
  `FEW_SMS` (`_few_sm_half`, `_few_sm_tf32`, same measurements) keep the 70 SM rules except: 64 x 128
  tiles for large products (half from 1024 rows, K of 1024 and 5 waves; TF32 from 256 rows with N
  and K of at least 1024),
  and split K to 4 waves where few programs run over a long K (half: under 2 waves of 32 x 64 tiles
  with K of at least 2048; TF32: under 2 waves of 64 x 64 tiles above 32 rows, and to 8 waves up to
  32 rows). Without split K (deterministic mode) those split rules give way to the 70 SM ones. Only
  26 and 70 SMs were measured. The shared memory budget of the pipelined operand
  loads is the device's limit minus 3 KiB (96 KiB on sm_120, as before), and a split K workspace
  may take at most 1/16 of the GPU's memory.
* A compiled config that needs more local memory (spilled registers, Triton's `n_spills`) than the
  GPU allows is refused before its first launch with `ConfigResourceError` (TS700): above 512 KiB
  per thread (the CUDA limit) or, for every resident thread of every SM, above a quarter of the
  GPU's memory. The tuner records the reason and skips the candidate; a default or forced config
  raises.
* Contraction defaults (`triton_backend._contraction_default`) pick tiles by operand class and by
  how many programs a tile gives for the GPU's SMs: `half` (float16, bfloat16), `tf32`
  (float32 compiled with `allow_tf32`, recorded on the plan as `tf32`) and `ieee` (strict float32 on
  FMA units). Program counts include the batch axes (a projection imported from `[B, T, C]` is a
  contraction with batch axes), and 128 row tiles need more than 64 rows. Small M gets 16 or 32 row
  tiles with a long BK so enough programs run, or split K (below); large half and TF32 problems get
  64 x 64 tiles; large strict float32 gets 128 x 256 x 16 with 8 warps, since an FMA dot gains from
  more outputs per thread. `KTAIL` (on by default) runs whole BK slabs without a
  K mask and one masked tail slab: with K a runtime size the K mask has a constancy of one element,
  which kept the operand loads from vectorizing. `tune.SEARCH_SPACE` is part of the tune key, so a
  change of defaults or candidates searches again instead of reusing configs from the old space.
* Split K (`SPLIT_K` above 1): each program reduces one chunk of whole BK slabs (grid axis 2)
  and stores a float32 partial to a workspace; a second generated kernel (`kern_splitk`) adds the
  partials in the fixed order 0, 1, ..., SPLIT_K - 1 and applies the epilogue. Strict float32
  defaults use it when wide tiles give too few programs for the SMs (small M, long K), with
  64 x 128 x 16 tiles (16 x 64 x 64 for M up to 16) and chunks of at least 256 elements of K, and
  two chunks when 128 x 128 tiles fill less than one wave (on fewer than 48 SMs, see device limits
  above). Both kernels of a new split launch
  compile at once in two threads. The
  launch path allocates the workspace per call (`SPLIT_K * batch * M * N` float32) from the torch
  caching allocator, so CUDA graph capture and streams work as for any output.
* Verification covers the config actually used: the verified set is keyed on the config, so a
  tuned config is checked against float64 on its first call even when the default was checked
  before. The tuner never skips or weakens verification.

### Contraction rows and the cuBLAS launch config (2026-11-24)

A contraction whose right factor has no batch axis folds the batch axes into its rows
(`ContractionPlan.fold`): one program grid over every row, the row index split into the batch
indices and `m` with `//` and `%`. `BM` then counts flattened rows. For float32 contraction kernels
compiled with `library=True` (the compiled executor does, outside deterministic mode) the launch
config `{"LIB": 1}` runs the kernel as one cuBLAS call through torch when the epilogue is none, a
bias, relu of a bias, a residual or both; it is chosen per shape bucket by timing (cached as
`<base key>:library`) and verified like any launch config. See `kernel/library.py` and
docs/COMPILER.md.

### Decode step fusions (2026-11-28)

For a decode step, a left factor with one row per entry of the folded batch axes (a `[rows, 1, K]`
activation), the contraction shape takes two more forms (`triton_backend._plan_step`). Both are
CUDA only (`plan(k, fused=False)` is what the Metal backend asks, and the fusion pass then splits
as before). `TRUESTAR_DECODE_FUSION` chooses: `twin` (the default), `all`, `norm` or `0`. Measured
2026-11-28 (RTX 5070 Ti, replayed graph of the serve step, bench preset): the twin is neutral at 1
and 8 rows and 3% faster at 32 rows (630 against 652 us); the prologue is slower at every row
count (802, 805 and 739 us against 746, 752 and 652 without it), because every program of every
projection recomputes the norm and that costs more than the norm kernel it removes. So the
prologue is opt in: fewer kernels did not mean a faster step here.

* **Twin contraction** (`ContractionPlan.twins`): up to two sums over K of the same left factor
  times different weights of one shape, `silu(x @ w1.T) * (x @ w3.T)`: the gate and up projections
  of a SwiGLU are one kernel that loads the activation once and keeps one float32 accumulator per
  weight. Each accumulator runs the chain its own kernel would, so in float32 the result has the
  bits of the two kernel form (tested for every row bucket); in 16 bit programs the two kernel
  form rounded the up projection to 16 bits before the product and the twin does not. No split K.
* **Row statistic prologue** (`ContractionPlan.pre`): a sum nested in the left factor that depends
  on the row only (the mean of squares of an RMSNorm) is computed by each program before its K
  loop, so the norm is no kernel of its own and its output is never stored. The order is fixed by
  the codegen constant `PRE_LANES` (64): lane l adds terms l, l + 64, l + 128, ... in that order,
  then the lanes are added in pairs, then those sums in pairs, every step an elementwise add (no
  `tl.sum`, whose tree follows the warps), so the statistic has the same bits for every tile and
  row count. The fusion pass keeps the norm chain inlined in every projection that reads it
  (`Lowering._step_prologue`).
* The residual add was already the epilogue of the output and down projections.

With both on, a Llama style layer of `truestar serve` is 10 Truestar kernels instead of 13; with
the default (twin only) it is 12. Tests: tests/test_twin_contraction.py.

**In place `index_copy` on two kernels (2026-11-28).** The KV cache write of a decode step
(`x.index_copy_(0, index, rows)`) runs as `gather_native.index_copy_rows` on CUDA: one Triton
kernel checks the index into a flag (range, negative wrap, and repeats by comparing every row's
index with every other, so no sort), and a second reads the flag on the device and copies the rows
only when it is clear, so a refused call writes nothing into a KV pool other sequences share and no
host sync is needed. The torch step issued about thirteen small launches around each copy. With
the check and the copy in one kernel (before the review fix, which stored a clamped row before the
flag was read) an ungraphed step went from 133 to 109 GPU launches and the replayed graph did not
get faster (745 us with and without); the two kernel form adds one launch per copy and has not
been timed yet.
`compiler.gather_native.NATIVE_INDEX_COPY = False` (a test hook) keeps the torch step. Tests: tests/test_native_index_copy.py.

## 6b. Determinism

* **Run to run:** every Truestar kernel gives the same bits for the same inputs, shapes and launch
  config. No kernel uses atomics; split K adds its partials in a fixed order in a second kernel.
  And in either mode the launch config itself never follows a timing where it could change bits
  (since 2026-12-03), so the same program, inputs, options, GPU model, driver and versions
  of Truestar, Triton and PyTorch give the same bits in every process, with the tune cache cold,
  warm, cleared or written by an older version, and with tuning on or off:
  * a search times only the default and configs that differ from it in order free parameters
    (`triton_backend.ORDER_FREE`: attention LPT and stages; row reduction BR; contraction and
    convolution BM, BN, warps, stages and GROUP on the default's K walk), its pick is checked
    bitwise against the default on the tuning inputs, and a cached config with another order is
    refused. Pointwise tiles and pooling windows are config free (`CONFIG_FREE_KINDS`) and an order
    free sum (osum) or an unrolled reduction has the same bits for every config, so those time
    every candidate. The order setting parameters (BK, KTAIL, SPLIT_K, an attention's BM, BN,
    warps, SPLIT and KV_CHUNK, a reduction's block columns and warps) are the default's: a rule of
    the shapes and the GPU's SM count. Before, the default mode timed all of them for attention,
    convolutions and row reductions.
  * a float32 contraction's library slot runs Lumen's GEMM by the route rule `library.covers`
    (Lumen whenever it takes the operands), never by the timed duel that picked it until then; the
    two sides give other bits (the B64 MLP: Lumen on an RTX 5060, Triton on an RTX 5070 Ti after a
    codegen bump, both sm_120).
  * the rest are rules too: Lumen's GEMM schedule is timed but every schedule has the declared
    order's bits; the NVIDIA relief ladder (sm_80, sm_90) and the AMD one follow the compiled
    spills; a convolution's weight gradient kernel follows its channel count.
  Across GPU models, drivers or versions the default mode promises nothing; deterministic mode
  does where measured (below).
  Tests: tests/test_tune_bits_rule.py.
* **Across launch configs and batch sizes:** without split K, a contraction's result is bitwise
  independent of its output tile, warps, stages and program order (BM, BN, num_warps, num_stages,
  GROUP), measured over 72 configs for IEEE float32 and TF32 dots: each output element is
  accumulated over K in the same order in every tile shape. It is **not** independent of the K
  walk (BK, KTAIL, SPLIT_K) outside deterministic mode. Measured 2026-11-28 (Triton 3.7.1): a
  linear layer with a bias, K 64 and N 16, gives other bits with BK 64 than with BK 32 (113 of 128
  outputs). The cause is a Triton rewrite, not the GPU: `tl.dot(a, b, zeros) + d` becomes
  `tl.dot(a, b, d)`, so the sum starts from the addend instead of adding it at the end. The
  rewrite needs one dot with a constant zero accumulator feeding the add directly, which is the
  kernel exactly when one BK slab covers K and the single trip loop folds away. With several slabs
  the accumulator is a loop value and the add stays an add. A contraction whose epilogue does not
  add to the sum directly (no epilogue, a scale, a scale then a bias) showed no BK dependence. The
  default BK follows the row count and the SM count, so outside deterministic mode such a row can
  differ in the last bits between two batch sizes. A launch that reuses a config compiled for
  another shape keeps the default's BK, KTAIL and SPLIT_K (`triton_backend.REUSE_ORDER_FREE`), so
  a dynamic program equals its static compile on the 26 SM laptop GPU too. Split K changes the
  order (partials of chunks), and its chunk count follows M, so with split K a row computed in a
  batch of 7 and in a batch of 300 can differ in the last bits (tests/test_contraction_split.py
  shows both).
* **Rounding of every multiply and add.** Every Truestar Triton launch passes
  `enable_fp_fusion=False`, and from sm_100 on that alone is not enough: LLVM packs two float32
  values into one register (`mul.rn.f32x2`, `add.rn.f32x2`) and ptxas 12.8.93 contracts a packed
  multiply into the packed add after it at every optimization level above 0, in spite of `.rn` and
  `--fmad=false`. Measured 2026-11-28 on an RTX 5070 Ti: `q * c + r * s` over loaded values came
  out as fma(q, c, r * s) in all 65536 elements, while the same expression with the cosine and
  sine computed in the kernel stayed scalar and unfused. So the bits followed whether LLVM packed
  the expression: a rotary embedding over stored cosines (the paged decode step) differed from one
  that computes them (the dense step) in about 90 percent of the logits. `truestar/fpstrict.py`
  wraps Triton's PTX stage for launches with fusion off and rewrites the packed add, sub and mul
  into scalar round to nearest instructions (a packed fma is a spelled fma and stays). The package
  installs it when Triton is imported; its key is part of Triton's cache key
  (tests/test_fpstrict.py, tests/test_paged_kv.py). `truestar fingerprint` records whether the hook
  is installed (`fpstrict_hook` and `fpstrict_key` in its environment), and `fingerprint compare`
  lists a difference there with the other environment differences.
* **`compile(..., deterministic=True)`** (and `CompiledExecutor`/`compile_program` with
  `deterministic=True`, or `None`, the default, which follows
  `torch.use_deterministic_algorithms`) never chooses a split from M or the SM count. Where K is
  one chain (K up to 1024, TF32, half precision, a symbolic K) `SPLIT_K` stays 1 and
  `check_config` rejects a split config, also one read back from the tuning cache. The K sum of
  a deterministic contraction starts from a zero Triton cannot see through
  (`triton_backend._acc_zero`: the program index times 0.0), so the rewrite above never applies
  and every BK and KTAIL gives the bits of the plain K order sum (since 2026-11-28, codegen
  version 9; tests/test_detautotune.py checks K blocks 16 to 128, both tail forms, and rows across
  batch sizes). Since codegen version 10 (2026-11-28) the default mode starts from the same opaque
  zero, so a K block or tail form (a timing picked them until 2026-12-03) no longer moves the bits of a default mode
  contraction that runs one program along K (a default mode split cuts K at whole K blocks, so
  with SPLIT_K above 1 both BK and SPLIT_K set the order, by design; measured on K 1064 with 8
  rows, where the default is SPLIT_K 4), and the implicit GEMM convolution does too: its
  K loop is one trip for a 1 x 1 convolution with at most BK channels and for a flat K at most BK,
  and with a bias the bits followed BK there in the same way (tests/test_conv_kernels.py checks BK
  16, 32 and 64 in both modes). Default mode results for a small K with a bias changed bits with
  this version. A strict
  float32 contraction with a constant K above 1024 sums K in fixed chunks instead
  (`triton_backend.det_k_chunk`, since 2026-11-25): chunk c covers elements [512 c, 512 (c + 1)),
  each chunk is one fused multiply add chain in K order from zero, and the chunk sums are added
  left to right before the epilogue. The chunks follow K alone, so the result is still
  independent of the batch size, the tile, the SM count and the GPU; whether the chunks run in one
  program or in up to one program each (then added by `kern_splitk` in the same order) is a launch
  choice with the same bits (tests/test_contraction_split.py checks configs, batches, layouts and
  a float64 emulation of the order). Half precision (float16, bfloat16) does the same since codegen
  17: K above 1024 in chunks of `HALF_K_CHUNK` (1024), each chunk one `tl.dot`
  accumulator chain over its BK slabs from zero, chunk sums added left to right. Decode rows (up to
  16, one 16 row tile) then run programs along the chunks (`_decode_split`, `DECODE_SPLIT_PER_SM`
  programs per SM), a twin contraction too (one partial per sum in each chunk slot); every split has
  the same bits (tests/test_half_k_chunks.py). Before, a 2048 column bfloat16 weight at batch 1 was
  read by 32 programs on 70 SMs, and every half precision result changed bits with this version.
* **Row buckets and the frozen K walk (2026-11-28, deterministic mode).** The K walk of a
  contraction is what decides the order in which one output adds its K products: `BK`, `KTAIL` and
  the deterministic K chunks. Up to 64 rows (folded rows: at every row count) it is a constant of the operand class
  (`triton_backend.FROZEN_BK`: 64 for strict float32 and TF32, 128 for half precision; a weight
  shape can be given its own block in `K_WALK_SHAPES`), never of the row count, the SM count or a
  timing. Before, the defaults used BK 64, 32 and 16 for one weight depending on the rows (20 of
  28 decode weight shapes had two or three walks between 1 and 512 rows). What follows the rows
  is the tile, by row bucket 1, 2-4, 5-8, 9-16, 17-32, 33-64 (`m_bucket`, `BUCKET_TILES`): BM is
  16 up to 16 rows and covers the bucket above (the weight is read once per call, not once per 16
  rows), and BN narrows until about two waves of programs run (`BUCKET_WAVES`), with one warp per
  1024 outputs; a narrow weight that cannot fill the SMs takes shorter tiles. Half precision and
  TF32 keep their measured tiles up to 16 rows. The programs along deterministic K chunks stay a
  launch choice. Measured 2026-11-28 on an RTX 5070 Ti as the replayed CUDA graph of the truestar
  serve step (bench preset, strict float32, `scripts/profile_b32_step.py`, median of 24 samples,
  tools interleaved): 747 to 584 us at 1 row, 751 to 590 us at 8 rows, 997 to 644 us at 32 rows
  (1.28x, 1.27x, 1.55x). The kernels of a small model end when their slowest program ends, so more
  and smaller programs win until the SMs are full; per kernel the 32 row time is at most 1.42x
  the 1 row time (the head; the projections are under 1x). Not measured on an L4 or on a model
  larger than the L2 cache yet. `scripts/sweep_bucket_tiles.py` times single kernels per bucket
  under a bitwise check (42 and 63 tiles of the 512 x 512 weight were all bitwise equal; launched
  from Python its timings are too compressed to choose tiles, the step profile is the tool), and
  `TRUESTAR_BUCKET_TILES=<file>` lays a JSON table over the built in one. The file can name tiles
  only, so it cannot change a bit. `kernel.triton_backend.FROZEN_WALK = False` (a measurement hook) gives the tiles of before.
  Folded rows (batch axes folded into M) take none of this: other tiles changed their bits on an
  L4, so until bitwise evidence exists there a deterministic folded contraction has one tile per
  operand class at every row count (`triton_backend.FOLDED_TILE`), no split K, and the table file
  does not reach it. One exception, by construction rather than by table: half precision decode
  rows (up to 16, with K chunks) take `DECODE_TILE` (16 x 16, two warps, three stages) with K chunk
  programs; BN, warps, stages and the chunk programs never move a product or a sum, so their bits are
  FOLDED_TILE's (tests/test_bucket_tiles.py compares a row alone with batches up to 256 rows). Its cost at many rows is not timed yet, and the serve step times above were
  measured with bucket tiles on folded rows. Plain rows up to 64 take the table on every SM count,
  26 SMs as 70; the tiles measured per SM class decide above 64 rows and outside deterministic mode.
  Above 64 rows the measured tiles keep their own K block (`FROZEN_ABOVE_BUCKETS` is off until BK
  64 is timed against them); there the guarantee is the measured one of the bullet above. Folded
  rows are the exception (the serve step, up to 512 rows of decode and prefill): they stay on the
  frozen walk and on their one tile at every row count (review H3, 2026-11-28).
  Tests: tests/test_bucket_tiles.py (table on 26, 58 and 70 SMs; on CUDA a row alone against the
  row inside 2 to 64 rows, bitwise, float32 and bfloat16, folded and plain rows, float64
  agreement, run to run).
* **Deterministic tuning keeps the K walk (2026-11-28).** A contraction left
  `CONFIG_FREE_KINDS`: compiled deterministic it is tuned over `ORDER_FREE["contraction"]` (BM,
  BN, GROUP, warps, stages; SPLIT_K stays the default's, and folded rows tune nothing), the candidates
  are the timing grid's tiles on the default's BK, KTAIL and SPLIT_K, a cached config with another walk is
  refused, and the pick is checked bitwise against the default on the tuning inputs; its source
  reads `order tuned`. Before, a deterministic contraction without folded rows was timed over BK
  16 and 32 as well.
* **Across GPUs of different sizes:** SM aware defaults change tiles and the number of programs
  along K, never the accumulation order in deterministic mode, so a deterministic compiled result
  does not depend on the GPU's SM count. Measured: the compiled executor gave bitwise equal outputs on an RTX
  5070 Ti (70 SMs) and an RTX 5060 Laptop GPU (26 SMs) for an MLP, a TransformerEncoderLayer and
  resnet18 (scripts/laptop_fingerprint.py), before and after the change.
* **Launch configs in deterministic mode.** Tuning by timing picks the fastest config, and that pick
  differs per GPU and can differ per run. For a pointwise tile the pick cannot change the bits, so
  it is still tuned. A contraction is tuned over its output tile, warps, stages and program order
  only: its K walk (BK, KTAIL, SPLIT_K) stays the default's, a cached config with another K walk
  is refused, and the pick is checked bitwise against the default like every order keeping choice
  below (source `order tuned`; before 2026-11-28 `CONFIG_FREE_KINDS` listed contractions and the
  tuner could move BK). The opaque zero already makes BK bit neutral for the cases measured; the
  pin keeps a deterministic result from depending on that staying true. A contraction with folded
  batch axes tunes nothing (other tiles changed its bits on an L4). For attention and for
  reductions (`tile_single`, `tile_looped`) the block sizes and warps set the order of the sums
  and of the online softmax rescaling, so a kernel compiled deterministic keeps their default
  config, which depends only on the shapes: it is neither tuned nor read from the tuning cache,
  and `launch_configs()` reports its source as `pinned` (`triton_backend.bits_follow_config`).
  Measured
  2026-11-24 on the TransformerEncoderLayer of `truestar fingerprint` at batch 256: before the pin the
  attention was tuned from BN 32 to BN 64 in deterministic mode, which changed its bits and made row
  0 differ between batch 64 and batch 256; with the pin row 0 is equal at batch 1, 64 and 256.
  Order keeping tuning (P49): such a kernel is still tuned over the parameters that cannot change
  its order, from its default config: `LPT` (which program runs which tile) and `num_stages` (how
  far ahead loads are issued) for attention, `BR` (independent rows per program) for `tile_single`;
  `tile_looped` has none and stays pinned (`triton_backend.ORDER_FREE`, `order_key`,
  `order_candidates`). A config read from the tuning cache whose `order_key` differs from the
  default's is refused, and the pick is run against the default on the tuning inputs: unless the
  outputs are bitwise equal the default is kept (the record's `order_check`). The source is then
  `order tuned`. `scripts/order_classes.py` measured the split: over 18 cases (attention causal, full
  and decode, softmax and layer norm, float16 and float32, every config of a grid) these
  parameters never changed a bit, and block sizes, warps, `SPLIT` and `KV_CHUNK` did (warps change
  the tree of `tl.sum`). On the RTX 5060 Laptop the float32 attention prefills ran 1.23x faster
  (`num_stages` 2 to 1); the other cases are within the timing noise (about 5 percent, from same
  config pairs) (`scripts/bench_detautotune.py`).
  Half precision and TF32 contractions were also bitwise equal over their whole tuning grid
  (8 configs each, RTX 5070 Ti). What this does not cover across GPUs: other architectures compile
  the same Triton source to other instructions (docs/CROSS_CHIP.md).
* **Split KV decode:** run to run deterministic in both modes (fixed merge order, no atomics). In
  every mode the chunk is `decode_kv_chunk(N)` (since 2026-11-28; before, 256 keys from a context
  of 2048 keys in deterministic mode only), on every GPU: the chunking depends on the context length
  only, never on the SM count, the batch or
  the launch blocks, so a 26 SM and a 70 SM GPU, and a row decoded alone or in a batch, give the
  same bits (tests/test_splitkv.py). `check_config` rejects any other chunk for a deterministic
  attention. A decode and a prefill of the same row are different launches and can differ in the
  last bits (the prefill does not split).

### Order free sums (2026-11-24)

`K.order_free_sum(axis, body)` (IR op `osum`) and `compile(..., order_free=True)` give row
reductions whose float32 bits do not depend on the order, block size, split or SM count, so such a
kernel is tuned even in deterministic mode. About 1.3x to 2x slower per sum. Contractions and
attention keep ordered sums. Details and measurements: docs/ORDER_FREE_SUM.md.

`K.binned_sum(axis, body)` (IR op `bsum`) and `compile(..., order_free="binned")` (2026-12-05) are
the binned variant: one pass with no anchor, the exact sum of the float32 terms rounded once, and a
mergeable int64 state. Its bits differ from `osum` in general, so it is opt in and never replaces
it. Generated for `cpu`, `cuda` and `rocm`; Metal refuses it (TS1083). Same document, section
"Binned variant".

### Round once elementwise math (2026-11-24)

`K.compile(k, backend, math="round_once")` (also `Graph.compile`) makes `exp`, `log`, `tanh`,
`erf`, `rsqrt` and `sigmoid` give the same, correctly rounded float32 bits on every device: each is a
fixed sequence of correctly rounded float64 operations rounded once, emitted as `_ro_<op>` helpers
for Triton (launched with `enable_fp_fusion=False`) and numba; `sqrt` becomes the IEEE float32
square root. Correct rounding is proven over all float16 and bfloat16 inputs and checked over all
2^32 float32 inputs with a measured error bound; the cost on this GPU is 6 to 77 times the native
op. Float64 buffers and cos and sin are refused (TS1089 to TS1093); attention takes a round
once online softmax (docs/CROSS_VENDOR.md). Every compiled kernel is still checked against float64 on its first call. Details,
numbers and limits: docs/ROUND_ONCE.md.

## 7. Verification

Every compiled kernel is run against `reference.run_reference`, a float64 NumPy interpreter of the
IR, on its first call for each input shape and dtype signature. A mismatch raises
`KernelMismatchError` naming the kernel, the backend, the output, the error and the tolerance, and
prints the kernel's IR. `TRUESTAR_VERIFY=all` checks every call; `TRUESTAR_VERIFY=0` turns it off
for debugging only.

* Error measure, per element (since 2026-11-24): `|out_i - ref_i| / max(|ref_i|, floor)`, worst
  element per output, against the tolerance; the error message names that element. The floor is a
  fraction of the output's rms, capped at its largest magnitude and never below 1e-6: 1/8 of the
  rms for a kernel with no reduction, 2x the rms for a kernel with one (a sum that cancels to near
  zero carries the rounding of its terms, which is on the scale of the output's rms, not its own),
  and 4x the rms in the compiled executor's region and end to end checks, which do not see the
  kernel's reduction length. Before, every element was divided by the output's largest magnitude
  (`max |out - ref| / max |ref|`), so a small element could be wrong by 100% and pass: softmax
  probabilities away from the peak, a low magnitude region, a tail of small values. With the cap
  the new measure is never looser than the old one. NaN and infinity must appear at exactly the
  same places as in the reference.
* How the floors were chosen: every one of the 5583 checks the kernel, tuning, compiler, executor,
  frontend, training and LLM op tests run (`kernel/verify.compare_numpy` and `compare_torch`) was
  recorded with the smallest floor it would need to pass. Of the 5455 checks on correct kernels the
  largest need was 0.011 x rms without a reduction (floor 0.125: 11x margin), 0.52 x rms with one
  (floor 2: 3.8x) and 1.29 x rms in region checks (a float16 ReLU after a convolution; floor 4:
  3.1x). The other 128 checks are the tests' deliberately broken kernels, which fail under both
  measures. So the gain is large where an output has a wide spread of magnitudes (an elementwise
  kernel, a peaky reduction output) and modest (about largest / (2 rms), 1.7x on a typical
  Gaussian output) for a reduction with an even output.
* Measured (tests/test_kernel_verify_elements.py): an `exp` kernel wrong only on its small results
  (3x below 0.5 in float16 and bfloat16, 1.5x below 0.02 in float32) and a row sum 0.5% wrong on
  every row but the 4 that are 1000x larger: 8 compiled runs on CPU and CUDA, all 8 pass the old
  measure, all 8 fail the new one; the correct kernels pass both.
* Magnitude rescue of a sum (`verify.magnitude_kernel`): an element that fails is measured again with its
  denominator raised to M, the sum of its sums' term sizes carried through the ops above them. In a
  16 bit kernel (0.5, row 05-37) a sum whose terms are loads or products of two loads of one dtype
  gets M = 2 max(t32, K 2^-23) / tol times the sum of its terms' sizes (t32 the float32 tolerance, K
  the sum's length): every backend accumulates those terms in float32 or wider, and K 2^-23 times
  the terms is the worst case of any order with truncating adds (a matrix unit's cut groups). The
  largest accumulation error over the bit accurate V100, A100, H100, B200 and MI300 models with
  cancelling terms up to K 4096 was 0.17 of that (scripts/checker_sum_sweep.py). Before, such a sum
  had the 16 bit tolerance times its terms, so a float16 sum 1% to 3% wrong passed: planted sweep
  157 false passes of 273 wrong outputs before, 40 after, all 40 at K 256 or more on rows whose
  terms cancel exactly (one sign first, then the other), where 1% of max(|ref|, 1) is inside that
  worst case. A sum of computed terms (an attention's p times V, which a backend may round to 16 bit
  before the matrix unit) keeps the 16 bit allowance. The lean test keeps the older M.
* Grid bound of a 16 bit sum (0.6, DUET-146, `verify.GRID_BITS`): beside that M a second one, the
  smaller of the two sizing the sum. With S the sum of |terms| and 2^F the power of two at or above
  S (1 + K 2^-22) (1 + 2^-20), every term rounded down or up to a multiple of Q = 2^(F - 24) gives
  partial sums float32 holds exactly, in any order and any tree of adds. A float32 add is monotone
  in its operands (round to nearest, toward zero, fused), so the computed sum lies between those two
  exact sums, as the exact sum does: the error is at most max(A, n Q - A), n the terms off the grid
  and A the sum of their distances up to it. The proof needs no order and no data assumption, only
  exact terms: loads of one 16 bit dtype, products of two (exact in float32) and constants on that
  dtype's grid. The bound is a median 0.037 of the older K 2^-23 S over the probe, so planted sums
  1% and 3% wrong that passed now fail: 40 false passes of 273 before, 4 after, with 0 false
  refusals of 7920 software and 1620 matrix unit correct outputs (scripts/checker_sum_sweep.py). The
  4 left are K 1024 sums of exactly cancelling products, where an offset of 0.01 is inside what a
  float32 accumulator does there (the largest error of the probe's orders was 0.0155). The matrix
  unit models (aligned groups) are not covered by the monotone argument: `--parts gridprobe`
  measures every float32 order and every model against the bound, 0 of 2280 above it. On a GPU
  (`--parts gpu`, L40S): 0 of 360 float32 accumulators of Truestar's Triton sums above it, 0 of 2520
  correct outputs refused. A float16 cuBLAS product with torch's default reduced precision reduction
  adds partial sums in float16, outside these terms, and is refused on cancelling data at K 4096
  (as bfloat16 already was); with the flag off it passes.
* GPU false passes by cause (2026-12-10, L40S, `--parts gpuwhy`): 655 of Truestar's wrong outputs
  passed by the sweep's measure. 224 were the sweep's error: it measured "over the plain
  tolerance" without the stored dtype, so an element that overflowed to the correctly rounded
  infinity counted as wrong (184 of them were the correct output bit for bit); measured as
  check_outputs measures, they are within the tolerance. The other 431 pass the magnitude rescue on
  rows whose terms cancel or nearly cancel (414) at K 1024 and 4096. 200 of them are below the
  error of a correct accumulator of the same terms at every element (the GPU's own, five float32
  orders, five matrix unit models), so no bar that passes those refuses them. A tighter bar was
  measured: the probabilistic sum bound plus half an ulp of the store refuses 280 of 291 planted
  outputs that are their sum, but also the L40S's own correct matmul at K 4096 (up to 16 times over
  it, 78 rows) and the truncating orders (up to 262 times): the tensor cores' truncation grows with
  K, outside its model. The sound bar is the grid bound, which correct accumulators reach (1.0 of
  it at K 16); only 30 of the 431 lie between the grid bound and twice it (ACC_MARGIN).
* An output that is its sum (0.6, `verify._stored_sum_size`): the sized M of a sum inside an
  expression is ACC_MARGIN (2) times its grid bound B, room for the rounding of the ops above it and
  of the store. An output whose expression is the sum itself has only the store after it, so its M is
  B + u (|s| + B) + h over the tolerance: the float32 sum v is within B of the exact sum s, and the
  store rounds v by at most u |v| + h (u 2^-11 for float16, 2^-8 for bfloat16, 2^-24 for float32; h
  half the format's smallest spacing). On the L40S this refuses 16 more of Truestar's wrong outputs
  (431 to 415) with 0 of 2880 correct GPU outputs refused.
* Tolerance: by the lowest precision among inputs and outputs (`float32` 2e-5, `float16` 2e-3,
  `bfloat16` 1.6e-2, TF32 when allowed 2e-3), times `max(1, log2(longest reduction) / 4)`.
* float32 dot products use IEEE precision unless `compile(..., allow_tf32=True)`. The kernel
  layer takes the setting explicitly; the compiled executor follows PyTorch's (docs/COMPILER.md).
* The reference evaluates large outputs in chunks over leading axes, so a 2048 token attention
  check needs about 64 MB per intermediate array (256 MB on the GPU, see below).

### Where the reference runs

A CUDA kernel whose check is big enough is checked on its own GPU (rule below):
`reference.run_reference_torch` evaluates the same IR
node by node with the torch float64 op that computes the same function as the NumPy op (einsum
for a sum of products, NaN propagating `maximum`, `minimum`, `amax` and `amin`, `torch.erf` for
`erf`), and `verify.compare_torch` applies the comparison rules above step for step on the device.
Nothing is computed in lower precision: inputs and outputs are widened to float64 on the GPU first.
The two references differ only by float64 rounding (summation order, libm last place), measured at
up to 9.6e-16 relative over 801 outputs of 158 kernels in the kernel, tuning and compiler tests,
at least six orders of
magnitude below the smallest tolerance (1e-9 for float64 kernels). If torch cannot run a node's op
on the device in float64, that node alone is evaluated with the NumPy function on the CPU, the
result is moved back, and the op's name goes into `reference.cpu_fallbacks`; on torch 2.11 with
CUDA 12.8 no op needs this. Kernels whose inputs are not all on one CUDA device (the numba CPU
backend) keep the NumPy reference.

* `TRUESTAR_VERIFY_DEVICE=auto` (default): the GPU when `reference.work_estimate` (the largest
  output, or the largest iteration space of a reduction) is at least `GPU_MIN_WORK` = 2^20
  elements, else NumPy. Below that NumPy takes a few milliseconds, while the GPU's first float64
  use in a process costs 0.1 to 0.2 s (CUDA loading each float64 kernel and cuBLAS once).
  `gpu` uses the device for every CUDA kernel; `cpu` uses NumPy for every kernel.
* On the device, large outputs are evaluated in blocks of their leading axes within 2^25 float64
  elements (256 MB) per intermediate array; the last chunked axis is cut into blocks as wide as
  fit: an S8192 causal attention check (B1 H2 D128) takes 1.1 s on the GPU; the CPU reference
  took 20.8 to 26.0 s per S8192 row in the kernel benchmark of 2026-11-24.

### Sliced float64 reference for large contractions (2026-11-24, opt in)

`TRUESTAR_VERIFY_F64=sliced` computes the device reference of a large two operand contraction on the
int8 tensor cores with a per entry bound proven at or below native float64's, and checks its first
call per shape against a CPU float64 matmul (docs/SLICED_F64.md). Measured 2.05x faster for the
float64 check of a 4096 cubed matmul on an L4; slower than native below 2048.

### The schedule is unchanged: every new shape signature is checked

A cheaper schedule was considered and rejected: verify a kernel once per dtype at a representative
size and once at its first distinct size, then trust the same code at every later batch size. It
is not as strong, so it would break "never introduce" #3. The generated code being identical does
not make its behaviour at a new size identical: masks at the last partial tile, a second row block
or a second program along the grid axis, 32 bit offset arithmetic and Triton specializing a
variant for a new power of two bucket are all reached first at some size that neither of the two
checked sizes covered. `tests/test_kernel_gpu_verify.py` holds such a kernel (right for 64 rows,
wrong past them, checked first at 7 and 64): any schedule that stops after two sizes passes it at
100 rows. So every new input shape signature (and every new launch config) is still checked; the
GPU reference makes each check cheap enough that this costs little.

### When verification runs, and what that does not catch

Verification is per process and per shape: a kernel is checked on its first call for each input
shape, dtype and launch config signature, and the record of what was checked lives in process
memory (`kernel.compiler._verified`), so a new process checks again. The compiled executor's region
and end to end checks run on the first run of each program and region (docs/COMPILER.md). What this
catches: a code generator or lowering bug that shows on the inputs of that first call, at every
shape seen (masks at a partial tile, a second row block, 32 bit offsets are reached first at some
size, and each new size is checked). What it does not catch:

* data dependent faults on later calls with the same shapes: an overflow or a fully masked row that
  only real data reaches, a NaN that only appears later, values outside the range the first inputs
  covered;
* races or nondeterminism that the first call happens not to show;
* faults on small elements smaller than the floor above (below 1/8 of the rms for elementwise
  kernels, 2x the rms for reductions, on the scale of the tolerance), and anything within the
  tolerance itself.

`TRUESTAR_VERIFY=all` checks every call (the float64 reference then runs on each one);
`truestar kernel` (docs/KERNEL_CHECK.md) runs a kernel on many input variants with a derived
tolerance, for the faults a first call check cannot see.

## 8. Limits (2026-11-24)

* GPU outputs of one kernel must share their axes; offsets are 32 bit, so tensors stay below 2^31
  elements.
* Attention head dims up to 256; each softmax score must contain exactly one dot product.
* Tile kernels need every reduction in the kernel to run over axes of the same size; other kernels
  are split by fusion.
* Autotuning searches a small fixed candidate list per loop shape, not an open space; the default
  configs were measured on one GPU (RTX 5070 Ti, sm_120). A tuned config is per power of two
  shape bucket, so a size far from the bucket's top may not get its own best config.
* Block sizes are Triton compile time constants, so a symbolic reduced or lane axis that crosses a
  power of two bucket compiles a new Triton variant even though Truestar's cache key is unchanged.
  Batch like symbols do not: since the tensor IR was wired in (docs/COMPILER.md), symbolic sizes are
  excluded from Triton's own argument specialization (on the value 1 and on divisibility by 16),
  the tile block row count does not follow a symbolic row count (in the defaults and in the tuning
  candidates), and the autotuner's key leaves out tile row symbols and the batch symbols of
  contraction and attention kernels. One tuned config, and one Triton variant, then serves every
  batch size; the price is that it is the config that won at the batch size that was tuned first.
  Strides and pointers keep Triton's default specialization.
* SPLIT duplicates the attention loop body (two or three loops), which makes a cold attention
  compile slower than with one loop (see the status log).
* The CPU backend widens float16 and bfloat16 to float32 and computes in mixed float32 and float64
  inside its loops (float32 values fused into a kernel are rounded to float32, section 4b);
  a float16 or bfloat16 store rounds through float32, so a sum result, formed in float64, and a
  contraction result (a float32 accumulator from 0.3.1, float64 under `TRUESTAR_CPU_ACC=float64`)
  are rounded twice to the 16 bit dtype (docs/SEMANTICS.md, SEM-SUM-7 and SEM-MATMUL-6);
  its attention is a plain loop nest (quadratic work per output element).
* NaN propagation through `max` and `min` reductions on the GPU follows the hardware and can differ
  from the reference; verification reports it as a NaN mismatch.
* No autodiff yet: kernels are forward only.
* No scan node: a recurrence over a carried state (linear attention, SSM scans) cannot be written in
  this IR. The chunked linear attention and SSD kernels are a kernel family of their own in
  `truestar.linattn` (docs/LINEAR_ATTENTION.md), checked against a float64 recurrence the same way.
* Conv kernels never split K: the summation order would change with the launch config. Deep layers
  with few output pixels (resnet18's 7 x 7 stage at batch 64) then run few programs with a long K and
  trail cuDNN (1.5x in float16, 2.2x in strict float32, 2026-11-24 measurement).
* The window shape loops over reductions element by element: right for pooling and depthwise
  convolution, slow for a dense convolution (which is why it refuses GEMM shaped sums).
