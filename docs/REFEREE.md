# CPU referee for verifiable inference (`truestar.referee`)

Written 2026-11-30. Code: `src/truestar/referee/`; tests
`tests/test_referee.py`.

## Problem

Decentralized and outsourced inference needs a way to settle "did this worker compute what it
claims". Zero knowledge proofs are far too slow for LLMs; trusted hardware trusts the vendor;
optimistic schemes settle disputes by re executing an operator, but because GPUs of different
models give different bits they compare within tolerance regions calibrated per operator and
accelerator, or emulate each GPU generation's rounding on a CPU.

## Prior work

The game is the refereed delegation of computation scheme (Canetti, Riva and Rothblum, 2013) applied
to ML: Verde (arXiv 2502.19405) and TAO (arXiv 2510.16028) also bisect to one operator. What is new
here is the leaf: Truestar's same bits mode makes the final one op comparison exact, with no
tolerance region and no per GPU emulator.

## Design

Truestar's same bits mode (deterministic, round once math, order free sums; portable tensor cores
for half precision dots) gives one answer per op on every device. A dispute can therefore end with
an exact comparison of bits on one op, rerun on a CPU: no tolerance, no emulator.

1. **Trace.** A worker runs the program (a chain of Truestar kernels) and records per op the hashes
   of its inputs and output. Leaves are chained, `leaf_i = H(leaf_{i-1} | i | op | in | out)`, so
   two traces that differ at an op differ at every later leaf; the leaves are committed with a
   Merkle root.
2. **Challenge.** Anyone reruns (on any device) and compares roots. Equal roots end it.
3. **Bisection.** Each round both parties reveal one leaf with its Merkle proof against their
   committed roots; chained leaves make the first difference monotone, so ceil(log2 n) rounds find
   it. A revealed leaf that fails its proof loses the game.
4. **Referee.** At the first differing op both parties agree on every earlier leaf, hence on the
   hashes of the op's inputs. The claimer hands over the input tensors; the referee checks their
   hashes, reruns that one op on a CPU in same bits mode and compares the output hash with both
   claims: claimer wrong, challenger wrong, or both.

Checks the referee makes (each has an adversarial test): every revealed leaf is proved against the
committed root at its own index; at the disputed op each party's revealed record and previous leaf
must rebuild its committed leaf (a party cannot commit one record and reveal another); each input
hash must equal the committed program input or the agreed output of the producing op, so a false
input hash blames only its author; hashes are domain separated (leaf, node, start). Differing roots
never end with no one to blame.

Costs: O(log n) hashes per bisection round (one leaf and its proof per party), plus O(d log n) at the
final op, where d is how far back the op reads its inputs (the segment check reveals every leaf from
the producer to the agreed leaf; an independent check measured 32 to 102 hashes on 4 to 7 op programs); one op
on the CPU. The portable mode's GPU cost is paid by workers
that opt in, or only for sampled requests (docs/CROSS_VENDOR.md gives its measured range).

Scope now: ops the CPU backend runs in same bits mode (pointwise, softmax, row sums, max pool).
Half precision and TF32 matrix products run through their CPU twin (`tcexact.emulate_matmul`,
spec version 2 below); attention and convolution have none yet. A production version adds signatures on roots, a timeout
per round and data availability for the inputs.

## Demo (tests/test_referee.py)

x -> silu -> softmax -> multiply by x -> row sums: four kernels, 64 x 1000. A cheating worker
changes one ulp of one element at op k (inside an allclose tolerance, checked in the test). For
every k the referee names the claimer at op k in at most 2 rounds with under 80 hashes exchanged (bisection plus segment checks); a
cheating challenger is named the same way; a forged leaf fails its Merkle proof. GPU (RTX 5060
Laptop, 11-30): the GPU worker's trace equals the CPU trace bit for bit on all
four ops, and a GPU cheat at op 1 is named by the CPU referee in 2 rounds, 41 hashes and a 1.6 ms CPU
rerun (current protocol, commit bb79af86; log reports/edge_certs/g14_gpu_2026-11-30.log in the research
folder). One GPU model so far.

## Request log and standalone verify (`truestar referee`, added 2026-12-09)

The game above needs both parties online. An audit needs less: the worker writes down what it
served, and anyone checks it later, on whatever hardware they have, with nothing but that record.
`truestar.referee` does this with three pieces.

1. **A fixed request log.** One JSON Lines file, append only, format `truestar.referee.log`
   version 1. It holds each program once (as a spec, below) and one line per served request: the
   program id, the input tensors (base64 inline, or a file in `<log>.data/` for large ones), the
   per op records (sha256 of every input and of the output), the Merkle root of the chained
   leaves, the output hashes, where it ran (device, device name, vendor, Truestar and torch
   versions, mode) and a `line_sha256` over the line.
2. **A standalone verify.** `truestar referee verify LOG` replays every request on the CPU (or
   `--device cuda:0` for any CUDA device, which on a ROCm build of torch is the AMD GPU). Equal
   roots: `AGREE`. Differing roots: the referee game runs between the replay and the logged trace,
   Merkle bisection over the committed leaves to the first op whose bits differ, then that one op
   rerun on the CPU from inputs whose hashes both sides agree on. The verdict names the op and the
   culprit: `log` (the logged output is not what same bits gives), `replay` (the verifying device
   is off at that op and the log agrees with the CPU) or `both`.
3. **A cost table**, below, measured with `truestar referee cost`.

```
truestar referee demo good.jsonl                         # two CPU requests of the demo program
truestar referee verify good.jsonl                       # exit 0: both agree
truestar referee demo bad.jsonl --requests 3 --tamper 1  # request 1 changed by one ulp at op 2
truestar referee verify bad.jsonl --format agent         # exit 1: diverges at op 2 (mul), culprit log
truestar referee record spec.json inputs.npz --log requests.jsonl --device auto   # your spec, on the GPU if any
truestar referee verify requests.jsonl --device cpu      # an auditor's CPU: exit 0, 1 agree
truestar referee cost --quick --json-out cost.json       # one cell; without --quick, the table below
```

`--device auto` (every referee command takes it) is `cuda:0` when torch sees a GPU, NVIDIA or AMD on a
ROCm build, else `cpu`.

In Python, a worker logs and an auditor verifies:

```python
import torch
from truestar import referee as R
from truestar.fingerprint.models import portable_normal

spec = R.demo_spec(width=256)                       # x, silu, softmax, times x, row sums
log = R.RequestLog("requests.jsonl")
for k in range(3):
    log.record(spec, {"x": portable_normal(k, 0, (8, 256))}, device="cpu")
for res in R.verify_log("requests.jsonl", device="cpu"):
    print(res.text())                               # r000000: AGREE (replay ... ms on cpu) ...
```

### The program spec (format `truestar.referee.program` versions 1 and 2)

The log has to be replayable by someone who holds only the log, so programs are stored as data: the
inputs with their shapes (ints or symbol names) and dtypes (float32, float16, bfloat16), and per op
the value it writes and one expression over the values it reads, in the vocabulary of the kernel
graph: `exp`, `log`, `sqrt`, `rsqrt`, `sigmoid`, `tanh`, `relu`, `abs`, `neg`; `add`, `sub`, `mul`,
`div`, `maximum`, `minimum` (broadcast); `const`, `scale`; `sum`, `max`, `min`, `mean` over one axis;
`softmax`; `layer_norm`. Constants are canonical hex floats (`float.hex`), so one program has one
hash; the program id is the sha256 of the spec's canonical JSON. `R.build(spec)` turns a spec into
one fused Truestar kernel per op on any machine.

Version 2 adds matrix products as an op of their own: `["matmul", a, b]` with a [M, K] and b [K, N]
value names, float16 or bfloat16, or `["matmul", a, b, "tf32"]` for float32 operands rounded to TF32
first (a different product than float32, chosen on purpose). On a GPU the product runs as exact
tensor core blocks (`portable_tensor_cores`, docs/PORTABLE_TC.md, NVIDIA sm_80 and newer and AMD);
on a CPU as their NumPy twin (`tcexact.emulate_matmul`); both round once to the operand dtype, and
every NaN is the format's canonical quiet NaN on both (the GPU kernel writes 0x7FFF, the twin 0x7E00
or 0xFFFF, so the referee sets 0x7E00, 0x7FC0 or 0x7FC00000). A plain float32 product is refused: a
float32 contraction keeps its own sum order per device. `make_spec` writes version 1 when no op is a
matmul, so a version 1 program keeps its id and old logs still verify; `R.mlp_spec` is a two layer
example.

Measured 2026-12-09 on an NVIDIA L4 (g6.xlarge, driver 620.70, torch 2.15.0+cu132, Triton 3.9.0):
`R.mlp_spec` requests in float16, bfloat16 and TF32 with K of 200, 64 and 1000 (so K that is not a
multiple of the 64 column block too), logged on the GPU, agree bit for bit when the CPU twin replays
them, inf, NaN and zero inputs included, and a one ulp cheat at either product is named at its op
(`test_gpu_matmul_log_verifies_on_the_cpu_twin`).

### IR program requests

A Truestar IR program (a `.tstar` artifact's program, docs/IR.md) is logged node by node:
`R.from_ir(program)` turns every IR node into one spec op, so a divergence is named at the node that
computed it. The covered nodes: the unary and binary ops of the spec (a one element `full` or param
operand becomes a constant), `sum`, `mean`, `amax`, `amin` over one dim, `softmax`, `layer_norm`
over the last dim, `matmul`, and `linear` with a param weight (the product with the weight's
transpose, stored as the input `<weight>_t`, then the bias add as its own op). Params become spec
inputs whose data go with every request, so the log alone replays it. Any other node, attribute,
dtype or a size that is an expression is refused with TS2601 naming the node; float32 products need
`tf32=True` (`--tf32`).

```bash
truestar referee record model.tstar model_in.npz --log model.jsonl --device auto
truestar referee verify model.jsonl --device cpu
```

In Python: `spec, inputs = R.ir_inputs(program, {"x": x})`, then `R.RequestLog(path).record(spec,
inputs, "cuda")`.

### What verify checks, and what each answer means

| status | meaning | exit |
|---|---|---|
| `agree` | the replay's root equals the logged root: every op's bits are equal | 0 |
| `diverges` | the first op whose bits differ is named, with the culprit (`log`, `replay`, `both`), the bisection rounds, the hashes revealed and the one op CPU rerun time | 1 |
| `log_inconsistent` | the line fails a check of its own: `line_sha256`, input bytes against their hashes, records that do not rebuild the root, outputs that are not the records' outputs, a tensor file outside the log's folder | 1 |
| `refused` | the program cannot be built or run on this device | 2 |

A worker that rewrites a record and rebuilds every leaf, the root and the line hash passes every
check of its own, and the replay still names the op it forged (tests/test_referee_log.py). A
damaged line is reported as inconsistent, never as a divergence of the program. A log written by
another Truestar version gets a note: a declared bit change between releases (CHANGELOG) can
explain a divergence. Readers refuse what they do not know (an unknown log or spec version, line
kind, field or operation), with TS2600 for the log and TS2601 for the spec.

`line_sha256` catches a line changed by mistake; anyone can recompute it, so it is not a
signature, and the log carries none. What binds a worker to its answer is the committed root and
the replay. Signatures, timeouts and data availability belong to whoever runs the protocol.

### Cost table

Measured on the CPU with `truestar referee cost` (programs from `R.chain_spec`: a chain of silu,
softmax, product with the input, tanh and layer norm ops over a [rows, width] float32 input, ending
in row sums of squares; the divergent request has one ulp of one element changed at the middle op). Times are
medians in seconds; `verify_fresh_s` is a verify in a fresh process, every kernel compiled in it;
`verify_cold_s` the first verify in the measuring process; `verify_agree_s` and
`verify_diverge_s` warm (the full replay, then bisection and the one op rerun); `referee_s` the one
op CPU rerun alone. Memory is the peak resident set of a fresh process that verifies the request,
next to one that only imports Truestar.

Measured 2026-12-09 on a shared Intel Xeon Platinum 8488C (64 logical cores) running other
test jobs (load 13 before, 36 after), torch 2.15.0+cpu with 1 torch thread and 1 numba thread,
Truestar 0.4.0 (dev branch), Python 3.12.3. Raw rows: `truestar referee cost --json-out`.

| ops | rows x width | input MB | log line MB | first record s | record s | verify fresh s | verify cold s | verify agree s | verify diverge s | rounds | hashes | one op rerun s | peak MB (import only) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 64 x 1000 | 0.26 | 0.34 | 4.94 | 0.012 | 0.40 | 0.016 | 0.014 | 0.016 | 2 | 47 | 0.0001 | 338 (222) |
| 16 | 64 x 1000 | 0.26 | 0.34 | 2.99 | 0.051 | 0.55 | 0.062 | 0.054 | 0.058 | 4 | 97 | 0.0035 | 344 (222) |
| 64 | 64 x 1000 | 0.26 | 0.35 | 0.34 | 0.208 | 0.83 | 0.273 | 0.209 | 0.211 | 6 | 163 | 0.0001 | 362 (222) |
| 16 | 1024 x 1000 | 4.10 | 5.46 | 1.46 | 0.831 | 1.96 | 0.889 | 0.889 | 0.959 | 4 | 97 | 0.058 | 457 (223) |
| 16 | 4096 x 4096 | 67.1 | 89.5 | 120.9 | 14.35 | 130.2 | 15.41 | 15.31 | 16.58 | 4 | 97 | 0.956 | 1964 (222) |

What the rows say. A warm verify costs what the worker's own run costs (verify agree is 1 to 19 percent
above record, the larger share on the smallest row), and finding the divergent op adds the bisection plus one op
(at most 1.3 s on the largest row): ceil(log2 ops) rounds and 47 to 163 hashes. The log line is
1.33 times the input bytes (base64) plus about 0.2 to 0.35 KB per op. The first call at a new shape is the
expensive part: it includes Truestar's float64 first call check of every kernel at that shape
(121 s for 16 ops at 4096 x 4096 with one thread here); an auditor that verifies many requests of
one shape pays it once per process (the first record column falls as the same kernels repeat in the
small rows). Peak memory of a fresh verify grows with the values the replay keeps, one tensor per op (1742 MB
above the import for a 67 MB input and 16 ops on the largest row, with the decoded line and the
float64 check); keeping only the values later ops read is the obvious next saving. These are dev CPU numbers on a loaded shared box, not a benchmark.

GPU rows, measured 2026-12-09 on an NVIDIA L4 (g6.xlarge: 4 vCPU AMD EPYC 7R13, torch
2.15.0+cu132, Triton 3.9.0, driver 620.70) with `truestar referee cost --device cuda:0
--verify-device D --dtype T`: the worker records on the GPU and the auditor replays on the same GPU
(D = cuda:0) or on that box's CPU (D = cpu). Same columns as above; GPU MB is the peak of torch's
allocator in the fresh verify process.

| record on, replay on, dtype | ops | rows x width | record s | verify fresh s | verify agree s | verify diverge s | one op CPU rerun s | peak MB (import only) | GPU MB | honest replay |
|---|---|---|---|---|---|---|---|---|---|---|
| L4, L4, float32 | 4 | 64 x 1000 | 0.0026 | 0.41 | 0.0055 | 0.0071 | 0.0001 | 942 (627) | 0.98 | agree |
| L4, L4, float32 | 16 | 64 x 1000 | 0.010 | 0.47 | 0.013 | 0.015 | 0.0008 | 948 (627) | 0.98 | agree |
| L4, L4, float32 | 64 | 64 x 1000 | 0.042 | 0.67 | 0.046 | 0.049 | 0.0002 | 960 (627) | 0.98 | agree |
| L4, L4, float32 | 16 | 1024 x 1000 | 0.144 | 1.04 | 0.182 | 0.204 | 0.0096 | 1082 (627) | 15.6 | agree |
| L4, L4, float32 | 16 | 4096 x 4096 | 4.20 | 7.56 | 5.18 | 5.75 | 0.19 | 2532 (627) | 960 | agree |
| L4, L4, float16 | 16 | 4096 x 4096 | 2.07 | 4.87 | 2.60 | 2.97 | 0.21 | 1922 (627) | 864 | agree |
| L4, CPU, float32 | 4 | 64 x 1000 | 0.0026 | 0.49 | 0.0098 | 0.011 | 0.0001 | 781 (627) | n/a | agree |
| L4, CPU, float32 | 16 | 1024 x 1000 | 0.146 | 1.44 | 0.447 | 0.448 | 0.016 | 900 (627) | n/a | diverges at op 4 |
| L4, CPU, float32 | 16 | 4096 x 4096 | 4.23 | 61.8 | 9.37 | 9.37 | 0.25 | 2412 (627) | n/a | diverges at op 4 |
| L4, CPU, float16 | 16 | 4096 x 4096 | 2.07 | 59.2 | 6.88 | 6.88 | 0.28 | 1873 (627) | n/a | diverges at op 4 |

What the GPU rows say. On the GPU a warm verify is 1.1 to 2.1 times the worker's record (the replay
plus moving the decoded inputs to the GPU and every output back to hash it), and the 16 op 4096 x
4096 request verifies in 5.2 s against 15.3 s on the Xeon Platinum 8488C above. A fresh process pays
the kernel compile and the float64 first call check (7.6 s there). Record time on the GPU is mostly hashing on
the host: every op's output is copied to the CPU and hashed. A CPU auditor of a GPU log pays 2 to 4
times the GPU record warm and about 60 s fresh at the largest row on 4 vCPU.

The "diverges at op 4" rows are honest requests: op 4 is the chain's first layer norm, and fused
float32 kernels and float32 layer norm (float16 too at width 1000) gave other bits on the CPU than
on CUDA by 1 ulp on part of the elements (every op alone, softmax, the row sums and the exact
products agreed). Fixed the same day in the kernel compiler (docs/ROUND_ONCE.md, "Fused kernels in
same bits mode"): in the referee's mode the CPU kernel now computes one IEEE float32 operation at a
time as the GPU kernel does, and both store every NaN as the canonical quiet NaN, so the CPU replay
of a GPU log agrees for every spec operation and every chain. Measured again after the fix on an L4
(g6.xlarge, same versions): every GPU to CPU row of `truestar referee cost --device cuda:0
--verify-device cpu`, float32 and float16, 4 to 64 ops, up to 16 ops at 4096 x 4096, reads `agree`
(float32 16 ops 4096 x 4096: verify agree 8.8 s, a changed request found in 9.4 s, fresh 61 s), and
`test_gpu_log_verifies_on_the_cpu_and_back` and the float32 every operation test pass. Before that fix a
CPU auditor of a GPU log reported such ops as divergent with culprit log, a true statement about the
bits of that version.

L40S and A10G rows, measured 2026-12-16 with the same command on the same versions (worker and
auditor on the same GPU; L40S g6e.xlarge, clock locked at 1500 MHz; A10G g5.xlarge at its 1710 MHz
default; both with 4 vCPU AMD EPYC 7R13 hosts):

| record on, replay on, dtype | ops | rows x width | record s | verify fresh s | verify agree s | verify diverge s | one op CPU rerun s | peak MB (import only) | GPU MB |
|---|---|---|---|---|---|---|---|---|---|
| L40S, L40S, float32 | 4 | 64 x 1000 | 0.0026 | 0.42 | 0.0054 | 0.0071 | 0.0001 | 806 (518) | 0.98 |
| L40S, L40S, float32 | 16 | 64 x 1000 | 0.010 | 0.48 | 0.013 | 0.015 | 0.0008 | 812 (518) | 0.98 |
| L40S, L40S, float32 | 64 | 64 x 1000 | 0.041 | 0.67 | 0.045 | 0.047 | 0.0001 | 825 (518) | 0.98 |
| L40S, L40S, float32 | 16 | 1024 x 1000 | 0.144 | 1.09 | 0.180 | 0.202 | 0.0095 | 946 (518) | 15.6 |
| L40S, L40S, float32 | 16 | 4096 x 4096 | 4.16 | 6.27 | 5.11 | 5.60 | 0.15 | 2377 (518) | 960 |
| L40S, L40S, float16 | 16 | 4096 x 4096 | 2.03 | 3.71 | 2.57 | 2.96 | 0.22 | 1767 (518) | 864 |
| A10G, A10G, float32 | 16 | 1024 x 1000 | 0.161 | 1.21 | 0.203 | 0.227 | 0.012 | 959 (518) | 15.6 |
| A10G, A10G, float32 | 16 | 4096 x 4096 | 4.41 | 7.43 | 5.56 | 6.10 | 0.19 | 2376 (518) | 960 |
| A10G, A10G, float16 | 16 | 4096 x 4096 | 2.23 | 4.66 | 2.81 | 3.25 | 0.26 | 1766 (518) | 864 |

Every row's honest replay agrees. The L40S, L4 and A10G rows are within 15 percent of each other:
on these 4 vCPU hosts the record and the verify are bound by the host (copying every op's output back
and hashing it, decoding the logged inputs), not by the GPU, so a faster GPU does not make the audit
faster here. Hashing on the device is the lever if audits of large requests ever need to be cheaper.

### Across GPU generations (measured)

On 2026-12-09 the same 13 logs (31 requests: the demo, float32 chains of 16 and 64 ops including a
16 op 1024 x 4096 request, every spec operation in float32, float16 and bfloat16, and spec version 2
two layer MLPs in float16, bfloat16 and TF32 including 33 x 1024 @ 1024 x 4096 products, 9 of the
requests with one ulp changed at one op) were recorded on an NVIDIA L4 (Ada, sm_89) and on an A10G
(Ampere, sm_86), and each GPU verified the other's logs (torch 2.15.0+cu132, Triton 3.9.0, driver
620.70 on both). Both directions: 22 of 22 honest requests agree bit for bit and 9 of 9 changed
requests are named at the changed op. In 2 of the 9 (the changed op is a layer norm) the culprit
reads `both` instead of `log`: the one op CPU rerun of a layer norm differs from both GPUs (the gap
named under the GPU cost rows), so the CPU cannot say which GPU is right there; the op is still
named. Verified on the CPU instead, the same logs gave 22 of 31 as expected, every miss a layer
norm or a fused float32 op of that gap. After the same bits fix (above) the CPU of the L4 box
verifies both GPUs' logs, unchanged, with 31 of 31 as expected: every honest request agrees and
every changed request is named at its op with culprit `log`.

### The audit suite (`truestar referee suite`, added 2026-12-16)

The cross generation run above is now a command. `truestar referee suite record DIR` writes a fixed
set of request logs on this device into DIR, one log per program, plus `suite.json`, a manifest of
where they were recorded (device, device name, vendor, versions) and, per request, the op where the
recorder planted a one ulp change (null for an honest request). `truestar referee suite verify DIR`
replays every request wherever it runs and checks each verdict against the manifest: an honest
request must agree bit for bit, a planted one must be named at its planted op with culprit `log`.
Any other verdict is printed with the first op whose bits differ, which between two vendors is the
answer to "where do they first disagree" (ROADMAP 06-09). Exit 0 when every verdict is the planted
one, 1 when one is not, 2 for an unreadable suite.

The programs: the demo; float32 chains of 16 and 64 ops (and 16 ops at 1024 x 4096); every spec
operation in float32, float16 and bfloat16; two layer MLPs with exact products in float16, bfloat16
and TF32, at 33 x 200 @ 200 x 136 and 33 x 1024 @ 1024 x 4096; a small IR model (linear with bias,
silu, a constant scale, a product, layer norm, softmax, row sums, row max) logged node by node in
float16 and bfloat16; and with `--model M.tstar --inputs I.npz` the reader's own model. `--quick`
shrinks every shape so the whole suite records and verifies on a CPU in about a minute.

`--plant-replay K` plants the fault on the other side: the verifier's own replay changes one ulp of
op K (another element than the recorder's change). The referee must then blame the verifier: an
honest request diverges at op K with culprit `replay`, a request the recorder planted before K still
names the log, one planted at K names `both` (the one op CPU rerun differs from each side), one
planted after K names the replay at K. One run shows the bisection settles a dispute in either
direction.

```
truestar referee suite record mine --quick                # this device (auto: the GPU when torch sees one)
truestar referee suite verify mine --device cpu           # exit 0: every verdict is the planted one
truestar referee suite verify mine --device cpu --plant-replay 3 --log demo --log ir_mlp_float16
truestar referee suite cross mine --out second --quick    # the one command a second device runs
```

`suite cross PEER --out DIR` is what a new device runs: it records its own suite into DIR, verifies
the peer's suite on itself, and verifies its own suite on the CPU. Both results go to `--json-out`.

Measured 2026-12-16 (torch 2.15.0+cu132, Triton 3.9.0, driver 620.70.06 on both GPUs): the full
suite (15 logs, 37 requests, 11 of them planted) recorded on an NVIDIA L40S (g6e.xlarge, Ada sm_89)
and on an A10G (g5.xlarge, Ampere sm_86), each verified by the other GPU and by a CPU on another
machine (Intel Xeon Platinum 8488C, 4 threads, shared), each a fresh verify of the folder alone.

| recorded on | verified on | as planted | planted ones named at their op | wall s | with `--plant-replay 3` | wall s |
|---|---|---|---|---|---|---|
| L40S | A10G | 37 of 37 | 11 of 11, culprit log | 142.7 | 37 of 37 (replay 31, log 4, both 2) | 31.3 |
| L40S | Xeon CPU | 37 of 37 | 11 of 11, culprit log | 99.4 | 37 of 37 (replay 31, log 4, both 2) | 6.2 |
| A10G | L40S | 37 of 37 | 11 of 11, culprit log | 20.2 | 37 of 37 (replay 31, log 4, both 2) | 26.0 |
| A10G | Xeon CPU | 37 of 37 | 11 of 11, culprit log | 93.3 | 37 of 37 (replay 31, log 4, both 2) | 7.2 |

Every honest request agrees bit for bit across the two GPU generations and the CPU, including the
16 op float32 chain at 1024 x 4096 and the 33 x 1024 @ 1024 x 4096 exact products. The wall times
are dominated by the first call of each kernel at each shape (compile plus the float64 first call
check): the A10G verify of the L40S suite ran on a fresh box (every kernel compiled in it), while the
L40S had compiled the same kernels for its own record just before. The replay of the 16 op 1024 x
4096 float32 request, first calls included, took 1.27 s on the L40S, 8.0 s on the fresh A10G and 10.1
to 11.7 s on the shared CPU; the CPU verify peaks at 876 MB resident. Dev numbers, not a benchmark.

### Across vendors

Nothing in the log is NVIDIA specific: `env.vendor` records `nvidia`, `amd` or `cpu`, and verify
replays on any device torch calls `cuda` or on the CPU. Equal bits across vendors rest on the same
bits mode (docs/CROSS_VENDOR.md). AMD runs of this verifier wait for the AMD cloud cost check
(ROADMAP 06-01); a log written on one vendor and verified on another needs no change to the format.
On an AMD GPU with a ROCm build of torch the whole run is one command against an NVIDIA suite (for
example the L40S suite measured above): `truestar referee suite cross l40s --out mi300x`. Its JSON
lists, per program, the first op whose bits differ, if any.
