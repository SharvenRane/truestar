# Mixture of experts

`truestar.moe` (2026-11-24) lowers routed top k MoE layers at import, runs them with a fixed tie rule
and a grouped expert kernel whose results do not depend on scheduling, and reports the tokens whose
expert choice is not determined in the working precision.

## What is covered

transformers 5.x writes a routed MoE block as a router child that returns `(logits, weights,
indices)` and an experts child holding stacked `gate_up_proj [E, 2I, H]` and `down_proj [E, H, I]`,
computing `act(gate) * up`. Truestar lowers every experts module of that form, checked on the
instance: no biases, not transposed, the default gate, an `act_fn`. Measured on transformers 5.24
with tiny random configs (`truestar.testing_hf.MOE_2026`, 4 experts top 2; DeepSeek also with 8
experts in 4 groups, top 2 groups):

| family | before (9a9ad96) | after: import, float64 error, compile (CPU, CUDA), train (gradient error) |
|---|---|---|
| Mixtral | refused TS940 | PASS 3.0e-16, PASS, PASS 3.0e-16 |
| Qwen3 MoE | refused TS940 | PASS 3.4e-16, PASS, PASS 5.0e-16 |
| OLMoE | refused TS940 | PASS 4.4e-16, PASS, PASS 6.5e-16 |
| DeepSeek V3 (shared plus routed) | refused TS940 | PASS 2.9e-16, PASS, PASS 2.9e-16 |
| DeepSeek V3, group limited routing | refused TS940 | PASS 3.1e-16, PASS, PASS 1.8e-16 |

The float64 error is the relative max difference between the imported program and transformers'
own eager experts, both in float64; the gradient error is the same for every parameter's gradient
(`scripts/op_coverage.py --sources hf --train --compile cpu`). Since 2026-11-28 the importer's
static form also covers transposed weights, biases, a module's own gate and ungated experts, and
Llama 4's dense block: gpt-oss, Llama 4, Nemotron H, Qwen3 Next and Kimi Linear import
(docs/MODEL_COVERAGE.md, Coverage 3). `use_grouped` covers the plain layout above only.

Since 2026-12-03 (transformers 5.25 refresh) a norm after each expert is covered too, between the down
projection and the routing weight: the module's own `post_expert_norm` when the class declares
`has_post_expert_norm` (Muse Spark), and an RMSNorm with one weight row per expert in a subclass listed
in `truestar.moe.coverage.PER_EXPERT_NORM` (Ergo). Before, Ergo's experts were lowered as their
parent class and the import dropped that norm: a wrong result 0.77 off float64 with no refusal
(tests/test_hf_models.py `ergo`, fail before on the release head 91dcc840). Any other subclass that
replaces the experts forward with steps of its own is now refused with TS940, naming the class.

Two guards since 2026-12-03 (hf525x, `truestar.moe.known`) close that class of bug for every experts
module the lowering replaces, whatever its parent:

* TS943 `moe_experts_forward_unknown`: the forward the module runs must be the single implementation
  the lowering reads. Every class on the MRO that defines `forward` counts (transformers'
  `use_experts_implementation` dispatch is read through to the forward it wraps); exactly one may
  remain, written in its own class body, and none may sit on the instance. A subclass with a forward
  of its own over its parent's (a scale, a norm, a clamp around `super().forward`) is refused, unless it
  is listed with the steps the lowering writes (`PER_EXPERT_NORM`). The same rule holds for the
  Llama 4 dense block and the 4.x Qwen3 Next block. Before, a subclass of a plain experts class adding
  one step imported 0.47 off float64 (0.54 for the post expert norm layout), no refusal (measured before the fix).
* TS944 `moe_lowering_float64_mismatch`: before an import uses the static form, it runs against the
  module's own forward in float64 on a small generated case (the module's first two or three experts
  with generated weights, eight tokens, two routes each; casts to float32 kept in float64 on both
  sides as the reference interpreter reads them). Over `8 * (H + I + k + 8) * 2**-53` of the largest
  output, the module is refused. This catches a step inside a single forward that TS943 cannot see.
  Cached per class, layout, shapes, activation and the non tensor scalar attributes of the module and
  its submodules (a clamp limit, an alpha: two instances that differ only there are checked apart):
  measured on a 16 core Linux server (2 threads; dev measurement, result file not published yet) 1.7 ms for a tiny layer, 70 ms for a Qwen3 30B A3B layer, 0.97 s for a
  Mixtral 8x7B layer, 0.1 ms cached. The generated case has eight tokens on distinct routes, so a
  branch that depends on the data (expert capacity, token dropping, a route with no tokens) is not
  exercised; such a branch inside a single forward is not proven by this check.

A recurrent subclass of `torch.nn.RNN`, `LSTM` or `GRU` with a forward of its own is no longer
replaced by `rnn_seq` over a symbolic length (that dropped its steps the same way); torch.export
traces it as written.

Not covered, refused with TS940 and the reason in the message: per expert modules, Switch Transformers and NLLB MoE (expert
capacity dropping), and any layer exported outside the lowering.

## How it is lowered

* **Importer** (since 2026-11-27): `ir.import_module` runs `truestar.moe.lowered(model)` around
  torch.export. Each covered experts module whose activation is one of `silu`, `gelu`,
  `gelu_tanh`, `relu` (found by value on a float64 probe, `truestar.moe.routed.act_name`) then
  calls `torch.ops.truestar.moe_experts`, which imports as the IR op `moe_experts(x, idx, w, gate_up,
  down) act=` (`truestar/ir/moe_ops.py`): output [T, H], no data dependent shapes, float64
  reference (the per slot definition). Its reverse rule emits one `moe_experts_grad` node with the
  four cotangents (x, w, gate_up, down); forward mode and batching use its lowering, the static form
  below. Any other activation keeps the static form at import.
* **Compiled** (`truestar.moe.routed`, an index step checked against float64 on its first run):
  only the routed experts run. Every dtype the kernels take (float32, bfloat16, float16) runs the
  Triton **tiles** method: one stable
  sort of the T k (token, slot) pairs by expert, each expert's rows cut into tiles listed on the
  device (no host sync, so the step records into a CUDA graph), an up projection that gathers its
  tokens' rows of x and fuses `act(gate) * up`, a down projection, and a combine that sums each
  token's k slots in slot order in float32 (a gather, no atomics). The backward fuses the
  activation's derivative into the first matmul and computes each weight gradient tile by one
  program walking that expert's rows in order. Block sizes depend on the call's dims, dtype and
  float32 precision only; the reduction block depends on the dtype and precision alone, so a token's
  output, `dx` and `dw` rows do not depend on the other tokens in the batch.
  **Float32** (since 2026-11-28) runs these same kernels. Strict float32 is one fused multiply add
  chain per output element, in order, on the tiles of the contraction kernels' strict float32 rule
  (128 rows by 256 columns, reduction block 16, 8 warps; 64 row tiles when an expert averages under
  96 rows). TF32 runs on tensor cores only under the TF32 policy: a compiled program's resolved
  `allow_tf32` (docs/COMPILER.md, Dtypes), or for an eager call
  PyTorch's float32 matmul precision as `compiler.runtime.torch_allows_tf32` reads it; the float64
  check then uses the TF32 tolerance. Before 2026-11-28 float32 took a **segments** method (one host
  read of the E + 1 offsets, then one cuBLAS matmul per expert): it could not record into a CUDA
  graph and a token's bits could change with the batch (measured: a token run alone against the
  same token in a batch of 1031, tests/test_moe.py). It is kept only behind
  `TRUESTAR_MOE_METHOD=segments` as the vendor baseline of `scripts/moe_routed_bench.py`
  (TEMPORARY, removed once the strict float32 tiles are measured at parity; on an L4 the first
  float32 tiles config reached 3 to 6 TF/s of the 30 TF/s float32 peak, see below, and the new
  config is not measured yet).
  **GPUs without Triton tensor core dots** (NVIDIA below sm_80, e.g. the T4, sm_75): Triton 3.7
  compiles every `tl.dot` there to float32 fused multiply adds (no mma.sync for sm_75, any dtype),
  and the tensor core tiles then spill 21 to 70 KB per thread (ptxas -v at the T4 MoE row). Those
  GPUs take `routed.FMA_RULE` (64 row tiles, reduction block 16, at most 32 accumulators per thread,
  no spills, strict float32 products), picked by `routed.fma_only` from the architecture. The same
  kernels, plan, slot order and combine run, and there each output element is one fused multiply
  add chain in order, so the rule changes no bit against the tensor core tiles on that GPU
  (tests/test_moe_sm75.py; `routed.LAUNCHES` counts launches per rule and kernel).
  In a gradient program the `moe_experts` step keeps its buffers (the sort, `h`, `a`, `y`) for the
  `moe_experts_grad` step on the same operands, so the routed forward runs once per call, not twice.
* **Static form** (`truestar.moe.static_experts`, the lowering of `moe_experts`): every expert on
  every token, the routed ones kept by a mask, in expert order. Unrouted experts add an exact zero
  (a `where`, never `0 * y`). It costs E / k times the expert FLOPs of the routed form.
* **Routing**: the router imports as written. Its `topk` is the IR's `topk`, the first k of a stable
  sort. The tie rule, on every device: a larger score first; bitwise equal scores to the lower expert
  index; NaN above every number (`truestar.moe.TIE_RULE`).
* **Eager**: `truestar.moe.use_grouped(model)` runs each covered experts module with
  `grouped_experts` and every MoE block's `torch.topk` under the tie rule; `restore(model)` undoes it.
  `grouped_experts` sorts the (token, slot) pairs by expert with a stable sort, gathers each
  expert's tokens into one block, runs one matmul pair per expert, puts the results back by a
  permutation (no atomic adds) and sums the k slots in a fixed order. The first call per shape,
  dtype and device is checked against the same math in float64 (TS1181, `TRUESTAR_VERIFY` as for
  every kernel).

```python
from truestar import ir, moe
prog = ir.import_module(model, args)      # covered MoE layers lowered, the rest refused by name
moe.use_grouped(model)                    # eager: grouped experts, fixed tie rule
```

## Measured on one NVIDIA L4 (Modal, torch 2.11 cu130, TF32 off)

| check | result |
|---|---|
| grouped experts, float32 against float64 (256 tokens, 8 experts, top 2) | 2.4e-7 (CUDA), 6.6e-7 (CPU) relative |
| grouped experts, two runs, forward and every gradient | bitwise equal on CPU and on CUDA |
| compiled program (the 5 configs), two runs | bitwise equal on CPU and on CUDA |
| compiled program against float64 | at most 2.5e-7 (CUDA), 1.1e-7 (CPU) relative |
| compiled program, CPU against CUDA | not bitwise equal (different matmul kernels); same experts chosen |
| eager with `use_grouped`, CPU against CUDA | the same experts for every token in every layer of the 5 configs |

Speed of one experts call, median of 30 timed calls after 5 warm up calls, the float64 check off,
inputs drawn once (`scripts/moe_bench.py --only speed`), one run on one L4:

| config | dtype | grouped | transformers eager | transformers grouped_mm |
|---|---|---|---|---|
| 512 tokens, 8 experts, top 2, H 256, I 512 | float32 | 1.18 ms | 3.09 ms | 0.73 ms |
| same | bfloat16 | 1.19 ms | 3.12 ms | 0.73 ms |
| 8192 tokens, 32 experts, top 4, H 1024, I 1408 | float32 | 39.6 ms | 43.9 ms | 40.9 ms |
| same | bfloat16 | 10.0 ms | 15.9 ms | 10.5 ms |

The grouped kernel is faster than the library's eager loop at both sizes and slower than its
`grouped_mm` at the small one, where the one Python loop over experts dominates; whether `grouped_mm`
is bitwise reproducible was not measured. These are single runs, not checked against the roofline.

## Routed execution: measurements (2026-11-27)

Correctness, measured (tests/test_moe.py, scripts/moe_routed_check.py; RTX 5070 Ti, TF32 off): forward
and the four gradients against the float64 definition, 203 tokens, 9 experts (one with few rows),
top 3, H 72, I 40: at most 2e-6 relative in float32 and 3e-2 in bfloat16 for silu, gelu and
gelu_tanh; every output and gradient bitwise equal over two runs; the compiled gradient program of
the tiny block bitwise equal over two calls and within 1e-4 of float64; a bfloat16 block whose
router keeps float32 islands compiles with `mixed=True` and passes its region checks. On
transformers 5.24.1 blocks at T 512 (RTX 5070 Ti, shared GPU, provisional), float32 compiled
Truestar against float64: Qwen3 MoE (64 experts, top 8, H 2048, I 768) output 5.5e-7, gradients at
most 7.6e-7; Mixtral (8 experts, top 2, H 1024, I 3584) output 9.6e-7, gradients at most 1.5e-6;
transformers eager float32 on the same inputs 5.2e-7 and 9.2e-7. Bitwise over two calls and over a
CUDA graph replay: yes for both. In bfloat16 the end to end check used to refuse the compiled block
(relative error 0.32 for Qwen3, 0.78 for Mixtral, bar 0.1) while every region passed its own check
(largest 5.7e-3 and 7.1e-3): random router weights put tokens on near ties at the top k boundary,
bfloat16 picks other experts than float64 there, and the check compared two different routings.

### Near ties at the router (2026-11-28)

Measured on the benchmark blocks at 512 tokens (CPU, the router in bfloat16, the experts in float32):
2 tokens of the Mixtral block and 17 of the Qwen3 block take another expert set than float64. That
alone moves the float64 output by 0.62 and 0.195 of its largest value. Against float64 on the SAME
routes the run is 0.0042 away in both. Every changed place holds a score within 0.32 (Mixtral) and
0.87 (Qwen3) times twice the largest score error of its own token, so each is a near tie.

A verified call (float32, and mixed precision) now records the route of every `topk`. A place that
differs from float64 is a near tie when its two scores are within the noise an independent
evaluation in the declared precision shows on the scores of that token (4 times in mixed precision,
8 times in float32, as for max pool winners): it is named (`cp.near_ties`, TS783) and the float64
reference takes the routes of the run; the output bar is unchanged (0.1 in bfloat16). Any other
difference is refused ("not a near tie"): a router with one expert logit 0.04 too high passes its
region check in bfloat16 and is refused here. A compile cache record of a program with a `topk` on
float scores is keyed on the input values (tests/test_route_tie_verdict.py).

Tiles kernels alone on one L4 (Modal, idle, median of 5 after 2 warm up calls, block size sweep
`scripts/moe_routed_sweep.py --quick`, forward of the routed experts, router excluded):

| tokens, experts, top k, H, I | bfloat16 forward | backward | float32 forward (tiles) |
|---|---|---|---|
| 8192, 8, 2, 1024, 3584 | 9.4 ms (38 TF/s, 31% of 121) | 24.5 ms | 60 ms (6 TF/s) |
| 8192, 64, 8, 2048, 768 | 19.3 ms (31 TF/s) | 47.4 ms | 113 ms |
| 512, 64, 8, 2048, 768 | 3.6 ms (weights 604 MB: 2.0 ms at 300 GB/s) | 6.0 ms | 12.6 ms |
| 512, 8, 2, 1024, 3584 | 1.7 ms (weights 176 MB: 0.6 ms) | 2.3 ms | 5.5 ms |

Against the baselines (transformers eager, its `grouped_mm`, `torch.compile(mode="max-autotune")`,
forward and training step, bfloat16 and float32): **pending, Modal exhausted**. Two L4 runs were
lost (one failed on the bfloat16 mixed precision compile, fixed since; one ended without output,
most likely inside the max-autotune compile) and the PC GPU was shared. The command for the quiet
window run:

```
PYTHONPATH=src python scripts/moe_routed_bench.py --only qwen3,mixtral --tokens 512,2048,8192     --dtypes bfloat16,float32 --rounds 2 --reps 10 --json moe_routed_bench.json
```

It needs transformers 5.x (installed by the script when missing) and writes one JSON row per
config: medians and 10th to 90th percentile spreads, float64 errors, bitwise flags, routing tokens
that differ from float64, and a roofline line.

### Float32 on Truestar's own kernels (2026-11-28)

Correctness, measured (tests/test_moe.py, RTX 5070 Ti, shared GPU): strict float32 forward and the
four gradients against the float64 definition within 2e-6 relative (silu, gelu, gelu_tanh) and
bitwise over two runs; TF32 within the TF32 tolerance, bitwise over two runs, and different bits
from strict float32; no synchronizing CUDA call in the forward or the backward
(`torch.cuda.set_sync_debug_mode("error")`); the forward recorded into a CUDA graph replays bitwise
on other inputs and another routing; a token's output, `dx` and `dw` rows are bitwise the same alone,
in batches of 37, 300 and 344 tokens and in the full batch of 1031 (strict and TF32). The old
segments method fails the sync, graph and batch tests.

Speed: **not measured** (sprint rule: one benchmark pass at sprint end). The float32 rows of the
command above time, in one process on one GPU, `ts_kernel` (the new default),
`ts_kernel_segments_cublas` (the float32 default before this change, the vendor baseline),
`ts_kernel_tf32` and `hf_eager_tf32` (TF32 allowed), next to `ts_compiled`, `hf_eager`,
`hf_grouped_mm` and `hf_compile`:

```
PYTHONPATH=src python scripts/moe_routed_bench.py --only qwen3,mixtral --tokens 512,2048,8192 --dtypes float32 --rounds 3 --reps 10 --json moe_routed_bench_fp32.json
PYTHONPATH=src python scripts/moe_routed_sweep.py --quick
```

The second command sweeps the float32 block sizes. Measured on the RTX 5070 Ti (1500 tokens, 6
experts, top 2, H 200, I 136; four configs with reduction blocks 16, 32 and 64, row tiles 32 to 128):
the output and all four gradients are bitwise the same for every config, in strict float32 and in
TF32, so the result can replace `routed.config`'s float32 rows as measured.

## Near tie router report

```python
from truestar.moe.ties import router_ties
rep = router_ties(model, args, dtype=torch.bfloat16)   # float64 on the CPU against bfloat16
print(rep.describe())
```

For each covered layer, the model runs in float64 on the CPU and in the working precision on its
device; hooks read each router's input in both. Per token and expert, the router logit's rounding
bound is `(2u + gamma_H(u_acc)) * sum_i |W_ei| |x_i|` plus `sum_i |W_ei| |x_wp,i - x_i|`, the error
that reached the router from earlier layers. Softmax routers compare logits (8 float32 ulps added for
the softmax), DeepSeek style routers `sigmoid(logit) + bias`, and group limited routing is tested at
the group boundary as well. A token is a near tie (TS1182) when its float64 gap between the k-th and
(k+1)-th score is at most the sum of their bounds. A token whose expert set changed in the working
run although it is not a near tie is TS1183; a router whose rule the report does not bound is listed
as TS1184.

On the 5 configs above: no near ties in float32; in bfloat16, 2 of 24 tokens (Mixtral), 5 of 24
(Qwen3 MoE), 4 of 24 (OLMoE), 2 of 12 (DeepSeek V3) and 1 of 12 (group limited). With a router
planted so two experts differ by about 1e-9 at the top 2 boundary, every token is flagged, for
example:

```
router near ties (float32 on cpu, bound from float64)
  gate: 8 tokens, top 2, 8 near ties, 7 expert set changes (0 not near ties), smallest gap/bound 8.97e-06
    TS1182 token 0 (0, 0): experts 2 and 1 differ by 3.820e-09 in float64, bound 1.398e-05 (flipped)
```

## Expert parallel (2026-11-30)

`truestar.moe.expert_parallel` spreads a routed layer's experts over the ranks of an expert group:
member p of n holds experts p E / n to (p + 1) E / n - 1 and its own tokens with their routing.

```python
from truestar.moe import expert_parallel as EP
groups = EP.make_expert_parallel_groups(world, ep)      # expert groups, data parallel groups, all ranks
comm = DeviceComm(rank, world, device, backend, groups)  # truestar.parallel.devices
eg, dg = EP.expert_parallel_groups(world, ep)
group = EP.ExpertGroup(comm, [g for g in eg if rank in g][0], num_experts)
out = EP.ep_routed_experts(x, idx, w, gate_up[group.local()], down[group.local()], "silu", group)
```

One call: an all gather of a small header (layout, gradients wanted, a bad index flag and the pair
counts), an all to all of the token rows, expert index and weight grouped by destination member in
(token, slot) order, the local experts through the single device routed path with the block sizes
the single device call over the group's tokens picks, the reverse all to all of the unweighted
outputs, and the combine on the token's rank in slot order (on CUDA the routed combine kernel).
Backward is the reverse exchange; expert weight gradients stay on their member; with data parallel
over expert groups, an expert's gradient is summed over its data parallel group by the fixed rank
order all reduce, like the router's.

Bitwise, not close: each expert receives its rows from the members in group order, each member
sends in (token, slot) order, so the rows reach the expert in the order the single device call's
stable sort gives them, in the same tiles. Nothing depends on which member answers first.
Measured (tests/test_moe_expert_parallel.py, gloo ranks, silu, E 8, k 4, unequal tokens per rank):
the output, dx, dw, every expert gradient, the router gradient and the parameters after one AdamW
step equal one process, every bit, on the CPU at ep 2, ep 4 and ep 2 x dp 2 (float32, and float64
and bfloat16 at ep 2) and on one shared GPU at ep 2 (float32, bfloat16; Triton tiles). The one
process runs the single device layer over each expert group's tokens; at ep 2 x dp 2 that is a data
parallel run of the single device layer (each group's gradients, summed over groups in group order).
Skewed load is covered: every token routed to half the experts, so some members receive no rows,
and a rank with no tokens; such a member runs nothing and still joins every exchange. A planted
arrival order combine is caught on both. Not checked against float64 on its own, as
`routed.routed_experts` is not (`grouped_experts` and the compiled `moe_experts` step are).

No member is left waiting: whatever one member alone gets wrong is raised on every member before
any row moves (TS680, the parallel layout code): an expert count the group size does not divide,
the wrong number of local experts, bad shapes, dtypes or activation, inputs on two devices, and
members that disagree on k, width, dtypes, activation, gradients wanted, device type, TF32, the
Triton kernels or the method (`TRUESTAR_MOE_METHOD=segments` is refused); members must be listed
in ascending rank order. An expert index out of range on any member raises TS1180 on every member,
and a failure inside one member's local experts (out of memory, say) is met with a flag before the
next exchange and raised on every member. Every member must run the backward of every call it ran
forward; one that skips it leaves the others waiting. Not built: placements other than contiguous
blocks, capacity limits (tokens are never dropped), overlap of the exchange with compute, and a
fused dispatch kernel; on gloo with CUDA tensors every exchange is staged through the host.
`scripts/ep_dispatch_bench.py` times the layer at world n against one GPU and the exchange share.

## Codes

TS943 an experts forward the lowering does not know; TS944 the static form differs from the module's
forward in float64 (see What is covered). TS1180 an expert index outside 0..E-1; TS1181 grouped experts differ from float64; TS1182 router near
tie; TS1183 routing change that is not a near tie; TS1184 router rule not bounded. Expert parallel
layouts the path does not run raise the parallel layout code TS680. They are defined in
`truestar.moe.codes` and move into `truestar.codes` with their rows in docs/AGENT_INTERFACE.md.
