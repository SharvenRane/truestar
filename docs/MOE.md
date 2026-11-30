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

Not covered, refused with TS940 and the reason in the message: a norm after each expert, per expert
modules, Switch Transformers and NLLB MoE (expert capacity dropping), and any layer exported outside the
lowering.

## How it is lowered

* **Importer** (since 2026-11-27): `ir.import_module` runs `truestar.moe.lowered(model)` around
  torch.export. Each covered experts module whose activation is one of `silu`, `gelu`,
  `gelu_tanh`, `relu` (found by value on a float64 probe, `truestar.moe.routed.act_name`) then
  calls `torch.ops.truestar.moe_experts`, which imports as the IR op `moe_experts(x, idx, w, gate_up,
  down) act=` (`truestar/ir/moe_ops.py`): output [T, H], no data dependent shapes, float64
  reference (the per slot definition). Its reverse rule emits one `moe_experts_grad` node with the
  four cotangents (x, w, gate_up, down); forward mode and vmap use its lowering, the static form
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

## Codes

TS1180 an expert index outside 0..E-1; TS1181 grouped experts differ from float64; TS1182 router near
tie; TS1183 routing change that is not a near tie; TS1184 router rule not bounded. They are defined in
`truestar.moe.codes` and move into `truestar.codes` with their rows in docs/AGENT_INTERFACE.md.
