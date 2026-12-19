# What determinism costs: Truestar against PyTorch, torch.compile, vLLM and SGLang

First written 2026-11-27.

Harness: `scripts/bench_determinism.py`. Raw data: `docs/data/determinism/`.

## The claim under test

Truestar's strategic claim is that it is the fastest stack that gives the same bits every run, and
the same bits for a row whatever else is in its batch. Other stacks reach that only with flags that
cost speed. Until this page the claim had never been measured. The harness measures each stack in its
deterministic mode next to its fast mode, and it checks every mode's promise instead of trusting it:

* **run to run**: the same call three times, bitwise (decode: the same batch three times, tokens and
  logprobs bitwise);
* **batch invariance**: a row computed alone (and at batch 3 for the ops rows) against the same row
  inside the full batch, bitwise; decode: requests 0 to 7 alone against the same requests inside
  batches of 8 and 32;
* **float64**: every output against a float64 CPU run of the same weights and inputs (decode: every
  greedy token against a teacher forced float64 forward, and the largest logprob error before the
  first token that differs).

What "Truestar default" means, precisely (docs/KERNEL_IR.md, Determinism): `compile_program` is run
to run deterministic in both of its modes (fixed reduction orders, no atomics), but only
`deterministic=True` (or the torch flag, which the default follows) removes split K, so only that
mode is batch invariant. The harness times both. `truestar serve` always compiles its step with
`deterministic=True`.

## Method

* **Ops rows** (`bench_determinism.py ops`): the fair bench workloads of
  `scripts/fairbench/fb_models.py` (MLP 1024, 4096, 4096, 1024 at batch 512; TransformerEncoderLayer
  d512 at batch 32 x 256; resnet18 at batch 32, 224 x 224; causal attention B4 H16 S2048 D64; matmul
  4096^3), each in float32 with TF32 off and in bfloat16, plus a float32 SGD momentum train step for
  the MLP and resnet18. Six tools in one process on one GPU: torch eager (fast), torch eager with
  `torch.use_deterministic_algorithms(True)` and `cudnn.deterministic`, `torch.compile(mode="max-autotune",
  dynamic=False)` without and with those flags (Inductor's deterministic mode follows them: no
  template or reduction autotuning), Truestar default and Truestar `deterministic=True`.
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` is set for the whole process. Timing follows the benchmark rules:
  tools interleaved in a shuffled order every round, about 0.5 s of warm up right before each sample,
  a sample is G calls and one sync (G sized to about 20 ms), median and p10 to p90 of 21 samples, and
  achieved TFLOPS against the L4 datasheet peak (30.3 TFLOPS float32, 121 TFLOPS dense bfloat16, 300
  GB/s) as the roofline sanity check. The train float64 check reads the momentum buffer after the
  first step, which equals the gradient exactly for SGD momentum.
* **Decode** (`bench_determinism.py decode`, `remote-engines`): the `bench` preset of truestar serve
  (Llama style, vocab 8192, width 512, 4 layers, 8 query and 2 KV heads, SwiGLU 1408, seeded random
  weights) written as a Hugging Face Llama directory for the engines, so every stack runs the same
  weights. B requests of 32 prompt tokens and 64 greedy tokens each, B = 1, 8, 32, the whole generate
  call timed, median and p10 to p90 of 20 runs after one warm up run. Prefix and radix caches off.
  vLLM 0.34.0 with and without `VLLM_BATCH_INVARIANT=1` (bfloat16 and float32); SGLang 0.5.23 default
  and with `enable_deterministic_inference=True` on the `triton` and `flashinfer` attention backends
  (FA3, SGLang's default for deterministic mode, needs Hopper; the L4 is Ada). Each engine mode runs in
  its own process (the flags are read at import); Truestar and eager PyTorch decode ran as further
  processes in the same container, so each engine is compared with Truestar on the same physical GPU.
  The two engine containers landed on different L4 hosts (eager float32 decode took 3.3 ms per step
  in one and 4.5 ms in the other, a host CPU difference), so compare within a container only.

## Results: decode, Modal L4, 2026-11-27

ms per generated token (the whole generate call over 64), median with p10 to p90. "rr" run to run
bitwise, "bi" batch invariant (8 of 8 requests bitwise at batches 8 and 32), "f64" greedy tokens equal
to the float64 forward for 8 requests.

Container 1 (vLLM 0.34.0, torch from its pin):

| method | dtype | B 1 | B 8 | B 32 | rr | bi | f64 tokens, logprob error |
|---|---|---|---|---|---|---|---|
| truestar serve (deterministic) | float32 | **1.584** (1.581 to 1.588) | **2.340** (2.334 to 2.354) | 5.117 (5.092 to 5.269) | yes | yes | 8/8, 3.2e-5 |
| vLLM, `VLLM_BATCH_INVARIANT=1` | float32 | 1.959 (1.882 to 2.053) | 2.370 (2.225 to 2.476) | **3.140** (3.058 to 3.329) | yes | yes | 3/8, 3.0e-2 |
| vLLM default | float32 | 2.124 (2.047 to 2.219) | 2.549 (2.466 to 2.603) | 3.400 (3.311 to 3.513) | **no** | **no** | 6/8, 1.5e-2 |
| vLLM, `VLLM_BATCH_INVARIANT=1` | bfloat16 | 2.311 (2.240 to 2.399) | 2.667 (2.575 to 2.768) | 3.592 (3.482 to 3.656) | yes | yes | 0/8, 1.7e-1 |
| vLLM default | bfloat16 | 2.181 (2.097 to 2.241) | 2.546 (2.461 to 2.637) | 3.441 (3.226 to 3.642) | **no** | **no** | 0/8, 1.7e-1 |
| eager PyTorch, no flags | float32 | 3.291 | 3.377 | 3.430 | yes | **no** | 8/8, 2.4e-5 |
| eager PyTorch, deterministic flags | float32 | 3.352 | 3.389 | 3.459 | yes | **no** | 8/8, 2.4e-5 |
| eager PyTorch, no flags | bfloat16 | 3.130 | 3.232 | 3.237 | yes | **no** | 0/8, 2.1e-1 |
| eager PyTorch, deterministic flags | bfloat16 | 3.310 | 3.392 | 3.406 | yes | **no** | 0/8, 2.1e-1 |

Container 2 (SGLang 0.5.23 on its CUDA 13 devel image):

| method | dtype | B 1 | B 8 | B 32 | rr | bi | f64 tokens, logprob error |
|---|---|---|---|---|---|---|---|
| truestar serve (deterministic) | float32 | **1.877** (1.873 to 1.889) | 2.675 (2.673 to 2.681) | 5.417 (5.389 to 5.447) | yes | yes | 8/8, 3.2e-5 |
| SGLang deterministic, triton | bfloat16 | 2.456 (2.433 to 2.528) | **2.539** (2.533 to 2.627) | **2.917** (2.888 to 2.966) | yes | yes | 0/8, 1.2e-1 |
| SGLang deterministic, flashinfer | bfloat16 | 2.512 (2.461 to 2.596) | 2.654 (2.603 to 2.695) | 2.949 (2.927 to 2.993) | yes | yes | 0/8, 1.4e-1 |
| SGLang default | bfloat16 | 2.472 (2.450 to 2.513) | 2.560 (2.549 to 2.567) | 2.894 (2.852 to 2.927) | yes | **no** | 0/8, 1.2e-1 |
| eager PyTorch, no flags | float32 | 4.522 | 4.612 | 4.669 | yes | **no** | 8/8, 2.4e-5 |
| eager PyTorch, deterministic flags | float32 | 4.978 | 5.159 | 5.172 | yes | **no** | 8/8, 2.4e-5 |

Truestar against the fastest batch invariant engine on the same GPU (above 1 means Truestar is faster):

| batch | vs vLLM batch invariant float32 | vs vLLM batch invariant bfloat16 | vs SGLang deterministic bfloat16 (triton) |
|---|---|---|---|
| 1 | **1.24x** | **1.46x** | **1.31x** |
| 8 | 1.01x (tie within spread) | **1.14x** | 0.95x |
| 32 | **0.61x** (Truestar 1.63x slower) | 0.70x | **0.54x** (Truestar 1.86x slower) |

Reading it:

* **Every deterministic mode kept its promise on this model.** vLLM with `VLLM_BATCH_INVARIANT=1`,
  SGLang deterministic on both backends and truestar serve were all run to run bitwise and batch
  invariant (8 of 8 requests bitwise at batches 8 and 32). Without the flags, vLLM was neither (two
  runs of the same batch of 8 differed), SGLang was run to run bitwise but not batch invariant, and
  eager PyTorch with or without `use_deterministic_algorithms` is run to run bitwise but never batch
  invariant (its logprobs moved by up to 1.9e-5 in float32, and greedy tokens changed in bfloat16).
  The torch flags do nothing for batch invariance, which is a kernel selection property.
* **Determinism is nearly free in these engines now.** vLLM's batch invariant mode cost 4 to 6
  percent in bfloat16 and was 7 to 8 percent faster than its default in float32 (it takes another
  execution path; its docs describe one without torch.compile); SGLang's deterministic mode cost 0 to 4 percent. So
  "other frameworks pay speed for determinism" is not true of vLLM 0.34 and SGLang 0.5.23 at this
  scale. The claim that survives is about accuracy and scope, not about the flag's cost.
* **Truestar wins at batch 1, ties or loses slightly at 8, and loses at 32.** At batch 32 its step is
  1.6x to 1.9x slower than the batch invariant engines (the host side of truestar serve's step,
  docs/history/SERVE_LOG.md Speed). That is the next thing to fix if the claim is "fastest".
* **Truestar is the only deterministic decode here that computes float32 at float32 accuracy.**
  truestar serve and eager PyTorch float32 match the float64 forward (8 of 8 greedy sequences, logprob
  error 2.4e-5 to 3.2e-5). vLLM asked for `dtype=float32` gave logprob errors of 1.5e-2 (default) and
  3.0e-2 (batch invariant), about 1000x larger, and greedy tokens that leave the float64 path within
  16 to 47 tokens on 2 (default) and 5 (batch invariant) of 8 requests, at gaps of 1e-4 to 4e-3. The
  cause was not isolated; reduced precision matmuls or attention inside vLLM's float32 path are the
  likely explanation (an assumption, not measured). So vLLM's batch invariance gives the same wrong
  bits every time, while Truestar's gives the same float32 correct bits.
* **bfloat16 against float64 is not a useful signal on this model.** Its linear weights are scaled
  up so greedy text does not repeat; in bfloat16 every stack (eager, vLLM, SGLang) leaves the float64
  path within 0 to 36 tokens at gaps of 2e-4 to 2e-2. The bfloat16 rows are compared on speed and on
  bits only. A Truestar bfloat16 decode does not exist yet (truestar serve is float32), so the
  bfloat16 comparison is Truestar float32 against the engines' bfloat16, which favors the engines.

## Results: ops rows and train steps

**Pending on the L4, Modal exhausted (five rows now measured on the L40S, below).** The ops run (`remote-ops`, every row and all six tools) ran for 41
minutes on an L4 on 2026-11-27 and was stopped from the Modal CLI before it returned, and the Modal
free credit then ran out, so no timed ops row exists yet. The harness now prints each finished row as
a `ROW_JSON` line that `remote-ops` streams home as it happens, so a run stopped midway keeps every
row it finished.

Verification only, no timing claimed: smoke runs on the shared RTX 5070 Ti while writing the harness
(1 or 2 rounds, so the times there mean nothing) checked the bits, which do not depend on load:

| row | tool | run to run | batch invariant (batch 1 and 3 inside batch 4096 or 4) | float64 |
|---|---|---|---|---|
| matmul 4096^3 float32 | torch eager, torch eager det, compile max-autotune, compile max-autotune det, truestar default | yes | **no** | 1.9e-6 |
| matmul 4096^3 float32 | truestar det | yes | **yes** | 5.7e-7 |
| causal attention float32 | torch eager, torch eager det, truestar det | yes | yes (the batch rows are independent problems) | 3.7e-7 to 3.8e-7 |
| MLP SGD momentum train step | torch eager, torch eager det, truestar default, truestar det | yes (every param and momentum buffer, 3 restarts) | not applicable | gradient 2.7e-6 for every tool, loss 2.9e-8 |

The matmul row is the whole point in miniature: PyTorch's deterministic flags, Inductor's
deterministic mode, and Truestar's default all leave the row dependent on the batch; only Truestar's
`deterministic=True` makes it batch invariant.

## Results: L40S, 2026-12-16 (row 05-25, dev record)

The ranking GPU, clocks locked at 1500 MHz, torch 2.15.0+cu132, Triton 3.9.0, commit d8ce4bbb6, run by
`scripts/bench_determinism.py ops` and `decode` on the box itself (not through Modal). Raw:
[data/owed07/determinism_ops_l40s.json](data/owed07/determinism_ops_l40s.json),
[data/owed07/determinism_decode_l40s.json](data/owed07/determinism_decode_l40s.json).

Ops rows, 21 rounds, tools interleaved. The run hit its 100 minute cap during the max-autotune
compiles of the resnet18 bfloat16 row, so that row and the two train steps are missing. All five
finished rows are shown, the losses included.

| row | tool | median ms (p10 to p90) | run to run | batch invariant | float64 max rel |
|---|---|---|---|---|---|
| MLP fp32, batch 512 | torch eager | 1.018 (0.962 to 1.049) | yes | **no** | 1.1e-06 |
| | torch eager det | 1.011 (0.967 to 1.052) | yes | **no** | 1.1e-06 |
| | compile max-autotune | 1.074 (1.018 to 1.114) | yes | **no** | 9.8e-07 |
| | compile max-autotune det | 1.067 (1.024 to 1.114) | yes | **no** | 9.8e-07 |
| | truestar default | 0.898 (0.897 to 0.898) | yes | yes | 3.3e-06 |
| | truestar det | 1.176 (1.175 to 1.177) | yes | yes | 9.5e-07 |
| MLP bf16, batch 512 | torch eager | 0.182 (0.182 to 0.182) | yes | **no** | 5.0e-03 |
| | torch eager det | 0.182 (0.182 to 0.183) | yes | **no** | 5.0e-03 |
| | compile max-autotune | 0.183 (0.182 to 0.183) | yes | **no** | 5.2e-03 |
| | compile max-autotune det | 0.194 (0.194 to 0.195) | yes | **no** | 5.0e-03 |
| | truestar default | 0.177 (0.177 to 0.177) | yes | yes | 3.7e-03 |
| | truestar det | 0.191 (0.191 to 0.191) | yes | yes | 3.7e-03 |
| TransformerEncoderLayer fp32, batch 32 | torch eager | 2.632 (2.628 to 2.633) | yes | **no** | 3.3e-07 |
| | torch eager det | 2.668 (2.666 to 2.671) | yes | **no** | 3.3e-07 |
| | compile max-autotune | 2.686 (2.683 to 2.688) | yes | **no** | 3.3e-07 |
| | compile max-autotune det | 2.720 (2.716 to 2.722) | yes | **no** | 3.3e-07 |
| | truestar default | 2.006 (1.964 to 2.079) | yes | yes | 3.3e-07 |
| | truestar det | 2.074 (2.074 to 2.077) | yes | yes | 2.1e-07 |
| TransformerEncoderLayer bf16, batch 32 | torch eager | 0.457 (0.456 to 0.460) | yes | **no** | 8.9e-03 |
| | torch eager det | 0.490 (0.488 to 0.492) | yes | **no** | 8.9e-03 |
| | compile max-autotune | 0.453 (0.452 to 0.456) | yes | **no** | 8.9e-03 |
| | compile max-autotune det | 0.476 (0.473 to 0.479) | yes | **no** | 8.9e-03 |
| | truestar default | 0.423 (0.415 to 0.432) | yes | yes | 7.4e-03 |
| | truestar det | 0.420 (0.419 to 0.422) | yes | yes | 7.4e-03 |
| resnet18 fp32, batch 32 | torch eager | 6.643 (6.639 to 6.650) | yes | **no** | 3.3e-07 |
| | torch eager det | 7.276 (7.264 to 7.285) | yes | **no** | 3.7e-07 |
| | compile max-autotune | 5.571 (5.565 to 5.578) | yes | **no** | 3.9e-07 |
| | compile max-autotune det | 6.100 (6.096 to 6.105) | yes | **no** | 4.4e-07 |
| | truestar default | 4.981 (4.973 to 4.988) | yes | yes | 8.3e-07 |
| | truestar det | 4.973 (4.969 to 4.982) | yes | yes | 8.3e-07 |

Every tool was run to run bitwise on this GPU; only the two Truestar modes were batch invariant (the
first rows at batch 1 and 3 equal to the same rows inside the full batch). Truestar det against the
best batch dependent tool: MLP fp32 0.86x (a loss: 1.176 ms against 1.011 ms), MLP bf16 0.95x, TEL fp32
1.27x, TEL bf16 1.08x, resnet18 fp32 1.12x.

Decode (the model of the Modal L4 section, prompt 32, 64 new tokens, 20 reps; vLLM and SGLang not run
on this box):

| method | dtype | batch | ms per token step median (p10 to p90) | tokens/s | run to run | batch invariant | float64 tokens equal |
|---|---|---|---|---|---|---|---|
| truestar | float32 | 1 | 1.915 (1.913 to 1.917) | 522 | yes | yes | 8/8 |
| truestar | float32 | 8 | 1.997 (1.993 to 2.000) | 4005 | yes | yes | 8/8 |
| truestar | float32 | 32 | 2.336 (2.335 to 2.338) | 13697 | yes | yes | 8/8 |
| eager:float32 | float32 | 1 | 3.098 (3.087 to 3.105) | 323 | yes | NO | 8/8 |
| eager:float32 | float32 | 8 | 3.196 (3.180 to 3.236) | 2503 | yes | NO | 8/8 |
| eager:float32 | float32 | 32 | 3.244 (3.224 to 3.270) | 9864 | yes | NO | 8/8 |
| eager-det:float32 | float32 | 1 | 3.270 (3.266 to 3.278) | 306 | yes | NO | 8/8 |
| eager-det:float32 | float32 | 8 | 3.369 (3.361 to 3.381) | 2375 | yes | NO | 8/8 |
| eager-det:float32 | float32 | 32 | 3.419 (3.413 to 3.425) | 9360 | yes | NO | 8/8 |

## Rerun

```
PYTHONPATH=src python scripts/bench_determinism.py remote-ops --skip-ops   # decode only, same image
PYTHONPATH=src python scripts/bench_determinism.py remote-ops --decode ""  # ops rows (about 45 min on an L4)
PYTHONPATH=src python scripts/bench_determinism.py remote-engines --engines vllm,sglang --local
```

`remote-engines` reuses the vLLM and SGLang images of `scripts/modal_serving.py` (same pins). The
decode engine runs took 505 s (vLLM, four modes plus local methods) and 1177 s (SGLang, three modes
plus local methods) of L4 time. Not measured yet: SGLang in float32, the ops rows, and a Truestar
bfloat16 decode (none exists).
