# Cross chip fingerprint

`truestar fingerprint` hashes, bit for bit, what the compiled executor, eager PyTorch and
`torch.compile` give for four models on this GPU. `truestar fingerprint compare A B` says which
settings and versions differ between two such files and which results are bitwise equal. This page
states what has been measured on three GPUs, under exactly which conditions, and what has not.

## What could be claimed on the development code of 2026-11-24 (before 0.1.0)

> These rows were measured on development code of 2026-11-24 that became 0.1.0 (development commits a73d121 and 9a9ad96, which are not in the public history); 0.3's float32 attention differs on the T4, so the end pass fingerprint rerun decides the 0.3 whole model rows.
>
> On an NVIDIA RTX 5070 Ti (Blackwell, compute capability 12.0, 70 SMs, Windows, driver 610.47,
> CUDA 12.8) and a Tesla T4 (Turing, compute capability 7.5, 40 SMs, Linux, driver 580.178.04,
> CUDA 13.0), both with PyTorch 2.11.0 and Triton 3.7.1, Truestar's compiled float32 outputs with
> `deterministic=True` and TF32 off were bitwise identical across the two GPUs for an MLP, a
> TransformerEncoderLayer and a two layer Llama style decode step, at batch sizes 1, 7, 64 and 256
> (12 of 12 rows), and identical run to run on each GPU. At batch 256 the transformer's feed
> forward contraction was autotuned (contractions are config independent without split K);
> attention and reductions keep a shape only default config in deterministic mode. Eager PyTorch
> and `torch.compile` differed between the two GPUs in every one of those 12 rows.
>
> The same claim does not hold for: float16, bfloat16 and TF32 (the two architectures compute them
> with different instructions, and the T4 has no TF32); resnet18 (its convolutions are cuDNN calls
> inside the compiled program); a different Triton version (Triton 3.6.0 on the same T4 changed the
> transformer and decode step bits); AMD, Apple and Intel GPUs in this mode (the cross vendor mode is
> docs/CROSS_VENDOR.md). Ampere (A10G), Ada (L4, L40S) and Hopper (H100) ran later for the float32
> MLP and transformer rows (Not run, below). Truestar does not claim bitwise equality with PyTorch or with float64; its compiled
> results are checked against float64 within a stated bound.

**The rows above predate CODEGEN 22 (2026-12-01).** Since CODEGEN 22 every float32 exp of a kernel
expression is `_ts_exp` (x log2 e from a two part constant, one IEEE fma and one add around the same
`ex2.approx` that `tl.exp` used), so the bits of float32 kernel expressions with exp
(row softmax, exp divided or scaled) changed once; the fused attention kernels did not change with
CODEGEN 22. The fingerprint files above are of the old code. One T4 and PC fingerprint rerun in the end pass (a hash run, no timing) replaces them.
Until then the cross NVIDIA claim for default mode exp kernels rests on the pin below.

**Pin:** `tests/test_xnvidia_default.py` checks committed output hashes
(`docs/cross_chip/xnvidia_default.json`) of six deterministic float32 kernels on any NVIDIA GPU:
x sigmoid(x), a row softmax, exp(4x), exp(x) / (y y + 1), float32 attention and a float32 linear,
inputs from the portable draw. Measured 2026-12-01 with Triton 3.7.1 on the RTX 5070 Ti (sm_120) and a Tesla
T4 (sm_75, Kaggle, torch 2.11.0+cu130): the five cases that build on both (x sigmoid(x), softmax, exp(4x),
exp(x) / (y y + 1), the linear) gave the same hashes on both GPUs and the same bits run to run. The cross
GPU exp evidence is the three of them that run `_ts_exp`: the softmax, exp(4x) and exp(x) / (y y + 1)
(x sigmoid(x) runs tl.sigmoid and the linear no exp): `_ts_exp`'s fma and add kept their default mode bits
equal across the two architectures. Float32 attention did not build on
the T4 with the untuned default config (120 KiB of shared memory against sm_75's 64 KiB; Triton's
OutOfResources escaped the build). Since 0.3 that error is never raw: a default or
pinned config over the GPU's shared memory takes the largest smaller config with the same bits
(`triton_backend.same_bits_shrinks`: fewer pipeline stages, and for attention fewer query rows per
program while BM stays at least 16 x num_warps, the key block and warps unchanged; below that the warps
split the key axis and the row sums take another tree: 215882 elements differed at BM 32
for float32 d64), else TS700 names the need and the device limit. `tests/test_shared_fit.py` compares
every candidate's output bits with the default config's on the GPU it runs on. On the T4 (Kaggle, CODEGEN 24, commit d27fa943) the attention row then ran the fitted config BM 64 with 3
stages and gave other bits than sm_120 (468cd075 against eb60507a), although that config gives the default
config's bits on sm_120: float32 attention (three float16 tensor core products) is measured NOT equal between
sm_75 and sm_120, and the cross NVIDIA statement covers the five other cases only (the cause, likely the
tensor core instruction shape of sm_75, is not isolated). The attention backward on sm_75 only (owner call 12-01) takes its own
smaller tile table (compiler/attention_bwd.py TILES_SM75), in every dtype, because the shared tables need
66 to 115 KiB of shared memory there against the T4's 64 KiB: the T4's backward bits therefore differ from
other GPUs' (as its float32 forward already does), are fixed by shapes and dtype, and are checked by the
first call. Only the sm_75 rule selects it (the tensors' own device, and in the torch free runtime the
planned target's compute capability): sm_80 and newer never take that table, and a newer GPU whose own
table is over its shared memory at one stage keeps its tiles and is refused with TS700. The sm_75 forward
blocks (at most 64 x 32, 4 warps, 1 stage) are planned the same way by the torch path and the torch free
runtime. The forward tiles ran on Ampere and Ada on 2026-12-09 (next section); the backward tiles have not
been rerun on Ampere, Ada or Hopper.

On an A10G (sm_86), an L4 and an L40S (sm_89), commit 76189fc8 (CODEGEN 27), the pin's five other cases gave
the committed hashes, and float32 attention gave 42991d2af5e9d615 on all three, not the pin's eb60507a (sm_120).
That is a GPU difference, not a code change: the A10G at commit 5f85cf14 (CODEGEN 24, the BM 128 config, the
commit at which the RTX 5070 Ti nightly passed this pin) gave the same 42991d2a. Float32 attention therefore
has three measured values across NVIDIA architectures (sm_75, sm_86 and sm_89, sm_120) and is claimed equal
within sm_86 and sm_89 only. The pin records it as `other_bits_on_cc` for 8.6 and 8.9, so those GPUs are held
to their own hash (a planted wrong hash for 8.6 fails the test on the A10G); the sm_120 hash is unchanged.

"The same answer on every chip" is the goal, not the claim (the README no longer uses it as
the tagline). This table is the claim. Across vendors (an RTX
5060 and a Radeon 780M), the cross vendor mode gives the same bits for all 19 kernel cases, half
precision and attention included: docs/CROSS_VENDOR.md.

## Same vendor records at one commit: A10G, L4, L40S

`truestar fingerprint --fresh-cache` (every case, dtype, batch and arm) ran on 2026-12-09 on three AWS
instances in us-west-2, all at commit 76189fc8 with a clean tree, each from an empty kernel, Triton and
Inductor cache, twice in two processes with two empty caches:

| GPU | architecture | SMs | driver | CUDA | torch | Triton | cuDNN | file |
|---|---|---|---|---|---|---|---|---|
| A10G (g5.xlarge) | Ampere, cc 8.6 | 80 | 620.70.06 | 12.8 | 2.11.0+cu128 | 3.7.1 | 9.28 | [fp05_a10g.json](cross_chip/fp05_a10g.json) |
| L4 (g6.xlarge) | Ada, cc 8.9 | 58 | 620.70.06 | 12.8 | 2.11.0+cu128 | 3.7.1 | 9.28 | [fp05_l4.json](cross_chip/fp05_l4.json) |
| L40S (g6e.xlarge) | Ada, cc 8.9 | 142 | 620.70.06 | 12.8 | 2.11.0+cu128 | 3.7.1 | 9.28 | [fp05_l40s.json](cross_chip/fp05_l40s.json) |

All three: Ubuntu 24.04 (Linux 7.0 aws kernel), Python 3.12.3, numpy 2.5.4, the same AMI, the default
settings of the command (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, tuning mode auto). The weights and inputs
matched the pinned hashes (`golden_match`) on all three.

Rows of 4 (batch 1, 7, 64, 256) whose output hashes are equal on all three GPUs. The `truestar_det` column
is the claim; the other columns are recorded and carry none. `tests/test_cross_chip_records.py` recomputes
every cell from the three files.

| case | dtype | truestar_det | truestar_default | eager | inductor |
|---|---|---|---|---|---|
| mlp | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| mlp | tf32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| mlp | float16 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| mlp | bfloat16 | **4 of 4** | 4 of 4 | 1 of 4 | 1 of 4 |
| transformer | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| transformer | tf32 | **4 of 4** | 4 of 4 | 2 of 4 | 2 of 4 |
| transformer | float16 | **4 of 4** | 4 of 4 | 3 of 4 | 3 of 4 |
| transformer | bfloat16 | **4 of 4** | 4 of 4 | 3 of 4 | 3 of 4 |
| llama_step | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| llama_step | tf32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| llama_step | float16 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| llama_step | bfloat16 | **4 of 4** | 4 of 4 | 1 of 4 | 1 of 4 |
| resnet18 | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | tf32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | float16 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | bfloat16 | **4 of 4** | 4 of 4 | 2 of 4 | 0 of 4 |

What this shows, and what it does not:

* Every Truestar row (67 deterministic rows, the three legacy cases included, and 64 default mode rows) gave
  the same bits on the A10G, the L4 and the L40S, in all four dtypes. The transformer rows include float32 attention, which gives
  other bits on sm_120 and sm_75 (the pin above): these rows are claimed within sm_86 and sm_89, not against
  the RTX 5070 Ti or the T4.
* resnet18 is now Truestar kernels end to end (39 kernels, no library op in the compile report), so its rows
  carry the claim here, unlike the cuDNN rows of 2026-11-24.
* The launch configs differ between the GPUs (12 of the 16 deterministic case and dtype groups record other
  configs on the L4 or the L40S than on the A10G); the bits do not, as the deterministic mode promises.
* Largest error against float64 in deterministic mode (worst batch, the same on all three): float32
  1.0e-6 (llama_step), tf32 2.0e-3, float16 1.6e-3, bfloat16 3.0e-2.
* Run to run: every Truestar and eager row equal in process and between the two processes on each GPU.
  `torch.compile` was not: llama_step float32 differed between the two processes at batch 1 on the A10G and at
  batch 7, 64 and 256 on the L4.
* Not compared: these files against the RTX 5070 Ti and T4 fingerprints above (other code, every row
  differs for that reason), and the 0.4 code on the RTX 5070 Ti, the T4, Hopper or Blackwell datacenter
  GPUs. `tests/test_xvendor.py`, `tests/test_half_k_chunks.py` and `tests/test_fingerprint.py` passed on all
  three (80 passed, 80 skipped each: ROCm, Metal and the cross machine test); `tests/test_shared_fit.py`
  passed (11 of 11).

## Same vendor records at one commit on torch 2.15: A10G, L4, L40S, H100

`truestar fingerprint --fresh-cache` ran on 2026-12-10 at commit 45388195 (clean tree) on four AWS instances,
each from an empty kernel, Triton and Inductor cache; the L4, the A10G and the H100 ran it a second time in a
new process with a second empty cache and every row was equal to the first run:

| GPU | architecture | SMs | driver | CUDA | torch | Triton | cuDNN | file |
|---|---|---|---|---|---|---|---|---|
| A10G (g5.2xlarge) | Ampere, cc 8.6 | 80 | 620.70.06 | 13.2 | 2.15.0+cu132 | 3.9.0 | 9.26 | [fp06_a10g.json](cross_chip/fp06_a10g.json) |
| L4 (g6.xlarge) | Ada, cc 8.9 | 58 | 620.70.06 | 13.2 | 2.15.0+cu132 | 3.9.0 | 9.26 | [fp06_l4.json](cross_chip/fp06_l4.json) |
| L40S (g6e.2xlarge) | Ada, cc 8.9 | 142 | 620.70.06 | 13.2 | 2.15.0+cu132 | 3.9.0 | 9.26 | [fp06_l40s.json](cross_chip/fp06_l40s.json) |
| H100 (p5.4xlarge) | Hopper, cc 9.0 | 132 | 620.70.06 | 13.2 | 2.15.0+cu132 | 3.9.0 | 9.26 | [fp06_h100.json](cross_chip/fp06_h100.json) |

Rows of 4 (batch 1, 7, 64, 256) whose output hashes are equal on the A10G, the L4 and the L40S. The
`truestar_det` column is the claim; `tests/test_cross_chip_records.py` recomputes every cell from the files.

| case | dtype | truestar_det | truestar_default | eager | inductor |
|---|---|---|---|---|---|
| mlp | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| mlp | tf32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| mlp | float16 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| mlp | bfloat16 | **4 of 4** | 4 of 4 | 1 of 4 | 1 of 4 |
| transformer | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| transformer | tf32 | **4 of 4** | 4 of 4 | 2 of 4 | 2 of 4 |
| transformer | float16 | **4 of 4** | 4 of 4 | 3 of 4 | 3 of 4 |
| transformer | bfloat16 | **4 of 4** | 4 of 4 | 3 of 4 | 3 of 4 |
| llama_step | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| llama_step | tf32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| llama_step | float16 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| llama_step | bfloat16 | **4 of 4** | 4 of 4 | 1 of 4 | 1 of 4 |
| resnet18 | float32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | tf32 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | float16 | **4 of 4** | 4 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | bfloat16 | **4 of 4** | 4 of 4 | 2 of 4 | 0 of 4 |

* Every Truestar row (67 deterministic, the three legacy cases included, and 64 default mode rows) gave the
  same bits on sm_86 and sm_89 on this toolchain too, as on torch 2.11 and Triton 3.7.1 (the section above).
* The H100 is another architecture: its deterministic rows are not claimed equal to these three (12 of 67
  are). Across architectures the claim is the same bits mode, which gave the sm_120 bits on the H100 (the
  H100 section below).
* Run to run: every row of every arm equal in process on all four GPUs, and between the two processes where
  the second ran.

## H100 at one commit (2026-12-10)

One H100 80GB HBM3 (sm_90, AWS p5.4xlarge in eu-west-2, driver 620.70.06, CUDA 13.2, torch 2.15.0+cu132,
Triton 3.9.0) ran at commit 45388195, where every Truestar Triton dot on sm_90 takes mma.sync, as on the
older GPUs (src/truestar/hopper_mma.py, tests/test_hopper_mma.py passed there).

* Same bits mode (`scripts/xvendor_bits.py run` and `run-causal32`): all 19 cases and the 3 causal float32
  attention cases gave the RTX 5060's (sm_120) hashes, run to run equal:
  [xvendor_h100_06.json](cross_chip/xvendor_h100_06.json),
  [xvendor_causal32_h100_06.json](cross_chip/xvendor_causal32_h100_06.json).
  `tests/test_cross_chip_records.py` checks them case by case against the sm_120 files.
* Default mode (`tests/test_xnvidia_default.py`): five cases equal the pin; float32 attention gives a hash
  of its own on sm_90 (c3beba268dfd409b), as sm_86 and sm_89 do, pinned as `other_bits_on_cc` 9.0 in the
  Triton 3.9.0 record.
* `truestar fingerprint --fresh-cache`, twice in two processes with empty caches: every row run to run
  equal. Its deterministic rows are not claimed equal to the A10G, L4 or L40S: across architectures only
  the same bits mode is.

## The three GPUs

| GPU | architecture | SMs | driver | CUDA | torch | Triton | cuDNN | OS | files |
|---|---|---|---|---|---|---|---|---|---|
| RTX 5070 Ti (desktop) | Blackwell, cc 12.0 | 70 | 610.47 | 12.8 | 2.11.0+cu128 | 3.7.1 (triton-windows) | 9.19 | Windows 11 | [fp2_rtx5070ti.json](cross_chip/fp2_rtx5070ti.json) |
| RTX 5060 Laptop | Blackwell, cc 12.0 | 26 | not recorded | 12.8 | 2.11.0+cu128 | 3.7.1 | 9.19 | Windows 11 | [fp_laptop_5060.json](cross_chip/fp_laptop_5060.json) (first script, legacy cases only) |
| Tesla T4 (Kaggle, private kernel) | Turing, cc 7.5 | 40 | 580.178.04 | 13.0 | 2.11.0+cu130 | 3.6.0 (image default) and 3.7.1 (installed for the run) | 9.27 | Linux | [fp2_t4_triton360.json](cross_chip/fp2_t4_triton360.json), [fp2_t4_triton371.json](cross_chip/fp2_t4_triton371.json) |

The desktop and T4 files come from commit a73d121 (the T4 ran the same source, embedded in the
kernel, commit passed in as `TRUESTAR_GIT_COMMIT`). Both started with an empty kernel and tuning
cache (`--fresh-cache`). The laptop was not available again: it is compared only through the three
legacy cases of the first script (below).

## Results: deterministic mode (`truestar_det`), RTX 5070 Ti against T4

Rows equal out of 4 (batch 1, 7, 64, 256). The other columns are recorded for comparison and carry
no claim.

| case | dtype | det, T4 with Triton 3.7.1 | det, T4 with Triton 3.6.0 | det, T4 3.6.0 against T4 3.7.1 | compiled default mode | eager | torch.compile |
|---|---|---|---|---|---|---|---|
| mlp | float32 | **4 of 4** | 4 of 4 | 4 of 4 | 4 of 4 | 0 of 4 | 0 of 4 |
| mlp | tf32 | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| mlp | float16 | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| mlp | bfloat16 | 1 of 4 | 1 of 4 | 4 of 4 | 1 of 4 | 0 of 4 | 0 of 4 |
| transformer | float32 | **4 of 4** | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 |
| transformer | tf32 | 0 of 4 | 0 of 4 | 0 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| transformer | float16 | 0 of 4 | 0 of 4 | 1 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| transformer | bfloat16 | 0 of 4 | 0 of 4 | 2 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| llama_step | float32 | **4 of 4** | 1 of 4 | 1 of 4 | 4 of 4 | 0 of 4 | 0 of 4 |
| llama_step | tf32 | 0 of 4 | 0 of 4 | 1 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| llama_step | float16 | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| llama_step | bfloat16 | 1 of 4 | 1 of 4 | 4 of 4 | 1 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | float32 | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | tf32 | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | float16 | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| resnet18 | bfloat16 | 0 of 4 | 0 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |

float32 deterministic output hashes (first 8 hex digits of the first output, batch 1, 7, 64, 256):

| case | RTX 5070 Ti | T4, Triton 3.7.1 | T4, Triton 3.6.0 |
|---|---|---|---|
| mlp | e0410306 540f247b e7490981 9b43470f | e0410306 540f247b e7490981 9b43470f | e0410306 540f247b e7490981 9b43470f |
| transformer | fe0354ed 65d1c54d 1b5dc59c b17c8f0e | fe0354ed 65d1c54d 1b5dc59c b17c8f0e | 84ecddc4 6cf16010 8d46ae7a 0fa8edb5 |
| llama_step | 704b824b 7507ce50 53b3677e 280aae12 | 704b824b 7507ce50 53b3677e 280aae12 | 704b824b 4373ecc7 cf53819d 4b29f03e |
| resnet18 | f9718816 1bc3fec4 aa7df107 a2502830 | 8dcda438 26b7d6f9 cb4a7a36 4c7f29a8 | 8dcda438 26b7d6f9 cb4a7a36 4c7f29a8 |

Largest error against float64 (max abs error over max abs reference, worst batch, deterministic
mode, identical on both GPUs where the bits are identical): float32 1.4e-6 (mlp), 3.1e-7
(transformer), 1.0e-6 (llama_step), 1.0e-6 and 1.4e-6 (resnet18 on the 5070 Ti and the T4).

Run to run: every row of every arm gave the same bits on two calls, on both GPUs; a second process
on the T4 (`fp_t4_again`, float32 deterministic, mlp, transformer, llama_step) gave the same 12
hashes as the first.

## Why the other rows differ

Measured, with the cause where it was isolated, and labelled where it is inferred.

| rows | what differs | cause |
|---|---|---|
| float32 transformer and llama_step, T4 Triton 3.6.0 against 3.7.1 | same GPU, same source, only Triton changed | Triton's code generation for the attention and reduction kernels changed between 3.6.0 and 3.7.1 (measured: switching Triton alone changes the bits; the MLP, whose kernels are contractions and pointwise tiles, did not change) |
| resnet18, every dtype | the 5070 Ti against the T4 | its convolutions and pooling are library calls (`conv2d`, `max_pool2d`, `adaptive_avg_pool2d` in the compile report), so cuDNN chooses the algorithm per GPU; not a Truestar kernel. Inferred from the report, not isolated per op |
| tf32, every case | the T4 computes these in IEEE float32 | the T4 has no TF32 hardware: on the T4 every tf32 hash equals the float32 hash and the error is float32 sized (1.4e-6, not 2e-3). The compile report still says `fp32_precision: tf32` there; see "Found" below |
| float16, bfloat16 | same Triton, other architecture | inferred: the half precision dot products run on tensor core instructions of another shape on Turing (and Turing has no bfloat16 tensor core instruction), which accumulate in another order. Not isolated per kernel. bfloat16 at batch 1 is equal on mlp and llama_step |
| eager, torch.compile | every row | cuBLAS, cuDNN and Inductor choose kernels per GPU and per batch (row 0 also changes with the batch size in eager float32 on both GPUs) |
| legacy cases on the T4 | not comparable | the first script drew weights and inputs with PyTorch's CPU generator, whose bits on the Kaggle Linux CPU differ from the Windows desktop (below) |

## Found on the way

* **PyTorch's seeded CPU draws are not portable.** The first T4 run (commit 335fc92) used
  `torch.manual_seed` with the default initializers and `torch.randn` with a seeded CPU generator:
  every case's weights and inputs had other bits on the Kaggle host than on the desktop (TS744 on all
  7 cases), so nothing could be compared. The cases now draw with a splitmix64 counter hash and exact
  float arithmetic (`models.portable_uniform`), and `models.GOLDEN` pins the weights and inputs hashes;
  both GPUs matched them (`golden_match` true for the 4 cases on both). A machine whose bits differ gets
  TS750 instead of a silent comparison of different inputs.
* **Deterministic mode tuned attention by timing.** Before commit 3e48656 the attention of the
  TransformerEncoderLayer at batch 256 was tuned from BN 32 to BN 64 in deterministic mode; that
  changed its bits and made row 0 differ between batch 64 and 256. Configs whose bits depend on them
  are now pinned in deterministic mode (docs/KERNEL_IR.md 6b).
* **Asking for TF32 on a GPU without it.** On the T4, `allow_tf32=True` and PyTorch's TF32 flags give
  IEEE float32 results (equal bits), while the compile report says `tf32`. Not fixed in this change.

## The 5060 Laptop (first script)

The first cross chip script ran three cases at batch 4 in float32 on the 5070 Ti and the 5060
Laptop. The fingerprint keeps them as `legacy_mlp`, `legacy_transformer` and `legacy_resnet18`, built
exactly as before, and `compare` reads the old files. On current code the 5070 Ti still gives the same
hashes as the first run for all three cases (deterministic and eager), and those equal the laptop's
except eager on the transformer layer, as in the first run. So the laptop agrees with the desktop for
these three legacy cases (consumer Blackwell, Windows, same software), and the new cases have not been
run on it.

## Run it

```
truestar fingerprint --json-out mine.json --fresh-cache
truestar fingerprint compare theirs.json mine.json
```

Compare two fingerprints of the same Truestar version from two GPUs. The files in docs/cross_chip are
of that development code: a 0.3 fingerprint differs from them in every row (other code, not another GPU), and
`compare` then reports the claim as not tested.

Filters: `--cases mlp,transformer,resnet18,llama_step` (plus the three `legacy_*`), `--dtypes
float32,tf32,float16,bfloat16`, `--batches 1,7,64,256`, `--arms
truestar_det,truestar_default,eager,inductor`. `--data-dir` keeps the weights and inputs files
(written once, checked against their manifest on every load, TS740 when changed). `--format agent`
gives one JSON document. The full matrix took 78 s on an idle 5070 Ti and 882 s to 979 s on the T4.

The JSON records the git commit and dirty flag, Truestar, torch, Triton, CUDA runtime, driver, cuDNN,
numpy, Python and platform, since 0.4 the installed Triton build (`triton_build`, for example
`triton-windows 3.7.1.post27`: `triton` alone says `3.7.1` for every post release), HIP, JAX, jaxlib
and JAX plugins, GPU name, compute capability, SM count and memory, the tuning mode and
budget, `CUBLAS_WORKSPACE_CONFIG`, per arm the deterministic algorithm, cuDNN and TF32 switches, and
for Truestar arms every launch config with its source (`default`, `tuned`, `cache`, `reused`,
`pinned`), the library ops and the compile time. Per row: sha256 of every output, of a second call,
of row 0, and the error against float64.

`compare` exits 1 when a deterministic float32 row (TF32 off) differs between two files of the
same Truestar version and commit (TS743), the claim this page states, and when such a claimed row or
arm failed on either machine (TS742 on a claimed row: its bits were never compared, so the claim is
not shown; before 0.4 that exited 0); every other difference is listed
with its key: environment (TS747; when a claimed row differs and both files record other Triton,
HIP, torch, CUDA or JAX builds, the TS743 message names them, since the claim is stated for one
toolchain), settings (TS745), rows without a claim (TS746: other arms,
deterministic float16, bfloat16 and TF32, files of different Truestar code), rows in one file
only (TS748), different inputs (TS744). Python: `truestar.fingerprint.run(...)`,
`truestar.fingerprint.compare_files(a, b)`.

## What is checked where

* On one machine (tests/test_fingerprint.py): run to run stability in process and from the command
  line in a fresh process, batch invariance of deterministic MLP rows, pinned configs, the data hashes
  against `GOLDEN`, every `compare` code and exit status.
* Only across machines: bitwise equality of deterministic rows across GPUs, drivers and Triton
  versions. `test_deterministic_rows_match_another_gpu` runs it when `TRUESTAR_FP_OTHER` names a
  fingerprint from another GPU; the table above is that comparison run by hand on the files in
  docs/cross_chip, and `test_committed_results_say_what_cross_chip_md_says` checks that the files still say what this page says.

## Not run

Run later (2026-11-24, development commit 9a9ad96, not in the public history; research run `xchip`, raw files in [results/fingerprint_2026_11_24](../results/fingerprint_2026_11_24/README.md)): A10 (sm_86), L4 and L40S (sm_89) and
H100 (sm_90) against the RTX 5060 Laptop, PyTorch 2.11.0 and Triton 3.7.1: every float32 MLP and
transformer row bitwise equal on all five; float16, bfloat16 and TF32 rows split sm_86 and sm_89
from sm_90 and sm_120 (docs/PORTABLE_TC.md explains and closes it). The A10G, L4 and L40S ran again at commit
76189fc8 on 2026-12-09 ("Same vendor records at one commit", above). Across vendors: docs/CROSS_VENDOR.md.

Still not run: A100 (sm_80) and datacenter Blackwell (sm_100) hardware, AMD datacenter GPUs, Apple
MPS, Intel XPU, CPU rows, other drivers on the same GPU, Triton other than 3.6.0 and 3.7.1, PyTorch
other than 2.11.0, models with control flow, training steps.
