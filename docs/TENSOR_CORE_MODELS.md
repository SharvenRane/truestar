# Tensor core models: other GPUs' matrix units as simulated devices

Written 2026-11-24.

Truestar owns one GPU (an RTX 5070 Ti, sm_120). A matmul on a V100, A100, H100 or B200 does not
round like a matmul on that card: the matrix units sum a group of products at once, align them to
the largest exponent with a fixed number of bits, truncate what falls off, and truncate the
result. This page describes a bit accurate software model of that inner product, one profile per
generation, and how the sm_120 profile was checked against the real card: **32,665,225 random dot
products, every one bitwise equal**, across fp16, bf16, tf32, E4M3 and E5M2 inputs, Triton
`tl.dot`, cuBLAS and `torch._scaled_mm`. A second generation, an NVIDIA L4 (Ada, sm_89) rented
for two short cloud runs, confirmed the paper's Ada parameters for fp16, bf16 and tf32 bit for bit
and contradicted its Ada fp8 model (section 4.5).

Code: `src/truestar/devsim/tensorcore.py` (the model), the `sim:*` tensor core profiles in
`src/truestar/devsim/profiles.py`, measurement in `scripts/tc_probe_sm120.py` and
`scripts/tc_validate_sm120.sh`, raw results in `docs/data/tensor_core_sm120.jsonl`, tests in
`tests/test_tensorcore_model.py`.

Sources: Khattak and Mikaitis, "Accurate Models of NVIDIA Tensor Cores", arXiv 2512.07004 (v4,
read 2026-11-24), and Fasi, Higham, Mikaitis and Pranesh, "Numerical behavior of NVIDIA tensor
cores", PeerJ Computer Science 7:e330 (2021). The model is written from their published
description; none of their code was used.

## 1. Use

```
truestar check model.py --backends cpu,sim:h100-fp8,sim:sm120-fp8
truestar backends --sims          # every profile, every rule with source and status
```

From Python:

```python
import numpy as np
import torch
from truestar.devsim import simulate
from truestar.devsim.tensorcore import unit_for, unit_matmul

model, x = torch.nn.Linear(64, 32).to(torch.bfloat16), torch.randn(8, 64, dtype=torch.bfloat16)
with simulate("sim:h100-bf16"):
    y = model(x)                    # mm, addmm, bmm, baddbmm, mv, dot go through the H100 unit

a, b = np.random.randint(-8, 9, (16, 32)) / 4.0, np.random.randint(-8, 9, (32, 8)) / 4.0   # values e4m3 holds
c = np.zeros((16, 8))
d = unit_matmul(a, b, c, unit_for("h100", "e4m3"), "e4m3")   # D = A B + C, float64 numpy
```

`unit_matmul` takes numpy arrays whose values are already representable in the input format
(and `c` in the accumulator format), with any leading batch shape, and returns float64 values that
are exactly the unit's fp32 (or fp16) results. 256 x 256 x 256 in fp16 takes about 0.3 s on a CPU.

A tensor core profile changes only the matmul ops listed above. Their float inputs are rounded to
the profile's input format (fp8 profiles first scale each operand by a power of two so its largest
magnitude fits the format, then undo the scale exactly on the output), the product runs through
the unit model, the result is the fp32 accumulator. Everything else in the model runs in its own
dtype. The profile's ideal (the noise floor `truestar check` calibrates against) keeps the same
input rounding and sums exactly, rounding once to nearest even, so a finding on a tensor core
profile is about the unit's truncation and grouping, not about fp16 or fp8 inputs as such.

## 2. The model

One fused group of `group` products plus the accumulator `c`:

1. every product `a_i b_i` is exact and stays unnormalized: its significand (up to two integer
   bits) keeps the exponent `ea + eb`. So 1.5 x 1.5 = 2.25 has exponent 0 while 1 x 2.25 has
   exponent 1, and they align differently;
2. `E` is the largest exponent among the nonzero products and a nonzero `c`, raised to the unit's
   exponent floor when it has one;
3. every term is put on the grid `2^(E - frac_bits)`; bits below it are dropped from the
   magnitude (truncation toward zero, sign magnitude);
4. the truncated terms are added exactly (the hardware has enough carry bits);
5. the sum is rounded once to the accumulator: truncation for fp32 output, round to nearest even
   for fp16 output. A zero result is +0.

A dot product longer than one group runs the groups in K order, the rounded result of one group
being the `c` of the next, starting from zero (or from C). Hopper and B200 fp8 through `mma.sync`
add a variant: the 32 products go through the fp16 unit as two halves of alternating pairs, and c
is added afterwards with round to nearest even.

Inputs or outputs holding inf or NaN follow IEEE float64 arithmetic for the outputs they reach.
The hardware's special value rules were not modelled.

## 3. Profiles

`frac_bits` is the alignment width below the leading integer bits (23 plus the paper's extra
alignment bits). Status follows the devsim convention: measured (a paper or Truestar measured it on
the device), documented, hypothesis, guess.

| profile | unit | group | frac bits | final | exponent floor | source, status |
|---|---|---|---|---|---|---|
| `sim:v100-fp16` | V100 fp16 | 4 | 23 | truncate | none | paper 4.1.1, Table 3 (measured by the paper) |
| `sim:a100-fp16`, `sim:a100-bf16` | A100, A2, A30 | 8 | 24 | truncate | -132 | paper 4.1.2, 4.1.3 (measured by the paper) |
| `sim:a100-tf32` | A100 tf32 | 4 | 24 | truncate | -132 | paper 4.1.2 (measured by the paper) |
| `sim:ada-fp16`, `sim:ada-bf16` | Ada (L4, L40S, RTX 40 series) | 8 | 24 | truncate | -132 (bf16) | paper 4.1.4, 4.1.5; **Truestar fitted on an L4, section 4.5** |
| `sim:ada-tf32` | Ada tf32 | 4 | 24 | truncate | -132 | paper; **Truestar fitted on an L4** |
| `sim:ada-fp8` | L40S, RTX 1000, E4M3 via QMMA | 16 | 13 | truncate | none | paper 4.1.4, 4.1.5 (measured by the paper); **not reproduced on an L4 through Triton** (section 4.5) |
| `sim:h100-fp16`, `sim:h100-bf16` | H100, H200 | 16 | 25 | truncate | -133 | paper 4.1.6 (measured by the paper) |
| `sim:h100-tf32` | H100 tf32 (m16n8k8) | 8 | 25 | truncate | -133 | paper 4.1.6 (measured by the paper) |
| `sim:h100-fp8` | H100 E4M3 via wgmma (the path cuBLAS and CUTLASS use) | 32 | **13** | truncate | none | paper 4.1.6 (measured by the paper) |
| `sim:h100-fp8-mma` | H100 and B200 E4M3 via mma.sync: fp16 unit, two interleaved halves, late c with round to nearest even | 16 per half | 25 | truncate, then late c rounded to nearest | -133 | paper 4.1.6, 4.1.7 (measured); which half runs first (hypothesis, Fig. 5c) |
| `sim:b200-fp16`, `sim:b200-bf16` | B200 | 16 | 25 | truncate | -133 | paper 4.1.7 (measured by the paper) |
| `sim:b200-tf32` | B200 tf32 | 8 | 25 | truncate | -133 | paper 4.1.7 (measured by the paper) |
| `sim:b200-fp8` | B200 E4M3 via tcgen05 | 32 | 25 | truncate | none | paper 4.1.7 (measured by the paper) |
| `sim:sm120-fp16`, `sim:sm120-bf16` | RTX 50 series, RTX PRO 6000 (sm_120) | 16 | 25 | truncate | -133 (bf16) | **Truestar measured, section 4** |
| `sim:sm120-tf32` | sm_120 tf32 | 8 | 25 | truncate | -133 | **Truestar measured** |
| `sim:sm120-fp8` | sm_120 E4M3 (E5M2 also measured) via mma.sync, QMMA | 32 | 25 | truncate | none | **Truestar measured** |

Rules shared by every tensor core profile, with their status:

* products exact and unnormalized; sign magnitude truncation at alignment; c summed with the
  products (paper, measured; Truestar measured for sm_120);
* groups chained in K order from zero, no split K, no fp32 promotion step: one warp's
  instruction chain (guess for what a given library does; see TS1097 and section 4.3);
* a zero result is +0 (Truestar measured on sm_120; assumed elsewhere);
* addmm and baddbmm add the bias after the product in fp32 with round to nearest even (guess);
* tf32 inputs rounded to nearest even from float32 (guess; the hardware ignores the low bits, and
  what cuBLAS does before that was not checked);
* fp8 per tensor power of two scaling (a Truestar choice, not device behaviour);
* inf and NaN follow IEEE float64 (guess).

**Every generation other than sm_120 and Ada's 16 bit and tf32 paths is exactly as good as the
paper's description.** Truestar has not run a single dot product on a V100, A100, H100 or B200. The models reproduce the
paper's own probe vectors (tests below), which shows the code implements the description; it does
not show the description is complete. Using one of those profiles in `truestar check` carries
TS1094.

The paper's B200 and RTX PRO 6000 parameters are the same as what Truestar measured on the RTX
5070 Ti, so the sm_120 measurement is also indirect evidence that the paper's method yields
complete models for that family. It says nothing direct about H100's 13 bit fp8 path, which has
no counterpart on sm_120.

## 4. Validation on the RTX 5070 Ti (sm_120)

Torch 2.11.0+cu128, Triton 3.7.1, Windows, 2026-11-24. Every number below is in
`docs/data/tensor_core_sm120.jsonl`; `sh scripts/tc_validate_sm120.sh <python>` reproduces it in
about ten minutes of mostly CPU time (each GPU call is under a second).

### 4.1 Method

* **GPU paths.** A Triton kernel that loads a 16 x K tile of A, a K x 16 tile of B and a 16 x 16
  tile of C, and calls `tl.dot(a, b, acc)` over K in one tile, so the compiled code is one chain of
  MMA instructions with C as the starting accumulator. cuBLAS through
  `torch.mm(a, b, out_dtype=torch.float32)` (and `allow_tf32` for tf32). fp8 through
  `torch._scaled_mm` with unit scales, with and without `use_fast_accum`.
* **Probes** in the paper's style: unnormalized products (2.25 as 1.5 x 1.5 against 1 x 2.25),
  `1 - 2^-26` for the truncation direction, 1 + 2^-24 + 2^-24 with the second small term moved
  through positions 2 to 63 for the group size, zero times a large number.
* **Fit.** A designed ensemble (normal inputs; normal with nonzero C; exponents spread over the
  format's range; nearly cancelling pairs; for bf16 and tf32 products all below 2^-133) of 49,152
  to 81,920 dot products at K = 32, scored against every parameter set in a grid: group 4, 8, 16, 32;
  fraction bits 22 to 27 (12, 13, 14, 23 to 26 for fp8); truncation sign magnitude or two's
  complement; final truncation or round to nearest; exponent floor none, -132, -133, -134.
* **Validation.** About 10^6 random dot products per row of the table below from the same five
  ensemble kinds, a new seed, compared as fp32 bit patterns (so +0 and -0 count as different).

### 4.2 Fitted parameters

Each fit had exactly one parameter set with every output equal; the next best is shown.

| inputs | outputs in fit | best set (all equal) | next best |
|---|---|---|---|
| fp16 | 65,536 | group 16, 25 fraction bits, sign magnitude cut, truncate | 50,296 (26 bits) |
| bf16 | 81,920 | group 16, 25 bits, sign magnitude, truncate, floor -133 | 81,901 (floor -134) |
| tf32 | 81,920 | group 8, 25 bits, sign magnitude, truncate, floor -133 | 81,910 (floor -134) |
| E4M3 | 65,536 | group 32, 25 bits, sign magnitude, truncate | 62,242 (26 bits) |
| E5M2 | 65,536 | group 32, 25 bits, sign magnitude, truncate | 60,553 (26 bits) |
| fp16, fp16 accumulator | 49,152 | group 16, 25 bits, round to nearest even directly from the truncated sum | 49,151 (two's complement cut) |

The feature probes agree: 67 of 67 equal, the group boundary between positions 15 and 16, and
`1 - 2^-26` returns 1 (a two's complement cut would return `1 - 2^-24`).

What the fit added to the paper: a zero result is always +0, even for `-0 + -0` and for a negative
sum truncated to zero (first validation had 41 bf16 mismatches out of about 200,000 in the tiny
ensemble, all of them this); and the fp16 accumulator path rounds the truncated sum straight to
fp16 with round to nearest even, not through an fp32 truncation first as the paper's Fig. 2 and 5
draw it (49,149 against 49,152 for that variant).

### 4.3 Bitwise agreement

| inputs | path | K | equal / dot products |
|---|---|---|---|
| fp16 | Triton tl.dot | 16, 64, 256 | 999,424 / 999,424 each |
| bf16 | Triton tl.dot | 16, 64, 256 | 999,680 / 999,680 each |
| tf32 | Triton tl.dot (input_precision tf32) | 16, 64, 256 | 999,680 / 999,680 each |
| E4M3 | Triton tl.dot | 32, 64, 256 | 999,424 / 999,424 each |
| E5M2 | Triton tl.dot | 32, 64, 256 | 999,424 / 999,424 each |
| fp16 with fp16 accumulator | Triton tl.dot | 32, 256 | 999,936 / 999,936 each |
| fp16 | cuBLAS, side 496 | 16, 256, 1024 | 984,064 / 984,064 each |
| bf16 | cuBLAS, side 448 | 16, 256, 1024 | 1,003,520 / 1,003,520 each |
| tf32 | cuBLAS, side 448 | 256 | 1,003,520 / 1,003,520 |
| tf32 | cuBLAS, side 448, modelled as split K in 2 | 16 | 1,003,520 / 1,003,520 |
| bf16 | cuBLAS, side 447 (unaligned), modelled with groups of 8 | 256 | 999,045 / 999,045 |
| fp16 | cuBLAS, side 447 (unaligned) | 256 | 799,236 / 799,236 |
| E4M3 | `_scaled_mm`, fast accumulation off and on | 32, 256, 1024 | 984,064 / 984,064 each (6 rows) |

Total 32,665,225 of 32,665,225. The unit model is exact on this card. Two rows needed the
library's schedule, not the unit, to be modelled, and they show why TS1097 exists:

* cuBLAS tf32 at K = 16 (side 448) splits K into two slices of 8, runs each slice from zero and
  adds the two fp32 results with round to nearest even. The unit model alone gives 661,297 of
  1,003,520; with that split, all of them.
* cuBLAS bf16 with an unaligned leading dimension (447) uses an m16n8k8 instruction, so the group
  is 8 products, not 16: 867,522 of 999,045 with group 16 at K = 16, all equal with group 8. fp16
  at the same shape kept groups of 16.

`torch._scaled_mm` on sm_120 with `use_fast_accum` on or off gave identical bits up to K = 1024,
matching a plain chain of 32 product groups: at these sizes neither setting promoted the
accumulator.

### 4.4 A bug found on the way

PyTorch's CPU cast from float64 to float16 goes through float32, which can round twice:
`0x1.f420008cp+3` becomes `0x1.f4p+3` instead of `0x1.f44p+3`. The tensor core model rounds with
its own exact routine (`tensorcore.round_to`, checked against numpy's correct cast on 2 x 10^6
values). The rest of devsim still rounds through torch; docs/DEVICES.md already lists that double
rounding as a limit.

### 4.5 A second generation: NVIDIA L4 (Ada, sm_89)

Two runs of `scripts/tc_probe_sm120.py fitall` on a Modal L4 (Linux, torch 2.11.0+cu130 with its
bundled Triton), the same designed ensembles and grid as section 4.2, through Triton `tl.dot`.
Results in `docs/data/tensor_core_l4.jsonl`.

| inputs | outputs in fit | result |
|---|---|---|
| fp16 | 65,536 | all equal for exactly one set: group 8, 24 fraction bits, sign magnitude, truncate (next best 35,881) |
| bf16 | 81,920 | all equal for exactly one set: group 8, 24 bits, floor -132 (next best 81,868 with floor -133) |
| tf32 | 81,920 | all equal for exactly one set: group 4, 24 bits, floor -132 (next best 81,870) |
| E4M3 | 65,536 | no set is exact; best is the paper's Ada model (group 16, 13 bits) at 52,880 |
| E5M2 | 65,536 | no set is exact; best is the paper's Ada model at 55,801 |

The 16 bit and tf32 results are an independent confirmation of the paper's A100 and Ada unit on a
GPU the paper did not test (it measured L40S and RTX 1000), so `sim:ada-fp16`, `sim:ada-bf16` and
`sim:ada-tf32` are marked validated. These were fits of 65,536 to 81,920 dot products, not the
10^6 per row of section 4.3.

fp8 is open. The grid covered groups of 8, 16 and 32 with 12, 13, 14 and 23 to 26 fraction bits,
so neither the paper's QMMA model nor an fp16 unit path (Hopper's `mma.sync` behaviour) explains
what Triton produces on sm_89; this may be Triton's lowering (it may split the K = 32 tile or
convert operands differently from the paper's `mma.sync` kernels) rather than the unit. Until it
is resolved, `sim:ada-fp8` follows the paper and carries a measured rule saying it does not match
an L4 through Triton.

## 5. Codes

| code | severity | meaning |
|---|---|---|
| TS1094 | info | the tensor core profile's generation was never measured by Truestar; it follows the published description only |
| TS1095 | warning | a matmul format the profile's unit has no path for; accumulated exactly instead, named |
| TS1096 | info | ops that run on matrix units on the device (convolution, fused attention) computed exactly on a tensor core profile, named |
| TS1097 | info | the profile chains the unit's groups in K order from zero; a library may split K, use another instruction shape or promote the accumulator |
| TS1334 to TS1338 | error | the window lemma per AMD instruction refuses: no model, no probe record, a failed condition, an unknown property, a record that does not confirm (section 7.4) |

## 6. Limits

* Only sm_120 is validated on 10^6 dot products per path, and Ada's fp16, bf16 and tf32 units by
  a fit on an L4. The paper's other generations are reproduced from its text and figures,
  including its probe vectors, and nothing more. Ada fp8 through Triton does not match.
* The schedule is one instruction chain in K order. Real GEMM libraries choose split K, instruction
  shapes and (for Hopper fp8 without fast accumulation) periodic fp32 promotion by shape; none of
  that is modelled per library (TS1097). Section 4.3 shows two such choices on sm_120.
* Convolution, fused attention and `_scaled_mm` inside a model are not routed through the unit
  (TS1096). `matmul`, `linear` and `einsum` are, because they reach ATen as mm, addmm or bmm.
* Which half of the Hopper `mma.sync` fp8 split runs first is a hypothesis read off a figure.
* FP6, FP4 and block scaled formats are not modelled. Neither are fp64 tensor cores (IEEE FMA
  per the paper). Of the non NVIDIA matrix units only AMD CDNA3's FP16 and BF16 MFMA are encoded
  (section 7), as a unit model and for the portable tensor core lemma; there is no `sim:` profile
  for it.
* Special values (inf, NaN) and overflow inside the unit follow IEEE float64 by assumption.
* fp8 profiles use one per tensor power of two scale; a model with its own scales (as with
  `torch._scaled_mm`) is not read.
* Forward only, like the rest of devsim.

## 7. AMD matrix cores: the CDNA3 rule and the window lemma per instruction

Portable tensor cores (docs/PORTABLE_TC.md) run every AMD block on the int8 engine, because nothing
said whether the fp16 engine's sums are exact on an AMD matrix unit. Two papers now publish bit level
models of AMD CDNA matrix cores. This section encodes the CDNA3 FP16 and BF16 rule as a unit model,
decides per instruction whether the fp16 engine would be exact on it (the window lemma), and gates
any use of that answer behind a probe record from the device. **Nothing changes by default: no
record exists and the owner switch is off, so every AMD block stays on the int8 engine** (the kernel
manifest of `scripts/kernel_diff.py compare 61a79c69` is identical).

Code: `src/truestar/devsim/tensorcore.py` (`GENERATIONS["cdna3"]`, `c_stage="late_rd"`,
`_fused_late`, the `CDNA3_*` constants), `src/truestar/kernel/tcwindow.py` (instructions, the lemma,
the route gate), `src/truestar/kernel/tcprobe.py` and `scripts/tc_probe_amd.py` (the probe and its
records), `src/truestar/kernel/tcprobe_records.json` (reviewed records; empty),
`proofs/lean/TruestarProofs/TCWindowLate.lean` and `AmdInstances.lean` (the Lean form). Tests:
`tests/test_amd_matrix_model.py`, `tests/test_tcwindow.py`, `tests/test_tcwindow_gpu.py` (AMD GPU only).

Sources, read 2026-12-05; the rule is written from their text, none of their code was used:
Khattak, Mikaitis and Graziani, "Accurate Models of AMD Matrix Cores", arXiv 2609.14845 v2 (here
"Leeds"), section 4.3 (CDNA3), Algorithm 1, Table 3, section 5 (validated on MI300A and MI300X
against 10^7 random inputs per format); Xie et al., MMA-Sim, arXiv 2511.10909 v3, section IV
(Algorithm 5, Algorithm 10 "TR-FDPA", Table III).

### 7.1 What is published

For FP16 and BF16 inputs with FP32 output on CDNA3 (gfx942), both papers describe one fused step of
`L` products (`L = 8`: Leeds 4.3.1, MMA-Sim Table III; an instruction of `K < 8` products is one step
of `K`, MMA-Sim Algorithm 5), with `c` added in a second stage:

1. the products are exact and unnormalized (Leeds 4.3.1, the 1.5 x 1.5 against 2.25 x 1 test);
   they are aligned to the largest product exponent `e_dot`, cut toward zero to 24 fraction bits
   (Leeds Table 3 "(2,24)", MMA-Sim `F = 24`) and added exactly;
2. if `e_dot >= e_c`, `c` is shifted onto the products' grid and rounded down (toward minus
   infinity) to 24 fraction bits; the sum is rounded to nearest even into float32;
3. otherwise the product sum is shifted onto `c`'s grid and rounded down to 32 fraction bits
   (Leeds Table 3 "(24,32,RD)", MMA-Sim Algorithm 10 line 16), added to `c`, normalized (subnormal
   aware, Leeds 4.3.2), rounded down to 31 fraction bits (Leeds Algorithm 1 line 13, MMA-Sim
   "E8M31") and rounded to nearest even into float32;
4. `c = 0` reads exponent -126 (Leeds 4.3.2 item 3, Table 3); subnormal inputs and outputs are kept
   (Leeds 4.3.1); a product of magnitude `2^128` or more is infinite (Leeds 4.3.2, MMA-Sim IV);
5. longer dot products chain the steps in K order through float32 (MMA-Sim Algorithm 5).

The two papers agree on every parameter above. Leeds (4.3.1) reports that the MMA-Sim text it read
gave 31 bits for the product sum stage, against its own 32 (and MMA-Sim's repository); MMA-Sim v3,
read here, says "32 or more", so the 32 bit reading is encoded. MMA-Sim applies the 31 bit
normalized cut on both branches and Leeds on the second only; on the first branch that cut cannot
change a value (the sum has at most 24 fraction bits below `e_dot` and a leading exponent at most
`e_dot + 5`), so the two coincide.

### 7.2 What is encoded

`unit_for("cdna3", "fp16")` and `unit_for("cdna3", "bf16")`: the rule above as a `MatrixUnit` with
`group=8, frac_bits=24, cut="rz", final="rne", c_stage="late_rd", dot_frac_bits=32,
norm_frac_bits=31, norm_min_exp=-126, product_inf_exp=128`, simulated in integer arithmetic like the
NVIDIA units. `tests/test_amd_matrix_model.py` checks it against hand computed cases in exact
Fraction arithmetic, among them:

| case | inputs | model | correctly rounded |
|---|---|---|---|
| window edge, cut toward zero | `1 + (2^-24 + 2^-25)` | 1 | `1 + 2^-23` |
| final rounding to nearest | `1 + (2^-23 + 2^-24)` | `1 + 2^-22` | same (an NVIDIA unit truncates to `1 + 2^-23`) |
| c added after the products | `c = 1`, products `2^-25, 2^-25, 2^-24` | `1 + 2^-23` | same |
| c rounded down, both signs | `+-1 + +-(2^-24 + 2^-26)` | `1`, `-(1 + 2^-23)` | `+-(1 + 2^-23)` |
| cancellation | `2^29 - 2^29 + c`, `c = +-16` | `0`, `-32` | `+-16` |
| product sum rounded down to 32 bits | `1 - 2^-25 - 2^-33` | `1 - 2^-24` | same (a cut toward zero there gives 1) |
| normalized sum rounded down to 31 bits | `(2 - 2^-22) + 2^-22 + 2^-23 + 2^-31` | 2 | `2 + 2^-22` |
| subnormal aware normalization (bf16) | `2^-127 - 2^-140 + 2^-140 + 2^-150 + 2^-(154+j)` | `2^-127 + 2^-149` for j up to 3, then `2^-127` | |

Beyond the hand cases, a scalar Fraction transcription of Leeds Algorithm 1 agrees with the
vectorised model on 300 random dot products per format (two chained steps, wide exponent spreads,
near cancellation, subnormals). TF32 (XF32) and FP8 on CDNA3 are published (Leeds 4.3.3, 4.3.4) and
not encoded: `unit_for("cdna3", "tf32")` raises TS1095's `UnmodelledFormat`.

### 7.3 The window lemma per instruction

`tcwindow.window_lemma(arch, instruction, route)` answers, for one instruction and a route's operand
constraints, "exact" or a refusal with a named condition. For the fp16 engine
(`portable_fp16_engine()`: integer digits up to 127, every accumulator value an integer in
`[C - W, C + W]` with `C = 1.5 * 2^23` and `W = 2,605,056`), the conditions on a CDNA3 instruction are:

| condition | what it needs | CDNA3 |
|---|---|---|
| operands_representable | the digits are values of the operand format | 127 in fp16 and bf16 |
| accumulator_window | every accumulator value an integer in `[1, 2^24)` | `[9977856, 15187969)` |
| shared_window_constant | product window at least `TC_FRAC_BITS_MIN = 24` (the NVIDIA condition) | 24 |
| final_rounding_keeps_integers | the last rounding returns integers below `2^24` | round to nearest even into float32 |
| product_grid | products (exponent at most 12) cut on a grid of at most 1 | `2^-12` |
| c_on_product_grid | where `c` joins the products' grid, a grid of at most 1 | never: `e_dot <= 12 < 23 = e_c` |
| c_own_grid | `c` on its own 24 bit grid (MMA-Sim's reading) at most 1 | `2^-1` |
| product_sum_on_c_grid | product sum rounded down on `2^(e_c - 32)` at most 1 | `2^-9` |
| normalized_grid | normalized sum rounded down to 31 bits, grid at most 1 | `2^-8` |
| no_product_overflow | digit products below `2^128` | below `2^14` |

All hold for every CDNA3 FP16 and BF16 MFMA instruction (`v_mfma_f32_32x32x8_f16`,
`v_mfma_f32_16x16x16_f16`, the 4 product `_2b`, `_4b`, `_16b` forms, and their bf16 twins), so on the
published model the fp16 engine's chains return `C + I_w` exactly for any K block up to 128.
`tests/test_amd_matrix_model.py` also executes it: the digit chains of K = 16, 64 and 128, worst
cases included, through the CDNA3 model equal the exact integer sums, and narrowing any one width
(a 10 bit product window, a 16 bit product sum or normalized stage) loses bits.

The Lean form is T1L (docs/PROOFS.md): `late_chain_exact_perm` for any unit of this shape with
widths of at least 23, and `cdna3_fp16_engine_exact` at the constants of `devsim/tensorcore.py`.

### 7.4 What is refused

| code | when |
|---|---|
| TS1334 | no published model is encoded for the instruction: RDNA3 (`v_wmma_f32_16x16x16_f16` on the 780M, gfx1103, and on gfx1100 to gfx1102), RDNA3.5, RDNA4, CDNA4 (gfx950, MI350 and MI355X), CDNA1 and CDNA2 (published, not encoded), or an unknown arch; the message names the probe record a device run would provide, and with no model even a record does not lift it |
| TS1335 | the model satisfies the lemma but no reviewed probe record from the device confirms it; the record (for example `gfx942-v_mfma_f32_16x16x16_f16.json`) is named |
| TS1336 | a named lemma condition fails (a narrowed width, another final rounding, digits the format cannot hold, an accumulator outside `[1, 2^24)`, operands of another format) |
| TS1337 | the lemma would need a property the papers do not state, such as the sign of a zero result for a route whose accumulator can be zero |
| TS1338 | a record that does not confirm: simulated, tampered (digest), made for another rule (rule digest), the instruction not seen in the probed assembly, a feature vector, digit chain or random output that differs, fewer than 10^6 random outputs |

The default AMD route is the int8 engine and stays so: `tcwindow.route_engine(arch)` returns
`"fp16"` only when the owner switch `ENABLE_MODELLED_AMD_WINDOW` is on AND every instruction the
route can emit on that arch (`ROUTE_INSTRUCTIONS`: on gfx942 `v_mfma_f32_16x16x16_f16` and
`v_mfma_f32_32x32x8_f16`) is decided exact with a matching record. Then the fp16 engine would take
every K block on that arch. Today the switch is off and `tcprobe_records.json` is empty, so the
generated AMD source is byte for byte the int8 one. Turning the switch on is an owner decision, after
a confirming MI300X record and a speed measurement show the fp16 engine is worth it there (AMD's
published MI300X peak int8 rate is twice its fp16 rate, so it may not be; nothing was measured).

### 7.5 What is unknown

Recorded in `tcwindow.UNKNOWN` and not guessed:

* the sign of a zero result (neither paper states it; the simulator returns +0, the probe measures
  it without comparing);
* what exponent a zero product reads: Leeds 4.3.2 item 3 says it imposes none, which the simulator
  follows; MMA-Sim's Algorithm 10 does not say. The lemma does not depend on it (both readings keep
  every digit exponent below `c`'s);
* inf and NaN beyond product overflow;
* which MFMA or WMMA instruction a compiler emits and how it splits K: the probe records the
  instructions it saw in the compiled assembly, and a record must name the instruction it confirms.

No public bit level model exists for RDNA3 (the 780M), RDNA4 or CDNA4; Leeds Table 1 lists CDNA4
formats only "for completeness". Those archs refuse (TS1334).

### 7.6 The probe record

`scripts/tc_probe_amd.py run --out DIR` on a ROCm machine writes one JSON record per instruction
(`truestar.tcprobe/1`, `tcprobe.run_probe`) with: arch, instruction, the rule digest (sha256 of the
unit parameters, so a changed rule invalidates old records), device name and versions, the matrix
instructions seen in the compiled kernels, and four measurements:

1. a truncation sweep, after the PyTorch blog post "Some matrix multiplication engines are not as
   accurate as we thought": the lowest b fraction bits of every float32 output of a random ensemble
   are cleared for b from 0 to 23, and the largest b that changes no output is the count of low bits
   the unit never produced (23 minus it is the effective accumulator width; a unit that rounds to
   nearest uses all 23);
2. feature vectors aimed at each published parameter (those of section 7.2, the group of 8, a zero
   product's exponent) and a product window sweep (one product 1 and seven products `2^-k`, k from 20
   to 34; the last k that survives is the window), each compared with the model bit for bit;
3. the fp16 engine's digit chains measured directly: three chained instructions from `C`, worst and
   random digits, K = 16, 64 and 128, against the exact integer sums;
4. a random ensemble of at least 10^6 outputs in five kinds (normal, normal with C, wide exponents,
   near cancellation, subnormal products) compared bit for bit with the model.

The verdict is `confirms`, `contradicts` or `no_model` (an arch without a published model: the
record keeps the measurements and the route still refuses). `scripts/tc_probe_amd.py check FILE`
prints what review would find; a record enters `src/truestar/kernel/tcprobe_records.json` only after
review. `selftest` runs the whole probe on the CPU with the model as the device (the record is marked
simulated and refused, TS1338). `lemma` prints the lemma for every instruction. The GPU runs owed:
MI300X (confirm the CDNA3 rule) and the 780M (record RDNA3), listed in `OWED_GPU.md`.
## 8. Checkpoints that declare a unit model

A checkpoint can store the unit model its layers were trained with (a reference arithmetic profile,
docs/ARITH_PROFILE.md). Loaded into a torch module on the CPU, each declared `torch.nn.Linear` runs
the unit model of this page bit for bit (`truestar.arithprofile.EmulatedLinear`, the same bits as the
matching `sim:` profile's addmm). Only the units this page marks validated load by default: sm_120 for
every format and Ada for fp16, bf16 and tf32. The published units (H100 fp8 among them) need an
explicit opt in and carry TS1094; the Hopper `mma.sync` fp8 variant (a hypothesis) and Ada fp8
(contradicted by the L4 run of section 4.5) are refused with TS1105.
