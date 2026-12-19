# Lumen

First written 2026-11-25. Code: `src/truestar/lumen/`. Design:
PHASE_E_DESIGN.md (research repo), owner decisions of 2026-11-25 (name Lumen, public with
Truestar, native half precision MMA by default with the chips that give identical bits reported,
exact portable mode opt in).

Lumen is Truestar's own kernel language and code generator. Its numerics are part of a kernel's
type: every reduction names its tree, every multiply that is fused into an add is fused by a
declared rule, every MMA names its accumulation model, and the compiler checks that the code it
emits computes exactly what was declared. This document covers stages **E0** (the core) and
**E1** (the PTX backend for the existing kernel IR, the go / no go gate).

## 1. Status

| stage | content | state |
|---|---|---|
| E0 | types with exact decoders, reduction trees as values, typed MMA semantics and the per arch honors table, the tile IR with explicit rounding points, the CPU spec emulator, the float64 reference | done |
| E1 tile | kernel IR tile kernels (pointwise, single pass rows, looped rows) to PTX, pinned ptxas (driver JIT only without one), per compile translation validator, fused multiply add audit | done, gate results in section 7 |
| E2 contraction | `lumen.matmul`: float16 / bfloat16 GEMM, float32 accumulation, mma.sync + ldmatrix + cp.async multistage, declared order, per compile validator, pinned ptxas | done (opt in by explicit call), section 10 |
| E2 float32 contraction | `lumen.matmul` on float32: strict IEEE SGEMM as a declared FMA chain, TF32 GEMM (mma.sync m16n8k8, only when named), fused bias / residual / relu / GELU epilogue, fixed chunk split for an A stored [K, M], per compile validator | done; the contraction library slot by default since Lumen's float32 GEMM became the default (replaced cuBLAS), section 11 |
| E3 decode attention | `lumen.decode`: grouped query decode (at most 16 query rows per KV head) on mma.sync, cp.async staging, split KV with an ordered combine in the same launch, per compile validator | done, opt in (`TRUESTAR_LUMEN_DECODE=1`), section 12; Triton stays the default (final measurement: Triton entrant 8 rows, Lumen 5, 7 ties) |
| E3 attention forward (prefill) | | **not started**; Triton keeps it |

Opt in: `TRUESTAR_LUMEN=1` (section 6) or `truestar.lumen.compile(kernel)`. Triton stays the
default backend.

## 2. Package

| module | what |
|---|---|
| `errors.py` | TS1600 to TS1613 (section 8) |
| `types.py` | scalar types as full encodings: f64, f32, f16, bf16, tf32 (operand rounding), OCP e4m3 / e5m2 and AMD e4m3fnuz / e5m2fnuz as distinct types, e2m3, e3m2, e2m1, integers; exact decoders; casts take an explicit rounding (rne, rz, rd, ru, satfinite); a narrowing cast or an OCP / FNUZ crossing without one is TS1608 |
| `trees.py` | reduction trees (section 3) |
| `mma.py` | MMA accumulation semantics (section 4) |
| `tile.py` | the tile IR and the lowering from the kernel IR, FMA contraction (off while the Triton launches pin fusion off) |
| `spec.py` | spec semantics (bit exact emulator) and real semantics (float64 reference) |
| `ptx.py` | PTX generation for tile programs |
| `driver.py` | minimal ctypes CUDA driver binding: cuModuleLoadDataEx, cuLaunchKernel, function attributes (local to Lumen until the phase D driver layer `truestar.runtime.cuda` lands; same surface, to be unified) |
| `validate.py` | translation validator (section 5) |
| `backend.py` | `compile`, `LumenKernel`, the routing hook |

## 3. Reduction trees

A tree is a binary tree over the logical index of the reduced axis, never over threads. Slots
past the extent are padding holding the neutral element (what a masked lane contributes), and the
leaf NEUTRAL is an accumulator's initial value.

| kind | meaning |
|---|---|
| `seq` | ((x0 + x1) + x2) + ... |
| `pairwise` | balanced, adjacent pairs |
| `butterfly` | balanced, i paired with i + n/2 (a warp's shuffle xor tree) |
| `blocked(b, inner, outer)` | chunks of b consecutive indices by inner, partials by outer |
| `gpu_row(v, lanes, warps, reps, fold)` | a register tiled row: thread (warp w, lane l) owns columns rc·(v·lanes·warps) + w·(v·lanes) + l·v + e, folds them in (rc, e) order, by a running sum (`seq`) or by adjacent pairs level by level (`pairwise`); lanes combine by butterfly, then warps by butterfly |
| `chain(block, inner)` | a looped row: seq over NEUTRAL, inner(block 0), inner(block 1), ... |
| `order_free`, `any` | declared non tree orders (binned exact sum; explicitly unordered) |

Two trees are the same order when equal up to swapping children (IEEE add, max and min are
commutative bit for bit); `Tree.fingerprint` is a Merkle hash with that invariance. Every tree
gives a rigorous bound: |fl_T(x) - Σx| ≤ Σ γ_{d_i} |x_i| with d_i the leaf's depth.

**What Triton does, measured (2026-11-25, Triton 3.7.1, sm_120).** The row reduction of a tile
kernel (`tl.sum` over a (BR, BC) block with W warps) is exactly
`gpu_row(v, min(32, BC/v), min(W, BC/(v·tc)), BC/(v·tc·wc))`, and a looped row is
`chain(BC, gpu_row(...))`, bit for bit on 64 rows at every length tried (16 to 20000), where
v = min(16 bytes / element size, BR·BC / (32·W)) when every lane indexed access has a unit lane
stride, a 16 byte aligned base and row strides that are multiples of 16 elements, else v = 1.
Consequence: **Triton's row sums change bits with the input's stride alignment** (a row of 1000
float32 has another tree than the same row inside a 1024 wide buffer). Lumen makes the tree part
of the compiled record; a later stage can pin it independent of alignment.

**Triton 3.8 and 3.9 fold a thread's elements pairwise** (measured 2026-12-09 on an L40S, sm_89,
Triton 3.8.0 under torch 2.14.1 and 3.9.0 under torch 2.15.0). The layouts are unchanged (same
`#ttg.blocked` sizePerThread, threadsPerWarp, warpsPerCTA), the lane and warp butterflies are
unchanged, but the PTX adds a thread's (rc, e) elements as adjacent pairs level by level
(((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))) where 3.7.1 runs ((x0 + x1) + x2) + ...: rowsum
over (64, 1024), (37, 1000) and (16, 4096) float32 equals that model on every row on both versions,
and the running sum model on 45 of 64, 26 of 37 and 11 of 16 rows. `ptx.thread_fold` picks the
fold from the installed Triton (`seq` below 3.8, `pairwise` from 3.8), the schedule carries it, and
the tree declared and validated is `gpu_row(v, tc, wc, reps_c, fold)`, so Lumen keeps the Triton
backend's bits on each Triton (sections 6 and 7). The Triton backend's own default mode bits
therefore differ between Triton 3.7 and 3.8 for every row sum with more than two elements per
thread (docs/CROSS_CHIP.md already scopes the across GPU claim to one Triton version).

## 4. MMA semantics

`sem` of an MMA is `Fdpa(width, align, round)` (the fused dot product model of TACO 2026 and
MMA-Sim), `IeeeFmaChain()`, `ExactRoundOnce()` (E9 lowering; the emulator gives its bits today)
or `Native()`, the default for half precision (owner decision). `native_model(arch, fmt)` reads
Truestar's bit accurate unit tables (`devsim/tensorcore.py`, seeded from TACO Table 3, sm_89 and
sm_120 confirmed by Truestar's probes); `same_bits_archs(arch, fmt)` is the set of chips on which
a native kernel compiled here gives identical bits (f16 on sm_120: sm_90, sm_100, sm_120; not
sm_80/86/89, whose model is fdpa(8, 24)); `resolve` refuses (TS1602) a declared class the target
cannot honor natively. `emulate_chain` gives the bits of an mma_chain over K for any of the four.
No PTX MMA is emitted yet (E2).

## 5. Tile IR, contraction and the three semantics

`tile.lower_tile` turns a kernel IR kernel that the Triton scheduler maps to the tile loop shape
into an SSA program. Every float op names its rounding: add, sub, mul, fma, div_rn, sqrt_rn are
IEEE round to nearest even; ex2_approx, rsqrt_approx, sqrt_approx, div_full and rcp_approx are the
native approximations, named as such. The lowering keeps the rounding points the Triton backend's
code has: masked lanes read 0, a reduction operand is where(mask, body + 0.0, neutral), an output
that does not span the block is val + 0.0, exp is ex2_approx(x · log2 e), sigmoid is
div_full(1, 1 + exp(0 - x)) (Triton's own tl.sigmoid), unary minus is 0 - x. A float32 division
is div_rn and a square root sqrt_rn, as the Triton backend emits them (tl.math.div_rn and
tl.math.sqrt_rn since OP-06); a division by a power of two is the multiply by its reciprocal,
which gives the same correctly rounded quotient.

**No contraction by default.** Every Truestar Triton launch passes `enable_fp_fusion=False`
(`triton_backend.FP_FUSION`), so LLVM and ptxas fuse no multiply into an add, and
`tile.for_mode` applies no contraction either: Lumen's program has an fma only where the kernel
spells one. The explicit pass below is what matched Triton while its launches ran with fusion
on (the Triton 3.7 default); `for_mode` applies it only if `FP_FUSION` is turned on.

**FMA contraction, the explicit pass** (`tile.contract`), two phases:

1. a multiply written in the kernel is fused into the add or sub that consumes it; when both
   operands are multiplies the first is fused unless it has more uses (LLVM's rule for Triton's
   code);
2. a division consumed by an add or sub becomes fma(a, rcp_approx(b), c). Probed on sm_120:
   div.full.f32 equals a · rcp.approx.f32(b) bit for bit (2^20 normal range pairs), and ptxas fuses
   that hidden multiply into a following bare add.f32 (100% equal to the explicit fma, 63% equal
   to the unfused sum). Triton leaves this to ptxas; Lumen declares it.

In a looped row kernel a row value lives outside the loops, so only same space pairs fuse. On
sm_100 and newer an add of a converted half load and a float32 value is one mixed precision
instruction with explicit rounding (add.rn.f32.f16), which nothing fuses. Every add, sub and mul
Lumen emits carries `.rn`, so ptxas cannot contract anything on its own.

From one program: **spec semantics** (`spec.emulate`: float32 ops in NumPy, `fma32` exact with a
round to odd step, trees evaluated slot by slot; programs with a native approximation report
`exact=False`, TS1607), **real semantics** (`spec.reference`: every rounding removed, float64,
pairwise trees), and **device code** (PTX).

## 6. PTX backend and routing

Layout of a CTA (BR rows by BC columns, W warps, v elements per thread): tc = min(32, BC/v)
lanes and wc = min(W, BC/(v·tc)) warps along a row, the rest along rows, reps_c repetitions.
Reductions: per thread fold in (rc, e) order, `shfl.sync.bfly` with distances tc/2 .. 1, each
warp's lane 0 to shared memory, every thread combines its row's wc partials by the butterfly tree.
Looped rows (above 4096): one loop per reduction in dependency order, then the output loop (the
structure of the Triton backend's `kern_loop`). Launch config: the Triton backend's default
config for the same plan (so the trees are the ones Triton uses). Compiles are specialized on unit
lane strides and 16 element aligned row strides; a lane axis with another stride is refused
(TS1600, Triton orders its layout by contiguity there, which is another tree).

**Translation validator** (`validate.check_tile`, run on every compile): the PTX of one CTA is
executed symbolically, all threads in lock step (integer registers concrete, float registers as
node ids of an expression graph, shuffles and shared memory moving node ids). The generator marks
where leaves and results live; the validator rebuilds the tree from the instructions in between
(every internal node must be the declared combine, every leaf an element of the same row or the
chain's NEUTRAL) and compares fingerprints with the declared tree, over a full block and two
blocks for a looped row. It also rejects any float add, sub or mul without a rounding modifier.

**Assembler** (since 0.7, roadmap 05-35): an E1 kernel is assembled by the pinned ptxas like the
E2 and E3 kernels (`gemm.assemble`: `-O3 --fmad=false`, spill check, disk cache), so the machine
code no longer depends on the driver version's JIT; the driver JIT runs only when no ptxas is found
(`backend.stats["driver_jit"]` counts it). A kernel the assembler step refuses stays on Triton
(TS1600 through the routing hook). The test suite runs with `CUDA_DISABLE_PTX_JIT=1`
(tests/conftest.py), so a path that hands PTX text to the driver fails there instead of passing.

**Fused multiply add audit** (`fuseaudit.py`, in every fresh assemble): the cubin is disassembled
(nvdisasm or cuobjdump, Triton ships both next to its ptxas) and its fused multiply adds are held
to the ones the PTX spells, per kind (float32 lanes FFMA/FFMA2, half precision HFMA2, float64 DFMA;
constant writes through two zero registers are not counted). A kind the PTX never fuses must have
none; a straight line kernel may have at most the spelled count; a looping kernel that spells float32
or float64 fmas is judged through its split copy (every `fma.rn` written as `mul.rn` plus `add.rn`
and assembled with the same flags), which must have none. Kinds with an op ptxas expands into fma
sequences (IEEE division, square root, reciprocal, transcendentals without `.approx.ftz`) are
reported uncounted, never passed as counted. An unexplained fused op fails the compile (TS1605) and
its kind is named. The compile record carries the verdict (`fma_audit`).

Measured on an Intel Xeon Platinum 8488C machine with no GPU (Triton 3.9.0's ptxas 12.9.86, nvdisasm 13.1, 2026-12-16;
`scripts/lumen_fma_audit.py`): the 109 kernels of the generator corpus (half precision GEMM
configs, strict and TF32 float32 GEMM, GEMV, decode attention, tap conv) for sm_86, sm_89 and
sm_120: 0 unexplained; float32 counted in 105, uncounted in the 4 decode kernels (division and
exponential sequences). The same ptxas, on a packed `mul.rn.f32x2` feeding an `add.rn.f32x2` for
sm_120 under `--fmad=false`, emits two FFMA (the fault fpstrict.py works around for Triton); the
audit refuses it (tests/test_fuseaudit.py).

**Same bits certificate** (`sametree.py`, roadmap 04-15): whether another schedule of a tile
program gives the default schedule's bits on every input, read from the PTX of both. Each PTX is
run symbolically for one block and the tree of every reduction is rebuilt for every row of the
block (all rows must agree); the two schedules are certified when every reduction's fingerprint
is equal over the same leaf slots. Different slot counts are never certified (padding adds the
neutral element, and -0.0 + 0.0 is +0.0). The element wise part is the same generator over the
same program nodes with `.rn` ops, and the fused multiply add audit holds the assembler to it, so
the order is the only thing a schedule can move. A certified schedule may be timed against the
default without a golden change; an uncertified one changes bits and is a named variant with its
own golden (SEMANTICS.md, "The corpus"), never admitted by a looser comparison (decision D7).
Census on an Intel Xeon Platinum 8488C machine, no GPU (2026-12-16, `scripts/lumen_same_tree.py`): stats, layer norm, rms norm
and softmax over six shapes, other block row counts and warp counts of the default: 132 of 392
candidate schedules certified (512 x 128: 21 of 28; 64 x 1024: 3 of 19; looped rows: 0 of 4).
Every certificate agrees with the declared tree model (`TileSchedule.tree`), and a reordered
shuffle in the candidate's PTX is refused (tests/test_sametree.py). Owed: the GPU run of
`test_the_certified_schedules_give_the_default_bits_on_a_gpu`, timing the certified schedules, and
wiring the fastest one into the launch.

**Routing** (`TRUESTAR_LUMEN=1`): `kernel.compile` returns a `lumen.Routed` kernel when Lumen
covers the kernel (tile shape, no compiled in checks, default math, no order free sums or
portable tensor cores). Per call signature the first launch runs both backends: Triton's launch
keeps Truestar's float64 first call verification, and Lumen's bits must equal Triton's; otherwise
that signature stays on Triton with warning TS1610. The cross check always runs (the switch that
skipped it was removed on 2026-11-28).

## 7. E1 gate results

Measured 2026-11-25 with `scripts/bench_lumen.py` (GPU time from CUDA graphs of 20 launches, medians of 7 replays and 3 rounds; speed = Triton time / Lumen time; bitwise = share of output elements with equal bits; both backends at the Triton backend's default launch config, no tuning). The RTX 5070 Ti (sm_120, 70 SMs) is shared with other agents and was at 98 to 100% utilization for this whole run, so its timings are noisy; the Modal L4 (sm_89) run is on a dedicated GPU and also ran the Lumen test files there (111 passed, 5 skipped). Raw output: `results/lumen_e1/bench_rtx5070ti_run1.json`, `results/lumen_e1/bench_l4_modal.log`.

| kernel | mode BR BC W v | 5070 Ti Triton us | Lumen us | speed | L4 Triton us | Lumen us | speed | bitwise (both) | cold compile Triton / Lumen s (L4) | validator ms |
|---|---|---|---|---|---|---|---|---|---|---|
| softmax float32 4096x1024 | single 4 1024 4 4 | 17.81 | 13.12 | 1.358 | 37.68 | 17.97 | 2.097 | 1.0 | 0.38 / 0.035 | 30.1 |
| softmax float32 2048x4096 | single 1 4096 8 4 | 78.83 | 71.29 | 1.106 | 274.23 | 264.5 | 1.037 | 1.0 | 0.315 / 0.056 | 51.3 |
| softmax float32 512x32000 | looped 1 1024 4 4 | 630.22 | 614.7 | 1.025 | 1026.56 | 1036.03 | 0.991 | 1.0 | 0.356 / 0.037 | 33.3 |
| layernorm float32 8192x768 | single 4 1024 4 4 | 26.7 | 23.77 | 1.123 | 81.15 | 77.88 | 1.042 | 1.0 | 0.429 / 0.042 | 35.9 |
| layernorm float32 4096x4096 | single 1 4096 8 4 | 298.02 | 289.74 | 1.029 | 564.12 | 573.64 | 0.983 | 1.0 | 0.376 / 0.062 | 54.5 |
| layernorm float32 1024x12288 | looped 1 1024 4 4 | 403.78 | 520.18 | 0.776 | 493.11 | 539.03 | 0.915 | 0.9348 / 0.9372 | 0.414 / 0.04 | 33.9 |
| rmsnorm float32 8192x1024 | single 4 1024 4 4 | 75.07 | 69.33 | 1.083 | 267.78 | 257.28 | 1.041 | 1.0 | 0.386 / 0.025 | 21.1 |
| rmsnorm float32 4096x4096 | single 1 4096 8 4 | 295.11 | 278.67 | 1.059 | 564.68 | 578.82 | 0.976 | 1.0 | 0.358 / 0.043 | 30.6 |
| rowsum float32 8192x1024 | single 4 1024 4 4 | 11.06 | 11.56 | 0.957 | 17.97 | 19.87 | 0.905 | 1.0 | 0.316 / 0.021 | 17.3 |
| rowsum float32 1024x16384 | looped 1 1024 4 4 | 83.43 | 81.72 | 1.021 | 256.2 | 256.1 | 1.0 | 1.0 | 0.303 / 0.02 | 15.7 |
| silu float32 4096x4096 | pointwise 1 4096 8 4 | 299.63 | 299.3 | 1.001 | 564.84 | 568.17 | 0.994 | 1.0 | 0.295 / 0.002 | 0.1 |
| silu float32 8192x3072 | pointwise 1 4096 8 4 | 530.64 | 486.17 | 1.091 | 851.35 | 847.26 | 1.005 | 1.0 | 0.297 / 0.003 | 0.1 |
| bias_relu float32 4096x4096 | pointwise 1 4096 8 4 | 325.45 | 332.74 | 0.978 | 569.4 | 569.96 | 0.999 | 1.0 | 0.322 / 0.003 | 0.1 |
| softmax float16 4096x1024 | single 4 1024 4 8 | 34.38 | 7.09 | 4.85 | 42.14 | 10.96 | 3.846 | 1.0 | 0.391 / 0.04 | 34.1 |
| softmax float16 2048x4096 | single 1 4096 8 8 | 75.16 | 11.88 | 6.325 | 94.16 | 20.17 | 4.668 | 1.0 | 0.333 / 0.062 | 53.0 |
| softmax float16 512x32000 | looped 1 1024 4 8 | 249.41 | 71.25 | 3.5 | 221.34 | 153.29 | 1.444 | 1.0 | 0.364 / 0.04 | 38.4 |
| layernorm float16 8192x768 | single 4 1024 4 8 | 31.14 | 10.12 | 3.076 | 39.73 | 18.79 | 2.114 | 1.0 | 0.433 / 0.13 | 41.5 |
| layernorm float16 4096x4096 | single 1 4096 8 8 | 257.99 | 73.03 | 3.533 | 267.57 | 261.53 | 1.023 | 1.0 | 0.39 / 0.067 | 58.5 |
| layernorm float16 1024x12288 | looped 1 1024 4 8 | 95.25 | 39.41 | 2.417 | 143.67 | 68.76 | 2.089 | 1.0 | 0.429 / 0.043 | 42.2 |
| rmsnorm float16 8192x1024 | single 4 1024 4 8 | 58.15 | 13.01 | 4.47 | 62.52 | 18.12 | 3.449 | 1.0 | 0.396 / 0.031 | 26.0 |
| rmsnorm float16 4096x4096 | single 1 4096 8 8 | 256.05 | 71.39 | 3.587 | 268.39 | 265.47 | 1.011 | 1.0 | 0.354 / 0.04 | 37.9 |
| rowsum float16 8192x1024 | single 4 1024 4 8 | 8.72 | 5.94 | 1.468 | 15.41 | 10.19 | 1.513 | 1.0 | 0.333 / 0.022 | 19.0 |
| rowsum float16 1024x16384 | looped 1 1024 4 8 | 20.79 | 14.94 | 1.391 | 32.92 | 20.79 | 1.584 | 1.0 | 0.299 / 0.021 | 17.8 |
| silu float16 4096x4096 | pointwise 1 4096 8 8 | 269.61 | 68.18 | 3.954 | 267.0 | 275.4 | 0.969 | 1.0 | 0.306 / 0.002 | 0.1 |
| silu float16 8192x3072 | pointwise 1 4096 8 8 | 466.46 | 241.44 | 1.932 | 403.1 | 430.49 | 0.936 | 1.0 | 0.308 / 0.002 | 0.2 |
| bias_relu float16 4096x4096 | pointwise 1 4096 8 8 | 278.23 | 73.03 | 3.81 | 266.65 | 264.5 | 1.008 | 1.0 | 0.338 / 0.002 | 0.1 |

**Bits after the fusion pin (2026-11-28, RTX 5070 Ti, sm_120): 26 of 26 rows bitwise equal** (`results/lumen_e1/bits_rtx5070ti_fusion_off_2026-11-28.json`). The table above was measured on 2026-11-25, before the Triton launches pinned `enable_fp_fusion=False` and before float32 division and square root became div_rn and sqrt_rn (OP-06): its speed and cold compile columns compare against Triton kernels with fusion on and are not remeasured, and the L4 bits were not rerun. On that run (fusion on) looped float32 layer norm differed in about 6.5% of elements (section 7a, item 1).

**Gate (tile kernels), as measured on 2026-11-25 with fusion on: met.** Speed geomean 1.80x Triton on the shared RTX 5070 Ti and 1.33x on the dedicated L4 (bar 0.95x); one row is below parity (looped float32 layer norm, 0.78x and 0.92x). Bits then: 25 of 26 rows bitwise equal on both chips. The float16 rows are much faster on sm_120 because Triton's code for those blocks is slow there (Triton's float16 softmax takes 34 us where the float32 one takes 18 us); the L4 shows smaller but consistent float16 gains. Cold compile (codegen, validator, driver JIT) is 0.02 to 0.13 s against Triton's 0.30 to 0.43 s on the L4. The validator takes 10 to 115 ms per reduction kernel (pointwise: under 1 ms), above the design's 10 ms target. Not re measured since every Triton launch pins `enable_fp_fusion=False`, which changed both sides: Triton's code lost its contractions and Lumen's default program has no fma. Whether the gate is met on 0.2 is open (CHANGELOG, Known issues).

Triton stays the default backend: the brief's gate covers the tile families only, and contraction and attention (E2, E3) are not built, so `TRUESTAR_LUMEN=1` remains opt in.

### 7a. Where Triton's bits are not a declared order (documented divergences)

1. **Looped float32 layer norm** (rows above 4096), with fusion on (before fusion was pinned off): whether ptxas fused the variance division into `var + eps` depended on which LLVM basic block the hoisted division landed in (loop guard edges). With fusion pinned off this divergence is gone: looped aligned layer norm and rms norm match bit for bit. **Still open:** a looped norm row whose length is not a multiple of 16 (tests: 8 x 9000; also 8 x 4100) differs in about 11 to 44% of elements by up to 4e-6; the cause is not yet isolated. The routing hook's cross check keeps such signatures on Triton.
2. **`a*b + c*d` with an unaligned 1D broadcast operand** (fusion on only; moot since fusion was pinned off): Triton inserts a shared memory layout conversion before the add, so LLVM sees a load and fuses the other multiply; aligned, it fuses the first. Lumen fuses the first. (Synthetic kernel; none of the suite kernels has this pattern.)
3. **Strided lane axes**: Triton orders its layout by contiguity, which is another tree; E1 refuses (TS1600) and the hook runs Triton.
4. **Arch dependence inside Triton** (fusion on only; moot since fusion was pinned off): on sm_100 and newer an add of a half load becomes `add.rn.f32.f16`, which blocks the ptxas division fusion that happens on sm_89; Lumen models both (section 5) and the L4 and 5070 Ti both match.
5. **Row sums depend on stride alignment** (section 3).

## 8. Codes

| code | meaning |
|---|---|
| TS1600 | kernel shape not supported by the Lumen PTX backend (Triton keeps it) |
| TS1601 | operation without a Lumen lowering yet (log, tanh, erf, cos, sin, expm1: libdevice functions in the Triton backend) |
| TS1602 | MMA semantics not honored natively on the target arch |
| TS1603 | translation validator: the emitted PTX does not keep the declared reduction tree, or has a float op without a rounding modifier |
| TS1604 | CUDA driver not available or a driver call failed |
| TS1605 | PTX JIT (cuModuleLoadDataEx) failed |
| TS1606 | launch config or resources invalid (reserved) |
| TS1607 | spec emulator: native approximate op, no spec bits |
| TS1608 | type error: implicit narrowing or an OCP / FNUZ mixup |
| TS1609 | invalid reduction tree |
| TS1610 | Lumen requested but the kernel (or one call signature) runs on Triton |
| TS1611 | device bits differ from the spec emulator (reserved for the runtime spec check) |
| TS1612 | AMD ISA sieve: a Kiln code object holds an instruction or a mode the program did not ask for (section 13) |
| TS1613 | the pinned ROCm LLVM for Kiln is missing, a different version, or a compile step failed (section 13) |

## 9. Not covered yet

Prefill attention is stage E3 (decode attention is section 12); contractions cover float16, bfloat16 (section 10) and float32 (section 11) 2D operands. Kernels with log,
tanh, erf, cos, sin or expm1 (Triton calls libdevice; Lumen needs its own implementations, which
will not be bitwise equal and need their own declared class), order free sums, round once math,
compiled in checks, float64 islands, the conv and window shapes, strided lane axes and AMD /
Metal targets stay on their current backends.

## 10. E2: the contraction backend

Code: `gemm.py` (generator, pinned ptxas, launch, spec), `gemm_validate.py` (validator).

```
from truestar import lumen
c = lumen.matmul(a, b)                    # a [M, K], b [K, N], float16 or bfloat16 on CUDA
c = lumen.matmul(x, w, b_layout="nk")     # w [N, K]: x @ w.T (a linear layer)
c = lumen.matmul(a, b, out_dtype="float32")   # keep the float32 accumulator
```

Opt in only: nothing in the executor or `torch.matmul` routes here (tested). Requirements:
2D operands with a contiguous last axis, row strides a multiple of 8 elements, 16 byte aligned
bases, K and N multiples of 8; anything else raises TS1600. TF32 operands are not built.

**Declared order** (`gemm.ORDER`, `mma_chain(kstep=16, k=ascending, init=+0, pad=zeros,
split_k=1)`): every output is +0.0 followed by ceil(K/16) mma.sync m16n8k16 steps in ascending
k, the instruction's k index equal to the logical offset inside the step, K padded with exact
zeros (the ragged last tile skips the steps past K with a uniform branch, so every schedule runs
exactly ceil(K/16) steps). The order names no schedule parameter: BM, BN, BK, the warp grid, the
pipeline depth, the swizzle and the block raster cannot change a bit, so tuning over them is free.
The instruction's internal sum is the arch's native model (section 4): fdpa(8, 24) on sm_80, 86,
89 and fdpa(16, 25) on sm_90, 100, 120; the record lists the chips with identical bits.

**Kernel.** cp.async.cg 16 byte copies (zero filling src size for rows past M or N and chunks
past K) into a `stages` deep ring of shared tiles with an XOR swizzle (16 byte chunk XOR row & 7
for rows of 128 bytes or more, XOR (row >> 1) & 3 for 64 byte rows); ldmatrix.x4 fragments
(.trans for a kn B); mma.sync row.col f32 accumulators; cvt.rn.f16x2 / bf16x2 epilogue (or
float32 stores); grouped block raster (8 block rows). The only float ops in the PTX are mma.sync
and the cvt.rn epilogue. ptxas is the copy bundled with Triton (12.8.93 here; `TRUESTAR_PTXAS`
overrides), run with `-O3 --fmad=false`; a register spill fails the compile (TS1605). Its version
is in the compile record and the module cache key; the driver JIT is used only without any ptxas
and the record says so.

**Validator** (`gemm_validate.check`, run on every compile, 0.06 to 0.24 s): the PTX of one CTA
runs symbolically with M = BM - 1, N = BN, K = BK * (stages + 1) - 8 (ragged rows and K,
prologue, steady state, drain, tail). cp.async source addresses are decoded by the validator from
the declared layout into operand leaves; shared memory follows the cp.async group and barrier
epoch semantics (read before wait, write after read in one epoch and cross thread reads without
a barrier are errors); ldmatrix and mma use the PTX fragment layouts. Each output must be stored
once, inside the bounds, through the declared rounding, and its chain must equal ORDER. Seeded
miscompiles it rejects (tests/test_lumen_gemm.py): swapped k steps, one stage less of wait,
no barrier, an operand address off by one chunk, a float add, a nonzero accumulator init, the
wrong mma type, no bounds predicate on stores, no zero fill, a dropped mma.

**Correctness results** (2026-11-27): device bits equal the CPU spec (`gemm.spec`,
`mma.emulate_chain` under the native model) for all 6 default schedules x float16 / bfloat16 x
kn / nk x float16 / float32 outputs x 5 shapes (including M = 1, ragged M, N, K) on the RTX
5070 Ti (sm_120) and on a Modal L4 (sm_89); every schedule gives the same bits; repeated runs are
bitwise identical; the float32 accumulator is within ceil(K/16) * 2^-21 * (|A| |B|) of the
float64 product and the float16 / bfloat16 output's relative error against float64 equals
cuBLAS's (K = 8192). Tests: `tests/test_lumen_gemm.py` (CPU, 46), `tests/test_lumen_gemm_gpu.py`
(GPU, 13); on the L4 both files: 59 passed.

**Speed: pending.** The Modal budget ran out before a valid run finished (one L4 run hit the
function timeout while torch.compile max-autotune tuned every shape; nothing was returned), and
the PC GPU was 98 to 99% busy with other agents, so the PC timings in
`results/lumen_e2/bench_rtx5070ti_contended_INVALID_timings.log` are not valid. A quick
provisional look on the shared 5070 Ti (3 rounds, not a valid median) put tuned Lumen at about
cuBLAS parity at 1024^3 (28.9 us against 29.0 us) and at M = 16 decode with N = 11008, K = 4096
(114 against 116 us), and at 0.90x cuBLAS for N = 4096, K = 11008. The benchmark to run in a
quiet window (baselines: cuBLAS through torch.matmul, torch.compile max-autotune on 7
representative shapes or all with `--compile-all`, and an autotuned Triton matmul; Lumen tuned
over 15 schedules that are checked bitwise equal; float64 errors and spec bits per case):

```
python <gpu_lock_wrapper> -- \
  env PYTHONPATH=src python scripts/bench_lumen_gemm.py \
  --rounds 20 --peak-gbs 896 --peak-tflops 176
```

## 11. E2 float32: strict SGEMM, TF32 and the fused epilogue

Code: `gemm_f32.py` (generators, launch, spec), `gemm.py` (`_Frame`: the parameters, block raster
and cp.async pipeline now shared by every Lumen GEMM; the half precision PTX is byte identical to
before the refactor), `gemm_validate.py` (`check32`).

```
from truestar import lumen
c = lumen.matmul(a, b)                                       # float32: strict IEEE
c = lumen.matmul(x, w, b_layout="nk", bias=bv, relu=True)    # relu(x @ w.T + bv), one kernel
c = lumen.matmul(a, b, residual=r)                           # a @ b + r
c = lumen.matmul(a, b, precision="tf32")                     # TF32, only when named
```

Requirements: 2D float32 CUDA operands with a contiguous last axis, row strides a multiple of 4
elements, 16 byte aligned bases, K and N multiples of 4; anything else raises TS1600.

**Why Triton's strict float32 is slow, and what this kernel does about it.** Without TF32 a
`tl.dot` runs on the FMA units from a generic block layout. The Lumen SGEMM gives every thread a
TM x TN register block (8 x 8 by default) over interleaved rows and columns (rows ty + GY i,
columns tx + GX j), so a warp's shared reads are one broadcast vector load per A row and 32
consecutive words per B element (no bank conflicts), its stores are coalesced, and each loaded
value feeds 8 FMAs. Shared tiles are filled by cp.async into a double buffered ring (`stages`,
2 by default); the A tile and an nk B tile use the XOR swizzle of section 10, a kn B tile the
plain layout (its reads are already conflict free).

**The strict order and why it is an FMA chain** (`ORDER_FMA`, `fma_chain(k=ascending, init=+0,
pad=none, split_k=1)`): every output is +0.0 followed by exactly K `fma.rn.f32` steps in
ascending k. The checker's strict float32 model (TOLERANCE.md) is the running sums of a
sequential order with one rounding per term, which a sequential chain meets by construction; the
exact FMA rounds each term once instead of twice (product, then sum), so it is inside the model
and never looser than the non fused chain. The existing Triton strict contraction is an FMA chain
too (`lower.kn_weights`). What matters for determinism is that fusion is declared, not decided by
an assembler: the kernel has no bare multiply or add (every FMA is written as `fma.rn.f32`, the
epilogue adds as `add.rn.f32`), ptxas runs with `--fmad=false`, and the validator rejects any
float op outside a whitelist. The bits are those of `mma.IeeeFmaChain` on every IEEE device and
do not depend on M, N, the batch a row sits in, or any schedule parameter.

**TF32** (`ORDER_TF32`, `mma_chain(kstep=8, k=ascending, init=+0, pad=zeros, split_k=1,
operand=tf32_rz)`): one `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` per 8 k, K padded
with exact zeros to a multiple of 8, fragments read word by word from the swizzled tiles (a kn B
uses the `p4` swizzle: its fragment reads 4 consecutive k rows at two adjacent chunks). The
tensor core drops the low 13 fraction bits of each operand (round toward zero, BIAS.md); the
spec does the same and then applies the arch's native tf32 model (fdpa of width 4 on sm_80 to
sm_89, 8 on sm_90 and newer). TF32 is the checker's TF32 policy, not strict float32: it is never
chosen for a caller that did not name it, and a TF32 result fails the strict check (tested).

**Epilogue** (`gemm_f32.Epilogue`): out = relu((acc + bias[j]) + res[i, j]), each present step
in that order, on the float32 accumulator before the store. Adds are `add.rn.f32`; relu is
`x <= 0 ? +0.0 : x`, so a NaN stays a NaN and -0.0 becomes +0.0. Pointwise, so the accumulation
order is untouched. These are the forms of the library slot (`kernel/library.py`: plain, bias,
bias and relu, residual, residual and bias, and GELU of (acc + bias)).

**GELU** (`Epilogue(gelu=True)`, `GELU_FUNC`): `gelu_tanh(x) = x / (1 + exp(-2u))`, u = sqrt(2/pi)
(x + 0.044715 x^3), which is 0.5 x (1 + tanh(u)), as a fixed PTX function of IEEE operations only
(fma.rn, mul.rn, add.rn, div.rn, rint; Cody and Waite reduction, a degree 7 polynomial fitted for
exp on |r| <= 0.354): the same bits on every IEEE device, replayed on the CPU by
`gelu_tanh_spec` (with an exact float32 fma, `fma32`). Error: at most 1.6 ulp of |x| over [-9, 9],
under 2 ulp of the result for x > 0.5. The validator checks the call (applied once, after bias and
residual) and that the function after the kernel is exactly `GELU_FUNC`.

**v2 body, A stored [K, M], autotune**. The v2 schedule pads shared rows by 4 words
instead of swizzling them, so every shared read is one v4 load at a fixed offset from one base
register (no address arithmetic in the k loop); 179 registers for 128 x 128 x 16 against 231 for
v1. An A stored [K, M] (a transposed view, the dy.T of a weight gradient) is read in place
(`a_layout="km"`, M a multiple of 4). The first call of a shape times the schedules of `AUTO` and
keeps the fastest for the process (`TRUESTAR_TUNE=off`: the untimed `default_v2`); a schedule
only, never the bits.

**The split order of an A stored [K, M]** (`SPLIT_KM = 256`, `order_of`): for K > 256, K is cut
into chunks of 256 always, whatever M, N, K, the batch or the schedule; each chunk is the strict
FMA chain from +0.0 over its k ascending, written to a workspace [S][M][N] in one launch (chunk =
ctaid.y), and a second kernel adds the partials left to right, p0 + p1 + ..., then applies the
epilogue. The CPU spec replays it (`spec(..., a_layout="km")`). The chunk kernel's validator runs
chunk 0 and a ragged chunk 1 at every compile; the combine kernel has its own validator
(`gemm_validate.check_combine`, every compile): each thread runs the PTX on its own program
counter, and every C[i, j] must be stored once as the declared epilogue of ((W0 + W1) + ...) +
W[S - 1], each partial read from its own slab (seeded miscompiles it rejects: the other add
order, slab 0 twice, a slab skipped, a dropped bias add, no bounds branch, a float op outside the
whitelist, an undeclared relu or GELU).

**The same split order for small M, off by default** (`TRUESTAR_LUMEN_SPLIT_SMALL_M=on`,
`split_count`): a product of 9 to 128 rows (`SPLIT_SMALL_MIN`, `SPLIT_SMALL_MAX`) and at most 131072
outputs (`SPLIT_SMALL_OUT`, M x N) with A stored [M, K] and K > 256 takes the split order above,
chunks of 256 and the left to right combine, with the same chunk kernel, combine kernel, validators
and CPU spec. Whether a product splits, and into how many chunks (ceil(K / 256)), depends on M, N,
K, the layout of A and the switch only: never on the schedule, the device, its SM count, the
occupancy or the launch mode (eager or graphed), so its bits are the same run to run and at every
launch config. The output bound keeps a product that already fills the GPU with blocks (the decode
product 16 x 11008 x 4096) on the plain chain. It is not batch invariant across the bounds: a row of
a 64 row product and the same row inside a 4096 row product take different orders, so their bits
differ (within the range a row has the same bits whatever the other rows). Why: with one chain over
all of K such a product holds about 920 outputs per SM on the L40S, so either 4 warps per SM (one
per scheduler, bound by the latency of the shared loads) or more warps with fewer outputs each
(bound by shared memory); the chunks give it ceil(K / 256) times the blocks. Off, nothing changes.
On, these products take other bits than the plain chain (each chunk sum is rounded, then the sums
are added), so a row's bits then depend on the batch size; the default stays off so every
product stays batch invariant (measurements in the 0.6 lane notes, M13).

**The split order at every M, off by default** (`TRUESTAR_LUMEN_SPLIT_ALL_M=on`, option B): every
strict product with K > 256, whatever M or N, takes the split order above, so a row's bits do not
depend on the batch. Two kernels compute it with the same bits. The register chunk kernel
(`generate(..., rchunk=256)`, strict bodies v1 and v2) keeps a second set of accumulators: after
every 256 k the chain in the accumulators, started at +0.0, is moved (the first chunk) or added
(`add.rn.f32`, every later chunk) into the second set and the accumulators restart at +0.0; after
the loop a last chunk shorter than 256 is added the same way, then the epilogue. Its validator
(`check32(..., rchunk=256)`, at K below one chunk, at one chunk, and at two chunks plus a ragged
third) requires every stored value to be ((p0 + p1) + ...) + p[S - 1] under the declared epilogue,
each p[c] the strict chain over its k from +0.0. The parallel form is the chunk kernel and the
combine kernel above. `split_parallel` picks the form: a small product (9 to 128 rows, at most
131072 outputs) captured in a CUDA graph runs in parallel (more blocks, and the graph removes the
second launch's cost), every other launch in registers. Since both forms give the same bits, the
choice may follow the launch without changing a result.

**Routing.** By default (since Lumen's float32 GEMM became the default, no switch) `library.run` computes a library form on
the Lumen kernel when the operands fit: strict unless PyTorch's float32 matmul precision is TF32
at the call, which the callers have already matched to the precision the kernel was compiled for.
Which side runs is a fixed rule, never a timing (since 2026-12-03): Lumen whenever it
takes the operands (`library.covers`, from `gemm_f32.takes`: shapes, strides and dtypes; a base off
the 16 byte alignment is copied to an aligned place), the Triton launch otherwise. The two sides
give other bits, so until then the timed duel, whose winner the tune cache kept, made a program's
bits follow its cache: the B64 MLP ran Triton on an RTX 5070 Ti after a codegen bump and Lumen on
an RTX 5060, both sm_120. The schedule Lumen's own autotune picks is timed, and every schedule has
the declared order's bits (tests/test_lumen_gemm_f32_gpu.py).
The fused head and loss (compiler/fused_ce.py) run their three strict float32 products on Lumen
too. The cuBLAS call (TRUESTAR_LIBRARY) is removed. The first call float64 verification is
unchanged. Not done yet: letting deterministic programs take this route (their order is Triton's
pinned one).

**Validator** (`gemm_validate.check32`, every compile, 0.03 to 0.25 s): the symbolic run of
section 10 with 4 byte cells, M = BM - 1, N = BN, K = BK * (stages + 1) - 4. Added semantics:
`ld.shared` (scalar and v4) with the same cp.async group and barrier epoch rules as ldmatrix;
`fma.rn.f32` as a chain step of one product; the m16n8k8 tf32 fragment layout; bias and residual
loads decoded from their addresses; the epilogue as an expression that must equal the declared
one exactly. Each output must be stored once, inside the bounds, as the declared epilogue of a
chain that equals the declared order. Seeded miscompiles it rejects (tests): swapped k steps or
fragment rows, one stage less of wait, no barrier, an operand address off by one element, an
unrounded FMA, an FMA split into multiply and add, a float add, a nonzero accumulator init, no
bounds predicate, no zero fill, a dropped step, a dropped bias add, a relu that selects another
value or is written as max (which would turn a NaN into 0), the wrong MMA, an epilogue step the
caller did not declare. It also found a real bug while this was built: a schedule whose tile has
fewer chunks than the block has threads issues zero filling copies that race with the chunk's
owner; such schedules are now refused with the reason (TS1600).

**Schedules** (`SCONFIGS`, `TCONFIGS`) are chosen from the layout and the register budget (the
8 x 8 block with BK = 16 uses 231 to 254 of 255 registers, no spill; 8 x 8 with BK = 32 spills
and is not offered). The strict default is now the v2 autotune above (AUTO, measured 2026-11-29); SCONFIGS keeps the v1 schedules for the tests.

**Results** (RTX 5070 Ti, clock locked at 2400 MHz, exclusive GPU lock, commit a39469e, 2026-11-29,
interleaved rounds with truestar_bench_stop, cuBLAS float32 with TF32 off as the baseline; ratio =
cuBLAS time / Lumen time, above 1 Lumen is faster; every Lumen output passed the float64 check and
reran bitwise; full table in reports/gemm32.md). Program rows (scripts/bench_library_flip.py at
a39469e, 25 rounds): float32 MLP forward 1.004x (1.0987 against 1.1033 ms), small Llama training
step 1.010x (2.5855 against 2.6102 ms). GEMM rows: 16 of 26 at 1.0x or better (0.69x to 1.48x);
behind on the smallest squares (256: 0.69x, 0.82x), the 2048 x 256 x 256 kn row (0.88x), the
three weight gradient rows (0.81x, 0.98x, 0.98x), the MLP 512 x 1024 x 4096 bias row (0.95x),
one GELU row (0.97x) and the 2048 and 4096 kn squares (0.96x, 0.93x).

## 12. E3 decode attention

Code: `decode.py` (generator, chunk rule, launch, the router), `decode_validate.py` (validator).
Tests: `tests/test_lumen_decode.py`.

```
from truestar.lumen import decode
o = decode.attention(q, k, v)       # q [*B, R, D], k and v [*B, N, D]; R <= 16, D 64 or 128
```

**Shape.** One program (CTA, 4 warps) owns one KV head of one batch entry and one chunk of
keys. Every query row that reads that KV head (the query heads of grouped query attention times
the query positions, at most 16 rows) is a row of one m16n8k16 tile, so a head's keys and values
are read once for all its query heads. The q fragments are loaded straight from global memory into
registers; each warp stages its own key groups (16 keys of K and V) through its own cp.async ring
of swizzled shared tiles, so the inner loop has no CTA barrier, only the warp's own.

**Declared order** (`order_text`, the module docstring has every step):

1. chunks of C = kv_chunk(N) keys, a multiple of 64, about 4 chunks per head up to 2048 keys and
   about 16 above (split_parts, chosen from a sweep, see below); C depends on N only, never on
   the batch, the head count, the SM count or the mode;
2. inside a chunk, 16 key groups dealt to the 4 warps round robin; per warp an online softmax in
   ascending group order: s = fl(dot * fl(scale * log2 e)) with dot the mma chain over the head
   dim, masked keys -inf, m' = max(m, s), a = ex2(m - m'), p = ex2(s - m'),
   l = fma(l, a, ((p0 + p1) + p2) + p3) per lane, acc = acc * a + mma(cvt.rn(p), v); the 4
   lane sums of a row as (l0 + l1) + (l2 + l3);
3. warps combined in warp order 0 to 3 (M = max, weights ex2(m_w - M), fma chains from +0);
4. chunks combined the same way in chunk order 0 to S - 1 by the program that finishes last (an
   atomic ticket elects it and resets the ticket; the order never depends on which one it is);
5. o = cvt.rn(div.rn(O, L)).

Exponentials are ex2.approx.f32 (no ftz), a native approximation named as such; every other float
op rounds explicitly and ptxas runs with --fmad=false. The warp count is pinned per head dim
(`CONFIGS`) because it is part of the order; the ring depth is a schedule parameter. So a row's
bits depend on its own q row, its head's K and V, N, D, the dtype and the arch only: run to run,
alone or batched, with any number of other query rows in the tile, and in a CUDA graph.

**Validator** (`decode_validate.check`, every compile, about 1.5 s at D 64 and 3 s at D 128 on
the PC CPU): the PTX of the launch runs symbolically, every thread with its own program counter;
shfl, ldmatrix, mma and bar.warp.sync run only when the whole warp stands on the same instruction,
bar.sync only when the whole CTA does. q, k and v addresses are decoded from the declared padded
layout into leaves (a zero filling copy gives ZERO), the workspace is a symbolic store and the
tickets are integers. Shared memory follows the cp.async group rules and barrier visibility. The
launch is 3 chunks with a ragged last one, warps with several steps and warps with none, a
batch index of 1 out of 2, R rows over T positions; it runs with the programs in ascending and
in descending order, both must give the same expression for every output, and that must equal
the declared order rebuilt by `expected` without the generator. Canonical forms: add and mul
commute, fma commutes its two factors, max is an order free set (exact except for the sign of a
zero maximum). Seeded miscompiles it rejects (tests): no warp barrier, one stage less of wait,
no accumulator rescale, a masked key kept, a wrong shuffle partner, the swizzle dropped on the
copy, merge weights swapped, no ticket reset, an unrounded add, a flush to zero exponential.
Not checked: the memory fences around the ticket (membar.gl is accepted, not modelled), and the
native rounding inside mma and ex2 (named, not emulated: there are no spec bits, as for TS1607).

**Routing.** `TRUESTAR_LUMEN_DECODE=1` (or `TRUESTAR_LUMEN=1`): `kernel.compile` hands a Triton
attention kernel to `route_decode`; when `decode_form` accepts the plan (one softmax term, score =
dot times a positive constant, no masks, plain view loads, one float16 or bfloat16 dtype, head
dim 64 or 128, at most 16 rows, at most 3 batch axes and one folded axis), its launches run on
Lumen. A call signature the layout rules refuse (unaligned base, a key row stride that is not a
multiple of 8 elements, a strided head dim) stays on Triton with warning TS1610. Truestar's
first call float64 check runs on the Lumen output under its own key (a Triton verification of the
same kernel never stands in for it; tested by feeding Lumen a wrong scale, which the check
refuses). The workspace and tickets are allocated per signature outside graph capture and never
resized, so a captured graph keeps valid pointers.

**Correctness results** (RTX 5070 Ti, 2026-11-28): float64 relative error 2.2e-03 to 3.6e-03 in
bfloat16 and 2.6e-04 to 4.7e-04 in float16 over 28 cases (head dim 64 and 128, 1 to 16384 keys,
batch 1 to 8, 1 to 16 rows), the same level as cuDNN SDPA on the same inputs; peaked scores into
NaN filled outputs, rows written only where asked, interleaved shapes over 50 rounds, views and
partial caches; bitwise run to run, alone against batched, one row against the full tile, and
graph replay against the ordinary call. The compiled SDPA decode program routes to Lumen (one
launch per call, counted) and gives the same bits as the explicit call.

**Speed (final, 2026-11-29).** RTX 5070 Ti, idle, SM clock locked at 2392 MHz, under the GPU lock;
Lumen frozen at the sweep commit, the Triton entrant (cd892397) from its committed tree,
back to back in each lock hold; `scripts/bench_decode_gap.py --what attn --rounds 7 --samples 3
--warm 0.5` per dtype and batch (21 samples per side, interleaved, shuffled). Median microseconds,
ratio to the graphed cuDNN SDPA of the same process (above 1 is faster than SDPA); a tie is within
3 percent.

| case | Triton gapdecode | Lumen | Triton entrant | graphed SDPA | max autotune | winner |
|---|---|---|---|---|---|---|
| bf16 B1 N1024 | 27.2 (0.34x) | 15.6 (0.59x) | 15.1 (0.61x) | 9.2 | 35.3 | Triton |
| bf16 B1 N2048 | 15.2 (0.58x) | 18.3 (0.48x) | 15.3 (0.59x) | 8.8 | 41.8 | Triton |
| bf16 B1 N4096 | 16.8 (0.73x) | 16.4 (0.75x) | 16.8 (0.73x) | 12.3 | 56.0 | tie |
| bf16 B1 N8192 | 19.8 (0.76x) | 20.6 (0.74x) | 20.0 (0.75x) | 15.2 | 85.3 | tie |
| bf16 B1 N16384 | 25.2 (0.81x) | 21.2 (0.97x) | 25.4 (0.81x) | 20.5 | 192.4 | Lumen |
| bf16 B8 N1024 | 27.4 (0.53x) | 19.8 (0.74x) | 20.0 (0.72x) | 14.5 | 55.9 | tie |
| bf16 B8 N2048 | 23.4 (0.88x) | 25.5 (0.81x) | 29.5 (0.70x) | 20.5 | 161.8 | Lumen |
| bf16 B8 N4096 | 95.1 (0.95x) | 101.0 (0.90x) | 97.7 (0.93x) | 90.8 | 362.5 | Triton |
| bf16 B8 N8192 | 179.3 (0.98x) | 186.4 (0.94x) | 179.3 (0.98x) | 176.1 | 722.3 | Triton |
| bf16 B8 N16384 | 347.2 (0.99x) | 353.6 (0.97x) | 347.4 (0.99x) | 344.4 | 1450.4 | tie |
| fp16 B1 N1024 | 27.5 (0.36x) | 19.8 (0.49x) | 16.3 (0.57x) | 9.8 | 38.7 | Triton |
| fp16 B1 N2048 | 17.7 (0.52x) | 18.7 (0.49x) | 17.9 (0.51x) | 9.1 | 40.0 | Triton |
| fp16 B1 N4096 | 17.8 (0.70x) | 18.8 (0.66x) | 21.2 (0.59x) | 12.4 | 51.6 | Lumen |
| fp16 B1 N8192 | 21.1 (0.71x) | 20.0 (0.75x) | 21.0 (0.74x) | 15.0 | 86.4 | tie |
| fp16 B1 N16384 | 25.6 (0.80x) | 21.9 (0.94x) | 25.4 (0.81x) | 20.5 | 202.9 | Lumen |
| fp16 B8 N1024 | 27.5 (0.58x) | 20.6 (0.77x) | 18.9 (0.81x) | 15.8 | 56.8 | Triton |
| fp16 B8 N2048 | 23.4 (0.88x) | 25.6 (0.81x) | 29.4 (0.70x) | 20.7 | 163.0 | Lumen |
| fp16 B8 N4096 | 96.4 (0.95x) | 101.8 (0.90x) | 98.8 (0.92x) | 91.3 | 361.7 | tie |
| fp16 B8 N8192 | 180.8 (0.98x) | 189.1 (0.93x) | 182.2 (0.97x) | 176.6 | 740.7 | Triton |
| fp16 B8 N16384 | 352.7 (0.98x) | 358.5 (0.97x) | 355.4 (0.97x) | 346.2 | 1503.2 | tie |

Float64 error on every side is at the level of cuDNN SDPA (bfloat16 2.2e-03 to 3.9e-03, float16
2.7e-04 to 4.9e-04); both entrants are bitwise equal run to run and under graph replay on all 20
rows. Neither beats graphed SDPA; both beat max autotune by 2.3x to 7.6x. At batch 1 the time is
mostly the call path, not the kernel: in raw single launch graphs (no Truestar wrapper) Lumen is
at SDPA level (10.0 against 9.5 us at 1024 keys, 12.3 against 12.5 at 4096, 20.2 against 20.6 at
16384), while a one kernel graph alone costs about 6 us.

The chunk rule (split_parts) came from a sweep over 4, 8, 16, 32 chunks, 1, 2, 4 warps and 2 to 4
stages on 1024, 4096 and 16384 keys, checked on held out 1536, 3072 and 6144 keys (geomean against
SDPA 0.888x against 0.866x for a flat 16). Batch 1 wants many chunks and batch 8 few; a rule of N
alone cannot serve both between 3072 and 4096 keys.

**Decision (2026-11-29):** the Triton decode attention stays the default; Lumen decode is opt in.
No split route by context length: it would help one size and hurt another, and any route must
depend on N only. Revisit after the call path floor is fixed. Not built: TMA staging (the copies
are cp.async), a PDL edge to the next kernel.

## 13. AMD P0: Kiln and Sieve (CPU only, nothing runs on an AMD GPU yet)

`truestar.lumen.amd` is opt in; no NVIDIA or CPU path imports it.

| module | what |
|---|---|
| `amd/kiln.py` | tile program (pointwise, single pass and looped row reductions) to AMDGPU LLVM IR text, for gfx942, gfx950, gfx1100, gfx1103, gfx1200, gfx1201 |
| `amd/sieve.py` | the checks: IR rules, ISA rules per target family, kernel descriptor mode bits (TS1612) |
| `amd/toolchain.py` | the pinned ROCm LLVM (ROCm 10.2.0, `amdrocm-llvm10.2` 10.2.0-2, AMD LLVM 24.0.0git bdc35841c97f) and one build (TS1613) |
| `amd/elfread.py` | ELF64 reader: symbols and the 64 byte kernel descriptors |
| `amd/irsim.py` | lockstep CPU interpreter of the emitted IR, used by the tests |
| `amd/corpus.py` | the case set (22 programs, with the layer norm family), the launch record, the device rule spec, the corpus build, the rebuild compare and the device check |
| `amd/hip.py` | ctypes loader: `hipModuleLoadData` of a raw code object, `hipModuleLaunchKernel` with a kernel parameter array (TS1613 on a missing runtime or a failed call) |

Kiln keeps the PTX generator's schedule, thread map and reduction tree (`TileSchedule.tree()`), so
one program declares one order on both vendors. Groups of 32 work items stand for warps whatever the
wave size, and lane moves are integer `ds_bpermute` calls inside an aligned group of 32, so wave32 and
wave64 compute the same tree. The text carries no fast math flag, no `!fpmath`, no `llvm.fmuladd`:
an fma node is an explicit `llvm.fma.f32`, division is `fdiv`, square root is `llvm.sqrt.f32`. Every
kernel pins `denormal_fpenv(ieee|ieee, float: ieee|ieee)` and, on GFX9 to GFX11, `"amdgpu-ieee"="true"`.
Native approximations (ex2, rsqrt, sqrt and division approximations) are refused with TS1601. max and
min follow the PTX max.NaN / min.NaN rule in compares and selects. Float16 and bfloat16 loads widen
and stores round to nearest even in integer arithmetic, so no `fpext` or `fptrunc` exists for the
backend to fold into a mixed source fma (it does fold both: `v_fma_mix_f32`, `v_fma_mixlo_f16`).

The ISA sieve denies approximations, unfused and legacy multiply adds, mixed precision fma, dot
products, matrix cores, atomics, mode register writes and narrowing conversions; permits fma forms,
the division expansion, `v_rcp_f32`, `v_sqrt_f32` and `v_rsq_f32` only beside the IR operation whose
correctly rounded expansion uses them (an fma form with only a division asked needs `v_div_fixup_f32`
in the same code object); and fails closed on any float mnemonic no rule lists. Scalar ALU float forms
of GFX12 take the vector rules.

### 13.1 The corpus and the device check (06-05 bring up)

`scripts/amd_corpus_build.py` (a Linux box with the pin) writes one folder: per case the input bit
patterns, the expected output bits (the spec emulator with the two device rules: PTX max.NaN and
min.NaN order signed zeros, a narrowed zero keeps its sign), the launch record (arguments in parameter
order, grid, work group size) and one code object per target (gfx1103, gfx942, gfx950, gfx1100), each
passed by every sieve layer and each target's IR interpreted by irsim in its wave size with the
expected bits. `manifest.json` holds every file's SHA256, the toolchain hashes and the commit.

`scripts/amd_corpus_check.py --corpus <dir>` runs on the AMD machine: it reads the processor from the
runtime, loads each case's code object through `hip.py`, launches it once and compares the device bits
with the stored ones (exit 0 only when every case is bitwise equal). With `--rebuild-with <bin>` it
needs no GPU: it rebuilds every stored IR text with another copy of the pinned LLVM and requires byte
identical code objects. The Windows tarball of the same release (`therock-dist-windows-gfx110X-all-10.2.0`,
`lib\llvm\bin\clang.exe`) carries the pinned commit bdc35841c97f, so this is the check that the pinned
toolchain runs on the Windows 780M box. Nothing in this section has run on an AMD GPU yet.

The layer norm family in the case set: layer norm (float32, bfloat16 out, float16 in and out, no affine,
looped rows of 777 and of 4100 elements, the length that is not a multiple of 16), and root mean square
norm (single, looped float16, bfloat16 out), all with the declared division and square root.
