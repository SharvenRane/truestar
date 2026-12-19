# GPU tests owed for the multi GPU booking

> **READY (box I, branch wt/fixI-04, 0.4 items 5 and 5b):** the section "Exact data parallel, round
> I_04" below is ready for the 4 GPU box. Run it from a clean detached worktree of wt/fixI-04 at the
> commit named there, in the order given; every command writes its result outside the tree.

Every test below is written and collected on a CPU box, where it skips with the reason
"owed: needs the multi GPU booking (OWED_GPU.md)". None of them has run on a GPU yet, so nothing on
this page is a result. The CPU half of each check passes today on gloo at 2, 3, 4 and 8 processes
(`tests/test_transport_bits.py`, see [docs/MIXED_VENDOR_ALLREDUCE.md](docs/MIXED_VENDOR_ALLREDUCE.md)).

Hardware keys used below:

* **2x NVIDIA**: one box with 2 or more NVIDIA GPUs, a CUDA build of torch with NCCL.
* **2x AMD**: one box with 2 or more AMD GPUs, a ROCm build of torch (its `nccl` backend is RCCL).
* **1 NVIDIA + 1 AMD**: two hosts, one GPU each, each with its own torch build, joined by a gloo
  process group over TCP (bytes staged through host memory).

Run every command from the repo root with the repo's interpreter. On a box with more than 2 GPUs the
parametrized tests also run at the full GPU count (`[N]`, N = `torch.cuda.device_count()`).

## Transport bit transparency and the integer all reduce

| test node id | proves | hardware |
|---|---|---|
| `tests/test_transport_gpu.py::test_device_identity_paths_are_bit_transparent[2]` | every identity path (all gather, all to all, broadcast from each source, send and recv between every ordered pair, int64 SUM and MAX, the bytes mode reduce) returns the sender's bytes unchanged on device buffers, for every payload of `check_bit_transparency` | 2x NVIDIA; again on 2x AMD |
| `tests/test_transport_gpu.py::test_device_bytes_mode_equals_native_mode[2]` | `exact_all_reduce` with `mode="bytes"` (the library moves bytes, Truestar adds) equals `mode="native"` (the library's int64 SUM or MAX) equals the exact Python integer result, on device buffers | 2x NVIDIA; again on 2x AMD |
| `tests/test_transport_gpu.py::test_device_staged_gloo_is_bit_transparent` | the byte path a mixed vendor job uses (device to host, gloo over TCP, host to device) is bit transparent on one vendor's GPUs | 2x NVIDIA; again on 2x AMD |
| `tests/test_transport_gpu.py::test_mixed_vendor_pair_is_bit_transparent` | the two ranks report different vendors; the staged gloo path passes `check_bit_transparency`; `exact_all_reduce` bytes mode equals the exact Python integer result across the vendor boundary | 1 NVIDIA + 1 AMD |
| `tests/test_transport_gpu.py::test_int64_all_reduce_throughput` | a measurement, no bound: median time of an all reduce of 2**24 int64 entries against 2**24 float32 entries, and of the int64 bytes mode, written to a JSON file | 2x NVIDIA; again on 2x AMD |

Commands:

```
# 2x NVIDIA, then the same line on 2x AMD
~/venv/bin/python -m pytest -q -p no:cacheprovider tests/test_transport_gpu.py -k "not mixed" -rs

# the throughput numbers, kept in a file named for the box
TRUESTAR_OWED_OUT=int64_throughput_$(hostname).json \
  ~/venv/bin/python -m pytest -q -s -p no:cacheprovider tests/test_transport_gpu.py -k throughput

# 1 NVIDIA + 1 AMD: run on both hosts at once, rank 0 on HOST0 (set GLOO_SOCKET_IFNAME if the
# hosts have more than one network interface)
TRUESTAR_MIXED_INIT=tcp://HOST0:29500 TRUESTAR_MIXED_RANK=0 TRUESTAR_MIXED_WORLD=2 \
  ~/venv/bin/python -m pytest -q -p no:cacheprovider tests/test_transport_gpu.py -k mixed
TRUESTAR_MIXED_INIT=tcp://HOST0:29500 TRUESTAR_MIXED_RANK=1 TRUESTAR_MIXED_WORLD=2 \
  ~/venv/bin/python -m pytest -q -p no:cacheprovider tests/test_transport_gpu.py -k mixed
```

What a pass or a fail means:

* **bit transparency, pass**: on that hardware, backend and torch build, each identity path returned
  every byte of every check payload unchanged, at the lengths in `DEFAULT_CHECK_SIZES` (0 to 65537
  bytes). It says nothing about other lengths, other library versions or other topologies.
* **bit transparency, fail**: TS1943 on every rank, naming the path, source, destination, length and
  the offset of the earliest differing byte. That transport must not carry the integer all reduce;
  record the message, the library version and the topology.
* **bytes equals native, pass**: the two modes gave the same int64 values as Python integers for the
  test's inputs. **Fail**: the assertion names trial, op and rank; a native mismatch with a bytes
  match points at the library's int64 reduction, a bytes mismatch points at a byte path (which the
  bit transparency test should then also fail).
* **mixed vendor, pass**: the staged gloo path between the two vendors moved the check payloads
  unchanged and the bytes mode sum matched Python integers. **Fail** "not a mixed vendor job": the two
  hosts run the same vendor, so the run proves nothing about the mixed case.
* **throughput**: passes when both all reduces complete; the JSON file holds the numbers. The risk
  named in the plan, that int64 NCCL and RCCL all reduce throughput is unmeasured, stays open until
  those files exist for both vendors. No number is claimed here.

## Exact data parallel training (lead adds)

| test node id | proves | hardware |
|---|---|---|
| `tests/test_exact_dp_gpu.py::test_gpu_ranks_equal_single_gpu[bytes-2]` and `[native-2]` (and `[*-N]` at the box's GPU count when it divides 8) | `ExactDataParallel` with the model on the GPU and `TorchDistTransport(device="cuda")` over NCCL or RCCL gives, after 3 AdamW steps with dropout, the loss, gradient and parameter bits of the same trainer at W = 1 on cuda:0 | 2x NVIDIA; again on 2x AMD |
| `tests/test_exact_dp_gpu.py::test_gpu_resume_at_another_world_size` | 2 steps at W = 2 on GPUs, a checkpoint, 1 more step at W = 1 equals 3 uninterrupted W = 1 steps | 2x NVIDIA; again on 2x AMD |

Command (2x NVIDIA, then 2x AMD):

```
~/venv/bin/python -m pytest -q -p no:cacheprovider tests/test_exact_dp_gpu.py -rs
```

A pass means the CPU result of `tests/test_exact_dp.py` (G4 and G5 in docs/DISTRIBUTED.md) also holds
for that GPU type, backend and torch build; it says nothing across vendors (the unit gradients are
float work on each vendor's kernels, which Truestar's cross vendor mode would have to make equal
beforehand). A fail names the rank; run the transport tests above on the same box to tell a byte path
fault from a float kernel that differs between processes.
## Exact data parallel, round I_04 (device fingerprint and the int32 grid)

Two levers on the gap to DDP seen in a 4 A10G dev run (result file not published), both
with the same bits at every W, checked on the CPU over gloo (tests/test_fingerprint_replica.py,
tests/test_int32_grid.py):

* `replica_check="fingerprint"` (bench suffix `_fp`): the per step replica check on the device instead
  of a host copy and CPU sha256 (about 245 ms per step for 135 MB on A10G, the cost of every "check
  every step" row).
* `grid="int32"` (bench suffix `_i32`, before `_fp` and `_cta`): the gradient sum moves int32, 4 bytes
  per entry like DDP's float32, instead of int64 (W = 4, one unit per rank) or the float32 exchange
  (W = 2, 1.5x DDP's bytes). A coarser grid, docs/DISTRIBUTED.md G8.

| test node id | proves | hardware |
|---|---|---|
| `tests/test_grid_fp_gpu.py::test_triton_lanes_on_cuda_equal_the_cpu_lanes` | the fingerprint kernel on CUDA (atomics, any program order) gives the CPU torch lanes and the Python definition, 7 dtypes, lengths up to 2**22 + 5 | 1 NVIDIA |
| `tests/test_grid_fp_gpu.py::test_a_models_fingerprint_on_the_gpu_equals_its_fingerprint_on_the_cpu` | a model's fingerprint is the same on cuda:0 and on the CPU, and one ulp moves it | 1 NVIDIA |
| `tests/test_grid_fp_gpu.py::test_the_fingerprint_check_on_cuda_trains_the_bits_of_the_sha256_check` | on cuda:0 both replica checks train the same bits, both grids | 1 NVIDIA |
| `tests/test_grid_fp_gpu.py::test_grid_kernels_with_int32_shifts_equal_the_cpu_reference` | the padded grid's Triton kernels with int32 shifts give the CPU integers; 256 units at the block maxima fit int32 | 1 NVIDIA |
| `tests/test_grid_fp_gpu.py::test_int32_grid_on_gpu_ranks_equals_one_gpu` | `grid="int32"` at W = 2 and 4 over NCCL, flat and overlapped, each replica check, equals the W = 1 run on cuda:0 | 4x NVIDIA |
| `tests/test_grid_fp_gpu.py::test_overlapped_int32_sum_on_the_bench_model_equals_the_flat_int32_sum` | on the 33.7M bench GPT, with the fingerprint check, the overlapped int32 sum gives the flat int32 sum's fingerprint at W = 2 and 4 | 4x NVIDIA |

Commands (4x A10G box, repo at the commit of this section, Triton installed with torch):

```
# 1. the GPU tests, then box P's GPU files again (nothing in them may change)
~/venv/bin/python -m pytest -q -p no:cacheprovider tests/test_grid_fp_gpu.py tests/test_exact_dp_gpu.py -rs

# 2. one hash over 50 steps at W = 1, 2, 4 (flat, bytes, overlap, resume) per new variant; exit 0 = one hash
PYTHONPATH=src ~/venv/bin/python scripts/dist_proof.py --json /tmp/dist_proof_i04_fp.json --steps 50 --every 10 --units 4 --replica-check fingerprint
PYTHONPATH=src ~/venv/bin/python scripts/dist_proof.py --json /tmp/dist_proof_i04_i32.json --steps 50 --every 10 --units 4 --grid int32 --no-ddp
PYTHONPATH=src ~/venv/bin/python scripts/dist_proof.py --json /tmp/dist_proof_i04_i32_u8.json --steps 50 --every 10 --units 8 --grid int32 --replica-check fingerprint --no-ddp
```

The fingerprint run must give box P's int64 hash for the same `--units` (the check does not change the
bits); the int32 runs give one hash of their own.

```
# 3. the tournament, QUOTABLE through bench_run (clean detached worktree, result outside the tree)
sudo nvidia-smi -lgc 1410,1410
TRUESTAR_BENCH_CLOCK_LOCK_MHZ=1410 PYTHONPATH=src ~/venv/bin/python scripts/bench_run.py \
  --result /tmp/dist_scaling_a10g_i04.json -- scripts/bench_dist_scaling.py --worlds 1,2,4 \
  --sides ddp,ddp_cta1,fsdp,truestar_u4_ovl_c50_cta1,truestar_u4_ovl_c1_cta1,truestar_u4_ovl_c1_fp_cta1,truestar_u4_ovl_c50_i32_cta1,truestar_u4_ovl_c1_i32_fp_cta1,truestar_u4_ovl_c1_i32_fp
PYTHONPATH=src ~/venv/bin/python scripts/benchspec.py --check /tmp/dist_scaling_a10g_i04.json
sudo nvidia-smi -rgc
```

What to read. Every Truestar side at every W must report one `bits` hash per grid: the int64 sides the
box P hash (e3f570df... after 2 steps), the `_i32` sides one hash of their own at W = 1, 2 and 4. A
second hash on any side is a failure, whatever its speed. Speed is reported against `ddp_cta1` (the
stronger baseline) and against `ddp`; the target is 1.0x `ddp_cta1` or better at W = 4, and 1.15x for a
win. `truestar_u4_ovl_c1_cta1` against `truestar_u4_ovl_c1_fp_cta1` isolates the fingerprint, and
`truestar_u4_ovl_c50_cta1` against `truestar_u4_ovl_c50_i32_cta1` isolates the int32 wire.

# GPU tests owed by wt/v04-gemmcheck (plan item 3, projection checks)

Box F has no GPU, so these were written with the repo's skip markers and skipped here. Run each on a
CUDA box with Triton and record the result in the PR.

| test | what it proves | what to record |
|---|---|---|
| `tests/test_projcheck.py::test_gpu_prefilter_and_sampling_on_triton_launch_paths` | a Triton GEMM kernel: `TRUESTAR_VERIFY_PROJECT=accept` accepts an integer valued GEMM on its first call and the output equals the exact product; with `TRUESTAR_VERIFY_SAMPLE=1` later calls are sampled through `__call__`, `run_args` (the bound launch hands the call to `__call__`) and `call_into`; unset, `run_args` takes the bound launch again and samples nothing | pass or fail, GPU model, `ck.projcheck.as_dict()` |
| `tests/test_projcheck.py::test_gpu_graphed_refuses_sampling` | `graphed()` refuses a replay while `TRUESTAR_VERIFY_SAMPLE` is set (TS800), as it refuses `TRUESTAR_VERIFY=all`: no silent skip of the sampled check | pass or fail |
| `tests/test_projcheck.py::test_gpu_sliced_int_mm_digit_sums_checked` | the sliced float64 reference (`f64emu.sliced_matmul(engine="int_mm")`) checks every digit weight's int64 sum with the exact modular check when `TRUESTAR_VERIFY_PROJECT` is not off, and its result is unchanged | pass or fail, `info.modular_checked`, the time of `sliced_matmul` with and without the switch at n = 2048 and 4096 |
| `tests/test_checks_later.py::test_gpu_recompute_hash_on_a_cuda_program` | `TRUESTAR_RECOMPUTE_HASH=1` on a CUDA training program with recompute steps: same bits, and a corrupted recompute on a later call raises TS1950 | pass or fail, and the step time with and without the switch (the hash reads every recomputed value back to the host) |

Existing GPU tests that touch changed code and need a rerun:

| test | why |
|---|---|
| `tests/test_launchpath.py` (all GPU tests) | `kernel.compiler._call_env` now returns a third element and the bound launch paths read it |
| `tests/test_memory.py::test_recompute_fits_the_budget_with_bitwise_equal_gradients`, `tests/test_memory.py::test_recompute_check_catches_a_corrupted_recompute`, `tests/test_mincut_offload.py` | the plan's step loop has a new branch for hashed recompute runs (off by default) |
| `tests/test_capture_quiesce.py`, `tests/test_compile_cache.py` graph tests | `graphed()` reads one more switch per replay |
| `tests/test_f64emu.py` | `sliced_matmul` gained the opt in digit sum check (off by default) |

Measurements owed (CPU dev box numbers in docs/VERIFY_COST.md are not ranking numbers): the projection
against the full float64 reference for the resnet18 stem weight gradient GEMM and the 94M Llama GEMMs on
the L40S, where the float64 reference runs at 1/64 or 1/2 rate depending on the card.
# Owed GPU runs: wt/v04-accum (0.4 plan item 2, accumulator range contracts)

Written on box F (CPU only). Each item below skips here and must be run on a CUDA GPU (sm_80 or
newer for the int8 tensor cores), and the Lean build on a machine with `lake`.

| test node id | what it proves | what to record |
|---|---|---|
| `tests/test_accwidth_gpu.py::test_i8_kernel_refuses_a_call_that_could_wrap` | `quant.kernels.matmul_i8` refuses (TS1341) a K = 140,000 call with int8 codes 127 and activations -127, whose int32 accumulator would wrap | pass or fail, GPU name, torch and Triton versions |
| `tests/test_accwidth_gpu.py::test_i8_kernel_long_k_certified_by_the_weight_norm_is_exact` | a K above the dtype worst case (133,143) with weights in {-1, 0, 1} is certified int32 and the kernel output equals the exact integer rounded once to float32 | pass or fail, GPU name |
| `tests/test_accwidth_gpu.py::test_i8_kernel_bits_unchanged_by_the_guard` | the host guard changes no output bit of the W8A8 kernel (same kernel, same launch) | pass or fail, GPU name |
| `tests/test_quant.py` (the `i8` and `int8_dyn` tests, rerun) | the existing W8A8 checks still pass with the guard in front of the kernel | counts passed and failed |
| `tests/test_tcexact_gpu.py`, `tests/test_ozaki2_gpu.py` (rerun) | the GPU kernels still equal their CPU twins, whose digit and residue products now run in int32 under the contract | counts passed and failed |
| `tests/test_lean_constants.py::test_lake_build_and_cross_check` and `::test_weakened_acc_constant_fails_build` (needs `lake`, not a GPU) | `proofs/lean/TruestarProofs/AccWidth.lean` (T10) builds with no `sorry`, and weakening `ACC_INT32_MAX`, `ACC_INT64_MAX`, `INT8_MAG` or `CRT_MAX_K` fails the build | `lake build` output; any proof step that fails (the file was written without a Lean checker) |
# GPU and Lean runs owed by wt/v04-amdwindow (plan 0.4 item 7)

Written on the CPU box (no GPU, no Lean). Every test below skips here. None of them changes a default
path: the AMD route stays on the int8 engine until a reviewed record exists and the owner switch
`tcwindow.ENABLE_MODELLED_AMD_WINDOW` is turned on (docs/TENSOR_CORE_MODELS.md section 7).

| test node id or command | machine | what it proves | what to record |
|---|---|---|---|
| `tests/test_tcwindow_gpu.py::test_cdna3_probe_confirms_the_published_model[v_mfma_f32_16x16x16_f16]`, `[v_mfma_f32_32x32x8_f16]`, `[v_mfma_f32_16x16x16_bf16]`, `[v_mfma_f32_32x32x8_bf16]` (or `python scripts/tc_probe_amd.py run --out DIR`) | MI300X (gfx942, CDNA3) | the published CDNA3 FP16 and BF16 rule as encoded matches the device: feature vectors, product window sweep, the fp16 engine's digit chains exact, at least 10**6 random outputs bit for bit, and the instruction is the one Triton emitted | set `TRUESTAR_PROBE_OUT=DIR`; keep every record JSON (verdict, observed instructions, `effective_fraction_bits`, `product_window_from_sweep`, first mismatch if any), torch, ROCm and Triton versions; a confirming record goes to review before `src/truestar/kernel/tcprobe_records.json` |
| `tests/test_tcwindow_gpu.py::test_rdna3_probe_records_and_still_refuses[v_wmma_f32_16x16x16_f16]`, `[v_wmma_f32_16x16x16_bf16]` | Radeon 780M (gfx1103, RDNA3) | the probe runs on RDNA3, records what WMMA does (digit chains exact or not, truncation sweep, feature values) and the route still refuses with TS1334 (no public model) | the two record JSONs (verdict `no_model`), digit chains exact count, the feature vector device values (they are the raw material of an RDNA3 model) |
| rerun `tests/test_tcexact_gpu.py` | any NVIDIA sm_80 or newer | `tcexact.triton_source` gained an `amd_arch` argument (launch code note of kernel_diff); NVIDIA source is byte identical, this confirms the compiled kernels still match the emulation | pass count, GPU, versions |
| rerun `tests/test_rocm.py` and `tests/test_xvendor.py` | 780M (and MI300X when available) | the AMD portable source is byte identical with the switch off (also checked on the CPU in `tests/test_tcwindow.py::test_switch_off_and_no_records_today`) | pass counts, versions |
| `cd proofs/lean && lake build && lake exe tccheck fixtures/tc_probes.json`, then `tests/test_lean_constants.py` with `lake` on PATH | any machine with Lean 4.36.0 | T1L (`TCWindowLate.lean`, `AmdInstances.lean`) builds without `sorry`; the weakened CDNA3 constants (`test_weakened_constant_fails_build[CDNA3_*]`) make the build fail | build log; any proof step that needs repair (the files were written without a Lean toolchain) |
# GPU tests owed by wt/v04-verifierbounds (plan 0.4 item 16)

Written on the CPU box (no GPU). Each test below skips here and must be run on a CUDA GPU
(sm_80 or newer for the portable tensor core one; the L40S ranking machine is fine).

| test node id | what it proves | what to record |
|---|---|---|
| `tests/test_roundmodel.py::test_exact_blocks_descriptor_equals_the_compiled_gpu_matmul[64]`, `[100]`, `[512]` | the exported `exact_blocks` sum descriptor (portable tensor cores, TF32 operands) evaluated by the standard library evaluator gives the GPU kernel's bits, not only the NumPy twin's | pass or fail per K, GPU name and capability, torch and Triton versions; on a failure the differing element count |
| `tests/test_slopecheck.py::test_sliced_float64_bound_slope_gpu[gaussian]`, `[wide]` | the sliced float64 reference (kernel/f64emu.py) stays within native float64's guarantee gamma_K(2**-53) |A||B| for K = 256 .. 16384 against exact rational dots, and its error does not grow faster in K than that guarantee (slope of the worst ratio at most 0.1) | the per K worst ratios printed on failure, the GPU name, torch and Triton versions |
| `tests/test_gemmbound.py::test_the_radius_holds_for_a_cuda_float32_matmul_gpu[256]`, `[4096]` | a cuBLAS float32 GEMM with TF32 off stays inside `gemmbound.enclose_matmul`'s `any_order_float32` radius against exact rational products; the count of TF32 entries outside it is printed (expected above zero: TF32 is outside the model) | pass or fail per K, the printed TF32 count, GPU name and capability, torch and cuBLAS versions |
# GPU tests owed by wt/v04-decodebuckets (plan insert 13b, decode buckets)

Written on the CPU box, where they skip. Run them on the L40S (the ranking machine).

| test node id | what it proves | what to record |
|---|---|---|
| `tests/test_serve_buckets.py::test_cuda_one_graph_per_bucket_and_the_unbucketed_bits` | On CUDA, with buckets 1,4,16 and every pad content (zeros, random, nan) and layout (front, spread), every request gets the unbucketed engine's tokens, logprob bits and top logprobs; after the warm up every step is a graph replay and no bucket is recorded twice | pass or fail; on a failure the pad and layout named in the assertion. If `pad="nan"` raises a SentinelError, record it: the default runner arms no sentinels, so that would be a finding |
| `tests/test_serve_buckets.py::test_cuda_bucket_bench_runs_and_labels_its_numbers` | `scripts/bench_decode_buckets.py --device cuda` runs and the bucketed and power of two engines give the same bits | pass or fail |
| speed A/B (a measurement, not a test): `PYTHONPATH=src python scripts/bench_decode_buckets.py --device cuda --preset bench --rounds 5` and the same with `--preset tiny`, plus `--buckets 1,8,16,32` for a coarse set | the decode step time and the warm up time of fixed size buckets against the default power of two padding on the same schedule (decode batch shrinking from 32 to 1), with `same_bits` true | the JSON document of each run (step_ms, warmup_s, pad_rows per engine) and the GPU name; quote step_ms as the A/B |
| `tests/test_serve.py` (CUDA tests, rerun) | the default serving path on CUDA is unchanged by this branch (kernel_diff compare 61a79c69 is IDENTICAL; the engine change is host side and off by default) | pass or fail |
# GPU tests owed by wt/v04-certfilter

None. The certified order free sum (src/truestar/kernel/certsum.py, plan item 3b) is CPU only and
has no Triton form: on the GPU the exact path is integer adds already and the fast pass would need
float64 sums at 1/64 of the float32 rate on consumer GPUs (an expectation, not measured). No GPU
test was added or changed, and no existing GPU test needs a rerun for this branch.
# Owed GPU runs: wt/v04-refprofile (0.4 plan insert 7b, reference arithmetic profiles)

Written on box F (CPU only). Each test below skips here.

| test node id | what it proves | what to record |
|---|---|---|
| `tests/test_arithprofile.py::test_gpu_an_emulated_layer_moved_to_cuda_refuses` (any CUDA GPU) | a module whose declared layer was moved to the GPU refuses its forward with TS1106 instead of running the layer in cuBLAS arithmetic | pass or fail, GPU name, torch version |
| `tests/test_arithprofile.py::test_gpu_sm120_cublas_computes_the_declared_layer[dtype0-fp16]` and `[dtype1-bf16]` (sm_120, RTX 50 series) | cuBLAS fp16 and bf16 at 256 x 64 x 256 with fp32 output give the same bits as the CPU emulation of the validated `sm120:fp16` and `sm120:bf16` units, so a checkpoint trained there declares what its hardware computed | pass or fail; on a failure the number of equal elements, GPU name, torch and CUDA versions |
| `tests/test_arithprofile.py::test_gpu_h100_fp8_fast_accumulation_against_the_published_model` (sm_90, H100 or H200) | whether `torch._scaled_mm` with fast accumulation matches the published 13 bit `h100:e4m3` unit bit for bit; a pass is the first Truestar evidence for validating it (today it loads only by opt in) | equal count out of 16,384, GPU name, torch and CUDA versions; on a failure also rerun with `use_fast_accum=False` and record that count |
# GPU tests owed by wt/v04-mxfp4int8 (plan insert 8a, MXFP4 int8 rows)

These tests skip on the CPU box where they were written. Run them on a CUDA GPU with Triton
(any NVIDIA GPU with int8 `mma`, sm_80 or newer; the RTX 5060 or 5070 Ti and the L4 are fine):

    PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/test_mxint8.py -k cuda

| test node id | what it proves | what to record |
|---|---|---|
| tests/test_mxint8.py::test_cuda_triton_int8_rows_have_the_cpu_bits | the Triton `_mx_i8_dot` kernel (int8 `tl.dot`, int32 accumulation) gives the CPU bits and `fp4train.gemm`'s CUDA bits for spans 2, 3 and 4 into float32, bfloat16, float16 and float64, also with K split into chunks of 1024 | pass or fail, GPU name, torch and Triton versions, commit |
| tests/test_mxint8.py::test_cuda_training_linear_with_mx_int8_has_the_cpu_bits | an `mxfp4` FP4TrainLinear with `mx_int8=True` on CUDA gives the CPU default path's output, input gradient and weight gradient bits on the first step (first step bit check included) | pass or fail, GPU name, commit |

Also owed, not a test yet: a GPU timing of `mxint8.gemm_int8_rows` against `fp4train.gemm` at the
shapes of `scripts/mxfp4_int8_rows.py` (only CPU numbers exist, docs/FP4_TRAINING.md); a ranking
number needs the L40S.
# GPU runs owed by branch wt/v04-bounds

This box has no GPU and no Triton. Every test below skips here. Each line says what it proves and what
to record. The ranking machine is the L40S.

## Derived bounds and the opt in pairs (docs/ROUND_ONCE.md, "Derived bounds")

| test node id | what it proves | what to record |
|---|---|---|
| `tests/test_roundonce_fast.py::test_mirror_equals_the_triton_pair` (6 cases: exp, log, erf, tanh, rsqrt, sigmoid) | the NumPy mirror (kernel/pairmirror.py) that the derivation and the CPU sweep rest on computes bitwise the same h, l, scale and live as the Triton pair, on 2^22 random bit patterns, 2^20 normals and every threshold's neighbours | pass or the first differing inputs; GPU name, Triton version |
| `tests/test_roundonce_fast.py::test_all_float32_inputs_opt_in` (6 cases; run with `TRUESTAR_RO_EXHAUSTIVE=1` or by name) | all 2^32 float32 inputs under `TRUESTAR_RO_BOUNDS=derived TRUESTAR_RO_PAIRS=all`: the fast form's bits equal the float64 sequence's, and the largest pair error is at most the derived bound | the printed JSON lines, merged into docs/data/roundonce_fast_sweep.json with `python scripts/roundonce_fast_record.py docs/data/roundonce_fast_sweep.json <log>`; once a CUDA record (L40S) and a HIP record exist for each function, `TRUESTAR_RO_BOUNDS=derived` can become the default (owner decision), and rsqrt and sigmoid can join FAST_FUNCTIONS |
| `tests/test_roundonce_fast.py::test_sweep_record_matches_this_source`, run with `TRUESTAR_RO_BOUNDS=derived TRUESTAR_RO_PAIRS=all` | the opt in sources have a 0 difference sweep record (it fails until the row above is recorded; it passes by default here) | pass after the records are merged |
| `tests/test_roundonce_fast.py::test_fast_bits_equal_the_float64_sequence`, `test_half_inputs_keep_the_canonical_nan`, `test_fallback_blocks_are_bit_exact_whatever_their_mix`, `test_few_uncertified_elements_take_the_float64_sequence_one_value_at_a_time`, `test_round_once_attention_bits_are_unchanged`, `test_gelu_bits_are_unchanged` (rerun with `TRUESTAR_RO_BOUNDS=derived TRUESTAR_RO_PAIRS=all`) | the existing bit tests under the opt in settings. Note: `test_fast_bits_equal_the_float64_sequence` and the fallback tests parametrize over exp, log, erf and tanh only; rsqrt and sigmoid get their bits checked by the exhaustive row above | pass |
| no test node: a speed A/B with `scripts/xvendor_programs.py` (GELU and SiLU models; `TRUESTAR_RO_BOUNDS` measured against derived, `TRUESTAR_RO_PAIRS` default against all) | how many fallback blocks the derived bound and the rsqrt, sigmoid pairs remove, and the time | median ms per arm and the output SHA256 (must be equal across arms), clock locked, on the L40S |

The default path (`TRUESTAR_RO_BOUNDS=measured`, `TRUESTAR_RO_PAIRS=default`) generates the same
source as before this branch (same `fast_source_sha256` and `fast_key`), so no existing GPU record
needs a rerun.
# GPU tests owed by wt/v04-binsum

Written on a CPU only box (no GPU, no Triton). Every test below skips here and must be run on a CUDA
GPU and on a ROCm GPU (torch "cuda" on a ROCm build), from the worktree root:

```
PYTHONPATH=src python -m pytest -q -p no:cacheprovider --timeout=900 -s tests/test_ordersum_binned.py
```

| test node id | what it proves | what to record |
|---|---|---|
| `tests/test_ordersum_binned.py::test_triton_binned_matches_the_definition_for_every_launch_config[100]` | the Triton `bsum` (tile_single) gives the torch definition's bits for BR 1, 2, 4, 16 with 2 to 8 warps and tuned in deterministic mode | pass or fail per vendor; the printed `bsum n=100 sha256` line, which must be the same on NVIDIA and AMD |
| `tests/test_ordersum_binned.py::test_triton_binned_matches_the_definition_for_every_launch_config[4096]` | the same at 4096 terms per row | pass or fail; the sha256 line, equal across vendors |
| `tests/test_ordersum_binned.py::test_triton_binned_matches_the_definition_for_every_launch_config[9000]` | the looped shape (tile_looped) for tile widths BC 128, 1024, 4096: equal bits across tiles | pass or fail; the sha256 line, equal across vendors |
| `tests/test_ordersum_binned.py::test_triton_binned_softmax_and_column_sum_are_config_free` | `compile(order_free="binned")` softmax has the same bits over three launch configs and is close to torch.softmax; the column sum equals the definition for the default and two looped configs | pass or fail per vendor |
| `tests/test_ordersum_binned.py::test_torch_definition_on_the_gpu_gives_the_cpu_state` | the torch definition (integer scatter adds) gives the CPU's state and bits on the GPU | pass or fail per vendor |

Not measured and wanted on the L40S (the ranking machine): the binned against the anchored kernel
time for the softmax, column sum and row sum shapes of `scripts/bench_binned_sum.py` (the script
measures the CPU only today; a GPU timing needs the same three compiles on `cuda`).
# Owed GPU and toolchain runs (wt/v04-intreduce, plan item 5)

This box has no GPU and no Lean. Each row below was written and skips here.

| test node id or command | what it proves | what to record |
|---|---|---|
| `tests/test_gridsum.py::test_cuda_tensors_give_the_cpu_bits[1]`, `[2]`, `[4]` | the encoding (float64 scaling and rounding), the int64 sum and the rounding back on CUDA tensors give the CPU definition's bits, on simulated ranks | pass or fail per GPU model (L40S first, then T4, an AMD GPU under ROCm) |
| `tests/test_gridsum.py::test_nccl_ranks_give_the_one_rank_bits` | two NCCL processes, one GPU each, give the one process bits (uint8 MAX and int64 SUM through NCCL, or RCCL on ROCm) | pass or fail; the printed median seconds of a 2**22 entry float32 all reduce and of the order free one (the first measured NCCL int64 all reduce cost; label the GPU and interconnect) |
| W = 4 NCCL run (no test yet: needs four GPUs on one host) | the same at four ranks | run `test_nccl_ranks_give_the_one_rank_bits` with `world = 4` on a four GPU host and record the hashes and times |
| `cd proofs/lean && lake build` | `TruestarProofs/Headroom.lean` (T11) builds with no `sorry`; it was written without a Lean toolchain | build log; fix any tactic that does not close |
| `tests/test_lean_constants.py::test_weakened_constant_fails_build[OF_SUMMAND_LIMIT-33554432]`, `[OF_GRID_TOP-1099511562240]`, `[OF_GRID_BITS-40]` | a weakened gridsum constant makes the Lean build fail | pass or fail (needs `lake` on PATH) |

# Owed GPU runs (wt/v04-mixedreduce, plan insert 5b: bytes only all reduce)

| test node id or command | what it proves | what hardware | what to record |
|---|---|---|---|
| `tests/test_bytesreduce.py::test_cuda_tensors_give_the_cpu_bits[1]`, `[2]`, `[4]` | the transparency test passes on the real device to host and host to device copies and the device's views, and the bytes only all reduce on GPU tensors (simulated ranks) gives the CPU definition's bits | one NVIDIA GPU (L40S first, then T4); one AMD GPU under ROCm | pass or fail per GPU model; any failed path from `rec.failures()` |
| `tests/test_bytesreduce.py::test_nccl_bytes_only_gives_the_one_rank_bits` | two processes, one GPU each, NCCL (RCCL on a ROCm host): every path of the transparency test passes with 16 MiB messages, and the bytes only all reduce gives the one process bits | a host with two NVIDIA GPUs; then a host with two AMD GPUs (RCCL) | pass or fail; the printed labels and median seconds of a 2**22 entry float32 all reduce, the int64 SUM path and the bytes only path (label GPU and interconnect) |
| `tests/test_bytesreduce.py::test_two_vendor_ranks_give_the_one_rank_bits` | rank 0 on an NVIDIA GPU and rank 1 on an AMD GPU, joined by gloo over TCP with device tensors staged through each host, pass the transparency test and give the one process bits: the mixed vendor run itself | one NVIDIA GPU host and one AMD GPU host that reach each other over TCP (or one host with both cards and both stacks) | on both hosts at once: `TRUESTAR_TWO_VENDOR_INIT=tcp://RANK0_HOST:29511 TRUESTAR_TWO_VENDOR_RANK=0` (1 on the AMD host) `TRUESTAR_TWO_VENDOR_OUT=DIR PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/test_bytesreduce.py -k two_vendor`; keep both `two_vendor_rank*.json` (the records with both labels and the hashes) |
| W = 4 NCCL or RCCL bytes only run (no test yet: needs four GPUs on one host) | the same at four ranks, where the bytes only path sends twice the int64 SUM path's bytes | four GPUs of one vendor on one host | run `test_nccl_bytes_only_gives_the_one_rank_bits` with 4 ranks and record the hashes and the three times |
# GPU work owed by wt/v04-halftables (plan insert 1b, 16 bit input tables)

Box F has no GPU and no Triton. These tests skip here and must run on a CUDA GPU (the L40S for
the speed numbers). Record each result in docs/ROUND_ONCE.md, "16 bit input tables".

| test node id | what it proves | what to record |
|---|---|---|
| tests/test_halftable.py::test_triton_function_tables_give_the_kernel_bits_for_every_input[float16] | Triton tile kernel with `half_tables=True`: every float16 input, six functions, float32, float16 and bfloat16 outputs, bits equal to the same kernel without tables (NaN bits included, through `_ht_fin`) | pass or the first differing output and input bits; GPU, driver, Triton version |
| tests/test_halftable.py::test_triton_function_tables_give_the_kernel_bits_for_every_input[bfloat16] | the same for bfloat16 inputs | the same |
| tests/test_halftable.py::test_triton_expression_tables_give_the_kernel_bits_for_every_input[float16] | `half_tables="expressions"`: GELU, tanh GELU, SiLU, softplus and the gate over every float16 input, then a 2-D GELU times weight plus sigmoid kernel with NaN and infinities in ordinary blocks, both modes: bits equal to the kernel without tables (the device builder `_ht_build<slot>` and the per block NaN fallback) | pass or the first differing element; whether any NaN bits differ (they are the one part argued, not proven, on a GPU) |
| tests/test_halftable.py::test_triton_expression_tables_give_the_kernel_bits_for_every_input[bfloat16] | the same for bfloat16 | the same |
| tests/test_halftable.py::test_triton_contraction_note_says_tables_are_not_read | a contraction compiled with tables computes inline and says so in `half_tables` | pass |
| tests/test_roundonce.py and tests/test_roundonce_fast.py (whole files) | the Triton generator gained an `ex` hook, the tile signature gained table arguments only with the option, and `_jit_line` lists `HT*` names; default round once kernels must be unchanged | pass |

Speed A/B owed on the L40S (through the GPU lock, clock as the bench harness sets it):

    PYTHONPATH=src python scripts/halftable_speed.py --backend cuda --n 16777216 --reps 30
    PYTHONPATH=src python scripts/halftable_speed.py --backend cuda --n 16777216 --reps 30 --fmt bfloat16

Record per case the inline and table medians, the speedup, and that the two SHA256 columns are equal.
On a GPU the certified float32 pairs already run exp, log, erf and tanh near native speed, so the
gain may be small or negative there (a gather from a 256 KiB table against a few dozen float32
operations); sigmoid and rsqrt still run the float64 sequence on Triton.

## Live checks (plan 0.4 item 11, docs/LIVE.md)

Written 2026-12-06 on wt/v04-live; none has run on a GPU. The CPU half passes
(`tests/test_live.py`: compiled CPU program with its twin on another thread count, a compiled
training step, gloo lockstep with 2 and 3 lanes).

| test node id | proves | hardware |
|---|---|---|
| `tests/test_live_gpu.py::test_device_digest_on_cuda_equals_the_cpu_digest` | the on device digest of 2**20 float32 values equals the CPU digest; a flip made on the device changes it | 1 NVIDIA; again on 1 AMD |
| `tests/test_live_gpu.py::test_guard_on_a_cuda_program_no_false_alarm_and_a_flip_caught` | a policy_invariant CUDA program checked on 50 calls has no false alarm; a flipped bit is refused on its call | 1 NVIDIA; again on 1 AMD |
| `tests/test_live_gpu.py::test_twin_on_a_second_stream_agrees` | the twin on another CUDA stream gives the same bits | 1 NVIDIA |
| `tests/test_live_gpu.py::test_twin_on_a_second_gpu_agrees` | the same program on cuda:0 and cuda:1 agrees bit for bit on 20 calls | 2x NVIDIA |
| `tests/test_live_gpu.py::test_cost_and_latency_measurement` | a measurement, no bound: twin cost at rate 1, 0.1, 0.01 and the detection latency inline and behind, written to TRUESTAR_OWED_OUT | L40S at 1500 MHz for a quotable number |
| `scripts/live_lockstep.py --device cuda --model llama --preset 94m --same-bits --steps 20 --flip-step 10 --flip-rank 1` on each lane (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT set; written 2026-12-07 on wt/v04-live2) | the plan's lockstep of the 94M Llama step on a 5070 Ti and a 780M: equal digests on every step before the flip, the flipped lane named at step 10, detection latency and cost per check in each lane's JSON | 1 NVIDIA + 1 AMD (gloo over TCP, as the mixed vendor rows above); 2 lanes refuse together, so add a third lane (either vendor) to see the vote name the odd one |
| the same with `--every 5` | cost per step falls about 5 times, latency at most 4 steps | same |

```
TRUESTAR_OWED_OUT=live_gpu_$(hostname).json ~/venv/bin/python -m pytest -q -s -p no:cacheprovider tests/test_live_gpu.py -rs
```

Run once on the owner's PC (RTX 5070 Ti, 2026-12-06, a dev check, not a quotable number): every
test in `tests/test_live_gpu.py` and `tests/test_medpath_gpu.py` passed except the 2 GPU twin,
which skipped. Still owed: the L40S measurement, AMD, 2 GPUs and the two vendor lockstep.

## Checksums and tripwires (plan 0.4 insert 11b, docs/CHECKSUMS.md)

Written 2026-12-07 on wt/v04-live2. The CPU half passes (`tests/test_checksums.py`, 31 tests: the
derived tolerances under emulated kernels at the premise's edge, detection rates, the kernel layer
with no bit changed).

| test node id | proves | hardware |
|---|---|---|
| `tests/test_checksums_gpu.py::test_gemm_check_on_the_device` | a cuBLAS float32 GEMM, TF32 off and on (told), passes the derived tolerance on the device; an exponent flip is located | 1 NVIDIA; again on 1 AMD (rocBLAS) |
| `tests/test_checksums_gpu.py::test_compiled_cuda_program_checked_without_a_bit_change` | a compiled CUDA program (layer norm, linear with bias, linear, softmax) checked on every call: same output bits as unchecked, no breach | 1 NVIDIA; again on 1 AMD |
| `tests/test_checksums_gpu.py::test_cost_measurement` | a measurement, no bound: forward time with the switch off and on, written to TRUESTAR_OWED_OUT | L40S at 1500 MHz for a quotable number |
| not written: checksums on the 94M Llama training step and a GPU fault drill (a flip injected into a GEMM output on the device) | the cost on a real model and the refusal on a device fault | 1 NVIDIA + 1 AMD |

```
TRUESTAR_OWED_OUT=checksums_gpu_$(hostname).json ~/venv/bin/python -m pytest -q -s -p no:cacheprovider tests/test_checksums_gpu.py -rs
```

Run once on the owner's PC (RTX 5070 Ti, 2026-12-07, a dev check, not a quotable number): all 3
passed. The 4096 x 256 model took 0.34 ms off and 3.8 ms with `all` (one layer norm, one GEMM with
bias and one softmax checked per call, 0.7 to 1.6 ms each; the second GEMM has an activation fused into its input and is not covered). Still owed: L40S, AMD and the
two unwritten rows.

## Medical imaging path (plan 0.4 item 12, docs/MEDPATH.md)

| test node id | proves | hardware |
|---|---|---|
| `tests/test_medpath_gpu.py::test_model_on_cuda_same_digests_across_batches_and_runs` | the path with the U-Net on CUDA gives one digest per stage for patch batch 1, 4, 16 and all patches, random orders, two runs | 1 NVIDIA; again on 1 AMD |
| `tests/test_medpath_gpu.py::test_slot_aggregation_on_the_gpu_equals_numpy` | the order free slot sum on the GPU equals the NumPy one bit for bit | 1 NVIDIA; again on 1 AMD |
| `tests/test_medpath_gpu.py::test_aggregation_timing_against_a_float16_running_sum` | a measurement, no bound: slot aggregation against a float16 running sum, written to TRUESTAR_OWED_OUT | any |
| `tests/test_medimg_gpu.py` (5 tests: 3D resampling and Gaussian aggregation on CUDA equal NumPy, CPU model with CUDA ops equals all CPU, CUDA model digests over batches and orders) | MED-RES-6, MED-AGG-4, MED-VOL-1 | run 2026-12-07 on 1 RTX 5070 Ti, 5 passed (results/medimg/medimg_gpu_rtx5070ti.json); again on 1 AMD: owed |
| not written: CUDA against ROCm digests of the model stage | the same model digest on NVIDIA and AMD (needs CompiledExecutor(policy_invariant=True) on both) | 1 NVIDIA + 1 AMD |

```
TRUESTAR_OWED_OUT=medpath_gpu_$(hostname).json ~/venv/bin/python -m pytest -q -s -p no:cacheprovider tests/test_medpath_gpu.py -rs
```

# GPU work owed by wt/invariance (release to release hashes, docs/BITS_SCOPE.md)

The GPU set of `scripts/release_bits.py` (16 cases: the 7 forward models in float32 on `cuda`, the
MLP and causal attention in float16 and bfloat16 with and without `same_bits=True`, and the MLP
gradient step) is written and has never run. Run it on an NVIDIA GPU (sm_80 or newer for the
`same_bits` cases) once on this tree and once on 0.3.0, and record both:

    PYTHONPATH=src python scripts/release_bits.py record --set gpu --label integ033-186589223f --kind tree --source "wt/integ033 186589223f"
    PYTHONPATH=<0.3.0 checkout>/src python scripts/release_bits.py record --set gpu --label 0.3.0 --kind release --source "public main 67a81ba"
    PYTHONPATH=src python scripts/release_bits.py check --set gpu

| what | proves | what to record |
|---|---|---|
| `release_bits.py record --set gpu` on 0.3.0 and on the tree | which GPU cases keep their bits from 0.3.0 to the tree; every case's two calls equal (`repeat_equal`) | the RECORDED.json runs (GPU name, torch, Triton in `env`), the `check` table, any case that raises |
| the same on a second NVIDIA generation | fills the GPU model column of the release corpus (data only) | the same |

## Ran on box D, 2026-12-07

AWS us-east-2 g5.2xlarge, NVIDIA A10G (sm_86), torch 2.14.1+cu130, Triton 3.8.0, clocks locked at
1500 MHz, Lean 4.36 core with lake. Logs are kept with the run records, not in this repository.
Base check: the same tests on F/wt/fixall030 (61a79c69) separate this branch's failures from older ones.

`tests/test_roundonce_fast.py tests/test_roundonce.py`, default env: 89 passed, 3 failed, 19 skipped
(Metal, and the exhaustive sweeps that need their switch). Derived env (`TRUESTAR_RO_BOUNDS=derived
TRUESTAR_RO_PAIRS=all`, the rows of this page): 19 passed, 4 failed.

* `test_mirror_equals_the_triton_pair[erf]` and `[tanh]` failed in both envs: the NumPy mirror differed
  from the Triton pair on lanes outside the certified range. Triton's `tl.minimum` and `tl.maximum` keep
  the number beside a NaN (the mirror used `np.minimum`), and a branch in the Triton source is decided per
  launch block while the mirror decided it over the whole array. Fixed in 60328b2e (`np.fmin`, `np.fmax`,
  `call(block=)` runs launch sized blocks). Two CPU tests in `tests/test_pairmirror.py` fail before and pass
  after; the mirror test then passed 6 of 6 on the A10G in both envs.
* `test_sweep_record_covers_this_triton` fails: the sweep records cover Triton 3.7.1 only, and box D runs
  3.8.0. It fails the same way on the base, so it is the environment, not this branch.
* `test_sweep_record_matches_this_source` (derived env) fails until the opt in records exist, as this page
  says.

Exhaustive sweeps on the A10G after the fix (60328b2e), all 2^32 float32 inputs each, now in
`docs/data/roundonce_fast_sweep.json` (Triton 3.8.0 records):

* default env, `test_all_float32_inputs` for exp, log, erf, tanh: 0 differences each. Source hashes
  6d413c33, 4d12952c, df244e27, 69d7a237 are the ones already on record for Triton 3.7.1, so the default
  path is unchanged by this branch.
* opt in env (`TRUESTAR_RO_BOUNDS=derived TRUESTAR_RO_PAIRS=all`), `test_all_float32_inputs_opt_in` for exp,
  log, erf, tanh, rsqrt, sigmoid: 0 differences each, and the largest pair error is under the derived bound
  for every function (exp 1.35e-14 against 2.13e-14, log 3.76e-14 against 7.11e-14, erf 2.00e-14 against
  4.26e-14, tanh 3.49e-14 against 7.11e-14, rsqrt 1.53e-14 against 4.26e-14, sigmoid 3.10e-14 against
  5.68e-14). The fixed mirror and pair tests: 130 passed default and 21 passed derived; the one failure
  left was `test_sweep_record_covers_this_triton`, which these records now answer (not rerun after the
  merge: SSM to box D was refused from 23:43 CST on 2026-12-06).
* With the records merged, `test_sweep_record_matches_this_source` passes on the CPU in the default env.
  In the derived env it now asks only for the `hip` dialect records: the opt in sweep on an AMD GPU is
  still owed.

Still owed: the speed A/B with `scripts/xvendor_programs.py` on the L40S (box D is not the ranking card).

# Toolchain reverify owed by wt/v04-pins (roadmap 04-34: Triton 3.9.0, JAX 0.12.1, torch 2.15)

Nothing below has run. The published cross vendor table (docs/CROSS_VENDOR.md: 19 of 19 cases and 6 of 6
programs), the cross chip rows (docs/CROSS_CHIP.md) and the TPU column (docs/TPU_BACKEND.md) were measured
on Triton 3.7.1 (3.8.0 on box D's A10G for the sweep records only) and JAX 0.6.2 (XLA CPU) or 0.11.0
(Kaggle TPU). A reader who installs in January gets torch 2.15.0, which bundles Triton 3.9 (the torch
2.15.0 release notes, "Update the bundled Triton to 3.9"), and JAX 0.12.1. Upstream changes that can
move published bits:

* Triton 3.9.0 on RDNA: bf16 multiplication now rounds to nearest even, and `dot_scaled` rounds its bf16
  downcast toward zero (the 780M is RDNA3, gfx1103). Its FpSan narrowing cast behaviour changed too, and
  torch 2.15 "keeps Triton FP fusion on for templates to preserve numerics with Triton 3.9", so check
  that our pinned `enable_fp_fusion=False` and the fpstrict hook still hold on 3.9.
* JAX 0.12.1: `jax.lax.logistic` (sigmoid) avoids overflow for large negative inputs on GPU and in
  float16 and keeps subnormals. Truestar's TPU same bits path computes sigmoid with its own integer
  sequence (`truestar.tpu.same_bits`), so its rows should not move; the JAX baseline of the fair bench
  (`scripts/fairbench/fb_jax.py`) and any recorded JAX output can.
* torch 2.15: no Python 3.10 wheels (the G14 `ml` venv is Python 3.10: use `ml312` or a new 3.12 venv),
  CUDA 13.2 default wheels (driver floor rises), ROCm 10.0 wheels.

What this branch already does: every record and fingerprint now names the installed Triton build, HIP,
JAX, jaxlib and JAX plugins (`truestar.toolchain`), so a 3.9 run can never reuse a 3.7.1 record or tuned
config, `fingerprint compare` names a toolchain change in TS743, and `scripts/xvendor_bits.py compare`
warns when the two sides ran other Triton versions.

## Environments to build (keep the 3.7.1 ones: every comparison below is 3.7.1 against 3.9.0 first)

| side | GPU | venv | install |
|---|---|---|---|
| N39 | RTX 5070 Ti (PC, gpulock) or RTX 5060 (G14, `tools/g14_test.sh`) | new Python 3.12 venv | torch 2.15.0 (cu132 wheel), Triton 3.9.0: on Windows the triton-windows 3.9 build, check it exists first; on Linux the bundled one |
| A39 | Radeon 780M (G14, `tools/g14_amd_test.sh`, own clone and cache) | second ROCm venv next to the current one | torch 2.15.0 with ROCm 10.2 (already in use) plus the Triton 3.9.0 AMD build; this answers the open "Triton 3.7.1 vs 3.9 for the rocm venv" call |
| J12 | CPU (OVH via `tsrun --mem 8G`, or the PC) and the Kaggle TPU v5e | new venv | `jax==0.12.1 jaxlib==0.12.1` (`jax[tpu]==0.12.1` on Kaggle) |

Before any run, record the stack: `PYTHONPATH=src python -c "from truestar import toolchain; print(toolchain.versions())"`.
The `triton` entry must name the 3.9.0 build; on the old venvs it must still name 3.7.1.

## Runs, in order

1. **Kernel case matrix, 780M table** (docs/CROSS_VENDOR.md "Measured"), one file per side, outside the tree:

       PYTHONPATH=src python scripts/xvendor_bits.py run <out>/xvendor_5060_t39.json           # N39
       PYTHONPATH=src python scripts/xvendor_bits.py run <out>/xvendor_780m_t39.json           # A39
       PYTHONPATH=src python scripts/xvendor_bits.py run-causal32 <out>/xvendor_causal32_<gpu>_t39.json
       python scripts/xvendor_bits.py compare <out>/xvendor_5060_t39.json <out>/xvendor_780m_t39.json
       python scripts/xvendor_bits.py compare docs/cross_chip/xvendor_radeon780m.json <out>/xvendor_780m_t39.json

   Pass: same_bits 19 of 19 equal between N39 and A39, and the same hashes as the committed 3.7.1 files
   (the table's "bits" column). Watch `linear_1024_bfloat16`, `pointwise_float16` and `softmax_float16`
   on the 780M (the bf16 multiply rounding change). A hash that moves from 3.7.1 to 3.9.0 is a bit change
   of the toolchain, not a regression of this tree: stop and take it to decision D7 (one golden per named
   variant), never loosen the comparison.
2. **Small compiled programs** (6 of 6 row): `PYTHONPATH=src python scripts/xvendor_programs.py run <out>/xvprog_<gpu>_t39.json`
   on N39 and A39, then `compare` against each other and against `docs/cross_chip/xvendor_programs_*.json`.
   Bits only; the timings in that file are not a gated bench.
3. **Committed hashes as tests**: `tests/test_xvendor.py` (`-k "same_bits_as or program or half or twin or attention or ladder or tf32"`)
   and `tests/test_half_k_chunks.py` on N39 and A39. They compare against the committed files; a red here
   is the same finding as step 1.
4. **Round once sweep records**: `tests/test_roundonce_fast.py::test_sweep_record_covers_this_triton` fails
   on any Triton without records (box D showed it on 3.8.0). On N39 (dialect cuda) and A39 (dialect hip):
   `TRUESTAR_RO_EXHAUSTIVE=1 PYTHONPATH=src python -m pytest -q -s -p no:cacheprovider tests/test_roundonce_fast.py -k test_all_float32_inputs`
   for exp, log, erf, tanh (all 2^32 inputs each), then
   `python scripts/roundonce_fast_record.py docs/data/roundonce_fast_sweep.json <logs>`. Pass: 0 differences.
   A difference means Triton 3.9 compiles a helper to other instructions: the fast pair is then not
   certified on 3.9 and must refuse there until fixed.
5. **Cross chip fingerprint** (docs/CROSS_CHIP.md): on the 5070 Ti, the same GPU with only Triton changed
   (the T4 3.6.0 against 3.7.1 row is the model):

       PYTHONPATH=src python -m truestar fingerprint --json <out>/fp_5070ti_t371.json --fresh-cache   # old venv
       PYTHONPATH=src python -m truestar fingerprint --json <out>/fp_5070ti_t39.json --fresh-cache    # N39
       PYTHONPATH=src python -m truestar fingerprint compare <out>/fp_5070ti_t371.json <out>/fp_5070ti_t39.json

   Then one other NVIDIA generation on N39 (A10G or L40S on AWS, owner yes per launch, or the G14 5060)
   compared with the 5070 Ti N39 file. Pass: every claimed row equal across GPUs on 3.9; the 3.7.1 against
   3.9.0 compare is data (which rows Triton moved), and TS747 must list `triton` and `triton_build`.
6. **fp fusion and fpstrict on 3.9**: `tests/test_fpstrict.py` on N39 and A39; the fingerprint env of step 5
   must show `enable_fp_fusion` False and `fpstrict_hook` True.
7. **JAX 0.12.1** (J12): `tests/test_tpu_ieeeint.py` and `tests/test_conform_tpu.py` on XLA CPU, and
   `python scripts/tpu_xvendor_bits.py run <out>/tpu_xla_cpu_j121.json`, then
   `python scripts/xvendor_bits.py compare docs/cross_chip/xvendor_rtx5060.json <out>/tpu_xla_cpu_j121.json`
   (pass: the 19 rows of docs/TPU_BACKEND.md unchanged); the same on the Kaggle TPU v5e
   (`sharvenrane/truestar-tpu-samebits`, its own quota, no AWS). The JAX baseline rows of the fair bench
   (`fb_jax.py`, sigmoid users first) are rerun only in the next gated bench pass, not here.
8. **Docs after the runs**: replace "Triton 3.7.1" with the measured versions in docs/CROSS_VENDOR.md
   (Measured, Small compiled programs, "The same Triton version on both sides"), docs/CROSS_CHIP.md ("Still not
   run: Triton other than 3.6.0 and 3.7.1, PyTorch other than 2.11.0"), docs/TPU_BACKEND.md and the README
   rows; add the 3.9 files to docs/cross_chip; write the DUET-227 rule in docs/CROSS_VENDOR.md: the 19 case
   matrix and step 4 rerun before any Triton upgrade is declared supported.

| step | machine | time (estimate, not measured) |
|---|---|---|
| 1 to 3 | G14 (5060 and 780M), daytime window for the 780M | about 1 h each side |
| 4 | G14 5060 and 780M | not recorded for the 3.7.1 sweeps (the records carry no duration); 4 functions x 2^32 inputs per side |
| 5 | PC 5070 Ti at night (gpulock), then one AWS box | 2 x 78 s on the PC; the AWS side about 15 min |
| 6 | with 3 | minutes |
| 7 | OVH or PC CPU, then Kaggle | under 1 h |

## Hardware limits and first call meetings (row 04-48, docs/HARDWARE_LIMITS.md)

| test or command | what it proves | machine | record |
|---|---|---|---|
| `tests/test_pipeline_first_call.py` and `tests/test_first_step_meeting.py` with the ranks on `cuda:0` and `cuda:1` over NCCL (set `device="cuda:<rank>"` in `join` and `DeviceComm`, TRUESTAR job timeout 6 s as in the test) | the pair meetings keep NCCL's watchdog from ending a pipeline stage that waits for a slow first call, and a refusal reaches the other stages with its code; CPU gloo is proven on box L | 2x NVIDIA (any generation; 2 x T4 on Kaggle is enough) | pass or fail per mode, and the steady step time with and without the first call agreement maximum (one 8 byte all reduce per step) |
| `tests/test_t4_refusals.py` and `tests/test_t4_compile_fit.py` on a real T4 | float32 attention at head dim 128 on sm_75: 16 and 32 query rows (4 warps) give the same bits; if not, docs/HARDWARE_LIMITS.md and docs/CROSS_CHIP.md drop the "same bits as 32 rows" sentence for sm_75 | T4 (Kaggle or AWS g4dn, owner yes per AWS launch) | pass or fail, sha of each tile's output |
| `tests/test_mean_symbolic.py` on a real T4 with Triton 3.7.1 pinned (`pip install --no-deps triton==3.7.1`), then with the wheel's 3.6.0 | the symbolic against static batch mean difference seen on the Kaggle T4 at Triton 3.6.0 is Triton 3.6 (passes on 3.7.1) or the T4 (fails on both) | T4 | pass or fail per Triton version; if 3.6 only, refuse Triton below 3.7 for that claim |
| `tests/test_nvladder_gpu.py::test_the_ladder_is_a_no_op_where_defaults_do_not_spill` with `ptxas -v` of `matmul_9` for sm_75 | the bytes the default matmul (BM 128, BN 64, 8 warps, 2 stages) asks on a real T4 at one stage; the refusal stays TS700 unless the owner takes a T4 only tile | T4 | bytes at 2 and 1 stages |

## RL rollout and trainer across vendors (was 0.4 row 04-30, moved to 0.5 row 05-27)

**Moved to 0.5, row 05-27 (2026-12-08).** The RTX 5060 and Radeon 780M run below did not happen in
0.4: the G14 was unreachable (`ssh g14` timed out twice on 2026-12-08), and the `same_bits` arm cannot
run anyway, because same_bits mode does not yet support RoPE decoders (the built in policy is one; it
is refused up front with TS1092). It waits for round once cos and sin (0.5, next to row 05-27). Step 1
below ran on the PC RTX 5070 Ti on 2026-12-08: policy mode KL exactly 0 at 48 and 192 tokens, float32
and bfloat16 (docs/RL_PAIR.md, "Two machines"). Until then the G14 loop runs only the `policy` and
`eager` arms, as baselines; drop `same_bits` from the mode list.

`truestar rlpair --rollout` on one GPU, `--score` on the other (docs/RL_PAIR.md, "Two machines").
Built and tested on the CPU (policy mode: 15 of 15 tokens bitwise, KL 0.0; eager baseline TS1833).

Done criterion of the row: an AMD rollout scored by an NVIDIA trainer on the RTX 5060 Laptop and the
Radeon 780M (the G14) gives `logits_bitwise_equal == logprobs_bitwise_equal == tokens` and `kl_max`
exactly 0.0 (exit 0) in `--mode same_bits`, float32 and bfloat16; the `policy` and `eager` arms give
the baseline numbers next to it.

Step 1, PC RTX 5070 Ti (gpulock, night), from a checkout of wt/v04-rlpair, with the truestar venv:

```
PYTHONPATH=src python -m pytest -p no:cacheprovider -rfE --timeout 900 tests/test_rlpair_xvendor.py tests/test_onpolicy.py tests/test_rlpair.py
```

Step 2, G14, inside the 780M day window (08:00 to 21:30), one checkout of wt/v04-rlpair at the DONE
file's head (any copy both venvs can read), in cmd from the repo root. Each line writes its JSON
outside the tree into `%USERPROFILE%\dev\rlpair_xv`:

```
set PYTHONPATH=src
set O=%USERPROFILE%\dev\rlpair_xv
mkdir %O%
set AMD="%USERPROFILE%\.venvs\rocm\Scripts\python.exe"
set NV="%USERPROFILE%\.venvs\ml\Scripts\python.exe"
for %D in (float32 bfloat16) do for %M in (same_bits policy eager) do (
  %AMD% -m truestar rlpair --rollout %O%\amd_%M_%D.npz --device cuda --mode %M --dtype %D --json %O%\amd_%M_%D_roll.json
  %NV% -m truestar rlpair --score %O%\amd_%M_%D.npz --device cuda --json %O%\amd_%M_%D_score.json
  %NV% -m truestar rlpair --rollout %O%\nv_%M_%D.npz --device cuda --mode %M --dtype %D --json %O%\nv_%M_%D_roll.json
  %AMD% -m truestar rlpair --score %O%\nv_%M_%D.npz --device cuda --json %O%\nv_%M_%D_score.json
)
```

(The AMD side runs as the TruestarAMD scheduled task, as tools/g14_amd_test.sh does; the 5060 side
waits for it.) Expected: every `same_bits` score JSON has exit_code 0 and kl_max 0.0, both directions.
A `same_bits` score with exit_code 1 (TS1833) is a cross vendor bits bug to fix, not a number to
quote. Keep the 24 JSON files with the run record and fill the table in
docs/RL_PAIR.md ("Two machines") with: direction, dtype, mode, logits and logprobs bitwise equal of
192, kl_max, k1, max abs logprob diff.

| step | machine | time (estimate, not measured) |
|---|---|---|
| 1 | PC 5070 Ti | under 15 min |
| 2 | G14 5060 and 780M | about 1 h (12 rollouts and 12 scores of 192 tokens, cold Triton caches) |

## Ran on the wave 07 record boxes, 2026-12-16 (commit d8ce4bbb6)

AWS on demand boxes from the bench05 image (torch 2.15.0+cu132, Triton 3.9.0, CUDA 13.2, JAX 0.12.1;
the image's pip freeze checked on every box), one runner per box (`owed_box.sh`), every row a dev
record unless a gate file says QUOTABLE. Logs and raw files are kept with the run records, not in this
repository; the files named below are in [docs/data/owed07/](docs/data/owed07/).

### 4x T4 (g4dn.12xlarge, us-west-2, no clock lock)

* Transport (row 04-08): `tests/test_transport_gpu.py -k "not mixed and not throughput"` 5 passed.
  `test_int64_all_reduce_throughput`, 3 runs, NCCL, world 2, 2**24 entries, median seconds:
  float32 0.01684, 0.01686, 0.01680; int64 0.03402, 0.03417, 0.03409 (2.03x the float32 time for 2x
  the bytes); int64 bytes mode 0.5337, 0.5335, 0.5332 (about 31x the float32 time). Dev record, T4 only; the
  1 NVIDIA + 1 AMD pair and 2x AMD are still owed.
* First call meetings (row 04-48): `tests/test_pipeline_first_call.py` and
  `tests/test_first_step_meeting.py` with `TRUESTAR_OWED_DEVICE=cuda` (ranks on `cuda:<rank>`, NCCL):
  6 passed.
* Real T4 questions (row 04-48), Triton 3.9.0: `tests/test_t4_refusals.py`,
  `tests/test_t4_compile_fit.py`, `tests/test_mean_symbolic.py`, `tests/test_nvladder_gpu.py`:
  88 passed, 1 skipped (the ladder no op claim, proved on sm_120). So on a real T4 float32 attention
  at head dim 128 gives the same bits at 16 and 32 query rows, and the symbolic and static batch
  means agree: the Kaggle difference was not the T4 itself (Triton 3.6.0 there; not rerun at 3.6.0).
  The `ptxas -v` byte count of the TS700 matmul was not taken.
* Exact data parallel (A6): `tests/test_exact_dp_gpu.py tests/test_grid_fp_gpu.py` 88 passed.

### A10G (g5.2xlarge, us-west-2, clocks locked at 1410 MHz)

* S6 on a second chip (row 05-11), v2 gate pass `bench_v2_s6.py --sets ts,pt,jx` (benchspec
  QUOTABLE as a gate file; the A10G is not the ranking chip), scored with
  `scripts/scoring_v2_gate.py`: Truestar 1.61 of 3 points, W/T/L ts 3/5/1, pt 1/0/1, jx 1/0/1.
  Rows at 1.30x or more: hostpath pipelined decode B1 N1024 (1.43x) and B1 N4096 (1.42x). The L40S
  result (S6 9/0/0) is NOT confirmed at 1.30x on the A10G: decode B8 N1024 1.16x, the MLP and
  launchpath B3/B64 rows 1.10x (TIE), launchpath B1 0.94x and both 100 step loops (0.59x, 0.63x
  against JAX's fori loop) LOSS. Per row file: [s6_a10g_score.md](docs/data/owed07/s6_a10g_score.md).
* Binned order free sum (row 04-07), `tests/test_ordersum_binned.py` 19 passed on CUDA;
  `scripts/bench_binned_sum.py --device cuda --reps 50` (dev): the one pass binned sum is 1.03x to
  3.29x SLOWER than the anchored two passes on the A10G (softmax 2.48x, 1.77x, 1.03x; wgrad column
  sum 1.61x, 2.10x, 3.29x; row sum 1.73x, 1.79x, 1.12x of the anchored time), the reverse of the CPU
  result. [binned_cuda_a10g.json](docs/data/owed07/binned_cuda_a10g.json).
* Migrate check (row 06-09), MI300X recording (2026-12-07) compared on the A10G, float32:
  `OK`, eager outputs differ in 7080 of 8192 elements (max 7168 ULP, max abs 6.0e-07), 14 of 18 modules
  change on their own, the first is blocks.0.n1 (LayerNorm, 4167 ULP), 14 benign, Truestar
  `same_bits` gives the same bits on both vendors.
  [migrate_mi300x_to_a10g_float32.json](docs/data/owed07/migrate_mi300x_to_a10g_float32.json). The
  16 bit compares on this box did not set `MIGRATE_DTYPE` and were NOT_COMPARABLE (the model was
  built in float32); they were rerun on the L40S.

### L40S (g6e.2xlarge, us-east-2, clocks locked at 1500 MHz, the ranking chip)

* Round once speed A/B (row 04-01): `scripts/xvendor_programs.py run` through `bench_run.py`, default
  against `TRUESTAR_RO_BOUNDS=derived TRUESTAR_RO_PAIRS=all`: same output bits on all six programs; the
  switches gain about 6% on the float32 and float16 transformer, nothing on the MLP (docs/ROUND_ONCE.md).
  `scripts/roundonce_measure.py speed` FAILED on its first launch (`RuntimeError: Triton Error [CUDA]:
  invalid argument` from `_lean_launch`, first function, 2**20 elements, symbolic N, `tune=False`); the
  same mode produced `speed_cuda` in docs/data/roundonce_results.json on 2026-12-07, so this is new. Not
  fixed here: a GPU debug session is owed (the H100 box reruns it with `CUDA_LAUNCH_BLOCKING=1`).
* Accumulator width (row 04-03), on the host CPU: int32 under the contract 10.6x to 24.4x faster than
  int64, bits equal (docs/ACC_WIDTH.md).
* First call defer rates (row 04-04), `TRUESTAR_VERIFY=first+project`: 94M Llama 5 accepted, 43
  deferred, first call 317 s; resnet18 15 accepted, 4 deferred, 47 s; both pass (docs/VERIFY_COST.md).
* Binned order free sum (row 04-07): binned 1.10x to 2.74x the anchored time (docs/ORDER_FREE_SUM.md).
* int8 rows (row 04-14): 2.39x on normal operands, 0.43x on t2 operands, bits equal (docs/FP4_TRAINING.md).
* Live checks (row 04-19): `tests/test_live_gpu.py` 4 passed, 1 skipped (needs 2 GPUs); cost, latency
  and the 94M lockstep on one GPU in docs/LIVE.md.
* Checksums (row 04-20): `tests/test_checksums_gpu.py` 3 passed; overhead 9.5 (test) and 10.3 (gate
  script) in docs/CHECKSUMS.md. The 94M checksums and the GPU fault drill are still not written.
* 32K vocabulary scatter (row 04-22): the owner sum 2.2x to 20x slower than torch deterministic
  (docs/SCATTER.md).
* Bit transparency (row 04-41): `tests/test_bit_transparency.py` 9 passed on CUDA. The ROCm leg is owed.
* Determinism cost (row 05-25): five ops rows and the decode rows (docs/DETERMINISM_COST.md); the
  resnet18 bfloat16 row and the train steps did not finish inside the 100 minute row cap.
* Claims page (row 05-28): the agreement demo and the sentinel (34 of 34 planted bugs refused, 31 of
  31 library cases inside the float64 bound) on CUDA fill the GPU rows of docs/CLAIMS.md.
* Migrate check (row 06-09): MI300X recording against the L40S, float32, float16 and bfloat16, all
  benign, Truestar same bits (docs/MIGRATE_CHECK.md).
* JAX 0.12.1 rows (row 04-34, XLA CPU leg on the bench host, GPU hidden, numpy 2.5.5):
  `tests/test_tpu_ieeeint.py tests/test_conform_tpu.py` 39 passed; `scripts/tpu_xvendor_bits.py run`
  then `xvendor_bits.py compare` against the RTX 5060 record: `same_bits` 19 of 19 programs bitwise
  equal, `det` 0 of 19 (expected: det is not a cross vendor mode). The compare warns that the two sides
  ran other Triton builds (3.7.1 against 3.9.0). [tpu_xla_cpu_j121.json](docs/data/owed07/tpu_xla_cpu_j121.json).
  The TPU v5e leg (Kaggle) is still owed.
* benchspec over the box's files: `check_cost_l40s.json`, `xvp_default_l40s.json` and
  `xvp_derived_l40s.json` QUOTABLE (one run each, through `bench_run.py`); every other file PROVISIONAL
  (dev records; their scripts do not stamp an environment record).
