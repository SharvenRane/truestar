# GPU tests owed for the multi GPU booking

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
