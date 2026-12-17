# Flaky and environment dependent tests

Every test that failed in the 0.4 development suites, with the reason it failed and what was done.
Source: 59 runs of the shared 64 vCPU CPU test box (pytest `-rfE` summaries), 2 full suites and 3 OOM
cut suites of a 32 vCPU development box, and the final reports of four other boxes. 746 failure
records of 282 test ids in all.

## Classes

| class | meaning |
|---|---|
| a | environment dependent: a package, a tool or a device is missing or broken on the host |
| b | load dependent: wall time or host memory taken by other jobs on the same box |
| c | order or concurrency dependent: passes alone, fails after another test or next to another process |
| d | failing at the base for a real reason |
| e | failing on one feature branch (owned by that branch) |

| class | test ids | failure records | fixed here | open |
|---|---|---|---|---|
| a | 44 | 137 | 41 | 3 (branch tests, need `importorskip("triton")`) |
| b | 219 | 505 | 3 | 216 (box concurrency) |
| c | 1 | 3 | 1 | 0 |
| d | 3 | 70 | 0 | 3 |
| e | 16 | 31 | 0 | owned by their branches |

## Table

Run ids are those of the CPU test box queue (`<box>-<time>-<n>`); "dev box" is the 32 vCPU box,
whose venv has no torchvision.

| test id | class | root cause | status | evidence (run, branch) |
|---|---|---|---|---|
| `tests/test_autodiff.py::test_model_gradients_match_torch_autograd[resnet18 and mobilenet_v3_small, 4 ids]` | a | the model builders import torchvision, an optional test dependency | fixed in 1a27e082: `pytest.importorskip("torchvision")` | dev box and feature branch suites |
| `tests/test_ir.py` (11 ids: `test_model_matches_pytorch_float64[resnet18, mobilenet_v2, mobilenet_v3_small]`, `test_symbolic_batch_two_sizes_one_import`, `test_symbol_range_and_input_shape_checked_at_run`, `test_printer_shows_program_and_shapes`, `test_shape_error_at_import_names_op_shapes_and_line`, `test_reference_checks_its_own_output_types`) | a | same, torchvision | fixed in 1a27e082 | dev box, both suites |
| `tests/test_export.py` (8 ids and 2 setup errors: `test_torchvision_classifier_exports_and_round_trips[6 models]`, `test_googlenet_exports_with_an_input_dependent_check`, `test_export_dynamic_batch_preserved`, `test_round_trip_is_exact`, `test_metadata_must_be_plain_json`) | a | same, torchvision | fixed in 1a27e082 | dev box, both suites |
| `tests/test_recdiff.py` (4 ids) | a | same, torchvision | fixed in 1a27e082 | dev box, both suites |
| `tests/test_remote_npu.py::test_default_taps_resnet18_block_level`, `::test_synthetic_task_is_deterministic_and_meaningful` | a | same, torchvision (the synthetic task builds a ResNet18) | fixed in 1a27e082 | dev box, both suites |
| `tests/test_rangecheck.py::test_resnet50_is_clean_in_float16`, `::test_static_bounds_contain_every_observed_value[resnet18]` | a | same, torchvision | fixed in 1a27e082 | dev box, both suites |
| `tests/test_gradcheck.py::test_float16_parent_near_tie_mask_flip_is_suspect_not_divergent`, `::test_float16_parent_wrong_backward_on_a_tie_draw_stays_divergent` | a | `scripts/probe_fp16_parent_ties.py` imports torchvision | fixed in 1a27e082 | dev box, both suites |
| `tests/test_fingerprint.py::test_weights_and_inputs_match_the_pinned_hashes` | a | the resnet18 case needs torchvision | fixed in 1a27e082: the other pins are still checked, then a skip names the unchecked case | dev box, both suites |
| `tests/test_docs_snippets_all.py::test_docs_item_runs[examples/fault_demo.py]` | a | the example imports torchvision; torchvision was missing from the optional package list of `scripts/check_docs_snippets.py` | fixed in 1a27e082 (a skip, category extra) | dev box, both suites |
| `tests/test_benchspec.py::test_wrapper_sidecar_and_publish` | a | the GPU machine image ships nvidia-smi without a driver: it prints "NVIDIA-SMI has failed" on stdout and exits 9, so `benchspec.preflight` took the host for a GPU host and refused with "GPU utilization unreadable" | fixed in af1f1ffa: `gpu_listed()` needs a "GPU n:" line; a listed GPU whose utilization is unreadable still refuses (tested) | 25 runs, every branch, base c32fce0c included |
| `tests/test_bench_baseline_sides.py::test_bench_cpu_torch_compile_side_runs_on_the_cpu` | a | the box exports `NUMBA_NUM_THREADS=1`; the child asks for `--threads 2` and `numba.set_num_threads(2)` raises | fixed in 1a11cb10: the child gets `NUMBA_NUM_THREADS=2` | 20 runs, every branch, base included |
| `tests/test_conv_bwd_native.py::test_mixed_precision_takes_the_native_kernel_and_portable_tensor_cores_keep_the_rule[2 ids]` | a, e | the test expects the native kernel rule, the box has no Triton and the rule answers "Triton is not installed" | open, owner the branches that add the test: skip without Triton | 23121147-1796498894-25885 (its branch), 17231466-1796501569-20855 (its branch) |
| `tests/test_looped_column_sum.py::test_the_looped_column_launch_takes_a_quarter_of_the_programs` | a, e | imports triton | open, owner the branch that adds the test and the branches that merged it: `pytest.importorskip("triton")` | 17231466-1796496219-7762 (its branch), 6 runs |
| `tests/test_quant_sm90.py` (5 ids) | a, e | needs Triton | fixed on its branch in 8ec5942a (module skip) | 72311298-1796511331-15352 |
| 203 ids in 30 files, most in `test_tolerance.py` (71), `test_kernelcheck*.py` (56), `test_verify_range.py` (17), `test_pool_tie_verdict.py` (10), `test_verify_groups.py`, `test_verifymem.py`, `test_edge_tools.py`, `test_noise_derived.py`, `test_route_tie_verdict.py`, `test_near_tie_diagnosis.py` | b | host memory: the float64 derivation refuses with TS1650 when MemAvailable minus its need (0.25 GB) falls under the 1 GB reserve. Seen at 0.29 to 1.25 GB available, in the runs started while 3 to 6 full suites ran at once on the box (submission bursts at queue times 1796501482 to 1796501571 and 1796504864 to 1796506142). Full suites that ran alone or 2 at a time had 0 TS1650. Cascades of the same cause: `test_edge_tools.py::test_migrate_check_classifies_a_planted_target_change` (CANNOT_JUDGE: the bound could not be derived), `test_kernelcheck.py::test_cli_agent_json_and_text` (exit 2), `test_mutation_job.py::test_control_mutant_survives` (the mutant run hit TS1650), `test_gather_native.py::test_a_wrong_gather_kernel_is_refused_on_first_call[cpu]` | the product guard is right (a refusal, not an OOM kill). Open, owner the CPU test box queue: queue full suites so that 2 or fewer run at once (the full suites that ran 1 or 2 at a time had 0 TS1650) | 482 records in 11 runs: 17231433-1796506055-14659 (103), 17231433-1796506055-26341 (96), 23121147-1796504864-19716 (65), 72314564-1796506116-3848 (57), 17231466-1796501567-17295 (42, an older base) |
| `tests/test_verifymem.py::test_a_derivation_past_the_host_reserve_raises_ts1650`, `::test_a_failed_allocation_becomes_ts1650` | b | they test the growth budget and the allocation failure, but under the 1 GB default reserve a loaded host trips the reserve check before the guard under test (regex mismatch) | fixed in 51d50ce7: those parts run with `TRUESTAR_VERIFY_RESERVE_MB=0`; reproduced with a host reporting 1.1 GB (2 failed before, 2 passed after) | 6 runs, an older base included |
| 15 ids: `test_vision_models.py` (8), `test_cover4_ops.py`, `test_velo.py`, `test_train_amp_compiled.py`, `test_nn_losses.py`, `test_wgrad_update.py`, `test_noise_derived.py`, `test_verify_groups.py` | b | "worker crashed": the kernel OOM killer took the xdist worker, in the same overloaded runs as the TS1650 row (the 3 dev box suites were cut the same way) | open, same owner and remedy as the TS1650 row | 18 records in 9 runs, 17231433-1796501204-7347 (5, a feature branch) |
| `tests/test_examples.py::test_quickstart_trains_verified_and_serves` | b | 60 s wall budget; the example takes 34 to 42 s alone on the box and 63 to 76 s while other suites load it | fixed in fc4879b0: the budget is 60 s times the slowdown measured during the run (a 20 ms busy loop every 0.5 s, wall over thread CPU time, median, 1.0 to 3.0). On an idle machine the factor is 1.00 and the 60 s promise holds. Pinned to 2 cores with 4 busy loops and a 15 s budget: before 27.0 s failed, after passed (slowdown 3.00). The busy loop alone missed a box with free logical CPUs but busy cores and memory (64.0 s at slowdown 1.00, run 72314086-1796518227-11476), so the factor is now also at least 1 plus the run queue length per logical CPU (`os.getloadavg`), about 0 on an idle machine | 63.0 s (its branch), 69.9 s and 76.3 s (its branch), 66.2 s (its branch), 63.4 s (72314564-1796506116-3848) |
| `tests/test_benchgate.py::test_outside_the_gate_a_row_does_not_check` | c | the test trapped every `benchspec._run`, but a row's environment record reads git and nvidia-smi; it passed in a full run when an earlier test in the worker had filled the environment cache and a GPU sample less than 2 s old. Alone it fails in `_git` | fixed in 685596e9: it traps `gate_row` and `preflight`, the gate's own checks | 72313073-1796504093-9351, -1796504714-6410, -1796505966-13264 (targeted runs); fails alone at 3ac7775e |
| `tests/conformance/test_sem_elementwise.py::test_cpu_python_constant_is_exact_double`, `::test_nan_in_nan_out_and_copy_ops_keep_bits` (BUG-GEN-1) | a | not the order: the NaN bits of sqrt, rsqrt, log and division depended on numba's thread count. The CPU test box exports `NUMBA_NUM_THREADS=1`, the goldens were recorded with 2 or more threads; there the file fails alone too, and locally `NUMBA_NUM_THREADS=1` gives the same two hashes. A one axis plain loop `prange` ran some elements in LLVM's vector body, which folds the NaN constant of `_sqrt` into the hardware square root (0xFFC00000, an input payload kept), and the rest in the scalar remainder (0x7FC00000); the split follows the thread count. Only NaN bits differed (2 and 1 elements) | fixed in b6a56428: those outputs store every NaN as 0x7FC00000 through the integer view in every loop form, the kernel key has `cpu_nan_store=v1`; `test_cpu_bits_do_not_depend_on_the_numba_thread_count` runs both programs with 1 and 2 threads (fails before, passes after); BUG-ELEM-11 fixed with it | 72314086-1796527852-7855 (the file alone, a feature branch), j5 full run (its branch), dev box (a feature branch, worker gw0) |
| `tests/test_kernel_cache_share.py` (new, 3 tests) | c | the generated kernel file name hashes the kernel IR, backend and options, not the source. Two processes generating different programs for one key (two checkouts or versions sharing `~/.cache/truestar/kernels`, a patched generator) replaced each other's file between write and import: a process ran the other program in 2, 3, 5 and 7 of 300 loads | fixed in c6f8444d: the key's file is created with a hard link and never replaced; a program that finds another one there gets a file named by its own source digest. 0 of 300 in 3 runs after; `scripts/kernel_diff.py compare 3ac7775e`: IDENTICAL | reproduced on the dev box |
| `tests/test_readme_claims.py::test_speed_section_is_published_or_labelled_provisional`, `::test_a_win_row_comes_with_its_pass_s_refusals` | d | the README speed section quotes `results/bench/2026-12-02_3599dbcc/`, which has no INDEX.json, and its MoE win does not name the refused rows of its pass | fixed on its branch: no file of the pass is QUOTABLE, so the section is labelled PROVISIONAL and links results/bench/2026-12-02_3599dbcc_provisional/; the MoE cell names the refused Qwen3 training rows and the missing Qwen3 float32 512 row | 24 runs, every branch, base included |
| `tests/test_fp_fusion_lint.py::test_every_triton_launch_pins_fp_fusion_off` | d | Triton launches without `enable_fp_fusion=False`: moe/routed.py `_plan_kernel` and `_transpose_kernel`, compiler/conv_bwd.py `self.fn` and `k` | fixed on its branch: the moe plan and transpose launches and conv_bwd's permute copy pin it (integer and copy kernels, no bit change); _Run sets the pin when a plan leaves it out | 22 runs, every branch, base included |
| `tests/test_switches.py::test_every_switch_is_listed_and_the_doc_is_current`, `::test_a_stale_doc_is_caught` | e | a new `TRUESTAR_*` switch not registered or docs/SWITCHES.md not regenerated: `TRUESTAR_LU...` (three branches), `TRUESTAR_SE...` (its branch), `TRUESTAR_TA...` (run 17231433) | one branch fixed on its branch; the others open for their branches | 9 runs |
| `tests/test_api_reference.py::test_the_reference_pages_are_current` | e | docs/api not regenerated | one branch fixed (a later run passed); one branch open | 17231433-1796501204-7347, 72314086-1796514700-2631 |
| `tests/test_docs_metrics.py::test_documentation_measures` | e | undocumented public symbols over the ceiling (1887 and 1960 against 1886) | open for the branch of box 17231433 | 17231433-1796506055-14659, -26341 |
| `tests/test_agent.py::test_codes_are_stable_and_documented`, `tests/test_metal.py::test_no_combined_float64_copy_off_a_device` | e | TS2100 to TS2105 missing from AGENT_INTERFACE.md; a `.double().cpu()` in selftest/run.py | fixed on its branch | dev box, feature branch suites |
| `tests/test_compiler.py::test_symbolic_batch_compiles_once[cpu]`, `tests/test_cpu_vexp.py::test_flat_loop_gelu_uses_gelu32_same_bits` | e | a tape regression (166 misses against 164) and a gelu32 structure check | fixed on their branch (312c8840, 2de7b97d) | 72313683-1796506142-5895 |
| `tests/test_dataio.py::test_checkpoint_file_checksums_versions_and_atomic_write`, `tests/test_launchpath.py::test_call_env_reads_the_switches`, `tests/test_xvspeed.py::test_cache_key_names_the_fast_functions` | e | a code set, a launch environment tuple and a cache key signature changed on the branch without the test | open on its branch | 17231433-1796501204-7347, 17231433-1796506055-14659 |
| GPU tests after a torch 2.15 `monkeypatch` of `torch.backends` flags (about 15 ids) | c | monkeypatch could not undo the flags under torch 2.15 and left TF32 on in the worker; later tests saw 1e-4 errors | fixed on its branch (24bb602f, a `backend_flags` fixture) | CPU test box report |
| `tests/test_dtypes.py::test_cast_to_float8_rounds_to_its_grid`, `::test_float8_inputs_widen_exactly_and_a_cast_rounds_to_the_grid` | a | torch 2.11's float8_e4m3fn cast gives NaN for a finite value past the grid (500.0, 576.0) where torch 2.14.1 saturates to 448; the tests compare with torch's cast and with 448, and Truestar's cast follows torch's | known issue of 0.3.0 and 0.3.1 under torch 2.11 (not skipped, not xfailed); fixed in 0.4: the cast follows Truestar's own rule (finite values saturate to +-448 on every torch), and tests/test_dtypes.py::test_float8_e4m3fn_cast_saturates_finite_values_on_every_torch fails before | fail on the PC (torch 2.11.0) at the 0.3.0 tree 601c7f404 and at the 0.3.1 branch; pass in public CI run 47727656952 at 67a81ba (torch 2.14.1, ubuntu and windows, Python 3.10 and 3.12); the compat-matrix workflow's torch 2.11 row does not run test_dtypes.py and has no run yet |
| `tests/test_cookbook.py` (2 recipes) | e | a NumbaPerformanceWarning on every cold compile of a kernel with no parallel loop | fixed on its branch (591428dd) | CPU test box report |

## The 2026-12-07 round

Every id below passed 20 of 20 runs alone (one pytest process each, 67a81bae and 18658922)
on the CPU test box. The kernel log of the box holds 133 OOM kills from 2026-12-05 20:24 to 2026-12-06
23:41 UTC; matching each queue run's window against them, the failures of these ids fell in runs
with OOM kills: vision_models 18 of 18, verify_groups 42 of 42, cpu_vexp sweeps 7 of 7, velo 3 of 3,
sharded_step 2 of 2, rendezvous 1 of 1, first_step_meeting 3 of 3, rangecheck 5 of 6. The examples
and catch_lying_runtime failures did not follow the kills (7 of 16, 13 of 22).

| test id | class | root cause | fix |
|---|---|---|---|
| `test_vision_models.py` (retinanet, maskrcnn, fcn_resnet50 and the other slow compiles), `test_velo.py`, `test_serve_paged.py`, `test_rangecheck.py::test_gemma_on_the_neural_engine_and_in_bfloat16`, `test_cpu_vexp.py::test_vexp32_every_float32` and `::test_gelu32_every_float32` ("worker crashed"); `test_sharded_step.py` and `test_first_call_rendezvous.py` (a rank's exit code -9) | b | the OOM killer: four suites of 14 workers on 123 GB without swap. A cold compile of a slow vision model peaks at 3.8 to 4.3 GB (2.0 to 2.6 GB with its kernels cached) | `host_memory(gb)` marks and the gate of `tests/conftest.py`: a marked test waits, outside its timeout, until MemAvailable minus the marked tests already running on the host covers it plus 2 GB |
| `test_verify_groups.py` (6 ids) | b | TS1650: the float64 derivation refuses below its 1 GB reserve, in the same overloaded runs | the product guard is right; fewer runs reach it with the gate. The queue should start a suite only with room (below) |
| every test whose child processes or kernels use the kernel cache | c | 66 modules set TRUESTAR_CACHE_DIR at import, so each xdist worker compiled every kernel into a folder of its own, and a module run alone used `~/.cache/truestar/kernels` | `tests/conftest.py` sets one folder per session before collection (kept when the caller sets one) |
| `test_cookbook.py::test_script_runs_on_cpu_in_under_a_minute[cookbook/catch_lying_runtime.py]`, `test_examples.py::test_quickstart_trains_verified_and_serves`, `::test_custom_op_on_cpu` | b | a fresh checkout compiles the library's own `cache=True` numba functions once; the queue clones every request fresh, so the first process to call them paid. catch_lying_runtime: 93 s in a fresh clone, 10 s in the same clone after, 5 s with its kernels cached too; `kernel/cpu_shared._impl_contract` alone compiled for 80 to 144 s | `test_examples.run` and `test_cookbook._run` give the child an empty kernel cache and time it again (a new empty kernel cache) when the first run wrote library numba cache files (`tests/library_caches.py`); the limits stay 60 s |
| `test_first_step_meeting.py::test_a_rank_later_than_the_job_timeout_meets_the_others_before_the_first_collective[pipeline]` | real bug (timing assumption in the product) | a host stall stopped both ranks; rank 0's first look after it found rank 1's heartbeat unchanged and judged it dead ("no heartbeat for 57 s", job timeout 10 s: rank 0 itself had not looked for 47 s) | `_Beats` counts only time the waiting rank watched. Replayed with SIGSTOP of both ranks for 20 s: 0 of 10 passed before, 10 of 10 after; fake clock test in `test_multinode.py` |
| `test_cpu_vexp.py::test_flat_loop_*`, `test_rangecheck.py::test_observe_and_emulate_hold_only_the_weights_in_use` | e | not on 67a81bae or 18658922 (structure checks and a test of other branches) | owned by those branches |

## Rules for tests (from these causes)

* An optional package (torchvision, onnx, transformers, Triton) is a `pytest.importorskip` with the
  reason, never a failure. A docs item that needs one is listed in `OPTIONAL_MODULES` of
  `scripts/check_docs_snippets.py`.
* A wall time budget is checked against the CPU share measured during the run
  (`tests/test_examples.py`, `_CpuShare`), never a bare number on a shared box.
* A test of one memory guard turns the other guards off (`TRUESTAR_VERIFY_RESERVE_MB=0` for the
  budget guard), so the host state cannot answer before the guard under test.
* A `monkeypatch` that forbids a call traps the function under test, not a helper every record uses.
* A child process gets the thread pool sizes its own flags ask for (`NUMBA_NUM_THREADS`).
* On the shared CPU test box, 3 or more concurrent full suites run it out of memory: queue them.
* A test measured at 1.7 GB of host memory or more carries `host_memory(gb)`.
* A test module never sets an environment variable at import: the first module a worker imports
  would set it for every test of that worker. Session wide settings go in `tests/conftest.py`.
* A timed child starts from a stated cache state (an empty kernel cache of its own), and the one
  time compile of the library is not part of its time.

## The 2026-12-09 GPU round (L40S and A10G)

The full GPU suite (every test file that names CUDA or a GPU, 404 files) at 0dbf2d33 on an L40S (sm_89,
torch 2.15.0, Triton 3.9.0) and an A10G (sm_86, torch 2.14.1, Triton 3.8.0) failed 74 and 101 ids. Root
causes and fixes are in local_agents/DONE_05_GPUGREEN.md of the research repository; the skips added
there, each for an absent capability with its reason string:

| test id | skips when | reason string names |
|---|---|---|
| FP8 only cases of `test_quant.py`, `test_quant_import.py`, `test_quant_tiles.py`, `test_lpgemm.py`, `test_quant_native.py`, `test_fp8_block_tiny_scales.py` (`tests/gpucaps.py`) | the GPU is below sm_89 (no FP8 tensor cores) or below sm_100 for NVFP4 (sm_90 included) | the compute capability FP8 or NVFP4 needs; mixed format tests do not skip, they check the TS1890 refusal and still run their int8, int4 and MXFP4 parts |
| `test_attention_bwd_tiles.py::test_the_recompute_schedule_takes_32_key_programs_with_the_bits_of_64` | the old 64 key comparison tile is over the GPU's shared memory (OutOfResources; 2 cases on an A10G under Triton 3.8) | the shared memory error; the bitwise check runs where both tiles fit (L40S) |
| `test_region_gpu_verify.py` resnet rows, `test_memory_rows.py::test_memory_row[resnet18 rows]` | torchvision is not installed | torchvision |
| `test_bench_quant_decode_smoke.py::test_static_cache_greedy_tokens_equal_eager`, `test_quant_exl2_rotary_round.py` | transformers or safetensors is not installed | the package |

Order dependent reds of this round (class c), fixed at the root: the in place write guard
(`memory.sole_owner`) calibrated once at import and read wrong counts after a `torch.compile` candidate
past dynamo's recompile limit (`test_edge_tools.py`), so no later test wrote in place; a first profiler
session tracing only the CPU (`_live_peak` of `test_verifymem.py`, `test_verify_groups.py`) left every
later CUDA profile of the process without kernels on torch 2.14.1; the torch free driver installed by
`test_runtime_native.py` added Python calls to every later launch.

* A test whose premise is a property of one chip (a spill, a first cut that falls short, the layer
  TF32 reaches) builds or measures that premise on the GPU it runs on and asserts it, then checks the
  behavior; it does not pin the number one chip gave.
