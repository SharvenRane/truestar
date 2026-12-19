# What keeps Truestar's output bits identical, and what does not

Written 2026-12-06 for the 0.3 code, release rows updated for 0.3.1 on 2026-12-07, for 0.4.0 on 2026-12-08 and for 0.5.0 and the 0.6 tree on 2026-12-16. Each row names one thing that can change between two runs and
says, for a compiled Truestar program, whether the output bytes stayed the same. A cell says
**identical** only when it links to a test in this repository that checks it, or to a committed
result file that records it; `tests/test_release_bits.py` fails if an "identical" cell has no link or
a link to a file that does not exist. Everything else says what was measured to differ, or **not
measured**. Nothing on this page is promised beyond the conditions it names.

Scope words:

* **CPU** is a program compiled with `compile_program(prog, "cpu", "float32", deterministic=True)`
  (numba kernels, the `cpu-kernels` extra).
* **NVIDIA** is the same on `"cuda"` with `deterministic=True` and TF32 off, unless the cell says otherwise.
* **Cross vendor** is the opt in cross vendor mode (`same_bits=True` for programs, or
  `math="round_once", order_free=True, portable_tensor_cores=True` for kernels;
  [CROSS_VENDOR.md](CROSS_VENDOR.md)).
* Eager PyTorch and `torch.compile` are never covered: Truestar's compiled output is not bitwise equal
  to them or to float64. It is checked against float64 within a bound.

<!-- scope table -->

| what changes | CPU | NVIDIA | cross vendor |
|---|---|---|---|
| run to run, same process | identical: [test_manifest.py](../tests/test_manifest.py) (`truestar certify`, 3 runs), [test_release_bits.py](../tests/test_release_bits.py) (two calls of every corpus case) | identical: [test_fingerprint.py](../tests/test_fingerprint.py) (`test_fingerprint_is_stable_run_to_run_on_this_gpu`), two calls per row in [fp2_rtx5070ti.json](cross_chip/fp2_rtx5070ti.json) and [fp2_t4_triton371.json](cross_chip/fp2_t4_triton371.json) | identical: `run_to_run` of every case in [xvendor_rtx5060.json](cross_chip/xvendor_rtx5060.json) and [xvendor_radeon780m.json](cross_chip/xvendor_radeon780m.json) |
| a new process, empty or warm compile cache | identical: [test_compile_cache.py](../tests/test_compile_cache.py) (`test_new_process_rechecks_and_is_bitwise_equal[cpu]`) | identical in deterministic mode: the same test (`[cuda]`) and `test_deterministic_mode_tunes_only_order_keeping_parameters` in [test_fingerprint.py](../tests/test_fingerprint.py). Default mode: a tuned config may change bits, not measured as a rate | not measured |
| thread count | identical: [test_cpu_exact_product.py](../tests/test_cpu_exact_product.py) (`test_rows_keep_their_bits_at_every_batch_size_and_thread_count`, 1 and 2 numba threads), [test_cpu_tiles.py](../tests/test_cpu_tiles.py) (`test_swapped_roles_chunks_per_thread_same_bits`, 1, 2 and 3 threads) | does not apply | does not apply |
| batch size (a row alone against the same row in a batch) | identical: [test_cpu_exact_product.py](../tests/test_cpu_exact_product.py) (the same test, row counts 1 to 17 against 64) | identical with `deterministic=True`: [test_batch_invariance.py](../tests/test_batch_invariance.py) (`test_a_compiled_program_is_batch_invariant`, float32 and bfloat16). Default mode may split K, so its rows can differ by batch | not measured |
| padding and serving state (pad rows of a decode bucket, prefix cache, chunked prefill, batch table width) | identical: [test_serve_buckets.py](../tests/test_serve_buckets.py) (`test_live_row_logits_keep_their_bits_across_buckets_pads_and_layouts`), [test_serve.py](../tests/test_serve.py) (`test_guarantee_and_float64_on_cpu`, 12 scenarios) | identical: [test_serve_buckets.py](../tests/test_serve_buckets.py) (`test_cuda_one_graph_per_bucket_and_the_unbucketed_bits`), [test_serve_paged.py](../tests/test_serve_paged.py) (`test_a_row_has_the_same_bits_in_any_batch_table_width_and_pool`). Sequence padding of a plain compiled program: not measured | not measured |
| GPU count (data parallel ranks) | identical to one process with `accumulate` set to the world size, at 1, 2, 4 and 8 gloo CPU ranks: [test_exact_dp.py](../tests/test_exact_dp.py) (`test_bits_equal_single_process`) | identical to one GPU with `accumulate=2` on 2 x T4, fixed rank order: [t4x2_mlp_dd3db1d.json](../results/native_dp/t4x2_mlp_dd3db1d.json) (`bitwise_vs_one_gpu_accumulate`). Not the same claim as one GPU at the full batch. NCCL's own order with 3 or more ranks can differ ([PARALLEL.md](PARALLEL.md)) | not measured |
| GPU model, NVIDIA, float32 | does not apply | identical on the 0.2 code for 12 of 12 rows (MLP, encoder layer, decode step, batch 1, 7, 64, 256), RTX 5070 Ti (sm_120) against Tesla T4 (sm_75): [fp2_rtx5070ti.json](cross_chip/fp2_rtx5070ti.json), [fp2_t4_triton371.json](cross_chip/fp2_t4_triton371.json), checked by `test_committed_results_say_what_cross_chip_md_says`. On the 0.3 code: identical for 5 default mode kernel cases on the same two GPUs, [test_xnvidia_default.py](../tests/test_xnvidia_default.py) with [xnvidia_default.json](cross_chip/xnvidia_default.json); float32 attention measured to differ between sm_75 and sm_120 ([CROSS_CHIP.md](CROSS_CHIP.md)). A10G, L4, L40S and H100 rows are described in CROSS_CHIP.md but their result files are not in this repository: not claimed here | does not apply |
| GPU model, NVIDIA, float16, bfloat16, TF32 | does not apply | differs across generations in deterministic mode: 0 to 1 of 4 rows equal per case in [fp2_t4_triton371.json](cross_chip/fp2_t4_triton371.json) against [fp2_rtx5070ti.json](cross_chip/fp2_rtx5070ti.json). Portable tensor cores: 48 of 48 rows on A10G, L4, H100 are described in [PORTABLE_TC.md](PORTABLE_TC.md), result files not in this repository: not claimed here | see the vendor row |
| vendor pair | does not apply | does not apply | identical on an RTX 5060 Laptop (sm_120) and a Radeon 780M (gfx1103), the one pair measured: 19 of 19 kernel cases, [xvendor_rtx5060.json](cross_chip/xvendor_rtx5060.json), [xvendor_radeon780m.json](cross_chip/xvendor_radeon780m.json); 6 of 6 small forward programs, [xvendor_programs_rtx5060.json](cross_chip/xvendor_programs_rtx5060.json), [xvendor_programs_radeon780m.json](cross_chip/xvendor_programs_radeon780m.json). Deterministic mode alone: 6 of 19 and 1 of 6. Cost 1.5x to 27.6x. AMD datacenter GPUs, Intel GPUs and TPUs: not run. Apple M1: [METAL.md](METAL.md) section 7 describes a partial match, no result file in this repository: not claimed here |
| operating system | identical on 0.3.0 for 8 of 8 release corpus cases, Windows 11 on an AMD Zen 5 PC against Linux on an Intel Xeon 8488C, with torch, numpy and the CPU vendor changing too; identical on 0.3.1 for 8 of 8, Windows 11 on the same PC against Linux on an AMD Ryzen 7 9700X: [RECORDED.json](release_bits/RECORDED.json) | identical where the OS changed together with the GPU: Windows (RTX 5070 Ti) against Linux (T4), the 12 float32 rows of [fp2_rtx5070ti.json](cross_chip/fp2_rtx5070ti.json) and [fp2_t4_triton371.json](cross_chip/fp2_t4_triton371.json) (0.2 code). The OS alone on one GPU: not measured | not measured: both GPUs of the measured pair sit in one Windows laptop |
| Python and torch version | identical on 0.3.0 for 8 of 8 corpus cases across Python 3.12.13 with torch 2.11.0 and Python 3.12.3 with torch 2.15.0, and on 0.3.1 across Python 3.13.14 with torch 2.13.0 and Python 3.12.3 with torch 2.11.0, each pair changing together with the OS row: [RECORDED.json](release_bits/RECORDED.json). The version alone: not measured | only torch 2.11 measured across GPUs: not measured | identical across torch 2.11.0+cu128 (RTX 5060) and 2.15.0 with ROCm 10.2 (Radeon 780M), which changed together with the vendor: [xvendor_rtx5060.json](cross_chip/xvendor_rtx5060.json), [xvendor_radeon780m.json](cross_chip/xvendor_radeon780m.json) record both versions. The torch version alone: not measured |
| Triton version | does not apply | differs: Triton 3.6.0 against 3.7.1 on the same T4 changed the float32 encoder layer and decode step rows (the MLP kept its bits): [fp2_t4_triton360.json](cross_chip/fp2_t4_triton360.json), [fp2_t4_triton371.json](cross_chip/fp2_t4_triton371.json) | both sides on Triton 3.7.1; another version: not measured |
| driver or CUDA version on the same GPU | does not apply | not measured | not measured |
| Truestar release to release | no promise. Measured: 0.3.0 against 0.3.1, 1 of 8 release corpus cases equal (`logsumexp_rows`, the one case without a contraction) on Windows and on Linux; the other 7 differ by the declared CPU float32 accumulation contract (CHANGELOG 0.3.1, Release bits). With `TRUESTAR_CPU_ACC=float64`, 0.3.1 gives 0.3.0's hash for all 8. 0.3.1 against 0.4.0: 8 of 8 equal on Linux and on Windows. 0.4.0 against 0.5.0 and against the 0.6 tree (59a1238e4): 8 of 8 equal on Linux; Windows not run for these two. Data in [RECORDED.json](release_bits/RECORDED.json) | no promise. GPU rows can move between releases: CHANGELOG.md lists each deliberate one time bit change; not measured release to release | no promise; not measured across releases |

<!-- end scope table -->

## Release to release: a record, not a promise

Truestar makes no promise today that a program gives the same bits on a later release. The 0.3.0
CHANGELOG lists deliberate one time bit changes (exp in CODEGEN 22, CPU float32 products taken exactly
in float64, symbolic shape reductions, convolution weight gradients and others), and nothing stops a
later release from making more.

What exists instead is a record. `scripts/release_bits.py` holds a fixed corpus of small programs, a
CPU set of 8 cases and a GPU set of 16 cases. Weights and inputs come from an integer hash, so they
have the same bytes on every machine and torch version. Each case is imported, compiled with
`deterministic=True`, run twice, and the sha256 of its output bytes is kept. The hashes of each
release, per platform, are in [release_bits/RECORDED.json](release_bits/RECORDED.json).

```
python scripts/release_bits.py check --set cpu     # this tree against every recorded entry
python scripts/release_bits.py record --label X.Y.Z --kind release --source "tag vX.Y.Z"
```

`check` prints one row per case and one column per recorded entry: `match`, `differs (reason)` or
`no record here` (no run of that entry on this platform: a platform difference is never mixed with
a code difference). A difference from a release is declared by a bullet under a `### Release bits`
heading in a newer CHANGELOG section:

```
### Release bits

- `mlp_gelu`, `softmax_head`: why their bits moved
```

The `release-bits` workflow runs the CPU set on Linux and Windows, writes the table to the job
summary, passes on matches and declared differences, and fails on an undeclared one. The GPU set is
written but has not run (no GPU was used for this page); it is owed (OWED_GPU.md).

### Recorded runs

CPU set, `deterministic=True`, every case equal on its two calls. 0.3.0 was recorded on 2026-12-06,
0.3.1 on 2026-12-07, 0.4.0 on 2026-12-08, 0.5.0 and the 0.6 tree on 2026-12-16:

| release | machine | OS | Python, torch, numpy, numba |
|---|---|---|---|
| 0.3.0 | PC, AMD Zen 5 | Windows 11 | 3.12.13, 2.11.0+cu128, 2.2.6, 0.68.1 |
| 0.3.0 | Intel Xeon Platinum 8488C | Linux (Ubuntu) | 3.12.3, 2.15.0+cpu, 2.5.4, 0.68.1 |
| 0.3.1 | the same PC, AMD Zen 5 | Windows 11 | 3.13.14, 2.13.0+cpu, 2.4.6, 0.68.1 |
| 0.3.1 | AMD Ryzen 7 9700X | Linux (Ubuntu) | 3.12.3, 2.11.0+cpu, 2.2.6, 0.68.1 |
| 0.4.0 | Intel Xeon Platinum 8488C | Linux (Ubuntu) | 3.12.3, 2.15.0+cpu, 2.5.4, 0.68.1 |
| 0.4.0 | the same PC, AMD Zen 5 | Windows 11 | 3.13.14, 2.13.0+cpu, 2.4.6, 0.68.1 |
| 0.5.0 (tag v0.5.0, c826d827) | Intel Xeon Platinum 8488C (AWS c7i.16xlarge) | Linux (Ubuntu) | 3.12.3, 2.15.0+cpu, 2.5.4, 0.68.1 |
| 0.6 tree (59a1238e4, `tree` entry) | the same Linux box | Linux (Ubuntu) | 3.12.3, 2.15.0+cpu, 2.5.4, 0.68.1 |

| case | 0.3.0, both machines | 0.3.1, both machines | 0.3.1 with `TRUESTAR_CPU_ACC=float64`, both machines |
|---|---|---|---|
| mlp_gelu | 3782d5fd2629c43f | b6c434b8ade9999e | 3782d5fd2629c43f |
| softmax_head | ac7f7f6749ad5b73 | 43c24720e79c4c91 | ac7f7f6749ad5b73 |
| layernorm_tanh | 6160ec5d933d9473 | f29ed0b7d35efc0a | 6160ec5d933d9473 |
| rmsnorm_gated | fd7d4d94285cd484 | 887d83c20b892077 | fd7d4d94285cd484 |
| causal_attention | 78136bc230ee3e8b | 229118c3f0712834 | 78136bc230ee3e8b |
| conv_pool | c077db5309d2f4a4 | 2e504266119f174b | c077db5309d2f4a4 |
| logsumexp_rows | 1e1f34961be119f4 | 1e1f34961be119f4 | 1e1f34961be119f4 |
| mlp_grad | 5807844f994d8032 | 6ceeab7db8e9213c | 5807844f994d8032 |

What this shows, and only this: each release gave the same bits for all 8 cases on its two machines,
which differ in OS, CPU vendor, Python, torch and numpy. 0.3.1 differs from 0.3.0 in the 7 cases that
hold a matmul, linear, attention or convolution, the declared CPU float32 accumulation contract
(CHANGELOG 0.3.1); `logsumexp_rows`, which has none, keeps its hash. Under
`TRUESTAR_CPU_ACC=float64`, the 0.3.0 contract, 0.3.1 gives 0.3.0's hash for all 8, so the 0.3.1
rewrite of the log and cos kernels moves none of these cases. The `0.3.1` entry of RECORDED.json is
the release; the `tree` entry is the development snapshot the tests compare against, the same hashes
until the next development tree records its own. 0.4.0 gives 0.3.1's hash for all 8 cases (the second
column) on both of its machines. 0.5.0 and the 0.6 tree give the same 8 hashes again on Linux; their Windows runs are not recorded. The `tree` entry now holds the 0.6 tree's Linux run only. 8 cases is a small corpus: matching cases say these
programs kept their bits, not that every program did.

## Not covered

* Bitwise equality with eager PyTorch, `torch.compile` or float64.
* Models with data dependent control flow, and training runs longer than one step, in any row above.
* Anything on a GPU, CPU or software version not named in a cell.
