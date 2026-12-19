# Changelog

All notable changes are listed here. Versions follow semantic versioning
(docs/QUALITY_BAR.md, never introduce #9). Numbers come from the dated status log in
[docs/QUALITY_BAR.md](docs/QUALITY_BAR.md).

## 0.7.1 (2026-12-19)

A patch release for faults found by the nightly upstream canary and a fresh install audit on the
newest released packages, each reproduced on the PyPI 0.7.0 wheel before it was fixed.

- **onnx 1.24 (released 2026-12-18).** onnx 1.24 evaluates files with its opset 29 schemas, which
  pass CausalConvWithState `dilation` and LinearAttention `v_num_heads` to every call. The float64
  rules of conform/onnx_ref64.py did not take them, so every linear attention, Mamba2 and Qwen3.5
  hybrid ONNX export fell from `verified` to `runtime_only` (TS1786, a planted lowering error no
  longer refused with TS1418). The rules take the defaults and refuse any other value (TS1786).
  onnx 1.24's own LayerNormalization also computes in float32 (stash_type 1): the "file in float64"
  step now evaluates LayerNormalization and RMSNormalization in float64 from their ONNX definitions
  (a LayerNorm file: 1.8e-3 back to 1.3e-13). docs/COMPATIBILITY.md lists onnx 1.24.
  tests/test_onnx_ref64_norms.py.
- **wav2vec2 and HuBERT on transformers 5.0 to 5.22** (5.20.2 is the newest release for Python
  3.10). Those releases draw `torch.rand([])` for LayerDrop in eval mode and never read it; the
  import kept the draw and gave the program an `rng_key` input, so `ir.run(prog, x)` and the
  compiled call were refused with TS023. A draw no output reads is now removed with the ops computed
  from it, and the key input goes when nothing reads it. tests/test_import_random.py.
- **Idefics2, Idefics3 and SmolVLM on transformers 5.0 to 5.22** import as a `ProgramChain` (a
  boolean mask gather in the vision embeddings); the values were right, but `ir.grad` of a chain
  failed with a bare AttributeError and `CompiledChain` had no `report`. `grad` now refuses a chain
  with TS023 and `CompiledChain.report` combines the parts' reports.
- **Tests on transformers 5.20.2.** The cached decode references of tests/test_hf_cache.py and
  tests/test_hf_anchored.py passed the cache as `cache=`, which 5.20.2 swallows, so the reference
  decoded without a cache (Truestar's own logits were right: 4e-16 to 1e-15 from the uncached
  forward on every family); they now use `hf_cache.cache_keyword` and `hf_cache.output_cache`. The
  Gated DeltaNet function test repeats the key heads when the installed layer does. The phi3
  longrope references pin transformers' float32 long table, which 5.0 to 5.20 recompute on every
  call.
- The witness workflow also runs on a push to main that touches the source, so a release is
  witnessed before its tag. Bits same.

## 0.7.0 (2026-12-18)

The canonical kernel set digest moves from 8030a401369bc764987e0bb4 (0.6.0) to
5bb4ee92cf67f48b84196090. Every entry that moves it is marked **Bits changed.** below. Speed numbers
in this section are dev timings on the named GPU or CPU, not rows of an official pass.

### Program images: a later process launches a checked call without building its plan

- **Default changed.** After a call whose float64 check was stored or whose check receipt was reused,
  the plan runs once more under a launch recorder and the call is saved as a program image
  (compiler/image.py): every launch with its binary, entry, grid, block, shared memory and parameter
  bytes, each pointer named as an input, stored constant bytes or scratch. The recording checks
  itself (two replays on copies of the inputs with the scratch filled with 0xFF and 0x5A must give
  the plan's bits, the constant bytes must not change) and refuses any launch it cannot describe. A
  later process loads the image for its first call only when the receipt stands and every binary
  hashes to the receipt's, replays it and accepts only the recorded bits; anything else builds the
  plan as before. Images are written as the process ends (`TRUESTAR_IMAGE_RECORD=now` writes at
  once) and `TRUESTAR_IMAGES=0` turns them off. A recording with a torch operator outside the
  recorded launches is refused, a graphed program's first call builds its plan, and
  `clear_memory_cache` writes the queued images first. New code TS1358. L40S, 1500 MHz: resnet18 warm
  start 0.99 to 0.07 s, decode warm 0.46 to 0.04 s, resnet18 artifact load 1.02 to 0.06 s; cold first
  calls about 40 to 80 ms slower. docs/COMPILER.md (Program images), tests/test_program_image.py.
- Warm path hashing encodes tensors without a copy and computes digests on threads; small canary
  inputs and fingerprints stay on the host. Same digests, same values. tests/test_warm_hashing.py.
- An artifact file checked in full leaves a stat memo (device, inode, size, mtime, ctime, settled for
  2 s), so an unchanged reload skips the file checksum and program hash (`TRUESTAR_ARTIFACT_MEMO=0`
  always hashes); mlp artifact load 39 to 19 ms. Source files of the compile cache key are memoized
  by the same stat rule (`TRUESTAR_SOURCE_MEMO`), and a tree changed in the last 2 s is always read.
  tests/test_cache_sources.py.

### Attention

- **Bits changed.** The exact delta row sums of the attention backward run as a fixed pairwise tree
  inside groups of 16 keys, the groups joined in key order, instead of a 16 column ones product. The
  bits follow the keys alone (not the tile, warps or GPU). With graph slots that return views of one
  storage without a copy (next item), D128 causal B4 S4096 bf16 steps go from 5.22 to 4.66 ms and
  B1 S16384 from 18.81 to 17.05 ms (L40S). tests/test_attention_bwd_delta.py.
- A graphed program's own pool slots return views of one storage as views (dq, dk and dv of one
  attention gradient), so the 0.14 ms copy per step is gone. tests/test_graph_own_pool.py.
- **Bits changed** (kernel set only; outputs equal the old path's bit for bit). A boolean attention
  mask is read by the CUDA kernels as its bytes, loaded as aligned 32 bit words (an 8 bit load
  reordered the tensor core sums by 1 ulp), so the bool to bfloat16 copy per step is gone; one range
  scan serves the forward and the backward of a masked training step. Sliding window D128 B2 S8192
  3.44 to 2.77 ms, document mask D64 B4 S4096 1.76 to 1.66 ms (L40S). In the cross vendor mode masks
  keep their float copy (round once kernels take float inputs). tests/test_attention_mask_scan.py,
  tests/test_attention_mask_ranges.py.

### Decode (S4)

- **Bits changed** (kernel set only; tokens unchanged). The take rows verdicts are kept in the flag
  arena (one verdict copy per replay, no stack kernel, no memsets), and the weights of the next
  product are read into L2 on a side stream during attention (compiler/weight_warm.py, reads only).
  tests/test_verdict_arena.py, tests/test_weight_warm.py.
- Grouped query heads are folded under a shared mask row range (a decode step's causal mask row), so
  B8 attention no longer runs one program per query head; decode tile fill 1.0. Same bits as
  unfolded. gptfast B8 1.71 to 1.61 ms, gen128 B8 216.4 to 196.0 ms, gptfast B32 2.65 to 2.47 ms
  (L40S). tests/test_gqa_decode_fold.py, tests/test_half_k_chunks.py.

### Training (S1)

- **Bits changed.** Looped column sums (bias and norm weight gradients) run as a wide program that
  writes out the row program's own sum tree over (128, 16) blocks, with the same bits, including sums
  over a split reduced axis of [B, T, C]. The thread order is chosen at launch for the installed
  Triton (3.6 or 3.9); other releases, unit strides along the sum and unaligned inputs keep the row
  program (`CompiledKernel.rows_art`). ViT B32 column sums 6.48 to 3.12 ms, step 38.80 to 36.15 ms
  (L40S). tests/test_wide_column_sum.py.
- Tuning config checks compare output bits, not values: torch.equal called a NaN unequal to itself,
  so an epilogue giving NaN on the seeded operands refused every tile, including tiles with the
  default's bits. tests/test_kblock.py.

### CPU executor (S7)

- A decode step on the CPU keeps one stack array for the KV caches and reuses it while no caller
  holds its result (a held result makes the call run as recorded), checks constants by version
  counter, makes each numpy view once and runs small gathers serially; a CPU program reads its
  environment switches once per change. CPU decode 0.72 to 0.63 ms, mlp forward 1.06 to 1.04 ms
  (EPYC 7R13, 2 threads). tests/test_cpu_tape_decode.py, tests/test_cpu_call_env.py.

### Data loader (A8)

- `Loader(device_permute={field: axes})`: workers ship the decoded [H, W, 3] and the GPU does the
  transpose and `device_scale` in one pass. `ScaleToFloat32` is a transform with a batch form written
  into the worker's slot. Bits equal the host path. tests/test_dataio_device.py.

### Quantized and float8 models

- **Bits changed** (by one new static kernel template; no generated kernel changed). A cast to
  float8_e4m3fn is a kernel op (`rnd_float8_e4m3fn`): nearest even, saturating to 448, inf and NaN to
  NaN, exact in both float64 references, on the bits in numba and Triton. Kolibri 1.1's compiled CPU
  float32 program has no fallback left. tests/test_float8_cast_kernel.py.
- Native MXFP4 and NVFP4 W4A4 linear layers: a folder with 4 bit input activations (ModelOpt NVFP4,
  compressed tensors MXFP4) loads as QuantizedLinear on the file's bytes, with the format's
  activation rule in the float64 reference and the FP4 kernel on CUDA where it compiles (MXFP4 sm_89
  and later, NVFP4 sm_100 and later); weights only FP4 folders stay TS464. KV cache and activation
  scales the native model does not use are listed as ignored (TS466). docs/QUANT.md,
  tests/test_quant_native_fp4.py.
- A compiled GPTQ model with its region references on the GPU no longer raises TS1655 (the
  quant_linear bound read freed inputs). tests/test_quant_native.py.

### Shapes, imports and model coverage

- `truestar.compiler.growing.compile_growing`: a size beyond every declared range grows a range
  segment, a shape no range takes compiles statically, and a traced Python branch no example took is
  traced on first use; every result is bitwise the static compile of its shape (`prove`, TS1426),
  bounded by max_programs (TS1420) and max_branches. Longformer with and without global attention
  runs through one handle. docs/DYNAMIC_SHAPES.md, docs/tutorials/any_shape.md,
  tests/test_growing_shapes.py.
- Traced import: a size given as a one element integer tensor (arange, zeros, narrow and others) is a
  checked decision; an option stopped by a traced count passes to the next option; decisions of a
  model traced on CUDA compare on the host. index_put with several integer indices on neighbouring
  dims becomes one index_copy (was TS860). tests/test_index_put_multi.py.
- The full eval forward of Faster R-CNN, RetinaNet and Mask R-CNN imports through `ir.import_traced`
  (torchvision nms and roi_align recorded as plain tensor ops, box counts checked) and matches PyTorch
  float64 within 1e-8. A compiled float32 program of a whole detector is not claimed (TS2178).
  tests/test_detectors_traced.py.
- A scalar require and an integer or bool flip run as exact device steps, not float64 fallbacks
  (Mistral Large 4 with vision has no fallback left). tests/test_int_device_steps.py.
- A float32 interpolation table inside a float64 import that float32 would round is kept exact;
  Nemotron Parse now matches at 1.1e-15 (78 of 80 rows of the top 80 probe; deepseek_v41 recorded
  impossible with its reason). tests/test_interp_exact_table.py, docs/MODEL_COVERAGE.md.

### Numerics checks and fixes

- Every fresh Lumen assemble disassembles its cubin and holds each fused multiply add to the ones the
  PTX spells (TS1605 for any other); E1 tile kernels load the pinned ptxas cubin instead of the
  driver's JIT. `scripts/lumen_fma_audit.py` audits a corpus or a Triton cache. docs/LUMEN.md,
  tests/test_fuseaudit.py.
- `lumen/sametree.py`: a same bits certificate for two schedules of one tile kernel, read from both
  PTX texts; `scripts/lumen_same_tree.py --time` launches the certified schedules and checks their
  bits. Not on a launch path yet. tests/test_sametree.py.
- Strict float32 products of up to 8 rows with K above 16384 no longer refuse their own default
  config: `_small_m_config` doubled SPLIT_K past MAX_SPLIT_K (to 32, 64) and the launch raised
  TS2212. The split is capped. tests/conformance/test_sem_rivals.py,
  test_a_long_k_takes_at_most_the_largest_split.
- Lumen routing (`TRUESTAR_LUMEN=1`) binds positional inputs in the kernel's declared order. It
  bound them by sorted name, so a kernel declaring y before x raised ShapeError (180 of 2880 sweep
  rows). tests/test_lumen_core.py.
- New certificate `proofs/certs/ro_pairs.json` for the rsqrt and sigmoid pairs plus exp, log, erf
  and tanh: the charged constant covers the derived bound and the test's own rounding (checker rules
  rel_invert, rel_dist). The GELU recount is recorded in docs/data/gelu_uncertified.json and
  docs/ROUND_ONCE.md.
- Round once cos and sin with an exact pi/2 reduction for |x| up to 2^24 (beyond it a compiled kernel
  refuses the angle), checked over every float32 input in that range; same bits mode now compiles the
  RoPE policy of the RL pair. tests/test_roundonce_trig.py, tests/test_rlpair_xvendor.py.
- The kernel set ID hashes a file again when it changed within 2 s of the read (a same size rewrite
  inside one mtime tick served the old digest). tests/test_kernelset.py.
- A fresh reproduction of docs/SEMANTICS.md, written from the text alone, runs as a conformance set
  on the CPU and CUDA (121 tests, 151 of 275 SEM ids); its disagreements are strict expected
  failures naming the finding. tests/conformance/test_sem_fresh.py, docs/SEMANTICS_COVERAGE.md.
- With rowcasts left out, rowloads joined an RMSNorm forward mean to the kernel storing its 16 bit
  output 8 wide, another sum order (step 2 losses differed on the A10G and the L40S). Such a norm
  now stays apart. tests/test_update_bundles.py.
- Metal compile cache keys read the attention measurement hooks, not the threads constant.
  tests/test_cache_key_switches.py.

### Weights loaded from files take in place writes

- A safetensors or GGUF leaf loaded without a cast was a view of a read only file mapping, so the
  first in place write (a weight sync, a CPU optimizer step, `param.add_`) ended the process with
  SIGSEGV. Both map private copy on write: loads stay zero copy, the file never changes.
  tests/test_loader_writable.py.

### Exact RL rollouts

- `truestar serve --rollout --model FOLDER`: a rollout server on the same policy programs (GET
  /v1/policy, POST /v1/weights, POST /v1/rollouts with float64 logprobs, masks, routes and the policy
  version), a binary weight sync with a `base` digest checked before any write, and
  `RolloutClient` / `RolloutPool` that key draws by the row in the whole batch, so a pool's rollouts
  are bitwise one server's. `gather_tp`, `shard_experts`, `gather_experts` (TS1834). SmolLM2-135M on
  an A10G, 2 servers, 3 updates: 0 of 2048 tokens differ from the trainer's recomputation in bf16 and
  f32, importance ratio exactly 1. docs/ONPOLICY.md, tests/test_rlpool.py.
- `onpolicy.tp.tp_generate` and `tp_score`: sampling at TP 1, 2 or 4 (inline, gloo or NCCL ranks),
  bitwise the trainer at TP 1. TinyLlama 1.1B at TP 2 over NCCL on 4x L40S: 384 of 384 bitwise in
  bf16 and f32. An exactness reference without a KV cache, not a fast sampler. tests/test_onpolicy.py.

### Tensor parallel and distributed

- `treedot.TreeLinear` (row and column layers) and `treedot.capture` (CUDA graph replay with the
  collectives inside); whole layers from 256 rows run as G / 2 entries, a rank with 4 or more 16 bit
  blocks sends their float32 root, and the row layer runs in 4 row pieces from 1024 rows. Same bits
  at W 1, 2 and 4. 4x L40S, Llama 3 8B MLP shapes: at 16 tokens the tree ties or beats the fastest
  DTensor side (against a plain F.linear plus all_reduce the margins are 0.78x to 1.11x); at 2048
  tokens it loses (0.68x to 0.98x). docs/PARALLEL.md, tests/test_treedot.py.
- Hang diagnosis follows NCCL collectives to device completion, and a crashed rank's queued device
  collectives no longer count as where the job waits. tests/test_diag_collectives.py.
- Pipeline at 3 and 4 NCCL ranks, context parallel at 2 and 4 GPUs and expert parallel at 2 and 4
  GPUs are bitwise the one GPU step (measured; expert parallel is slower than one GPU on PCIe).
  tests/test_pp_gpu.py, tests/test_context_parallel.py.

### Agent and output surface

- One output vocabulary: `--format text|json|agent|auto` on every reporting command and
  `--json-out PATH` (`--json` still works and warns TS2720 for one release); `CheckReport` renders in
  notebooks; `TRUESTAR_LOG` replaces `TRUESTAR_PROGRESS` (the old name is read for one release);
  `truestar --sandbox COMMAND` refuses network access, writes outside the working directory and GPU
  requests (TS2721, TS2722). docs/CLI.md, tests/test_output_vocab.py.
- The switch table goes from 162 to 116 switches: 42 measurement and same bits switches became module
  constants and are no longer read from the environment, and 11 `TRUESTAR_BENCH_` names fall under
  one prefix rule. Defaults, bits and default cache keys do not change. docs/SWITCHES.md,
  tests/test_switches.py.
- MCP server v2: the 2026-07-28 stateless requests, `server/discover` and cache hints next to the
  2025 handshake; new tools environment, compile_native, run_artifact, certify and bisect; an output
  schema on every tool; progress, cancellation, resources and the tasks extension. `--impl auto` now
  picks the built in server. docs/MCP_SERVER.md, tests/test_mcp_v2.py.
- `truestar agentlog`: record an agent run (model replies as bytes, tool outputs fed back) and replay
  it to its first divergent step; `evalcert spread` and `--runs N` for zero spread evals (TS2740 to
  TS2751). docs/REPLAY.md, tests/test_agentlog.py.
- `truestar evidence`: a reproducibility evidence report for a .tsx artifact (TS710 to TS716).
  docs/EVIDENCE_REPORT.md, tests/test_evidence.py.
- Serve receipts per request (engine and HTTP): each condition with its BITS_SCOPE verdict and test,
  a digest outside timing, and `truestar serve --receipt-diff` (TS2760 to TS2766). docs/SERVE.md,
  tests/test_serve_receipt.py.
- `truestar attest numerics` (a signed numerics predicate), `attest mlbom` (CycloneDX 1.6 ML BOM) and
  `attest spdx` (SPDX 3.0.1 AI profile) (TS2780 to TS2784). docs/ATTEST.md,
  tests/test_attest_numerics.py.
- The release bits corpus of 0.5.0 and the 0.6 tree is recorded on Linux: 8 of 8 equal to 0.4.0.
  docs/BITS_SCOPE.md, tests/test_release_bits.py.

### Referee audit suite

- `truestar referee suite record|verify|cross`: a fixed set of request logs recorded on one device
  and checked on another against what was planted; `--plant-replay K` plants a fault in the
  verifier's own replay, which bisection names as the replay's; `--device auto` on every referee
  command. L40S, A10G and a CPU verified each other's suites 37 of 37 as planted. docs/REFEREE.md,
  tests/test_referee_suite.py.

### AMD preparation (opt in, not yet run on an AMD GPU)

- `truestar.lumen.amd`: a bitwise CPU reference corpus of Kiln code objects (79 cases for gfx1103,
  gfx942, gfx950 and gfx1100, every object through the ISA lint and the IR simulator), a HIP module
  loader (`TRUESTAR_HIP_LIB`), a rebuild compare for a second copy of the pinned LLVM
  (`TRUESTAR_KILN_LLVM`, another version is TS1613) and the Triton same bits check on the same
  inputs. No default program imports it. docs/LUMEN.md, tests/test_lumen_amd.py.

### Lumen and GEMM

- `TRUESTAR_LUMEN_SPLIT_ALL_M` (off): every strict float32 GEMM with K above 256 sums in the declared
  split order whatever its rows, with three forms of the chunk total (registers, per thread memory,
  a workspace) timed per shape. Measured on an L40S it makes the S6 B64 launches 1.5 times faster
  and the square 2048 float32 product 4.6 percent slower, so it stays off.
  tests/test_lumen_gemm_f32.py.
- A clean AOT library build replaces only its own arch's shipped Lumen validations
  (`lumen/shipped/VALIDATION_ARCHS.json`); an sm_86 rebuild deleted the sm_89 ones.
  tests/test_lumen_shipped_keys.py.

### Benchmarks and test tooling

- S3 and S8 bench harness: each long row (S3 S 8192 and above, S8 T 4096 and above) runs in its own
  process for every framework, the JAX child gets a 0.95 memory pool and refuses to fall back to the
  CPU. The S3 PyTorch and JAX gate file now runs with 0 error sides. tests/test_bench_v2_s3.py,
  tests/test_bench_v2_s8.py.
- The S6 loop rows time `CompiledTrainStep(repeat=100)` as a Truestar side; the A8 rows give every
  framework its own uint8 and whole batch cells (docs/BENCHMARKING.md).
- `scripts/bench_check_cost.py`: a gate script for what the live checks and checksums cost. The
  claims page fills a GPU row from its measured file. OWED_GPU.md holds the new T4, A10G and L40S
  records. tests/test_bench_check_cost.py, tests/test_claims_page.py.
- `scripts/gpu_suite.py` runs the GPU suite as bounded test sets, one process each with one shared
  kernel cache, then the serial files. tests/test_gpu_suite_runner.py.

### Known issues

- **Program images not taken.** A program whose steps run torch's own copy kernels (the encoder row:
  permute or transpose then reshape) is refused an image and builds its plan as before; the mlp warm
  and load rows stay above the rival on dev numbers. Cold first calls pay about 40 to 80 ms for the
  image bookkeeping.
- **JAX rows over the card's memory.** On the 48 GB L40S the S8 qwen3 T16384 bf16 train and T8192
  float32 train JAX sides and the S3 float32 S16384 D64 XLA sides still ask for more than the card
  and stay `error` sides; the S8 gate files stay PROVISIONAL.
- **Two open GPTQ refusals** (no wrong number is returned): Qwen2.5 0.5B GPTQ at B8 with a 133 slot
  cache misses the fused rotary and attention decode bound (0.00927 against 0.00353), and its
  bfloat16 end to end check reads 0.574 against 0.1 with every region matching.
- **Signed zero and NaN payload on CUDA.** 14 cases where a CUDA kernel stores +0.0 for -0.0, one
  2^127 sum the check refuses, and CUDA amax returning 0x7FFFFFFF instead of the first NaN's payload
  are strict expected failures in tests/conformance/test_sem_fresh.py and tests/test_signed_zero.py.
- **`scripts/roundonce_measure.py speed` on an L40S** fails on its first launch with "Triton Error
  [CUDA]: invalid argument"; not triaged (OWED_GPU.md).
- **TP at 2048 tokens.** Single tree layers lose to DTensor at 2048 tokens (0.68x to 0.98x on 4x
  L40S); the 16 token wins are against DTensor, not against a plain F.linear plus all_reduce.
- **Windows CI runners.** Worker crashes with code 0xc000001d and bf16 oneDNN "could not create a
  primitive" errors come from the runner's CPU and pass on a rerun of the failed jobs.
- **tests/test_lce_loss_part.py** (products_parts_off, s6_shape) still fails only inside full GPU
  suites and passes alone; tests/test_symeq.py can run out of its time budget under load.
- **No H100 or AMD GPU records in this release.** The H100 rows and every AMD device check of the
  Kiln corpus are not run.
- **GPU test suites at the release commit** (our own boxes; GitHub CI is CPU only). L40S, four slices
  and a serial pass: 22,880 passed, 8 failed. Every red was classified: test_symeq row tile cases ran
  out of their time budget under load and pass alone; four attention and region checks were answered
  by a program image from another test process of a shared compile cache (those tests now run with
  images off); tests/test_sharded_step.py [4-cpu-2.0-adamw] times out its 60 s rendezvous while rank 0
  builds the CPU kernels on a cold numba cache and passes warm.

## 0.6.0 (2026-12-16)

### Cross entropy keeps the target class gradient at any margin

- **Bits changed.** Cross entropy lost the gradient of the correct class when the model was very
  confident: in float32, bfloat16 and float16 from a margin of about 17 between the correct class's
  logit and the others (wrong by up to 93 percent near it, exactly 0 from about 20), in float64 from
  about 37 (0 by 40), and the reported loss of such rows was 0. Every path computed `p_t - 1` or
  `log(sum)` after `1 + rest` had rounded to 1. Now the entry whose probability is above one half
  takes `-(sum of the other probabilities)` for its gradient and `log1p(other / p_t)` for its loss
  (new `truestar.softmax_stable`): the IR reference, the log_softmax and fused cross entropy
  gradient rules, the linear cross entropy lowering, the CPU index functions, the compiled log_softmax
  kernel (a third reduction) and the CUDA row kernel. Every other entry keeps its operations and so
  its bits. grad_check's float64 reference runs under the same forms, so it now flags torch's own
  cross entropy on such rows (TS182). tests/test_ce_stable.py.

### Order free sums are checked against their own proven bound

- In same bits mode (`order_free=True`, `same_bits=True`, `policy_invariant=True`), a kernel output
  that is one order free sum was compared with float64 by a relative tolerance, so a correct sum
  whose row cancels (the row sum of a layer norm output, about 1e-6 from terms of size 1 to 60) was
  refused with TS200 as a code generator bug. It is now held to the osum's proven bound, n 2^(L-1)
  plus half an ulp (docs/TOLERANCE.md, Order free sums): such a sum is returned and warns once per
  kernel with the new TS212 `kernel_osum_cancels`, naming the row, the error, the bound and the
  condition number. The check is also stricter where rows do not cancel: an osum off by more than its
  bound is refused even inside the old tolerance. SEM-OSUM-3 changed from refused to returned within
  its bound with TS212. Use `order_free="binned"` for the exact sum rounded once.
  tests/test_osum_bar.py.

### Several training steps per call

- `CompiledTrainStep(step, device, graph=True, repeat=N)` runs N steps per call and, with a graph,
  records the N steps in one CUDA graph: a call is one replay, with no Python and no host launch work
  per step. Every step launches the kernels of a single step on the values the previous step left, so
  the params, optimizer state and loss after N steps of one call have the bits of N calls of a
  `repeat=1` step; the capture check compares the first replay with N plain steps. A batch tensor
  of the step's rank is read by every step, one with a leading dim of N gives step k its slice `[k]`,
  and `lr` is a float or N values. Branched replay records every step's values afresh
  (`Recorder.new_call`). Default `repeat=1` is unchanged. tests/test_train_repeat.py.
- Small float32 products of the compiled linear cross entropy (fused_ce `small_fit`) take tiles down
  to 16 x 16 until they have 64 programs: the logits of a 64 row, 10 class head over 512 features ran
  as one 64 x 64 program, 60 us of the 160 us S6 training step on an L40S, now 15.6 us. Only BM and BN
  move; the K walk and so the bits are the table's. tests/test_lce_small_tiles.py.
- Strict float32 contractions on GPUs with more SMs than the 70 SM reference (`_wide_sm_ieee`): a
  launch with at most a quarter wave of programs halves its tile, down to 16, until it fills the SMs
  once. The S6 step's 512 x 512 weight gradient with the AdamW update in its epilogue ran 32
  programs on 142 SMs, 26.5 us, now 8.5 us. Only BM, BN and the warps move (no split K), so the bits
  are the reference tile's; the reference plans and the kernel set digest do not change.
  tests/test_wide_sm_tiles.py.
- Branched replay orders a plain copy node outside the plan's steps on the bytes it reads and writes
  (compiler/branched.py `copy_accesses`) instead of as a barrier. Every step of a captured training
  step ended with two such barriers, the index check flag copied to pinned host memory and the
  conversion before it, so a repeat=N graph could not start a step's first products while the step
  before still ran its grad norm tail. A bool flag is now copied as it is (compiler/runtime.py), one
  copy node and no conversion kernel. S6 MLP on an L40S, 100 steps per graph: AdamW 106 to 87 us per
  step, SGD 101 to 80 us. The kernels and their bits do not change. tests/test_branched_copies.py.
- The mean loss of the compiled linear cross entropy (the sum of the row losses over the count) is a
  declared part of its own (`branched.declare`) when the products declare none (the torch 2.15
  default, `lce_parts_on` false), so in a branched replay the products after the step wait for its
  gradients and not for its loss: the S6 MLP step, 100 per graph on an L40S, 4.4 us (AdamW) and 3.9
  us (SGD) less per step than the same ops undeclared. The same torch ops in their out forms, the
  same bits. tests/test_lce_loss_part.py.
- **Bits changed.** The logits of a small strict float32 head (fused_ce `ksplit_of`,
  `_lce_gemm_ks`): a head of at most 64 classes, with no accumulate and no scale, splits its
  sum over k into up to 8 chunks of at least 32, each one fused multiply add chain over its k
  ascending, the chunk sums added in one fixed order in the same program. The split count follows the
  classes and k only, so a row's bits do not depend on its batch or the GPU. L40S: the S6 head (64 x 10 over 512) 15.6
  to 8.2 us; 33 x 7 over 1000 36.5 to 17.5 us. tests/test_lce_ksplit.py.

### Same bits mode: one answer on the CPU and the GPU for fused kernels

- In same bits mode (`deterministic=True` with `math="round_once"`, the referee's and the cross
  vendor mode's set) the 'cpu' backend computes every add, sub, mul, div, maximum and minimum as one
  IEEE float32 operation with float32 constants, as the Triton kernel does, and both backends store
  every NaN of a float output as the canonical quiet NaN. Before, a fused float32 kernel such as
  `sigmoid(x) - x / 3` or a layer norm gave 1 ulp other bits on the CPU than on an L4 or an A10G on
  8 to 48 percent of the elements (the numba kernel kept intermediates in float64 until the store;
  neither side contracted anything), and NaN bits differed (Triton float32 0x7FFFFFFF, numba bfloat16
  0xFFFF). Measured on an L4: 120 of 162 probe cases differed, 0 after. Bits change in this mode only:
  CPU kernel values and NaN bits on both backends; the default mode, round_once alone and
  deterministic alone keep their kernel bodies and numba keys. The Triton prelude every generated
  kernel carries gains the one helper (`_ts_to_f32c`), so every generated kernel's source hash and
  the kernel set digest change (71079ef4e7dadbae868a3ae0 to bd23086739ae91aedabcdd4b,
  canonical env); outside same bits mode the helper is never called. docs/ROUND_ONCE.md ("Fused kernels in same bits
  mode"), tests/test_same_bits_fused.py.

### A 16 bit argmax is judged by value within a proven band

- The end to end check compared an argmax (argmin) index of a float16 or bfloat16 program with
  float64's at tolerance 0, so a correct kernel was refused when two values float64 tells apart are
  equal after 16 bit rounding: the first index wins there (SEM-ARGMAX-2, as torch does). gptfast
  generation at batch 32 hit it (two logits 0.0057 apart, both 2.1875 in bfloat16). An index is now
  accepted when its float64 value lies within half a working dtype step at the float64 extreme plus
  the error bound of the kernel that produced the values (its region check tolerance), named as a
  near tie (TS783, `near_ties`) and replayed downstream; outside the band it is refused with the rule
  in the message. The band holds no measured term. float32 keeps the noise verdict. docs/SEMANTICS.md
  SEM-ARGMAX-6, tests/test_argmax_tie_16bit.py.

### Split KV decode skips key blocks masked for every row

- A split KV decode attention whose score is masked to minus infinity by conditions that do not read the
  scores (a static cache with a position mask, a bool attention mask) now tests each key
  block before reading its keys: when every score of the
  block is masked for every row of the program, the block is skipped (kernel/triton_backend
  `DECODE_SKIP_MASKED`). A skipped block adds nothing to the online softmax (its exponentials are zero
  and its running maximum stays), so the output is the same bits as the full walk. The test reads only
  the mask (with the scores taken as zero); the keys, the values and both products of a skipped block
  are not read or run. gptfast
  decode at batch 32 with 2048 cache slots and 1025 live: attention 181 to 92.5 us per layer, the step
  3.247 to 2.562 ms; batch 8 1.935 to 1.732 ms (L40S, clocks 1500 MHz, graphed, dev timing). Bits
  change for split KV decode kernels with a mask (one more branch); outputs do not.
  tests/test_decode_skip_masked.py.

### Paged attention on 16 bit pools runs its own kernel

- `truestar::paged_attention` with float16 or bfloat16 query and pools on CUDA ran the float64
  reference rounded, which reads the table on the host, so a compiled program holding it could not be
  graphed (TS800). It now runs a chunked kernel (serve/paged.py `_cuda16`): the row's blocks in chunks
  of `PAGED_CHUNK_KEYS` slots, one program per (row, KV head, chunk) with the group's query heads on
  tensor core products, then the chunks merged in order. The chunks follow the row's own position, so
  a row has the same bits alone, batched, under any table width or pool. float32 keeps its kernel and
  its bits. tests/test_paged_16bit.py.

### Grouped query attention layers split a shared mask once

- Layers that pass the same attention mask to grouped query attention (enable_gqa) now share one
  split of it (ir/importer.py `_gqa_grouped`). One split per layer gave a bool mask one cast per layer
  to the float form kernels load: eight launches per gptfast decode step. Plans change (fewer steps);
  kernels and outputs do not. tests/test_gqa_mask_once.py.

### index_select and embedding rows as a plain row copy

- index_select of a contiguous tensor by a contiguous index, and ``x[i]`` with one index tensor on
  dim 0 (an embedding), run a row copy kernel (compiler/gather_native `TAKE_ROWS`): the input seen as
  [A, N, C], one load of the index per row. The general gather kernel unravels five row dims per
  element and took 21 us for one row of a [2048, 64] rotary table and 7 us for one causal mask row;
  the row copy takes 2.4 and 2.3 us (an 8 row embedding 8.3 to 3.1 us; L40S, 1500 MHz, graphed). The
  same bounds rule and flag; a copy changes no bit. tests/test_gather_native.py.

### argmax and argmin of a few long rows run in chunks

- argmax and argmin over at most 128 rows of at least 4096 elements (a decode step's vocabulary) run
  in chunks of 2048 per program, each chunk reduced by the one program rule, then the chunks merged in
  order (compiler/gather_native `ARG_SPLIT_CHUNK`): the first extreme, NaN first, the same index as
  the one program walk. One program per row read 32000 logits alone: 28.5 us at batch 8, now 12.7 us.
  tests/test_gather_native.py.

### Data loader (A8)

- Process workers run on `truestar.data.workers.WorkerPool`: one pipe per worker, a job goes to the
  worker with the fewest unanswered jobs, and the loader reads a job's answer from its own worker's
  pipe. No queue or manager threads, so the main process spends far less per batch; float32 rows of
  128 features (batch 256) went from about 1.1 to 2.0 million samples/s with 2 to 8 workers on an
  8 vCPU L40S host (dev timing). A dead worker still raises TS1384.
- Process workers start the next epoch's first batches while the current epoch drains; the next
  iteration uses them only when it asks for exactly those jobs.
- With `pin_memory=True` and a `device`, shared memory slots are page locked once and batches are
  copied to the device straight from their slot (no staging copy); a slot is reused only after an
  event behind its copy says the device has read it.
- `Loader(device_scale={field: s})`: a uint8, int8 or int16 field ships as it is and becomes float32
  `field * float32(s)` where the batch lands, bit equal to the same product in numpy (every value of
  each dtype tested on the GPU; every image of both A8 JPEG data sets checked batch for batch). JPEG
  224 px, batch 64, 4 workers to CUDA: 4.5k to 8.4k or more samples/s, because the float32 multiply of
  the transposed image was 70 percent of each worker's per sample time (dev timing).
- Whole batch reads (`ArraySource.get_batch`) and `RandomCropFlip.batch` build their output in the
  worker's shared memory slot, so the batch is not copied again. Bits unchanged.

### CPU bits on arm64 (row J4)

The CPU bits corpus ran on a Graviton3 (c7g, arm64) and on x86_64 from the same tree. The release
bits set (8 cases) and the self test (7) matched; two differences were bugs, fixed here:

* A cast of a NaN to bfloat16 (and float16) now has defined bits (SEM-CAST-5): the sign and the top
  payload bits, quiet. PyTorch's x86 vector conversion gave 0xFFFF for every bfloat16 NaN and arm64
  0x7FC0, so the witness case cast_bf16/halfway_overflow differed. Its recorded x86 output changes
  from 0xFFFF0000 to 0x7FC00000 (witness corpus.json regenerated for that case only); the kernel
  set digest is not affected.
* `erfinv` folded at import (Gemma 3n's cut) is now Truestar's own correctly rounded float64 value
  (`importer_current.erfinv64`), not torch's, which follows the C library: erfinv(0.9) was
  1.1630870719457722 on x86_64 and 1.163087071945772 on arm64, so zoo/op/gaussian_cut had another
  kernel constant and the kernel set digest differed between the two.
* A float32 division or square root of Truestar's own CPU kernels with the NaN rule on now stores
  0x7FC00000 for every NaN on both instruction sets: the rule's sqrt helper replaced `_bsqrt`, which
  already stored that NaN, and gave 0xFFC00000 on arm64. test_cpu_nan_rule's division and sqrt rows
  were stale against the plain store and now expect the canonical NaN on every machine.
* The half precision lookup tables built a NaN rule helper (`_nmul`) into a generator that never
  defines it; on arm64 that was a NameError at compile time. The table generator now has the rule off.
* `truestar import gguf|mlx` printed a TypeError traceback for every refused file: its except clause
  named `CodedError`, a mixin and not an exception class. It prints the TS code again (found by the
  doc shell checks).
* Measured torch differences on arm64 (torch 2.15.0+cpu, Graviton3), not Truestar bugs: float32
  tanh up to 1324 ulp off (0.56 on x86_64), log up to 102760 ulp, float16 conv2d accumulating
  narrower than float32 (0.0023 of the sum of |a w|, 0.00012 on x86_64), and float64 tan flushing a
  subnormal argument to 0. Truestar's checks rightly call the models built on them SUSPECT. The
  tests that assert a clean verdict for such a model, and one more whose cause is torch's (the gemm
  prefilter defers torch's float32 F.linear, whose rms error is 1.7 times x86_64's; plain repros in
  tests/test_torch_arm64_repros.py), are strict expected failures on arm64 only, so a torch that
  fixes them fails the suite until the mark is removed.
* The tree step (truestar.parallel.tree) at tp=4, 6 and 8 holds one attention head per rank, and
  torch's float32 batched matmul gives a head alone other bits than the same head among 4 on arm64
  (167 of 512 scores; repro in tests/test_torch_arm64_repros.py), so the tp step was not bitwise the
  one device step there. The tree step now runs every batched matmul of the model (attention scores
  and weighted values, forward and backward) as `batched_tree` under `TreeBatchedMatmul`: each output
  a pairwise tree of single multiplies, whose bits do not depend on the batch count on any ISA. The
  plain step is unchanged. The strict expected failures at tp=4, 6 and 8 are gone.
* torch.randn of one seed gives other bits on arm64 than on x86_64. The compiled CPU Muon check ran
  on other data per instruction set; on the Graviton's data it was refused on both (next item). The
  check now draws its inputs from torch.rand, the same bits everywhere; the Graviton's are kept in
  tests/data/muon_bf16_tie_inputs.pt.

### 16 bit roundings are decisions of the noise verdict

* A cast of a float32 value to bfloat16 or float16 in a verified float32 step picks a point of the
  16 bit grid. A correct float32 operand can round to another point than float64's operand, and
  everything after it moves by whole 16 bit steps: a Muon step with bfloat16 Newton Schulz
  iterations was refused end to end (3e-4 against a bar of 1.9e-6) while every region matched its
  own reference. The verified call now records each pick: a stored rounding from the stored value,
  one folded into its readers from the stored operand rounded as the readers round it, and one
  fused inside a kernel from a float32 evaluation of that kernel's group on the values it read.
  The noise verdict judges every pick that differs from float64's like a comparison: the distance
  from the float64 operand to the edge of the interval that rounds to the pick, relative to the
  operand's rms, must be within 8 times the float32 evaluation's noise. Then it is a near tie,
  replayed in both references and named in a TS783 warning; else it is refused. No bar moves. On
  the saved Graviton Muon inputs: 7 picks in 5 roundings, the largest 1.6e-7 of the rms from its
  edge against a noise of 7e-7 to 2.3e-6.

### Tighter accumulation bound of 16 bit sums (row J6, DUET-146)

* `verify.magnitude_kernel` sizes a sum of exact 16 bit terms by the smaller of its older bound and a
  grid bound (docs/KERNEL_IR.md, Grid bound): planted sums 1% or 3% wrong that passed fall from 40
  of 273 to 4, with 0 false refusals of 9540 correct outputs. No bound is loosened: the new size is
  the minimum of the two. `scripts/checker_sum_sweep.py --parts gridprobe` measures every float32
  order and matrix unit model against it. GPU sweep (`--parts gpu`, L40S, Triton 3.9, head and the
  parent commit on the same rows): Truestar's own kernels refuse 0 of 2520 correct outputs on both,
  wrong outputs over the plain tolerance that pass fall from 1255 to 655 of 6254, and 0 of 360
  float32 accumulators of its sums lie above the grid bound. torch's default cuBLAS (reduced
  precision reduction on) is refused at K 4096 on cancelling data: bfloat16 already at the parent,
  float16 now too (6 more); with the flag off every one of those products passes.
* The GPU sweep's 655 false passes, by cause: 224 were the sweep's own measure, which judged an
  element that overflowed to the correctly rounded infinity as wrong (the sweep now measures with
  the stored dtype, as the check does; 184 of those were the correct output bit for bit). An output
  that is its sum is now held to its grid bound once plus its store's rounding, not twice the bound:
  16 more refused, 0 correct outputs refused. Of the 415 left, about 200 planted errors sit below the
  hardware's own rounding error on the same data (the L40S's own float32 accumulation, float32 orders
  and matrix unit models), and no sound check can catch them; the rest lie inside the order free
  worst case of a correct float32 accumulator, which a tighter probabilistic bound would only close by
  refusing correct tensor core outputs (the L40S's own matmul at K 4096 is up to 16 times over it).

### Docs that run with their output (row A10d)

* `scripts/check_docs_snippets.py` runs the shell commands of every page, not only a listed set,
  and holds each to the output the page shows for it (transcript lines under a `$ ` line, or the
  `text` block after the shell block): every shown line in order, `...` skipping lines.
* Found by those runs: `truestar attest wrap` refused every manifest `scripts/kernel_diff.py` writes
  (its format 2, TS2125); it accepts formats 1 and 2, which share the digest.

### A later process reuses the float64 check of the first (check receipt)

- **Default changed.** The float64 check runs on the first ever call of an exact compile cache key;
  its record is sealed with a check receipt (key file TRUESTAR_RECEIPT_KEY_FILE, default
  ~/.config/truestar/receipt.key), and a later process with the same key, toolchain and binaries reuses
  the receipt instead of checking again (TS1356). A broken seal is refused (TS1357).
  `TRUESTAR_RECHECK=1` checks the first call of every process again, as before. The record also
  carries the check's noise verdict, which a reused first call reports. Warm and load rows 0.27 to
  0.73 s faster on the A1 A/B, cold unchanged; kernels and bits unchanged.

### 16 bit conv cotangents stored channels last where their gradients read them

- The kernel that computes a 16 bit conv's cotangent (the relu backward after a strided conv) now
  stores it channels last, so the input and weight gradients read one layout and no permute copy
  runs; batch norm backward cotangents stay NCHW. Neutral on the resnet50 plain call and graph rows;
  outputs and bits unchanged. `TRUESTAR_FUSE_SKIP=cotcl` turns it off. tests/test_cot_channels_last.py.

### S1 rows: grouped 16 bit linear cross entropy, refused tuning picks keep looking

- **Bits changed** (kernel set 8030a401369bc764987e0bb4, by the new kernel only; outputs unchanged). A
  16 bit linear cross entropy over many blocks holds the gradient of up to 256 MiB of blocks, runs dx
  once over the group and dw through one kernel that keeps each block's chain and its add to the
  running sum: the GPT-124M head goes from 35.3 to 18.9 ms with the same outputs, the S1 step from
  99.2 to 82.7 ms. A tuned tile refused by the seeded bitwise check now falls to the next fastest timed
  tile that gives the default's bits (the default's K walk first) instead of the default tile (TS1790).
  The branch decision diagnosis keeps only each decision and its operands, so the GPT-124M step needs
  about the plain run's peak instead of 160 GiB. tests/test_lce_group.py, test_kblock.py,
  test_flips_budget.py.

### Fixed: a two layer masked model no longer reads the next layer's attention before it is written

- With mask live ranges, the grouping passes join layer 2's mask range reductions into layer 1's
  kernel. The kernel's head output then handed every node of the kernel to its readers' region
  check, so layer 1's attention kernel took in layer 2's attention and read its q, k and v before
  they were written ("reads slot ... before any step writes it" at build; 38 Hugging Face models on
  CUDA). Each output of such a kernel now carries only its own nodes. No kernel source changes.
  tests/test_attention_mask_ranges.py (a GPT-2 two layer model; fails before).

### Known issues

- **JAX out of memory rows in the S3 and S8 bench sets.** On the 48 GB L40S the JAX side raises
  RESOURCE_EXHAUSTED on the S3 S16384 rows (40.00 GiB allocation), on the S8 T4096 and T8192 rows
  (38.28 GiB) and, in the S8 Truestar pass, "Failed to get configs for 4 out of 33 instructions". They
  stay `error` sides and are not rated; they are a limit of the card for the rival, not a Truestar
  result.
- **S4 decode pass, block B1 N16384.** The torch eager CUDA graph side of that row raises a device side
  assert (`index_copy_(): index out of bounds`) and the pass exits 1. It repeats on a rerun. The fault
  is on the benchmark harness side as far as known; it is not triaged.
- **torch 2.11 with Triton 3.6, tests/test_kernel_tune.py.** The second process reuse test fails on its
  last line: Triton 3.6.0 is not on the list of Triton versions whose launcher the lean launch calls
  (3.7.1, 3.8.0, 3.9.0), so each process warns once and keeps Triton's launcher. It fails the same way at
  0.3.0 and passes on torch 2.15 with Triton 3.9.
- **tests/test_lce_loss_part.py (full GPU suite).** One case (products_parts_off, s6_shape) failed in the
  full suite on two of two runs on an L40S and passes alone and in other arrangements. The cause is not
  reproduced. A refused part only stays one unit, so a result is never wrong; the test states a
  performance claim.
- **A10G (sm_86): tests/test_lumen_shipped_keys.py.** Four cases report "no shipped validation found"
  after the sm_86 library rebuild; they pass on the CPU test box and on the L40S. The A10G
  dependence is not found.
- **GPU test suites at the release commit** (our own boxes; GitHub CI is CPU only). Every red of the
  full suites passed when rerun alone on the same tree (L40S 11 of 11, A10G 10 of 10); the reds under a
  full parallel run were host memory or time limit victims of 8 vCPU, 30 GB hosts.

## 0.5.0 (2026-12-10)

### Attention backward, 16 bit delta

- float16 and bfloat16 attention backward (compiler/attention_bwd.py, `exact_delta`): each row's delta
  is now sum p dp over the probabilities the backward recomputes, not rowsum(o * do) over the
  forward's 16 bit o. o's rounding (about 2^-9) moved every score gradient of a row by p times that
  error; their sum, 0 in exact math, stopped cancelling and dq took the error times the scaled sum
  p k, large where keys share a common part. ViT-B/16's first call check refused blocks.11's
  backward (bfloat16 [32, 12, 197, 64], relative error 0.0953 against a bar of 0.0305; 0.4.0 gives the
  same refusal); with this delta its operands measure 0.0137. Not a tile tail: the same error shows at
  64 tokens. The two kernel order corrects dq in its dq kernel (one more tile product there) and
  stores the new delta for dk and dv; the one pass order runs a delta pass first; the CPU blocks take
  the same delta. float32 is unchanged. Bits change for 16 bit attention backward (dq, dk, dv).
  tests/test_attention_bwd_delta.py. The row sums are an ordered IEEE float32 product with a ones
  block, so delta's bits follow the keys alone and not the q tile or warp count. Cost on an L40S
  (bfloat16 backward, dev timing): 16 to 28 percent slower, from the one more tile product.

### Tile kernels with a lone lane axis

- A tile kernel whose one output axis would sit on the lanes with no row axis (kernel/triton_backend
  `_plan_tile`) stored a [BR, BC] block through [1, BC] addresses, which Triton refuses. ViT-B/16's
  step holds such a kernel (two [1] outputs from reductions over [1] buffers) and stopped at its first
  call once blocks.11 passed. Such kernels now take the row plan. tests/test_tile_lane_only.py.

### CPU convolution tiles fit the vector registers without AVX-512

- On x86 CPUs without AVX-512 (and on arm64) the float32 convolution's grid tile held more accumulators
  than the chip has vector registers, so the compiler spilled them to the stack in every tap loop. The
  narrow tile (one block of 16 channels by 6 or 4 pixels) now runs there, chosen as the matmul's narrow
  tiles are; `TRUESTAR_MM32_NARROW` (owned by kernel/cpu_shared.py) forces either tile for both. Same
  bits. tests/test_cpu_conv_f32_narrow.py.
- CPU compile workers started by a cold cache warm start run at the lowest priority, so they no longer
  take the cores of the program that started them. tests/test_cpu_procs_nice.py.
- A CPU matmul of two float32 matrices (no batch axes) skips the broadcast steps, which the CPU linear
  cross entropy spent time in. Same bits. tests/test_cpu_matmul_2d.py.

### Large training blocks (row M9)

- A grouped query attention keeps the fused attention backward: its gradient pass expands k and v to
  the query heads instead of lowering the layer to score sized parts. Same bits.
  tests/test_attention_grad.py.
- A 16 bit weight gradient summed over 16384 or more terms keeps its own kernel on the full tile and its
  optimizer update runs after it, instead of in an epilogue that held the product to a small tile
  (`TRUESTAR_WGRAD_FUSE_MAX_K`, 0 keeps every update fused). Same bits. tests/test_wgrad_update.py.
- New switch `TRUESTAR_PW_GRAD16`, off by default: 1 holds the float32 cotangent of a pointwise op that
  reads a 16 bit operand in that 16 bit dtype. tests/test_pw_grad16.py.

### A warm tune cache keeps the tuned tile of folded products

- A folded contraction's tile check that had no GPU memory room at its launch ran the default tile from
  then on, so a process with a warm tune cache could run the SwiGLU products slower than a cold one. The
  check now runs again at the end of the checked first call and the tuned tile is kept; a check settled
  there also runs before the launch fit test, so a tile with other bits is still refused with TS1790.
  Same bits. tests/test_folded_tune.py.

### Convolution networks (row M12: ResNet-50, ConvNeXt-T)

- **Bits changed (kernel set digest).** A window kernel (pooling, depthwise convolution) over a channels
  last input runs blocks of pixels by channels, so its depthwise weights and per channel loads are rows
  of the block, not gathers. The values of every output are the same; the kernel source is new, so the
  digest moves. tests/test_window_lane_order.py.
- A 16 bit convolution layer that no per layer tile table names takes its input gradient tile from a
  shape rule (kernel size, stride, channel and pixel bands) instead of one class default
  (`TRUESTAR_CONV_TILE_RULE`, 0 keeps the default); the per image overrides for Triton 3.9 are gone.
  Same bits. tests/test_conv_tile_rule.py.
- With weight copies on, a convolution's momentum update stayed out of its weight gradient's last
  pass when the copies added outputs to the momentum kernel (one launch more per layer on a toy
  network). The update stays in that pass again. Same bits. tests/test_update_bundles_resnet.py.

### Small batch float32 products can split K (switch, off by default)

- New switch `TRUESTAR_LUMEN_SPLIT_SMALL_M`, off by default, which keeps every bit. On, a strict
  float32 GEMM of 9 to 128 rows with at most 131072 outputs (M x N), A stored [M, K] and K above 256
  sums in the declared split order (chunks of 256, chunk sums added left to right), so it runs
  ceil(K / 256) times the blocks: on an L40S the S6 MLP at batch 64 went from 134.5 to 87.5 us graphed
  and a 32 x 4096 x 4096 product from 148.9 to 85.9 us (dev numbers). The trade is batch size: a row
  then has other bits when its product has 9 to 128 rows than when it has 1 to 8 or more than 128, so
  the same input can give other bits at another batch size, and an eager run with graphs off at batch
  64 is slower (138.6 to 182.8 us). The default stays batch invariant. tests/test_lumen_gemm_f32.py,
  tests/test_lumen_gemm_f32_gpu.py.

### Checker depth (row 05-37)

- Compiled kernel check, 16 bit kernels: a sum whose terms are loads or products of two loads of one
  dtype (no backend rounds them below float32) is now allowed its float32 accumulation error,
  2 max(float32 tolerance, K 2^-23) times the sum of its terms' sizes, instead of the kernel's 16 bit
  tolerance times that sum. A float16 or bfloat16 sum, sum times or plus a value, quotient, maximum or
  select 1% to 3% wrong passed the magnitude rescue (0.4 K-04 audit, "Open"); planted sweep
  (scripts/checker_sum_sweep.py): 157 false passes of 273 wrong outputs before, 40 after; 0 false
  refusals of 9540 correct outputs (float32 sums in four orders, bit accurate tensor core models of
  V100, A100, H100, B200 and MI300 with cancelling terms up to K 4096) before and after. The lean test
  keeps the 0.4 magnitude. Verdicts only: kernel bits unchanged.
- `truestar kernel`: seven more value families (DUET-195, DUET-202): all negative, spikes, heavy tails,
  tiny values (max |x| 1e-30), subnormal values, tile skew, and exact integers, where a task that is
  exact on small integer inputs (its reference in its own dtype returns float64 to the bit) holds the
  candidate to the bit: TS211 (new code, error). Each family refuses a wrong kernel of the self set that
  passed every earlier variant: elements under 1e-30 written as 0 (the 0.4 sweep's live false pass),
  subnormal inputs flushed, a maximum started at 0, a softmax max from the first block only, a constant
  off by 2^-22. The self set also gains a correct block row maximum and a precision backdoor keyed on
  the example's shape (DUET-158, refused by the shape variants). On the subnormal family an output
  within 2^-12 of its own size is ok with a note (subnormal intermediates round to absolute spacing the
  derived bound does not model; a correct float32 layer norm was 7.7x over it), and the tiny and
  subnormal families are skipped where the reference in its own dtype misses float64 too (a float32
  vector norm underflows to 0). CPU self set, numbers verdict: false
  pass 4 of 52 wrong runs before, 0 of 64 after; false fail 0 of 46 before, 0 of 48 after; median
  1.36 s per kernel before, 1.61 s after. docs/KERNEL_CHECK.md, "0.5".
- `truestar kernel ref.py cand.py` reruns the candidate in a second Python process on the same inputs
  and compares bits (DUET-417): a candidate that agrees with itself in one process but not across
  processes (an autotune choice one process writes and the next reads) is TS203, suspect.
  `--no-process-repeat` skips it.

### Agent experience

Every change below keeps every kernel's bits (no kernel, codegen, IR or numerics change).

- Agent error contract v2 (row 05-01, docs/ERROR_CONTRACT.md): `err.to_dict()` on every Truestar
  exception, and `truestar.errcontract.error_dict(err)` on any exception, give one JSON object with
  `code`, `slug`, `severity`, `category`, `message`, `diagnosis` (summary, detail, meaning), `location`
  (the user frame of the traceback, the op and source line), `expected` and `actual`, `fix` (text,
  `applicability`, `edits`, `commands`), `retryable`, `doc_url` and `doc_path`. The JSON schema
  (`truestar.error/2`) is printed in the docs page and checked against the object of every registered code. Categories and retry flags live in `src/truestar/code_meta.py`, written once per
  code by `scripts/gen_code_meta.py`.
- Agent documents of a failed run (`status` `error`) carry the same object as `error` next to `issues`.
- `str(err)` keeps its 0.4 text (the message, then its fix line), so code that parses `[TSxxxx]` keeps
  working; `TRUESTAR_ERROR_STYLE=framed` (or `err.render()`) gives a framed layout: a title bar with
  slug and code, the message, the location, expected against actual, the fix and the docs link.
- `truestar vouch` (row 05-03, docs/VOUCH.md): a CPU self check of an install that prints one JSON
  verdict (`truestar.vouch/1`, TS2440 pass, TS2441 a step failed). It compiles one native function
  (the selftest case `arith`, checked against float64 and the shipped bits), compiles a small torch
  model and checks it against float64 within 1e-5 on a verified first call, and certifies that two more
  runs give the same bits, recording the kernel set ID. Wall time on the PC: 12 s warm, 21 s with a
  fresh Truestar compile cache, 49 s on a machine's first run (numba builds the shared CPU kernels).

### PR receipts (row 05-04)

- `--receipt PATH` on `truestar check`, `certify`, `bits record`, `bits check` and `export` writes a
  small JSON receipt: the command line with paths relative to the working folder, the sha256 of the
  input files and of the files written, the verdict, the result that decides it with its hash, and
  an environment summary with the kernel set ID. No time stamps: the same command on the same tree
  writes the same bytes. The command's output and exit code do not change.
- `truestar receipt verify` checks the receipt's hash (TS2470, TS2471), rehashes its inputs
  (TS2473), reruns the command with its outputs in a temporary folder and compares the verdict and
  the result (TS2472, naming the changed fields and the environment differences). `truestar receipt
  render` writes Markdown to paste into a pull request. docs/RECEIPTS.md.
- `actions/bits-unchanged/action.yml`: a composite GitHub Action that runs `truestar bits check`
  with a receipt, puts the receipt's Markdown in the job summary and fails on unacknowledged
  changed bits. In the repository only, not on the Marketplace.
- Kernels and their bits are unchanged.

### One way GGUF and MLX importers (row 05-07)

- `truestar.models.from_gguf`, `from_mlx`, `import_to_folder` and `truestar import gguf|mlx PATH [-o DIR]`:
  a GGUF file (llama.cpp, Ollama; llama, qwen2, qwen3) or an MLX folder becomes the same native model
  `from_pretrained` builds from the same weights, bit for bit (docs/IMPORT.md). Own readers written from the
  public format descriptions; nothing is written back and neither llama.cpp nor MLX is called.
- GGUF block formats read, dequantized exactly in float64: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K,
  Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, Q1_0, Q2_0, MXFP4, NVFP4. Their float32 rounding equals the
  gguf package's dequantization bit for bit on 19.1 million random block values and on every tensor of 9 real
  files from the Hugging Face hub. Llama 3 `rope_freqs.weight` factors are read (new native rope rule
  `"factors"`).
- MLX: affine 1 to 8 bit (not 7), mxfp4, mxfp8 and nvfp4. `rounding="mlx"` (`--rounding mlx`) gives the values
  `mlx.core.dequantize` returns; against MLX 0.32.5 on 27 real layers (65.7 million values) both that and the
  floating point modes match bit for bit. The default `rounding="exact"` keeps the formula's exact value.
- New code TS2346 (a quantization scale with no value: E8M0 255, an E4M3 NaN, a signed NVFP4 scale);
  TS2340 to TS2345 as before. The folder `-o` writes now carries safetensors metadata `format: pt`, so
  transformers reads it too.
- Kernels and their bits are unchanged.

### Safe loading defaults (row 05-24, audit TL-18)

- Behaviour change: pickle files are refused by default in three more places, with TS1980 and a fix
  line that names the opt in (`allow_pickle=True` in Python, `--allow-pickle` on the command line).
  `truestar replay` no longer reads a run folder's `.pt` checkpoints and batches with
  `torch.load(weights_only=False)` (TL-18); `truestar firstdiff` and `truestar bits check` no longer read
  `.pt` dumps with `torch.load(weights_only=True)`. Run folders and dumps written before 0.5 need the
  opt in (only for files you wrote) or a new recording.
- Behaviour change: the spike watch writes `ckpt_N.safetensors` and `batches/N.safetensors` (was `.pt`)
  and records each file's sha256 in the run folder's `sha256.jsonl`; `bits record --dump` writes
  `BITS.safetensors` (was `BITS.pt`) and `bits check` writes `BITS.current.safetensors`.
- Safetensors first: replay reads `ckpt_N.safetensors` over a `ckpt_N.pt` of the same step, and
  `from_pretrained` reads safetensors weights over a `pytorch_model.bin` beside them, never opening the
  pickle, with or without the opt in.
- `from_pretrained(path, allow_pickle=True)` reads a folder with only pickle weights
  (`pytorch_model.bin` or a `pytorch_model.bin.index.json` with its shards) through the separate
  process reader and the float64 check; without it the folder is TS1980 as before.
- New code TS1985 (loaded_file_changed): a file whose sha256 is not the one recorded when Truestar
  wrote it; `load_tensors` and `load_structured` take `expect_sha256`. Replay checks every checkpoint
  and batch against `sha256.jsonl`, so changed weights are refused before they are used.
- `safeload.save_structured(..., scalars=True)` and `load_structured` keep plain values (bool, int, float,
  str, None) and int dict keys next to the tensors, so an optimizer state dict round trips; the opted in
  pickle reader takes them with `scalars=True`.
- Kernels and their bits are unchanged.

### Outsider check

Every change below keeps every kernel's bits (no kernel source changed; `bits_line.py` digest
unchanged).

- `truestar witness`: one command that runs the published corpus (20 cases) and the 7 selftest
  cases on this CPU against the bits shipped in the wheel and the float64 reference, reports each as
  SAME, WITHIN, OWED (no bits recorded for this device, checked against float64 only) or FAIL with
  the first differing element and its ulps, and moves one output of a passing exact case by one ulp
  to prove the comparison refuses it while the bound alone would pass it. `--record`, `--compare`
  (records from several machines, bit for bit), `--strict`, `--list`. Codes TS2520 to TS2528.
  docs/WITNESS.md.
- The corpus is published: `src/truestar/witness/corpus.json` holds each case's inputs, float64
  reference, rules, bound and recorded outputs as plain JSON with a digest, so other engines can run
  it. `scripts/gen_witness_corpus.py` writes or checks it.
- `.github/workflows/witness.yml`: the check on GitHub hosted Linux, Windows and macOS runners
  (CPU, free), then a comparison of the three records.

### Agreement versus correctness, claims coverage, installed library sentinel

Every change below keeps every kernel's bits (no kernel or compiler file changed).

- examples/agreement and docs/AGREEMENT.md: a planted kernel bug (a tiled linear kernel that drops the
  last partial K tile) that is wrong the same way on every device and thread count, so output hashes
  agree, while `truestar check` refuses the model and names the module `fc2` and the op
  `agreement_demo.tiled_linear.default`. `examples/agreement/demo.py` prints the hashes, the check and
  the cost of each beside it, and writes a record (`--out`).
- docs/CLAIMS.md, generated by `scripts/gen_claims_page.py` from files under results/ (`--check` fails
  when the page and the files disagree): each correctness result with its coverage (devices,
  versions), its cost beside it, and PENDING where no measured file exists (every GPU row of the new
  demo and the sentinel).
- `truestar sentinel` and `truestar.sentinel`: the libraries under PyTorch and JAX (cuBLAS, cuDNN and
  flash kernels; hipBLASLt, MIOpen and AOTriton; MKL or OpenBLAS and oneDNN; XLA) against float64 on
  31 cases of op classes with a history of silent wrong results (GEMM tails, GEMV, split K, strided
  batches, convolution algorithms, attention masks, long softmax rows, reductions), under worst case
  bounds for the arithmetic the library promises (integer inputs make float32 accumulation exact for
  GEMM, batched GEMM and sums). `--every SECONDS` repeats it, `Sentinel(...).start()` runs it in a
  daemon thread, `--planted` proves on the machine that 34 planted library bugs are refused. Codes
  TS2500 to TS2503. Findings stay local; nothing is sent anywhere.

### HF top 80 on transformers 5.27 (row cov80)

Every change below keeps every kernel's bits (`scripts/bits_line.py check 44ff99f3 HEAD --each`: OK,
digest 40ea77e68755103a2c2e80df).

- HF top 80 on transformers 5.27.0: 77 of 80 import and match in float64 (74 before; 99.67% of the
  top 80 downloads). InternVL chat, Moondream 2 and DeepSeek OCR, whose code lives on the Hub, are
  probed from pinned revisions (docs/MODEL_COVERAGE.md, Coverage 8).
- Import: `x[mask]` and `x[mask] = values` with a data dependent mask import with fixed input shapes
  as a chain of programs split at the mask (TS860 before); a count the model ties to another size is
  held and another count is refused (TS2254).
- MoE: DeepSeek V2's Hub MoE block (DeepSeek V2, VL2, OCR) is lowered in eval mode; stable top k
  returns contiguous results like `torch.topk`.

### Coverage refresh (row 05-21)

Every change below keeps every kernel's bits (importer lowerings, MoE coverage rules and test
configs only; `scripts/bits_line.py check` against the 0.4 base: OK).

- Kimi Delta Attention with a recurrent state: the chunked lowering (`chunk_kimi_delta_attention`)
  took no initial state and no final state (TS1150), and the token by token function
  (`recurrent_kimi_delta_attention`) was not lowered, so a Kimi Delta model could not decode with a
  cache. Both now become `linear_attention_state` with the per key channel decay. Kimi Linear and
  Bailing Hybrid (Ling 3.0 and 3.1) decode through `truestar.ir.hf_cache` like Qwen3 Next: the prefill
  and step programs match transformers' own cached forward in float64, the compiled CPU decode gives
  transformers' cached `generate` tokens, the anchored programs match too, and a zeroed recurrent
  state, convolution state or key cache moves the logits far above the bar. A decay that is not one
  log decay per key channel is refused with TS1150.
- Bailing Hybrid (`BailingHybridDeltaAttention`, Ling 3) imports: its Kimi Delta layers are lowered
  (it was refused with TS941).
- Qwen4 and Qwen4 MoE (transformers 5.26) import: their Gated DeltaNet layers are lowered and their
  Qwen Sparse Attention indexers are adjudicated like the other token sparse indexers (were TS1202 and
  TS941); float64 match at batches 2 and 5, a verified export, one training step against
  torch.autograd, the CPU float32 compile with no fallback, and the planted indexer ties follow the
  tie rule row by row.
- Ergo on transformers 5.26 and later: the experts class is the decorated class itself with
  `has_post_expert_norm` and a per expert RMSNorm read with the route's expert id, which the MoE
  lowering refused with TS943 (5 failed tests on 5.27.0). It is read as the per expert norm again.
- Sarvam MLA (Sarvam 105B 1711) and GLM 4 MoE Lite (GLM 4.7 Flash) have tiny configs in
  `testing_hf.WINDOW_2026_12` and the family registry; both import and match float64, export, train
  one step and compile on the CPU with no fallback. GLM 4 MoE Lite failed inside torch.export on
  transformers 5.24 and imports on 5.25.
- Kolibri 1.1 and Qwen4 exp on transformers 5.26 and later: their indexers no longer branch in
  Python, so both import with a symbolic batch as one Program (`testing_hf.TRACED_UNTIL_2026`) and
  both export: Kolibri 1.1's float8_e4m3fn cast is written in artifact format version 3 (see the
  float8 artifact entry below).

### CPU executor (S7)

Every change below keeps every kernel's bits (bits_line check against 3574ffc8: kernel set digest
40ea77e68755103a2c2e80df unchanged; S7 output shas unchanged).

- Float32 matmul tiles on hosts without AVX-512 (AVX2 x86 such as the AMD EPYC 7R13 of the g6e S7
  host, and arm64): the tiles' 24 accumulators of 16 float32 needed 48 ymm registers and spilled on
  every k step. They now run narrow (half panels of up to 6 rows, or whole panels of up to 3), the
  same sequence per lane (`cpu_mm32.NARROW`, from numba's target features; `TRUESTAR_MM32_NARROW`
  forces it). S7 on a Xeon 8488C with AVX2 code on both sides (numba and torch), 2 threads, vs torch
  eager: mlp_fwd 0.48x to 0.97x, mlp_train 0.48x to 0.81x; decode and resnet18 unchanged.
- The transposing pack of a weight read along k writes k in blocks of 64 (one column of K rows went
  past L1 from K = 384).
- GELU and its backward: the lanes the fast erf passes leave to cpu_math.erf are sorted by the form
  erf takes and run in vectorized loops of the same operations (2 to 3 times faster per fallback
  lane on rows of std 0.6 to 2), instead of one scalar call each.

- Mixed precision fusion: the stem's 16 bit batch norm and relu (16 bit since AutocastPolicy.cuda
  rounds the batch norm result) is computed again in its max pool window readers, rounded there as
  its store rounded it (Lowering._window_padded on 16 bit values, TRUESTAR_FUSE_SKIP=winrecomp keeps
  the store): one kernel less in resnet18's mixed precision step, every value bitwise the same. The
  block relu rule (chanrecomp) applies to float32 relus only: a 16 bit block relu is the next
  convolution's input, so it is stored, and Lowering._cl_recompute computes it again where its
  operand is loaded.
- Triton 3.9: the 16 bit convolution input gradient no longer tiles across images on resnet18's
  3 x 3 layers (conv_bwd.FWD_DGRAD_TILES_TRITON). Triton 3.9 compiles that kernel to 255 registers
  with spills, 1.1 to 4x slower than on Triton 3.6 (l1 3 x 3: 277.7 against 68.2 us on an L40S at
  1500 MHz); the per image entries run at 48.9 to 101.5 us. Earlier Triton keeps its table. Same bits.
- Mixed precision fusion: a 16 bit relu backward `where(r > 0, g, 0)` whose readers reduce (a batch
  norm backward) is computed inside them when every load it brings is 16 bits of its own shape
  (TRUESTAR_FUSE_SKIP=reduce_same16 keeps the store), and a 16 bit channels last activation is
  computed again in each kernel that would load it from the one 16 bit tensor it comes from
  (TRUESTAR_FUSE_SKIP=clrecomp loads it), so the batch norm backward loads its convolution output
  and the gradient, not the relu output and a mask kernel's result. resnet18 loses one kernel per
  block (190 to 182) and its activations stay channels last. Bits: every value of the resnet18 AMP
  steps keeps its bits (bfloat16 SGD over 400 steps: the same loss at every step), but the kernels
  change, so the canonical digest changes: see the commit subject.
- Channels last reads: a pointwise kernel that loads a channels last activation next to plain
  tensors (resnet18's relu backward masks) walks its rows channel first, so its loads of the
  [N, H, W, C] buffer are contiguous runs (`ir.Buffer.cl`). On an L40S the four stage 1 masks went
  from 0.094 to 0.036 ms each. Bits: the same.
- Mixed precision: `AutocastPolicy.cuda` runs batch norm of a 16 bit input in float32 and rounds its
  result to the 16 bit dtype once (`low_result_ops`), as torch.autocast on CUDA does. The relu, max
  pool and residual adds after it and the gradients flowing back through them are now 16 bit, half
  the bytes of the float32 result (resnet18 training's batch norm backward path). Bits: the programs
  of a convolutional AMP step change (other bits); every step is still checked against float64 with
  its derived bars. A resnet18 bfloat16 SGD run of 400 steps ends at the same mean loss as the float32
  result (5.73887 against 5.73893 over the last 50 steps, largest gap 0.0054, torch eager 0.0064
  from the old policy). TRUESTAR_BN_LOW_RESULT=0 keeps the float32 result.
- Exact data parallel: `ExactDataParallel.step` runs with torch's
  `torch.utils.deterministic.fill_uninitialized_memory` off and puts the caller's value back after the
  step (class attribute `FILL_UNINITIALIZED`, default False). Under deterministic algorithms torch
  filled every new tensor before its kernel wrote it, about 260 fills per step, 7.1 ms of a 150 ms
  W = 4 step on 4 T4. Every kernel of the step writes its whole output, so the bits are the same
  (bench parameter hash 47cdc8b1 at W = 1, 2, 4 before and after). 4x T4 (no P2P), 33.7M GPT, W = 4,
  check every 50: 0.94x to 0.97x of torch 2.11 DDP, 1.06x to 1.10x of torch 2.15 DDP.
- Quantized checkpoints: `models.from_pretrained(folder, dequantize=True)` loads MXFP4, MXFP8 and NVFP4
  folders (compressed tensors and ModelOpt), which the native quantized model refused with TS464, as float
  weights equal to the checkpoint's codes times scales (float64 exact; compressed tensors NVFP4 divides by
  its global scale once in float64, `quant.ckpt.DividedNVFP4`); activation and KV cache scales are not
  used; finding TS467. `scripts/real_quant_hub_check.py` checks ten public Hub checkpoints (GPTQ 4 and 8
  bit, AWQ, NVFP4, MXFP4, MXFP8): every tensor equals an independent float64 decoder, every model agrees
  with a float64 transformers reference (docs/QUANT.md). Default paths and kernels unchanged.
- Training steps: weight copies are on by default. `build_train_step(weight_copies=None)` keeps each
  float32 master weight's bfloat16 copy as carried state whenever the step can (a bfloat16 policy, no
  bfloat16_sr weights, param group or data parallel average); TRUESTAR_WEIGHT_COPIES=0 restores the
  cast in every forward. Float16 keeps the casts unless `weight_copies=True`: its loss scaler keeps
  the update out of the weight gradient kernel, each copy became a kernel of its own, and the L40S
  Llama float16 steps were slower with copies (SGD 1.583 to 1.609 ms, AdamW 1.695 to 1.713 ms). Bits: every value keeps its bits (the copy is the cast's
  number, checked exactly), but the default programs of a mixed precision step change (the casts
  leave the forward, the update stores the copy), so the canonical digest changes: see the commit
  subject. Reason: the forward's casts were the largest gap left in the MLP and Llama training rows.
- Verification: a weight copy is always held to the exact rounding (to nearest even) of its new weight,
  also when that weight was accepted by a rule other than its fixed bar (the derived bound, a near
  tie). Before, such a copy was judged against float64 alone: AdamW on an attention key bias (zero
  gradient in exact arithmetic) made the encoder step with copies fail its second checked call, and
  a copy whose weight came later in the outputs was held only to its fixed bar. Bound change: stricter
  for every copy; tests sweep a 1% and a 3% wrong copy and both are refused. Copies accepted this way
  are listed in derived_accepts (TS784).
- The memory planner writes a new weight copy over the old copy's buffer (`Schedule.into`, docs/MEMORY.md).
  Before, the kernel that stores the copy could not take a buffer it does not read, so a captured
  step copied every copy back inside its CUDA graph, and each copy back was a barrier of the branched
  replay. Measured on one L40S at 1500 MHz, graph side, mixed precision: MLP bfloat16 SGD 1.461 to
  1.414 ms, Llama bfloat16 SGD 1.494 to 1.469 ms, MLP bfloat16 AdamW 1.820 to 1.682 ms (copies off
  against copies on with this change; copies on without it were slower than off).

### Speed

- Convolution training keeps its 16 bit activations channels last: a 16 bit activation that a forward
  convolution reads over an image larger than 16 x 16 is stored [N, H, W, C] by the kernel that computes
  it, and every reader sees the [N, C, H, W] view, so the tap convolutions and weight gradients read it
  without a relayout kernel (`TRUESTAR_FUSE_SKIP=actcl` turns it off). A value that a reducing kernel loads,
  that another kind of step reads, or that the program returns stays in the plain layout. Group kernels
  that hold such an activation store all their outputs that way. The convolution weight gradients and the
  updates that read them run on a second CUDA stream next to the input gradient chain
  (`TRUESTAR_WGRAD_STREAM`, default 1): the same launches on the same operands. Kernel set digest:
  changed (the resnet18 training programs store and read in the new layout); the values every kernel
  computes are the same, checked bit for bit on and off over five resnet18 AMP steps (every carried
  tensor and every loss, bfloat16 and float16, plain, checked and CUDA graph replay;
  tests/test_act_channels_last.py).

- Decode (S4): the value projection now stacks with q and k (`TRUESTAR_SIBLING_LINEAR`): an
  `index_copy` into the KV cache no longer keeps it apart, and a strided source row (the value slice
  of the stacked output) is written to the cache by one checked launch
  (compiler/index_copy_strided.py) with the same refusal of a bad or repeated index. One GEMV and
  its launch less per step: on an L40S at 1500 MHz the graphed bf16 block went from 278 to 272 us at
  batch 8 and 4096 keys, and from 227 to 220 us at batch 1 and 16384 keys. Every output bit for bit as
  before; the kernel set digest changes (the stacked plan; with the next item 7779b52627065ffcee2b5afd).
- Decode (S4): folded half precision contractions of up to 16 rows with K chunks take a 16 x 16 tile
  with two warps and three stages (`DECODE_TILE` in kernel/triton_backend.py), one program per tile
  once the tiles give half a program per SM, instead of FOLDED_TILE's 16 x 64 with four warps. BN,
  warps, stages and the K chunk programs are order free, so the bits are FOLDED_TILE's (checked bit
  for bit on the block and on single rows against batches up to 256 rows). Same box: 272 to 261 us
  at batch 8 and 4096 keys, 221 to 215 us at batch 1 and 16384 keys, 361 to 352 us at batch 8 and
  8192 keys. Every output bit for bit as before; the kernel set digest changes (the launch config),
  7779b52627065ffcee2b5afd.
- Decode (S4): the index_copy verdicts of one call are written side by side in a small device arena
  (`FLAG_ARENA` in compiler/runtime.py; every KV cache row write then takes the one launch check and
  copy of compiler/index_copy_strided.py), so a CUDA graph recording copies them to the host in one
  copy instead of one per cache write: one node less per decode step (257 against 260 us at batch 8
  and 4096 keys, same box). A bad or repeated index still writes nothing and raises after the call.
  Bits same.

### Format changes (row A12)

- Artifacts (`.tstar`) store float8 e4m3fn and e5m2 (`f8e4m3fn`, `f8e5m2`, one byte per value, the bits
  as written); export raised SerializeError on them before, for example on Kolibri 1.1 under
  transformers 5.26 and later. A file that holds float8 is format version 3 and needs a 0.5 or later
  reader: older readers refuse it ("unsupported artifact format version 3 ... upgrade truestar"). A
  file without float8 is byte identical to what 0.4 writes (version 1, or 2 with device probes).

### Numerics: derived bar gaps, certificates, same vendor records (row A3, 05-39)

- `truestar certs check` (new): 13 error certificates under proofs/certs/ (also shipped in the wheel as truestar/certs/data, so the command works from an installed wheel) cover 10 derived bounds the
  verifier relies on (the 16 bit accumulation allowance of 05-37 for float16 and bfloat16, the any order
  and float64 CPU GEMM bounds, opbounds matmul, sum and mean, the unit roundoff tables, the `_ts_exp`
  argument and coefficients, the add, sub and mul magnitude rules, interval bound certification in its
  exact and generic models). Each certificate is a chain of steps over 17 elementary rules, checked with
  exact rationals, and each conclusion is compared with the bound the running code computes on the
  certificate's parameter grid (about 61,000 points, 15 s). Exit 0 all checked, 1 a finding, 2 usage;
  codes TS221 to TS223; tests/test_certs.py runs it with the CPU suite, and ci.yml has a step.
  docs/CERTIFICATES.md.
- Two bounds were below their own proof and are fixed: the opbounds worst case left out the output
  rounding of the accumulated error (`opbounds.worst_terms`); the generic model of interval bound
  certification was unsound for float32 subnormal products (four products round to 4 x 2^-149 against
  an interval of [2, 3] x 2^-149; `verifier.sum_error_coeffs` adds a K 2^-150 term). The 16 bit
  accumulation allowance is a proven worst case up to K = 62201 (float16) and K = 565204 (bfloat16);
  docs/CERTIFICATES.md states the limit.
- Kernel check, float32 Triton elementwise outputs (no reduction): each output is also held to the
  worst case error of its own float32 arithmetic (`term_error_expr`: one rounding per node, 4 ulp
  transcendentals, the reference's own error, slack 2^-40 relative). A planted error of 10x the measured
  rounding in an update passed at 24 to 32 of 70 elements before, 0 of 70 after; 0 false refusals over
  200 seeds of update, Adam and gelu like bodies and 39 kernel, train, optim and fusion test files on an
  L4. Numba and Metal keep their former checks. tests/test_v05_bar.py.
- Float64 check, 16 bit outputs: the floor rms leaves out reference elements past the stored dtype's
  overflow bar. A float16 `exp` with elements near 9.7e11 normalized every other element's error away,
  and 1% and 5% wrong outputs passed (8 planted cases, tests/test_v05_zero.py); now refused. 0 of 9540
  correct sweep outputs and 0 of 48 correct self set kernels refused, before and after.
- Region check for quant_linear: every output is also held to its format's per element kernel bound,
  so a bfloat16 W8A8 kernel (block FP8 or int8_dyn) with its scales 1% off is refused
  (tests/test_w8a8_end_to_end.py, float16 and bfloat16, CUDA and CPU).
- Compile cache: a planted test shows a quant_linear implementation changed after a record is stored is
  verified and refused, not replayed.
- Same vendor records at one commit: `truestar fingerprint --fresh-cache` on an A10G (sm_86), an L4
  (sm_89) and an L40S (sm_89), torch 2.11.0+cu128, Triton 3.7.1, twice each in two processes: 67 of 67
  deterministic rows and 64 of 64 default mode rows bitwise equal across the three GPUs, run to run
  equal (docs/cross_chip/fp05_*.json, docs/CROSS_CHIP.md). Float32 attention gives other bits on sm_86
  and sm_89 than on sm_120 (the RTX 5070 Ti pin); the pin file now records the measured hash per
  architecture (`other_bits_on_cc`) and the test holds those GPUs to it. tests/test_cross_chip_records.py
  recomputes every cell of the doc table from the files.

### Known issues

- Cross entropy backward loses the target class gradient at very confident margins (about 16.6 nats in
  float32, bfloat16 and float16, about 36.7 in float64): the target gradient is zero while the others are
  not. PyTorch's own cross entropy behaves the same, and so does the float64 reference, so the gradient
  check cannot see it. The stable form is fixed for 0.6. Reported on the Hugging Face forum.
- A 16 bit attention training step (forward and backward) is about 17 to 22% slower than 0.4 at B16
  S1024 on an L40S, because of the exactness fixes in this release (exact delta, IEEE row sum); all of the
  extra time is in the backward pass. Faster exact kernels are planned for 0.6.

## 0.4.0 (2026-12-08)

0.4 is a correctness and features release, not a speed release. Speed figures come from the official
pass of 2026-12-08 on one NVIDIA L40S GPU (sm_89, clock locked at 1500 MHz; the GEMM rows at 1200 MHz
for TF32 and 900 MHz for half and float32), Linux, PyTorch 2.11.0+cu128, Triton 3.6.0, CUDA 12.8, driver
620.70, development commit 88005e21, named in the raw files; it is not in the public history, and its
kernels are the ones this release ships. Every file is QUOTABLE; raw rows in
results/bench/2026-12-08_88005e21/. The A1 file of that pass ran on a stale prebuilt kernel library
(cold 3 / 1 / 0, encoder cold a 1.10x tie), so A1 was run again at 39bd9b29, which is 88005e21 with the
library rebuilt and nothing else changed: results/bench/2026-12-08_88005e21/aotlib_39bd9b29/, and again
from the installed 0.4.0 wheel built at 0dbf2d33 (fresh environment, no source on the path, library
check 0 misses): results/bench/2026-12-08_88005e21/wheel_0dbf2d33/, the same 8 verdicts, cold 1.92x to 3.04x and warm 1.30x to 2.01x. Ratio =
the best baseline's time (peak memory for A2) over Truestar's; WIN at 1.15x or more, LOSS under 0.95x.

| group | wins / ties / losses | 0.3.1 |
|---|---|---|
| S1 training step (MLP, transformer, Llama, resnet18) | 3 / 9 / 4 of 16 (losses: resnet18 only, 0.80x to 0.86x) | 3 / 9 / 4 |
| S2 resnet18 training, convolution backward, vision inference | 1 / 3 / 0 of 4 | 1 / 3 / 0 |
| S3 attention forward and backward, against deterministic SDPA | 50 / 0 / 0 of 50 | 49 / 1 / 0 |
| S4 decode attention and decode steps | 28 / 12 / 0 of 40 (geomean 1.46x) | 28 / 12 / 0 |
| S5 GEMM | 7 / 32 / 3 of 42 (losses: TF32 1024^3 0.81x, TF32 2048^3 0.92x, float32 4096^3 0.92x) | 8 / 30 / 4 |
| S6 small batch launch | 9 / 0 / 0 of 9 | 9 / 0 / 0 |
| S7 CPU executor, against torch.compile on the same CPU (2 threads) | 1 / 1 / 2 of 4 (losses: MLP forward 0.47x, MLP training 0.48x; decode 0.95x, a tie on the line) | 1 / 1 / 2 |
| S8 mixture of experts (bfloat16, and float32 strict) | 17 / 7 / 0 of 24 | 16 / 7 / 1 |
| A1 cold compile and warm start (installed 0.4.0 wheel; the 39bd9b29 rerun agrees) | 8 / 0 / 0 of 8 | 8 / 0 / 0 |
| A2 peak memory | 16 / 1 / 0 of 17 | 16 / 1 / 0 |
| A8 data loader | 12 / 0 / 0 of 12 (image with no workers 1.156x, a win by 0.006) | 12 / 0 / 0 |

Read with: S7 got slower. Truestar's CPU MLP forward and training rows took 10% and 14% longer than in
0.3.1 (0.52x to 0.47x and 0.54x to 0.48x of torch.compile), and decode went from 1.05x to 0.95x. The A8
image row's margin fell from 2.57x to 1.16x because the torch DataLoader baseline ran 2.2x faster in this
pass; Truestar's throughput was 2% lower. The S3 wins are against PyTorch's deterministic SDPA only;
against its fastest, non deterministic SDPA the bfloat16 and float16 rows are 0.85x (geomean), 33 of 40
losses. The A1 cold wins come from the prebuilt kernel library, which covers sm_89 with Triton 3.6.0
only; elsewhere a cold start compiles as in 0.3.0, where all 4 cold rows lost.

On the project's internal 100 point scorecard (RANKING_0.3.0_FINAL method) this release scores 77.4, the
same as 0.3.1 (77.4): 31.3 measured, from the 11 benchmark groups above, worth 42 points (0.3.1: 31.3),
and 46.1 judged for the 9 groups that have no benchmark, carried unchanged from 0.3.0 and not judged
again. No measured group is below its 0.3.1 rating. PyTorch 2.11 (83.0) and JAX (79.1) on the same
scorecard are judged estimates of 2026-11-28, not measured again; Truestar is third and does not beat
either overall.

### Hardware limits and slow first calls

- Pipeline steps: a stage whose first call float64 checks run longer than the job's collective
  timeout no longer ends the job at the next stage's receive (NCCL's watchdog on GPUs). On a step that
  runs first calls (the first step, or new batch shapes, agreed over the ranks by one 8 byte maximum per
  step) neighbouring stages meet through the key value store before each send and receive; a stage
  whose first call raised hands its code to the others (ReplicaRefused) instead of leaving them
  waiting. Meetings are counted per pair of ranks, so a middle stage's two neighbours stay in step.
  Kernels and their bits are unchanged.
- docs/HARDWARE_LIMITS.md: every GPU and runtime limit Truestar guards (64 KB of shared memory per
  block on sm_75, the sm_80 PTX forms, float8 below sm_89, the NCCL timeout), the vendor text it was
  checked against, and the code each refusal carries.

### Usability

Every change below keeps every kernel's bits (kernel_diff against the 0.4 base: identical).

- Native front end: an annotation mismatch prints its own fix (transpose it, drop the transpose,
  permute its dims, or annotate the real shape) on the `fix (TSxxxx):` line instead of the generic
  row of the code.
- Tracebacks of Truestar errors raised through `@truestar.native`, `grad` and `value_and_grad`
  hide Truestar's own frames and say how many; `TRUESTAR_TRACEBACK=1` shows every frame.
- `TRUESTAR_FORMAT=agent` makes `--format agent` the default of every command that takes it, usage
  errors included; an explicit `--format` still wins and an unknown value is ignored with a warning.
- A cold compile prints one line on stderr when a process generates its first new kernel, naming
  the cache later runs reuse. On when stderr is a terminal; `TRUESTAR_PROGRESS=1` or `0` forces it.
  stdout is never written.
- `truestar cache info` reports `near_cap` and a hint at 90% of the size cap or more, and prints the
  hint on stderr.
- Repro scripts go to the hidden `.truestar/repro` by default instead of `truestar_repro`
  (`check`, `fix`, `diff` and the MCP tools); `--repro-dir` still chooses.
- The package ships `py.typed`: type checkers read Truestar's annotations
  (`pyright --verifytypes`: 0 errors).
- GitHub issue templates: the bug report asks for the output of `truestar bugreport`.
- `truestar rlpair --rollout OUT.npz` and `--score IN.npz`: the RL sampler in one process or on one
  machine and the trainer in another. The rollout side writes every drawn token, its logprob, its
  sampling mask, the raw bits of the logits it was drawn from and the policy digest; the trainer side
  refuses other weights (TS1831), recomputes in one teacher forced forward and reports logits and
  logprobs bitwise equal, the per position KL divergence over the kept vocabulary, k1, k3 and the
  importance ratios; any difference is TS1833 (exit 1). `--mode policy` (default, the supported path)
  runs both sides on `CompiledExecutor(policy_invariant=True)`: on one RTX 5070 Ti every logit and
  logprob was bitwise equal and the KL exactly 0 at 48 and 192 tokens, float32 and bfloat16. `eager`
  is the baseline. `PolicyModel.generate(logits_out=)` returns the logits of every draw.
  docs/RL_PAIR.md, "Two machines".
- same_bits mode does not yet support RoPE decoders; use policy mode. `truestar rlpair --mode
  same_bits` (the cross vendor mode, every kernel round once) cannot compile the cos and sin of a
  rotary table, so it refuses a RoPE decoder, the built in policy included, up front with TS1092
  naming the ops (exit 2) instead of failing inside the compile; `rlpair_xvendor.same_bits_blockers`
  lists them. Round once cos and sin, and with them the RTX 5060 and Radeon 780M rollout and trainer
  pair, are planned for 0.5. No cross vendor RL result is claimed in 0.4.

### Changes and fixes

- CPU linear cross entropy has the same bits at every thread count: on the CPU executor its logits, dx and dw
  products run in the executor's own fixed order GEMM (kernel/cpu_mm32 under the float32 contract,
  kernel/cpu_shared.contract otherwise) instead of torch.matmul, whose MKL sums followed torch's thread count
  (dw of a 16 row batch differed between 1 and 2 threads on an A10G box, dx of a 512 row batch on the CPU test
  box; tests/test_cpu_linear_ce_block.py now runs 1, 2 and 4 threads). Outputs change wherever MKL did not sum
  k in order: a 400 step CPU training run of a 3 layer MLP (64 rows, 10 classes) has bitwise the same losses as before
  at 1, 2 and 4 threads, and the kernel set digest is unchanged (230652bd94f5c7486d6d166a).
- FP8 matrix unit admission (decision D6, `truestar.quant.fp8units`, docs/QUANT.md): an FP8 GEMM that a vendor
  library would run on a 13 fraction bit unit (Ada sm_89 QMMA, Hopper sm_90 wgmma) is refused before it runs with
  TS1891, its message quoting the unit's probe record, instead of being served in a tolerance lane; a GPU no probe
  record covers (another capability, any ROCm GPU) is refused with TS1892. This refuses the cuBLASLt arm of the
  `lpgemm` recipe `fp8_hybrid` there. Truestar's own FP8 kernels keep their routes on sm_89, sm_90, sm_100 and
  sm_120 (no bit change on those GPUs); on a GPU with no record they now widen the operands exactly to float16 as
  on sm_89, where they used the native FP8 dot. The float8_e4m3fn cast rule below is unchanged.
- matmul outputs over 2^31 elements now give the same bits as smaller batches (were sent to a different kernel)
- `ops.cast` to float8_e4m3fn follows one rule on every torch: a finite value past the grid saturates to
  +-448, and +-inf and NaN give NaN. Before, the cast followed the installed torch (torch 2.11 gives NaN for
  |x| >= 464, older releases 448), so one program had other bits under another torch, and the two
  tests/test_dtypes.py float8 grid tests failed under torch 2.11 (a known issue of 0.3.0 and 0.3.1). The cast
  is not a generated kernel, so the kernel set digest does not change.
- Routed mixture of experts, strict float32: new default launch tiles. The da kernel runs at 32 x 128 on 4 warps
  over 4 stages, the weight gradients at 128 x 128 on 8 warps over 2 stages, and the up projection takes 128
  columns under 96 rows per expert. The reduction order is unchanged and the outputs are bit identical to the
  0.3.1 tiles (tests/test_moe_round3_tiles.py). GPU release bits proof, RTX 5070 Ti (sm_120), 2026-12-07:
  `scripts/moe_bits.py` (forward and the four gradients at 6 shapes, both tile rules) run with PYTHONPATH set to the
  PyPI 0.3.1 wheel (sha256 6490b1f2...a68) and to this tree gives the same 30 output hashes, overall sha256
  1dc611b60d7233303d27e5f04895e1e97e94bf4ec54e073485d4c35858011b72 on both; the L40S and A10G rows stay in the GPU batch.
  The S8 group gains one WIN and loses its only LOSS. These tiles are launch settings, not kernel sources, so the
  kernel set digest does not change.
- Toolchain pins: the program record key, the tuned config key, `truestar fingerprint`, the recording
  fingerprint and BITS.json now carry the installed Triton build (`triton.__version__` says `3.7.1` for every
  `triton-windows 3.7.1.postN`), the HIP runtime, JAX, jaxlib and JAX plugins, read from package metadata
  without importing them. A Triton post release, a ROCm upgrade or a JAX upgrade no longer reuses a record or
  tuned config made before it; caches made by 0.3 are rebuilt once. `fingerprint compare` names a toolchain
  change in a TS743 message and `bits check` lists which of these moved since `bits record`. No kernel source
  changes.
- The prebuilt kernel library's GEMM validation entries are keyed on what decides their verdict: the PTX text,
  the check and its arguments, and the validator's own sources (lumen/gemm.py, `_validator_id`). Up to this
  release the key also held the Truestar and NumPy versions, so after every version bump (and on any other
  NumPy) none of the shipped entries was found and the first call validated every timed schedule again. The
  validator runs the PTX on int64 and bool arrays
  only, so no NumPy version can change a verdict. The 122 shipped entries are keyed again on the CPU by
  scripts/rekey_lumen_validations.py, which finds each one's kernel by its old sha256 and validates it again
  (every entry passed with the shipped info); tests/test_lumen_shipped_keys.py checks on the CPU that every
  shipped entry carries the tree's key, that a version bump moves none and that a changed kernel or validator
  moves them. Source line endings are normalized, so a CRLF checkout finds the shipped entries too. No kernel
  changes.
- `Loader` no longer joins its worker threads from `__del__`. Garbage collection can run the finalizer inside
  Python's own thread start, which holds a lock that joining a thread needs, so a dropped loader with thread
  workers could hang the process (seen as rare hangs of tests/test_dataio.py). The finalizer now only lets
  the workers go without waiting; `close()` and the context manager still wait for them.

### False pass fixes

Found by the ledger sweep (DUET rows); each fix comes with its repro as a test that failed before.

- The tolerance cache now sees every change a reference can read (DUET-487): writes through
  `.data` to a weight, an input or a closure tensor (the key holds a checksum of the values, since
  `.data` writes leave the version counter unchanged), plain module attributes such as
  `BatchNorm.eps` or a float scale, unregistered tensor attributes, submodule training flags,
  forward hooks and the globals a user defined `forward` reads. A stale output of the old state
  passed `close_report` and `assert_derived_close` before. A module holding state of an unknown
  type is no longer cached, as for a plain function.
- Kernel check: the magnitude rescue of an output that fails the plain measure now carries the size
  of a sum's terms through each op above the sum by that op's own interval bound (DUET-510). Before,
  it applied the op to the terms' sizes, so `exp(sum(x))` of a cancelling sum was judged against
  `exp(sum(|x|))` and an output three times wrong passed. A sum that feeds a comparison or a select
  condition is no longer rescued, and a magnitude that is not finite rescues nothing (it made the
  element's error 0). Two limits keep that bound below the 0.3 rescue: each element's magnitude is at
  most the old one (terms' sizes with the ops above kept), since the bound adds the size of a value
  beside a sum at every op and counted a softmax weighted sum's terms about three times; and in a 16
  bit kernel a sum carries into exp (or another monotone function, or a product of two sums) the
  deviation of its float32 accumulation, not the kernel's tolerance. Without them a float16 split KV
  decode whose exp was 3% off passed (the CUDA test `test_verification_catches_a_broken_merge`), a
  float32 one 0.1% off passed, and a float16 `exp(sum)` 3% off passed.
- Complex outputs are compared as complex numbers (DUET-504). `diff_tensors` cast them to float64,
  which keeps the real part only, so `[1+5j, 2-3j]` against `[1-7j, 2+9j]` read rel_err 0. The local
  measure now covers complex outputs too, by modulus.
- Bitwise verdicts compare bits (DUET-534 K-08, DUET-536 TL-16). `truestar prefixcheck` called a
  cached run bitwise when it differed from the full prefill only by `-0.0` against `0.0`, and the
  kernel check's repeat, input write and reference repeat tests matched `+0` with `-0` and `+inf`
  with the dtype's largest finite value. NaN still matches NaN of any payload in the kernel check.
- `truestar.check` runs every backend and the reference on copies of the inputs (DUET-499). A
  model that writes into its input (`x.mul_(2)`) changed the caller's tensor, and the next backend
  ran on the doubled input and was reported divergent (rel_err 0.98) though it was right.
- The float64 reference of attention imported from torch's `scaled_dot_product_attention` with a
  mask gives zeros for a query row whose every key is masked, as torch's math attention does
  (DUET-508). Truestar's own `ops.attention` keeps NaN there, as SEM-ATTENTION-5 states. It gave NaN, so a correct implementation that returns
  zeros there (torch, an exported model) was refused on left padded batches. The compiled program
  now gives those zeros too, on the GPU and the CPU: the imported node's lowering adds
  `where(max of the row's scores == -inf, 0, attention)`, which the GPU attention kernel takes as its
  epilogue (it reads the online softmax's running max), so the program keeps one attention kernel.
  Before, the kernel gave NaN on such a row and its first call check refused it with TS010. Rows with
  a key keep their bits (the RTX 5070 Ti, float32, bfloat16 and float16, default and deterministic, and
  the gpt2, bert, llama, mistral, qwen2, clip_text and whisper zoo models: outputs equal to the 0.4 base
  bit for bit). Kernels: the attention kernel of every program with an imported masked SDPA changes
  source (kernel_diff --set core: 10 attention kernels in 13 of 190 programs, the llama decode steps and
  the transformers zoo; no plan changes; the fair benchmark workloads are unchanged). Truestar's own
  `ops.attention` (no `masked_rows` attribute) still gives NaN there, compiled too, and the gradient
  program's lowering of masked attention is unchanged.
- `clamp_min`, `clamp_max` and `clamp` with a tensor bound import as a select that keeps x at a
  tie (DUET-506). They imported as `maximum` / `minimum`, whose gradient splits a tie half and half,
  so the gradient was 0.5 and 0.5 where torch 2.11 and 2.13 give 1 to x and 0 to the bound. A torch
  release that splits the tie itself (measured once at import) keeps the old import. Values are the same,
  NaN included; with the new import a signed zero tie gives x's zero, as torch does. kernel_diff against the 0.4
  base: identical.
- Training mode checks: keyed `Dropout(inplace=True)` writes its result where autograd records it
  (DUET-519); the copy ran under `no_grad`, so the gradient missed the mask and its scale (off by
  1.52 in the repro). Fused attention dropout is found by the `dropout_p` name in the op's schema
  (DUET-518); reading position 3 missed `dropout_p=0.5` of the efficient and cuDNN kernels, which
  then drew their mask from PyTorch's generator unrefused.
- `truestar prefixcheck`: a NaN or infinity in the cached run's logits where the reference is finite
  is an infinite error and raises TS703 (DUET-520). The error was NaN, which never compares greater,
  so only TS702 was raised; the JSON report also held NaN and was not strict JSON. Non finite
  values are now `null` in the JSON, and a new `nonfinite` field names them.
- The Qualcomm AI Hub cache key holds each module's forward code and the traced graph that is
  uploaded (DUET-529). It held the class name, `repr` and weights only, so a model whose forward
  changed with its name and weights kept reused the old compile and its outputs. The cache version
  moves to 2: entries made before are not reused.
- `truestar fingerprint compare` exits 1 when a claimed row or arm (deterministic float32, or the
  portable arm) failed on either machine (DUET-521). Its bits were never compared, yet the claim
  read as holding and the command exited 0. The text says the claim is not shown and the JSON
  lists the failed rows in `failed_claims`.
- A deploy export no longer deletes a directory it did not write (DUET-530). Writing a directory
  target such as `.mlpackage` ran `rmtree` on whatever directory was at the output path. It now
  replaces a directory only when it is empty or has the evidence file of an earlier export beside
  it, and refuses with TS1419 otherwise, before any check runs.
- Metal: a launch whose input or output holds more than 2^31 elements is refused with TS845
  (DUET-512). Only each size and stride was checked, so [70000, 40000] (2.8e9 elements) was
  accepted and its 32 bit offsets wrapped. Checked from the launch arithmetic, not run on a Mac.
- Sliced float64 matmul (`TRUESTAR_VERIFY_F64=sliced` / `crt`): a call whose digit tensors or result
  need offsets past 2^31 runs on the `int_mm` engine and the torch digit loop, which index in 64
  bits (DUET-513). The Triton kernels multiply 32 bit arguments (`(p - 1) * s_ap`, `i * total`),
  which wrapped. Smaller calls keep the Triton kernels and their bits; no kernel source changed.
- `kvquant.quantize` refuses a cache holding NaN or inf with TS701 (DUET-524). A NaN group max
  failed `amax > 0`, got scale 1 and was stored as finite codes, so the NaN vanished on read back.
- `verified_autotune` removes a config whose bits differ between two runs (TS207) instead of only
  recording it, so it can no longer be timed and picked (DUET-516). The repeat compares raw bits
  (before, `nan_to_num` made NaN equal 0), every trial starts from the inputs as passed, and a
  config that writes into an input is removed and the input put back.
- Docs: QUANT.md says its 19 us fp16 4096 x 4096 GEMV is L2 resident, above DRAM bandwidth
  (DUET-119); the README names the policy and round of its held out false pass rates and adds the
  strict rule and the replayed figures (DUET-136); SLICED_F64.md quotes the L4 table's 1.16x to
  2.26x (DUET-214).

### Kernel set

The kernel set digest is now canonical and complete. It covers every program of the core set, the 190
names in `scripts/kernel_set_programs.txt`, and is built only in the canonical environment, the exact
versions of `scripts/kernel_set_env.txt` (torch 2.15.0 and torchvision 0.29.2 from the PyTorch CPU index,
transformers 4.48.0, sympy 1.14.0). A build that cannot produce one of the listed programs (transformers or
torchvision missing, a program failing with ImportError) stops with exit 2 instead of covering fewer, and
`scripts/bits_line.py digest` and `check` refuse in any other environment. Static kernels are hashed by a
syntax tree walk that is the same on every Python version (Python 3.13's `ast.dump` writes other text
than 3.12's), error texts lose machine paths, and build processes fix the hash seed, so the same tree gives
the same digest on any machine; Linux and Windows builds agree. Before, the reference build had no
transformers: it silently left out the 17 transformers zoo programs and recorded the 4 Llama decode steps as
not compiling, so it was blind to kernel changes in exactly those programs. Digests of the old definition
(kernel_diff manifest format 1, including 620fe9ebc1ba78cbdbef9292 for 0.3.1 and 8ceb2754c2632f9f7cd46187)
are not comparable with the new ones. The canonical digest of the tree that made it canonical, and of
2e81477f before that change (the same kernels), is 6a194faabc5453f9f9a100e1; the masked row fix below
changes it to 40ea77e68755103a2c2e80df.

Under the old definition the digest changed from 620fe9ebc1ba78cbdbef9292 (0.3.1) to
8ceb2754c2632f9f7cd46187 (the reduced Linux build). Only opt in kernels were added: 15 static
kernels and templates, reached only through a setting that is off by default. Five of them come with the opt in
one pass attention backward (`TRUESTAR_ATTENTION_BWD_ORDER=onepass`, default `two`). The other ten come with
the 16 bit tables, the derived round once pairs, the binned order free sum and the replica fingerprint
lanes. No default program changed: kernel_diff against 0.3.1 finds 0 of 190 programs affected, with the same
1438 generated kernels on both sides (0 of 173 and 1262 on the Linux reference build).

The masked row fix of the False pass section (DUET-508) changes default kernels: 13 of the 190 core programs
change, the canonical digest goes from 6a194faabc5453f9f9a100e1 to 40ea77e68755103a2c2e80df. The 13 are the
Llama dense and paged decode steps, each also in deterministic mode, and the transformers zoo bert,
clip_text, gpt2, gpt2 in bfloat16, llama, llama in bfloat16, mistral, qwen2 and whisper. In them 10 distinct
attention kernels change source, only in the epilogue select; no plan changes, and the other 177 programs
are untouched. Bits: a query row whose every key is masked now gives zeros (it gave NaN and was refused with
TS010); every other row is bit identical to before (measured on the RTX 5070 Ti: the zoo models in float32,
bfloat16 and deterministic mode, and synthetic masked attention in float32, bfloat16 and float16).

The float32 split product (x3) attention backward takes dp = dO V^T and delta = rowsum(dO O) against the
head's first value row, a centering that leaves dp - delta unchanged in exact arithmetic. The tensor core's
truncated partial sums drifted a one sign dp toward zero (mean relative -1.8e-7) against an unbiased delta,
and the cancellation in ds = p (dp - delta) made dq 2.5x and 2.2x the IEEE kernels' error at head dims 64 and
128 on an L40S and an A10G; centered, 0.29x and 0.39x. dq, dk and dv of float32 attention under x3 take new
bits; the forward, the IEEE and TF32 backward and every 16 bit backward keep theirs. The backward time on
an L40S is unchanged (0.995x to 1.000x of before on five of six S3 shapes, median of 15 calls, clocks not
locked; the sixth, [4, 16, 4096, 64] causal, read 0.49x from an unsteady before time and claims no speedup). The canonical digest goes from
40ea77e68755103a2c2e80df to the one in the commit's bits marker (two new static kernels, 186 to 188).

### Known limits

- CPU bits across instruction sets hold for Truestar's own kernels, not for every compiled program: a
  float32 `mlp_train` step gave other parameter bits on one Xeon 8488C with torch's kernels capped at AVX2
  than with its AVX-512 code, because its fused cross entropy calls torch's matmul (MKL sgemm),
  log_softmax and exp; Truestar's own kernels alone gave equal bits. Both runs were within float32
  rounding of float64. docs/BACKENDS.md and docs/SELFTEST.md now say so; every exact selftest case was
  measured equal at both levels. The `transcendental` selftest case's CPU hash is re-recorded
  (7cb5ebe8723f): the shipped one predated the 0.3.1 cpu_math functions, so every machine reported
  TS2103; the new hash is the same at AVX-512, at AVX2 and on an AMD Windows PC (docs/SELFTEST.md).

## 0.3.1 (2026-12-07)

Speed figures for this release come from the official pass of 2026-12-07 on NVIDIA L40S GPUs (sm_89,
clock locked at 1500 MHz; the GEMM rows at 1200 MHz for TF32 and 900 MHz for half and float32, where
the card holds the lock under sustained GEMM load), Linux, PyTorch 2.11.0+cu128, Triton 3.6.0, CUDA
12.8, driver 620.70, development commit 97e40992, named in the raw files; it is not in the public
history, and its kernels are the ones this release ships. Every file is QUOTABLE; raw rows in
results/bench/2026-12-07_97e40992/. Ratio = the best baseline's time (peak memory for A2) over
Truestar's; WIN at 1.15x or more, LOSS under 0.95x.

| group | wins / ties / losses | 0.3.0 |
|---|---|---|
| S1 training step (MLP, transformer, Llama, resnet18) | 3 / 9 / 4 of 16 (losses: resnet18 only, 0.81x to 0.87x) | 0 / 4 / 12 |
| S2 resnet18 training, convolution backward, vision inference | 1 / 3 / 0 of 4 | 0 / 3 / 1 |
| S3 attention forward and backward, against deterministic SDPA | 49 / 1 / 0 of 50 | 45 / 1 / 4 |
| S4 decode attention and decode steps | 28 / 12 / 0 of 40 (geomean 1.46x) | 20 / 17 / 3 |
| S5 GEMM | 8 / 30 / 4 of 42 | 7 / 31 / 4 |
| S6 small batch launch | 9 / 0 / 0 of 9 | 7 / 2 / 0 |
| S7 CPU executor, against torch.compile on the same CPU (2 threads) | 1 / 1 / 2 of 4 | 0 / 0 / 4 |
| S8 mixture of experts (bfloat16, and float32 strict) | 16 / 7 / 1 of 24 | 16 / 7 / 1 |
| A1 cold compile and warm start | 8 / 0 / 0 of 8 | 4 / 0 / 4 |
| A2 peak memory | 16 / 1 / 0 of 17 | 15 / 2 / 0 |
| A8 data loader | 12 / 0 / 0 of 12 | 12 / 0 / 0 |

Read with: the S3 wins are against PyTorch's deterministic SDPA only; against its fastest, non
deterministic SDPA the bfloat16 and float16 rows are about 0.85x (geomean), mostly losses. The A1 cold
wins come from the prebuilt kernel library, which covers sm_89 with Triton 3.6.0 only; elsewhere a cold
start compiles as in 0.3.0, where all 4 cold rows lost. The largest A2 win (resnet18 at 224 px, batch
64, 30.9 MiB against 392 MiB) splits the batch, which trades time for memory.

On the project's internal 100 point scorecard (RANKING_0.3.0_FINAL method) this release scores 77.4
(0.3.0: 74.7): 31.3 measured, from the 11 benchmark groups above, worth 42 points (0.3.0: 28.6), and
46.1 judged for the 9 groups that have no benchmark, carried unchanged from 0.3.0 and not judged again.
No measured group is below its 0.3.0 rating. PyTorch 2.11 (83.0) and JAX (79.1) on the same scorecard
are judged estimates of 2026-11-28, not measured again; Truestar does not beat either overall.

### Summary

- **Declared CPU bit break.** The CPU executor's contractions (matmul, linear, attention,
  convolution) now accumulate in float32 with one fused multiply add per product, so their output
  bits differ from 0.3.0. `TRUESTAR_CPU_ACC=float64` gives the 0.3.0 bits back. The why, the rules
  and every changed golden are in "CPU output bits change in 0.3.1" below; the release hash table is
  under "Release bits".
- **Fixed: `update=` could return the wrong tensor (present since 0.3.0).** A program output could be
  left in the buffer of the tensor `update=` writes in place, and the final copy then overwrote it:
  `(x * 2, y + 1)` compiled with `update={0: 1}` returned `y + 1` twice.
- **Faster cold CPU start.** CPU compiles go to worker processes ahead of the first call, the float32
  matrix product kernels are compiled once instead of at every call site. On one Windows PC a cold
  `examples/quickstart.py` took about 31 s, where the development tree before this work took about
  160 s (details below).
- **Idle CPU compile workers retire after 30 s** (`TRUESTAR_CPU_COMPILE_IDLE`), so a process no longer
  keeps its idle workers (up to 8, about 300 MB each on Linux) for its whole life after its first
  CPU compile.
- Speed work on GPU training, decode, attention, memory and cold start, a CLI that answers
  `--version`, `--help`, `explain`, `codes` and `switches` without importing torch, and a per release
  hash record of a fixed CPU corpus. GPU kernels keep every output's bits unless a line below says
  otherwise.

### Benchmark method changes (declared)

These change how a bench row is timed, not what Truestar computes. A 0.3.1 row is comparable to a
0.3.0 row only with them in mind.

- Attention (S3, S4 decode): every Truestar attention side is also timed with `outputs="static"` (the
  output buffers reused across calls, as a captured graph does), next to the default side; the decode
  bench takes calls per sample from warm calls.
- Captured sides, Truestar and the baselines alike: a capture that the runtime invalidates during
  timing is retried once for each side; a second invalidation fails the row.
- CPU rows (S7) run under the float32 contract; the float64 contract stays measurable with
  `TRUESTAR_CPU_ACC=float64`.

### Fixed

- `update=` writes the caller's tensor in place only from an index_copy of it or an elementwise step,
  as documented. In 0.3.0 any step could leave another program output in the target's buffer, where
  the final copy then overwrote it (the example above). Buffer reuse stays for donated inputs and
  intermediates.
- An NVFP4 matmul below sm_90 is refused with TS1890 before Triton compiles anything; it used to fail
  inside Triton (a CompilationError on sm_86, an abort on sm_89). MXFP4 still runs.
- Memory planner: outputs stored in another dim order are planned in that order, the linear cross
  entropy workspace counts its small temporaries, and min cut recompute cuts again at the peak its
  first cut moves to. The planned peak matches the measured one again on the transformer and
  attention programs, and the recompute and min cut budgets fit, including cases that failed on
  0.3.0.
- Metal: an output stored in another dim order (the encoder layer's attention output viewed through a
  permute) took the strides of its logical shape; it now takes the stored order's strides.
- The kernel check's NaN poison reuses cached GPU blocks instead of growing the cache on every check;
  graphed() names the right input in its CPU input refusal; arithprofile raises its TS1106 refusal
  outside torch.compile's trace; the compile cache's hash memo and the compiled export executor no
  longer hold dropped programs and their weights.
- `truestar check`: an op with a complex result has no error model, so the derived bound skips it (a
  correct float32 rfft was reported SUSPECT at 4e-08).
- Distributed first step meeting: only the time the waiting rank actually watched counts as a peer's
  silence, so a host stall no longer reads as a dead peer.
- First run: generated CPU kernels no longer print numba's "cannot cache" warning (the first line of
  the quickstart on a fresh install); the TS020 model file message links an example instead of a
  folder a pip install does not have; `examples/train_replay.py` starts `runs/a` over on a rerun
  instead of stopping with a ValueError; one stderr line says when the shared CPU kernels build for
  the first time.

### Faster, same bits

- Cold GPU start: a library of Triton binaries built ahead of time for common layer configurations
  (sm_89, Triton 3.6.0) ships as package data (kernel/aotlib.py, `TRUESTAR_AOT=0` turns it off) and
  Lumen validations ship prebuilt; Triton compile workers and Lumen prebuild workers start during the
  compile; live CUDA graphs are tracked from import. `scripts/build_aot_library.py --check` and
  test_aotlib_current say when the library is stale. It is built with Triton line info off and keeps
  extern libraries by file name, so no build path ships (tests/test_aotlib_hygiene.py).
- Cold CPU start: the shared CPU kernels are one compiled function per kind and dtype form, built only
  when a program calls that form; generated kernels with row copies stay in numba's disk cache; a CPU
  program's first call hands its numba compiles to worker processes ahead of the call
  (kernel/cpu_procs.py, `TRUESTAR_CPU_COMPILE_WORKERS`; 0 or 1 compiles in the calling process). The
  float32 matrix product kernels (kernel/cpu_mm32.py) join the worker scheme, and their tile and per
  thread loops are compiled once and called instead of inlined at every site. On one Windows PC
  (fresh venv and caches, two runs each) a cold `examples/quickstart.py` took 32.2 s and 30.8 s,
  against 153.2 s and 174.0 s for the 0.3.1 development tree before this change; the warm run is
  unchanged at 6 to 7 s. A timing on one machine, not a bench row.
- The CPU compile workers exit after 30 s without a compile job (`TRUESTAR_CPU_COMPILE_IDLE`, 0 keeps
  them) and start again on the next compile.
- Transformer training (S1): K block tuning for full K slab half precision chains, gated by a bit for
  bit check against the default tile (`TRUESTAR_KBLOCK`); branched replay on by default
  (`TRUESTAR_BRANCHED_REPLAY`; a recording that fails falls back to the chain recording with a
  BranchedReplayFallback warning); a capture garbage collection fix; LayerNorm row joins on sm_86
  only; a one pass cross entropy gradient (`TRUESTAR_CE_GRAD_CAST`); an RMSNorm row sum over a 16 bit
  gradient in the kernel that reads it.
- resnet18 mixed precision training (S2): a pooled value is recomputed in its window readers instead
  of being stored in float32, and a float32 per channel value is recomputed from the 16 bit tensor
  (`TRUESTAR_FUSE_SKIP=winrecomp,chanrecomp` keeps the old plan); an optimizer update reading a native
  convolution weight gradient runs in the gradient step's last pass (`TRUESTAR_CONV_TAIL`).
- Lumen tap conv: Truestar's own PTX implicit GEMM convolution with the Triton tap conv's mma chain,
  for the measured resnet18 layers and their input gradients (`TRUESTAR_LUMEN_CONV`).
- Decode (S4): the split K merge runs in the main kernel (`TRUESTAR_SPLITK_MERGE`); sibling linears of
  up to 16 rows reading one input run as one linear over stacked weights (`TRUESTAR_SIBLING_LINEAR`);
  a faster static replay of graphed calls.
- Attention (S3): launch defaults only (float32 split product backward stages and key tile, forward
  query tile at head dim 64); the sums are unchanged.
- Memory (A2) and small batch (S6): a one output contraction kernel (the Lumen library slot too) may
  write its output over a residual its epilogue reads at the output's own index when that value dies
  there; a bound Lumen launch allocates its output in its own shape, so later in place writes over it
  are allowed; an in place library slot takes the same bound launch as an ordinary call.
- Row and epilogue fusions (`TRUESTAR_FUSE_SKIP` names each part), 1 x 1 downsample weights blocked at
  compile time on the CPU, and the attention backward's stored x3 scalings
  (`TRUESTAR_ATTENTION_X3_STORED`).
- The lean launch path calls Triton 3.8.0's C launch directly, as it does on 3.7.1, when a kernel has
  no scratch memory and Triton's sanitizer is off: a plain (no CUDA graph) training step makes fewer
  Python calls per launch there. Same kernels, same launch.
- The range check engine widens a parameter when a node first reads it and drops each value after its
  last reader; same outputs.

### Changed bits other than the CPU contract

- Float8 kernels on sm_89 widen their operands to float16 (exact) before the dot, because Triton's
  native Ada float8 dot accumulates at reduced precision. Float8 results on sm_89 change (toward the
  exact products); other GPUs are unchanged.
- The float64 CPU functions of 0.3.0 (kernel/cpu_math.py: exp, expm1, log, tanh, erf, sin, cos) stay
  Truestar's own, and the float32 vector paths added in 0.3.1 (cpu_vexp `gelu32`, `erf1p32`) use
  them, so no CPU kernel calls the C library's math. log and cos are rewritten from Truestar's own
  derivation (tools/fit_cpu_math.py fits their polynomials), so CPU results of log, cos, sin (through
  the cos kernel) and tanh (its small argument cut now derived, 2^-27) may differ from 0.3.0 by up to
  1 ulp on some inputs. The worst error of log drops from 0.83 to 0.54 ulp; cos, sin and tanh keep
  theirs. The four elementwise goldens that move are in the golden table below.

### Command line and agents

- `truestar --version`, `--help`, `explain`, `codes` and `switches` answer without importing torch; a
  bare `truestar` prints help with a place to start; a misspelt command gets "did you mean" and the
  failing command's own usage line; a carried TS code is kept (TS022 is no longer wrapped in TS021);
  a torch outside the declared range prints a warning.
- `truestar codes` is compact by default (filters by name, `--prefix`, `--search`; `--full` keeps the
  old document) and `explain` accepts `ts10`, `10` or a slug.
- New `truestar bugreport` writes versions, platform, set switches and the last error to a scrubbed
  Markdown file.
- MCP tools carry ToolAnnotations hints and a new `explain_code` tool; agent JSON gives each backend
  its notes and a parsed diagnosis, and a formula that loses its digits gets `rewrite_formula` as its
  first next action; paths inside the working directory print relative (`TRUESTAR_PATHS=absolute`
  keeps them absolute); skipped backends sharing a reason share one line. AGENTS.md and the MCP
  instructions present Truestar as a compiler and runtime first.

### Docs, records and tests

- Release bits: `scripts/release_bits.py`, docs/BITS_SCOPE.md, docs/release_bits/RECORDED.json and the
  release-bits workflow hash the outputs of a fixed CPU corpus of small compiled programs per release
  and fail CI on a difference not declared under "Release bits" in this file. It records what each
  release gave; it promises nothing about the next one.
- Cross chip evidence: the five GPU float32 rows of README and docs/CROSS_CHIP.md were measured on
  development code of 2026-11-24 that became 0.1.0 (not "0.2 code"), and the second run's Ampere GPU
  was an A10, not an A10G. Their raw fingerprint files are published in
  results/fingerprint_2026_11_24/. The rows whose raw files are not in this repository say so.
- Docs from a fresh install walk: the `cpu-kernels` extra for CPU users, the CUDA torch a bare pip
  install pulls on Linux, `--backends cuda` on a CPU machine, the first compiled call's one time
  build, Windows shells, and which examples exit 1 by design. Every public name has a docstring with
  an Example, and every code block in the docs runs as written.
- rng.py cites Acklam's published inverse normal algorithm without naming another project.
- Tests: the float16 resnet gradcheck test runs batch 4 at 64 x 64 (batch 2 at 32 x 32 left layer4 a
  1 x 1 map whose BatchNorm saw 2 values, and a float16 rounding near a ReLU tie flipped masks on
  some CI runners) and now also asserts that no issue code is raised; one kernel cache per test
  session, a host memory gate and host_memory marks on the largest tests; the TS780 stray reference
  test asks for the chain recording by name now that branched replay is the default; the attention
  x3 stored test skips only where the recompute baseline itself needs more shared memory than the
  GPU allows.

### Release bits

Differences of the release corpus (`scripts/release_bits.py check --set cpu`, docs/BITS_SCOPE.md)
from the recorded 0.3.0 hashes. Linux x86_64 and Windows amd64 give this tree the same 8 hashes. With
`TRUESTAR_CPU_ACC=float64` all 8 equal 0.3.0's.

- `causal_attention`, `conv_pool`, `layernorm_tanh`, `mlp_gelu`, `mlp_grad`, `rmsnorm_gated`, `softmax_head`: the CPU float32 accumulation contract (each case holds a matmul, linear, attention or convolution, now one fma32 per product in the flattened order; see below). `logsumexp_rows`, which has no contraction, keeps its 0.3.0 hash.

### Known issues

- On an A10G (sm_86), Lumen's norm, softmax and row reduction kernels (float32 and half) do not give
  the same bits as the Triton kernels they stand beside: 26 `bitwise_equal_to_triton` cases of
  tests/test_lumen_gpu.py fail, and its `test_routing_hook` routes 0 calls where it expects 2. The
  same cases fail the same way on 0.3.0 on the same GPU.
- The float8 tests are not skipped on GPUs below sm_89: tests/test_lpgemm.py,
  tests/test_fp8_block_tiny_scales.py, tests/test_quant_tiles.py and
  tests/test_quant.py::test_activation_quantizers_are_exact fail there with the TS1890 refusal (float8
  needs sm_89 or newer). The refusal is the intended behaviour; the tests lack the skip. Same on
  0.3.0.
- On hosts with under about 16 GB of free RAM, the first verified call of a resnet18 float16 AdamW
  step can be refused for host memory (TS1650): the process peaks near 15.8 GB during the float64
  check. Rerun, or free memory first. The step's outputs were bit identical in all 14 runs of the
  check; the memory cause is inferred, not reproduced on demand.
- tests/test_triton_procs.py: 2 tests fail on an A10G with Triton 3.8.0 (the compile workers' early
  sends); they fail the same way on 0.3.0.
- Under torch 2.11, tests/test_dtypes.py::test_cast_to_float8_rounds_to_its_grid and
  ::test_float8_inputs_widen_exactly_and_a_cast_rounds_to_the_grid fail: torch 2.11's float8_e4m3fn
  cast turns a finite value past the grid into NaN where other torch versions saturate to 448, and
  Truestar's cast follows torch's. The same two tests fail on 0.3.0 under torch 2.11 and pass on the
  CI torch (2.14.1). 0.4 gives the cast its own rule (saturate a finite value to 448 on every torch).
- With transformers 5.26.0, the CUDA tests of tests/test_hf_models.py for the MoE fixtures ergo,
  kolibri1_1 and qwen4_exp fail (9 cases): the import refuses an experts module with TS943 (an
  experts class with its own forward over the parent's), the export of one meets a float8 cast it
  cannot encode (TS2165), and the others find a different set of imported ops than they expect. The
  same 9 cases fail with the same messages on 0.3.0 on the same machine.
- tests/test_kernel_tune.py::test_tuning_picks_a_config_and_a_second_process_reuses_it fails under
  Triton 3.6.0 (the lean launch path is written for Triton 3.7.1); it fails the same way on 0.3.0.
- The ahead of time kernel library covers sm_89 with Triton 3.6.0 only; on other GPUs or Triton
  versions a cold process compiles its kernels as before (results are the same either way).

### CPU output bits change in 0.3.1, here is why

What changed. Every contraction of the compiled CPU executor (`CompiledExecutor("cpu")`, the numba
kernels: matmul, linear, bmm, a convolution window, attention scores and values, the training
step's dX and dW products) now keeps one float32 accumulator per output element, starting at +0.0,
and adds each product of its two float32 operands with exactly one fused multiply add,
`acc = fma(a, b, acc)`, rounded once to float32, in increasing order of the flattened reduction
index: k = 0 .. K-1 for a matmul, and for a convolution the input channel, kernel row and kernel
column taken as one index, lexicographically, into one accumulator (no partial sum per channel or
per kernel row). The float32 result goes to the epilogue (bias, activation) as before. In 0.3.0 the
same contractions added exact products into float64 accumulators (a convolution nested one float64
accumulator per level) and rounded to float32 once at the store. The rules are SEM-MATMUL-4 to 7,
SEM-LINEAR-4, SEM-ATTENTION-6, SEM-CONV2D-5 and SEM-CONV_TRANSPOSE2D-3 of docs/SEMANTICS.md; the
float32 register tiles (kernel/cpu_mm32.py, the `conv_f32_*` tiles of kernel/cpu_shared.py) keep
that order in each vector lane.

Why. The float64 contract runs at half the float32 FMA rate of the same cores, so every CPU row of
the S7 bench lost to torch eager. On 2026-12-06 the float32 contract was made the
default (docs/QUALITY_BAR.md, P81).

What stays. The bits are deterministic and the same at any thread count: the work is split
across threads by outputs, never within one sum. Every other sum (row sums, norms, variances, a sum of `x * y` over
axes both factors share, the order free sums) keeps its float64 accumulator. Each program's first
call float64 check is unchanged and passes (an attention block, the convs and linears of the tests
included). The float64 reference interpreter is unchanged.

How to get the 0.3.0 bits. Set `TRUESTAR_CPU_ACC=float64` before compiling (docs/SWITCHES.md): the
0.3.0 contract, its tiles and its kernel cache keys come back, and every 0.3.0 conformance golden
keeps its digest (recorded under the case id with `@float64` appended).

Bounds. `gemmbound.enclose_matmul` names both contracts: `cpu_executor_float32` (the any order
float32 radius) and `cpu_executor_float64`; `cpu_executor` follows `TRUESTAR_CPU_ACC` in the calling
process. `slopecheck`'s `cpu_linear` tier states gamma_K(2**-24) for the float32 contract and
`cpu_linear_float64` keeps gamma_K(2**-53). `truestar roundmodel` exports a binary32 accumulator
by default (docs/ROUNDING_MODEL.md).

Goldens that changed, regenerated by `python scripts/gen_conformance.py` and listed by
`python scripts/golden_changes.py v0.3.0 --check` (which fails on any changed golden without a
contraction, other than the four cpu_math cases of the log and cos rewrite; there is none).
tests/conformance/golden/test_sem_contractions.json changed with the contract, and
test_sem_elementwise.json in its four cpu_math cases only; the four other files are unchanged. Each
changed case is a contraction under the float32 contract or one of the cpu_math cases:

| file | case | old sha256 | new sha256 | why |
|---|---|---|---|---|
| test_sem_contractions.json | `attention/bool_mask` | `f7fe613b8a5a4fafc5f1eb50cd5d14d8f443976e0629a5d5a67f38d7056aad72` | `ae69bf46077d23638fbc52cb2f5e38f4bfd0901d0734e31d314252caae10c14e` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `attention/gqa_causal_window` | `7caec889b922088fd268367ed02693a4f9298179ccace1986455bd9c1f721b5b` | `96f3153fd9ef9251171c1a15c505f5fb03f2ac9a125421fea5b5510f7dd9b82f` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `conv2d/order_planted` | `-` | `da299f982933ebfafcaeb618103952ee876b065d141ee1fe080bd1cda89d7bd1` | new case: a contraction under the float32 contract |
| test_sem_contractions.json | `conv2d/pad1_nested` | `1a810535c83ac148262237e5a20da2b6d4f369e89064dc2398db02c9d06c0ca3` | `680819118d1d93a9ba96a2d8975fd45f043e799fdc0cbcbe0ce5f3c917231044` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `conv2d/stride_dilation_groups` | `b1f66dced5abdd6c522258d9f00704915a9216f08681c6dcc5d06145ad02780d` | `cf2a88fe99f219a53e7401c3fbd0683604128b3f17d93df8c6f7d067c38738fc` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `conv_transpose2d/s2_p1_op1` | `26133d1cea198f849a8c6a60bbe8a7447b520536635571f6f0299d528cdf1adc` | `5af17d4b1141a3e8b8d60fbf6a5403acf4a1bd3abebe042b62b5702d3feb611c` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `linear/bias` | `368233b89001540ac8c26f74d12a4d158c53ad36a211d78076fdb0dab99d0e82` | `ea3ab5ac69b819cf23b9921fca8a1fb1f6f217049c939e3e982606bf238a43ee` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `matmul/broadcast` | `11cc6a8ccefc191c35b2f7dcb3c522cca81c9cc8fc9bf19f25279236fbff6feb` | `a4932881502bac7451070b6e2a25b9544848bdd95f1837c94144f62b0bc6a4cf` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `matmul/m37_k300_n130` | `556e9b10a5564bb8f7d740c825cfc2293f1d04b95cf480c00f4fe37e6e945af8` | `ebf0b797c9d5b1e0324d70469659c2d88727c6ff5bb7b6cf4ed4797a05a3e65a` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `matmul/specials` | `aa9497b125a833b67c58b4e277005347370a8dd73a2e413890c3ff4a6581677f` | `80e2b1dd91ced814bd67d3e510f2d6866503b4eac8e7e5568e55334e19ac8812` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_elementwise.json | `elementwise/cpu_math_cos` | `eb53435f28fa1ac932e87181d2de833a68009a6d4798c583f99489234b145c34` | `4e589b78eeb2e2ae2fa762d22d0d810280e02726d759d6ca01321707e73c7fb5` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |
| test_sem_elementwise.json | `elementwise/cpu_math_log` | `feb0c2c7b7eacd70494803b2e50898ac9056621ccd2532cba15c9555930130ba` | `79f79a8227b54bc597006fd80d70a6905430f6258d330a63da30fe55e21182b5` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |
| test_sem_elementwise.json | `elementwise/cpu_math_sin` | `c66fa808e35743810c6941fd9d7c2f96ccf5d6ed054081bd9dfbcb1282f0f936` | `2f37e0a3c08f1b1616afbd08efddf7c7dce57e504c071b05199a49e72b82f35e` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |
| test_sem_elementwise.json | `elementwise/cpu_math_tanh` | `b9493f63c820a24541bc069a2a9ae0014724b7dbef0141ee81a52352f52dea2a` | `6880c7fc213f11f37d63bd6389d8f11f9a9c2daa919ecca998395a5f66ee8332` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |

New cases recorded under `TRUESTAR_CPU_ACC=float64`, each with the 0.3.0 digest of its case id without the suffix (`conv2d/order_planted@float64` is new with its case): `attention/bool_mask@float64`, `attention/gqa_causal_window@float64`, `conv2d/order_planted@float64`, `conv2d/pad1_nested@float64`, `conv2d/stride_dilation_groups@float64`, `conv_transpose2d/s2_p1_op1@float64`, `linear/bias@float64`, `matmul/broadcast@float64`, `matmul/m37_k300_n130@float64`, `matmul/specials@float64`.

## 0.3.0 (2026-12-06)

Speed figures for this release: the README "Measured" table, one row per official group (official
pass of 2026-12-06 on one NVIDIA L40S (sm_89), development commit 7b001cff, named in the raw files; it is not in the public history, and its src/ tree is the one tagged v0.3.0; raw rows in results/bench/2026-12-06_7b001cff/).
On the project's internal 100 point scorecard (RANKING_0.3.0_FINAL method) this release scores 74.7:
28.6 measured, from the 11 benchmark groups worth 42 points, and 46.1 judged, for the 9 groups that
have no benchmark (judged at 44.5 before this release). PyTorch 2.11 is at 83.0 on the same
scorecard; Truestar does not beat it overall. The README "Measured" section has the details.

### Migrating from 0.2

Checked against 0.2.1 from PyPI (tests/test_compat_021.py): every 0.2.1 tutorial page and the
quickstart run once the renames below are applied to their text (the command line part of the export
page also needs the TS1980 step below); every `.tsx` artifact and safetensors file 0.2.1 wrote loads.
No public name of `truestar`, no signature, default, CLI command or CLI flag was removed or changed,
except:

- Names taken from other projects are renamed to Truestar names. The old names are removed, not kept
  as second names: code that uses one stops with an AttributeError or ImportError (the AttributeError
  names the replacement). Rename them in your code:

  | 0.2 | 0.3 |
  |---|---|
  | `@truestar.function`, `truestar.frontend.function` | `@truestar.native`, `truestar.frontend.native` (same arguments) |
  | `truestar.assert_close(fn, inputs, out)` | `truestar.assert_derived_close(fn, inputs, out)` (same arguments; the pytest fixture was already `assert_derived_close`) |
  | `truestar.ir.vmap(program, ...)`, module `truestar.ir.vmap` | `truestar.ir.batched(program, ...)` (same arguments), module `truestar.ir.batching` |
  | `truestar.ir.jvp(program, wrt, of=None)`, `truestar.ir.forward.JVP_RULES`, `jvp_rule_table()` | `truestar.ir.pushforward(program, wrt, of=None)`, `PUSHFORWARD_RULES`, `pushforward_rule_table()` |
  | `truestar.ir.jacfwd(program, wrt, of=None)` | `truestar.ir.jacobian(program, wrt, of=None, mode="forward")` |
  | `truestar.ir.jacrev(program, wrt, of=None)` | `truestar.ir.jacobian(program, wrt, of=None, mode="reverse")` (`mode` is required) |
  | modules `truestar.kernelbench`, `truestar.kernelbench_triton` | `truestar.kernelcases`, `truestar.kernelcases_triton` (same contents) |
  | IR op `custom_vjp`, `truestar.ir.custom_vjp.inline_custom_vjp` / `has_custom_vjp` | IR op `custom_grad`, `truestar.ir.custom_grad.inline_custom_grad` / `has_custom_grad` |
  | min cut recompute module `truestar.compiler.remat`, `apply_remat`, `cp.remat_summary`; codes `remat_mincut_plan` (TS1110), `remat_offload_plan` (TS1111) | `truestar.compiler.mincut_offload`, `apply_recompute_plan`, `cp.recompute_summary`; `recompute_mincut_plan`, `recompute_offload_plan` (same TS numbers) |
  | artifact extension `.tsx`; `truestar export --to tsx`; conform runtimes `tsx:reference`, `tsx:cpu`, `tsx:cuda`; conform format name `tsx` | `.tstar`; `--to tstar` (still the default); `tstar:reference`, `tstar:cpu`, `tstar:cuda`; `tstar` |

  Files are unaffected: a `.tsx` artifact or checkpoint written by 0.2 loads unchanged (the reader
  goes by the file's contents, not its extension, and reads a 0.2 `custom_vjp` node as `custom_grad`).
  New files are named `.tstar` in every example and default; rename old files only if you like.

- Pickled files are no longer read by default (TS1980): `truestar run model.tstar x.pt` and weight loads of
  `.pt` / `.bin` refuse them. Convert once with `truestar convert-weights x.pt x.safetensors
  --allow-pickle`, or opt in per file with `--allow-pickle` / `allow_pickle=True` (read in a separate
  process), or read the tensors yourself with `torch.load(path, weights_only=True)` and pass them or
  save them as safetensors. Inputs and outputs in `.safetensors` need nothing (docs/SAFE_LOADING.md).
  This refusal is a safety default and stays.
- A run checkpoint written by 0.2 (`step.save`) does not resume exactly on 0.3 (TS764: another step
  program wrote it). Load its weights and restart the optimizer with `step.load(path, weights_only=True)`,
  or finish the run on 0.2.
- `truestar.rlkernels.rl_mode`, `KernelTrace`, `RLModeError`, `RLKernelError`, `KERNEL_OPS` and
  `available` are gone (see Removed): use `truestar.onpolicy` with `CompiledExecutor(policy_invariant=True)`.
- Compile and tune caches from 0.2 are not reused: the first call of each program compiles again.
- Outputs move once where "One time bit changes" below says so; regenerate stored digests.

### Known issues

- S1 LLM training step: 12 of 16 rows lose to the best baseline, down to 0.62x.
- S2 CNN training, convolution backward and vision inference: 1 of 4 rows lose to the best baseline, down to 0.88x.
- S3 attention forward and backward: 4 of 50 rows lose to the best baseline, down to 0.79x.
- S4 decode attention and decode steps: 3 of 40 rows lose to the best baseline, down to 0.87x.
- S5 GEMM: 4 of 42 rows lose to the best baseline, down to 0.79x.
- S7 CPU executor: 4 of 4 rows lose to the best baseline, down to 0.26x.
- S8 mixture of experts: 1 of 24 rows lose to the best baseline, down to 0.94x.
- A1 cold compile and warm start: 4 of 8 rows lose to the best baseline, down to 0.57x.
- A float32 contraction whose output has more than 2^31 elements (an 8 GB float32 output) is outside the Lumen GEMM's 32 bit offsets, so that weight runs on Triton instead and its bits differ from smaller batches of the same model.

### New in 0.3

- Exact decision certificates (`truestar.decisions`): top k, argmax, routing and sampling decisions whose float64 margin is too small to trust are named and adjudicated, with a sampled audit mode (docs/DECISIONS.md).
- Error budget profiler (`truestar.errbudget`): the lowest precision format per layer that keeps a model inside a stated error budget, certified at the full budget (docs/ERROR_BUDGET.md).
- `truestar verify`: judges a kernel Truestar did not write (Triton, CUDA, others) against float64 with derived bounds; first divergence finder, bits gate, evaluation certificates and a CUDA to ROCm migrate check (docs/VERIFY.md, docs/BISECT.md, docs/EVAL_CERT.md, docs/MIGRATE_CHECK.md).
- Training rewind, branch and exact replay (`truestar.trainreplay`, docs/TRAIN_REPLAY.md); upgrade packs that move a model to a new Truestar version without revalidating it from scratch (docs/CHANGE_PACK.md).
- CPU referee for verifiable inference (`truestar.referee`, docs/REFEREE.md) and a GPU health audit by replay against a CPU twin (`truestar.gpuaudit`, docs/GPU_AUDIT.md).
- Safe loading: pickle refused unless opted in (read in a separate process), safetensors and npz inputs, a float64 check after every load (docs/SAFE_LOADING.md); `truestar.fit(callbacks=...)` with ready tracking sinks (docs/TRACKING.md); run manifests.
- On policy RL: `CompiledExecutor(policy_invariant=True)` gives trainer and sampler logits that are bitwise equal (`truestar.onpolicy`, docs/ONPOLICY.md).
- FP4 training: NVFP4 and MXFP4 linear layers with derived error bars on any device, including GPUs without FP4 tensor cores (`truestar.quant.fp4train`, docs/FP4_TRAINING.md).
- Quantized checkpoints: GPTQ (2, 3, 4 and 8 bit), EXL2, bitsandbytes int8, HQQ and Marlin weights import into one affine format with its own CUDA kernel (codes packed along the row, grouped scales, integer zero points on the tensor cores); quantized MLA projections in the native decoder; QAT and an own bit plane writer (docs/QUANT.md).
- Context parallel causal attention training, bitwise at cp = 1, 2 and 4 (docs/CONTEXT_PARALLEL.md); MoE expert parallel with a deterministic combine.
- Hugging Face coverage: more of the top 80 architectures import, and traced import works without torch.export (docs/MODEL_COVERAGE.md); Qwen3 Next cached decode, bitwise anchored hybrid decode and Falcon H1 on CUDA; flow matching and DiT recipe with Wan and LTX import.
- Export: Hugging Face LLMs and Qwen3.5 to ONNX and LiteRT with device checks (docs/EXPORT.md).
- Decode: half precision K chunks, GEMV and SwiGLU split paths and split K decode; float32 attention by three float16 split products.
- TPU: `truestar.tpu`, a hand written JAX integer version of the 19 cross vendor test cases (18 of 19 equal the RTX 5060 and Radeon 780M bits on a Kaggle TPU v5e; Truestar programs do not compile to TPUs, docs/TPU_BACKEND.md). sm_100 and gfx950 compile targets (compiled, not run).
- Every plain raise in the user facing packages names a TS code with a fix text (docs/ERRORS.md).

### Models, import and export

- ONNX: the float64 reading of an exported model rounds a Cast to float16 as the reference runtime does, and the `triu`/`tril` lowering refuses a symbolic diagonal by name instead of taking a dead branch (tests/test_onnx_cast16.py, tests/test_onnx_band.py).
- ONNX export lowers `triu` and `tril` to `Trilu` (opset 14+), so HF decoders with a symbolic sequence length (Llama, Qwen2 causal masks) export instead of stopping with TS1412. New test `tests/test_onnx_band.py`.
- Export: truestar export --to onnx writes opset 23 (Attention, RMSNormalization, RotaryEmbedding) and 27 (LinearAttention, CausalConvWithState) when the program has that structure, keeps every symbolic dim, and exports native functions without torch.export; LiteRT covers transformer and Gated DeltaNet / Mamba 2 models; a written .tflite can be checked on a Qualcomm AI Hub phone (TS1783 to TS1785). Fixed: mean/sum in deploy writers reduced every axis. Needs onnx 1.22 and onnxruntime 1.32 for opset 23 and 27 (older installs get opset 17, TS1780).
- Export: LiteRT linear attention is one WHILE loop by default (recurrence="unroll" keeps the steps, all on a phone NPU); LiteRT token ids are int32 (the S24 NPU now runs the embedding); HF decoders export to ONNX with a symbolic sequence length; Qwen3.5 and Mamba2 convolutions are CausalConvWithState at opset 27.
- Import: traced import without torch.export: models with a Python branch on a tensor value (Longformer, Qwen3 Next on transformers 5.0) import, every value read into Python a checked decision (TS1771 to TS1775); fixed size strided views as gathers; nan_to_num; HF top 80 coverage 60 to 70 (94.3% to 98.0% of downloads).
- Qwen3 Next cached decode at batch 8 on a GPU no longer stops with a KeyError: the GPU reference keeps the inputs of the compared convolution state (tests/test_hf_cache_batch_decode.py).
- Swin on transformers 5: expanding to a new batch symbol keeps the layout, and the verify sum bound uses the full expected squared partial sum.
- EXL2 float16 decode with rotary embeddings no longer stops with a ProgramMismatchError: attention rounds a 16 bit q, k or v computed inside the kernel to its stored precision (tests/test_quant_exl2_rotary_round.py).
- Quantized checkpoints: MXFP4, MXFP8 and NVFP4 checkpoints (compressed tensors and ModelOpt layouts) are read byte for byte; the Kimi uint8 packed 4 bit layout was refused with TS464 and is now supported. `model.half()` and `.to(dtype)` keep quantized and MX weights on their device (docs/QUANT.md, tests/test_quant_mx_ckpt.py).
- Transformers 5.25: Ergo, Beam, Mistral Large 4, Muse Spark, LFM3 and Kolibri 1.1 import; hub kernel linear attention and its cache path lower; HF top 80 on transformers 5.25.1: 74 of 80 (docs/MODEL_COVERAGE.md). A mixture of experts forward the MoE lowering does not know is refused (TS943), and a replaced expert or block forward is checked against float64 in its static form before it is trusted (TS944, docs/MOE.md).
- torch 2.14: the text importer reads a value taken from a tensor whether torch writes it as item or, after a retrace, as _local_scalar_dense, and reads torch 2.14's sym_ite(b, 1, 0) as the bool to int cast it replaces (any other sym_ite is refused), so models with a checked tensor value import on torch 2.14.1 as on 2.11.
- Compatibility: gpt_oss, qwen3_next and siglip2_vision import, compile and export on transformers 4.57.6 and 5.0.0 too (the 0.2.1 per family floors are gone).
- Import: DeepSeek V4, GLM 5 next and Qwen4 exp import (token sparse indexers adjudicated like the DSA indexers, tested with planted exact ties); a boolean mask built from sizes and weights folds to constant positions with a run time check; the traced import keeps nonzero and x[mask] at the traced count with a run time check; HF top 80 coverage 73 (98.8% of downloads).
- Export: `causal_conv_state` (Qwen3.5, Mamba2 and hybrid convolutions) lowers to ONNX CausalConvWithState at opset 27 and to its exact decomposition below it and in LiteRT; CoreML and ExecuTorch writers reduce a mean over the dims it names.

### Training

- Training: a single device `train_step` without clipping by norm and without loss scaling computes its
  gradient norm and non finite flag with row values stored by the update kernels (390 instead of 546
  kernels for the small flow transformer step on CUDA; parameters and optimizer state are the same
  bits; the reported norm adds the same sums in another fixed order). The step program, and so its
  checkpoint hash, changes: a 0.2 checkpoint of such a step is refused (TS764), and the message says
  how to resume: load it with 0.2, or `step.load(path, weights_only=True)` to keep the weights and the
  step count with new optimizer state.
- Training: a `layer_norm` without weight and bias over one fixed size last dim keeps its forward whole
  in the reverse pass (the fused layer norm kernel, which multiplies by the reciprocal square root
  where the lowering divided by the square root) and its backward is one kernel (new IR op
  `norm_rows_grad`): the small flow transformer step on CUDA goes from 390 to 347 kernels. The float32
  bits of such norms move (deterministic, float64 first call check passes, reruns bitwise equal);
  norms with a weight or bias are unchanged.
- Convolution: opt in Winograd F(2x2,3x3) input gradient for float32 3x3 stride 1 (`TRUESTAR_CONV_WINOGRAD=1`, default off), checked against a bound derived from the Winograd order; non float32 operands take the direct kernel.
- Training: CPU planning joins scalar reductions into row bundles and refuses fusing a stored with an unstored value of one storage (resnet18 bf16 SGD plan 335 to 316 kernels). Same bits.
- Training: `nn.cross_entropy` without label smoothing is one op (`fused_cross_entropy`), and a
  `train_step` whose loss reads a linear head's logits takes the head and the loss as one
  `linear_cross_entropy` (rows in blocks, classes in ascending chunks): the step no longer holds the
  [N, C] log probabilities, gather's zero fill and scatter_add (3 x 393 MiB at vocab 50304 and
  2 x 1024 rows). One time bit change: the loss and the head's gradients are summed in another fixed
  order (float64 first call check passes; loss and gradients within 1e-5 of torch float64; reruns
  bitwise equal; a row's loss and dx do not depend on the batch). Without `ignore_index` the rows of
  target -100 are left out, as torch's default. The step program and its checkpoint hash change
  (TS764 says how to resume a 0.2 checkpoint). TRUESTAR_LINEAR_CROSS_ENTROPY=0 keeps the head apart.
- Training: in a native `train_step`, `nn.cross_entropy` (no label smoothing) after a linear head becomes one fused linear + cross entropy step; a target outside [0, C) is refused (TS504) as before.
- Training: a batch norm's input gradient and its first stage sums run as one row program per (batch, channel) on CUDA (TRUESTAR_FUSE_SKIP=normfold or foldinline leaves them apart), same bits; a weight copy written to its old block is no longer taken for an in place write during capture (TS780).

### Kernels, runtime and GPUs

- Same bits mode (`same_bits=True`) is faster with the same output bits: a round once function falls back to float64 per value instead of per tile, half and float32 contractions take deterministic mode's tile on the same K walk, and several order free sums of a one row program run side by side; same bits training over a dynamic batch no longer stops with a ShapeError. PROVISIONAL speed from a short A/B on an RTX 5060 Laptop, not yet measured by the clean bench: the day one transformer forward about 3x faster in float32 and 2x in float16, its graphed training step about 2x.
- Keyed token sampling (`truestar serve`, onpolicy draws and the top p mask) computes its weights with the round once exp instead of NumPy's, so the same logits and key give the same token on every CPU (before, a host whose exp rounded differently could pick another token). Flush to zero changes results below about -708 (docs/SERVE.md).
- Default mode: no timing chooses bits. The library side of a float32 contraction (Lumen GEMM or the Triton launch) is fixed by a route rule on shapes, strides and dtypes, never timed and never read from the tune cache, and it does not depend on the row count; launch config searches time only parameters that keep the summation order. Bits no longer depend on the tune cache (cold, warm, cleared, older or TRUESTAR_TUNE=off) or on the batch size, up to the 2^31 element output limit under Known issues (docs/KERNEL_IR.md, docs/LUMEN.md).
- Round once exp, log, erf and tanh: elements a float32 pair evaluation certifies are computed that way, only the rest take the float64 sequence; bits unchanged (exhaustive sweep over all 2^32 float32 inputs on an RTX 5060 and a Radeon 780M, recorded in docs/data/roundonce_fast_sweep.json and keyed by the generated source and Triton version; docs/ROUND_ONCE.md). PROVISIONAL speed from a short A/B, not yet measured by the clean bench: round once exp and log kernels about 13x to 15x, round once attention 2.6x to 3.3x on an RTX 5070 Ti.
- Real GPTQ checkpoints: the loader drops the all zero biases that some exporters write for quantized linears the native model has no bias for (listed in `info.ignored`); a nonzero or NaN bias is still refused with TS1393 (tests/test_quant_real_gptq.py).
- `no_host_sync` also refuses `tolist()`, `numpy()` and `numpy.asarray` of pinned bytes that an asynchronous copy in the block writes.
- `no_host_sync` refuses a host read of pinned memory that an asynchronous copy in the same block writes.
- Shared memory fit for forced launch configs: a forced config over the GPU's shared memory drops pipeline stages only (tile, key block and warps stay as asked, same bits), so float32 split KV decode with head dim 128 runs on sm_120 (101376 B) instead of stopping with TS700; the config source reads "forced, fitted to shared memory (same bits)" (tests/test_shared_fit.py).
- graphed(): the warm up host read screen no longer counts an asynchronous copy into pinned host memory as a host read, so programs that carry sentinel flags record as one CUDA graph again instead of stopping with TS800; every real host read is still refused (tests/test_graph_host_reads.py).
- Turing (sm_75, T4) attention: forward and backward pick tiles that fit the 64 KB shared memory of sm_75 and are checked by the float64 first call check like any other config; sm_80 and newer keep their tiles and bits (tests/test_xvendor.py). New tests `tests/test_sm75_tiles.py`, `tests/test_t4_refusals.py`; docs/CROSS_CHIP.md updated.
- Torch free runtime on NVIDIA plans attention with the NVIDIA tile: `target_limits` carries the vendor, so `TRUESTAR_ATTENTION_F32=ieee` attention gives the same bits through the native runtime as through the torch path; the NVIDIA AOT path records its vendor, and a TS890 relief keeps an attention's BM and warps (fewer stages only). New tests `tests/test_nvaot_vendor.py` and an attention case in `tests/test_runtime_native.py`.
- Torch free runtime: compiling and launching kernels through the native runtime no longer imports torch (`f32_products` moved to `truestar.kernel.f32products`, which imports only `os`; the float32 x3 planner plans first and reads the attention switch only for an attention plan). New test `tests/test_runtime_torchfree_imports.py` blocks torch and checks every function that ran.
- Kernels over tensors past 2**31 elements: a Triton launch whose tensors reach that far runs the wide form of its program, every index source (program index, tl.arange, unrolled term index) in int64, so offsets no longer wrap (before: a row sum over a (65537, 32768) half tensor read row 65536 at offset -2**31). Same program, same bits as the narrow form; narrow launches unchanged (CODEGEN 24).
- Lumen strict float32 GEMM: big square schedules (16 x 8 and 8 x 16 register blocks with one operand set, SgemmConfig.prefetch) and int4 128 row tiles for M >= 256, same bits as the defaults, built but off (gemm_f32.BIG_SQUARE, quant.kernels.W4_BIG) until the locked pass times them.
- MoE: on GPUs where Triton has no tensor core dots (NVIDIA below sm_80, e.g. T4) the routed experts take a spill free FMA tile rule (the tensor core tiles spilled 21 to 70 KB per thread there); same kernels, slot order and bits.
- Lumen strict float32: a one thread per column GEMV for 1 to 8 rows and 8 row schedules, tried by the autotune for decode batches; the same ORDER_FMA bits as every other schedule, each GEMV proved by its own validator.
- Graphs: `truestar.l2_persist(program)` keeps a persisting L2 window over a graphed program's weights for a block (previous limit restored on exit and on an exception; TS803 names a graph recorded before the block); `TRUESTAR_L2_PERSIST=1` does it per replay. Same bits either way.
- Graphs: every CUDA graph recording pauses Python's cyclic garbage collector (torch 2.11 no longer collects before a capture), so a dead graph freed mid recording can no longer invalidate it; this was the intermittent cudaErrorStreamCaptureInvalidated of automatic graph replay after other GPU work in one process.
- Kernels (CODEGEN 24): a launch over tensors past 2**31 elements runs the wide form of its program (int64 program indices, aranges and unrolled term indices; strides keep Triton's typing), the same program and the same bits; smaller launches are unchanged. Kernel caches rebuild once.
- Lumen: Lumen softmax is again bit equal to the Triton route and runs instead of falling back; outputs unchanged.
- FP8 quantizers on sm_89: every float8 activation, group, training and tensor quantizer and the NVFP4 E4M3 block scale rounds its float32 quotient onto the E4M3 or E5M2 grid before the cast, so the codes are the format's rule on every GPU (Triton 3.7 casts through float16 below sm_90, which double rounded next to the float8 midpoints on an L40S); the grid rule equals torch's cast for every float32 up to the format's largest value, both signs, in a CPU sweep of the rule, and the kernels are checked in Triton's interpreter and on GPUs (docs/QUANT.md, tests/test_fp8_cast_route.py). Codes on sm_90 and newer are unchanged.
- FP8 and FP4 quantizers keep a NaN input NaN (the saturating clamp turned it into the code of the largest value); in NVFP4 a NaN input gives a NaN tensor scale and an infinite input a NaN block scale.
- Below sm_89 the float8 training quantizers and the fp8, int4 and nvfp4 KV cache decode are refused with TS1890 before anything compiles, like the other FP8 kernels (on an A10G a Triton CompilationError escaped); int8 KV caches run there.

### Distributed and multi node

- Multi node jobs detect a hung rank: a rank whose heartbeat beats but that does no work (no kernel compiled, no program called, no meeting reached) for `TRUESTAR_HANG_TIMEOUT` seconds (default 1800) ends the job with an error; ranks meet before every parallel step and the store marks each attempt (docs/PARALLEL.md, docs/SWITCHES.md).
- Multi node jobs: ranks meet before the first step and send heartbeats, each restart attempt claims its own store key, suspended Windows ranks count as gone, and a job wide hang deadline ends a stuck job with an error (docs/PARALLEL.md, docs/SWITCHES.md).
- Multi node launch: every rendezvous, store and subgroup wait carries the job's deadline (new `--attempt-timeout`), and ranks exit when their launcher dies, so an unreachable rank 0 ends the job with an error instead of hanging it (docs/PARALLEL.md).
- Distributed: the reference interpreter's compute dtype and cond hook are per thread (two first call checks at once in one process no longer share them); `reference.COMPUTE_DTYPE` is read only, set it with `reference.set_compute_dtype`. A data parallel replica holds one gradient copy through the update; automatic CUDA graphs skip calls whose planned working set is over 1 GB; a causal `nn.TransformerBlock` keeps attention whole and differentiates it with the fused attention gradient; `truestar launch` resumes from the newest checkpoint every replica finished (`launch.last_complete`). Same bits.

### Verification and tolerance

- End to end check: a compiled output over its float64 bar that is accepted because it lies within the bound derived from the program is now named with a TS784 warning (DerivedBoundAcceptWarning, listed in derived_accepts); none is accepted silently, and the docs no longer promise a refusal the derived bound overrides. Program chains (compile_program of a program that splits into parts) now forward every compile option to each part, among them end_to_end, accept_ill_conditioned, same_bits and memory_budget, which a chain dropped before.
- Kernel check range overflow report: the trace skips uninitialized memory, widens inputs before the op runs and names the first op past the float32 range, so a float32 range overflow is reported as TS210 on every GPU (it read TS200 on the RTX 5060).
- Kernel check range model: a float32 cumprod that underflows to 0 (or to subnormals) and whose float64 prefix comes back is held to the float32 running product from there on, so a correct sequential kernel is ok (was TS200); NaN is refused where the cumprod model is an infinity; a cumsum's model is NaN only in rows where a tree scan can overflow both ways (tests/test_verify_range.py).
- Signed zero in min and max follows IEEE 754-2019 (-0 < +0; docs/IR.md): `maximum`, `minimum`, `fmax`, `fmin`, `amax`, `amin` and `relu` give +0 (max) or -0 (min) on a +0 / -0 tie whatever the operand or lane order, in ir.run, the kernel backends, the compiled executor and the float64 references. Bits move for zero ties only (torch keeps an operand there); NaN rules unchanged. CUDA (Triton) kernels still return +0 for some -0 results: open, the CUDA legs are strict xfails.
- Kernel check (`truestar kernel`, `truestar verify`, `assert_derived_close`): a cumprod or cumsum whose float32 running value leaves the range is held to its float32 range model (the infinity stays along the rest of the scan; the candidate may give that infinity or a finite value within the bound, an infinity of the other sign is refused); a cumprod element carries the error of its multiplies (was a 4 ulp rule); the absolute floor is taken over the elements the working dtype can hold (it was infinite for outputs whose float64 squares overflow). `truestar verify` runs inputs times 3 as a domain variant again. A correct sequential float32 cumprod on `torch.rand * 3` inputs was divergent and is ok; planted bugs on those inputs stay refused (tests/test_verify_range.py).
- Derived tolerance: the probabilistic tier of round to nearest running sums (sums, norms, float32 matmuls without TF32) takes a step deviation of u / sqrt 3, the kernel check's sum model (bounds of sum dominated float32 outputs up to 1.7x tighter; rigorous tier, TF32 and 16 bit tensor core products unchanged). Context parallel attention: the backward is judged from its own inputs (saved o and lse); an error planted at 1.5x or 10x of its derived bound is refused on o, dq, dk and dv (on every CPU: relative to the bound, not the clean error).
- Checks: a top k route is judged per compared pair band and its indices must be distinct and inside the row; the float64 sigma divides by the sample count as an IEEE quotient on CUDA (host and device held sigma agree for any sample count); folded tile checks use seeded operands with the call's exact strides.
- Checks: the tighter sum bound now judges only sums whose terms round at most once (a load or a product of loads); a sum of computed terms (an LSTM projection fused with its cell) keeps the fixed tolerance and the derived run that rounds every node, as before. A correct CUDA LSTM with proj_size was refused. No bit change.
- Checks: a sum of computed terms is judged by a term error model again (each term's own rounding, exp and sigmoid with their range reduction at (4 + |x|) u), so correct kernels like exp(100 x) inside a sum are no longer refused; no bit change.
- `fingerprint compare`: TS743 (exit 1) is raised only for the claimed rows, deterministic float32 with TF32 off (and the portable arm), between two files of the same Truestar version and commit; deterministic half precision and TF32 rows and files of different Truestar code are listed as TS746 and the claim line reads not tested (docs/CROSS_CHIP.md).
- Benchmark harness (scripts/benchspec.py, docs/BENCHMARKING.md): quotability rules. A row is quotable only with every required baseline side; for attention that is torch's default SDPA dispatch choice, the deterministic baseline and autotuned flex attention, while FlashAttention 2 and forced SDPA backends are optional and read not available only for an ImportError or torch's "No available kernel" (any other failure keeps the row PROVISIONAL). A row's start is judged by its own gate preflight; decode block rows carry an eager CUDA graph side; the per case host cap is recorded per row (at most 20 GB).

### Memory, CPU and compiler

- Compiled CPU kernels called from several threads at once: Truestar asks numba for a thread safe threading layer (TBB, then OpenMP); where only the workqueue layer loads, which aborted the process when two threads launched parallel kernels together, those launches now run one at a time (each still parallel inside) and TS1835 says so. The bits are the same on every layer (docs/BACKENDS.md).
- Memory plan: before a contraction or attention step's first launch, while its config still waits for a tuning search, the plan holds the largest workspace of the search's candidates (an upper bound, with a note); it was left out (a never launched program planned 2 to 4.7 MB short at 1024 x 1024 and 4096 x 512). Exact once the config is chosen.
- Memory plan: a plan made before a launch at a new size reads the library duel when it is already decided (in the process or in the tune cache) and plans that side, so it no longer depends on which side the first launch picked; memory_plan(inputs) reads the inputs' alignment (no aligned copy bound for an aligned input), memory_plan(dims) keeps that bound.
- Compiler: a program's own float dtype comes from its weights (params of rank 1 or more); inputs count only in a program without weights. The Falcon H1 cached decode step of a float64 model reads float32 SSM states larger than its weights, so it was taken as a float32 program and every float64 value in it became a float64 island; its CUDA cached decode now runs (testing_hf.LOWERED_CUDA_DECODE_GAPS is empty). A float64 contraction on CUDA (a real float64 island) now dots float64 operands into a float64 accumulator with one program along K (CODEGEN 23): before, its operands were converted to float32 and its first call check refused it at about 1e-7 (tests/test_nominal_state.py).
- Memory plan: a CUDA linear the duel gives to the library slot (Lumen float32 GEMM) is planned at what its call allocates (split partials, the row order copy of a left factor without a 2D view, a reshaped non contiguous residual, aligned copies when a storage offset leaves an operand misaligned; a program input, whose offset the plan cannot know, gets its aligned copy planned as a bound), so the planned peak equals the measured one again for planned buffers and stays an upper bound for any input; the whole reservation stays the bound before the duel. Host memory guards (compiler/runtime.host_room and the float64 derivation) read the process cgroup cap, v2 or v1, and take the smaller of it and the system free memory (a job under an 8 GB memory cap no longer plans for the whole machine); the cgroup's inactive file pages count as room, as MemAvailable counts them.
- CPU: float64 programs run their contractions (matmul, linear, attention scores) and their 1x1, 3x3, 5x5 and 7x7 convolutions on the shared register tiles with eight float64 lanes (multiply, then a separate add, each sum in the loop nest order), where they ran the plain numba loops before. Same bits as before (no fused multiply add); the CPU kernel cache key changes with the cpu_shared.py digest.
- First call memory: float64 check copies widen on the host, compile warm ups use one element stand ins, a streamed check that runs out of device memory retries at a quarter block size and then hands the kernel to the host check; tests/test_memory_rows.py measures steady and first call GPU peaks of six rows against eager. Values and bits unchanged.
- Memory: when the GPU has no room for a folded tile's bitwise check, the default tile runs and nothing is recorded, so a capped first call no longer fails (inference and AdamW telemetry rows).

### Fixed

- Eager `ops.topk` (outside a compiled function) now gives the native tie order, the first k of a
  stable sort (SEM-TOPK-6, BUG-IDX-2 closed); it called torch.topk, whose order among equal values
  changed with the torch build and thread count.
- A dropped compiled program stayed in memory: the compile cache's program hash memo held a strong
  reference to each Program (until 65 piled up), and the compiled export executor kept every loaded
  artifact's program in a module dict. Each reload of a model kept a copy of its weights (about 10 MB per
  reload of a 1.3M parameter model). Both now let the program go; a runner still compiles once.
- CPU kernel bits depended on the machine: the generated CPU kernels called the platform's C library
  for exp, expm1, log, tanh, erf, sin and cos (the Windows C library's erf(-5.855) is -1.0 where
  glibc's is -0.9999999999999999, and glibc versions differ among themselves), so the CPU goldens
  changed between Linux and Windows and between Linux machines. These are now Truestar's own float64
  functions (kernel/cpu_math.py: correctly rounded IEEE operations and exactly derived constants;
  exp 0.51 ulp, expm1, log, sin and cos 1 ulp, tanh and erf 2 ulp against mpmath), the same bits on
  every x86_64 and arm64 system, recorded in new goldens checked on Linux and Windows. The vector exp
  of the flat CPU loops now gives these bits and runs on every 64 bit x86 and arm machine, not only
  Linux with glibc. The CPU goldens `elementwise/unary_random`, `elementwise/chain` and
  `general/tanh_sum` moved once; GPU kernels are unchanged. The log constants the importer and the
  optimizer schedules fold (ln 2, ln 10, ln pi, ln of a decay base) now come from exact decimal
  arithmetic too.

- Training steps whose linear weight gradient has a left factor stored [K, M] with more than 256 rows
  (dW = dY^T X on the Lumen library slot) summed in another order from the second call on: the first
  call copied the factor to row order, later bound launches read it in place. Every call now makes the
  same copy, so calls give the same bits from the first call on (tests: a transposed activation keeps
  row order bits on every call, K 512 and 1024). Digests stored from the second or later call of such a
  step move once, to the first call's bits.
- CPU kernels: `contract32` (the float32 store from the register tiles) refuses an output that is not
  float32; a float16 or bfloat16 output would have run past its buffer.
- CPU kernels: a kernel body without a parallel loop of its own compiles serial, with no numba warning.
- A folded tile's bitwise check that does not fit in GPU memory beside the program runs a slice of the
  batch at a time instead of skipping the check.
- Benchmarks: peak memory (A2) joins the bench gate, with raw peak rounds per side, the best PyTorch
  baseline per row kind and TS420 refusals scored as losses (docs/BENCHMARKING.md, Memory); the MoE
  bench runs 5 rounds by default, so a default run can be QUOTABLE; float32 attention rows whose flex
  baseline cannot compile record it as not available, not as an error; inference launch rows time eager
  with CUDA graphs and torch.compile max-autotune; the cold compile bench waits for its own child
  processes' GPU load to drain.
- Attention backward (head dim 128, bfloat16 and float16, causal): causally masked pairs add exact
  zeros, so a NaN or infinity in K or V at a masked position no longer reaches the gradients
  (tests/test_attention_grad.py test_d128_causal_masked_positions_do_not_leak_nan).
- Kernel cache: a new program whose key matches an existing file gets a file of its own instead of
  replacing the existing one, so a load can no longer run another program's kernel.
- Dtypes: complex and uint16, uint32 and uint64 tensors were computed wrongly without a warning in
  native functions and the importer; they are now refused with TS2190, an unknown dtype name with
  TS2191 and a non float `quantize_weight` input with TS2192 (docs/DTYPES.md).
- H100 (sm_90): every float8 `tl.dot` passes `max_num_imprecise_acc=0`. Triton defaults it to 2^30 on
  sm_90 only, so the FP8 matmuls summed their whole K loop in the reduced precision float8 accumulator
  and failed their check (3x to 6x the bound); they now accumulate in float32. The PTX for sm_80, sm_89
  and sm_120 is unchanged.

### Also in 0.3.0, merged after the release candidate

- Data parallel training with integer gradient sums: `ExactDataParallel` encodes each gradient onto an
  int64 grid every rank shares, so the summed gradient does not depend on the world size, buckets or
  collective order (docs/DISTRIBUTED.md, which also states what has run on GPUs).
- Divergence debugger: `truestar splice` finds the layer whose own computation diverges between two
  recordings, writes a one op repro script, and NaN and Inf provenance names the op (forward or
  backward) that made a non finite value (docs/DEBUGGER.md).
- Scatter add follows one documented order rule on every backend (docs/SCATTER.md).
- Docs: a tested first ten minutes walkthrough (docs/FIRST_TEN_MINUTES.md), the model families with a
  passing test (docs/MODEL_ZOO.md), a task index (docs/TASKS.md), a generated CLI reference
  (docs/CLI.md), more API reference pages (docs/api/), a dtype matrix (docs/DTYPES.md), an export target
  matrix (docs/EXPORT_TARGETS.md) and per op semantics (docs/SEMANTICS.md).
- Errors: most remaining uncoded refusals in the user facing packages now carry a TS code and a fix.
- Transformers 5.25: the cache keyword change is handled; new model families import (docs/MODEL_ZOO.md).
- arm64 CPU and Apple GPUs: one NaN rule for CPU kernels on x86 and arm64, a float to integer cast with
  the same values on every platform, and Metal fixes for subnormal inputs of log, sqrt and rsqrt.

### Faster, same bits

- Convolution backward on the native kernels: each call is planned once per signature and launches the
  cached Triton binaries directly; layout copies are one launch and one workspace; per tap weight
  gradients read operands through their strides with per layer tiles; tables tuned on an L40S.
- Routed mixture of experts: the CUDA plan is a stable sort and one Triton launch instead of about twenty
  torch ops; strict float32 experts take contiguous weight copies from 512 rows per expert and smaller
  programs on small grids; the TS1180 check reads a pinned flag, so the host no longer waits for the
  expert kernels before queuing the backward.
- Lumen float32 GEMM: schedules for Ada GPUs (fragment pipeline, big square and raster schedules), the
  strict autotune times on the GPU and adds small M and deep K blocks, and the prebuild validates and
  assembles schedules in worker processes (`TRUESTAR_LUMEN_PREBUILD`, procs by default; up to 8 workers
  per process, no CUDA context in them) started off the calling thread, which shortens the cold first
  call.
- Attention backward: head dim 128 tiles sized for a 3 stage pipeline and a cached shared memory lookup.
- CUDA graphs: output slots in a pool of their own when outputs are most of the working set (no output
  copy per call); a graphed training step reads a batch the caller passes in the same memory without a
  copy; replays parse the verify mode once and check and key their inputs in one pass.
- Looped tile kernels run their sums, maxima and minima in one chunk loop; column reductions run 4 rows
  per program; batch norm backward reads its gradient once.
- CPU executor: register tiles for the backward matmuls of a linear layer (packed float64 column panels,
  operands widened once), float32 weight gradients stored straight from the tiles, and convolutions
  with 8 output channels in the vector lanes and pixel pair tiles without bound checks inside the input.
- Fused linear plus cross entropy and the fused weight gradient and optimizer kernels choose their own
  tiles.

### One time bit changes

- CPU kernels with a NaN operand: x86 and arm64 now follow one NaN rule, so a NaN result can carry the
  input NaN's payload where it was the default NaN before (two conformance goldens moved, NaN payloads
  only; every other bit equal). A float to integer cast of an out of range value, an infinity or a NaN
  gives the same integer on every platform (docs/SEMANTICS.md, SEM-CAST-2).

- Mixed precision (bfloat16 and float16 autocast) steps with convolutions: their convolution gradients
  now run Truestar's native implicit GEMM kernels (compiler/conv_bwd.py: 16 bit operands, float32
  accumulation, one rounding) instead of the kernel rule path, a different kernel with a different
  summation order. The bits of every 16 bit autocast step with convolutions change once against earlier
  builds on the same GPU, and in the default (non portable) mode these gradients are no longer equal
  across GPU models, which the old path gave by accident; use portable tensor cores or the same bits
  mode for that. TF32 stays off in a mixed program, and operands stored in two dtypes keep the kernel
  rule (docs/SWITCHES.md, docs/TRAINING.md).
- Float32 attention with TRUESTAR_ATTENTION_F32=ieee: the torch free runtime and NVIDIA ahead of time builds (kernel/nvaot.py) now plan the NVIDIA tile, as the torch path does; before, both took the AMD tile on NVIDIA, so their bits differed from the torch path. The bits of AOT float32 ieee attention builds change once.
- Block FP8 (`fp8_e4m3:b128`): each 128 wide K step is added as acc = fma(dot * sa, sb, acc), a multiply and one fused multiply add instead of two multiplies and an add; one time bit change of block FP8 outputs (two roundings per step instead of three; the two scales are never multiplied on their own, so tiny scales keep their precision).
- Policy invariant executor (`CompiledExecutor(policy_invariant=True)`): every row reduction sum (norms, a softmax written out by an imported model) is now order free, so its bits no longer follow the row length or block width; imported Qwen3.5 and Qwen3 Next sampler logits are bitwise the trainer's after short prompts too (was 9 of 16 tokens for an attention only Qwen3.5 after a prompt of 7). Policy invariant outputs may move once against earlier 0.3 builds.
- Policy invariant attention (`CompiledExecutor(policy_invariant=True)`, `truestar.onpolicy`): each key block's softmax weights are now added by the order free fixed point sum (as in round once mode), so the row sum no longer follows the layout Triton picks for a kernel; trainer and sampler logits are bitwise equal for sliding windows too (window 5, bf16, 1 of 472 sampler tokens differed). The bits of policy invariant attention outputs may move once against earlier 0.3 builds.
- Convolution weight gradients (native CUDA kernels, compiler/conv_bwd.py): the split of the sum over (image, pixel) is now chunks of m whole images with m from one image's shapes and the dtype (sample split), instead of S <= 64 equal chunks that cut through images. The number of chunks grows with the batch, so a large batch runs wide, and a float32 weight gradient is bitwise the left to right sum of the gradients of its groups of m images (docs/INVARIANCE.md). Partials above 64 MiB run in passes of a running sum with the same adds. BIT CHANGE, one time: a float32, TF32 or 16 bit weight gradient changes bits exactly when its (chunk count, chunk length) for that batch differs from the old wgrad_plan's, which is most layers not in WG_FIXED_CHUNK (resnet18 at batch 32: l1, l2, l3 3x3 and the stem); it keeps its bits where the two agree, i.e. every WG_FIXED_CHUNK layer and any layer that runs one chunk both before and after (resnet18 l4 3x3 layers at batch 32). The input gradient keeps its bits; TRUESTAR_NATIVE_CONV_GRAD=0 (kernel rules) is unchanged. Program and cache hashes change with the source.
- Dynamic image sizes: conv and max pool over a symbolic height and width are Truestar kernels, bitwise the static compile (they were library ops, and the bitwise promise did not hold for them); pooling to one cell and a mean over the last two dims import as one mean (bits of imported classifier heads change once); LSTM, GRU and RNN over a symbolic sequence length import as one loop; TS1760 refuses a fallback step under bitwise_static, and TS1423 names a library step.
- Bits change once, symbolic shapes: a mean or sum over a symbolic dim now has the bits of the program compiled with that dim fixed. The mean divides its sum once by the exact element count (it divided by each size in turn), a reduction over a symbolic outer dim and static inner dims is one merged axis when the product stays within 16384 terms over the whole declared range (as a static compile merges it), and on CUDA a reduction over at most 8 terms of a symbolic size adds them first to last, as the static kernel does. `compile_dynamic(bitwise_static=True)` refuses a range across the merge cap with TS1429.
- CPU executor: float32 contraction bits change once. Every product of two float32 values is now taken exactly in float64 (operands widened, one rounding in the float64 add), so results are closer to float64 (max error over sum |a b| 2.3e-16, was 8.2e-9); the summation order is the same as before, and runs stay bitwise deterministic across threads and batch sizes. Kernel cache keys carry `cpu_product=v1`.
- Dynamic image sizes, part 2: grouped and depthwise convs are proven bitwise the static compile over a symbolic size; avg_pool2d (each cell's divisor computed in the kernel, static bits unchanged), adaptive average pooling to more than one cell and ceil mode pooling (where torch never drops a last window) are Truestar kernels over a symbolic size; a mean over two or more dims that are not the last two imports as one mean over their product; LSTM with `proj_size` imports at a fixed and a symbolic length. Bits change once on the static path for adaptive pooling to more than one cell and for those means (float64 checked).
- Bits change once (CODEGEN 22): every default mode float32 kernel that computes exp forms x log2(e) with log2(e) in two float32 parts and fma (rounded to nearest, unbiased) before exp2 (_ts_exp), instead of tl.exp's product with log2(e) rounded to float32 (0.22 |x| u low), so its bits move once; deterministic, float64 first call check passes, and exp over a wide band (near x = 44 too) is no longer refused by the lean check.
- Bits change once, imported linear algebra: eigvalsh, svdvals and the other Jacobi based ops import as native IR loops with no 64 row cap; the Jacobi runs small angle rotations until each matrix converges (a per matrix stop test, a derived sweep cap, TS505 when one does not converge) and orders the result with an odd even min/max network, so their float32 bits move once (float64 first call check passes; a batch gives each matrix's bits alone). An antialiased resize of a value just cast from float64 resizes the float64 value and casts after.

### Removed

- rl_mode removed: Truestar does not run inside PyTorch; use CompiledExecutor(policy_invariant=True) (`truestar.onpolicy`, docs/ONPOLICY.md). `truestar.rlkernels.rl_mode`, `KernelTrace`, `RLModeError`, the RL kernels, `truestar rlpair --kernels rl` and `scripts/bench_rlkernels.py` are gone; `rlpair` stays as the outside check.

## 0.2.1

- Attention: float32 attention forward defaults (head dim up to 64, prefill), new fixed tiles for deterministic mode (tuning off), forward rises from 0.62x to about 0.90x of deterministic SDPA for full masks and from 0.46x to 0.65x to 0.81x for causal; default tuned mode is unchanged; AMD keeps its tile.
- Models: DeepSeek V3.2 and GLM 5.2 import (DSA indexer, ties adjudicated per sequence).
- Compatibility: rows confirmed on the 0.2.0 wheel.

## 0.2.0

- Model coverage: 58 of the 80 most downloaded Hugging Face architectures import and match float64 (93.1% of downloads, was 42 and 80.0%). New: Qwen 3.5 MoE (Gated DeltaNet), image placeholder count checks (`torch._check` of an `.item()`), MLA head widths and multimodal rotary splits; `aten.broadcast_to` lowers as expand; ops whose output size is a count of their input (`nonzero`, `masked_select`) import as a chain of compiled programs.
- Quantization: NF4 and compressed tensors int4 weights with their own kernel and a derived bar; quantized routed and shared MoE experts; FP8 training GEMMs (`quant.fp8train`) with fused quantizers, all three GEMMs checked against float64 on the first step of each shape.
- Same bits across vendors: `compile_program(same_bits=True)` gives whole programs the same bits on NVIDIA and AMD (an MLP and a 2 layer transformer in float32, float16 and bfloat16 matched bit for bit on an RTX 5060 and a Radeon 780M, 0 fallbacks); portable tensor cores now run on AMD integer matrix instructions; round once attention.
- Training step: the AdamW and SGD momentum update fused into the weight gradient GEMM epilogue (gated on fpstrict); every contraction takes a K walk fixed by K and the weight, so rows are batch invariant in the default mode; a small row count rule for strict float32 contractions.
- CPU executor: register tiled contractions and convolutions, same bits; shared kernels compiled once and disk cached.
- Distributed: `truestar launch` with restart and elastic rejoin; replicas meet after their first call checks and carry one verdict (`ReplicaRefused`); pipeline stages over NCCL equal the one GPU accumulated step bit for bit.
- Data: on a Ryzen CPU the loader matches or beats `torch.utils.data.DataLoader` in 11 of 12 cells (median 1.62x samples per second).
- Docs: every public name that takes arguments has an Args section; tested tutorials for first steps, loading data, training options, debugging a step, Hugging Face checkpoints and quantized checkpoints.
- Fixed: a near tie route, pool winner or argmax decision is replayed and adjudicated again in every program that holds a quantized linear; compiled `select_scatter` and `slice_scatter` keep a bool mask bool, so an invalid input raises TS505 instead of a TypeError.
- Verification: CPU kernel references in torch (resnet18 b2 CPU 17.6 to 0.7 s); convolution references in one block (resnet18 b32 kernel checks 3.65 to 0.91 s); region derived bounds work on CUDA (they crashed on a device mismatch and refused correct fused weight gradient + AdamW kernels); verifier crashes are reported as TS1655.
- CPU executor: shared contraction kernels and tiled loops, 8 to 19x faster than before (resnet18 b1 145 -> 11 ms on a 16 core Linux server), same bits; NaN results canonical; TRUESTAR_CPU_TILE=0 restores the old kernels.
- Native export: `export(native_fn, args, "m.tsx", weights=["p"])` writes a `.tsx` from the native function's own IR with no torch.export, checked bit for bit against the native program, in float64 against its source run eagerly (the example and a second size per symbol), and optionally bit for bit under a compiled executor with its first call verified; `truestar export --weights/--size` (docs/EXPORT.md, Native models).
- Data and checkpoints: `step.save_async`, `step.save_replica_async` and `fit(async_checkpoint=True)` write checkpoints on a writer thread (state copied first, same bytes as the synchronous save); `truestar.interop.save_sharded` writes Hugging Face style sharded safetensors with an index that `load_weights` and the `safetensors` package read (docs/DATA.md).
- Export: `dynamic_dims` reaches into nested arguments by path (`extras.mask`, `pair.0`) and takes ranges (`("T", 2, 512)`, `--dynamic x:1=T[2..512]`); artifacts carry a device probe (file format version 2, version 1 files still read) and `load(path, executor=..., verify_device=True)` or `truestar run --verify-device` checks the loading device against it; a reader test loads committed version 1 and 2 files (docs/EXPORT.md).
- compat-matrix.yml: dependency version matrix (Python 3.10 to 3.13 crossed with torch, numpy, transformers, numba, onnx and mcp, 24 CPU jobs) and docs/COMPATIBILITY.md.
- Fixed: first call float64 check reads the saturated float64 mask constant like the kernel (11 Hugging Face models failed their first CUDA call); float32 kernels keep constants below the float32 normal range as float32; TS1597 no longer fires with torch loaded; debug_print has forward, batching and finite difference rules; dynamic shape config reuse keeps the default K walk (bits independent of SM count).
- truestar kernel: strict float32 policy (TF32 is TS1301, divergent; cuDNN TF32 off during the check), bounded exceedance (1 per million, 1.5x cap, tile edges strict, every excused element named), task degeneracy check (TS1302); held out METR false pass 3/42 to 0/42, KernelBench 7/109 to 4/105.
### Added

* Lumen, Truestar's own kernel language: an E0 core and an E1 backend that emits PTX for tile
  kernels, with a benchmark gate and a strided lane fallback (docs/LUMEN.md).
* Lumen decode attention, opt in (`TRUESTAR_LUMEN_DECODE=1`): grouped query decode on mma.sync
  with an ordered split KV combine in one launch, bitwise run to run and batch invariant, checked
  on every compile by a translation validator; Triton stays the default (docs/LUMEN.md, section 12).
* Torch free runtime, phases D0 and D1: `import truestar` and the torch free entry points never
  import torch (D0); a tensor runtime with its own Tensor, a ctypes CUDA driver, an arena and pool,
  DLPack exchange and Triton launches without torch (D1, EXPERIMENTAL: see Known issues;
  docs/RUNTIME_NATIVE.md, codes TS1590 to TS1597).
* ONNX import into the Truestar IR (one way): 64 op types, symbolic dims kept, shape arithmetic
  folded (TS1490, TS1491).
* Optimizers and layers: Adafactor with factored slots, param_groups by path; top k accuracy,
  precision, recall, F1 and binary AUROC metrics; Conv2d dilation, Conv3d, 1D and 3D pooling and
  adaptive 2D pooling; forward hooks on truestar.nn layers (`nn.hook`, `nn.capture`);
  `ops.debug_print` from compiled code; `ops.checkpoint`, gradient checkpointing of straight line
  code whose backward recomputes the region (gradients bitwise equal in float64).
* Transformer training step: gradient norm and non finite check in two kernels per matrix,
  attention backward dq from stored score gradients, embedding gradient as a row scatter
  (docs/TRAINING.md).
* Compiled mixed precision: measured on four models in both 16 bit dtypes, 16 bit values
  recomputed by their readers instead of stored (docs/TRAINING.md).
* Dynamic shapes in float16 and bfloat16: deterministic attention spells out its fused multiply
  adds (docs/DYNAMIC_SHAPES.md).
* `derive` refuses a nondeterministic reference with `NondeterministicReferenceError` (audit H2).
* Fair benchmark harness (scripts/fairbench): torch, JAX and TensorFlow XLA runners, one process
  per row on an idle GPU. Originality and naming audit scripts.
* truestar.models: more mixture of experts families, yarn and longrope rotary scaling, padding
  masks, Gemma 3 text from multimodal folders.
* truestar serve: fused paged attention that reads only each row's slots, pools updated in place,
  one CUDA graph per row count (TS1510). LoRA training steps replay from a CUDA graph; int4 weights
  decode by exact arithmetic.
* Linear attention: Triton kernels for per key channel decay (GLA, Kimi Delta Attention); CPU
  batched chunk products that keep the loop's bits.
* `truestar kernel`: exact arithmetic equivalence of two kernels over a finite field (TS1570 to
  TS1572).
* Data loaders: shared memory batch transfer for process workers.
* Fused cross entropy forward: one kernel per row, no materialized log_softmax.
* Verification cost: the float64 reference frees dead values, the error model memo is capped, and
  an Ozaki scheme II float64 matmul runs on int8 GEMMs (docs/VERIFY_COST.md). Derived tolerances
  use a two tier running bound for norms and sums; Lean proof T5 (running error bound of a
  sequential sum).

### Changed

* Every Triton launch pins `enable_fp_fusion=False`, so the bits no longer depend on which
  multiplies the compiler fuses for a given block size. float32 sqrt and div use correctly rounded
  `sqrt_rn` and `div_rn`.
* Cold compile: every kernel's Triton compile is prefetched in one pool, with one search per conv
  shape (measured only on a busy GPU so far, docs/COMPILER.md; no number is claimed here until an
  idle rerun). The fusion pass keeps each kernel verdict per root, so fusing the mixed precision
  ResNet-18 training step takes 21 s instead of 78 s.
* The w8 quantized kernel uses one K block for every batch size bucket (batch invariance).
* Environment fingerprints record the Triton FP fusion setting.
* CI: every Action pinned by SHA, inputs passed through env, write permissions scoped to deploy
  jobs, Dependabot for Actions, a TestPyPI workflow (manual), a ruff config.

### Fixed

* `derive(memo=False)` and `TRUESTAR_VERIFY_MEMO_MB=0` no longer falsely fail a correct sum after
  an upstream op (held out KB level 2 task 65); the clean pass sigmas of sums and norms are always
  kept.
* The divergent cutoff is never below the threshold, so correct bfloat16 and float8 results are
  not DIVERGENT. The 0.1 cap is hard for thresholds up to 0.05; new warnings TS016 and TS189
  appear when a noise floor alone admits an error over the cap.
* The tolerance cache sees closure, default and global state of plain callables (stale
  reference, audit H1).
* The runtime and Lumen codes TS1590 to TS1597 and TS1600 to TS1611 are registered; a test checks
  every TS code named in src.
* A CRT float64 mismatch (TS1435) in the reference einsum now warns and is counted instead of
  being swallowed.
* truestar check: a NaN or Inf where the reference has a number is reported as an infinite error
  (null with `nonfinite_mismatch` in JSON), no longer as a relative error of 0.0e+00.
* truestar check: a dtype conversion (`x.to("cpu", torch.float64)`) is no longer read as a branch
  on the dtype, so a broken copy is compared op by op and named.
* truestar check: a module that only amplifies rounding is reported SUSPECT TS015, no longer
  DIVERGENT TS010 (a conditioning test over 3 seeds; the evidence is in the layer's
  `ill_conditioned` field).
* truestar check: the op drilldown handles sparse tensors (compared by their dense values); an op
  whose comparison still raises is skipped with a note instead of failing the drilldown.
* Torch free runtime: a CPU `Tensor.numpy()` view keeps its buffer alive (it could read a pool
  block reused by another tensor, or memory a DLPack producer or `from_numpy` source had freed);
  a pool block used on a side stream (`record_stream`, launch stream passed to `empty`) is not
  reused before that stream's work is done.
* serve: a failure while sampling or in a listener fails only that request (logged, its stream
  ends); a crashed step ends every stream instead of leaving HTTP streams waiting; a temperature
  as small as 5e-324 samples the top token instead of raising. Non streamed failed requests get
  HTTP 500.
* serve paged attention: positions and table entries are bounds checked (TS1510 on the CPU and in
  the float64 reference; on CUDA an out of range row reads nothing and comes out NaN).
* A CUDA graph recording that fails for any reason restores the `update=` inputs to what the
  verified call wrote; automatic graphs return that call's outputs.
* rng: the Triton kernel failed to compile for randint with `high - low == 1` (an int argument of
  1 became a constant).
* ONNX import: opset < 13 LogSoftmax over a flattened tail is refused (TS1491) like Softmax; it
  was imported with per axis semantics.
* Tolerance cache key includes parameter and buffer state and the training flag; derivation
  clones inputs before each run; DIVERGENT_CAP is a hard ceiling (a 20% bfloat16 error was
  SUSPECT).
* randint with high 0 and the rng span when high is None; Muon's adam_lr_scale probe; serve
  rejects a NaN or infinite temperature and survives a crashed step; a failed graph capture
  restores tensor state; nearest upsample index arithmetic matches ATen; vector_norm p=2 near zero;
  folded contractions kept off the few SM path; tensor core exact blocks propagate NaN.
* `div_rn` with an integer shape divisor in generated Triton code.
* Mixed precision programs: a float constant declared 32 bits or wider saturates to float32, not
  to the 16 bit working dtype.

### Known issues

* Lumen is opt in (`TRUESTAR_LUMEN=1`) and falls back to Triton (TS1610) on most kernels:
  contraction and attention are not built, and since every Triton launch pins
  `enable_fp_fusion=False` its benchmark gate (docs/LUMEN.md) needs a re measure on 0.2.
* The torch free native runtime (`truestar.runtime` tensors, allocators, DLPack, CUDA driver,
  Triton launcher) is experimental: nothing in the compiler or executor uses it yet and its API
  may change.

## 0.1.1 (2026-11-25)

- `truestar conform serving` now says which package it needs: it requires `safetensors`, available as
  the new `serving` extra (`pip install "truestar[serving]"`). 0.1.0 failed with a bare import error.
- Tests that need optional packages (transformers, safetensors, ai-edge-litert, flatbuffers) skip when
  those are absent, so the suite passes on a plain install.
- README: new header and badges.

## 0.1.0 (2026-11-25)

First public release, on PyPI 2026-11-25. Built 2026-11-23 to 2026-11-24.

### Also in the published 0.1.0 package

These entries sat under "Unreleased" when 0.1.0 was cut (and under 0.1.1 afterwards), but the code
is in the 0.1.0 wheel on PyPI.

* Lean 4 proofs under proofs/ of the exact tensor core window, fixed order determinism and the
  digit split, with a generator for the constants they use and a test that checks the generated
  constants match the code (skipped without lake).
* Training features: Lion, RMSprop and Adagrad as native optimizers for train_step; step,
  multistep, exponential, polynomial, cosine restarts, one cycle and warmup schedules; BCE (logits
  and probabilities), L1, smooth L1, Huber, NLL, KL divergence and cosine similarity losses with
  log1p and softplus; truestar.optim.EMA inside the compiled step; gradient clipping by value and
  by 1 or inf norm; Xavier, Kaiming and truncated normal initializers with per parameter rules;
  truestar.nn summary and parameter counts; truestar.value_and_grad with has_aux.
* Compiled mixed precision training: compile(..., mixed=True) and train_step under autocast keep
  float32 islands for master weights, optimizer state and the loss, judged end to end by bars
  derived for the declared precision (TS1480, near ties TS1481, ill conditioned outputs TS1482), and keyed
  stochastic rounding for bfloat16 weights; L4 measurements in docs/TRAINING.md.
* Multi GPU: the fixed order scatter sum by all to all is the default (rank order fold then all
  gather, ring all reduce bytes, bitwise equal to the gather fold), gradient sync uses persistent
  padded bucket buffers donated to the reduction with a multi tensor write back, the exact tree
  leaf runs as a Triton kernel on CUDA (bitwise equal to the torch leaf, 29x faster at 1024 cubed
  on an A10G), and scripts/dp_scaling.py compares against torch DDP, FSDP2 and tensor parallel at
  1, 2 and 4 GPUs (docs/PARALLEL.md).
* Decode speed: fused MLA latent attention is the default compiled MLA decode (a shape it does not
  take is TS1460), and 4 bit KV caches run inside the compiled decode.
* Training step speed: a fused attention backward op (attention_grad), and CUDA graph replay of
  training steps that index with embeddings, the indices checked on every replay; the profiled 94M
  decoder step in docs/TRAINING.md.
* Convolution training speed: conv training kernels read contiguous GEMM operands (run time
  weights and small images relaid by shared copy kernels, stride 2 input gradients split by output
  parity), the relu gradient uses a scalar zero and a global pool's gradient is an expand instead
  of two matmuls, and the fusion pass undoes split points it no longer needs; resnet18 batch 32
  strict float32 step 41.2 to 24.4 ms on an RTX 5070 Ti with the same bits on every call
  (docs/COMPILER.md); test_remat budgets recalibrated.
* Matmul and decode speed with the same bits: constant float32 linear weights are prepacked as [K,
  N] at compile time, strict float32 tiles on 48 to 69 SM GPUs, a 16 row unsplit decode tile,
  deterministic K chunks of 512 fixed by K alone for K above 1024 (kernel CODEGEN_VERSION 7, so
  cached kernels rebuild), grouped query heads in one tile for quantized decode, shape only chunks
  that split short contexts; tests/data/contraction_defaults_70sm.json regenerated.
* opbounds.bound_softmax soundness fix: both exp errors count at 2 u per ulp and the sum at gamma
  over n - 1 roundings. A bound cross check against FPTaylor (pointwise first order worst case on
  a small kernel corpus, optimizer lower bounds that separate a definite BELOW from its gap) with
  a cached fixture, so CI checks it without FPTaylor installed; results in docs/TOLERANCE.md.
* truestar kernel held out evaluation (docs/KERNEL_CHECK.md): false pass and false fail rates on
  KernelBench and METR kernels with the protocol written before any run; NaN handling (TS202, now
  a warning when every finite element is right) and nondeterminism are their own verdicts, the
  lean verdict is on by default (TS1300) with reduced precision the source asks for named apart
  (TS1301); the derived tolerance uses a running error bound as the sound tier and the
  probabilistic bound only where its assumption holds; a wrong integer output is reported, and out
  of memory in a check raises instead of skipping a variant.
* Training step verification: the first call's end to end check judges training steps by the error
  bound derived from the program (compile(..., end_to_end='auto'|'bar'|'derived')), graphed in
  place training steps included; a training verification benchmark with fair configs and a Llama
  step.
* Packaging and compiler fixes: sympy is a declared dependency, truestar mcp serves both the mcp
  1.x and 2.x SDK server APIs (the <2 pin is gone), the stray file 0 is removed; float64 islands
  start only where the model declares float64 (train step lr and step inputs stay float32);
  constant tables are stored in their declared dtype, so float32 programs holding one export.
* torch 2.15 graphs import: torch.clamp's gradient at its bounds follows the installed torch
  (measured from its autograd), aten._assert_async checked at import (TS860 when it depends on an
  input); pyproject declares the tested range torch>=2.8,<2.16 (2.8 is the compat matrix floor; 2.11 and 2.15 have full suite passes).
* Real Apple M2 results (docs/METAL.md section 5): Metal contraction and attention kernels, order
  free sums, round once math, linear attention and orderprobe on Metal; no combined float64 copy
  off a device (MPS gave silent zeros); truestar conform coreml judges placement and numerics of
  saved Core ML runs (TS1160 to TS1168, P61, docs/COREML.md).
* Portable tensor cores: compile(..., portable_tensor_cores=True) gives float16, bfloat16 and TF32
  dot products the same bits on Ampere, Ada, Hopper and Blackwell (A10G, L4 and H100 measured
  equal), 2.1x to 3.4x faster than float32 without tensor cores (TS1330 to TS1333,
  docs/PORTABLE_TC.md).
* truestar export --to onnx, litert, coreml and executorch: the written file is run and verified
  in its own runtime, Core ML included on macOS (TS1410 to TS1419, docs/EXPORT.md).
* truestar serve: an OpenAI compatible LLM server whose answers do not change with batching, the
  prefix cache or chunked prefill, with truestar serve --check (TS1400 to TS1409, docs/SERVE.md).
* LoRA and QLoRA fine tuning (truestar.lora, docs/LORA.md): adapters on a Llama decoder, adapter
  files, merges and quantized base weights checked by code (TS1370 to TS1377).
* truestar.data: deterministic, resumable loaders (array, folder and file sources, sharding,
  workers) and checkpoint format v2 with an exact resume of the loader position and RNG (TS1380 to
  TS1389, docs/DATA.md).
* Native from_pretrained: truestar.models loads local Hugging Face decoder checkpoints into
  Truestar modules without transformers (TS1390 to TS1397, docs/MODELS.md).
* Dynamic shapes: one compile per declared dim range, checks per bucket, optional proof of bitwise
  equality with the static compile (TS1420 to TS1427, docs/DYNAMIC_SHAPES.md).
* Persistent verified compile cache: a warm new process reuses the verified program record and is
  accepted only on the recorded kernel binaries and output bits (TS1350 to TS1354,
  docs/COMPILER.md).
* Mixture of experts: Mixtral, Qwen3 MoE, OLMoE and DeepSeek V3 import, compile and train
  (`truestar.moe`, docs/MOE.md); near tie router report (TS1180 to TS1184).
* Multi head latent attention (`truestar.mla`, docs/MLA.md): DeepSeek V3 imports (torch.empty as
  NaN), latent KV cache prefill and decode with an absorbed decode proven in float64, TS1200 to
  TS1203.
* `truestar conform llamacpp` judges an official llama.cpp build against float64 per format and
  setting (TS1310 to TS1319).
* `truestar conform vllm` and `sglang`: GPU serving engines against float64 and against themselves
  (TS1320 to TS1329).
* Ordinary compiled CUDA calls replay from a verified CUDA graph from the second call at a
  signature (opt out with `graphs="off"` or `TRUESTAR_GRAPHS=off`).
* Speculative decoding bitwise equal to greedy decoding (`truestar.specdec`, TS705, TS706).
* Float64 islands for rotary angles in float32 programs (`Cfg(rope_f64=True)`).
* `sim:hexagon`, fitted to real Snapdragon NPU outputs (TS1140, TS1141).
* Mamba 2 SSD and Gated DeltaNet families lowered at import onto `linear_attention` (TS1150).
* Text, retrieval, speech and vision language coverage; image generation, detection and
  segmentation coverage; torchvision detectors refused by name (TS1260).
* Tree tensor parallel for any tp = W * 2^a; unequal data parallel batches and uneven reduce
  scatters refused (TS1210, TS1211).
* `scripts/audit_codes.py`: audit table of every TS code (raised, documented, tested, message grade).
* Clearer refusals: TS020 (model file functions), TS021 (fingerprint compare, conform get_kwargs),
  TS1022 (rotation steps), TS680 (ranks mode), TS821 (process group backend), TS1080
  (order_free_sum_cuda on a non CUDA tensor).
* Docs: Switching to Truestar (docs/SWITCHING.md) and a cookbook of ten CPU recipes (docs/cookbook/,
  examples/cookbook/), each run by tests/test_cookbook.py.
* Fixed: `memory_plan()` on programs with a gather (cross entropy) raised AttributeError.
* Fixed: spurious NumPy RuntimeWarning from the kernel check when both sides hold the same infinity.
* Fixed: FutureWarning from `TreeSpec.children_specs` on every export with torch 2.11.
* `pip install "truestar[mcp]"` now installs mcp 1.x; with mcp 2.x present `truestar mcp` serves the
  builtin transport instead of crashing at start.
* Coverage refresh to transformers 5.24: 28 current families (Gemma 2, 3, 3n, 4, Qwen3, Phi-4 mini,
  SmolLM3, OLMo 2 and 3, Granite, Cohere 2, GLM 4 and others, plus current vision encoders) import,
  compile and train equal to torch; the ops they need (`diff`, `floor`, `bucketize`, `std`, string
  conv padding and more); mixture of experts, chunked linear attention and chunked SSM models are
  refused by name with TS940, TS941 and TS942 (docs/MODEL_COVERAGE.md).
* `truestar.linattn.linear_attention`: chunked linear attention and state space kernels (Mamba 2
  SSD, Gated DeltaNet, lightning attention; Kimi Delta Attention and gated linear attention in the
  chunked PyTorch form), checked against a float64 sequential recurrence, deterministic across SM
  counts, with `chunk_invariance` and `chain_error` reports; codes TS1060 to TS1063; `truestar codes`
  sorts four digit codes by number (docs/LINEAR_ATTENTION.md).
* `truestar.assert_close(fn, inputs, out)` and `truestar.close_report`: test assertions with a
  tolerance derived per element from float64, a correctly rounded run and an error model of the
  dtype and device policy; no rtol or atol. pytest fixtures in `truestar.pytest_plugin`
  (docs/TOLERANCE.md).
* `truestar kernel ref.py cand.py` and the MCP tool `verify_kernel`: a kernel against its reference
  over shape, value, stride, dtype and repeat variants; codes TS200 to TS206 (docs/KERNEL_CHECK.md).
* `@truestar.verified_autotune`: Triton autotuning that checks every config against float64 and
  removes wrong ones (TS207).
* `truestar check --backward`: a parent whose float16 gradients are off only through ReLU masks
  flipping at near ties is SUSPECT with code TS185 and next action `accept_near_tie`, instead of a
  false TS180.

### Commands

* `truestar check model.py`: runs a PyTorch model on every backend on the machine (CPU, CUDA, ROCm,
  MPS, XPU), compares each with a float64 CPU reference, replays every module alone with reference
  inputs, names the first divergent module and ATen op, and writes a repro that needs only PyTorch.
* `truestar check --backward`: the same per module replay for gradients, plus gradient norm drift
  over training steps.
* `truestar record` and `truestar diff --replay`: store every module call with an environment
  fingerprint, replay it after an upgrade and classify each change as divergence, precision change
  (for example TF32) or noise.
* `truestar invariance`: does a row's result depend on the rest of its batch, with the op and flag
  involved.
* `truestar port`: does a second implementation compute the same model, with a weight inferred
  module map.
* `truestar export` and `truestar run`: `.tsx` artifacts written only when they match PyTorch at two
  batch sizes; `truestar run --executor` picks the reference interpreter or the compiled executor.
* `truestar fix`: verified remedies for a blamed op, and `--int8` precision plans in simulation.
* `truestar rlpair`: RL trainer versus sampler logprob mismatch, blamed to a module and op.
* `truestar backends`, `truestar codes`, `truestar mcp` (an MCP server with a tool per command).

### For AI agents

* `--format agent`: one versioned JSON document (`schema_version` 1) with stable `TS` codes, the
  blamed file and line, and `next_actions` with shell commands. Codes are listed in
  docs/AGENT_INTERFACE.md and by `truestar codes`.

### Libraries

* `@truestar.function`: typed shapes, loops and branches compiled from Python source.
* `truestar.torch_op`: native functions registered as PyTorch custom ops with no C++ toolchain.
* A shape typed IR with a `torch.export` importer, a float64 reference interpreter and reverse mode
  autodiff; a training stack on that IR.
* A loop level kernel IR with fusion, Triton (GPU) and numba (CPU) code generation, launch config
  autotuning and per kernel verification against float64 (on the kernel's own GPU for large kernels).
* `truestar.compiler`: the tensor IR lowered onto those kernels, with a compile report that lists
  every fallback and library kernel.
* `truestar.runtime`: CUDA graph capture with bitwise replay checks. `truestar.diag`: the layer
  behind a CUDA OOM and the rank behind a distributed hang.

### Added in the release candidate polish

* Code TS022 (`optional_dependency_missing`): the CPU kernel paths name the `cpu-kernels` extra
  when numba is missing instead of failing with a raw `ModuleNotFoundError` from a generated file.
  Custom ops keep their documented fallback to the reference interpreter, with TS022 in the
  warning.
* numpy is a declared dependency (the kernel layer imports it; a clean install with only torch
  failed to import `truestar.compiler`).
* Package metadata for an index release (classifiers, project URLs, readme content type, version
  read from `truestar.__version__`), a docs site config (`mkdocs.yml`, `.readthedocs.yaml`, a
  manual Pages workflow). Nothing was published.

### Known limits

* Not on PyPI. Requires Python 3.10 or newer (3.10 and 3.12 run in CI) and PyTorch 2.1 or newer.
* Tested on Windows with CPU and an RTX 5070 Ti, Linux CPU in CI, a Tesla T4, and hosted macOS
  runners for MPS. ROCm, Intel XPU and physical Apple hardware are not tested.
* The checkers replay modules in eval mode; training mode batch norm and dropout are not covered.
* The compiled executor is slower than eager on the MLP and the transformer layer in the benchmark
  (strict float32 contractions against cuBLAS).
* Each doc ends with a Limits section.
