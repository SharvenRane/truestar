# Changelog

All notable changes are listed here. Versions follow semantic versioning
(docs/QUALITY_BAR.md, never introduce #9). Numbers come from the dated status log in
[docs/QUALITY_BAR.md](docs/QUALITY_BAR.md).

## 0.2.1 (2026-11-30)

- Attention: float32 attention forward defaults (head dim up to 64, prefill), new fixed tiles for deterministic mode (tuning off), forward rises from 0.62x to about 0.90x of deterministic SDPA for full masks and from 0.46x to 0.65x to 0.81x for causal; default tuned mode is unchanged; AMD keeps its tile.
- Models: DeepSeek V3.2 and GLM 5.2 import (DSA indexer, ties adjudicated per sequence).
- Compatibility: rows confirmed on the 0.2.0 wheel.

## 0.2.0 (2026-11-30)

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
- CPU executor: shared contraction kernels and tiled loops, 8 to 19x faster than before (resnet18 b1 145 -> 11 ms on OVH), same bits; NaN results canonical; TRUESTAR_CPU_TILE=0 restores the old kernels.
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
