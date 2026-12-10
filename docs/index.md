# Truestar docs

Start with [FIRST_TEN_MINUTES.md](FIRST_TEN_MINUTES.md): install on a CPU, a model and a compiled
function checked against float64, a same bits check, and a bad build traced to the layer it broke,
every block run by `tests/test_first_ten_minutes.py`. Then [GETTING_STARTED.md](GETTING_STARTED.md):
a check that blames a real bug, a verified training step, server call and export
(`examples/quickstart.py`). Its [feature table](GETTING_STARTED.md#features-and-their-examples)
maps each major feature to a runnable example and its doc page.

Environment switches: you need none. [SWITCHES.md](SWITCHES.md) lists every `TRUESTAR_*` variable
Truestar reads, with its default, its owner and what it does to the bits; `truestar switches` shows
the ones set in your shell.

Coming from PyTorch: [PORTING.md](PORTING.md) puts each PyTorch idiom next to its Truestar form,
every block run by the tests; [MIGRATING.md](MIGRATING.md) moves a model you run eagerly or under
`torch.compile` step by step, also run by the tests. Task by task (train, fine tune, serve, distributed, export): the
[tutorials](tutorials/index.md). Every public name: the [API reference](api/index.md), generated from
the docstrings. Every command and flag: the [command line reference](CLI.md), generated from the
parser. Task by task, each with commands that run on a CPU: [TASKS.md](TASKS.md) (how do I ...).
Every error code with its fix: [ERRORS.md](ERRORS.md), or `truestar explain TS861`.
What each public op computes, rounds, ties and refuses, rule by rule with a conformance test per
rule: [SEMANTICS.md](SEMANTICS.md) ([coverage](SEMANTICS_COVERAGE.md)). Which dtypes the reference, the
compiled executor, export, the importer and quantization take or refuse, with the tests per row:
[DTYPES.md](DTYPES.md).
Install time check of this contract: [SELFTEST.md](SELFTEST.md) (`truestar selftest`); the one
command outsider check with the published corpus: [WITNESS.md](WITNESS.md) (`truestar witness`); the outline of a
qualification kit built on both: [QUALIFICATION.md](QUALIFICATION.md).
The libraries under PyTorch and JAX checked against float64: [SENTINEL.md](SENTINEL.md)
(`truestar sentinel`). Why equal hashes are not a correctness check: [AGREEMENT.md](AGREEMENT.md).
What is claimed, on which devices and versions, with the cost beside each result:
[CLAIMS.md](CLAIMS.md).

[SWITCHING.md](SWITCHING.md) writes a training loop and an inference script in
Truestar's own API and brings an existing model in once through the importer. Short recipes, each
a script that runs on a CPU in under a minute: [the cookbook](cookbook/index.md).

## Commands

| doc | command | question it answers |
|---|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | `truestar check` | which module and op make a backend disagree with the float64 reference |
| [GRAD_CHECK.md](GRAD_CHECK.md) | `truestar check --backward` | which module's own backward is wrong, and does the gradient norm drift over steps |
| [RECORD_DIFF.md](RECORD_DIFF.md) | `truestar record`, `truestar diff` | what an upgrade of torch, CUDA, cuDNN, Triton or the driver changed, and whether a precision flag explains it |
| [DEBUGGER.md](DEBUGGER.md) | `truestar splice` | the layer whose own computation diverges between two runs in about log2(L) replays, a one op repro to attach to an issue, and the op that made a NaN or Inf |
| [RECEIPTS.md](RECEIPTS.md) | `truestar receipt`, `--receipt` | a checkable record of a check, certify, bits or export run to attach to a pull request, and the bits unchanged GitHub Action |
| [BISECT.md](BISECT.md) | `truestar firstdiff`, `truestar bits`, `truestar bisect` | the first tensor whose bits differ between two dumps, whether a commit changed a model's bits, and since which commit or environment |
| [MIGRATE_CHECK.md](MIGRATE_CHECK.md) | `truestar migrate-check` | what changes when a model moves between CUDA and ROCm: first changed module, ULP, benign or defect |
| [EVAL_CERT.md](EVAL_CERT.md) | `truestar evalcert` | a benchmark score that does not depend on the backend, batch size or GPU, rechecked bit for bit anywhere |
| [ATTEST.md](ATTEST.md) | `truestar attest` | changepack, evalcert and training challenge evidence as a signed in-toto statement in a DSSE envelope that stock tools verify, and which recorded training steps to replay for a stated miss probability |
| [VERIFY.md](VERIFY.md) | `truestar verify` | is a foreign kernel (Triton, CUDA, torch.compile output) right, judged by float64 derived bounds next to the fixed tolerance protocols |
| [INVARIANCE.md](INVARIANCE.md) | `truestar invariance` | does a row's result depend on the rest of its batch, and which op and flag are involved |
| [DETERMINISM_COST.md](DETERMINISM_COST.md) | `scripts/bench_determinism.py` | what bitwise and batch invariant results cost in Truestar, PyTorch, torch.compile, vLLM and SGLang, and whether each mode keeps its promise |
| [PORT_CHECK.md](PORT_CHECK.md) | `truestar port` | does a second implementation compute the same model, and where it does not |
| [CONFORM.md](CONFORM.md) | `truestar conform`, `truestar conform replay` | does the deployed .onnx, .tflite, .pte or .tstar file compute the model in its own runtime, where not, converter or runtime, which nodes left the device, and what an upgrade changed |
| [CONFORM_LLAMACPP.md](CONFORM_LLAMACPP.md) | `truestar conform llamacpp` | does the llama.cpp build you run compute the GGUF (or the checkpoint it came from) in every format and setting, engine error apart from quantization, near ties apart from bugs |
| [TPU.md](TPU.md) | `truestar conform tpu` | how a TPU (or any remote device) computes a fixed seeded battery against float64, judged from saved files |
| [PORT_ENGINES.md](PORT_ENGINES.md) | `truestar port ref.py gguf:m.gguf`, `jax:`, `keras:` | does llama.cpp, a JAX/Flax or a Keras port compute the same model; engine, quantization or settings |
| [EXPORT.md](EXPORT.md) | `truestar export`, `truestar run` | the verified `.tstar` artifact, its file format and the runner |
| [EXPORT_TARGETS.md](EXPORT_TARGETS.md) | `truestar export`, `truestar conform`, `truestar port` | every export and deployed format, the tests that run it, their dated result and the codes it refuses with |

## For AI agents

* [../AGENTS.md](../AGENTS.md): how an agent runs Truestar and reads the result.
* [AGENT_INTERFACE.md](AGENT_INTERFACE.md): the versioned JSON schema, every `TS` code, the MCP tools.

## Libraries

These are Python APIs, used from code rather than from the command line.

* [FRONTEND.md](FRONTEND.md): `@truestar.native`, typed Python with loops and branches compiled from source.
* [CUSTOM_OPS.md](CUSTOM_OPS.md): `truestar.torch_op`, native functions registered as PyTorch custom ops with no C++ toolchain.
* [IR.md](IR.md): the shape typed IR, the torch.export importer and the float64 reference interpreter.
* [AUTODIFF.md](AUTODIFF.md): reverse mode autodiff as an IR to IR pass.
* [SCATTER.md](SCATTER.md): the order rule of `scatter_add` (embedding gradients), owner computes gather on the CPU and its order free variant.
* [TRANSFORMS.md](TRANSFORMS.md): batching, forward mode, jacobian, hessian and linearize as IR to IR passes.
* [LLM.md](LLM.md): decoder LLMs in the IR: sampling ops, dense and paged KV cache decoding.
* [MLA.md](MLA.md): `truestar.mla`, DeepSeek V3 multi head latent attention with a latent KV cache, the weight absorbed decode proven in float64, and the token sparse selection refusal (TS1202).
* [MODEL_ZOO.md](MODEL_ZOO.md): every model family with a passing float64 test, by test id, date and environment; the families whose tests need a missing library listed apart.
* [MODEL_COVERAGE.md](MODEL_COVERAGE.md): Hugging Face model families built from configs, through check, import, compile and export (a dated measurement log).
* [TRAINING.md](TRAINING.md): losses, optimizers, mixed precision and data parallel steps as IR programs.
* [TRAIN_NUMERICS.md](TRAIN_NUMERICS.md): Muon with a float64 orthogonality verdict, verified FP8 and NVFP4 training GEMMs, invariant sentinels, attention logit bounds.
* [KERNEL_IR.md](KERNEL_IR.md): the loop level kernel IR, fusion, Triton and numba code generation, per kernel verification.
* [COMPILER.md](COMPILER.md): the compiled executor, lowering the tensor IR onto Truestar kernels, with benchmarks; sentinels, compiled in checks (NaN, Inf, overflow, division by zero, bounds).
* [GEMM_VERIFY.md](GEMM_VERIFY.md): the opt in projection checks of matmuls, linears and convolutions (`TRUESTAR_VERIFY=first+project`): a first call prefilter that defers to float64, later call checks and recompute digests, with the soundness math.
* [PROFILE.md](PROFILE.md): `truestar profile`, GPU time per compiled step mapped to IR ops and source lines.
* [DIAGNOSTICS.md](DIAGNOSTICS.md): `truestar.diag`, naming the layer behind a CUDA OOM and the rank behind a distributed hang.
* [NPU.md](NPU.md): INT8 agreement and per layer blame on phone NPUs through Qualcomm AI Hub (needs an AI Hub account).
* [FIX.md](FIX.md): `truestar fix`, verified remedies for a blamed op or layer, with before and after numbers and cost.
* [RANGE.md](RANGE.md): `truestar range`, where a model overflows or underflows in float16, bfloat16 or float8 before deployment, with a remedy verified by emulation.
* [VERIFIER_BOUNDS.md](VERIFIER_BOUNDS.md): `truestar bounds`, the per op rounding model of a compiled CPU program as JSON a verifier can use, IBP certification with it, slope tests of the bounded tiers, and `truestar range --declare` proofs of no overflow for declared input ranges.
* [PRECISION.md](PRECISION.md): `truestar compile --precision auto`, a precision per layer chosen by measured GPU time under a decision flip budget against float64, verified on held out inputs.
* [RL_PAIR.md](RL_PAIR.md): `truestar rlpair`, trainer versus sampler logprob mismatch in RL, blamed to a module and op.
* [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md): `truestar.linattn`, chunked linear attention and Mamba 2 style SSD kernels checked against a float64 recurrence, with the chunk size invariance proof and the measured chain error.
* [ONPOLICY.md](ONPOLICY.md): `truestar.onpolicy`, the trainer and the sampler on one native model with bitwise equal logprobs, routes, sampling masks, policy versions, delta weight sync and tensor parallel ranks.
* [RL_KERNELS.md](RL_KERNELS.md): the removed in torch RL kernel mode (`rl_mode`, 0.2) and where its uses went.
* [RUNTIME.md](RUNTIME.md): host overhead measurements and CUDA graph capture.
* [QUANT.md](QUANT.md): `truestar.quant`, INT8, INT4, FP8, NVFP4 and MXFP4 matmul kernels with two verdicts: kernel bug against the exact dequantized float64 reference, and format loss from float64 references only.
* [ROTATION.md](ROTATION.md): `truestar.rotate`, Hadamard and learned rotations folded into Llama and Qwen2 weights and proven equal to the model in float64 before quantizing (a wrong placement is named, TS1020); measured with and without rotation on SmolLM2-360M.

## Background

* [DESIGN.md](DESIGN.md): the plan, the evidence behind it and the architecture.
* [QUALITY_BAR.md](QUALITY_BAR.md): the pain ledger, the rules every feature must pass, and the dated status log.
* [FLAKY_TESTS.md](FLAKY_TESTS.md): every flaky or environment dependent test of the 0.4 suites, its root cause and its status, and the rules for tests that follow from them.
* [PAIN_RESEARCH_2.md](PAIN_RESEARCH_2.md): the second round of research into problems people report, with sources.
* [upstream/](upstream/): drafts of upstream bug reports, filed only after confirmation on real hardware.
