"""Docs that run: every Python block and shell command of the READMEs and docs/, and every example, on a CPU.

    PYTHONPATH=src python scripts/check_docs_snippets.py [--only TEXT] [--json out.json]
        [--timeout 120] [--list] [--keep-going]

What it runs, one item at a time, each in a fresh process from a temporary directory (with a copy of
examples/, so relative example paths resolve and nothing lands in the checkout):

* every fenced ```python (or ```py) block of README_DRAFT.md, README.md and docs/*.md. A block that
  stops on a NameError is run again after the blocks before it in the same file, since docs often
  build one block on the last; when that passes the block counts as running.
* every example in examples/: the shell commands its docstring lists (``truestar ...`` and
  ``python ...`` lines, with ``NAME=value`` prefixes as environment), in order, in one directory so
  ``record`` then ``diff`` or ``export`` then ``run`` work. An exit code of 0 or 1 without a Python
  traceback counts as running, since 1 is how a check reports the finding an example demonstrates.
* the code cells of examples/notebooks/*.ipynb, as one script (``%%writefile`` becomes a file write).
* the pages in PAGE_SCRIPTS (docs/PORTING.md, docs/MIGRATING.md and docs/tutorials/): every block of the page, in order,
  as one script, which must exit 0. These pages are tutorials, so a block may not lean on a name the
  reader supplies.
* the shell commands of EVERY page (README_DRAFT.md, README.md, docs/**/*.md; one ``PAGE:shell`` item
  per page that has any; docs/FIRST_TEN_MINUTES.md is run whole by its own test, SHELL_COVERED): every
  ``truestar ...`` and ``python ...`` line of their plain, ``sh``, ``bash``, ``shell`` and ``console``
  blocks (in a transcript block, the ``$ `` lines; a ``truestar NAME:`` line is output), in page order,
  in one directory, after the page's setup code in SHELL_PAGES (the files the page assumes: a model
  file copied from examples/, links to checkout folders, a record an earlier step writes). A line
  exits 0, or the N of an ``# exit N`` comment ending it, or the code SHELL_EXITS gives it (each entry
  agrees with the page's prose), with no traceback. Where the page shows the line's output (the lines
  under a ``$ `` line, or a ``text`` block right after the shell block) every shown line must appear
  in the output, in order; ``...`` stands for lines or parts of a line that vary. Words are read as a
  POSIX shell would (globs expand, a trailing ``|| exit N`` is dropped); ``PYTHONPATH=dir`` on a line
  puts that folder in front of this checkout's src. Lines that need what a CPU box lacks (a GPU or
  other hardware, a file or model the reader brings, a placeholder, the network, a long sweep, a
  server that runs until stopped) are in SKIP with that reason, or in SHELL_NEEDS with the optional
  module they wait for, or the tool (TOOL_NEEDS: a C++ compiler for torch.compile on the CPU, found with
  shutil.which); a page whose every line is skipped is a skip, never a pass.
  ``--keep-going`` reports every bad line of a page, not only the first.

The GPU is hidden with ``CUDA_VISIBLE_DEVICES=-1``, threads are capped, and each item has a timeout.
(An empty ``CUDA_VISIBLE_DEVICES=`` is not enough: with torch 2.11 on Windows the CUDA runtime still
sees the GPU, ``torch.cuda.is_available()`` is True and ``torch.cuda.device_count()`` is 0.)

Most doc blocks are sketches that use the reader's own ``model`` or ``x``. A block that fails is
checked statically (scripts/_docs_resolve.py): every truestar import, attribute and keyword
argument in it must exist. Then the status is ``fragment`` (it stopped on a NameError for a name
the reader supplies) or ``gpu`` (it stopped because CUDA is hidden); if a truestar name does not
resolve, or the error is anything else, the status is ``fail`` with the cause.

Items that cannot run here at all (schematic pseudo code, other hardware, timing runs) are listed in
SKIP with the reason; each entry matches a doc (or example) path and a piece of text from the block
or command, so it survives edits around it. Exit code: 0 when no item fails or times out, else 1.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
EXAMPLES = os.path.join(ROOT, "examples")

# (path relative to ROOT, text that appears in the block or command, category, reason)
SKIP = [
    ("docs/TPU_BACKEND.md", "from truestar.tpu import same_bits as SB", "hardware",
     "needs JAX with 64 bit types (TPU or XLA CPU) and a case's inputs the reader supplies; the runnable form is "
     "scripts/tpu_xvendor_bits.py, tested in tests/test_tpu_ieeeint.py"),
    ("docs/FRONTEND.md", "if h.sum() > 0: h = relu(h)", "schematic",
     "pseudo code of a benchmark case; the runnable version is scripts/frontend_vs_torch_compile.py"),
    ("docs/FRONTEND.md", "h = zeros(B, 32)", "schematic",
     "pseudo code of a benchmark case; the runnable version is scripts/frontend_vs_torch_compile.py"),
    ("docs/FRONTEND.md", "h = h @ w              # bug: [B, 32] @ [64, 32]", "schematic",
     "pseudo code of a benchmark case; the runnable version is scripts/frontend_vs_torch_compile.py"),
    ("docs/RANDOM.md", 'noise = torch.randn(1, 64, 2048, device="cuda")', "contrast",
     "plain PyTorch on CUDA, shown for contrast"),
    ("docs/RANDOM.md", "key = jax.random.key(42)", "contrast", "JAX code, shown for contrast"),
    ("docs/LLM.md", "k_cache: Tensor[L, \"B\", HKV", "schematic",
     "a decode program outline with `...` for its other arguments and layers"),
    ("docs/DIAGNOSTICS.md", 'dist.init_process_group("nccl")', "hardware",
     "a multi rank NCCL launch (torchrun on several GPUs)"),
    ("README_DRAFT.md", "def get_model():      # an nn.Module", "schematic",
     "the three function names of a model file, bodies left out"),
    ("docs/KERNEL_CHECK.md", "@truestar.verified_autotune(configs=[...]", "schematic",
     "a Triton kernel outline with `...` for arguments; needs CUDA and Triton"),
    ("docs/SWITCHING.md", "sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_then_cosine)", "contrast",
     "the PyTorch loop the page ports, with the reader's loader; the Truestar side runs as "
     "examples/switching/train_native.py"),
    ("docs/history/TRAINING_LOG.md", 'comm = join_from_env(device="cuda")', "hardware",
     "joins a multi process job from a launcher's environment; the CPU version runs in docs/tutorials/distributed.md"),
    ("docs/PARALLEL.md", 'comm = join_from_env(device="cuda")', "hardware",
     "joins a multi process job from a launcher's environment on GPUs; the CPU version runs in docs/tutorials/distributed.md"),
    ("docs/TRAINING.md", 'comm = join_from_env(device="cuda")', "hardware",
     "joins a multi process job from a launcher's environment (RANK, WORLD_SIZE, MASTER_ADDR); the CPU "
     "version runs in docs/tutorials/distributed.md"),
    ("README.md", "truestar check examples/check_model.py --backends cpu,cuda", "gpu",
     "a transcript of a run on a CUDA machine; the CPU form runs in docs/GETTING_STARTED.md"),
    ("docs/EXPORT.md", "truestar export rnn_model.py", "schematic",
     "the reader's recurrent model with a scan over xs; the Python form of these dynamic dims is tested in "
     "tests/test_export.py"),
    ("docs/EXPORT.md", "--dynamic extras.mask:1=T", "schematic",
     "the reader's model taking x and a dict with a mask; the Python form is tested in tests/test_export.py"),
    ("docs/EXPORT.md", "--dynamic input:1=T", "schematic",
     "the reader's sequence model whose input argument is named input; the C and ONNX forms of a named dim beyond "
     "the batch are tested in tests/test_export_c.py"),
    ("docs/EXPORT.md", "--executor cuda --verify-device", "gpu", "runs the artifact on a CUDA device"),
    ("docs/EXPORT.md", "--runtime ort:cuda", "gpu", "runs the written file in ONNX Runtime on CUDA"),
    ("docs/RECORD_DIFF.md", "--backend cuda --ops all", "gpu", "records on a CUDA device"),
    ("docs/INVARIANCE.md", "--backends cpu,cuda", "gpu", "asks for the cuda backend"),
    ("docs/GRAD_CHECK.md", "--backends cpu,cuda", "gpu", "asks for the cuda backend"),
    ("docs/PROFILE.md", "truestar profile model.py  ", "gpu", "profiles the program compiled for CUDA"),
    ("docs/PROFILE.md", "--format agent", "gpu", "profiles the program compiled for CUDA"),
    ("docs/PROFILE.md", "--crosscheck", "gpu", "profiles the program compiled for CUDA"),
    ("docs/PROFILE.md", "--tf32", "gpu", "profiles the program compiled for CUDA"),
    ("docs/BISECT.md", "truestar bisect --good", "schematic",
     "walks the reader's git history between two tags with the reader's dump script"),
    ("docs/BISECT.md", "truestar bisect --pythons", "schematic",
     "runs the reader's dump script in the reader's list of Python environments"),
    ("docs/CONFORM.md", "truestar conform model.py model.onnx", "extra",
     "needs a model.onnx and onnxruntime; the export then conform flow is tested in tests/test_conform.py"),
    ("docs/CONFORM.md", "model.tflite --runtimes", "extra", "needs a model.tflite and ai_edge_litert"),
    ("docs/CONFORM.md", "model.pte --inputs", "extra", "needs a model.pte, its calibration inputs and executorch"),
    ("docs/CONFORM.md", "truestar conform replay", "extra", "needs a golden bundle an earlier conform run wrote"),
    ("docs/CONFORM.md", "python check_outputs.py", "schematic",
     "the checker inside a golden bundle, run on the reader's device with its outputs"),
    ("docs/ROUNDING_MODEL.md", "slopecheck_sweep.py --long", "benchmark",
     "a sweep to K = 262144; the default sweep on the line before runs"),
    ("docs/INTREF.md", "truestar intref match case.npz", "schematic",
     "needs a case file holding a device's integer output; matching is tested in tests/test_intref.py"),
    ("docs/INTREF.md", "(no jobs)", "hardware",
     "reads the job cache of runs on a phone NPU; the --summary line after it runs from the recorded numbers"),
    # shell lines of the wave 07 pages (evidence, numerics receipts, ML-BOM, SPDX)
    ("docs/EVIDENCE_REPORT.md", "truestar export model.py -o model.tstar", "reader",
     "the reader's model.py; `truestar evidence demo` further down runs the same report on a built in model"),
    ("docs/EVIDENCE_REPORT.md", "--runtimes tstar:cpu --golden pc.tsgold", "reader",
     "the reader's model.py and its export; conform bundles are tested in tests/test_conform.py"),
    ("docs/EVIDENCE_REPORT.md", "--runtimes tstar:cuda --golden t4.tsgold", "gpu", "asks for the cuda runtime"),
    ("docs/EVIDENCE_REPORT.md", "--labels \"PC,T4\" -o evidence.html", "reader",
     "the bundles of the two machines above; the report is tested in tests/test_evidence.py"),
    ("docs/EVIDENCE_REPORT.md", "fp_t4.json --date 2026-12-05", "reader",
     "the bundles, record and fingerprint of the reader's machines; tested in tests/test_evidence.py"),
    ("docs/ATTEST.md", "truestar attest numerics model.tstar inputs.safetensors", "reader",
     "the reader's model and inputs; signing and checking are tested in tests/test_attest_numerics.py"),
    ("docs/ATTEST.md", "truestar attest verify model.outputs.numerics.dsse.json", "reader",
     "verifies the receipt the line before writes from the reader's model"),
    ("docs/ATTEST.md", "truestar attest mlbom model.tstar --numerics", "reader",
     "the reader's model and receipt; the ML-BOM is tested in tests/test_attest_numerics.py"),
    ("docs/ATTEST.md", "truestar attest spdx model.tstar --emit", "reader",
     "the reader's model and receipt; the SPDX emitter is tested in tests/test_attest_numerics.py"),
    ("docs/ATTEST.md", "truestar attest spdx vendor.spdx.json", "reader",
     "a vendor's SPDX document the reader brings; the check is tested in tests/test_attest_numerics.py"),
    # shell lines of the pages A10d added (0.6): each names what this CPU box lacks
    ("README_DRAFT.md", "truestar check planted_model.py", "schematic",
     "the draft's illustration file, not in the repository; the same check runs on examples/cpu_check.py "
     "further down the page"),
    ("README_DRAFT.md", "--backends cpu,cuda", "gpu", "asks for the cuda backend"),
    ("docs/AGENT_INTERFACE.md", "--backends cpu,cuda --format agent", "gpu", "asks for the cuda backend"),
    ("docs/ATTEST.md", "-- python -m build", "network",
     "builds a wheel with the `build` package, which pip installs with its build dependencies from the network"),
    ("docs/ATTEST.md", "truestar attest verify build.dsse.json", "network",
     "verifies the build record the line before writes with a network wheel build"),
    ("docs/ATTEST.md", "python -m pytest tests/test_attest_stock.py", "covered",
     "a test file of the suite, run there; the page runs it in a separate venv with tools pip installs"),
    ("docs/BACKENDS.md", "--backends cuda,cuda+inductor", "gpu", "CUDA, ONNX Runtime CUDA and TensorRT backends"),
    ("docs/BENCHMARKING.md", "--publish <date>_<commit>", "placeholder",
     "`<date>_<commit>` is the reader's pass name, and the line writes into the checkout's results/bench"),
    ("docs/BENCHMARKING.md", "replay --out out/ [--only S4,A2]", "placeholder",
     "`[--only S4,A2]` is optional syntax; the line reruns every recorded benchmark of the pass on a GPU"),
    ("docs/BENCHMARKING.md", "bench_lumen_gemm.py --precision fp32", "gpu", "times GEMMs on an NVIDIA GPU"),
    ("docs/BENCHMARKING.md", "benchspec.py --check gemm.json", "gpu", "checks gemm.json, which the GPU line before writes"),
    ("docs/BITS_SCOPE.md", "record --label X.Y.Z", "placeholder",
     "`X.Y.Z` is the release being recorded, and the line writes the checkout's recorded bits file"),
    ("docs/CONFORM_LLAMACPP.md", "--llama-cpp ~/llama.cpp", "reader",
     "needs the reader's GGUF file or Hugging Face folder and a llama.cpp build"),
    ("docs/CONFORM_LLAMACPP.md", "--threads 1,8 --batch 512,1", "reader",
     "needs the reader's GGUF file and a llama.cpp build"),
    ("docs/CONFORM_SERVING.md", "conform vllm DIR [--format agent]", "placeholder",
     "`DIR` is the battery's output folder on the GPU host, `[--format agent]` optional syntax; the saved runs "
     "two lines down run"),
    ("docs/COREML.md", "coreml collect DIR", "hardware", "converts and runs the battery in Core ML on a Mac (coremltools)"),
    ("docs/COREML.md", "conform coreml DIR [--format agent]", "placeholder",
     "`DIR` is the folder the Mac's collect line writes, `[--format agent]` optional syntax"),
    ("docs/CROSS_CHIP.md", "fingerprint --json-out mine.json --fresh-cache", "gpu",
     "fingerprints this machine's CUDA GPU; the compare line after it runs on two recorded fingerprints"),
    ("docs/DAY_ONE.md", "--platform <cuda|rocm|metal|tpu|cpu>", "placeholder", "`<platform>` and `<name>` are the reader's"),
    ("docs/DAY_ONE.md", "python -m pip install", "network", "installs pinned packages from the network on the rented GPU host"),
    ("docs/DAY_ONE.md", "dayone.py --platform cuda", "gpu", "the day one row of a CUDA GPU"),
    ("docs/DAY_ONE.md", "nv_compile_matrix.py --targets sm_80", "gpu",
     "a step of the rented CUDA host's recipe (the pinned ptxas of its Triton)"),
    ("docs/DAY_ONE.md", "truestar fingerprint --json-out fp.json", "gpu", "fingerprints a CUDA GPU"),
    ("docs/DETERMINISM_COST.md", "bench_determinism.py remote-ops --skip-ops", "gpu", "times decode on a remote L4 GPU"),
    ("docs/DETERMINISM_COST.md", "bench_determinism.py remote-ops --decode", "gpu",
     "times the ops rows on a remote L4 GPU, about 45 minutes"),
    ("docs/DETERMINISM_COST.md", "bench_determinism.py remote-engines", "gpu", "runs vLLM and SGLang on a GPU"),
    ("docs/DISTRIBUTED.md", "dsim --seeds 10000", "benchmark", "10000 simulated jobs, 1228 s on a 32 vCPU box"),
    ("docs/FIX.md", "truestar fix model.py --backends cuda", "gpu", "asks for the cuda backend"),
    ("docs/GPU_AUDIT.md", "gpuaudit run --device cuda:0", "gpu", "burns in a CUDA GPU"),
    ("docs/GPU_AUDIT.md", "gpuaudit combine node", "gpu", "combines the records the GPU nodes' run lines write"),
    ("docs/HARDWARE_DAYS.md", "python -m pip install", "network", "installs pinned packages from the network on the rented GPU host"),
    ("docs/HARDWARE_DAYS.md", "--out hw-<gpu>", "placeholder", "`<gpu>` is the reader's machine name; the run needs that GPU"),
    ("docs/HARDWARE_DAYS.md", "--out hw-h100", "gpu", "a 50 minute run on an H100"),
    ("docs/IMPORT.md", "truestar import gguf model", "reader", "needs the reader's GGUF file"),
    ("docs/IMPORT.md", "truestar import mlx", "network", "downloads an MLX checkpoint from the Hugging Face Hub"),
    ("docs/MODEL_COVERAGE.md", "# every model, CUDA when present", "benchmark",
     "the sweep over every model family; the two model line after it runs"),
    ("docs/MODEL_COVERAGE.md", "--sources hf,nn,cur --train --compile cpu", "benchmark",
     "the full sweep of every Hugging Face, torch.nn and 2026 family, compiled and trained; "
     "the small --only line further down runs"),
    ("docs/MODEL_COVERAGE.md", "--sources tv --train --compile cpu", "benchmark",
     "the 80 model torchvision zoo, compiled and trained"),
    ("docs/MODEL_COVERAGE.md", "--sources gen --compile cpu --train", "benchmark",
     "every image generation, detection and segmentation model, compiled and trained (needs diffusers)"),
    ("docs/MODEL_COVERAGE.md", "tests/test_vision_models.py tests/test_vision_ops.py", "covered",
     "test files of the suite, run there"),
    ("docs/MODEL_COVERAGE.md", "--compile cuda --train", "gpu", "compiles for CUDA"),
    ("docs/MODEL_COVERAGE.md", "--write-doc", "schematic",
     "rewrites this page in the checkout from a sweep's results"),
    ("docs/MODEL_COVERAGE.md", "text_coverage.py --json text.json", "benchmark",
     "the sweep over every text, retrieval, speech and vision language family"),
    ("docs/MODEL_COVERAGE.md", "tests/test_hf_text.py", "covered", "a test file of the suite, run there"),
    ("docs/MOE.md", "moe_routed_bench.py", "gpu", "times routed MoE kernels on a GPU"),
    ("docs/MOE.md", "moe_routed_sweep.py --quick", "gpu", "sweeps kernel block sizes on a GPU"),
    ("docs/ORDERPROBE.md", "orderprobe compare gpu_a.json gpu_b.json", "gpu",
     "compares the records of two GPUs (gpu_b.json comes from a second one)"),
    ("docs/ORDERPROBE.md", "<gpu>.json", "placeholder", "`<gpu>` is the reader's GPU, run there"),
    ("docs/PARALLEL.md", "--ranks devices        # one GPU per rank", "gpu", "one CUDA GPU per rank"),
    ("docs/PARALLEL.md", "--layout dp=2,shard=2 --ranks devices", "gpu", "one CUDA GPU per rank"),
    ("docs/PARALLEL.md", "--dist-master 192.0.2.10:29515", "hardware", "one rank on each of two GPU machines"),
    ("docs/PARALLEL.md", "--nnodes 2", "hardware", "the same line on each of two machines"),
    ("docs/history/PARALLEL_LOG.md", "--ranks devices        # one GPU per rank", "gpu", "one CUDA GPU per rank"),
    ("docs/history/PARALLEL_LOG.md", "--layout dp=2,shard=2 --ranks devices", "gpu", "one CUDA GPU per rank"),
    ("docs/history/PARALLEL_LOG.md", "--dist-master 192.0.2.10:29515", "hardware", "one rank on each of two GPU machines"),
    ("docs/PORTABLE_TC.md", "truestar fingerprint --arms", "gpu", "fingerprints tensor core arms on a CUDA GPU"),
    ("docs/PORT_ENGINES.md", "gguf:model.gguf", "reader", "needs the reader's GGUF file and a llama.cpp build"),
    ("docs/PORT_ENGINES.md", "jax:candidate.py", "reader", "the reader's JAX / Flax NNX port (and JAX)"),
    ("docs/PORT_ENGINES.md", "keras:candidate.py", "reader", "the reader's Keras port (and Keras with JAX)"),
    ("docs/PREFIX_CHECK.md", "[--tolerance 1e-3] [--format agent]", "placeholder",
     "a synopsis: `[...]` is optional syntax and the three .pt files are the reader's KV cache dumps"),
    ("docs/QUALIFICATION.md", "--tests /path/to/truestar-checkout", "placeholder", "`/path/to/` is the reader's checkout"),
    ("docs/RL_PAIR.md", "--device cuda --batch-sizes", "gpu", "runs the pair on CUDA"),
    ("docs/RL_PAIR.md", "--device cuda --strict --tp 2", "gpu", "runs the pair on CUDA"),
    ("docs/RL_PAIR.md", "--rollout roll.npz --device cuda", "gpu", "samples a rollout on CUDA"),
    ("docs/RL_PAIR.md", "--score roll.npz --device cuda", "gpu", "scores the CUDA rollout on CUDA"),
    ("docs/ONPOLICY.md", "serve --rollout --model HuggingFaceTB/SmolLM2-135M", "server",
     "starts a rollout server on CUDA that runs until stopped (tests/test_rlpool.py runs it on CUDA and CPU)"),
    ("docs/ROCM.md", "--backends cpu,rocm", "gpu", "asks for the ROCm backends (an AMD GPU)"),
    ("docs/ROCM.md", "rocm/whl-next", "network", "installs the ROCm torch wheel for an AMD GPU from the network"),
    ("docs/ROCM.md", "triton-windows", "network", "installs a Windows wheel from the network"),
    ("docs/SENTINEL.md", "sentinel --device cuda", "gpu", "watches CUDA libraries"),
    ("docs/SERVE.md", "random weights, byte tokens", "server",
     "starts an HTTP server that runs until stopped; tests/test_serve.py drives it"),
    ("docs/SERVE.md", "--model path/to/checkpoint", "placeholder", "`path/to/checkpoint` is the reader's, on CUDA"),
    ("docs/SERVE.md", "--decode-buckets 1,8,32", "server",
     "starts an HTTP server that runs until stopped; tests/test_serve_buckets.py drives it"),
    ("docs/SPIKES.md", "old_run_dir", "reader", "a run folder the reader wrote before 0.5 (pickle files)"),
    ("docs/TPU.md", "tpu_battery.py OUT_DIR", "hardware", "the battery the reader saves from the page, run on a TPU host"),
    ("docs/TPU.md", "conform tpu OUT_DIR", "placeholder", "`OUT_DIR` is the folder the TPU battery writes"),
    ("docs/TPU_BACKEND.md", "tpu_xvendor_bits.py run", "hardware",
     "runs the 19 case matrix in JAX on a TPU (JAX with 64 bit types)"),
    ("docs/TPU_BACKEND.md", "xvendor_bits.py compare", "hardware", "compares the TPU file the line before writes"),
    ("docs/WEBGPU.md", "truestar check model.py --backends", "hardware", "needs a WebGPU adapter (wgpu with Vulkan, Metal or D3D12)"),
    ("docs/cookbook/catch_lying_runtime.md", "tflite:interp,tflite:gpu", "reader",
     "needs a model.tflite the reader exported, LiteRT and a GPU delegate"),
    ("docs/history/EXPORT_LOG.md", "rnn_model.py", "schematic", "the reader's recurrent model"),
    ("docs/history/EXPORT_LOG.md", "truestar run model.tsx inputs.pt", "history",
     "kept as written on 2026-11-24, with pickle inputs; the runner now reads a pickle only with --allow-pickle "
     "(docs/SAFE_LOADING.md), and docs/tutorials/export.md runs the current safetensors line"),
    ("docs/history/EXPORT_LOG.md", "--to coreml", "hardware", "the Core ML runtime check needs a Mac"),
    ("docs/history/EXPORT_LOG.md", "--runtime ort:cuda", "gpu", "runs the file in ONNX Runtime on CUDA"),
    ("docs/history/SERVE_LOG.md", "[--preset tiny|bench]", "placeholder", "a synopsis with `[...]` optional syntax"),
    ("docs/history/SERVE_LOG.md", "--check [--device cpu|cuda]", "placeholder", "a synopsis with `[...]` optional syntax"),
    ("docs/history/SERVE_LOG.md", "bench_serve.py", "gpu", "times serving on CUDA against a Hugging Face model"),
    ("docs/history/SERVE_LOG.md", "profile_b32_step.py", "gpu", "profiles the CUDA graph of the decode step"),
    ("docs/history/SERVE_LOG.md", "profile_serve_host.py", "gpu", "times host syncs against the GPU"),
    ("docs/tutorials/first_steps.md", "python -m venv .venv && source", "shell",
     "makes a venv and activates it in the reader's own shell (`source`), which a child process cannot"),
    ("docs/tutorials/serve.md", "serve --device cpu --port 8000", "server",
     "starts an HTTP server that runs until stopped; the page's Python blocks drive the same server"),
    ("docs/tutorials/serve.md", "--model path/to/checkpoint", "placeholder", "`path/to/checkpoint` is the reader's, on CUDA"),
    ("examples/fix_demo.py", "--backends cuda", "gpu", "the simulated bad kernel is a CUDA addmm"),
    ("examples/rl_kernels_pair.py", "--device cuda", "gpu", "the RL kernel set runs on CUDA (Triton)"),
    ("examples/nn_mlp.py", "--bench", "benchmark", "a timing run; not run on a shared machine"),
    ("examples/nn_cnn.py", "--bench", "benchmark", "a timing run; not run on a shared machine"),
    ("examples/nn_gpt.py", "--bench", "benchmark", "a timing run; not run on a shared machine"),
    # found by the first full suite run of these pages (0.6, c7i and c7g, no GPU, no Triton)
    ("docs/PRECISION.md", "truestar compile model.py --precision", "gpu",
     "the planner times real kernels on a CUDA GPU (TS669 on a CPU box)"),
    ("docs/LUMEN.md", "python <gpu_lock_wrapper>", "gpu", "the GPU lock wrapper and an RTX GPU"),
    ("docs/MODEL_ZOO.md", "tests/test_ir.py::test_model_matches_pytorch_float64", "covered",
     "test files of the suite, run there"),
    ("docs/tutorials/profile.md", "truestar profile model.py --format agent", "gpu",
     "profiles on CUDA by default (TS001 without --device cpu); the line above profiles the CPU program"),
    ("docs/RECEIPTS.md", "tests/numerics/BITS.json", "reader", "the reader's committed BITS.json"),
    ("docs/RECEIPTS.md", "receipt render receipt.json", "reader",
     "renders the receipt the line before writes from the reader's BITS.json"),
    ("docs/RECEIPTS.md", "receipt verify receipt.json", "reader",
     "reruns the receipt the first line writes from the reader's BITS.json"),
]

# Small CPU inputs for the user facing sketches, so they execute and not only resolve:
# (path, text in the block, code run before the block). A block that then runs is "setup"; one
# that fails is a real failure with plausible inputs. Empty: every block that once needed one now
# carries its own small model and inputs, so it runs as written.
SETUP = []

# Names a reader cannot be expected to supply: a block that stops on one of these without importing
# it (here or in an earlier block of the same file) is missing an import.
IMPORT_NAMES = {"torch", "np", "numpy", "F", "nn", "copy", "math", "dataclass", "NamedTuple", "Dim",
                "truestar", "Tensor", "ops", "optim"}

FENCE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^`\s]*)[^`]*$")
PY_LANGS = {"python", "py", "python3"}
CMD = re.compile(r"^(?:[A-Z_][A-Z0-9_]*=\S*\s+)*(?:truestar|python)\s")
OUTPUT_HEAD = re.compile(r"^truestar(?: [a-z][a-z-]*)*:")     # "truestar port: ...", an output line
CUDA_ERRORS = ("CUDA is not available", "Torch not compiled with CUDA", "no CUDA GPUs",
               "Found no NVIDIA driver", "needs CUDA", "requires CUDA", "needs a CUDA GPU",
               "No CUDA GPUs are available", "No module named 'triton'",
               "PyTorch is not linked with support for mps devices")
KEEP_GOING = False                     # --keep-going: a shell page reports every bad line, not the first
RESOLVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_docs_resolve.py")


def extract_blocks(text):
    """Fenced Python blocks of a markdown text: a list of (first code line number, code)."""
    blocks, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        indent, fence, lang = m.group("indent"), m.group("fence"), m.group("info").lower()
        body, j = [], i + 1
        while j < len(lines):
            close = re.match(r"^[ \t]*" + re.escape(fence[0]) + "{%d,}[ \t]*$" % len(fence), lines[j])
            if close:
                break
            line = lines[j]
            body.append(line[len(indent):] if line.startswith(indent) else line.lstrip())
            j += 1
        if lang in PY_LANGS:
            blocks.append((i + 2, "\n".join(body) + "\n"))
        i = j + 1
    return blocks


def docstring_commands(source):
    """The shell commands an example's module docstring lists, as written (comments removed)."""
    m = re.match(r'\s*(?:[rRuU]?)("""|\'\'\')(.*?)\1', source, re.S)
    if not m:
        return []
    doc, found = m.group(2), []
    # Inline commands in backticks (possibly wrapped over lines) that name an example file, so a
    # mention like `truestar kernel` or `truestar replay RUN` is not taken for a command.
    for span in re.finditer(r"`+([^`]+?)`+", doc):
        line = " ".join(span.group(1).split())
        if CMD.match(line) and "examples/" in line:
            found.append((span.start(), line))
    # Indented command lines with no backticks on them.
    pos = 0
    for raw in doc.splitlines(keepends=True):
        if "`" not in raw and CMD.match(raw.strip()):
            found.append((pos, raw.strip()))
        pos += len(raw)
    cmds = []
    for _, line in sorted(found):
        try:
            words = shlex.split(line, comments=True, posix=True)
        except ValueError:
            continue
        if words:
            cmds.append(words)
    return cmds


def to_argv(words):
    """Shell words to (env, argv) for this interpreter: `truestar x` runs as `python -m truestar x`."""
    env, k = {}, 0
    while k < len(words) and re.match(r"^[A-Z_][A-Z0-9_]*=", words[k]):
        name, _, value = words[k].partition("=")
        if name != "PYTHONPATH":
            env[name] = value
        elif value not in ("src", "src/", ""):
            # `PYTHONPATH=src` means this checkout's src, set already; another folder goes in front of it
            parts = [x for x in value.split(":") if x not in ("src", "src/")]
            env[name] = os.pathsep.join(parts + [SRC])
        k += 1
    words = words[k:]
    if words[0] == "truestar":
        return env, [sys.executable, "-m", "truestar"] + words[1:]
    return env, [sys.executable] + words[1:]


def notebook_script(path):
    """The code cells of a notebook as one script; %%writefile cells become file writes."""
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    parts = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        first, _, rest = src.partition("\n")
        if first.startswith("%%writefile"):
            name = first.split(None, 1)[1].strip()
            parts.append("open(%r, 'w', encoding='utf-8').write(%r)" % (name, rest))
            continue
        parts.append("\n".join("# " + ln if ln.lstrip().startswith(("%", "!")) else ln
                               for ln in src.splitlines()))
    return "\n\n".join(parts) + "\n"


# Pages whose Python blocks are one program, run top to bottom as one script that must pass: no
# fragments, no sketches, nothing the reader supplies (tests/test_tutorials.py).
PAGE_SCRIPTS = ("docs/PORTING.md", "docs/MIGRATING.md", "docs/tutorials/")


# Pages whose shell commands run, in order, in one directory (see the module docstring). The value is
# Python run in that directory before the commands: the files the page's commands name that a
# reader brings (a model file, its inputs).
_EXPORT_SETUP = r'''
import shutil, subprocess, sys
shutil.copy("examples/export_model.py", "model.py")
subprocess.run([sys.executable, "model.py", "inputs.safetensors"], check=True)
open("native_model.py", "w", encoding="utf-8").write("""
import torch
import truestar
from truestar import Tensor, nn

net = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 5))


@truestar.native
def predict(p: net.spec, x: Tensor["B", "T", 20]) -> Tensor["B", "T", 5]:
    return net(p, x)


def get_model():
    return predict


def get_inputs():
    torch.manual_seed(0)
    return (net.init(seed=0), torch.randn(2, 3, 20))
""")
'''
# RECORD_DIFF.md compares before.tsrec with an after.tsrec the reader records after an upgrade;
# here the same environment records it, so the diff is identical.
_RECORD_DIFF_SETUP = r'''
import shutil, subprocess, sys
shutil.copy("examples/record_diff_model.py", "model.py")
subprocess.run([sys.executable, "-m", "truestar", "record", "model.py", "-o", "after.tsrec"], check=True)
'''
# A small model.py for the pages whose commands take the reader's model file.
_TINY_MODEL = r'''
open("model.py", "w").write("""import torch
def get_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)).eval()
def get_inputs():
    return torch.randn(3, 8)
""")
'''
# BISECT.md reads dumps two runs wrote: here two that differ in one tensor by 1e-6 (and a float64
# reference), two logprob files that differ at position 1, and the small model for `truestar bits`.
_BISECT_SETUP = _TINY_MODEL + r'''
import json, torch
from truestar.interop.safetensors import save_file
a = {"x": torch.ones(4), "y": torch.arange(4.0)}
b = {"x": torch.ones(4), "y": torch.arange(4.0) + 1e-6}
save_file(a, "run_a.safetensors"); save_file(b, "run_b.safetensors")
save_file(a, "a.safetensors"); save_file(b, "b.safetensors")
save_file({k: v.double() for k, v in a.items()}, "ref64.safetensors")
torch.save(a, "old_a.pt"); torch.save(b, "old_b.pt")   # pickle dumps of a trusted run, read with --allow-pickle
open("trainer.jsonl", "w").write(json.dumps({"tokens": [1, 2], "logprobs": [-0.5, -1.0]}) + "\n")
open("sampler.jsonl", "w").write(json.dumps({"tokens": [1, 2], "logprobs": [-0.5, -1.25]}) + "\n")
'''
# CHANGE_PACK.md compares a manifest from before an upgrade with one from after it; here both come
# from this environment (the page's Python block, without the optional saved outputs), so the verdict
# is IDENTICAL.
_CHANGE_PACK_SETUP = r'''
import torch
from truestar import changepack as cp
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4)).eval()
batches = [torch.randn(4, 8), torch.randn(4, 8)]
key = b"change-control-key"
open("key.txt", "wb").write(key + b"\n")
before = cp.manifest(model, batches, name="stack A", key=key)
cp.save(before, "before.json")
after = cp.manifest(model, batches, name="stack B", key=key)
cp.save(after, "after.json")
'''
# RELEASES.md hashes a data file and certifies a model file.
_RELEASES_SETUP = _TINY_MODEL + r'''
import torch
from truestar.interop.safetensors import save_file
save_file({"x": torch.arange(6.0).reshape(2, 3)}, "data.safetensors")
'''
# ROUNDING_MODEL.md runs files of the checkout by their paths (src/..., scripts/...).
_CHECKOUT_PATHS = r'''
import os, truestar
src = os.path.dirname(os.path.dirname(os.path.abspath(truestar.__file__)))
os.symlink(src, "src")
os.symlink(os.path.join(os.path.dirname(src), "scripts"), "scripts")
'''
# REFEREE.md records the reader's program spec and inputs, and the reader's .tstar model: here a six op
# chain over [4, 32] and the audit suite's small IR model on [8, 48] float16 inputs.
_REFEREE_SETUP = r'''
import json, numpy as np, torch
from truestar import referee as R
from truestar.fingerprint.models import portable_normal
from truestar.ir import serialize
from truestar.referee.suite import ir_model
json.dump(R.chain_spec(6, 32), open("spec.json", "w"))
np.savez("inputs.npz", x=portable_normal(5, 0, (4, 32)).numpy())
serialize.save(ir_model(torch.float16), "model.tstar")
np.savez("model_in.npz", **{"x.in": portable_normal(3, 0, (8, 48)).to(torch.float16).numpy()})
'''


def _links(*names):
    """Setup code that links these entries of the checkout into the run directory, for pages whose
    commands name checkout paths (scripts/..., tests/..., docs/data/...). Only lines that read them
    run; a line that would write into the checkout (a --write-doc, a record) is a listed skip."""
    return (f"import os, truestar\nroot = os.path.dirname(os.path.dirname(os.path.dirname("
            f"os.path.abspath(truestar.__file__))))\nfor n in {list(names)!r}:\n"
            f"    os.symlink(os.path.join(root, n), n)\n")


def _tiny(name):
    """_TINY_MODEL written under another file name."""
    return _TINY_MODEL.replace('open("model.py"', f'open({name!r}')


def _page_python(rel, needle):
    """The page's own Python block that contains ``needle``, as setup code (the page builds the file
    its commands then read)."""
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        blocks = [c for _, c in extract_blocks(f.read()) if needle in c]
    if len(blocks) != 1:
        raise ValueError(f"{rel}: {len(blocks)} Python blocks contain {needle!r}")
    return blocks[0]


def _copy(pairs):
    return "import os, shutil\n" + "".join(
        f"os.makedirs(os.path.dirname({b!r}) or '.', exist_ok=True); shutil.copy({a!r}, {b!r})\n" for a, b in pairs)


def _run(*argv):
    """Setup code that runs one command (``truestar`` is this interpreter's ``-m truestar``)."""
    words = ["-m", "truestar"] + list(argv[1:]) if argv[0] == "truestar" else list(argv)
    return f"import subprocess, sys\nsubprocess.run([sys.executable] + {words!r}, check=True)\n"


# ATTEST.md signs files its own Python blocks write (a changepack manifest, a challenge report), an
# evaluation harness, a benchmark row of the 0.4 pass and kernel manifests built by a checkout script.
_ATTEST_SETUP = (_links("src", "scripts", "results")
                 + _page_python("docs/ATTEST.md", 'cp.save(cp.manifest(model, batches, name="stack A"')
                 + _page_python("docs/ATTEST.md", 'json.dump(rep.to_dict(), open("challenge.json", "w"))')
                 + _copy([("examples/evalcert_mlp.py", "eval.py"),
                          ("results/bench/2026-12-08_88005e21/A1_compile_cold.json", "out/A1_compile_cold.json")]))
# BENCHMARKING.md checks the files of a bench pass in out/: here the files of the recorded 0.4 pass.
_BENCHMARKING_SETUP = _links("src", "scripts", "results") + r'''
import glob, os, shutil
os.makedirs("out")
for p in glob.glob("results/bench/2026-12-08_88005e21/*.json"):
    if not os.path.basename(p).startswith("INDEX"):
        shutil.copy(p, "out")
'''
# PARALLEL.md: the reader's model file is the example's; train.py is a training script that every
# rank of `truestar launch` runs (it reads the variables the launcher sets and exits 0).
_PARALLEL_SETUP = _copy([("examples/parallel_model.py", "model.py")]) + r'''
open("train.py", "w").write("""import os, sys
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
assert 0 <= rank < world and os.environ["TRUESTAR_MASTER"], dict(os.environ)
print(f"rank {rank} of {world}, args {sys.argv[1:]}")
""")
'''
SHELL_PAGES = {
    "README.md": "",
    "README_DRAFT.md": _tiny("my_model.py"),
    "docs/AGENT_INTERFACE.md": _TINY_MODEL,
    "docs/ATTEST.md": _ATTEST_SETUP,
    "docs/BENCHMARKING.md": _BENCHMARKING_SETUP,
    "docs/BITS_SCOPE.md": _links("src", "scripts", "tests", "results", "docs", "CHANGELOG.md"),   # check reads its declarations
    "docs/CONFORM_SERVING.md": _links("docs"),
    # the line before writes mine.json on a GPU; here two recorded fingerprints of docs/cross_chip
    "docs/CROSS_CHIP.md": _links("docs") + _copy([("docs/cross_chip/fp_laptop_5060.json", "theirs.json"),
                                                  ("docs/cross_chip/fp_desktop_5070ti.json", "mine.json")]),
    "docs/FIX.md": _TINY_MODEL,
    "docs/HARDWARE_DAYS.md": _links("src", "scripts", "tests", "results", "docs"),
    "docs/MODEL_COVERAGE.md": _links("src", "scripts", "tests"),
    "docs/PARALLEL.md": _PARALLEL_SETUP,
    "docs/history/PARALLEL_LOG.md": _PARALLEL_SETUP,
    # `--selftest selftest.json` reuses an earlier sealed record: here one this environment seals first
    "docs/QUALIFICATION.md": _run("truestar", "selftest", "--record", "selftest.json"),
    "docs/RL_PAIR.md": _copy([("examples/rl_kernels_pair.py", "pair.py")]),
    "docs/ROCM.md": _links("src", "scripts"),
    "docs/SAFE_LOADING.md": ('import torch\ntorch.save({"w": torch.arange(6.0).reshape(2, 3), "b": torch.ones(3)}, '
                            '"old.pt")   # a pickle file the reader trusts\n'),
    # the run folder of examples/spike_demo.py: 50 float16 steps with a spike at step 45
    "docs/SPIKES.md": _run("examples/spike_demo.py", "run_dir"),
    "docs/VERIFY.md": _copy([("examples/kernel_reference.py", "ref.py"), ("examples/kernel_candidate.py", "cand.py")]),
    # records "from several machines": two runs of this one, which must agree bit for bit
    "docs/WITNESS.md": _run("truestar", "witness", "--record", "a.json") + _copy([("a.json", "b.json")]),
    "docs/cookbook/catch_lying_runtime.md": _EXPORT_SETUP + _run("truestar", "export", "model.py", "-o", "model.tstar"),
    "docs/history/EXPORT_LOG.md": _EXPORT_SETUP,
    "docs/tutorials/export.md": _EXPORT_SETUP,
    "docs/tutorials/profile.md": _TINY_MODEL,
    "docs/GETTING_STARTED.md": "",
    "docs/DEBUGGER.md": "",
    "docs/EXPORT.md": _EXPORT_SETUP,
    "docs/TASKS.md": "",
    "docs/RECORD_DIFF.md": _RECORD_DIFF_SETUP,
    "docs/RANGE.md": 'import shutil; shutil.copy("examples/range_model.py", "model.py")\n',
    "docs/INVARIANCE.md": 'import shutil; shutil.copy("examples/invariance_model.py", "model.py")\n',
    "docs/GRAD_CHECK.md": 'import shutil; shutil.copy("examples/backward_model.py", "model.py")\n',
    "docs/KERNEL_CHECK.md": ('import shutil; shutil.copy("examples/kernel_reference.py", "ref.py"); '
                             'shutil.copy("examples/kernel_candidate.py", "cand.py")\n'),
    "docs/PORT_CHECK.md": ('import shutil; shutil.copy("examples/port_reference.py", "reference_model.py"); '
                           'shutil.copy("examples/port_candidate.py", "candidate_model.py")\n'),
    "docs/PROFILE.md": _TINY_MODEL,
    "docs/BISECT.md": _BISECT_SETUP,
    "docs/EVAL_CERT.md": 'import shutil; shutil.copy("examples/evalcert_mlp.py", "eval.py")\n',
    # the page's own block writes agent_model.py and records run.tslog; eval.py is the evalcert example
    "docs/REPLAY.md": (_page_python("docs/REPLAY.md", 'AgentLog.create("run.tslog"')
                       + 'import shutil; shutil.copy("examples/evalcert_mlp.py", "eval.py")\n'),
    "docs/CONFORM.md": "",
    "docs/CHANGE_PACK.md": _CHANGE_PACK_SETUP,
    "docs/ERRORS.md": "",
    "docs/SWITCHES.md": "",
    "docs/ROUNDING_MODEL.md": _CHECKOUT_PATHS,
    "docs/MIGRATE_CHECK.md": _TINY_MODEL,
    "docs/RELEASES.md": _RELEASES_SETUP,
    "docs/INTREF.md": "",
    "docs/TENSOR_CORE_MODELS.md": _TINY_MODEL,
    "docs/DEVICES.md": "",
    "docs/REFEREE.md": _REFEREE_SETUP,
}
# README_DRAFT.md is a development page that the public tree does not carry; collect() reads only the
# pages that exist, so a missing draft is not a page to run
if not os.path.isfile(os.path.join(ROOT, "README_DRAFT.md")):
    del SHELL_PAGES["README_DRAFT.md"]

# Pages whose shell blocks another test runs whole (with their own setup and expected output).
SHELL_COVERED = {
    "docs/FIRST_TEN_MINUTES.md": "tests/test_first_ten_minutes.py (every sh block as bash -e, its text block)",
}

# (path, text in the line, exit code the page gives the line in its prose) for lines with no
# `# exit N` comment.
SHELL_EXITS = [
    ("docs/GETTING_STARTED.md", "truestar check examples/check_model.py --backends cpu", 1),
    ("docs/GETTING_STARTED.md", "python .truestar/repro/cpu_norm_0/repro.py", 1),
    ("docs/DEBUGGER.md", "PYTHONPATH=examples/splice_bad_build truestar splice good.tsrec --backend cpu", 1),
    ("docs/RANGE.md", "truestar range model.py --target", 1),
    ("docs/INVARIANCE.md", "truestar invariance model.py", 1),
    ("docs/GRAD_CHECK.md", "truestar check model.py --backward", 1),
    ("docs/KERNEL_CHECK.md", "truestar kernel ref.py cand.py", 1),
    ("docs/PORT_CHECK.md", "truestar port reference_model.py candidate_model.py", 1),
    ("docs/BISECT.md", "truestar firstdiff", 1),
    ("docs/INTREF.md", "truestar intref npu --summary", 1),
    ("docs/DEVICES.md", "truestar check examples/size_cliff.py", 1),
    ("docs/AGREEMENT.md", "truestar check examples/agreement/model.py", 1),        # "exit 1, the op named"
    ("docs/VERIFIER_BOUNDS.md", "truestar bounds slopes", 1),          # "Exit 1 with TS2147 for each slope over its claim"
    ("docs/cookbook/compare_chips.md", "truestar check examples/device_softplus.py", 1),   # "Both exit 1, a finding"
    ("docs/cookbook/compare_chips.md", "truestar check examples/size_cliff.py", 1),
    ("docs/SPIKES.md", "truestar replay run_dir --step 45", 1),        # "1 with any other verdict"
    ("docs/CONFORM_SERVING.md", "truestar conform vllm docs/data/serving/vllm_bfloat16", 1),   # "1 a finding": the saved vLLM run has one
    ("docs/VERIFY.md", "# a kernel file against a reference file", 1),   # "1 when the derived check rejects": examples/kernel_candidate.py is wrong
    ("docs/VERIFY.md", "# torch.compile applied to the candidate", 1),   # the same wrong candidate, compiled
    ("docs/CONFORM_SERVING.md", "truestar conform sglang docs/data/serving/sglang_bfloat16", 1),   # the saved SGLang run has findings too
]

# (path, text in the line, module): the line runs when the module is installed, else it is skipped.
SHELL_NEEDS = [
    ("docs/EXPORT.md", "--to onnx -o model.onnx", "onnxruntime"),
    ("docs/EXPORT.md", "--to litert -o model.tflite", "ai_edge_litert"),
    ("docs/EXPORT.md", "--to executorch -o model.pte", "executorch"),
    ("docs/EXPORT.md", "--to coreml -o model.mlpackage", "coremltools"),
    ("docs/history/EXPORT_LOG.md", "--to onnx -o model.onnx", "onnxruntime"),
    ("docs/history/EXPORT_LOG.md", "--to litert -o model.tflite", "ai_edge_litert"),
    ("docs/history/EXPORT_LOG.md", "--to executorch -o model.pte", "executorch"),
    ("docs/SENTINEL.md", "sentinel --device xla", "jax"),
    ("docs/MODEL_COVERAGE.md", "--models llama,t5_encoder --no-cuda", "transformers"),
    ("docs/ROCM.md", "rocm_compile_matrix.py --targets gfx942,gfx1100,gfx1103", "triton"),
    ("docs/ROCM.md", "rocm_compile_matrix.py --candidates", "triton"),
    # the kernelset section: kernel_diff.py build lists the full program set, which includes the
    # transformers zoo (it refuses a smaller set), and the two attest lines read the manifests it writes
    ("docs/ATTEST.md", "kernel_diff.py build --out base.json", "transformers"),
    ("docs/ATTEST.md", "kernel_diff.py build --out head.json", "transformers"),
    ("docs/ATTEST.md", "attest wrap head.json --base base.json", "transformers"),
    ("docs/ATTEST.md", "attest verify head.dsse.json", "transformers"),
    # the battery writes the model folder with safetensors (truestar[serving]) before it asks for the engine
    ("docs/CONFORM_SERVING.md", "serving_battery run --engine vllm", "safetensors"),
    # torch.compile on the CPU (Inductor) writes and builds C++: a compiler must be on PATH (TOOL_NEEDS)
    ("docs/VERIFY.md", "truestar verify ref.py --compile max-autotune", "@cxx"),
    ("docs/VERIFY.md", "truestar verify ref.py cand.py --compile default", "@cxx"),
]


SHELL_LANGS = ("", "sh", "bash", "shell", "console")
OUTPUT_LANGS = ("text", "txt", "output")


def _fenced(lines):
    """(language, first body line number, [(line number, stripped line)]) of every fenced block."""
    out, i = [], 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        fence, lang = m.group("fence"), m.group("info").lower()
        close = re.compile(r"^[ \t]*" + re.escape(fence[0]) + "{%d,}[ \t]*$" % len(fence))
        body, j = [], i + 1
        while j < len(lines) and not close.match(lines[j]):
            body.append((j + 1, lines[j].strip()))
            j += 1
        out.append((lang, i, j, body))
        i = j + 1
    return out


def _join_continued(body):
    """A block's lines with each backslash continuation joined to its line, at the first line's number."""
    out, cur = [], None
    for n, ln in body:
        more = ln.endswith("\\")
        part = ln[:-1].rstrip() if more else ln
        cur = [n, part] if cur is None else [cur[0], (cur[1] + " " + part).strip()]
        if not more:
            out.append((cur[0], cur[1]))
            cur = None
    if cur is not None:
        out.append((cur[0], cur[1]))
    return out


def shell_blocks(text):
    """The commands of a page's shell blocks with the output the page shows for each:
    [(line number, command, expected lines)].

    Commands are the ``truestar ...`` and ``python ...`` lines of plain, ``sh``, ``bash``, ``shell``
    and ``console`` blocks; in a transcript block (one with ``$ `` lines) only the ``$ `` lines are
    commands, and the lines under one, up to the next ``$ `` line, are its expected output. A
    ``text`` (or ``txt``, ``output``) block right after a shell block, with only blank lines between,
    is the expected output of that block's last command."""
    lines = text.splitlines()
    blocks = _fenced(lines)
    out = []
    for k, (lang, start, end, body) in enumerate(blocks):
        if lang not in SHELL_LANGS:
            continue
        body = _join_continued(body)      # a command continued with a trailing backslash is one command
        prompts = [n for n, ln in body if ln.startswith("$ ")]
        cmds = []
        if prompts:
            cur = None
            for n, ln in body:
                if ln.startswith("$ "):
                    cmd = ln[2:].strip()
                    cur = [n, cmd, []] if CMD.match(cmd) and not OUTPUT_HEAD.match(cmd) else None
                    if cur:
                        cmds.append(cur)
                elif cur is not None and ln:
                    cur[2].append(ln)
        else:
            cmds = [[n, ln, []] for n, ln in body if CMD.match(ln) and not OUTPUT_HEAD.match(ln)]
        if cmds and k + 1 < len(blocks) and blocks[k + 1][0] in OUTPUT_LANGS \
                and not any(ln.strip() for ln in lines[end + 1:blocks[k + 1][1]]):
            cmds[-1][2] = cmds[-1][2] + [ln for _, ln in blocks[k + 1][3] if ln]
        out += [(n, c, want) for n, c, want in cmds]
    return out


def shell_lines(text):
    """(line number, command) of every truestar or python command in a page's shell blocks."""
    return [(n, c) for n, c, _ in shell_blocks(text)]


def _expect_pattern(line):
    """A compiled pattern of one expected output line: whitespace runs match any whitespace, an
    ``...`` inside the line matches any text, everything else literally."""
    parts = [r"\s+".join(re.escape(w) for w in p.split()) for p in line.split("...")]
    return re.compile(".*?".join(parts))


def missing_output(want, got):
    """The first expected line (``...`` lines skipped) that does not appear in ``got`` in order
    after the lines before it, or None when every one does."""
    rows = [" ".join(r.split()) for r in got.splitlines()]
    at = 0
    for w in want:
        if w.strip() in ("...", "…"):
            continue
        pat = _expect_pattern(" ".join(w.split()))
        for k in range(at, len(rows)):
            if pat.search(rows[k]):
                at = k + 1
                break
        else:
            return w
    return None


def shell_exit(rel, line):
    """The exit code a page's command line must have: its `# exit N` comment, SHELL_EXITS, else 0.
    The comment counts when it ends the line or a colon follows (``# exit 0: MATCH``); a comment
    that goes on (``# exit 1 when anything is owed``, ``# exit 0 pass, 1 fail``) names a condition,
    not this line's code."""
    m = re.search(r"#\s*exits?\s+(\d+)\s*(?::|$)", line)
    if m:
        return int(m.group(1))
    for path, needle, code in SHELL_EXITS:
        if path == rel and needle in line:
            return code
    return 0


def shell_words(line, cwd):
    """A command line's words as a POSIX shell would pass them: comments dropped, a trailing
    ``|| exit N`` (a CI gate: the line must succeed) dropped, and a word with ``*`` or ``?``
    expanded to the matching files in ``cwd``, sorted (kept as written when nothing matches)."""
    import glob

    words = shlex.split(line, comments=True, posix=True)
    if len(words) >= 3 and words[-3] == "||" and words[-2] == "exit" and words[-1].isdigit():
        words = words[:-3]
    out = []
    for w in words:
        hits = sorted(glob.glob(os.path.join(cwd, w))) if ("*" in w or "?" in w) and "=" not in w else []
        out += [os.path.relpath(h, cwd).replace(os.sep, "/") for h in hits] or [w]
    return out


def have_cxx():
    """A C++ compiler that torch.compile's CPU code generator (Inductor) can call: $CXX when it is set,
    else cl on Windows (on PATH only inside a Visual Studio developer shell), else g++, c++ or clang++."""
    cxx = os.environ.get("CXX")
    if cxx:
        return shutil.which(cxx) is not None
    names = ("cl",) if sys.platform == "win32" else ("g++", "c++", "clang++")
    return any(shutil.which(n) for n in names)


# SHELL_NEEDS entries whose need is a tool on the machine, not a Python module: name -> (what, check)
TOOL_NEEDS = {
    "@cxx": ("a C++ compiler for torch.compile on the CPU (MSVC cl on Windows, g++ or clang++ elsewhere)", have_cxx),
}


def shell_needs(rel, line):
    """The optional module (or TOOL_NEEDS tool) a page's command line waits for (SHELL_NEEDS), or None."""
    for path, needle, mod in SHELL_NEEDS:
        if path == rel and needle in line:
            return mod
    return None


def is_page_script(rel):
    return any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in PAGE_SCRIPTS)


def setup_for(item):
    for path, needle, code in SETUP:
        if path == item["rel"] and needle in item["text"]:
            return code
    return None


def skip_reason(rel, text):
    for path, needle, category, reason in SKIP:
        if path == rel and needle in text:
            return category, reason
    return None


def collect(only=None):
    """Every item to run: dicts with id, kind, rel, text and what to run."""
    items = []
    docs = [os.path.join(ROOT, n) for n in ("README_DRAFT.md", "README.md")]
    for d, _, files in sorted(os.walk(os.path.join(ROOT, "docs"))):
        docs += sorted(os.path.join(d, n) for n in files if n.endswith(".md"))
    for path in docs:
        if not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        with open(path, encoding="utf-8") as f:
            blocks = extract_blocks(f.read())
        with open(path, encoding="utf-8") as f:
            cmds = shell_blocks(f.read())
        if cmds and rel not in SHELL_COVERED:
            items.append({"id": rel + ":shell", "kind": "shell", "rel": rel,
                          "text": "\n".join(c for _, c, _ in cmds), "lines": [(n, c) for n, c, _ in cmds],
                          "expect": {n: w for n, _, w in cmds if w}, "setup": SHELL_PAGES.get(rel, "")})
        if is_page_script(rel):
            if blocks:
                code = "".join(f"# --- {rel}, block at line {line}\n{c}\n" for line, c in blocks)
                items.append({"id": rel, "kind": "page", "rel": rel, "text": code, "code": code,
                              "blocks": len(blocks)})
            continue
        for n, (line, code) in enumerate(blocks):
            items.append({"id": f"{rel}:{line}", "kind": "doc", "rel": rel, "text": code,
                          "code": code, "before": [c for _, c in blocks[:n]]})
    for name in sorted(os.listdir(EXAMPLES)):
        path = os.path.join(EXAMPLES, name)
        rel = f"examples/{name}"
        if name.endswith(".py"):
            with open(path, encoding="utf-8") as f:
                cmds = docstring_commands(f.read())
            text = "\n".join(" ".join(c) for c in cmds)
            items.append({"id": rel, "kind": "example", "rel": rel, "text": text, "cmds": cmds})
    nbdir = os.path.join(EXAMPLES, "notebooks")
    if os.path.isdir(nbdir):
        for name in sorted(os.listdir(nbdir)):
            if name.endswith(".ipynb"):
                code = notebook_script(os.path.join(nbdir, name))
                rel = f"examples/notebooks/{name}"
                items.append({"id": rel, "kind": "notebook", "rel": rel, "text": code, "code": code,
                              "cwd": nbdir})
    for it in items:
        m = re.match(r"^docs/cookbook/(\w+)\.md$", it["rel"])
        if it["kind"] == "doc" and m and m.group(1) != "index" and os.path.isfile(
                os.path.join(EXAMPLES, "cookbook", m.group(1) + ".py")):
            # a recipe page shows excerpts of its script, which tests/test_cookbook.py runs whole
            it["covered_by"] = f"examples/cookbook/{m.group(1)}.py (tests/test_cookbook.py)"
        if it["kind"] == "example" and not it["cmds"]:
            users = [o["id"] for o in items if o["kind"] == "example" and it["rel"] in o["text"]]
            if users:
                it["covered_by"] = users[0]
    if only:
        items = [it for it in items if only in it["id"]]
    return items


def child_env(extra=None):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=SRC, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    env.update(extra or {})
    return env


def run_proc(argv, cwd, timeout, env=None):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(argv, cwd=cwd, env=child_env(env), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr, time.perf_counter() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return None, out, err, time.perf_counter() - t0


def run_code(code, work, timeout):
    path = os.path.join(work, "snippet.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    return run_proc([sys.executable, path], work, timeout)


def has_traceback(text):
    return "Traceback (most recent call last)" in text


def resolve(item, work):
    """Static check of a block (with the blocks before it as context): {"syntax"} or {"problems"}."""
    tried = [("\n\n".join(item["before"] + [item["code"]]), None)] if item["before"] else []
    tried.append((item["code"], 1))
    for code, first in tried:
        if first is None:
            first = code.count("\n", 0, len(code) - len(item["code"])) + 1
        path = os.path.join(work, "resolve_me.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        rc, out, err, _ = run_proc([sys.executable, RESOLVER, path, str(first)], work, 120)
        try:
            doc = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"problems": [{"line": 0, "message": "resolver failed: " + (out + err)[-300:]}]}
        if "syntax" not in doc or first == 1:
            return doc
    return doc


def last_error_line(err):
    """The exception line of a traceback: the last line, skipping the fix lines Truestar's own errors
    end with (``  fix (TSnnn): ...``, docs/ERRORS.md)."""
    lines = [ln for ln in err.strip().splitlines() if ln.strip()]
    while lines and lines[-1].startswith("  fix (TS"):
        lines.pop()
    return lines[-1] if lines else ""


def exception_text(err):
    """The raised exception's own lines: from the last ``SomethingError:`` line of a traceback to the end."""
    lines = err.strip().splitlines()
    for k in range(len(lines) - 1, -1, -1):
        if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception|Unavailable)\b", lines[k]):
            return "\n".join(lines[k:])
    return last_error_line(err)


def _placeholder_path(last, code):
    """A quoted path in the error that the block passes as a string literal with a folder separator
    (``models.from_pretrained("path/to/folder")``): the reader supplies it. Else None."""
    for q in re.findall(r"'([^'\s]+)'", last):
        if ("/" in q or "\\" in q) and (f'"{q}"' in code or f"'{q}'" in code) and re.search(
                r"not a local folder|[Nn]o such file|not found|does not exist", last):
            return q
    return None


def grade_sketch(res, item, err, work):
    """A failing doc block: a sketch with the reader's own objects, a GPU block, or a real failure.

    The block counts as a sketch (status fragment) or a GPU block (status gpu) only when every
    truestar import, attribute and keyword argument in it resolves; otherwise it fails with the
    names that do not exist.
    """
    doc = resolve(item, work)
    res["resolve"] = doc
    if doc.get("problems"):
        res["reason"] = "; ".join(f"line {p['line']}: {p['message']}" for p in doc["problems"])
        return
    if "syntax" in doc:
        res["reason"] = "not valid Python: " + doc["syntax"]
        return
    last = last_error_line(err)
    m = re.match(r"NameError: name '(\w+)' is not defined", last)
    if m:
        name = m.group(1)
        earlier = "\n".join(item["before"])
        if re.search(r"^\s*(?:import|from)\s.*\b%s\b" % re.escape(name), earlier, re.M):
            why = f"continues the blocks before it (they import {name!r})"
        elif name in IMPORT_NAMES:
            res["reason"] = f"missing import: {name!r} is used but not imported here or earlier"
            return
        else:
            why = f"uses the reader's {name!r}"
        res.update(status="fragment", missing=name,
                   reason=why + "; truestar names and keywords resolve")
    elif re.match(r"FileNotFoundError: .*'([^']+)'", last) and os.path.basename(
            re.match(r"FileNotFoundError: .*'([^']+)'", last).group(1)) in item["code"]:
        name = os.path.basename(re.match(r"FileNotFoundError: .*'([^']+)'", last).group(1))
        res.update(status="fragment", missing=name,
                   reason=f"reads the reader's file {name!r}; truestar names and keywords resolve")
    elif _placeholder_path(exception_text(err), item["code"]):
        name = _placeholder_path(exception_text(err), item["code"])
        res.update(status="fragment", missing=name,
                   reason=f"reads the reader's path {name!r}; truestar names and keywords resolve")
    elif any(h in last for h in CUDA_ERRORS):
        res.update(status="gpu", reason="needs CUDA; truestar names and keywords resolve")


# Packages a docs item may need that a minimal install (torch, numpy, sympy and the wheel) does not
# have: top level module -> how to get it. A block that stops ONLY because one of these is not
# installed is a skip with that reason (category "extra"), never a fail, so the public CI install job
# on a bare venv stays green; with the package installed the block runs and is graded as usual.
OPTIONAL_MODULES = {
    "onnx": "pip install 'truestar[onnx]'", "onnxruntime": "pip install 'truestar[onnx]'",
    "safetensors": "pip install 'truestar[serving]'", "ai_edge_litert": "pip install 'truestar[litert]'",
    "executorch": "pip install 'truestar[executorch]'", "mcp": "pip install 'truestar[mcp]'",
    "transformers": "pip install transformers", "sklearn": "pip install scikit-learn",
    "hypothesis": "pip install hypothesis", "diffusers": "pip install diffusers",
    "accelerate": "pip install accelerate", "peft": "pip install peft", "datasets": "pip install datasets",
    "timm": "pip install timm", "torchvision": "pip install torchvision", "huggingface_hub": "pip install huggingface_hub",
}
_NO_MODULE = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")


def missing_optional(text):
    """The optional module (OPTIONAL_MODULES) whose absence stopped a run, from the LAST
    ModuleNotFoundError in its output, when that module really is not installed here; else None."""
    import importlib.util
    found = _NO_MODULE.findall(text or "")
    if not found:
        return None
    top = found[-1].split(".")[0]
    if top not in OPTIONAL_MODULES:
        return None
    try:
        if importlib.util.find_spec(top) is not None:
            return None             # installed: the import failed for another reason, a real failure
    except (ImportError, ValueError):
        pass
    return top


def run_item(item, timeout=120.0):
    """Run one item; returns a result dict with status pass, fail, timeout or skip. A fail caused only
    by an optional package that is not installed is a skip, category "extra", naming the package."""
    res = _run_item(item, timeout)
    if res.get("status") in ("fail", "fragment"):
        mod = missing_optional(str(res.get("tail", "")) + " | " + str(res.get("reason", "")))
        if mod:
            res.update(status="skip", category="extra",
                       reason=f"needs the optional package {mod!r}, not installed here ({OPTIONAL_MODULES[mod]})")
    return res


def _run_item(item, timeout=120.0):
    """run_item before the optional package check."""
    res = {"id": item["id"], "kind": item["kind"]}
    if item.get("covered_by"):
        res.update(status="skip", category="covered", reason="runs as part of " + item["covered_by"])
        return res
    if item["kind"] == "example":
        cmds, skipped = [], []
        for words in item["cmds"]:
            why = skip_reason(item["rel"], " ".join(words))
            (skipped if why else cmds).append((words, why))
        if skipped:
            res["skipped"] = [{"cmd": " ".join(w), "category": y[0], "reason": y[1]} for w, y in skipped]
        if item["cmds"] and not cmds:
            res.update(status="skip", category=skipped[0][1][0], reason=skipped[0][1][1])
            return res
        item = dict(item, cmds=[w for w, _ in cmds])
    elif item["kind"] == "shell":
        pass                                # skips are per line, in _run_shell
    else:
        skip = skip_reason(item["rel"], item["text"])
        if skip:
            res.update(status="skip", category=skip[0], reason=skip[1])
            return res
    work = tempfile.mkdtemp(prefix="ts_docs_")
    try:
        shutil.copytree(EXAMPLES, os.path.join(work, "examples"))
        if item["kind"] == "example":
            if not item["cmds"]:
                res.update(status="fail", reason="docstring lists no command to run")
                return res
            total, steps = 0.0, []
            for words in item["cmds"]:
                env, argv = to_argv(words)
                rc, out, err, took = run_proc(argv, work, timeout, env)
                total += took
                steps.append({"cmd": " ".join(words), "rc": rc, "seconds": round(took, 1),
                              "tail": (out + err)[-1500:]})
                if rc is None or rc not in (0, 1) or has_traceback(err):
                    break
            res["steps"] = steps
            last = steps[-1]
            bad = last["rc"] is None or last["rc"] not in (0, 1) or has_traceback(last["tail"])
            status = "timeout" if last["rc"] is None else ("fail" if bad else "pass")
            if last["rc"] not in (0, None) and not has_traceback(last["tail"]) and any(
                    h in last["tail"] for h in CUDA_ERRORS):
                status = "gpu"              # stopped up front, saying it needs CUDA
            res.update(status=status, seconds=round(total, 1), rc=last["rc"], tail=last["tail"])
            return res
        if item["kind"] == "shell":
            return _run_shell(item, work, timeout, res)
        cwd = item.get("cwd", work)
        if item["kind"] == "page":
            rc, out, err, took = run_code(item["code"], work, timeout)
            status = "timeout" if rc is None else ("pass" if rc == 0 else "fail")
            res.update(status=status, rc=rc, seconds=round(took, 1), tail=(out + err)[-1500:])
            if status == "fail":
                res["reason"] = "the page's blocks, run in order as one script, fail: " + (
                    (err.strip().splitlines() or ["?"])[-1][:300])
            return res
        if item["kind"] == "notebook":
            path = os.path.join(work, "snippet.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(item["code"])
            rc, out, err, took = run_proc([sys.executable, path], cwd, timeout)
        else:
            rc, out, err, took = run_code(item["code"], work, timeout)
            if rc not in (0, None) and "NameError" in err and item["before"]:
                rc2, out2, err2, took2 = run_code("\n\n".join(item["before"] + [item["code"]]), work,
                                                  timeout)
                res["with_earlier_blocks"] = True
                if rc2 == 0:
                    rc, out, err, took = rc2, out2, err2, took + took2
                else:
                    res["earlier_blocks_tail"] = (out2 + err2)[-800:]
        status = "timeout" if rc is None else ("pass" if rc == 0 else "fail")
        res.update(status=status, rc=rc, seconds=round(took, 1), tail=(out + err)[-1500:])
        if status == "fail" and item["kind"] == "doc":
            grade_sketch(res, item, err, work)
            setup = setup_for(item)
            if res["status"] == "fragment" and setup:
                rc, out, err, took = run_code(setup + "\n" + item["code"], work, timeout)
                res.update(rc=rc, seconds=round(res["seconds"] + took, 1), tail=(out + err)[-1500:])
                if rc == 0:
                    res.update(status="setup",
                               reason=f"runs with a small CPU setup for {res.get('missing')!r}")
                else:
                    last = (last_error_line(err) or "?")[:300]
                    if "BackendUnavailable" in last and "cuda" in last:
                        # the block asks for backends=[..., "cuda"]; refusing that here is right
                        res.update(status="gpu", reason="asks for the cuda backend; with a small CPU "
                                                        "setup it stops only on that: " + last)
                    else:
                        res.update(status="timeout" if rc is None else "fail",
                                   reason="fails with a small CPU setup: " + last)
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


# A shell line that installs or removes packages would change the environment the suite itself runs
# in (a page's ROCm torch wheel once replaced the test box's CPU torch mid suite), so such a line is
# never run: it must be in SKIP with its reason, else the page fails without running it.
INSTALLS = re.compile(r"\b(pip3?|uv\s+pip|conda|mamba|apt(-get)?|brew)\s+(install|uninstall|remove)\b")


def _run_shell(item, work, timeout, res):
    """The command lines of one page, in order, in one directory, each held to its exit code and to
    the output the page shows for it; stops at the first bad one (every bad one with --keep-going)."""
    import importlib.util

    total, steps, skipped, failures = 0.0, [], [], []
    if item.get("setup"):
        rc, out, err, took = run_code(item["setup"], work, timeout)
        total += took
        if rc != 0:
            res.update(status="timeout" if rc is None else "fail", rc=rc, seconds=round(total, 1),
                       reason="the page's setup code fails", tail=(out + err)[-1500:])
            return res
    for lineno, line in item["lines"]:
        why = skip_reason(item["rel"], line)
        mod = shell_needs(item["rel"], line)
        if not why and mod in TOOL_NEEDS:
            what, have = TOOL_NEEDS[mod]
            if not have():
                why = ("tool", f"needs {what}, not found here")
        elif not why and mod and importlib.util.find_spec(mod) is None:
            why = ("extra", f"needs the optional package {mod!r}, not installed here")
        if why:
            skipped.append({"line": lineno, "cmd": line, "category": why[0], "reason": why[1]})
            continue
        want = shell_exit(item["rel"], line)
        if INSTALLS.search(line):
            bad = {"line": lineno, "cmd": line, "tail": "",
                   "why": "installs packages into the environment the checks run in; not run (list it in SKIP)"}
            if KEEP_GOING:
                failures.append(bad)
                continue
            res.update(status="fail", rc=1, seconds=round(total, 1), reason=f"line {lineno}: {line}: {bad['why']}",
                       tail="", steps=steps, skipped=skipped)
            return res
        env, argv = to_argv(shell_words(line, work))
        rc, out, err, took = run_proc(argv, work, timeout, env)
        total += took
        steps.append({"line": lineno, "cmd": line, "rc": rc, "want": want, "seconds": round(took, 1)})
        expected = item.get("expect", {}).get(lineno)
        absent = missing_output(expected, out + "\n" + err) if expected and rc is not None else None
        if expected:
            steps[-1]["output_lines"] = len([w for w in expected if w.strip() not in ("...", "…")])
        if rc is None or rc != want or has_traceback(err) or absent is not None:
            why = "timed out" if rc is None else (f"exits {rc}, the page says {want}" if rc != want
                                                   else "prints a traceback" if has_traceback(err)
                                                   else f"the output the page shows is missing {absent!r}")
            bad = {"line": lineno, "cmd": line, "why": why, "tail": (out + err)[-1500:]}
            if KEEP_GOING:
                failures.append(bad)
                continue
            res.update(status="timeout" if rc is None else "fail", rc=rc, seconds=round(total, 1),
                       reason=f"line {lineno}: {line}: {why}", tail=(out + err)[-1500:], steps=steps,
                       skipped=skipped)
            return res
    if failures:
        res.update(status="fail", rc=1, seconds=round(total, 1), steps=steps, skipped=skipped,
                   reason="; ".join(f"line {b['line']}: {b['cmd']}: {b['why']}" for b in failures),
                   tail="\n".join(f"--- line {b['line']}\n{b['tail']}" for b in failures), failures=failures)
        return res
    if not steps and skipped:
        # every line waits for what this machine lacks: a skip with the first line's reason, not a pass
        res.update(status="skip", category=skipped[0]["category"], seconds=round(total, 1), steps=steps,
                   skipped=skipped, reason=f"every line is skipped; line {skipped[0]['line']}: {skipped[0]['reason']}")
        return res
    res.update(status="pass", rc=0, seconds=round(total, 1), steps=steps, skipped=skipped, tail="")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="run only items whose id contains this text")
    ap.add_argument("--json", help="write every result to this file")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--list", action="store_true", help="list the items and exit")
    ap.add_argument("--keep-going", action="store_true", help="on a shell page, run every line and report each bad one")
    args = ap.parse_args(argv)
    global KEEP_GOING
    KEEP_GOING = args.keep_going
    items = collect(args.only)
    if args.list:
        for it in items:
            print(it["id"], it["kind"])
        print(f"{len(items)} items")
        return 0
    results, counts = [], {}
    for it in items:
        r = run_item(it, args.timeout)
        results.append(r)
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        extra = r.get("reason") or r.get("hint") or ""
        print(f"{r['status']:8} {r.get('seconds', 0):6.1f}s {r['id']}  {extra}".rstrip(), flush=True)
        if r["status"] in ("fail", "timeout"):
            print("    " + r.get("tail", "").strip().replace("\n", "\n    ")[-600:], flush=True)
    print("counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"counts": counts, "results": results}, f, indent=1)
    return 0 if not (counts.get("fail") or counts.get("timeout")) else 1


if __name__ == "__main__":
    sys.exit(main())
