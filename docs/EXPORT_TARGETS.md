# Export targets: what each writes or checks, and which tests run it

Every file format Truestar writes, and every deployed format or foreign runtime it checks, with the
tests that exercise it and the result of those tests on 2026-12-06. A target whose runtime is not
installed skips its tests; the column "here" says whether they ran in the environment below.
`tests/test_export_targets.py::test_matrix_names_real_tests` reads this page and fails when a test
id named here does not exist, or a code named here is not registered.

## Environment of the 2026-12-06 run

Linux x86_64 with a CPU and no GPU (no WebGPU adapter either), Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5.
The optional packages were installed into a separate target directory put on `PYTHONPATH` (their
own numpy copies removed, so the venv's numpy and torch were used): onnx 1.23.2, onnxruntime
1.32.0 (CPU), onnxscript 0.7.2, onnx_ir 1.1.0, ai-edge-litert 2.4.1, executorch 1.6.0 (with
torchao 0.18.0, ruamel.yaml, tabulate, py-cpuinfo), torchvision 0.29.2+cpu, gguf 0.19.0,
llama-cpp-python 0.3.38 (CPU wheel), transformers 5.26.0, jax and jaxlib 0.12.1, flax 0.12.12,
keras 3.16.0. Without them (the plain development venv), the ONNX, LiteRT, ExecuTorch, gguf,
Flax and Keras rows skip; the `.tstar` rows run everywhere.

## Writers (`truestar export`)

| target | writes | tests | here | result 2026-12-06 | refused with |
|---|---|---|---|---|---|
| `.tstar` from a PyTorch module | the verified IR artifact, its evidence and weights in one file | `tests/test_export.py::test_round_trip_is_exact`, `tests/test_export.py::test_disagreeing_program_is_never_written`, `tests/test_export.py::test_torchvision_classifier_exports_and_round_trips`, `tests/test_export_structured.py`, `tests/test_export_targets.py::test_every_tstar_refusal_carries_a_code` | yes | test_export.py 42 passed, 1 skipped (opt_einsum); test_export_structured.py 15 passed | TS2180 arguments, TS2181 capture, TS2182 verification, TS2183 specialized dim, TS2184 written bytes, TS023 not a module |
| `.tstar` from a native model | the same artifact from Truestar's own IR | `tests/test_export_native.py::test_mlp_exports_from_its_own_ir_and_reloads_bitwise`, `tests/test_export_native.py::test_refusals_name_the_problem` | yes | 13 passed, 1 skipped (CUDA) | TS2180, TS2181, TS2182, TS2184 |
| `.tstar` compiled executor and device probe | the artifact run by Truestar kernels; one probe per checked size (`tests/test_export_dims_device.py`, 2026-12-09) | `tests/test_export_device.py`, `tests/test_export_dims_device.py` | yes | 24 passed | TS2182 |
| `--to onnx` | `.onnx` with a symbolic batch, opset 17, 23 or 27, checked in ONNX Runtime | `tests/test_export_deploy.py::test_onnx_written_and_verified_in_onnxruntime`, `tests/test_export03_deploy.py::test_onnx_opset23_keeps_attention_rms_rope`, `tests/test_onnx_band.py`, `tests/test_onnx_cast16.py`, `tests/test_export_targets.py::test_deploy_runtime_without_its_device_is_pending_not_refused` | yes | test_export_deploy.py 21 passed; test_export03_deploy.py 48 passed; test_onnx_band.py 33 passed; test_onnx_cast16.py 12 passed | TS1411, TS1412, TS1414, TS1418, TS1419, TS1781, TS1786; TS1413 when the runtime has no device; TS022 without onnx |
| `--to litert` | `.tflite` with static shapes, checked in the LiteRT Interpreter | `tests/test_export_deploy.py::test_litert_written_and_verified_in_the_interpreter`, `tests/test_export03_deploy.py::test_linear_attention_litert`, `tests/test_hf_export03_deploy.py::test_hf_decoder_litert_loop_and_int32_ids` | yes | included above; test_hf_export03_deploy.py 11 passed | TS1411, TS1412, TS1414, TS1416, TS1418, TS1419 |
| `--to executorch` | `.pte`, checked in the ExecuTorch runtime | `tests/test_export_deploy.py::test_executorch_written_and_verified_in_its_runtime` | yes | 4 passed (in the 21 above) | TS1411, TS1412, TS1414 |
| `--to coreml` | `.mlpackage`, its program decoded and evaluated in float64 | `tests/test_export_deploy.py::test_coreml_written_with_conversion_verdict_and_pending_runtime` | yes (the runtime part needs macOS) | passed; runtime check pending | TS1413 runtime pending off macOS, TS1418 |
| `--to c` | one C99 `.c` file that runs with no Python, every symbolic dim kept, a stored probe for `model --self-check`; compiled and run by the C compiler here, its `-DTS_FLOAT64` build checked against the float64 interpreter | `tests/test_export_c.py::test_written_and_verified_with_its_float64_build`, `tests/test_export_c.py::test_every_symbolic_dim_stays_symbolic_and_runs_at_sizes_never_checked`, `tests/test_export_c.py::test_the_file_checks_itself_on_the_machine_that_compiles_it`, `tests/test_export_c.py::test_a_wrong_lowering_is_refused_by_the_float64_build` | yes (the CPU test machine, gcc 13, 2026-12-09) | passed on the CPU test machine (gcc 13) and on an L4 box (gcc), 0 failed | TS1412, TS1413, TS1414, TS1418, TS504 |

## Checkers of deployed files (`truestar conform`)

| target | checks | tests | here | result 2026-12-06 | refused with |
|---|---|---|---|---|---|
| `.onnx` in `ort:cpu` | the file against float64, conversion or runtime blame, a replayable bundle | `tests/test_conform.py::test_clean_onnx_conforms_and_writes_a_replayable_bundle`, `tests/test_conform.py::test_exporter_decomposition_change_is_a_conversion_fault_at_the_module` | yes | test_conform.py 23 passed, 3 skipped | TS621 unavailable, TS622, TS625, TS636 |
| `.onnx` in `ort:cuda`, `ort:webgpu` | the same, and nodes that left the GPU | `tests/test_conform.py::test_ort_gpu_providers_name_the_node_that_fell_back`, `tests/test_conform.py::test_ort_cuda_tf32_is_reported_as_tf32` | no (no GPU) | skipped | TS621, TS628 |
| `.tflite` in `tflite:interp`, `tflite:ref`, `tflite:cpu` | the file, its delegate partitions, ops outside the delegate | `tests/test_conform.py::test_tflite_cpu_runtimes_conform_on_the_clean_file`, `tests/test_conform.py::test_tflite_ops_outside_the_delegate_are_named` | yes | passed | TS621, TS625, TS628 |
| `.tflite` in `tflite:gpu`, `tflite:gpu-f32` | the GPU accelerator's precision | `tests/test_conform.py::test_tflite_gpu_default_precision_is_float16`, `tests/test_export_targets.py::test_runtime_that_finds_no_device_at_open_is_unavailable_not_divergent` | no (no GPU adapter) | skipped with TS621 | TS621 when LiteRT finds no adapter, TS627 |
| `.pte` in `pte:cpu` | kernels outside the XNNPACK delegate | `tests/test_conform.py::test_pte_names_the_kernels_outside_the_delegate` | yes | passed | TS621, TS628 |
| `.tstar` in `tstar:reference`, `tstar:cpu` | the artifact in Truestar's interpreter or executor | `tests/test_conform.py::test_tsx_reference_executor_conforms` | yes | passed | TS621, TS636 |
| Core ML saved runs | placement and precision of 32 runs collected on a Mac | `tests/test_conform_coreml.py::test_verdicts_and_placement`, `tests/test_conform_coreml.py::test_collect_on_a_mac` | partly (the collect step needs macOS) | 5 passed, 1 skipped | TS1160 to TS1168 |
| Qualcomm AI Hub saved runs | int8 and float runs against float64 and the Hexagon model | `tests/test_qaihub.py::test_int8_onnx_matches_intended_arithmetic`, `tests/test_qaihub.py::test_int8_tflite_runs_the_battery_with_per_channel_weights` | yes | 12 passed | TS922 to TS928 |
| TPU saved runs | the battery against float64 | `tests/test_conform_tpu.py::test_clean_outputs_pass` | yes | 27 passed | TS902, TS905 |
| vLLM and SGLang result dirs | served numbers against float64 and against themselves | `tests/test_conform_serving.py` | yes (the real engines need a GPU) | 15 passed, 2 skipped | TS1320 to TS1329 |

## Foreign engines and stacks (`truestar port`, `truestar check --backends`)

| target | checks | tests | here | result 2026-12-06 | refused with |
|---|---|---|---|---|---|
| `gguf:` in llama.cpp (Python binding) | a GGUF file in llama.cpp against the PyTorch model, blame per node | `tests/test_engine_port.py::test_clean_ports_report_clean`, `tests/test_engine_port.py::test_hugging_face_llama_is_clean` | yes | 39 passed | TS640 to TS651 |
| llama.cpp driver build | the same through a compiled driver | `tests/test_conform_llamacpp.py::test_faithful_engine_conforms`, `tests/test_conform_llamacpp.py::test_real_llama_cpp` | partly (no llama.cpp build) | 14 passed, 1 skipped | TS1310 to TS1319 |
| Flax NNX and Keras 3 ports | a port in another framework, per module | `tests/test_xport.py::test_correct_flax_port_is_clean`, `tests/test_xport.py::test_a_bug_on_one_keras_backend_is_named_with_the_backend` | yes | 11 passed | TS652 to TS658 |
| `ort:cpu`, `ort:cuda` stacks | the model exported by torch.onnx and run in ONNX Runtime | `tests/test_stacks.py::test_ort_cpu_exporter_fault_named_at_module_and_op`, `tests/test_stacks.py::test_ort_cuda_silent_cpu_fallback_reported` | `ort:cpu` yes, `ort:cuda` no | 11 passed, 6 skipped (CUDA, TensorRT) | TS400 to TS403 |
| `trt:fp32`, `trt:fp16` stacks | TensorRT builds of the ONNX export | `tests/test_stacks.py::test_trt_fp32_precision_fault_named` | no (no TensorRT, no GPU) | skipped | TS401 |

## What the 2026-12-06 run changed

* A runtime that loads but finds no device when it opens the file (LiteRT's GPU accelerator with
  no WebGPU adapter) was a failure (TS636) and made a default `truestar conform model.py
  model.tflite` report `divergent` on a CPU machine. It is now unavailable (TS621), skipped in a
  default run, and a deploy export with that runtime is written with its check pending (TS1413)
  instead of refused (TS1414).
* LiteRT writes its log to descriptor 2. The capture now redirects that descriptor even when
  `sys.stderr` is another file (a test runner's capture), so the no adapter line is read.
* A `.tstar` export refusal printed `error: ...` with no code. Each now carries one of TS2180 to
  TS2184 (`ExportError.code`, and `error: TS2181: ...` on stderr, exit 1).
* Test fixes found by running with the packages installed: the ResNet18 deploy cases skip without
  torchvision, the ONNX Runtime CUDA probe test skips without onnxscript, the Flax test model uses
  `nnx.List` (flax 0.12), the llama test reads `rope_theta` from `rope_parameters` (transformers
  5), and CLI child processes keep the caller's `PYTHONPATH`.
