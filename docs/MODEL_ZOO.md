# Model zoo: the model families with a passing test

Every row of the table below is a model family that Truestar runs, either imported from PyTorch
(`truestar.ir.import_module`, through `torch.export`) or written natively (`truestar.nn`,
`@truestar.native`), and checked against a float64 reference by the tests named in the row. A
family is listed here when those tests passed in the run given in the row; a family whose tests
skip for a missing dependency is in [Not run here](#not-run-here) with the dependency named.
`tests/test_model_zoo_doc.py` keeps the page honest: every test id in both tables must exist, and
where the row's dependency is installed, pytest must collect the exact parametrized id; every
family of a registry in the second table is either listed there or named by a test id here.

**The run (2026-12-06).** The shared CPU test box: Linux x86_64, 64 vCPU, Python 3.12.3, torch
2.15.0+cpu, torchvision 0.29.2, numba 0.68.1, NumPy 2.5.4; transformers, diffusers and onnx not
installed. Random weights everywhere (nothing downloaded), batch norm statistics randomized so a
normalization bug cannot hide behind the identity. Result: 94 passed, 6 skipped (5 for transformers,
1 empty parameter set: no known vision gap is installed), 0 failed, in 139 s at 14 workers. The
transformers and diffusers files skipped at import (7 files, listed below).

**The transformers 5.25 run (2026-12-06).** The rows marked "local box" ran on a 32 vCPU Linux
x86_64 box with the same torch, numba and NumPy plus transformers 5.25.1:
`tests/test_hf_families.py`, 14 passed, 1 skipped (an empty parameter set: no family has a CPU
compile gap), in 44 s at 2 workers. The CPU test box has no transformers, so these ids skip there.
The Muse Spark composite with its vision and audio towers has no row: its import is refused with
TS2162 (`aten.repeat_interleave.self_Tensor` and `aten.unique_consecutive.default` have no
lowering), and its family test asserts that refusal.

```
PYTHONPATH=src python -m pytest -q -rA tests/test_ir.py::test_model_matches_pytorch_float64 \
  tests/test_export.py::test_torchvision_classifier_exports_and_round_trips \
  tests/test_export.py::test_googlenet_exports_with_an_input_dependent_check \
  tests/test_autodiff.py::test_model_gradients_match_torch_autograd \
  tests/test_compiler.py::test_resnet18_matches_float64 tests/test_compiler.py::test_mlp_matches_float64 \
  tests/test_compiler.py::test_transformer_encoder_layer_matches_float64 tests/test_vision_models.py \
  tests/test_dynamic_rnn.py tests/test_moe.py::test_import_lowers_the_block_and_matches_float64 \
  tests/test_moe.py::test_ir_gradients_match_eager_float64 \
  tests/test_moe.py::test_compiled_cpu_program_matches_float64_forward_and_backward \
  tests/test_examples.py::test_nn_mlp_trains_like_pytorch \
  tests/test_examples.py::test_nn_cnn_trains_like_pytorch_with_batch_norm_state \
  tests/test_examples.py::test_nn_gpt_trains_like_pytorch_and_decodes_with_one_compile \
  tests/test_examples.py::test_llama_kv_decode_runs tests/test_examples.py::test_llama_paged_decode_runs \
  tests/test_train_ir.py::test_resnet18_training_steps_match_torch \
  tests/test_gradcheck.py::test_clean_models_report_clean
```

What the checks in the "verified" column mean, with the bar each test asserts:

* **IR float64**: the imported program run by the float64 reference interpreter against the
  PyTorch model in float64, relative error below 1e-10 (`test_ir`: the export graph and the core
  ATen form; `test_vision_models`: float32 casts kept exact).
* **gradients**: `truestar.ir.grad` of the imported program against `torch.autograd`, both
  float64, for the input and every trainable weight, bar 1e-10 (`test_moe`: 1e-12).
* **compiled CPU**: the program compiled to Truestar CPU kernels (numba), checked against the
  float64 reference on its first call, no float64 fallback; `test_compiler` bars 2e-4 (float32)
  and 3e-2 (float16) against PyTorch float64 at several batch sizes, `test_vision_models` 1e-3
  against PyTorch float32.
* **export**: `truestar.export` checks the program against PyTorch at two batch sizes before it writes a
  `.tstar` artifact (bar 1e-12 asserted on the evidence), refusing otherwise, and the loaded artifact agrees with the float32 model
  within 1e-5 (GoogLeNet 1e-4).
* **grad_check clean**: `truestar.grad_check` on the model in float32 and bfloat16 reports no
  divergent layer (no false alarm), with at least 3 layers replayed.
* **native training**: the native model and a torch.nn model with the same weights train side by
  side in float64; the loss curves agree within 1e-9.

## Tested

| family | example model | path | needs | verified | test ids | result |
|---|---|---|---|---|---|---|
| MLP | `nn.Sequential` of Linear, GELU, ReLU, Softmax; a two layer MLP | import | none | gradients; compiled CPU float32 and float16; grad_check clean | `tests/test_autodiff.py::test_model_gradients_match_torch_autograd[mlp-export_graph]`<br>`tests/test_autodiff.py::test_model_gradients_match_torch_autograd[mlp-core_aten]`<br>`tests/test_compiler.py::test_mlp_matches_float64[cpu-float32]`<br>`tests/test_compiler.py::test_mlp_matches_float64[cpu-float16]`<br>`tests/test_gradcheck.py::test_clean_models_report_clean[mlp-dtype0]`<br>`tests/test_gradcheck.py::test_clean_models_report_clean[mlp-dtype1]` | passed 2026-12-06, CPU box |
| Transformer encoder | `nn.TransformerEncoderLayer(32, 4, 64)`, ReLU post norm and GELU pre norm; a two layer `nn.TransformerEncoder` | import | none | IR float64; gradients; compiled CPU float32 and float16; grad_check clean | `tests/test_ir.py::test_model_matches_pytorch_float64[encoder_layer_relu-export_ir]`<br>`tests/test_ir.py::test_model_matches_pytorch_float64[encoder_layer_gelu_prenorm-core_aten]`<br>`tests/test_ir.py::test_model_matches_pytorch_float64[encoder_two_layers-export_ir]`<br>`tests/test_autodiff.py::test_model_gradients_match_torch_autograd[encoder_layer_relu-export_graph]`<br>`tests/test_autodiff.py::test_model_gradients_match_torch_autograd[encoder_layer_gelu_prenorm-core_aten]`<br>`tests/test_compiler.py::test_transformer_encoder_layer_matches_float64[relu_post-cpu-float32]`<br>`tests/test_compiler.py::test_transformer_encoder_layer_matches_float64[gelu_pre-cpu-float16]`<br>`tests/test_gradcheck.py::test_clean_models_report_clean[encoder_layer-dtype0]` | passed 2026-12-06, CPU box |
| ResNet | torchvision `resnet18` | import | torchvision | IR float64; export; gradients; compiled CPU float32 with no library kernel; 3 training steps against torch in float64 within 1e-11; grad_check clean | `tests/test_ir.py::test_model_matches_pytorch_float64[resnet18-export_ir]`<br>`tests/test_ir.py::test_model_matches_pytorch_float64[resnet18-core_aten]`<br>`tests/test_export.py::test_torchvision_classifier_exports_and_round_trips[resnet18]`<br>`tests/test_autodiff.py::test_model_gradients_match_torch_autograd[resnet18-export_graph]`<br>`tests/test_compiler.py::test_resnet18_matches_float64[cpu-float32]`<br>`tests/test_train_ir.py::test_resnet18_training_steps_match_torch`<br>`tests/test_gradcheck.py::test_clean_models_report_clean[resnet18-dtype1]` | passed 2026-12-06, CPU box |
| MobileNet V2 | torchvision `mobilenet_v2` | import | torchvision | IR float64; export | `tests/test_ir.py::test_model_matches_pytorch_float64[mobilenet_v2-export_ir]`<br>`tests/test_ir.py::test_model_matches_pytorch_float64[mobilenet_v2-core_aten]`<br>`tests/test_export.py::test_torchvision_classifier_exports_and_round_trips[mobilenet_v2]` | passed 2026-12-06, CPU box |
| MobileNet V3 | torchvision `mobilenet_v3_small` | import | torchvision | IR float64; export; gradients | `tests/test_ir.py::test_model_matches_pytorch_float64[mobilenet_v3_small-export_ir]`<br>`tests/test_export.py::test_torchvision_classifier_exports_and_round_trips[mobilenet_v3_small]`<br>`tests/test_autodiff.py::test_model_gradients_match_torch_autograd[mobilenet_v3_small-core_aten]` | passed 2026-12-06, CPU box |
| EfficientNet | torchvision `efficientnet_b0` | import | torchvision | export | `tests/test_export.py::test_torchvision_classifier_exports_and_round_trips[efficientnet_b0]` | passed 2026-12-06, CPU box |
| SqueezeNet | torchvision `squeezenet1_1` | import | torchvision | export | `tests/test_export.py::test_torchvision_classifier_exports_and_round_trips[squeezenet1_1]` | passed 2026-12-06, CPU box |
| MnasNet | torchvision `mnasnet0_5` | import | torchvision | export | `tests/test_export.py::test_torchvision_classifier_exports_and_round_trips[mnasnet0_5]` | passed 2026-12-06, CPU box |
| GoogLeNet | torchvision `googlenet`, batch norm statistics measured on random inputs | import | torchvision | export with no warning | `tests/test_export.py::test_googlenet_exports_with_an_input_dependent_check` | passed 2026-12-06, CPU box |
| FCN segmentation | torchvision `fcn_resnet50` at 64 x 64 | import | torchvision | IR float64; compiled CPU float32; gradients | `tests/test_vision_models.py::test_import_matches_pytorch_float64[fcn_resnet50]`<br>`tests/test_vision_models.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback[fcn_resnet50]`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd[fcn_resnet50]` | passed 2026-12-06, CPU box |
| DeepLabV3 segmentation | torchvision `deeplabv3_mobilenet_v3_large` | import | torchvision | IR float64; compiled CPU float32; gradients | `tests/test_vision_models.py::test_import_matches_pytorch_float64[deeplabv3_mobilenet]`<br>`tests/test_vision_models.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback[deeplabv3_mobilenet]`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd[deeplabv3_mobilenet]` | passed 2026-12-06, CPU box |
| Faster R-CNN (dense part, RoI heads) | torchvision `fasterrcnn_mobilenet_v3_large_fpn`: backbone, FPN and RPN head; box head and predictor | import | torchvision | IR float64; compiled CPU float32; gradients | `tests/test_vision_models.py::test_import_matches_pytorch_float64[fasterrcnn_mobilenet_dense]`<br>`tests/test_vision_models.py::test_import_matches_pytorch_float64[fasterrcnn_mobilenet_roi]`<br>`tests/test_vision_models.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback[fasterrcnn_mobilenet_dense]`<br>`tests/test_vision_models.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback[fasterrcnn_mobilenet_roi]`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd[fasterrcnn_mobilenet_dense]`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd[fasterrcnn_mobilenet_roi]` | passed 2026-12-06, CPU box |
| RetinaNet (dense part) | torchvision `retinanet_resnet50_fpn`: backbone, FPN, class and box heads | import | torchvision | IR float64; compiled CPU float32; gradients | `tests/test_vision_models.py::test_import_matches_pytorch_float64[retinanet_dense]`<br>`tests/test_vision_models.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback[retinanet_dense]`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd[retinanet_dense]` | passed 2026-12-06, CPU box |
| Mask R-CNN (dense part, RoI heads) | torchvision `maskrcnn_resnet50_fpn`: backbone, FPN and RPN head; box and mask heads | import | torchvision | IR float64; compiled CPU float32; gradients | `tests/test_vision_models.py::test_import_matches_pytorch_float64[maskrcnn_dense]`<br>`tests/test_vision_models.py::test_import_matches_pytorch_float64[maskrcnn_roi]`<br>`tests/test_vision_models.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback[maskrcnn_dense]`<br>`tests/test_vision_models.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback[maskrcnn_roi]`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd[maskrcnn_dense]`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd[maskrcnn_roi]` | passed 2026-12-06, CPU box |
| Recurrent (LSTM, GRU, RNN) | `nn.LSTM(8, 16)`, a 2 layer bidirectional `nn.GRU`, `nn.RNN` with ReLU, LSTMs with `proj_size` | import | none | one compiled loop for every length 2 to 64, bitwise equal to the fixed length program at 6 lengths and within 1e-4 of PyTorch float64; the unrolled projection LSTM within 1e-12 in float64 | `tests/test_dynamic_rnn.py::test_one_loop_for_every_length_bitwise_static[lstm-cpu]`<br>`tests/test_dynamic_rnn.py::test_one_loop_for_every_length_bitwise_static[gru_2_layers_bidirectional-cpu]`<br>`tests/test_dynamic_rnn.py::test_one_loop_for_every_length_bitwise_static[rnn_relu-cpu]`<br>`tests/test_dynamic_rnn.py::test_one_loop_for_every_length_bitwise_static[lstm_proj_2_layers_bidirectional-cpu]`<br>`tests/test_dynamic_rnn.py::test_one_loop_for_every_length_bitwise_static[lstm_proj_no_bias-cpu]`<br>`tests/test_dynamic_rnn.py::test_fixed_length_projection_matches_torch` | passed 2026-12-06, CPU box |
| Mixture of experts | a torch.nn block with a softmax top 2 of 4 router and SwiGLU experts in the transformers 5 layout (`tests/test_moe.py` `TinyMoeModel`) | import | none | IR float64 within 1e-13 (lowered to the routed experts op); gradients; compiled CPU float32 backward within 1e-4 of float64 | `tests/test_moe.py::test_import_lowers_the_block_and_matches_float64`<br>`tests/test_moe.py::test_ir_gradients_match_eager_float64`<br>`tests/test_moe.py::test_compiled_cpu_program_matches_float64_forward_and_backward` | passed 2026-12-06, CPU box |
| MLP (native) | `examples/nn_mlp.py`: an MLP classifier, AdamW with warmup and cosine decay | native | none | native training | `tests/test_examples.py::test_nn_mlp_trains_like_pytorch` | passed 2026-12-06, CPU box |
| CNN (native) | `examples/nn_cnn.py`: conv, batch norm, pooling, linear; running statistics as explicit state | native | none | native training; final running variances within 1e-9 | `tests/test_examples.py::test_nn_cnn_trains_like_pytorch_with_batch_norm_state` | passed 2026-12-06, CPU box |
| GPT (native) | `examples/nn_gpt.py`: 2 pre norm blocks, causal attention, GELU MLP, character level | native | none | native training; greedy decode through the KV cache equals full recomputation, 1 compile for the prompt and 15 steps | `tests/test_examples.py::test_nn_gpt_trains_like_pytorch_and_decodes_with_one_compile` | passed 2026-12-06, CPU box |
| Llama style decoder (native) | `examples/llama_kv_decode.py`: RMSNorm, rotary positions, grouped query attention, SwiGLU, tied head | native | none | 16 greedy steps through the KV cache give the torch.nn model's tokens, logits within 1e-12 of its float64 full recomputation, no compile during the calls | `tests/test_examples.py::test_llama_kv_decode_runs` | passed 2026-12-06, CPU box |
| Llama style decoder, paged KV cache | `examples/llama_paged_decode.py`: the torch.nn Llama decode step with a block table, imported | import | none | tokens equal and logits bitwise equal to the dense cache step | `tests/test_examples.py::test_llama_paged_decode_runs` | passed 2026-12-06, CPU box |
| Ergo | Amazon Ergo 1.0, `ErgoForCausalLM` (tiny random config, `testing_hf._ergo`) | import | transformers 5.25 | IR float64 (1e-10); float64 program same bits twice; CPU float32 compile within 1e-4, no fallback, same bits twice | `tests/test_hf_families.py::test_family_imports_matches_float64_and_repeats_bitwise_on_cpu[ergo]` | passed 2026-12-06, local box, transformers 5.25.1 |
| Beam | Reflection Beam, `BeamForCausalLM` | import | transformers 5.25 | IR float64 (1e-10); float64 program same bits twice; compiled CPU float32 against float64 (1e-4), same bits twice; no fallback | `tests/test_hf_families.py::test_family_imports_matches_float64_and_repeats_bitwise_on_cpu[beam]` | passed 2026-12-06, local box, transformers 5.25.1 |
| LFM3 | Liquid LFM3, `Lfm3ForCausalLM` | import | transformers 5.23 | IR float64 (1e-10); float64 program same bits twice; compiled CPU float32 against float64 (1e-4), same bits twice; no fallback | `tests/test_hf_families.py::test_family_imports_matches_float64_and_repeats_bitwise_on_cpu[lfm3]` | passed 2026-12-06, local box, transformers 5.25.1 |
| Kolibri 1.1 | Aleph Alpha Kolibri 1.1, `Kolibri1_1ForCausalLM` (traced import, a ProgramChain) | import | transformers 5.25 | IR float64 (1e-10); float64 program same bits twice; compiled CPU float32 against float64 (1e-4), same bits twice; no CPU fallback since 2026-12-16 (flip and require run as exact device steps, the casts to float8_e4m3fn as the kernel op `rnd_float8_e4m3fn`) | `tests/test_hf_families.py::test_family_imports_matches_float64_and_repeats_bitwise_on_cpu[kolibri1_1]` | passed 2026-12-06, local box, transformers 5.25.1 |
| Mistral Large 4 (text) | `MistralLarge4TextModel` | import | transformers 5.22 | IR float64 (1e-10); float64 program same bits twice; compiled CPU float32 against float64 (1e-4), same bits twice; no fallback | `tests/test_hf_families.py::test_family_imports_matches_float64_and_repeats_bitwise_on_cpu[mistral_large4]` | passed 2026-12-06, local box, transformers 5.25.1 |
| Mistral Large 4 (with vision) | `MistralLarge4ForConditionalGeneration` with a Pixtral vision tower, 4 image tokens per row | import | transformers 5.22 | IR float64 (1e-10); float64 program same bits twice; compiled CPU float32 against float64 (1e-4), same bits twice; no CPU fallback (the image token count check runs as an exact device step since 2026-12-16); fixed batch | `tests/test_hf_families.py::test_family_imports_matches_float64_and_repeats_bitwise_on_cpu[mistral_large4_full]` | passed 2026-12-06, local box, transformers 5.25.1 |
| Muse Spark (text) | Meta Muse Spark, `MuseSparkTextModel` | import | transformers 5.25 | IR float64 (1e-10); float64 program same bits twice; compiled CPU float32 against float64 (1e-4), same bits twice; no fallback | `tests/test_hf_families.py::test_family_imports_matches_float64_and_repeats_bitwise_on_cpu[muse_spark]` | passed 2026-12-06, local box, transformers 5.25.1 |

Refused, by test: the full torchvision detectors in eval mode (Faster R-CNN, RetinaNet, Mask
R-CNN) select boxes by data dependent sizes and are refused with TS1260 before `torch.export`
(`ir.import_traced` imports them with the example's box counts checked, `tests/test_detectors_traced.py`),
naming the dense part to import instead (`tests/test_vision_models.py`
`test_full_detectors_are_refused_by_name`, `tests/test_vision_ops.py`
`test_detector_modules_are_refused_by_name`, both passed in the run above).

## Not run here

These families have tests, but the tests need a library the CPU test box does not have, so they
skipped there on 2026-12-06 (`pytest.importorskip` at import: 7 files skipped in 3 s). They are not
in the table above. Their earlier dated measurements are in [MODEL_COVERAGE.md](MODEL_COVERAGE.md)
and [MODELS.md](MODELS.md); a family moves to the table above once its tests pass in a dated run.
`tests/test_lora.py` (LoRA on the native Llama against the transformers Llama in float64) and
`tests/test_hf_anchored.py` (state space and Gated DeltaNet decoders against the transformers cache)
skip for transformers as well.

| registry | families | test ids | needs |
|---|---|---|---|
| `truestar.testing_hf.MODELS` | `llama` `mistral` `qwen2` `gpt2` `bert` `vit` `t5_encoder` `whisper` `clip_text` `clip_vision` `deit` `swin` `convnext` `mobilevit` `mamba` | `tests/test_hf_models.py::test_import_matches_pytorch_float64_at_two_batch_sizes`<br>`tests/test_hf_models.py::test_export_writes_a_verified_artifact_that_runs`<br>`tests/test_hf_models.py::test_one_training_step_gradient_matches_torch_autograd` | transformers |
| `truestar.testing_hf.MODELS_2026` | `gemma2` `gemma3` `gemma3n` `gemma4` `qwen3` `phi4_mini` `smollm3` `olmo2` `olmo3` `granite` `cohere2` `glm4` `ernie4_5` `exaone4` `seed_oss` `apertus` `arcee` `ministral3` `hunyuan_dense` `lfm2` `bitnet` `siglip_vision` `siglip2_vision` `dinov3_vit` `aimv2_vision` `smolvlm_vision` `pixtral_vision` `convnextv2` | `tests/test_hf_models.py::test_import_matches_pytorch_float64_at_two_batch_sizes`<br>`tests/test_hf_models.py::test_per_image_vision_encoders_compile_on_the_cpu_with_no_fallback`<br>`tests/test_hf_models.py::test_current_families_are_all_measured` | transformers (5.24 knows all 28) |
| `truestar.testing_hf.LOWERED_2026` | `mamba2` `falcon_h1` `qwen3_5` `qwen3_5_moe` `bamba` `zamba2` | `tests/test_hf_models.py::test_lowered_family_has_one_linear_attention_op_per_layer_and_compiles_on_cpu`<br>`tests/test_hf_cache.py::test_prefill_and_step_programs_match_transformers_cached_forward_in_float64` | transformers 5.x |
| `truestar.testing_hf.IMPORTED_2026` | `gpt_oss` `qwen3_next` `llama4_text` `llama4_text_top2` `kimi_linear` `deepseek_v32` `glm_moe_dsa` `kimi_linear_groups` `nemotron_h` `nemotron_h_latent` `deepseek_v4` `glm5_next` `qwen4_exp` | `tests/test_hf_models.py::test_formerly_refused_family_compiles_on_cpu_with_no_fallback`<br>`tests/test_hf_models.py::test_import_matches_pytorch_float64_at_two_batch_sizes` | transformers |
| `truestar.testing_hf.MOE_2026` | `mixtral` `qwen3_moe` `olmoe` `deepseek_v3` `deepseek_v32` `glm_moe_dsa` `deepseek_v3_groups` | `tests/test_moe.py::test_transformers_families_import_and_match_float64`<br>`tests/test_dsa_indexer.py::test_the_families_import_and_match_float64` | transformers 5.x (stacked experts) |
| `truestar.testing_hf_text.MODELS_TEXT` | `t5` `bart` `marian` `bert_embed` `roberta_embed` `xlm_roberta_embed` `distilbert_embed` `modernbert_embed` `deberta_v3_embed` `wav2vec2` `hubert` `whisper_decode` `qwen2_vl` `qwen2_5_vl` `qwen3_vl` `llava` `llava_next` `gemma3_vlm` `idefics2` `idefics3` `smolvlm` | `tests/test_hf_text.py::test_import_matches_pytorch_float64`<br>`tests/test_hf_text.py::test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback`<br>`tests/test_hf_text.py::test_one_training_step_gradient_matches_torch_autograd` | transformers 5.x |
| `truestar.testing_vision.GEN` | `sd_unet` `sdxl_unet` `dit` `flux` `vae_encode` `vae_decode` `ddim_step` `euler_step` | `tests/test_vision_models.py::test_import_matches_pytorch_float64`<br>`tests/test_vision_models.py::test_known_gaps_still_fail_as_documented` | diffusers (`flux`: 0.30 or later; `euler_step` is a documented gap) |
| `truestar.testing_vision.VISION` | `detr` `sam` (the other 7 are in the table above) | `tests/test_vision_models.py::test_import_matches_pytorch_float64`<br>`tests/test_vision_models.py::test_one_training_step_gradient_matches_torch_autograd` | transformers (`sam`: 5.0 or later) |
| `truestar.testing_video.VIDEO_FLOW_MODELS` | `wan21_t2v` `wan22_ti2v` `ltx_video` | `tests/test_video_flow_import.py::test_video_flow_imports_and_matches_pytorch_float64`<br>`tests/test_video_flow_import.py::test_video_flow_training_step_gradients_match_torch_autograd` | diffusers |
| `truestar.testing_real.CHECKPOINTS` | `minilm` `bge_small` `cross_encoder` `mpnet` | `tests/test_real_checkpoints.py::test_one_program_serves_every_batch_and_length_and_equals_pytorch_float64` | transformers, and the checkpoint in the local Hugging Face cache (never downloaded by the test) |
| `tests/test_models_native.py:ALL` | `llama` `llama_tied` `mistral` `qwen2` `qwen3` `phi3` `gemma2` `gemma3` `qwen2_yarn` `phi3_longrope` `mixtral` `qwen2_moe` `qwen3_moe` `olmoe` `deepseek_v3` `deepseek_v3_plain` | `tests/test_models_native.py::test_native_logits_match_transformers_float64`<br>`tests/test_models_native.py::test_native_decode_steps_match_the_full_forward` | transformers (the reference; `truestar.models` itself reads the folder without it) |

To run a row of this table, install its dependency and run the named test file, for example
`pip install transformers` then `PYTHONPATH=src python -m pytest -q tests/test_hf_models.py`.
