# Dtype support

Dated 2026-12-06. Which torch dtypes each path of Truestar computes with, which it refuses and with
what error, and the tests that hold each row. Written from the code (`frontend/types.py`
`NATIVE_DTYPES`, `ir/reference.py`, `compiler/executor.py`, `ir/serialize.py` `_DTYPES`,
`ir/importer.py`, `quant/formats.py`) and kept honest by `tests/test_dtypes.py`
`::test_dtypes_doc_names_existing_tests`, which fails when a test id below no longer exists.

The per op dtype rules (result dtype, promotion, which ops refuse an integer input) are in
[SEMANTICS.md](SEMANTICS.md); this page is the dtype by path view.

## Paths

* **reference**: a `@truestar.native` function on the float64 reference interpreter (the default
  executor). Every float is computed in float64; integers and bool stay in their dtype.
* **CPU compiled**: `CompiledExecutor("cpu", P)` with P = float32, float16 or bfloat16. Float inputs
  of another dtype are converted to P at the call; integer and bool work runs exactly through torch
  integer arithmetic (`INT_DEVICE_OPS`, `BOOL_ARITH_OPS` in `compiler/lower.py`).
* **export**: `truestar export` and `ir.serialize.dumps`, the `.tstar` format.
* **importer**: `ir.import_module` and `ir.import_exported` of a PyTorch module.
* **quant and range**: `truestar.quant` weight formats, `truestar range` targets.

## Matrix

S: supported. R: refused with the named error. n/a: the path has no use for the dtype.

| dtype | reference | CPU compiled | export | importer | quant and range |
|---|---|---|---|---|---|
| float64 | S | S as an input (converted to P); as P refused, TS1823 | S | S | S as a source weight |
| float32 | S | S | S | S | S as a source weight; range reference |
| float16 | S | S (P = float16) | S | S | S, range target fp16 |
| bfloat16 | S | S (P = bfloat16) | S | S | S, range target bf16 |
| float8 e4m3fn, e5m2 | S: inputs widen exactly, `ops.cast` rounds to the grid (e4m3fn: a finite value past it saturates to +-448 on every torch, +-inf and NaN give NaN); R: FrontendShapeError next to another float dtype (torch defines no promotion) | S, computed in P | S (`f8e4m3fn`, `f8e5m2`, one byte per value, format version 3; a reader before 0.5 refuses the file by its version) | S | S: quant fp8 specs, range targets fp8-e4m3 and fp8-e5m2 |
| float8 e4m3fnuz, e5m2fnuz | S (accepted as float8 above) | S, computed in P | R: SerializeError | S | S: tables in `truestar.quant.fp8variant`; range target R: "unknown target" |
| int64, int32, int16, int8, uint8 | S | S, exact | S | S | int8 and uint8 S as code storage |
| bool | S | S, bool arithmetic stays bool | S | S | n/a |
| complex64, complex128 | R: TS2190 | R: TS2190 | R: SerializeError | S in the pair layout (real and imaginary as a trailing dim of 2) | R: TS2192 (quantize_weight, kvquant.quantize) |
| uint16, uint32, uint64 | R: TS2190 | R: TS2190 | R: SerializeError | R: TS2190 | n/a |
| qint8, quint8 (torch quantized) | R: TS2190 | R: TS2190 | n/a | n/a | n/a |
| truestar int8, int4, fp8 weights | n/a | S (quant linear) | n/a | n/a | S |
| unknown name (`"f8"`, `"c64"`) | R: TS2191 | R: TS2191 | n/a | n/a | n/a |

A dtype name that Truestar does not know is refused with TS2191 where it appears (a `Tensor[...]`
item, the `dtype=` of `ops.cast`, `ops.arange` or a random draw) instead of being read as a
symbolic dim named `f8`. The names are `f64`, `f32`, `f16`, `bf16`, `i64`, `i32`, `i16`, `i8`,
`u8`, `bool`, the long torch names (`float64`, `int8`, `uint8`, ...) and any `torch.dtype`
attribute name (`"float8_e4m3fn"`).

## Tests per row

| row | tests |
|---|---|
| float64, float32 | `tests/conformance/test_sem_general.py::test_reference_returns_float64_and_keeps_integers`, `tests/conformance/test_sem_general.py::test_executor_precisions`, `tests/test_compiler.py::test_mlp_matches_float64`, `tests/test_export.py::test_round_trip_is_exact`, `tests/test_dtypes.py::test_importer_keeps_float_int32_and_bool_dtypes` |
| float16, bfloat16 | `tests/conformance/test_sem_elementwise.py::test_cast_to_16bit_rounds_to_nearest_even`, `tests/conformance/test_sem_elementwise.py::test_16bit_executors_round_basic_ops_once`, `tests/test_export.py::test_every_attribute_type_round_trips`, `tests/test_dtypes.py::test_importer_keeps_float_int32_and_bool_dtypes`, `tests/test_rangecheck.py::test_gemma_on_the_neural_engine_and_in_bfloat16` |
| float8 | `tests/test_dtypes.py::test_float8_inputs_widen_exactly_and_a_cast_rounds_to_the_grid`, `tests/test_dtypes.py::test_cast_to_float8_rounds_to_its_grid`, `tests/test_dtypes.py::test_float8_e4m3fn_cast_saturates_finite_values_on_every_torch`, `tests/test_dtypes.py::test_export_refuses_a_dtype_without_an_encoding`, `tests/test_dtypes.py::test_float8_weights_inputs_and_casts_round_trip_an_artifact_bit_for_bit`, `tests/test_dtypes.py::test_only_a_float8_artifact_is_format_version_3_and_a_0_4_reader_refuses_it`, `tests/test_dtypes.py::test_importer_takes_float8_inputs`, `tests/test_dtypes.py::test_float8_next_to_another_float_is_a_shape_error_not_a_raw_torch_error`, `tests/test_quant.py::test_fp8_tables_and_rounding_match_torch_casts`, `tests/test_lowp.py::test_fnuz_tables_match_torch`, `tests/test_rangecheck.py::test_formats_and_twin_rounding` |
| integers | `tests/conformance/test_sem_elementwise.py::test_tensor_tensor_promotion`, `tests/conformance/test_sem_elementwise.py::test_python_scalar_typing`, `tests/conformance/test_sem_elementwise.py::test_cast_out_of_range_is_the_range_minimum`, `tests/conformance/test_sem_elementwise.py::test_cpu_integer_operands_become_float32`, `tests/conformance/test_sem_elementwise.py::test_float_unary_of_integers_is_float32`, `tests/conformance/test_sem_elementwise.py::test_invert_int_is_bitwise_not`, `tests/conformance/test_sem_elementwise.py::test_clamp_integer_by_float_bound_promotes`, `tests/conformance/test_sem_reductions.py::test_sum_small_int_and_bool_promote_to_int64`, `tests/conformance/test_sem_reductions.py::test_cpu_int32_sum_accumulates_in_int64`, `tests/conformance/test_sem_reductions.py::test_softmax_and_norms_refuse_integer_input`, `tests/test_dtypes.py::test_long_dtype_names_and_float8_are_accepted`, `tests/test_compiler.py::test_integer_tensor_work_is_listed_not_hidden` |
| bool | `tests/conformance/test_sem_elementwise.py::test_relu_dtypes`, `tests/conformance/test_sem_elementwise.py::test_abs_of_bool_is_refused_at_trace`, `tests/conformance/test_sem_elementwise.py::test_invert_bool_is_logical_not`, `tests/test_dtypes.py::test_bool_arithmetic_stays_bool_on_the_compiled_cpu_executor` |
| complex | `tests/test_dtypes.py::test_annotation_refuses_a_dtype_native_functions_do_not_compute_with`, `tests/test_dtypes.py::test_cast_to_complex_is_refused_not_truncated`, `tests/test_dtypes.py::test_cast_and_random_dtype_names_are_checked`, `tests/test_dtypes.py::test_quantize_weight_refuses_a_weight_that_is_not_real_float`, `tests/test_dtypes.py::test_kv_quantize_refuses_a_cache_that_is_not_real_float`, `tests/test_fft.py::test_import_matches_torch_float64`, `tests/test_fft.py::test_fft_op_refuses_a_non_pair_input` |
| wide unsigned, torch quantized | `tests/test_dtypes.py::test_annotation_refuses_a_dtype_native_functions_do_not_compute_with`, `tests/test_dtypes.py::test_importer_refuses_wide_unsigned_inputs`, `tests/test_dtypes.py::test_export_refuses_a_dtype_without_an_encoding` |
| truestar quant weights | `tests/conformance/test_sem_contractions.py::test_quant_linear_spec_strings`, `tests/conformance/test_sem_contractions.py::test_quant_linear_cpu_is_reference_rounded_once`, `tests/test_quant.py::test_quantize_weight_layout_and_exact_dequantize`, `tests/test_kvquant.py::test_unsupported_requests_raise_ts701` (CUDA) |
| unknown names | `tests/test_dtypes.py::test_annotation_refuses_an_unknown_dtype_name_instead_of_a_symbolic_dim`, `tests/conformance/test_sem_elementwise.py::test_cast_unknown_name_is_a_frontend_error` |

## Numerics fixed on 2026-12-06

Conformance bugs of [SEMANTICS.md](SEMANTICS.md) (Deviations) whose strict expected failures now
pass:

| bug | what changed | test |
|---|---|---|
| BUG-RED-1 | a sum of int32, int16, int8, uint8 or bool is int64 | `tests/conformance/test_sem_reductions.py::test_sum_small_int_and_bool_promote_to_int64` |
| BUG-RND-1 | a compiled uniform draw rounded to a narrower dtype stays below 1.0 | `tests/conformance/test_sem_random.py::test_compiled_uniform_stays_below_one` |
| BUG-ELEM-1 | compiled CPU rsqrt(-0.0) is -inf | `tests/conformance/test_sem_elementwise.py::test_rsqrt_negative_zero_cpu` |
| BUG-ELEM-3, BUG-ELEM-4 | abs clears the sign bit; abs of bool is refused at translation | `tests/conformance/test_sem_elementwise.py::test_abs_clears_the_sign_bit` |
| BUG-ELEM-5 | maximum and minimum propagate NaN and order -0 < +0 | `tests/conformance/test_sem_elementwise.py::test_maximum_minimum_nan_and_signed_zero` |
| BUG-ELEM-6, BUG-ELEM-7 | the reference clamp orders signed zeros and promotes an integer by a float bound | `tests/conformance/test_sem_elementwise.py::test_clamp_signed_zero_reference` |
| BUG-ELEM-8 | exp, sqrt, rsqrt, tanh, sigmoid, silu and gelu of an integer give float32 | `tests/conformance/test_sem_elementwise.py::test_float_unary_of_integers_is_float32` |
| BUG-ELEM-9 | ~ of an integer is bitwise not, of a float refused | `tests/conformance/test_sem_elementwise.py::test_invert_float_is_refused` |
| BUG-ELEM-10 | an unknown cast dtype name is a FrontendError (TS2191) | `tests/conformance/test_sem_elementwise.py::test_cast_unknown_name_is_a_frontend_error` |
| BUG-ELEM-2, BUG-RED-4 | the first call check passes a correctly rounded overflow | `tests/conformance/test_sem_elementwise.py::test_cpu_float32_overflow_is_inf`, `tests/conformance/test_sem_reductions.py::test_check_passes_only_a_correctly_rounded_infinity` |
| BUG-RED-2 | softmax and the norms refuse an integer input | `tests/conformance/test_sem_reductions.py::test_softmax_and_norms_refuse_integer_input` |
| BUG-RED-3 | a dim named twice in a reduction is a FrontendShapeError | `tests/conformance/test_sem_reductions.py::test_repeated_dim_is_a_shape_error` |
| BUG-RED-6 | training batch norm over one value per channel is refused without running statistics too | `tests/conformance/test_sem_reductions.py::test_batch_norm_train_one_value_refused` |
| BUG-RND-3 | eager `ops.multinomial` refuses what the compiled op refuses (TS2193) | `tests/conformance/test_sem_random.py::test_eager_multinomial_refuses_what_the_compiled_op_refuses` |
| BUG-RND-4 | eager `top_p_filter(min_keep=0)` forces no token, as compiled | `tests/conformance/test_sem_random.py::test_top_p_min_keep_zero_same_eager_and_compiled` |
| BUG-CON-6 | linear and attention refuse operands of different dtypes and an integer mask | `tests/conformance/test_sem_contractions.py::test_linear_operand_dtypes_must_match`, `tests/conformance/test_sem_contractions.py::test_attention_dtypes_checked` |
| BUG-RND-2 | compiled normal(mean=0.0) turns a -0.0 draw into +0.0, as eagerly | `tests/conformance/test_sem_random.py::test_normal_zero_mean_sign_matches_eager` |

## Open

* The importer's `x.to(float32)` of a complex tensor keeps the real part, as torch does (torch
  warns, the import does not).
* The conformance bugs still listed under Deviations in [SEMANTICS.md](SEMANTICS.md), among them
  BUG-RED-5 (the CPU mean rounds the sum to float32 before the division).
