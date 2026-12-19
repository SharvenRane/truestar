"""Stable machine readable codes for every finding truestar reports.

Codes never change meaning once released. New findings get new codes. They appear in the text
report, in the full JSON report and in the agent JSON (docs/AGENT_INTERFACE.md).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

INFO, WARNING, ERROR = "info", "warning", "error"

# The published docs site (mkdocs.yml site_url). Every code has an anchor on its Error codes page.
DOCS_URL = "https://sharvenrane.github.io/truestar/"

# code: (severity, slug, one line meaning)
CODES: Dict[str, tuple] = {
    "TS001": (ERROR, "backend_unavailable",
              "A backend was requested or expected but is not available on this machine (an error when "
              "requested; listed with severity info when it was only skipped)."),
    "TS002": (ERROR, "model_failed_on_backend",
              "The model raised an exception when run on this backend."),
    "TS003": (WARNING, "reference_degraded",
              "The float64 CPU reference could not run, so the reference is the CPU run in the "
              "model's own dtype and CPU bugs cannot be detected (truestar port: both models ran "
              "in their own dtype only)."),
    "TS004": (WARNING, "module_set_differs",
              "The modules that ran on this backend differ from the reference run."),
    "TS005": (ERROR, "reference_failed",
              "The model could not run on the CPU reference at all."),
    "TS010": (ERROR, "divergence",
              "A module's own output diverges from the reference: the result is wrong, not "
              "just imprecise."),
    "TS011": (WARNING, "suspect",
              "A module's own error is above its threshold but below the divergent cutoff."),
    "TS012": (ERROR, "output_divergent_unattributed",
              "The final output diverges but no single module is to blame (code outside any "
              "module, or work that only runs on this backend)."),
    "TS013": (WARNING, "prediction_flips",
              "Some per input predictions changed versus the reference, beyond near ties."),
    "TS014": (ERROR, "module_replay_failed",
              "A module raised an exception when replayed alone on this backend."),
    "TS015": (WARNING, "ill_conditioned",
              "A module's own error is over its threshold, but the exact float64 math shows an "
              "error of the same order when its inputs and weights, rounded to the model dtype, "
              "move by one rounding of the arithmetic a correct kernel uses: the module amplifies "
              "rounding (ill conditioned), the backend is not shown to be wrong."),
    "TS016": (WARNING, "threshold_lifted_by_noise",
              "A module's own error is over the 0.1 divergent cap and over twice its noise floor, "
              "and is not divergent only because that measured noise floor (a correct run of the "
              "module in this precision) lifted its threshold: the backend is within 10x of a "
              "correct run, which is all the check can say."),
    "TS017": (WARNING, "over_derived_bound",
              "A module's own error is within the fixed threshold of its precision but over the "
              "derived per element (or per slice) bound of a correct kernel: float64 math on the "
              "same rounded inputs, plus the rounding a correct kernel can make (the bound of "
              "truestar.assert_derived_close). SUSPECT: a kernel bug of a few roundings that the fixed "
              "floors cannot see."),
    "TS018": (INFO, "reference_cast_kept_float64",
              "The model's own code casts to a narrower dtype (.float(), .to(torch.float32), "
              "softmax dtype=...); in the float64 reference run those casts were kept in float64, "
              "so the reference stays float64 math and does not share a float32 backend's "
              "rounding. In place copies into a narrower tensor cannot be widened and are named."),
    # compilers and runtimes as check backends (docs/BACKENDS.md)
    "TS400": (WARNING, "stack_cpu_fallback",
              "A runtime asked for a GPU ran floating point nodes on the CPU with no error (ONNX "
              "Runtime provider fallback, or ops with no Metal kernel run through the float64 "
              "reference on the CPU); the result is partly the CPU's."),
    "TS401": (ERROR, "stack_provider_missing",
              "The requested execution provider did not load, so the runtime silently ran the "
              "whole model on the CPU."),
    "TS402": (ERROR, "stack_fusion_only",
              "The compiled whole model diverges but every module compiled alone matches: the "
              "fault needs the modules compiled together (fusion across modules) or lives in "
              "code between them."),
    "TS403": (INFO, "stack_graph_breaks",
              "torch.compile split the model into several graphs; code between graphs ran "
              "eagerly, as it does for the user."),
    "TS180": (ERROR, "grad_divergence",
              "A module's own backward gives wrong gradients (input or parameter) while its own "
              "forward matches the reference: the backward kernel is wrong."),
    "TS181": (WARNING, "grad_suspect",
              "A module's own gradient error is above its threshold but below the divergent "
              "cutoff."),
    "TS188": (WARNING, "grad_near_tie_mask_flip",
              "A parent module's gradients are off float64 only because ReLU masks flip at near "
              "ties: every leaf is clean and a correctly rounded run with the backend's masks "
              "matches (suspect, not a backward bug)."),
    "TS189": (WARNING, "grad_threshold_lifted_by_noise",
              "A module's own gradient error is over the 0.1 divergent cap and over twice its "
              "noise floor, and is not divergent only because that measured noise floor lifted "
              "its threshold: the backend is within 10x of a correct run."),
    "TS182": (ERROR, "grad_forward_divergent",
              "A module's gradients diverge and so does its own forward, so the gradient error "
              "may follow from the forward one (run the forward check first)."),
    "TS183": (WARNING, "grad_norm_drift",
              "Over repeated training steps the gradient norm on this backend drifts away from "
              "the float64 reference, more than CPU in the same precision does."),
    "TS184": (ERROR, "backward_replay_failed",
              "A module raised an exception when its backward was replayed alone on this "
              "backend."),
    # truestar fix (docs/FIX.md)
    "TS200": (ERROR, "kernel_divergence",
              "`truestar kernel`: the candidate's output is further from float64 than a correct "
              "implementation can be (derived tolerance) on some input variant."),
    "TS201": (ERROR, "kernel_shape_failure",
              "`truestar kernel`: the candidate raises on an input shape the reference accepts."),
    "TS202": (WARNING, "kernel_nonfinite_mismatch",
              "`truestar kernel`: NaN or infinity in the inputs is handled differently from the "
              "float64 reference (dropped, spread, or turned into finite values) while every "
              "finite element is right; a verdict of its own, not a wrong number."),
    "TS210": (WARNING, "kernel_range_overflow",
              "`truestar kernel`: the candidate's float32 (or 16 bit) result is infinite where the float64 "
              "reference is finite, and the calculation is right: the same candidate in float64 matches "
              "the reference, and a named op went past the dtype's largest value partway; a verdict of "
              "its own, not a wrong number."),
    "TS211": (ERROR, "kernel_exact_mismatch",
              "`truestar kernel`: on the exact integers family the reference in the task's dtype returns the "
              "float64 result to the bit at every element, and the candidate does not: a fault below the "
              "derived tolerance (a constant written with too few digits, a needless rounding)."),
    "TS212": (WARNING, "kernel_osum_cancels",
              "A kernel's order free sum (osum) cancels below its grid: its first call error is over the fixed "
              "relative tolerance and within the osum's proven bound, so the result is returned within that bound "
              "(docs/SEMANTICS.md SEM-OSUM-1 and SEM-OSUM-3). Raised once per kernel with the row, the error, the "
              "bound and the condition number."),
    "TS221": (ERROR, "certificate_step_invalid",
              "`truestar certs check`: an error certificate's proof does not check: a step claims a smaller "
              "bound than its rule gives, a side condition of the rule fails, or a step uses a fact that is "
              "missing or does not fit the rule."),
    "TS222": (ERROR, "certificate_code_drift",
              "`truestar certs check`: the bound the code uses is below the bound an error certificate "
              "proves at a grid point, or the code no longer has the bound the certificate is about."),
    "TS223": (ERROR, "certificate_malformed",
              "`truestar certs check`: an error certificate file is not valid: not JSON, a wrong schema, an "
              "unknown rule, link or name, or an expression that does not evaluate."),
    "TS203": (WARNING, "kernel_nondeterministic",
              "`truestar kernel`: the same inputs give different bits from run to run."),
    "TS204": (ERROR, "kernel_stride_dependent",
              "`truestar kernel`: wrong on non contiguous inputs while contiguous inputs are right."),
    "TS205": (ERROR, "kernel_unwritten_output",
              "`truestar kernel`: some output elements are never written (NaN from the allocator "
              "shows through)."),
    "TS206": (ERROR, "kernel_mutates_inputs",
              "`truestar kernel`: the candidate writes into its input tensors."),
    "TS208": (ERROR, "kernel_output_dtype",
              "`truestar kernel`: an output has another dtype than the reference returns on the "
              "same inputs (int32 indices where the task returns int64, float16 or float64 "
              "where it returns float32). No cast is applied before the compare."),
    "TS209": (ERROR, "kernel_running_statistics",
              "`truestar kernel`: the output of a train mode BatchNorm task is right, but the "
              "running statistics the call leaves in the candidate (its tensors named as the "
              "reference's layers) are not the ones the reference's BatchNorm leaves."),
    "TS207": (ERROR, "autotune_config_rejected",
              "`truestar.verified_autotune`: an autotune config gives a wrong result, gives different "
              "bits on a second run (with check_determinism) or writes into an input, and was removed "
              "from the tuning set."),
    "TS090": (INFO, "remedy_verified",
              "A remedy was applied and the rerun check on this backend is clean."),
    "TS091": (WARNING, "remedy_partial",
              "Applied remedies measurably lower the error or the flips, but the rerun check is "
              "not clean."),
    "TS092": (ERROR, "remedy_unresolved",
              "No remedy in the table made the blamed module clean; report the op upstream."),
    "TS093": (ERROR, "remedy_not_applicable",
              "No single ATen op is to blame (module code, a device branch, a model that fails), "
              "so an op remedy cannot apply."),
    "TS094": (INFO, "precision_plan_verified",
              "Keeping the listed layers in higher precision brings simulated INT8 flips under "
              "the target."),
    "TS095": (WARNING, "precision_plan_unmet",
              "No set of layers kept in higher precision reached the flip target in simulation."),
    # truestar range (docs/RANGE.md)
    "TS300": (INFO, "range_clean",
              "Every value fits the target format on the calibration inputs and the emulated target "
              "matches its range unlimited twin."),
    "TS301": (ERROR, "range_overflow",
              "An op's output exceeds the target format's largest finite value on a calibration "
              "input (float64 peak named with its margin in bits)."),
    "TS302": (ERROR, "range_hidden_overflow",
              "An intermediate inside a composite op that the target runs decomposed (x minus mean "
              "squared, mean of squares, attention scores) exceeds the format's range."),
    "TS303": (WARNING, "range_near_overflow",
              "A value peaks within the headroom of the format's maximum and its static bound does "
              "not prove it safe, so inputs beyond the calibration set may overflow."),
    "TS304": (WARNING, "range_underflow",
              "Most nonzero values of an op's output fall below the format's smallest normal value "
              "(they flush to zero or keep few bits)."),
    "TS305": (WARNING, "range_precision_loss",
              "An op replayed alone with inputs rounded to the format keeps fewer than 2 correct "
              "bits (cancellation)."),
    "TS306": (ERROR, "range_target_diverges",
              "The emulated target run is worse than its range unlimited twin: non finite values, "
              "decision flips or a larger output error, so range, not rounding, changes the answer."),
    "TS307": (INFO, "range_remedy_verified",
              "A proposed remedy (rescale, float32 region or clamp) was applied in emulation and the "
              "target run then passes the same test as its twin."),
    "TS308": (ERROR, "range_remedy_unresolved",
              "No remedy made the emulated target run pass, or the failure could not be tied to a "
              "range site."),
    "TS309": (INFO, "range_event_benign",
              "Range events that do not change the result: constants saturated to the format's "
              "maximum, overflow inside fused kernels with float32 internals, or overflow without "
              "effect on the calibration outputs."),
    "TS020": (ERROR, "model_file_invalid",
              "The model file is missing, fails to import, or lacks get_model() / get_inputs()."),
    "TS021": (ERROR, "usage_error",
              "The command line or tool arguments are invalid, or a truestar.options setting names no user switch "
              "or a value outside its choices."),
    "TS023": (ERROR, "bad_call",
              "A Truestar object was called or built with something it cannot take: a parameter tree missing a "
              "layer's entry, a layer input whose last dim is not the layer's input size, a step called without "
              "its TrainState, a layer built with a size below 1 or an unknown dtype, or export given a "
              "function that is neither a torch module nor a native function."),
    "TS022": (ERROR, "optional_dependency_missing",
              "A path that was asked for needs an optional module that is not installed (for "
              "example numba for CPU kernels); the message names the pip extra that installs it."),
    # compiler memory planner and recompute (P23, docs/MEMORY.md)
    "TS420": (ERROR, "memory_budget_exceeded",
              "A compiled program's planned peak memory exceeds its memory budget; refused before any "
              "kernel launch, naming the source line at the peak and the largest batch that fits."),
    "TS421": (ERROR, "recompute_not_bitwise",
              "A recomputed value is not bitwise equal to the stored value it replaces; the result "
              "was not returned."),
    "TS422": (ERROR, "batch_split_refused",
              "A compiled program cannot run in blocks of rows along its batch symbol: it was not "
              "compiled with deterministic=True, an output has no batch axis, or a shape names the "
              "symbol inside an expression."),
    "TS423": (ERROR, "batch_split_not_bitwise",
              "The rows of a call run in blocks are not bitwise equal to the same rows run together "
              "(the program mixes rows); no result was returned."),
    # compiled training steps (P37, docs/history/TRAINING_LOG.md, Compiled)
    "TS780": (ERROR, "train_graph_capture_refused",
              "A compiled training step cannot be replayed from one CUDA graph: a carried param or "
              "state value is not written over its own buffer, or the first replay differs bit for "
              "bit from a plain call. The state was restored; nothing was replayed."),
    "TS781": (ERROR, "train_graph_input_mismatch",
              "A batch given to a captured training step differs in shape, dtype or device from the "
              "captured one; the step was not replayed."),
    "TS782": (WARNING, "ill_conditioned_output_accepted",
              "A compiled float32 output over its end to end float64 bar was accepted because the caller "
              "passed accept_ill_conditioned=True and an independent float32 evaluation of the same "
              "program is as far off float64 (within 4x); each output is named with its numbers."),
    "TS783": (WARNING, "near_tie_decisions_replayed",
              "A verified float32 call took decisions (comparisons, argmax, max pool winners, top k routes, stored "
              "roundings to bfloat16 or float16) the other "
              "way than float64 on operands within float32 noise of each other; it was judged against "
              "the float64 reference taking those decisions. Each is named with its numbers in "
              "CompiledProgram.near_ties."),
    "TS784": (WARNING, "output_within_derived_bound_accepted",
              "A compiled output over its end to end float64 bar was accepted because it is within the bound "
              "derived from the program (or, under end_to_end=\"noise\", within its noise bar): a correct execution "
              "in this precision is about as far from float64 on "
              "these inputs, so the kernels are right and the program loses its digits there. Each output is "
              "named with its numbers and listed in CompiledProgram.derived_accepts."),
    # truestar port (P16, docs/PORT_CHECK.md)
    "TS160": (ERROR, "port_divergence",
              "A candidate module computes differently from its mapped reference module on the "
              "same inputs: the port computes a different model."),
    "TS161": (WARNING, "port_suspect",
              "A candidate module's own difference is above float32 noise but below the "
              "divergent cutoff."),
    "TS162": (ERROR, "weights_unmatched",
              "A weight one forward pass reads has no counterpart in the other model (for "
              "example an adapter dropped on conversion)."),
    "TS163": (ERROR, "weights_unused",
              "A weight present in both models is never read by one of the forward passes."),
    "TS164": (INFO, "weights_layout_changed",
              "Weights matched through a transpose, permutation, fused slice or merged adapter."),
    "TS165": (WARNING, "weight_values_differ",
              "Weights matched by shape or after a dtype cast only: their values differ."),
    "TS166": (ERROR, "port_output_divergent_unattributed",
              "The final outputs differ but no mapped module is to blame."),
    "TS167": (INFO, "modules_unmapped",
              "Some modules have no counterpart (inlined into a bigger module, or unmatched)."),
    "TS168": (ERROR, "port_replay_failed",
              "A candidate module raised when replayed with the reference module's inputs."),
    "TS169": (WARNING, "weights_dead",
              "A weight exists in one model only and its forward never reads it."),
    # truestar rlpair (P15, docs/RL_PAIR.md)
    "TS190": (ERROR, "rl_module_divergence",
              "A module computes differently in the RL sampler than in the trainer for the same "
              "tokens and positions: in the incremental (KV cache) path, or in the sampler's own "
              "implementation; when no single module explains it, the logprobs are reported as "
              "differing and not localized."),
    "TS191": (WARNING, "rl_precision_mismatch",
              "Trainer and sampler logprobs differ only as far as the sampler's dtype explains; "
              "every module stays within its emulated dtype band."),
    "TS192": (INFO, "rl_logprob_noise",
              "Trainer and sampler logprobs differ, but only at rounding level."),
    "TS193": (ERROR, "rl_mismatch_outside_modules",
              "Logprobs differ although every module computes the same: the gap is in code "
              "outside the modules (for example a sampling temperature applied before logprobs)."),
    "TS194": (ERROR, "rl_sampler_weights_differ",
              "The sampler's parameters are not the trainer's rounded to the sampler dtype "
              "(stale or partial weight sync)."),
    "TS195": (WARNING, "rl_sampler_batch_variant",
              "The sampler's logprobs for a row change with the other rows in its batch."),
    "TS196": (INFO, "rl_modules_unmapped",
              "Some module calls could not be lined up with sampler positions and were not "
              "compared."),
    "TS197": (ERROR, "rl_inputs_differ",
              "A module receives integer inputs (positions, masks, ids) from the sampler that "
              "differ from the trainer's at the same position."),
    "TS198": (WARNING, "rl_ratio_outside_clip",
              "Some tokens have a trainer over sampler importance ratio outside the clip range."),
    "TS185": (ERROR, "rl_kernel_swapped",
              "Reserved, not reported since rl_mode and --kernels rl were removed (12-01). With --kernels "
              "rl, a module runs another kernel for one op in the sampler than in the "
              "trainer (another implementation, another reduction order); the op is named."),
    "TS186": (ERROR, "rl_tp_mismatch",
              "Trainer logprobs at TP 1 and at the simulated TP size are not bitwise equal."),
    "TS187": (ERROR, "rl_kernels_not_bitwise",
              "Reserved, not reported since rl_mode and --kernels rl were removed (12-01). With --kernels "
              "rl, logprobs are not bitwise equal although every module ran the same "
              "kernels on both sides: an op outside the kernel set or the inputs differ."),
    "TS199": (ERROR, "rl_pair_invalid",
              "The pair file or the trainer and sampler outputs are invalid (shapes, layout, "
              "a run that raised)."),
    # truestar invariance (docs/INVARIANCE.md)
    "TS050": (WARNING, "batch_variant",
              "A row's output is not bitwise identical when the row runs inside other batches, "
              "at another position or with padding (summation order depends on the batch)."),
    "TS051": (WARNING, "nondeterministic",
              "The same row run twice alone gives different bits."),
    "TS052": (ERROR, "batch_dependent",
              "A row's output depends on the other rows beyond float tolerance, or a layer cannot run "
              "one row alone at all (batch norm in training mode)."),
    "TS053": (WARNING, "invariance_flips",
              "The non invariance changes argmax predictions or greedy decoded tokens."),
    "TS054": (WARNING, "invariance_unattributed",
              "The output is not batch invariant but no single module or op was named."),
    # truestar record / truestar diff (docs/RECORD_DIFF.md)
    "TS060": (ERROR, "env_divergence",
              "A module's own output changed between the recorded and the current environment "
              "beyond what the dtype tolerance or a precision setting explains."),
    "TS061": (WARNING, "env_precision_change",
              "A module's own output changed within the tolerance of a precision setting that "
              "differs between the environments (for example TF32)."),
    "TS062": (INFO, "env_numerical_noise",
              "A module's own output changed, but only within the dtype tolerance."),
    "TS063": (INFO, "env_changed",
              "The environment fingerprints differ (versions, precision or algorithm flags)."),
    "TS064": (ERROR, "module_state_differs",
              "A module's parameters or buffers differ from the recording, so a different "
              "model is being compared."),
    "TS065": (ERROR, "record_invalid",
              "The recording file is missing, truncated, modified or of an unknown version."),
    "TS066": (WARNING, "call_set_differs",
              "Different module calls ran than in the recording."),
    "TS067": (WARNING, "replay_failed",
              "A recorded module call could not be replayed (it raised, or an input could not "
              "be stored)."),
    "TS068": (INFO, "isolation_limited",
              "Some changed modules saw different inputs than recorded, so their own behaviour "
              "was not measured; replay isolates every module."),
    "TS069": (ERROR, "inputs_differ",
              "The two recordings fed the model different inputs, so they are not comparable."),
    "TS070": (ERROR, "record_too_large",
              "The recording would exceed its size limit."),
    # simulated devices, size sweeps and special values (docs/DEVICES.md)
    "TS520": (INFO, "simulated_backend",
              "This backend is a simulation of a device's numerics on the CPU (sim:...): no device "
              "ran. Confirm a finding on the device before reporting it upstream."),
    "TS521": (ERROR, "size_cliff",
              "A size sweep found the first size at which a backend diverges; it is clean at the "
              "size below."),
    "TS522": (ERROR, "diverges_at_smallest_size",
              "A size sweep found the backend already diverging at the smallest size of the range."),
    "TS523": (WARNING, "special_value_departure",
              "A backend handles NaN, infinity, a subnormal, minus zero or a cast differently from "
              "IEEE 754 arithmetic in its own precision, or backends disagree on a case IEEE leaves "
              "to the implementation (a float to int cast of NaN, for example)."),
    "TS524": (INFO, "special_value_precision",
              "A special value case differs from the float64 reference only as far as the "
              "backend's precision explains (for example a float16 overflow to infinity)."),
    "TS525": (INFO, "simulation_approximated",
              "Some ops on a simulated backend were computed exactly and rounded once because "
              "the profile's accumulator is not modelled for them; they are named."),
    "TS071": (WARNING, "instrumented_path_differs",
              "Recording hooks changed the model's code path (they switch off fused fast paths), "
              "so per module results describe the instrumented path; the final output check "
              "uses the plain path."),
    # sentinels, compiled in runtime checks (docs/COMPILER.md, Sentinels): raised as truestar.compiler.SentinelError
    "TS500": (ERROR, "sentinel_nan",
              "A sentinel (compiled in runtime check) found NaN: the op that produced it, its line and the first "
              "offending element are named; the results of the call were not returned."),
    "TS501": (ERROR, "sentinel_inf",
              "A sentinel (compiled in runtime check) found an infinity that no infinite constant explains (an overflow "
              "of the register precision, log(0), an infinite input)."),
    "TS502": (ERROR, "sentinel_overflow",
              "A float16 or bfloat16 value was finite in float32 and became Inf when stored."),
    "TS503": (ERROR, "sentinel_div_by_zero",
              "A division had a zero denominator (float or integer)."),
    "TS504": (ERROR, "sentinel_index_bounds",
              "An index was out of bounds (or repeated where it must be unique); index bounds are "
              "always checked and nothing was read or written out of bounds."),
    # a condition the imported model states or relies on (truestar.ir.require), raised as RuntimeRequirementError
    "TS505": (ERROR, "runtime_requirement_failed",
              "An input breaks a condition the imported model relies on (an Idefics image that is all zero, "
              "which the model would drop); the first failing entry is named and no output was returned."),
    # truestar profile (docs/PROFILE.md)
    "TS510": (ERROR, "profile_events_unaccounted",
              "Some step runs have no valid GPU time; the profile is incomplete and says so."),
    "TS511": (WARNING, "profiler_dropped_events",
              "torch.profiler saw fewer kernel launches than the runtime made; the per step event "
              "times still account for every launch."),
    "TS512": (INFO, "profile_fallback_time",
              "Steps of the profiled program run through the float64 fallback; their time is listed."),
    # CUDA graph replay of compiled programs and the cuBLAS contraction choice (P38, docs/COMPILER.md)
    "TS800": (ERROR, "graph_capture_refused",
              "A compiled program could not be recorded into a CUDA graph (a step syncs with the host, or "
              "TRUESTAR_VERIFY=all checks every call); nothing ran in its place."),
    "TS801": (ERROR, "graph_replay_mismatch",
              "The recorded CUDA graph gave other bits than the verified call at the same signature; "
              "the graph was refused."),
    "TS802": (ERROR, "graph_bound_input_swapped",
              "An input bound by address (static= or update=) was not the tensor the graph was recorded with."),
    "TS803": (WARNING, "l2_persist_graph_without_window",
              "Inside truestar.l2_persist, a graph recorded before the block was replayed: the persisting L2 "
              "set aside is on but that graph's kernels carry no access policy window. Open the block before "
              "the program's first call. Same bits either way."),
    # truestar intref (docs/INTREF.md)
    "TS540": (INFO, "intref_convention_matched",
              "A device's integer output equals the integer reference under the named rounding "
              "convention(s) bit for bit."),
    "TS541": (ERROR, "intref_no_convention",
              "A device's integer output matches no known rounding convention on the same integer "
              "inputs; the closest one and its match rate are given."),
    "TS542": (WARNING, "intref_indistinguishable",
              "Every convention gives the same output on these inputs, so they cannot say which "
              "one the device uses; distinguishing inputs are needed."),
    "TS543": (WARNING, "intref_not_rounding",
              "A device differs from its control in both directions inside channels, which no "
              "requantization rule difference produces: the accumulators differ (cause before "
              "the requantizer, for example input quantization)."),
    "TS544": (ERROR, "intref_invalid_case",
              "The integer reference case or saved results are missing or invalid."),
    "TS545": (ERROR, "intref_golden_invalid",
              "A golden vector header failed its parse back check (lengths, checksums, values)."),

    # quantized kernels (docs/QUANT.md)
    "TS460": (ERROR, "quant_kernel_error",
              "A quantized matmul kernel differs from the exact float64 product of its dequantized "
              "operands by more than rounding allows: a kernel bug, not format loss."),
    "TS461": (ERROR, "quant_quantizer_error",
              "A run time activation quantizer wrote codes or scales that differ from the "
              "format's rounding rule: a kernel bug, not format loss."),
    "TS462": (WARNING, "quant_format_flips",
              "The format itself (float64 reference, no kernel involved) changes decisions "
              "beyond near ties: expected format loss, reported per format."),
    "TS463": (INFO, "quant_format_loss",
              "Format loss measured from float64 references only (loss delta, KL, flips); no "
              "decision changed beyond near ties."),
    "TS464": (ERROR, "quant_format_unsupported",
              "A quantized checkpoint or format that Truestar cannot represent exactly (bits, "
              "group size, layout or scale dtype): refused, never approximated or requantized."),
    "TS465": (WARNING, "quant_gptq_zero_wrap",
              "A GPTQ v1 checkpoint stores a zero point as the 4 bit wrap of 0 - 1: Truestar "
              "reads 0, a runtime that adds 1 without the wrap reads 16."),
    "TS466": (WARNING, "quant_static_input_scale",
              "An FP8 checkpoint's static input_scale is not used: Truestar quantizes the "
              "activations per token at run time, so its results differ from a static run."),
    "TS467": (INFO, "quant_weights_dequantized",
              "A quantized folder was loaded with dequantize=True: each quantized linear is a float "
              "weight equal to the checkpoint's codes times scales (exact in float64; a compressed "
              "tensors NVFP4 division by its global scale rounds once); activation and KV cache "
              "scales are not used."),

    # WebGPU backend (truestar.webgpu, docs/WEBGPU.md)
    "TS560": (ERROR, "webgpu_session_on_cpu",
              "ONNX Runtime could not create the WebGPU EP for this graph and ran it on its CPU "
              "EP instead; nothing from this run is reported as a WebGPU result."),
    "TS561": (WARNING, "webgpu_nodes_on_cpu",
              "Some compute nodes of the graph ran on ONNX Runtime's CPU EP, not on WebGPU; they "
              "are named, and the result is WebGPU plus CPU."),
    "TS562": (ERROR, "onnx_export_failed",
              "The model (or a module) could not be exported to ONNX, so it was not checked on "
              "WebGPU; this is not a WebGPU finding."),
    "TS563": (ERROR, "onnx_export_differs",
              "The exported ONNX graph already differs from the float64 reference on ONNX "
              "Runtime's CPU EP: the export (or the CPU EP) changes the result, not WebGPU."),
    "TS564": (WARNING, "observer_effect",
              "The instrumented run (per module taps or profiling) gave a different final output "
              "than the plain run, so per module numbers from it are marked untrusted."),
    "TS565": (WARNING, "webgpu_nondeterministic",
              "Two identical runs on the WebGPU backend gave different outputs."),
    "TS566": (ERROR, "dawn_probe_divergent",
              "A single op compute shader run directly on Dawn differs from the float64 "
              "reference beyond the bar for its precision."),

    # parallel layouts against the single device step (docs/PARALLEL.md)
    "TS680": (ERROR, "parallel_layout_invalid",
              "The layout or the tensor parallel plan cannot run as given (unknown key, pipeline "
              "stages, a width or batch that does not divide); nothing was approximated."),
    "TS681": (ERROR, "parallel_forward_divergence",
              "Under the layout a module's output differs from the single device step while every "
              "module before it matches, or a rank holds a weight piece that is not the plan's split."),
    "TS682": (ERROR, "parallel_loss_normalization",
              "Every module output matches the single device step but the loss differs: the loss is "
              "normalized per micro batch or per replica instead of by the global count."),
    "TS683": (ERROR, "parallel_gradient_scale",
              "Every gradient is the single device gradient times one factor (dp, ga or their "
              "inverses) while activations match: a scaling collective or the accumulation."),
    "TS684": (ERROR, "parallel_missing_gradient_sync",
              "A replicated weight's gradients differ between ranks: the all reduce that sums its "
              "partial gradients (sequence parallel weights, a replica group) is missing."),
    "TS685": (ERROR, "parallel_backward_collective",
              "A module passes a wrong input gradient back while every later module's output "
              "gradient matches: the backward collective of that module is missing or wrong."),
    "TS686": (ERROR, "parallel_parameter_gradient",
              "A module's parameter gradients differ while its output and output gradient match, and "
              "no single factor or missing sync explains it."),
    "TS687": (ERROR, "parallel_update_divergence",
              "Every gradient matches but the weights after the optimizer step differ (gradient "
              "clipping on a local norm, an optimizer applied to shards differently)."),
    "TS688": (ERROR, "parallel_replica_drift",
              "A replicated weight differs between ranks after the step."),
    "TS689": (ERROR, "parallel_rank_failed",
              "A rank raised under the layout (shape error from a wrong split, a model that reads a "
              "sharded size, a collective that never completed); the module and line are named."),
    "TS690": (INFO, "parallel_simulated",
              "Ranks were simulated on this machine's CPU (threads or gloo processes): the layout's "
              "arithmetic is real, a GPU interconnect is not involved."),
    # real multi GPU ranks: layouts, data parallel and sharded state (docs/PARALLEL.md, docs/TRAINING.md)
    "TS820": (INFO, "parallel_real_ranks",
              "Ranks ran as separate processes on real devices joined by torch.distributed; the "
              "report names every rank's host, device, GPU model and backend."),
    "TS821": (ERROR, "parallel_devices_unavailable",
              "The ranks need more devices than this machine has, or the requested backend (NCCL, "
              "gloo) is missing; two ranks are never put on one GPU and nothing runs elsewhere."),
    "TS822": (ERROR, "parallel_rendezvous_failed",
              "The ranks could not join: rank 0's address did not answer, a firewall blocked the "
              "port, or a rank never arrived before the timeout. The address is named."),
    "TS823": (ERROR, "data_parallel_step_unsupported",
              "A data parallel training step setting would not compute the single device step (model "
              "state such as batch norm statistics, random ops drawn per replica, a batch that does not "
              "split evenly, loss scaling), so it is refused instead of run."),
    "TS824": (ERROR, "data_parallel_replicas_diverged",
              "After a data parallel step the replicas hold different parameters (their fingerprints "
              "differ), so they no longer train one model; the first differing tensor is named."),
    "TS825": (WARNING, "data_parallel_not_bitwise",
              "Bitwise equality with the single device step was asked for, but the reduction order or "
              "the devices do not allow it (native all reduce over 3 or more ranks, different GPU "
              "models); results are compared within tolerance instead."),
    "TS826": (ERROR, "sharded_state_unsupported",
              "A sharded state setting of the native training step cannot run as asked (shard without "
              "data parallel, layers without shard=2, gradients of several dtypes with a "
              "sharded gradient sum, saving one replica's share as a checkpoint); the message names the "
              "setting that runs."),
    "TS827": (ERROR, "pipeline_step_unsupported",
              "A pipeline parallel step cannot be built as given: stages times replicas is not the rank "
              "count, the loss parameters are not one dict entry per stage, a stage does not take that "
              "entry and the output of the stage before it, or a stage draws random numbers."),
    "TS828": (ERROR, "process_group_env_invalid",
              "The environment does not describe a rank of a job (master address and port, rank, world "
              "size missing, not integers or out of range); every problem is listed before any socket "
              "is opened."),
    # training spikes: float64 shadow and replay (docs/SPIKES.md)
    "TS691": (WARNING, "spike_shadow_gap",
              "On a shadowed training step the low precision loss or gradient is far from the same step "
              "in float64 (loss error above its running bar, gradient cosine below 0.9, or non finite)."),
    "TS692": (ERROR, "spike_numerics",
              "Replayed from a checkpoint, the spike happens in the run's precision and vanishes in "
              "float64: rounding or overflow caused it; the first module over its error bar is named."),
    "TS693": (ERROR, "spike_data",
              "The spike survives float64 and the batch is already high on the checkpoint weights: the "
              "batch caused it; the rows carrying the loss are named."),
    "TS694": (ERROR, "spike_optimizer",
              "The spike survives float64 but the batch is normal on the checkpoint weights: the updates "
              "since the checkpoint (learning rate, optimizer state) caused it."),
    "TS695": (ERROR, "spike_not_reproduced",
              "The replay does not reproduce the logged losses, so no verdict is given (nondeterministic "
              "run or state that was not saved)."),
    "TS696": (INFO, "spike_none",
              "The replayed step is within the spike factor of its baseline: no spike to explain."),
    "TS697": (ERROR, "replay_invalid",
              "The run directory cannot replay the step: no log, no checkpoint at or before it, or a "
              "missing batch."),

    # deployed artifact conformance (docs/CONFORM.md)
    "TS620": (ERROR, "conform_artifact_unsupported",
              "The artifact cannot be read, or its format cannot run on this machine; the reason is given."),
    "TS621": (ERROR, "conform_runtime_unavailable",
              "A runtime was asked for (or is a default for the format) but cannot run here; nothing "
              "else runs in its place."),
    "TS622": (ERROR, "conform_divergent",
              "The deployed artifact's output in this runtime diverges from the PyTorch model in float64, "
               "or the artifact and the model return different numbers of outputs."),
    "TS623": (WARNING, "conform_suspect",
              "The artifact's output error is above its calibrated limit but below the divergent cutoff."),
    "TS624": (ERROR, "conform_decision_flips",
              "Per row decisions of the artifact differ from the float64 model beyond near ties."),
    "TS625": (ERROR, "conform_conversion_fault",
              "The file itself, evaluated in float64, computes something else than the model: the "
              "conversion changed the math (named module when localized)."),
    "TS626": (ERROR, "conform_runtime_fault",
              "The file is right in float64 at the blamed module, and the runtime computes it wrongly."),
    "TS627": (WARNING, "conform_lower_precision",
              "The runtime's error is what a correct float16 implementation shows: it computes the "
              "float32 file in float16."),
    "TS628": (WARNING, "conform_off_target_nodes",
              "Some nodes ran off the requested device (provider fallback, outside the delegate or "
              "accelerator); each one is named."),
    "TS629": (WARNING, "conform_residency_unknown",
              "The runtime does not say where nodes ran, so silent fallback is not ruled out."),
    "TS630": (WARNING, "conform_observer_effect",
              "An instrumented run (profiling, preserved tensors, extra outputs) changed the outputs "
              "beyond run to run noise; its per node data is marked untrusted."),
    "TS631": (WARNING, "conform_not_localized",
              "The output is wrong but no single mapped module is at fault, or the format keeps no "
              "module names."),
    "TS632": (ERROR, "conform_golden_invalid",
              "A golden bundle is missing, damaged (a file's sha256 differs) or of an unknown version."),
    "TS633": (ERROR, "conform_baseline_regressed",
              "Rerun after a change: outputs moved and are now beyond the float64 tolerance; the "
              "fingerprint changes and the first changed module are named."),
    "TS634": (WARNING, "conform_baseline_changed",
              "Rerun after a change: outputs moved but still conform; the fingerprint changes and the "
              "first changed module are named."),
    "TS635": (ERROR, "conform_artifact_mismatch",
              "The artifact given is not the one the golden bundle was written for (sha256 differs)."),
    "TS636": (ERROR, "conform_runtime_failed",
              "The runtime could not load or run the artifact; its error is given."),
    "TS637": (ERROR, "conform_inputs_mismatch",
              "The model's example inputs and the artifact's signature have different numbers of inputs."),
    "TS638": (INFO, "conform_meaning_unavailable",
              "The file's float64 meaning could not be evaluated (an op without a float64 rule), so "
              "conversion and runtime faults are not told apart."),
    "TS639": (INFO, "conform_baseline_identical",
              "Rerun after a change: outputs bit for bit identical to the recording; fingerprint "
              "changes are listed."),
    # truestar evidence: the reproducibility evidence report (docs/EVIDENCE_REPORT.md)
    "TS710": (ERROR, "evidence_input_invalid",
              "An input to the evidence report cannot be used: missing, of an unknown kind, not a "
              "Truestar .tstar artifact, or no conform bundle for the artifact was given."),
    "TS711": (ERROR, "evidence_artifact_mismatch",
              "A conform bundle was written for another artifact (sha256 differs); it is listed in the "
              "integrity manifest and left out of every table."),
    "TS712": (ERROR, "evidence_inputs_differ",
              "A conform bundle holds other inputs or outputs than the first one, so its bits are not "
              "compared; its float64 verdicts are still shown."),
    "TS713": (ERROR, "evidence_bits_differ",
              "The same runtime gave different bits for the same artifact and inputs in two machine runs."),
    "TS714": (ERROR, "evidence_output_divergent",
              "A runtime's output is DIVERGENT from the float64 result, far beyond its threshold."),
    "TS715": (WARNING, "evidence_output_suspect",
              "A runtime's output is SUSPECT: above its float64 threshold, not far above it."),
    "TS716": (INFO, "evidence_one_host",
              "Every bundle comes from one host, so the same bits table shows run to run repeatability, "
              "not agreement across chips."),
    # truestar.nn, truestar.optim and train_step (docs/NN.md, docs/OPTIM.md)
    "TS760": (ERROR, "fit_bad_loss",
              "The loss function cannot make a training step: it is not a native function, has no "
              "parameter tree of that name, or its first result is not a float scalar."),
    "TS761": (ERROR, "fit_state_mismatch",
              "Model state was declared but the loss does not return (loss, new state) shaped like the "
              "state, or no initial state was given."),
    "TS762": (ERROR, "fit_bad_config",
              "An optimizer, clipping norm, precision or executor setting is invalid; the message names "
              "the accepted values."),
    "TS763": (ERROR, "fit_nonfinite_step",
              "A NaN or Inf in the loss or a gradient: the step was not applied, and the first op "
              "whose result is not finite (its operands finite) is named with the user's line."),
    "TS764": (ERROR, "fit_checkpoint_other_program",
              "A checkpoint was written by another step program (model, loss, optimizer settings or "
              "precision differ); its configuration is shown."),
    "TS765": (ERROR, "fit_checkpoint_mismatch",
              "A file is not a training checkpoint, or its tensors are missing, extra, misshapen or of "
              "another dtype; every problem is listed at once."),
    "TS766": (ERROR, "fit_mixed_precision_unsupported",
              "Mixed precision could not be applied to the loss program (for example it has a loop or "
              "a branch, which the autocast pass does not rewrite yet)."),

    # op coverage (docs/MODEL_COVERAGE.md, ir/importer_extra.py, scripts/op_coverage.py)
    "TS860": (ERROR, "import_setting_unsupported",
              "An ATen op the importer lowers was called with a setting the lowering cannot express "
              "exactly (avg_pool3d divisor_override, embedding_bag include_last_offset, recurrent "
              "projections or training dropout, output_padding not below the stride, reflect padding "
              "wider than the dim); the message names the op, the setting and the user's line."),
    "TS861": (ERROR, "import_size_not_fixed",
              "A lowering needs a fixed size that is symbolic here (a recurrent layer's sequence "
              "length, which is unrolled; an interpolated, padded or shuffled dim; a 3D depth; a linear "
              "algebra op's matrix size)."),

    "TS2162": (ERROR, "import_op_unsupported",
               "The import met ATen ops it has no lowering for (on the torch.export path or, after torch.export "
               "failed, on the traced import): nothing is imported and nothing is skipped; the message lists "
               "every such op with its graph node."),

    # refusals of the public API that carried no code before (scripts/refusal_audit.py, docs/AGENT_INTERFACE.md)
    "TS2163": (ERROR, "compile_fallback_refused",
               "A program compiled with allow_fallback=False has steps that would run on the float64 reference "
               "path instead of a Truestar kernel; the message names each op, its node and the reason. Nothing "
               "was compiled."),
    "TS2165": (ERROR, "export_refused",
               "The model cannot be exported as a .tstar artifact: it fails to import, draws random numbers, "
               "carries state between calls, has no tensor inputs, a dim declared dynamic did not stay "
               "symbolic, or the program holds something the .tstar format cannot store. No artifact was "
               "written."),
    "TS2167": (ERROR, "artifact_call_mismatch",
               "A loaded .tstar artifact was called with inputs that do not match its signature: their number, "
               "keywords, structure, dtype or shape."),
    "TS2168": (ERROR, "artifact_refused",
               "A .tstar artifact is refused on load or on this device: the file is not a valid artifact (wrong "
               "magic, unknown version, corrupted or inconsistent), it carries no device probe, the probe "
               "disagrees with the stored results, or the executor is not compiled and no tolerance was given."),
    "TS2169": (ERROR, "import_mutation_unsupported",
               "The imported model changes a tensor in place in a way value semantics cannot express: it "
               "mutates a program input or weight, a view of one, a view taken before an earlier change, or "
               "storage another value reads afterwards (or two example inputs share storage)."),
    "TS2170": (ERROR, "import_symbolic_size_unsupported",
               "A size in the exported graph is symbolic arithmetic the importer cannot write exactly: float "
               "arithmetic on a symbolic dim, a size that depends on data, or a tensor used as a size."),
    "TS2171": (ERROR, "import_operand_unsupported",
               "An ATen op in the exported graph has an operand or argument its lowering does not take (a "
               "non tensor operand, a missing argument, operand shapes its shape rule refuses, grouped query "
               "attention head counts that do not divide); the message names the graph node."),
    "TS2172": (ERROR, "ir_shape_mismatch",
               "An op's operands do not fit its shape rule (a shape, dtype or attribute mismatch found before "
               "anything runs); the message names the op, the reason and every operand type."),
    "TS2173": (ERROR, "native_function_refused",
               "A @truestar.native function cannot be translated: its source is unavailable, it uses a Python "
               "construct the front end does not take, a name is undefined, a value must be static, or a "
               "shape does not fit; the error's code field names the kind and the error points at the line."),
    "TS2174": (ERROR, "capture_arguments_invalid",
               "truestar.runtime.graphs capture was given options it cannot take (outputs, warmup, dynamic "
               "dims and buckets) or a call that does not fit what was captured (inputs, shapes, dtypes, "
               "devices)."),
    "TS2175": (ERROR, "capture_refused",
               "A function could not be recorded into a CUDA graph: it waits for the GPU on the host, writes "
               "to its inputs, or its recording does not fit on the GPU; nothing ran in its place."),
    "TS2176": (ERROR, "dlpack_exchange_refused",
               "A DLPack exchange through truestar.interop.dlpack would be wrong, unsafe or a hidden copy (a "
               "consumed capsule, a bad stream, a device, dtype or shape mismatch, negative strides, a tensor "
               "that requires grad); the error's code field names the kind."),
    "TS2177": (ERROR, "safetensors_refused",
               "A safetensors file or a load into a model is refused: a broken or truncated header, a bad "
               "index, a file not found, names or shapes that do not match the target, or a check of the "
               "loaded model that failed; every problem is listed and the error's code field names the kind."),
    "TS2178": (ERROR, "compiled_program_mismatch",
               "A compiled program disagrees with the float64 reference interpreter (end to end, or in a "
               "region); the message names the program, the region, the op and the value. The result was not "
               "returned."),
    "TS2179": (ERROR, "compiled_step_unavailable",
               "A compiled program cannot run a step: an op has neither a kernel lowering nor a reference "
               "implementation, or a loop ran past max_iterations or cannot terminate in the program's dtype."),

    # model families refused by name (coverage refresh, docs/MODEL_COVERAGE.md, ir/refusals.py)
    "TS862": (ERROR, "count_sized_op_in_graph_capture",
              "A program chain split at an op whose output size is a count of its input (nonzero, "
              "masked_select, argwhere) reads that count on the host between its programs, which a CUDA "
              "graph capture cannot hold; call it without graphed()."),
    "TS940": (ERROR, "moe_routing_unsupported",
              "The model has a mixture of experts layer Truestar does not lower (truestar.moe lowers routed "
              "top k experts stored as stacked gate_up_proj and down_proj with act(gate) * up, as in Mixtral, "
              "Qwen3 MoE, OLMoE and DeepSeek V3): nothing is imported; the message names the layer class, "
              "its path and why (transposed or biased experts, a clamped gate, per expert modules, expert "
              "capacity dropping)."),
    "TS941": (ERROR, "linear_attention_unsupported",
              "The model has a chunked linear attention or delta rule layer that Truestar does not lower "
              "(the older KimiDeltaAttention class, lightning attention, mLSTM, a Gated DeltaNet on a transformers "
              "without the module function the lowering replaces): nothing is imported; the message names "
              "the layer class, its path and why it was not lowered."),
    "TS942": (ERROR, "chunked_ssm_unsupported",
              "The model has a chunked selective state space layer that Truestar does not lower (Mamba 2 "
              "SSD on a transformers without mamba2_chunk_scan, or an SSD class with no lowering): nothing "
              "is imported (the Mamba 1 sequential scan is supported); the message names the layer class, "
              "its path and why it was not lowered."),
    "TS943": (ERROR, "moe_experts_forward_unknown",
              "An experts module of a mixture of experts layer runs a forward that is not the one implementation "
              "the MoE lowering reads: a subclass with a forward of its own over its parent's (steps added around "
              "the experts), a forward patched on the class or put on the instance. The lowering would replace "
              "it by the layout's static form without those steps, so nothing is imported; the message names "
              "the class, the forward and its parent."),
    "TS944": (ERROR, "moe_lowering_float64_mismatch",
              "The static form the MoE lowering would import for an experts module does not match the module's "
              "own forward in float64 on a small generated case (or the check could not run), so the forward "
              "computes steps the lowering does not read: nothing is imported; the message names the class and "
              "the error against the bound."),
    # Mamba 2 SSD and Gated DeltaNet layers lowered to linear_attention (ir/hf_linattn.py, P60)
    "TS1150": (ERROR, "linattn_lowering_call_unsupported",
               "A lowered Mamba 2 SSD or Gated DeltaNet layer, or the cached import of a model "
               "(truestar.ir.hf_cache), met what it does not cover: a one token update whose decay is not "
               "one value per head, or a cache layer that holds more than keys, values, convolution and "
               "recurrent states (sliding window, static, quantized, offloaded). Generation with a plain "
               "cache is lowered (docs/LINEAR_ATTENTION.md section 13)."),

    # vision and image generation coverage (docs/MODEL_COVERAGE.md, ir/refusals.py)
    "TS1260": (ERROR, "detection_postprocess_unsupported",
               "The model is a torchvision detector in eval mode (Faster, Mask or Keypoint R-CNN, RetinaNet, "
               "FCOS, SSD): proposal selection and post processing (top k, score threshold, non maximum "
               "suppression, RoI align on the kept boxes) return a number of boxes that depends on the "
               "values, so nothing is imported; the message names the module class and path. The backbone "
               "with its heads and the second stage on pooled features import on their own."),

    # engines and other frameworks as port candidates (docs/PORT_ENGINES.md)
    "TS640": (ERROR, "engine_op_divergent",
              "An engine graph node differs from the float64 replay of the same step on the "
              "engine's own inputs, with the GGUF's weights and settings and the engine's allowed "
              "rounding: an engine bug, not quantization or settings."),
    "TS641": (ERROR, "engine_setting_mismatch",
              "A model setting (rope theta, rope scaling, norm eps, head counts, dims) in the GGUF, "
              "or as the engine actually used it, differs from the reference."),
    "TS642": (ERROR, "engine_weight_layout",
              "A GGUF tensor holds a reference weight in another layout than the architecture "
              "needs (transposed, rows not permuted for its rotary convention) or with other values."),
    "TS643": (ERROR, "engine_weight_missing",
              "A reference weight has no GGUF tensor, or a GGUF tensor matches no reference weight."),
    "TS644": (INFO, "engine_quant_loss",
              "Quantization loss measured from float64 replays only (no engine involved): top 1 "
              "agreement, KL and per layer change; no decision changed beyond near ties."),
    "TS645": (WARNING, "engine_quant_flips",
              "The quantized weights themselves (float64 replay, no engine involved) change top 1 "
              "decisions beyond near ties: expected format loss, reported per type."),
    "TS646": (ERROR, "engine_tokenizer_mismatch",
              "The engine tokenizes the reference prompt into other ids than the reference "
              "(BOS added or missing, other pieces)."),
    "TS647": (ERROR, "engine_unavailable",
              "The engine library, the requested device or the model load is not available; "
              "nothing runs elsewhere instead."),
    "TS648": (ERROR, "engine_tap_unreadable",
              "An engine intermediate tensor needed for the replay could not be found or read "
              "(another graph naming or struct layout); no verdict is guessed."),
    "TS649": (WARNING, "engine_observer_effect",
              "The engine's logits with tensor taps differ from the untapped run, so per node data "
              "may not describe the untouched engine."),
    "TS650": (ERROR, "engine_reference_not_replayable",
              "Truestar's float64 replay of the architecture does not reproduce the reference "
              "model, or the GGUF architecture is not one Truestar replays."),
    "TS651": (ERROR, "engine_type_unsupported",
              "A GGUF tensor type that Truestar cannot decode exactly, or a quantization type the "
              "engine does not have."),
    "TS652": (ERROR, "framework_unavailable",
              "A candidate framework or backend (JAX, Flax, Keras with a given backend) is not "
              "installed or failed to start, or the framework kind is not one Truestar knows; "
              "nothing runs elsewhere instead."),
    "TS653": (ERROR, "framework_port_divergent",
              "A candidate layer in another framework, run alone on the reference layer's inputs, "
              "computes differently from the reference layer."),
    "TS654": (WARNING, "framework_port_suspect",
              "A candidate layer in another framework differs from the reference by more than "
              "float64 noise but less than a divergence."),
    "TS655": (ERROR, "framework_weights_unmatched",
              "Reference weights with no counterpart in the candidate framework's model, or "
              "candidate weights matching no reference weight."),
    "TS656": (ERROR, "framework_backend_divergent",
              "The same multi backend model gives another answer on one of its backends while "
              "another backend matches the reference."),
    "TS658": (INFO, "framework_lower_precision",
              "Candidate modules return float32 where the reference runs float64 (for example Keras forces "
              "64 bit results to 32 bit on its jax and torch backends); their thresholds use float32 noise."),
    "TS657": (ERROR, "engine_output_divergent_unattributed",
              "The final output differs beyond the explained quantization loss but no step, "
              "setting or weight is to blame."),

    "TS700": (ERROR, "kernel_config_resources",
              "A GPU launch config needs more local memory (spilled registers) than this GPU "
              "allows; it is refused before launch instead of failing inside the CUDA context. "
              "The tuner skips it; a default or forced config raises."),

    # Metal backend of the kernel layer and the compiled executor (docs/METAL.md)
    "TS840": (ERROR, "metal_unavailable",
              "Metal kernels were requested on a machine that cannot run them (not macOS, no MPS "
              "device, or a torch without torch.mps.compile_shader); nothing falls back to another device."),
    "TS841": (ERROR, "metal_float64_unsupported",
              "A kernel or model needs float64 arithmetic, which Metal does not have, or another float "
              "dtype than float32, float16 or bfloat16; it is refused before any launch."),
    "TS842": (ERROR, "metal_checks_unsupported",
              "Compiled in checks (sentinels) were requested for a Metal kernel; they are not generated "
              "for Metal yet."),
    "TS843": (ERROR, "metal_compile_failed",
              "The Metal compiler rejected Truestar's generated source for a kernel (a Truestar bug); "
              "the message names the kernel and the source file."),
    "TS844": (INFO, "metal_simdgroup_unavailable",
              "SIMD group matrices did not compile or did not compute an 8 x 8 product correctly on this "
              "device, so contraction kernels use threadgroup tiles with plain multiply adds."),
    "TS845": (ERROR, "metal_size_limit",
              "A Metal launch needs a size, stride or thread count beyond the 32 bit range its kernels use."),

    # AMD GPUs, ROCm and HIP (docs/ROCM.md)
    "TS880": (ERROR, "rocm_target_unknown",
              "An AMD target was named that the target table does not know; on a machine with that "
              "GPU the target is read from the device instead."),
    "TS881": (ERROR, "rocm_compile_failed",
              "Triton's AMD backend could not compile a kernel for an AMD target; the message names "
              "the kernel, its loop shape, the function, the launch config and the target."),
    "TS882": (ERROR, "rocm_lds_over_limit",
              "A compiled launch config needs more LDS (shared memory) than one workgroup has on the "
              "AMD target; it is refused before any launch."),
    "TS883": (ERROR, "rocm_unavailable",
              "ROCm was asked for but torch here is not a ROCm build or sees no AMD GPU; nothing "
              "falls back to another device."),
    "TS884": (INFO, "rocm_tf32_unavailable",
              "TF32 was allowed but the AMD target has no TF32 (xf32) dot in Triton, so float32 dots "
              "run as strict IEEE float32."),
    "TS885": (INFO, "rocm_compiled_not_run",
              "A kernel was compiled for an AMD target without running it; nothing about its "
              "results is verified until it runs on that GPU."),
    "TS886": (INFO, "rocm_default_relieved",
              "The default launch config spilled registers on the AMD GPU, so the first config of "
              "the relief ladder that does not spill (more waves, fewer stages, smaller tiles) is "
              "used; it is verified like any other config."),

    # NVIDIA targets built ahead of time without the GPU (truestar.kernel.nvaot, docs/DAY_ONE.md)
    "TS887": (ERROR, "nv_aot_compile_failed",
              "A kernel did not compile or assemble for an NVIDIA target named ahead of time (sm_80, "
              "sm_90), or its PTX names another chip; the message names the kernel, function, "
              "launch config and target."),
    "TS888": (ERROR, "nv_aot_smem_over_limit",
              "A launch built ahead of time for an NVIDIA target needs more shared memory than one "
              "block may use on that target; it would be refused at load on that GPU."),
    "TS889": (INFO, "nv_aot_compiled_not_run",
              "A kernel was built for an NVIDIA target without running it; nothing about its "
              "results is verified until it runs on that GPU."),
    "TS890": (INFO, "nv_default_relieved",
              "The default launch config needed local memory (spilled registers) on the NVIDIA GPU, so "
              "the first config of the relief ladder that needs none (more warps, fewer stages, smaller "
              "tiles; never the K walk; an attention fewer stages only, and if it still spills it is built spilling "
              "with this note) is used; it is verified like any other config."),

    # chunked linear attention and SSM kernels (docs/LINEAR_ATTENTION.md, truestar.linattn, P53)
    "TS1060": (ERROR, "linattn_kernel_mismatch",
               "A chunked linear attention or state space kernel disagrees with the float64 "
               "sequential recurrence on its first call check (LinAttnMismatchError)."),
    "TS1061": (ERROR, "linattn_call_refused",
               "linear_attention refused a call: bad shapes, rule or beta, a device or dtype the "
               "requested implementation does not run, or a launch config it does not compile."),
    "TS1062": (WARNING, "linattn_chain_error_growth",
               "chain_error: the error against float64 of the last quarter of chunks is more than 4x "
               "that of the first quarter, so the state carries a growing error along the chunk chain."),
    "TS1063": (ERROR, "linattn_deterministic_chunk",
               "Deterministic mode pins the chunk size (the reduction order); a different chunk or a "
               "config without the pinned chunk was asked for and refused."),

    # precision planner (docs/PRECISION.md)
    "TS660": (INFO, "precplan_verified",
              "The per layer precision plan keeps decision flips against float64 within the "
              "budget on the calibration inputs and on the held out inputs."),
    "TS661": (WARNING, "precision_plan_tightened",
              "A plan within budget on the calibration inputs flipped too many held out "
              "decisions, so the calibration budget was tightened until both held."),
    "TS662": (ERROR, "precision_budget_unreachable",
              "No plan keeps the flip budget, not even float32 everywhere; the plan is float32 "
              "everywhere and the budget is reported as not met."),
    "TS663": (INFO, "precision_range_excluded",
              "truestar range found values that leave a 16 bit dtype's range or lose their "
              "digits in it, so those units never get that activation dtype."),
    "TS664": (ERROR, "precision_kernel_rejected",
              "A quantized kernel failed its exact check against the dequantized float64 "
              "product on a layer's own inputs; the candidate is removed as a kernel bug, never "
              "counted as format loss."),
    "TS665": (INFO, "precision_candidate_unavailable",
              "A precision cannot run for this layer on this GPU (shape or kernel limits); it is "
              "named and nothing is substituted for it."),
    "TS666": (ERROR, "precision_plan_mismatch",
              "A saved plan was applied to a model whose units or weights differ from the model "
              "it was made for."),
    "TS667": (INFO, "precision_units_tied",
              "Code between units mixes dtypes in an op that does not promote, so those units "
              "share one activation dtype (or stay float32)."),
    "TS668": (WARNING, "precision_range_unavailable",
              "The range check could not run on this model; range safety rests on measurement "
              "and verification only."),
    "TS669": (ERROR, "precision_needs_cuda",
              "The planner times real kernels and needs a CUDA GPU; nothing is planned on the "
              "CPU."),
    "TS670": (WARNING, "precision_baseline_faster",
              "A uniform precision baseline keeps the budget and measured faster than the plan."),

    # cross chip fingerprint (docs/CROSS_CHIP.md)
    "TS740": (ERROR, "fingerprint_data_mismatch",
              "A saved fingerprint weights or inputs file no longer matches its manifest; nothing ran."),
    "TS741": (ERROR, "fingerprint_not_run_to_run",
              "In deterministic mode two calls of the compiled program gave different bits on this GPU."),
    "TS742": (WARNING, "fingerprint_arm_failed",
              "A fingerprint arm or row raised (for example an unsupported dtype on this GPU); the error "
              "is recorded and that row has no hash."),
    "TS743": (ERROR, "fingerprint_claim_differs",
              "A claimed row (deterministic mode in float32 with TF32 off, or the portable arm) has different "
              "bits in two fingerprints of the same Truestar version and commit: the cross chip claim "
              "does not hold for it under the recorded conditions."),
    "TS744": (ERROR, "fingerprint_inputs_differ",
              "The two fingerprints started from different weights or inputs, so their outputs are not "
              "comparable."),
    "TS745": (INFO, "fingerprint_settings_differ",
              "The two fingerprints ran with different settings (TF32, deterministic algorithms, tuning, "
              "cache); each one is named."),
    "TS746": (INFO, "fingerprint_unclaimed_differs",
              "Rows that carry no claim differ between the two fingerprints (eager, torch.compile, compiled "
              "default mode, deterministic float16, bfloat16 or TF32, or two files of different Truestar "
              "code); recorded, not a finding."),
    "TS747": (INFO, "fingerprint_env_differs",
              "The two fingerprints come from different GPUs, drivers or software versions; each one is "
              "named."),
    "TS748": (INFO, "fingerprint_row_missing",
              "Some fingerprint rows are present in one file only."),
    "TS749": (ERROR, "fingerprint_bad_file",
              "A file given to fingerprint compare is not a fingerprint."),
    "TS750": (WARNING, "fingerprint_data_not_golden",
              "The weights or inputs a fingerprint case built on this machine differ from the pinned "
              "hashes, so its outputs cannot be compared with other machines'."),

    "TS702": (WARNING, "prefix_cache_divergent",
              "A run with a cached prefix gives other bits than one full prefill of the whole sequence; "
              "the first token and layer that differ are named (truestar prefixcheck, docs/PREFIX_CHECK.md)."),
    "TS703": (ERROR, "prefix_cache_wrong",
              "Against a float64 reference, the cached prefix run is less accurate than the full prefill by "
              "more than the tolerance: not only rounded differently."),
    "TS704": (INFO, "prefix_cache_bitwise",
              "The cached prefix run gives the full prefill's bits."),

    # truestar serve: the LLM server whose answers do not change with batching (docs/SERVE.md)
    "TS1400": (INFO, "serve_bitwise_invariant",
               "A request gave the same tokens and logprobs bit for bit alone, batched with 7 others, with the "
               "prefix cache on and off and with chunked prefill on and off (truestar serve --check)."),
    "TS1401": (ERROR, "serve_invariance_broken",
               "A request's tokens or logprobs changed with the batch it ran in, the prefix cache or chunked "
               "prefill; the scenario and the first token that differs are named."),
    "TS1402": (ERROR, "serve_reference_mismatch",
               "The float32 server's greedy tokens differ from the float64 reference server's at a token that "
               "is not a near tie, or the reference server differs from a forward with no cache."),
    "TS1403": (ERROR, "serve_capacity_exceeded",
               "A request was refused: prompt plus max_tokens exceed the model length, the KV block pool, or "
               "(without chunked prefill) the tokens per step."),
    "TS1404": (ERROR, "serve_bad_request",
               "A request was refused before it ran: a malformed field, or a parameter the server does not implement "
               "asked for something other than its default (n, echo, penalties, logit_bias, ...); never ignored "
               "silently."),
    "TS1405": (INFO, "serve_seed_assigned",
               "A sampled request came without a seed; the server drew one and returned it, so the request can "
               "be replayed exactly."),
    "TS1406": (WARNING, "serve_compile_fallback",
               "The compiled serving step runs some ops outside Truestar kernels (fallbacks); the guarantee check "
               "still decides whether answers are invariant."),
    "TS1407": (ERROR, "serve_executor_unavailable",
               "The requested serving executor (cuda, or cpu without numba) cannot run on this machine."),
    "TS1408": (INFO, "serve_reference_agrees",
               "The float32 server's greedy tokens equal the float64 reference server's, and the reference server "
               "equals a plain forward with no KV cache."),
    "TS1409": (WARNING, "serve_baseline_not_invariant",
               "Reserved, not reported by any command yet: the eager PyTorch baseline gave a request other bits batched than alone (measured by "
               "scripts/bench_serve.py); shown for contrast with truestar serve."),
    "TS1436": (ERROR, "serve_request_failed",
               "A request that was accepted failed while it ran (HTTP 500): the step raised, and every running "
               "and waiting request was failed and released so none hangs; the message carries the cause."),
    "TS1437": (ERROR, "serve_logits_nonfinite",
               "The logits of a sampled token were not finite (NaN or infinity), so no token can be drawn from "
               "them; the request fails rather than return a made up token."),
    "TS1438": (ERROR, "serve_check_failed",
               "truestar serve --check could not complete for a reason other than an unavailable executor; the "
               "message names the exception."),
    "TS1439": (ERROR, "serve_decode_buckets_invalid",
               "Decode buckets were refused: no size, a size that is not a positive int or is declared twice, an "
               "unknown pad or layout, or a largest size other than the rows per step (max_rows)."),
    "TS1530": (ERROR, "serve_checkpoint_unsupported",
               "truestar serve --model: the checkpoint needs a setting the serve step model does not implement "
               "(a rope scaling, sliding windows, q/k norms, soft caps, experts, another activation or norm, ...); "
               "every such setting is named, nothing is approximated."),
    "TS1531": (ERROR, "serve_tokenizer_missing",
               "truestar serve --model: text in and out needs the folder's tokenizer.json and the tokenizers "
               "library."),
    "TS1510": (ERROR, "paged_attention_bad_operands",
               "The fused paged attention (serve/paged.py) was given operands it does not take: q [N, H, D], "
               "slot major pools [P, L, HKV, D] with P whole blocks, table [N, M], pos [N, 1], H a multiple of "
               "HKV, matching head dims and row counts."),

    # low precision formats: FP8 variants, MX, keyed stochastic rounding (docs/QUANT.md)
    "TS1000": (ERROR, "fp8_variant_mismatch",
               "An FP8 artifact's variant (OCP or FNUZ) is not the target GPU's native FP8: the "
               "same bits decode to other values there (a normal E4M3 code is worth half under "
               "FNUZ)."),
    "TS1001": (WARNING, "fp8_variant_ambiguous_name",
               "An FP8 dtype name does not say whether it is OCP FP8 or FNUZ FP8."),
    "TS1002": (INFO, "fp8_variant_inferred",
               "An FP8 tensor's variant was not named; it was inferred from codes that only one "
               "variant allows."),
    "TS1003": (ERROR, "fp8_variant_bits_conflict",
               "An FP8 tensor is named one variant but holds codes that only the other variant "
               "uses as values."),
    "TS1004": (WARNING, "fp8_variant_undetermined",
               "Neither an FP8 tensor's name nor its codes decide whether it is OCP or FNUZ."),
    "TS1005": (INFO, "fp8_target_unknown",
               "The target GPU's native FP8 variant is not known to Truestar; no variant "
               "comparison was made."),
    "TS1006": (ERROR, "sround_bits_differ",
               "A stochastic rounding kernel's codes differ from the keyed reference, which knows "
               "every random draw."),
    "TS1007": (ERROR, "sround_biased",
               "Keyed stochastic rounding failed the statistical test: its mean error or variance "
               "over many draws is not that of unbiased rounding."),
    "TS1008": (ERROR, "mx_scale_differs",
               "An MX quantizer's shared block scales differ from the declared scale rule."),
    "TS1009": (ERROR, "mx_element_differs",
               "An MX quantizer's element codes are not round to nearest even of the input over "
               "its own block scale."),

    # training numerics: Muon, low precision GEMM training, invariant sentinels, attention logit bound
    # (docs/TRAIN_NUMERICS.md, ledger row P52)
    "TS1040": (ERROR, "muon_orthogonality_exceeded",
               "A Muon update is farther from the float64 result of its Newton Schulz iteration than the "
               "rounding of its dtype allows: the iteration or its kernel is wrong, not just imprecise."),
    "TS1041": (INFO, "muon_orthogonality",
               "The orthogonality of a Muon update against float64: the iteration's intended distance from "
               "the polar factor and the rounding its dtype adds, each measured."),
    "TS1042": (ERROR, "lowp_gemm_kernel_error",
               "A low precision training GEMM (forward, input gradient or weight gradient) is off the "
               "float64 product of its own dequantized operands by more than float32 accumulation allows."),
    "TS1043": (WARNING, "lowp_weight_inconsistent",
               "The input gradient of a low precision linear multiplies by other weight values than the "
               "forward did (per channel or 1D block scales of W and W^T differ), so the gradient is the "
               "gradient of another weight."),
    "TS1044": (WARNING, "lowp_gradient_over_budget",
               "Reserved, not reported by any command yet: a layer's weight gradient in the low precision recipe is farther from float64 than the "
               "budget, so the plan keeps it in higher precision."),
    "TS1045": (INFO, "lowp_format_unavailable",
               "Reserved, not reported by any command yet: a low precision training format is not available here (not in truestar.quant, or no "
               "kernel for this GPU); it is named and nothing is substituted for it."),
    "TS1047": (ERROR, "invariant_prob_rows",
               "Rows of a softmax output do not sum to one within the tolerance derived from their dtype "
               "and length."),
    "TS1048": (ERROR, "invariant_softmax_grad_rows",
               "Rows of a softmax input gradient do not sum to zero (to delta (1 - sum p)) within the "
               "dtype derived tolerance: the gradient used other probabilities than its delta (a stale or "
               "requantized delta) or the kernel is wrong."),
    "TS1049": (ERROR, "invariant_normalized_rows",
               "Rows normalized as x / sum(x) (router gates) do not sum to one within the dtype derived "
               "tolerance."),
    "TS1051": (INFO, "logit_bound_safe",
               "Proven from the weights: no input the norm in front can produce makes an attention logit "
               "leave the target format's finite range."),
    "TS1052": (WARNING, "logit_bound_may_overflow",
               "The weight based upper bound of an attention logit is outside the target format's range, "
               "but no constructed input reaches it yet."),
    "TS1053": (ERROR, "logit_overflow_reachable",
               "A valid input (built from the weights and run through the real modules) gives an attention "
               "logit outside the target format's range; running attention in that format is refused."),

    # canonical reduction tree for tensor parallel (truestar.parallel.tree, docs/PARALLEL.md, Bitwise tensor parallel)
    "TS1100": (INFO, "tp_tree_bitwise",
               "The tensor parallel step through the canonical reduction tree is bitwise equal to the one "
               "device step: loss, output, every gradient and every updated weight on every rank."),
    "TS1101": (ERROR, "tp_tree_differs",
               "A value of the tensor parallel step through the canonical tree differs bitwise from the one "
               "device step; the first ones are named."),
    "TS1102": (ERROR, "tp_tree_unsplittable",
               "The canonical tree cannot split this layout or layer (a split axis that does not cut into "
               "tp's odd factor of equal blocks, or tp's power of two part not dividing a block's group "
               "count); nothing was approximated."),
    "TS1103": (INFO, "tp_plain_differs",
               "For contrast, the plain tensor parallel step (F.linear, rank order sums) differs from its one "
               "device step; recorded, not a finding about the tree."),
    # min cut recompute and host offload (truestar.compiler.mincut_offload, docs/MEMORY.md, P55)
    "TS1110": (INFO, "recompute_mincut_plan",
               "Values to recompute were chosen by a minimum cut over the forward values backward needs; "
               "the plan lists them with their recompute work."),
    "TS1111": (INFO, "recompute_offload_plan",
               "Values stored across the forward and backward parts are copied to pinned host memory and "
               "back at positions fixed at compile time."),
    "TS1112": (ERROR, "offload_reload_mismatch",
               "A value reloaded from host memory is not bitwise equal to the value that was offloaded; the "
               "result was not returned."),
    "TS1113": (ERROR, "offload_unavailable",
               "Host offload was asked for a program that does not run on CUDA (it needs pinned host memory "
               "and a copy stream)."),
    # persistent compile cache (truestar.compile_cache, docs/COMPILER.md, Compile cache)
    "TS1350": (INFO, "compile_cache_hit",
               "A first call was accepted from a compile cache record that a verified call of this same "
               "process wrote or rechecked: the same kernel binaries ran and the outputs are bitwise equal to "
               "the recorded ones. A record from another process is accepted only through its check receipt "
               "(TS1356)."),
    "TS1351": (WARNING, "compile_cache_entry_unreadable",
               "A compile cache entry failed to parse, has another format version or a wrong digest; it was "
               "ignored, deleted and is rebuilt."),
    "TS1352": (INFO, "compile_cache_trimmed",
               "The compile cache was over its size cap (TRUESTAR_CACHE_MAX_MB); the least recently used "
               "entries were deleted."),
    "TS1353": (WARNING, "compile_cache_write_failed",
               "A compile cache record could not be written (read only or full disk); the call itself "
               "succeeded and the next process verifies again."),
    "TS1354": (INFO, "compile_cache_replay_mismatch",
               "A compile cache record existed for these inputs but the unchecked call launched other kernel "
               "binaries or returned other bits; the call was verified in full instead."),
    "TS1355": (INFO, "compile_cache_rechecked",
               "A compile cache record from another process existed for this first call and "
               "TRUESTAR_RECHECK=1 was set; the call was verified against float64 again and the record "
               "agreed with it: the same kernel binaries and the same output bits."),
    "TS1356": (INFO, "check_receipt_reused",
               "The float64 check of the first ever call with this exact key (program digest, kernel "
               "binary digests, GPU model, driver, stack) stands for this first call: its sealed receipt "
               "held, and this run launched the same kernel binaries and gave the recorded output bits. "
               "The result records the reuse with the receipt's key and date."),
    "TS1357": (WARNING, "check_receipt_refused",
               "A check receipt was found for this first call but its seal does not hold (edited, made on "
               "another machine, or the receipt key cannot be read); it was not reused, the call was checked "
               "against float64 again and a new receipt written."),
    "TS1358": (ERROR, "program_image_failed",
               "A program image could not be used: a CUDA driver call of its loader failed, or an output "
               "would land in a strided input or at a misaligned address. The call is not replayed from the "
               "image; the plan path runs it as before (docs/COMPILER.md, Program images)."),

    "TS705": (ERROR, "spec_rows_variant",
              "The target's logits for a row depend on how many query rows the call has: speculative "
              "decoding with it would not give the tokens of plain greedy decoding (truestar.specdec)."),
    "TS706": (INFO, "spec_rows_invariant",
              "The target gives the same bits with one query row and with the verify width: speculative "
              "greedy decoding returns plain greedy decoding's tokens."),
    "TS701": (ERROR, "kv_quant_unsupported",
              "A quantized KV cache was asked for in a format, layout or shape the decode kernel "
              "cannot run (truestar.kvquant); nothing falls back to another path."),

    # lean test on rounding errors and the summation order probe (docs/BIAS.md, docs/ORDERPROBE.md);
    # TS960 to TS979 are reserved for them
    "TS960": (ERROR, "kernel_errors_lean",
              "A compiled Truestar kernel's errors against float64 are within the size tolerance but "
              "lean one way (mean signed error beyond what unbiased round to nearest allows, and above "
              "1/64 of the tolerance); the kernel was refused."),
    "TS961": (WARNING, "module_errors_lean",
              "A module's own errors on this backend are within the size threshold but lean one way "
              "(toward zero, or toward one infinity) beyond what unbiased round to nearest allows; "
              "training adds such a push up over many steps."),
    "TS962": (INFO, "order_recovered",
              "The order probe recovered the summation order a backend uses for a reduction, and the "
              "recovered order replayed in exact arithmetic predicts the backend's result bit for bit."),
    "TS963": (WARNING, "order_not_repeatable",
              "The same probe input gave different results across runs on this backend: the reduction "
              "order is not fixed (atomics or a run dependent split)."),
    "TS964": (WARNING, "order_unresolved",
              "The order probe could not explain a backend's result with any order it recovers "
              "(fused multiply adds with other rounding, wider accumulators, or a non tree method)."),
    "TS965": (INFO, "orders_differ",
              "Two backends sum the same reduction in different orders, which is why their float "
              "results can differ bit for bit while both are correct."),
    "TS966": (WARNING, "tf32_inputs_lean",
              "A Truestar kernel compiled with allow_tf32 leans toward zero: the TF32 tensor cores "
              "truncate float32 operands instead of rounding them. Reported, not refused (the caller "
              "chose TF32); compile in strict float32 where a lean matters, such as training."),

    # saved Qualcomm AI Hub outputs of the fixed battery, judged here (truestar conform qaihub,
    # docs/QAIHUB.md)
    "TS920": (ERROR, "qaihub_bundle_invalid",
              "The AI Hub results directory cannot be read, is from another battery version, or a "
              "file in it does not match its run."),
    "TS921": (ERROR, "qaihub_inputs_mismatch",
              "A model's recorded input hash differs from the inputs this battery regenerates, so its "
              "runs are not judged."),
    "TS922": (ERROR, "qaihub_run_failed",
              "A compile or inference job failed, so the run has no output to judge."),
    "TS923": (WARNING, "qaihub_float32_ran_float16",
              "A float32 model ran at float16 level on the device: every tap within 4x of the "
              "sim:ieee-f16 prediction (on a Hexagon v73 or v81 NPU: of sim:hexagon or sim:ieee-f16, "
              "whichever is larger), so float16 arithmetic, not float32."),
    "TS924": (ERROR, "qaihub_beyond_float16",
              "A tap's error against float64 is more than 4x what correct float16 arithmetic "
              "(sim:ieee-f16) gives on the same model and inputs, and on a Hexagon v73 or v81 NPU "
              "also more than 4x what sim:hexagon gives."),
    "TS925": (INFO, "qaihub_float32_on_accelerator",
              "A run asked for the NPU or GPU but every tap is float32 accurate: it ran on the CPU or "
              "in float32 (the per layer placement is named)."),
    "TS926": (WARNING, "qaihub_int8_one_step",
              "An INT8 layer, replayed from the device's own input, has elements one step from the "
              "intended arithmetic (ONNX QLinear)."),
    "TS927": (ERROR, "qaihub_int8_divergent",
              "An INT8 layer, replayed from the device's own input, has an element more than one "
              "step from the intended arithmetic."),
    "TS928": (INFO, "qaihub_int8_convention",
              "An INT8 layer matches another truestar.intref convention better than ONNX QLinear "
              "(the convention is named)."),
    "TS929": (ERROR, "qaihub_output_missing",
              "A tap the battery defines is missing from a run's outputs or has the wrong size."),

    # saved accelerator outputs of the fixed battery, judged here (truestar conform tpu, docs/TPU.md)
    "TS900": (ERROR, "tpu_bundle_invalid",
              "The battery output directory cannot be read, is from another battery version, or a "
              "file in it does not match its case."),
    "TS901": (ERROR, "tpu_case_divergent",
              "A battery case's saved output is outside even the bfloat16 budget against the "
              "float64 reference: the result is wrong, not just imprecise."),
    "TS902": (WARNING, "tpu_float32_reduced_precision",
              "A float32 battery case computed at bfloat16 or TF32 level (on a TPU usually the "
              "default matmul precision: one bfloat16 pass per product), or a float32 matmul inside "
              "its budget but more than 3 bits below float32 rounding (three bfloat16 passes)."),
    "TS903": (WARNING, "tpu_not_bitwise_stable",
              "Identical calls of the same compiled case gave different bits."),
    "TS904": (ERROR, "tpu_inputs_mismatch",
              "The run's recorded input hash differs from the inputs this battery regenerates, so "
              "its outputs are not judged."),
    "TS905": (WARNING, "tpu_elementwise_ulp_high",
              "An elementwise function is float32 accurate overall but its worst element is more "
              "than 4 ulp off the correctly rounded value."),
    "TS906": (ERROR, "tpu_case_failed",
              "A battery case raised on the accelerator, so it has no output to judge."),

    # device breadth: Windows ML EPs, LiteRT NPU, WebNN, QAIRT range modes (ledger row P56)
    "TS1120": (ERROR, "winml_session_on_cpu",
               "ONNX Runtime could not create the requested Windows ML execution provider for this "
               "graph and ran it on its CPU EP; nothing from this run is reported as that EP's."),
    "TS1121": (WARNING, "winml_nodes_on_cpu",
               "Some compute nodes ran on ONNX Runtime's CPU EP, not on the requested Windows ML "
               "execution provider; they are named, and the result is that EP plus CPU."),
    "TS1122": (WARNING, "winml_nondeterministic",
               "Two identical runs on a Windows ML execution provider gave different outputs."),
    "TS1123": (INFO, "winml_ep_host_runtime",
               "A Windows ML catalog EP was registered into an ONNX Runtime build other than the one "
               "Windows ML ships; the EP's own kernels ran, the host runtime's version is named."),
    "TS1124": (WARNING, "litert_npu_partial",
               "LiteRT put only part of the graph on the NPU; the operators left outside the NPU "
               "partitions ran on the CPU or GPU fallback and are named."),
    "TS1125": (ERROR, "litert_npu_silent_cpu",
               "The NPU was requested but LiteRT never loaded an NPU compiler or dispatch library, "
               "so the whole model ran on its CPU fallback while is_fully_accelerated() said True."),
    "TS1126": (INFO, "litert_npu_static_partition",
               "An ahead of time compiled LiteRT file was read without an NPU: its NPU dispatch "
               "partitions and the operators outside them are listed from the file alone."),
    "TS1127": (ERROR, "webnn_unsupported_op",
               "An ONNX node has no WebNN translation in Truestar, so the graph was not run on "
               "WebNN; nothing is replaced by another backend."),
    "TS1128": (WARNING, "webnn_nondeterministic",
               "Two identical WebNN runs in the browser gave different outputs."),
    "TS1129": (ERROR, "webnn_context_failed",
               "The browser could not create a WebNN context or build the graph for the requested "
               "device type."),
    "TS1130": (INFO, "qairt_mode_reproduced",
               "A device's quantized tensor is reproduced bit for bit by one QAIRT range mode and "
               "tie rule (named)."),
    "TS1131": (WARNING, "qairt_one_step_in_mode",
               "A device's quantized tensor uses one QAIRT range mode's grid but some elements differ "
               "by exactly one step: a tie or input rounding difference, not a kernel bug."),
    "TS1132": (ERROR, "qairt_mode_unexplained",
               "No QAIRT range mode and tie rule explains a device's quantized tensor: the encoding "
               "came from elsewhere, or values differ by more than a step (look at the kernel)."),
    "TS1133": (WARNING, "qairt_not_on_grid",
               "The device values are not on one quantization grid, so no range mode can be "
               "attributed."),

    # sim:hexagon fitted to real Snapdragon outputs (docs/DEVICES.md section 7)
    "TS1140": (INFO, "hexagon_fitted_op",
               "sim:hexagon computed an op with the behaviour fitted to real Snapdragon NPU outputs "
               "(GELU: the device's approximation, fused with the linear layer before it; softmax "
               "and attention: the device's normaliser); the fit, its range and its held out error "
               "are in docs/DEVICES.md section 7."),
    "TS1141": (INFO, "hexagon_op_unmeasured",
               "sim:hexagon computed an op whose device behaviour Truestar has not modelled as "
               "correct float16 (named, with what is known: GELU with approximate='tanh' and "
               "log_softmax were not measured on the device)."),
    # dynamic shapes: one compile per range, checks per bucket (docs/DYNAMIC_SHAPES.md)
    "TS1420": (ERROR, "dynamic_shape_out_of_range",
               "A call's symbolic dim is outside its declared range (or its shapes do not fit the "
               "program): refused, never recompiled."),
    "TS1421": (ERROR, "dynamic_bitwise_needs_deterministic",
               "Bitwise equality with the static compile was asked for without deterministic launches; "
               "split K and tuned reduction blocks would make a shape's bits depend on the GPU and history."),
    "TS1422": (ERROR, "dynamic_buckets_invalid",
               "A bucket list is not increasing, starts below the dim's minimum or does not cover its "
               "declared maximum."),
    "TS1423": (ERROR, "dynamic_bitwise_library_op",
               "Bitwise equality with the static compile was asked for on a program that runs library "
               "ops (cuDNN chooses algorithms by shape), which Truestar cannot pin: asked for with "
               "library=, or an op the kernel rules cannot take with a symbolic dim (the step is named)."),
    "TS1424": (ERROR, "dynamic_declaration_invalid",
               "The dynamic dims declaration does not match the model or program (unknown dim, missing "
               "examples, no symbolic dim, or a range torch.export changed)."),
    "TS1425": (ERROR, "dynamic_conv_symbolic_channels",
               "A convolution sums over a symbolic channel dim whose range includes counts below 16: the "
               "static compile of such a count loops over a flat K, the symbolic one over taps and channel "
               "blocks, so the summation order (and the bits) would differ."),
    "TS1426": (ERROR, "dynamic_static_bits_differ",
               "At a shape the dynamic program's result is not bitwise the static compile's (found by "
               "prove); the elements are counted."),
    "TS1427": (ERROR, "dynamic_prove_needs_module",
               "prove compiles the static program per shape from the torch module; an IR program has no "
               "static source."),
    "TS1428": (ERROR, "dynamic_bitwise_fused_multiply_add",
               "Bitwise equality with the static compile was asked for while an attention kernel leaves its "
               "multiply adds to the compiler (a _sched measurement hook): which a*b+c become one rounding "
               "follows constant folding, so a literal length and a symbolic one round differently."),
    "TS1429": (ERROR, "dynamic_reduction_merge_range",
               "Bitwise equality with the static compile was asked for while a reduction over neighbouring "
               "dims with a symbolic size is one merged axis in a static compile at some sizes of the declared "
               "range (its product within the merge cap) and two axes at others, so no one plan sums in the "
               "static order at every size."),
    "TS1760": (ERROR, "dynamic_bitwise_fallback_step",
               "Bitwise equality with the static compile was asked for on a program with a step that runs "
               "the float64 reference fallback because of a symbolic dim; the static compile at a fixed "
               "size may run a kernel there, so the bits could differ. The step and its reason are named."),
    # Core ML battery: placement and accuracy of saved runs (docs/COREML.md)
    "TS1160": (WARNING, "coreml_silent_fallback",
               "A Core ML run asked for the GPU or the Neural Engine, but Core ML's compute plan put "
               "operations on another unit that the requested one supports; nothing in the API reports it."),
    "TS1161": (WARNING, "coreml_unit_cannot_run_precision",
               "A Core ML run asked for a unit that supports none of the program's operations at its "
               "precision (the Neural Engine with a FLOAT32 program), so every operation ran elsewhere."),
    "TS1162": (WARNING, "coreml_float32_at_float16",
               "A FLOAT32 Core ML program gave an error at float16 level, not float32."),
    "TS1163": (ERROR, "coreml_beyond_float16",
               "A Core ML run's error is above correct float16 arithmetic (sim:ieee-f16) by more "
               "than the allowed factor; the ratio to a float16 accumulator (sim:mali-fp16) is given."),
    "TS1164": (ERROR, "coreml_run_failed",
               "A battery model failed to convert or run on Core ML, or its output has the wrong size."),
    "TS1165": (INFO, "coreml_no_compute_plan",
               "No Core ML compute plan was saved for a run, so its placement is not judged."),
    "TS1166": (ERROR, "coreml_input_hash_mismatch",
               "A run's battery input hash is not this Truestar's, so the run is not judged."),
    "TS1167": (WARNING, "coreml_nondeterministic",
               "Two identical Core ML predictions gave different bits."),
    "TS1168": (ERROR, "coreml_bundle_unreadable",
               "The Core ML results directory is missing, unreadable or of another battery version."),

    # order free sums (docs/ORDER_FREE_SUM.md)
    "TS1080": (ERROR, "order_free_sum_refused",
               "An order free sum was asked for on terms it cannot take: not float32, or more than "
               "2**24 - 1 terms per row, where the exact int64 total could overflow."),
    "TS1088": (ERROR, "order_free_all_reduce_refused",
               "An order free gradient all reduce (GradientSync sum_mode='order_free') was asked for on "
               "values it cannot take: not float32, or more than 2**24 - 1 contributions in one sum over "
               "all ranks, where the int64 total could leave its range (every rank refuses; nothing is "
               "clipped or wrapped)."),
    "TS1084": (ERROR, "byte_transport_not_transparent",
               "A bytes only order free all reduce (parallel/bytesreduce.py) was refused because a byte did not "
               "arrive unchanged on an identity path it uses (a view, a device to host or host to device "
               "copy, the transport's all gather or broadcast), in the transparency test or in a run's own "
               "echo check, or another rank reported so; every rank refuses and nothing falls back to the "
               "library's reductions."),
    "TS1087": (ERROR, "byte_transport_unverified",
               "A bytes only order free all reduce was asked for without a passing transparency record of "
               "this process for that communicator, group, device and path (records are never reused from "
               "another process), or over a path the communicator does not have."),
    "TS1081": (ERROR, "order_free_sum_backend_unsupported",
               "Reserved, not reported by any command yet: a kernel with an order free sum was compiled for a backend that does not generate "
               "them; nothing falls back to a plain sum. Every kernel backend generates them since "
               "2026-11-25 (Metal included), so no current backend raises it."),
    "TS1082": (ERROR, "binned_sum_refused",
               "A binned order free sum was asked for on terms it cannot take: not float32, more than "
               "2**31 - 1 terms in a row or in a merged state, where a bin could overflow int64, a "
               "state of the wrong shape, or an order_free option other than False, True or 'binned'."),
    "TS1083": (ERROR, "binned_sum_backend_unsupported",
               "A kernel with a binned order free sum (bsum) was compiled for Metal, which does not "
               "generate it; nothing falls back to another sum."),

    # owner computes gather row scatters (docs/SCATTER.md)
    "TS2150": (ERROR, "scatter_owner_refused",
               "truestar.compiler.scatter_owner was called on a layout, device or dtype it does not take: "
               "it runs a dim 0 scatter_add of whole rows (2D CPU float32 or float64, the index the same "
               "along its columns)."),
    "TS2151": (ERROR, "scatter_order_unknown",
               "TRUESTAR_SCATTER_ORDER or an order argument names no order of the row scatter (position, "
               "order_free); nothing runs in a guessed order."),

    # sliced float64 matmul on int8 tensor cores, verification only (docs/SLICED_F64.md)
    "TS1085": (ERROR, "sliced_f64_mismatch",
               "The sliced float64 matmul used by verification disagreed with a CPU float64 matmul "
               "beyond both proven bounds on its first call for a shape; it is a bug and is never used."),
    "TS1086": (ERROR, "sliced_f64_unavailable",
               "The sliced float64 matmul cannot run here (no CUDA tensors, non finite operands or "
               "unsupported shapes); verification keeps the native float64 reference."),

    # operator local bounds for comparing two stacks (docs/TOLERANCE.md)
    "TS1098": (WARNING, "local_bound_look_closer",
               "Two stacks differ on an operator by more than the probable rounding bound but within "
               "the worst case bound for the declared precision: rounding is possible, look closer."),
    "TS1099": (ERROR, "local_bound_not_rounding",
               "Two stacks differ on an operator, on the same inputs, by more than twice the worst "
               "case rounding bound for the declared precision: the difference is not rounding."),

    # tensor core models (docs/TENSOR_CORE_MODELS.md)
    "TS1094": (INFO, "tensor_core_unvalidated",
               "A simulated tensor core profile whose generation Truestar has not measured: its "
               "unit model follows a published description and was not compared with a device."),
    "TS1095": (WARNING, "tensor_core_format_unmodelled",
               "A matmul's input or accumulator format has no path in the profile's matrix unit "
               "model; it was accumulated exactly and rounded once instead, and is named."),
    "TS1096": (INFO, "tensor_core_op_unmodelled",
               "Ops that run on matrix units on the device (convolution, fused attention) were "
               "computed exactly on the tensor core profile; they are named."),
    "TS1097": (INFO, "tensor_core_schedule_assumed",
               "The tensor core profile chains the unit's groups in K order from zero, one warp's "
               "instruction chain; a library may split K, use another instruction shape or promote "
               "the accumulator, so the device can differ where the unit model is exact."),
    # reference arithmetic profiles of checkpoints (truestar.arithprofile, docs/ARITH_PROFILE.md)
    "TS1104": (ERROR, "arith_profile_invalid",
               "A checkpoint's reference arithmetic profile cannot be read as declared: malformed or of an "
               "unknown version, an unknown unit model, parameters that differ from the encoded unit, or a "
               "declared layer that is missing or not a plain Linear. Nothing was loaded."),
    "TS1105": (ERROR, "arith_profile_unvalidated",
               "A checkpoint declares a matrix unit model Truestar has not validated against a device (a "
               "published description without the opt in, a hypothesis, or a model a Truestar measurement "
               "contradicted); it is refused, never run in other arithmetic."),
    "TS1106": (ERROR, "arith_profile_cannot_honour",
               "The declared arithmetic cannot be honoured on this backend or path (a device other than the "
               "CPU, a traced or compiled forward, a backward pass, a target that is not a torch module); "
               "refused, never run in the layer's normal arithmetic."),
    "TS1107": (INFO, "arith_profile_emulated",
               "The named layers run with the CPU emulation of the matrix unit model their checkpoint "
               "declares, bit exact to the unit model."),

    # portable tensor cores: exact tensor core blocks (docs/PORTABLE_TC.md)
    "TS1330": (ERROR, "portable_tc_backend_unsupported",
               "Portable tensor cores were asked for on a backend that does not generate them "
               "(only Triton, on NVIDIA and AMD GPUs, does); refused, never a silent native fallback."),
    "TS1331": (ERROR, "portable_tc_device_unproven",
               "Portable tensor cores were asked for on a GPU the exactness proof does not cover "
               "(NVIDIA below sm_80; AMD GPUs run every block on the integer engine)."),
    "TS1332": (ERROR, "portable_tc_block_unsupported",
               "A dot product's K block is outside 16 to 128 columns (32 to 128 for int8), where an exact tensor core "
               "block's integer sums could exceed 2**24."),
    "TS1333": (ERROR, "portable_tc_library_ops",
               "library= ops run through vendor kernels whose tensor core rounding differs by GPU, "
               "so they cannot be combined with portable tensor cores."),
    # the window lemma per matrix instruction (kernel/tcwindow.py, docs/TENSOR_CORE_MODELS.md 7)
    "TS1334": (ERROR, "portable_tc_window_unmodelled",
               "The matrix instruction has no published bit level model encoded in Truestar (AMD RDNA3 "
               "such as the 780M, CDNA4, or an unknown arch), so whether the fp16 engine's sums are exact "
               "on it cannot be decided; refused, the blocks stay on the int8 engine, and the probe record "
               "a device run would have to provide is named."),
    "TS1335": (ERROR, "portable_tc_probe_record_missing",
               "The published model of the matrix instruction satisfies the window lemma, but no probe "
               "record from that device confirms the model for this rule; refused, the blocks stay on the "
               "int8 engine, and the missing record is named."),
    "TS1336": (ERROR, "portable_tc_window_not_exact",
               "The matrix instruction's published model breaks a named condition of the window lemma for "
               "the route's operand constraints (a grid coarser than one integer, a final rounding that "
               "moves integers, products that overflow); refused, the blocks stay on the int8 engine."),
    "TS1337": (ERROR, "portable_tc_rule_unknown",
               "The window lemma for this route needs a property of the matrix instruction that the "
               "publication does not state (recorded as unknown, such as the sign of a zero result); "
               "refused rather than guessed, the blocks stay on the int8 engine."),
    "TS1338": (ERROR, "portable_tc_probe_contradicts",
               "A probe record from the device contradicts the published model of the matrix "
               "instruction (or is malformed, simulated or for another rule); refused, the blocks stay on "
               "the int8 engine."),

    # range contracts of exact integer accumulators (docs/ACC_WIDTH.md)
    "TS1340": (ERROR, "accumulator_range_violated",
               "An operand of an exact integer contraction exceeded the bound its accumulator width "
               "was certified for (the sticky overflow flag is set); refused, never wrapped or clipped."),
    "TS1341": (ERROR, "accumulator_width_refused",
               "No exact integer accumulator holds the contraction's certified bound (the largest "
               "channel L1 norm times the activation bound), or a fixed int32 kernel could wrap."),

    # Ozaki scheme II: CRT matmuls on int8 tensor cores (docs/OZAKI2.md)
    "TS1430": (ERROR, "crt_matmul_device_unsupported",
               "The CRT matmul runs on CUDA tensors of an NVIDIA GPU from sm_80 on (int8 tensor "
               "cores); its CPU twin is ozaki2.emulate."),
    "TS1431": (ERROR, "crt_operands_not_exact",
               "exact_matmul was given operands that need more than 62 bits per row or column to be "
               "represented exactly; the correctly rounded product is refused, never approximated."),
    "TS1432": (ERROR, "crt_reduction_too_long",
               "The contracted dimension is above 131071 (int32 residue sums could overflow) or needs "
               "more than 24 moduli."),
    "TS1433": (ERROR, "crt_nonfinite_operands",
               "exact_matmul and the CRT float64 matmul take finite operands only."),
    "TS1434": (ERROR, "crt_shape_or_dtype",
               "The CRT matmul takes M x K and K x N matrices of a supported dtype."),
    "TS1435": (ERROR, "crt_cpu_mismatch",
               "The CRT float64 matmul disagreed with a CPU float64 matmul beyond both proven "
               "bounds on its first call for a shape."),

    # round once elementwise math (docs/ROUND_ONCE.md)
    "TS1089": (ERROR, "round_once_backend_unsupported",
               "Round once elementwise math was asked for on a backend that does not generate it "
               "(the Triton, numba and Metal backends do); refused, never a silent native fallback."),
    "TS1090": (ERROR, "math_mode_unknown",
               "The math compile option names a mode Truestar does not have (use default or "
               "round_once)."),
    "TS1091": (ERROR, "round_once_dtype_unsupported",
               "A round once function or kernel was given a dtype it does not take: inputs and "
               "outputs must be float32, float16 or bfloat16."),
    "TS1092": (ERROR, "round_once_op_unsupported",
               "A kernel compiled with round once math uses an op that has no round once form (it "
               "covers exp, log, tanh, erf, rsqrt, sigmoid, expm1; sqrt, abs and neg are exact natively)."),
    "TS1093": (ERROR, "round_once_shape_unsupported",
               "The kernel's loop shape evaluates a function itself that has no round once form "
               "(the attention online softmax's exp has one; its base 2 form does not)."),
    "TS2041": (ERROR, "half_table_unsupported",
               "A 16 bit input table (half_tables, kernel/halftable.py) was asked for where none "
               "is built: math other than round_once, a backend other than numba and Triton, an "
               "unknown mode, or a function, input or output format the tables do not cover."),

    # verified rotations before quantization (docs/ROTATION.md)
    "TS1020": (ERROR, "rotation_equivalence_failed",
               "A rotated model does not compute the original model in float64 within the stated "
               "bound; the first point that differs and the folding steps before it are named, and "
               "nothing is quantized."),
    "TS1021": (ERROR, "rotation_not_orthogonal",
               "A rotation matrix given to the rotation pass is not orthogonal to float64 accuracy."),
    "TS1022": (ERROR, "rotation_unsupported",
               "A rotation was asked for a size with no Hadamard construction here, an unknown model "
               "layout or an unknown step; nothing falls back to a random rotation."),
    "TS1023": (ERROR, "walsh_kernel_mismatch",
               "The fast Walsh transform kernel (online rotations) disagrees with the float64 "
               "transform on its first call."),
    "TS1024": (ERROR, "rotation_hurts_format",
               "A rotated model was given to a format a rotation makes worse: block and float formats "
               "(int4 grouped, nvfp4, mxfp4, mxfp8, fp8 at any granularity) lost 1.9x to 5.9x more KL "
               "with every rotation measured, weight only integers 1.6x to 2.4x (docs/ROTATION.md). "
               "Rotations "
               "are offered for per token integer activation formats only (W4A4, W8A8 int)."),

    # mixture of experts (truestar.moe, docs/MOE.md)
    "TS1180": (ERROR, "moe_expert_index_invalid",
               "The grouped experts were given an expert index outside 0..E-1; the message counts the slots."),
    "TS1181": (ERROR, "moe_experts_mismatch",
               "The grouped experts (gather per expert, one matmul pair per expert, a fixed slot order "
               "combine) differ from the same math in float64 beyond the kernel tolerance; checked on the "
               "first call per shape, dtype and device."),
    "TS1182": (WARNING, "moe_router_near_tie",
               "A token's k-th and (k+1)-th router scores differ by less than the float64 derived rounding "
               "bound of the working precision: which experts it reaches is not determined there. The "
               "report names the layer, the token, the two experts, the gap and the bound."),
    "TS1183": (ERROR, "moe_router_flip",
               "The working precision run sent a token to a different set of experts than float64 although "
               "the choice is not a near tie: a routing divergence beyond rounding."),
    "TS1184": (INFO, "moe_router_unmeasured",
               "A covered MoE layer's router uses a scoring rule the near tie report does not bound (not "
               "softmax top k, not DeepSeek's sigmoid plus bias); it is listed, not skipped."),
    # multi head latent attention with a latent KV cache (docs/MLA.md)
    "TS1200": (ERROR, "mla_variant_unsupported",
               "An MLA model has a feature the latent cache lowering was not written for (a variant "
               "whose attention code differs from DeepSeek V3's, a kv_b_proj bias, fewer KV heads than "
               "query heads, a sequence length dependent RoPE, an unknown mode); the layer and the "
               "reason are named and nothing is built."),
    "TS1201": (ERROR, "mla_absorption_mismatch",
               "The absorbed MLA decode (W_uk folded into the query, W_uv after the attention) does "
               "not compute the expanded decode in float64 within the stated bound; the first step "
               "and layer that differ are named, and nothing is compiled."),
    "TS1202": (ERROR, "sparse_attention_selection_refused",
               "The model selects a top k of keys per query with an indexer (DeepSeek Sparse "
               "Attention and its relatives); the class and module path are named, nothing is "
               "imported, and no dense or approximate fallback is built."),
    "TS1203": (ERROR, "uninitialized_int_buffer",
               "A torch.empty buffer of an integer or bool dtype was not imported: unwritten float "
               "entries are NaN in the IR (as under PyTorch's deterministic mode), and no integer "
               "value can mark an unwritten entry."),
    # data parallel and reduce scatter beyond 2 ranks (docs/PARALLEL.md, docs/TRAINING.md)
    # fused MLA latent attention (docs/MLA.md, decode="fused")
    "TS1460": (ERROR, "mla_fused_kernel_shape_unsupported",
               "The fused MLA latent attention kernel was given shapes it does not run (a latent rank "
               "above 1024, a head dim above 256, mismatched operands, or tensors off CUDA); the shapes "
               "are named and decode='absorb' is the alternative."),
    "TS1210": (ERROR, "data_parallel_unequal_replica_batches",
               "The replicas of a data parallel step hold batches with different row counts: the mean over "
               "replicas would not be the batch mean. Refused on every replica before any compute; the "
               "counts and how many rows to pad or drop are named."),
    "TS1211": (ERROR, "reduce_scatter_uneven",
               "A reduce scatter's dim does not split into equal pieces over its group; refused on every "
               "backend (simulated ranks, fixed order and gloo), naming the dim and the group."),
    # llama.cpp conformance (`truestar conform llamacpp`, docs/CONFORM_LLAMACPP.md)
    "TS1310": (ERROR, "llamacpp_unavailable",
               "No usable llama.cpp build: the directory, libllama, its headers, a C++ compiler for "
               "Truestar's driver, or the engine run itself is missing or failed; the reason is named "
               "and nothing runs in its place."),
    "TS1311": (ERROR, "llamacpp_logits_divergent",
               "llama.cpp's logits differ from the float64 replay of the GGUF's own decoded weights "
               "beyond the derived tolerance (10 times the larger of float32 noise and the rounding "
               "the engine is allowed to do) at some position: an engine error, not quantization."),
    "TS1312": (ERROR, "llamacpp_greedy_divergent",
               "Greedy decoding in llama.cpp picks another token than the float64 replay of the same "
               "file, at a step where the replay's top two logits are not a near tie."),
    "TS1313": (INFO, "llamacpp_greedy_near_tie",
               "Greedy decoding in llama.cpp differs from the float64 replay only at a near tie (top "
               "two logits within twice the rounding bound): ambiguous, not a bug."),
    "TS1314": (INFO, "llamacpp_quantization_loss",
               "What quantization alone changes: the GGUF's decoded weights against the source weights, "
               "both replayed in float64, reported apart from the engine's error."),
    "TS1315": (WARNING, "llamacpp_quantization_flips",
               "Quantization alone changes decisions: teacher forced top 1 flips beyond near ties, or "
               "greedy steps, between the source weights and the GGUF's decoded weights in float64."),
    "TS1316": (ERROR, "llamacpp_conversion_fault",
               "The GGUF does not hold the source model: a setting differs by name, or a tensor is in "
               "another layout or has other values than its type's rounding explains."),
    "TS1317": (WARNING, "llamacpp_settings_change_tokens",
               "llama.cpp's greedy tokens change with engine settings (threads, batch, flash "
               "attention); each change says whether it is at a near tie."),
    "TS1318": (INFO, "llamacpp_settings_change_bits",
               "llama.cpp's logits bits differ between engine settings while the greedy tokens stay "
               "the same."),
    "TS1319": (ERROR, "llamacpp_model_unsupported",
               "The check cannot run on this model: an architecture or tensor type the float64 replay "
               "does not cover, a malformed file, or llama.cpp's own converter or quantizer failed."),
    # GPU serving engines (truestar conform vllm | sglang, docs/CONFORM_SERVING.md)
    "TS1320": (ERROR, "serving_engine_unavailable",
               "The serving engine cannot run here (its package is not installed or there is no CUDA GPU); "
               "run the battery where it can and judge the saved results directory."),
    "TS1321": (ERROR, "serving_engine_refused",
               "This serving engine is named but not supported in this release (TensorRT-LLM); nothing "
               "falls back to another engine."),
    "TS1322": (ERROR, "serving_run_failed",
               "An engine setting failed to run, or a serving results directory cannot be judged (missing "
               "files, other weights or prompts than its spec rebuilds)."),
    "TS1323": (ERROR, "serving_logprob_divergent",
               "Engine log probabilities differ from the float64 reference of the same weights by more than "
               "the tolerance a correct run in the serving dtype sets."),
    "TS1324": (ERROR, "serving_decision_divergent",
               "The engine's top 1 or greedy token differs from the float64 argmax given the same tokens, and "
               "the float64 margin between them is larger than a near tie."),
    "TS1325": (INFO, "serving_near_tie",
               "The engine's top 1 or greedy token differs from float64 only at a near tie (margin within "
               "twice the tolerance); either choice is correct."),
    "TS1326": (WARNING, "serving_repeat_differs",
               "The same request sent twice to the same engine gave different results."),
    "TS1327": (WARNING, "serving_batch_differs",
               "A prompt's results change when it is batched with other prompts (batch 1 vs batch 8)."),
    "TS1328": (WARNING, "serving_prefix_cache_differs",
               "Turning prefix caching on changes a prompt's results."),
    "TS1329": (WARNING, "serving_chunked_prefill_differs",
               "Turning chunked prefill on changes a prompt's results."),
    # data loader and checkpoint format (docs/DATA.md)
    "TS1380": (ERROR, "data_bad_config",
               "A loader setting is invalid: batch size below 1, world size below 1, rank outside the world, "
               "or an unknown worker mode."),
    "TS1381": (ERROR, "data_source_invalid",
               "A data source cannot be read: arrays of different lengths, an empty folder, a missing file, "
               "or an index out of range."),
    "TS1382": (ERROR, "data_state_mismatch",
               "A saved loader position was written with other settings (seed, batch size, shuffle, "
               "drop_last or rank) than the loader it is restored into, so the resume would not be exact."),
    "TS1383": (ERROR, "data_dataset_changed",
               "The dataset differs from the one the saved loader position was taken on (other length or "
               "fingerprint)."),
    "TS1384": (ERROR, "data_worker_failed",
               "A worker raised while loading a batch; the message names the epoch, the batch and its "
               "sample indices."),
    "TS1385": (ERROR, "data_collate_failed",
               "The samples of a batch cannot be stacked (different shapes, dtypes or structure); the "
               "message names the field."),
    "TS1386": (ERROR, "checkpoint_corrupt",
               "A checkpoint file is not a truestar checkpoint or fails its checksum."),
    "TS1387": (ERROR, "checkpoint_version_unsupported",
               "The checkpoint was written in a checkpoint version this truestar does not read."),
    "TS1388": (ERROR, "checkpoint_mismatch",
               "The checkpoint was written by another training step (program, param or state names, "
               "dtypes or shapes differ)."),
    "TS1389": (ERROR, "resume_not_exact",
               "The resume cannot be exact: the checkpoint lacks the RNG seed or loader position the "
               "resumed run needs, or holds a different seed."),
    # native Hugging Face checkpoints (docs/MODELS.md)
    "TS1390": (ERROR, "native_family_unknown",
               "config.json names a model_type with no native Truestar implementation; import the "
               "model through truestar.ir.import_module instead."),
    "TS1391": (ERROR, "native_setting_unimplemented",
               "config.json asks for a setting the native decoder does not implement (a rope scaling "
               "other than default, linear, llama3, yarn or longrope, Qwen sliding windows, a bidirectional "
               "Gemma 3); refused instead of ignored."),
    "TS1392": (ERROR, "checkpoint_tensor_missing",
               "The native model needs a tensor the folder does not hold (every missing one is listed)."),
    "TS1393": (ERROR, "checkpoint_tensor_unexpected",
               "The folder holds a tensor the native model does not use; nothing is dropped silently."),
    "TS1394": (ERROR, "checkpoint_shape_mismatch",
               "A stored tensor's shape differs from what config.json implies for its place in the "
               "native model."),
    "TS1395": (ERROR, "sharded_index_inconsistent",
               "A sharded checkpoint's index and its shards disagree: a missing shard, a name in the "
               "wrong shard or in two, a tensor the index does not list. Nothing was loaded."),
    "TS1396": (INFO, "checkpoint_dtype_converted",
               "Weights were converted from the stored dtype to the requested one (counted per "
               "conversion); without a conversion the leaves are views of the memory map."),
    "TS1397": (ERROR, "pretrained_not_local",
               "from_pretrained was given something that is not a local folder; it never downloads "
               "from the Hub."),
    "TS1398": (ERROR, "native_moe_setting_unimplemented",
               "config.json asks for a mixture of experts setting the native decoder does not implement "
               "(a router scoring or top k method other than softmax, or sigmoid with noaux_tc; experts not "
               "divisible into n_group groups; k outside 1..experts); refused instead of ignored."),
    "TS1399": (ERROR, "padding_mask_invalid",
               "A padding mask passed to a native model is not [B, S] of 0 and 1 (or bool), or a row has "
               "no real token."),
    "TS1520": (INFO, "vision_tower_not_loaded",
               "A multimodal Gemma 3 folder was loaded as its text model; its vision tower and projector "
               "tensors were not loaded (listed in info.vision)."),
    "TS1521": (ERROR, "image_tokens_refused",
               "The ids hold the image token of a multimodal Gemma 3 loaded as its text model; images need "
               "the vision tower, which is not native."),
    "TS1370": (ERROR, "lora_bad_config",
               "A LoRA configuration Truestar refuses (rank below 1, dropout outside [0, 1), a model "
               "that is not a truestar.nn layer); docs/LORA.md."),
    "TS1371": (ERROR, "lora_no_target",
               "No Linear layer of the model matches the LoRA target patterns; the message lists the "
               "Linear layer paths."),
    "TS1372": (ERROR, "lora_adapter_mismatch",
               "An adapter tree does not fit the wrapped model: every missing, extra or misshapen "
               "adapter tensor is named."),
    "TS1373": (ERROR, "lora_adapter_file_mismatch",
               "An adapter file was written for another LoRA configuration or another base model "
               "layout; what differs is named."),
    "TS1374": (ERROR, "lora_merge_mismatch",
               "The merged model's float64 output differs from the adapter model's beyond float64 "
               "rounding: the merge is wrong."),
    "TS1375": (ERROR, "qlora_decode_mismatch",
               "A quantized base weight decoded the way the training program decodes it is not bit "
               "identical to the format's exact float64 dequantization."),
    "TS1376": (ERROR, "qlora_format_unsupported",
               "A QLoRA base weight format that is not supported (int8, int4:g32/64/128, nvfp4, mxfp4 "
               "are), or a layer whose input size is not a multiple of the format's block."),
    "TS1377": (ERROR, "lora_not_bitwise",
               "Two runs of the same LoRA training from the same seed and batches gave adapters that "
               "are not bit identical."),
    # truestar export --to: deployable files verified in their own runtime (docs/EXPORT.md)
    "TS1410": (INFO, "deploy_file_verified",
               "The deployable file was written and its outputs in its own runtime agree with Truestar's "
               "float64 reference within the derived tolerance."),
    "TS1411": (ERROR, "deploy_program_unverified",
               "The model's Truestar program could not be verified against PyTorch in float64, so no "
               "deployable file was written."),
    "TS1412": (ERROR, "deploy_no_lowering",
               "An op or attribute has no exact lowering for the target format; the node and its source "
               "line are named and nothing was written."),
    "TS1413": (WARNING, "deploy_runtime_pending",
               "The target runtime cannot run on this machine (Core ML outside macOS and iOS, or a runtime "
               "that is not installed): the file was written, its runtime verification is pending."),
    "TS1414": (ERROR, "deploy_runtime_mismatch",
               "The written file's outputs in its runtime are outside the derived tolerance of Truestar's "
               "float64 reference; the file was refused."),
    "TS1415": (WARNING, "deploy_forced",
               "The file failed its check and was written only because --force was given; its evidence "
               "records it as unverified."),
    "TS1416": (WARNING, "deploy_silent_fallback",
               "Nodes of the file did not run on the requested delegate or provider (named with their op); "
               "the runtime fell back without saying so."),
    "TS1417": (INFO, "deploy_runtime_rewrote",
               "The runtime did not run the ops as written: it fused them into its own kernels, or its error "
               "is that of a lower precision than float32."),
    "TS1418": (ERROR, "deploy_conversion_mismatch",
               "The written file's own math, evaluated in float64, differs from the verified program: the "
               "lowering is wrong, before any runtime ran. The file was refused."),
    "TS1419": (ERROR, "deploy_usage",
               "A deploy export was asked for something it does not do (unknown target, wrong extension, "
               "a runtime of another format, nested or keyword inputs)."),
    "TS1780": (WARNING, "deploy_onnx_decomposed",
               "Structure the program has (attention, RMS norm, rotary embedding, linear attention, causal "
               "convolution) was written as its exact decomposition instead of ONNX's own op: the installed "
               "onnx or onnxruntime cannot write or run the opset that has it, or the runtime's kernel for it "
               "failed the check (versions and numbers are named)."),
    "TS1781": (ERROR, "deploy_onnx_opset_unavailable",
               "The ONNX file's opset cannot be checked here: the installed onnx cannot write it or "
               "onnxruntime cannot load or run it; nothing was written."),
    "TS1782": (WARNING, "deploy_symbol_unchecked",
               "A symbolic dim of the deployable file was not checked at a second size (it appears only inside "
               "a dim expression of an input, or no second size was asked or fits its range)."),
    "TS1787": (ERROR, "deploy_device_unknown",
               "A device check named a compute unit Truestar does not run (the message lists the choices) or a "
               "device the AI Hub account does not have."),
    "TS1788": (ERROR, "deploy_device_no_output",
               "A device job finished without output data, so the deployable file could not be compared with "
               "the float64 reference on that device; the job's own message is shown."),
    "TS1786": (WARNING, "deploy_runtime_only",
               "The deployable file's own math could not be evaluated in float64 (the installed evaluator has "
               "no rule for one of its ops, named); it passed its runtime run only, so its status is "
               "runtime_only, not verified."),
    "TS1783": (ERROR, "deploy_device_mismatch",
               "The deployable file run on a real device (Qualcomm AI Hub) gave outputs outside the compute "
               "unit's bar against Truestar's float64 reference, or no outputs."),
    "TS1784": (WARNING, "deploy_device_fallback",
               "Layers of the deployable file ran on another compute unit than the one asked for on the "
               "device (the runtime's CPU fallback); they are named with their op type."),
    "TS1785": (INFO, "deploy_device_verified",
               "The deployable file ran on the device's requested compute unit with every output within "
               "that unit's bar against Truestar's float64 reference."),
    "TS1300": (ERROR, "kernel_check_errors_lean",
               "`truestar kernel`: the candidate's errors against float64 are within the "
               "derived tolerance but lean one way (the TS960 lean test: mean signed error beyond "
               "what unbiased round to nearest allows, and above 1/64 of the size tolerance), on "
               "the example input."),
    "TS1301": (ERROR, "kernel_reduced_precision",
               "`truestar kernel`: a float32 task computed in reduced precision. TF32 (its source "
               "switches TF32 matmuls or convolutions on, a Triton tl.dot keeps its TF32 default, "
               "a CUDA source uses TF32 types, or a TF32 flag is on while it runs on CUDA), or "
               "float16 or bfloat16 compute that makes its errors lean one way (TS1300's test). "
               "Divergent under the default policy (TF32_ON_FLOAT32 = 'fail'); suspect with "
               "--allow-tf32, the explicit opt out, where the bound is derived for TF32."),
    "TS1302": (WARNING, "kernel_task_cannot_distinguish",
               "`truestar kernel`: the task's float64 reference does not move (within 4 float32 "
               "ulps) when its inputs and weights are perturbed with a keyed RNG, so a constant "
               "output would pass: a pass on this task says nothing, and the report is suspect, "
               "not ok. A candidate that fails the reference still fails."),
    # exact arithmetic equivalence in `truestar kernel` (truestar.symeq)
    "TS1570": (ERROR, "kernel_not_equivalent",
               "`truestar kernel`: the candidate computes another function than the reference in "
               "exact arithmetic (every rounding taken as the identity), shown by an output "
               "element whose residues differ at a random point of a finite field (a witness): a "
               "wrong kernel even when every number is within the tolerance (a fault below dtype "
               "resolution, such as a scale of 1 + 2^-7 on one tile)."),
    "TS1571": (INFO, "kernel_equivalent",
               "`truestar kernel`: the candidate and the reference agree on every output element "
               "at a random point modulo a 31 bit prime: the same real function with probability "
               "at least 1 - d/P per element. Rounding is left to the tolerance check."),
    "TS1572": (INFO, "kernel_equivalence_unknown",
               "`truestar kernel`: exact equivalence was not decided, with the reason: values "
               "written by a custom kernel launch, an unmodeled op, outputs that differ only "
               "where a selection (max, clamp, abs) decides, data read back into Python, random "
               "numbers, or work beyond the size or time budget."),

    # compiled mixed precision training (compile_program mixed=True, docs/TRAINING.md)
    "TS1480": (ERROR, "mixed_precision_mismatch",
               "A compiled mixed precision program (16 bit working precision, float32 islands) has a float32 "
               "output beyond the end to end bar derived for its declared precision: 4x the larger of how far "
               "an independent evaluation rounded to the declared dtypes is from float64 and how far one ulp "
               "of every 16 bit value moves the output. A wrong cast, a 16 bit master weight or a missing "
               "unscale lands here; the result is not returned."),
    "TS1481": (INFO, "mixed_precision_near_tie",
               "A mixed precision output over its bar was accepted because every difference is explained by "
               "branch decisions on near ties (a relu input within rounding of 0): the float64 reference "
               "taking this run's decisions matches every output within its bar. Listed in mixed_bounds."
               " Not reported when the diagnosis is skipped for host memory (FLIPS_HOST_FRACTION, docs/COMPILER.md): the output is then judged by the cut verdict or refused (TS1480)."),
    "TS1482": (INFO, "mixed_precision_ill_conditioned",
               "Reserved, not reported by any command yet: an output that the declared precision itself leaves more than 0.1 from float64 (a cancelling "
               "bias gradient behind batch norm); its bar follows that distance and it is listed as ill "
               "conditioned in mixed_bounds."),
    # ONNX import into the IR (truestar.interop.onnx_import, docs/ONNX_IMPORT.md)
    "TS1490": (ERROR, "onnx_op_unsupported",
               "An ONNX model holds ops the importer has no rule for. Every such op type is listed at once and "
               "nothing is imported; supported_onnx_ops() lists what is translated."),
    "TS1491": (ERROR, "onnx_attribute_unsupported",
               "An ONNX node uses an attribute, rank or dtype outside what the importer translates exactly "
               "(Conv or pooling that is not 2D, auto_pad SAME, asymmetric pads, a Slice step, BatchNormalization "
               "in training mode, a run time tensor where a shape is needed). The node is named; nothing is imported."),
    # torch free tensor runtime (truestar.runtime, docs/RUNTIME_NATIVE.md): experimental in 0.2
    "TS1590": (ERROR, "runtime_driver_unavailable",
               "The GPU driver library (nvcuda / libcuda, amdhip64 / libamdhip64) is missing, lacks an entry "
               "point, or is older than CUDA 12.0."),
    "TS1591": (ERROR, "runtime_driver_error",
               "A GPU driver call made by the torch free runtime returned an error status."),
    "TS1592": (ERROR, "runtime_out_of_memory",
               "A device memory request of the torch free runtime could not be met (out of memory, or a pool "
               "limit)."),
    "TS1593": (ERROR, "runtime_tensor_refused",
               "A runtime tensor operation was refused: dtype or device mismatch, negative or bad strides, or a "
               "view outside its buffer."),
    "TS1594": (ERROR, "runtime_dlpack_refused",
               "A DLPack exchange was refused (unsupported dtype, device, version, lanes or flags)."),
    "TS1595": (ERROR, "runtime_plan_invalid",
               "An arena plan failed its check (overlap, alignment, size), or a request is not in the plan."),
    "TS1596": (ERROR, "runtime_use_after_free",
               "A runtime buffer was used after it was freed, or freed twice."),
    "TS1597": (ERROR, "runtime_triton_without_torch",
               "Triton could not be driven without torch (no usable launcher path), or a torch only Triton "
               "feature was asked for."),
    # Lumen PTX backend (truestar.lumen, docs/LUMEN.md); TS1600 to TS1619 are reserved for it
    "TS1600": (ERROR, "lumen_shape_unsupported",
               "The kernel shape is not supported by the Lumen PTX backend; Triton keeps the kernel."),
    "TS1601": (ERROR, "lumen_op_unsupported",
               "An operation has no Lumen lowering yet (log, tanh, erf, cos, sin, expm1: libdevice functions "
               "in the Triton backend)."),
    "TS1602": (ERROR, "lumen_mma_not_native",
               "The declared MMA semantics are not honored natively on the target architecture."),
    "TS1603": (ERROR, "lumen_ptx_tree_invalid",
               "Translation validator: the emitted PTX does not keep the declared reduction tree, or has a "
               "float op without a rounding modifier."),
    "TS1604": (ERROR, "lumen_driver_error",
               "The CUDA driver is not available to Lumen, or a driver call failed."),
    "TS1605": (ERROR, "lumen_ptx_jit_failed",
               "The PTX JIT (cuModuleLoadDataEx) failed on a Lumen kernel."),
    "TS1606": (ERROR, "lumen_launch_invalid",
               "The launch config or resources are invalid for the Lumen backend (reserved)."),
    "TS1607": (ERROR, "lumen_spec_not_declared",
               "Spec emulator: the semantics are not fully declared (a native approximate op), so there are no "
               "spec bits."),
    "TS1608": (ERROR, "lumen_type_error",
               "Lumen type error: an implicit narrowing, or an OCP / FNUZ format mixup."),
    "TS1609": (ERROR, "lumen_tree_invalid",
               "An invalid reduction tree was declared to Lumen."),
    "TS1610": (WARNING, "lumen_fell_back",
               "Lumen was requested but the kernel (or one call signature) runs on Triton."),
    "TS1611": (ERROR, "lumen_spec_bits_differ",
               "The device bits of a Lumen kernel differ from the spec emulator (reserved for the runtime spec "
               "check)."),
    "TS1612": (ERROR, "lumen_amd_isa_forbidden",
               "The AMD ISA sieve found an instruction or a kernel descriptor mode in a Kiln code object that the "
               "program did not ask for (an approximation, an unrequested fused multiply add, a denormal flush)."),
    "TS1613": (ERROR, "lumen_amd_toolchain",
               "The pinned ROCm LLVM that Kiln compiles with is missing or a different version, or one of its "
               "compile steps failed."),
    "TS1650": (ERROR, "verify_out_of_memory",
               "The float64 verification (the derived tolerance of a program or of truestar.derive) would not fit "
               "in memory: its estimate or growth passed the host memory left free (TRUESTAR_VERIFY_RESERVE_MB) "
               "or TRUESTAR_VERIFY_MEM_MB, or an allocation failed; it stops before the process faults."),
    "TS1655": (WARNING, "verifier_fault",
               "An evaluation inside the float64 checks (a derived bound, a cut verdict, a float32 reference, a decision "
               "replay) crashed for a reason other than an op it does not cover: a bug in the verifier, named with its "
               "place. The verdict falls back as without that evaluation; TRUESTAR_VERIFY_FAULTS=raise raises it."),
    # replica checkpoints and streaming data (docs/DATA.md), TS1700 to TS1709
    "TS1700": (ERROR, "replica_checkpoint_incomplete",
               "A replica checkpoint folder does not hold the training state exactly once: a replica's part is missing, the parts mix steps or replica counts, or a tensor is missing or in two parts. Nothing was loaded."),
    "TS1701": (ERROR, "replica_checkpoint_corrupt",
               'A file in a replica checkpoint folder is not a part written by save_replica, or fails its checksum.'),
    "TS1702": (ERROR, "replica_checkpoint_other_step",
               'A replica checkpoint was written by a step with another model, loss or optimizer settings (its layout free math hash differs); the number of replicas, micro batches and the sharding may differ, these may not.'),
    "TS1703": (ERROR, "stream_bad_config",
               'A stream loader setting is invalid: batch size or window below 1, a rank outside the world, fewer shard files than ranks, or a shard file that does not exist.'),
    "TS1704": (ERROR, "stream_state_mismatch",
               'A saved stream position was written with other settings (seed, batch size, shuffle, window, rank, world, drop_last) or another shard list than the stream loader it is restored into.'),
    # traced import without torch.export (ir/trace_import.py, docs/IR.md), codes 1771 to 1775
    "TS1771": (ERROR, "traced_branch_not_recorded",
               "A traced import checked the values the model reads into Python (its decisions) after the run: this "
               "input reads another value at the named line than every traced example did, so it would take a "
               "branch that was never recorded. Nothing is returned."),
    "TS1772": (ERROR, "traced_float_read",
               "While a model was traced for import, it read floating point tensor values into Python (item, float, "
               "tolist). A traced import checks every such read against the traced value, which a float differs from "
               "for nearly every input, so it is refused at import."),
    "TS1773": (ERROR, "traced_tensor_unknown",
               "While a model was traced for import, a tensor reached a call that is not an input, weight, buffer, "
               "module attribute or the result of a recorded call (a tensor held in a list or a cache, or returned "
               "inside an object the trace cannot follow), so the trace cannot tell whether it depends on the inputs."),
    "TS1774": (ERROR, "traced_decisions_in_graph_capture",
               "A traced import with decisions checks them on the host after every run, which a CUDA graph capture "
               "cannot hold."),
    "TS1775": (ERROR, "traced_import_fixed_shapes",
               "A traced import records every size as a number, so it has fixed input shapes: dynamic_shapes, or an "
               "example of other shapes, is refused."),
    # folded contraction tiles (kernel/compiler.py), TS1790 to TS1799
    "TS1790": (WARNING, "folded_tile_refused",
               "A folded contraction's tuned or cached tile gave other bits than FOLDED_TILE on this GPU, driver and "
               "Truestar (checked on seeded operands of the call's shapes before first use in every process), so the "
               "launch keeps FOLDED_TILE: slower, the reference bits. After a refused tuning pick the timed tiles that "
               "beat the default, those on its K walk first (up to FOLDED_NEXT_TRIES), are checked the same way, and "
               "the first that gives its bits runs without this warning. TRUESTAR_FOLDED_TUNE=0 skips the tuning."),

    # safe loading (docs/SAFE_LOADING.md), TS1980 to TS1989
    "TS1980": (ERROR, "pickle_refused",
               'A file holds pickle data (torch.save, pytorch_model.bin); Truestar never unpickles a file unless asked, because reading a pickle can run code. Nothing was loaded.'),
    "TS1981": (WARNING, "pickle_loader_old_torch",
               'A pickle file was read with allow_pickle on a torch older than 2.10, whose weights_only unpickler has a known memory corruption bug (CVE-2026-24747); it ran in a separate process.'),
    "TS1982": (ERROR, "loaded_nonfinite",
               'A floating point tensor read from a file holds NaN or infinity; the load is refused because every result computed from it would be wrong.'),
    "TS1983": (ERROR, "loaded_values_changed",
               'A tensor after loading differs from the same bytes of the file read again independently and compared in float64: the reader, an offset or a dtype conversion is wrong.'),
    "TS1984": (ERROR, "load_format_unknown",
               'A file to load is not safetensors, .npy or .npz, or an opted in pickle holds something other than tensors.'),
    "TS1985": (ERROR, "loaded_file_changed",
               'A file Truestar wrote and recorded the sha256 of (a spike watch checkpoint or batch) has other bytes now: it was changed or replaced after it was written. Nothing was loaded.'),
    # plain errors of the user facing packages (G24 audit, 12-01), TS1800 to TS1829
    "TS1800": (ERROR, "init_bad_argument",
               'A truestar.nn initializer got an argument it cannot use: an unknown kind, mode or nonlinearity, bounds with lo >= hi or std <= 0, a tensor without dims, or init rules that are not Init values.'),
    "TS1801": (ERROR, "dtype_name_unknown",
               "A dtype given by name is not one Truestar knows (f64, f32, bf16, f16), or a tensor's dtype has no native annotation."),
    "TS1802": (ERROR, "layer_bad_config",
               'A truestar.nn layer was built with settings that do not fit together: channels or heads not divisible by groups or kv heads, an odd head or embedding dim where an even one is needed, a probability outside [0, 1), or an unknown activation, norm or mode.'),
    "TS1803": (ERROR, "not_a_layer",
               'A function that takes a truestar.nn layer (Sequential, hook, summary) got another object, or a hook that is not a native function, inline function or layer.'),
    "TS1804": (ERROR, "layer_child_missing",
               'A layer path names a child layer that does not exist; the message lists the children there are.'),
    "TS1805": (ERROR, "tensor_tree_invalid",
               'A tree of tensors to save or load is not one: a single tensor where a dict is expected, a key that is not a non empty string, a value that is neither a tensor nor a container of tensors, or two entries with the same flattened name.'),
    "TS1806": (ERROR, "optimizer_bad_hyperparameter",
               'A truestar.optim optimizer got a hyperparameter out of its range (momentum or decay outside [0, 1), a negative learning rate, Nesterov without momentum, Muon coefficients or steps outside their bounds) or a learning rate that is neither a number nor a schedule.'),
    "TS1807": (ERROR, "schedule_bad_argument",
               'A learning rate schedule got arguments it cannot use: a total or step count below 1, a warmup or pct_start outside the run, or an unknown anneal mode.'),
    "TS1808": (ERROR, "grads_params_mismatch",
               'The gradients handed to an optimizer do not have the structure or shape of its parameters.'),
    "TS1809": (ERROR, "optimizer_wrapper_misuse",
               "A wrapper (param_groups, EMA) was given something other than one plain truestar.optim optimizer, a group that sets fields it may not, or an inner optimizer that already has the wrapper's slot."),
    "TS1810": (ERROR, "data_bad_argument",
               'A truestar.data helper got an argument outside its range (an unknown data code, a random range bound outside [1, 2**31]).'),
    "TS1811": (ERROR, "batch_arguments_mismatch",
               'A compiled training step or fit call got another number of batch values than it has batch parameters, or one given twice.'),
    "TS1812": (ERROR, "executor_unknown",
               'An executor name is not one Truestar knows, or an executor object has neither prepare(program) nor a call form fn(program, inputs).'),
    "TS1813": (ERROR, "function_misuse",
               'A @truestar.native feature was used outside its rules: a structured parameter leaf without a Tensor annotation, grad of a plain Python function, an inline call of an object without __truestar_inline__, a window without is_causal, or a random op in eager code without key=.'),
    "TS1814": (ERROR, "struct_fields_mismatch",
               'A structured value was built with the wrong fields: too many values, an unknown field, a field given twice or a missing field.'),
    "TS1815": (ERROR, "tensor_annotation_invalid",
               'A Tensor[...] annotation cannot be read: a dim that is a bool, negative or not an int, symbol or expression, the dtype not last, or the annotation used as a constructor.'),
    "TS1816": (ERROR, "logits_shape_invalid",
               'A serving logprobs helper got logits that are not [rows, vocab].'),
    "TS1817": (ERROR, "coreml_unreadable",
               'A Core ML model could not be read or checked: a truncated or unknown protobuf field, a tensor dtype with no encoding, or a MIL op without a float64 rule.'),
    "TS1818": (ERROR, "load_weights_target_invalid",
               'load_weights was given a target it cannot load into, or a rename that is neither a callable nor a dict of name prefixes.'),
    "TS1819": (ERROR, "parallel_bad_config",
               'A parallel setting does not fit: ranks that do not split into the stages or pieces asked for, a rank outside its group, an unknown order, schedule or optimizer name, a multi node launch without --master, or thread ranks on CUDA.'),
    "TS1820": (ERROR, "parallel_send_unsupported",
               'A tensor of a dtype or rank the transport does not carry was sent between ranks.'),
    "TS1821": (ERROR, "parallel_rank_timeout",
               'Other ranks did not reach the same point within the timeout: a rank crashed, hung or took another code path.'),
    "TS1822": (ERROR, "pipeline_schedule_stuck",
               'A pipeline schedule for the given stages and micro batches cannot advance (a bug in the schedule builder for that size).'),
    "TS1823": (ERROR, "compile_bad_option",
               'A compile or call option has a value Truestar does not take: an unknown device, precision, recompute, graphs, end_to_end, outputs or reduction mode, unknown option names, mixed=True on a non 16 bit program, or library= naming ops without a library kernel.'),
    "TS1824": (ERROR, "device_unavailable",
               'The operation needs a device that the program or machine does not have: CUDA asked for but not available, CUDA graphs or a profile of a program compiled for another device.'),
    "TS1825": (ERROR, "memory_size_unreadable",
               "A memory size could not be read (a bool, or a string that is not bytes or a size like '6 GiB')."),
    "TS1826": (ERROR, "memory_dims_missing",
               'Planning memory needs a value or an upper bound for every symbolic dim and one is missing.'),
    "TS1827": (ERROR, "update_donate_invalid",
               "update= or donate=True does not fit the call: shapes or dtypes of an updated input and its output differ, two inputs take one output, an input is not a contiguous tensor on the program's device, the indices are out of range, both are given, or donate gets a tuple."),
    "TS1828": (ERROR, "kernel_argument_invalid",
               'A Truestar kernel entry point got an argument it does not take (a log sum exp of the wrong shape, a dilation other than 1 for the native convolution input gradient).'),
    "TS1829": (ERROR, "internal_invariant",
               "An internal step met a value its code does not handle (an unknown check, pipeline op or in place form): a bug in Truestar, not in the caller's code."),
    # on policy RL (truestar.onpolicy, docs/ONPOLICY.md), TS1830 to TS1834
    "TS1830": (ERROR, "onpolicy_stale_sample",
               'A sample is older than the trainer allows: its policy version lags the current one by more than max_lag optimizer steps, or it carries no version.'),
    "TS1831": (ERROR, "onpolicy_foreign_sample",
               "A sample's parameter digest is not the trainer's digest at the step it names: the sampler ran other weights than it claims (a missed or corrupt weight sync)."),
    "TS1832": (ERROR, "onpolicy_delta_mismatch",
               "A weight sync does not fit the sampler: it was made from other weights than the sampler holds, or is malformed (nothing is written), or after it the sampler's weights do not hash to the trainer's digest (the sampler then holds no policy until a full sync)."),
    "TS1833": (ERROR, "onpolicy_cross_device_mismatch",
               "The trainer's logits or logprobs of a rollout sampled on another device (another GPU, vendor or machine) are not bitwise the sampler's: the KL divergence between the two policies is not 0."),
    "TS1834": (ERROR, "onpolicy_gather_mismatch",
               "Sharded weights (tensor parallel shards or expert parallel ranks) do not assemble one parameter tree: a replicated tensor differs between ranks, an expert is held by no rank, or the pieces do not fit together. Nothing is averaged or picked."),
    # compiled CPU kernels called from several threads (kernel/cpu_threads.py), TS1835 to TS1839
    "TS1835": (INFO, "cpu_launches_serialized",
               "numba runs on its workqueue threading layer (TBB and OpenMP did not load, or NUMBA_THREADING_LAYER asked for it), which aborts the process when two threads launch parallel kernels at once, so compiled CPU kernels called from several threads run one at a time (each still parallel inside). The bits are the same on every layer."),
    # the anchored decode of imported hybrids (truestar.ir.hf_cache, docs/LINEAR_ATTENTION.md section 15), TS1875 to TS1879
    "TS1875": (ERROR, "cached_decoder_not_trainer_decode",
               "A policy invariant compile of a cached decoder whose recurrent layers were imported in decode mode 'fast': they decode from the running state, whose sums run in another order than the trainer's whole sequence call, so sampled logits would not be the trainer's bits."),
    # GPUs older than a kernel's instructions (stream C, Kaggle T4 suite), TS1890 to TS1894
    "TS1890": (ERROR, "quant_format_needs_newer_gpu",
               "A quantized format whose kernels need a newer NVIDIA GPU than this one (the FP8 kernels and quantizers, and the fp8, int4 and nvfp4 KV cache decode, need sm_89: Triton has no E4M3 type and no FP8 dot below it): refused before any compile, never run in another format."),
    # FP8 matrix unit admission (decision D6, truestar.quant.fp8units)
    "TS1891": (ERROR, "fp8_unit_narrow_accumulator",
               "An FP8 GEMM that a vendor library would run on a matrix unit keeping 13 fraction bits per group of products (Ada sm_89 QMMA, Hopper sm_90 wgmma): its result is neither exact nor inside the float32 accumulation bound, so it is refused before it runs, never served in a tolerance lane; the message quotes the unit's probe record."),
    "TS1892": (ERROR, "fp8_unit_no_probe_record",
               "An FP8 GEMM that a vendor library would run on an FP8 matrix unit no probe record covers (a capability without a record, or a ROCm GPU): nothing shows its accumulation is exact or bounded, so it is refused before it runs."),
    # quantized checkpoint breadth (truestar.quant, docs/QUANT.md), TS1895 to TS1899
    "TS1895": (INFO, "quant_layout_cost",
               "An imported quantized layout is kept exactly but in a costlier form than its file (one scale and zero per weight for HQQ groups that are strided or cross rows): the values are exact, the memory is larger."),
    "TS1896": (ERROR, "qat_unsupported",
               "Quantization aware training cannot fake quantize this: a format outside the QAT formats, a layer whose input width is not a multiple of the format's group, or no Linear matched."),
    "TS1897": (ERROR, "qat_convert_mismatch",
               "A converted QAT weight differs from the fake quantized weight the forward multiplied by: a bug in Truestar, never expected."),
    # the integer gradient all reduce and exact data parallel training (docs/DISTRIBUTED.md), TS1940 to TS1949
    "TS1940": (ERROR, "exact_allreduce_nonfinite",
               "A summand of the integer all reduce holds inf or nan; every rank sees it after the exponent MAX reduce and refuses the step together."),
    "TS1941": (ERROR, "exact_allreduce_headroom",
               "The integer all reduce has more summands than its int64 headroom allows (2**24): the grid would keep too few bits below each scale block maximum."),
    "TS1942": (ERROR, "exact_allreduce_plan_mismatch",
               "The ranks of an integer all reduce disagree on the scale plan, the summand count or a buffer length, so their integers are not on one grid."),
    "TS1943": (ERROR, "transport_not_bit_transparent",
               "A transport changed bytes on an identity path (all gather, all to all, broadcast or point to point); it cannot carry the integer all reduce."),
    "TS1944": (ERROR, "exact_allreduce_bad_option",
               "An option of the integer all reduce or the exact data parallel trainer is not one of its values (mode, op, dtype, bucket sizes, scale block)."),
    "TS1945": (ERROR, "exact_dp_bad_partition",
               "The global batch does not cut into the declared units, or the units do not split evenly over the world size."),
    "TS1946": (ERROR, "exact_dp_checkpoint_mismatch",
               "An exact data parallel checkpoint does not match the run that loads it (units, global batch, scale block, model or optimizer layout)."),
    "TS1947": (ERROR, "exact_dp_replicas_differ",
               "The replicas of an exact data parallel run hold different parameter bits after a step; the run stops instead of training diverged copies."),
    "TS1948": (ERROR, "exact_dp_overlap_nondeterministic",
               "An overlapped exact data parallel step on CUDA with more than one rank runs without torch.use_deterministic_algorithms(True): kernels sharing the GPU with the collectives could change the gradient bits, so the step is refused before any work."),
    # checks beyond the first call (docs/VERIFY_COST.md, Projection checks), TS1950 to TS1952
    "TS1950": (ERROR, "recompute_hash_mismatch",
               "Under TRUESTAR_RECOMPUTE_HASH=1, a value recomputed on a later call does not hash to the bits of the stored value it replaces; the result was not returned."),
    "TS1951": (ERROR, "canary_mismatch",
               "A training checkpoint's canary step, rerun at load, gave outputs whose bits differ from the hashes saved with the checkpoint; the outputs that differ are named and nothing was loaded."),
    "TS1952": (ERROR, "canary_unavailable",
               "A canary check was asked at load but the checkpoint has no canary, or it was recorded by another executor, device, torch or Truestar version, so its hashes cannot be compared; nothing was loaded."),
    # rounding models and slope tests for verifiers (docs/ROUNDING_MODEL.md), TS1960 to TS1964
    "TS1960": (ERROR, "rounding_model_unsupported",
               "An op, dtype, mode or target has no published rounding model (or no enclosure rule): nothing is exported or evaluated, and nothing is described approximately; the message names the op."),
    "TS1961": (ERROR, "rounding_model_mismatch",
               "The independent evaluation of an exported rounding model differs from the compiled program's output bits on the given inputs: a Truestar bug; nothing is written."),
    "TS1962": (WARNING, "bound_growth_exceeds_claim",
               "A slope test found a stated error bound exceeded at some size K, or the observed worst error growing faster in K than the bound: the bound fails at a larger size even where every run passed."),
    # run manifests and bit equality certificates (docs/RELEASES.md), TS1990 to TS1994
    "TS1990": (ERROR, "certify_runs_differ",
               "The runs of a bit equality certificate gave different output bits on the same machine and inputs; nothing is certified."),
    "TS1991": (ERROR, "certificate_mismatch",
               "A rerun's output bits differ from a bit equality certificate; the result lists the differing outputs and every environment or kernel version change since the certificate."),
    "TS2242": (ERROR, "certificate_invalid",
               "The file given as a bit equality certificate is not one (another schema) or holds no runs, so there is nothing to verify against."),
    # change packs of a model update (docs/CHANGE_PACK.md)
    "TS2243": (ERROR, "changepack_seal_invalid",
               "A change pack manifest's digest or signature does not verify: the content was edited after it was written, the key is wrong, or the seal has another scheme than the key given."),
    # analysis helpers: logit bounds, error budgets, tensor dumps (TS2270 to TS2279)
    "TS2270": (ERROR, "logit_bound_no_attention",
               "truestar.logitbound found no attention layer it can read in the model (torch Transformer layers and Hugging Face decoder layers with q_proj and k_proj are read), so there is nothing to bound."),
    "TS2271": (ERROR, "error_budget_unmet",
               "truestar.errbudget found no per unit format plan whose measured error stays within the budget on every batch set; the message gives the measured error of the plan it reached."),
    "TS2272": (ERROR, "tensor_dump_invalid",
               "A tensor dump given to firstdiff or prefixcheck cannot be read: an unknown file extension, or the file lacks the logits or logprobs entry, or holds something other than tensors."),
    "TS2280": (ERROR, "function_bound_not_proven",
               "The derivation of a round once function pair's error bound (kernel/pairbound.py) could not prove one step: an exactness or range condition its interval enclosures do not cover. No bound is reported for that piece; the measured FAST_BOUND stays in force."),
    "TS2281": (ERROR, "simulated_collective_mismatch",
               "The all reduce schedule simulator (parallel/schedsim.py) found ranks asking for different collectives at the same point (another op, size, dtype or group), or a collective the simulated communicator does not offer."),
    # kernel set ID and its gate of bit affecting settings (truestar.kernelset, docs/SWITCHES.md), TS2400 to TS2402
    "TS2400": (ERROR, "kernelset_mismatch",
               "The kernel set ID of this install (the digest of its bit deciding code, truestar.kernelset) is not the one a record names: the code that decides the bits differs, so the record's bits are not claimed here."),
    "TS2401": (ERROR, "bit_setting_refused",
               "The strict kernel set gate found TRUESTAR_ switches set to a non default value that docs/SWITCHES.md marks as changing the outputs (other or unproven), so the run cannot claim the default kernel set's bits."),
    "TS2402": (ERROR, "unknown_setting_refused",
               "The strict kernel set gate found a TRUESTAR_ name that no row of the switch table knows (a typo, or a switch that was removed), so nothing says what it does to the bits."),
    # PR receipts (truestar.prreceipt, docs/RECEIPTS.md), TS2470 to TS2474
    "TS2470": (ERROR, "receipt_unreadable",
               "The file given to `truestar receipt` is not a PR receipt this Truestar reads: not JSON, another format, or another receipt version or command."),
    "TS2471": (ERROR, "receipt_edited",
               "The receipt's sha256 (or its result_sha256) is not the hash of its content: the file was edited after the command wrote it."),
    "TS2472": (ERROR, "receipt_rerun_differs",
               "`truestar receipt verify` reran the receipt's command and its verdict or result (statuses and codes, digests, fingerprints, program hash) is not the receipt's."),
    "TS2473": (ERROR, "receipt_input_changed",
               "An input file the receipt hashed (a model file, BITS.json, an acknowledgement file, a certificate) has other bytes now, or is missing, so the receipt's command was not rerun."),
    # live exact redundancy (docs/LIVE.md), TS2300 to TS2309
    "TS2300": (ERROR, "live_twin_mismatch",
               "The twin execution of a call picked by a live check gave other output bits than the primary execution; under on_mismatch=refuse the result is not returned. The message names the leaf, the first differing element and its bits."),
    "TS2301": (ERROR, "live_lane_fenced",
               "A live check saw as many differences as its strikes setting and now refuses every call of that lane until reset() is called."),
    "TS2302": (ERROR, "live_inputs_mutated",
               "The primary call of a live check changed its own inputs, so a twin would run on other inputs and could report a false difference; nothing was compared."),
    "TS2303": (ERROR, "live_tree_unsupported",
               "A value in an output or input tree given to the live check has no defined bits (an object other than a tensor, array, number, str, bytes, None, dict, list, tuple or dataclass), or a tensor is too large for device_digest."),
    "TS2304": (WARNING, "live_alarm",
               "Under on_mismatch=alarm, the twin of a call gave other output bits; the primary result was returned and the difference was reported to on_alarm."),
    "TS2305": (ERROR, "lockstep_mismatch",
               "The lanes of a lockstep check (processes, possibly on devices of different vendors) gave different digests of their outputs at a step; the message lists the groups of agreeing ranks and the differing leaves."),
    "TS2306": (ERROR, "live_policy_invalid",
               "A live check or lockstep setting is out of range: rate outside 0 to 1, a negative count or budget, or an unknown on_mismatch or timing value."),
    # per call GEMM checksums and softmax and layer norm tripwires (docs/CHECKSUMS.md), TS2310 to TS2319
    "TS2310": (ERROR, "gemm_checksum_breach",
               "TRUESTAR_CHECKSUMS: a row or column sum of a GEMM kernel's output differs from the sum computed from its operands by more than the tolerance derived from the arithmetic premise; no correct GEMM can, so the output is refused. The message names the worst sum and, for a single faulty element, its position."),
    "TS2311": (ERROR, "softmax_tripwire",
               "TRUESTAR_CHECKSUMS: a softmax kernel's output row breaks an invariant every correct softmax keeps under the premise: a NaN in a row that is not all NaN, an infinite or negative value, a value above the derived upper bound, or a row sum outside 1 plus or minus the derived bound."),
    "TS2312": (ERROR, "layer_norm_tripwire",
               "TRUESTAR_CHECKSUMS: an element of a layer norm kernel's output is further from the float64 recomputation from the kernel's input than the bound derived from the premise, or is not finite where its input row is."),
    "TS2313": (ERROR, "checksums_switch_invalid",
               "TRUESTAR_CHECKSUMS has a value other than off, gemm, tripwires or all, or it is on while a CUDA graph is captured (a replay would run no check)."),
    # medical imaging inference path (docs/MEDPATH.md), TS2290 to TS2299
    "TS2290": (ERROR, "dicom_unsupported",
               "A DICOM file the medical imaging path does not decode: compressed or encapsulated pixel data, a transfer syntax other than implicit, explicit or deflated little endian or explicit big endian, color, or Bits Allocated other than 8, 16 or 32."),
    "TS2291": (ERROR, "dicom_invalid",
               "The bytes are not a well formed DICOM file: no DICM marker and no data set at byte 0, an element length past the end of the file, a bad VR, a non numeric number, or a missing image attribute."),
    "TS2292": (ERROR, "medpath_bad_setting",
               "A preprocessing or patch setting of the medical imaging path is out of range: a window width of 0 or less, a resize target below 1, a patch larger than the image, an overlap outside [0, 1), an order that is not a permutation, or more terms than one order free sum takes."),
    "TS2293": (ERROR, "medpath_nonfinite_score",
               "A model score that a decision of the medical imaging path reads (a class label, a region score, a box score) is NaN or infinite; no label or box is given a meaning for it."),
    # one way GGUF and MLX importers (docs/IMPORT.md), TS2340 to TS2349
    "TS2340": (ERROR, "gguf_unreadable",
               "A file given to the GGUF importer is not a readable GGUF file: wrong magic, a version other than 2 or 3, big endian, truncated, or a tensor whose data lies outside the file or off the alignment."),
    "TS2341": (ERROR, "gguf_type_unsupported",
               "A GGUF tensor is stored in a type the importer does not dequantize (it reads F64, F32, F16, BF16, the legacy formats Q4_0 to Q8_0, the K formats Q2_K to Q8_K, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, Q1_0, Q2_0, MXFP4 and NVFP4; not the other IQ formats, F8_E4M3 or the integer types); every such tensor is listed."),
    "TS2342": (ERROR, "gguf_arch_unsupported",
               "A GGUF file's architecture or one of its settings has no native import (architectures llama, qwen2 and qwen3; rope scaling none or linear, or Llama 3 frequency factors in rope_freqs; one head count for every layer); every problem is listed."),
    "TS2343": (ERROR, "mlx_quant_unsupported",
               "An MLX layer is quantized in a way the importer does not read: a mode other than affine, mxfp4, mxfp8 and nvfp4, an affine code width outside 1 to 8 bits (7 is not one), a floating point mode with other than its own width and group size, or an nvfp4 layer with a global scale."),
    "TS2344": (ERROR, "mlx_folder_unreadable",
               "An MLX folder cannot be read: no config.json or no weights, an .npz array that needs pickle, or a quantized layer without its weight, scales or biases or without a quantization setting; every problem is listed."),
    "TS2345": (INFO, "import_dequantized",
               "A GGUF or MLX import dequantized quantized weights to float64 before building the native model; the float64 values are the format's formula computed exactly (MLX: rounded once)."),
    "TS2346": (ERROR, "quant_scale_invalid",
               "A block or group scale of a GGUF or MLX quantized tensor has no value: an E8M0 scale of 255 (NaN in the MX specification), an E4M3 scale coded as NaN (0x7F, 0xFF), or a sign on the unsigned E4M3 scales of GGUF NVFP4. The values it scales are not dequantized; the message names the tensor and the first such scale."),
    # splice bisection and NaN and Inf provenance (docs/DEBUGGER.md), TS2110 to TS2119
    "TS2110": (ERROR, "splice_layer_divergence",
               "Splice bisection found a layer whose own computation diverges: splicing the reference run's output of the layer before it still changes the observed tensor, splicing the layer's own output does not, and the layer fed the reference input alone diverges too."),
    "TS2111": (ERROR, "splice_glue_divergence",
               "Splice bisection found the divergence between two splice points but not inside the layer there: it is in the parent's own code between layers, before the first layer (an embedding) or after the last (a head), or many small layer errors that add up."),
    "TS2112": (WARNING, "splice_run_not_reproduced",
               "The unspliced run here does not give the output recorded for run B (or feeds other inputs), so the bisection describes this environment, not the recorded run B."),
    "TS2113": (ERROR, "splice_layers_invalid",
               "No layer chain to splice: the named layers do not exist, a layer ran more than once, or the reference recording lacks what splicing needs."),
    "TS2114": (WARNING, "nonfinite_origin",
               "The output holds NaN or Inf; the provenance bit names the op that first produced it from finite inputs, and the module it ran under."),
    # .tstar export refusals (docs/EXPORT_TARGETS.md), TS2180 to TS2189
    "TS2180": (ERROR, "export_arguments_refused",
               "The arguments to export do not fit the model (example call, dynamic dims, batch options, weights or executors); nothing was written."),
    "TS2181": (ERROR, "export_capture_refused",
               "The program could not be captured or imported: torch.export failed, a branch on a tensor value, an op the importer has no rule for, random draws or training state; nothing was written."),
    "TS2182": (ERROR, "export_verification_failed",
               "The imported program disagrees with the PyTorch module in float64 on the checks; nothing was written."),
    "TS2183": (ERROR, "export_dim_specialized",
               "A dim meant to stay symbolic was specialized by torch.export, or code works for some sizes only; nothing was written."),
    "TS2184": (ERROR, "export_write_mismatch",
               "What was written is not what was verified: the program hash changed after verification, or the file on disk holds other bytes."),
    "TS2190": (ERROR, "native_dtype_unsupported",
               "A native function was given a dtype it does not compute with (complex, uint16, uint32, uint64 or a quantized torch dtype) in a Tensor[...] annotation, as the dtype of ops.cast, ops.arange or a random draw, or (uint16, uint32, uint64) as an imported model's input or weight."),
    "TS2191": (ERROR, "native_dtype_name_unknown",
               "A dtype name in a Tensor[...] annotation or a dtype= argument is not one Truestar knows (for example f8 or c64); it is refused instead of being read as a symbolic dim."),
    "TS2192": (ERROR, "quant_weight_dtype_unsupported",
               "A weight given to quantize_weight, or a cache given to kvquant.quantize, is not a real floating point tensor (complex, integer or bool); quantizing it would drop the imaginary part or treat codes as values."),
    "TS2193": (ERROR, "multinomial_input_invalid",
               "Eager ops.multinomial got weights it cannot draw from (a negative, infinite or NaN weight, a row without a positive weight, an integer dtype or a rank other than 1 or 2), a seed outside [0, 2**64) or num_samples below 1, the inputs the compiled op refuses."),
    "TS2210": (ERROR, "kernel_ir_invalid",
               "A kernel built with truestar.kernel is malformed (an unknown op, operands of other shapes or dtypes, a repeated or unbound axis, a graph edge that does not fit); it is refused when it is built, before anything is compiled."),
    "TS2211": (ERROR, "kernel_call_invalid",
               "A compiled kernel was called with inputs it was not compiled for: the wrong number or names, another dtype, tensors on another device than its backend or on different devices, or without the flag buffer its compiled in checks need."),
    "TS2212": (ERROR, "kernel_options_invalid",
               "A kernel compile option or launch setting is not one Truestar defines: an unknown backend, compile option or check class, a launch config that does not fit the kernel, or a TRUESTAR_DECODE_FUSION or TRUESTAR_BUCKET_TILES value it cannot read."),
    "TS2213": (ERROR, "quant_kernel_cannot_run",
               "A quantized kernel cannot run as asked: Triton or CUDA is missing, the activations have another shape or dtype than the kernel takes, or an option (an injected bug name, a K that is not a multiple of the block) is not one it defines; no other kernel runs in its place."),
    "TS2214": (ERROR, "tflite_build_failed",
               "truestar.conform could not write the .tflite file: the ai-edge-litert package is missing, a planted fault name is unknown, or the graph holds a node the writer does not emit."),
    "TS2215": (ERROR, "ir_program_invalid",
               "An IR program is not well formed: a value defined twice, a value used before it is defined, an output that is never defined, a param without data, or an op whose shape rule gives another number of values than it defines."),
    "TS2216": (ERROR, "ir_transform_unsupported",
               "A program transform (grad, pushforward or batched) or a lowering has no rule for an op or one of its settings (the message names the op and where it came from); nothing is approximated."),
    # truestar.train refusals (docs/TRAIN.md), TS2230 to TS2239
    "TS2230": (ERROR, "train_options_unsupported",
               "build_train_step was given a combination of options it does not build yet (weights='bfloat16_sr' with param_group, data_parallel or clip_grad_norm, or weight_copies without float32 master weights); nothing was built."),
    "TS2231": (ERROR, "train_distributed_not_initialized",
               "A data parallel training step ran its all_reduce without an initialized torch.distributed process group."),
    "TS2232": (ERROR, "pytree_structure_mismatch",
               "A structured input or output (tuples, lists, dicts, NamedTuples, dataclasses of tensors) holds a type that cannot be a leaf or does not match the structure its signature declares; the message names the leaf path."),
    "TS2233": (ERROR, "rng_argument_invalid",
               "A truestar.rng call got an argument it does not take: a key that is not an int or does not fit in 64 bits, an unknown distribution or backend, a dtype or parameter outside the distribution's range, a batch shape without a leading dim, a key count that differs from the rows, or a backend on a device it does not run on."),
    "TS2234": (ERROR, "decision_certificate_modified",
               "A saved decision certificate's digest does not match its contents: the file was changed after it was written, so it is not loaded."),
    "TS2235": (ERROR, "verify_switch_invalid",
               "TRUESTAR_VERIFY_PROJECT or TRUESTAR_VERIFY_SAMPLE holds a value the projection checks do not take (off, shadow or accept; a rate in [0, 1])."),
    "TS2236": (ERROR, "sim_peer_aborted",
               "A simulated rank left its collective because another rank raised; the first rank's own error is the cause and is raised with it."),
    # custom ops from native functions (docs/CUSTOM_OPS.md)
    "TS2240": (ERROR, "customop_path_mismatch",
               "A custom op's fast path (compiled kernel or torch fallback) gave outputs that differ from the float64 reference interpreter of the same program, in shape, dtype or beyond the program tolerance."),
    "TS2241": (ERROR, "customop_unregistrable",
               "A native function cannot be registered or run as a torch op: structured arguments, no outputs, a dim expression torch sizes cannot evaluate, or a backward that was asked for and does not exist."),
    # import refusals that carried no code before (scripts/refusal_audit.py), TS2250 to TS2259
    "TS2250": (ERROR, "import_model_assertion_failed",
               "An assertion in the model's own code (torch._assert, a shape check) is false on the constant values it reads at import; torch raises the same error when it runs the model, so nothing was imported."),
    "TS2251": (ERROR, "split_empty_selection_undefined",
               "A boolean selection of an imported program chain selected no rows at run time, and the rest of the model is not defined on an empty selection (a max of nothing, which torch refuses too); no output was returned."),
    "TS2254": (ERROR, "split_count_fixed",
               "A boolean selection of an imported program chain kept another number of rows at run time than when it was imported, and the rest of the model ties that count to another of its sizes (image tokens in the text against image features), so that stage was imported for the traced count only; no output was returned."),
    "TS2252": (ERROR, "import_random_unmatched",
               "A random op of the model cannot be given its keyed draw: the decomposed graph draws other distributions than the exported one, or the op has no keyed form."),
    "TS2253": (ERROR, "import_torch_version_unsupported",
               "torch.export of the installed torch version fails on a construct of the model (torch 2.8 inside a torch.vmap in forward, which transformers 4.53 to 4.57 use for causal masks); the message names the versions measured to work."),
    # refusals of the training, probe and kernel tools that carried no code before, TS2260 to TS2269
    "TS2260": (ERROR, "train_replay_mismatch",
               "A training replay did not reproduce its recorded bits: a replayed step, a restored snapshot or a stored blob differs from what was recorded, or a branch file is corrupt before its last line; the message names the step."),
    "TS2261": (ERROR, "record_path_unsafe",
               "A record read from a file (BITS.json, a .tsmig) names a model file outside its own folder (an absolute path, a path with .., or one that resolves elsewhere) or none at all; the model file is executed, so it is not run."),
    "TS2262": (ERROR, "train_check_random_unkeyed",
               "A random op ran during a training mode check that Truestar cannot give a keyed draw (a random op of PyTorch's generator, attention dropout inside a fused kernel or with grouped query heads, dropout outside any module), so backends would draw different masks and nothing is compared."),
    "TS2263": (ERROR, "tolerance_reference_nondeterministic",
               "Two float64 runs of the function on the same inputs differ by more than float64 rounding (random numbers, dropout in training mode, state the function updates), so no tolerance is derived: one derived from such runs would pass almost anything."),
    "TS2264": (ERROR, "derived_close_failed",
               "assert_derived_close failed: the output is further from the float64 reference than a correct implementation of the function can be on these inputs; the report names the worst elements."),
    "TS2265": (ERROR, "expert_parallel_rank_failed",
               "A step of expert parallel routing (the local experts, a dispatch or a combine) failed on one or more ranks; every member raises with each rank's error, so none waits in the next exchange."),
    "TS1791": (ERROR, "context_parallel_bad_layout",
               "A context parallel layout cannot cut the sequence: seq must be a multiple of 2 * cp * block (two chunks per rank, whole tiles per chunk)."),
    "TS1792": (ERROR, "context_parallel_tree_not_aligned",
               "The canonical weight gradient tree over tiles needs seq / block to be a power of two, so that every chunk is an aligned subtree; another count would make the sum depend on cp."),
    "TS1793": (ERROR, "context_parallel_bad_option",
               "A context parallel option is not one of its values: the fold order (canonical or arrival) or a Links call the group cannot make (cp = 1 sends no message)."),
    "TS1794": (ERROR, "context_parallel_rank_failed",
               "A context parallel rank failed or did not finish in time; the message names the rank, the group size and the rank's error. The other ranks' results were not used."),
    # the opt in projection checks of contractions (docs/GEMM_VERIFY.md), TS2130 to TS2139
    "TS2130": (ERROR, "projection_fault",
               "A later call projection check (TRUESTAR_VERIFY=first+project) of a matmul or linear found a residual C r - A (B r) larger than any correct evaluation in the working precision can leave, summing in any order: an element of that call's output is wrong. The result was not returned."),
    "TS2131": (ERROR, "recompute_digest_mismatch",
               "On a later call under TRUESTAR_VERIFY=first+project, a value recomputed under recompute= has another digest than the stored value it replaces; the result was not returned."),
    # attestations and sampled training challenges (docs/ATTEST.md), TS2120 to TS2129
    "TS2120": (ERROR, "attest_signature_invalid",
               "No signature of the DSSE envelope verifies under the trusted Ed25519 key over the pre authentication encoding of its payload type and payload: the payload or payload type was edited, or another key signed it."),
    "TS2121": (ERROR, "attest_wrong_payload_type",
               "The envelope is validly signed but its payloadType is not application/vnd.in-toto+json, so its payload is not read as an in-toto statement."),
    "TS2122": (ERROR, "attest_wrong_predicate_type",
               "The signed payload is not an in-toto Statement v1, or its predicateType is not one of Truestar's (or not the one asked for)."),
    "TS2123": (ERROR, "attest_subject_mismatch",
               "A subject file of the statement is missing under the root directory, has no sha256 digest, or its bytes hash to another sha256 than the statement says."),
    "TS2124": (ERROR, "attest_malformed",
               "The envelope, statement or key cannot be read: not JSON, missing fields, bad base64, a subject name that leaves the root directory, or a key that is not Ed25519 in a form attest reads."),
    "TS2125": (ERROR, "attest_nothing_to_wrap",
               "attest wrap was given a document of no kind it signs (changepack manifest, evalcert certificate, training challenge report, bench result, bit certificate, bits record, kernel manifest, selftest record, qualification kit), a digest kind not given as a file, --base with a document that is not a kernel manifest, an artifact that is not a file or lies outside the root, or no subject at all; or attest provenance recorded a command that failed; nothing was written."),
    "TS2126": (ERROR, "challenge_step_failed",
               "A training step a challenge selected did not replay to its recorded loss, gradient norm or state bits (or the rewind to it stopped at an earlier step that did not)."),
    "TS2127": (ERROR, "challenge_bad_request",
               "A training challenge cannot be posed as asked: no recorded step, k above the step count without replacement, a miss target or bad fraction out of range, or a malformed journal head."),
    "TS2128": (ERROR, "attest_predicate_inconsistent",
               "The signed predicate's own evidence does not hold together: the changepack manifest fails its digest, the evalcert certificate_id does not match, a challenge report's selected steps, verdict or miss probability are not what its journal head and parameters give, a bit certificate's digest is not the hash of its runs, a kernel manifest's digest is not that of its content, a bench or kernel summary or verdict differs from its subject file, a selftest record or kit fails its seal, or a build record lacks a required field or names a source commit it does not list."),
    "TS2129": (ERROR, "challenge_journal_changed",
               "The training journal's chained hash is not the head the prover committed: the record changed after the commitment, so the challenge is refused before any replay."),
    # verifier bounds and declared input ranges (docs/VERIFIER_BOUNDS.md), TS2140 to TS2149
    "TS2140": (ERROR, "declared_range_can_overflow",
               "For some input inside the declared ranges a value can pass the target format's largest finite value: the op, its module and source line, its bound and the margin in bits are named; nothing beyond it is claimed."),
    "TS2141": (WARNING, "declared_range_unproven",
               "An op has no interval rule (or its rule cannot bound it from finite inputs), so the values computed from it are not proved to stay in range; the op is named and the values before it are proved."),
    "TS2142": (ERROR, "declared_range_invalid",
               "An input range declaration cannot be used: not the truestar.input_ranges schema, a float input with no range, an unknown input, min above max or a non finite end."),
    "TS2143": (ERROR, "rounding_model_unavailable",
               "No rounding model can be exported for this program: it is not compiled for the CPU, a size is not bound, or the compiled call failed its own check."),
    "TS2144": (ERROR, "rounding_model_replay_mismatch",
               "The exported rounding model does not reproduce the compiled bits when re-executed from the file alone, or a step's derived rounding contradicts the SEMANTICS.md rule it names: a bug in Truestar."),
    "TS2145": (ERROR, "certified_interval_violated",
               "A compiled output on a point of the certified box lies outside the interval the exact rounding model gives: the certificate is unsound, a bug in Truestar."),
    "TS2146": (ERROR, "certify_unsupported",
               "certify takes a float32 network of Linear layers with optional ReLU and reshapes, one input and one output; this program has another step."),
    "TS2147": (WARNING, "slope_exceeds_claim",
               "The fitted log log slope of a bounded tier's observed error grows faster than the exponent the claim states, or the error passes the stated bound at some K: the claim does not hold for these inputs."),
    # qualification kit and selftest on change (docs/QUALIFICATION.md, docs/SELFTEST.md), TS2200 to TS2205
    "TS2200": (ERROR, "qualkit_requirement_failed",
               "A tool operational requirement of the qualification kit is not met on this stack: one of its listed tests failed, or one of its selftest cases did not pass."),
    "TS2201": (INFO, "qualkit_requirement_owed",
               "A tool operational requirement is not claimed on this device in this version (owed, with the reason in the kit); it is reported, not checked."),
    "TS2202": (WARNING, "qualkit_requirement_not_run",
               "A requirement's listed tests were not run (no source checkout given with --tests) or were skipped, so the kit cannot say it is met."),
    "TS2203": (ERROR, "qualkit_test_missing",
               "A test the requirements list names does not exist in the checkout given with --tests (removed or renamed), so its requirement is not checked."),
    "TS2204": (INFO, "selftest_stack_unchanged",
               "truestar selftest --on-change found the same stack fingerprint (environment, device, version, shipped hashes) as the last passing run it keeps, and did not run again."),
    "TS2205": (ERROR, "qualkit_requirements_invalid",
               "The requirements document is not a truestar.requirements/1 file: a field is missing or a requirement id is listed twice."),
    # one command outsider check (truestar witness, docs/WITNESS.md), TS2520 to TS2528
    "TS2520": (INFO, "witness_same_bits",
               "A witness case gave the bits recorded for this version on this device and is within its bound of the published float64 reference."),
    "TS2521": (ERROR, "witness_bits_differ",
               "An exact witness case gave other bits than the bits recorded for this version, or two calls on the same inputs gave other bits: this machine does not compute what the version promises."),
    "TS2522": (ERROR, "witness_beyond_bound",
               "A witness case is farther from the published float64 reference than its bound, was refused, raised, or its first call was not verified."),
    "TS2523": (INFO, "witness_owed",
               "Nothing was recorded for this case on this device in this version (or no exact case passed to tamper), so its bits are not checked; it is listed as owed with the reason, and checked against float64 only."),
    "TS2524": (ERROR, "witness_tamper_not_refused",
               "The tamper probe moved one output element of a passing exact case by one ulp and the check accepted it: the check itself is broken, so no pass of this run can be trusted."),
    "TS2525": (ERROR, "witness_records_disagree",
               "Witness records from two machines give other bits for an exact case: the same version computes different results there."),
    "TS2526": (ERROR, "witness_corpus_invalid",
               "The witness corpus is not a truestar.witness.corpus/1 file, its cases do not match its digest (edited after it was written), or a case names an op or input count the corpus does not define."),
    "TS2527": (INFO, "witness_platform_bits",
               "A bounded witness case is within its bound of the float64 reference with other bits than recorded; recorded, not a failure."),
    "TS2528": (ERROR, "witness_record_invalid",
               "A record given to truestar witness --compare is not a witness record, or its content does not match its seal (edited, or sealed with another key)."),
    # silent wrong result sentinel for the installed libraries (truestar sentinel, docs/SENTINEL.md), TS2500 to TS2503
    "TS2500": (INFO, "sentinel_case_passed",
               "A sentinel case ran through the installed library (cuBLAS, cuDNN, hipBLASLt, MIOpen, the CPU math libraries or XLA) and every element is within the worst case float64 bound of the arithmetic the library promises."),
    "TS2501": (ERROR, "sentinel_library_wrong",
               "An installed library gave a result outside the worst case float64 bound for its op class: no correct implementation under these settings can produce it. The finding names the op, dtype, shape, worst element and the library versions."),
    "TS2502": (ERROR, "sentinel_library_raised",
               "An installed library raised on a sentinel case (a shape or dtype the library should accept), so the case has no result to check."),
    "TS2503": (ERROR, "sentinel_device_unavailable",
               "The device asked of truestar sentinel is not available here (no CUDA or ROCm device, or JAX does not import for xla), or the arguments do not go together."),
    # install time self test (truestar selftest, docs/SELFTEST.md), TS2100 to TS2105
    "TS2100": (INFO, "selftest_case_passed",
               "A selftest case is within its bound of the float64 reference and has the bits shipped with this version (or no hash was shipped for this device, and its bits were recorded)."),
    "TS2101": (ERROR, "selftest_bits_differ",
               "An exact tier selftest case gave other bits than the hash shipped with this version, or two calls on the same inputs gave other bits: the installed stack does not compute what this version promises."),
    "TS2102": (ERROR, "selftest_case_failed",
               "A selftest case is farther from the float64 reference than its bound, was refused, raised, or its first call was not verified."),
    "TS2103": (INFO, "selftest_platform_bits",
               "A bounded tier selftest case (one that calls the C math library) is within its bound but its bits differ from the shipped hash; recorded, not a failure."),
    "TS2104": (WARNING, "selftest_changed_since_record",
               "Compared with an earlier selftest record, a case changed bits or status; an exact tier change fails the run. The comparison lists every environment key that changed."),
    "TS2105": (ERROR, "selftest_record_invalid",
               "The earlier selftest record given to --against is not a selftest record, or its content does not match its seal (edited, or sealed with another key)."),
    # quick CPU self check of an install (truestar vouch, docs/VOUCH.md), TS2440 to TS2449
    "TS2440": (INFO, "vouch_passed",
               "truestar vouch passed: a native function compiled and matched its shipped bits, a small model compiled and matched float64 within its bound on a verified first call, and two runs gave the same bits."),
    "TS2441": (ERROR, "vouch_step_failed",
               "A step of truestar vouch failed (native function, small model or two run certificate): the verdict names the step, its own code and the error; this install does not compute what this version promises, or could not run the check."),
    # referee request log and standalone verify (truestar referee, docs/REFEREE.md), TS2600 to TS2609
    "TS2600": (ERROR, "referee_log_refused",
               "A referee request log is refused: the file cannot be read, its header names another format or a log version this Truestar does not read, a line is malformed or of an unknown kind, a program line's id is not the hash of its spec, a request id repeats, or a request names a program no earlier line defines."),
    "TS2601": (ERROR, "referee_program_refused",
               "A referee program spec is refused: another format or an unknown version, an unknown operation (matmul is not in version 1), a constant that is not a canonical hex float, a value read before it is written, or an op that does not build into exactly one Truestar kernel."),
    # agent run replay (truestar agentlog, docs/REPLAY.md), TS2740 to TS2749
    "TS2740": (ERROR, "agentlog_refused",
               "An agent log is refused: the file cannot be read, its header names another format or a version this Truestar does not read, a line is malformed, out of order or of an unknown kind, or the model file defines no get_replay_model()."),
    "TS2741": (ERROR, "agentlog_contract_differs",
               "The agent log was made under another contract than this process: another kernel set ID, other bit settings (effective ID) or another Truestar version; replay is refused before any step runs unless compare_anyway is given."),
    "TS2742": (ERROR, "agentlog_model_differs",
               "The model given for replay is not the logged model: its weights sha256, config, executor or dtype differ from the log header; replay is refused unless compare_anyway is given."),
    "TS2743": (ERROR, "agentlog_tampered",
               "A step of the agent log does not hold together: its stored output bytes do not match their sha256, or its chain hash does not follow from the header and the steps before it (a byte edited, a step removed or reordered). The message names the step."),
    "TS2744": (ERROR, "agentlog_reply_differs",
               "A model call rerun here gave other reply bytes than the log holds (another token, other logprob bits or other output tensor bits); the report names the first divergent step and where in the reply it differs."),
    "TS2745": (ERROR, "agentlog_agent_diverged",
               "On a program replay the agent asked for another call than the log holds at that step: another kind of call, another model request, another tool or other tool arguments, a call past the last step, or it stopped before the last step."),
    "TS2746": (INFO, "agentlog_reproduced",
               "The agent log holds together and, when a model was given, every model call rerun here gave the logged reply bytes; tool outputs came from the log."),
    # zero spread eval mode (truestar evalcert spread, docs/REPLAY.md), TS2750 to TS2759
    "TS2750": (INFO, "eval_spread_zero",
               "Every pass of the eval (each run at each batch size, the torch seed set before each) gave the same output bits for every sample: the spread of every metric is exactly 0."),
    "TS2751": (ERROR, "eval_spread_nonzero",
               "Passes of the eval gave different output bits: the report names the first sample that moved with its run and batch size, how many samples moved, and the spread of every metric."),
    # numerics receipts, ML-BOM and SPDX AI profile (truestar attest numerics|mlbom|spdx, docs/ATTEST.md), TS2780 to TS2799
    "TS2780": (ERROR, "numerics_bound_exceeded",
               "truestar attest numerics ran the artifact and an output's relative error against the float64 reference (per output, against its largest float64 magnitude) is above the bound, or an output could not be compared; the receipt was still signed, with verdict FAIL."),
    "TS2781": (ERROR, "mlbom_not_an_artifact",
               "An ML-BOM or SPDX element was asked for a file that is not a Truestar artifact: no TRUESTAR magic, a failed file checksum, or a header that is not JSON or holds no program."),
    "TS2782": (ERROR, "numerics_receipt_other_model",
               "The numerics receipt given with --numerics verifies, but it names a model artifact with another sha256 than the file the BOM or SPDX element is written for."),
    "TS2783": (ERROR, "spdx_not_ai_document",
               "The input is not an SPDX 3.0.1 JSON-LD document (the 3.0.1 context and an @graph list) nor an ai_AIPackage element, or it holds no ai_AIPackage element."),
    "TS2784": (ERROR, "spdx_aipackage_incomplete",
               "An ai_AIPackage element lacks a field the SPDX 3.0.1 AI profile makes required (spdxId, creationInfo, name, releaseTime, suppliedBy, downloadLocation, packageVersion, primaryPurpose), or holds a value of the wrong form (an enumeration value, string list, DictionaryEntry or date time)."),
    # serve receipts: per request conditions and their scope from docs/BITS_SCOPE.md (truestar.serve.receipt,
    # docs/SERVE.md), TS2760 to TS2779
    "TS2760": (ERROR, "serve_receipt_unreadable",
               "A serve receipt is refused: the file is not JSON, holds no receipt (a response body keeps it under truestar.receipt), names another receipt schema, lacks a field, or names a condition this Truestar does not know."),
    "TS2761": (ERROR, "serve_receipt_edited",
               "A serve receipt's digest is not the sha256 of its schema, conditions, identity and output: the receipt was edited after the server wrote it."),
    "TS2762": (INFO, "serve_receipts_same_bits",
               "Two serve receipts of the same weights and request have the same output bits (tokens, logprobs, top logprobs); the conditions that differ between them are listed with their docs/BITS_SCOPE.md verdicts."),
    "TS2763": (ERROR, "serve_receipt_unexplained_difference",
               "Two serve receipts of the same weights and request have different output bits although every differing condition is one docs/BITS_SCOPE.md marks as keeping the bits, or none differs: a measured scope row does not hold here."),
    "TS2764": (WARNING, "serve_receipt_difference_outside_scope",
               "Two serve receipts of the same weights and request have different output bits, and the conditions that differ include some outside the measured scope of docs/BITS_SCOPE.md (the bits change, not measured, no promise, or does not apply); those are named as the explanation."),
    "TS2765": (ERROR, "serve_receipts_not_comparable",
               "Two serve receipts name different weights or different requests (prompt, limits, sampling or stops), so their outputs are not expected to be equal and no serving condition explains a difference."),
    "TS2766": (ERROR, "serve_receipt_unfinished",
               "A serve receipt was asked for a request that has not finished, failed, or was never submitted to an engine: there is no final output to put in it."),
    "TS2720": (WARNING, "renamed_spelling",
               "An old spelling was used: the `--json PATH` flag (now `--json-out PATH`) or the old progress switch, now TRUESTAR_LOG (`truestar switches` names it). It still works in this release and is removed in the next one."),
    "TS2721": (ERROR, "sandbox_refused",
               "The sandbox profile (`truestar --sandbox`) refused an action: a network connection or name lookup to another machine, a write outside the working directory, or a GPU request."),
    "TS2722": (ERROR, "sandbox_timeout",
               "The command ran past the sandbox profile's wall clock cap (`truestar --sandbox`, 900 s unless `--sandbox=SECONDS` sets another) and was stopped."),
}


def severity(code: str) -> str:
    """The severity of a code: "error", "warning" or "info".

    Args:
        code: a TS code, for example "TS010" (the keys of ``CODES``).
    Returns:
        "error", "warning" or "info". An error means the result or run is wrong or refused; a warning means it may be
        wrong or slow; info is a fact worth knowing.
    Raises:
        KeyError: when ``code`` is not a code.
    Example:
        from truestar import codes

        assert codes.severity("TS010") == "error"
        assert codes.severity("TS094") == "info"
        assert all(codes.severity(c) in ("error", "warning", "info") for c in codes.CODES)
        try:
            codes.severity("TS99999")
        except KeyError:
            pass
        else:
            raise AssertionError("an unknown code has a severity")
    """
    return CODES[code][0]


def slug(code: str) -> str:
    """The stable snake case name of a code, for example "divergence" for TS010.

    Args:
        code: a TS code, for example "TS010" (the keys of ``CODES``).
    Returns:
        The name that tools use in place of the number. No two codes share a slug.
    Raises:
        KeyError: when ``code`` is not a code.
    Example:
        from truestar import codes

        assert codes.slug("TS010") == "divergence"
        assert codes.slug("TS001") == "backend_unavailable"
        names = [codes.slug(c) for c in codes.CODES]
        assert len(names) == len(set(names))                      # one name per code
        try:
            codes.slug("TS99999")
        except KeyError:
            pass
        else:
            raise AssertionError("an unknown code has a slug")
    """
    return CODES[code][1]


def fix(code: str) -> str:
    """What to do about a code: the next command, flag or code change (src/truestar/code_fixes.py).

    Every code has one; tests/test_error_codes.py fails on a code without it. Raises KeyError for a
    name that is not a code.

    Args:
        code: a TS code, a str.
    Returns:
        the fix text of the code.
    Raises:
        KeyError: code is not in CODES.
    Example:
        from truestar import codes

        text = codes.fix("TS010")
        assert "repro" in text
        print(text.splitlines()[0])
    """
    from .code_fixes import FIXES

    if code not in CODES:
        raise KeyError(f"unknown truestar code {code!r}; `truestar codes` lists them all")
    return FIXES[code]


def normalize(code: str) -> str:
    """The registered spelling of a code as people type it: ``ts10``, ``10``, ``[TS010]:`` and the slug
    ``divergence`` all give ``TS010``. Anything else comes back upper cased, so a lookup fails cleanly.

    Args:
        code: a TS code, a number, or a code's slug, a str.
    Returns:
        the code, a str.
    """
    text = code.strip().strip("[]:").strip()
    up = text.upper()
    digits = up[2:] if up.startswith("TS") else up
    if digits.isdigit():
        return "TS" + digits.lstrip("0").zfill(3)
    by_slug = {row[1]: c for c, row in CODES.items()}
    return by_slug.get(text.lower().replace("-", "_"), up)


def explain(code: str) -> Dict[str, str]:
    """Everything known about one code: code, severity, slug, meaning and fix (``truestar explain``).

    Args:
        code: a TS code, a str; case, spaces, brackets and a trailing colon are ignored.
    Returns:
        a dict with the keys "code", "severity", "slug", "meaning", "fix" and "url" (the code's row on the
        published Error codes page, ``docs_url``).
    Raises:
        KeyError: code is not in CODES.
    Example:
        from truestar import codes

        info = codes.explain("[ts010]:")            # case, brackets and the colon are ignored
        assert info["code"] == "TS010" and info["slug"] == "divergence" and info["severity"] == "error"
        print(sorted(info))
    """
    code = normalize(code)
    if code not in CODES:
        raise KeyError(f"unknown truestar code {code!r}; `truestar codes` lists them all")
    sev, name, meaning = CODES[code]
    return {"code": code, "severity": sev, "slug": name, "meaning": meaning, "fix": fix(code), "url": docs_url(code)}


def docs_url(code: str) -> str:
    """The full URL of a code's row on the published Error codes page.

    Args:
        code: a TS code, a str (any spelling ``normalize`` takes).
    Returns:
        ``https://sharvenrane.github.io/truestar/ERRORS/#ts010`` for TS010, a str.
    Raises:
        KeyError: code is not in CODES.
    Example:
        from truestar import codes

        assert codes.docs_url("TS010") == "https://sharvenrane.github.io/truestar/ERRORS/#ts010"
        assert codes.docs_url("ts10") == codes.docs_url("TS010")
    """
    c = normalize(code)
    if c not in CODES:
        raise KeyError(f"unknown truestar code {code!r}; `truestar codes` lists them all")
    return f"{DOCS_URL}ERRORS/#{c.lower()}"


_DOC_PATH = None


def doc_page_url(path: str) -> str:
    """The full site URL of a page given as its repository path: ``docs/MEMORY.md`` gives
    ``https://sharvenrane.github.io/truestar/MEMORY/``, ``docs/tutorials/index.md`` gives
    ``.../tutorials/``. Pages under docs/upstream/ are not on the site and keep their path.

    Args:
        path: a path such as ``docs/NAME.md`` (a leading ``docs/`` is optional), a str.
    Returns:
        the URL, a str.
    Example:
        from truestar import codes

        assert codes.doc_page_url("docs/MEMORY.md") == codes.DOCS_URL + "MEMORY/"
        assert codes.doc_page_url("docs/tutorials/index.md") == codes.DOCS_URL + "tutorials/"
    """
    rel = path[len("docs/"):] if path.startswith("docs/") else path
    if rel.startswith("upstream/") or not rel.endswith(".md"):
        return path
    stem = rel[:-3]
    if stem == "index":
        return DOCS_URL
    if stem.endswith("/index"):
        stem = stem[: -len("/index")]
    return f"{DOCS_URL}{stem}/"


def with_doc_urls(text: str) -> str:
    """``text`` with every ``docs/NAME.md`` path turned into the page's full site URL (doc_page_url).

    Args:
        text: a message or fix text, a str.
    Returns:
        the text with full URLs, a str.
    Example:
        from truestar import codes

        out = codes.with_doc_urls("see docs/MEMORY.md section 2")
        assert out == "see " + codes.DOCS_URL + "MEMORY/ section 2"
    """
    global _DOC_PATH
    if _DOC_PATH is None:
        import re

        _DOC_PATH = re.compile(r"(?<![\w/.])docs/[A-Za-z0-9_./-]+?\.md\b")
    return _DOC_PATH.sub(lambda m: doc_page_url(m.group(0)), text)


_CODE_IN_TEXT = None


def fix_line(message: str, code: Optional[str] = None) -> str:
    """For an error message that names a TS code (or for ``code``, when the error carries it apart from
    its message): the line naming its fix, else an empty string.

    Used by Truestar's own exceptions (``CodedError``) so a raised error says what to do next. A
    message that already carries a fix line gets none.

    Args:
        message: the text of an error message, a str.
        code: the code the error carries apart from its message, a str, default None.
    Returns:
        the fix line (starting with a newline) or an empty string.
    Example:
        from truestar import codes

        line = codes.fix_line("[TS010] the cuda backend diverged")
        assert line.startswith("\\n  fix (TS010): ")
        assert codes.fix_line("no code here") == ""
        print(line.strip()[:40])
    """
    global _CODE_IN_TEXT
    if "\n  fix (TS" in message:
        return ""
    if _CODE_IN_TEXT is None:
        import re

        _CODE_IN_TEXT = re.compile(r"\bTS\d{3,4}\b")
    m = _CODE_IN_TEXT.search(message)
    found = m.group(0) if m and m.group(0) in CODES else (code if isinstance(code, str) and code in CODES else None)
    if found is None:
        return ""
    try:
        text = fix(found)
    except KeyError:
        return ""
    return f"\n  fix ({found}): {with_doc_urls(text)} More: `truestar explain {found}`, or {docs_url(found)}"


class CodedError:
    """Mixin for exceptions: ``str(err)`` ends with the fix of the TS code the message names, or of the
    error's ``code`` attribute, or of its ``ts_code`` attribute when ``code`` is a slug (the errors of
    the native front end, DLPack and safetensors keep their slug in ``code``) (docs/ERRORS.md). Put it
    first in the bases: ``class E(CodedError, ValueError)``.

    Args:
        The arguments are those of the exception class it is mixed into; the mixin adds none.
    Example:
        from truestar import codes

        class MyError(codes.CodedError, ValueError):
            pass

        text = str(MyError("[TS010] the output diverged"))
        assert text.startswith("[TS010] the output diverged") and "fix (TS010)" in text
        print(text.splitlines()[1][:40])
    """

    def __str__(self) -> str:
        text = super().__str__()
        if os.environ.get("TRUESTAR_ERROR_STYLE", "").strip().lower() == "framed":
            try:
                from .errcontract import render
                return render(self.to_dict())
            except Exception:  # noqa: BLE001 - str() of an error never raises: fall back to the plain form
                pass
        return text + fix_line(text, ts_code_of(self))

    def to_dict(self) -> Dict[str, Any]:
        """The error as one agent error contract v2 object (docs/ERROR_CONTRACT.md): code, slug, severity,
        category, message, diagnosis, location, expected, actual, fix (text, applicability, edits,
        commands), retryable, doc_url, doc_path and exception.

        Returns:
            a JSON ready dict matching ``truestar.errcontract.ERROR_SCHEMA``. An error that names no TS code
            is reported as TS021.
        """
        from .errcontract import error_dict
        return error_dict(self)

    def render(self) -> str:
        """The framed text form of the error: title bar with slug and code, message, location, expected
        against actual, fix and docs link (``str(err)`` under TRUESTAR_ERROR_STYLE=framed).

        Returns:
            the text, a str.
        """
        from .errcontract import render
        return render(self.to_dict())


def ts_code_of(err: BaseException) -> Optional[str]:
    """The TS code an exception carries: its ``code`` attribute when that is a TS code, else the first
    TS code its message names, else its ``ts_code`` attribute (the class's code for errors whose
    ``code`` is a slug), else None.

    Args:
        err: an exception.
    Returns:
        a TS code in CODES, a str, or None.
    Example:
        from truestar import codes

        assert codes.ts_code_of(ValueError("[TS010] the output diverged")) == "TS010"
        assert codes.ts_code_of(ValueError("plain")) is None
        print(codes.ts_code_of(RuntimeError("TS002: failed")))
    """
    c = getattr(err, "code", None)
    if isinstance(c, str) and c in CODES:
        return c
    global _CODE_IN_TEXT
    if _CODE_IN_TEXT is None:
        import re

        _CODE_IN_TEXT = re.compile(r"\bTS\d{3,4}\b")
    for m in _CODE_IN_TEXT.finditer(Exception.__str__(err) if err.args else ""):
        if m.group(0) in CODES:
            return m.group(0)
    c = getattr(err, "ts_code", None)
    return c if isinstance(c, str) and c in CODES else None


@dataclass
class Issue:
    """One finding of a report: its code, the message and the backend it is about (empty for the report).

    ``as_dict()`` is the form the JSON reports carry (docs/AGENT_INTERFACE.md).

    Args:
        code: a TS code in CODES, a str.
        message: what was found, a str.
        backend: the backend the finding is about, a str, default empty (a report level issue).
    Raises:
        ValueError: code is not in CODES.
    Example:
        from truestar import codes

        issue = codes.Issue("TS010", "output 0 diverged", backend="cuda")
        assert issue.as_dict() == {"code": "TS010", "slug": "divergence", "severity": "error", "backend": "cuda",
                                   "message": "output 0 diverged"}
        try:
            codes.Issue("TS99999", "not a code")
        except ValueError:
            print("an unknown code is refused")
    """
    code: str
    message: str
    backend: str = ""  # empty for report level issues

    def __post_init__(self) -> None:
        if self.code not in CODES:
            raise ValueError(f"internal error: unknown truestar code {self.code}")

    def as_dict(self) -> Dict[str, str]:
        """The issue as a JSON ready dict.

        Returns:
            dict with the keys "code", "slug" and "severity" (from the code table), "backend" (None for a
            report level issue) and "message".
        """
        return {
            "code": self.code,
            "slug": slug(self.code),
            "severity": severity(self.code),
            "backend": self.backend or None,
            "message": self.message,
        }
