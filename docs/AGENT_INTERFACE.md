# Agent interface

Much ML debugging is now done by AI coding agents. This page is the contract they can rely on:
a versioned JSON document from `truestar check --format agent`, stable codes for every finding, and an
MCP server (`truestar mcp`) that exposes the same checks as tools.

## Command line

```
truestar check model.py --format agent                 # JSON on stdout, nothing else
truestar check model.py --backends cpu,cuda --format agent --repro-dir out/
truestar backends                                      # backends on this machine, as JSON
truestar codes                                         # every code below, as JSON
truestar mcp                                           # MCP server on stdin/stdout
```

`model.py` defines `get_model()` (an `nn.Module`) and `get_inputs()` (a tensor or a tuple of forward
arguments), and optionally `get_kwargs()`.

Exit codes are the same in every format:

| exit | meaning |
|---|---|
| 0 | every backend matches the float64 CPU reference |
| 1 | at least one backend is divergent or suspect |
| 2 | usage error: bad arguments, model file invalid, requested backend missing, reference failed |

With `--format agent`, stdout holds exactly one JSON document even on exit 2, and anything the user's
model prints is sent to stderr instead. The default output stays the human text report.
`TRUESTAR_FORMAT=agent` makes `--format agent` the default of every command that takes it (usage
errors included); an explicit `--format text` still wins.

## Schema (schema_version 1)

Compatibility rules: `schema_version` is bumped only when a field is removed or changes meaning.
New fields may appear at any time, so ignore fields you do not know. The JSON is strict: there is
never `NaN` or `Infinity`. A number that is not finite or was not measured is `null`, and the
`nonfinite_mismatch` and `shape_mismatch` flags next to it say why.

Top level:

| field | type | meaning |
|---|---|---|
| `schema_version` | int | `1` |
| `tool`, `command` | str | `"truestar"`, `"check"` |
| `truestar_version`, `torch_version` | str | versions that produced the document |
| `status` | str | `ok`, `suspect`, `divergent`, or `error` (exit 2) |
| `exit_code` | int | the process exit code, 0, 1 or 2 |
| `model` | object | `name`, `file` (relative to the working directory when inside it, else absolute; `TRUESTAR_PATHS=absolute` keeps it absolute, as do MCP tools; the same holds for `source`, `user_source`, `repro` and `next_actions[].file`), `dtype` |
| `reference` | str or null | `"CPU float64"`, or the degraded reference (see TS003) |
| `codes` | list of str | every distinct code in the document, in order of appearance |
| `issues` | list | `{code, slug, severity, backend, message}` for each finding |
| `backends` | list | one entry per backend checked, below |
| `skipped` | list | `{name, reason, code: "TS001", severity: "info"}` for backends not present |
| `next_actions` | list | what to do next, below; empty when status is `ok` |
| `available` | list of str | only on TS001 errors: backends that do exist here |
| `error` | object | only when `status` is `error`: the failure as one agent error contract v2 object (`truestar.error/2`, [ERROR_CONTRACT.md](ERROR_CONTRACT.md)) |
| `stderr_tail` | str | only from the MCP `check_model` tool, when the check wrote to stderr |

Each entry of `backends`:

| field | type | meaning |
|---|---|---|
| `name`, `device`, `description` | str | for example `cuda`, `cuda:0`, `NVIDIA GeForce RTX 5070 Ti, CUDA 12.8` |
| `status` | str | `ok`, `suspect` or `divergent` |
| `codes` | list of str | codes for this backend |
| `output` | object or null | final output: `rel_err`, `max_abs`, `nonfinite_mismatch`, `shape_mismatch` |
| `decisions` | object | `total`, `flips`, `near_tie_flips` (per input argmax changes, classifier outputs only) |
| `blamed_module` | object or null | the first module whose own error is over threshold, below |
| `modules_checked` | int | modules replayed alone on this backend |
| `modules_over_threshold_count` | int | how many modules are over threshold |
| `modules_over_threshold` | list | first 5: `key`, `type`, `status`, `rel_err` (own), `accumulated_rel_err`, `threshold` |
| `repro` | object or null | `path`, `command`, `control_command`, `device` |
| `error` | str or null | the exception when the model failed on this backend (TS002) |
| `notes` | list of str | the notes the text report prints for this backend (op drilldown, precision, failures) |
| `diagnosis` | list | the op drilldown's conclusions as data: `kind` `ill_conditioned_formula` (no op is wrong; the module's math loses its digits at `op`, op `op_index` of `op_total`, `amplification` = how much the exact float64 op magnifies one rounding) or `different_ops` (the module runs other ops here than in the reference), each with `module` and the `note` it came from |
| `stack` | object or null | compiler and runtime backends only (docs/BACKENDS.md): `kind` (`inductor`, `ort`, `trt`), `option`, `compute_dtype`, `engine_seconds`, `localization` (how the mismatch was localized, or why it was not needed), `localize_seconds`, `compiles`, `op_compiles`, and when present `providers`, `graph_breaks`, `blamed_kernels` (Inductor: each kernel of the blamed module with its ATen ops) or `blamed_engine_layers` (TensorRT layer names) |

For a stack backend, `modules_checked` counts the whole model engine plus each module compiled alone
during localization, and `blamed_op.kernel` (Inductor) is the fused kernel that computes the op:
`kernel`, `aten` (its ATen ops), `extern` (a library call such as `extern_kernels.mm`). The repro's
`control_command` runs the same inputs through eager PyTorch on CPU.

`blamed_module`:

| field | type | meaning |
|---|---|---|
| `name`, `key`, `type` | str | module path in the model (`layer3.1.bn2`), call key (`layer3.1.bn2#0`), class name |
| `leaf` | bool | true for a module with no children |
| `own_code` | bool | true when the error is in this module's own forward code, outside its submodules |
| `status` | str | `divergent` or `suspect` |
| `rel_err`, `threshold`, `ratio` | float or null | the module's own relative L2 error (replayed alone with reference inputs), its threshold, and their ratio |
| `nonfinite_mismatch`, `shape_mismatch` | bool | NaN/Inf where the reference has none, or a shape change |
| `error` | str or null | the exception if the module raised when replayed alone (TS014) |
| `source` | object or null | where the module's class is defined: `file`, `line`, `qualname`, `user_code` |
| `user_source` | object or null | the nearest module, itself or an enclosing one, defined in user code (not torch or another installed library), plus its `module` path |

For a blamed `nn.Linear` inside the user's `MLP`, `source` points into torch and `user_source` points
at `class MLP`. Both come from `inspect.getsourcefile` and `inspect.getsourcelines`; either can be null
for classes built at run time.

Each entry of `next_actions` has `kind`, `description` and `command` (a shell command or null), and may
carry `backend`, `file`, `line`, `current` or `repro_dir`. Kinds:

| kind | when |
|---|---|
| `confirm_repro` | a repro was written: run it, exit 1 confirms the divergence on its own |
| `control_repro` | run the same repro on CPU, exit 0 shows the kernel on the backend is at fault |
| `rewrite_formula` | `diagnosis` holds `ill_conditioned_formula` for a user class: no kernel is wrong, rewrite the step at `op` in a stable form; `file`, `line`, `op`, and `command` reruns the check. It comes before `inspect_source` would |
| `inspect_source` | `file` and `line` of the user class to read |
| `pin_torch` | the blamed module is a library class: test other torch releases, `current` is the installed one |
| `report_upstream` | library class with a repro: report with the `repro_dir` folder |
| `injected_fault` | the blamed module is a `truestar.testing` fault injector |
| `inspect_failure` | the model raised on this backend (TS002) |
| `wrap_in_module` | the output diverges but no module is to blame (TS012) |
| `check_control_flow` | different modules ran on the backend (TS004) |
| `check_flips` | predictions changed (TS013) |
| `note_reference_degraded` | the float64 reference could not run (TS003) |
| `use_available_backends` | a requested backend is missing (TS001) |
| `fix_path` | TS020: the model file does not exist |
| `fix_import` | TS020: importing the model file raised; `command` runs it with python for the traceback |
| `fix_model_build` | TS020: `get_model()` or `get_inputs()` raised |
| `fix_model_file` | TS020: the file lacks `get_model()` or `get_inputs()` |

## Codes

Codes never change meaning once released. They appear in the agent JSON, in the full `--json` report
(`codes` and `issues`) and in the text report, next to the line they explain.

| code | severity | slug | meaning |
|---|---|---|---|
| TS001 | error | backend_unavailable | a requested backend is not on this machine (exit 2); `info` when only listed in `skipped` |
| TS002 | error | model_failed_on_backend | the model raised on this backend |
| TS003 | warning | reference_degraded | the float64 reference failed, so CPU bugs cannot be detected |
| TS004 | warning | module_set_differs | different modules ran on the backend than on the reference |
| TS005 | error | reference_failed | the model could not run on the CPU reference at all (exit 2) |
| TS010 | error | divergence | a module's own output is wrong, not just imprecise |
| TS011 | warning | suspect | a module's own error is over threshold but under the divergent cutoff |
| TS012 | error | output_divergent_unattributed | the output diverges but no single module is to blame |
| TS013 | warning | prediction_flips | per input predictions changed beyond near ties |
| TS014 | error | module_replay_failed | a module raised when replayed alone on the backend |
| TS015 | warning | ill_conditioned | truestar check: a module's own error is over threshold but within 10x what the exact float64 math shows when its inputs and weights, rounded to the model dtype, move by one rounding of the arithmetic a correct kernel uses; SUSPECT, not DIVERGENT |
| TS016 | warning | threshold_lifted_by_noise | A module's own error is over the 0.1 divergent cap and over twice its noise floor, and is not divergent only because that measured noise floor (a correct run of the module in this precision) lifted its threshold: the backend is within 10x of a correct run, which is all the check can say |
| TS017 | warning | over_derived_bound | truestar check: a leaf module within its fixed threshold is over the derived per element or per slice bound of a correct kernel (float64 math on the same rounded inputs); SUSPECT, the layer's `bound` field has the verdict |
| TS018 | info | reference_cast_kept_float64 | truestar check: the model's own narrowing casts were kept in float64 in the reference run; in place copies into narrower tensors are named |
| TS020 | error | model_file_invalid | model file missing, failing to import, or lacking get_model() / get_inputs() (exit 2) |
| TS021 | error | usage_error | invalid command line or tool arguments (exit 2), or a `truestar.options` setting that names no user switch or a value outside its choices |
| TS023 | error | bad_call | a parameter tree without a layer's entry, a layer input of the wrong width, a step called without its TrainState, a layer built with a size below 1 or an unknown dtype, export of something that is neither a torch module nor a native function |
| TS022 | error | optional_dependency_missing | a requested path needs an optional module that is not installed (numba for CPU kernels: `pip install "truestar[cpu-kernels]"`; onnx, ai-edge-litert or executorch for `truestar conform` on .onnx, .tflite or .pte); raised as `truestar.deps.MissingDependencyError` |
| TS400 | warning | stack_cpu_fallback | a GPU runtime (ORT CUDA) ran floating point nodes on the CPU with no error; the message names each node and its module |
| TS401 | error | stack_provider_missing | the requested execution provider did not load, so the whole model ran on the CPU |
| TS402 | error | stack_fusion_only | the compiled whole model diverges but every module compiled alone matches (fusion across modules, or code between them) |
| TS403 | info | stack_graph_breaks | torch.compile split the model into several graphs; code between them ran eagerly |
| TS560 | error | webgpu_session_on_cpu | WebGPU backend: ONNX Runtime could not create the WebGPU EP and ran the graph on its CPU EP; nothing is reported as WebGPU (docs/WEBGPU.md) |
| TS561 | warning | webgpu_nodes_on_cpu | WebGPU backend: compute nodes ran on the CPU EP, named; the result is WebGPU plus CPU |
| TS562 | error | onnx_export_failed | WebGPU backend: the model or a module could not be exported to ONNX, so it was not checked there |
| TS563 | error | onnx_export_differs | WebGPU backend: the exported graph is already off on ONNX Runtime's CPU EP, so the export changes the result, not WebGPU |
| TS564 | warning | observer_effect | WebGPU backend: the tapped or profiled run gave a different final output than the plain run; per module numbers from it are untrusted |
| TS565 | warning | webgpu_nondeterministic | WebGPU backend: two identical runs gave different outputs |
| TS566 | error | dawn_probe_divergent | `truestar.webgpu.dawn`: a single op compute shader on Dawn is off beyond the bar for its precision; reserved, not emitted yet (the `webgpu/dawn.py` docstring promises it) |
| TS420 | error | memory_budget_exceeded | compiler: a program's planned peak memory exceeds `memory_budget`; raised as `truestar.compiler.memory.MemoryBudgetError` before any launch, naming the line at the peak and the largest batch that fits (docs/MEMORY.md) |
| TS421 | error | recompute_not_bitwise | compiler: a recomputed value is not bitwise equal to the stored one; raised as `truestar.compiler.runtime.RecomputeMismatchError`, result not returned (docs/MEMORY.md) |
| TS422 | error | batch_split_refused | compiler: `split_batch` cannot run the program in blocks of rows along its batch symbol (not compiled with deterministic=True, an output without the batch axis, or the symbol inside a shape expression) (docs/MEMORY.md) |
| TS423 | error | batch_split_not_bitwise | compiler: a call split into blocks of rows did not give the bits of the unsplit call; the result is not returned (docs/MEMORY.md) |
| TS160 | error | port_divergence | `truestar port`: a candidate module computes differently from its mapped reference module on the same inputs |
| TS161 | warning | port_suspect | `truestar port`: a candidate module's own difference is above float32 noise but below the divergent cutoff |
| TS162 | error | weights_unmatched | `truestar port`: a weight one forward reads has no counterpart in the other model (a dropped adapter) |
| TS163 | error | weights_unused | `truestar port`: a weight present in both models is never read by one forward |
| TS164 | info | weights_layout_changed | `truestar port`: weights matched through a transpose, permutation, fused slice or merged adapter |
| TS165 | warning | weight_values_differ | `truestar port`: weights matched by shape or dtype cast only, values differ |
| TS166 | error | port_output_divergent_unattributed | `truestar port`: outputs differ but no mapped module is to blame |
| TS167 | info | modules_unmapped | `truestar port`: modules with no counterpart (inlined or unmatched) |
| TS168 | error | port_replay_failed | `truestar port`: a candidate module raised when replayed with the reference inputs |
| TS169 | warning | weights_dead | `truestar port`: a weight in one model only that its forward never reads |

`truestar port reference.py candidate.py --format agent` uses the same envelope with
`"command": "port"`; its fields are documented in [PORT_CHECK.md](PORT_CHECK.md).
| TS090 | info | remedy_verified | `truestar fix`: a remedy was applied and the rerun check is clean |
| TS091 | warning | remedy_partial | `truestar fix`: remedies lower the error or flips measurably, check not clean |
| TS092 | error | remedy_unresolved | `truestar fix`: no remedy cleared the blamed module; report upstream |
| TS093 | error | remedy_not_applicable | `truestar fix`: no single ATen op is to blame, so an op remedy cannot apply |
| TS094 | info | precision_plan_verified | `truestar fix --int8`: kept layers bring simulated flips under the target |
| TS095 | warning | precision_plan_unmet | `truestar fix --int8`: the flip target was not reached in simulation |

## Example

`truestar check faulty.py --backends cpu,cuda --format agent` on a model whose `Scaler` module is
wrong only on CUDA (shortened: the cpu backend entry and `skipped` are cut):

```json
{
  "schema_version": 1,
  "tool": "truestar",
  "command": "check",
  "truestar_version": "0.1.0",
  "torch_version": "2.11.0+cu128",
  "status": "divergent",
  "exit_code": 1,
  "model": {"name": "faulty", "file": "/work/faulty.py", "dtype": "float32"},
  "reference": "CPU float64",
  "codes": ["TS010"],
  "issues": [
    {"code": "TS010", "slug": "divergence", "severity": "error", "backend": "cuda",
     "message": "module bad#0 (Scaler) own error 5.00e-01 vs threshold 5.0e-03"}
  ],
  "backends": [
    {
      "name": "cuda",
      "device": "cuda:0",
      "description": "NVIDIA GeForce RTX 5070 Ti, CUDA 12.8",
      "status": "divergent",
      "codes": ["TS010"],
      "output": {"rel_err": 0.47, "max_abs": 0.61, "nonfinite_mismatch": false, "shape_mismatch": false},
      "decisions": {"total": 16, "flips": 0, "near_tie_flips": 0},
      "blamed_module": {
        "key": "bad#0", "name": "bad", "type": "Scaler", "leaf": true, "own_code": false,
        "status": "divergent", "rel_err": 0.5, "threshold": 0.005, "ratio": 100.0,
        "nonfinite_mismatch": false, "shape_mismatch": false, "error": null,
        "source": {"file": "/work/faulty.py", "line": 6, "qualname": "truestar_user_model.Scaler", "user_code": true},
        "user_source": {"file": "/work/faulty.py", "line": 6, "qualname": "truestar_user_model.Scaler", "user_code": true, "module": "bad"}
      },
      "modules_checked": 4,
      "modules_over_threshold_count": 1,
      "modules_over_threshold": [
        {"key": "bad#0", "type": "Scaler", "status": "divergent", "rel_err": 0.5,
         "accumulated_rel_err": 0.5, "threshold": 0.005}
      ],
      "repro": {
        "path": "/work/.truestar/repro/cuda_bad_0/repro.py",
        "command": "\"/usr/bin/python3\" \"/work/.truestar/repro/cuda_bad_0/repro.py\"",
        "control_command": "\"/usr/bin/python3\" \"/work/.truestar/repro/cuda_bad_0/repro.py\" cpu",
        "device": "cuda:0"
      },
      "error": null
    }
  ],
  "next_actions": [
    {"kind": "confirm_repro", "backend": "cuda",
     "description": "Run the repro on cuda; exit code 1 confirms the divergence on its own.",
     "command": "\"/usr/bin/python3\" \"/work/.truestar/repro/cuda_bad_0/repro.py\""},
    {"kind": "control_repro", "backend": "cuda",
     "description": "Run the same repro on CPU; exit code 0 shows the module itself is fine and the cuda kernel is at fault.",
     "command": "\"/usr/bin/python3\" \"/work/.truestar/repro/cuda_bad_0/repro.py\" cpu"},
    {"kind": "inspect_source", "backend": "cuda", "file": "/work/faulty.py", "line": 6, "command": null,
     "description": "The blamed module bad#0 is your class truestar_user_model.Scaler. Check its forward for code that behaves differently on cuda."}
  ]
}
```

## MCP server

`truestar mcp` speaks the Model Context Protocol over stdio (newline delimited `JSON-RPC 2.0`). It uses
the official `mcp` Python package when that is installed and otherwise a builtin server with no
dependencies; `--impl sdk` or `--impl builtin` forces one. The sdk transport takes mcp 1.10 and later, through the
1.x Server decorators or the 2.x `on_list_tools`/`on_call_tool` handlers; when the installed mcp has
neither, auto picks builtin and `--impl sdk` exits 2 naming the installed version. Both expose the same
tools:

| tool | arguments | returns |
|---|---|---|
| `list_backends` | none | `{backends: [...], torch_version}` |
| `check_model` | `model_path` (required), `backends` (list), `repro_dir`, `write_repro` (default true), `timeout_s` | the agent JSON above |
| `run_repro` | `repro_path` (required), `device`, `timeout_s` | `{exit_code, reproduced, passed, stdout, stderr, command}` |
| `grad_check` | `model_path` (required), `backends`, `steps` (default 0), `lr`, `repro_dir`, `write_repro`, `timeout_s` | the `--backward` agent JSON (docs/GRAD_CHECK.md) |
| `port_check` | `reference_path`, `candidate_path` (both required), `timeout_s` | the `port` agent JSON (docs/PORT_CHECK.md) |
| `invariance_check` | `model_path` (required), `backends`, `sizes` (list of ints, each at least 2), `rows`, `decode`, `seq_pad`, `try_flags` (default true), `timeout_s` | the `invariance` agent JSON (docs/INVARIANCE.md) |
| `record` | `model_path`, `output_path` (both required), `backend`, `ops` (`none`, `all` or module names), `outputs_only`, `max_mb`, `timeout_s` | the `record` agent JSON: path, size, sha256, fingerprint |
| `diff` | `recorded_path` (required), `current_path` (omit to replay here), `model_path`, `backend`, `repro_dir`, `write_repro`, `strict`, `timeout_s` | the `diff` agent JSON (docs/RECORD_DIFF.md) |
| `verify_kernel` | `reference_path`, `candidate_path` (both required), `device`, `dtypes` (list), `shapes` (default true), `timeout_s` | the `kernel` agent JSON (docs/KERNEL_CHECK.md) |
| `export_model` | `model_path`, `output_path` (both required), `static_batch`, `max_batch`, `second_batch`, `tolerance`, `decompose`, `timeout_s` | `status` `written` or `refused`, `artifact` (`path`, `bytes`, `format_version`, `program_hash`, `evidence`), `stdout`, `stderr`, `next_actions` |
| `verify_foreign_kernel` | `reference_path` (required), `candidate_path` (optional with `compile_mode`), `compile_mode`, `device`, `protocols` (list), `timeout_s` | the `verify` agent JSON (docs/VERIFY.md) |
| `first_divergence` | `a_path`, `b_path` (both required), `reference_path`, `order`, `timeout_s` | the `firstdiff` agent JSON (docs/BISECT.md) |
| `bits_check` | `bits_path`, `root`, `model_path` (all required; `model_path` is relative to `root` and is executed), `device`, `timeout_s` | the `bits check` agent JSON (docs/BISECT.md) |
| `migrate_check` | `recorded_path`, `root`, `model_path` (all required; `model_path` is relative to `root` and is executed), `device`, `timeout_s` | the `migrate-check compare` agent JSON (docs/MIGRATE_CHECK.md) |
| `evalcert_check` | `certificate_path`, `harness_path` (both required), `device`, `timeout_s` | the `evalcert check` agent JSON (docs/EVAL_CERT.md) |
| `explain_code` | `codes` (required, list: `TS010`, `ts10`, `10` or a slug) | `{codes: [{code, severity, slug, meaning, fix, url}], unknown: [...]}` (`url`: the code's row on the published Error codes page), answered in process |

Every tool carries MCP `annotations` (spec 2025-11-25 `ToolAnnotations`; hints, not guarantees):
`openWorldHint` false on all (no network); `readOnlyHint` true except `check_model`, `grad_check`
and `diff` (they add repro files: `destructiveHint` false) and `record` and `export_model` (they
overwrite their output file: `destructiveHint` true); the writing tools are `idempotentHint` true.

Results carry the document both as `structuredContent` and as JSON text in `content`. `isError` is
true only when the tool could not do its job (exit 2, bad arguments, a crashed repro), never because a
divergence was found or an export was refused. `check_model`, `grad_check` and `diff` write repros
to `.truestar/repro/` next to the model file (for `diff`, next to the recording) by default. Every
tool runs the CLI in a child process, so a crash or a print in the model cannot break the protocol
stream, and the server itself never imports torch.

Tools only run or overwrite files Truestar wrote: `run_repro` runs only `repro.py` files written by
`truestar check`; `diff` reads only files that start with the `.tsrec` magic (a replay imports the
model file a recording names, so a foreign file is refused before anything runs); `record` and
`export_model` refuse to overwrite an existing file that is not a recording or an artifact. Model
files are the one exception by design: the tools import the `model_path` the agent passes, as the
CLI does.

The `export_model` document uses the common envelope with `"command": "export"`. `truestar export`
itself has no `--format agent`; the tool reads the artifact header (docs/EXPORT.md, file format) to
fill `artifact`, and a refusal comes with `next_actions` kind `fix_export` and the reason in
`stderr`. After a successful export, `next_actions` holds `run_artifact` with a `truestar run`
command.

Register it with an agent, for example in an MCP client config:

```json
{"mcpServers": {"truestar": {"command": "python", "args": ["-m", "truestar", "mcp"]}}}
```

## Op level fields (added 2026-11-24)

Each backend object also carries `blamed_op` (the exact ATen op inside the blamed module: `op`,
`module`, `index`, `total`, `inputs`, `rel_err`, `threshold`, `ratio`, `runs_in_reference`) and
`op_repro` (same shape as `repro`, pointing at `op_repro.py`). Both are null when op drilldown found
nothing. When an op repro exists, `next_actions` starts with `confirm_op_repro`. These fields are
additive, so `schema_version` stays 1.

## Layer fields of the full report (added 2026-11-28)

Each entry of a backend's `layers` in the full `--json` report also carries:

| field | type | meaning |
|---|---|---|
| ill_conditioned | object or null | TS015 evidence: unit_roundoff, arithmetic, perturbed_rel_err, perturbed_local_err, amplification, own_rel_err, factor, seeds |
| bound | object or null | TS017 verdict of the derived per element and per slice bound (leaf modules within the fixed floors, eager torch backends): ok, worst (element or slice), ratio, at, bad_elements, elements, max_ulps, slice_ratio, slice_limit, seconds |

## Invariance (added 2026-11-24)

`truestar invariance model.py --format agent` prints a document of the same envelope with
`command: "invariance"`; its fields, next action kinds and codes are in docs/INVARIANCE.md.

| code | severity | slug | meaning |
|---|---|---|---|
| TS050 | warning | batch_variant | a row is not bitwise identical inside other batches, positions or padding |
| TS051 | warning | nondeterministic | the same row run twice alone gives different bits |
| TS052 | error | batch_dependent | a row's output depends on other rows beyond float tolerance |
| TS053 | warning | invariance_flips | the non invariance flips argmax predictions or greedy tokens |
| TS054 | warning | invariance_unattributed | not invariant, but no single module or op was named |
## Record and diff (added 2026-11-24)

`truestar record model.py -o run.tsrec --format agent` and `truestar diff run.tsrec --replay --format
agent` use the same envelope with `command` set to `record` or `diff`, codes TS060 to TS071 and their
own `next_actions` kinds (`pin_version`, `report_upstream` with an op repro, `restore_precision_flag`
and others). The fields are listed in docs/RECORD_DIFF.md. These are additive, so `schema_version`
stays 1.

| code | severity | slug | meaning |
|---|---|---|---|
| TS060 | error | env_divergence | a module's own output changed between environments beyond any precision explanation |
| TS061 | warning | env_precision_change | changed within the band of a precision setting that differs (TF32) |
| TS062 | info | env_numerical_noise | changed within the dtype band |
| TS063 | info | env_changed | the environment fingerprints differ |
| TS064 | error | module_state_differs | different parameters or buffers than recorded |
| TS065 | error | record_invalid | the recording is missing, truncated, modified or of an unknown version (exit 2) |
| TS066 | warning | call_set_differs | different module calls ran than recorded |
| TS067 | warning | replay_failed | a recorded module call could not be replayed |
| TS068 | info | isolation_limited | changed modules saw different inputs; replay isolates every module |
| TS069 | error | inputs_differ | the two recordings fed different model inputs |
| TS070 | error | record_too_large | the recording would exceed its size limit (exit 2) |
| TS071 | warning | instrumented_path_differs | recording hooks changed the model's code path |
## Backward check (added 2026-11-24)

`truestar check model.py --backward [--steps N] --format agent` emits the same envelope with
`"mode": "backward"` and per backend `blamed_module.gradient`, `norm_ratio`, `cosine`,
`forward_status`, `backward_only`, `blamed_op.node`, `grad_norm_ratio`, `trend` and
`injected_faults`. Full field list and method: docs/GRAD_CHECK.md. Additive, so `schema_version`
stays 1. Codes:

| code | severity | slug | meaning |
|---|---|---|---|
| TS180 | error | grad_divergence | a module's own backward is wrong while its own forward matches |
| TS181 | warning | grad_suspect | own gradient error over threshold, under the divergent cutoff |
| TS182 | error | grad_forward_divergent | gradients diverge and the module's own forward diverges too |
| TS183 | warning | grad_norm_drift | gradient norm drifts from a correct run over the training steps |
| TS184 | error | backward_replay_failed | the module raised when its backward was replayed alone |
| TS188 | warning | grad_near_tie_mask_flip | a parent is off float64 only through ReLU masks that flip at near ties (every leaf clean, a rounded run with the backend's masks matches) |
| TS189 | warning | grad_threshold_lifted_by_noise | A module's own gradient error is over the 0.1 divergent cap and over twice its noise floor, and is not divergent only because that measured noise floor lifted its threshold: the backend is within 10x of a correct run |

## `truestar fix` documents (added 2026-11-24)

`truestar fix model.py --format agent` prints one document with the same envelope (`schema_version`
1, `tool`, `truestar_version`, `torch_version`, `status`, `exit_code`, `model`, `codes`,
`issues`, `next_actions`) and `command` set to `"fix"`. `status` is `clean`, `resolved`,
`improved`, `not_applicable` or `unresolved`; exit code 0 for clean and resolved, else 1.
Each entry of `backends` has `outcome`, `reason`, `before` and `after` (status, output error,
flips, blamed module and op with their own errors), `remedies` (op, device type, decomposition),
`attempts` (every candidate with its op level error, rerun check status and how many calls it
replaced), `cost` (`baseline_ms`, `remedied_ms`, `overhead_pct`, `reps`) and `upstream` (paths
of `op_repro`, `repro` and a drafted report when one exists). `next_actions` kinds:
`apply_remedy`, `apply_partial_remedy`, `report_upstream`, `inspect_source`. With `--int8`
the document carries `precision_plan` instead of `backends`, with next action
`keep_layers_in_float` or `raise_target_or_retrain`. Details: [FIX.md](FIX.md).
## RL pair check (added 2026-11-24)

`truestar rlpair pair.py --format agent` emits the same envelope with `"command": "rlpair"`:
`logprobs` (statistics, importance ratio, worst positions), `blamed_module` (with `kind`,
`first_position`, `first_step`, `input_diffs`, `source`), `blamed_op` (with `sampler_scalars`,
`trainer_scalars` and a `hint`), `temperature`, `weights`, `batch_composition`, `batch_invariant`
and `next_actions`. Fields and method: docs/RL_PAIR.md. Additive, so `schema_version` stays 1.

`truestar rlpair --rollout OUT.npz --format agent` (`"role": "rollout"`: `digest`, `setup`, `sampler`)
and `truestar rlpair --score IN.npz --format agent` (`"role": "trainer"`: `tokens`,
`logits_bitwise_equal`, `logprobs_bitwise_equal`, `kl_max`, `kl_mean`, `k1`, `k3`, `ratio_min`,
`ratio_max`, `sampler`, `trainer`, `worst`; exit 1 with TS1833 on any difference) run the sampler and
the trainer on two devices through a file (docs/RL_PAIR.md, "Two machines"). `--mode policy` is the
default and the supported path; `--mode same_bits` does not yet support RoPE decoders (the built in
policy is one) and is refused on both sides before anything compiles with TS1092 (exit 2), the
document's message naming the ops (cos, sin) and pointing to `--mode policy`.

| code | severity | slug | meaning |
|---|---|---|---|
| TS190 | error | rl_module_divergence | a module computes differently in the sampler than in the trainer for the same positions |
| TS191 | warning | rl_precision_mismatch | logprobs differ only as far as the sampler dtype explains |
| TS192 | info | rl_logprob_noise | logprobs differ only at rounding level |
| TS193 | error | rl_mismatch_outside_modules | every module matches; the gap is outside the modules (temperature fitted) |
| TS194 | error | rl_sampler_weights_differ | sampler parameters are not the trainer's rounded to the sampler dtype |
| TS195 | warning | rl_sampler_batch_variant | the sampler's logprobs for a row change with its batch |
| TS196 | info | rl_modules_unmapped | module calls that could not be lined up with sampler positions |
| TS197 | error | rl_inputs_differ | a module gets integer inputs (positions, masks) that differ at the same position |
| TS198 | warning | rl_ratio_outside_clip | importance ratios outside the clip range |
| TS185 | error | rl_kernel_swapped | with `--kernels rl`, a module runs another kernel for one op in the sampler than in the trainer; the op is named |
| TS186 | error | rl_tp_mismatch | trainer logprobs at TP 1 and the simulated TP size are not bitwise equal |
| TS187 | error | rl_kernels_not_bitwise | with `--kernels rl`, same kernels in every module but logprobs not bitwise equal |
| TS199 | error | rl_pair_invalid | the pair file or the trainer and sampler outputs are invalid (exit 2) |
## Sentinels and `truestar profile` (added 2026-11-24)

Compiled programs with `sentinels=` (docs/COMPILER.md, Sentinels) raise `truestar.compiler.SentinelError`;
`SentinelError.to_dict()` gives `code`, `check`, `op`, `value`, `source`, `file`, `line`, `index`,
`bad_value`, `count`, `numel`, `step`, `fused_ops`, `region`, `iterations`. Index bounds are checked
in every compiled program and raise the same error with TS504.

`truestar profile model.py --format agent` prints one document with the usual envelope and
`"command": "profile"`: `totals`, `accounting` (`steps_run`, `steps_timed`, `unaccounted`),
`first_call`, `steps` (per step `kind`, `shape`, `ops`, `fused`, `lines`, `calls`, `gpu_ms`, `share`,
`bytes`, `gb_per_s`, `flops`, `tflop_per_s`), `lines` and, with `--crosscheck`, `crosscheck`.
Fields and method: [PROFILE.md](PROFILE.md). Exit code 0, or 1 when a step run has no valid time.

| code | severity | slug | meaning |
|---|---|---|---|
| TS500 | error | sentinel_nan | a compiled in check found NaN; op, line and first offending element named |
| TS501 | error | sentinel_inf | an infinity no infinite constant explains (register overflow, log(0), an infinite input) |
| TS502 | error | sentinel_overflow | a float16 or bfloat16 value finite in float32 became Inf on store |
| TS503 | error | sentinel_div_by_zero | a division had a zero denominator (float or integer) |
| TS504 | error | sentinel_index_bounds | an index out of bounds or repeated where it must be unique; nothing was read or written out of bounds |
| TS505 | error | runtime_requirement_failed | an input breaks a condition the imported model relies on (IR op `require`); first failing entry named, no output returned |
| TS510 | error | profile_events_unaccounted | a step run has no valid GPU time; the profile says it is incomplete |
| TS511 | warning | profiler_dropped_events | torch.profiler saw fewer kernel launches than the runtime made |
| TS512 | info | profile_fallback_time | steps run through the float64 fallback; their time is listed |
| TS800 | error | graph_capture_refused | a compiled program could not be recorded into a CUDA graph; nothing ran in its place |
| TS801 | error | graph_replay_mismatch | the recorded graph gave other bits than the verified call; refused |
| TS802 | error | graph_bound_input_swapped | an input bound by address was not the tensor the graph was recorded with |
| TS803 | warning | l2_persist_graph_without_window | inside truestar.l2_persist a graph recorded before the block replayed without the L2 window; same bits |

## `truestar range` documents (added 2026-11-24)

`truestar range model.py --target fp16 --format agent` emits the same envelope with `"command":
"range"`. `status` is `ok` (exit 0), `at_risk`, `overflow` or `remedied` (exit 1); usage errors are
exit 2 with TS020 or TS021. Fields: `target` (name, format, max, min_normal, significand_bits,
decomposed, nan_to_inf), `headroom_bits`, `calibration_inputs`, `counts` (float values, proven safe
statically, safe on the calibration inputs only), `twin` and `target_run` (rel_err, cosine_min,
cosine_mean, nonfinite, flips, real_flips, rows), `sites` and `info` (each: kind, value, op, hidden,
aten, module, module_type, file, line, code, peak, headroom_bits, static_peak,
static_headroom_bits, proven_safe_statically, share_below_normal, precision_bits, origin, effect,
remedy), `remedies` (remedy, passed, result, detail, cost, exact_rel_err) and `chosen_remedy`.
`next_actions` kinds: `inspect_source`, `apply_rescale`, `apply_fp32`, `apply_clamp`,
`keep_float32`, `add_calibration`. Method: docs/RANGE.md. Additive, so `schema_version` stays 1.

| code | severity | slug | meaning |
|---|---|---|---|
| TS300 | info | range_clean | every value fits and the emulated target matches its range unlimited twin |
| TS301 | error | range_overflow | an op's output exceeds the format's maximum on a calibration input |
| TS302 | error | range_hidden_overflow | an intermediate inside a composite op the target runs decomposed exceeds the range |
| TS303 | warning | range_near_overflow | a value within the headroom of the maximum, not proven safe by its static bound |
| TS304 | warning | range_underflow | most nonzero values of an output fall below the smallest normal value |
| TS305 | warning | range_precision_loss | an op replayed alone with rounded inputs keeps fewer than 2 correct bits |
| TS306 | error | range_target_diverges | the emulated target is worse than its twin (non finite, flips, larger error) |
| TS307 | info | range_remedy_verified | a remedy passed the same test as the twin in emulation |
| TS308 | error | range_remedy_unresolved | no remedy passed, or no site explains the failure |
| TS309 | info | range_event_benign | saturated constants, overflow inside fused kernels, or events without effect |

## Precision manifest in `truestar check` (added 2026-11-24)

Each entry of `backends` (and of `results` in the full `--json` report) carries `precision`:
`dtype`, `ops` (for `linear`, `bmm` and `conv2d`: `input_bits` the kernel really used,
`dtype_bits`, `effective` such as `float32`, `tf32` or `bf16 inputs`, `subnormals` `kept` or
`flushed`, and for 16 bit dtypes `accumulator`) and `flags` (the settings meant to control it).
Measured with crafted inputs on the backend, see docs/RANGE.md. Additive, so `schema_version`
stays 1.
## Kernel check (added 2026-11-24)

`truestar kernel ref.py cand.py --format agent` emits the same envelope with `"command": "kernel"`:
`reference`, `candidate` (with `source`), `device`, `variants` (one entry per input variant: `name`,
`kind` among base, shape, family, stride, dtype, repeat; `status`, `code`, `message`, `worst_ulps`,
`worst_ratio`, `location`), `variant_counts`, `numerics` (the verdict on the numbers alone: `ok`, `overflow`
(TS210: a right calculation left its dtype's range, so an output is not the answer) or `divergent`), `first_failure`, `blamed_op` (`op`, `index`, `total`,
`message`) or `op_note`, `seconds`. `next_actions` kinds: `inspect_candidate` (file and line of the
candidate, the code and variant), `inspect_op`, `make_deterministic`, `rerun`. Method and limits:
docs/KERNEL_CHECK.md; the tolerance: docs/TOLERANCE.md. Additive, so `schema_version` stays 1.

| code | severity | slug | meaning |
|---|---|---|---|
| TS200 | error | kernel_divergence | the output is further from float64 than a correct implementation can be (derived tolerance) |
| TS201 | error | kernel_shape_failure | the candidate raises on a shape the reference accepts |
| TS202 | warning | kernel_nonfinite_mismatch | NaN or infinity in the inputs is handled differently from the float64 reference while every finite element is right; a verdict of its own, not a wrong number |
| TS203 | warning | kernel_nondeterministic | the same inputs give different bits from run to run |
| TS210 | warning | kernel_range_overflow | a right float32 calculation leaves the float32 range partway where float64 does not (the candidate in float64 matches the reference); the first op past the range is named; `numerics` is `overflow` |
| TS211 | error | kernel_exact_mismatch | on the exact integers family (every floating input rounded to an integer in [-4, 4]) the reference in the task's dtype returns float64 to the bit, and the candidate does not: a fault below the derived tolerance |
| TS204 | error | kernel_stride_dependent | wrong on non contiguous inputs while contiguous inputs are right |
| TS205 | error | kernel_unwritten_output | output elements never written (NaN from the allocator shows through) |
| TS206 | error | kernel_mutates_inputs | the candidate writes into its inputs |
| TS207 | error | autotune_config_rejected | `truestar.verified_autotune`: a config gives a wrong result and was removed |
| TS208 | error | kernel_output_dtype | an output has another dtype than the reference returns on the same inputs (no cast before the compare) |
| TS209 | error | kernel_running_statistics | train mode BatchNorm task: the output is right, the running statistics the call leaves are not |
| TS540 | info | intref_convention_matched | `truestar intref`: the device output equals the integer reference under the named convention(s) bit for bit (docs/INTREF.md) |
| TS541 | error | intref_no_convention | the device output matches no known rounding convention; closest one and its rate given |
| TS542 | warning | intref_indistinguishable | every convention gives the same output on these inputs; distinguishing inputs needed |
| TS543 | warning | intref_not_rounding | device and control differ both ways inside channels: the accumulators differ, not the rounding |
| TS544 | error | intref_invalid_case | the case file or saved results are missing or invalid (exit 2) |
| TS545 | error | intref_golden_invalid | a golden vector header failed its parse back check |

## Simulated devices, size sweeps and special values (added 2026-11-24)

`--backends sim:NAME` adds a simulated device to `truestar check` (docs/DEVICES.md). Its entry in
`backends` has the same fields as a real one, and every simulated backend carries TS520.
`truestar check model.py --sweep NAME:LO..HI --format agent` emits the envelope with `command` set
to `check --sweep`, a `sweep` object (`ladder`, `checks_run`, and per backend `verdict`, `last_ok`,
`first_bad`, `module`, `op`, `checked`) and `run_repro` next actions. `truestar probe --specials
--format agent` emits `command: "probe --specials"` and a `probe` object with one row per case,
element and backend (`float64`, `ieee`, `got`, `verdict`). Additive, so `schema_version` stays 1.

| code | severity | slug | meaning |
|---|---|---|---|
| TS520 | info | simulated_backend | the backend is a CPU simulation of a device's numerics; confirm on the device |
| TS521 | error | size_cliff | a size sweep found the first size where a backend diverges |
| TS522 | error | diverges_at_smallest_size | the backend already diverges at the smallest size of the sweep |
| TS523 | warning | special_value_departure | NaN, inf, a subnormal, minus zero or a cast departs from IEEE in the backend's own precision, or backends disagree on an implementation defined case |
| TS524 | info | special_value_precision | a special value case differs from float64 only as far as the precision explains |
| TS525 | info | simulation_approximated | ops computed exactly on a simulated backend because its accumulator is not modelled for them |
| TS1094 | info | tensor_core_unvalidated | a simulated tensor core profile (sim:h100-fp16, ...) whose generation Truestar never measured; it follows the published description only (docs/TENSOR_CORE_MODELS.md) |
| TS1095 | warning | tensor_core_format_unmodelled | a matmul format the profile's matrix unit model has no path for; accumulated exactly instead and named |
| TS1096 | info | tensor_core_op_unmodelled | ops that run on matrix units on the device (convolution, fused attention) computed exactly on a tensor core profile; named |
| TS1097 | info | tensor_core_schedule_assumed | the tensor core profile chains unit groups in K order from zero; a library may split K or change instruction shape |
| TS1104 | error | arith_profile_invalid | a checkpoint's reference arithmetic profile is malformed, of an unknown version, names an unknown unit, differs from the encoded unit or names a layer that is not a plain Linear (docs/ARITH_PROFILE.md) |
| TS1105 | error | arith_profile_unvalidated | the declared matrix unit model is published only (without the opt in), a hypothesis or contradicted by a Truestar measurement; refused |
| TS1106 | error | arith_profile_cannot_honour | the declared arithmetic cannot be emulated on this backend or path (not the CPU, traced or compiled, backward, not a torch module); refused |
| TS1107 | info | arith_profile_emulated | the named layers run with the CPU emulation of their declared matrix unit model |
| TS460 | error | quant_kernel_error | a quantized matmul kernel differs from the exact float64 product of its dequantized operands beyond its rounding bound (a kernel bug, docs/QUANT.md) |
| TS461 | error | quant_quantizer_error | a run time activation quantizer wrote codes or scales off the format's rounding rule (a kernel bug) |
| TS462 | warning | quant_format_flips | the format alone, in float64 with no kernel involved, changes decisions beyond near ties (expected format loss) |
| TS463 | info | quant_format_loss | format loss measured from float64 references only; no decision changed beyond near ties |
| TS464 | error | quant_format_unsupported | a quantized checkpoint Truestar cannot represent exactly (bits, group size, layout, scale dtype), raised by `quant.ckpt` as `QuantImportError`; never approximated |
| TS465 | warning | quant_gptq_zero_wrap | a GPTQ v1 checkpoint stores a zero point as the 4 bit wrap of 0 - 1; Truestar reads 0, a runtime adding 1 without the wrap reads 16 |
| TS466 | warning | quant_static_input_scale | an FP8 checkpoint's static input_scale is replaced by per token scaling at run time |
| TS467 | info | quant_weights_dequantized | a quantized folder loaded with `dequantize=True`: float weights equal to the checkpoint's codes times scales; activation and KV cache scales unused |

## Parallel layouts (added 2026-11-24)

`truestar parallel model.py --layout tp=2,dp=2,ga=2,sp=1 --format agent` (docs/PARALLEL.md) emits
the envelope with `command: "parallel"`, `layout` (tp, dp, pp, ga, sp, seq_dim), `plan` (module to
style), `plan_source`, `ranks` (threads, gloo or devices), `simulated` (false with `--ranks devices`),
`devices` (one line per real rank: host, device, GPU model, backend), `loss` (`reference`,
`parallel`), `compared` and `worst_error` per stage, `threshold`, `blamed_module`,
`blamed_collective`, `source` (file and line of the blamed module's class), `issues` (each with
`module`, `collective` and `error`), `injected_faults` and `timings_s`. Exit 0 when the layout
computes the single device step, 1 for a finding, 2 for a layout that cannot run (TS680).

| code | severity | slug | meaning |
|---|---|---|---|
| TS680 | error | parallel_layout_invalid | the layout or plan cannot run as given (exit 2) |
| TS681 | error | parallel_forward_divergence | a module's output under the layout differs while every earlier one matches, or a weight piece is not the plan's split |
| TS682 | error | parallel_loss_normalization | outputs match but the loss differs: per micro batch or per replica means instead of the global count |
| TS683 | error | parallel_gradient_scale | every gradient is off by one factor (dp, ga or an inverse): a scaling collective or the accumulation |
| TS684 | error | parallel_missing_gradient_sync | a replicated weight's gradients differ between ranks: its all reduce is missing |
| TS685 | error | parallel_backward_collective | a module passes a wrong input gradient back: its backward collective |
| TS686 | error | parallel_parameter_gradient | a module's parameter gradients differ with no single factor or missing sync to explain it |
| TS687 | error | parallel_update_divergence | gradients match, the weights after the optimizer step do not (clipping on a local norm) |
| TS688 | error | parallel_replica_drift | a replicated weight differs between ranks after the step |
| TS689 | error | parallel_rank_failed | a rank raised under the layout; module and line named |
| TS690 | info | parallel_simulated | ranks were simulated on this CPU; no GPU interconnect involved |
| TS820 | info | parallel_real_ranks | ranks ran as processes on real devices; every rank's host, device and backend named |
| TS821 | error | parallel_devices_unavailable | fewer devices than ranks, or the backend is missing (exit 2) |
| TS822 | error | parallel_rendezvous_failed | the ranks could not join; rank 0's address named (exit 2) |
| TS823 | error | data_parallel_step_unsupported | a data parallel or accumulated native step setting that would not compute the single device step, refused |
| TS824 | error | data_parallel_replicas_diverged | replicas hold different parameters after a native data parallel step |
| TS825 | warning | data_parallel_not_bitwise | bitwise equality asked for where the reduction order or the devices do not allow it |
| TS826 | error | sharded_state_unsupported | a sharded state setting of the native step that cannot run as asked (shard without data parallel, parameters sharded between steps, mixed gradient dtypes with a sharded sum, saving one share as a checkpoint); the message names the setting that runs |
| TS827 | error | pipeline_step_unsupported | a pipeline parallel step that cannot be built as given (stage count is not the rank count, loss parameters not one entry per stage, a stage with the wrong inputs or drawing random numbers) |
| TS828 | error | process_group_env_invalid | the environment does not describe a rank of a job (master address and port, rank, world size missing or out of range); every problem listed before any socket opens |

## Training spike replay (added 2026-11-24)

`truestar replay RUN --step N --format agent` (docs/SPIKES.md) emits the envelope with
`command: "replay"`, `run_dir`, `step`, `checkpoint`, `dtype`, `verdict` (numerics, data,
optimizer, none, not_reproduced), `baseline_loss`, `losses` (`logged`, `replayed`, `float64`, one
per step from the checkpoint to N), `batch_on_checkpoint_float64`, `first_module`,
`module_errors`, `step_errors` (each step's loss against the same weights in float64),
`first_gap_step`, `rows` (row, loss, share, for data) and `seconds`. Exit 0 for no spike, 1 for a
verdict or a replay that does not reproduce the log, 2 when the run cannot replay the step. The
watch writes TS691 into `watch.jsonl` on a shadowed step that is far from float64.

| code | severity | slug | meaning |
|---|---|---|---|
| TS691 | warning | spike_shadow_gap | a shadowed step's low precision loss or gradient is far from the same step in float64 |
| TS692 | error | spike_numerics | the replayed spike vanishes in float64: rounding or overflow; first module named |
| TS693 | error | spike_data | the spike survives float64 and the batch is high on the checkpoint weights; rows named |
| TS694 | error | spike_optimizer | the spike survives float64, the batch is normal on the checkpoint weights: the updates caused it |
| TS695 | error | spike_not_reproduced | the replay does not reproduce the logged losses; no verdict |
| TS696 | info | spike_none | no spike at the replayed step |
| TS697 | error | replay_invalid | the run directory cannot replay the step (exit 2) |
## Deployed artifact conformance (added 2026-11-24)

`truestar conform model.py ARTIFACT --format agent` emits the envelope with `"command": "conform"`:
`artifact` (`path`, `format`, `sha256`, `bytes`, `nodes`), `samples`, `modules_mapped`, `golden`
(the bundle path or null), `runtimes` (one entry per runtime: `runtime`, `status` among ok,
suspect, divergent, unavailable, failed; `codes`, `issues`, `outputs` (per output `status`,
`rel_err`, `max_abs`, `threshold`, `beyond_bound`, `total`), `decisions`, `flips`, `tie_flips`,
`precision` (`declared`, `observed`), `verdicts` (`conversion`: the file in float64 against the
model in float64, `runtime`: the runtime against the file, `conversion_bar`, `conversion_ok`),
`residency` (`requested`, `known`, `method`, `nodes`, `resident`, `instrumented`, `off_target`:
`node`, `op`, `module`, `where`), `observer` (per instrumented run: `run`, `noise`, `effect`,
`trusted`, `decisions_changed`), `blamed` (`module`, `own_error`, `threshold`, `cause`
conversion or runtime, `conversion_error`, `ops`, `nodes`, `user_source`, `path`),
`units_checked`, `fingerprint`, `seconds`). `next_actions` kinds: `fix_conversion`,
`report_runtime`, `inspect_fallback`, `force_precision`, `replay_after_upgrade` (with `command`).
`truestar conform replay BUNDLE ARTIFACT --format agent` has `"mode": "replay"` and per runtime
`verdict` (identical, changed, regressed, unavailable, failed), `conformant`, `max_change`,
`rel_change`, `decisions_moved`, `fingerprint_changes` (`key`, `recorded`, `current`, `kind`),
`first_changed_module`, `modules`. Method: docs/CONFORM.md. Additive, so `schema_version` stays 1.

| code | severity | slug | meaning |
|---|---|---|---|
| TS620 | error | conform_artifact_unsupported | the artifact cannot be read or its format cannot run here (Core ML off macOS), reason given (exit 2) |
| TS621 | error | conform_runtime_unavailable | a runtime cannot run here; nothing else runs in its place |
| TS622 | error | conform_divergent | the artifact's output in this runtime diverges from the model in float64 |
| TS623 | warning | conform_suspect | the output error is above its calibrated limit, below the divergent cutoff |
| TS624 | error | conform_decision_flips | per row decisions differ from the float64 model beyond near ties |
| TS625 | error | conform_conversion_fault | the file itself, in float64, computes something else than the model (module named when localized) |
| TS626 | error | conform_runtime_fault | the file is right in float64 at the blamed module and the runtime computes it wrongly |
| TS627 | warning | conform_lower_precision | the error is what a correct float16 (or TF32) implementation shows |
| TS628 | warning | conform_off_target_nodes | nodes ran off the requested device or delegate; each one named with its module |
| TS629 | warning | conform_residency_unknown | the runtime does not say where nodes ran |
| TS630 | warning | conform_observer_effect | an instrumented run changed the outputs beyond run to run noise; its per node data is untrusted |
| TS631 | warning | conform_not_localized | wrong output but no single mapped module at fault, or no module names in the format |
| TS632 | error | conform_golden_invalid | a golden bundle is missing, damaged or of an unknown version |
| TS633 | error | conform_baseline_regressed | rerun: outputs moved and are now beyond tolerance; fingerprint changes and first changed module named |
| TS634 | warning | conform_baseline_changed | rerun: outputs moved but still conform |
| TS635 | error | conform_artifact_mismatch | the artifact is not the one the bundle was written for |
| TS636 | error | conform_runtime_failed | the runtime could not load or run the artifact |
| TS637 | error | conform_inputs_mismatch | the model's inputs do not fit the artifact's signature |
| TS638 | info | conform_meaning_unavailable | the file's float64 meaning could not be evaluated, so conversion and runtime faults are not told apart |
| TS639 | info | conform_baseline_identical | rerun: outputs bit for bit identical to the recording; fingerprint changes listed |
| TS760 | error | fit_bad_loss | the loss cannot make a training step: not native, no such parameter tree, or the first result is not a float scalar |
| TS761 | error | fit_state_mismatch | model state declared but the loss does not return (loss, new state) shaped like it, or no initial state |
| TS762 | error | fit_bad_config | an optimizer, clipping, precision or executor setting is invalid |
| TS763 | error | fit_nonfinite_step | NaN or Inf in the loss or a gradient; the step was not applied; the first non finite op is named |
| TS764 | error | fit_checkpoint_other_program | the checkpoint was written by another step program; its configuration is shown |
| TS765 | error | fit_checkpoint_mismatch | not a training checkpoint, or tensors missing, extra, misshapen or mistyped (all listed) |
| TS766 | error | fit_mixed_precision_unsupported | mixed precision could not be applied to the loss program (loops and branches) |
| TS780 | error | train_graph_capture_refused | a compiled training step cannot be replayed from one CUDA graph (a carried value is not written over its own buffer, or the first replay differs bit for bit from a plain call); state restored, nothing replayed (docs/history/TRAINING_LOG.md, Compiled) |
| TS781 | error | train_graph_input_mismatch | a batch given to a captured training step differs in shape, dtype or device from the captured one; not replayed |
| TS782 | warning | ill_conditioned_output_accepted | `accept_ill_conditioned=True`: a float32 output over its end to end bar was accepted because an independent float32 evaluation is as far off float64 (within 4x); each output named with its numbers (docs/COMPILER.md) |
| TS783 | warning | near_tie_decisions_replayed | a verified float32 call took decisions (comparisons, argmax, max pool winners) the other way than float64 on operands within float32 noise; judged against the float64 reference taking those decisions, each named in `cp.near_ties` (docs/COMPILER.md) |
| TS784 | warning | output_within_derived_bound_accepted | a compiled output over its end to end float64 bar was accepted because it is within the bound derived from the program (a correct execution in this precision is as far off); each output named with its numbers, listed in `cp.derived_accepts` (docs/TOLERANCE.md) |
| TS860 | error | import_setting_unsupported | an ATen op the importer lowers was called with a setting its lowering cannot express exactly; the op, setting and user line are named (docs/IR.md) |
| TS861 | error | import_size_not_fixed | a lowering needs a fixed size that is symbolic (a recurrent layer's sequence length, an interpolated, padded or shuffled dim, a 3D depth) |
| TS2162 | error | import_op_unsupported | the import met ATen ops it has no lowering for (torch.export path, or the traced import after torch.export failed); nothing is imported, the message lists every op with its node |
| TS2163 | error | compile_fallback_refused | compiled with allow_fallback=False, the program has steps that would run on the float64 reference path; each op, node and reason is named, `err.ops` lists the ops, nothing compiled |
| TS2165 | error | export_refused | the model cannot be exported as a .tstar artifact (fails to import, draws random numbers, carries state, no tensor inputs, a dynamic dim that did not stay symbolic, something the format cannot store); nothing written |
| TS2167 | error | artifact_call_mismatch | a loaded .tstar artifact was called with inputs that do not match its signature (number, keywords, structure, dtype, shape) |
| TS2168 | error | artifact_refused | a .tstar artifact is refused on load or on this device (not a valid artifact, no device probe, a probe that disagrees, an uncompiled executor without tolerance) |
| TS2169 | error | import_mutation_unsupported | the imported model changes a tensor in place in a way value semantics cannot express (an input, a weight, a view of one, a stale view, shared storage read later) |
| TS2170 | error | import_symbolic_size_unsupported | a size is symbolic arithmetic the importer cannot write exactly (float arithmetic on a symbolic dim, a size that depends on data, a tensor used as a size) |
| TS2171 | error | import_operand_unsupported | an ATen op has an operand or argument its lowering does not take; the graph node is named |
| TS2172 | error | ir_shape_mismatch | an op's operands do not fit its shape rule (shape, dtype or attribute), found before anything runs; `ShapeError` names the op, the reason and every operand type |
| TS2173 | error | native_function_refused | a @truestar.native function cannot be translated; the error's `code` field keeps the slug of the kind, `ts_code` and `to_dict()["ts_code"]` carry TS2173 |
| TS2174 | error | capture_arguments_invalid | truestar.runtime.graphs capture got options it cannot take, or a call that does not fit what was captured |
| TS2175 | error | capture_refused | a function could not be recorded into a CUDA graph (a host sync, a write to an input, a recording that does not fit); nothing ran in its place |
| TS2176 | error | dlpack_exchange_refused | a DLPack exchange through truestar.interop.dlpack would be wrong, unsafe or a hidden copy; `code` keeps the slug, `ts_code` carries TS2176 |
| TS2177 | error | safetensors_refused | a safetensors file or a load into a model is refused; every problem is listed, `code` keeps the slug, `ts_code` carries TS2177 |
| TS2178 | error | compiled_program_mismatch | a compiled program disagrees with the float64 reference interpreter; `ProgramMismatchError` names the program, region, op and value, nothing returned |
| TS2179 | error | compiled_step_unavailable | a compiled program cannot run a step: an op with neither a kernel nor a reference implementation, or a loop past max_iterations or one that cannot terminate in its dtype |
| TS862 | error | count_sized_op_in_graph_capture | a program chain split at nonzero, masked_select or argwhere reads the count on the host between programs, which a CUDA graph capture cannot hold |
| TS940 | error | moe_routing_unsupported | the model has a mixture of experts layer Truestar does not lower; the message names the class, path and why (transposed or biased experts, clamped gate, per expert modules, expert capacity dropping). Mixtral, Qwen3 MoE, OLMoE and DeepSeek V3 style routed top k experts are lowered (`truestar.moe`, docs/MOE.md); refused by name before any op is imported |
| TS941 | error | linear_attention_unsupported | the model has a chunked linear attention or delta rule layer Truestar does not lower (the older KimiDeltaAttention class, lightning attention, mLSTM, a Gated DeltaNet without the transformers 5 module function); refused by name with the reason. Qwen3.5's Gated DeltaNet is lowered (TS1150) |
| TS942 | error | chunked_ssm_unsupported | the model has a chunked selective state space layer Truestar does not lower (Mamba 2 SSD on a transformers without `mamba2_chunk_scan`); refused by name with the reason. Mamba 2, Falcon H1, Bamba and Zamba 2 are lowered on transformers 5 |
| TS943 | error | moe_experts_forward_unknown | an experts module runs a forward the MoE lowering does not read (a subclass with its own forward over its parent's, or a forward patched on the class or the instance); lowering it would drop those steps, so nothing is imported and the message names the class (docs/MOE.md) |
| TS944 | error | moe_lowering_float64_mismatch | the static form the MoE lowering would import for an experts module does not match the module's own forward in float64 on a small generated case (or the check could not run); nothing is imported and the message names the class and the error against the bound (docs/MOE.md) |
| TS1180 | error | moe_expert_index_invalid | the grouped experts got an expert index outside 0..E-1 (docs/MOE.md) |
| TS1181 | error | moe_experts_mismatch | grouped experts differ from float64 beyond the kernel tolerance (first call per signature) |
| TS1182 | warning | moe_router_near_tie | a token's k-th and (k+1)-th router scores are within the float64 derived rounding bound; layer, token, experts, gap, bound named (`truestar.moe.ties.router_ties`) |
| TS1183 | error | moe_router_flip | the working run picked another expert set at a token that is not a near tie |
| TS1184 | info | moe_router_unmeasured | a covered layer's router rule is not one the report bounds; listed, not skipped |
| TS1200 | error | mla_variant_unsupported | an MLA model has a feature the latent cache lowering was not written for (attention code that differs from DeepseekV3Attention, a kv_b_proj bias, fewer KV heads than query heads, a sequence length dependent RoPE, an activation other than SiLU, an unknown mode); the layer and reason are named and nothing is built (`MLAUnsupported`) |
| TS1201 | error | mla_absorption_mismatch | the absorbed MLA decode does not compute the expanded decode in float64 within 1e-9 relative; the first step and layer are named and nothing is compiled (`MLAAbsorptionError`) |
| TS1202 | error | sparse_attention_selection_refused | the model keeps a top k of keys per query with an indexer (DeepSeek Sparse Attention in V3.2 and V4 and nine relatives); refused by class name before export, ahead of MoE |
| TS1203 | error | uninitialized_int_buffer | an integer or bool `torch.empty` buffer is not imported (unwritten float entries are NaN in the IR; no integer value can mark them) |
| TS1260 | error | detection_postprocess_unsupported | the eval forward of a torchvision detector (Faster, Mask and Keypoint R-CNN, RetinaNet, FCOS, SSD) selects boxes by value; refused by class and module before torch.export, naming the parts that import (backbone with FPN and the RPN or detection head, the second stage on pooled RoI features; docs/MODEL_COVERAGE.md) |
| TS1310 | error | llamacpp_unavailable | no usable llama.cpp build or driver; the reason is named (`truestar conform llamacpp`, docs/CONFORM_LLAMACPP.md) |
| TS1311 | error | llamacpp_logits_divergent | engine logits beyond the derived tolerance of the file's float64 replay |
| TS1312 | error | llamacpp_greedy_divergent | greedy token differs where the top two are not a near tie |
| TS1313 | info | llamacpp_greedy_near_tie | greedy differs only at a near tie (ambiguous) |
| TS1314 | info | llamacpp_quantization_loss | quantization alone, in float64 |
| TS1315 | warning | llamacpp_quantization_flips | quantization alone changes decisions |
| TS1316 | error | llamacpp_conversion_fault | the GGUF does not hold the source model |
| TS1317 | warning | llamacpp_settings_change_tokens | greedy tokens change with engine settings |
| TS1318 | info | llamacpp_settings_change_bits | logits bits change with settings, tokens do not |
| TS1319 | error | llamacpp_model_unsupported | architecture or tensor type not covered, malformed file, or llama.cpp's converter or quantizer failed |
| TS1320 | error | serving_engine_unavailable | the engine is not installed here or there is no CUDA GPU (exit 2) (`truestar conform vllm`, `truestar conform sglang`, docs/CONFORM_SERVING.md) |
| TS1321 | error | serving_engine_refused | named but not supported in this release (TensorRT-LLM) (exit 2) |
| TS1322 | error | serving_run_failed | a setting failed in the engine, or DIR cannot be judged |
| TS1323 | error | serving_logprob_divergent | log probabilities off float64 beyond the derived tolerance |
| TS1324 | error | serving_decision_divergent | a top 1 or greedy token differs from float64 beyond a near tie |
| TS1325 | info | serving_near_tie | differs from float64 only at near ties |
| TS1326 | warning | serving_repeat_differs | the same request twice gave different results |
| TS1327 | warning | serving_batch_differs | batch 1 vs batch 8 differ |
| TS1328 | warning | serving_prefix_cache_differs | prefix caching changes the results |
| TS1329 | warning | serving_chunked_prefill_differs | chunked prefill changes the results |
| TS1150 | error | linattn_lowering_call_unsupported | a lowered Mamba 2 SSD or Gated DeltaNet layer (`truestar.ir.hf_linattn`) was called in a form the lowering does not cover; generation with a cache (an initial or final recurrent state) is lowered now (docs/LINEAR_ATTENTION.md section 13) |
| TS640 | error | engine_op_divergent | `truestar port ref.py gguf:m.gguf`: an engine graph node differs from the float64 replay of its step on the engine's own inputs, with the GGUF's weights, settings and allowed rounding (an engine bug, docs/PORT_ENGINES.md) |
| TS641 | error | engine_setting_mismatch | a setting (rope theta, rope scaling, norm eps, head counts, dims) in the GGUF, or as the engine used it, differs from the reference |
| TS642 | error | engine_weight_layout | a GGUF tensor holds a reference weight transposed, without the rotary row permutation its architecture needs, or with other values |
| TS643 | error | engine_weight_missing | a reference weight has no GGUF tensor, or a GGUF tensor matches no reference weight |
| TS644 | info | engine_quant_loss | quantization loss from float64 replays only; no decision changed beyond near ties |
| TS645 | warning | engine_quant_flips | the quantized weights alone (float64 replay, no engine) change top 1 decisions beyond near ties (expected format loss) |
| TS646 | error | engine_tokenizer_mismatch | the engine tokenizes the reference prompt into other ids (BOS added or missing, other pieces) |
| TS647 | error | engine_unavailable | the engine library, device or model load is not available; nothing runs elsewhere |
| TS648 | error | engine_tap_unreadable | an engine intermediate tensor needed for the replay is missing or unreadable; no verdict is guessed |
| TS649 | warning | engine_observer_effect | tapped and untapped engine logits differ, so per node data may not describe the untouched engine |
| TS650 | error | engine_reference_not_replayable | the float64 architecture replay does not reproduce the reference, or the architecture is not replayed |
| TS651 | error | engine_type_unsupported | a GGUF tensor type Truestar does not decode exactly, or a quantization type the engine lacks |
| TS652 | error | framework_unavailable | `truestar port ref.py jax:cand.py` / `keras:cand.py`: the framework or backend is missing or failed to start |
| TS653 | error | framework_port_divergent | a candidate layer in another framework, run alone on the reference layer's inputs, computes differently |
| TS654 | warning | framework_port_suspect | a candidate layer differs by more than its threshold but less than the divergent cutoff |
| TS655 | error | framework_weights_unmatched | reference weights without a counterpart in the candidate framework, or candidate weights matching nothing |
| TS656 | error | framework_backend_divergent | the same multi backend model diverges on one backend while another matches the reference |
| TS657 | error | engine_output_divergent_unattributed | the engine's final output differs beyond the explained loss but no step, setting or weight is to blame |
| TS658 | info | framework_lower_precision | candidate modules compute below float64 (Keras forces 64 bit results to 32 bit on its jax and torch backends); float32 noise thresholds apply |
| TS700 | error | kernel_config_resources | a GPU launch config needs more local memory (spilled registers) than this GPU allows; refused before launch as `truestar.kernel.triton_backend.ConfigResourceError`, skipped by the tuner (docs/KERNEL_IR.md, 6a) |
| TS840 | error | metal_unavailable | Metal kernels were requested where they cannot run (not macOS, no MPS device, or a torch without `torch.mps.compile_shader`); no fallback (docs/METAL.md) |
| TS841 | error | metal_float64_unsupported | a kernel or model needs float64, which Metal does not have; refused before any launch |
| TS842 | error | metal_checks_unsupported | compiled in checks (sentinels) were requested for a Metal kernel; not generated for Metal yet |
| TS843 | error | metal_compile_failed | the Metal compiler rejected Truestar's generated source (a Truestar bug); names the kernel and the source file |
| TS844 | info | metal_simdgroup_unavailable | SIMD group matrices are not usable on this device; contraction kernels use threadgroup tiles with plain multiply adds |
| TS845 | error | metal_size_limit | a Metal launch needs a size, stride or thread count beyond 32 bits |
| TS880 | error | rocm_target_unknown | an AMD target the table does not know was named (`truestar.kernel.rocm.UnknownTarget`); on that GPU the target is read from the device (docs/ROCM.md) |
| TS881 | error | rocm_compile_failed | Triton's AMD backend could not compile a kernel for an AMD target (`RocmCompileError`, names kernel, loop shape, function, config, target) |
| TS882 | error | rocm_lds_over_limit | a compiled launch config needs more LDS than one workgroup has on the AMD target (`LdsError`), refused before any launch |
| TS883 | error | rocm_unavailable | ROCm was asked for (`K.compile(..., "rocm")`, `CompiledExecutor("rocm")`) but torch is not a ROCm build or sees no AMD GPU (`RocmUnavailable`); nothing falls back |
| TS884 | info | rocm_tf32_unavailable | TF32 was allowed on an AMD target without a TF32 dot (every RDNA3 arch); float32 dots run strict (warning `RocmNote`) |
| TS885 | info | rocm_compiled_not_run | an ahead of time AMD build (`rocm.build`) compiled and was not run; its results are unverified until it runs on the GPU |
| TS886 | info | rocm_default_relieved | the default launch config spilled registers on the AMD GPU; the first spill free config of the relief ladder is used and verified like any other |
| TS887 | error | nv_aot_compile_failed | a kernel did not compile or assemble for an NVIDIA target built ahead of time (`truestar.kernel.nvaot.NvCompileError`), or its PTX names another chip (docs/DAY_ONE.md) |
| TS888 | error | nv_aot_smem_over_limit | an ahead of time NVIDIA launch needs more shared memory than one block may use on that target (`NvSmemError`) |
| TS889 | info | nv_aot_compiled_not_run | an ahead of time NVIDIA build (`nvaot.build`, `nvaot.lumen_build`) compiled and was not run; its results are unverified until it runs on that GPU |
| TS890 | info | nv_default_relieved | the default launch config needed local memory (spilled registers) on the NVIDIA GPU; the first config of the relief ladder that needs none is used and verified like any other |
| TS1060 | error | linattn_kernel_mismatch | a chunked linear attention or SSM kernel (`truestar.linattn`) disagrees with the float64 sequential recurrence on its first call check (`LinAttnMismatchError`, docs/LINEAR_ATTENTION.md) |
| TS1061 | error | linattn_call_refused | `linear_attention` refused a call: shapes, rule, beta, device, dtype or launch config it does not run (`LinAttnError`) |
| TS1062 | warning | linattn_chain_error_growth | `chain_error`: the last quarter of chunks is more than 4x further from float64 than the first quarter |
| TS1063 | error | linattn_deterministic_chunk | deterministic mode pins the chunk size; another chunk was asked for |
## `truestar compile --precision auto` documents (added 2026-11-24)

`truestar compile model.py --precision auto --max-flips N --format agent` emits the envelope with
`"command": "compile"`. `status` is `ok` (exit 0), `budget_not_met` or `kernel_rejected` (exit 1);
usage errors are exit 2 with TS020, TS021 or TS669 (no CUDA GPU). The `plan` object (also written
by `--plan plan.json`, the file `truestar.precplan.apply` reads) has: `plan` (unit name to
precision), `counts`, `max_flips`, `allowed_flips_calibration`, `allowed_flips_held_out`, `met`,
`tightened_rounds`, `result` and `baselines` (each: name, calibration and held_out with flips,
decisions, rel_err, nonfinite_rows; latency_us, latency_range_us, eager_us, predicted_us),
`units` (name, module_type, kind, group, order, calls, chosen, why, and per candidate precision:
status, reason, time_us, err, flips, kernel, format_loss), `groups` (tie groups), `search` (every
verification step), `verification_runs`, `seconds`, `fingerprint`. `next_actions` kinds:
`apply_plan`, `raise_budget`, `report_kernel_bug`. Method: docs/PRECISION.md. Additive, so
`schema_version` stays 1.

| code | severity | slug | meaning |
|---|---|---|---|
| TS660 | info | precplan_verified | the plan keeps flips against float64 within budget on the calibration and the held out inputs |
| TS661 | warning | precision_plan_tightened | a plan within budget on calibration failed the held out inputs; the budget was tightened until both held |
| TS662 | error | precision_budget_unreachable | no plan keeps the budget, not even float32 everywhere; the plan is float32 everywhere |
| TS663 | info | precision_range_excluded | truestar range keeps the named units out of a 16 bit dtype (overflow, near overflow or lost digits) |
| TS664 | error | precision_kernel_rejected | a quantized kernel failed its exact check on a layer's own inputs; removed as a kernel bug, never counted as format loss |
| TS665 | info | precision_candidate_unavailable | a precision cannot run for a layer here (shape or kernel limits); nothing is substituted |
| TS666 | error | precision_plan_mismatch | a saved plan was applied to a model with other units or weights |
| TS667 | info | precision_units_tied | code between units mixes dtypes in an op that does not promote, so they share one activation dtype |
| TS668 | warning | precision_range_unavailable | the range check could not run on this model; range safety rests on measurement and verification |
| TS669 | error | precision_needs_cuda | the planner times real kernels and needs a CUDA GPU |
| TS670 | warning | precision_baseline_faster | a uniform precision baseline keeps the budget and measured faster than the plan |
| TS740 | error | fingerprint_data_mismatch | `truestar fingerprint`: a saved weights or inputs file does not match its manifest (exit 2, docs/CROSS_CHIP.md) |
| TS741 | error | fingerprint_not_run_to_run | deterministic mode gave different bits on two calls on this GPU (exit 1) |
| TS742 | warning | fingerprint_arm_failed | an arm or row raised (for example a dtype this GPU lacks); recorded, no hash |
| TS743 | error | fingerprint_claim_differs | `fingerprint compare`: a claimed row (deterministic float32, TF32 off, or the portable arm) differs between two files of the same Truestar version and commit (exit 1) |
| TS744 | error | fingerprint_inputs_differ | the two files started from different weights or inputs; not comparable |
| TS745 | info | fingerprint_settings_differ | the two files ran with different settings, each named |
| TS746 | info | fingerprint_unclaimed_differs | rows without a claim differ (eager, torch.compile, compiled default, deterministic half precision or TF32, files of different Truestar code; exit 0) |
| TS747 | info | fingerprint_env_differs | different GPU, driver or software versions, each named |
| TS748 | info | fingerprint_row_missing | some rows are in one file only |
| TS749 | error | fingerprint_bad_file | a file given to compare is not a fingerprint (exit 2) |
| TS750 | warning | fingerprint_data_not_golden | a case's weights or inputs built here differ from the pinned hashes; not comparable |
| TS701 | error | kv_quant_unsupported | a quantized KV cache format, layout or shape the decode kernel cannot run, raised as `truestar.kvquant.KVQuantError` (docs/KV_QUANT.md); nothing falls back |
| TS702 | warning | prefix_cache_divergent | a cached prefix run gives other bits than one full prefill; first token and layer named (`truestar prefixcheck`, docs/PREFIX_CHECK.md) |
| TS703 | error | prefix_cache_wrong | against a float64 reference the cached prefix run is less accurate than the full prefill beyond the tolerance |
| TS704 | info | prefix_cache_bitwise | the cached prefix run gives the full prefill's bits |
| TS960 | error | kernel_errors_lean | a compiled Truestar kernel's errors are within the size tolerance but lean one way; raised as `truestar.kernel.KernelBiasError` (docs/BIAS.md); `TRUESTAR_VERIFY_BIAS=warn` reports without refusing |
| TS961 | warning | module_errors_lean | `truestar check`: a module's own errors on a backend lean one way beyond unbiased round to nearest, within the size threshold (docs/BIAS.md) |
| TS962 | info | order_recovered | `truestar orderprobe`: the summation order of a reduction was recovered and replayed bit for bit (docs/ORDERPROBE.md) |
| TS963 | warning | order_not_repeatable | `truestar orderprobe`: the same probe input gave different results across runs (atomics or a run dependent split) |
| TS964 | warning | order_unresolved | `truestar orderprobe`: no recovered order explains the backend's result |
| TS965 | info | orders_differ | `truestar orderprobe`: two backends sum the same reduction in different orders |
| TS966 | warning | tf32_inputs_lean | a kernel compiled with `allow_tf32` leans toward zero because the TF32 tensor cores truncate float32 operands; a `KernelBiasWarning`, not refused (docs/BIAS.md) |
| TS1100 | info | tp_tree_bitwise | parallel tree: the tp step through the canonical reduction tree is bitwise equal to the one device step (docs/PARALLEL.md) |
| TS1101 | error | tp_tree_differs | parallel tree: a value of the tp step differs bitwise from the one device step; the first ones are named |
| TS1102 | error | tp_tree_unsplittable | parallel tree: tp is not a power of two dividing a split axis' group count; nothing was approximated |
| TS1103 | info | tp_plain_differs | parallel tree: for contrast, the plain tp step (F.linear, rank order sums) differs from its one device step |
| TS1110 | info | recompute_mincut_plan | compiler: a value recomputed by the min cut plan, in `recompute_report` with its work (docs/MEMORY.md) |
| TS1111 | info | recompute_offload_plan | compiler: a value offloaded to pinned host memory and reloaded at positions fixed at compile time |
| TS1112 | error | offload_reload_mismatch | compiler: a reloaded value is not bitwise equal to the offloaded one; raised as `RecomputeMismatchError` (stage offload), result not returned |
| TS1113 | error | offload_unavailable | compiler: host offload asked for a program not compiled for CUDA |
| TS1210 | error | data_parallel_unequal_replica_batches | the replicas of a data parallel step hold batches with different row counts; the mean over replicas would not be the batch mean, refused on every replica with the counts and the rows to pad or drop (docs/TRAINING.md) |
| TS1211 | error | reduce_scatter_uneven | a reduce scatter's dim does not split into equal pieces over its group; refused on every backend (docs/PARALLEL.md) |
| TS1000 | error | fp8_variant_mismatch | an FP8 artifact's variant (OCP or FNUZ) is not the target GPU's native FP8: the same bits decode to other values there (docs/QUANT.md) |
| TS1001 | warning | fp8_variant_ambiguous_name | an FP8 dtype name does not say OCP or FNUZ |
| TS1002 | info | fp8_variant_inferred | an unnamed FP8 tensor's variant was inferred from codes only one variant allows |
| TS1003 | error | fp8_variant_bits_conflict | an FP8 tensor named one variant holds codes only the other variant uses as values |
| TS1004 | warning | fp8_variant_undetermined | neither name nor codes decide OCP or FNUZ |
| TS1005 | info | fp8_target_unknown | the target GPU's native FP8 variant is not known; no comparison made |
| TS1006 | error | sround_bits_differ | a stochastic rounding kernel's codes differ from the keyed reference |
| TS1007 | error | sround_biased | keyed stochastic rounding failed the statistical test (mean error or variance not that of unbiased rounding) |
| TS1008 | error | mx_scale_differs | an MX quantizer's shared block scales differ from the declared scale rule |
| TS1009 | error | mx_element_differs | an MX quantizer's element codes are not round to nearest even of the input over its block scale |
| TS1080 | error | order_free_sum_refused | an order free sum on terms it cannot take (not float32, or more than 2**24 - 1 per row), raised as `truestar.kernel.ordersum.OrderFreeSumError` (docs/ORDER_FREE_SUM.md) |
| TS1081 | error | order_free_sum_backend_unsupported | a kernel with an order free sum compiled for a backend that does not generate them; no current backend raises it (Metal generates them since 2026-11-25) |
| TS1088 | error | order_free_all_reduce_refused | an order free gradient all reduce on values it cannot take (not float32, or more than 2**24 - 1 contributions over all ranks), raised on every rank as `truestar.parallel.gridsum.OrderFreeReduceError` (docs/PARALLEL.md) |
| TS1084 | error | byte_transport_not_transparent | a bytes only order free all reduce refused because a byte changed on an identity path it uses (view, device to host, host to device, all gather, broadcast) in the transparency test or the run's echo check, raised on every rank as `truestar.parallel.bytesreduce.TransportNotTransparent` (docs/PARALLEL.md) |
| TS1087 | error | byte_transport_unverified | a bytes only order free all reduce without a passing transparency record of this process for the communicator, group, device and path, `truestar.parallel.bytesreduce.TransportUnverified` (docs/PARALLEL.md) |
| TS2150 | error | scatter_owner_refused | `truestar.compiler.scatter_owner` called on a layout, device or dtype it does not take (it runs a 2D CPU dim 0 scatter_add whose index repeats one id per row), raised as `ScatterOwnerError` (docs/SCATTER.md) |
| TS2151 | error | scatter_order_unknown | `TRUESTAR_SCATTER_ORDER` or an `order` argument names no order of the row scatter (position, order_free), raised as `ScatterOrderError` (docs/SCATTER.md) |
| TS1085 | error | sliced_f64_mismatch | the sliced float64 matmul (verification only) disagreed with a CPU float64 matmul beyond both proven bounds, raised as `truestar.kernel.f64emu.SlicedF64Mismatch` (docs/SLICED_F64.md) |
| TS1086 | error | sliced_f64_unavailable | the sliced float64 matmul cannot run (no CUDA, non finite operands), `SlicedF64Error`; verification keeps the native float64 reference |
| TS1082 | error | binned_sum_refused | a binned order free sum on terms it cannot take (not float32, more than 2**31 - 1 per row or per merged state), a malformed state, or an order_free option other than False, True or "binned", raised as `truestar.kernel.ordersum.BinnedSumError` (docs/ORDER_FREE_SUM.md) |
| TS1083 | error | binned_sum_backend_unsupported | a kernel with a binned order free sum compiled for Metal, raised as `truestar.kernel.metal_backend.MetalUnsupported`; no fallback (docs/ORDER_FREE_SUM.md) |
| TS1098 | warning | local_bound_look_closer | two stacks differ on an operator above the probable but within the worst case rounding bound (`truestar.opbounds.compare`, docs/TOLERANCE.md) |
| TS1099 | error | local_bound_not_rounding | two stacks differ on an operator, same inputs, above twice the worst case rounding bound: not rounding (`truestar.opbounds.compare`) |
| TS1089 | error | round_once_backend_unsupported | `K.compile(..., math="round_once")` on a backend that does not generate it (Triton, numba and Metal do); refused, raised as `truestar.kernel.roundonce.RoundOnceError` (docs/ROUND_ONCE.md) |
| TS1090 | error | math_mode_unknown | the `math` compile option is not `default` or `round_once` |
| TS1091 | error | round_once_dtype_unsupported | a round once function or kernel input or output is not float32, float16 or bfloat16 |
| TS1092 | error | round_once_op_unsupported | a round once kernel uses an op without a round once form (cos, sin), or a function name round once does not cover (it covers exp, log, tanh, erf, rsqrt, sigmoid, expm1) |
| TS1093 | error | round_once_shape_unsupported | a loop shape computes a function itself that has no round once form (attention's exp has one) |
| TS2041 | error | half_table_unsupported | `half_tables` (16 bit input tables, docs/ROUND_ONCE.md) asked for without `math="round_once"`, on a backend other than cpu and cuda/rocm, with an unknown mode, or a table of a function or format not covered, raised as `truestar.kernel.halftable.HalfTableError` |
| TS1020 | error | rotation_equivalence_failed | a rotated model (`truestar.rotate.fold`) does not compute the original in float64 within the stated bound; the first differing point and the folding steps before it are named, raised as `RotationProofError` (docs/ROTATION.md); nothing is quantized |
| TS1021 | error | rotation_not_orthogonal | a rotation matrix given to the rotation pass is not orthogonal to float64 accuracy (`NotOrthogonalError`) |
| TS1022 | error | rotation_unsupported | no Hadamard construction for the size, an unknown model layout or step (`truestar.rotate.hadamard.RotationError`); nothing falls back to a random rotation |
| TS1023 | error | walsh_kernel_mismatch | the fast Walsh transform kernel of online rotations disagrees with the float64 transform on its first call (`WalshKernelError`) |
| TS1024 | error | rotation_hurts_format | a rotated model was given to a block or float format (int4 grouped, nvfp4, mxfp4, mxfp8, fp8), which rotations made 1.9x to 5.9x worse, or weight only integers (1.6x to 2.4x worse; measured, docs/ROTATION.md); only W4A4 and W8A8 per token integer formats take a rotated model (`RotationRefusedError`) |

Training numerics (docs/TRAIN_NUMERICS.md):

| code | severity | slug | meaning |
|---|---|---|---|
| TS1040 | error | muon_orthogonality_exceeded | a Muon update is off the float64 result of its own Newton Schulz iteration by more than its dtype's rounding, raised as `truestar.optim.MuonOrthogonalityError` |
| TS1041 | info | muon_orthogonality | a Muon update's intended distance from orthogonal and its rounding, measured against float64 |
| TS1042 | error | lowp_gemm_kernel_error | a low precision training GEMM is off the float64 product of its dequantized operands beyond float32 accumulation, raised as `truestar.lpgemm.LowPrecisionKernelError` in strict mode |
| TS1043 | warning | lowp_weight_inconsistent | the input gradient multiplies by other weight values than the forward (per channel or 1D block scales) |
| TS1044 | warning | lowp_gradient_over_budget | a layer's weight gradient error against float64 exceeds the plan's budget, so it stays in higher precision; reserved, not emitted yet |
| TS1045 | info | lowp_format_unavailable | a low precision training format has no quantizer or kernel here (MXFP8 on main); nothing is substituted; reserved, not emitted yet |
| TS1047 | error | invariant_prob_rows | softmax rows do not sum to one within the dtype derived tolerance |
| TS1048 | error | invariant_softmax_grad_rows | softmax gradient rows do not sum to zero (stale or requantized delta, or a wrong kernel), raised as `truestar.invariants.InvariantError` |
| TS1049 | error | invariant_normalized_rows | x / sum(x) rows (router gates) do not sum to one |
| TS1051 | info | logit_bound_safe | proven from the weights: no valid input makes an attention logit leave the target format |
| TS1052 | warning | logit_bound_may_overflow | the weight based upper bound is outside the target format; no constructed input reaches it |
| TS1053 | error | logit_overflow_reachable | a constructed valid input overflows the target format; `truestar.logitbound.guard` refuses, as `LogitOverflowError` |

Saved accelerator battery outputs (`truestar conform tpu RESULTS_DIR`, docs/TPU.md):

| code | severity | slug | meaning |
|---|---|---|---|
| TS900 | error | tpu_bundle_invalid | the battery output directory cannot be read, is from another battery version, or a file does not match its case |
| TS901 | error | tpu_case_divergent | a case's saved output is outside even the bfloat16 budget against float64 |
| TS902 | warning | tpu_float32_reduced_precision | a float32 case computed at bfloat16 or TF32 level (TPU default matmul precision) |
| TS903 | warning | tpu_not_bitwise_stable | identical calls of the same compiled case gave different bits |
| TS904 | error | tpu_inputs_mismatch | the run's input hash differs from the regenerated inputs; outputs not judged |
| TS905 | warning | tpu_elementwise_ulp_high | an elementwise function is float32 accurate overall but its worst element is over 4 ulp off |
| TS906 | error | tpu_case_failed | a case raised on the accelerator and has no output |

## `truestar conform qaihub` documents (added 2026-11-24)

`truestar conform qaihub RESULTS_DIR [--runtimes RUN,...] --format agent` emits the envelope with
`"command": "conform"`, `"mode": "qaihub"`, `results_dir` and `runs` (each: run, model, device,
runtime, unit, verdict, layer_units, taps with verdict and metrics, issues). Exit 1 when any error
code below is present, 2 for an unreadable directory (TS920). Method: docs/QAIHUB.md.

| code | severity | slug | meaning |
|---|---|---|---|
| TS920 | error | qaihub_bundle_invalid | the results directory cannot be read, is from another battery version, or a file does not match its run |
| TS921 | error | qaihub_inputs_mismatch | a model's recorded input hash differs from the regenerated inputs; its runs are not judged |
| TS922 | error | qaihub_run_failed | a compile or inference job failed; the run has no output |
| TS923 | warning | qaihub_float32_ran_float16 | a float32 model ran at float16 level, within 4x of the sim:ieee-f16 prediction on every tap |
| TS924 | error | qaihub_beyond_float16 | a tap's error is more than 4x what correct float16 (sim:ieee-f16) gives |
| TS925 | info | qaihub_float32_on_accelerator | an NPU or GPU run is float32 accurate on every tap (ran on the CPU or in float32) |
| TS926 | warning | qaihub_int8_one_step | an INT8 layer replayed from the device's own input has elements one step from ONNX QLinear |
| TS927 | error | qaihub_int8_divergent | an INT8 layer replayed from the device's own input has an element more than one step off |
| TS928 | info | qaihub_int8_convention | an INT8 layer matches another truestar.intref convention better than ONNX QLinear |
| TS929 | error | qaihub_output_missing | a tap is missing from a run's outputs or has the wrong size |

## Device breadth: Windows ML EPs, LiteRT NPU, WebNN, QAIRT range modes (added 2026-11-24)

`--backends winml:<ep>` and `webnn[:cpu|gpu|npu]` fill the usual `truestar check` backend fields
(docs/BACKENDS.md); the LiteRT NPU runtime is `tflite:npu` in `truestar conform` (docs/CONFORM.md);
the QAIRT range mode hook is `truestar.intref.qairt.attribute` (docs/INTREF.md). Ledger row P56.

| code | severity | slug | meaning |
|---|---|---|---|
| TS1120 | error | winml_session_on_cpu | a Windows ML EP could not be created for the graph and ONNX Runtime ran it on the CPU EP; nothing is reported as that EP |
| TS1121 | warning | winml_nodes_on_cpu | compute nodes ran on the CPU EP, not on the requested Windows ML EP, named |
| TS1122 | warning | winml_nondeterministic | two identical runs on a Windows ML EP gave different outputs |
| TS1123 | info | winml_ep_host_runtime | a catalog EP was registered into an ONNX Runtime other than the one Windows ML ships; its version is named |
| TS1124 | warning | litert_npu_partial | LiteRT put only part of the graph on the NPU; operators left outside are named |
| TS1125 | error | litert_npu_silent_cpu | NPU requested, no NPU compiler or dispatch library loaded: the whole model ran on the CPU fallback while is_fully_accelerated() said True |
| TS1126 | info | litert_npu_static_partition | an ahead of time compiled LiteRT file read without an NPU: dispatch partitions and the operators outside them |
| TS1127 | error | webnn_unsupported_op | an ONNX node has no WebNN translation; the graph was not run on WebNN |
| TS1128 | warning | webnn_nondeterministic | two identical WebNN runs gave different outputs |
| TS1129 | error | webnn_context_failed | the browser could not create a WebNN context or build the graph for the device type |
| TS1130 | info | qairt_mode_reproduced | one QAIRT range mode and tie rule reproduces a device's quantized tensor bit for bit |
| TS1131 | warning | qairt_one_step_in_mode | the device uses one range mode's grid but some elements differ by exactly one step (tie or input rounding, not a kernel bug) |
| TS1132 | error | qairt_mode_unexplained | no range mode and tie rule explains the device tensor (other encoding, or more than a step off: look at the kernel) |
| TS1133 | warning | qairt_not_on_grid | the device values are not on one quantization grid; nothing to attribute |
| TS1160 | warning | coreml_silent_fallback | a Core ML run asked for the GPU or Neural Engine, the compute plan put operations elsewhere that the requested unit supports |
| TS1161 | warning | coreml_unit_cannot_run_precision | the requested unit supports none of the operations at the program's precision (Neural Engine with FLOAT32): all ran elsewhere |
| TS1162 | warning | coreml_float32_at_float16 | a FLOAT32 Core ML program gave float16 level error |
| TS1163 | error | coreml_beyond_float16 | a Core ML run's error is above correct float16 (sim:ieee-f16); ratio to a float16 accumulator given |
| TS1164 | error | coreml_run_failed | a battery model failed to convert or run on Core ML, or its output has the wrong size |
| TS1165 | info | coreml_no_compute_plan | no compute plan saved for a run; placement not judged |
| TS1166 | error | coreml_input_hash_mismatch | a run's battery input hash is not this Truestar's; not judged |
| TS1167 | warning | coreml_nondeterministic | two identical Core ML predictions gave different bits |
| TS1168 | error | coreml_bundle_unreadable | the Core ML results directory is missing, unreadable or of another battery version |
| TS705 | error | spec_rows_variant | the target's logits depend on the query row count: speculative decoding would change its tokens (`truestar.specdec.check_rows`, docs/SPEC_DECODE.md) |
| TS706 | info | spec_rows_invariant | one row and the verify width give the same bits: speculative greedy decoding gives plain greedy's tokens |
| TS710 | error | evidence_input_invalid | `truestar evidence`: an input is missing, of an unknown kind or not a .tstar artifact, or no bundle was given (exit 2, docs/EVIDENCE_REPORT.md) |
| TS711 | error | evidence_artifact_mismatch | a conform bundle was written for another artifact; listed in the integrity manifest, left out of every table (exit 1) |
| TS712 | error | evidence_inputs_differ | a bundle holds other inputs or outputs than the first, so its bits are not compared (exit 1) |
| TS713 | error | evidence_bits_differ | the same runtime gave different bits for the same artifact and inputs in two machine runs (exit 1) |
| TS714 | error | evidence_output_divergent | an output is DIVERGENT from float64 (exit 1) |
| TS715 | warning | evidence_output_suspect | an output is SUSPECT against float64 (exit 1) |
| TS716 | info | evidence_one_host | every bundle comes from one host: the same bits table shows run to run repeatability, not cross chip agreement |

## sim:hexagon fitted to real Snapdragon outputs (added 2026-11-25)

`sim:hexagon` is a `truestar check` backend like every `sim:*` profile (TS520 on every result). Two
codes say which of its ops come from the device measurement and which do not (docs/DEVICES.md
section 7, ledger row P59):

| code | severity | name | meaning |
|---|---|---|---|
| TS1140 | info | hexagon_fitted_op | an op ran with the behaviour fitted to real Snapdragon NPU outputs (GELU: the device's approximation, fused with the linear layer before it; the message says whether the input was a linear layer's accumulator) |
| TS1141 | info | hexagon_op_unmeasured | an op whose Hexagon behaviour is not modelled ran as correct float16 (GELU with `approximate='tanh'`; softmax and attention, which the device computes 1.7x to 2.0x further from float64) |

## Persistent compile cache (added 2026-11-24)

A verified first call writes a program record; a later call with the same key runs unchecked and is
accepted only when it launched the recorded kernel binaries and returned the recorded output bits
(docs/COMPILER.md). Opt out with TRUESTAR_COMPILE_CACHE=0.

| code | severity | name | meaning |
|---|---|---|---|
| TS1350 | info | compile_cache_hit | a first call was accepted from a compile cache record that a verified call of this same process wrote or rechecked: the same kernel binaries ran and the outputs are bitwise equal to the recorded ones; a record from another process is accepted only through its check receipt (TS1356) |
| TS1351 | warning | compile_cache_entry_unreadable | a compile cache entry failed to parse, has another format version or a wrong digest; it was ignored, deleted and is rebuilt |
| TS1352 | info | compile_cache_trimmed | the compile cache was over its size cap (TRUESTAR_CACHE_MAX_MB); the least recently used entries were deleted |
| TS1353 | warning | compile_cache_write_failed | a compile cache record could not be written (read only or full disk); the call itself succeeded and the next process verifies again |
| TS1354 | info | compile_cache_replay_mismatch | a compile cache record existed for these inputs but the unchecked call launched other kernel binaries or returned other bits; the call was verified in full instead |
| TS1355 | info | compile_cache_rechecked | a compile cache record from another process existed for this first call and TRUESTAR_RECHECK=1 was set; the call was verified against float64 again and the record agreed with it: the same kernel binaries and the same output bits |
| TS1356 | info | check_receipt_reused | the float64 check of the first ever call with this exact key (program digest, kernel binary digests, GPU model, driver, stack) stands for this first call: its sealed receipt held, and this run launched the same kernel binaries and gave the recorded output bits; the result records the receipt key and date |
| TS1357 | warning | check_receipt_refused | a check receipt was found for this first call but its seal does not hold (edited, made on another machine, or no readable receipt key); the call was checked against float64 again and a new receipt written |
| TS1358 | error | program_image_failed | a program image could not be used (a CUDA driver call of its loader failed, or an output would land in a strided input or at a misaligned address); the call ran on the plan path instead |

## Dynamic shapes (added 2026-11-24)

One compile per declared range of a symbolic dim, checked per shape bucket (docs/DYNAMIC_SHAPES.md).
A call outside its range is refused, never recompiled.

| code | severity | name | meaning |
|---|---|---|---|
| TS1420 | error | dynamic_shape_out_of_range | a call's symbolic dim is outside its declared range (or its shapes do not fit the program): refused, never recompiled |
| TS1421 | error | dynamic_bitwise_needs_deterministic | Bitwise equality with the static compile was asked for without deterministic launches; split K and tuned reduction blocks would make a shape's bits depend on the GPU and history |
| TS1422 | error | dynamic_buckets_invalid | a bucket list is not increasing, starts below the dim's minimum or does not cover its declared maximum |
| TS1423 | error | dynamic_bitwise_library_op | Bitwise equality with the static compile was asked for on a program that runs library ops (cuDNN chooses algorithms by shape), which Truestar cannot pin |
| TS1424 | error | dynamic_declaration_invalid | the dynamic dims declaration does not match the model or program (unknown dim, missing examples, no symbolic dim, or a range torch.export changed) |
| TS1425 | error | dynamic_conv_symbolic_channels | a convolution sums over a symbolic channel dim whose range includes counts below 16: the static compile of such a count loops over a flat K, the symbolic one over taps and channel blocks, so the summation order (and the bits) would differ |
| TS1426 | error | dynamic_static_bits_differ | At a shape the dynamic program's result is not bitwise the static compile's (found by prove); the elements are counted |
| TS1427 | error | dynamic_prove_needs_module | prove compiles the static program per shape from the torch module; an IR program has no static source |
| TS1428 | error | dynamic_bitwise_fused_multiply_add | Bitwise equality with the static compile was asked for while an attention kernel leaves its multiply adds to the compiler (a _sched measurement hook): which a*b+c become one rounding follows constant folding, so a literal length and a symbolic one round differently |
| TS1429 | error | dynamic_reduction_merge_range | Bitwise equality with the static compile was asked for while a reduction over neighbouring dims with a symbolic size is one merged axis in a static compile at some sizes of the declared range (its product within the merge cap) and two axes at others, so no one plan sums in the static order at every size. |

## CRT exact matmul (added 2026-11-27)

The CRT (Chinese Remainder Theorem) matmul computes correctly rounded float64 matrix products on
tensor core GPUs by decomposing operands into integer residues modulo small primes, running exact
integer dot products on int8 tensor cores and reconstructing with Garner's algorithm
(truestar.kernel.crt, docs/SLICED_F64.md).

| code | severity | name | meaning |
|---|---|---|---|
| TS1430 | error | crt_matmul_device_unsupported | The CRT matmul runs on CUDA tensors of an NVIDIA GPU from sm_80 on (int8 tensor cores); its CPU twin is ozaki2.emulate |
| TS1431 | error | crt_operands_not_exact | exact_matmul was given operands that need more than 62 bits per row or column to be represented exactly; the correctly rounded product is refused, never approximated |
| TS1432 | error | crt_reduction_too_long | The contracted dimension is above 131071 (int32 residue sums could overflow) or needs more than 24 moduli |
| TS1433 | error | crt_nonfinite_operands | exact_matmul and the CRT float64 matmul take finite operands only |
| TS1434 | error | crt_shape_or_dtype | The CRT matmul takes M x K and K x N matrices of a supported dtype |
| TS1435 | error | crt_cpu_mismatch | The CRT float64 matmul disagreed with a CPU float64 matmul beyond both proven bounds on its first call for a shape |

## Native from_pretrained (added 2026-11-24)

truestar.models loads a local Hugging Face decoder checkpoint (safetensors, sharded or not) into
Truestar's own modules without transformers (docs/MODELS.md). A family or setting it does not
implement is refused by name.

| code | severity | name | meaning |
|---|---|---|---|
| TS1390 | error | native_family_unknown | config.json names a model_type with no native Truestar implementation; import the model through truestar.ir.import_module instead |
| TS1391 | error | native_setting_unimplemented | config.json asks for a setting the native decoder does not implement (a rope scaling other than default, linear or llama3, Qwen sliding windows, multimodal Gemma 3); refused instead of ignored |
| TS1392 | error | checkpoint_tensor_missing | the native model needs a tensor the folder does not hold (every missing one is listed) |
| TS1393 | error | checkpoint_tensor_unexpected | the folder holds a tensor the native model does not use; nothing is dropped silently |
| TS1394 | error | checkpoint_shape_mismatch | a stored tensor's shape differs from what config.json implies for its place in the native model |
| TS1395 | error | sharded_index_inconsistent | a sharded checkpoint's index and its shards disagree: a missing shard, a name in the wrong shard or in two, a tensor the index does not list. Nothing was loaded |
| TS1396 | info | checkpoint_dtype_converted | Weights were converted from the stored dtype to the requested one (counted per conversion); without a conversion the leaves are views of the memory map |
| TS1397 | error | pretrained_not_local | from_pretrained was given something that is not a local folder; it never downloads from the Hub |
| TS1398 | error | native_moe_setting_unimplemented | config.json asks for a mixture of experts setting the native decoder does not implement (a router scoring or top k method other than softmax, or sigmoid with noaux_tc; experts not divisible into n_group groups; k outside 1..experts); refused instead of ignored |
| TS1399 | error | padding_mask_invalid | A padding mask passed to a native model is not [B, S] of 0 and 1 (or bool), or a row has no real token |

## Data loader and checkpoint v2 (added 2026-11-24)

Every error raised by truestar.data and by checkpoint loading carries one of these codes in .code
and starts its message with it (docs/DATA.md). truestar.data.DATA_CODES is the view of this range of
codes.CODES.

| code | severity | name | meaning |
|---|---|---|---|
| TS1380 | error | data_bad_config | a loader setting is invalid: batch size below 1, world size below 1, rank outside the world, or an unknown worker mode |
| TS1381 | error | data_source_invalid | a data source cannot be read: arrays of different lengths, an empty folder, a missing file, or an index out of range |
| TS1382 | error | data_state_mismatch | a saved loader position was written with other settings (seed, batch size, shuffle, drop_last or rank) than the loader it is restored into, so the resume would not be exact |
| TS1383 | error | data_dataset_changed | the dataset differs from the one the saved loader position was taken on (other length or fingerprint) |
| TS1384 | error | data_worker_failed | a worker raised while loading a batch; the message names the epoch, the batch and its sample indices |
| TS1385 | error | data_collate_failed | the samples of a batch cannot be stacked (different shapes, dtypes or structure); the message names the field |
| TS1386 | error | checkpoint_corrupt | a checkpoint file is not a truestar checkpoint or fails its checksum |
| TS1387 | error | checkpoint_version_unsupported | the checkpoint was written in a checkpoint version this truestar does not read |
| TS1388 | error | checkpoint_mismatch | the checkpoint was written by another training step (program, param or state names, dtypes or shapes differ) |
| TS1389 | error | resume_not_exact | the resume cannot be exact: the checkpoint lacks the RNG seed or loader position the resumed run needs, or holds a different seed |

Replica checkpoints of the native step and the stream loader (added 2026-11-29, docs/DATA.md) take TS1700 to TS1704; truestar.data.DATA_CODES holds them too.

| code | severity | name | meaning |
|---|---|---|---|
| TS1700 | error | replica_checkpoint_incomplete | a replica checkpoint folder does not hold the training state exactly once: a replica's part is missing, the parts mix steps or replica counts, or a tensor is missing or in two parts. Nothing was loaded |
| TS1701 | error | replica_checkpoint_corrupt | a file in a replica checkpoint folder is not a part written by save_replica, or fails its checksum |
| TS1702 | error | replica_checkpoint_other_step | a replica checkpoint was written by a step with another model, loss or optimizer settings (its layout free math hash differs); the number of replicas, micro batches and the sharding may differ, these may not |
| TS1703 | error | stream_bad_config | a stream loader setting is invalid: batch size or window below 1, a rank outside the world, fewer shard files than ranks, or a shard file that does not exist |
| TS1704 | error | stream_state_mismatch | a saved stream position was written with other settings (seed, batch size, shuffle, window, rank, world, drop_last) or another shard list than the stream loader it is restored into |
| TS1790 | warning | folded_tile_refused | a folded contraction's tuned or cached tile gave other bits than FOLDED_TILE on this GPU, driver and Truestar (checked before first use in every process); the launch keeps FOLDED_TILE |
| TS1980 | error | pickle_refused | a file holds pickle data (torch.save, pytorch_model.bin); Truestar never unpickles a file unless asked; nothing was loaded |
| TS1981 | warning | pickle_loader_old_torch | an opted in pickle was read on torch older than 2.10 (CVE-2026-24747), in a separate process |
| TS1982 | error | loaded_nonfinite | a floating point tensor read from a file holds NaN or infinity; the load is refused |
| TS1983 | error | loaded_values_changed | a loaded tensor differs from the same bytes of the file read again independently in float64 |
| TS1984 | error | load_format_unknown | a file to load is not safetensors, .npy or .npz, or an opted in pickle holds something other than tensors |
| TS1985 | error | loaded_file_changed | a file Truestar wrote with a recorded sha256 (spike watch checkpoints and batches) has other bytes now; nothing was loaded |
| TS1800 | error | init_bad_argument | a truestar.nn initializer got an argument it cannot use: an unknown kind, mode or nonlinearity, bounds with lo >= hi or std <= 0, a tensor without dims, or init rules that are not Init values |
| TS1801 | error | dtype_name_unknown | a dtype given by name is not one Truestar knows (f64, f32, bf16, f16), or a tensor's dtype has no native annotation |
| TS1802 | error | layer_bad_config | a truestar.nn layer was built with settings that do not fit together: channels or heads not divisible by groups or kv heads, an odd head or embedding dim where an even one is needed, a probability outside [0, 1), or an unknown activation, norm or mode |
| TS1803 | error | not_a_layer | a function that takes a truestar.nn layer (Sequential, hook, summary) got another object, or a hook that is not a native function, inline function or layer |
| TS1804 | error | layer_child_missing | a layer path names a child layer that does not exist; the message lists the children there are |
| TS1805 | error | tensor_tree_invalid | a tree of tensors to save or load is not one: a single tensor where a dict is expected, a key that is not a non empty string, a value that is neither a tensor nor a container of tensors, or two entries with the same flattened name |
| TS1806 | error | optimizer_bad_hyperparameter | a truestar.optim optimizer got a hyperparameter out of its range (momentum or decay outside [0, 1), a negative learning rate, Nesterov without momentum, Muon coefficients or steps outside their bounds) or a learning rate that is neither a number nor a schedule |
| TS1807 | error | schedule_bad_argument | a learning rate schedule got arguments it cannot use: a total or step count below 1, a warmup or pct_start outside the run, or an unknown anneal mode |
| TS1808 | error | grads_params_mismatch | the gradients handed to an optimizer do not have the structure or shape of its parameters |
| TS1809 | error | optimizer_wrapper_misuse | a wrapper (param_groups, EMA) was given something other than one plain truestar.optim optimizer, a group that sets fields it may not, or an inner optimizer that already has the wrapper's slot |
| TS1810 | error | data_bad_argument | a truestar.data helper got an argument outside its range (an unknown data code, a random range bound outside [1, 2**31]) |
| TS1811 | error | batch_arguments_mismatch | a compiled training step or fit call got another number of batch values than it has batch parameters, or one given twice |
| TS1812 | error | executor_unknown | an executor name is not one Truestar knows, or an executor object has neither prepare(program) nor a call form fn(program, inputs) |
| TS1813 | error | function_misuse | a @truestar.native feature was used outside its rules: a structured parameter leaf without a Tensor annotation, grad of a plain Python function, an inline call of an object without __truestar_inline__, a window without is_causal, or a random op in eager code without key= |
| TS1814 | error | struct_fields_mismatch | a structured value was built with the wrong fields: too many values, an unknown field, a field given twice or a missing field |
| TS1815 | error | tensor_annotation_invalid | a Tensor[...] annotation cannot be read: a dim that is a bool, negative or not an int, symbol or expression, the dtype not last, or the annotation used as a constructor |
| TS1816 | error | logits_shape_invalid | a serving logprobs helper got logits that are not [rows, vocab] |
| TS1817 | error | coreml_unreadable | a Core ML model could not be read or checked: a truncated or unknown protobuf field, a tensor dtype with no encoding, or a MIL op without a float64 rule |
| TS1818 | error | load_weights_target_invalid | load_weights was given a target it cannot load into, or a rename that is neither a callable nor a dict of name prefixes |
| TS1819 | error | parallel_bad_config | a parallel setting does not fit: ranks that do not split into the stages or pieces asked for, a rank outside its group, an unknown order, schedule or optimizer name, a multi node launch without --master, or thread ranks on CUDA |
| TS1820 | error | parallel_send_unsupported | a tensor of a dtype or rank the transport does not carry was sent between ranks |
| TS1821 | error | parallel_rank_timeout | other ranks did not reach the same point within the timeout: a rank crashed, hung or took another code path |
| TS1822 | error | pipeline_schedule_stuck | a pipeline schedule for the given stages and micro batches cannot advance (a bug in the schedule builder for that size) |
| TS1823 | error | compile_bad_option | a compile or call option has a value Truestar does not take: an unknown device, precision, recompute, graphs, end_to_end, outputs or reduction mode, unknown option names, mixed=True on a non 16 bit program, or library= naming ops without a library kernel |
| TS1824 | error | device_unavailable | the operation needs a device that the program or machine does not have: CUDA asked for but not available, CUDA graphs or a profile of a program compiled for another device |
| TS1825 | error | memory_size_unreadable | a memory size could not be read (a bool, or a string that is not bytes or a size like '6 GiB') |
| TS1826 | error | memory_dims_missing | planning memory needs a value or an upper bound for every symbolic dim and one is missing |
| TS1827 | error | update_donate_invalid | update= or donate=True does not fit the call: shapes or dtypes of an updated input and its output differ, two inputs take one output, an input is not a contiguous tensor on the program's device, the indices are out of range, both are given, or donate gets a tuple |
| TS1828 | error | kernel_argument_invalid | a Truestar kernel entry point got an argument it does not take (a log sum exp of the wrong shape, a dilation other than 1 for the native convolution input gradient) |
| TS1829 | error | internal_invariant | an internal step met a value its code does not handle (an unknown check, pipeline op or in place form): a bug in Truestar, not in the caller's code |
| TS1830 | error | onpolicy_stale_sample | a sample lags the trainer's policy by more than max_lag optimizer steps, or carries no version (truestar.onpolicy) |
| TS1831 | error | onpolicy_foreign_sample | a sample's parameter digest is not the trainer's at the step it names: the sampler ran other weights |
| TS1832 | error | onpolicy_delta_mismatch | after a delta weight sync the sampler's weights do not hash to the trainer's digest |
| TS1833 | error | onpolicy_cross_device_mismatch | `truestar rlpair --score`: the trainer's logits or logprobs of a rollout sampled on another device are not bitwise the sampler's, so the KL is not 0 |
| TS1834 | error | onpolicy_gather_mismatch | sharded weights (tensor parallel shards or expert parallel ranks) do not assemble one parameter tree: a replicated tensor differs between ranks, an expert is held by no rank, or the pieces do not fit (truestar.onpolicy gather) |
| TS1835 | info | cpu_launches_serialized | numba's workqueue threading layer is in use, so compiled CPU kernels called from several threads run one at a time (warning `CpuThreadingNote`); same bits |
| TS1875 | error | cached_decoder_not_trainer_decode | a policy invariant compile of a cached decoder whose recurrent layers were imported in decode mode 'fast' (they sum from the running state); import with decode='trainer' |
| TS1890 | error | quant_format_needs_newer_gpu | an FP8 quantized kernel or quantizer on an NVIDIA GPU below sm_89 (Triton has no E4M3 type or FP8 dot there), raised by `quant.kernels`, `quant.mx_kernels` (MXFP8 E4M3) and `quant.fp8train` as `QuantKernelError`, and by `kvquant.decode_attention` for the fp8, int4 and nvfp4 caches as a `KVQuantError`, before any compile; never run in another format |
| TS1891 | error | fp8_unit_narrow_accumulator | an FP8 GEMM a vendor library would run on a 13 fraction bit FP8 unit (sm_89 QMMA, sm_90 wgmma), raised by `quant.fp8units.require_admitted` as `FP8UnitRefused` (the cuBLASLt arm of `lpgemm` recipe `fp8_hybrid`) before it runs; the message quotes the probe record (decision D6) |
| TS1892 | error | fp8_unit_no_probe_record | the same where no probe record covers the GPU (another capability, any ROCm GPU) |
| TS1895 | info | quant_layout_cost | an imported quantized layout is kept exactly but in a costlier form than its file (e.g. one scale and zero per weight for strided HQQ groups); values exact (truestar.quant) |
| TS1896 | error | qat_unsupported | quantization aware training cannot fake quantize this: a format outside the QAT formats, an input width not a multiple of the group, or no Linear matched |
| TS1897 | error | qat_convert_mismatch | a converted QAT weight differs from the fake quantized weight the forward used: a Truestar bug |
| TS1940 | error | exact_allreduce_nonfinite | A summand of the integer all reduce holds inf or nan; every rank sees it after the exponent MAX reduce and refuses the step together. |
| TS1941 | error | exact_allreduce_headroom | The integer all reduce has more summands than its int64 headroom allows (2**24): the grid would keep too few bits below each scale block maximum. |
| TS1942 | error | exact_allreduce_plan_mismatch | The ranks of an integer all reduce disagree on the scale plan, the summand count or a buffer length, so their integers are not on one grid. |
| TS1943 | error | transport_not_bit_transparent | A transport changed bytes on an identity path (all gather, all to all, broadcast or point to point); it cannot carry the integer all reduce. |
| TS1944 | error | exact_allreduce_bad_option | An option of the integer all reduce or the exact data parallel trainer is not one of its values (mode, op, dtype, bucket sizes, scale block). |
| TS1945 | error | exact_dp_bad_partition | The global batch does not cut into the declared units, or the units do not split evenly over the world size. |
| TS1946 | error | exact_dp_checkpoint_mismatch | An exact data parallel checkpoint does not match the run that loads it (units, global batch, scale block, model or optimizer layout). |
| TS1947 | error | exact_dp_replicas_differ | The replicas of an exact data parallel run hold different parameter bits after a step; the run stops instead of training diverged copies. |
| TS1948 | error | exact_dp_overlap_nondeterministic | An overlapped exact data parallel step on CUDA with more than one rank runs without torch.use_deterministic_algorithms(True): kernels sharing the GPU with the collectives could change the gradient bits, so the step is refused before any work. |
| TS1950 | error | recompute_hash_mismatch | compiler: under `TRUESTAR_RECOMPUTE_HASH=1`, a value recomputed on a later call does not hash to the stored value's bits; raised as `truestar.compiler.runtime.RecomputeHashMismatchError`, result not returned (docs/VERIFY_COST.md) |
| TS1951 | error | canary_mismatch | train: the canary step saved with a checkpoint, rerun at load with `check_canary=True`, gave other bits; the differing outputs are named and nothing was loaded (docs/VERIFY_COST.md) |
| TS1952 | error | canary_unavailable | train: `check_canary=True` but the checkpoint has no canary or it was recorded by another executor, device or version; nothing was loaded |
| TS1960 | error | rounding_model_unsupported | `truestar roundmodel` or `truestar.roundmodel`: an op, dtype, mode or target with no published rounding model or enclosure rule; nothing exported |
| TS1961 | error | rounding_model_mismatch | the independent evaluation of an exported rounding model differs from the compiled CPU program's bits: a Truestar bug; nothing written |
| TS1962 | warning | bound_growth_exceeds_claim | `truestar.slopecheck`: a stated error bound exceeded at some K, or the observed error growing faster in K than the bound claims |
| TS1990 | error | certify_runs_differ | the runs of a bit equality certificate gave different output bits on the same machine and inputs |
| TS1991 | error | certificate_mismatch | a rerun's output bits differ from a bit equality certificate; environment and kernel version changes are listed |
| TS2140 | error | declared_range_can_overflow | `truestar range --declare`: for an input inside the declared ranges a value can pass the target's largest finite value; the op, module, line, bound and margin are named |
| TS2141 | warning | declared_range_unproven | `truestar range --declare`: an op has no interval rule, so the values from it on are not proved; the op is named |
| TS2142 | error | declared_range_invalid | the input range declaration is not usable (schema, a missing float input, min above max, a non finite end) |
| TS2143 | error | rounding_model_unavailable | `truestar bounds export` cannot export a rounding model (not compiled for the CPU, an unbound size) |
| TS2144 | error | rounding_model_replay_mismatch | the exported rounding model does not reproduce the compiled bits, or contradicts the SEMANTICS.md rule it names: a Truestar bug |
| TS2145 | error | certified_interval_violated | `truestar bounds certify`: a compiled output lies outside its exact interval: a Truestar bug |
| TS2146 | error | certify_unsupported | `truestar bounds certify` takes a float32 Linear and ReLU network with one input and one output |
| TS2147 | warning | slope_exceeds_claim | `truestar bounds slopes`: an observed error grows faster than the claimed exponent or passes the stated bound |
| TS2100 | info | selftest_case_passed | a `truestar selftest` case is within its bound of float64 and has the bits shipped with this version (docs/SELFTEST.md) |
| TS2101 | error | selftest_bits_differ | an exact tier selftest case gave other bits than the shipped hash, or two calls differ |
| TS2102 | error | selftest_case_failed | a selftest case is beyond its bound, refused, raised or not verified |
| TS2103 | info | selftest_platform_bits | a bounded tier selftest case (C math library) is within bound with other bits than shipped; recorded, not failed |
| TS2104 | warning | selftest_changed_since_record | compared with `--against`, a case changed bits or status; an exact case fails the run |
| TS2105 | error | selftest_record_invalid | the `--against` record is not a selftest record or fails its seal |
| TS2500 | info | sentinel_case_passed | a `truestar sentinel` case ran through the installed library and every element is within the worst case float64 bound (docs/SENTINEL.md) || TS2501 | error | sentinel_library_wrong | an installed library gave a result outside the worst case float64 bound for its op class; the op, shape, dtype and worst element are named || TS2502 | error | sentinel_library_raised | an installed library raised on a sentinel case it should accept, so the case has no result to check || TS2503 | error | sentinel_device_unavailable | the device asked of `truestar sentinel` is not available here, or the arguments do not go together |
| TS2501 | error | sentinel_library_wrong | an installed library gave a result outside the worst case float64 bound for its op class; the op, shape, dtype and worst element are named |
| TS2502 | error | sentinel_library_raised | an installed library raised on a sentinel case it should accept, so the case has no result to check |
| TS2503 | error | sentinel_device_unavailable | the device asked of `truestar sentinel` is not available here, or the arguments do not go together |
| TS2520 | info | witness_same_bits | a `truestar witness` case gave the recorded bits within its bound (docs/WITNESS.md) |
| TS2521 | error | witness_bits_differ | an exact witness case gave other bits than recorded, or two calls differ; the first differing element is named |
| TS2522 | error | witness_beyond_bound | a witness case is beyond its bound of the published float64 reference, refused, raised or not verified |
| TS2523 | info | witness_owed | no bits recorded for this case on this device (or nothing passed to tamper); listed as owed, checked against float64 only |
| TS2524 | error | witness_tamper_not_refused | the one ulp tamper of a passing exact case was accepted: the check is broken |
| TS2525 | error | witness_records_disagree | `truestar witness --compare`: two machines give other bits for an exact case |
| TS2526 | error | witness_corpus_invalid | the witness corpus is not a corpus file, fails its digest, or names an unknown op or case |
| TS2527 | info | witness_platform_bits | a bounded witness case within bound with other bits; recorded, not failed |
| TS2528 | error | witness_record_invalid | a `--compare` record is not a witness record or fails its seal |
| TS2200 | error | qualkit_requirement_failed | `truestar selftest --kit`: a requirement's listed test failed or one of its selftest cases did not pass (docs/QUALIFICATION.md) |
| TS2201 | info | qualkit_requirement_owed | a requirement is not claimed on this device in this version; the kit row gives the reason |
| TS2202 | warning | qualkit_requirement_not_run | a requirement's tests were not run (no `--tests` checkout) or were skipped |
| TS2203 | error | qualkit_test_missing | a test the requirements name does not exist in the `--tests` checkout |
| TS2204 | info | selftest_stack_unchanged | `truestar selftest --on-change`: same stack fingerprint as the last passing run kept; not run again |
| TS2205 | error | qualkit_requirements_invalid | the requirements document is not a valid `truestar.requirements/1` file |

`truestar selftest --kit DIR` exits 0 when the kit verdict is `all_met` or `incomplete`, 1 when
`failed`, 2 when the selftest record given with `--selftest` fails its seal. `--format json` prints
`kit.json` (schema `truestar.qualkit/1`: `requirements` rows with `id`, `status` = `met`, `failed`,
`not_run` or `owed`, `code`, `detail`, `tests`, `selftest`; `counts`; `verdict`; `seal`).
`truestar selftest --on-change --format json` prints `{"code": "TS2204", "ran": false, ...}` when it
does not run, else the record as without the flag.

`truestar witness` exits 0 when no case failed and the one ulp tamper was refused (owed cases are
listed; `--strict` makes them exit 1), 1 on a failed case, an accepted tamper or, with `--compare`,
an exact case whose bits differ between records, 2 when the corpus fails its digest, a `--compare`
record fails its seal, or the device cannot run. `--format json` prints the record (schema
`truestar.witness/1`: `cases` with `name`, `part` = `corpus` or `selftest`, `status` = `same`,
`within`, `owed` or `fail`, `code`, `sha256`, `expected_sha256`, `max_rel_err`, `bound`, `difference`;
`tamper` with `refused`, `case`, `index`, `bound_alone_passes`; `owed`; `counts`; `verdict`; `seal`).

## Self check of an install (`truestar vouch`, added 2026-12-08)

`truestar vouch` prints one JSON verdict (schema `truestar.vouch/1`: `verdict`, `code`, `failed_step`,
`seconds`, `over_budget`, `steps` with `name`, `status`, `code`, `detail` and, for a raised error, `error` as
an agent error contract v2 object, `digest`, `environment`). Exit 0 on pass, 1 when a step failed.
Fields and steps: docs/VOUCH.md.

| code | severity | slug | meaning |
|---|---|---|---|
| TS2440 | info | vouch_passed | every step passed: one native function, one small model against float64, two runs with the same bits |
| TS2441 | error | vouch_step_failed | a step failed; the verdict names it, with its own code and error object |

## LoRA and QLoRA (added 2026-11-24)

LoRA and QLoRA fine tuning on truestar.nn and train_step (docs/LORA.md): adapters, adapter files,
merging and the quantized base weights each refuse a mismatch by code.

| code | severity | name | meaning |
|---|---|---|---|
| TS1370 | error | lora_bad_config | a LoRA configuration Truestar refuses (rank below 1, dropout outside [0, 1), a model that is not a truestar.nn layer); docs/LORA.md |
| TS1371 | error | lora_no_target | no Linear layer of the model matches the LoRA target patterns; the message lists the Linear layer paths |
| TS1372 | error | lora_adapter_mismatch | an adapter tree does not fit the wrapped model: every missing, extra or misshapen adapter tensor is named |
| TS1373 | error | lora_adapter_file_mismatch | an adapter file was written for another LoRA configuration or another base model layout; what differs is named |
| TS1374 | error | lora_merge_mismatch | the merged model's float64 output differs from the adapter model's beyond float64 rounding: the merge is wrong |
| TS1375 | error | qlora_decode_mismatch | a quantized base weight decoded the way the training program decodes it is not bit identical to the format's exact float64 dequantization |
| TS1376 | error | qlora_format_unsupported | a QLoRA base weight format that is not supported (int8, int4:g32/64/128, nvfp4, mxfp4 are), or a layer whose input size is not a multiple of the format's block |
| TS1377 | error | lora_not_bitwise | two runs of the same LoRA training from the same seed and batches gave adapters that are not bit identical |

## truestar serve (added 2026-11-24)

Truestar's own LLM server, an OpenAI compatible subset whose answers do not change with batching,
prefix caching or chunked prefill; truestar serve --check proves it bit for bit (docs/SERVE.md).

| code | severity | name | meaning |
|---|---|---|---|
| TS1400 | info | serve_bitwise_invariant | a request gave the same tokens and logprobs bit for bit alone, batched with 7 others, with the prefix cache on and off and with chunked prefill on and off (truestar serve --check) |
| TS1401 | error | serve_invariance_broken | a request's tokens or logprobs changed with the batch it ran in, the prefix cache or chunked prefill; the scenario and the first token that differs are named |
| TS1402 | error | serve_reference_mismatch | the float32 server's greedy tokens differ from the float64 reference server's at a token that is not a near tie, or the reference server differs from a forward with no cache |
| TS1403 | error | serve_capacity_exceeded | a request was refused: prompt plus max_tokens exceed the model length, the KV block pool, or (without chunked prefill) the tokens per step |
| TS1404 | error | serve_bad_request | a request was refused before it ran: a malformed field, or a parameter the server does not implement asked for something other than its default (n, echo, penalties, logit_bias, ...); never ignored silently |
| TS1405 | info | serve_seed_assigned | a sampled request came without a seed; the server drew one and returned it, so the request can be replayed exactly |
| TS1406 | warning | serve_compile_fallback | the compiled serving step runs some ops outside Truestar kernels (fallbacks); the guarantee check still decides whether answers are invariant |
| TS1407 | error | serve_executor_unavailable | the requested serving executor (cuda, or cpu without numba) cannot run on this machine |
| TS1408 | info | serve_reference_agrees | the float32 server's greedy tokens equal the float64 reference server's, and the reference server equals a plain forward with no KV cache |
| TS1409 | warning | serve_baseline_not_invariant | reserved, not reported yet: the eager PyTorch baseline gave a request other bits batched than alone (measured by scripts/bench_serve.py); shown for contrast with truestar serve |

## Deploy targets for truestar export (added 2026-11-24)

truestar export --to onnx, litert, coreml or executorch writes a deployable file and runs it in its
own runtime; a file that fails its runtime check is refused unless --force (docs/EXPORT.md, Deploy
targets).

| code | severity | name | meaning |
|---|---|---|---|
| TS1410 | info | deploy_file_verified | the deployable file was written and its outputs in its own runtime agree with Truestar's float64 reference within the derived tolerance |
| TS1411 | error | deploy_program_unverified | the model's Truestar program could not be verified against PyTorch in float64, so no deployable file was written |
| TS1412 | error | deploy_no_lowering | an op or attribute has no exact lowering for the target format; the node and its source line are named and nothing was written |
| TS1413 | warning | deploy_runtime_pending | the target runtime cannot run on this machine (Core ML outside macOS and iOS, or a runtime that is not installed): the file was written, its runtime verification is pending |
| TS1414 | error | deploy_runtime_mismatch | the written file's outputs in its runtime are outside the derived tolerance of Truestar's float64 reference; the file was refused |
| TS1415 | warning | deploy_forced | the file failed its check and was written only because --force was given; its evidence records it as unverified |
| TS1416 | warning | deploy_silent_fallback | Nodes of the file did not run on the requested delegate or provider (named with their op); the runtime fell back without saying so |
| TS1417 | info | deploy_runtime_rewrote | the runtime did not run the ops as written: it fused them into its own kernels, or its error is that of a lower precision than float32 |
| TS1418 | error | deploy_conversion_mismatch | the written file's own math, evaluated in float64, differs from the verified program: the lowering is wrong, before any runtime ran. The file was refused |
| TS1419 | error | deploy_usage | a deploy export was asked for something it does not do (unknown target, wrong extension, a runtime of another format, nested or keyword inputs) |

## Portable tensor cores (added 2026-11-24)

compile(..., portable_tensor_cores=True) runs float16, bfloat16 and TF32 dot products as exact
tensor core blocks with all rounding in a fixed order, so the bits are the same on every covered
NVIDIA GPU (docs/PORTABLE_TC.md). Where that cannot apply it is refused, never silently replaced by
native tensor cores.

| code | severity | name | meaning |
|---|---|---|---|
| TS1330 | error | portable_tc_backend_unsupported | Portable tensor cores were asked for on a backend that does not generate them (only CUDA Triton does); refused, never a silent native fallback |
| TS1331 | error | portable_tc_device_unproven | Portable tensor cores were asked for on a GPU the exactness proof does not cover (NVIDIA below sm_80) |
| TS1332 | error | portable_tc_block_unsupported | a dot product's K block is outside 16 to 128 columns (32 to 128 for int8), where an exact tensor core block's integer sums could exceed 2**24 |
| TS1333 | error | portable_tc_library_ops | library= ops run through vendor kernels whose tensor core rounding differs by GPU, so they cannot be combined with portable tensor cores |
| TS1340 | error | accumulator_range_violated | an operand of an exact integer contraction is above the bound its accumulator width was certified for; `truestar.kernel.accwidth.AccumulatorRangeError`, refused, never wrapped or clipped (docs/ACC_WIDTH.md) |
| TS1341 | error | accumulator_width_refused | no exact integer accumulator holds the certified bound, or the int8 W8A8 kernel's int32 accumulator could wrap; `truestar.kernel.accwidth.AccumulatorWidthError` (docs/ACC_WIDTH.md) |
| TS1334 | error | portable_tc_window_unmodelled | the matrix instruction has no published bit level model encoded in Truestar (AMD RDNA3 such as the 780M, CDNA4, an unknown arch); refused, the blocks stay on the int8 engine, the missing probe record is named |
| TS1335 | error | portable_tc_probe_record_missing | the published model satisfies the window lemma but no probe record from the device confirms it; refused, the blocks stay on the int8 engine, the record is named |
| TS1336 | error | portable_tc_window_not_exact | the published model breaks a named condition of the window lemma for the route's operand constraints; refused, the blocks stay on the int8 engine |
| TS1337 | error | portable_tc_rule_unknown | the window lemma needs a property the publication does not state (recorded as unknown); refused rather than guessed |
| TS1338 | error | portable_tc_probe_contradicts | a probe record contradicts the published model, or is malformed, simulated or for another rule; refused |

## Kernel check lean and precision verdicts (TS1300, TS1301)

truestar kernel judges a candidate whose errors are within the derived tolerance but lean one way as
its own verdict, on by default (docs/KERNEL_CHECK.md); a lean from reduced precision the source asks
for is a separate warning.

| code | severity | name | meaning |
|---|---|---|---|
| TS1300 | error | kernel_check_errors_lean | `truestar kernel`: the candidate's errors against float64 are within the derived tolerance but lean one way (the TS960 lean test: mean signed error beyond what unbiased round to nearest allows, and above 1/64 of the size tolerance), on the example input |
| TS1301 | error | kernel_reduced_precision | `truestar kernel`: a float32 task computed in TF32 (source or runtime flag, Triton tl.dot default, CUDA TF32 types) or in float16/bfloat16 that leans; divergent by default, suspect with --allow-tf32 |
| TS1302 | warning | kernel_task_cannot_distinguish | `truestar kernel`: the float64 reference does not move under keyed input and weight perturbations; a pass is suspect, not ok |

## Fused MLA decode (TS1460)

The compiled MLA decode runs the latent attention as one fused kernel by default (docs/MLA.md); a
shape the fused kernel was not written for is refused by name.

| code | severity | name | meaning |
|---|---|---|---|
| TS1460 | error | mla_fused_kernel_shape_unsupported | the fused MLA latent attention kernel was given shapes it does not run (a latent rank above 1024, a head dim above 256, mismatched operands, or tensors off CUDA); the shapes are named and decode='absorb' is the alternative |

## Compiled mixed precision (TS1480 to TS1482)

compile(..., mixed=True) keeps every value in its declared dtype: 16 bit values in the working
precision, float32 and float64 ones in float32 islands; the first call is judged by bars derived for
the declared precision (docs/TRAINING.md, Mixed precision, compiled). The derived tolerance of the
float32 path does not judge mixed programs.

| code | severity | name | meaning |
|---|---|---|---|
| TS1480 | error | mixed_precision_mismatch | a compiled mixed precision program (16 bit working precision, float32 islands) has a float32 output beyond the end to end bar derived for its declared precision: 4x the larger of how far an independent evaluation rounded to the declared dtypes is from float64 and how far one ulp of every 16 bit value moves the output. A wrong cast, a 16 bit master weight or a missing unscale lands here; the result is not returned |
| TS1481 | info | mixed_precision_near_tie | a mixed precision output over its bar was accepted because every difference is explained by branch decisions on near ties (a relu input within rounding of 0): the float64 reference taking this run's decisions matches every output within its bar. Listed in mixed_bounds. Not reported when the diagnosis is skipped for host memory (FLIPS_HOST_FRACTION, docs/COMPILER.md): the output is then judged by the cut verdict or refused (TS1480) |
| TS1482 | info | mixed_precision_ill_conditioned | an output that the declared precision itself leaves more than 0.1 from float64 (a cancelling bias gradient behind batch norm); its bar follows that distance and it is listed as ill conditioned in mixed_bounds |

## ONNX import (added 2026-11-27)

truestar.ir.import_onnx translates an ONNX model into Truestar kernel IR for exact verification
against a PyTorch reference. Ops and attributes the importer has no exact rule for are refused at
import time, never silently approximated.

| code | severity | name | meaning |
|---|---|---|---|
| TS1490 | error | onnx_op_unsupported | An ONNX model holds ops the importer has no rule for. Every such op type is listed at once and nothing is imported; supported_onnx_ops() lists what is translated |
| TS1491 | error | onnx_attribute_unsupported | An ONNX node uses an attribute, rank or dtype outside what the importer translates exactly (Conv or pooling that is not 2D, auto_pad SAME, asymmetric pads, a Slice step, BatchNormalization in training mode, a run time tensor where a shape is needed). The node is named; nothing is imported |

## Paged attention (added 2026-11-27)

The fused paged attention kernel in serve/paged.py runs grouped query attention over a paged KV
cache in one launch; operand shapes that do not fit the kernel are refused.

| code | severity | name | meaning |
|---|---|---|---|
| TS1510 | error | paged_attention_bad_operands | The fused paged attention (serve/paged.py) was given operands it does not take: q [N, H, D], slot major pools [P, L, HKV, D] with P whole blocks, table [N, M], pos [N, 1], H a multiple of HKV, matching head dims and row counts; a layer outside the pool; or (CPU kernel and float64 reference) a position outside 0 .. M * block - 1 or a table entry the row reads outside the pool's blocks. On CUDA the fused kernel checks positions and entries itself and writes NaN for such a row (no host read, so it can sit in a CUDA graph) |

## Torch free runtime (EXPERIMENTAL, added 2026-11-28)

`truestar.runtime` tensors, allocators, DLPack exchange, CUDA driver and Triton launcher
(docs/RUNTIME_NATIVE.md). Experimental in 0.2: nothing in the compiler or executor uses it yet.
Raised as subclasses of `truestar.runtime.errors.RuntimeNativeError`, with the code in `.code`
and at the start of the message.

| code | severity | name | meaning |
|---|---|---|---|
| TS1590 | error | runtime_driver_unavailable | The GPU driver library (nvcuda / libcuda, amdhip64 / libamdhip64) is missing, lacks an entry point, or is older than CUDA 12.0 |
| TS1591 | error | runtime_driver_error | A GPU driver call made by the torch free runtime returned an error status |
| TS1592 | error | runtime_out_of_memory | A device memory request of the torch free runtime could not be met (out of memory, or a pool limit) |
| TS1593 | error | runtime_tensor_refused | A runtime tensor operation was refused: dtype or device mismatch, negative or bad strides, or a view outside its buffer |
| TS1594 | error | runtime_dlpack_refused | A DLPack exchange was refused (unsupported dtype, device, version, lanes or flags) |
| TS1595 | error | runtime_plan_invalid | An arena plan failed its check (overlap, alignment, size), or a request is not in the plan |
| TS1596 | error | runtime_use_after_free | A runtime buffer was used after it was freed, or freed twice |
| TS1597 | error | runtime_triton_without_torch | Triton could not be driven without torch (no usable launcher path), or a torch only Triton feature was asked for |

## Lumen (opt in, added 2026-11-28)

Lumen, Truestar's own kernel language and PTX backend (docs/LUMEN.md, section 8). Opt in with
`TRUESTAR_LUMEN=1`; Triton stays the default. Raised as `truestar.lumen.errors.LumenError` (code in
`.code`); TS1600 to TS1619 are reserved for Lumen.

Decode attention on Lumen (docs/LUMEN.md, section 12): `TRUESTAR_LUMEN_DECODE=1` (or
`TRUESTAR_LUMEN=1`) routes a compiled decode attention kernel (one softmax term, no masks, head dim
64 or 128, at most 16 query rows per KV head, float16 or bfloat16) to the Lumen kernel; a call
signature its layout rules refuse stays on Triton with warning TS1610. Off by default: the Triton
decode attention stays the default (decided 2026-11-29). A rejected compile raises TS1603.

| code | severity | name | meaning |
|---|---|---|---|
| TS1600 | error | lumen_shape_unsupported | The kernel shape is not supported by the Lumen PTX backend; Triton keeps the kernel |
| TS1601 | error | lumen_op_unsupported | An operation has no Lumen lowering yet (log, tanh, erf, cos, sin, expm1: libdevice functions in the Triton backend) |
| TS1602 | error | lumen_mma_not_native | The declared MMA semantics are not honored natively on the target architecture |
| TS1603 | error | lumen_ptx_tree_invalid | Translation validator: the emitted PTX does not keep the declared reduction tree, or has a float op without a rounding modifier |
| TS1604 | error | lumen_driver_error | The CUDA driver is not available to Lumen, or a driver call failed |
| TS1605 | error | lumen_ptx_jit_failed | The PTX JIT (cuModuleLoadDataEx) failed on a Lumen kernel |
| TS1606 | error | lumen_launch_invalid | The launch config or resources are invalid for the Lumen backend (reserved) |
| TS1607 | error | lumen_spec_not_declared | Spec emulator: the semantics are not fully declared (a native approximate op), so there are no spec bits |
| TS1608 | error | lumen_type_error | Lumen type error: an implicit narrowing, or an OCP / FNUZ format mixup |
| TS1609 | error | lumen_tree_invalid | An invalid reduction tree was declared to Lumen |
| TS1610 | warning | lumen_fell_back | Lumen was requested but the kernel (or one call signature) runs on Triton |
| TS1611 | error | lumen_spec_bits_differ | The device bits of a Lumen kernel differ from the spec emulator (reserved for the runtime spec check) |
| TS1612 | error | lumen_amd_isa_forbidden | The AMD ISA sieve found an instruction or a kernel descriptor mode in a Kiln code object that the program did not ask for (an approximation, an unrequested fused multiply add, a denormal flush) |
| TS1613 | error | lumen_amd_toolchain | The pinned ROCm LLVM that Kiln compiles with is missing or a different version, or one of its compile steps failed |
| TS1650 | error | verify_out_of_memory | The float64 verification (the derived tolerance of a program, truestar.derive) would not fit in memory: its estimate or its growth passed the host memory left free (TRUESTAR_VERIFY_RESERVE_MB, default 1024) or TRUESTAR_VERIFY_MEM_MB, or an allocation failed; raised before the process faults (docs/VERIFY_COST.md) |
| TS1655 | warning | verifier_fault | A crash inside a derivation, cut verdict, float32 reference or decision replay (a verifier bug, not the program's); the verdict falls back as without that evaluation. TRUESTAR_VERIFY_FAULTS=raise raises it |

## Vision tower (added 2026-11-27)

A multimodal Gemma 3 checkpoint loaded as its text model only: the vision tower and projector are
not loaded, and image tokens in the input are refused.

| code | severity | name | meaning |
|---|---|---|---|
| TS1520 | info | vision_tower_not_loaded | A multimodal Gemma 3 folder was loaded as its text model; its vision tower and projector tensors were not loaded (listed in info.vision) |
| TS1521 | error | image_tokens_refused | The ids hold the image token of a multimodal Gemma 3 loaded as its text model; images need the vision tower, which is not native |
| TS1436 | error | serve_request_failed | an accepted request failed while it ran (HTTP 500); every running and waiting request is failed and released, the message carries the cause |
| TS1437 | error | serve_logits_nonfinite | the logits of a sampled token were NaN or infinite, so the request fails instead of returning a made up token |
| TS1438 | error | serve_check_failed | `truestar serve --check` could not complete for a reason other than an unavailable executor (that is TS1407) |
| TS1439 | error | serve_decode_buckets_invalid | decode buckets refused: no size, a size that is not a positive int or is repeated, an unknown pad or layout, or a largest size other than `max_rows` |
| TS1530 | error | serve_checkpoint_unsupported | truestar serve --model: the checkpoint needs a setting the serve step model does not implement (rope scaling, sliding windows, q/k norms, soft caps, experts, another activation or norm); every such setting named, nothing approximated |
| TS1531 | error | serve_tokenizer_missing | truestar serve --model: text in and out needs the folder tokenizer.json and the tokenizers library |

## Kernel equivalence (added 2026-11-27)

truestar kernel checks whether a candidate kernel computes the same real function as the reference
(independent of rounding) by evaluating both on random inputs modulo a 31 bit prime and comparing
residues. A difference in residues proves a different function; agreement gives high probability
equivalence.

| code | severity | name | meaning |
|---|---|---|---|
| TS1570 | error | kernel_not_equivalent | `truestar kernel`: the candidate computes another function than the reference in exact arithmetic (every rounding taken as the identity), shown by an output element whose residues differ at a random point of a finite field (a witness): a wrong kernel even when every number is within the tolerance (a fault below dtype resolution, such as a scale of 1 + 2^-7 on one tile) |
| TS1571 | info | kernel_equivalent | `truestar kernel`: the candidate and the reference agree on every output element at a random point modulo a 31 bit prime: the same real function with probability at least 1 - d/P per element. Rounding is left to the tolerance check |
| TS1572 | info | kernel_equivalence_unknown | `truestar kernel`: exact equivalence was not decided, with the reason: values written by a custom kernel launch, an unmodeled op, outputs that differ only where a selection (max, clamp, abs) decides, data read back into Python, random numbers, or work beyond the size or time budget |

## CPU executor tiles (added 2026-11-29)

The CPU backend runs contractions and convolutions through shared tiled kernels with the same bits as the plain loop nests. The plain loop nests remain as `truestar.kernel.cpu_backend.TILE = False`, a test hook. From 0.3.1 a contraction keeps one float32 accumulator per output with one fused multiply add per product (docs/SEMANTICS.md); `TRUESTAR_CPU_ACC=float64` gives the 0.3.0 bits (CHANGELOG.md).

## Traced import (added 2026-12-01, import03)

| code | severity | name | meaning |
|---|---|---|---|
| TS1771 | error | traced_branch_not_recorded | A traced import checked the values the model reads into Python (its decisions) after the run: this input reads another value at the named line than every traced example did, so it would take a branch that was never recorded. Nothing is returned. |
| TS1772 | error | traced_float_read | While a model was traced for import, it read floating point tensor values into Python (item, float, tolist). A traced import checks every such read against the traced value, which a float differs from for nearly every input, so it is refused at import. |
| TS1773 | error | traced_tensor_unknown | While a model was traced for import, a tensor reached a call that is not an input, weight, buffer, module attribute or the result of a recorded call (a tensor held in a list or a cache, or returned inside an object the trace cannot follow), so the trace cannot tell whether it depends on the inputs. |
| TS1774 | error | traced_decisions_in_graph_capture | A traced import with decisions checks them on the host after every run, which a CUDA graph capture cannot hold. |
| TS1775 | error | traced_import_fixed_shapes | A traced import records every size as a number, so it has fixed input shapes: dynamic_shapes, or an example of other shapes, is refused. |

## Codes added 2026-12-01 (shapes03, export03, cp03 and others)

| code | severity | name | meaning |
|---|---|---|---|
| TS1760 | error | dynamic_bitwise_fallback_step | Bitwise equality with the static compile was asked for on a program with a step that runs the float64 reference fallback because of a symbolic dim; the static compile at a fixed size may run a kernel there, so the bits could differ. The step and its reason are named. |
| TS1780 | warning | deploy_onnx_decomposed | Structure the program has (attention, RMS norm, rotary embedding, linear attention, causal convolution) was written as its exact decomposition instead of ONNX's own op: the installed onnx or onnxruntime cannot write or run the opset that has it, or the runtime's kernel for it failed the check (versions and numbers are named). |
| TS1781 | error | deploy_onnx_opset_unavailable | The ONNX file's opset cannot be checked here: the installed onnx cannot write it or onnxruntime cannot load or run it; nothing was written. |
| TS1782 | warning | deploy_symbol_unchecked | A symbolic dim of the deployable file was not checked at a second size (it appears only inside a dim expression of an input, or no second size was asked or fits its range). |
| TS1783 | error | deploy_device_mismatch | The deployable file run on a real device (Qualcomm AI Hub) gave outputs outside the compute unit's bar against Truestar's float64 reference, or no outputs. |
| TS1784 | warning | deploy_device_fallback | Layers of the deployable file ran on another compute unit than the one asked for on the device (the runtime's CPU fallback); they are named with their op type. |
| TS1785 | info | deploy_device_verified | The deployable file ran on the device's requested compute unit with every output within that unit's bar against Truestar's float64 reference. |
| TS1791 | error | context_parallel_bad_layout | A context parallel layout cannot cut the sequence: seq must be a multiple of 2 * cp * block (two chunks per rank, whole tiles per chunk). |
| TS1792 | error | context_parallel_tree_not_aligned | The canonical weight gradient tree over tiles needs seq / block to be a power of two, so that every chunk is an aligned subtree; another count would make the sum depend on cp. |
| TS1793 | error | context_parallel_bad_option | A context parallel option is not one of its values: the fold order (canonical or arrival) or a Links call the group cannot make (cp = 1 sends no message). |
| TS1794 | error | context_parallel_rank_failed | A context parallel rank failed or did not finish in time; the message names the rank, the group size and the rank's error. The other ranks' results were not used. |

## Codes added 2026-12-01 (export03b 755d979f)

| code | severity | name | meaning |
|---|---|---|---|
| TS1786 | warning | deploy_runtime_only | The deployable file's own math could not be evaluated in float64 (the installed evaluator has no rule for one of its ops, named); it passed its runtime run only, so its status is runtime_only, not verified. |

## Device check codes (added 2026-12-01)

| code | severity | name | meaning |
|---|---|---|---|
| TS1787 | error | deploy_device_unknown | A device check named a compute unit Truestar does not run (the message lists the choices) or a device the AI Hub account does not have. |
| TS1788 | error | deploy_device_no_output | A device job finished without output data, so the deployable file could not be compared with the float64 reference on that device; the job's own message is shown. |

## `truestar roundmodel` documents (added 2026-12-05)

`truestar roundmodel model.py -o mlp.rounding.json --format agent` emits the same envelope with
`"command": "roundmodel"`. `status` is `ok` (exit 0: the rounding model, weights and inputs were
written and the independent evaluation equals the compiled CPU bits), `finding` (exit 1, TS1961: it
does not, nothing written) or `error` (exit 2: TS020, TS021, or TS1960 for an op without a published
rounding model, nothing written). Fields: `model` (name, file, dtype), `files` (rounding_model,
weights, inputs, absolute paths), `rounding_model` (schema, version, ops, target, verified_outputs,
verified_elements). `next_actions` kind: `evaluate_independently`, whose `command` runs the standard
library evaluator on the three files. The rounding model itself is its own versioned document
(`truestar.rounding_model` version 1, docs/ROUNDING_MODEL.md). Additive, so `schema_version` stays 1.

## Splice bisection and NaN provenance (added 2026-12-05)

`truestar splice A.tsrec [B.tsrec] --format agent` uses the same envelope with `command` set to
`splice`. Fields: `status` (`match`, `divergent`, `divergent_outside_layers`), `model`,
`recorded_a`, `recorded_b`, `comparison` (`noise_band` or `bitwise`), `band`, `layers` (`count`,
`names`), `replays`, `model_replays`, `layer_replays`, `expected_replays_one_culprit`,
`first_culprit` and `culprits` (`segment`, `layer`, `key`, `type`, `after`, `kind` = `layer`,
`glue`, `prefix`, `head` or `segment`, `observed`, `own_rel_err`, `own_differs`, `bracket`),
`blamed_op`, `op_repro` (`path`, `command`), `final_output`, `steps` (one per replay), `nonfinite`
(`reference`, `replayed`), `blame_source`, `codes`, `issues`, `notes`, `next_actions` (kinds
`confirm_op_repro`, `run_control`, `inspect_parent_code`, `drill_layer`, `inspect_source`).
`record` and `diff` documents gain a `nonfinite` field (the provenance record) and the next action
kind `inspect_nonfinite_origin`. Details: [DEBUGGER.md](DEBUGGER.md).

| code | severity | slug | meaning |
|---|---|---|---|
| TS2110 | error | splice_layer_divergence | splice bisection found a layer whose own computation diverges |
| TS2111 | error | splice_glue_divergence | the divergence begins between two splice points but not inside the layer there (parent code, before the first or after the last layer) |
| TS2112 | warning | splice_run_not_reproduced | the unspliced run here does not give run B's recorded output, or run B fed other inputs |
| TS2113 | error | splice_layers_invalid | no layer chain to splice: missing names, a layer that ran more than once, or a recording that lacks what splicing needs (exit 2) |
| TS2114 | warning | nonfinite_origin | the output holds NaN or Inf; the op that first made it from finite inputs is named |

## How refusals carry codes (added 2026-12-06)

Every refusal of the public API names a TS code in one of three ways, and `truestar.codes.ts_code_of(err)`
reads any of them:

* the exception's `code` attribute is the TS code (`FallbackNotAllowed.code == "TS2163"`,
  `ShapeError.code == "TS2172"`, `ExportError.code == "TS2180"` to `"TS2184"`); a raise can pass `code=` to name a
  more precise one (`UnsupportedOpError(msg, code="TS2169")`);
* the message names the code (`[TS021] --dynamic ...`);
* errors whose `code` is a slug (the native front end, DLPack, safetensors) carry the TS code in
  `ts_code` and in their `to_dict()`.

`str(err)` of a Truestar error ends with the fix of its code (`fix (TS2163): ...`, the row of
docs/ERRORS.md). `scripts/refusal_audit.py` reads the source and lists the raise sites of
ValueError, TypeError, RuntimeError, NotImplementedError and Truestar's own exception classes that
name no code (re raises, internal asserts and control flow classes caught inside Truestar are not
counted, nor raises caught in their own function). It reads a class in the file that defines it, so
two classes of one name (the IR's `IRError` and the kernel language's) are told apart. On 2026-12-06
the user facing modules (compiler, ir, export, frontend, cli.py, runtime, nn, interop) went from 670
uncoded sites to 56; quant (86), kernel (78), conform (63) and parallel (53) then joined them at 0,
with TS2210 to TS2214 and their families' codes, and the 56 went to 16 (TS2215, TS2216 and reused codes). Later that day recdiff (20), train (39), engines (27), portcheck.py (2), mcp_server.py (19) and intref (20) joined at 0 (TS2230, TS2231 and reused codes). tests/test_refusal_codes.py keeps the count for those
modules at or under a ceiling that only goes down.

`truestar export -o model.tstar` refusals carry a code on stderr (`error: TS2181: ...`, exit 1) and
as `ExportError.code` in Python ([EXPORT_TARGETS.md](EXPORT_TARGETS.md)).

| code | severity | slug | meaning |
|---|---|---|---|
| TS2180 | error | export_arguments_refused | the arguments to export do not fit the model (example call, dynamic dims, batch options); nothing written |
| TS2181 | error | export_capture_refused | torch.export or the importer could not capture the program (a tensor value branch, an op without a rule, random draws, training state) |
| TS2182 | error | export_verification_failed | the imported program disagrees with PyTorch in float64; nothing written |
| TS2183 | error | export_dim_specialized | a dim meant to stay symbolic was specialized; nothing written |
| TS2184 | error | export_write_mismatch | what was written is not what was verified (hash or bytes on disk) |
Dtype refusals of native functions and of quantization ([DTYPES.md](DTYPES.md)):

| code | severity | slug | meaning |
|---|---|---|---|
| TS2190 | error | native_dtype_unsupported | a Tensor[...] annotation or a cast, arange or random draw names a dtype native functions do not compute with (complex, uint16, uint32, uint64, quantized torch dtypes), or an imported model has a uint16, uint32 or uint64 input or weight |
| TS2191 | error | native_dtype_name_unknown | a dtype name Truestar does not know (f8, c64), refused instead of read as a symbolic dim |
| TS2192 | error | quant_weight_dtype_unsupported | quantize_weight was given a complex, integer or bool weight, or kvquant.quantize such a cache |
| TS2193 | error | multinomial_input_invalid | eager ops.multinomial was given weights, a seed or a sample count the compiled op refuses |

Refusals of the kernel language, quantized kernels, the conform writers and IR programs ([KERNEL_IR.md](KERNEL_IR.md), [QUANT.md](QUANT.md), [CONFORM.md](CONFORM.md), [IR.md](IR.md)):

| code | severity | slug | meaning |
|---|---|---|---|
| TS2210 | error | kernel_ir_invalid | a truestar.kernel kernel or graph is malformed (unknown op, operands that do not fit, an axis bound twice); refused when built |
| TS2211 | error | kernel_call_invalid | a compiled kernel was called with other inputs than it was compiled for (count, names, dtypes, shapes, devices, the checks flag buffer) |
| TS2212 | error | kernel_options_invalid | an unknown backend, compile option or check class, a launch config that does not fit, or an unreadable TRUESTAR_DECODE_FUSION or TRUESTAR_BUCKET_TILES value |
| TS2213 | error | quant_kernel_cannot_run | a quantized kernel cannot run as asked (no Triton or CUDA, another activation shape or dtype, an option it does not define); nothing runs in its place |
| TS2214 | error | tflite_build_failed | the .tflite writer cannot run (ai-edge-litert missing), a planted fault name is unknown, or a graph node has no writer |
| TS2215 | error | ir_program_invalid | an IR program is not well formed (a value defined twice or used before it is defined, an output never defined, a param without data) |
| TS2216 | error | ir_transform_unsupported | grad, pushforward, batched or a lowering has no rule for the named op or setting |
| TS2230 | error | train_options_unsupported | build_train_step got options it does not combine yet (bfloat16_sr weights with param_group, data_parallel or clip_grad_norm; weight_copies without float32 master weights) |
| TS2231 | error | train_distributed_not_initialized | a data parallel training step ran all_reduce without a torch.distributed process group |
| TS2232 | error | pytree_structure_mismatch | a structured input or output holds a type that cannot be a leaf or differs from the declared structure, naming the leaf path |
| TS2233 | error | rng_argument_invalid | a truestar.rng call got a key, distribution, dtype, parameter, shape or backend it does not take |
| TS2234 | error | decision_certificate_modified | a saved decision certificate was changed after it was written (digest mismatch); it is not loaded |
| TS2235 | error | verify_switch_invalid | `TRUESTAR_VERIFY_PROJECT` or `TRUESTAR_VERIFY_SAMPLE` holds a value the projection checks do not take |
| TS2236 | error | sim_peer_aborted | a simulated rank left its collective because another rank raised; the first error is raised with it |
| TS2240 | error | customop_path_mismatch | a custom op's fast path differs from the float64 reference interpreter of its program |
| TS2241 | error | customop_unregistrable | a native function cannot be registered or run as a torch op (the message says why) |
| TS2242 | error | certificate_invalid | the file given as a bit equality certificate is not one or holds no runs |
| TS2243 | error | changepack_seal_invalid | a change pack manifest's digest or signature does not verify (edited, wrong key or another scheme) |
| TS2270 | error | logit_bound_no_attention | truestar.logitbound found no attention layer it can read in the model |
| TS2271 | error | error_budget_unmet | truestar.errbudget found no format plan within the error budget on every batch set |
| TS2280 | error | function_bound_not_proven | the derivation of a round once function pair's bound could not prove one step (an exactness or range condition), raised as `truestar.kernel.pairbound.NotProven` (docs/ROUND_ONCE.md) |
| TS2281 | error | simulated_collective_mismatch | the all reduce schedule simulator found ranks asking for different collectives, or one the simulated communicator lacks, raised as `truestar.parallel.schedsim.CollectiveMismatch` (docs/PARALLEL.md) |
| TS2272 | error | tensor_dump_invalid | a tensor dump for firstdiff or prefixcheck has an unknown extension or lacks its logits or logprobs entry |
| TS2300 | error | live_twin_mismatch | the twin execution of a live checked call gave other output bits; under refuse nothing is returned |
| TS2301 | error | live_lane_fenced | a live check reached its strikes and refuses every call until reset() |
| TS2302 | error | live_inputs_mutated | the primary call of a live check changed its inputs; pass clone_inputs=True |
| TS2303 | error | live_tree_unsupported | a value in a live checked tree has no defined bits |
| TS2304 | warning | live_alarm | under on_mismatch=alarm a twin gave other bits; the primary result was returned |
| TS2305 | error | lockstep_mismatch | lockstep lanes gave different output digests at a step; names the agreeing groups |
| TS2306 | error | live_policy_invalid | a live check or lockstep setting is out of range |
| TS2310 | error | gemm_checksum_breach | `TRUESTAR_CHECKSUMS`: a GEMM output row or column sum differs from the sum computed from its operands by more than the derived tolerance; the result is not returned (docs/CHECKSUMS.md) |
| TS2311 | error | softmax_tripwire | `TRUESTAR_CHECKSUMS`: a softmax output row breaks an invariant every correct softmax keeps (a stray NaN, an infinite or negative value, a row sum off its bound) |
| TS2312 | error | layer_norm_tripwire | `TRUESTAR_CHECKSUMS`: a layer norm output element is further from the float64 recomputation than the derived bound, or is not finite |
| TS2313 | error | checksums_switch_invalid | `TRUESTAR_CHECKSUMS` is not off, gemm, tripwires or all, or is on while a CUDA graph is captured |
| TS2400 | error | kernelset_mismatch | this install's kernel set ID (its bit deciding code) is not the recorded one |
| TS2401 | error | bit_setting_refused | the strict kernel set gate found a bit affecting switch set to a non default value |
| TS2402 | error | unknown_setting_refused | the strict kernel set gate found a TRUESTAR_ name no switch table row knows |
| TS2470 | error | receipt_unreadable | `truestar receipt`: the file is not a PR receipt this Truestar reads (exit 2) |
| TS2471 | error | receipt_edited | `truestar receipt`: the receipt's hash is not its content's, the file was edited (exit 2) |
| TS2472 | error | receipt_rerun_differs | `truestar receipt verify`: the rerun's verdict or result is not the receipt's (exit 1) |
| TS2473 | error | receipt_input_changed | `truestar receipt verify`: an input file the receipt hashed changed or is missing; not rerun (exit 1) |
| TS2290 | error | dicom_unsupported | a DICOM file with compressed, color or other pixel data this path does not decode |
| TS2291 | error | dicom_invalid | the bytes are not a well formed DICOM file, or an image attribute is missing |
| TS2292 | error | medpath_bad_setting | a preprocessing or patch setting of the medical imaging path is out of range |
| TS2293 | error | medpath_nonfinite_score | a score read by a label, region or box decision is NaN or infinite |
| TS2340 | error | gguf_unreadable | a file given to the GGUF importer is not a readable little endian GGUF version 2 or 3 file |
| TS2341 | error | gguf_type_unsupported | a GGUF tensor type the importer does not dequantize (other IQ formats, F8_E4M3, integer types); every such tensor is listed |
| TS2342 | error | gguf_arch_unsupported | a GGUF architecture or setting with no native import; every problem is listed |
| TS2343 | error | mlx_quant_unsupported | an MLX quantization mode, code width or group size that is not read, or an nvfp4 global scale |
| TS2344 | error | mlx_folder_unreadable | an MLX folder without config.json or weights, an .npz needing pickle, or an incomplete quantized layer |
| TS2345 | info | import_dequantized | a GGUF or MLX import dequantized weights to float64 before building the model |
| TS2346 | error | quant_scale_invalid | a GGUF or MLX block scale with no value (E8M0 255, E4M3 NaN, a signed NVFP4 scale) |
| TS2250 | error | import_model_assertion_failed | the model's own assertion is false on the constants it reads at import; torch raises it too |
| TS2251 | error | split_empty_selection_undefined | a selection of a program chain picked no rows and the rest of the model is not defined on none |
| TS2254 | error | split_count_fixed | a program chain stage holds the count it was traced with (the rest of the model ties it to another size) and the input keeps another count |
| TS2252 | error | import_random_unmatched | a random op cannot be given its keyed draw (decomposed draws differ, or no keyed form) |
| TS2253 | error | import_torch_version_unsupported | torch.export of this torch version fails on a construct of the model (vmap in forward on torch 2.8) |
| TS2260 | error | train_replay_mismatch | a replayed training step, snapshot or stored blob does not reproduce its recorded bits |
| TS2261 | error | record_path_unsafe | a record names a model file outside its own folder, or none; it is not run |
| TS2262 | error | train_check_random_unkeyed | a random op in a training mode check has no keyed draw, so backends would draw different masks |
| TS2263 | error | tolerance_reference_nondeterministic | two float64 runs of the function differ beyond rounding, so no tolerance is derived |
| TS2264 | error | derived_close_failed | assert_derived_close: the output is further off than a correct implementation can be |
| TS2265 | error | expert_parallel_rank_failed | an expert parallel step failed on a rank; every member raises with each rank's error |
## Attestations and training challenges (added 2026-12-05)

Signed in-toto statements in DSSE envelopes around changepack, evalcert and training challenge evidence, and sampled replay of recorded training steps (docs/ATTEST.md). `truestar attest verify` exits 1 on TS2120 to TS2123 and TS2128, 2 on TS2124.

Added 2026-12-06: `wrap` also takes bench results, bit certificates, bits records, kernel_diff
manifests (`--base` for the IDENTICAL or CHANGED verdict), selftest records and qualification kits;
`truestar attest provenance` writes a build record (SLSA build provenance v1 layout). The agent
document of `attest verify` gains `kind` for these (`benchrow`, `bitcert`, `bitsgate`, `kernelset`,
`selftest`, `qualkit`, `cirun`) and, for a bench result, `verdict` (QUOTABLE, PROVISIONAL or
UNCHECKED) and `verdict_recomputed`. `attest provenance --format agent`: `written`, `signed`,
`predicate_type`, `subject`, `builder`, `commit`; exit 2 (TS2125) when the recorded command fails.

| code | severity | name | meaning |
|---|---|---|---|
| TS2120 | error | attest_signature_invalid | No signature of the DSSE envelope verifies under the trusted Ed25519 key over the pre authentication encoding of its payload type and payload: the payload or payload type was edited, or another key signed it. |
| TS2121 | error | attest_wrong_payload_type | The envelope is validly signed but its payloadType is not application/vnd.in-toto+json, so its payload is not read as an in-toto statement. |
| TS2122 | error | attest_wrong_predicate_type | The signed payload is not an in-toto Statement v1, or its predicateType is not one of Truestar's (or not the one asked for). |
| TS2123 | error | attest_subject_mismatch | A subject file of the statement is missing under the root directory, has no sha256 digest, or its bytes hash to another sha256 than the statement says. |
| TS2124 | error | attest_malformed | The envelope, statement or key cannot be read: not JSON, missing fields, bad base64, a subject name that leaves the root directory, or a key that is not Ed25519 in a form attest reads. |
| TS2125 | error | attest_nothing_to_wrap | attest wrap was given a document that is not a changepack manifest, evalcert certificate or training challenge report, an artifact that is not a file or lies outside the root, or no subject at all; nothing was written. |
| TS2126 | error | challenge_step_failed | A training step a challenge selected did not replay to its recorded loss, gradient norm or state bits (or the rewind to it stopped at an earlier step that did not). |
| TS2127 | error | challenge_bad_request | A training challenge cannot be posed as asked: no recorded step, k above the step count without replacement, a miss target or bad fraction out of range, or a malformed journal head. |
| TS2128 | error | attest_predicate_inconsistent | The signed predicate's own evidence does not hold together: the changepack manifest fails its digest, the evalcert certificate_id does not match, or a challenge report's selected steps, verdict or miss probability are not what its journal head and parameters give. |
| TS2129 | error | challenge_journal_changed | The training journal's chained hash is not the head the prover committed: the record changed after the commitment, so the challenge is refused before any replay. |

## Projection check codes (added 2026-12-05)

| code | severity | name | meaning |
|---|---|---|---|
| TS2130 | error | projection_fault | A later call projection check (TRUESTAR_VERIFY=first+project) of a matmul or linear found a residual C r - A (B r) larger than any correct evaluation in the working precision can leave, summing in any order; the result was not returned (docs/GEMM_VERIFY.md). |
| TS2131 | error | recompute_digest_mismatch | On a later call under TRUESTAR_VERIFY=first+project, a value recomputed under recompute= has another digest than the stored value it replaces; the result was not returned. |

## Verifier bounds and declared ranges (added 2026-12-05)

`truestar bounds export|certify|slopes ... --format agent` and `truestar range ... --declare
RANGES.json --format agent` print one JSON document with the usual envelope (`schema_version`,
`tool`, `command` `bounds export`, `bounds certify`, `bounds slopes` or `range --declare`, `status`,
`exit_code`, `codes`, `issues`, `next_actions`), see docs/VERIFIER_BOUNDS.md:

* `bounds export`: `output` (the written file), `schema` (`truestar.rounding_model`),
  `model_schema_version`, `emulation`, `rule_checks` (counts per verdict), `replay` (`ran`,
  `elements`, `bit_equal`, `max_ulps`) and `steps` (ops, rule ids, formula per step).
* `bounds certify`: `eps`, `rows` (per centre: class, radius per model, widths per eps), `samples`,
  `outside`, `generic_outside`, `bit_exact_at_0` and `boundary` (near boundary points with the radius
  per model).
* `bounds slopes`: `results` (per claim and input kind: `Ks`, `errors`, `slope`, `exponent`,
  `within`, `over_bound`, `premise`).
* `range --declare`: `proof` (`status` proved or refused, `target`, `code`, `message`, `scope`,
  `op`, `value`, `module`, `source`, `bound`, `max`, `headroom_bits`, `declared`, `unproven`).

Exit codes follow the table above: 0 replayed, certified, within or proved; 1 a finding (TS2140,
TS2141, TS2144, TS2145, TS2147); 2 a usage error (TS020, TS021, TS2142, TS2143, TS2146).

## PR receipts (added 2026-12-08)

`--receipt PATH` on `check`, `certify`, `bits record`, `bits check` and `export` writes a PR receipt
(format `truestar.pr-receipt` version 1, docs/RECEIPTS.md) after the command ran; stdout and the
exit code are unchanged, so `--format agent` still prints one JSON document. `truestar receipt
verify RECEIPT --format agent` prints the envelope (`command` `receipt verify`, `status` ok or
divergent, `exit_code`, `codes`) with `receipt_status` (same, checked, inputs_changed or differs),
`argv`, `root`, `input_changes`, `verdict`, `result_changes`, `environment_changes`, `elapsed_s`
and `rerun_stderr`. Exit 0 the same (or `--no-rerun` and every input hash matches); 1 TS2472 or
TS2473; 2 TS2470 or TS2471. `truestar receipt render RECEIPT` prints Markdown for a pull request.

## Error certificates (added 2026-12-09)

`truestar certs check --format agent` prints one JSON document with the usual envelope (`command`
`certs check`, `status` ok or finding, `exit_code`, `issues`) and `certificates`: per certificate `id`,
`path`, `ok`, `points` (grid points checked), `failure` (`code`, `where`, `message`, `at`: the grid point),
`worst_ratio` (the largest proven coefficient over the code's), `worst_at`, `link`, `title`. See
docs/CERTIFICATES.md. Exit 0 every certificate checks, 1 one does not, 2 a usage error.

| code | severity | slug | meaning |
|---|---|---|---|
| TS221 | error | certificate_step_invalid | an error certificate's proof does not check: a step claims less than its rule gives, a side condition fails, or a step uses a fact that does not exist or does not fit the rule |
| TS222 | error | certificate_code_drift | the bound the code uses is below the bound a certificate proves at some grid point, or the code no longer has the bound the certificate is about |
| TS223 | error | certificate_malformed | a certificate file is not valid: not JSON, a wrong schema, an unknown rule, link or name, an expression that does not evaluate |

## Referee request log and verify (added 2026-12-09)

`truestar referee verify LOG --format agent` prints one JSON document with the usual envelope (`command`
`referee verify`, `status` ok, divergent or error, `exit_code`), `device`, `counts` (per status) and
`requests`: per request `request`, `status` (`agree`, `diverges`, `log_inconsistent`, `refused`), `op_index`
and `op` (the first op whose bits differ), `culprit` (`log`, `replay` or `both`), `rounds`,
`hashes_exchanged`, `replay_seconds`, `referee_seconds`, `detail` and `notes`. See docs/REFEREE.md. Exit 0
every request agrees, 1 one diverges or is not consistent with itself, 2 a usage error or a request that
cannot be replayed here.

| code | severity | slug | meaning |
|---|---|---|---|
| TS2600 | error | referee_log_refused | a request log cannot be read: another format or version, a malformed line, a program id that is not its spec's hash, a repeated request id, or a program no earlier line defines |
| TS2601 | error | referee_program_refused | a program spec is refused: unknown format, version or operation, a constant that is not a canonical hex float, a value read before it is written, or an op that is not one kernel |
| TS2740 | error | agentlog_refused | an agent log cannot be read, has another format or version, a malformed or out of order line, or the model file has no get_replay_model() (docs/REPLAY.md) |
| TS2741 | error | agentlog_contract_differs | the log was made under another kernel set ID, bit settings or Truestar version; refused before replay unless --compare-anyway |
| TS2742 | error | agentlog_model_differs | the replay model's weights, config, executor or dtype differ from the log; refused unless --compare-anyway |
| TS2743 | error | agentlog_tampered | a step's bytes do not match their sha256 or its chain hash is broken; the step is named (exit 1) |
| TS2744 | error | agentlog_reply_differs | a rerun model call gave other reply bytes; first divergent step, token index or element (exit 1) |
| TS2745 | error | agentlog_agent_diverged | on program replay the agent asked for another call than the log holds at that step |
| TS2746 | info | agentlog_reproduced | the log holds together and every rerun model call gave the logged bytes |
| TS2750 | info | eval_spread_zero | every eval pass at every batch size gave the same output bits; metric spread 0 |
| TS2751 | error | eval_spread_nonzero | eval passes differ; first moved sample with run and batch size, metric spread (exit 1) |
| TS2780 | error | numerics_bound_exceeded | `truestar attest numerics`: an output's relative error against float64 is above the bound, or an output could not be compared; the receipt is signed with verdict FAIL |
| TS2781 | error | mlbom_not_an_artifact | `truestar attest mlbom` or `spdx --emit` was given a file that is not a readable Truestar artifact |
| TS2782 | error | numerics_receipt_other_model | the numerics receipt verifies but names a model artifact with another sha256 |
| TS2783 | error | spdx_not_ai_document | not an SPDX 3.0.1 JSON-LD document nor an ai_AIPackage element, or no ai_AIPackage in it |
| TS2784 | error | spdx_aipackage_incomplete | an ai_AIPackage lacks a field the AI profile requires or holds a value of the wrong form |
| TS2760 | error | serve_receipt_unreadable | a serve receipt is not JSON, holds no receipt, names another schema, lacks a field or names an unknown condition |
| TS2761 | error | serve_receipt_edited | a serve receipt's digest is not the sha256 of its schema, conditions, identity and output |
| TS2762 | info | serve_receipts_same_bits | two receipts of one request have equal output bits; differing conditions listed with their BITS_SCOPE verdicts |
| TS2763 | error | serve_receipt_unexplained_difference | output bits differ although every differing condition is KEPT, or none differs |
| TS2764 | warning | serve_receipt_difference_outside_scope | output bits differ and conditions outside the measured scope are named as the explanation |
| TS2765 | error | serve_receipts_not_comparable | the receipts name different weights or requests |
| TS2766 | error | serve_receipt_unfinished | a receipt was asked for a request that has not finished, failed or was never submitted |
| TS2720 | warning | renamed_spelling | an old spelling was used (`--json PATH`, now `--json-out PATH`, or the old progress switch, now TRUESTAR_LOG); it works in this release and is removed in the next one |
| TS2721 | error | sandbox_refused | `truestar --sandbox` refused a network connection to another machine, a write outside the working directory or a GPU request |
| TS2722 | error | sandbox_timeout | the command ran past the `truestar --sandbox` wall clock cap (900 s unless `--sandbox=SECONDS`) and was stopped |
