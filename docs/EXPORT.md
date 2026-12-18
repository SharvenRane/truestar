# Export and run

`truestar export` turns a PyTorch model into a file that was checked before it was written. The
program is imported, run in float64 by Truestar's reference interpreter and compared with your
module on the example inputs and on a second batch size. If any check disagrees, nothing is
written. The `.tstar` artifact then runs with no model class, no source and no `torch.export`.
`--to` writes a deployable file (ONNX, LiteRT, Core ML, ExecuTorch) and runs it in its own
runtime before it keeps it. This page is the current guide. The dated measurements, the full
torchvision sweep and the design notes are in [history/EXPORT_LOG.md](history/EXPORT_LOG.md); the
step by step version is [tutorials/export.md](tutorials/export.md); the API is in
[api/truestar_export.md](api/truestar_export.md).

Every target with its tests and refusal codes: [EXPORT_TARGETS.md](EXPORT_TARGETS.md).

## Which path

Code: `src/truestar/ir/serialize.py` (file format), `src/truestar/export/` (exporter, native
exporter and runner), tests in `tests/test_export.py` and `tests/test_export_native.py`, scripts
`scripts/onnx_branch_compare.py` and `scripts/export_zoo.py`.

Two sources make the same `.tstar` file:

* a **native Truestar model** (`@truestar.native` over `truestar.nn` layers or `truestar.ops`),
  exported from its own IR with no torch.export (section "Native models", below);
* a **PyTorch module**, imported through torch.export (the rest of this page).

## Use: native models

```python
import torch
import truestar
from truestar import Tensor, nn
from truestar.export import export, load

net = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 5))

@truestar.native
def predict(p: net.spec, x: Tensor["B", 20]) -> Tensor["B", 5]:
    return net(p, x)

p = net.init(seed=0)                                        # or weights you trained
export(predict, (p, torch.randn(4, 20)), "model.tstar", weights=["p"])
out = load("model.tstar")(torch.randn(7, 20))[0]              # no layer classes, no weights file
```

```
truestar export native_model.py -o model.tstar --weights p    # get_model() returns the native function
truestar export native_model.py -o model.tstar --weights p --size T=none   # skip the second T check
```

## Use: PyTorch modules

```
truestar export model.py -o model.tstar     # model.py defines get_model() and get_inputs()
truestar run model.tstar inputs.safetensors -o outputs.safetensors
truestar run model.tstar --info             # signature, program hash, verification evidence
```

Exit codes of `truestar export`: 0 written, 1 refused (nothing written), 2 usage error.

Since 2026-11-24 the example call may use keyword arguments (`get_kwargs()` in the model file,
`kwargs=` in Python) and nested inputs and outputs, more dims may be symbolic, and models with
`torch.cond`, `while_loop` and `scan` export:

```
truestar export rnn_model.py -o rnn.tstar --static-batch --dynamic xs:0=T --dynamic xs:1=B --dynamic h0:0=B
```

```python
import torch
from torch._higher_order_ops.scan import scan
from truestar.export import export, load

class Gain(torch.nn.Module):
    def forward(self, batch, extras, *, scale):
        return {"y": batch["x"] * scale + extras[0], "n": batch["x"].sum(-1)}

class ScanRNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wx, self.wh = torch.nn.Parameter(torch.randn(4, 5)), torch.nn.Parameter(torch.randn(5, 5) * 0.4)

    def forward(self, xs, h0):                       # xs: [T, B, 4], a loop over T
        def step(h, x):
            h = torch.tanh(x @ self.wx + h @ self.wh)
            return h, h.clone()
        return scan(step, h0, xs)

model, rnn = Gain().eval(), ScanRNN().eval()
batch, extras, s = {"x": torch.randn(2, 3)}, [torch.randn(2, 3)], torch.full((2, 1), 2.0)
xs, h0 = torch.randn(6, 2, 4), torch.randn(2, 5)
res = export(model, (batch, extras), "m.tstar", kwargs={"scale": s})     # nested arguments and keywords
out = load("m.tstar")(batch, extras, scale=s)                             # the model's own output structure
res = export(rnn, (xs, h0), "rnn.tstar", dynamic_batch=False,
             dynamic_dims={"xs": {0: "T", 1: "B"}, "h0": {0: "B"}})    # each symbol verified at a second size
assert [c["name"] for c in res.evidence["checks"]] == ["example", "second_B", "second_T"]
```

Dims inside a nested argument are addressed by a dotted path (a dict key, a list or tuple index, a
dataclass or NamedTuple field), and a symbol may carry a range. A symbol used on several tensors is
one symbol, so a mask and the sequence it masks keep one length `T`:

```python
import torch
from truestar.export import export, load

class MaskedSum(torch.nn.Module):
    def forward(self, x, extras):
        return (x * extras["mask"].unsqueeze(-1)).sum(1)

model, x, mask = MaskedSum().eval(), torch.randn(2, 6, 4), torch.ones(2, 6)
res = export(model, (x, {"mask": mask}), "m.tstar",
             dynamic_dims={"x": {1: ("T", 2, 512)}, "extras.mask": {1: "T"}})   # T in [2, 512]
out = load("m.tstar")(torch.randn(3, 9, 4), {"mask": torch.ones(3, 9)})          # B = 3, T = 9
assert out.shape == (3, 4)
```

```
truestar export model.py -o m.tstar --dynamic x:1=T[2..512] --dynamic extras.mask:1=T
```

An example size outside the range, two different ranges for one symbol, a path that reaches no
tensor (the error lists the tensors there are) and a size 1 example dim (torch.export specializes it)
are refused with nothing written. The second size check picks a size inside the range.

## What export does

1. **Symbolic batch by default.** Dim 0 of every input tensor becomes the symbol `B` in `[1, inf]`
   (before 2026-11-24: `[1, 1024]`, a workaround for an importer crash on unbounded dims;
   `--max-batch` sets a bound, `--static-batch` freezes it). `dynamic_dims` (`--dynamic x:1=T`)
   makes more dims symbolic; each gets its own check at another size (`second_T`), so a length
   baked into the graph is caught like a batch size. A dim torch.export specializes is refused. An example batch of 1 is
   rejected because torch.export specializes size 1 dims, which would freeze the batch silently.
2. **Import** through the existing torch.export importer (docs/IR.md). Unknown ops are listed all at
   once with the user's source line.
3. **Serialize, then parse the bytes back.** Verification runs on the program parsed from the
   artifact bytes, not on the in memory import, so a serializer bug cannot hide.
4. **Verify against PyTorch in float64**, the IR reference interpreter against the user's module
   itself (not against the exported graph), on
   * the example inputs, and
   * a second batch of a different size (7 by default, `--second-batch`), built from the example
     rows in reverse order, cycled, with noise of 5% of the input std on float inputs. A batch size
     or a branch baked into the graph shows up here.

   The bar is a relative error of 1e-9 against each output's largest magnitude (measured agreement
   is about 1e-15). Any NaN or inf mismatch, shape mismatch or integer difference fails.
5. **Refuse or write.** If any check fails, `VerificationError` lists every check and nothing is
   written. If all pass, the same program bytes are written (atomically, temp file plus rename) with
   the evidence, and the written file is read back and compared byte for byte.

Evidence stored in the artifact under `metadata.truestar_export`: per check the input shapes,
dtypes, sha256 of the inputs, max abs and max relative error; the tolerance; the batch symbol and
range; the program hash it verified; torch, truestar and Python versions; UTC date.

## File format (versions 1, 2 and 3)

One file, no new dependencies, all integers little endian:

| Offset | Size | Field |
|---|---|---|
| 0 | 8 | magic `TRUESTAR` |
| 8 | 4 | u32 format version (1, 2 or 3) |
| 12 | 4 | u32 reserved, must be 0 |
| 16 | 8 | u64 header length H |
| 24 | H | header, UTF 8 JSON with sorted keys and no whitespace |
| | | zero padding to a multiple of 64 |
| | D | data section: raw little endian tensor bytes, each tensor 64 byte aligned |
| end minus 32 | 32 | sha256 of every byte before it |

Header: `format`, `format_version`, `program_hash`, `data_nbytes`, `program`, `metadata` (version 2 adds
`probes` and `program_nbytes`, below). The program
holds the symbols with their ranges, inputs and params with dtype and shape (symbolic dims as an
expression tree over `Add`, `Mul`, `Pow`, `Mod`, `floor`, `ceiling`, `Max`, `Min`, never through
`eval`), every node as op name, input names, attributes, output and source line, and the outputs.
Each param records its data's own dtype, shape, offset, byte length and sha256.

**Generic ops.** An attribute value is a tagged JSON value: `none`, `bool`, `int`, `float` (exact
hex string, so `-0.0`, inf and NaN survive), `str`, `list`, `tuple`, `dict`, `dtype`, `dim`
(symbolic expression), `value` (a reference to an SSA value), `program` (a nested program, for
control flow regions) and `tensor`. A new op whose attributes use these types serializes with no
code change; `test_new_ops_serialize_without_code_changes` writes an op the IR does not define and
reads it back. Anything else (a set, a `torch.device`, a `torch.Size`, an arbitrary object) raises
`SerializeError` naming the attribute, the op and the node. A new structural field on `Node` or
`Program` is also refused, so it can never be dropped silently; it needs a format version bump.

**Identity.** `program_hash` is the sha256 of the canonical program JSON plus the data section. It
excludes the metadata, so the same model exported twice (on different days, from different example
inputs) has the same program hash; the evidence differs. `dumps` of the same program gives the same
bytes, and reading then writing an artifact gives the same bytes. `semantic_hash` is the same hash
with each node's traced provenance (`activation.py:432 in forward: ...`) cleared: it names what the
program computes, so the same model imported under two torch releases has two program hashes and one
semantic hash (training checkpoints bind to it, docs/DATA.md).

**Versions.** Version 1 is the layout above. Version 2 adds device probes: `probes` lists
`{name, inputs, outputs}`, each tensor a `{dtype, shape, offset, nbytes, sha256}` reference into the data
section after the program's own data, and `program_nbytes` says where the program's data ends. The program
hash covers the program's data only, so a model exported before and after probes existed has one
hash. The writer uses the lowest version that holds the content: a file without probes is version 1,
byte for byte what the version 1 writer wrote, so an older truestar still reads it. The reader reads
every version from 1 to the newest it knows; a newer version says "upgrade truestar", version 0 or any
other is refused, never guessed at. `tests/data/artifacts/mlp_v1.tsx` (written before version 2
existed) and `mlp_v2.tsx` are committed, and `tests/test_export_device.py` loads both, rewrites both to the same
bytes and checks their program hashes agree. A format change that cannot keep those tests green needs a new
version, a new fixture and an old reader test. Version 3 (0.5) is version 2's layout, written only when the
program or a probe holds a float8 dtype (`f8e4m3fn`, `f8e5m2`, one byte per value), with `probes` empty when
there are none: a 0.4 reader refuses it by its version with "upgrade truestar", and every file without float8
keeps its version 1 or 2 bytes (`tests/test_dtypes.py::test_only_a_float8_artifact_is_format_version_3_and_a_0_4_reader_refuses_it`).

**Reading** checks, in order, and raises `ArtifactError` on the first failure: magic, format
version (a newer version says "upgrade truestar", an unknown one is never guessed at), reserved
field, file checksum (naming the damaged tensors when the header still parses), header format,
data length, op names (an op this truestar does not define is named), the program hash, param dtypes,
and finally `Program.verify()` (SSA order plus every shape rule).

## Device verification

An export proves the artifact against PyTorch once, on the exporting machine. Since version 2 the file
also carries a probe: the example input (its first two rows when the example is above 256 KiB with its
outputs and every input's dim 0 is the batch) and the float64 reference outputs. The loading machine can
check itself with nothing but the file:

```python
import torch
from truestar.export import export, load

export(torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.Tanh()).eval(), torch.randn(2, 8), "model.tstar")
r = load("model.tstar", executor="cpu", verify_device=True)      # raises DeviceVerificationError on a failure
print(r.device_report.to_text())
```

```
truestar run model.tstar --executor cuda --verify-device
```

Since 2026-12-09 the file stores one probe per size the export checked: the example, the second batch
and each named dim at its second size (`second_T`), each within 256 KiB (an extra probe that must be
sliced keeps 2 rows, or 3 when 2 rows would repeat the example's shapes) and 1 MiB together. The device
runs all of them, so a symbolic dim is checked on the device at two sizes, not one shape: an executor
right at the example's length and wrong at another passes one probe and fails the second
(`tests/test_export_dims_device.py`). Checks of the probes after the first are named with the probe and
its shapes (`[second_T [[3, 9, 4]]] ...`).

Checks, each named in the report:

1. the stored outputs against the float64 interpreter on this machine, at the export's own bar
   (`evidence["tolerance"]`, 1e-9 relative to the largest magnitude, measured agreement about 1e-15). It
   catches a damaged probe, another interpreter and a float64 library that disagrees;
2. for a compiled executor ("cpu", "cuda", the float16 forms), a call on the probe through the
   compiler's first call check against float64, which must have run and passed, plus the declared kinds
   and shapes and the same NaN, inf and integer values as the stored outputs. The value error against the
   stored outputs is reported. Its bar is the compiler's derived tolerance, not a constant of this module;
3. any other registered executor against the stored outputs at `device_tolerance=` (required).

Planted at 1e-8 (ten times the bar) in the stored outputs, check 1 fails on every executor; 1e-12 passes.
An executor that is 1e-5 off fails check 3 at a bar of 1e-6. A file with no probe (version 1, a
probe over the 256 KiB budget with no batch to slice, an export before 2026-11-29) says so and how to get
one: export it again. The export lists "no device probe stored" in its warnings. `verify_device` is off
by default because it compiles at load.

## Runner

`truestar.export.runner` loads the artifact and runs it through a named executor. The only
executor today is `reference`: the float64 IR reference interpreter, outputs cast to the declared
dtypes (`cast_outputs=False` keeps float64). The compiled executor plugs in with
`register_executor(name, fn)` without changing callers. Inputs are checked for count, exact dtype,
shape and symbol range before anything runs.

`test_artifact_runs_in_a_fresh_process_without_the_model_class` proves the standalone claim: the
model's source file is deleted, a fresh Python process blocks importing the model module and
torchvision, replaces `torch.export.export`, `torch.export.load` and `torch.jit.load` with functions
that raise, loads the artifact, runs batch 5 (exported at batch 2) and matches eager PyTorch.

## Native models (2026-11-29)

`export(fn, args, path, weights=[...])`, or `export_native` with the same arguments, takes a native
function and its example call. Nothing goes through torch.export: the program is the IR the native
front end already compiled for that call.

**What goes in the file.** The parameters named in `weights` (a parameter tree such as `p`, batch
norm state such as `s`, or separate tensors such as Llama's `embed`, `wq`, ...) become the
artifact's params, with the values of the example call. They must have fixed shapes. Every other
tensor parameter stays an input, in signature order, with its symbolic dims (`B`, `T`, a cache
capacity `S`). Static parameters are fixed at their example values. The call structure is stored,
so `load(path).call(...)` takes the same nested arguments (a KV cache dict, for example) and returns
the function's own output structure (a tuple, a dict).

**Checks**, all on the program parsed back from the artifact bytes. Any failure writes nothing.

1. *Bitwise against the native program.* On the example call, the artifact and the native
   function's program (weights as inputs) give identical outputs in the float64 reference.
2. *Float64 against the source.* The artifact in float64 against the function's Python source run
   eagerly in float64 through PyTorch. Layers run eagerly, and helper native functions called from
   the model run their source too (`frontend.function.source_mode`). The bar is 1e-9 relative per
   output; measured agreement is 1e-16 or better on every family below. It runs on the example and,
   for every symbolic dim of the inputs, at a second size of that dim (`second_B` is 7 by default,
   others the example size plus 3; `sizes={"T": 5}` picks one, `sizes={"T": None}` skips one, for
   example when positions are data and a resized position list would repeat entries). A custom
   float64 reference can be given as `reference_fn`.
3. *Compiled executors, optional.* `executors=["cpu"]` (or "cuda") compiles the artifact and the
   native program for that executor and requires identical bits on the example call; the compiled
   program's own first call check against float64 must pass too (`first_call_verified` in the
   evidence).

Branches are counted: the evidence lists how often each side of each `if` on tensor data ran, and
a side no check reached is a warning. Programs with random draws, or with state carried between
calls (a training step), are refused; export the forward function.

**Running.** `load(path)` uses the reference interpreter. With a compiled executor
(`load(path, executor="cpu")`), a native artifact compiles in its native form, the stored weights
fed back as inputs in the function's own input order (evidence `native_inputs`), so the outputs are
bit identical to the native function compiled with `CompiledExecutor` for the same device and dtype.
`fold_weights=True` compiles them as params instead; the compiler may then specialize on their
values (measured 11-29: a conv plus batch norm model gives other float32 bits, still verified on
its first call).

**Families covered by tests** (`tests/test_export_native.py`), each reloaded and compared bit for bit
with the native function at batch and length sizes other than the example:

| family | source | stored weights | inputs |
|---|---|---|---|
| MLP | `examples/nn_mlp.py`, `examples/quickstart.py`, `examples/switching/infer_native.py` | `p` | `x [B, 8]` |
| CNN with batch norm (inference) | `examples/nn_cnn.py` | `p`, `s` | `x [B, 1, 8, 8]` |
| GPT forward | `examples/nn_gpt.py` | `p` | `ids [B, T]`, `pos [T]` |
| GPT decode with KV cache | `examples/nn_gpt.py` | `p` | `ids`, `pos`, cache dict `[B, H, S, D]` |
| RNN with a loop and a data branch | `examples/native_function.py` | `wx`, `wh` (or none) | `x [B, T, 16]` |
| Llama decoder with a helper function | `examples/llama_kv_decode.py` | 12 keyword tensors | `ids`, `pos`, two caches |

Also tested: the compiled CPU executor bitwise with its first call verified (MLP and CNN), a run in
a fresh process with `truestar.nn`, the translator and `torch.export.export` blocked, a planted
error of 1e-8 relative refused with nothing written, a reference wrong only off the example batch
caught by `second_B`, and the refusals (unknown weight name, symbolic weight shape, random draws,
torch.export options given to a native function).

## Native front end programs: control flow in the file

Programs written with `@truestar.native` (docs/FRONTEND.md) carry real control flow: `cond` with
`then_branch` and `else_branch` regions, `loop` with a `body` region and a symbolic `trip_count`,
and nodes with several outputs (`extra_outputs`). These serialize through the same generic path:
regions are `program` attributes encoded recursively, extra outputs are stored next to the output,
and `trip_count` is a `dim` expression tree. Tests round trip a function with a data dependent
`if` that returns two values from its `cond`, and a loop over `T - 1` steps with a data dependent
`if` inside its body, compare the reference outputs bit for bit on both branches and at several
`T`, and run the saved loop program in a fresh process.

Symbolic expressions are stored as a tree of whitelisted sympy functions rather than as a string,
so loading a file never calls `eval` (sympy's string parser does). The printed form (`T - 1`) is
not stored; it is regenerated from the tree.

## Control flow and structured inputs (2026-11-24)

**Branches are verified on both sides.** `torch.cond` imports as an IR `cond` (docs/IR.md). Every
check records which side each `cond` took. A side no check takes is not left unverified: its IR
region runs on the operands that reached the `cond` and is compared, in float64, with torch's own
captured subgraph for that side. A disagreement refuses the export. The evidence holds the
coverage (`branches`: where, how often each side ran, the forced check and its error), and a
`cond` that never ran in any check is a warning. Real output (`Gate` returns
`torch.cond(x.mean() > 0, relu(lin(x)), -x * 0.5)`, exported from positive inputs only):

```
  batch symbol B in [1, inf]
  check example: shapes [[2, 3]], max rel error 0.00e+00 (bar 1e-09) PASS
  check second_batch: shapes [[7, 3]], max rel error 0.00e+00 (bar 1e-09) PASS
  branch cond (node %cond), t9.py:11 in forward: return torch.cond(x.mean() > 0, ...): then taken 2,
    else taken 0, else side never taken: checked against torch's branch, max rel error 0.00e+00
```

A permanent test breaks the reference `neg` (used only by the side never taken): the export is
refused naming that branch and nothing is written.

**Loops.** `while_loop` and `scan` import as IR `loop`; a scan RNN exports with a symbolic length
and batch (`f32[T, B, 4]`), checked at the example, at another `B` and at another `T` (0.7 s).

**Structured inputs and outputs.** Inputs may be tuples, lists, dicts, NamedTuples and dataclasses
of tensors, with keyword arguments; dataclasses are registered with torch.export by Truestar, the
user registers nothing. The input and output structures are stored in the evidence (`io`, plain
JSON, so a fresh process rebuilds them without importing user code: a NamedTuple or dataclass whose
module is not loaded comes back as a stand in with the same name and fields). `load(path)` called
with tensors in program order returns the flat list as before; called the way the model was
exported it returns the model's own structure (`Runner.call`). A mismatch names the leaf:
`batch.x: is torch.float64 but the artifact declares f32[B, 4]`, `scale: missing keyword argument
scale; unexpected keyword argument scal`, `extras: expected 2 items, got 1`. `None` entries in an
output stay `None`. `truestar run model.tstar inputs.safetensors` passes a dict in `inputs.safetensors` as keyword
arguments and prints each output by its path.

Tests: tests/test_export_structured.py.

## Python branches: truestar versus torch.onnx.export

`scripts/onnx_branch_compare.py` exports two small models with both ONNX exporters and with
truestar, then runs the ONNX files in onnxruntime (CPU) on inputs that take the other side of the
branch or use another batch size.

```python
import os
import tempfile

import torch
from truestar.export import export, load

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)).eval()
path = os.path.join(tempfile.mkdtemp(), "mlp.tstar")

res = export(model, torch.randn(4, 8), path)          # raises if anything disagrees
print(res.to_text())                                   # the checks, the batch symbol, the program hash
assert [c["name"] for c in res.evidence["checks"]] == ["example", "second_batch"]

run = load(path)                                       # no model class needed
for batch in (1, 4, 9):                                # dim 0 stays symbolic
    x = torch.randn(batch, 8)
    out = run(x)[0]
    assert out.shape == (batch, 3) and torch.allclose(out, model(x), atol=1e-5)
print(run.signature())
```

`truestar export` exit codes: 0 written, 1 refused (nothing written), 2 usage error.

| `export(...)` argument | CLI flag | default and meaning |
|---|---|---|
| `model`, `args` | `model.py` with `get_model()` and `get_inputs()` | the example call; a tensor or a tuple of arguments |
| `output` | `-o` | path to write; `None` runs every check and writes nothing |
| `kwargs` | `get_kwargs()` in the model file | keyword arguments of the example call |
| `dynamic_batch` | `--static-batch` turns it off | `True`: dim 0 of every input tensor is the symbol `B` |
| `max_batch` | `--max-batch` | `None`: no upper bound on `B` |
| `dynamic_dims` | `--dynamic x:1=T` (repeatable) | more symbolic dims, by top level argument name |
| `second_batch` | `--second-batch` | 7, or a nearby size inside the range |
| `tolerance` | `--tolerance` | `1e-9`, relative to each output's largest magnitude |
| `decompose` | `--decompose` | import the core ATen graph instead of the default one |
| `name` | none | the program name stored in the artifact |

## What export checks

1. The model is imported through `torch.export` and the importer (see [IR.md](IR.md)). Every op
   it cannot express is listed at once with your source line.
2. The program is serialized, then parsed back from those bytes. Verification runs on the parsed
   program, so a serializer bug cannot hide.
3. Float64 comparison of the IR reference with your module, on the example inputs and on a second
   batch: the example rows reversed and cycled, with noise of 5% of the input std on float inputs.
   Each symbol of `dynamic_dims` gets its own second size (`second_T` and so on). The bar is
   `tolerance`; NaN or inf mismatches, shape mismatches and integer differences fail.
4. If every check passes, the same bytes are written atomically and read back byte for byte, with
   the evidence in `metadata["truestar_export"]` (per check the shapes, input hashes and errors).

A weak check is reported, not hidden: when every output is zero, or the outputs do not depend on
the input row, `res.evidence["warnings"]` says so. A model that only works for some batch sizes
or branches on a tensor value is refused with the line named:

```python
import os
import tempfile

import torch
from truestar.export import ExportError, export


class ValueBranch(torch.nn.Module):
    def forward(self, x):
        if x.mean() > 0:                  # a Python branch on a value: torch.export bakes in one side
            return torch.relu(x)
        return -x


path = os.path.join(tempfile.mkdtemp(), "v.tstar")
try:
    export(ValueBranch(), torch.full((2, 3), 3.0), path)
except ExportError as e:
    print(str(e).splitlines()[0])
assert not os.path.exists(path)
```

`torch.onnx.export` writes a file for this model that is silently wrong on the other side (max
abs error 3 on the 2026-11-24 run); the comparison is in the history page. Also refused: an
example batch of 1 (torch.export specializes size 1 dims), a dim that torch.export specializes
although you made it symbolic, and a model that hard codes the batch.

## Control flow and structured inputs

`torch.cond` is imported as an IR `cond` and checked on both sides: a side no check takes runs on
the operands that reached the `cond` and is compared in float64 with torch's own captured branch
(`evidence["branches"]`). `while_loop` and `scan` import as an IR `loop` with a symbolic trip count.
Inputs and outputs may be tuples, lists, dicts, NamedTuples and dataclasses of tensors, plus
keyword arguments; `load(path)(...)` takes and returns the same structure.

```python
import os
import tempfile

import torch
from torch import nn
from truestar.export import export, load


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 3)

    def forward(self, batch, *, scale):
        h = torch.cond(batch["x"].mean() > 0, lambda t: torch.relu(self.lin(t)), lambda t: -t * 0.5,
                       (batch["x"],))
        return {"y": h * scale, "none": None}


torch.manual_seed(0)
m = Gate().eval()
path = os.path.join(tempfile.mkdtemp(), "gate.tstar")
x = torch.rand(2, 3) + 0.5                              # every check takes the then side
res = export(m, ({"x": x},), path, kwargs={"scale": torch.full((2, 1), 2.0)})
(b,) = res.evidence["branches"]
assert b["else_taken"] == 0 and b["other_side"]["passed"]  # the else side was checked against torch

run = load(path)
neg = -torch.rand(5, 3) - 0.5                           # the side the example never took
got = run({"x": neg}, scale=torch.full((5, 1), 2.0))
assert got["none"] is None
assert torch.allclose(got["y"], m({"x": neg}, scale=torch.full((5, 1), 2.0))["y"], atol=1e-5)
```

More symbolic dims: `dynamic_dims={"xs": {0: "T", 1: "B"}, "h0": {0: "B"}}` with
`dynamic_batch=False`, or `--dynamic xs:0=T --dynamic xs:1=B --dynamic h0:0=B`. A mismatch at run
time names the leaf, for example `batch.x: is torch.float64 but the artifact declares f32[B, 4]`.

## The runner

```python
import os
import tempfile

import torch
from truestar.export import export, load

torch.manual_seed(0)
m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Tanh()).eval()
path = os.path.join(tempfile.mkdtemp(), "m.tstar")
export(m, torch.randn(3, 4), path, max_batch=16)

run = load(path)                                       # executor="reference": float64 interpreter
print(run.signature(), run.program.name, run.evidence["tolerance"])
try:
    run(torch.randn(17, 4))                            # outside the range the artifact declares
except Exception as e:
    print(type(e).__name__)
```

`load(path, executor=..., cast_outputs=True)`. Executors: `reference` (default, float64, outputs
cast to the declared dtypes, CPU only and slow), `cpu`, `cuda`, `cpu:float16`, `cuda:float16` (the
compiled executor, see [COMPILER.md](COMPILER.md); `cpu` needs numba, TS022 when it is missing).
`truestar run model.tstar inputs.safetensors --executor cpu` does the same from the shell; a dict in
`inputs.safetensors` is passed as keyword arguments. Before anything runs the file is parsed and checked
(`ArtifactError` on a bad magic, an unknown version, a failed checksum or program hash), and the
inputs are checked for count, dtype, shape and symbol range (`IRError`).

## File format

One file, little endian: magic `TRUESTAR`, a u32 format version (1), a reserved u32 (0), a u64
header length, the JSON header (sorted keys), zero padding to 64 bytes, the data section with
every tensor 64 byte aligned, and a sha256 of everything before it as the last 32 bytes. The header
holds `program` (symbols with ranges, inputs, params, nodes, outputs), `program_hash` and
`metadata`. `program_hash` covers the program and the data but not the metadata, so exporting the
same model twice gives the same hash. Attributes use tagged JSON values (`int`, `float` as an exact
hex string, `dim`, `program` for nested regions, `tensor`, and so on); anything else raises
`SerializeError` naming the op and node. Symbolic expressions are stored as a tree, never as a
string that is evaluated. Checkpoints use the same container ([DATA.md](DATA.md)). The full table
is in [history/EXPORT_LOG.md](history/EXPORT_LOG.md#file-format-version-1).

## Deploy targets

```
truestar export model.py --to onnx -o model.onnx          # symbolic batch B, verified at batch 7 too; opset 17, 23 or 27
truestar export model.py --to litert -o model.tflite      # static shapes
truestar export model.py --to coreml -o model.mlpackage   # runtime check pending off a Mac
truestar export model.py --to executorch -o model.pte
truestar export model.py --to c -o model.c                # one C99 file, no Python needed to run it
truestar export model.py --to c -o model.c --dynamic input:1=T   # a named dim beyond the batch (onnx too)
truestar export model.py --to onnx -o m.onnx --runtime ort:cuda --force --json-out report.json
```

| target (`--to`) | extension | default runtime | other runtimes (`--runtime`) |
|---|---|---|---|
| `onnx` | `.onnx` | `ort:cpu` | `ort:cuda`, `ort:webgpu` |
| `litert` (alias `tflite`) | `.tflite` | `tflite:interp` | `tflite:ref`, `tflite:cpu`, `tflite:gpu`, `tflite:gpu-f32` |
| `coreml` (alias `mlpackage`) | `.mlpackage` | none off Apple devices | none |
| `executorch` (alias `pte`) | `.pte` | `pte:cpu` | none |
| `c` (alias `c99`) | `.c` | `c:cc` (the C compiler here) | none |

The other flags: `--samples` (inputs the file is checked on, default 4, the example first),
`--force` (write a file whose runtime check failed, TS1415), `--json-out` (the report as JSON). The
evidence is written next to the file as `<file>.truestar.json`. The optional packages must be
installed (`onnx` and `onnxruntime`, `ai-edge-litert`, `executorch`; TS022 otherwise). The `c` target
needs a C compiler instead (`cc`, `gcc`, `clang`, a versioned `gcc-13`, `TRUESTAR_CC`, or the `ziglang`
package); without one the file is written and its check is pending (TS1413).

```python
import os
import tempfile

import torch
from truestar.export.deploy import DeployError, export_to

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)).eval()
path = os.path.join(tempfile.mkdtemp(), "mlp.onnx")
try:
    r = export_to(model, torch.randn(4, 8), path, to="onnx")   # DeployError (.code) and no file on failure
except ImportError as e:                                       # onnx or onnxruntime not installed (TS022)
    print("skipped:", e)
except DeployError as e:
    print(e.code)
    raise
else:
    print(r.to_text())
    assert r.written and r.status == "verified" and os.path.exists(path)
```

What happens: the model is verified as for `.tstar` (a failure is TS1411); constants that do not
depend on the input are folded in float64; Truestar writes the format from its own IR (an op with
no exact form is refused naming the node and line, TS1412, never approximated); the written bytes
run in the runtime on the example, three more samples and, for ONNX with a symbolic batch, batch 7;
each output is judged against the float64 reference with the float32 threshold of `truestar check`
and the per element bound of [TOLERANCE.md](TOLERANCE.md). The file's own float64 math is checked
too (ONNX reference evaluator, Truestar's TFLite rules, the decoded Core ML program); ExecuTorch
has none, so only its runtime check judges. The report lists what the runtime actually ran.

| code | severity | meaning |
|---|---|---|
| TS1410 | info | written, and its outputs in its own runtime agree within the derived tolerance |
| TS1411 | error | the model could not be verified against PyTorch in float64; nothing written |
| TS1412 | error | an op or attribute has no exact lowering for the target; nothing written |
| TS1413 | warning | the runtime cannot run here (Core ML off macOS): written, runtime check pending |
| TS1414 | error | the runtime outputs miss the tolerance; refused |
| TS1415 | warning | written only because of `--force`; the evidence says `"verified": false` |
| TS1416 | warning | nodes ran off the requested delegate or provider (named with their op) |
| TS1417 | info | the runtime fused ops or ran lower precision; nothing to fix if the outputs pass |
| TS1418 | error | the file's own float64 math differs from the verified program; refused |
| TS1419 | error | usage: unknown target, wrong extension, a runtime of another format, nested or keyword inputs |

`truestar explain TS1414` prints the fix; the table of every code is [ERRORS.md](ERRORS.md).
Deploy exit codes: 0 written (verified, or runtime check pending), 1 refused, or written with
`--force` after a failed check, 2 usage error or a missing optional package.

### C: deploy without Python (2026-12-09)

`--to c` writes the verified program as one C99 file: every weight as an exact hexadecimal literal,
a C API, a probe and, under `-DTS_MAIN`, a command line program. It needs a C compiler and libm on
the machine that runs it, nothing else: no Python, no runtime library, no framework.

```
cc -O2 -std=c99 -ffp-contract=off -DTS_MAIN model.c -lm -o model
./model --self-check          # the stored probe, judged here against Truestar's float64 reference: exit 0 or 1
./model --info                # inputs and outputs with their ranks and dtypes
./model in.tsio out.tsio      # run on tensors in TSIO files
```

```c
int ts_output_dims(const int64_t *in_dims, int64_t *out_dims);   /* every input's dims, concatenated */
int ts_run(const int64_t *in_dims, const void *const *inputs, void *const *outputs);
const char *ts_error(void);   /* the message of the last nonzero code */
int ts_self_check(FILE *log);
```

```python
import os
import tempfile

import torch
from truestar.export.deploy import export_to

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4)).eval()
path = os.path.join(tempfile.mkdtemp(), "mlp.c")
r = export_to(model, torch.randn(4, 8), path, to="c")
print(r.to_text())               # verified in c:cc, or pending (TS1413) where no C compiler is installed
assert r.status in ("verified", "pending") and os.path.exists(path)
```

What is checked before the file is kept, as for the other targets: the file is compiled by the C
compiler here and run on the example, three more samples and every symbolic dim at a second size,
each output against Truestar's float64 reference with the float32 threshold and the per element
derived bound; then the same file is compiled with `-DTS_FLOAT64`, which turns float32 storage into
double, and that build's outputs are compared with the float64 interpreter (the conversion check: a
wrong lowering fails it, TS1418, nothing written). Every op computes its value in double and stores it
in the declared dtype, so an IEEE op on float32 gives the float32 result and a sum or a transcendental
is at least as accurate as a float32 run. No fast math; `-ffp-contract=off`.

Every symbolic dim stays symbolic: the file reads the symbols from the input dims, checks them against
their ranges and against every dim the program fixes, and sizes each buffer from them, so one file runs
any batch and any length in range (a symbol out of range or a wrong fixed dim returns code 1 with
`TS1412: ...` from `ts_error()`). An index out of range returns code 3 with `TS504: ...`; nothing reads
outside a buffer.

The probe (the example input, its float64 outputs, the bars and the per element bounds, within
256 KiB) makes `--self-check` the device verification of the deployed file on the machine that
compiled it, with nothing but the file. A changed reference value or a compiler that computes
something else fails it.

Ops (refused otherwise, naming the node, TS1412): elementwise math and comparisons with broadcasting,
`where`, `cast`, `clamp`, the activations (`relu`, `gelu` both forms, `silu`, `sigmoid`, `tanh`,
`hardswish`, ...), `sum`, `mean`, `amax`, `amin`, `any`, `vector_norm` (orders 1, 2, inf),
`softmax`, `log_softmax`, `matmul`, `linear`, `conv2d` (groups, stride, padding, dilation),
`batch_norm`, `layer_norm`, `rms_norm`, `attention` (causal, boolean or additive mask),
`max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d`, `reshape`, `permute`, `expand`, `select`, `slice`,
`cat`, `index_select`, one tensor `index`, `full`, `full_like`, `arange`, `triu`, `tril`. Dtypes:
float32, float64, int64, int32, bool (float16 and bfloat16 are refused). The loops are plain (no
tiling, no threads): it is the portable path, not the fast one.

TSIO, the tensor file of the command line (little endian): `TSIO0001`, u32 count, then per tensor u32
dtype code (0 float32, 1 float64, 2 int64, 3 int32, 4 bool as one byte), u32 rank, the dims as i64,
the data. `truestar.export.deploy.c_writer.write_tsio` and `read_tsio` write and read it.

Measured (the CPU test machine, Ubuntu 24.04, gcc 13, 2026-12-09, tests/test_export_c.py): an MLP, a CNN (conv with
groups and stride, batch norm, max pool, adaptive pool) and a causal attention block with a symbolic
batch and length verified, float64 build within 1e-12 of the interpreter, the attention file run at
(B, T) = (1, 2), (5, 11), (3, 64), sizes no check used, within 1e-5 of PyTorch.

### ONNX opsets, native programs, every symbolic dim (0.3)

`export_to(..., opset=None)` picks the opset that keeps the verified program's structure:

| opset (IR version) | written as one ONNX op | needs |
|---|---|---|
| 17 (IR 8) | nothing new: attention as MatMul and Softmax, RMS norm and rotary embedding as plain ops, linear attention as a time major `Scan` | onnx 1.12, any onnxruntime of the last years |
| 23 (IR 11) | `Attention` (`is_causal` when the mask is the square top left causal mask), `RMSNormalization`, `RotaryEmbedding` | onnx >= 1.18, onnxruntime that loads opset 23 (1.29 does) |
| 27 (IR 13) | also `LinearAttention` (rules `linear`, `gated`, `delta`, `gated_delta`, decay per head or per key channel, with or without a past state) and `CausalConvWithState` (the depthwise causal conv of Mamba and Gated DeltaNet layers) | onnx >= 1.22, onnxruntime >= 1.32 |

The structure is recognized in the IR, never guessed: an RMS norm is `w * x * rsqrt(mean(x * x) + eps)`
over trailing dims; a rotary embedding is `x * cos(cat(f, f)) + rotate_half(x) * sin(cat(f, f))`
(so the two halves of the table are equal); a causal mask is `le(arange row, arange column)` or its
folded constant, used as `is_causal` only when the score matrix is square (ONNX aligns a non square
causal mask bottom right, Truestar's is top left). The IR version is pinned to the one the onnx
release that introduced the opset wrote, so older runtimes load the file.

When the installed onnx cannot write the opset or onnxruntime cannot load it, the file is written
at the highest opset both support with exact decompositions (TS1780 names the versions); asking for
an opset explicitly that cannot be checked here is refused (TS1781). When the runtime's kernel for a
structure op fails the check, the same opset with the decomposition is written instead (TS1780
keeps the first attempt's numbers). The file's own math is evaluated in float64; for
`LinearAttention` (whose onnx 1.22 reference computes in float32) with a rule written from the ONNX
specification (`truestar.conform.onnx_ref64`), independent of Truestar's recurrence.

Every symbolic dim stays symbolic: reshape targets, expands, aranges and slice bounds read the dim
from the input that carries it (`Shape`) with the program's dim arithmetic (`B*T`, `T + 3`) as
integer ops. Each symbol is checked at a second size (`batch7`, `T9` in the report); one that
cannot be (it appears only inside a dim expression, or `sizes={"T": None}`) is named (TS1782).
PyTorch modules name more symbolic dims with `dynamic_dims={"x": {1: "T"}}`. Hugging Face
decoders take a symbolic sequence length this way (`export_to(lm, (ids,), "m.onnx", to="onnx",
dynamic_dims={"x": {1: ("T", 2, 64)}})`): while a dim beyond the batch is symbolic, transformers'
grouped KV head repeat is exported as the read of head `i // n_rep` it is documented to equal
(its expand and reshape leave torch.export an unprovable `Min(8*T, 16*T) == 8*T` guard), and
`diff` over a symbolic length (transformers' packed sequence check on the position ids) is two
reads by index. A static export keeps the program it always had. The mask transformers builds
stays a computed boolean mask (its packed sequence term cannot be proved all true for every T), so
such files use `Attention` with that mask rather than `is_causal`. A rotary table scaled by
exactly 1 (`attention_scaling` of plain rotary embeddings) is still `RotaryEmbedding`.

Native functions (`@truestar.native`) export to every target from their own IR with no
torch.export: `export_to(fn, (p, ids), "m.onnx", to="onnx", weights=["p"])`. The float32
calibration run is the function's source run eagerly through PyTorch. LiteRT, Core ML and
ExecuTorch files fix the symbols at the example's sizes (the report says so).

LiteRT writes the same families with static shapes: RMS norm, rotary embedding, causal attention,
SiLU MLPs, depthwise convolutions (`DEPTHWISE_CONV_2D`) and the linear attention recurrence.
`recurrence="loop"` (the default) writes the recurrence as one `WHILE` whose body is one step
(`GATHER` of step t, decay, delta correction, rank one update, readout, `DYNAMIC_UPDATE_SLICE` of
the step's output into a `FILL`ed result), so the file holds the same ops for every T;
`recurrence="unroll"` writes the T steps as plain ops (`PACK` on the time axis), a file that grows
with T. Both are the same float32 operations in the same order (the same errors), and the float64
check evaluates the `WHILE` body step by step. int64 inputs that are only gather indices (token
ids), compared with integer constants or reshaped on the way there are written as int32 (the note
says so; feed int32, and a value of 2^31 or more is refused).

On a Galaxy S24 NPU (Hexagon v75, Qualcomm AI Hub, 2026-12-01) the int32 embedding lookup runs on
the NPU (HF Llama: 116 of 116 layers, rel 1.06e-3, TS1785), while the `WHILE`, its step `GATHER`
and the `FILL` stay on the CPU (TS1784; Qwen3.5 rel 1.02e-3, Mamba2 1.79e-3). With
`recurrence="unroll"` every layer of those models ran on the NPU (Qwen3.5 343, Mamba2 406, rel
9.7e-4 and 1.8e-3, TS1785). Pick `unroll` for a phone NPU at a short fixed T, `loop` for file size.

`truestar.export.deploy.device.run_on_device(client, path, inputs, refs, output_names)` runs a
written `.tflite` as it is (no conversion job) on a Qualcomm AI Hub device per compute unit and
judges it against Truestar's float64 outputs (kept on the result as `r.example`): NPU and GPU runs
at the float16 bar, CPU runs at the float32 bar, and the per layer profile shows layers that fell
back to another unit.

| code | severity | meaning |
|---|---|---|
| TS1780 | warning | structure written as its exact decomposition (versions, or the failed kernel's numbers, named) |
| TS1781 | error | the asked ONNX opset cannot be written or run here; nothing written |
| TS1782 | warning | a symbolic dim was not checked at a second size |
| TS1786 | warning | the file's own math could not be evaluated in float64 (the evaluator lacks a rule for an op, named): status `runtime_only`, not `verified`, although its runtime run passed |
| TS1783 | error | on the device, outputs outside the compute unit's bar (or none) |
| TS1784 | warning | on the device, layers ran on another unit than the one asked (CPU fallback), named by op type |
| TS1785 | info | on the device, every output within the unit's bar and every layer on the asked unit |

## torchvision

Every torchvision classifier up to 100M parameters with random weights exports and round trips
through the runner: 63 of 63 models swept on 2026-11-24 and 2026-11-25 (torch 2.11, torchvision
0.26, CPU), worst float64 relative error 6.0e-15 (measured on those dates, not rerun for this page).
The list per family, the 17 models above 100M parameters that were not swept, and the two findings
that changed the exporter (zero initialized heads and input independent outputs now produce a
warning in the evidence) are in [history/EXPORT_LOG.md](history/EXPORT_LOG.md#torchvision-classifiers).
`scripts/export_zoo.py` reruns the sweep.

```python
import os
import tempfile

import torch
from truestar.export import export, load

try:
    import torchvision
except ImportError:
    torchvision = None

if torchvision is not None:
    torch.manual_seed(0)
    net = torchvision.models.resnet18(weights=None, num_classes=10).eval()
    path = os.path.join(tempfile.mkdtemp(), "resnet18.tstar")
    res = export(net, torch.randn(2, 3, 64, 64), path)
    x = torch.randn(3, 3, 64, 64)
    with torch.no_grad():
        want = net(x)
    assert torch.allclose(load(path)(x)[0], want, atol=1e-4)
```

## Limits

* The default execution is the float64 reference interpreter: correct, slow, CPU only. The artifact format is
  ready for a compiled executor. Since 2026-11-24 one exists: `load(path, executor="cuda")`
  (or `"cpu"`, `"cuda:float16"`, `"cpu:float16"`) runs the artifact through Truestar kernels,
  see docs/COMPILER.md.
* Structured outputs that are not tensors, `None`, tuples, lists, dicts, NamedTuples or dataclasses
  (a registered custom container other than a mapping with string keys) are refused. A Hugging
  Face style mapping output comes back as a dict.
* PyTorch modules: only dim 0 is symbolic automatically; other dims through `dynamic_dims` /
  `--dynamic`, by argument path (nested arguments included) with an optional range. A dim is never
  guessed: the caller names it. Native models keep every symbolic dim of their signature.
* Device probes are the sizes the export checked (the example, the second batch, each named dim at
  its second size). They show the device computes those right, not every shape; the first call check
  of a compiled executor still runs at each new shape.
* Native models export to deploy targets from their own IR (`export_to`, no torch.export); the
  `truestar export --to` command line still takes PyTorch modules. A symbol that appears only inside
  an expression of an input dim (`T - 1`) gets no second size check (TS1782). Random draws and
  training state are refused.
* `torch.map` and `associative_scan` are refused. A loop's trip count is not forced the way a
  branch side is, so a body is checked at the lengths the checks reach. The never taken side of a
  branch is compared with torch's captured subgraph, not the eager module.
* Outputs that are not tensors, `None` or a plain container (tuple, list, dict with string keys,
  NamedTuple, dataclass) are refused.
* Deploy targets take positional tensor inputs, refuse `cond`, `loop` and training programs, and
  refuse grouped convolutions other than depthwise for LiteRT. LiteRT, Core ML and ExecuTorch files
  have static shapes (a LiteRT linear attention is a WHILE loop by default, `recurrence="unroll"`
  writes the steps out and grows with T); ONNX
  keeps every symbolic dim, and the batch symbolic when the model allows it, else the batch is
  frozen with a note. Core ML int64 inputs become int32 in the file. ONNX linear attention is
  written for float32 recurrences only.
* Core ML runtime verification needs macOS with coremltools; elsewhere it stays pending (TS1413).
  ExecuTorch with the XNNPACK delegate is not offered; the ExecuTorch package must match the torch
  build. Details and the 2026-11-24 error table per model and target are in the history page.
* Artifacts are written and read on little endian hosts only.
