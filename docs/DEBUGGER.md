# Divergence debugger: splice bisection, one op repros, NaN and Inf provenance

Two runs of one model disagree: one per GPU vendor, a good and a bad build of a library, or an old
and a new torch. `truestar diff` ([RECORD_DIFF.md](RECORD_DIFF.md)) replays every module alone and
`truestar firstdiff` ([BISECT.md](BISECT.md)) names the earliest tensor that differs between two
dumps. This page adds three tools on top of the same recordings:

| command | Python | question |
|---|---|---|
| `truestar splice A.tsrec [B.tsrec]` | `truestar.recdiff.splice_bisect` | which layer's own computation diverges, found in about log2(L) replays of the model |
| (written by `splice`) `python op_repro.py [device]` | `truestar.recdiff.repro.write_splice_repro` | does that one op, alone, diverge from float64 math on this backend: a script to attach to an issue |
| `truestar record`, `truestar diff`, `truestar splice` (field `nonfinite`) | `truestar.recdiff.NonfiniteWatch` | which op made the NaN or Inf that reaches the output |

## Try it on CPU

`examples/splice_model.py` is a 24 layer chain, each layer a Linear and the inverse square root
unit `y * rsqrt(1 + y * y)`. Layer 13's weights are scaled by 100, so its rsqrt sees arguments
near 1e4 while every other layer's stay below 100. `examples/splice_bad_build` holds a
`sitecustomize.py` that stands in for a broken library build: float32 rsqrt on the CPU is off by
a factor of 1 + 2^-7 for arguments at or above 1024 (a range reduction bug), and every process
started with that folder on `PYTHONPATH` gets it, including the repro script.

```
truestar record examples/splice_model.py -o good.tsrec --backend cpu      # run A, good build
truestar splice good.tsrec --backend cpu                                  # exit 0: MATCH
PYTHONPATH=examples/splice_bad_build truestar splice good.tsrec --backend cpu
PYTHONPATH=examples/splice_bad_build python .truestar/repro/splice_layers.13_0/op_repro.py   # exit 1
python .truestar/repro/splice_layers.13_0/op_repro.py                      # exit 0: the control
```

(Without an install, prefix each command with `PYTHONPATH=src` and use `python -m truestar`; in the
bad build lines put both folders on the path, `PYTHONPATH=src:examples/splice_bad_build`.)

The bad build run prints:

```
Verdict: DIVERGENT: first culprit is layer layers.13 (ISRULayer)
  alone on run A's input: change 7.12e-03 (diverges)
  inside your code: examples/splice_model.py:21 (splice_model.ISRULayer)
  op: aten.rsqrt.default (op 5 of 6), change 9.21e-04 vs band 1.0e-04, against float64 math
  one op repro: .truestar/repro/splice_layers.13_0/op_repro.py
Final output change, unspliced: 1.33e-02 (max abs 1.85e-02)
Replays: 9 (8 model, 1 single layer); one culprit over 24 layers costs at most ceil(log2 24) + 4 = 9

   1 model splice none                 observe output                   differs (1.33e-02)
   2 model splice layers.23            observe output                   matches
   3 model splice layers.11            observe output                   differs (1.33e-02)
   4 model splice layers.17            observe output                   matches
   5 model splice layers.14            observe output                   matches
   6 model splice layers.12            observe output                   differs (1.33e-02)
   7 model splice layers.13            observe output                   matches
   8 layer splice none                 observe layers.13 alone          differs (7.12e-03)
   9 model splice none                 observe layers.12 output         matches

[TS2110] layer layers.13 (ISRULayer) diverges on its own: ...
```

Exit codes: 0 when the unspliced run gives run A's output, 1 when a culprit was found, 2 on a
usage error (a bad recording, missing layers, a missing backend). `--format agent` prints one JSON
document ([AGENT_INTERFACE.md](AGENT_INTERFACE.md)), `--format json` the full report, `--json-out
PATH` writes it as well.

## Splice bisection

Run A is a recording: every layer's output on the trusted side. Run B runs here (`--backend`, or
the device of run B's recording when it is given). One replay runs the model on run A's inputs,
replaces the output of layer k with the tensor run A recorded for it, and compares one observed
tensor with run A's:

    P(k) = the observed tensor still differs after splicing run A's output of layer k

Splicing at k erases everything that went wrong up to layer k, so P(k) is true only when the
divergence is made after layer k. The search holds a bracket, P(lo) true and P(hi) false, and
halves it until hi = lo + 1. Both ends are observed replays, so the claim "the divergence of the
observed tensor begins between layer hi - 1's output and layer hi's output" holds even when a
later layer hides part of the divergence. Layers after the culprit, which differ in every
unspliced run because they inherit its error, are never blamed: every replay that judged them had
the culprit spliced away.

Per culprit:

| replay | what | why |
|---|---|---|
| 1 | no splice, observe the model output | is there anything to find |
| 1 | splice at the last layer | does the divergence begin after the layers (a head) |
| at most ceil(log2 L) | the bisection | the bracket over L splice points |
| 1 | layer hi alone on run A's recorded input | the layer itself (TS2110), or the parent's code between layers (TS2111) |
| 1 | no splice, observe layer hi - 1's output | does anything diverge earlier |

So one culprit over L layers costs at most ceil(log2 L) + 4 replays (one less when the culprit is
layer 0). When the last row says "differs", the search repeats with layer hi - 1's output as the
observed tensor, so several culprits are all named and the earliest is reported as
`first_culprit`. `truestar diff --replay` runs every one of the L layers alone instead; splicing
needs run A's activations at the splice points and replays whole models, which is how a
divergence that a layer's parent code makes (TS2111) or one that only shows in the full run is
found.

Layers: by default the longest `nn.ModuleList` or `nn.Sequential` whose children each ran once in
run A; `--layers blocks` takes the children of another container, `--layers a,b,c` names them.
A layer that ran twice (a shared module) is refused with TS2113.

Comparison: by default the dtype noise band of `truestar diff` (float32: relative L2 change above
1e-4, or a NaN or Inf pattern change), which suits two vendors or two libraries. `--exact`
compares bits, for builds that promise the same bits (Truestar's `same_bits=True` kernels): a
change of 2^-22 in one layer's rsqrt passes the band and is found with `--exact`.

With run B's recording (`truestar splice a.tsrec b.tsrec`), its device is the default backend
and the unspliced run here is checked against run B's recorded output; when they differ (TS2112)
the result describes this environment, not run B.

### Measured (CPU, tests/test_debugger_splice.py and the sweep below)

A seeded broken rsqrt (`truestar.testing.OpFault` scales a float32 rsqrt output by 1 + 2^-7
when an argument is at or above 1024) reached by the one loud layer k, for every position k of
chains of 16, 24 and 32 layers, one search per position:

| L | positions | culprit and op named | replays (min, mean, max) | bound ceil(log2 L) + 4 | time per search |
|---|---|---|---|---|---|
| 16 | 16 | 16 | 7, 7.94, 8 | 8 | 0.10 s |
| 24 | 24 | 24 | 7, 8.63, 9 | 9 | 0.07 s |
| 32 | 32 | 32 | 8, 8.97, 9 | 9 | 0.08 s |

Two seeded layers (5 and 17 of 24) are both named, layer 5 as `first_culprit`. A fault in a tanh
the parent runs between layers 8 and 9 is reported as glue (TS2111) with no op repro; a fault in
the head after the last layer is reported as the head in 3 replays.

### Measured on a GPU (NVIDIA L4, torch 2.15.0+cu132, 2026-12-09, scripts/debugger_gpu_rows.py)

The same chains and the same seeded rsqrt fault, now on the GPU, in both directions: a CPU
recording spliced into a CUDA run whose rsqrt is broken, and a CUDA recording spliced into a CPU
run whose rsqrt is broken. Every position of every chain is named with its op, in the same
replays as on the CPU:

| record on | splice into | L | culprit and op named | replays (min, mean, max) | bound | time per search |
|---|---|---|---|---|---|---|
| cpu | cuda | 16 | 16 of 16 | 7, 7.94, 8 | 8 | 0.076 s |
| cpu | cuda | 24 | 24 of 24 | 7, 8.62, 9 | 9 | 0.105 s |
| cpu | cuda | 32 | 32 of 32 | 8, 8.97, 9 | 9 | 0.133 s |
| cuda | cpu | 16 | 16 of 16 | 7, 7.94, 8 | 8 | 0.051 s |
| cuda | cpu | 24 | 24 of 24 | 7, 8.62, 9 | 9 | 0.066 s |
| cuda | cpu | 32 | 32 of 32 | 8, 8.97, 9 | 9 | 0.083 s |

## One op repro

When the culprit is a layer, op drilldown runs inside it on run A's recorded input, as in
`truestar diff`: with an op trace in run A (`truestar record --ops layers.13`) each op is fed the
inputs it had in run A, else each op is compared with float64 math here. The op found is written
to `.truestar/repro/splice_<layer>/` (`--repro-dir`, `--no-repro`):

* `op_inputs.pt`: the op's inputs, in types `torch.load(weights_only=True)` reads, so the file is
  safe to open from an issue;
* `op_repro.py`: needs only PyTorch. It runs the op on the device in its own dtype and on the CPU
  in float64, both on the spot, and exits 1 when the relative error is above the band, 0 when it
  is not. `python op_repro.py cpu` runs it on the CPU. With an op trace in run A it also prints
  whether the bits equal run A's recorded output, and with `--exact` a bit change alone exits 1.

Run it on the divergent backend (exit 1) and in a known good environment, or with `cpu` for a GPU
backend (exit 0), before reporting. On the example: 9.2e-4 against float64 in the bad build,
4.0e-8 in the good one, band 1e-4.

## NaN and Inf provenance

Every recording now holds, per ATen op of the recorded run, a provenance bit: set when the op's
floating output holds a NaN or an Inf while every floating input it read was finite. The bit is
stored sparsely, in the header field `nonfinite`:

| field | meaning |
|---|---|
| `ops_checked` | ATen ops whose bit was computed |
| `origins` | the ops whose bit is set, in run order (up to 32 in full): `op`, `module` (the call key, such as `layers.9#0`), `path`, `op_index`, `kind` (`nan`, `inf`, `nan+inf`), counts, `shape`, `dtype`, `first_index`, `constant` |
| `origins_total` | every op whose bit is set |
| `output_nonfinite` | whether the model output holds a NaN or an Inf |
| `output_origins` | the origins whose values reach the output |
| `output_from_inputs` | a non finite value in the output came from the model's inputs, parameters or buffers |
| `named_origin` | the origin to blame: the earliest that reaches the output, preferring arithmetic over constants |

Non finite values are followed forward: each tensor holding them carries the set of origins it
descends from, so the NaN that ten later ops pass on still names the op that made it, and an
origin that a later `where` masks away (`where(x > 0, sqrt(x), 0)`) is listed but never blamed.
An op whose non finite output comes from a non finite constant argument (`masked_fill(mask, -inf)`
in attention, `full(-inf)`) is marked `constant`; it is named only when nothing else explains a
non finite output (a fully masked attention row). An in place op is judged on its inputs before
it ran. Traced ops (`--ops`) carry the same bit each, as `nonfinite_origin`.

Where it is shown:

* `truestar record`: a `[TS2114]` line and `recording.nonfinite` in the agent document;
* `truestar diff`: `nonfinite.recorded` and `nonfinite.current` (in replay mode the model runs
  once more here under the watch), a `NaN/Inf origin` line per side, TS2114, and the next action
  `inspect_nonfinite_origin`;
* `truestar splice`: `nonfinite.reference` (run A) and `nonfinite.replayed` (the unspliced run).

TS2114 is a warning and never changes an exit code; the module classes and the verdict do that.
Truestar's compiled programs already locate the step that made a NaN or an Inf (sentinels, codes
TS500 and TS501, [COMPILER.md](COMPILER.md)); this bit covers eager runs in the recordings.

On CPU (tests/test_debugger_provenance.py): an injected rsqrt that returns NaN for arguments at or
above 1024 in layer 9 of 16 is named as `aten.rsqrt.default` under `layers.9#0`, with one origin
in a run where every later op carries the NaN; diff of the clean recording against a replay with
the fault names the same op for the current run.

Python:

```python
import torch
from truestar.recdiff import NonfiniteWatch

class Sqrt(torch.nn.Module):
    def forward(self, h):
        return torch.sqrt(h)                       # NaN where h < 0

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 8), Sqrt(), torch.nn.Linear(8, 2))
x = torch.randn(4, 8)
with NonfiniteWatch(model) as w:
    model(x)
print(w.summary()["named_origin"])                 # aten.sqrt.default under module 1#0
```

### In the backward pass

A backward pass run inside the watch is followed too. Every ATen op the autograd engine runs
belongs to a backward node (`SqrtBackward0`); with `backward=True` the watch also notes, while the
forward runs, which forward op, module call and line of the user's code made each node. A
backward op that writes a NaN or an Inf while every gradient and saved value it read was finite
is a backward origin; `summary()["backward"]` holds them, and `named_origin` is the earliest
(the gradients after it descend from it).

```python
import torch
from truestar.recdiff.provenance import NonfiniteWatch, describe_backward

class AbsSqrt(torch.nn.Module):
    def forward(self, h):
        return torch.sqrt(torch.abs(h))

fc = torch.nn.Linear(8, 8)
torch.nn.init.zeros_(fc.weight), torch.nn.init.zeros_(fc.bias)   # sqrt(abs(0)): finite forward
model = torch.nn.Sequential(fc, AbsSqrt(), torch.nn.Linear(8, 2))
x, y = torch.randn(4, 8), torch.randn(4, 2)
loss_fn = torch.nn.functional.mse_loss
with NonfiniteWatch(model, backward=True) as w:
    loss_fn(model(x), y).backward()
print(describe_backward(w.summary()))              # aten.div.Tensor in SqrtBackward0 ... first Inf
```

| field of `backward` | meaning |
|---|---|
| `ops_checked` | ATen ops the backward pass ran |
| `origins` | backward origins in run order: `op`, `node`, `module` and `forward_op` and `source` (the forward call that made the node, with `backward=True`), `kind`, counts, `shape`, `first_index` |
| `grads_nonfinite` | parameters whose `.grad` holds a NaN or an Inf |
| `from_forward` | the forward output already holds one (the forward record names it) |
| `named_origin` | the backward origin to blame |
| `forward_origin` | when no backward op made them: the forward op whose non finite value the output does not hold but its backward reads |

Against `torch.autograd.detect_anomaly` on CPU (torch 2.15, `tests/test_debugger_provenance.py`):

* `sqrt(abs(fc(x)))` with a zeroed `fc` in layer 1 of 3: the forward is finite; sqrt's backward
  divides by 0 and makes an Inf, abs's backward turns it into NaN (`sgn(0) * Inf`). Anomaly mode
  checks NaN and reports `Function 'AbsBackward0' returned nan values`. The watch names
  `aten.div.Tensor in SqrtBackward0 (the backward of sqrt under layers.1#0 at <file>:<line>)`,
  an Inf from finite values.
* `where(h > 0, sqrt(h), 0)`: the output is finite, the gradient of `fc.weight` is NaN. Anomaly
  mode reports `SqrtBackward0`; the watch says no backward op made the NaN from finite values and
  names the forward `aten.sqrt.default` whose masked NaN the backward reads.
* Cost, an 8 block MLP (Linear 256, GELU, LayerNorm), batch 64, 2 threads, one training step:
  plain 3.5 ms, `detect_anomaly` 9.4 ms (2.7x), the watch with `backward=True` 16.4 ms (4.7x),
  on a shared 32 vCPU box (2026-12-06).

On CUDA (NVIDIA L4, torch 2.15.0+cu132, 2026-12-09, `tests/test_debugger_gpu.py`), the autograd
engine runs the backward pass on its own device thread; the tests check that it did, and that the
watch still sees every backward op there: the zeroed layer is named as `aten.div.Tensor` in
`SqrtBackward0` under `layers.1#0` at its line, the masked sqrt names the forward
`aten.sqrt.default`, a clean backward has no origin, and a float16 backward that overflows
(`exp(9)` times a seed of 1e4) is named in `ExpBackward0` while bfloat16 stays finite. The cost
on the L4, same 8 block MLP, one training step: plain 2.0 ms, `detect_anomaly` 10.5 ms (5.3x), the
watch with `backward=True` 24.0 ms (12.0x). It checks every op output on the GPU, which syncs per op.

`backward=True` adds a torch function mode for the forward, which some calls answer with other
ATen ops; it is off by default so recordings keep their op lists. Without it a backward origin is
still named by its node and op, without the forward module and line.

## Python API

```python
import torch
import truestar.recdiff as R

torch.manual_seed(0)
model = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU())
                              for _ in range(6)]).eval()
x = torch.randn(4, 16)
a = R.record(model, x, device="cpu")           # run A, on the trusted side
rep = R.splice_bisect(a, model, device="cpu")  # run B here
rep.first            # Culprit: layer, kind, own_rel_err, bracket
rep.replays          # replays used; rep.expected_replays is ceil(log2 L) + 4
rep.blamed_op        # the op inside the culprit layer
rep.to_text(); rep.to_agent()
```

`splice_bisect(a, model, device=None, layers=None, exact=False, b=None, repro_dir=None,
drill=True)`; `find_layers(model, a, spec)` returns the chain it would use.

## Codes

| code | severity | meaning |
|---|---|---|
| TS2110 | error | splice bisection found a layer whose own computation diverges |
| TS2111 | error | the divergence begins between two splice points but not inside the layer there |
| TS2112 | warning | the unspliced run here does not give run B's recorded output |
| TS2113 | error | no layer chain to splice (exit 2) |
| TS2114 | warning | the output holds NaN or Inf; the op that made it from finite inputs is named |

## Limits

* Run A must be a full recording for the single layer check and op drilldown; an outputs only
  recording still brackets the segment (kind `segment`).
* The search assumes one chain: layer k's output feeds what comes after it. Layers that run in
  parallel branches are bisected in call order, and the bracket still holds, but the culprit is
  the segment between two calls.
* A divergence that a later layer removes entirely (a ReLU that zeroes it) is not seen at the
  observed tensor, so it is not found; a bitwise `--exact` run sees more.
* Provenance follows tensors, not storage: an in place write into a view of a tensor holding a
  NaN is not followed back to the base tensor.
* In the backward pass, a forward recomputed by activation checkpointing runs inside a backward
  node and is counted as backward ops.
* Eager runs only. Measured on CPU and on CUDA (an NVIDIA L4); not run on ROCm (splicing a CUDA
  recording into a ROCm run is not measured).
