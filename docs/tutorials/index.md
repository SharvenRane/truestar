# Tutorials

One page per task. Each page is a script cut into steps: every Python block runs, top to bottom, as
one program on a CPU in `tests/test_tutorials.py`, which fails when a block breaks. Copy the blocks
in order into a file and it runs.

| page | you end with | CPU time |
|---|---|---|
| [First steps](first_steps.md) | install, a compiled and verified training step, an exported file, the file run without the model class | under a minute |
| [Clip, accumulate, schedule, resume](train_options.md) | clipping, accumulation, warmup and cosine, a resume equal bit for bit | under a minute |
| [Find the op behind a NaN](debug_step.md) | a planted non finite step, TS763 and its report | seconds |
| [Read a refused result](debug_mismatch.md) | a planted compiler bug refused, its op, shape, dtype, first divergent element and fix line | seconds |
| [Where time and error go](profile.md) | every step timed and its error against float64 shown as a share of its bar, as text and JSON | seconds |
| [Train a model](train.md) | a classifier trained by one compiled, float64 verified step program, a checkpoint, a resume that matches bit for bit | under a minute |
| [Fine tune with LoRA](finetune.md) | a small Llama style decoder with LoRA adapters trained, saved, merged and checked against float64 | under a minute |
| [A Hugging Face checkpoint](huggingface.md) | a checkpoint folder loaded as a native model, its logits checked against transformers, greedy decoding through a KV cache, LoRA fine tuning and a float64 checked merge | under a minute |
| [A quantized checkpoint](quantized.md) | a GPTQ folder written, loaded as quantized layers (no dequantized copy), checked against the float model of its own dequantized weights, and decoded | under a minute |
| [Load data](data.md) | batches that do not depend on workers or machine, rank sharding without overlap, a resume in the middle of an epoch | seconds |
| [Serve a model](serve.md) | the engine generating text in process, the same answer alone and in a batch, the HTTP server | under a minute |
| [Distributed training](distributed.md) | two processes training data parallel over gloo, bitwise equal to one process | under a minute |
| [Export and deploy](export.md) | a verified `.tstar` artifact, run in a fresh runner with no model class | under a minute |
| [Any shape, any branch](any_shape.md) | one handle that compiles new size ranges, new shapes and untraced Python branches on first use, each bit for bit its static compile | under a minute |

Before these: [FIRST_TEN_MINUTES.md](../FIRST_TEN_MINUTES.md) (install, check, same bits, a bad build traced to its layer). Coming
from PyTorch: [PORTING.md](../PORTING.md) maps each PyTorch idiom to its Truestar form. Every public
name is in the [API reference](../api/index.md); every error code and its fix is in
[ERRORS.md](../ERRORS.md).

Two habits that every page uses:

* `executor="cpu"` (or `"cuda"`) compiles a program; its first call is checked against Truestar's
  float64 reference, and a program that disagrees is refused, not returned. `step.verification()`
  reports the outcome.
* A raised error names a `TS` code and ends with a `fix` line; `truestar explain <code>` prints it
  again with the meaning.
