# Truestar for coding agents

Truestar is a deterministic ML compiler and runtime. Write models as native code
(`@truestar.native`), compile them (every compiled program is checked against float64 on its first
call), train, certify that runs give the same bits, export a `.tstar` artifact and run it. It also
checks imported models (PyTorch, ONNX, GGUF) and kernels against float64 and names the layer and op
that change.

## Contract, every command

* Add `--format agent` (or set `TRUESTAR_FORMAT=agent` once): stdout holds exactly one JSON document,
  even on errors. `schema_version` is 1 and only changes when a field is removed or changes meaning;
  ignore fields you do not know.
* Act on `next_actions` in order: each has `kind`, `description`, `command` (shell, or null) and
  sometimes `file` and `line`. Schema: [docs/AGENT_INTERFACE.md](docs/AGENT_INTERFACE.md).
* Exit 0 ok or match, 1 a finding, 2 usage error or refusal.
* Codes are stable (`TS010`). `truestar explain ts10` gives meaning and fix; `truestar codes --search
  shape` finds codes by text; `truestar codes` is the compact table (`--full` adds every field).
* Paths inside the working directory are printed relative (`TRUESTAR_PATHS=absolute` keeps them
  absolute).
* `truestar --version` prints the version; `truestar bugreport` writes the facts an issue needs.
* Without an install: `PYTHONPATH=src python -m truestar ...`.

## Write, compile and run native code

```python
import torch
import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor

ex = CompiledExecutor("cpu", "float32")  # without executor=, the float64 reference interpreter runs it

@truestar.native(executor=ex)
def mlp(x: Tensor["B", 16], w1: Tensor[16, 64], w2: Tensor[64, 4]) -> Tensor["B", 4]:
    return ops.tanh(x @ w1) @ w2

y = mlp(torch.randn(8, 16), torch.randn(16, 64), torch.randn(64, 4))
print(ex.programs[0].verified)  # True: the first call was checked against float64
```

CPU kernels need `pip install "truestar[cpu-kernels]"`; `CompiledExecutor("cuda", "float32")` uses
Triton on a GPU.

Shape errors are reported at the line with expected against actual and a code. Layers, training and
export: [docs/FRONTEND.md](docs/FRONTEND.md), [docs/TRAINING.md](docs/TRAINING.md),
[docs/EXPORT.md](docs/EXPORT.md).

| task | command |
|---|---|
| export a native model to a verified artifact | `truestar export model.py -o model.tstar --weights p` (`get_model()` returns the native function) |
| run an artifact, no model code needed | `truestar run model.tstar inputs.safetensors -o outputs.safetensors` (`--info` shows signature and evidence) |
| certify identical bits across runs | `truestar certify model.py --device cpu --runs 3 -o cert.json`, later `--verify cert.json` ([docs/RELEASES.md](docs/RELEASES.md)) |
| fail CI when output bits change | `truestar bits record model.py -o BITS.json`, then `truestar bits check BITS.json` ([docs/BISECT.md](docs/BISECT.md)) |
| choose a precision per layer within a flip budget | `truestar compile model.py --precision auto --max-flips 0.1% --format agent` |
| serve an LLM whose answers ignore batching and caching | `truestar serve --check --device cuda --format agent` |

## Check an imported model or kernel

A model file defines `get_model()` (an `nn.Module`) and `get_inputs()` (a tensor or a tuple of
forward arguments); `get_kwargs()` is optional. Examples for every command are in `examples/`.

| question | command |
|---|---|
| does it give the float64 answer on every backend here | `truestar check model.py --format agent` (`--backends cpu,cuda`, `--no-repro`) |
| is the backward pass right | `truestar check model.py --backward --format agent` |
| what did an upgrade change | `truestar record model.py -o run.tsrec --format agent`, later `truestar diff run.tsrec --replay --format agent` |
| which layer diverges between two recorded runs | `truestar splice a.tsrec b.tsrec --backend cpu --format agent` |
| does a row depend on its batch | `truestar invariance model.py --format agent` |
| does a port compute the same model | `truestar port reference.py candidate.py --format agent` (`gguf:model.gguf` for llama.cpp) |
| where does it overflow in float16, bf16 or fp8 | `truestar range model.py --target fp16 --format agent` |
| is a kernel right on every input | `truestar kernel ref.py cand.py --format agent` |
| does a parallel layout compute the single device step | `truestar parallel model.py --layout tp=2,dp=2 --format agent` |
| does a deployed .onnx, .tflite, .pte or .tstar file compute the model | `truestar conform model.py model.onnx --format agent` |
| is signed evidence (changepack, evalcert, training challenge) from the trusted key, and are its files the attested ones | `truestar attest verify before.dsse.json --pubkey signer.pub --format agent` (written by `truestar attest wrap`; [docs/ATTEST.md](docs/ATTEST.md)) |

A check finding (TS010) comes with the blamed module, its source line, the ATen op and a `diagnosis`:
`ill_conditioned_formula` means no kernel is wrong and the user's math loses its digits (next action
`rewrite_formula`). The first commit or environment whose bits change: `truestar bisect`
([docs/BISECT.md](docs/BISECT.md)). A repro exits 1 when the divergence reproduces; run it once on the backend and once
with `cpu` (the control) before reporting a bug.

## MCP

`truestar mcp` serves MCP on stdio. Every tool returns the same JSON as its command, as
`structuredContent` and as text, and carries `annotations` (read only or not, destructive or not).
`isError` is true only when the tool could not run. Tools: `explain_code`, `list_backends`,
`check_model`, `grad_check`, `run_repro`, `port_check`, `invariance_check`, `record`, `diff`,
`export_model`, `verify_kernel`, `verify_foreign_kernel`, `first_divergence`, `bits_check`,
`migrate_check`, `evalcert_check`, `environment`, `compile_native`, `run_artifact`, `certify`,
`bisect`. Spec 2026-07-28 (stateless, `server/discover`, tasks extension) and the 2025 handshake;
progress, cancellation and resources: [docs/MCP_SERVER.md](docs/MCP_SERVER.md).

```json
{"mcpServers": {"truestar": {"command": "python", "args": ["-m", "truestar", "mcp"]}}}
```

## Rules for agents working in this repo

* Tests: `PYTHONPATH=src python -m pytest -q -p no:cacheprovider`; add `-m "not slow"` while iterating.
* A refactor that should not change any kernel: `PYTHONPATH=src python scripts/kernel_diff.py compare
  <base ref>` must print IDENTICAL.
* Every commit subject ends with a bits marker: ` [bits same]`, or ` [bits changed <digest>]` with the
  digest of `python scripts/bits_line.py digest` (the kernel_diff core set digest after the commit). It is
  not a trailer; commit messages here carry no trailers. CI (`.github/workflows/bits-line.yml`) checks the
  markers against the built digests of the base and the head. The digest is built only in the canonical
  environment (`pip install -r scripts/kernel_set_env.txt`, torch and torchvision from the PyTorch CPU
  index) over all programs of `scripts/kernel_set_programs.txt`; anywhere else `digest` refuses (exit 2),
  it never prints a digest of a smaller set. A commit that adds or removes a core program updates that list.
* Read docs/QUALITY_BAR.md before adding a feature: no false alarm, no silent fallback.
* Never put code, data or weights from a private source into this repo.
* Docs show only commands that run today; tests/test_examples.py runs every example.
