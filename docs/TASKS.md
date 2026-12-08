# How do I ...

One section per task: the commands, run on a CPU from the repository root with the files in
`examples/`, then the guide that explains the output and the API page behind it. Every command
block on this page runs in `tests/test_doc_shell_blocks.py`, in page order in one folder, and each
line must exit with the code it shows (0 unless an `# exit N` comment says otherwise; 1 is how a
check reports the finding an example is built to show). Without an install, run
`PYTHONPATH=src python -m truestar` where a line says `truestar`. Every flag of every command:
[CLI.md](CLI.md).

## Check a model on every backend

```sh
truestar check examples/check_model.py --backends cpu              # exit 1
python .truestar/repro/cpu_norm_0/repro.py                          # exit 1
```

The check blames `norm#0`, a layer norm whose variance formula cancels in float32, and writes a
plain PyTorch repro that exits 1 while the bug is there. Drop `--backends` to compare every
backend on the machine. Guide: [GETTING_STARTED.md](GETTING_STARTED.md#check-a-model); output
fields: [AGENT_INTERFACE.md](AGENT_INTERFACE.md); Python: `truestar.check` in
[api/truestar.md](api/truestar.md).

## Check the backward pass

```sh
truestar check examples/backward_model.py --backward --backends cpu   # exit 1
```

Gradients are compared module by module with float64 (`TS180` names the module whose own
backward is wrong). Guide: [GRAD_CHECK.md](GRAD_CHECK.md).

## See what an upgrade changed

```sh
truestar record examples/record_diff_model.py -o before.tsrec --backend cpu --ops all
truestar diff before.tsrec --replay
```

Record before the upgrade, replay after it. Here nothing was upgraded, so the verdict is
`IDENTICAL` and the exit code 0; after a change the diff names the module that owns it. Guide:
[RECORD_DIFF.md](RECORD_DIFF.md); API: [api/truestar_recdiff.md](api/truestar_recdiff.md).

## Find the layer a bad build broke

```sh
truestar record examples/splice_model.py -o good.tsrec --backend cpu
PYTHONPATH=examples/splice_bad_build truestar splice good.tsrec --backend cpu   # exit 1
```

`splice_bad_build` stands in for a broken library build. Splicing the good run's layer outputs
into the bad run names `layers.13` in 9 replays over 24 layers. Guide: [DEBUGGER.md](DEBUGGER.md).

## Check that a row does not depend on its batch

```sh
truestar invariance examples/invariance_model.py --backends cpu    # exit 1
```

Guide: [INVARIANCE.md](INVARIANCE.md); API: [api/truestar_invariance.md](api/truestar_invariance.md).

## Check that a port computes the same model

```sh
truestar port examples/port_reference.py examples/port_candidate.py   # exit 1
```

The candidate's norm differs from the reference's `RMSNorm` given the same inputs. Guide:
[PORT_CHECK.md](PORT_CHECK.md); other engines (llama.cpp, Flax, Keras):
[PORT_ENGINES.md](PORT_ENGINES.md); API: [api/truestar_portcheck.md](api/truestar_portcheck.md).

## Check a kernel on every input shape

```sh
truestar kernel examples/kernel_reference.py examples/kernel_candidate.py --device cpu   # exit 1
truestar verify examples/verify/relu_ref.py examples/verify/relu_identity.py           # exit 1
```

`kernel` sweeps shapes and values with derived tolerances (the candidate breaks at `d1=1025`);
`verify` puts the same judgement next to fixed tolerance protocols, which here pass a kernel
with a wrong element. Guides: [KERNEL_CHECK.md](KERNEL_CHECK.md), [VERIFY.md](VERIFY.md); API:
[api/truestar_kernelcheck.md](api/truestar_kernelcheck.md).

## Find where float16 overflows

```sh
truestar range examples/range_model.py --target fp16               # exit 1
```

It predicts the overflow on the CPU and verifies a remedy by emulation (`REMEDIED`). Guide:
[RANGE.md](RANGE.md); API: [api/truestar_rangecheck.md](api/truestar_rangecheck.md).

## Get the same bits run after run

```sh
truestar bits record examples/cpu_check.py -o BITS.json
truestar bits check BITS.json
truestar certify examples/cpu_check.py --device cpu --runs 3 -o cert.json
```

`bits check` exits 1 when a bit changed, so it gates CI; `certify` writes a certificate that
three runs gave the same bits. Guides: [BISECT.md](BISECT.md), [RELEASES.md](RELEASES.md).

## Export a model and run it without its code

```sh
truestar export examples/export_model.py -o small_cnn.tstar
python examples/export_model.py inputs.safetensors
truestar run small_cnn.tstar inputs.safetensors -o outputs.safetensors
truestar conform examples/export_model.py small_cnn.tstar
```

The export is checked in float64 at two batch sizes before it is written; `conform` runs the
written file in its runtime against the model. Guides: [EXPORT.md](EXPORT.md),
[CONFORM.md](CONFORM.md); API: [api/truestar_export.md](api/truestar_export.md),
[api/truestar_conform.md](api/truestar_conform.md).

## Load weights without running pickle code

```sh
python -c "import torch; torch.save({'w': torch.ones(3)}, 'old.pt')"
truestar convert-weights old.pt new.safetensors --allow-pickle
```

The pickle file is read once, on request, and written as safetensors with a float64 check.
Guide: [SAFE_LOADING.md](SAFE_LOADING.md); API:
[api/truestar_interop_safeload.md](api/truestar_interop_safeload.md).

## Profile a compiled step

```sh
truestar profile examples/export_model.py --device cpu --iters 5
```

Time per compiled step, mapped to IR ops and source lines. Guide: [PROFILE.md](PROFILE.md).

## Check a parallel layout

```sh
truestar parallel examples/parallel_model.py --layout tp=2,dp=2
```

Simulated ranks compute one training step under the layout and compare it with the single device
step. Guide: [PARALLEL.md](PARALLEL.md); API: [api/truestar_parallel.md](api/truestar_parallel.md).

## Explain a loss spike

```sh
python examples/spike_demo.py run_dir
truestar replay run_dir --step 45                                  # exit 1
```

The replay says the spike at step 45 is numerics: it vanishes in float64 from the same checkpoint
and batches. Guide: [SPIKES.md](SPIKES.md); API: [api/truestar_spikes.md](api/truestar_spikes.md).

## Serve an LLM whose answers do not change with batching

```sh
truestar serve --check --device cpu
```

The `tiny` preset (random weights, byte tokens, nothing downloaded) is checked bit for bit under
batching, prefix caching and chunked prefill. Guides: [SERVE.md](SERVE.md),
[tutorials/serve.md](tutorials/serve.md).

## Certify an evaluation score

```sh
truestar evalcert run examples/evalcert_mlp.py -o evalcert.json --device cpu --batch-sizes 1,3,8
```

Guide: [EVAL_CERT.md](EVAL_CERT.md).

## Sign evidence and check the signature

```sh
truestar attest keygen -o signer
truestar attest wrap evalcert.json --key signer --artifact examples/evalcert_mlp.py
truestar attest verify evalcert.dsse.json --pubkey signer.pub
```

`wrap` puts the certificate above (or a changepack manifest, or a training challenge) in a DSSE
envelope signed with Ed25519, its files named by sha256; `verify` checks the signature, the
subjects' hashes and the certificate's own digest. Guide: [ATTEST.md](ATTEST.md).

## Move a model between GPU vendors

```sh
truestar migrate-check record examples/migrate/encoder.py -o source.tsmig --device cpu
truestar migrate-check compare source.tsmig --device cpu
```

Record on the source machine, compare on the target; here both sides are this CPU. Guide:
[MIGRATE_CHECK.md](MIGRATE_CHECK.md).

## Look up an error code, probe special values

```sh
truestar explain TS010
truestar probe --specials --backends cpu --dtype float16
```

`explain` prints a code's meaning and fix ([ERRORS.md](ERRORS.md)); `probe --specials` runs NaN,
inf, subnormal, minus zero and cast cases on a backend against IEEE ([DEVICES.md](DEVICES.md)).

## Tasks that need a GPU

These have no CPU form; each guide shows the commands and real output.

| task | command | guide |
|---|---|---|
| same bits for compiled results on another GPU | `truestar fingerprint` | [CROSS_CHIP.md](CROSS_CHIP.md) |
| a precision per layer within a flip budget | `truestar compile --precision auto` | [PRECISION.md](PRECISION.md) |
| a verified fix for a blamed CUDA op | `truestar fix` | [FIX.md](FIX.md) |
| vLLM or SGLang against float64 and against itself | `truestar conform vllm` | [CONFORM_SERVING.md](CONFORM_SERVING.md) |
| one process per real GPU | `truestar parallel --ranks devices` | [PARALLEL.md](PARALLEL.md) |
