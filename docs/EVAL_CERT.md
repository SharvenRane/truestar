# Bit exact evaluation certificates: `truestar evalcert`

Written 2026-11-30.

The same weights on the same data give different benchmark scores on different backends, batch
sizes and GPUs, and papers rarely say which stack produced a number. A Truestar evaluation
certificate makes the score a function of the weights, the data and the harness only, with a stamp
anyone can recheck on their own GPU.

```
truestar evalcert run eval.py -o cert.json --batch-sizes 1,7,64
truestar evalcert check cert.json eval.py          # on another machine, another vendor
```

`eval.py` defines `get_model()` (an `nn.Module`) and `get_dataset()` returning `(inputs, labels)`
with the examples along dim 0, and optionally `score(outputs, labels)` returning a dict of floats
(outputs arrive as float64). The default score is top 1 accuracy and the mean negative log
likelihood of the label.

## What a certificate holds

* identity: sha256 of the harness file, the weights, the data; engine, mode and dtype; the
  Truestar version;
* result: sha256 of every output in example order, one short hash per example, the metrics;
* evidence: the batch sizes that gave identical bits (a certificate is written only when they all
  agree, unless `--allow-variant`), the largest error against a float64 CPU run, how many argmax
  decisions equal float64's, and the float64 metrics;
* environment (informational, not part of the identity): GPU name, torch, CUDA or ROCm version.

The model runs compiled by Truestar with `same_bits=True` on a GPU (the cross vendor mode,
[CROSS_VENDOR.md](CROSS_VENDOR.md)), so NVIDIA and AMD GPUs give the same bits; on a CPU it runs
with `deterministic=True` (mode `cpu_deterministic`, a different mode from the GPU one: `check`
says so). `check` reruns the harness and compares bit for bit: `REPRODUCED`, or the reasons
(different data or weights, different outputs with the first example that differs, different
metrics). `--engine eager` writes the same document from plain PyTorch for contrast. The MCP tool
`evalcert_check` runs the check.

A certificate is not signed. `check` recomputes `certificate_id` from the certificate's own
identity, outputs hash and metrics and reports an edited certificate, but anyone can write a new
consistent one: trust comes from rerunning the check, not from the file. Metrics compare bit for
bit, with a NaN metric equal to itself.

## Measured

CPU (tests/test_edge_tools.py): batch sizes 1, 3 and 8 give the same bits, the check reproduces,
and a changed input names its example (17 of 40).

GPUs, 2026-11-30, commit b654c13d: `examples/evalcert/encoder_eval.py` (512 sequences, a 16 class
classifier on the day one transformer encoder, labels near 0.9 accuracy), batch sizes 1, 7 and 64,
on the RTX 5060 Laptop (torch 2.11.0+cu128) and the Radeon 780M (torch 2.15.0+rocm10.2.0):

| run | outputs sha256 at batch 1 / 7 / 64 | accuracy | nll |
|---|---|---|---|
| Truestar `same_bits`, RTX 5060 (certificate) | b029c4dd / b029c4dd / b029c4dd | 0.8984375 | 2.044303606930586 |
| Truestar `same_bits`, Radeon 780M (`check`) | b029c4dd, REPRODUCED bit for bit | 0.8984375 | 2.044303606930586 |
| eager PyTorch, RTX 5060 | e217f58c / 2a338d30 / 276b31c1 | 0.8984375 | 2.0443035967628487 |
| eager PyTorch, Radeon 780M | d824cc15 / d824cc15 / d824cc15 | 0.8984375 | 2.0443036173302773 |
| float64 CPU | | 0.8984375 | 2.044303594255572 |

Eager PyTorch gives three different output bit patterns for the three batch sizes on the NVIDIA GPU
and a fourth on the AMD GPU; its nll differs from the 8th significant digit. The certificate made on
the NVIDIA GPU reproduces bit for bit on the AMD GPU. Every argmax equals float64's (512 of 512) in
every run, so accuracy agrees here; the difference shows in the continuous metric. Raw:
[data/edge/](data/edge/evalcert_rtx5060.json) (`evalcert_*.json`).

To hand a certificate to someone who checks signatures and not Truestar, sign it:
`truestar attest wrap cert.json --key signer --artifact eval.py` writes `cert.dsse.json`, an in-toto
statement whose subjects are the certificate and the harness by sha256 ([ATTEST.md](ATTEST.md)).

To state that repeated runs give spread exactly 0, or to name the first sample that moves, use
`evalcert spread` or `evalcert run --runs N`; `--agent-log` puts an agent log digest in the
certificate ([REPLAY.md](REPLAY.md)).
