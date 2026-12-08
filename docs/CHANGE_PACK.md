# Upgrade without revalidation (`truestar.changepack`)

Written 2026-11-30. Code: `src/truestar/changepack/`; tests
`tests/test_changepack.py`.

Regulated ML (medical device change control plans, EU AI Act Article 15, bank model risk) asks for
characterization of a model before and after every change and a criterion for reverting. When the
change is to the software stack and not to the model (a driver, CUDA, torch, Truestar or GPU
upgrade), Truestar can make that evidence exact.

```python
from truestar import changepack as cp
before = cp.manifest(model, batches, name="stack A", key=key, outputs_path="before.safetensors")
cp.save(before, "before.json")
# upgrade
after = cp.manifest(model, batches, name="stack B", key=key, outputs_path="after.safetensors")
cp.save(after, "after.json")
```

```
python -m truestar.changepack compare before.json after.json --key key.txt --md report.md
```

A manifest holds the environment (`truestar.fingerprint.environment` plus threads and determinism
flags), a hash of every weight, of every input and output, and per output its distance from the
float64 answer over Truestar's derived per element bound (`tolerance.close_report`), sealed with a
sha256 digest and an HMAC (or Ed25519 when `cryptography` is installed and an `ed25519:` key is
given). Weights: an `nn.Module`'s parameters and buffers; any other callable needs `weights=` (the module or
a dict of every tensor it computes with), since weights read from globals, defaults or closures
cannot be found reliably. `reference=` names the intended float64 function when the deployed callable is not the
module itself.

| verdict | meaning | exit code |
|---|---|---|
| IDENTICAL | same weights, same inputs, every output has the same bits | 0 |
| BOUNDED | some bits changed, every output of both runs within its derived float64 bound: rounding, with the change size in ulps at the output's RMS | 0 |
| REVALIDATE | an output beyond its bound, or a manifest that fails its seal | 1 |
| (no key, no trusted public key) | REVALIDATE with status unsigned: nothing shows who wrote the manifests; `--integrity-only` checks digests only and says so | 1 |
| MODEL_CHANGED, INPUTS_CHANGED | not an environment only change: this pack does not apply | 1 |

The Markdown report has the sections a change control file needs: what changed, what did not,
before and after characterization per output, and the revert criterion's result.

Proof (tests): a reordered sum (a correct kernel of another library) changes bits and is BOUNDED; a
kernel off by 1e-5 relative (about 10x the float32 rounding of the dot) also changes bits and is
REVALIDATE. A hash diff alone cannot tell the two apart; the float64 bound can. An edited manifest
fails its digest; a wrong HMAC key fails; an edited Ed25519 manifest fails.

Outside verification: `truestar attest wrap before.json --key signer --artifact weights.pt` signs a
manifest (and, with `--report`, the compare verdict) as an in-toto statement in a DSSE envelope
that securesystemslib and cosign verify ([ATTEST.md](ATTEST.md)).

Caveat: regulators do not require bit identity. This cuts the cost of showing a stack change is
harmless; it is not a compliance claim.
