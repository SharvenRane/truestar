# Signed releases, SBOM, run manifests and bit equality certificates

Written 2026-11-30. Status: PREPARED, not used. The release workflow is on a
branch; nothing here has been published. Turning it on needs the owner's steps below.

## What a release will carry

| artifact | what it proves | made by |
|---|---|---|
| wheel and sdist on PyPI with PEP 740 attestations | the files were built by this repository's `release.yml` at that tag, signed with Sigstore (no token exists to steal) | `pypa/gh-action-pypi-publish` v1.14.3 with Trusted Publishing, `attestations: true` |
| GitHub build provenance | the same for the dists, the SBOM and the certificate, checkable with `gh attestation verify FILE --repo SharvenRane/truestar` | `actions/attest-build-provenance` v4.2.2 |
| `truestar-sbom.cdx.json` | every package a fresh `pip install truestar` (CPU torch) brings, as CycloneDX 1.6 JSON | `cyclonedx-py environment` 9.0.1, `--output-reproducible` |
| `manifest.json` | the versions, kernel generator versions, switches and platform of the release check | `truestar manifest` |
| `bitcert-cpu.json` | the installed wheel's compiled CPU program gave the same bits on 3 runs, with its float64 receipt | `truestar certify` |

The EU Cyber Resilience Act asks manufacturers for a machine readable SBOM (SPDX or CycloneDX are
named as examples; reporting duties from 2026-09-11, full application 2027-12-11 per secondary
sources, market research round 2). Nothing in it requires bit equality; the manifest and
certificate answer the audit question "can an independent reviewer reconstruct this result".

## Measured (2026-11-30, 16 core Linux server, Python 3.12)

* SBOM of a fresh venv with the head wheel (0.2.1) and torch 2.15.0+cpu: 12 components (truestar
  0.2.1, torch, numpy, sympy and their dependencies), 2.6 s; two runs gave byte identical files
  (sha256 ac26dd87...), so the SBOM itself is reproducible.
* Action versions and commits read from GitHub on 2026-11-30: `pypa/gh-action-pypi-publish` v1.14.3
  = 7245906f (its `attestations` input defaults to true), `actions/attest-build-provenance` v4.2.2
  = 4d101475 (needs `id-token`, `attestations` and `artifact-metadata` write), `cyclonedx-bom` 9.0.1.

## Run manifest

```
truestar manifest data.safetensors -o manifest.json
```

or `truestar.manifest.run_manifest(files=..., tensors=..., programs=..., seed=...)`: schema
`truestar.manifest/1`, the environment (Truestar, git commit, Python, platform, torch, numpy, CUDA
runtime, cuDNN, driver, Triton, GPU, compute capability, SM count), the settings that change
kernels (tuning, verify mode, `CUBLAS_WORKSPACE_CONFIG`), every TRUESTAR_* switch that is set, the
kernel generator versions (`CODEGEN_VERSION`, CPU tile, tuner, `.tstar` format), the sha256 of each
input file (its path relative to the working folder and its sha256; same name files in other folders and identical files stay separate) and tensor, and the float64 receipt of each compiled program (verified on the first
call, largest error). `lm.info.load_check` from `from_pretrained` (docs/SAFE_LOADING.md) goes in
`extra=` and carries the weights' sha256.

## Bit equality certificate

```
truestar certify model.py --device cpu --runs 3 -o cert.json     # exit 0 same bits, 1 not (TS1990)
truestar certify model.py --device cpu --verify cert.json         # exit 0 same bits, 1 not, 2 refused (TS1991)
```

The certificate is a plain JSON file and is NOT signed: `--verify` recomputes the digest from the
runs and refuses an edited file (TS1991, exit 2) or runs that disagree (TS1990), and lists input
file and tensor hash changes, but only a release attestation (above) proves who wrote it.

`certify` imports `get_model()` and `get_inputs()`, compiles the program with `deterministic=True`,
runs it, and records the sha256 of every output's bytes per run. `--verify` reruns in a new
process and compares; it also lists every environment and kernel version change since the
certificate, since bits are claimed only for the same environment (docs/CROSS_CHIP.md says when
other GPUs match). In Python: `manifest.certify(fn, runs=3, programs=[cp])` and
`manifest.verify_certificate(cert, fn)`.

Tests (`tests/test_manifest.py`): one ulp in one input value changes the exact output (x * 2) and is caught (a sum may round it away:
the certificate judges outputs; input hash changes are listed separately), and
is caught; a recorded torch or kernel version change is listed; a compiled CPU model certifies on 3
runs and verifies from another process; an edited digest is refused with TS1991 (exit 2); the workflow file
pins every action to a commit, asks for `id-token: write`, attests, builds the SBOM and holds no
token.

## Model BOMs and numerics receipts

The release SBOM above lists the Python packages of an install; it says nothing about a model. For a
model a user ships as a `.tstar` file, three commands write the model side
([ATTEST.md](ATTEST.md#numerics-receipts)):

| file | what it states | made by |
|---|---|---|
| `MODEL.outputs.numerics.dsse.json` | signed receipt: these outputs came from this model file under this kernel set ID and Truestar version, and their worst relative error against float64 was within the bound (PASS) or not (FAIL) | `truestar attest numerics` |
| `MODEL.cdx.json` | CycloneDX 1.6 ML BOM: one `machine-learning-model` component with the file's `SHA-256`, input and output formats, the float64 error metrics and `truestar:` properties (verdict, bound, kernel set ID, contract version, receipt digest) | `truestar attest mlbom` |
| `MODEL.spdx.json` | SPDX 3.0.1 document with one `ai_AIPackage` holding the required fields, the error metric, the bound as the decision threshold, the receipt's predicate type and the check's limits | `truestar attest spdx --emit` |

The ML BOM holds no clock time, so writing it twice from the same file and receipt gives the same
bytes (`tests/test_attest_numerics.py`). `truestar attest spdx FILE` also reads an SPDX 3.0.1
document from elsewhere and lists the AI profile fields it fills and the required ones it lacks.

The release workflow does not write an ML BOM: a release ships the package, not a model file, so
there is no `.tstar` to describe.

## Owner steps before the first signed release (each needs his yes)

1. On pypi.org, project truestar, Publishing: add a trusted publisher: owner `SharvenRane`,
   repository `truestar`, workflow `release.yml`, environment `pypi`.
2. In the GitHub repository settings: create the environment `pypi` (it names the environment the trusted
   publisher expects). It has no required reviewer: once the tag is pushed, the upload runs as soon as build,
   sbom and attest pass, with no click, so the tag push is the point of no return. Do this before the workflow
   is ever pushed.
3. Merge `release.yml` into the public repository with the release commit, then push the tag
   `vX.Y.Z`. The trigger takes strict semver tags only (`v[0-9]+.[0-9]+.[0-9]+`; a tag like `vtest`
   runs nothing), once per tag; nothing runs by hand.
4. After it finishes: `gh attestation verify truestar-X.Y.Z-py3-none-any.whl --repo SharvenRane/truestar`
   and check the PyPI file page shows the attestation.

Until then releases go out as 0.2.0 and 0.2.1 did (built and checked locally, uploaded by hand).
