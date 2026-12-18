# Attestations and sampled training challenges (`truestar attest`)

Author: Sharven Rane. Written 2026-12-05, extended 2026-12-06 (more evidence, build records).
Code: `src/truestar/attest/`, `src/truestar/trainreplay/challenge.py`; tests `tests/test_attest.py`,
`tests/test_attest_evidence.py`, `tests/test_attest_stock.py`, `tests/test_attest_numerics.py`, `tests/test_challenge.py`.

[CHANGE_PACK.md](CHANGE_PACK.md) manifests and [EVAL_CERT.md](EVAL_CERT.md) certificates are
evidence Truestar can check. `truestar attest` puts that evidence in the carrier outside tools
verify: an in-toto Statement v1 inside a DSSE envelope, signed with Ed25519. The subjects of the
statement are files by sha256 (the manifest, weights, inputs, outputs); its predicate is the
manifest itself under a Truestar predicate type. For training runs recorded with
[TRAIN_REPLAY.md](TRAIN_REPLAY.md), a challenge replays k steps drawn from the journal's own hash
and states the chance that a wrong step escaped. The same carrier holds the rest of Truestar's
evidence (bench rows, bit certificates, bits records, kernel_diff digests, selftest records,
qualification kits; [More evidence](#more-evidence)) and the build record of a CI or release run
([Build records](#build-records)).

Every command on this page runs on a CPU.

## Sign and verify a changepack manifest

```python
import torch
from truestar import changepack as cp
torch.manual_seed(0)
model = torch.nn.Linear(16, 4).double()
torch.save(model.state_dict(), "weights.pt")
batches = [(torch.randn(8, 16, dtype=torch.float64),)]
cp.save(cp.manifest(model, batches, name="stack A", key=b"hmac key"), "before.json")
```

```
truestar attest keygen -o signer
truestar attest wrap before.json --key signer --artifact weights.pt --bundle before.sigstore.json
truestar attest verify before.dsse.json --pubkey signer.pub
```

`keygen` writes `signer` (`ed25519:<64 hex>`, mode 600, the form changepack's Ed25519 seal takes),
`signer.pub` (64 hex digits) and `signer.pub.pem` (SubjectPublicKeyInfo, the form stock verifiers
read). `wrap` writes `before.dsse.json`, one JSON line, so the same file is a valid `.intoto.jsonl`.
Subjects: the manifest file, the outputs file the manifest names when it sits beside it, and every
`--artifact`, each named relative to the manifest's directory (`--root` to change it). `--report`
adds a `python -m truestar.changepack compare --json-out` report, so the predicate carries the verdict
(IDENTICAL, BOUNDED, REVALIDATE). An HMAC key is refused for signing (TS2124): nobody outside could
verify it.

`verify` checks, in this order, and exits 1 with the code on the first failure:

| check | code |
|---|---|
| one signature verifies under the trusted key over the pre authentication encoding of payloadType and payload | TS2120 |
| payloadType is `application/vnd.in-toto+json` | TS2121 |
| `_type` is `https://in-toto.io/Statement/v1` and predicateType is a Truestar type (or the one `--predicate-type` names) | TS2122 |
| the predicate's manifest passes its own digest (changepack seal digest, evalcert `certificate_id`, challenge draw) | TS2128 |
| every subject file exists under the root and has the stated sha256 | TS2123 |

A malformed envelope, statement, subject name or key is TS2124 (exit 2). `--no-files` checks
signature and content without the artifacts. Python:

```python
from truestar import attest
env = attest.wrap("before.json", open("signer").read(), artifacts=["weights.pt"])
attest.save(env, "before.dsse.json")
statement = attest.verify("before.dsse.json", open("signer.pub").read())
```

Verification needs neither torch nor the `cryptography` package; signing uses `cryptography` when
it is installed and otherwise Truestar's own arithmetic from RFC 8032 section 5.1. Ed25519 is
deterministic, so both write the same 64 bytes (`tests/test_attest.py` checks the RFC 8032 section
7.1 vectors and the equality). The arithmetic path is not constant time: keep a signing key used
there off shared hosts.

## Sign an evaluation certificate

```
truestar evalcert run eval.py -o cert.json --device cpu --batch-sizes 1,7,64
truestar attest wrap cert.json --key signer --artifact eval.py
truestar attest verify cert.dsse.json --pubkey signer.pub.pem
```

The `eval.py` subject digest equals the certificate's `identity.harness_sha256`, so one sha256 names
the harness on both sides. A 64 example `eval.py` (`nn.Linear(5, 3)`) takes 33 s to certify on
this CPU, and under 1 s to wrap and verify.

## The format, field by field

Envelope (DSSE protocol v1): `payload` (the statement, base64), `payloadType`, `signatures` (a list
of `keyid` and `sig`, base64 of 64 bytes). The signature covers
`"DSSEv1" SP LEN(payloadType) SP payloadType SP LEN(payload) SP payload`, LEN being the byte length
in ASCII decimal; `attest.pae("http://example.com/HelloWorld", b"hello world")` gives
`DSSEv1 29 http://example.com/HelloWorld 11 hello world`, the DSSE spec's example. A verifier
accepts standard and URL safe base64. `keyid` is empty by default: DSSE leaves it an
unauthenticated hint, and cosign 3.1.6 drops a signature whose key id differs from the id it
computes for its key.

Statement (in-toto v1): `_type`, `subject` (`name`, `digest.sha256`), `predicateType`, `predicate`.
The predicate holds `kind`, `truestar_version`, `manifest` (the document, verbatim) and, with
`--report`, `report` and `verdict`. The predicate types, versioned, are:

### changepack v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#changepack-v1`: a manifest of
`truestar.changepack/1` (environment, weight hashes, input and output hashes, per output distance
from float64 over the derived bound).

### evalcert v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#evalcert-v1`: a
`truestar-eval-certificate` (identity, outputs hash, metrics, batch size evidence, float64 error).

### trainchallenge v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#trainchallenge-v1`: a
`truestar.trainchallenge/1` report (journal head, nonce, recorded steps, k, the draw, per step
results, the stated miss probability). Verification redraws the steps from the head and refuses a
report whose draw, verdict or probability differ (TS2128); when a `log.jsonl` is a subject, it must
chain to the report's head (TS2128).

## More evidence

`truestar attest wrap FILE` recognizes the kind of FILE; `verify` reports it as `kind`. Two of the
kinds below can be large, so their predicate holds a summary of the file, not the file: the file is
the first subject (named in the predicate's `evidence` field), and `verify` with the files present
recomputes the summary from it and refuses a difference (TS2128). The other kinds are carried
verbatim, like the changepack manifest.

| kind | document | carried | self consistency checked (TS2128 on failure) |
|---|---|---|---|
| `benchrow` | a result of `scripts/bench_run.py --result` (any JSON object holding benchspec environment records) | summary | commits, dirty tree, GPUs, clock lock, run nonces, environment count and the sha256 of the canonical document equal the subject file's; the verdict agrees with its reasons |
| `bitcert` | a `truestar certify` certificate (`truestar.bitcert/1`) | verbatim | the digest is the hash of its runs (or none when the runs differ) |
| `bitsgate` | a `truestar bits record` file (`BITS.json`) | verbatim | a fingerprint and an outputs list |
| `kernelset` | a `scripts/kernel_diff.py build` manifest | summary | the digest is recomputed from the manifest's programs and static kernels; with `--base`, the verdict IDENTICAL or CHANGED follows from the two digests |
| `selftest` | a `truestar selftest --record` file ([SELFTEST.md](SELFTEST.md)) | verbatim | its seal digest |
| `qualkit` | the `kit.json` of `truestar selftest --kit` ([QUALIFICATION.md](QUALIFICATION.md)) | verbatim | its seal digest |

### benchrow v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#benchrow-v1`. The predicate
holds `summary` and the verdict of the fair benchmark spec, `verdict` (QUOTABLE, PROVISIONAL or
UNCHECKED) with its `reasons`. `wrap` finds `scripts/benchspec.py` in the checkout above the result
file or the current directory (or `--benchspec PATH`) and runs its `validate`; with none found the
verdict is UNCHECKED. `verify` reports the signed verdict, and recomputes it when given
`--benchspec` (a different verdict or reason list is TS2128):

```
truestar attest wrap out/A1_compile_cold.json --key signer
truestar attest verify out/A1_compile_cold.dsse.json --pubkey signer.pub --benchspec scripts/benchspec.py
```

So a quoted benchmark row travels as one signed file whose subject digest pins the raw samples and
whose predicate says, checkably, whether the spec called it quotable. `tests/test_attest_evidence.py`
checks that the loaded validator gives the same verdict as `scripts/benchspec.py` imported directly
on every published row under `results/bench/`.

### bitcert v1, bitsgate v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#bitcert-v1` and `#bitsgate-v1`.
The bits proofs of [RELEASES.md](RELEASES.md) (`truestar certify`) and of the CI bits gate
([BISECT.md](BISECT.md), `truestar bits record`), verbatim. A certificate whose digest is not the
hash of its runs is refused before anything is signed.

### kernelset v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#kernelset-v1`. The kernel_diff
gate proves on a CPU that a change emits the same kernels; this carries that proof:

```
PYTHONPATH=src python scripts/kernel_diff.py build --out base.json        # on the base commit
PYTHONPATH=src python scripts/kernel_diff.py build --out head.json        # on the change
truestar attest wrap head.json --base base.json --key signer
truestar attest verify head.dsse.json --pubkey signer.pub
```

The summary holds the commit, dirty state, program set, torch and code generator versions, the
counts (programs, generated kernels, static kernels, programs that do not compile) and the digest,
recomputed by Truestar from the manifest: the hash of every program's plan with each kernel
replaced by its fingerprint, and of every static kernel. It is the same function as
`kernel_diff.digest` (a test compares them), so equal digests are the IDENTICAL verdict of
`kernel_diff.py diff`, with host launch code aside as there. A manifest whose stored digest is not
the digest of its content is refused. The predicate's `base` holds the base summary, and `verdict`
is IDENTICAL or CHANGED; a verdict that does not follow from the two digests is TS2128 even
without the files.

### selftest v1, qualkit v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#selftest-v1` and `#qualkit-v1`:
the sealed records of [SELFTEST.md](SELFTEST.md) and [QUALIFICATION.md](QUALIFICATION.md),
verbatim. Their own seal is a digest or an HMAC; the envelope adds a signature an outsider can
check with the public key.

```
truestar selftest --kit kit
truestar attest wrap kit/kit.json --key signer --artifact kit/selftest.json --artifact kit/requirements.md
```

## Build records

`truestar attest provenance` writes the build record of a CI or release run: which source,
command, builder and dependencies produced which files. Its layout is SLSA build provenance v1
(checked against slsa.dev/spec/v1.2/build-provenance on 2026-12-06), so the predicate type is that
format's own URI, `https://slsa.dev/provenance/v1`, and stock readers of the format take the file.
The build type is Truestar's, `https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#cirun-v1`:

| field | holds |
|---|---|
| `buildDefinition.externalParameters.command` | the command line, a list of strings |
| `buildDefinition.externalParameters.source` | `repository` (no credentials), `ref`, `commit`, `dirty` |
| `buildDefinition.externalParameters.workflow` | on GitHub Actions: workflow ref, event, runner OS and architecture |
| `buildDefinition.internalParameters` | Python, platform, machine, every `TRUESTAR_*` switch set, and `exit_status` when the command ran here |
| `buildDefinition.resolvedDependencies` | the source commit (`gitCommit`), each `--material` file by sha256, and the installed versions of truestar, torch, numpy, numba, llvmlite, triton and cryptography (`pkg:pypi/NAME@VERSION`) |
| `runDetails.builder` | `id`: `https://github.com/actions/runner/github-hosted` (or `self-hosted`) on GitHub Actions, `...ATTEST.md#builder-local` elsewhere; `version.truestar` |
| `runDetails.metadata` | `invocationId` (the Actions run and attempt URL), `startedOn`, `finishedOn` |

The subjects are the `--artifact` files by sha256. With `-- CMD`, the command runs first and its
start, end and exit status are recorded; a command that fails is not recorded as a build (TS2125,
exit 2, nothing written). Without `--key`, `--unsigned` writes the bare statement, to sign with
another tool:

```
truestar attest provenance --artifact dist/truestar-0.4.0-py3-none-any.whl --material pyproject.toml --key signer -o build.dsse.json -- python -m build
truestar attest verify build.dsse.json --pubkey signer.pub
```

`verify` checks the format's required fields (`buildType`, `externalParameters`, `builder.id`) and,
for Truestar's build type, that the command is a list of strings and the source commit is a
resolved dependency (TS2128 otherwise). The release workflow (`.github/workflows/release.yml`)
already attaches GitHub's own build provenance to the wheels; this command is for every other run
(a CI test run, a benchmark box, a local build) and is opt in.

## Numerics receipts

`truestar attest numerics` signs a receipt for one served output: these output bytes came from this
`.tstar` file, through this executor on this device, under this contract, and were checked against
the float64 reference interpreter on the same inputs with this bound.

```
truestar attest numerics model.tstar inputs.safetensors --bound 1e-5 --key signer
truestar attest verify model.outputs.numerics.dsse.json --pubkey signer.pub
```

It runs the artifact with `--executor` (default `reference`, the float64 interpreter cast to the
declared dtypes), writes the outputs (`--outputs`, default `MODEL.outputs.safetensors`), runs the
float64 reference without the cast, and signs the statement. Exit 0 for PASS; exit 1 for FAIL with
TS2780, and the receipt is still written, because it records what happened.

### numerics v1

`https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#numerics-v1`. The subjects are the
output files by sha256. The predicate:

| field | holds |
|---|---|
| `contract` | `truestar_version`, `kernelset_id` and `effective_id` of the code that computed the outputs ([SWITCHES.md](SWITCHES.md#kernel-set-id-and-the-bit-settings-gate) names both IDs; `--kernelset-id` overrides the computed one) |
| `model` | the `.tstar` file's name relative to the root, its sha256 and the program hash from its header |
| `check.reference`, `check.metric` | `float64` and `max_rel_error`: per output, the largest absolute difference over the output's largest float64 magnitude |
| `check.bound`, `check.worst_error`, `check.per_output` | the bound, the largest error over all outputs, and the error of each output |
| `check.problem`, `check.verdict` | why an output could not be compared (empty when all could), and `PASS` when there is no problem and `worst_error <= bound`, else `FAIL` |
| `executor`, `device` | what served the outputs |

`verify` refuses a numerics predicate whose verdict does not follow from its own numbers, or whose
worst error is not the largest per output error (TS2128), and with files it also checks the model
file's sha256 when that file is under the root (TS2123); a verifier that holds only the outputs
still checks them. `tests/test_attest_numerics.py` signs one receipt, verifies it, and shows each
of these refusals: an edited payload, another key, a signed verdict that contradicts its bound or
its errors, an edited output file and an edited model file.

## ML BOM and SPDX AI

Two inventory formats describe a model; both are written from a `.tstar` file and, when given, a
numerics receipt (`--numerics FILE --pubkey KEY`; the receipt is verified first and must name the
same file by sha256, else TS2782). Without a receipt they use the export check stored in the file
(its bound and the largest error of its checks, executor `reference`).

```
truestar attest mlbom model.tstar --numerics model.outputs.numerics.dsse.json --pubkey signer.pub
truestar attest spdx model.tstar --emit --numerics model.outputs.numerics.dsse.json --pubkey signer.pub
truestar attest spdx vendor.spdx.json --format agent
```

**CycloneDX.** `truestar attest mlbom` writes a CycloneDX 1.6 JSON BOM (`MODEL.cdx.json`) with one
component of type `machine-learning-model`: the file's `SHA-256` in `hashes`; a `modelCard` whose
`modelParameters.inputs` and `outputs` give one `format` per tensor (`input: f32[B,4]`, the only field
those items have in the 1.6 schema), whose `quantitativeAnalysis.performanceMetrics` hold the
relative error against float64 over all outputs and per output, and whose
`considerations.technicalLimitations` say what the check does not cover; and these properties:

| property | value |
|---|---|
| `truestar:check:source` | `numerics receipt` or `export check` |
| `truestar:check:verdict`, `truestar:check:bound`, `truestar:check:worstError` | the check's verdict, bound and worst error |
| `truestar:check:reference`, `truestar:check:executor`, `truestar:check:device` | `float64`, and what served the outputs |
| `truestar:contract:version`, `truestar:kernelset:id` | the Truestar version and kernel set ID of the receipt |
| `truestar:predicate:type`, `truestar:predicate:sha256` | the receipt's predicate type and the sha256 of its signed statement bytes |
| `truestar:artifact:programHash`, `truestar:artifact:formatVersion` | from the file's header |

The names follow the CycloneDX property taxonomy rules: a namespace, colon separated segments of
letters and digits, lower case namespace. `truestar` is not a registered top level namespace in
that taxonomy; this table is its published description. The BOM holds no clock time and its
`serialNumber` is a UUID derived from the file and receipt digests, so the same inputs give the
same bytes. `check_shape` in `src/truestar/attest/mlbom.py` checks the parts of the 1.6 schema the
BOM uses, with no network and no schema package.

**SPDX 3.0.1.** `truestar attest spdx FILE` reads an SPDX 3.0.1 `JSON-LD` document (the 3.0.1
context and an `@graph`) or one `ai_AIPackage` element, and reports for each AI package which of
the 15 AI profile fields it fills, which fields the profile makes required are missing (`spdxId`,
`creationInfo`, `name`, `releaseTime`, `suppliedBy`, `software_downloadLocation`,
`software_packageVersion`, `software_primaryPurpose`), and values of the wrong form (an enumeration
value, a string list, a `DictionaryEntry`, a date time). Exit 0 when complete, 1 with TS2784
otherwise, 2 with TS2783 for a document that is not SPDX 3.0.1 or holds no AI package. It also says
which fields Truestar evidence fills:

| AI profile field | Truestar evidence |
|---|---|
| `ai_metric` | the relative error against float64, over all outputs and per output |
| `ai_metricDecisionThreshold` | the bound |
| `ai_standardCompliance` | the numerics predicate type URI, or [EXPORT.md](EXPORT.md) for the export check |
| `ai_limitation` | what the check does not cover |

With `--emit` it writes a minimal document for a `.tstar` file instead (`MODEL.spdx.json`): a
creation info, the supplier (`--supplier`) and one `ai_AIPackage` with the required fields, the
file's sha256 in `verifiedUsing` and the four fields above; `--release-time` defaults to the export
time in the file. The emitted document passes the check above. The shape rules are a local subset
of the SPDX 3.0.1 JSON schema, written for this check.

Field names were checked at the source on 2026-12-16: the CycloneDX 1.6 JSON schema
(`schema/bom-1.6.schema.json` of CycloneDX/specification at tag 1.6), the CycloneDX property
taxonomy README, the SPDX 3.0.1 `AIPackage` page
(spdx.github.io/spdx-spec/v3.0.1/model/AI/Classes/AIPackage/), the 3.0.1 `JSON-LD` context and the
3.0.1 JSON schema (spdx.org/rdf/3.0.1/spdx-context.jsonld, spdx.org/schema/3.0.1/spdx-json-schema.json).

## Verified with stock tools

`tests/test_attest_stock.py` writes an envelope with Truestar, signed once through `cryptography`
and once through the RFC 8032 arithmetic, and verifies both with:

| tool | version | result |
|---|---|---|
| securesystemslib `dsse.Envelope.verify` (Ed25519 `SSlibKey` from the PEM file) | 1.6.0 | verified; an envelope with one payload byte changed is refused |
| in-toto-attestation `Statement.validate` (protobuf parse of the payload) | 0.9.3 | valid Statement v1, predicate type and 2 subjects read back |
| cosign `verify-blob-attestation --bundle --key signer.pub.pem --insecure-ignore-tlog --type URI BLOB` | v3.1.6 (linux/amd64 release binary) | `Verified OK` for both subjects; another blob and a changed signature are refused |

The test skips each tool that is not installed. To run it, in a venv with the tools and without
torch:

```
pip install "securesystemslib[crypto]" in-toto-attestation pytest
PYTHONPATH=src python -m pytest tests/test_attest_stock.py
```

cosign 3 takes no bare envelope, so `wrap --bundle` also writes the envelope unchanged inside a
Sigstore bundle v0.3 document with a public key hint and no log entry:

```
cosign verify-blob-attestation --bundle before.sigstore.json --key signer.pub.pem --insecure-ignore-tlog --type "https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#changepack-v1" weights.pt
```

Not done: keyless Sigstore signing (Fulcio certificate) and a Rekor transparency log entry need an
OIDC identity, which this host has none of, so `--insecure-ignore-tlog` is required and no RFC 3161
timestamp is attached. The sigstore Python client 4.6.0 verifies keyless bundles only and was not
used. Verification on a second machine is in the GPU rows owed below.

## Sampled training challenges

A journal (`log.jsonl` of a `TrainReplay` branch) holds per step the batch hash, learning rate,
loss, gradient norm and state sha256. Its head chains them in step order:
c0 = sha256("truestar.trainjournal/1\0"), c(i+1) = sha256(c(i) || canonical JSON of entry i).
The challenge draws k of the N steps from that head: the first k places of a Fisher and Yates
shuffle driven by sha256(domain || head || nonce || i || j), with rejection so every draw is
uniform. The steps are fixed once the whole record is, so the prover cannot know them while
recording. Each drawn step is replayed from the snapshot before it and must give its recorded
bits; replay is exact, so a drawn bad step is caught with certainty. The miss probability, b bad
steps of N (a fraction s = b / N):

* without replacement (k distinct steps, the default): P(miss) = C(N - b, k) / C(N, k);
* with replacement (`--replacement`): P(miss) = (1 - s)^k, never below the form without replacement.

For N = 100, b = 10, k = 20: 0.095 without replacement, 0.122 with. `steps_needed` gives the
smallest k for a target, `bad_steps` turns a fraction into b (the smallest b >= 1 with b / N >= s).

```python
import json
import torch
from torch.export import Dim
from truestar import ir, train as T
from truestar.trainreplay import TrainReplay, challenge, head

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
prog = ir.import_module(model, (torch.randn(2, 6, dtype=torch.float64),),
                        dynamic_shapes=({0: Dim("B", min=1, max=64)},))
trainer = T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), model), lr=1e-2)
g = torch.Generator().manual_seed(7)
tm = TrainReplay(trainer, "runs/a", snapshot_every=1)
for _ in range(40):
    tm.step(torch.randn(8, 6, generator=g, dtype=torch.float64), torch.randn(8, 3, generator=g, dtype=torch.float64))
committed = head(tm)                       # the prover publishes this before any step is drawn
rep = challenge(tm, target_miss=0.05, bad_fraction=0.1, committed_head=committed)
print(rep.text())
json.dump(rep.to_dict(), open("challenge.json", "w"))
```

```
truestar attest select runs/a --target-miss 0.05 --bad-fraction 0.1
truestar attest wrap challenge.json --key signer --artifact runs/a/branches/main/log.jsonl
truestar attest verify challenge.dsse.json --pubkey signer.pub
```

Here 21 of the 40 steps are drawn (miss 0.042 if 4 steps were wrong), the script takes 3.4 s on
this CPU, and `select` prints the same 21 steps from the journal file alone, without a trainer. A
journal whose head is not the committed one is refused before any replay (TS2129); a drawn step
that does not replay is TS2126 in its result row; k above N without replacement, or a target or
fraction out of range, is TS2127.

Exactness of the stated probability: with `snapshot_every=1` each drawn step is checked alone and
the probability is exact for b bad steps. With sparser snapshots the rewind to a drawn step
replays and checks the steps before it in its segment too, so more steps are checked and the
stated probability is an upper bound.

Grinding: a prover who can rerecord cheaply could retry until the draw avoids a bad step. The
bound holds per committed record. A verifier who wants it to hold against retries passes a `nonce`
(`--nonce HEX`) chosen after the commitment, or taken from a public beacon; it is mixed into every
draw and recorded in the report.

`tests/test_challenge.py`: the two formulas equal brute force enumeration for N up to 6 (every b
and k); over 4000 heads a fixed step is drawn with frequency k / N within 5 standard deviations;
the draw is a function of the head and nonce alone and changes when any entry changes; a 16 step
run recorded with step 6 computed wrong (one flipped mantissa bit) is challenged with k = 12
(stated miss 4 / 16): a draw containing step 6 fails naming step 6, a draw without it passes, and
k = 16 always catches it; every replay runs on the CPU.

### Trust weighted sampling (opt in)

A verifier who has replayed many steps of one device class, program and shape cleanly can spend
fewer replays there and more on keys it has never seen (`truestar.attest.trust`). The verifier keeps
a ledger (`truestar.trustledger/1`) with, per key `device|kernel|shape bucket` (`trust_key`, each
dimension rounded up to a power of two), the count N of clean replays since the key's last failure.
A step's rate is p(N) = max(floor, scale / (scale + N)): 1 for a key never checked, never below
`floor`; a failed replay resets N to 0. Every step is decided on its own: replayed when
sha256(domain || head || nonce || beacon || step), read as an integer u, satisfies u / 2^256 < p, an
exact integer comparison. The report states the worst case miss probability for b bad steps, the
product of the b largest 1 - p: a prover who knows the rates and puts the bad steps on the least
checked key is covered. An optional public beacon value published after the journal head
(`drand:ROUND:HEX` or `nist:PULSE:HEX`, fetched by whoever runs the challenge; nothing here goes to
the network) is mixed into the draw and recorded, so the operator cannot choose the draw.

```python
import hashlib
from truestar.attest.trust import TrustLedger, miss_trust, select_trust, trust_key

head = hashlib.sha256(b"a committed journal").hexdigest()
seen, new = trust_key("cuda:sm_89", "b6db7a96", (64, 1024)), trust_key("cuda:sm_89", "b6db7a96", (8, 1024))
ledger = TrustLedger(floor="0.02", scale=50).record([(seen, True)] * 450)          # rate 50 / 500 = 0.1
keys = {s: (new if s >= 990 else seen) for s in range(1000)}
selected, rates = select_trust(head, keys, ledger, beacon="drand:5000:" + "7e" * 32)
assert all(s in selected for s in range(990, 1000))                           # the new key: every step
print(len(selected), float(miss_trust(rates.values(), 10)))                   # 106 replays (109 expected); 0.9^10 = 0.349
```

`challenge(tm, trust=ledger, step_keys=..., beacon=...)` replays the drawn steps and writes a
`trainchallenge` report whose `sampling` block holds the ledger, its digest, the beacon, the keys
of every step and the rates; `check_report` (and `truestar attest verify` on a signed report)
recomputes the draw, the rates and the miss probability from it and refuses an edit.
`ledger.after(report)` counts the replays. On the command line, one key for every step of a journal:
`truestar attest select RUN --trust ledger.json --key "cuda:sm_89|b6db7a96|64x1024" --beacon drand:ROUND:HEX`.
Limits: the rates assume a key's past clean replays say something about its later steps; `floor` bounds
what a prover gains by failing only after many clean steps. A replay on the same kind of device shows a
step recomputes, not that its kernel is accurate. `tests/test_trust_sample.py` checks the rate rule, the
draw frequency per step over 2000 heads, the worst case formula against enumeration of every placement,
and a CPU run where a new key's steps are all replayed.

## Two machines

`scripts/attest_cross_machine.py` records a 40 step run, challenges it, and signs the report with
the journal, `record.json` and the step 40 checkpoint as subjects. `record.json` holds the run's
identity, what defines its bits: the step's semantic hash (docs/EXPORT.md) and the engine contract
(`compiled_same_bits` float32 on a GPU, or `cpu_reference` float64); the step 0 state hash; and, shown
but never compared, the full program hash, device, arch, torch, Triton and Truestar versions. On a
second machine it verifies the envelope, refuses when its own identity differs (before running
anything), replays 20 steps drawn with a fresh nonce, then recomputes all 40 steps from the record's
step 0 state and recorded batches, checks every step's loss, gradient norm and state bits against the
journal and compares every checkpoint tensor and the checkpoint state (all but the full program
hash). It recomputes from the record's inputs, never from its own random draws: torch's CPU random
draws for one seed are not the same bits on every machine. The L40S (Linux) and RTX 5070 Ti (Windows)
records of 2026-12-07 (dev records, not published in this repository), both torch 2.11, started 1 to 63 ulps apart in 44 of 96 first layer weights
and drew batches 1 or 2 ulps apart in 27 of 80 tensors, then replayed to each other's bits step for
step; forcing AVX2 dispatch on the PC (`ATEN_CPU_CAPABILITY=avx2`) still draws the PC's bits, so it is not
the vector unit dispatch (the platform build or its math library is the likely cause, not isolated). The
CPU has no same_bits engine: a GPU same_bits record is refused on a CPU by its contract, and the CPU
reference's float64 bits follow torch's CPU kernels (torch 2.14.1 gives another step 0 loss than 2.11,
refused by the bits). As a dry run on one CPU both phases pass:

```
truestar attest keygen -o signer
python scripts/attest_cross_machine.py record --out runA --device cpu --key signer
python scripts/attest_cross_machine.py verify --run runA --device cpu --pubkey signer.pub
```

On one RTX 5070 Ti (2026-12-07; dev measurement, result file not published yet) a `--device cuda --same-bits` record made under torch 2.11.0 and
Triton 3.7.1 verifies under torch 2.14.1 and Triton 3.8.0 and the other way round, every bit equal
(before, both were refused with TS1388); a record with one flipped checkpoint bit, signed by the
prover, is refused naming the tensor. Owed on GPUs: the same two phases with `--device cuda --same-bits` on an NVIDIA and an AMD GPU (two
vendors writing byte equal checkpoints at step 40), and the stock tool checks on the second machine.
