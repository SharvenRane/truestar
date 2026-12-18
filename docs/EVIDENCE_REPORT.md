# Reproducibility evidence report (`truestar evidence`)

One HTML file that states, for one model exported to a Truestar `.tstar` artifact, what the Truestar
runtime computed on each machine it ran on, how far that is from the model in float64, whether the
bits were the same everywhere, and which software and firmware versions were in play. The file is
self contained (inline CSS, no scripts, no fonts or images fetched from anywhere) and prints to PDF
from any browser. It ends with a dated signature block for Mistiq LLC and a sha256 manifest of
every file it was built from.

The report certifies the `.tstar` artifact on the Truestar runtime. It does not certify the PyTorch
model running outside Truestar; a PyTorch recording can be attached as context and is marked so.

Code: `src/truestar/evidence/` (collect.py reads and checks the inputs, html.py renders, demo.py
builds the example, cli.py). Tests: `tests/test_evidence.py`.

## Use

On each machine, write a conform bundle for the same artifact (docs/CONFORM.md):

```
truestar export model.py -o model.tstar                       # once, on any machine
truestar conform model.py model.tstar --runtimes tstar:cpu --golden pc.tsgold     # machine 1
truestar conform model.py model.tstar --runtimes tstar:cuda --golden t4.tsgold    # machine 2
```

Every bundle must hold the same inputs. The bundle draws its samples around `get_inputs()` with a
fixed seed, so a `model.py` whose `get_inputs()` is itself deterministic gives the same inputs on
every machine; `--inputs calib.pt` pins them explicitly. The report checks this (TS712) rather than
assuming it. Then, anywhere, with no GPU and no model code:

```
truestar evidence model.tstar pc.tsgold t4.tsgold --labels "PC,T4" -o evidence.html
truestar evidence model.tstar pc.tsgold t4.tsgold model.tsrec fp_t4.json --date 2026-12-05 --signer "Name"
truestar evidence demo OUTDIR                                # the built in example, this CPU only
```

```python
from truestar.evidence import build, write
from truestar.evidence.demo import make_demo

p = make_demo("evidence_demo")         # the example's artifact, two bundles, a recording, a report
rep = build(p["artifact"], [p["run1"], p["run2"]], labels=["run 1", "run 2"], date="2026-12-05")
sha = write(rep, "evidence.html")      # also writes evidence.html.sha256
rep.status                             # "ok" or "finding"
rep.as_dict()                          # every number in the report, JSON ready
```

Inputs are recognized by content: conform bundles (`.tsgold`) are the certified evidence, one
bundle per machine run. Recordings (`.tsrec`, docs/RECORD_DIFF.md) and cross chip fingerprint files
(`truestar fingerprint --json`, docs/CROSS_CHIP.md) are listed as context with their versions and
hashes, never in the certified tables.

Options: `--labels` one name per evidence file in order, comma separated (default: file names), or
`--label NAME` repeated once per file when a name holds a comma; `--date YYYY-MM-DD`
(default today); `--signer` and `--signer-title` print in the signature block (blank lines to sign
by hand otherwise); `--json-out PATH` writes the report data; `--format agent` prints the versioned JSON
envelope.

Exit codes: 0 the report was written and every check passed; 1 the report was written with a
finding; 2 usage error (a file missing or damaged, the artifact not a `.tstar`, bad arguments).

## What the report contains

| section | content | source |
|---|---|---|
| Summary and scope | what is certified, on which runtimes and hosts, and what is not | all inputs |
| Artifact and environment fingerprints | artifact sha256, size, IR signature, program hash, export versions and export check; per runtime per machine run, every fingerprint key, the sha256 of the fingerprint and a host id | the artifact; each bundle's runtime fingerprints |
| Float64 bound per output | the relative L2 threshold and the per element bound of each output; per run and runtime, the worst relative error, the largest absolute error, the elements beyond the bound and the OK, SUSPECT or DIVERGENT verdict | each bundle's expected outputs, bounds and runtime outputs |
| Same bits across chips | per runtime and output, the sha256 of every sample's output bytes on each machine run, and whether they are equal | each bundle's runtime outputs |
| Versions of relevant software and firmware | Truestar, PyTorch, CUDA, Triton, GPU driver, Python, numpy per run; runs with the same versions share a column | fingerprints, the artifact's export record, the report generator |
| Rerun | `truestar conform replay BUNDLE ARTIFACT --runtimes ...` per machine, and the command that rebuilds the report | the bundles |
| Findings | every code below that fired | |
| Supporting files | recordings and fingerprint files, marked context | `.tsrec`, `.json` |
| Evidence integrity | name, role, size and sha256 of every input file, what was verified when it was read, and the same list in `sha256sum` format | the files |
| Signature | company (Mistiq LLC), name, title, date, signature line | options |

The versions section quotes EU AI Act Annex IV, point 1(c): technical documentation gives "the
versions of relevant software or firmware, and any requirements related to version updates". The
report supports that part of the documentation. It is not legal advice and does not by itself make
a system compliant.

The signature block is text only. It makes no cryptographic claim; the sha256 manifest is how a
reader checks that the files are the ones described.

## How it decides

* **Integrity first.** A bundle whose inner files do not match their sha256 in its manifest is
  refused (TS632, exit 2). A recording whose sha256 trailer does not match is refused (TS065). The
  artifact must load as a Truestar artifact.
* **Same artifact.** A bundle written for another artifact (sha256 differs) is listed in the
  integrity manifest, marked not used, and left out of every table (TS711).
* **Same inputs.** Bits are compared only between bundles whose inputs (by their stored sha256),
  sample count and output shapes equal the first bundle's. Others keep their float64 verdicts and
  are marked not compared (TS712).
* **Float64 verdict.** Each runtime output of each sample is compared with the float64 expected
  output by the rule `truestar check` uses: relative L2 error at or under the threshold is OK,
  above it SUSPECT, far above it (20 times the threshold, capped at 0.1, or a localized slice
  beyond its own limit) DIVERGENT, and a shape or NaN mismatch DIVERGENT. The worst sample decides.
* **Same bits.** The digest covers dtype, shape and raw bytes of every sample's output, so a single
  unit in the last place on one element is a difference (TS713).
* **One host.** When every bundle comes from one kind of host (equal hardware and platform keys),
  the report says that the same bits table shows run to run repeatability, not agreement across
  chips (TS716). Nothing is claimed for hardware that did not run.

Nothing runs a model when the report is built: every number comes from the files, so the same files
and date give the same bytes on any machine (tested).

## Codes

| code | severity | meaning |
|---|---|---|
| TS710 | error | an input is missing, of an unknown kind or not a `.tstar` artifact, or no bundle was given |
| TS711 | error | a bundle was written for another artifact |
| TS712 | error | a bundle holds other inputs or outputs than the first one |
| TS713 | error | the same runtime gave different bits in two machine runs |
| TS714 | error | an output is DIVERGENT from float64 |
| TS715 | warning | an output is SUSPECT against float64 |
| TS716 | info | every bundle comes from one host |

## The demo

`truestar evidence demo OUTDIR` builds a four node classifier (linear, GELU, layer norm, linear;
sixteen features in, four scores out), exports it, writes two conform bundles on this machine's CPU
with `tstar:reference` and `tstar:cpu`, records the PyTorch model as context, and writes
`evidence_demo.html`. On the development PC (2026-12-05) both runtimes were OK against float64
(worst relative error 7.2e-8 for `tstar:cpu`, 3.4e-8 for the reference interpreter, threshold 1e-4,
0 of 256 elements beyond the per element bound) and the two runs gave the same bits. The two bundles
are byte identical, because bundles are written deterministically. The report flags TS716: one
host, so it shows repeatability on that host only.

## Limits

* Only `.tstar` artifacts are certified. Other formats are checked by `truestar conform` but are not
  this report's subject.
* A cross chip claim needs bundles from other hardware; the tool does not run anything remotely.
* The host id hashes the hardware and platform keys the fingerprint records (machine, GPU name, CPU
  name for Truestar runtimes). Two hosts with the same CPU model and GPU model get the same id.
* Bundles written before the Truestar runtime fingerprint gained `runtime.torch` and `runtime.cpu`
  show fewer versions, and `conform replay` of such a bundle lists those keys as changed.
