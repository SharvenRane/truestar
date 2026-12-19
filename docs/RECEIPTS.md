# PR receipts: attach checked evidence to a pull request

Written 2026-12-08 (0.5 row 05-04).

A PR receipt is a small JSON file that records one Truestar command and what it found, so a pull
request (written by a person or by a coding agent) can carry evidence a reviewer can check by
rerunning it, rather than a pasted terminal log.

```
truestar bits check tests/numerics/BITS.json --receipt receipt.json
truestar receipt render receipt.json -o receipt.md      # paste into the PR description
truestar receipt verify receipt.json                    # a reviewer reruns it: exit 0 the same
```

`--receipt PATH` works on `truestar check`, `truestar certify` (also with `--verify`), `truestar
bits record`, `truestar bits check` and `truestar export`. The command runs exactly as without the
flag (same output, same exit code); the receipt is written after it.

## What a receipt holds

| field | content |
|---|---|
| `format`, `version` | `truestar.pr-receipt`, 1 |
| `command`, `argv` | the command (`check`, `certify`, `bits record`, `bits check`, `export`) and its arguments without `--receipt`, `--flag=value` written as two arguments |
| `root` | the working folder the command ran in, relative to the receipt's own folder |
| `portable` | false when an argument named a path outside the working folder (kept as given; stderr says so) |
| `inputs` | `path` and `sha256` of every file the command reads by its contract: the model file; for `bits check` BITS.json, the model file it names, its dump and the acknowledgement file; for `certify --verify` the certificate |
| `outputs` | the files the command wrote (`-o`, `--json-out`, a BITS.pt dump) with their sha256 |
| `verdict` | `status` (ok, finding or error) and `exit_code` (0, 1 or 2) |
| `result` | the part of the report that decides the verdict, see below |
| `result_sha256` | sha256 of the canonical JSON of `result` |
| `environment` | Truestar, Python, platform, machine, torch, NumPy, the toolchain versions (Triton build, JAX, jaxlib, HIP), the device, the GPU name (only when the command used CUDA) and the kernel set ID (`id`, `effective_id`, docs/SWITCHES.md) |
| `sha256` | sha256 of the canonical JSON of every other field |

The `result` per command:

| command | result |
|---|---|
| `check` | `status`, `codes`, and per backend `name`, `status`, `codes` |
| `certify` | `bit_equal`, `digest`, `runs`, `first_difference`; with `--verify`: `same_bits`, `digest`, `expected`, `differing_outputs` |
| `bits record` | `fingerprint`, `engine`, `device`, `outputs` (shape, dtype, sha256 each) |
| `bits check` | `bits_status` (unchanged, acknowledged or changed), `recorded`, `current`, `engine`, `device`, `first_divergent` |
| `export` | `program_hash`, `verified`, and per check `name`, `passed`; with `--to`: `to` and `status` |

Paths inside the working folder are stored relative to it, with forward slashes. The JSON is
written with sorted keys and holds no time stamp, so the same command on the same tree writes the
same bytes (tests/test_prreceipt.py checks this). The export result uses the program hash, not the
artifact's bytes: a `.tstar` file records its creation time.

The `sha256` field makes an edited receipt detectable (TS2471). It is not a signature: someone who
rewrites the whole receipt and recomputes the hash passes that check. What proves a receipt is the
rerun; to sign one, wrap it with `truestar attest wrap` (docs/ATTEST.md).

## `truestar receipt verify`

1. Reads the receipt: not a receipt, or another version, is TS2470 (exit 2); a hash that is not
   the content's is TS2471 (exit 2).
2. Rehashes the input files from the receipt's `root` (or `--root DIR`). Any change or a missing
   file is TS2473 (exit 1) and nothing is rerun, because the rerun would answer another question.
   `--no-rerun` stops here (exit 0 when every hash matches).
3. Reruns the same command in a new process from that folder (the same Python, with the Truestar
   that verifies first on PYTHONPATH), with its output files sent to a
   temporary folder, and compares the verdict and `result_sha256`. Equal: exit 0. Different:
   TS2472 (exit 1), with the dotted names of the result fields that changed and every environment
   field that differs (another torch, another kernel set ID), which is usually the reason.

A model file that reads further files (weights, a config) reads them outside the receipt's input
list: a change there is not TS2473, the rerun catches it as TS2472.

`--format agent` prints one JSON document with the usual envelope; the fields are `receipt_status`
(same, checked, inputs_changed or differs), `codes`, `argv`, `root`, `input_changes` (path to
`[receipt, now]`), `verdict` (`[receipt, now]`), `result_changes`, `environment_changes` (dotted
field to `[receipt, now]`), `elapsed_s` and `rerun_stderr` (the last 2000 characters).

## `truestar receipt render`

Markdown for a pull request: the verdict line, the command, a table of the result hash, versions,
platform, device and kernel set, the input and written files with their hashes, and the verify
command. `-o FILE` writes it, otherwise it goes to stdout (`>> "$GITHUB_STEP_SUMMARY"` in a
workflow).

## The bits unchanged GitHub Action

`actions/bits-unchanged/action.yml` in this repository is a composite action that runs `truestar
bits check` on a committed BITS.json with `--receipt`, writes the receipt's Markdown to the job
summary, and fails the job when the bits changed without a line in the acknowledgement file. It is
kept in the repository only and is not listed on the GitHub Marketplace; pin it by commit:

```yaml
jobs:
  bits:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: SharvenRane/truestar/actions/bits-unchanged@<commit>
        with:
          bits: tests/numerics/BITS.json
```

Inputs: `bits` (default BITS.json), `model`, `ack`, `device` (default the recorded ones),
`python-version` (3.12), `truestar` (the pip requirement; empty to use an installed one),
`torch-index` (the CPU wheel index), `receipt` (default truestar-receipt.json). Outputs: `status`
(unchanged, acknowledged or changed) and `receipt` (the path, for an upload step). Record BITS.json
once with `truestar bits record model.py -o BITS.json --dump` (docs/BISECT.md).

## Limits

* The rerun runs the installed Truestar, not the one in the receipt; a different version is listed
  under `environment_changes`.
* `check` hashes statuses and codes, not error values: a smaller or larger error within the same
  verdict is the same result.
* Bits are claimed for the same environment; on another GPU or vendor see docs/CROSS_CHIP.md.
