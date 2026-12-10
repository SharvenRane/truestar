# Outsider check (`truestar witness`)

`truestar witness` is one command anyone can run to check, on their own machine, that the installed
Truestar computes the bits this version recorded and stays within the stated bound of a float64
reference. It needs no GPU, no account and no file beyond the wheel:

```
pip install "truestar[cpu-kernels]"
truestar witness                              # exit 0 pass, 1 fail, 2 could not run
truestar witness --record w.json              # also write the sealed record of this run
truestar witness --compare a.json b.json      # records from several machines, bit for bit
truestar witness --list                       # the corpus cases, their tier and rules
truestar witness --strict                     # exit 1 when anything is owed (for CI)
```

What one run does:

1. Runs the 20 cases of the **published corpus** (below) and the 7 cases of
   [`truestar selftest`](SELFTEST.md) with the compiled executor on this CPU, each twice.
2. For each case reports both checks: the SHA256 of the output bits against the bits shipped in the
   wheel, and the largest error against the float64 reference with the case's bound.
3. Moves one output element of a passing exact case by **one ulp** and judges it again. The run
   fails unless that tampered output is refused, so a pass also says the comparison is live.
4. Lists everything it could not check as **OWED**, with the reason.

## Statuses and codes

| status | code | meaning | fails the run |
|---|---|---|---|
| SAME | TS2520 | the recorded bits, within the bound | no |
| WITHIN | TS2527 | a bounded case within the bound with other bits (math library rounding) | no |
| OWED | TS2523 | no bits recorded for this device in this version; checked against float64 only | only with `--strict` |
| FAIL | TS2521 | an exact case with other bits than recorded, or two calls that differ | yes |
| FAIL | TS2522 | beyond the bound, refused, raised, or the first call not verified | yes |
| | TS2524 | the one ulp tamper was accepted: the check itself is broken | yes |
| | TS2525 | `--compare`: two records give other bits for an exact case | yes |
| | TS2526 | the corpus is not a corpus file or does not match its digest | exit 2 |
| | TS2528 | a `--compare` record is not a witness record or fails its seal | exit 2 |

A failing case prints where its bits first differ: the output, the element, both bit patterns and
how many ulps apart they are.

The tamper line names the case, the element and whether the bound alone would have passed the
tampered output. On every case of the corpus whose bound is not 0 it would: one ulp at a value in
[1, 2) is 2^-23 relative, inside a bound of 2^-23 or wider. The bits comparison is what refuses it.

## OWED

A case is owed when the corpus has no recorded bits for the device the run uses. Today the corpus
records `cpu:float32` only, so `truestar witness --device cuda` runs every corpus case on the GPU,
checks each against float64 and reports each as OWED; the selftest cases there are compared with
the A10G hashes of `expected.json` ([SELFTEST.md](SELFTEST.md)). The tamper is owed when no exact
case passed with recorded bits. Owed items never pass silently: they are listed at the end of the
text report and in the record's `owed` field.

## The published corpus

`src/truestar/witness/corpus.json` (schema `truestar.witness.corpus/1`, 369 KB, shipped in the
wheel) is plain JSON meant to be run by other engines too. Each case has:

| field | content |
|---|---|
| `id` | `<op>/<what the inputs plant>`, for example `div/specials_grid` |
| `op` | what is computed, one of the names in `truestar.witness.programs` (add, sub, mul, div, maximum, sqrt, exp, tanh, relu, sum along the last dim, amax, softmax, argmax, stable sort ascending and descending, matmul, layer norm over 48 with weight and bias and eps 1e-5, casts to float16, bfloat16 and int32) |
| `rules` | the ids of [SEMANTICS.md](SEMANTICS.md) the case checks |
| `tier`, `bound` | `exact`: the recorded bits are the contract on every machine; `bound` is the largest allowed abs(out minus ref) / max(1, abs(ref)) over elements whose bits are not the reference rounded to the output precision |
| `inputs` | each tensor as `dtype`, `shape` and `hex` (its little endian bytes; NaN payloads and signed zeros kept) |
| `reference` | the float64 reference outputs, same encoding (integer outputs keep their dtype) |
| `expected` | per `device:precision`, the outputs Truestar's compiled executor gave and the SHA256 over them |

The inputs plant the cases where engines differ: every ordered pair of 20 special float32 values
(both zeros, both infinities, a canonical NaN and one with a payload, the smallest and largest
subnormal, the smallest normal, the largest finite, 1 + 2^-23), rows full of ties with NaN and
signed zeros, sums over terms from 2^-60 to 2^60, and halfway cases of the float16 and bfloat16
casts. Every input is built from integers, so it has the same bits on every machine.

The file carries the SHA256 of its cases as `digest`; `truestar witness` refuses a corpus that does
not match it (TS2526). `python scripts/gen_witness_corpus.py` rebuilds the file on this machine;
`--check` compares instead of writing. A recorded output that changes is a change of the semantics
and needs the rule change in SEMANTICS.md in the same commit.

All 20 cases are exact on the compiled CPU executor: correctly rounded arithmetic (SEM-ELEM-5),
Truestar's own float64 exp and tanh (SEM-ELEM-9), float64 sums in index order (SEM-SUM-3), the
fused multiply add order of SEM-MATMUL-4, ordering and tie rules, and round to nearest even casts.

## On GitHub hosted runners

`.github/workflows/witness.yml` runs the check on `ubuntu-latest`, `windows-latest` and
`macos-latest`, CPU only (free on public repositories): it builds the wheel, installs it with CPU
torch 2.15.0 and numba into a fresh venv, runs `truestar witness --record` from outside the
checkout, keeps each record as an artifact for 90 days, and a last job runs
`truestar witness --compare` over the records. Any exact case with other bits on any runner fails
that job. It runs on pull requests that touch `src/`, weekly, and by hand.

## Measured

Windows 11 x86_64, Python 3.13, torch 2.13.0 CPU, numba 0.68.1 (the machine the corpus was recorded
on), 2026-12-08:

| run | time |
|---|---|
| `truestar witness`, empty numba cache (`NUMBA_CACHE_DIR` a new folder: shared kernels, corpus and selftest compile) | 44 s |
| `truestar witness`, numba cache warm | 6 s |
| `truestar witness --no-selftest`, warm | 4 s |
| tests/test_witness.py (21 tests, 4 full corpus runs) | 129 s |

On that machine 26 cases give the recorded bits and the selftest case `transcendental` is WITHIN
(TS2527): its hash in `expected.json` was recorded on Linux and the Windows bits differ inside the
bound, as SELFTEST.md allows for a bounded case. The corpus test (tests/test_witness.py) also runs
in the Linux CPU suite; macOS waits for the workflow.

## Scope

The check covers the cases it runs, not every program. Passing says this machine computes these
cases as this version recorded; it says nothing about other ops, other shapes or a GPU whose bits
are owed. The full conformance corpus of [SEMANTICS.md](SEMANTICS.md) (`tests/conformance/`) runs
in the test suite; the witness corpus is the part published with its inputs and references.

Python: `truestar.witness.run()` returns the record as a dict; `compare(records, labels)`,
`verify_record(doc, key=None)` and `load_corpus(path=None)` are the comparison, the seal check and
the corpus reader. Records are sealed like selftest records (SHA256, or HMAC or Ed25519 with a key
in `TRUESTAR_WITNESS_KEY`).
