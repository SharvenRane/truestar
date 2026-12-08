# Qualification kit

Author: Sharven Rane. Outline 2026-12-05; the kit record, the requirements file and the on change
selftest 2026-12-06. Code: `src/truestar/selftest/qualkit.py`, `src/truestar/selftest/requirements.json`;
tests `tests/test_qualkit.py`, `tests/test_selftest.py`.

This page and `truestar selftest --kit` are a kit a user follows to qualify Truestar as a
verification tool inside their own process. Truestar is not certified and this kit does not
certify it. The kit supplies what a tool qualification asks a tool vendor for: the tool operational
requirements, the procedure to check them on the user's installation, the expected results, and
the limits of the claims, with each claim tied to the tests that check it. Qualification itself
stays with the user and their authority.

## 1. Scope and version binding

* The kit applies to one Truestar version (`truestar.__version__`) on one stack: the environment a
  `truestar selftest --record` file lists (platform, CPU, Python, torch, numpy, numba, llvmlite; on
  a GPU the driver, CUDA runtime and GPU). A change of any of them is a new stack and needs the
  procedure of section 4 again; `truestar selftest --on-change` notices the change by itself
  ([SELFTEST.md](SELFTEST.md#run-on-install-and-on-every-stack-change)).
* Claims bind to the version. Hashes shipped with one version (`truestar/selftest/expected.json`)
  say nothing about another version's bits; a record from another version is compared case by
  case and every difference is listed (TS2104), never waived. The kit record says so in its
  `version_scope` field.
* Every requirement names the devices it is claimed on (`scope`) and the devices it is owed on, with
  the reason (`owed`). The kit reports an owed requirement as `owed` (TS2201), never as met. On this
  version the CPU claims are checked by the kit; on CUDA the selftest hashes shipped were recorded
  on an NVIDIA A10G (sm_86), so the exact CUDA cases are claimed for that GPU and stack; the
  conformance corpus, the two vendor training replay and every cross vendor claim are owed on the
  kit (they run in the GPU suites, not on a user's stack through this kit).

## 2. Tool operational requirements

The requirements ship as `truestar/selftest/requirements.json` (schema `truestar.requirements/1`).
Each one is a claim, the rules of [SEMANTICS.md](SEMANTICS.md) that state it precisely, the tests
that check it (pytest ids: a folder, a file, or `file::function` covering every parameter), the
selftest cases that check it on the installed stack (`*` = every case of the record), its scope and
what is owed. A requirement without a passing check is not claimed.
`tests/test_qualkit.py` fails when a listed test no longer exists.

| id | requirement | rules | checked by | scope (owed) |
|---|---|---|---|---|
| TOR-1 | A compiled program gives the same output bits on every call with the same inputs, options and stack. | SEM-GEN-7 | `test_sem_general.py::test_compiled_precision_determinism_and_first_call_check`, `test_selftest.py::test_cpu_selftest_passes_with_the_shipped_hashes`, every selftest case | cpu, cuda |
| TOR-2 | The first call of a compiled program in a process is checked against the float64 reference before its result is returned; a mismatch raises instead of returning. | SEM-GEN-8 | `test_sem_general.py::test_compiled_precision_determinism_and_first_call_check`, `::test_a_wrong_kernel_is_refused_not_returned`, every selftest case | cpu, cuda |
| TOR-3 | A device or precision that cannot run is refused with a named code; nothing falls back silently. | SEM-GEN-2, SEM-GEN-3 | `test_sem_general.py::test_unknown_device_is_ts1823`, `::test_cuda_without_cuda_is_ts1824`, `::test_executor_precisions`, `test_selftest.py::test_cuda_selftest_refuses_without_cuda` | cpu, cuda |
| TOR-4 | Inputs that do not match a function's signature are refused before anything runs. | SEM-GEN-5 | `test_sem_general.py::test_signature_mismatch_is_input_error` | cpu, cuda |
| TOR-5 | Each public op computes what SEMANTICS.md states, within the bound the rule gives, with the special value, tie and refusal rules it gives (apart from the listed deviations). | every SEM rule | `tests/conformance` | cpu (cuda owed) |
| TOR-6 | The installed stack reproduces the exact tier bits shipped with this version. | the rules each selftest case lists | `test_selftest.py::test_a_changed_exact_hash_fails_with_ts2101`, `::test_shipped_hashes_cover_every_cpu_case`, every selftest case | cpu, cuda |
| TOR-7 | A stack change that changes bits is detected and named, and a run after a stack change is triggered by the change itself. | | `test_selftest.py::test_compare_lists_environment_and_exact_changes`, `::test_cli_list_record_against_and_exit_codes`, `test_qualkit.py::test_on_change_runs_only_when_the_stack_changed` | cpu, cuda |
| TOR-8 | Records are tamper evident, and authentic when sealed with a key. | | `test_selftest.py::test_hmac_seal_and_tampering`, `test_qualkit.py::test_kit_record_is_sealed_and_attestable` | cpu, cuda |
| TOR-9 | Evidence (change packs, evaluation certificates, bit certificates, bits records, bench rows, kernel manifests, selftest records, this kit, build records) is carried in in-toto statements in DSSE envelopes that a signature, subject digest and self consistency check verifies, and that stock in-toto, DSSE and cosign tools read. | | `tests/test_attest.py`, `tests/test_attest_evidence.py`, `tests/test_attest_stock.py` | cpu, cuda |
| TOR-10 | A sampled training challenge draws its steps from the journal's committed hash, replays each drawn step exactly, and states the miss probability exactly (with replacement: an upper bound). | | `tests/test_challenge.py` | cpu (cuda owed) |
| TOR-11 | In same bits mode a compiled program gives the same output bits on an NVIDIA and an AMD GPU. | | `test_xvendor.py::test_same_bits_as_the_other_vendor`, `::test_program_same_bits_as_the_other_vendor` | none (cpu and cuda owed) |

Open deviations (rules the code does not follow yet) are listed in
[SEMANTICS.md, Deviations](SEMANTICS.md#deviations); a requirement is claimed only for the rules
without a deviation.

## 3. The kit record

```
truestar selftest --kit kit                                   # requirements, selftest, no tests run
truestar selftest --kit kit --tests /path/to/truestar-checkout   # also run every listed test once
truestar selftest --kit kit --selftest selftest.json          # use an earlier sealed record
```

`--kit DIR` writes four files:

* `kit.json` (schema `truestar.qualkit/1`): the Truestar version, device, precision and environment,
  the selftest verdict and seal, whether tests ran, one row per requirement (`status`, `code`,
  `detail`, the outcome of each listed test and selftest case), counts, the verdict and a seal
  (digest, HMAC or Ed25519 with the key in `TRUESTAR_SELFTEST_KEY`, as for selftest records);
* `requirements.md`: the traceability table a reviewer reads, one row per requirement;
* `selftest.json`: the selftest record the kit used;
* `requirements.json`: the requirements it was judged against.

A requirement's status on the record's device:

| status | code | when |
|---|---|---|
| `met` | TS2100 | in scope, every listed test passed and every listed selftest case passed |
| `failed` | TS2200 | a listed test failed or a selftest case did not pass |
| `failed` | TS2203 | a listed test does not exist in the checkout given (another version) |
| `not_run` | TS2202 | no `--tests` checkout, or a listed test was skipped (a missing optional tool) |
| `owed` | TS2201 | the device is not in the requirement's scope in this version; the reason is given |

The kit verdict is `all_met` (every requirement met or owed), `incomplete` (none failed, some not
run) or `failed`. Exit status: 0 for `all_met` and `incomplete`, 1 for `failed`, 2 when the record
given with `--selftest` fails its seal or the selftest cannot run. The tests run once, in one pytest
process in the checkout, with the interpreter that runs `truestar`; the checkout's test
dependencies must be installed. `kit.json` can be signed for outsiders:
`truestar attest wrap kit/kit.json --key signer` ([ATTEST.md](ATTEST.md#selftest-v1-qualkit-v1)).

## 4. Procedure on the user's installation

1. Install the version under qualification in a fresh environment, with the CPU kernels extra:
   `pip install "truestar[cpu-kernels]"`.
2. Get a source checkout of the same version (the release tag) with its test dependencies.
3. Run `truestar selftest --kit kit --tests CHECKOUT` with a sealing key in `TRUESTAR_SELFTEST_KEY`.
   Expected: exit 0, verdict `all_met`, every exact selftest case TS2100, every requirement `met`
   or `owed` with its stated reason. A `not_run` row means a test was skipped for a missing
   optional tool (cosign, securesystemslib): install it and run again, or record why it does not
   apply.
4. Keep the `kit` folder (and, if outsiders review it, its signed envelope) as the qualification
   record.
5. Run `truestar selftest --on-change` at the start of every job on that installation. Expected:
   TS2204 (unchanged) or a passing run. An exact case with new bits (TS2104, exit 1) means the new
   stack does not reproduce the qualified bits: requalify from step 3 before relying on it.
6. Periodically (the user's process sets the period), run plain `truestar selftest --against
   kit/selftest.json` on the unchanged stack: it checks again even when nothing visible changed.

## 5. Limits

* The corpus and the selftest check the cases they run. They do not prove that every program on
  every input is correct; the per call float64 check of the compiled executor
  (`verify="all"`, [COMPILER.md](COMPILER.md)) is the check for a given program.
* Bounded tier selftest cases (exp, erf, tanh) are judged by their bound; their bits are claimed
  only on one stack. Exact CPU cases were measured equal at AVX-512 and AVX2 code on one Xeon (dev records, not
  published yet); a
  program that runs torch math (matmul, log_softmax, exp) can differ across CPU instruction sets
  ([BACKENDS.md](BACKENDS.md)).
* The CUDA hashes shipped are those of one GPU and stack (an A10G). On another GPU an exact CUDA
  case whose bits differ fails (TS2101), so a CUDA claim holds on a GPU only where its selftest
  passes.
* GPU and cross vendor claims ([CROSS_VENDOR.md](CROSS_VENDOR.md)) are owed on this kit until their
  checks run on the user's stack through it.
