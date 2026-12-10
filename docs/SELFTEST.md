# Install time self test (`truestar selftest`)

`truestar selftest` checks that the installed stack (Truestar, torch, numba, llvmlite and the
CPU) computes what this version of Truestar promises. Run it after installing, and
again after any change of driver, toolkit, torch, numba or Truestar. It takes 1 to 4 minutes on a
CPU, most of it compiling the cases once; a second run reads the compile cache.

```
truestar selftest                          # every CPU case; exit 0 pass, 1 fail, 2 could not run
truestar selftest --record st.json         # also write the sealed record of this run
truestar selftest --against st.json        # compare with an earlier record
truestar selftest --list                   # the cases, their tier and what each checks
truestar selftest --on-change              # run only if the stack changed since the last passing run
truestar selftest --kit kit                # the qualification kit record (QUALIFICATION.md)
```

For a check in well under a minute with one JSON verdict (one native function, one small model, two
runs certified), use `truestar vouch` ([VOUCH.md](VOUCH.md)).

## Run on install and on every stack change

pip has no hook that runs code after a wheel installs, so "at install" means the first command of
the environment's setup, and "on every change" means a check cheap enough to run often.
`--on-change` is that check: it hashes what a selftest result depends on (the environment of the
record: platform, CPU, Python, torch, numpy, numba, llvmlite, CUDA runtime, driver, GPU, thread
count, every `TRUESTAR_*` switch; the device and precision; the Truestar version; the shipped
hashes file) and compares the hash with the last passing record it keeps in
`~/.cache/truestar/selftest/last-<device>.json` (`--state DIR` for another folder). Equal: it prints
TS2204 and exits 0 without compiling or running a case (5 s on the reference PC, all of it
starting Python and importing torch; a run with a warm compile cache took the same 5 s there, a
cold one 1 to 4 minutes). Different, or no kept record: it
runs the selftest, compares with the kept record like `--against` (every changed environment key
and case is listed), and keeps the new record when it passes. A kept record that fails its seal is
not trusted and the run happens. Put it in a CI job's setup, a container entrypoint or a periodic
task:

```
truestar selftest --on-change || exit 1
```

Every record carries the hash as `stack_fingerprint`. `--on-change` cannot be combined with
`--against` (it compares with the record it keeps); with `--case` it runs and keeps nothing.

## What a case checks

Each case in `truestar.selftest.cases` is a small native function, compiled for the CPU in
float32, run twice on inputs built from integers (so the inputs have the same bits on every machine
and torch version), and checked four ways:

1. the two calls give the same bits;
2. the first call was verified against the float64 reference (docs/COMPILER.md, Verification);
3. every output is within the case's bound of the float64 reference interpreter
   (`|compiled - float64| / max(1, |float64|)`; integer outputs must be equal);
4. the SHA256 of the output bits equals the hash shipped with this version in
   `truestar/selftest/expected.json`.

Cases have one of two tiers. **exact** cases use correctly rounded arithmetic (add, subtract,
multiply, divide, square root), a plain sum in one float64 accumulator in index order (SEM-SUM-3),
a contraction in one float32 accumulator per output with one fused multiply add per product in
increasing k order (the float32 contract since 0.3.1, [SEMANTICS.md](SEMANTICS.md); the norms keep
float64 accumulators for their sums of squares), ordering ops with ties and casts. Their bits are
part of the contract, so a hash other than the shipped one fails the run (TS2101) on any machine.
**bounded** cases go through exp, erf and tanh. On the CPU these are Truestar's own functions
(kernel/cpu_math.py, SEM-ELEM-9), not the C math library; the tier stays bounded, so they must be
within their bound, and a different hash is reported (TS2103), not failed.

What is verified across CPUs (dev measurement, result file not published yet; 2026-12-08, Intel Xeon Platinum 8488C, Linux, torch 2.15.0+cpu, numba
0.68.1, 2 threads): every exact case gave the shipped hash four ways: with native AVX-512 code, with
Truestar's kernels compiled for AVX2 (`NUMBA_CPU_NAME=znver3`, AVX-512 features off), with torch's
kernels capped at AVX2 (`ATEN_CPU_CAPABILITY=avx2`, `MKL_ENABLE_INSTRUCTIONS=AVX2`,
`ONEDNN_MAX_CPU_ISA=AVX2`), and with both. The shipped hashes were recorded on another Linux x86_64
machine. No exact case calls a torch op whose rounding depends on the instruction set: `arith`,
`row_sum_spread`, `linear` and `norms` run only Truestar's kernels; `ordering_ties` runs torch's
sort, topk, argmax and argmin (4 library steps) and `casts` runs its casts through torch (2 fallback
and 1 library steps: dtype conversions, trunc, comparisons), operations with one correct result.
Not run for the selftest: arm64, macOS and Windows CPUs. A program outside the selftest that runs torch math (matmul through MKL, log_softmax,
exp) can give other bits on another CPU instruction set: [BACKENDS.md](BACKENDS.md) has the measured
`mlp_train` case.

`transcendental`'s CPU hash was re-recorded for 0.4 (`bce220b3cb84...` to `7cb5ebe8723f...`).
The old one was recorded with the 0.3.0 C math library path; the 0.3.1 functions of cpu_math
changed it, so until this re-record every machine reported TS2103. Measured: on that Xeon the hash
moves exactly at the merge that brought cpu_math in (its first parent gives the old hash, the merge
the new one); the new hash is the same in all four modes above and on an AMD Zen 5 Windows PC
(torch 2.13.0+cpu), within 5.3e-8 of float64 against its bound of 1e-5 everywhere.

| case | tier | what it covers |
|---|---|---|
| `arith` | exact | add, sub, mul, div and sqrt in one fused expression |
| `row_sum_spread` | exact | a 1024 term sum with exponents from 2^-60 to 2^60 and both signs (SEM-SUM-3, SEM-SUM-4) |
| `linear` | exact | a contraction with a bias: K 96, a fixed K order |
| `norms` | exact | layer norm and rms norm |
| `transcendental` | bounded | softmax, gelu, tanh and log softmax |
| `ordering_ties` | exact | stable sort, topk, argmax and argmin on rows full of ties |
| `casts` | exact | round to nearest even into float16 and bfloat16 (halfway cases, overflow), truncation into int32 |

The rules each case exercises are listed by `truestar selftest --list --format json` (field `rules`,
ids of [SEMANTICS.md](SEMANTICS.md)).

## Codes and exit status

| code | meaning | exit |
|---|---|---|
| TS2100 | the case passed | 0 |
| TS2101 | an exact case's bits differ from the shipped hash, or two calls differ | 1 |
| TS2102 | beyond its bound, refused, raised, or not verified | 1 |
| TS2103 | a bounded case is within bound with other bits than shipped | 0 |
| TS2104 | with `--against`: a case changed bits or status since the earlier record (an exact case fails the run) | 0 or 1 |
| TS2105 | the `--against` record is not a selftest record or fails its seal | 2 |
| TS2204 | with `--on-change`: the stack is unchanged since the last passing run kept; not run | 0 |

Exit 2 also covers usage errors and a device that cannot run here: `--device cuda` without CUDA
(TS1824), the CPU executor without numba (TS022, `pip install "truestar[cpu-kernels]"`).

## Records

`--record PATH` writes the run as JSON (schema `truestar.selftest/1`): the Truestar version, the
environment (platform, CPU, Python, torch, numpy, numba, llvmlite, the CUDA runtime and driver when
present, every `TRUESTAR_*` switch), each case with its status, code, hashes and error, and a seal.
The seal is a SHA256 digest of the content; with a key in `TRUESTAR_SELFTEST_KEY` (or the variable
named by `--key-env`) it is an HMAC, or an Ed25519 signature for a key written `ed25519:<hex>`, the
scheme of [CHANGE_PACK.md](CHANGE_PACK.md). A digest alone proves the record was not edited by
accident, not who wrote it. For a signature anyone can check with a public key, wrap the record:
`truestar attest wrap st.json --key signer` ([ATTEST.md](ATTEST.md#selftest-v1-qualkit-v1)).

`--against OLD` checks the old record's seal (with the same key when one is set), then lists every
environment key and every case whose bits or status changed. An exact case with new bits fails the
run; the environment list says what changed underneath it.

## Scope

The shipped hashes were recorded with `scripts/selftest_expected.py`; the file names the Truestar
version and the platform they were recorded on, and a run reports that version as `expected_for`. A record from
another version is compared case by case and every difference is listed; nothing is waived because
the version changed. The selftest checks the cases it runs, not every program: it is the install
check of [QUALIFICATION.md](QUALIFICATION.md), next to the conformance corpus of
[SEMANTICS.md](SEMANTICS.md) (`tests/conformance/`), which a release runs in full.
[`truestar witness`](WITNESS.md) runs these cases together with the published corpus, tampers one
output by one ulp to show the comparison refuses it, and lists what it cannot check as owed.

GPU cases: `truestar selftest --device cuda` runs the cases with the compiled executor on CUDA,
except `row_sum_spread`: its rules (SEM-SUM-3, SEM-SUM-4) are those of the CPU executor, and a
float32 CUDA kernel sums a row as a float32 tree, which exceeds the CPU bound of 2e-7 on that case). The `cuda:float32` hashes in `expected.json`
were recorded on an NVIDIA A10G (sm_86); an exact CUDA case's bits are its bits on that GPU and
stack, run to run. `arith`, `linear`, `ordering_ties` and `casts` have the CPU bits (the CPU contraction is the
float32 contract, one fused multiply add per product in k order, since 0.3.1). The layer norm of
`norms` does not: its CUDA kernel sums in float32, not in float64 in index order (the rms norm of
`norms` has the CPU bits). `transcendental` is bounded on CUDA as well.

Python: `truestar.selftest.run(device="cpu")` returns the record as a dict;
`compare_records(old, new)` and `verify_record(doc, key=None)` are the comparison and the seal check.
