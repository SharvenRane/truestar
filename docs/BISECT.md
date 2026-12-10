# Numerics bisect, the bits unchanged gate, and the first divergent tensor

Written 2026-11-30.

Three standalone tools answer "did this change alter numerics, where, and since when":

| command | MCP tool | question |
|---|---|---|
| `truestar firstdiff A B` | `first_divergence` | which tensor is the first to differ between two dumps, by how many ULP |
| `truestar bits record`, `truestar bits check` | `bits_check` | did a commit change a model's output bits; fail CI unless the change is acknowledged |
| `truestar bisect` | (CLI only: it runs a command you give it) | which commit, or which environment in an ordered list, first changed the bits |

All three use exact bit equality as the oracle. With Truestar's kernels (deterministic run to run,
batch invariant with `deterministic=True`, the same bits across vendors with `same_bits=True`) a
changed bit is never noise, so there is no threshold to tune and no false alarm from reordering.

To find the layer whose own computation diverges between two recorded runs by splicing one run's
activations into the other, see [DEBUGGER.md](DEBUGGER.md) (`truestar splice`).

## `truestar firstdiff`: read two dumps, name the first difference

```
truestar firstdiff run_a.safetensors run_b.safetensors
truestar firstdiff trainer.jsonl sampler.jsonl
truestar firstdiff a.safetensors b.safetensors --reference ref64.safetensors --order natural
truestar firstdiff old_a.pt old_b.pt --allow-pickle     # pickle dumps you trust, read in a separate process
```

It reads files any stack writes and never runs inside that stack: `.safetensors` (checked after the
load, docs/SAFE_LOADING.md), `.npz`, `.pt` / `.pth` / `.bin` pickle files only with `--allow-pickle`
(`allow_pickle=True` in Python; a dict, list or tuple of tensors, read in a separate process; refused
with TS1980 otherwise, since 0.5), and logprob
dumps (`.jsonl`, one JSON object per sequence with `logprobs` and optionally `tokens`; a `.json`
file may hold a list). Tensors are compared in file order (or `--order natural`, or a file with one
name per line). An order file only sets which tensors come first: tensors it does not list
are still compared after it, and names that are in neither dump are dropped (never echoed).
Identity is byte equality, so +0.0 against -0.0, or two different NaN payloads, are differences
(0 ULP apart, reported with that note). The first one that is not bit identical is named with the number of differing
elements, the largest distance in ULP (exact, on the integer images of the bit patterns; +0 and -0
are 0 ULP apart, a NaN against a number is reported as such), the largest absolute and relative
difference and the first index. With `--reference` (for example a float64 dump) each differing
tensor says which side is closer. For logprob dumps it also gives, per sequence, the first token
position whose logprob bits differ and the first position whose sampled token differs. Exit 0 when
everything is identical, 1 otherwise, 2 on an unreadable file.

Python: `truestar.firstdiff.compare_files(a, b)`, `first_divergence(dict_a, dict_b)`,
`ulp_distance(x, y)`.

## `truestar bits`: the CI gate

```
truestar bits record model.py -o BITS.json --dump      # once, committed with the repository
truestar bits check BITS.json                           # in CI: exit 1 when the bits changed
```

`record` runs the model file (`get_model()`, `get_inputs()`, the `truestar check` contract) and
stores the sha256 of every output. `--engine truestar` (default) compiles the model with Truestar
(`same_bits=True` on a GPU, `deterministic=True` on a CPU); `--engine eager` fingerprints plain
PyTorch, which only makes sense on one machine with deterministic flags. With `--dump`, the outputs
(and with the eager engine every module's output, in execution order) are saved to `BITS.safetensors`
(`BITS.pt`, a pickle, before 0.5: `bits check --allow-pickle` still reads such a dump, or record again).

`check` reruns and compares. A different fingerprint fails the gate unless the acknowledgement file
(default `BITS_ACK.txt` next to `BITS.json`, or `--ack`) has a line containing the new fingerprint,
so a pull request that changes numerics has to say so in a reviewed file. With a dump, the check
writes the new one and names the first module output that changed.

Which model file `check` runs: the one given with `--model`, else the path BITS.json stores. A
path is stored only when the model file is inside the BITS.json folder (as a relative path with no
`..`); a model elsewhere, or on another drive, is recorded with no path and `record` says so, and
`check` then needs `--model`. The MCP tool `bits_check` never uses the stored path.

A GitHub Actions step:

```yaml
- name: Bits unchanged
  run: |
    pip install truestar
    truestar bits check tests/numerics/BITS.json --model tests/numerics/model.py
```

or the composite action in this repository, which also writes a PR receipt and puts its Markdown in
the job summary: `uses: SharvenRane/truestar/actions/bits-unchanged@<commit>` with `bits:
tests/numerics/BITS.json` (docs/RECEIPTS.md).

## `truestar bisect`: since when

```
truestar bisect --good v0.2.0 --bad HEAD -- python tools/dump.py {out}
truestar bisect --pythons envs/torch2.10/python,envs/torch2.11/python -- {python} dump.py {out}
```

Points are the first parent commits from `--good` to `--bad` (each checked out in a temporary
`git worktree`, registered under `.git/worktrees` while it exists and removed after; the working
tree and the branches are not changed), or an ordered list of
interpreters (library versions in separate environments). At each point the command writes a dump
to `{out}`; its bits are compared with the good point's dump. A binary search finds the first point
whose bits differ (about log2 of the number of points runs), then `firstdiff` names the first
tensor that differs in it. A point whose command fails counts as changed and is reported as such. Every run writes into a new
directory under `--workdir` (dumps of an earlier run are never read). A point whose command fails
is skipped, like `git bisect skip`: the search tries the nearest other point, and when only
failing points separate the last good from the first bad one, the result says so.

## Measured (tests/test_edge_tools.py, CPU)

* `firstdiff` on a dump with a one ULP change in `layers.2` and a large change in `layers.10`:
  names `layers.2`, 1 element, 1 ULP, index (1, 3).
* `bits check` after a planted change of one module's scale by 2^-20: exit 1, first changed
  output `l2.out0`; exit 0 once the new fingerprint is in `BITS_ACK.txt`.
* `bisect` over 6 commits with the change planted in the fourth: names that commit and its
  subject, the tensor `l2`, in at most 5 runs.

## Measured across vendors (one laptop, commit 49596184)

`examples/migrate/encoder.py` (the day one two layer causal transformer, portable weights and
inputs, float32), `bits record` on the RTX 5060 Laptop, `bits check` on the Radeon 780M:

| engine | check on the other vendor | first tensor that differs |
|---|---|---|
| truestar (`same_bits`) | UNCHANGED | none |
| eager PyTorch (`--dump`) | CHANGED | blocks.0.n1 (LayerNorm): 12891 of 32768 elements, max 4167 ulp, max abs 7.2e-07; then every later module (17 of 18 tensors differ) |

`firstdiff` on the two eager dumps names the same tensor; `migrate-check` names the same module and
judges it benign ([MIGRATE_CHECK.md](MIGRATE_CHECK.md)). So a BITS.json committed from one GPU
vendor holds on the other with Truestar, and the eager fingerprint cannot be used across vendors.
Raw: [data/edge/](data/edge/firstdiff_eager_rtx5060_vs_radeon780m.json)
(`bits_check_*_rtx5060_on_radeon780m.json`, `firstdiff_eager_rtx5060_vs_radeon780m.json`).

## Measured across torch versions (16 core Linux server, CPU, 2026-11-30, commit 7e7cc2c1)

`truestar bisect --pythons` over four environments, torch 2.5.1, 2.8.0, 2.11.0 and 2.15.0 (CPU
wheels, Python 3.12), with a seeded two block transformer that dumps every module output
(`dump.py` in the run directory, torch only): the first and the last point gave the same bits
(5bc6ebca), so the bisect stops with "no change" after 2 runs. On that CPU and model, eager
PyTorch kept its bits across these four releases. Limit: like `git bisect`, it assumes one change
point; a change that a later version reverts is not found when the end points agree.

Prior work: OpGuard (OSDI 2026) uses bitwise alignment as the oracle in an in house system; vLLM
and NVIDIA published a first divergent operator agent skill on 2026-10-14; TAO localizes disputes
to one operator. These tools differ in reading any stack's dumps from outside, in running on
Truestar's cross vendor bits, and in the ULP and float64 reference report.
