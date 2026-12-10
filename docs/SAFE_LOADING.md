# Safe loading

Written 2026-11-30. Defaults widened in 0.5 (row 05-24, audit TL-18, 2026-12-08): the spike watch
run folder, `truestar firstdiff` dumps, `truestar bits` dumps and the `from_pretrained` opt in.

Truestar reads tensors from files only through formats that hold data and nothing else, and checks
every load against an independent read of the file. Code: `src/truestar/interop/safeload.py`,
tests: `tests/test_safeload.py`.

## Why pickle is refused

A pickle file (`torch.save` output, `pytorch_model.bin`, `.pt`, `.pth`, `.ckpt`) can run code
when it is read. `torch.load(weights_only=True)` narrows what a pickle may build, but its restricted
unpickler had a memory corruption bug of its own before torch 2.10 (CVE-2026-24747, fixed in
2.10.0), and pickle scanners have been bypassed repeatedly. Truestar's oldest supported torch is
2.8, so `weights_only=True` alone is not enough.

| file | default | how it is read |
|---|---|---|
| `.safetensors` | read | Truestar's reader; the header is validated before any byte is used |
| `.npy`, `.npz` | read | `numpy.load(allow_pickle=False)`: object arrays are refused by NumPy |
| pickle (`.pt`, `.bin`, ...) | refused, TS1980 | with `allow_pickle=True` / `--allow-pickle` only, see below |
| anything else | refused, TS1984 | |

The format is decided from the file's first bytes, never from its name, so a pickle renamed to
`.safetensors` is still refused.

## Opting in for a file you trust

```
truestar convert-weights old.pt new.safetensors --allow-pickle
```

converts once and checks the written file against the loaded values. In Python,
`truestar.interop.safeload.load_tensors(path, allow_pickle=True)` does the same without writing.
The pickle is read with `torch.load(weights_only=True)` in a separate Python process started
isolated (`python -I`: no working folder, PYTHON* variables or user site on its import path, a fresh
temporary working folder, so a stray `torch.py` beside the file never runs), which writes the tensors
to a temporary safetensors file; this process reads only that file and checks the tensors against an
independent read of it. State dict keys with dots (`0.weight`, `model.layers.0...`) are kept as
they are. A hostile file
that gets past the restricted unpickler can still corrupt or run code in the child, which runs
with your rights: the child is isolation, not a sandbox. On torch older than 2.10 the opt in also
warns with TS1981.

`tests/test_safeload.py::test_a_hostile_pickle_runs_no_code_with_or_without_the_opt_in` plants a
pickle whose `__reduce__` creates a file: it is refused without the opt in (TS1980) and refused
by the restricted unpickler with it (also TS1980, since 2026-11-30), and the file is never created.

## Safetensors first

Where a safetensors file and a pickle file can stand for the same tensors, the safetensors one is
read and the pickle is never opened, with or without the opt in:

* a model folder with `model.safetensors` (or its sharded index) and a `pytorch_model.bin`;
* a spike watch run folder with `ckpt_N.safetensors` and `ckpt_N.pt` (or `batches/N.*`).

`tests/test_safeload05.py` plants a pickle that would create a file when unpickled beside the
safetensors weights in both cases, and checks the file is never created.

## Where it applies

* `truestar.models.from_pretrained`: safetensors first. A folder that holds only pickle weights is
  TS1980 naming the files, the convert command and the opt in (before 2026-11-30 it was a generic
  TS1395). Since 0.5, `from_pretrained(path, allow_pickle=True)` reads such a folder
  (`pytorch_model.bin`, or the shards a `pytorch_model.bin.index.json` names) through the separate
  process reader, with the same float64 check; `lm.info.load_check["files"]` holds each pickle
  file's sha256.
* `truestar replay` (`truestar.spikes`, audit TL-18): the spike watch writes its checkpoints and
  batches as safetensors (`ckpt_N.safetensors`, `batches/N.safetensors`, optimizer settings kept in
  the structure metadata) and appends each file's sha256 to the run folder's `sha256.jsonl` as it
  writes it. Replay reads them checked after the load (NaN and infinity kept, since a diverged
  checkpoint is what it explains) and refuses a file whose sha256 is not the recorded one with
  TS1985. A run folder written before 0.5 holds `.pt` pickle files: TS1980 unless
  `replay(..., allow_pickle=True)` or `truestar replay RUN --step N --allow-pickle`.
* `truestar firstdiff` and `truestar.firstdiff.load_dump`: `.safetensors` dumps checked after the load
  (NaN kept); `.pt`, `.pth`, `.bin` only with `--allow-pickle` / `allow_pickle=True` (before 0.5
  they were read with `torch.load(weights_only=True)` in process).
* `truestar bits record --dump` writes `BITS.safetensors` (before 0.5 `BITS.pt`); `bits check`
  reads an old `BITS.pt` only with `--allow-pickle`. `truestar bisect` reads the dumps the user's
  own command writes into the folder it makes for the run with the opt in set, since that command
  runs as the user anyway.
* `truestar run model.tstar INPUTS` and `truestar conform --inputs`: inputs as `.safetensors`
  (written by `truestar.interop.safeload.save_structured`, which keeps lists and dicts) or `.npz`;
  `.pt` only with `--allow-pickle`. `truestar run -o out.safetensors` writes safetensors.
* `truestar prefixcheck`: `.safetensors` and `.npz` dumps; `.pt` dumps with `--allow-pickle`.
* `truestar.nn.load_params`, `step.load`, `lora.load_adapters`, `interop.load_file`: already
  safetensors only.

`.npy` and `.npz` arrays are checked against their bytes found by parsing each `.npy` header by hand
(little endian C order; other layouts are listed as skipped, not as checked).

Not changed: the cross chip fingerprint trusts a sha256 manifest kept in the same folder; use it
only on folders you wrote. Truestar's own temporary payloads (repro scripts, parallel workers, the
cross chip fingerprint data with its sha256 manifest, `truestar migrate-check` output) are files
Truestar wrote itself in a folder it created, and a repro script is code you run anyway. They still
use `torch.load`. (`truestar replay` was on this list until 0.5; see above.)

## Changed files after a load

The float64 check compares the loaded tensors with the file's own bytes, so it catches a load that
changes a value (TS1983) but not a file whose bytes were changed before the load, unless the change
makes a value NaN or infinite (TS1982). For files Truestar writes and reads back later, the sha256
recorded at write time closes that gap: `load_tensors(path, expect_sha256=...)` and
`load_structured(path, expect_sha256=...)` refuse other bytes with TS1985 before parsing anything.
The spike watch records one per file; `tests/test_safeload05.py` flips one bit of a finite weight in a
checkpoint (TS1985) and plants a one ulp reader change in another load (TS1983).

## The float64 check after a load

Every load is compared with an independent read of the same file: the bytes are read again with
plain file I/O and decoded by the format's rules alone, then compared with the loaded tensors.

* A tensor loaded in its stored dtype must be byte for byte the stored bytes, which means equal in
  float64 too.
* A tensor loaded into another dtype must equal the stored value, widened to float64, rounded once to
  the loaded dtype.
* NaN or infinity in a floating point tensor, FP8 (e4m3fn, e5m2) included, is TS1982 (`allow_nonfinite=True`, or `check=False` for
  `from_pretrained`, loads it anyway).
* A difference is TS1983: the reader, an offset or a dtype conversion is wrong. Planted reader bugs
  of one ulp in one value and of every value read one element late are both refused
  (`test_a_planted_reader_bug_is_ts1983`).
* The sha256 of every file read is kept (`lm.info.load_check["files"]`), so a run manifest can name
  exactly which bytes were loaded.

Cost, measured 2026-11-30 on the PC (Windows, CPU, warm file cache, PROVISIONAL: the owner's machine
by day), `from_pretrained` of SmolLM2-360M (290 tensors, 724 MB of bfloat16): 0.27 s without the
check, 0.87 to 0.94 s with it (the check part 0.68 to 0.71 s, the file hash on a thread alongside).
The first version, which widened every tensor to float64, took 3.2 to 5.6 s; comparing bytes when the
dtype is the stored one gives the same verdict.
