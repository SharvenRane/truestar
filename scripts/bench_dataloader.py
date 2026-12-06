"""Data loader throughput: truestar.data.Loader (this tree and a base commit) against
torch.utils.data.DataLoader on equal settings, CPU only.

Cases (batch 256, shuffled, process workers for both loaders, the same data built from seed 0):

* ``numeric``: float32 rows of 128 features and an int64 label, in memory. truestar
  ``ArraySource``; torch ``TensorDataset``.
* ``image``: one Python map style dataset class, used by both loaders: uint8 ``[3, 64, 64]``
  images scaled to float32 per sample, and an int label. truestar takes the per sample path and its
  own collate; torch its default collate.
* ``image_aug``: uint8 ``[3, 32, 32]`` images with pad 4, random crop and random flip. truestar
  ``ArraySource`` with the keyed ``RandomCropFlip``; torch a dataset drawing the same augmentation
  from torch's generator.

Each cell (loader, case, workers) runs in its own process: one warm epoch (starts the workers),
then ``--epochs`` timed epochs. ``--rounds`` rounds run every cell once each, in an order that
changes per round, so the base tree, this tree and torch are interleaved; the table shows the
median samples/s over all timed epochs of a cell (rounds x epochs, at least 20).

Before timing, the sha256 of epochs 0 and 1 of every case with 0 and 4 workers must be the same for
the base tree and this tree (the same samples, the same order, the same bits), else nothing is timed.

    python scripts/bench_dataloader.py --base <git ref> [--rounds 5 --epochs 4 --workers 0,2,4,8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import benchspec as BS  # noqa: E402  (bench gate: per case preflight)
B = 256
SIZES = {"numeric": 100_000, "image": 20_000, "image_aug": 50_000}
CASES = tuple(SIZES)


# ----------------------------------------------------------------------------- the data and datasets
def make(case, n):
    import numpy as np

    g = np.random.default_rng(0)
    y = (np.arange(n) % 10).astype(np.int64)
    if case == "numeric":
        return g.standard_normal((n, 128)).astype(np.float32), y
    if case == "image":
        return g.integers(0, 256, (n, 3, 64, 64), dtype=np.uint8), y
    return g.integers(0, 256, (n, 3, 32, 32), dtype=np.uint8), y


class Images:
    """A user's map style dataset: per sample conversion to float32, the same class for both loaders."""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        import numpy as np

        return self.x[i].astype(np.float32) * np.float32(1 / 255), int(self.y[i])


class TorchAug:
    """pad 4, random crop, random flip, drawn from torch's per worker generator."""

    def __init__(self, x, y, pad=4):
        self.x, self.y, self.pad = x, y, pad

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        import numpy as np
        import torch

        img, p = self.x[i], self.pad
        c, h, w = img.shape
        dy, dx = (int(v) for v in torch.randint(0, 2 * p + 1, (2,)))
        flip = int(torch.randint(0, 2, ()))
        padded = np.zeros((c, h + 2 * p, w + 2 * p), dtype=img.dtype)
        padded[:, p:p + h, p:p + w] = img
        out = padded[:, dy:dy + h, dx:dx + w]
        if flip:
            out = out[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(out)), int(self.y[i])


def build(impl, case, workers):
    x, y = make(case, SIZES[case])
    if impl == "torch":
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        ds = {"numeric": lambda: TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
              "image": lambda: Images(x, y), "image_aug": lambda: TorchAug(x, y)}[case]()
        return DataLoader(ds, B, shuffle=True, num_workers=workers, generator=torch.Generator().manual_seed(0),
                          persistent_workers=workers > 0)
    from truestar.data import ArraySource, Loader, RandomCropFlip

    src = Images(x, y) if case == "image" else ArraySource(x, y)
    t = RandomCropFlip(4) if case == "image_aug" else None
    return Loader(src, B, seed=0, transform=t, workers=workers, mode="process" if workers else "thread")


# ----------------------------------------------------------------------------- one process per cell
def cell(impl, case, workers, epochs):
    import torch

    torch.set_num_threads(1)
    ld = build(impl, case, workers)
    n = SIZES[case]
    times = []
    for e in range(epochs + 1):
        t = time.perf_counter()
        for _b in ld:
            pass
        if e:
            times.append(time.perf_counter() - t)
    if hasattr(ld, "close"):
        ld.close()
    print(json.dumps({"rates": [n / s for s in times]}))


def raw_rounds(rates):
    """The rates as raw samples for benchspec, one row per case and worker count with its sides:
    {case/workers: {impl: [[samples/s of one epoch], ...]}}, one list per timed epoch (the
    truestar_bench_stop.Row raw layout per side)."""
    out = {}
    for (impl, case, w), v in rates.items():
        out.setdefault(f"{case}/{w}", {})[impl] = [[float(x)] for x in v]
    return out


def digests(case, workers):
    import torch

    ld = build("ts", case, workers)
    out = []
    for _ in range(2):
        h = hashlib.sha256()
        for b in ld:
            for t in b:
                h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
                h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
        out.append(h.hexdigest())
    ld.close()
    print(json.dumps(out))


# ----------------------------------------------------------------------------- driver
def run(src, *args):
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, os.path.abspath(__file__), *args], env=env, capture_output=True,
                       text=True, timeout=1800)
    if r.returncode:
        raise RuntimeError(f"{args} failed:\n{r.stderr[-3000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def base_tree(ref):
    d = tempfile.mkdtemp(prefix="loaderbench-base-")
    tar = os.path.join(d, "src.tar")
    subprocess.run(["git", "-C", REPO, "archive", "-o", tar, ref, "src"], check=True)
    with tarfile.open(tar) as t:
        t.extractall(d, filter="data")
    sha = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", ref], capture_output=True, text=True,
                         check=True).stdout.strip()
    return os.path.join(d, "src"), sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="git ref of the tree to compare against (omit: this tree and torch only)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--workers", default="0,2,4,8")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--out", default="")
    ap.add_argument("--cell", nargs=3, metavar=("IMPL", "CASE", "WORKERS"))
    ap.add_argument("--digest", nargs=2, metavar=("CASE", "WORKERS"))
    a = ap.parse_args()
    if a.cell:
        return cell(a.cell[0], a.cell[1], int(a.cell[2]), a.epochs)
    if a.digest:
        return digests(a.digest[0], int(a.digest[1]))

    here = os.path.join(REPO, "src")
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip() or "worktree"
    trees = {"after": here}
    if a.base:
        trees["before"], base_sha = base_tree(a.base)
    cases = [c for c in a.cases.split(",") if c]
    ws = [int(w) for w in a.workers.split(",") if w]

    # bitwise: the same epochs from both trees, before anything is timed
    det = {}
    for c in cases:
        for w in (0, 4):
            got = {k: run(src, "--digest", c, str(w)) for k, src in trees.items()}
            det[f"{c}/w{w}"] = got
            if len({json.dumps(v) for v in got.values()}) != 1:
                print(f"BITWISE MISMATCH {c} workers {w}: {got}")
                sys.exit(1)
    print(f"bitwise: epochs 0 and 1 equal for {sorted(trees)} on {len(det)} case/worker pairs")

    impls = [k for k in ("before", "after") if k in trees] + ["torch"]
    rates = {(i, c, w): [] for i in impls for c in cases for w in ws}
    keys = list(rates)
    gates = []
    for r in range(a.rounds):
        order = keys[r % len(keys):] + keys[:r % len(keys)]
        if r % 2:
            order = order[::-1]
        for i, c, w in order:
            src = trees.get(i, here)
            pre = BS.gate_case(f"{i} {c} workers {w} round {r}")   # inside the gate: per timed cell
            if pre is not None:
                gates.append({"case": f"{i}/{c}/{w}/{r}", "preflight": pre})
            rates[(i, c, w)] += run(src, "--cell", i, c, str(w), "--epochs", str(a.epochs))["rates"]
    med = {k: statistics.median(v) for k, v in rates.items()}

    import platform
    print(f"{platform.platform()} cpus {os.cpu_count()} python {platform.python_version()}; "
          f"after {head}" + (f", before {base_sha}" if a.base else "") +
          f"; median of {a.rounds * a.epochs} epochs, samples/s")
    hdr = "| case | workers |" + ("".join(f" {i} |" for i in impls)) + (" after/before |" if a.base else "") + \
          " after/torch |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for c in cases:
        for w in ws:
            row = f"| {c} | {w} |" + "".join(f" {med[(i, c, w)] / 1e3:,.1f}k |" for i in impls)
            if a.base:
                row += f" {med[('after', c, w)] / med[('before', c, w)]:.2f} |"
            row += f" {med[('after', c, w)] / med[('torch', c, w)]:.2f} |"
            print(row)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"machine": platform.platform(), "cpus": os.cpu_count(), "after": head,
                       "before": base_sha if a.base else None, "batch": B, "sizes": SIZES,
                       "rounds": a.rounds, "epochs": a.epochs, "determinism": det,
                       "rates": {"/".join(map(str, k)): v for k, v in rates.items()},
                       "raw": raw_rounds(rates),
                       "raw_unit": "samples/s",
                       "median": {"/".join(map(str, k)): v for k, v in med.items()},
                       **({"gate_cases": gates} if gates else {})}, f, indent=1)


if __name__ == "__main__":
    main()
