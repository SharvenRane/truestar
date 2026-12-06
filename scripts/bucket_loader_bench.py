"""Loader throughput: truestar.data.BucketLoader against torch's DataLoader with a bucket batch sampler
(the same buckets, batch sizes and per item work), samples per second over whole epochs.

    PYTHONPATH=src python scripts/bucket_loader_bench.py --items 6000 --epochs 3 --workers 0,2

Items are synthetic latents of 4 resolutions (and a video clip shape) made from the index with a
little numpy work each (a keyed flip), so the loaders, not a disk, are measured. Prints one row per
(loader, workers) with the median epoch rate and the epoch digest equality across worker counts.
"""

import argparse
import hashlib
import json
import statistics
import time

import numpy as np
import torch

from truestar.data import BucketLoader

SHAPES = [(16, 32, 32), (16, 32, 64), (16, 64, 32), (16, 8, 16, 16)]
SIZES = {SHAPES[0]: 16, SHAPES[1]: 8, SHAPES[2]: 8, SHAPES[3]: 8}


class Latents:
    def __init__(self, n):
        self.n = n
        self.base = {s: np.random.default_rng(0).standard_normal(s).astype(np.float32) for s in SHAPES}

    def __len__(self):
        return self.n

    def key(self, i):
        return SHAPES[(i * 7 + i // 5) % len(SHAPES)]

    def __getitem__(self, i):
        x = self.base[self.key(i)] * np.float32(1.0 + (i % 13) / 13.0)
        return (x[..., ::-1].copy() if i % 2 else x.copy()), np.int64(i)


class TorchBucketSampler(torch.utils.data.Sampler):
    """The same plan as BucketLoader (world 1), so both serve the same batches."""

    def __init__(self, loader):
        self.loader = loader
        self.epoch = 0

    def __iter__(self):
        for _, idx in self.loader.plan(self.epoch):
            yield idx.tolist()
        self.epoch += 1

    def __len__(self):
        return len(self.loader)


def epoch_digest(batches):
    h = hashlib.sha256()
    n = 0
    for x, i in batches:
        h.update(np.asarray(i).tobytes())
        h.update(np.asarray(x)[:, :1].tobytes())
        n += len(i)
    return h.hexdigest()[:16], n


def run(make, epochs):
    rates, digests = [], []
    for e in range(epochs):
        t0 = time.perf_counter()
        d, n = epoch_digest(make(e))
        rates.append(n / (time.perf_counter() - t0))
        digests.append(d)
    return statistics.median(rates[1:] if len(rates) > 2 else rates), digests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--workers", default="0,2")
    ap.add_argument("--json")
    a = ap.parse_args()
    src = Latents(a.items)
    keys = [src.key(i) for i in range(a.items)]
    rows = []
    for w in [int(x) for x in a.workers.split(",")]:
        mode = "process" if w else "thread"
        ts = BucketLoader(src, SIZES, keys, seed=1, workers=w, mode=mode)
        it = {"n": 0}

        def ts_epoch(e, ts=ts):
            return ts.batches(e)
        r, d = run(ts_epoch, a.epochs)
        rows.append({"loader": "truestar BucketLoader" + (" shm" if w else ""), "workers": w, "samples_per_s": r,
                     "digests": d})
        ts.close()
        ref = BucketLoader(src, SIZES, keys, seed=1)
        sampler = TorchBucketSampler(ref)
        dl = torch.utils.data.DataLoader(src, batch_sampler=sampler, num_workers=w,
                                         persistent_workers=bool(w))

        def torch_epoch(e, dl=dl, sampler=sampler):
            sampler.epoch = e
            return iter(dl)
        r, d = run(torch_epoch, a.epochs)
        rows.append({"loader": "torch DataLoader + bucket batch sampler", "workers": w, "samples_per_s": r,
                     "digests": d})
        del it
    for row in rows:
        print(f"{row['loader']:42s} workers {row['workers']}: {row['samples_per_s']:9.0f} samples/s  "
              f"digests {row['digests']}")
    same = len({tuple(r["digests"]) for r in rows}) == 1
    print("same batches in every row:", same)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"rows": rows, "same_batches": same, "items": a.items, "epochs": a.epochs}, f, indent=1)


if __name__ == "__main__":
    main()
