# Load data the same way on every machine

`truestar.data.Loader` makes every batch a pure function of the seed, the epoch, the rank, the
world size, the batch number and the data. The number of workers, the machine and an interruption
change nothing. This page shows the three consequences you rely on: workers do not change batches,
ranks split the data without overlap, and a run resumes in the middle of an epoch. Every block runs,
in order, as one script on a CPU (`tests/test_tutorials.py`).

## 1. A loader

```python
import numpy as np
import torch

from truestar.data import ArraySource, Loader, RandomCropFlip

x = np.arange(40 * 3 * 8 * 8, dtype=np.float32).reshape(40, 3, 8, 8)
y = np.arange(40, dtype=np.int64)
loader = Loader(ArraySource(x, y), 8, seed=0, transform=RandomCropFlip(2))
print(len(loader), "batches per epoch")
first = next(iter(loader))
print([tuple(t.shape) for t in first], first[1].tolist())
```

`ArraySource` serves sample `i` as `(x[i], y[i])`. The transform is called with a key made from
the seed, the epoch and the sample index, so a sample gets the same crop and flip in any batch.

## 2. Workers do not change the batches

```python
def digest(ld):
    return [(b[0].sum().item(), b[1].tolist()) for b in ld]


plain = digest(Loader(ArraySource(x, y), 8, seed=0, transform=RandomCropFlip(2)))
threaded = digest(Loader(ArraySource(x, y), 8, seed=0, transform=RandomCropFlip(2), workers=3, mode="thread"))
assert plain == threaded
print("0 workers and 3 threads give the same", len(plain), "batches")
```

## 3. Ranks split the data

Rank `r` of `W` takes every `W`th position of the epoch's order. Together the ranks serve each
sample once.

```python
seen = []
for rank in range(2):
    ld = Loader(ArraySource(x, y), 4, seed=0, rank=rank, world=2)
    seen.append([int(i) for b in ld for i in b[1]])
assert not set(seen[0]) & set(seen[1]) and sorted(seen[0] + seen[1]) == list(range(40))
print("rank 0 got", len(seen[0]), "samples, rank 1 got", len(seen[1]), "no overlap, none dropped")
```

## 4. Resume in the middle of an epoch

`state_dict()` is plain JSON: the settings, a fingerprint of the data, the epoch and how far the
epoch got. A new loader that loads it serves exactly the batches the old one would have.

```python
import json

a = Loader(ArraySource(x, y), 8, seed=3)
it = iter(a)
taken = [next(it)[1].tolist() for _ in range(2)]
saved = json.loads(json.dumps(a.state_dict()))       # what a checkpoint stores
rest_a = [b[1].tolist() for b in it]

b = Loader(ArraySource(x, y), 8, seed=3)
b.load_state_dict(saved)
rest_b = [t[1].tolist() for t in b]
assert rest_a == rest_b and len(taken) + len(rest_b) == len(a)
print("resumed after", len(taken), "batches; the remaining", len(rest_b), "batches are identical")
```

Loading a state saved with other settings (seed, batch size, rank, world) raises TS1382, and a
changed dataset raises TS1383; `truestar explain TS1382` says what to change.

## Where next

* The full contract, process workers with shared memory and streaming sources: [DATA.md](../DATA.md).
* Save the loader position with the training state: [train.md](train.md).
* Every name used here: [truestar.data](../api/truestar_data.md).
