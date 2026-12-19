"""Scoring v2, group A8 (data loaders, kind data): Truestar, PyTorch and JAX in one gate pass. Unit
samples/s, higher is better.

    PYTHONPATH=src python scripts/bench_run.py --result OUT/v2_A8.json -- \\
        scripts/bench_v2_a8.py --out OUT/v2_A8.json [--sets ts,pt,jx] [--rows substr,...]
    python scripts/bench_v2_a8.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl

ts rows (``<case> w<workers>``): the cells of scripts/bench_dataloader.py, batch 256, shuffled, the same
data (bench_dataloader.make, numpy seed 0), 0 / 2 / 4 / 8 process workers, CPU only:
  numeric    float32 rows of 128 features + int64 label (100k), gathered per batch
  image      uint8 [3, 64, 64] scaled to float32 PER SAMPLE (the map style dataset semantics), 20k
  image_aug  uint8 [3, 32, 32], pad 4, random crop, random flip (uint8 out), 50k
  torch: bench_dataloader.build("torch") (DataLoader, persistent workers) as side dataloader;
  Truestar: bench_dataloader.build("ts") (truestar.data.Loader) as side loader; both timed by
  bench_dataloader.cell. JAX (no grain): a numpy pipeline, persistent forked process workers writing
  each batch into a ring of shared memory slots, prefetch 2 per worker, handed to jax.device_put:
  device_put_cpu (jax's CPU device, the host placement the other loaders give) and, on a GPU machine,
  device_put_gpu_prefetch2 (2 batches in flight; on a CPU only machine that side cannot exist and the
  row says so in its notes).
pt / jx rows, all three frameworks, JPEG decode with Pillow per sample (decode_jpeg, one function for all;
the fair decode kept by the coordinator 2026-12-16), float32 / 255, every batch
delivered on the GPU (bench_v2_s2s7a8_prep.py a8_jpeg224 / a8_jpeg64):
  A8_pt jpeg224 B64 w4 to cuda    4096 JPEGs 224x224 (quality 90), batch 64, 4 workers
  A8_jx jpeg64 B256 w4 to cuda    20000 JPEGs 64x64, batch 256, 4 workers
  torch DataLoader(pin_memory, persistent_workers, 4 workers) + .to("cuda", non_blocking=True)
  (dataloader_pinned_persistent); Truestar Loader(workers=4, mode="process", pin_memory=True,
  device="cuda") (loader_process_pinned_cuda); JAX the numpy pipeline (HWC) with device_put.
  uint8 sides (coordinator fairness ruling 2026-12-09: the same choice open to every framework, each its
  own cell): the workers ship the decoded uint8 image and the GPU turns it into float32 x float32(1/255),
  bit equal batch for batch to the framework's float side (proof: scripts/bench_a8_bitset.py). The
  workers ship the image as decoded, [H, W, 3] (0.7: no transpose in the worker on any side).
  torch dataloader_pinned_persistent_u8_gpuscale: the same DataLoader over uint8 [H, W, 3], then
  .to("cuda", non_blocking=True).permute(0, 3, 1, 2).contiguous().float().mul_(1/255); JAX
  device_put_gpu_prefetch2_u8_jitscale: uint8 HWC device_put from the slots, then a jitted
  astype(float32) * (1/255) (JAX keeps HWC, as its float side does); Truestar
  loader_process_pinned_cuda_u8_devscale: Loader(..., device_scale={0: 1/255}, device_permute={0: (0, 3, 1,
  2)}). Scoring takes each framework's best side.
ts image rows, whole batch sides (coordinator ruling 2026-12-16: every framework gets its own whole batch
cell, built the same way; docs/BENCHMARKING.md section 3 says so):
the batch's uint8 images are gathered and turned into float32 x float32(1/255) in one multiply per batch
instead of one per sample, bit equal batch for batch to the framework's per sample side (proof:
scripts/bench_a8_bitset.py image). torch dataloader_getitems_whole_batch: the dataset's __getitems__
(indices) gives the whole batch, the DataLoader passes it through; Truestar loader_whole_batch: ArraySource
and the ScaleToFloat32 transform (its batch form); JAX device_put_*_whole_batch: the numpy pipeline fills
the slot with one multiply.

Method as bench_dataloader.py: every (row, round) cell runs in its own process: one warm epoch, then
EPOCHS timed epochs; ROUNDS rounds, cells interleaved (rotated, every second round reversed); the gate
case (bench_v2_common.gate_case) runs right before every cell. A side's value is the median samples/s
over all its timed epochs; ``rounds`` / ``raw`` hold each round's median.
"""

from __future__ import annotations

import io
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
import bench_v2_s2s7a8_common as K  # noqa: E402
import bench_v2_s2s7a8_prep as P  # noqa: E402
import bench_dataloader as BD  # noqa: E402  (no torch at import)

GROUP = "A8"
PREP = ("a8",)
SMOKE = C.SMOKE
ROUNDS = 1 if SMOKE else 5
EPOCHS = 1 if SMOKE else 4
B_TS = BD.B
UNIT = "samples/s"
TS_ROWS = [(c, w) for c in BD.CASES for w in (0, 2, 4, 8)]
JPEG_ROWS = [("pt", "A8_pt jpeg224 B64 w4 to cuda", "a8_jpeg224", 64, 4),
             ("jx", "A8_jx jpeg64 B256 w4 to cuda", "a8_jpeg64", 256, 4)]
SIDE_OF = {"torch": "dataloader", "truestar": "loader"}          # ts rows, bench_dataloader.cell
GPU_SIDE, CPU_SIDE = "device_put_gpu_prefetch2", "device_put_cpu"
U8 = "u8"                       # the 5th cell argument of a JPEG row's uint8 cell
WHOLE = "whole"                 # the 5th cell argument of a ts image row's whole batch cell
WHOLE_SUFFIX = "_whole_batch"
WHOLE_SIDE = {"jax": GPU_SIDE + WHOLE_SUFFIX, "torch": "dataloader_getitems" + WHOLE_SUFFIX,
              "truestar": "loader" + WHOLE_SUFFIX}
U8_SIDE = {"jax": GPU_SIDE + "_u8_jitscale", "torch": "dataloader_pinned_persistent_u8_gpuscale",
           "truestar": "loader_process_pinned_cuda_u8_devscale"}
NO_GPU_NOTE = ("no GPU on this machine: jax.device_put to a GPU cannot exist here (the row's GPU side is "
               "not attempted; device_put_cpu is the host placement side)")


def cells_of(fw, sets, rows):
    """(set, row label, cell args) of one framework's child, in a fixed order."""
    cells = []
    if "ts" in sets:
        for c, w in TS_ROWS:
            cells.append(("ts", f"{c} w{w}", ("ts", c, str(w), str(B_TS))))
            if c == "image":
                cells.append(("ts", f"{c} w{w}", ("ts", c, str(w), str(B_TS), WHOLE)))
    for set_, label, payload, B, w in JPEG_ROWS:
        if set_ in sets:
            cells.append((set_, label, ("jpeg", payload, str(w), str(B))))
            cells.append((set_, label, ("jpeg", payload, str(w), str(B), U8)))
    return [c for c in cells if K.want(rows, c[1])]


def round_order(cells, r):
    """bench_dataloader.py's interleaving: rotate by the round, reverse every second round."""
    if not cells:
        return []
    order = cells[r % len(cells):] + cells[:r % len(cells)]
    return order[::-1] if r % 2 else order


# ----------------------------------------------------------------------------- JPEG dataset (torch, Truestar)
def decode_jpeg(buf):
    """Pillow decode to uint8 [H, W, 3], the one decode of every side. The format is named (no probing of
    other formats) and an image that already is RGB skips convert(), which would only copy it: the same
    pixels as np.asarray(Image.open(...).convert("RGB")) for every image of both sets (dev 0.7: 64 px
    about 7 percent less per sample)."""
    from PIL import Image
    im = Image.open(io.BytesIO(buf), formats=("JPEG",))
    return np.asarray(im if im.mode == "RGB" else im.convert("RGB"))


class JpegDS:
    """Map style dataset for torch and Truestar: JPEG decode per sample, float32 [3, H, W] / 255."""

    def __init__(self, data, offs, y):
        self.data, self.offs, self.y = data, offs, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        a = decode_jpeg(self.data[self.offs[i]:self.offs[i + 1]].tobytes())
        return np.ascontiguousarray(np.multiply(a.transpose(2, 0, 1), np.float32(1 / 255), dtype=np.float32)), int(self.y[i])


class JpegU8DS(JpegDS):
    """The uint8 sides of torch and Truestar: the same decode, uint8 [H, W, 3] as decoded (no transpose in
    the worker, like the JAX side); the GPU turns the batch into float32 [N, 3, H, W] x float32(1/255)."""

    def __getitem__(self, i):
        return decode_jpeg(self.data[self.offs[i]:self.offs[i + 1]].tobytes()), int(self.y[i])


# ----------------------------------------------------------------------------- the numpy pipeline (JAX side)
class Producer:
    """Fills the output arrays of one batch from sample indices (runs in a worker or in the caller)."""

    def __init__(self, case, payload, seed=0):
        self.case, self.p, self.seed = case, payload, seed
        if case == "numeric":
            self.specs = [((128,), np.float32), ((), np.int64)]
        elif case in ("image", "image_whole"):
            self.specs = [((3, 64, 64), np.float32), ((), np.int64)]
        elif case == "image_aug":
            self.specs = [((3, 32, 32), np.uint8), ((), np.int64)]
        else:   # jpeg: payload (data, offs, y, px); jpeg_u8: the decoded uint8, scaled on the device
            px = int(payload[3])
            self.specs = [((px, px, 3), np.uint8 if case == "jpeg_u8" else np.float32), ((), np.int64)]

    def fill(self, idx, outs, epoch, bid):
        n = len(idx)
        ox, oy = outs
        if self.case == "numeric":
            x, y = self.p
            np.take(x, idx, axis=0, out=ox[:n])
            np.take(y, idx, out=oy[:n])
        elif self.case == "image_whole":     # the whole batch sides: one gather, one multiply into the slot
            x, y = self.p
            np.multiply(np.take(x, idx, axis=0), np.float32(1 / 255), out=ox[:n], dtype=np.float32)
            np.take(y, idx, out=oy[:n])
        elif self.case == "image":       # per sample conversion: the map style dataset semantics
            x, y = self.p
            s = np.float32(1 / 255)
            for j, i in enumerate(idx):
                np.multiply(x[i], s, out=ox[j], dtype=np.float32)
            np.take(y, idx, out=oy[:n])
        elif self.case == "image_aug":   # pad 4, random crop, random flip, keyed by (seed, epoch, batch)
            x, y = self.p
            rng = np.random.default_rng([self.seed, epoch, bid])
            imgs = x[idx]
            pad = 4
            c, h, w = imgs.shape[1:]
            padded = np.zeros((n, c, h + 2 * pad, w + 2 * pad), np.uint8)
            padded[:, :, pad:pad + h, pad:pad + w] = imgs
            dy = rng.integers(0, 2 * pad + 1, n)
            dx = rng.integers(0, 2 * pad + 1, n)
            flip = rng.integers(0, 2, n).astype(bool)
            for j in range(n):        # one strided slice copy per sample (numpy's cheapest crop)
                v = padded[j, :, dy[j]:dy[j] + h, dx[j]:dx[j] + w]
                ox[j] = v[:, :, ::-1] if flip[j] else v
            np.take(y, idx, out=oy[:n])
        elif self.case == "jpeg_u8":
            data, offs, y, _ = self.p
            for j, i in enumerate(idx):
                ox[j] = decode_jpeg(data[offs[i]:offs[i + 1]].tobytes())
            np.take(y, idx, out=oy[:n])
        else:
            data, offs, y, _ = self.p
            s = np.float32(1 / 255)
            for j, i in enumerate(idx):
                np.multiply(decode_jpeg(data[offs[i]:offs[i + 1]].tobytes()), s, out=ox[j], dtype=np.float32)
            np.take(y, idx, out=oy[:n])


def _worker(prod, conn, shms, B):
    slots = []
    for shm_list in shms:
        slots.append([np.ndarray((B,) + shape, dtype=dt, buffer=sh.buf) for (shape, dt), sh in zip(prod.specs, shm_list)])
    while True:
        msg = conn.recv()
        if msg is None:
            break
        bid, slot, epoch, idx = msg
        prod.fill(idx, slots[slot], epoch, bid)
        conn.send((bid, slot, len(idx)))


class NpLoader:
    """Persistent process workers (fork, started before jax) + shared memory slot ring; batches are
    handed to ``put`` (jax.device_put) in order."""

    def __init__(self, prod, n, B, workers, prefetch=2, seed=0):
        import multiprocessing as mp
        from multiprocessing import shared_memory
        self.prod, self.n, self.B, self.W, self.pf, self.seed = prod, n, B, workers, prefetch, seed
        self.ns = prefetch + 3
        self.pending = {}
        self.procs, self.conns, self.shms = [], [], []
        ctx = mp.get_context("fork")
        for _ in range(workers):
            shm_w = []
            for _s in range(self.ns):
                shm_w.append([shared_memory.SharedMemory(
                    create=True, size=max(1, B * int(np.prod(shape, dtype=np.int64)) * np.dtype(dt).itemsize))
                    for shape, dt in prod.specs])
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(prod, b, shm_w, B), daemon=True)
            p.start()
            self.procs.append(p)
            self.conns.append(a)
            self.shms.append(shm_w)
        self.views = [[[np.ndarray((B,) + shape, dtype=dt, buffer=sh.buf) for (shape, dt), sh in zip(prod.specs, sl)]
                       for sl in shm_w] for shm_w in self.shms]

    def epoch_batches(self, epoch):
        perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
        return [perm[i:i + self.B] for i in range(0, self.n, self.B)]

    def iterate(self, epoch, put, copy=True, wait=None):
        """Yields put(batch) for every batch of the epoch, in order. copy=False hands put() the shared
        memory views themselves (no host copy) and calls wait(obj) on a batch's result before its slot
        is written again (the slot ring is prefetch + 3 deep, so that wait is normally already done)."""
        bs = self.epoch_batches(epoch)
        if self.W == 0:
            for bid, idx in enumerate(bs):
                outs = [np.empty((len(idx),) + shape, dt) for shape, dt in self.prod.specs]
                self.prod.fill(idx, outs, epoch, bid)
                yield put(outs)
            return
        W, pf = self.W, self.pf
        nb = len(bs)

        def send(b):
            w, s = b % W, (b // W) % self.ns
            if (w, s) in self.pending:
                wait(self.pending.pop((w, s)))
            self.conns[w].send((b, s, epoch, bs[b]))
        for bid in range(min(nb, W * pf)):
            send(bid)
        for bid in range(nb):
            w = bid % W
            rb, slot, cnt = self.conns[w].recv()
            assert rb == bid
            if copy:
                obj = put([np.array(v[:cnt]) for v in self.views[w][slot]])
            else:
                obj = put([v[:cnt] for v in self.views[w][slot]])
                self.pending[(w, slot)] = obj
            if bid + W * pf < nb:
                send(bid + W * pf)
            yield obj

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=5)
        for shm_w in self.shms:
            for sl in shm_w:
                for sh in sl:
                    sh.close()
                    sh.unlink()


def jax_cell(kind, what, workers, B, epochs, variant=""):
    """One process: the JAX sides of one row (the uint8 cell: its one GPU side). Workers fork before jax is
    imported."""
    u8 = variant == U8
    whole = variant == WHOLE
    if kind == "ts":
        n = BD.SIZES[what]
        prod = Producer(what + "_whole" if whole else what, BD.make(what, n))
    else:
        d = P.load(what)
        n = len(d["y"])
        prod = Producer("jpeg_u8" if u8 else "jpeg", (d["data"], d["offs"], d["y"], d["px"]))
    ld = NpLoader(prod, n, B, workers)
    import jax
    import jax.numpy as jnp
    from collections import deque
    res, notes = {}, {}
    gpu0 = jax.devices()[0]
    conv = None
    if u8:
        @jax.jit
        def conv(x):            # float32(x) * float32(1/255): the weak Python scalar stays float32
            return x.astype(jnp.float32) * (1 / 255)
        targets = []
        if gpu0.platform != "cpu":
            targets.append((U8_SIDE["jax"], gpu0))
        else:
            notes[U8_SIDE["jax"]] = NO_GPU_NOTE
    else:
        sfx = WHOLE_SUFFIX if whole else ""
        targets = [(CPU_SIDE + sfx, jax.devices("cpu")[0])]
        if gpu0.platform != "cpu":
            targets.insert(0, (GPU_SIDE + sfx, gpu0))
        else:
            notes[GPU_SIDE + sfx] = NO_GPU_NOTE
    for side, dev in targets:
        on_gpu = dev.platform != "cpu"      # GPU: device_put straight from the shared memory slot (no host copy)
        inflight = deque()

        def put(outs, dev=dev):
            got = jax.device_put(outs, dev)
            return got if conv is None else [conv(got[0]), got[1]]
        rates = []
        for e in range(epochs + 1):
            t = time.perf_counter()
            last = None
            for b in ld.iterate(e, put, copy=not on_gpu, wait=jax.block_until_ready):
                inflight.append(b)          # up to 2 batches in flight on the device
                if len(inflight) > 2:
                    last = inflight.popleft()
            while inflight:
                last = inflight.popleft()
            jax.block_until_ready(last)
            assert kind != "jpeg" or last[0].dtype == jnp.float32, "batch not float32"
            if e:
                rates.append(n / (time.perf_counter() - t))
        res[side] = rates
    ld.close()
    return {"rates": res, "notes": notes, "device": str(gpu0)}


def jpeg_torch_cell(fw, payload, B, workers, epochs, variant=""):
    import torch
    torch.set_num_threads(1)
    u8 = variant == U8
    d = P.load(payload)
    ds = (JpegU8DS if u8 else JpegDS)(d["data"], d["offs"], d["y"])
    n = len(ds)
    if fw == "torch":
        from torch.utils.data import DataLoader
        ld = DataLoader(ds, B, shuffle=True, num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                        generator=torch.Generator().manual_seed(0))
        side = U8_SIDE[fw] if u8 else "dataloader_pinned_persistent"
    else:
        from truestar.data import Loader
        kw = {"device_scale": {0: 1 / 255}, "device_permute": {0: (0, 3, 1, 2)}} if u8 else {}
        ld = Loader(ds, B, seed=0, workers=workers, mode="process" if workers else "thread", pin_memory=True,
                    device="cuda", **kw)
        side = U8_SIDE[fw] if u8 else "loader_process_pinned_cuda"
    rates = []
    xb = None
    for e in range(epochs + 1):
        t = time.perf_counter()
        for xb, yb in ld:
            if fw == "torch":
                xb = xb.to("cuda", non_blocking=True)
                yb = yb.to("cuda", non_blocking=True)
                if u8:      # [N, H, W, 3] uint8 -> [N, 3, H, W] float32 on the GPU
                    xb = xb.permute(0, 3, 1, 2).contiguous().float().mul_(1 / 255)
        torch.cuda.synchronize()
        if e:
            rates.append(n / (time.perf_counter() - t))
    assert xb is not None and xb.is_cuda, "batch not on the GPU"
    assert xb.dtype == torch.float32, "batch not float32"
    if hasattr(ld, "close"):
        ld.close()
    return {"rates": {side: rates}, "notes": {}, "device": "cuda"}


class ImagesWhole(BD.Images):
    """The torch whole batch side: the same images, the batch built by __getitems__ in one multiply."""

    def __getitems__(self, idx):
        import torch
        idx = np.asarray(idx)
        x = np.multiply(np.take(self.x, idx, axis=0), np.float32(1 / 255), dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(np.take(self.y, idx))


def as_is(batch):
    return batch


def ts_whole_cell(fw, workers, epochs):
    """The ts image rows' whole batch side of torch or Truestar (one process; timed as bench_dataloader.cell)."""
    import torch
    torch.set_num_threads(1)
    x, y = BD.make("image", BD.SIZES["image"])
    n = len(x)
    if fw == "torch":
        from torch.utils.data import DataLoader
        ld = DataLoader(ImagesWhole(x, y), BD.B, shuffle=True, num_workers=workers, collate_fn=as_is,
                        generator=torch.Generator().manual_seed(0), persistent_workers=workers > 0)
    else:
        from truestar.data import ArraySource, Loader, ScaleToFloat32
        ld = Loader(ArraySource(x, y), BD.B, seed=0, transform=ScaleToFloat32(1 / 255), workers=workers,
                    mode="process" if workers else "thread")
    rates = []
    for e in range(epochs + 1):
        t = time.perf_counter()
        for _b in ld:
            pass
        if e:
            rates.append(n / (time.perf_counter() - t))
    if hasattr(ld, "close"):
        ld.close()
    return {"rates": {WHOLE_SIDE[fw]: rates}, "notes": {}, "device": "cpu"}


def cell_main(fw, args):
    """The cell process: prints one JSON line {"rates": {side: [samples/s per timed epoch]}, ...}."""
    kind, what, w, B = args[0], args[1], int(args[2]), int(args[3])
    variant = args[4] if len(args) > 4 else ""
    if fw == "jax":
        res = jax_cell(kind, what, w, B, EPOCHS, variant)
    elif kind == "ts" and variant == WHOLE:
        res = ts_whole_cell(fw, w, EPOCHS)
    elif kind == "ts":
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            BD.cell("torch" if fw == "torch" else "ts", what, w, EPOCHS)     # prints {"rates": [...]}
        finally:
            sys.stdout = old
        got = json.loads(buf.getvalue().strip().splitlines()[-1])
        res = {"rates": {SIDE_OF[fw]: got["rates"]}, "notes": {}, "device": "cpu"}
    else:
        res = jpeg_torch_cell(fw, what, B, w, EPOCHS, variant)
    res["libs"] = C.loaded_libs()       # what the timed cell mapped (cuDNN / cuBLAS / cudart paths)
    print(json.dumps(res), flush=True)


def run_cell(fw, args, run=subprocess.run):
    env = dict(os.environ)
    src = os.path.join(REPO, "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    r = run([sys.executable, os.path.abspath(__file__), "--framework", fw, "--out", os.devnull, "--cell", *args],
            env=env, capture_output=True, text=True, timeout=1800)
    if r.returncode:
        raise RuntimeError(f"cell {' '.join(args)} exited {r.returncode}: {r.stderr[-1500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def variant_of(args):
    """A cell's variant: U8 for a JPEG row's uint8 cell, WHOLE for a ts image row's whole batch cell, else ""."""
    return args[4] if len(args) > 4 else ""


def side_variant(side):
    if side in U8_SIDE.values():
        return U8
    return WHOLE if side.endswith(WHOLE_SUFFIX) else ""


def summarize(per_round):
    """[[samples/s of each timed epoch] per round] -> (median over every epoch, median per round, count)."""
    flat = [x for rr in per_round for x in rr]
    return statistics.median(flat), [statistics.median(rr) for rr in per_round], len(flat)


def drive(out, fw, sets, rows, run=run_cell, gate=C.gate_case):
    cells = cells_of(fw, sets, rows)
    got, notes, errs, pre, info = {}, {}, {}, {}, {}
    for r in range(ROUNDS):
        for set_, row, args in round_order(cells, r):
            p = gate(f"{fw} {row} round {r}")         # right before the cell is timed (a refusal ends the child)
            if p is not None:
                pre.setdefault(row, []).append(p)
            var = variant_of(args)
            try:
                res = run(fw, args)
            except Exception as e:  # noqa: BLE001
                errs.setdefault((row, var), []).append(f"round {r}: {type(e).__name__}: {e}"[-600:])
                print("A8 cell failed", fw, row, var, errs[(row, var)][-1], flush=True)
                continue
            info[row] = {"device": res.get("device"), "libs": res.get("libs")}
            notes.setdefault(row, {}).update(res.get("notes") or {})
            for side, rates in (res.get("rates") or {}).items():
                got.setdefault((row, side), []).append(rates)
    flags = {"rounds": ROUNDS, "epochs": EPOCHS, "cell": "own process per row (and per variant) per round, "
                                                       "one warm epoch"}
    seen = set()
    for set_, row, args in cells:
        if row in seen:             # a JPEG row's uint8 cell: its sides are written with the row
            continue
        seen.add(row)
        variants = [variant_of(a) for s_, rw, a in cells if rw == row]
        sides = sorted({s for (rw, s) in got if rw == row})
        gates = pre.get(row, [])
        extra = {"unit": UNIT, "higher_better": True, "gate_cases": [{"preflight": g} for g in gates[1:]]}
        if gates:
            extra["preflight"] = gates[0]
        fl = {**flags, "batch": int(args[3]), "workers": int(args[2]),
              "device": (info.get(row) or {}).get("device")}
        for var in variants:        # a variant whose every round failed: its error row
            if not any(side_variant(s) == var for s in sides) and (var or not sides):
                side = {U8: U8_SIDE, WHOLE: WHOLE_SIDE}.get(var, SIDE_OF).get(fw, "all")
                if var and side in (notes.get(row) or {}):
                    continue        # no GPU: the noted side below says why
                out.row(set_, row, K.CLS, side, flags=fl,
                        error="; ".join(errs.get((row, var), ["no result"]))[:800], **extra)
        for side in sides:
            med, rounds, n = summarize(got[(row, side)])
            ex = dict(extra)
            if (row, side_variant(side)) in errs:
                ex["error"] = "; ".join(errs[(row, side_variant(side))])[:800]     # a round failed: not complete
            out.row(set_, row, K.CLS, side, ms=med, rounds=rounds, inner=None, samples=n, flags=fl,
                    child_libs=(info.get(row) or {}).get("libs"), **ex)
        for side, why in sorted((notes.get(row) or {}).items()):
            if side not in sides:
                K.noted_side(out, set_, row, side, why, unit=UNIT, higher_better=True, flags=fl)


def main():
    if C.orchestrating(sys.argv):     # the gate pass: prep, then every framework, one result file
        K.prep_before_children(PREP)
        sys.exit(C.orchestrate(os.path.abspath(__file__), K.with_all_sets(sys.argv[1:])))
    a = K.child_args()
    if a.cell:
        return cell_main(a.framework, a.cell)
    out = C.Out(a.out, GROUP, a.framework)
    if a.framework != "jax" and any(s in a.set_list for s in ("pt", "jx")):
        P.ensure(PREP)
    drive(out, a.framework, a.set_list, a.rows)


if __name__ == "__main__":
    main()
