"""Bytes and CPU gloo time of the order free all reduce (parallel/gridsum.py) against a float32 all reduce.

    PYTHONPATH=src python scripts/bench_order_free_allreduce.py --worlds 2,4 --sizes 65536,1048576 --out FILE
    PYTHONPATH=src python scripts/bench_order_free_allreduce.py --bytes-only --out FILE

Spawns `world` CPU processes joined by gloo over a file store. Per size: the median over `--reps`
calls of (a) gloo's own float32 all reduce of the buffer and (b) order_free_all_reduce of the same
buffer (anchor MAX, int64 SUM, rounding back), and with `--bytes-only` (c) bytesreduce's bytes only
all reduce of it (all gathers of uint8 bytes, the maximum and the sum on each rank), after one
transparency test per process. Timings on a CPU box only show the overhead of the
encoding and the wider integer message there; they are not a ranking number, and NCCL or RCCL int64
throughput on GPUs is not measured by this script.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time


def _rank(rank, world, d, sizes, reps, bytes_only=False):
    import torch
    import torch.distributed as dist

    from truestar.parallel.comm import GlooComm, file_init_method
    from truestar.parallel import bytesreduce
    from truestar.parallel.gridsum import order_free_all_reduce, wire_bytes

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                            world_size=world)
    g = tuple(range(world))
    comm = GlooComm(rank, world, {g: dist.group.WORLD})
    rows = []
    if bytes_only:
        rec = bytesreduce.verify_transport(comm, g, "cpu")
        assert rec.ok, rec.failures()
    for n in sizes:
        x = torch.randn(n, generator=torch.Generator().manual_seed(rank))
        f32, of, bo = [], [], []
        for i in range(reps + 2):
            dist.barrier()
            t0 = time.perf_counter()
            comm.all_reduce(x, g, "float32")
            t1 = time.perf_counter()
            dist.barrier()
            t2 = time.perf_counter()
            order_free_all_reduce(comm, x, g, "order free")
            t3 = time.perf_counter()
            if bytes_only:
                dist.barrier()
                t4 = time.perf_counter()
                bytesreduce.bytes_only_all_reduce(comm, x, g, "bytes only")
                t5 = time.perf_counter()
            if i >= 2:
                f32.append(t1 - t0)
                of.append(t3 - t2)
                if bytes_only:
                    bo.append(t5 - t4)
        comm.log.clear()
        row = {"world": world, "entries": n, "float32_ms": 1e3 * statistics.median(f32),
               "order_free_ms": 1e3 * statistics.median(of), **wire_bytes(n)}
        if bytes_only:
            row["bytes_only_ms"] = 1e3 * statistics.median(bo)
            row["bytes_only_wire"] = bytesreduce.wire_bytes(n, world)
        rows.append(row)
    if rank == 0:
        with open(os.path.join(d, "rows.json"), "w") as f:
            json.dump(rows, f)
    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    os._exit(0)


def main(argv=None) -> int:
    import torch.multiprocessing as mp

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worlds", default="2,4")
    ap.add_argument("--sizes", default="65536,1048576,4194304")
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bytes-only", action="store_true", help="also time bytesreduce.bytes_only_all_reduce")
    a = ap.parse_args(argv)
    sizes = [int(s) for s in a.sizes.split(",")]
    out = {"label": "CPU dev box only, not a ranking number", "backend": "gloo, CPU processes, 1 thread each",
           "rows": []}
    for world in [int(w) for w in a.worlds.split(",")]:
        with tempfile.TemporaryDirectory() as d:
            ps = [mp.get_context("spawn").Process(target=_rank, args=(r, world, d, sizes, a.reps, a.bytes_only))
                  for r in range(world)]
            for p in ps:
                p.start()
            for p in ps:
                p.join(600)
            with open(os.path.join(d, "rows.json")) as f:
                out["rows"] += json.load(f)
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
