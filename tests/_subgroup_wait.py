"""Rank process for tests/test_multinode.py: joins a gloo job of two ranks with a short timeout through
truestar.parallel.devices.join_from_env; rank 1 then stays alive without joining the next collective
(a peer that hangs, or one Windows reports no error for once it dies) until rank 0 wrote how long its
all_gather on the job's group waited before it raised, or 90 s."""

import json
import os
import sys
import time

import torch


def main():
    out, timeout = sys.argv[1], float(sys.argv[2])
    from truestar.parallel.devices import join_from_env

    comm = join_from_env(device="cpu", backend="gloo", timeout=timeout)
    x = torch.ones(2)
    comm.all_gather(x, tuple(range(comm.world)), 0, "warm up")
    if comm.rank == 1:
        end = time.monotonic() + 90      # until rank 0 reported (a fixed job: one timeout), at most 90 s
        while time.monotonic() < end and not os.path.exists(out):
            time.sleep(0.2)
        os._exit(0)
    t0 = time.monotonic()
    try:
        comm.all_gather(x, tuple(range(comm.world)), 0, "the peer never comes")
        err = None
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"[:300]
    with open(out, "w") as f:
        json.dump({"waited": time.monotonic() - t0, "error": err}, f)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
