"""Context parallel on two real GPUs (Kaggle 2x T4): cp = 2 gloo ranks on cuda:0 and cuda:1 against cp = 1 on
cuda:0, bitwise, for dense causal attention forward + backward, the top k sparse variant and one training
step of a small transformer (truestar.parallel.context, docs/CONTEXT_PARALLEL.md).

Run from the repository root:
    PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/cp_two_gpu_check.py --seq 1024 --block 64
Prints one line per compared kind and a final "CP2GPU RESULT bitwise=<True|False> ..." line; exit 0 when equal.
gloo carries the messages through host memory (tags are needed by the schedule), so the wall times are a
correctness run, not a speed claim.
"""

import argparse
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch  # noqa: E402

from truestar.parallel.context import ContextLayout  # noqa: E402
from truestar.parallel.context_train import make_payload, merge, run_gloo  # noqa: E402
from truestar.parallel.tree import bits_equal  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--topk", type=int, default=64)
    a = ap.parse_args()
    n = torch.cuda.device_count()
    print("CP2GPU devices", n, [torch.cuda.get_device_name(i) for i in range(n)])
    if n < 2:
        print("CP2GPU RESULT bitwise=None reason=needs 2 GPUs")
        return 2
    pay = make_payload(seq=a.seq, block=a.block, dim=a.dim, heads=a.heads, topk=a.topk, vocab=64, ffn=2 * a.dim)
    t = time.time()
    one = merge(ContextLayout(a.seq, 1, a.block), run_gloo(pay, 1, timeout=1800, devices=["cuda:0"]))
    t1 = time.time() - t
    t = time.time()
    two = merge(ContextLayout(a.seq, 2, a.block), run_gloo(pay, 2, timeout=1800, devices=["cuda:0", "cuda:1"]))
    t2 = time.time() - t
    ok_all, bad = True, 0
    for kind in ("dense", "sparse", "masked"):
        for name, x in one[kind].items():
            ok, d = bits_equal(x, two[kind][name])
            ok_all &= ok
            bad += d
            print(f"CP2GPU {kind}.{name} equal={ok} differ={d}")
    for part in ("grads", "new"):
        for name, x in one["step"][part].items():
            ok, d = bits_equal(x, two["step"][part][name])
            ok_all &= ok
            bad += d
    ok = bits_equal(one["step"]["loss"], two["step"]["loss"])[0]
    ok_all &= ok
    print(f"CP2GPU step loss {one['step']['loss'].item():.6f} equal={ok}")
    print(f"CP2GPU RESULT bitwise={ok_all} differ={bad} seq={a.seq} block={a.block} cp1_s={t1:.1f} cp2_s={t2:.1f} "
          f"sent_per_rank={[b.get('dense') for b in two['bytes']]}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
