"""CPU referee for verifiable inference (docs/REFEREE.md): a one ulp cheat is named at its op.

    python examples/referee_dispute.py

`R.demo_program()` is four Truestar kernels (silu, softmax, multiply by x, row sums) on 64 x 1000
inputs. An honest worker and a challenger trace it on the CPU in same bits mode and commit to a
Merkle root of per op hashes; the roots agree. A cheating worker flips one ulp of one element of
op 2, a change `torch.allclose` accepts; the referee bisects the two traces, reruns the one
disputed op on the CPU and names the cheater. Exits 1 if it names anyone else. CPU only.
"""
import sys

import torch

from truestar import referee as R
from truestar.fingerprint.models import portable_normal


def one_ulp_at(k):
    def tamper(i, y):
        if i != k:
            return y
        y = y.clone()
        y.reshape(-1).view(torch.int32)[7] ^= 1        # one ulp of one element
        return y
    return tamper


def main():
    prog = R.demo_program()
    x = {"x": portable_normal(0, 0, (64, 1000)) * 3}
    honest, again = R.trace(prog, x, "cpu"), R.trace(prog, x, "cpu")
    print(f"ops: {', '.join(op.name for op in prog.ops)}")
    print(f"honest traces agree: {honest.root == again.root}")
    cheat = R.trace(prog, x, "cpu", tamper=one_ulp_at(2))
    out = prog.ops[2].writes
    print(f"cheat passes allclose: {torch.allclose(honest.values[out], cheat.values[out])}")
    v = R.dispute(prog, cheat, honest, x)
    print(v.text())
    return 0 if honest.root == again.root and (v.op_index, v.wrong) == (2, "claimer") else 1


if __name__ == "__main__":
    sys.exit(main())
