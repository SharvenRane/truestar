"""CPU referee for verifiable inference (docs/REFEREE.md).

    from truestar import referee as R
    prog = R.demo_program()                               # a chain of Truestar kernels
    claim = R.trace(prog, inputs, device="cuda:0")         # the worker's trace: per op hashes + Merkle root
    check = R.trace(prog, inputs, device="cpu")            # a challenger's trace (any device)
    if claim.root != check.root:
        v = R.dispute(prog, claim, check, inputs)          # bisect to one op, rerun it on the CPU
        print(v.text())                                    # names who computed that op wrong

Every op runs in Truestar's same bits mode (deterministic, round once math, order free sums), which
gives one answer on every device, so the dispute ends with an exact comparison of bits on one op:
no tolerance, no calibration, no emulator per GPU generation.
"""

from .core import (Op, Program, Trace, Verdict, demo_program, dispute, merkle_proof, merkle_root, start_hash,
                   run_op, trace, verify_proof)

__all__ = ["Op", "Program", "Trace", "Verdict", "demo_program", "dispute", "merkle_proof", "merkle_root", "start_hash",
           "run_op", "trace", "verify_proof"]
