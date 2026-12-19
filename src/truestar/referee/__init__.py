"""CPU referee for verifiable inference, and the request log any auditor can verify (docs/REFEREE.md).

    from truestar import referee as R
    prog = R.demo_program()                               # a chain of Truestar kernels
    claim = R.trace(prog, inputs, device="cuda:0")         # the worker's trace: per op hashes + Merkle root
    check = R.trace(prog, inputs, device="cpu")            # a challenger's trace (any device)
    if claim.root != check.root:
        v = R.dispute(prog, claim, check, inputs)          # bisect to one op, rerun it on the CPU
        print(v.text())                                    # names who computed that op wrong

As an audit tool: the worker appends every served request to a log (program spec, inputs, per op
hashes, root), and anyone verifies it later with nothing but the log, on a CPU or another GPU:

    R.RequestLog("requests.jsonl").record(R.demo_spec(), {"x": x}, device="cuda:0")
    for res in R.verify_log("requests.jsonl", device="cpu"):   # truestar referee verify requests.jsonl
        print(res.text())                                      # AGREE, or the first divergent op

Every op runs in Truestar's same bits mode (deterministic, round once math, order free sums), which
gives one answer on every device, so the dispute ends with an exact comparison of bits on one op:
no tolerance, no calibration, no emulator per GPU generation.
"""

from .core import (Op, Program, Trace, Verdict, demo_program, dispute, merkle_proof, merkle_root, start_hash,
                   run_op, trace, verify_proof)
from .log import LogError, RequestLog, read_log, write_demo_log
from .spec import SpecError, build, chain_spec, demo_spec, make_spec, mlp_spec, program_id
from .irspec import from_ir, ir_inputs
from .suite import SuiteResult, read_manifest, record_suite, verify_suite
from .verify import VerifyResult, verify_log, verify_request

__all__ = ["Op", "Program", "Trace", "Verdict", "demo_program", "dispute", "merkle_proof", "merkle_root", "start_hash",
           "run_op", "trace", "verify_proof",
           "LogError", "RequestLog", "read_log", "write_demo_log",
           "SpecError", "from_ir", "ir_inputs", "build", "chain_spec", "demo_spec", "make_spec", "mlp_spec", "program_id",
           "SuiteResult", "read_manifest", "record_suite", "verify_suite",
           "VerifyResult", "verify_log", "verify_request"]
