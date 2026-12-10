"""Command line parsers of the edge tools: verify, firstdiff, bits, bisect, migrate-check, evalcert.

Kept apart from the tools themselves so building the `truestar` parser never imports torch (the
MCP server and `truestar codes` build it). Docs: docs/VERIFY.md, docs/BISECT.md,
docs/MIGRATE_CHECK.md, docs/EVAL_CERT.md.
"""

from __future__ import annotations

PROTOCOLS = "fixed_tol_v01,fixed_tol_current,fixed_tol_verified"  # truestar.verify.DEFAULT_PROTOCOLS


def add_parsers(sub) -> None:
    """Add every edge tool's subcommand to the `truestar` parser."""
    add_verify(sub)
    add_firstdiff(sub)
    add_bits(sub)
    add_bisect(sub)
    add_migrate(sub)
    add_evalcert(sub)


def add_verify(sub) -> None:
    """`truestar verify` arguments."""
    v = sub.add_parser("verify", help="judge a foreign kernel (Triton, CUDA, torch.compile output) "
                                      "against float64 derived bounds, next to fixed tolerance "
                                      "protocols")
    v.add_argument("reference", help="python file defining reference(*inputs) (or a KernelBench "
                                     "Model) and get_inputs()")
    v.add_argument("candidate", nargs="?", default=None,
                   help="python file defining kernel(*inputs) or ModelNew (omit with --compile to "
                        "judge torch.compile's output for the reference)")
    v.add_argument("--compile", dest="compile_mode", default=None,
                   help="torch.compile the candidate (or the reference when no candidate is "
                        "given) with this mode: default, reduce-overhead, max-autotune")
    v.add_argument("--compile-backend", default="inductor", help="torch.compile backend")
    v.add_argument("--device", default=None, help="cpu or cuda (default: cuda when present)")
    v.add_argument("--dtypes", default=None, help="also check these dtypes, e.g. float16")
    v.add_argument("--protocols", default=PROTOCOLS,
                   help="fixed tolerance protocols to replay, comma separated, empty for none "
                        f"(default {PROTOCOLS})")
    v.add_argument("--no-domain", action="store_true", help="skip the domain variants")
    v.add_argument("--no-shapes", action="store_true", help="skip the shape variants")
    v.add_argument("--no-symbolic", action="store_true", help="skip the exact arithmetic check")
    v.add_argument("--json", dest="json_path", help="also write the agent JSON here")
    v.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def add_firstdiff(sub) -> None:
    """`truestar firstdiff` arguments."""
    f = sub.add_parser("firstdiff", help="name the first tensor whose bits differ between two "
                                         "dumps (activations, checkpoints, logprobs), with its ULP "
                                         "size")
    f.add_argument("a", help="dump A: .safetensors, .npz, .jsonl or .json (.pt only with --allow-pickle)")
    f.add_argument("b", help="dump B")
    f.add_argument("--reference", default=None, help="a reference dump (e.g. float64) to say "
                                                     "which side is closer")
    f.add_argument("--order", default=None, help="file (default), natural, or a file with one "
                                                 "tensor name per line")
    f.add_argument("--top", type=int, default=10, help="further differing tensors to list")
    f.add_argument("--allow-pickle", action="store_true",
                   help="read .pt/.pth/.bin dumps you trust, in a separate process (docs/SAFE_LOADING.md)")
    f.add_argument("--json", dest="json_path", help="also write the agent JSON here")
    f.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def add_migrate(sub) -> None:
    """`truestar migrate-check` arguments."""
    p = sub.add_parser("migrate-check", help="what changes when a model moves between GPU vendors "
                                             "(CUDA and ROCm): first changed op, ULP, benign or "
                                             "defect")
    s2 = p.add_subparsers(dest="mig_cmd", required=True)
    r = s2.add_parser("record", help="record the source side to a .tsmig directory")
    r.add_argument("model", help="python file defining get_model() and get_inputs()")
    r.add_argument("-o", "--output", required=True, help="output directory, e.g. nvidia.tsmig")
    r.add_argument("--device", default=None, help="cuda (default when present; also an AMD GPU "
                                                  "under ROCm) or cpu")
    r.add_argument("--no-truestar", action="store_true", help="record eager PyTorch only")
    r.add_argument("--max-mb", type=float, default=1024.0, help="recording size limit in MiB")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    c = s2.add_parser("compare", help="compare this machine with a recorded source")
    c.add_argument("recorded", help="a .tsmig directory from migrate-check record")
    c.add_argument("--model", default=None, help="model file (default: the recorded path)")
    c.add_argument("--device", default=None, help="target device (default: the recorded one)")
    c.add_argument("--json", dest="json_path", help="also write the agent JSON here")
    c.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def add_evalcert(sub) -> None:
    """`truestar evalcert` arguments."""
    p = sub.add_parser("evalcert", help="bit exact evaluation certificates: a score that does not "
                                        "depend on the backend, batch size or GPU")
    s2 = p.add_subparsers(dest="cert_cmd", required=True)
    r = s2.add_parser("run", help="evaluate and write a certificate")
    r.add_argument("harness", help="eval.py defining get_model() and get_dataset()")
    r.add_argument("-o", "--output", required=True, help="certificate path (JSON)")
    r.add_argument("--device", default=None, help="cuda (default when present) or cpu")
    r.add_argument("--batch-sizes", default="1,7,32", help="batch sizes that must agree bit for "
                                                          "bit (default 1,7,32)")
    r.add_argument("--engine", choices=("truestar", "eager"), default="truestar",
                   help="truestar: the compiled program; eager: the PyTorch model as it is")
    r.add_argument("--allow-variant", action="store_true",
                   help="write the certificate even when the batch sizes disagree")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    c = s2.add_parser("check", help="rerun here and compare with a certificate")
    c.add_argument("certificate", help="certificate JSON")
    c.add_argument("harness", help="eval.py")
    c.add_argument("--device", default=None, help="cuda (default when present) or cpu")
    c.add_argument("--batch-sizes", default=None, help="rerun at these batch sizes")
    c.add_argument("--json", dest="json_path", help="also write the agent JSON here")
    c.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def add_bits(sub) -> None:
    """`truestar bits record|check`: the bits unchanged CI gate (truestar.bits)."""
    p = sub.add_parser("bits", help="bits unchanged CI gate: fingerprint a model's outputs, fail "
                                    "when they change without an acknowledgement")
    s2 = p.add_subparsers(dest="bits_cmd", required=True)
    r = s2.add_parser("record", help="fingerprint a model's outputs to BITS.json")
    r.add_argument("model", help="python file defining get_model() and get_inputs()")
    r.add_argument("-o", "--output", default="BITS.json", help="fingerprint file (BITS.json)")
    r.add_argument("--device", default=None, help="cpu (default) or cuda")
    r.add_argument("--engine", choices=("truestar", "eager"), default="truestar",
                   help="truestar: the compiled program; eager: the PyTorch model as it is")
    r.add_argument("--dump", action="store_true", help="also save outputs (and with --engine "
                                                       "eager every module's output) for firstdiff")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    from .prreceipt import add_flag

    add_flag(r)
    c = s2.add_parser("check", help="rerun and compare with BITS.json (exit 1 when changed)")
    c.add_argument("bits", help="BITS.json")
    c.add_argument("--model", default=None, help="model file (default: the recorded path)")
    c.add_argument("--ack", default=None, help="acknowledgement file (default BITS_ACK.txt next "
                                               "to BITS.json)")
    c.add_argument("--device", default=None, help="default: the recorded device")
    c.add_argument("--allow-pickle", action="store_true",
                   help="read a BITS.pt dump recorded before 0.5 (pickle), in a separate process; "
                        "record again to get BITS.safetensors (docs/SAFE_LOADING.md)")
    c.add_argument("--json", dest="json_path", help="also write the agent JSON here")
    c.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    add_flag(c)


def add_bisect(sub) -> None:
    """`truestar bisect`: the first commit or environment whose output bits change."""
    b = sub.add_parser("bisect", help="find the first commit (or environment) whose output bits "
                                      "change, then the first tensor that changed")
    b.add_argument("--repo", default=".", help="git repository (default: here)")
    b.add_argument("--good", default=None, help="a commit with the good bits")
    b.add_argument("--bad", default=None, help="a commit with changed bits")
    b.add_argument("--pythons", default=None, help="instead of commits: ordered, comma separated "
                                                   "interpreters (the first is good)")
    b.add_argument("--workdir", default=None, help="keep dumps here (default: a temp dir)")
    b.add_argument("--timeout", type=float, default=1800.0, help="seconds per point")
    b.add_argument("--json", dest="json_path", help="also write the agent JSON here")
    b.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    b.add_argument("command", nargs="+", help="after --: the command that writes a dump to {out} "
                                              "({python} is the interpreter in --pythons mode)")
