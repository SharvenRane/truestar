"""Command line parsers of the edge tools: verify, firstdiff, bits, bisect, migrate-check, evalcert, referee.

Kept apart from the tools themselves so building the `truestar` parser never imports torch (the
MCP server and `truestar codes` build it). Docs: docs/VERIFY.md, docs/BISECT.md,
docs/MIGRATE_CHECK.md, docs/EVAL_CERT.md, docs/REFEREE.md.
"""

from __future__ import annotations
from .outflags import add_json_out as _add_json_out

PROTOCOLS = "fixed_tol_v01,fixed_tol_current,fixed_tol_verified"  # truestar.verify.DEFAULT_PROTOCOLS


def add_parsers(sub) -> None:
    """Add every edge tool's subcommand to the `truestar` parser."""
    add_verify(sub)
    add_firstdiff(sub)
    add_bits(sub)
    add_bisect(sub)
    add_migrate(sub)
    add_evalcert(sub)
    add_agentlog(sub)
    add_referee(sub)


def add_agentlog(sub) -> None:
    """`truestar agentlog check`: integrity, contract and exact replay of an agent log (docs/REPLAY.md)."""
    p = sub.add_parser("agentlog", help="exact replay of an agent run: rerun every logged model call, feed "
                                        "tool outputs back from the log, name the first divergent step")
    s2 = p.add_subparsers(dest="log_cmd", required=True)
    c = s2.add_parser("check", help="check a log's integrity and contract; with --model, replay every model call")
    c.add_argument("log", help="the agent log (.tslog) written by truestar.agentlog.AgentLog")
    c.add_argument("--model", default=None, help="python file defining get_replay_model(); without it only "
                                                 "integrity and contract are checked")
    c.add_argument("--compare-anyway", action="store_true",
                   help="replay even when the kernel set, bit settings, version or model differ, and report it")
    _add_json_out(c, help="also write the agent JSON here")
    c.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def add_referee(sub) -> None:
    """`truestar referee` arguments (docs/REFEREE.md): record, verify, cost, demo."""
    p = sub.add_parser("referee", help="request log and standalone verify: replay a logged request on a CPU "
                                       "or another GPU and name the first op whose bits differ")
    s2 = p.add_subparsers(dest="ref_cmd", required=True)
    r = s2.add_parser("record", help="run a program spec on inputs and append the request to a log")
    r.add_argument("spec", help="program spec JSON (truestar.referee.program version 1 or 2), or a .tstar artifact "
                                "whose IR program is logged node by node")
    r.add_argument("inputs", help=".npz file with one array per program input (float32 or float16), named as the "
                                  "spec or the IR program names them")
    r.add_argument("--tf32", action="store_true", help=".tstar only: let float32 products round their operands "
                                                       "to TF32 (refused without it)")
    r.add_argument("--log", required=True, help="the request log (.jsonl), created when missing")
    r.add_argument("--device", default="cpu", help="cpu (default), cuda[:i] or auto (cuda:0 when torch sees a GPU)")
    r.add_argument("--id", dest="request_id", default=None, help="the request id (default r plus a count)")
    v = s2.add_parser("verify", help="replay logged requests here and report agreement or the first "
                                     "divergent op")
    v.add_argument("log", help="the request log (.jsonl)")
    v.add_argument("--device", default="cpu", help="where to replay: cpu (default), cuda[:i] or auto")
    v.add_argument("--request", action="append", default=None, help="verify only this request id (repeatable)")
    _add_json_out(v, help="also write the agent JSON here")
    v.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    c = s2.add_parser("cost", help="measure the cost table of record and verify on this machine")
    c.add_argument("--quick", action="store_true", help="one small cell, one repeat")
    c.add_argument("--repeats", type=int, default=3, help="timed repeats per measurement (median reported)")
    c.add_argument("--no-memory", action="store_true", help="skip the peak memory probes")
    _add_json_out(c, help="also write the table as JSON here")
    c.add_argument("--device", default="cpu", help="where each request is recorded: cpu (default) or cuda[:i]")
    c.add_argument("--verify-device", default=None, help="where each verify replays, default the --device")
    d = s2.add_parser("demo", help="write a small request log of the demo program to try verify on")
    d.add_argument("log", help="the request log to write (.jsonl)")
    d.add_argument("--device", default="cpu", help="where the requests are recorded: cpu (default), cuda[:i] or auto")
    d.add_argument("--requests", type=int, default=2, help="how many requests (default 2)")
    d.add_argument("--tamper", type=int, default=None, metavar="K",
                   help="change one ulp of one element of op 2 in request K, as a faulty worker would")
    add_referee_suite(s2)


def add_referee_suite(s2) -> None:
    """`truestar referee suite record|verify|cross` arguments (docs/REFEREE.md, the audit suite)."""
    p = s2.add_parser("suite", help="the cross device audit suite: record a fixed set of request logs here, "
                                    "verify a suite recorded elsewhere, check every verdict against what was planted")
    s3 = p.add_subparsers(dest="suite_cmd", required=True)
    r = s3.add_parser("record", help="record the suite's logs and its manifest (suite.json) into an empty folder")
    r.add_argument("dir", help="the suite folder to write")
    r.add_argument("--device", default="auto", help="where the requests run: auto (default: cuda:0 when torch "
                                                    "sees a GPU, NVIDIA or ROCm, else cpu), cpu or cuda[:i]")
    r.add_argument("--quick", action="store_true", help="small shapes: the whole suite in about a minute on a CPU")
    r.add_argument("--model", default=None, help="also log this .tstar model node by node (needs --inputs)")
    r.add_argument("--inputs", default=None, help=".npz inputs of --model, named as its IR program names them")
    r.add_argument("--tf32", action="store_true", help="let --model's float32 products round to TF32")
    v = s3.add_parser("verify", help="replay a suite here; exit 0 when every verdict is the planted one")
    v.add_argument("dir", help="the suite folder (suite.json plus its logs)")
    v.add_argument("--device", default="auto", help="where to replay: auto (default), cpu or cuda[:i]")
    v.add_argument("--plant-replay", type=int, default=None, metavar="K",
                   help="also change one ulp of op K in this device's own replay, as a faulty auditor would: "
                        "the referee must then name the replay")
    v.add_argument("--log", dest="logs", action="append", default=None, help="verify only this log (repeatable)")
    _add_json_out(v, help="also write the result as JSON here")
    v.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    c = s3.add_parser("cross", help="one command for a new device: record this device's suite into --out, "
                                    "verify a peer's suite here, verify this device's suite on the CPU")
    c.add_argument("peer", help="a suite folder recorded on another device")
    c.add_argument("--out", required=True, help="the folder for this device's suite")
    c.add_argument("--device", default="auto", help="this device: auto (default), cpu or cuda[:i]")
    c.add_argument("--quick", action="store_true", help="record the small shapes")
    _add_json_out(c, help="also write both results as JSON here")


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
    _add_json_out(v, help="also write the agent JSON here")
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
    _add_json_out(f, help="also write the agent JSON here")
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
    _add_json_out(c, help="also write the agent JSON here")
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
    r.add_argument("--runs", type=int, default=1, help="above 1: also run the eval this many times at every "
                                                      "batch size and record the spread (docs/REPLAY.md)")
    r.add_argument("--agent-log", default=None, help="an agent log (truestar agentlog) whose digest the "
                                                     "certificate carries")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    z = s2.add_parser("spread", help="zero spread eval mode: run the eval N times at every batch size, state "
                                     "spread 0 or name the first sample that moved")
    z.add_argument("harness", help="eval.py defining get_model() and get_dataset()")
    z.add_argument("--runs", type=int, default=3, help="passes per batch size (default 3)")
    z.add_argument("--batch-sizes", default="1,7", help="batch sizes, each run at every pass (default 1,7)")
    z.add_argument("--device", default=None, help="cuda (default when present) or cpu")
    z.add_argument("--engine", choices=("truestar", "eager"), default="truestar",
                   help="truestar: the compiled program; eager: the PyTorch model as it is")
    z.add_argument("--seed", type=int, default=0, help="torch seed set before every pass (default 0)")
    _add_json_out(z, help="also write the agent JSON here")
    z.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    c = s2.add_parser("check", help="rerun here and compare with a certificate")
    c.add_argument("certificate", help="certificate JSON")
    c.add_argument("harness", help="eval.py")
    c.add_argument("--device", default=None, help="cuda (default when present) or cpu")
    c.add_argument("--batch-sizes", default=None, help="rerun at these batch sizes")
    _add_json_out(c, help="also write the agent JSON here")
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
    _add_json_out(c, help="also write the agent JSON here")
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
    _add_json_out(b, help="also write the agent JSON here")
    b.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    b.add_argument("command", nargs="+", help="after --: the command that writes a dump to {out} "
                                              "({python} is the interpreter in --pythons mode)")
