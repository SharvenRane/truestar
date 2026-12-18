"""`truestar serve`: run the server, or check its guarantee.

    truestar serve [--preset tiny|bench | --model HUB_ID_OR_FOLDER [--max-len 512]]
                   [--device cpu|cuda|reference] [--port 8000] [--chunk N]
                   [--no-prefix-cache] [--max-batch 32] [--max-rows 512] [--decode-buckets 1,8,32]
    truestar serve --check [--device cpu|cuda] [--decode-buckets 1,8,32] [--format json] [--json-out out.json]
    truestar serve --rollout --model HUB_ID_OR_FOLDER [--dtype bf16|f32|f16] [--device cpu|cuda] [--port 8000]
                   [--wait-sync]      (RL rollouts with weight syncs, serve/rollout.py)

Exit codes of --check: 0 the guarantee holds (TS1400) and the float64 check agrees (TS1408), 1 a
finding (TS1401 or TS1402), 2 usage error or the executor is unavailable (TS1407).

    truestar serve --receipt-diff A.json B.json [--format agent]

compares two serve receipts (serve/receipt.py): exit 0 the output bits are equal (TS2762), 1 they differ
(TS2764 explained by a condition outside the measured scope, TS2763 not explained), 2 a receipt is
unreadable (TS2760), edited (TS2761) or of another model or request (TS2765).
"""

from __future__ import annotations

import json
import sys
from ..outflags import add_json_out as _add_json_out

EXIT_OK, EXIT_FINDING, EXIT_USAGE = 0, 1, 2


def executor_unavailable(exc: BaseException) -> bool:
    """True when ``exc`` says the serving executor cannot run here (TS1407): a missing package (numba,
    triton) or no usable CUDA device. Anything else is a failure of the check itself (TS1438)."""
    if isinstance(exc, ImportError):
        return True
    text = str(exc).lower()
    return ("cuda" in text and ("not available" in text or "no cuda" in text or "driver" in text)) or \
        "numba" in text


def add_parser(sub) -> None:
    """Register the ``serve`` subcommand and its options on an argparse subparsers object.

    Args:
        sub: the object ``add_subparsers`` returned.
    """
    p = sub.add_parser("serve", help="a small LLM server whose answers do not change with batching, prefix "
                                     "caching or chunked prefill (OpenAI compatible subset)")
    p.add_argument("--preset", default="tiny", choices=("tiny", "bench"), help="model built from a config in code")
    p.add_argument("--model", default=None, help="a Hugging Face checkpoint: a local folder or a Hub id "
                   "(downloaded with huggingface_hub); weights read by Truestar's own loader, text through its "
                   "tokenizer.json (docs/history/SERVE_LOG.md, Real checkpoints)")
    p.add_argument("--max-len", type=int, default=512, help="with --model: positions per sequence")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "reference"),
                   help="compiled float32 on cpu or cuda, or the float64 reference interpreter")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on")
    p.add_argument("--port", type=int, default=8000, help="port to listen on")
    p.add_argument("--max-batch", type=int, default=32, help="running sequences at most")
    p.add_argument("--max-rows", type=int, default=None,
                   help="tokens per step at most (default 512, or the largest decode bucket)")
    p.add_argument("--decode-buckets", default=None, metavar="SIZES",
                   help="pad every step's rows to the smallest of these row counts, such as 1,8,32 (one compiled "
                        "shape and one CUDA graph each; the largest is the rows per step); default: powers of two")
    p.add_argument("--chunk", type=int, default=None, help="chunked prefill: prompt tokens per step")
    p.add_argument("--no-prefix-cache", action="store_true", help="turn the prefix cache off")
    p.add_argument("--check", action="store_true", help="check the guarantee and the float64 agreement, then exit")
    p.add_argument("--receipt-diff", nargs=2, metavar=("A", "B"), default=None,
                   help="compare two serve receipts (JSON files, or saved response bodies holding one): are the "
                        "output bits equal, and which differing condition explains a difference per "
                        "docs/BITS_SCOPE.md; then exit")
    _add_json_out(p, help="with --check: also write the report as JSON here")
    p.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    p.add_argument("--rollout", action="store_true",
                   help="serve RL rollouts of --model whose logprobs equal a Truestar trainer's bit for bit, with "
                        "weight syncs and policy versions (docs/ONPOLICY.md, Rollout servers)")
    p.add_argument("--dtype", default="bf16", choices=("f32", "bf16", "f16"), help="with --rollout: the sampler dtype")
    p.add_argument("--wait-sync", action="store_true",
                   help="with --rollout: hold no policy until the trainer pushes a full sync")


def _agent(status, code, codes, issues, **body):
    from truestar import __version__

    print(json.dumps({"schema_version": 1, "tool": "truestar", "command": "serve", "truestar_version": __version__,
                      "status": status, "exit_code": code, "codes": codes, "issues": issues, "next_actions": [],
                      **body}))


def _buckets(a):
    """The parsed --decode-buckets (None without it) and the rows per step that go with it."""
    from .buckets import DecodeBuckets

    if a.decode_buckets is None:
        return None, (512 if a.max_rows is None else a.max_rows)
    b = DecodeBuckets.parse(a.decode_buckets)
    return b, (b.largest if a.max_rows is None else a.max_rows)


def run(a) -> int:
    """Run ``truestar serve``: check the guarantee with ``--check``, else serve HTTP until interrupted.

    Args:
        a: the parsed arguments.

    Returns:
        The exit code: 0 after a clean shutdown, 2 for bad decode buckets (TS1439), a checkpoint that
        cannot be loaded or an executor that is unavailable (TS1407). With ``--check`` the code of the
        check.
    """
    from .buckets import BucketError
    from .model import TinyLM, config

    if getattr(a, "receipt_diff", None):
        return _receipt_diff(a)
    if getattr(a, "rollout", False) and not a.check:
        from .rollout import run as run_rollouts
        return run_rollouts(a)
    try:
        buckets, max_rows = _buckets(a)
    except BucketError as exc:
        if a.check and a.format == "agent":
            _agent("error", EXIT_USAGE, ["TS1439"], [{"code": "TS1439", "message": str(exc)}])
        else:
            print(f"truestar serve: {exc}", file=sys.stderr)
        return EXIT_USAGE
    a.max_rows = max_rows
    if a.check:
        return _check(a)
    from .engine import Engine, StepRunner
    from .http import serve

    tok, name = None, f"truestar-{a.preset}"
    if a.model:
        import os

        from .pretrained import PretrainedServeError, fetch, load

        try:
            folder = a.model if os.path.isdir(a.model) else fetch(a.model)
            model, tok = load(folder, max_len=a.max_len, max_batch=a.max_batch)
        except (PretrainedServeError, ValueError, OSError) as exc:
            print(f"truestar serve: {exc}", file=sys.stderr)
            return EXIT_USAGE
        name = a.model
    try:
        if not a.model:
            model = TinyLM(config(a.preset))
        runner = StepRunner(model, a.device)
    except Exception as exc:   # no GPU, no numba
        print(f"truestar serve: TS1407 the executor {a.device!r} is unavailable: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if runner.fallbacks:
        print(f"truestar serve: TS1406 the compiled step has {runner.fallbacks} fallbacks", file=sys.stderr)
    try:
        eng = Engine(model, runner=runner, max_batch=a.max_batch, chunk=a.chunk, prefix_cache=not a.no_prefix_cache,
                     max_rows=a.max_rows, tokenizer=tok, buckets=buckets)
    except BucketError as exc:
        print(f"truestar serve: {exc}", file=sys.stderr)
        return EXIT_USAGE
    eng.warmup()
    srv = serve(eng, a.host, a.port, model_name=name)
    print(f"truestar serve: {name} on {a.device}, http://{a.host}:{srv.server_address[1]}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        eng.stop()
        srv.server_close()
    return EXIT_OK


def _check(a) -> int:
    from .check import run_check

    buckets, _ = _buckets(a)
    if a.device == "reference":
        print("truestar serve --check: --device must be cpu or cuda (the reference is the float64 side)",
              file=sys.stderr)
        return EXIT_USAGE
    try:
        rep = run_check(a.preset, a.device, buckets=buckets)
    except Exception as exc:
        code = "TS1407" if executor_unavailable(exc) else "TS1438"
        what = (f"the executor {a.device!r} is unavailable" if code == "TS1407"
                else "the check could not complete")
        msg = f"{code} {what}: {type(exc).__name__}: {exc}"
        if a.format == "agent":
            _agent("error", EXIT_USAGE, [code], [{"code": code, "message": msg}])
        else:
            print(f"truestar serve --check: {msg}", file=sys.stderr)
        return EXIT_USAGE
    bad = "TS1401" in rep["codes"] or "TS1402" in rep["codes"]
    if rep["fallbacks"]:
        rep["codes"].append("TS1406")
    code = EXIT_FINDING if bad else EXIT_OK
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    if a.format == "agent":
        issues = [{"code": c, "message": m} for c, m in _messages(rep)]
        _agent("finding" if bad else "ok", code, sorted(set(rep["codes"])), issues, report=rep)
        return code
    w = max([44] + [len(r["scenario"]) for r in rep["rows"]])
    for r in rep["rows"]:
        mark = "bitwise" if r["bitwise"] else f"DIFFERS from token {r['first_difference']}"
        print(f"{r['scenario']:{w}} {r['request']:8} {r['tokens']} tokens, {r['cached_tokens']:3} cached: {mark}")
    f = rep.get("float64")
    if f:
        print(f"float64 reference: greedy tokens {'equal' if f['tokens_equal'] else 'differ at ' + str(f['first_difference'])}"
              f", float32 logprob error {f['float32_logprob_max_error']:.2e}; reference vs no cache: tokens "
              f"{'equal' if f['reference_vs_no_cache_tokens_equal'] else 'DIFFER'}, logprob error "
              f"{f['reference_vs_no_cache_logprob_error']:.1e}")
    for c, m in _messages(rep):
        print(f"{c}: {m}")
    return code


_DIFF_EXIT = {"TS2762": EXIT_OK, "TS2763": EXIT_FINDING, "TS2764": EXIT_FINDING, "TS2765": EXIT_USAGE}
_DIFF_STATUS = {"TS2762": "ok", "TS2763": "finding", "TS2764": "finding", "TS2765": "error"}


def _receipt_diff(a) -> int:
    """``truestar serve --receipt-diff A B``: exit 0 equal bits (TS2762), 1 different bits (TS2764 explained,
    TS2763 not explained by the scope table), 2 unreadable, edited or not comparable receipts."""
    from .receipt import ReceiptError, diff

    try:
        d = diff(*a.receipt_diff)
    except ReceiptError as exc:
        if a.format == "agent":
            _agent("error", EXIT_USAGE, [exc.code], [{"code": exc.code, "message": str(exc).splitlines()[0]}])
        else:
            print(f"truestar serve --receipt-diff: {exc}", file=sys.stderr)
        return EXIT_USAGE
    code = _DIFF_EXIT[d["code"]]
    if a.format == "agent":
        _agent(_DIFF_STATUS[d["code"]], code, [d["code"]], [{"code": d["code"], "message": d["message"]}],
               receipt_diff=d)
        return code
    print(f"A {d['a'][:16]}  B {d['b'][:16]}  output bits: {'equal' if d['same_bits'] else 'DIFFER'}")
    print(f"scope column: {d['column'] or 'none'}" + (f" ({d['column_reason']})" if d["column_reason"] else ""))
    for x in d["differences"]:
        cite = x["row"] or "no row"
        if x["evidence"]:
            cite += "; " + ", ".join(x["evidence"])
        print(f"  {x['condition']:16} {json.dumps(x['a'])} -> {json.dumps(x['b'])}: {x['verdict']} ({cite})")
    print(f"{d['code']}: {d['message']}")
    return code


def _messages(rep):
    out = []
    if "TS1400" in rep["codes"]:
        out.append(("TS1400", f"every scenario gives the alone run's tokens and logprobs bit for bit ({rep['executor']})"))
    if "TS1401" in rep["codes"]:
        bad = [r for r in rep["rows"] if not r["bitwise"]]
        out.append(("TS1401", f"{len(bad)} scenario runs differ, first: {bad[0]['scenario']} ({bad[0]['request']}) "
                              f"from token {bad[0]['first_difference']}"))
    if "TS1402" in rep["codes"]:
        out.append(("TS1402", "the float32 server disagrees with the float64 reference beyond a near tie"))
    if "TS1408" in rep["codes"]:
        out.append(("TS1408", "greedy tokens equal the float64 reference server, which equals a forward with no cache"))
    if "TS1406" in rep["codes"]:
        out.append(("TS1406", f"the compiled step has {rep['fallbacks']} fallbacks"))
    return out
