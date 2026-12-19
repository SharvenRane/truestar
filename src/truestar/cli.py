"""Command line: truestar check model.py, truestar export model.py -o model.tstar, truestar run model.tstar,
truestar record model.py -o run.tsrec, truestar diff run.tsrec --replay, truestar range model.py --target fp16,
truestar compile model.py --precision auto --max-flips 0

model.py defines get_model() returning an nn.Module and get_inputs() returning a tensor or a tuple
of forward arguments (optionally a (args, kwargs) pair via get_kwargs()).

Exit codes: 0 every backend matches, 1 divergence or suspect result, 2 usage error.
For export: 0 artifact written, 1 export refused (nothing written), 2 usage error.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys

from ._commands import REPRO_DIR
from .outflags import add_json_out as _add_json_out

EXIT_OK, EXIT_DIVERGENT, EXIT_USAGE = 0, 1, 2


class ModelFileError(Exception):
    """The model file is missing, fails to import, or lacks the required functions (TS020)."""

    code = "TS020"


class _Parser(argparse.ArgumentParser):
    """argparse that raises instead of exiting, so `--format agent` can still emit JSON."""

    def error(self, message):
        raise _UsageError(_suggest_choice(message), self)


class _UsageError(Exception):
    """A usage error, with the parser (command or subcommand) whose usage line fits it."""

    def __init__(self, message, parser=None):
        super().__init__(message)
        self.parser = parser


def _suggest_choice(message: str) -> str:
    """An argparse "invalid choice" message with the nearest choices instead of the full list
    (`truestar chek` -> did you mean 'check'?); the full list stays when nothing is near."""
    import difflib
    import re

    m = re.match(r"argument (\S+): invalid choice: '?(.*?)'? \(choose from (.*)\)$", message, re.S)
    if not m:
        return message
    choices = [c.strip().strip("'\"") for c in m.group(3).split(",")]
    near = difflib.get_close_matches(m.group(2), choices, n=3, cutoff=0.6)
    if not near:
        return message
    return (f"argument {m.group(1)}: invalid choice: {m.group(2)!r}; did you mean "
            f"{' or '.join(repr(n) for n in near)}?")


_EPILOG = """start here:
  truestar check model.py      check a model (get_model(), get_inputs()) against float64
  truestar backends            the backends PyTorch can use on this machine
  truestar explain TS010       what a TS code means and how to fix it
  truestar COMMAND --help      the flags of one command

guide: https://github.com/SharvenRane/truestar/blob/main/docs/FIRST_TEN_MINUTES.md"""


def _load(path: str):
    if not os.path.isfile(path):
        raise ModelFileError(f"{path} not found")
    # Register the file under its own name, so classes defined in it have findable source
    # (inspect) and can be pickled into repros that import them again.
    stem = os.path.splitext(os.path.basename(path))[0]
    name = stem if stem.isidentifier() and stem not in sys.modules else "truestar_user_model"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        raise ModelFileError(f"importing {path} failed: {type(exc).__name__}: {exc}") from exc
    for fn in ("get_model", "get_inputs"):
        if not hasattr(mod, fn):
            raise ModelFileError(f"{path} must define {fn}(): get_model() returns an nn.Module, get_inputs() a "
                                  "tensor or a tuple of forward arguments (an example: "
                                  "https://github.com/SharvenRane/truestar/blob/main/examples/cpu_check.py)")
    try:
        kwargs = mod.get_kwargs() if hasattr(mod, "get_kwargs") else None
        return mod.get_model(), mod.get_inputs(), kwargs
    except Exception as exc:
        raise ModelFileError(
            f"calling get_model() / get_inputs() in {path} failed: {type(exc).__name__}: {exc}"
        ) from exc


def _load_sized(path: str, name: str):
    """For --sweep: a build(size) function over a model file whose get_model() and/or
    get_inputs() take the size as the keyword ``name``."""
    import inspect

    if not os.path.isfile(path):
        raise ModelFileError(f"{path} not found")
    stem = os.path.splitext(os.path.basename(path))[0]
    modname = stem if stem.isidentifier() and stem not in sys.modules else "truestar_user_model"
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    sys.modules[modname] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        raise ModelFileError(f"importing {path} failed: {type(exc).__name__}: {exc}") from exc
    for fn in ("get_model", "get_inputs"):
        if not hasattr(mod, fn):
            raise ModelFileError(f"{path} must define {fn}(): get_model() returns an nn.Module, get_inputs() a "
                                  "tensor or a tuple of forward arguments (an example: "
                                  "https://github.com/SharvenRane/truestar/blob/main/examples/cpu_check.py)")

    def takes(fn) -> bool:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(p.kind == p.VAR_KEYWORD for p in params.values())

    sized = [f for f in ("get_model", "get_inputs") if takes(getattr(mod, f))]
    if not sized:
        raise ModelFileError(f"--sweep {name}: neither get_model() nor get_inputs() in {path} takes "
                             f"a keyword argument {name!r}; add it to the one that builds the size")

    def build(size: int):
        try:
            model = mod.get_model(**({name: size} if "get_model" in sized else {}))
            inputs = mod.get_inputs(**({name: size} if "get_inputs" in sized else {}))
            kwargs = mod.get_kwargs() if hasattr(mod, "get_kwargs") else None
        except Exception as exc:
            raise ModelFileError(f"building {path} at {name}={size} failed: "
                                 f"{type(exc).__name__}: {exc}") from exc
        return model, inputs, kwargs

    return build


def _build_parser() -> argparse.ArgumentParser:
    from . import __version__
    from ._commands import SUMMARY

    p = _Parser(prog="truestar", description=SUMMARY,
                epilog=_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-V", "--version", action="version", version=f"truestar {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser, metavar="COMMAND")
    c = sub.add_parser("check", help="compare a model across every backend on this machine")
    c.add_argument("model", help="python file defining get_model() and get_inputs()")
    c.add_argument("--backends", help="comma separated, e.g. cpu,cuda (default: all available)")
    _add_json_out(c, help="also write the full report as JSON here")
    c.add_argument("--repro-dir", default=REPRO_DIR, help="where to write repro scripts")
    c.add_argument("--no-repro", action="store_true", help="do not write repro scripts")
    c.add_argument("--top", type=int, default=5, help="layers to list per backend")
    c.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text (default, for people) or agent (versioned JSON on stdout, see "
                        "docs/AGENT_INTERFACE.md)")
    c.add_argument("--backward", action="store_true",
                   help="check every module's backward pass (gradients) instead of the forward "
                        "(docs/GRAD_CHECK.md)")
    c.add_argument("--train", action="store_true",
                   help="check the training mode forward (and backward): batch statistics with the running "
                        "statistic update compared, keyed dropout masks identical on every backend")
    c.add_argument("--steps", type=int, default=0,
                   help="with --backward: also run this many SGD steps and flag gradient norm drift")
    c.add_argument("--lr", type=float, default=1e-2, help="with --steps: SGD learning rate")
    c.add_argument("--sweep", default=None, metavar="NAME:LO..HI",
                   help="find the first size where a backend diverges: get_model() and/or "
                        "get_inputs() take NAME as a keyword (docs/DEVICES.md)")
    from .prreceipt import add_flag as _receipt_flag, add_parser as _add_receipt  # docs/RECEIPTS.md

    _receipt_flag(c)
    pr = sub.add_parser("probe", help="special value probe: NaN, inf, subnormals, minus zero and "
                                      "casts on every backend against IEEE (docs/DEVICES.md)")
    pr.add_argument("--specials", action="store_true", required=True,
                    help="run the special value battery (the only probe today)")
    pr.add_argument("--backends", help="comma separated (default: every real backend here and "
                                       "every sim:* profile)")
    pr.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"),
                    help="dtype the special values are probed in")
    _add_json_out(pr, help="also write the JSON here")
    pr.add_argument("--format", choices=("text", "agent"), default="text",
                    help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    from .fix.cli import add_parser as _add_fix

    _add_fix(sub)
    from .rangecheck.cli import add_parser as _add_range

    _add_range(sub)
    from .roundmodel.cli import add_parser as _add_roundmodel  # docs/ROUNDING_MODEL.md

    _add_roundmodel(sub)
    from .bounds.cli import add_parser as _add_bounds  # docs/VERIFIER_BOUNDS.md

    _add_bounds(sub)
    from .certs.cli import add_parser as _add_certs  # docs/CERTIFICATES.md

    _add_certs(sub)
    from .precplan.cli import add_parser as _add_compile  # docs/PRECISION.md

    _add_compile(sub)

    from .intref.cli import add_parser as _add_intref  # docs/INTREF.md

    _add_intref(sub)
    from .parallel.cli import add_parser as _add_parallel  # docs/PARALLEL.md

    _add_parallel(sub)
    from .parallel.launch import add_parser as _add_launch  # docs/PARALLEL.md, Launching

    _add_launch(sub)
    from .spikes.cli import add_parser as _add_replay  # docs/SPIKES.md

    _add_replay(sub)

    from .conform.cli import add_parser as _add_conform  # docs/CONFORM.md

    _add_conform(sub)
    from .evidence.cli import add_parser as _add_evidence  # docs/EVIDENCE_REPORT.md

    _add_evidence(sub)
    from .fingerprint.cli import add_parser as _add_fingerprint  # docs/CROSS_CHIP.md

    _add_fingerprint(sub)
    from .prefixcheck.cli import add_parser as _add_prefixcheck  # docs/PREFIX_CHECK.md

    _add_prefixcheck(sub)
    from .serve.cli import add_parser as _add_serve  # docs/SERVE.md

    _add_serve(sub)

    from .orderprobe import add_parser as _add_orderprobe  # docs/ORDERPROBE.md

    _add_orderprobe(sub)
    from .selftest.cli import add_parser as _add_selftest  # docs/SELFTEST.md

    _add_selftest(sub)
    from .vouch import add_parser as _add_vouch  # docs/VOUCH.md

    _add_vouch(sub)
    from .witness.cli import add_parser as _add_witness  # docs/WITNESS.md

    _add_witness(sub)
    from .sentinel.cli import add_parser as _add_sentinel  # docs/SENTINEL.md

    _add_sentinel(sub)
    cw = sub.add_parser("convert-weights", help="convert a weights or inputs file to safetensors, checked in "
                        "float64 (pickle files only with --allow-pickle; docs/SAFE_LOADING.md)")
    cw.add_argument("src", help="weights or inputs file to convert (safetensors, .npy, .npz or a torch.save file)")
    cw.add_argument("dst", help="safetensors file to write")
    cw.add_argument("--allow-pickle", action="store_true",
                    help="read a pickle file (.pt, .bin) you trust, in a separate process")
    from .models.importers import add_parser as _add_import  # import gguf|mlx (docs/IMPORT.md)

    _add_import(sub)
    from .manifest import add_parsers as _manifest_parsers  # manifest, certify (docs/RELEASES.md)

    _manifest_parsers(sub)
    b = sub.add_parser("backends", help="list the backends on this machine as JSON")
    b.add_argument("--sims", action="store_true",
                   help="also list every simulated backend (sim:*) with its rules and sources")
    b.set_defaults(format="agent")
    cc = sub.add_parser("cache", help="the persistent compile cache: info (JSON) or clear")
    cc.add_argument("action", choices=("info", "clear", "trim"),
                    help="info: size and entries as JSON; clear: delete every entry; trim: delete least "
                         "recently used entries until the cache is under 90%% of its cap")
    cc.set_defaults(format="agent")
    _add_reference_parsers(sub)
    m = sub.add_parser("mcp", help="run the MCP server on stdin/stdout")
    m.add_argument("--impl", choices=("auto", "sdk", "builtin"), default="auto",
                   help="auto and builtin: the builtin server (MCP 2026-07-28 and the 2025 revisions, tasks, "
                        "progress, cancellation, resources); sdk: the official mcp package, tools only")
    m.set_defaults(format="text")
    e = sub.add_parser("export", help="export a model to a verified .tstar artifact, or with --to to a deployable "
                                      "file verified in its own runtime")
    e.add_argument("model", help="python file defining get_model() and get_inputs()")
    e.add_argument("-o", "--output", required=True, help="artifact path, e.g. model.tstar or model.onnx")
    e.add_argument("--to", choices=("tstar", "onnx", "litert", "tflite", "coreml", "executorch", "pte", "c"),
                   default="tstar",
                   help="file format (default tstar); onnx, litert, coreml, executorch and c run the written file in "
                        "its runtime and refuse it when it fails; c is one C99 file that runs without Python "
                        "(docs/EXPORT.md, Deploy targets)")
    e.add_argument("--runtime", default=None, help="runtime that verifies the file (default: ort:cpu, "
                                                   "tflite:interp, pte:cpu, c:cc)")
    e.add_argument("--force", action="store_true", help="write the file even when its runtime check fails (TS1415)")
    e.add_argument("--samples", type=int, default=4, help="inputs the file is checked on, the example first (default 4)")
    _add_json_out(e, help="--to: also write the report as JSON here")
    e.add_argument("--static-batch", action="store_true", help="freeze the batch size (default: symbolic B)")
    e.add_argument("--max-batch", type=int, default=None, help="upper bound of the batch symbol (default: none)")
    e.add_argument("--dynamic", action="append", metavar="ARG:AXIS[=NAME[MIN..MAX]]",
                   help="make more dims symbolic, for example --dynamic x:1=T or --dynamic extras.0:2=S[8..512] "
                        "(a dotted path reaches into a nested argument; repeatable)")
    e.add_argument("--second-batch", type=int, default=None, help="batch size of the second check (default 7)")
    e.add_argument("--tolerance", type=float, default=None, help="max relative error vs PyTorch float64")
    e.add_argument("--decompose", action="store_true", help="import the core ATen graph")
    e.add_argument("--weights", action="append", metavar="NAME",
                   help="native function (@truestar.native): a parameter whose example value is stored in the "
                        "file, for example --weights p (repeatable)")
    e.add_argument("--size", action="append", metavar="SYM=N",
                   help="native function: size of a symbol in its second check, or SYM=none to skip it")
    _receipt_flag(e)
    _add_receipt(sub)
    pc = sub.add_parser("port", help="check that a second implementation computes the same model")
    pc.add_argument("reference", help="python file defining get_model() and get_inputs()")
    pc.add_argument("candidate", help="python file defining get_model() or get_model(reference); "
                                      "gguf:model.gguf (llama.cpp), jax:file.py or keras:file.py "
                                      "(docs/PORT_ENGINES.md)")
    pc.add_argument("--kv-type", choices=("f32", "f16"), default="f32", help="gguf: KV cache type (default f32)")
    pc.add_argument("--threads", type=int, default=4, help="gguf: engine threads (default 4)")
    pc.add_argument("--keras-backends", default="jax,torch", help="keras: backends to run (default jax,torch)")
    _add_json_out(pc, help="also write the agent JSON here")
    pc.add_argument("--top", type=int, default=5, help="modules to list")
    pc.add_argument("--format", choices=("text", "agent"), default="text",
                    help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    kc = sub.add_parser("kernel", help="check a kernel against a reference over many inputs "
                                       "with derived tolerances")
    kc.add_argument("reference", help="python file defining reference(*inputs) (or a KernelBench "
                                      "Model) and get_inputs()")
    kc.add_argument("candidate", help="python file defining kernel(*inputs), candidate(*inputs) "
                                      "or a KernelBench ModelNew")
    kc.add_argument("--device", default=None, help="cpu or cuda (default: cuda when present)")
    kc.add_argument("--dtypes", default=None, help="also check these dtypes, e.g. float16,bfloat16")
    kc.add_argument("--no-shapes", action="store_true", help="skip the shape variants")
    kc.add_argument("--repeats", type=int, default=2, help="runs per input for the determinism check")
    kc.add_argument("--no-lean", action="store_true", help="skip the test of whether errors "
                    "within the tolerance lean one way (TS1300)")
    kc.add_argument("--no-symbolic", action="store_true", help="skip the exact arithmetic "
                    "equivalence check (TS1570 to TS1572)")
    kc.add_argument("--allow-tf32", action="store_true", help="allow TF32 on a float32 task "
                    "(by default it is TS1301, divergent) and derive the bound for TF32")
    kc.add_argument("--strict-bound", action="store_true", help="no bounded exceedance: every "
                    "element within its bound")
    kc.add_argument("--no-degeneracy", action="store_true", help="skip the check that the "
                    "task's reference moves when its inputs and weights do (TS1302)")
    kc.add_argument("--no-process-repeat", action="store_true", help="skip the run of the candidate "
                    "in a second Python process, compared bit for bit with this one (TS203)")
    kc.add_argument("--eval-mode", action="store_true", help="run a Model with BatchNorm "
                    "layers and its ModelNew in eval mode (running statistics); by default "
                    "they run in train mode, as a new nn.Module does")
    _add_json_out(kc, help="also write the agent JSON here")
    kc.add_argument("--format", choices=("text", "agent"), default="text",
                    help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    from .edge_cli import add_parsers as _edge_parsers  # verify, firstdiff, bits, bisect, migrate-check, evalcert
    _edge_parsers(sub)
    from .attest.cli import add_parser as _attest_parser  # keygen, wrap, verify, select (docs/ATTEST.md)
    _attest_parser(sub)
    v = sub.add_parser("invariance", help="check that a row's result does not depend on the batch")
    v.add_argument("model", help="python file defining get_model() and get_inputs()")
    v.add_argument("--backends", help="comma separated, e.g. cpu,cuda (default: all available)")
    v.add_argument("--sizes", default="2,7,64", help="batch sizes to place the row in")
    v.add_argument("--rows", type=int, default=2, help="example rows to check")
    v.add_argument("--decode", type=int, default=None, help="greedy tokens for token models (default 4)")
    v.add_argument("--seq-pad", type=int, default=None, help="sequence right padding for token models (default 5)")
    v.add_argument("--no-flags", action="store_true", help="do not rerun with torch flag sets")
    v.add_argument("--train", action="store_true",
                   help="training mode: keyed dropout masks drawn per row; training batch norm is batch dependent")
    _add_json_out(v, help="also write the agent JSON here")
    v.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    r = sub.add_parser("run", help="run a .tstar artifact (no model code needed)")
    r.add_argument("artifact", help=".tstar file written by truestar export")
    r.add_argument("inputs", nargs="?", help="a .safetensors file holding a tensor, a list or a dict of tensors "
                   "(safeload.save_structured); a .pt file only with --allow-pickle")
    r.add_argument("--allow-pickle", action="store_true",
                   help="read a .pt inputs file you trust, in a separate process (refused by default, TS1980)")
    r.add_argument("-o", "--output", help="save the outputs here")
    r.add_argument("--info", action="store_true", help="print the signature and verification evidence")
    r.add_argument("--executor", default=None,
                   help="reference (default), cpu, cuda, cpu:float16 or cuda:float16 (see docs/COMPILER.md)")
    from .recdiff.cli import add_parsers as _recdiff_parsers  # record, diff, splice (docs/RECORD_DIFF.md, docs/DEBUGGER.md)
    _add_rlpair_parser(sub)  # rlpair (docs/RL_PAIR.md)

    _recdiff_parsers(sub)
    _add_profile_parser(sub)  # profile (docs/PROFILE.md)
    from .outflags import unify

    return unify(p)  # one output vocabulary on every --format (truestar.outflags)


_REFERENCE = ("codes", "explain", "switches", "bugreport")  # answered without building the full parser


def _add_reference_parsers(sub) -> None:
    """`truestar codes`, `explain` and `switches`: read only tables, no torch."""
    k = sub.add_parser("codes", help="list truestar codes as JSON: code, severity and slug, one per line "
                       "(--full adds meaning and fix)")
    k.add_argument("code", nargs="*", help="only these codes (TS010, ts10, 10 or a slug)")
    k.add_argument("--prefix", help="only codes starting with this, for example TS2 or ts21")
    k.add_argument("--search", help="only codes whose slug, meaning or fix contains this text (case ignored)")
    k.add_argument("--full", action="store_true", help="every field: meaning and fix too (about 320 KB "
                   "for the whole table)")
    k.set_defaults(format="agent")
    ex = sub.add_parser("explain", help="what a TS code means and how to fix it (docs/ERRORS.md)")
    ex.add_argument("code", nargs="+", help="one or more codes, for example TS861")
    ex.add_argument("--format", choices=("text", "agent"), default="text",
                    help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    sw = sub.add_parser("switches", help="the TRUESTAR_* environment switches set here, and what each does "
                        "to the bits (JSON; docs/SWITCHES.md)")
    sw.add_argument("--all", action="store_true", help="also list every switch Truestar reads")
    sw.add_argument("--id", action="store_true", help="also give the kernel set ID: the digest of the code that "
                    "decides the bits, with the bit affecting settings set here (truestar.kernelset)")
    sw.add_argument("--strict", action="store_true", help="with --id: exit 1 (TS2401, TS2402) when a bit affecting "
                    "switch or an unknown TRUESTAR_ name is set")
    sw.set_defaults(format="agent")
    from .bugreport import add_parser as _add_bugreport

    _add_bugreport(sub)


def _reference_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="truestar")
    _add_reference_parsers(p.add_subparsers(dest="cmd", required=True, parser_class=_Parser))
    return p


def _fast(argv) -> "int | None":
    """Answers that need no torch: --version and the top level help (both exit through SystemExit(0),
    as argparse does), and the help on stderr with exit 2 for a bare `truestar`. None means: parse."""
    from . import _commands

    if argv in (["--version"], ["-V"]):
        print(f"truestar {_commands.version()}")
        raise SystemExit(EXIT_OK)
    if argv in (["-h"], ["--help"]):
        print(_commands.render_help())
        raise SystemExit(EXIT_OK)
    if not argv:
        print(_commands.render_help(), file=sys.stderr)
        return EXIT_USAGE
    return None


def _add_profile_parser(sub) -> None:
    """`truestar profile`; kept here so building the parser does not import torch."""
    r = sub.add_parser("profile", help="GPU or CPU time per compiled step, mapped to IR ops and source lines")
    r.add_argument("model", help="python file defining get_model() and get_inputs()")
    r.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                   help="cuda (default) times steps with CUDA events, cpu with the host clock")
    r.add_argument("--dtype", default="float32", help="float32 (default), float16 or bfloat16")
    r.add_argument("--iters", type=int, default=30, help="timed calls (default 30)")
    r.add_argument("--warmup", type=int, default=3, help="untimed calls after the first (default 3)")
    r.add_argument("--tf32", action="store_true", help="allow TF32 for float32 dot products and convolutions")
    r.add_argument("--sentinels", default=None, help="profile with sentinels (compiled in checks), e.g. nan,div or all")
    r.add_argument("--crosscheck", action="store_true",
                   help="also run the calls under torch.profiler and compare counts and totals")
    r.add_argument("--top", type=int, default=15, help="steps and lines to list in the text table")
    _add_json_out(r, help="also write the agent JSON here")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def _add_rlpair_parser(sub) -> None:
    """`truestar rlpair` (P15); kept here so building the parser does not import torch."""
    r = sub.add_parser("rlpair", help="compare RL trainer and sampler logprobs and localize the gap")
    r.add_argument("pair", nargs="?", default=None,
                   help="python file defining get_model(), get_tokens(), get_prompt_len() "
                        "and sample_logits(model, tokens, prompt_len); not used with --rollout or --score")
    r.add_argument("--rollout", default=None, metavar="OUT.npz",
                   help="sample the built in policy on --device and write the rollout file (the sampler of a "
                        "pair on two machines or two GPU vendors)")
    r.add_argument("--score", default=None, metavar="IN.npz",
                   help="recompute a rollout file's logits and logprobs on --device and compare them bitwise; "
                        "reports the KL divergence (exit 0 only when it is exactly 0)")
    r.add_argument("--mode", choices=("same_bits", "policy", "eager"), default="policy",
                   help="with --rollout: policy (policy invariant programs, default), eager (the same source "
                        "run eagerly by PyTorch) or same_bits (cross vendor, GPU only; round once math, "
                        "cos and sin included)")
    r.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32",
                   help="with --rollout: the policy's precision (default float32)")
    r.add_argument("--rows", type=int, default=8, help="with --rollout: prompts (default 8)")
    r.add_argument("--steps", type=int, default=24, help="with --rollout: tokens per prompt (default 24)")
    r.add_argument("--seed", type=int, default=7, help="with --rollout: weights, prompts and draws (default 7)")
    r.add_argument("--device", default=None, help="move the models here first, e.g. cpu or cuda")
    r.add_argument("--threshold", type=float, default=1e-3,
                   help="logprob difference counted as over threshold (default 1e-3)")
    r.add_argument("--clip", type=float, default=0.2, help="importance ratio clip range (default 0.2)")
    r.add_argument("--batch-sizes", default="2,7",
                   help="sampler batch composition check sizes, empty to skip (default 2,7)")
    r.add_argument("--step-module", default=None,
                   help="module whose calls are the decode steps (default: the model)")
    r.add_argument("--no-ops", action="store_true", help="skip op drilldown")
    r.add_argument("--strict", action="store_true",
                   help="exit 0 only for bitwise identical logprobs and a batch invariant sampler")
    r.add_argument("--kernels", choices=("default", "rl"), default="default",
                   help="rl was removed in 0.3 (Truestar does not run inside PyTorch) and is refused "
                        "with the native path: truestar.onpolicy on CompiledExecutor(policy_invariant=True)")
    r.add_argument("--tp", type=int, default=None,
                   help="also compare the trainer at TP 1 with the pair file's tp_logits(model, "
                        "tokens, tp) bitwise (a one device simulation)")
    r.add_argument("--top", type=int, default=5, help="worst positions and modules to list")
    _add_json_out(r, help="also write the agent JSON here")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def _wants_agent(argv) -> bool:
    """True when the command line asks for machine output: --format json or agent, --format auto off a
    terminal, or TRUESTAR_FORMAT with no explicit --format (truestar.outflags)."""
    from .outflags import machine_wanted

    return machine_wanted(argv)


def _env_format() -> str:
    """TRUESTAR_FORMAT: text, json, agent or auto; "" when unset or another value (truestar.outflags)."""
    from .outflags import env_format

    return env_format()


def _format_from_env(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Every --format takes the shared vocabulary (text, json, agent, auto) and defaults to TRUESTAR_FORMAT,
    so an agent that forgets the flag still gets one JSON document on stdout. An explicit --format wins."""
    from .outflags import unify

    return unify(parser)


def _model_arg(argv):
    argv = list(argv)
    if argv and argv[0] == "check":
        skip = False
        for a in argv[1:]:
            if skip:
                skip = False
            elif a in _VALUE_FLAGS:
                skip = True
            elif not a.startswith("-"):
                return a
    return None


_VALUE_FLAGS = ("--backends", "--json", "--json-out", "--repro-dir", "--top", "--format", "--steps", "--lr",
                "--sweep", "--receipt")


def _vtuple(v: str):
    import re

    return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:3])


def untested_torch():
    """(installed torch version, the installed truestar's declared torch range) when the installed
    torch is outside that range, else None. Read from package metadata, without importing torch;
    None when either distribution has no metadata (a source checkout on PYTHONPATH)."""
    import re
    from importlib import metadata

    try:
        have = metadata.version("torch")
        reqs = metadata.requires("truestar") or []
    except Exception:  # noqa: BLE001  (no metadata: nothing to compare)
        return None
    for r in reqs:
        m = re.match(r"\s*torch(?![\w.-])\s*([^;]*)$", r)
        if not m:
            continue
        spec = m.group(1).strip().strip("()")
        lo = re.search(r">=\s*([\d.]+)", spec)
        hi = re.search(r"<\s*([\d.]+)", spec)
        v = _vtuple(have)
        if (lo and v < _vtuple(lo.group(1))) or (hi and v >= _vtuple(hi.group(1))):
            return have, spec
        return None
    return None


def _warn_untested_torch() -> None:
    """One line on stderr when torch is outside the range this release declares (pip install
    --no-deps, or a torch installed after Truestar): the commands still run, untested."""
    bad = untested_torch()
    if bad is not None:
        print(f"truestar: warning: torch {bad[0]} is outside the range this release is tested with "
              f"({bad[1]}); results are untested (docs/COMPATIBILITY.md)", file=sys.stderr)


def main(argv=None) -> int:
    """The ``truestar`` command line: parse the arguments and run the subcommand.

    Args:
        argv: the arguments; None reads ``sys.argv``.

    Returns:
        The subcommand's exit code: 0 ok, 1 a finding, 2 a usage error (TS021 for bad arguments).
    """
    if argv is None:  # a real command line run: remember an uncaught exception for `truestar bugreport`
        from .bugreport import install_hook

        install_hook(sys.argv[1:])
    argv = sys.argv[1:] if argv is None else list(argv)
    from . import sandbox

    try:
        argv, sandbox_s = sandbox.split_flag(argv)
    except ValueError as exc:
        return _usage_refusal(argv, "TS021", str(exc))
    if sandbox_s is not None:
        sandbox.enter()
    fast = _fast(argv)
    if fast is not None:
        return fast
    build = _reference_parser if argv[0] in _REFERENCE else _build_parser
    try:
        a = _format_from_env(build()).parse_args(argv)
    except _UsageError as exc:
        from .bugreport import remember

        remember("usage", str(exc), argv, code="TS021")
        if _wants_agent(argv):
            from .agent import dumps, error_to_agent

            print(dumps(error_to_agent("TS021", str(exc), _model_arg(argv))))
        elif not argv:
            # bare `truestar`: the whole help, with the commands to start from
            _build_parser().print_help(sys.stderr)
        else:
            # the usage line of the command that failed (`truestar check` without a model shows
            # check's usage, not the list of every command)
            parser = exc.parser if exc.parser is not None else build()
            parser.print_usage(sys.stderr)
            print(f"{parser.prog}: error: {exc}", file=sys.stderr)
            if parser.prog != "truestar":
                print(f"run '{parser.prog} --help' for every flag", file=sys.stderr)
        return EXIT_USAGE

    if sandbox_s is not None:
        why = sandbox.refusal(a)
        if why is not None:
            return _usage_refusal(argv, sandbox.REFUSED, f"[{sandbox.REFUSED}] sandbox: {why}", a)
        sandbox.start_timer(sandbox_s, machine=getattr(a, "format", "text") in ("agent", "json"))
    _warn_untested_torch()
    from .progress import setup_logging

    setup_logging()
    if getattr(a, "receipt", None) and a.cmd != "receipt":
        from .prreceipt import capture

        return capture(a, argv, lambda: _dispatch(a))
    return _dispatch(a)


def _usage_refusal(argv, code: str, message: str, a=None) -> int:
    """A refusal before the command runs (exit 2): one JSON document on stdout when machine output was asked
    for, else ``error [CODE]: message`` on stderr."""
    machine = getattr(a, "format", None) in ("agent", "json") if a is not None else _wants_agent(argv)
    if machine:
        from .agent import dumps, error_to_agent

        print(dumps(error_to_agent(code, message, _model_arg(argv))))
    else:
        text = message[len(code) + 3:] if message.startswith(f"[{code}] ") else message
        print(f"error [{code}]: {text}", file=sys.stderr)
    return EXIT_USAGE


def _dispatch(a) -> int:
    """Run a parsed command and return its exit code."""
    if a.cmd == "backends":
        from .backends import available_backends

        import torch

        doc = {"backends": [x.as_dict() for x in available_backends()],
               "torch_version": torch.__version__}
        if a.sims:
            from .devsim import PROFILES

            doc["simulated"] = [p.as_dict() for p in PROFILES.values()]
        print(json.dumps(doc, indent=2))
        return EXIT_OK
    if a.cmd == "probe":
        return _probe(a)
    if a.cmd == "codes":
        from .agent import code_rows, dumps_rows

        doc = code_rows(a.code, a.prefix, a.search, a.full)
        print(json.dumps(doc, indent=2) if a.full else dumps_rows(doc))
        return EXIT_USAGE if doc.get("unknown") else EXIT_OK
    if a.cmd == "explain":
        from .codes import explain, with_doc_urls

        rows, unknown = [], []
        for name in a.code:
            try:
                rows.append(explain(name))
            except KeyError:
                unknown.append(name)
        if a.format == "agent":
            print(json.dumps({"codes": rows, "unknown": unknown}, indent=2))
        else:
            for r in rows:
                print(f"{r['code']} {r['severity']} {r['slug']}")
                print(f"  meaning: {r['meaning']}")
                print(f"  fix: {with_doc_urls(r['fix'])}")
                print(f"  docs: {r['url']}")
            for name in unknown:
                print(f"{name}: not a truestar code (`truestar codes --search WORD` finds codes by text)",
                      file=sys.stderr)
        return EXIT_OK if not unknown else EXIT_USAGE
    if a.cmd == "bugreport":
        from .bugreport import run_cli as bugreport_cli

        return bugreport_cli(a)
    if a.cmd == "switches":
        from .switches import RENAMED, SWITCHES, active

        def row(name, sw, value=None):
            d = {"name": name}
            if value is not None:
                d["value"] = value
            if sw is None and name in RENAMED:  # an old name: honored this release as its new switch
                new = RENAMED[name][0]
                d.update(SWITCHES[new].__dict__, renamed_to=new, code="TS2720")
                return d
            d.update(sw.__dict__ if sw else {"known": False})
            return d

        doc = {"set": [row(n, sw, v) for n, (v, sw) in active().items()],
               "unknown": [n for n, (_, sw) in active().items() if sw is None and n not in RENAMED],
               "renamed": {n: RENAMED[n][0] for n in active() if n in RENAMED}, "doc": "docs/SWITCHES.md"}
        from .outflags import renamed_warning

        for old, new in doc["renamed"].items():
            print(renamed_warning(old, new), file=sys.stderr)
        if a.all:
            doc["switches"] = [row(n, sw) for n, sw in sorted(SWITCHES.items())]
        code = EXIT_OK
        if a.id or a.strict:
            from .kernelset import KernelSetError, gate, record

            doc["kernelset"] = record()
            if a.strict:
                try:
                    gate(strict=True)
                except KernelSetError as e:
                    doc["kernelset"]["refused"] = {"code": e.code, "message": str(e)}
                    code = 1
        print(json.dumps(doc, indent=2))
        return code
    if a.cmd == "export":
        return _export(a)
    if a.cmd == "port":
        from .portcheck import cli as port_cli

        return port_cli(a)
    if a.cmd == "kernel":
        from .kernelcheck import cli as kernel_cli

        return kernel_cli(a)
    if a.cmd == "verify":
        from .verify import run as verify_run

        return verify_run(a)
    if a.cmd == "firstdiff":
        from .firstdiff import run as firstdiff_run

        return firstdiff_run(a)
    if a.cmd in ("bits", "bisect"):
        from .bits import run as bits_run

        return bits_run(a)
    if a.cmd == "migrate-check":
        from .migrate import run as migrate_run

        return migrate_run(a)
    if a.cmd == "evalcert":
        from .evalcert import run as evalcert_run

        return evalcert_run(a)
    if a.cmd == "agentlog":
        from .agentlog import run as agentlog_run

        return agentlog_run(a)
    if a.cmd == "referee":
        from .referee.command import run as referee_run

        return referee_run(a)
    if a.cmd == "attest":
        from .attest.cli import run as attest_run

        return attest_run(a)
    if a.cmd == "run":
        from .export.runner import main as run_main
        rargs = [a.artifact] + ([a.inputs] if a.inputs else []) + (["-o", a.output] if a.output else [])
        rargs += ["--info"] if a.info else []
        rargs += ["--allow-pickle"] if a.allow_pickle else []
        return run_main(rargs + (["--executor", a.executor] if a.executor else []))
    if a.cmd == "import":
        from .models.importers import cli as import_cli
        return import_cli(a)
    if a.cmd == "convert-weights":
        from .interop.safeload import main as convert_main
        return convert_main([a.src, a.dst] + (["--allow-pickle"] if a.allow_pickle else []))
    if a.cmd in ("manifest", "certify"):
        from .manifest import run_cli as manifest_cli
        return manifest_cli(a)
    if a.cmd == "invariance":
        from .invariance import run_cli

        return run_cli(a)
    if a.cmd == "rlpair":
        from .rlpair import run_cli as rlpair_cli

        return rlpair_cli(a)
    if a.cmd in ("record", "diff", "splice"):
        from .recdiff.cli import run_diff, run_record, run_splice

        if a.cmd == "splice":
            return run_splice(a)
        return run_record(a) if a.cmd == "record" else run_diff(a)
    if a.cmd == "bounds":
        from .bounds.cli import run as bounds_run

        return bounds_run(a)
    if a.cmd == "certs":
        from .certs.cli import run as certs_run

        return certs_run(a)
    if a.cmd == "range":
        from .rangecheck.cli import run as range_run

        return range_run(a)
    if a.cmd == "roundmodel":
        from .roundmodel.cli import run as roundmodel_run

        return roundmodel_run(a)
    if a.cmd == "compile":
        from .precplan.cli import run as compile_run

        return compile_run(a)

    if a.cmd == "replay":
        from .spikes.cli import run as replay_run

        return replay_run(a)
    if a.cmd == "launch":
        from .parallel.launch import run as launch_run
        return launch_run(a)
    if a.cmd == "parallel":
        from .parallel.cli import run as parallel_run

        return parallel_run(a)


    if a.cmd == "conform":
        from .conform.cli import run as conform_run

        return conform_run(a)
    if a.cmd == "vouch":
        from .vouch import run_cli as vouch_run

        return vouch_run(a)
    if a.cmd == "selftest":
        from .selftest.cli import run as selftest_run

        return selftest_run(a)
    if a.cmd == "witness":
        from .witness.cli import run as witness_run

        return witness_run(a)
    if a.cmd == "sentinel":
        from .sentinel.cli import run as sentinel_run

        return sentinel_run(a)
    if a.cmd == "evidence":
        from .evidence.cli import run as evidence_run

        return evidence_run(a)
    if a.cmd == "orderprobe":
        from .orderprobe import run as orderprobe_run

        return orderprobe_run(a)
    if a.cmd == "fingerprint":
        from .fingerprint.cli import run as fingerprint_run

        return fingerprint_run(a)
    if a.cmd == "serve":
        from .serve.cli import run as serve_run

        return serve_run(a)
    if a.cmd == "prefixcheck":
        from .prefixcheck.cli import run as prefixcheck_run

        return prefixcheck_run(a)
    if a.cmd == "intref":
        from .intref.cli import run as intref_run

        return intref_run(a)
    if a.cmd == "fix":
        from .fix.cli import run as fix_run

        return fix_run(a)
    if a.cmd == "profile":
        from .compiler.profile import run_cli as profile_cli

        return profile_cli(a)
    if a.cmd == "receipt":
        from .prreceipt import run_cli as receipt_cli

        return receipt_cli(a)
    if a.cmd == "cache":
        from . import compile_cache as CC

        doc = CC.info()
        if a.action == "clear":
            doc = {"dir": doc["dir"], "deleted": CC.clear(), "after": CC.info()}
        elif a.action == "trim":
            doc = {"dir": doc["dir"], "deleted": CC.trim(), "after": CC.info()}
        print(json.dumps(doc, indent=2))
        if doc.get("hint"):
            print(f"truestar: {doc['hint']}", file=sys.stderr)
        return EXIT_OK
    if a.cmd == "mcp":
        from .mcp_server import serve

        return serve(a.impl)
    return _check(a)


def _check(a) -> int:
    import time

    t0 = time.perf_counter()
    agent = a.format == "agent"
    # In agent mode stdout carries exactly one JSON document: anything the user's model prints
    # goes to stderr instead.
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()

    def fail(code: str, message: str, **extra) -> int:
        if agent:
            from .agent import dumps, error_to_agent

            print(dumps(error_to_agent(code, message, a.model, **extra)))
        else:
            print(f"error [{code}]: {message}", file=sys.stderr)
        return EXIT_USAGE

    from .backends import BackendUnavailable, available_backends
    from .check import ReferenceFailed, check

    backends = [s for s in a.backends.split(",") if s] if a.backends else None
    if a.sweep:
        return _sweep(a, backends, fail, quiet)
    failure = None
    with quiet:
        try:
            model, inputs, kwargs = _load(a.model)
            t_loaded = time.perf_counter()
            run, extra = check, {}
            if a.backward:
                from .gradcheck import grad_check as run

                extra = {"steps": a.steps, "lr": a.lr}
            report = run(model, inputs, kwargs=kwargs, backends=backends,
                         repro_dir=None if a.no_repro else a.repro_dir,
                         model_name=os.path.splitext(os.path.basename(a.model))[0], train=a.train, **extra)
        except ModelFileError as exc:
            failure = ("TS020", str(exc), {})
        except BackendUnavailable as exc:
            failure = ("TS001", str(exc), {"available": [x.name for x in available_backends()]})
        except ReferenceFailed as exc:
            failure = ("TS005", str(exc), {})
        except RuntimeError as exc:
            failure = ("TS021", str(exc), {})
    if failure is not None:  # printed after the redirect ends, so it lands on stdout
        return fail(failure[0], failure[1], **failure[2])
    _note_check(report)
    if agent:
        from .agent import dumps, report_to_agent

        from .agent import add_timing

        doc = report.to_agent(a.model) if a.backward else report_to_agent(report, a.model)
        print(dumps(add_timing(doc, t0, {"load": t_loaded - t0, "check": time.perf_counter() - t_loaded})))
    else:
        print(report.to_text(top=a.top))
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(report.to_json())
    return EXIT_OK if report.status == "ok" else EXIT_DIVERGENT


def _note_check(report) -> None:
    """The check's verdict for a PR receipt: status, codes and each backend's status and codes."""
    from .prreceipt import note

    backends = [{"name": r.backend.name, "status": r.status, "codes": list(r.codes)}
                for r in getattr(report, "results", None) or [] if hasattr(r, "backend")]
    note({"status": report.status, "codes": sorted(set(getattr(report, "codes", None) or [])),
          "backends": backends})


def _note_export(res) -> None:
    """The export's verdict for a PR receipt: the program hash and each check's pass."""
    from .prreceipt import note

    ev = res.evidence or {}
    note({"program_hash": res.program_hash, "verified": bool(ev.get("verified")),
          "checks": [{"name": c.get("name"), "passed": c.get("passed")} for c in ev.get("checks", [])]})


def _parse_dynamic(items) -> dict:
    """--dynamic x:1=T,2 -> {"x": {1: "T", 2: "x_2"}}; repeatable. The argument may be a dotted path
    into a nested argument (extras.0), and a name may carry a range: T[8..512] or T[8..] (no upper
    bound) -> ("T", 8, 512) or ("T", 8, None)."""
    import re

    out: dict = {}
    for item in items:
        name, sep, axes = item.partition(":")
        if not sep or not name or not axes:
            raise ValueError(f"[TS021] --dynamic {item!r}: write ARG:AXIS[=NAME][,AXIS[=NAME]...], for example x:1=T")
        for part in axes.split(","):
            ax, _, sym = part.partition("=")
            try:
                ax = int(ax)
            except ValueError:
                raise ValueError(f"[TS021] --dynamic {item!r}: axis {ax!r} is not an integer") from None
            val = sym or re.sub(r"\W", "_", f"{name}_{ax}")
            m = re.fullmatch(r"(\w+)\[(\d+)\.\.(\d*)\]", sym)
            if m:
                val = (m.group(1), int(m.group(2)), int(m.group(3)) if m.group(3) else None)
            elif sym and not re.fullmatch(r"\w+", sym):
                raise ValueError(f"[TS021] --dynamic {item!r}: {sym!r} is not a symbol name or NAME[MIN..MAX]")
            out.setdefault(name, {})[ax] = val
    return out

def _sweep(a, backends, fail, quiet) -> int:
    from .backends import BackendUnavailable, available_backends
    from .check import ReferenceFailed
    from .devsim.sweep import parse_sweep, sweep

    if a.backward:
        return fail("TS021", "--sweep checks the forward pass; it cannot be combined with --backward")
    failure = None
    with quiet:
        try:
            name, lo, hi = parse_sweep(a.sweep)
            build = _load_sized(a.model, name)
            if backends is None:
                backends = [b.name for b in available_backends()]
            rep = sweep(build, name, lo, hi, backends,
                        model_name=os.path.splitext(os.path.basename(a.model))[0],
                        repro_dir=None if a.no_repro else a.repro_dir)
        except ValueError as exc:
            failure = ("TS021", str(exc), {})
        except ModelFileError as exc:
            failure = ("TS020", str(exc), {})
        except BackendUnavailable as exc:
            failure = ("TS001", str(exc), {"available": [x.name for x in available_backends()]})
        except ReferenceFailed as exc:
            failure = ("TS005", str(exc), {})
    if failure is not None:
        return fail(failure[0], failure[1], **failure[2])
    doc = rep.as_dict()
    if a.format == "agent":
        from .agent import _envelope, dumps
        from .codes import Issue

        env = _envelope(rep.status, EXIT_OK if rep.status == "ok" else EXIT_DIVERGENT)
        env["command"] = "check --sweep"
        issues = []
        for r in rep.results:
            if r.verdict in ("cliff", "fails_at_lo"):
                where = f"{name}={r.first_bad}" + (f" (OK at {name}={r.last_ok})" if r.last_ok else "")
                blame = f", module {r.module}" if r.module else ""
                blame += f", op {r.op}" if r.op else ""
                issues.append(Issue("TS521" if r.verdict == "cliff" else "TS522",
                                    f"{r.backend} diverges from {where}{blame}", r.backend).as_dict())
        env.update({"model": {"name": rep.model, "file": os.path.abspath(a.model)},
                    "codes": sorted({i["code"] for i in issues}), "issues": issues, "sweep": doc,
                    "next_actions": [{"kind": "run_repro", "backend": r.backend,
                                      "description": f"Reproduce at {name}={r.first_bad}.",
                                      "command": f"python {r.repro_path}"}
                                     for r in rep.results if r.repro_path]})
        print(dumps(env))
    else:
        print(rep.to_text())
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
    return EXIT_OK if rep.status == "ok" else EXIT_DIVERGENT


def _probe(a) -> int:
    import torch

    from .backends import BackendUnavailable, available_backends
    from .devsim.specials import probe_specials

    backends = [s for s in a.backends.split(",") if s] if a.backends else None
    try:
        rep = probe_specials(backends, getattr(torch, a.dtype))
    except BackendUnavailable as exc:
        if a.format == "agent":
            from .agent import dumps, error_to_agent

            print(dumps(error_to_agent("TS001", str(exc), None,
                                       available=[x.name for x in available_backends()])))
        else:
            print(f"error [TS001]: {exc}", file=sys.stderr)
        return EXIT_USAGE
    doc = rep.as_dict()
    if a.format == "agent":
        from .agent import _envelope, dumps

        env = _envelope(rep.status, EXIT_OK if rep.status == "ok" else EXIT_DIVERGENT)
        env["command"] = "probe --specials"
        env.update({"codes": rep.codes(), "probe": doc, "next_actions": []})
        print(dumps(env))
    else:
        print(rep.to_text())
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
    return EXIT_OK if rep.status == "ok" else EXIT_DIVERGENT


def _export(a) -> int:
    from .export import DEFAULT_TOLERANCE, ExportError, export

    try:
        model, inputs, kwargs = _load(a.model)
    except ModelFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        dyn = _parse_dynamic(a.dynamic or [])
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    from .export.native import is_native
    if is_native(model):
        return _export_native(a, model, inputs, kwargs)
    if a.weights or a.size:
        print("error: --weights and --size apply to a native function (@truestar.native); get_model() returned "
              f"a {type(model).__name__}", file=sys.stderr)
        return EXIT_USAGE
    if a.to != "tstar":
        return _export_to(a, model, inputs, kwargs)
    try:
        res = export(model, inputs, a.output, kwargs=kwargs, dynamic_batch=not a.static_batch,
                     max_batch=a.max_batch, dynamic_dims=dyn, second_batch=a.second_batch,
                     tolerance=DEFAULT_TOLERANCE if a.tolerance is None else a.tolerance,
                     decompose=a.decompose, name=os.path.splitext(os.path.basename(a.model))[0])
    except ExportError as exc:
        code = getattr(exc, "code", "TS2180")
        print(f"error: {exc}" if str(exc).startswith(f"[{code}]") else f"error: {code}: {exc}", file=sys.stderr)
        return 1
    _note_export(res)
    print(res.to_text())
    return 0


def _export_native(a, model, inputs, kwargs) -> int:
    """``truestar export`` of a native function: its own IR, no torch.export (docs/EXPORT.md)."""
    from .export import DEFAULT_TOLERANCE, ExportError, export

    if a.to != "tstar":
        print("error: a native function exports to .tstar; --to targets go through torch.export", file=sys.stderr)
        return EXIT_USAGE
    flags = [f for f, on in (("--static-batch", a.static_batch), ("--max-batch", a.max_batch is not None),
                             ("--dynamic", bool(a.dynamic)), ("--second-batch", a.second_batch is not None),
                             ("--decompose", a.decompose)) if on]
    if flags:
        print(f"error: {', '.join(flags)} apply to torch.export; a native function keeps the symbolic dims of its "
              "signature (use --size SYM=N)", file=sys.stderr)
        return EXIT_USAGE
    sizes = {}
    for item in a.size or []:
        sym, _, n = item.partition("=")
        if not sym or not n or not (n.isdigit() or n.lower() == "none"):
            print(f"error: --size {item}: expected SYM=N or SYM=none", file=sys.stderr)
            return EXIT_USAGE
        sizes[sym] = None if n.lower() == "none" else int(n)
    weights = [w for item in a.weights or [] for w in item.split(",") if w]
    inputs = (inputs,) if not isinstance(inputs, (tuple, list)) else tuple(inputs)
    try:
        res = export(model, inputs, a.output, kwargs=kwargs, weights=weights, sizes=sizes,
                     tolerance=DEFAULT_TOLERANCE if a.tolerance is None else a.tolerance,
                     name=os.path.splitext(os.path.basename(a.model))[0])
    except ExportError as exc:
        code = getattr(exc, "code", "TS2180")
        print(f"error: {exc}" if str(exc).startswith(f"[{code}]") else f"error: {code}: {exc}", file=sys.stderr)
        return 1
    _note_export(res)
    print(res.to_text())
    return 0


def _export_to(a, model, inputs, kwargs) -> int:
    from .deps import MissingDependencyError
    from .export import DEFAULT_TOLERANCE
    from .export.deploy import DeployError, export_to

    if kwargs:
        print("error: TS1419: deploy targets take positional tensor inputs; get_kwargs() exports to .tstar only",
              file=sys.stderr)
        return EXIT_USAGE
    dyn = None
    if a.dynamic:
        if a.to not in ("onnx", "c"):
            print("error: TS1419: --dynamic is for .tstar, onnx and c; the other deploy targets have static shapes",
                  file=sys.stderr)
            return EXIT_USAGE
        try:
            dyn = _parse_dynamic(a.dynamic)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
    try:
        res = export_to(model, inputs, a.output, to=a.to, runtime=a.runtime, force=a.force, dynamic_dims=dyn,
                        static_batch=True if a.static_batch else None, samples=a.samples,
                        second_batch=a.second_batch or 7,
                        tolerance=DEFAULT_TOLERANCE if a.tolerance is None else a.tolerance,
                        decompose=a.decompose, name=os.path.splitext(os.path.basename(a.model))[0])
    except MissingDependencyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if a.json_path and exc.report is not None:
            with open(a.json_path, "w", encoding="utf-8") as f:
                json.dump(exc.report.as_dict(), f, indent=2, default=str)
        return EXIT_USAGE if exc.code == "TS1419" else 1
    from .prreceipt import note

    note({"to": a.to, "status": res.status})
    print(res.to_text())
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            json.dump(res.as_dict(), f, indent=2, default=str)
    return 1 if res.status == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
