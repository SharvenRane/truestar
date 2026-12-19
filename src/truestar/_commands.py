"""The `truestar` subcommands by name, with one line each, readable without importing torch.

Building the full argparse parser imports most of Truestar (and torch with it), about two seconds.
`truestar --help`, `--version` and the reference commands (`codes`, `explain`, `switches`,
`bugreport`) answer from this table instead; a mistyped command still goes to the parser, which names
the nearest command. tests/test_cli_fast.py checks that the table holds
exactly the parser's subcommands.
"""

from __future__ import annotations

import textwrap
from typing import Tuple

# Where check, fix and diff write repro scripts by default: a hidden directory of the working
# directory (beside the model or recording for the MCP tools), not a visible truestar_repro/.
REPRO_DIR = ".truestar/repro"

SUMMARY = ("Truestar: a deterministic ML compiler and runtime. Write models as native code, compile, "
           "train, export and run them with the same bits on every run, and check any imported model "
           "or kernel against float64.")

# (group, ((command, one line), ...)); the parser holds the full help of each command
GROUPS: Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...] = (
    ("Build, run and ship", (
        ("export", "export a model to a verified .tstar artifact, or to a deployable file"),
        ("run", "run a .tstar artifact (no model code needed)"),
        ("certify", "run a compiled program several times and certify identical bits"),
        ("compile", "choose a precision per layer within a decision flip budget"),
        ("serve", "an LLM server whose answers do not change with batching or caching"),
        ("launch", "start training ranks and restart them from the last checkpoint"),
        ("manifest", "write a run manifest: versions, GPU, kernel generators, switches"),
        ("profile", "time per compiled step, mapped to IR ops and source lines"),
        ("cache", "the persistent compile cache: info, clear or trim"),
        ("convert-weights", "convert a weights or inputs file to safetensors"),
        ("import", "import a GGUF file or an MLX folder as a native model (one way)"),
    )),
    ("Check models and kernels against float64", (
        ("check", "compare a model across every backend on this machine"),
        ("fix", "find, apply and verify remedies for what check finds"),
        ("range", "predict low precision overflow and underflow before deployment"),
        ("port", "check that a second implementation computes the same model"),
        ("kernel", "check a kernel against a reference over many inputs"),
        ("verify", "judge a foreign kernel against float64 derived bounds"),
        ("invariance", "check that a row's result does not depend on the batch"),
        ("parallel", "check one training step under a parallel layout"),
        ("conform", "check a deployed .onnx, .tflite, .pte or .tstar file in its own runtime"),
        ("evidence", "one self contained HTML evidence report for a .tstar file from conform bundles"),
        ("probe", "special value probe: NaN, inf, subnormals, minus zero and casts"),
        ("selftest", "install time self test against float64 and the bits shipped with this version"),
        ("vouch", "CPU self check of this install in 20 to 40 s, one JSON verdict"),
        ("witness", "one command outsider check: published corpus, one ulp tamper, owed status"),
        ("sentinel", "check the installed CUDA, ROCm, CPU and XLA libraries against float64 bounds"),
        ("roundmodel", "export where a CPU compiled model rounds, for an independent verifier"),
        ("bounds", "the per op rounding model for a verifier: export, certify, slope test"),
        ("certs", "machine checked error certificates of the verifier's bound constants"),
        ("intref", "integer INT8 reference: which rounding convention a device uses"),
        ("orderprobe", "recover the summation order a backend uses"),
        ("prefixcheck", "does a cached prefix run give the full prefill's bits"),
        ("rlpair", "compare RL trainer and sampler logprobs and localize the gap"),
    )),
    ("Find what changed", (
        ("record", "run a model and record every module call to a .tsrec file"),
        ("diff", "compare a recording with another one or with this environment"),
        ("splice", "find the first layer that diverges on its own between two runs"),
        ("firstdiff", "name the first tensor whose bits differ between two dumps"),
        ("bits", "bits unchanged CI gate for a model's outputs"),
        ("bisect", "find the first commit or environment whose output bits change"),
        ("receipt", "verify a PR receipt by rerunning its command, or render it as Markdown"),
        ("migrate-check", "what changes when a model moves between GPU vendors"),
        ("evalcert", "bit exact evaluation certificates and zero spread eval runs"),
        ("agentlog", "exact replay of an agent run: model calls rerun, tool outputs from the log"),
        ("referee", "replay a logged request on a CPU or GPU and name the first divergent op"),
        ("attest", "sign evidence as an in-toto DSSE statement, verify it, or pick challenge steps"),
        ("fingerprint", "bit level hashes of compiled results on this GPU, or compare two"),
        ("replay", "replay a training step from a spike watch run directory"),
    )),
    ("Reference and help", (
        ("codes", "list truestar codes (compact; filters, --full for every field)"),
        ("explain", "what a TS code means and how to fix it"),
        ("switches", "the TRUESTAR_* environment switches set here"),
        ("backends", "list the backends on this machine as JSON"),
        ("bugreport", "write versions, platform, switches and the last error to a file"),
        ("mcp", "run the MCP server on stdin/stdout"),
    )),
)

COMMANDS: Tuple[str, ...] = tuple(name for _, rows in GROUPS for name, _ in rows)

START = ("  truestar check model.py      check a model (get_model(), get_inputs()) against float64",
         "  truestar COMMAND --help      the flags of one command",
         "  truestar explain TS010       what a TS code means and how to fix it",
         "  guide: https://github.com/SharvenRane/truestar/blob/main/docs/FIRST_TEN_MINUTES.md")


def version() -> str:
    """The installed Truestar version, read without importing torch."""
    from . import __version__

    return __version__


def render_help() -> str:
    """The top level help: one line per command, grouped (about 3 KB)."""
    width = max(len(n) for n in COMMANDS) + 2
    out = ["usage: truestar [-h] [-V] COMMAND ...    (truestar COMMAND --help for its options)", "",
           *textwrap.wrap(SUMMARY, 100), "", "start here:", *START, ""]
    for group, rows in GROUPS:
        out.append(f"{group}:")
        out.extend(f"  {name:<{width}}{line}" for name, line in rows)
        out.append("")
    out.append("Every command that reports takes --format text|json (agent is the same as json, auto picks json "
               "when stdout is not a terminal): one JSON document on stdout; exit 0 match, 1 finding, 2 usage. "
               "--json-out PATH also writes the JSON report to a file.")
    out.append("truestar --sandbox COMMAND ... runs a command without network, writing only inside the working "
               "directory, on the CPU, for at most 900 s (--sandbox=SECONDS).")
    out.append("truestar -V, --version prints the version.")
    return "\n".join(out)
