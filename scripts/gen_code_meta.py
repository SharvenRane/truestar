"""Add the agent error contract metadata (category, retryable) of new TS codes to src/truestar/code_meta.py.

    PYTHONPATH=src python scripts/gen_code_meta.py           # add rows for codes the table lacks
    PYTHONPATH=src python scripts/gen_code_meta.py --check   # exit 1 when a code has no row

A row, once written, is never rewritten: a code keeps its category for good, like its meaning. The rules
below only propose the row of a new code from its slug and severity; read the proposal and edit the row by
hand when the rule picked the wrong category. tests/test_error_contract.py fails on a code without a row.
"""

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from truestar.codes import CODES  # noqa: E402

TABLE = os.path.join(ROOT, "src", "truestar", "code_meta.py")

# (category, slug pattern); the first match wins, after the severity rule for info codes
RULES = (
    ("internal", r"internal_invariant|verifier_fault"),
    ("integrity", r"seal|signature|attest_|certificate_(mismatch|invalid|modified)|corrupt|_modified|journal_changed"
                  r"|hash_mismatch|digest_mismatch|record_invalid|golden_invalid|bundle_invalid|bundle_unreadable"),
    ("resource", r"out_of_memory|memory_budget|capacity_exceeded|over_limit|size_limit|too_large|timeout|stuck"
                 r"|config_resources|smem|_lds_|reduction_too_long|record_too_large"),
    ("environment", r"unavailable|optional_dependency|not_installed|needs_newer_gpu|needs_cuda|device_unknown"
                    r"|driver|not_local|old_torch|torch_version|tokenizer_missing|provider_missing|no_probe_record"
                    r"|probe_record_missing|target_unknown|executor_unknown|triton_without_torch"),
    ("placement", r"fallback|fell_back|on_cpu|silent_cpu|npu_partial|static_partition|off_target|residency"
                  r"|on_accelerator|runtime_only"),
    ("input", r"usage|bad_|_invalid|misuse|unknown|model_file|not_a_layer|layer_child_missing|arguments_mismatch"
              r"|struct_fields|structure_mismatch|grads_params|batch_arguments|inputs_mismatch|unequal|uneven"
              r"|empty_selection|path_unsafe|no_target|nothing_to_wrap|dims_missing|unreadable|ambiguous_name"
              r"|bad_request|undefined"),
    ("unsupported", r"unsupported|refused|unimplemented|no_lowering|cannot_run|not_native|unmodelled|cannot_honour"
                    r"|not_applicable|unregistrable|needs_module|needs_deterministic|unsplittable|not_trainer_decode"
                    r"|not_recorded|in_graph_capture|_in_graph|image_tokens"),
    ("execution", r"failed|_fault|_error\b|_error$|replay_failed|aborted|rank_failed"),
)

# the same call may succeed when repeated unchanged (a peer, a lock, a timeout, a cache write)
RETRYABLE = r"rank_timeout|rendezvous_failed|peer_aborted|schedule_stuck|cache_write_failed|cache_entry_unreadable" \
            r"|worker_failed|rank_failed|context_failed"


def propose(code):
    sev, slug, _ = CODES[code]
    retry = bool(re.search(RETRYABLE, slug))
    if sev == "info":
        return "report", retry
    for cat, pat in RULES:
        if re.search(pat, slug):
            return cat, retry
    return "numerics", retry


def _load():
    try:
        from truestar.code_meta import META
    except ImportError:
        return {}
    return dict(META)


def render(meta):
    order = sorted(meta, key=lambda c: int(c[2:]))
    head = ('"""Agent error contract metadata of every TS code: its category and whether a retry can help '
            '(docs/ERROR_CONTRACT.md).\n\n'
            'Written by scripts/gen_code_meta.py, which adds rows for new codes and never rewrites a row: a code '
            'keeps its\ncategory for good. Edit a new row by hand when the proposed category is wrong.\n"""\n\n'
            "from typing import Dict, Tuple\n\n"
            "CATEGORIES = (\"numerics\", \"input\", \"unsupported\", \"environment\", \"placement\", \"resource\", "
            "\"execution\",\n              \"integrity\", \"internal\", \"report\")\n\n"
            "# code: (category, retryable)\nMETA: Dict[str, Tuple[str, bool]] = {\n")
    rows = [f'    "{c}": ("{meta[c][0]}", {meta[c][1]}),' for c in order]
    return head + "\n".join(rows) + "\n}\n"


def missing():
    meta = _load()
    return sorted(set(CODES) - set(meta), key=lambda c: int(c[2:]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    new = missing()
    if a.check:
        for c in new:
            print(f"{c} has no row in src/truestar/code_meta.py: run scripts/gen_code_meta.py")
        return 1 if new else 0
    meta = _load()
    for c in new:
        meta[c] = propose(c)
        print(f"{c} {CODES[c][1]}: {meta[c][0]}, retryable {meta[c][1]}")
    with open(TABLE, "w", encoding="utf-8", newline="\n") as f:
        f.write(render(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
