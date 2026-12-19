"""The scope behind a serve receipt: for each serving condition, what docs/BITS_SCOPE.md says happens to the
output bits when that condition changes, cell by cell, with the test or result file the cell links.

Nothing here is measured or decided anew. Every entry of :data:`SCOPE` copies one cell of the scope table
of docs/BITS_SCOPE.md: the row, the column, a quote of the cell's text and the files the cell links.
tests/test_serve_receipt.py fails when a quote is no longer in its cell, a linked file is missing, the
verdict does not match the quote's words, or the table gains a row this module neither maps nor lists in
:data:`ROWS_NOT_USED`. A condition no row names (tensor parallel size, the executor, the dtype,
deterministic mode) is ``NOT_MEASURED``: a receipt never claims more than a measured row.

Verdicts: ``KEPT`` (the cell says identical), ``CHANGED`` (the cell says the bits differ),
``NOT_MEASURED``, ``DOES_NOT_APPLY`` and ``NO_PROMISE``, the cell's own words.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

KEPT, CHANGED, NOT_MEASURED, DOES_NOT_APPLY, NO_PROMISE = (
    "KEPT", "CHANGED", "NOT_MEASURED", "DOES_NOT_APPLY", "NO_PROMISE")
VERDICTS = (KEPT, CHANGED, NOT_MEASURED, DOES_NOT_APPLY, NO_PROMISE)

#: The words of a cell that carry each verdict; a quote holds its verdict's words and no other verdict's.
WORDS: Dict[str, str] = {KEPT: "identical", CHANGED: "differ", NOT_MEASURED: "not measured",
                         DOES_NOT_APPLY: "does not apply", NO_PROMISE: "no promise"}

#: The columns of the scope table, by the header text docs/BITS_SCOPE.md gives them.
CPU, NVIDIA, CROSS_VENDOR = "CPU", "NVIDIA", "cross vendor"
COLUMNS = (CPU, NVIDIA, CROSS_VENDOR)

SCOPE_DOC = "docs/BITS_SCOPE.md"

ROW_BATCH = "batch size (a row alone against the same row in a batch)"
ROW_SERVING = ("padding and serving state (pad rows of a decode bucket, prefix cache, chunked prefill, "
               "batch table width)")
ROW_GPU_F32 = "GPU model, NVIDIA, float32"
ROW_VENDOR = "vendor pair"
ROW_RELEASE = "Truestar release to release"

#: The conditions a receipt records, in the order it lists them.
CONDITIONS: Tuple[str, ...] = ("batch", "decode_bucket", "table_width", "prefix_cache", "chunked_prefill",
                               "tp_size", "executor", "gpu_model", "vendor", "dtype", "deterministic",
                               "kernel_set")


def _cell(verdict: str, quote: str, evidence: Tuple[str, ...] = (), note: Optional[str] = None) -> Dict:
    return {"verdict": verdict, "quote": quote, "evidence": evidence, "note": note}


_SERVING = {
    CPU: _cell(KEPT, "identical: [test_serve_buckets.py](../tests/test_serve_buckets.py) "
                     "(`test_live_row_logits_keep_their_bits_across_buckets_pads_and_layouts`), "
                     "[test_serve.py](../tests/test_serve.py) (`test_guarantee_and_float64_on_cpu`, 12 scenarios)",
               ("tests/test_serve_buckets.py", "tests/test_serve.py")),
    NVIDIA: _cell(KEPT, "identical: [test_serve_buckets.py](../tests/test_serve_buckets.py) "
                        "(`test_cuda_one_graph_per_bucket_and_the_unbucketed_bits`), "
                        "[test_serve_paged.py](../tests/test_serve_paged.py) "
                        "(`test_a_row_has_the_same_bits_in_any_batch_table_width_and_pool`)",
                  ("tests/test_serve_buckets.py", "tests/test_serve_paged.py")),
    CROSS_VENDOR: _cell(NOT_MEASURED, "not measured"),
}

#: condition -> (row of docs/BITS_SCOPE.md, {column: cell}); a condition absent here has no row.
SCOPE: Dict[str, Tuple[str, Dict[str, Dict]]] = {
    "batch": (ROW_BATCH, {
        CPU: _cell(KEPT, "identical: [test_cpu_exact_product.py](../tests/test_cpu_exact_product.py) "
                         "(the same test, row counts 1 to 17 against 64)", ("tests/test_cpu_exact_product.py",)),
        NVIDIA: _cell(KEPT, "identical with `deterministic=True`: [test_batch_invariance.py]"
                            "(../tests/test_batch_invariance.py) (`test_a_compiled_program_is_batch_invariant`, "
                            "float32 and bfloat16)", ("tests/test_batch_invariance.py",)),
        CROSS_VENDOR: _cell(NOT_MEASURED, "not measured"),
    }),
    "decode_bucket": (ROW_SERVING, _SERVING),
    "table_width": (ROW_SERVING, _SERVING),
    "prefix_cache": (ROW_SERVING, _SERVING),
    "chunked_prefill": (ROW_SERVING, _SERVING),
    "gpu_model": (ROW_GPU_F32, {
        CPU: _cell(DOES_NOT_APPLY, "does not apply"),
        NVIDIA: _cell(CHANGED, "float32 attention measured to differ between sm_75 and sm_120 "
                               "([CROSS_CHIP.md](CROSS_CHIP.md))", ("docs/CROSS_CHIP.md",),
                      "the serving step holds attention; the 12 of 12 identical rows on an RTX 5070 Ti (sm_120) "
                      "and a Tesla T4 (sm_75) are on the 0.2 code"),
        CROSS_VENDOR: _cell(DOES_NOT_APPLY, "does not apply"),
    }),
    "vendor": (ROW_VENDOR, {
        CPU: _cell(DOES_NOT_APPLY, "does not apply"),
        NVIDIA: _cell(DOES_NOT_APPLY, "does not apply",
                      note="outside the opt in cross vendor mode the table makes no vendor claim; the server "
                           "does not run that mode"),
        CROSS_VENDOR: _cell(KEPT, "identical on an RTX 5060 Laptop (sm_120) and a Radeon 780M (gfx1103), the one "
                                  "pair measured: 19 of 19 kernel cases, [xvendor_rtx5060.json]"
                                  "(cross_chip/xvendor_rtx5060.json), [xvendor_radeon780m.json]"
                                  "(cross_chip/xvendor_radeon780m.json)",
                            ("docs/cross_chip/xvendor_rtx5060.json", "docs/cross_chip/xvendor_radeon780m.json")),
    }),
    "kernel_set": (ROW_RELEASE, {
        CPU: _cell(NO_PROMISE, "no promise. Measured: 0.3.0 against 0.3.1, 1 of 8 release corpus cases equal",
                   ("docs/release_bits/RECORDED.json",)),
        NVIDIA: _cell(NO_PROMISE, "no promise. GPU rows can move between releases"),
        CROSS_VENDOR: _cell(NO_PROMISE, "no promise"),
    }),
}

#: Conditions a receipt records that no row of docs/BITS_SCOPE.md names, with why.
NO_ROW: Dict[str, str] = {
    "tp_size": "no row of docs/BITS_SCOPE.md measures tensor parallel size; the server runs one device",
    "executor": "no row of docs/BITS_SCOPE.md compares the executors (CPU, CUDA, float64 reference, eager)",
    "dtype": "no row of docs/BITS_SCOPE.md compares serving dtypes",
    "deterministic": "every column of docs/BITS_SCOPE.md is for deterministic=True; no row compares the modes",
}

#: Rows of the scope table no receipt condition uses, with why (the drift test needs every row placed).
ROWS_NOT_USED: Dict[str, str] = {
    "run to run, same process": "the same request twice under the same conditions; not a condition that changes",
    "a new process, empty or warm compile cache": "not a condition a receipt records",
    "thread count": "not a condition a receipt records",
    "GPU count (data parallel ranks)": "data parallel training ranks; the server runs one device",
    "GPU model, NVIDIA, float16, bfloat16, TF32": "the server computes in float32",
    "operating system": "measured on the release corpus, not on the serving step",
    "Python and torch version": "measured on the release corpus, not on the serving step",
    "Triton version": "not a condition a receipt records",
    "driver or CUDA version on the same GPU": "not a condition a receipt records",
}


def column_of(executor: str, vendor: Optional[str], deterministic: bool) -> Tuple[Optional[str], Optional[str]]:
    """The column of docs/BITS_SCOPE.md a served request falls in, or None and why.

    Args:
        executor: the step runner's executor ("cpu", "cuda", "reference", "eager", "eager-cuda").
        vendor: "nvidia", "amd" or None (no GPU).
        deterministic: whether the step was compiled with deterministic kernels.

    Returns:
        ``(column, None)`` for a column, or ``(None, reason)``.

    Example:
        from truestar.serve.receipt_scope import column_of

        assert column_of("cpu", None, True) == ("CPU", None)
        assert column_of("cuda", "nvidia", True) == ("NVIDIA", None)
        assert column_of("cuda", "amd", True)[0] is None
    """
    if executor not in ("cpu", "cuda"):
        return None, f"the {executor} executor is not a compiled Truestar program: no column of {SCOPE_DOC}"
    if not deterministic:
        return None, f"deterministic=False: every column of {SCOPE_DOC} is for deterministic=True"
    if executor == "cpu":
        return CPU, None
    if vendor == "nvidia":
        return NVIDIA, None
    return None, (f"a {vendor or 'unknown'} GPU outside the cross vendor mode: no column of {SCOPE_DOC}")


def verdict(condition: str, column: Optional[str], reason: Optional[str] = None) -> Dict:
    """What docs/BITS_SCOPE.md says happens to the output bits when ``condition`` changes, in ``column``.

    Args:
        condition: one of :data:`CONDITIONS`.
        column: one of :data:`COLUMNS`, or None when the request falls in no column.
        reason: why there is no column (kept in the result), when ``column`` is None.

    Returns:
        ``{"verdict", "row", "column", "evidence", "quote", "note"}``: ``row`` and ``quote`` are None, and
        the verdict ``NOT_MEASURED``, when no row or no column applies; ``evidence`` lists the linked files,
        relative to the repository root.

    Raises:
        TS2760: ``condition`` is not a receipt condition.

    Example:
        from truestar.serve.receipt_scope import verdict

        v = verdict("decode_bucket", "CPU")
        assert v["verdict"] == "KEPT" and "tests/test_serve_buckets.py" in v["evidence"]
        assert verdict("tp_size", "CPU")["verdict"] == "NOT_MEASURED"
        assert verdict("gpu_model", "CPU")["verdict"] == "DOES_NOT_APPLY"
    """
    if condition not in CONDITIONS:
        raise KeyError(f"[TS2760] {condition!r} is not a serve receipt condition ({', '.join(CONDITIONS)})")
    if condition in NO_ROW:
        return {"verdict": NOT_MEASURED, "row": None, "column": column, "evidence": [], "quote": None,
                "note": NO_ROW[condition]}
    row, cells = SCOPE[condition]
    if column is None:
        return {"verdict": NOT_MEASURED, "row": row, "column": None, "evidence": [], "quote": None, "note": reason}
    c = cells[column]
    return {"verdict": c["verdict"], "row": row, "column": column, "evidence": list(c["evidence"]),
            "quote": c["quote"], "note": c["note"]}
