"""Serve receipts: per request, the conditions a request was served under and, for each, whether the output
bits are kept when it changes, cited from docs/BITS_SCOPE.md (serve/receipt_scope.py).

A receipt is plain JSON::

    {"schema": "truestar.serve_receipt/1",
     "digest": sha256 of the canonical JSON of schema, conditions, identity and output,
     "conditions": {"batch": ..., "decode_bucket": ..., ..., "kernel_set": ...},
     "identity": {"model": sha256 of the weights and config, "request": sha256 of the prompt and sampling},
     "output": {"digest": sha256 of the tokens, logprobs and top logprobs, "tokens": n, "finish": ...},
     "scope": {"column": "CPU", "reason": null, "conditions": {name: verdict, row, evidence ...}},
     "timing": {"created": unix time, "seconds": submit to finish, "steps": engine steps}}

``scope`` and ``timing`` are outside the digest: ``scope`` is derived from the conditions and the scope
table, ``timing`` changes from run to run. :func:`diff` compares two receipts of one request and names the
differing conditions that can explain a difference in output bits. Building a receipt reads the output
the engine already produced; it never touches a logit or a token.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import struct
import time
from typing import Any, Dict, List, Mapping, Union

import numpy as np

from ..codes import CodedError
from . import receipt_scope as S

SCHEMA = "truestar.serve_receipt/1"
_DOMAIN = "truestar.serve_receipt/1\x00"
_HASHED = ("schema", "conditions", "identity", "output")


class ReceiptError(CodedError, ValueError):
    """A serve receipt that cannot be built, read or compared (TS2760, TS2761, TS2766).

    Args:
        code: the TS code.
        message: what was refused and why.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


def canonical(obj: Any) -> bytes:
    """The canonical JSON bytes a digest is taken over: sorted keys, no spaces, UTF-8.

    Args:
        obj: a JSON value.

    Returns:
        The bytes.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(receipt: Mapping[str, Any]) -> str:
    """sha256 of the bits relevant part of a receipt (schema, conditions, identity, output).

    Args:
        receipt: a receipt dict.

    Returns:
        64 hex digits; ``timing``, ``scope`` and ``digest`` itself are not in it.
    """
    h = hashlib.sha256(_DOMAIN.encode("utf-8"))
    h.update(canonical({k: receipt.get(k) for k in _HASHED}))
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ engine facts


@functools.lru_cache(maxsize=1)
def _kernel_set() -> Dict[str, str]:
    from .. import __version__
    from ..kernelset import bit_settings, effective_id, kernelset_id

    kid = kernelset_id()
    return {"id": kid, "effective_id": effective_id(kid, bit_settings()), "truestar_version": __version__}


def model_digest(model) -> str:
    """sha256 of a serving model's config and every weight's name, dtype, shape and bytes.

    Args:
        model: a :class:`~truestar.serve.model.TinyLM` (or any module with ``c`` and ``state_dict``).

    Returns:
        64 hex digits.
    """
    import dataclasses

    import torch

    h = hashlib.sha256(b"truestar.serve_model/1\x00")
    c = getattr(model, "c", None)
    if c is not None and dataclasses.is_dataclass(c):
        h.update(canonical({k: repr(v) for k, v in sorted(dataclasses.asdict(c).items())}))
    for name, t in sorted(model.state_dict().items()):
        t = t.detach().to("cpu").contiguous()
        h.update(canonical([name, str(t.dtype), list(t.shape)]))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _device_facts(runner) -> Dict[str, Any]:
    """GPU model and vendor of the runner's device (None on the CPU)."""
    import torch

    if getattr(runner, "device", "cpu") != "cuda":
        return {"gpu_model": None, "vendor": None}
    i = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(i)
    vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
    return {"gpu_model": {"name": torch.cuda.get_device_name(i), "capability": f"sm_{major}{minor}"},
            "vendor": vendor}


def engine_facts(engine) -> Dict[str, Any]:
    """The conditions an engine fixes for every request it serves, computed once per engine.

    Args:
        engine: a :class:`~truestar.serve.engine.Engine`.

    Returns:
        ``{"executor", "dtype", "deterministic", "gpu_model", "vendor", "tp_size", "kernel_set", "model",
        "buckets", "chunk", "prefix_cache"}``.
    """
    got = getattr(engine, "_receipt_facts", None)
    if got is not None:
        return got
    runner = engine.runner
    executor = getattr(runner, "executor", "unknown")
    dtype = str(getattr(runner, "dtype", "unknown")).replace("torch.", "")
    b = engine.buckets
    facts = {"executor": executor, "dtype": dtype,
             # deterministic mode is a compile option: None for the interpreter and eager executors
             "deterministic": bool(getattr(runner, "deterministic", False)) if executor in ("cpu", "cuda") else None,
             "tp_size": 1, "kernel_set": _kernel_set(),
             "model": model_digest(engine.model) if getattr(engine, "model", None) is not None else None,
             "buckets": None if b is None else {"sizes": [int(x) for x in b.sizes], "pad": b.pad,
                                                "layout": b.layout},
             "chunk": engine.chunk, "prefix_cache": bool(engine.blocks.prefix_cache)}
    facts.update(_device_facts(runner))
    engine._receipt_facts = facts
    return facts


# ----------------------------------------------------------------------------------------------- build


def _f64(x: float) -> str:
    return float(x).hex()


def request_digest(r) -> str:
    """sha256 of what a request asks for: prompt ids, limits, sampling and stops (not its id; not the seed
    of a greedy request, which no step reads).

    Args:
        r: a :class:`~truestar.serve.engine.Request`.

    Returns:
        64 hex digits.
    """
    # a greedy request never reads its seed (the server draws one when none is given), so it is left out
    greedy = r.temperature <= 0.0
    body = {"prompt": [int(t) for t in r.prompt], "max_tokens": int(r.max_tokens),
            "temperature": _f64(r.temperature), "top_p": _f64(r.top_p), "seed": None if greedy else int(r.seed),
            "stop_ids": [int(t) for t in r.stop_ids], "stop_bytes": [bytes(b).hex() for b in r.stop_bytes],
            "top_logprobs": int(r.top_logprobs), "logprobs": bool(r.logprobs)}
    return hashlib.sha256(b"truestar.serve_request/1\x00" + canonical(body)).hexdigest()


def output_digest(seq) -> str:
    """sha256 of a finished request's output bits: token ids, logprobs (float64 bytes), top logprobs and
    the finish reason.

    Args:
        seq: a finished :class:`~truestar.serve.engine.Seq`.

    Returns:
        64 hex digits.
    """
    h = hashlib.sha256(b"truestar.serve_output/1\x00")
    h.update(np.asarray(seq.out, dtype=np.int64).tobytes())
    h.update(b"\x00lp")
    h.update(np.asarray(seq.logprobs, dtype=np.float64).tobytes())
    for row in seq.top:
        h.update(b"\x00top" + struct.pack("<q", len(row)))
        h.update(np.asarray([k for k, _ in row], dtype=np.int64).tobytes())
        h.update(np.asarray([v for _, v in row], dtype=np.float64).tobytes())
    h.update(b"\x00finish" + str(seq.finish).encode("utf-8"))
    return h.hexdigest()


def conditions(engine, seq) -> Dict[str, Any]:
    """The conditions of one served request, in :data:`~truestar.serve.receipt_scope.CONDITIONS` order.

    Args:
        engine: the engine that served it.
        seq: the request's sequence.

    Returns:
        A dict of JSON values: ``batch`` (live rows of its steps, least and most), ``decode_bucket`` (the
        declared sizes, pad and layout, or powers of two, and the padded row counts of its steps),
        ``table_width``, ``prefix_cache`` (on, and cached prompt tokens), ``chunked_prefill`` (the chunk
        and the steps its prompt took), ``tp_size``, ``executor``, ``gpu_model``, ``vendor``, ``dtype``,
        ``deterministic`` and ``kernel_set``.
    """
    f = engine_facts(engine)
    return {
        "batch": {"rows_min": int(seq.rows_lo), "rows_max": int(seq.rows_hi)},
        "decode_bucket": {"declared": f["buckets"], "padded_rows": sorted(int(n) for n in seq.padded)},
        "table_width": sorted(int(w) for w in seq.widths),
        "prefix_cache": {"enabled": f["prefix_cache"], "cached_tokens": int(seq.cached)},
        "chunked_prefill": {"chunk": f["chunk"], "prefill_steps": int(seq.prefill_steps)},
        "tp_size": f["tp_size"], "executor": f["executor"], "gpu_model": f["gpu_model"], "vendor": f["vendor"],
        "dtype": f["dtype"], "deterministic": f["deterministic"], "kernel_set": f["kernel_set"],
    }


def scope_of(cond: Mapping[str, Any]) -> Dict[str, Any]:
    """The scope verdict of every condition, for the column the conditions fall in.

    Args:
        cond: a receipt's ``conditions``.

    Returns:
        ``{"column", "reason", "conditions": {name: verdict dict}}`` (receipt_scope.verdict).
    """
    col, why = S.column_of(cond.get("executor"), cond.get("vendor"), bool(cond.get("deterministic")))
    return {"column": col, "reason": why,
            "conditions": {c: _slim(S.verdict(c, col, why)) for c in S.CONDITIONS}}


def _slim(v: Dict) -> Dict:
    """A verdict without the cell quote, for the receipt itself (the quote stays in receipt_scope)."""
    return {k: v[k] for k in ("verdict", "row", "column", "evidence", "note")}


def build(engine, seq) -> Dict[str, Any]:
    """The receipt of a finished request.

    Args:
        engine: the engine that served it.
        seq: the finished sequence.

    Returns:
        The receipt dict (see the module docstring); ``receipt["digest"] == digest(receipt)``.

    Raises:
        TS2766: the request has not finished, or failed.
    """
    if seq.finish is None or seq.finish == "error":
        raise ReceiptError("TS2766", f"request {seq.req.rid or '?'} has "
                                     f"{'failed' if seq.finish == 'error' else 'not finished'}: no final output")
    cond = conditions(engine, seq)
    rec: Dict[str, Any] = {
        "schema": SCHEMA,
        "conditions": cond,
        "identity": {"model": engine_facts(engine)["model"], "request": request_digest(seq.req)},
        "output": {"digest": output_digest(seq), "tokens": len(seq.out), "finish": seq.finish},
    }
    rec["digest"] = digest(rec)
    rec["scope"] = scope_of(cond)
    end = seq.t_end or time.monotonic()
    rec["timing"] = {"created": time.time(), "seconds": max(0.0, end - seq.t_submit) if seq.t_submit else None,
                     "steps": int(seq.steps_in)}
    return rec


# ------------------------------------------------------------------------------------------- read, diff


def load(src: Union[str, os.PathLike, Mapping[str, Any]]) -> Dict[str, Any]:
    """Read a receipt from a file or a dict and check its digest.

    Accepts a receipt, or an HTTP response body of `truestar serve` (the receipt is ``truestar.receipt``).

    Args:
        src: a path to a JSON file, or the decoded JSON.

    Returns:
        The receipt dict.

    Raises:
        TS2760: not JSON, no receipt inside, another schema, or a missing field.
        TS2761: the digest is not the hash of the content (edited).
    """
    obj = src
    if not isinstance(src, Mapping):
        try:
            with open(src, encoding="utf-8") as f:
                obj = json.load(f)
        except (OSError, ValueError, TypeError) as exc:
            raise ReceiptError("TS2760", f"{src}: cannot read a JSON receipt: {exc}") from None
    if not isinstance(obj, Mapping):
        raise ReceiptError("TS2760", "a serve receipt is a JSON object")
    if "schema" not in obj:
        inner = obj.get("truestar", {}).get("receipt") if isinstance(obj.get("truestar"), Mapping) else None
        obj = inner if inner is not None else obj.get("receipt", obj)
    if not isinstance(obj, Mapping) or obj.get("schema") != SCHEMA:
        got = obj.get("schema") if isinstance(obj, Mapping) else None
        raise ReceiptError("TS2760", f"not a serve receipt: schema {got!r}, this Truestar reads {SCHEMA!r}")
    missing = [k for k in ("digest",) + _HASHED if k not in obj]
    if missing:
        raise ReceiptError("TS2760", f"the receipt has no {', '.join(missing)}")
    cond = obj["conditions"]
    if not isinstance(cond, Mapping) or sorted(cond) != sorted(S.CONDITIONS):
        raise ReceiptError("TS2760", f"the receipt's conditions are not {', '.join(S.CONDITIONS)}")
    if digest(obj) != obj["digest"]:
        raise ReceiptError("TS2761", f"the receipt digest {str(obj['digest'])[:16]} is not the sha256 of its "
                                     f"content {digest(obj)[:16]}: it was edited")
    return dict(obj)


def diff(a: Union[str, os.PathLike, Mapping[str, Any]], b: Union[str, os.PathLike, Mapping[str, Any]]) -> Dict:
    """Compare two receipts of one request: are the output bits equal, which conditions differ, and which of
    those can explain a difference per docs/BITS_SCOPE.md.

    Args:
        a: a receipt, an HTTP response body holding one, or a path to either.
        b: the same for the other side.

    Returns:
        ``{"code", "same_bits", "comparable", "column", "column_reason", "differences", "explained_by",
        "message"}``. ``differences`` lists ``{"condition", "a", "b", "verdict", "row", "column", "evidence",
        "quote", "note"}`` for each condition whose value differs; ``explained_by`` names those whose
        verdict is not ``KEPT``. ``code``: TS2762 the outputs are equal; TS2764 they differ and a condition
        outside the measured scope explains it; TS2763 they differ though every differing condition is
        ``KEPT`` (or none differs); TS2765 the receipts are of different weights or requests.

    Raises:
        TS2760: a side is not a readable receipt.
        TS2761: a side was edited.

    Example:
        from truestar.serve import Engine, StepRunner, TinyLM, config
        from truestar.serve.receipt import diff

        model = TinyLM(config("tiny"))
        runner = StepRunner(model, "reference")
        a = Engine(model, runner=runner).generate("Hi", max_tokens=2).receipt()
        b = Engine(model, runner=runner, chunk=1).generate("Hi", max_tokens=2).receipt()
        d = diff(a, b)
        assert d["same_bits"] and d["code"] == "TS2762"
        assert "chunked_prefill" in [x["condition"] for x in d["differences"]]
    """
    ra, rb = load(a), load(b)
    ca, cb = ra["conditions"], rb["conditions"]
    sa, sb = scope_of(ca), scope_of(cb)
    if sa["column"] == sb["column"]:
        col, why = sa["column"], sa["reason"]
    else:
        col, why = None, f"the receipts fall in different columns of {S.SCOPE_DOC}: {sa['column']} and {sb['column']}"
    differences: List[Dict] = []
    for c in S.CONDITIONS:
        if canonical(ca[c]) != canonical(cb[c]):
            v = S.verdict(c, col, why)
            differences.append({"condition": c, "a": ca[c], "b": cb[c], **v})
    same_bits = ra["output"].get("digest") == rb["output"].get("digest")
    comparable = canonical(ra["identity"]) == canonical(rb["identity"])
    explained = [d["condition"] for d in differences if d["verdict"] != S.KEPT]
    if not comparable:
        what = [k for k in ("model", "request") if ra["identity"].get(k) != rb["identity"].get(k)]
        code, msg = "TS2765", f"the receipts are of different {' and '.join(what) or 'identity'}: not comparable"
    elif same_bits:
        code, msg = "TS2762", (f"the output bits are equal; {len(differences)} conditions differ"
                               + (f" ({', '.join(d['condition'] for d in differences)})" if differences else ""))
    elif explained:
        code, msg = "TS2764", ("the output bits differ; outside the measured scope: "
                               + ", ".join(f"{d['condition']} ({d['verdict']})" for d in differences
                                           if d["verdict"] != S.KEPT))
    else:
        kept = ", ".join(f"{d['condition']} ({d['row']})" for d in differences) or "no condition differs"
        code, msg = "TS2763", f"the output bits differ, yet every differing condition keeps them: {kept}"
    return {"code": code, "same_bits": same_bits, "comparable": comparable, "column": col, "column_reason": why,
            "a": ra["digest"], "b": rb["digest"], "differences": differences, "explained_by": explained,
            "message": msg}
