"""The published corpus: portable cases with their inputs, float64 references and recorded bits.

``corpus.json`` (next to this module, shipped in the wheel) is a plain JSON file another engine can
run without Truestar. Each case holds:

* ``id``, ``op`` (a name of ``truestar.witness.programs``, documented there), ``rules`` (ids of
  docs/SEMANTICS.md), ``tier`` (``exact``: the recorded bits are the contract on every machine;
  ``bounded``: only the bound is), ``bound`` (the largest allowed |out - ref| / max(1, |ref|) over
  elements whose output is not the reference rounded to the output dtype);
* ``inputs``: tensors as ``{"dtype", "shape", "hex"}``, ``hex`` the little endian bytes;
* ``reference``: the float64 reference outputs (integer outputs keep their dtype);
* ``expected``: per ``device:precision`` key the recorded outputs of Truestar's compiled executor
  and the SHA256 over them (``sha256`` of ``truestar.selftest.run``).

The file's ``digest`` is the SHA256 of the canonical JSON of its ``cases``; ``load_corpus`` refuses a
file whose digest does not match (TS2526). ``generate`` rebuilds the cases on this machine
(``scripts/gen_witness_corpus.py``). Inputs come from integers only (``truestar.selftest.cases``),
so they have the same bits on every machine and every torch version.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..selftest.cases import _ints, spread, values
from .programs import DT_NAMES

SCHEMA = "truestar.witness.corpus/1"
CORPUS_PATH = Path(__file__).resolve().parent / "corpus.json"
KEY = "cpu:float32"
_DT = {v: k for k, v in DT_NAMES.items()}
_BITS_VIEW = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16,
              torch.bfloat16: torch.int16}


# ----------------------------------------------------------------------------- tensors as JSON

def encode(t: torch.Tensor) -> Dict[str, Any]:
    """``t`` as ``{"dtype", "shape", "hex"}`` with its raw little endian bytes."""
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bool:
        raw = t.to(torch.uint8).numpy().tobytes()
    elif t.dtype == torch.bfloat16:
        raw = t.view(torch.int16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    return {"dtype": DT_NAMES[t.dtype], "shape": list(t.shape), "hex": raw.hex()}


def decode(d: Dict[str, Any]) -> torch.Tensor:
    """The tensor ``encode`` wrote (bit for bit, NaN payloads and signed zeros kept)."""
    dt = _DT[d["dtype"]]
    raw = bytearray(bytes.fromhex(d["hex"]))
    if dt == torch.bool:
        return torch.frombuffer(raw, dtype=torch.uint8).to(torch.bool).reshape(d["shape"]).clone()
    if dt == torch.bfloat16:
        return torch.frombuffer(raw, dtype=torch.int16).view(torch.bfloat16).reshape(d["shape"]).clone()
    if not raw:
        return torch.empty(d["shape"], dtype=dt)
    return torch.frombuffer(raw, dtype=dt).reshape(d["shape"]).clone()


def sha256(tensors: Sequence[torch.Tensor]) -> str:
    """The selftest hash: SHA256 over each tensor's dtype, shape and raw bytes, in order."""
    from ..selftest.run import sha256 as st_sha
    return st_sha(tensors)


def canon(obj: Any) -> bytes:
    """Canonical JSON bytes of ``obj`` (sorted keys, no spaces, ASCII)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def digest(cases: List[Dict[str, Any]]) -> str:
    """The SHA256 of the canonical JSON of the corpus cases."""
    return hashlib.sha256(canon(cases)).hexdigest()


def load_corpus(path: Optional[Path] = None) -> Dict[str, Any]:
    """The corpus file (default: the one shipped in the package), checked against its digest.

    Raises ValueError with TS2526 when the file is not a corpus or its cases do not match its digest.

    Args:
        path: the corpus file, or None for the shipped one.
    """
    p = Path(path) if path else CORPUS_PATH
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"[TS2526] cannot read the corpus {p}: {e}") from None
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"[TS2526] {p} is not a witness corpus (schema {doc.get('schema')!r}, want {SCHEMA})")
    got = digest(doc.get("cases", []))
    if got != doc.get("digest"):
        raise ValueError(f"[TS2526] the corpus {p} does not match its digest (cases {got[:16]}..., "
                         f"file says {str(doc.get('digest'))[:16]}...): edited after it was written")
    return doc


# ----------------------------------------------------------------------------- inputs from integers

def f32_from_bits(us: Sequence[int]) -> torch.Tensor:
    """A float32 tensor whose elements have the bit patterns ``us`` (NaN payloads kept)."""
    return torch.tensor([u & 0xFFFFFFFF for u in us], dtype=torch.int64).to(torch.int32).view(torch.float32)


# signed zeros, infinities, canonical and payload NaNs, smallest and largest subnormal, smallest
# normal, largest finite, +-1, +-0.5, 2, 3, 1e-30, 1e30, 1 + 2**-23
SPECIAL_BITS = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FC00123, 0x00000001,
                0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000,
                0x40000000, 0x40400000, 0x0DA24260, 0x7149F2CA, 0x3F800001, 0xFF7FFFFF]


def _specials() -> torch.Tensor:
    return f32_from_bits(SPECIAL_BITS)


def _grid() -> Tuple[torch.Tensor, torch.Tensor]:
    """Every ordered pair of the special values, then 256 pairs of values from integers."""
    s = _specials()
    n = s.numel()
    x = s.repeat_interleave(n)
    y = s.repeat(n)
    rx, ry = values((256,), 21, scale_bits=10, span=1 << 20), values((256,), 22, scale_bits=14, span=1 << 18)
    return torch.cat([x, rx]).reshape(8, -1), torch.cat([y, ry]).reshape(8, -1)


def _unary() -> torch.Tensor:
    """The special values, then 492 values in [-90, 90] built from integers."""
    r = values((492,), 23, scale_bits=16, span=90 << 16)
    return torch.cat([_specials(), r]).reshape(8, 64)


def _ties_rows() -> torch.Tensor:
    """Rows of small integers full of ties, with -0, +0, NaN and infinities planted."""
    ks = _ints(6 * 40, 31, -3, 4)
    x = torch.tensor(ks, dtype=torch.float32).reshape(6, 40)
    x[1, 3], x[1, 9] = -0.0, 0.0
    x[2, 5], x[2, 30] = math.nan, math.nan
    x[3, 0], x[3, 39] = math.inf, -math.inf
    x[4, :] = 2.0
    return x


def _amax_rows() -> torch.Tensor:
    x = values((6, 32), 33)
    x[0, :] = 0.0
    x[0, 7] = -0.0
    x[1, :] = -0.0
    x[2, 11] = math.nan
    x[3, 4] = math.inf
    x[4, :] = -math.inf
    return x


def _cast_rows() -> torch.Tensor:
    base = values((4, 64), 34, scale_bits=8, span=1 << 20)
    edge = torch.tensor([65504.0, 65520.0, 65519.996, -65520.0, 1 + 2 ** -11, 1 + 3 * 2 ** -11, 2.5, -2.5,
                         1 + 2 ** -8, 1 + 3 * 2 ** -8, 0.5, -0.5, -0.0, 2.0 ** -25, 3 * 2.0 ** -26,
                         2.0 ** 31, -2.0 ** 31, 3.4e38, math.inf, -math.inf, math.nan, 1.5, -1.5, 2 ** -24],
                        dtype=torch.float32)
    base[0, :edge.numel()] = edge
    return base


def _softmax_rows() -> torch.Tensor:
    x = values((8, 64), 35, scale_bits=10)
    x[7, :] = values((64,), 36, scale_bits=4, span=1 << 10)     # a wide row, values up to 64
    return x


def _norm_inputs():
    return values((6, 48), 37), values((48,), 38), values((48,), 39)


def _positive() -> torch.Tensor:
    s = _specials()
    return torch.cat([s, values((492,), 40, scale_bits=4, span=1 << 24).abs()]).reshape(8, 64)


# (id, op, tier, rules, bound, inputs)
_ULP_REL = 2.0 ** -23
CASES_SPEC = [
    ("add/specials_grid", "add", "exact", ("SEM-PYOP-1", "SEM-ELEM-5", "SEM-ELEM-11", "SEM-ELEM-12"), _ULP_REL, _grid),
    ("sub/specials_grid", "sub", "exact", ("SEM-PYOP-1", "SEM-ELEM-5", "SEM-ELEM-11", "SEM-ELEM-12"), _ULP_REL, _grid),
    ("mul/specials_grid", "mul", "exact", ("SEM-PYOP-1", "SEM-ELEM-5", "SEM-ELEM-11", "SEM-ELEM-12"), _ULP_REL, _grid),
    ("div/specials_grid", "div", "exact", ("SEM-PYOP-1", "SEM-PYOP-6", "SEM-ELEM-5", "SEM-ELEM-12"), _ULP_REL, _grid),
    ("maximum/specials_grid", "maximum", "exact", ("SEM-MAXIMUM-2",), 0.0, _grid),
    ("sqrt/specials_and_values", "sqrt", "exact", ("SEM-SQRT-1", "SEM-ELEM-5"), _ULP_REL, lambda: (_positive(),)),
    ("exp/specials_and_values", "exp", "exact", ("SEM-ELEM-9", "SEM-EXP-1"), _ULP_REL, lambda: (_unary(),)),
    ("tanh/specials_and_values", "tanh", "exact", ("SEM-ELEM-9", "SEM-TANH-1"), _ULP_REL, lambda: (_unary(),)),
    ("relu/specials_and_values", "relu", "exact", ("SEM-RELU-2",), 0.0, lambda: (_unary(),)),
    ("sum_last/exponent_spread", "sum_last", "exact", ("SEM-SUM-3", "SEM-SUM-4"), 2e-7,
     lambda: (spread(4 * 1024, 41).reshape(4, 1024),)),
    ("amax_last/zeros_nan_inf", "amax_last", "exact", ("SEM-AMAX-2", "SEM-AMAX-3", "SEM-AMAX-4"), 0.0,
     lambda: (_amax_rows(),)),
    ("matmul/k96", "matmul", "exact", ("SEM-MATMUL-4", "SEM-MATMUL-5"), 1e-5,
     lambda: (values((16, 96), 42), values((96, 24), 43))),
    ("softmax_last/rows", "softmax_last", "exact", ("SEM-SOFTMAX-3", "SEM-ELEM-9"), 1e-6, lambda: (_softmax_rows(),)),
    ("layer_norm_last/d48", "layer_norm_last", "exact", ("SEM-LAYER_NORM-3",), 1e-5, _norm_inputs),
    ("argmax_last/ties_nan", "argmax_last", "exact", ("SEM-ARGMAX-2", "SEM-ARGMAX-3"), 0.0, lambda: (_ties_rows(),)),
    ("sort_last/ties_nan", "sort_last", "exact", ("SEM-SORT-2", "SEM-SORT-3"), 0.0, lambda: (_ties_rows(),)),
    ("sort_last_desc/ties_nan", "sort_last_desc", "exact", ("SEM-SORT-2", "SEM-SORT-3"), 0.0, lambda: (_ties_rows(),)),
    ("cast_f16/halfway_overflow", "cast_f16", "exact", ("SEM-CAST-5",), 0.0, lambda: (_cast_rows(),)),
    ("cast_bf16/halfway_overflow", "cast_bf16", "exact", ("SEM-CAST-5",), 0.0, lambda: (_cast_rows(),)),
    ("cast_i32/truncation_range", "cast_i32", "exact", ("SEM-CAST-2", "SEM-CAST-3"), 0.0, lambda: (_cast_rows(),)),
]


# ----------------------------------------------------------------------------- errors against the reference

def rel_err(got: torch.Tensor, ref: torch.Tensor, rounded: Optional[torch.Tensor] = None) -> float:
    """max |got - ref| / max(1, |ref|) over the elements whose bits are not ``rounded``'s.

    ``rounded`` is the float64 reference rounded into the output's precision (for a cast into
    float16 or bfloat16, that precision). An element equal in bits to it (an infinity from overflow
    included), or NaN where the reference is NaN, counts as 0. Integer outputs must equal the
    reference: else the error is infinite.
    """
    if not got.dtype.is_floating_point:
        return 0.0 if torch.equal(got.cpu().to(torch.int64), ref.cpu().to(torch.int64)) else math.inf
    g = got.detach().cpu()
    r = ref.detach().cpu().double()
    rr = r.to(g.dtype) if rounded is None else rounded
    same = (g.view(_BITS_VIEW[g.dtype]) == rr.view(_BITS_VIEW[g.dtype])) if g.dtype in _BITS_VIEW else (g == rr)
    same = same | (torch.isnan(g) & torch.isnan(r)) | ((g == 0) & (rr == 0))
    if bool(same.all()):
        return 0.0
    gd = g.double()[~same]
    rd = r[~same]
    if not bool(torch.isfinite(gd).all()) or not bool(torch.isfinite(rd).all()):
        return math.inf
    return float(((gd - rd).abs() / rd.abs().clamp(min=1.0)).max())


def rounded_reference(op: str, ref: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The float64 reference rounded the way the op's result is rounded (casts round twice)."""
    if op == "cast_f16":
        return ref.to(torch.float16).to(out.dtype)
    if op == "cast_bf16":
        return ref.to(torch.bfloat16).to(out.dtype)
    return ref.to(out.dtype)


def outputs_error(op: str, outs: Sequence[torch.Tensor], refs: Sequence[torch.Tensor]) -> float:
    """The largest ``rel_err`` over an op's outputs against its float64 references."""
    return max((rel_err(o, r, rounded_reference(op, r, o) if o.dtype.is_floating_point else None)
                for o, r in zip(outs, refs)), default=0.0)


# ----------------------------------------------------------------------------- generation

def _as_list(x) -> List[torch.Tensor]:
    return list(x) if isinstance(x, (tuple, list)) else [x]


def generate(device: str = "cpu", dtype: str = "float32") -> Dict[str, Any]:
    """Run every case on this machine and return the corpus document (inputs, references, bits).

    Raises RuntimeError when a case is beyond its bound, unverified, or gives other bits on a
    second call: such a case is never recorded.

    Args:
        device: the compiled executor device ("cpu").
        dtype: the compiled executor precision ("float32").
    """
    import truestar
    from ..compiler import CompiledExecutor
    from ..ir import reference
    from .programs import build

    ex = CompiledExecutor(device, dtype)
    key = f"{device}:{dtype}"
    cases = []
    for cid, op, tier, rules, bound, make in CASES_SPEC:
        inputs = tuple(make())
        fn = build(op, inputs, ex)
        outs = _as_list(fn(*inputs))
        again = _as_list(fn(*inputs))
        if sha256(outs) != sha256(again):
            raise RuntimeError(f"[TS2521] {cid}: two calls gave other bits")
        if not getattr(ex.last, "verified", False):
            raise RuntimeError(f"[TS2522] {cid}: the first call was not verified against float64")
        refs = [r.detach().cpu() for r in _as_list(reference.run(fn.program, *inputs))]
        err = outputs_error(op, outs, refs)
        if err > bound:
            raise RuntimeError(f"[TS2522] {cid}: {err:.3g} from the float64 reference, bound {bound:.3g}")
        cases.append({"id": cid, "op": op, "tier": tier, "rules": list(rules), "bound": bound,
                      "inputs": [encode(x) for x in inputs], "reference": [encode(r) for r in refs],
                      "expected": {key: {"sha256": sha256(outs), "outputs": [encode(o) for o in outs]}},
                      "measured_err": err})
    from .run import recording_environment
    return {"schema": SCHEMA, "truestar": truestar.__version__, "recorded_on": {key: recording_environment()},
            "cases": cases, "digest": digest(cases)}
