"""Shared helpers for the operator semantics conformance corpus (docs/SEMANTICS.md).

Every test in tests/conformance/ carries ``@pytest.mark.semantics("SEM-...")`` naming the rules of
docs/SEMANTICS.md it checks; tests/conformance/test_coverage.py fails when a rule has no test or a
test names a rule the document does not have.

Running an op:
    run(fn, *inputs, executor="ref")   the float64 reference interpreter (the default executor)
    run(fn, *inputs, executor="cpu")   the compiled CPU executor (numba kernels), float32
    run(fn, *inputs, executor="cpu16") / "cpubf16": the compiled CPU executor in float16 / bfloat16
``fn`` is a plain Python function of tensors calling ``truestar.ops``; its parameters are annotated
from the inputs (shape and dtype), so it compiles as a native function. Non tensor arguments are
passed positionally and
become static (compile time) parameters.

Goldens: ``golden(case_id, *tensors)`` compares the SHA256 of each output's dtype, shape and raw
bytes with tests/conformance/golden/<module>.json. ``TRUESTAR_CONFORMANCE_WRITE=1`` (set by
scripts/gen_conformance.py) records instead of comparing. Any change of a golden is a change of
the semantics and needs a rule change in docs/SEMANTICS.md in the same commit.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import struct
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Sequence

import torch

import truestar
from truestar import Tensor

HERE = Path(__file__).resolve().parent
GOLDEN_DIR = HERE / "golden"
WRITE = os.environ.get("TRUESTAR_CONFORMANCE_WRITE") == "1"
_LOCK = threading.Lock()

_DT_NAME = {torch.float64: "f64", torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16",
            torch.int64: "i64", torch.int32: "i32", torch.int16: "i16", torch.int8: "i8",
            torch.uint8: "u8", torch.bool: "bool"}


@functools.lru_cache(maxsize=None)
def executor(name: str):
    """The executor named ``name``: "ref" (float64 reference), "cpu", "cpu16", "cpubf16", "cuda"
    (the compiled CUDA executor, float32)."""
    if name == "ref":
        return None
    from truestar.compiler import CompiledExecutor
    if name == "cuda":
        return CompiledExecutor("cuda", "float32")
    dtype = {"cpu": "float32", "cpu16": "float16", "cpubf16": "bfloat16"}[name]
    return CompiledExecutor("cpu", dtype)


def _to_cpu(out):
    if isinstance(out, torch.Tensor):
        return out.cpu()
    if isinstance(out, (tuple, list)):
        return type(out)(_to_cpu(o) for o in out)
    return out


def native(fn: Callable, *inputs: torch.Tensor, executor: str = "ref"):
    """``fn`` as a native function whose parameters are typed from ``inputs`` (shape and dtype).

    Non tensor arguments (a dim, an eps) stay unannotated, so the front end treats them as static
    (compile time) parameters; pass them in the same position at call time.
    """
    params = list(inspect.signature(fn).parameters)
    if len(params) != len(inputs):
        raise TypeError(f"{fn.__name__}: {len(params)} parameters, {len(inputs)} inputs")
    fn.__annotations__ = {p: Tensor[tuple(x.shape) + (_DT_NAME[x.dtype],)]
                          for p, x in zip(params, inputs) if isinstance(x, torch.Tensor)}
    ex = globals()["executor"](executor)
    return truestar.native(fn) if ex is None else truestar.native(executor=ex)(fn)


def run(fn: Callable, *inputs: torch.Tensor, executor: str = "ref"):
    """Run ``fn`` on ``inputs`` through ``executor``; returns what the native function returns. The
    "cuda" executor gets its tensor inputs on the GPU and returns its tensors on the CPU."""
    if executor == "cuda":
        dev = [x.cuda() if isinstance(x, torch.Tensor) else x for x in inputs]
        return _to_cpu(native(fn, *dev, executor=executor)(*dev))
    return native(fn, *inputs, executor=executor)(*inputs)


def bits(t: torch.Tensor) -> bytes:
    """dtype name, shape and raw little endian bytes of ``t`` (contiguous, on the CPU)."""
    t = t.detach().cpu().contiguous()
    head = f"{_DT_NAME[t.dtype]}{list(t.shape)}".encode()
    if t.dtype == torch.bool:
        raw = t.to(torch.uint8).numpy().tobytes()
    elif t.dtype == torch.bfloat16:
        raw = t.view(torch.int16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    return head + b"|" + raw


def sha256(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(bits(t))
    return h.hexdigest()


def _golden_file(module: str) -> Path:
    return GOLDEN_DIR / f"{module}.json"


def golden(case_id: str, *tensors: torch.Tensor, module: str = None) -> str:
    """Compare (or with TRUESTAR_CONFORMANCE_WRITE=1 record) the SHA256 of ``tensors``."""
    if module is None:
        module = Path(inspect.stack()[1].filename).stem
    digest = sha256(*tensors)
    path = _golden_file(module)
    if WRITE:
        # a file lock: pytest-xdist workers are separate processes writing the same file
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, open(str(path) + ".lock", "w") as lk:
            try:
                import fcntl
                fcntl.flock(lk, fcntl.LOCK_EX)
            except ImportError:      # Windows: record with -n 0
                pass
            data = json.loads(path.read_text()) if path.exists() else {}
            data[case_id] = digest
            path.write_text(json.dumps(dict(sorted(data.items())), indent=1) + "\n")
        return digest
    data = json.loads(path.read_text()) if path.exists() else {}
    want = data.get(case_id)
    assert want is not None, (f"no golden for {case_id} in {path.name}; run "
                              "python scripts/gen_conformance.py to record it")
    assert digest == want, f"{case_id}: bits changed (sha256 {digest} != golden {want})"
    return digest


# ----------------------------------------------------------------------------- special values

def f32_bits(u: int) -> float:
    """The float32 whose bit pattern is ``u``."""
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def tensor_from_bits(us: Sequence[int], dtype=torch.float32) -> torch.Tensor:
    """A tensor whose elements have the given bit patterns (keeps NaN payloads)."""
    if dtype == torch.float32:
        return torch.tensor(list(us), dtype=torch.int64).to(torch.int32).view(torch.float32)
    if dtype in (torch.float16, torch.bfloat16):
        return torch.tensor(list(us), dtype=torch.int32).to(torch.int16).view(dtype)
    if dtype == torch.float64:
        return torch.tensor(list(us), dtype=torch.int64).view(torch.float64)
    raise TypeError(dtype)


def as_bits(t: torch.Tensor) -> list:
    """The bit patterns of a float tensor's elements, as Python ints."""
    t = t.detach().cpu().contiguous()
    view = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16,
            torch.bfloat16: torch.int16}[t.dtype]
    mask = (1 << (8 * t.element_size())) - 1
    return [int(v) & mask for v in t.view(view).flatten().tolist()]


SPECIALS_F32 = {
    "+0": 0.0, "-0": -0.0, "+inf": float("inf"), "-inf": float("-inf"), "nan": float("nan"),
    "min_sub": f32_bits(0x00000001), "max_sub": f32_bits(0x007FFFFF), "min_norm": f32_bits(0x00800000),
    "max": f32_bits(0x7F7FFFFF), "one": 1.0, "-one": -1.0,
}


def specials(dtype=torch.float32) -> torch.Tensor:
    """A 1 dim tensor of the special values above (signed zeros, infinities, NaN, subnormals)."""
    return torch.tensor(list(SPECIALS_F32.values()), dtype=torch.float32).to(dtype)


def seeded(*shape, seed: int = 0, dtype=torch.float32, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g, dtype=torch.float64) * scale).to(dtype)


def raises_code(code: str):
    """A context manager: the block raises an exception whose text or ``code`` names ``code``."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        try:
            yield
        except Exception as e:  # noqa: BLE001
            text = f"{type(e).__name__} {getattr(e, 'code', '')} {e}"
            assert code in text, f"expected {code}, got {type(e).__name__}: {e}"
        else:
            raise AssertionError(f"expected an error naming {code}, nothing was raised")
    return cm()
