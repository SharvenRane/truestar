"""safetensors weights, read and written without the safetensors package, checked against the model.

Format (https://github.com/huggingface/safetensors): 8 bytes little endian u64 header length N,
N bytes of UTF 8 JSON (an object, may be padded with spaces), then the data buffer. Each JSON entry
maps a tensor name to ``{"dtype", "shape", "data_offsets": [begin, end]}``, offsets relative to the
buffer, little endian, row major, densely packed. ``__metadata__`` is an optional str to str map.

Reading (``load_file``) validates the whole header first and reports every problem at once:
duplicate names (Python's ``json`` would keep the last one silently), unknown dtypes, a byte length
that does not match the shape, overlapping ranges, holes, a buffer longer or shorter than the
tensors, a header over 100 MB. Tensors are views of a copy on write memory map (no read until
touched, no write ever reaches the file); a tensor whose offset is not aligned to its dtype is
copied, and ``LoadReport.copied`` names it.

``load_weights(path, into=...)`` checks the file against what it is loaded into before anything is
assigned, and lists every missing, unexpected, mistyped and misshapen tensor at once:

* a native function (``@truestar.native``): its tensor parameters; symbolic dims must bind
  consistently across all weights; parameters not in the file are the data inputs;
* an IR program: its params (the importer names them like the module's ``state_dict``);
* a ``torch.nn.Module``: its ``state_dict``. No silent dtype cast (``cast=True`` allows it).

Shape checks cannot see two tensors of one shape swapped, or a square weight stored transposed.
``save_weights(path, weights, check=model)`` therefore records the model's outputs on inputs that
are regenerated exactly from a formula (no random generator, so every machine gets the same bits),
and ``load_weights`` reruns them and refuses weights that do not reproduce the outputs.
"""

from __future__ import annotations

import json
import math
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from .._sympy import sympy, is_a  # noqa: F401 (imported on first use)
import torch

from ..codes import CodedError

MAX_HEADER = 100 * 1024 * 1024
CHECK_KEY = "truestar.check"
CHECK_VALUES = 4096   # output values stored per output, at most (evenly strided over the output)

DTYPES: Dict[str, torch.dtype] = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U64": torch.uint64, "U32": torch.uint32, "U16": torch.uint16, "U8": torch.uint8, "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2, "C64": torch.complex64,
}
NAMES = {v: k for k, v in DTYPES.items()}


class SafetensorsError(CodedError, ValueError):
    """A file or a load that is wrong. ``problems`` lists every one found; ``code`` is stable (a slug);
    ``ts_code`` is the TS code, TS2177.

    Args:
        code: the stable slug of the problem (for example "safetensors_mismatch"), a str.
        summary: one line saying what is wrong, a str.
        problems: every problem found, one str each, default empty; the message shows the first 50.
        suggestion: how to fix it, a str, default empty; added to the message as a "fix:" line.
    Example:
        import os
        import tempfile

        from truestar import interop

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.safetensors")
            with open(path, "wb") as f:
                f.write(b"not a safetensors file")
            try:
                interop.read_header(path)
            except interop.SafetensorsError as e:
                print(e.code)
            else:
                raise AssertionError("a broken file must be refused")
    """

    ts_code = "TS2177"

    def __init__(self, code: str, summary: str, problems: Sequence[str] = (), suggestion: str = ""):
        self.code = code
        self.summary = summary
        self.problems = list(problems)
        self.suggestion = suggestion
        lines = [summary] + [f"  {p}" for p in self.problems[:50]]
        if len(self.problems) > 50:
            lines.append(f"  ... and {len(self.problems) - 50} more")
        if suggestion:
            lines.append(f"  fix: {suggestion}")
        super().__init__("\n".join(lines))

    def to_dict(self):
        """The error as a JSON ready dict.

        Returns:
            dict with "code" (the slug), "ts_code" (TS2177), "summary", "problems" (every problem found)
            and "suggestion".
        """
        return {"code": self.code, "ts_code": self.ts_code, "summary": self.summary, "problems": self.problems,
                "suggestion": self.suggestion}


# --------------------------------------------------------------------------- header


@dataclass(frozen=True)
class Entry:
    """One tensor of a safetensors header, as validated by ``read_header``.

    Args:
        name: the tensor's name.
        dtype: its torch dtype.
        shape: its shape.
        begin: the start of its bytes, an offset into the data buffer.
        end: the end of its bytes (exclusive), an offset into the data buffer.
    """

    name: str
    dtype: torch.dtype
    shape: Tuple[int, ...]
    begin: int
    end: int


def _no_duplicates(pairs):
    out, dup = {}, []
    for k, v in pairs:
        if k in out:
            dup.append(k)
        out[k] = v
    if dup:
        out["\0duplicates"] = dup
    return out


def read_header(path: str) -> Tuple[Dict[str, Entry], Dict[str, str], int, int]:
    """Validate the header. Returns (entries, metadata, data start offset, data length).

    Args:
        path: path of a .safetensors file, a str.
    Returns:
        the tuple (entries, metadata, data start offset, data length): the tensor entries by name, the __metadata__ dict of str, the byte offset where the data buffer starts and its length in bytes.
    Raises:
        SafetensorsError: code "safetensors_truncated", "safetensors_bad_header" or "safetensors_invalid" (listing every problem found).
    Example:
        import os
        import tempfile

        import torch
        from truestar import interop

        with tempfile.TemporaryDirectory() as d:
            path = interop.save_file({"w": torch.zeros(2, 3, dtype=torch.float16)}, os.path.join(d, "h.safetensors"),
                                     metadata={"format": "pt"})
            entries, metadata, start, length = interop.read_header(path)
        assert list(entries) == ["w"] and metadata == {"format": "pt"} and length == 2 * 3 * 2
        print(entries["w"])
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise SafetensorsError("safetensors_truncated", f"{path} is {size} bytes, shorter than the 8 byte header length")
        (n,) = struct.unpack("<Q", head)
        if n > MAX_HEADER:
            raise SafetensorsError("safetensors_bad_header", f"{path}: header length {n} is over the 100 MB limit "
                                   "(not a safetensors file, or a damaged one)")
        if 8 + n > size:
            raise SafetensorsError("safetensors_truncated", f"{path}: header length {n} runs past the end of the "
                                   f"{size} byte file")
        raw = f.read(n)
    if not raw.startswith(b"{"):
        raise SafetensorsError("safetensors_bad_header", f"{path}: the header does not start with '{{'")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SafetensorsError("safetensors_bad_header", f"{path}: the header is not UTF 8 JSON: {e}") from None
    if not isinstance(obj, dict):
        raise SafetensorsError("safetensors_bad_header", f"{path}: the header is not a JSON object")
    problems: List[str] = []
    for d in obj.pop("\0duplicates", []):
        problems.append(f"{d}: the name appears more than once in the header")
    meta = obj.pop("__metadata__", None) or {}
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        problems.append("__metadata__ must map strings to strings")
        meta = {}
    data_len = size - 8 - n
    entries: Dict[str, Entry] = {}
    for name, e in obj.items():
        if not isinstance(e, dict) or set(e) - {"dtype", "shape", "data_offsets"} or len(e) != 3:
            problems.append(f"{name}: entry must have exactly dtype, shape and data_offsets, got {e!r}"[:200])
            continue
        dt = DTYPES.get(e["dtype"])
        if dt is None:
            problems.append(f"{name}: unknown dtype {e['dtype']!r} (known: {sorted(DTYPES)})")
            continue
        shape, off = e["shape"], e["data_offsets"]
        if not (isinstance(shape, list) and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)):
            problems.append(f"{name}: shape must be a list of non negative ints, got {shape!r}")
            continue
        if not (isinstance(off, list) and len(off) == 2 and all(isinstance(x, int) and not isinstance(x, bool)
                                                                and x >= 0 for x in off) and off[0] <= off[1]):
            problems.append(f"{name}: data_offsets must be [begin, end] with 0 <= begin <= end, got {off!r}")
            continue
        want = math.prod(shape) * torch.empty((), dtype=dt).element_size()
        if off[1] - off[0] != want:
            problems.append(f"{name}: {e['dtype']}{shape} needs {want} bytes but data_offsets {off} hold "
                            f"{off[1] - off[0]}")
            continue
        entries[name] = Entry(name, dt, tuple(shape), off[0], off[1])
    pos = 0
    for en in sorted(entries.values(), key=lambda x: (x.begin, x.end)):
        if en.begin < pos:
            problems.append(f"{en.name}: bytes [{en.begin}, {en.end}) overlap the tensor before it (ends at {pos})")
        elif en.begin > pos:
            problems.append(f"{en.name}: a hole of {en.begin - pos} bytes before it (at {pos})")
        pos = max(pos, en.end)
    if pos != data_len:
        problems.append(f"the tensors cover {pos} bytes but the data buffer is {data_len} bytes"
                        + (" (truncated file)" if pos > data_len else " (trailing bytes)"))
    if problems:
        raise SafetensorsError("safetensors_invalid", f"{path} is not a valid safetensors file "
                               f"({len(problems)} problem(s), nothing was loaded):", problems)
    return entries, meta, 8 + n, data_len


# --------------------------------------------------------------------------- load and save


@dataclass
class LoadReport:
    """What a safetensors load did: ``path``, tensor count and bytes, whether it memory mapped, which unaligned
    tensors were ``copied``, the time taken and the file's ``metadata``.

    Args:
        path: the file that was loaded, a str.
        tensors: number of tensors read, an int, default 0.
        bytes: bytes read, an int, default 0.
        mmap: the file was memory mapped, a bool, default True.
        copied: names of the unaligned tensors that had to be copied, a list of str, default empty.
        seconds: load time in seconds, a float, default 0.0.
        metadata: the file's __metadata__ as a dict of str, default empty.
    """

    path: str
    tensors: int = 0
    bytes: int = 0
    mmap: bool = True
    copied: List[str] = field(default_factory=list)   # unaligned tensors that had to be copied
    seconds: float = 0.0
    metadata: Dict[str, str] = field(default_factory=dict)


def load_file(path: str, *, device="cpu", mmap: bool = True, report: Optional[LoadReport] = None
              ) -> Dict[str, torch.Tensor]:
    """Every tensor in the file, after the header is validated. With ``mmap`` (default) CPU tensors are
    views of a copy on write memory map; other devices get a copy there.

    Args:
        path: path of a .safetensors file, a str.
        device: where the tensors go, default "cpu".
        mmap: memory map the file (default True); other devices get a copy.
        report: a LoadReport to fill in, default None (a private one).
    Returns:
        a dict from tensor name to tensor.
    Raises:
        SafetensorsError: code "safetensors_truncated", "safetensors_bad_header" or "safetensors_invalid" when the file is wrong; nothing is loaded.
    Example:
        import os
        import tempfile

        import torch
        from truestar import interop

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.safetensors")
            interop.save_file({"x": torch.arange(4, dtype=torch.float64)}, path)
            t = interop.load_file(path, mmap=False)["x"]
            with open(path, "r+b") as f:
                f.truncate(os.path.getsize(path) - 8)         # cut the last tensor short
            try:
                interop.load_file(path)
            except interop.SafetensorsError as e:
                print("refused:", e.code)
        assert torch.equal(t, torch.arange(4, dtype=torch.float64))
    """
    t0 = time.perf_counter()
    entries, meta, start, data_len = read_header(path)
    rep = report if report is not None else LoadReport(path)
    rep.mmap = mmap
    rep.metadata = meta
    if data_len == 0:
        buf = torch.empty(0, dtype=torch.uint8)
    elif mmap:
        buf = torch.from_numpy(np.memmap(path, dtype=np.uint8, mode="c", offset=start, shape=(data_len,)))
    else:
        with open(path, "rb") as f:
            f.seek(start)
            buf = torch.frombuffer(bytearray(f.read(data_len)), dtype=torch.uint8)
    dev = torch.device(device)
    out: Dict[str, torch.Tensor] = {}
    for name, e in entries.items():
        size = torch.empty((), dtype=e.dtype).element_size()
        if e.end == e.begin:
            t = torch.empty(e.shape, dtype=e.dtype)
        else:
            raw = buf[e.begin:e.end]
            if e.begin % size:
                raw = raw.clone()
                rep.copied.append(name)
            t = raw.view(e.dtype).reshape(e.shape)
        out[name] = t if dev.type == "cpu" else t.to(dev)
        rep.tensors += 1
        rep.bytes += e.end - e.begin
    rep.seconds = time.perf_counter() - t0
    return out


def save_file(tensors: Mapping[str, torch.Tensor], path: str, metadata: Optional[Mapping[str, str]] = None) -> str:
    """Write a safetensors file atomically (temporary file, then rename). Tensors are ordered by
    dtype size, largest first, then name, so every tensor is aligned to its dtype.

    Args:
        tensors: a mapping from name (a str other than "__metadata__") to a strided torch tensor of a dtype safetensors names.
        path: the file to write, a str.
        metadata: a mapping from str to str stored under __metadata__, default None.
    Returns:
        path.
    Raises:
        SafetensorsError: code "safetensors_cannot_save" listing every bad name, tensor, dtype, layout or metadata entry.
    Example:
        import os
        import tempfile

        import torch
        from truestar import interop

        with tempfile.TemporaryDirectory() as d:
            path = interop.save_file({"w": torch.ones(2, 3), "step": torch.tensor(7)}, os.path.join(d, "a.safetensors"),
                                     metadata={"note": "demo"})
            back = interop.load_file(path, mmap=False)
        assert torch.equal(back["w"], torch.ones(2, 3)) and back["step"].item() == 7
        print(sorted(back))
    """
    problems = []
    for k, t in tensors.items():
        if not isinstance(k, str) or k == "__metadata__":
            problems.append(f"{k!r}: names must be strings other than __metadata__")
        elif not isinstance(t, torch.Tensor):
            problems.append(f"{k}: not a tensor ({type(t).__name__})")
        elif t.dtype not in NAMES:
            problems.append(f"{k}: dtype {t.dtype} has no safetensors name")
        elif t.layout != torch.strided:
            problems.append(f"{k}: layout {t.layout} cannot be saved")
    meta = dict(metadata or {})
    if not all(isinstance(a, str) and isinstance(b, str) for a, b in meta.items()):
        problems.append("metadata must map strings to strings")
    if problems:
        raise SafetensorsError("safetensors_cannot_save", f"cannot write {path}:", problems)
    order = sorted(tensors, key=lambda k: (-tensors[k].element_size(), k))
    header: Dict[str, Any] = {}
    if meta:
        header["__metadata__"] = dict(sorted(meta.items()))
    pos = 0
    for k in order:
        t = tensors[k]
        nb = t.numel() * t.element_size()
        header[k] = {"dtype": NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [pos, pos + nb]}
        pos += nb
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    tmp = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in order:
            t = tensors[k].detach()
            if t.numel():
                f.write(t.to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().data)
        f.flush()
        os.fsync(f.fileno())   # on disk before the rename, so a crash leaves the old file or the new one
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- async and sharded saves

SHARD_PATTERN = "{prefix}-{i:05d}-of-{n:05d}.safetensors"


def _snapshot(tensors: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Copies on the CPU, taken now: a later in place update of the originals cannot change the file."""
    out = {}
    for k, t in tensors.items():
        out[k] = t.detach().to("cpu", copy=True) if isinstance(t, torch.Tensor) else t
    return out


class SaveHandle:
    """A save running on the writer thread. ``result()`` waits and returns what the save returned (a
    path, or a list of paths for a sharded save) or raises the error the writer hit.

    Args:
        future: the ``concurrent.futures.Future`` of the writer thread's job.
        what: the path or folder being written, shown in ``repr``.
    """

    def __init__(self, future, what: str):
        self._future, self.what = future, what

    def done(self) -> bool:
        """True once the save has finished, with a result or an error."""
        return self._future.done()

    def result(self, timeout: Optional[float] = None):
        """Wait for the save and return what it returned.

        Args:
            timeout: seconds to wait; default None waits for ever.
        Returns:
            The path written, or the list of paths of a sharded save.
        Raises:
            The error the writer hit; ``concurrent.futures.TimeoutError`` when ``timeout`` passes first.
        """
        return self._future.result(timeout)

    def exception(self, timeout: Optional[float] = None) -> Optional[BaseException]:
        """Wait for the save and return the error it hit, or None when it succeeded.

        Args:
            timeout: seconds to wait; default None waits for ever.
        Returns:
            The exception or None.
        """
        return self._future.exception(timeout)

    def __repr__(self) -> str:
        return f"<SaveHandle {self.what} {'done' if self.done() else 'running'}>"


_WRITER = None
_PENDING: List[SaveHandle] = []


def _submit(fn, what: str) -> SaveHandle:
    """Run ``fn`` on the one writer thread: saves finish in the order they were submitted, so the last
    save to a path is the file that stays."""
    import concurrent.futures as cf

    global _WRITER
    if _WRITER is None:
        _WRITER = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="truestar-save")
    h = SaveHandle(_WRITER.submit(fn), what)
    _PENDING[:] = [p for p in _PENDING if not p.done() or p.exception() is not None] + [h]
    return h


def flush_saves() -> int:
    """Wait for every save still running and return how many finished. Raises the first error any
    save hit, even one whose handle was dropped or already read with ``result()``; the other
    errors are kept for the next call."""
    pending, _PENDING[:] = list(_PENDING), []
    first = None
    for h in pending:
        err = h.exception()
        if err is not None and first is None:
            first = err
        elif err is not None:
            _PENDING.append(h)
    if first is not None:
        raise first
    return len(pending)


def save_file_async(tensors: Mapping[str, torch.Tensor], path: str,
                    metadata: Optional[Mapping[str, str]] = None, *, prepare=None) -> SaveHandle:
    """``save_file`` on a writer thread, so training does not wait for the disk.

    The tensors are copied before this returns, so the caller may update them at once; the file is
    byte for byte what ``save_file`` writes. Saves finish in the order they were started.

    Args:
        tensors: name to tensor.
        path: the file to write.
        metadata: string to string metadata.
        prepare: optional function ``snapshot -> metadata dict`` run on the writer thread, for
            metadata that needs the data (a checksum).
    Returns:
        a ``SaveHandle``: ``result()`` waits and returns the path or raises the writer's error.
    Raises:
        SafetensorsError: at the call, for a bad name, dtype, layout or metadata (nothing is written).
    Example:
        import os
        import tempfile

        import torch
        from truestar.interop import flush_saves, load_file, save_file_async

        path = os.path.join(tempfile.mkdtemp(), "w.safetensors")
        w = torch.ones(4)
        handle = save_file_async({"w": w}, path)
        w.fill_(2.0)                    # the file keeps the values of the call
        assert handle.result() == path
        flush_saves()                   # waits for every save still running
        assert torch.equal(load_file(path)["w"], torch.ones(4))
    """
    meta = dict(metadata or {})
    snap = _snapshot(tensors)
    _check_saveable(snap, meta, path)

    def run():
        m = dict(meta)
        if prepare is not None:
            m.update(prepare(snap))
        return save_file(snap, path, m)
    return _submit(run, path)


def _check_saveable(tensors, meta, path) -> None:
    problems = []
    for k, t in tensors.items():
        if not isinstance(k, str) or k == "__metadata__":
            problems.append(f"{k!r}: names must be strings other than __metadata__")
        elif not isinstance(t, torch.Tensor):
            problems.append(f"{k}: not a tensor ({type(t).__name__})")
        elif t.dtype not in NAMES:
            problems.append(f"{k}: dtype {t.dtype} has no safetensors name")
        elif t.layout != torch.strided:
            problems.append(f"{k}: layout {t.layout} cannot be saved")
    if not all(isinstance(a, str) and isinstance(b, str) for a, b in meta.items()):
        problems.append("metadata must map strings to strings")
    if problems:
        raise SafetensorsError("safetensors_cannot_save", f"cannot write {path}:", problems)


def plan_shards(tensors: Mapping[str, torch.Tensor], max_shard_bytes: int) -> List[List[str]]:
    """Which tensors go in which shard: names in sorted order, a shard closed when the next tensor
    would pass ``max_shard_bytes``; a tensor larger than that has a shard of its own.

    Args:
        tensors: a mapping from name to torch tensor; only sizes in bytes are read.
        max_shard_bytes: the most bytes of tensor data per shard, a positive int.
    Returns:
        a list of shards, each a list of tensor names.
    Raises:
        SafetensorsError: code "safetensors_cannot_save" when max_shard_bytes is not a positive int.
    """
    if not isinstance(max_shard_bytes, int) or isinstance(max_shard_bytes, bool) or max_shard_bytes < 1:
        raise SafetensorsError("safetensors_cannot_save", "max_shard_bytes must be a positive int:",
                               [f"got {max_shard_bytes!r}"])
    shards: List[List[str]] = []
    size = 0
    for k in sorted(tensors):
        nb = tensors[k].numel() * tensors[k].element_size()
        if not shards or (size and size + nb > max_shard_bytes):
            shards.append([])
            size = 0
        shards[-1].append(k)
        size += nb
    return shards


def save_sharded(tensors: Mapping[str, torch.Tensor], folder: str, *, max_shard_bytes: int,
                 metadata: Optional[Mapping[str, str]] = None, prefix: str = "model") -> List[str]:
    """Write ``tensors`` as a Hugging Face style sharded checkpoint in ``folder``: ``<prefix>-00001-of-00003
    .safetensors`` files of at most ``max_shard_bytes`` each (a larger tensor gets its own) and
    ``<prefix>.safetensors.index.json`` with the weight map and the total size. Everything that fits in one shard is
    written as ``<prefix>.safetensors`` with no index. ``load_weights``, ``open_checkpoint`` and the
    transformers loader read it back, the index and shards checked against each other first.

    Same tensors, same bytes (tensors are placed in sorted name order). Every file is written
    atomically; the index comes last, so a save that stops half way leaves no index, and shards of an
    earlier save with other names are removed after the new index is in place.

    Args:
        tensors: name to tensor.
        folder: created when missing.
        max_shard_bytes: the size a shard may reach, a positive int.
        metadata: string to string metadata, written into every shard.
        prefix: file name prefix; default "model".
    Returns:
        the paths written (shards, then the index).
    Raises:
        SafetensorsError: for a bad name, dtype or metadata, or a max_shard_bytes that is not a positive int.
    Example:
        import os
        import tempfile

        import torch
        from truestar.interop import load_file, save_sharded

        t = {f"w{i}": torch.full((64,), float(i)) for i in range(4)}
        folder = tempfile.mkdtemp()
        paths = save_sharded(t, folder, max_shard_bytes=600)         # 256 bytes per tensor: two per shard
        assert [os.path.basename(p) for p in paths] == ["model-00001-of-00002.safetensors",
                                                        "model-00002-of-00002.safetensors",
                                                        "model.safetensors.index.json"]
        assert torch.equal(load_file(paths[1])["w3"], t["w3"])
    """
    import glob
    import re

    _check_saveable(tensors, dict(metadata or {}), folder)
    shards = plan_shards(tensors, max_shard_bytes)
    os.makedirs(folder, exist_ok=True)
    single = f"{prefix}.safetensors"
    index_path = os.path.join(folder, f"{prefix}.safetensors.index.json")
    if len(shards) <= 1:
        names = [single]
        parts = [dict(tensors)]
    else:
        names = [SHARD_PATTERN.format(prefix=prefix, i=i + 1, n=len(shards)) for i in range(len(shards))]
        parts = [{k: tensors[k] for k in group} for group in shards]
    written = [save_file(part, os.path.join(folder, name), metadata) for name, part in zip(names, parts)]
    if len(shards) > 1:
        weight_map = {k: name for name, group in zip(names, shards) for k in group}
        total = sum(t.numel() * t.element_size() for t in tensors.values())
        body = json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
                          indent=2, sort_keys=False).encode("utf-8") + b"\n"
        tmp = f"{index_path}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, index_path)
        written.append(index_path)
    elif os.path.exists(index_path):
        os.remove(index_path)
    keep = set(names)
    old = re.compile(re.escape(prefix) + r"-\d{5}-of-\d{5}\.safetensors$")
    for p in glob.glob(os.path.join(glob.escape(folder), "*.safetensors")):
        base = os.path.basename(p)
        if base not in keep and (old.match(base) or base == single):
            os.remove(p)
    return written


def save_sharded_async(tensors: Mapping[str, torch.Tensor], folder: str, *, max_shard_bytes: int,
                       metadata: Optional[Mapping[str, str]] = None, prefix: str = "model") -> SaveHandle:
    """``save_sharded`` on the writer thread, with the tensors copied first (see ``save_file_async``).

    Args:
        tensors: name to tensor.
        folder: the folder the shards and the index are written into.
        max_shard_bytes: keyword, the size limit of one shard file.
        metadata: keyword, optional string metadata stored in every shard; default None.
        prefix: keyword, the shard file name prefix; default "model".
    Returns:
        A ``SaveHandle``; ``result()`` gives the list of paths written.
    """
    snap = _snapshot(tensors)
    meta = dict(metadata or {})
    _check_saveable(snap, meta, folder)
    plan_shards(snap, max_shard_bytes)
    return _submit(lambda: save_sharded(snap, folder, max_shard_bytes=max_shard_bytes, metadata=meta,
                                        prefix=prefix), folder)


# --------------------------------------------------------------------------- reference inputs


def weyl(shape: Sequence[int], dtype: torch.dtype, salt: int, int_high: int = 2) -> torch.Tensor:
    """Inputs from a formula, the same bits on every machine: entry i of input number ``salt`` is
    ``frac(0.5 + (i + 7919 salt) / golden ratio)`` mapped to [-1, 1), computed in float64.

    Args:
        shape: the output shape.
        dtype: the output dtype; a float dtype gets [-1, 1), bool gets u > 0.5, an integer dtype
            gets floor(u * int_high), with u the fraction in [0, 1).
        salt: the input's number, which shifts the sequence.
        int_high: the exclusive upper end of integer values.
    """
    n = math.prod(shape)
    i = torch.arange(n, dtype=torch.float64) + 7919.0 * salt
    u = torch.remainder(0.5 + i * 0.6180339887498949, 1.0)
    if dtype.is_floating_point:
        return (u * 2.0 - 1.0).reshape(shape).to(dtype)
    if dtype == torch.bool:
        return (u > 0.5).reshape(shape)
    return torch.floor(u * int_high).to(dtype).reshape(shape)


_OUT_TOL = {torch.float64: 1e-9, torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 6e-2}


def _hexes(t: torch.Tensor) -> Tuple[List[int], List[str]]:
    flat = t.detach().cpu().to(torch.float64).reshape(-1)
    step = max(1, math.ceil(flat.numel() / CHECK_VALUES))
    idx = list(range(0, flat.numel(), step))
    return idx, [float(flat[i]).hex() for i in idx]


def _run_target(into, weights: Mapping[str, torch.Tensor], spec: Dict[str, Any]) -> List[torch.Tensor]:
    inputs = [weyl(x["shape"], DTYPES[x["dtype"]], k, x.get("int_high", 2)) for k, x in enumerate(spec["inputs"])]
    if isinstance(into, torch.nn.Module):
        with torch.no_grad():
            from torch.func import functional_call
            out = functional_call(into, dict(weights), tuple(inputs), strict=False)
    else:
        kw = {x["name"]: t for x, t in zip(spec["inputs"], inputs)}
        out = into(**kw, **weights)
    if hasattr(out, "to_tuple"):  # Hugging Face ModelOutput
        out = out.to_tuple()
    outs = list(out) if isinstance(out, (tuple, list)) else [out]
    return [o for o in outs if isinstance(o, torch.Tensor)]


def make_check(into, weights: Mapping[str, torch.Tensor], inputs: Optional[Sequence[torch.Tensor]] = None,
               sizes: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The reference record: input shapes and the outputs of ``into`` with ``weights`` on regenerated
    inputs. Modules need example ``inputs`` (only their shapes and dtypes are used).

    Args:
        into: an ``nn.Module`` in eval mode, or a Truestar native function (inputs from its signature).
        weights: a mapping from name to torch tensor, passed as the module's state or the function's
            keyword arguments.
        inputs: example inputs of a module, default None.
        sizes: values for a native function's symbolic dims not fixed by the weights, default None (2).
    Returns:
        the record, a dict with "version", "generator", "inputs" (name, dtype, shape) and "outputs"
        (shape, dtype, stride and sampled values as float hex strings).
    Raises:
        SafetensorsError: "safetensors_check_training", "safetensors_check_names" or
            "safetensors_check_inputs" when a module record cannot be made.
    """
    if isinstance(into, torch.nn.Module):
        if into.training:
            raise SafetensorsError("safetensors_check_training", "the module is in training mode, so its outputs are "
                                   "not a function of its weights alone", suggestion="call .eval() before saving")
        stray = sorted(set(weights) - set(into.state_dict()))
        if stray:
            raise SafetensorsError("safetensors_check_names", "the weights hold names the module does not have:",
                                   stray, "rename or drop them before saving with check=")
        if inputs is None:
            raise SafetensorsError("safetensors_check_inputs", "a module check needs example inputs for their "
                                   "shapes and dtypes", suggestion="pass check_inputs=(x,)")
        spec_inputs = [{"name": f"arg{k}", "dtype": NAMES[t.dtype], "shape": list(t.shape),
                        **({"int_high": int(t.max()) + 1} if not t.dtype.is_floating_point and t.numel() else {})}
                       for k, t in enumerate(inputs)]
    else:
        sig = into.signature
        bind = _bind_function(into, weights, sizes or {})
        spec_inputs = []
        for n, t in sig.params:
            if n in weights:
                continue
            shape = [_eval(d, bind) for d in t.shape]
            spec_inputs.append({"name": n, "dtype": NAMES[t.dtype], "shape": shape})
    spec = {"version": 1, "generator": "weyl", "inputs": spec_inputs}
    outs = _run_target(into, weights, spec)
    declared = [t.dtype for t in into.signature.outputs] if not isinstance(into, torch.nn.Module) else [o.dtype for o in outs]
    spec["outputs"] = []
    for o, dt in zip(outs, declared):
        idx, vals = _hexes(o)
        spec["outputs"].append({"shape": list(o.shape), "dtype": NAMES.get(dt, str(dt)),
                                "stride": idx[1] - idx[0] if len(idx) > 1 else 1, "values": vals})
    return spec


def _eval(d, bind) -> int:
    from ..ir.core import eval_dim, symbol
    return int(eval_dim(d, {symbol(k): v for k, v in bind.items()}))


def _bind_function(fn, weights: Mapping[str, Any], sizes: Dict[str, int]) -> Dict[str, int]:
    bind: Dict[str, int] = dict(sizes)
    for n, t in fn.signature.params:
        w = weights.get(n)
        if w is None:
            continue
        for d, s in zip(t.shape, w.shape):
            if is_a(d, "Symbol"):
                bind.setdefault(str(d), int(s))
    for s in fn.signature.symbols:
        bind.setdefault(s, 2)
    return bind


def run_check(into, weights: Mapping[str, torch.Tensor], spec: Dict[str, Any]) -> List[float]:
    """Rerun the record; returns the relative error per output. Raises on a mismatch.

    Args:
        into: the module or native function to run, as for make_check.
        weights: a mapping from name to torch tensor.
        spec: the record made by make_check.
    Returns:
        the largest error over the largest recorded magnitude, per output (inf for a shape or
        non finite mismatch).
    Raises:
        SafetensorsError: code "safetensors_check_failed" when an output count, shape or value is
            beyond its dtype's tolerance.
    """
    outs = _run_target(into, weights, spec)
    if len(outs) != len(spec["outputs"]):
        raise SafetensorsError("safetensors_check_failed", f"the model returns {len(outs)} outputs, the record has "
                               f"{len(spec['outputs'])}")
    errs, problems = [], []
    for k, (o, r) in enumerate(zip(outs, spec["outputs"])):
        if list(o.shape) != r["shape"]:
            problems.append(f"output {k}: shape {list(o.shape)}, recorded {r['shape']}")
            errs.append(float("inf"))
            continue
        flat = o.detach().cpu().to(torch.float64).reshape(-1)
        got = flat[::r["stride"]][:len(r["values"])]
        want = torch.tensor([float.fromhex(v) for v in r["values"]], dtype=torch.float64)
        fin = torch.isfinite(want)
        if not torch.equal(fin, torch.isfinite(got)):
            err = float("inf")
        else:
            scale = max(float(want[fin].abs().max()) if fin.any() else 0.0, 1e-12)
            err = float((got[fin] - want[fin]).abs().max()) / scale if fin.any() else 0.0
        tol = _OUT_TOL.get(DTYPES.get(r["dtype"], torch.float32), 1e-4)
        errs.append(err)
        if err > tol:
            problems.append(f"output {k} {r['dtype']}{r['shape']}: relative error {err:.2e} against the recorded "
                            f"output (tolerance {tol:.0e})")
    if problems:
        raise SafetensorsError("safetensors_check_failed", "the loaded weights do not reproduce the outputs recorded "
                               "when the file was saved:", problems,
                               "every shape matched, so look for tensors of one shape swapped, a square weight "
                               "stored transposed, a wrong dtype conversion or a damaged file")
    return errs


def save_weights(path: str, weights: Mapping[str, torch.Tensor], *, check=None, check_inputs=None,
                 sizes: Optional[Dict[str, int]] = None, metadata: Optional[Mapping[str, str]] = None,
                 arith_profile=None) -> str:
    """``save_file`` plus, with ``check=model``, the reference record in ``__metadata__``.

    Args:
        path: the file to write, a str.
        weights: a mapping from name to torch tensor.
        check: a model whose outputs are recorded in __metadata__ so load_weights can verify them, default None (no record).
        check_inputs: example inputs for the record, needed for a module, default None.
        sizes: values for the symbolic dims of the example inputs, a dict, default None.
        metadata: a mapping from str to str stored under __metadata__, default None.
        arith_profile: a ``truestar.arithprofile.ArithProfile`` stored under ``truestar.arith_profile``, the
            accumulation the declared layers were trained with (docs/ARITH_PROFILE.md), default None (no profile).
    Returns:
        path.
    Raises:
        SafetensorsError: code "safetensors_cannot_save" (see save_file) or one of the "safetensors_check_*" codes when the record cannot be made.
    """
    meta = dict(metadata or {})
    if arith_profile is not None:
        meta.update(arith_profile.to_metadata())
    if check is not None:
        meta[CHECK_KEY] = json.dumps(make_check(check, weights, check_inputs, sizes), separators=(",", ":"))
    return save_file(weights, path, meta)


# --------------------------------------------------------------------------- load into a model


@dataclass
class LoadedWeights(Mapping[str, torch.Tensor]):
    """The checked tensors (a mapping, so ``fn(x, **w)`` works) and what was checked.

    Args:
        tensors: the checked tensors, a dict from name to tensor.
        data_inputs: names of the target's parameters that the file does not hold (a function's data inputs), a list of str.
        report: the LoadReport of the read.
        check_errors: per output, the relative error against the recorded reference, a list of float; None when the file has no record.
        program: for an IR program target, the program with these parameters; default None.
        tied: module names filled through a tied weight, mapped to the file name used, a dict, default empty.
        arith_profile: the ``truestar.arithprofile.ProfileReport`` when the file declares a reference arithmetic profile, default None.
    """

    tensors: Dict[str, torch.Tensor]
    data_inputs: List[str]
    report: LoadReport
    check_errors: Optional[List[float]]   # per output; None when the file has no record
    program: Any = None                  # for an IR program: the program with these params
    tied: Dict[str, str] = field(default_factory=dict)   # module names filled through a tied weight
    arith_profile: Any = None            # the ProfileReport when the file declares a reference arithmetic

    def __getitem__(self, k):
        return self.tensors[k]

    def __iter__(self):
        return iter(self.tensors)

    def __len__(self):
        return len(self.tensors)


def _targets(into) -> Tuple[str, Dict[str, Tuple[torch.dtype, tuple]]]:
    from ..frontend.function import NativeFunction
    from ..ir.core import Program
    if isinstance(into, NativeFunction):
        return "function", {n: (t.dtype, tuple(t.shape)) for n, t in into.signature.params}
    if isinstance(into, Program):
        return "program", {p.name: (p.type.dtype, tuple(p.type.shape)) for p in into.params}
    if isinstance(into, torch.nn.Module):
        return "module", {k: (v.dtype, tuple(v.shape)) for k, v in into.state_dict().items()}
    raise TypeError(f"[TS1818] load_weights loads into a native function, an IR program or a torch.nn.Module, "
                    f"got {type(into).__name__}")


def _fmt(dtype, shape) -> str:
    return f"{NAMES.get(dtype, dtype)}{[str(d) for d in shape]}".replace("'", "")


def _rename_all(tensors: Dict[str, torch.Tensor], rename, path: str) -> Dict[str, torch.Tensor]:
    """``tensors`` under new names: ``rename`` is a callable (name -> new name, or None to leave the
    tensor out) or a dict of name prefixes (``{"model.": ""}`` strips one; the longest prefix wins)."""
    if rename is None:
        return tensors
    if isinstance(rename, Mapping):
        pre = sorted(rename.items(), key=lambda kv: -len(kv[0]))

        def fn(n):
            for a, b in pre:
                if n.startswith(a):
                    return b + n[len(a):]
            return n
    elif callable(rename):
        fn = rename
    else:
        raise TypeError(f"[TS1818] rename must be a callable or a dict of name prefixes, got {type(rename).__name__}")
    out: Dict[str, torch.Tensor] = {}
    came: Dict[str, str] = {}
    problems = []
    for n in sorted(tensors):
        m = fn(n)
        if m is None:
            continue
        if not isinstance(m, str) or not m:
            problems.append(f"{n}: rename gave {m!r}, not a non empty name")
        elif m in out:
            problems.append(f"{n} and {came[m]} are both renamed to {m}")
        else:
            out[m], came[m] = tensors[n], n
    if problems:
        raise SafetensorsError("safetensors_mismatch", f"{path}: the rename is not one to one ({len(problems)} "
                               "problem(s), nothing was loaded):", problems)
    return out


def _read_checkpoint(path: str, device, mmap: bool, rep: LoadReport) -> Dict[str, torch.Tensor]:
    """One file, or a folder or index json of a sharded checkpoint (every shard checked against the
    index first, TS1395), as one name -> tensor map."""
    if not (os.path.isdir(path) or str(path).endswith(".json")):
        return load_file(path, device=device, mmap=mmap, report=rep)
    from .safetensors_np import open_checkpoint

    ck = open_checkpoint(path)
    out: Dict[str, torch.Tensor] = {}
    rep.metadata = {}
    _merge_profile_key(ck, path, rep)
    for f in ck.files:
        part = LoadReport(f.path)
        got = load_file(f.path, device=device, mmap=mmap, report=part)
        out.update({k: t for k, t in got.items() if ck._where[k] is f})
        rep.tensors += part.tensors
        rep.bytes += part.bytes
        rep.copied += part.copied
        if len(ck.files) == 1:
            rep.metadata = dict(part.metadata, **rep.metadata)
    rep.mmap = mmap
    return out


def _merge_profile_key(ck, path: str, rep: LoadReport) -> None:
    """A reference arithmetic profile in any shard (or the index) holds for the checkpoint; shards that
    declare different profiles are TS1104, so no shard's declaration is dropped."""
    from ..arithprofile import META_KEY, ArithProfileError

    found = {f.path: f.metadata[META_KEY] for f in ck.files if META_KEY in f.metadata}
    if META_KEY in ck.index_metadata:
        found[str(path)] = ck.index_metadata[META_KEY]
    if len(set(found.values())) > 1:
        raise ArithProfileError("TS1104", f"{path}: the shards declare different reference arithmetic "
                                f"profiles ({', '.join(sorted(found))})")
    if found:
        rep.metadata[META_KEY] = next(iter(found.values()))


def _refuse_profile_off_cpu(path: str, device) -> None:
    """TS1106 when the checkpoint at ``path`` declares a reference arithmetic profile and ``device`` is not the
    CPU (the headers are read; no tensor is)."""
    from ..arithprofile import META_KEY, ArithProfile, _refuse_device

    if os.path.isdir(path) or str(path).endswith(".json"):
        from .safetensors_np import open_checkpoint

        ck = open_checkpoint(path)
        metas = [f.metadata for f in ck.files] + [ck.index_metadata]
    else:
        metas = [read_header(path)[1]]
    for meta in metas:
        if META_KEY in meta:
            ArithProfile.from_metadata(meta)
            _refuse_device(device, str(path))


def load_weights(path: str, into, *, device="cpu", mmap: bool = True, strict: bool = True, cast: bool = False,
                 verify: bool = True, assign: bool = False, rename=None,
                 allow_published_model: bool = False) -> LoadedWeights:
    """Load ``path`` into a native function, an IR program or a module, after checking every tensor.

    path: a .safetensors file, or a Hugging Face sharded checkpoint (its folder or its
    ``model.safetensors.index.json``; the index and the shards are checked against each other
    first). strict: missing or unexpected tensors are errors (for a function only unexpected ones:
    the parameters not in the file are its data inputs). cast: allow a dtype conversion. verify:
    rerun the reference record if the file has one. assign: a module takes the loaded tensors
    themselves (zero copy from the memory map) instead of copying into its parameters. rename: a
    callable (file name -> name in the target, None leaves the tensor out) or a dict of name
    prefixes, applied before the check, for checkpoints whose names differ from the target's
    (``{"model.": ""}``).

    A file whose metadata declares a reference arithmetic profile (``truestar.arith_profile``,
    docs/ARITH_PROFILE.md) is honoured or refused before anything is loaded: into a module on the CPU
    the declared layers are replaced by ``truestar.arithprofile.EmulatedLinear`` layers holding the same
    parameters (``out.arith_profile`` says which); any other target or device is TS1106, an unvalidated
    unit TS1105, a malformed profile TS1104. A file without it loads exactly as before.

    Args:
        path: a .safetensors file, or a Hugging Face sharded checkpoint (its folder or its model.safetensors.index.json).
        into: a native function, an IR program or a torch module to load into.
        device: where the tensors go, default "cpu".
        mmap: memory map the file, default True.
        strict: missing or unexpected tensors are errors, default True; for a function only unexpected ones (the parameters not in the file are its data inputs).
        cast: allow a dtype conversion, default False.
        verify: rerun the reference record when the file has one, default True.
        assign: a module takes the loaded tensors themselves (zero copy from the memory map) instead of copying into its parameters, default False.
        rename: a callable (file name to name in the target, None leaves the tensor out) or a dict of name prefixes, applied before the check, default None.
        allow_published_model: emulate a declared unit that follows a published description Truestar never validated on a device (it carries TS1094), default False (TS1105).
    Returns:
        a LoadedWeights.
    Raises:
        SafetensorsError: code "safetensors_mismatch" when names, dtypes or shapes do not fit the target or a rename is not one to one (nothing is loaded), "safetensors_check_failed" when the loaded weights do not reproduce the recorded outputs, "safetensors_check_unsupported" (a record on an IR program), or a file error from read_header.
    """
    rep = LoadReport(path)
    if torch.device(device).type != "cpu":   # a declared arithmetic is refused before any tensor reaches the device
        _refuse_profile_off_cpu(path, device)
    tensors = _rename_all(_read_checkpoint(path, device, mmap, rep), rename, path)
    meta = rep.metadata
    kind, targets = _targets(into)
    profile_plan = None
    if meta and "truestar.arith_profile" in meta:   # a declared arithmetic: honoured or refused, never dropped
        from .. import arithprofile

        profile = arithprofile.ArithProfile.from_metadata(meta)
        if kind != "module":
            arithprofile.refuse_if_declared(meta, f"{path} loaded into a {kind}")
        arithprofile.plan(into, profile, device=device, allow_published_model=allow_published_model)
        profile_plan = profile
    problems = []
    for n in sorted(set(tensors) - set(targets)):
        problems.append(f"{n}: in the file but not in the {kind} ({_fmt(tensors[n].dtype, tensors[n].shape)})")
    missing = sorted(set(targets) - set(tensors))
    tied: Dict[str, str] = {}
    if kind == "module":   # tied weights (an lm head sharing the embedding): one name in the file is enough
        sd = into.state_dict(keep_vars=True)
        by_ptr: Dict[Tuple[int, int, tuple], List[str]] = {}
        for k, v in sd.items():
            by_ptr.setdefault((v.data_ptr(), v.storage_offset(), tuple(v.shape)), []).append(k)
        for names in by_ptr.values():
            present = [n for n in names if n in tensors]
            for n in names:
                if n not in tensors and present and sd[n].numel():
                    tied[n] = present[0]
        missing = [n for n in missing if n not in tied]
    if kind != "function" and strict:
        for n in missing:
            problems.append(f"{n}: the {kind} needs {_fmt(*targets[n])}, the file does not have it")
    bind: Dict[str, Tuple[int, str]] = {}
    for n in sorted(set(tensors) & set(targets)):
        t, (dt, shape) = tensors[n], targets[n]
        if t.dtype != dt and not cast:
            problems.append(f"{n}: dtype {NAMES.get(t.dtype)} in the file, {NAMES.get(dt, dt)} in the {kind} "
                            "(pass cast=True to convert)")
        if len(shape) != t.dim():
            problems.append(f"{n}: shape {list(t.shape)} in the file, {_fmt(dt, shape)} in the {kind}")
            continue
        for i, (d, s) in enumerate(zip(shape, t.shape)):
            if isinstance(d, int) or getattr(d, "is_Integer", False):
                if int(d) != s:
                    problems.append(f"{n}: shape {list(t.shape)} in the file, {_fmt(dt, shape)} in the {kind} "
                                    f"(dim {i})")
                    break
            elif is_a(d, "Symbol"):
                sym = str(d)
                if sym in bind and bind[sym][0] != s:
                    problems.append(f"{n}: dim {i} is {sym} = {s}, but {bind[sym][1]} has {sym} = {bind[sym][0]}")
                bind.setdefault(sym, (int(s), n))
    if problems:
        raise SafetensorsError("safetensors_mismatch", f"{path} does not fit the {kind} ({len(problems)} problem(s), "
                               "nothing was loaded):", problems)
    if cast:
        tensors = {n: (t.to(targets[n][0]) if n in targets and t.dtype != targets[n][0] else t) for n, t in tensors.items()}
    out = LoadedWeights(tensors, missing if kind == "function" else [], rep, None)
    if kind == "program":
        from ..ir.core import Program
        data = dict(into.param_data)
        data.update(tensors)
        out.program = Program(into.name, list(into.inputs), list(into.params), data, list(into.nodes),
                              list(into.outputs), dict(into.symbols))
    spec = meta.get(CHECK_KEY)
    if verify and spec is not None:
        target = out.program if kind == "program" else into
        if kind == "program":
            raise SafetensorsError("safetensors_check_unsupported", "reference records are checked for functions "
                                   "and modules; this file's record cannot run on an IR program",
                                   suggestion="pass verify=False, or load into the function or module")
        out.check_errors = run_check(target, tensors, json.loads(spec))
    if kind == "module":
        res = into.load_state_dict(tensors, strict=False, assign=assign)
        left = sorted(set(res.missing_keys) - set(tied))
        if strict and (left or res.unexpected_keys):   # checked above, so this is an internal error
            raise SafetensorsError("safetensors_mismatch", "load_state_dict disagreed with the check",
                                   left + list(res.unexpected_keys))
        out.tied = tied
        if profile_plan is not None:
            from .. import arithprofile

            out.arith_profile = arithprofile.apply(into, profile_plan, device=device,
                                                   allow_published_model=allow_published_model)
    return out
