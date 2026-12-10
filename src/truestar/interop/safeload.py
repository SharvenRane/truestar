"""Safe loading: safetensors first, pickle refused unless asked for, a float64 check after every load.

A pickle file (``.pt``, ``.pth``, ``.bin``, ``.ckpt``, ``.pkl``) can run code when it is read.
``torch.load(weights_only=True)`` narrows that, but its restricted unpickler had a memory corruption
bug of its own until torch 2.10 (CVE-2026-24747), and pickle scanners have been bypassed many
times. So Truestar reads tensors from files only through formats that hold data and nothing else:

* safetensors (Truestar's own reader, header validated before any byte is used);
* NumPy ``.npy`` and ``.npz`` (``allow_pickle=False``: object arrays are refused by NumPy).

A pickle file is refused with TS1980 and the message says how to convert it. ``allow_pickle=True``
(``--allow-pickle`` on the command line) is the explicit opt in for a file you trust: it is read
by ``torch.load(weights_only=True)`` in a separate Python process that writes the tensors to a
temporary safetensors file, and this process reads only that file. Memory corruption or code run
by a hostile file stays in the child process; the child is not a sandbox, it runs with your
rights. On torch older than 2.10 the opt in also warns with TS1981.

After every load (``check=True``, the default) the tensors are checked against an independent
read of the file in float64: the bytes are read again with plain file I/O, decoded by the format's
rules alone, widened to float64 and compared with the loaded tensors. A loaded value that differs
from the stored one (a reader, offset or dtype bug) is TS1983; a NaN or infinity in a floating
point tensor is TS1982 (``allow_nonfinite=True`` keeps such a tensor). Every file's sha256 is
recorded, so a run manifest can name exactly which bytes were loaded.

    from truestar.interop import safeload
    t = safeload.load_tensors("weights.safetensors")       # dict name -> tensor, checked
    t.check.files                                           # {path: sha256}
    t.check.checked, t.check.values                         # tensors and values compared in float64
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..codes import CodedError

CODE_PICKLE, CODE_OLD_TORCH, CODE_NONFINITE, CODE_CHANGED, CODE_FORMAT = "TS1980", "TS1981", "TS1982", "TS1983", "TS1984"
CODE_FILE_CHANGED = "TS1985"
# plain values a structure may carry next to its tensors (``scalars=True``): an optimizer's settings
_SCALARS = (bool, int, float, str, type(None))
PICKLE_SUFFIXES = (".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle")
# torch versions whose weights_only unpickler is known to corrupt memory on a crafted file
FIXED_TORCH = (2, 10)


class SafeLoadError(CodedError, ValueError):
    """A file that is refused, or a load whose float64 check failed. ``code`` is the TS code,
    ``problems`` lists every finding.

    Args:
        code: the TS code, a str (TS1980, TS1982, TS1983, TS1984 or TS1985).
        summary: one line saying what is wrong, a str.
        problems: every finding, one str each, default empty; the message shows the first 30.
    """

    def __init__(self, code: str, summary: str, problems=()):
        self.code = code
        self.summary = summary
        self.problems = list(problems)
        lines = [f"{code} {summary}"] + [f"  {p}" for p in self.problems[:30]]
        if len(self.problems) > 30:
            lines.append(f"  ... and {len(self.problems) - 30} more")
        super().__init__("\n".join(lines))


@dataclass
class LoadCheck:
    """What the float64 check after a load found.

    Args:
        files: sha256 of every file read, a dict path -> hex str.
        checked: tensors compared with the independent float64 read, an int.
        values: values compared, an int.
        skipped: tensors not compared by value (dtypes without a float64 meaning are compared
            byte for byte instead and counted in ``checked``; this lists the ones not compared at
            all, for example a tensor the caller changed the shape of), a list of str.
        nonfinite: tensors holding NaN or infinity, a list of str ("name: count").
        seconds: time the check took, a float.
    """

    files: Dict[str, str] = field(default_factory=dict)
    checked: int = 0
    values: int = 0
    skipped: List[str] = field(default_factory=list)
    nonfinite: List[str] = field(default_factory=list)
    seconds: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        """The check as a JSON ready dict.

        Returns:
            a dict with the fields of the check.
        """
        return {"files": dict(self.files), "checked": self.checked, "values": self.values,
                "skipped": list(self.skipped), "nonfinite": list(self.nonfinite),
                "seconds": round(self.seconds, 6)}


class LoadedTensors(dict):
    """A dict name -> torch tensor with ``check`` (a LoadCheck, or None with ``check=False``) and
    ``format`` (the file format that was read).

    Args:
        tensors: the tensors, a mapping.
        check: the LoadCheck, default None.
        fmt: the format name, a str, default "".
    """

    def __init__(self, tensors: Mapping[str, Any], check: Optional[LoadCheck] = None, fmt: str = ""):
        super().__init__(tensors)
        self.check = check
        self.format = fmt
        self.metadata: Dict[str, str] = {}   # safetensors metadata (for a pickle: of the converted file)


# --------------------------------------------------------------------------- format sniffing


def sniff(path: str) -> str:
    """The format of a file from its first bytes, never from its name.

    Args:
        path: a file path, a str.
    Returns:
        "safetensors", "npy", "npz", "torch_zip" (``torch.save`` since torch 1.6: a zip holding a
        pickle), "pickle" (a bare pickle stream, the old ``torch.save`` format included) or
        "unknown".
    Raises:
        OSError: the file cannot be read.
    """
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:6] == b"\x93NUMPY":
        return "npy"
    if head[:4] == b"PK\x03\x04":
        import zipfile
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
        except zipfile.BadZipFile:
            return "unknown"
        if any(n.endswith(".pkl") for n in names):
            return "torch_zip"
        if names and all(n.endswith(".npy") for n in names):
            return "npz"
        return "unknown"
    # safetensors first, by its structure: an 8 byte little endian length, then a JSON header that parses
    # and whose offsets fit the file (the length's first byte can be anything, \x80 and "(" included)
    if len(head) >= 9:
        n = int.from_bytes(head[:8], "little")
        if 0 < n < 100 * 1024 * 1024 and head[8:9] == b"{":
            from .safetensors_np import SafetensorsError, read_header
            try:
                read_header(path)
                return "safetensors"
            except (SafetensorsError, ValueError, OSError):
                return "broken_safetensors"   # a safetensors frame whose header is wrong: never a pickle
    if _looks_like_pickle(path):
        return "pickle"
    return "unknown"


def _looks_like_pickle(path: str) -> bool:
    """True when the file starts with pickle opcodes of any protocol (0 to 5): the first 4 KB are parsed
    by ``pickletools.genops``, which reads opcodes and never builds or runs anything. A PROTO opcode with
    a known protocol counts; otherwise the stream must start with MARK, GLOBAL or an empty container and
    parse cleanly to its STOP opcode, or for at least 8 opcodes when it runs past 4 KB (a text file that
    happens to start with "(" fails within a few bytes)."""
    with open(path, "rb") as f:
        data = f.read(4096)
    return _pickle_state(data) is not None


def _pickle_state(data: bytes):
    """None when ``data`` (a file's first 4 KB) is not a pickle; "ok" when it parses as one; "truncated"
    when it starts like a protocol 2 to 5 pickle (PROTO and a valid next opcode) but breaks before STOP.
    Protocol 0 and 1 pickles have no PROTO opcode, so ``\x80\x01`` (for example the first bytes of a cut
    safetensors file) is not one."""
    import io
    import pickletools
    if not data:
        return None
    names = []
    args = []
    stopped = clean = False
    try:
        for op, arg, _ in pickletools.genops(io.BytesIO(data)):
            names.append(op.name)
            args.append(arg)
            if op.name == "STOP":
                stopped = True
                break
        clean = True
    except Exception:  # noqa: BLE001 - a foreign or truncated stream: judge by what parsed
        pass
    if names and names[0] == "PROTO":
        if not (isinstance(args[0], int) and 2 <= args[0] <= 5):
            return None
        if stopped or (len(data) == 4096 and clean):
            return "ok"
        codes = {op.code for op in pickletools.opcodes}
        nxt = data[2:3].decode("latin-1")   # the opcode after PROTO n, even when its argument is cut off
        return "truncated" if (len(names) >= 2 or (nxt and nxt in codes)) else None
    starts = ("MARK", "GLOBAL", "STACK_GLOBAL", "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE")
    if not names or names[0] not in starts:
        return None
    if stopped:
        return "ok"
    # no STOP in the first 4 KB: a long pickle parses cleanly to the end of the window
    return "ok" if len(data) == 4096 and len(names) >= 8 and (clean or len(names) >= 64) else None


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _torch_version() -> Tuple[int, int]:
    import torch
    parts = torch.__version__.split("+")[0].split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return (0, 0)


# --------------------------------------------------------------------------- the independent float64 read


_FLOAT_NP = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}


def _reference_values(f, begin: int, end: int, dtype: str, shape) -> Optional[np.ndarray]:
    """The stored values of one safetensors entry, read with plain file I/O and decoded by the format's
    rules only: a float64 array for float dtypes, the raw bytes (uint8) for every other dtype."""
    f.seek(begin)
    buf = f.read(end - begin)
    if len(buf) != end - begin:
        return None
    if dtype in _FLOAT_NP:
        return np.frombuffer(buf, dtype=_FLOAT_NP[dtype]).astype(np.float64).reshape(shape)
    if dtype == "BF16":   # bfloat16 is the top half of a float32
        u = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32).astype(np.float64).reshape(shape)
    return np.frombuffer(buf, dtype=np.uint8)


_STORED_TORCH = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16"}


def _same_stored_dtype(t, dtype: str) -> bool:
    return dtype in _STORED_TORCH and str(t.dtype) == "torch." + _STORED_TORCH[dtype]


def _torch_bytes(t) -> np.ndarray:
    import torch
    c = t.detach().to("cpu").contiguous()
    if c.dtype == torch.bool:
        c = c.to(torch.uint8)
    return c.reshape(-1).view(torch.uint8).numpy()   # reshape first: a 0 dim tensor has no byte view


def _fp8_nonfinite(t) -> int:
    """NaN or infinity in an FP8 tensor (its byte compare says nothing about values)."""
    import torch
    if t.dtype not in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)):
        return 0
    return int((~torch.isfinite(t.detach().to("cpu").to(torch.float32))).sum())


def check_safetensors(path: str, tensors: Mapping[str, Any], *, allow_nonfinite: bool = False,
                      check: Optional[LoadCheck] = None) -> LoadCheck:
    """Check tensors loaded from a safetensors file against an independent float64 read of it.

    Each tensor named in the file is compared in float64: the loaded value, widened to float64,
    must equal the stored value rounded once to the loaded tensor's dtype (so a load that also
    converted the dtype is checked too). Integer, bool and FP8 tensors in their stored dtype are
    compared byte for byte. NaN in the same place on both sides counts as equal.

    Args:
        path: the safetensors file the tensors came from, a str.
        tensors: the loaded tensors, a mapping name -> torch tensor (names not in the file are listed
            in ``skipped``).
        allow_nonfinite: keyword, True keeps a floating point tensor with NaN or infinity (it is still
            listed in ``nonfinite``); default False raises TS1982.
        check: keyword, a LoadCheck to add to (several files of one checkpoint); default None starts one.
    Returns:
        the LoadCheck.
    Raises:
        SafeLoadError: TS1983 when a loaded value differs from the stored value, TS1982 when a
            floating point tensor holds NaN or infinity and ``allow_nonfinite`` is False.
    Example:
        import os
        import tempfile

        import torch
        from truestar.interop import safeload
        from truestar.interop.safetensors import save_file

        path = os.path.join(tempfile.mkdtemp(), "w.safetensors")
        save_file({"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}, path)
        good = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
        assert safeload.check_safetensors(path, good).values == 6
        bad = {"w": good["w"].clone()}
        bad["w"][1, 2] = 5.5
        try:
            safeload.check_safetensors(path, bad)
        except safeload.SafeLoadError as e:
            assert e.code == "TS1983"
        else:
            raise AssertionError("a changed value must be refused")
    """
    import torch

    from .safetensors_np import read_header
    t0 = time.perf_counter()
    out = check if check is not None else LoadCheck()
    path = os.fspath(path)
    entries, _, start, _ = read_header(path)
    out.files[path] = _sha256(path)
    changed: List[str] = []
    with open(path, "rb") as f:
        for name, t in tensors.items():
            e = entries.get(name)
            if e is None or not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(e.shape):
                out.skipped.append(name)
                continue
            ref = _reference_values(f, start + e.begin, start + e.end, e.dtype, e.shape)
            if ref is None:
                changed.append(f"{name}: the file is shorter than its header says")
                continue
            if ref.dtype == np.uint8 and e.dtype not in ("BF16",):
                if t.dtype.is_floating_point and e.dtype not in ("F8_E4M3", "F8_E5M2"):
                    out.skipped.append(name)
                    continue
                got = _torch_bytes(t)
                same_kind = t.element_size() * t.numel() == ref.size
                if not same_kind:
                    out.skipped.append(name)
                    continue
                bad = int(np.count_nonzero(got != ref))
                if bad:
                    changed.append(f"{name}: {bad} of {ref.size} stored bytes differ after the load")
                n_bad = _fp8_nonfinite(t)
                if n_bad:
                    out.nonfinite.append(f"{name}: {n_bad} of {t.numel()} values are NaN or infinite")
                out.checked += 1
                out.values += t.numel()
                continue
            # float: the stored value rounded once to the loaded dtype, compared in float64
            want = torch.from_numpy(np.ascontiguousarray(ref)).to(t.dtype).to(torch.float64)
            got = t.detach().to("cpu").to(torch.float64)
            nan_w, nan_g = torch.isnan(want), torch.isnan(got)
            diff = (want != got) & ~(nan_w & nan_g)
            bad = int(diff.sum())
            if bad:
                i = int(diff.reshape(-1).nonzero()[0])
                changed.append(f"{name}: {bad} of {t.numel()} values differ from the file read in float64 "
                               f"(first at flat index {i}: loaded {got.reshape(-1)[i].item()!r}, stored "
                               f"{float(ref.reshape(-1)[i])!r} as {e.dtype})")
            n_bad = int((~torch.isfinite(want)).sum())
            if n_bad:
                out.nonfinite.append(f"{name}: {n_bad} of {t.numel()} values are NaN or infinite in {os.path.basename(path)}")
            out.checked += 1
            out.values += t.numel()
    out.seconds += time.perf_counter() - t0
    if changed:
        raise SafeLoadError(CODE_CHANGED, f"{path}: the loaded tensors are not the values stored in the file "
                                          f"({len(changed)} tensor(s)); nothing should use them:", changed)
    if out.nonfinite and not allow_nonfinite:
        raise SafeLoadError(CODE_NONFINITE, f"{path} holds NaN or infinity in floating point tensors "
                                            f"({len(out.nonfinite)} tensor(s)):", out.nonfinite)
    return out


def check_checkpoint_tensor(raw, t, check: LoadCheck, problems: List[str]) -> None:
    """The float64 check of one tensor read through ``safetensors_np`` (the reader behind
    ``from_pretrained``): ``t`` is compared with an independent read of the same bytes. A difference
    is appended to ``problems``; NaN or infinity to ``check.nonfinite``. A tensor that is not a view of a
    file (a quantized repack, an in memory state dict) is listed in ``check.skipped``.

    Args:
        raw: a ``safetensors_np.RawTensor`` (or anything else, which is skipped).
        t: the torch tensor the loader made from it.
        check: the LoadCheck to add to.
        problems: a list the differences are appended to.
    """
    import torch

    f = getattr(raw, "_file", None)
    e = getattr(raw, "_entry", None)
    if f is None or e is None or not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(e.shape):
        check.skipped.append(getattr(raw, "name", "?"))
        return
    t0 = time.perf_counter()
    path = f.path
    if path not in check.files:   # the file's sha256 runs on a thread while the tensors are compared
        import threading
        check.files[path] = ""
        box: Dict[str, str] = {}
        th = threading.Thread(target=lambda: box.__setitem__("sha", _sha256(path)), daemon=True)
        th.start()
        check.__dict__.setdefault("_sha_threads", {})[path] = (th, box)
    fh = check.__dict__.setdefault("_handles", {}).get(path)
    if fh is None:
        fh = open(path, "rb")
        check.__dict__["_handles"][path] = fh
    name = raw.name
    if _same_stored_dtype(t, e.dtype):
        # same dtype as stored: equal bytes are equal values (in float64 too), so no float64 copy is
        # needed; the independent read is a plain readinto of the file's bytes
        fh.seek(f._start + e.begin)
        data = bytearray(e.end - e.begin)
        nread = fh.readinto(data)
        if nread != len(data):
            problems.append(f"{name}: the file is shorter than its header says")
            n_bad = 0
        else:
            ref = torch.frombuffer(data, dtype=t.dtype).reshape(t.shape) if data else t.new_empty(t.shape)
            c = t.detach().to("cpu").contiguous()
            rb, cb = ref.reshape(-1).view(torch.uint8), c.reshape(-1).view(torch.uint8)
            if not torch.equal(rb, cb):
                bad = int((rb != cb).sum())
                problems.append(f"{name}: {bad} stored bytes differ after the load")
            n_bad = int(ref.numel() - torch.isfinite(ref).sum()) if ref.numel() else 0
        if n_bad:
            check.nonfinite.append(f"{name}: {n_bad} of {t.numel()} values are NaN or infinite")
        check.checked += 1
        check.values += t.numel()
        check.seconds += time.perf_counter() - t0
        return
    ref = _reference_values(fh, f._start + e.begin, f._start + e.end, e.dtype, e.shape)
    if ref is None:
        problems.append(f"{name}: the file is shorter than its header says")
    elif ref.dtype == np.uint8:
        got = _torch_bytes(t)
        if got.size == ref.size and int(np.count_nonzero(got != ref)):
            problems.append(f"{name}: stored bytes differ after the load")
        n_bad = _fp8_nonfinite(t)
        if n_bad:
            check.nonfinite.append(f"{name}: {n_bad} of {t.numel()} values are NaN or infinite")
    else:
        want = torch.from_numpy(np.ascontiguousarray(ref)).to(t.dtype).to(torch.float64)
        got = t.to(torch.float64)
        diff = (want != got) & ~(torch.isnan(want) & torch.isnan(got))
        bad = int(diff.sum())
        if bad:
            problems.append(f"{name}: {bad} of {t.numel()} values differ from the file read in float64")
        n_bad = int((~torch.isfinite(want)).sum())
        if n_bad:
            check.nonfinite.append(f"{name}: {n_bad} of {t.numel()} values are NaN or infinite")
    check.checked += 1
    check.values += t.numel()
    check.seconds += time.perf_counter() - t0


def close_check(check: LoadCheck) -> None:
    """Close the files ``check_checkpoint_tensor`` opened.

    Args:
        check: the LoadCheck.
    """
    for fh in check.__dict__.pop("_handles", {}).values():
        fh.close()
    t0 = time.perf_counter()
    for path, (th, box) in check.__dict__.pop("_sha_threads", {}).items():
        th.join()
        check.files[path] = box.get("sha", "")
    check.seconds += time.perf_counter() - t0


# --------------------------------------------------------------------------- loading


def _pickle_refusal(path: str, fmt: str) -> SafeLoadError:
    if fmt != "torch.save zip":
        with open(path, "rb") as f:
            state = _pickle_state(f.read(4096))
        if state == "truncated":
            return SafeLoadError(CODE_PICKLE, f"{path} is a truncated or corrupt pickle file (its opcodes end before "
                                              f"STOP); it cannot be loaded, and Truestar does not unpickle files by "
                                              f"default", ["get the file again (the download or copy was cut short)"])
    return SafeLoadError(CODE_PICKLE, f"{path} is a pickle file ({fmt}); Truestar does not unpickle files by "
                                      f"default, because reading a pickle can run code", [
        "convert it once, in an environment you trust: truestar convert-weights "
        f"{os.path.basename(path)} {os.path.splitext(os.path.basename(path))[0]}.safetensors --allow-pickle",
        "or opt in for this file: allow_pickle=True in Python, --allow-pickle on the command line"])


_CHILD = r"""
import json, sys
sys.path[:0] = json.loads(sys.argv[3])   # the parent's import path without its working folder
import torch
from truestar.interop.safeload import _flatten_for_child
from truestar.interop.safetensors import save_file
from truestar.interop.safeload import _structure_of
scalars = sys.argv[4] == "1"
obj = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
flat = _flatten_for_child(obj, scalars=scalars)
save_file(flat, sys.argv[2], metadata={"truestar.converted_from": "pickle",
                                       "truestar.structure": json.dumps(_structure_of(obj, scalars=scalars))})
"""


def _key_ok(k, scalars: bool) -> bool:
    """A dict key a structure keeps: a non empty str, or with ``scalars`` an int (an optimizer's state
    is keyed by parameter number)."""
    return (isinstance(k, str) and bool(k)) or (scalars and isinstance(k, int) and not isinstance(k, bool))


def _structure_of(obj, prefix: str = "", *, scalars: bool = False) -> list:
    """The nesting of ``obj`` with each tensor named as ``_flatten_for_child`` names it (``load_structured``
    rebuilds it exactly, tuples and dotted keys included). ``scalars`` keeps plain values (bool, int,
    float, str, None) in the structure as ``["s", value]`` and allows int dict keys."""
    import torch
    if isinstance(obj, torch.Tensor):
        return ["t", prefix or "tensor"]
    if isinstance(obj, Mapping):
        return ["d", [[k, _structure_of(v, f"{prefix}.{k}" if prefix else str(k), scalars=scalars)]
                      for k, v in obj.items()]]
    if isinstance(obj, (list, tuple)):
        kind = "u" if isinstance(obj, tuple) else "l"
        return [kind, [_structure_of(v, f"{prefix}.{i}" if prefix else str(i), scalars=scalars)
                       for i, v in enumerate(obj)]]
    if scalars and isinstance(obj, _SCALARS):
        return ["s", obj]
    raise TypeError(f"[TS1805] {prefix or 'the file'} holds a {type(obj).__name__}, not tensors")


def _put(out: Dict[str, Any], name: str, t) -> None:
    if name in out:
        raise TypeError(f"[TS1805] two entries give the same name {name!r}")
    out[name] = t


def _flatten_for_child(obj, prefix: str = "", *, scalars: bool = False) -> Dict[str, Any]:
    """Nested dicts, lists and tuples of tensors as one flat dict with dotted names (list positions
    are their index). Keys may hold dots (a state dict's "0.weight" stays as it is); two paths that
    give the same name, and anything that is not a tensor, are refused. ``scalars`` lets plain values
    (kept by ``_structure_of``, not here) and int dict keys through."""
    import torch
    out: Dict[str, Any] = {}
    if isinstance(obj, torch.Tensor):
        out[prefix or "tensor"] = obj.detach().contiguous()
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if not _key_ok(k, scalars):
                raise TypeError(f"[TS1805] key {k!r} cannot be a safetensors name part")
            for n, t in _flatten_for_child(v, f"{prefix}.{k}" if prefix else str(k), scalars=scalars).items():
                _put(out, n, t)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            for n, t in _flatten_for_child(v, f"{prefix}.{i}" if prefix else str(i), scalars=scalars).items():
                _put(out, n, t)
    elif scalars and isinstance(obj, _SCALARS):
        pass
    else:
        raise TypeError(f"[TS1805] {prefix or 'the file'} holds a {type(obj).__name__}, not tensors")
    return out


def _in_pickle_order(tensors: Dict[str, Any], meta: Mapping[str, str]) -> Dict[str, Any]:
    """The tensors in the order the pickle held them (a dict's insertion order, list positions), read from
    the structure the child recorded; the safetensors file in between keeps them sorted by name."""
    try:
        tree = json.loads(meta.get("truestar.structure", "null"))
    except (ValueError, RecursionError):
        return tensors
    names: List[str] = []
    stack = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, list) or len(node) != 2:
            continue
        kind, body = node
        if kind == "t" and isinstance(body, str):
            names.append(body)
        elif kind in ("l", "u") and isinstance(body, list):
            stack.extend(reversed(body))
        elif kind == "d" and isinstance(body, list):
            stack.extend(reversed([kv[1] for kv in body if isinstance(kv, list) and len(kv) == 2]))
    if sorted(names) != sorted(tensors):
        return tensors
    return {n: tensors[n] for n in names}


def _load_pickle_in_child(path: str, timeout: float, scalars: bool = False) -> Tuple[Dict[str, Any], "LoadCheck"]:
    """Read a pickle in an isolated child (``python -I``: no working folder, PYTHON* variables or user
    site on its path; a fresh temporary working folder). The parent reads only the safetensors file the
    child writes, and checks the loaded tensors against an independent read of that file."""
    from .safetensors import load_file
    d = tempfile.mkdtemp(prefix="truestar_unpickle_")
    out = os.path.join(d, "converted.safetensors")
    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    here = {"", ".", os.path.abspath(os.getcwd())}
    paths = [src] + [p for p in sys.path if p and os.path.abspath(p) not in here and p != src]
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _CHILD, os.path.abspath(path), out, json.dumps(paths),
                            "1" if scalars else "0"],
                           cwd=d, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0 or not os.path.isfile(out):
            tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
            text = (p.stderr or "") + (p.stdout or "")
            if "Weights only load failed" in text or ("UnpicklingError" in text and "truncated" not in text):
                why = "the restricted unpickler refused it (it asks for more than tensors)"
            elif any(w in text for w in ("EOFError", "truncated", "Ran out of input", "corrupt", "unexpected EOF",
                                         "PytorchStreamReader failed", "invalid load key")):
                why = "it is truncated or corrupt"
            elif "not tensors" in text or "safetensors name part" in text or "same name" in text:
                why = "it holds something other than tensors"
            else:
                why = f"the reader failed (child process exit {p.returncode})"
            raise SafeLoadError(CODE_PICKLE, f"{path}: this pickle was not loaded: {why}", tail)
        tensors = {k: v.clone() for k, v in load_file(out, mmap=False).items()}
        chk = check_safetensors(out, tensors, allow_nonfinite=True)
        chk.files = {}
        from .safetensors_np import read_header
        chk.__dict__["_metadata"] = read_header(out)[1]
        return tensors, chk
    finally:
        for name in os.listdir(d):
            try:
                os.remove(os.path.join(d, name))
            except OSError:
                pass
        try:
            os.rmdir(d)
        except OSError:
            pass


def _npy_members(path: str, fmt: str) -> Dict[str, np.ndarray]:
    """The data bytes of each array of a .npy or .npz file, found by parsing the .npy header (format
    versions 1 to 3) by hand: little endian C order only; other members are left out."""
    import ast
    import zipfile

    def body(buf: bytes):
        if buf[:6] != b"\x93NUMPY":
            return None
        major = buf[6]
        if major == 1:
            n, start = int.from_bytes(buf[8:10], "little"), 10
        else:
            n, start = int.from_bytes(buf[8:12], "little"), 12
        try:
            head = ast.literal_eval(buf[start:start + n].decode("latin1"))
        except (ValueError, SyntaxError):
            return None
        if head.get("fortran_order") or str(head.get("descr", "")).startswith(">") or "O" in str(head.get("descr")):
            return None
        return np.frombuffer(buf[start + n:], dtype=np.uint8)

    out: Dict[str, np.ndarray] = {}
    if fmt == "npy":
        with open(path, "rb") as f:
            b = body(f.read())
        if b is not None:
            out["array"] = b
        return out
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith(".npy"):
                b = body(z.read(name))
                if b is not None:
                    out[name[:-4]] = b
    return out


def load_tensors(path: str, *, device="cpu", allow_pickle: bool = False, check: bool = True,
                 allow_nonfinite: bool = False, timeout: float = 600.0, scalars: bool = False,
                 expect_sha256: Optional[str] = None) -> LoadedTensors:
    """Every tensor of a file, through a format that holds only data, checked in float64 after the load.

    Args:
        path: a ``.safetensors``, ``.npy`` or ``.npz`` file (the format is read from the bytes, not the
            name); a pickle file only with ``allow_pickle``.
        device: keyword, where the tensors go, default "cpu".
        allow_pickle: keyword, True reads a pickle file you trust with ``torch.load(weights_only=True)``
            in a separate process (see the module docstring); default False refuses it with TS1980.
        check: keyword, the float64 check after the load (TS1982, TS1983); default True.
        allow_nonfinite: keyword, True keeps tensors with NaN or infinity; default False refuses them.
        timeout: keyword, seconds the opted in pickle reader may take, default 600.
        scalars: keyword, True lets an opted in pickle hold plain values (bool, int, float, str, None)
            and int dict keys next to its tensors, as an optimizer state dict does; they are kept in the
            ``truestar.structure`` metadata (``load_structured`` puts them back). Default False refuses them.
        expect_sha256: keyword, the sha256 the file had when it was written; a file whose bytes differ
            now is refused with TS1985 before anything is parsed. Default None skips it.
    Returns:
        a LoadedTensors: a dict name -> tensor (a ``.npy`` file gives the one name "array"; nested
        pickled containers give dotted names, list positions as their index), with ``check`` and
        ``format``.
    Raises:
        SafeLoadError: TS1980 for a pickle file without ``allow_pickle``; TS1984 for a format that is
            not one of these or a pickle that holds something other than tensors; TS1982 and TS1983
            from the check; TS1985 when the file's sha256 is not ``expect_sha256``.
        OSError: the file cannot be read.
    Example:
        import os
        import tempfile

        import torch
        from truestar.interop import safeload
        from truestar.interop.safetensors import save_file

        d = tempfile.mkdtemp()
        save_file({"a": torch.ones(3)}, os.path.join(d, "ok.safetensors"))
        t = safeload.load_tensors(os.path.join(d, "ok.safetensors"))
        assert torch.equal(t["a"], torch.ones(3)) and t.check.values == 3 and t.format == "safetensors"

        torch.save({"a": torch.ones(3)}, os.path.join(d, "old.pt"))
        try:
            safeload.load_tensors(os.path.join(d, "old.pt"))
        except safeload.SafeLoadError as e:
            assert e.code == "TS1980"
        else:
            raise AssertionError("a pickle must be refused by default")
    """
    import torch

    path = os.fspath(path)
    if expect_sha256 is not None:
        got = _sha256(path)
        if got != expect_sha256:
            raise SafeLoadError(CODE_FILE_CHANGED, f"{path} changed after it was written: its sha256 is not the "
                                                   f"recorded one, nothing was loaded",
                                [f"recorded {expect_sha256}", f"now      {got}"])
    fmt = sniff(path)
    chk: Optional[LoadCheck] = None
    meta: Dict[str, str] = {}
    if fmt == "broken_safetensors":
        from .safetensors_np import SafetensorsError, read_header
        try:
            read_header(path)
            problem = "the header could not be read"
        except (SafetensorsError, ValueError, OSError) as e:
            problem = str(e).splitlines()[0][:300]
        raise SafeLoadError(CODE_FORMAT, f"{path}: a safetensors file with a broken header (not a pickle)", [problem])
    if fmt == "safetensors":
        from .safetensors import load_file
        from .safetensors_np import read_header
        meta = read_header(path)[1]
        tensors = load_file(path, device="cpu", mmap=False)
        if check:
            chk = check_safetensors(path, tensors, allow_nonfinite=allow_nonfinite)
    elif fmt in ("npy", "npz"):
        t0 = time.perf_counter()
        try:
            z = np.load(path, allow_pickle=False)
            arrays = {"array": z} if fmt == "npy" else {k: z[k] for k in z.files}
            # a big endian array is read in this machine's order (the bytes check below then skips it)
            arrays = {k: (v.astype(v.dtype.newbyteorder("=")) if v.dtype.byteorder == ">" else v)
                      for k, v in arrays.items()}
            tensors = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in arrays.items()}
        except ValueError as e:
            if "allow_pickle" in str(e):
                raise SafeLoadError(CODE_PICKLE, f"{path} holds pickled object arrays; Truestar does not unpickle "
                                                 f"files by default", [str(e)[:200]]) from None
            raise SafeLoadError(CODE_FORMAT, f"{path}: the arrays cannot be read as tensors", [str(e)[:200]]) from None
        except (TypeError, OSError, EOFError) as e:
            raise SafeLoadError(CODE_FORMAT, f"{path}: the arrays cannot be read as tensors",
                                [f"{type(e).__name__}: {e}"[:200]]) from None
        if check:
            chk = LoadCheck(files={path: _sha256(path)})
            raw = _npy_members(path, fmt)
            for k, v in arrays.items():
                # independent: the member's bytes after its .npy header, read with zipfile and plain I/O
                ref = raw.get(k)
                got = tensors[k]
                if v.dtype.kind in "fc":   # every layout: non finite values are counted before any skip
                    n_bad = int((~torch.isfinite(got)).sum())
                    if n_bad:
                        chk.nonfinite.append(f"{k}: {n_bad} of {v.size} values are NaN or infinite")
                if ref is None or ref.size != got.numel() * got.element_size():
                    chk.skipped.append(k)          # Fortran order or a layout this decoder does not take
                    continue
                if not np.array_equal(_torch_bytes(got), ref):
                    raise SafeLoadError(CODE_CHANGED, f"{path}: {k} differs from its stored bytes after the load", [])
                chk.checked += 1
                chk.values += int(v.size)
            chk.seconds = time.perf_counter() - t0
            if chk.nonfinite and not allow_nonfinite:
                raise SafeLoadError(CODE_NONFINITE, f"{path} holds NaN or infinity:", chk.nonfinite)
    elif fmt in ("pickle", "torch_zip"):
        if not allow_pickle:
            raise _pickle_refusal(path, "torch.save zip" if fmt == "torch_zip" else "pickle stream")
        if _torch_version() < FIXED_TORCH:
            warnings.warn(f"{CODE_OLD_TORCH} torch {torch.__version__} is older than 2.10, whose weights_only "
                          f"unpickler has a known memory corruption bug (CVE-2026-24747); {path} is read in a "
                          f"separate process, but upgrade torch before reading files you did not write",
                          stacklevel=2)
        tensors, chk = _load_pickle_in_child(path, timeout, scalars)
        meta = chk.__dict__.pop("_metadata", {})
        tensors = _in_pickle_order(tensors, meta)
        chk.files = {path: _sha256(path)}
        if not check:
            chk = None
        elif chk.nonfinite and not allow_nonfinite:
            raise SafeLoadError(CODE_NONFINITE, f"{path} holds NaN or infinity:", chk.nonfinite)
    else:
        raise SafeLoadError(CODE_FORMAT, f"{path}: not a safetensors, .npy or .npz file (first bytes are not "
                                         f"any of those formats)", [])
    if str(device) != "cpu":
        tensors = {k: v.to(device) for k, v in tensors.items()}
    out = LoadedTensors(tensors, chk, fmt)
    out.metadata = dict(meta)
    return out


def unflatten(flat: Mapping[str, Any]) -> Any:
    """Dotted names back into nested containers: a level whose keys are 0, 1, ... n-1 becomes a list.

    Args:
        flat: a mapping dotted name -> value, as ``load_tensors`` returns.
    Returns:
        the nested dicts and lists; a single name "tensor" or "array" returns that value alone.
    Example:
        from truestar.interop.safeload import unflatten

        assert unflatten({"0.0": 1, "0.1": 2, "1.0": 3}) == [[1, 2], [3]]
        assert unflatten({"x": 1, "y.0": 2}) == {"x": 1, "y": [2]}
        assert unflatten({"tensor": 7}) == 7
    """
    if set(flat) in ({"tensor"}, {"array"}):
        return next(iter(flat.values()))
    tree: Dict[str, Any] = {}
    for name in flat:
        node = tree
        *parts, leaf = name.split(".")
        for p in parts:
            node = node.setdefault(p, {})
        node[leaf] = flat[name]

    def fix(n):
        if not isinstance(n, dict):
            return n
        n = {k: fix(v) for k, v in n.items()}
        if n and all(k.isdigit() for k in n) and sorted(int(k) for k in n) == list(range(len(n))):
            return [n[str(i)] for i in range(len(n))]
        return n
    return fix(tree)


def load_structured(path: str, *, allow_pickle: bool = False, scalars: bool = False,
                    allow_nonfinite: bool = False, expect_sha256: Optional[str] = None) -> Any:
    """A file of nested tensors (inputs of ``truestar run``, ``truestar conform``, prefix check dumps):
    ``load_tensors`` then ``unflatten``.

    Args:
        path: the file, a str.
        allow_pickle: keyword, see ``load_tensors``; default False.
        scalars: keyword, see ``load_tensors``; default False.
        allow_nonfinite: keyword, see ``load_tensors``; default False.
        expect_sha256: keyword, see ``load_tensors``; default None.
    A file written by ``save_structured`` carries its exact structure in the metadata (key
    ``truestar.structure``), so dict keys with dots and lists come back as they were written; other files
    are rebuilt from their dotted names (``unflatten``).

    Returns:
        the nested lists, dicts and tensors.
    Raises:
        SafeLoadError: as ``load_tensors``.
    """
    t = load_tensors(path, allow_pickle=allow_pickle, scalars=scalars, allow_nonfinite=allow_nonfinite,
                     expect_sha256=expect_sha256)
    tree = None
    if "truestar.structure" in t.metadata:
        try:
            tree = json.loads(t.metadata["truestar.structure"])
        except (ValueError, RecursionError) as e:
            raise SafeLoadError(CODE_FORMAT, f"{path}: its truestar.structure metadata is not JSON",
                                [str(e)[:200]]) from None
    if tree is None:
        return unflatten(t)
    return _build_structure(tree, t, path)


def _build_structure(tree, t: Mapping[str, Any], path: str) -> Any:
    """The nesting a file's truestar.structure metadata describes, checked: well formed, at most 200
    levels, every tensor referenced exactly once. SafeLoadError TS1984 otherwise."""
    used: List[str] = []

    def build(node, depth=0):
        if depth > 200:
            raise SafeLoadError(CODE_FORMAT, f"{path}: its truestar.structure metadata nests too deep", [])
        if not isinstance(node, list) or len(node) != 2 or node[0] not in ("t", "l", "u", "d", "s"):
            raise SafeLoadError(CODE_FORMAT, f"{path}: its truestar.structure metadata is malformed", [repr(node)[:120]])
        kind, body = node
        if kind == "s":
            if not isinstance(body, _SCALARS):
                raise SafeLoadError(CODE_FORMAT, f"{path}: its truestar.structure metadata is malformed",
                                    [repr(node)[:120]])
            return body
        if kind == "t":
            if not isinstance(body, str) or body not in t:
                raise SafeLoadError(CODE_FORMAT, f"{path}: the structure names a tensor the file does not hold",
                                    [repr(body)[:120]])
            used.append(body)
            return t[body]
        if not isinstance(body, list):
            raise SafeLoadError(CODE_FORMAT, f"{path}: its truestar.structure metadata is malformed",
                                [repr(node)[:120]])
        if kind in ("l", "u"):
            items = [build(x, depth + 1) for x in body]
            return tuple(items) if kind == "u" else items
        if not all(isinstance(kv, list) and len(kv) == 2 and _key_ok(kv[0], True) for kv in body):
            raise SafeLoadError(CODE_FORMAT, f"{path}: its truestar.structure metadata is malformed", [])
        return {k: build(v, depth + 1) for k, v in body}
    out = build(tree)
    twice = sorted({n for n in used if used.count(n) > 1})
    unused = sorted(set(t) - set(used))
    if twice or unused:
        raise SafeLoadError(CODE_FORMAT, f"{path}: its structure does not cover every tensor exactly once",
                            [f"not referenced: {n}" for n in unused] + [f"referenced twice: {n}" for n in twice])
    return out


def save_structured(obj: Any, path: str, *, scalars: bool = False) -> str:
    """Write nested dicts, lists and tuples of tensors as one safetensors file (``load_structured`` reads it).

    Args:
        obj: a tensor or nested containers of tensors.
        path: the file to write, a str.
        scalars: keyword, True also keeps plain values (bool, int, float, str, None) and int dict keys,
            in the ``truestar.structure`` metadata, so an optimizer state dict round trips; default False
            refuses them (TS1805).
    Returns:
        path.
    Example:
        import os
        import tempfile

        import torch
        from truestar.interop import safeload

        p = os.path.join(tempfile.mkdtemp(), "inputs.safetensors")
        safeload.save_structured([torch.ones(2), torch.zeros(1)], p)
        back = safeload.load_structured(p)
        assert isinstance(back, list) and torch.equal(back[0], torch.ones(2))
    """
    import torch

    from .safetensors import save_file
    flat: Dict[str, Any] = {}

    def walk(o):
        if isinstance(o, torch.Tensor):
            name = str(len(flat))   # positional names: any dict key, dots included, stays in the structure
            flat[name] = o.detach().contiguous()
            return ["t", name]
        if isinstance(o, Mapping):
            if not all(isinstance(k, str) or _key_ok(k, scalars) for k in o):
                raise TypeError("[TS1805] save_structured: dict keys must be str")
            return ["d", [[k, walk(v)] for k, v in o.items()]]
        if isinstance(o, (list, tuple)):
            return ["u" if isinstance(o, tuple) else "l", [walk(v) for v in o]]
        if scalars and isinstance(o, _SCALARS):
            return ["s", o]
        raise TypeError(f"[TS1805] save_structured: a {type(o).__name__} is not a tensor or a container of tensors")
    tree = walk(obj)
    return save_file(flat, path, metadata={"truestar.structure": json.dumps(tree, separators=(",", ":"))})


def convert(src: str, dst: str, *, allow_pickle: bool = False) -> Dict[str, Any]:
    """Convert a weights or inputs file to safetensors (``truestar convert-weights``), checked twice:
    the source load and the written file, both against float64 reads.

    Args:
        src: the source file (safetensors, .npy, .npz, or a pickle with ``allow_pickle``).
        dst: the safetensors file to write.
        allow_pickle: keyword, see ``load_tensors``; default False.
    Returns:
        a dict: "tensors", "values", "source_sha256", "sha256" of the written file, "nonfinite".
    Raises:
        SafeLoadError: as ``load_tensors``.
    """
    from .safetensors import save_file
    t = load_tensors(src, allow_pickle=allow_pickle, allow_nonfinite=True)
    meta = {"truestar.converted_from": t.format}
    if "truestar.structure" in t.metadata:   # nesting, tuples and dotted keys survive the conversion
        try:
            tree = json.loads(t.metadata["truestar.structure"])
        except (ValueError, RecursionError) as e:
            raise SafeLoadError(CODE_FORMAT, f"{src}: its truestar.structure metadata is not JSON; nothing "
                                             f"was written", [str(e)[:200]]) from None
        _build_structure(tree, t, src)        # checked before anything is written (TS1984)
        meta["truestar.structure"] = t.metadata["truestar.structure"]
    save_file(dict(t), dst, metadata=meta)
    back = check_safetensors(dst, t, allow_nonfinite=True)
    return {"tensors": len(t), "values": back.values, "source_sha256": t.check.files.get(os.fspath(src)) if t.check else None,
            "sha256": back.files[os.fspath(dst)], "nonfinite": back.nonfinite}


def main(argv=None) -> int:
    """``truestar convert-weights SRC DST [--allow-pickle]``: exit 0 written, 2 refused.

    Args:
        argv: the arguments after the command name, a list of str, default None (sys.argv).
    Returns:
        the exit code.
    """
    import argparse
    ap = argparse.ArgumentParser(prog="truestar convert-weights",
                                 description="convert a weights file to safetensors, checked in float64")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--allow-pickle", action="store_true",
                    help="read a pickle file (.pt, .bin) you trust, in a separate process")
    a = ap.parse_args(argv)
    try:
        r = convert(a.src, a.dst, allow_pickle=a.allow_pickle)
    except SafeLoadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=1))
    return 0


__all__ = ["CODE_FILE_CHANGED", "SafeLoadError", "LoadCheck", "LoadedTensors", "sniff", "check_safetensors", "load_tensors",
           "unflatten", "load_structured", "save_structured", "convert", "PICKLE_SUFFIXES"]
