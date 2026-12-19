"""Data sources: anything with ``len(source)`` and ``source[i]``.

A source may also have ``get_batch(indices)`` (a whole batch in one vectorized read, used when no
per sample transform is set) and ``fingerprint()`` (a short string that changes when the data
changes; a saved loader position records it and a resume onto other data is refused). Every source
here is picklable, so it can be sent to worker processes; file handles are reopened per process.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from .collate import _empty, in_slot
from .errors import raise_


def _as_numpy(a: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(a, torch.Tensor):
            return a.detach().cpu().numpy()
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(a)


def _check_index(i: int, n: int) -> int:
    i = int(i)
    if not -n <= i < n:
        raise_("TS1381", f"index {i} is out of range for a source of {n} samples")
    return i % n if n else i


class ArraySource:
    """In memory arrays (numpy or torch) of the same length; sample ``i`` is ``(a[i], b[i], ...)``,
    or ``a[i]`` for one array.

    Args:
        arrays: one or more numpy arrays or torch tensors of the same length.
    Raises:
        TS1381: when no array is given or the lengths differ.
    Example:
        import numpy as np
        from truestar.data import ArraySource

        src = ArraySource(np.arange(6).reshape(3, 2), np.array([10, 11, 12]))
        assert len(src) == 3
        x, y = src[1]
        assert x.tolist() == [2, 3] and y == 11
        print(src[2])
    """

    def __init__(self, *arrays: Any):
        if not arrays:
            raise_("TS1381", "ArraySource needs at least one array")
        self.arrays = [_as_numpy(a) for a in arrays]
        lens = [len(a) for a in self.arrays]
        if len(set(lens)) != 1:
            raise_("TS1381", f"the arrays have different lengths {lens}")

    def __len__(self) -> int:
        return len(self.arrays[0])

    def _pack(self, parts):
        return parts[0] if len(parts) == 1 else tuple(parts)

    def __getitem__(self, i: int):
        i = _check_index(i, len(self))
        return self._pack([a[i] for a in self.arrays])

    def get_batch(self, indices: np.ndarray):
        """Read the samples at ``indices`` in one step.

        Args:
            indices: integer positions of the samples, in the order wanted.
        Returns:
            A contiguous numpy array ``a[indices]``, or a tuple of them for several arrays.
        """
        idx = np.asarray(indices, dtype=np.int64)
        n = len(self)
        if not in_slot() or idx.ndim != 1 or not len(idx) or idx.min() < -n or idx.max() >= n:
            return self._pack([np.ascontiguousarray(a[idx]) for a in self.arrays])
        # inside a worker filling a slot: gathered straight into the slot (see
        # collate.set_allocator); indices are in range, so "wrap" is plain indexing without numpy's
        # buffered copy for mode="raise"
        parts = []
        for a in self.arrays:
            out = _empty((len(idx),) + a.shape[1:], a.dtype)
            np.take(a, idx, axis=0, out=out, mode="wrap")
            parts.append(out)
        return self._pack(parts)

    def fingerprint(self) -> str:
        """A short hash of the layout of the arrays, not their contents.

        Returns:
            16 hex characters, from the dtype and shape of every array.
        """
        h = hashlib.sha256()
        for a in self.arrays:
            h.update(f"{a.dtype.str}{a.shape}".encode())
        return h.hexdigest()[:16]


class MemmapSource(ArraySource):
    """Arrays on disk read through numpy memory maps: ``.npy`` files (``MemmapSource("x.npy",
    "y.npy")``) or raw files given as ``(path, dtype, shape)``. Only the rows a batch needs are read.

    Args:
        files: paths of ``.npy`` files, or tuples ``(path, dtype, shape)`` for raw files.
        offset: byte offset where the data starts in a raw file (int, default 0).
    Raises:
        TS1381: when a file does not exist.
    Example:
        import os
        import tempfile

        import numpy as np
        from truestar.data import MemmapSource

        with tempfile.TemporaryDirectory() as d:
            np.save(os.path.join(d, "x.npy"), np.arange(8, dtype=np.float32).reshape(4, 2))
            np.save(os.path.join(d, "y.npy"), np.array([0, 1, 0, 1]))
            src = MemmapSource(os.path.join(d, "x.npy"), os.path.join(d, "y.npy"))
            x, y = src[3]
            assert len(src) == 4 and x.tolist() == [6.0, 7.0] and y == 1
            del src, x, y
        print("4 rows")
    """

    def __init__(self, *files: Any, offset: int = 0):
        self.files = []
        for f in files:
            if isinstance(f, (str, os.PathLike)):
                f = (os.fspath(f), None, None)
            path, dtype, shape = f
            if not os.path.exists(path):
                raise_("TS1381", f"memmap file {path} does not exist")
            self.files.append((path, None if dtype is None else np.dtype(dtype).str,
                               None if shape is None else tuple(int(s) for s in shape)))
        self.offset = int(offset)
        self._open()

    def _open(self) -> None:
        arrays = []
        for path, dtype, shape in self.files:
            if dtype is None:
                arrays.append(np.load(path, mmap_mode="r"))
            else:
                arrays.append(np.memmap(path, dtype=np.dtype(dtype), mode="r", offset=self.offset, shape=shape))
        ArraySource.__init__(self, *arrays)

    def __getstate__(self):
        return {"files": self.files, "offset": self.offset}

    def __setstate__(self, st):
        self.files, self.offset = st["files"], st["offset"]
        self._open()

    def fingerprint(self) -> str:
        """A short hash of the array layout and the size of every file.

        Returns:
            16 hex characters.
        """
        h = hashlib.sha256(ArraySource.fingerprint(self).encode())
        for path, _, _ in self.files:
            h.update(str(os.path.getsize(path)).encode())
        return h.hexdigest()[:16]


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


class FolderSource:
    """The files under ``root`` matching ``suffixes`` (all files when empty), in the byte order of
    their UTF-8 relative paths with ``/`` separators, which is the same on every OS. Sample ``i`` is
    ``reader(path)`` (the file's bytes by default); with ``labels=True`` it is ``(reader(path),
    label)`` where the label is the index of the file's top level folder among the sorted folders.

    Args:
        root: folder to scan (str).
        suffixes: file name endings to keep, case insensitive (default empty, every file).
        reader: function from a path to a sample (default reads the file's bytes).
        labels: whether a sample is ``(reader(path), label)`` with the label the index of the top level folder
            (default False).
    Raises:
        TS1381: when the folder does not exist, has no matching files, or ``labels`` is True and there are no sub
            folders.
    Example:
        import os
        import tempfile

        from truestar.data import FolderSource

        with tempfile.TemporaryDirectory() as d:
            for folder, name in [("cat", "a.txt"), ("cat", "b.txt"), ("dog", "c.txt")]:
                os.makedirs(os.path.join(d, folder), exist_ok=True)
                with open(os.path.join(d, folder, name), "w") as f:
                    f.write(name)
            src = FolderSource(d, suffixes=[".txt"], labels=True)
            samples = [src[i] for i in range(len(src))]
        assert samples == [(b"a.txt", 0), (b"b.txt", 0), (b"c.txt", 1)]
        print(samples)
    """

    def __init__(self, root: str, suffixes: Sequence[str] = (), reader: Callable[[str], Any] = _read_bytes,
                 labels: bool = False):
        root = os.path.abspath(os.fspath(root))
        if not os.path.isdir(root):
            raise_("TS1381", f"folder {root} does not exist")
        suf = tuple(s.lower() for s in suffixes)
        rel: List[str] = []
        for d, _, names in os.walk(root):
            for name in names:
                if suf and not name.lower().endswith(suf):
                    continue
                rel.append(os.path.relpath(os.path.join(d, name), root).replace(os.sep, "/"))
        if not rel:
            raise_("TS1381", f"folder {root} has no files" + (f" ending in {', '.join(suffixes)}" if suf else ""))
        rel.sort(key=lambda s: s.encode("utf-8"))
        self.root, self.files, self.reader, self.labels = root, rel, reader, labels
        self.classes: List[str] = []
        if labels:
            tops = sorted({r.split("/", 1)[0] for r in rel if "/" in r}, key=lambda s: s.encode("utf-8"))
            if not tops:
                raise_("TS1381", f"labels=True needs one sub folder per class under {root}")
            self.classes = tops
            self._label = {c: k for k, c in enumerate(tops)}

    def __len__(self) -> int:
        return len(self.files)

    def path(self, i: int) -> str:
        """The absolute path of sample ``i``'s file.

        Args:
            i: sample index; negative values count from the end.
        Returns:
            Path string under ``root``.
        Raises:
            TS1381: when ``i`` is out of range.
        """
        return os.path.join(self.root, *self.files[_check_index(i, len(self))].split("/"))

    def __getitem__(self, i: int):
        i = _check_index(i, len(self))
        x = self.reader(self.path(i))
        if self.labels:
            return x, np.int64(self._label[self.files[i].split("/", 1)[0]])
        return x

    def fingerprint(self) -> str:
        """A short hash of the file list.

        Returns:
            16 hex characters, from the sorted relative paths of the files.
        """
        h = hashlib.sha256()
        for r in self.files:
            h.update(r.encode("utf-8") + b"\0")
        return h.hexdigest()[:16]


class LinesSource:
    """One sample per line of a text file (UTF-8). ``parse`` maps the line (without its line
    ending) to a sample; ``JsonLinesSource`` parses each line as JSON. Line offsets are indexed once;
    a read seeks to the line, so the file is never held in memory.

    Args:
        path: text file (str, UTF-8).
        parse: function from a line without its ending to a sample (default None, the line as text).
        skip_empty: whether empty lines are skipped, a line holding only "\\r" counting as empty
            (default True).
    Raises:
        TS1381: when the file does not exist.
    Example:
        import os
        import tempfile

        from truestar.data import LinesSource

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "words.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("one\\ntwo\\n\\nthree\\n")
            with LinesSource(path, parse=str.upper) as src:
                assert len(src) == 3 and src[2] == "THREE"
                print([src[i] for i in range(len(src))])
    """

    CHUNK = 1 << 22

    def __init__(self, path: str, parse: Optional[Callable[[str], Any]] = None, skip_empty: bool = True):
        path = os.path.abspath(os.fspath(path))
        if not os.path.isfile(path):
            raise_("TS1381", f"text file {path} does not exist")
        self.path, self.parse, self.skip_empty = path, parse, skip_empty
        newlines, crs, pos = [], [], 0
        with open(path, "rb") as f:
            while True:
                buf = f.read(self.CHUNK)
                if not buf:
                    break
                b = np.frombuffer(buf, dtype=np.uint8)
                newlines.append(np.flatnonzero(b == 10).astype(np.int64) + pos)
                crs.append(np.flatnonzero(b == 13).astype(np.int64) + pos)
                pos += len(buf)
        nl = np.concatenate(newlines) if newlines else np.zeros(0, dtype=np.int64)
        s = np.concatenate([np.zeros(1, dtype=np.int64), nl + 1])
        e = np.concatenate([nl, np.asarray([pos], dtype=np.int64)])
        if s[-1] >= pos:            # no text after the last newline
            s, e = s[:-1], e[:-1]
        if skip_empty:              # empty lines, including a CRLF file's blank line (only "\r")
            cr = np.concatenate(crs) if crs else np.zeros(0, dtype=np.int64)
            only_cr = ((e - s) == 1) & np.isin(s, cr)
            keep = ((e - s) > 0) & ~only_cr
            s, e = s[keep], e[keep]
        self._starts, self._ends = s, e
        self._size = pos
        self._fh = None

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_fh"] = None
        return st

    def __len__(self) -> int:
        return len(self._starts)

    def _line(self, i: int) -> str:
        if self._fh is None:
            self._fh = open(self.path, "rb")
        s, e = int(self._starts[i]), int(self._ends[i])
        self._fh.seek(s)
        raw = self._fh.read(e - s)
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        return raw.decode("utf-8")

    def __getitem__(self, i: int):
        line = self._line(_check_index(i, len(self)))
        return self.parse(line) if self.parse is not None else line

    def fingerprint(self) -> str:
        """A short hash of the file size and the number of samples.

        Returns:
            16 hex characters.
        """
        return hashlib.sha256(f"{self._size}:{len(self)}".encode()).hexdigest()[:16]

    def close(self) -> None:
        """Close the open file handle; a later read opens it again. Windows cannot delete a file
        that is still open, so close (or use ``with``) before removing the file."""
        fh, self._fh = getattr(self, "_fh", None), None
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        self.close()


class JsonLinesSource(LinesSource):
    """A JSONL file: sample ``i`` is ``json.loads`` of line ``i``.

    Args:
        path: JSON lines file (str).
        skip_empty: whether empty lines are skipped (default True).
    Raises:
        TS1381: when the file does not exist.
    Example:
        import os
        import tempfile

        from truestar.data import JsonLinesSource

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rows.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"id": 0}\\n{"id": 1}\\n')
            with JsonLinesSource(path) as src:
                assert len(src) == 2 and src[1] == {"id": 1}
                print(src[0])
    """

    def __init__(self, path: str, skip_empty: bool = True):
        super().__init__(path, json.loads, skip_empty)


def fingerprint_of(source: Any) -> str:
    """A source's fingerprint when it has a ``fingerprint()`` method, else an empty string.

    Args:
        source: the data source.
    """
    fp = getattr(source, "fingerprint", None)
    return fp() if callable(fp) else ""


__all__ = ["ArraySource", "MemmapSource", "FolderSource", "LinesSource", "JsonLinesSource", "fingerprint_of"]
