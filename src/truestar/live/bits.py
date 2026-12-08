"""Bit level views, comparisons and digests of output trees (docs/LIVE.md).

Author: Sharven Rane, 2026-12-06.

A live check compares two executions of the same computation. Everything here works on the raw
bits of each value, never on its numeric value: ``-0.0`` and ``+0.0`` differ, two NaNs with other
payloads differ, and a NaN equals itself when its bits do. A tree is a tensor or array, a number, a
string, bytes, None, or a dict, list, tuple or dataclass of those; dict keys are visited in sorted
order so two equal trees always give the same leaf order.
"""

from __future__ import annotations

import dataclasses
import hashlib
import struct
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np

from ..codes import CodedError

_INT_OF_SIZE = {1: "int8", 2: "int16", 4: "int32", 8: "int64"}
_P = (1 << 31) - 1          # the prime of device_digest
_KEYS = ((48271, 11), (69621, 101))   # (multiplier, offset) of the two position keys


class LiveTreeError(CodedError, TypeError):
    """TS2303: a value in an output or input tree is of a kind the live check cannot compare by bits.

    Args:
        The arguments are those of TypeError: the message, naming the value it cannot compare.
    """

    code = "TS2303"


def _is_torch(x) -> bool:
    t = type(x)
    return t.__module__.startswith("torch") and hasattr(x, "untyped_storage")


def leaves(tree, path: str = "") -> Iterator[Tuple[str, Any]]:
    """Every leaf of a tree with its path, in a fixed order.

    Args:
        tree: a tensor, an array, a number, a str, bytes, None, or a dict, list, tuple or dataclass of
            those (nested to any depth).
        path: prefix of the paths (default "").
    Returns:
        an iterator of (path, leaf) pairs; dict keys in sorted order.
    Raises:
        TS2303: a leaf of another kind.
    Example:
        from truestar.live import leaves

        print([p for p, _ in leaves({"b": 1, "a": [2.0, None]})])
    """
    if tree is None or isinstance(tree, (bool, int, float, complex, str, bytes, np.ndarray, np.generic)):
        yield path, tree
    elif _is_torch(tree):
        yield path, tree
    elif isinstance(tree, dict):
        for k in sorted(tree, key=lambda k: (type(k).__name__, str(k))):
            yield from leaves(tree[k], f"{path}/{k}")
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            yield from leaves(v, f"{path}[{i}]")
    elif dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        for f in dataclasses.fields(tree):
            yield from leaves(getattr(tree, f.name), f"{path}.{f.name}")
    else:
        raise LiveTreeError(f"[TS2303] {path or 'the value'} is a {type(tree).__name__}; a live check compares "
                            "tensors, arrays, numbers, str, bytes, None and dicts, lists, tuples or "
                            "dataclasses of them")


def _scalar_bytes(x) -> Tuple[str, bytes]:
    if x is None:
        return "none", b""
    if isinstance(x, bool):
        return "bool", b"\x01" if x else b"\x00"
    if isinstance(x, int):
        return "int", str(x).encode()
    if isinstance(x, float):
        return "float", struct.pack("<d", x)
    if isinstance(x, complex):
        return "complex", struct.pack("<dd", x.real, x.imag)
    if isinstance(x, str):
        return "str", x.encode("utf-8")
    if isinstance(x, bytes):
        return "bytes", x
    raise LiveTreeError(f"[TS2303] cannot take the bits of a {type(x).__name__}")


def host_bytes(x) -> Tuple[str, Tuple[int, ...], bytes]:
    """(dtype name, shape, raw little endian bytes in row major order) of one leaf.

    Args:
        x: a leaf of a tree (see :func:`leaves`).
    Returns:
        a tuple (dtype, shape, bytes); a tensor on a device is copied to the host first.
    Example:
        import numpy as np
        from truestar.live import host_bytes

        print(host_bytes(np.float32([1.0, -0.0])))
    """
    if _is_torch(x):
        t = x.detach()
        if t.is_conj():
            t = t.resolve_conj()
        t = t.contiguous().cpu()
        n = t.element_size()
        raw = t.view(getattr(__import__("torch"), _INT_OF_SIZE[n])).numpy().tobytes() if t.numel() else b""
        if t.dtype == __import__("torch").bool:
            raw = t.numpy().astype(np.uint8).tobytes()
        return str(t.dtype).replace("torch.", ""), tuple(t.shape), raw
    if isinstance(x, (np.ndarray, np.generic)):
        a = np.ascontiguousarray(x)
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        return a.dtype.name, tuple(a.shape), a.tobytes()
    kind, raw = _scalar_bytes(x)
    return kind, (), raw


def seal(tree) -> str:
    """sha256 over every leaf's path, dtype, shape and raw bits: equal trees, equal seals.

    Args:
        tree: an output or input tree (see :func:`leaves`).
    Returns:
        the hex digest, a str of 64 characters.
    Raises:
        TS2303: a leaf of a kind with no defined bits.
    Example:
        import numpy as np
        from truestar.live import seal

        assert seal(np.float32([0.0])) != seal(np.float32([-0.0]))
        print(seal({"loss": np.float32(1.5)})[:16])
    """
    h = hashlib.sha256()
    for p, x in leaves(tree):
        dt, shape, raw = host_bytes(x)
        h.update(f"{p}|{dt}|{shape}|{len(raw)}|".encode())
        h.update(raw)
    return h.hexdigest()


def _bitview(t):
    import torch

    if t.dtype == torch.bool:
        return t.to(torch.uint8)
    if t.is_conj():
        t = t.resolve_conj()
    t = t.contiguous()
    return t.view(getattr(torch, _INT_OF_SIZE[t.element_size()])) if t.numel() else t.reshape(-1).to(torch.int8)


@dataclasses.dataclass(frozen=True)
class BitDifference:
    """Where two trees first differ in their bits.

    Args:
        path: the leaf path (see :func:`leaves`); "" for a bare tensor.
        what: "structure", "dtype", "shape", "device kind" or "bits".
        index: for "bits", the row major index of the first differing element, else None.
        count: for "bits", how many elements differ, else None.
        a: a short text of the first tree's value there.
        b: the same for the second tree.
    """

    path: str
    what: str
    index: Optional[int] = None
    count: Optional[int] = None
    a: str = ""
    b: str = ""

    def text(self) -> str:
        """One line description of the difference."""
        where = self.path or "the output"
        if self.what == "bits":
            return (f"{where}: {self.count} element(s) differ, first at flat index {self.index} "
                    f"(bits {self.a} against {self.b})")
        return f"{where}: {self.what} differs ({self.a} against {self.b})"


def _hexbits(arr_int, i) -> str:
    v = int(arr_int.reshape(-1)[i])
    n = arr_int.dtype.itemsize if hasattr(arr_int.dtype, "itemsize") else arr_int.element_size()
    return f"0x{v & ((1 << (8 * n)) - 1):0{2 * n}x}"


def compare(a, b) -> Optional[BitDifference]:
    """The first bit difference between two trees, or None when every leaf has the same bits.

    Tensors on the same device are compared there (no host copy); tensors on two devices are
    compared after copying the second to the first's device, which moves bits unchanged.

    Args:
        a: the first tree.
        b: the second tree.
    Returns:
        None, or a :class:`BitDifference` for the first leaf (in :func:`leaves` order) that differs.
    Raises:
        TS2303: a leaf of a kind with no defined bits.
    Example:
        import torch
        from truestar.live import compare

        assert compare(torch.ones(3), torch.ones(3)) is None
        print(compare(torch.zeros(3), -torch.zeros(3)).text())
    """
    la, lb = list(leaves(a)), list(leaves(b))
    if [p for p, _ in la] != [p for p, _ in lb]:
        pa, pb = [p for p, _ in la], [p for p, _ in lb]
        k = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), min(len(pa), len(pb)))
        return BitDifference(pa[k] if k < len(pa) else (pb[k] if k < len(pb) else ""), "structure",
                             a=f"{len(pa)} leaves", b=f"{len(pb)} leaves")
    for (p, x), (_, y) in zip(la, lb):
        d = _compare_leaf(p, x, y)
        if d is not None:
            return d
    return None


def _compare_leaf(p, x, y) -> Optional[BitDifference]:
    tx, ty = _is_torch(x), _is_torch(y)
    if tx and ty:
        import torch

        if x.dtype != y.dtype:
            return BitDifference(p, "dtype", a=str(x.dtype), b=str(y.dtype))
        if tuple(x.shape) != tuple(y.shape):
            return BitDifference(p, "shape", a=str(tuple(x.shape)), b=str(tuple(y.shape)))
        xv = _bitview(x.detach())
        yv = _bitview(y.detach().to(x.device))
        if torch.equal(xv, yv):
            return None
        ne = (xv != yv).reshape(-1)
        idx = int(torch.nonzero(ne)[0, 0])
        return BitDifference(p, "bits", idx, int(ne.sum()), _hexbits(xv.cpu(), idx), _hexbits(yv.cpu(), idx))
    if tx != ty:
        return BitDifference(p, "device kind", a=type(x).__name__, b=type(y).__name__)
    dx, sx, rx = host_bytes(x)
    dy, sy, ry = host_bytes(y)
    if dx != dy:
        return BitDifference(p, "dtype", a=dx, b=dy)
    if sx != sy:
        return BitDifference(p, "shape", a=str(sx), b=str(sy))
    if rx == ry:
        return None
    if isinstance(x, (np.ndarray, np.generic)):
        n = np.asarray(x).dtype.itemsize
        it = np.dtype(_INT_OF_SIZE.get(n, "uint8"))
        xa = np.frombuffer(rx, it) if n in _INT_OF_SIZE else np.frombuffer(rx, np.uint8)
        ya = np.frombuffer(ry, it) if n in _INT_OF_SIZE else np.frombuffer(ry, np.uint8)
        ne = xa != ya
        idx = int(np.flatnonzero(ne)[0])
        return BitDifference(p, "bits", idx, int(ne.sum()), _hexbits(xa, idx), _hexbits(ya, idx))
    return BitDifference(p, "bits", 0, 1, repr(x)[:40], repr(y)[:40])


def device_digest(t):
    """A digest of a tensor's bits computed with integer ops on the tensor's own device.

    The bits are read as 16 bit halfwords h_i (bytes padded with a zero to an even count). For two
    keys k_i = 1 + ((m * i + c) mod (p - 1)), p = 2**31 - 1, the digest holds sum_i h_i k_i mod p,
    plus the element count. Integer sums do not depend on the order, so equal bits give an equal
    digest on every device and vendor, and only 24 bytes leave the device. A change confined to one
    halfword is always seen: h_i changes by a nonzero amount below 2**16 < p, and k_i lies in
    [1, p - 1], a unit modulo the prime p. For changes spread over many halfwords the digest is a
    checksum, not a proof; the in process comparison (:func:`compare`) reads every bit.

    Args:
        t: a torch tensor on any device, fewer than 2**31 - 1 halfwords.
    Returns:
        an int64 tensor [s1, s2, numel] on t's device.
    Raises:
        TS2303: a tensor of 2**31 - 1 halfwords or more.
    Example:
        import torch
        from truestar.live import device_digest

        a = torch.arange(10, dtype=torch.float32)
        b = a.clone(); b.view(torch.int32)[3] ^= 1
        assert not torch.equal(device_digest(a), device_digest(b))
        print(device_digest(a).tolist())
    """
    import torch

    x = t.detach()
    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    if x.is_conj():
        x = x.resolve_conj()
    x = x.contiguous().reshape(-1)
    by = x.view(torch.uint8) if x.numel() else torch.zeros(0, dtype=torch.uint8, device=x.device)
    if by.numel() % 2:
        by = torch.cat([by, torch.zeros(1, dtype=torch.uint8, device=by.device)])
    if by.numel() // 2 >= _P:
        raise LiveTreeError("[TS2303] device_digest takes fewer than 2**31 - 1 halfwords")
    b2 = by.reshape(-1, 2).to(torch.int64)
    h = b2[:, 0] | (b2[:, 1] << 8)
    i = torch.arange(h.numel(), dtype=torch.int64, device=h.device)
    out = []
    for m, c in _KEYS:
        k = 1 + (m * i + c) % (_P - 1)
        # h * k < 2**47; (h * k) mod p < 2**31, and fewer than 2**31 of them sum below 2**62
        out.append(((h * k) % _P).sum() % _P)
    out.append(torch.tensor(x.numel(), dtype=torch.int64, device=h.device))
    return torch.stack(out)
