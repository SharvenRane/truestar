"""A reader for GGUF files (the weight files of llama.cpp and Ollama), written for Truestar from the
public format description, and Truestar's own float64 dequantization of the common block formats.

The format (version 3, little endian; version 2 has the same layout): the magic bytes ``GGUF``, a
uint32 version, a uint64 tensor count, a uint64 metadata count, the metadata (a string key, a uint32
value type, the value), then one entry per tensor (a string name, a uint32 number of dimensions,
that many uint64 dimensions with the fastest varying first, a uint32 type id, a uint64 offset), then
the tensor data, which starts at the next multiple of ``general.alignment`` (32 when absent). A
string is a uint64 byte count and UTF-8 bytes. Sources: the GGUF specification in the ggml repository,
docs/gguf.md; the block layouts of ggml/src/ggml-common.h; the reference dequantization formulas of
ggml/src/ggml-quants.c (its ``dequantize_row_*`` functions); the E8M0 and unsigned E4M3 scale
decoding of ggml/src/ggml-impl.h; the OCP Microscaling Formats (MX) specification v1.0 for E2M1 and
E8M0 (read 2026-12-06 and 2026-12-08). docs/IMPORT.md cites them. The code here is written from
those descriptions; none of it is taken from llama.cpp, ggml or the gguf Python package.

This module only reads. Nothing here writes GGUF, runs llama.cpp or links to it: a GGUF file is
turned into tensors once and the rest of Truestar never sees the format
(``truestar.models.from_gguf`` builds the native model).

Dequantization is done in float64 with no rounding. Every value of the block formats read here is a
product of a float16 scale (float32 for Q8_K), small integer sub scales and a small integer or E2M1
code, or (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K) the sum or difference of two such products. A product has
at most 32 significant bits. In a sum both terms are multiples of 2**-24 (the float16 grid) below
2**27, so the exact sum fits in 51 bits. float64 holds all of them exactly. Casting that float64
value to float32 rounds once, which is the value the format's own float32 formula gives (one
rounding of the same exact value).

Supported tensor types: F64, F32, F16, BF16 (read as stored) and the block formats Q4_0, Q4_1, Q5_0,
Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, Q1_0, Q2_0, MXFP4 and
NVFP4 (dequantized). The other IQ formats (they need codebook grids), F8_E4M3 and the integer types
are refused with TS2341, every such tensor listed. A block whose scale has no value (an E8M0 scale of
255, which the MX specification reserves for NaN, or an unsigned E4M3 scale with its sign bit set or
the NaN code 0x7F) is refused with TS2346.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CODE_FILE = "TS2340"       # not a readable GGUF file
CODE_TYPE = "TS2341"       # a tensor type without a dequantization here

MAGIC = b"GGUF"
VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32

# metadata value types (uint32)
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
_SCALAR = {_U8: "<u1", _I8: "<i1", _U16: "<u2", _I16: "<i2", _U32: "<u4", _I32: "<i4", _F32: "<f4",
           _BOOL: "<u1", _U64: "<u8", _I64: "<i8", _F64: "<f8"}

# tensor type id: (name, values per block, bytes per block); the types this reader can read
READABLE: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    28: ("F64", 1, 8),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}
# other type ids the specification names, for messages only
OTHER_NAMES = {9: "Q8_1", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S",
               24: "I8", 25: "I16", 26: "I32", 27: "I64", 29: "IQ1_M", 43: "F8_E4M3"}
QUANTIZED = tuple(v[0] for k, v in sorted(READABLE.items()) if v[1] > 1)
CODE_SCALE = "TS2346"      # a block scale with no value (NaN code or a sign on an unsigned scale)


def _err(code: str, summary: str, problems=(), suggestion: str = ""):
    from ..models.config import ModelLoadError
    return ModelLoadError(code, summary, list(problems), suggestion)


def type_name(type_id: int) -> str:
    """The name of a GGUF tensor type id.

    Args:
        type_id: the uint32 type id of a tensor entry.
    Returns:
        a str such as "Q4_K", or "type 21" for an id this module has no name for.
    """
    if type_id in READABLE:
        return READABLE[type_id][0]
    return OTHER_NAMES.get(type_id, f"type {type_id}")


@dataclass
class GGUFTensor:
    """One tensor entry of a GGUF file.

    Args:
        name: the tensor name, a str (``blk.0.attn_q.weight``).
        type_id: the GGUF type id, an int.
        dims: the dimensions as stored, fastest varying first, a tuple of int.
        offset: the byte offset from the start of the data section, an int.
    """

    name: str
    type_id: int
    dims: Tuple[int, ...]
    offset: int

    @property
    def type(self) -> str:
        """The type name, such as "F16" or "Q6_K".

        Returns:
            a str.
        """
        return type_name(self.type_id)

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape in row major order (the stored dimensions reversed), as a NumPy or torch array has it.

        Returns:
            a tuple of int.
        """
        return tuple(reversed(self.dims))

    @property
    def count(self) -> int:
        """The number of values.

        Returns:
            an int.
        """
        n = 1
        for d in self.dims:
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int:
        """The stored size in bytes (only for a readable type).

        Returns:
            an int.
        """
        _, per, size = READABLE[self.type_id]
        return self.count // per * size


@dataclass
class GGUFFile:
    """A GGUF file read by ``read_gguf``: its metadata and tensor entries, the data memory mapped.

    Args:
        path: the file, a str.
        version: the format version, an int.
        metadata: every key and value, a dict (arrays of numbers are NumPy arrays, arrays of strings lists).
        tensors: the tensor entries in file order, a list of GGUFTensor.
        alignment: the data alignment in bytes, an int.
        data_start: the byte offset of the data section in the file, an int.
    """

    path: str
    version: int
    metadata: Dict[str, Any]
    tensors: List[GGUFTensor]
    alignment: int
    data_start: int
    _map: Optional[np.ndarray] = field(default=None, repr=False)

    def raw(self, t: GGUFTensor) -> np.ndarray:
        """The stored bytes of one tensor, a read only uint8 view of the memory map.

        Args:
            t: a GGUFTensor of this file with a readable type.
        Returns:
            a NumPy uint8 array of ``t.nbytes`` bytes.
        """
        start = self.data_start + t.offset
        return self._map[start:start + t.nbytes]

    def array(self, t: GGUFTensor) -> np.ndarray:
        """One tensor's values in row major shape: F64, F32 and F16 as stored (a view of the map when aligned),
        BF16 widened to float32 exactly, the block formats dequantized to float64 (``dequantize``).

        Args:
            t: a GGUFTensor of this file.
        Returns:
            a NumPy array of shape ``t.shape``.
        Raises:
            TS2341 (ModelLoadError): when the type has no reader here.
        """
        if t.type_id not in READABLE:
            raise _err(CODE_TYPE, f"{self.path}: tensor {t.name} is stored as {t.type}, which this importer does "
                       "not dequantize", [f"{t.name}: {t.type}"], _TYPE_FIX)
        try:
            return dequantize(t.type, self.raw(t), t.shape)
        except Exception as e:
            if getattr(e, "code", None) == CODE_SCALE:
                raise _err(CODE_SCALE, f"{self.path}: tensor {t.name} ({t.type}): {e.summary}",
                           [f"{t.name}: {p}" for p in e.problems], _SCALE_FIX) from None
            raise


_TYPE_FIX = ("requantize the model to a K format (Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K) or IQ4_XS "
             "(llama-quantize), or convert the original Hugging Face checkpoint and load it with "
             "truestar.models.from_pretrained")


class _Cursor:
    def __init__(self, buf: np.ndarray, path: str):
        self.buf, self.pos, self.path = buf, 0, path

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.buf):
            raise _err(CODE_FILE, f"{self.path}: the file ends inside its header (byte {self.pos} of "
                       f"{len(self.buf)}, {n} more needed): it is truncated or not a GGUF file", (),
                       _FILE_FIX)
        b = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return b

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        raw = self.take(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise _err(CODE_FILE, f"{self.path}: a string at byte {self.pos - n} is not UTF-8", (),
                       _FILE_FIX) from None

    def value(self, vt: int, depth: int = 0):
        if vt == _STR:
            return self.string()
        if vt in _SCALAR:
            v = np.frombuffer(self.take(np.dtype(_SCALAR[vt]).itemsize), dtype=_SCALAR[vt])[0]
            return bool(v) if vt == _BOOL else v.item()
        if vt == _ARR and depth == 0:
            et = self.unpack("<I")
            n = self.unpack("<Q")
            if et in _SCALAR:
                size = np.dtype(_SCALAR[et]).itemsize
                a = np.frombuffer(self.take(n * size), dtype=_SCALAR[et]).copy()
                return a.astype(bool) if et == _BOOL else a
            if et == _STR:
                return [self.string() for _ in range(n)]
            if et == _ARR:
                return [self.value(_ARR, depth + 1) for _ in range(n)]
        if vt == _ARR:
            et = self.unpack("<I")
            n = self.unpack("<Q")
            return [self.value(et, depth + 1) for _ in range(n)]
        raise _err(CODE_FILE, f"{self.path}: metadata value type {vt} at byte {self.pos} is not one of the 13 "
                   "types of the specification", (), _FILE_FIX)


_FILE_FIX = "check the file is a complete GGUF version 2 or 3 file (re download or re convert it)"


def read_gguf(path: str) -> GGUFFile:
    """Read a GGUF file's header, metadata and tensor table, and memory map its data.

    Args:
        path: the .gguf file (str or path like).
    Returns:
        a GGUFFile.
    Raises:
        TS2340 (ModelLoadError): when the file is not GGUF, is big endian, has a version other than 2 or 3, is
            truncated, or has a tensor whose data lies outside the file or off the alignment.
    Example:
        import os
        import struct
        import tempfile

        import numpy as np
        from truestar.interop.gguf import read_gguf

        def s(x):
            b = x.encode()
            return struct.pack("<Q", len(b)) + b

        w = np.arange(6, dtype=np.float32).reshape(2, 3)
        head = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
        head += s("general.architecture") + struct.pack("<I", 8) + s("llama")
        head += s("w") + struct.pack("<I", 2) + struct.pack("<QQ", 3, 2) + struct.pack("<IQ", 0, 0)
        head += b"\\0" * (-len(head) % 32)
        path = os.path.join(tempfile.mkdtemp(), "tiny.gguf")
        with open(path, "wb") as f:
            f.write(head + w.tobytes())
        g = read_gguf(path)
        assert g.metadata["general.architecture"] == "llama"
        assert g.tensors[0].shape == (2, 3) and (g.array(g.tensors[0]) == w).all()
    """
    path = os.fspath(path)
    size = os.path.getsize(path)
    if size < 24:
        raise _err(CODE_FILE, f"{path}: {size} bytes is too short for a GGUF header", (), _FILE_FIX)
    m = np.memmap(path, dtype=np.uint8, mode="c")    # private: a write into a view (a torch leaf) never segfaults
    c = _Cursor(m, path)
    magic = c.take(4)
    if magic != MAGIC:
        raise _err(CODE_FILE, f"{path}: the file starts with {magic!r}, not the GGUF magic b'GGUF'", (), _FILE_FIX)
    version = c.unpack("<I")
    if version not in VERSIONS:
        swapped = struct.unpack(">I", struct.pack("<I", version))[0]
        why = ("a big endian file (version 3 allows them); only little endian files are read" if swapped in VERSIONS
               else f"version {version}; versions 2 and 3 are read")
        raise _err(CODE_FILE, f"{path}: {why}", (), "convert the model again with a current llama.cpp, which writes "
                   "little endian version 3")
    n_tensors = c.unpack("<Q")
    n_kv = c.unpack("<Q")
    if n_tensors > size or n_kv > size:
        raise _err(CODE_FILE, f"{path}: the header claims {n_tensors} tensors and {n_kv} metadata entries, more "
                   "than the file can hold", (), _FILE_FIX)
    meta: Dict[str, Any] = {}
    for _ in range(n_kv):
        key = c.string()
        vt = c.unpack("<I")
        meta[key] = c.value(vt)
    align = meta.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(align, int) or align <= 0 or align % 8:
        raise _err(CODE_FILE, f"{path}: general.alignment is {align!r}; the specification requires a positive "
                   "multiple of 8", (), _FILE_FIX)
    tensors: List[GGUFTensor] = []
    for _ in range(n_tensors):
        name = c.string()
        nd = c.unpack("<I")
        if nd > 8:
            raise _err(CODE_FILE, f"{path}: tensor {name} claims {nd} dimensions", (), _FILE_FIX)
        dims = tuple(int(c.unpack("<Q")) for _ in range(nd))
        tid = c.unpack("<I")
        off = c.unpack("<Q")
        tensors.append(GGUFTensor(name, tid, dims, off))
    data_start = c.pos + (-c.pos % align)
    problems = []
    names = set()
    for t in tensors:
        if t.name in names:
            problems.append(f"{t.name}: listed twice")
        names.add(t.name)
        if t.offset % align:
            problems.append(f"{t.name}: offset {t.offset} is not a multiple of the alignment {align}")
        if t.type_id in READABLE:
            per = READABLE[t.type_id][1]
            if t.dims and t.dims[0] % per:
                problems.append(f"{t.name}: {t.type} stores blocks of {per} values along the first dimension, "
                                f"which is {t.dims[0]}")
            elif data_start + t.offset + t.nbytes > size:
                problems.append(f"{t.name}: its {t.nbytes} bytes at offset {t.offset} end past the end of the file")
    if problems:
        raise _err(CODE_FILE, f"{path}: the tensor table does not fit the file ({len(problems)} problem(s)):",
                   problems, _FILE_FIX)
    return GGUFFile(path, version, meta, tensors, align, data_start, m)


# --------------------------------------------------------------------------- dequantization (float64, exact)


def _half(b: np.ndarray) -> np.ndarray:
    """Little endian float16 bytes [..., 2] as float64 (exact)."""
    return np.ascontiguousarray(b).view("<f2")[..., 0].astype(np.float64)


def _q8_0(blocks: np.ndarray) -> np.ndarray:
    d = _half(blocks[:, 0:2])
    q = np.ascontiguousarray(blocks[:, 2:34]).view(np.int8).astype(np.float64)
    return q * d[:, None]


def _q4_0(blocks: np.ndarray) -> np.ndarray:
    d = _half(blocks[:, 0:2])
    qs = blocks[:, 2:18].astype(np.int16)
    q = np.concatenate([(qs & 0x0F) - 8, (qs >> 4) - 8], axis=1).astype(np.float64)   # values 0..15, then 16..31
    return q * d[:, None]


def _k4_scales(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The 8 six bit scales and 8 six bit mins packed in the 12 scale bytes of a Q4_K block."""
    s = s.astype(np.int32)
    sc = np.empty((s.shape[0], 8), np.int32)
    mn = np.empty((s.shape[0], 8), np.int32)
    sc[:, 0:4] = s[:, 0:4] & 63
    mn[:, 0:4] = s[:, 4:8] & 63
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def _q4_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])[:, None]
    dmin = _half(blocks[:, 2:4])[:, None]
    sc, mn = _k4_scales(blocks[:, 4:16])
    qs = blocks[:, 16:144].astype(np.int32).reshape(n, 4, 32)     # four groups of 32 bytes
    lo, hi = qs & 0x0F, qs >> 4                                     # values 64j..64j+31, then 64j+32..64j+63
    q = np.stack([lo, hi], axis=2).reshape(n, 8, 32).astype(np.float64)
    scale = d * sc.astype(np.float64)                               # exact: 11 bit by 6 bit
    shift = dmin * mn.astype(np.float64)
    return (scale[:, :, None] * q - shift[:, :, None]).reshape(n, 256)


def _q6_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    ql = blocks[:, 0:128].astype(np.int32).reshape(n, 2, 64)       # two halves of 128 values
    qh = blocks[:, 128:192].astype(np.int32).reshape(n, 2, 32)
    sc = np.ascontiguousarray(blocks[:, 192:208]).view(np.int8).astype(np.float64).reshape(n, 2, 8)
    d = _half(blocks[:, 208:210])[:, None, None, None]
    a, b = ql[:, :, 0:32], ql[:, :, 32:64]
    q = np.stack([(a & 0x0F) | ((qh & 3) << 4),                     # values 0..31 of the half
                  (b & 0x0F) | (((qh >> 2) & 3) << 4),              # 32..63
                  (a >> 4) | (((qh >> 4) & 3) << 4),                # 64..95
                  (b >> 4) | (((qh >> 6) & 3) << 4)], axis=2) - 32  # 96..127  -> [n, 2, 4, 32]
    q = q.reshape(n, 2, 4, 2, 16).astype(np.float64)                # each 32 splits into two 16s with own scale
    s = sc.reshape(n, 2, 4, 2)                                      # scale index 2*k + i for group k, sixteen i
    return ((d * s)[..., None] * q).reshape(n, 256)


def _nibbles(qs: np.ndarray) -> np.ndarray:
    """B bytes per row [n, B] as 2B four bit codes: the low nibbles are values 0..B-1, the high ones B..2B-1."""
    qs = qs.astype(np.int32)
    return np.concatenate([qs & 0x0F, qs >> 4], axis=1)


def _bits_of(b: np.ndarray, count: int) -> np.ndarray:
    """Bytes [n, B] as their bits [n, count], bit i of the stream = bit (i % 8) of byte i // 8."""
    return np.unpackbits(np.ascontiguousarray(b), axis=1, bitorder="little")[:, :count].astype(np.int32)


def _q4_1(blocks: np.ndarray) -> np.ndarray:
    d, m = _half(blocks[:, 0:2])[:, None], _half(blocks[:, 2:4])[:, None]
    return _nibbles(blocks[:, 4:20]).astype(np.float64) * d + m


def _q5(blocks: np.ndarray, off: int) -> np.ndarray:
    """The 32 five bit codes of a Q5_0 or Q5_1 block: value i takes bit i of the 32 bit high mask as its fifth bit."""
    hi = _bits_of(blocks[:, off:off + 4], 32)
    return _nibbles(blocks[:, off + 4:off + 20]) | (hi << 4)


def _q5_0(blocks: np.ndarray) -> np.ndarray:
    d = _half(blocks[:, 0:2])[:, None]
    return (_q5(blocks, 2) - 16).astype(np.float64) * d


def _q5_1(blocks: np.ndarray) -> np.ndarray:
    d, m = _half(blocks[:, 0:2])[:, None], _half(blocks[:, 2:4])[:, None]
    return _q5(blocks, 4).astype(np.float64) * d + m


def _crumbs(qs: np.ndarray) -> np.ndarray:
    """The 2 bit codes of the K formats' 64 code bytes [n, 64] in value order [n, 256]: two runs of 128 values,
    each taking its 32 bytes four times at bit shifts 0, 2, 4, 6."""
    n = qs.shape[0]
    q = qs.astype(np.int32).reshape(n, 2, 1, 32)
    shifts = np.arange(0, 8, 2, dtype=np.int32).reshape(1, 1, 4, 1)
    return ((q >> shifts) & 3).reshape(n, 256)


def _q2_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    sc = blocks[:, 0:16].astype(np.int32)                           # sixteen groups of 16 values
    q = _crumbs(blocks[:, 16:80]).astype(np.float64).reshape(n, 16, 16)
    d, dmin = _half(blocks[:, 80:82])[:, None], _half(blocks[:, 82:84])[:, None]
    scale = d * (sc & 0x0F).astype(np.float64)
    shift = dmin * (sc >> 4).astype(np.float64)
    return (scale[:, :, None] * q - shift[:, :, None]).reshape(n, 256)


def _k3_scales(s: np.ndarray) -> np.ndarray:
    """The sixteen signed six bit scales of a Q3_K block from its 12 scale bytes: low four bits of scales 0..7
    in the low nibbles of bytes 0..7, of scales 8..15 in their high nibbles; the top two bits of scale
    4*k + j in bits 2k, 2k+1 of byte 8 + j; each minus 32."""
    s = s.astype(np.int32)
    low = np.concatenate([s[:, 0:8] & 0x0F, s[:, 0:8] >> 4], axis=1)        # [n, 16]
    top = np.concatenate([(s[:, 8:12] >> (2 * k)) & 3 for k in range(4)], axis=1)
    return (low | (top << 4)) - 32


def _q3_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    hmask = _bits_of(blocks[:, 0:32], 256).reshape(n, 32, 8)        # bit b of byte l
    low = _crumbs(blocks[:, 32:96]).reshape(n, 8, 32)               # runs: 4 shifts x 32 bytes, twice
    high = np.transpose(hmask, (0, 2, 1))                           # value run r (0..7) uses bit r of byte l
    q = (low - 4 * (1 - high)).astype(np.float64).reshape(n, 16, 16)
    sc = _k3_scales(blocks[:, 96:108]).astype(np.float64)
    d = _half(blocks[:, 108:110])[:, None]
    return ((d * sc)[:, :, None] * q).reshape(n, 256)


def _q5_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])[:, None]
    dmin = _half(blocks[:, 2:4])[:, None]
    sc, mn = _k4_scales(blocks[:, 4:16])
    hbits = _bits_of(blocks[:, 16:48], 256).reshape(n, 32, 8)       # bit r of byte l: fifth bit of value 32r + l
    qs = blocks[:, 48:176].astype(np.int32).reshape(n, 4, 32)
    lo = np.stack([qs & 0x0F, qs >> 4], axis=2).reshape(n, 8, 32)
    q = (lo | (np.transpose(hbits, (0, 2, 1)) << 4)).astype(np.float64)
    scale = d * sc.astype(np.float64)
    shift = dmin * mn.astype(np.float64)
    return (scale[:, :, None] * q - shift[:, :, None]).reshape(n, 256)


def _q8_k(blocks: np.ndarray) -> np.ndarray:
    d = np.ascontiguousarray(blocks[:, 0:4]).view("<f4")[:, 0].astype(np.float64)
    q = np.ascontiguousarray(blocks[:, 4:260]).view(np.int8).astype(np.float64)
    return q * d[:, None]                                           # the 16 group sums after it are not values


# the sixteen IQ4_NL code values (the non uniform 4 bit grid of the IQ4 formats, from the specification)
_IQ4_GRID = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float64)


def _iq4_nl(blocks: np.ndarray) -> np.ndarray:
    d = _half(blocks[:, 0:2])[:, None]
    return _IQ4_GRID[_nibbles(blocks[:, 2:18])] * d


def _iq4_xs(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])[:, None]
    sh = np.ascontiguousarray(blocks[:, 2:4]).view("<u2")[:, 0].astype(np.int32)
    sl = blocks[:, 4:8].astype(np.int32)
    low = np.stack([sl & 0x0F, sl >> 4], axis=2).reshape(n, 8)      # group g: nibble g % 2 of byte g // 2
    top = (sh[:, None] >> (2 * np.arange(8, dtype=np.int32))) & 3
    sc = ((low | (top << 4)) - 32).astype(np.float64)
    codes = _nibbles(blocks[:, 8:136].reshape(n * 8, 16)).reshape(n, 8, 32)
    return ((d * sc)[:, :, None] * _IQ4_GRID[codes]).reshape(n, 256)


def _trits(b: np.ndarray, digits: int) -> np.ndarray:
    """Base 3 digits packed as a fixed point fraction: digit k of byte x is floor(3 * ((x * 3**k) mod 256) / 256).
    Returns [..., digits, B] (digit major), values 0, 1, 2."""
    x = b.astype(np.int32)[..., None, :]
    p = (3 ** np.arange(digits, dtype=np.int32)).reshape((1,) * (b.ndim - 1) + (digits, 1))
    return (((x * p) & 0xFF) * 3) >> 8


def _tq1_0(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d = _half(blocks[:, 52:54])[:, None]
    a = _trits(blocks[:, 0:32], 5).reshape(n, 160)                  # 5 digits of bytes 0..31
    b = _trits(blocks[:, 32:48], 5).reshape(n, 80)                  # 5 digits of bytes 32..47
    c = _trits(blocks[:, 48:52], 4).reshape(n, 16)                  # 4 digits of the 4 high bytes
    return (np.concatenate([a, b, c], axis=1) - 1).astype(np.float64) * d


def _tq2_0(blocks: np.ndarray) -> np.ndarray:
    d = _half(blocks[:, 64:66])[:, None]
    return (_crumbs(blocks[:, 0:64]) - 1).astype(np.float64) * d


def _q1_0(blocks: np.ndarray) -> np.ndarray:
    d = _half(blocks[:, 0:2])[:, None]
    return (2 * _bits_of(blocks[:, 2:18], 128) - 1).astype(np.float64) * d


def _q2_0(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])[:, None]
    q = (blocks[:, 2:18].astype(np.int32)[:, :, None] >> np.arange(0, 8, 2, dtype=np.int32)) & 3
    return (q.reshape(n, 64) - 1).astype(np.float64) * d


# E2M1 code values (OCP MX v1.0): sign bit 3, then 0, 0.5, 1, 1.5, 2, 3, 4, 6. GGUF's reference table holds
# the doubled values as integers, so its code 8 (negative zero in E2M1) dequantizes to +0.0; so does this one.
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float64)


def e8m0(e: np.ndarray) -> np.ndarray:
    """E8M0 scales (unsigned 8 bit exponents, bias 127) as float64 powers of two; 255 is NaN (OCP MX v1.0).

    Args:
        e: a NumPy integer array of codes 0..255.
    Returns:
        a float64 array, 2**(e - 127), NaN where e is 255.
    Example:
        import numpy as np
        from truestar.interop.gguf import e8m0

        assert e8m0(np.array([127, 0, 254])).tolist() == [1.0, 2.0 ** -127, 2.0 ** 127]
    """
    e = np.asarray(e).astype(np.int32)
    out = np.ldexp(1.0, e - 127)
    return np.where(e == 255, np.nan, out)


def e4m3(x: np.ndarray, signed: bool = True) -> np.ndarray:
    """E4M3 codes (4 exponent bits, bias 7, 3 mantissa bits, no infinities, 0x7F and 0xFF NaN) as float64.

    Args:
        x: a NumPy integer array of codes 0..255.
        signed: keyword, bit 7 is a sign (default True). When False (the unsigned scales of NVFP4), a code
            with bit 7 set has no value and gives NaN.
    Returns:
        a float64 array (exact).
    Example:
        import numpy as np
        from truestar.interop.gguf import e4m3

        assert e4m3(np.array([0x38, 0x7E, 0x01, 0xB8])).tolist() == [1.0, 448.0, 2.0 ** -9, -1.0]
    """
    x = np.asarray(x).astype(np.int32)
    exp, man = (x >> 3) & 0x0F, x & 0x07
    mag = np.where(exp == 0, np.ldexp(man.astype(np.float64), -9),
                   np.ldexp((8 + man).astype(np.float64), exp - 10))
    out = np.where(x & 0x80, -mag, mag) if signed else np.where(x & 0x80, np.nan, mag)
    return np.where((x & 0x7F) == 0x7F, np.nan, out)


def _bad_scales(name: str, codes: np.ndarray, bad: np.ndarray) -> None:
    if bad.any():
        first = int(np.flatnonzero(bad.reshape(-1))[0])
        raise _err(CODE_SCALE, f"{int(bad.sum())} {name} block scale(s) have no value (the first, code "
                   f"{int(codes.reshape(-1)[first])} at scale {first}); the values they scale cannot be "
                   "dequantized", [f"{name} scale {first}: code {int(codes.reshape(-1)[first])}"], _SCALE_FIX)


_SCALE_FIX = ("the file is damaged or was written by a broken quantizer; download or quantize it again from the "
              "original checkpoint")


def _mxfp4(blocks: np.ndarray) -> np.ndarray:
    e = blocks[:, 0]
    _bad_scales("MXFP4 E8M0", e, e == 255)
    return _E2M1[_nibbles(blocks[:, 1:17])] * e8m0(e)[:, None]


def _nvfp4(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    s = blocks[:, 0:4]
    scale = e4m3(s, signed=False)
    _bad_scales("NVFP4 unsigned E4M3", s, np.isnan(scale))
    codes = _nibbles(blocks[:, 4:36].reshape(n * 4, 8))             # per 16 value group: 8 low nibbles, 8 high
    return (_E2M1[codes].reshape(n, 4, 16) * scale[:, :, None]).reshape(n, 64)


_DEQUANT = {"Q8_0": _q8_0, "Q4_0": _q4_0, "Q4_1": _q4_1, "Q5_0": _q5_0, "Q5_1": _q5_1, "Q2_K": _q2_k,
            "Q3_K": _q3_k, "Q4_K": _q4_k, "Q5_K": _q5_k, "Q6_K": _q6_k, "Q8_K": _q8_k, "IQ4_NL": _iq4_nl,
            "IQ4_XS": _iq4_xs, "TQ1_0": _tq1_0, "TQ2_0": _tq2_0, "Q1_0": _q1_0, "Q2_0": _q2_0, "MXFP4": _mxfp4,
            "NVFP4": _nvfp4}


def dequantize(type_name: str, raw: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Values of one stored tensor from its bytes: the block formats dequantized to float64 exactly, F64, F32
    and F16 viewed as stored, BF16 widened to float32 exactly.

    Args:
        type_name: "F64", "F32", "F16", "BF16" or a block format of ``QUANTIZED`` (such as "Q4_K").
        raw: the stored bytes, a NumPy uint8 array.
        shape: the row major shape; its last dimension is the one the blocks run along.
    Returns:
        a NumPy array of ``shape``.
    Raises:
        TS2341 (ModelLoadError): for any other type name.
        TS2346 (ModelLoadError): an MXFP4 or NVFP4 block scale has no value (NaN code, or a sign on an unsigned
            scale).
        ValueError: when the byte count does not match the shape.
    Example:
        import numpy as np
        from truestar.interop.gguf import dequantize

        block = np.zeros(34, np.uint8)
        block[0:2] = np.frombuffer(np.float16(0.5).tobytes(), np.uint8)    # the block scale d
        block[2:34] = np.arange(-16, 16, dtype=np.int8).view(np.uint8)     # 32 signed codes
        x = dequantize("Q8_0", block, (32,))
        assert x.dtype == np.float64 and x[0] == -8.0 and x[31] == 7.5
    """
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    count = 1
    for s in shape:
        count *= int(s)
    if type_name in ("F64", "F32", "F16", "BF16"):
        item = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}[type_name]
        if raw.size != count * item:
            raise ValueError(f"[TS2340] {type_name}{list(shape)} needs {count * item} bytes, got {raw.size}")
        if type_name == "BF16":
            bits = np.ascontiguousarray(raw).view("<u2").astype(np.uint32) << 16
            return bits.view(np.float32).reshape(shape)
        dt = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}[type_name]
        buf = raw if raw.ctypes.data % item == 0 else raw.copy()
        return buf.view(dt).reshape(shape)
    fn = _DEQUANT.get(type_name)
    if fn is None:
        raise _err(CODE_TYPE, f"{type_name} has no dequantization in this importer", [type_name], _TYPE_FIX)
    tid = next(k for k, v in READABLE.items() if v[0] == type_name)
    _, per, size = READABLE[tid]
    if count % per or raw.size != count // per * size:
        raise ValueError(f"[TS2340] {type_name}{list(shape)} needs {count // per * size} bytes in blocks of "
                         f"{per}, got {raw.size}")
    if count == 0:
        return np.zeros(shape, np.float64)
    return fn(raw.reshape(-1, size)).reshape(shape)
