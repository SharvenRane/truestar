"""A small DICOM reader and writer for uncompressed grayscale images (docs/MEDPATH.md).

Author: Sharven Rane, 2026-12-06. Written from the public DICOM standard: PS3.5 (data structures
and encoding: value representations, the explicit and implicit VR element layouts, sequences with
undefined length, the transfer syntaxes), PS3.10 (the file format: 128 byte preamble, "DICM", the
file meta group in explicit VR little endian) and the attribute numbers of PS3.6.

Decoding is integer only: the stored values are read, masked to Bits Stored and sign extended as
PS3.5 section 8 says, so the decoded pixels are the same on every machine by construction. Pixel
data that is compressed (JPEG, JPEG-LS, JPEG 2000, RLE, ...) is refused with TS2290, never
decoded by a codec whose bits Truestar does not control.
"""

from __future__ import annotations

import dataclasses
import struct
import zlib
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ..codes import CodedError

IMPLICIT_LE = "1.2.840.10008.1.2"
EXPLICIT_LE = "1.2.840.10008.1.2.1"
DEFLATED_LE = "1.2.840.10008.1.2.1.99"
EXPLICIT_BE = "1.2.840.10008.1.2.2"
SUPPORTED = {IMPLICIT_LE: "implicit VR little endian", EXPLICIT_LE: "explicit VR little endian",
             DEFLATED_LE: "deflated explicit VR little endian", EXPLICIT_BE: "explicit VR big endian"}

# VRs whose explicit form has 2 reserved bytes and a 32 bit length (PS3.5 7.1.2)
_LONG = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"}
_UNDEF = 0xFFFFFFFF
_ITEM, _ITEM_END, _SEQ_END = (0xFFFE, 0xE000), (0xFFFE, 0xE00D), (0xFFFE, 0xE0DD)

# the attributes this reader interprets, with their VR (PS3.6), for implicit VR data sets
TAGS = {
    (0x0002, 0x0010): ("TransferSyntaxUID", "UI"),
    (0x0008, 0x0060): ("Modality", "CS"),
    (0x0018, 0x0050): ("SliceThickness", "DS"),
    (0x0020, 0x0013): ("InstanceNumber", "IS"),
    (0x0020, 0x0032): ("ImagePositionPatient", "DS"),
    (0x0020, 0x0037): ("ImageOrientationPatient", "DS"),
    (0x0028, 0x0002): ("SamplesPerPixel", "US"),
    (0x0028, 0x0004): ("PhotometricInterpretation", "CS"),
    (0x0028, 0x0008): ("NumberOfFrames", "IS"),
    (0x0028, 0x0010): ("Rows", "US"),
    (0x0028, 0x0011): ("Columns", "US"),
    (0x0028, 0x0030): ("PixelSpacing", "DS"),
    (0x0028, 0x0100): ("BitsAllocated", "US"),
    (0x0028, 0x0101): ("BitsStored", "US"),
    (0x0028, 0x0102): ("HighBit", "US"),
    (0x0028, 0x0103): ("PixelRepresentation", "US"),
    (0x0028, 0x1050): ("WindowCenter", "DS"),
    (0x0028, 0x1051): ("WindowWidth", "DS"),
    (0x0028, 0x1052): ("RescaleIntercept", "DS"),
    (0x0028, 0x1053): ("RescaleSlope", "DS"),
    (0x7FE0, 0x0010): ("PixelData", "OW"),
}
_BY_NAME = {v[0]: k for k, v in TAGS.items()}


class DicomUnsupportedError(CodedError, ValueError):
    """TS2290: a valid DICOM file this reader does not decode (compressed pixel data, color, 1 bit,
    float pixels); the message names the attribute and value.

    Args:
        The arguments are those of ValueError: the message, naming the attribute and value.
    """

    code = "TS2290"


class DicomInvalidError(CodedError, ValueError):
    """TS2291: the bytes are not a well formed DICOM file (no DICM marker and no plausible data set,
    a length past the end, a missing image attribute).

    Args:
        The arguments are those of ValueError: the message, saying what is malformed.
    """

    code = "TS2291"


@dataclasses.dataclass
class DicomImage:
    """A decoded grayscale DICOM image.

    Args:
        stored: the stored values, int32 (int64 for 32 bit unsigned), shape [frames, rows, columns].
        attrs: the interpreted attributes by keyword (numbers parsed, strings stripped).
        transfer_syntax: the transfer syntax UID.
    """

    stored: np.ndarray
    attrs: Dict[str, object]
    transfer_syntax: str

    @property
    def slope(self) -> float:
        """Rescale Slope (1.0 when absent)."""
        v = self.attrs.get("RescaleSlope", 1.0)
        return float(v[0] if isinstance(v, tuple) else v)

    @property
    def intercept(self) -> float:
        """Rescale Intercept (0.0 when absent)."""
        v = self.attrs.get("RescaleIntercept", 0.0)
        return float(v[0] if isinstance(v, tuple) else v)

    @property
    def window(self) -> Optional[Tuple[float, float]]:
        """(center, width) of the first VOI window, or None."""
        c, w = self.attrs.get("WindowCenter"), self.attrs.get("WindowWidth")
        if c is None or w is None:
            return None
        c = c[0] if isinstance(c, tuple) else c
        w = w[0] if isinstance(w, tuple) else w
        return float(c), float(w)

    @property
    def spacing(self) -> Optional[Tuple[float, float]]:
        """(row spacing, column spacing) in mm, or None."""
        s = self.attrs.get("PixelSpacing")
        return (float(s[0]), float(s[1])) if isinstance(s, tuple) and len(s) == 2 else None

    def modality_values(self) -> np.ndarray:
        """stored * slope + intercept (PS3.3 C.11.1, the modality LUT as a linear rescale) as float32.

        Computed in float64, one multiply then one add, then rounded once to float32: three IEEE
        roundings in a fixed order, the same bits on every machine.

        Returns:
            float32 array, shape of ``stored``.
        """
        v = self.stored.astype(np.float64)
        v = v * np.float64(self.slope)
        v = v + np.float64(self.intercept)
        return v.astype(np.float32)


class _Reader:
    def __init__(self, buf: bytes, little: bool, explicit: bool):
        self.b, self.little, self.explicit = buf, little, explicit
        self.e = "<" if little else ">"

    def u16(self, p):
        return struct.unpack_from(self.e + "H", self.b, p)[0]

    def u32(self, p):
        return struct.unpack_from(self.e + "I", self.b, p)[0]

    def header(self, p):
        """(tag, vr or None, length, value offset)."""
        if p + 8 > len(self.b):
            raise DicomInvalidError(f"[TS2291] element header at byte {p} runs past the end ({len(self.b)} bytes)")
        tag = (self.u16(p), self.u16(p + 2))
        if tag[0] == 0xFFFE:   # items and delimiters: always tag + 32 bit length (PS3.5 7.5)
            return tag, None, self.u32(p + 4), p + 8
        if not self.explicit:
            return tag, None, self.u32(p + 4), p + 8
        vr = self.b[p + 4:p + 6]
        if vr in _LONG:
            if p + 12 > len(self.b):
                raise DicomInvalidError(f"[TS2291] element header at byte {p} runs past the end")
            return tag, vr, self.u32(p + 8), p + 12
        if not (65 <= vr[0] <= 90 and 65 <= vr[1] <= 90):
            raise DicomInvalidError(f"[TS2291] element {tag[0]:04X},{tag[1]:04X} at byte {p} has no valid VR "
                                    f"({vr!r}); the transfer syntax may be wrong")
        return tag, vr, self.u16(p + 6), p + 8

    def skip_undefined(self, p) -> int:
        """Skip the items of a sequence of undefined length starting at p; return the offset after
        its sequence delimiter."""
        while True:
            tag, _, ln, v = self.header(p)
            if tag == _SEQ_END:
                return v
            if tag != _ITEM:
                raise DicomInvalidError(f"[TS2291] expected an item in a sequence at byte {p}, got "
                                        f"{tag[0]:04X},{tag[1]:04X}")
            if ln != _UNDEF:
                p = v + ln
                continue
            p = v
            while True:   # an item of undefined length: elements until the item delimiter
                tag, vr, ln, v = self.header(p)
                if tag == _ITEM_END:
                    p = v
                    break
                p = self.skip_undefined(v) if ln == _UNDEF else v + ln
            if p > len(self.b):
                raise DicomInvalidError("[TS2291] a sequence item runs past the end")

    def walk(self, p, end) -> Dict[Tuple[int, int], tuple]:
        out = {}
        while p < end:
            tag, vr, ln, v = self.header(p)
            if ln == _UNDEF:
                if tag == (0x7FE0, 0x0010):
                    raise DicomUnsupportedError("[TS2290] pixel data is encapsulated (compressed fragments); "
                                                "only native, uncompressed pixel data is decoded")
                p = self.skip_undefined(v)
                continue
            if v + ln > len(self.b):
                raise DicomInvalidError(f"[TS2291] element {tag[0]:04X},{tag[1]:04X} at byte {p} says {ln} bytes, "
                                        f"past the end of the file")
            if tag in TAGS:
                out[tag] = (vr, v, ln)
            p = v + ln
        return out


def _value(r: _Reader, tag, vr, off, ln):
    vr = (vr or TAGS[tag][1].encode()).decode()
    raw = r.b[off:off + ln]
    if vr == "US":
        n = ln // 2
        vals = struct.unpack_from(f"{r.e}{n}H", raw, 0)
        return vals[0] if n == 1 else tuple(vals)
    if vr in ("DS", "IS"):
        parts = [x.strip() for x in raw.decode("ascii", "replace").strip("\x00 ").split("\\") if x.strip()]
        try:
            vals = tuple(float(x) if vr == "DS" else int(x) for x in parts)
        except ValueError:
            raise DicomInvalidError(f"[TS2291] {TAGS[tag][0]} is not a number: {raw[:32]!r}") from None
        return vals[0] if len(vals) == 1 else vals
    if vr in ("OW", "OB", "UN", "OD", "OF", "OL"):
        return (off, ln, vr)
    return raw.decode("ascii", "replace").strip("\x00 ")


def read(src: Union[str, bytes]) -> DicomImage:
    """Read a grayscale DICOM file with native (uncompressed) pixel data.

    Args:
        src: a file path, or the file's bytes.
    Returns:
        a :class:`DicomImage`.
    Raises:
        TS2290: compressed or color pixel data, 1 bit or float pixels, an unsupported transfer syntax.
        TS2291: a malformed file or a missing image attribute.
    Example:
        import numpy as np, tempfile, os
        from truestar.medpath import dicom

        img = np.arange(12, dtype=np.int16).reshape(3, 4) - 5
        path = os.path.join(tempfile.mkdtemp(), "x.dcm")
        dicom.write(path, img)
        d = dicom.read(path)
        assert np.array_equal(d.stored[0], img)
        print(d.attrs["Rows"], d.attrs["Columns"], d.transfer_syntax)
    """
    buf = src if isinstance(src, (bytes, bytearray)) else open(src, "rb").read()
    buf = bytes(buf)
    ts = None
    if len(buf) >= 132 and buf[128:132] == b"DICM":
        meta = _Reader(buf, True, True)
        tag, vr, ln, v = meta.header(132)
        if tag != (0x0002, 0x0000):
            raise DicomInvalidError("[TS2291] the file meta group does not start with its group length (0002,0000)")
        end = v + ln + struct.unpack_from("<I", buf, v)[0]
        m = meta.walk(132, end)
        if (0x0002, 0x0010) not in m:
            raise DicomInvalidError("[TS2291] the file meta group has no Transfer Syntax UID (0002,0010)")
        ts = _value(meta, (0x0002, 0x0010), *m[(0x0002, 0x0010)])
        start = end
    else:
        # PS3.10 allows no preamble only outside media files; a bare data set is read as implicit VR LE
        ts, start = IMPLICIT_LE, 0
        if len(buf) < 8 or struct.unpack_from("<H", buf, 0)[0] not in (0x0008, 0x0002, 0x0010, 0x0018, 0x0020,
                                                                        0x0028):
            raise DicomInvalidError("[TS2291] no DICM marker at byte 128 and no data set at byte 0")
    if ts not in SUPPORTED:
        raise DicomUnsupportedError(f"[TS2290] transfer syntax {ts} is not decoded (compressed pixel data); "
                                    f"decoded: {', '.join(sorted(SUPPORTED))}")
    body = buf[start:]
    if ts == DEFLATED_LE:
        try:
            body = zlib.decompress(body, -15)
        except zlib.error as e:
            raise DicomInvalidError(f"[TS2291] the deflated data set does not inflate: {e}") from None
    r = _Reader(body, ts != EXPLICIT_BE, ts != IMPLICIT_LE)
    els = r.walk(0, len(body))
    attrs = {}
    for tag, (vr, off, ln) in els.items():
        attrs[TAGS[tag][0]] = _value(r, tag, vr, off, ln)
    return DicomImage(_pixels(r, attrs), {k: v for k, v in attrs.items() if k != "PixelData"}, ts)


def _need(attrs, name):
    if name not in attrs:
        raise DicomInvalidError(f"[TS2291] the image has no {name} {_BY_NAME[name][0]:04X},{_BY_NAME[name][1]:04X}")
    return attrs[name]


def _pixels(r: _Reader, attrs) -> np.ndarray:
    rows, cols = int(_need(attrs, "Rows")), int(_need(attrs, "Columns"))
    ba = int(_need(attrs, "BitsAllocated"))
    bs = int(attrs.get("BitsStored", ba))
    hb = int(attrs.get("HighBit", bs - 1))
    signed = int(attrs.get("PixelRepresentation", 0)) == 1
    spp = int(attrs.get("SamplesPerPixel", 1))
    frames = int(attrs.get("NumberOfFrames", 1) or 1)
    photo = str(attrs.get("PhotometricInterpretation", "MONOCHROME2"))
    if spp != 1 or photo not in ("MONOCHROME1", "MONOCHROME2"):
        raise DicomUnsupportedError(f"[TS2290] {spp} samples per pixel, {photo}: only grayscale "
                                    "(MONOCHROME1, MONOCHROME2) is decoded")
    if ba not in (8, 16, 32):
        raise DicomUnsupportedError(f"[TS2290] Bits Allocated {ba}: only 8, 16 and 32 are decoded")
    if not (1 <= bs <= ba and bs - 1 <= hb < ba):
        raise DicomInvalidError(f"[TS2291] Bits Stored {bs}, High Bit {hb} do not fit Bits Allocated {ba}")
    off, ln, _ = _need(attrs, "PixelData")
    n = rows * cols * frames
    need = n * ba // 8
    if ln < need:
        raise DicomInvalidError(f"[TS2291] pixel data holds {ln} bytes, the image needs {need}")
    dt = np.dtype(f"{r.e}u{ba // 8}")
    raw = np.frombuffer(r.b, dt, n, off).astype(np.int64)
    v = (raw >> (hb + 1 - bs)) & ((1 << bs) - 1)
    if signed:
        v = np.where(v >= (1 << (bs - 1)), v - (1 << bs), v)
    out_dt = np.int64 if (ba == 32 and not signed) else np.int32
    return v.astype(out_dt).reshape(frames, rows, cols)


# --------------------------------------------------------------------------- writer (tests, drills)


def _el(tag, vr: str, value: bytes, little: bool, explicit: bool) -> bytes:
    e = "<" if little else ">"
    if len(value) % 2:
        value += b"\x00" if vr in ("UI", "OB") else b" "
    head = struct.pack(e + "HH", *tag)
    if not explicit:
        return head + struct.pack(e + "I", len(value)) + value
    if vr.encode() in _LONG:
        return head + vr.encode() + b"\x00\x00" + struct.pack(e + "I", len(value)) + value
    return head + vr.encode() + struct.pack(e + "H", len(value)) + value


def write(path: Optional[str], stored: np.ndarray, *, transfer_syntax: str = EXPLICIT_LE, bits_stored: Optional[int] = None,
          slope: float = 1.0, intercept: float = 0.0, window: Optional[Tuple[float, float]] = None,
          spacing: Tuple[float, float] = (1.0, 1.0), modality: str = "OT", with_sequence: bool = False,
          preamble: bool = True) -> bytes:
    """Write stored values as a minimal grayscale DICOM file (for tests and drills, not for archives).

    Args:
        path: where to write, or None to only return the bytes.
        stored: integer array [rows, cols] or [frames, rows, cols]; int8, int16, uint8, uint16 (or
            32 bit) give Bits Allocated and Pixel Representation.
        transfer_syntax: one of the supported UIDs (default explicit VR little endian).
        bits_stored: Bits Stored (default all bits); values must fit, high bit is bits_stored - 1.
        slope: Rescale Slope.
        intercept: Rescale Intercept.
        window: (center, width), or None.
        spacing: Pixel Spacing in mm.
        modality: Modality.
        with_sequence: also write a sequence of undefined length with one item of undefined length,
            which a reader must skip.
        preamble: write the 128 byte preamble, DICM and the file meta group (False: a bare implicit
            VR little endian data set).
    Returns:
        the file's bytes.
    """
    a = np.asarray(stored)
    if a.ndim == 2:
        a = a[None]
    frames, rows, cols = a.shape
    ba = a.dtype.itemsize * 8
    signed = a.dtype.kind == "i"
    bs = bits_stored or ba
    ts = transfer_syntax if preamble else IMPLICIT_LE
    little, explicit = ts != EXPLICIT_BE, ts != IMPLICIT_LE
    ds = lambda x: (("%.10g" % x)).encode()  # noqa: E731
    e = "<" if little else ">"
    us = lambda x: struct.pack(e + "H", x)  # noqa: E731
    els = [((0x0008, 0x0060), "CS", modality.encode())]
    if with_sequence:
        inner = _el((0x0008, 0x0100), "SH", b"T-0001", little, explicit)
        it = struct.pack(e + "HHI", 0xFFFE, 0xE000, _UNDEF) + inner + struct.pack(e + "HHI", 0xFFFE, 0xE00D, 0)
        seq_head = struct.pack(e + "HH", 0x0008, 0x1140)
        seq_head += (b"SQ\x00\x00" if explicit else b"") + struct.pack(e + "I", _UNDEF)
        els.append((None, None, seq_head + it + struct.pack(e + "HHI", 0xFFFE, 0xE0DD, 0)))
    els += [((0x0028, 0x0002), "US", us(1)), ((0x0028, 0x0004), "CS", b"MONOCHROME2")]
    if frames > 1:
        els.append(((0x0028, 0x0008), "IS", str(frames).encode()))
    els += [((0x0028, 0x0010), "US", us(rows)), ((0x0028, 0x0011), "US", us(cols)),
            ((0x0028, 0x0030), "DS", ds(spacing[0]) + b"\\" + ds(spacing[1])),
            ((0x0028, 0x0100), "US", us(ba)), ((0x0028, 0x0101), "US", us(bs)),
            ((0x0028, 0x0102), "US", us(bs - 1)), ((0x0028, 0x0103), "US", us(1 if signed else 0))]
    if window is not None:
        els += [((0x0028, 0x1050), "DS", ds(window[0])), ((0x0028, 0x1051), "DS", ds(window[1]))]
    els += [((0x0028, 0x1052), "DS", ds(intercept)), ((0x0028, 0x1053), "DS", ds(slope))]
    vals = a.astype(np.int64) & ((1 << bs) - 1)
    px = vals.astype(np.dtype(f"{e}u{ba // 8}")).tobytes()
    els.append(((0x7FE0, 0x0010), "OW" if ba > 8 else "OB", px))
    body = b""
    for tag, vr, val in els:
        body += val if tag is None else _el(tag, vr, val, little, explicit)
    if not preamble:
        out = body
    else:
        uid = b"2.25.302599184157341839152049104377384401551"
        meta = (_el((0x0002, 0x0001), "OB", b"\x00\x01", True, True)
                + _el((0x0002, 0x0002), "UI", b"1.2.840.10008.5.1.4.1.1.7", True, True)
                + _el((0x0002, 0x0003), "UI", uid, True, True)
                + _el((0x0002, 0x0010), "UI", ts.encode(), True, True)
                + _el((0x0002, 0x0012), "UI", b"2.25.1", True, True))
        meta = _el((0x0002, 0x0000), "UL", struct.pack("<I", len(meta)), True, True) + meta
        if ts == DEFLATED_LE:
            c = zlib.compressobj(9, zlib.DEFLATED, -15)
            body = c.compress(body) + c.flush()
        out = b"\x00" * 128 + b"DICM" + meta + body
    if path is not None:
        with open(path, "wb") as f:
            f.write(out)
    return out
