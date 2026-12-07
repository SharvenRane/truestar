"""Exact low precision formats, defined as data and evaluated in float64.

Every format here is a table of the values its codes stand for. Decoding is a table lookup;
encoding is round to nearest, ties to the even code, saturating at the largest finite value (the
rule of `cvt.rn.satfinite` on NVIDIA GPUs and of the OCP microscaling spec). Nothing here calls a
PyTorch or Triton cast, so the reference does not inherit a bug from the path it checks; the tests
compare the tables with torch's float8 casts and with the GPU's own conversions instead.

Formats: INT8 and INT4 (two's complement), FP8 E4M3 (`fn`: no infinity, 448 max) and E5M2 (IEEE
like, 57344 max), FP4 E2M1 (6 max), the E8M0 scale (a power of two) and the E4M3 block scale. The FP8 "fnuz" tables (E4M3FNUZ, max 240, and E5M2FNUZ: no
negative zero, 0x80 is NaN) and two more E4M3 variants (bias 11 fnuz, IEEE style with Inf) exist
for the variant check in `fp8variant.py`; MX block formats are in `mx.py`.

Weight formats built from them (`QuantWeight`, all for a weight W of shape [N, K], K the input
dim):

| spec | elements | scales |
|---|---|---|
| `int8` | INT8 in [-127, 127] | one float32 per output channel, amax / 127 |
| `int4:gG` | INT4 in [-8, 7] | one float16 per group of G inputs of a channel, amax / 7 |
| `int4:gG:zp` | UINT4 in [0, 15] minus a zero point in [0, 15] per group | float16 per group, (max - min) / 15 |
| `int8_dyn` | INT8 in [-127, 127] | float32 per output channel; activations INT8 per token |
| `fp8_e4m3:channel`, `fp8_e5m2:tensor`, ... | FP8 | float32 per channel or per tensor, amax / max |
| `fp8_e4m3:b128` | FP8 E4M3 | float32 per block of 128 x 128 weights; activations per token and 128 inputs |
| `nvfp4` | E2M1 | E4M3 per block of 16 inputs, times one float32 per tensor (amax / (448 * 6)) |
| `mxfp4` | E2M1 | E8M0 per block of 32 inputs: 2^(floor(log2 amax) - 2) |
| `affineB:gG`, `affineB:gG:dD` | unsigned B bit codes u (1 <= B <= 8), packed B bits each along the row (K B a multiple of 8) | float32 scale s and float32 zero z per group of G inputs (g0: one per output channel); the value is (u - z) s / D (D = 1 unless given) |

`affine` is the general layout of imported checkpoints the INT4 kernels cannot take as they are:
GPTQ 8 bit and groups other than 32, 64 and 128, HQQ (a float zero point per group, any bit
width) and bitsandbytes LLM.int8 (`affine8:g0:d127`: u = q + 128, z = 128, s = the row absmax).
Its value is exact in float64 when D = 1 and the scale and zero came from float16 or bfloat16;
with D > 1 it is the float64 nearest the real value (one rounding).

The FP8, FP4 and `int8_dyn` specs also quantize the activations at run time (W8A8, W4A4): FP8
and INT8 per token (row), `fp8_e4m3:b128` per token and block of 128 inputs, FP4 per block of the
same size along K, NVFP4 with a per call tensor scale. `int4:gG:zp` is the asymmetric layout of
GPTQ and AWQ checkpoints (`quant/ckpt.py` imports them without requantizing); it may carry an
input permutation (GPTQ act order).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

F64 = torch.float64


class FormatError(ValueError):
    """A format spec Truestar does not define, or data that does not fit its format."""

    code = "TS464"


# ----------------------------------------------------------------------------- element formats


@dataclass(frozen=True)
class Codec:
    """A float format given by its value table. `values[c]` is the value of code c (NaN for NaN
    codes). Codes with the top bit set are the negative values (sign magnitude)."""

    name: str
    bits: int
    values: Tuple[float, ...]
    max_finite: float

    def table(self, device=None) -> torch.Tensor:
        """Every code's value as a float64 tensor, indexed by code.

        Args:
            device: where the table goes.

        Returns:
            The table.
        """
        return torch.tensor(self.values, dtype=F64, device=device)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Exact float64 value of every code."""
        return self.table(codes.device)[codes.long()]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Codes (int64) for float64 values: nearest representable magnitude, ties to the even
        code, saturating at max_finite. NaN is refused (FormatError), never silently mapped."""
        x = x.to(F64)
        if torch.isnan(x).any():
            raise FormatError(f"{self.name}: cannot encode NaN")
        half = 1 << (self.bits - 1)
        mags = self.table(x.device)[:half]
        finite = torch.isfinite(mags)
        mags = mags[finite]                      # increasing, codes 0 .. len - 1
        a = x.abs().clamp(max=self.max_finite)
        hi = torch.searchsorted(mags, a).clamp(max=mags.numel() - 1)
        lo = (hi - 1).clamp(min=0)
        dlo = a - mags[lo]
        dhi = mags[hi] - a
        pick_hi = (dhi < dlo) | ((dhi == dlo) & (hi % 2 == 0))
        code = torch.where(pick_hi, hi, lo)
        code = torch.where(a == mags[hi], hi, code)
        neg = (x < 0) & (code != 0)
        return code + neg.long() * half

    def ambiguous(self, x: torch.Tensor, rel: float) -> torch.Tensor:
        """True where x lies within `rel` (relative) of a rounding midpoint, or of the
        saturation point: a kernel that rounded x once in float32 before encoding may legally
        pick the other code there (double rounding), so a mismatch is not counted as a bug."""
        x = x.to(F64).abs()
        half = 1 << (self.bits - 1)
        mags = self.table(x.device)[:half]
        mags = mags[torch.isfinite(mags)]
        mids = (mags[1:] + mags[:-1]) / 2
        i = torch.searchsorted(mids, x).clamp(max=mids.numel() - 1)
        near = (x - mids[i]).abs() <= rel * x
        j = (i - 1).clamp(min=0)
        near |= (x - mids[j]).abs() <= rel * x
        return near


def _minifloat(name: str, ebits: int, mbits: int, bias: int, ieee_special: bool,
               fn_nan_only: bool) -> Codec:
    vals = []
    for code in range(1 << (1 + ebits + mbits)):
        s = code >> (ebits + mbits)
        e = (code >> mbits) & ((1 << ebits) - 1)
        m = code & ((1 << mbits) - 1)
        emax = (1 << ebits) - 1
        if ieee_special and e == emax:
            v = math.inf if m == 0 else math.nan
        elif fn_nan_only and e == emax and m == (1 << mbits) - 1:
            v = math.nan
        elif e == 0:
            v = m * 2.0 ** (1 - bias - mbits)
        else:
            v = (1 + m / 2 ** mbits) * 2.0 ** (e - bias)
        vals.append(-v if s else v)
    finite = [abs(v) for v in vals if math.isfinite(v)]
    # sign magnitude codes: the negative half is the sign bit plus the positive code
    return Codec(name, 1 + ebits + mbits, tuple(vals), max(finite))


E4M3 = _minifloat("e4m3", 4, 3, 7, ieee_special=False, fn_nan_only=True)     # max 448
E5M2 = _minifloat("e5m2", 5, 2, 15, ieee_special=True, fn_nan_only=False)    # max 57344
E2M1 = _minifloat("e2m1", 2, 1, 1, ieee_special=False, fn_nan_only=False)    # max 6
FP8 = {"e4m3": E4M3, "e5m2": E5M2}


def _fnuz(name: str, ebits: int, mbits: int, bias: int) -> Codec:
    """An FP8 "fnuz" table (finite, no negative zero): every pattern is a finite value except
    the one that would be negative zero (sign bit only, 0x80), which is the single NaN. There is
    no infinity. The same bits mean other values than in the OCP formats (E4M3FNUZ has bias 8, so
    a normal code is worth half its OCP E4M3 value)."""
    vals = []
    for code in range(1 << (1 + ebits + mbits)):
        s = code >> (ebits + mbits)
        e = (code >> mbits) & ((1 << ebits) - 1)
        m = code & ((1 << mbits) - 1)
        if s and e == 0 and m == 0:
            vals.append(math.nan)
            continue
        v = m * 2.0 ** (1 - bias - mbits) if e == 0 else (1 + m / 2 ** mbits) * 2.0 ** (e - bias)
        vals.append(-v if s else v)
    return Codec(name, 1 + ebits + mbits, tuple(vals), max(abs(v) for v in vals if math.isfinite(v)))


E4M3FNUZ = _fnuz("e4m3fnuz", 4, 3, 8)        # max 240 (AMD MI300 class, gfx942)
E5M2FNUZ = _fnuz("e5m2fnuz", 5, 2, 16)       # max 57344
E4M3B11FNUZ = _fnuz("e4m3b11fnuz", 4, 3, 11)  # max 30 (ml_dtypes, XLA)
# IEEE style E4M3 (ml_dtypes float8_e4m3): exponent 15 holds Inf and NaN, max 240
E4M3IEEE = _minifloat("e4m3ieee", 4, 3, 7, ieee_special=True, fn_nan_only=False)


def e8m0_decode(codes: torch.Tensor) -> torch.Tensor:
    """E8M0 scale: 2^(code - 127); code 255 is NaN."""
    c = codes.long()
    v = pow2(c - 127)
    return torch.where(c == 255, torch.full_like(v, math.nan), v)


def pow2(e: torch.Tensor) -> torch.Tensor:
    """2^e exactly as float64, built from the exponent bits. torch.pow(2.0, e) and torch.ldexp
    on CUDA are not exact for every e (2^-19 came back as 2^-19 (1 - 2^-53) on torch 2.11,
    found when the quantizer check called a correct MXFP4 kernel wrong)."""
    e = e.long()
    if bool(((e < -1022) | (e > 1023)).any()):
        raise FormatError("pow2: exponent outside the float64 normal range")
    return ((e + 1023) << 52).view(F64)


def round_half_even_int(x: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """Integer codes: round half to even (torch.round is half to even), then clamp."""
    return torch.round(x.to(F64)).clamp(lo, hi).long()


def div_f32_rn(a: torch.Tensor, d: float) -> torch.Tensor:
    """a / d correctly rounded to float32 (a any float tensor, d a nonzero float).

    PyTorch on CUDA divides a tensor by a Python scalar as a multiplication by the rounded
    reciprocal, which is one float32 ulp off for some inputs (37 of 64 rows of a float16 tensor
    divided by 448, measured on torch 2.11). Here the float64 quotient is rounded to float32 and
    then its two float32 neighbours are compared exactly (products of a float32 and a short
    constant are exact in float64)."""
    a64 = a.to(F64)
    q = (a64 / d).to(torch.float32)
    best = q
    berr = (q.to(F64) * d - a64).abs()
    for direction in (math.inf, -math.inf):
        c = torch.nextafter(q, torch.full_like(q, direction))
        e = (c.to(F64) * d - a64).abs()
        even = (c.view(torch.int32) & 1) == 0
        take = (e < berr) | ((e == berr) & even)
        best = torch.where(take, c, best)
        berr = torch.where(take, e, berr)
    return best


# ----------------------------------------------------------------------------- weight formats


@dataclass(frozen=True)
class Format:
    """A parsed format spec (see the module docstring for the table)."""

    kind: str                 # int8, int8_dyn, int4, fp8, nvfp4, mxfp4
    group: int = 0            # INT4 group, FP4 block, FP8 block (inputs per scale); 0 = channel
    elem: str = ""            # e4m3 or e5m2 for fp8
    scale: str = "channel"    # fp8 weight scale: channel, tensor or block
    spec: str = ""
    zp: bool = False          # int4 with a zero point per group (asymmetric)
    nbits: int = 0            # affine: bits per code (1 to 8)
    div: int = 1              # affine: the value is (u - z) * s / div

    @property
    def activations(self) -> bool:
        """True when activations are quantized too (W8A8 FP8 and INT8, W4A4 FP4)."""
        return self.kind in ("fp8", "nvfp4", "mxfp4", "int8_dyn")

    @property
    def bits(self) -> int:
        """Bits per stored element."""
        if self.kind == "affine":
            return self.nbits
        return {"int8": 8, "int8_dyn": 8, "int4": 4, "fp8": 8, "nvfp4": 4, "mxfp4": 4, "nf4": 4}[self.kind]


SPECS = ("int8", "int4:g32", "int4:g64", "int4:g128", "fp8_e4m3:channel", "fp8_e4m3:tensor",
         "fp8_e5m2:channel", "fp8_e5m2:tensor", "nvfp4", "mxfp4", "int8_dyn", "int4:g32:zp",
         "int4:g64:zp", "int4:g128:zp", "fp8_e4m3:b128", "nf4")
FP8_BLOCK = 128
NF4_BLOCK = 64
# NF4: the 16 levels of the 4 bit normal float format as float32 values (code c -> NF4[c]), the
# values bitsandbytes checkpoints store as their quant_map; a weight is NF4[c] times its block's
# float32 absmax (64 elements per block, row major over [N, K]).
NF4 = (-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
       -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
       0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0)


def nf4_table(device=None) -> torch.Tensor:
    """The NF4 levels, each a float32 value, as float64 (exact)."""
    return torch.tensor(NF4, dtype=torch.float32, device=device).to(F64)


def parse(spec: str) -> Format:
    """Parse a quantization format spec.

    Args:
        spec: ``int8``, ``int8_dyn``, ``int4[:gN][:zp]``, ``fp8_e4m3`` or ``fp8_e5m2`` with
            ``:channel`` or ``:tensor``, ``fp8_e4m3:b128``, or one of the other specs the module
            defines.

    Returns:
        The ``Format``.

    Raises:
        FormatError: for a spec Truestar does not define or a group size other than 32, 64 or 128.
    """
    s = spec.strip().lower()
    if s == "int8":
        return Format("int8", 0, spec=s)
    if s == "int8_dyn":
        return Format("int8_dyn", 0, spec=s)
    if s.startswith("int4"):
        g = 128
        parts = s.split(":")[1:]
        zp = bool(parts) and parts[-1] == "zp"
        if zp:
            parts = parts[:-1]
        if len(parts) > 1:
            raise FormatError(f"{spec!r}: write int4:g128 or int4:g128:zp")
        if parts:
            part = parts[0]
            if not part.startswith("g") or not part[1:].isdigit():
                raise FormatError(f"{spec!r}: write int4:g32, int4:g64 or int4:g128 (then :zp)")
            g = int(part[1:])
        if g not in (32, 64, 128):
            raise FormatError(f"{spec!r}: INT4 group must be 32, 64 or 128, got {g}")
        return Format("int4", g, spec=f"int4:g{g}" + (":zp" if zp else ""), zp=zp)
    if s.startswith("fp8"):
        head, _, sc = s.partition(":")
        elem = head[4:] if head.startswith("fp8_") else "e4m3"
        sc = sc or "channel"
        if sc == "b128" and elem == "e4m3":
            return Format("fp8", FP8_BLOCK, elem=elem, scale="block", spec="fp8_e4m3:b128")
        if elem not in FP8 or sc not in ("channel", "tensor"):
            raise FormatError(f"{spec!r}: write fp8_e4m3 or fp8_e5m2, then :channel or :tensor, "
                              "or fp8_e4m3:b128")
        return Format("fp8", 0, elem=elem, scale=sc, spec=f"fp8_{elem}:{sc}")
    if s == "nvfp4":
        return Format("nvfp4", 16, elem="e2m1", spec=s)
    if s == "mxfp4":
        return Format("mxfp4", 32, elem="e2m1", spec=s)
    if s == "nf4":
        return Format("nf4", NF4_BLOCK, spec=s)
    if s.startswith("affine"):
        return _parse_affine(spec, s)
    raise FormatError(f"unknown format {spec!r}; known: {', '.join(SPECS)}")


def _parse_affine(spec: str, s: str) -> Format:
    """`affineB:gG` or `affineB:gG:dD` (B bits 1..8, G inputs per group, 0 = per output channel,
    D a positive integer divisor)."""
    parts = s.split(":")
    head = parts[0][len("affine"):]
    bad = FormatError(f"{spec!r}: write affineB:gG or affineB:gG:dD (B bits 1 to 8, G inputs per "
                      "group or 0 for one per channel, D a positive integer)")
    if not head.isdigit() or not 1 <= int(head) <= 8 or len(parts) not in (2, 3):
        raise bad
    if not parts[1].startswith("g") or not parts[1][1:].isdigit():
        raise bad
    div = 1
    if len(parts) == 3:
        if not parts[2].startswith("d") or not parts[2][1:].isdigit() or int(parts[2][1:]) < 1:
            raise bad
        div = int(parts[2][1:])
    b, g = int(head), int(parts[1][1:])
    return Format("affine", g, spec=f"affine{b}:g{g}" + (f":d{div}" if div != 1 else ""), nbits=b, div=div)


@dataclass
class QuantWeight:
    """A quantized [N, K] weight in the layout its kernel reads.

    * int8: `data` int8 [N, K]; `scale` float32 [N].
    * int4: `data` uint8 [N, K / 2]. Within each group of G inputs, byte j holds input j in its
      low nibble and input j + G / 2 in its high nibble (two's complement). The kernel then
      needs no interleave: the low nibbles of a group are its first half, the high its second.
      `scale` float16 [N, K / G].
    * int4 with `:zp`: the same packing of unsigned codes u in [0, 15]; `zero` uint8 [N, K / G]
      in [0, 15]; the value is (u - zero) * scale.
    * int8_dyn: as int8.
    * fp8: `data` float8 [N, K]; `scale` float32 [N] (channel), [1] (tensor) or
      [ceil(N / 128), K / 128] (block).
    * `perm` (optional, int64 [K]): kernel input k is model input perm[k] (GPTQ act order). Every
      decoding method below returns the model's input order; `data`, `scale` and `zero` are in
      kernel order.
    * nvfp4: `data` uint8 [N, K / 2], two E2M1 codes per byte, input 2i in the low nibble (the
      layout of `tl.dot_scaled`); `scale` float8_e4m3fn [N, K / 16]; `tensor_scale` float32.
    * mxfp4: `data` as nvfp4; `scale` uint8 E8M0 codes [N, K / 32].
    * affine: `data` uint8 [N, K B / 8]: each row's codes as a little endian bit stream, code k at
      bit k B (byte k B // 8, from bit k B % 8 up, crossing into the next byte where it must);
      `scale` and `zero` float32 [N, K / G] ([N, 1] for g0); the value is (u - zero) * scale / div.
    """

    fmt: Format
    shape: Tuple[int, int]
    data: torch.Tensor
    scale: torch.Tensor
    tensor_scale: Optional[torch.Tensor] = None
    meta: Dict[str, float] = field(default_factory=dict)
    zero: Optional[torch.Tensor] = None
    perm: Optional[torch.Tensor] = None

    def _model_order(self, t: torch.Tensor) -> torch.Tensor:
        """[N, K] in kernel order to the model's input order."""
        if self.perm is None:
            return t
        out = torch.empty_like(t)
        out[:, self.perm.to(t.device)] = t
        return out

    # -------------------------------------------------------------- exact decoding

    def codes(self) -> torch.Tensor:
        """Element codes as int64 [N, K] in the model's input order (INT values for int8 / int4,
        the unsigned codes for int4 with a zero point, format codes for fp8 / fp4)."""
        return self._model_order(self._codes())

    def _codes(self) -> torch.Tensor:
        N, K = self.shape
        k = self.fmt.kind
        if k == "affine":
            return unpack_codes(self.data, self.fmt.bits)
        if k in ("int8", "int8_dyn"):
            return self.data.long()
        if k in ("int4", "nf4"):
            G = self.fmt.group
            b = self.data.view(torch.uint8).long().view(N, K // G, G // 2)
            lo = b & 15
            hi = b >> 4
            q = torch.cat([lo, hi], dim=2).view(N, K)
            if self.fmt.zp or k == "nf4":
                return q
            return torch.where(q >= 8, q - 16, q)
        if k == "fp8":
            return self.data.view(torch.uint8).long()
        b = self.data.long()
        return torch.stack([b & 15, b >> 4], dim=2).view(N, K)

    def scales_f64(self) -> torch.Tensor:
        """Per element scale as float64 [N, K] (exact), in the model's input order."""
        return self._model_order(self._scales())

    def zeros_f64(self) -> torch.Tensor:
        """Per element zero point as float64 [N, K] (0 for symmetric formats), model order."""
        N, K = self.shape
        if self.zero is None:
            return torch.zeros((N, K), dtype=F64, device=self.data.device)
        z = self.zero.to(F64).repeat_interleave(self.fmt.group or K, dim=1)
        return self._model_order(z)

    def _scales(self) -> torch.Tensor:
        N, K = self.shape
        k = self.fmt.kind
        if k == "fp8" and self.fmt.scale == "block":
            B = self.fmt.group
            s = self.scale.to(F64).repeat_interleave(B, dim=0)[:N]
            return s.repeat_interleave(B, dim=1)
        if k in ("int8", "int8_dyn", "fp8"):
            s = self.scale.to(F64)
            s = s.expand(N) if s.numel() == 1 else s
            return s[:, None].expand(N, K)
        if k == "affine":
            return self.scale.to(F64).repeat_interleave(self.fmt.group or K, dim=1)
        if k == "nvfp4":
            s = E4M3.decode(self.scale.view(torch.uint8)) * self.tensor_scale.to(F64)
        elif k == "mxfp4":
            s = e8m0_decode(self.scale)
        else:
            s = self.scale.to(F64)
        return s.repeat_interleave(self.fmt.group, dim=1)

    def elements_f64(self) -> torch.Tensor:
        """Decoded element values (before scaling, zero point subtracted), float64 [N, K]."""
        k = self.fmt.kind
        c = self.codes()
        if k in ("int8", "int8_dyn", "int4", "affine"):
            return c.to(F64) - self.zeros_f64()
        if k == "fp8":
            return FP8[self.fmt.elem].decode(c)
        if k == "nf4":
            return nf4_table(c.device)[c]
        return E2M1.decode(c)

    def dequantize(self) -> torch.Tensor:
        """The weight the format promises, exactly, as float64 [N, K] (affine with a divisor:
        the float64 nearest it, one rounding)."""
        w = self.elements_f64() * self.scales_f64()
        return w / self.fmt.div if self.fmt.div != 1 else w

    def nbytes(self) -> int:
        """Bytes the weight takes as stored: data, scales, zero points (4 bit ones packed two per byte) and
        a tensor scale.
        """
        n = self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size()
        if self.zero is not None and self.fmt.kind == "affine":
            n += self.zero.numel() * self.zero.element_size()
        elif self.zero is not None:
            n += (self.zero.numel() + 1) // 2         # 4 bit zero points as stored in checkpoints
        return n + (4 if self.tensor_scale is not None else 0)

    def rows(self, r0: int, r1: int) -> "QuantWeight":
        """Output channels r0 .. r1 - 1 as their own weight (a fused qkv or gate_up projection
        split by rows): the same codes, scales and zero points, nothing requantized. Block FP8
        splits only at multiples of its 128 row blocks (FormatError otherwise)."""
        N, K = self.shape
        if not (0 <= r0 < r1 <= N):
            raise FormatError(f"rows {r0}..{r1} outside [0, {N})")
        f = self.fmt
        if f.kind == "fp8" and f.scale == "block":
            B = f.group
            if r0 % B or (r1 % B and r1 != N):
                raise FormatError(f"{f.spec}: a split at rows {r0}..{r1} cuts a {B} row scale block")
            scale = self.scale[r0 // B: -(-r1 // B)]
        elif f.kind == "fp8" and f.scale == "tensor":
            scale = self.scale
        else:
            scale = self.scale[r0:r1]
        zero = None if self.zero is None else self.zero[r0:r1]
        return QuantWeight(f, (r1 - r0, K), self.data[r0:r1].contiguous(), scale.contiguous(),
                           self.tensor_scale, dict(self.meta),
                           None if zero is None else zero.contiguous(), self.perm)

    def to(self, device) -> "QuantWeight":
        """The same weight with every tensor on `device`."""
        mv = lambda t: None if t is None else t.to(device)
        return QuantWeight(self.fmt, self.shape, mv(self.data), mv(self.scale),
                           mv(self.tensor_scale), dict(self.meta), mv(self.zero), mv(self.perm))


def _amax_groups(w: torch.Tensor, g: int) -> torch.Tensor:
    N, K = w.shape
    return w.view(N, K // g, g).abs().amax(dim=2)


def quantize_weight(w: torch.Tensor, spec) -> QuantWeight:
    """Quantize a float weight [N, K] (any float dtype; computed in float64) into `spec`.

    Scales are computed in float64 and stored in the format's scale dtype; element codes are then
    computed against the stored scale, so `dequantize()` is exactly what the kernel must compute
    with. A scale of zero (an all zero group) stores codes 0."""
    fmt = parse(spec) if isinstance(spec, str) else spec
    if w.dim() != 2:
        raise FormatError(f"weights must be 2D [N, K], got shape {tuple(w.shape)}")
    if not w.dtype.is_floating_point:   # a complex weight would lose its imaginary part in .to(F64)
        raise FormatError(f"[TS2192] quantize_weight needs a real floating point weight, got {w.dtype}")
    N, K = w.shape
    dev = w.device
    w64 = w.detach().to(F64)
    if fmt.group and K % fmt.group:
        raise FormatError(f"{fmt.spec}: the input dim {K} is not a multiple of the block {fmt.group}")
    if fmt.kind == "int4" and fmt.group % 2:
        raise FormatError("INT4 groups must be even")

    def safe_div(a, s):
        return torch.where(s > 0, a / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(a))

    if fmt.kind == "affine":
        return _quantize_affine(w64, fmt)
    if fmt.kind in ("int8", "int8_dyn"):
        s = (w64.abs().amax(dim=1) / 127).to(torch.float32)
        q = round_half_even_int(safe_div(w64, s.to(F64)[:, None]), -127, 127)
        return QuantWeight(fmt, (N, K), q.to(torch.int8).contiguous(), s.contiguous())
    if fmt.kind == "nf4":
        G = fmt.group
        am = _amax_groups(w64, G).to(torch.float32)
        amf = am.to(F64).repeat_interleave(G, dim=1)
        t = nf4_table(dev)
        y = safe_div(w64, amf)
        mids = (t[1:] + t[:-1]) / 2
        c = torch.searchsorted(mids, y.contiguous()).clamp(0, 15)
        return QuantWeight(fmt, (N, K), pack_int4(c, G), am.contiguous())
    if fmt.kind == "int4" and fmt.zp:
        G = fmt.group
        g = w64.view(N, K // G, G)
        lo = g.amin(dim=2).clamp(max=0)
        hi = g.amax(dim=2).clamp(min=0)
        s = ((hi - lo) / 15).to(torch.float16)
        if torch.isinf(s).any():
            raise FormatError("int4: a group scale overflows float16")
        s64 = s.to(F64)
        z = round_half_even_int(safe_div(-lo, s64), 0, 15)
        u = round_half_even_int(safe_div(w64, s64.repeat_interleave(G, dim=1))
                                + z.repeat_interleave(G, dim=1).to(F64), 0, 15)
        return QuantWeight(fmt, (N, K), pack_int4(u, G), s.contiguous(),
                           zero=z.to(torch.uint8).contiguous())
    if fmt.kind == "fp8" and fmt.scale == "block":
        B = fmt.group
        if K % B:
            raise FormatError(f"{fmt.spec}: the input dim {K} is not a multiple of {B}")
        NB = -(-N // B)
        pad = torch.zeros((NB * B, K), dtype=F64, device=dev)
        pad[:N] = w64
        am = pad.abs().view(NB, B, K // B, B).amax(dim=(1, 3))
        s = (am / E4M3.max_finite).to(torch.float32)
        sf = s.to(F64).repeat_interleave(B, dim=0)[:N].repeat_interleave(B, dim=1)
        c = E4M3.encode(safe_div(w64, sf))
        return QuantWeight(fmt, (N, K), c.to(torch.uint8).view(torch.float8_e4m3fn).contiguous(),
                           s.contiguous())
    if fmt.kind == "int4":
        G = fmt.group
        s = (_amax_groups(w64, G) / 7).to(torch.float16)
        if torch.isinf(s).any():
            raise FormatError("int4: a group scale overflows float16")
        sf = s.to(F64).repeat_interleave(G, dim=1)
        q = round_half_even_int(safe_div(w64, sf), -8, 7)
        u = (q & 15).view(N, K // G, G)
        packed = (u[:, :, : G // 2] | (u[:, :, G // 2:] << 4)).to(torch.uint8).view(N, K // 2)
        return QuantWeight(fmt, (N, K), packed.contiguous(), s.contiguous())
    if fmt.kind == "fp8":
        codec = FP8[fmt.elem]
        if fmt.scale == "channel":
            s = (w64.abs().amax(dim=1) / codec.max_finite).to(torch.float32)
            sf = s.to(F64)[:, None]
        else:
            s = (w64.abs().amax() / codec.max_finite).to(torch.float32).reshape(1)
            sf = s.to(F64).reshape(1, 1)
        c = codec.encode(safe_div(w64, sf.expand(N, K)))
        dt = torch.float8_e4m3fn if fmt.elem == "e4m3" else torch.float8_e5m2
        return QuantWeight(fmt, (N, K), c.to(torch.uint8).view(dt).contiguous(), s.contiguous())
    if fmt.kind in ("nvfp4", "mxfp4"):
        G = fmt.group
        am = _amax_groups(w64, G)
        ts = None
        if fmt.kind == "nvfp4":
            ts = (w64.abs().amax() / (E4M3.max_finite * E2M1.max_finite)).to(torch.float32)
            tsf = ts.to(F64)
            bcode = E4M3.encode(safe_div(am / E2M1.max_finite, tsf.expand_as(am)))
            sval = E4M3.decode(bcode) * tsf
            scale = bcode.to(torch.uint8).view(torch.float8_e4m3fn)
            ts = ts.reshape(1)
        else:
            bcode = mx_scale_code(am)
            sval = e8m0_decode(bcode)
            scale = bcode.to(torch.uint8)
        c = E2M1.encode(safe_div(w64, sval.repeat_interleave(G, dim=1)))
        packed = (c[:, 0::2] | (c[:, 1::2] << 4)).to(torch.uint8)
        return QuantWeight(fmt, (N, K), packed.contiguous(), scale.contiguous(), ts)
    raise FormatError(f"no quantizer for {fmt.spec}")


def _quantize_affine(w64: torch.Tensor, fmt: Format) -> QuantWeight:
    """Min max affine quantization per group: scale (max - min) / (2^B - 1) as float16 (stored
    as float32), integer zero round(-min / scale), codes round half to even of w / s + z; D = 1."""
    if fmt.div != 1:
        raise FormatError(f"{fmt.spec}: quantize_weight writes divisor 1 affine weights only")
    N, K = w64.shape
    G = fmt.group or K
    top = (1 << fmt.nbits) - 1
    g = w64.view(N, K // G, G)
    lo = g.amin(dim=2).clamp(max=0)
    hi = g.amax(dim=2).clamp(min=0)
    s = ((hi - lo) / top).to(torch.float16)
    if torch.isinf(s).any():
        raise FormatError(f"{fmt.spec}: a group scale overflows float16")
    s64 = s.to(F64)
    ok = s64 > 0
    z = torch.where(ok, torch.round(-lo / torch.where(ok, s64, torch.ones_like(s64))), torch.zeros_like(s64))
    z = z.clamp(0, top)
    sf = s64.repeat_interleave(G, dim=1)
    zf = z.repeat_interleave(G, dim=1)
    q = torch.where(sf > 0, w64 / torch.where(sf > 0, sf, torch.ones_like(sf)), torch.zeros_like(w64))
    u = round_half_even_int(q + zf, 0, top)
    if (K * fmt.bits) % 8:
        raise FormatError(f"{fmt.spec}: K B = {K * fmt.bits} bits per row is not a whole number of bytes")
    return QuantWeight(fmt, (N, K), pack_codes(u, fmt.bits), s.to(torch.float32).contiguous(),
                       zero=z.to(torch.float32).contiguous())


def pack_codes(u: torch.Tensor, bits: int) -> torch.Tensor:
    """Unsigned codes [N, K] (B bits each) packed along each row as a little endian bit stream:
    uint8 [N, K B / 8] (K B a multiple of 8). 8 bit codes stay one per byte."""
    N, K = u.shape
    if (K * bits) % 8:
        raise FormatError(f"{K} codes of {bits} bits are not a whole number of bytes")
    u = u.to(torch.int64)
    if bits == 8:
        return u.to(torch.uint8).contiguous()
    sh = torch.arange(bits, device=u.device)
    stream = ((u[:, :, None] >> sh) & 1).to(torch.uint8).reshape(N, K * bits // 8, 8)
    w = torch.arange(8, device=u.device, dtype=torch.uint8)
    return (stream << w).sum(dim=2, dtype=torch.int64).to(torch.uint8).contiguous()


def unpack_codes(data: torch.Tensor, bits: int) -> torch.Tensor:
    """The int64 codes [N, W 8 / B] of a packed uint8 [N, W] (``pack_codes``)."""
    d = data.view(torch.uint8)
    if bits == 8:
        return d.long()
    N, W = d.shape
    w = torch.arange(8, device=d.device, dtype=torch.uint8)
    stream = ((d[:, :, None] >> w) & 1).reshape(N, W * 8 // bits, bits).long()
    sh = torch.arange(bits, device=d.device)
    return (stream << sh).sum(dim=2)


def affine_weight(bits: int, group: int, u: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
                  div: int = 1, meta: Optional[Dict] = None, perm: Optional[torch.Tensor] = None) -> QuantWeight:
    """An `affineB:gG` weight from unpacked codes u [N, K] (kernel order): B bits per packed code when
    K B is a whole number of bytes, else 8 (the same values, one code per byte)."""
    N, K = u.shape
    if (K * bits) % 8:
        bits = 8
    spec = f"affine{bits}:g{group}" + (f":d{div}" if div != 1 else "")
    return QuantWeight(parse(spec), (N, K), pack_codes(u, bits), scale.to(torch.float32).contiguous(),
                       meta=dict(meta or {}), zero=zero.to(torch.float32).contiguous(), perm=perm)


def pack_int4(q: torch.Tensor, G: int) -> torch.Tensor:
    """Pack int64 codes [N, K] (two's complement or unsigned, low 4 bits used) into the kernel
    layout: in each group of G inputs, byte j holds input j (low nibble) and j + G / 2 (high)."""
    N, K = q.shape
    u = (q & 15).view(N, K // G, G)
    return (u[:, :, : G // 2] | (u[:, :, G // 2:] << 4)).to(torch.uint8).reshape(N, K // 2).contiguous()


def mx_scale_code(amax: torch.Tensor) -> torch.Tensor:
    """OCP MX shared scale for E2M1: 2^(floor(log2 amax) - 2), as an E8M0 code (127 + exponent),
    clamped to the E8M0 range; amax 0 gives the smallest scale."""
    a = amax.to(F64)
    e = torch.where(a > 0, torch.floor(torch.log2(torch.where(a > 0, a, torch.ones_like(a)))),
                    torch.full_like(a, -127.0)) - 2
    # log2 of a float64 can be off by one ulp near powers of two: correct it exactly
    p = pow2(e + 2)
    e = torch.where((a > 0) & (p > a), e - 1, e)
    e = torch.where((a > 0) & (p * 2 <= a), e + 1, e)
    return (e + 127).clamp(0, 254).long()


# ----------------------------------------------------------------------------- activations


@dataclass
class QuantAct:
    """Activations [M, K] quantized at run time by a kernel: element codes, per row or per block
    scales (and the NVFP4 tensor scale). The reference reads these exact codes and scales."""

    fmt: Format
    data: torch.Tensor          # float8 or int8 [M, K], or uint8 packed [M, K / 2]
    scale: torch.Tensor         # float32 [M] (fp8, int8_dyn), float32 [M, K/128] (fp8 block),
                                # float8_e4m3fn [M, K/16], uint8 [M, K/32]
    tensor_scale: Optional[torch.Tensor] = None

    def scales_f64(self) -> torch.Tensor:
        """Per element scale as float64 [M, K] (fp8 and int8_dyn)."""
        M, K = self.data.shape
        if self.fmt.kind == "fp8" and self.fmt.scale == "block":
            return self.scale.to(F64).repeat_interleave(self.fmt.group, dim=1)
        return self.scale.to(F64)[:, None].expand(M, K)

    def dequantize(self) -> torch.Tensor:
        """The activation values in float64: codes decoded and multiplied by their scales.

        Returns:
            The ``[M, K]`` tensor.
        """
        M = self.data.shape[0]
        k = self.fmt.kind
        if k == "int8_dyn":
            return self.data.to(F64) * self.scales_f64()
        if k == "fp8":
            c = self.data.view(torch.uint8).long()
            return FP8[self.fmt.elem].decode(c) * self.scales_f64()
        b = self.data.long()
        c = torch.stack([b & 15, b >> 4], dim=2).view(M, -1)
        if k == "nvfp4":
            s = E4M3.decode(self.scale.view(torch.uint8)) * self.tensor_scale.to(F64)
        else:
            s = e8m0_decode(self.scale)
        return E2M1.decode(c) * s.repeat_interleave(self.fmt.group, dim=1)

    def codes(self) -> torch.Tensor:
        """The element codes as int64, 4 bit codes unpacked (low nibble first).

        Returns:
            The ``[M, K]`` codes.
        """
        M = self.data.shape[0]
        if self.fmt.kind == "int8_dyn":
            return self.data.long()
        if self.fmt.kind == "fp8":
            return self.data.view(torch.uint8).long()
        b = self.data.long()
        return torch.stack([b & 15, b >> 4], dim=2).view(M, -1)
