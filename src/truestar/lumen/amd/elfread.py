"""A small ELF64 little endian reader for AMDGPU code objects: sections, symbols, and the 64 byte
kernel descriptor at each ``<kernel>.kd`` symbol, decoded field by field.

Layouts follow the ELF64 specification (System V gABI) and LLVM's AMDGPUUsage "Kernel Descriptor"
tables (https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor, read 2026-12-09).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List

from ..errors import LumenError

EM_AMDGPU = 224


@dataclass
class Section:
    """One section header: name, type, load address, file offset, size, link and entry size."""
    name: str
    type: int
    addr: int
    offset: int
    size: int
    link: int
    entsize: int


@dataclass
class Symbol:
    """One symbol table entry: name, value (address), size, info byte and section index."""
    name: str
    value: int
    size: int
    info: int
    shndx: int


def _bits(word: int, lo: int, hi: int) -> int:
    return (word >> lo) & ((1 << (hi - lo + 1)) - 1)


@dataclass
class Descriptor:
    """The fields of one kernel descriptor that Kiln's checks read."""
    group_segment_fixed_size: int
    private_segment_fixed_size: int
    kernarg_size: int
    rsrc1: int
    rsrc2: int
    rsrc3: int
    properties: int

    @property
    def round_mode_32(self) -> int:
        """FLOAT_ROUND_MODE_32, COMPUTE_PGM_RSRC1 bits 13:12 (0 is round to nearest even)."""
        return _bits(self.rsrc1, 12, 13)

    @property
    def round_mode_16_64(self) -> int:
        """FLOAT_ROUND_MODE_16_64, bits 15:14."""
        return _bits(self.rsrc1, 14, 15)

    @property
    def denorm_mode_32(self) -> int:
        """FLOAT_DENORM_MODE_32, bits 17:16 (3: no flush of source or result denormals)."""
        return _bits(self.rsrc1, 16, 17)

    @property
    def denorm_mode_16_64(self) -> int:
        """FLOAT_DENORM_MODE_16_64, bits 19:18."""
        return _bits(self.rsrc1, 18, 19)

    @property
    def dx10_clamp(self) -> int:
        """ENABLE_DX10_CLAMP (GFX9 to GFX11), bit 21."""
        return _bits(self.rsrc1, 21, 21)

    @property
    def ieee_mode(self) -> int:
        """ENABLE_IEEE_MODE (GFX9 to GFX11), bit 23."""
        return _bits(self.rsrc1, 23, 23)

    @property
    def fp16_ovfl(self) -> int:
        """FP16_OVFL (GFX9 and later), bit 26."""
        return _bits(self.rsrc1, 26, 26)

    @property
    def wave32(self) -> int:
        """ENABLE_WAVEFRONT_SIZE32 (GFX10 and later), kernel code properties bit 10."""
        return _bits(self.properties, 10, 10)

    @property
    def vgpr_granules(self) -> int:
        """GRANULATED_WORKITEM_VGPR_COUNT, bits 5:0."""
        return _bits(self.rsrc1, 0, 5)


class Elf:
    """An ELF64 little endian file read from bytes.

    Raises:
        LumenError: TS1613 when the bytes are not an ELF64 little endian AMDGPU object.
    """

    def __init__(self, data: bytes):
        self.data = data
        if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            raise LumenError("TS1613", "not an ELF64 little endian file")
        (self.type, self.machine, _ver, _entry, _phoff, shoff, _flags, _ehsize, _phentsize, _phnum,
         shentsize, shnum, shstrndx) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
        if self.machine != EM_AMDGPU:
            raise LumenError("TS1613", f"ELF machine {self.machine} is not AMDGPU ({EM_AMDGPU})")
        self.flags = _flags
        raw = []
        for i in range(shnum):
            raw.append(struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize))
        names = raw[shstrndx]
        self.sections: List[Section] = []
        for (nm, ty, _fl, addr, off, size, link, _info, _al, ent) in raw:
            self.sections.append(Section(self._str(names[4], nm), ty, addr, off, size, link, ent))
        self.symbols: List[Symbol] = []
        for s in self.sections:
            if s.type in (2, 11):          # SHT_SYMTAB, SHT_DYNSYM
                strtab = self.sections[s.link]
                for j in range(s.size // 24):
                    nm, info, _other, shndx, value, size = struct.unpack_from("<IBBHQQ", data, s.offset + 24 * j)
                    self.symbols.append(Symbol(self._str(strtab.offset, nm), value, size, info, shndx))

    def _str(self, base: int, off: int) -> str:
        end = self.data.index(b"\0", base + off)
        return self.data[base + off:end].decode("ascii", "replace")

    def section(self, name: str) -> Section:
        """The section of a name.

        Args:
            name: the section name, such as ``.text``.

        Raises:
            KeyError: when no section has the name.
        """
        for s in self.sections:
            if s.name == name:
                return s
        raise KeyError(name)

    def _file_offset(self, addr: int) -> int:
        for s in self.sections:
            if s.type != 8 and s.addr <= addr < s.addr + s.size:     # not SHT_NOBITS
                return s.offset + (addr - s.addr)
        raise LumenError("TS1613", f"address 0x{addr:x} is in no section with file bytes")

    def descriptors(self) -> Dict[str, Descriptor]:
        """{kernel name: its kernel descriptor} for every ``<name>.kd`` symbol."""
        out = {}
        for sym in self.symbols:
            if sym.name.endswith(".kd") and sym.size == 64:
                off = self._file_offset(sym.value)
                (g, p, ka, _r0, _entry, _r1, _r2, _r3, rsrc3, rsrc1, rsrc2, props, _pre, _r4) = struct.unpack_from(
                    "<IIIIqQQIIIIHHI", self.data, off)
                out[sym.name[:-3]] = Descriptor(g, p, ka, rsrc1, rsrc2, rsrc3, props)
        return out
