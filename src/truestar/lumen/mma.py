"""Typed MMA accumulation semantics and the per arch table of what each chip honors natively.

`sem` of an MMA is one of

* Fdpa(width, align, round): the fused dot product model (Khattak and Mikaitis, ACM TACO 2026;
  MMA-Sim): `width` exact products and the accumulator aligned to `align` fraction bits below
  the largest exponent, cut, summed exactly, rounded once (`rz` on NVIDIA).
* IeeeFmaChain(): sequential IEEE float32 FMAs in K order; the same bits on every IEEE device.
* ExactRoundOnce(): the exact dot product rounded once (integer slice MMA, planned for E9; the
  emulator already gives its bits).
* Native(): whatever the chip does. Lumen's default for half precision (owner decision
  2026-11-25): the compiler names the arch's model and reports which chips give identical bits.

A chain of MMA instructions along K (mma_chain) rounds into the float32 accumulator once per
instruction, in K order. `emulate_chain` gives those bits on the CPU (through the bit accurate
unit models of truestar.devsim.tensorcore), and `same_bits_archs` the chips whose native model
equals a given one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .errors import LumenError


@dataclass(frozen=True)
class Fdpa:
    """A fused dot product accumulate data path: ``width`` products summed per step, aligned to
    ``align`` bits, cut by ``round`` (rz by default), with an optional exponent floor.
    """
    width: int
    align: int
    round: str = "rz"
    floor_exp: Optional[int] = None

    def __str__(self):
        return f"fdpa(width={self.width}, align={self.align}, round={self.round})"


@dataclass(frozen=True)
class IeeeFmaChain:
    """A chain of IEEE fused multiply adds, each rounded once."""
    def __str__(self):
        return "ieee_fma_chain"


@dataclass(frozen=True)
class ExactRoundOnce:
    """The exact sum rounded once."""
    def __str__(self):
        return "exact_round_once"


@dataclass(frozen=True)
class Native:
    """Whatever the native instruction does, named by arch and instruction."""
    arch: str = ""
    instr: str = ""

    def __str__(self):
        return f"native({self.arch}.{self.instr})" if self.arch else "native"


# devsim generation names per compute capability (the unit tables live in devsim/tensorcore.py,
# seeded from TACO Table 3; sm_89 and sm_120 confirmed by Truestar's own probes, xchip)
ARCH_GEN = {"sm_80": "a100", "sm_86": "a100", "sm_89": "ada", "sm_90": "h100", "sm_100": "b200",
            "sm_120": "sm120"}
INSTR = {"f16": "mma.sync.m16n8k16.f32.f16.f16.f32", "bf16": "mma.sync.m16n8k16.f32.bf16.bf16.f32",
         "tf32": "mma.sync.m16n8k8.f32.tf32.tf32.f32"}
_FMT = {"f16": "fp16", "bf16": "bf16", "tf32": "tf32"}


def native_model(arch: str, fmt: str) -> Fdpa:
    """The fdpa model the arch's mma.sync implements for operand format fmt (f16, bf16, tf32)."""
    from ..devsim import tensorcore as tc
    gen = ARCH_GEN.get(arch)
    if gen is None:
        raise LumenError("TS1602", f"no tensor core model for {arch}; known: {', '.join(ARCH_GEN)}")
    u = tc.unit_for(gen, _FMT[fmt])
    return Fdpa(u.group, u.frac_bits + 0, u.cut, u.floor_exp)


def honors(sem, arch: str, fmt: str) -> bool:
    """True when the arch's hardware MMA computes exactly `sem` for operand format fmt."""
    if isinstance(sem, (Native, IeeeFmaChain)):
        return True          # ieee_fma_chain runs on the FMA pipe, native is by definition
    if isinstance(sem, ExactRoundOnce):
        return False         # needs the integer slice lowering (E9)
    m = native_model(arch, fmt)
    return (m.width, m.align, m.round) == (sem.width, sem.align, sem.round)


def same_bits_archs(arch: str, fmt: str) -> List[str]:
    """Every known arch whose native MMA model for fmt equals arch's: the chips on which a
    `native` half precision kernel compiled here gives identical bits (with the same K order)."""
    m = native_model(arch, fmt)
    out = []
    for a in ARCH_GEN:
        try:
            m2 = native_model(a, fmt)
        except Exception:
            continue
        if (m2.width, m2.align, m2.round, m2.floor_exp) == (m.width, m.align, m.round, m.floor_exp):
            out.append(a)
    return out


def resolve(sem, arch: str, fmt: str):
    """Native -> the arch's named model; a declared class the arch cannot honor -> TS1602."""
    if isinstance(sem, Native):
        return Native(arch, INSTR.get(fmt, "fma"))
    if not honors(sem, arch, fmt):
        raise LumenError("TS1602", f"{sem} is not honored natively by {arch} for {fmt} "
                                   f"(its model is {native_model(arch, fmt)}); emulation is E9 work")
    return sem


def emulate_chain(a: np.ndarray, b: np.ndarray, sem, arch: str, fmt: str,
                  kstep: Optional[int] = None) -> np.ndarray:
    """Bits of an mma_chain over K: a [M, K], b [K, N] (values of fmt), float32 accumulator
    starting at +0, one rounding per instruction in K order. Returns float32."""
    from ..devsim import tensorcore as tc
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if isinstance(sem, IeeeFmaChain):
        from .spec import fma32
        acc = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
        for k in range(a.shape[1]):
            acc = fma32(a[:, k:k + 1], b[k:k + 1, :], acc)
        return acc
    if isinstance(sem, ExactRoundOnce):
        from .types import round_to
        return round_to("f32", a @ b, "rne").astype(np.float32)   # exact for K * 2^p < 2^53
    if isinstance(sem, Native):
        if arch not in ARCH_GEN:     # sm_75 and older: no tensor core model (was a bare KeyError)
            raise LumenError("TS1602", f"no tensor core model for {arch}; known: {', '.join(ARCH_GEN)}")
        unit = tc.unit_for(ARCH_GEN[arch], _FMT[fmt])
    else:
        unit = tc.MatrixUnit(str(sem), (_FMT[fmt],), "fp32", sem.width, sem.align, sem.round,
                             sem.round, sem.floor_exp)
    if kstep is not None and kstep % unit.group:
        raise LumenError("TS1602", f"K step {kstep} is not a multiple of the fused width {unit.group}")
    return tc.unit_matmul(a, b, None, unit, _FMT[fmt]).astype(np.float32)
