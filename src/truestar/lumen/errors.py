"""Error codes of Lumen (TS1600 to TS1619, docs/LUMEN.md has the table)."""

from __future__ import annotations

CODES = {
    "TS1600": "kernel shape not supported by the Lumen PTX backend (Triton keeps it)",
    "TS1601": "operation without a Lumen lowering yet (libdevice style transcendental)",
    "TS1602": "MMA semantics not honored natively on the target arch",
    "TS1603": "translation validator: emitted PTX does not keep the declared reduction tree",
    "TS1604": "CUDA driver not available or a driver call failed",
    "TS1605": "PTX JIT (cuModuleLoadDataEx) failed",
    "TS1606": "launch config or resources invalid for the Lumen backend",
    "TS1607": "spec emulator: semantics not fully declared (native approximate op), no spec bits",
    "TS1608": "type error: implicit narrowing or an OCP / FNUZ format mixup",
    "TS1609": "invalid reduction tree",
    "TS1610": "Lumen requested but the kernel fell back to Triton",
    "TS1611": "device bits differ from the spec emulator",
    "TS1612": "AMD ISA sieve: the code object holds an instruction or a mode the program did not ask for",
    "TS1613": "pinned ROCm LLVM for Kiln missing, a different version, or a compile step failed",
}


class LumenError(Exception):
    """A Lumen error with a TS16xx code; the message is ``[code] msg`` and ``.code`` holds the code.

    Args:
        code: a key of ``CODES``; any other raises ValueError.
        msg: the message after the code.
    """

    def __init__(self, code: str, msg: str):
        if code not in CODES:  # a real check: asserts vanish under python -O
            raise ValueError(f"unknown Lumen code {code!r} (known: TS1600 to TS1613)")
        self.code = code
        super().__init__(f"[{code}] {msg}")


class Unsupported(LumenError):
    """The kernel (or an op in it) has no Lumen lowering; the caller keeps Triton.

    Args:
        code: a key of ``CODES`` (TS1600 or TS1601 in practice).
        msg: the message after the code.
    """


I32_MAX = (1 << 31) - 1

# PTX forms that need .target sm_80 or newer (ptxas refuses them for sm_75: the Kaggle T4 suite,
# 2026-11-29, 71 failures were ptxas or driver load errors on the first four; .NaN, the NaN keeping
# max and min of the row kernels since numerics03, failed the same way on a forced sm_75 compile)
SM80_FORMS = ("cp.async", ".bf16", ".tf32", "f16x2.f32", ".NaN")


def require_sm80_forms(ptx_text: str, arch: str, what: str) -> None:
    """Refuse (TS1600, Triton keeps the call) a PTX text that uses an sm_80 form when the target
    is older (sm_75 T4, sm_70), before ptxas or the driver fails on it."""
    try:
        major = int(arch.replace("sm_", "").rstrip("a")) // 10
    except ValueError:
        return
    if major >= 8:
        return
    used = [f for f in SM80_FORMS if f in ptx_text]
    if used:
        raise Unsupported("TS1600", f"{what}: Lumen PTX uses {', '.join(used)}, which needs sm_80 or "
                                    f"newer; this GPU is {arch} (Triton keeps the call)")


def refuse_over_i32(t, name: str) -> None:
    """Refuse (TS1600, Triton keeps the call) a tensor whose largest element offset from its data
    pointer does not fit a signed 32 bit integer. Lumen's tile kernels and GEMMs compute element
    offsets in 32 bit registers (mad.lo.s32 / mad.lo.u32) before widening them to bytes, so such
    an offset would wrap and address memory outside the tensor."""
    if not t.numel():
        return
    span = sum((s - 1) * st for s, st in zip(t.shape, t.stride()) if s > 1)
    if span > I32_MAX:
        raise Unsupported("TS1600", f"{name}: largest element offset {span} does not fit 32 bit "
                                    f"offsets (at most {I32_MAX})")


class ValidationError(LumenError):
    """A translation validator found emitted PTX that does not keep the declared semantics (TS1603).

    Args:
        code: a key of ``CODES``.
        msg: the message after the code.
    """


class DriverError(LumenError):
    """The CUDA driver is missing or a driver call failed (TS1604), or the PTX JIT failed (TS1605).

    Args:
        code: a key of ``CODES``.
        msg: the message after the code.
    """
