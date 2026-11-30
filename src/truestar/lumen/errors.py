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
}


class LumenError(Exception):
    """A Lumen error with a TS16xx code."""

    def __init__(self, code: str, msg: str):
        if code not in CODES:  # a real check: asserts vanish under python -O
            raise ValueError(f"unknown Lumen code {code!r} (known: TS1600 to TS1611)")
        self.code = code
        super().__init__(f"[{code}] {msg}")


class Unsupported(LumenError):
    """The kernel (or an op in it) has no Lumen lowering; the caller keeps Triton."""


class ValidationError(LumenError):
    pass


class DriverError(LumenError):
    pass
