"""The pinned ROCm LLVM that Kiln compiles with, and one build: IR text -> relocatable object ->
linked code object (``ld.lld -shared``) -> disassembly and the decoded kernel descriptors.

The pin (`PIN`) is ROCm 10.2.0 (released 2026-11-18, https://rocm.docs.amd.com/en/latest/release/versions.html)
from AMD's apt repository for Ubuntu 24.04 (https://rocm.docs.amd.com/en/latest/install/rocm.html):
the package ``amdrocm-llvm10.2`` version 10.2.0-2, whose compiler reports
``AMD LLVM version 24.0.0git`` built from ROCm/llvm-project commit bdc35841c97f. That package ships
``clang``, ``opt``, ``ld.lld`` and ``llvm-objdump`` but no ``llc``; code generation then goes through
``clang -x ir ... -Xclang -disable-llvm-passes``, which hands the IR to the same AMDGPU backend llc
runs, with no middle end pass in front (so nothing reorders or fuses the IR before instruction
selection). When an ``llc`` sits next to the other tools it is used instead; both routes take the
same backend options.

``TRUESTAR_KILN_LLVM`` names the bin folder; without it the default install path is tried. A
different version is refused with TS1613 unless the caller asks for ``strict=False`` (the tests
record the version text in that case).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..errors import LumenError
from . import elfread
from .kiln import TRIPLE


@dataclass(frozen=True)
class Pin:
    """The pinned ROCm release, its LLVM package (version and deb SHA256), the compiler version text
    and commit, the apt repository line and the default bin folder."""
    rocm: str
    package: str
    package_version: str
    package_sha256: str
    llvm_version: str
    llvm_commit: str
    apt_repo: str
    default_bin: str


PIN = Pin(
    rocm="10.2.0",
    package="amdrocm-llvm10.2",
    package_version="10.2.0-2",
    package_sha256="f7aef5f955d375680fb7ebdbb40f245230fbd7ef303593968dec67c7366916e2",
    llvm_version="AMD LLVM version 24.0.0git",
    llvm_commit="bdc35841c97ff51400273b91d7bc05c96e19c2d9",
    apt_repo="https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/ stable main",
    default_bin="/opt/rocm/core-10.2/lib/llvm/bin",
)

# Backend options every Kiln build passes. The atomic optimizer rewrites atomics into wave level
# scans; Kiln emits no atomics, and the option keeps a future one from being reordered.
BACKEND_OPTS = ["-amdgpu-atomic-optimizer-strategy=None"]


def _exe(path: str) -> str:
    """The tool's file: ``path`` itself, or ``path.exe`` when only that exists (the Windows tarball of
    the same ROCm release, therock-dist-windows-*-10.2.0, ships ``lib\\llvm\\bin\\clang.exe``)."""
    if not os.path.isfile(path) and os.path.isfile(path + ".exe"):
        return path + ".exe"
    return path


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: List[str], what: str) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise LumenError("TS1613", f"{what} failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-4000:]}")
    return p.stdout


@dataclass
class Build:
    """One compiled kernel: the IR, the object, the code object, its disassembly and descriptors."""
    gfx: str
    ir: str
    asm: str
    hsaco: bytes
    disasm: str
    kd_disasm: str
    descriptors: Dict[str, elfread.Descriptor]
    commands: List[List[str]] = field(default_factory=list)


@dataclass
class Toolchain:
    """The tools found in one bin folder, with their version text and hashes."""
    bindir: str
    codegen: str              # "llc" or "clang"
    version_text: str
    hashes: Dict[str, str]

    def tool(self, name: str) -> str:
        """The path of one tool of the bin folder.

        Args:
            name: the tool's file name, such as ``ld.lld``.
        """
        return _exe(os.path.join(self.bindir, name))

    def _codegen_cmd(self, gfx: str, src: str, out: str, asm: bool) -> List[str]:
        if self.codegen == "llc":
            cmd = [self.tool("llc"), f"-mtriple={TRIPLE}", f"-mcpu={gfx}", "-O3",
                   "-filetype=asm" if asm else "-filetype=obj"] + BACKEND_OPTS
            return cmd + [src, "-o", out]
        # --no-default-config: ignore clang.cfg (ROCm's adds the ROCm path); -nogpulib: do not link the
        # device libraries (ocml, ockl, the oclc control files), which the driver otherwise merges into
        # the module before code generation
        cmd = [self.tool("clang"), "--no-default-config", "-nogpulib", "-x", "ir", f"--target={TRIPLE}",
               f"-mcpu={gfx}", "-O3", "-Xclang", "-disable-llvm-passes", "-S" if asm else "-c"]
        for o in BACKEND_OPTS:
            cmd += ["-mllvm", o]
        return cmd + [src, "-o", out]

    def build(self, ir: str, gfx: str, workdir: Optional[str] = None) -> Build:
        """Compile IR text for one target and read back everything the checks need.

        Raises:
            LumenError: TS1613 when a step fails (the message holds the command and its stderr).
        """
        own = workdir is None
        tmp = tempfile.TemporaryDirectory() if own else None
        d = tmp.name if own else workdir
        try:
            src = os.path.join(d, "k.ll")
            with open(src, "w", newline="\n") as f:
                f.write(ir)
            obj, s, hsaco = (os.path.join(d, n) for n in ("k.o", "k.s", "k.hsaco"))
            cmds = [self._codegen_cmd(gfx, src, s, True), self._codegen_cmd(gfx, src, obj, False),
                    [self.tool("ld.lld"), "-shared", obj, "-o", hsaco]]
            for c in cmds:
                _run(c, os.path.basename(c[0]))
            with open(s) as f:
                asm = f.read()
            with open(hsaco, "rb") as f:
                code = f.read()
            dis_cmd = [self.tool("llvm-objdump"), "-d", f"--mcpu={gfx}", hsaco]
            disasm = _run(dis_cmd, "llvm-objdump")
            elf = elfread.Elf(code)
            descs = elf.descriptors()
            kd = ""
            for name in sorted(descs):
                kd += _run([self.tool("llvm-objdump"), "-D", f"--disassemble-symbols={name}.kd", f"--mcpu={gfx}", hsaco],
                           "llvm-objdump kd")
            return Build(gfx, ir, asm, code, disasm, kd, descs, cmds + [dis_cmd])
        finally:
            if tmp is not None:
                tmp.cleanup()


def find(bindir: Optional[str] = None, strict: bool = True) -> Toolchain:
    """The pinned toolchain.

    Args:
        bindir: the LLVM bin folder; None reads ``TRUESTAR_KILN_LLVM``, then ``PIN.default_bin``.
        strict: refuse a version other than the pin.

    Raises:
        LumenError: TS1613 when a tool is missing or (strict) the version differs from the pin.
    """
    bindir = bindir or os.environ.get("TRUESTAR_KILN_LLVM") or PIN.default_bin
    need = ["ld.lld", "llvm-objdump"]
    for t in need:
        if not os.path.isfile(_exe(os.path.join(bindir, t))):
            raise LumenError("TS1613", f"{t} not found in {bindir}; install {PIN.package} {PIN.package_version} "
                                       f"(ROCm {PIN.rocm}) or set TRUESTAR_KILN_LLVM")
    if os.path.isfile(_exe(os.path.join(bindir, "llc"))):
        codegen = "llc"
    elif os.path.isfile(_exe(os.path.join(bindir, "clang"))):
        codegen = "clang"
    else:
        raise LumenError("TS1613", f"neither llc nor clang in {bindir}")
    text = _run([_exe(os.path.join(bindir, codegen)), "--version"], f"{codegen} --version")
    if strict:
        if PIN.llvm_version not in text and PIN.llvm_version.replace("LLVM", "clang") not in text:
            raise LumenError("TS1613", f"{codegen} in {bindir} is not {PIN.llvm_version}: {text.strip()[:300]}")
        if codegen == "clang" and PIN.llvm_commit not in text:
            raise LumenError("TS1613", f"clang in {bindir} is not built from {PIN.llvm_commit}: {text.strip()[:300]}")
    hashes = {t: _sha256(_exe(os.path.join(bindir, t))) for t in need + [codegen]}
    return Toolchain(bindir, codegen, text.strip(), hashes)


def major_version(tc: Toolchain) -> int:
    """The LLVM major version in the tool's version text (0 when it cannot be read)."""
    m = re.search(r"version (\d+)\.", tc.version_text)
    return int(m.group(1)) if m else 0
