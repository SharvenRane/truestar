"""Lumen on AMD GPUs, P0 (ROADMAP 06-05 and 06-06): Kiln, the AMDGPU LLVM IR emitter for tile
programs, and Sieve, the checks on its IR text and on the compiled code object.

P0 builds code objects offline with a pinned ROCm LLVM
(`toolchain.PIN`) and checks them. `irsim` interprets the emitted IR on the CPU so the tests can
show the text computes the spec emulator's bits before any AMD GPU exists to run it. Opt in only:
no NVIDIA or CPU path imports this package.

Modules:
    kiln: tile program -> LLVM IR text (`kiln.emit`).
    sieve: IR rules, ISA rules per target, kernel descriptor mode checks (`sieve.check_ir`,
        `sieve.check_isa`, `sieve.check_descriptor`).
    elfread: a small ELF64 reader for the code object's symbols and kernel descriptors.
    toolchain: the pinned ROCm LLVM (llc, ld.lld, llvm-objdump), version check and build.
    irsim: a lockstep CPU interpreter of the IR subset Kiln emits.
    corpus: the case set, the bitwise CPU reference corpus, its build and its device check.
    hip: the HIP module loader (ctypes) that launches a corpus code object on an AMD GPU.
"""
