"""The spill count of a compiled Triton kernel is read from the loaded binary, never from an
unloaded kernel object (found on the Radeon 780M, 2026-11-28: a kernel compiled in this process was
loaded, the same kernel read from Triton's disk cache in a new process was not, its n_spills read as
0, so the AMD relief ladder ran in the first process and not in the second, and the second process
launched num_warps 2 where the first launched 4; the compile cache then refused the record, TS1354).
CPU only: a stand in for Triton's CompiledKernel."""
from truestar.kernel import compiler, triton_backend as tb


class _Lazy:
    """Triton's CompiledKernel as warmup returns it: no handles, no n_spills, until loaded."""

    def __init__(self, spills):
        self._spills, self.module, self.loads = spills, None, 0

    def _init_handles(self):
        if self.module is not None:
            return
        self.loads += 1
        self.module, self.function, self.n_regs, self.n_spills = object(), object(), 64, self._spills


class _Loaded:
    def __init__(self, spills):
        self.module, self.n_spills = object(), spills


def test_an_unloaded_kernel_reports_its_real_spills():
    k = _Lazy(12)                      # 12 words = 48 bytes of local memory per thread
    assert tb.local_bytes(k) == 48
    assert k.loads == 1


def test_loaded_and_unloaded_copies_of_one_kernel_agree():
    assert compiler._spills([_Lazy(5)]) == compiler._spills([_Loaded(5)]) == 20
    assert compiler._spills([_Lazy(0), _Lazy(3)]) == 12


def test_a_loaded_kernel_is_not_loaded_again():
    k = _Lazy(2)
    k._init_handles()
    assert tb.local_bytes(k) == 8 and k.loads == 1


def test_objects_without_triton_handles_still_read_zero():
    class Bare:
        pass
    assert tb.local_bytes(Bare()) == 0
