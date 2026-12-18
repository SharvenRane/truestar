"""The kernel binary of every Lumen launch, for check receipts (truestar._binsink).

A check receipt names the sha256 of every kernel binary its checked call launched. Lumen launches go
through ``driver.Module`` (the image a module is loaded from), ``driver.Module.function`` and
``driver.Launcher`` (or a direct cuLaunchKernel in conv.py, which calls ``note`` itself). driver.py is
one of the Lumen proof sources (``gemm._PROOF_SOURCES``): an edit of it changes the key of every
shipped validation, so a cold process proves every schedule again (0.6 to 0.7 s of each A1 cold
first result on the L40S, 2026-12-10). The digests are therefore attached here, once per process,
around those three entry points, and driver.py itself stays unchanged.
"""

from __future__ import annotations

from .. import _binsink
from . import driver

_SINK = _binsink.SINK
_done = [False]
# CUfunction handle value -> (binary digest, driver.Module, entry name), for program images
FUNCS: dict = {}


def install() -> None:
    """Wrap ``Module.__init__``, ``Module.function`` and ``Launcher.__call__`` once: a module keeps
    the sha256 of its image, its functions carry it, and a launch while a check collection listens
    adds it to that collection's binaries."""
    if _done[0]:
        return
    _done[0] = True
    init, function, call = driver.Module.__init__, driver.Module.function, driver.Launcher.__call__

    def module_init(self, ptx, *args, **kwargs):
        init(self, ptx, *args, **kwargs)
        self.ts_digest = "lumen:" + _binsink.digest_of(ptx)
        self.ts_image = ptx          # what the module was loaded from (a program image stores it)

    def module_function(self, name):
        fn = function(self, name)
        fn.ts_digest = getattr(self, "ts_digest", None)
        FUNCS[fn.handle.value] = (fn.ts_digest, self, name)
        return fn

    def launcher_call(self, *args, **kwargs):
        if _SINK[0] is not None:
            note(self.fn)
        return call(self, *args, **kwargs)

    for f, orig in ((module_init, init), (module_function, function), (launcher_call, call)):
        f.__doc__, f.__wrapped__ = orig.__doc__, orig
    driver.Module.__init__ = module_init
    driver.Module.function = module_function
    driver.Launcher.__call__ = launcher_call


def note(fn) -> None:
    """Add the digest of ``fn``'s module image to the listening check collection's binaries; a
    function with no known image is noted as unknown, which no check receipt accepts."""
    s = _SINK[0]
    if s is not None:
        d = getattr(fn, "ts_digest", None)
        s.add(d if d else "unknown:lumen:" + str(getattr(fn, "name", "?")))
