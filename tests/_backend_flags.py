"""Set torch.backends precision flags in a test and put them back exactly afterwards.

monkeypatch.setattr cannot be used on these: torch.backends.cuda.matmul (cuBLASModule) and
torch.backends.cudnn.conv (_FP32Precision) answer the flags through __getattr__ and __setattr__, so
pytest 9 finds no instance __dict__ entry and no data descriptor, records the old value as unset,
and on undo calls delattr, which those objects refuse with an AttributeError. The test then errors
in teardown and, worse, the flag it set (TF32 on, say) stays set for every later test in that
worker. Here the old value is read with getattr and written back with setattr, latest first, so a
flag that moves another one (allow_tf32 and fp32_precision share their state) ends where it began.

usage: from _backend_flags import backend_flags  # noqa: F401  (the fixture)
       def test_x(backend_flags): backend_flags.set(torch.backends.cuda.matmul, "allow_tf32", True)
"""

import pytest


class BackendFlags:
    def __init__(self):
        self._saved = []  # (object, name, old value), in the order they were set

    def set(self, obj, name, value):
        self._saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def restore(self):
        while self._saved:
            obj, name, old = self._saved.pop()
            setattr(obj, name, old)


@pytest.fixture
def backend_flags():
    flags = BackendFlags()
    try:
        yield flags
    finally:
        flags.restore()
