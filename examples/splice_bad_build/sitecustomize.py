"""A stand in for a broken library build, for examples/splice_model.py.

Python imports this file at startup when its folder is on PYTHONPATH. It makes float32 rsqrt on
the CPU return results off by a factor of 1 + 2^-7 for arguments at or above 1024, as a wrong
range reduction would, and leaves every other dtype and argument alone (so float64 math stays
right). Every process started with this PYTHONPATH sees the same broken kernel, including the
one op repro that truestar splice writes.
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _BrokenRsqrt(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.rsqrt.default and args[0].dtype == torch.float32 \
                and args[0].device.type == "cpu":
            out = torch.where(args[0] >= 1024.0, out * (1.0 + 2.0 ** -7), out)
        return out


_BrokenRsqrt().__enter__()
