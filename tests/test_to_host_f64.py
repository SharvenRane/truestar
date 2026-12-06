"""verify.to_host_f64 brings a tensor of any device that is not the CPU to the host as float64, copied
in its own dtype and widened there (REVIEW an Intel XPU tensor stayed on its device). CPU only:
a stand in tensor reports the device type and records how it was moved."""

import pytest
import torch

from truestar.kernel import verify


class _Dev:
    def __init__(self, kind):
        self.type = kind


class _OnDevice:
    """A tensor on ``kind``: holds a CPU tensor, reports the device, records the calls made on it."""

    def __init__(self, kind, value):
        self.device, self._v, self.calls = _Dev(kind), value, []
        self.dtype = value.dtype

    def detach(self):
        return self

    def numel(self):
        return self._v.numel()

    def element_size(self):
        return self._v.element_size()

    def cpu(self):
        self.calls.append("cpu")
        return self._v.clone()

    def to(self, *args, **kwargs):
        self.calls.append(("to", args, tuple(sorted(kwargs))))
        raise AssertionError("a device tensor must be copied to the host first, never cast on its device")


@pytest.mark.parametrize("kind", ["xpu", "cuda", "mps", "hpu", "privateuseone"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_a_tensor_on_any_device_comes_to_the_host_as_float64(kind, dtype):
    v = (torch.arange(12, dtype=torch.float64) / 7 - 0.5).reshape(3, 4).to(dtype)
    t = _OnDevice(kind, v)
    got = verify.to_host_f64(t)
    assert t.calls == ["cpu"]                      # copied in its own dtype, no cast on the device
    assert got.device.type == "cpu" and got.dtype == torch.float64
    assert torch.equal(got, v.to(torch.float64))   # widening is exact


def test_a_cpu_tensor_is_widened_where_it_is():
    v = torch.randn(5, dtype=torch.float32)
    got = verify.to_host_f64(v)
    assert got.dtype == torch.float64 and torch.equal(got, v.double())
