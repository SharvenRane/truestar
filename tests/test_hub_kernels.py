"""Hub kernels (hf525, transformers 5.25 makes ``kernels`` a default dependency): a forward that
``kernelize`` replaced is put back to the layer's own for an import, and module functions that
``use_kernel_forward_from_hub`` wrapped still show their parameters to the linear attention lowering."""
import pytest
import torch
from torch import nn

from truestar import ir
from truestar.ir.hub_kernels import kernelized, reference_forwards


class _Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.5, -2.0, 0.25], dtype=torch.float64))

    def forward(self, x):
        return x * self.w


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = _Scale()

    def forward(self, x):
        return self.a(x) + 1.0


def _kernel_forward(self, x):          # what a hub kernel would run instead: another computation
    return x * 0.0


def _kernelize(net):
    """The state ``kernels.kernelize`` leaves: an instance forward and the repository it came from."""
    import types
    net.a.forward = types.MethodType(_kernel_forward, net.a)
    net.a.__dict__["_kernel_repo"] = "hub/some-kernel"
    return net


def test_a_kernelized_forward_is_imported_as_the_layer_wrote_it_and_put_back_after():
    net = _kernelize(_Net())
    x = torch.randn(4, 3, dtype=torch.float64)
    assert torch.equal(net(x), torch.ones(4, 3, dtype=torch.float64))     # the kernel runs eagerly
    assert len(kernelized(net)) == 1
    prog = ir.import_module(net, (x,))
    got = ir.run(prog, x)
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert torch.equal(got, x * net.a.w + 1.0)                            # the layer's own forward
    assert net.a.forward.__func__ is _kernel_forward                       # the kernel is back


def test_reference_forwards_restores_on_an_error():
    net = _kernelize(_Net())
    with pytest.raises(RuntimeError):
        with reference_forwards(net) as n:
            assert n == 1 and "forward" not in net.a.__dict__
            raise RuntimeError("boom")
    assert net.a.forward.__func__ is _kernel_forward


def test_a_module_function_wrapped_by_kernels_shows_its_parameters():
    kernels = pytest.importorskip("kernels")
    from truestar.ir.hf_linattn import _params

    def chunk_rule(query, key, value, g, beta, chunk_size=64, initial_state=None):
        return query

    wrapped = kernels.use_kernel_forward_from_hub("Hf525ProbeRule")(chunk_rule)
    assert isinstance(wrapped, nn.Module)
    assert _params(wrapped) == {"query", "key", "value", "g", "beta", "chunk_size", "initial_state"}
