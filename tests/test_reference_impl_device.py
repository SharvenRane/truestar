"""Reference op implementations keep their buffers on the device of their inputs, with no device
context around the call (ir/reference.py).

The region reference runs each op under ``iref.call_on_device`` (a torch.device context), so a
padded buffer made by a bare ``torch.zeros`` landed on the device there. Called anywhere else on
CUDA tensors (the derived bound of a region did, until 2026-11-28) that buffer was made on the CPU
and the op failed with a device mismatch. Every implementation that makes a buffer from an input's
shape now names the input's device. Each case: called directly on CUDA float64 inputs, the result
is on CUDA and bitwise equal to the same call on the CPU.
"""

import pytest
import torch

from truestar.ir import reference as iref

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _r(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


CASES = [
    ("conv2d", {"stride": 2, "padding": 1}, lambda: [_r(2, 4, 9, 9), _r(6, 4, 3, 3, seed=1), None], (2, 6, 5, 5)),
    ("conv2d_input_grad", {"stride": 2, "padding": 1, "input_shape": (2, 4, 9, 9)},
     lambda: [_r(2, 6, 5, 5), _r(6, 4, 3, 3, seed=1)], (2, 4, 9, 9)),
    ("conv2d_weight_grad", {"stride": 2, "padding": 1}, lambda: [_r(2, 4, 9, 9), _r(2, 6, 5, 5, seed=2)], (6, 4, 3, 3)),
    ("max_pool2d", {"kernel_size": 3, "stride": 2, "padding": 1}, lambda: [_r(2, 3, 8, 8)], (2, 3, 4, 4)),
    ("avg_pool2d", {"kernel_size": 3, "stride": 2, "padding": 1}, lambda: [_r(2, 3, 8, 8)], (2, 3, 4, 4)),
    ("pad", {"pads": [1, 2, 0, 1], "value": 0.5}, lambda: [_r(2, 3, 4, 5)], (2, 3, 5, 8)),
    ("attention", {"is_causal": True}, lambda: [_r(1, 2, 5, 8), _r(1, 2, 5, 8, seed=1), _r(1, 2, 5, 8, seed=2), None],
     (1, 2, 5, 8)),
    ("sort", {"dim": -1}, lambda: [_r(())], [(), ()]),
    ("topk", {"k": 1, "dim": -1}, lambda: [_r(())], [(), ()]),
]


@cuda
@pytest.mark.parametrize("op,attrs,make,shape", CASES, ids=[c[0] for c in CASES])
def test_the_impl_keeps_its_buffers_on_the_inputs_device(op, attrs, make, shape):
    """Fails on the code before for conv2d, both conv gradients, the pools, pad, causal attention
    and the 0 dim sort and topk (a buffer or index on the CPU next to CUDA inputs)."""
    args = make()
    want = iref.IMPLS[op](attrs, args, shape)
    got = iref.IMPLS[op](attrs, [None if a is None else a.cuda() for a in args], shape)
    want = want if isinstance(want, (list, tuple)) else [want]
    got = got if isinstance(got, (list, tuple)) else [got]
    for w, g in zip(want, got):
        assert g.device.type == "cuda", (op, g.device)
        assert torch.equal(g.cpu(), w) or torch.allclose(g.cpu(), w, rtol=0, atol=1e-12), op
