"""The full eval forward of torchvision's detectors (Faster R-CNN, RetinaNet, Mask R-CNN, random weights,
truestar.testing_vision) through ``ir.import_traced``: proposal selection, non maximum suppression, RoI
align on the kept boxes and mask pasting recorded with the example's box counts fixed, every count checked
on each run (TS505). Float64 against PyTorch float64; the pieces the recording substitutes (nms, roi_align,
an integer torch.empty, a scale read from a constant, tensors in a list attribute) on their own."""

import copy

import pytest
import torch

from truestar import ir
from truestar import testing_vision as tv
from truestar.ir import trace_import as ti
from truestar.ir.core import UnsupportedOpError

tvops = pytest.importorskip("torchvision.ops")
DETECTORS = sorted(tv.available(tv.DETECTORS))


def _rel(got, want):
    scale = want.double().abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


def _det64(name, seed=0):
    model, _ = tv.build(name, batch=1)
    m64 = copy.deepcopy(model).double().eval()
    _, xs = tv.build(name, batch=1, seed=seed)
    return m64, tuple(x.double() for x in xs)


_PROGRAMS = {}


def _program(name):
    if name not in _PROGRAMS:
        m64, xs = _det64(name)
        _PROGRAMS[name] = (m64, xs, ir.import_traced(m64, xs))
    return _PROGRAMS[name]


def _check(got, want, name):
    """Float outputs within 1e-8 of the float64 PyTorch run: both are float64, but their sums take other
    orders on other host CPUs (an AMD EPYC GPU box measured 9.3e-10 on a second image, Intel hosts stay
    under 1e-10); a float32 path would be off by about 1e-6."""
    got = got if isinstance(got, (list, tuple)) else [got]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == w.shape, (name, g.shape, w.shape)
        if w.is_floating_point():
            assert _rel(g, w) < 1e-8, (name, _rel(g, w))
        else:
            assert torch.equal(g, w), name       # labels: the same classes in the same order


@pytest.mark.parametrize("name", DETECTORS)
def test_full_eval_forward_imports_traced_and_matches_pytorch_float64(name):
    m64, xs, prog = _program(name)
    with torch.no_grad():
        want = m64(*xs)
    assert want[0].shape[0] > 0, "the example keeps no box: nothing would be checked"
    _check(ir.run(prog, *xs), want, name)


@pytest.mark.parametrize("name", DETECTORS)
def test_import_module_still_refuses_and_points_at_the_traced_import(name):
    model, args = tv.build(name, batch=1)
    with pytest.raises(UnsupportedOpError) as info:
        ir.import_module(model, args)
    assert info.value.code == "TS1260" and "ir.import_traced" in str(info.value)


def test_an_image_with_other_box_counts_stops_and_examples_cover_it():
    """Another image keeps another number of boxes: the run stops with TS505 naming the count; passing
    that image in examples= imports a second program and both images run."""
    m64, xs, prog = _program("fasterrcnn_mobilenet")
    other = None
    for seed in range(1, 6):
        _, ys = _det64("fasterrcnn_mobilenet", seed=seed)
        try:
            ir.run(prog, *ys)
        except Exception as e:      # noqa: BLE001 (the run raises the TS505 RuntimeError)
            assert "TS505" in str(e) and ti.COUNT_FIXED in str(e)
            other = ys
            break
    assert other is not None, "every seed kept the example's counts"
    both = ir.import_traced(m64, xs, examples=[other])
    for zs in (xs, other):
        with torch.no_grad():
            want = m64(*zs)
        _check(ir.run(both, *zs), want, "fasterrcnn_mobilenet")


def _boxes(n, seed, scale=20.0):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g, dtype=torch.float64) * scale
    wh = torch.rand(n, 2, generator=g, dtype=torch.float64) * scale / 2
    return torch.cat([xy, xy + wh], 1)


@pytest.mark.parametrize("thr", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_nms_from_tensor_ops_keeps_what_torchvision_keeps(thr):
    for seed in range(6):
        boxes = _boxes(40, seed)
        scores = torch.rand(40, generator=torch.Generator().manual_seed(100 + seed), dtype=torch.float64)
        scores[5:9] = scores[4]                   # ties: torchvision keeps the first index
        boxes[11] = boxes[10]                     # a duplicate box
        want = tvops.nms(boxes, scores, thr)
        assert torch.equal(ti._fixed_nms(boxes, scores, thr, int(want.shape[0])), want)


def test_nms_in_a_model_records_its_count_and_checks_it():
    class Keep(torch.nn.Module):
        def forward(self, boxes, scores):
            keep = tvops.nms(boxes, scores, 0.5)
            return boxes[keep] * scores[keep, None]

    boxes, scores = _boxes(30, 1), torch.rand(30, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    prog = ir.import_traced(Keep(), (boxes, scores))
    (got,) = ir.run(prog, boxes, scores)
    assert torch.equal(got, Keep()(boxes, scores))
    with pytest.raises(Exception, match="TS505"):
        ir.run(prog, _boxes(30, 9, scale=200.0), scores)


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("ratio", [1, 2, 3])
def test_roi_align_from_tensor_ops_matches_torchvision(aligned, ratio):
    g = torch.Generator().manual_seed(ratio)
    x = torch.randn(2, 3, 9, 11, generator=g, dtype=torch.float64)
    k = 12
    rois = torch.cat([torch.randint(0, 2, (k, 1), generator=g).double(),
                      _boxes(k, ratio, scale=12.0) - 2.0], 1)     # some reach past the borders
    rois[0, 1:] = torch.tensor([3.0, 3.0, 3.2, 3.1], dtype=torch.float64)    # a box smaller than a pixel
    for scale in (1.0, 0.5):
        want = tvops.roi_align(x, rois, (4, 5), spatial_scale=scale, sampling_ratio=ratio, aligned=aligned)
        got = ti._roi_align_ops(x, rois, scale, 4, 5, ratio, aligned)
        assert got.shape == want.shape and (got - want).abs().max().item() < 1e-12
    empty = ti._roi_align_ops(x, rois[:0], 1.0, 4, 5, ratio, aligned)
    assert empty.shape == (0, 3, 4, 5)


def test_integer_empty_constant_reads_and_list_attributes_are_recorded():
    """torchvision's detectors fill an integer torch.empty scalar, read a pooler scale from a tensor
    built from Python numbers, and keep their anchors in a list attribute."""
    class Parts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cells = [torch.arange(4, dtype=torch.float64)]

        def forward(self, x):
            n = torch.empty((), dtype=torch.int64).fill_(3)
            scale = 2 ** float(torch.tensor(0.24).log2().round())
            return x * scale + self.cells[0] * n

    x = torch.randn(4, dtype=torch.float64)
    prog = ir.import_traced(Parts(), (x,))
    assert isinstance(prog, ir.Program)            # no decision: nothing read depends on the input
    (got,) = ir.run(prog, x)
    assert torch.equal(got, Parts()(x))
