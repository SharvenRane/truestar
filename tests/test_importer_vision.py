"""The importer's ops for per image size vision encoders (ir/importer_vision.py), each against eager
PyTorch in float64 on small modules. SigLIP2 and Pixtral themselves: tests/test_hf_models.py."""

import pytest
import torch
import torch.nn.functional as F

from truestar import ir
from truestar.ir.core import UnsupportedOpError
from truestar.ir.importer_vision import aa_matrix


def _rel(got, want):
    return ((got.double() - want.double()).abs().max() / want.double().abs().max().clamp_min(1e-300)).item()


def _check(model, *args, tol=1e-12):
    prog = ir.import_module(model, args)
    with torch.no_grad():
        want = model(*args)
    got = ir.run(prog, *args)
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert got.shape == want.shape
    assert _rel(got, want) < tol, _rel(got, want)
    return prog


@pytest.mark.parametrize("size_in,size_out", [((4, 4), (6, 6)), ((4, 5), (7, 3)), ((9, 8), (3, 4)),
                                              ((5, 5), (5, 5)), ((3, 7), (11, 2))])
def test_antialiased_bilinear_matches_torch(size_in, size_out):
    """Up and down sampling (the filter widens when downsampling) and the borders."""
    x = torch.randn(2, 3, *size_in, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    want = F.interpolate(x, size=size_out, mode="bilinear", antialias=True, align_corners=False)
    mh, mw = aa_matrix(size_in[0], size_out[0]), aa_matrix(size_in[1], size_out[1])
    assert _rel(mh @ x @ mw.T, want) < 1e-14

    class M(torch.nn.Module):
        def forward(self, x):
            return F.interpolate(x, size=size_out, mode="bilinear", antialias=True)

    _check(M(), x)


@pytest.mark.parametrize("size_in,size_out,factor", [((4, 4), (6, 6), None), ((4, 5), (7, 3), None),
                                                     ((9, 8), (3, 4), None), ((5, 5), (5, 5), None),
                                                     ((3, 7), (11, 2), None), ((8, 8), (1, 1), None),
                                                     ((6, 6), (9, 9), 1.5), ((12, 10), (5, 4), 0.42)])
def test_antialiased_bicubic_matches_torch(size_in, size_out, factor):
    """unlimited_ocr resizes its vision position embeddings with it (to 1 x 1 in the probe's config),
    which was an unsupported op (OD17): the a = -0.5 cubic, widened when downsampling, borders, and
    scale factors that are not size ratios."""
    x = torch.randn(2, 3, *size_in, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    kw = dict(scale_factor=factor) if factor else dict(size=size_out)
    want = F.interpolate(x, mode="bicubic", antialias=True, align_corners=False, **kw)
    assert tuple(want.shape[-2:]) == size_out
    mh = aa_matrix(size_in[0], size_out[0], factor, cubic=True)
    mw = aa_matrix(size_in[1], size_out[1], factor, cubic=True)
    assert _rel(mh @ x @ mw.T, want) < 1e-14

    class M(torch.nn.Module):
        def forward(self, x):
            return F.interpolate(x, mode="bicubic", antialias=True, **kw)

    _check(M(), x)


@pytest.mark.parametrize("mode", ["bicubic", "bilinear"])
def test_antialiased_resize_in_a_float32_region_keeps_its_weights_exact(mode):
    """unlimited_ocr casts its float64 position embeddings to float32 for the resize and back. The
    reference keeps float32 casts exact (as exact_float32_casts does on the torch side), so the
    resize weights must not be rounded to float32 either: rounded, the probe row was 9.7e-9 off."""
    class M(torch.nn.Module):
        def forward(self, x):
            y = F.interpolate(x.permute(0, 3, 1, 2).to(torch.float32), size=(1, 1), mode=mode, antialias=True)
            return y.to(x.dtype) + 1.0

    x = torch.randn(1, 4, 4, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    prog = ir.import_module(M(), (x,))
    with torch.no_grad(), ir.reference.exact_float32_casts():
        want = M()(x)
    assert _rel(ir.run(prog, x)[0], want) < 1e-14


def test_sizes_read_from_a_constant_tensor_import():
    """A size read back with .tolist() from a tensor the model builds from constants (SigLIP2's
    spatial_shapes, Pixtral's image_sizes): exported with the value known, sliced exactly."""
    class M(torch.nn.Module):
        def forward(self, x):
            sizes = torch.tensor([[x.shape[-2], x.shape[-1]]]).expand(x.shape[0], 2)
            out = []
            for i in range(x.shape[0]):
                h, w = (sizes[i] // 2).tolist()
                out.append(x[i, :, :h, :w].flatten(1).T)
            return torch.cat(out, 0)

    _check(M(), torch.randn(2, 3, 6, 4, dtype=torch.float64))


def test_item_of_an_input_dependent_value_is_refused_by_name():
    class M(torch.nn.Module):
        def forward(self, x, n):
            return x[: n.item()] * 2

    with pytest.raises(Exception) as info:      # torch.export's own error, or TS861 at import
        ir.import_module(M(), (torch.randn(5, 3, dtype=torch.float64), torch.tensor(3)))
    assert isinstance(info.value, UnsupportedOpError) or "data-dependent" in str(info.value) \
        or "DataDependent" in type(info.value).__name__


def test_floor_divide_baddbmm_transpose_and_empty():
    class M(torch.nn.Module):
        def forward(self, x, a, b, k):
            q = torch.floor_divide(k, 3)                       # integers, negative too
            y = torch.baddbmm(x, a, b, beta=0.5, alpha=2.0)
            z = torch.empty(y.shape, dtype=y.dtype)
            z[:] = y
            return z.flatten(1).T, q

    g = torch.Generator().manual_seed(1)
    args = (torch.randn(2, 3, 4, dtype=torch.float64, generator=g), torch.randn(2, 3, 5, dtype=torch.float64, generator=g),
            torch.randn(2, 5, 4, dtype=torch.float64, generator=g), torch.tensor([-7, -3, 0, 2, 8, 9]))
    prog = ir.import_module(M(), args)
    with torch.no_grad():
        want = M()(*args)
    got = ir.run(prog, *args)
    assert _rel(got[0], want[0]) < 1e-14
    assert torch.equal(got[1], want[1])


def test_all_prod_and_div_rounding_modes():
    """The ops of transformers 5.24's loop free SigLIP2 resize (checks with all and prod, positions
    split with a floor division of constants) and integer floor and trunc division of an input, against
    torch. A float division with a rounding mode of an input is refused (TS860, tests/test_vision_ops.py):
    floor(a / b) is not torch's floor division."""
    class M(torch.nn.Module):
        def forward(self, x, k):
            sizes = torch.tensor([[2, 3], [3, 2]]).float()[:, None]
            pos = torch.arange(6, dtype=torch.float32)[None, :, None]
            rows = torch.div(pos, sizes[..., 1:], rounding_mode="floor")
            ok = (sizes.prod(-1, keepdim=True) > 0).all()
            return (x * rows.sum() * ok, torch.div(k, -3, rounding_mode="floor"),
                    torch.floor_divide(k, 2), torch.div(k, 3, rounding_mode="trunc"),
                    k.prod(0), x.prod(1))

    g = torch.Generator().manual_seed(2)
    args = (torch.randn(4, 3, dtype=torch.float64, generator=g) * 3, torch.tensor([[-7, 5], [4, -2], [3, 3]]))
    prog = ir.import_module(M(), args)
    with torch.no_grad():
        want = M()(*args)
    got = ir.run(prog, *args)
    for g_, w in zip(got, want):
        assert g_.dtype == w.dtype and g_.shape == w.shape
        assert torch.equal(g_, w) if not w.is_floating_point() else _rel(g_, w) < 1e-14
