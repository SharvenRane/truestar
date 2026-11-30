"""217 common torch functions, each a module of one float64 input (random, seeded; nothing downloaded).

The function level gap of docs/MODEL_COVERAGE.md: elementary math, reductions, indexing and
scatter, linear algebra, creation, random draws and ``torch.nn.functional``. Each is exported
alone, imported with ``truestar.ir.import_module`` and run by the float64 reference interpreter;
``check(name)`` compares that with PyTorch float64 (bar 1e-10 relative to the largest value, NaN
where PyTorch has NaN). A function that draws random numbers is imported with ``seed=`` and
compared with PyTorch running on the same keyed draws (``importer_random.keyed_torch_random``).

Used by scripts/function_coverage.py and tests/test_function_coverage.py.

    from truestar.testing_functions import FUNCTIONS, check
    check("cummax")      # {"stage": "pass", "err": 0.0}
"""

from __future__ import annotations

import re
from typing import Any, Dict

import torch
import torch.nn.functional as F

BAR = 1e-10
SEED = 11


class Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


g = torch.Generator().manual_seed(0)
X = torch.randn(3, 4, 5, generator=g, dtype=torch.float64)
P = X.abs() + 0.5            # positive
U = torch.tanh(X) * 0.9      # in (-1, 1)
IDX = torch.randint(0, 5, (3, 4, 2), generator=g)
PERM = torch.stack([torch.randperm(5, generator=g) for _ in range(12)]).reshape(3, 4, 5)
IMG = torch.randn(2, 3, 6, 7, generator=g, dtype=torch.float64)
GRID = torch.rand(2, 4, 5, 2, generator=g, dtype=torch.float64) * 2.4 - 1.2
SQ = torch.randn(3, 4, 4, generator=g, dtype=torch.float64)
del g

FUNCTIONS = {
    # elementwise math
    "atan": (lambda x: torch.atan(x * 3), X), "asin": (torch.asin, U), "acos": (torch.acos, U),
    "atan2": (lambda x: torch.atan2(x, x.flip(0)), X), "sinh": (torch.sinh, X), "cosh": (torch.cosh, X),
    "tan": (torch.tan, U), "asinh": (torch.asinh, X), "acosh": (lambda x: torch.acosh(x + 1), P),
    "atanh": (torch.atanh, U), "log2": (torch.log2, P), "log10": (torch.log10, P), "log1p": (torch.log1p, P),
    "exp2": (torch.exp2, X), "round": (lambda x: torch.round(x * 3) * x, X), "trunc": (lambda x: torch.trunc(x * 3) * x, X),
    "frac": (lambda x: torch.frac(x * 3), X), "sign": (lambda x: torch.sign(x) * x, X), "sgn": (lambda x: torch.sgn(x) * x, X),
    "isnan": (lambda x: torch.where(torch.isnan(x / (x > 0)), x, -x), X),
    "isinf": (lambda x: torch.where(torch.isinf(1 / torch.relu(x)), x, -x), X),
    "isfinite": (lambda x: torch.where(torch.isfinite(1 / torch.relu(x)), x, -x), X),
    "nan_to_num": (lambda x: torch.nan_to_num(x / torch.relu(x), nan=0.0, posinf=1.0, neginf=-1.0), X),
    "logical_xor": (lambda x: torch.where(torch.logical_xor(x > 0, x.flip(0) > 0), x, -x), X),
    "bitwise_xor": (lambda x: torch.where((x > 0) ^ (x.flip(0) > 0), x, -x), X),
    "bitwise_and_int": (lambda x: x * ((x * 8).long() & 3).to(x.dtype), X),
    "clamp_tensor": (lambda x: torch.clamp(x, min=x.flip(0) - 1, max=x.flip(0) + 1), X),
    "hypot": (lambda x: torch.hypot(x, x.flip(0)), X), "logaddexp": (lambda x: torch.logaddexp(x, x.flip(0)), X),
    "logsumexp": (lambda x: torch.logsumexp(x, -1), X), "lerp": (lambda x: torch.lerp(x, x.flip(0), 0.3), X),
    "addcmul": (lambda x: torch.addcmul(x, x, x.flip(0), value=0.5), X),
    "addcdiv": (lambda x: torch.addcdiv(x, x, x.flip(0).abs() + 1, value=0.5), X),
    "erfc": (torch.erfc, X), "lgamma": (torch.lgamma, P), "digamma": (torch.digamma, P), "sinc": (torch.sinc, X),
    "logit": (lambda x: torch.logit(torch.sigmoid(x)), X), "xlogy": (lambda x: torch.xlogy(x, x), P),
    "fmod": (lambda x: torch.fmod(x, 0.7), X), "remainder": (lambda x: torch.remainder(x, 0.7), X),
    "float_power": (lambda x: torch.float_power(x, 2.5), P), "rsub": (lambda x: 1 - x, X),
    "heaviside": (lambda x: torch.heaviside(x, torch.tensor(0.5, dtype=x.dtype)) * x, X),
    "copysign": (lambda x: torch.copysign(x, x.flip(0)), X),
    # reductions
    "prod_all": (lambda x: x.prod(), X), "prod_dim": (lambda x: x.prod(-1), X), "cumprod": (lambda x: x.cumprod(-1), X),
    "cummax": (lambda x: x.cummax(-1).values, X), "logcumsumexp": (lambda x: x.logcumsumexp(-1), X),
    "max_dim": (lambda x: x.max(-1).values, X), "min_dim": (lambda x: x.min(-1).values, X),
    "aminmax": (lambda x: sum(torch.aminmax(x, dim=-1)), X), "median": (lambda x: x.median(-1).values, X),
    "kthvalue": (lambda x: x.kthvalue(2, -1).values, X), "nanmean": (lambda x: x.nanmean(-1), X),
    "count_nonzero": (lambda x: torch.count_nonzero(x > 0, dim=-1).to(x.dtype)[..., None] * x, X),
    "norm_fro": (lambda x: x.norm(dim=(-2, -1)), X), "norm_p3": (lambda x: x.norm(p=3, dim=-1), X),
    "all_any": (lambda x: torch.where((x > -3).all(-1, keepdim=True) & (x > 1).any(-1, keepdim=True), x, -x), X),
    "argsort": (lambda x: x * x.argsort(-1).to(x.dtype), X), "sort": (lambda x: x.sort(-1).values, X),
    "topk": (lambda x: x.topk(2, -1).values, X), "msort": (lambda x: x.msort(), X),
    "var_all": (lambda x: x.var(), X), "std_dims": (lambda x: x.std((0, 2)), X),
    # indexing and scatter
    "diagonal": (lambda x: x.diagonal(dim1=-2, dim2=-1), X), "diagonal_off": (lambda x: x.diagonal(1, 0, 2), X),
    "diag_embed": (lambda x: torch.diag_embed(x), X), "trace": (lambda x: torch.trace(x[0]), X),
    "scatter_src": (lambda x: torch.zeros_like(x).scatter(-1, PERM, x), X),
    "scatter_add": (lambda x: torch.zeros_like(x).scatter_add(-1, IDX, x[..., :2]), X),
    "scatter_value": (lambda x: x.scatter(-1, IDX, 2.0), X),
    "scatter_reduce_sum": (lambda x: x.scatter_reduce(-1, IDX, x[..., :2], reduce="sum"), X),
    "scatter_reduce_amax": (lambda x: x.scatter_reduce(-1, IDX, x[..., :2], reduce="amax"), X),
    "scatter_reduce_mean": (lambda x: x.scatter_reduce(-1, IDX, x[..., :2], reduce="mean"), X),
    "index_add": (lambda x: x.index_add(2, torch.tensor([0, 2, 2]), x[..., :3]), X),
    "index_put": (lambda x: x.index_put((torch.tensor([0, 2]),), x[1:2] * 2), X),
    "index_put_acc": (lambda x: x.index_put((torch.tensor([0, 0]),), x[1:3] * 2, accumulate=True), X),
    "index_fill": (lambda x: x.index_fill(2, torch.tensor([0, 2]), 1.5), X),
    "index_copy": (lambda x: x.index_copy(2, torch.tensor([0, 2]), x[..., 3:5]), X),
    "take_along_dim": (lambda x: torch.take_along_dim(x, IDX, -1), X), "take": (lambda x: torch.take(x, IDX), X),
    "one_hot": (lambda x: F.one_hot(IDX, 5).to(x.dtype).sum(-2) * x, X),
    "masked_scatter": (lambda x: x.masked_scatter(PERM > 1, x.flip(0)), X),
    "narrow": (lambda x: x.narrow(2, 1, 3), X), "flip": (lambda x: x.flip(1, 2), X), "rot90": (lambda x: torch.rot90(x, 1, (1, 2)), X),
    "roll": (lambda x: x.roll(2, -1), X), "triu": (lambda x: x.triu(1), X), "tril_indices": (lambda x: x[:, torch.tril_indices(4, 5)[0], torch.tril_indices(4, 5)[1]], X),
    "searchsorted": (lambda x: x * torch.searchsorted(x.sort(-1).values, x.flip(0).contiguous()).to(x.dtype), X),
    "unfold": (lambda x: x.unfold(2, 3, 1), X), "repeat_interleave": (lambda x: x.repeat_interleave(2, dim=1), X),
    "nonzero": (lambda x: x.flatten()[torch.nonzero(x.flatten() > 0)[:, 0]].sum(), X),
    "masked_select": (lambda x: x.masked_select(x > 0).sum(), X),
    "cross": (lambda x: torch.cross(x[..., :3], x.flip(0)[..., :3], dim=-1), X),
    # linear algebra
    "dot": (lambda x: torch.dot(x[0, 0], x[1, 1]), X), "inner": (lambda x: torch.inner(x, x[0, 0]), X),
    "tensordot": (lambda x: torch.tensordot(x, x, dims=([2], [2])), X), "kron": (lambda x: torch.kron(x[0], x[1, :2, :2]), X),
    "mv": (lambda x: torch.mv(x[0], x[1, 1]), X), "baddbmm": (lambda x: torch.baddbmm(x @ x.mT, x, x.mT), X),
    "addmv": (lambda x: torch.addmv(x[0, :, 0], x[0], x[1, 1]), X), "outer": (lambda x: torch.outer(x[0, 0], x[1, 1]), X),
    "matrix_power": (lambda x: torch.linalg.matrix_power(x, 3), SQ), "inverse": (lambda x: torch.linalg.inv(x + 3 * torch.eye(4, dtype=x.dtype)), SQ),
    "det": (lambda x: torch.linalg.det(x), SQ), "cholesky": (lambda x: torch.linalg.cholesky(x @ x.mT + torch.eye(4, dtype=x.dtype)), SQ),
    "solve": (lambda x: torch.linalg.solve(x + 3 * torch.eye(4, dtype=x.dtype), x), SQ),
    "qr": (lambda x: torch.linalg.qr(x).R, SQ), "svdvals": (lambda x: torch.linalg.svdvals(x), SQ),
    "eigh": (lambda x: torch.linalg.eigh(x + x.mT).eigenvalues, SQ), "matrix_exp": (lambda x: torch.linalg.matrix_exp(x * 0.1), SQ),
    "cdist": (lambda x: torch.cdist(x, x.flip(0)[:, :3]), X), "cdist_p1": (lambda x: torch.cdist(x, x.flip(0)[:, :3], p=1.0), X),
    "pdist": (lambda x: F.pdist(x[0]), X), "cosine_similarity": (lambda x: F.cosine_similarity(x, x.flip(0), dim=-1), X),
    "normalize": (lambda x: F.normalize(x, dim=-1), X), "einsum": (lambda x: torch.einsum("bij,bkj->bik", x, x), X),
    "linalg_norm": (lambda x: torch.linalg.norm(x, dim=-1), X), "matrix_norm": (lambda x: torch.linalg.matrix_norm(x), X),
    # creation
    "linspace": (lambda x: x * torch.linspace(0, 1, 5, dtype=x.dtype), X), "eye": (lambda x: x @ torch.eye(5, dtype=x.dtype), X),
    "logspace": (lambda x: x * torch.logspace(0, 1, 5, dtype=x.dtype), X), "tri": (lambda x: x * torch.ones(4, 5, dtype=x.dtype).tril(), X),
    "randn_like": (lambda x: x + 0 * torch.randn_like(x), X), "rand": (lambda x: x + 0 * torch.rand(5, dtype=x.dtype), X),
    "randperm": (lambda x: x[..., torch.randperm(5)].sum(-1), X), "bernoulli": (lambda x: x + 0 * torch.bernoulli(torch.sigmoid(x)), X),
    "hann_window": (lambda x: x * torch.hann_window(5, dtype=x.dtype), X),
    # nn functional
    "grid_sample": (lambda x: F.grid_sample(x, GRID, align_corners=False), IMG),
    "grid_sample_ac": (lambda x: F.grid_sample(x, GRID, align_corners=True), IMG),
    "grid_sample_border": (lambda x: F.grid_sample(x, GRID, padding_mode="border", align_corners=False), IMG),
    "grid_sample_nearest": (lambda x: F.grid_sample(x, GRID, mode="nearest", align_corners=False), IMG),
    "grid_sample_reflect": (lambda x: F.grid_sample(x, GRID, padding_mode="reflection", align_corners=False), IMG),
    "grid_sample_bicubic": (lambda x: F.grid_sample(x, GRID, mode="bicubic", align_corners=False), IMG),
    "affine_grid": (lambda x: F.affine_grid(x[:, :2, :3, 0].reshape(2, 2, 3), (2, 3, 4, 5), align_corners=False), IMG),
    "pixel_shuffle": (lambda x: F.pixel_shuffle(x.repeat(1, 4, 1, 1), 2), IMG), "pixel_unshuffle": (lambda x: F.pixel_unshuffle(x[..., :6], 2), IMG),
    "interp_bilinear": (lambda x: F.interpolate(x, scale_factor=2, mode="bilinear"), IMG),
    "interp_bicubic_ac": (lambda x: F.interpolate(x, size=(9, 9), mode="bicubic", align_corners=True), IMG),
    "interp_nearest_exact": (lambda x: F.interpolate(x, size=(9, 9), mode="nearest-exact"), IMG),
    "interp_area": (lambda x: F.interpolate(x, size=(3, 3), mode="area"), IMG),
    "interp_trilinear": (lambda x: F.interpolate(x[None], scale_factor=2, mode="trilinear"), IMG),
    "adaptive_avg_1d": (lambda x: F.adaptive_avg_pool1d(x, 2), X), "adaptive_max_1d": (lambda x: F.adaptive_max_pool1d(x, 2), X),
    "adaptive_avg_uneven": (lambda x: F.adaptive_avg_pool2d(x, (4, 3)), IMG), "avg_pool_ceil": (lambda x: F.avg_pool2d(x, 2, ceil_mode=True), IMG),
    "max_pool_dil": (lambda x: F.max_pool2d(x, 2, 1, dilation=2), IMG), "lp_pool": (lambda x: F.lp_pool2d(x.abs(), 2, 2), IMG),
    "max_unpool": (lambda x: F.max_unpool2d(*F.max_pool2d(x[..., :6], 2, return_indices=True), 2), IMG),
    "instance_norm": (lambda x: F.instance_norm(x), IMG), "local_response_norm": (lambda x: F.local_response_norm(x, 2), IMG),
    "glu": (lambda x: F.glu(x, 1), X), "mish": (F.mish, X), "selu": (F.selu, X), "celu": (F.celu, X), "prelu": (lambda x: F.prelu(x, torch.tensor([0.2], dtype=x.dtype)), X),
    "softshrink": (F.softshrink, X), "hardshrink": (F.hardshrink, X), "tanhshrink": (F.tanhshrink, X), "threshold": (lambda x: F.threshold(x, 0.1, 2.0), X),
    "logsigmoid": (F.logsigmoid, X), "softmin": (lambda x: F.softmin(x, -1), X), "softsign": (F.softsign, X), "rrelu_eval": (lambda x: F.rrelu(x), X),
    "gumbel_free_softmax": (lambda x: F.softmax(x / 0.5, -1), X), "embedding_max_norm": (lambda x: F.embedding(IDX, x[0, :, :].repeat(2, 1)[:5]), X),
    "ctc_loss": (lambda x: F.ctc_loss(x.log_softmax(-1), torch.tensor([[1, 2], [2, 3], [1, 1], [3, 4]]), torch.tensor([3, 3, 3, 3]), torch.tensor([2, 2, 2, 2])), X),
    "triplet": (lambda x: F.triplet_margin_loss(x[0], x[1], x[2]), X), "cosine_emb": (lambda x: F.cosine_embedding_loss(x[0], x[1], torch.tensor([1, -1, 1, 1])), X),
    "poisson_nll": (lambda x: F.poisson_nll_loss(x, x.flip(0).abs()), X), "gaussian_nll": (lambda x: F.gaussian_nll_loss(x, x.flip(0), x.abs() + 0.1), X),
    "margin_ranking": (lambda x: F.margin_ranking_loss(x[0], x[1], torch.sign(x[2])), X), "hinge": (lambda x: F.hinge_embedding_loss(x, torch.sign(x.flip(0))), X),
    "soft_margin": (lambda x: F.soft_margin_loss(x, torch.sign(x.flip(0))), X), "multilabel_soft": (lambda x: F.multilabel_soft_margin_loss(x[0], (x[1] > 0).to(x.dtype)), X),
    "multi_margin": (lambda x: F.multi_margin_loss(x[0], torch.tensor([1, 0, 4, 2])), X),
    "focal_like": (lambda x: (-(1 - torch.sigmoid(x)) ** 2 * F.logsigmoid(x)).mean(), X),
    "scaled_dot": (lambda x: F.scaled_dot_product_attention(x, x, x, is_causal=True), X),
    "unfold_im2col": (lambda x: F.unfold(x, 3, padding=1), IMG), "pad_reflect": (lambda x: F.pad(x, (2, 1, 1, 2), mode="reflect"), IMG),
    "conv1d_dil": (lambda x: F.conv1d(x, x[:2, :, :3].contiguous(), dilation=2, padding=2), X),
    # spectral
    "fft_rfft": (lambda x: torch.fft.rfft(x).abs(), X), "stft": (lambda x: torch.stft(x.reshape(3, 20), 8, return_complex=True).abs(), X),
    "view_as_real": (lambda x: torch.view_as_real(torch.complex(x, x.flip(0))).sum(-1), X),
    # dtype and misc
    "bincount_like_hist": (lambda x: torch.histc(x, bins=4, min=-2, max=2).sum() + x.sum(), X),
    "where_scalar": (lambda x: torch.where(x > 0, 1.0, -1.0) * x, X), "clip": (lambda x: x.clip(-0.5, 0.5), X),
    "maximum_scalar": (lambda x: torch.maximum(x, torch.tensor(0.2, dtype=x.dtype)), X), "fmax": (lambda x: torch.fmax(x, x.flip(0)), X),
    "square_abs_": (lambda x: x.clone().abs_().square_(), X), "chunk_stack": (lambda x: torch.stack(x.chunk(2, 1), 0).sum(0), X),
    "cumsum_rev": (lambda x: x.flip(-1).cumsum(-1).flip(-1), X), "bool_to_float": (lambda x: (x > 0).float().double() * x, X),
    "half_cast": (lambda x: x.to(torch.float16).to(x.dtype), X), "int_div": (lambda x: (IDX // 2).to(x.dtype).sum(-1, keepdim=True) * x, X),
    "int_mod": (lambda x: (IDX % 3).to(x.dtype).sum(-1, keepdim=True) * x, X), "shift": (lambda x: (IDX << 1).to(x.dtype).sum(-1, keepdim=True) * x, X),
    "bitwise_or_int": (lambda x: (IDX | 4).to(x.dtype).sum(-1, keepdim=True) * x, X), "abs_int": (lambda x: (IDX - 2).abs().to(x.dtype).sum(-1, keepdim=True) * x, X),
    "new_tensor_ops": (lambda x: x.new_zeros(5) + x.new_ones(5) + x.new_full((5,), 2.0) + x, X),
    "expand_as_repeat": (lambda x: x[:, :1].expand_as(x) + x[:1].repeat(3, 1, 1), X), "unflatten": (lambda x: x.unflatten(2, (5, 1)).squeeze(-1), X),
    "t_mT_mH": (lambda x: x.mT.mH + x, X), "swapaxes_movedim": (lambda x: x.swapaxes(0, 1).movedim(0, 1), X),
    "tensor_split": (lambda x: torch.tensor_split(x, 2, dim=2)[0], X), "hstack": (lambda x: torch.hstack([x, x]), X), "vstack_dstack": (lambda x: torch.dstack([x, x]) + torch.vstack([x, x])[:3].repeat(1, 1, 2), X),
    "atleast": (lambda x: torch.atleast_3d(x[0, 0]).sum() + x, X), "block_diag": (lambda x: torch.block_diag(x[0], x[1]), X),
    "cartesian_like": (lambda x: (x[0, 0][:, None] - x[1, 1][None, :]).abs(), X), "amax_multi": (lambda x: x.amax((0, 2)), X),
    "ravel_view_as": (lambda x: x.ravel().view_as(x), X), "numel_size": (lambda x: x / x.numel() + x.size(1), X),
    "lt_scalar_bool_ops": (lambda x: ((x < 0) | (x > 1) & ~(x == 0.5)).to(x.dtype) * x, X),
}

# functions that draw random numbers: imported with seed=SEED, PyTorch runs on the same keyed draws
RANDOM = {"randn_like", "rand", "randperm", "bernoulli"}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    scale = b.abs().max().item() if b.numel() else 0.0
    return (a - b).abs().max().item() / (scale or 1.0) if b.numel() else 0.0


def check(name: str) -> Dict[str, Any]:
    """{"stage": "pass" | "mismatch" | "shape" | "refused" | "torch", ...} for one function."""
    from . import ir
    from .ir.importer_random import keyed_torch_random

    fn, x = FUNCTIONS[name]
    m = Call(fn).eval()
    try:
        with torch.no_grad():
            if name in RANDOM:
                with keyed_torch_random(m, SEED):
                    want = m(x)
            else:
                want = m(x)
    except Exception as e:  # noqa: BLE001
        return {"stage": "torch", "msg": str(e)[:150]}
    try:
        prog = ir.import_module(m, (x,), seed=SEED) if name in RANDOM else ir.import_module(m, (x,))
        got = ir.run(prog, x)
        got = got[0] if isinstance(got, (list, tuple)) else got
    except Exception as e:  # noqa: BLE001
        text = f"{type(e).__name__}: {e}"
        ops = sorted(set(re.findall(r"aten\.[A-Za-z0-9_.]+", text)))
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return {"stage": "refused", "ops": ops[:4], "code": getattr(e, "code", None),
                "msg": " ".join(lines[:3])[:300] if lines else ""}
    if tuple(got.shape) != tuple(want.shape):
        return {"stage": "shape", "msg": f"{tuple(got.shape)} vs {tuple(want.shape)}"}
    if got.dtype.is_floating_point or want.dtype.is_floating_point:
        same_nan = bool((torch.isnan(got.double()) == torch.isnan(want.double())).all())
        err = _rel(torch.nan_to_num(got.double(), nan=0.0), torch.nan_to_num(want.double(), nan=0.0))
    else:
        same_nan, err = True, 0.0 if torch.equal(got, want) else 1.0
    return {"stage": "pass" if err < BAR and same_nan else "mismatch", "err": err}


__all__ = ["FUNCTIONS", "RANDOM", "BAR", "check"]
