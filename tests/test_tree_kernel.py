"""The Triton chunk kernel of the exact tree leaf (parallel/tree_kernel.py) against the torch arm of the
same leaf: bitwise, for chunk widths 2 to 64, chunk counts with and without a carried odd chunk, fused
parts, strided operands, wide exponents and subnormal products; and a tree_linear forward and backward
with the kernel bitwise equal to the one without it. CUDA only.
"""

import os
import sys

import pytest
import torch

from truestar.parallel import tree_kernel
from truestar.parallel.tree import TreeSpec, contract_groups, group_count, tree_linear

cuda = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() > 0), reason="needs CUDA")


def _wide(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g) * torch.exp(3 * torch.randn(shape, generator=g))


@pytest.fixture
def torch_arm(monkeypatch):
    def run(fn):
        monkeypatch.setenv("TRUESTAR_TREE_KERNEL", "0")
        try:
            return fn()
        finally:
            monkeypatch.delenv("TRUESTAR_TREE_KERNEL")
    return run


def test_chunk_width():
    assert [tree_kernel.chunk_width(n) for n in (1, 3, 6, 96, 128, 256, 1000)] == [1, 1, 2, 32, 64, 64, 8]


@cuda
@pytest.mark.parametrize("m,length,n,parts,groups", [
    (37, 96, 45, 1, 1),       # C 32, 3 chunks: the upper tree carries one
    (64, 512, 64, 1, 8),      # C 64, one chunk per group
    (16, 6, 8, 1, 1),         # C 2, 3 chunks
    (33, 128, 70, 2, 4),      # two fused parts, C 16
    (130, 1024, 129, 1, 8),   # C 64, 2 chunks, edge tiles on both sides
    (5, 40, 3, 1, 1),         # C 8, 5 chunks
])
def test_kernel_is_bitwise_the_torch_leaf(torch_arm, m, length, n, parts, groups):
    if not tree_kernel.available():
        pytest.skip(f"no Triton kernel: {tree_kernel._FAILED}")
    a = _wide((m, length), 1).cuda()
    w = _wide((n, length), 2).cuda()
    b = w.t()                                              # strided, as the forward passes it
    got = contract_groups(a, b, parts, groups, "exact")
    want = torch_arm(lambda: contract_groups(a, b, parts, groups, "exact"))
    assert got.shape == want.shape == (parts, groups, m, n)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@cuda
def test_subnormal_products_are_kept(torch_arm):
    if not tree_kernel.available():
        pytest.skip("no Triton kernel")
    a = torch.full((16, 64), 1e-20, device="cuda")
    b = torch.full((64, 16), 1e-20, device="cuda")       # products 1e-40, subnormal in float32
    got = contract_groups(a, b, 1, 1, "exact")
    want = torch_arm(lambda: contract_groups(a, b, 1, 1, "exact"))
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert float(got.abs().min()) > 0


@cuda
def test_tree_linear_forward_and_backward_bitwise(torch_arm):
    if not tree_kernel.available():
        pytest.skip("no Triton kernel")
    k, n, m = 256, 192, 48
    spec = TreeSpec("full", 1, group_count(k, 8), group_count(n, 8), 8, leaf="exact")
    x0 = _wide((m, k), 3).cuda()
    w0 = (_wide((n, k), 4) / k ** 0.5).cuda()
    b0 = torch.randn(n).cuda()
    gy = _wide((m, n), 5).cuda()

    def run():
        x, w, b = (t.clone().requires_grad_() for t in (x0, w0, b0))
        y = tree_linear(x, w, b, spec)
        return (y,) + torch.autograd.grad(y, (x, w, b), gy)

    got = run()
    want = torch_arm(run)
    for g, h in zip(got, want):
        assert torch.equal(g.view(torch.int32), h.view(torch.int32))


# ----------------------------------------------------------------------------- the fused whole tree kernel


def _sym_ptree(xs):
    while len(xs) > 1:
        e = len(xs) - len(xs) % 2
        s = [(xs[2 * i], xs[2 * i + 1]) for i in range(e // 2)]
        xs = s + xs[e:]
    return xs[0]


def _sym_counter(xs):
    """The binary counter the fused kernel runs: merge with the same size stack top (left + right),
    then the leftover subtrees from the smallest up, each as the left operand."""
    st = {}
    for k, x in enumerate(xs):
        lvl = 0
        while (k >> lvl) & 1:
            x = (st.pop(lvl), x)
            lvl += 1
        st[lvl] = x
    r = None
    for lvl in sorted(st):
        r = st[lvl] if r is None else (st[lvl], r)
    return r


def test_counter_is_the_pairwise_tree():
    for n in range(1, 700):
        assert _sym_counter(list(range(n))) == _sym_ptree(list(range(n))), n


FUSED_SHAPES = [
    (37, 96, 45, 1, 1),       # C 32, 3 chunks: the chunk counter carries one
    (64, 512, 64, 1, 8),      # C 64, one chunk per group
    (16, 6, 8, 1, 1),         # C 2, 3 chunks
    (33, 128, 70, 2, 4),      # two fused parts, C 16
    (130, 1024, 129, 1, 8),   # C 64, 2 chunks, edge tiles on both sides
    (5, 40, 3, 1, 1),         # C 8, 5 chunks
    (9, 21, 5, 1, 7),         # odd group size (C 1) and an odd group count (the W of tp=7)
    (7, 90, 9, 1, 6),         # W 3 times 2 groups, odd group size 15
    (3, 2 * 3 * 50, 4, 2, 3), # parts and odd groups, 25 chunks of 2
]


def _bits_equal(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


_INTERP = """
import sys, torch
from truestar.parallel import tree_kernel
from truestar.parallel.tree import contract_groups, ptree
shapes = eval(sys.argv[1])
bad = []
for (m, length, n, parts, groups) in shapes:
    g = torch.Generator().manual_seed(1)
    a = torch.randn(m, length, generator=g) * torch.exp(3 * torch.randn(m, length, generator=g))
    b = (torch.randn(n, length, generator=g) * torch.exp(3 * torch.randn(n, length, generator=g))).t()
    got = tree_kernel.group_roots(a, b, parts, groups)
    want = ptree(contract_groups(a, b, parts, groups, "exact"), 1)
    if not (got.shape == want.shape and torch.equal(got.view(torch.int32), want.view(torch.int32))):
        bad.append((m, length, n, parts, groups))
print("BAD", bad)
"""


def _interp_prelude():
    """Triton 3.6 interpreter loop bounds under NumPy 2.5 (tests/_triton_interp_compat.py)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _triton_interp_compat
    return _triton_interp_compat.PRELUDE


def test_fused_tree_logic_on_the_interpreter(tmp_path):
    """The generated kernel's tree logic on Triton's CPU interpreter (plain float32 * and +), in a
    fresh process because TRITON_INTERPRET is read when triton is imported."""
    pytest.importorskip("triton")
    import subprocess
    import sys

    shapes = [s for s in FUSED_SHAPES if s[0] * s[2] <= 64 * 64 and s[1] <= 512]
    env = dict(os.environ, TRITON_INTERPRET="1", TRUESTAR_CACHE_DIR=str(tmp_path), CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", _interp_prelude() + _INTERP, repr(shapes)], env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "BAD []" in r.stdout, r.stdout[-2000:]


@cuda
@pytest.mark.parametrize("m,length,n,parts,groups", FUSED_SHAPES)
def test_fused_is_bitwise_the_torch_tree(torch_arm, monkeypatch, m, length, n, parts, groups):
    if not tree_kernel.available():
        pytest.skip(f"no Triton kernel: {tree_kernel._FAILED}")
    from truestar.parallel.tree import group_roots, ptree

    a = _wide((m, length), 1).cuda()
    b = _wide((n, length), 2).cuda().t()
    got = tree_kernel.group_roots(a, b, parts, groups)
    want = torch_arm(lambda: ptree(contract_groups(a, b, parts, groups, "exact"), 1))
    assert _bits_equal(got, want)
    assert _bits_equal(group_roots(a, b, parts, groups, "exact"), want)      # the dispatch takes it
    monkeypatch.setenv("TRUESTAR_TREE_KERNEL", "chunk")                     # and the chunk kernel agrees
    assert _bits_equal(group_roots(a, b, parts, groups, "exact"), want)


@cuda
def test_fused_is_batch_invariant():
    """A row's result does not depend on how many other rows (or columns) the call has."""
    if not tree_kernel.available():
        pytest.skip("no Triton kernel")
    a = _wide((300, 768), 6).cuda()
    b = _wide((768, 200), 7).cuda()
    full = tree_kernel.group_roots(a, b, 1, 8)
    for rows in (slice(0, 1), slice(5, 12), slice(31, 33), slice(299, 300)):
        assert _bits_equal(tree_kernel.group_roots(a[rows], b, 1, 8), full[:, rows])
    assert _bits_equal(tree_kernel.group_roots(a, b[:, 3:4], 1, 8), full[:, :, 3:4])


@cuda
def test_fused_special_values(torch_arm):
    if not tree_kernel.available():
        pytest.skip("no Triton kernel")
    from truestar.parallel.tree import ptree

    a = _wide((40, 256), 8)
    a[0, 3] = float("nan")
    a[1, 7] = float("inf")
    a[2, 7], a[2, 9] = float("inf"), float("-inf")
    a[3] = 1e-20                                            # subnormal products with b = 1e-20
    a[4] = -0.0
    b = _wide((256, 50), 9)
    b[:, 0] = 1e-20
    b[5, 1] = 3e38                                          # an overflowing product
    a, b = a.cuda(), b.cuda()
    got = tree_kernel.group_roots(a, b, 1, 8)
    want = torch_arm(lambda: ptree(contract_groups(a, b, 1, 8, "exact"), 1))
    fin = torch.isfinite(want)
    assert torch.equal(torch.isnan(got), torch.isnan(want))
    assert _bits_equal(torch.where(fin, got, 0.0), torch.where(fin, want, 0.0))
    assert torch.equal(got[~fin & ~torch.isnan(want)], want[~fin & ~torch.isnan(want)])
    assert float(got[0, 3, 0].abs()) > 0                       # subnormals kept


@cuda
def test_fused_tile_does_not_change_bits(monkeypatch):
    if not tree_kernel.available():
        pytest.skip("no Triton kernel")
    a = _wide((130, 1024), 10).cuda()
    b = _wide((1024, 129), 11).cuda()
    want = tree_kernel.group_roots(a, b, 1, 8)
    for tile in ((64, 32, 4), (16, 64, 4), (64, 64, 8)):
        monkeypatch.setattr(tree_kernel, "FUSED_TILE", tile)
        assert _bits_equal(tree_kernel.group_roots(a, b, 1, 8), want), tile
