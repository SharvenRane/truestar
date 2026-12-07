"""CPU backend: a kernel expression read from several places is printed once (cpu_backend._Gen.share).

A chain of gated residual steps, each step's value read twice by the next and each gate read
twice (the shape of Ergo's learned residual gates, docs/MODEL_COVERAGE.md), is a graph of a few
nodes per step but a tree of 2^n copies of the input. Printed as a tree, two Ergo layers made one 14k character
line and numba went past 8 GB on it. These tests check that the generated source grows linearly
with the chain, that the values have the same bits with the shared locals as without them, and
that a small line is printed exactly as before.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler, cpu_backend  # noqa: E402

pytest.importorskip("numba")

C = 37


def _chain(steps: int, name: str = "gated"):
    """h <- s * h + (1 - s) * where(h > 0, 1, -0.5) with s = sigmoid(g[k]) per channel, k steps."""
    M = K.sym("M")
    x = K.buffer("x", (M, C))
    g = K.buffer("g", (steps, C))
    i, j = K.axis("i", M), K.axis("j", C)
    h = x[i, j]
    for k in range(steps):
        s = K.sigmoid(g[k, j])
        h = s * h + (1.0 - s) * K.where(h > 0.0, 1.0, -0.5)
    return K.kernel(name, [K.output("y", (i, j), h)])


def _chain_ref(x, g):
    h = x.double()
    for k in range(g.shape[0]):
        s = torch.sigmoid(g[k].double())
        h = s * h + (1 - s) * torch.where(h > 0, 1.0, -0.5)
    return h


def _body(k) -> str:
    src = cpu_backend.generate(k, {})
    return src[src.index("def kern("):]


def test_source_is_linear_in_a_chain_of_shared_reads():
    """2^10 copies of the input as a tree (59k characters on one line before); with the shared
    reads as locals the body grows by a fixed amount per step, and no statement prints more than
    SHARE_CHUNK nodes of a few characters."""
    sizes = {n: len(_body(_chain(n))) for n in (5, 10)}
    per_step = (sizes[10] - sizes[5]) / 5
    assert per_step < 400, sizes
    assert sizes[10] < 6000, sizes
    longest = max(len(line) for line in _body(_chain(10)).splitlines())
    assert longest < 20 * cpu_backend.SHARE_CHUNK, longest


def test_a_line_below_the_cap_prints_as_before(monkeypatch):
    """One step is 12 printed nodes: the source is the one generated with sharing off."""
    k = _chain(1)
    src = cpu_backend.generate(k, {})
    monkeypatch.setattr(cpu_backend, "SHARE_NODES", 10 ** 12)
    assert cpu_backend.generate(k, {}) == src
    assert " cs" not in src


def _run(k, x, g, cache, monkeypatch, share=True):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(cache))
    if not share:
        monkeypatch.setattr(cpu_backend, "SHARE_NODES", 10 ** 12)
    compiler.clear_memory_cache()
    try:
        fn = K.compile(k, "cpu")
        assert (" cs" in fn.source) == share
        return fn(x=x, g=g)
    finally:
        compiler.clear_memory_cache()


def test_shared_locals_give_the_bits_of_the_inline_expression(monkeypatch, tmp_path):
    """Five steps (over 300 printed nodes, over the cap) compiled with and without the shared
    locals: every element has the same bits, both where branches taken, and matches float64."""
    torch.manual_seed(0)
    x = torch.randn(300, C)
    g = torch.randn(5, C) * 2
    k = _chain(5)
    with monkeypatch.context() as m:
        shared = _run(k, x, g, tmp_path / "on", m)
    with monkeypatch.context() as m:
        inline = _run(k, x, g, tmp_path / "off", m, share=False)
    assert torch.equal(shared.view(torch.int32), inline.view(torch.int32))
    ref = _chain_ref(x, g)
    assert (shared.double() - ref).abs().max().item() / ref.abs().max().item() < 1e-5


def test_long_chain_compiles_and_repeats_bits(monkeypatch, tmp_path):
    """Ten steps: compiles in bounded time (the tree form printed 1024 loads of x on one line),
    matches float64, and two calls give the same bits."""
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    compiler.clear_memory_cache()
    torch.manual_seed(1)
    x = torch.randn(200, C)
    g = torch.randn(10, C)
    fn = K.compile(_chain(10, "gated10"), "cpu")
    a, b = fn(x=x, g=g), fn(x=x, g=g)
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    ref = _chain_ref(x, g)
    assert (a.double() - ref).abs().max().item() / ref.abs().max().item() < 1e-5
    compiler.clear_memory_cache()


def test_key_text_of_a_30_step_shared_chain_is_short():
    """kernel/ir.py to_text, the kernel cache key: a node read twice is printed once with an id,
    so a 30 step chain (2^30 copies of the input as a tree) is a few thousand characters, growing
    by a fixed amount per step."""
    sizes = {n: len(_chain(n).to_text()) for n in (10, 30)}
    assert sizes[30] < 10000, sizes
    assert (sizes[30] - sizes[10]) / 20 < 300, sizes
    text = _chain(30).to_text()
    assert text == _chain(30).to_text()                               # deterministic
    assert "#0=" in text and text.count("x[i, j]") == 2               # once per read in step 1
    assert _chain(30).to_text() != _chain(29).to_text()


def test_key_text_without_sharing_prints_as_before():
    """A tree with no operation node read twice (leaves may repeat) prints the plain tree."""
    x = K.buffer("x", (4, C))
    i, j = K.axis("i", 4), K.axis("j", C)
    y = K.sigmoid(x[i, j]) * 2.0 + x[i, j]
    assert K.ir.to_text(y) == "((sigmoid(x[i, j]) * 2.0) + x[i, j])"
    s = K.sigmoid(x[i, j])
    assert K.ir.to_text(s * s) == "(#0=sigmoid(x[i, j]) * #0)"
