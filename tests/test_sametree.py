"""lumen.sametree (roadmap 04-15): a static same bits certificate for two schedules of one tile
program, read from their PTX. CPU tests build the PTX without a GPU; the last test launches the
certified schedules on a GPU and compares their bits with the default's."""

import re

import numpy as np
import pytest

from truestar import kernel as K, lumen
from truestar.lumen import ptx as P
from truestar.lumen import sametree as ST
from truestar.lumen import trees as T

ARCH = "sm_89"


def _kern(name):
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N)); w = K.buffer("w", (N,)); b = K.buffer("b", (N,))
    i, j = K.axis("i", M), K.axis("j", N)
    r1, r2 = K.axis("r1", N), K.axis("r2", N)
    v = x[i, j]
    if name == "layernorm":
        mean = K.reduce_sum(r1, x[i, r1]) / K.dim(N)
        d = x[i, r2] - mean
        var = K.reduce_sum(r2, d * d) / K.dim(N)
        e = (v - mean) * K.rsqrt(var + 1e-5) * w[j] + b[j]
    elif name == "stats":           # the layer norm statistics alone: mean and sum of squares
        return K.kernel(name, [K.output("m", (i,), K.reduce_sum(r1, x[i, r1]) / K.dim(N), "float32"),
                               K.output("q", (i,), K.reduce_sum(r2, x[i, r2] * x[i, r2]), "float32")])
    elif name == "rowmax":
        return K.kernel(name, [K.output("y", (i,), K.reduce_max(r1, K.abs_(x[i, r1])), "float32")])
    else:
        raise KeyError(name)
    return K.kernel(name, [K.output("y", (i, j), e)])


def _setup(name, m, n, aligned=True):
    k = _kern(name)
    lk = lumen.compile(k)
    shapes = {b.name: ((m, n) if len(b.shape) == 2 else (n,)) for b in k.inputs}
    _, env = lk._env(shapes)
    base = lk._schedule(env, 4, aligned)
    prog = lk.progs[base.mode == "looped"]
    acc = lk._lane_accesses()

    def spec(s):
        d = {f"unit_{b}_{ld}": True for b, _, ld, _ in acc}
        d["vec_ok"] = s.v > 1 and aligned and n % s.v == 0
        return d

    return lk, prog, base, spec


def _declared(s):
    slots = s.BC * (2 if s.mode == "looped" else 1)
    return T.instantiate(s.tree(), slots).fingerprint()


CASES = [("layernorm", 64, 1024, True), ("layernorm", 37, 1000, False), ("stats", 64, 1024, True),
         ("stats", 300, 16, True), ("rowmax", 64, 1024, True), ("layernorm", 4, 20000, True)]


@pytest.mark.parametrize("name,m,n,aligned", CASES)
def test_the_certificate_splits_schedules_and_agrees_with_the_declared_trees(name, m, n, aligned):
    lk, prog, base, spec = _setup(name, m, n, aligned)
    res = ST.admissible(prog, base, spec, ARCH, ST.variants(base, 4, aligned))
    judged = [(c, cert) for c, cert in res if not cert.reason.startswith("not generated")]
    assert judged
    for c, cert in judged:
        # read from the PTX of both schedules, the certificate is exactly "same declared tree"
        assert cert.same == (_declared(c) == _declared(base)), (c, cert.reason)
    if base.mode != "looped":
        assert any(cert.same for _, cert in judged), "no other row count or warp count keeps the tree"
        assert any(not cert.same for _, cert in judged), "every candidate certified: suspicious"


def _shfl_swap(text):
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if "shfl.sync.bfly" in l]
    a, b = idx[0], idx[1]
    da = re.search(r", (\d+), 31", lines[a]).group(1)
    db = re.search(r", (\d+), 31", lines[b]).group(1)
    assert da != db
    lines[a] = lines[a].replace(f", {da}, 31", f", {db}, 31")
    lines[b] = lines[b].replace(f", {db}, 31", f", {da}, 31")
    return "\n".join(lines)


def test_a_candidate_whose_ptx_reorders_the_lane_tree_is_refused():
    lk, prog, base, spec = _setup("stats", 64, 1024)
    same = [c for c, cert in ST.admissible(prog, base, spec, ARCH, ST.variants(base, 4, True)) if cert.same]
    c = same[0]
    t0, tc = P.generate(prog, base, spec(base), ARCH), P.generate(prog, c, spec(c), ARCH)
    assert ST.certify(prog, base, c, spec, ARCH, (t0, tc)).same
    bad = ST.certify(prog, base, c, spec, ARCH, (t0, _shfl_swap(tc)))
    assert not bad.same and "differ" in bad.reason


def test_another_thread_fold_or_row_width_is_refused():
    lk, prog, base, spec = _setup("stats", 64, 1024)
    other = "seq" if base.fold == "pairwise" else "pairwise"
    f = P.TileSchedule(base.mode, base.BR, base.BC, base.W, base.v, other)
    cert = ST.certify(prog, base, f, spec, ARCH)
    if base.v > 1:
        assert not cert.same and "differ" in cert.reason
    wide = P.TileSchedule(base.mode, base.BR, base.BC * 2, base.W, base.v, base.fold)
    cert = ST.certify(prog, base, wide, spec, ARCH)
    assert not cert.same and "slots" in cert.reason


def test_a_bare_add_in_the_candidate_is_refused():
    lk, prog, base, spec = _setup("stats", 64, 1024)
    t0 = P.generate(prog, base, spec(base), ARCH)
    cert = ST.certify(prog, base, base, spec, ARCH, (t0, t0.replace("add.rn.f32", "add.f32", 1)))
    assert not cert.same and "rounding" in cert.reason


def test_the_certified_schedules_give_the_default_bits_on_a_gpu(monkeypatch):
    torch = pytest.importorskip("torch")
    from truestar.lumen import driver
    if not torch.cuda.is_available() or not driver.available() \
            or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs CUDA sm_80 or newer and the CUDA driver library")
    checked = 0
    for name, m, n, aligned in CASES:
        lk, prog, base, spec = _setup(name, m, n, aligned)
        k = lk.kernel
        g = torch.Generator(device="cuda").manual_seed(7)
        ins = {}
        for b in k.inputs:
            shape = (m, n) if len(b.shape) == 2 else (n,)
            t = torch.randn(*shape, device="cuda", generator=g) * 3
            t.view(-1)[::97] = -0.0
            ins[b.name] = t
        ref = {o: t.clone() for o, t in lk(**ins).items()}
        assert lk.last.sched == base
        for c, cert in ST.admissible(prog, base, spec, ARCH, ST.variants(base, 4, aligned)):
            if not cert.same:
                continue
            monkeypatch.setattr(lk, "_schedule", lambda env, esize, al, c=c: c)
            got = lk(**ins)
            assert lk.last.sched == c
            for o in ref:
                assert torch.equal(ref[o].view(torch.int32), got[o].view(torch.int32)), (name, c, o)
            checked += 1
        monkeypatch.undo()
    assert checked > 0
