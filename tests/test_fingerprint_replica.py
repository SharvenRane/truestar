"""The device replica fingerprint (src/truestar/parallel/fingerprint.py) and ExactDataParallel's
``replica_check="fingerprint"``: the lanes equal the Python integer definition on every path (torch
chunks, the Triton kernel under its interpreter when Triton is importable), every one word change and
every metadata change moves the digest, and the trainer with the fingerprint check trains the same bits
as with sha256, gives one fingerprint at W = 1, 2 and 4 over gloo, and stops a diverged replica (TS1947)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest
import torch

from truestar.parallel import fingerprint as F
from truestar.parallel.exact_dp import ExactDataParallel, run_world, state_sha256
from truestar.parallel.fixedpoint import FixedPointError
from truestar.parallel.transport import LoopbackTransport

from test_exact_dp import B, batch, build, loss_fn  # noqa: E402  (the model and data of the exact dp tests)

DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int64, torch.uint8, torch.bool)


def _tensor(dt, n, g):
    x = torch.randn(n, generator=g) * 1000
    return (x > 0) if dt == torch.bool else x.to(dt)


@pytest.mark.parametrize("dt", DTYPES, ids=str)
@pytest.mark.parametrize("n", [1, 2, 3, 5, 257])
def test_torch_lanes_equal_the_python_integer_definition(dt, n):
    g = torch.Generator().manual_seed(n)
    t = _tensor(dt, n, g)
    w = F.words(t)
    s0, s1 = F.salts(3, "w", t)
    got = tuple(int(v) & F._M64 for v in F._lanes_torch(w, s0, s1).tolist())
    assert got == F.lanes_reference(w.tolist(), s0, s1)


def test_chunked_lanes_equal_one_chunk(monkeypatch):
    g = torch.Generator().manual_seed(1)
    w = F.words(torch.randn(10007, generator=g))
    whole = F._lanes_torch(w, 5, 9)
    monkeypatch.setattr(F, "_CHUNK", 1000)
    assert torch.equal(F._lanes_torch(w, 5, 9), whole)


def test_words_pad_the_tail_with_zero_bytes():
    t = torch.tensor([1, 2, 3], dtype=torch.uint8)
    assert F.words(t).tolist() == [1 + (2 << 8) + (3 << 16)]
    assert F.words(torch.zeros(0)).numel() == 0


_HAS_TRITON = importlib.util.find_spec("triton") is not None or os.path.isdir(os.path.expanduser("~/tri_pkgs/triton"))

_INTERP = r"""
import os, sys
os.environ["TRITON_INTERPRET"] = "1"
import torch
from truestar.parallel import fingerprint as F
assert F.triton_ready(torch.device("cpu"), interpret=True), "triton did not build"
g = torch.Generator().manual_seed(0)
for dt in (torch.float32, torch.float16, torch.float64, torch.uint8):
    for n in (1, 3, 4095, 4097, 9000):
        t = (torch.randn(n, generator=g) * 1000).to(dt)
        w = F.words(t)
        s0, s1 = F.salts(1, "t", t)
        out = torch.zeros(2, dtype=torch.int64)
        F._lanes_triton(w, s0, s1, out)
        assert torch.equal(out, F._lanes_torch(w, s0, s1)), (dt, n)
        if n < 5000:
            assert tuple(int(v) & F._M64 for v in out.tolist()) == F.lanes_reference(w.tolist(), s0, s1)
print("TRITON_LANES_OK")
"""


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton is not importable here; the GPU run checks the kernel "
                                            "(OWED_GPU.md, test_fingerprint_gpu)")
def test_triton_kernel_equals_the_torch_lanes_under_the_interpreter():
    """The kernel's per program partial sums, added by atomics in any order, give the reference lanes.
    Runs in a child process (the interpreter is chosen when Triton is imported); Triton from the
    environment or from ~/tri_pkgs."""
    env = dict(os.environ)
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    extra = os.path.expanduser("~/tri_pkgs")
    env["PYTHONPATH"] = os.pathsep.join([src, extra] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", _INTERP], env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "TRITON_LANES_OK" in p.stdout, p.stdout[-2000:] + p.stderr[-4000:]


def test_every_one_word_change_and_every_metadata_change_moves_the_digest():
    g = torch.Generator().manual_seed(2)
    named = [("a", torch.randn(37, generator=g)), ("b", torch.randn(5, 3, generator=g).half()),
             ("c", torch.arange(9))]
    base = F.fingerprint(named)
    assert F.fingerprint([(n, t.clone()) for n, t in named]) == base        # bytes alone decide
    for j, (_, t) in enumerate(named):
        w = F.words(t).clone()
        for i in range(w.numel()):
            for bit in (0, 17, 31):
                w2 = w.clone()
                w2[i] ^= (1 << bit) if bit < 31 else -(1 << 31)
                b = w2.view(torch.uint8)[:t.numel() * t.element_size()]
                t2 = b.view(t.dtype).reshape(t.shape)
                if torch.equal(t2.view(torch.uint8), t.contiguous().view(torch.uint8)):
                    continue                                                     # a padding byte
                moved = [(n, t2 if k == j else u) for k, (n, u) in enumerate(named)]
                assert F.fingerprint(moved) != base, (j, i, bit)
    assert F.fingerprint([("z", named[0][1])] + named[1:]) != base              # a name
    assert F.fingerprint([named[1], named[0], named[2]]) != base                # the order
    assert F.fingerprint([(n, t.reshape(-1)) for n, t in named]) != base        # a shape
    assert F.fingerprint([named[0], ("b", named[1][1].float()), named[2]]) != base   # a dtype


def test_negative_zero_and_nan_payloads_are_bytes():
    z = F.fingerprint([("x", torch.tensor([0.0]))])
    assert F.fingerprint([("x", torch.tensor([-0.0]))]) != z
    a = torch.tensor([0x7FC00000], dtype=torch.int32).view(torch.float32)
    b = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    assert F.fingerprint([("x", a)]) != F.fingerprint([("x", b)])


def _train(tr, check, steps=3, perturb_rank=None):
    net, o = build("adamw")
    dp = ExactDataParallel(net, o, loss_fn, units=8, transport=tr, replica_check=check)
    if perturb_rank is not None and tr.rank == perturb_rank:
        def hook(d):
            if d.step_count == 3:          # after the update of step index 2
                with torch.no_grad():
                    next(d.model.parameters()).view(-1)[0] += 1e-3
        dp.debug_after_update = hook
    res = []
    try:
        for k in range(steps):
            r = dp.step(batch(k))
            res.append((r.loss.hex(), r.params_sha256, r.grads_sha256, r.params_fp, r.grads_fp))
    except FixedPointError as exc:
        return {"code": exc.code, "msg": str(exc), "steps": res}
    return {"steps": res, "sha": state_sha256(net),
            "params": [p.detach().clone() for p in net.parameters()]}


def test_fingerprint_check_trains_the_bits_of_the_sha256_check():
    torch.set_num_threads(1)
    a = _train(LoopbackTransport(), "sha256")
    b = _train(LoopbackTransport(), "fingerprint")
    assert a["sha"] == b["sha"]
    assert [s[0] for s in a["steps"]] == [s[0] for s in b["steps"]]                 # losses
    assert all(s[1] and s[2] and s[3] is None for s in a["steps"])
    assert all(s[1] is None and s[2] is None and len(s[3]) == 32 and len(s[4]) == 32 for s in b["steps"])
    assert len({s[3] for s in b["steps"]}) == 3                                       # one per step


def _world_fp(tr):
    return {"ok": _train(tr, "fingerprint"), "bad": _train(tr, "fingerprint", perturb_rank=tr.world - 1)}


def test_one_fingerprint_at_every_world_size_and_a_diverged_replica_stops():
    torch.set_num_threads(1)
    ref = _train(LoopbackTransport(), "fingerprint")
    for w in (2, 4):
        got = run_world(_world_fp, w, timeout=240.0)
        for r, res in enumerate(got):
            assert isinstance(res, dict), res
            assert res["ok"]["steps"] == ref["steps"], (w, r)
            assert res["ok"]["sha"] == ref["sha"]
            assert res["bad"]["code"] == "TS1947", (w, r, res["bad"])
            assert f"rank {w - 1}" in res["bad"]["msg"] and "fingerprint" in res["bad"]["msg"]
            assert len(res["bad"]["steps"]) == 2                                      # steps 0 and 1 passed


def test_replica_check_takes_its_two_values():
    net, o = build("sgd")
    for bad in ("md5", "", None, 1):
        with pytest.raises(FixedPointError, match="TS1944"):
            ExactDataParallel(net, o, loss_fn, units=8, replica_check=bad)
    assert B % 8 == 0


def test_bench_side_names_carry_the_fingerprint_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bench_dist_scaling", os.path.join(os.path.dirname(__file__), "..", "scripts", "bench_dist_scaling.py"))
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    assert b.parse_side("truestar_u4_ovl_c1_fp") == ("truestar", 4, "ovl", 1)
    assert b.parse_side("truestar_u4_ovl_c1_fp_cta1") == ("truestar", 4, "ovl", 1)
    assert b.side_check("truestar_u4_ovl_c1_fp_cta1") == "fingerprint" and b.side_ctas("truestar_u4_ovl_c1_fp_cta1") == 1
    assert b.side_check("truestar_u4_ovl_c1") == "sha256" and b.side_check("ddp") == "sha256"
