"""NVIDIA ahead of time builds plan as NVIDIA (kernel/nvaot.py): before, nvaot planned
inside target_limits, which made _nvidia_target False, so a float32 attention built for sm_80 or sm_90
planned the AMD tile (TRUESTAR_ATTENTION_F32=ieee). Now its default launch config is the one the torch
path plans for that chip (its SMs, shared memory and memory as device_limits, an NVIDIA torch), and
that config run on this NVIDIA GPU gives the torch path's bits. A build whose default spills takes the
relief ladder (TS890), which for an attention changes the pipeline stages only (order neutral), so the
built config gives the torch path's bits too (maintainer decision 12-02)."""
import ast
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir, nvaot, reference  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

needs = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _planned_default(b):
    """nvaot's default config: the build's own when no relief ran, else the one its TS890 note names."""
    for note in b.notes:
        if note.startswith("[TS890]") and "the default config " in note:
            text = note.split("the default config ", 1)[1]
            return ast.literal_eval(text[:text.index("}") + 1])
    return dict(b.config)


@needs
@pytest.mark.parametrize("n", [70, 1024, 2048])
@pytest.mark.parametrize("arch", ["sm_80", "sm_90"])
def test_nvaot_plans_float32_attention_as_the_torch_path_does_on_that_chip(monkeypatch, n, arch):
    """Fail before: the AMD tile (BN 32; 80427 and 181685 elements differ at 1024 and 2048)."""
    ok, why = nvaot.compile_available()
    if not ok:
        pytest.skip(why)
    monkeypatch.setenv("TRUESTAR_ATTENTION_F32", "ieee")
    import _torchfree_scan as S
    k = S._attention("float32")
    shapes = {b.name: (1, 2, n, 64) for b in k.inputs}
    b = nvaot.build(k, arch, shapes)
    planned = _planned_default(b)
    t = nvaot.target(arch)
    monkeypatch.setattr(tb, "device_limits", lambda: (t.sms, t.smem, t.memory))   # the torch path on that chip
    base = K.compile(k, "cuda", tune=False)
    ck, in_map, _ = ir.canonicalize(k)
    env_user = reference.bind_sizes(k, shapes)
    env = {sc.name: env_user[su.name] for bb in k.inputs
           for su, sc in zip(bb.shape, next(x for x in ck.inputs if x.name == in_map[bb.name]).shape)
           if isinstance(sc, ir.Sym)}
    torch_cfg = tb.default_config(base.art.plan, env)
    assert {x: planned[x] for x in ("BM", "BN")} == {x: torch_cfg[x] for x in ("BM", "BN")}, (planned, torch_cfg)
    g = torch.Generator().manual_seed(n)
    ins = {name: torch.randn(*sh, generator=g).cuda() for name, sh in shapes.items()}
    aot = K.compile(k, "cuda", tune=False, _config=dict(planned))
    built = K.compile(k, "cuda", tune=False, _config=dict(b.config))   # after the relief ladder

    def out(c):
        r = c(**ins)
        return (next(iter(r.values())) if isinstance(r, dict) else r).cpu()
    a, c, d = out(base), out(aot), out(built)
    assert torch.equal(a, c), (arch, n, planned, int((a != c).sum()))
    assert torch.equal(a, d), (arch, n, b.config, int((a != d).sum()))
