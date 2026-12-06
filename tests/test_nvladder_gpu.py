"""The NVIDIA relief ladder changes nothing where the default does not need local memory (sm_120 and any
GPU whose defaults do not spill): the 19 representative kernels run with the ladder and with it switched
off (the base behaviour) give the same output bits, take the same config, and none of them is relieved."""
import hashlib

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _run(ladder_off, monkeypatch):
    from truestar.kernel import compiler, nvaot, rocm_cases
    from truestar.kernel import triton_backend as tb
    if ladder_off:
        monkeypatch.setattr(nvaot, "relief_ladder", lambda p, env, cfg: [])
    out = {}
    for name, k, shapes, kw in rocm_cases.cases():
        g = torch.Generator(device="cuda").manual_seed(1234)
        ck = compiler.compile(k, "cuda", tune=False, **kw)
        args = [(torch.randn(tuple(shapes[b.name]), device="cuda", generator=g) * 0.5).to(getattr(torch, b.dtype))
                for b in k.inputs]
        try:
            res = ck(*args)
        except tb.ConfigResourceError as e:     # a T4's 64 KiB: TS700, the case has no launch here
            if "TS700" not in str(e) or "shared memory" not in str(e):
                raise
            out[name] = ("TS700", "", "", 0)
            continue
        res = res if isinstance(res, (tuple, list)) else (res,)
        h = hashlib.sha256()
        for r in res:
            h.update(r.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        L = list(ck._fast.values())[0]
        out[name] = (h.hexdigest(), str(L.config), L.config_source,
                     tb.local_bytes(L.fn) if getattr(L, "fn", None) is not None else 0)
    return out


def test_the_ladder_is_a_no_op_where_defaults_do_not_spill(monkeypatch):
    cc = torch.cuda.get_device_capability()
    with_ladder = _run(False, monkeypatch)
    monkeypatch.undo()
    base = _run(True, monkeypatch)
    print(torch.cuda.get_device_name(), cc)
    for name in with_ladder:
        print(name, with_ladder[name][0][:16], with_ladder[name][1:], base[name][0][:16])
    if cc != (12, 0):
        pytest.skip("the no-op claim is proved on sm_120")
    for name in with_ladder:
        assert with_ladder[name][3] == 0, name                      # no default needs local memory here
        assert "relief" not in with_ladder[name][2], name
        assert with_ladder[name] == base[name], name                # same bits, config, source
