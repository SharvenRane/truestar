"""Block FP8 (fp8_e4m3:b128) with tiny scales. The fused step forms
sa * sb first; when that product is subnormal (or flushed) while part * sa * sb is a normal float32,
the step loses precision the old (part * sa) * sb form kept. The derived bound (3 u S extra) assumes
a relative u on the scale product."""
import pytest
import torch

from truestar.quant import formats as F
from gpucaps import fp8
from truestar.quant import verify as V

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")


@cuda
@fp8
@pytest.mark.parametrize("dt", [torch.bfloat16])
@pytest.mark.parametrize("s", [1.0, 1e-18, 1e-19, 5e-20, 3e-20, 2e-20, 1e-20])
def test_review03_block_fp8_tiny_scales_inside_the_bound(s, dt):
    g = torch.Generator(device="cuda").manual_seed(1)
    x = (torch.randn(64, 1024, device="cuda", generator=g) * s).to(dt)
    w = torch.randn(384, 1024, device="cuda", generator=g) * s
    qw = F.quantize_weight(w, "fp8_e4m3:b128")
    chk = V.verify_kernel(x, qw, diagnose_on_fail=False)
    sw = qw.scale.float()
    print(f"s={s:g} dt={dt} ok={chk.ok} matmul_ok={chk.matmul_ok} ratio={chk.ratio if hasattr(chk, 'ratio') else chk}"
          f" sw_min={float(sw[sw > 0].min()) if (sw > 0).any() else 0:.3g}", flush=True)
    assert chk.matmul_ok, str(chk.message)
