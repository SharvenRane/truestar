"""A float16 EXL2 model's fused rotary attention: the kernel rounds the rotated query (x cos +
rotate_half(x) sin, computed inside the kernel) to float16 for its tensor core dot, so the kernel IR
must say so (rnd) or the first call float64 check judges the kernel against an unrounded query.

Repro (12-02, G14): the quant decode harness's tiny synthetic EXL2 folder, ids from seed 1202, B 1:
'DecoderLM.decode:%attention ... relative error 0.00311 > tolerance 0.003' (ProgramMismatchError) on a
correct kernel. Seeds 1 to 8 and B 2 passed, so this exact case is the test. CUDA only (the float16
compiled executor); the CPU path runs the float64 reference and has no tensor core rounding."""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the float16 compiled executor needs CUDA")
def test_float16_exl2_rotary_attention_passes_its_first_call_check(tmp_path):
    pytest.importorskip("safetensors", reason="the exl2 folder is read with safetensors (truestar[serving]), not installed")
    import bench_quant_decode as H
    import test_bench_quant_decode_smoke as S
    folder = S._exl2_folder(str(tmp_path))
    side = H._Truestar(folder, "cuda", 11)
    g = torch.Generator().manual_seed(1202)
    ids_all = torch.randint(32, 64, (2, 8), generator=g)
    side.plan(8, 2, "cuda")
    # B 1, 2 decode steps: prefill then decode; a ProgramMismatchError here is the bug
    _, _, first, toks = H._run(side, ids_all, 1, 2, "cuda")
    assert torch.isfinite(first).all()
    assert toks.shape == (1, 2)
