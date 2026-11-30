"""G19 end to end: the first call of the 124M GPT training step (dim 768, 12 blocks, vocab 50304, ctx
1024; the model of scripts/native_dp_bench.py), with its float64 check on, fits the GPU it runs on.
Two rows, the share of one rank of a data parallel pair at global batch 4. Opt in
(TRUESTAR_G19_GPT=1): several minutes of float64 checks. Before the fix the same step ran out of
memory in verify.compare_torch and bias.lean_test on a 15 GiB T4."""

import os
import sys

import pytest
import torch

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(os.environ.get("TRUESTAR_G19_GPT") != "1", reason="opt in: TRUESTAR_G19_GPT=1")]


def test_gpt_124m_first_call_with_its_check_fits(tmp_path):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")
    sys.path.insert(0, os.path.abspath(here))
    import first_call_memory as F
    rows = os.environ.get("TRUESTAR_G19_ROWS", "2")
    extra = os.environ.get("TRUESTAR_G19_ARGS", "").replace(",", " ").split()   # e.g. "--depth,2,--steps,1"
    res = F.main(["--batch", rows, "--steps", "2", "--out", str(tmp_path / "fcm.json")] + extra)
    print("ESTIMATES", res.get("estimates"))
    print("LARGE ROOM ASKS", res.get("large_room_asks"))
    print("PEAK", res.get("peak_mb"), "OF", res.get("total_mb"))
    for k, v in list(res.get("rows", {}).items())[:6]:
        print("ROW", round(v["max_extra_mb"]), round(v["max_peak_mb"]), v["calls"], k)
    assert res["ok"], res.get("error", "") + "\n" + res.get("trace", "")
    assert res["peak_mb"] < res["total_mb"]
