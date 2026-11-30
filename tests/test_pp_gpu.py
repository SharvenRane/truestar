"""Pipeline parallel on GPU ranks (scripts/pp_gpu_check.py): two ranks on the one GPU of this machine
over gloo, every stage compiled for CUDA, bitwise the one GPU accumulated step for a native model and
for a torch nn.Sequential through the TS680 bridge. The same script runs one rank per GPU over NCCL
(Kaggle 2x T4)."""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _cuda():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _cuda(), reason="needs CUDA and Triton")
def test_pipeline_stages_on_gpu_ranks_are_bitwise_the_one_gpu_step(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
    import pp_gpu_check as P
    out = tmp_path / "pp.json"
    code = P.main(["--device", "shared", "--world", "2", "--micro", "4", "--out", str(out)])
    import json
    rep = json.loads(out.read_text())
    assert code == 0, (rep["summary"], {n: [x.get("error", "")[:400] for x in rep[n]["ranks"] if "error" in x]
                                        for n in rep["summary"]})
