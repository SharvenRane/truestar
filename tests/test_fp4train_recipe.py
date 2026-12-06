"""The end to end FP4 training recipe (scripts/fp4train_recipe.py, entry point scripts/fp4_recipe.py):
every row learns, the quantized rows stay near bfloat16, FP4 reruns are bitwise equal and the first
step bars hold. Run with -s to see the loss table (docs/FP4_TRAINING.md quotes it)."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest
import torch

STEPS = 600
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_recipe_trains_on_the_cpu(tmp_path):
    torch.set_num_threads(2)
    entry = _load("fp4_recipe")
    out = tmp_path / "r.json"
    assert entry.run(str(out), STEPS, "cpu") == 0
    res = json.loads(out.read_text())
    assert res["pass"] and set(res["rerun_sha"]) == {"nvfp4", "mxfp4"}


def test_the_pass_check_refuses_a_run_that_differs_bitwise():
    R = _load("fp4train_recipe")
    res = R.main(30, "cpu")
    assert not R.failures(res) or all("learn" in f for f in R.failures(res))
    res["rerun_sha"]["nvfp4"] = "0" * 16
    assert any("bitwise" in f for f in R.failures(res))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_recipe_trains_on_cuda(tmp_path):
    entry = _load("fp4_recipe")
    assert entry.run(str(tmp_path / "r.json"), STEPS, "cuda") == 0
