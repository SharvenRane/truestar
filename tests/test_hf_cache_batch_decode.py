"""Cached decode at a batch wider than the import example (Qwen3 Next): the 12-02 bench (bench pass
3599dbcc, H_qwen3next_b8.json) found the Qwen3 Next class decode at batch 8 raising a bare KeyError
while batch 1 decoded token equal to transformers. Every batch from 1 to 8 must decode and give
transformers' greedy tokens, bitwise the same on a second call."""
from __future__ import annotations

import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import testing_hf  # noqa: E402
from truestar.ir import hf_cache  # noqa: E402

HAVE = "qwen3_next" in testing_hf.cached_families()
pytestmark = pytest.mark.skipif(not HAVE, reason="needs a transformers with Qwen3 Next (5.24)")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
PROMPT, NEW = 16, 6

_DEC = {}


def _decoder():
    """The float64 import from a batch 2 example (as scripts/bench_linattn_decode_model.py imports)."""
    if "d" not in _DEC:
        model = testing_hf.build_cached("qwen3_next", torch.float32)
        model.generation_config.eos_token_id = model.config.eos_token_id = None
        example = testing_hf._ids(2, seq=PROMPT, seed=11)
        _DEC["d"] = (model, hf_cache.import_decoder(copy.deepcopy(model).double().cpu(), example))
    return _DEC["d"]


def _want(model, ids):
    cfg = transformers.GenerationConfig(max_new_tokens=NEW, do_sample=False, use_cache=True, pad_token_id=0)
    with torch.no_grad():
        return model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=cfg)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3, 8])
def test_qwen3_next_decodes_at_every_batch(device, batch):
    model, dec = _decoder()
    compiled = hf_cache.CachedDecoder(dec.prefill, dec.step, dec.slots).compile(device, "float32")
    ids = testing_hf._ids(batch, seq=PROMPT, seed=12).to(device)
    got = compiled.generate(ids, NEW)
    assert got.shape == (batch, PROMPT + NEW)
    assert torch.equal(compiled.generate(ids, NEW), got)
    want = _want(copy.deepcopy(model).to(device), ids)
    assert torch.equal(got.cpu(), want.cpu())
