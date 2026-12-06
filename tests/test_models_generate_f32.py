"""A float32 checkpoint decodes with the default executor (the float64 reference interpreter): its returned cache
goes back into the next step in the dtype the model declares. Before: InputError, cache k must have dtype f32,
got torch.float64 (docs5, the first example of docs/MODELS.md)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import models  # noqa: E402

V = 48


def _saved(tmp_path):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                   tie_word_embeddings=False)
    hf = transformers.LlamaForCausalLM(cfg).eval()
    hf.save_pretrained(str(tmp_path), safe_serialization=True)
    return hf


def test_generate_works_for_a_float32_checkpoint_with_the_default_executor(tmp_path):
    hf = _saved(tmp_path)
    lm = models.from_pretrained(str(tmp_path), dtype="f32")
    ids = torch.randint(0, V, (2, 4), generator=torch.Generator().manual_seed(2))
    out = lm.generate(ids, 5)
    ref = ids
    with torch.no_grad():
        for _ in range(5):
            ref = torch.cat([ref, hf(ref).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(out, ref)


def test_the_cache_keeps_the_declared_dtype_and_float64_models_are_untouched(tmp_path):
    _saved(tmp_path)
    ids = torch.randint(0, V, (1, 3), generator=torch.Generator().manual_seed(3))
    lm32 = models.from_pretrained(str(tmp_path), dtype="f32")
    cache = lm32.init_cache(1, 6)
    _, cache = lm32.step(ids, torch.arange(3), cache)
    assert cache["l0"]["k"].dtype == torch.float32
    lm64 = models.from_pretrained(str(tmp_path), dtype="f64")
    cache = lm64.init_cache(1, 6)
    _, cache = lm64.step(ids, torch.arange(3), cache)
    assert cache["l0"]["k"].dtype == torch.float64


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("ids_device", ["cpu", "cuda"])
@pytest.mark.parametrize("masked", [False, True])
def test_generate_on_a_cuda_executor_keeps_the_tokens_on_the_ids_device(tmp_path, ids_device, masked):
    """NQ291: a CUDA CompiledExecutor returns CUDA logits; generate appended those argmax tokens to CPU ids and
    torch.cat refused the mixed devices. Now every token goes to the device of ids, for padded batches too,
    and the tokens equal the transformers greedy decode."""
    from truestar.compiler import CompiledExecutor
    hf = _saved(tmp_path)
    lm = models.from_pretrained(str(tmp_path), dtype="f32", executor=CompiledExecutor("cuda", "float32"))
    ids = torch.randint(0, V, (2, 4), generator=torch.Generator().manual_seed(5))
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]) if masked else None
    out = lm.generate(ids.to(ids_device), 4, mask=mask)
    assert out.device.type == ids_device and out.shape == (2, 8)
    ref = ids
    am = mask if masked else torch.ones_like(ids)
    with torch.no_grad():
        for _ in range(4):
            pos = (am.cumsum(-1) - 1).clamp_min(0)
            nxt = hf(ref, attention_mask=am, position_ids=pos).logits[:, -1].argmax(-1, keepdim=True)
            ref = torch.cat([ref, nxt], dim=1)
            am = torch.cat([am, torch.ones_like(nxt)], dim=1)
    assert torch.equal(out.cpu(), ref)
