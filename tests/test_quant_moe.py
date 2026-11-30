"""Quantized experts (Mixtral, Qwen2 MoE with a shared expert) and quantized fused projections
(Phi 3 qkv_proj and gate_up_proj, split by rows) loaded by from_pretrained as native quantized
layers (docs/QUANT.md)."""

from __future__ import annotations

import json
import os

import pytest
import torch

from truestar import models
from truestar.interop.safetensors import save_file
from truestar.models.config import decoder_config
from truestar.models.loader import _leaves, build_model, name_map, quant_targets
from truestar.quant import formats as F

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")
BASE = {"vocab_size": 64, "hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "hidden_act": "silu", "tie_word_embeddings": False, "max_position_embeddings": 64,
        "torch_dtype": "float16"}
CONFIGS = {
    "mixtral": dict(BASE, model_type="mixtral", num_local_experts=4, num_experts_per_tok=2),
    "qwen2_moe": dict(BASE, model_type="qwen2_moe", num_experts=4, num_experts_per_tok=2,
                      moe_intermediate_size=128, shared_expert_intermediate_size=128, norm_topk_prob=True,
                      mlp_only_layers=[1], decoder_sparse_step=1),
    "phi3": dict(BASE, model_type="phi3", pad_token_id=0, sliding_window=None),
}


def _to32(t):
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


def gptq_tensors(qw: F.QuantWeight):
    """GPTQ v2 qweight, qzeros, scales (packers written from the documented layout)."""
    u = qw.codes().T
    N, K = qw.shape
    G = qw.fmt.group
    z = qw.zero.long().T
    words = torch.zeros((K // 8, N), dtype=torch.int64)
    for j in range(8):
        words |= u[j::8] << (4 * j)
    qz = torch.zeros((K // G, N // 8), dtype=torch.int64)
    for j in range(8):
        qz |= z[:, j::8] << (4 * j)
    return _to32(words), _to32(qz), qw.scale.T.contiguous()


def float_weights(raw, seed=0):
    """Every stored tensor a float folder of this config holds (the per expert spelling)."""
    cfg = decoder_config(raw)
    want = dict(_leaves(build_model(cfg, "f32").spec))
    g = torch.Generator().manual_seed(seed)
    fw = {}
    for hf, dests in name_map(cfg).items():
        if "block_sparse_moe." in hf or hf.endswith(("experts.gate_up_proj", "experts.down_proj")):
            continue
        shapes = [tuple(want[d].shape) for d, _ in dests]
        shp = shapes[0] if len(shapes) == 1 else (sum(s[0] for s in shapes),) + shapes[0][1:]
        t = torch.randn(*shp, generator=g) * 0.08
        fw[hf] = (1 + t if hf.endswith("norm.weight") else t).half()
    return cfg, fw


def folders(path, family, fmt="gptq"):
    raw = CONFIGS[family]
    cfg, fw = float_weights(raw)
    flt = dict(fw)
    for srcs, dsts, n, k in quant_targets(cfg):
        src = srcs[0]
        w = fw.pop(src + ".weight")
        if fmt == "gptq":
            qw = F.quantize_weight(w, "int4:g128:zp")
            fw[src + ".qweight"], fw[src + ".qzeros"], fw[src + ".scales"] = gptq_tensors(qw)
        else:
            qw = F.quantize_weight(w, "fp8_e4m3:b128")
            fw[src + ".weight"], fw[src + ".weight_scale_inv"] = qw.data, qw.scale
        flt[src + ".weight"] = qw.dequantize().float()
    qc = ({"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": False, "checkpoint_format": "gptq_v2"}
          if fmt == "gptq" else {"quant_method": "fp8", "weight_block_size": [128, 128]})
    out = []
    for sub, w, q in (("q", fw, qc), ("f", flt, None)):
        d = os.path.join(path, sub)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(dict(raw, quantization_config=q) if q else raw, f)
        save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(d, "model.safetensors"))
        out.append(d)
    return out


def _ids():
    return torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(2))


def test_rows_split_keeps_codes_and_scales():
    g = torch.Generator().manual_seed(1)
    w = torch.randn(384, 256, generator=g) * 0.05
    for spec in ("int4:g128:zp", "int8", "fp8_e4m3:channel", "fp8_e4m3:b128", "nf4"):
        q = F.quantize_weight(w, spec)
        part = q.rows(128, 256)
        assert torch.equal(part.dequantize(), q.dequantize()[128:256]), spec
    with pytest.raises(F.FormatError):
        F.quantize_weight(w, "fp8_e4m3:b128").rows(128, 192)       # cuts a 128 row scale block


@pytest.mark.parametrize("family", ["mixtral", "qwen2_moe", "phi3"])
def test_quantized_moe_and_fused_folders_match_their_dequantization(tmp_path, family):
    qdir, fdir = folders(str(tmp_path), family)
    lm = models.from_pretrained(qdir, dtype="f32")
    assert lm.info.quant == "int4:g128:zp"
    if family == "mixtral":
        leaf = lm.params["l0"]["mlp"]["experts"]["3"]["down_proj"]
        assert leaf["qdata"].dtype == torch.uint8 and "w" not in leaf
        assert "w" in lm.params["l0"]["mlp"]["gate"]                  # the router stays float
    if family == "phi3":
        assert lm.params["l1"]["self_attn"]["k_proj"]["qdata"].shape == (64, 64)
    a, b = lm(_ids()), models.from_pretrained(fdir, dtype="f32")(_ids())
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), float((a - b).abs().max())


def test_a_planted_error_in_one_expert_changes_the_logits(tmp_path):
    qdir, fdir = folders(str(tmp_path), "mixtral")
    from truestar.interop.safetensors import load_file
    p = os.path.join(qdir, "model.safetensors")
    sd = dict(load_file(p, mmap=False))            # no map left open: Windows refuses to replace a mapped file
    k = "model.layers.1.mlp.experts.2.up_proj.qzeros"
    sd[k] = sd[k].clone()
    sd[k][0, 0] ^= 1                                                  # one group's zero one step off
    save_file({n: v.contiguous() for n, v in sd.items()}, p)
    a, b = models.from_pretrained(qdir, dtype="f32")(_ids()), models.from_pretrained(fdir, dtype="f32")(_ids())
    assert not torch.allclose(a, b, rtol=1e-5, atol=1e-6)


def test_block_fp8_fused_split_off_a_block_boundary_is_ts464(tmp_path):
    qdir, _ = folders(str(tmp_path), "phi3", fmt="fp8")
    with pytest.raises(models.ModelLoadError) as e:
        models.from_pretrained(qdir)
    assert e.value.code == "TS464" and "cuts a 128 row scale block" in str(e.value)


def test_a_quantized_router_gate_is_ts464(tmp_path):
    qdir, _ = folders(str(tmp_path), "mixtral")
    from truestar.interop.safetensors import load_file
    p = os.path.join(qdir, "model.safetensors")
    sd = dict(load_file(p, mmap=False))            # no map left open: Windows refuses to replace a mapped file
    gw = sd.pop("model.layers.0.mlp.gate.weight")
    pad = torch.zeros(8, gw.shape[1], dtype=gw.dtype)
    pad[:4] = gw
    qw = F.quantize_weight(pad, "int4:g128:zp")
    sd["model.layers.0.mlp.gate.qweight"], sd["model.layers.0.mlp.gate.qzeros"], sd["model.layers.0.mlp.gate.scales"] = \
        gptq_tensors(qw)
    save_file({n: v.contiguous() for n, v in sd.items()}, p)
    with pytest.raises(models.ModelLoadError) as e:
        models.from_pretrained(qdir)
    assert e.value.code == "TS464" and any("mlp.gate" in s for s in e.value.problems)


@cuda
@pytest.mark.parametrize("family", ["mixtral", "phi3"])
def test_compiled_quantized_moe_and_fused_models_on_cuda(tmp_path, family):
    from truestar.compiler import CompiledExecutor
    qdir, fdir = folders(str(tmp_path), family)
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    got = lm(_ids()).float().cpu()
    want = models.from_pretrained(fdir, dtype="f32")(_ids()).float()
    assert float((got - want).norm() / want.norm()) < 2e-2
