"""Quantized folders loaded as float weights: ``models.from_pretrained(folder, dequantize=True)``.

The native quantized model runs int4, int8, FP8, NF4 and affine linears; MXFP4, MXFP8 and NVFP4 folders
(compressed tensors and ModelOpt, the layouts of the public checkpoints read by
scripts/real_quant_hub_check.py) load through ``dequantize=True`` instead: every quantized linear becomes
the checkpoint's value, codes times scales, in float64. The proof here is bitwise: in float64 the
model's logits equal those of a plain float64 folder whose weights come from the independent decoders
of tests/test_quant_mx_ckpt.py (written from the OCP MX and NVFP4 definitions, not from truestar.quant).

compressed tensors NVFP4 divides by a float32 global scale g. Its value E2M1 * scale / g has no exact
float32 multiplier, so the kernel path refuses it (TS464, test_quant_mx_ckpt.py); as float weights every
value is the division rounded once in float64, checked here against exact rational arithmetic.
"""

from __future__ import annotations

import json
import os
from fractions import Fraction

import pytest
import torch

pytest.importorskip("safetensors")

from truestar import models                                          # noqa: E402
from truestar.interop.safetensors import save_file                   # noqa: E402
from truestar.models.loader import ModelLoadError                    # noqa: E402
from truestar.quant import ckpt                                      # noqa: E402

from test_quant_mx_ckpt import e2m1, e4m3, ref_mxfp4, ref_nvfp4, ue8m0, unpack_fp4  # noqa: E402

F64 = torch.float64
V, D, I, H, KV = 64, 64, 128, 2, 1
HD = D // H
A, M = "model.layers.{}.self_attn.", "model.layers.{}.mlp."
SHAPES = {"q_proj": (H * HD, D), "k_proj": (KV * HD, D), "v_proj": (KV * HD, D), "o_proj": (D, H * HD),
          "gate_proj": (I, D), "up_proj": (I, D), "down_proj": (D, I)}
LAYERS = 2


def _config(qc=None):
    c = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I,
         "num_hidden_layers": LAYERS, "num_attention_heads": H, "num_key_value_heads": KV,
         "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False,
         "max_position_embeddings": 64, "torch_dtype": "bfloat16"}
    if qc is not None:
        c["quantization_config"] = qc
    return c


def _write(folder, weights, qc=None):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        json.dump(_config(qc), f)
    save_file(weights, os.path.join(folder, "model.safetensors"))
    return folder


def _linear_names():
    for li in range(LAYERS):
        for n in SHAPES:
            yield (A if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else M).format(li) + n, SHAPES[n]


def _float_rest(g):
    w = {"model.embed_tokens.weight": torch.randn(V, D, generator=g).to(torch.bfloat16),
         "model.norm.weight": (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16),
         "lm_head.weight": (0.2 * torch.randn(V, D, generator=g)).to(torch.bfloat16)}
    for li in range(LAYERS):
        for n in ("input_layernorm", "post_attention_layernorm"):
            w[f"model.layers.{li}.{n}.weight"] = (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)
    return w


def _codes(g, n, lo, hi):
    return torch.randint(lo, hi, (n,), generator=g, dtype=torch.int64)


def _fp4_bytes(g, N, K):
    return torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.int64).to(torch.uint8)


def _e4m3_scales(g, N, B):
    # positive, finite E4M3 bytes around 2^-4 .. 2^1 (exponent fields 3 to 8)
    return _codes(g, N * B, 0x18, 0x48).to(torch.uint8).reshape(N, B).view(torch.float8_e4m3fn)


def _ue8m0(g, N, B):
    return _codes(g, N * B, 118, 128).to(torch.uint8).reshape(N, B)


def _fp8_codes(g, N, K):
    c = _codes(g, N * K, 0, 0x7F).reshape(N, K)                     # no NaN (0x7F / 0xFF)
    sign = torch.randint(0, 2, (N, K), generator=g, dtype=torch.int64) << 7
    return (c | sign).to(torch.uint8).view(torch.float8_e4m3fn)


def ref_divided(packed, scale, g):
    return ref_nvfp4(packed, scale, 1.0) / torch.tensor(float(g), dtype=F64)


def build(tmp, kind, seed=0, extra=None):
    """(quantized folder, float64 reference folder) of one layout."""
    g = torch.Generator().manual_seed(seed)
    q, ref = _float_rest(g), {}
    for name, (N, K) in _linear_names():
        if kind == "ct_mxfp4":
            wp, ws = _fp4_bytes(g, N, K), _ue8m0(g, N, K // 32)
            q[f"{name}.weight_packed"], q[f"{name}.weight_scale"] = wp, ws
            q[f"{name}.weight_shape"] = torch.tensor([N, K], dtype=torch.int64)
            ref[name] = ref_mxfp4(wp, ws)
        elif kind == "ct_mxfp8":
            w, ws = _fp8_codes(g, N, K), _ue8m0(g, N, K // 32)
            q[f"{name}.weight"], q[f"{name}.weight_scale"] = w, ws
            ref[name] = e4m3(w.view(torch.uint8)) * ue8m0(ws).repeat_interleave(32, dim=1)
        elif kind == "modelopt_nvfp4":
            w, ws = _fp4_bytes(g, N, K), _e4m3_scales(g, N, K // 16)
            t = torch.tensor(0.0123, dtype=torch.float32)                # not a power of two
            q[f"{name}.weight"], q[f"{name}.weight_scale"], q[f"{name}.weight_scale_2"] = w, ws, t
            q[f"{name}.input_scale"] = torch.tensor(0.5, dtype=torch.float32)
            ref[name] = ref_nvfp4(w, ws, t)
        elif kind == "ct_nvfp4":
            wp, ws = _fp4_bytes(g, N, K), _e4m3_scales(g, N, K // 16)
            gs = torch.tensor([448.0 * 6.0 / 0.37], dtype=torch.float32)   # 1/g not a float32
            q[f"{name}.weight_packed"], q[f"{name}.weight_scale"] = wp, ws
            q[f"{name}.weight_global_scale"] = gs
            q[f"{name}.input_global_scale"] = torch.tensor([3.0], dtype=torch.float32)
            ref[name] = ref_divided(wp, ws, gs)
        else:
            raise ValueError(kind)
        if name.endswith("k_proj"):
            q[f"{name}.k_scale"] = torch.tensor(1.0, dtype=torch.float32)
        if name.endswith("v_proj"):
            q[f"{name}.v_scale"] = torch.tensor(1.0, dtype=torch.float32)
    if extra:
        extra(q)
    qc = ({"quant_algo": "NVFP4", "quant_method": "modelopt"} if kind == "modelopt_nvfp4"
          else {"quant_method": "compressed-tensors", "format": kind[3:] + "-pack-quantized"})
    qdir = _write(os.path.join(tmp, kind, "q"), q, qc)
    flt = {k: v.to(F64) for k, v in _float_rest(torch.Generator().manual_seed(seed)).items()}
    flt.update({f"{n}.weight": w for n, w in ref.items()})
    return qdir, _write(os.path.join(tmp, kind, "f"), flt)


KINDS = ("ct_mxfp4", "ct_mxfp8", "modelopt_nvfp4", "ct_nvfp4")


@pytest.mark.parametrize("kind", KINDS)
def test_dequantized_folder_is_bitwise_the_float64_reference(tmp_path, kind):
    qdir, fdir = build(str(tmp_path), kind)
    lm = models.from_pretrained(qdir, dtype="f64", dequantize=True)
    ref = models.from_pretrained(fdir, dtype="f64")
    ids = torch.randint(0, V, (2, 7), generator=torch.Generator().manual_seed(1))
    a, b = lm(ids), ref(ids)
    assert a.dtype == F64 and torch.equal(a, b)
    codes = [i.code for i in lm.info.quant_issues]
    assert "TS467" in codes
    assert sum(n.endswith(("k_scale", "v_scale")) for n in lm.info.ignored) == 2 * LAYERS
    assert "TS466" not in codes                                     # weights only: no static scale claim


def test_dequantized_f32_rounds_once_from_the_exact_value(tmp_path):
    qdir, fdir = build(str(tmp_path), "modelopt_nvfp4")
    lm = models.from_pretrained(qdir, dequantize=True)              # f32 by default
    assert lm.model.dtype == "f32"
    ref = models.from_pretrained(fdir, dtype="f32")                 # float64 file, rounded once to f32
    ids = torch.randint(0, V, (1, 5), generator=torch.Generator().manual_seed(2))
    assert torch.equal(lm(ids), ref(ids))


def test_planted_wrong_scale_changes_the_logits(tmp_path):
    """The bitwise test above can fail: one block scale one step off moves the logits."""
    name = A.format(0) + "q_proj"

    def bump(q):
        s = q[f"{name}.weight_scale"].clone()
        s[3, 1] += 1
        q[f"{name}.weight_scale"] = s

    qdir, fdir = build(str(tmp_path), "ct_mxfp4", extra=bump)
    ids = torch.randint(0, V, (1, 6), generator=torch.Generator().manual_seed(3))
    a = models.from_pretrained(qdir, dtype="f64", dequantize=True)(ids)
    b = models.from_pretrained(fdir, dtype="f64")(ids)
    assert not torch.equal(a, b)


def test_divided_nvfp4_is_the_division_rounded_once():
    g = torch.Generator().manual_seed(4)
    N, K = 16, 64
    wp, ws = _fp4_bytes(g, N, K), _e4m3_scales(g, N, K // 16)
    gs = torch.tensor([2688.0 / 0.37], dtype=torch.float32)
    with pytest.raises(ckpt.QuantImportError, match="TS464"):
        ckpt.from_compressed_nvfp4(wp, ws, gs)                       # the kernel path still refuses
    w = ckpt.from_compressed_nvfp4(wp, ws, gs, divided=True)
    assert isinstance(w, ckpt.DividedNVFP4) and tuple(w.shape) == (N, K)
    d = w.dequantize()
    codes = unpack_fp4(wp)
    scale = e4m3(ws.view(torch.uint8)).repeat_interleave(16, dim=1)
    gq = Fraction(float(gs))
    for i in range(N):
        for k in range(K):
            exact = Fraction(float(e2m1(codes[i, k]))) * Fraction(float(scale[i, k])) / gq
            assert float(d[i, k]) == float(exact)                   # Fraction -> float rounds to nearest
    imp = ckpt.import_linears({"x.weight_packed": wp, "x.weight_scale": ws, "x.weight_global_scale": gs},
                              {"quant_method": "compressed-tensors"}, divided=True)
    assert list(imp.divided) == ["x"] and not imp.weights
    out, issues = ckpt.dequantize_state_dict({"x.weight_packed": wp, "x.weight_scale": ws,
                                              "x.weight_global_scale": gs}, {}, dtype=F64)
    assert torch.equal(out["x.weight"], d) and any("global scale" in i.message for i in issues)


def test_native_path_still_refuses_fp4_folders(tmp_path):
    qdir, _ = build(str(tmp_path), "ct_nvfp4")
    with pytest.raises(ModelLoadError, match="TS464"):
        models.from_pretrained(qdir)


def test_dequantize_needs_a_quantized_folder(tmp_path):
    _, fdir = build(str(tmp_path), "ct_mxfp4")
    with pytest.raises(ValueError, match="quantization_config"):
        models.from_pretrained(fdir, dequantize=True)
