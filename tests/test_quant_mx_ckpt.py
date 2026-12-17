"""MXFP4, MXFP8 and NVFP4 checkpoints read byte for byte (truestar.quant.ckpt, block scaled section).

Two kinds of evidence:

* Producer fixtures (tests/data/quant_fixtures/bs_*.safetensors, scripts/quant_fixtures_block_scaled.py):
  tiny weights written by compressed-tensors (MXFP4, MXFP8, NVFP4) and ModelOpt (NVFP4) themselves, with
  each producer's own dequantization stored next to them. Truestar's dequantized values must equal the
  producer's bit for bit (ModelOpt: after its float32 rounding of the block scale product, see below).
* Real slices (scripts/fetch_lowbit_ckpt_slices.py, not committed): the leading rows of one expert of
  Amazon-FMR/Ergo (MXFP4), Amazon-FMR/Ergo-mxfp8, openai/gpt-oss-20b (MXFP4), moonshotai/Kimi-K3.1-Pro
  (compressed tensors MXFP4) and nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4 (ModelOpt NVFP4), read
  with HTTP range requests at pinned revisions; skipped when absent, every slice's sha256 checked when
  present. The sha256 of each producer's dequantization (transformers 5.25.0 for gpt-oss and Ergo MXFP8,
  compressed-tensors 0.20.1 for Kimi, ModelOpt 0.48.0 for Nemotron) is pinned here, so the bitwise check
  replays without those packages. Ergo is also checked against its own BF16 release: every MXFP4 and
  MXFP8 code is the round to nearest even of the BF16 weight over the block's scale, and every scale
  follows the `ceil` rule (truestar.quant.mx), on all 65536 blocks.

ModelOpt's reference dequantization (NVFP4QTensor.dequantize) differs from the exact value in two
documented ways, both reproduced here: it rounds the block scale times the tensor scale to float32 before
multiplying the element, and it decodes the E2M1 code 8 (negative zero) as +0. Truestar keeps the exact
product and -0 (the code's value in the E2M1 table).

The CUDA tests run every layer on Truestar's FP4 kernel (QuantLinear) or MX kernel (MXLinear) with the
float64 first call check on, and a planted kernel bug must raise TS460. CPU tests first (OVH), CUDA after.
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors import safe_open                                   # noqa: E402
from safetensors.torch import load_file                             # noqa: E402

from truestar.quant import ckpt                                     # noqa: E402
from truestar.quant import mx                                       # noqa: E402
from truestar.quant import formats as F                             # noqa: E402
from gpucaps import fp8_or_refused, has_fp8, has_nvfp4, nvfp4_or_refused   # noqa: E402

F64 = torch.float64
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="FP4 and MX kernels need CUDA")
FIX = os.path.join(os.path.dirname(__file__), "data", "quant_fixtures")
REAL = os.environ.get("TRUESTAR_LOWBIT_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "truestar",
                                                               "lowbit_slices")

# ----------------------------------------------------------------------------- independent decoders
# Written here from the OCP MX v1.0 and NVFP4 definitions, not from truestar.quant.

E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1(code: torch.Tensor) -> torch.Tensor:
    mag = torch.tensor(E2M1_MAG, dtype=F64)[(code & 7).long()]
    return torch.where((code & 8) != 0, -mag, mag)


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    """[N, K/2] bytes -> [N, K] codes, input 2i in the low nibble."""
    b = packed.to(torch.int64)
    return torch.stack([b & 15, b >> 4], dim=-1).reshape(b.shape[0], -1)


def ue8m0(code: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(torch.ones(code.shape, dtype=F64), code.to(torch.int64) - 127)


def e4m3(code: torch.Tensor) -> torch.Tensor:
    """float8_e4m3fn bytes -> float64 (no NaN in the inputs used here)."""
    c = code.to(torch.int64)
    e, m = (c >> 3) & 15, c & 7
    v = torch.where(e == 0, m.to(F64) * 2.0 ** -9, torch.ldexp(1 + m.to(F64) / 8, e - 7))
    return torch.where((c & 128) != 0, -v, v)


def ref_mxfp4(packed, scales):
    return e2m1(unpack_fp4(packed)) * ue8m0(scales).repeat_interleave(32, dim=1)


def ref_mxfp8(weight, scales):
    return e4m3(weight.view(torch.uint8)) * ue8m0(scales).repeat_interleave(32, dim=1)


def ref_nvfp4(packed, block, tensor):
    return e2m1(unpack_fp4(packed)) * (e4m3(block.view(torch.uint8)) * float(tensor)).repeat_interleave(16, dim=1)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(bits(t).cpu().numpy().tobytes()).hexdigest()


def fixture(name):
    t = load_file(os.path.join(FIX, f"bs_{name}.safetensors"))
    return {k[len("layer."):]: v for k, v in t.items() if k.startswith("layer.")}, \
        {k: v for k, v in t.items() if k.startswith("ref.")}


def _one(imp):
    (w,) = list(imp.weights.values()) + list(imp.mx.values())
    return w


# ----------------------------------------------------------------------------- producer fixtures (CPU)


def test_compressed_tensors_mxfp4_bitwise():
    sd, ref = fixture("ct_mxfp4")
    w = _one(ckpt.import_linears({f"layer.{k}": v for k, v in sd.items()},
                                 {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}))
    assert w.fmt.spec == "mxfp4" and w.meta["source"] == "compressed-tensors:mxfp4"
    assert torch.equal(w.data, sd["weight_packed"]) and torch.equal(w.scale, sd["weight_scale"])  # bytes kept
    d = w.dequantize()
    assert torch.equal(bits(d), bits(ref_mxfp4(sd["weight_packed"], sd["weight_scale"])))
    r = ref["ref.dequant"]
    assert torch.equal(d.to(r.dtype).to(F64), d)                    # exact in the producer's dtype
    assert torch.equal(bits(d.to(r.dtype)), bits(r))                # and its bits, signed zeros included


def test_compressed_tensors_mxfp8_bitwise():
    sd, ref = fixture("ct_mxfp8")
    imp = ckpt.import_linears({f"layer.{k}": v for k, v in sd.items()}, {"quant_method": "compressed-tensors"})
    assert not imp.weights and list(imp.mx) == ["layer"]             # not read as per channel FP8
    w = imp.mx["layer"]
    assert w.fmt == "mxfp8_e4m3" and torch.equal(w.codes, sd["weight"].view(torch.uint8))
    d = w.dequantize()
    assert torch.equal(bits(d), bits(ref_mxfp8(sd["weight"], sd["weight_scale"])))
    r = ref["ref.dequant"]
    assert torch.equal(d.to(r.dtype).to(F64), d) and torch.equal(bits(d.to(r.dtype)), bits(r))


def test_compressed_tensors_nvfp4_refused_not_approximated():
    """compressed tensors NVFP4 divides by a float32 global scale g; 1/g is not a float32 here, so the
    value has no exact NVFP4 tensor scale: TS464, never a rounded scale."""
    sd, _ = fixture("ct_nvfp4")
    with pytest.raises(ckpt.QuantImportError, match="TS464.*no exact float32"):
        ckpt.import_linears({f"layer.{k}": v for k, v in sd.items()}, {"quant_method": "compressed-tensors"})
    sd2 = dict(sd, weight_global_scale=torch.tensor([64.0]))         # a power of two: exact
    w = ckpt.from_compressed_nvfp4(sd2["weight_packed"], sd2["weight_scale"], sd2["weight_global_scale"])
    assert float(w.tensor_scale) == 1 / 64
    assert torch.equal(w.dequantize(), ref_nvfp4(sd["weight_packed"], sd["weight_scale"], 1 / 64))


def modelopt_rounding(d_codes, block, tensor):
    """ModelOpt's own arithmetic: float32(E2M1 * float32(block * tensor)), code 8 read as +0."""
    s = (block.to(torch.float32) * tensor.to(torch.float32)).repeat_interleave(16, dim=1)
    v = e2m1(d_codes).to(torch.float32) + 0.0                         # -0 + 0 = +0
    return v * s


def test_modelopt_nvfp4_bitwise():
    sd, ref = fixture("modelopt_nvfp4")
    imp = ckpt.import_linears({f"layer.{k}": v for k, v in sd.items()}, {})
    w = _one(imp)
    assert w.fmt.spec == "nvfp4" and w.meta["source"] == "modelopt:nvfp4"
    assert torch.equal(w.data, sd["weight"]) and torch.equal(bits(w.scale), bits(sd["weight_scale"]))
    assert torch.equal(bits(w.tensor_scale.reshape(())), bits(sd["weight_scale_2"]))
    d = w.dequantize()
    assert torch.equal(bits(d), bits(ref_nvfp4(sd["weight"], sd["weight_scale"], sd["weight_scale_2"])))
    # ModelOpt's float32 output is exactly its documented rounding of Truestar's codes and scales
    emu = modelopt_rounding(w.codes(), w.scale, w.tensor_scale)
    assert torch.equal(bits(emu), bits(ref["ref.dequant_f32"]))
    # and is within its two float32 roundings of the exact value: |ref - d| <= (2 u + u^2) |d|, u = 2^-24
    u = 2.0 ** -24
    err = (ref["ref.dequant_f32"].to(F64) - d).abs()
    assert bool((err <= (2 * u + u * u) * d.abs()).all())
    assert int((err > 0).sum()) > 0                                   # the rounding is real here (3612 values)


def test_planted_reader_bugs_are_caught():
    """The bitwise comparison has teeth: each classic reader bug changes values against the producer."""
    sd, ref = fixture("ct_mxfp4")
    p, s = sd["weight_packed"], sd["weight_scale"]
    good = ref["ref.dequant"].to(F64)
    swapped = ((p & 15) << 4) | (p >> 4)
    bugs = {"nibbles swapped": ref_mxfp4(swapped, s),
            "scale of the next block": ref_mxfp4(p, torch.roll(s, -1, dims=1)),
            "bias 128 not 127": ref_mxfp4(p, s.to(torch.int64) - 1),
            "MX scale as E4M3": e2m1(unpack_fp4(p)) * e4m3(s).repeat_interleave(32, dim=1)}
    for name, v in bugs.items():
        assert int((v != good).sum()) > 100, name


def test_kimi_layout_was_refused_with_ts464_now_supported():
    """Fail before: a compressed tensors MXFP4 linear (uint8 weight_packed, uint8 E8M0 weight_scale, Kimi
    K3.1) was refused with TS464 by the int4 pack-quantized reader ("packed 4 bit tensors must be int32,
    got torch.uint8"). Now it is supported: MXFP4 with the file's bytes."""
    sd, ref = fixture("ct_mxfp4")
    w = _one(ckpt.import_linears({f"layer.{k}": v for k, v in sd.items()}, {"quant_method": "compressed-tensors"}))
    assert w.fmt.kind == "mxfp4"
    assert torch.equal(w.dequantize().to(ref["ref.dequant"].dtype), ref["ref.dequant"])


def test_refusals():
    sd, _ = fixture("ct_mxfp4")
    p, s = sd["weight_packed"], sd["weight_scale"]
    s_nan = s.clone()
    s_nan[0, 0] = 255
    with pytest.raises(ckpt.QuantImportError, match="TS464.*NaN code 255"):
        ckpt.from_mxfp4(p, s_nan)
    with pytest.raises(ckpt.QuantImportError, match="TS464.*one per 32 inputs"):
        ckpt.from_mxfp4(p, s[:, :-1])
    with pytest.raises(ckpt.QuantImportError, match="TS464.*zero point"):
        ckpt.import_linears({"l.weight_packed": p, "l.weight_scale": s, "l.weight_zero_point": s},
                            {"quant_method": "compressed-tensors"})
    with pytest.raises(ckpt.QuantImportError, match="TS464.*pass the checkpoint's quantization_config"):
        ckpt.import_linears({"e.up_blocks": p.reshape(128, 8, 16), "e.up_scales": s}, {})
    m8, _ = fixture("ct_mxfp8")
    with pytest.raises(ckpt.QuantImportError, match=r"TS464.*\[1, 32\]"):
        ckpt.import_linears({"e.up": m8["weight"], "e.up_scale": m8["weight_scale"]},
                            {"quant_method": "mxfp8", "weight_block_size": [1, 64]})
    bad8 = m8["weight"].view(torch.uint8).clone()
    bad8[0, 0] = 0x7F
    with pytest.raises(ckpt.QuantImportError, match="TS464.*NaN"):
        ckpt.from_mxfp8(bad8.view(torch.float8_e4m3fn), m8["weight_scale"])
    nv, _ = fixture("modelopt_nvfp4")
    neg = nv["weight_scale"].view(torch.uint8).clone()
    neg[0, 0] |= 0x80
    with pytest.raises(ckpt.QuantImportError, match="TS464.*sign bit"):
        ckpt.from_nvfp4(nv["weight"], neg.view(torch.float8_e4m3fn), nv["weight_scale_2"])
    with pytest.raises(ckpt.QuantImportError, match="TS464.*not finite"):
        ckpt.from_nvfp4(nv["weight"], nv["weight_scale"], torch.tensor(float("inf")))


def test_stacked_experts_and_dequantized_state_dict():
    """Ergo and gpt-oss stack experts [E, N, ...]: one weight per expert, named <p>.<e>; the dequantized
    state dict gives the stack back as [E, N, K]."""
    sd, ref = fixture("ct_mxfp4")
    p, s = sd["weight_packed"], sd["weight_scale"]
    P = torch.stack([p, torch.flip(p, dims=[0])])
    S = torch.stack([s, torch.flip(s, dims=[0])])
    for cfg, state in (({"quant_method": "mxfp4"}, {"m.experts.up": P, "m.experts.up_scale": S, "m.norm": torch.ones(3)}),
                       ({"quant_method": "mxfp4"}, {"m.experts.up_blocks": P.reshape(2, 128, 8, 16),
                                                    "m.experts.up_scales": S, "m.norm": torch.ones(3)})):
        imp = ckpt.import_linears(state, cfg)
        assert sorted(imp.weights) == ["m.experts.up.0", "m.experts.up.1"]
        assert imp.stacked == {"m.experts.up": ["m.experts.up.0", "m.experts.up.1"]}
        assert torch.equal(imp.weights["m.experts.up.1"].dequantize(), torch.flip(ref_mxfp4(p, s), dims=[0]))
        out, issues = ckpt.dequantize_state_dict(state, cfg, dtype=torch.bfloat16)
        assert sorted(out) == ["m.experts.up", "m.norm"] and out["m.experts.up"].shape == (2, 128, 256)
        assert torch.equal(out["m.experts.up"][0], ref["ref.dequant"]) and not issues


# ----------------------------------------------------------------------------- real slices (CPU)

SLICE_SHA = {
    "ergo_mxfp4": {"layers.1.feed_forward.up_proj": "3f279558c7dffcd5fe99d5e8bd7f3824f218323c761d263e1ef5b4f353d6acc6",
                   "layers.1.feed_forward.up_proj_scale": "e15ec8089112ac1a5371a50c6336f9ee78e61f31d1aab3ceaba2e847cd058113",
                   "layers.1.feed_forward.down_proj": "36d5976a518ed4994667e3609bd95a9914a3422b2440ecb7051c0cd03a6d9d3d",
                   "layers.1.feed_forward.down_proj_scale": "ad45cb258707fa18f9c5c4ff01d9315f64a2c25dc1a773b54b5adba5f6611bcc"},
    "ergo_mxfp8": {"layers.1.feed_forward.up_proj": "d01b86e367c70b093012bb3426bb5caef8a13ac4abafb34f6e6121018cb80901",
                   "layers.1.feed_forward.up_proj_scale": "44496e02775849214386a6cb700c03bcba8b4fa1f655f410b2ef6e623b04de6f"},
    "ergo_bf16": {"layers.1.feed_forward.up_proj": "4c35ae047197377240469408085832432d6f02cbed8f23ff7950899f01a4d45e"},
    "gpt_oss_mxfp4": {"model.layers.0.mlp.experts.down_proj_blocks": "3b3b7635a95ecf99bf9366f521a22f8b3baf10ff857bf08020e298c0d01c966a",
                      "model.layers.0.mlp.experts.down_proj_scales": "0a7519d33189fdc55f1225025588764eaac38cfc4ebe7132e31b0e54add87fb1"},
    "kimi_mxfp4": {"language_model.model.layers.11.block_sparse_moe.experts.0.w1.weight_packed": "68e2947547a9115764ac5fc0d4c9c0303e99b7eff99bc4043ffa6ab59e2bcd56",
                   "language_model.model.layers.11.block_sparse_moe.experts.0.w1.weight_scale": "852e9756e83a37b48e08c2e03b23ee00037d28e44cd7f84e15865c854ecaf99d"},
    "nemotron_nvfp4": {"backbone.layers.1.mixer.experts.0.up_proj.weight": "89b99ca45d942144029721bfedeeba98770d1280c89c1c95e49227779548e195",
                       "backbone.layers.1.mixer.experts.0.up_proj.weight_scale": "899774840e6d833727eab7dffb7551980be687030bea9395334fe326bf9ea705",
                       "backbone.layers.1.mixer.experts.0.up_proj.weight_scale_2": "09e3138dcba56bcb8f2a01565c9b65b3f868be381f503d95c464ed80b4b71a9b"},
}
# sha256 of each producer's own dequantization of the slice, as [N, K] (see the module docstring)
PRODUCER_SHA = {
    ("gpt_oss_mxfp4", torch.bfloat16): "3063eae1f5383604d4beed8ac5ba2e0713fdf138f8e304db0c9c355deea3266e",
    ("gpt_oss_mxfp4", torch.float32): "828cdc33459f0b8afd84fa9d9ea940367f40dd75fe0b155fd1ef6573e3701dd1",
    ("ergo_mxfp8", torch.bfloat16): "54a0e826a8ed227e1e6d7e6281ef85de5eed5436848d9e25e713353b9b19d6c0",
    ("ergo_mxfp8", torch.float32): "262fbedf9231fe625a102e14725a5c26768854cbd88268731bd939c84c717a0e",
    ("kimi_mxfp4", torch.bfloat16): "3b62774bc1f520dfddc7c9e4679df8d943db3dff26bf15b1b5a99687e8002876",
    ("nemotron_nvfp4", torch.bfloat16): "6cdf104efdbb1098de72edc0c3559a090c6dd2be4663ce88e9c3055c74ca67b0",
    ("nemotron_nvfp4", torch.float32): "1307943f6ce6155bf6f64a67b185f7fee0b583a09044e15d2bf1108074f48b3c",
}
CONFIGS = {"ergo_mxfp4": {"quant_method": "mxfp4"},
           "ergo_mxfp8": {"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32]},
           "gpt_oss_mxfp4": {"quant_method": "mxfp4"},
           "kimi_mxfp4": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"},
           "nemotron_nvfp4": {}}


def real(name):
    path = os.path.join(REAL, f"{name}.safetensors")
    if not os.path.exists(path):
        pytest.skip(f"{path} absent (python scripts/fetch_lowbit_ckpt_slices.py fetches about 9 MB)")
    t = load_file(path)
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    for k, want in SLICE_SHA[name].items():
        assert meta[f"{k}|sha256"] == want and sha(t[k]) == want, f"{name}: {k} is not the pinned slice"
    return t


def real_weights(name):
    imp = ckpt.import_linears(real(name), CONFIGS[name])
    return imp, {**imp.weights, **imp.mx}


@pytest.mark.parametrize("name,dtype", sorted(PRODUCER_SHA, key=str))
def test_real_slice_equals_producer_dequant_bitwise(name, dtype):
    imp, ws = real_weights(name)
    (w,) = [v for k, v in ws.items() if not k.startswith("layers.1.feed_forward.down_proj")]
    d = w.dequantize()
    if name != "nemotron_nvfp4":
        assert torch.equal(d.to(dtype).to(F64), d)                    # every value exact in dtype
    else:                                                             # exact in float32 (ModelOpt's step)
        assert torch.equal(d.to(torch.float32).to(F64), d)
    out = d + 0.0 if name == "nemotron_nvfp4" else d                  # ModelOpt reads code 8 as +0
    assert sha(out.to(dtype)) == PRODUCER_SHA[(name, dtype)]


@pytest.mark.parametrize("name", ["ergo_mxfp4", "ergo_mxfp8", "gpt_oss_mxfp4", "kimi_mxfp4", "nemotron_nvfp4"])
def test_real_slice_independent_decode(name):
    t = real(name)
    _, ws = real_weights(name)
    for p, w in ws.items():
        if name == "nemotron_nvfp4":
            want = ref_nvfp4(t[f"{p}.weight"], t[f"{p}.weight_scale"], t[f"{p}.weight_scale_2"])
        elif name == "kimi_mxfp4":
            want = ref_mxfp4(t[f"{p}.weight_packed"], t[f"{p}.weight_scale"])
        elif name == "gpt_oss_mxfp4":
            want = ref_mxfp4(t[f"{p}_blocks"].reshape(t[f"{p}_blocks"].shape[0], -1), t[f"{p}_scales"])
        elif name == "ergo_mxfp8":
            want = ref_mxfp8(t[p], t[f"{p}_scale"])
        else:
            want = ref_mxfp4(t[p], t[f"{p}_scale"])
        assert torch.equal(bits(w.dequantize()), bits(want)), p


@pytest.mark.parametrize("name,fmt", [("ergo_mxfp4", "mxfp4"), ("ergo_mxfp8", "mxfp8_e4m3")])
def test_ergo_codes_are_the_producers_rounding_of_its_bf16_release(name, fmt):
    """Every code of the published Ergo MXFP4 / MXFP8 expert is round to nearest even of the BF16
    release's weight over its block scale, and every scale follows the `ceil` rule (none other)."""
    src = real("ergo_bf16")["layers.1.feed_forward.up_proj"].T.to(F64)     # stored [in, out]
    _, ws = real_weights(name)
    w = ws["layers.1.feed_forward.up_proj"]
    codes, sc = (w.codes(), w.scale) if fmt == "mxfp4" else (w.codes, w.scale_codes)
    assert mx.matching_rules(src, sc, fmt) == ("ceil",)
    assert mx.check_quantizer(src, codes, sc, fmt, "ceil") == []
    # a nibble swap would not pass the same check
    if fmt == "mxfp4":
        swapped = F.QuantWeight(w.fmt, w.shape, ((w.data & 15) << 4) | (w.data >> 4), w.scale)
        assert [i.code for i in mx.check_quantizer(src, swapped.codes(), sc, fmt, "ceil")] == ["TS1009"]


def test_nemotron_static_input_scale_reported():
    imp, _ = real_weights("nemotron_nvfp4")
    assert [i.code for i in imp.issues] == ["TS466"]
    assert "backbone.layers.1.mixer.experts.0.up_proj.input_scale" in imp.consumed


# ----------------------------------------------------------------------------- kernels (CUDA)


def _x(M, K, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(M, K, generator=g).to(torch.bfloat16).cuda()


def _fp4_layer(w, name):
    from truestar.quant.model import from_quant_weight
    return from_quant_weight(w.to("cuda"), None, name, verify=True)


def _fp4_weights():
    out = []
    for fx in ("ct_mxfp4", "modelopt_nvfp4"):
        sd, _ = fixture(fx)
        out.append((fx, _one(ckpt.import_linears({f"l.{k}": v for k, v in sd.items()},
                                                 {"quant_method": "compressed-tensors"}))))
    for name in ("ergo_mxfp4", "kimi_mxfp4", "nemotron_nvfp4"):
        path = os.path.join(REAL, f"{name}.safetensors")
        if os.path.exists(path):
            _, ws = real_weights(name)
            out += [(f"{name}:{k}", w) for k, w in ws.items() if w.shape[1] % 128 == 0]
    return out


@cuda
def test_fp4_layers_pass_float64_first_call_check():
    """Each imported MXFP4 / NVFP4 weight on the FP4 kernel (W4A4, tl.dot_scaled): the first call of each
    input shape is checked against the float64 product of the dequantized operands within the derived
    bound (verdict a); a second call of the same shape is not rechecked. Below sm_100 an NVFP4 layer is
    refused with TS1890 before anything compiles (tests/gpucaps.py), checked in place of its result,
    and every MXFP4 layer still runs."""
    from truestar.quant import verify as V
    seen, refused = [], []
    for name, w in _fp4_weights():
        lin = _fp4_layer(w, name)
        if w.fmt.kind == "nvfp4" and not has_nvfp4():
            assert nvfp4_or_refused(lambda: lin(_x(1, w.shape[1], 1))) is None
            refused.append(name)
            continue
        for M in (1, 33):
            y = lin(_x(M, w.shape[1], M))
            assert y.shape == (M, w.shape[0]) and bool(torch.isfinite(y).all())
        lin(_x(33, w.shape[1], 7))
        assert len(lin.checks) == 2 and all(c.ok for c in lin.checks), (name, [c.message() for c in lin.checks])
        assert max(c.ratio for c in lin.checks) <= 1
        seen.append(name)
        lin2 = _fp4_layer(w, name)
        lin2.inject = "block_scale_shift"
        with pytest.raises(V.QuantKernelMismatchError, match="got the scale of block") as err:
            lin2(_x(16, w.shape[1], 3))
        assert err.value.check.code == "TS460"
    assert "ct_mxfp4" in seen     # the MXFP4 fixture runs on every GPU the kernels support
    print("fp4 layers checked:", seen, "refused with TS1890 (NVFP4 below sm_100):", refused)


@cuda
def test_mxfp8_layers_pass_float64_first_call_check(monkeypatch):
    """Each imported MXFP8 (E4M3) weight on the MX kernel with the float64 first call check; a planted
    kernel bug raises TS460. Below sm_89 every call is refused with TS1890 before Triton compiles
    (no float8 E4M3 type there), checked in place of the result (tests/gpucaps.py)."""
    from truestar.quant import mx_kernels as MK
    ws = []
    sd, _ = fixture("ct_mxfp8")
    ws.append(("ct_mxfp8", ckpt.import_linears({f"l.{k}": v for k, v in sd.items()}, {}).mx["l"]))
    if os.path.exists(os.path.join(REAL, "ergo_mxfp8.safetensors")):
        _, rw = real_weights("ergo_mxfp8")
        ws += list(rw.items())
    for name, w in ws:
        lin = MK.MXLinear(mx.MXTensor(w.fmt, w.codes.cuda(), w.scale_codes.cuda(), w.rule), name=name)
        for M in (1, 40):
            y = fp8_or_refused(lambda: lin(_x(M, w.codes.shape[1], M)))
            assert y is None or (y.shape == (M, w.codes.shape[0]) and y.dtype == torch.bfloat16)
        if has_fp8():
            assert len(lin.checks) == 2 and all(r <= 1 for _, r in lin.checks), (name, lin.checks)
    # a planted kernel bug (each row reads the next block's scale) must raise TS460 on the first call
    good = MK.matmul

    def shifted(a, b, **kw):
        return good(a, mx.MXTensor(b.fmt, b.codes, torch.roll(b.scale_codes, 1, dims=1), b.rule), **kw)

    monkeypatch.setattr(MK, "matmul", shifted)
    name, w = ws[0]
    lin = MK.MXLinear(mx.MXTensor(w.fmt, w.codes.cuda(), w.scale_codes.cuda(), w.rule), name=name)
    if has_fp8():
        with pytest.raises(MK.MXKernelMismatchError, match="TS460"):
            lin(_x(8, w.codes.shape[1], 1))
    else:
        fp8_or_refused(lambda: lin(_x(8, w.codes.shape[1], 1)))


@cuda
def test_load_into_replaces_linears_with_checked_kernels():
    from torch import nn
    from truestar.quant.model import QuantLinear
    from truestar.quant.mx_kernels import MXLinear
    a, _ = fixture("ct_mxfp4")
    c, _ = fixture("modelopt_nvfp4")
    model = nn.Sequential(nn.Linear(256, 128, bias=False), nn.Linear(128, 256, bias=False),
                          nn.Linear(256, 128, bias=False)).cuda().to(torch.bfloat16)
    state = {**{f"0.{k}": v for k, v in a.items()}, **{f"2.{k}": v for k, v in c.items()}}
    # the middle layer [256, 128] gets an MXFP8 weight in the compressed tensors layout
    w8 = mx.quantize(torch.randn(256, 128, generator=torch.Generator().manual_seed(5)), "mxfp8_e4m3")
    state["1.weight"] = w8.codes.to(torch.uint8).view(torch.float8_e4m3fn)
    state["1.weight_scale"] = w8.scale_codes.to(torch.uint8)
    issues = ckpt.load_into(model, state, {"quant_method": "compressed-tensors"})
    assert isinstance(model[0], QuantLinear) and isinstance(model[1], MXLinear) and isinstance(model[2], QuantLinear)
    assert [i.code for i in issues] == []
    if has_fp8() and has_nvfp4():
        y = model(_x(4, 256, 2))
        assert y.shape == (4, 128) and bool(torch.isfinite(y).all())
        assert model[0].checks[0].ok and model[2].checks[0].ok and model[1].checks[0][1] <= 1
        return
    # below sm_100 (NVFP4) or sm_89 (MXFP8 E4M3) the layers run one by one: each refused one is checked
    # for its TS1890 refusal and the next layer takes a fresh input, so every format the GPU has still runs
    h = model[0](_x(4, 256, 2))
    assert h.shape == (4, 128) and bool(torch.isfinite(h).all()) and model[0].checks[0].ok
    h = fp8_or_refused(lambda: model[1](h))
    if h is None:
        h = _x(4, 256, 3)
    else:
        assert h.shape == (4, 256) and model[1].checks[0][1] <= 1
    y = nvfp4_or_refused(lambda: model[2](h))
    if y is not None:
        assert y.shape == (4, 128) and bool(torch.isfinite(y).all()) and model[2].checks[0].ok


@cuda
def test_dtype_change_keeps_quantized_layers_on_cuda():
    """model.half() or .to(torch.bfloat16) on a CUDA model must keep every quantized weight on CUDA
    (their _apply took the target device from a CPU probe tensor and moved the weights to the CPU)."""
    from truestar.quant.model import from_quant_weight
    from truestar.quant.mx_kernels import MXLinear
    a, _ = fixture("ct_mxfp4")
    b, _ = fixture("ct_mxfp8")
    fp4 = from_quant_weight(ckpt.from_mxfp4(a["weight_packed"], a["weight_scale"]).to("cuda"), None, "fp4")
    w8 = ckpt.from_mxfp8(b["weight"], b["weight_scale"])
    mx8 = MXLinear(mx.MXTensor(w8.fmt, w8.codes.cuda(), w8.scale_codes.cuda(), w8.rule), name="mx8")
    for change in (lambda m: m.half(), lambda m: m.bfloat16(), lambda m: m.to(torch.bfloat16), lambda m: m.float()):
        for lin in (fp4, mx8):
            change(lin)
            ts = [lin.qw.data, lin.qw.scale] if lin is fp4 else [lin.w.codes, lin.w.scale_codes]
            assert all(t.is_cuda for t in ts), type(lin).__name__
            assert all(p.is_cuda for p in lin.parameters())
        y = fp8_or_refused(lambda: mx8(_x(4, 256, 1)))     # MXFP8 E4M3: TS1890 below sm_89
        assert (y is None or y.is_cuda) and fp4(_x(4, 256, 2)).is_cuda
    # a device move still moves them
    mx8.to("cpu")
    fp4.to("cpu")
    assert not mx8.w.codes.is_cuda and not fp4.qw.data.is_cuda
