"""Tiny checkpoints written by the producers' own code from a seeded random weight, plus each producer's
own dequantization of what it wrote (tests/test_quant_mx_ckpt.py). Output: one safetensors file per producer,
tests/data/quant_fixtures/bs_*.safetensors. Needs compressed-tensors and nvidia-modelopt (a separate venv;
the fixtures were written with compressed-tensors 0.20.1 and modelopt 0.48.0 on torch 2.11 CPU):

    python scripts/quant_fixtures_block_scaled.py [out_dir]
"""
import os, sys, torch
from safetensors.torch import save_file
import compressed_tensors, modelopt
from compressed_tensors.quantization import QuantizationScheme, QuantizationArgs
from compressed_tensors.quantization.quant_scheme import PRESET_SCHEMES
from compressed_tensors.quantization.utils.helpers import compute_dynamic_scales_and_zp, generate_gparam
from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor
from compressed_tensors.compressors.mxfp8.base import MXFP8QuantizationCompressor
from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "tests", "data", "quant_fixtures")
os.makedirs(OUT, exist_ok=True)
g = torch.Generator().manual_seed(20261203)
N, K = 128, 256
W = (torch.randn(N, K, generator=g) * torch.logspace(-3, 1, N)[:, None]).to(torch.bfloat16)
W[3, 40:72] = 0            # one all zero MX block and NVFP4 blocks
W[5, 0] = -0.0
meta = {"torch": torch.__version__, "compressed_tensors": compressed_tensors.__version__,
        "modelopt": modelopt.__version__, "seed": "20261203"}

def ct(preset, comp, name, with_global):
    wargs = QuantizationArgs(**PRESET_SCHEMES[preset]["weights"].model_dump()) if hasattr(PRESET_SCHEMES[preset]["weights"], "model_dump") else QuantizationArgs(**PRESET_SCHEMES[preset]["weights"])
    scheme = QuantizationScheme(targets=["Linear"], weights=wargs)
    gs = None
    if with_global:
        gs = generate_gparam(W.float().amin(), W.float().amax())
    scale, zp = compute_dynamic_scales_and_zp(W, wargs, module=None, global_scale=gs)
    sd = {"weight": W.clone(), "weight_scale": scale, "weight_zero_point": zp}
    if gs is not None:
        sd["weight_global_scale"] = gs
    c = comp.compress(sd, scheme)
    c = {k: v for k, v in c.items() if k in comp.compression_param_names(scheme) or k == "weight"}
    d = comp.decompress(dict(c), scheme)["weight"]
    tensors = {f"layer.{k}": v.contiguous() for k, v in c.items()}
    tensors["ref.dequant"] = d.contiguous()
    tensors["ref.source"] = W.clone()
    save_file(tensors, os.path.join(OUT, "bs_" + name), metadata={**meta, "producer": f"compressed-tensors {preset}",
                                                           "args": wargs.model_dump_json()})
    print(name, {k: (str(v.dtype), list(v.shape)) for k, v in tensors.items()})

ct("MXFP4", MXFP4PackedCompressor, "ct_mxfp4.safetensors", False)
ct("MXFP8", MXFP8QuantizationCompressor, "ct_mxfp8.safetensors", False)
ct("NVFP4", NVFP4PackedCompressor, "ct_nvfp4.safetensors", True)

qt, bs, s2 = NVFP4QTensor.quantize(W, 16)
tensors = {"layer.weight": qt._quantized_data.contiguous(), "layer.weight_scale": bs.contiguous(),
           "layer.weight_scale_2": s2.reshape(()).to(torch.float32).contiguous()}
for dt, nm in ((torch.float32, "ref.dequant_f32"), (torch.bfloat16, "ref.dequant_bf16")):
    tensors[nm] = qt.dequantize(dtype=dt, scale=bs, double_scale=s2, block_sizes={-1: 16}).contiguous()
tensors["ref.source"] = W.clone()
save_file(tensors, os.path.join(OUT, "bs_modelopt_nvfp4.safetensors"), metadata={**meta, "producer": "modelopt NVFP4QTensor.quantize(W, 16)"})
print("modelopt", {k: (str(v.dtype), list(v.shape)) for k, v in tensors.items()})
