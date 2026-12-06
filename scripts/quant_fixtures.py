"""Writes tests/data/quant_fixtures/*.safetensors with the producers themselves (run once, CPU, outside the
test suite): bitsandbytes (int8_vectorwise_quant / int8_vectorwise_dequant), hqq (HQQLinear, its unpack
and dequantize) and Marlin's own Layer.pack (its marlin/__init__.py with the CUDA module stubbed out, put
under ref_marlin/). Used 12-01 with bitsandbytes 0.50.2 and hqq 0.2.8.post1 on OVH:

    PYTHONPATH=<dir with bitsandbytes, hqq> python scripts/quant_fixtures.py tests/data/quant_fixtures
"""
import os, sys, json
import torch
from safetensors.torch import save_file

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(20261201)

# ---------------------------------------------------------------- bitsandbytes LLM.int8
import bitsandbytes as bnb
from bitsandbytes import functional as BF
t = {}
for i, (N, K) in enumerate(((16, 64), (24, 96), (7, 129))):
    w = (torch.randn(N, K) * 0.05).half()
    CB, SCB, _ = BF.int8_vectorwise_quant(w)
    t[f"c{i}.weight"] = CB.contiguous()
    t[f"c{i}.SCB"] = SCB.contiguous()
    t[f"c{i}.producer_dequant"] = BF.int8_vectorwise_dequant(CB, SCB).contiguous()
save_file(t, os.path.join(out_dir, "bnb_int8.safetensors"),
          metadata={"producer": f"bitsandbytes {bnb.__version__}", "how": "int8_vectorwise_quant / int8_vectorwise_dequant"})

# ---------------------------------------------------------------- HQQ
import hqq
from hqq.core.quantize import HQQLinear, BaseQuantizeConfig, Quantizer
t = {}
cases = []
for nbits in (1, 2, 3, 4, 8):
    for axis in (1, 0):
        for (N, K, G) in ((32, 128, 64), (24, 96, 64)):
            if nbits == 1 and axis == 1 and (N * K // G) % 8:
                continue
            lin = torch.nn.Linear(K, N, bias=False).half()
            h = HQQLinear(lin, BaseQuantizeConfig(nbits=nbits, group_size=G, axis=axis), compute_dtype=torch.float16,
                          device="cpu", del_orig=False)
            sd = h.state_dict()
            name = f"b{nbits}a{axis}n{N}k{K}"
            for k, v in sd.items():
                if torch.is_tensor(v):
                    t[f"{name}.{k}"] = v.clone().contiguous()
            rows = N * K // G if axis == 1 else G
            t[f"{name}.producer_codes"] = Quantizer.unpack[h.meta["packing"]](sd["W_q"], dtype=torch.uint8)[:rows].contiguous()
            t[f"{name}.producer_dequant"] = h.dequantize().reshape(N, K).contiguous()
            cases.append(name)
save_file(t, os.path.join(out_dir, "hqq.safetensors"),
          metadata={"producer": f"hqq {hqq.__version__}", "cases": json.dumps(cases)})

# ---------------------------------------------------------------- Marlin (its own Layer.pack)
sys.path.insert(0, "ref_marlin/stub")
sys.path.insert(0, "ref_marlin")
import marlin
t = {}
for i, (K, N, G) in enumerate(((256, 256, 128), (128, 256, 128), (256, 256, -1))):
    lay = marlin.Layer(K, N, groupsize=G)
    GG = K if G == -1 else G
    q = torch.randint(-8, 8, (N, K))
    s = (torch.rand(N, K // GG) * 0.01 + 1e-3).half()
    wq = (q.float().view(N, K // GG, GG) * s.float()[:, :, None]).view(N, K).half()
    lin = torch.nn.Linear(K, N, bias=False).half()
    lin.weight.data = wq
    lay.pack(lin, s)
    t[f"c{i}.B"], t[f"c{i}.s"] = lay.B.contiguous(), lay.s.contiguous()
    t[f"c{i}.codes"], t[f"c{i}.scales"] = q.to(torch.int8).contiguous(), s.contiguous()
    t[f"c{i}.group"] = torch.tensor(G)
save_file(t, os.path.join(out_dir, "marlin.safetensors"),
          metadata={"producer": "IST-DASLab marlin Layer.pack (CUDA module stubbed, packing is CPU torch)"})
print("ok", sorted(os.listdir(out_dir)), [os.path.getsize(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir))])
