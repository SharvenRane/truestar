"""Writes tests/data/quant_fixtures/gptq_autogptq.safetensors: GPTQ tensors exactly as AutoGPTQ 0.7.0.dev0
exported them in TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ (Apache 2.0), read with HTTP range requests (no
full download, nothing repacked): layer 0 q_proj of the 4 bit branch `main` (float16 scales, the all zero
float16 bias AutoGPTQ writes for every linear) and of `gptq-8bit-128g-actorder_True` (bfloat16 scales, 4 of
them in the kept columns not exact in float16, the only such layer of that branch, and an all zero bfloat16
bias). Both are act order (g_idx), so every input row is kept; only the output columns are cut to the first
64 (whole qzeros words: 8 zero points per word at 4 bit, 4 at 8 bit). Run once, CPU, no GPU:

    python scripts/quant_fixtures_gptq_real.py tests/data/quant_fixtures
"""
import json
import os
import struct
import sys
import urllib.request

import torch
from safetensors.torch import save_file

REPO = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ"
REVS = {"g4": "9d4580af0f21bccafd762dcc50d0c7bac6273584",          # main (4 bit, g128, act order)
        "g8": "167401fd1b4c9c55814deea5dd20a5c7f708d37e"}          # gptq-8bit-128g-actorder_True
LINEAR = "model.layers.0.self_attn.q_proj"
N_KEEP = 64
DT = {"I32": torch.int32, "F16": torch.float16, "BF16": torch.bfloat16}


def _get(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "fixture-script"})
    data = urllib.request.urlopen(req, timeout=120).read()
    assert len(data) == b - a, (url, a, b, len(data))
    return data


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out, meta = {}, {"repo": REPO, "linear": LINEAR, "n_keep": str(N_KEEP)}
    for tag, rev in REVS.items():
        url = f"https://huggingface.co/{REPO}/resolve/{rev}/model.safetensors"
        n = struct.unpack("<Q", _get(url, 0, 8))[0]
        head = json.loads(_get(url, 8, 8 + n))
        cfg = json.loads(urllib.request.urlopen(urllib.request.Request(
            f"https://huggingface.co/{REPO}/resolve/{rev}/config.json", headers={"User-Agent": "fixture-script"})).read())
        qc = cfg["quantization_config"]
        bits = int(qc["bits"])
        for field in ("qweight", "qzeros", "scales", "g_idx", "bias"):
            h = head[f"{LINEAR}.{field}"]
            a, b = h["data_offsets"]
            raw = bytearray(_get(url, 8 + n + a, 8 + n + b))
            t = torch.frombuffer(raw, dtype=DT[h["dtype"]]).reshape(h["shape"]).clone()
            meta[f"{tag}.{field}.shape"] = json.dumps(h["shape"])
            if field in ("qweight", "scales"):
                t = t[:, :N_KEEP]
            elif field == "qzeros":
                t = t[:, : N_KEEP * bits // 32]
            elif field == "bias":
                t = t[:N_KEEP]
            out[f"{tag}.{field}"] = t.contiguous()
        meta[f"{tag}.revision"] = rev
        meta[f"{tag}.quantization_config"] = json.dumps(qc)
        meta[f"{tag}.producer"] = head.get("__metadata__", {}).get("auto_gptq_version", "")
    save_file(out, os.path.join(out_dir, "gptq_autogptq.safetensors"), metadata=meta)
    for k, v in out.items():
        print(k, v.dtype, tuple(v.shape))


if __name__ == "__main__":
    main(sys.argv[1])
