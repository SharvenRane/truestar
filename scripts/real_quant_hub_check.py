"""Import real public quantized checkpoints from the Hugging Face Hub and check them against float64.

Run on a box with network access (the tests never download). For each checkpoint below, pinned to a
revision:

1. tensors: every quantized linear is read by ``truestar.quant.ckpt.import_linears`` and dequantized in
   float64, and compared value for value (and bit for bit, signed zeros included) with an independent
   float64 decoder written in this file from the layout definitions (GPTQ and AWQ bit packing, OCP MX
   v1.0 E2M1, E4M3 and UE8M0, NVFP4 two level scales). Not one value may differ.
2. model: ``truestar.models.from_pretrained`` loads the folder (native quantized layers for GPTQ and AWQ,
   ``dequantize=True`` for MXFP4, MXFP8 and NVFP4) in float64 on the reference interpreter, and its
   logits on a fixed prompt are compared with a transformers model in float64 whose weights are the
   independent decoder's (a separate implementation of the network; transformers computes the attention
   softmax and the RoPE frequencies in float32 even in a float64 model, so agreement is about 1e-7 relative,
   checked below 1e-5; a layout error gives about 1;
   same argmax at every position).
3. producer (where the producer's library is installed): transformers loads the quantized folder through
   its own quantizer (compressed tensors with ``run_compressed=False``, which decompresses the weights
   itself) and its logits are compared with Truestar's (the producer computes in bfloat16 or float32, so
   this is a closeness check of the layout reading, not a bitwise one).
4. gpu (CUDA present): the same folder through ``CompiledExecutor`` (float16 for native quantized
   layers, float32 for dequantized ones) with Truestar's float64 checks on; the run passes or raises.

    python scripts/real_quant_hub_check.py [--only NAME ...] [--out results.json] [--cache DIR]

Writes one JSON record per checkpoint (counts, maxima, verdicts, the sha256 of each safetensors file).
Third party weights are not committed; the results are.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from typing import Dict, List

import torch

F64 = torch.float64

# name: (repo, revision, how Truestar loads it, the producer check)
CHECKPOINTS = {
    "qwen25_05b_gptq_int4": ("Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4", None, "native", None),
    "qwen25_05b_gptq_int8": ("Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8", None, "native", None),
    "qwen25_05b_awq": ("Qwen/Qwen2.5-0.5B-Instruct-AWQ", "db09cd27ead7fee40cdee309693cf83601b9c899", "native", None),
    "tinyllama_nvfp4_ct": ("nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4", "5373fad266333bfae5dade139c09675f6461eca6",
                           "dequant", "compressed-tensors"),
    "tinyllama_nvfp4a16_ct": ("nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4A16", "7045c59fbaa91f1e239cdfece5970be07de50fc5",
                              "dequant", "compressed-tensors"),
    "tinyllama_mxfp4_ct": ("nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP4", "4399e1c0764beafc23e7a5465391132c1a56dc30",
                           "dequant", "compressed-tensors"),
    "tinyllama_mxfp8_ct": ("nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP8", "ec2764e29717750334bfd20dfeb5096e7045dc5d",
                           "dequant", "compressed-tensors"),
    "qwen3_06b_mxfp8_ct": ("nm-testing/Qwen3-0.6B-MXFP8", "e2ec20ee9b06941150cb515879ec1ea5cc155e5b",
                           "dequant", "compressed-tensors"),
    "qwen3_06b_nvfp4_modelopt": ("NVFP4/Qwen3-0.6B-FP4", "c035dfb93aaac621bc73a473d10d773526a031e8", "dequant", None),
    "qwen3_06b_mxfp8_modelopt": ("mgoin/Qwen3-0.6B-MXFP8", "ab26a96357ddd5ba9c97d85f933c78eff296cddc", "dequant", None),
}
PROMPT = [[791, 6383, 315, 9625, 374, 12366, 13, 578, 1888, 1060, 304, 279, 1917, 11, 323, 433]]

# ----------------------------------------------------------------------------- independent decoders
# Written here from the format definitions; nothing below calls truestar.quant.

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=F64)
AWQ_FIELD_TO_COL = (0, 2, 4, 6, 1, 3, 5, 7)


def fp4_values(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] -> float64 [N, K]; input 2i in the low nibble; bit 3 of a code is the sign."""
    b = packed.to(torch.int64)
    c = torch.stack([b & 15, b >> 4], dim=-1).reshape(b.shape[0], -1)
    mag = E2M1[c & 7]
    return torch.where((c & 8) != 0, -mag, mag)


def two_pow(code: torch.Tensor) -> torch.Tensor:
    """UE8M0 bytes -> 2^(code - 127) in float64."""
    return torch.ldexp(torch.ones(code.shape, dtype=F64), code.to(torch.int64) - 127)


def f8(t: torch.Tensor) -> torch.Tensor:
    return t.to(F64)                    # torch's own float8 conversion


def words_to_fields(w: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """int32 words -> unsigned fields, field j of a word at bits [bits j, bits j + bits), expanded
    along `dim` (bits 2, 4 or 8, so no field crosses a word)."""
    u = w.to(torch.int64) & 0xFFFFFFFF
    per = 32 // bits
    f = torch.stack([(u >> (bits * j)) & ((1 << bits) - 1) for j in range(per)], dim=dim + 1)
    shape = list(u.shape)
    shape[dim] *= per
    return f.reshape(shape)


def gptq_ref(qweight, qzeros, scales, g_idx, bits, group, v1=True) -> torch.Tensor:
    q = words_to_fields(qweight, bits, 0)                    # [K, N]
    K, N = q.shape
    z = words_to_fields(qzeros, bits, 1)[:, :N]              # [K/G, N]
    if v1:
        z = (z + 1) & ((1 << bits) - 1)
    gi = (g_idx.to(torch.int64) if g_idx is not None else torch.arange(K) // group)
    w = (q - z[gi]).to(F64) * scales.to(F64)[gi]
    return w.T.contiguous()                                   # [N, K]


def awq_ref(qweight, qzeros, scales, group) -> torch.Tensor:
    def cols(t):
        u = t.to(torch.int64) & 0xFFFFFFFF
        out = torch.empty(u.shape[0], u.shape[1] * 8, dtype=torch.int64)
        for i, c in enumerate(AWQ_FIELD_TO_COL):
            out[:, c::8] = (u >> (4 * i)) & 15
        return out
    q, z = cols(qweight), cols(qzeros)
    K = q.shape[0]
    gi = torch.arange(K) // group
    return ((q - z[gi]).to(F64) * scales.to(F64)[gi]).T.contiguous()


def independent(sd: Dict[str, torch.Tensor], qc: Dict) -> Dict[str, torch.Tensor]:
    """{linear name: float64 [N, K]} for every quantized linear of a state dict."""
    out = {}
    method = str(qc.get("quant_method", "")).lower()
    for k in sd:
        if method == "gptq" and k.endswith(".qweight"):
            p = k[:-8]
            out[p] = gptq_ref(sd[k], sd[p + ".qzeros"], sd[p + ".scales"], sd.get(p + ".g_idx"),
                              int(qc["bits"]), int(qc["group_size"]),
                              str(qc.get("checkpoint_format", "gptq")) == "gptq")
        elif method == "awq" and k.endswith(".qweight"):
            p = k[:-8]
            out[p] = awq_ref(sd[k], sd[p + ".qzeros"], sd[p + ".scales"], int(qc["group_size"]))
        elif k.endswith(".weight_packed"):
            p = k[:-14]
            s = sd[p + ".weight_scale"]
            if s.dtype == torch.uint8:                                           # MXFP4
                out[p] = fp4_values(sd[k]) * two_pow(s).repeat_interleave(32, dim=1)
            else:                                                                # NVFP4, divided
                g = sd[p + ".weight_global_scale"].to(F64).reshape(())
                out[p] = fp4_values(sd[k]) * f8(s).repeat_interleave(16, dim=1) / g
        elif k.endswith(".weight_scale_2"):                                      # ModelOpt NVFP4
            p = k[:-15]
            t = sd[k].to(F64).reshape(())
            out[p] = fp4_values(sd[p + ".weight"]) * (f8(sd[p + ".weight_scale"]) * t).repeat_interleave(16, dim=1)
        elif k.endswith(".weight") and sd[k].dtype == torch.float8_e4m3fn:
            p = k[:-7]
            s = sd.get(p + ".weight_scale")
            if s is not None and s.dtype == torch.uint8:                         # MXFP8
                out[p] = f8(sd[k]) * two_pow(s).repeat_interleave(32, dim=1)
    return out


# ----------------------------------------------------------------------------- the checks


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(repo: str, rev, cache: str) -> (str, str):
    from huggingface_hub import HfApi, snapshot_download
    if rev is None:
        rev = HfApi().model_info(repo).sha
    path = snapshot_download(repo, revision=rev, cache_dir=cache,
                             allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    return path, rev


def read_state(folder: str) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file
    sd = {}
    for n in sorted(os.listdir(folder)):
        if n.endswith(".safetensors"):
            sd.update(load_file(os.path.join(folder, n)))
    return sd


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64))


def check_tensors(sd, qc) -> Dict:
    from truestar.quant import ckpt
    imp = ckpt.import_linears(sd, qc, divided=True)
    ours = {}
    for p, w in list(imp.weights.items()) + list(imp.mx.items()) + list(imp.divided.items()):
        ours[p] = w.dequantize().to(F64)
    ref = independent(sd, qc)
    rec = {"linears": len(ours), "values": int(sum(v.numel() for v in ours.values())),
           "missing_in_truestar": sorted(set(ref) - set(ours))[:5],
           "missing_in_reference": sorted(set(ours) - set(ref))[:5],
           "value_mismatch": 0, "bit_mismatch": 0, "divided": len(imp.divided),
           "formats": sorted({str(getattr(getattr(w, "fmt", None), "spec", None) or getattr(w, "fmt", "divided"))
                              for w in list(imp.weights.values()) + list(imp.mx.values())}
                             | ({"nvfp4/divided"} if imp.divided else set())),
           "issues": sorted({i.code for i in imp.issues})}
    for p in sorted(set(ours) & set(ref)):
        a, b = ours[p], ref[p]
        if a.shape != b.shape:
            rec["value_mismatch"] += a.numel()
            continue
        rec["value_mismatch"] += int((a != b).sum())
        if not bits_equal(a, b):
            rec["bit_mismatch"] += int((a.view(torch.int64) != b.view(torch.int64)).sum())
    rec["pass"] = (not rec["missing_in_truestar"] and not rec["missing_in_reference"]
                   and rec["value_mismatch"] == 0 and rec["linears"] > 0)
    return rec, ref


def hf_reference_logits(folder, sd, ref, ids, device):
    """transformers in float64, weights = the independent decoder's, every other tensor from the file."""
    import transformers
    cfgd = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
    cfgd.pop("quantization_config", None)
    cfg = transformers.AutoConfig.for_model(**cfgd)
    cfg._attn_implementation = "eager"
    model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype=F64)
    want = set(model.state_dict())
    state = {k: v.to(F64) for k, v in sd.items()
             if k in want and (k.endswith(".bias") or k.rsplit(".", 1)[0] not in ref)}
    for p, w in ref.items():
        state[p + ".weight"] = w
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    missing = sorted(k for k in want if k not in state and not (k == "lm_head.weight" and tied))
    model.load_state_dict(state, strict=False)
    if tied:
        model.tie_weights()
    model = model.to(device).eval()
    with torch.no_grad():
        out = model(torch.tensor(ids, device=device)).logits.to("cpu", F64)
    return out, missing


def producer_logits(folder, ids, device):
    import transformers
    from transformers import CompressedTensorsConfig
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder, quantization_config=CompressedTensorsConfig(run_compressed=False), torch_dtype=torch.float32)
    model = model.to(device).eval()
    with torch.no_grad():
        return model(torch.tensor(ids, device=device)).logits.to("cpu", F64)


def compare(a, b) -> Dict:
    d = (a - b).abs()
    return {"max_abs": float(d.max()), "rel_norm": float(d.norm() / b.norm()),
            "argmax_equal": int((a.argmax(-1) == b.argmax(-1)).sum()), "positions": int(a.shape[1])}


def run_one(name, cache, gpu) -> Dict:
    from truestar import models
    repo, rev, how, producer = CHECKPOINTS[name]
    t0 = time.time()
    folder, rev = fetch(repo, rev, cache)
    rec = {"name": name, "repo": repo, "revision": rev, "load": how,
           "files": {n: sha256(os.path.join(folder, n)) for n in sorted(os.listdir(folder))
                     if n.endswith(".safetensors")}}
    qc = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))["quantization_config"]
    sd = read_state(folder)
    rec["tensors"], ref = check_tensors(sd, qc)
    ids = PROMPT
    try:
        lm = models.from_pretrained(folder, dtype="f64", dequantize=(how == "dequant"))
        ours = lm(torch.tensor(ids)).to(F64)
        rec["load_info"] = {"quant": lm.info.quant, "issues": [f"{i.code} {i.message}"[:300] for i in lm.info.quant_issues],
                            "ignored": len(lm.info.ignored)}
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        hf, missing = hf_reference_logits(folder, sd, ref, ids, dev)
        rec["model_vs_float64_reference"] = dict(compare(ours, hf), hf_missing=missing[:5])
        tol = 1e-5   # transformers keeps the softmax and the RoPE frequencies in float32 even in a float64 model
        rec["model_vs_float64_reference"]["pass"] = (not missing and rec["model_vs_float64_reference"]["rel_norm"] < tol
                                                     and rec["model_vs_float64_reference"]["argmax_equal"] == len(ids[0]))
    except Exception as ex:   # noqa: BLE001
        rec["model_vs_float64_reference"] = {"pass": False, "error": f"{type(ex).__name__}: {ex}"[:800],
                                             "trace": traceback.format_exc()[-1500:]}
        ours = None
    import gc                                   # three float64 or float32 copies of a 1B model do not fit at once
    lm = hf = None
    sd = ref = None
    gc.collect()
    if producer and ours is not None:
        try:
            pl = producer_logits(folder, ids, "cuda" if torch.cuda.is_available() else "cpu")
            rec["producer"] = dict(compare(ours, pl), what="transformers + compressed-tensors, run_compressed=False, float32")
        except Exception as ex:   # noqa: BLE001
            rec["producer"] = {"error": f"{type(ex).__name__}: {ex}"[:500]}
        pl = None
        gc.collect()
    if gpu and torch.cuda.is_available():
        from truestar.compiler import CompiledExecutor
        dt, exdt = ("f16", "float16") if how == "native" else ("f32", "float32")
        try:
            lmg = models.from_pretrained(folder, dtype=dt, dequantize=(how == "dequant"),
                                         executor=CompiledExecutor("cuda", exdt))
            g = lmg(torch.tensor(ids)).to("cpu", F64)
            rec["gpu"] = dict(compare(g, ours), dtype=dt, checked=True, pass_=bool(torch.isfinite(g).all()))
        except Exception as ex:   # noqa: BLE001
            rec["gpu"] = {"pass_": False, "error": f"{type(ex).__name__}: {ex}"[:800]}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="real_quant_hub_results.json")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/truestar/hub_quant"))
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args(argv)
    names = a.only or list(CHECKPOINTS)
    results: List[Dict] = []
    for n in names:
        print(f"== {n}", flush=True)
        try:
            r = run_one(n, a.cache, not a.no_gpu)
        except Exception as ex:   # noqa: BLE001
            r = {"name": n, "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-1500:]}
        print(json.dumps({k: v for k, v in r.items() if k != "files"}, default=str)[:1500], flush=True)
        results.append(r)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"torch": torch.__version__, "results": results}, f, indent=1, default=str)
    bad = [r["name"] for r in results if not (r.get("tensors", {}).get("pass")
                                              and r.get("model_vs_float64_reference", {}).get("pass"))]
    print("NOT PASSED:", bad or "none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
