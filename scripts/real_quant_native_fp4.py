"""Real W4A4 FP4 checkpoints from the Hugging Face Hub loaded as native FP4 layers (not as float weights).

Run on a CUDA box with network access (the tests never download). For each checkpoint, pinned to the revision
scripts/real_quant_hub_check.py reads:

1. load: ``models.from_pretrained(folder)`` loads native ``mxfp4`` / ``nvfp4`` layers on the file's bytes; the
   loaded leaves of every linear dequantize (float64) to the same values as ``dequantize=True`` gives, bit for bit.
2. reference: the float64 reference interpreter runs the W4A4 model (activations rounded per call by the
   format's rule) on a fixed prompt.
3. gpu: the compiled bfloat16 model (CompiledExecutor) with the float64 checks on: MXFP4 on the FP4 kernel
   (sm_89 and newer), NVFP4 on it from sm_100 and the float64 reference rounded once below. It passes or raises.
   Recorded: relative difference from the float64 W4A4 logits, argmax agreement, from the float64 weights only
   (dequantize=True) model too, and the decode of 16 greedy tokens per second (dev, not a bench row).

    python scripts/real_quant_native_fp4.py [--out results.json] [--cache DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

CHECKPOINTS = {
    "tinyllama_mxfp4_ct": ("nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP4", "4399e1c0764beafc23e7a5465391132c1a56dc30"),
    "qwen3_06b_nvfp4_modelopt": ("NVFP4/Qwen3-0.6B-FP4", "c035dfb93aaac621bc73a473d10d773526a031e8"),
}


def _leaves(tree, path=""):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from _leaves(v, f"{path}.{k}" if path else k)
    else:
        yield path, tree


def run(name, repo, rev, cache):
    from huggingface_hub import snapshot_download
    from truestar import models
    from truestar.compiler import CompiledExecutor
    from truestar.quant import native as QN
    rec = {"name": name, "repo": repo, "revision": rev}
    folder = snapshot_download(repo, revision=rev, cache_dir=cache, allow_patterns=["*.json", "*.safetensors"])
    lm = models.from_pretrained(folder, dtype="f64")
    deq = models.from_pretrained(folder, dtype="f64", dequantize=True)
    rec["quant"] = lm.info.quant
    rec["issues"] = sorted({i.code for i in lm.info.quant_issues})
    rec["ignored"] = len(lm.info.ignored)
    spec = lm.info.quant
    nq = same = 0
    for path, leaf in _leaves(lm.params):
        if not path.endswith(".qdata"):
            continue
        base = path[: -len(".qdata")]
        node = lm.params
        for k in base.split("."):
            node = node[k]
        w = QN.weight_of(spec, node["qdata"], node["qscale"], node.get("qzero")).dequantize()
        dnode = deq.params
        for k in base.split("."):
            dnode = dnode[k]
        nq += 1
        same += int(torch.equal(w, dnode["w"].to(torch.float64)))
    rec["linears"], rec["linears_equal_dequantized"] = nq, same
    g = torch.Generator().manual_seed(1203)
    ids = torch.randint(0, 30000, (1, 16), generator=g)
    t = time.time()
    ref = lm(ids)
    rec["f64_s"] = round(time.time() - t, 1)
    w16 = deq(ids)
    rec["w4a4_vs_weights_only_rel"] = float((ref - w16).norm() / w16.norm())
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name()
        QN._Checked.seen.clear()
        try:
            dev = models.from_pretrained(folder, dtype="bf16", executor=CompiledExecutor("cuda", "bfloat16"))
            got = dev(ids).double().cpu()
            rec["gpu_checks"] = "passed"
            rec["fp4_kernel_layers_checked"] = len(QN._Checked.seen)
            rec["gpu_vs_f64_w4a4_rel"] = float((got - ref).norm() / ref.norm())
            rec["argmax_equal"] = f"{int((got.argmax(-1) == ref.argmax(-1)).sum())}/{ids.shape[1]}"
            out = dev.generate(ids, 4, capacity=64)
            torch.cuda.synchronize()
            t = time.time()
            out = dev.generate(ids, 16, capacity=64)
            torch.cuda.synchronize()
            rec["dev_greedy_tok_per_s_b1"] = round(16 / (time.time() - t), 1)
            rec["tokens"] = out[0, 16:].tolist()
        except Exception as ex:   # noqa: BLE001  (recorded: a refusal is a result)
            rec["gpu_checks"] = f"{type(ex).__name__}: {str(ex)[:3000]}"
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    recs = []
    for name, (repo, rev) in CHECKPOINTS.items():
        if a.only and name not in a.only:
            continue
        try:
            rec = run(name, repo, rev, a.cache)
        except Exception:   # noqa: BLE001
            rec = {"name": name, "repo": repo, "error": traceback.format_exc()[-3000:]}
        print(json.dumps(rec), flush=True)
        recs.append(rec)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(recs, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
