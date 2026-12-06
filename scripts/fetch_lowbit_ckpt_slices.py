"""Fetch small byte exact slices of published MXFP4, MXFP8 and NVFP4 checkpoints for
tests/test_quant_mx_ckpt.py.

Nothing here downloads a whole shard. A safetensors file is an 8 byte little endian header length,
a JSON header (dtype, shape and byte range of each tensor) and the raw tensor bytes, so one HTTP
range request reads the header and one more reads the leading rows of a tensor (rows are
contiguous in a row major tensor). The bytes are written unchanged into a small safetensors file
under the same tensor names; its metadata records the repository, the pinned revision, the shard,
the full shape and the byte range read, and the sha256 of each slice.

    python scripts/fetch_lowbit_ckpt_slices.py [out_dir]      # default: $TRUESTAR_LOWBIT_DIR or
                                                              # ~/.cache/truestar/lowbit_slices

The slices are not committed (third party weights under their own licenses); the tests skip when
they are absent and check every sha256 when present. Total download: about 9 MB.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import urllib.request
from typing import Dict, List, Tuple

ST_DTYPES = {"U8": ("uint8", 1), "I8": ("int8", 1), "F8_E4M3": ("float8_e4m3fn", 1),
             "F8_E5M2": ("float8_e5m2", 1), "BF16": ("bfloat16", 2), "F16": ("float16", 2),
             "F32": ("float32", 4), "I32": ("int32", 4)}

# name: (repo, revision, shard, [(tensor, lead index or None, rows or None, cols or None)])
# lead index picks one expert of a stacked [E, ...] tensor; rows keeps the first rows of the
# remaining tensor; cols keeps the first columns (bf16 reference only, read row by row).
SLICES: Dict[str, Tuple[str, str, str, List[Tuple[str, object, object, object]]]] = {
    "ergo_mxfp4": ("Amazon-FMR/Ergo", "746d7568105afa62f08e88f7632cef007897e1be",
                   "model-00003-of-00065.safetensors",
                   [("layers.1.feed_forward.up_proj", 0, 256, None),
                    ("layers.1.feed_forward.up_proj_scale", 0, 256, None),
                    ("layers.1.feed_forward.down_proj", 0, 128, None),
                    ("layers.1.feed_forward.down_proj_scale", 0, 128, None)]),
    "ergo_mxfp8": ("Amazon-FMR/Ergo-mxfp8", "b6194d88041d5270a533cafe46c3855cdc378edb",
                   "model-00003-of-00065.safetensors",
                   [("layers.1.feed_forward.up_proj", 0, 256, None),
                    ("layers.1.feed_forward.up_proj_scale", 0, 256, None)]),
    # the BF16 release of the same weights, stored [E, in, out]: expert 0, all 8192 inputs,
    # the first 256 outputs (the producer's source for the two slices above)
    "ergo_bf16": ("Amazon-FMR/Ergo-bf16", "173c7520f36aca27fd694aeb5835c42b1a182827",
                  "model-00003-of-00065.safetensors",
                  [("layers.1.feed_forward.up_proj", 0, None, 256)]),
    "gpt_oss_mxfp4": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee",
                      "model-00000-of-00002.safetensors",
                      [("model.layers.0.mlp.experts.down_proj_blocks", 0, 256, None),
                       ("model.layers.0.mlp.experts.down_proj_scales", 0, 256, None)]),
    "kimi_mxfp4": ("moonshotai/Kimi-K3.1-Pro", "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
                   "model-00012-of-000096.safetensors",
                   [("language_model.model.layers.11.block_sparse_moe.experts.0.w1.weight_packed", None, 256, None),
                    ("language_model.model.layers.11.block_sparse_moe.experts.0.w1.weight_scale", None, 256, None)]),
    "nemotron_nvfp4": ("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
                       "02462641f13d3af838b904f48195b9bb8a1e4ebc", "model-00002-of-00113.safetensors",
                       [("backbone.layers.1.mixer.experts.0.up_proj.weight", None, 256, None),
                        ("backbone.layers.1.mixer.experts.0.up_proj.weight_scale", None, 256, None),
                        ("backbone.layers.1.mixer.experts.0.up_proj.weight_scale_2", None, None, None),
                        ("backbone.layers.1.mixer.experts.0.up_proj.input_scale", None, None, None)]),
}

_HEADERS = {"User-Agent": "truestar-slice-reader/0.3"}


def default_dir() -> str:
    return os.environ.get("TRUESTAR_LOWBIT_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "truestar", "lowbit_slices")


def _get(url: str, a: int, b: int) -> bytes:
    req = urllib.request.Request(url, headers={**_HEADERS, "Range": f"bytes={a}-{b - 1}"})
    with urllib.request.urlopen(req, timeout=300) as f:
        data = f.read()
    if len(data) != b - a:
        raise IOError(f"{url}: asked {b - a} bytes at {a}, got {len(data)} (no range support?)")
    return data


def _header(url: str) -> Tuple[int, dict]:
    n = struct.unpack("<Q", _get(url, 0, 8))[0]
    return 8 + n, json.loads(_get(url, 8, 8 + n))


def _prod(xs) -> int:
    p = 1
    for x in xs:
        p *= int(x)
    return p


def fetch_one(name: str, out_dir: str) -> str:
    import torch
    from safetensors.torch import save_file

    repo, rev, shard, items = SLICES[name]
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    base, hdr = _header(url)
    tensors, meta = {}, {"source_repo": repo, "revision": rev, "shard": shard}
    for tname, lead, rows, cols in items:
        h = hdr[tname]
        tdt, esz = ST_DTYPES[h["dtype"]]
        shape = list(h["shape"])
        start, end = h["data_offsets"]
        off = base + start
        if lead is not None:
            inner = shape[1:]
            off += int(lead) * _prod(inner) * esz
            shape = inner
        if cols is None:
            if rows is not None:
                shape = [min(int(rows), shape[0])] + shape[1:]
            nbytes = _prod(shape) * esz
            raw = _get(url, off, off + nbytes)
            ranges = f"{off}-{off + nbytes}"
        else:
            R, C = shape[0], shape[1]
            row = C * esz
            whole = _get(url, off, off + R * row)          # the whole [R, C] matrix of one expert
            raw = b"".join(whole[r * row: r * row + int(cols) * esz] for r in range(R))
            shape = [R, int(cols)]
            ranges = f"{off}-{off + R * row} (first {cols} columns kept)"
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(getattr(torch, tdt)).reshape(shape)
        tensors[tname] = t.clone()
        meta[f"{tname}|full_shape"] = json.dumps(h["shape"])
        meta[f"{tname}|lead"] = json.dumps(lead)
        meta[f"{tname}|bytes"] = ranges
        meta[f"{tname}|sha256"] = hashlib.sha256(raw).hexdigest()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.safetensors")
    save_file(tensors, path, metadata=meta)
    return path


def main(argv) -> int:
    out = argv[1] if len(argv) > 1 else default_dir()
    for name in SLICES:
        p = fetch_one(name, out)
        print(f"{name}: {p} ({os.path.getsize(p)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
