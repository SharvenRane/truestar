"""Reading MLX checkpoints (the folders ``mlx_lm`` writes on Apple silicon) into float tensors, written for
Truestar from the public MLX documentation.

An MLX language model folder holds ``config.json`` and its weights as safetensors (one
``model.safetensors``, or shards with ``model.safetensors.index.json``; ``mx.save_safetensors`` adds
the metadata ``{"format": "mlx"}``) or as a NumPy ``.npz`` archive (``mx.savez``). The tensor names
are the Hugging Face names. A quantized folder says so in ``config.json`` under ``"quantization"``
(``{"group_size": 64, "bits": 4}``, newer versions add ``"mode": "affine"``, and a module path key
overrides the setting for that module, ``false`` for a module left in float), and each quantized
layer ``L`` stores three tensors: ``L.weight`` (uint32 words), ``L.scales`` and ``L.biases`` (one per
group of ``group_size`` consecutive values along the last axis).

The affine dequantization is ``w = scale * q + bias`` (``mlx.core.dequantize``), where ``q`` is a
``bits`` wide unsigned code. The codes of a row are one little endian bit stream: code ``i`` occupies
bits ``i*bits .. i*bits+bits-1`` counting from the least significant bit of the first word (for 4
bits the first code is the low 4 bits of the first uint32; for 3, 5 and 6 bits codes cross byte
boundaries the same way).

The floating point modes store no bias: ``mxfp4`` (4 bit E2M1 codes, groups of 32, one E8M0 scale
per group), ``mxfp8`` (8 bit E4M3 codes, groups of 32, E8M0 scales) and ``nvfp4`` (E2M1 codes,
groups of 16, one E4M3 scale per group). Each value is ``scale * code``; the codes are packed into
the uint32 words from the least significant bits up like the affine ones, and the scales are uint8
codes. E8M0 is ``2**(e - 127)`` with 255 reserved for NaN; E4M3 has a sign bit, 4 exponent bits
(bias 7, subnormal at exponent 0) and 3 mantissa bits, 0x7F and 0xFF NaN; E2M1 is
0, 0.5, 1, 1.5, 2, 3, 4, 6 with a sign bit (code 8 is negative zero).

Sources: the MLX documentation of ``mlx.core.quantize`` and ``mlx.core.dequantize`` (the mode table),
the MLX CPU backend's bit extraction, E2M1 table and scale decoding (mlx/backend/cpu/quantized.cpp,
mlx/backend/cpu/unary_ops.h) and the OCP Microscaling Formats (MX) specification v1.0 (read
2026-12-06 and 2026-12-08); docs/IMPORT.md cites them. The code here is written from those
descriptions and copies none of MLX.

The dequantization here is computed in float64 and is exact except for the affine bias: ``scale * q``
is exact (a float16, bfloat16 or float32 scale times a code of at most 8 bits, or two short floats),
and adding the bias rounds once, so the float64 value is the correctly rounded value of the formula.
A scale code with no value (E8M0 255, an E4M3 NaN) is refused with TS2346; a mode, width or group
size MLX does not define, or an nvfp4 layer with a global scale, with TS2343. Nothing here runs MLX
or writes its formats.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

CODE_QUANT = "TS2343"      # an MLX quantization this importer does not read
CODE_FOLDER = "TS2344"     # an MLX folder that cannot be read
CODE_SCALE = "TS2346"      # a scale code with no value

BITS = (1, 2, 3, 4, 5, 6, 8)
# the floating point modes: (bits, group size) MLX defines for each
FP_MODES = {"mxfp4": (4, 32), "mxfp8": (8, 32), "nvfp4": (4, 16)}
# E2M1 codes as MLX decodes them (code 8 is negative zero)
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float64)
QUANT_FIX = ("convert the model again with affine quantization (mlx_lm.convert -q --q-bits 4, 8 or another width "
             "from 1 to 8), with --q-mode mxfp4, mxfp8 or nvfp4 at its default group size, or without -q, or load "
             "the original Hugging Face checkpoint with truestar.models.from_pretrained")


def _err(code: str, summary: str, problems=(), suggestion: str = ""):
    from ..models.config import ModelLoadError
    return ModelLoadError(code, summary, list(problems), suggestion)


def quant_setting(config: Dict[str, Any], module: str) -> Optional[Dict[str, Any]]:
    """The quantization of one module from an MLX ``config.json``: the module's own entry when there is one,
    else the folder wide group size, bits and mode.

    Args:
        config: the parsed config.json.
        module: the module path, such as ``model.layers.0.mlp.up_proj``.
    Returns:
        {"group_size": int, "bits": int, "mode": str}, or None when the folder or the module is not quantized.
    Example:
        from truestar.interop.mlxckpt import quant_setting

        cfg = {"quantization": {"group_size": 64, "bits": 4, "lm_head": {"group_size": 32, "bits": 8}}}
        assert quant_setting(cfg, "model.layers.0.mlp.up_proj") == {"group_size": 64, "bits": 4, "mode": "affine"}
        assert quant_setting(cfg, "lm_head")["bits"] == 8
    """
    q = config.get("quantization")
    if not isinstance(q, dict):
        qc = config.get("quantization_config")
        q = qc if isinstance(qc, dict) and "bits" in qc and "group_size" in qc else None
    if q is None:
        return None
    own = q.get(module)
    if own is False:
        return None
    src = own if isinstance(own, dict) else q
    if "bits" not in src or "group_size" not in src:
        return None
    return {"group_size": int(src["group_size"]), "bits": int(src["bits"]),
            "mode": str(src.get("mode", q.get("mode", "affine")))}


def unpack_codes(words: np.ndarray, bits: int, count: int) -> np.ndarray:
    """The unsigned codes packed in uint32 words, ``count`` per row, as a little endian bit stream per row.

    Args:
        words: a NumPy uint32 array [..., W].
        bits: the code width, 1 to 8.
        count: codes per row; ``count * bits`` must equal ``32 * W``.
    Returns:
        a NumPy int32 array [..., count].
    Raises:
        ValueError: when the sizes do not match.
    Example:
        import numpy as np
        from truestar.interop.mlxckpt import unpack_codes

        w = np.array([[0x76543210]], dtype=np.uint32)
        assert unpack_codes(w, 4, 8).tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]
    """
    words = np.ascontiguousarray(words, dtype="<u4")
    lead = words.shape[:-1]
    if count * bits != 32 * words.shape[-1]:
        raise ValueError(f"[TS2344] {words.shape[-1]} uint32 words hold {32 * words.shape[-1] // bits} codes of "
                         f"{bits} bits, not {count}")
    if 32 % bits == 0:
        per = 32 // bits
        shifts = (np.arange(per, dtype=np.uint32) * bits)
        q = (words[..., None] >> shifts) & np.uint32((1 << bits) - 1)
        return q.reshape(lead + (count,)).astype(np.int32)
    b = np.unpackbits(words.view(np.uint8), axis=-1, bitorder="little")     # [..., 32W] least significant first
    b = b.reshape(lead + (count, bits)).astype(np.int32)
    return (b << np.arange(bits, dtype=np.int32)).sum(axis=-1, dtype=np.int32)


ROUNDINGS = ("exact", "mlx")


def _round_bf16(x: np.ndarray) -> np.ndarray:
    """float32 values rounded to the nearest bfloat16 (ties to even), returned as float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    out = r.astype(np.uint32).view(np.float32)
    return np.where(np.isnan(x), x, out)


def dequantize_affine(words: np.ndarray, scales: np.ndarray, biases: np.ndarray, group_size: int,
                      bits: int, *, rounding: str = "exact", scale_dtype: str = "") -> np.ndarray:
    """MLX affine dequantization: ``scale * q + bias`` per group of ``group_size`` values, as float64.

    ``rounding="exact"`` (default) gives the value of the formula rounded once to float64 (``scale * q`` is
    exact, the bias addition rounds once). ``rounding="mlx"`` gives the values ``mlx.core.dequantize``
    returns: the product and then the sum each rounded to the scales' own dtype (float16, bfloat16 or
    float32), which for float16 scales was compared bit for bit against MLX 0.32.5 on a real checkpoint
    (docs/IMPORT.md).

    Args:
        words: the packed codes, uint32 [..., W].
        scales: one scale per group [..., G] (any float dtype; bfloat16 widened to float32 first).
        biases: one bias per group [..., G].
        group_size: values per group.
        bits: the code width, one of 1, 2, 3, 4, 5, 6, 8.
        rounding: keyword, "exact" (default) or "mlx".
        scale_dtype: keyword, the stored dtype of the scales for ``rounding="mlx"``: "F16", "BF16" or "F32";
            default "" reads it from ``scales.dtype`` (float16 or float32; widened bfloat16 needs "BF16").
    Returns:
        a NumPy float64 array [..., G * group_size].
    Raises:
        TS2343 (ModelLoadError): when ``bits`` is not a supported width.
        ValueError: when the shapes do not fit together, or ``rounding`` or ``scale_dtype`` is unknown.
    Example:
        import numpy as np
        from truestar.interop.mlxckpt import dequantize_affine

        words = np.array([[0x76543210]], dtype=np.uint32)            # codes 0..7, 4 bits each
        w = dequantize_affine(words, np.array([[0.5]]), np.array([[-1.0]]), 8, 4)
        assert w.tolist() == [[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]]
    """
    if bits not in BITS:
        raise _err(CODE_QUANT, f"{bits} bit codes are not read (widths {', '.join(map(str, BITS))} are)",
                   [f"bits={bits}"], QUANT_FIX)
    scales = np.asarray(scales)
    biases = np.asarray(biases)
    groups = scales.shape[-1]
    count = groups * group_size
    if biases.shape != scales.shape or scales.shape[:-1] != words.shape[:-1]:
        raise ValueError(f"[TS2344] scales {list(scales.shape)}, biases {list(biases.shape)} and codes "
                         f"{list(words.shape)} do not belong together")
    if rounding not in ROUNDINGS:
        raise ValueError(f"[TS021] rounding must be one of {ROUNDINGS}, got {rounding!r}")
    q = unpack_codes(words, bits, count).astype(np.float64)
    lead = q.shape[:-1]
    q = q.reshape(lead + (groups, group_size))
    if rounding == "mlx":
        kind = scale_dtype or {np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}.get(scales.dtype, "")
        if kind == "F16":
            p = scales.astype(np.float16)[..., None] * q.astype(np.float16)           # float16 product, rounded
            w = p + biases.astype(np.float16)[..., None]                               # float16 sum, rounded
        elif kind == "BF16":
            p = _round_bf16(scales.astype(np.float32)[..., None] * q.astype(np.float32))
            w = _round_bf16(p + biases.astype(np.float32)[..., None])
        elif kind == "F32":
            w = scales.astype(np.float32)[..., None] * q.astype(np.float32) + biases.astype(np.float32)[..., None]
        else:
            raise ValueError(f"[TS021] scale_dtype must be F16, BF16 or F32 for rounding='mlx', got {kind!r} "
                             f"(scales are {scales.dtype})")
        return w.astype(np.float64).reshape(lead + (count,))
    s = scales.astype(np.float64)[..., None]
    b = biases.astype(np.float64)[..., None]
    return (s * q + b).reshape(lead + (count,))


def dequantize_fp(words: np.ndarray, scales: np.ndarray, mode: str, group_size: int, bits: int) -> np.ndarray:
    """MLX floating point dequantization in float64 (exact): ``scale * code`` per group, for mxfp4, mxfp8 and nvfp4.

    Args:
        words: the packed codes, uint32 [..., W].
        scales: one uint8 scale code per group [..., G] (E8M0 for mxfp4 and mxfp8, E4M3 for nvfp4).
        mode: "mxfp4", "mxfp8" or "nvfp4".
        group_size: values per group; must be the mode's own (32, 32, 16).
        bits: the code width; must be the mode's own (4, 8, 4).
    Returns:
        a NumPy float64 array [..., G * group_size].
    Raises:
        TS2343 (ModelLoadError): an unknown mode, or a width or group size the mode does not have.
        TS2346 (ModelLoadError): a scale code with no value (E8M0 255, E4M3 0x7F or 0xFF).
        ValueError: when the shapes or the scale dtype do not fit.
    Example:
        import numpy as np
        from truestar.interop.mlxckpt import dequantize_fp

        words = np.array([[0x76543210, 0xFEDCBA98, 0, 0]], dtype=np.uint32)     # 32 E2M1 codes 0..15, 0...
        w = dequantize_fp(words, np.array([[128]], dtype=np.uint8), "mxfp4", 32, 4)    # scale 2**1
        assert w[0, :8].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0] and w[0, 9] == -1.0
    """
    from .gguf import e4m3, e8m0

    if mode not in FP_MODES or FP_MODES[mode] != (bits, group_size):
        want = ", ".join(f"{m} {b} bit groups of {g}" for m, (b, g) in FP_MODES.items())
        raise _err(CODE_QUANT, f"mode {mode!r} with {bits} bit codes in groups of {group_size} is not an MLX "
                   f"floating point quantization (read: {want})", [f"{mode} bits={bits} group_size={group_size}"],
                   QUANT_FIX)
    scales = np.asarray(scales)
    if scales.dtype != np.uint8:
        raise ValueError(f"[TS2344] {mode} scales are uint8 codes, got {scales.dtype}")
    groups = scales.shape[-1]
    count = groups * group_size
    if scales.shape[:-1] != words.shape[:-1]:
        raise ValueError(f"[TS2344] scales {list(scales.shape)} and codes {list(words.shape)} do not belong together")
    s = e4m3(scales) if mode == "nvfp4" else e8m0(scales)
    if bool(np.isnan(s).any()):
        bad = np.isnan(s).reshape(-1)
        first = int(np.flatnonzero(bad)[0])
        raise _err(CODE_SCALE, f"{int(bad.sum())} {mode} scale code(s) have no value (the first, code "
                   f"{int(scales.reshape(-1)[first])} at scale {first})", [f"scale {first}: code "
                   f"{int(scales.reshape(-1)[first])}"], "the checkpoint is damaged; convert it again")
    q = unpack_codes(words, bits, count)
    v = _E2M1[q] if bits == 4 else e4m3(q)
    lead = v.shape[:-1]
    return (v.reshape(lead + (groups, group_size)) * s[..., None]).reshape(lead + (count,))


def read_npz(path: str) -> Dict[str, np.ndarray]:
    """The arrays of an ``.npz`` archive, read without pickle.

    Args:
        path: the .npz file.
    Returns:
        a dict name -> NumPy array.
    Raises:
        TS2344 (ModelLoadError): when the archive cannot be read or holds an array that is not numeric
            (an object array, which would need pickle, or a raw void dtype).
    """
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as e:  # noqa: BLE001 - any reader failure is the same refusal
        raise _err(CODE_FOLDER, f"{path}: not a readable .npz archive: {type(e).__name__}: {e}", (),
                   "save the weights again with mx.save_safetensors (or mx.savez)") from None
    out, bad = {}, []
    with z:
        for k in z.files:
            try:
                a = z[k]
            except Exception as e:  # noqa: BLE001
                bad.append(f"{k}: {type(e).__name__}: {e}")
                continue
            if a.dtype.kind not in "fiub":
                bad.append(f"{k}: dtype {a.dtype} is not a number type")
                continue
            out[k] = a
    if bad:
        raise _err(CODE_FOLDER, f"{path}: {len(bad)} array(s) cannot be read without pickle:", bad,
                   "save the weights again with mx.save_safetensors, which keeps bfloat16 and every dtype")
    return out


def read_config(folder: str) -> Tuple[Dict[str, Any], str]:
    """An MLX folder's ``config.json``.

    Args:
        folder: the folder.
    Returns:
        (the parsed dict, its path).
    Raises:
        TS2344 (ModelLoadError): when there is no readable config.json.
    """
    p = os.path.join(folder, "config.json")
    try:
        with open(p, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise _err(CODE_FOLDER, f"{folder}: no readable config.json ({type(e).__name__}: {e})", (),
                   "point at the folder mlx_lm.convert wrote, which holds config.json next to the weights") from None
    if not isinstance(cfg, dict):
        raise _err(CODE_FOLDER, f"{p}: not a JSON object", (), "")
    return cfg, p
