"""One way importers: GGUF files (llama.cpp, Ollama) and MLX folders (Apple) built into the same native
decoder as ``from_pretrained`` (docs/IMPORT.md).

    from truestar import models
    lm = models.from_gguf("model.Q4_K_M.gguf")          # dequantized exactly, then the native model
    lm = models.from_mlx("path/to/mlx_folder")           # an mlx_lm folder, quantized or not
    models.write_folder(lm_source, "out/")               # (via the CLI: truestar import gguf PATH -o out/)

Both readers turn the file into Hugging Face named tensors and a config.json dictionary, then hand them
to the loader behind ``from_pretrained``: the same name map, the same shape checks (TS1392 to
TS1394), the same dtype conversions. So an imported model is exactly the model ``from_pretrained``
builds from a folder holding the same tensors; tests/test_import_gguf_mlx.py proves it bit for bit.

Import only. Truestar never writes GGUF or MLX files and never calls llama.cpp or MLX: the readers
in ``truestar.interop.gguf`` and ``truestar.interop.mlxckpt`` were written from the public format
descriptions.

GGUF to Hugging Face, for the architectures read here (llama, qwen2, qwen3):

* names: ``token_embd`` -> ``model.embed_tokens``, ``output_norm`` -> ``model.norm``, ``output`` ->
  ``lm_head`` (absent: tied embeddings), ``blk.N.attn_norm`` -> ``input_layernorm``, ``attn_q/k/v`` ->
  ``self_attn.q_proj/k_proj/v_proj``, ``attn_output`` -> ``o_proj``, ``attn_q_norm/attn_k_norm`` ->
  ``q_norm/k_norm``, ``ffn_norm`` -> ``post_attention_layernorm``, ``ffn_gate/up/down`` ->
  ``mlp.gate_proj/up_proj/down_proj``.
* llama.cpp's converter reorders the rows of a llama q and k projection for its adjacent pair rotary
  layout (per head, rows ``[0, h/2, 1, h/2+1, ...]``); the importer puts them back in the rotate half
  order. qwen2 and qwen3 are stored unpermuted.
* the config: ``{arch}.block_count``, ``embedding_length``, ``feed_forward_length``,
  ``attention.head_count``, ``attention.head_count_kv``, ``attention.key_length``,
  ``attention.layer_norm_rms_epsilon``, ``rope.freq_base``, ``rope.scaling.type`` (none or linear) and
  ``context_length``. A ``rope_freqs.weight`` tensor (the per frequency divisors llama.cpp's converter
  stores for Llama 3 rope scaling) becomes the native rope rule ``{"rope_type": "factors",
  "freq_factors": [...]}``: each default frequency divided by its stored factor, which is what the
  file means (transformers' own llama3 formula is not recovered from the factors). GGUF stores the float settings as float32; each is read back as the shortest
  decimal that rounds to that float32 (1e-06, not 9.999999974752427e-07), which is the value the
  original config.json held whenever that value had at most 7 significant digits.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import ModelLoadError, decoder_config
from .loader import _Held, _build

CODE_ARCH = "TS2342"       # a GGUF architecture or setting that has no native import
CODE_DEQUANT = "TS2345"    # info: weights were dequantized from a quantized format

ARCHS = ("llama", "qwen2", "qwen3")
_ARCH_FIX = ("import the original Hugging Face checkpoint with truestar.models.from_pretrained, or convert "
             "it with a llama.cpp that writes one of the architectures read here")

_BLOCK = {"attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
          "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
          "attn_k_norm": "self_attn.k_norm", "ffn_norm": "post_attention_layernorm", "ffn_gate": "mlp.gate_proj",
          "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
_TOP = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}


def hf_name(gguf_name: str) -> Optional[str]:
    """The Hugging Face name of a GGUF tensor name, or None when it has none.

    Args:
        gguf_name: a GGUF tensor name, such as ``blk.3.ffn_down.weight``.
    Returns:
        the Hugging Face name (``model.layers.3.mlp.down_proj.weight``) or None.
    Example:
        from truestar.models.importers import hf_name

        assert hf_name("blk.0.attn_q.weight") == "model.layers.0.self_attn.q_proj.weight"
        assert hf_name("output.weight") == "lm_head.weight" and hf_name("rope_freqs.weight") is None
    """
    stem, dot, kind = gguf_name.rpartition(".")
    if kind not in ("weight", "bias") or not dot:
        return None
    if stem in _TOP:
        return f"{_TOP[stem]}.{kind}"
    parts = stem.split(".")
    if len(parts) == 3 and parts[0] == "blk" and parts[1].isdigit() and parts[2] in _BLOCK:
        return f"model.layers.{int(parts[1])}.{_BLOCK[parts[2]]}.{kind}"
    return None


def _decimal(x) -> float:
    """The shortest decimal that rounds to this float32 value, as a Python float."""
    return float(str(np.float32(x)))


def _unpermute(w: np.ndarray, heads: int) -> np.ndarray:
    """Undo llama.cpp's q and k row order: per head, rows (pair index, half) back to (half, pair index)."""
    rows = w.shape[0]
    rest = w.shape[1:]
    return np.ascontiguousarray(w.reshape((heads, rows // heads // 2, 2) + rest).swapaxes(1, 2).reshape(w.shape))


class _Memory:
    """In memory tensors seen through the checkpoint interface of ``loader.load_params``."""

    def __init__(self, tensors: Dict[str, torch.Tensor], source: str, files: List[str]):
        self.sd = {k: _Held(v) for k, v in tensors.items()}
        self.source = source
        self.files = files
        self.ignored: List[str] = []

    def names(self):
        return list(self.sd)

    def __getitem__(self, k):
        return self.sd[k]


def _torch(a: np.ndarray) -> torch.Tensor:
    import warnings
    with warnings.catch_warnings():     # torch warns on views of arrays it does not own (private maps)
        warnings.simplefilter("ignore", UserWarning)
        return torch.from_numpy(a)


def _finite(name: str, a: np.ndarray, bad: List[str]) -> None:
    if a.dtype.kind == "f" and a.size and not bool(np.isfinite(a).all()):
        bad.append(f"{name}: {int((~np.isfinite(a)).sum())} value(s) are NaN or infinite")


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def gguf_state_dict(path: str, *, check: bool = True) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, Any]]:
    """A GGUF file as a Hugging Face config dictionary and Hugging Face named tensors.

    F64, F32, F16 and BF16 tensors keep their stored dtype; tensors in a block format
    (``truestar.interop.gguf.QUANTIZED``: the legacy, K, IQ4, ternary and 4 bit float formats) are
    dequantized to float64 exactly (``truestar.interop.gguf.dequantize``). The llama q and k rows are put
    back in the rotate half order; ``rope_freqs.weight`` becomes the config's rope rule.

    Args:
        path: the .gguf file.
        check: keyword, refuse NaN and infinity in any tensor (TS1982), default True.
    Returns:
        (config, tensors, report): the config.json dictionary, a dict name -> torch tensor, and a dict with
        the file's "sha256" (when ``check``), "architecture", "types" (stored type -> tensor count),
        "dequantized" (names read from a block format) and "tokenizer" (the tokenizer metadata kept as read).
    Raises:
        TS2340 (ModelLoadError): the file is not a readable GGUF file.
        TS2341 (ModelLoadError): a tensor's type has no dequantization here (every such tensor listed).
        TS2342 (ModelLoadError): the architecture or a setting has no native import (every problem listed).
        TS2346 (ModelLoadError): an MXFP4 or NVFP4 block scale has no value.
        TS1982 (ModelLoadError): a tensor holds NaN or infinity (``check=False`` reads it anyway).
    """
    from ..interop import gguf as gg

    path = os.fspath(path)
    g = gg.read_gguf(path)
    meta = g.metadata
    arch = meta.get("general.architecture")
    if arch not in ARCHS:
        raise ModelLoadError(CODE_ARCH, f"{path}: architecture {arch!r} has no native import",
                             [f"architectures read: {', '.join(ARCHS)}"], _ARCH_FIX)
    names = {t.name: t for t in g.tensors}
    bad_types = [f"{t.name}: {t.type}" for t in g.tensors if t.type_id not in gg.READABLE]
    if bad_types:
        raise ModelLoadError(gg.CODE_TYPE, f"{path}: {len(bad_types)} tensor(s) are stored in a type this importer "
                             f"does not dequantize (read: F64, F32, F16, BF16, {', '.join(gg.QUANTIZED)}):",
                             bad_types, gg._TYPE_FIX)

    def k(key, default=None):
        return meta.get(f"{arch}.{key}", default)

    problems: List[str] = []
    need = {}
    for key in ("block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                "attention.layer_norm_rms_epsilon"):
        v = k(key)
        if v is None:
            problems.append(f"{arch}.{key} is missing")
        elif isinstance(v, (list, np.ndarray)):
            problems.append(f"{arch}.{key} is a per layer array; only one value for every layer is read")
        need[key] = v
    kv_heads = k("attention.head_count_kv")
    if isinstance(kv_heads, (list, np.ndarray)):
        problems.append(f"{arch}.attention.head_count_kv is a per layer array; only one value is read")
    st = k("rope.scaling.type")
    if "rope_freqs.weight" in names and st not in (None, "none"):
        problems.append(f"rope_freqs.weight and {arch}.rope.scaling.type {st!r} are both set; one rope rule is read")
    if st not in (None, "none", "linear"):
        problems.append(f"{arch}.rope.scaling.type is {st!r}; none and linear are read")
    if arch == "llama" and k("attention.sliding_window"):
        problems.append(f"{arch}.attention.sliding_window is set; a llama import has no sliding window")
    if "token_embd.weight" not in names:
        problems.append("token_embd.weight is missing")
    if problems:
        raise ModelLoadError(CODE_ARCH, f"{path}: the {arch} file asks for what the importer does not read "
                             f"({len(problems)} problem(s)):", problems, _ARCH_FIX)
    dim, heads = int(need["embedding_length"]), int(need["attention.head_count"])
    kv = int(kv_heads) if kv_heads is not None else heads
    head_dim = int(k("attention.key_length") or dim // heads)
    vlen = k("attention.value_length")
    rdim = k("rope.dimension_count")
    if (vlen is not None and int(vlen) != head_dim) or (rdim is not None and int(rdim) != head_dim):
        raise ModelLoadError(CODE_ARCH, f"{path}: key length {head_dim}, value length {vlen} and rope dimension "
                             f"count {rdim} differ; the native {arch} model needs them equal", [], _ARCH_FIX)
    cfg: Dict[str, Any] = {
        "model_type": arch, "vocab_size": int(names["token_embd.weight"].shape[0]),
        "hidden_size": dim, "intermediate_size": int(need["feed_forward_length"]),
        "num_hidden_layers": int(need["block_count"]), "num_attention_heads": heads, "num_key_value_heads": kv,
        "head_dim": head_dim, "rms_norm_eps": _decimal(need["attention.layer_norm_rms_epsilon"]),
        "rope_theta": _decimal(k("rope.freq_base", 10000.0)), "hidden_act": "silu",
        "tie_word_embeddings": "output.weight" not in names,
        "max_position_embeddings": int(k("context_length", 2048)),
    }
    if st == "linear":
        cfg["rope_scaling"] = {"type": "linear", "factor": _decimal(k("rope.scaling.factor", 1.0))}
    if "rope_freqs.weight" in names:
        ff = np.asarray(g.array(names["rope_freqs.weight"]), dtype=np.float64).reshape(-1)
        if ff.size != head_dim // 2 or not bool(np.isfinite(ff).all()) or not bool((ff > 0).all()):
            raise ModelLoadError(CODE_ARCH, f"{path}: rope_freqs.weight holds {ff.size} factors (min "
                                 f"{float(ff.min()) if ff.size else 'none'}); the rotary table needs {head_dim // 2} "
                                 "finite positive ones", [], _ARCH_FIX)
        cfg["rope_scaling"] = {"rope_type": "factors", "freq_factors": [float(x) for x in ff]}
    if arch == "llama":
        cfg["attention_bias"] = "blk.0.attn_q.bias" in names
        cfg["mlp_bias"] = "blk.0.ffn_up.bias" in names
    tensors: Dict[str, torch.Tensor] = {}
    types: Dict[str, int] = {}
    deq: List[str] = []
    nonfinite: List[str] = []
    for t in g.tensors:
        types[t.type] = types.get(t.type, 0) + 1
        if t.name == "rope_freqs.weight":            # read into the config above, not a weight of the model
            continue
        a = g.array(t)
        name = hf_name(t.name) or t.name           # an unknown name goes through: the loader lists it (TS1393)
        if arch == "llama" and t.name.split(".")[-2:-1] in (["attn_q"], ["attn_k"]):
            a = _unpermute(a, heads if t.name.split(".")[-2] == "attn_q" else kv)
        if check:
            _finite(t.name, a, nonfinite)
        if t.type in gg.QUANTIZED:
            deq.append(name)
        tensors[name] = _torch(a)
    if nonfinite:
        from ..interop.safeload import CODE_NONFINITE
        raise ModelLoadError(CODE_NONFINITE, f"{path} holds NaN or infinity in {len(nonfinite)} tensor(s) "
                             "(nothing was loaded):", nonfinite, "use a file with finite weights, or check=False "
                             "to load it anyway")
    tok = {key: (v if not isinstance(v, (list, np.ndarray)) else f"<{len(v)} entries>")
           for key, v in meta.items() if key.startswith("tokenizer.")}
    report = {"architecture": arch, "types": types, "dequantized": deq, "tokenizer": tok,
              "gguf_version": g.version}
    if check:
        report["sha256"] = _sha256(path)
    return cfg, tensors, report


def _float_default(stored: List[str]) -> str:
    return "f64" if stored and all(s == "F64" for s in stored) else "f32"


def from_gguf(path: str, *, dtype: Optional[str] = None, executor=None, check: bool = True):
    """Build the native model of a GGUF file (llama.cpp, Ollama): llama, qwen2 and qwen3 architectures.

    Quantized tensors (every block format of ``truestar.interop.gguf.QUANTIZED``, from Q8_0 and the K formats
    to IQ4_XS, MXFP4 and NVFP4) are dequantized exactly to float64 first; the model is then
    built by the loader of ``from_pretrained`` from the Hugging Face named tensors, so it equals, bit for bit,
    ``from_pretrained`` on a folder holding those tensors (docs/IMPORT.md).

    Args:
        path: the .gguf file (str or path like). An Ollama model is the blob file its manifest names.
        dtype: keyword, "f64", "f32", "bf16" or "f16"; default None: f64 when every tensor is stored as F64,
            else f32. Pass "f64" to keep the exact dequantized values.
        executor: keyword, where the compiled programs run; default None, the float64 reference interpreter.
        check: keyword, refuse NaN and infinity and record the file's sha256 in ``lm.info.load_check``,
            default True.
    Returns:
        a PretrainedLM (``lm(ids)``, ``lm.generate``, ``lm.info``); ``lm.info.findings()`` lists TS2345 when
        weights were dequantized.
    Raises:
        TS2340, TS2341, TS2342, TS2346, TS1982 (ModelLoadError): see ``gguf_state_dict``.
        TS1392, TS1393, TS1394 (ModelLoadError): the tensors do not fit the native model.
        ValueError: ``dtype`` is not one of the four names.
    Example:
        import os
        import struct
        import tempfile

        import numpy as np
        import torch
        from truestar import models

        V, D, I, H = 32, 8, 16, 2
        rng = np.random.default_rng(0)

        def s(x):
            b = x.encode()
            return struct.pack("<Q", len(b)) + b

        meta = [("general.architecture", 8, s("llama")), ("llama.block_count", 4, struct.pack("<I", 1)),
                ("llama.embedding_length", 4, struct.pack("<I", D)),
                ("llama.feed_forward_length", 4, struct.pack("<I", I)),
                ("llama.attention.head_count", 4, struct.pack("<I", H)),
                ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6))]
        shapes = {"token_embd.weight": (V, D), "output_norm.weight": (D,), "output.weight": (V, D),
                  "blk.0.attn_norm.weight": (D,), "blk.0.ffn_norm.weight": (D,),
                  "blk.0.attn_q.weight": (D, D), "blk.0.attn_k.weight": (D, D), "blk.0.attn_v.weight": (D, D),
                  "blk.0.attn_output.weight": (D, D), "blk.0.ffn_gate.weight": (I, D),
                  "blk.0.ffn_up.weight": (I, D), "blk.0.ffn_down.weight": (D, I)}
        head = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), len(meta))
        for key, vt, val in meta:
            head += s(key) + struct.pack("<I", vt) + val
        data, off = b"", 0
        for name, shp in shapes.items():
            arr = (rng.standard_normal(shp) * 0.2).astype(np.float32)
            head += s(name) + struct.pack("<I", len(shp)) + struct.pack(f"<{len(shp)}Q", *reversed(shp))
            head += struct.pack("<IQ", 0, len(data))
            data += arr.tobytes() + b"\\0" * (-len(arr.tobytes()) % 32)
        head += b"\\0" * (-len(head) % 32)
        path = os.path.join(tempfile.mkdtemp(), "tiny.gguf")
        with open(path, "wb") as f:
            f.write(head + data)
        lm = models.from_gguf(path)
        assert lm.info.family == "llama" and lm.model.dtype == "f32"
        assert lm(torch.arange(6).reshape(1, 6)).shape == (1, 6, V)
    """
    t0 = time.perf_counter()
    raw, tensors, report = gguf_state_dict(path, check=check)
    if dtype is None:
        stored = [s for s in report["types"]]
        dtype = _float_default(stored)
    cfg = decoder_config(raw)
    ck = _Memory(tensors, os.fspath(path), [os.fspath(path)])
    lm = _build(cfg, ck, dtype, executor, t0, None, check=False)
    _finish(lm, report, "gguf", check)
    return lm


def _finish(lm, report: Dict[str, Any], fmt: str, check: bool) -> None:
    info = lm.info
    info.imported = {"format": fmt, **{k: v for k, v in report.items() if k != "dequantized"},
                     "dequantized": len(report.get("dequantized", ()))}
    if check and report.get("sha256"):
        info.load_check = {"files": {info.source: report["sha256"]}, "nonfinite": []}


# --------------------------------------------------------------------------- MLX


class _Mixed:
    """A safetensors checkpoint with its quantized layers replaced by dequantized float64 tensors: float tensors
    stay the reader's own (memory mapped and checked in float64 by the loader)."""

    def __init__(self, ck, replaced: Dict[str, torch.Tensor], drop):
        self.ck = ck
        self.files = ck.files
        self.source = ck.source
        self.index_metadata = getattr(ck, "index_metadata", {})
        self.ignored: List[str] = []
        self.held = {k: _Held(v) for k, v in replaced.items()}
        self._names = [n for n in ck.names() if n not in drop and n not in self.held] + list(self.held)

    def names(self):
        return list(self._names)

    def __getitem__(self, k):
        return self.held[k] if k in self.held else self.ck[k]


def mlx_state_dict(path: str, *, check: bool = True, rounding: str = "exact"):
    """An MLX folder as a Hugging Face config dictionary and a checkpoint for the loader.

    Args:
        path: the folder ``mlx_lm`` wrote (config.json and safetensors or one .npz), or its .npz or
            .safetensors file directly when config.json sits next to it.
        check: keyword, refuse NaN and infinity in a dequantized tensor (TS1982), default True; float
            tensors read from safetensors get the loader's own float64 check.
        rounding: keyword, how affine layers are dequantized: "exact" (default, the formula's value) or "mlx"
            (the values ``mlx.core.dequantize`` returns, rounded in the scales' dtype; see
            ``truestar.interop.mlxckpt.dequantize_affine``). The floating point modes are exact either way.
    Returns:
        (config, checkpoint, report): the config.json dictionary without its quantization entries, the
        checkpoint object the loader reads, and a dict with "quantization", "dequantized" (layer weights
        rebuilt from codes, scales and biases), "files" and "npz" (True when the weights came from an .npz).
    Raises:
        TS2343 (ModelLoadError): a quantization mode, width or group size that is not read (affine 1 to 8 bit;
            mxfp4, mxfp8, nvfp4 at their own sizes; no nvfp4 global scale).
        TS2346 (ModelLoadError): a floating point mode's scale code has no value.
        TS2344 (ModelLoadError): no config.json or weights, an archive that needs pickle, or a quantized
            layer without its scales, biases or a matching quantization setting (every problem listed).
        TS1982 (ModelLoadError): a dequantized tensor holds NaN or infinity.
    """
    from ..interop import mlxckpt as mx
    from ..interop import safetensors_np as stnp

    path = os.fspath(path)
    folder = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    if not os.path.exists(path):
        raise ModelLoadError(mx.CODE_FOLDER, f"{path} does not exist", [],
                             "pass the local folder mlx_lm.convert wrote; nothing is downloaded")
    raw, _ = mx.read_config(folder)
    npz = None
    if os.path.isfile(path) and path.endswith(".npz"):
        npz = path
    elif os.path.isdir(path) and not any(n.endswith(".safetensors") for n in os.listdir(path)):
        found = sorted(n for n in os.listdir(path) if n.endswith(".npz"))
        if len(found) != 1:
            raise ModelLoadError(mx.CODE_FOLDER, f"{path}: no .safetensors weights and {len(found)} .npz files",
                                 found, "point at the folder mlx_lm.convert wrote, or at one weights file")
        npz = os.path.join(path, found[0])
    nonfinite: List[str] = []
    if npz is not None:
        arrays = mx.read_npz(npz)
        if check:
            for name, arr in arrays.items():
                _finite(name, arr, nonfinite)
        base = _Memory({k: _torch(v) for k, v in arrays.items()}, npz, [npz])
        getter = {k: (lambda a=a: a) for k, a in arrays.items()}
        stored = {k: {np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}.get(a.dtype, "") for k, a in arrays.items()}
    else:
        base = stnp.open_checkpoint(path)
        getter = {k: (lambda k=k: base[k].numpy()) for k in base.names()}
        stored = {k: str(base[k].dtype) for k in base.names()}
    names = set(base.names())
    problems: List[str] = []
    replaced: Dict[str, torch.Tensor] = {}
    drop = set()
    modes = set()
    for sname in sorted(n for n in names if n.endswith(".scales")):
        mod = sname[: -len(".scales")]
        wname, bname = mod + ".weight", mod + ".biases"
        q = mx.quant_setting(raw, mod)
        if q is None:
            problems.append(f"{mod}: has scales but config.json gives it no quantization setting")
            continue
        modes.add((q["mode"], q["bits"], q["group_size"]))
        affine = q["mode"] == "affine"
        if not affine and q["mode"] not in mx.FP_MODES:
            raise ModelLoadError(mx.CODE_QUANT, f"{folder}: {mod} is quantized in mode {q['mode']!r}; affine, "
                                 f"{', '.join(mx.FP_MODES)} are read", [f"{mod}: {q['mode']}"], mx.QUANT_FIX)
        if affine and q["bits"] not in mx.BITS:
            raise ModelLoadError(mx.CODE_QUANT, f"{folder}: {mod} uses {q['bits']} bit codes; widths "
                                 f"{', '.join(map(str, mx.BITS))} are read", [f"{mod}: bits={q['bits']}"], mx.QUANT_FIX)
        extra = [n for n in names if n.startswith(mod + ".") and "global_scale" in n[len(mod) + 1:]]
        if extra:
            raise ModelLoadError(mx.CODE_QUANT, f"{folder}: {mod} has a global scale ({', '.join(sorted(extra))}); "
                                 "nvfp4 layers with a global scale are not read", sorted(extra), mx.QUANT_FIX)
        need = (wname, bname) if affine else (wname,)
        if any(n not in names for n in need):
            problems.append(f"{mod}: needs {', '.join((wname, sname) + need[1:])}; "
                            f"{', '.join(n for n in need if n not in names)} missing")
            continue
        words = getter[wname]()
        if words.dtype != np.uint32:
            problems.append(f"{wname}: stored as {words.dtype}, packed codes are uint32")
            continue
        scales = getter[sname]()
        try:
            if affine:
                w = mx.dequantize_affine(words, scales, getter[bname](), q["group_size"], q["bits"],
                                         rounding=rounding, scale_dtype=stored.get(sname, ""))
            else:
                w = mx.dequantize_fp(words, scales, q["mode"], q["group_size"], q["bits"])
        except ModelLoadError:
            raise
        except ValueError as e:
            problems.append(f"{mod}: {e} (group_size {q['group_size']}, bits {q['bits']})")
            continue
        if check:
            _finite(wname, w, nonfinite)
        replaced[wname] = torch.from_numpy(w)
        drop.update((sname, bname))
    if problems:
        raise ModelLoadError(mx.CODE_FOLDER, f"{folder}: {len(problems)} quantized layer(s) cannot be read:",
                             problems, mx.QUANT_FIX)
    if nonfinite:
        from ..interop.safeload import CODE_NONFINITE
        raise ModelLoadError(CODE_NONFINITE, f"{folder} holds NaN or infinity in {len(nonfinite)} "
                             "tensor(s) (nothing was loaded):", nonfinite, "use a checkpoint with finite weights")
    hf = {k: v for k, v in raw.items() if k not in ("quantization",)}
    qc = hf.get("quantization_config")
    if isinstance(qc, dict) and "bits" in qc and "group_size" in qc:
        del hf["quantization_config"]
    ck = _Mixed(base, replaced, drop)
    report = {"quantization": sorted(f"{m} {b} bit, groups of {g}" for m, b, g in modes),
              "dequantized": sorted(replaced), "files": [getattr(f, "path", f) for f in base.files],
              "npz": npz is not None, "rounding": rounding}
    return hf, ck, report


def from_mlx(path: str, *, dtype: Optional[str] = None, executor=None, check: bool = True, rounding: str = "exact"):
    """Build the native model of an MLX folder (``mlx_lm.convert`` output, quantized or not).

    Affine quantized layers (1, 2, 3, 4, 5, 6 or 8 bit codes) and mxfp4, mxfp8 and nvfp4 layers are dequantized
    to float64 first (``truestar.interop.mlxckpt.dequantize_affine``, ``dequantize_fp``); float tensors are read
    as stored. The model is built by
    the loader of ``from_pretrained``, so it equals, bit for bit, ``from_pretrained`` on a folder holding the
    same Hugging Face tensors (docs/IMPORT.md).

    Args:
        path: the folder (config.json plus safetensors or one .npz), or one weights file next to config.json.
        dtype: keyword, "f64", "f32", "bf16" or "f16"; default None: f64 when every float tensor is F64,
            else f32.
        executor: keyword, where the compiled programs run; default None, the float64 reference interpreter.
        check: keyword, the float64 check of the loader on the float tensors and NaN and infinity refused in
            dequantized ones, default True.
        rounding: keyword, "exact" (default) or "mlx": affine layers take the values ``mlx.core.dequantize``
            returns (see ``mlx_state_dict``).
    Returns:
        a PretrainedLM; ``lm.info.findings()`` lists TS2345 when weights were dequantized.
    Raises:
        TS2343, TS2344, TS2346, TS1982 (ModelLoadError): see ``mlx_state_dict``.
        TS1390, TS1391 (ModelLoadError): the model_type or a setting has no native implementation.
        TS1392, TS1393, TS1394 (ModelLoadError): the tensors do not fit the native model.
        ValueError: ``dtype`` is not one of the four names.
    """
    t0 = time.perf_counter()
    raw, ck, report = mlx_state_dict(path, check=check, rounding=rounding)
    cfg = decoder_config(raw)
    if dtype is None:
        stored = [ck[n].dtype for n in ck.names() if n not in report["dequantized"]
                  and str(ck[n].dtype).startswith(("F", "BF"))]
        dtype = _float_default(stored)
    lm = _build(cfg, ck, dtype, executor, t0, None, check=check and not report["npz"])
    _finish(lm, report, "mlx", False)
    return lm


# --------------------------------------------------------------------------- writing the native folder


def import_to_folder(fmt: str, path: str, out: str, *, dtype: Optional[str] = None,
                     check: bool = True, rounding: str = "exact") -> Dict[str, Any]:
    """Import a GGUF file or MLX folder and write the folder ``from_pretrained`` reads (config.json and
    model.safetensors), after building the native model from it once to prove it loads.

    Tensors stored as F64, F32, F16 or BF16 are written as stored. Dequantized tensors are written as F64 when
    ``dtype`` is "f64", else as F32 (the float32 rounding of the exact value, the value the format's own
    float32 formula gives). ``from_pretrained(out, dtype=d)`` then builds the same model, bit for bit, as
    ``from_gguf(path, dtype=d)`` or ``from_mlx(path, dtype=d)`` for d in f64 and f32 (and for bf16 and f16 too
    when nothing was dequantized).

    Args:
        fmt: "gguf" or "mlx".
        path: the source file or folder.
        out: the folder to write (created; existing config.json and model.safetensors are replaced).
        dtype: keyword, the dtype of the check build and of dequantized tensors as above; default None.
        check: keyword, as for ``from_gguf`` and ``from_mlx``, default True.
        rounding: keyword, as for ``from_mlx`` (MLX affine layers only), default "exact".
    Returns:
        a dict: "format", "source", "out", "family", "dtype", "tensors", "dequantized", "sha256" of the written
        model.safetensors, "findings".
    Raises:
        ValueError: ``fmt`` is not "gguf" or "mlx".
        the errors of ``from_gguf`` and ``from_mlx``.
    """
    from ..interop.safetensors import save_file

    if fmt == "gguf":
        raw, tensors, report = gguf_state_dict(path, check=check)
        lm = from_gguf(path, dtype=dtype, check=check)
        deq = set(report["dequantized"])
    elif fmt == "mlx":
        raw, ck, report = mlx_state_dict(path, check=check, rounding=rounding)
        tensors = {n: ck[n].torch() for n in ck.names()}
        lm = from_mlx(path, dtype=dtype, check=check, rounding=rounding)
        deq = set(report["dequantized"])
    else:
        raise ValueError(f"[TS021] fmt must be 'gguf' or 'mlx', got {fmt!r}")
    keep64 = lm.model.dtype == "f64"
    outd = {}
    for n, t in tensors.items():
        if n in deq and not keep64:
            t = t.to(torch.float32)
        outd[n] = t.contiguous()
    os.makedirs(out, exist_ok=True)
    raw = dict(raw)
    raw["torch_dtype"] = {"f64": "float64", "f32": "float32", "bf16": "bfloat16", "f16": "float16"}[lm.model.dtype]
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, sort_keys=True)
    st = os.path.join(out, "model.safetensors")
    save_file(outd, st, metadata={"format": "pt", "truestar_import": fmt})   # "pt": transformers reads it too
    return {"format": fmt, "source": os.fspath(path), "out": os.fspath(out), "family": lm.info.family,
            "dtype": lm.model.dtype, "tensors": len(outd), "dequantized": len(deq), "sha256": _sha256(st),
            "findings": lm.info.findings()}


def cli(a) -> int:
    """``truestar import gguf|mlx PATH [-o OUT] [--dtype D] [--format text|agent]``.

    Args:
        a: the parsed arguments (``fmt``, ``path``, ``out``, ``dtype``, ``no_check``, ``format``).
    Returns:
        0 when the import worked, 1 when it was refused (the TS code is printed).
    """
    from ..codes import CodedError
    try:
        if a.out:
            doc = import_to_folder(a.fmt, a.path, a.out, dtype=a.dtype, check=not a.no_check,
                                   rounding=getattr(a, "rounding", "exact"))
        else:
            if a.fmt == "gguf":
                lm = from_gguf(a.path, dtype=a.dtype, check=not a.no_check)
            else:
                lm = from_mlx(a.path, dtype=a.dtype, check=not a.no_check, rounding=getattr(a, "rounding", "exact"))
            doc = {"format": a.fmt, "source": a.path, "out": None, "family": lm.info.family, "dtype": lm.model.dtype,
                   "tensors": lm.info.tensors, "dequantized": lm.info.imported.get("dequantized", 0),
                   "findings": lm.info.findings()}
    except Exception as e:
        # CodedError is a mixin, not an exception class: naming it in the except tuple raised
        # TypeError for every refused import, a traceback instead of the TS code (found by the
        # 0.6 doc shell checks, docs/IMPORT.md)
        if not isinstance(e, (ModelLoadError, CodedError)):
            raise
        code = getattr(e, "code", None) or "TS2340"
        if a.format == "agent":
            print(json.dumps({"ok": False, "code": code, "message": str(e)}, indent=2))
        else:
            print(f"truestar import: {e}")
        return 1
    if a.format == "agent":
        print(json.dumps({"ok": True, **doc}, indent=2, default=str))
    else:
        print(f"imported {doc['format']} {doc['source']}: native {doc['family']} model in {doc['dtype']}, "
              f"{doc['tensors']} tensors, {doc['dequantized']} dequantized")
        for f in doc["findings"]:
            print(f"  {f['code']} {f['severity']}: {f['message']}")
        if doc.get("out"):
            print(f"wrote {doc['out']} (config.json, model.safetensors sha256 {doc['sha256']}); load it with "
                  f"truestar.models.from_pretrained")
    return 0


def add_parser(sub) -> None:
    """Add ``truestar import`` to the command line parser.

    Args:
        sub: the subparsers object of the ``truestar`` parser.
    """
    p = sub.add_parser("import", help="import a GGUF file (llama.cpp, Ollama) or an MLX folder as a native model "
                       "(one way; docs/IMPORT.md)")
    p.add_argument("fmt", choices=("gguf", "mlx"), help="the source format")
    p.add_argument("path", help="the .gguf file, or the MLX folder (config.json and safetensors or .npz)")
    p.add_argument("-o", "--out", default=None,
                   help="write the folder truestar.models.from_pretrained reads (config.json, model.safetensors)")
    p.add_argument("--dtype", choices=("f64", "f32", "bf16", "f16"), default=None,
                   help="dtype of the native model (default: f64 when every tensor is F64, else f32); f64 keeps "
                        "the exact dequantized values")
    p.add_argument("--rounding", choices=("exact", "mlx"), default="exact",
                   help="MLX affine layers: exact (default) or mlx, the values mlx.core.dequantize returns")
    p.add_argument("--no-check", action="store_true", help="skip the NaN and infinity refusal and the float64 "
                   "load check")
    p.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a summary for people; agent: one JSON document on stdout")
