"""truestar.models: Hugging Face decoder checkpoints built natively (docs/MODELS.md).

    from truestar import models
    lm = models.from_pretrained("path/to/folder")       # config.json + safetensors (one file or shards)
    logits = lm(ids)                                     # a compiled native function, no torch.export
    logits = lm(ids, mask=attention_mask)                # a padded batch
    out = lm.generate(ids, 16)                           # greedy, through the KV cache
    lm = models.from_hf(hf_model)                        # a transformers model already in memory
    lm = models.from_gguf("model.Q4_K_M.gguf")          # a llama.cpp / Ollama file, one way (docs/IMPORT.md)
    lm = models.from_mlx("path/to/mlx_folder")           # an mlx_lm folder, one way (docs/IMPORT.md)

Families: Llama (incl. Llama 3 rope scaling), Mistral, Qwen2, Qwen3, Phi 3 (incl. LongRoPE), Gemma 2,
Gemma 3 (text, and the text model of a multimodal folder), and the mixture of experts families
Mixtral, Qwen2 MoE, Qwen3 MoE, OLMoE, DeepSeek V3. Rope scaling: linear, llama3, yarn, longrope.
Only local folders are read; nothing is downloaded (TS1397).
"""

from .config import (DENSE, FAMILIES, MOE, DecoderConfig, MLASpec, ModelLoadError, MoESpec, RopeSpec, decoder_config,
                     read_config)
from .decoder import (DecoderAttention, DecoderBlock, DecoderLM, DecoderMLP, DecoderNorm, Experts, LatentAttention,
                      RopeTable, RotateHalf, ScoreAttention, SparseMoE, TreeLinear)
from .importers import from_gguf, from_mlx, import_to_folder
from .loader import LoadInfo, build_model, from_hf, from_pretrained, name_map
from .runner import PretrainedLM, check_mask, masked_functions, native_functions, positions

__all__ = ["DENSE", "FAMILIES", "MOE", "DecoderConfig", "MLASpec", "ModelLoadError", "MoESpec", "RopeSpec",
           "decoder_config", "read_config", "DecoderAttention", "DecoderBlock", "DecoderLM", "DecoderMLP",
           "DecoderNorm", "Experts", "LatentAttention", "RopeTable", "RotateHalf", "ScoreAttention", "SparseMoE", "TreeLinear",
           "LoadInfo", "build_model", "from_hf", "from_pretrained", "name_map", "from_gguf", "from_mlx",
           "import_to_folder", "PretrainedLM", "check_mask",
           "masked_functions", "native_functions", "positions"]


def __getattr__(name):
    from .._suggest import missing

    raise missing(__name__, name, __all__)
