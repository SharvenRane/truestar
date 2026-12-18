"""Small Hugging Face models built from config classes, with random weights. Nothing is downloaded.

Used by tests/test_hf_models.py and scripts/hf_coverage.py (docs/MODEL_COVERAGE.md). Each entry
builds the model from a ``transformers`` config constructed in code, wraps it so ``forward`` takes
tensors and returns a tuple of tensors (the logits or hidden states), and gives example inputs.

    from truestar.testing_hf import MODELS, build
    model, args = build("llama")

``transformers`` is optional for Truestar; importing this module without it raises ImportError.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn

import transformers  # noqa: F401  (ImportError here when transformers is not installed)

VOCAB = 96
SEQ = 6
IMAGE_GRID = (1, 4, 4)     # (frames, patch rows, patch columns) of the grid_lm image


class _Wrap(nn.Module):
    """``forward(*tensors) -> tuple of tensors``: the outputs Truestar compares."""

    def __init__(self, model: nn.Module, kind: str):
        super().__init__()
        self.model = model
        self.kind = kind

    def forward(self, x, pixels=None):
        if self.kind == "pixtral_lm":      # ids with image tokens, one full size image per row: the logits
            sizes = torch.tensor([[pixels.shape[-2], pixels.shape[-1]]], device=x.device).expand(x.shape[0], 2)
            return (self.model(input_ids=x, pixel_values=pixels, image_sizes=sizes, use_cache=False).logits,)
        if self.kind == "grid_lm":         # ids with image tokens, flattened patches of one IMAGE_GRID image per row
            grid = torch.tensor([IMAGE_GRID], device=x.device).expand(x.shape[0], 3)
            return (self.model(input_ids=x, pixel_values=pixels, image_grid_thw=grid, use_cache=False).logits,)
        if self.kind == "lm":
            return (self.model(input_ids=x, use_cache=False).logits,)
        if self.kind == "encoder_ids":
            return (self.model(input_ids=x).last_hidden_state,)
        if self.kind == "text_model":      # a decoder text model with no LM head: its hidden states
            return (self.model(input_ids=x, use_cache=False).last_hidden_state,)
        if self.kind == "vision":
            return (self.model(pixel_values=x).last_hidden_state,)
        if self.kind == "vision_pooled":   # hidden states and the attention pooling head
            out = self.model(pixel_values=x)
            return (out.last_hidden_state, out.pooler_output)
        if self.kind == "siglip2":         # patches flattened by the caller, every patch valid, a 4 x 4 grid
            b, ch, h, w = x.shape
            p = self.model.config.patch_size
            patches = x.reshape(b, ch, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, ch * p * p)
            mask = torch.ones(b, patches.shape[1], dtype=torch.long, device=x.device)
            shapes = torch.tensor([[h // p, w // p]], device=x.device).expand(b, 2)
            out = self.model(pixel_values=patches, pixel_attention_mask=mask, spatial_shapes=shapes)
            return (out.last_hidden_state, out.pooler_output)
        if self.kind == "pixtral":         # every image at the full size
            sizes = torch.tensor([[x.shape[-2], x.shape[-1]]], device=x.device).expand(x.shape[0], 2)
            return (self.model(pixel_values=x, image_sizes=sizes).last_hidden_state,)
        if self.kind == "text_pooled":     # CLIP text: hidden states and the end of text pooling
            # CLIP builds its causal mask with torch.full in the default dtype and fills it with the
            # minimum of the model's dtype, which overflows float32 for a float64 copy; the default
            # dtype follows the model's for the call (a Python setting, nothing in the graph)
            old = torch.get_default_dtype()
            torch.set_default_dtype(self.model.get_input_embeddings().weight.dtype)
            try:
                out = self.model(input_ids=x)
            finally:
                torch.set_default_dtype(old)
            return (out.last_hidden_state, out.pooler_output)
        if self.kind == "speech":          # Whisper: encoder on the features, decoder on fixed ids
            ids = torch.arange(4, device=x.device).expand(x.shape[0], 4)
            return (self.model(input_features=x, decoder_input_ids=ids, use_cache=False).last_hidden_state,)
        raise ValueError(f"internal error: unknown model kind {self.kind!r}")


def _ids(batch: int, seq: int = SEQ, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, seq), generator=g)


def _llama():
    c = transformers.LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                 attn_implementation="sdpa")
    return transformers.LlamaForCausalLM(c), "lm"


def _mistral():
    c = transformers.MistralConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                   sliding_window=4, attn_implementation="sdpa")
    return transformers.MistralForCausalLM(c), "lm"


def _qwen2():
    c = transformers.Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                 attn_implementation="sdpa")
    return transformers.Qwen2ForCausalLM(c), "lm"


def _gpt2():
    c = transformers.GPT2Config(vocab_size=VOCAB, n_embd=32, n_layer=2, n_head=4, n_positions=64,
                                attn_implementation="sdpa")
    return transformers.GPT2LMHeadModel(c), "lm"


def _bert():
    c = transformers.BertConfig(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                intermediate_size=64, max_position_embeddings=64, attn_implementation="sdpa")
    return transformers.BertModel(c, add_pooling_layer=False), "encoder_ids"


def _vit():
    c = transformers.ViTConfig(image_size=32, patch_size=8, num_channels=3, hidden_size=32, num_hidden_layers=2,
                               num_attention_heads=4, intermediate_size=64, attn_implementation="sdpa")
    return transformers.ViTModel(c, add_pooling_layer=False), "vision"


def _t5_encoder():
    c = transformers.T5Config(vocab_size=VOCAB, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4,
                              relative_attention_num_buckets=8, relative_attention_max_distance=16)
    return transformers.T5EncoderModel(c), "encoder_ids"


def _whisper():
    c = transformers.WhisperConfig(vocab_size=VOCAB, num_mel_bins=8, encoder_layers=2, decoder_layers=2,
                                   encoder_attention_heads=4, decoder_attention_heads=4, d_model=32,
                                   encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=8,
                                   max_target_positions=16, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                                   decoder_start_token_id=1, attn_implementation="sdpa")
    return transformers.WhisperModel(c), "speech"


def _clip_text():
    c = transformers.CLIPTextConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                    num_attention_heads=4, max_position_embeddings=16,
                                    attn_implementation="sdpa")
    return transformers.CLIPTextModel(c), "text_pooled"


def _clip_vision():
    c = transformers.CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, image_size=32, patch_size=8,
                                      attn_implementation="sdpa")
    return transformers.CLIPVisionModel(c), "vision"


def _deit():
    c = transformers.DeiTConfig(image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=64, attn_implementation="sdpa")
    return transformers.DeiTModel(c, add_pooling_layer=False), "vision"


def _swin():
    c = transformers.SwinConfig(image_size=32, patch_size=4, embed_dim=16, depths=[2, 2], num_heads=[2, 4],
                                window_size=4)
    return transformers.SwinModel(c, add_pooling_layer=False), "vision"


def _convnext():
    c = transformers.ConvNextConfig(num_stages=2, hidden_sizes=[16, 32], depths=[1, 1], image_size=32)
    return transformers.ConvNextModel(c), "vision"


def _mobilevit():
    c = transformers.MobileViTConfig(image_size=64, patch_size=2, hidden_sizes=[32, 40, 48],
                                     neck_hidden_sizes=[8, 16, 16, 24, 24, 32, 64], num_attention_heads=4)
    m = transformers.MobileViTModel(c, expand_output=True)
    # transformers 5 draws every BatchNorm scale from N(0, initializer_range = 0.02) (4.x kept torch's
    # ones). With running variance 1 in eval mode each of the 20 BatchNorms then shrinks the signal
    # about 50 times: the float64 output was about 1e-58, below float32's smallest subnormal, so any
    # float32 run returns zeros and a relative comparison measures nothing. Torch's default scale of 1
    # (a no op on 4.x) keeps the outputs where float32 represents them.
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            nn.init.ones_(mod.weight)
    return m, "vision"


def _mamba():
    c = transformers.MambaConfig(vocab_size=VOCAB, hidden_size=32, state_size=4, num_hidden_layers=2, expand=2,
                                 conv_kernel=4)
    return transformers.MambaForCausalLM(c), "lm"


# Image side per vision model (default 32)
IMAGE_SIZE = {"mobilevit": 64}

MODELS: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {
    "llama": _llama, "mistral": _mistral, "qwen2": _qwen2, "gpt2": _gpt2, "bert": _bert, "vit": _vit,
    "t5_encoder": _t5_encoder,
    # added with the op coverage work (2026-11-24, scripts/op_coverage.py)
    "whisper": _whisper, "clip_text": _clip_text, "clip_vision": _clip_vision, "deit": _deit, "swin": _swin,
    "convnext": _convnext, "mobilevit": _mobilevit, "mamba": _mamba,
}

# Models measured by scripts/op_coverage.py that are not yet in the tests (none today).
EXTRA_MODELS: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {}


# ----------------------------------------------------------------------------- 2025 to 2026 families
#
# Added with the coverage refresh (2026-11-24, docs/MODEL_COVERAGE.md "Current models"). These need a
# recent transformers (the sweep ran 5.24.0); on an older one a family whose model type is unknown
# is left out by ``available()``. Configs come from ``AutoConfig.for_model`` with the same small
# sizes for every family (vocab 96, width 32, 2 layers, 4 query and 2 KV heads of 8, MLP 64) plus
# the settings that make the family's new parts live at that size: a sliding window shorter than
# the sequence, one local and one global layer, soft capping, partial rotary, per layer embeddings,
# KV shared by the last layer.

_LM = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
           num_key_value_heads=2, head_dim=8, max_position_embeddings=64, tie_word_embeddings=False, pad_token_id=0,
           bos_token_id=1, eos_token_id=2)
_TWO = ["sliding_attention", "full_attention"]
# KV sharing needs a layer of the same type to share from: local, global, and a global that shares
_THREE = dict(num_hidden_layers=3, layer_types=["sliding_attention", "full_attention", "full_attention"],
              num_kv_shared_layers=1)


def _model_types():
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    return set(CONFIG_MAPPING_NAMES)


def _auto_lm(model_type: str, attn: str = "sdpa", experts: Optional[str] = None, **over):
    def make():
        from transformers import AutoConfig, AutoModelForCausalLM
        cfg = AutoConfig.for_model(model_type, **{**_LM, **over})
        # transformers before 5.0 has no experts implementations (its experts are per expert modules)
        kw = {"experts_implementation": experts} if experts and int(transformers.__version__.split(".")[0]) >= 5 else {}
        return AutoModelForCausalLM.from_config(cfg, attn_implementation=attn, **kw), "lm"
    make.model_type = model_type
    return make


def _auto_vision(model_type: str, cls: str, kind: str = "vision", min_transformers: int = 0, **over):
    def make():
        from transformers import AutoConfig
        base = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                    image_size=32, patch_size=8, num_channels=3)
        cfg = AutoConfig.for_model(model_type, **{**base, **over})
        return getattr(transformers, cls)._from_config(cfg, attn_implementation="sdpa"), kind
    make.model_type = model_type
    # Pixtral's 4.x forward takes a list of images with no batch ("Batching/padding not supported")
    make.min_transformers = min_transformers
    return make


def _convnextv2():
    c = transformers.ConvNextV2Config(num_stages=2, hidden_sizes=[16, 32], depths=[1, 1], image_size=32)
    return transformers.ConvNextV2Model(c), "vision"


_convnextv2.model_type = "convnextv2"


MODELS_2026: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {
    # Gemma 2: local and global layers, attention and final logit soft capping (eager attention:
    # SDPA has no soft cap), the query scale from query_pre_attn_scalar
    "gemma2": _auto_lm("gemma2", attn="eager", sliding_window=4, layer_types=_TWO, attn_logit_softcapping=50.0,
                       final_logit_softcapping=30.0, query_pre_attn_scalar=8),
    # Gemma 3: QK norm, local and global layers with their own RoPE bases
    "gemma3": _auto_lm("gemma3_text", sliding_window=4, layer_types=_TWO, final_logit_softcapping=30.0,
                       query_pre_attn_scalar=8),
    # Gemma 3n: AltUp, Laurel, per layer embeddings, KV shared by the last layer, Gaussian top k
    # activation sparsity in the first layer
    "gemma3n": _auto_lm("gemma3n_text", sliding_window=4, hidden_size_per_layer_input=8,
                        vocab_size_per_layer_input=VOCAB, altup_num_inputs=2, laurel_rank=4,
                        activation_sparsity_pattern=[0.95, 0.0, 0.0], intermediate_size=[64, 64, 64], **_THREE),
    # Gemma 4 (dense, E2B style): per layer embeddings, KV shared by the last layer, proportional
    # partial RoPE and a wider head on the global layer
    "gemma4": _auto_lm("gemma4_text", sliding_window=4, hidden_size_per_layer_input=8,
                       vocab_size_per_layer_input=VOCAB, per_layer_config={"01": {"head_dim": 16}, "02": {"head_dim": 16}},
                       final_logit_softcapping=30.0, **_THREE),
    "qwen3": _auto_lm("qwen3"),                                         # QK norm
    # Phi-4 mini is the phi3 model type with 3/4 of each head rotated
    "phi4_mini": _auto_lm("phi3", rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                                    "partial_rotary_factor": 0.75}),
    "smollm3": _auto_lm("smollm3", no_rope_layer_interval=2),           # every second layer without RoPE
    "olmo2": _auto_lm("olmo2"),                                         # norms after attention and MLP, QK norm
    "olmo3": _auto_lm("olmo3", sliding_window=4, layer_types=_TWO),
    "granite": _auto_lm("granite", embedding_multiplier=12.0, logits_scaling=8.0, residual_multiplier=0.22,
                        attention_multiplier=0.0625),
    "cohere2": _auto_lm("cohere2", sliding_window=4, layer_types=_TWO, logit_scale=0.5),  # parallel block
    "glm4": _auto_lm("glm4"),                                           # half rotary, sandwich norms
    "ernie4_5": _auto_lm("ernie4_5"),
    "exaone4": _auto_lm("exaone4", sliding_window=4, layer_types=_TWO),
    "seed_oss": _auto_lm("seed_oss"),
    "apertus": _auto_lm("apertus"),                                     # xIELU activation, QK norm
    "arcee": _auto_lm("arcee"),                                         # ReLU squared MLP
    "ministral3": _auto_lm("ministral3"),                               # YaRN with the Llama 4 query scale
    "hunyuan_dense": _auto_lm("hunyuan_v1_dense"),                      # QK norm
    "lfm2": _auto_lm("lfm2", layer_types=["conv", "full_attention"], block_auto_adjust_ff_dim=False,
                     block_ff_dim=64),                                  # gated short convolution blocks
    "bitnet": _auto_lm("bitnet"),                                       # ReLU squared, sub layer norms
    # vision encoders of 2025 to 2026 multimodal models
    "siglip_vision": _auto_vision("siglip_vision_model", "SiglipVisionModel", kind="vision_pooled"),
    "siglip2_vision": _auto_vision("siglip2_vision_model", "Siglip2VisionModel", kind="siglip2", num_patches=16),
    "dinov3_vit": _auto_vision("dinov3_vit", "DINOv3ViTModel", num_register_tokens=2, use_gated_mlp=True,
                               layerscale_value=0.1),
    "aimv2_vision": _auto_vision("aimv2_vision_model", "Aimv2VisionModel", kind="vision_pooled"),
    "smolvlm_vision": _auto_vision("smolvlm_vision", "SmolVLMVisionTransformer"),
    "pixtral_vision": _auto_vision("pixtral", "PixtralVisionModel", kind="pixtral", head_dim=8,
                                   min_transformers=5),
    "convnextv2": _convnextv2,                                          # global response norm
}


# Families of MODELS_2026 that do not import yet, with the measured reason (tests check they still
# fail the same way, so a fix shows up as a test to update)
KNOWN_GAPS_2026: Dict[str, str] = {}   # SigLIP2 and Pixtral vision import since 2026-11-25 (ir/importer_vision.py)

# Families that import only at a fixed batch, with the reason: their forward loops over the images in
# Python, so torch.export unrolls it per image and a symbolic batch has no loop count; the per image
# grid sizes come from a tensor built from constants (ir/importer_vision.py)
FIXED_BATCH_2026 = {
    "siglip2_vision": "the position embedding is resized per image in a Python loop over spatial_shapes",
    "pixtral_vision": "each image's patch grid is sliced in a Python loop over image_sizes",
    "qwen4_exp": "the QSA indexer loops over the batch rows and queries in Python (a traced import, fixed shapes)",
}


# Families that import only through the traced import (ir/trace_import.py): torch.export cannot trace
# them, so truestar.export (which needs torch.export) refuses them with the reason
TRACED_IMPORT_2026 = {
    "qwen4_exp": "the QSA indexer branches in Python on a count of visible keys per query; the traced import "
                 "takes it, truestar.export needs torch.export and refuses (named branch)",
}


# Families whose compiled program runs these ops on the float64 reference (measured 12-01, CPU on OVH and CUDA
# on the PC 5070 Ti):
# Qwen4 exp's traced import writes the selected token indices (int32) per query with slice and select
# scatters and checks each count with a require; neither executor has a kernel for those steps yet.
# The result is still checked against the reference on the first call.
FALLBACK_GAPS_2026 = {"qwen4_exp": ("require", "slice_scatter", "select_scatter")}
# (Mistral Large 4 with its vision tower had a require fallback, its image token count check, until it
# became an exact device step on 2026-12-16: a require of one bool, compiler/lower.py INT_RESULT_OPS.
# Kolibri 1.1's indexer (traced, hf525 12-03, CPU on OVH) had cast, flip and require fallbacks: its count
# checks and the flip of its visible mask became exact device steps on 2026-12-16, and its casts to
# float8_e4m3fn a kernel op the same day, rnd_float8_e4m3fn in kernel/ir.py, tests/test_float8_cast_kernel.py)


# Families whose modelling code does not import in a range of transformers releases, measured by
# reading each release's source: name -> (first release with the gap, first without it, reason).
VERSION_GAPS_2026 = {
    "smolvlm_vision": ((4, 0), (5, 23), "SmolVLMVisionEmbeddings loops over the batch in Python (4.x, which "
                                        "fixes the batch size) or gathers pos_ids[mask] with a boolean mask, a data "
                                        "dependent shape (5.0 to 5.22); 5.23 writes it as torch.where and imports"),
    "gemma3n": ((4, 0), (5, 0), "torch.export itself fails on the 4.x Gemma 3n text model (a fake tensor left in "
                                "the exported program's constants, model.model.layers.0)"),
}


# Families supported from a transformers release on: below it their modelling code takes a form
# Truestar does not import or compile without a fallback. Empty since 2026-11-30: gpt_oss, qwen3_next
# and siglip2_vision were floored at 5.0 / 5.24 on 11-29 and now pass on 4.57.6 and 5.0.0 too
# (legacy MoE layouts in truestar.moe.coverage, the traceable linear attention mask in ir.hf_masks,
# the empty slice_scatter rule). Entry form: "family": ((major, minor), "why").
FAMILY_FLOOR_2026: Dict[str, Tuple[Tuple[int, int], str]] = {}


def below_floor() -> Dict[str, str]:
    """The entries of FAMILY_FLOOR_2026 whose floor is above the installed transformers."""
    v = tuple(int(p) for p in transformers.__version__.split(".")[:2])
    return {k: why for k, (lo, why) in FAMILY_FLOOR_2026.items() if v < lo}


def version_gaps() -> Dict[str, str]:
    """The entries of VERSION_GAPS_2026 that apply to the installed transformers."""
    v = tuple(int(p) for p in transformers.__version__.split(".")[:2])
    return {k: why for k, (lo, hi, why) in VERSION_GAPS_2026.items() if lo <= v < hi}


def _dinov3_vit():
    model, kind = _auto_vision("dinov3_vit", "DINOv3ViTModel", num_register_tokens=2, use_gated_mlp=True,
                               layerscale_value=0.1)()
    model.embeddings.mask_token.requires_grad_(False)    # read only with bool_masked_pos, which is not given
    return model, kind


_dinov3_vit.model_type = "dinov3_vit"
MODELS_2026["dinov3_vit"] = _dinov3_vit


def _mamba2():
    c = transformers.Mamba2Config(vocab_size=VOCAB, hidden_size=32, state_size=4, num_hidden_layers=2, expand=2,
                                  conv_kernel=4, num_heads=8, head_dim=8, n_groups=1, chunk_size=4)
    return transformers.Mamba2ForCausalLM(c), "lm"


_mamba2.model_type = "mamba2"

def _glm5_next_text():
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.for_model("glm5_next_text", **{**_LM, "num_key_value_heads": 4, "head_dim": 0},
                               moe_intermediate_size=16, n_routed_experts=4, num_experts_per_tok=2, kv_lora_rank=8,
                               q_lora_rank=8, qk_rope_head_dim=0, qk_nope_head_dim=4, v_head_dim=8,
                               layer_types=["linear_attention", "indexed_attention"], mlp_layer_types=["dense", "sparse"],
                               index_topk=2, index_head_dim=8, index_n_heads=2, index_kpool=2, linear_head_dim=8,
                               linear_num_heads=4, hc_mult=2, hc_sinkhorn_iters=3)
    return AutoModel.from_config(cfg, experts_implementation="eager"), "text_model"


_glm5_next_text.model_type = "glm5_next_text"


def _qwen4_exp_text():
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model("qwen4_exp_text", vocab_size=VOCAB, hidden_size=32, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
                               pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
                               moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2,
                               layer_types=["linear_attention", "indexed_attention"], indexer_n_heads=2,
                               indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2)
    return AutoModelForCausalLM.from_config(cfg, experts_implementation="eager"), "lm"


_qwen4_exp_text.model_type = "qwen4_exp_text"

# Families Truestar refused by name until 2026-11-28 (truestar.ir.refusals, TS940 to TS942): mixture
# of experts layouts outside the plain one, Gated DeltaNet, Kimi Delta Attention and SSD inside MoE
# families. They import since the experts layouts of truestar.moe.coverage.layout (transposed,
# biases, own gate, no gate, Llama 4's dense experts) and the hf_linattn lowerings of their linear
# attention and SSD layers. HF's "eager" experts are the eager reference (its default grouped_mm has
# no float64 kernel). Small configs that build every layer kind of the family and make each
# window, chunk and group smaller than the 6 token input, so none of them is a no op.
_MOE = dict(num_experts=4, num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=16)
_KIMI = dict(experts="eager", num_hidden_layers=3, layer_types=["linear_attention", "full_attention", "linear_attention"],
             mlp_layer_types=["dense", "sparse", "sparse"], num_experts_per_tok=2, moe_intermediate_size=16,
             linear_head_dim=8, linear_num_heads=4, kv_lora_rank=8, qk_rope_head_dim=8, qk_nope_head_dim=8,
             v_head_dim=8, num_key_value_heads=4)
_NEMOTRON = dict(experts="eager", layers_block_type=["linear_attention", "moe", "full_attention", "mlp"],
                 num_hidden_layers=4, num_experts_per_tok=2, moe_intermediate_size=16,
                 moe_shared_expert_intermediate_size=16, mamba_num_heads=8, mamba_head_dim=8, n_groups=1,
                 ssm_state_size=4, chunk_size=4)
IMPORTED_2026: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {
    # transposed experts with biases, interleaved gate and up, clamped SwiGLU; attention sinks
    "gpt_oss": _auto_lm("gpt_oss", attn="eager", experts="eager", sliding_window=4, layer_types=_TWO,
                        num_local_experts=4, num_experts_per_tok=2),
    # Gated DeltaNet and full attention layers, routed experts with a gated shared expert
    "qwen3_next": _auto_lm("qwen3_next", experts="eager", layer_types=["linear_attention", "full_attention"],
                           **_MOE),
    # a chunked RoPE layer (chunk 4) with a dense MLP, a NoPE layer with the temperature (floor scale
    # 2, so it varies inside the input) and a MoE layer, and a chunked MoE layer
    "llama4_text": _auto_lm("llama4_text", num_hidden_layers=3, num_local_experts=4, num_experts_per_tok=1,
                            intermediate_size_mlp=64, moe_layers=[1, 2], no_rope_layers=[1, 0, 1],
                            attention_chunk_size=4, floor_scale=2),
    "llama4_text_top2": _auto_lm("llama4_text", num_local_experts=4, num_experts_per_tok=2, intermediate_size_mlp=64,
                                 use_qk_norm=False, attention_chunk_size=4),
    # Kimi Delta Attention (per channel decay) around an MLA layer without RoPE
    "kimi_linear": _auto_lm("kimi_linear", num_local_experts=4, **_KIMI),
    # DeepSeek Sparse Attention (cover4, 2026-11-29): the indexer keeps the 4 best of the keys per
    # query, a top k the verdict adjudicates as a route; MLA and routed experts as DeepSeek V3
    "deepseek_v32": _auto_lm("deepseek_v32", experts="eager", n_routed_experts=4, num_experts_per_tok=2,
                             moe_intermediate_size=16, first_k_dense_replace=1, kv_lora_rank=8, q_lora_rank=8,
                             qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_group=1, topk_group=1,
                             num_key_value_heads=4, index_n_heads=2, index_head_dim=16, index_topk=4),
    "glm_moe_dsa": _auto_lm("glm_moe_dsa", experts="eager", n_routed_experts=4, num_experts_per_tok=2,
                            moe_intermediate_size=16, first_k_dense_replace=1, kv_lora_rank=8, q_lora_rank=8,
                            qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_group=1, topk_group=1,
                            num_key_value_heads=4, index_n_heads=2, index_head_dim=16, index_topk=4),
    # group limited routing: 8 experts in 4 groups, the 2 best groups, then the top 2 experts in them
    "kimi_linear_groups": _auto_lm("kimi_linear", num_local_experts=8, n_group=4, topk_group=2, **_KIMI),
    # Mamba 2 SSD, ungated ReLU squared experts, attention and MLP blocks
    "nemotron_h": _auto_lm("nemotron_h", n_routed_experts=4, **_NEMOTRON),
    # the experts run in a latent space of width 8; group limited routing
    "nemotron_h_latent": _auto_lm("nemotron_h", n_routed_experts=8, n_group=4, topk_group=2, moe_latent_size=8,
                                  **_NEMOTRON),
    # DeepSeek V4 (import03, 12-01): one heavily compressed and one compressed sparse attention layer
    # (every 4th and every 2nd token pooled), a hash routed and a top k routed MoE layer, 2 hyper
    # connection streams (3 Sinkhorn steps: at the default 20 the 1625 node program's CPU float32
    # compile went over 8 GB on OVH, 12-01), 2 output groups. The lightning indexer keeps the 2 best of the 3 pooled
    # entries the last query sees, so the 6 token input crosses the top k boundary (adjudicated like
    # the DSA indexers, ir/refusals.py SPARSE_ADJUDICATED).
    "deepseek_v4": _auto_lm("deepseek_v4", attn="eager", experts="eager", num_key_value_heads=1, intermediate_size=16,
                            moe_intermediate_size=16, n_routed_experts=4, num_experts_per_tok=2, q_lora_rank=8,
                            o_groups=2, o_lora_rank=8, hc_mult=2, hc_sinkhorn_iters=3, sliding_window=4,
                            partial_rotary_factor=0.5,
                            layer_types=["heavily_compressed_attention", "compressed_sparse_attention"],
                            mlp_layer_types=["hash_moe", "moe"],
                            compress_rates={"compressed_sparse_attention": 2, "heavily_compressed_attention": 4},
                            index_n_heads=2, index_head_dim=8, index_topk=2),
    # GLM 5 next's text model (its causal LM is the multimodal composite): one Kimi delta attention
    # layer, one DSA layer whose indexer scores pools of 2 keys and keeps the 2 best of 3 (the pool
    # mask is folded at import, ir/mask_fold.py), a dense and a routed MoE layer, no rotary part
    "glm5_next": _glm5_next_text,
    # Qwen4 exp: one Gated DeltaNet and one QSA layer, whose indexer loops over rows and queries in
    # Python with a nonzero per query; torch.export cannot trace it, the traced import records each
    # nonzero with its count checked (ir/trace_import.py). Its 2 best of 3 pooled blocks of 2 keys
    # cross the top k boundary at the last query.
    "qwen4_exp": _qwen4_exp_text,
}


# ----------------------------------------------------------------------------- transformers 5.25 refresh
#
# The families of the 2026-10 to 2026-12 window (hf525, 12-03): new in transformers 5.22 to 5.25, so
# ``available()`` leaves them out on an older release. Each config builds every layer kind of the
# family at the shared small sizes. Weights a family initializes to a constant (zero residual gates,
# unit per expert norms, zero routing biases) are drawn at random, so the parts they scale are live.

def _spread(model: nn.Module, suffixes: Tuple[str, ...], seed: int = 3, scale: float = 0.5) -> nn.Module:
    """Add ``scale`` times a standard normal draw to every parameter or buffer whose name ends with
    one of ``suffixes``."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, t in [*model.named_parameters(), *model.named_buffers()]:
            if t.is_floating_point() and name.endswith(suffixes):
                t.add_(scale * torch.randn(t.shape, generator=g, dtype=t.dtype))
    return model


def _ergo():
    # Amazon Ergo 1.0: a sliding window RoPE layer with the dense ReLU squared MLP, then a global NoPE
    # layer with the logit scale and the MoE (sigmoid top 2 of 4 with a routing bias, non gated ReLU
    # squared experts each followed by its own RMSNorm, a normed shared expert); sandwich norms and a
    # learned gate on every residual add, in float32 whatever the branch dtype
    make = _auto_lm("ergo", experts="eager", head_dim=None, sliding_window=4, global_attention_every_n_layers=2,
                    global_attention_scale=2.0, first_dense_intermediate_size=64, num_dense_blocks=1, num_experts=4,
                    num_experts_per_tok=2, moe_intermediate_size=16, shared_intermediate_size=16, rms_norm_eps=1e-6)
    model, kind = make()
    return _spread(model, ("residual_gate.weight", "post_expert_norm.weight", "e_score_correction_bias")), kind


_ergo.model_type = "ergo"


def _beam():
    # Reflection Beam: a sliding and a global layer (NoPE, with the long context query scale), a dense
    # and a grouped routing MoE layer (8 experts in 4 groups, the 2 best groups), soft capped logits
    make = _auto_lm("beam", experts="eager", layer_types=_TWO, mlp_layer_types=["dense", "sparse"], sliding_window=4,
                    num_experts=8, num_experts_per_tok=2, n_group=4, topk_group=2, moe_intermediate_size=16)
    model, kind = make()
    return _spread(model, ("e_score_correction_bias",)), kind


_beam.model_type = "beam"


def _mistral_large4_text():
    # Mistral Large 4's text model: MLA with a DSA indexer (keeps 2 of the keys per query), two RoPE
    # layers and a NoPE layer, the second layer reusing the first's latent KV and its indexer's top k
    # (KV is shared between layers of the same kind only), learned YaRN frequency multipliers, a
    # dense and two routed MoE layers
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.for_model("mistral_large4_text", **{**_LM, "num_key_value_heads": 4, "num_hidden_layers": 3},
                               moe_intermediate_size=16, n_routed_experts=4, num_experts_per_tok=2, kv_lora_rank=8,
                               q_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8,
                               mlp_layer_types=["dense", "sparse", "sparse"], no_rope_layers=[1, 1, 0],
                               kv_source_layers=[0, 0, 2], indexer_types=["full", "shared", "full"], index_topk=2,
                               index_head_dim=8, index_n_heads=2)
    model = AutoModel.from_config(cfg, experts_implementation="eager")
    return _spread(model, ("e_score_correction_bias",)), "text_model"


_mistral_large4_text.model_type = "mistral_large4_text"


def _muse_spark_text():
    # Meta Muse Spark's text model: a sliding RoPE layer and a global NoPE layer (scaleless QK norm
    # times a fixed factor), a dense layer and a MoE layer whose experts run at a pooled width of 16,
    # gated residual adds
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.for_model("muse_spark_text", **_LM, layer_types=_TWO, sliding_window=4,
                               mlp_layer_types=["dense", "sparse"], num_local_experts=4, num_experts_per_tok=2,
                               moe_intermediate_size=16, moe_hidden_size=16)
    model = AutoModel.from_config(cfg, experts_implementation="eager")
    return _spread(model, ("residual_gate", "post_expert_norm.weight", "e_score_correction_bias")), "text_model"


_muse_spark_text.model_type = "muse_spark_text"


def _kolibri1_1():
    # Aleph Alpha Kolibri 1.1: a dense sliding layer, a MoE sliding layer and an indexed attention layer
    # (sinks, local keys and the top 2 of the pooled others) whose keys and values are rounded to NVFP4
    # in the forward pass; heads of 16 (one NVFP4 block)
    make = _auto_lm("kolibri1_1", experts="eager", head_dim=16, num_hidden_layers=3,
                    layer_types=["sliding_attention", "sliding_attention", "indexed_attention"], sliding_window=4,
                    mlp_only_layers=[0], mlp_only_intermediate_size=64, num_experts=4, num_experts_per_tok=2,
                    moe_intermediate_size=16, shared_expert_intermediate_size=16, index_layers=[2],
                    kv_source_layers=[0, 1, 2], index_topk=2, index_pool_size=4, index_compression=2,
                    index_num_heads=2, index_num_local_tokens=2, index_num_sink_tokens=1)
    model, kind = make()
    return _spread(model, ("e_score_correction_bias",)), kind


_kolibri1_1.model_type = "kolibri1_1"


def _mistral_large4_full():
    # Mistral Large 4 with its Pixtral vision tower: the text model above and the Pixtral vision
    # config of MODELS_2026; each image's 4 x 4 patch grid is merged 2 x 2 into 4 tokens. The
    # placeholder count check is a require.
    text = _mistral_large4_text()[0].config
    vision = MODELS_2026["pixtral_vision"]()[0].config
    cfg = transformers.MistralLarge4Config(text_config=text.to_dict(), vision_config=vision.to_dict(),
                                           image_token_index=10, spatial_merge_size=2)
    model = transformers.MistralLarge4ForConditionalGeneration._from_config(cfg, attn_implementation="sdpa",
                                                                           experts_implementation="eager")
    return _spread(model, ("e_score_correction_bias",)), "pixtral_lm"


_mistral_large4_full.model_type = "mistral_large4"


def _muse_spark_full():
    # Muse Spark with its vision and audio towers (the text model above): a 2 layer windowed vision
    # encoder on IMAGE_GRID patches of 4, merged 2 x 2; a 2 stage audio encoder (built, not called)
    text = _muse_spark_text()[0].config
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, patch_size=4,
                  pos_emb_height=4, pos_emb_width=4, max_position_embeddings=16, patch_temporal=2, merge_size=2)
    audio = dict(patch_sizes=[4, 2], hidden_sizes=[16, 32], depths=[1, 1], num_hidden_layers=2,
                 out_hidden_size=text.hidden_size)
    cfg = transformers.MuseSparkConfig(text_config=text.to_dict(), vision_config=vision, audio_config=audio,
                                       image_token_id=10, video_token_id=11, audio_token_id=12, out_hidden_size=128,
                                       projector_hidden_size=32)
    model = transformers.MuseSparkForConditionalGeneration._from_config(cfg, attn_implementation="sdpa",
                                                                       experts_implementation="eager")
    return _spread(model, ("residual_gate", "post_expert_norm.weight", "e_score_correction_bias")), "grid_lm"


_muse_spark_full.model_type = "muse_spark"

WINDOW_2026_12: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {
    "ergo": _ergo, "beam": _beam, "mistral_large4": _mistral_large4_text, "muse_spark": _muse_spark_text,
    "kolibri1_1": _kolibri1_1,
    "lfm3": _auto_lm("lfm3", num_hidden_layers=3, layer_types=["conv", "sliding_attention", "full_attention"],
                     sliding_window=4, conv_L_cache=3),   # short conv, sliding and partial rotary global attention
}
# tested with the families above (import, export, compile, training step)
IMPORTED_2026.update(WINDOW_2026_12)
# Kolibri 1.1's indexer loops over each row's document starts in Python (``unique().tolist()``):
# torch.export cannot trace it, the traced import records the loop with its reads checked
FIXED_BATCH_2026["kolibri1_1"] = "the indexer loops over each row's document starts in Python (a traced import)"
# Families whose CPU float32 compile does not finish, with the measured reason. Empty since 2026-12-06:
# Ergo's learned residual gates printed one 14k character numba line (numba went past 8 GB); the CPU
# backend now computes a long line's shared subexpressions into locals (kernel/cpu_backend._Gen.share)
CPU_COMPILE_GAPS_2026: Dict[str, str] = {}

# Families whose traced import reads tensor values into Python (host decisions, ir/trace_import.py): the
# result is a ProgramChain that checks each read after a run; truestar.ir.grad takes one Program
CHAIN_IMPORT_2026 = {"kolibri1_1": "the indexer's unique().tolist() of each row's document starts is a host "
                                   "decision, so the import is a ProgramChain; ir.grad takes one Program"}
TRACED_IMPORT_2026["kolibri1_1"] = ("the indexer loops over each row's document starts in Python; the traced import "
                                    "takes it, truestar.export needs torch.export and refuses (named branch)")

# The traced import entries above describe the modelling code of transformers 5.24 and 5.25 only. The
# models themselves changed in 5.26.0 (source diff of 5.25.1 against 5.26.0, read 2026-12-09; 5.27.0
# keeps the 5.26.0 indexers, adding only a **kwargs passthrough):
# * Kolibri 1.1: Kolibri1_1Indexer.query_groups (``for batch_idx in range(visible.shape[0]): for start in
#   starts[batch_idx].unique().tolist()``), select_pool and select_tokens are removed; forward selects with
#   ``select_compression_indices`` (a stable sort, masks and ``torch.searchsorted``) and the layer builds its
#   mask with ``build_attention_mask_from_topk``; ``_can_compile_fullgraph`` went from False to True.
# * Qwen4 exp: Qwen4ExpTextQSAIndexer.forward's ``for batch_idx in range(batch_size): for query_idx in
#   range(seq_length): ... torch.nonzero(...)`` is removed; it returns ``select_compression_indices(scores,
#   attention_mask, self.token_budget, group_size=group_size)`` over ``prepare_compression_groups``.
# torch.export takes both, so from 5.26 each imports as one Program with a symbolic batch and exports;
# measured CUDA fallbacks on 5.27.0 (L40S, 2026-12-09): Kolibri 1.1 its cast, Qwen4 exp none; since
# b86081444 (rnd_float8_e4m3fn) the cast lowers natively: no CPU or CUDA fallback is left (L40S, 2026-12-17). Entry
# form: "family": (the first (major, minor) release the entries no longer describe, the fallbacks from it on).
TRACED_UNTIL_2026: Dict[str, Tuple[Tuple[int, int], Tuple[str, ...]]] = {"kolibri1_1": ((5, 26), ()),
                                                                         "qwen4_exp": ((5, 26), ())}


def _apply_traced_until() -> None:
    v = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in transformers.__version__.split(".")[:2])
    for name, (since, fallbacks) in TRACED_UNTIL_2026.items():
        if v < since:
            continue
        for table in (FIXED_BATCH_2026, TRACED_IMPORT_2026, CHAIN_IMPORT_2026, FALLBACK_GAPS_2026):
            table.pop(name, None)
        if fallbacks:
            FALLBACK_GAPS_2026[name] = fallbacks


_apply_traced_until()

# Families Truestar refuses by name; empty since 2026-11-28 (the five above import). Kept so the
# sweep and the refusal test pick up a family added here.
REFUSED_2026: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {}

# Mamba 2 SSD and Gated DeltaNet families (pain row P60): refused by name (TS941, TS942) until
# 2026-11-24, now lowered to the verified linear_attention op (truestar.ir.hf_linattn) where the
# installed transformers has the module function the lowering replaces (5.x; on 4.48 they are still
# refused, with the reason). Small configs: chunk 4 so a 6 token sequence crosses chunk borders in
# transformers' own chunked form, 8 SSM heads of width 8, state 4, one SSD group.
LOWERED_2026: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {
    "mamba2": _mamba2,
    "falcon_h1": _auto_lm("falcon_h1"),
    # Qwen3.5: Gated DeltaNet with 2 key heads shared by 4 value heads of width 8; attention heads of 16
    # with half rotated (the real split is a quarter of 256), and the multimodal
    # rotary sections scaled to the head (the full size split [11, 11, 10] leaves width 8 heads with
    # empty sections, which no real checkpoint has)
    "qwen3_5": _auto_lm("qwen3_5_text", layer_types=["linear_attention", "full_attention"],
                        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
                        linear_value_head_dim=8, linear_conv_kernel_dim=4, head_dim=16,
                        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                                         "mrope_section": [2, 1, 1], "mrope_interleaved": True}),
    # Qwen3.5 MoE (17.6M downloads a month, hf_top_coverage): the same Gated DeltaNet and attention
    # layers as Qwen3.5 with routed experts
    "qwen3_5_moe": _auto_lm("qwen3_5_moe_text", experts="eager", layer_types=["linear_attention", "full_attention"],
                            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
                            linear_value_head_dim=8, linear_conv_kernel_dim=4, head_dim=16, num_experts=4,
                            num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
                            rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                             "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1],
                                             "mrope_interleaved": True}),
    "bamba": _auto_lm("bamba", attn_layer_indices=[1], mamba_n_heads=8, mamba_d_head=8, mamba_n_groups=1,
                      mamba_d_state=4, mamba_chunk_size=4, mamba_expand=2),
    "zamba2": _auto_lm("zamba2", layers_block_type=["mamba", "hybrid"], n_mamba_heads=8, mamba_d_state=4,
                       mamba_ngroups=1, chunk_size=4, mamba_expand=2, attention_head_dim=8, num_mem_blocks=1,
                       use_shared_attention_adapter=False, adapter_rank=4),
}
# Lowered families whose compiled CUDA program is refused, with the measured reason (the test checks
# they still fail loudly, so a fix shows up as a test to update)
LOWERED_CUDA_GAPS: Dict[str, str] = {
    # empty since 2026-11-30: falcon_h1 was here (TS1060, its state 1.2e-4 off float64 at per step decays
    # down to -193); the kernels now form the chunk's running sums in float64 (docs/LINEAR_ATTENTION.md
    # section 15), and its compiled CUDA program passes its first call check
}
# Lowered families whose compiled CUDA cached decode (truestar.ir.hf_cache) is refused although the
# forward program passes, with the measured reason (tests/test_hf_cache.py checks the loud refusal)
LOWERED_CUDA_DECODE_GAPS: Dict[str, str] = {
    # empty since 2026-12-01: falcon_h1 was here (falcon_h1_step:%mul_7, in_proj linear times mup_vector, a
    # float64 kernel checked at 1.25e-9 and 4.3e-7 off on CUDA). Its step program reads two float32 SSM
    # states larger than its float64 weights, so it was taken as a float32 program and every float64 value
    # became a float64 island; the program's own dtype now comes from its weights (compiler/lower.py
    # nominal_float), and a float64 contraction that is a real island computes in float64
}
LOWERED_CODES = {"mamba2": "TS942", "falcon_h1": "TS942", "qwen3_5": "TS941", "qwen3_5_moe": "TS941", "bamba": "TS942", "zamba2": "TS942"}


def lowered_families() -> Dict[str, Callable]:
    """The LOWERED_2026 families whose every linear and SSM layer the installed transformers lets
    truestar.ir.hf_linattn lower (so the import is not refused)."""
    from .ir.hf_linattn import lowerable
    from .ir.refusals import refusal_for
    out = {}
    for name, make in available(LOWERED_2026).items():
        torch.manual_seed(0)
        try:
            model, _ = make()
        except Exception:   # noqa: BLE001  (a config this transformers cannot build: not lowered here)
            continue
        from .moe.coverage import lowered as moe_lowered
        with moe_lowered(model):    # covered experts are swapped first, as in import_module
            mods = [(p, f"{type(m).__module__}.{type(m).__qualname__}") for p, m in model.named_modules()]
            ok = refusal_for(mods, lowerable(model)) is None   # the names import_module checks (refusals.check_module)
        if ok:
            out[name] = make
    return out


def _random_norms(model: nn.Module, seed: int = 1) -> nn.Module:
    """Every RMSNorm weight of ``model`` drawn at random (scale 0.2 around its initial value), so a
    zero centered norm (Qwen3 Next's ``x * (1 + w)``, initialized to w = 0) is not the plain one."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if "RMSNorm" in type(m).__name__ and isinstance(getattr(m, "weight", None), torch.Tensor):
                m.weight.add_(0.2 * torch.randn(m.weight.shape, generator=g, dtype=m.weight.dtype))
    return model


def _qwen3_next_decode():
    """Qwen3 Next for generation with a cache: the IMPORTED_2026 test config (a Gated DeltaNet layer
    of the real width, 16 key heads and 32 value heads of 128, kernel 4; a gated full attention layer
    with a quarter of its head rotated; routed experts with a gated shared expert) with random norm
    weights (its RMSNorm is zero centered)."""
    model, kind = IMPORTED_2026["qwen3_next"]()
    return _random_norms(model), kind


_qwen3_next_decode.model_type = "qwen3_next"

# Qwen3 Next at its real layer widths (Qwen/Qwen3-Next-80B-A3B config.json): hidden 2048, Gated
# DeltaNet 16 key heads and 32 value heads of 128 with a kernel 4 convolution, gated attention 16
# heads on 2 KV heads of head dim 256 with a quarter rotated, experts of width 512 and a gated
# shared expert of 512, 4 layers in the real 3 linear : 1 full pattern. Cut to fit a test box: 8
# routed experts (top 2; the real model has 512, top 10) and a vocabulary of 8192 (the real 151936
# would put 311M of the 4 layer model's parameters in the embedding and the head). Random weights.
QWEN3_NEXT_CLASS = dict(vocab_size=8192, hidden_size=2048, num_hidden_layers=4,
                        layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_key_heads=16,
                        linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
                        linear_conv_kernel_dim=4, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
                        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
                        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=512,
                        shared_expert_intermediate_size=512, intermediate_size=5120, decoder_sparse_step=1,
                        max_position_embeddings=4096, tie_word_embeddings=False, pad_token_id=0, bos_token_id=1,
                        eos_token_id=2)


def qwen3_next_class(**over):
    """A Qwen3 Next of the real layer widths (QWEN3_NEXT_CLASS), random weights (norms included), in
    float32. ``over`` changes config entries (``num_experts`` for a smaller box)."""
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(0)
    cfg = AutoConfig.for_model("qwen3_next", **{**QWEN3_NEXT_CLASS, **over})
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa", experts_implementation="eager")
    return _random_norms(model.eval())


# Families with linear or SSM layers whose generation with a cache truestar.ir.hf_cache covers
# beyond LOWERED_2026 (tests/test_hf_cache.py runs them with the lowered families).
CACHED_2026: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {"qwen3_next": _qwen3_next_decode}


def cached_families() -> Dict[str, Callable]:
    """The families tests/test_hf_cache.py decodes: lowered_families() plus the CACHED_2026 entries
    the installed transformers builds and imports (Qwen3 Next needs 5.24, FAMILY_FLOOR_2026)."""
    out = dict(lowered_families())
    low = below_floor()
    for name, make in available(CACHED_2026).items():
        if name not in low:
            out[name] = make
    return out


def build_cached(name: str, dtype: torch.dtype = torch.float32) -> nn.Module:
    """The causal LM of a cached_families() entry (CACHED_2026 first), eval mode, ``dtype``."""
    if name not in CACHED_2026:            # every other family exactly as build() makes it
        model, _ = build(name, batch=2)
        return model.model.to(dtype).eval()
    torch.manual_seed(0)
    model, _ = CACHED_2026[name]()
    return model.to(dtype).eval()


# Routed MoE families Truestar lowers (truestar.moe; before MoE support each was refused with TS940).
# 4 experts, top 2, unless the family's point needs more (DeepSeek's group limited routing). HF's
# "eager" experts (a loop over experts with index_add) are the eager reference: its default grouped_mm
# has no float64 kernel.
MOE_2026: Dict[str, Callable[[], Tuple[nn.Module, str]]] = {
    "mixtral": _auto_lm("mixtral", experts="eager", num_local_experts=4, num_experts_per_tok=2),
    "qwen3_moe": _auto_lm("qwen3_moe", experts="eager", **_MOE),
    "olmoe": _auto_lm("olmoe", experts="eager", num_experts=4, num_experts_per_tok=2),
    "deepseek_v3": _auto_lm("deepseek_v3", experts="eager", n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                            first_k_dense_replace=1, kv_lora_rank=8, q_lora_rank=8, qk_rope_head_dim=8,
                            qk_nope_head_dim=8, v_head_dim=8, n_group=1, topk_group=1, num_key_value_heads=4),
    # DeepSeek Sparse Attention (cover4, 2026-11-29): the indexer keeps the 4 best of the keys per
    # query, a top k the verdict adjudicates as a route; MLA and routed experts as DeepSeek V3
    "deepseek_v32": _auto_lm("deepseek_v32", experts="eager", n_routed_experts=4, num_experts_per_tok=2,
                             moe_intermediate_size=16, first_k_dense_replace=1, kv_lora_rank=8, q_lora_rank=8,
                             qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_group=1, topk_group=1,
                             num_key_value_heads=4, index_n_heads=2, index_head_dim=16, index_topk=4),
    "glm_moe_dsa": _auto_lm("glm_moe_dsa", experts="eager", n_routed_experts=4, num_experts_per_tok=2,
                            moe_intermediate_size=16, first_k_dense_replace=1, kv_lora_rank=8, q_lora_rank=8,
                            qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_group=1, topk_group=1,
                            num_key_value_heads=4, index_n_heads=2, index_head_dim=16, index_topk=4),
    # group limited routing: 8 experts in 4 groups, the 2 best groups, then the top 2 experts in them
    "deepseek_v3_groups": _auto_lm("deepseek_v3", experts="eager", n_routed_experts=8, num_experts_per_tok=2,
                                   moe_intermediate_size=16, first_k_dense_replace=1, kv_lora_rank=8,
                                   q_lora_rank=8, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_group=4, num_key_value_heads=4,
                                   topk_group=2),
}


# ----------------------------------------------------------------------------- family registry
#
# One place to add a family: a tiny config builder, the transformers model class and an input
# builder. tests/test_hf_families.py runs every registered family the installed transformers has:
# import, a CPU run checked against the float64 reference, and two runs compared bit for bit.


@dataclass(frozen=True)
class Family:
    """A Hugging Face family at a tiny size with random weights.

    ``config()`` returns the transformers config (built in code, nothing downloaded); ``model_class``
    is the name of the transformers class built from it; ``inputs(batch, seed)`` returns the forward
    tensors; ``kind`` is the ``_Wrap`` kind that turns the model output into a tuple of tensors;
    ``min_version`` is the oldest (major, minor) transformers release that has the family.
    ``builder()``, when set, builds the model and its kind instead (a builder of the tables above,
    which may set weights after construction); ``refusal`` is (code, names) when Truestar refuses the
    import by design: the error carries that code and its message names each of ``names``.
    """

    name: str
    config: Callable[[], object]
    model_class: str
    inputs: Callable[[int, int], Tuple[torch.Tensor, ...]]
    kind: str = "lm"
    min_version: Tuple[int, int] = (0, 0)
    model_kwargs: Dict[str, object] = field(default_factory=dict)
    builder: Optional[Callable[[], Tuple[nn.Module, str]]] = None
    refusal: Optional[Tuple[str, Tuple[str, ...]]] = None


FAMILIES: Dict[str, Family] = {}


def register_family(family: Family) -> Family:
    """Add ``family`` to FAMILIES and return it.

    Args:
        family: the Family to add; its name must not be registered yet.
    """
    if family.name in FAMILIES:
        raise ValueError(f"[TS023] family {family.name!r} is registered already")
    FAMILIES[family.name] = family
    return family


def transformers_version() -> Tuple[int, int]:
    """The installed transformers release as (major, minor)."""
    return tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in transformers.__version__.split(".")[:2])


def registered_families() -> Dict[str, Family]:
    """The FAMILIES entries the installed transformers can build: its release is at least the
    family's ``min_version`` and it has the ``model_class``."""
    v = transformers_version()
    return {k: f for k, f in FAMILIES.items() if v >= f.min_version and hasattr(transformers, f.model_class)}


def build_family(name: str, batch: int = 2, seed: int = 0, dtype: torch.dtype = torch.float32):
    """(wrapped model in eval mode, example args) for a FAMILIES entry.

    Args:
        name: the family name, a key of FAMILIES.
        batch: rows of the example inputs.
        seed: seeds the weights (``torch.manual_seed``) and the inputs.
        dtype: dtype of the model's floating point weights.
    """
    fam = FAMILIES[name]
    torch.manual_seed(seed)
    if fam.builder is not None:
        model, kind = fam.builder()
    else:
        cls = getattr(transformers, fam.model_class)
        model = cls._from_config(fam.config(), **{"attn_implementation": "sdpa", **fam.model_kwargs})
        kind = fam.kind
    return _Wrap(model, kind).eval().to(dtype), fam.inputs(batch, seed)


def _ids_input(batch: int, seed: int) -> Tuple[torch.Tensor, ...]:
    return (_ids(batch, seed=seed),)


def _image_input(batch: int, seed: int) -> Tuple[torch.Tensor, ...]:
    return example_inputs("vision", batch, seed)


_TINY_LM = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=64)

register_family(Family("llama", lambda: transformers.LlamaConfig(**_TINY_LM), "LlamaForCausalLM", _ids_input))
register_family(Family("qwen2", lambda: transformers.Qwen2Config(**_TINY_LM), "Qwen2ForCausalLM", _ids_input))
register_family(Family("gpt2", lambda: transformers.GPT2Config(vocab_size=VOCAB, n_embd=32, n_layer=2, n_head=4,
                                                               n_positions=64),
                       "GPT2LMHeadModel", _ids_input))
register_family(Family("bert", lambda: transformers.BertConfig(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=2,
                                                               num_attention_heads=4, intermediate_size=64,
                                                               max_position_embeddings=64),
                       "BertModel", _ids_input, kind="encoder_ids", model_kwargs={"add_pooling_layer": False}))
register_family(Family("vit", lambda: transformers.ViTConfig(image_size=32, patch_size=8, num_channels=3, hidden_size=32,
                                                             num_hidden_layers=2, num_attention_heads=4,
                                                             intermediate_size=64),
                       "ViTModel", _image_input, kind="vision", model_kwargs={"add_pooling_layer": False}))


def _built_family(name: str, builder: Callable[[], Tuple[nn.Module, str]], model_class: str,
                  inputs: Callable[[int, int], Tuple[torch.Tensor, ...]] = _ids_input, **kw) -> Family:
    """Register a family built by one of the builders above (the config is the built model's)."""
    return register_family(Family(name, lambda: builder()[0].config, model_class, inputs, builder=builder, **kw))


def _image_token_ids(batch: int, seed: int, first_free: int, n_image: int = 4, seq: int = 10) -> torch.Tensor:
    """Ids of tokens from ``first_free`` up, with ``n_image`` image tokens (id 10) from position 1."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(first_free, VOCAB, (batch, seq), generator=g)
    ids[:, 1:1 + n_image] = 10
    return ids


def _pixtral_lm_input(batch: int, seed: int) -> Tuple[torch.Tensor, ...]:
    # a 32 x 32 image in patches of 8 is a 4 x 4 grid, merged 2 x 2: 4 image tokens per row
    return _image_token_ids(batch, seed, 11), torch.randn(batch, 3, 32, 32, generator=torch.Generator().manual_seed(seed + 1))


def _grid_lm_input(batch: int, seed: int) -> Tuple[torch.Tensor, ...]:
    # one IMAGE_GRID image per row: 16 patches of 2 frames x 3 channels x 4 x 4, merged 2 x 2 into 4 tokens
    g = torch.Generator().manual_seed(seed + 1)
    return _image_token_ids(batch, seed, 13), torch.randn(batch * 16, 2 * 3 * 4 * 4, generator=g)


# the transformers 5.25 refresh (WINDOW_2026_12), with their measured gaps in the tables above
_built_family("ergo", _ergo, "ErgoForCausalLM")
_built_family("beam", _beam, "BeamForCausalLM")
_built_family("lfm3", WINDOW_2026_12["lfm3"], "Lfm3ForCausalLM")
_built_family("kolibri1_1", _kolibri1_1, "Kolibri1_1ForCausalLM")
_built_family("mistral_large4", _mistral_large4_text, "MistralLarge4TextModel", kind="text_model")
_built_family("mistral_large4_full", _mistral_large4_full, "MistralLarge4ForConditionalGeneration", _pixtral_lm_input,
              kind="pixtral_lm")
_built_family("muse_spark", _muse_spark_text, "MuseSparkTextModel", kind="text_model")
_built_family("muse_spark_full", _muse_spark_full, "MuseSparkForConditionalGeneration", _grid_lm_input, kind="grid_lm",
              refusal=("TS2162", ("aten.repeat_interleave.self_Tensor", "aten.unique_consecutive.default")))


def available(table) -> Dict[str, Callable]:
    """The entries of ``table`` whose model type this transformers knows."""
    known = _model_types()
    major = int(transformers.__version__.split(".")[0])
    return {k: v for k, v in table.items() if getattr(v, "model_type", None) in known
            and getattr(v, "min_transformers", 0) <= major}


def example_inputs(kind: str, batch: int, seed: int = 0, size: int = 32) -> Tuple[torch.Tensor, ...]:
    """Seeded inputs for a test model kind: images, mel features or token ids.

    Args:
        kind: the model kind.
        batch: the batch.
        seed: the seed.
        size: the image side.
    """
    g = torch.Generator().manual_seed(seed)
    if kind in ("vision", "vision_pooled", "siglip2", "pixtral"):
        return (torch.randn(batch, 3, size, size, generator=g),)
    if kind == "speech":   # [B, mel bins, 2 * max_source_positions]
        return (torch.randn(batch, 8, 16, generator=g),)
    return (_ids(batch, seed=seed),)


def build(name: str, batch: int = 2, seed: int = 0, dtype: torch.dtype = torch.float32):
    """(wrapped model in eval mode, example args). Weights come from ``torch.manual_seed(seed)``."""
    torch.manual_seed(seed)
    model, kind = {**MOE_2026, **IMPORTED_2026, **REFUSED_2026, **LOWERED_2026, **MODELS_2026, **EXTRA_MODELS, **MODELS}[name]()
    model = _Wrap(model, kind).eval().to(dtype)
    return model, example_inputs(kind, batch, seed, IMAGE_SIZE.get(name, 32))
