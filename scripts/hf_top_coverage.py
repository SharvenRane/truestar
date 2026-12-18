"""Coverage of the most downloaded Hugging Face architectures: each model type, a small config built
generically from its defaults (random weights, nothing downloaded), imported in float64 and compared
with PyTorch (bar 1e-10).

    bash tools/ovh_script.sh <ref> scripts/hf_top_coverage.py [--top 80] [--only a,b] [--kind lm|base]

The ranking is scripts/data/hf_top_types_2026-11-29.json: the model types of the 1000 most downloaded
transformers models on the Hub, by summed downloads. Prints one line per model type (ROWS type stage config detail),
each architecture in its own process under an address space cap; a type the installed transformers
does not know is "not in transformers", unless REMOTE lists it: then its Hub code (code and
config.json of one pinned revision, no weights) is built small and probed the same way (InternVL chat,
Moondream 2, DeepSeek OCR; the last on the transformers its code declares, REMOTE_TF, as its row
says). Run it on a Linux server (box L or OVH tsrun 8G), never on the PC.
"""
import copy
import json
import re
import sys
import time
import traceback
import warnings

import os

import torch

torch.set_num_threads(2)
try:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if hasattr(psutil, "IDLE_PRIORITY_CLASS") else 19)
except Exception:  # noqa: BLE001
    pass
warnings.filterwarnings("ignore")
TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "hf_top_types_2026-11-29.json")


def _transformers_version():
    """--tf VERSION: that transformers in its own directory (pip --target, kept between runs on the
    Linux box), first on sys.path, so the probe measures a transformers the box does not have."""
    if "--tf" not in sys.argv:
        return
    ver = sys.argv[sys.argv.index("--tf") + 1]
    target = os.path.join(os.environ.get("TRUESTAR_PYDEPS", "/srv/truestar/pydeps"), f"transformers-{ver}")
    if not os.path.isdir(os.path.join(target, "transformers")):
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", target, f"transformers=={ver}"],
                       check=True)
    sys.path.insert(0, target)
    os.environ["PYTHONPATH"] = target + os.pathsep + os.environ.get("PYTHONPATH", "")   # for the children


# packages the Hub code of the REMOTE rows imports (no torch, no transformers): installed once with
# --no-deps into their own directory, put last on sys.path so they never shadow the environment's
REMOTE_DEPS = ["einops", "timm", "addict", "easydict", "matplotlib", "contourpy", "cycler", "fonttools", "kiwisolver",
               "pyparsing", "python-dateutil", "six", "open_clip_torch", "ftfy", "wcwidth"]
# the import name of each REMOTE_DEPS package checked before installing (open_clip: C RADIO v2's code)
REMOTE_DEP_DIRS = ("einops", "timm", "open_clip", "ftfy")


def _remote_deps(install=False):
    target = os.path.join(os.environ.get("TRUESTAR_PYDEPS", "/srv/truestar/pydeps"), "remote-deps")
    if install and not all(os.path.isdir(os.path.join(target, m)) for m in REMOTE_DEP_DIRS):
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", target] + REMOTE_DEPS,
                       check=True)
    if os.path.isdir(target) and target not in sys.path:
        sys.path.append(target)
        os.environ["PYTHONPATH"] = os.environ.get("PYTHONPATH", "") + os.pathsep + target


_transformers_version()
_remote_deps()
import transformers  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM  # noqa: E402
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES  # noqa: E402

from truestar import ir  # noqa: E402
from truestar.moe import stable_topk  # noqa: E402  (torch's topk with the IR's documented tie rule)

transformers.logging.set_verbosity_error()

SMALL = dict(
    vocab_size=96, hidden_size=32, d_model=32, n_embd=32, embedding_size=32, dim=32, hidden_dim=64,
    num_hidden_layers=2, n_layer=2, num_layers=2, n_layers=2, encoder_layers=2, decoder_layers=2,
    num_decoder_layers=2, num_encoder_layers=2,
    num_attention_heads=4, n_head=4, num_heads=4, n_heads=4, encoder_attention_heads=4, decoder_attention_heads=4,
    num_key_value_heads=2, head_dim=8,
    intermediate_size=64, encoder_ffn_dim=64, decoder_ffn_dim=64, d_ff=64, d_kv=8, n_inner=64, ffn_dim=64,
    max_position_embeddings=64, n_positions=64, n_ctx=64, max_source_positions=8, max_target_positions=64,
    image_size=32, patch_size=8, num_channels=3, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    num_mel_bins=8, d_inner=64, d_head=8, d_embed=32, num_queries=8, projection_size=32, projection_dim=32,
    # MLA and DeepSeek MoE (DeepSeek V3, V3.2, GLM 5): latent and head widths that fit a width 32 model
    qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8, kv_lora_rank=8, q_lora_rank=8, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=16, n_group=1, topk_group=1, index_head_dim=8, index_n_heads=2,
    index_topk=4, num_experts=4, index_kpool=2,
    # multimodal token ids inside the small vocabulary
    mm_tokens_per_image=4, image_token_index=90, image_token_id=90, video_token_id=91, boi_token_index=92, eoi_token_index=93,
)
LIST = dict(hidden_sizes=[16, 32], depths=[1, 1], num_stages=2, embed_dim=16, strides=[4, 2],
            sr_ratios=[2, 1], patch_sizes=[7, 3], num_encoder_blocks=2, mlp_ratios=[2, 2])


def _shrunk(d):
    """Overrides that make a config dict small, nested sub configs (text_config, vision_config, ...)
    included, so a composite model is small in every part."""
    # a width the config turns off with 0 stays off (GLM 5 next: no rotary part in its DSA attention)
    over = {k: v for k, v in SMALL.items() if k in d and isinstance(d[k], (int, type(None))) and d[k] != 0}
    staged = isinstance(d.get("out_features"), list) or isinstance(d.get("out_indices"), list)
    # a config whose stage lists are checked against each other (Florence 2's DaViT: depths, embed_dim,
    # num_heads, num_groups) keeps their length; each stage gets the smallest consistent sizes
    tied = [k for k in ("depths", "embed_dim", "num_heads", "num_groups", "patch_size", "patch_stride",
                        "patch_padding", "patch_prenorm", "window_size") if isinstance(d.get(k), list)]
    if len(tied) >= 3:
        n = len(d[tied[0]])
        stage = {"depths": [1] * n, "embed_dim": [16 * 2 ** i for i in range(n)], "num_heads": [2] * n,
                 "num_groups": [2] * n}
        for k in tied:
            if k in stage and len(d[k]) == n:
                over[k] = stage[k]
        if "projection_dim" in d:
            over["projection_dim"] = stage["embed_dim"][-1]
        return _finish(d, over)
    for k, v in LIST.items():
        if k in d:
            if isinstance(d[k], (list, tuple)) and isinstance(v, list):
                if staged and len(d[k]) != len(v):   # a backbone a detector reads by stage: keep the stages
                    n = len(d[k])
                    v = [1] * n if k == "depths" else [8 * 2 ** i for i in range(n)] if k == "hidden_sizes" \
                        else list(d[k])
                over[k] = v
            elif isinstance(d[k], int) and isinstance(v, int) and not (staged and k == "num_stages"):
                over[k] = v
    if staged and "embedding_size" in over:
        over["embedding_size"] = 8
    stages = len(over["depths"]) if isinstance(over.get("depths"), list) else 2
    heads = [2] * stages if stages != 2 else [2, 4]     # one count per stage (a staged backbone keeps its 4)
    if "num_attention_heads" in d and isinstance(d["num_attention_heads"], (list, tuple)):
        over["num_attention_heads"] = heads
    if "num_heads" in d and isinstance(d["num_heads"], (list, tuple)):
        over["num_heads"] = heads
    return _finish(d, over)


def _rope_sections(d, over):
    """A multimodal rotary split (mrope_section) scaled to the small head: it sums to head_dim / 2."""
    heads = over.get("num_attention_heads", d.get("num_attention_heads"))
    hidden = over.get("hidden_size", d.get("hidden_size"))
    head = over.get("head_dim") or (hidden // heads if isinstance(hidden, int) and isinstance(heads, int) else None)
    for key in ("rope_parameters", "rope_scaling"):
        rp = d.get(key)
        if isinstance(rp, dict) and isinstance(rp.get("mrope_section"), list) and isinstance(head, int):
            half, n = head // 2, len(rp["mrope_section"])
            sec = [half // n + (1 if i < half % n else 0) for i in range(n)]
            over[key] = dict(rp, mrope_section=sec)


_MROPE = ("qwen2_vl", "qwen2_5_vl", "glm_ocr", "glm4v")


def _finish(d, over):
    _rope_sections(d, over)
    if isinstance(d.get("qk_rope_head_dim"), int) and d["qk_rope_head_dim"]:      # MLA: the rotary part is the head_dim, kv heads = heads
        over["head_dim"] = over.get("qk_rope_head_dim", d["qk_rope_head_dim"])
        if "num_key_value_heads" in d:
            over["num_key_value_heads"] = over.get("num_attention_heads", d.get("num_attention_heads"))
    mt = str(d.get("model_type", ""))
    rp = d.get("rope_parameters")
    if mt.startswith(_MROPE) and isinstance(rp, dict) and "mrope_section" not in rp:
        hidden = over.get("hidden_size", d.get("hidden_size"))
        heads = over.get("num_attention_heads", d.get("num_attention_heads"))
        if isinstance(hidden, int) and isinstance(heads, int):   # the code's default split is for the full head
            half = hidden // heads // 2
            over["rope_parameters"] = dict(rp, mrope_section=[half - 2 * (half // 3), half // 3, half // 3])
    layers = over.get("num_hidden_layers", d.get("num_hidden_layers"))
    if isinstance(layers, int):
        for k in ("layer_types", "mlp_layer_types", "attention_layer_types"):
            if isinstance(d.get(k), list) and len(d[k]) != layers:       # keep the pattern, cut to the depth
                cut = (d[k] * layers)[:layers]
                # every kind of layer stays (Qwen4 exp's 3 linear : 1 full pattern cut to 2 layers would
                # leave no attention layer, and its cache needs one): the last ones become the missing kinds
                missing = [t for t in dict.fromkeys(d[k]) if t not in cut]
                if missing and len(missing) < layers:
                    cut = cut[:layers - len(missing)] + missing
                over[k] = cut
        if isinstance(d.get("per_layer_config"), dict):
            over["per_layer_config"] = {kk: vv for kk, vv in d["per_layer_config"].items() if int(kk) < layers}
    for k, v in d.items():
        if k.endswith("_config") and k != "per_layer_config" and isinstance(v, dict) and v:
            sub = dict(v)
            sub.update(_shrunk(v))
            over[k] = sub
    text = over.get("text_config") if isinstance(over.get("text_config"), dict) else None
    width = (text.get("d_model") or text.get("hidden_size")) if text else None
    vision = over.get("vision_config")
    if isinstance(width, int) and isinstance(vision, dict):
        # a vision tower projected into the text model (Florence 2) or checked against its width (Inkling 2)
        for key in ("projection_dim", "text_hidden_size"):
            if key in vision and (key != "projection_dim" or isinstance(vision.get("embed_dim"), list)):
                vision[key] = width
    return over


# per type: config overrides after the generic shrink, and the input builder
TYPE_CONFIG = {
    "audio-spectrogram-transformer": dict(max_length=32, num_mel_bins=32),
    # CLAP's audio Swin reads a 4D spectrogram that fills its spec_size x spec_size image exactly
    "clap": dict(audio_config=dict(spec_size=32, num_mel_bins=8, patch_embeds_hidden_size=16, window_size=4)),
    # the SAM feature map is the encoder's patch embedding: its last downsample width is the encoder's
    "unlimited_ocr": dict(vision_config=dict(sam_config=dict(output_channels=16, downsample_channels=[16, 32],
                                                              global_attn_indexes=[1], mlp_dim=64, window_size=2,
                                                              image_size=32, patch_size=8))),
    # Qwen4 exp: one Gated DeltaNet layer and one QSA indexed attention layer (its default interval of
    # 4 leaves no attention layer in 2), the indexer sized to the small model
    # Grounding DINO's Swin backbone gives 3 maps to its 4 level encoder: small patches keep 4 grids
    "grounding-dino": dict(backbone_config=dict(patch_size=2, window_size=2, image_size=32)),
    # MusicGen: its decoder (the network the probe builds) is not a *_config entry, so shrink it here
    "musicgen": dict(decoder=dict(vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                  ffn_dim=64, num_codebooks=2, max_position_embeddings=64)),
    # GLM 5 next's DSA attention takes as many key heads as query heads
    "glm5_next": dict(text_config=dict(num_key_value_heads=4)),
    "qwen4_exp": dict(text_config=dict(layer_types=["linear_attention", "indexed_attention"], indexer_n_heads=2,
                                       indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
                                       indexer_compress_ratio=2)),
    # DETR's table detector on Transformers' own ResNet backbone instead of timm's (same architecture)
    "table-transformer": dict(use_timm_backbone=False, backbone_config=dict(model_type="resnet",
                              hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1], embedding_size=8,
                              out_features=["stage4"], out_indices=[4])),
    # Depth Anything reads 4 layers of its DINOv2 backbone: 4 small layers, a neck sized to them
    "depth_anything": dict(backbone_config=dict(num_hidden_layers=4, out_features=["stage1", "stage2", "stage3",
                                                                                   "stage4"],
                                                out_indices=[1, 2, 3, 4], image_size=32, patch_size=8),
                           patch_size=8, reassemble_hidden_size=32, neck_hidden_sizes=[8, 16, 16, 32],
                           fusion_hidden_size=16, head_hidden_size=8),
}


def _merge(over, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(over.get(k), dict):
            over[k] = _merge(dict(over[k]), v)
        else:
            over[k] = v
    return over


def _fit_detector(over):
    """A detector reads its backbone's last stages: the encoder's input channels follow the shrunk
    backbone's (RT-DETR's encoder_in_channels)."""
    bb = over.get("backbone_config")
    if isinstance(bb, dict) and isinstance(bb.get("hidden_sizes"), list) and "encoder_in_channels" in over.get(
            "_base", {}):
        n = len(over["_base"]["encoder_in_channels"])
        over["encoder_in_channels"] = bb["hidden_sizes"][-n:]
    over.pop("_base", None)
    return over


def small_config(mt):
    base = AutoConfig.for_model(mt).to_dict()
    over = _shrunk(base)
    over["_base"] = base
    over = _fit_detector(over)
    over = _merge(over, TYPE_CONFIG.get(mt, {}))
    return AutoConfig.for_model(mt, **over)


def _musicgen(mt):
    """MusicGen's own network is its decoder over the codebooks (the text encoder is T5, the audio
    codec EnCodec, both their own rows): the decoder of the composite config."""
    from transformers import MusicgenModel
    return MusicgenModel(small_config(mt).decoder)


def _depth_estimation(mt):
    from transformers import AutoModelForDepthEstimation
    return AutoModelForDepthEstimation.from_config(small_config(mt))


def _vision_encoder_decoder(mt):
    """The composite with a small ViT encoder and a small GPT 2 decoder with cross attention."""
    from transformers import VisionEncoderDecoderConfig, VisionEncoderDecoderModel
    dec = small_config("gpt2")
    dec.is_decoder, dec.add_cross_attention = True, True
    return VisionEncoderDecoderModel(VisionEncoderDecoderConfig.from_encoder_decoder_configs(small_config("vit"), dec))


# per type: the model to build when it is not AutoModel.from_config(small_config(type))
TYPE_MODEL = {"musicgen": _musicgen, "depth_anything": _depth_estimation,
              "vision-encoder-decoder": _vision_encoder_decoder}
# Architectures whose code lives on the Hub, not in transformers (auto_map remote code): the code and
# config.json of one pinned revision of the ranking's example repository are fetched (no weights,
# nothing below the top folder), the config is shrunk like the others, and the class named by its
# auto_map is built with random weights. Each entry: repository, revision, auto_map key, overrides.
REMOTE = {
    "internvl_chat": ("OpenGVLab/InternVL2-1B", "0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187", "AutoModel",
                      dict(force_image_size=32, downsample_ratio=0.5, select_layer=-1,
                           vision_config=dict(image_size=32, patch_size=8, use_flash_attn=False,
                                              qk_normalization=False),
                           llm_config=dict(attn_implementation="eager", tie_word_embeddings=False))),
    "moondream1": ("vikhyatk/moondream2", "5d6c926f44e26b07957b0dd315bbedcb4c17a5fe", "AutoModelForCausalLM", {}),
    "deepseek_vl_v2": ("deepseek-ai/DeepSeek-OCR", "9f30c71f441d010e5429c532364a86705536c53a", "AutoModel", {}),
    "nemotron_parse": ("nvidia/NVIDIA-Nemotron-Parse-2.0", "4e021c03edc92e715d5d788921a927d0cbb4b4d1", "AutoModel", {}),
}
# Hub code another REMOTE row's code builds from (repository, revision): Nemotron Parse's encoder is C RADIO v2
REMOTE_PARTS = {"nemotron_parse": ("nvidia/C-RADIOv2-H", "0d8f4c18c877166eda07ddae1386bcad256b7a6a")}


def _remote_dir(mt):
    from huggingface_hub import snapshot_download
    repo, rev = REMOTE[mt][:2]
    return snapshot_download(repo, revision=rev, allow_patterns=["config.json", "*.py"], ignore_patterns=["*/*"])


def _remote(mt):
    """The model of a Hub code architecture (REMOTE): pinned code and config, shrunk, random weights."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    repo, rev, key, extra = REMOTE[mt]
    path = _remote_dir(mt)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    base = cfg.to_dict()
    over = _merge(_shrunk(base), extra)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            over[k] = dict(base[k], **v)
    cfg = type(cfg).from_dict(dict(base, **over))
    cls = get_class_from_dynamic_module(cfg.auto_map[key], path)
    return cls(cfg)


def _internvl_example(model, g):
    """InternVL chat: one image per sample, its context tokens placed in the text (the chat template
    puts num_image_token of them between the image start and end tokens), every image flagged used."""
    model.img_context_token_id = 90
    n = model.num_image_token
    ids = torch.randint(3, 40, (2, n + 4), generator=g)
    ids[:, 1:1 + n] = 90
    vc = model.config.vision_config
    pix = torch.randn(2, 3, vc.image_size, vc.image_size, generator=g)
    flags = torch.ones(2, 1, dtype=torch.long)
    return ["pixel_values", "input_ids", "image_flags"], [pix, ids, flags], {}


class _MoondreamPrefill(torch.nn.Module):
    """Moondream 2 has no forward: its encode_image and prefill call the model's own functions. This is
    that path with the crops as a tensor (the PIL cropping before it skipped): the vision encoder on
    the global crop and the local crops, the local features stitched (reconstruct_from_crops) and
    pooled, the projection, then the text decoder over [bos, image, prompt] with the model's prefix
    attention mask, and the logits of the last position."""

    def __init__(self, ns, model, tiling):
        super().__init__()
        self.ns, self.m, self.tiling = ns, model, tiling
        for b in model.text.blocks:
            b.kv_cache = None            # no decode cache: the prefill alone

    def forward(self, crops, ids):
        ns, m, cfg = self.ns, self.m, self.m.config
        grid = cfg.vision.crop_size // cfg.vision.enc_patch_size
        out = ns.vision_encoder(crops, m.vision, cfg.vision)
        local = out[1:].view(-1, grid, grid, cfg.vision.enc_dim)
        rec = ns.reconstruct_from_crops(local, self.tiling, patch_size=1, overlap_margin=cfg.vision.overlap_margin)
        img = ns.vision_projection(out[0], rec, m.vision, cfg.vision)
        bos = ns.text_encoder(torch.zeros(1, 1, dtype=torch.long) + cfg.tokenizer.bos_id, m.text)
        emb = torch.cat([bos, img[None], ns.text_encoder(ids, m.text)], dim=1)
        n = emb.shape[1]
        hidden = ns.text_decoder(emb, m.text, m.attn_mask[:, :, :n, :n], torch.arange(n), cfg.text, None)
        return ns.lm_head(hidden, m.text), hidden


def _moondream(mt):
    """Moondream 2 from its pinned code: the vision grid stays 27 x 27 (its projection views 729
    patches, and its vision depth is read as the grid side) and the text head dim 32 (its rotary
    width over half of a 64 wide head); every other width is small. Its parameters are created empty,
    so all are drawn here."""
    import sys as _sys
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    path = _remote_dir(mt)
    ns = _sys.modules[get_class_from_dynamic_module("hf_moondream.HfMoondream", path).__module__]
    conf = ns.MoondreamConfig.from_dict(dict(
        text=dict(dim=128, ff_dim=96, n_layers=2, vocab_size=96, max_context=768, n_heads=2, n_kv_heads=2,
                  prefix_attn=730),
        vision=dict(enc_dim=16, enc_patch_size=2, enc_n_layers=27, enc_ff_dim=32, enc_n_heads=2, proj_out_dim=128,
                    crop_size=54, max_crops=2, overlap_margin=4, proj_inner_dim=32),
        region=dict(dim=128, coord_feat_dim=8, coord_out_dim=8, size_feat_dim=8, size_out_dim=8, inner_dim=16)))
    model = ns.MoondreamModel(conf, dtype=torch.float32, setup_caches=False)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return _MoondreamPrefill(ns, model, (1, 2))


def _moondream_example(model, g):
    vc = model.m.config.vision
    crops = torch.randn(3, 3, vc.crop_size, vc.crop_size, generator=g)    # global + 1 x 2 local crops
    return ["crops", "ids"], [crops, torch.randint(3, 40, (1, 6), generator=g)], {}


class _DeepseekOCR(torch.nn.Module):
    """DeepSeek OCR's forward with one local crop (crop shape 1 x 1), as DeepseekOCRModel.forward
    writes it, without its prints and its hard coded .cuda(): SAM then CLIP on the local crop and on
    the global view, their features concatenated and projected, a newline column added, the local,
    global and separator rows scattered into the image tokens of the text, then the DeepSeek V2 text
    model and the LM head."""

    def __init__(self, model, base_cls):
        super().__init__()
        self.m, self.base_cls = model, base_cls

    def _features(self, x):
        inner = self.m.model
        f1 = inner.sam_model(x)
        f2 = inner.vision_model(x, f1)
        return inner.projector(torch.cat((f2[:, 1:], f1.flatten(2).permute(0, 2, 1)), dim=-1))

    def forward(self, input_ids, patches, image_ori, images_seq_mask):
        inner = self.m.model
        emb = inner.get_input_embeddings()(input_ids)
        local, glob = self._features(patches), self._features(image_ori)
        _, hw, n = glob.shape
        h = int(hw ** 0.5)
        _, hw2, n2 = local.shape
        h2 = int(hw2 ** 0.5)
        glob = torch.cat([glob.view(h, h, n), inner.image_newline[None, None, :].expand(h, 1, n)], dim=1).view(-1, n)
        local = local.view(1, 1, h2, h2, n2).permute(0, 2, 1, 3, 4).reshape(h2, h2, n2)
        local = torch.cat([local, inner.image_newline[None, None, :].expand(h2, 1, n2)], dim=1).view(-1, n2)
        feats = torch.cat([local, glob, inner.view_seperator[None, :]], dim=0)
        emb = emb.clone()
        emb[0] = emb[0].masked_scatter(images_seq_mask[0].unsqueeze(-1), feats)
        # its transformers (4.46) fills the causal mask with finfo(dtype).min in the default dtype:
        # a float64 run needs float64 there (float32 overflows, in torch too)
        prev = torch.get_default_dtype()
        torch.set_default_dtype(emb.dtype)
        try:
            out = self.base_cls.forward(inner, input_ids=None, inputs_embeds=emb, use_cache=False, return_dict=True)
        finally:
            torch.set_default_dtype(prev)
        return self.m.lm_head(out.last_hidden_state), out.last_hidden_state


def _deepseek_ocr(mt):
    """DeepSeek OCR from its pinned code. Its widths are constants in its code (text 1280, CLIP 1024,
    the SAM neck 256 to 1024, the projector 2048 to 1280) and stay; depths and image sizes are small
    with the native relations kept: the CLIP position grid matches the global view (2 x 2 here, 16 x
    16 at 1024 px) and the local crop is smaller, so both position tables are resampled (bicubic with
    antialias) as for the 640 px crops; SAM windows (3) do not divide its grid, so they pad."""
    import sys as _sys
    from functools import partial
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    path = _remote_dir(mt)
    cls = get_class_from_dynamic_module("modeling_deepseekocr.DeepseekOCRForCausalLM", path)
    ocr = _sys.modules[cls.__module__]
    enc = _sys.modules[cls.__module__.rsplit(".", 1)[0] + ".deepencoder"]
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    for k, v in dict(num_hidden_layers=2, intermediate_size=64, moe_intermediate_size=16, n_routed_experts=4,
                     num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, vocab_size=96,
                     max_position_embeddings=64, pad_token_id=0).items():
        setattr(cfg, k, v)
    cfg._attn_implementation = "eager"

    def sam():
        return enc.ImageEncoderViT(depth=2, embed_dim=16, img_size=128, mlp_ratio=4, num_heads=2, patch_size=16,
                                   norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), qkv_bias=True,
                                   use_rel_pos=True, global_attn_indexes=[1], window_size=3, out_chans=256)

    def clip():
        return enc.VitModel(cfg=enc.adict(enc.vit_model_cfg, num_layers=1, ffn_hidden_size=64, image_size=28),
                            freeze_embed=False, freeze_pre_norm=False)
    saved = ocr.build_sam_vit_b, ocr.build_clip_l
    ocr.build_sam_vit_b, ocr.build_clip_l = sam, clip
    try:
        model = cls(cfg)
    finally:
        ocr.build_sam_vit_b, ocr.build_clip_l = saved
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    base = _sys.modules[cls.__module__.rsplit(".", 1)[0] + ".modeling_deepseekv2"].DeepseekV2Model
    return _DeepseekOCR(model, base)


def _deepseek_ocr_example(model, g):
    # 1 local crop: 1 feature + newline; global 2 x 2: 4 features + 2 newlines; 1 separator = 9 rows
    ids = torch.randint(3, 40, (1, 13), generator=g)
    mask = torch.zeros(1, 13, dtype=torch.bool)
    mask[0, 2:11] = True
    return (["input_ids", "patches", "image_ori", "images_seq_mask"],
            [ids, torch.randn(1, 3, 64, 64, generator=g), torch.randn(1, 3, 128, 128, generator=g), mask], {})


def _nemotron_parse(mt):
    """NVIDIA Nemotron Parse 2.0 from its pinned code: a C RADIO v2 H encoder with a neck, and an mBART
    decoder. The encoder's code is another repository's (REMOTE_PARTS), which its config names without a
    revision; it is fetched at the pinned revision into a folder whose name has no "--" (transformers
    splits a class reference there) and the config points at it. The neck's widths are constants in
    the code (ViT H width 1280 to 1024, a summary projection from 3 x 1280), so the encoder keeps the
    ViT H width at one block deep (timm's depth through the config's model_kwargs); the decoder keeps
    its width 1024 (the neck's output) at one layer and a 512 token vocabulary."""
    import shutil
    from huggingface_hub import snapshot_download
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.utils import HF_MODULES_CACHE
    path = _remote_dir(mt)
    repo, rev = REMOTE_PARTS[mt]
    radio = os.path.join(os.environ.get("TRUESTAR_PYDEPS", "/srv/truestar/pydeps"), f"c-radio-v2-h-{rev[:8]}")
    if not os.path.isdir(radio):
        shutil.copytree(snapshot_download(repo, revision=rev, allow_patterns=["config.json", "*.py"],
                                          ignore_patterns=["*/*"]), radio)
    # a local class reference is copied into the modules cache file by file; the whole folder up front
    shutil.copytree(radio, os.path.join(HF_MODULES_CACHE, "transformers_modules", os.path.basename(radio)),
                    dirs_exist_ok=True)
    base = AutoConfig.from_pretrained(path, trust_remote_code=True)
    d = base.to_dict()
    d["encoder"]["args"]["model_kwargs"] = {"depth": 1}
    d["encoder"]["auto_map"] = {"AutoConfig": radio + "--hf_model.RADIOConfig",
                                "AutoModel": radio + "--hf_model.RADIOModel"}
    d["decoder"].update(decoder_layers=1, vocab_size=512, max_position_embeddings=64)
    d.update(vocab_size=512, class_token_start_idx=400)
    cfg = type(base).from_dict(d)
    cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], path)
    return cls(cfg)


def _nemotron_parse_example(model, g):
    # 64 x 64 pixels: a 4 x 4 patch grid, which the neck's (1, 4) convolution folds to 4 tokens and a summary
    return (["pixel_values", "decoder_input_ids"],
            [torch.randn(1, 3, 64, 64, generator=g), torch.randint(3, 300, (1, 6), generator=g)], {"use_cache": False})


# Hub code that does not import on transformers 5 (DeepSeek OCR imports LlamaFlashAttention2, removed in
# 5.0): its row runs on the transformers its config.json declares, and the row says so
REMOTE_TF = {"deepseek_vl_v2": "4.46.3"}

REMOTE_EXAMPLE = {"internvl_chat": _internvl_example, "moondream1": _moondream_example,
                  "deepseek_vl_v2": _deepseek_ocr_example, "nemotron_parse": _nemotron_parse_example}
REMOTE_MODEL = {"moondream1": _moondream, "deepseek_vl_v2": _deepseek_ocr, "nemotron_parse": _nemotron_parse}

# per type: why the probe does not build it (a measured, written reason; still a row)
TYPE_REASON = {
    "sam3_video": "Sam3VideoModel.forward takes an inference session (a stateful per frame tracker with a "
                  "memory bank, driven by a Python loop over frames), not tensors; its image model is the sam3 row. "
                  "One traced tracking step cannot stand in for it: the step reads each object's score into "
                  "Python as a float (tracker_obj_scores_global.sigmoid().tolist(), refused as TS1772) and keys "
                  "its outputs by object ids read with .tolist(), so which outputs exist changes per frame",
}


# per type: why no probe can build it at all (checked against the Hub and transformers on the date given;
# a row with stage "impossible", counted apart from the types that fail)
IMPOSSIBLE = {
    "deepseek_v41": "no model code to build (checked 2026-12-16): transformers 5.27.1 has no deepseek_v41 model and "
                    "deepseek-ai/DeepSeek-V4.1-Flash (revision 314113f8) has no auto_map and no modeling file; its "
                    "only model code is inference/model.py, a standalone script whose layers call FP8 and FP4 GEMM, "
                    "sparse attention and Sinkhorn kernels written in tilelang 0.1.12 (inference/kernel.py) and that "
                    "sets the default device to CUDA, so there is no PyTorch module to import or compare against",
}


def tensors(out):
    res = []
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (list, tuple)):
        for o in out:
            if isinstance(o, torch.Tensor):
                res.append(o)
    return res


class Wrap(torch.nn.Module):
    def __init__(self, model, keys, extra):
        super().__init__()
        self.model, self.keys, self.extra = model, list(keys), extra

    def forward(self, *xs):
        kw = dict(zip(self.keys, xs))
        for k, v in self.extra.items():
            kw[k] = v(xs[0]) if callable(v) else v
        out = self.model(**kw)
        ts = [t for t in tensors(out) if t.is_floating_point() and t.dim() > 0]
        return tuple(ts[:2])


def _input(key, cfg, g):
    if key == "input_ids":     # MusicGen's decoder: one row per codebook of each sample
        rows = cfg.num_codebooks if getattr(cfg, "model_type", "") == "musicgen_decoder" else 1
        return torch.randint(3, 40, (2 * rows, 6), generator=g)
    if key == "pixel_values":
        vc = getattr(cfg, "vision_config", None) or cfg
        size = getattr(vc, "image_size", 32)
        if isinstance(size, (list, tuple)):
            size = size[0]
        size = size if isinstance(size, int) and size <= 64 else 32
        return torch.randn(2, getattr(vc, "num_channels", 3), size, size, generator=g)
    if key == "input_values":
        if getattr(cfg, "model_type", "") == "audio-spectrogram-transformer":   # a spectrogram, not samples
            return torch.randn(2, cfg.max_length, cfg.num_mel_bins, generator=g)
        return torch.randn(2, 400, generator=g)
    if key == "input_features" and getattr(cfg, "model_type", "") == "clap":   # [B, 1, time, mel], the full image
        ac = cfg.audio_config
        return torch.randn(2, 1, ac.spec_size * (ac.spec_size // ac.num_mel_bins), ac.num_mel_bins, generator=g)
    if key == "input_features":
        ac = getattr(cfg, "audio_config", None) or cfg
        mel = getattr(ac, "num_mel_bins", None) or getattr(ac, "feature_size", 8)
        frames = 2 * getattr(ac, "max_source_positions", 8) if hasattr(ac, "max_source_positions") else 16
        return torch.randn(2, mel, frames, generator=g)
    raise RuntimeError(f"main input {key}")


def _patch_grid_example(model, g):
    """SigLIP 2: text ids and patches flattened by the caller, every patch valid, a 4 x 4 grid (the
    mask and the grid are built from the batch size in the forward, as tests do)."""
    vc = model.config.vision_config
    p, ch, n = vc.patch_size, getattr(vc, "num_channels", 3), 4
    ids = torch.randint(3, 40, (2, 6), generator=g)
    patches = torch.randn(2, n * n, ch * p * p, generator=g)
    extra = {"pixel_attention_mask": lambda x: torch.ones(x.shape[0], n * n, dtype=torch.long),
             "spatial_shapes": lambda x: torch.tensor([[n, n]]).expand(x.shape[0], 2)}
    if "use_cache" in __import__("inspect").signature(model.forward).parameters:
        extra["use_cache"] = False
    return ["input_ids", "pixel_values"], [ids, patches], extra


def example(model, seed=0):
    """(input names, input tensors, extra keyword arguments): the main input, and for a model with a
    text and a vision (or audio) part both, as their forward needs them."""
    import inspect

    g = torch.Generator().manual_seed(seed)
    cfg = model.config
    params = inspect.signature(model.forward).parameters
    keys = [getattr(model, "main_input_name", "input_ids")]
    parts = {"text_config": "input_ids", "vision_config": "pixel_values", "audio_config": "input_features"}
    # a vision language model whose images need a grid (Qwen, GLM OCR): the text path only; its vision
    # layouts are imported in tests/test_hf_text.py
    gridded = any(k in params for k in ("image_grid_thw", "pixel_attention_mask", "target_sizes"))
    if "spatial_shapes" in params and getattr(cfg, "vision_config", None) is not None:
        return _patch_grid_example(model, g)
    for sub, key in parts.items():
        if gridded and key == "pixel_values":
            continue
        if getattr(cfg, sub, None) is not None and key in params and key not in keys:
            keys.append(key)
    if "input_ids" in params and "pixel_values" in keys and "input_ids" not in keys and \
            params["input_ids"].default is inspect.Parameter.empty:
        keys.append("input_ids")
    xs = [_input(k, cfg, g) for k in keys]
    extra = {}
    if "decoder_input_ids" in params and getattr(cfg, "is_encoder_decoder", False):
        extra["decoder_input_ids"] = lambda x: torch.arange(1, 5, device=x.device).expand(x.shape[0], 4)
    if "use_cache" in params:
        extra["use_cache"] = False
    return keys, xs, extra


def first_lines(e):
    text = f"{type(e).__name__}: {e}"
    ops = re.findall(r"unsupported op [^\n]*?(aten\.[A-Za-z0-9_.]+|[a-z_]+\.[A-Za-z0-9_.]+)", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    notes = [n for n in getattr(e, "__notes__", []) or [] if isinstance(n, str)]   # raw torch errors carry it here
    traced = [ln for ln in lines[6:] + notes if ln.startswith("A traced import")]
    return sorted(set(ops)), lines[:6] + traced[:1]


def rel(a, b):
    a, b = a.double(), b.double()
    scale = b.abs().max().item() or 1.0
    return (a - b).abs().max().item() / scale


def run(mt, kind):
    rec = {"type": mt, "kind": kind}
    t0 = time.perf_counter()
    try:
        torch.manual_seed(0)
        if mt in TYPE_REASON:
            raise RuntimeError(TYPE_REASON[mt])
        if mt in REMOTE_MODEL:
            model = REMOTE_MODEL[mt](mt)
        elif mt in REMOTE:
            model = _remote(mt)
        elif mt in TYPE_MODEL:
            model = TYPE_MODEL[mt](mt)
        elif kind == "lm":
            model = AutoModelForCausalLM.from_config(small_config(mt))
        else:
            cfg = small_config(mt)
            try:   # experts as a loop of matmuls: torch's grouped_mm has no float64
                model = AutoModel.from_config(cfg, experts_implementation="eager")
            except (TypeError, ValueError):
                model = AutoModel.from_config(cfg)
        model = model.eval()
        if mt in REMOTE_EXAMPLE:
            keys, xs, extra = REMOTE_EXAMPLE[mt](model, torch.Generator().manual_seed(0))
        else:
            keys, xs, extra = example(model)
        w = Wrap(model, keys, extra).eval().double()
        xs = tuple(x.double() if x.is_floating_point() else x for x in xs)
        try:
            with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():
                want = w(*xs)
        except ValueError as e:      # a vision language model counts its image tokens: put them in the text
            m = re.search(r"features: (\d+)", str(e))
            tok = getattr(model.config, "image_token_id", None) or getattr(model.config, "image_token_index", None)
            if not m or "input_ids" not in keys or tok is None:
                raise
            n, i = int(m.group(1)), keys.index("input_ids")
            per = n // xs[i].shape[0] if "tokens: 0" in str(e) and n % xs[i].shape[0] == 0 else n
            ids = torch.randint(3, 40, (xs[i].shape[0], per + 4), generator=torch.Generator().manual_seed(1))
            ids[:, 1:1 + per] = int(tok)
            xs = xs[:i] + (ids,) + xs[i + 1:]
            with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():
                want = w(*xs)
        if not want:
            raise RuntimeError("no float tensor output")
        rec["params"] = sum(p.numel() for p in model.parameters())
    except Exception as e:  # noqa: BLE001
        if os.environ.get("HFTOP_TRACE"):
            traceback.print_exc(file=sys.stdout)
        rec["stage"] = "build"
        frames = [f for f in traceback.extract_tb(e.__traceback__) if "torch" + os.sep not in f.filename
                  and "/torch/" not in f.filename.replace(os.sep, "/")][-2:]
        at = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno} {(f.line or '').strip()[:80]}" for f in reversed(frames))
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]} [at {at}]"
        rec["s"] = time.perf_counter() - t0
        return rec
    try:
        prog = ir.import_module(w, xs, seed=0)     # a model that draws in eval gets a fixed key
        got = ir.run(prog, *xs)
        got = got if isinstance(got, (list, tuple)) else [got]
        worst = max(rel(g, t) for g, t in zip(got, want))
        rec["stage"] = "pass" if worst < 1e-10 else "mismatch"
        rec["err"] = worst
    except Exception as e:  # noqa: BLE001
        ops, lines = first_lines(e)
        if os.environ.get("HFTOP_TRACE"):
            traceback.print_exc(file=sys.stdout)
        rec["stage"] = "import"
        rec["code"] = getattr(e, "code", None)
        rec["ops"] = ops
        rec["etype"] = type(e).__name__
        rec["lines"] = [ln[:400] for ln in lines]
    rec["s"] = time.perf_counter() - t0
    return rec


TINY = dict(SMALL, vocab_size=48, hidden_size=16, d_model=16, n_embd=16, embedding_size=16, dim=16, hidden_dim=32,
            num_hidden_layers=1, n_layer=1, num_layers=1, n_layers=1, encoder_layers=1, decoder_layers=1,
            num_decoder_layers=1, num_encoder_layers=1, num_attention_heads=2, n_head=2, num_heads=2, n_heads=2,
            encoder_attention_heads=2, decoder_attention_heads=2, num_key_value_heads=1, head_dim=8,
            intermediate_size=32, encoder_ffn_dim=32, decoder_ffn_dim=32, d_ff=32, n_inner=32, ffn_dim=32,
            image_size=16, patch_size=8)


def _one(mt, kind, tiny):
    """One architecture in this process: print its row as one JSON line."""
    if tiny:
        SMALL.clear()
        SMALL.update(TINY)
    rec = run(mt, kind)
    rec["config"] = "tiny" if tiny else "small"
    rec["transformers"] = transformers.__version__
    print("ROW " + json.dumps(rec), flush=True)


def _child(mt, kind, tiny, mem_gb, timeout):
    """Run one architecture in its own process with an address space cap (Linux) and a timeout."""
    import subprocess

    def cap():
        try:
            import resource
            b = int(mem_gb * (1 << 30))
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
        except Exception:  # noqa: BLE001
            pass
    cmd = [sys.executable, os.path.abspath(__file__), "--one", mt, "--kind", kind] + (["--tiny"] if tiny else [])
    if mt in REMOTE_TF:            # Hub code that declares an older transformers runs on that one
        cmd += ["--tf", REMOTE_TF[mt]]
    elif "--tf" in sys.argv:
        cmd += ["--tf", sys.argv[sys.argv.index("--tf") + 1]]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           preexec_fn=cap if os.name == "posix" else None)
    except subprocess.TimeoutExpired:
        return {"type": mt, "kind": kind, "stage": "timeout", "config": "tiny" if tiny else "small"}
    for ln in p.stdout.splitlines():
        if ln.startswith("ROW "):
            return json.loads(ln[4:])
    tail = (p.stderr or "").strip().splitlines()[-1:] or [f"exit {p.returncode}"]
    memory = "MemoryError" in (p.stderr or "") or p.returncode in (-9, 137)
    return {"type": mt, "kind": kind, "stage": "memory" if memory else "crash", "error": tail[0][:200],
            "config": "tiny" if tiny else "small"}


def main():
    """--one TYPE: that architecture in this process. Otherwise every ranked type, each in a child
    process (address space cap --mem-gb, default 3.5, timeout 600 s); a type that runs out of memory
    or time with the small config is retried with the tiny one (logged as config tiny)."""
    if os.name != "posix" and "--one" not in sys.argv and "--pc-ok" not in sys.argv:
        raise SystemExit("run this probe on the OVH box (tools/ovh_script.sh), never on the PC")
    arg = dict(zip(sys.argv, sys.argv[1:]))
    kind = arg.get("--kind", "base")
    if "--one" in arg:
        return _one(arg["--one"], kind, "--tiny" in sys.argv)
    top = int(arg.get("--top", 80))
    mem = float(arg.get("--mem-gb", 3.5))
    ranked = [r["type"] for r in json.load(open(TOP, encoding="utf-8"))["types"]][:top]
    types = arg["--only"].split(",") if "--only" in arg else ranked
    if kind == "lm":
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as M
    else:
        from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES as M
    print(f"transformers {transformers.__version__} torch {torch.__version__}", flush=True)
    counts = {}
    for mt in types:
        if mt in IMPOSSIBLE:
            rec = {"type": mt, "kind": kind, "stage": "impossible", "error": IMPOSSIBLE[mt]}
        elif mt in REMOTE:
            _remote_deps(install=True)
            rec = _child(mt, kind, False, mem, 600)
        elif mt not in CONFIG_MAPPING_NAMES or (mt not in M and mt not in TYPE_MODEL):
            rec = {"type": mt, "kind": kind, "stage": "not in transformers" if mt not in CONFIG_MAPPING_NAMES
                   else "no base model class"}
        else:
            rec = _child(mt, kind, False, mem, 600)
        if rec["stage"] in ("memory", "timeout"):
            rec = _child(mt, kind, True, mem, 600)
        counts[rec["stage"]] = counts.get(rec["stage"], 0) + 1
        what = rec.get("ops") or rec.get("error") or (rec.get("lines") or [""])[0][:150] or rec.get("err", "")
        lines = rec.get("lines") or []
        if lines and "problem(s)" in lines[0]:      # name every import problem, not only the count
            what = " | ".join(ln[:220] for ln in lines[:6])
        traced = [ln for ln in lines if ln.startswith("A traced import")]
        if traced:                  # why the import without torch.export failed too
            what = f"{what} || {traced[0][:300]}"
        if rec.get("transformers") not in (None, transformers.__version__):
            what = f"[transformers {rec['transformers']}, the version its Hub code declares] {what}"
        print(f"ROWS {mt} {rec['stage']} {rec.get('config', '')} {what}", flush=True)
    print(" ".join(f"{v} {k.replace(' ', '_')}" for k, v in sorted(counts.items()))
          + f" ({counts.get('pass', 0)} passed)")


if __name__ == "__main__":
    main()
