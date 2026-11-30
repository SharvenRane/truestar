"""Coverage of the most downloaded Hugging Face architectures: each model type, a small config built
generically from its defaults (random weights, nothing downloaded), imported in float64 and compared
with PyTorch (bar 1e-10).

    bash tools/ovh_script.sh <ref> scripts/hf_top_coverage.py [--top 80] [--only a,b] [--kind lm|base]

The ranking is scripts/data/hf_top_types_2026-11-29.json: the model types of the 1000 most downloaded
transformers models on the Hub, by summed downloads. Prints one line per model type (ROWS type stage config detail),
each architecture in its own process under an address space cap; a type the installed transformers
does not know is "not in transformers". Run it on the OVH box (tsrun 8G), never on the PC.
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


_transformers_version()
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
    index_topk=4, num_experts=4,
    # multimodal token ids inside the small vocabulary
    mm_tokens_per_image=4, image_token_index=90, image_token_id=90, video_token_id=91, boi_token_index=92, eoi_token_index=93,
)
LIST = dict(hidden_sizes=[16, 32], depths=[1, 1], num_stages=2, embed_dim=16, strides=[4, 2],
            sr_ratios=[2, 1], patch_sizes=[7, 3], num_encoder_blocks=2, mlp_ratios=[2, 2])


def _shrunk(d):
    """Overrides that make a config dict small, nested sub configs (text_config, vision_config, ...)
    included, so a composite model is small in every part."""
    over = {k: v for k, v in SMALL.items() if k in d and isinstance(d[k], (int, type(None)))}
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
    if "num_attention_heads" in d and isinstance(d["num_attention_heads"], (list, tuple)):
        over["num_attention_heads"] = [2, 4]
    if "num_heads" in d and isinstance(d["num_heads"], (list, tuple)):
        over["num_heads"] = [2, 4]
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
    if isinstance(d.get("qk_rope_head_dim"), int):      # MLA: the rotary part is the head_dim, kv heads = heads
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
                over[k] = (d[k] * layers)[:layers]
        if isinstance(d.get("per_layer_config"), dict):
            over["per_layer_config"] = {kk: vv for kk, vv in d["per_layer_config"].items() if int(kk) < layers}
    for k, v in d.items():
        if k.endswith("_config") and k != "per_layer_config" and isinstance(v, dict) and v:
            sub = dict(v)
            sub.update(_shrunk(v))
            over[k] = sub
    return over


# per type: config overrides after the generic shrink, and the input builder
TYPE_CONFIG = {
    "audio-spectrogram-transformer": dict(max_length=32, num_mel_bins=32),
}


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
    over.update(TYPE_CONFIG.get(mt, {}))
    return AutoConfig.for_model(mt, **over)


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
    if key == "input_ids":
        return torch.randint(3, 40, (2, 6), generator=g)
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
    if key == "input_features":
        ac = getattr(cfg, "audio_config", None) or cfg
        mel = getattr(ac, "num_mel_bins", None) or getattr(ac, "feature_size", 8)
        frames = 2 * getattr(ac, "max_source_positions", 8) if hasattr(ac, "max_source_positions") else 16
        return torch.randn(2, mel, frames, generator=g)
    raise RuntimeError(f"main input {key}")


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
    gridded = any(k in params for k in ("image_grid_thw", "pixel_attention_mask"))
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
    return sorted(set(ops)), lines[:6]


def rel(a, b):
    a, b = a.double(), b.double()
    scale = b.abs().max().item() or 1.0
    return (a - b).abs().max().item() / scale


def run(mt, kind):
    rec = {"type": mt, "kind": kind}
    t0 = time.perf_counter()
    try:
        torch.manual_seed(0)
        cfg = small_config(mt)
        if kind == "lm":
            model = AutoModelForCausalLM.from_config(cfg)
        else:
            try:   # experts as a loop of matmuls: torch's grouped_mm has no float64
                model = AutoModel.from_config(cfg, experts_implementation="eager")
            except (TypeError, ValueError):
                model = AutoModel.from_config(cfg)
        model = model.eval()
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
        rec["stage"] = "build"
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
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
    if "--tf" in sys.argv:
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
        if mt not in CONFIG_MAPPING_NAMES or mt not in M:
            rec = {"type": mt, "kind": kind, "stage": "not in transformers" if mt not in CONFIG_MAPPING_NAMES
                   else "no base model class"}
        else:
            rec = _child(mt, kind, False, mem, 600)
            if rec["stage"] in ("memory", "timeout"):
                rec = _child(mt, kind, True, mem, 600)
        counts[rec["stage"]] = counts.get(rec["stage"], 0) + 1
        what = rec.get("ops") or rec.get("error") or (rec.get("lines") or [""])[0][:150] or rec.get("err", "")
        print(f"ROWS {mt} {rec['stage']} {rec.get('config', '')} {what}", flush=True)
    print(" ".join(f"{v} {k.replace(' ', '_')}" for k, v in sorted(counts.items()))
          + f" ({counts.get('pass', 0)} passed)")


if __name__ == "__main__":
    main()
