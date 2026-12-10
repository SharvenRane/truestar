# truestar.models: Hugging Face checkpoints built natively

GGUF files (llama.cpp, Ollama) and MLX folders import into the same native model with `models.from_gguf` and `models.from_mlx` ([IMPORT.md](IMPORT.md)).

First written 2026-11-24. Code: `src/truestar/models/` (`config.py`,
`decoder.py`, `loader.py`, `runner.py`), the reader `src/truestar/interop/safetensors_np.py`, tests
`tests/test_models_native.py`, scripts `scripts/bench_models_native.py`,
`scripts/models_native_gpu.py`. Codes TS1390 to TS1399, TS1520, TS1521. Extended 2026-11-25:
mixture of experts families, yarn and longrope, padding masks, the text model of multimodal
Gemma 3, and `truestar.nn.llama` folded in (one native path).

**Status (2026-12-06).** Which families have a passing test today, with test ids, date and
environment: [MODEL_ZOO.md](MODEL_ZOO.md). `tests/test_models_native.py` compares against
transformers, so it skipped on 2026-12-06 on the CPU test box (no transformers there); the
families of the table below are in the "Not run here" list of MODEL_ZOO.md, and the "Verified"
sections are the dated runs they name. The native Llama style decoder of
`examples/llama_kv_decode.py` did pass that day.

## Use

```python
import torch
from truestar import models

lm = models.from_pretrained("path/to/folder")    # config.json + model.safetensors, or an index and shards
logits = lm(ids)                                 # ids int64 [B, T]: a compiled native function
cache = lm.init_cache(B, capacity)
logits, cache = lm.step(ids, torch.arange(T), cache)     # prompt, then one token steps at their positions
out = lm.generate(ids, 16)                       # greedy through the cache

logits = lm(ids, mask=attention_mask)            # a left padded batch: [B, T] of 0 and 1
full = torch.zeros(B, capacity, dtype=torch.bool); full[:, :T] = attention_mask.bool()
logits, cache = lm.step(ids, torch.arange(T), cache, mask=full)   # mask over the cache slots
out = lm.generate(ids, 16, mask=attention_mask)

lm = models.from_hf(hf_model)                    # a transformers model in memory (weights copied)

lm.model, lm.params                              # the truestar.nn layer and its parameter tree
lm.model(lm.params, ids, torch.arange(T))        # the same model eagerly, through PyTorch
```

`dtype=` picks the model precision ("f64", "f32", "bf16", "f16"; default: float64 for F64 files,
else float32). `executor=` picks where the programs run: the float64 reference interpreter by
default, `truestar.compiler.CompiledExecutor("cuda", "float32")` for Truestar kernels (the
executor checks its first run against the float64 reference itself).

What is not in the path: `torch.export`, the PyTorch exporter, the IR importer, and transformers
(the folder's `config.json` is read as JSON). The model is the `truestar.nn` layer
`models.DecoderLM`, whose `forward` is translated from source like any native function, so one
compile serves every batch size, prompt length, position and cache capacity.

**Local folders only.** A Hub id (`"meta-llama/Llama-3.2-1B"`) is refused with TS1397; nothing is
downloaded. Resolving a Hub id (for example through `huggingface_hub.snapshot_download`) is an
option left for the owner to approve.

## Families

| model_type | What the native decoder does differently |
|---|---|
| `llama` | rope scaling none, "linear", "llama3", "yarn" or "longrope"; `attention_bias`, `mlp_bias`; tied or untied head |
| `mistral` | sliding window over every layer when `sliding_window` is set |
| `qwen2` | q, k, v biases; tied head for the small models; yarn (Qwen 2.5 long context); `use_sliding_window` refused (TS1391) |
| `qwen3` | RMSNorm of q and k per head before the rotation; explicit `head_dim` |
| `phi3` | fused `qkv_proj` and `gate_up_proj` split by rows at load; `partial_rotary_factor`; sliding window; longrope (Phi 3 128k) |
| `gemma2` | `(1 + w)` RMSNorm in float32, embedding times sqrt(hidden) in the model dtype, sandwich norms, score scale `query_pre_attn_scalar ** -0.5`, attention and final logit capping `cap tanh(x / cap)`, sliding window on even layers (or `layer_types`) |
| `gemma3_text` | Gemma 2 without capping (unless set), plus q and k norms, sliding layers by `sliding_window_pattern` (or `layer_types`) with their own rope base `rope_local_base_freq` |
| `gemma3` (multimodal) | its `text_config` as `gemma3_text`, read from `language_model.model.*` (or `model.language_model.*`); the vision tower and projector are named in `lm.info.vision` and not loaded (TS1520, info); ids holding the image token are refused (TS1521); `use_bidirectional_attention` refused (TS1391) |
| `mixtral` | softmax router in float32, top k renormalized; experts `block_sparse_moe.experts.e.w1/w3/w2` |
| `qwen2_moe` | softmax router, `norm_topk_prob`; a shared expert times `sigmoid(shared_expert_gate(x))`; dense layers from `mlp_only_layers` and `decoder_sparse_step`; q, k, v biases |
| `qwen3_moe` | Qwen3 attention; softmax router, `norm_topk_prob`; dense layers as qwen2_moe |
| `olmoe` | q and k RMSNorm over the whole projection (not per head), `clip_qkv`; softmax router, `norm_topk_prob` |
| `deepseek_v3` | multi head latent attention (`q_lora_rank` or a plain q_proj, `kv_lora_rank`, the interleaved rotary layout of `rope_interleave`, yarn with the score scale times `mscale(factor, mscale_all_dim)^2`); sigmoid router in float32 with `e_score_correction_bias`, group limited choice (`n_group`, `topk_group`, a group scored by its two best), `norm_topk_prob` (+1e-20), `routed_scaling_factor`; shared experts; the first `first_k_dense_replace` layers dense; multi token prediction layers after the last are named in `info.ignored`, not loaded |

**Experts.** Each routed expert is a gated MLP in the tree (`l1.mlp.experts.3.down_proj.w`), read
per expert from the folder (zero copy views) or from the stacked tensors transformers 5 holds in
memory (`mlp.experts.gate_up_proj` [E, 2I, H], `mlp.experts.down_proj` [E, H, I], sliced into views,
`from_hf`). The compiled block is the static form of `truestar.moe.static_experts`: every expert
runs on every token and a mask keeps the routed ones, summed in expert order (the order of the
`index_add_` loop in transformers); an unrouted expert adds an exact zero. The choice is the first
k of a stable descending sort, which is `truestar.moe.TIE_RULE` (bitwise equal scores go to the
lower expert index) eager and compiled alike (tested with all scores equal). Its cost is E / k
times the expert FLOPs of a grouped dispatch: right for verification and small expert counts, not
a serving kernel (the grouped, bitwise reproducible `truestar.moe.grouped_experts` is eager only;
data dependent shapes are not in the native subset). TS1398 refuses MoE settings that are not
implemented (a scoring function other than softmax or sigmoid, a top k method other than
`noaux_tc`, experts not divisible into groups, k outside 1..experts).

**Rope scaling.** yarn and longrope follow transformers 5: `original_max_position_embeddings` from
the top level of config.json, else from the scaling dict, else `max_position_embeddings`; a
missing `factor` is `max_position_embeddings / original`; cos and sin are multiplied by the
attention factor (yarn: `0.1 ln(factor) + 1`, or the mscale ratio; longrope:
`sqrt(1 + ln(factor) / ln(original))`, unless `attention_factor` is given) in float32 before the
cast. Longrope picks the long factors for a whole call when its largest position + 1 exceeds the
original length, as transformers does; a cached decode that crosses the length keeps the earlier
keys rotated by the short table, exactly like the transformers cache (so it differs from one full
forward, by design, and the test checks both facts). Known version difference: transformers 4.4x
computed the yarn correction range from `max_position_embeddings` and the longrope factor from the
length ratio even when `factor` was given; both agree with 5.x when the values agree (as in the
published Qwen 2.5 and Phi 3 configs). "dynamic" scaling is refused (TS1391).

**Padding masks.** `mask` is the transformers attention mask. Rotary positions are the count of
real tokens before each slot (what `generate` passes); key slots without a real token are masked;
a padding query attends to its own slot only, so no row is empty and no NaN reaches a real token
(the logits of padding slots are not meaningful). A bad mask (shape, values other than 0 and 1, a
row without a real token) is TS1399. The masked prefill and decode are two more native functions,
each compiled once for every batch, length and capacity.

**One native path.** `truestar.nn.llama` is now this decoder: `Llama(vocab, dim, depth, heads,
kv_heads, ffn, ...)` returns a `DecoderLM` configured as a Llama and `from_hf` is `models.from_hf`
(any native family). The tree uses Hugging Face module names (`l0.self_attn.q_proj.w`,
`l0.mlp.gate_proj.w`, `embed_tokens.w`, `lm_head.w`) plus the rotary tables (`rope.inv`), so LoRA
targets (`q_proj`, `down_proj`) select the same layers on a loaded model, MoE experts included
(`lora.wrap(lm.model, ...)`). The tree names before 2026-11-25 (`l0.attn.q.w`, `mlp.w1`) are gone.

Not native: multimodal Gemma 3 images (the vision tower), dynamic rope scaling, Qwen sliding
window attention, DeepSeek V3.2 sparse attention, FP8 block scaled DeepSeek checkpoints (their
`weight_scale_inv` tensors are TS1393).

Precision follows transformers: RMSNorm, the rotary angles, a capped attention's softmax and the
router run in float32 for float32 and narrower models and cast back, as the Hugging Face modules
do; in a float64 model they run in float64. Rotary frequencies are computed with the transformers
formula in float32 arithmetic (the values a checkpoint was trained with).

## Loading checks

Before anything is returned, every stored tensor is matched to a leaf of the native parameter tree
and every problem is listed at once: TS1392 for a tensor the model needs and the folder lacks,
TS1393 for a stored tensor the model does not use (only `rotary_emb.inv_freq` and a tied
`lm_head.weight` are skipped, and named in `lm.info.ignored`), TS1394 for a shape that differs.
A sharded folder's index is checked as a whole first (TS1395): every shard exists, every name is
in the shard it is mapped to, no name is in two shards, no shard holds an unlisted tensor.
`lm.info` says what happened: tensors, bytes, shards, how many leaves are zero copy views of the
memory map and how many were converted (TS1396, info).

## The reader

`truestar.interop.safetensors_np` reads safetensors with NumPy only (a test runs it in a process
and checks torch was never imported). `open_checkpoint(path)` takes a folder, an index json or one
file; tensors are read only memory mapped, read on first touch. `t.raw()` is the stored bits,
`t.numpy()` the values (BF16 widened by a 16 bit shift, FP8 E4M3FN and E5M2 through 256 entry
tables, both exact; tested against torch's conversions for all 256 patterns), `t.torch()` a zero
copy torch view in the stored dtype. The header checks are those of the existing
`interop.safetensors` reader (duplicate names, byte lengths, overlaps, holes, buffer length).

## Verified (2026-11-25: mixture of experts, rope scaling, padding, Gemma 3 multimodal, one path)

`tests/test_models_native.py`, 68 tests on transformers 5.24.0 (a Linux CPU server, torch 2.11 CPU, every
test passes, none skipped) and 51 on transformers 4.48.0 (the PC; Qwen3, Qwen3 MoE, DeepSeek V3
and Gemma 3 are not in 4.48, so their cases are not generated and the multimodal test skips). Same method as below: a tiny random
model per family (3 layers, every weight, norm, bias and router score bias perturbed) built from a
transformers config in code, saved with `save_pretrained`, loaded natively, compared with
transformers in float64 with its float32 casts kept exact, bar 1e-10. MoE references run the per
expert loop (`experts_implementation="eager"` on 5.x; its default grouped_mm takes no float64).
New tests: each MoE family's logits, decode steps and greedy generation; two experts swapped fail
the bar; router ties follow `truestar.moe.TIE_RULE` eager and compiled (all scores equal, lower
indices chosen, 1e-14 against the hand computed sum); left padded batches (rows padded by 0, 1 and
3) against transformers called with the attention mask and the positions its generate passes,
compared at the real tokens, each row equal to the same row run alone unpadded; padded decode
through the cache and padded greedy generation against recomputation; bad masks (TS1399); longrope
cached decode against the transformers cache (and proof that the short and long tables differ
there); `from_hf` from an in memory model (5.x holds stacked experts: the stacked path) for llama,
qwen2_moe, deepseek_v3, gemma2; LoRA targets on a loaded MoE (`l0.mlp.experts.3.down_proj`); a
multimodal Gemma 3 folder loaded as its text model against `Gemma3ForConditionalGeneration` on
text, with TS1520 and TS1521. `tests/test_lora.py` 18 of 18 and `tests/test_moe.py` pass on both
versions with `truestar.nn.llama` folded in.

Worst relative error against transformers in float64 (`scripts/bench_models_native.py --compiled
cpu`; padded: a left padded batch of 3 at its real tokens; compiled: the native prefill on
Truestar CPU kernels in float32, which check their first run against the float64 reference):

| family (transformers 5.24.0) | prefill | 4 decode steps | padded | compiled CPU float32 |
|---|---|---|---|---|
| mixtral (4 experts, top 2) | 1.5e-15 | 3.0e-15 | 8.4e-16 | 4.6e-7 |
| qwen2_moe (shared expert, a dense layer, renormalized) | 1.3e-15 | 2.0e-15 | 2.4e-15 | 5.3e-7 |
| qwen3_moe | 7.5e-16 | 1.1e-15 | 7.2e-16 | 2.0e-7 |
| olmoe (clip_qkv 1.5) | 2.2e-15 | 1.7e-15 | 8.1e-16 | 8.8e-7 |
| deepseek_v3 (MLA q_lora, 8 experts in 4 groups top 2 groups, yarn with mscale) | 9.8e-16 | 2.0e-15 | 1.3e-15 | 2.9e-7 |
| deepseek_v3 plain (q_proj, rotate half layout, top 3, 2 shared) | 2.3e-15 | 3.1e-15 | 1.3e-15 | 4.4e-7 |
| qwen2 yarn (factor 4) | 1.4e-15 | 1.7e-15 | 1.0e-15 | 4.3e-7 |
| phi3 longrope (switch at 6) | 2.5e-15 | 2.6e-15 (against the transformers cache) | 2.0e-15 | 4.7e-7 |
| qwen3 | 8.3e-16 | 1.2e-15 | 7.8e-16 | 2.2e-7 |
| gemma3 text | 4.7e-16 | 8.4e-16 | 6.7e-16 | 2.6e-7 |

On transformers 4.48.0 (the PC) the dense families of the table below and mixtral, qwen2_moe,
olmoe, qwen2 yarn and phi3 longrope give the same orders (prefill 9.6e-16 to 1.7e-15, decode 1.3e-15
to 2.2e-15, padded 7.6e-16 to 2.8e-15, compiled float32 3.0e-7 to 4.7e-7).

Two test side facts worth knowing: transformers computes the longrope long table on first use in
float32, so the test computes it before entering `exact_float32_casts` (inside, it would be float64
arithmetic and differ by 1e-7); and a multimodal Gemma 3 built in float32 and cast to float64 keeps
a float32 rounded embedding scale buffer, so the test builds it in float64, as `from_config` does.
The DeepSeek configs use key/value heads = heads (as published): the transformers 5.24 sdpa path
fails on a DeepSeek config with fewer.

Not measured here: speed of the static expert form on a real size MoE (E / k times the expert
FLOPs by construction), GPU runs of the new families, a real checkpoint (none downloaded).

## Verified (2026-11-24, torch 2.11, CPU)

`tests/test_models_native.py`, 24 tests (16 of them per family). For each family a tiny random model (3 layers, hidden 32,
4 query and 2 key/value heads, every weight including norms and biases perturbed so a swapped name
shows) is built from a transformers config in code, saved with `save_pretrained`, loaded natively
and compared with transformers in float64 with its float32 casts kept exact
(`ir.reference.exact_float32_casts`, the bar of `tests/test_hf_models.py`): the compiled native
function at two batch sizes and lengths (one compile), the eager layer, the prompt plus three
decode steps through the cache, and greedy generation against greedy recomputation. Bar 1e-10;
measured worst (`scripts/bench_models_native.py`):

| family | prefill | 4 decode steps | compiled CPU float32 vs transformers |
|---|---|---|---|
| llama (llama3 rope scaling, biases) | 1.2e-15 | 1.4e-15 | 3.0e-7 |
| llama tied (linear scaling) | 1.6e-15 | 1.6e-15 | 4.1e-7 |
| mistral (window 3) | 1.1e-15 | 1.4e-15 | 3.8e-7 |
| qwen2 | 1.8e-15 | 1.8e-15 | 3.7e-7 |
| qwen3 | 8.1e-16 | 1.3e-15 | 2.2e-7 |
| phi3 (window 4) | 1.3e-15 | 1.7e-15 | 3.1e-7 |
| gemma2 (window 3, both caps) | 1.9e-15 | 2.8e-15 | 1.6e-6 |
| gemma3 text (window 3, pattern 2, linear scaling) | 1.6e-15 | 1.7e-15 | 7.1e-7 |

The bar has teeth (tested): swapping one layer's q and o weights gives 1e-3 and above; moving the
rotary table by one float32 step fails 1e-10.

transformers versions: the installed 4.48.0 has no Qwen3 or Gemma 3, so those two tests skip
there (20 tests run); all 24 pass with transformers 4.53.3 (run from a `pip --target` folder, the
installed environment unchanged), the other families on both. On 4.53.3 the torch.export import
path (`ir.import_module`) refuses every one of these models (`lazy_load_decompositions`, 22 to 44
problems), while the native loader needs no change: that is the measured benefit of having no
exporter in the path.

`scripts/models_native_gpu.py` compiles a Llama 3 style and a Gemma 2 style folder to Truestar CUDA
kernels; no test runs it, so its numbers are not quoted here.
