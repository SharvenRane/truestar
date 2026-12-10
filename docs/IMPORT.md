# Importing GGUF and MLX models

Truestar reads the weight files of llama.cpp and Ollama (GGUF) and of Apple's MLX (`mlx_lm` folders)
and builds the same native decoder that `truestar.models.from_pretrained` builds from a Hugging Face
folder. The import is one way: the importer reads these files, it never writes them, never calls
llama.cpp or MLX and never hands work back to them. After the import the model is a Truestar model
like any other (`lm(ids)`, `lm.generate`, the compiled executor, the float64 reference).

```python
from truestar import models

# gguf_file: a .gguf path such as "Llama-3.2-1B-Instruct.Q4_K_M.gguf"; mlx_folder: an mlx_lm folder
lm = models.from_gguf(gguf_file)                  # dequantized exactly, float32 model
lm = models.from_gguf(gguf_file, dtype="f64")     # keep the exact dequantized values
lm = models.from_mlx(mlx_folder)                  # quantized or not
lm = models.from_mlx(mlx_folder, rounding="mlx")  # affine layers as mlx.core.dequantize gives them
logits = lm(ids)
```

From the command line:

```
truestar import gguf model.Q4_K_M.gguf -o native/      # writes config.json + model.safetensors
truestar import mlx  Qwen2.5-0.5B-Instruct-4bit -o native/ --dtype f64
truestar import mlx  Qwen3-0.6B-4bit --rounding mlx    # MLX's own float16 or bfloat16 dequantized values
truestar import gguf model.gguf --format agent         # no -o: import, build, print a JSON summary
```

The folder written by `-o` is what `from_pretrained` reads (transformers reads it too), so later
loads skip the import.

## What is read

| | GGUF | MLX |
|---|---|---|
| containers | one `.gguf` file, version 2 or 3, little endian (an Ollama model is the blob file its manifest names) | a folder with `config.json` and `model.safetensors`, sharded safetensors with `model.safetensors.index.json`, or one `.npz` |
| architectures | `llama` (also Mistral and SmolLM files, which llama.cpp writes as llama), `qwen2`, `qwen3` | every `model_type` `from_pretrained` reads (docs/MODELS.md) |
| float tensors | F64, F32, F16, BF16 kept as stored | every safetensors float dtype, kept as stored |
| quantized tensors | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0; Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K; IQ4_NL, IQ4_XS; TQ1_0, TQ2_0; Q1_0, Q2_0; MXFP4, NVFP4; all dequantized to float64 | affine mode with 1, 2, 3, 4, 5, 6 or 8 bit codes and any group size; mxfp4, mxfp8 and nvfp4 at their own sizes; per module settings; dequantized to float64 |
| rope | none, linear, and the Llama 3 frequency factors of `rope_freqs.weight` | as `from_pretrained` |
| refused | the IQ formats with codebook grids (IQ1, IQ2, IQ3), F8_E4M3 and integer tensors (TS2341); other architectures, other rope scaling, per layer head counts (TS2342); unreadable files (TS2340); scales with no value (TS2346) | other modes, widths or group sizes, nvfp4 with a global scale (TS2343); a missing config, scales or biases, an `.npz` that needs pickle (TS2344); scales with no value (TS2346) |

Every refusal lists every problem it found at once, and nothing is loaded.

`lm.info.imported` holds what the reader saw: the format, the stored type of every tensor, the
number of dequantized tensors, the GGUF version and its tokenizer metadata (kept as read; Truestar
models take token ids, so bring the tokenizer yourself), and for MLX the rounding used.
`lm.info.findings()` carries TS2345 (info) when weights were dequantized. With `check=True` (the
default) NaN and infinity are refused (TS1982) and the GGUF file's sha256 is in
`lm.info.load_check`; float tensors of MLX safetensors get the loader's float64 check.

## Same model as from_pretrained, bit for bit

The readers turn the file into Hugging Face named tensors and a `config.json` dictionary and hand
them to the loader behind `from_pretrained`: the same name map, the same shape checks (TS1392 to
TS1394), the same dtype conversions. `tests/test_import_gguf_mlx.py` writes small GGUF files and MLX
folders (dense, every block format and every MLX mode and width, llama with its row order and with
rope frequency factors, qwen2 with biases and tied embeddings, qwen3 with q and k norms and a head
size that is not hidden size over heads) and checks that every parameter and every logit of the
imported model equals, bit for bit, the model `from_pretrained` builds from a Hugging Face folder
holding the same weights, in float64 and in float32, and that the folder `truestar import ... -o`
writes loads to the same model again.

Details of the GGUF mapping:

* Names: `token_embd` is `model.embed_tokens`, `output_norm` is `model.norm`, `output` is `lm_head`
  (absent means tied embeddings), and in block N `attn_norm`, `attn_q`/`attn_k`/`attn_v`,
  `attn_output`, `attn_q_norm`/`attn_k_norm`, `ffn_norm`, `ffn_gate`/`ffn_up`/`ffn_down` are
  `input_layernorm`, `self_attn.q_proj`/`k_proj`/`v_proj`, `o_proj`, `q_norm`/`k_norm`,
  `post_attention_layernorm`, `mlp.gate_proj`/`up_proj`/`down_proj`.
* llama.cpp's converter reorders the rows of each llama q and k projection (and bias) for its
  adjacent pair rotary layout; the importer restores the rotate half order. qwen2 and qwen3 files are
  stored in the original order.
* A `rope_freqs.weight` tensor (Llama 3 files) holds one divisor per rotary frequency. It becomes the
  native rope rule `{"rope_type": "factors", "freq_factors": [...]}`: each default frequency divided
  by its stored factor in float32, which is what the file means. Transformers' own `llama3` formula is
  not recovered from the factors, so such a model matches the GGUF file, not the original
  checkpoint's float32 rotary table to the last bit.
* GGUF stores the float settings (`attention.layer_norm_rms_epsilon`, `rope.freq_base`,
  `rope.scaling.factor`) as float32. Each is read back as the shortest decimal that rounds to that
  float32, so a config value with at most 7 significant digits (1e-05, 1e-06, 500000.0) comes back
  exactly as the original config.json held it.

## The dequantization is exact

GGUF blocks (layouts and formulas from the specification, see Sources; `d`, `m`, `dmin` are float16
unless noted):

| type | values per block, bytes | value |
|---|---|---|
| Q4_0, Q5_0 | 32, 18 or 22 | `d * (q - 8)`, `d * (q - 16)`; the fifth bit of value i is bit i of a 32 bit mask |
| Q4_1, Q5_1 | 32, 20 or 24 | `d * q + m` |
| Q8_0 | 32, 34 | `d * q`, q an int8 |
| Q2_K | 256, 84 | `d * (sc & 15) * q - dmin * (sc >> 4)` per group of 16, q 2 bits |
| Q3_K | 256, 110 | `d * (sc - 32) * (q - 4 * (1 - h))` per group of 16, six bit scales, h from a high bit mask |
| Q4_K, Q5_K | 256, 144 or 176 | `d * sc * q - dmin * m` per group of 32, six bit scales and mins |
| Q6_K | 256, 210 | `d * sc * (q - 32)` per group of 16, int8 scales |
| Q8_K | 256, 292 | `d * q`, d a float32 |
| IQ4_NL, IQ4_XS | 32, 18; 256, 136 | `d * grid[q]`, `d * (sc - 32) * grid[q]` with the sixteen value grid of the specification |
| TQ1_0, TQ2_0 | 256, 54 or 66 | `d * (t - 1)`, t a base 3 digit (five per byte) or a 2 bit code |
| Q1_0, Q2_0 | 128, 18; 64, 18 | `d` or `-d` per bit; `d * (q - 1)` |
| MXFP4 | 32, 17 | `e2m1[q] * 2^(e - 127)`, E8M0 scale e; 255 (NaN) refused |
| NVFP4 | 64, 36 | `e2m1[q] * s` per group of 16, s an unsigned E4M3 scale; a sign or the NaN code refused |

Truestar computes these in float64. Every product has at most 32 significant bits, and in the
formats with a sum or difference both terms are multiples of 2^-24 below 2^27, so the float64 value
is the exact value of the formula, with no rounding at all. Rounding it to float32 gives the one
rounding the format's own float32 formula makes, so the default float32 model holds the values
llama.cpp's reference dequantization computes. Two checks back this, besides the tests' exact rational
arithmetic on random blocks of every format:

* Against the `gguf` Python package (0.19.0, the ggml project's own reader), on 4,096 random blocks of
  each of its 16 shared formats with float16 scales of every magnitude, two seeds: every one of
  about 19.1 million float32 values (9,568,256 per seed) has the same bit pattern. The one difference found during the work
  was the sign of zero for E2M1 code 8 (GGUF's integer table holds +0, the MX specification says
  -0); the reader follows the GGUF table.
* On real files from the Hugging Face hub (`Qwen/Qwen2.5-0.5B-Instruct-GGUF` Q4_K_M and Q3_K_M,
  `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` Q8_0, `bartowski/SmolLM2-135M-Instruct-GGUF` F16,
  IQ4_XS, Q5_K_M, Q3_K_M, Q2_K and Q4_0; 2,504 tensors holding F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q3_K, Q4_K,
  Q5_K, Q6_K, IQ4_NL and IQ4_XS data): every tensor's float32 values have the same sha256 as the
  `gguf` package's dequantization of it. The F16 file's 272 tensors, after the q and
  k rows are put back, are bit identical to `HuggingFaceTB/SmolLM2-135M-Instruct`'s original
  safetensors rounded to float16.

The `truestar.engines.gguf` decoder (the llama.cpp engine comparison's own reader, written
separately) gives the same float64 values on the five formats both read; a test keeps the two in step.

MLX affine layers: `w = scale * q + bias` per group of `group_size` consecutive values along the
last axis (`mlx.core.dequantize`). The codes of a row are one little endian bit stream in uint32 words:
code i occupies bits `i*bits` to `i*bits+bits-1`, so 3, 5 and 6 bit codes cross byte boundaries.
In float64 `scale * q` is exact and adding the bias rounds once (`rounding="exact"`, the default).
MLX itself computes `mlx.core.dequantize` in the scales' dtype, rounding the product and then the sum
to float16 or bfloat16, so its values differ from the exact ones in the last bits (from 0.03 percent of
the values of a 2 bit layer to 93 percent of an 8 bit one, measured below). `rounding="mlx"` reproduces MLX's two
roundings.

MLX floating point modes: `e2m1[q] * 2^(e - 127)` (mxfp4, E8M0 scale e, groups of 32), `e4m3[q] *
2^(e - 127)` (mxfp8), `e2m1[q] * e4m3[s]` (nvfp4, groups of 16). Every product is exact; E8M0 255
and the E4M3 NaN codes are refused (TS2346). MLX's E2M1 table keeps -0 for code 8.

Against MLX 0.32.5 itself (`mlx.core.dequantize` on a Linux CPU), on 27 real layers read from
`mlx-community` checkpoints (Qwen3.5-0.8B mxfp4 and nvfp4, Qwen3-Embedding-0.6B mxfp8,
Qwen2.5-0.5B-Instruct 2, 4 and 8 bit with float16 scales, Qwen3-0.6B 3, 4 and 6 bit with bfloat16
scales; 65,683,456 values): the floating point modes and `rounding="mlx"` give the same float32 bit
pattern for every value; `rounding="exact"` differs from MLX in 23.3 million of them, each by MLX's
own double rounding.

## Logits on real models

Each real file above, and `mlx-community/Qwen2.5-0.5B-Instruct-4bit` with both roundings, was imported,
written with `-o` and loaded by transformers 4.48 in float64 from that folder (torch 2.15 CPU, Linux,
2026-12-08). On the prompt "The capital of France is" (5 tokens, taken from the GGUF vocabulary) the
imported model's logits (Truestar's float64 reference) against transformers' float64 forward with its
float32 RMSNorm and rotary casts kept exact (`truestar.ir.reference.exact_float32_casts`, the method of
docs/MODELS.md):

| file | weights | max abs logit diff | relative to max logit |
|---|---|---|---|
| SmolLM2-135M-Instruct F16 | F16 | 5.5e-14 | 2.2e-15 |
| SmolLM2-135M-Instruct Q4_0 | Q4_0, Q4_1 | 4.8e-14 | 2.0e-15 |
| SmolLM2-135M-Instruct Q2_K | Q3_K, IQ4_NL | 5.7e-14 | 2.4e-15 |
| SmolLM2-135M-Instruct Q3_K_M | Q4_K, Q5_0, Q5_1, IQ4_NL | 6.4e-14 | 2.6e-15 |
| SmolLM2-135M-Instruct Q5_K_M | Q5_K, Q6_K, Q5_1 | 1.4e-13 | 5.5e-15 |
| SmolLM2-135M-Instruct IQ4_XS | IQ4_XS, IQ4_NL | 6.9e-14 | 2.8e-15 |
| SmolLM2-360M-Instruct Q8_0 | Q8_0 | 6.4e-14 | 2.8e-15 |
| Qwen2.5-0.5B-Instruct Q3_K_M | Q4_K, Q5_0, IQ4_NL | 6.1e-14 | 3.1e-15 |
| Qwen2.5-0.5B-Instruct Q4_K_M | Q4_K, Q5_0, Q6_K | 6.4e-14 | 3.3e-15 |
| MLX Qwen2.5-0.5B-Instruct-4bit, exact | affine 4 bit | 1.5e-13 | 7.7e-15 |
| MLX Qwen2.5-0.5B-Instruct-4bit, mlx | affine 4 bit | 1.6e-13 | 8.3e-15 |

Every next token argmax agrees. Plain transformers float64 (its float32 casts not kept exact) differs
from both by 6.5e-6 to 2.7e-5, the float32 rounding of those casts. The default float32 model gives the
same differences to the digits shown in every row. Greedy
continuations from the float32 model read sensibly (Q4_K_M: " Paris. It is the largest city in
Europe and"). `HuggingFaceTB/SmolLM2-135M-Instruct` converted by `mlx-community` (unquantized) holds
the original's 272 tensors byte for byte after the import.

## What is not imported

Tokenizers (GGUF tokenizer metadata is kept in `lm.info.imported` only), chat templates, LoRA
adapters, vision towers and multimodal projectors, and any GGUF architecture other than the three
above. To bring such a model to Truestar, load its original Hugging Face checkpoint with
`from_pretrained`.

## Sources

* GGUF: the specification in the ggml repository, `docs/gguf.md` (version 3; header, metadata value
  types, tensor info, `general.alignment` default 32, type ids 0 to 43, llama metadata keys, tensor
  names), https://github.com/ggml-org/ggml/blob/master/docs/gguf.md; the block structures of
  `ggml/src/ggml-common.h` (including the IQ4 grid and the doubled E2M1 table) and the reference
  dequantization formulas (`dequantize_row_*`) in `ggml/src/ggml-quants.c` of
  https://github.com/ggml-org/llama.cpp; the E8M0 and unsigned E4M3 scale decoding in
  `ggml/src/ggml-impl.h` of the same repository; the q and k row order from llama.cpp's converter
  (`LlamaModel.permute`). Read 2026-12-06 and 2026-12-08.
* MX formats: OCP Microscaling Formats (MX) Specification v1.0 (E2M1 elements, E8M0 scales with 255
  reserved for NaN, E4M3 with 0x7F and 0xFF NaN),
  https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf.
* MLX: `mlx.core.quantize` and `mlx.core.dequantize` in the MLX documentation,
  https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html (affine
  formula, packing from the lower to the upper bits, the mode table with widths, group sizes and scale
  types); the MLX CPU backend, `mlx/backend/cpu/quantized.cpp` (bit extraction for 3, 5 and 6 bits,
  the E2M1 table, E8M0 scale decoding) and `mlx/backend/cpu/unary_ops.h` (E4M3 decoding), in
  https://github.com/ml-explore/mlx; the `"quantization"` entry of `config.json` as `mlx_lm` writes
  it. Read 2026-12-06 and 2026-12-08.

The readers (`truestar/interop/gguf.py`, `truestar/interop/mlxckpt.py`) are Truestar's own code,
written from these descriptions; no code was taken from gguf-py, llama.cpp, ggml or MLX. The `gguf`
package and MLX were run only outside the repository, as independent oracles for the checks above.
