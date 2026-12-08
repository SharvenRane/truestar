# Locked bench pass 2026-12-02, commit 3599dbcc: PROVISIONAL

Verdict: PROVISIONAL. `scripts/benchspec.py --check` rates every JSON file of this folder
PROVISIONAL, none QUOTABLE: rows with no environment record, no GPU preflight record (the rows did
not start through scripts/bench_run.py), no declared clock lock, TF32 on in float32 rows not labelled
tf32, arms that recorded an error, required sides without raw samples, and scripts that are not
gate scripts. So the folder has no INDEX.json and its rows are quoted as provisional. In the MoE
group, Truestar's end to end first call float64 check refused the Qwen3 bfloat16 training call at
2048 and 8192 tokens (relative error 0.187 and 0.219 against float64; the result was not returned),
and Qwen3 float32 at 512 tokens has no file in this folder.

Reference PC: RTX 5070 Ti, clock locked at 2392 MHz, Windows 11, PyTorch 2.11.0+cu128, Triton 3.7.1. Every group ran in one exclusive GPU hold, with the first call float64 check on and the baselines in the same process. Verdicts: WIN >= 1.15x of the best baseline, TIE 0.95x to 1.15x, LOSS < 0.95x. Attention is judged against the deterministic SDPA sides; cuDNN fast mode and flex are information. The JSON files in this folder are the raw rows.

| axis | row | Truestar | best baseline | ratio | verdict | note |
|---|---|---|---|---|---|---|
| S1 | mlp bfloat16 AdamW | 2.227 | 2.458 (compile) | 1.10x | TIE | ts side graph, kernels 29 |
| S1 | tel bfloat16 AdamW | 3.607 | 3.555 (compile) | 0.99x | TIE | ts side graph, kernels 78 |
| S1 | llama bfloat16 AdamW | 2.699 | 3.079 (compile) | 1.14x | TIE | ts side graph, kernels 125 |
| S1 | resnet18 bfloat16 AdamW | 16.82 | 9.688 (compile) | 0.58x | LOSS | ts side graph, kernels 291 |
| S1 | mlp bfloat16 SGD | 2.255 | 2.382 (compile) | 1.06x | TIE | ts side graph, kernels 29 |
| S1 | tel bfloat16 SGD | 3.879 | 3.871 (compile) | 1.00x | TIE | ts side graph, kernels 78 |
| S1 | llama bfloat16 SGD | 2.786 | 3.283 (compile) | 1.18x | WIN | ts side graph, kernels 125 |
| S1 | resnet18 bfloat16 SGD | 17.35 | 9.536 (compile) | 0.55x | LOSS | ts side graph, kernels 291 |
| S1 | llama bfloat16 AdamW ROW_OUTPUTS=update (llama only) | 2.827 | 3.241 (compile) | 1.15x | TIE | ts side graph, kernels 125 |
| S2 | resnet18 b16 sgd train | 20.54 | 10.33 (eager_graph) | 0.50x | LOSS | all: {"truestar": 20.54, "eager": 10.85, "compile": 16.46, "autotune": 15.27, "eager_graph": 10.33} |
| S2 | resnet18 infer_bf16 | 2.427 | 2.611 (compile_maxat) | 1.08x | TIE | infer |
| S2 | mlp infer_fp32 | 1.1 | 1.197 (eager_graph) | 1.09x | TIE | infer |
| S3A | bf16 D128 S4096 causal (11-29 row) | 11.24 | 20.53 (sdpa_efficient) | 1.83x | WIN | info ms {'sdpa_cudnn': 7.842, 'flex': 9.909} |
| S3B | bf16 D128 S4096 causal (11-29 row) | 10.81 | 19.45 (sdpa_efficient) | 1.80x | WIN | info ms {} |
| S3A | S3A bfloat16 geomean over 20 cases | | | 1.87x | WIN | wins 20, ties 0, losses 0, min 1.37, max 2.11 |
| S3A | S3A bfloat16 vs cudnn geomean over 20 cases | | | 0.81x | LOSS | wins 0, ties 3, losses 17, min 0.68, max 1.07 |
| S3A | S3A bfloat16 vs flex geomean over 20 cases | | | 0.93x | LOSS | wins 0, ties 9, losses 11, min 0.80, max 1.05 |
| S3A | S3A float16 geomean over 20 cases | | | 1.86x | WIN | wins 20, ties 0, losses 0, min 1.35, max 2.08 |
| S3A | S3A float16 vs cudnn geomean over 20 cases | | | 0.81x | LOSS | wins 0, ties 2, losses 18, min 0.67, max 1.08 |
| S3A | S3A float16 vs flex geomean over 20 cases | | | 0.93x | LOSS | wins 0, ties 9, losses 11, min 0.77, max 1.05 |
| S3A | S3A float32 geomean over 19 cases | | | 0.84x | LOSS | wins 0, ties 0, losses 19, min 0.73, max 0.93 |
| S3A | S3A float32 vs flex geomean over 9 cases | | | 1.54x | WIN | wins 9, ties 0, losses 0, min 1.46, max 1.63 |
| S3B | S3B bfloat16 geomean over 20 cases | | | 1.80x | WIN | wins 20, ties 0, losses 0, min 1.30, max 2.07 |
| S3B | S3B float16 geomean over 20 cases | | | 1.79x | WIN | wins 20, ties 0, losses 0, min 1.30, max 2.06 |
| S3B | S3B float32 geomean over 20 cases | | | 0.84x | LOSS | wins 0, ties 0, losses 20, min 0.72, max 0.93 |
| S4 | decode attn bfloat16: 10 rows geomean | | | 0.90x | LOSS | wins 0, ties 4, losses 6, min 0.77, max 1.05 |
| S4 | decode attn float16: 10 rows geomean | | | 0.91x | LOSS | wins 0, ties 4, losses 6, min 0.79, max 1.00 |
| S4 | decode block bfloat16: 9 rows geomean | | | 0.85x | LOSS | wins 0, ties 2, losses 7, min 0.73, max 1.05 |
| S4 | decode block float16: 9 rows geomean | | | 0.86x | LOSS | wins 0, ties 2, losses 7, min 0.75, max 1.03 |
| S4 | decode attn float32: 10 rows geomean | | | 2.42x | WIN | wins 10, ties 0, losses 0, min 1.33, max 3.46 |
| S4 | decode block float32: 10 rows geomean | | | 0.96x | TIE | wins 2, ties 4, losses 4, min 0.72, max 1.16 |
| S6 | launchpath B1 vs eager | 133 | 112.4 (eager) | 0.85x | LOSS |  |
| S6 | launchpath B1 vs compile reduce-overhead | 133 | 57.47 (compile ro) | 0.43x | LOSS |  |
| S6 | launchpath B3 vs eager | 134 | 106.5 (eager) | 0.79x | LOSS |  |
| S6 | launchpath B3 vs compile reduce-overhead | 134 | 67.07 (compile ro) | 0.50x | LOSS |  |
| S6 | launchpath B64 vs eager | 360.4 | 286.5 (eager) | 0.79x | LOSS |  |
| S6 | launchpath B64 vs compile reduce-overhead | 360.4 | 179.8 (compile ro) | 0.50x | LOSS |  |
| S8 | mixtral T2048 bfloat16 forward | 1.696 | 2.331 (hf_grouped_mm) | 1.37x | WIN | verified 0.007271732874105205 bar 0.1 |
| S8 | mixtral T2048 bfloat16 train | 5.439 | 7.176 (hf_grouped_mm) | 1.32x | WIN | verified 0.007271732874105205 bar 0.1 |
| S8 | mixtral T2048 float32 forward | 3.871 | 5.682 (hf_eager_tf32) | 1.47x | WIN | verified 3.5832217864074172e-06 bar 0.0001788854381999832 |
| S8 | mixtral T2048 float32 train | 11.16 | 15.89 (hf_grouped_mm) | 1.42x | WIN | verified 3.5832217864074172e-06 bar 0.0001788854381999832 |
| S8 | mixtral T512 bfloat16 forward | 0.6055 | 1.693 (hf_grouped_mm) | 2.80x | WIN | verified 0.006910058927638958 bar 0.1 |
| S8 | mixtral T512 bfloat16 train | 2.092 | 3.629 (hf_grouped_mm) | 1.73x | WIN | verified 0.006910058927638958 bar 0.1 |
| S8 | mixtral T512 float32 forward | 1.488 | 2.411 (hf_grouped_mm) | 1.62x | WIN | verified 3.015784865655422e-06 bar 0.0001788854381999832 |
| S8 | mixtral T512 float32 train | 4.006 | 5.876 (hf_grouped_mm) | 1.47x | WIN | verified 3.015784865655422e-06 bar 0.0001788854381999832 |
| S8 | mixtral T8192 bfloat16 forward | 5.399 | 7.194 (hf_grouped_mm) | 1.33x | WIN | verified 0.008498702288413762 bar 0.1 |
| S8 | mixtral T8192 bfloat16 train | 17.43 | 22.21 (hf_grouped_mm) | 1.27x | WIN | verified 0.008498702288413762 bar 0.1 |
| S8 | mixtral T8192 float32 forward | 11.53 | 13.87 (hf_eager_tf32) | 1.20x | WIN | verified 3.5832217864074172e-06 bar 0.0001788854381999832 |
| S8 | mixtral T8192 float32 train | 36.48 | 53.08 (hf_grouped_mm) | 1.46x | WIN | verified 3.5832217864074172e-06 bar 0.0001788854381999832 |
| S8 | qwen3 T2048 bfloat16 forward | 3.029 | 6.619 (hf_grouped_mm) | 2.18x | WIN | verified 0.012792017024562381 bar 0.1 |
| S8 | qwen3 T2048 bfloat16 train | 9.947 | 17.99 (hf_grouped_mm) | 1.81x | WIN | verified 0.012792017024562381 bar 0.1 |
| S8 | qwen3 T2048 float32 forward | 6.559 | 15.2 (hf_grouped_mm) | 2.32x | WIN | verified 3.2312944816763677e-06 bar 0.0001788854381999832 |
| S8 | qwen3 T2048 float32 train | 18.56 | 35.42 (hf_grouped_mm) | 1.91x | WIN | verified 3.2312944816763677e-06 bar 0.0001788854381999832 |
| S8 | qwen3 T512 bfloat16 forward | 1.072 | 2.587 (hf_grouped_mm) | 2.41x | WIN | verified 0.010226010541915503 bar 0.1 |
| S8 | qwen3 T512 bfloat16 train | 4.22 | 9.209 (hf_grouped_mm) | 2.18x | WIN | verified 0.010226010541915503 bar 0.1 |
| S8 | qwen3 T8192 bfloat16 forward | 9.592 | 15.91 (hf_grouped_mm) | 1.66x | WIN | verified 0.012792017024562381 bar 0.1 |
| S8 | qwen3 T8192 bfloat16 train | 48.68 | 1225 (hf_grouped_mm) | 25.17x | WIN | verified 0.012792017024562381 bar 0.1 |
| S8 | qwen3 T8192 float32 forward | 49.09 | 63.07 (hf_compile) | 1.28x | WIN | verified 3.2319600183286197e-06 bar 0.0001788854381999832 |
| S8 | qwen3 T8192 float32 train | 89.03 | 563 (hf_grouped_mm) | 6.32x | WIN | verified 3.2319600183286197e-06 bar 0.0001788854381999832 |

