# Locked pass of 2026-11-29 (commit 5c251b9f): PROVISIONAL

Verdict: PROVISIONAL. One locked pass on the reference PC (RTX 5070 Ti, clock locked, gpulock,
fpstrict on, first call float64 check on, baselines in the same process), 15:37 to 18:35 CT, before
the benchmark spec existed: the raw rows were not kept in the spec's format, so this folder holds
the per group results as the rescore of that day recorded them, word for word, and nothing else.
S7 ran on a Ryzen laptop CPU (G14), against torch eager in the same process.
These rows are replaced, not merged, by the first pass published under docs/BENCHMARKING.md.

| group | result (as recorded 2026-11-29) |
|---|---|
| S1 LLM training step | best Truestar side vs best of eager and torch.compile, bfloat16: mlp 1.17x AdamW and 1.21x SGD WIN; llama 1.05x and 1.08x TIE; encoder layer 0.90x and 0.89x LOSS; resnet18 0.75x LOSS (geomean 0.95x and 0.96x; was 8 of 8 LOSS) |
| S2 CNN / vision | resnet18 batch 16 SGD train 15.85 ms: 0.95x of max-autotune 15.14 (TIE), 1.03x of torch.compile, 0.72x of eager 11.41 |
| S3 attention fwd+bwd | bf16 D128 S4096 causal B4 H8: 11.64 ms, 1.70x of sdpa_efficient, 0.65x of cuDNN (not bitwise); bitwise; backward memory 97 MiB against 173 (efficient) and 225 (cuDNN) |
| S4 decode / serve | decode attention 20 rows: geomean 0.92x of the best baseline including graphed SDPA (9 TIE, 11 LOSS, was ~0.87x); decode block 18 rows: geomean 1.04x (4 WIN, 7 TIE, 7 LOSS); one block row refused by the host memory guard (TS1650, B8 N16384) |
| S5 GEMM | 24 rows, bitwise across schedules: fp32 mlp 3 WIN 1 TIE (up to 1.96x), fp32 llm/decode 1 WIN 1 TIE 1 LOSS, fp32 square 4 LOSS (0.78x to 0.94x), tf32 4 TIE 2 LOSS, half 4 TIE 3 LOSS (down to 0.68x) |
| S6 small batch / launch | ts best (graphs off or auto) vs eager: B1 0.76x, B3 0.64x, B64 1.37x; vs torch.compile reduce-overhead: 0.46x, 0.53x, 0.86x; host per call 51.6 us against eager 242 us |
| S7 CPU executor | first measurement (G14 Ryzen CPU), bitwise: mlp_fwd 0.30x and mlp_train 0.31x of torch eager LOSS, decode 0.96x and resnet18 1.00x TIE; torch.compile not runnable there (no C compiler) |
| S8 MoE | bf16 forward vs best of HF eager, grouped_mm and torch.compile: mixtral T2048 1.38x WIN, T8192 1.31x WIN; mixtral and qwen3 T512 still REFUSED by the float64 check (0.784 vs 0.1, as on 11-28); qwen3 T2048/T8192 and all float32 rows errored in Triton compile during the PC memory pressure: rerun pending |
