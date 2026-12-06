# Benchmark rows 2026-12-06_7b001cff

Spec: docs/BENCHMARKING.md (version 1). Raw rows as the scripts wrote them.

| file | script | verdict | reasons | baselines not run |
|---|---|---|---|---|
| S3_bfhf_r2.json | bench_attention_fwdbwd.py | QUOTABLE |  |  |
| S3_fp32.json | bench_attention_fwdbwd.py | QUOTABLE |  |  |
| S4_decode.json | bench_decode_gap.py | QUOTABLE |  |  |
| S5_gemm_half_900.json | bench_lumen_gemm.py | QUOTABLE |  |  |
| S8_moe.json | moe_routed_bench.py | QUOTABLE |  |  |
| A2_memory_v2.json | bench_memory.py | QUOTABLE |  |  |
| S1_train_adamw.json | bench_train_amp.py | QUOTABLE |  |  |
| S1_train_sgd.json | bench_train_amp.py | QUOTABLE |  |  |
| S5_gemm_fp32_900.json | bench_lumen_gemm.py | QUOTABLE |  |  |
| S5_gemm_tf32_1200.json | bench_lumen_gemm.py | QUOTABLE |  |  |
| S6_hostpath.json | bench_hostpath.py | QUOTABLE |  |  |
| S6_launchpath.json | bench_launchpath.py | QUOTABLE |  |  |
| A1_compile_cold.json | bench_compile_cold.py | QUOTABLE |  |  |
| A8_dataloader.json | bench_dataloader.py | QUOTABLE |  |  |
| S2_conv_bwd.json | bench_conv_bwd.py | QUOTABLE |  |  |
| S2_gapinfer.json | bench_gapinfer.py | QUOTABLE |  |  |
| S2_train.json | bench_train.py | QUOTABLE |  |  |
| S7_cpu.json | bench_cpu.py | QUOTABLE |  |  |

## A2_memory_v2.json: A2 memory, 15 WIN / 2 TIE / 0 LOSS

| group | case | batch | budget | verdict | ratio | Truestar side | baseline side | note |
|---|---|---|---|---|---|---|---|---|
| A2 memory | MLP 1024-2048x2-1000 | 1 |  | TIE | 1.000 | truestar_reuse | eager_no_grad |  |
| A2 memory | MLP 1024-2048x2-1000 | 64 |  | WIN | 1.539 | truestar_split | eager_no_grad |  |
| A2 memory | MLP 1024-2048x2-1000 | 256 |  | WIN | 2.502 | truestar_split | eager_no_grad |  |
| A2 memory | TransformerEncoderLayer d256 seq128 | 1 |  | TIE | 1.000 | truestar_reuse | eager_no_grad |  |
| A2 memory | TransformerEncoderLayer d256 seq128 | 8 |  | WIN | 3.200 | truestar_split | eager_no_grad |  |
| A2 memory | TransformerEncoderLayer d256 seq128 | 64 |  | WIN | 3.200 | truestar_split | eager_no_grad |  |
| A2 memory | resnet18 224px | 1 |  | WIN | 6.917 | truestar_reuse | eager_no_grad |  |
| A2 memory | resnet18 224px | 16 |  | WIN | 12.365 | truestar_split | eager_no_grad |  |
| A2 memory | resnet18 224px | 64 |  | WIN | 12.686 | truestar_split | eager_no_grad |  |
| A2 memory | causal attention d256 h8 seq512 | 1 |  | WIN | 1.200 | truestar_reuse | eager_no_grad |  |
| A2 memory | causal attention d256 h8 seq512 | 8 |  | WIN | 2.857 | truestar_split | eager_no_grad |  |
| A2 memory | causal attention d256 h8 seq512 | 32 |  | WIN | 3.077 | truestar_split | eager_no_grad |  |
| A2 memory | MLP 1024-4096-1024 SGD momentum B64 | 64 |  | WIN | 9.230 | truestar_donate_nomonitor | eager_optim_in_backward |  |
| A2 memory | LM 6 layers d256 B16 seq128 | 16 | none | WIN | 1.430 | truestar_recompute_min | eager_checkpoint |  |
| A2 memory | LM 6 layers d256 B16 seq128 | 16 | 75% of the peak | WIN | 1.430 | truestar_recompute_min | eager_checkpoint |  |
| A2 memory | LM 6 layers d256 B16 seq128 | 16 | 50% of the peak | WIN | 1.430 | truestar_recompute_min | eager_checkpoint |  |
| A2 memory | LM 6 layers d256 B16 seq128 | 16 | 35% of the peak | WIN | 1.430 | truestar_recompute_min | eager_checkpoint |  |
