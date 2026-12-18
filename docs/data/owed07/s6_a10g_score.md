# S6 v2 gate pass on the A10G (g5.2xlarge, 1410 MHz lock), commit d8ce4bbb6, 2026-12-16

Scored with scripts/scoring_v2_gate.py over the 100 rows of v2_S6.json (one gate pass, sets ts, pt, jx). Second chip record, not the ranking chip. Times in us (lower is better).

#### S6 ts

| row | Truestar | PyTorch | JAX | Truestar | PyTorch | JAX |
|---|---|---|---|---|---|---|
| hostpath pipelined decode B1 N1024 | 11.67 | 16.7 | 70.66 | 1.432 WIN | 0.699 LOSS | 0.165 LOSS |
| hostpath pipelined decode B1 N4096 | 27.16 | 38.5 | 59.92 | 1.418 WIN | 0.705 LOSS | 0.453 LOSS |
| hostpath pipelined decode B8 N1024 | 42.16 | 48.98 | 82.57 | 1.162 WIN | 0.861 LOSS | 0.511 LOSS |
| hostpath pipelined decode B8 N4096 | 152.7 | 147.4 | 155.5 | 0.965 TIE | 1.036 TIE | 0.948 LOSS |
| hostpath pipelined mlp B3 | 123.5 | 135.8 | 135.5 | 1.097 TIE | 0.910 LOSS | 0.912 LOSS |
| hostpath pipelined mlp B64 | 207.4 | 249.3 | 228.3 | 1.101 TIE | 0.832 LOSS | 0.909 LOSS |
| launchpath B1 | 121.9 | 129.8 | 115.1 | 0.944 LOSS | 0.887 LOSS | 1.059 TIE |
| launchpath B3 | 123.2 | 135.1 | 135.4 | 1.097 TIE | 0.912 LOSS | 0.910 LOSS |
| launchpath B64 | 207.4 | 259.7 | 228.3 | 1.101 TIE | 0.798 LOSS | 0.908 LOSS |

#### S6 pt

| row | Truestar | PyTorch | JAX | Truestar | PyTorch | JAX |
|---|---|---|---|---|---|---|
| pt tiny_mlp B1 fp32 512x3 | 18.45 | 21.81 | 72.31 | 1.182 WIN | 0.846 LOSS | 0.255 LOSS |
| pt optloop100 adamw cuda_graph mlp256 B64 | 1.879e+04 | 1.534e+04 | 1.099e+04 | 0.585 LOSS | 0.716 LOSS | 1.396 WIN |

#### S6 jx

| row | Truestar | PyTorch | JAX | Truestar | PyTorch | JAX |
|---|---|---|---|---|---|---|
| jx tiny_mlp B1 bf16 jit_dispatch 128-512-512-128 | 13.74 | 16.71 | 77.72 | 1.216 WIN | 0.822 LOSS | 0.177 LOSS |
| jx fori100 sgd mlp256 B64 | 1.458e+04 | 1.264e+04 | 9144 | 0.627 LOSS | 0.723 LOSS | 1.383 WIN |
