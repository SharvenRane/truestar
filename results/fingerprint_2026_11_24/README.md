# Cross GPU fingerprints of 2026-11-24

Raw `truestar fingerprint` files behind two lines of the README Correctness section. Every file is
the unedited JSON the harness wrote; only the file names were changed. `python count_rows.py`
recounts both tables from the files with the standard library alone.

Code: development commit `9a9ad96` of 2026-11-24 (version string 0.1.0, one day before the 0.1.0
release), which is not in the public history because releases are squashed. The portable tensor
core run used `9a9ad96` plus the uncommitted portable tensor core change, labelled
`9a9ad96+tcexact` in each file; that change was committed the same night and shipped in 0.1.0.
Every cloud file ran on Modal (gVisor) with PyTorch 2.11.0+cu130 and Triton 3.7.1; the laptop file
ran on Windows 11 with PyTorch 2.11.0+cu128 and Triton 3.7.1. Cases: mlp, transformer, resnet18 and a
llama style decode step at batch 1, 7, 64 and 256 in float32, TF32, float16 and bfloat16, each row
run twice (equal run to run in every file).

## portable_tc: portable tensor cores on A10G, L4 and H100

| file | GPU |
|---|---|
| portable_tc/fp_A10G.json | NVIDIA A10G, sm_86, 80 SMs |
| portable_tc/fp_L4.json | NVIDIA L4, sm_89, 58 SMs |
| portable_tc/fp_H100.json | NVIDIA H100 80GB HBM3, sm_90, 132 SMs |

| arm | half and TF32 rows equal on all three | float32 rows equal on all three |
|---|---|---|
| `truestar_portable` (`portable_tensor_cores=True`, implies `deterministic=True`) | 48 of 48 | 16 of 16 |
| `truestar_det` (`deterministic=True`, plain tensor cores) | 3 of 48 | 19 of 19 |

The portable mode is opt in: the `truestar_portable` arm turns it on, the other arms leave it off.

## xchip: deterministic float32 on five GPUs

| file | GPU |
|---|---|
| xchip/fp_det_rtx5060_laptop.json | NVIDIA GeForce RTX 5060 Laptop GPU, sm_120, 26 SMs |
| xchip/fp_det_A10.json | NVIDIA A10, sm_86, 72 SMs (Modal's A10G request was served by an A10 in this run) |
| xchip/fp_det_L4.json | NVIDIA L4, sm_89, 58 SMs |
| xchip/fp_det_L40S.json | NVIDIA L40S, sm_89, 142 SMs |
| xchip/fp_det_H100.json | NVIDIA H100 80GB HBM3, sm_90, 132 SMs |

Arm `truestar_det` only. float32 rows of the four cases equal on all five GPUs: 16 of 16 (mlp 4,
transformer 4, resnet18 4, llama_step 4). The three `legacy_*` float32 rows differ between the laptop
and the four cloud GPUs (which agree with each other) because the laptop file loaded older weights and
inputs for them (`data.legacy_*.source` is `loaded`, the weight and input hashes differ), so those
rows do not compare chips. Half and TF32 rows: 3 of 48 equal on all five; A10, L4 and L40S agree with
each other and H100 agrees with the laptop, the split that the portable tensor cores close.
