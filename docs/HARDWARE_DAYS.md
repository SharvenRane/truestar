# Hardware days: what to run the hour a new accelerator is available

Written 2026-11-30. Commands per chip for A100, H100, B200, MI300X, MI355X and
TPU, written so a rented machine does only useful work and is released right after. The one
command driver is `scripts/hwday.py`; day one rows are docs/DAY_ONE.md; cross vendor bits are
docs/CROSS_VENDOR.md; the TPU path is docs/TPU_BACKEND.md.

## Common to every rented GPU

```
git clone <bundle or repo> truestar && cd truestar          # the integration head being proven
python -m pip install "torch==2.11.0" "triton==3.7.1" numpy numba pytest pytest-timeout   # CUDA 12.8+ driver
PYTHONPATH=src python scripts/hwday.py --platform cuda --plan                              # what will run, minutes
PYTHONPATH=src python scripts/hwday.py --platform cuda --budget-min 50 --out hw-<gpu>
```

`hwday.py` runs, in this order and inside the budget: environment and driver record; the cross
vendor bits of the 19 case matrix (`xvendor_bits.py run`) and their comparison against the
committed RTX 5060 and Radeon 780M files (expect 19 of 19 equal); whole programs in the mode
(`xvendor_programs.py`); the day one row (`dayone.py`); the cross chip fingerprint; the FP8
training step speed (`bench_fp8train.py`, CUDA); the FP4 training recipe (`fp4_recipe.py`, when the
checkout has it); then the GPU tests of the mode. A step whose expected minutes no longer fit is
recorded as skipped, never started. It ends by writing `hw-<gpu>.tar.gz`. Copy it home, then stop
or destroy the machine: a stopped instance with a disk, or a powered off droplet, still bills.

## NVIDIA A100 (sm_80) and H100 (sm_90)

Ready here: compile only builds of all 19 loop shapes and of the cross vendor mode for sm_80 and
sm_90 (docs/DAY_ONE.md table). What only the hardware answers: Hopper wgmma at run time for the
exact blocks (expected equal: the blocks are integer), the tile choices on 108 and 132 SMs, every
timing. Portable tensor cores were already bitwise equal on A10G, L4 and H100 (docs/PORTABLE_TC.md).

```
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
PYTHONPATH=src python scripts/hwday.py --platform cuda --budget-min 50 --out hw-h100
```

## NVIDIA B200 (sm_100)

Ready here: `nvaot` knows sm_100 (148 SMs, 227 KB per block); compile only builds through
`scripts/nv_compile_matrix.py --targets sm_100` and `scripts/xvendor_targets.py --targets sm_100`
(results in the hardware report). The 5070 Ti and 5060 are sm_120, which has no tensor memory, so
nothing here has run tcgen05 code: Triton's own lowering decides whether a dot uses it. The exact
blocks are integer dots, so their bits cannot change; the float32 FMA rows are the first to read.
Same command as above with `--out hw-b200`; also read `fp8train` and `fp4train` first, since FP4
tensor cores exist only from sm_100 on.

## AMD Instinct MI300X (gfx942) and MI355X (gfx950)

Needs a ROCm build of torch (docs/ROCM.md section 5 for the droplet steps).

```
python3 -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
PYTHONPATH=src python3 scripts/hwday.py --platform rocm --budget-min 50 --out hw-mi300x
```

First thing to read: the float32 rows of `xvendor_vs_5060` (linear_1024_float32,
linear_m16_k8192_*, conv3x3_float32, attention_d64_float32). On CDNA a float32 `tl.dot` may compile
to MFMA float32 instructions whose internal summation is not the FMA chain of RDNA and NVIDIA;
`scripts/xvendor_targets.py` reports the matrix instructions in the ISA per case without hardware.
If they differ, the fix is to force those dots onto the FMA path in the mode on CDNA. Known before
the run: attention_causal_d64_float16 in the mode does not compile for gfx942 (TS881, Triton's AMD
backend at the exact QK block); that case runs without the mode until it is fixed. MI355X adds 160
KiB LDS per CU and MXFP4 and MXFP6 matrix instructions, which the FP4 recipe can use once Triton
exposes them on gfx950.

## Google TPU (Kaggle v5e now, TPU Research Cloud when granted)

Kaggle (private kernel, batch queue of 10 to 24 hours, never repush a queued kernel):
`<research>/tpu/samebits_2026-11-30` (kernel `sharvenrane/truestar-tpu-samebits`,
dataset `sharvenrane/truestar-tpu-samebits-src`). On a TPU VM:

```
pip install "jax[tpu]" numpy pytest torch --index-url https://download.pytorch.org/whl/cpu   # torch: inputs only
PYTHONPATH=src python3 -m pytest -q tests/test_tpu_ieeeint.py
PYTHONPATH=src python3 scripts/tpu_xvendor_bits.py run xv_tpu.json
python3 scripts/xvendor_bits.py compare docs/cross_chip/xvendor_rtx5060.json xv_tpu.json
PYTHONPATH=src python3 scripts/dayone.py --platform tpu --out dayone-tpu                    # numerics battery
```

## Conditional: AWS Trainium and Intel XPU

Not started, by plan: only when credits land for them or a user asks. What the work would be, so it
can be sized then:

* Trainium (Neuron SDK, native PyTorch through TorchNeuron since PyTorch 2.10, open NKI kernel
  language): the TPU approach carries over directly, since `truestar.tpu.same_bits` is a JAX/XLA
  program; Neuron also compiles XLA. First step on a trn instance: run `tpu_xvendor_bits.py` under
  JAX's Neuron plugin and compare the hashes. Own kernels in NKI would be the second step.
* Intel XPU (Arc and Data Center GPUs, PyTorch XPU, Triton's Intel backend): Truestar's Triton
  kernels are the natural path. First step: `scripts/xvendor_bits.py run` on an XPU torch with the
  Intel Triton backend and compare, as for AMD.
