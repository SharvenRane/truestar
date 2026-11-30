# Day one on a new chip

Author: Sharven Rane. Written 2026-11-28.

When time on a new accelerator becomes available, one command gives one result row: every case
verified against float64 on its first call, checked bitwise run to run and batch invariant, and timed
against eager PyTorch on the same device. This page lists exactly what to run on each platform, what
was checked here without the hardware, and what is still unknown.

```
PYTHONPATH=src python scripts/dayone.py --platform <cuda|rocm|metal|tpu|cpu> --out dayone-<name>
```

Output: `<out>/dayone.json` (every case, the environment, the commit) and `<out>/ROW.md` (one
Markdown table line). Exit 0 every case passed, 1 a case failed, 2 the platform is not there.

What a row means (code: `src/truestar/dayone.py`, tests: `tests/test_dayone.py`):

| column | how it is decided |
|---|---|
| verified vs float64 | the compiled program's first call ran its float64 checks (a miss raises, so the case fails); `verify_s` above zero is recorded as evidence |
| bitwise repeat | three more calls on the same input give the same bytes as the first |
| batch invariant | compiled deterministic; each of 8 rows computed alone at batch 1 has the same bytes as inside the batch of 8 |
| fallbacks | ops of the program not on Truestar kernels |
| speed vs eager | geometric mean over cases of eager time over Truestar time, batch 32, median of 20 calls after warm up, same device and dtype |

Cases: an MLP (256, 512, 512, 64 with GELU and ReLU), a two layer pre norm causal transformer
(width 64, 4 heads, sequence 64), and a small CNN (two 3 x 3 convs, max pool, linear), in float32
plus float16 and bfloat16 where the device has them (cuda, rocm: all three; metal: float32 and
float16; cpu: float32). On a TPU there is no Truestar kernel path: the fixed numerics battery runs
under JAX instead (below).

## Checked here without the hardware

| platform | check | command | result (2026-11-28) |
|---|---|---|---|
| NVIDIA sm_80, sm_90 | Triton's NVIDIA backend compiles the 19 loop shapes of `rocm_cases` planned with the target's SMs and shared memory; ptxas -v gives registers and spills | `PYTHONPATH=src python scripts/nv_compile_matrix.py --targets sm_80,sm_90 --json nv.json` | 38 of 38 compile and fit shared memory (Linux, Triton 3.7.1, ptxas 12.8); default configs that spill: sm_80 attention float32 d64 17380 B, attention float16 d128 208 B and d64 12 B, linear 1024 float32 120 B, conv 3 x 3 float32 28 B; sm_90 attention float32 d64 1420 B, linear 1024 float32 144 B (no relief ladder on NVIDIA yet) |
| NVIDIA sm_80, sm_90 | every default Lumen GEMM schedule (72 per target: float16 and bfloat16 mma, float32 FMA and TF32) generated, validated, assembled by the pinned ptxas with --fmad=false | same script | 144 of 144 assemble, no spills |
| AMD gfx942 (MI300X) | Triton's AMD backend compiles the 19 loop shapes, LDS and scratch checked | `PYTHONPATH=src python scripts/rocm_compile_matrix.py --targets gfx942` | 57 of 57 for gfx942, gfx1100, gfx1103 (rerun 2026-11-28 on the CPU server) |
| AMD RDNA3 | real hardware: Radeon 780M | docs/ROCM.md section 7 | first run 186 passed |
| CPU | the day one harness itself, end to end on the CPU executor | `PYTHONPATH=src python scripts/dayone.py --platform cpu` | tests/test_dayone.py |

Codes: TS887 (an NVIDIA ahead of time build failed or its PTX names another chip), TS888 (shared
memory above the target's per block limit), TS889 (built, not run: unverified until it runs).
Target numbers: CUDA Programming Guide, compute capabilities appendix (163 KB per block on 8.0,
227 KB on 9.0, with opt in) and the A100 and H100 whitepaper (108 and 132 SMs).

## Cloud NVIDIA: A100 (sm_80), H100 (sm_90), any other CUDA GPU

Needs: a Linux machine with the GPU, a driver new enough for CUDA 12.8, Python 3.12.

```
git clone <bundle or repo> truestar && cd truestar
python -m pip install "torch==2.11.0" "triton==3.7.1" numpy numba pytest pytest-timeout
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
PYTHONPATH=src python scripts/dayone.py --platform cuda --out dayone-$(hostname)
PYTHONPATH=src python scripts/nv_compile_matrix.py --targets sm_80 --json nv.json   # or sm_90
PYTHONPATH=src python -m truestar fingerprint --json fp.json                          # cross chip bits
```

Then, if time is left: the GPU half of the suite (`python -m pytest -q -k "cuda or gpu" tests`,
about an hour on the reference GPU) and the gate benchmark scripts (scripts/bench_*.py). Copy back
`dayone-*`, `nv.json`, `fp.json`, and stop or destroy the instance (a stopped instance with a disk
may still bill). On Modal the same commands run through `scripts/modal_gpu.py` (prints the cost
first, `--max-usd` caps it).

Unknown until it runs: Hopper's wgmma path in Triton (compiled here for sm_90a, never executed),
TMA, speed of every default config (planned with 108 and 132 SMs, never timed).

## AMD Instinct MI300X (ROCm, gfx942)

Needs: an MI300X instance with a ROCm image (AMD Developer Cloud droplet), torch with a HIP version.
docs/ROCM.md section 5 has the droplet steps.

```
python3 -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
python3 -m pip install numpy numba pytest pytest-timeout
PYTHONPATH=src python3 scripts/dayone.py --platform rocm --out dayone-mi300x
PYTHONPATH=src python3 scripts/rocm_validate.py --out rocm-results          # kernel tests, matrix, bench
```

Copy back `dayone-mi300x` and `rocm-results`, then destroy the droplet (a powered off droplet is
still billed). Unknown until it runs: MFMA results against float64, wave64 relief ladder choices,
TF32 (xf32) on gfx942, every timing.

## Apple GPU (Metal)

Needs: a Mac with Apple silicon, macOS 14 or newer, torch with MPS. Renting one needs the owner's yes.

```
python3 -m pip install torch numpy numba pytest
PYTHONPATH=src python3 scripts/dayone.py --platform metal --out dayone-m2
PYTHONPATH=src python3 scripts/metal_e2e.py --json metal-e2e.json
```

The Metal backend emits `fp contract(off)` (NEXT_QUEUE smallfix); the first real Mac day should
confirm that the bits stay the same with contraction off, and that erf meets its bar (METAL.md
section 6). No bfloat16 case on Metal.

## Google TPU (JAX, XLA)

Truestar has no kernel path on a TPU. What it has is the numerics battery (docs/TPU.md): 18 seeded
cases under JAX on the TPU and on JAX's CPU, judged against a float64 reference it computes itself.
Free path: a Kaggle TPU v5e notebook or kernel (already queued as `sharvenrane/truestar-tpu-battery`;
never repush it while it waits). On a TPU VM (Research Cloud, if granted):

```
python3 -m pip install "jax[tpu]" numpy
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu    # the judge imports it
PYTHONPATH=src python3 scripts/dayone.py --platform tpu --out dayone-tpu
```

A TPU row counts a case as passed when it is within budget or flagged reduced precision (TS902:
float32 matmul at JAX's default precision is one bfloat16 pass, a fact about the TPU that the row
reports) and bitwise stable over its 6 calls. Divergent, raised or unstable cases fail it. The batch
invariant column is n/a.
