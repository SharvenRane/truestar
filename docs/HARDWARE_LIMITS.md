# Hardware limits and the refusals that guard them

Each row is a documented limit of a GPU generation or of a runtime that a user hit (or would hit) as a
raw compiler, driver or watchdog error. For each one Truestar detects the hardware or version first and
either works around it with the same bits or refuses with a named code before anything is compiled or
launched. Every limit is checked against the vendor's own text; the link and the section are given.
`tests/test_hardware_limits_doc.py` checks that every code below is registered and every named
function exists.

Sources read on 2026-12-07: CUDA Programming Guide (CUDA 13.4.1 archive), PTX ISA 9.5, PyTorch 2.15
`torch.distributed` reference.

| limit | source | affected | detection | what Truestar does |
|---|---|---|---|---|
| shared memory per thread block: 64 KB on compute capability 7.5 (T4); 99 KB on 8.6, 8.9 and 12.x; 163 KB on 8.0; 227 KB on 9.0 | [CUDA Programming Guide 5.1, Table 31 "Memory Information per Compute Capability", row "Maximum amount of shared memory per thread block"](https://docs.nvidia.com/cuda/archive/13.4.1/cuda-programming-guide/05-appendices/compute-capabilities.html) | sm_75 most of all: the float32 attention defaults asked for 69632 to 122880 B | `truestar.kernel.triton_backend._sm75`, `_device_cc`; `same_bits_shrinks` | sm_75 plans attention at most 64 x 32 with 4 warps and 1 stage (16 x 32 at float32 head dim above 64); any kernel still over the limit drops pipeline stages or query rows only where that keeps the bits, else `ConfigResourceError` TS700 names the bytes needed and allowed (never a raw Triton OutOfResources) |
| `cp.async` requires sm_80 | [PTX ISA 9.7.10.28.3.1 cp.async, Target ISA Notes: "Requires sm_80 or higher."](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async) | sm_75, sm_70 | `truestar.lumen.errors.require_sm80_forms` (`SM80_FORMS`) on the PTX text and the target arch | TS1600 before ptxas runs; Triton keeps the call |
| `mma` with `.bf16` (m16n8k8, m16n8k16) and `.tf32` (m16n8k4, m16n8k8), and `.f16` m16n8k16, require sm_80 | [PTX ISA 9.7.16.5.14 mma, Target ISA Notes](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) | sm_75, sm_70 | `require_sm80_forms` (`.bf16`, `.tf32`); `truestar.lumen.mma.native_model` has no tensor core model below sm_80 | TS1600 (Lumen PTX), TS1602 (no tensor core model, was a bare KeyError 'sm_75'); same bits mode (portable tensor cores) refuses an NVIDIA GPU below sm_80 with TS1331 in `truestar.kernel.compiler.compile`; the CRT int8 matmul refuses with TS1430 |
| `max.NaN` and `min.NaN` require sm_80 | [PTX ISA 9.7.3.12 max (and 9.7.3.11 min), Target ISA Notes: "max.NaN requires sm_80 or higher."](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-max) | sm_75, sm_70 | `require_sm80_forms` (`.NaN`) | TS1600; the Triton row kernels keep the call |
| `cvt` to `.e4m3x2` / `.e5m2x2` and float8 `mma` require sm_89 | [PTX ISA 9.7.10.24 cvt, Target ISA Notes: "cvt with .e4m3x2/.e5m2x2 requires sm89 or higher."; 9.7.16.5.14 mma: ".e4m3 and .e5m2 alternate floating point type mma operation requires sm_89 or higher."](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt) | sm_75, sm_80, sm_86 (T4, A100, A10G) | `truestar.quant.kernels._need_cc` with `FP8_MIN_CC` = (8, 9); the float8 KV cache decode in `truestar.kvquant` | TS1890 before anything compiles (was Triton's CompilationError "type fp8e4nv not supported in this architecture") |
| NCCL collectives abort at the process group timeout, 10 minutes by default for NCCL (30 for other backends), and the process crashes | [PyTorch 2.15 torch.distributed, `init_process_group`, `timeout`: "Default value is 10 minutes for NCCL and 30 minutes for other backends. This is the duration after which collectives will be aborted asynchronously and the process will crash."](https://docs.pytorch.org/docs/2.15/distributed.html) | any multi GPU job whose first call float64 checks on one rank run longer than the timeout (a 124M GPT data parallel step on 2 x T4, 2026-11-29) | first calls: `truestar.fitting.Step._fresh_call`; pipeline: `truestar.parallel.pipeline.PipelineStep._first_call_meet` | data parallel replicas meet through the key value store after every first call (`truestar.fitting.Step._met`) and the pipeline stages meet pair by pair before every send and receive of a first call step (`truestar.parallel.pipeline._PairMeet`), with the first call wait (6 h) and heartbeats instead of the collective timeout; a refusal travels with its code (ReplicaRefused), a dead or hung rank is TS1821 (`truestar.parallel.devices.DeviceComm.rendezvous`) |

## Real T4 results (2026-12-16) and what stays open

* Measured 2026-12-16 on a real T4 (AWS g4dn.12xlarge, Triton 3.9.0, torch 2.15.0+cu132):
  `tests/test_t4_refusals.py` passed, so float32 attention at head dim 128 gives the same bits at 16
  and 32 query rows (4 warps) there. Not measured at other Triton versions.
* On the Kaggle T4 (Triton 3.6.0) the symbolic and static batch means differed (`tests/test_mean_symbolic.py`);
  on the real T4 above (Triton 3.9.0) they agree, so the T4 itself is not the cause. Triton 3.6.0 was
  not rerun on that box.
* The first call meetings over NCCL (`tests/test_pipeline_first_call.py`,
  `tests/test_first_step_meeting.py`, ranks on `cuda:0` and `cuda:1`) passed on the same box.
* One default matmul (`tests/test_nvladder_gpu.py`, BM 128, BN 64, 8 warps, 2 stages) is TS700 on the
  real T4: the sm_75 code from Triton needs more shared memory than the simulation predicts. A named
  refusal, not a crash; a T4 tile for it would change bits on the T4 only (owner call).
