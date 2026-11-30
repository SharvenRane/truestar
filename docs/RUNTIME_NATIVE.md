# The torch free runtime (phase D, stages D0 and D1)

> **EXPERIMENTAL in 0.2.** The native tier (`truestar.runtime` tensors, allocators, DLPack exchange,
> CUDA driver and Triton launcher) is a preview: nothing in the compiler or executor uses it yet,
> its API may change without a deprecation period, and it is not covered by the release's numeric
> guarantees. Two lifetime bugs found in review were fixed before 0.2 (a host view outliving its
> pool block or DLPack producer, and a pool block reused across streams before a side stream
> launch finished); see the CHANGELOG. The D0 guarantee below (`import truestar` without torch) is
> not experimental.

Truestar is moving to its own tensor runtime so that `pip install truestar` will not need torch
(design: PHASE_D_DESIGN.md in the research repo, owner decisions of 2026-11-25). This page covers
what exists after D0 and D1: the no-torch import guarantee and CI job, and the new modules under
`truestar.runtime`. Nothing in the compiler or executor uses them yet. Rewiring the executor is D2
and later.

## D0: `import truestar` never imports torch

* `import truestar` and the torch free entry points (`truestar.codes`, `truestar.deps`,
  `truestar.kernel`, `truestar.runtime` and every module listed below) load without torch.
  `truestar.runtime` used to import its CUDA graph layer eagerly. Its names (`capture`, `timing`,
  ...) are now imported on first use and behave as before.
* `truestar.kernel.rocm.hip_version()` returns None when torch cannot be imported, so
  `truestar.kernel.compile(..., "cuda")` works in a process without torch.
* `tests/test_no_torch_import.py` runs each entry point in a fresh interpreter with a meta path
  finder that raises on any torch import, and again with torch installed and unblocked (checking
  `sys.modules`). A failure names the chain of Truestar modules that pulled torch in. A static
  check keeps module level torch imports out of the native tier's files. `test_report_torch_chains`
  prints the chains of the modules that still need torch, which is the work queue for later stages:

  | module | chain today |
  |---|---|
  | truestar.ir | truestar.ir, truestar.ir.core |
  | truestar.interop | truestar.interop, truestar.interop.dlpack |
  | truestar.frontend | truestar.frontend, truestar.frontend.ops |
  | truestar.compiler | truestar.compiler, truestar.compiler.executor |
  | truestar.check | truestar.check |
  | truestar.rng | truestar.rng |
  | truestar.runtime.graphs | truestar.runtime.graphs |

* CI: `.github/workflows/no-torch.yml` (job `notorch`) runs on ubuntu, windows and macos with
  Python 3.12. It creates a fresh venv, runs `pip install --no-deps .` plus numpy, sympy and
  pytest, fails if torch is present, imports from outside the checkout, and runs the two test files
  above. Until D7 changes the declared dependencies, the job installs without them. It runs on
  pushes to `ci/no-torch-**` branches or by hand.

## D1: the modules

| module | what it is |
|---|---|
| `truestar.runtime.tensor` | `DType` (float64/32/16, bfloat16, float8 e4m3fn/e5m2/e8m0fnu, int8 to int64, uint8 to uint64, bool), `Device`, `Buffer`, `Tensor` |
| `truestar.runtime.cuda` | own ctypes binding to the CUDA driver API |
| `truestar.runtime.hip` | the same for AMD HIP. **Written, unverified** (no AMD hardware yet), warns when used |
| `truestar.runtime.alloc` | planned arena (`plan_arena`, `check_plan`, `Arena`) and caching pool (`CachingPool`, `default_pool`) |
| `truestar.runtime.cpu` | NumPy backed CPU memory, 64 or 256 byte aligned, a synchronous stand in stream |
| `truestar.runtime.transfer` | host and device copies, fills |
| `truestar.runtime.dlpack` | DLPack export and import, zero copy, on ctypes |
| `truestar.runtime.triton_launch` | Triton launches on runtime Tensors without torch, plus `run_kernel_ir` for Truestar kernel IR kernels |
| `truestar.runtime.errors` | the error classes and codes TS1590 to TS1597 |

### Tensor

`Tensor(buffer, offset, shape, strides, dtype, ready)`: the offset is in bytes and the strides are
in elements. Views (`reshape` of a contiguous tensor, `permute`, `transpose`, `T`, `expand`,
`[...]` with ints and positive step slices) only change metadata. These are refused with
TensorError (TS1593): negative strides, a view reaching outside its buffer, a dtype or device
mismatch in `copy_`, and a reshape of a non contiguous view. There is no implicit cast and no
implicit device move. `data_ptr()` is buffer address plus offset, and `str(dtype)` is the dtype
name, so Triton's launcher and specializer accept a Tensor directly (checked: `*fp32`, `*bf16`,
`*i64`). `numpy()` on the CPU is a zero copy view. On CUDA it waits for `ready`, then copies.
bfloat16 and float8 host views hold the bits (uint16, uint8), never converted values (owner
decision: no ml_dtypes). `from_numpy(a, dt=...)` reinterprets bits and never casts.

### CUDA driver binding

ctypes over `nvcuda.dll` or `libcuda.so.1` only: no toolkit, no cuda-python, no torch. It covers:

* initialization and devices: name, memory, SM count, compute capability, shared memory
* the primary context, the same one Triton uses
* `cuMemAlloc`/`cuMemFree` and the stream ordered `cuMemAllocAsync`/`cuMemFreeAsync`
* pinned host memory
* async host to device, device to host and device to device copies, plus `cuMemsetD8Async`
* non blocking streams, and events with or without timing
* module loading from PTX or cubin, and `cuLaunchKernel`

The driver floor is CUDA 12.0 (owner decision 7). An older or missing driver raises
DriverUnavailable (TS1590). Each device has one compute stream and one copy stream, both non
blocking, so no kernel lands on the legacy default stream. `TRUESTAR_CUDA_LIBRARY` overrides the
library path.

### Transfers

Pageable host memory is never handed to an async copy. Host to device copies go through a pinned
staging buffer that stays alive until its copy's event completes. Device to host copies stage
through pinned memory and wait for completion before returning. Each copy waits on the source's
`ready` event on the copy's stream and records the destination's `ready`.

### Allocators

* **Planned arena.** A program's buffers are given as `Request(name, nbytes, start, end)`, live
  from step `start` to `end` inclusive. `plan_arena` runs greedy first fit over four orderings
  (largest first, size times lifetime, start step, longest lived) and keeps the smallest arena.
  Every offset is a multiple of 256. `check_plan` is an independent O(n log n) sweep: offsets
  aligned, reserved sizes cover the requests, buffers live at the same time do not overlap, and
  the arena size is exactly the highest end offset. `Arena` takes exactly `plan.size` bytes in one
  allocation (`bytes_mapped == plan.size`). Inside `with arena.call():` a release is deferred to
  the end of the call. Released views raise UseAfterFree (TS1596). The VMM backed arena and
  admission (TS420 before launch) are D3.
* **Caching pool.** Blocks are kept by size class: 512 byte steps up to 1 MiB, then 1 MiB steps.
  A block is reused on the same stream first. On another stream, reuse waits for the event
  recorded at the free. Inside `with pool.call():` a freed block is not reused until the call ends,
  and nothing goes back to the driver, because a driver free synchronizes the device. Memory is
  returned only at a call boundary, by `trim()` or when cached bytes pass the fixed
  `release_threshold` (1 GiB on a GPU, 256 MiB on the CPU, reported in `stats`). `default_pool`
  is the process wide pool behind `empty`, `zeros`, `from_numpy` and kernel outputs.

### DLPack

`Tensor.__dlpack__(stream=, max_version=, dl_device=, copy=)` returns a capsule:

* a `DLManagedTensorVersioned` when the consumer asks for version 1 or later, otherwise a legacy
  `DLManagedTensor`
* layouts and type codes from dlpack.h 1.3
* the capsule keeps the Tensor alive until the consumer's deleter runs; an unconsumed capsule runs
  the deleter itself
* on CUDA the consumer's stream waits for `ready`, or the host waits when no stream is given

`dlpack.from_dlpack(x)` borrows the producer's memory:

* it renames the capsule `used_...` and runs the producer's deleter when the buffer is released
* it accepts CPU, CUDA host and CUDA devices
* it refuses (TS1594) lanes other than 1, unknown dtypes and negative strides

Tested zero copy, with pointer equality, both ways with NumPy (CPU) and both ways with PyTorch (CUDA
and CPU).

### Triton without torch

The pinned Triton 3.7.1 (triton-windows 3.7.1.post27 on this machine) imports torch in
`GPUDriver.__init__`, for the current device, the current stream and the capability. Its launcher
(`extractPointer` in `driver.c`) accepts an int, or any object with `data_ptr()`, so the shim of
owner decision 4 lives in the driver object. `TruestarCudaDriver` subclasses Triton's `CudaDriver`,
skips that constructor and answers those questions from `truestar.runtime.cuda`. It is installed
the first time a runtime launch needs it and is never installed at import:

* inside `use_stream(s)`, kernels go to `s`
* outside it, a process with an initialized torch gets torch's current stream and device, exactly
  as Triton's own driver does, so existing torch based Truestar code launches as before
* without torch, kernels go to Truestar's compute stream

Triton's benchmarker and `triton.testing` stay torch only and raise TS1597 here.

Launch forms:

* `launch(fn, grid, *tensors_and_ints, **meta)`: a `@triton.jit` function on runtime Tensors, with
  normal Triton specialization.
* `PreparedKernel(fn, grid, example_args, meta)`: compiled once, then called with int pointers and a
  prepacked argument list through Triton's compiled launcher.
* `run_kernel_ir(compiled, inputs)`: a Truestar kernel IR kernel compiled with
  `truestar.kernel.compile(k, "cuda", tune=False)`, run on runtime Tensors. It uses the same
  generated Triton source and the same default launch plan as the torch executor, a second pass
  for split K, and outputs from the pool. It prepares once per input signature (shapes, strides,
  dtypes, 16 byte pointer alignment).

### Acceptance results (2026-11-25, RTX 5070 Ti, driver 610.47 / CUDA 13.3)

* **Bitwise equal to the torch path.** These kernels came from the kernel IR: softmax at 37x1000
  and 64x128, float32 matmul at 96x200x72 and 128x512x64, float16 matmul at 64x256x48. Each ran on
  runtime Tensors in a process with torch blocked, through `PreparedKernel` with int pointers and
  through the JIT. The outputs were byte for byte equal to the same kernels on the existing torch
  executor (10 of 10 comparisons), and within 1e-3 (float32) and 5e-2 (float16) of a float64 NumPy
  reference. The same run in a Python 3.12 venv with no torch installed at all (triton-windows
  3.7.1.post27) gave the same bytes.
* **Streams.** Triton's launcher received Truestar's compute stream, or the side stream inside
  `use_stream`, and never handle 0, the legacy default stream.
* **Allocators.**
  * 10,000 allocations with 10,000 frees on the CPU pool and on the CUDA pool left 0 live bytes.
    Every allocation was a reuse or a counted driver allocation, and after `trim(0)` driver
    allocations equal driver frees with 0 bytes reserved.
  * 50 random plans of 40 buffers each passed the checker, stayed at or above the liveness lower
    bound and came out the same when replanned.
  * The checker rejected 100 of 100 seeded corrupt plans (overlap, misalignment, wrong arena size,
    short reservation).
  * The arena mapped exactly `plan.size` bytes, on the CPU and on CUDA.
* **Transfers.** Random bytes in 10 dtypes went host to device to host, through strided views, device
  to device and to the CPU and back, all exact.
* **Own kernel launch.** A hand written PTX kernel loaded and launched through `cuLaunchKernel` gave
  exact results.

### Measured host time per launch (not a claim yet)

The setup was a softmax at 64x128, 200 launches per round, median of 15 rounds, 3 runs. The GPU was
shared with other jobs at 98 to 99 % utilization, so these numbers are provisional:

| path | host time per launch |
|---|---|
| `PreparedKernel`, int pointers | 7.3 to 8.7 us |
| JIT with runtime Tensors | 12.3 to 15.4 us |
| `run_kernel_ir` (signature lookup, output allocation, event) | 31 to 33 us |
| existing torch executor `CompiledKernel.__call__` | 27 to 31 us |

The raw launcher floor is about 3x below the current per call cost. The gap is per call Python
work, which D3's prebuilt per signature arguments remove. Until a benchmark on an idle GPU (B2)
runs, the runtime makes no speed claim.

## Codes

| code | meaning |
|---|---|
| TS1590 | the GPU driver library is missing, lacks an entry point, or is older than CUDA 12.0 |
| TS1591 | a driver call returned an error status |
| TS1592 | device memory could not be allocated (no driver frees happen inside a pool call) |
| TS1593 | a tensor operation was refused: dtype or device mismatch, negative strides, a view outside its buffer |
| TS1594 | a DLPack exchange was refused |
| TS1595 | an arena plan failed its check, or a name is not in the plan |
| TS1596 | a buffer was used after it was freed, or freed twice |
| TS1597 | Triton could not be driven without torch, or a torch only Triton feature was asked for |

## Not done in D1 (next stages)

* The NumPy float64 reference interpreter with a specified summation order (design 3.7), and the
  native front end on runtime Tensors. Both are in the D1 design row, but this run was scoped to
  new modules only while other agents change the compiler.
* Executor rewiring and torch free compiled CUDA tests (D2). The VMM arena, admission and fuzzing
  (D3). Copy, index and RNG kernels (D4). Metal (D5). Graphs and the schedule fuzzer (D6).
  Certificates and the dependency switch (D7).
* HIP: run on AMD hardware, then map device attributes.
