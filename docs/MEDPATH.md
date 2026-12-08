# A medical imaging inference path with the same bits end to end

Written 2026-12-06. Code: `src/truestar/medpath/`. Tests: `tests/test_medpath.py` (CPU),
`tests/test_medpath_gpu.py` (GPU, owed: [OWED_GPU.md](../OWED_GPU.md)). Plan 0.4 item 12.

Research code. It makes no clinical, diagnostic or regulatory claim, and its default model is
untrained. What it shows is narrower: every stage of a segmentation path, from the bytes of a DICOM
file to the kept boxes, can be built so its output bits do not depend on the thread count, the
patch batch size, the worker count or the order patches finish. It removes the computational share
of run to run variance; it does not make a model more accurate, and scanner variance is far larger
than numeric variance.

Opt in: nothing here is used by any other Truestar path.

## Where the bits move today

Sliding window inference accumulates overlapping patch outputs, often in float16 and in the order
patches finish, so a CPU and a GPU run of the same model can disagree. Interpolation and
normalization run library reductions whose order changes with SIMD width and threads; argmax and
box suppression break ties by whatever order their inputs came in.
`test_the_usual_running_accumulator_changes_with_order` shows the first one: the same patches
added in reverse order give other bits, in float16 and in float32.

## The path

```python
from truestar.medpath import SegmentationPath

path = SegmentationPath(patch=(32, 32), batch=4, workers=2)
r = path.run("tests/data/dicom/CT_small.dcm")
print(r.digests)          # one sha256 per stage, and "all"
```

| stage | how its bits are fixed |
|---|---|
| decode (`medpath.dicom`) | written from the public DICOM standard (PS3.5, PS3.10, PS3.6). Integer only: stored values read, masked to Bits Stored, sign extended. Implicit and explicit VR little endian, deflated, explicit big endian; sequences of undefined length skipped. Compressed pixel data is refused (TS2290), never decoded by a codec whose bits Truestar does not control |
| modality values | `stored * slope + intercept` in float64, one multiply then one add, rounded once to float32 |
| window | `(clip(x, lo, hi) - lo) / (hi - lo)`, each one IEEE float32 operation |
| resize (optional) | half pixel centered linear interpolation, one axis at a time; source positions are exact integer fractions, each output is `a + t * (b - a)` in float32 (NumPy evaluates one ufunc at a time, so nothing is fused) |
| z score | mean and variance from order free sums ([ORDER_FREE_SUM.md](ORDER_FREE_SUM.md)); `test_zscore_bits_do_not_depend_on_pixel_order` permutes the pixels and gets the same bits |
| model | a compiled Truestar program (`medpath.UNet2d`, the public U-Net architecture scaled down, softmax over the classes): one reduction order per kernel, batch invariant, so a patch's output does not depend on which patches share its batch |
| aggregation (`medpath.tiles`) | each patch writes its weighted output into its own slot; the slots of a voxel are added with the order free sum and divided by the exact integer weight sum. Weights are an integer tent `min(i + 1, P - i)` per axis |
| labels | argmax over classes, the lowest class index on a tie; a NaN or infinite score is refused (TS2293) |
| regions | face connected components numbered in row major order of their first voxel |
| boxes and suppression | one box per region scored by an order free mean; suppression sorts by score, then class, corners and size (a total order, so input order never matters) and tests overlap exactly in integers |

Slots. Along an axis, patch j covers `[s_j, s_j + P)`. A voxel is covered by at most m consecutive
patches, so `j mod m` differs between every two patches sharing it, and `(j_d mod m_d)` is a slot
no other patch covering that voxel uses (`test_slots_never_collide` checks every voxel in 2D and
3D plans). The price of order freedom is memory, `prod(m_d)` copies of the output (4 for 50% overlap
in 2D, 8 in 3D), not time. An empty slot holds +0.0, which leaves the order free sum unchanged.

## What the tests prove (CPU)

* The public NEMA WG04 samples CT_small and MR_small (tests/data/dicom/SOURCE.md) decode to the same
  values as the raw Pixel Data bytes read directly, and to a pinned sha256. The preprocessed model
  inputs match a pinned sha256 too; both stages are integer or fixed order IEEE arithmetic, so the
  pins hold on every machine (the Linux run checks the Windows pins).
* `test_end_to_end_same_bits_across_threads_batches_workers_and_runs`: the whole path on both
  samples, at numba and torch thread counts 1 to 4, patch batch sizes from 1 to all patches, 1 to 4
  worker threads, random patch orders and two runs each: one digest per stage, every time.
* The aggregation equals the float64 weighted mean within 1e-6 and is bit identical over 5 orders,
  batch sizes and worker counts.
* Tie tests: argmax ties, a region numbering case in 2D and 3D, suppression of 70 boxes with tied
  scores and exact duplicates under 20 permutations, the IoU threshold at exactly one half.

The model stage is not pinned across machines: its bits are those of Truestar's compiled CPU
kernels, whose equality across CPUs is outside this page.

## 3D: resampling, Gaussian blending and a 3D U-Net (2026-12-07)

Code: `medpath/resample.py`, `medpath/tiles.py` (`gauss`, `TorchSlotAccumulator`), `medpath/unet3d.py`,
`medpath/volume.py`. Tests: `tests/test_medimg.py` (CPU), `tests/test_medimg_gpu.py` (CUDA). Roadmap
row 04-21. Engineering only: an untrained model on a synthetic volume, no market or clinical claim.

```python
from truestar.medpath import VolumePath, synthetic_volume

vol = synthetic_volume((20, 40, 36))                       # int16, the same bytes on every machine
path = VolumePath(target_spacing=("1.5", "1.5", "1.5"), batch=4, workers=2)
r = path.run(vol, spacing=("2.0", "1.0", "1.0"))
print(r.digests)          # input, resampled, preprocess, model, back, labels, all
VolumePath(target_spacing=("1.5", "1.5", "1.5"), ops_device="cuda")   # resampling and blending on the GPU, same bits
```

The 3D U-Net (`UNet3d`) is the public volumetric U-Net architecture (Cicek et al., MICCAI 2016) scaled
down to three levels, written for this file with Truestar's own layers and compiled as one program
(`deterministic=True`). The volume is synthetic: ellipsoids and noise from an integer hash. No public
dataset is downloaded: the Medical Segmentation Decathlon tasks are hundreds of megabytes each, and the
synthetic volume exercises every op the same way.

### Rules

The rules below are written in the style of [SEMANTICS.md](SEMANTICS.md); each is named by a test in
`tests/test_medimg.py` (`test_every_med_rule_has_a_test` checks both directions). round32 and round64
are IEEE round to nearest, ties to even, to float32 and float64.

Resampling (`resample` in NumPy, `resample_torch` with torch eager ops on any device):

- **[MED-RES-1]** Source positions are exact fractions of integers. align_corners False (half pixel
  centers): output i samples s = ((2i + 1) n_in - n_out) / (2 n_out). align_corners True:
  s = i (n_in - 1) / (n_out - 1), and s = 0 when n_out is 1. `nearest_asym` reads floor(i n_in / n_out)
  and has no align_corners variant. No position is ever a floating point product, so no size pair can
  move a pick (torch's interpolate, which multiplies by a rounded scale, picks the other neighbour for
  some pairs: 19 of the 4761 pairs up to 69 for `nearest`, 59 for `nearest-exact`).
- **[MED-RES-2]** Positions clamp to [0, n_in - 1]. The linear neighbours are i0 = floor(s) and
  i1 = min(i0 + 1, n_in - 1).
- **[MED-RES-3]** The linear fraction is t = round32(round64(r / den)) for the integer remainder r and
  denominator den. Sizes are limited to 2^27 - 1, so den < 2^29, where the two roundings give the
  correctly rounded float32 fraction.
- **[MED-RES-4]** A linear output is a + t * (b - a): one float32 subtract, one multiply, one add, in that
  order, never fused. Axes are resampled one at a time from the last; an axis already at its target size is
  left as it is. Linear with align_corners False is bit identical to the 2D path's `prep.resize`. Measured
  error: within 1e-6 times the largest input of the float64 interpolation.
- **[MED-RES-5]** `nearest` rounds s to the closest input. Exactly halfway between two inputs (r = den / 2,
  decided in integers) it takes the higher index with `tie="up"` (the default, the same rule as torch's
  `nearest-exact`) and the lower with `tie="down"`. Ties are common: every output of an exact halving is one.
- **[MED-RES-6]** `resample_torch` gives the bits of `resample` on every device: the indices and fractions are
  computed on the host by the same integer code, and each step is one correctly rounded IEEE float32 op.
- **[MED-RES-7]** A nearest output is a copy of one input element: -0.0, NaN payloads and integer label
  maps keep their bits and dtype.
- **[MED-RES-8]** `zoom_shape` gives round_half_even(n spacing / target) from exact fractions; a float
  spacing is read as its shortest decimal (0.7 means 7/10), so 10 voxels at 0.7 to 0.1 is 70, not 69.
- **[MED-RES-9]** An unknown mode or tie rule, a size outside 1 to 2^27 - 1, a target of the wrong rank,
  linear on a torch tensor that is not float32, and `nearest_asym` with align_corners are refused (TS2292).

Patch aggregation (`PatchPlan.make(..., blend="gauss")`, `SlotAccumulator`, `TorchSlotAccumulator`):

- **[MED-AGG-1]** Gaussian weights are integers: per axis w(i) = max(1, round_half_even(2^bits
  exp(-(i - c)^2 / (2 s^2)))), c = (P - 1) / 2, s = P sigma (default sigma 1/8), bits = 24 // ndim (8 in
  3D, 12 in 2D). The exponent is an exact fraction; the division, the exponential and the scaling run in
  Python decimal arithmetic at 60 significant digits (each correctly rounded), so the integers do not
  depend on the C library. The patch weight is the product over the axes, at most 2^24 and exact in
  float32. `blend` defaults keep the 2D path: tent when `weighted`, constant otherwise.
- **[MED-AGG-2]** A patch contributes round32(out * w) (one multiply) into its own slot, numbered by
  (j_d mod m_d) as in the 2D path; the slots of a voxel are added with the order free sum
  ([SEMANTICS.md](SEMANTICS.md), SEM-OSUM-1), and the weights with exact int64 sums.
- **[MED-AGG-3]** A voxel's result is round32(round64(S / W)) for the slot sum S and the exact integer
  weight sum W. In 3D Gaussian plans W exceeds 2^24 and is not always a float32 number, so dividing by
  float32(W) would add a rounding; below 2^24 the formula equals the plain float32 division, so tent and
  constant plans keep their bits.
- **[MED-AGG-4]** `TorchSlotAccumulator` (any torch device) gives the bits of `SlotAccumulator`: the same
  multiply, the torch order free sum (`ordersum.order_free_sum`, the same definition), and the division in
  float64 then float32. `infer(..., device=...)` uses it.
- **[MED-AGG-5]** The result does not depend on the patch order, the patch batch size or the worker count
  (a float32 running sum of the same Gaussian weighted patches does: reversing the order changes bits).

The volume path (`VolumePath`, `UNet3d`, `synthetic_volume`):

- **[MED-VOL-1]** The path gives one digest per stage (input, resampled, preprocess, model, back, labels) at
  thread counts 1 to 4, patch batches from 1 to all patches, 1 to 4 workers, random patch orders and
  repeated runs, and with the resampling and aggregation in torch (`ops_device`). The 3D U-Net program is
  checked against float64 on its first call and is batch invariant.
- **[MED-VOL-2]** `synthetic_volume` is integer arithmetic on a 64 bit hash of the voxel index, so its bytes
  are pinned; the input, resampled and preprocess digests are pinned too (integer and fixed order IEEE
  arithmetic with order free sums).

### Across devices

The resampling and the aggregation promise the same bits in NumPy, torch on the CPU and torch on CUDA
(MED-RES-6, MED-AGG-4): `tests/test_medimg_gpu.py` checks them on a GPU, and checks the whole path with the
model on the CPU and the ops on CUDA against the all CPU digests. The model stage is a compiled Truestar
program: on one device its bits are the same across runs and batches, while a CPU program and a CUDA
program are not promised to agree (docs/BITS_SCOPE.md); the GPU test records whether they did.

Measured 2026-12-07 on an RTX 5070 Ti (torch 2.11.0+cu128), [medimg_gpu_rtx5070ti.json](../results/medimg/medimg_gpu_rtx5070ti.json):
all 5 tests pass. 54 of 54 resampling cases on CUDA equal NumPy bit for bit; the Gaussian and tent
aggregation on CUDA equals NumPy; the model on the CPU with the ops on CUDA gives every all CPU digest;
the model on CUDA gives one digest per stage over patch batches 1, 3, 8 and all, random orders and two
runs. The CUDA model stage differs from the CPU one (largest probability difference 1.8e-7, 0 labels
differ), as BITS_SCOPE allows. Cost: the exact trilinear resampling of a 96x160x160 volume to 128^3 took
0.54 ms against 0.054 ms for torch's trilinear interpolate (three eager kernels per axis instead of one
fused kernel); a fused exact kernel is not written.

## Owed on GPU

Written in `tests/test_medpath_gpu.py`, not run ([OWED_GPU.md](../OWED_GPU.md), "Medical imaging
path"): the same digests with the model on CUDA across patch batch sizes and runs; the order free
aggregation on the GPU (torch integer ops) equal to the NumPy one bit for bit; a timing of the
aggregation against a plain float16 running sum. The 3D path above runs on synthetic volumes; a Medical Segmentation Decathlon task and a second GPU
vendor (AMD) for the 3D ops are not run.

## Errors

| code | when |
|---|---|
| TS2290 | compressed, encapsulated or color pixel data, another transfer syntax, Bits Allocated not 8, 16 or 32 |
| TS2291 | not a well formed DICOM file, or an image attribute missing |
| TS2292 | a setting out of range (window width, resize target, patch larger than the image, overlap, order, resample mode, tie rule or size, blend) |
| TS2293 | a non finite score reaches a label, region or box decision |

## Owner decisions this does not take

Positioning any of this toward a regulated market (the "regulated market positioning" decision:
research only, never claim certification), and any tolerance lane for devices that cannot
give equal bits.
