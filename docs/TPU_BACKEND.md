# TPU backend: the cross vendor bits on a Google TPU

Written 2026-11-30.

`truestar.tpu` is a JAX integer reference of the 19 case matrix of Truestar's cross vendor mode
(docs/CROSS_VENDOR.md, `kernel/rocm_cases.py`): one hand written JAX program per case
(`same_bits.CASES`). Measured: on XLA CPU it reproduces the RTX 5060 and Radeon 780M bits on all 19
cases; on a TPU v5e (Kaggle, 2026-12-01) 18 of 19, and the 19th is the float32 attention case that run computed
with an older key block (its bits equal XLA CPU's with that same block; the rerun with the fix is queued). Truestar
programs (`compile_program`) do not compile to this backend yet.

```python
from truestar.tpu import same_bits as SB          # switches on JAX's 64 bit types

y_bits = SB.run_case("linear_1024_float16", {n: SB.bits_in(v, "float16") for n, v in inputs.items()})
```

```
python scripts/tpu_xvendor_bits.py run xv_tpu.json            # the 19 case matrix on JAX's default device
python scripts/xvendor_bits.py compare docs/cross_chip/xvendor_rtx5060.json xv_tpu.json
```

## Why the TPU needs its own path

The cross vendor mode's definition is a fixed sequence of IEEE operations (round once functions in
float64, float32 adds and fused multiply adds in a fixed order). A TPU's own arithmetic is not that sequence.
Measured on the Kaggle TPU v5e (2026-12-01, 2**20 random operands per op against NumPy on the host,
f64probe.py in the research folder): float64 add, multiply, divide and square root differ from IEEE in the
last bits for 89% to 97% of results (worst relative error 2e-11 for add); float32 add and multiply are bit
equal to IEEE on normal values, but float32 divide and square root differ for 35% to 40% of results (up to
about 2 ulp); subnormal results are flushed in both formats. The integer path does not depend on any of
this. Also measured (2026-11-29, `truestar conform tpu`): a float32
`jnp.matmul` at default precision behaves as 11.2 bits (one bfloat16 pass), and float32 `exp`,
`tanh` and `log` are 62 to 3574 ulp from the correctly rounded value (TS902, TS905), so even native
float32 results differ from every GPU's.

The backend therefore computes every value from its bits with integer arithmetic, which is exact on
every device:

| part of the mode | on the TPU |
|---|---|
| IEEE add, subtract, multiply, divide in float64 and float32, float32 fused multiply add, conversions to float32, float16, bfloat16 | `truestar.tpu.ieeeint`: unpack sign, integer significand and exponent; exact result or exact result plus a sticky bit; one rounding to nearest even; pack. 64 bit integers, shift counts kept below 64, leading zeros from two 32 bit counts |
| round once exp and sigmoid (docs/ROUND_ONCE.md) | `kernel/roundonce.py`'s own algorithms, unchanged, evaluated on `ieeeint.F64Ops` (the same primitive interface the torch and Triton evaluators implement) |
| order free sums (docs/ORDER_FREE_SUM.md) | the integer grid sum in int64 |
| exact tensor core blocks for float16, bfloat16 and TF32 dots (docs/PORTABLE_TC.md) | the same three digits per value; the digit products are int8 matrix products with int32 results, which on a TPU run on its matrix unit (exact: integers); the fixed order rounding in `ieeeint` |
| float32 dots (FMA chain in K order; K above 1024 in chunks of 512, as `det_k_chunk`) | one `fma32` per term |
| round once attention (exact qk blocks, round once exp for the weights and the rescale, exact fixed point block row sum on the grid 2**-40, FMA updates, `div_rn(1, l)`) | the same steps, key blocks of 64 in order |

No float unit of the device takes part in a value: inputs enter as bits and outputs leave as bits.

## Measured

* `tests/test_tpu_ieeeint.py`: add, subtract, multiply, divide in float64 and float32 against
  NumPy's IEEE results on 200,000 operand pairs each (random bit patterns weighted to subnormals,
  infinities, NaN, ties and cancellation), the float32 FMA against exact rational arithmetic, the
  conversions to float32 and float16, floor and comparisons: all bit equal (XLA CPU, 2026-11-30).
* The case matrix on XLA CPU (JAX 0.6.2, PC and a 16 core Linux server): 19 of 19 cases have the bits of the
  RTX 5060 and the Radeon 780M (table below, column "XLA CPU"). The TPU column is
  from the Kaggle run `sharvenrane/truestar-tpu-samebits` (TPU v5e, JAX 0.11.0); there the
  integer IEEE tests (tests/test_tpu_ieeeint.py) also passed, 12 of 12, on the TPU.

| case | RTX 5060 and Radeon 780M bits | XLA CPU | TPU v5e |
|---|---|---|---|
| pointwise_float32 | 777ec631a916bc0f | equal | equal |
| softmax_float32 | a95e472f6cebfa50 | equal | equal |
| pointwise_float16 | b95fd4a6d67895d8 | equal | equal |
| softmax_float16 | 88d2057ff023e14a | equal | equal |
| row_sum_16384_float32 | f46d7154af1050f0 | equal | equal |
| linear_1024_float32 | 0371dc7e79afbe6f | equal | equal |
| linear_1024_tf32 | 9120a8b80586ae87 | equal | equal |
| linear_1024_float16 | 20510cf1b0bcead6 | equal | equal |
| linear_1024_bfloat16 | 8857b5e50b89fb09 | equal | equal |
| linear_4096_float16 | 84dab14271fae0aa | equal | equal |
| linear_m16_k8192_float32 | 4373b2581b085f4c | equal | equal |
| linear_m16_k8192_float32_det | 4373b2581b085f4c | equal | equal |
| attention_causal_d64_float16 | 8d05005cb4d6131b | equal | equal |
| attention_causal_d128_float16 | 8aa288200889eb8e | equal | equal |
| attention_d64_float32 | 0862cbff0b2e0be2 | equal | older key block in that run (rerun queued) |
| conv3x3_float16 | 305e9692ca46e86f | equal | equal |
| conv3x3_float32 | 3fcbd2ba1e3de4e8 | equal | equal |
| conv3x3_s2_float16 | c3a21278030ab8da | equal | equal |
| maxpool3x3_s2_float32 | 80bd2b52b2829ffa | equal | equal |

## Cost and limits

* Speed is not the point of this path: every float operation is tens of integer operations, and
  64 bit integers are pairs of 32 bit words on a TPU. It is the proof path and the reference for
  results that must match a GPU bit for bit, like the mode itself on GPUs (1.5x to 27.6x there, docs/CROSS_VENDOR.md).
* The case kernels are hand written per loop shape (`same_bits.CASES`); whole programs
  (`compile_program(same_bits=True)`) do not lower to this backend yet.
* Square root is not implemented in `ieeeint` (no case needs it), so round once `rsqrt` and the
  norms that use it are not available here yet.
* Not Pallas: the kernels are JAX programs that XLA compiles. The integer formulation is what makes
  the bits portable; a Pallas version would change speed, not bits.
