# Agreement is not correctness

Equal output hashes on every device prove that the devices agree. They do not prove that the answer
is right: a kernel bug that is deterministic and wrong the same way everywhere passes every
agreement gate (equal hashes, `allclose` between devices, a bits unchanged CI job) while every
output is wrong. Same bits and a float64 check answer two different questions, and Truestar asks
both.

```
python examples/agreement/demo.py                     # about 30 seconds on a CPU
truestar check examples/agreement/model.py            # the check alone; exit 1, the op named
AGREEMENT_DEMO_FIXED=1 python examples/agreement/demo.py   # the same model with the kernel fixed
```

## The planted bug

`examples/agreement/model.py` is two linear layers on a hand written kernel registered as the
custom op `agreement_demo::tiled_linear`. The kernel walks K in tiles of 32 and drops the last
partial tile when K is not a multiple of 32, a tail bug of the kind tiled kernels have. Its
arithmetic is one float64 multiply and one float64 add per term in increasing K order, then one
rounding to the model dtype: every step is correctly rounded, so the bits are the same on every
device and every thread count. `fc1` has K 64 (two full tiles, correct); `fc2` has K 100 (three
tiles and a tail of 4, wrong). Like most kernel libraries, the op falls back to plain PyTorch math
for float64, a dtype its fast path does not take; that fallback is the reference.

## What the demo prints

1. The output hash of every run here (the CPU at 1 thread and at every thread, then each GPU): all
   equal.
2. `truestar check` on the same devices: DIVERGENT, first divergent module `fc2` (own error against
   its threshold), first divergent op `agreement_demo.tiled_linear.default`, `fc1` OK, a repro.
3. The cost of each result beside it: one forward pass, the hashing, the check, and the check as a
   multiple of one forward.

With `AGREEMENT_DEMO_FIXED=1` the hashes still agree (other bits) and the check passes.

## Measured

The numbers of the runs so far, with their cost: [CLAIMS.md](CLAIMS.md), generated from
`results/agreement_demo/`. The GPU run (the GPU hash equal to the CPU hash, the check refusing on
CUDA) is PENDING; `tests/test_agreement_demo.py::test_gpu_hash_equals_cpu_hash_and_check_refuses_on_gpu`
runs it where a GPU is present.
