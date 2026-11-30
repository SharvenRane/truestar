# ONNX import (added 2026-11-25)

`truestar.interop.onnx_import.import_onnx(model)` translates an ONNX model (a path, bytes or a
`ModelProto`) into a Truestar IR program, one way. Truestar stays the destination: the program runs
on the float64 reference (`truestar.ir.run`) and compiles with Truestar's own kernels
(`compile_program`), and every Truestar check applies to it.

```python
from truestar import ir
from truestar.compiler import compile_program
from truestar.interop.onnx_import import import_onnx

prog = import_onnx("model.onnx")
(y64,) = ir.run(prog, x)                                   # float64 reference
(y,) = compile_program(prog, "cuda", "float32")([x.cuda()])
```

## What is translated

Graph inputs become program inputs; a dim the model names (`dim_param`, an exported dynamic batch)
becomes a Truestar symbol, so one program serves every size. Initializers become params (in their
own dtype). Shape arithmetic (Shape, Gather, Concat, Unsqueeze, Reshape targets, ConstantOfShape,
Size) is folded at import time with symbolic dims carried as expressions; any other node whose inputs
are all constants is folded by ONNX's own reference evaluator.

Ops (`supported_onnx_ops()`): Abs, Add, AveragePool, BatchNormalization (inference), Cast, Clip,
Concat, Constant, ConstantOfShape, Conv (2D), Cos, Div, Dropout, Equal, Erf, Exp, Expand, Flatten,
Gather, Gelu, Gemm (transA, transB, alpha, beta), GlobalAveragePool, GlobalMaxPool, Greater,
GreaterOrEqual, HardSigmoid, HardSwish, Identity, LayerNormalization, LeakyRelu, Less, LessOrEqual,
Log, LogSoftmax (opset 13 semantics), MatMul (including 1D operands), Max, MaxPool (2D, no indices), Min, Mul, Neg, Not,
Pow, Reciprocal, ReduceMax, ReduceMean, ReduceMin, ReduceSum, Relu, Reshape, Shape, Sigmoid, Sin,
Size, Slice (step 1), Softmax (opset 13 semantics), Softplus (overflow free form), Split, Sqrt,
Squeeze, Sub, Tanh, Transpose, Unsqueeze, Where.

Loud: a model with ops outside that list raises TS1490 naming every missing op type, before anything
is built. An attribute outside what is translated exactly (3D convolution, auto_pad SAME, asymmetric
pads, a Slice step, training mode batch norm, a run time tensor where a shape is needed) raises
TS1491 naming the node. Before opset 13, Softmax and LogSoftmax normalize over the flattened tail
of dims from `axis` on; such a node imports only when that tail is the last axis alone, and is
refused with TS1491 otherwise (the default axis 1 of a rank 3 or higher input is refused).

## Verified (tests/test_onnx_import.py, CPU, 2026-11-25)

Three models exported by `torch.onnx.export` (opset 17): an MLP with LayerNorm, GELU and
log_softmax; a CNN with Conv (padding, stride, groups), BatchNorm, MaxPool, Clip, global average
pool and softmax; a two head attention block with a dynamic batch (Split, Reshape, Transpose,
MatMul, Softmax, residual). The float64 truth is the ONNX model itself evaluated by
`onnx.reference` with every float tensor widened to float64. Largest absolute error against it:

| model | Truestar float64 reference | Truestar compiled CPU float32 | onnxruntime float32 |
|---|---|---|---|
| mlp | 8.9e-16 | 8.9e-08 | 1.6e-07 |
| cnn | 5.6e-17 | 1.9e-08 | 1.7e-08 |
| attention, dynamic batch | 2.2e-16 | 1.1e-07 | 1.3e-07 |

What the test asserts, for any model: the float64 reference is within 1e-12 (relative to the largest
output) of the widened ONNX evaluation, and the compiled float32 error is under 1e-5 and at most 10x
onnxruntime's error (floored at 1e-7). The table shows the errors measured on these three models;
it is not a promise that every model matches or beats onnxruntime.

The exported model differs from the PyTorch model in float64 by up to about 3e-9, because the
exporter writes constants (LayerNorm's eps, GELU's 1/sqrt 2) as float32; the import keeps the model's
values, so it is compared with the model, and with PyTorch only within 1e-7. A dynamic batch model is
checked at the exported batch and at another one. Gemm's transposes and scales are checked against
numpy in float64 (1e-14).

## Limits

No StableHLO import. No control flow ops (If, Loop, Scan), no quantized ops (QLinear*,
DequantizeLinear), no 1D or 3D convolution or pooling, no Resize, no TopK or NonMaxSuppression. ONNX
float16 models import as float16 programs; only float32 models are verified here.
