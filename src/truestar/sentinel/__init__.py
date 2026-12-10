"""Silent wrong result sentinel for the installed vendor libraries (docs/SENTINEL.md).

``truestar selftest`` checks Truestar's own kernels. The sentinel checks the libraries under the
user's PyTorch and JAX: cuBLAS, cuDNN and the flash attention kernels on CUDA, hipBLASLt, MIOpen
and AOTriton on ROCm, MKL or OpenBLAS and oneDNN on a CPU, and XLA through JAX. Each case is an op
class with a known history of silent wrong results (GEMM tails and split K, GEMV, strided batches,
convolution algorithms, attention masks, long softmax rows and reductions) on a shape chosen to
reach those paths. The library's result is compared with float64 math under a worst case bound for
the arithmetic the library promises; a result over it names the op, the dtype, the shape and the
library versions (TS2501). Run it once, on every stack change, or periodically:

    truestar sentinel --device cuda
    truestar sentinel --device cuda --every 3600

Findings stay local. Nothing is ever sent anywhere.
"""

from .cases import CASES, Case, select
from .run import FAIL, PASS, ERROR, Sentinel, libraries, run, run_case, save, to_text

__all__ = ["CASES", "Case", "select", "Sentinel", "libraries", "run", "run_case", "save", "to_text",
           "PASS", "FAIL", "ERROR"]
