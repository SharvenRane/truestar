"""GPU capabilities the quantization tests share. A skip from here names a hardware feature the GPU
does not have; the product refuses that feature with TS1890 (tests/test_t4_refusals.py), it never
hides a failure. FP8 (float8 E4M3 values, float8 dots) needs sm_89 or newer: an A10G (sm_86) or a
T4 (sm_75) has neither, and Triton cannot even compile the type there. NVFP4 (E2M1 values with E4M3
block scales through tl.dot_scaled) needs sm_100 (truestar.quant.kernels.NVFP4_MIN_CC: Triton's
compiler crashes on it at sm_89 and sm_90), so an L40S and an H100 refuse it as well."""

import pytest
import torch

FP8_CC = (8, 9)           # truestar.quant.kernels.FP8_MIN_CC (tests/test_hardware_limits_doc.py)
NVFP4_CC = (10, 0)        # truestar.quant.kernels.NVFP4_MIN_CC


def _cc():
    return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None


def has_fp8() -> bool:
    """True on a CUDA GPU of sm_89 or newer."""
    cc = _cc()
    return cc is not None and cc >= FP8_CC


def has_nvfp4() -> bool:
    """True on a CUDA GPU of sm_100 or newer."""
    cc = _cc()
    return cc is not None and cc >= NVFP4_CC


def _reason() -> str:
    cc = _cc()
    here = f"this GPU is sm_{cc[0]}{cc[1]}" if cc else "no CUDA GPU"
    return f"FP8 kernels need sm_89 or newer (float8 E4M3); {here} and refuses them with TS1890"


# a test (or a parametrization) that runs FP8 kernels only; no effect without CUDA (the test's own
# CUDA mark decides there)
fp8 = pytest.mark.skipif(_cc() is not None and not has_fp8(), reason=_reason())


def need_fp8() -> None:
    """Skip inside a test whose parameters select an FP8 kernel, on a CUDA GPU below sm_89."""
    if _cc() is not None and not has_fp8():
        pytest.skip(_reason())


def _or_refused(ok: bool, cc, call):
    if ok:
        return call()
    from truestar.quant.kernels import QuantKernelError
    with pytest.raises(QuantKernelError, match=rf"\[TS1890\].*sm_{cc[0]}{cc[1]}"):
        call()
    return None


def fp8_or_refused(call):
    """``call()`` on a GPU with FP8. Below sm_89, check that the call is refused with TS1890 before
    anything compiles and return None, so a test that mixes formats still runs its other formats
    and checks the refusal in place of the FP8 result."""
    return _or_refused(has_fp8(), FP8_CC, call)


def nvfp4_or_refused(call):
    """``call()`` on a GPU with NVFP4 kernels (sm_100 or newer). Below it, check that the call is refused
    with TS1890 (naming sm_100) before anything compiles and return None, as ``fp8_or_refused`` does."""
    return _or_refused(has_nvfp4(), NVFP4_CC, call)
