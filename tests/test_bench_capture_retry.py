"""bench_train_amp's declared capture retry: a side whose CUDA graph capture the driver invalidated
is built once more (each side, Truestar's and the baselines', the same way), the retry is printed
and counted, and every other failure, or a second capture failure, fails the side as before."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bench_train_amp as BA  # noqa: E402

CAPTURE = RuntimeError("CUDA error: operation failed due to a previous error during capture")


def _builder(failures):
    calls = []

    def build():
        calls.append(1)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return "built"
    return build, calls


def test_one_capture_failure_is_retried_logged_and_counted():
    build, calls = _builder([CAPTURE])
    lines, resets = [], []
    out, errs = BA.with_capture_retry(build, "autotune", "tel", "float16", reset=lambda: resets.append(1),
                                      log=lines.append)
    assert out == "built" and len(calls) == 2 and len(resets) == 1
    assert len(errs) == 1 and "during capture" in errs[0]
    rec = json.loads(lines[0])
    assert rec["side"] == "autotune" and rec["capture_retry"] == 1 and "during capture" in rec["retry_reason"]
    assert "error" not in rec and "failed" not in rec     # a retry that worked is not an arm error


def test_a_second_capture_failure_fails_the_side():
    build, calls = _builder([CAPTURE, CAPTURE])
    with pytest.raises(RuntimeError, match="during capture"):
        BA.with_capture_retry(build, "graph", "tel", "float16", log=lambda s: None)
    assert len(calls) == 2


@pytest.mark.parametrize("exc", [RuntimeError("CUDA out of memory"), ValueError("wrong shape")])
def test_other_failures_are_not_retried(exc):
    build, calls = _builder([exc])
    with pytest.raises(type(exc)):
        BA.with_capture_retry(build, "compile", "tel", "float16", log=lambda s: None)
    assert len(calls) == 1


def test_capture_error_texts():
    assert BA.is_capture_error(CAPTURE)
    assert BA.is_capture_error(RuntimeError("info.status != cudaStreamCaptureStatusInvalidated INTERNAL ASSERT "
                                            "FAILED ... Invalid stream capture status"))
    assert BA.is_capture_error(RuntimeError("operation not permitted when stream is capturing"))
    assert not BA.is_capture_error(RuntimeError("CUDA error: an illegal memory access was encountered"))
