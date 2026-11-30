"""The divergent cutoff (R1-1, audit H3): DIVERGENT_CAP is a hard ceiling for every threshold up to
DIVERGENT_CAP / 2 (the float32, TF32, float16 and bfloat16 floors), a threshold above it keeps a
2x SUSPECT band, a result within its threshold is never DIVERGENT, and an error over the cap that
only a measured noise floor keeps from DIVERGENT is reported (TS016, TS189)."""

import math

import pytest
import torch

from truestar import compare
from truestar.backends import Backend
from truestar.check import BackendResult, LayerResult, _report_lifted
from truestar.compare import (DIVERGENT, DIVERGENT_CAP, OK, SUSPECT, Diff, divergent_limit,
                              lifted_by_noise, local_divergent_limit, local_limit, threshold_for)


_CPU = Backend(name="cpu", device="cpu", description="CPU")


def _st(rel, thr, local=0.0):
    return Diff(rel, 0.0, False, False, local_err=local).status(thr)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tf32", [False, True])
def test_the_cap_is_hard_for_the_floors_up_to_bfloat16(dtype, tf32):
    thr = threshold_for(dtype, tf32, None)
    assert thr <= DIVERGENT_CAP / 2
    assert divergent_limit(thr) <= DIVERGENT_CAP
    # injected faults between the cap and 2x the threshold, and up to 20x the threshold
    for rel in (DIVERGENT_CAP * 1.01, 2 * thr if 2 * thr > DIVERGENT_CAP else 0.2, 0.5, 1.0):
        assert _st(rel, thr) == DIVERGENT, (dtype, rel)
    assert _st(thr, thr) == OK
    assert _st(min(thr * 1.5, divergent_limit(thr)), thr) == SUSPECT


@pytest.mark.parametrize("noise", [0.006, 0.02, 0.1, 0.15])
def test_a_result_within_its_threshold_is_never_divergent(noise):
    """The bfloat16 resnet18 input gradient is 0.15 off float64 under a 1.5 threshold (its noise
    floor): within the threshold it is OK, as on every layer whose threshold the noise lifts."""
    for dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
        thr = threshold_for(dtype, False, noise)
        for frac in (0.1, 0.5, 1.0):
            assert _st(frac * thr, thr) == OK, (dtype, noise, frac)
        assert _st(1.5 * thr, thr) == SUSPECT
        assert _st(2.01 * thr, thr) == DIVERGENT


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_float8_floors_keep_a_suspect_band(dtype):
    thr = threshold_for(dtype, False, None)
    assert _st(thr * 1.1, thr) == SUSPECT
    assert _st(thr * 1.9, thr) == SUSPECT
    assert _st(thr * 2.1, thr) == DIVERGENT


@pytest.mark.parametrize("thr", [1e-4, 5e-3, 4e-2, 6e-2, 1e-1, 1.0])
def test_local_cutoff_is_never_under_the_local_ok_limit(thr):
    lim = local_limit(thr)
    assert local_divergent_limit(thr) >= 2 * lim or local_divergent_limit(thr) == lim * 20
    assert _st(0.0, thr, local=lim) == OK
    assert _st(0.0, thr, local=0.75 * lim) == OK
    assert _st(0.0, thr, local=1.5 * lim) == SUSPECT
    assert _st(0.0, thr, local=min(lim * 20, max(0.5, 2 * lim)) * 1.01) == DIVERGENT


def test_float8_e5m2_local_under_its_ok_limit_is_ok():
    """The review's case: local 0.6 under the e5m2 local OK limit 0.8 was DIVERGENT."""
    thr = threshold_for(torch.float8_e5m2, False, None)
    assert _st(0.05, thr, local=0.6) == OK


def test_lifted_by_noise_marks_errors_over_the_cap_only_the_noise_floor_admits():
    bf = torch.bfloat16
    thr = threshold_for(bf, False, 0.1)  # 1.0
    assert lifted_by_noise(0.5, thr, bf)        # 5x the noise floor, over the cap: reported
    assert lifted_by_noise(1.5, thr, bf)        # SUSPECT, still reported
    assert not lifted_by_noise(0.15, thr, bf)   # within 2x the noise floor: a correct run
    assert not lifted_by_noise(2.5, thr, bf)    # DIVERGENT on its own
    assert not lifted_by_noise(0.09, threshold_for(bf, False, 0.004), bf)  # threshold 0.04
    # a threshold set by the precision's floor, not by noise, is never "lifted"
    assert not lifted_by_noise(0.15, threshold_for(torch.float8_e5m2, False, None), torch.float8_e5m2)
    for bad in (math.nan, math.inf):
        assert not lifted_by_noise(bad, thr, bf)


def test_forward_check_reports_ts016():
    lay = LayerResult("fc#0", "fc", "Linear", True, Diff(0.5, 0.0, False, False), None, 1.0, OK)
    ok = LayerResult("act#0", "act", "ReLU", True, Diff(0.01, 0.0, False, False), None, 1.0, OK)
    res = BackendResult(backend=_CPU, layers=[lay, ok])
    _report_lifted(res, torch.bfloat16)
    assert res.codes == ["TS016"]
    assert "fc#0" in res.issues[0].message and "act#0" not in res.issues[0].message
    quiet = BackendResult(backend=_CPU, layers=[ok])
    _report_lifted(quiet, torch.bfloat16)
    assert quiet.codes == []


def test_old_hard_cap_formula_is_gone():
    """cf6f069's min(threshold * 20, 0.1) made 0.15 under a 1.0 threshold DIVERGENT."""
    assert compare.Diff(0.15, 0.0, False, False).status(1.0) == OK
