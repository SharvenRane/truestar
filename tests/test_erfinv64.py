"""erfinv folded at import (ir/importer_current.erfinv64) gives the same double on every machine.

torch's float64 erfinv goes through the C library: on an arm64 box (Graviton3, glibc) it gave
1.163087071945772 for erfinv(0.9) where x86_64 gave 1.1630870719457722, so the Gemma 3n cut program
(zoo/op/gaussian_cut) had another kernel constant, and another kernel set digest, on arm64. The fold
now rounds a decimal Newton solution once; these tests hold it to the correctly rounded value
(mpmath at 60 digits) and show it does not depend on where Newton starts.
"""

import math

import pytest
import torch

from truestar.ir import importer_current as IC

mpmath = pytest.importorskip("mpmath")


def _correct(y: float) -> float:
    with mpmath.workdps(60):
        return float(mpmath.erfinv(mpmath.mpf(y)))


VALUES = [0.9, -0.9, 0.5, 0.95 * 2 - 1, 2 * 0.0005 - 1, 1e-300, -5e-324, 0.1, 0.999999, 1 - 2 ** -53,
          -(1 - 2 ** -52), 0.3333333333333333, 2 ** -30]


@pytest.mark.parametrize("y", VALUES)
def test_the_fold_is_the_correctly_rounded_erfinv(y):
    assert IC.erfinv64(y) == _correct(y)


def test_a_grid_of_values_is_correctly_rounded():
    ys = [k / 997.0 for k in range(-996, 997, 7)]
    assert [IC.erfinv64(y) for y in ys] == [_correct(y) for y in ys]


@pytest.mark.parametrize("ulps", [-3, -1, 1, 3])
def test_the_result_does_not_depend_on_the_starting_point(monkeypatch, ulps):
    real = torch.special.erfinv

    def off(t):
        v = real(t)
        for _ in range(abs(ulps)):
            v = torch.nextafter(v, torch.full_like(v, math.inf if ulps > 0 else -math.inf))
        return v
    want = [IC.erfinv64(y) for y in VALUES]
    monkeypatch.setattr(torch.special, "erfinv", off)
    assert [IC.erfinv64(y) for y in VALUES] == want


def test_the_edges():
    assert IC.erfinv64(1.0) == math.inf and IC.erfinv64(-1.0) == -math.inf
    assert math.isnan(IC.erfinv64(1.5)) and math.isnan(IC.erfinv64(math.nan))
    assert math.copysign(1.0, IC.erfinv64(-0.0)) == -1.0 and IC.erfinv64(0.0) == 0.0
