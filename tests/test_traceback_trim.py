"""Truestar errors print the user's frames, not Truestar's internals (truestar/_tb.py).

Before: a shape error in a native function came after a traceback of about ten frames, all but the
user's own line inside the truestar package. After: the frames inside the package are left out
(one remains, the line that raises it again, whose comment names the switch), a note says how many
were hidden, and TRUESTAR_TRACEBACK=1 shows every frame. Other exceptions keep every frame.
"""

import os
import sys
import traceback

import pytest
import torch

import truestar
from truestar import Tensor
from truestar.frontend import FrontendShapeError, InputError

PKG = os.path.dirname(os.path.abspath(truestar.__file__)) + os.sep


def _internal_frames(err):
    return [f for f in traceback.extract_tb(err.__traceback__) if os.path.abspath(f.filename).startswith(PKG)]


def _decorate_bad():
    @truestar.native
    def bad(x: Tensor["B", 4], w: Tensor[4, 4]) -> Tensor["B", 4]:
        return (x @ w).T
    return bad


def test_a_compile_error_shows_the_user_frames_and_hides_the_internal_ones(monkeypatch):
    monkeypatch.delenv("TRUESTAR_TRACEBACK", raising=False)
    with pytest.raises(FrontendShapeError) as ei:
        _decorate_bad()
    err = ei.value
    inside = _internal_frames(err)
    assert len(inside) <= 1, [f"{f.filename}:{f.lineno} {f.name}" for f in inside]
    names = [f.name for f in traceback.extract_tb(err.__traceback__)]
    assert "_decorate_bad" in names                      # the user's own frame stays
    text = "".join(traceback.format_exception(type(err), err, err.__traceback__))
    assert "fix (TS2173)" in text and "TRUESTAR_TRACEBACK=1" in text
    if sys.version_info >= (3, 11):
        assert any("Truestar frames hidden" in n for n in err.__notes__)


def test_the_switch_restores_every_frame(monkeypatch):
    monkeypatch.setenv("TRUESTAR_TRACEBACK", "1")
    with pytest.raises(FrontendShapeError) as ei:
        _decorate_bad()
    assert len(_internal_frames(ei.value)) >= 4
    assert not any("frames hidden" in n for n in getattr(ei.value, "__notes__", ()))


def test_a_call_error_is_trimmed_too(monkeypatch):
    """eager=False compiles at the first call, so the shape error leaves through __call__."""
    monkeypatch.delenv("TRUESTAR_TRACEBACK", raising=False)

    @truestar.native(eager=False)
    def lazy(x: Tensor["B", 4], w: Tensor[4, 4]) -> Tensor["B", 4]:
        return (x @ w).T

    with pytest.raises(FrontendShapeError) as ei:
        lazy(torch.zeros(3, 4), torch.zeros(4, 4))
    assert len(_internal_frames(ei.value)) <= 1

    @truestar.native
    def f(x: Tensor["B", 4]):
        return x * 2.0

    with pytest.raises(InputError) as ei:
        f(torch.zeros(3, 5))
    assert len(_internal_frames(ei.value)) <= 1
    assert f(torch.ones(2, 4)).tolist() == [[2.0] * 4] * 2      # a call that fits is unchanged


def test_other_exceptions_keep_every_frame(monkeypatch):
    """Only Truestar's own coded errors are trimmed: an internal failure keeps its full traceback."""
    monkeypatch.delenv("TRUESTAR_TRACEBACK", raising=False)
    with pytest.raises(Exception) as ei:
        truestar.native(123)
    from truestar.codes import CodedError

    assert not isinstance(ei.value, CodedError)
    assert len(_internal_frames(ei.value)) >= 2
