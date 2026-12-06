"""The torch.backends precision flags a test sets come back exactly, and no test sets them with
monkeypatch.setattr, whose undo fails on these objects and leaves the flag set for the rest of the
worker (see tests/_backend_flags.py). Runs on the CPU: the flags exist without a GPU."""

import os
import re

import pytest
import torch

from _backend_flags import BackendFlags

HERE = os.path.dirname(os.path.abspath(__file__))
MM = torch.backends.cuda.matmul
CONV = torch.backends.cudnn.conv
FLAGS = [(MM, "allow_tf32", True), (MM, "allow_fp16_reduced_precision_reduction", False),
         (MM, "allow_bf16_reduced_precision_reduction", False), (MM, "fp32_precision", "tf32"),
         (CONV, "fp32_precision", "ieee")]


def _state():
    return [getattr(o, n) for o, n, _ in FLAGS]


def test_monkeypatch_undo_on_a_backend_flag_is_what_breaks():
    """Why the helper exists: with this pytest and torch, monkeypatch's undo of a flag raises and
    the flag stays set. If a later pytest or torch fixes that, this test says so and can go."""
    before = MM.allow_tf32
    mp = pytest.MonkeyPatch()
    mp.setattr(MM, "allow_tf32", not before)
    try:
        mp.undo()
    except AttributeError:
        leaked = MM.allow_tf32
        MM.allow_tf32 = before
        assert leaked == (not before)
    else:
        pytest.skip("monkeypatch restores torch.backends flags in this pytest and torch")


def test_flags_come_back_exactly():
    before = _state()
    flags = BackendFlags()
    for obj, name, value in FLAGS:
        flags.set(obj, name, value)
        assert getattr(obj, name) == value
    assert _state() != before
    flags.restore()
    assert _state() == before


def test_no_test_monkeypatches_a_backend_flag():
    pat = re.compile(r"monkeypatch\.setattr\(\s*(torch\.backends[\w.]*|m|mm|matmul|conv),\s*"
                     r"\"(allow_\w+|fp32_precision)\"")
    hits = []
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            with open(os.path.join(HERE, f), encoding="utf-8") as fh:
                hits += [f"{f}:{i}" for i, line in enumerate(fh, 1) if pat.search(line)]
    assert not hits, f"use the backend_flags fixture of tests/_backend_flags.py: {hits}"
