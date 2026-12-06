"""Mutation job for the checkers (ADVERSARIAL_REVIEW T7).

"Tests can fail" used to be shown by hand: break a checker, watch tests fail, restore it, write the
count in docs/QUALITY_BAR.md. A reader could not rerun that. Here each break is a named mutant: one
attribute of the checker core swapped for a broken stand in, and the tests that must catch it. The
job (tests/test_mutation_job.py) runs every kill selection in a fresh pytest process with its
mutant applied and requires a test failure there; a control mutant that changes nothing must
survive, so a job that reports every run as failed is caught too.

Loaded as a pytest plugin (``-p mutants`` with tests/ on the path) the module adds
``--truestar-mutant NAME``, which applies that mutant before any test module is collected. Imported
as a module it gives the table, ``apply`` (a context manager) and ``resolve``.

Every mutant swaps a module or class attribute that the checker reads at call time (a module global
or a class method), so the swap reaches every caller, including ``from x import f`` inside a test
module imported after the swap.
"""
from __future__ import annotations

import contextlib
import importlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Tuple

import torch


@dataclass(frozen=True)
class Mutant:
    what: str                         # the break, in words
    swaps: Tuple[Tuple[str, Callable[[Any], Any]], ...]   # ("module:attr.path", original -> mutant)
    kill: Tuple[str, ...]             # pytest node ids; at least one must fail with the mutant applied
    source: str                       # where the hand break was recorded


def _const(value):
    return lambda _orig: value


def _returns(value):
    def make(_orig):
        def broken(*_a, **_k):
            return value
        return broken
    return make


def _passthrough_dispatch(_orig):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))
    return __torch_dispatch__


T = "tests/"
MUTANTS: Dict[str, Mutant] = {
    "tolerance_lambda_1e6": Mutant(
        "derived tolerance with LAMBDA 1e6: every element bound a million standard deviations wide",
        (("truestar.tolerance:LAMBDA", _const(1e6)),),
        (T + "test_tolerance.py::test_wrong_kernels_fail",),
        "QUALITY_BAR.md 'tolerance with LAMBDA at 1e6 failed 20 tests'"),
    "tolerance_lambda_rms_4x": Mutant(
        "whole output RMS rule 4x looser (LAMBDA_RMS 8 for 2)",
        (("truestar.tolerance:LAMBDA_RMS", _const(8.0)),),
        (T + "test_tolerance.py::test_lambda_rms_is_the_limit_the_check_applies",),
        "credibility_0.3.md T5 'a 4x looser rule fails it'"),
    "kernelcheck_no_shape_or_stride_variants": Mutant(
        "kernel check runs the example shape and layout only",
        (("truestar.kernelcheck:shape_variants", _returns([])),
         ("truestar.kernelcheck:stride_variants", _returns([]))),
        (T + "test_kernelcheck.py",),
        "QUALITY_BAR.md 'kernel check without shape and stride variants failed 14'"),
    "kernelcheck_no_dtype_contract": Mutant(
        "kernel check accepts an output dtype other than the task's (int32 argmin for int64, TS208)",
        (("truestar.kernelcheck:_dtype_mismatch", _returns("")),),
        (T + "test_kernelcheck_gaps.py::test_argmin_returning_int32_fails_the_int64_task",),
        "numtop5 gap 1"),
    "kernelcheck_eval_mode_only": Mutant(
        "kernel check runs a train mode BatchNorm task in eval mode (TS209)",
        (("truestar.kernelcheck:is_train_task", _returns(False)),),
        (T + "test_kernelcheck_gaps.py::test_batchnorm_folded_from_running_statistics_fails_the_train_mode_task",),
        "numtop5 gap 2"),
    "kernelcheck_no_driven_family": Mutant(
        "kernel check without the driven output value family (no family drives a LogSumExp negative)",
        (("truestar.kernelcheck:driven_variants", _returns([])),),
        (T + "test_kernelcheck_gaps.py::test_tanh_gelu_after_a_logsumexp_fails_the_erf_gelu_task",),
        "numtop5 gap 3"),
    "checkbound_never_judges": Mutant(
        "truestar check without the derived per element bound (TS017 never raised)",
        (("truestar.checkbound:judge", _returns(None)),),
        (T + "test_check_bound.py",),
        "credibility_0.3.md section 4.1 (TS017)"),
    "checkbound_keeps_half_models": Mutant(
        "the derived bound keeps the float32 casts of a bfloat16 / float16 model too (their float32 ops "
        "judged at the half dtype's unit roundoff)",
        (("truestar.checkbound:KEEP_DTYPES", _const((torch.float32, torch.bfloat16, torch.float16))),),
        (T + "test_check_bound.py::test_a_half_model_norm_cast_to_float32_still_refuses_two_ulps",),
        "float32 norm cast two ulps (12-01)"),
    "keep64_passthrough": Mutant(
        "float64 reference drops to the model's own float32 casts (KeepFloat64 does nothing, TS018)",
        (("truestar.keep64:KeepFloat64.__torch_dispatch__", _passthrough_dispatch),),
        (T + "test_check_keep64.py",),
        "credibility_0.3.md section 4.3 (TS018)"),
    "invariance_no_op_drilldown": Mutant(
        "truestar invariance names no ATen op (op drilldown returns nothing)",
        (("truestar.invariance:drill_ops", _returns([])),),
        (T + "test_invariance.py::test_forced_batch_variant_linear_is_named",),
        "QUALITY_BAR.md 'making op drilldown return nothing failed 11 tests'"),
    "invariance_rows_always_equal": Mutant(
        "truestar invariance compares every row as bitwise equal (finds nothing on any backend)",
        (("truestar.invariance:_bits_equal", _returns(True)),),
        (T + "test_invariance.py::test_forced_batch_variant_linear_is_named",),
        "ADVERSARIAL_REVIEW T8 (the detection path must run on every backend)"),
}

# Changes nothing a test can see (the same value back): the job requires it to survive.
CONTROL = Mutant("control: LAMBDA set to its own value", (("truestar.tolerance:LAMBDA", lambda orig: orig),),
                 (T + "test_tolerance.py::test_wrong_kernels_fail",), "the job's own self test")


def get(name: str) -> Mutant:
    if name == "control":
        return CONTROL
    return MUTANTS[name]


def resolve(target: str) -> Tuple[Any, str]:
    """(owner object, attribute name) of "module:attr.path"; raises if any part is missing."""
    mod, _, path = target.partition(":")
    obj: Any = importlib.import_module(mod)
    parts = path.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    if not hasattr(obj, parts[-1]):
        raise AttributeError(f"{target}: {type(obj).__name__} has no attribute {parts[-1]}")
    return obj, parts[-1]


def _owned(obj, attr: str) -> bool:
    return attr in getattr(obj, "__dict__", {})


@contextlib.contextmanager
def apply(name: str) -> Iterator[Mutant]:
    """Apply mutant ``name`` and put every swapped attribute back afterwards."""
    m = get(name)
    undo: List[Tuple[Any, str, Any, bool]] = []
    try:
        for target, make in m.swaps:
            obj, attr = resolve(target)
            own = _owned(obj, attr)
            orig = obj.__dict__[attr] if own else getattr(obj, attr)
            undo.append((obj, attr, orig, own))
            setattr(obj, attr, make(getattr(obj, attr)))
        yield m
    finally:
        for obj, attr, orig, own in reversed(undo):
            if own:
                setattr(obj, attr, orig)
            else:
                delattr(obj, attr)


# ----------------------------------------------------------------------------- pytest plugin

_ACTIVE: List[Any] = []


def pytest_addoption(parser):
    parser.addoption("--truestar-mutant", default=None,
                     help="apply this checker mutant (tests/mutants.py) for the whole run")


def pytest_configure(config):
    name = config.getoption("--truestar-mutant", default=None)
    if name:
        cm = apply(name)
        cm.__enter__()
        _ACTIVE.append(cm)
        print(f"[mutants] applied {name}: {get(name).what}")


def pytest_unconfigure(config):
    while _ACTIVE:
        _ACTIVE.pop().__exit__(None, None, None)
