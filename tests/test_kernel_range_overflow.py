"""A correct float32 calculation that leaves the float32 range partway (where float64 does not) is
its own verdict, TS210: the first op past the range is named with float64's value and a fix hint.
A kernel that overflows because it is wrong (its float64 run is wrong too) stays TS200.

The reference here is a running product in log space, which stays in the float32 range: against
torch.cumprod itself the same sequential kernel is right, since cumprod's own float32 range model
holds the infinity (tolerance._sticky_range, tests/test_verify_range.py)."""
import torch

from truestar.kernelcheck import check_kernel


def _reference(x):
    """The running product of positive x as exp of a running sum of logs: its float32 form never
    holds a value past the range (the largest is the 1e20 the row comes back to)."""
    return torch.exp(torch.cumsum(torch.log(x), dim=1))


def _sequential(x):
    """A correct running product in float32, one multiply per column: once a row passes the float32
    maximum it stays at infinity, where float64 comes back below it."""
    out = x.new_empty(x.shape)
    acc = x.new_ones(x.shape[0])
    for c in range(x.shape[1]):
        acc = acc * x[:, c]
        out[:, c] = acc
    return out


def _wrong(x):
    """A planted bug that overflows: the running product of x * 1e30 (a bad scale), divided back at
    the end only for columns it never overflowed in. Its float64 run is wrong as well."""
    return torch.cumprod(x * 1e30, dim=1) / 1e30


def _inputs():
    x = torch.ones(4, 6)
    x[:, 0] = 1e20
    x[:, 1] = 1e20                     # 1e40: past float32's 3.4e38
    x[:, 2] = 1e-20                    # float64 comes back to 1e20; float32 stays at inf
    x[1:, 3] = 0.5
    return (x,)


def _base(rep):
    return next(r for r in rep.variants if r.kind == "base")


def test_a_float32_range_overflow_is_named_not_called_a_wrong_result():
    rep = check_kernel(_reference, _sequential, _inputs(), device="cpu", shapes=False, families=False,
                       strides=False, repeats=1, drill_ops=False, lean=False, symbolic=False, degeneracy=False)
    base = _base(rep)
    assert base.code == "TS210", (base.code, base.message)
    assert base.status == "suspect"
    msg = base.message
    assert "float32 range" in msg and "aten.mul" in msg and "fix:" in msg, msg


def test_a_kernel_that_overflows_because_it_is_wrong_stays_ts200():
    rep = check_kernel(_reference, _wrong, _inputs(), device="cpu", shapes=False, families=False,
                       strides=False, repeats=1, drill_ops=False, lean=False, symbolic=False, degeneracy=False)
    base = _base(rep)
    assert base.code == "TS200", (base.code, base.message)


def test_numerics_of_a_range_overflow_is_not_ok():
    """a naive logsumexp (exp before the max subtraction) is inf where float64 gives 100;
    the report's numbers verdict must say overflow, not ok, while status stays suspect."""
    def ref(x):
        return torch.logsumexp(x, dim=1)

    def naive(x):
        return torch.log(torch.exp(x).sum(dim=1))

    x = torch.tensor([[100.0, 0.0, -1.0], [1.0, 2.0, 0.5]])          # exp(100) is past float32's range
    rep = check_kernel(ref, naive, (x,), device="cpu", shapes=False, families=False, strides=False,
                       repeats=1, drill_ops=False, lean=False, symbolic=False, degeneracy=False)
    assert "TS210" in rep.codes, rep.to_text()
    assert rep.numerics == "overflow" and rep.status == "suspect", (rep.numerics, rep.status)
    assert rep.as_dict()["numerics"] == "overflow"


def _check(candidate, inputs=None):
    rep = check_kernel(_reference, candidate, inputs or _inputs(), device="cpu", shapes=False, families=False,
                       strides=False, repeats=1, drill_ops=False, lean=False, symbolic=False, degeneracy=False)
    return _base(rep)


def test_uninitialized_memory_is_never_the_op_past_the_range():
    """The G14 red (12-02): _sequential's x.new_empty hands back whatever the allocator held, and
    where that held a NaN or an infinity the trace named new_empty as the first op past the range,
    its float64 rerun (more garbage) was not past it, and a true overflow came back TS200. With
    deterministic algorithms on, torch fills uninitialized float memory with NaN on every machine,
    which makes that case certain here."""
    prev = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        assert bool(torch.isnan(torch.ones(3).new_empty((3,))).all())    # the premise of this test
        base = _check(_sequential)
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=warn)
    assert base.code == "TS210", (base.code, base.message)
    assert "aten.mul" in base.message and "new_empty" not in base.message, base.message


def _sequential_after_a_harmless_infinity(x):
    """The same right running product, after a step that is infinite in float64 too (log of 0,
    masked out of the result): that op is not past the range, the multiply after it is."""
    floor = torch.log(torch.zeros_like(x[:, 0]))                       # -inf in any precision
    acc = torch.where(torch.isfinite(floor), floor, torch.ones_like(floor))
    out = torch.zeros_like(x)
    for c in range(x.shape[1]):
        acc = acc * x[:, c]
        out[:, c] = acc
    return out


def test_an_op_infinite_in_float64_too_does_not_hide_the_overflow():
    base = _check(_sequential_after_a_harmless_infinity)
    assert base.code == "TS210", (base.code, base.message)
    assert "aten.mul" in base.message and "aten.log" not in base.message, base.message


def _sequential_in_place(x):
    """The same right running product with an in place multiply: the op overwrites its own input."""
    out = torch.zeros_like(x)
    acc = torch.ones_like(x[:, 0])
    for c in range(x.shape[1]):
        acc.mul_(x[:, c])
        out[:, c] = acc
    return out


def test_an_in_place_overflow_is_checked_on_the_values_it_read():
    base = _check(_sequential_in_place)
    assert base.code == "TS210", (base.code, base.message)
    assert "aten.mul_" in base.message, base.message


def _float32_only_scale(x):
    """Right in float64, wrong only in float32: a scale the kernel applies on the float32 path only (a
    dtype branch), so its float64 run matches the reference and says nothing about the float32 path."""
    s = 1e10 if x.dtype == torch.float32 else 1.0
    return torch.exp(torch.cumsum(torch.log(x), dim=1)) * s


def test_a_float32_only_bug_is_not_called_a_right_calculation():
    """The float64 gate cannot see a bug that exists only in the float32 path; TS210 ('the calculation is
    right') needs the float64 run to be the same calculation op for op up to the op past the range, so
    a dtype branch stays TS200, a wrong result."""
    x = _inputs()[0].clone()
    x[:, 0] = 1e30                     # 1e30 * 1e10 = 1e40: past float32 only through the bug
    x[:, 1] = 1.0
    x[:, 2] = 1.0
    base = _check(_float32_only_scale, (x,))
    assert base.code == "TS200", (base.code, base.message)
    assert "calculation is right" not in base.message
