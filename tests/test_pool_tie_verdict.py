"""Max pool winners in the noise verdict (docs/history/TRAINING_LOG.md, Verified by default).

``max_pool2d_grad`` sends the cotangent of each window to its first maximal cell. Two cells of a
window within float32 rounding of each other can win either way in a correct float32 run, and
everything behind the pool (the weight gradient of the convolution in front of it) moves by one
whole term. Measured on resnet18 at batch 32: one window of 6.4 million chose another cell (float64
values 4e-8 apart) and moved the ``conv1.weight`` gradient by 1e-4, while the weight gradient kernel
itself was 5e-7 from float64 on the cotangent it was given. The verdict now records the winners of
the compiled run, replays them in the float64 reference and in the float32 evaluation, and accepts a
changed winner only as a near tie.

* the reference winners (``max_pool2d_taps``) and the rerouting by given winners;
* a winner changed on a near tie is adjudicated (TS783) and the output judged against the replay;
* a winner changed far from a tie is refused, and so is a wrong output next to a near tie;
* the older rules ("derived", "bar", "auto" without state) adjudicate winners by the same code: a
  winner changed 4 float32 steps from a tie passed there with the output 0.77 off float64;
* the long sum of the convolution weight gradient: float64 agreement on the shapes of the first
  layer of resnet18 and the same bits run to run.
"""

import os
import tempfile

import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar.compiler import ProgramMismatchError, compile_program  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.ir import reference as iref  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402
from truestar.kernel import verify as kverify  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")
POOLS = [dict(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
         dict(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False),
         dict(kernel_size=[3, 2], stride=[1, 2], padding=[1, 0], dilation=[2, 1], ceil_mode=False)]


# ----------------------------------------------------------------------------- the reference


@pytest.mark.parametrize("attrs", POOLS)
def test_reference_winners_are_the_first_maximum_and_reroute_bitwise(attrs):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 4, (2, 3, 9, 8), generator=g).double()      # many exact ties
    xr = x.clone().requires_grad_()
    y, idx = F.max_pool2d(xr, attrs["kernel_size"], attrs["stride"], attrs["padding"], attrs["dilation"],
                          return_indices=True)
    cot = torch.randn(y.shape, generator=g, dtype=torch.float64)
    taps = iref.max_pool2d_taps(attrs, x, tuple(y.shape[2:]))
    assert taps.dtype == torch.int64 and torch.equal(taps, idx)      # PyTorch's tie rule
    out = iref.IMPLS["max_pool2d_grad"](attrs, [x, cot], tuple(x.shape))
    (want,) = torch.autograd.grad(y, xr, cot)
    assert torch.allclose(out, want, rtol=0, atol=1e-15)
    # given its own winners the op returns the same bits; given others, the cotangent moves with them
    again = iref._max_pool2d_grad(attrs, [x, cot], tuple(x.shape), taps=taps)
    assert torch.equal(out, again)
    if attrs["kernel_size"] != 2:
        return
    old = int(taps[0, 0, 0, 0])                    # windows do not overlap: its cells are 0, 1, 8, 9
    new = 9 if old != 9 else 0
    moved = taps.clone()
    moved[0, 0, 0, 0] = new
    diff = iref._max_pool2d_grad(attrs, [x, cot], tuple(x.shape), taps=moved) - out
    flat = diff[0, 0].reshape(-1)
    assert flat[new] == cot[0, 0, 0, 0] and flat[old] == -cot[0, 0, 0, 0] and int((diff != 0).sum()) == 2


def test_reference_winners_of_nan_and_padding_only_windows():
    attrs = dict(kernel_size=2, stride=2, padding=1, dilation=1, ceil_mode=False)
    x = torch.zeros(1, 1, 4, 4, dtype=torch.float64)
    x[0, 0, 0, 0] = float("nan")
    x[0, 0, 3, 3] = -float("inf")           # the corner window: its one real cell is -inf and takes it
    x[0, 0, 0, 3] = -float("inf")           # window [0, 2]: -inf in the padding comes first, no cell takes it
    taps = iref.max_pool2d_taps(attrs, x, (3, 3))
    assert int(taps[0, 0, 0, 0]) == -1 and int(taps[0, 0, 0, 2]) == -1
    assert int(taps[0, 0, 2, 2]) == 15 and int(taps[0, 0, 1, 1]) == 5
    cot = torch.ones(1, 1, 3, 3, dtype=torch.float64)
    out = iref.IMPLS["max_pool2d_grad"](attrs, [x, cot], (1, 1, 4, 4))
    assert out[0, 0, 0, 0] == 0 and out[0, 0, 0, 3] == 0 and out[0, 0, 3, 3] == 1 and float(out.sum()) == 7.0


# ----------------------------------------------------------------------------- the verdict


def pool_program(wiring_output: bool = False):
    """h = x @ I is its own kernel (h equals x exactly); the pool gradient routes the cotangent u by
    the winners of the h it received, as the backward pass of a pool behind a convolution does.
    Window [0, 0, 0, 0] holds 3.0 at its first and its last cell: float64 takes the first."""
    g = torch.Generator().manual_seed(0)
    b = Builder("pool_tie")
    x = b.input("x", torch.float32, ("B", 2, 6, 6))
    u = b.input("u", torch.float32, ("B", 2, 3, 3))
    h = b.op("matmul", x, b.param("eye", torch.eye(6)))
    d = b.op("max_pool2d_grad", h, u, kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    outs = [b.op("mul", d, b.param("two", torch.full((), 2.0)))]
    if wiring_output:
        outs.append(b.op("select", b.op("permute", h, dims=[1, 0, 2, 3]), dim=0, index=1))
    xv = torch.randn(3, 2, 6, 6, generator=g).clamp(-2.0, 2.0)
    xv[0, 0, 0, 0] = 3.0
    xv[0, 0, 1, 1] = 3.0
    uv = torch.randn(3, 2, 3, 3, generator=g)
    uv[0, 0, 0, 0] = 1.5
    return b.build(outs), [xv, uv]


def nudge(cp, at, by):
    """The compiled h is off by ``by`` at ``at`` (2^-21: one float32 rounding of 3.0 or so)."""
    step = next(s for s in cp.plan.steps if s.ops() == ["matmul"])
    real = step.run

    def run(env, rt):
        real(env, rt)
        env[step.out] = env[step.out].clone()
        env[step.out][at] += by

    step.run = run


@pytest.mark.parametrize("device", DEVICES)
def test_a_pool_winner_changed_on_a_near_tie_is_adjudicated_not_refused(device):
    prog, inputs = pool_program()
    cp = compile_program(prog, device, end_to_end="noise")
    nudge(cp, (0, 0, 1, 1), 2.0 ** -21)                 # the last cell of the window now wins
    with pytest.warns(R.NearTieWarning, match="TS783") as rec:
        (out,) = cp([t.to(device) for t in inputs])
    assert cp.verified
    [tie] = cp.near_ties
    assert tie["op"] == "max_pool2d_grad" and tie["at"] == [0, 0, 0, 0] and tie["count"] == 1 and tie["near"]
    assert tie["lhs_value"] == 3.0 and tie["rhs_value"] == 3.0 and tie["max_margin"] == 0.0
    assert "max_pool2d_grad" in str(rec[0].message)
    # the routing of this run was returned, and every output was held to its float32 noise bar
    assert float(out[0, 0, 1, 1]) == 3.0 and float(out[0, 0, 0, 0]) == 0.0
    assert all(r["error"] == 0.0 and r["bar"] < 2e-4 for r in cp.noise_bounds)
    # the same run without the changed winner needs no adjudication
    plain = compile_program(prog, device, end_to_end="noise")
    plain([t.to(device) for t in inputs])
    assert plain.verified and not plain.near_ties


def test_a_pool_winner_changed_far_from_a_tie_is_refused():
    """A layout step that moves rows wrongly (not region checked) feeds the pool: its winners are
    decided on values far from any tie. Replaying them would explain the output exactly; they are
    refused because float64 has the two cells far apart."""
    g = torch.Generator().manual_seed(3)
    b = Builder("pool_wiring")
    x = b.input("x", torch.float32, ("B", 2, 6, 6))
    u = b.input("u", torch.float32, ("B", 2, 3, 3))
    ht = b.op("permute", b.op("matmul", x, b.param("eye", torch.eye(6))), dims=[0, 1, 3, 2])
    d = b.op("max_pool2d_grad", ht, u, kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    prog = b.build([b.op("mul", d, b.param("two", torch.full((), 2.0)))])
    inputs = [torch.randn(3, 2, 6, 6, generator=g), torch.randn(3, 2, 3, 3, generator=g)]
    cp = compile_program(prog, "cpu", end_to_end="noise")
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(0)], shape)
    with pytest.raises(ProgramMismatchError, match="not a near tie") as e:
        cp(inputs)
    assert e.value.stage == "end_to_end" and e.value.op == "max_pool2d_grad"


def test_a_wrong_output_next_to_a_pool_near_tie_is_refused():
    prog, inputs = pool_program(wiring_output=True)
    cp = compile_program(prog, "cpu", end_to_end="noise")
    nudge(cp, (0, 0, 1, 1), 2.0 ** -21)
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(0)], shape)   # moves data wrongly
    with pytest.raises(ProgramMismatchError, match="wired wrongly") as e:
        cp(inputs)
    assert e.value.stage == "end_to_end" and e.value.value == "select"


def test_a_cotangent_routed_to_the_wrong_cell_is_refused():
    """The winners are recorded from the values the pool received, never from what its kernel did: a
    pool gradient that sends cotangents to cells that did not win fails the check of its region."""
    prog, inputs = pool_program()
    cp = compile_program(prog, "cpu", end_to_end="noise")
    step = next(s for s in cp.plan.steps if "max_pool2d_grad" in s.ops())
    real = step.run

    def run(env, rt):
        real(env, rt)
        env[step.out] = env[step.out].clone()
        env[step.out][2, 1] = env[step.out][2, 1].flip(0)

    step.run = run
    with pytest.raises(ProgramMismatchError) as e:
        cp(inputs)
    assert e.value.stage == "region"


def _flip_case(gap, big=1.0):
    """One node and its captures as the noise verdict holds them: channel 0 holds values of 1e3
    whose float32 evaluation is off by 1e-4, channel 1 holds values near 1 that are exact in
    float32 up to rounding, and window [0, 1, 0, 0] (its cells are 0, 1, 4, 5) was decided the other
    way than float64 on cells ``gap`` apart. ``big`` other than 1: channel 0 is plain noise of size 1
    and the window holds values near ``big``, above the tensor's rms."""
    b = Builder("flip")
    h = b.input("h", torch.float32, (1, 2, 4, 4))
    u = b.input("u", torch.float32, (1, 2, 2, 2))
    d = b.op("max_pool2d_grad", h, u, kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    prog = b.build([d])
    n = next(m for m in prog.nodes if m.op == "max_pool2d_grad")
    g = torch.Generator().manual_seed(1)
    x64 = torch.randn(1, 2, 4, 4, generator=g, dtype=torch.float64)
    x64[0, 0] *= 1e3 if big == 1.0 else 1.0
    x64[0, 1, 0, 0], x64[0, 1, 0, 1], x64[0, 1, 1, 0], x64[0, 1, 1, 1] = big, big - gap, 0.5, 0.25
    x32 = x64.clone()
    if big == 1.0:
        x32[0, 0] += 1e-4 * torch.randn(4, 4, generator=g, dtype=torch.float64).sign()
    x32[0, 1] = x64[0, 1].float().double()
    nat = iref.max_pool2d_taps(n.attrs, x64, (2, 2))
    got = nat.clone()
    assert int(nat[0, 1, 0, 0]) == 0
    got[0, 1, 0, 0] = 1                                  # this run routed to the cell ``gap`` below
    out = n.outputs[0]
    cp = R.CompiledProgram.__new__(R.CompiledProgram)
    return cp._noise_flip(n, {id(out): got}, {id(out): nat, id(h): x64}, {id(h): x32, id(out): nat}, {})


def test_a_flipped_window_is_judged_by_its_own_noise_not_the_tensors():
    """Review M5: channel 0 of large values carried 1e-4 of float32 noise, and the tensor wide
    maximum made a 1e-5 gap in a window of values near 1 (100 float32 steps) a near tie, which
    was then replayed into the reference, so the end to end compare agreed by construction."""
    flip = _flip_case(1e-5)
    assert flip is not None and flip["op"] == "max_pool2d_grad" and flip["at"] == [0, 1, 0, 0]
    assert not flip["near"], flip
    # cells one float32 step apart in that window are still a near tie
    assert _flip_case(2.0 ** -24)["near"]


def test_the_local_band_is_never_wider_than_the_tensor_wide_one(monkeypatch):
    """A window of values above the tensor's rms must not get a wider floor than before."""
    for gap in (0.0, 2.0 ** -24, 1e-7, 1e-6, 2.0 ** -17, 1e-5, 1e-3, 0.1):   # 2^-17 is exact at 50
        for big in (1.0, 50.0):
            local = _flip_case(gap, big)["near"]
            with monkeypatch.context() as m:
                m.setattr(R.CompiledProgram, "_local_noise", lambda *a: None)
                wide = _flip_case(gap, big)["near"]
            assert wide or not local, (gap, big)
    assert _flip_case(0.0)["near"]                       # equal cells are always a tie


@pytest.mark.parametrize("special", [(), (float("inf"), -float("inf")), (float("nan"),), (0.0, -0.0)])
@pytest.mark.parametrize("attrs", POOLS)
@pytest.mark.parametrize("device", DEVICES)
def test_the_kernel_routes_by_the_reference_rule_on_the_x_it_received(attrs, device, special):
    """The recorded winner of each window is the reference tie rule applied to the float32 x the
    kernel read (converted to float64 exactly), not read from the kernel. They agree because the
    kernel's rule is the same one (the first maximum in row major order of the same float32 values):
    with small integer cotangents every routed sum is exact, so the kernel's output equals the
    reference routed by those winners bit for bit, on inputs full of exact and one step ties."""
    g = torch.Generator().manual_seed(2)
    xv = torch.randint(0, 3, (2, 3, 8, 9), generator=g).float()
    xv = torch.where(torch.rand(xv.shape, generator=g) < 0.3, torch.nextafter(xv, torch.tensor(9.0)), xv)
    for v in special:
        xv = torch.where(torch.rand(xv.shape, generator=g) < 0.2, torch.tensor(v), xv)
    oh, ow = F.max_pool2d(xv, attrs["kernel_size"], attrs["stride"], attrs["padding"], attrs["dilation"]).shape[2:]
    uv = torch.randint(1, 50, (2, 3, oh, ow), generator=g).float()
    b = Builder("routing")
    x = b.input("x", torch.float32, xv.shape)
    u = b.input("u", torch.float32, uv.shape)
    prog = b.build([b.op("max_pool2d_grad", x, u, **attrs)])
    cp = compile_program(prog, device)
    (out,) = cp([xv.to(device), uv.to(device)])
    taps = iref.max_pool2d_taps(attrs, xv.double(), (oh, ow))
    want = iref._max_pool2d_grad(attrs, [xv.double(), uv.double()], tuple(xv.shape), taps=taps)
    assert torch.equal(out.cpu().double(), want)


# ----------------------------------------------------------------------------- the older rules

# "derived", "bar" and "auto" on a call that writes no state judge by the fixed bar and the derived
# bound. The derived bound models a tie as either outcome, so before winners were recorded there it
# accepted a flipped winner its error model could reach: cells 2^-20 apart (4 float32 steps of 3.0,
# far outside float32 noise on an exact identity product) passed with the output 0.77 off float64.
OLDER = ["derived", "bar", "auto"]


def gap_program(gap):
    prog, inputs = pool_program()
    inputs[0][0, 0, 1, 1] = 3.0 - gap               # float64 takes the first cell by ``gap``
    return prog, inputs


@pytest.mark.parametrize("mode", OLDER)
def test_older_rules_refuse_a_pool_winner_changed_away_from_a_near_tie(mode):
    gap = 2.0 ** -20
    prog, inputs = gap_program(gap)
    cp = compile_program(prog, "cpu", end_to_end=mode)
    nudge(cp, (0, 0, 1, 1), 2 * gap)                # within the region bar of the matmul; the last cell wins
    with pytest.raises(ProgramMismatchError, match="not a near tie") as e:
        cp(inputs)
    assert e.value.stage == "end_to_end" and e.value.op == "max_pool2d_grad"
    assert not cp.verified and not cp.near_ties and not cp.derived_accepts


@pytest.mark.parametrize("mode", OLDER)
@pytest.mark.parametrize("device", DEVICES)
def test_older_rules_adjudicate_a_pool_near_tie_like_the_noise_verdict(mode, device):
    prog, inputs = pool_program()
    cp = compile_program(prog, device, end_to_end=mode)
    nudge(cp, (0, 0, 1, 1), 2.0 ** -21)
    with pytest.warns(R.NearTieWarning, match="TS783"):
        (out,) = cp([t.to(device) for t in inputs])
    assert cp.verified
    [tie] = cp.near_ties
    assert tie["op"] == "max_pool2d_grad" and tie["at"] == [0, 0, 0, 0] and tie["count"] == 1 and tie["near"]
    assert tie["max_margin"] == 0.0
    # judged against the float64 reference taking this run's winners: exact, no derived acceptance
    assert float(out[0, 0, 1, 1]) == 3.0 and float(out[0, 0, 0, 0]) == 0.0
    assert cp.max_error == 0.0 and not cp.derived_accepts
    # the same adjudication as the noise verdict gives
    noise = compile_program(prog, device, end_to_end="noise")
    nudge(noise, (0, 0, 1, 1), 2.0 ** -21)
    with pytest.warns(R.NearTieWarning):
        noise([t.to(device) for t in inputs])
    assert noise.near_ties == cp.near_ties


@pytest.mark.parametrize("mode", ["noise", "bar"])
def test_a_program_record_keeps_the_near_ties_of_the_call_that_made_it(mode):
    """The second compile of the same program on the same inputs is accepted from the compile cache
    record (same kernels, same output bits): it names the same near ties, with the same warning."""
    prog, inputs = pool_program()
    inputs[1][1, 1, 1, 1] = 0.5 + len(mode)          # a record of this test alone
    seen = []
    for _ in range(2):
        cp = compile_program(prog, "cpu", end_to_end=mode)
        nudge(cp, (0, 0, 1, 1), 2.0 ** -21)
        with pytest.warns(R.NearTieWarning, match="TS783"):
            cp(inputs)
        seen.append((cp.compile_cache["verify"], cp.near_ties))
    assert [s[0] for s in seen] == ["stored", "hit"]
    assert seen[0][1] == seen[1][1] and seen[1][1][0]["op"] == "max_pool2d_grad"


def mask_program(margin):
    """out = u where h > 0, else 0, with h = x @ I (the backward pass of a relu): the mask is decided
    on h, and cell [0, 0] of x is ``margin`` below zero. A second product reads h, so h is stored
    by a kernel of its own."""
    g = torch.Generator().manual_seed(1)
    b = Builder("relu_mask")
    x = b.input("x", torch.float32, ("B", 6))
    u = b.input("u", torch.float32, ("B", 6))
    h = b.op("matmul", x, b.param("eye", torch.eye(6)))
    m = b.op("gt", h, b.param("zero", torch.zeros(())))
    out = b.op("where", m, u, b.op("full_like", u, value=0.0, dtype=None))
    z = b.op("matmul", b.op("relu", h), b.param("w2", torch.randn(6, 6, generator=g)))
    xv = torch.randn(3, 6, generator=g).clamp(0.25, 2.0)
    xv[0, 0] = -margin
    uv = torch.randn(3, 6, generator=g)
    uv[0, 0] = 1.5
    return b.build([out, z]), [xv, uv]


@pytest.mark.parametrize("kind", ["max pool winner", "relu mask"])
@pytest.mark.parametrize("mode", ["noise"] + OLDER)
def test_the_compile_cache_never_skips_a_verdict_that_depends_on_the_values(kind, mode, tmp_path, monkeypatch):
    """A compiled h that is slightly off decides nothing on inputs A (every decision is far from a
    tie), so the call passes and may be recorded. On inputs B of the same shapes the same compiled
    program takes another decision than float64 and the output is off by a whole term. A new compile
    on B must still judge that call: a record made on A says nothing about the decisions of B."""
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("TRUESTAR_COMPILE_CACHE", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    gap = 2.0 ** -20
    if kind == "max pool winner":
        make, at, by = gap_program, (0, 0, 1, 1), 2 * gap
    else:
        make, at, by = mask_program, (0, 0), 2 * gap

    def call(inputs, prog):
        cp = compile_program(prog, "cpu", end_to_end=mode)
        nudge(cp, at, by)
        return cp, cp(inputs)[0]

    prog, b_inputs = make(gap)
    with monkeypatch.context() as m:                # the premise: with no cache, B is refused
        m.setenv("TRUESTAR_COMPILE_CACHE", "0")
        with pytest.raises(ProgramMismatchError):
            call(b_inputs, prog)
    prog, a = make(1.0)
    first, _ = call(a, prog)
    assert first.verified and first.compile_cache["verify"] == "stored"
    prog, b_inputs = make(gap)
    assert [t.shape for t in a] == [t.shape for t in b_inputs]
    with pytest.raises(ProgramMismatchError):       # and a record made on A does not change that
        call(b_inputs, prog)
    # the cache still serves what it may: the very inputs a verified call has seen
    prog, a = make(1.0)
    again, _ = call(a, prog)
    assert again.compile_cache["verify"] == "hit"


@pytest.mark.parametrize("mode", OLDER)
def test_older_rules_refuse_a_wrong_output_next_to_a_pool_near_tie(mode):
    prog, inputs = pool_program(wiring_output=True)
    cp = compile_program(prog, "cpu", end_to_end=mode)
    nudge(cp, (0, 0, 1, 1), 2.0 ** -21)
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(0)], shape)
    with pytest.warns(R.NearTieWarning), pytest.raises(ProgramMismatchError) as e:
        cp(inputs)
    assert e.value.stage == "end_to_end" and e.value.value == "select" and not cp.verified


@pytest.mark.parametrize("mode", OLDER)
def test_older_rules_run_no_float32_evaluation_while_no_winner_changes(mode, monkeypatch):
    prog, inputs = pool_program()
    cp = compile_program(prog, "cpu", end_to_end=mode)
    real, seen = cp._ref_run, []

    def ref_run(p, ins, dev, dtype=None, **kw):
        seen.append(dtype)
        return real(p, ins, dev, dtype=dtype, **kw)

    monkeypatch.setattr(cp, "_ref_run", ref_run)
    (out,) = cp(inputs)
    want = ir.run(prog, *[t.double() for t in inputs])[0]
    assert cp.verified and not cp.near_ties and seen == [None]
    assert torch.equal(out.double(), want)


@pytest.mark.parametrize("gap, near", [(0.0, True), (2.0 ** -20, False)])
def test_without_a_float32_evaluation_only_the_floor_is_a_near_tie(gap, near, monkeypatch):
    """No float32 path for an op: no noise is measured, so a winner may change only within
    NOISE_FACTOR * 2^-24 of the rms of the pool input."""
    prog, inputs = gap_program(gap)
    cp = compile_program(prog, "cpu", end_to_end="bar")
    nudge(cp, (0, 0, 1, 1), max(2 * gap, 2.0 ** -21))
    real = cp._ref_run

    def ref_run(p, ins, dev, dtype=None, **kw):
        if dtype is not None:
            raise NotImplementedError("no float32 path")
        return real(p, ins, dev, dtype=dtype, **kw)

    monkeypatch.setattr(cp, "_ref_run", ref_run)
    if near:
        with pytest.warns(R.NearTieWarning, match="TS783"):
            cp(inputs)
        assert cp.verified and cp.near_ties[0]["noise"] == 0.0
    else:
        with pytest.raises(ProgramMismatchError, match="not a near tie"):
            cp(inputs)


# ----------------------------------------------------------------------------- the long sum itself


def _stem_weight_grad():
    b = Builder("stem_weight_grad")
    x = b.input("x", torch.float32, (32, 3, 224, 224))
    g = b.input("g", torch.float32, (32, 64, 112, 112))
    return b.build([b.op("conv2d_weight_grad", x, g, kernel_size=[7, 7], stride=2, padding=3, dilation=1,
                         groups=1)])


@needs_gpu
def test_stem_weight_gradient_sum_of_401408_terms_is_as_close_to_float64_as_torch_and_bitwise():
    """The first layer of resnet18 at batch 32: each weight is a sum over 32 x 112 x 112 terms, most
    of them zero behind a relu and a pool. The compiled sum (slabs of the contraction, then row
    chunks added in a fixed order) must be within the factor of the verdict of what the convolution
    gradient of torch shows against float64, and give the same bits on every call and compile."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(32, 3, 224, 224, generator=gen)
    g = torch.randn(32, 64, 112, 112, generator=gen) * 4e-5
    g = g * (torch.rand(g.shape, generator=gen) < 0.16)            # the measured share of live cells
    prog = _stem_weight_grad()
    want = ir.run(prog, x.double(), g.double())[0]
    cp = compile_program(prog, "cuda")
    a1 = cp([x.cuda(), g.cuda()])[0].clone()
    a2 = cp([x.cuda(), g.cuda()])[0].clone()
    a3 = compile_program(prog, "cuda")([x.cuda(), g.cuda()])[0]
    assert torch.equal(a1, a2) and torch.equal(a1, a3)
    t32 = torch.nn.grad.conv2d_weight(x.cuda(), (64, 3, 7, 7), g.cuda(), stride=2, padding=3)
    err = kverify.compare("ts", a1.double().cpu().numpy(), want.numpy(), 0.0).error
    floor = kverify.compare("torch", t32.double().cpu().numpy(), want.numpy(), 0.0).error
    assert err <= max(R.NOISE_FACTOR * floor, R.NOISE_FLOOR), (err, floor)
    assert err < 8e-6, err          # 32 float32 roundings would be 1.9e-6; measured 5e-7 to 1.3e-6
