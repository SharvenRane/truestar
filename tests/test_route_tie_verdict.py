"""topk routes in the end to end verdict (docs/MOE.md, Near ties at the router).

A mixture of experts router sends a token to the k experts of the largest scores. Two scores within
rounding of each other at the k boundary send it to another expert, and the output of that token
changes by a whole expert output. Measured on the benchmark blocks at 512 tokens in bfloat16: 2
tokens of the Mixtral block and 17 of the Qwen3 MoE block took another expert set than float64, which
moved the output by 0.62 and 0.20 of its largest value, while the same computation is 0.004 from
float64 run on the same routes. The verdict compared two different routings. It now records the
routes of the compiled run, refuses one that differs from float64 away from a near tie, and judges
the outputs at the unchanged bar against the float64 reference taking the routes of this run.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar.compiler import ProgramMismatchError, compile_program  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.ir import reference as iref  # noqa: E402
from truestar.ir.autodiff import grad  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402
from truestar.ir.moe_ops import definition  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
MODES = ["noise", "derived", "bar", "auto"]


def route_program(gap, wiring_output=False):
    """h = x @ I is its own kernel; topk picks the 2 largest of each row of h; the output reads u at
    those places. Row 0 holds 3.0 at place 1 and 3.0 - gap at place 4, behind 5.0 at place 0."""
    g = torch.Generator().manual_seed(0)
    b = Builder("route_tie")
    x = b.input("x", torch.float32, ("B", 6))
    u = b.input("u", torch.float32, ("B", 6))
    h = b.op("matmul", x, b.param("eye", torch.eye(6)))
    v, i = b.op_multi("topk", h, k=2, dim=1, largest=True, sorted=True)
    outs = [b.op("mul", b.op("gather", u, i, dim=1), v)]
    if wiring_output:
        outs.append(b.op("select", b.op("permute", h, dims=[1, 0]), dim=0, index=1))
    xv = torch.randn(4, 6, generator=g).clamp(-2.0, 2.0)
    xv[0, 0], xv[0, 1], xv[0, 4] = 5.0, 3.0, 3.0 - gap
    uv = torch.randn(4, 6, generator=g)
    uv[0, 1], uv[0, 4] = 1.5, -1.0
    return b.build(outs), [xv, uv]


def nudge(cp, op, fn):
    step = next(s for s in cp.plan.steps if op in s.ops())
    real = step.run

    def run(env, rt):
        real(env, rt)
        env[step.out] = fn(env[step.out].clone())

    step.run = run


def add(at, by):
    def fn(t):
        t[at] += by
        return t
    return fn


def test_the_reference_reads_the_values_at_overridden_routes():
    prog, (x, u) = route_program(2.0 ** -21)
    i = next(n for n in prog.nodes if n.op == "topk").outputs[1]
    cap = {id(i): None}
    (own,) = iref.run(prog, x, u, capture=cap)
    assert cap[id(i)][0].tolist() == [0, 1]
    routes = cap[id(i)].clone()
    routes[0, 1] = 4
    (out,) = iref.run(prog, x, u, overrides={id(i): routes})
    assert float(out[0, 1]) == -1.0 * float(x[0, 4].double()) and torch.equal(out[1:], own[1:])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", DEVICES)
def test_a_route_changed_on_a_near_tie_is_adjudicated_not_refused(device, mode):
    prog, inputs = route_program(2.0 ** -22)
    cp = compile_program(prog, device, end_to_end=mode)
    nudge(cp, "matmul", add((0, 4), 2.0 ** -21))
    with pytest.warns(R.NearTieWarning, match="TS783"):
        (out,) = cp([t.to(device) for t in inputs])
    [tie] = cp.near_ties
    assert cp.verified and tie["op"] == "topk" and tie["at"] == [0, 1] and tie["count"] == 1 and tie["near"]
    assert float(out[0, 1]) < -2.9                         # the route of this run was returned
    assert cp.max_error < 1e-6 and not cp.derived_accepts  # and judged against float64 on that route


@pytest.mark.parametrize("mode", MODES)
def test_a_route_changed_away_from_a_near_tie_is_refused(mode):
    gap = 2.0 ** -18
    prog, inputs = route_program(gap)
    cp = compile_program(prog, "cpu", end_to_end=mode)
    nudge(cp, "matmul", add((0, 4), 2 * gap))              # within the region bar of the matmul
    with pytest.raises(ProgramMismatchError, match="not a near tie") as e:
        cp(inputs)
    assert e.value.op == "topk" and not cp.verified and not cp.near_ties


@pytest.mark.parametrize("mode", MODES)
def test_a_wrong_output_next_to_a_near_tie_is_still_refused(mode):
    prog, inputs = route_program(2.0 ** -22, wiring_output=True)
    cp = compile_program(prog, "cpu", end_to_end=mode)
    nudge(cp, "matmul", add((0, 4), 2.0 ** -21))
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(0)], shape)   # moves data wrongly
    with pytest.raises(ProgramMismatchError) as e:
        cp(inputs)
    assert e.value.stage == "end_to_end" and e.value.value == "select"


def test_a_record_of_one_input_says_nothing_about_the_routes_of_another():
    """The same program on inputs of the same shapes: the first call is recorded, the second takes a
    route away from a near tie and is judged on its own."""
    prog, inputs = route_program(2.0 ** -22)
    compile_program(prog, "cpu", end_to_end="bar")(inputs)
    prog, inputs = route_program(2.0 ** -18)
    cp = compile_program(prog, "cpu", end_to_end="bar")
    nudge(cp, "matmul", add((0, 4), 2.0 ** -17))
    with pytest.raises(ProgramMismatchError, match="not a near tie"):
        cp(inputs)


# ----------------------------------------------------------------------------- a bfloat16 router


def moe_program(T=512, E=8, k=2, H=64, inter=48, seed=0):
    """The form the transformers MoE blocks import to: a bfloat16 router, its softmax in float32."""
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    b = Builder("moe_bf16")
    x = b.input("x", bf, (T, H))
    gate = b.param("gate", (torch.randn(E, H, generator=g) / H ** 0.5).to(bf))
    gu = b.param("gate_up", (torch.randn(E, 2 * inter, H, generator=g) / H ** 0.5).to(bf))
    dn = b.param("down", (torch.randn(E, H, inter, generator=g) / inter ** 0.5).to(bf))
    s = b.op("softmax", b.op("cast", b.op("linear", x, gate, None), dtype=torch.float32), dim=-1)
    v, i = b.op_multi("topk", s, k=k, dim=1, largest=True, sorted=True)
    w = b.op("div", v, b.op("sum", v, dims=[-1], keepdim=True))
    y = b.op("moe_experts", x, i, w, gu, dn, act="silu")
    return b.build([y]), torch.randn(T, H, generator=g).to(bf)


@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_bfloat16_moe_is_judged_on_its_own_routes(device, train):
    prog, x = moe_program()
    params = dict(prog.param_data)
    args = [x]
    if train:
        prog = grad(prog, wrt=["x", "gate", "gate_up", "down"], of=[0], seed="input")
        args.append(torch.randn(x.shape, generator=torch.Generator().manual_seed(9)).to(x.dtype))
    cp = compile_program(prog, device, "bfloat16", allow_tf32=False, mixed=True)
    with pytest.warns(R.NearTieWarning, match="TS783"):
        outs = cp([t.to(device) for t in args])
    [tie] = cp.near_ties
    assert cp.verified and tie["op"] == "topk" and tie["near"] and tie["count"] >= 1
    # the premise: float64 on its own routes is far from this run, on the routes of this run it is close
    p = {n: t.double() for n, t in params.items()}
    s64 = (x.double() @ p["gate"].T).softmax(-1)
    s16 = (x.float() @ p["gate"].float().T).to(x.dtype).float().softmax(-1)
    err = []
    for s in (s64, s16.double()):
        i = torch.sort(s, dim=-1, descending=True, stable=True).indices[:, :2]
        v = s64.gather(1, i)
        ref = definition(x.double(), i, v / v.sum(-1, keepdim=True), p["gate_up"], p["down"], "silu")
        err.append(float((outs[0].double().cpu() - ref).abs().max() / ref.abs().max()))
    assert err[0] > 0.1 > 2e-2 > err[1], err
    assert cp.max_error < 5e-2                             # the bar of 0.1 is unchanged and far


@pytest.mark.parametrize("device", DEVICES)
def test_bfloat16_moe_with_a_biased_router_is_refused(device):
    """One expert logit 0.04 too large: within the region bar of a bfloat16 product, ten times its
    rounding. Tokens reach that expert that are not on a near tie."""
    prog, x = moe_program()
    cp = compile_program(prog, device, "bfloat16", allow_tf32=False, mixed=True)

    def bias(t):
        t[:, 3] += 0.04
        return t

    nudge(cp, "linear", bias)
    with pytest.raises(ProgramMismatchError, match="not a near tie") as e:
        cp([x.to(device)])
    assert e.value.op == "topk" and e.value.stage == "end_to_end"


def _adjudicate_topk(x64, x32, nat, got, k=2):
    """CompiledProgram._noise_flip on one topk node, fed the float64 and float32 scores and the two
    route choices directly: what the end to end verdict decides for a run that took ``got`` where
    float64 took ``nat`` (the sort tie tests do the same for sort)."""
    b = Builder("topk_adj")
    x = b.input("x", torch.float64, tuple(x64.shape))
    v, i = b.op_multi("topk", x, k=k, dim=-1, largest=True, sorted=True)
    prog = b.build([v, i])
    cp = compile_program(prog, "cpu", "float32")
    n = next(nd for nd in prog.nodes if nd.op == "topk")
    o = n.outputs[1]
    cap64 = {id(n.inputs[0]): x64, id(o): nat}
    cap32 = {id(n.inputs[0]): x32}
    return cp._noise_flip(n, {id(o): got}, cap64, cap32, {})


def test_a_large_imprecise_score_does_not_widen_the_band_of_two_small_ones():
    """The topk band was the row's largest float32 error: the 1e6 score (its float32 evaluation 1 off)
    let the run route to 1.0 instead of 3.0, three times apart and computed exactly. Each place is
    now judged by its own two scores' errors, as sort is."""
    x64 = torch.tensor([[1e6, 1.0, 3.0, 0.5]], dtype=torch.float64)
    x32 = x64.clone()
    x32[0, 0] += 1.0                                   # the large score's own rounding
    nat = torch.tensor([[0, 2]])                       # float64: 1e6, then 3
    got = torch.tensor([[0, 1]])                       # planted: 1 instead of 3
    f = _adjudicate_topk(x64, x32, nat, got)
    assert f is not None and not f["near"], f


def test_topk_indices_that_repeat_or_leave_the_row_are_refused():
    x64 = torch.tensor([[1e6, 1.0, 3.0, 0.5]], dtype=torch.float64)
    nat = torch.tensor([[0, 2]])
    for got, why in ((torch.tensor([[0, 0]]), "distinct"), (torch.tensor([[0, 7]]), "outside")):
        f = _adjudicate_topk(x64, x64.clone(), nat, got)
        assert f is not None and not f["near"] and why in f.get("detail", ""), f


def test_a_true_topk_near_tie_is_still_near_with_a_large_score_in_the_row():
    u = 2.0 ** -23
    x64 = torch.tensor([[1e6, 1.0 + 1.4 * u, 1.0 + 1.2 * u, 0.5]], dtype=torch.float64)
    x32 = torch.tensor([[1e6 + 1.0, 1.0 + u, 1.0 + u, 0.5]], dtype=torch.float64)
    nat = torch.tensor([[0, 1]])
    got = torch.tensor([[0, 2]])
    f = _adjudicate_topk(x64, x32, nat, got)
    assert f is not None and f["near"], f
