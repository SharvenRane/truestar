"""First call checks running at once in one process (thread ranks, a server checking two programs).

The reference interpreter's compute dtype was one process wide value that a float32 evaluation (the
noise verdict's independent float32 run, mixed precision bars) swapped and restored around its run.
A second thread's float64 reference running meanwhile computed in float32 and was refused (OVH,
2026-12-01: "reference clamp produced torch.float64 [] but %clamp_1 is declared f64[] =
torch.float32 []" from two native train steps' first calls on thread ranks). The dtype is per thread
now; each thread sets and restores its own (reference.compute_dtype / set_compute_dtype).
"""

import threading

import pytest
import torch


def _step_and_data(seed):
    import truestar
    from truestar import Tensor, nn, optim

    net = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 5))
    globals().update(Tensor=Tensor, net=net, nn=nn)

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 32], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, x), y)

    g = torch.Generator().manual_seed(seed)
    data = [(torch.randn(16, 32, generator=g), torch.randint(0, 5, (16,), generator=g)) for _ in range(2)]
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor="cpu", accumulate=2)
    return step, net.init(seed=seed), data


def _train(step, params, data):
    ts = step.init(params)
    for x, y in data:
        ts, _ = step(ts, x, y)
    return ts


def _leaves(t):
    return [x for k in sorted(t) for x in _leaves(t[k])] if isinstance(t, dict) else [t]


def test_compute_dtype_is_per_thread():
    from truestar.ir import reference as iref

    seen, go, done = {}, threading.Event(), threading.Event()

    def low():
        prev = iref.set_compute_dtype(torch.float32)
        try:
            go.set()
            done.wait(30)
            seen["low"] = iref.compute_dtype()
        finally:
            iref.set_compute_dtype(prev)

    t = threading.Thread(target=low)
    t.start()
    assert go.wait(30)
    seen["main"] = iref.compute_dtype()
    done.set()
    t.join(30)
    assert seen == {"main": torch.float64, "low": torch.float32}
    assert iref.compute_dtype() == torch.float64 and iref.COMPUTE_DTYPE == torch.float64


@pytest.mark.parametrize("threads", [2, 4])
def test_first_call_checks_of_several_steps_at_once_in_one_process(threads):
    """Fail before: the checked first calls of train steps started together in threads failed with the
    reference dtype error above (or passed only when they happened not to overlap). After: every
    thread's step ends bitwise equal to the same step run alone."""
    jobs = [_step_and_data(seed) for seed in range(threads)]
    alone = [_train(*_step_and_data(seed)) for seed in range(threads)]
    out, errs = [None] * threads, []
    start = threading.Barrier(threads)

    def run(i):
        try:
            start.wait(60)
            out[i] = _train(*jobs[i])
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    th = [threading.Thread(target=run, args=(i,)) for i in range(threads)]
    for t in th:
        t.start()
    for t in th:
        t.join(600)
    if errs:
        raise errs[0]
    for got, want in zip(out, alone):
        for a, b in zip(_leaves(got.params), _leaves(want.params)):
            assert torch.equal(a, b)


def test_a_float32_evaluation_in_one_thread_leaves_another_threads_float64_reference_alone(monkeypatch):
    """Deterministic interleaving. Thread A runs the compiled program's own independent float32
    evaluation (CompiledProgram._ref_run with dtype float32) and is held inside it, at its first tanh;
    meanwhile thread B runs the float64 reference of the same program. Fail before (base 2c94b95a):
    B's float64 reference came back in float32 (a declared dtype check raises IRError instead). After:
    B gets float64 results equal to a float64 run alone, and A its float32 results."""
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.ir import reference as iref

    class M(torch.nn.Module):
        def forward(self, x):
            return torch.tanh(x @ x.t()).sum(dim=1) * 0.5

    x = torch.randn(8, 8, generator=torch.Generator().manual_seed(0))
    prog = ir.import_module(M(), (x,))
    cp = compile_program(prog, "cpu", "float32", graphs="off")
    alone = iref.run(prog, x)
    inner = iref.IMPLS["tanh"]
    held, release = threading.Event(), threading.Event()
    a_thread = []

    def gated(attrs, args, shape):
        if threading.current_thread() in a_thread and not held.is_set():
            held.set()
            release.wait(60)
        return inner(attrs, args, shape)
    monkeypatch.setitem(iref.IMPLS, "tanh", gated)
    out, errs = {}, []

    def a():
        try:
            out["a"] = cp._ref_run(prog, [x], None, dtype=torch.float32)
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)
            held.set()

    t = threading.Thread(target=a)
    a_thread.append(t)
    t.start()
    assert held.wait(60)
    try:
        out["b"] = iref.run(prog, x)
    finally:
        release.set()
        t.join(60)
    if errs:
        raise errs[0]
    assert out["b"][0].dtype == torch.float64 and torch.equal(out["b"][0], alone[0])
    assert out["a"][0].dtype == torch.float32


def _cond_program():
    from truestar import ir

    def region(name, body):
        r = ir.Builder(name)
        a, c = r.input("a0", torch.float64, (3,)), r.input("a1", torch.float64, (3,))
        return r.build([body(r, a, c)])

    b = ir.Builder("cond_trace_case")
    x, y = b.input("x", torch.float64, (3,)), b.input("y", torch.float64, (3,))
    then = region("then", lambda r, a, c: r.op("mul", r.op("tanh", a), c))
    other = region("else", lambda r, a, c: r.op("exp", c))
    pred = b.op("gt", b.op("sum", x, dims=None, keepdim=False), b.op("full", shape=[], value=0.0, dtype=torch.float64))
    return b.build(list(b.op_multi("cond", pred, x, y, then_branch=then, else_branch=other)))


def test_a_cond_trace_set_in_one_thread_sees_only_that_threads_conds():
    """The exporter sets the reference interpreter's cond hook around its checks. Thread A sets it (as
    the exporter does, ``reference.COND_TRACE = recorder``) and is held inside its own cond; thread B
    runs a program with a cond and no hook. Fail before: the hook was process wide, so A's recorder
    also recorded B's cond (and A's reset to None cleared any hook B had). After: per thread."""
    from truestar.ir import reference as iref

    prog = _cond_program()
    pos, neg = torch.full((3,), 0.5, dtype=torch.float64), torch.full((3,), -0.5, dtype=torch.float64)
    seen, held, release, errs = [], threading.Event(), threading.Event(), []

    def recorder(attrs, taken, operands, bindings):
        seen.append((threading.current_thread().name, taken))
        if not held.is_set():
            held.set()
            release.wait(60)

    def a():
        try:
            iref.COND_TRACE = recorder
            try:
                iref.run(prog, pos, pos)
            finally:
                iref.COND_TRACE = None
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)
            held.set()

    t = threading.Thread(target=a, name="exporter")
    t.start()
    assert held.wait(60)
    try:
        out = iref.run(prog, neg, pos)       # this thread set no hook
    finally:
        release.set()
        t.join(60)
    if errs:
        raise errs[0]
    assert torch.equal(out[0], torch.exp(pos))
    assert seen == [("exporter", True)], seen
    assert iref.COND_TRACE is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_tf32_flags_flipped_for_a_float32_reference_are_never_seen_by_another_thread():
    """A program compiled with TF32 gets its independent float32 reference run with PyTorch's TF32 flags
    on (process wide flags, flipped for the run and restored after). Thread A is held inside that run;
    thread B asks what PyTorch's own TF32 setting is (what a compiled call with allow_tf32=None follows).
    Fail before: B read the flipped flags (True) while the user's setting was False. After: the flip
    window holds truestar.tf32flags.TF32_LOCK, B's read waits it out and reads False."""
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.compiler.runtime import torch_allows_tf32
    from truestar.ir import reference as iref

    class M(torch.nn.Module):
        def forward(self, x):
            return torch.tanh(x @ x.t())

    x = torch.randn(16, 16, generator=torch.Generator().manual_seed(0))
    prog = ir.import_module(M(), (x,))
    m, c = torch.backends.cuda.matmul, torch.backends.cudnn
    saved = (m.allow_tf32, c.allow_tf32)
    m.allow_tf32 = c.allow_tf32 = False
    try:
        cp = compile_program(prog, "cuda", "float32", allow_tf32=True, graphs="off")
        op = "tanh"
        inner = iref.IMPLS[op]
        held, release, b_done = threading.Event(), threading.Event(), threading.Event()
        a_thread, got, errs = [], {}, []

        def gated(attrs, args, shape):
            if threading.current_thread() in a_thread and not held.is_set():
                held.set()
                release.wait(60)
            return inner(attrs, args, shape)
        iref.IMPLS[op] = gated
        try:
            def a():
                try:
                    cp._ref_run(prog, [x.cuda()], torch.device("cuda"), dtype=torch.float32)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)
                    held.set()

            def b():
                got["b"] = torch_allows_tf32()
                b_done.set()

            ta = threading.Thread(target=a)
            a_thread.append(ta)
            ta.start()
            assert held.wait(60)
            tb = threading.Thread(target=b)
            tb.start()
            got["b_done_while_held"] = b_done.wait(3)
            release.set()
            ta.join(60)
            tb.join(60)
        finally:
            iref.IMPLS[op] = inner
        if errs:
            raise errs[0]
        assert got["b"] is False, got
        assert not got["b_done_while_held"], got     # it waited for the window to close
        assert (m.allow_tf32, c.allow_tf32) == (False, False)
    finally:
        m.allow_tf32, c.allow_tf32 = saved


def test_assigning_compute_dtype_raises_and_names_set_compute_dtype():
    """an old style ``reference.COMPUTE_DTYPE = ...`` (process wide before dist04) must
    never pass silently; it raises and names set_compute_dtype, and this thread's value is unchanged."""
    import truestar.ir.reference as iref
    before = iref.compute_dtype()
    with pytest.raises(AttributeError, match="set_compute_dtype"):
        iref.COMPUTE_DTYPE = torch.float32
    assert iref.compute_dtype() == before
