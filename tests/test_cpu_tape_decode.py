"""CPU tapes of a KV cache decode step (examples/llama_paged_decode.py, the dense step): the
``index_copy`` cache writes run into buffers of the tape, the embedding read launches its gather
kernel directly, tiny kernels launch serial when that measures faster, the attention mask's
arange is kept and its bool form cast once, and every replay keeps the bits of the ordinary loop
and of cpu_tape.ENABLED off without writing the caller's cache."""

import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))

import llama_paged_decode as P  # noqa: E402
from truestar import ir  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.compiler import cpu_tape  # noqa: E402

C = P.Cfg(vocab=128, dim=64, heads=4, kv_heads=2, head_dim=16, layers=2, ffn=96)
CAP = 32


def _prog():
    from torch.export import Dim
    model = P.make_model(C, seed=0)
    m64 = P.DenseStep(copy.deepcopy(model)).double()
    B, T, S = Dim("B", min=1, max=64), Dim("T", min=1, max=512), Dim("S", min=2, max=4096)
    kc0 = torch.zeros(C.layers, 2, C.kv_heads, 16, C.head_dim, dtype=torch.float64)
    return ir.import_module(m64, (torch.zeros(2, 3, dtype=torch.int64), torch.arange(3), kc0, kc0.clone()),
                            dynamic_shapes=({0: B, 1: T}, {0: T}, {1: B, 3: S}, {1: B, 3: S}), name="dense_step")


def _calls(n):
    g = torch.Generator().manual_seed(5)
    out = []
    for j in range(n):
        kc = torch.randn(C.layers, 1, C.kv_heads, CAP, C.head_dim, generator=g)
        vc = torch.randn(C.layers, 1, C.kv_heads, CAP, C.head_dim, generator=g)
        out.append([torch.tensor([[3 + 5 * j]]), torch.tensor([7 + j]), kc, vc])
    return out


def _bits(ts):
    return [t.detach().contiguous().reshape(-1).view(torch.uint8).clone() for t in ts]


@pytest.fixture(scope="module")
def programs():
    prog = _prog()
    from truestar.compiler import cpu_tape
    old = cpu_tape.ENABLED
    try:
        cpu_tape.ENABLED = False         # read on a plan's first call
        plain = compile_program(prog, "cpu", "float32")
        plain(_calls(1)[0])
        cpu_tape.ENABLED = True
        taped = compile_program(prog, "cpu", "float32")
        taped(_calls(1)[0])
    finally:
        cpu_tape.ENABLED = old
    return plain, taped


def _tape(cp):
    tapes = [t for t in (cp.plan._tapes or {}).values() if isinstance(t, cpu_tape.Tape)]
    assert len(tapes) == 1, getattr(cp.plan, "tape_refusals", None)
    return tapes[0]


def test_decode_tape_keeps_the_bits_and_the_callers_cache(programs):
    plain, taped = programs
    calls = _calls(6)
    held = []
    for args in calls + calls:
        before = _bits(args)
        want = plain(list(args))
        got = taped(list(args))
        assert all(torch.equal(a, b) for a, b in zip(_bits(args), before))
        for a, b in zip(_bits(want), _bits(got)):
            assert torch.equal(a, b)
        held.append(_bits(got))
    tape = _tape(taped)
    kinds = [op[0] for op in tape.ops]
    assert kinds.count(3) == 2 * C.layers          # the K and V cache writes, into kept buffers
    assert kinds.count(4) == 1                     # the embedding read
    assert kinds.count(5) == 1                     # the attention mask kernel and its bool result
    assert kinds.count(6) == 1                     # one float cast of that mask, shared by the layers
    steps = {type(op[1]).__name__ for op in tape.ops if op[0] == 0}
    assert "CreateStep" not in steps               # arange(S): the same every call, kept
    ran = [op[1].nodes[0].op for op in tape.ops if op[0] == 0 and op[1].nodes]
    assert "select" not in ran and "index_copy" not in ran   # each cache select read by its copy
    assert all(op[9] is not None for op in tape.ops if op[0] == 3)
    assert tape.serial                             # tiny kernels launched serial
    # a later call never wrote over the tensors an earlier one returned
    again = [_bits(taped(list(a))) for a in calls]
    for x, y in zip(held[:6], again):
        for a, b in zip(x, y):
            assert torch.equal(a, b)
    # the caller's caches were only read
    for args, fresh in zip(calls, _calls(6)):
        for a, b in zip(args, fresh):
            assert torch.equal(a, b)


def test_decode_tape_matches_its_own_ordinary_loop(programs, monkeypatch):
    """The tape against the ordinary loop of the same plan (cpu_tape off for those calls)."""
    _, taped = programs
    calls = _calls(4)
    got = [_bits(taped(list(a))) for a in calls]
    tapes, taped.plan._tapes = taped.plan._tapes, False
    try:
        want = [_bits(taped(list(a))) for a in calls]
    finally:
        taped.plan._tapes = tapes
    for x, y in zip(want, got):
        for a, b in zip(x, y):
            assert torch.equal(a, b)


def test_decode_tape_reports_a_bad_position(programs):
    """A position past the cache raises after the replay, as on the ordinary loop, and the
    caller's cache keeps every entry."""
    plain, taped = programs
    _tape(taped)
    args = _calls(1)[0]
    args[1] = torch.tensor([CAP + 3])
    keep = _bits(args)
    for cp in (plain, taped):
        with pytest.raises(Exception, match="out of range"):
            cp(list(args))
        for a, b in zip(_bits(args), keep):
            assert torch.equal(a, b)
    good = _calls(2)[1]
    for a, b in zip(_bits(plain(list(good))), _bits(taped(list(good)))):
        assert torch.equal(a, b)


def test_serial_kernels_are_the_same_body_compiled_serial(programs):
    """CompiledKernel.serial_kern: the kernel's own source with parallel=False, written with the
    kernel (tests/test_compiler.py::test_symbolic_batch_compiles_once: a tape asks the kernel
    cache for nothing)."""
    _, taped = programs
    tape = _tape(taped)
    names = set(tape.serial)
    n = 0
    for st in taped.plan.steps:
        if st.name in names:
            ser, par = st.ck._serial_mod.__file__, st.ck.art.source
            ser = open(ser, encoding="utf-8").read()
            assert "parallel=False" in ser and "parallel=True" in par
            assert ser.replace("parallel=False", "parallel=True") == par
            n += 1
    assert n == len(names) > 0


def test_decode_tape_reads_its_weights_as_arrays_found_once(programs, monkeypatch):
    """The lean ops (cpu_tape._lean_ops): the weights reach their kernels as numpy views found when
    the tape was made, every kernel whose arguments are all such arrays launches with one argument
    tuple, the kept views are put before the first op; the bits are those with cpu_tape.ENABLED off. A weight
    given new storage is seen: that call replays the recorded ops, as the ordinary loop reads it."""
    plain, taped = programs
    tape = _tape(taped)
    assert tape.lean is not None and tape.consts
    assert [op[0] for op in tape.lean].count(2) == 0
    assert len(tape.preset) == [op[0] for op in tape.ops].count(2) > 0
    kinds = [op[0] for op in tape.lean]
    assert kinds.count(8) + kinds.count(9) > kinds.count(1)
    consts = {id(c[1]) for c in tape.consts}
    read = []
    real = torch.Tensor.numpy

    def numpy(self, *a, **k):
        read.append(id(self))
        return real(self, *a, **k)

    calls = _calls(3)
    monkeypatch.setattr(torch.Tensor, "numpy", numpy)
    got = [_bits(taped(list(a))) for a in calls]
    monkeypatch.setattr(torch.Tensor, "numpy", real)
    assert read and not consts & set(read)        # no weight read through Tensor.numpy()
    for args, y in zip(calls, got):
        for a, b in zip(_bits(plain(list(args))), y):
            assert torch.equal(a, b)
    # a weight given new storage (other values): the replay reads the new one, as the loop does
    s, w = tape.consts[0][0], tape.consts[0][1]
    old = w.data
    try:
        w.data = old * 1.5 + 0.25
        assert not cpu_tape.consts_hold(tape, taped.plan.template)
        new = [_bits(taped(list(a))) for a in calls]
        tapes, taped.plan._tapes = taped.plan._tapes, False
        try:
            want = [_bits(taped(list(a))) for a in calls]
        finally:
            taped.plan._tapes = tapes
    finally:
        w.data = old
    assert cpu_tape.consts_hold(tape, taped.plan.template)
    assert any(not torch.equal(a, b) for x, y in zip(got, new) for a, b in zip(x, y))
    for x, y in zip(want, new):
        for a, b in zip(x, y):
            assert torch.equal(a, b)


def test_decode_tape_copies_the_cache_stack_end_to_end(programs):
    """The step's stacked K and V caches (a cat along dim 0 of the layers' kept cache buffers) are
    one op (11, ...) each, numpy.concatenate into the result (cpu_tape._flat_cat_op), with the
    bits with cpu_tape.ENABLED off and a new result tensor on every call."""
    plain, taped = programs
    tape = _tape(taped)
    cats = [op for op in tape.ops if op[0] == 11]
    assert len(cats) == 2 and all(len(op[2]) == C.layers for op in cats)
    calls = _calls(3)
    outs = [taped(list(a)) for a in calls]
    for args, got in zip(calls, outs):
        for a, b in zip(_bits(plain(list(args))), _bits(got)):
            assert torch.equal(a, b)
    slots = [taped.plan.out_slots.index(op[7]) for op in cats]
    for j in slots:
        assert outs[0][j].data_ptr() != outs[1][j].data_ptr()


def test_flat_cat_op_refuses_equal_inputs_and_an_inner_dim():
    """_flat_cat_op proves the argument order on the bits: inputs equal to each other leave the
    order open (no op), and a cat whose leading dims are not 1 is not end to end (no op)."""
    import numpy as np

    class _N:
        op = "cat"

        def __init__(self, dim, n):
            self.attrs = {"dim": dim}
            self.inputs = [None] * n

    class _St:
        true_slot = None
        out = 9

        def __init__(self, dim, n):
            self.nodes = [_N(dim, n)]

    a = np.arange(8, dtype=np.float32).reshape(1, 2, 4)
    b = a + 100
    out = np.concatenate([a, b], axis=0)
    ospec = (None, out.shape, out.dtype, True)
    assert cpu_tape._flat_cat_op(_St(0, 2), [a, b], [a, b], out, ospec)[0] == 11
    assert cpu_tape._flat_cat_op(_St(0, 2), [a, a.copy()], [a, a.copy()], np.concatenate([a, a]), ospec) is None
    c = a.reshape(2, 1, 4)
    inner = np.concatenate([c, c + 100], axis=1)          # shape (2, 2, 4): rows interleave
    assert cpu_tape._flat_cat_op(_St(1, 2), [c, c + 100], [c, c + 100], inner, ospec) is None
    assert cpu_tape._flat_cat_op(_St(0, 2), [b, a], [b, a], out, ospec) is None   # wrong order


def test_decode_tape_writes_each_cache_once_into_the_stack(programs):
    """Fails before 2026-12-16 (cpu_tape._merge_cat_copies): each layer's cache was copied into a
    kept buffer by its index_copy and copied again by the stack. The lean ops now make each stack's
    result first (op 12) and the copies write their segments of it; the attention kernels read the
    same bytes there. The bits are TRUESTAR_CPU_TAPE=0's, every call returns a new stack, and a
    result an earlier call returned is never written again."""
    plain, taped = programs
    tape = _tape(taped)
    kinds = [op[0] for op in tape.lean]
    assert kinds.count(12) == 2 and kinds.count(13) == 2 and kinds.count(11) == 0
    calls = _calls(4)
    outs = [taped(list(a)) for a in calls]
    held = [_bits(o) for o in outs]
    for args, got in zip(calls, outs):
        for a, b in zip(_bits(plain(list(args))), _bits(got)):
            assert torch.equal(a, b)
    for x, y in zip(held, [_bits(o) for o in outs]):
        for a, b in zip(x, y):
            assert torch.equal(a, b)
    cats = [op for op in tape.ops if op[0] == 11]
    slots = [taped.plan.out_slots.index(op[7]) for op in cats]
    for j in slots:
        assert outs[0][j].data_ptr() != outs[1][j].data_ptr()
    merged = [op[1] for op in tape.lean if op[0] == 12]
    assert not any(h.merged for h in merged)          # the results are held: the recorded copies ran
    # results dropped after each call: the copies write the tape's own stack (merged mode), the same bits
    del outs
    for args, want in zip(calls, held):
        got = _bits(taped(list(args)))
        assert all(h.merged for h in merged)
        for a, b in zip(want, got):
            assert torch.equal(a, b)
    # a caller holding a view of a returned stack (no reference to the tensor itself) keeps its values
    first = taped(list(calls[0]))
    view = first[slots[0]][0]
    keep = view.clone()
    del first
    taped(list(calls[1]))
    assert not merged[0].merged and torch.equal(view, keep)
    # the ordinary ops (the constants do not hold) still use the kept buffers: the same bits
    monkey = cpu_tape.MERGE_CAT_COPIES
    try:
        cpu_tape.MERGE_CAT_COPIES = False
        fresh = compile_program(_prog(), "cpu", "float32")
        for args in calls:
            fresh(list(args))
        assert [op[0] for op in _tape(fresh).lean].count(12) == 0
        for args, got in zip(calls, held):
            for a, b in zip(_bits(fresh(list(args))), got):
                assert torch.equal(a, b)
    finally:
        cpu_tape.MERGE_CAT_COPIES = monkey


def test_consts_hold_reads_no_strides_while_the_versions_stand(programs, monkeypatch):
    """Fails before 2026-12-16: every replay read the shape, the strides and the address of every
    weight (18 to 24 us of the S7 decode step). Now a weight whose version counter and address stand
    costs neither; an in place change of its shape or strides (which bumps the version) and an in
    place write of its values are both still seen."""
    plain, taped = programs
    tape = _tape(taped)
    env = taped.plan.template
    assert cpu_tape.consts_hold(tape, env)
    n = []
    real = torch.Tensor.stride

    def stride(self, *a):
        n.append(1)
        return real(self, *a)
    monkeypatch.setattr(torch.Tensor, "stride", stride)
    assert cpu_tape.consts_hold(tape, env)
    assert not n, f"{len(n)} stride reads"
    monkeypatch.setattr(torch.Tensor, "stride", real)
    w = tape.consts[0][1]
    with torch.no_grad():
        w.unsqueeze_(0)
        assert not cpu_tape.consts_hold(tape, env)        # another shape: the recorded ops run
        w.squeeze_(0)
        assert cpu_tape.consts_hold(tape, env)            # back as it was (a new version, checked)
        old = w.clone()
        w.mul_(1.0)                                       # the values written in place: still held
        assert cpu_tape.consts_hold(tape, env)
        w.copy_(old)
    args = _calls(1)[0]
    for a, b in zip(_bits(plain(list(args))), _bits(taped(list(args)))):
        assert torch.equal(a, b)


def test_small_tape_gathers_launch_the_serial_twin(programs):
    """Fails before 2026-12-16: the embedding read of one row launched the parallel gather kernel
    (about 20 us of waking threads). A small gather now launches ts_gather_cpu_serial, the same body
    compiled without parallel=True: the same bits (the tests above compare every call)."""
    from truestar.compiler import gather_native as GN
    _, taped = programs
    tape = _tape(taped)
    ops = [op for op in tape.lean if op[0] == 4]
    assert ops
    ser = GN._numba_gather_serial()
    entries = {ov.entry_point for ov in ser.overloads.values()}
    assert all(op[3] in entries or op[3] is ser for op in ops)


def test_flat_view_of_a_contiguous_tensor_is_the_strided_one():
    import numpy as np
    from truestar.compiler import gather_native as GN
    base = torch.arange(40, dtype=torch.int64)
    for t in (base, base[3:23].view(4, 5), base[5:6], base.view(8, 5)[:, 1:3]):
        span = 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))
        want = torch.as_strided(t, (span,), (1,), t.storage_offset()).numpy()
        got = GN._flat(t)
        assert got.shape == want.shape and got.ctypes.data == want.ctypes.data and np.array_equal(got, want)
