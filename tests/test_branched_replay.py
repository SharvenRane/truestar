"""Branched replay (compiler/branched.py): the dependency rules on CPU, and on CUDA a training step
replayed from a branched graph equals the chain replay bit for bit."""

import os

import pytest
import torch

from truestar.compiler import branched as B


def W(a, b):
    return (a, b, True)


def R(a, b):
    return (a, b, False)


def test_read_after_write_waits():
    assert B.unit_deps([[W(0, 10)], [R(5, 6)]]) == [[], [0]]


def test_write_after_read_waits():
    assert B.unit_deps([[R(0, 10)], [W(9, 12)]]) == [[], [0]]


def test_write_after_write_waits():
    assert B.unit_deps([[W(0, 10)], [W(0, 10)]]) == [[], [0]]


def test_two_readers_of_one_buffer_run_side_by_side():
    # the data gradient and the weight gradient both read the incoming gradient
    got = B.unit_deps([[W(0, 10)], [R(0, 10), W(20, 30)], [R(0, 10), W(40, 50)]])
    assert got == [[], [0], [0]]


def test_disjoint_bytes_get_no_edge():
    assert B.unit_deps([[W(0, 10)], [W(10, 20)], [R(20, 30)]]) == [[], [], []]


def test_ranges_touching_at_an_end_do_not_overlap_but_one_byte_does():
    assert B.unit_deps([[W(0, 10)], [R(10, 11)]]) == [[], []]
    assert B.unit_deps([[W(0, 10)], [R(9, 11)]]) == [[], [0]]


def test_barrier_orders_everything_before_and_after():
    got = B.unit_deps([[W(0, 1)], [W(2, 3)], None, [W(4, 5)], [W(6, 7)]])
    assert got == [[], [], [0, 1], [2], [2]]


def test_unit_after_barrier_still_waits_for_conflicts_after_it():
    got = B.unit_deps([None, [W(0, 4)], [R(0, 4)]])
    assert got == [[], [0], [1]]


def test_edges_implied_by_a_path_are_left_out():
    # 0 writes A, 1 reads A writes B, 2 reads A and B: 2 waits for 1 only (1 already waits for 0)
    got = B.unit_deps([[W(0, 10)], [R(0, 10), W(10, 20)], [R(0, 20)]])
    assert got == [[], [0], [1]]


def test_writer_waits_for_every_reader_since_the_last_write():
    got = B.unit_deps([[W(0, 10)], [R(0, 10), W(100, 101)], [R(0, 10), W(200, 201)], [W(0, 10)]])
    assert got == [[], [0], [0], [1, 2]]


def test_switch_reads_on_by_default(monkeypatch):
    monkeypatch.delenv("TRUESTAR_BRANCHED_REPLAY", raising=False)
    assert B.enabled()
    monkeypatch.setenv("TRUESTAR_BRANCHED_REPLAY", "0")
    assert not B.enabled()
    monkeypatch.setenv("TRUESTAR_BRANCHED_REPLAY", "1")
    assert B.enabled()


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _mlp_step(graph, branched):
    import torch.nn as nn
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 16))
    prog = ir.import_module(m, (torch.randn(32, 64),))
    step = T.build_train_step(prog, T.CrossEntropy(), T.AdamW(1e-3, weight_decay=0.01), params=m,
                              amp=T.AutocastPolicy.cuda(torch.bfloat16))
    return CompiledTrainStep(step, "cuda", graph=graph, branched=branched)


@cuda
def test_branched_replay_equals_the_chain_bit_for_bit_cuda():
    g = torch.Generator().manual_seed(1)
    batches = [(torch.randn(32, 64, generator=g).cuda(), torch.randint(0, 16, (32,), generator=g).cuda())
               for _ in range(4)]
    runs = []
    for br in (False, True):
        cs = _mlp_step(True, br)
        losses = [cs(*batches[k % 4], lr=1e-3)[0].item() for k in range(12)]
        runs.append((losses, {n: t.clone() for n, t in cs.carried_state().items()}, cs.branch_summary))
    (la, sa, _), (lb, sb, summ) = runs
    assert summ is not None and summ["edges_after"] > 0
    # the branched graph has parallel branches: its longest path is shorter than the chain
    assert summ["critical_nodes"] < summ["nodes"]
    assert la == lb
    for n in sa:
        assert torch.equal(sa[n].reshape(-1).view(torch.uint8), sb[n].reshape(-1).view(torch.uint8)), n
    print("branched summary", summ)


@cuda
def test_a_missing_order_is_caught_by_the_capture_check_cuda(monkeypatch):
    """Fail before / pass after guard: with every write recorded as a read (so a writer and its
    readers are free to run side by side) the replays at capture must differ from the plain call
    and raise TS780 instead of replaying wrong values."""
    from truestar.train.compiled import GraphCaptureError
    orig = B._accesses

    def all_reads(s, nodes):
        acc = orig(s, nodes)
        return None if acc is None else [(a, b, False) for a, b, _ in acc]
    monkeypatch.setattr(B, "_accesses", all_reads)
    cs = _mlp_step(True, True)
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(32, 64, generator=g).cuda(), torch.randint(0, 16, (32,), generator=g).cuda()
    with pytest.raises(GraphCaptureError, match="first replay"):
        for _ in range(4):
            cs(x, y, lr=1e-3)


@cuda
def test_a_default_branched_recording_that_fails_its_check_falls_back_to_the_chain_cuda(monkeypatch):
    """Fails before: with branched replay on by default (no branched=, the variable unset) a failed
    branched recording raised TS780 and the step could not run from a graph. After: the planted
    missing order is caught by the capture check as before, the state is restored, the step is
    recorded again as the chain with a BranchedReplayFallback warning, and 12 steps give the bits of
    a chain step (branched=False) exactly."""
    from truestar.train.compiled import BranchedReplayFallback
    g = torch.Generator().manual_seed(1)
    batches = [(torch.randn(32, 64, generator=g).cuda(), torch.randint(0, 16, (32,), generator=g).cuda())
               for _ in range(4)]
    ref = _mlp_step(True, False)
    la = [ref(*batches[k % 4], lr=1e-3)[0].item() for k in range(12)]
    orig = B._accesses

    def all_reads(s, nodes):
        acc = orig(s, nodes)
        return None if acc is None else [(a, b, False) for a, b, _ in acc]
    monkeypatch.setattr(B, "_accesses", all_reads)
    monkeypatch.delenv("TRUESTAR_BRANCHED_REPLAY", raising=False)
    cs = _mlp_step(True, None)
    with pytest.warns(BranchedReplayFallback, match="TS780"):
        lb = [cs(*batches[k % 4], lr=1e-3)[0].item() for k in range(12)]
    assert cs.branch_summary and "fallback" in cs.branch_summary
    assert la == lb
    sa, sb = ref.carried_state(), cs.carried_state()
    for n in sa:
        assert torch.equal(sa[n].reshape(-1).view(torch.uint8), sb[n].reshape(-1).view(torch.uint8)), n


@cuda
@pytest.mark.skipif(os.environ.get("TRUESTAR_BRANCHED_PROBE") != "1", reason="timing probe, opt in")
def test_branched_probe_timing_cuda():
    """Opt in timing probe (TRUESTAR_BRANCHED_PROBE=1): chain against branched replay of the bench's
    llama and encoder layer AMP steps, interleaved, medians printed. Not a gate number."""
    import statistics
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import bench_train_amp as BA
    for name in os.environ.get("TRUESTAR_BRANCHED_PROBE_MODELS", "llama,tel").split(","):
        torch.manual_seed(0)
        model, ex, data, tloss, _ = BA.make_case(name, None)
        g = torch.Generator().manual_seed(1)
        x, y = (t.cuda() for t in data(g))
        sides = {}
        for br in (False, True):
            ts = BA.TruestarStep(model, ex, tloss, torch.bfloat16, graph=True, opt="adamw")
            ts.cs.branched = br
            for _ in range(5):
                ts(x, y)
            sides[br] = ts
            print(name, "branched" if br else "chain", ts.cs.branch_summary)
        t = {br: [] for br in sides}
        for _ in range(6):
            for br, f in sides.items():
                for _ in range(10):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    f(x, y)
                    b.record()
                    b.synchronize()
                    t[br].append(a.elapsed_time(b))
        mc, mb = statistics.median(t[False]), statistics.median(t[True])
        print(f"PROBE {name} chain {mc:.4f} ms branched {mb:.4f} ms speedup {mc / mb:.4f}")
        del sides
        torch.cuda.empty_cache()


def _flag_in_graph(monkeypatch):
    """The captured graph's target check reports a bad target (as a kernel racing a reused
    temporary would), while every plain call stays clean."""
    from truestar.compiler import runtime as RT
    orig = RT._ce_targets

    def noisy(rt, op, target, classes, ignore_index, flag):
        orig(rt, op, target, classes, ignore_index, flag)
        if torch.cuda.is_current_stream_capturing():
            flag.fill_(True)
    monkeypatch.setattr(RT, "_ce_targets", noisy)


@cuda
def test_a_wrong_replay_is_reported_as_wrong_not_as_a_bad_index_cuda(monkeypatch):
    """A replay that differs from the plain call raises TS780 even when its check flags are set: the
    plain call already checked the same targets, so the flags of a wrong replay are noise (the m214
    false TS504 '0 of 32 bad' of the missing order test on a loaded GPU). Fails before: the flags
    were read before the bit comparison."""
    from truestar.train import compiled as C
    from truestar.train.compiled import GraphCaptureError
    _flag_in_graph(monkeypatch)
    monkeypatch.setattr(C, "_same_bits", lambda a, b: False)       # the replay differs
    cs = _mlp_step(True, True)
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(32, 64, generator=g).cuda(), torch.randint(0, 16, (32,), generator=g).cuda()
    with pytest.raises(GraphCaptureError, match="first replay"):
        for _ in range(4):
            cs(x, y, lr=1e-3)


@cuda
def test_a_matching_replay_with_a_set_flag_still_raises_cuda(monkeypatch):
    """The other half: a replay that matches the plain call bit for bit and sets a target flag raises
    TS504 (the check is not dropped by the ordering above)."""
    from truestar.compiler.checks import SentinelError
    _flag_in_graph(monkeypatch)
    cs = _mlp_step(True, True)
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(32, 64, generator=g).cuda(), torch.randint(0, 16, (32,), generator=g).cuda()
    with pytest.raises(SentinelError, match="out of range"):
        for _ in range(4):
            cs(x, y, lr=1e-3)


@cuda
def test_declared_parts_of_a_library_step_run_beside_each_other_same_bits_cuda(monkeypatch):
    """Fails before: the linear cross entropy step was one unit of the branched graph, so its weight
    gradient product waited for its data gradient product. After: both products declare what they
    read and write (B.declare, compiler/fused_ce.py), each is a unit of its own, the weight gradient
    no longer waits for the data gradient, and twelve steps give the bits of the one unit step
    (TRUESTAR_LCE_PARTS=0)."""
    g = torch.Generator().manual_seed(1)
    batches = [(torch.randn(32, 64, generator=g).cuda(), torch.randint(0, 16, (32,), generator=g).cuda())
               for _ in range(4)]
    # the mean loss's own part (fused_ce._declare_loss, declared only when the products declare
    # none) would add units to the parts off run; this test compares the products' parts with a step
    # that declares nothing, so it is off in both runs (tests/test_lce_loss_part.py tests it)
    from truestar.compiler import fused_ce as FC
    monkeypatch.setattr(FC, "_declare_loss", lambda reads, writes: FC._Nothing())
    runs = {}
    for parts in ("0", "1"):
        monkeypatch.setenv("TRUESTAR_LCE_PARTS", parts)
        cs = _mlp_step(True, True)
        assert any(getattr(s.node, "op", None) == "linear_cross_entropy" for s in cs.cp.plan.steps
                   if getattr(s, "node", None) is not None)
        losses = [cs(*batches[k % 4], lr=1e-3)[0].item() for k in range(12)]
        runs[parts] = (losses, {n: t.clone() for n, t in cs.carried_state().items()}, cs.branch_summary)
    (la, sa, s0), (lb, sb, s1) = runs["0"], runs["1"]
    assert "fallback" not in s0 and "fallback" not in s1
    assert s1["nodes"] == s0["nodes"] and s1["units"] >= s0["units"] + 2
    assert la == lb
    for n in sa:
        assert torch.equal(sa[n].reshape(-1).view(torch.uint8), sb[n].reshape(-1).view(torch.uint8)), n


def test_a_declared_part_that_touches_an_undeclared_value_is_not_taken(monkeypatch):
    """A part whose kernel passes an address of a step value outside its declared ranges leaves the
    step one unit (CPU: the node reads are stubbed)."""
    s = B.StepRecord("step", 0)
    s.last = 3
    s.values = [(1 << 20, (1 << 20) + 64), (2 << 20, (2 << 20) + 64)]
    s.parts = [(1, 2, [(1 << 20, (1 << 20) + 64, False)])]
    words = {0: [], 1: [(1 << 20) + 8], 2: []}
    monkeypatch.setattr(B, "node_type", lambda n: B._KERNEL_NODE)
    monkeypatch.setattr(B, "kernel_words", lambda n: words[n])
    monkeypatch.setattr(B, "classify", lambda w: None)
    got = B._step_units(s, [0, 1, 2])
    assert [idx for idx, _ in got] == [[0], [1], [2]]
    words[1] = [(1 << 20) + 8, (2 << 20) + 8]          # the second value is not declared
    got = B._step_units(s, [0, 1, 2])
    assert [idx for idx, _ in got] == [[0, 1, 2]]


@pytest.mark.parametrize("version,env,want", [
    ("2.11.0+cu128", None, True), ("2.14.1", None, True), ("2.15.0+cu132", None, False), ("2.16.0", "auto", False),
    ("2.15.0", "1", True), ("2.11.0", "0", False)])
def test_lce_parts_default_follows_the_torch_release(monkeypatch, version, env, want):
    """Fails before: the parts were on under every torch. After: unset or auto, on below torch 2.15
    (1.8% faster S1 mlp adamw under 2.11) and off from 2.15 (about 1% slower there); 1 and 0 still
    decide either way."""
    from truestar.compiler import fused_ce
    monkeypatch.setattr(torch, "__version__", version)
    if env is None:
        monkeypatch.delenv("TRUESTAR_LCE_PARTS", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_LCE_PARTS", env)
    assert fused_ce.lce_parts_on() is want
    assert isinstance(fused_ce._declare(True, (), ()), fused_ce._Nothing) is (not want)
