"""The float64 derivation of a step too large for the host's memory, one output group at a time
(2026-11-30, tolerance._output_groups): every output gets the report one derivation of all outputs
gives it, the live peak drops, and the host memory the guards see includes a cgroup memory limit
(a job under a hard cap was killed by the kernel instead of refused with TS1650)."""

import os
import sys

import pytest
import torch
import torch.nn as nn

from truestar import ir, tolerance as TL, train as T
from truestar.ir import reference as iref

FIELDS = ("index", "shape", "ok", "max_err", "worst_index", "worst_value", "worst_reference", "worst_ratio",
          "max_ulps", "rms_ratio", "bad", "total", "unresolved", "nonfinite_mismatch", "shape_mismatch")


def _step(width=64, batch=8):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 10)).eval()
    x = torch.randn(batch, width)
    y = torch.randint(0, 10, (batch,))
    prog = ir.import_module(m, (x,), name="vg")
    st = T.build_train_step(prog, T.CrossEntropy(), T.AdamW(1e-3), params=m)
    ins = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        ins.append(x if i == 0 else y if i == 1 else torch.tensor(1e-3) if n == "lr" else st.initial[n].float())
    fl = [k for k, v in enumerate(st.program.outputs) if v.type.dtype.is_floating_point]

    def fn(*xs):
        r = iref.run(st.program, *xs)
        return tuple(r[k] for k in fl)

    def subset(keep):
        import dataclasses
        part = dataclasses.replace(st.program, outputs=[st.program.outputs[fl[j]] for j in keep])
        return lambda *xs: tuple(iref.run(part, *xs))
    fn.subset = subset
    return fn, tuple(ins)


def _plain(fn):
    return lambda *xs: fn(*xs)          # the same function without ``subset``


@pytest.mark.parametrize("with_subset", [True, False])
def test_each_output_group_gets_the_report_of_the_whole_derivation(with_subset, monkeypatch):
    """Fails before: TRUESTAR_VERIFY_GROUP_MB is not read, so no group note. After: one output per
    group, and every field of every output report bitwise the same as one derivation of all
    outputs, for the step's own outputs and for a wrong moment (3e-5 relative) that fails."""
    fn, ins = _step()
    f = fn if with_subset else _plain(fn)
    got = tuple(o.float() for o in fn(*ins))
    bad = list(got)
    bad[3] = bad[3] * (1 + 3e-5)
    for out in (got, tuple(bad)):
        monkeypatch.delenv(TL.GROUP_ENV, raising=False)
        whole = TL.close_report(f, ins, out, explain=False)
        monkeypatch.setenv(TL.GROUP_ENV, "0.000001")
        parts = TL.close_report(f, ins, out, explain=False)
        assert any("output groups" in n for n in parts.notes), parts.notes
        assert parts.ok == whole.ok and len(parts.outputs) == len(whole.outputs)
        for a, b in zip(whole.outputs, parts.outputs):
            for k in FIELDS:
                assert getattr(a, k) == getattr(b, k), (k, a.index)
    assert not whole.ok and whole.outputs[3].bad > 0


def _live_peak(f):
    from torch.profiler import ProfilerActivity, profile
    # CUDA activity too where there is a GPU, and only the host allocator's events counted: a
    # process whose first profiler session traced the CPU alone saw no CUDA kernel in any later
    # session (torch 2.14.1, Triton 3.8.0: tests/test_decode_step_launches.py and the launch counts
    # of tests/test_source_order.py read 0 after this helper ran in the same process)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=acts, profile_memory=True) as prof:
        out = f()
    events = sorted((e for e in prof.profiler.kineto_results.events()
                     if e.name() == "[memory]" and e.device_type() == torch.autograd.DeviceType.CPU),
                    key=lambda e: e.start_ns())
    cur = peak = 0
    for e in events:
        cur += e.nbytes()
        peak = max(peak, cur)
    return out, peak


def test_grouped_derivation_holds_fewer_float64_copies(monkeypatch):
    """A step whose outputs dominate memory, with the error model memo off (its budget,
    TRUESTAR_VERIFY_MEMO_MB, is a fixed cost either way): one derivation holds the reference, the
    rounded run, the sum of squares and a run in flight of every output; one output per group with
    ``subset`` holds those of the largest group; the run in flight (float64 inputs, the rounded run's
    inputs, gradients) stays. Measured 7.88 -> 6.21 copies of the outputs (OVH)."""
    monkeypatch.setenv("TRUESTAR_VERIFY_PREFETCH_MB", "0")
    monkeypatch.setenv("TRUESTAR_VERIFY_MEMO_MB", "0")
    fn, ins = _step(width=1024)
    got = tuple(o.float() for o in fn(*ins))
    out_bytes = sum(8 * o.numel() for o in got)
    TL.close_report(fn, ins, got, explain=False)            # warm up (allocator, imports)
    rep, whole = _live_peak(lambda: TL.close_report(fn, ins, got, explain=False))
    monkeypatch.setenv(TL.GROUP_ENV, "0.000001")
    rep2, parts = _live_peak(lambda: TL.close_report(fn, ins, got, explain=False))
    assert rep.ok and rep2.ok
    print("live peak in float64 output copies: whole", whole / out_bytes, "groups", parts / out_bytes)
    assert parts < 0.85 * whole, (parts / out_bytes, whole / out_bytes)   # OVH: 7.88 -> 6.21


def _fake_cgroup(tmp_path, cap, current):
    (tmp_path / "self").write_text("0::/jobs/one\n")
    leaf = tmp_path / "root" / "jobs" / "one"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text(f"{cap}\n")
    (leaf / "memory.current").write_text(f"{current}\n")
    (tmp_path / "root" / "jobs" / "memory.max").write_text("max\n")
    return str(tmp_path / "root"), str(tmp_path / "self")


def test_a_cgroup_memory_limit_is_what_the_guards_see(tmp_path, monkeypatch):
    """Fails before: the guards read only the host's available memory (16 GB on the server while
    the job's cap left 0.5 GB), so a derivation that passes the cap is killed by the kernel. After:
    the cap less the cgroup's current use is the memory available, and the derivation refuses with
    TS1650 before it starts."""
    root, me = _fake_cgroup(tmp_path, 1 << 30, 1 << 29)
    monkeypatch.setattr(TL, "CGROUP_ROOT", root)
    monkeypatch.setattr(TL, "CGROUP_SELF", me)
    assert TL._cgroup_left() == 1 << 29
    assert TL._host_available() <= 1 << 29
    fn, ins = _step(width=64)
    got = tuple(o.float() for o in fn(*ins))
    with pytest.raises(TL.VerifyMemoryError, match=r"\[TS1650\]") as e:
        TL.derive(fn, ins, like=got, cache=False)          # the 1 GB reserve is above what the cap leaves
    assert 0 < e.value.available <= 1 << 29
    monkeypatch.setattr(TL, "CGROUP_SELF", os.path.join(str(tmp_path), "missing"))
    assert TL._cgroup_left() is None


def _fake_cgroup_v1(tmp_path, limit, usage, parent_limit=None):
    (tmp_path / "self").write_text("12:pids:/jobs/one\n5:memory:/jobs/one\n0::/\n")
    leaf = tmp_path / "root" / "memory" / "jobs" / "one"
    leaf.mkdir(parents=True)
    (leaf / "memory.limit_in_bytes").write_text(f"{limit}\n")
    (leaf / "memory.usage_in_bytes").write_text(f"{usage}\n")
    par = tmp_path / "root" / "memory" / "jobs"
    (par / "memory.limit_in_bytes").write_text(f"{parent_limit or 9223372036854771712}\n")
    (par / "memory.usage_in_bytes").write_text(f"{usage}\n")
    return str(tmp_path / "root"), str(tmp_path / "self")


def test_a_cgroup_v1_memory_limit_is_what_the_guards_see(tmp_path, monkeypatch):
    """Fails before: only the cgroup v2 files were read, so a job capped through the v1 memory
    controller (memory.limit_in_bytes) planned for the whole host. After: limit less usage, the
    smallest over the cgroup and its parents; v1's 'no limit' value is no cap."""
    root, me = _fake_cgroup_v1(tmp_path, 1 << 30, 1 << 28)
    monkeypatch.setattr(TL, "CGROUP_ROOT", root)
    monkeypatch.setattr(TL, "CGROUP_SELF", me)
    assert TL._cgroup_left() == (1 << 30) - (1 << 28)
    assert TL._host_available() <= (1 << 30) - (1 << 28)
    lim = tmp_path / "root" / "memory" / "jobs" / "one" / "memory.limit_in_bytes"
    lim.write_text("9223372036854771712\n")                  # unlimited leaf, unlimited parent
    assert TL._cgroup_left() is None
    (tmp_path / "root" / "memory" / "jobs" / "memory.limit_in_bytes").write_text(f"{1 << 29}\n")
    assert TL._cgroup_left() == (1 << 29) - (1 << 28)        # the parent's cap counts


def test_cgroup_v2_limit_wins_over_v1_lines(tmp_path, monkeypatch):
    """A hybrid host lists both; a v2 memory.max that is set is read, v1 only when v2 has none."""
    root, me = _fake_cgroup_v1(tmp_path, 1 << 30, 1 << 28)
    (tmp_path / "self").write_text("5:memory:/jobs/one\n0::/jobs/one\n")
    leaf2 = tmp_path / "root" / "jobs" / "one"
    leaf2.mkdir(parents=True)
    (leaf2 / "memory.max").write_text(f"{1 << 31}\n")
    (leaf2 / "memory.current").write_text(f"{1 << 30}\n")
    monkeypatch.setattr(TL, "CGROUP_ROOT", root)
    monkeypatch.setattr(TL, "CGROUP_SELF", me)
    assert TL._cgroup_left() == 1 << 30
    (leaf2 / "memory.max").write_text("max\n")
    assert TL._cgroup_left() == (1 << 30) - (1 << 28)


def test_inactive_page_cache_under_a_cgroup_cap_is_room(tmp_path, monkeypatch):
    """memory.current (v2) and usage_in_bytes (v1) count the group's page cache; the kernel drops
    its inactive file pages before an out of memory kill. Fails before: a job that had only read
    files was told 0.25 GB was left under its 1 GB cap (pytest workers in one 8 GB scope were
    refused with TS1650, found by). After: inactive_file (v2) and
    total_inactive_file (v1) count as room, never more than they are."""
    root, me = _fake_cgroup(tmp_path, 1 << 30, (1 << 30) - (1 << 28))
    leaf = tmp_path / "root" / "jobs" / "one"
    (leaf / "memory.stat").write_text(f"anon 1000\nfile {1 << 29}\nactive_file 4096\n"
                                      f"inactive_file {1 << 29}\n")
    monkeypatch.setattr(TL, "CGROUP_ROOT", root)
    monkeypatch.setattr(TL, "CGROUP_SELF", me)
    assert TL._cgroup_left() == (1 << 28) + (1 << 29)
    (leaf / "memory.stat").write_text("inactive_file not_a_number\n")
    assert TL._cgroup_left() == 1 << 28                      # unreadable: no room assumed
    v1 = tmp_path / "v1"
    v1.mkdir()
    root1, me1 = _fake_cgroup_v1(v1, 1 << 30, (1 << 30) - (1 << 27))
    leaf1 = v1 / "root" / "memory" / "jobs" / "one"
    (leaf1 / "memory.stat").write_text(f"inactive_file {1 << 20}\ntotal_inactive_file {1 << 28}\n")
    monkeypatch.setattr(TL, "CGROUP_ROOT", root1)
    monkeypatch.setattr(TL, "CGROUP_SELF", me1)
    assert TL._cgroup_left() == (1 << 27) + (1 << 28)        # v1: the subtree's total


def test_host_room_reads_the_cgroup_cap(tmp_path, monkeypatch):
    """Fails before: compiler/runtime.host_room asked psutil for the host's available memory only,
    so under tsrun --mem 8G (cgroup v2 MemoryMax) a float64 check moved to the host was planned
    against the whole box's free RAM. After: the cap less the cgroup's use bounds it."""
    from truestar.compiler import runtime as R
    root, me = _fake_cgroup(tmp_path, 1 << 30, 1 << 29)      # 512 MiB left under the cap
    monkeypatch.setattr(TL, "CGROUP_ROOT", root)
    monkeypatch.setattr(TL, "CGROUP_SELF", me)
    assert R.host_room(1 << 27)                               # 128 MiB: within half of what is left
    assert not R.host_room(1 << 29)                           # 512 MiB: not, whatever the host has free
    monkeypatch.setattr(TL, "CGROUP_SELF", os.path.join(str(tmp_path), "missing"))
    sys_avail = TL._system_available()
    if sys_avail is not None and sys_avail > (1 << 31):
        assert R.host_room(1 << 29)                           # no cap: the host's own free memory


def test_groups_follow_the_host_memory_left(monkeypatch):
    """Without the switch: one derivation when four copies of all outputs fit, groups of consecutive
    outputs when they do not, None when not even one output fits (derive refuses with TS1650)."""
    fn, ins = _step(width=64)
    got = [o.float() for o in fn(*ins)]
    sizes = [8 * o.numel() for o in got]
    monkeypatch.setattr(TL, "block_budget_bytes", lambda: 0)
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", "0")
    fixed = TL._nbytes64((ins, {}))
    monkeypatch.setattr(TL, "_host_available", lambda: fixed + 4 * sum(sizes))
    assert TL._output_groups(fn, ins, {}, got) is None
    monkeypatch.setattr(TL, "_host_available", lambda: fixed + 4 * max(sizes))
    groups = TL._output_groups(fn, ins, {}, got)
    assert groups is not None and sorted(k for g in groups for k in g) == list(range(len(got)))
    assert all(sum(sizes[k] for k in g) <= max(sizes) for g in groups)
    monkeypatch.setattr(TL, "_host_available", lambda: fixed + 4 * max(sizes) - 8)
    assert TL._output_groups(fn, ins, {}, got) is None


def test_the_float64_reference_refuses_under_a_cgroup_limit(tmp_path, monkeypatch):
    """Fails before: kernel.verify.commit_guard asked only Windows, so on Linux the end to end float64
    reference ran into the cgroup cap and the kernel killed the process (the 94M Llama first call
    under tsrun --mem 8G). After: an allocation the cap cannot hold raises TS1650."""
    from truestar.kernel import verify as KV
    root, me = _fake_cgroup(tmp_path, 1 << 30, (1 << 30) - (64 << 20))      # 64 MB left under the cap
    monkeypatch.setattr(TL, "CGROUP_ROOT", root)
    monkeypatch.setattr(TL, "CGROUP_SELF", me)
    monkeypatch.setattr(sys, "platform", "linux")
    assert KV.commit_available() == 64 << 20
    with pytest.raises(TL.VerifyMemoryError, match=r"\[TS1650\]"):
        KV.commit_guard(256 << 20)


def test_lazy_input_derivation_is_bitwise_the_same(monkeypatch):
    """Fails before: lazy_inputs is not read, every run gets a float64 copy of every input (and the
    live peak below does not drop). After: an interpreter fn takes the inputs as they are and widens
    each at its first reader: the reference, rounded run and sigma bitwise the same, fewer bytes."""
    monkeypatch.setenv("TRUESTAR_VERIFY_PREFETCH_MB", "0")
    monkeypatch.setenv("TRUESTAR_VERIFY_MEMO_MB", "0")
    fn, ins = _step(width=1024)
    got = tuple(o.float() for o in fn(*ins))
    plain = _plain(fn)
    lazy = _plain(fn)
    lazy.lazy_inputs = True
    TL.derive(plain, ins, like=got, cache=False)
    a, pa = _live_peak(lambda: TL.derive(plain, ins, like=got, cache=False))
    b, pb = _live_peak(lambda: TL.derive(lazy, ins, like=got, cache=False))
    for x, y in zip(a.reference + list(a.rounded) + a.sigma, b.reference + list(b.rounded) + b.sigma):
        assert torch.equal(x, y)
    out_bytes = sum(8 * o.numel() for o in got)
    print("live peak in output copies: copied inputs", pa / out_bytes, "lazy", pb / out_bytes)
    assert pb < pa - 0.5 * out_bytes, (pa / out_bytes, pb / out_bytes)


def test_compiled_step_end_to_end_in_output_groups_gives_the_same_verdicts(monkeypatch):
    """Fails before: the end to end reference is one run holding every output. After, with groups
    forced: the reference runs once per output group (GroupedReference), the derived reports of the
    strict end to end check are field for field those of the whole run, and the step passes."""
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
    x, y = torch.randn(8, 64), torch.randint(0, 10, (8,))
    st = T.build_train_step(ir.import_module(m, (x,), name="vg2"), T.CrossEntropy(), T.AdamW(1e-3), params=m)
    ins = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        ins.append(x if i == 0 else y if i == 1 else torch.tensor(1e-3) if n == "lr" else st.initial[n].float())
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    seen = []
    orig = R.GroupedReference._load

    def load(self, i):
        seen.append(self.runs)
        return orig(self, i)
    monkeypatch.setattr(R.GroupedReference, "_load", load)
    reports = []
    for forced in (None, "0.000001"):
        if forced:
            monkeypatch.setenv(TL.GROUP_ENV, forced)
        cp = compile_program(st.program, "cpu", "float32", end_to_end="derived")
        cp([t.clone() for t in ins], update=upd)
        reports.append(cp._derived_report)
    assert seen and max(seen) >= 2
    whole, parts = reports
    assert len(whole.outputs) == len(parts.outputs)
    for a, b in zip(whole.outputs, parts.outputs):
        for k in FIELDS:
            assert getattr(a, k) == getattr(b, k), (k, a.index)


def _lazy(fn):
    """fn and its subsets marked lazy_inputs (they widen each input at its first reader, as the
    reference interpreter does), as CompiledProgram marks its derivation fn."""
    f = _plain(fn)
    f.lazy_inputs = True

    def subset(keep):
        g = fn.subset(keep)
        g.lazy_inputs = True
        return g
    f.subset = subset
    return f


def test_lazy_inputs_are_not_counted_by_the_groups_or_the_preflight(monkeypatch):
    """Fails before: _output_groups and _preflight counted a float64 copy of every input although a
    lazy_inputs fn makes none (the 94M Llama step: 2.26 GB of inputs counted, so no groups and the
    whole derivation refused with TS1650). After: with room for four copies of the largest output
    and nothing for the inputs, a lazy fn gets output groups and passes the preflight of a group;
    a fn that copies its inputs still gets neither."""
    fn, ins = _step(width=64)
    lazy = _lazy(fn)
    got = [o.float() for o in fn(*ins)]
    sizes = [8 * o.numel() for o in got]
    big = max(range(len(got)), key=lambda k: sizes[k])
    assert TL._nbytes64((ins, {})) > max(sizes)
    monkeypatch.setattr(TL, "block_budget_bytes", lambda: 0)
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", "0")
    monkeypatch.setattr(TL, "_host_available", lambda: 4 * max(sizes))
    assert TL._output_groups(_plain(fn), ins, {}, got) is None
    groups = TL._output_groups(lazy, ins, {}, got)
    assert groups is not None and sorted(k for g in groups for k in g) == list(range(len(got)))
    reserve = 1 << 20
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", "1")
    monkeypatch.setattr(TL, "_host_available", lambda: reserve + 4 * max(sizes) + 1024)
    with TL._memory_guard():
        TL._preflight(ins, {}, [got[big]], "cpu", lazy.subset([big]))
        with pytest.raises(TL.VerifyMemoryError, match=r"\[TS1650\]"):
            TL._preflight(ins, {}, [got[big]], "cpu", _plain(fn))


def test_lazy_groups_give_the_report_of_the_whole_derivation(monkeypatch):
    """A lazy_inputs fn derived one output group at a time: every field of every output report
    bitwise the same as one derivation of all outputs of the same fn."""
    fn, ins = _step()
    lazy = _lazy(fn)
    got = tuple(o.float() for o in fn(*ins))
    whole = TL.close_report(lazy, ins, got, explain=False)
    monkeypatch.setenv(TL.GROUP_ENV, "0.000001")
    parts = TL.close_report(lazy, ins, got, explain=False)
    assert any("output groups" in n for n in parts.notes), parts.notes
    assert whole.ok and parts.ok and len(parts.outputs) == len(whole.outputs)
    for a, b in zip(whole.outputs, parts.outputs):
        for k in FIELDS:
            assert getattr(a, k) == getattr(b, k), (k, a.index)


def _same_row(a, b):
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, float) and x != x:
            assert y != y, k
        else:
            assert x == y, (k, x, y)


def test_noise_verdict_replays_in_output_groups_with_the_same_verdicts(monkeypatch):
    """Fails before: the noise verdict's decision replay ran the whole program at once (every float64
    and float32 output held together; the 94M Llama step reached the 8 GB cap there and fell back
    with TS1655). After, with groups forced: no interpreter run of the noise verdict keeps all the
    outputs, and every noise bound row (error, bar, float32 error, level, cuts) is the one of the
    whole replay; the step passes.

    The unforced pass is the whole replay only when the host has room for it (_reference_groups
    reads the memory the host has left): the host is pinned roomy here, so the test does not depend
    on what other processes hold (the 0.6 GPU gate, three workers on an 8 vCPU box: about 0.9 GB left,
    the unforced pass split into groups, `assert 16 in [3, 3, 1, ...]`)."""
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    monkeypatch.delenv("TRUESTAR_VERIFY_RESERVE_MB", raising=False)
    monkeypatch.setattr(TL, "_host_available", lambda: 64 << 30)
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
    x, y = torch.randn(8, 64), torch.randint(0, 10, (8,))
    st = T.build_train_step(ir.import_module(m, (x,), name="vg3"), T.CrossEntropy(), T.AdamW(1e-3), params=m)
    ins = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        ins.append(x if i == 0 else y if i == 1 else torch.tensor(1e-3) if n == "lr" else st.initial[n].float())
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    n_out = len(st.program.outputs)
    kept = []
    orig = R.CompiledProgram._ref_run

    def spy(self, prog, *a, **k):
        kept.append(len(prog.outputs))
        return orig(self, prog, *a, **k)
    monkeypatch.setattr(R.CompiledProgram, "_ref_run", spy)
    rows = []
    for forced in (None, "0.000001"):
        if forced:
            monkeypatch.setenv(TL.GROUP_ENV, forced)
        kept.clear()
        cp = compile_program(st.program, "cpu", "float32", end_to_end="noise")
        cp([t.clone() for t in ins], update=upd)
        assert cp.verified and cp.noise_bounds
        rows.append(cp.noise_bounds)
        if forced:
            assert kept and max(kept) < n_out, kept
        else:
            assert n_out in kept
    whole, parts = rows
    assert len(whole) == len(parts)
    for a, b in zip(whole, parts):
        _same_row(a, b)


def test_the_noise_replay_test_holds_on_a_host_with_less_left_than_the_reserve(monkeypatch):
    """Fails before: the host as the 0.6 GPU gate's load left it (0.89 to 1.01 GB available against
    the 1 GB verify reserve; here the reserve is set 16 GB above what this host has, a margin that
    holds while other processes come and go), the test above saw its unforced pass split into groups
    (assert 16 in [3, 3, 1, 1, 4, 4, ...], the gate's text)."""
    avail = TL._host_available()
    if avail is None:
        pytest.skip("no host memory reading on this platform")
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", str(avail // 2**20 + 16384))
    test_noise_verdict_replays_in_output_groups_with_the_same_verdicts(monkeypatch)
