"""The branch decision diagnosis of the end to end check is bounded by host memory.

``CompiledProgram._branch_flips`` runs the float64 reference keeping every value (return_all). On the
S1 GPT-124M training step that held more than the host had (127 GB on a 124 GB box, 2026-12-09) and
the process was killed for memory instead of refusing. Now the run is skipped with a reason when its
estimated size is over FLIPS_HOST_FRACTION of the available memory, and the first run's values are
released before the replay. CPU only.
"""
import types

import pytest
import torch

from truestar import tolerance
from truestar.compiler import runtime
from truestar.ir import reference as iref
from truestar.ir.core import Builder


def _tie_program():
    b = Builder("flips_budget")
    x = b.input("x", torch.float32, ("N",))
    y = b.input("y", torch.float32, ("N",))
    return b.build([b.op("gt", x, y)])


def _fake_compiled(prog):
    # the attributes _branch_flips reads from its CompiledProgram
    return types.SimpleNamespace(program=prog, _reference_program=lambda: prog, _window_values=lambda: set())


def _case():
    prog = _tie_program()
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y = torch.tensor([1.0, 3.0, 2.0, 4.0])
    gt = prog.nodes[0].outputs[0]
    taken = torch.tensor([True, False, True, False])       # element 0 taken the other way than float64
    return prog, [x, y], [taken], {id(gt): taken}


def test_all_values_bytes_counts_every_value_at_its_float64_size():
    prog, ins, _, _ = _case()
    # x and y as float64 (4 x 8 bytes each) and the bool result (4 x 1 byte)
    assert iref.all_values_bytes(prog, ins) == 4 * 8 + 4 * 8 + 4 * 1


def test_over_budget_reason_names_the_sizes(monkeypatch):
    prog, ins, _, _ = _case()
    monkeypatch.setattr(tolerance, "_host_available", lambda: 100)
    why = runtime._flips_over_budget(prog, ins)
    assert why is not None and "skipped" in why and "GiB" in why
    monkeypatch.setattr(tolerance, "_host_available", lambda: 1 << 30)
    assert runtime._flips_over_budget(prog, ins) is None
    monkeypatch.setattr(tolerance, "_host_available", lambda: None)       # unknown: never skipped
    assert runtime._flips_over_budget(prog, ins) is None


def test_branch_flips_skips_the_keep_all_run_over_budget(monkeypatch):
    prog, ins, outs, decisions = _case()
    monkeypatch.setattr(tolerance, "_host_available", lambda: 100)        # 50 bytes of budget, 68 needed

    def no_run(*a, **k):
        raise AssertionError("the reference ran although the diagnosis was over its budget")

    monkeypatch.setattr(iref, "run", no_run)
    cp = _fake_compiled(prog)
    flips, replay = runtime.CompiledProgram._branch_flips(cp, ins, outs, 1e-6, decisions)
    assert (flips, replay) == ([], None)
    assert "skipped" in cp._flips_skipped


def test_branch_flips_under_budget_diagnoses_as_before(monkeypatch):
    prog, ins, outs, decisions = _case()
    monkeypatch.setattr(tolerance, "_host_available", lambda: 1 << 30)
    calls = []
    real = iref.run

    def spy(*a, **k):
        calls.append(bool(k.get("return_all")))
        return real(*a, **k)

    monkeypatch.setattr(iref, "run", spy)
    cp = _fake_compiled(prog)
    flips, replay = runtime.CompiledProgram._branch_flips(cp, ins, outs, 1e-6, decisions)
    assert cp._flips_skipped is None
    assert calls == [True, False]                  # the keep all run, then the replay with this run's decisions
    assert len(flips) == 1 and flips[0]["count"] == 1 and flips[0]["at"] == [0]
    assert replay == pytest.approx(0.0)            # the float64 reference taking the decision matches


def test_cut_accept_logs_one_line_with_the_skip_reason(caplog):
    cut = {"cuts": ["wte.weight_exp_avg", "loss"], "error": 0.004, "bar": 0.01, "rms": 0.001, "rms_bar": 0.002}
    skip = "the branch decision diagnosis was skipped: its float64 reference run keeps every value of the program"
    with caplog.at_level("WARNING", logger="truestar.verify"):
        line = runtime._note_cut_accept("train_step_GPT", "wte.weight", 0.05, 0.02, cut, skip)
    recs = [r for r in caplog.records if r.name == "truestar.verify"]
    assert len(recs) == 1 and recs[0].getMessage() == line
    assert "%wte.weight relative error 0.05 over its end to end bar 0.02" in line
    assert "accepted by the cut verdict" in line and "%wte.weight_exp_avg, %loss" in line
    assert line.endswith(skip)


def test_cut_accept_line_without_a_skip(caplog):
    cut = {"cuts": ["a"], "error": 0.1, "bar": 0.2, "rms": 0.01, "rms_bar": 0.02}
    with caplog.at_level("WARNING", logger="truestar.verify"):
        line = runtime._note_cut_accept("p", "x", 0.3, 0.2, cut, None)
    assert line.endswith("the branch decision diagnosis did not explain it")
    assert [r.getMessage() for r in caplog.records if r.name == "truestar.verify"] == [line]


def test_first_run_tensors_are_released_before_the_replay(monkeypatch):
    """Every tensor the keep all run returned (outputs and named values, not the caller's inputs) is
    gone when the replay starts: the replay does not run beside the first run's values."""
    import weakref
    prog, ins, outs, decisions = _case()
    monkeypatch.setattr(tolerance, "_host_available", lambda: 1 << 30)
    real = iref.run
    first = []

    def spy(*a, **k):
        alive = [r() for r in first if r() is not None]
        assert not alive, f"{len(alive)} tensor(s) of the first run still alive at the replay"
        res = real(*a, **k)
        if k.get("return_all"):
            given = [t for t in a[1:] if isinstance(t, torch.Tensor)]
            vals = list(res[0]) + list(res[1].values())
            first.extend(weakref.ref(t) for t in vals
                         if isinstance(t, torch.Tensor) and not any(t is g for g in given))
        return res

    monkeypatch.setattr(iref, "run", spy)
    flips, replay = runtime.CompiledProgram._branch_flips(_fake_compiled(prog), ins, outs, 1e-6, decisions)
    assert first and len(flips) == 1 and replay == pytest.approx(0.0)


def test_end_to_end_mismatch_with_the_diagnosis_skipped_is_refused(monkeypatch):
    """Caller level, plain float32 path: the near tie program with h nudged across the tie, the
    diagnosis forced over its budget. Refused (not returned), no near tie, the reason in the text."""
    from test_near_tie_diagnosis import nudge_across_the_tie, tie_program
    from truestar.compiler import ProgramMismatchError, compile_program
    prog, inputs = tie_program()
    cp = compile_program(prog, "cpu")
    nudge_across_the_tie(cp)
    monkeypatch.setattr(runtime, "FLIPS_HOST_FRACTION", 0.0)
    with pytest.raises(ProgramMismatchError) as e:
        cp(inputs)
    err = e.value
    assert err.stage == "end_to_end" and not err.ill_conditioned and list(err.near_ties) == []
    assert "the branch decision diagnosis was skipped" in str(err)
    assert "ill conditioned in float32 at a near tie" not in str(err)
    assert not cp.verified


def test_a_raising_size_estimate_is_named_and_the_diagnosis_runs(monkeypatch):
    """As the GPU working set estimate: a crash in the size estimate is a TS1655 verifier fault, and
    no skip follows from it (the diagnosis runs as before the budget existed)."""
    import warnings
    prog, ins, _, _ = _case()
    monkeypatch.setattr(tolerance, "_host_available", lambda: 1)
    monkeypatch.delenv("TRUESTAR_VERIFY_FAULTS", raising=False)

    def boom(*a, **k):
        raise RuntimeError("planted estimate fault")

    monkeypatch.setattr(iref, "all_values_bytes", boom)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert runtime._flips_over_budget(prog, ins) is None
    assert any(getattr(w.category, "code", "") == "TS1655" and "planted estimate fault" in str(w.message)
               for w in seen)


def test_mixed_near_tie_accept_becomes_a_refusal_when_the_diagnosis_is_skipped(monkeypatch):
    """Caller level, mixed precision path (bfloat16, float32 islands): the near tie program with h
    nudged across the tie. Under budget the output (error 0.96 over a bar of 8e-05) is accepted only
    because the diagnosis explains it (TS1481, near_tie in mixed_bounds). Over budget the same wrong
    output is refused with TS1480 and the reason: the skip never lets an output through."""
    from test_near_tie_diagnosis import nudge_across_the_tie, tie_program
    from truestar.compiler import ProgramMismatchError, compile_program
    # over budget first: a refused call stores no verify record, an accepted one does (and a later
    # compile of the same program and inputs in this process would replay it instead of checking)
    prog, inputs = tie_program()
    with monkeypatch.context() as m:
        m.setattr(runtime, "FLIPS_HOST_FRACTION", 0.0)
        cp = compile_program(prog, "cpu", "bfloat16", mixed=True)
        nudge_across_the_tie(cp)
        with pytest.raises(ProgramMismatchError) as e:
            cp(inputs)
        msg = str(e.value)
        assert msg.startswith("[TS1480]") and "the branch decision diagnosis was skipped" in msg
        assert not cp.verified

    cp = compile_program(prog, "cpu", "bfloat16", mixed=True)
    nudge_across_the_tie(cp)
    cp(inputs)
    [b] = [d for d in cp.mixed_bounds if d]
    assert cp.verified and b.get("near_tie") and not b.get("cut") and b["error"] > 100 * b["bar"]
    assert cp._flips_skipped is None
