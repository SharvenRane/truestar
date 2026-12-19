"""Scoring v2 group A2 inside the gate (scripts/bench_v2_a2.py): the v2 rows mapped onto the memory
scheme of benchspec (SIDES per_row_kind, _memory_rows, _memory_reasons). Every row gets a memory
record with its row_kind and raw {framework@side: rounds}; --check rates it by the baselines its kind
requires, as it rates bench_memory.py's rows. CPU only."""
from __future__ import annotations

import json
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_common as C  # noqa: E402
import bench_v2_a2 as A2  # noqa: E402

SCRIPT = "bench_v2_a2.py"
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side",
             "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}
N = (10.0, 10.5, 10.0, 10.2, 10.1)


def _env(**over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": SCRIPT,
         "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.9.0",
         "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
         "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def _doc(rows):
    env = _env()
    for ln in rows:
        ln["gate_env"] = env
    harness = {k: v for k, v in PREFLIGHT.items() if k != "case"}
    return {"rows": rows, "benchspec": {"script": SCRIPT, "env_start": env, "env_end": env, "preflight": harness,
                                        "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                        "end_check": {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": []}}}


def _line(set_, row, fw, side, mem, raw=N, **over):
    r = {"group": "A2", "set": set_, "row": row, "class": "default", "framework": fw, "side": side, "unit": "MiB",
         "ms": raw and sorted(raw)[len(raw) // 2], "rounds": raw and list(raw), "raw": raw and list(raw), "inner": 1,
         "reps": 5, "preflight": dict(PREFLIGHT), "versions": {"framework": fw}, "memory": mem}
    r.update(over)
    return r


# the sides of each row kind in a complete pass: (framework, side)
KIND_SIDES = {
    "infer": [("truestar", "truestar_reuse"), ("truestar", "truestar_hold"), ("torch", "eager_no_grad"), ("jax", "jit")],
    "train_step": [("truestar", "truestar_donate"), ("torch", "eager"), ("torch", "eager_optim_in_backward"),
                   ("jax", "jit_donate")],
    "train": [("truestar", "truestar_reuse"), ("torch", "eager"), ("torch", "eager_checkpoint"), ("jax", "jit")],
    "recompute": [("truestar", "truestar_recompute"), ("torch", "eager"), ("torch", "eager_checkpoint"),
                  ("jax", "jit_checkpoint")],
}
LLAMA_SIDES = [("truestar", "donate"), ("truestar", "recompute_min_donate_nomonitor"), ("torch", "eager"),
               ("torch", "eager_optim_in_backward"), ("torch", "eager_ckpt"), ("torch", "compile_ckpt"),
               ("jax", "jit_remat_donate")]


def _lines(drop=None, refuse_35=True):
    """Side lines of a complete gate pass: the 17 rows of the A2 spec and the 6 Llama rows."""
    out = []
    for lab, spec in A2.ts_rows():
        mem = A2._mem(spec)
        if spec["kind"] == "recompute":
            mem["facts"] = {"budget_peak_mib": 50.0, "gradients_bitwise_equal_to_no_recompute": True}
        if spec["kind"] == "infer":
            mem["facts"] = {"bitwise_equal": {"truestar_split": True}}
        for fw, side in KIND_SIDES[spec["kind"]]:
            if (fw, side) == drop or (drop == "measured" and fw == "truestar"):
                continue
            if refuse_35 and spec.get("budget") == "35% of the peak" and fw == "truestar":
                m = dict(mem, facts={"refused": {"code": "TS420", "message": "planned peak over the budget"}})
                out.append(_line("ts", lab, fw, "truestar_recompute_35", m, raw=None, ms=None,
                                 refused=m["facts"]["refused"]))
                continue
            out.append(_line("ts", lab, fw, side, mem))
    for set_, lab, b, seq, opt in A2.LLAMA:
        mem = A2._mem(A2.llama_memory(b, seq, opt))
        for fw, side in LLAMA_SIDES:
            if isinstance(drop, tuple) and drop[0] == "llama" and drop[1:] == (fw, side):
                continue
            if drop == "measured" and fw == "truestar":
                continue
            out.append(_line(set_, lab, fw, side, mem))
    return out


def _gate_doc(lines):
    return _doc(lines + A2.memory_records(lines))


def test_a_complete_gate_pass_is_quotable():
    lines = _lines()
    recs = A2.memory_records(lines)
    assert len(recs) == 17 + 6
    assert B.validate(_gate_doc(lines)) == []
    s = B.memory_summary(_gate_doc(lines))
    assert len(s["rows"]) == 23


def test_every_record_has_the_kind_and_key_of_the_a2_spec():
    recs = {(r["set"], r["row"]): r for r in A2.memory_records(_lines())}
    keys = {B._memory_key(r) for r in recs.values()}
    assert set(B.MEMORY_EXPECTED_ROWS) <= keys
    for r in recs.values():
        k = B._memory_key(r)
        if k in B.MEMORY_EXPECTED_ROWS:
            assert r["row_kind"] == B.MEMORY_EXPECTED_KIND(k)
    plan = recs[("ts", "plan MLP 1024-2048x2-1000 B64")]
    assert "budget" not in plan and plan["raw"]["torch@eager_no_grad"] == list(N)
    assert plan["bitwise_equal"] == {"truestar_split": True}
    llama = recs[("pt", "llama d512 L8 S512 B4 adamw fp32")]
    assert llama["row_kind"] == "train_step" and llama["part"] == "llama" and llama["batch"] == 4
    refused = recs[("ts", "recompute LM 6 layers d256 B16 seq128 B16 35% of the peak")]
    assert refused["refused"]["code"] == "TS420" and not any(s.startswith("truestar@") for s in refused["raw"])


@pytest.mark.parametrize("drop,needle", [
    (("torch", "eager_no_grad"), "eager_no_grad"),                   # infer rows
    (("torch", "eager_optim_in_backward"), "eager_optim_in_backward"),  # the donate row (train_step)
    (("torch", "eager_checkpoint"), "eager_checkpoint"),             # recompute rows
    (("torch", "eager"), "eager"),                                   # train and train_step rows
    (("llama", "torch", "eager"), "eager"),                          # a Llama step against plain eager
    (("llama", "torch", "eager_optim_in_backward"), "eager_optim_in_backward"),
    ("measured", "measured"),
])
def test_a_row_missing_the_baseline_of_its_kind_stays_provisional(drop, needle):
    why = B.validate(_gate_doc(_lines(drop=drop)))
    assert any("no raw samples for required side(s)" in w and needle in w for w in why), why


def test_an_error_side_a_missing_record_and_a_partial_spec_stay_provisional():
    lines = _lines()
    lines[0] = dict(lines[0], raw=None, rounds=None, ms=None, error="RuntimeError: out of memory")
    why = B.validate(_gate_doc(lines))
    assert any("arm recorded an error" in w for w in why), why
    why = B.validate(_doc(_lines()))      # side lines without the memory records the gate pass appends
    assert any("required side" in w for w in why), why
    part = [ln for ln in _lines() if not ln["row"].startswith("plan resnet18")]
    assert any("did not run every row of the A2 spec" in w for w in B.validate(_gate_doc(part)))
    lines = _lines(refuse_35=False)
    for ln in lines:
        if ln["memory"]["kind"] == "recompute":
            ln["memory"] = dict(ln["memory"], facts={"gradients_bitwise_equal_to_no_recompute": True})
    assert any("budget_peak_mib" in w for w in B.validate(_gate_doc(lines)))


def test_memory_records_skip_error_sides_and_keep_step_times():
    mem = A2._mem(A2.ts_rows()[-3][1])
    lines = [_line("ts", "r", "truestar", "truestar_recompute_75", dict(mem, ms_per_step=[1.0] * 5)),
             _line("ts", "r", "torch", "eager", mem, raw=None, error="x"),
             {"row_kind": "train", "raw": {}}]
    (r,) = A2.memory_records(lines)
    assert r["raw"] == {"truestar@truestar_recompute_75": list(N)}
    assert r["ms_raw"] == {"truestar@truestar_recompute_75": [1.0] * 5} and r["budget"] == "75% of the peak"
    assert "error" not in r


def test_append_memory_records_writes_one_record_per_row(tmp_path):
    p = tmp_path / "o.jsonl"
    p.write_text("\n".join(json.dumps(ln) for ln in _lines()) + "\n")
    assert A2.append_memory_records(str(p)) == 23
    got = [json.loads(s) for s in p.read_text().splitlines()]
    assert sum(1 for g in got if "row_kind" in g) == 23
    assert A2.append_memory_records(str(tmp_path / "missing.jsonl")) == 0


def _bm_rows():
    """Rows as bench_memory.py's parts write them (one of each part)."""
    return {
        "plan": [{"part": "plan", "case": "MLP 1024-2048x2-1000", "batch": 1, "row_kind": "infer",
                  "planned_mib": {"truestar_reuse": 1.0}, "bitwise_equal": {"truestar_split": True},
                  "raw": {"truestar_reuse": list(N), "truestar_split": list(N), "eager_no_grad": list(N)}}],
        "donate": [{"part": "donate", "case": A2.DONATE_CASE, "batch": 64, "row_kind": "train_step",
                    "bitwise_equal": {"truestar_donate": True},
                    "raw": {"truestar_donate": list(N), "eager": list(N), "eager_optim_in_backward": list(N)}}],
        "recompute": [
            {"part": "recompute", "case": A2.LM_CASE, "batch": 16, "row_kind": "train", "budget": "none",
             "raw": {"truestar_reuse": list(N), "eager": list(N), "eager_checkpoint": list(N)},
             "ms_raw": {"truestar_reuse": [3.0] * 5, "eager": [2.0] * 5, "eager_checkpoint": [2.5] * 5}},
            {"part": "recompute", "case": A2.LM_CASE, "batch": 16, "row_kind": "recompute",
             "budget": "35% of the peak", "budget_peak_mib": 40.0,
             "refused": {"code": "TS420", "message": "planned peak over the budget"},
             "raw": {"eager": list(N), "eager_checkpoint": list(N)}, "ms_raw": {}}],
    }


def test_the_bench_memory_parts_become_side_lines_with_their_preflight(tmp_path, monkeypatch):
    bm = _bm_rows()
    fake = types.SimpleNamespace(GATE_CASES=[])

    def part(name, note):
        def fn(rounds=5):
            fake.GATE_CASES.append({"case": note, "preflight": dict(PREFLIGHT, case=note)})
            return bm[name]
        return fn
    fake.part_plan = part("plan", "plan MLP 1024-2048x2-1000 B1")
    fake.part_donate = part("donate", "donate B64")
    fake.part_recompute = part("recompute", "recompute LM B16")
    monkeypatch.setitem(sys.modules, "bench_memory", fake)
    monkeypatch.setattr(C.Out, "v", lambda self: {"framework": self.framework})
    path = str(tmp_path / "t.jsonl")
    outs = {"truestar": C.Out(path, "A2", "truestar"), "torch": C.Out(path, "A2", "torch")}
    A2.run_bench_memory(outs, lambda row: True)
    for o in outs.values():
        o.f.close()
    lines = [json.loads(s) for s in open(path).read().splitlines()]
    fw = {(ln["row"], ln["side"]): ln["framework"] for ln in lines}
    assert fw[("plan MLP 1024-2048x2-1000 B1", "eager_no_grad")] == "torch"
    assert fw[("plan MLP 1024-2048x2-1000 B1", "truestar_split")] == "truestar"
    assert all(ln["preflight"]["ok"] for ln in lines)
    ref = [ln for ln in lines if ln["row"].endswith("35% of the peak") and ln["framework"] == "truestar"]
    assert len(ref) == 1 and ref[0]["refused"]["code"] == "TS420" and ref[0].get("raw") is None and "error" not in ref[0]
    recs = {r["row"]: r for r in A2.memory_records(lines)}
    rc = recs[f"recompute {A2.LM_CASE} B16 35% of the peak"]
    assert rc["row_kind"] == "recompute" and rc["budget_peak_mib"] == 40.0 and rc["refused"]["code"] == "TS420"
    assert recs[f"recompute {A2.LM_CASE} B16 none"]["ms_raw"]["torch@eager"] == [2.0] * 5
    why = B._memory_reasons({"rows": lines + list(recs.values())}, SCRIPT)
    assert [w for w in why if "every row of the A2 spec" not in w] == [], why


def test_the_optimizer_in_backward_matches_the_plain_step_and_frees_gradients():
    torch = pytest.importorskip("torch")
    for opt in ("adamw", "sgdm"):
        torch.manual_seed(0)
        a = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
        b = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
        b.load_state_dict(a.state_dict())
        plain = A2._optimizer(torch, a.parameters(), opt, foreach=False)
        A2.hooked_optimizer(torch, b, opt)
        x, y = torch.randn(3, 4), torch.randn(3, 2)
        for _ in range(2):
            plain.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(a(x), y).backward()
            plain.step()
            torch.nn.functional.mse_loss(b(x), y).backward()
        assert all(p.grad is None for p in b.parameters())
        assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters())), opt


def test_the_script_is_a_gate_script_with_memory_sides():
    assert SCRIPT in B.GATE and B.GATE[SCRIPT]["kind"] == "memory"
    assert B.SIDES[SCRIPT]["per_row_kind"] is True
    src = open(os.path.join(SCRIPTS, SCRIPT), encoding="utf-8").read()
    assert "C.orchestrate(" in src and "/home/ubuntu" not in src and "append_memory_records" in src
    assert A2.gate_argv(["--out", "x"])[-2:] == ["--sets", "ts,pt,jx"]
    assert A2._out_arg(["--out", "x.jsonl", "--sets", "ts"]) == "x.jsonl"
