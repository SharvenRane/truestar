"""Scoring v2 group A8 inside the gate (scripts/bench_v2_a8.py, data loaders, samples/s): a complete gate
pass is QUOTABLE, a row without the torch DataLoader side or the Truestar loader side is named, and the
driver (cells interleaved per round, the gate case before every cell, a failed round, the GPU side that
cannot exist on a CPU machine) writes the rows benchspec reads. CPU only, no cell process started.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_run as R  # noqa: E402
import bench_v2_common as C  # noqa: E402
import bench_v2_a8 as A8  # noqa: E402

SCRIPT = "bench_v2_a8.py"
OFF = {"matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}


def env():
    return {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "flags": dict(OFF), "script": SCRIPT,
            "clock_lock_mhz": None, "verify_mode": "first", "torch": "2.15.0", "triton": None, "driver": None,
            "gpu_sample": {}, "truestar_switches": {B.NONCE_ENV: "n1"}}


def doc(lines):
    e = env()
    for ln in lines:
        ln["gate_env"] = R.compact_env(e)
    return {"rows": lines, "benchspec": {"script": SCRIPT, "env_start": e, "env_end": e,
                                         "preflight": {"ok": True, "gpu": False}, "exit_status": 0,
                                         "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": False}}}


def gate(label):
    return {"ok": True, "gpu": False, "case": label, "flags": dict(OFF)}


def fake_run(rates=None, fail=()):
    """A cell runner: every side of the framework at 1000 samples/s per epoch; fails the given (row
    args) calls by count."""
    calls = []

    def run(fw, args):
        calls.append((fw, tuple(args)))
        if (fw, tuple(args), len([c for c in calls if c == (fw, tuple(args))])) in fail:
            raise RuntimeError("cell died")
        if fw == "jax":
            return {"rates": {A8.CPU_SIDE: [1000.0] * A8.EPOCHS}, "notes": {A8.GPU_SIDE: A8.NO_GPU_NOTE}, "device": "cpu"}
        return {"rates": {A8.SIDE_OF[fw]: [1000.0] * A8.EPOCHS}, "notes": {}, "device": "cpu"}
    run.calls = calls
    return run


def drive_all(tmp_path, rows="numeric w2", fail=()):
    path = tmp_path / "a8.jsonl"
    for fw in ("truestar", "torch", "jax"):
        out = C.Out(str(path), "A8", fw)
        out.v = lambda: {"framework": "x"}
        A8.drive(out, fw, ["ts"], rows, run=fake_run(fail=fail), gate=gate)
    return [json.loads(ln) for ln in path.read_text().splitlines()]


def test_a_driven_gate_pass_is_quotable(tmp_path):
    lines = drive_all(tmp_path)
    by = {(ln["framework"], ln["side"]): ln for ln in lines}
    assert set(by) == {("truestar", "loader"), ("torch", "dataloader"), ("jax", A8.CPU_SIDE), ("jax", A8.GPU_SIDE)}
    t = by[("torch", "dataloader")]
    assert t["unit"] == "samples/s" and t["higher_better"] and t["ms"] == 1000.0
    assert len(t["raw"]) == A8.ROUNDS and t["samples"] == A8.ROUNDS * A8.EPOCHS
    assert t["preflight"]["case"] == "torch numeric w2 round 0" and len(t["gate_cases"]) == A8.ROUNDS - 1
    g = by[("jax", A8.GPU_SIDE)]
    assert "error" not in g and g["notes"] == A8.NO_GPU_NOTE and g["ms"] is None
    assert B.validate(doc(lines)) == []


@pytest.mark.parametrize("drop,needle", [(("torch", "dataloader"), "torch_dataloader"),
                                         (("truestar", "loader"), "measured")])
def test_a_row_without_a_required_side_names_it(tmp_path, drop, needle):
    lines = [ln for ln in drive_all(tmp_path) if (ln["framework"], ln["side"]) != drop]
    why = B.validate(doc(lines))
    assert any("required side" in w and needle in w for w in why), why


def test_a_failed_round_marks_the_side_and_the_pass_provisional(tmp_path):
    args = ("ts", "numeric", "2", str(A8.B_TS))
    lines = drive_all(tmp_path, fail={("torch", args, 2)})
    t = next(ln for ln in lines if ln["side"] == "dataloader")
    assert "round 1" in t["error"] and len(t["raw"]) == A8.ROUNDS - 1
    assert any("an arm recorded an error" in w for w in B.validate(doc(lines)))


def test_cells_rounds_and_summary():
    cells = A8.cells_of("torch", ["ts", "pt"], "")
    assert len(cells) == 13 and cells[0][1] == "numeric w0" and cells[-1][1] == "A8_pt jpeg224 B64 w4 to cuda"
    assert cells[-1][2] == ("jpeg", "a8_jpeg224", "4", "64")
    names = [c[1] for c in cells[:3]]
    assert [c[1] for c in A8.round_order(cells[:3], 0)] == names
    assert [c[1] for c in A8.round_order(cells[:3], 1)] == [names[0], names[2], names[1]]
    assert A8.round_order([], 3) == []
    med, rounds, n = A8.summarize([[1.0, 3.0], [2.0, 2.0], [5.0, 4.0]])
    assert med == 2.5 and rounds == [2.0, 2.0, 4.5] and n == 6


def test_the_ts_data_is_bench_dataloader_data():
    import numpy as np
    x, y = A8.BD.make("numeric", 8)
    p = A8.Producer("numeric", (x, y))
    ox, oy = np.empty((3, 128), np.float32), np.empty((3,), np.int64)
    p.fill(np.array([5, 0, 2]), (ox, oy), 0, 0)
    assert np.array_equal(ox, x[[5, 0, 2]]) and np.array_equal(oy, y[[5, 0, 2]])


def test_jpeg_payload_decodes():
    pytest.importorskip("PIL")
    import numpy as np
    import bench_v2_s2s7a8_prep as P
    data, offs, y = P.jpeg_payload(3, 16)
    ds = A8.JpegDS(data, offs, y)
    img, label = ds[2]
    assert len(ds) == 3 and img.shape == (3, 16, 16) and img.dtype == np.float32 and label == 2
    assert 0.0 <= img.min() and img.max() <= 1.0
