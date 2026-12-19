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
    assert len(cells) == 18 and cells[0][1] == "numeric w0" and cells[-1][1] == "A8_pt jpeg224 B64 w4 to cuda"
    assert cells[-2][2] == ("jpeg", "a8_jpeg224", "4", "64") and cells[-1][2] == ("jpeg", "a8_jpeg224", "4", "64", "u8")
    names = [c[1] for c in cells[:3]]
    assert [c[1] for c in A8.round_order(cells[:3], 0)] == names
    assert [c[1] for c in A8.round_order(cells[:3], 1)] == [names[0], names[2], names[1]]
    assert A8.round_order([], 3) == []
    med, rounds, n = A8.summarize([[1.0, 3.0], [2.0, 2.0], [5.0, 4.0]])
    assert med == 2.5 and rounds == [2.0, 2.0, 4.5] and n == 6


def _jpeg_run(fail=()):
    """A cell runner for the JPEG rows: the float cell gives the float sides, the uint8 cell its one side."""
    calls = []

    def run(fw, args):
        calls.append((fw, tuple(args)))
        u8 = len(args) > 4 and args[4] == A8.U8
        if (fw, u8, len([c for c in calls if c == (fw, tuple(args))])) in fail:
            raise RuntimeError("cell died")
        if fw == "jax":
            rates = {A8.U8_SIDE["jax"]: [3000.0] * A8.EPOCHS} if u8 else \
                {A8.GPU_SIDE: [1000.0] * A8.EPOCHS, A8.CPU_SIDE: [500.0] * A8.EPOCHS}
        else:
            rates = {A8.U8_SIDE[fw] if u8 else ("dataloader_pinned_persistent" if fw == "torch"
                                                 else "loader_process_pinned_cuda"): [2000.0 if u8 else 1000.0] * A8.EPOCHS}
        return {"rates": rates, "notes": {}, "device": "cuda"}
    return run


def test_jpeg_rows_carry_every_frameworks_uint8_side_once(tmp_path):
    path = tmp_path / "a8.jsonl"
    for fw in ("truestar", "torch", "jax"):
        out = C.Out(str(path), "A8", fw)
        out.v = lambda: {"framework": "x"}
        A8.drive(out, fw, ["jx"], "", run=_jpeg_run(), gate=gate)
    lines = [json.loads(ln) for ln in path.read_text().splitlines()]
    sides = sorted((ln["framework"], ln["side"]) for ln in lines)
    assert sides == sorted([("truestar", "loader_process_pinned_cuda"), ("truestar", A8.U8_SIDE["truestar"]),
                            ("torch", "dataloader_pinned_persistent"), ("torch", A8.U8_SIDE["torch"]),
                            ("jax", A8.GPU_SIDE), ("jax", A8.CPU_SIDE), ("jax", A8.U8_SIDE["jax"])])
    by = {(ln["framework"], ln["side"]): ln for ln in lines}
    assert by[("torch", A8.U8_SIDE["torch"])]["ms"] == 2000.0 and len(by[("torch", A8.U8_SIDE["torch"])]["raw"]) == A8.ROUNDS
    assert by[("jax", A8.U8_SIDE["jax"])]["ms"] == 3000.0
    assert all("error" not in ln for ln in lines)
    assert not [w for w in B.validate(doc(lines)) if "required side" in w]


def test_a_failed_uint8_round_marks_only_the_uint8_side(tmp_path):
    path = tmp_path / "a8.jsonl"
    out = C.Out(str(path), "A8", "torch")
    out.v = lambda: {"framework": "x"}
    A8.drive(out, "torch", ["jx"], "", run=_jpeg_run(fail={("torch", True, 2)}), gate=gate)
    by = {ln["side"]: ln for ln in map(json.loads, path.read_text().splitlines())}
    assert "round 1" in by[A8.U8_SIDE["torch"]]["error"] and len(by[A8.U8_SIDE["torch"]]["raw"]) == A8.ROUNDS - 1
    assert "error" not in by["dataloader_pinned_persistent"]
    path2 = tmp_path / "b.jsonl"            # every uint8 round failed: an error line for that side, once
    out = C.Out(str(path2), "A8", "truestar")
    out.v = lambda: {"framework": "x"}
    A8.drive(out, "truestar", ["jx"], "", run=_jpeg_run(fail={("truestar", True, k) for k in range(1, 9)}), gate=gate)
    lines = [json.loads(ln) for ln in path2.read_text().splitlines()]
    assert [ln["side"] for ln in lines].count(A8.U8_SIDE["truestar"]) == 1
    u8 = next(ln for ln in lines if ln["side"] == A8.U8_SIDE["truestar"])
    assert "cell died" in u8["error"] and u8.get("ms") is None
    assert next(ln for ln in lines if ln["side"] == "loader_process_pinned_cuda")["ms"] == 1000.0


def test_the_jpeg_u8_producer_and_dataset_ship_the_decoded_image():
    pytest.importorskip("PIL")
    import numpy as np
    import bench_v2_s2s7a8_prep as P
    data, offs, y = P.jpeg_payload(4, 16)
    img8, label = A8.JpegU8DS(data, offs, y)[1]
    imgf, _ = A8.JpegDS(data, offs, y)[1]
    assert img8.dtype == np.uint8 and img8.shape == (16, 16, 3) and label == 1
    assert np.multiply(img8.transpose(2, 0, 1), np.float32(1 / 255), dtype=np.float32).tobytes() == imgf.tobytes()
    p = A8.Producer("jpeg_u8", (data, offs, y, 16))
    ox, oy = np.empty((2, 16, 16, 3), np.uint8), np.empty((2,), np.int64)
    p.fill(np.array([1, 3]), (ox, oy), 0, 0)
    assert np.array_equal(ox[0], img8) and oy.tolist() == [1, 3]


def test_image_rows_have_a_whole_batch_cell_and_its_sides_are_named(tmp_path):
    cells = A8.cells_of("truestar", ["ts"], "image w2")
    assert [c[2] for c in cells] == [("ts", "image", "2", str(A8.B_TS)), ("ts", "image", "2", str(A8.B_TS), A8.WHOLE)]
    assert all(len(c[2]) == 4 for c in A8.cells_of("truestar", ["ts"], "numeric,image_aug"))
    assert A8.side_variant(A8.WHOLE_SIDE["jax"]) == A8.WHOLE == A8.side_variant(A8.CPU_SIDE + A8.WHOLE_SUFFIX)
    assert A8.side_variant(A8.WHOLE_SIDE["torch"]) == A8.WHOLE and A8.side_variant("loader") == ""

    def run(fw, args):
        whole = len(args) > 4
        side = A8.WHOLE_SIDE[fw] if whole else A8.SIDE_OF[fw]
        return {"rates": {side: [3000.0 if whole else 1000.0] * A8.EPOCHS}, "notes": {}, "device": "cpu"}
    path = tmp_path / "a8.jsonl"
    for fw in ("truestar", "torch"):
        out = C.Out(str(path), "A8", fw)
        out.v = lambda: {"framework": "x"}
        A8.drive(out, fw, ["ts"], "image w2", run=run, gate=gate)
    by = {(ln["framework"], ln["side"]): ln for ln in map(json.loads, path.read_text().splitlines())}
    assert set(by) == {("truestar", "loader"), ("truestar", A8.WHOLE_SIDE["truestar"]), ("torch", "dataloader"),
                       ("torch", A8.WHOLE_SIDE["torch"])}
    assert by[("torch", A8.WHOLE_SIDE["torch"])]["ms"] == 3000.0


def test_every_framework_has_its_own_whole_batch_cell_and_the_spec_says_so():
    from pathlib import Path
    assert set(A8.WHOLE_SIDE) == {"jax", "torch", "truestar"}
    assert all(s.endswith(A8.WHOLE_SUFFIX) for s in A8.WHOLE_SIDE.values())
    for fw in ("jax", "torch", "truestar"):
        assert [c[2][4:] for c in A8.cells_of(fw, ["ts"], "image w0")] == [(), (A8.WHOLE,)]
    spec = (Path(A8.__file__).resolve().parent.parent / "docs" / "BENCHMARKING.md").read_text(encoding="utf-8")
    assert "whole batch side" in spec and "uint8 side" in spec


def test_the_whole_batch_producer_and_dataset_equal_the_per_sample_ones():
    import numpy as np
    x, y = A8.BD.make("image", 40)
    idx = np.array([7, 3, 39, 0, 3])
    want_x = np.stack([A8.BD.Images(x, y)[int(i)][0] for i in idx])
    gx, gy = A8.ImagesWhole(x, y).__getitems__(list(idx))
    assert gx.numpy().tobytes() == want_x.tobytes() and gy.tolist() == y[idx].tolist()
    outs = [(np.empty((8, 3, 64, 64), np.float32), np.empty((8,), np.int64)) for _ in range(2)]
    A8.Producer("image", (x, y)).fill(idx, outs[0], 0, 0)
    A8.Producer("image_whole", (x, y)).fill(idx, outs[1], 0, 0)
    assert outs[0][0][:5].tobytes() == outs[1][0][:5].tobytes() == want_x.tobytes()
    assert outs[0][1][:5].tolist() == outs[1][1][:5].tolist()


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
