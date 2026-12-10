"""truestar sentinel (docs/SENTINEL.md): the installed libraries against float64, and planted bugs refused."""

import json
import os
import subprocess
import sys
import time
from dataclasses import replace

import pytest
import torch

from truestar import codes, sentinel
from truestar.sentinel import cases as C
from truestar.sentinel.planted import PLANTED, planted_case, run_planted
from truestar.sentinel.run import run_case, strict_flags, subnormal_floor

HAS_CUDA = torch.cuda.is_available()


def _cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (os.path.join(os.path.dirname(__file__), "..", "src"),
                                                    env.get("PYTHONPATH", "")) if p)
    return subprocess.run([sys.executable, "-m", "truestar", "sentinel", *args], capture_output=True, text=True,
                          env=env, timeout=900)


def test_codes_are_registered():
    for code in ("TS2500", "TS2501", "TS2502", "TS2503"):
        assert code in codes.CODES and codes.fix(code)


def test_every_case_passes_on_this_cpu():
    doc = sentinel.run("cpu")
    assert doc["failed"] == [], sentinel.to_text(doc)
    assert {c["code"] for c in doc["cases"]} == {"TS2500"}
    assert len(doc["cases"]) == len(C.CASES) and {c["op"] for c in doc["cases"]} == {
        "gemm", "bmm", "conv2d", "sdpa", "softmax", "sum"}
    assert doc["libraries"]["torch"] == torch.__version__


def test_every_planted_bug_is_refused_on_cpu():
    doc = run_planted("cpu")
    assert doc["missed"] == [], [(r["planted"], r.get("worst_ratio")) for r in doc["cases"]]
    assert len(doc["cases"]) == len(PLANTED) == 34
    # every refusal is by a clear margin, not at the edge of the bound
    assert min(r["worst_ratio"] for r in doc["cases"]) > 3.0


def test_integer_inputs_make_float32_accumulation_exact():
    """GEMM, bmm and sum inputs are integers: float32 accumulation in any order gives the exact result."""
    g = torch.Generator().manual_seed(0)
    case = C.BY_NAME["gemm_16x8195x48_float32"]
    a, b = case.build(g)
    assert torch.equal(a, a.round()) and a.abs().max() <= C.INT_HI
    exact = a.double() @ b.double()
    assert exact.abs().max() < 2 ** 24
    # two summation orders in float32 give the same, exact, result
    fwd = (a[:, :4000] @ b[:4000]) + (a[:, 4000:] @ b[4000:])
    rev = a.flip(1).contiguous() @ b.flip(0).contiguous()
    assert torch.equal(fwd.double(), exact) and torch.equal(rev.double(), exact)


def test_a_nan_ratio_is_never_a_pass():
    """Fail before: a zero bound with a zero error gave 0 * inf = NaN, and NaN > 1 is False, so a NaN
    anywhere in the ratio read as a pass."""
    base = C.BY_NAME["softmax_33x4097_masked_float32"]
    ok = run_case(base)
    assert ok["status"] == sentinel.PASS and ok["worst_ratio"] == ok["worst_ratio"]  # not NaN
    nan_bound = replace(base, name="nan_bound", bound=lambda x, y: torch.full_like(y, float("nan")))
    assert run_case(nan_bound)["status"] == sentinel.FAIL


def test_nan_output_and_raise_are_reported():
    r = run_case(planted_case("gemm_one_nan_float32"))
    assert r["status"] == sentinel.FAIL and r["nonfinite"] == 1 and r["code"] == "TS2501"

    def boom(dev, a, b):
        raise RuntimeError("no kernel for this shape")

    r = run_case(replace(C.BY_NAME["gemm_129x1031x127_float32"], lib=boom))
    assert r["status"] == sentinel.ERROR and "no kernel" in r["error"] and r["code"] == "TS2502"
    doc = {"device": "cpu", "libraries": sentinel.libraries("cpu"), "cases": [r], "failed": [r["case"]],
           "seconds": 0.0}
    assert "TS2502" in sentinel.to_text(doc)


def test_a_finding_names_op_dtype_shape_and_library():
    r = run_case(planted_case("splitk_k_tail_bfloat16"))
    doc = {"device": "cpu", "libraries": sentinel.libraries("cpu"), "cases": [r], "failed": [r["case"]],
           "seconds": 0.0}
    text = sentinel.to_text(doc)
    assert "TS2501 gemm bfloat16 at M 16 K 8195 N 48" in text and f"torch {torch.__version__}" in text


def test_subnormal_floor():
    assert subnormal_floor(torch.float16) == 2.0 ** -24
    assert subnormal_floor(torch.float32) == torch.finfo(torch.float32).tiny


def test_user_flags_are_restored():
    before = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
              torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, torch.backends.cudnn.allow_tf32)
    torch.set_float32_matmul_precision("medium")
    try:
        with strict_flags(tf32=False):
            assert torch.get_float32_matmul_precision() == "highest"
            assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is False
        assert torch.get_float32_matmul_precision() == "medium"
        doc = sentinel.run("cpu", ops=["sum"], dtypes=["float32"])
        assert doc["user_flags"]["float32_matmul_precision"] == "medium"
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(before[0])
    assert (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            torch.backends.cudnn.allow_tf32) == before


def test_select():
    assert [c.op for c in C.select(ops=["sdpa"], dtypes=["float16"])] == ["sdpa", "sdpa"]
    assert [c.name for c in C.select(dtypes=["tf32"])] == ["gemm_129x1031x127_tf32"]
    with pytest.raises(KeyError):
        C.select(names=["nope"])


def test_background_sentinel_runs_and_stops():
    seen = []
    s = sentinel.Sentinel("cpu", interval=0.05, on_fail=seen.append, ops=["sum"], dtypes=["float32"]).start()
    t0 = time.time()
    while s.runs < 2 and time.time() - t0 < 60:
        time.sleep(0.05)
    s.stop(timeout=60)
    assert s.runs >= 2 and s.last["failed"] == [] and seen == []


def test_background_sentinel_calls_on_fail(monkeypatch):
    seen = []
    s = sentinel.Sentinel("cpu", on_fail=seen.append, cases=["gemm_129x1031x127_float32"])
    monkeypatch.setattr(sys.modules["truestar.sentinel.run"], "select",
                        lambda *a, **k: [planted_case("gemm_k_tail_float32")])
    doc = s.check()
    assert doc["failed"] and seen == [doc]


@pytest.mark.skipif(HAS_CUDA, reason="checks the refusal on a machine without CUDA")
def test_unavailable_device_is_refused():
    with pytest.raises(RuntimeError, match="TS2503"):
        sentinel.run("cuda")


def test_cli():
    r = _cli("--list")
    assert r.returncode == 0 and "gemm_1x4099x257_float16" in r.stdout
    r = _cli("--device", "mps")
    assert r.returncode == 2 and "TS2503" in r.stderr
    r = _cli("--count", "2")
    assert r.returncode == 2 and "TS2503" in r.stderr
    r = _cli("--op", "sum", "--dtype", "float32", "--every", "0", "--count", "2", "--format", "json")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count('"schema": "truestar.sentinel/1"') == 2


def test_cli_record_and_planted(tmp_path):
    out = tmp_path / "s.json"
    r = _cli("--op", "gemm", "--dtype", "bfloat16", "--record", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    doc = json.loads(out.read_text())
    assert doc["schema"] == "truestar.sentinel/1" and len(doc["cases"]) == 3
    r = _cli("--planted")
    assert r.returncode == 0 and "34 of 34 planted bugs refused" in r.stdout, r.stdout


def test_xla_cases_pass_and_planted_compare():
    pytest.importorskip("jax")
    doc = sentinel.run("xla", ops=["gemm", "bmm", "sum", "softmax", "conv2d"], dtypes=["float32", "bfloat16"])
    assert doc["failed"] == [], sentinel.to_text(doc)
    assert doc["libraries"]["xla"]["backend"]


@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA or ROCm device")
def test_every_case_passes_and_every_planted_bug_is_refused_on_cuda():
    doc = sentinel.run("cuda")
    assert doc["failed"] == [], sentinel.to_text(doc)
    planted = run_planted("cuda")
    assert planted["missed"] == []
