"""Probe records on a real AMD GPU (kernel/tcprobe.py, docs/TENSOR_CORE_MODELS.md section 7).

Skipped without an AMD GPU and a ROCm build of torch with Triton. Owed runs are listed in OWED_GPU.md:

* MI300X (gfx942, CDNA3): every route instruction's probe must confirm the published model
  (feature vectors, digit chains, at least 10**6 random outputs bit for bit);
* Radeon 780M (gfx1103, RDNA3): the probe records the device (digit chains, sweep) and the route
  still refuses with TS1334, since no public model exists.

Each test writes its records under $TRUESTAR_PROBE_OUT (default: a temporary directory) so they can
be reviewed and, for a confirming CDNA3 record, added to src/truestar/kernel/tcprobe_records.json.
"""

import importlib.util
import json
import os
import tempfile
from pathlib import Path

import pytest

from truestar.kernel import rocm
from truestar.kernel import tcprobe as P
from truestar.kernel import tcwindow as W

HIP_OK, HIP_WHY = rocm.hip_available()
on_amd = pytest.mark.skipif(not HIP_OK, reason=f"needs an AMD GPU and a ROCm build of torch: {HIP_WHY}")


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "tc_probe_amd.py"
    spec = importlib.util.spec_from_file_location("tc_probe_amd", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _arch() -> str:
    return rocm.current_target().arch


def _out() -> Path:
    p = Path(os.environ.get("TRUESTAR_PROBE_OUT") or tempfile.mkdtemp(prefix="tsprobe_"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _probe(arch: str, name: str) -> dict:
    ins = W.lookup(arch, name)
    assert ins is not None, f"{arch} {name} not in tcwindow.INSTRUCTIONS"
    tile = 32 if "32x32" in name else 16
    dev, seen = _script().triton_device(ins.fmt, tile)
    rec = P.run_probe(ins, dev, observed=seen, tile=tile)
    path = _out() / W.record_name(arch, name)
    path.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"record": str(path), "verdict": rec["verdict"], "observed": rec["observed_instructions"],
                      "digit_chains": rec["digit_chains"], "random": rec["random"]}))
    return rec


CDNA3 = list(W.ROUTE_INSTRUCTIONS["gfx942"]) + ["v_mfma_f32_16x16x16_bf16", "v_mfma_f32_32x32x8_bf16"]


@on_amd
@pytest.mark.parametrize("name", CDNA3)
def test_cdna3_probe_confirms_the_published_model(name):
    if _arch() != "gfx942":
        pytest.skip(f"CDNA3 probe: this GPU is {_arch()}")
    rec = _probe("gfx942", name)
    ins = W.lookup("gfx942", name)
    assert P.record_problems(rec, ins) == [], P.record_problems(rec, ins)
    assert W.decide("gfx942", name, records=[rec]).exact


@on_amd
@pytest.mark.parametrize("name", ["v_wmma_f32_16x16x16_f16", "v_wmma_f32_16x16x16_bf16"])
def test_rdna3_probe_records_and_still_refuses(name):
    if not _arch().startswith("gfx11"):
        pytest.skip(f"RDNA3 probe: this GPU is {_arch()}")
    rec = _probe(_arch(), name)
    assert rec["verdict"] == "no_model"
    assert W.canon(name) in rec["observed_instructions"], rec["observed_instructions"]
    assert rec["digit_chains"]["n"] > 0
    assert W.decide(_arch(), name, records=[rec]).code == "TS1334"
    assert W.route_engine(_arch(), records=[rec])[0] == "int8"
