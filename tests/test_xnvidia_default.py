"""Default mode (deterministic=True, float32, TF32 off) bits across NVIDIA GPUs, for kernels that use exp
(docs/CROSS_CHIP.md).

CODEGEN 22 made every float32 exp of a kernel expression ``_ts_exp``: x log2 e from a two part
constant with one IEEE fma and one add around the same ex2.approx tl.exp used. IEEE fma, add and multiply give the
same bits on every NVIDIA GPU, so the default mode bits across GPUs should be unchanged by it; this file pins them.
Each case's output hash on this GPU must equal the committed docs/cross_chip/xnvidia_default.json, made on the
RTX 5070 Ti (sm_120) and equal on a Tesla T4 (sm_75, Kaggle, Triton 3.7.1) for every case that builds there
(``not_on_cc``: float32 attention's default config does not fit sm_75's shared memory).
Regenerate only when two NVIDIA architectures agree on a fresh run (``python tests/test_xnvidia_default.py out.json``, the xvendor rule).

Not on ROCm: AMD runs another exp2 instruction, so the default mode is not claimed across vendors (the same bits
mode is, tests/test_xvendor.py)."""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
EXPECTED = ROOT / "docs" / "cross_chip" / "xnvidia_default.json"


def _nvidia():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and not getattr(torch.version, "hip", None)
    except Exception:
        return False


def cases():
    """(name, kernel, input shapes): float32 kernels whose default mode code uses exp, and one without."""
    from truestar.kernel import ir
    from truestar.kernel.graph import Graph
    from truestar.kernel.rocm_cases import cases as rocm
    out = [(n, k, s) for n, k, s, _ in rocm() if n in ("pointwise_float32", "softmax_float32", "attention_d64_float32",
                                                        "linear_1024_float32")]
    x, y = ir.buffer("x", (64, 4096)), ir.buffer("y", (64, 4096))
    i, j = ir.axis("i", 64), ir.axis("j", 4096)
    out.append(("exp_div_float32", ir.kernel("exp_div", [ir.output("o", (i, j), ir.exp(x[i, j]) /
                                                                     (y[i, j] * y[i, j] + 1.0))]),
                {"x": (64, 4096), "y": (64, 4096)}))
    g = Graph()
    xs = g.input("x", (ir.sym("M"), 1000), "float32")
    (_, k), = g.fuse({"y": g.exp(g.scale(xs, 4.0))})            # arguments up to about +-20
    out.append(("exp_scaled_float32", k, {"x": (128, 1000)}))
    return out


def run(path=None) -> dict:
    import xvendor_bits as xb
    from truestar import kernel as K
    from truestar.kernel import compiler as kc
    rec = {"gpu": torch.cuda.get_device_name(0), "cc": list(torch.cuda.get_device_capability(0)),
           "torch": torch.__version__, "codegen": kc.CODEGEN_VERSION, "cases": {}}
    import triton
    rec["triton"] = triton.__version__
    for name, k, shapes in cases():
        xs_cpu = xb.inputs(k, shapes)
        xs = {n: v.cuda() for n, v in xs_cpu.items()}
        kc.clear_memory_cache()
        rec["cases"][name] = {"inputs": xb._sha([xs_cpu[n] for n in sorted(xs_cpu)])}
        try:
            fn = K.compile(k, "cuda", deterministic=True, tune=False)
            y, y2 = fn(**xs), fn(**xs)
        except Exception as e:      # recorded per case (a T4 run must still hash the others)
            rec["cases"][name]["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(name, rec["cases"][name], flush=True)
            continue
        if not isinstance(y, dict):
            y, y2 = {k.outputs[0].name: y}, {k.outputs[0].name: y2}
        rec["cases"][name].update(configs=[f"{c} ({src})" for _, c, src in fn.launch_configs()],
                                  sha=xb._sha([y[o] for o in sorted(y)]),
                                  run_to_run=all(torch.equal(y[o], y2[o]) for o in y))
        print(name, rec["cases"][name], flush=True)
    if path:
        Path(path).write_text(json.dumps(rec, indent=1))
    return rec


@pytest.mark.skipif(not _nvidia(), reason="needs an NVIDIA GPU with Triton (default mode bits are claimed across "
                                          "NVIDIA GPUs only)")
def test_default_mode_exp_kernels_have_the_committed_bits_on_this_nvidia_gpu():
    """On a GPU of an architecture the pin was made on, always; on any other NVIDIA GPU once two architectures
    agreed (``agreed_on``: sm_120 and sm_75 since 2026-12-01)."""
    want = json.loads(EXPECTED.read_text())
    cc = list(torch.cuda.get_device_capability(0))
    if len(want["agreed_on"]) < 2 and cc not in [a["cc"] for a in want["agreed_on"]]:
        pytest.skip(f"the pin is from one architecture ({want['agreed_on'][0]['gpu']}); a second one must agree first")
    got = run()
    bad = []
    for name, w in want["cases"].items():
        g = got["cases"][name]
        assert g["inputs"] == w["inputs"], f"{name}: other inputs, the portable draw changed"
        if f"{cc[0]}.{cc[1]}" in w.get("not_on_cc", {}):
            continue
        assert "error" not in g, f"{name}: {g['error']}"
        assert g["run_to_run"], name
        if g["sha"] != w["sha"]:
            bad.append(f"{name}: {g['sha']} here ({got['gpu']}), {w['sha']} committed ({', '.join(x['gpu'] for x in want['agreed_on'])})")
    if bad and got["codegen"] != want["codegen"]:     # the hashes decide; codegen only explains a mismatch
        bad.append(f"CODEGEN {got['codegen']} here, {want['codegen']} committed: rerun on two NVIDIA architectures and recommit")
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    os.environ.setdefault("TRUESTAR_CACHE_DIR", os.path.join(os.environ.get("TEMP", "/tmp"), "xnv_cache"))
    run(sys.argv[1])
