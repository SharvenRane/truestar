"""Default mode (deterministic=True, float32, TF32 off) bits across NVIDIA GPUs, for kernels that use exp
(docs/CROSS_CHIP.md).

CODEGEN 22 made every float32 exp of a kernel expression ``_ts_exp``: x log2 e from a two part
constant with one IEEE fma and one add around the same ex2.approx tl.exp used. IEEE fma, add and multiply give the
same bits on every NVIDIA GPU, so the default mode bits across GPUs should be unchanged by it; this file pins them.
Each case's output hash on this GPU must equal the committed docs/cross_chip/xnvidia_default.json, made on the
RTX 5070 Ti (sm_120) and equal on a Tesla T4 (sm_75, Kaggle, Triton 3.7.1) for every case that builds there
(``not_on_cc``: float32 attention's default config does not fit sm_75's shared memory). Float32 attention gives
other bits on sm_86 and sm_89 (A10G, L4, L40S, 2026-12-09, the same on all three): ``other_bits_on_cc`` pins those
architectures to their own measured hash, so a change there still fails. Under Triton 3.9.0 the H100 (sm_90, 2026-12-10,
every Truestar dot on mma.sync) gives float32 attention bits of its own too, pinned the same way in that record.
Regenerate only when two NVIDIA architectures agree on a fresh run (``python tests/test_xnvidia_default.py out.json``, the xvendor rule).

The pin is per Triton version (docs/CROSS_CHIP.md: the default mode claim is across NVIDIA GPUs at one Triton version).
The top level record is Triton 3.7.1's; ``by_triton`` holds the others, each committed only once two NVIDIA
architectures agreed on it. Triton 3.8.0 (A10G sm_86 and L40S sm_89, 2026-12-09): tl.sum adds a thread's elements of
a row pairwise where 3.7.1 runs a running sum (docs/LUMEN.md 3), so softmax_float32 and attention_d64_float32 have other
hashes; the other four cases equal 3.7.1's. A Triton version with no record fails, naming how to make one.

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


def record_for(want: dict, triton_version: str) -> dict:
    """The committed record of one Triton version: the top level one (made under the Triton its ``agreed_on``
    entries name) or ``by_triton[version]``; a local build suffix (``+...``) is ignored.

    Raises:
        LookupError: no record for this Triton version (never a skip: the bits of a new Triton are unpinned).
    """
    v = triton_version.split("+")[0]
    top = {a["triton"] for a in want["agreed_on"]}
    if top == {v}:
        return want
    rec = want.get("by_triton", {}).get(v)
    if rec is None:
        have = sorted(top | set(want.get("by_triton", {})))
        raise LookupError(f"no committed default mode bits for Triton {v} (records: {', '.join(have)}). Run "
                          f"`python tests/test_xnvidia_default.py out.json` on two NVIDIA architectures with Triton {v}; "
                          f"when every case hash agrees, commit it as by_triton['{v}'] of {EXPECTED.name}")
    return rec


@pytest.mark.skipif(not _nvidia(), reason="needs an NVIDIA GPU with Triton (default mode bits are claimed across "
                                          "NVIDIA GPUs only)")
def test_default_mode_exp_kernels_have_the_committed_bits_on_this_nvidia_gpu():
    """On a GPU of an architecture the pin was made on, always; on any other NVIDIA GPU once two architectures
    agreed (``agreed_on``: sm_120 and sm_75 since 2026-12-01)."""
    import triton
    want = record_for(json.loads(EXPECTED.read_text()), triton.__version__)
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
        other = w.get("other_bits_on_cc", {}).get(f"{cc[0]}.{cc[1]}")   # measured other bits on this architecture:
        sha = other["sha"] if other else w["sha"]                         # still pinned, to that architecture's hash
        if g["sha"] != sha:
            bad.append(f"{name}: {g['sha']} here ({got['gpu']}), {sha} committed for cc {cc[0]}.{cc[1]} "
                       f"({', '.join(x['gpu'] for x in want['agreed_on'])})")
    if bad and got["codegen"] != want["codegen"]:     # the hashes decide; codegen only explains a mismatch
        bad.append(f"CODEGEN {got['codegen']} here, {want['codegen']} committed: rerun on two NVIDIA architectures and recommit")
    assert not bad, "\n".join(bad)


def test_the_record_is_picked_by_triton_version():
    """CPU only: 3.7.1 reads the top level record, 3.8.0 its own, an unknown version fails with how to make one."""
    want = json.loads(EXPECTED.read_text())
    assert record_for(want, "3.7.1") is want
    r38 = record_for(want, "3.8.0")
    assert {a["triton"] for a in r38["agreed_on"]} == {"3.8.0"} and len({tuple(a["cc"]) for a in r38["agreed_on"]}) >= 2
    assert set(r38["cases"]) == set(want["cases"])
    assert all(r38["cases"][n]["inputs"] == want["cases"][n]["inputs"] for n in want["cases"])
    assert r38["cases"]["softmax_float32"]["sha"] != want["cases"]["softmax_float32"]["sha"]
    assert record_for(want, "3.8.0+git1a2b") is r38
    with pytest.raises(LookupError, match=r"Triton 9[.]9[.]9 .*two NVIDIA architectures"):
        record_for(want, "9.9.9")


if __name__ == "__main__":
    os.environ.setdefault("TRUESTAR_CACHE_DIR", os.path.join(os.environ.get("TEMP", "/tmp"), "xnv_cache"))
    run(sys.argv[1])
