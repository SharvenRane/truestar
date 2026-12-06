"""Deploy export of Hugging Face decoders (docs/EXPORT.md, "Deploy targets"): a symbolic sequence
length T in the ONNX file (transformers' grouped KV head repeat and packed sequence check exported
with a symbolic T), the depthwise causal convolutions of Qwen3.5 and Mamba2 as opset 27
CausalConvWithState, and LiteRT files of the same models (linear attention as a WHILE loop, token
ids as int32). Every file is checked against Truestar's float64 reference."""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from truestar import testing_hf as th  # noqa: E402
from truestar.export import deploy as D  # noqa: E402
from truestar.export.deploy import export_to, onnx_writer  # noqa: E402


def _can(opset):
    return onnx_writer.onnx_max_opset() >= opset and D.ort_max_opset() >= opset


def _has(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def _family(name):
    if name in ("qwen3_5", "mamba2") and name not in th.lowered_families():
        pytest.skip(f"{name} is not lowered by this transformers")
    return th.build(name, batch=2)


def _worst(r):
    return max(o["rel_err"] for c in r.checks for o in c["outputs"])


# structure ops the auto opset keeps for each family (the static T files have the same ones)
STRUCT = {"llama": (23, {"RMSNormalization": 5, "RotaryEmbedding": 4, "Attention": 2}),
          "qwen2": (23, {"RMSNormalization": 5, "RotaryEmbedding": 4, "Attention": 2}),
          "qwen3_5": (27, {"RMSNormalization": 8, "CausalConvWithState": 1, "LinearAttention": 1, "Attention": 1}),
          "mamba2": (27, {"RMSNormalization": 5, "CausalConvWithState": 2, "LinearAttention": 2})}


@pytest.mark.parametrize("fam", list(STRUCT))
def test_hf_decoder_symbolic_T_onnx(fam):
    # 0.3 before this: torch.export refused a symbolic T (a guard Min(8T, 16T) == 8T from the
    # grouped KV head repeat), then the importer refused diff over a symbolic length
    m, args = _family(fam)
    r = export_to(m, args, None, to="onnx", dynamic_dims={"x": {1: ("T", 2, 64)}})
    assert r.status == "verified" and all(c["passed"] for c in r.checks)
    assert {"batch7", "T9"} <= {c["name"] for c in r.checks}
    assert _worst(r) < 1e-5 and r.conversion["passed"]
    model = onnx.load_from_string(r.data)
    assert [d.dim_param or d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim] == ["B", "T"]
    want_opset, want = STRUCT[fam]
    if _can(want_opset):
        assert r.used["opset"] == want_opset and r.used["structure_ops"] == want
        assert r.conversion["error"] < 1e-7
    # the shipped bytes at a size no check used, against the float64 program
    s = ort.InferenceSession(r.data, providers=["CPUExecutionProvider"])
    ids = torch.randint(0, int(args[0].max()) + 1, (3, 13), generator=torch.Generator().manual_seed(5))
    got = s.run(None, {s.get_inputs()[0].name: ids.numpy()})[0]
    from truestar import ir
    from truestar.export.exporter import export
    res = export(m, args, None, dynamic_dims={"x": {1: ("T", 2, 64)}})
    want64 = ir.run(res.program, ids)[0].double().numpy()
    assert np.linalg.norm(got - want64) / np.linalg.norm(want64) < 1e-5


def test_static_export_keeps_its_program():
    # the gather form of the KV head repeat is used only when a dim beyond the batch is symbolic
    from truestar.export.exporter import export
    m, args = _family("llama")
    ops = {n.op for n in export(m, args, None).program.nodes}
    assert "expand" in ops


@pytest.mark.skipif(not _can(27), reason="needs onnx >= 1.22 and onnxruntime >= 1.32 (opset 27)")
@pytest.mark.parametrize("fam,convs", [("qwen3_5", 1), ("mamba2", 2)])
def test_hf_hybrid_convolution_is_causal_conv_with_state(fam, convs):
    # 0.3 before this: transformers' conv1d(x)[:, :, :T] slices every dim, so the matcher missed it
    # and the convolution was written as a padded Conv plus a Slice
    m, args = _family(fam)
    r = export_to(m, args, None, to="onnx")
    assert r.status == "verified" and r.used["opset"] == 27
    assert r.used["structure_ops"]["CausalConvWithState"] == convs
    assert not any(n.op_type == "Conv" for n in onnx.load_from_string(r.data).graph.node)
    assert r.conversion["error"] < 1e-7 and _worst(r) < 1e-5


@pytest.mark.skipif(not _has("ai_edge_litert"), reason="ai-edge-litert is not installed")
@pytest.mark.parametrize("fam", list(STRUCT))
def test_hf_decoder_litert_loop_and_int32_ids(fam):
    from truestar.conform.tflite_graph import TfliteGraph

    m, args = _family(fam)
    r = export_to(m, args, None, to="litert")
    assert r.status == "verified" and r.conversion["passed"] and r.conversion["error"] < 1e-7 and _worst(r) < 1e-5
    g = TfliteGraph(r.data)
    assert g.dtype(g.inputs[0]) == np.int32 and r.example["inputs"][0].dtype == np.int32
    assert any("taken as int32" in n for n in r.notes)
    gathers = [op for op in g.ops if op.name == "GATHER" and g.dtype(op.inputs[1]) != np.int32]
    assert not gathers   # every gather reads int32 indices
    if fam in ("qwen3_5", "mamba2"):
        assert "WHILE" in {op.name for op in g.ops} and "PACK" not in {op.name for op in g.ops}
