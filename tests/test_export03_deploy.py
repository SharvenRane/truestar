"""Deploy export 0.3 (docs/EXPORT.md, "Deploy targets"): ONNX at opsets 17, 23 and 27 with every
symbolic dim, native programs without torch.export, linear attention recurrences, LiteRT for the
same families, and the device verdicts of a LiteRT file run on a phone (TS1780 to TS1785)."""

import os
import sys

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(__file__))
from export03_models import linattn  # noqa: E402

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from truestar.export.deploy import DeployError, export_to, onnx_writer  # noqa: E402
from truestar.export import deploy as D  # noqa: E402


def _has(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


HAS_LITERT = _has("ai_edge_litert")


def _can(opset):
    if not hasattr(D, "ort_max_opset"):   # a Truestar before opset 23 (the fail before run)
        return opset <= 17
    return onnx_writer.onnx_max_opset() >= opset and D.ort_max_opset() >= opset


def native_llama():
    import truestar
    from truestar import Tensor
    from truestar.nn.llama import Llama

    net = Llama(vocab=64, dim=32, depth=2, heads=4, kv_heads=2, ffn=64)
    p = net.init(seed=0)

    @truestar.native
    def llama_fwd(p: net.spec, ids: Tensor["B", "T", "i64"]):
        return net(p, ids)

    ids = torch.randint(0, 64, (2, 6), generator=torch.Generator().manual_seed(0))
    return llama_fwd, (p, ids)


class ManualRMS(nn.Module):
    """An RMS norm written out (mean over the last dim): the IR's ``mean`` with ``dims``."""

    def __init__(self, d=16):
        super().__init__()
        self.w = nn.Parameter(torch.linspace(0.5, 1.5, d))
        self.fc = nn.Linear(d, d)

    def forward(self, x):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w
        return self.fc(y) + (x - x.mean(-1, keepdim=True))   # a mean no structure op absorbs


class Scatters(nn.Module):
    """In place writes (slice_scatter strided and broadcast, select_scatter at -1), a cumsum and
    advanced indexing with two index tensors: the ops of transformers' mask and rotary code."""

    def forward(self, x):
        y = x.clone()
        y[:, 1:7:2] = x[:, :3] * 2.0                    # strided slice_scatter
        y[:, 0:2] = x[:, 5:6]                            # a source broadcast along the dim
        y[:, -1] = x[:, 0] + 1.0                         # select_scatter at a negative index
        c = torch.cumsum(y, dim=1)
        i = torch.arange(x.shape[1]).reshape(-1, 1)
        j = torch.arange(4).reshape(1, -1)
        return c[:, i, j] + y[:, :, :4]                 # [B, 8, 4] gathered with two index tensors


def test_scatter_cumsum_and_advanced_indexing_onnx():
    torch.manual_seed(0)
    r = export_to(Scatters().eval(), torch.randn(3, 8, 6), None, to="onnx", opset=17)
    assert r.status == "verified" and r.conversion["passed"] and _worst(r) < 1e-6
    assert "batch7" in {c["name"] for c in r.checks}


def _worst(r):
    return max(o["rel_err"] for c in r.checks for o in c["outputs"])


# ----------------------------------------------------------------------------- ONNX

def test_mean_reduces_only_its_dims_onnx():
    # 0.2 read a "dim" attribute the IR does not have (it is "dims"), so every mean reduced every
    # axis and the file was refused by its own float64 check (TS1418)
    torch.manual_seed(0)
    r = export_to(ManualRMS().eval(), torch.randn(3, 5, 16), None, to="onnx", static_batch=True)
    assert r.status == "verified" and r.conversion["passed"] and _worst(r) < 1e-5


def test_native_llama_onnx_every_symbol_checked():
    fn, args = native_llama()
    r = export_to(fn, args, None, to="onnx", weights=["p"], opset=17)
    assert r.status == "verified"
    names = [c["name"] for c in r.checks]
    assert "batch7" in names and "T9" in names and all(c["passed"] for c in r.checks)
    m = onnx.load_from_string(r.data)
    dims = [d.dim_param or d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    assert dims == ["B", "T"]
    assert r.conversion["error"] < 1e-7 and _worst(r) < 1e-5
    # the shipped bytes at a size no check used
    s = ort.InferenceSession(r.data, providers=["CPUExecutionProvider"])
    ids = torch.randint(0, 64, (3, 11), generator=torch.Generator().manual_seed(5))
    got = s.run(None, {s.get_inputs()[0].name: ids.numpy()})[0]
    from truestar import ir
    from truestar.export.exporter import export
    res = export(fn, args, None, weights=["p"])
    want = ir.run(res.program, ids)[0].numpy()
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-5


@pytest.mark.skipif(not _can(23), reason="needs onnx >= 1.18 and an onnxruntime that loads opset 23")
def test_onnx_opset23_keeps_attention_rms_rope():
    fn, args = native_llama()
    r = export_to(fn, args, None, to="onnx", weights=["p"])
    assert r.status == "verified" and r.used["opset"] >= 23
    assert r.used["structure_ops"] == {"RMSNormalization": 5, "RotaryEmbedding": 4, "Attention": 2}
    ran = {k.split("@")[0] for k in r.used["kernels"]}
    assert {"Attention", "RMSNormalization", "RotaryEmbedding"} <= ran
    m = onnx.load_from_string(r.data)
    att = [n for n in m.graph.node if n.op_type == "Attention"]
    # the arange built causal mask became is_causal (square scores): the mask nodes are gone
    assert all(len(n.input) == 3 and any(a.name == "is_causal" and a.i == 1 for a in n.attribute) for n in att)
    assert m.ir_version == onnx_writer.IR_FOR[r.used["opset"]]
    assert r.conversion["error"] < 1e-7


CASES = [dict(rule="delta"), dict(rule="add"), dict(rule="delta", per_channel=True),
         dict(rule="add", per_channel=True), dict(rule="delta", state=True)]


@pytest.mark.parametrize("opset", [17, 27])
@pytest.mark.parametrize("kw", CASES, ids=lambda k: "-".join(f"{a}" for a in k.values()))
def test_linear_attention_onnx(kw, opset):
    if opset == 27 and not _can(27):
        pytest.skip("needs onnx >= 1.22 and onnxruntime >= 1.32 (opset 27)")
    m, args = linattn(**kw)
    r = export_to(m, args, None, to="onnx", opset=opset, dynamic_dims={"x": {1: ("T", 2, 64)}})
    # onnx < 1.22 cannot evaluate a Scan file in float64: then it is runtime_only (TS1786)
    assert r.status == ("verified" if r.conversion["error"] is not None else "runtime_only")
    assert all(c["passed"] for c in r.checks)
    assert {"batch7", "T9"} <= {c["name"] for c in r.checks}
    want = {"LinearAttention": 1, "CausalConvWithState": 1} if opset == 27 else {"Scan": 1}
    assert r.used["structure_ops"] == want
    assert _worst(r) < 1e-6
    if r.conversion["error"] is None:   # onnx < 1.22: its evaluator cannot run this file; said so
        assert onnx_writer.onnx_max_opset() < 27 and r.conversion["reason"]
    else:
        assert r.conversion["error"] < 2e-8


class ConvState(nn.Module):
    """``torch.ops.truestar.causal_conv_state`` (the op the Hugging Face hybrid lowerings write for
    every convolution call), with or without a carried state, a bias and SiLU."""

    def __init__(self, c=6, k=4, width=3, bias=True, act="silu", state=False):
        super().__init__()
        g = torch.Generator().manual_seed(9)
        self.w = nn.Parameter(torch.randn(c, k, generator=g) * 0.5)
        self.b = nn.Parameter(torch.randn(c, generator=g) * 0.3) if bias else None
        self.width, self.act, self.state = width, act, state

    def forward(self, x, s0=None):
        y, S = torch.ops.truestar.causal_conv_state(x, s0 if self.state else None, self.w, self.b, self.width,
                                                    self.act)
        return y, S


CONV_CASES = [dict(), dict(state=True), dict(bias=False, act=""), dict(width=5), dict(width=5, state=True)]


def _conv_args(kw, t=7):
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2, 6, t, generator=g)
    if kw.get("state"):
        return (x, torch.randn(2, 6, kw.get("width", 3), generator=g))
    return (x,)


@pytest.mark.parametrize("opset", [17, 27])
@pytest.mark.parametrize("kw", CONV_CASES, ids=lambda k: "-".join(f"{a}{v}" for a, v in k.items()) or "plain")
def test_causal_conv_state_onnx(kw, opset):
    # integ-next m180: hyb-import's causal_conv_state op had no ONNX lowering (TS1412)
    if opset == 27 and not _can(27):
        pytest.skip("needs onnx >= 1.22 and onnxruntime >= 1.32 (opset 27)")
    m = ConvState(**kw).eval()
    r = export_to(m, _conv_args(kw), None, to="onnx", opset=opset, dynamic_dims={"x": {2: ("T", 2, 64)}})
    assert r.status in ("verified", "runtime_only") and all(c["passed"] for c in r.checks)
    names = {c["name"] for c in r.checks}
    assert "batch7" in names and any(n_.startswith("T") and n_ != "T7" for n_ in names)   # a second T
    fused = opset == 27 and kw.get("width", 3) == 3   # ONNX's op keeps k - 1 = 3 steps of state
    assert r.used["structure_ops"] == ({"CausalConvWithState": 1} if fused else {})
    assert _worst(r) < 1e-5
    if r.conversion["error"] is not None:
        assert r.conversion["error"] < 1e-12 and r.status == "verified"


@pytest.mark.skipif(not _can(27), reason="needs opset 27")
def test_causal_conv_state_planted_error_is_refused(monkeypatch):
    # a weight off by 1e-6 relative (a lowering bug; the file's measured float64 error is below
    # 1e-12) must fail the float64 check of the file
    real = onnx_writer._G.node

    def node(self, op, ins, out=None, outs=None, domain="", **attrs):
        if op == "CausalConvWithState":
            ins = [ins[0], real(self, "Mul", [ins[1], self.const("plant", np.float32(1 + 1e-6))])] + list(ins[2:])
        return real(self, op, ins, out, outs, domain, **attrs)
    monkeypatch.setattr(onnx_writer._G, "node", node)
    m = ConvState().eval()
    with pytest.raises(DeployError) as e:
        export_to(m, _conv_args({}), None, to="onnx", opset=27)
    assert e.value.code == "TS1418"


def test_causal_conv64_matches_truestar_reference():
    # the float64 CausalConvWithState rule (written from the ONNX spec; onnx's own reference takes
    # SiLU in float32) against Truestar's float64 definition
    from truestar.conform.onnx_ref64 import _causal_conv64
    from truestar.linattn.conv_state import reference

    g = torch.Generator().manual_seed(2)
    x, s0 = torch.randn(2, 5, 9, generator=g, dtype=torch.float64), torch.randn(2, 5, 3, generator=g, dtype=torch.float64)
    w, b = torch.randn(5, 4, generator=g, dtype=torch.float64), torch.randn(5, generator=g, dtype=torch.float64)
    for act in ("", "silu"):
        for st in (None, s0):
            y, S = reference(x, st, w, b, 3, act)
            y2, S2 = _causal_conv64(x.numpy(), w.numpy().reshape(5, 1, 4), b.numpy(),
                                    None if st is None else st.numpy(), "silu" if act else "none")
            assert np.abs(y2 - y.numpy()).max() < 1e-13 and np.abs(S2 - S.numpy()).max() == 0


@pytest.mark.skipif(not HAS_LITERT, reason="ai-edge-litert is not installed")
@pytest.mark.parametrize("kw", CONV_CASES, ids=lambda k: "-".join(f"{a}{v}" for a, v in k.items()) or "plain")
def test_causal_conv_state_litert(kw):
    m = ConvState(**kw).eval()
    r = export_to(m, _conv_args(kw), None, to="litert")
    assert r.status == "verified" and r.conversion["passed"] and r.conversion["error"] < 1e-7 and _worst(r) < 1e-5


def test_onnx_spec_rule_matches_truestar_recurrence():
    # the float64 LinearAttention the meaning check uses (written from the ONNX spec) against the
    # IR's own float64 recurrence, every update rule and both decay layouts
    from truestar.conform.onnx_ref64 import _linear_attention64
    from truestar.linattn.reference import recurrent

    g = torch.Generator().manual_seed(3)
    B, T, H, dk, dv = 2, 5, 3, 4, 6
    q, k = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64), torch.randn(B, T, H, dk, generator=g, dtype=torch.float64)
    v = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64)
    s0 = torch.randn(B, H, dk, dv, generator=g, dtype=torch.float64)
    pk = lambda x: x.reshape(B, T, -1).numpy()  # noqa: E731
    for gshape in ((B, T, H), (B, T, H, dk)):
        gg = -torch.rand(*gshape, generator=g, dtype=torch.float64)
        for rule, gated, onnx_rule in (("add", False, "linear"), ("add", True, "gated"), ("delta", False, "delta"),
                                       ("delta", True, "gated_delta")):
            o, S = recurrent(q, k, v, gg if gated else None, beta if rule == "delta" else None, rule=rule, scale=0.7,
                             initial_state=s0)
            o2, S2 = _linear_attention64(pk(q), pk(k), pk(v), s0.numpy(), pk(gg) if gated else None,
                                         beta.numpy() if rule == "delta" else None, q_num_heads=H, kv_num_heads=H,
                                         scale=0.7, update_rule=onnx_rule)
            assert np.abs(o2 - pk(o)).max() < 1e-12 and np.abs(S2 - S.numpy()).max() < 1e-12


@pytest.mark.skipif(not _can(27), reason="needs opset 27")
def test_planted_linear_attention_error_is_refused(monkeypatch):
    # a lowering bug at 10x the measured rounding (scale off by 1e-6; measured file float64 error
    # 4e-9 to 9e-9, runtime 7e-8 to 2.3e-7) must not pass the float64 check of the file
    real = onnx_writer._G.node

    def node(self, op, ins, out=None, outs=None, domain="", **attrs):
        if op == "LinearAttention":
            attrs["scale"] = attrs["scale"] * (1 + 1e-6)
        return real(self, op, ins, out, outs, domain, **attrs)
    monkeypatch.setattr(onnx_writer._G, "node", node)
    m, args = linattn(rule="delta")
    with pytest.raises(DeployError) as e:
        export_to(m, args, None, to="onnx", opset=27, dynamic_dims={"x": {1: ("T", 2, 64)}})
    assert e.value.code == "TS1418"


def test_file_without_float64_meaning_is_runtime_only_not_verified(monkeypatch):
    # an evaluator with no float64 rule for an op of the file (planted: the rule lookup
    # raises for the file's Scan) left only the runtime run as evidence, and 0.3 called that verified
    from truestar.conform import onnx_ref64

    def no_rule(model):
        raise NotImplementedError("no float64 rule for Scan in this evaluator")
    monkeypatch.setattr(onnx_ref64, "new_ops", no_rule)
    m, args = linattn(rule="delta")
    r = export_to(m, args, None, to="onnx", opset=17)
    assert r.status == "runtime_only" and all(c["passed"] for c in r.checks)
    assert r.conversion["error"] is None and "no float64 rule for Scan" in r.conversion["reason"]
    assert "TS1786" in r.codes and "TS1410" not in r.codes
    assert "runtime only" in r.to_text()
    import tempfile
    with tempfile.TemporaryDirectory() as d:   # written, and its evidence file does not say verified
        import json
        w = export_to(m, args, os.path.join(d, "m.onnx"), to="onnx", opset=17)
        ev = json.load(open(os.path.join(d, "m.onnx") + D.EVIDENCE_SUFFIX, encoding="utf-8"))
        assert w.written and ev["verified"] is False and ev["status"] == "runtime_only"
    monkeypatch.undo()
    r = export_to(m, args, None, to="onnx", opset=17)   # onnx < 1.22 cannot evaluate the Scan for real
    assert r.status == ("verified" if r.conversion["error"] is not None else "runtime_only")


def test_opset_unavailable_is_refused_and_auto_falls_back(monkeypatch):
    monkeypatch.setattr(D, "ort_max_opset", lambda: 17)
    m, args = linattn(rule="delta")
    with pytest.raises(DeployError) as e:
        export_to(m, args, None, to="onnx", opset=23)
    assert e.value.code == "TS1781"
    r = export_to(m, args, None, to="onnx")
    assert r.status == ("verified" if r.conversion["error"] is not None else "runtime_only")
    assert r.used["opset"] == 17 and r.used["structure_ops"] == {"Scan": 1}
    assert any(n.startswith("TS1780") for n in r.notes)


@pytest.mark.skipif(not _can(23), reason="needs opset 23")
def test_runtime_failure_of_a_structure_op_falls_back_to_the_decomposition(monkeypatch):
    # an Attention kernel that computes something else (planted: a wrong scale on the op) fails
    # the check; the same opset with the exact decomposition is written instead, with TS1780
    real = onnx_writer._G.node

    def node(self, op, ins, out=None, outs=None, domain="", **attrs):
        if op == "Attention":
            attrs["scale"] = attrs["scale"] * 1.5
        return real(self, op, ins, out, outs, domain, **attrs)
    monkeypatch.setattr(onnx_writer._G, "node", node)
    fn, args = native_llama()
    r = export_to(fn, args, None, to="onnx", weights=["p"])
    assert r.status == "verified" and "Attention" not in r.used["structure_ops"]
    assert any("structure ops failed" in n for n in r.notes)


def test_symbol_without_second_size_is_named():
    fn, args = native_llama()
    r = export_to(fn, args, None, to="onnx", weights=["p"], opset=17, sizes={"T": None})
    assert r.status == "verified" and "T9" not in {c["name"] for c in r.checks}
    assert any(n.startswith("TS1782") and "T (" in n for n in r.notes)


# ----------------------------------------------------------------------------- LiteRT

@pytest.mark.skipif(not HAS_LITERT, reason="ai-edge-litert is not installed")
@pytest.mark.parametrize("kw", CASES, ids=lambda k: "-".join(f"{a}" for a in k.values()))
def test_linear_attention_litert(kw):
    from truestar.conform.tflite_graph import TfliteGraph

    m, args = linattn(**kw)
    r = export_to(m, args, None, to="litert")
    assert r.status == "verified" and all(c["passed"] for c in r.checks)
    assert r.conversion["passed"] and r.conversion["error"] < 1e-7 and _worst(r) < 1e-5
    # one WHILE over time (its condition and body are subgraphs 1 and 2), checked in float64
    g = TfliteGraph(r.data)
    assert [op.name for op in g.ops].count("WHILE") == 1 and "PACK" not in {op.name for op in g.ops}
    assert len(g.model.subgraphs) == 3
    u = export_to(m, args, None, to="litert", recurrence="unroll")
    assert "WHILE" not in {op.name for op in TfliteGraph(u.data).ops}
    # the same float32 operations in the same order: the same errors, check for check
    assert [o["rel_err"] for c in r.checks for o in c["outputs"]] == [o["rel_err"] for c in u.checks for o in c["outputs"]]


class LinAttnOnly(nn.Module):
    """Only the recurrence: every byte of the file that is not input or output metadata is the
    linear attention lowering."""

    def forward(self, q, k, v, g, beta):
        return torch.ops.truestar.linear_attention(q, k, v, g, beta, "delta", 0.25)


def _la_inputs(t):
    gen = torch.Generator().manual_seed(t)
    q, k = torch.randn(2, t, 2, 4, generator=gen), torch.randn(2, t, 2, 4, generator=gen)
    v = torch.randn(2, t, 2, 3, generator=gen)
    return q, k, v, -torch.rand(2, t, 2, generator=gen), torch.rand(2, t, 2, generator=gen)


@pytest.mark.skipif(not HAS_LITERT, reason="ai-edge-litert is not installed")
def test_litert_loop_file_size_does_not_grow_with_T():
    sizes = {}
    for rec in ("loop", "unroll"):
        for t in (4, 32):
            r = export_to(LinAttnOnly(), _la_inputs(t), None, to="litert", recurrence=rec)
            assert r.status == "verified" and r.conversion["error"] < 1e-7
            sizes[rec, t] = len(r.data)
    assert sizes["loop", 4] == sizes["loop", 32]
    assert sizes["unroll", 32] > 4 * sizes["unroll", 4] // 2   # the unrolled file grows with T


@pytest.mark.skipif(not HAS_LITERT, reason="ai-edge-litert is not installed")
def test_litert_loop_planted_error_is_refused(monkeypatch):
    # the loop body's readout scale off by 1e-6 (10x to 100x the measured file float64 error of
    # 3e-9 to 1.6e-8) must fail the float64 check of the file
    from truestar.export.deploy import tflite_writer as TW

    real = TW._W.tensor

    def tensor(self, name, shape, dtype=np.float32, data=None):
        if name.endswith("/body/scale") and data is not None:
            data = np.asarray(data, np.float32) * np.float32(1 + 1e-6)
        return real(self, name, shape, dtype, data)
    monkeypatch.setattr(TW._W, "tensor", tensor)
    m, args = linattn(rule="delta")
    with pytest.raises(DeployError) as e:
        export_to(m, args, None, to="litert")
    assert e.value.code == "TS1418"


def test_recurrence_is_a_litert_setting():
    m, args = linattn(rule="delta")
    with pytest.raises(DeployError) as e:
        export_to(m, args, None, to="onnx", recurrence="unroll")
    assert e.value.code == "TS1419"


@pytest.mark.skipif(not HAS_LITERT, reason="ai-edge-litert is not installed")
def test_native_llama_litert():
    fn, args = native_llama()
    r = export_to(fn, args, None, to="litert", weights=["p"])
    assert r.status == "verified" and r.conversion["passed"] and _worst(r) < 1e-5
    assert any("fixed at the example's sizes" in n for n in r.notes)
    # the grouped query head repeat is a GATHER, not the 5-D BROADCAST_TO a Galaxy S24 NPU gets wrong
    from truestar.conform.tflite_graph import TfliteGraph
    g = TfliteGraph(r.data)
    assert "BROADCAST_TO" not in {op.name for op in g.ops}
    assert max(len(g.shape(t)) for op in g.ops for t in op.outputs) <= 4
    # token ids are int32 in the file (the index type phone NPU delegates gather with)
    assert g.dtype(g.inputs[0]) == np.int32 and r.example["inputs"][0].dtype == np.int32
    assert all(g.dtype(op.inputs[1]) == np.int32 for op in g.ops if op.name == "GATHER")


def test_int32_ids_only_where_ids_are_indices():
    from truestar.export.deploy.lower import Lowered
    from truestar.export.deploy.tflite_writer import int32_ids

    class Arith(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Embedding(10, 4)

        def forward(self, ids):
            return self.e(ids) * (ids.unsqueeze(-1) + 1).float()   # ids also used as numbers
    from truestar.export.deploy.lower import prepare
    from truestar.export.exporter import export
    ids = torch.randint(0, 10, (2, 5), generator=torch.Generator().manual_seed(0))
    low = prepare(export(Arith().eval(), (ids,), None, dynamic_batch=False).program)
    assert isinstance(low, Lowered) and int32_ids(low) == set()


# ----------------------------------------------------------------------------- device verdicts

def test_device_bar_and_planted_error():
    from truestar.export.deploy.device import DeviceRun, judge, read_profile, unit_bar

    g = np.random.default_rng(0)
    ref = g.standard_normal((2, 6, 32))
    fp16 = ref.astype(np.float16).astype(np.float64)     # what a float16 NPU path rounds to
    assert judge(DeviceRun("S24", "npu"), [fp16], [ref]).passed

    def off_by(rel):
        noise = g.standard_normal(ref.shape)
        return ref + noise / np.linalg.norm(noise) * np.linalg.norm(ref) * rel
    # measured 2026-11-30 on the Galaxy S24 NPU (Hexagon v75), gdn_block, job jgdymk06g: rel 1.45e-3
    measured = 1.45e-3
    assert judge(DeviceRun("S24", "npu"), [off_by(measured)], [ref]).passed
    run = judge(DeviceRun("S24", "npu"), [off_by(10 * measured)], [ref])   # a planted error at 10x
    assert not run.passed and "TS1783" in run.codes
    # measured 2026-12-01, HF Llama with int32 token ids, job j571167l5: rel 1.06e-3, all 116
    # layers on the NPU (the embedding GATHER too): TS1785; the same error at 10x is refused
    measured = 1.06e-3
    npu_only = {"execution_detail": [{"name": "emb", "type": "GATHER", "compute_unit": "NPU"}], "execution_summary": {}}
    ok = read_profile(judge(DeviceRun("S24", "npu"), [off_by(measured)], [ref]), npu_only)
    assert ok.codes == ["TS1785"] and ok.got and ok.got[0].shape == ref.shape
    assert "TS1783" in judge(DeviceRun("S24", "npu"), [off_by(10 * measured)], [ref]).codes
    assert "got" not in ok.as_dict()
    assert unit_bar("cpu") < unit_bar("npu")
    assert not judge(DeviceRun("S24", "cpu"), [fp16], [ref]).passed   # float16 is not a float32 CPU result
    prof = {"execution_detail": [{"name": "a", "type": "FULLY_CONNECTED", "compute_unit": "NPU"},
                                 {"name": "b", "type": "PACK", "compute_unit": "CPU"}], "execution_summary": {}}
    run = read_profile(judge(DeviceRun("S24", "npu"), [fp16], [ref]), prof)
    assert run.codes == ["TS1784"] and run.layer_units == {"NPU": 1, "CPU": 1}
