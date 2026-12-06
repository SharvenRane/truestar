"""NaN and Inf provenance (docs/DEBUGGER.md): a bit per op in the recording saying whether the op
made a NaN or an Inf from finite inputs, followed forward so `truestar diff` and `truestar
splice` name the op where a non finite output began, and never one whose NaN is masked away."""

import json

import pytest

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import truestar.recdiff as R
from truestar.cli import main
from truestar.recdiff import diff as D
from truestar.recdiff.provenance import NonfiniteWatch, describe, origin_kind


class ISRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        y = self.fc(x)
        return y * torch.rsqrt(1.0 + y * y)


class Chain(nn.Module):
    def __init__(self, n=16, loud=9, width=16):
        super().__init__()
        self.layers = nn.ModuleList([ISRU(width) for _ in range(n)])
        with torch.no_grad():
            for layer in self.layers:
                nn.init.normal_(layer.fc.weight, std=2.0 / width ** 0.5)
            self.layers[loud].fc.weight.mul_(100.0)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x.sum(-1)


def chain():
    torch.manual_seed(0)
    return Chain().eval()


def inputs():
    torch.manual_seed(1)
    return torch.randn(8, 16)


class NanRsqrt(TorchDispatchMode):
    """An injected NaN source: float32 rsqrt returns NaN for arguments at or above 1024."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.rsqrt.default and args[0].dtype == torch.float32:
            out = torch.where(args[0] >= 1024.0, torch.full_like(out, float("nan")), out)
        return out


def test_record_names_the_injected_nan_source():
    with NanRsqrt():
        rec = R.record(chain(), inputs())
    nf = rec.nonfinite
    assert nf["output_nonfinite"] is True
    o = nf["named_origin"]
    assert o["op"] == "aten.rsqrt.default" and o["module"] == "layers.9#0", o
    assert o["kind"] == "nan" and not o["constant"] and o["nan"] > 0
    # every later op carries the NaN on, yet only the rsqrt has its bit set
    assert [x["op"] for x in nf["origins"]] == ["aten.rsqrt.default"]
    assert "aten.rsqrt.default under layers.9#0" in describe(nf)


def test_a_clean_run_has_no_origin():
    rec = R.record(chain(), inputs())
    assert rec.nonfinite["output_nonfinite"] is False and rec.nonfinite["origins"] == []
    assert rec.nonfinite["ops_checked"] > 16
    assert describe(rec.nonfinite) is None


def test_traced_ops_carry_the_bit():
    with NanRsqrt():
        rec = R.record(chain(), inputs(), ops="all")
    marked = [(o["name"], o["path"][-1]) for o in rec.ops if o["nonfinite_origin"]]
    assert marked == [("aten.rsqrt.default", "layers.9#0")]
    assert all(o["nonfinite_origin"] in (None, "nan") for o in rec.ops)


class Masked(nn.Module):
    """sqrt of negatives masked by where: a NaN that never reaches the output."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def forward(self, x):
        y = self.fc(x)
        return torch.where(y > 0, torch.sqrt(y), torch.zeros_like(y))


def test_a_masked_nan_is_listed_but_never_blamed():
    torch.manual_seed(0)
    rec = R.record(Masked().eval(), torch.randn(6, 4))
    nf = rec.nonfinite
    assert [o["op"] for o in nf["origins"]] == ["aten.sqrt.default"]
    assert nf["output_nonfinite"] is False and nf["named_origin"] is None
    rep = D.diff_recordings(rec, rec)
    assert "TS2114" not in rep.codes


class Attention(nn.Module):
    """A -inf mask from masked_fill; a fully masked row makes softmax return NaN."""

    def forward(self, s, mask):
        return torch.softmax(s.masked_fill(mask, float("-inf")), -1)


def test_a_constant_infinity_is_marked_and_named_only_when_nothing_else_explains():
    s = torch.randn(3, 5)
    part = torch.zeros(3, 5, dtype=torch.bool)
    part[:, 3:] = True
    rec = R.record(Attention(), (s, part))
    assert rec.nonfinite["output_nonfinite"] is False
    assert rec.nonfinite["origins"][0]["constant"] is True
    full = part.clone()
    full[1] = True  # row 1 fully masked: softmax gives NaN
    rec = R.record(Attention(), (s, full))
    o = rec.nonfinite["named_origin"]
    assert rec.nonfinite["output_nonfinite"] is True
    assert o["op"] == "aten.masked_fill.Scalar" and o["constant"] is True


def test_an_in_place_op_is_an_origin_although_it_overwrites_its_input():
    class InPlace(nn.Module):
        def forward(self, x):
            y = x - 10.0
            return y.log_()

    m = InPlace()
    with NonfiniteWatch(m) as w:
        m(torch.rand(4))
    assert w.output_nonfinite is True
    assert w.summary()["named_origin"]["op"] == "aten.log_.default"


def test_nan_in_the_inputs_is_not_blamed_on_an_op():
    x = inputs()
    x[0, 0] = float("nan")
    rec = R.record(chain(), x)
    nf = rec.nonfinite
    assert nf["output_nonfinite"] is True and nf["origins"] == []
    assert nf["output_from_inputs"] is True and nf["named_origin"] is None
    assert "inputs" in describe(nf)


def test_origin_kind_reads_copies_taken_before_the_op():
    assert origin_kind((torch.tensor([1.0]),), {}, [torch.tensor([float("inf")])]) == "inf"
    assert origin_kind((torch.tensor([float("nan")]),), {}, [torch.tensor([float("nan")])]) is None
    assert origin_kind((torch.tensor([1.0]), float("-inf")), {},
                       [torch.tensor([float("-inf")])]) == "constant:inf"


def test_diff_replay_names_where_the_current_run_turns_nan():
    model = chain()
    rec = R.record(model, inputs())
    with NanRsqrt():
        rep = D.diff_replay(rec, model, exact=False)
    assert "TS2114" in rep.codes
    cur = rep.nonfinite["current"]["named_origin"]
    assert cur["op"] == "aten.rsqrt.default" and cur["module"] == "layers.9#0"
    assert rep.nonfinite["recorded"]["output_nonfinite"] is False
    assert "NaN/Inf origin, current run: aten.rsqrt.default under layers.9#0" in rep.to_text()
    doc = rep.to_agent()
    assert any(a["kind"] == "inspect_nonfinite_origin" for a in doc["next_actions"])
    json.dumps(doc, allow_nan=False)


def test_diff_of_two_recordings_names_the_origin():
    model = chain()
    a = R.record(model, inputs())
    with NanRsqrt():
        b = R.record(model, inputs())
    rep = D.diff_recordings(a, b)
    assert rep.nonfinite["current"]["named_origin"]["module"] == "layers.9#0"
    assert any(i.code == "TS2114" and "current run" in i.message for i in rep.issues)


def test_record_cli_reports_ts2114(tmp_path, capsys):
    model_py = tmp_path / "nan_model.py"
    model_py.write_text(
        "import torch\nfrom torch import nn\n"
        "class M(nn.Module):\n"
        "    def __init__(s):\n        super().__init__(); s.fc = nn.Linear(4, 4)\n"
        "    def forward(s, x):\n        return torch.log(s.fc(x) - 100.0)\n"
        "def get_model():\n    torch.manual_seed(0)\n    return M().eval()\n"
        "def get_inputs():\n    return torch.randn(2, 4)\n")
    out = tmp_path / "r.tsrec"
    assert main(["record", str(model_py), "-o", str(out), "--backend", "cpu",
                 "--format", "agent"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["codes"] == ["TS2114"]
    assert doc["recording"]["nonfinite"]["named_origin"]["op"] == "aten.log.default"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm GPU")
def test_gpu_recording_names_the_injected_nan_source():
    with NanRsqrt():
        rec = R.record(chain(), inputs(), device="cuda")
    o = rec.nonfinite["named_origin"]
    assert o["op"] == "aten.rsqrt.default" and o["module"] == "layers.9#0"


def test_op_counts_leave_out_the_tracer_and_the_watch():
    """own_ops counts the model's ops only: neither the op tracer's copies (counted before) nor
    the provenance watch's checks on the output."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    x = torch.randn(3, 4)
    plain = [c["own_ops"] for c in R.record(m, x).calls]
    traced = [c["own_ops"] for c in R.record(m, x, ops="all").calls]
    assert plain == traced == [2, 1, 2, 0]


# ----------------------------------------------------------------------------- backward pass


class SqrtBlock(nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        h = self.fc(x)
        return torch.sqrt(h.abs())  # BACKWARD_LINE: finite forward, an infinite slope at h == 0


class SqrtChain(nn.Module):
    def __init__(self, dead=1, n=3, width=4):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList([SqrtBlock(width) for _ in range(n)])
        self.head = nn.Linear(width, 1)
        with torch.no_grad():
            self.layers[dead].fc.weight.zero_()
            self.layers[dead].fc.bias.zero_()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _line(marker):
    import inspect

    src, start = inspect.getsourcelines(SqrtBlock)
    return next(start + i for i, ln in enumerate(src) if marker in ln)


def test_backward_origin_is_named_with_its_node_module_and_forward_line():
    from truestar.recdiff.provenance import describe_backward

    m = SqrtChain(dead=1)
    with NonfiniteWatch(m, backward=True) as w:
        m(torch.randn(2, 4)).sum().backward()
    s = w.summary()
    assert s["output_nonfinite"] is False and describe(s) is None   # the forward is finite
    bw = s["backward"]
    o = bw["named_origin"]
    # sqrt's backward divides by 2 * sqrt(0): the Inf is made there from finite values. The NaN
    # after it (sgn(0) * Inf in abs's backward) descends from it and is not an origin.
    assert bw["origins_total"] == 1 and o["node"] == "SqrtBackward0" and o["kind"] == "inf"
    assert o["op"] == "aten.div.Tensor" and o["module"] == "layers.1#0" and o["forward_op"] == "sqrt"
    assert o["source"] == f"test_debugger_provenance.py:{_line('BACKWARD_LINE')}"
    assert set(bw["grads_nonfinite"]) == {"layers.0.fc.weight", "layers.0.fc.bias",
                                          "layers.1.fc.weight", "layers.1.fc.bias"}
    line = describe_backward(s)
    assert "SqrtBackward0" in line and "under layers.1#0" in line and "first Inf" in line


def test_backward_without_forward_notes_still_names_the_node():
    m = SqrtChain(dead=2)
    with NonfiniteWatch(m) as w:
        m(torch.randn(2, 4)).sum().backward()
    o = w.summary()["backward"]["named_origin"]
    assert o["node"] == "SqrtBackward0" and o["module"] is None and o["forward_op"] is None


def test_clean_backward_has_no_origin_and_forward_ops_are_counted_apart():
    from truestar.recdiff.provenance import describe_backward

    m = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1))
    with NonfiniteWatch(m) as w:
        m(torch.randn(2, 4)).sum()
    fwd_ops = w.ops_checked
    with NonfiniteWatch(m, backward=True) as w:
        m(torch.randn(2, 4)).sum().backward()
    s = w.summary()
    # the forward ops, plus the seed backward() makes outside any node (ones_like)
    assert w.ops_checked == fwd_ops + 1 and s["backward"]["ops_checked"] > 0
    assert s["backward"]["named_origin"] is None and s["backward"]["grads_nonfinite"] == []
    assert describe_backward(s) is None


def test_masked_sqrt_gradient_names_the_forward_op_it_came_from():
    """where(x > 0, sqrt(x), 0): the output and the forward are finite where used, yet the
    gradient is NaN, because sqrt's backward reads sqrt(x) = NaN of the masked side."""
    from truestar.recdiff.provenance import describe_backward

    class Masked(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)

        def forward(self, x):
            h = self.fc(x)
            return torch.where(h > 0, torch.sqrt(h), torch.zeros_like(h)).sum()

    torch.manual_seed(1)
    m = Masked()
    with NonfiniteWatch(m, backward=True) as w:
        m(torch.randn(3, 4)).backward()
    s = w.summary()
    assert s["output_nonfinite"] is False
    bw = s["backward"]
    assert bw["named_origin"] is None and "fc.weight" in bw["grads_nonfinite"]
    assert bw["forward_origin"]["op"] == "aten.sqrt.default" and bw["forward_origin"]["module"] == "<model>#0"
    assert "forward op aten.sqrt.default" in describe_backward(s)


def test_anomaly_mode_names_a_later_node_than_the_backward_origin():
    """The baseline DEBUGGER.md compares with: detect_anomaly looks for NaN, so on the sqrt at
    zero it stops at the node that turned the Inf into NaN, after the node that made the Inf."""
    import warnings

    m = SqrtChain(dead=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError) as e, torch.autograd.detect_anomaly():
            m(torch.randn(2, 4)).sum().backward()
    head = str(e.value).splitlines()[0]
    assert "nan" in head and "SqrtBackward0" not in head
