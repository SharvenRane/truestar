"""Splice bisection (`truestar splice`, docs/DEBUGGER.md): run A's recorded layer outputs are
spliced into a run here to find the first layer whose own computation diverges, in
at most ceil(log2 L) + 4 replays, and a one op repro reproduces it.

The seeded fault is a broken float32 rsqrt (off by 1 + 2^-7 for arguments at or above 1024, as a
range reduction bug would be) that only the one loud layer of an L layer chain reaches. In
process it is truestar.testing.OpFault; across processes it is examples/splice_bad_build, a
sitecustomize every process with that PYTHONPATH loads.
"""

import json
import math
import os
import subprocess
import sys

import pytest
import torch
from torch import nn

import truestar.recdiff as R
from truestar.cli import main
from truestar.recdiff.splice import SpliceError, splice_bisect
from truestar.testing import OpFault

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
BAD_BUILD = os.path.join(ROOT, "examples", "splice_bad_build")


class ISRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        y = self.fc(x)
        return y * torch.rsqrt(1.0 + y * y)


class Chain(nn.Module):
    """L ISRU layers; the layers in `loud` see rsqrt arguments near 1e4, the rest below 100.
    `glue_at` puts a tanh in the parent's own code before that layer."""

    def __init__(self, n=24, loud=(13,), width=16, glue_at=None):
        super().__init__()
        self.layers = nn.ModuleList([ISRU(width) for _ in range(n)])
        self.head = nn.Linear(width, 4)
        self.glue_at = glue_at
        with torch.no_grad():
            for layer in self.layers:
                nn.init.normal_(layer.fc.weight, std=2.0 / width ** 0.5)
            for k in loud:
                self.layers[k].fc.weight.mul_(100.0)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if i == self.glue_at:
                x = torch.tanh(x)
            x = layer(x)
        return self.head(x)


def chain(n=24, loud=(13,), **kw):
    torch.manual_seed(0)
    return Chain(n, loud, **kw).eval()


def inputs(width=16):
    torch.manual_seed(1)
    return torch.randn(8, width)


def broken_rsqrt(amount=2.0 ** -7):
    """The seeded broken rsqrt: float32 arguments at or above 1024 are off by 1 + amount."""
    return OpFault("aten.rsqrt.default", "cpu", amount=amount, skip_float64=True,
                   when=lambda a, k: a[0].dtype == torch.float32 and bool((a[0] >= 1024).any()))


def expected(n):
    return math.ceil(math.log2(n)) + 4


@pytest.mark.parametrize("n,k", [(16, 7), (24, 13), (32, 1), (32, 30), (24, 23)])
def test_seeded_broken_rsqrt_is_found_in_the_expected_replays(n, k):
    model = chain(n, (k,))
    a = R.record(model, inputs())
    with broken_rsqrt() as fault:
        rep = splice_bisect(a, model, device="cpu")
    assert fault.hits > 0
    f = rep.first
    assert f.layer == f"layers.{k}" and f.kind == "layer", rep.to_text()
    assert rep.status == "divergent" and rep.exit_code() == 1
    # the bisection halves an interval of n splice points: floor or ceil of log2 n steps
    assert math.floor(math.log2(n)) + 4 <= rep.replays <= expected(n), rep.to_text()
    assert rep.layer_replays == 1
    assert rep.blamed_op is not None and rep.blamed_op.op == "aten.rsqrt.default"
    assert rep.codes == ["TS2110"]
    # every layer after k differs when nothing is spliced, yet none is blamed: they inherit
    assert len(rep.culprits) == 1


def test_culprit_at_the_first_layer_needs_one_replay_less():
    model = chain(16, (0,))
    a = R.record(model, inputs())
    with broken_rsqrt():
        rep = splice_bisect(a, model)
    assert rep.first.layer == "layers.0" and rep.first.kind == "layer"
    assert rep.replays <= expected(16) - 1  # nothing before layer 0 to look for


def test_a_matching_run_costs_one_replay():
    model = chain()
    a = R.record(model, inputs())
    rep = splice_bisect(a, model)
    assert rep.status == "match" and rep.exit_code() == 0 and rep.replays == 1
    assert rep.first is None and rep.codes == []


def test_two_culprits_are_both_named_and_the_first_is_the_earlier():
    model = chain(24, (5, 17))
    a = R.record(model, inputs())
    with broken_rsqrt():
        rep = splice_bisect(a, model)
    assert sorted(c.layer for c in rep.culprits) == ["layers.17", "layers.5"]
    assert rep.first.layer == "layers.5"
    # the second search observes layers.16's output: at most ceil(log2 17) + 2 more replays
    assert rep.replays <= expected(24) + math.ceil(math.log2(17)) + 2


def test_divergence_between_layers_is_glue_not_the_layer():
    model = chain(16, (), glue_at=9)
    a = R.record(model, inputs())
    with OpFault("aten.tanh.default", "cpu", amount=0.01, skip_float64=True):
        rep = splice_bisect(a, model)
    f = rep.first
    assert f.segment == 9 and f.kind == "glue" and f.after == "layers.8", rep.to_text()
    assert rep.status == "divergent_outside_layers" and rep.codes == ["TS2111"]
    assert rep.blamed_op is None and rep.op_repro_path is None


def test_divergence_in_the_head_is_named_as_the_head():
    model = chain(16, ())
    a = R.record(model, inputs())
    with OpFault("aten.addmm.default", "cpu", amount=0.01, skip_float64=True,
                 when=lambda a, k: a[2].shape[-1] == 4):
        rep = splice_bisect(a, model)
    f = rep.first
    assert f.kind == "head" and f.after == "layers.15", rep.to_text()
    assert rep.replays == 3  # unspliced, splice at the last layer, the last layer's output


def test_exact_mode_finds_a_change_the_noise_band_passes():
    model = chain(16, (6,))
    a = R.record(model, inputs())
    with broken_rsqrt(amount=2.0 ** -22):
        loose = splice_bisect(a, model)
        exact = splice_bisect(a, model, exact=True)
    assert loose.status == "match"
    assert exact.first.layer == "layers.6" and exact.first.kind == "layer"
    assert exact.replays <= expected(16)


def test_run_b_recording_is_checked_against_the_replay():
    model = chain()
    a = R.record(model, inputs())
    with broken_rsqrt():
        b = R.record(model, inputs())
        same = splice_bisect(a, model, b=b)
    assert "TS2112" not in same.codes and same.first.layer == "layers.13"
    elsewhere = splice_bisect(a, model, b=b)  # run B's broken kernel is not here
    assert "TS2112" in elsewhere.codes and elsewhere.status == "match"


def test_an_outputs_only_reference_brackets_the_segment():
    model = chain(16, (6,))
    a = R.record(model, inputs(), outputs_only=True)
    with broken_rsqrt():
        rep = splice_bisect(a, model)
    assert rep.first.segment == 6 and rep.first.kind == "segment"
    assert rep.layer_replays == 0


def test_splice_reports_where_the_replayed_run_turns_nan():
    model = chain(16, (9,))
    a = R.record(model, inputs())
    nan = OpFault("aten.rsqrt.default", "cpu", amount=float("nan"), skip_float64=True,
                  when=lambda a, k: a[0].dtype == torch.float32 and bool((a[0] >= 1024).any()))
    with nan:
        rep = splice_bisect(a, model)
    assert rep.first.layer == "layers.9"
    assert rep.nonfinite["replayed"]["named_origin"]["module"] == "layers.9#0"
    assert rep.nonfinite["reference"]["output_nonfinite"] is False
    assert "NaN/Inf origin, run B" in rep.to_text()


def test_bad_layer_names_are_refused():
    model = chain(16)
    a = R.record(model, inputs())
    with pytest.raises(SpliceError) as e:
        splice_bisect(a, model, layers="blocks")
    assert e.value.code == "TS2113"
    with pytest.raises(SpliceError) as e:
        splice_bisect(a, model, layers="layers.3")
    assert e.value.code == "TS2113"
    rep = splice_bisect(a, model, layers=",".join(f"layers.{i}" for i in range(0, 16, 2)))
    assert rep.layers == [f"layers.{i}" for i in range(0, 16, 2)]


def test_cli_refusal_is_one_agent_document(tmp_path, capsys):
    model_py = tmp_path / "m.py"
    model_py.write_text(MODEL_FILE)
    rec = tmp_path / "a.tsrec"
    assert main(["record", str(model_py), "-o", str(rec), "--backend", "cpu"]) == 0
    capsys.readouterr()
    assert main(["splice", str(rec), "--layers", "nope", "--format", "agent"]) == 2
    doc = json.loads(capsys.readouterr().out)
    assert doc["command"] == "splice" and doc["codes"] == ["TS2113"]


MODEL_FILE = '''
import torch
from torch import nn
class L(nn.Module):
    def __init__(s):
        super().__init__(); s.fc = nn.Linear(8, 8)
    def forward(s, x):
        return torch.relu(s.fc(x))
def get_model():
    torch.manual_seed(0)
    return nn.Sequential(*[L() for _ in range(4)]).eval()
def get_inputs():
    torch.manual_seed(1)
    return torch.randn(2, 8)
'''


def test_one_op_repro_reproduces_in_the_bad_build_and_passes_the_control(tmp_path):
    model = chain()
    a = R.record(model, inputs())
    with broken_rsqrt():
        rep = splice_bisect(a, model, repro_dir=str(tmp_path / "repro"))
    script = rep.op_repro_path
    assert script and os.path.isfile(script)
    assert os.path.isfile(os.path.join(os.path.dirname(script), "op_inputs.pt"))
    env = dict(os.environ, PYTHONPATH=BAD_BUILD)
    bad = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True,
                         timeout=120)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "REPRODUCED" in bad.stdout and "aten.rsqrt.default" in bad.stdout
    env.pop("PYTHONPATH")
    good = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True,
                          timeout=120)
    assert good.returncode == 0, good.stdout + good.stderr
    good_cpu = subprocess.run([sys.executable, script, "cpu"], env=env, capture_output=True,
                              text=True, timeout=120)
    assert good_cpu.returncode == 0


def test_exact_mode_drills_by_bits_and_the_repro_checks_run_a_bits(tmp_path):
    model = chain(16, (6,))
    a = R.record(model, inputs(), ops=["layers.6"])
    with broken_rsqrt(amount=2.0 ** -22):
        rep = splice_bisect(a, model, exact=True, repro_dir=str(tmp_path / "repro"))
    assert rep.first.layer == "layers.6"
    op = rep.blamed_op
    assert op is not None and op.op == "aten.rsqrt.default" and op.source == "recorded_trace"
    payload = torch.load(os.path.join(os.path.dirname(rep.op_repro_path), "op_inputs.pt"),
                         weights_only=True)
    assert "run_a" in payload
    good = subprocess.run([sys.executable, rep.op_repro_path], capture_output=True, text=True,
                          timeout=120, env={k: v for k, v in os.environ.items()
                                            if k != "PYTHONPATH"})
    assert good.returncode == 0 and "bits equal to run A" in good.stdout, good.stdout


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm GPU")


@needs_cuda
def test_gpu_recording_spliced_into_a_cpu_run_with_a_broken_cpu_rsqrt():
    model = chain()
    a = R.record(model, inputs(), device="cuda")
    with broken_rsqrt():
        rep = splice_bisect(a, model, device="cpu")
    assert rep.first.layer == "layers.13" and rep.first.kind == "layer"
    assert rep.replays <= expected(24)


@needs_cuda
def test_cpu_recording_spliced_into_a_gpu_run_with_a_broken_gpu_rsqrt(tmp_path):
    model = chain()
    a = R.record(model, inputs(), device="cpu")
    clean = splice_bisect(a, model, device="cuda")
    assert clean.status == "match", clean.to_text()  # CUDA against CPU: within the noise band
    fault = OpFault("aten.rsqrt.default", "cuda", amount=2.0 ** -7,
                    when=lambda a, k: bool((a[0] >= 1024).any()))
    with fault:
        rep = splice_bisect(a, model, device="cuda", repro_dir=str(tmp_path / "repro"))
    assert rep.first.layer == "layers.13" and rep.blamed_op.op == "aten.rsqrt.default"
    assert rep.replays <= expected(24)
