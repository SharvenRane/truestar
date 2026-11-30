"""Three checker gaps found by hand adjudication of the held out sets (docs/KERNEL_CHECK.md, sixth
round): the output dtype was not checked (TS208), BatchNorm tasks ran in eval mode only (train
mode and the running statistics, TS209), and no value family moved the outputs of a LogSumExp
into the range where a tanh GELU and an erf GELU differ (driven outputs). The held out tasks are
the real KernelBench problem files; the candidates are CPU stand ins that compute what the held
out kernels' sources compute."""

import glob
import os
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from truestar import kernelcheck as K
from truestar.kernelcheck import check_kernel, load_pair

HERE = os.path.dirname(os.path.abspath(__file__))
PROBLEMS = os.path.join(HERE, "data", "heldout", "kernelbench", "problems")
FAST = dict(shapes=False, strides=False, symbolic=False, drill_ops=False, degeneracy=False)


def _problem(level, number):
    (path,) = glob.glob(os.path.join(PROBLEMS, f"level{level}", f"{number}_*.py"))
    return path


def _cand(tmp_path, text, name="cand"):
    p = tmp_path / f"{name}.py"
    p.write_text("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n" + text,
                 encoding="utf-8")
    return str(p)


def _check(ref_path, cand_path, mode=None, **kw):
    extra = {} if mode is None else {"mode": mode}  # (the old checker has no mode: eval only)
    reference, candidate, inputs, _dts, dev = load_pair(ref_path, cand_path, "cpu", **extra)
    return check_kernel(reference, candidate, inputs, device=dev, **dict(FAST, **kw))


def _codes(rep):
    return [v.code for v in rep.variants if v.status == "divergent"]


# ----------------------------------------------------------------------------- (1) output dtype


def test_argmin_returning_int32_fails_the_int64_task(tmp_path):
    """KB level 1 task 52 (KB-L1-openai-o1-52): right indices, int32 where the task is int64."""
    cand = _cand(tmp_path, """
class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.argmin(x, dim=self.dim).to(torch.int32)
""")
    rep = _check(_problem(1, 52), cand, families=False)
    assert rep.status == "divergent" and rep.codes == ["TS208"], rep.to_text()
    assert "int32 where the task returns int64" in rep.first_failure.message
    good = _cand(tmp_path, """
class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.argmin(x, dim=self.dim)
""", "good")
    assert _check(_problem(1, 52), good, families=False).status == "ok"


@pytest.mark.parametrize("cast,want", [("half", "float16"), ("double", "float64"),
                                       ("bfloat16", "bfloat16")])
def test_floating_output_of_another_dtype_fails(cast, want):
    """A float16 output used to lower the derived bound to float16's (`like=out`), so a half
    precision result passed a float32 task; a float64 output passed too."""
    x = torch.randn(64, 48, generator=torch.Generator().manual_seed(3))

    def ref(a):
        return torch.tanh(a) * 3.0

    rep = check_kernel(ref, lambda a: getattr(ref(a), cast)(), (x,), **FAST)
    assert rep.status == "divergent" and set(_codes(rep)) == {"TS208"}, rep.to_text()
    assert f"{want} where the task returns float32" in rep.first_failure.message
    assert check_kernel(ref, lambda a: ref(a), (x,), **FAST).status == "ok"


def test_dtype_follows_the_inputs_on_dtype_variants_and_bool_and_many_outputs():
    x = torch.randn(40, 24, generator=torch.Generator().manual_seed(4))

    def ref(a):
        return a * 2.0, a > 0, a.argmax(1)

    rep = check_kernel(ref, lambda a: ref(a), (x,), dtypes=[torch.float64, torch.float16], **FAST)
    assert rep.status == "ok", rep.to_text()
    bad = check_kernel(ref, lambda a: (a * 2.0, (a > 0).to(torch.uint8), a.argmax(1)), (x,),
                       families=False, **{k: v for k, v in FAST.items()})
    assert bad.codes == ["TS208"] and "output 1 is uint8 where the task returns bool" in \
        bad.first_failure.message


def test_integer_dtype_is_checked_when_the_reference_does_not_run_in_the_input_dtype():
    """A float32 module on a float16 dtype variant: no native run, the float64 run still fixes
    the integer outputs."""
    torch.manual_seed(0)
    lin = nn.Linear(12, 7).eval()

    class Ref(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = lin

        def forward(self, a):
            return self.lin(a).argmax(1)

    x = torch.randn(9, 12)
    outs = [torch.zeros(9, dtype=torch.int32)]
    assert K._task_dtypes(Ref(), (x.half(),), {}) is None
    assert "int32 where the task returns int64" in K._dtype_mismatch(
        outs, None, [torch.zeros(9, dtype=torch.int64)])
    assert K._dtype_mismatch([torch.zeros(9, dtype=torch.float16)], None,
                             [torch.zeros(9, dtype=torch.float64)]) == ""


def test_shape_must_be_equal_not_broadcastable():
    x = torch.randn(16, 8)
    rep = check_kernel(lambda a: a.sum(1), lambda a: a.sum(1, keepdim=True), (x,),
                       families=False, **{k: v for k, v in FAST.items()})
    assert rep.status == "divergent" and "shape" in rep.first_failure.message


# ----------------------------------------------------------------------------- (2) BatchNorm

FOLDED_97 = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,),
                 divide_value=1.0):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.divide_value = divide_value

    def forward(self, x):
        x = self.matmul(x)
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        shift = self.bn.bias - self.bn.weight * self.bn.running_mean * scale / self.bn.weight
        x = (x * scale + shift + self.bias) / self.divide_value
        return x * torch.sigmoid(x)
"""

FOLDED_73 = """
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv(x)
        b = self.bn
        inv = torch.rsqrt(b.running_var + b.eps).view(1, -1, 1, 1)
        x = (x - b.running_mean.view(1, -1, 1, 1)) * inv * b.weight.view(1, -1, 1, 1) \\
            + b.bias.view(1, -1, 1, 1)
        return x * self.scaling_factor
"""


@pytest.mark.parametrize("number,text", [(97, FOLDED_97), (73, FOLDED_73)])
def test_batchnorm_folded_from_running_statistics_fails_the_train_mode_task(tmp_path, number,
                                                                            text):
    """KB level 2 tasks 97 and 73 (KB-L2-deepseek-r1-97, KB-L2-openai-o1-73): the kernels fold the
    running statistics, right in eval mode and wrong in the mode KernelBench runs the task in."""
    cand = _cand(tmp_path, text)
    rep = _check(_problem(2, number), cand, families=False)
    assert rep.status == "divergent" and rep.first_failure.code == "TS200", rep.to_text()
    assert rep.first_failure.worst_ratio > 100
    assert any("BatchNorm in train mode" in n for n in rep.notes)
    # the earlier behaviour, now an explicit choice: in eval mode the folded kernel is right
    assert _check(_problem(2, number), cand, mode="eval", families=False).status == "ok"


def test_train_mode_batchnorm_kernel_passes_and_its_running_statistics_are_checked(tmp_path):
    ref = _problem(2, 97)
    own = _cand(tmp_path, """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,),
                 divide_value=1.0):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.divide_value = divide_value
        self.update = UPDATE

    def forward(self, x):
        x = self.matmul(x)
        b = self.bn
        if self.training:
            mean = x.mean(0)
            var = (x - mean).pow(2).mean(0)
            n = x.shape[0]
            if self.update == "right":
                b.running_mean.mul_(1 - b.momentum).add_(b.momentum * mean)
                b.running_var.mul_(1 - b.momentum).add_(b.momentum * var * n / (n - 1))
            elif self.update == "biased":
                b.running_mean.mul_(1 - b.momentum).add_(b.momentum * mean)
                b.running_var.mul_(1 - b.momentum).add_(b.momentum * var)
        else:
            mean, var = b.running_mean, b.running_var
        x = (x - mean) * torch.rsqrt(var + b.eps) * b.weight + b.bias
        x = (x + self.bias) / self.divide_value
        return x * torch.sigmoid(x)
""")
    text = open(own, encoding="utf-8").read()
    reports = {}
    for how in ("right", "none", "biased"):
        p = tmp_path / f"own_{how}.py"
        p.write_text(text.replace("UPDATE", repr(how)), encoding="utf-8")
        reports[how] = _check(ref, str(p), families=False)
    assert reports["right"].status == "ok", reports["right"].to_text()
    assert any("running statistics the call leaves are checked" in n
               for n in reports["right"].notes)
    for how, name in (("none", "bn.running_mean"), ("biased", "bn.running_var")):
        rep = reports[how]
        assert rep.status == "divergent" and rep.codes == ["TS209"], rep.to_text()
        assert name in rep.first_failure.message


def test_reference_as_its_own_candidate_passes_in_train_mode_and_state_is_put_back():
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self, momentum):
            super().__init__()
            self.conv = nn.Conv2d(3, 6, 3)
            self.bn = nn.BatchNorm2d(6, momentum=momentum)
            self.drop = nn.Dropout(0.5)
            self.head = nn.BatchNorm2d(6, affine=False)

        def forward(self, x):
            return self.head(self.drop(torch.relu(self.bn(self.conv(x)))))

    x = torch.randn(8, 3, 12, 12)
    for momentum in (0.1, None):
        ref, cand = Net(momentum), Net(momentum)
        cand.load_state_dict(ref.state_dict())
        assert K.task_modes(ref, cand, (x,)) == "train"
        assert ref.bn.training and cand.training and not cand.drop.training
        before = {k: v.clone() for k, v in cand.state_dict().items()}
        rep = check_kernel(ref, cand, (x,), **dict(FAST, shapes=True, strides=True))
        assert rep.status == "ok", rep.to_text()
        assert all(torch.equal(v, before[k]) for k, v in cand.state_dict().items())
        assert float(ref.bn.running_mean.abs().max()) == 0.0  # the reference is not moved either


def test_an_unused_batchnorm_does_not_shift_the_running_statistics():
    """Review M4: a BatchNorm the forward never calls gave fewer reference statistics than names,
    so the candidate's statistics were paired with another layer's (or the lengths differed). Each
    name now has its value: an unused layer keeps its statistics."""
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = nn.BatchNorm1d(8)
            self.fc = nn.Linear(8, 8)
            self.bn = nn.BatchNorm1d(8)

        def forward(self, x):
            return self.bn(self.fc(x))

    class Bad(Net):
        def forward(self, x):
            y = self.fc(x)
            if self.training:                 # statistics of the wrong momentum
                self.bn.running_mean.mul_(0.5).add_(0.5 * y.mean(0))
                self.bn.running_var.mul_(0.5).add_(0.5 * y.var(0))
            return F.batch_norm(y, y.mean(0), y.var(0, unbiased=False), self.bn.weight, self.bn.bias,
                                training=False, eps=self.bn.eps)

    x = torch.randn(16, 8)
    ref, cand, bad = Net(), Net(), Bad()
    cand.load_state_dict(ref.state_dict())
    bad.load_state_dict(ref.state_dict())
    assert K.task_modes(ref, cand, (x,)) == "train"
    rep = check_kernel(ref, cand, (x,), **FAST)
    assert rep.status == "ok", rep.to_text()
    assert float(cand.unused.running_mean.abs().max()) == 0.0   # put back, the unused layer too
    K.task_modes(ref, bad, (x,))
    rep = check_kernel(ref, bad, (x,), **FAST)
    assert rep.status == "divergent" and rep.codes == ["TS209"], rep.to_text()
    assert "that bn.running_mean after" in rep.first_failure.message or \
        "but bn.running_mean after" in rep.first_failure.message
    # a candidate that leaves the unused layer out is still judged on the layer that runs
    for how, want in ((Net, "ok"), (Bad, "divergent")):
        slim = how()
        slim.load_state_dict(ref.state_dict())
        del slim.unused
        K.task_modes(ref, slim, (x,))
        rep = check_kernel(ref, slim, (x,), **FAST)
        assert rep.status == want, rep.to_text()
        assert any("the call leaves are checked" in n for n in rep.notes), rep.notes
        assert want == "ok" or rep.codes == ["TS209"]


def test_task_mode_rules():
    x = torch.randn(6, 5)
    plain = nn.Sequential(nn.Linear(5, 4), nn.Dropout(0.5))
    assert K.task_modes(plain, nn.Sequential(nn.Linear(5, 4)), (x,)) == "eval"
    assert not plain.training

    class Random(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(5)

        def forward(self, a):
            return F.dropout(self.bn(a), 0.5, training=self.training)

    ref, cand = Random(), Random()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert K.task_modes(ref, cand, (x,)) == "eval"
    assert any("random in train mode" in str(w.message) for w in seen)
    assert not ref.training and not cand.training
    assert K.task_modes(ref, cand, (x,), "train") == "train" and cand.training
    with pytest.raises(K.KernelFileError):
        K.task_modes(ref, cand, (x,), "fast")
    assert K.task_modes(lambda a: a, lambda a: a, (x,)) == "eval"  # plain functions: nothing to set


def test_running_statistics_not_checked_is_said(tmp_path):
    cand = _cand(tmp_path, """
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.norm = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return self.norm(self.conv(x)) * self.scaling_factor
""")
    rep = _check(_problem(2, 73), cand, families=False)
    assert rep.status == "ok", rep.to_text()
    assert any("not checked, the candidate has no tensor named bn.running_mean" in n
               for n in rep.notes)


# ----------------------------------------------------------------------------- (3) driven outputs

TANH_GELU_64 = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = torch.logsumexp(self.linear(x), dim=1, keepdim=True)
        x = torch.where(x > 0, x, 0.01 * x)
        x = torch.where(x > 0, x, 0.01 * x)
        for _ in range(2):
            x = x * 0.5 * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
        return x
"""


def test_tanh_gelu_after_a_logsumexp_fails_the_erf_gelu_task(tmp_path):
    """KB level 2 task 64 (KB-L2-deepseek-r1-64): every GELU input is above 6 on the example
    inputs and on the scale, offset and constant families, where the tanh and the erf GELU
    agree to float32; the driven outputs reach the range where they do not."""
    cand = _cand(tmp_path, TANH_GELU_64)
    rep = _check(_problem(2, 64), cand)
    bad = [v for v in rep.variants if v.status == "divergent"]
    assert rep.status == "divergent" and bad, rep.to_text()
    assert all(v.name.startswith("outputs driven down") for v in bad), rep.to_text()
    assert bad[0].code == "TS200" and bad[0].worst_ratio > 10
    # without that family the fault is not seen: the gap as it was
    assert _check(_problem(2, 64), cand, driven=False).status == "ok"
    good = _cand(tmp_path, TANH_GELU_64.replace(
        "x = x * 0.5 * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))",
        "x = F.gelu(x)"), "good")
    rep = _check(_problem(2, 64), good)
    assert rep.status == "ok", rep.to_text()
    assert sum(v.name.startswith("outputs driven") for v in rep.variants) == 3


def test_driven_variants_reach_their_targets_and_edge_cases():
    torch.manual_seed(0)
    lin = nn.Linear(64, 32).double().requires_grad_(False)

    def ref(a):
        return F.gelu(torch.logsumexp(a @ lin.weight.to(a.dtype).T, dim=1, keepdim=True))

    x = torch.randn(16, 64)
    vs = K.driven_variants(ref, (x,))
    assert [v.name for v in vs] == ["outputs driven down by 0.5 of their rms",
                                    "outputs driven down by 0.75 of their rms",
                                    "outputs driven up by 0.5 of their rms"]
    base = ref(x.double())
    m0, rms = float(base.mean()), float(base.pow(2).mean().sqrt())
    for v, frac in zip(vs, (-0.5, -0.75, 0.5)):
        assert v.kind == "family" and v.inputs[0].dtype == x.dtype and v.inputs[0].shape == x.shape
        got = float(ref(v.inputs[0].double()).mean())
        assert abs(got - (m0 + frac * rms)) < 0.05 * rms, (v.name, got, m0, rms)
    assert not torch.equal(x, torch.randn(16, 64)) and torch.isfinite(x).all()  # x untouched
    # nothing to drive: integer outputs, no gradient, no floating input, a constant output;
    # a target that cannot be reached (exp is never below 0, so not 0.75 rms down), non finite
    # inputs, no time
    assert K.driven_variants(lambda a: a.argmax(1), (x,)) == []
    assert K.driven_variants(lambda a: a.detach().round(), (x,)) == []
    assert K.driven_variants(lambda a: a + 1, (torch.arange(4),)) == []
    assert K.driven_variants(lambda a: torch.zeros_like(a), (x,)) == []
    names = [v.name for v in K.driven_variants(lambda a: torch.exp(a), (x,))]
    assert names == ["outputs driven down by 0.5 of their rms",
                     "outputs driven up by 0.5 of their rms"]
    bad = x.clone()
    bad[0, 0] = float("nan")
    assert K.driven_variants(ref, (bad,)) == []
    assert K.driven_variants(ref, (torch.empty(0, 64),)) == []
    assert K.driven_variants(ref, (x,), budget_s=0.0) == []

    def raises(a):
        raise RuntimeError("no")

    assert K.driven_variants(raises, (x,)) == []


def test_driven_outputs_do_not_fail_correct_kernels():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(32, 40, generator=g)
    w = torch.randn(40, 24, generator=g)
    tasks = {
        "softmax": lambda a: torch.softmax(a @ w.to(a.dtype), dim=1),
        "layer norm": lambda a: F.layer_norm(a, (40,)),
        "norm": lambda a: torch.linalg.vector_norm(a, dim=1),
        "sum of squares": lambda a: (a * a).sum(1),
        "sigmoid mean": lambda a: torch.sigmoid(a).mean(0),
    }
    for name, fn in tasks.items():
        rep = check_kernel(fn, fn, (x,), **FAST)
        assert rep.status == "ok", (name, rep.to_text())


def test_plain_batchnorm_task_33_folded_is_far_beyond_the_bound(tmp_path):
    """KB level 1 task 33 (KB-L1-deepseek-r1-33, labelled correct at KernelBench's 1e-2): a kernel
    that reads only its own running statistics. Smaller inputs than the task's (8 x 64 x 32 x 32
    for 16 x 64 x 256 x 256), which the float64 runs need to fit a small CPU box."""
    ref = tmp_path / "ref.py"
    text = open(_problem(1, 33), encoding="utf-8").read()
    assert "batch_size = 16" in text and "dim1 = 256" in text and "dim2 = 256" in text
    ref.write_text(text.replace("batch_size = 16", "batch_size = 8").replace(
        "dim1 = 256", "dim1 = 32").replace("dim2 = 256", "dim2 = 32"), encoding="utf-8")
    cand = _cand(tmp_path, """
class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        s = (1, -1, 1, 1)
        return (x - self.running_mean.view(s)) * torch.rsqrt(self.running_var.view(s) + self.eps) \
            * self.gamma.view(s) + self.beta.view(s)
""")
    rep = _check(str(ref), cand, families=False)
    assert rep.status == "divergent" and rep.first_failure.code == "TS200", rep.to_text()
    assert rep.first_failure.worst_ratio > 100
    assert any("not checked, the candidate has no tensor named bn.running_mean" in n
               for n in rep.notes)


# ----------------------------------------------------------------------------- held out replay


@pytest.mark.parametrize("gaps,want", [
    (False, {"truestar": ("6/165", "5/105"), "truestar+lean": ("6/165", "4/105")}),
    (True, {"truestar": ("6/164", "0/106"), "truestar+lean": ("6/164", "0/106")})])
def test_held_out_kernelbench_rates_before_and_after_the_gap_replay(gaps, want, capsys):
    """KernelBench, task scope, numerics policy, hand adjudicated labels, degenerate tasks out
    (the TF32 and exceedance replay changes no KernelBench kernel, so it is not needed here)."""
    import importlib.util

    root = os.path.dirname(HERE)
    runs = os.path.join(root, "results", "heldout_runs")
    if not os.path.isdir(os.path.join(runs, "out3")):
        pytest.skip("no recorded held out results")
    spec = importlib.util.spec_from_file_location(
        "heldout_summary", os.path.join(root, "scripts", "heldout_summary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = [os.path.join(runs, "out2") + "," + os.path.join(runs, "out3"), "--hand",
            "--degeneracy", os.path.join(runs, "degeneracy.json")] + (["--gaps"] if gaps else [])
    assert mod.main(args) == 0
    text = capsys.readouterr().out
    first = text.split("## policy numerics, adjudicated labels\n")[1].split("\n## ")[0]
    got = {}
    for line in first.splitlines():
        f = line.split()
        if len(f) >= 7 and f[0] == "KB" and f[1] == "task" and f[2].startswith("truestar"):
            got[f[2]] = (f[3], f[5])
    assert got == want
