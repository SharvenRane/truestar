"""truestar export --to c: one C99 file that runs the verified program with no Python, checked in
the compiled form and in its float64 build (docs/EXPORT.md, "C: deploy without Python").

Every test here fails on the tree before the target existed (``to="c"`` was an unknown target, TS1419).
Needs a C compiler (cc, gcc, clang, a versioned gcc-NN, TRUESTAR_CC or the ziglang package).
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from truestar.export.deploy import DeployError, export_to
from truestar.export.deploy import c_writer as C

try:
    C.find_compiler()
except C.CompilerMissing:
    pytest.skip("no C compiler here", allow_module_level=True)


class Block(nn.Module):
    """Pre norm causal self attention with a residual: x [B, T, 16]."""

    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(16)
        self.qkv = nn.Linear(16, 48)
        self.o = nn.Linear(16, 16)

    def forward(self, x):
        h = self.ln(x)
        q, k, v = self.qkv(h).reshape(x.shape[0], x.shape[1], 3, 2, 8).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.o(a.transpose(1, 2).reshape(x.shape[0], x.shape[1], 16))


def _mlp():
    return nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4), nn.Softmax(-1)), (torch.randn(4, 8),)


def _cnn():
    return (nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(8, 8, 3, groups=2, stride=2), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                          nn.Linear(8, 5)),
            (torch.randn(2, 3, 16, 16),))


class Embed(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 6)
        self.out = nn.Linear(6, 3)

    def forward(self, ids):
        return self.out(torch.relu(self.emb(ids))).mean(1)


@pytest.mark.parametrize("make", [_mlp, _cnn], ids=["mlp", "cnn"])
def test_written_and_verified_with_its_float64_build(tmp_path, make):
    torch.manual_seed(0)
    m, args = make()
    m = m.eval()
    if isinstance(m[1], nn.BatchNorm2d):
        m[1].running_mean.uniform_(-0.5, 0.5)
        m[1].running_var.uniform_(0.5, 2.0)
    path = str(tmp_path / "m.c")
    r = export_to(m, args, path, to="c")
    assert r.status == "verified" and r.written and os.path.exists(path), r.to_text()
    assert r.codes[0] == "TS1410"
    assert r.conversion["passed"] and r.conversion["error"] < 1e-12     # the double build is the float64 program
    assert r.used["self_check"]["exit"] == 0
    assert "batch7" in [c["name"] for c in r.checks]                    # the batch stays symbolic
    assert os.path.exists(path + ".truestar.json")


def _attn_file(tmp_path):
    torch.manual_seed(0)
    m = Block().eval()
    path = str(tmp_path / "blk.c")
    r = export_to(m, (torch.randn(2, 6, 16),), path, to="c", dynamic_dims={"x": {1: ("T", 2, 64)}})
    return m, path, r


def test_every_symbolic_dim_stays_symbolic_and_runs_at_sizes_never_checked(tmp_path):
    m, path, r = _attn_file(tmp_path)
    assert r.status == "verified" and {"batch7", "T9"} <= {c["name"] for c in r.checks}, r.to_text()
    src = open(path, encoding="utf-8").read()
    assert "int64_t S_B = in_dims[0];" in src and "int64_t S_T = in_dims[1];" in src
    b = C.Build(open(path, "rb").read())
    try:
        for B, T in ((1, 2), (5, 11), (3, 64)):
            x = torch.randn(B, T, 16)
            (y,) = b.run([x.numpy()])
            with torch.no_grad():
                want = m(x).numpy()
            assert y.shape == (B, T, 16)
            assert np.linalg.norm(y - want) / np.linalg.norm(want) < 1e-5
        with pytest.raises(RuntimeError, match=r"symbol T = 65 outside its range \[2, 64\]"):
            b.run([np.zeros((1, 65, 16), np.float32)])
        with pytest.raises(RuntimeError, match=r"input x dim 2 is 15, the program needs 16"):
            b.run([np.zeros((1, 4, 15), np.float32)])
    finally:
        b.close()


def test_the_file_checks_itself_on_the_machine_that_compiles_it(tmp_path):
    """model --self-check needs nothing but the file: a changed reference value fails it."""
    _, path, _ = _attn_file(tmp_path)
    src = open(path, "rb").read()
    b = C.Build(src)
    try:
        rc, text = b.self_check()
        assert rc == 0 and text.endswith("PASS") and "0 of 192 beyond the derived bound" in text
        info = subprocess.run([b.exe, "--info"], capture_output=True, text=True)
        assert info.returncode == 0 and "1 inputs, 1 outputs" in info.stdout
    finally:
        b.close()
    head, rest = src.split(b"static const double pref0[", 1)
    first = rest.split(b"{\n  ", 1)[1].split(b",", 1)[0]
    planted = head + b"static const double pref0[" + rest.replace(first, first + b" * 1.001", 1)
    b = C.Build(planted)
    try:
        rc, text = b.self_check()
        assert rc == 1 and "FAIL" in text
    finally:
        b.close()


def test_index_out_of_range_is_a_coded_error_not_a_read_outside_the_table(tmp_path):
    torch.manual_seed(0)
    path = str(tmp_path / "e.c")
    r = export_to(Embed().eval(), (torch.randint(0, 10, (3, 5)),), path, to="c")
    assert r.status == "verified", r.to_text()
    b = C.Build(open(path, "rb").read())
    try:
        assert b.run([np.full((2, 5), 9, np.int64)])[0].shape == (2, 3)
        with pytest.raises(RuntimeError, match=r"TS504: index_select index 10 out of range|TS504: index index 10 out of range"):
            b.run([np.full((2, 5), 10, np.int64)])
    finally:
        b.close()


def test_an_op_without_a_c_form_is_refused_naming_it(tmp_path):
    class Sorts(nn.Module):
        def forward(self, x):
            return torch.sort(x, dim=-1).values * 2

    path = str(tmp_path / "s.c")
    with pytest.raises(DeployError) as ei:
        export_to(Sorts().eval(), (torch.randn(3, 4),), path, to="c")
    assert ei.value.code == "TS1412" and "has no C lowering" in str(ei.value)
    assert not os.path.exists(path)


def test_a_wrong_lowering_is_refused_by_the_float64_build(tmp_path, monkeypatch):
    """A sigmoid written 0.1% off: the float64 build differs from the verified program (TS1418)."""
    monkeypatch.setattr(C, "PRELUDE", C.PRELUDE.replace("return 1.0 / (1.0 + exp(-x));",
                                                        "return 1.0 / (1.0 + exp(-1.001 * x));"))
    path = str(tmp_path / "w.c")
    m = nn.Sequential(nn.Linear(4, 4), nn.Sigmoid()).eval()
    with pytest.raises(DeployError) as ei:
        export_to(m, (torch.randn(3, 4),), path, to="c")
    assert ei.value.code == "TS1418"
    assert not os.path.exists(path)


def test_without_a_compiler_the_file_is_written_and_its_check_pending(tmp_path, monkeypatch):
    def none():
        raise C.CompilerMissing("no C compiler found")

    monkeypatch.setattr(C, "find_compiler", none)
    path = str(tmp_path / "p.c")
    m, args = _mlp()
    r = export_to(m.eval(), args, path, to="c")
    assert r.status == "pending" and r.written and "TS1413" in r.codes


def test_tsio_round_trip(tmp_path):
    arrs = [np.arange(6, dtype=np.float32).reshape(2, 3), np.array([1, -2], np.int64), np.array(True),
            np.zeros((0, 4), np.float64)]
    p = str(tmp_path / "a.tsio")
    C.write_tsio(p, arrs)
    back = C.read_tsio(p)
    assert [a.dtype for a in back] == [np.float32, np.int64, np.bool_, np.float64]
    assert all(np.array_equal(a, b) and a.shape == b.shape for a, b in zip(arrs, back))


def test_cli_writes_a_c_file_with_a_named_dim(tmp_path):
    mf = tmp_path / "blk_model.py"
    mf.write_text(
        "import torch\n"
        "def get_model():\n"
        "    torch.manual_seed(0)\n"
        "    return torch.nn.Sequential(torch.nn.Linear(6, 6), torch.nn.Tanh()).eval()\n"
        "def get_inputs():\n"
        "    return (torch.randn(2, 5, 6),)\n", encoding="utf-8")
    out = tmp_path / "blk.c"
    r = subprocess.run([sys.executable, "-m", "truestar", "export", str(mf), "--to", "c", "-o", str(out),
                        "--dynamic", "input:1=T"], capture_output=True, text=True, env=dict(os.environ))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "verified in its runtime (c:cc)" in r.stdout and "check T" in r.stdout and out.exists()
    r = subprocess.run([sys.executable, "-m", "truestar", "export", str(mf), "--to", "litert", "-o",
                        str(tmp_path / "x.tflite"), "--dynamic", "input:1=T"], capture_output=True, text=True)
    assert r.returncode == 2 and "TS1419" in r.stderr
