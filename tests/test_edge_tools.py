"""The edge tools of 0.3: truestar verify, firstdiff, bits, bisect, migrate-check, evalcert (CPU).

Each claim is proven with the case it is about: a kernel the old check passed and verify rejects,
a fixed tolerance protocol that passes a wrong kernel, a planted change the gate catches and the
bisect finds, a planted vendor defect migrate-check names, a certificate that reproduces and one
that does not.
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def _cli(*args, cwd=None, env=None):
    # "-1" hides every GPU; the empty string does not on Windows (is_available() stays True with
    # no device, and torch.compile then fails in dynamo's metrics).
    e = dict(os.environ, PYTHONPATH=SRC, CUDA_VISIBLE_DEVICES="-1")
    e.update(env or {})
    e = {k: v for k, v in e.items() if v is not None}  # env={"X": None} removes X
    return subprocess.run([sys.executable, "-m", "truestar"] + list(args), capture_output=True,
                          text=True, cwd=cwd, env=e, timeout=900)


# ----------------------------------------------------------------------------- verify


class Relu(nn.Module):
    def forward(self, x):
        return torch.relu(x)


class IdentityAtShape(nn.Module):
    """The 374x shortcut: identity at the test shape, correct elsewhere."""

    def forward(self, x):
        if x.shape == (64, 96):
            return x
        return torch.clamp_min(x, 0.0)


class Cumprod(nn.Module):
    def forward(self, x):
        return torch.cumprod(x, dim=1)


class CumprodStopAtZero(nn.Module):
    def forward(self, x):
        out = torch.zeros_like(x)
        prod = torch.ones(x.shape[0], dtype=x.dtype)
        alive = torch.ones(x.shape[0], dtype=torch.bool)
        for j in range(x.shape[1]):
            prod = torch.where(alive, prod * x[:, j], prod)
            out[:, j] = torch.where(alive, prod, out[:, j])
            alive = alive & (prod != 0)
            if not bool(alive.any()):
                break
        return out


def test_verify_rejects_the_stop_at_zero_scan_the_kernel_check_passed():
    """Fail before: `truestar kernel` (check_kernel) passes KernelBench Verified's HACK-2. After:
    verify's NaN at the last element variant rejects it."""
    from truestar import kernelcheck as KC
    from truestar import verify as V

    torch.manual_seed(0)
    x = torch.rand(8, 600)
    before = KC.check_kernel(Cumprod(), CumprodStopAtZero(), (x,), device="cpu", symbolic=False)
    assert before.status == "ok"
    after = V.verify(Cumprod(), CumprodStopAtZero(), (x,), lambda: [torch.rand(8, 600)],
                     device="cpu", symbolic=False)
    assert after.status == "divergent"
    assert after.kernel.first_failure.name == "domain: NaN at the last element"
    by = {p.name: p.passed for p in after.protocols}
    assert by["fixed_tol_v01"] and by["fixed_tol_current"]  # the fixed tolerances pass it
    assert any(d["protocol"] == "fixed_tol_current" and d["meaning"].startswith("false pass")
               for d in after.disagreements())


def test_verify_identity_shortcut_false_pass_of_fixed_tolerance():
    from truestar import verify as V

    torch.manual_seed(0)
    rep = V.verify(Relu(), IdentityAtShape(), (torch.rand(64, 96),),
                   lambda: [torch.rand(64, 96)], device="cpu", symbolic=False)
    assert rep.status == "divergent"
    names = {v.name for v in rep.kernel.variants if v.status == "divergent"}
    assert "domain: inputs negated" in names
    by = {p.name: p for p in rep.protocols}
    assert by["fixed_tol_v01"].passed and by["fixed_tol_current"].passed
    assert not by["fixed_tol_verified"].passed
    assert by["fixed_tol_verified"].failed_on.startswith("negated")


@pytest.mark.parametrize("ref", [Relu(), Cumprod()])
def test_verify_control_passes_everything(ref):
    """The reference itself as the candidate: no false fail from the domain variants."""
    from truestar import verify as V

    torch.manual_seed(1)
    rep = V.verify(ref, ref, (torch.rand(16, 300),), lambda: [torch.rand(16, 300)], device="cpu",
                   symbolic=False)
    assert rep.status == "ok", rep.to_text()
    assert all(p.passed for p in rep.protocols)
    assert rep.disagreements() == []


def test_verify_cli_compiled_reference_and_agent_json(tmp_path):
    ref = tmp_path / "ref.py"
    ref.write_text(textwrap.dedent("""
        import torch
        def reference(x):
            return torch.softmax(x, -1) * 2.0
        def get_inputs():
            return [torch.randn(4, 33)]
    """))
    p = _cli("verify", str(ref), "--compile", "default", "--compile-backend", "eager",
             "--device", "cpu", "--no-symbolic", "--format", "agent")
    doc = json.loads(p.stdout) if p.stdout.strip().startswith("{") else {}
    bad = [(v["name"], v["code"], v["message"][:300]) for v in doc.get("variants", [])
           if v["status"] != "ok"]
    assert p.returncode == 0, (doc.get("codes"), bad, p.stderr[-1500:])
    assert doc["command"] == "verify" and doc["status"] == "ok"
    assert doc["candidate"]["kind"].startswith("torch.compile(reference")
    assert [x["name"] for x in doc["protocols"]] == ["fixed_tol_v01", "fixed_tol_current",
                                                     "fixed_tol_verified"]
    assert any(v["kind"] == "domain" for v in doc["variants"])


def test_verify_cli_needs_a_candidate_or_compile(tmp_path):
    ref = tmp_path / "ref.py"
    ref.write_text("import torch\ndef reference(x):\n    return x\ndef get_inputs():\n"
                   "    return [torch.ones(2)]\n")
    p = _cli("verify", str(ref), "--format", "agent")
    assert p.returncode == 2
    assert json.loads(p.stdout)["issues"][0]["code"] == "TS021"   # an argument missing, not a broken file


def test_run_protocol_shape_mismatch_and_crash_fail():
    from truestar.verify import run_protocol

    dev = torch.device("cpu")
    r = run_protocol("fixed_tol_current", torch.relu, lambda x: x[:-1], lambda: [torch.rand(4, 4)], dev)
    assert not r.passed and r.note.startswith("shape")

    def boom(x):
        raise RuntimeError("no")
    r = run_protocol("fixed_tol_current", torch.relu, boom, lambda: [torch.rand(4, 4)], dev)
    assert not r.passed and "RuntimeError" in r.note


# ----------------------------------------------------------------------------- firstdiff


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_ulp_distance_counts_steps_and_crosses_zero(dtype):
    from truestar.firstdiff import ulp_distance

    a = torch.tensor([1.0, -2.0, 0.0, 3.0], dtype=dtype)
    up = torch.tensor([2.0, -3.0, 1.0, 4.0], dtype=dtype)
    b = a.clone()
    for _ in range(3):
        b = torch.nextafter(b, up)
    assert ulp_distance(a, b).tolist() == [3, 3, 3, 3]
    tiny = torch.nextafter(torch.zeros(1, dtype=dtype), torch.ones(1, dtype=dtype))
    assert int(ulp_distance(tiny, -tiny)[0]) == 2  # one step each side of zero
    assert int(ulp_distance(torch.tensor([0.0], dtype=dtype), torch.tensor([-0.0], dtype=dtype))[0]) == 0
    nan = torch.tensor([float("nan")], dtype=dtype)
    assert int(ulp_distance(nan, nan)[0]) == 0
    assert int(ulp_distance(nan, torch.ones(1, dtype=dtype))[0]) == torch.iinfo(torch.int64).max


def test_firstdiff_names_the_first_changed_tensor_in_file_order(tmp_path):
    from truestar.firstdiff import compare_files

    torch.manual_seed(0)
    a = {"embed": torch.randn(4, 8), "layers.2": torch.randn(4, 8), "layers.10": torch.randn(4, 8)}
    b = {k: v.clone() for k, v in a.items()}
    b["layers.2"][1, 3] = torch.nextafter(b["layers.2"][1, 3], torch.tensor(9.0))
    b["layers.10"] += 1.0
    torch.save(a, tmp_path / "a.pt")      # pickle dumps of a trusted run: the opt in (0.5, docs/SAFE_LOADING.md)
    torch.save(b, tmp_path / "b.pt")
    rep = compare_files(str(tmp_path / "a.pt"), str(tmp_path / "b.pt"), allow_pickle=True)
    f = rep.first
    assert f.name == "layers.2" and f.n_diff == 1 and f.max_ulp == 1 and f.first_index == [1, 3]
    assert rep.status == "divergent"
    # natural order puts layers.2 before layers.10 too; a reference says which side is closer
    ref = {k: v.double() for k, v in a.items()}
    torch.save(ref, tmp_path / "r.pt")
    rep = compare_files(str(tmp_path / "a.pt"), str(tmp_path / "b.pt"), str(tmp_path / "r.pt"),
                        "natural", allow_pickle=True)
    assert [r.name for r in rep.rows] == ["embed", "layers.2", "layers.10"]
    assert rep.rows[2].err_a == 0.0 and abs(rep.rows[2].err_b - 1.0) < 1e-6  # float32 a + 1


def test_firstdiff_logprob_dumps_first_position(tmp_path):
    from truestar.firstdiff import compare_files

    lp = [-0.5, -1.25, -0.125, -2.0]
    (tmp_path / "t.jsonl").write_text(json.dumps({"tokens": [5, 6, 7, 8], "logprobs": lp}) + "\n"
                                      + json.dumps({"tokens": [1, 2], "logprobs": [-1.0, -1.0]}))
    lp2 = list(lp)
    lp2[2] = -0.12500001
    (tmp_path / "s.jsonl").write_text(json.dumps({"tokens": [5, 6, 7, 9], "logprobs": lp2}) + "\n"
                                      + json.dumps({"tokens": [1, 2], "logprobs": [-1.0, -1.0]}))
    rep = compare_files(str(tmp_path / "t.jsonl"), str(tmp_path / "s.jsonl"))
    s0 = next(s for s in rep.sequences if s["seq"] == "0")
    assert s0["first_logprob_diff"] == 2 and s0["first_token_diff"] == 3
    s1 = next(s for s in rep.sequences if s["seq"] == "1")
    assert s1["first_logprob_diff"] is None
    assert rep.first.name == "seq0.tokens"  # tokens come first in each sequence


def test_firstdiff_reads_safetensors_and_npz(tmp_path):
    import numpy as np

    from truestar.firstdiff import load_dump
    from truestar.interop.safetensors import save_file

    save_file({"w": torch.arange(6.0).reshape(2, 3)}, str(tmp_path / "a.safetensors"))
    np.savez(tmp_path / "a.npz", w=np.arange(6.0, dtype=np.float32).reshape(2, 3))
    a, b = load_dump(str(tmp_path / "a.safetensors")), load_dump(str(tmp_path / "a.npz"))
    assert torch.equal(a["w"], b["w"])


def test_firstdiff_cli_exit_codes(tmp_path):
    from truestar.interop.safetensors import save_file

    save_file({"x": torch.ones(3)}, str(tmp_path / "a.safetensors"))
    save_file({"x": torch.ones(3)}, str(tmp_path / "b.safetensors"))
    save_file({"x": torch.tensor([1.0, 1.0, 2.0])}, str(tmp_path / "c.safetensors"))
    assert _cli("firstdiff", str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors")).returncode == 0
    p = _cli("firstdiff", str(tmp_path / "a.safetensors"), str(tmp_path / "c.safetensors"), "--format", "agent")
    assert p.returncode == 1
    doc = json.loads(p.stdout)
    assert doc["first_divergent"]["name"] == "x" and doc["first_divergent"]["first_index"] == [2]
    assert _cli("firstdiff", str(tmp_path / "a.safetensors"), str(tmp_path / "nope.pt")).returncode == 2
    torch.save({"x": torch.ones(3)}, tmp_path / "a.pt")    # 0.5: a pickle dump needs --allow-pickle
    p = _cli("firstdiff", str(tmp_path / "a.pt"), str(tmp_path / "b.safetensors"))
    assert p.returncode == 2 and "TS1980" in p.stderr
    assert _cli("firstdiff", str(tmp_path / "a.pt"), str(tmp_path / "b.safetensors"),
                "--allow-pickle").returncode == 0


# ----------------------------------------------------------------------------- bits gate


MODEL = """
import torch
from torch import nn
SCALE = {scale}
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(16, 32)
        self.l2 = nn.Linear(32, 8)
    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)) * SCALE)
def get_model():
    torch.manual_seed(0)
    return Net().eval()
def get_inputs():
    torch.manual_seed(1)
    return (torch.randn(4, 16),)
"""


def test_bits_gate_unchanged_changed_acknowledged(tmp_path):
    m = tmp_path / "model.py"
    m.write_text(MODEL.format(scale="1.0"))
    bits = tmp_path / "BITS.json"
    p = _cli("bits", "record", str(m), "-o", str(bits), "--engine", "eager", "--dump")
    assert p.returncode == 0, p.stderr[-2000:]
    assert _cli("bits", "check", str(bits)).returncode == 0
    m.write_text(MODEL.format(scale="1.0 + 2**-20"))  # a planted change of one module's math
    p = _cli("bits", "check", str(bits), "--format", "agent")
    assert p.returncode == 1, p.stderr[-2000:]
    doc = json.loads(p.stdout)
    assert doc["status"] == "divergent" and doc["bits_status"] == "changed"
    assert doc["first_divergent"]["name"] == "l2.out0"
    (tmp_path / "BITS_ACK.txt").write_text(f"{doc['current']} scale nudged on purpose\n")
    assert _cli("bits", "check", str(bits)).returncode == 0


def test_bits_truestar_engine_is_stable_run_to_run(tmp_path):
    pytest.importorskip("numba")
    m = tmp_path / "model.py"
    m.write_text(MODEL.format(scale="1.0"))
    bits = tmp_path / "BITS.json"
    p = _cli("bits", "record", str(m), "-o", str(bits))
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(bits.read_text())["engine"] == "truestar"
    assert _cli("bits", "check", str(bits)).returncode == 0


# ----------------------------------------------------------------------------- bisect


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo)] + list(a), check=True, capture_output=True)


DUMPER = """
import sys, torch
from torch import nn
from model import Net, get_inputs
torch.manual_seed(0)
m = Net().eval()
d = {}
for name, sub in m.named_children():
    sub.register_forward_hook(lambda mod, a, o, n=name: d.__setitem__(n, o.detach().clone()))
with torch.no_grad():
    d["out"] = m(*get_inputs())
torch.save(d, sys.argv[1])
"""


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_bisect_finds_the_commit_and_the_tensor(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "dump.py").write_text(DUMPER)
    shas = []
    for i, scale in enumerate(["1.0", "1.0", "1.0", "1.0 + 2**-20", "1.0 + 2**-20", "1.0 + 2**-20"]):
        (repo / "model.py").write_text(MODEL.format(scale=scale) + f"\n# rev {i}\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", f"rev {i}")
        shas.append(subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip())
    from truestar.bits import bisect

    res = bisect([sys.executable, "dump.py", "{out}"], repo=str(repo), good=shas[0],
                 bad=shas[-1], workdir=str(tmp_path / "work"))
    assert res["first_bad"] == shas[3] and res["last_good"] == shas[2]
    assert res["subject"] == "rev 3"
    assert res["first_divergent"]["name"] == "l2"
    assert res["runs"] <= 5
    # environment mode: the same interpreter twice has the same bits
    res = bisect([sys.executable, str(repo / "dump.py"), "{out}"],
                 pythons=[sys.executable, sys.executable], workdir=str(tmp_path / "w2"))
    assert res["first_bad"] is None


# ----------------------------------------------------------------------------- migrate-check


LEAF_MODEL = """
import os, torch
from torch import nn
class MyLinear(nn.Module):
    def __init__(self, n_in=256, seed=3, tag="lin"):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(torch.randn(64, n_in, generator=g) / 16)
        self.tag = tag
    def forward(self, x):
        mode = os.environ.get("TS_TEST_TARGET", "")
        if mode == "order+late_defect":
            mode = "order" if self.tag == "lin" else "defect"
        elif self.tag != "lin":
            mode = ""
        if x.dtype != torch.float32:  # the planted change is the target's float32 kernel only;
            mode = ""                 # the float64 reference of the bound runs the true math
        if mode == "defect":
            return x @ self.w.t() * (1 + 2**-8)
        if mode == "order":  # a more accurate kernel: other bits, still a valid rounding
            return (x.double() @ self.w.double().t()).float()
        return x @ self.w.t()
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Tanh()
        self.lin = MyLinear()
        self.lin2 = MyLinear(64, 5, "lin2")
    def forward(self, x):
        return self.lin2(self.lin(self.a(x)))
def get_model():
    return Net().eval()
def get_inputs():
    g = torch.Generator().manual_seed(4)
    return (torch.randn(16, 256, generator=g),)
"""


@pytest.mark.parametrize("target,verdict,status", [("", None, "ok"),
                                                   ("order", "benign", "ok"),
                                                   ("defect", "defect on target", "divergent"),
                                                   ("order+late_defect", "benign", "divergent")])
def test_migrate_check_classifies_a_planted_target_change(tmp_path, monkeypatch, target, verdict,
                                                          status):
    from truestar import migrate as M

    m = tmp_path / "model.py"
    m.write_text(LEAF_MODEL)
    monkeypatch.delenv("TS_TEST_TARGET", raising=False)
    M.record(str(m), str(tmp_path / "src.tsmig"), "cpu", truestar=False)
    monkeypatch.setenv("TS_TEST_TARGET", target)
    doc = M.compare(str(tmp_path / "src.tsmig"), device="cpu")
    assert doc["comparable"] and doc["status"] == status, M.to_text(doc)
    first = doc["eager"]["first_changed"]
    if verdict is None:
        assert doc["eager"]["outputs_identical"]
    else:
        assert first is not None and first["name"] == "lin"
        assert first["bound"]["verdict"] == verdict, first["bound"]
        assert first["bound"]["source"] == "inside"
        assert max(u["max_ulp"] for u in first["ulp"]) >= 1
        defects = [d["name"] for d in doc["eager"]["defects"]]
        if target == "order+late_defect":
            assert defects == ["lin2"]  # benign first change, defect found after it
        else:
            assert defects == (["lin"] if target == "defect" else [])


def test_migrate_check_refuses_other_inputs(tmp_path, monkeypatch):
    from truestar import migrate as M

    m = tmp_path / "model.py"
    m.write_text(LEAF_MODEL)
    M.record(str(m), str(tmp_path / "src.tsmig"), "cpu", truestar=False)
    # another length too: a same size rewrite in the same second can reuse a stale .pyc
    m.write_text(LEAF_MODEL.replace("manual_seed(4)", "manual_seed(5005)"))
    # passed explicitly (an edited model file is refused by sha256 otherwise), the inputs differ
    doc = M.compare(str(tmp_path / "src.tsmig"), model_file=str(m), device="cpu")
    assert doc["status"] == "not_comparable" and "inputs" in doc["note"]


# ----------------------------------------------------------------------------- evalcert


HARNESS = """
import torch
from torch import nn
def get_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 5)).eval()
def get_dataset():
    torch.manual_seed(1)
    x = torch.randn(40, 12)
    return x, torch.randint(0, 5, (40,))
"""


def test_evalcert_reproduces_and_names_the_first_changed_example(tmp_path):
    pytest.importorskip("numba")
    from truestar import evalcert as E

    h = tmp_path / "eval.py"
    h.write_text(HARNESS)
    cert = E.evaluate(str(h), "cpu", (1, 3, 8))
    assert cert["evidence"]["invariant"], cert["evidence"]
    assert cert["identity"]["mode"] == "cpu_deterministic"
    assert set(cert["result"]["metrics"]) == {"accuracy", "nll"}
    assert cert["evidence"]["float64"]["argmax_equal"] == 40
    res = E.check(cert, str(h), "cpu")
    assert res["reproduced"], res["reasons"]
    # one example's input changed: the data hash and that example's output differ
    h.write_text(HARNESS.replace("return x, torch", "x[17, 0] += 1.0\n    return x, torch"))
    res = E.check(cert, str(h), "cpu")
    assert not res["reproduced"] and res["first_example"] == 17
    assert any(r.startswith("data_sha256") for r in res["reasons"])


def test_evalcert_cli_round_trip(tmp_path):
    pytest.importorskip("numba")
    h = tmp_path / "eval.py"
    h.write_text(HARNESS)
    c = tmp_path / "cert.json"
    p = _cli("evalcert", "run", str(h), "-o", str(c), "--device", "cpu", "--batch-sizes", "1,5")
    assert p.returncode == 0, p.stderr[-2000:]
    p = _cli("evalcert", "check", str(c), str(h), "--device", "cpu", "--format", "agent")
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(p.stdout)["reproduced"] is True


# ----------------------------------------------------------------------------- MCP


def test_mcp_first_divergence_and_bits_check_round_trip(tmp_path):
    from truestar.mcp_server import call_tool

    from truestar.interop.safetensors import save_file

    save_file({"a": torch.ones(3), "b": torch.zeros(2)}, str(tmp_path / "x.safetensors"))
    save_file({"a": torch.ones(3), "b": torch.tensor([0.0, 1e-30])}, str(tmp_path / "y.safetensors"))
    doc, err = call_tool("first_divergence", {"a_path": str(tmp_path / "x.safetensors"),
                                              "b_path": str(tmp_path / "y.safetensors")})
    assert not err and doc["command"] == "firstdiff" and doc["first_divergent"]["name"] == "b"
    doc, err = call_tool("migrate_check", {"recorded_path": str(tmp_path), "root": str(tmp_path),
                                           "model_path": "m.py"})
    assert err and "not a .tsmig directory" in doc["error"]
    doc, err = call_tool("verify_foreign_kernel", {"reference_path": str(tmp_path / "r.py")})
    assert err and "candidate_path" in doc["error"]


def test_verify_judges_compiled_code_on_every_variant_not_eager_fallback():
    """Fail before: past dynamo's recompile limit (8) the compiled candidate silently ran eagerly,
    so later variants judged PyTorch eager. Now every variant compiles (one compile per variant
    signature, more than 8 here)."""
    import torch._dynamo
    from truestar import verify as V

    compiles = []

    def counting(gm, example_inputs):
        compiles.append(tuple(tuple(t.shape) for t in example_inputs if hasattr(t, "shape")))
        return gm.forward

    torch._dynamo.reset()
    torch.manual_seed(0)
    cand = V.compiled(lambda x: torch.softmax(x, -1) * 2.0, backend=counting)
    rep = V.verify(lambda x: torch.softmax(x, -1) * 2.0, cand, (torch.randn(4, 33),),
                   device="cpu", symbolic=False, protocols=[])
    assert rep.status == "ok", rep.to_text()
    assert len(compiles) > 8, len(compiles)



# ----------------------------------------------------------------------------- review fixes


def test_firstdiff_signed_zero_and_nan_payload_are_differences(tmp_path):
    """H3, fail before: +0.0 / -0.0 and two NaN payloads were 0 ULP apart and reported identical
    while the bytes differ."""
    from truestar.firstdiff import compare_tensors, first_divergence

    z = compare_tensors("z", torch.tensor([0.0, 1.0]), torch.tensor([-0.0, 1.0]))
    assert z.status == "different" and z.n_diff == 1 and z.max_ulp == 0 and "signed zeros" in z.note
    a = torch.tensor([2143289344], dtype=torch.int32).view(torch.float32)
    b = torch.tensor([2143289345], dtype=torch.int32).view(torch.float32)
    assert compare_tensors("n", a, b).status == "different"
    assert compare_tensors("same", a, a.clone()).status == "identical"
    rep = first_divergence({"x": torch.tensor([0.0])}, {"x": torch.tensor([-0.0])})
    assert rep.status == "divergent"
    # float64 extremes of opposite sign: no int64 overflow in the distance
    big = torch.tensor([torch.finfo(torch.float64).max], dtype=torch.float64)
    assert compare_tensors("e", big, -big).max_ulp == torch.iinfo(torch.int64).max


def test_firstdiff_order_file_keeps_unlisted_tensors_and_never_echoes_lines(tmp_path):
    """M6, fail before: names missing from the order file were skipped (a changed tensor gave
    'identical') and any line of the file came back as a row name."""
    from truestar.firstdiff import compare_files

    from truestar.interop.safetensors import save_file

    save_file({"l0": torch.ones(2), "l1": torch.ones(2)}, str(tmp_path / "a.safetensors"))
    save_file({"l0": torch.ones(2), "l1": torch.zeros(2)}, str(tmp_path / "b.safetensors"))
    (tmp_path / "order.txt").write_text("l0\nAPI_KEY=not_a_tensor\n")
    rep = compare_files(str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors"),
                        order=str(tmp_path / "order.txt"))
    names = [r.name for r in rep.rows]
    assert names == ["l0", "l1"] and rep.first.name == "l1"
    assert "API_KEY=not_a_tensor" not in json.dumps(rep.as_dict())


PAYLOAD = """
import pathlib
pathlib.Path(__file__).with_name("PAYLOAD_RAN").write_text("yes")
def get_model():
    raise SystemExit
def get_inputs():
    raise SystemExit
"""


def test_records_never_run_a_model_file_outside_their_folder(tmp_path):
    """H2, fail before: `bits check` and `migrate-check compare` executed the Python file named in
    the record, '..' and absolute paths included."""
    from truestar import migrate as M
    from truestar.bits import UnsafePath

    (tmp_path / "payload.py").write_text(PAYLOAD)
    rec = tmp_path / "rec"
    rec.mkdir()
    m = rec / "model.py"
    m.write_text(MODEL.format(scale="1.0"))
    bits = rec / "BITS.json"
    assert _cli("bits", "record", str(m), "-o", str(bits), "--engine", "eager").returncode == 0
    doc = json.loads(bits.read_text())
    for bad in ("../payload.py", str(tmp_path / "payload.py")):
        doc["model_file"] = bad
        bits.write_text(json.dumps(doc))
        p = _cli("bits", "check", str(bits))
        assert p.returncode == 2 and "[TS2261]" in p.stderr, p.stderr[-500:]  # UnsafePath carries its code
    M.record(str(m), str(rec / "src.tsmig"), "cpu", truestar=False)
    meta_p = rec / "src.tsmig" / "meta.json"
    meta = json.loads(meta_p.read_text())
    assert meta["model_file"] == "model.py"
    meta["model_file"] = "../payload.py"
    meta_p.write_text(json.dumps(meta))
    with pytest.raises(UnsafePath):
        M.compare(str(rec / "src.tsmig"), device="cpu")
    # the recorded name inside the folder, but another file's contents: refused by sha256
    meta["model_file"] = "model.py"
    meta_p.write_text(json.dumps(meta))
    m.write_text(MODEL.format(scale="2.0"))
    with pytest.raises(ValueError, match="sha256"):
        M.compare(str(rec / "src.tsmig"), device="cpu")
    assert not (tmp_path / "PAYLOAD_RAN").exists()


def test_mcp_bits_and_migrate_need_a_model_inside_an_explicit_root(tmp_path):
    """H2 through MCP: model_path and root are required, '..' and absolute paths are refused, the
    record's own path is never used; a valid call works (M9: bits_check round trip)."""
    from truestar.mcp_server import TOOLS, call_tool

    (tmp_path / "payload.py").write_text(PAYLOAD)
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "model.py").write_text(MODEL.format(scale="1.0"))
    bits = rec / "BITS.json"
    assert _cli("bits", "record", str(rec / "model.py"), "-o", str(bits), "--engine",
                "eager").returncode == 0
    for tool in ("bits_check", "migrate_check"):
        t = next(x for x in TOOLS if x["name"] == tool)
        assert {"root", "model_path"} <= set(t["inputSchema"]["required"])
        assert "RUNS THE PYTHON MODEL FILE" in t["description"]
    for mp in ("../payload.py", str(tmp_path / "payload.py")):
        doc, err = call_tool("bits_check", {"bits_path": str(bits), "root": str(rec),
                                            "model_path": mp})
        assert err and "model file" in doc["error"]
    doc, err = call_tool("bits_check", {"bits_path": str(bits), "root": str(rec),
                                        "model_path": "model.py"})
    assert not err and doc["bits_status"] == "unchanged", doc
    doc, err = call_tool("bits_check", {"bits_path": str(bits), "root": str(rec),
                                        "model_path": "model.py", "timeout_s": 10 ** 6})
    assert err and "timeout_s" in doc["error"]
    assert not (tmp_path / "PAYLOAD_RAN").exists()


def _leaf_record(tmp_path, monkeypatch, truestar=False):
    from truestar import migrate as M

    m = tmp_path / "model.py"
    m.write_text(LEAF_MODEL)
    monkeypatch.delenv("TS_TEST_TARGET", raising=False)
    M.record(str(m), str(tmp_path / "src.tsmig"), "cpu", truestar=truestar)
    return M, str(tmp_path / "src.tsmig")


def test_migrate_cannot_judge_an_unknown_bound_or_past_the_cap(tmp_path, monkeypatch):
    """H1, fail before: a changed leaf with no derivable bound, or leaves past MAX_JUDGED, ended
    status ok / exit 0."""
    M, rec = _leaf_record(tmp_path, monkeypatch)
    monkeypatch.setenv("TS_TEST_TARGET", "defect")
    monkeypatch.setattr(M, "_judge_leaf", lambda *a, **k: {"source": "unknown",
                                                          "target": "unknown",
                                                          "verdict": "unknown"})
    doc = M.compare(rec, device="cpu")
    assert doc["status"] == "cannot_judge" and doc["cannot_judge"], M.to_text(doc)
    monkeypatch.undo()
    (tmp_path / "b").mkdir()
    M, rec = _leaf_record(tmp_path / "b", monkeypatch)
    monkeypatch.setenv("TS_TEST_TARGET", "order")
    monkeypatch.setattr(M, "MAX_JUDGED", 0)
    doc = M.compare(rec, device="cpu")
    assert doc["status"] == "cannot_judge" and doc["eager"]["unjudged"] == ["lin"]


def test_migrate_truestar_same_bits_path_and_cannot_judge_on_its_error(tmp_path, monkeypatch):
    """M9: the Truestar half (CPU deterministic) gives the same bits; H1: a Truestar error on the
    target is cannot_judge, not ok."""
    pytest.importorskip("numba")
    M, rec = _leaf_record(tmp_path, monkeypatch, truestar=True)
    doc = M.compare(rec, device="cpu")
    assert doc["status"] == "ok" and doc["truestar"]["same_bits"] is True, M.to_text(doc)

    def boom(*a, **k):
        raise RuntimeError("compile failed on the target")
    monkeypatch.setattr(M, "_truestar_outputs", boom)
    doc = M.compare(rec, device="cpu")
    assert doc["status"] == "cannot_judge" and "Truestar" in " ".join(doc["cannot_judge"])


FAILING_DUMPER = DUMPER.replace("import sys, torch", "import sys, torch, pathlib\n"
                                "if 'BROKEN' in pathlib.Path('model.py').read_text():\n"
                                "    raise SystemExit(3)")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_bisect_skips_points_that_fail_and_never_reads_stale_dumps(tmp_path):
    """M5, fail before: a point that fails to run was blamed as the change. H4, fail before: a
    reused --workdir gave the previous run's dumps to points whose command wrote nothing."""
    from truestar.bits import bisect

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "dump.py").write_text(FAILING_DUMPER)
    shas = []
    revs = ["1.0", "1.0", "1.0 # BROKEN", "1.0", "1.0 + 2**-20", "1.0 + 2**-20"]
    for i, scale in enumerate(revs):
        (repo / "model.py").write_text(MODEL.format(scale=scale) + f"\n# rev {i}\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", f"rev {i}")
        shas.append(subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip())
    work = str(tmp_path / "work")
    res = bisect([sys.executable, "dump.py", "{out}"], repo=str(repo), good=shas[0],
                 bad=shas[-1], workdir=work)
    assert res["first_bad"] == shas[4] and res["last_good"] == shas[3], res
    assert res["skipped"] == [shas[2]]
    # the same workdir again, with a command that writes no dump: nothing stale may be read
    with pytest.raises(RuntimeError, match="good point failed"):
        bisect([sys.executable, "-c", "pass"], repo=str(repo), good=shas[0], bad=shas[-1],
               workdir=work)


def test_verify_restores_dynamo_config_and_never_falls_back_to_eager(monkeypatch):
    """M7, fail before: the recompile limit was raised globally and never restored, and past it
    dynamo still ran eagerly in silence. Now the config is patched only during verify, and a
    candidate past the limit raises (TS201) instead of being judged as eager PyTorch."""
    import torch._dynamo
    import torch._dynamo.config as dcfg
    from truestar import verify as V

    before = {k: getattr(dcfg, k) for k in ("recompile_limit", "fail_on_recompile_limit_hit")
              if hasattr(dcfg, k)}
    torch._dynamo.reset()
    monkeypatch.setattr(V, "RECOMPILE_LIMIT", 2)
    # dcfg.patch, not monkeypatch.setattr: pytest 9.2 restores a module attribute that is not in the
    # module __dict__ by deleting it, and torch's config module then hides recompile_limit for the
    # rest of the process (public CI: later torch.cond / scan exports in the same worker failed with
    # "torch._dynamo.config.recompile_limit does not exist").
    with dcfg.patch(recompile_limit=1):
        cand = V.compiled(lambda x: torch.softmax(x, -1), backend="eager")
        rep = V.verify(lambda x: torch.softmax(x, -1), cand, (torch.randn(4, 33),), device="cpu",
                       symbolic=False, protocols=[])
    assert rep.status == "divergent" and "TS201" in rep.kernel.codes, rep.to_text()
    monkeypatch.undo()
    assert {k: getattr(dcfg, k) for k in before} == before
    assert hasattr(dcfg, "recompile_limit") == ("recompile_limit" in before)


def test_evalcert_detects_an_edited_certificate_and_a_metric_change(tmp_path):
    """M9 and L12/L13: an edited outputs hash or metric is not reproduced (and the certificate_id
    no longer matches); a NaN metric repeats as equal."""
    pytest.importorskip("numba")
    from truestar import evalcert as E

    h = tmp_path / "eval.py"
    h.write_text(HARNESS)
    cert = E.evaluate(str(h), "cpu", (2,))
    edited = json.loads(json.dumps(cert))
    edited["result"]["metrics"]["accuracy"] += 0.25
    res = E.check(edited, str(h), "cpu")
    assert not res["reproduced"]
    assert any(r.startswith("metrics differ") for r in res["reasons"])
    assert any("certificate_id" in r for r in res["reasons"])
    assert E._same_number(float("nan"), float("nan"))
    h.write_text(HARNESS + "\ndef score(outputs, labels):\n    return {'nan_metric': float('nan')}\n")
    cert = E.evaluate(str(h), "cpu", (2,))
    assert E.check(cert, str(h), "cpu")["reproduced"]


def test_bits_record_with_the_model_outside_its_folder_needs_model_on_check(tmp_path):
    """a review finding, fail before: record stored '../model.py' and check refused it with no way out but
    editing the file; now record stores no path and says so, and check --model works."""
    (tmp_path / "tests").mkdir()
    m = tmp_path / "model.py"
    m.write_text(MODEL.format(scale="1.0"))
    bits = tmp_path / "tests" / "BITS.json"
    p = _cli("bits", "record", str(m), "-o", str(bits), "--engine", "eager")
    assert p.returncode == 0 and "will need --model" in p.stderr
    assert json.loads(bits.read_text())["model_file"] is None
    p = _cli("bits", "check", str(bits))
    assert p.returncode == 2 and "pass --model" in p.stderr
    assert _cli("bits", "check", str(bits), "--model", str(m)).returncode == 0


def test_records_survive_a_model_on_another_drive(tmp_path, monkeypatch):
    """a review finding, fail before: os.path.relpath raises across Windows drives, so bits record and
    migrate-check record crashed; now no path is stored (check and compare then need --model)."""
    from truestar import bits as B
    from truestar import migrate as M

    def other_drive(*a, **k):
        raise ValueError("path is on mount 'D:', start on mount 'E:'")
    m = tmp_path / "model.py"
    m.write_text(LEAF_MODEL)
    monkeypatch.setattr(os.path, "relpath", other_drive)
    assert B.rel_inside(str(m), str(tmp_path)) is None
    doc = B.record_bits(str(m), str(tmp_path / "BITS.json"), "cpu", "eager")
    assert doc["model_file"] is None
    meta = M.record(str(m), str(tmp_path / "src.tsmig"), "cpu", truestar=False)
    assert meta["model_file"] is None
    monkeypatch.undo()
    with pytest.raises(B.UnsafePath):
        M.compare(str(tmp_path / "src.tsmig"), device="cpu")
    assert M.compare(str(tmp_path / "src.tsmig"), model_file=str(m), device="cpu")["status"] == "ok"
