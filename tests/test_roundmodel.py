"""The exported rounding model (truestar.roundmodel, docs/ROUNDING_MODEL.md, plan 0.4 item 16).

Fail before: truestar.roundmodel did not exist (no rounding model, no evaluator, no enclosures).
After: a ReLU MLP compiled for the CPU executor is reproduced bit for bit by the standard library
evaluator reading only the exported model, the weights and the inputs, while the generic float32
model of the same network gives other bits on most outputs; the two GPU sum descriptors (exact
tensor core blocks, order free sums) equal their NumPy and torch definitions; enclosures under the
exported model are sound on samples, attained at the corners for one layer, and never looser than
the any order float32 enclosure.
"""

import ast
import json
import math
import os
import random
import struct
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest
import torch

pytest.importorskip("numba")

from truestar import ir, roundmodel as R  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.roundmodel import enclose as C, evaluate as E  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALUATOR = os.path.join(ROOT, "src", "truestar", "roundmodel", "evaluate.py")
EMPTY = {"schema": E.TENSORS_SCHEMA, "version": 1, "tensors": {}}


def mlp(sizes, seed=0):
    torch.manual_seed(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(torch.nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers).eval()


def compiled(model, x):
    prog = ir.import_module(model, (x,))
    return prog, compile_program(prog, "cpu", "float32")


# --------------------------------------------------------------------------- the rounding core


def test_round_dyadic_matches_ieee_conversions():
    """binary64 against Python's correctly rounded int / int division, binary32 and binary16 against
    NumPy's float64 to float32 / float16 casts (which round once to nearest even), on dyadics that
    hit ties, subnormals and overflow."""
    rng = random.Random(0)
    f64, f32, f16 = (E.Format("b64", 53, -1022, 1023), E.Format("b32", 24, -126, 127),
                     E.Format("b16", 11, -14, 15))
    for _ in range(4000):
        m = rng.getrandbits(rng.randint(1, 120)) * rng.choice((-1, 1)) or 1
        e = rng.randint(-1200, 900)
        want = float(Fraction(m) * Fraction(2) ** e) if -1180 < e + m.bit_length() < 1024 else None
        if want is not None:
            assert E.round_dyadic(m, e, f64) == want
        e2 = rng.randint(-200, 60)
        v = Fraction(m) * Fraction(2) ** e2
        # through a float64 that holds v exactly (53 bits or fewer), so the cast rounds once
        if m.bit_length() <= 53 and -1070 < e2 < 900:
            x = float(v)
            with np.errstate(over="ignore"):
                assert E.round_dyadic(m, e2, f32) == float(np.float32(x)), (m, e2)
                assert E.round_dyadic(m, e2, f16) == float(np.float16(x)), (m, e2)
    # ties to even, both ways, in binary32: 1 + 2**-24 rounds to 1, 1 + 3 * 2**-24 to 1 + 2**-22
    assert E.round_dyadic((1 << 24) + 1, -24, f32) == 1.0
    assert E.round_dyadic((1 << 24) + 3, -24, f32) == 1.0 + 2.0 ** -22
    assert E.round_dyadic(1, -150, f32) == 0.0 and E.round_dyadic(3, -151, f32) == 2.0 ** -149
    assert E.round_dyadic((1 << 25) - 1, 103, f32) == math.inf   # rounds up past the largest finite


def test_evaluator_imports_the_standard_library_only():
    tree = ast.parse(open(EVALUATOR, encoding="utf-8").read())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            assert n.level == 0, "no relative imports: the file runs alone"
            mods.add(n.module.split(".")[0])
    assert mods <= {"__future__", "json", "math", "struct", "sys", "typing"}, mods


# --------------------------------------------------------------------------- the CPU executor


@pytest.mark.parametrize("sizes,batch", [((16, 32, 32, 4), 64), ((8, 300, 5), 1), ((24, 130, 17, 3), 7)])
def test_exported_mlp_reproduces_the_cpu_bits_and_generic_float32_does_not(sizes, batch):
    m = mlp(sizes)
    x = torch.randn(batch, sizes[0], generator=torch.Generator().manual_seed(1)) * 3
    prog, cp = compiled(m, x)
    y = cp([x])
    doc = R.export_compiled(cp)
    assert R.validate(doc) == []
    W, I = R.weights_doc(prog), R.inputs_doc(prog, [x])
    assert R.verify_export(doc, W, I, y) == {doc["outputs"][0]["name"]: 0}
    gen = R.generic_float32(doc)
    assert R.validate(gen) == []
    got = R.evaluate_torch(gen, W, I)[doc["outputs"][0]["name"]]
    differ = R.bit_differences(got, y[0])
    # the generic float32 model (float32 products and accumulation, same order) is another program
    assert differ > 0, "the generic float32 model reproduced every bit: the contrast shows nothing"
    print(f"\n{sizes} batch {batch}: generic float32 model differs in {differ} of {y[0].numel()} outputs")


def test_the_evaluator_runs_alone_from_the_three_files(tmp_path):
    """python -I evaluate.py: no torch, no NumPy, no truestar in the process, same bits."""
    m = mlp((6, 12, 3))
    x = torch.randn(5, 6, generator=torch.Generator().manual_seed(2))
    prog, cp = compiled(m, x)
    y = cp([x])[0]
    files = []
    for name, d in (("m", R.export_compiled(cp)), ("w", R.weights_doc(prog)), ("i", R.inputs_doc(prog, [x]))):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(d))
        files.append(str(p))
    out = subprocess.run([sys.executable, "-I", EVALUATOR] + files, capture_output=True, text=True, cwd=tmp_path,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    res = json.loads(out.stdout)
    assert res["imported"] == []
    t = res["tensors"][prog.outputs[0].name]
    bits = np.frombuffer(bytes.fromhex(t["bits"]), dtype=">u4").astype(np.uint32)
    assert (bits == y.contiguous().view(torch.int32).numpy().view(np.uint32).ravel()).all()


def test_elementwise_and_row_sum_ops_match_too():
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(10, 20)
            self.b = torch.nn.Linear(20, 20)

        def forward(self, x):
            h = torch.relu(self.a(x))
            g = self.b(h)
            return (g * h - h).sum(-1), -g + h

    torch.manual_seed(3)
    x = torch.randn(6, 10) * 5
    prog, cp = compiled(Net().eval(), x)
    doc = R.export_compiled(cp)
    assert {o["op"] for o in doc["ops"]} >= {"linear", "relu", "mul", "sub", "sum", "neg", "add"}
    R.verify_export(doc, R.weights_doc(prog), R.inputs_doc(prog, [x]), cp([x]))


def test_a_flattening_mlp_is_exported_with_its_reshape():
    m = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 9), torch.nn.ReLU(), torch.nn.Linear(9, 2)).eval()
    x = torch.randn(3, 3, 4, generator=torch.Generator().manual_seed(6))
    prog, cp = compiled(m, x)
    doc = R.export_compiled(cp)
    assert doc["ops"][0]["op"] == "reshape" and doc["ops"][0]["shape"] == [3, 12]
    R.verify_export(doc, R.weights_doc(prog), R.inputs_doc(prog, [x]), cp([x]))


def test_refusals_name_the_op():
    x = torch.randn(3, 4)
    with pytest.raises(R.RoundingModelError, match="TS1960: tanh"):
        R.export_module(torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Tanh()), (x,))
    with pytest.raises(R.RoundingModelError, match="TS1960: op 'softmax'"):
        R.export_module(torch.nn.Softmax(-1), (x,))
    prog = ir.import_module(torch.nn.Linear(4, 4), (x,))
    with pytest.raises(R.RoundingModelError, match="TS1960: backend 'cuda'"):
        R.export_program(prog, "cuda")
    with pytest.raises(R.RoundingModelError, match="TS1960: dtype"):
        R.export_program(prog, "cpu", "float16")
    with pytest.raises(E.ModelError, match="TS1960"):
        E.evaluate({"schema": "other", "version": 1}, {})


@pytest.mark.parametrize("acc,wrong", [("float32", "binary64"), ("float64", "binary32")])
def test_a_wrong_model_is_caught_as_ts1961(monkeypatch, acc, wrong):
    """The exporter's self check: an exporter that described the other contract's accumulator would
    be caught (a binary64 one for the float32 default, a binary32 one under TRUESTAR_CPU_ACC=float64),
    and the exporter's own description passes."""
    from truestar.roundmodel import export as X
    if acc == "float64":
        monkeypatch.setenv("TRUESTAR_CPU_ACC", "float64")
    else:
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    m = mlp((16, 32, 4))
    x = torch.randn(8, 16, generator=torch.Generator().manual_seed(4))
    prog, cp = compiled(m, x)
    assert X.cpu_dot_sum()["accumulator"]["format"] == ("binary32" if acc == "float32" else "binary64")
    R.verify_export(R.export_compiled(cp), R.weights_doc(prog), R.inputs_doc(prog, [x]), cp([x]))
    monkeypatch.setattr(X, "cpu_dot_sum", lambda: {"kind": "sequential", "order": "ascending", "init": "+0",
                                                   "product": "exact", "accumulator": X._r(wrong)})
    doc = R.export_compiled(cp)
    with pytest.raises(R.RoundingModelMismatch, match="TS1961"):
        R.verify_export(doc, R.weights_doc(prog), R.inputs_doc(prog, [x]), cp([x]))


def test_cli_writes_verified_files_and_refuses_unsupported_ops(tmp_path, capsys):
    from truestar.cli import main
    ex = os.path.join(ROOT, "examples", "roundmodel_mlp.py")
    out = tmp_path / "mlp.rounding.json"
    assert main(["roundmodel", ex, "-o", str(out), "--format", "agent"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["status"] == "ok" and doc["command"] == "roundmodel" and doc["schema_version"] == 1
    assert doc["rounding_model"]["verified_elements"] == 12
    for k in ("rounding_model", "weights", "inputs"):
        assert os.path.isfile(doc["files"][k])
    assert doc["files"]["weights"].endswith("mlp.weights.json")
    assert doc["next_actions"][0]["kind"] == "evaluate_independently"
    bad = tmp_path / "bad.py"
    bad.write_text("import torch\n"
                   "def get_model():\n    return torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Tanh())\n"
                   "def get_inputs():\n    return torch.randn(2, 4)\n")
    assert main(["roundmodel", str(bad), "-o", str(tmp_path / "b.json"), "--format", "agent"]) == 2
    doc = json.loads(capsys.readouterr().out)
    assert doc["codes"] == ["TS1960"] and doc["status"] == "error"
    assert not os.path.exists(tmp_path / "b.json")


# --------------------------------------------------------------------------- the GPU sum descriptors


def _single(op, shapes, out_shape, spec, tensors, **extra):
    doc = R.single_op_model(op, shapes, out_shape, spec, **extra)
    assert R.validate(doc) == []
    return R.evaluate_torch(doc, EMPTY, R.tensors_doc(tensors))["y"]


def _same(a, b):
    """Same bits, any NaN equal to any NaN (NumPy's NaN payloads are not part of the model)."""
    an, bn = torch.isnan(a), torch.isnan(b)
    return bool((an == bn).all()) and bool((a.view(torch.int32) == b.view(torch.int32))[~an].all())


@pytest.mark.parametrize("dt,tf32", [(torch.float16, False), (torch.bfloat16, False), (torch.float32, True)])
@pytest.mark.parametrize("shape,kb", [((3, 100, 5), 64), ((2, 64, 3), 64), ((4, 16, 2), 16), ((2, 70, 3), 32)])
def test_exact_blocks_descriptor_equals_the_numpy_twin(dt, tf32, shape, kb):
    from truestar.kernel import tcexact as T
    M, K, N = shape
    g = torch.Generator().manual_seed(M * 100 + K)
    a = (torch.randn(M, K, generator=g) * torch.exp(torch.randn(M, K, generator=g) * 3)).to(dt).float()
    b = torch.randn(K, N, generator=g).to(dt).float()
    if K > 20:
        a[0, 3] = 0.0
        a[-1, :] *= 2.0 ** -20        # a row far below the others: digits drop its low bits
    want = torch.from_numpy(T.emulate_matmul(a.numpy(), b.numpy(), kb=kb, tf32=tf32))
    got = _single("matmul", {"a": (M, K), "b": (K, N)}, (M, N), R.exact_blocks_sum(tf32=tf32, kb=kb),
                  {"a": a, "b": b})
    assert _same(got, want)


def test_order_free_descriptor_equals_the_definition():
    from truestar.kernel import ordersum as O
    g = torch.Generator().manual_seed(5)
    for n in (1, 7, 100, 3000):
        x = (torch.randn(9, n, generator=g) * torch.exp(torch.randn(9, n, generator=g) * 8)).float()
        x[0] = 0
        x[1, : max(1, n // 2)] = -0.0
        x[2] *= 1e-38                                          # subnormal terms and totals
        x[3] = torch.round(x[3]) * 2.0 ** -40 + 2.0 ** -41     # halves on the grid
        x[4, 0] = float("inf")
        x[5, 0], x[5, -1] = float("inf"), float("-inf")
        x[6, 0] = float("nan")
        want = O.order_free_sum(x, -1)
        got = _single("sum", {"x": (9, n)}, (9,), R.order_free_row_sum(), {"x": x}, dims=[-1], keepdim=False)
        assert _same(got, want), n


# --------------------------------------------------------------------------- declared ranges


@pytest.fixture(scope="module")
def small_net():
    m = mlp((5, 12, 12, 3), seed=7)
    x = torch.randn(1, 5, generator=torch.Generator().manual_seed(8))
    prog, cp = compiled(m, x)
    doc = R.export_compiled(cp)
    params = E.load_tensors(R.weights_doc(prog))
    return m, cp, doc, params


def test_exported_enclosure_holds_the_compiled_outputs_of_sampled_inputs(small_net):
    m, cp, doc, params = small_net
    g = torch.Generator().manual_seed(9)
    x0 = torch.randn(5, generator=g)
    f32 = E.formats_of(doc)["binary32"]
    lo, hi = C.box(x0.tolist(), 0.25, f32)
    elo, ehi = C.enclose(doc, params, lo, hi, "exported")
    alo, ahi = C.enclose(doc, params, lo, hi, "any_order_float32")
    lo_t, hi_t = torch.tensor(lo), torch.tensor(hi)
    for _ in range(40):
        x = (lo_t + (hi_t - lo_t) * torch.rand(5, generator=g)).to(torch.float32)
        x = torch.minimum(torch.maximum(x, lo_t), hi_t)
        y = cp([x[None]])[0][0].tolist()
        for j, v in enumerate(y):
            assert elo[j] <= v <= ehi[j]
            assert alo[j] <= v <= ahi[j]
    for j in range(len(elo)):                     # exported inside any order: never looser
        assert alo[j] <= elo[j] and ehi[j] <= ahi[j]


def test_one_layer_enclosure_is_attained_at_the_corners():
    """For one linear layer the exported bounds are values of the compiled run (exact range)."""
    lin = torch.nn.Linear(6, 4).eval()
    x = torch.zeros(1, 6)
    prog, cp = compiled(lin, x)
    doc = R.export_compiled(cp)
    params = E.load_tensors(R.weights_doc(prog))
    lo = [-1.0, -0.5, 0.0, 0.25, -2.0, 1.0]
    hi = [1.0, 0.5, 0.125, 0.5, -1.0, 3.0]
    elo, ehi = C.enclose(doc, params, lo, hi, "exported")
    w = lin.weight.detach()
    for j in range(4):
        down = torch.tensor([[l if float(w[j, k]) >= 0 else h for k, (l, h) in enumerate(zip(lo, hi))]])
        up = torch.tensor([[h if float(w[j, k]) >= 0 else l for k, (l, h) in enumerate(zip(lo, hi))]])
        assert float(cp([down])[0][0, j]) == elo[j]
        assert float(cp([up])[0][0, j]) == ehi[j]


def test_radius_under_the_exported_model_is_never_below_any_order_float32(small_net):
    m, cp, doc, params = small_net
    g = torch.Generator().manual_seed(10)
    for _ in range(3):
        x0 = torch.randn(5, generator=g)
        y = cp([x0[None]])[0][0]
        c = int(y.argmax())
        r_ex = C.certified_radius(doc, params, x0.tolist(), c, "exported", eps_max=2.0, steps=16)
        r_any = C.certified_radius(doc, params, x0.tolist(), c, "any_order_float32", eps_max=2.0, steps=16)
        assert r_ex >= r_any


def test_at_a_class_edge_only_the_exported_model_proves_the_run(small_net):
    """A point within one float32 step of a class flip: the exported model, a point enclosure equal
    to the run's bits, proves the class the run gives; the any order float32 bound cannot."""
    m, cp, doc, params = small_net

    def cls(x):           # the run's class, None at a tie
        y = cp([x[None]])[0][0]
        top = y.sort(descending=True).values
        return int(y.argmax()) if top[0] > top[1] else None

    g = torch.Generator().manual_seed(11)
    while True:
        a, b = torch.randn(5, generator=g) * 3, torch.randn(5, generator=g) * 3
        if None not in (cls(a), cls(b)) and cls(a) != cls(b):
            break
    ca, lo_t, hi_t = cls(a), 0.0, 1.0
    for _ in range(60):
        mid = (lo_t + hi_t) / 2
        if cls((a + mid * (b - a)).float()) == ca:
            lo_t = mid
        else:
            hi_t = mid
    x = (a + lo_t * (b - a)).float()
    y = cp([x[None]])[0][0]
    top = y.sort(descending=True).values
    assert top[0] > top[1] and top[0] - top[1] < 1e-4, (top[0], top[1])
    assert C.certified_radius(doc, params, x.tolist(), ca, "exported", eps_max=1.0, steps=8) >= 0
    assert C.certified_radius(doc, params, x.tolist(), ca, "any_order_float32", eps_max=1.0, steps=8) == -1.0


def test_enclosure_refuses_sums_whose_result_is_not_monotone():
    doc = R.single_op_model("linear", {"x": (1, 64), "w": (2, 64)}, (1, 2), R.exact_blocks_sum(),
                            bias=None)
    doc["ops"][0]["inputs"] = ["x", "w"]
    with pytest.raises(C.EnclosureError, match="TS1960"):
        C.enclose(doc, {}, [0.0] * 64, [1.0] * 64)


def test_round_fraction_directions():
    f32 = E.Format("b32", 24, -126, 127)
    v = Fraction(1, 3)
    up, down = C.round_fraction(v, f32, True), C.round_fraction(v, f32, False)
    assert Fraction(down) < v < Fraction(up)
    assert up == float(np.nextafter(np.float32(down), np.float32(1)))
    assert C.round_fraction(-v, f32, True) == -down
    assert C.round_fraction(Fraction(1), f32, True) == 1.0
    assert struct.pack(">f", C.round_fraction(Fraction(1, 2 ** 160), f32, True)) == struct.pack(">f", 2.0 ** -149)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (portable tensor cores)")
@pytest.mark.parametrize("K", [64, 100, 512])
def test_exact_blocks_descriptor_equals_the_compiled_gpu_matmul(K):
    """The exported exact block sum against the GPU kernel itself (not its NumPy twin): a float32
    matmul compiled with allow_tf32 and portable tensor cores, evaluated by the standard library
    evaluator from the descriptor alone."""
    class MM(torch.nn.Module):
        def forward(self, a, b):
            return a @ b

    g = torch.Generator().manual_seed(K)
    a = torch.randn(16, K, generator=g) * torch.exp(torch.randn(16, K, generator=g))
    b = torch.randn(K, 24, generator=g)
    prog = ir.import_module(MM(), (a, b))
    cp = compile_program(prog, "cuda", "float32", allow_tf32=True, portable_tensor_cores=True)
    y = cp([a.cuda(), b.cuda()])[0].cpu()
    got = _single("matmul", {"a": (16, K), "b": (K, 24)}, (16, 24), R.exact_blocks_sum(tf32=True), {"a": a, "b": b})
    assert _same(got, y)
