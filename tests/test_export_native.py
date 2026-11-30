"""Native export: a model written in Truestar (``@truestar.native`` over ``truestar.nn``) exported to
.tsx from its own IR, with no torch.export (docs/EXPORT.md, "Native models").

Every test here fails on the tree before native export: ``export`` handed a native function to
torch.export, which refused it, and ``truestar.export.export_native`` did not exist.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest
import torch

import truestar
from truestar import Tensor, nn, ops
from truestar.cli import main as cli_main
from truestar.export import ExportError, VerificationError, export, export_native, load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def example(name):
    spec = importlib.util.spec_from_file_location(f"natexport_{name}", os.path.join(ROOT, "examples", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def same(a, b):
    """Bit for bit: dtype, shape and every value (NaN where NaN is)."""
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


@pytest.fixture
def no_torch_export(monkeypatch):
    """torch.export is never called on the native path."""
    def refuse(*a, **k):
        raise AssertionError("torch.export was called")
    monkeypatch.setattr(torch.export, "export", refuse)
    monkeypatch.setattr(torch.export, "draft_export", refuse)


# ----------------------------------------------------------------------------- the model families

MLP = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 3))


@truestar.native
def mlp_predict(p: MLP.spec, x: Tensor["B", 8]) -> Tensor["B", 3]:
    return MLP(p, x)


CNN = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm(4), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                    nn.Linear(4 * 4 * 4, 3))


@truestar.native
def cnn_classify(p: CNN.spec, s: CNN.state_spec, x: Tensor["B", 1, 8, 8]):
    logits, _ = CNN(p, x, state=s)
    return logits.argmax(-1), logits


def cnn_state():
    """Running statistics that are not the identity, so a normalization bug cannot hide."""
    g = torch.Generator().manual_seed(3)
    return {"1": {"mean": 0.1 * torch.randn(4, generator=g), "var": torch.rand(4, generator=g) + 0.5}}


def test_mlp_exports_from_its_own_ir_and_reloads_bitwise(tmp_path, no_torch_export):
    p = MLP.init(seed=0)
    res = export(mlp_predict, (p, torch.randn(4, 8)), str(tmp_path / "mlp.tsx"), weights=["p"])
    ev = res.evidence
    assert ev["verified"] and ev["bitwise_native"] and ev["graph"] == "native"
    assert [c["name"] for c in ev["checks"]] == ["example", "second_B"]
    assert all(c["passed"] and c["max_rel_error"] <= 1e-12 for c in ev["checks"])
    assert [v.name for v in res.program.inputs] == ["x"]
    assert {v.name for v in res.program.params} >= {"p_0_w", "p_0_b", "p_2_w", "p_2_b"}
    exact, cast = load(res.path, cast_outputs=False), load(res.path)
    for b in (1, 5, 33):
        x = torch.randn(b, 8)
        want = mlp_predict(p, x)                      # the native function, reference executor (float64)
        assert same(exact(x)[0], want)
        assert same(cast(x)[0], want.float())
        assert same(exact.call(x), want)              # the stored call structure: one positional argument


def test_cnn_with_batch_norm_state_stored_as_weights(tmp_path, no_torch_export):
    p, s = CNN.init(seed=1), cnn_state()
    res = export(cnn_classify, (p, s, torch.randn(3, 1, 8, 8)), str(tmp_path / "cnn.tsx"), weights=["p", "s"])
    r = load(res.path, cast_outputs=False)
    for b in (1, 6):
        x = torch.randn(b, 1, 8, 8)
        assert same(r(x), list(cnn_classify(p, s, x)))
        assert same(r.call(x), cnn_classify(p, s, x))   # a tuple, as the function returns it


def test_gpt_forward_and_kv_cache_decode():
    g = example("nn_gpt")
    m = g.GPT(g.V, 16, 2, 1, 8, "f32")

    @truestar.native
    def logits(p: m.spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"]):
        return m(p, ids, pos)

    @truestar.native
    def decode(p: m.spec, ids: Tensor["B", "T", "i64"], pos: Tensor["T", "i64"], cache: m.cache_spec()):
        lg, c2 = m(p, ids, pos, cache)
        return ops.argmax(lg[:, ids.shape[1] - 1], dim=-1), c2

    p = m.init(seed=0)
    ids = torch.randint(0, g.V, (2, 5), generator=torch.Generator().manual_seed(0))
    res = export(logits, (p, ids, torch.arange(5)), None, weights=["p"])
    assert {c["name"] for c in res.evidence["checks"]} == {"example", "second_B", "second_T"}
    r = load_bytes(res.artifact, cast_outputs=False)
    ids2 = torch.randint(0, g.V, (3, 7), generator=torch.Generator().manual_seed(1))
    assert same(r(ids2, torch.arange(7))[0], logits(p, ids2, torch.arange(7)))

    # the cache is an input and an output; repeated positions would make a T check meaningless, so skip it
    cache = m.init_cache(2, 8)
    res = export(decode, (p, ids, torch.arange(5), cache), None, weights=["p"], sizes={"T": None})
    r = load_bytes(res.artifact, cast_outputs=False)
    nxt, c1 = r.call(ids, torch.arange(5), cache)
    want_nxt, want_c1 = decode(p, ids, torch.arange(5), cache)
    assert same(nxt, want_nxt) and same(c1, want_c1)
    c1 = {k: {kk: t.float() for kk, t in v.items()} for k, v in c1.items()}   # one decode step after the prompt
    assert same(r.call(nxt[:, None], torch.tensor([5]), c1), decode(p, nxt[:, None], torch.tensor([5]), c1))


def load_bytes(blob, **kw):
    from truestar.export.runner import Runner
    from truestar.ir import serialize
    return Runner(serialize.loads(blob), **kw)


def test_rnn_with_a_loop_and_a_data_branch(tmp_path):
    nf = example("native_function")
    g = torch.Generator().manual_seed(0)
    wx, wh = 0.3 * torch.randn(16, 32, generator=g), 0.3 * torch.randn(32, 32, generator=g)
    res = export(nf.rnn, (torch.randn(2, 3, 16, generator=g), wx, wh), str(tmp_path / "rnn.tsx"),
                 weights=["wx", "wh"])
    ev = res.evidence
    assert {c["name"] for c in ev["checks"]} == {"example", "second_B", "second_T"}
    assert ev["dynamic_dims"] == {"x": {"1": "T"}}
    assert len(ev["branches"]) == 1 and ev["branches"][0]["then_taken"] + ev["branches"][0]["else_taken"] == 3
    r = load(res.path, cast_outputs=False)
    for b, t in ((1, 1), (4, 6), (3, 11)):
        x = torch.randn(b, t, 16, generator=g)
        assert same(r(x)[0], nf.rnn(x, wx, wh))
        assert same(r(-x)[0], nf.rnn(-x, wx, wh))        # the other side of the branch too


def test_rnn_weights_may_stay_inputs():
    nf = example("native_function")
    g = torch.Generator().manual_seed(1)
    x, wx, wh = torch.randn(2, 3, 16, generator=g), 0.3 * torch.randn(16, 32, generator=g), 0.3 * torch.randn(32, 32, generator=g)
    res = export(nf.rnn, (x, wx, wh))
    assert [v.name for v in res.program.inputs] == ["x", "wx", "wh"]
    assert not {v.name for v in res.program.params} & {"wx", "wh"}
    assert same(load_bytes(res.artifact, cast_outputs=False)(x, wx, wh)[0], nf.rnn(x, wx, wh))


def test_llama_example_with_keyword_weights_and_nested_helpers():
    """examples/llama_kv_decode.py: weights as separate keyword parameters, a helper native function
    (``block``) called from the model; the float64 reference runs the source of both."""
    ll = example("llama_kv_decode")
    w = ll.native_weights(ll.make_model())
    kc = torch.zeros(ll.L, 2, ll.HKV, 8, ll.HD, dtype=torch.float64)
    ids = torch.randint(0, ll.V, (2, 4), generator=torch.Generator().manual_seed(0))
    res = export(ll.forward, (ids, torch.arange(4), kc, kc.clone()), None, kwargs=w, weights=list(w),
                 sizes={"T": None})
    assert res.evidence["io"]["arg_names"] == ["ids", "pos", "k_cache", "v_cache"]
    r = load_bytes(res.artifact, cast_outputs=False)
    want = ll.forward(ids, torch.arange(4), kc, kc.clone(), **w)
    assert same(r(ids, torch.arange(4), kc, kc.clone()), list(want))


# ----------------------------------------------------------------------------- the checks work


def test_a_planted_error_of_bug_size_is_refused_and_nothing_written(tmp_path):
    """The float64 bar is 1e-9; measured agreement is about 1e-16. A reference off by 1e-8 relative
    (10x the bar, far above rounding) must be refused."""
    p = MLP.init(seed=0)
    out = tmp_path / "bad.tsx"

    def off(p, x):
        y = MLP(p, x)
        return y + 1e-8 * y.abs().max()

    with pytest.raises(VerificationError) as e:
        export(mlp_predict, (p, torch.randn(4, 8)), str(out), weights=["p"], reference_fn=off)
    assert "example" in str(e.value) and "FAIL" in str(e.value)
    assert not out.exists()


def test_the_second_size_check_catches_a_batch_dependent_error(tmp_path):
    p = MLP.init(seed=0)

    def wrong_off_example(p, x):     # right at the example batch 4, wrong at any other batch
        y = MLP(p, x)
        return y if x.shape[0] == 4 else y * 1.001

    with pytest.raises(VerificationError) as e:
        export(mlp_predict, (p, torch.randn(4, 8)), str(tmp_path / "b.tsx"), weights=["p"],
               reference_fn=wrong_off_example)
    msg = str(e.value)
    assert "example [[4, 8]]: PASS" in msg and "second_B [[7, 8]]: FAIL" in msg


def test_refusals_name_the_problem(tmp_path):
    p = MLP.init(seed=0)
    x = torch.randn(4, 8)
    with pytest.raises(ExportError, match="not tensor parameters"):
        export(mlp_predict, (p, x), weights=["params"])
    with pytest.raises(ExportError, match="apply to torch.export"):
        export(mlp_predict, (p, x), dynamic_dims={"x": {1: "T"}})
    with pytest.raises(ExportError, match="apply to native functions"):
        export(torch.nn.Linear(8, 3), x, weights=["p"])

    @truestar.native
    def symbolic_weight(x: Tensor["B", "N"], w: Tensor["N", 3]) -> Tensor["B", 3]:
        return x @ w

    with pytest.raises(ExportError, match="symbolic shape"):
        export(symbolic_weight, (x, torch.randn(8, 3)), weights=["w"])

    @truestar.native
    def noisy(x: Tensor["B", 8]) -> Tensor["B", 8]:
        return x + ops.randn((x.shape[0], 8))

    with pytest.raises(ExportError, match="random numbers"):
        export(noisy, (x,))


def test_runs_in_a_fresh_process_without_layers_or_torch_export(tmp_path):
    p, s = CNN.init(seed=1), cnn_state()
    path = tmp_path / "cnn.tsx"
    export(cnn_classify, (p, s, torch.randn(3, 1, 8, 8)), str(path), weights=["p", "s"])
    x = torch.randn(5, 1, 8, 8)
    torch.save(x, tmp_path / "in.pt")
    torch.save(list(cnn_classify(p, s, x)), tmp_path / "want.pt")
    code = textwrap.dedent("""
        import sys
        import torch
        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.startswith(("truestar.nn", "truestar.frontend.translate")):
                    raise ImportError(f"blocked {name}")
        sys.meta_path.insert(0, Block())
        def refuse(*a, **k):
            raise AssertionError("torch.export was called")
        torch.export.export = refuse
        from truestar.export import load
        r = load(sys.argv[1], cast_outputs=False)
        got, want = r(torch.load(sys.argv[2])), torch.load(sys.argv[3])
        ok = all(g.dtype == w.dtype and torch.equal(g, w) for g, w in zip(got, want))
        print("OK" if ok else "DIFFER")
    """)
    env = dict(os.environ, PYTHONPATH=SRC, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([sys.executable, "-c", code, str(path), str(tmp_path / "in.pt"), str(tmp_path / "want.pt")],
                          cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", proc.stdout + proc.stderr


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compiled_executor_is_bitwise_and_verified_on_its_first_call(tmp_path, device):
    if device == "cpu":
        pytest.importorskip("numba")
    elif not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from truestar.compiler import CompiledExecutor

    ex = CompiledExecutor(device, "float32")

    @truestar.native(executor=ex)
    def predict(p: MLP.spec, x: Tensor["B", 8]) -> Tensor["B", 3]:
        return MLP(p, x)

    @truestar.native(executor=ex)
    def classify(p: CNN.spec, s: CNN.state_spec, x: Tensor["B", 1, 8, 8]):
        logits, _ = CNN(p, x, state=s)
        return logits.argmax(-1), logits

    def on(tree):
        return {k: on(v) for k, v in tree.items()} if isinstance(tree, dict) else tree.to(device)

    p, pc, s = MLP.init(seed=0), CNN.init(seed=1), cnn_state()
    for fn, weights, args, x in ((predict, ["p"], (p,), torch.randn(5, 8)),
                                 (classify, ["p", "s"], (pc, s), torch.randn(5, 1, 8, 8))):
        path = tmp_path / f"{fn.name}.tsx"
        dargs, dx = tuple(on(a) for a in args), x.to(device)
        res = export(fn, dargs + (dx[:3],), str(path), weights=weights, executors=[device])
        (chk,) = res.evidence["executor_checks"]
        assert chk["bitwise"] and chk["first_call_verified"], chk
        got, want = load(str(path), executor=device)(dx), fn(*dargs, dx)   # weights stored on the CPU
        assert same(got, list(want) if isinstance(want, tuple) else [want])
    # weights compiled as params: the compiler may specialize on them; still verified, close, own bits
    got = load(str(path), executor=device, fold_weights=True)(dx)
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], rtol=1e-5, atol=1e-6)


def test_cli_exports_a_native_model_file(tmp_path, capsys):
    model = tmp_path / "native_model.py"
    model.write_text(textwrap.dedent("""
        import torch
        import truestar
        from truestar import Tensor, nn

        net = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 2))

        @truestar.native
        def predict(p: net.spec, x: Tensor["B", 6]) -> Tensor["B", 2]:
            return net(p, x)

        def get_model():
            return predict

        def get_inputs():
            return net.init(seed=0), torch.randn(4, 6)
    """), encoding="utf-8")
    out = tmp_path / "m.tsx"
    assert cli_main(["export", str(model), "-o", str(out), "--weights", "p", "--size", "B=3"]) == 0
    text = capsys.readouterr().out
    assert "check second_B: shapes [[3, 6]]" in text and "PASS" in text
    assert load(str(out)).evidence["graph"] == "native"
    assert cli_main(["export", str(model), "-o", str(tmp_path / "n.tsx"), "--weights", "p", "--static-batch"]) == 2
    assert cli_main(["export", str(model), "-o", str(tmp_path / "n.tsx"), "--size", "B"]) == 2


def test_export_native_refuses_a_torch_module():
    with pytest.raises(ExportError, match="native function"):
        export_native(torch.nn.Linear(2, 2), (torch.randn(2, 2),))
