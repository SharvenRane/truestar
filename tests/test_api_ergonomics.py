"""Small API additions a newcomer reaches for: nn.save_params / nn.load_params, Step.verification(),
Engine.generate / Engine.text (docs/PORTING.md, docs/tutorials/)."""

import torch
import pytest

import truestar
from truestar import Tensor, nn, optim


def _leaves(tree, prefix=""):
    for k in sorted(tree):
        v = tree[k]
        yield from _leaves(v, prefix + k + ".") if isinstance(v, dict) else [(prefix + k, v)]


def test_save_and_load_params_round_trip_bits_and_dtypes(tmp_path):
    net = nn.Sequential(nn.Linear(4, 8), nn.TransformerBlock(8, 2), nn.Linear(8, 3))
    p = net.init(seed=0)
    p["2"]["b"] = p["2"]["b"].to(torch.bfloat16)
    path = str(tmp_path / "w.safetensors")
    nn.save_params(path, p)
    q = nn.load_params(path)
    a, b = list(_leaves(p)), list(_leaves(q))
    assert [k for k, _ in a] == [k for k, _ in b]
    for (k, x), (_, y) in zip(a, b):
        assert x.dtype == y.dtype and torch.equal(x.view(torch.uint8), y.view(torch.uint8)), k
    from truestar.interop.safetensors import load_file
    assert "0.w" in load_file(path, mmap=False)          # plain dotted names


@pytest.mark.parametrize("bad", [torch.zeros(2), {"a.b": torch.zeros(1)}, {"a": [torch.zeros(1)]}, {1: torch.zeros(1)}])
def test_save_params_refuses_what_it_cannot_round_trip(tmp_path, bad):
    with pytest.raises(TypeError):
        nn.save_params(str(tmp_path / "x.safetensors"), bad)


NET = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 2))


@truestar.native
def _loss(p: NET.spec, x: Tensor["B", 6], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(NET(p, x), y)


def test_verification_on_the_reference_executor():
    step = truestar.train_step(_loss, optim.SGD(lr=0.1))
    v = step.verification()
    assert v == {"executor": "reference", "programs": 0, "verified": True, "max_error": 0.0}


def test_verification_on_the_compiled_executor_before_and_after_a_step():
    pytest.importorskip("numba")
    step = truestar.train_step(_loss, optim.SGD(lr=0.1), executor="cpu")
    assert step.verification()["verified"] is False          # nothing has run yet
    ts = step.init(NET.init(seed=0))
    x = torch.randn(4, 6)
    ts, _ = step(ts, x, x[:, :2].argmax(-1))
    v = step.verification()
    assert v["verified"] is True and v["programs"] >= 1 and 0.0 <= v["max_error"] < 1e-3
    assert v["executor"].startswith("compiled:cpu")


def test_engine_generate_matches_submit_and_text():
    from truestar.serve import Engine, Request, StepRunner, TinyLM, config, encode

    model = TinyLM(config("tiny"))
    eng = Engine(model, runner=StepRunner(model, "reference"))
    seq = eng.generate("Hi", max_tokens=4)
    ref = eng.submit(Request(encode("Hi"), max_tokens=4))
    eng.run_until_idle()
    assert seq.finish is not None and len(seq.out) == 4 and seq.out == ref.out
    assert eng.text(seq) == bytes(t for t in seq.out if t < 256).decode("utf-8", "replace") or \
        any(t >= 256 for t in seq.out)
    assert eng.generate(list(encode("Hi")), max_tokens=4).out == seq.out
