"""Text, retrieval, speech and vision language models built from configs (random weights, nothing
downloaded): import against PyTorch float64, the compiled CPU float32 program verified on its first
call, and one training step's gradient against torch.autograd in float64. See
docs/MODEL_COVERAGE.md ("Text, retrieval, speech and vision language models") and
scripts/text_coverage.py."""

import copy
import warnings

import pytest
import torch

transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("measured on transformers 5.24 (the 4.x cache, mask and vision language code differ)",
                allow_module_level=True)

from truestar import ir  # noqa: E402
from truestar import testing_hf_text as T  # noqa: E402
from truestar.ir.split_import import ProgramChain  # noqa: E402

KNOWN = T.available()
NAMES = sorted(n for n in KNOWN if n not in T.KNOWN_GAPS_TEXT)
GAPS = sorted(n for n in KNOWN if n in T.KNOWN_GAPS_TEXT)


def _to64(xs):
    return tuple(x.double() if x.is_floating_point() else x for x in xs)


def _rel(got, want):
    scale = want.double().abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


_PROGRAMS = {}


def _program(name):
    if name not in _PROGRAMS:
        model, args = T.build(name, batch=2)
        m64 = copy.deepcopy(model).double()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prog = ir.import_module(m64, _to64(args), dynamic_shapes=T.dynamic_shapes(model.kind, args))
        _PROGRAMS[name] = (m64, prog)
    return _PROGRAMS[name]


def _batches(name, dynamic, fixed):
    return dynamic if T.kind_of(name) in T.DYNAMIC_BATCH else fixed


@pytest.mark.parametrize("name", NAMES)
def test_import_matches_pytorch_float64(name):
    m64, prog = _program(name)
    # a ProgramChain (Idefics and SmolVLM on transformers 5.0 to 5.22, whose vision embeddings index
    # with a boolean mask) has fixed shapes and no symbols of its own
    assert ("B" in getattr(prog, "symbols", {})) == (T.kind_of(name) in T.DYNAMIC_BATCH)
    for batch, seed in _batches(name, ((2, 1), (5, 2)), ((2, 1),)):
        _, xs = T.build(name, batch=batch, seed=seed)
        xs = _to64(xs)
        with torch.no_grad(), ir.reference.exact_float32_casts():
            want = m64(*xs)
        got = ir.run(prog, *xs)
        got = got if isinstance(got, (list, tuple)) else [got]
        assert len(got) == len(want)
        for g, w in zip(got, want):
            assert g.shape == w.shape
            assert _rel(g, w) < 1e-10, (name, batch, _rel(g, w))


@pytest.mark.parametrize("name", NAMES)
def test_compiled_cpu_float32_is_verified_on_first_call_with_no_fallback(name):
    from truestar.compiler import compile_program

    _, prog = _program(name)
    cp = compile_program(prog, "cpu", "float32")
    for batch, seed in _batches(name, ((3, 5), (2, 6)), ((2, 5),)):
        _, xs = T.build(name, batch=batch, seed=seed)
        outs = cp(list(xs))             # verified against the float64 reference on the first call
        want = ir.run(prog, *_to64(xs))
        want = want if isinstance(want, (list, tuple)) else [want]
        assert _rel(outs[0], want[0]) < 1e-3
    assert cp.report.kernels
    assert not cp.report.fallbacks, [f["ops"] for f in cp.report.fallbacks]


@pytest.mark.parametrize("name", NAMES)
def test_one_training_step_gradient_matches_torch_autograd(name):
    """Every trainable weight (a tied weight once) against torch.autograd, both float64, bar 1e-10
    relative to the largest gradient entry; output 0 (the decode step's logits, the sentence
    embedding, the audio hidden states) under a random cotangent."""
    from truestar.ir.autodiff import grad

    m64, prog = _program(name)
    _, xs = T.build(name, batch=2, seed=3)
    xs = _to64(xs)
    if isinstance(prog, ProgramChain):     # transformers 5.0 to 5.22 (see the import test): not differentiated
        with pytest.raises(ir.IRError) as info:
            grad(prog, wrt=[n for n, _ in m64.named_parameters()][:1], of=[0], seed="input")
        assert info.value.code == "TS023" and "ProgramChain" in str(info.value)
        return
    sd = m64.state_dict(keep_vars=True)
    params = {v.name: sd[v.name] for v in prog.params
              if v.name in sd and isinstance(sd[v.name], torch.nn.Parameter) and sd[v.name].requires_grad}
    names = list(params)
    assert {id(p) for p in params.values()} == {id(p) for p in m64.parameters() if p.requires_grad}
    out0 = ir.run(prog, *xs)
    out0 = (out0 if isinstance(out0, (list, tuple)) else [out0])[0]
    cot = torch.randn(out0.shape, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    got = ir.run(grad(prog, wrt=names, of=[0], seed="input"), *xs, cot)[len(prog.outputs):]
    m64.zero_grad(set_to_none=True)
    with ir.reference.exact_float32_casts():
        m64(*xs)[0].backward(cot)
    scale = max(params[n].grad.abs().max().item() for n in names if params[n].grad is not None)
    for n, g in zip(names, got):
        want = params[n].grad
        want = torch.zeros_like(g) if want is None else want
        assert (g - want).abs().max().item() / scale < 1e-10, (name, n)


@pytest.mark.parametrize("name", GAPS)
def test_known_gaps_are_refused_with_the_model_line(name):
    """torch.export cannot trace these at a fixed image size; the refusal names the model line
    (before: torch's GuardOnDataDependentSymNode with only torch internal frames on top)."""
    from truestar.ir.core import UnsupportedOpError

    model, args = T.build(name, batch=2)
    with pytest.raises(UnsupportedOpError) as info:
        ir.import_module(copy.deepcopy(model).double(), _to64(args),
                         dynamic_shapes=T.dynamic_shapes(model.kind, args))
    msg = str(info.value)
    assert msg.startswith("torch.export cannot trace TextWrap: ") and "nothing was imported" in msg
    assert type(info.value.__cause__).__name__ == "GuardOnDataDependentSymNode"


def test_the_placeholder_count_check_left_on_imports_as_a_require():
    """LLaVA with transformers' runtime check on: refused before cover4, now the check is a require
    (TS505 on a prompt whose image tokens do not match the features)."""
    if "llava" not in KNOWN:
        pytest.skip("needs the llava model type")
    model, args = T.build("llava", batch=2)
    model.disable_check = False
    m64, a64 = copy.deepcopy(model).double(), _to64(args)
    prog = ir.import_module(m64, a64)
    assert any(n.op == "require" for n in prog.nodes)
    with torch.no_grad(), ir.reference.exact_float32_casts():
        want = m64(*a64)
    want = want if isinstance(want, (tuple, list)) else (want,)
    got = ir.run(prog, *a64)
    assert all((g - w).abs().max() <= 1e-10 * w.abs().max().clamp_min(1e-300) for g, w in zip(got, want))


def test_every_family_is_measured():
    """On a transformers that knows them all (5.24 in docs/MODEL_COVERAGE.md), every family is
    either tested above or listed as a gap with its reason."""
    assert set(KNOWN) == set(NAMES) | set(GAPS)
    assert set(T.KNOWN_GAPS_TEXT) <= set(T.MODELS_TEXT)
    for name in T.MODELS_TEXT:
        assert T.kind_of(name) in ("seq2seq", "speech_decode", "embed", "audio", "vlm")


# ----------------------------------------------------------------------------- image layouts (ir/hf_vision.py, coverage 3)

VISION = [n for n in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "idefics2", "idefics3", "smolvlm") if n in KNOWN]


@pytest.mark.parametrize("name", VISION)
def test_the_vision_lowering_is_undone_after_the_export(name):
    import sys
    from truestar.ir import hf_vision

    model, args = T.build(name, batch=2)
    layers = hf_vision.lowerable(model)
    assert layers
    mods = dict(model.named_modules())
    before = {p: dict(mods[p].__dict__) for p, _ in layers}
    fns = {(m, f): getattr(m, f) for m in {sys.modules[type(mods[p]).__module__] for p, _ in layers}
           for f in hf_vision.LAYOUT_FNS if hasattr(m, f)}
    with pytest.raises(RuntimeError, match="stop"), hf_vision.lowered(model):
        raise RuntimeError("stop")
    assert all(set(mods[p].__dict__) == set(before[p]) for p, _ in layers)
    assert all(getattr(m, f) is old for (m, f), old in fns.items())


@pytest.mark.parametrize("name", [n for n in VISION if n.startswith(("idefics", "smolvlm"))])
def test_a_padding_image_raises_as_the_model_does(name):
    """The model drops an image of zeros, so the prompt's image tokens have no features and it
    raises. The program raises too, naming the image, interpreted and compiled."""
    from truestar.compiler import compile_program
    from truestar.ir.require import RuntimeRequirementError

    m64, prog = _program(name)
    ids, pixels = _to64(T.build(name, batch=2, seed=4)[1])
    zeroed = pixels.clone()
    zeroed[1] = 0.0
    with torch.no_grad(), pytest.raises(Exception):     # noqa: B017  (masked_scatter runs out of features)
        m64(ids, zeroed)
    with pytest.raises(RuntimeRequirementError, match=r"all zero.*index \(1,\) of \(2,\)"):
        ir.run(prog, ids, zeroed)
    cp = compile_program(prog, "cpu", "float32")
    cp([ids, pixels.float()])
    with pytest.raises(RuntimeRequirementError, match="all zero"):
        cp([ids, zeroed.float()])


@pytest.mark.parametrize("name", [n for n in VISION if n.startswith("qwen")])
def test_an_image_grid_that_is_an_input_is_still_refused_at_the_model_line(name):
    from truestar.ir.core import UnsupportedOpError

    model, _ = T.build(name, batch=1)
    visual = model.model.model.visual
    vc = model.model.config.vision_config
    patches = torch.randn(16, 3 * vc.temporal_patch_size * vc.patch_size ** 2)

    class Visual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = visual

        def forward(self, x, grid):
            return self.visual(x, grid_thw=grid).pooler_output

    with pytest.raises(UnsupportedOpError) as info:
        ir.import_module(Visual(), (patches, torch.tensor([[1, 4, 4]])))
    assert "nothing was" in str(info.value)

    class Fixed(Visual):
        def forward(self, x):
            return self.visual(x, grid_thw=torch.tensor([[1, 2, 8]])).pooler_output

    m64, x64 = copy.deepcopy(Fixed()).double(), patches.double()       # a grid that is not square
    prog = ir.import_module(m64, (x64,))
    # Qwen3 VL computes the weights that resample its position table in float32, and the program
    # holds those bits. exact_float32_casts would recompute them in float64 on the PyTorch side
    # (7e-8 apart), so there the function runs outside of it: both sides read the model's weights.
    import sys
    from torch.overrides import _pop_mode_temporarily
    mod, fn = sys.modules[type(visual).__module__], "get_vision_interpolation_indices_and_weights"
    original = getattr(mod, fn, None)

    def in_float32(*a, **k):
        with _pop_mode_temporarily():
            return original(*a, **k)
    try:
        if original is not None:
            setattr(mod, fn, in_float32)
        with torch.no_grad(), ir.reference.exact_float32_casts():
            want = m64(x64)
    finally:
        if original is not None:
            setattr(mod, fn, original)
    assert _rel(ir.run(prog, x64)[0], want) < 1e-10
