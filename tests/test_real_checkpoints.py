"""Published small checkpoints end to end (coverage 2, 2026-11-28): the most downloaded kinds of model.

all-MiniLM-L6-v2 and all-mpnet-base-v2 (mean pooled sentence embeddings), bge-small-en-v1.5 (first
token embeddings) and ms-marco-MiniLM-L6-v2 (a cross encoder with its classification head), with
their real weights and their own tokenizer on real sentences (``truestar.testing_real``). One
imported program per model serves every batch size and sequence length; it equals the PyTorch
model in float64, and the compiled float32 program runs with no float64 CPU fallback.

Nothing is downloaded: a checkpoint that is not in the local Hugging Face cache is skipped
(``python -c "from truestar.testing_real import fetch; fetch('minilm')"`` gets one).
"""

import copy
import warnings

import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import ir                                    # noqa: E402
from truestar.testing_real import CHECKPOINTS, load       # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

VALUE_TOL = 1e-10     # as the config built sweeps (tests/test_hf_models.py)
_CACHE = {}


def _program(name):
    if name not in _CACHE:
        got = load(name, batch=3)
        if got is None:
            pytest.skip(f"{CHECKPOINTS[name][0]} is not in the local Hugging Face cache")
        model, args = got
        m64 = copy.deepcopy(model).double()
        B = torch.export.Dim("B", min=1, max=64)
        T = torch.export.Dim("T", min=2, max=256)
        prog = ir.import_module(m64, args, dynamic_shapes=tuple({0: B, 1: T} for _ in args))
        _CACHE[name] = (model, m64, prog)
    return _CACHE[name]


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_one_program_serves_every_batch_and_length_and_equals_pytorch_float64(name):
    _, m64, prog = _program(name)
    lengths = set()
    for batch, offset in ((3, 0), (5, 2), (1, 4), (2, 3)):
        _, xs = load(name, batch=batch, offset=offset)
        lengths.add(xs[0].shape[1])
        with torch.no_grad(), ir.reference.exact_float32_casts():
            want = m64(*xs)[0]
        got = ir.run(prog, *xs)[0]
        assert got.shape == want.shape
        rel = ((got - want).abs().max() / want.abs().max()).item()
        assert rel < VALUE_TOL, (name, batch, rel)
    assert len(lengths) > 1     # the sequence length really varied


def test_cross_encoder_ranks_the_relevant_passage_first():
    """The real weights do the real task: for each query the passage that answers it scores higher."""
    _, _, prog = _program("cross_encoder")
    _, xs = load("cross_encoder", batch=4)
    s = ir.run(prog, *xs)[0][:, 0]
    assert s[0] > s[1] + 5 and s[2] > s[3] + 5


def test_embeddings_are_unit_vectors_and_related_sentences_are_closer():
    _, _, prog = _program("minilm")
    _, xs = load("minilm", batch=5)
    e = ir.run(prog, *xs)[0]
    assert (e.norm(dim=-1) - 1).abs().max().item() < 1e-12
    sim = e @ e.T
    # "How many people live in Berlin?" is nearest to the sentence about Berlin's population
    assert sim[2, 4] > max(sim[2, 0], sim[2, 1], sim[2, 3]) + 0.2


@pytest.mark.parametrize("name", ["minilm", "bge_small", "cross_encoder"])
def test_compiled_float32_program_has_no_fallback_and_is_as_close_to_float64_as_pytorch(name):
    """compile_program verifies its first call against the float64 reference itself. Measured
    2026-11-28 against the float64 model: Truestar 2.5e-8, 3.1e-8, 4.9e-7; PyTorch float32 9.6e-8,
    1.0e-7, 3.3e-6 (MiniLM, BGE small, the cross encoder's logits)."""
    from truestar.compiler import compile_program
    model, m64, prog = _program(name)
    cp = compile_program(prog, "cpu", "float32")
    _, xs = load(name, batch=3)
    got = cp(list(xs))[0]
    assert cp.report.fallbacks == []
    with torch.no_grad():
        w32 = model(*xs)[0]
        w64 = m64(*xs)[0]
    ours = (got.double() - w64).abs().max().item()
    theirs = (w32.double() - w64).abs().max().item()
    scale = w64.abs().max().item()
    assert ours < 1e-6 * max(scale, 1.0), (name, ours)
    assert ours < 4 * theirs + 1e-7, (name, ours, theirs)
