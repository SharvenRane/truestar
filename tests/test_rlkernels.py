"""rl_mode removed (0.3): Truestar does not run inside PyTorch.

`truestar.rlkernels.rl_mode` was a TorchFunctionMode that routed a plain PyTorch model's ops to batch
invariant Triton kernels. It broke the destination rule (Truestar is never a backend inside PyTorch,
owner 11-25) and was removed with KernelTrace, RLModeError and its kernels; the native path is
truestar.onpolicy on CompiledExecutor(policy_invariant=True) (docs/ONPOLICY.md). These tests failed
before the removal (rl_mode importable, its TorchFunctionMode subclass present).
"""

import ast
import os

import pytest

import truestar.rlkernels as RK

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "truestar")

# TorchFunctionMode subclasses that stay (reported 12-01, not part of this removal): the importer's
# export twins, image keeping and traced import recorder, the float64 reference's exact float32
# casts, the MoE tie rule's
# stable top k, the tree check's batched matmuls. A new one fails this test and needs a decision.
KNOWN_FUNCTION_MODES = {
    ("ir/export_twins.py", "_Twins"),
    ("ir/trace_import.py", "_Recorder"),   # the traced importer (one way import, integ-next import03)
    ("ir/hf_vision.py", "_KeepEveryImage"),
    ("ir/reference.py", "exact_float32_casts"),
    ("moe/routing.py", "stable_topk"),
    ("recdiff/provenance.py", "_Fn"),   # NonfiniteWatch(backward=True) only, opt in (docs/DEBUGGER.md)
    ("softmax_stable.py", "_StableReferenceMode"),   # grad_check's float64 reference only (DONE_06_CESTABLE)
    ("parallel/tree.py", "TreeBatchedMatmul"),   # the tree check's own step only (run_step tree=True, docs/PARALLEL.md)
}


def _function_modes():
    found = set()
    for d, _, files in os.walk(SRC):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(d, f)
            with open(path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for b in node.bases:
                        name = b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", "")
                        if name == "TorchFunctionMode":
                            found.add((os.path.relpath(path, SRC).replace(os.sep, "/"), node.name))
    return found


def test_rl_mode_is_gone():
    for name in ("rl_mode", "KernelTrace", "RLModeError", "RLKernelError", "KERNEL_OPS", "available"):
        assert not hasattr(RK, name)
        with pytest.raises(AttributeError, match="policy_invariant=True"):
            getattr(RK, name)
    for mod in ("mode", "kernels", "tp"):
        assert not os.path.exists(os.path.join(SRC, "rlkernels", f"{mod}.py"))


def test_no_torch_function_mode_beyond_the_known_ones():
    found = _function_modes()
    assert not [c for c in found if c[0].startswith("rlkernels/") or c[0] == "rlpair.py"]
    assert found == KNOWN_FUNCTION_MODES, found ^ KNOWN_FUNCTION_MODES


def test_rlpair_refuses_kernels_rl_with_the_native_path():
    import torch

    from truestar.rlkernels import llama as L
    from truestar.rlpair import RL_KERNELS_REMOVED, pair_check
    m = L.make_model(seed=0, device="cpu")
    toks = torch.randint(0, L.Config().vocab, (1, 8), generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError) as e:
        pair_check(m, toks, 4, lambda mm, x, p: mm(x)[:, p - 1:-1], kernels="rl")
    assert str(e.value) == "[TS021] " + RL_KERNELS_REMOVED and "policy_invariant=True" in RL_KERNELS_REMOVED


def test_the_reference_model_still_runs_its_three_paths():
    """The plain PyTorch reference model (truestar.rlkernels.llama) stays for tests and studies."""
    from truestar.rlkernels import llama as L
    m = L.make_model(seed=0, device="cpu")
    rows = L.make_rows(3, seed=1, vocab=m.c.vocab)
    tr = L.train_logprobs(m, rows)
    pf = L.prefill_logprobs(m, rows)
    assert len(tr) == len(pf) == 3 and all(a.shape == b.shape for a, b in zip(tr, pf))
