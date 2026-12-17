"""No op is registered twice by accident.

The registries (import handlers, lowering, shape, gradient and kernel rules, reference
implementations) are plain dicts: the later registration replaces the earlier one without a word, so
two branches that each add a handler for the same op merge with no conflict. It happened on
2026-11-28: coverage 2 (importer_current.py) and the complex import (importer_complex.py) both
registered these three, and the one imported later won:

* ``aten.hann_window.*``: the table lost torch's own float32 bits (importer_current.py kept);
* ``aten.atan2.default``: a compiled torch.atan2 fell back to float64 (importer_current.py kept);
* ``aten.unfold.default``: importer_complex.py kept, its dim may be symbolic.

tests/_registry_guard.py imports every truestar module in a fresh process with every top level
UPPERCASE dict wrapped and reports each key registered a second time (``replaces``: the second wins;
``ignored``: a setdefault that found the key taken). Each one must be in ALLOWED with its reason. A
new entry here means someone read both registrations and says which one must win.
"""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
H, LOWER = "truestar.ir.importer.HANDLERS", "truestar.compiler.lower.RULES"
_WRAPS = "the second handler takes the symbolic or refused cases and calls the first for the rest"
_FOLDS = "importer_gen wraps the first handler: a call on constants is folded, the rest goes to it"
_APPENDS = "TABLE holds a tuple of candidates per op and is filled one candidate at a time"
_FILLED = "a placeholder in the literal, filled with the Mamba 2 parameter list right below it"

# (registry, key, module of the second registration) -> why the second registration is right
ALLOWED = {
    (H, "aten.chunk.default", "truestar.ir.importer"): _WRAPS,
    (H, "aten.split.Tensor", "truestar.ir.importer"): _WRAPS,
    (H, "aten.split.sizes", "truestar.ir.importer"): _WRAPS,
    (H, "aten.split_with_sizes.default", "truestar.ir.importer"): _WRAPS,
    (H, "aten.index.Tensor", "truestar.ir.importer"): "refuses a boolean mask, then calls the first handler",
    (H, "aten.pow.Scalar", "truestar.ir.importer_gen"): _FOLDS,
    (H, "aten.pow.Tensor_Tensor", "truestar.ir.importer_gen"): _FOLDS,
    (H, "aten.cumsum.default", "truestar.ir.importer_gen"): _FOLDS,
    (H, "aten.convolution.default", "truestar.ir.importer_extra"):
        "1D, 3D and transposed convolutions too; the first handler (2D only) is dead",
    (H, "aten.pad.default", "truestar.ir.importer_extra"):
        "reflect, replicate and circular too; the first handler (constant only) is dead",
    (LOWER, "pow", "truestar.compiler.coverage_rules"):
        "every constant exponent and a constant base; the first rule (six exponents) is dead",
    ("truestar.ir.reference.IMPLS", "attention", "truestar.ir.reference"):
        "the same formula over blocks of query rows, so a float64 check of a long sequence fits in host "
        "memory (each row's sums unchanged; 8e53308)",
    ("truestar.ir.shapes.RULES", "random_batched", "truestar.ir.random_batched"):
        "the final rule adds the check of one key per row to the shape the first computes",
    ("truestar.testing_hf.MODELS_2026", "dinov3_vit", "truestar.testing_hf"):
        "the same model with its unused mask token frozen",
    ("truestar.ir.hf_linattn.SPECS", "BambaMixer", "truestar.ir.hf_linattn"): _FILLED,
    ("truestar.ir.hf_linattn.SPECS", "FalconH1Mixer", "truestar.ir.hf_linattn"): _FILLED,
    ("truestar.ir.hf_linattn.SPECS", "Zamba2MambaMixer", "truestar.ir.hf_linattn"): _FILLED,
    **{("truestar.fix.table.TABLE", f"aten.{op}.default", "truestar.fix.table"): _APPENDS
       for op in ("addmm", "bmm", "linear", "mm", "_softmax", "_log_softmax")},
}
# the registries a merge has collided in or can; the guard must really have seen them
MUST_IMPORT = ("truestar.ir.importer", "truestar.ir.importer_complex", "truestar.ir.importer_current",
               "truestar.ir.importer_extra", "truestar.ir.grad_rules", "truestar.ir.shapes", "truestar.ir.reference",
               "truestar.compiler.lower", "truestar.compiler.coverage_rules", "truestar.compiler.runtime")


def _walk(*extra, path=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=str(path or ""))
    p = subprocess.run([sys.executable, os.path.join(HERE, "_registry_guard.py"), SRC, *extra], env=env,
                       capture_output=True, text=True, timeout=600)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("REGISTRY_GUARD ")]
    assert p.returncode == 0 and lines, p.stderr[-3000:]
    return json.loads(lines[0][len("REGISTRY_GUARD "):])


def _unexpected(got):
    return [r for r in got["second"] if (r[0], r[1], r[3]) not in ALLOWED]


def test_no_registry_key_is_registered_twice_by_accident():
    got = _walk()
    assert not [m for m in MUST_IMPORT if m in got["failed"]], got["failed"]
    assert got["imported"] > 300 and got["registries"] > 100, got      # the walk really saw the package
    bad = _unexpected(got)
    assert not bad, "registered twice (registry, key, first module, second module, what the second does):\n" + \
        "\n".join(map(str, bad)) + "\nKeep one, or add the pair to ALLOWED with the reason the second must win."
    seen = {(r[0], r[1], r[3]) for r in got["second"]}
    stale = [k for k in ALLOWED if k not in seen and k[2] not in got["failed"]
             and k[0].rsplit(".", 1)[0] not in got["failed"]]
    assert not stale, f"ALLOWED names overrides that no longer happen: {stale}"


@pytest.mark.parametrize("op", ["aten.atan2.default", "aten.hann_window.default", "aten.hann_window.periodic",
                                "aten.unfold.default"])
@pytest.mark.parametrize("how", ["assign", "decorator", "setdefault", "update"])
def test_the_guard_reports_the_collisions_of_2026_11_28(op, how, tmp_path):
    """A module that registers one of the three ops again, in each way a registry is written to."""
    body = {"assign": f"HANDLERS[{op!r}] = again", "decorator": f"aten({op!r})(again)",
            "setdefault": f"HANDLERS.setdefault({op!r}, again)", "update": f"HANDLERS.update({{{op!r}: again}})"}[how]
    (tmp_path / "second_branch.py").write_text(
        f"from truestar.ir.importer import HANDLERS, aten\n\n\ndef again(c, a):\n    pass\n\n\n{body}\n")
    bad = _unexpected(_walk("second_branch", path=tmp_path))
    assert [(r[0], r[1], r[3], r[4]) for r in bad] == [
        (H, op, "second_branch", "ignored" if how == "setdefault" else "replaces")], bad


def _first_log_softmax_rule(L, node):
    """The log_softmax rule that was registered first and never ran, as it stood when it was removed."""
    from truestar import kernel as K
    from truestar.compiler.lower import NotLowerable
    from truestar.kernel import ir as kir
    x = L.operand(node.inputs[0])
    if x.kind != "f" or not x.shape:
        raise NotLowerable("log_softmax needs a float tensor with at least one dim")
    a = node.attrs["dim"] % len(x.shape)
    lid = len(L.lvs)
    size = x.shape[a]

    def fn(idx, lo):
        def at(ax):
            ix = list(idx)
            ix[a] = ax
            return lo(x, tuple(ix))

        r1, r2 = K.axis(f"r{lid}m", size), K.axis(f"r{lid}s", size)
        m = kir.Reduce("max", r1, at(r1))
        total = kir.Reduce("sum", r2, K.exp(at(r2) - m))
        return lo(x, idx) - m - kir.Unary("log", total)

    return L.new(x.shape, "f", fn, (x,), heavy=True, node=node)


@pytest.mark.parametrize("dim", [-1, 0, 1])
def test_the_remaining_log_softmax_rule_builds_the_kernels_of_the_removed_one(dim, monkeypatch):
    import torch
    from truestar.compiler import compile_program, lower
    from truestar.ir import import_module
    from truestar.kernel import ir as kir

    class M(torch.nn.Module):
        def forward(self, x):
            return torch.log_softmax(x * x, dim)

    x = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5) / 37 - 0.7

    def kernels():
        prog = import_module(M().eval(), (x,))
        assert "log_softmax" in {n.op for n in prog.nodes}
        cp = compile_program(prog, "cpu", "float32")
        out = cp([x])
        return [repr(kir.canonicalize(s.spec.kernel)[0]) for _, s in cp.plan.all_steps() if s.kind == "kernel"], out

    now, out = kernels()
    monkeypatch.setitem(lower.RULES, "log_softmax", _first_log_softmax_rule)
    then, out_then = kernels()
    # The remaining rule now adds the dominant entry branch (cross entropy stability, DONE_06_CESTABLE):
    # the same kernels per step, each with that branch, the removed rule's bits on every entry below one
    # half, and the same value to a few float32 units on an entry above one half.
    assert now and len(now) == len(then)
    assert all("log(" in t and "where(" not in t for t in then)
    assert all("where(" in n and "expm1(" in n for n in now)
    as_list = lambda o: list(o) if isinstance(o, (list, tuple)) else [o]  # noqa: E731
    big = torch.softmax(x * x, dim) > 0.5                 # dim 0 (three entries) has such entries
    for p, q in zip(as_list(out), as_list(out_then)):
        assert torch.equal(p[~big], q[~big])
        assert torch.allclose(p[big], q[big], rtol=0, atol=4e-7)   # a few float32 units of log p
    assert not hasattr(lower, "_log_softmax_lv")        # its only caller was the rule that never ran


def test_concatenate_is_the_cat_handler_itself():
    """The second registration (importer_gen.py) looked the cat handler up and called it with the same
    arguments. concat keeps that wrapper; concatenate is the cat handler, with its schema."""
    import torch
    import truestar.ir.importer_gen as gen
    from truestar.ir.importer import HANDLERS
    assert HANDLERS["aten.concatenate.default"] is HANDLERS["aten.cat.default"]
    assert HANDLERS["aten.concat.default"] is gen._concat
    schema = [[(a.name, str(a.type)) for a in op.default._schema.arguments]
              for op in (torch.ops.aten.cat, torch.ops.aten.concatenate, torch.ops.aten.concat)]
    assert schema[0] == schema[1] == schema[2]
    seen = []
    old = HANDLERS["aten.cat.default"]
    HANDLERS["aten.cat.default"] = lambda c, a: seen.append((c, a)) or "program"
    try:
        assert gen._concat("c", {"tensors": [], "dim": 1}) == "program" and seen == [("c", {"tensors": [], "dim": 1})]
    finally:
        HANDLERS["aten.cat.default"] = old
