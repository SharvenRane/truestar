"""The 40 most used public names have full docstrings (Args, Returns, Example; Raises when they refuse
with codes), and every ``Example:`` section in a public docstring runs (scripts/gen_api_reference.py
MODULES).

Docstring form, one section per header line, the body indented four spaces under it:

    One line summary.

    Args:
        x: what it is.
    Returns:
        what comes back.
    Raises:
        TS861: when ...
    Example:
        import torch
        from truestar import nn
        ...

An Example is a complete script (its own imports) that runs on a CPU in a few seconds; it may assert.
The Examples of public methods and properties run too. An Example that needs CUDA or an optional
package names it on a line of its own, ``# needs: cuda`` or ``# needs: onnxruntime`` (several names
separated by commas); it is skipped, with that reason, where one is missing.
"""

import importlib.util
import inspect
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

# Picked 2026-11-28 by qualified uses in examples/, docs/ and tests/ (the duplicates truestar.native and
# frontend.grad, and names whose docstrings were already long, left out).
FULL = [
    "truestar.native", "truestar.check", "truestar.grad", "truestar.value_and_grad", "truestar.fit",
    "truestar.torch_op", "truestar.Tensor",
    "truestar.nn.Linear", "truestar.nn.Sequential", "truestar.nn.GELU", "truestar.nn.Conv2d", "truestar.nn.ReLU",
    "truestar.nn.LayerNorm", "truestar.nn.Embedding", "truestar.nn.cross_entropy", "truestar.nn.Dropout",
    "truestar.nn.GroupNorm", "truestar.nn.MaxPool2d", "truestar.nn.TransformerBlock",
    "truestar.nn.MultiHeadAttention", "truestar.nn.layer", "truestar.nn.mse", "truestar.nn.RMSNorm",
    "truestar.optim.AdamW", "truestar.optim.SGD", "truestar.optim.Adam", "truestar.optim.warmup_cosine",
    "truestar.ops.attention", "truestar.ops.softmax", "truestar.ops.reshape", "truestar.ops.sum", "truestar.ops.linear",
    "truestar.compiler.CompiledExecutor", "truestar.export.load", "truestar.lora.wrap",
    "truestar.models.from_pretrained", "truestar.data.Loader",
    "truestar.serve.Engine", "truestar.serve.StepRunner", "truestar.serve.config",
]
# Round 4 (2026-11-29): the next 80 by the same count.
FULL2 = [
    "truestar.train_step",
    "truestar.ops.tanh",
    "truestar.export.export",
    "truestar.optim.Muon",
    "truestar.nn.Tanh",
    "truestar.ops.relu",
    "truestar.codes.slug",
    "truestar.nn.ConvTranspose2d",
    "truestar.ops.zeros",
    "truestar.nn.Conv3d",
    "truestar.pipeline_step",
    "truestar.nn.SiLU",
    "truestar.available_backends",
    "truestar.ops.rand",
    "truestar.nn.Flatten",
    "truestar.nn.MaxPool3d",
    "truestar.debug",
    "truestar.nn.AvgPool2d",
    "truestar.lora.LoRAError",
    "truestar.verified_autotune",
    "truestar.ops.dropout",
    "truestar.ops.debug_print",
    "truestar.optim.Adafactor",
    "truestar.ops.exp",
    "truestar.nn.AdaptiveAvgPool2d",
    "truestar.assert_derived_close",
    "truestar.optim.RMSprop",
    "truestar.ops.sqrt",
    "truestar.ops.log",
    "truestar.ops.expm1",
    "truestar.nn.Conv1d",
    "truestar.optim.EMA",
    "truestar.ops.sigmoid",
    "truestar.ops.randn",
    "truestar.ops.mean",
    "truestar.ops.index_copy",
    "truestar.ops.gelu",
    "truestar.ops.checkpoint",
    "truestar.nn.save_params",
    "truestar.nn.accuracy",
    "truestar.nn.AvgPool3d",
    "truestar.optim.warmup",
    "truestar.optim.param_groups",
    "truestar.optim.Adagrad",
    "truestar.ops.rsqrt",
    "truestar.ops.cat",
    "truestar.ops.argmax",
    "truestar.nn.xavier_uniform",
    "truestar.nn.trunc_normal",
    "truestar.nn.inline",
    "truestar.nn.auroc",
    "truestar.nn.BatchNorm",
    "truestar.nn.Activation",
    "truestar.models.ModelLoadError",
    "truestar.lora.load_adapters",
    "truestar.optim.cosine_restarts",
    "truestar.ops.where",
    "truestar.ops.batch_norm",
    "truestar.nn.hook",
    "truestar.nn.document_mask",
    "truestar.nn.document_ids",
    "truestar.nn.MLP",
    "truestar.nn.Layer",
    "truestar.lora.verify_merge",
    "truestar.lora.assert_bitwise",
    "truestar.grad_check",
    "truestar.customop.SlowPathWarning",
    "truestar.codes.severity",
    "truestar.optim.step_decay",
    "truestar.optim.one_cycle",
    "truestar.optim.clip_by_global_norm",
    "truestar.optim.Lion",
    "truestar.ops.rms_norm",
    "truestar.ops.randint",
    "truestar.ops.log_softmax",
    "truestar.ops.cos",
    "truestar.ops.cast",
    "truestar.ops.arange",
    "truestar.ops.abs",
    "truestar.nn.summary",
]
SECTION = re.compile(r"^(Args|Returns|Raises|Example):\s*$", re.M)


def _gen():
    spec = importlib.util.spec_from_file_location("gen_api_reference", os.path.join(ROOT, "scripts", "gen_api_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _gen()


def _obj(qual):
    mod, _, name = qual.rpartition(".")
    return getattr(G._import(mod), name)


def sections(doc):
    """{header: body} of a cleaned docstring."""
    out, cur = {}, None
    for line in (doc or "").splitlines():
        m = SECTION.match(line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        if cur is not None:
            if line.strip() and not line.startswith("    "):
                cur = None
                continue
            out[cur].append(line[4:] if line.startswith("    ") else "")
    return {k: "\n".join(v).strip("\n") for k, v in out.items()}


def _examples():
    found = []
    for modname, _, _ in G.MODULES:
        for e in G.describe(modname)[1]:
            ex = sections(e["doc"]).get("Example")
            if ex:
                found.append((f"{modname}.{e['name']}", ex))
            for mname, _kind, _sig, mdoc in e["members"]:
                ex = sections(mdoc).get("Example")
                if ex:
                    found.append((f"{modname}.{e['name']}.{mname}", ex))
    return found


NEEDS = re.compile(r"^\s*#\s*needs:\s*(.+?)\s*$", re.M)


def needs(code):
    """The names on the ``# needs:`` lines of an Example: "cuda" or importable package names."""
    return [n.strip() for m in NEEDS.finditer(code) for n in m.group(1).split(",") if n.strip()]


def missing(names):
    """The reason an Example cannot run here, or None: the first name of ``names`` that is not available."""
    for n in names:
        if n == "cuda":
            import torch
            if not torch.cuda.is_available():
                return "needs CUDA"
        elif importlib.util.find_spec(n) is None:
            return f"needs the optional package {n}"
    return None


def test_there_are_forty_distinct_names():
    assert len(FULL) == 40 and len(set(FULL)) == 40


def test_there_are_eighty_more_distinct_names():
    assert len(FULL2) == 80 and len(set(FULL2)) == 80 and not set(FULL) & set(FULL2)


@pytest.mark.parametrize("qual", FULL + FULL2)
def test_full_docstring(qual):
    doc = inspect.cleandoc(_obj(qual).__doc__ or "")
    s = sections(doc)
    for need in ("Args", "Returns", "Example"):
        assert s.get(need, "").strip(), f"{qual}: no {need}: section"
    assert len(doc.splitlines()[0]) <= 110, f"{qual}: summary line too long"
    for code in re.findall(r"\bTS\d{3,4}\b", s.get("Raises", "")):
        from truestar.codes import CODES
        assert code in CODES, f"{qual}: Raises names {code}, which is not a code"


EXAMPLES = _examples()
EXAMPLE_TIMEOUT = 300          # seconds per Example, a guard; each one is meant to take a few


def test_needs_lines_are_read():
    code = "import torch\n# needs: cuda, onnxruntime\nx = 1\n"
    assert needs(code) == ["cuda", "onnxruntime"]
    assert needs("x = 1  # needs is only read on a line of its own\n") == []
    assert missing(["no_such_package_for_the_example_test"]) == \
        "needs the optional package no_such_package_for_the_example_test"
    assert missing(["torch"]) is None


def test_method_examples_are_collected():
    assert all(q.count(".") >= 1 for q, _ in EXAMPLES)
    members = {f"{m}.{e['name']}.{n}" for m, _, _ in G.MODULES for e in G.describe(m)[1]
               for n, _k, _s, d in e["members"] if sections(d).get("Example")}
    assert members <= {q for q, _ in EXAMPLES}


def test_every_full_name_has_a_runnable_example():
    names = {q for q, _ in EXAMPLES}
    assert set(FULL + FULL2) <= names, sorted(set(FULL + FULL2) - names)


@pytest.mark.parametrize("qual,code", EXAMPLES, ids=[q for q, _ in EXAMPLES])
def test_docstring_example_runs(qual, code, tmp_path):
    want = needs(code)
    why = missing(want)
    if why:
        pytest.skip(f"{qual}: {why}")
    path = tmp_path / "example.py"
    path.write_text(code + "\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONIOENCODING="utf-8")
    if "cuda" not in want:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        r = subprocess.run([sys.executable, str(path)], cwd=str(tmp_path), env=env, capture_output=True, text=True,
                           timeout=EXAMPLE_TIMEOUT)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{qual}: the Example ran over {EXAMPLE_TIMEOUT} seconds")
    last = (r.stderr.strip().splitlines() or [""])[-1]
    assert r.returncode == 0, f"{qual}: {last}\n{r.stderr[-1500:]}"
