"""Docs that run: every Python block in the READMEs and docs/*.md, and every example, run on a CPU.

    PYTHONPATH=src python scripts/check_docs_snippets.py [--only TEXT] [--json out.json]
        [--timeout 120] [--list]

What it runs, one item at a time, each in a fresh process from a temporary directory (with a copy of
examples/, so relative example paths resolve and nothing lands in the checkout):

* every fenced ```python (or ```py) block of README_DRAFT.md, README.md and docs/*.md. A block that
  stops on a NameError is run again after the blocks before it in the same file, since docs often
  build one block on the last; when that passes the block counts as running.
* every example in examples/: the shell commands its docstring lists (``truestar ...`` and
  ``python ...`` lines, with ``NAME=value`` prefixes as environment), in order, in one directory so
  ``record`` then ``diff`` or ``export`` then ``run`` work. An exit code of 0 or 1 without a Python
  traceback counts as running, since 1 is how a check reports the finding an example demonstrates.
* the code cells of examples/notebooks/*.ipynb, as one script (``%%writefile`` becomes a file write).
* the pages in PAGE_SCRIPTS (docs/PORTING.md, docs/MIGRATING.md and docs/tutorials/): every block of the page, in order,
  as one script, which must exit 0. These pages are tutorials, so a block may not lean on a name the
  reader supplies.
* the shell commands of the pages in SHELL_PAGES (README.md, docs/GETTING_STARTED.md,
  docs/DEBUGGER.md, docs/EXPORT.md, docs/TASKS.md, docs/RECORD_DIFF.md, docs/RANGE.md, docs/INVARIANCE.md,
  docs/GRAD_CHECK.md, docs/KERNEL_CHECK.md, docs/PORT_CHECK.md, docs/PROFILE.md, docs/BISECT.md,
  docs/EVAL_CERT.md, docs/CONFORM.md, docs/CHANGE_PACK.md): every ``truestar ...`` and ``python ...`` line of their plain,
  ``sh`` and ``bash`` blocks (in a transcript block, the ``$ `` lines; a ``truestar NAME:`` line is output), in page order, in one
  directory, after the page's setup code. A line exits 0, or the N of an ``# exit N`` comment on it,
  or the code SHELL_EXITS gives it, with no traceback. ``PYTHONPATH=dir`` on a line puts that folder
  in front of this checkout's src. Lines that need what a CPU box lacks are in SKIP, or in
  SHELL_NEEDS with the optional module they wait for.

The GPU is hidden with ``CUDA_VISIBLE_DEVICES=-1``, threads are capped, and each item has a timeout.
(An empty ``CUDA_VISIBLE_DEVICES=`` is not enough: with torch 2.11 on Windows the CUDA runtime still
sees the GPU, ``torch.cuda.is_available()`` is True and ``torch.cuda.device_count()`` is 0.)

Most doc blocks are sketches that use the reader's own ``model`` or ``x``. A block that fails is
checked statically (scripts/_docs_resolve.py): every truestar import, attribute and keyword
argument in it must exist. Then the status is ``fragment`` (it stopped on a NameError for a name
the reader supplies) or ``gpu`` (it stopped because CUDA is hidden); if a truestar name does not
resolve, or the error is anything else, the status is ``fail`` with the cause.

Items that cannot run here at all (schematic pseudo code, other hardware, timing runs) are listed in
SKIP with the reason; each entry matches a doc (or example) path and a piece of text from the block
or command, so it survives edits around it. Exit code: 0 when no item fails or times out, else 1.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
EXAMPLES = os.path.join(ROOT, "examples")

# (path relative to ROOT, text that appears in the block or command, category, reason)
SKIP = [
    ("docs/TPU_BACKEND.md", "from truestar.tpu import same_bits as SB", "hardware",
     "needs JAX with 64 bit types (TPU or XLA CPU) and a case's inputs the reader supplies; the runnable form is "
     "scripts/tpu_xvendor_bits.py, tested in tests/test_tpu_ieeeint.py"),
    ("docs/FRONTEND.md", "if h.sum() > 0: h = relu(h)", "schematic",
     "pseudo code of a benchmark case; the runnable version is scripts/frontend_vs_torch_compile.py"),
    ("docs/FRONTEND.md", "h = zeros(B, 32)", "schematic",
     "pseudo code of a benchmark case; the runnable version is scripts/frontend_vs_torch_compile.py"),
    ("docs/FRONTEND.md", "h = h @ w              # bug: [B, 32] @ [64, 32]", "schematic",
     "pseudo code of a benchmark case; the runnable version is scripts/frontend_vs_torch_compile.py"),
    ("docs/RANDOM.md", 'noise = torch.randn(1, 64, 2048, device="cuda")', "contrast",
     "plain PyTorch on CUDA, shown for contrast"),
    ("docs/RANDOM.md", "key = jax.random.key(42)", "contrast", "JAX code, shown for contrast"),
    ("docs/LLM.md", "k_cache: Tensor[L, \"B\", HKV", "schematic",
     "a decode program outline with `...` for its other arguments and layers"),
    ("docs/DIAGNOSTICS.md", 'dist.init_process_group("nccl")', "hardware",
     "a multi rank NCCL launch (torchrun on several GPUs)"),
    ("README_DRAFT.md", "def get_model():      # an nn.Module", "schematic",
     "the three function names of a model file, bodies left out"),
    ("docs/KERNEL_CHECK.md", "@truestar.verified_autotune(configs=[...]", "schematic",
     "a Triton kernel outline with `...` for arguments; needs CUDA and Triton"),
    ("docs/SWITCHING.md", "sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_then_cosine)", "contrast",
     "the PyTorch loop the page ports, with the reader's loader; the Truestar side runs as "
     "examples/switching/train_native.py"),
    ("docs/history/TRAINING_LOG.md", 'comm = join_from_env(device="cuda")', "hardware",
     "joins a multi process job from a launcher's environment; the CPU version runs in docs/tutorials/distributed.md"),
    ("docs/PARALLEL.md", 'comm = join_from_env(device="cuda")', "hardware",
     "joins a multi process job from a launcher's environment on GPUs; the CPU version runs in docs/tutorials/distributed.md"),
    ("docs/TRAINING.md", 'comm = join_from_env(device="cuda")', "hardware",
     "joins a multi process job from a launcher's environment (RANK, WORLD_SIZE, MASTER_ADDR); the CPU "
     "version runs in docs/tutorials/distributed.md"),
    ("README.md", "truestar check examples/check_model.py --backends cpu,cuda", "gpu",
     "a transcript of a run on a CUDA machine; the CPU form runs in docs/GETTING_STARTED.md"),
    ("docs/EXPORT.md", "truestar export rnn_model.py", "schematic",
     "the reader's recurrent model with a scan over xs; the Python form of these dynamic dims is tested in "
     "tests/test_export.py"),
    ("docs/EXPORT.md", "--dynamic extras.mask:1=T", "schematic",
     "the reader's model taking x and a dict with a mask; the Python form is tested in tests/test_export.py"),
    ("docs/EXPORT.md", "--dynamic input:1=T", "schematic",
     "the reader's sequence model whose input argument is named input; the C and ONNX forms of a named dim beyond "
     "the batch are tested in tests/test_export_c.py"),
    ("docs/EXPORT.md", "--executor cuda --verify-device", "gpu", "runs the artifact on a CUDA device"),
    ("docs/EXPORT.md", "--runtime ort:cuda", "gpu", "runs the written file in ONNX Runtime on CUDA"),
    ("docs/RECORD_DIFF.md", "--backend cuda --ops all", "gpu", "records on a CUDA device"),
    ("docs/INVARIANCE.md", "--backends cpu,cuda", "gpu", "asks for the cuda backend"),
    ("docs/GRAD_CHECK.md", "--backends cpu,cuda", "gpu", "asks for the cuda backend"),
    ("docs/PROFILE.md", "truestar profile model.py  ", "gpu", "profiles the program compiled for CUDA"),
    ("docs/PROFILE.md", "--format agent", "gpu", "profiles the program compiled for CUDA"),
    ("docs/PROFILE.md", "--crosscheck", "gpu", "profiles the program compiled for CUDA"),
    ("docs/PROFILE.md", "--tf32", "gpu", "profiles the program compiled for CUDA"),
    ("docs/BISECT.md", "truestar bisect --good", "schematic",
     "walks the reader's git history between two tags with the reader's dump script"),
    ("docs/BISECT.md", "truestar bisect --pythons", "schematic",
     "runs the reader's dump script in the reader's list of Python environments"),
    ("docs/CONFORM.md", "truestar conform model.py model.onnx", "extra",
     "needs a model.onnx and onnxruntime; the export then conform flow is tested in tests/test_conform.py"),
    ("docs/CONFORM.md", "model.tflite --runtimes", "extra", "needs a model.tflite and ai_edge_litert"),
    ("docs/CONFORM.md", "model.pte --inputs", "extra", "needs a model.pte, its calibration inputs and executorch"),
    ("docs/CONFORM.md", "truestar conform replay", "extra", "needs a golden bundle an earlier conform run wrote"),
    ("docs/CONFORM.md", "python check_outputs.py", "schematic",
     "the checker inside a golden bundle, run on the reader's device with its outputs"),
    ("docs/ROUNDING_MODEL.md", "slopecheck_sweep.py --long", "benchmark",
     "a sweep to K = 262144; the default sweep on the line before runs"),
    ("docs/INTREF.md", "truestar intref match case.npz", "schematic",
     "needs a case file holding a device's integer output; matching is tested in tests/test_intref.py"),
    ("docs/INTREF.md", "(no jobs)", "hardware",
     "reads the job cache of runs on a phone NPU; the --summary line after it runs from the recorded numbers"),
    ("examples/fix_demo.py", "--backends cuda", "gpu", "the simulated bad kernel is a CUDA addmm"),
    ("examples/rl_kernels_pair.py", "--device cuda", "gpu", "the RL kernel set runs on CUDA (Triton)"),
    ("examples/nn_mlp.py", "--bench", "benchmark", "a timing run; not run on a shared machine"),
    ("examples/nn_cnn.py", "--bench", "benchmark", "a timing run; not run on a shared machine"),
    ("examples/nn_gpt.py", "--bench", "benchmark", "a timing run; not run on a shared machine"),
]

# Small CPU inputs for the user facing sketches, so they execute and not only resolve:
# (path, text in the block, code run before the block). A block that then runs is "setup"; one
# that fails is a real failure with plausible inputs. Empty: every block that once needed one now
# carries its own small model and inputs, so it runs as written.
SETUP = []

# Names a reader cannot be expected to supply: a block that stops on one of these without importing
# it (here or in an earlier block of the same file) is missing an import.
IMPORT_NAMES = {"torch", "np", "numpy", "F", "nn", "copy", "math", "dataclass", "NamedTuple", "Dim",
                "truestar", "Tensor", "ops", "optim"}

FENCE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^`\s]*)[^`]*$")
PY_LANGS = {"python", "py", "python3"}
CMD = re.compile(r"^(?:[A-Z_][A-Z0-9_]*=\S*\s+)*(?:truestar|python)\s")
OUTPUT_HEAD = re.compile(r"^truestar(?: [a-z][a-z-]*)*:")     # "truestar port: ...", an output line
CUDA_ERRORS = ("CUDA is not available", "Torch not compiled with CUDA", "no CUDA GPUs",
               "Found no NVIDIA driver", "needs CUDA", "requires CUDA", "needs a CUDA GPU",
               "No CUDA GPUs are available", "No module named 'triton'",
               "PyTorch is not linked with support for mps devices")
RESOLVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_docs_resolve.py")


def extract_blocks(text):
    """Fenced Python blocks of a markdown text: a list of (first code line number, code)."""
    blocks, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        indent, fence, lang = m.group("indent"), m.group("fence"), m.group("info").lower()
        body, j = [], i + 1
        while j < len(lines):
            close = re.match(r"^[ \t]*" + re.escape(fence[0]) + "{%d,}[ \t]*$" % len(fence), lines[j])
            if close:
                break
            line = lines[j]
            body.append(line[len(indent):] if line.startswith(indent) else line.lstrip())
            j += 1
        if lang in PY_LANGS:
            blocks.append((i + 2, "\n".join(body) + "\n"))
        i = j + 1
    return blocks


def docstring_commands(source):
    """The shell commands an example's module docstring lists, as written (comments removed)."""
    m = re.match(r'\s*(?:[rRuU]?)("""|\'\'\')(.*?)\1', source, re.S)
    if not m:
        return []
    doc, found = m.group(2), []
    # Inline commands in backticks (possibly wrapped over lines) that name an example file, so a
    # mention like `truestar kernel` or `truestar replay RUN` is not taken for a command.
    for span in re.finditer(r"`+([^`]+?)`+", doc):
        line = " ".join(span.group(1).split())
        if CMD.match(line) and "examples/" in line:
            found.append((span.start(), line))
    # Indented command lines with no backticks on them.
    pos = 0
    for raw in doc.splitlines(keepends=True):
        if "`" not in raw and CMD.match(raw.strip()):
            found.append((pos, raw.strip()))
        pos += len(raw)
    cmds = []
    for _, line in sorted(found):
        try:
            words = shlex.split(line, comments=True, posix=True)
        except ValueError:
            continue
        if words:
            cmds.append(words)
    return cmds


def to_argv(words):
    """Shell words to (env, argv) for this interpreter: `truestar x` runs as `python -m truestar x`."""
    env, k = {}, 0
    while k < len(words) and re.match(r"^[A-Z_][A-Z0-9_]*=", words[k]):
        name, _, value = words[k].partition("=")
        if name != "PYTHONPATH":
            env[name] = value
        elif value not in ("src", "src/", ""):
            # `PYTHONPATH=src` means this checkout's src, set already; another folder goes in front of it
            parts = [x for x in value.split(":") if x not in ("src", "src/")]
            env[name] = os.pathsep.join(parts + [SRC])
        k += 1
    words = words[k:]
    if words[0] == "truestar":
        return env, [sys.executable, "-m", "truestar"] + words[1:]
    return env, [sys.executable] + words[1:]


def notebook_script(path):
    """The code cells of a notebook as one script; %%writefile cells become file writes."""
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    parts = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        first, _, rest = src.partition("\n")
        if first.startswith("%%writefile"):
            name = first.split(None, 1)[1].strip()
            parts.append("open(%r, 'w', encoding='utf-8').write(%r)" % (name, rest))
            continue
        parts.append("\n".join("# " + ln if ln.lstrip().startswith(("%", "!")) else ln
                               for ln in src.splitlines()))
    return "\n\n".join(parts) + "\n"


# Pages whose Python blocks are one program, run top to bottom as one script that must pass: no
# fragments, no sketches, nothing the reader supplies (tests/test_tutorials.py).
PAGE_SCRIPTS = ("docs/PORTING.md", "docs/MIGRATING.md", "docs/tutorials/")


# Pages whose shell commands run, in order, in one directory (see the module docstring). The value is
# Python run in that directory before the commands: the files the page's commands name that a
# reader brings (a model file, its inputs).
_EXPORT_SETUP = r'''
import shutil, subprocess, sys
shutil.copy("examples/export_model.py", "model.py")
subprocess.run([sys.executable, "model.py", "inputs.safetensors"], check=True)
open("native_model.py", "w", encoding="utf-8").write("""
import torch
import truestar
from truestar import Tensor, nn

net = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 5))


@truestar.native
def predict(p: net.spec, x: Tensor["B", "T", 20]) -> Tensor["B", "T", 5]:
    return net(p, x)


def get_model():
    return predict


def get_inputs():
    torch.manual_seed(0)
    return (net.init(seed=0), torch.randn(2, 3, 20))
""")
'''
# RECORD_DIFF.md compares before.tsrec with an after.tsrec the reader records after an upgrade;
# here the same environment records it, so the diff is identical.
_RECORD_DIFF_SETUP = r'''
import shutil, subprocess, sys
shutil.copy("examples/record_diff_model.py", "model.py")
subprocess.run([sys.executable, "-m", "truestar", "record", "model.py", "-o", "after.tsrec"], check=True)
'''
# A small model.py for the pages whose commands take the reader's model file.
_TINY_MODEL = r'''
open("model.py", "w").write("""import torch
def get_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)).eval()
def get_inputs():
    return torch.randn(3, 8)
""")
'''
# BISECT.md reads dumps two runs wrote: here two that differ in one tensor by 1e-6 (and a float64
# reference), two logprob files that differ at position 1, and the small model for `truestar bits`.
_BISECT_SETUP = _TINY_MODEL + r'''
import json, torch
from truestar.interop.safetensors import save_file
a = {"x": torch.ones(4), "y": torch.arange(4.0)}
b = {"x": torch.ones(4), "y": torch.arange(4.0) + 1e-6}
save_file(a, "run_a.safetensors"); save_file(b, "run_b.safetensors")
save_file(a, "a.safetensors"); save_file(b, "b.safetensors")
save_file({k: v.double() for k, v in a.items()}, "ref64.safetensors")
torch.save(a, "old_a.pt"); torch.save(b, "old_b.pt")   # pickle dumps of a trusted run, read with --allow-pickle
open("trainer.jsonl", "w").write(json.dumps({"tokens": [1, 2], "logprobs": [-0.5, -1.0]}) + "\n")
open("sampler.jsonl", "w").write(json.dumps({"tokens": [1, 2], "logprobs": [-0.5, -1.25]}) + "\n")
'''
# CHANGE_PACK.md compares a manifest from before an upgrade with one from after it; here both come
# from this environment (the page's Python block, without the optional saved outputs), so the verdict
# is IDENTICAL.
_CHANGE_PACK_SETUP = r'''
import torch
from truestar import changepack as cp
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4)).eval()
batches = [torch.randn(4, 8), torch.randn(4, 8)]
key = b"change-control-key"
open("key.txt", "wb").write(key + b"\n")
before = cp.manifest(model, batches, name="stack A", key=key)
cp.save(before, "before.json")
after = cp.manifest(model, batches, name="stack B", key=key)
cp.save(after, "after.json")
'''
# RELEASES.md hashes a data file and certifies a model file.
_RELEASES_SETUP = _TINY_MODEL + r'''
import torch
from truestar.interop.safetensors import save_file
save_file({"x": torch.arange(6.0).reshape(2, 3)}, "data.safetensors")
'''
# ROUNDING_MODEL.md runs files of the checkout by their paths (src/..., scripts/...).
_CHECKOUT_PATHS = r'''
import os, truestar
src = os.path.dirname(os.path.dirname(os.path.abspath(truestar.__file__)))
os.symlink(src, "src")
os.symlink(os.path.join(os.path.dirname(src), "scripts"), "scripts")
'''
SHELL_PAGES = {
    "README.md": "",
    "docs/GETTING_STARTED.md": "",
    "docs/DEBUGGER.md": "",
    "docs/EXPORT.md": _EXPORT_SETUP,
    "docs/TASKS.md": "",
    "docs/RECORD_DIFF.md": _RECORD_DIFF_SETUP,
    "docs/RANGE.md": 'import shutil; shutil.copy("examples/range_model.py", "model.py")\n',
    "docs/INVARIANCE.md": 'import shutil; shutil.copy("examples/invariance_model.py", "model.py")\n',
    "docs/GRAD_CHECK.md": 'import shutil; shutil.copy("examples/backward_model.py", "model.py")\n',
    "docs/KERNEL_CHECK.md": ('import shutil; shutil.copy("examples/kernel_reference.py", "ref.py"); '
                             'shutil.copy("examples/kernel_candidate.py", "cand.py")\n'),
    "docs/PORT_CHECK.md": ('import shutil; shutil.copy("examples/port_reference.py", "reference_model.py"); '
                           'shutil.copy("examples/port_candidate.py", "candidate_model.py")\n'),
    "docs/PROFILE.md": _TINY_MODEL,
    "docs/BISECT.md": _BISECT_SETUP,
    "docs/EVAL_CERT.md": 'import shutil; shutil.copy("examples/evalcert_mlp.py", "eval.py")\n',
    "docs/CONFORM.md": "",
    "docs/CHANGE_PACK.md": _CHANGE_PACK_SETUP,
    "docs/ERRORS.md": "",
    "docs/SWITCHES.md": "",
    "docs/ROUNDING_MODEL.md": _CHECKOUT_PATHS,
    "docs/MIGRATE_CHECK.md": _TINY_MODEL,
    "docs/RELEASES.md": _RELEASES_SETUP,
    "docs/INTREF.md": "",
    "docs/TENSOR_CORE_MODELS.md": _TINY_MODEL,
    "docs/DEVICES.md": "",
}

# (path, text in the line, exit code the page gives the line in its prose) for lines with no
# `# exit N` comment.
SHELL_EXITS = [
    ("docs/GETTING_STARTED.md", "truestar check examples/check_model.py --backends cpu", 1),
    ("docs/GETTING_STARTED.md", "python .truestar/repro/cpu_norm_0/repro.py", 1),
    ("docs/DEBUGGER.md", "PYTHONPATH=examples/splice_bad_build truestar splice good.tsrec --backend cpu", 1),
    ("docs/RANGE.md", "truestar range model.py --target", 1),
    ("docs/INVARIANCE.md", "truestar invariance model.py", 1),
    ("docs/GRAD_CHECK.md", "truestar check model.py --backward", 1),
    ("docs/KERNEL_CHECK.md", "truestar kernel ref.py cand.py", 1),
    ("docs/PORT_CHECK.md", "truestar port reference_model.py candidate_model.py", 1),
    ("docs/BISECT.md", "truestar firstdiff", 1),
    ("docs/INTREF.md", "truestar intref npu --summary", 1),
    ("docs/DEVICES.md", "truestar check examples/size_cliff.py", 1),
]

# (path, text in the line, module): the line runs when the module is installed, else it is skipped.
SHELL_NEEDS = [
    ("docs/EXPORT.md", "--to onnx -o model.onnx", "onnxruntime"),
    ("docs/EXPORT.md", "--to litert -o model.tflite", "ai_edge_litert"),
    ("docs/EXPORT.md", "--to executorch -o model.pte", "executorch"),
    ("docs/EXPORT.md", "--to coreml -o model.mlpackage", "coremltools"),
]


def shell_lines(text):
    """(line number, command) of every truestar or python command in a page's shell blocks."""
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        fence, lang = m.group("fence"), m.group("info").lower()
        close = re.compile(r"^[ \t]*" + re.escape(fence[0]) + "{%d,}[ \t]*$" % len(fence))
        body, j = [], i + 1
        while j < len(lines) and not close.match(lines[j]):
            body.append((j + 1, lines[j].strip()))
            j += 1
        if lang in ("", "sh", "bash", "shell", "console"):
            prompts = [(n, ln[2:].strip()) for n, ln in body if ln.startswith("$ ")]
            for n, ln in (prompts if prompts else body):
                if CMD.match(ln) and not OUTPUT_HEAD.match(ln):
                    out.append((n, ln))
        i = j + 1
    return out


def shell_exit(rel, line):
    """The exit code a page's command line must have: its `# exit N` comment, SHELL_EXITS, else 0."""
    m = re.search(r"#\s*exits?\s+(\d+)", line)
    if m:
        return int(m.group(1))
    for path, needle, code in SHELL_EXITS:
        if path == rel and needle in line:
            return code
    return 0


def shell_needs(rel, line):
    """The optional module a page's command line waits for (SHELL_NEEDS), or None."""
    for path, needle, mod in SHELL_NEEDS:
        if path == rel and needle in line:
            return mod
    return None


def is_page_script(rel):
    return any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in PAGE_SCRIPTS)


def setup_for(item):
    for path, needle, code in SETUP:
        if path == item["rel"] and needle in item["text"]:
            return code
    return None


def skip_reason(rel, text):
    for path, needle, category, reason in SKIP:
        if path == rel and needle in text:
            return category, reason
    return None


def collect(only=None):
    """Every item to run: dicts with id, kind, rel, text and what to run."""
    items = []
    docs = [os.path.join(ROOT, n) for n in ("README_DRAFT.md", "README.md")]
    for d, _, files in sorted(os.walk(os.path.join(ROOT, "docs"))):
        docs += sorted(os.path.join(d, n) for n in files if n.endswith(".md"))
    for path in docs:
        if not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        with open(path, encoding="utf-8") as f:
            blocks = extract_blocks(f.read())
        if rel in SHELL_PAGES:
            with open(path, encoding="utf-8") as f:
                cmds = shell_lines(f.read())
            if cmds:
                items.append({"id": rel + ":shell", "kind": "shell", "rel": rel,
                              "text": "\n".join(c for _, c in cmds), "lines": cmds, "setup": SHELL_PAGES[rel]})
        if is_page_script(rel):
            if blocks:
                code = "".join(f"# --- {rel}, block at line {line}\n{c}\n" for line, c in blocks)
                items.append({"id": rel, "kind": "page", "rel": rel, "text": code, "code": code,
                              "blocks": len(blocks)})
            continue
        for n, (line, code) in enumerate(blocks):
            items.append({"id": f"{rel}:{line}", "kind": "doc", "rel": rel, "text": code,
                          "code": code, "before": [c for _, c in blocks[:n]]})
    for name in sorted(os.listdir(EXAMPLES)):
        path = os.path.join(EXAMPLES, name)
        rel = f"examples/{name}"
        if name.endswith(".py"):
            with open(path, encoding="utf-8") as f:
                cmds = docstring_commands(f.read())
            text = "\n".join(" ".join(c) for c in cmds)
            items.append({"id": rel, "kind": "example", "rel": rel, "text": text, "cmds": cmds})
    nbdir = os.path.join(EXAMPLES, "notebooks")
    if os.path.isdir(nbdir):
        for name in sorted(os.listdir(nbdir)):
            if name.endswith(".ipynb"):
                code = notebook_script(os.path.join(nbdir, name))
                rel = f"examples/notebooks/{name}"
                items.append({"id": rel, "kind": "notebook", "rel": rel, "text": code, "code": code,
                              "cwd": nbdir})
    for it in items:
        m = re.match(r"^docs/cookbook/(\w+)\.md$", it["rel"])
        if it["kind"] == "doc" and m and m.group(1) != "index" and os.path.isfile(
                os.path.join(EXAMPLES, "cookbook", m.group(1) + ".py")):
            # a recipe page shows excerpts of its script, which tests/test_cookbook.py runs whole
            it["covered_by"] = f"examples/cookbook/{m.group(1)}.py (tests/test_cookbook.py)"
        if it["kind"] == "example" and not it["cmds"]:
            users = [o["id"] for o in items if o["kind"] == "example" and it["rel"] in o["text"]]
            if users:
                it["covered_by"] = users[0]
    if only:
        items = [it for it in items if only in it["id"]]
    return items


def child_env(extra=None):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=SRC, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    env.update(extra or {})
    return env


def run_proc(argv, cwd, timeout, env=None):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(argv, cwd=cwd, env=child_env(env), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr, time.perf_counter() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return None, out, err, time.perf_counter() - t0


def run_code(code, work, timeout):
    path = os.path.join(work, "snippet.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    return run_proc([sys.executable, path], work, timeout)


def has_traceback(text):
    return "Traceback (most recent call last)" in text


def resolve(item, work):
    """Static check of a block (with the blocks before it as context): {"syntax"} or {"problems"}."""
    tried = [("\n\n".join(item["before"] + [item["code"]]), None)] if item["before"] else []
    tried.append((item["code"], 1))
    for code, first in tried:
        if first is None:
            first = code.count("\n", 0, len(code) - len(item["code"])) + 1
        path = os.path.join(work, "resolve_me.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        rc, out, err, _ = run_proc([sys.executable, RESOLVER, path, str(first)], work, 120)
        try:
            doc = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"problems": [{"line": 0, "message": "resolver failed: " + (out + err)[-300:]}]}
        if "syntax" not in doc or first == 1:
            return doc
    return doc


def last_error_line(err):
    """The exception line of a traceback: the last line, skipping the fix lines Truestar's own errors
    end with (``  fix (TSnnn): ...``, docs/ERRORS.md)."""
    lines = [ln for ln in err.strip().splitlines() if ln.strip()]
    while lines and lines[-1].startswith("  fix (TS"):
        lines.pop()
    return lines[-1] if lines else ""


def exception_text(err):
    """The raised exception's own lines: from the last ``SomethingError:`` line of a traceback to the end."""
    lines = err.strip().splitlines()
    for k in range(len(lines) - 1, -1, -1):
        if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception|Unavailable)\b", lines[k]):
            return "\n".join(lines[k:])
    return last_error_line(err)


def _placeholder_path(last, code):
    """A quoted path in the error that the block passes as a string literal with a folder separator
    (``models.from_pretrained("path/to/folder")``): the reader supplies it. Else None."""
    for q in re.findall(r"'([^'\s]+)'", last):
        if ("/" in q or "\\" in q) and (f'"{q}"' in code or f"'{q}'" in code) and re.search(
                r"not a local folder|[Nn]o such file|not found|does not exist", last):
            return q
    return None


def grade_sketch(res, item, err, work):
    """A failing doc block: a sketch with the reader's own objects, a GPU block, or a real failure.

    The block counts as a sketch (status fragment) or a GPU block (status gpu) only when every
    truestar import, attribute and keyword argument in it resolves; otherwise it fails with the
    names that do not exist.
    """
    doc = resolve(item, work)
    res["resolve"] = doc
    if doc.get("problems"):
        res["reason"] = "; ".join(f"line {p['line']}: {p['message']}" for p in doc["problems"])
        return
    if "syntax" in doc:
        res["reason"] = "not valid Python: " + doc["syntax"]
        return
    last = last_error_line(err)
    m = re.match(r"NameError: name '(\w+)' is not defined", last)
    if m:
        name = m.group(1)
        earlier = "\n".join(item["before"])
        if re.search(r"^\s*(?:import|from)\s.*\b%s\b" % re.escape(name), earlier, re.M):
            why = f"continues the blocks before it (they import {name!r})"
        elif name in IMPORT_NAMES:
            res["reason"] = f"missing import: {name!r} is used but not imported here or earlier"
            return
        else:
            why = f"uses the reader's {name!r}"
        res.update(status="fragment", missing=name,
                   reason=why + "; truestar names and keywords resolve")
    elif re.match(r"FileNotFoundError: .*'([^']+)'", last) and os.path.basename(
            re.match(r"FileNotFoundError: .*'([^']+)'", last).group(1)) in item["code"]:
        name = os.path.basename(re.match(r"FileNotFoundError: .*'([^']+)'", last).group(1))
        res.update(status="fragment", missing=name,
                   reason=f"reads the reader's file {name!r}; truestar names and keywords resolve")
    elif _placeholder_path(exception_text(err), item["code"]):
        name = _placeholder_path(exception_text(err), item["code"])
        res.update(status="fragment", missing=name,
                   reason=f"reads the reader's path {name!r}; truestar names and keywords resolve")
    elif any(h in last for h in CUDA_ERRORS):
        res.update(status="gpu", reason="needs CUDA; truestar names and keywords resolve")


# Packages a docs item may need that a minimal install (torch, numpy, sympy and the wheel) does not
# have: top level module -> how to get it. A block that stops ONLY because one of these is not
# installed is a skip with that reason (category "extra"), never a fail, so the public CI install job
# on a bare venv stays green; with the package installed the block runs and is graded as usual.
OPTIONAL_MODULES = {
    "onnx": "pip install 'truestar[onnx]'", "onnxruntime": "pip install 'truestar[onnx]'",
    "safetensors": "pip install 'truestar[serving]'", "ai_edge_litert": "pip install 'truestar[litert]'",
    "executorch": "pip install 'truestar[executorch]'", "mcp": "pip install 'truestar[mcp]'",
    "transformers": "pip install transformers", "sklearn": "pip install scikit-learn",
    "hypothesis": "pip install hypothesis", "diffusers": "pip install diffusers",
    "accelerate": "pip install accelerate", "peft": "pip install peft", "datasets": "pip install datasets",
    "timm": "pip install timm", "torchvision": "pip install torchvision", "huggingface_hub": "pip install huggingface_hub",
}
_NO_MODULE = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")


def missing_optional(text):
    """The optional module (OPTIONAL_MODULES) whose absence stopped a run, from the LAST
    ModuleNotFoundError in its output, when that module really is not installed here; else None."""
    import importlib.util
    found = _NO_MODULE.findall(text or "")
    if not found:
        return None
    top = found[-1].split(".")[0]
    if top not in OPTIONAL_MODULES:
        return None
    try:
        if importlib.util.find_spec(top) is not None:
            return None             # installed: the import failed for another reason, a real failure
    except (ImportError, ValueError):
        pass
    return top


def run_item(item, timeout=120.0):
    """Run one item; returns a result dict with status pass, fail, timeout or skip. A fail caused only
    by an optional package that is not installed is a skip, category "extra", naming the package."""
    res = _run_item(item, timeout)
    if res.get("status") in ("fail", "fragment"):
        mod = missing_optional(str(res.get("tail", "")) + " | " + str(res.get("reason", "")))
        if mod:
            res.update(status="skip", category="extra",
                       reason=f"needs the optional package {mod!r}, not installed here ({OPTIONAL_MODULES[mod]})")
    return res


def _run_item(item, timeout=120.0):
    """run_item before the optional package check."""
    res = {"id": item["id"], "kind": item["kind"]}
    if item.get("covered_by"):
        res.update(status="skip", category="covered", reason="runs as part of " + item["covered_by"])
        return res
    if item["kind"] == "example":
        cmds, skipped = [], []
        for words in item["cmds"]:
            why = skip_reason(item["rel"], " ".join(words))
            (skipped if why else cmds).append((words, why))
        if skipped:
            res["skipped"] = [{"cmd": " ".join(w), "category": y[0], "reason": y[1]} for w, y in skipped]
        if item["cmds"] and not cmds:
            res.update(status="skip", category=skipped[0][1][0], reason=skipped[0][1][1])
            return res
        item = dict(item, cmds=[w for w, _ in cmds])
    elif item["kind"] == "shell":
        pass                                # skips are per line, in _run_shell
    else:
        skip = skip_reason(item["rel"], item["text"])
        if skip:
            res.update(status="skip", category=skip[0], reason=skip[1])
            return res
    work = tempfile.mkdtemp(prefix="ts_docs_")
    try:
        shutil.copytree(EXAMPLES, os.path.join(work, "examples"))
        if item["kind"] == "example":
            if not item["cmds"]:
                res.update(status="fail", reason="docstring lists no command to run")
                return res
            total, steps = 0.0, []
            for words in item["cmds"]:
                env, argv = to_argv(words)
                rc, out, err, took = run_proc(argv, work, timeout, env)
                total += took
                steps.append({"cmd": " ".join(words), "rc": rc, "seconds": round(took, 1),
                              "tail": (out + err)[-1500:]})
                if rc is None or rc not in (0, 1) or has_traceback(err):
                    break
            res["steps"] = steps
            last = steps[-1]
            bad = last["rc"] is None or last["rc"] not in (0, 1) or has_traceback(last["tail"])
            status = "timeout" if last["rc"] is None else ("fail" if bad else "pass")
            if last["rc"] not in (0, None) and not has_traceback(last["tail"]) and any(
                    h in last["tail"] for h in CUDA_ERRORS):
                status = "gpu"              # stopped up front, saying it needs CUDA
            res.update(status=status, seconds=round(total, 1), rc=last["rc"], tail=last["tail"])
            return res
        if item["kind"] == "shell":
            return _run_shell(item, work, timeout, res)
        cwd = item.get("cwd", work)
        if item["kind"] == "page":
            rc, out, err, took = run_code(item["code"], work, timeout)
            status = "timeout" if rc is None else ("pass" if rc == 0 else "fail")
            res.update(status=status, rc=rc, seconds=round(took, 1), tail=(out + err)[-1500:])
            if status == "fail":
                res["reason"] = "the page's blocks, run in order as one script, fail: " + (
                    (err.strip().splitlines() or ["?"])[-1][:300])
            return res
        if item["kind"] == "notebook":
            path = os.path.join(work, "snippet.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(item["code"])
            rc, out, err, took = run_proc([sys.executable, path], cwd, timeout)
        else:
            rc, out, err, took = run_code(item["code"], work, timeout)
            if rc not in (0, None) and "NameError" in err and item["before"]:
                rc2, out2, err2, took2 = run_code("\n\n".join(item["before"] + [item["code"]]), work,
                                                  timeout)
                res["with_earlier_blocks"] = True
                if rc2 == 0:
                    rc, out, err, took = rc2, out2, err2, took + took2
                else:
                    res["earlier_blocks_tail"] = (out2 + err2)[-800:]
        status = "timeout" if rc is None else ("pass" if rc == 0 else "fail")
        res.update(status=status, rc=rc, seconds=round(took, 1), tail=(out + err)[-1500:])
        if status == "fail" and item["kind"] == "doc":
            grade_sketch(res, item, err, work)
            setup = setup_for(item)
            if res["status"] == "fragment" and setup:
                rc, out, err, took = run_code(setup + "\n" + item["code"], work, timeout)
                res.update(rc=rc, seconds=round(res["seconds"] + took, 1), tail=(out + err)[-1500:])
                if rc == 0:
                    res.update(status="setup",
                               reason=f"runs with a small CPU setup for {res.get('missing')!r}")
                else:
                    last = (last_error_line(err) or "?")[:300]
                    if "BackendUnavailable" in last and "cuda" in last:
                        # the block asks for backends=[..., "cuda"]; refusing that here is right
                        res.update(status="gpu", reason="asks for the cuda backend; with a small CPU "
                                                        "setup it stops only on that: " + last)
                    else:
                        res.update(status="timeout" if rc is None else "fail",
                                   reason="fails with a small CPU setup: " + last)
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_shell(item, work, timeout, res):
    """The command lines of one SHELL_PAGES page, in order, in one directory; stops at the first bad one."""
    import importlib.util

    total, steps, skipped = 0.0, [], []
    if item.get("setup"):
        rc, out, err, took = run_code(item["setup"], work, timeout)
        total += took
        if rc != 0:
            res.update(status="timeout" if rc is None else "fail", rc=rc, seconds=round(total, 1),
                       reason="the page's setup code fails", tail=(out + err)[-1500:])
            return res
    for lineno, line in item["lines"]:
        why = skip_reason(item["rel"], line)
        mod = shell_needs(item["rel"], line)
        if not why and mod and importlib.util.find_spec(mod) is None:
            why = ("extra", f"needs the optional package {mod!r}, not installed here")
        if why:
            skipped.append({"line": lineno, "cmd": line, "category": why[0], "reason": why[1]})
            continue
        want = shell_exit(item["rel"], line)
        env, argv = to_argv(shlex.split(line, comments=True, posix=True))
        rc, out, err, took = run_proc(argv, work, timeout, env)
        total += took
        steps.append({"line": lineno, "cmd": line, "rc": rc, "want": want, "seconds": round(took, 1)})
        if rc is None or rc != want or has_traceback(err):
            why = "timed out" if rc is None else (f"exits {rc}, the page says {want}" if rc != want
                                                   else "prints a traceback")
            res.update(status="timeout" if rc is None else "fail", rc=rc, seconds=round(total, 1),
                       reason=f"line {lineno}: {line}: {why}", tail=(out + err)[-1500:], steps=steps,
                       skipped=skipped)
            return res
    res.update(status="pass", rc=0, seconds=round(total, 1), steps=steps, skipped=skipped, tail="")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="run only items whose id contains this text")
    ap.add_argument("--json", help="write every result to this file")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--list", action="store_true", help="list the items and exit")
    args = ap.parse_args(argv)
    items = collect(args.only)
    if args.list:
        for it in items:
            print(it["id"], it["kind"])
        print(f"{len(items)} items")
        return 0
    results, counts = [], {}
    for it in items:
        r = run_item(it, args.timeout)
        results.append(r)
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        extra = r.get("reason") or r.get("hint") or ""
        print(f"{r['status']:8} {r.get('seconds', 0):6.1f}s {r['id']}  {extra}".rstrip(), flush=True)
        if r["status"] in ("fail", "timeout"):
            print("    " + r.get("tail", "").strip().replace("\n", "\n    ")[-600:], flush=True)
    print("counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"counts": counts, "results": results}, f, indent=1)
    return 0 if not (counts.get("fail") or counts.get("timeout")) else 1


if __name__ == "__main__":
    sys.exit(main())
