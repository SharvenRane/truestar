"""Write the API reference (docs/api/) from the docstrings of Truestar's public modules.

    PYTHONPATH=src python scripts/gen_api_reference.py           # write docs/api/*.md
    PYTHONPATH=src python scripts/gen_api_reference.py --check   # exit 1 when a page is stale
    PYTHONPATH=src python scripts/gen_api_reference.py --coverage  # JSON: documented names per module

The public surface of a module is its ``__all__``; a module without one contributes the classes and
functions it defines or imports from inside its own package, minus names that start with ``_``. Each
name gets its signature and its docstring as written in the source. A class also lists its public
methods and properties that carry their own docstring. A name with no docstring is listed as
undocumented, and tests/test_api_reference.py fails on any undocumented name, on a page that differs
from what this script writes, and on a module in MODULES that fails to import.

The pages hold no line numbers, no memory addresses and no machine dependent default values, so
the same source gives the same pages on every machine.
"""

import argparse
import importlib
import inspect
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "docs", "api")

# (module, page title, one line about when you reach for it). Order is the order of the index.
MODULES = [
    ("truestar", "truestar", "the top level: native functions, training steps, checking"),
    ("truestar.nn", "truestar.nn", "layers, initializers, losses and metrics for native models"),
    ("truestar.optim", "truestar.optim", "optimizers, learning rate schedules and gradient clipping"),
    ("truestar.ops", "truestar.ops", "tensor operations inside a native function"),
    ("truestar.data", "truestar.data", "deterministic data loading, sharding and resume"),
    ("truestar.compiler", "truestar.compiler", "the compiled executor and its verification"),
    ("truestar.models", "truestar.models", "Hugging Face decoder checkpoints built natively"),
    ("truestar.lora", "truestar.lora", "LoRA and QLoRA fine tuning"),
    ("truestar.serve", "truestar.serve", "the LLM server and its engine"),
    ("truestar.export", "truestar.export", "verified export to a .tstar artifact and its runner"),
    ("truestar.parallel", "truestar.parallel", "parallel layouts checked against the single device step"),
    ("truestar.interop", "truestar.interop", "safetensors, DLPack and ONNX import"),
    ("truestar.frontend", "truestar.frontend", "the native front end: types, executors, errors"),
    ("truestar.ir", "truestar.ir", "the tensor IR: programs, import, the float64 reference, transforms"),
    ("truestar.train", "truestar.train", "training on the IR level (losses, steps, mixed precision)"),
    ("truestar.fix", "truestar.fix", "verified remedies for a blamed op or layer"),
    ("truestar.diag", "truestar.diag", "out of memory and hang attribution"),
    ("truestar.customop", "truestar.customop", "native functions registered as PyTorch custom ops"),
    ("truestar.runtime", "truestar.runtime", "the native runtime: buffers, plans, launches"),
    ("truestar.track", "truestar.track", "experiment tracking: fit callbacks, rank 0 logging, MLflow and W&B"),
    ("truestar.testing", "truestar.testing", "fault injection layers and ops to validate a check setup"),
    ("truestar.manifest", "truestar.manifest", "run manifests and bit equality certificates"),
    ("truestar.codes", "truestar.codes", "every TS code, its meaning and its fix"),
    # the checks behind the commands (docs/CLI.md has every flag)
    ("truestar.recdiff", "truestar.recdiff", "record a run, diff it after an upgrade, splice bisection"),
    ("truestar.invariance", "truestar.invariance", "does a row's result depend on the rest of its batch"),
    ("truestar.portcheck", "truestar.portcheck", "does a second implementation compute the same model"),
    ("truestar.kernelcheck", "truestar.kernelcheck", "a kernel against its reference over many inputs"),
    ("truestar.rangecheck", "truestar.rangecheck", "float16, bfloat16 and float8 range failures before deployment"),
    ("truestar.precplan", "truestar.precplan", "a precision per layer within a decision flip budget"),
    ("truestar.spikes", "truestar.spikes", "loss spikes: a float64 shadow of sampled steps and their replay"),
    ("truestar.trainreplay", "truestar.trainreplay", "training replay: rewind, branch, exact replay"),
    ("truestar.conform", "truestar.conform", "a deployed .onnx, .tflite, .pte or .tstar file in its own runtime"),
    ("truestar.fingerprint", "truestar.fingerprint", "bit level hashes of compiled and eager results per GPU"),
    ("truestar.rlpair", "truestar.rlpair", "RL trainer and sampler logprobs compared"),
    ("truestar.changepack", "truestar.changepack", "upgrade packs that carry their own revalidation"),
    ("truestar.referee", "truestar.referee", "the CPU referee for verifiable inference"),
    ("truestar.export.deploy", "truestar.export.deploy", "ONNX, LiteRT, Core ML, ExecuTorch, run in their runtime"),
    ("truestar.interop.safetensors", "truestar.interop.safetensors", "safetensors without the safetensors package"),
    ("truestar.interop.safeload", "truestar.interop.safeload", "weights loaded with pickle refused, float64 checked"),
    ("truestar.parallel.devices", "truestar.parallel.devices", "real ranks: one process per device"),
    ("truestar.devsim", "truestar.devsim", "simulated device numerics"),
    # model building blocks with a derived error bound
    ("truestar.quant.model", "truestar.quant.model", "quantize a model's linear layers, two verdicts per format"),
    ("truestar.quant.verify", "truestar.quant.verify", "the two verdicts for a quantized matmul"),
    ("truestar.kvquant", "truestar.kvquant", "int8 and fp8 KV caches for decode attention"),
    ("truestar.moe", "truestar.moe", "mixture of experts with deterministic routing"),
    ("truestar.mla", "truestar.mla", "multi head latent attention with a latent KV cache"),
    ("truestar.linattn", "truestar.linattn", "chunked linear attention and state space recurrences"),
    ("truestar.specdec", "truestar.specdec", "speculative decoding bitwise equal to greedy decoding"),
    ("truestar.lumen", "truestar.lumen", "Truestar's own kernel language and PTX backend"),
    ("truestar.kernel", "truestar.kernel", "the loop level kernel IR, fusion, backends and float64 verification"),
    ("truestar.intref.ops", "truestar.intref.ops", "integer reference ops for INT8 conventions"),
    ("truestar.intref.match", "truestar.intref.match", "which INT8 rounding convention a device used"),
    # training numerics, certificates and other backends
    ("truestar.decisions", "truestar.decisions", "exact decision certificates"),
    ("truestar.errbudget", "truestar.errbudget", "error budget profiler and certified low precision allocation"),
    ("truestar.invariants", "truestar.invariants", "run time checks of identities the math guarantees"),
    ("truestar.logitbound", "truestar.logitbound", "attention logit overflow proven ahead of time from the weights"),
    ("truestar.lpgemm", "truestar.lpgemm", "low precision GEMM training, every GEMM verified against float64"),
    ("truestar.onpolicy", "truestar.onpolicy", "bitwise on policy RL on Truestar's own programs"),
    ("truestar.prefixcheck", "truestar.prefixcheck", "does a cached prefix give the bits of one full prefill"),
    ("truestar.gpuaudit", "truestar.gpuaudit", "GPU health audit by replay and float64 check"),
    ("truestar.webgpu", "truestar.webgpu", "WebGPU as a truestar check backend"),
    ("truestar.webnn", "truestar.webnn", "WebNN as a truestar check backend, in a headless browser"),
    ("truestar.winml", "truestar.winml", "Windows ML execution providers as truestar check backends"),
]

_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_HOME = re.compile(r"(?:[A-Za-z]:)?[\\/][^'\"\s]*?[\\/]truestar[\\/]")


def page_name(mod):
    return mod.replace(".", "_") + ".md"


def _clean(text):
    text = _ADDR.sub("", text)
    return _HOME.sub("<truestar>/", text)


def _signature(obj):
    target = obj
    if inspect.isclass(obj):
        if "__init__" not in obj.__dict__ and "__new__" not in obj.__dict__ and not hasattr(obj, "__dataclass_fields__"):
            # no constructor of its own: the inherited one says nothing about this class
            for base in obj.__mro__[1:]:
                if base.__module__.startswith("truestar") and "__init__" in base.__dict__:
                    break
            else:
                return "()"
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return "(...)"
    params = []
    for p in sig.parameters.values():
        d = p.default
        if d is not inspect.Parameter.empty and not isinstance(d, (int, float, str, bool, type(None), tuple)):
            # objects, callables and anything computed at import time: show the kind, not a repr that
            # can carry a machine's paths or addresses
            p = p.replace(default=_Repr(type(d).__name__ if not callable(d) else getattr(d, "__name__", "fn")))
        params.append(p.replace(annotation=inspect.Parameter.empty))
    sig = sig.replace(parameters=params, return_annotation=inspect.Signature.empty)
    return _clean(str(sig))


class _Repr:
    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return f"<{self.text}>"


def _kind(obj):
    if inspect.isclass(obj):
        if issubclass(obj, BaseException):
            return "exception"
        return "class"
    if inspect.ismodule(obj):
        return "module"
    if callable(obj):
        return "function"
    return "value"


def _own_doc(obj):
    doc = obj.__dict__.get("__doc__") if inspect.isclass(obj) else getattr(obj, "__doc__", None)
    if inspect.isclass(obj) and doc and hasattr(obj, "__dataclass_fields__") and doc.startswith(obj.__name__ + "("):
        return None                                      # the generated dataclass doc is only a signature
    return inspect.cleandoc(doc) if doc else None


def public_names(mod):
    names = getattr(mod, "__all__", None)
    if names is not None:
        return [n for n in names if not n.startswith("_")]
    pkg = mod.__name__
    out = []
    for n, v in vars(mod).items():
        if n.startswith("_"):
            continue
        if (inspect.isclass(v) or inspect.isfunction(v)) and getattr(v, "__module__", "").startswith(pkg):
            out.append(n)
    return out


def _members(cls):
    rows = []
    for n, v in cls.__dict__.items():
        if n.startswith("_"):
            continue
        if isinstance(v, (staticmethod, classmethod)):
            v = v.__func__
        if isinstance(v, property):
            doc = v.__doc__
            if doc:
                rows.append((n, "property", "", inspect.cleandoc(doc)))
            continue
        if inspect.isfunction(v) and v.__doc__:
            rows.append((n, "method", _signature(v), inspect.cleandoc(v.__doc__)))
    return rows


def _import(modname):
    """A module by name; `truestar.ops` is an attribute of the package (truestar.frontend.ops)."""
    try:
        return importlib.import_module(modname)
    except ModuleNotFoundError:
        parent, _, leaf = modname.rpartition(".")
        mod = getattr(importlib.import_module(parent), leaf)
        if not inspect.ismodule(mod):
            raise
        return mod


def describe(modname):
    """(module docstring, [entry]) for one module; an entry is a dict with name, kind, sig, doc, members."""
    mod = _import(modname)
    entries = []
    for n in public_names(mod):
        try:
            obj = getattr(mod, n)
        except AttributeError:
            entries.append({"name": n, "kind": "missing", "sig": "", "doc": None, "members": []})
            continue
        kind = _kind(obj)
        if getattr(obj, "__module__", "") in ("typing", "collections.abc") and not inspect.isclass(obj):
            entries.append({"name": n, "kind": "type alias", "sig": "", "doc": f"A type alias: `{obj!r}`.",
                            "members": []})
            continue
        if kind == "module":
            doc = _own_doc(obj)
            entries.append({"name": n, "kind": kind, "sig": "", "doc": doc, "members": []})
            continue
        if kind == "value":
            entries.append({"name": n, "kind": kind, "sig": "", "doc": "A constant: " + type(obj).__name__ + ".",
                            "members": []})
            continue
        entries.append({"name": n, "kind": kind, "sig": _signature(obj), "doc": _own_doc(obj),
                        "members": _members(obj) if inspect.isclass(obj) else []})
    return inspect.cleandoc(mod.__doc__ or ""), entries


def _fence(text):
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}text\n{_clean(text)}\n{fence}"


def render_module(modname, title, about):
    doc, entries = describe(modname)
    lines = [f"# `{title}`", "",
             "Generated by `scripts/gen_api_reference.py` from the docstrings; do not edit by hand.",
             f"Index: [API reference](index.md). {about[0].upper() + about[1:]}.", ""]
    if doc:
        lines += [_fence(doc), ""]
    undocumented = [e["name"] for e in entries if not e["doc"]]
    lines.append(f"{len(entries)} public names, {len(entries) - len(undocumented)} with a docstring.")
    lines.append("")
    if entries:
        lines.append("| name | kind | first line |")
        lines.append("|---|---|---|")
        for e in entries:
            first = (e["doc"] or "UNDOCUMENTED").strip().splitlines()[0].replace("|", "\\|")
            lines.append(f"| [`{e['name']}`](#{_anchor(e['name'])}) | {e['kind']} | {_clean(first)} |")
        lines.append("")
    for e in entries:
        lines += [f"## {e['name']}", ""]
        head = f"{e['kind']}"
        if e["sig"]:
            lines += [f"{head}: `{e['name']}{e['sig']}`".replace("|", "\\|"), ""]
        else:
            lines += [head, ""]
        lines += [_fence(e["doc"]) if e["doc"] else "UNDOCUMENTED: this name has no docstring.", ""]
        for n, kind, sig, mdoc in e["members"]:
            lines += [f"### {e['name']}.{n}", "", f"{kind}" + (f": `{n}{sig}`" if sig else ""), "", _fence(mdoc), ""]
    return "\n".join(lines).rstrip() + "\n"


def _anchor(name):
    return re.sub(r"[^a-z0-9_ -]", "", name.lower()).replace(" ", "-")


def render_index(cov):
    lines = ["# API reference", "",
             "Generated by `scripts/gen_api_reference.py` from the docstrings in `src/truestar`; do not edit",
             "by hand. Each page lists a module's public names (its `__all__`) with the signature and the",
             "docstring as written in the source. `tests/test_api_reference.py` fails when a public name has",
             "no docstring or a page is out of date; run the script to regenerate.", "",
             "New here? Start with [GETTING_STARTED.md](../GETTING_STARTED.md), then the",
             "[tutorials](../tutorials/index.md); coming from PyTorch, read [PORTING.md](../PORTING.md).", "",
             "| module | for | names | documented |", "|---|---|---|---|"]
    for modname, title, about in MODULES:
        n, d = cov[modname]
        lines.append(f"| [`{title}`]({page_name(modname)}) | {about} | {n} | {d} |")
    return "\n".join(lines) + "\n"


def build():
    """{relative path: text} for every page, plus the coverage per module."""
    pages, cov = {}, {}
    for modname, title, about in MODULES:
        _, entries = describe(modname)
        cov[modname] = (len(entries), sum(1 for e in entries if e["doc"]))
        pages[page_name(modname)] = render_module(modname, title, about)
    pages["index.md"] = render_index(cov)
    return pages, cov


def problems(out=OUT):
    """Every reason the committed reference is not what this script writes, as strings."""
    pages, cov = build()
    found = []
    for name, text in pages.items():
        path = os.path.join(out, name)
        if not os.path.isfile(path):
            found.append(f"missing page docs/api/{name}")
            continue
        with open(path, encoding="utf-8", newline="") as f:
            if f.read().replace("\r\n", "\n") != text:
                found.append(f"stale page docs/api/{name}")
    if os.path.isdir(out):
        for name in sorted(os.listdir(out)):
            if name.endswith(".md") and name not in pages:
                found.append(f"page docs/api/{name} has no module in MODULES")
    return found


def undocumented():
    """[(module, name)] for every public name without a docstring."""
    rows = []
    for modname, _, _ in MODULES:
        for e in describe(modname)[1]:
            if not e["doc"]:
                rows.append((modname, e["name"]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--coverage", action="store_true")
    args = ap.parse_args(argv)
    if args.coverage:
        pages, cov = build()
        total = sum(n for n, _ in cov.values())
        documented = sum(d for _, d in cov.values())
        print(json.dumps({"modules": {m: {"names": n, "documented": d} for m, (n, d) in cov.items()},
                          "names": total, "documented": documented,
                          "undocumented": [f"{m}.{n}" for m, n in undocumented()]}, indent=1))
        return 0
    if args.check:
        found = problems()
        for p in found:
            print(p)
        return 1 if found else 0
    pages, _ = build()
    os.makedirs(OUT, exist_ok=True)
    for name, text in pages.items():
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(f"wrote {len(pages)} pages to docs/api")
    return 0


if __name__ == "__main__":
    sys.exit(main())
