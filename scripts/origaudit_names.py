"""Naming check: which public Truestar names repeat another project's branded or signature names?

Collects Truestar's public surface from the source tree (module paths, top level classes and
functions without a leading underscore, names exported through ``truestar.__all__``, CLI
subcommands, ``--flags`` and file extensions written as ``".ts..."`` literals), then

1. matches every name against a list of brand and product names of other ML compiler and runtime
   projects (regex, case insensitive, on word parts), and
2. intersects the names with the public top level classes and functions of the corpus packages
   given with --corpus (read as text with ``ast``; nothing is imported).

Prints a JSON document. The verdict on each hit (nominative reference, generic term, or borrowed
brand) is a human call; this only finds the candidates. Usage:

    python -I scripts/origaudit_names.py --src src/truestar --corpus SITE/torch SITE/jax ... --out names.json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from collections import defaultdict

BRANDS = {
    "PyTorch": r"pytorch|torchscript|dynamo|inductor|aot_?autograd|functorch|torch_?compile|torchdynamo|fx",
    "JAX": r"jax|pjit|pmap|shard_?map|pallas|mosaic|flax|optax|haiku|equinox|orbax",
    "XLA": r"xla|hlo|stablehlo|mhlo|pjrt",
    "TVM": r"tvm|relay|relax|tensorir|tir|ansor|autotvm|meta_?schedule",
    "MLIR / LLVM": r"mlir|linalg|llvm|affine|memref",
    "Triton": r"triton|tl_?dot|libdevice",
    "NVIDIA": r"cuda|cudnn|cublas|cutlass|cute|tensorrt|trt|nvfuser|thunder|nccl",
    "Others": r"onnx|openvino|coreml|tflite|litert|tinygrad|halide|mojo|hidet|glow|tensorflow|keras|"
              r"liger|unsloth|xformers|flash_?attn|flashattention|flexattention|vllm|ggml|gguf|llama|"
              r"webnn|webgpu|wgsl|metal|rocm|hip|winml|directml|executorch|safetensors|mcp",
}


def _py(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(d, f)


def _top_level(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            tree = ast.parse(f.read())
    except (SyntaxError, OSError, ValueError):
        return []
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
            out.append((n.name, "class" if isinstance(n, ast.ClassDef) else "function", n.lineno))
    return out


def ours(src):
    pkg = os.path.basename(os.path.normpath(src))
    names = []
    flags, subcommands, exts = set(), set(), set()
    for path in _py(src):
        rel = os.path.relpath(path, os.path.dirname(os.path.normpath(src))).replace("\\", "/")
        mod = rel[:-3].replace("/", ".").removesuffix(".__init__")
        if not any(p.startswith("_") and p != "__init__" for p in mod.split(".")[1:]):
            names.append({"name": mod.split(".")[-1], "kind": "module", "where": rel})
            for name, kind, line in _top_level(path):
                names.append({"name": name, "kind": kind, "where": f"{rel}:{line}"})
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        flags.update(re.findall(r"[\"'](--[a-z][a-z0-9-]+)[\"']", text))
        subcommands.update(re.findall(r"add_parser\(\s*[\"']([a-z][a-z0-9-]*)[\"']", text))
        exts.update(re.findall(r"[\"'](\.ts[a-z0-9]+)[\"']", text))
    names += [{"name": s, "kind": "cli subcommand", "where": "truestar " + s} for s in sorted(subcommands)]
    names += [{"name": s, "kind": "cli flag", "where": s} for s in sorted(flags)]
    names += [{"name": s, "kind": "file extension", "where": s} for s in sorted(exts)]
    init = os.path.join(src, "__init__.py")
    if os.path.exists(init):
        with open(init, encoding="utf-8") as f:
            m = re.search(r"__all__\s*=\s*\[(.*?)\]", f.read(), re.DOTALL)
        if m:
            names += [{"name": s, "kind": "exported (" + pkg + ".__all__)", "where": f"{pkg}.{s}"}
                      for s in re.findall(r"[\"'](\w+)[\"']", m.group(1))]
    return names


def _parts(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name.lstrip("-."))
    return [p.lower() for p in re.split(r"[_\-.]+", s) if p]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--corpus", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    mine = ours(a.src)
    brand_hits = []
    for n in mine:
        parts = _parts(n["name"])
        joined = "_".join(parts)
        for brand, pat in BRANDS.items():
            rx = re.compile(rf"^(?:{pat})$")
            hit = [p for p in parts if rx.match(p)] or ([joined] if rx.match(joined) else [])
            if hit:
                brand_hits.append({**n, "brand": brand, "matched": hit})
    theirs = defaultdict(set)
    for root in a.corpus:
        label = os.path.basename(os.path.normpath(root))
        for path in _py(root):
            for name, kind, _ in _top_level(path):
                theirs[name].add(label)
    shared = [{**n, "also_in": sorted(theirs[n["name"]])} for n in mine
              if n["kind"] in ("class", "function") or n["kind"].startswith("exported")
              if n["name"] in theirs]
    out = {"counts": {k: sum(1 for n in mine if n["kind"] == k) for k in sorted({n["kind"] for n in mine})},
           "brand_hits": brand_hits, "same_name_as_corpus_public_name": shared}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["counts"]), f"brand hits: {len(brand_hits)}, shared names: {len(shared)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
