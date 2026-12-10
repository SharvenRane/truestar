"""Kernel diff gate: does a change alter any kernel Truestar emits?

A refactor that leaves every emitted kernel identical (same Triton source, same launch configs,
same Lumen PTX) computes the same bits at the same speed, so it needs no GPU tests and no
benchmark. This tool proves that on a machine without a GPU: it lowers a fixed set of programs,
generates every kernel without compiling or launching it, hashes what was generated into a
manifest, and compares the manifests of two commits.

    # one manifest of the tree this script lives in (or --tree DIR)
    PYTHONPATH=src python scripts/kernel_diff.py build --out head.json [--set core|full] [--jobs 4]

    # compare two manifests; exit code 0 = identical, 1 = kernels changed
    python scripts/kernel_diff.py diff base.json head.json [--strict] [--show]

    # build both sides and compare (BASE and HEAD are git refs; HEAD defaults to the working tree)
    python scripts/kernel_diff.py compare a development branch [HEAD] [--set core] [--jobs 4]

    python scripts/kernel_diff.py list [--set full]        # the program names

What a manifest holds

* ``programs``: for every program of the set, its compiled plan for the "cuda" device: the steps in
  order (kernel, library, layout, fallback, cond, loop, ...) and the kernel each kernel step runs.
* ``kernels``: for every generated kernel, the sha256 of its Triton source, its compile options,
  its default launch config and the hash of its autotune candidate list for each planning target
  (the 70 SM reference GPU and a 26 SM laptop GPU), and for tile kernels the sha256 of the Lumen
  PTX of each schedule. Symbolic kernels are planned at the probe sizes 1, 64 and 4096.
* ``static``: every hand written Triton kernel in ``src/truestar`` (a function under a ``triton.jit``
  decorator, or a source template holding one), hashed by its syntax tree without docstrings.
* ``hosts``: the syntax tree hash of each module that holds a static kernel (its launch code).

The program set (``--set core``): one module per torch.nn layer and the current ops of the coverage
zoo (scripts/op_coverage.py), a few torchvision and all base transformers models of the zoo, every
fair benchmark workload (scripts/fairbench/fb_models.py: inference, AdamW and SGD training steps,
mixed precision steps, decode, decode attention, matmul, causal attention), the dense and paged
Llama decode steps and a Llama training step with a symbolic batch. ``--set full`` adds the whole
torchvision, transformers and image generation zoo.

Verdicts of ``diff``

* IDENTICAL (exit 0): every generated kernel, launch config, PTX text and static kernel is the
  same. No GPU test and no benchmark is needed for the change.
* CHANGED (exit 1): the changed kernels are listed, with the programs that run them.
* A change in ``hosts`` alone prints a note and still exits 0: the kernels are the same, only the
  Python that launches a static kernel changed; run that module's own GPU tests. ``--strict``
  makes it exit 1.

Limits: the gate covers the programs of the set and the default (untuned) launch path. Launch
choices made at run time (the tuning cache, measured library duels, memory planning) are not in
the manifest, and neither are kernels of other backends (numba, Metal). Compare manifests built
in the same environment: the torch version decides what torch.export produces.

The program set is complete or the build fails

The core set is listed by name in ``scripts/kernel_set_programs.txt`` (190 programs). A core build
whose program table differs from that list (a program missing because an optional package such as
transformers or torchvision does not import, or a family that could not be listed) stops with exit
2 and names the difference; so does a program that fails with ImportError. Nothing is dropped
silently, so a digest always covers the whole set. A commit that adds or removes a core program
updates the list in the same commit.

The canonical environment (``--canonical``)

The kernel set digest that ``scripts/bits_line.py`` declares and checks is built with
``--canonical``: the build first checks that the installed versions match
``scripts/kernel_set_env.txt`` (torch, torchvision, transformers, sympy) and refuses otherwise.
Those versions are the only inputs besides the tree: the platform, the Python version (static
kernels are hashed by a syntax tree walk that does not depend on Python's ``ast.dump``), the CPU,
the GPU (hidden; planning uses the fixed TARGETS, and Lumen plans as if no driver were present),
paths and the hash seed (fixed to 0 in the build processes) do not enter it. The torch build's
local tag (``+cpu``, ``+cu128``) is ignored. No input is hardware specific.

How it runs without a GPU: the plan is built for the "cuda" device with tensors kept on the host;
``kernel.compile`` runs as usual except that the generated module is hashed, not imported, so
Triton does not have to be installed. Nothing here needs a change in ``src``, so the tool can build
a manifest of an older commit too.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import dataclasses
import fnmatch
import gc
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

FORMAT = 2   # 2: static kernels hashed by _ast_text, program list and canonical environment enforced
PROBES = (1, 64, 4096)            # sizes a symbolic kernel is planned at
TARGETS = {"sm70": None, "sm26": (26, None, 8 * 1024 ** 3)}   # None: the reference GPU's value
CORE_TV = ("resnet18", "mobilenet_v3_small", "efficientnet_b0", "convnext_tiny", "regnet_y_400mf",
           "squeezenet1_1", "shufflenet_v2_x0_5")
BF16_TOO = ("zoo/tv/resnet18", "zoo/hf/llama", "zoo/hf/gpt2")
HERE = Path(__file__).resolve()
PROGRAM_LIST = "kernel_set_programs.txt"      # under scripts/: the names of the core set
ENV_PINS = HERE.parent / "kernel_set_env.txt"  # the canonical environment of the digest


class IncompleteSet(Exception):
    """The program set cannot be built whole here (a missing package, a family that fails to list,
    a table that differs from the listed set). Never a smaller set: the build stops."""


class NotCanonical(Exception):
    """The installed packages are not the canonical environment's versions."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _err(e: BaseException) -> str:
    line = (str(e).strip().splitlines() or [""])[0]
    line = re.sub(r"0x[0-9a-fA-F]+", "0x", line)
    return f"{type(e).__name__}: {line[:200]}"


def _code(e: BaseException) -> str:
    """The TS code of a refusal (its wording may change without any kernel changing)."""
    m = re.search(r"TS\d+", str(e))
    return m.group(0) if m else type(e).__name__


# ============================================================================== capture


class Capture:
    """While active, ``truestar.kernel.compile`` generates kernels without importing them and every
    compiled kernel is recorded. Tensors stay on the host; the GPU is never asked anything."""

    def __init__(self):
        self.seen: Dict[str, Any] = {}       # kernel key -> CompiledKernel
        self._undo: List[Callable[[], None]] = []

    def _patch(self, obj, name, value):
        old = getattr(obj, name)
        setattr(obj, name, value)
        self._undo.append(lambda: setattr(obj, name, old))

    def _env(self, name, value):
        old = os.environ.get(name)
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

        def back():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old
        self._undo.append(back)

    def __enter__(self):
        import truestar.kernel as K
        from truestar.kernel import compiler as kc
        self._tmp = tempfile.mkdtemp(prefix="kernel_diff_")
        self._undo.append(lambda: shutil.rmtree(self._tmp, ignore_errors=True))
        self._env("TRUESTAR_CACHE_DIR", self._tmp)      # generated modules go to a scratch cache
        self._env("TRITON_CACHE_DIR", os.environ.get("TRITON_CACHE_DIR"))   # restored on exit
        self._env("TRUESTAR_LUMEN", None)               # no routing wrapper around a kernel
        saved = dict(kc._memory)                        # real kernels loaded in this process
        kc._memory.clear()

        def restore():
            kc._memory.clear()                          # drop the artifacts that have no module
            kc._memory.update(saved)
        self._undo.append(restore)
        self._patch(kc, "_load_module", lambda path, name: types.SimpleNamespace(__name__=name))
        real = kc.compile

        def compile(k, *a, **kw):
            out = real(k, *a, **kw)
            self.seen.setdefault(out.key, out)
            return out
        self._patch(kc, "compile", compile)
        self._patch(K, "compile", compile)
        try:      # Lumen plans for sm_120 when no driver is asked (the same on every machine)
            from truestar.lumen import driver
            self._patch(driver, "available", lambda: False)
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        while self._undo:
            self._undo.pop()()
        return False


def _host_options(dtype: str, **kw):
    """Compiler options for the "cuda" device whose tensors stay on the host: every lowering and
    code generation decision is the GPU one, and nothing is copied to a device."""
    import torch
    from truestar.compiler import lower

    class HostOptions(lower.Options):
        @property
        def torch_device(self):
            return torch.device("cpu")

    fields = {f.name for f in dataclasses.fields(lower.Options)}
    want = dict(device="cuda", dtype=dtype, allow_tf32=False, deterministic=False)
    want.update(kw)
    unknown = sorted(set(want) - fields)
    if unknown:
        raise TypeError(f"this commit's compiler has no option {', '.join(unknown)}")
    return HostOptions(**want)


def _walk(plan, prefix: str = "") -> Iterator[Tuple[str, Any]]:
    for s in plan.steps:
        yield prefix + s.name, s
        if s.kind == "cond":
            yield from _walk(s.then, f"{prefix}{s.name}/then/")
            yield from _walk(s.other, f"{prefix}{s.name}/else/")
        elif s.kind == "loop":
            yield from _walk(s.body, f"{prefix}{s.name}/body/")
            if s.cond is not None:
                yield from _walk(s.cond, f"{prefix}{s.name}/cond/")


def lower_program(prog, dtype: str = "float32", **kw) -> List[Dict[str, Any]]:
    """The steps of ``prog`` compiled for "cuda" in ``dtype`` (inside a Capture)."""
    from truestar.compiler import runtime
    cp = runtime.CompiledProgram(prog, _host_options(dtype, **kw))
    steps = []
    for name, s in _walk(cp.plan):
        e = {"kind": s.kind, "name": name, "ops": list(s.ops())}
        ck = getattr(s, "ck", None)
        if s.kind == "kernel" and ck is not None:
            e["kernel"] = ck.key
        steps.append(e)
    return steps


# ------------------------------------------------------------------------------ one kernel


def _symbols(ck) -> List[str]:
    names = set()
    for b in ck.inputs:
        for s in b.shape:
            if not isinstance(s, int):
                names.add(s.name)
    for o in ck.outputs:
        for a in o.axes:
            if not isinstance(a.size, int):
                names.add(a.size.name)
    return sorted(names)


def _envs(ck) -> Dict[str, Dict[str, int]]:
    syms = _symbols(ck)
    if not syms:
        return {"static": {}}
    return {f"sym={p}": {s: p for s in syms} for p in PROBES}


@contextlib.contextmanager
def _target(tb, name: str):
    lim = TARGETS[name]
    if lim is None or not hasattr(tb, "target_limits"):
        ref = (getattr(tb, "REF_SMS", 70), getattr(tb, "REF_SMEM", 101376), getattr(tb, "REF_MEMORY", 16 * 1024 ** 3))
        lim = ref if lim is None else lim
    lim = (lim[0], lim[1] or getattr(tb, "REF_SMEM", 101376), lim[2])
    old = getattr(tb, "_sm_count", None)
    if old is not None:
        tb._sm_count = lambda: lim[0]
    try:
        if hasattr(tb, "target_limits"):
            with tb.target_limits(*lim):
                yield
        else:
            yield
    finally:
        if old is not None:
            tb._sm_count = old


def _configs(ck_obj) -> Dict[str, Any]:
    """Default launch config and autotune candidates per planning target and probe size."""
    from truestar.kernel import triton_backend as tb
    plan = ck_obj.art.plan
    out: Dict[str, Any] = {}
    for tname in TARGETS:
        per = {}
        with _target(tb, tname):
            for label, env in _envs(ck_obj.ck).items():
                rec: Dict[str, Any] = {}
                try:
                    rec["kind"] = tb.config_kind(plan, env) if plan.kind not in ("conv", "window") else plan.kind
                    rec["default"] = tb.default_config(plan, env)
                except Exception as e:  # noqa: BLE001  a size the heuristic refuses is a fact too
                    rec["default"] = "error " + _err(e)
                try:
                    cands = tb.candidates(plan, env)
                    rec["candidates"] = [len(cands), _sha(_canon(cands))]
                except Exception as e:  # noqa: BLE001
                    rec["candidates"] = "error " + _err(e)
                per[label] = rec
        out[tname] = per
    return out


class _Buf:
    """What Lumen's launch preparation reads of a tensor: a contiguous buffer of this shape."""

    def __init__(self, shape, ptr: int):
        self.shape = tuple(shape)
        self._ptr = ptr

    def numel(self):
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def stride(self):
        st, n = [], 1
        for d in reversed(self.shape):
            st.append(n)
            n *= max(int(d), 1)
        return tuple(reversed(st))

    def data_ptr(self):
        return self._ptr


CANON_TRITON = "3.9.0"   # the Triton of the canonical environment's torch (scripts/kernel_set_env.txt)


def _lumen(ck_obj, sources: Optional[Dict[str, str]]) -> Any:
    """``_lumen_schedules`` with Lumen's thread fold (lumen.ptx.thread_fold) read for the canonical
    environment's Triton, not the installed one: the fold follows the installed Triton's tl.sum
    (running sum before 3.8, adjacent pairs from 3.8), so on a machine with Triton 3.6 the schedules
    read fold='seq' and the digest differed from the one built with Triton absent or 3.9
    (tests/test_kernel_set_canonical.py, tests/test_kernel_diff.py on torch 2.11). The digest
    describes the canonical environment's kernels wherever it is built."""
    try:
        from truestar.lumen import ptx
    except ImportError:
        return _lumen_schedules(ck_obj, sources)
    installed = getattr(ptx, "thread_fold", None)
    if installed is None:   # a tree from before the fold rule (0.4.0 and earlier): one fold for every Triton
        return _lumen_schedules(ck_obj, sources)
    ptx.thread_fold = lambda version=None: installed(CANON_TRITON if version is None else version)
    try:
        return _lumen_schedules(ck_obj, sources)
    finally:
        ptx.thread_fold = installed


def _lumen_schedules(ck_obj, sources: Optional[Dict[str, str]]) -> Any:
    """sha256 of the Lumen PTX per schedule, 'no: <code>' for a kernel Lumen does not cover, None
    when the kernel would never be routed to Lumen (or this commit has no Lumen)."""
    try:
        from truestar import lumen
        from truestar.lumen import backend as lb, ptx
    except ImportError:
        return None
    if ck_obj.plan_kind != "tile" or set(ck_obj.opts) - set(getattr(lb, "_ROUTABLE_OPTS", ())):
        return None
    try:
        lk = lumen.LumenKernel(ck_obj.kernel)
    except Exception as e:  # noqa: BLE001  Unsupported, Unschedulable
        return "no: " + _code(e)
    out: Dict[str, Any] = {}

    def build(sched, spec_d, dev):
        text = ptx.generate(lk.progs[sched.mode == "looped"], sched, spec_d, lk.arch)
        return types.SimpleNamespace(fn=None, launcher=None, block=(sched.W * 32, 1, 1), ptx=text)
    lk._build = build
    dev = types.SimpleNamespace(index=0)
    for label, env in _envs(ck_obj.ck).items():
        for align, ptr in (("aligned", 0), ("unaligned", 4)):
            try:
                size = lambda s: s if isinstance(s, int) else env[s.name]  # noqa: E731
                by_name = {b.name: _Buf([size(s) for s in b.shape], ptr) for b in lk.ck.inputs}
                ins = [by_name[n] for n, _, _ in lk.prog.inputs]
                outs = [_Buf([size(a.size) for a in o.axes], ptr) for o in lk.ck.outputs]
                lk._launches.clear()
                L = lk._prepare(ins, outs, env, dev)
                h = _sha(L.ptx)
                if sources is not None:
                    sources[h + ".ptx"] = L.ptx
                out[f"{label}/{align}"] = {"ptx": h, "grid": list(L.grid), "block": list(L.block),
                                           "schedule": repr(L.sched)}
            except Exception as e:  # noqa: BLE001
                out[f"{label}/{align}"] = "no: " + _code(e)
    return out


def describe_kernel(ck_obj, sources: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    from truestar.kernel import compiler as kc
    src = ck_obj.source
    h = _sha(src)
    if sources is not None:
        sources[h + ".py"] = src
    e = {"kind": ck_obj.plan_kind, "opts": kc._opts_text(ck_obj.opts), "source": h,
         "lines": src.count("\n"), "configs": _configs(ck_obj), "lumen": _lumen(ck_obj, sources)}
    e["fp"] = _sha(_canon(e))
    return e


# ------------------------------------------------------------------------------ static kernels


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
                    and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    return tree


def _ast_text(node) -> str:
    """A text of a syntax tree that is the same on every Python version this tool runs on: node
    names and fields, positions left out, and fields that hold None or an empty list left out
    (``ast.dump`` writes those on Python 3.12 and omits them from 3.13, so its text, and every hash
    over it, depended on the Python version)."""
    if isinstance(node, ast.AST):
        parts = []
        for name in node._fields:
            value = getattr(node, name, None)
            if value is None or (isinstance(value, list) and not value):
                continue
            parts.append(f"{name}={_ast_text(value)}")
        return f"{type(node).__name__}({','.join(parts)})"
    if isinstance(node, list):
        return "[" + ",".join(_ast_text(v) for v in node) + "]"
    return repr(node)


def static_kernels(src_root: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """({module:function -> hash} of every hand written Triton kernel, {module -> hash} of the
    modules holding one). Comments, blank lines and docstrings do not change a hash."""
    kernels: Dict[str, str] = {}
    hosts: Dict[str, str] = {}
    for path in sorted(src_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "triton" not in text:
            continue
        mod = path.relative_to(src_root).with_suffix("").as_posix().replace("/", ".")
        tree = _strip_docstrings(ast.parse(text))
        # helper decorators that end in triton.jit (rlkernels: jit without specialization)
        makers = {f.name for f in tree.body if isinstance(f, ast.FunctionDef)
                  and any("triton.jit" in ast.unparse(s) for s in f.body)}
        found: Dict[str, str] = {}

        def add(name: str, digest: str):
            n, i = name, 2
            while n in found:
                n, i = f"{name}#{i}", i + 1
            found[n] = digest

        def visit(node, stack):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    decs = [ast.unparse(d) for d in child.decorator_list]
                    if any("triton.jit" in d or d.split("(")[0] in makers for d in decs):
                        add(".".join(stack + [child.name]), _sha(_ast_text(child)))
                    visit(child, stack + [child.name])
                elif isinstance(child, ast.ClassDef):
                    visit(child, stack + [child.name])
                elif isinstance(child, ast.Constant) and isinstance(child.value, str) \
                        and "@triton.jit" in child.value:
                    m = re.search(r"def (\w+)", child.value)
                    add(".".join(stack + [f"<template {m.group(1) if m else 'source'}>"]), _sha(child.value))
                    visit(child, stack)
                else:
                    visit(child, stack)
        visit(tree, [])
        if found:
            for name, digest in found.items():
                kernels[f"{mod}:{name}"] = digest
            hosts[mod] = _sha(_ast_text(tree))
    return kernels, hosts


# ============================================================================== the program set


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Programs:
    """name -> thunk returning (IR program, dtype, compile options). Variants of one program
    ("@det", "@bf16", "@amp") share its import."""

    def __init__(self, tree: Path, which: str = "core"):
        self.tree = tree
        self.which = which
        self.table: Dict[str, Callable[[], Tuple[Any, str, Dict[str, Any]]]] = {}
        self._last: Tuple[Optional[str], Any] = (None, None)
        self.skipped: Dict[str, str] = {}      # always empty: a family that cannot be listed stops the build
        for family in (self._zoo, self._fair, self._decode, self._train):
            try:
                family()
            except Exception as e:  # noqa: BLE001  a missing package or an older commit
                raise IncompleteSet(f"the program family {family.__name__.strip('_')} cannot be listed here "
                                    f"({_err(e)}); the set would be smaller, so nothing is built") from e

    def _once(self, key: str, make: Callable[[], Any]):
        if self._last[0] != key:
            self._last = (None, None)
            gc.collect()
            self._last = (key, make())
        return self._last[1]

    def _add(self, name: str, make_prog: Callable[[], Any], dtype: str = "float32", share: Optional[str] = None,
             **kw):
        self.table[name] = lambda: (self._once(share or name, make_prog), dtype, kw)

    # ---- the coverage zoo (scripts/op_coverage.py)
    def _zoo(self):
        cov = _load(self.tree / "scripts" / "op_coverage.py", "kernel_diff_op_coverage")
        from truestar import ir
        full = self.which == "full"
        sources = [("nn", cov._nn_models(None)), ("op", cov._cur_models(None)),
                   ("tv", cov._tv_models(None if full else set(CORE_TV)))]
        hf = list(cov._hf_models(None))
        missing = []                 # name every package the zoo lacks, not only the first
        try:
            import torchvision  # noqa: F401
        except ImportError as e:     # the tv programs would fail to list
            missing.append(f"the torchvision zoo ({_err(e)})")
        try:
            from truestar import testing_hf
        except ImportError as e:     # transformers missing: the hf programs would vanish from the set
            missing.append(f"the transformers zoo ({_err(e)})")
        if missing:
            raise IncompleteSet("cannot be imported: " + "; ".join(missing)
                                + f"; install the versions of {ENV_PINS.name}")
        if not full:
            base = {f"hf/{n}" for n in testing_hf.MODELS}
            hf = [(n, m) for n, m in hf if n in base]
        sources.append(("hf", hf))
        if full and hasattr(cov, "_gen_models"):
            sources.append(("gen", cov._gen_models(None)))
        for _, models in sources:
            for name, make in models:
                def imp(name=name, make=make):
                    built = make()
                    if built is None:
                        raise RuntimeError("over the parameter limit of the coverage zoo")
                    model, args = built
                    return ir.import_module(model.eval(), tuple(args), name=name.split("/")[-1])
                self._add(f"zoo/{name}", imp)
                if f"zoo/{name}" in BF16_TOO:
                    self._add(f"zoo/{name}@bf16", imp, "bfloat16", share=f"zoo/{name}")

    # ---- the fair benchmark workloads (scripts/fairbench/fb_models.py), as fb_torch.py builds them
    def _fair(self):
        M = _load(self.tree / "scripts" / "fairbench" / "fb_models.py", "kernel_diff_fb_models")
        import torch
        from truestar import ir

        def base(workload, cfg):
            m64, ins64, _ = M.build(workload, cfg)
            m32 = copy.deepcopy(m64).to(torch.float32).eval()
            ex = tuple(t.to(torch.float32) if t.is_floating_point() else t for t in ins64)
            return m32, ir.import_module(m32, ex, name=f"{workload}_{cfg}")

        def step(workload, cfg, amp=False):
            from truestar import train as T
            m32, prog = base(workload, cfg)
            loss = T.MSE() if workload == "tel" else T.CrossEntropy()
            optim = T.SGD(M.SGD_LR, momentum=M.SGD_MOM) if "sgd" in cfg else \
                T.AdamW(M.LR, betas=M.BETAS, eps=M.EPS, weight_decay=M.WD)
            kw = {"amp": T.AutocastPolicy.cuda(torch.bfloat16)} if amp else {}
            return T.build_train_step(prog, loss, optim, params=m32, **kw).program

        for workload, cfg in M.CONFIGS:
            name = f"fair/{workload}/{cfg}"
            if cfg.startswith("train"):
                self._add(name, lambda w=workload, c=cfg: step(w, c))
                if cfg == "train_fp32":
                    self._add(name + "@amp", lambda w=workload, c=cfg: step(w, c, amp=True), "bfloat16", mixed=True)
                continue
            dtype = "bfloat16" if M.is_bf16(cfg) else "float32"
            imp = lambda w=workload, c=cfg: base(w, c)[1]  # noqa: E731
            self._add(name, imp, dtype, allow_tf32=cfg.startswith("tf32"))
            if workload in ("decode", "kvattn", "attn", "matmul") or cfg.startswith("infer"):
                self._add(name + "@det", imp, dtype, share=name, allow_tf32=cfg.startswith("tf32"),
                          deterministic=True)

    # ---- the Llama decode steps (examples/llama_paged_decode.py, as scripts/bench_decode.py)
    def _decode(self):
        if not (self.tree / "examples" / "llama_paged_decode.py").exists():
            return

        def steps():
            ex = str(self.tree / "examples")
            if ex not in sys.path:
                sys.path.insert(0, ex)
            bd = _load(self.tree / "scripts" / "bench_decode.py", "kernel_diff_bench_decode")
            import torch
            torch.manual_seed(0)
            P = bd.P
            mine = P.from_hf(bd.hf_model(8192, 512, 2, 8, 2, 1408))
            mine.c = P.Cfg(**{**mine.c.__dict__, "block": 16})
            return P.import_steps(mine, capacity=96, n_blocks=24, width=6)
        for i, kind in enumerate(("dense", "paged")):
            self.table[f"decode/llama_{kind}"] = (lambda i=i: (self._once("decode/llama", steps)[i], "float32", {}))
            self.table[f"decode/llama_{kind}@det"] = (
                lambda i=i: (self._once("decode/llama", steps)[i], "float32", {"deterministic": True}))

    # ---- a Llama training step with a symbolic batch (scripts/bench_train_llama.py)
    def _train(self):
        path = self.tree / "scripts" / "bench_train_llama.py"
        if not path.exists():
            return

        def step(preset):
            bt = _load(path, "kernel_diff_bench_train_llama")
            import torch
            from torch.export import Dim
            from truestar import ir, train as T
            d, layers, heads, ffn, vocab, seq = bt.PRESETS[preset]
            torch.manual_seed(0)
            model = bt.Llama(d, layers, heads, ffn, vocab, seq)
            ex = torch.randint(0, vocab, (2, seq), generator=torch.Generator().manual_seed(1))
            prog = ir.import_module(copy.deepcopy(model).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=256)},))
            return T.build_train_step(prog, T.CausalLM(), T.AdamW(bt.LR, weight_decay=0.01), params=model).program
        for preset in ("tiny", "small"):
            self._add(f"train/llama_{preset}", lambda p=preset: step(p))

    def names(self, only: Optional[List[str]] = None) -> List[str]:
        names = sorted(self.table)
        if only:
            names = [n for n in names if any(fnmatch.fnmatch(n, pat) or n == pat for pat in only)]
        return names


def listed_programs(tree: Path) -> List[str]:
    """The core set by name: ``scripts/kernel_set_programs.txt`` of ``tree``, else of this tool's tree
    (a commit from before the list). Blank lines and ``#`` comments are ignored."""
    path = tree / "scripts" / PROGRAM_LIST
    if not path.exists():
        path = HERE.parent / PROGRAM_LIST
    names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    return sorted(n for n in names if n and not n.startswith("#"))


def check_program_set(names: List[str], expected: List[str]) -> None:
    """Raise IncompleteSet unless ``names`` is exactly the listed set."""
    missing, extra = sorted(set(expected) - set(names)), sorted(set(names) - set(expected))
    if missing or extra:
        msg = []
        if missing:
            msg.append(f"{len(missing)} listed programs are missing here: {', '.join(missing[:12])}"
                       + (" ..." if len(missing) > 12 else ""))
        if extra:
            msg.append(f"{len(extra)} programs are not in scripts/{PROGRAM_LIST} (add them in the commit that "
                       f"adds them): {', '.join(extra[:12])}" + (" ..." if len(extra) > 12 else ""))
        raise IncompleteSet("the core program set is not complete; " + "; ".join(msg)
                            + f". A missing optional package must be installed ({ENV_PINS.name}).")


def _base_version(v: str) -> str:
    return v.split("+", 1)[0]


def env_pins(path: Path = ENV_PINS) -> Dict[str, str]:
    """{package: version} of the canonical environment (``name==version`` lines)."""
    pins = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            name, _, ver = ln.partition("==")
            if not ver:
                raise ValueError(f"{path.name}: {ln!r} is not an exact pin (name==version)")
            pins[name.strip().lower()] = ver.strip()
    return pins


def installed_versions(names) -> Dict[str, Optional[str]]:
    """{package: installed version or None}."""
    from importlib import metadata
    out: Dict[str, Optional[str]] = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def canonical_problems(pins: Optional[Dict[str, str]] = None,
                       have: Optional[Dict[str, Optional[str]]] = None, try_import: bool = True) -> List[str]:
    """Why this environment is not the canonical one (empty when it is). A package must be installed
    at the pinned version (the local tag such as ``+cpu`` aside) and, with ``try_import``, import."""
    pins = env_pins() if pins is None else pins
    have = installed_versions(pins) if have is None else have
    problems = []
    for name, want in sorted(pins.items()):
        got = have.get(name)
        if got is None:
            problems.append(f"{name} is not installed (the canonical environment has {name}=={want})")
        elif _base_version(got) != want:
            problems.append(f"{name} {got} is installed, the canonical environment has {name}=={want}")
    for name in sorted(pins) if try_import else ():
        if have.get(name) is None:
            continue
        try:
            importlib.import_module(name.replace("-", "_"))
        except Exception as e:  # noqa: BLE001  installed but broken or blocked: the set would shrink
            problems.append(f"{name} is installed but does not import here ({_err(e)})")
    return problems


def require_canonical() -> None:
    problems = canonical_problems()
    if problems:
        raise NotCanonical("not the canonical environment of the kernel set digest: " + "; ".join(problems)
                           + f". Install it with: pip install -r scripts/{ENV_PINS.name} (torch and torchvision "
                           "from https://download.pytorch.org/whl/cpu)")


# ============================================================================== build


def _git(tree: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _meta(tree: Path, which: str, only) -> Dict[str, Any]:
    import platform
    import torch
    from truestar.kernel import compiler as kc
    return {"commit": _git(tree, "rev-parse", "HEAD"), "dirty": bool(_git(tree, "status", "--porcelain", "-uno")),
            "set": which, "only": sorted(only) if only else None, "tool": _sha(HERE.read_text(encoding="utf-8")),
            "torch": torch.__version__, "python": platform.python_version(), "platform": sys.platform,
            "codegen_version": getattr(kc, "CODEGEN_VERSION", ""),
            "env": installed_versions(sorted(env_pins())) if ENV_PINS.exists() else {}}


def build_manifest(tree: Path, which: str = "core", only: Optional[List[str]] = None,
                   programs: Optional[Dict[str, Callable]] = None, static: bool = True,
                   sources: Optional[Dict[str, str]] = None, log=None) -> Dict[str, Any]:
    """The manifest of ``tree`` (whose ``src`` must be the importable truestar). ``programs``
    replaces the program set with {name: thunk -> (program, dtype, options)}.

    A whole core build (no ``only``) must hold exactly the listed programs (IncompleteSet otherwise),
    and a program that fails with ImportError stops the build: a missing package is never recorded
    as a program that does not compile."""
    skipped: Dict[str, str] = {}
    if programs is None:
        ps = Programs(tree, which)
        names, table, skipped = ps.names(only), ps.table, ps.skipped
        if which == "core" and not only:
            check_program_set(names, listed_programs(tree))
    else:
        table = programs
        names = sorted(n for n in table if not only or any(fnmatch.fnmatch(n, p) for p in only))
    man: Dict[str, Any] = {"format": FORMAT, "meta": _meta(tree, which, only), "programs": {}, "kernels": {},
                           "static": {}, "hosts": {}, "skipped": skipped}
    with warnings.catch_warnings(), Capture() as cap:
        warnings.simplefilter("ignore")
        for i, name in enumerate(names):
            try:
                prog, dtype, kw = table[name]()
                man["programs"][name] = {"dtype": dtype, "options": _canon(kw), "steps": lower_program(prog, dtype, **kw)}
            except ImportError as e:
                raise IncompleteSet(f"{name} needs a package that does not import here ({_err(e)}); install "
                                    f"the versions of {ENV_PINS.name}") from e
            except Exception as e:  # noqa: BLE001  a program this commit refuses is recorded, and compared
                man["programs"][name] = {"error": _scrub(_err(e), tree)}
            if log:
                p = man["programs"][name]
                log(f"[{i + 1}/{len(names)}] {name}: " + (p.get("error") or f"{len(p['steps'])} steps, "
                    f"{sum(1 for s in p['steps'] if 'kernel' in s)} kernels"))
        for key in sorted(cap.seen):
            man["kernels"][key] = describe_kernel(cap.seen[key], sources)
    if static:
        man["static"], man["hosts"] = static_kernels(tree / "src" / "truestar")
    man["digest"] = digest(man)
    return man


def _scrub(text: str, tree: Path) -> str:
    """An error text without the machine's paths (the tree and the temporary directory)."""
    # the temporary directory both as given and resolved: on Windows gettempdir() can be the 8.3 short form
    # of the user folder (RUNNER~1) while the paths under it are written in the long form (runneradmin)
    tmp = tempfile.gettempdir()
    roots = [str(tree), tree.as_posix()]
    for t in dict.fromkeys((tmp, os.path.realpath(tmp))):
        roots += [t, Path(t).as_posix()]
    for root in roots:
        if root:
            text = text.replace(root, "<path>")
    return text


def _program_view(man: Dict[str, Any], name: str) -> Any:
    """A program as the gate compares it: its steps with each kernel replaced by its fingerprint."""
    p = man["programs"][name]
    if "error" in p:
        return {"error": p["error"]}
    steps = []
    for s in p["steps"]:
        e = {k: v for k, v in s.items() if k != "kernel"}
        if "kernel" in s:
            e["fp"] = man["kernels"][s["kernel"]]["fp"]
        steps.append(e)
    return {"dtype": p["dtype"], "options": p["options"], "steps": steps}


def digest(man: Dict[str, Any]) -> str:
    """One hash over everything the gate compares (kernel cache keys and metadata excluded)."""
    body = {"programs": {n: _program_view(man, n) for n in sorted(man["programs"])}, "static": man["static"]}
    return _sha(_canon(body))


def write_manifest(man: Dict[str, Any], out: Path, sources: Optional[Dict[str, str]] = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    if sources is not None:
        d = out.with_suffix(out.suffix + ".src")
        d.mkdir(exist_ok=True)
        for name, text in sources.items():
            (d / name).write_text(text, encoding="utf-8")


def _merge(parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    man = parts[0]
    for p in parts[1:]:
        man["programs"].update(p["programs"])
        for key, e in p["kernels"].items():
            if man["kernels"].setdefault(key, e)["fp"] != e["fp"]:
                raise SystemExit(f"kernel {key} generated two different ways in one build")
        man["skipped"].update(p["skipped"])
    man["programs"] = dict(sorted(man["programs"].items()))
    man["digest"] = digest(man)
    return man


def _child_env(tree: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src")
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONHASHSEED"] = "0"     # no set or dict order of str keys may differ between two builds
    env.pop("TRUESTAR_LUMEN", None)
    return env


def build_parallel(tree: Path, which: str, only, jobs: int, out: Path, keep_sources: bool,
                   canonical: bool = False) -> Dict[str, Any]:
    """Build with ``jobs`` processes (each imports and lowers a share of the programs)."""
    listing = subprocess.run([sys.executable, str(HERE), "list", "--tree", str(tree), "--set", which]
                             + (["--only", ",".join(only)] if only else []),
                             capture_output=True, text=True, env=_child_env(tree))
    if listing.returncode != 0:
        raise SystemExit(f"listing the programs failed:\n{listing.stderr[-2000:]}")
    names = [n for n in listing.stdout.split() if n]
    if which == "core" and not only:
        check_program_set(names, listed_programs(tree))
    # variants share an import: keep "name" and "name@variant" in one process
    groups: Dict[str, List[str]] = {}
    for n in names:
        groups.setdefault(n.split("@")[0].replace("_paged", "").replace("_dense", ""), []).append(n)
    shares: List[List[str]] = [[] for _ in range(max(1, min(jobs, len(groups))))]
    for i, key in enumerate(sorted(groups)):
        shares[i % len(shares)] += groups[key]
    tmp = Path(tempfile.mkdtemp(prefix="kernel_diff_parts_"))
    procs = []
    try:
        for i, share in enumerate(shares):
            (tmp / f"names{i}.txt").write_text("\n".join(share), encoding="utf-8")
            cmd = [sys.executable, str(HERE), "build", "--tree", str(tree), "--set", which, "--names-file",
                   str(tmp / f"names{i}.txt"), "--out", str(tmp / f"part{i}.json")]
            cmd += [] if i == 0 else ["--no-static"]
            cmd += ["--sources"] if keep_sources else []
            cmd += ["--canonical"] if canonical else []
            procs.append(subprocess.Popen(cmd, env=_child_env(tree)))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise SystemExit(f"a build process failed (exit codes {codes})")
        parts = [json.loads((tmp / f"part{i}.json").read_text(encoding="utf-8")) for i in range(len(shares))]
        man = _merge(parts)
        man["meta"]["only"] = sorted(only) if only else None
        if which == "core" and not only:
            check_program_set(sorted(man["programs"]), listed_programs(tree))
        sources = None
        if keep_sources:
            sources = {}
            for i in range(len(shares)):
                for f in (tmp / f"part{i}.json.src").glob("*"):
                    sources[f.name] = f.read_text(encoding="utf-8")
        write_manifest(man, out, sources)
        return man
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================================== diff


def diff_manifests(base: Dict[str, Any], head: Dict[str, Any]) -> Dict[str, Any]:
    """What differs between two manifests. ``changed`` is true when any generated or static kernel,
    launch config, PTX text or plan differs."""
    res: Dict[str, Any] = {"programs_added": [], "programs_removed": [], "programs": {}, "kernels": [],
                           "static_changed": [], "static_added": [], "static_removed": [], "hosts": [],
                           "notes": []}
    for k in ("torch", "platform", "set", "only", "tool"):
        if base["meta"].get(k) != head["meta"].get(k):
            res["notes"].append(f"the manifests were built differently: {k} {base['meta'].get(k)!r} against "
                                f"{head['meta'].get(k)!r}")
    bp, hp = base["programs"], head["programs"]
    res["programs_added"] = sorted(set(hp) - set(bp))
    res["programs_removed"] = sorted(set(bp) - set(hp))
    pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for name in sorted(set(bp) & set(hp)):
        vb, vh = _program_view(base, name), _program_view(head, name)
        if vb == vh:
            continue
        lines = []
        if "error" in vb or "error" in vh:
            lines.append(f"base: {vb.get('error', 'compiles')}; head: {vh.get('error', 'compiles')}")
        else:
            if (vb["dtype"], vb["options"]) != (vh["dtype"], vh["options"]):
                lines.append("compiled with other options")
            sb = {s["name"]: s for s in vb["steps"]}
            sh = {s["name"]: s for s in vh["steps"]}
            kb = {s["name"]: s["kernel"] for s in bp[name]["steps"] if "kernel" in s}
            kh = {s["name"]: s["kernel"] for s in hp[name]["steps"] if "kernel" in s}
            for n in [s["name"] for s in vb["steps"] if s["name"] not in sh]:
                lines.append(f"step removed: {sb[n]['kind']} {n} ({' + '.join(sb[n]['ops'])})")
            for n in [s["name"] for s in vh["steps"] if s["name"] not in sb]:
                lines.append(f"step added: {sh[n]['kind']} {n} ({' + '.join(sh[n]['ops'])})")
            for s in vh["steps"]:
                n = s["name"]
                if n not in sb or sb[n] == s:
                    continue
                if sb[n]["kind"] != s["kind"] or sb[n]["ops"] != s["ops"]:
                    lines.append(f"step changed: {n}: {sb[n]['kind']} ({' + '.join(sb[n]['ops'])}) -> "
                                 f"{s['kind']} ({' + '.join(s['ops'])})")
                if n in kb and n in kh:
                    what = kernel_changes(base["kernels"][kb[n]], head["kernels"][kh[n]])
                    if what:
                        lines.append(f"kernel changed: {n}: {', '.join(what)}")
                        pair = pairs.setdefault((kb[n], kh[n]), {"base": kb[n], "head": kh[n], "what": what,
                                                                 "kind": head["kernels"][kh[n]]["kind"],
                                                                 "uses": []})
                        pair["uses"].append(f"{name} {n}")
            if not lines and [s["name"] for s in vb["steps"]] != [s["name"] for s in vh["steps"]]:
                lines.append("same steps in another order")
        res["programs"][name] = lines or ["plan differs"]
    res["kernels"] = [pairs[k] for k in sorted(pairs)]
    bs, hs = base["static"], head["static"]
    res["static_added"] = sorted(set(hs) - set(bs))
    res["static_removed"] = sorted(set(bs) - set(hs))
    res["static_changed"] = sorted(n for n in set(bs) & set(hs) if bs[n] != hs[n])
    bh, hh = base.get("hosts", {}), head.get("hosts", {})
    res["hosts"] = sorted(n for n in set(bh) | set(hh) if bh.get(n) != hh.get(n))
    res["errors"] = sorted(n for n in hp if "error" in hp[n])
    res["changed"] = bool(res["programs_added"] or res["programs_removed"] or res["programs"]
                          or res["static_changed"] or res["static_added"] or res["static_removed"])
    return res


def kernel_changes(b: Dict[str, Any], h: Dict[str, Any]) -> List[str]:
    what = []
    if b["source"] != h["source"]:
        what.append(f"Triton source ({b['lines']} -> {h['lines']} lines)")
    if b["opts"] != h["opts"]:
        what.append(f"compile options ({b['opts'] or 'none'} -> {h['opts'] or 'none'})")
    if b["kind"] != h["kind"]:
        what.append(f"loop shape ({b['kind']} -> {h['kind']})")
    if b["configs"] != h["configs"]:
        spots = []
        for t in sorted(set(b["configs"]) | set(h["configs"])):
            for label in sorted(set(b["configs"].get(t, {})) | set(h["configs"].get(t, {}))):
                rb, rh = b["configs"].get(t, {}).get(label, {}), h["configs"].get(t, {}).get(label, {})
                if rb.get("default") != rh.get("default"):
                    spots.append(f"{t} {label} default {rb.get('default')} -> {rh.get('default')}")
                elif rb != rh:
                    spots.append(f"{t} {label} autotune candidates")
        what.append("launch config (" + "; ".join(spots[:4]) + ("; ..." if len(spots) > 4 else "") + ")")
    if b["lumen"] != h["lumen"]:
        what.append("Lumen PTX")
    return what


def report(res: Dict[str, Any], base: Dict[str, Any], head: Dict[str, Any], strict: bool = False,
           show: Optional[Tuple[Path, Path]] = None, out=print) -> int:
    for n in res["notes"]:
        out(f"note: {n}")
    nb, nh = len(base["kernels"]), len(head["kernels"])
    out(f"base {base['meta']['commit'][:10] or '?'}{' +local changes' if base['meta'].get('dirty') else ''}: "
        f"{len(base['programs'])} programs, {nb} generated kernels, {len(base['static'])} static kernels")
    out(f"head {head['meta']['commit'][:10] or '?'}{' +local changes' if head['meta'].get('dirty') else ''}: "
        f"{len(head['programs'])} programs, {nh} generated kernels, {len(head['static'])} static kernels")
    if res["errors"]:
        out(f"note: {len(res['errors'])} programs do not compile at head and so cover nothing: "
            + ", ".join(res["errors"][:8]) + (" ..." if len(res["errors"]) > 8 else ""))
    for fam, why in sorted(head.get("skipped", {}).items()):
        out(f"note: program family {fam} was not built at head ({why})")
    if not res["changed"]:
        if res["hosts"]:
            out("note: launch code changed in modules holding static kernels (the kernels are the same): "
                + ", ".join(res["hosts"]) + ". Run those modules' GPU tests.")
            if strict:
                out("CHANGED (strict): host code of static kernels differs")
                return 1
        out(f"IDENTICAL: every generated kernel, launch config, PTX text and static kernel matches "
            f"(digest {head['digest']}). No GPU tests or benchmarks needed for this change.")
        return 0
    out("CHANGED: the emitted kernels differ. GPU tests and benchmarks are needed for what is listed.")
    for n in res["programs_removed"]:
        out(f"  program removed: {n}")
    for n in res["programs_added"]:
        out(f"  program added: {n}")
    if res["kernels"]:
        out(f"  {len(res['kernels'])} changed kernels:")
    for k in res["kernels"]:
        out(f"    {k['kind']} kernel {k['base']} -> {k['head']}: {'; '.join(k['what'])}")
        out(f"      used by {len(k['uses'])} steps: " + ", ".join(k["uses"][:3]) + (" ..." if len(k["uses"]) > 3 else ""))
        if show:
            _show(k, base, head, show, out)
    other = {n: [ln for ln in lines if not ln.startswith("kernel changed")] for n, lines in res["programs"].items()}
    other = {n: lines for n, lines in other.items() if lines}
    if other:
        out(f"  {len(other)} programs with a changed plan:")
        for n, lines in other.items():
            for ln in lines[:6]:
                out(f"    {n}: {ln}")
            if len(lines) > 6:
                out(f"    {n}: ... {len(lines) - 6} more")
    out(f"  {len(res['programs'])} of {len(head['programs'])} programs affected")
    for label, key in (("changed", "static_changed"), ("added", "static_added"), ("removed", "static_removed")):
        for n in res[key]:
            out(f"  static kernel {label}: {n}")
    return 1


def _show(k, base, head, dirs: Tuple[Path, Path], out) -> None:
    import difflib
    fb = dirs[0] / (base["kernels"][k["base"]]["source"] + ".py")
    fh = dirs[1] / (head["kernels"][k["head"]]["source"] + ".py")
    if not (fb.exists() and fh.exists()):
        out("      (build both manifests with --sources to see the source diff)")
        return
    for line in difflib.unified_diff(fb.read_text(encoding="utf-8").splitlines(),
                                     fh.read_text(encoding="utf-8").splitlines(), "base", "head", lineterm="", n=2):
        out("      " + line)


# ============================================================================== compare two commits


def _manifest_for(repo: Path, ref: Optional[str], which: str, only, jobs: int, cache: Path,
                  keep_sources: bool, log, canonical: bool = False) -> Tuple[Dict[str, Any], Path]:
    """The manifest of ``ref`` (None: the working tree of ``repo``), built in a temporary worktree
    by this copy of the tool and cached per commit."""
    if ref is None:
        out = cache / "worktree.json"
        log(f"building the working tree of {repo}")
        _run_build(repo, which, only, jobs, out, keep_sources, canonical)
        return json.loads(out.read_text(encoding="utf-8")), out
    sha = _git(repo, "rev-parse", "--verify", ref + "^{commit}")
    if not sha:
        raise SystemExit(f"{ref!r} is not a commit of {repo}")
    tool = _sha(HERE.read_text(encoding="utf-8"))
    tag = _sha(_canon([which, sorted(only) if only else None, keep_sources,
                       env_pins() if canonical else installed_versions(sorted(env_pins()))]))[:8]
    out = cache / f"{sha[:16]}-{tool[:8]}-{tag}.json"
    if out.exists():
        log(f"{ref} = {sha[:10]}: manifest from the cache ({out})")
        return json.loads(out.read_text(encoding="utf-8")), out
    wt = Path(tempfile.mkdtemp(prefix="kernel_diff_wt_"))
    log(f"{ref} = {sha[:10]}: building in {wt}")
    try:
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", "--force", str(wt), sha],
                       check=True, capture_output=True, text=True)
        _run_build(wt, which, only, jobs, out, keep_sources, canonical)
    finally:
        subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(wt)], capture_output=True)
        shutil.rmtree(wt, ignore_errors=True)
        subprocess.run(["git", "-C", str(repo), "worktree", "prune"], capture_output=True)
    return json.loads(out.read_text(encoding="utf-8")), out


def _run_build(tree: Path, which: str, only, jobs: int, out: Path, keep_sources: bool,
               canonical: bool = False) -> None:
    cmd = [sys.executable, str(HERE), "build", "--tree", str(tree), "--set", which, "--out", str(out),
           "--jobs", str(jobs), "--quiet"]
    cmd += ["--canonical"] if canonical else []
    cmd += ["--only", ",".join(only)] if only else []
    cmd += ["--sources"] if keep_sources else []
    r = subprocess.run(cmd, env=_child_env(tree))
    if r.returncode != 0:
        raise SystemExit(f"building the manifest of {tree} failed (exit {r.returncode})")


# ============================================================================== command line


def _use_tree(tree: Path) -> None:
    """Import truestar from ``tree`` with the GPU hidden (before torch is imported)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # an empty value does not hide the GPU on Windows
    os.environ.pop("TRUESTAR_LUMEN", None)
    src = str(tree / "src")
    if "truestar" in sys.modules:
        got = Path(sys.modules["truestar"].__file__).resolve()
        if Path(src).resolve() not in got.parents:
            raise SystemExit(f"truestar is already imported from {got}, not from {src}")
    elif src not in sys.path:
        sys.path.insert(0, src)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generated kernel diff gate (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--tree", default=str(HERE.parents[1]), help="repository tree to read (default: this one)")
        p.add_argument("--set", dest="which", default="core", choices=["core", "full"])
        p.add_argument("--only", default=None, help="comma separated program names or globs (zoo/nn/*)")
    b = sub.add_parser("build", help="write the manifest of one tree")
    common(b)
    b.add_argument("--out", required=True)
    b.add_argument("--jobs", type=int, default=1)
    b.add_argument("--sources", action="store_true", help="keep every generated source next to the manifest")
    b.add_argument("--names-file", default=None, help=argparse.SUPPRESS)
    b.add_argument("--no-static", action="store_true", help=argparse.SUPPRESS)
    b.add_argument("--quiet", action="store_true")
    b.add_argument("--canonical", action="store_true",
                   help=f"refuse unless the installed versions are those of scripts/{ENV_PINS.name} (the digest "
                        "bits_line declares)")
    ls = sub.add_parser("list", help="print the program names")
    common(ls)
    d = sub.add_parser("diff", help="compare two manifests")
    d.add_argument("base")
    d.add_argument("head")
    d.add_argument("--strict", action="store_true", help="host code of static kernels must match too")
    d.add_argument("--show", action="store_true", help="print the source diff of changed kernels (--sources builds)")
    d.add_argument("--json", default=None, help="also write the differences as JSON")
    c = sub.add_parser("compare", help="build two commits and compare them")
    c.add_argument("base", help="git ref of the base")
    c.add_argument("head", nargs="?", default=None, help="git ref of the head (default: the working tree)")
    common(c)
    c.add_argument("--jobs", type=int, default=1)
    c.add_argument("--strict", action="store_true")
    c.add_argument("--show", action="store_true")
    c.add_argument("--cache", default=None, help="manifest cache directory (default: <git dir>/kernel_diff)")
    a = ap.parse_args(argv)

    if a.cmd == "diff":
        base = json.loads(Path(a.base).read_text(encoding="utf-8"))
        head = json.loads(Path(a.head).read_text(encoding="utf-8"))
        res = diff_manifests(base, head)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
        show = (Path(a.base + ".src"), Path(a.head + ".src")) if a.show else None
        return report(res, base, head, a.strict, show)

    tree = Path(a.tree).resolve()
    only = [s for s in (a.only or "").split(",") if s] or None
    try:
        return _main_build(a, tree, only)
    except (IncompleteSet, NotCanonical) as e:
        print(f"[kernel_diff] FAILED: {e}", file=sys.stderr, flush=True)
        return 2


def _main_build(a, tree: Path, only) -> int:
    if a.cmd == "compare":
        common_dir = _git(tree, "rev-parse", "--path-format=absolute", "--git-common-dir")
        cache = Path(a.cache) if a.cache else Path(common_dir or tempfile.gettempdir()) / "kernel_diff"
        cache.mkdir(parents=True, exist_ok=True)
        log = lambda s: print(f"[kernel_diff] {s}", flush=True)  # noqa: E731
        base, pb = _manifest_for(tree, a.base, a.which, only, a.jobs, cache, a.show, log)
        head, ph = _manifest_for(tree, a.head, a.which, only, a.jobs, cache, a.show, log)
        show = (Path(str(pb) + ".src"), Path(str(ph) + ".src")) if a.show else None
        return report(diff_manifests(base, head), base, head, a.strict, show)

    if a.cmd == "build" and a.canonical:
        _use_tree(tree)          # hide the GPU before the check imports torch
        require_canonical()
    if a.cmd == "build" and a.jobs > 1 and not a.names_file:
        man = build_parallel(tree, a.which, only, a.jobs, Path(a.out), a.sources, a.canonical)
    else:
        _use_tree(tree)
        if a.cmd == "list":
            ps = Programs(tree, a.which)
            print("\n".join(ps.names(only)))
            return 0
        if a.names_file:
            only = [n for n in Path(a.names_file).read_text(encoding="utf-8").split("\n") if n]
        sources: Optional[Dict[str, str]] = {} if a.sources else None
        log = None if a.quiet else (lambda s: print(f"[kernel_diff] {s}", file=sys.stderr, flush=True))
        man = build_manifest(tree, a.which, only, static=not a.no_static, sources=sources, log=log)
        write_manifest(man, Path(a.out), sources)
    errors = sum(1 for p in man["programs"].values() if "error" in p)
    print(f"[kernel_diff] {a.out}: {len(man['programs'])} programs ({errors} do not compile), "
          f"{len(man['kernels'])} generated kernels, {len(man['static'])} static kernels, digest {man['digest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
