"""List the raise sites in src/truestar whose refusal carries no TS code.

Usage:
    PYTHONPATH=src python scripts/refusal_audit.py                 # per module counts
    PYTHONPATH=src python scripts/refusal_audit.py --sites         # every uncoded site, file:line
    PYTHONPATH=src python scripts/refusal_audit.py --json out.json

It reads the source with ``ast`` and runs nothing. A raise site is a refusal when it raises
``ValueError``, ``TypeError``, ``RuntimeError``, ``NotImplementedError`` or an exception class
defined in src/truestar. These are not counted:

* re-raises: a bare ``raise`` and ``raise name`` of a caught exception (a lower case name);
* control flow classes that never reach a caller: a class whose name starts with ``_``, the
  classes in ``INTERNAL`` and the qualified names in ``INTERNAL_QUALIFIED`` (caught inside
  Truestar, routed to another path);
* abstract methods: a function whose body is a docstring and ``raise NotImplementedError``;
* internal asserts: a message that starts with "internal error" or "internal:";
* raises caught in their own function: the raise sits in a ``try`` body whose handler catches its
  class (or ``Exception``), so it never leaves the function.

A site carries a code when one of these holds (the ways Truestar's errors carry codes today):

* a string in the raise expression holds a TS code (``f"... [TS2163] ..."``), or the message is a
  local name whose assignment in the same function holds one;
* the class, or a base class defined in src/truestar, has ``code = "TSxxxx"`` (or ``ts_code``, for
  the classes whose ``code`` is a slug) in its body, or its ``__init__`` sets ``self.code`` from a
  module level table of TS codes, from an expression naming TS codes, from a ``code`` argument
  whose default is a TS code, or from a ``code`` argument it refuses with a coded raise when a table
  does not hold it (``if code not in TABLE: raise ValueError("[TS1810] ...")``);
* an argument of the call (positional, ``code=`` or ``ts_code=``) is a module level name bound to a
  TS code, a ``CODE...`` name imported from another module (at module level or in the function), or
  ``mod.CODE...`` of another module; or a local name the function binds to such names only
  (``code = CODE_A if ... else CODE_B``).

The covered modules are the user facing ones (``COVERED``); tests/test_refusal_codes.py keeps the
count of uncoded sites in them at or under a ceiling, so it can only go down.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "truestar"
TS = re.compile(r"\bTS\d{3,4}\b")
BUILTIN_REFUSALS = {"ValueError", "TypeError", "RuntimeError", "NotImplementedError"}
# SimError: the Kiln IR interpreter (lumen/amd/irsim.py) is a test oracle; its errors mean Kiln emitted IR outside the
# modelled subset, raised in tests and in the corpus build only, never a refusal a user meets
INTERNAL = {"NotLowerable", "Unschedulable", "SimError"}
# kernel IR errors raised inside the compiler's lowering rules are caught there (another path is tried)
INTERNAL_QUALIFIED = {("kir", "IRError")}
# user facing modules: path prefixes relative to src/truestar
COVERED = ("compiler/", "ir/", "export/", "frontend/", "cli.py", "runtime/", "nn/", "interop/", "quant/", "kernel/",
           "conform/", "parallel/", "recdiff/", "train/", "engines/",
           "portcheck.py", "mcp_server.py", "intref/", "pytree.py", "rng.py", "devsim/", "decisions/", "webnn/",
           "precplan/", "remote/", "webgpu/", "customop/", "stacks.py", "rlpair.py",
           "rangecheck/", "linattn/", "fingerprint/", "manifest.py",
           "changepack/", "trainreplay/", "orderprobe.py", "models/", "spikes/", "fix/", "bits.py", "trainmode.py", "kernelcheck.py", "verify.py", "winml/", "tolerance.py", "invariants/", "onpolicy/", "moe/", "lumen/", "lpgemm/",
           "logitbound/", "firstdiff.py", "prefixcheck/", "migrate.py", "gradcheck.py", "errbudget/", "tpu/",
           "testing_hf_text.py", "testing_hf.py", "testing.py", "rlkernels/", "invariant_ops.py", "diag/", "data/",
           "autotune.py", "specdec/", "opbounds.py", "invariance.py", "gradfault.py", "gpuaudit/", "evalcert.py",
           "codes.py", "check.py")


def _strings(node: ast.AST) -> List[str]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.append(n.value)
    return out


def _has_ts(node: ast.AST) -> bool:
    return any(TS.search(s) for s in _strings(node))


def _class_index(files: List[Path]) -> Dict[str, dict]:
    """Every class defined in src/truestar by bare name: its bases and whether its body sets a TS code."""
    index: Dict[str, dict] = {}
    for f in files:
        tree = ast.parse(f.read_text(), str(f))
        consts = _module_codes(tree)
        imports = _imports(f, tree)
        tables = {t.id for stmt in tree.body if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict)
                  and stmt.value.values and all(isinstance(v, ast.Constant) and isinstance(v.value, str)
                                                and TS.fullmatch(v.value) for v in stmt.value.values)
                  for t in stmt.targets if isinstance(t, ast.Name)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)
            coded = False
            for stmt in node.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    if any(isinstance(t, ast.Name) and t.id in ("code", "ts_code") for t in targets) \
                            and stmt.value is not None and (_has_ts(stmt.value) or (
                                isinstance(stmt.value, ast.Name) and stmt.value.id in consts)):
                        coded = True
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                    # self.code = TABLE.get(...), TABLE a module level dict of TS codes (SentinelError);
                    # self.code = "TS1" if ... else "TS2"; or a ``code`` argument whose default is a TS code
                    defaults = dict(zip([a.arg for a in stmt.args.args][::-1], stmt.args.defaults[::-1]))
                    defaults.update({a.arg: d for a, d in zip(stmt.args.kwonlyargs, stmt.args.kw_defaults)
                                     if d is not None})
                    # a ``code`` argument the __init__ refuses with a coded raise unless a table holds it (DataError)
                    checked = {n.test.left.id for n in ast.walk(stmt)
                               if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                               and isinstance(n.test.left, ast.Name) and len(n.test.ops) == 1
                               and isinstance(n.test.ops[0], ast.NotIn)
                               and any(isinstance(b, ast.Raise) and b.exc is not None and _has_ts(b.exc)
                                       for b in n.body)}
                    for n in ast.walk(stmt):
                        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute)
                                                             and t.attr in ("code", "ts_code") for t in n.targets) \
                                and (any(isinstance(x, ast.Name) and x.id in tables for x in ast.walk(n.value))
                                     or _has_ts(n.value)
                                     or (isinstance(n.value, ast.Name) and n.value.id in checked)
                                     or (isinstance(n.value, ast.Name) and n.value.id in defaults
                                         and _has_ts(defaults[n.value.id]))):
                            coded = True
            entry = index.setdefault(node.name, {"bases": set(), "coded": False})
            entry["bases"].update(bases)
            entry["coded"] = entry["coded"] or coded
            # the same name can be two classes (ir.core.IRError, kernel.ir.IRError): each file's own
            index.setdefault(_LOCAL, {})[(f.as_posix(), node.name)] = {"bases": bases, "coded": coded,
                                                                       "imports": imports}
    return index


_LOCAL = "\0local"


def _module_file(path: Path, level: int, module: Optional[str]) -> Optional[str]:
    """The file a relative (or ``truestar.``) import of ``path`` names, or None."""
    if level == 0:
        if not module or not module.startswith("truestar"):
            return None
        base, parts = SRC.parent, module.split(".")
    else:
        base = path.parent
        for _ in range(level - 1):
            base = base.parent
        parts = module.split(".") if module else []
    target = base.joinpath(*parts) if parts else base
    for cand in (target.with_suffix(".py"), target / "__init__.py"):
        if cand.exists():
            return cand.as_posix()
    return None


def _imports(path: Path, tree: ast.Module) -> Dict[str, tuple]:
    """Names bound by the imports of a file: {name: (file, class name)} for ``from m import C`` and
    {alias: (file, None)} for a module bound by ``from pkg import mod as alias``."""
    out: Dict[str, tuple] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            src = _module_file(path, n.level, n.module)
            for a in n.names:
                sub = _module_file(path, n.level, f"{n.module}.{a.name}" if n.module else a.name)
                if sub is not None:
                    out[a.asname or a.name] = (sub, None)
                elif src is not None:
                    out[a.asname or a.name] = (src, a.name)
    return out


def _resolved_coded(exc: ast.AST, path: Path, imports: Dict[str, tuple], index: Dict[str, dict]) -> Optional[bool]:
    """Whether the class a raise names is coded, read from the file that defines it; None when that
    file is not known (then the bare name decides)."""
    target = exc.func if isinstance(exc, ast.Call) else exc
    local = index.get(_LOCAL, {})
    key = None
    if isinstance(target, ast.Name):
        if (path.as_posix(), target.id) in local:
            key = (path.as_posix(), target.id)
        elif target.id in imports and imports[target.id][1] is not None:
            key = imports[target.id]
    elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) \
            and target.value.id in imports and imports[target.value.id][1] is None:
        key = (imports[target.value.id][0], target.attr)
    if key is None or key not in local:
        return None
    return _key_coded(key, index, set())


def _key_coded(key: tuple, index: Dict[str, dict], seen: Set[tuple]) -> bool:
    """A class read in its own file: coded in its body, or a base (looked up in that file, then in its
    imports, then by bare name) is."""
    local = index[_LOCAL]
    if key in seen:
        return False
    seen.add(key)
    e = local[key]
    if e["coded"]:
        return True
    for b in e["bases"]:
        bkey = (key[0], b) if (key[0], b) in local else e["imports"].get(b)
        if bkey is not None and bkey[1] is not None and bkey in local:
            if _key_coded(bkey, index, seen):
                return True
        elif _is_coded_class(b, index):
            return True
    return False


def _is_coded_class(name: str, index: Dict[str, dict], seen: Optional[Set[str]] = None) -> bool:
    seen = seen or set()
    if name in seen or name not in index:
        return False
    seen.add(name)
    e = index[name]
    return e["coded"] or any(_is_coded_class(b, index, seen) for b in e["bases"])


def _is_exception_class(name: str, index: Dict[str, dict], seen: Optional[Set[str]] = None) -> bool:
    seen = seen or set()
    if name in seen:
        return False
    seen.add(name)
    if name.endswith(("Error", "Exception")) or name in ("Exception", "BaseException"):
        return True
    return name in index and any(_is_exception_class(b, index, seen) for b in index[name]["bases"])


def _exc_name(exc: ast.AST) -> Optional[str]:
    target = exc.func if isinstance(exc, ast.Call) else exc
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return None


def _abstract(fn: ast.AST) -> bool:
    body = [s for s in getattr(fn, "body", [])
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return (len(body) == 1 and isinstance(body[0], ast.Raise) and body[0].exc is not None
            and _exc_name(body[0].exc) == "NotImplementedError")


def _module_codes(tree: ast.Module) -> Set[str]:
    names = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) and _has_ts(stmt.value):
            names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Tuple):   # A, B = "TS1", "TS2"
            for t in stmt.targets:
                if isinstance(t, ast.Tuple) and len(t.elts) == len(stmt.value.elts):
                    names.update(n.id for n, v in zip(t.elts, stmt.value.elts)
                                 if isinstance(n, ast.Name) and isinstance(v, ast.Constant) and _has_ts(v))
        if isinstance(stmt, ast.ImportFrom):     # from .codes_of_x import CODE_Y: a code constant by its name
            names.update(a.asname or a.name for a in stmt.names if a.name.startswith("CODE"))
    return names


def _internal(exc: ast.AST) -> bool:
    """An internal assert: the message starts with "internal error"."""
    if isinstance(exc, ast.Call) and exc.args:
        first = exc.args[0]
        if isinstance(first, ast.JoinedStr) and first.values:
            first = first.values[0]
        return isinstance(first, ast.Constant) and isinstance(first.value, str) \
            and first.value.lower().startswith(("internal error", "internal:"))
    return False


def _caught_here(node: ast.AST, parents: Dict[ast.AST, ast.AST], name: str, index: Dict[str, dict]) -> bool:
    """The raise sits in the body of a ``try`` in its own function whose handler catches it: control
    flow inside the function (a parse step that turns every failure into one answer), not a refusal."""
    child, cur = node, parents.get(node)
    while cur is not None and not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        if isinstance(cur, ast.Try) and child in cur.body:
            for h in cur.handlers:
                if h.type is None:
                    return True
                types = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
                for t in types:
                    caught = t.id if isinstance(t, ast.Name) else t.attr if isinstance(t, ast.Attribute) else None
                    if caught in ("Exception", "BaseException") or (caught and _is_subclass(name, caught, index)):
                        return True
        child, cur = cur, parents.get(cur)
    return False


_BUILTIN_BASES = {"NotImplementedError": "RuntimeError"}


def _is_subclass(name: str, base: str, index: Dict[str, dict], seen: Optional[Set[str]] = None) -> bool:
    seen = seen or set()
    if name == base:
        return True
    if name in seen:
        return False
    seen.add(name)
    parents = set(index[name]["bases"]) if name in index else set()
    if name in _BUILTIN_BASES:
        parents.add(_BUILTIN_BASES[name])
    return any(_is_subclass(b, base, index, seen) for b in parents)


def _code_name(v: ast.AST, mod_codes: Set[str]) -> bool:
    """A name bound to a TS code: a module level code constant, or ``mod.CODE_X`` of another module."""
    return (isinstance(v, ast.Name) and v.id in mod_codes) or \
        (isinstance(v, ast.Attribute) and (v.attr in mod_codes or v.attr.startswith("CODE")))


def _local_coded(fn: Optional[ast.AST], name: str, mod_codes: Set[str] = frozenset()) -> bool:
    if fn is None:
        return False
    for n in ast.walk(fn):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            # code = CODE_A if ... else CODE_B: every value it can take is a code constant
            values = [n.value.body, n.value.orelse] if isinstance(n.value, ast.IfExp) else [n.value]
            while any(isinstance(v, ast.IfExp) for v in values):
                values = [x for v in values for x in ([v.body, v.orelse] if isinstance(v, ast.IfExp) else [v])]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets) \
                    and n.value is not None and (_has_ts(n.value) or all(_code_name(v, mod_codes) for v in values)):
                return True
    return False


def _site_coded(exc: ast.AST, fn: Optional[ast.AST], mod_codes: Set[str], index: Dict[str, dict],
                resolved: Optional[bool] = None) -> bool:
    name = _exc_name(exc)
    if resolved is True or (resolved is None and name and _is_coded_class(name, index)):
        return True
    if not isinstance(exc, ast.Call):
        return False
    if _has_ts(exc):
        return True
    for v in list(exc.args) + [kw.value for kw in exc.keywords if kw.arg in ("code", "ts_code")]:
        if _code_name(v, mod_codes) or (isinstance(v, ast.Name) and fn is not None and any(
                isinstance(n, ast.ImportFrom) and any((a.asname or a.name) == v.id and a.name.startswith("CODE")
                                                      for a in n.names) for n in ast.walk(fn))):
            return True   # a code constant, or a CODE_X the function imports itself
    for n in ast.walk(exc):
        if isinstance(n, ast.Name) and _local_coded(fn, n.id, mod_codes):
            return True
    return False


def module_of(rel: str) -> str:
    """The group a file belongs to in the report: its package, or ``ir.importer`` for the importers.

    Args:
        rel: the path of the file relative to src/truestar, with forward slashes.
    Returns:
        the group name, a str.
    """
    if rel.startswith("ir/importer"):
        return "ir.importer"
    head = rel.split("/")[0]
    return head[:-3] if head.endswith(".py") else head


def audit(src: Path = SRC) -> List[dict]:
    """Every refusal raise site in ``src`` with whether it carries a TS code.

    Args:
        src: the package directory to read, default src/truestar.
    Returns:
        a list of dicts with the keys file (relative to src), line, module, exception, coded, covered.
    """
    files = sorted(p for p in src.rglob("*.py"))
    index = _class_index(files)
    sites = []
    for f in files:
        rel = f.relative_to(src).as_posix()
        tree = ast.parse(f.read_text(), str(f))
        mod_codes = _module_codes(tree)
        imports = _imports(f, tree)
        parents: Dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue
            name = _exc_name(node.exc)
            if name is None:
                continue
            if not isinstance(node.exc, ast.Call) and name[:1].islower():
                continue                      # raise err: a re-raise of a caught exception
            if name.startswith("_") or name in INTERNAL:
                continue
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) \
                    and (target.value.id, target.attr) in INTERNAL_QUALIFIED:
                continue
            if name not in BUILTIN_REFUSALS and not (name in index and _is_exception_class(name, index)):
                continue
            fn = node
            while fn in parents and not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn = parents[fn]
            fn = fn if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
            if fn is not None and name == "NotImplementedError" and _abstract(fn):
                continue
            if _internal(node.exc) or _caught_here(node, parents, name, index):
                continue
            sites.append({"file": rel, "line": node.lineno, "module": module_of(rel), "exception": name,
                          "coded": _site_coded(node.exc, fn, mod_codes, index,
                                                   _resolved_coded(node.exc, f, imports, index)),
                          "covered": rel.startswith(COVERED)})
    return sites


def summary(sites: List[dict]) -> Dict[str, Dict[str, int]]:
    """Per module counts of refusal sites and of uncoded ones.

    Args:
        sites: the result of ``audit``.
    Returns:
        {module: {"sites": n, "uncoded": n}}, sorted by module name.
    """
    out: Dict[str, Dict[str, int]] = {}
    for s in sites:
        row = out.setdefault(s["module"], {"sites": 0, "uncoded": 0})
        row["sites"] += 1
        row["uncoded"] += 0 if s["coded"] else 1
    return dict(sorted(out.items()))


def covered_uncoded(sites: List[dict]) -> int:
    """The number of uncoded refusal sites in the covered (user facing) modules.

    Args:
        sites: the result of ``audit``.
    Returns:
        the count, an int.
    """
    return sum(1 for s in sites if s["covered"] and not s["coded"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sites", action="store_true", help="list every uncoded site")
    ap.add_argument("--covered", action="store_true", help="with --sites: only the covered modules")
    ap.add_argument("--json", help="write the sites and the summary as JSON to this file")
    ap.add_argument("--src", default=str(SRC), help="the package directory to read (default src/truestar)")
    a = ap.parse_args(argv)
    sites = audit(Path(a.src))
    table = summary(sites)
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": table, "covered_uncoded": covered_uncoded(sites),
                                            "sites": sites}, indent=1))
    if a.sites:
        for s in sites:
            if not s["coded"] and (s["covered"] or not a.covered):
                print(f"src/truestar/{s['file']}:{s['line']}: {s['exception']}")
        return 0
    print(f"{'module':<20} {'sites':>6} {'uncoded':>8}")
    for mod, row in table.items():
        print(f"{mod:<20} {row['sites']:>6} {row['uncoded']:>8}")
    total = sum(r["sites"] for r in table.values())
    unc = sum(r["uncoded"] for r in table.values())
    print(f"{'total':<20} {total:>6} {unc:>8}")
    print(f"covered modules uncoded: {covered_uncoded(sites)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
