"""Count the public symbols of src/truestar that have no docstring (AST only, imports nothing).

    python scripts/docs_metrics.py [--json] [--list]

A public symbol is a class or function defined at module level, or a method of such a class, whose own
name and whose module path have no component starting with ``_``. A module that defines ``__all__``
contributes only the names in it. The counts are per top level package, so the gap shows where it is.
"""

import ast
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "truestar")


def _all_names(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            try:
                return set(ast.literal_eval(node.value))
            except ValueError:
                return None
    return None


def scan():
    rows = []
    for dirpath, dirs, files in os.walk(SRC):
        dirs[:] = sorted(d for d in dirs if not d.startswith(("_", ".")))
        for f in sorted(files):
            if not f.endswith(".py") or (f.startswith("_") and f != "__init__.py"):
                continue
            path = os.path.join(dirpath, f)
            rel = os.path.relpath(path, SRC).replace(os.sep, "/")
            mod = "truestar." + rel[:-3].replace("/", ".")
            mod = mod.removesuffix(".__init__")
            tree = ast.parse(open(path, encoding="utf-8").read())
            allowed = _all_names(tree)
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if node.name.startswith("_") or (allowed is not None and node.name not in allowed):
                    continue
                rows.append((mod, node.name, ast.get_docstring(node) is not None))
                if isinstance(node, ast.ClassDef):
                    for m in node.body:
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_"):
                            rows.append((mod, f"{node.name}.{m.name}", ast.get_docstring(m) is not None))
    return rows


def main():
    rows = scan()
    by = {}
    for mod, name, doc in rows:
        pkg = ".".join(mod.split(".")[:2])
        t = by.setdefault(pkg, [0, 0])
        t[0] += 1
        t[1] += 0 if doc else 1
    total = sum(v[0] for v in by.values())
    missing = sum(v[1] for v in by.values())
    if "--list" in sys.argv:
        for mod, name, doc in rows:
            if not doc:
                print(f"{mod}.{name}")
    if "--json" in sys.argv:
        print(json.dumps({"total": total, "undocumented": missing, "by_package": by}, indent=1))
    else:
        print(f"public symbols {total}, without a docstring {missing} ({100 * (total - missing) / total:.1f}% documented)")
        for pkg, (n, m) in sorted(by.items(), key=lambda kv: -kv[1][1])[:15]:
            print(f"  {pkg:28s} {n:5d} {m:5d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
