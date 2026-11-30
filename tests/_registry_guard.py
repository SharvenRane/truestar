"""Run in a fresh process by tests/test_registry_guard.py: imports every truestar module with each top
level UPPERCASE dict (the registries: import handlers, lowering, gradient, shape and kernel rules,
reference implementations, codes) wrapped, and prints as JSON every key registered a second time.

A registry is a plain dict, so the later registration replaces the earlier one without a word, and
two branches that each add a handler for the same op merge with no conflict. Nothing in truestar is
changed by this: the wrapping is done on the syntax tree while a module loads, in this process only.

usage: python _registry_guard.py <directory that holds the truestar package> [extra module ...]
"""

import ast
import builtins
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import pkgutil
import sys
import warnings

SECOND = []        # [registry, key, first module, second module, "replaces" or "ignored"]


def _registrar():
    """The module that registers: the caller of the dict method, or of the decorator around it."""
    f = sys._getframe(3)
    while f is not None and f.f_code.co_name in ("deco", "decorator", "wrap", "register"):
        f = f.f_back
    return f.f_globals.get("__name__", "?") if f is not None else "?"


class Registry(dict):
    def __init__(self, name, data):
        super().__init__(data)
        self._name, self._by = name, {k: name.rsplit(".", 1)[0] for k in data}

    def _note(self, key, value, how):
        who = _registrar()
        if key in self and dict.__getitem__(self, key) is not value:
            SECOND.append([self._name, str(key), str(self._by.get(key)), who, how])
        if how == "replaces" or key not in self:
            self._by[key] = who

    def __setitem__(self, key, value):
        self._note(key, value, "replaces")
        super().__setitem__(key, value)

    def setdefault(self, key, value=None):
        self._note(key, value, "ignored")
        return super().setdefault(key, value)

    def update(self, *a, **kw):
        for key, value in dict(*a, **kw).items():
            self._note(key, value, "replaces")
            super().__setitem__(key, value)

    def __ior__(self, other):
        for key, value in dict(other).items():
            self._note(key, value, "replaces")
            super().__setitem__(key, value)
        return self


class _Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        tree = ast.parse(self.get_data(self.path).decode("utf-8"))
        for n in tree.body:
            if not isinstance(n, (ast.Assign, ast.AnnAssign)):
                continue
            t = n.target if isinstance(n, ast.AnnAssign) else (n.targets[0] if len(n.targets) == 1 else None)
            if isinstance(t, ast.Name) and t.id.lstrip("_").isupper() and isinstance(n.value, (ast.Dict, ast.DictComp)):
                n.value = ast.Call(ast.Name("__truestar_registry__", ast.Load()),
                                   [ast.Constant(f"{fullname}.{t.id}"), n.value], [])
        return compile(ast.fix_missing_locations(tree), self.path, "exec")


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] not in ROOTS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.origin and spec.origin.endswith(".py"):
            spec.loader = _Loader(fullname, spec.origin)
        return spec


if __name__ == "__main__":
    src, extra = os.path.abspath(sys.argv[1]), sys.argv[2:]
    ROOTS = {"truestar"} | {m.split(".")[0] for m in extra}
    sys.path.insert(0, src)
    sys.dont_write_bytecode = True
    warnings.simplefilter("ignore")
    builtins.__truestar_registry__ = Registry
    sys.meta_path.insert(0, _Finder())
    import truestar

    assert os.path.abspath(truestar.__file__).startswith(src), truestar.__file__
    names, failed, seen = [], {}, 0
    for info in pkgutil.walk_packages(truestar.__path__, "truestar.", onerror=lambda n: None):
        if not info.name.endswith("__main__"):
            names.append(info.name)
    for name in sorted(names) + extra:
        try:
            importlib.import_module(name)
            seen += 1
        except BaseException as e:  # noqa: BLE001  (an optional dependency or another platform)
            failed[name] = f"{type(e).__name__}: {e}"[:160]
    wrapped = sum(isinstance(v, Registry) for m in list(sys.modules.values()) if getattr(m, "__name__", "").startswith("truestar")
                  for v in vars(m).values())
    print("REGISTRY_GUARD " + json.dumps({"second": sorted(set(map(tuple, SECOND))), "imported": seen, "failed": failed,
                                          "registries": wrapped}))
