"""The documentation measures (docs5, SCORECARD A10), printed on every run and held by floors that only go up.

* every public name of the API modules (scripts/gen_api_reference.py MODULES) with its public methods:
  how many have a docstring, how many have an Args section (when they take arguments) and an
  Example section;
* every public symbol of src/truestar by AST (scripts/docs_metrics.py), documented or not;
* raised errors of the user facing packages that carry no TS code.

A floor is the measured number when it was last raised; raise it when you document more, never lower it.
"""

import importlib.util
import inspect
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nargs(fn):
    try:
        return len([p for p in inspect.signature(fn).parameters if p not in ("self", "cls")])
    except (TypeError, ValueError):
        return 0


def api_metrics():
    g = _load("gen_api_reference")
    rows = []                                              # (qualified name, doc or None, takes args)
    for modname, _title, _about in g.MODULES:
        if modname in g.SOURCE_ONLY:                       # needs JAX to import: read from its source
            rows += g.source_describe(modname)[2]
            continue
        mod = g._import(modname)
        for n in g.public_names(mod):
            obj = getattr(mod, n, None)
            if inspect.isclass(obj):
                rows.append((f"{modname}.{n}", g._own_doc(obj), True))
                for mn, v in obj.__dict__.items():
                    if mn.startswith("_"):
                        continue
                    if isinstance(v, (staticmethod, classmethod)):
                        v = v.__func__
                    if isinstance(v, property):
                        rows.append((f"{modname}.{n}.{mn}", inspect.cleandoc(v.__doc__) if v.__doc__ else None, False))
                    elif inspect.isfunction(v):
                        rows.append((f"{modname}.{n}.{mn}", inspect.cleandoc(v.__doc__) if v.__doc__ else None,
                                     _nargs(v) > 0))
            elif inspect.isfunction(obj):
                rows.append((f"{modname}.{n}", g._own_doc(obj), _nargs(obj) > 0))
    return rows


def summarize(rows):
    total = len(rows)
    doc = sum(1 for _, d, _ in rows if d)
    args = [(n, d) for n, d, a in rows if a]
    with_args = sum(1 for _, d in args if d and re.search(r"^\s*Args:\s*$", d, re.M))
    with_ex = sum(1 for _, d, _ in rows if d and re.search(r"^\s*Example:\s*$", d, re.M))
    return {"names_and_methods": total, "documented": doc, "take_arguments": len(args),
            "with_args_section": with_args, "with_example": with_ex}


def raise_metrics():
    """(plain, coded): raise sites of ValueError, TypeError, RuntimeError, KeyError and NotImplementedError in the
    user facing packages, and those whose message names a TS code."""
    pkgs = ("nn", "optim", "data", "models", "lora", "train", "frontend", "serve", "export", "interop", "parallel",
            "fitting.py", "compiler")
    plain = coded = 0
    pat = re.compile(r"raise (ValueError|TypeError|RuntimeError|KeyError|NotImplementedError)\(")
    for p in pkgs:
        base = os.path.join(ROOT, "src", "truestar", p)
        files = [base] if p.endswith(".py") else [os.path.join(d, f) for d, _, fs in os.walk(base) for f in fs
                                                  if f.endswith(".py")]
        for path in files:
            text = open(path, encoding="utf-8").read()
            for m in pat.finditer(text):
                chunk = text[m.start(): m.end() + 400]
                if re.search(r"TS\d{3,4}", chunk.split("\n\n")[0]):
                    coded += 1
                else:
                    plain += 1
    return plain, coded


# Floors, measured 2026-11-29 on a development branch Before the docs5 work (a78e6d46): 829 names and public methods,
# 512 documented, 49 of 609 that take arguments with an Args section, 47 with an Example, 2197 of 4534 AST symbols
# without a docstring. FLOOR_EXAMPLES raised 2026-12-06 from 166 (186 measured) to 364, then to 374
# (truestar.rng Examples).
FLOOR_EXAMPLES = 374
CEILING_AST_UNDOCUMENTED = 0


def test_documentation_measures(capsys):
    rows = api_metrics()
    s = summarize(rows)
    ast_rows = _load("docs_metrics").scan()
    ast_missing = sum(1 for r in ast_rows if not r[2])
    plain, coded = raise_metrics()
    with capsys.disabled():
        print("\nDOCS METRICS", s, "\n  ast: public symbols", len(ast_rows), "undocumented", ast_missing,
              "\n  raises: plain", plain, "coded", coded)
        print("  UNDOC", " ".join(n for n, d, _ in rows if not d))
        print("  NOARGS", " ".join(n for n, d, a in rows if d and a and not re.search(r"^\s*Args:\s*$", d, re.M)))
    assert s["documented"] == s["names_and_methods"], "a public name or method has no docstring (UNDOC above)"
    assert s["with_args_section"] == s["take_arguments"], "a documented name that takes arguments has no Args section"
    assert s["with_example"] >= FLOOR_EXAMPLES
    assert ast_missing <= CEILING_AST_UNDOCUMENTED


def test_the_measures_see_a_missing_section():
    full = "Summary.\n\nArgs:\n    x: a.\nExample:\n    pass\n"
    rows = [("m.f", full, True), ("m.g", "Summary only.", True), ("m.h", None, True), ("m.p", "A property.", False)]
    s = summarize(rows)
    assert s == {"names_and_methods": 4, "documented": 3, "take_arguments": 3, "with_args_section": 1,
                 "with_example": 1}


# G24 (12-01): every raise of ValueError, TypeError, RuntimeError, KeyError or NotImplementedError in the user
# facing packages names a TS code (codes.py, code_fixes.py, docs/AGENT_INTERFACE.md). 158 plain at a development branch
# 865da5a8 merged with integ-next 71c0d131; a ceiling that only goes down.
CEILING_PLAIN_RAISES = 0


def test_every_user_facing_raise_names_a_ts_code():
    plain, coded = raise_metrics()
    assert plain <= CEILING_PLAIN_RAISES, (f"{plain} raise sites in the user facing packages name no TS code "
                                           f"(scan: raise_metrics); give each a code and its AGENT_INTERFACE row")
    assert coded > 0
