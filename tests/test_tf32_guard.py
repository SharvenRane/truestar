"""MS-04: every fp32 tl.dot must set input_precision, so TF32 never sneaks into an IEEE fp32 claim.

Dots with out_dtype=tl.int32 (integer arithmetic in tcexact, f64emu, ozaki2) are exempt.
Code generated dots in triton_backend.py and triton_conv.py use _precision_arg which always sets it
for float32; they are checked by their format string containing the helper name or the prec variable.
Dots whose operands are cast to a non-float32 type (float16, bfloat16) are exempt since TF32 only
rounds float32 inputs. The tcexact module uses float accumulators for integer arithmetic by design.
"""

import ast
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "truestar")

DOT_CALL = re.compile(r"tl\.dot\(")
EXEMPT_PATTERNS = [
    re.compile(r"out_dtype\s*=\s*tl\.int"),
    re.compile(r"input_precision\s*="),
    re.compile(r"_precision_arg|_exact_dot"),
    re.compile(r"out_dtype\s*=\s*tl\.float16"),
    re.compile(r"\{prec\}"),
]

SKIP_FILES = {
    "kernelcases_triton.py",  # third party kernel bench driver, not shipped
    "tcexact.py",             # integer arithmetic via float accumulators by design
}

SKIP_DIRS = set()

# Dots whose operands are never float32, allowed by (file, enclosing function) AND a marker comment
# "# tf32-guard: <reason>" on the call line itself. Keyed by name, not line number, so edits elsewhere
# never make the list stale; a marker in a function not listed here, an allowed function whose dots
# carry no marker, and a listed function without any marked dot all fail (the list stays exact).
# The enclosing function is the nearest "def" above the call with less indentation, which also
# covers kernel source held in strings (kernel/triton_backend.py X3_SOURCE).
MARKER = re.compile(r"#\s*tf32-guard:\s*\S")
ALLOWED = {
    ("quant/kernels.py", "_fp8_kernel"): "fp8 W8A8: a and b are float8 (e4m3 or e5m2), never float32",
    ("quant/kernels.py", "_fp8b_kernel"): "fp8b block W8A8: a and b are float8 e4m3, never float32",
    ("kvquant/__init__.py", "kvq_decode_grp"): "q, kk, p, vv in dt (float16/bfloat16)",
    ("compiler/attention_bwd.py", "_x3"): "attn03 x3 split: float16 halves of the float32 operands",
    ("compiler/attention_bwd.py", "_mmu"): "attn03 x3 split: float16 halves",
    ("compiler/attention_bwd.py", "_kd2"): "attn03b: float16 halves",
    ("compiler/attention_bwd.py", "_kdot"): "attn03b: float16 halves",
    ("compiler/attention_bwd.py", "_mml"): "attn03b: float16 halves",
    ("compiler/attention_bwd.py", "_rowsum_into"): "exact delta: bfloat16 parts of the float32 tile",
    ("kernel/triton_backend.py", "_ts_x3"): "x3 split source (X3_SOURCE): float16 halves",
    ("kernel/triton_backend.py", "_ts_x3u"): "x3 split source: float16 halves",
    ("kernel/triton_backend.py", "_ts_kd2"): "x3 split source: float16 halves",
    ("kernel/triton_backend.py", "_ts_kdot"): "x3 split source: float16 halves",
    ("kernel/triton_backend.py", "_ts_mml"): "x3 split source: float16 halves",
}

DEF = re.compile(r"^(\s*)def\s+(\w+)\s*\(")


def _enclosing(lines, i):
    """Name of the nearest def above line i (1 based) indented less than the line, or None."""
    ind = len(lines[i - 1]) - len(lines[i - 1].lstrip())
    for k in range(i - 1, 0, -1):
        m = DEF.match(lines[k - 1])
        if m and len(m.group(1)) < ind:
            return m.group(2)
    return None


def _prose_lines(source):
    """Line numbers inside a bare string statement (a docstring or a string used as a comment).

    Such a string is never executed or emitted, so a ``tl.dot(`` there is prose about Triton, not a
    call. Strings that are values (the f strings a code generator emits) are still scanned."""
    lines = set()
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            lines.update(range(node.lineno, node.end_lineno + 1))
    return lines


def _violations():
    hits, used = [], set()
    for dirpath, _, filenames in os.walk(SRC):
        for fn in filenames:
            if not fn.endswith(".py") or fn in SKIP_FILES:
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, SRC).replace("\\", "/")
            with open(path, encoding="utf-8") as f:
                source = f.read()
            lines = source.split("\n")
            prose = _prose_lines(source)
            for i, line in enumerate(lines, 1):
                if not DOT_CALL.search(line):
                    continue
                if line.lstrip().startswith("#") or i in prose:
                    continue
                context = line + (lines[i] if i < len(lines) else "")
                if any(p.search(context) for p in EXEMPT_PATTERNS):
                    continue
                fn = _enclosing(lines, i)
                if MARKER.search(line):
                    if (rel, fn) in ALLOWED:
                        used.add((rel, fn))
                        continue
                    hits.append(f"{rel}:{i}: tf32-guard marker in {fn}, which ALLOWED does not list")
                    continue
                hits.append(f"{rel}:{i}: {line.strip()}")
    for key in sorted(set(ALLOWED) - used):
        hits.append(f"ALLOWED entry {key} has no marked tl.dot (stale)")
    return hits


def test_every_fp32_dot_sets_input_precision():
    bad = _violations()
    assert not bad, (
        "tl.dot calls without input_precision (TF32 may sneak in):\n" + "\n".join(bad)
    )


def test_only_bare_strings_count_as_prose():
    src = (
        'def gen(em):\n'
        '    """Triton rewrites ``tl.dot(a, b, zeros) + d``\n'
        '    into ``tl.dot(a, b, d)``."""\n'
        '    em.line(f"acc = tl.dot(a, b, acc)")\n'
        '    "tl.dot(x, y) as a note"\n'
        '    return "tl.dot(a, b)"\n'
    )
    assert _prose_lines(src) == {2, 3, 5}


def test_the_marker_counts_only_in_an_allowed_function():
    src = ("def _x3(a, b):\n"
           "    return tl.dot(a, b)  # tf32-guard: halves\n"
           "def other(a, b):\n"
           "    return tl.dot(a, b)  # tf32-guard: says so\n"
           "S = \"\"\"\n"
           "def _ts_kd2(a, b):\n"
           "    return tl.dot(a, b)\n"
           "\"\"\"\n")
    lines = src.split("\n")
    assert [_enclosing(lines, n) for n in (2, 4, 7)] == ["_x3", "other", "_ts_kd2"]
    assert MARKER.search(lines[1]) and not MARKER.search(lines[6])
    assert not MARKER.search("x = tl.dot(a, b)  # tf32-guard:")      # a reason is required
