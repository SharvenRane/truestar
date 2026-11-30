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
    "kernelbench_triton.py",  # third party kernel bench driver, not shipped
    "tcexact.py",             # integer arithmetic via float accumulators by design
}

SKIP_DIRS = set()

KNOWN_NON_FP32 = {
    ("quant/kernels.py", 139),    # w8: a is fp16/bf16 (checked by _check_x), bw is int8 widened to a's dtype
    ("quant/kernels.py", 206),    # w4 group boundary bug variant: xl, xh fp16/bf16, lo, hi int4 in fp16/bf16
    ("quant/kernels.py", 215),    # w4: xl, xh fp16/bf16, lo, hi exact int4 (minus zero point) in fp16/bf16
    ("quant/kernels.py", 242),    # fp8 W8A8: a and b are float8 (e4m3 or e5m2), never float32
    ("quant/kernels.py", 334),    # fp8b block W8A8: a and b are float8 e4m3, never float32
    ("quant/kernels.py", 503),    # nf4: xl, xh fp16/bf16, wl, wh NF4 levels times absmax cast to the activation dtype
    ("kvquant/__init__.py", 424), # q and kk are in dt (float16/bfloat16)
    ("kvquant/__init__.py", 432), # p and vv are in dt
    ("kvquant/__init__.py", 446), # q and kk cast to dt
    ("kvquant/__init__.py", 455), # p and vv cast to dt
    ("linattn/triton_kernels.py", 233),  # linear attention in model dtype (float16/bfloat16)
}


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
    hits = []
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
                if (rel, i) in KNOWN_NON_FP32:
                    continue
                hits.append(f"{rel}:{i}: {line.strip()}")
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
