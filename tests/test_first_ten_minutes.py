"""docs/FIRST_TEN_MINUTES.md runs top to bottom on a CPU, every block, in order.

The page holds only two kinds of fenced block: ```sh blocks, which run, and ```text blocks, the
output of the sh block before them. Each sh block runs as one `bash -e` script in the same empty
temporary folder, so files one block writes are there for the next. Its exit code must be 0, or
the number in an `# exits N` comment on its last line. Every line of the text block after it,
except `...`, must appear in its output (stdout and stderr), in that order.

One block is not run: the install block (git clone, venv, torch, `pip install ".[cpu-kernels]"`),
which installs the package itself. In its place `truestar` and `python` on PATH are small shims
that run this checkout's `src` with the interpreter running the tests, appended to PYTHONPATH so
a block's own `PYTHONPATH=badbuild` prefix still works.
"""

import os
import re
import shutil
import subprocess
import sys
import time

import pytest
import platform as _platform

# torch's own CPU kernels on arm64 (torch 2.15 on a Graviton3, 0.6 J4, local_agents/DONE_06_L9.md):
# strict, so a torch that fixes them fails here and the mark is removed
_TORCH_ARM64 = pytest.mark.xfail(_platform.machine().lower() in ("arm64", "aarch64"), strict=True,
                                 reason="torch on arm64: " + "float32 tanh up to 1324 ulp off (0.56 on x86_64), so the page's toy model (Linear, Tanh) checks SUSPECT")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "docs", "FIRST_TEN_MINUTES.md")
SRC = os.path.join(ROOT, "src")
FENCE = re.compile(r"^```([A-Za-z]*)\n(.*?)^```\s*$", re.S | re.M)
EXITS = re.compile(r"#\s*exits\s+(\d+)\s*$")
INSTALL = ('pip install ".[cpu-kernels]"', "pip install torch", "python -m venv", "git clone")


def blocks():
    """(language, text) of every fenced block of the page, in order."""
    with open(PAGE, encoding="utf-8") as f:
        return [(m.group(1), m.group(2)) for m in FENCE.finditer(f.read())]


def steps():
    """(index, script, expected exit, expected lines) per sh block, the install block left out."""
    out, bl = [], blocks()
    for i, (lang, text) in enumerate(bl):
        if lang != "sh" or is_install(text):
            continue
        last = text.rstrip().splitlines()[-1]
        m = EXITS.search(last)
        want = []
        if i + 1 < len(bl) and bl[i + 1][0] == "text":
            want = [ln.strip() for ln in bl[i + 1][1].splitlines() if ln.strip() and ln.strip() != "..."]
        out.append((i, text, int(m.group(1)) if m else 0, want))
    return out


def is_install(text):
    return all(s in text for s in INSTALL)


def test_the_page_has_only_run_blocks_and_one_install_block():
    bl = blocks()
    assert bl, "docs/FIRST_TEN_MINUTES.md has no blocks"
    assert {lang for lang, _ in bl} <= {"sh", "text"}, [lang for lang, _ in bl]
    installs = [i for i, (lang, text) in enumerate(bl) if lang == "sh" and is_install(text)]
    assert installs == [0], installs
    for i, (lang, _) in enumerate(bl):
        if lang == "text":
            assert i > 0 and bl[i - 1][0] == "sh", f"text block {i} does not follow a sh block"
    st = steps()
    assert len(st) == sum(1 for lang, _ in bl if lang == "sh") - 1
    assert any(code == 1 for _, _, code, _ in st), "the page shows no finding"


def _shims(bindir):
    os.makedirs(bindir)
    for name, cmd in (("truestar", f'"{sys.executable}" -m truestar'), ("python", f'"{sys.executable}"')):
        path = os.path.join(bindir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/sh\nPYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{SRC}" exec {cmd} "$@"\n')
        os.chmod(path, 0o755)


def _in_order(lines, output):
    pos = 0
    for ln in lines:
        k = output.find(ln, pos)
        if k < 0:
            return ln
        pos = k + len(ln)
    return None


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="the page is a bash session")
@_TORCH_ARM64
def test_first_ten_minutes_page_runs_top_to_bottom(tmp_path):
    pytest.importorskip("numba")                 # the compiled CPU executor of step 2 and 3
    work = tmp_path / "work"
    work.mkdir()
    bindir = str(tmp_path / "bin")
    _shims(bindir)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRUESTAR_", "PYTHON", "VIRTUAL_ENV"))}
    env.update(PATH=bindir + os.pathsep + env.get("PATH", ""), CUDA_VISIBLE_DEVICES="-1",
               PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(k, "2")
    total, times = 0.0, []
    for i, script, code, want in steps():
        t0 = time.perf_counter()
        r = subprocess.run(["bash", "-e", "-c", script], cwd=work, env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=900)
        dt = time.perf_counter() - t0
        total += dt
        times.append(f"block {i}: {dt:.1f} s, exit {r.returncode}")
        output = r.stdout + r.stderr
        assert r.returncode == code, (f"block {i} exited {r.returncode}, the page says {code}\n"
                                      f"{script}\n{output[-3000:]}")
        missing = _in_order(want, output)
        assert missing is None, f"block {i}: {missing!r} not in its output (in order)\n{output[-3000:]}"
    print("\n".join(times + [f"total {total:.1f} s"]))


def test_the_page_has_a_splice_step_on_the_same_toy():
    """The optional step 5 splices the good recording of step 4 into the bad build (docs/DEBUGGER.md)."""
    st = steps()
    record = [i for i, s, _, _ in st if "truestar record toy.py -o before.tsrec" in s]
    splice = [(i, code, want) for i, s, code, want in st if "truestar splice before.tsrec" in s]
    assert record and splice, "no truestar splice step on the recording of step 4"
    i, code, want = splice[0]
    assert i > record[0] and code == 1
    assert any("first culprit is layer layer1.1" in w for w in want), want
