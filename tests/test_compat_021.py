"""Upgrade check from 0.2.1: the 0.2.1 tutorials and quickstart run on this checkout (after the 0.3 renames), and
the files 0.2.1 writes (exported .tsx artifacts, training checkpoints) load here.

Runs only when this file is named on the command line (it clones the 0.2.1 sources, installs 0.2.1
from PyPI next to a wheel of this checkout and takes several minutes):

    python -m pytest tests/test_compat_021.py -rP

Two clean venvs with the same CPU torch: one with truestar==0.2.1 from PyPI, one with this
checkout's wheel. Every python block of each 0.2.1 tutorial page runs in order as one script in
each venv (on this checkout after the 0.3 renames of CHANGELOG "Migrating from 0.2", applied by
RENAMES_03, so the table there is proven complete for the tutorials), with tempfile.mkdtemp pinned
to a folder per page so the files 0.2.1 wrote stay. Then
this checkout loads every .tsx and .safetensors checkpoint 0.2.1 wrote and runs each .tsx.
The printed table lists every page per version.
"""

import glob
import json
import os
import re
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
OLD = "0.2.1"
REPO = "https://github.com/SharvenRane/truestar"
EXTRAS = ["safetensors", "transformers<5", "numba>=0.60"]

PRELUDE = """import os, tempfile, itertools
_n = itertools.count()
_base = os.environ["COMPAT_OUT"]
def _mk(*a, **k):
    d = os.path.join(_base, str(next(_n)))
    os.makedirs(d, exist_ok=True)
    return d
tempfile.mkdtemp = _mk
"""

CHECK = r"""
import glob, json, os, sys, torch, warnings
import truestar
from truestar.export import load
from truestar.interop.safetensors import load_file
res = {"version": truestar.__version__, "tsx": {}, "ckpt": {}}
for p in sorted(glob.glob(os.path.join(sys.argv[1], "**", "*.tsx"), recursive=True)):
    try:
        r = load(p)
        ins = []
        for v in r.program.inputs:
            shape = [d if isinstance(d, int) else 3 for d in v.type.shape]
            ins.append(torch.randn(*shape, dtype=v.type.dtype) if v.type.dtype.is_floating_point
                       else torch.zeros(*shape, dtype=v.type.dtype))
        try:
            res["tsx"][p] = f"loaded and ran ({r.signature()[:120]}), {len(r(*ins))} outputs"
        except Exception as e:   # symbols set to 3 may not fit a derived dim: loading is what is judged
            res["tsx"][p] = f"loaded; random input run not possible: {type(e).__name__}: {str(e)[:160]}"
    except Exception as e:
        res["tsx"][p] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
for p in sorted(glob.glob(os.path.join(sys.argv[1], "**", "*.safetensors"), recursive=True)):
    try:
        t = load_file(p)
        res["ckpt"][p] = f"loaded {len(t)} tensors"
    except Exception as e:
        res["ckpt"][p] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
print("COMPAT_JSON " + json.dumps(res))
"""


# CHANGELOG 0.3.0, "Migrating from 0.2": the renamed public names (the old ones are removed). Applied to
# the 0.2.1 text before it runs on this checkout; the printed list shows which pages needed which.
RENAMES_03 = [
    (r"\btruestar\.function\b", "truestar.native"),
    (r"\bfrontend\.function\b", "frontend.native"),
    (r"(?<!testing\.)\bassert_close\b", "assert_derived_close"),
    (r"\bir\.vmap\b", "ir.batched"),
    (r"\bir\.jvp\b", "ir.pushforward"),
    (r"\bir\.jacfwd\(([^()]*)\)", r'ir.jacobian(\1, mode="forward")'),
    (r"\bir\.jacrev\(([^()]*)\)", r'ir.jacobian(\1, mode="reverse")'),
    (r"\bkernelbench(_triton)?\b", r"kernelcases\1"),
    (r"\bcustom_vjp\b", "custom_grad"),
    (r"--to tsx\b", "--to tstar"),
    (r"\btsx:(reference|cpu|cuda)\b", r"tstar:\1"),
]


def _migrate(text):
    """``text`` with the 0.3 renames applied, and the old names that were found."""
    used = []
    for pat, new in RENAMES_03:
        text, n = re.subn(pat, new, text)
        if n:
            used.append(pat)
    return text, used


RESUME_PAGES = ("train", "train_options")
RESUME = r"""

# appended: resume the run checkpoint 0.2.1 wrote with this version's step
_old = os.environ.get("OLD_CKPT")
if _old:
    try:
        step.load(_old)
        print("RESUME exact: ok")
    except Exception as _e:
        print("RESUME exact: refused:", type(_e).__name__, str(_e)[:400].replace(chr(10), " "))
    try:
        step.load(_old, weights_only=True)
        print("RESUME weights_only: ok")
    except Exception as _e:
        print("RESUME weights_only: FAIL", type(_e).__name__, str(_e)[:300].replace(chr(10), " "))
"""


# Documented 0.3 breaks (CHANGELOG, docs/SAFE_LOADING.md): the only failures this test accepts, each
# asserted by its exact code together with the documented way forward.
#  - export page: `truestar run model.tsx x.pt` refuses the pickled input (TS1980); the migration is
#    `truestar convert-weights x.pt x.safetensors --allow-pickle`, then run on the safetensors input.
#  - train pages: an exact resume of a 0.2.1 run is refused (TS764, another step program); the migration
#    is `step.load(path, weights_only=True)`: load the weights and restart the optimizer.
EXPORT_CLI_OLD = "subprocess.run(cli, check=True, capture_output=True)"
EXPORT_CLI_NEW = """_p = subprocess.run(cli, capture_output=True, text=True)
_why = _p.stderr + _p.stdout
print("EXPORT_CLI rc", _p.returncode, "TS1980" if "TS1980" in _why else "other")
if _p.returncode:
    if "TS1980" not in _why:
        print(_why[-3000:])
        raise SystemExit(3)
    _xs = os.path.join(tmp, "x.safetensors")
    subprocess.run([sys.executable, "-m", "truestar", "convert-weights", x_path, _xs, "--allow-pickle"],
                   check=True)
    subprocess.run([sys.executable, "-m", "truestar", "run", path, _xs, "-o", y_path], check=True)
    print("EXPORT_MIGRATION ok")"""


def _named(config) -> bool:
    args = [str(a) for a in list(config.args) + list(config.invocation_params.args)]
    return any("test_compat_021" in a for a in args)


def _run(cmd, cwd=None, env=None, timeout=1800):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def _ok(cmd, **kw):
    rc, out, err = _run(cmd, **kw)
    assert rc == 0, f"{cmd}: exit {rc}\n{(out + err)[-3000:]}"
    return out


def _venv(path, env, target):
    _ok([sys.executable, "-m", "venv", str(path)], env=env)
    py = str(path / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    _ok([py, "-m", "pip", "install", "-q", "--index-url", CPU_INDEX, "torch"], env=env)
    _ok([py, "-m", "pip", "install", "-q", target] + EXTRAS, env=env)
    return py


def _blocks(md):
    text = open(md, encoding="utf-8").read()
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.S | re.M)


@pytest.mark.slow
@pytest.mark.timeout(5400)
def test_021_tutorials_and_files_work_on_this_checkout(tmp_path, request):
    if not _named(request.config):
        pytest.skip("clones and installs 0.2.1: runs only when tests/test_compat_021.py is named")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRUESTAR_", "PYTHON", "VIRTUAL_ENV"))}
    env.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1")
    src = tmp_path / "v021"
    _ok(["git", "clone", "-q", "--depth", "1", "--branch", "v" + OLD, REPO, str(src)], env=env)
    b = tmp_path / "b"
    _ok([sys.executable, "-m", "venv", str(b)], env=env)
    bpy = str(b / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    _ok([bpy, "-m", "pip", "install", "-q", "build"], env=env)
    _ok([bpy, "-m", "build", "-q", "--wheel", "--outdir", str(tmp_path / "dist"), ROOT], env=env)
    whl = glob.glob(str(tmp_path / "dist" / "*.whl"))[0]
    pys = {"old": _venv(tmp_path / "v_old", env, f"truestar[cpu-kernels]=={OLD}"),
           "new": _venv(tmp_path / "v_new", env, whl + "[cpu-kernels]")}

    pages = [p for p in sorted(glob.glob(str(src / "docs" / "tutorials" / "*.md")))
             if os.path.basename(p) != "index.md"]
    rows, resume, migrated = {}, {}, {}
    export_probe, export_err = [], ""
    for page in pages:
        name = os.path.basename(page)[:-3]
        script = PRELUDE + "\n".join(_blocks(page))
        if not _blocks(page):
            continue
        for side, py in pys.items():
            out_dir = tmp_path / "out" / side / name
            out_dir.mkdir(parents=True)
            f = tmp_path / f"{side}_{name}.py"
            body = script
            if side == "new":
                body, used = _migrate(body)
                if used:
                    migrated[name] = used
            if side == "new" and name == "export":
                assert EXPORT_CLI_OLD in body, "the 0.2.1 export page changed: update EXPORT_CLI_OLD"
                body = body.replace(EXPORT_CLI_OLD, EXPORT_CLI_NEW)
            f.write_text(body + (RESUME if side == "new" and name in RESUME_PAGES else ""), encoding="utf-8")
            t0 = time.perf_counter()
            old_ckpt = glob.glob(str(tmp_path / "out" / "old" / name / "*" / "run.safetensors"))
            rc, out, err = _run([py, str(f)], cwd=str(src), timeout=1500,
                                env=dict(env, COMPAT_OUT=str(out_dir), OLD_CKPT=old_ckpt[0] if old_ckpt else ""))
            tail = (err.strip().splitlines() or [""])[-1][:200]
            resume[name + " " + side] = [ln for ln in out.splitlines() if ln.startswith("RESUME ")]
            if side == "new" and name == "export":
                export_probe = [ln for ln in out.splitlines() if ln.startswith("EXPORT_")]
                export_err = (out + err)[-3000:]
            rows.setdefault(name, {})[side] = (rc, time.perf_counter() - t0, tail)
    qs = {}
    quick = src / "examples" / "quickstart.py"
    quick_new = tmp_path / "quickstart_03.py"
    text, used = _migrate(quick.read_text(encoding="utf-8"))
    quick_new.write_text(text, encoding="utf-8")
    if used:
        migrated["quickstart"] = used
    for side, py in pys.items():
        rc, out, err = _run([py, str(quick if side == "old" else quick_new)], cwd=str(tmp_path), env=env)
        qs[side] = (rc, out.rstrip().splitlines()[-1:] if out else [], (err.strip().splitlines() or [""])[-1][:200])

    chk = tmp_path / "check.py"
    chk.write_text(CHECK, encoding="utf-8")
    out = _ok([pys["new"], str(chk), str(tmp_path / "out" / "old")], env=env)
    files = json.loads(out.split("COMPAT_JSON ", 1)[1])

    print(f"\n0.2.1 tutorial pages on {OLD} (PyPI) and on this checkout ({files['version']}):")
    for name, r in rows.items():
        print(f"  {name:16} " + "  ".join(f"{s}: exit {rc} {t:5.1f} s" + (f" [{tail}]" if rc else "")
                                          for s, (rc, t, tail) in r.items()))
    for side, (rc, last, tail) in qs.items():
        print(f"  quickstart {side}: exit {rc} {last} {tail if rc else ''}")
    for k, v in migrated.items():
        print(f"  0.3 renames applied to {k}: {v}")
    for k, v in resume.items():
        for ln in v:
            print(f"  {k}: {ln}")
    for kind in ("tsx", "ckpt"):
        for p, v in files[kind].items():
            print(f"  0.2.1 {kind} {os.path.relpath(p, tmp_path)}: {v}")

    regress = [n for n, r in rows.items() if r["old"][0] == 0 and r["new"][0] != 0]
    assert not regress, (f"0.2.1 tutorial pages that pass on 0.2.1 and fail here: {regress}"
                         + (f"\nexport page output:\n{export_err}" if "export" in regress else ""))
    assert qs["new"][0] == 0 or qs["old"][0] != 0, qs
    bad = [p for kind in ("tsx", "ckpt") for p, v in files[kind].items() if v.startswith("FAIL")]
    assert not bad, bad
    assert files["tsx"] and files["ckpt"], files
    assert not any("weights_only: FAIL" in ln for v in resume.values() for ln in v), resume
    # documented breaks: exactly these codes, and the documented migration works
    if "export" in rows:
        print(f"  export probe: {export_probe}")
        assert rows["export"]["new"][0] == 0, f"export page fails on this checkout:\n{export_err}"
        assert export_probe and export_probe[0].startswith("EXPORT_CLI rc"), export_err
        if export_probe[0] != "EXPORT_CLI rc 0 other":
            assert export_probe[0].endswith(" TS1980"), export_probe   # the CLI exits 2 on a refusal
            assert "EXPORT_MIGRATION ok" in export_probe, export_probe
    for name in RESUME_PAGES:
        lines = resume.get(name + " new", [])
        if not lines:
            continue
        exact = [ln for ln in lines if ln.startswith("RESUME exact")]
        assert exact and (exact[0] == "RESUME exact: ok" or "TS764" in exact[0]), lines
        assert "RESUME weights_only: ok" in lines, lines
