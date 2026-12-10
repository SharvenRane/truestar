"""Release smoke: build the wheel and the sdist from this checkout, install each into its own clean
venv and run what a new user runs first (import, version, the CLI, the quickstart).

Runs only when this file is named on the command line (it builds, downloads torch and takes minutes):

    python -m pytest tests/test_release_install.py -rP

TRUESTAR_RELEASE_TORCH_INDEX picks the torch wheel index (default: the CPU index). Set it to a CUDA
index, or to "inherit" to reuse the torch of the running interpreter through a .pth file, to smoke
the CUDA path on a GPU machine. The printed table lists every step, its time and exit code, the
wheel's size and its file count.
"""

import glob
import os
import subprocess
import sys
import time
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def _named(config) -> bool:
    args = [str(a) for a in list(config.args) + list(config.invocation_params.args)]
    return any("test_release_install" in a for a in args)


def _run(name, cmd, cwd, env, rows, timeout=1800):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    rows.append((name, time.perf_counter() - t0, p.returncode))
    out = p.stdout + p.stderr
    assert p.returncode == 0, f"{name}: exit {p.returncode}\n{out[-3000:]}"
    # stdout only: a third party warning on stderr (numba without a CUDA toolkit) must not end the text
    return p.stdout


def _venv(path, env, rows, label):
    _run(f"{label}: python -m venv", [sys.executable, "-m", "venv", str(path)], None, env, rows)
    bindir = path / ("Scripts" if os.name == "nt" else "bin")
    py = str(bindir / ("python.exe" if os.name == "nt" else "python"))
    index = os.environ.get("TRUESTAR_RELEASE_TORCH_INDEX", CPU_INDEX)
    if index == "inherit":
        import torch
        site = os.path.dirname(os.path.dirname(torch.__file__))
        sp = subprocess.run([py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                            capture_output=True, text=True).stdout.strip()
        with open(os.path.join(sp, "_inherit_torch.pth"), "w") as f:
            f.write(site + "\n")
    else:
        _run(f"{label}: pip install torch", [py, "-m", "pip", "install", "-q", "--index-url", index, "torch"],
             None, env, rows)
    return py, bindir


@pytest.mark.slow
@pytest.mark.timeout(5400)
def test_wheel_and_sdist_install_and_run_in_clean_venvs(tmp_path, request):
    if not _named(request.config):
        pytest.skip("builds and downloads torch: runs only when tests/test_release_install.py is named")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRUESTAR_", "PYTHON", "VIRTUAL_ENV"))}
    env.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONIOENCODING="utf-8")
    rows = []
    dist = tmp_path / "dist"
    build = tmp_path / "buildenv"
    _run("build venv", [sys.executable, "-m", "venv", str(build)], None, env, rows)
    bpy = str(build / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    _run("pip install build", [bpy, "-m", "pip", "install", "-q", "build"], None, env, rows)
    _run("python -m build", [bpy, "-m", "build", "--outdir", str(dist), ROOT], None, env, rows)
    whl = glob.glob(str(dist / "*.whl"))[0]
    sdist = glob.glob(str(dist / "*.tar.gz"))[0]
    with zipfile.ZipFile(whl) as z:
        names = z.namelist()
    data = [n for n in names if n.startswith("truestar/") and not n.endswith(".py")]
    want = []
    for dp, _, fs in os.walk(os.path.join(ROOT, "src", "truestar")):
        for f in fs:
            if not f.endswith((".py", ".pyc")) and "__pycache__" not in dp:
                want.append(os.path.relpath(os.path.join(dp, f), os.path.join(ROOT, "src")).replace(os.sep, "/"))
    missing = sorted(set(want) - set(data))

    work = tmp_path / "work"
    work.mkdir()
    import truestar
    version = truestar.__version__
    results = {}
    for label, target in (("wheel", f"{whl}[cpu-kernels]"), ("sdist", f"{sdist}[cpu-kernels]")):
        py, bindir = _venv(tmp_path / f"venv_{label}", env, rows, label)
        e = dict(env, PATH=str(bindir) + os.pathsep + env.get("PATH", ""))
        _run(f"{label}: pip install", [py, "-m", "pip", "install", "-q", target], work, e, rows)
        where = _run(f"{label}: import", [py, "-c", "import truestar, torch; print(truestar.__version__, "
                     "truestar.__file__, torch.__version__, torch.cuda.is_available())"], work, e, rows)
        exe = str(bindir / ("truestar.exe" if os.name == "nt" else "truestar"))
        _run(f"{label}: truestar --help", [exe, "--help"], work, e, rows)
        _run(f"{label}: truestar switches", [exe, "switches"], work, e, rows)
        _run(f"{label}: truestar codes", [exe, "codes"], work, e, rows)
        _run(f"{label}: truestar certs check", [exe, "certs", "check"], work, e, rows)
        _run(f"{label}: truestar backends", [exe, "backends"], work, e, rows)
        qs = _run(f"{label}: examples/quickstart.py", [py, os.path.join(ROOT, "examples", "quickstart.py")],
                  work, e, rows)
        cuda = where.strip().endswith("True")
        # with a GPU, --bench also runs the float32 step on CUDA (first call float64 check on); the
        # timings it prints are not a measurement, only the exit code and the CUDA line count here
        mlp = _run(f"{label}: examples/nn_mlp.py" + (" --bench (CUDA)" if cuda else ""),
                   [py, os.path.join(ROOT, "examples", "nn_mlp.py"), "--steps", "12"] + (["--bench"] if cuda else []),
                   work, e, rows)
        if cuda:
            assert "float32 cuda: worst relative loss difference" in mlp, mlp[-2000:]
        results[label] = (where.strip(), qs)

    print(f"\nwheel {os.path.basename(whl)}: {os.path.getsize(whl)} bytes, {len(names)} files; "
          f"sdist {os.path.getsize(sdist)} bytes; package data missing from the wheel: {missing or 'none'}")
    for label, (where, _) in results.items():
        print(f"  {label} venv: {where}")
    for name, took, rc in rows:
        print(f"  {name:40} {took:7.1f} s  exit {rc}")
    assert not missing, missing
    for label, (where, qs) in results.items():
        assert where.startswith(version + " ") and "site-packages" in where, (label, where)
        assert "the same request again gives the same bits: True" in qs and qs.rstrip().endswith("OK"), (label, qs)
