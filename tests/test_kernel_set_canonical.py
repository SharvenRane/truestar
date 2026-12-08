"""The kernel set digest is canonical and complete (scripts/kernel_diff.py, scripts/bits_line.py).

Before this rule a core build silently dropped what its machine could not build: without transformers the
17 zoo/hf programs vanished and the 4 Llama decode steps were recorded as "does not compile", so a kernel
change in exactly those programs left the digest (and the bits marker) unchanged. Static kernels were
hashed by ``ast.dump``, whose text differs between Python 3.12 and 3.13. Now:

* a core build holds exactly the 190 programs of scripts/kernel_set_programs.txt or fails, and a program
  failing with ImportError stops the build;
* ``--canonical`` (what bits_line builds) refuses unless the installed versions are those of
  scripts/kernel_set_env.txt;
* nothing else of the machine enters the digest: two processes with other hash seeds and other optional
  packages give the same digest, and the static kernel hash does not depend on ``ast.dump``.

Fail before (2e81477f): scripts/kernel_set_programs.txt, kernel_set_env.txt, check_program_set,
canonical_problems and _ast_text do not exist, and ``kernel_diff.py list`` without transformers prints 173
names with exit 0."""

import ast
import importlib.util
import re
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KD_PATH = ROOT / "scripts" / "kernel_diff.py"
BL_PATH = ROOT / "scripts" / "bits_line.py"


def _tool():
    spec = importlib.util.spec_from_file_location("kernel_diff_canonical_under_test", KD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


KD = _tool()

# run a script with some top level packages made unimportable (an environment without them): a None
# entry in sys.modules makes ``import`` fail and ``importlib.util.find_spec`` report the package absent
BLOCKED_RUN = textwrap.dedent("""
    import runpy, sys
    for name in set(sys.argv[1].split(",")) - {""}:
        sys.modules[name] = None
    script = sys.argv[2]
    sys.argv = sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
""")


def _env(seed: str = "0"):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONHASHSEED"] = seed
    return env


def _run_blocked(blocked, script, *args, seed="0", timeout=600):
    return subprocess.run([sys.executable, "-c", BLOCKED_RUN, ",".join(blocked), str(script), *args],
                          capture_output=True, text=True, env=_env(seed), cwd=str(ROOT), timeout=timeout)


# ------------------------------------------------------------------------------ the listed set


def test_the_listed_core_set_has_190_programs_including_hf_and_decode():
    names = KD.listed_programs(ROOT)
    assert len(names) == 190 and len(set(names)) == 190
    hf = [n for n in names if n.startswith("zoo/hf/")]
    decode = [n for n in names if n.startswith("decode/")]
    assert len(hf) == 17 and len(decode) == 4          # the programs a build without transformers lost
    assert "zoo/hf/llama@bf16" in hf and "decode/llama_paged@det" in decode


def test_a_program_set_missing_an_entry_fails():
    listed = KD.listed_programs(ROOT)
    KD.check_program_set(listed, listed)               # the whole set passes
    with pytest.raises(KD.IncompleteSet, match="zoo/hf/gpt2") as e:
        KD.check_program_set([n for n in listed if n != "zoo/hf/gpt2"], listed)
    assert "1 listed programs are missing" in str(e.value)
    with pytest.raises(KD.IncompleteSet, match="not in scripts/kernel_set_programs.txt"):
        KD.check_program_set(listed + ["zoo/nn/new_layer"], listed)


def test_a_core_build_of_a_smaller_table_stops_before_building(monkeypatch):
    listed = KD.listed_programs(ROOT)

    class Short:
        def __init__(self, tree, which="core"):
            self.table = {n: (lambda: pytest.fail("built a program of an incomplete set")) for n in listed[1:]}
            self.skipped = {}

        def names(self, only=None):
            return sorted(self.table)
    monkeypatch.setattr(KD, "Programs", Short)
    with pytest.raises(KD.IncompleteSet, match=re.escape(listed[0])):
        KD.build_manifest(ROOT, "core", static=False)


def test_a_program_failing_on_a_missing_package_stops_the_build():
    def needs_pkg():
        import truestar_no_such_package  # noqa: F401
    with pytest.raises(KD.IncompleteSet, match="unit/needs_pkg needs a package"):
        KD.build_manifest(ROOT, programs={"unit/needs_pkg": needs_pkg}, static=False)


def test_without_transformers_the_core_set_is_refused_not_shrunk():
    r = _run_blocked(["transformers"], KD_PATH, "list")
    assert r.returncode == 2, (r.returncode, r.stdout[-500:], r.stderr[-2000:])
    assert "FAILED" in r.stderr and "transformers" in r.stderr
    assert r.stdout.strip() == ""                       # no partial list


def test_without_torchvision_the_core_set_is_refused_not_shrunk():
    r = _run_blocked(["torchvision"], KD_PATH, "list")
    assert r.returncode == 2 and "torchvision" in r.stderr, r.stderr[-2000:]


# ------------------------------------------------------------------------------ the canonical environment


def test_the_env_pins_are_exact_and_name_the_optional_packages():
    pins = KD.env_pins()
    assert set(pins) == {"torch", "torchvision", "transformers", "sympy"}
    assert all(v and v[0].isdigit() for v in pins.values())


def test_canonical_problems_rule():
    pins = {"torch": "2.15.0", "transformers": "4.48.0"}
    assert KD.canonical_problems(pins, {"torch": "2.15.0+cpu", "transformers": "4.48.0"}, try_import=False) == []
    p = KD.canonical_problems(pins, {"torch": "2.11.0+cu128", "transformers": "4.48.0"}, try_import=False)
    assert p == ["torch 2.11.0+cu128 is installed, the canonical environment has torch==2.15.0"]
    p = KD.canonical_problems(pins, {"torch": "2.15.0", "transformers": None}, try_import=False)
    assert p == ["transformers is not installed (the canonical environment has transformers==4.48.0)"]


def test_canonical_build_refuses_an_environment_without_transformers(tmp_path):
    r = _run_blocked(["transformers"], KD_PATH, "build", "--canonical", "--out", str(tmp_path / "m.json"))
    assert r.returncode == 2 and "not the canonical environment" in r.stderr and "transformers" in r.stderr
    assert not (tmp_path / "m.json").exists()


def test_bits_line_digest_refuses_an_environment_without_transformers():
    r = _run_blocked(["transformers"], BL_PATH, "digest", "HEAD", "--repo", str(ROOT))
    assert r.returncode == 2, (r.stdout[-500:], r.stderr[-2000:])
    assert "REFUSED" in r.stderr and "transformers" in r.stderr
    assert r.stdout.strip() == ""                       # no digest printed


# ------------------------------------------------------------------------------ no machine input


DIGEST_SCRIPT = textwrap.dedent("""
    import importlib.util, sys
    import torch
    from torch import nn
    spec = importlib.util.spec_from_file_location("kd", sys.argv[1])
    KD = importlib.util.module_from_spec(spec); sys.modules["kd"] = KD; spec.loader.exec_module(KD)
    from truestar import ir

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(16, 32), nn.Linear(32, 8)

        def forward(self, x):
            return torch.softmax(self.b(torch.tanh(self.a(x))), dim=-1)

    def mlp():
        torch.manual_seed(0)
        return ir.import_module(Net().eval(), (torch.randn(4, 16),), name="net")
    progs = {"unit/net": lambda: (mlp(), "float32", {}), "unit/net@det": lambda: (mlp(), "float32", {"deterministic": True})}
    man = KD.build_manifest(KD.HERE.parents[1], programs=progs, static=True)
    print("DIGEST", man["digest"], len(man["static"]))
""")


def test_digest_is_the_same_in_two_constructed_environments(tmp_path):
    """Environment A: hash seed 1, nothing blocked. Environment B: hash seed 2 and the optional packages
    numba and triton unimportable. Same tree, same digest (generated and static kernels)."""
    script = tmp_path / "digest.py"
    script.write_text(DIGEST_SCRIPT, encoding="utf-8")
    out = []
    for blocked, seed in (([], "1"), (["numba", "triton"], "2")):
        r = _run_blocked(blocked, script, str(KD_PATH), seed=seed)
        assert r.returncode == 0, r.stderr[-2000:]
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("DIGEST")]
        assert line, r.stdout[-1000:]
        out.append(line[0])
    assert out[0] == out[1]
    assert int(out[0].split()[2]) > 100                 # the static kernels were in it


def test_static_kernel_hash_does_not_depend_on_the_python_version():
    """Python 3.13's ast.dump omits None and empty list fields that 3.12 writes. _ast_text omits them on
    every version, so a tree as 3.12 builds it and the same tree as 3.13 dumps it hash the same."""
    src = "@triton.jit\ndef k(x, y: int = 2, *, z=None):\n    return [x + y for _ in range(3)]\n"
    fn = ast.parse(src).body[0]
    stripped = ast.parse(src).body[0]
    for node in ast.walk(stripped):                     # what 3.13's dump leaves out: empty lists and None
        for name in list(node._fields):
            v = getattr(node, name, None)
            if v is None or (isinstance(v, list) and not v):
                if hasattr(node, name):
                    delattr(node, name)
    assert ast.dump(fn) != ast.dump(stripped)           # the old hash input differs between the two
    assert KD._ast_text(fn) == KD._ast_text(stripped)
    assert "type_params" not in KD._ast_text(fn) and "decorator_list" in KD._ast_text(fn)
    text = KD._ast_text(fn)
    assert "lineno" not in text and "col_offset" not in text
    assert KD._ast_text(ast.parse(src.replace("+ y", "- y")).body[0]) != text


def test_errors_are_recorded_without_machine_paths(tmp_path):
    def refuse():
        raise RuntimeError(f"cannot read {tmp_path / 'x.bin'} under {ROOT}")
    man = KD.build_manifest(ROOT, programs={"unit/refuse": refuse}, static=False)
    err = man["programs"]["unit/refuse"]["error"]
    assert str(ROOT) not in err and str(tmp_path) not in err and "<path>" in err


def test_build_processes_fix_the_hash_seed():
    assert KD._child_env(ROOT)["PYTHONHASHSEED"] == "0"
