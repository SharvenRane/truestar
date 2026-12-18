"""scripts/gpu_suite.py: the GPU gate's suite as bounded test sets (one new pytest process per set),
then the multi process files of ci.yml's SERIAL list one test at a time. CPU only."""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _runner():
    spec = importlib.util.spec_from_file_location("gpu_suite", os.path.join(ROOT, "scripts", "gpu_suite.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_serial_files_are_ci_yml_s_list_and_exist():
    g = _runner()
    serial = g.serial_files()
    # the files whose ranks the 0.6 gate saw killed or timed out under three workers
    for f in ("tests/test_kernelcheck.py", "tests/test_sharded_step.py", "tests/test_pipeline_step.py"):
        assert f in serial
    assert len(serial) == len(set(serial)) >= 20
    assert all(os.path.isfile(os.path.join(ROOT, f)) for f in serial)


def test_every_pass_is_its_own_process_and_the_serial_files_run_once(tmp_path):
    g = _runner()
    cmds = g.commands("py", 3, 4, 1800, str(tmp_path), "tests", ["-x"])
    names = [n for n, _ in cmds]
    assert names == ["slice1", "slice2", "slice3", "slice4", "serial"]
    serial = g.serial_files()
    for i, (name, cmd) in enumerate(cmds[:4], 1):
        assert cmd[:3] == ["py", "-m", "pytest"]
        assert cmd[cmd.index("--splits") + 1] == "4" and cmd[cmd.index("--group") + 1] == str(i)
        assert cmd[cmd.index("-n") + 1] == "3" and cmd[cmd.index("--dist") + 1] == "loadfile"
        assert {f"--ignore={f}" for f in serial} <= set(cmd)
        assert cmd[-1] == "tests" and "-x" in cmd
    scmd = cmds[-1][1]
    assert "-n" not in scmd and "no:xdist" in scmd and scmd[-len(serial):] == serial
    junits = [c for _, cmd in cmds for c in cmd if c.startswith("--junitxml=")]
    assert len(set(junits)) == 5


def test_one_slice_runs_the_suite_without_a_split(tmp_path):
    g = _runner()
    cmds = g.commands("py", 2, 1, 600, str(tmp_path), "tests", [])
    assert "--splits" not in cmds[0][1] and cmds[0][1][cmds[0][1].index("-n") + 1] == "2"


def test_every_pass_shares_one_kernel_cache_unless_the_caller_set_one():
    """Fails before: no pass_env, every set's session made its own empty kernel cache (conftest)."""
    g = _runner()
    env = g.pass_env("/tmp/k", {"PATH": "/bin"})
    assert env == {"PATH": "/bin", "TRUESTAR_CACHE_DIR": "/tmp/k"}
    assert g.pass_env("/tmp/k", {"TRUESTAR_CACHE_DIR": "/mine"})["TRUESTAR_CACHE_DIR"] == "/mine"


def test_the_summary_counts_every_outcome_and_names_the_failures(tmp_path):
    g = _runner()
    p = tmp_path / "j.xml"
    p.write_text('<testsuites><testsuite name="pytest">'
                 '<testcase classname="tests.test_a" name="t1"/>'
                 '<testcase classname="tests.test_a" name="t2"><failure message="x"/></testcase>'
                 '<testcase classname="tests.test_b" name="t3"><error message="y"/></testcase>'
                 '<testcase classname="tests.test_b" name="t4"><skipped message="z"/></testcase>'
                 '</testsuite></testsuites>')
    assert g.junit_counts(str(p)) == (1, 1, 1, 1, ["tests.test_a::t2", "tests.test_b::t3"])


def test_a_dry_run_prints_every_command(capsys):
    g = _runner()
    assert g.main(["--dry-run", "--workers", "2", "--slices", "3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out] == ["slice1", "slice2", "slice3", "serial"]
