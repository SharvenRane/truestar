"""What a new user hits in the first minutes: `truestar --version`, a bare `truestar`, a misspelt
command, a command without its argument, a missing optional dependency and a model with a complex
intermediate (torch.fft). Each was a confusing message or a wrong verdict on a fresh install."""

import os
import sys

import pytest
import torch

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

import truestar  # noqa: E402
from truestar import cli, deps  # noqa: E402
from truestar.agent import exception_code  # noqa: E402

TOY = """
import torch
from torch import nn


def get_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 4)).eval()


def get_inputs():
    torch.manual_seed(1)
    return torch.randn(8, 16)
"""

FFT = """
import torch
from torch import nn


class Spectrum(nn.Module):
    def forward(self, x):
        return torch.fft.rfft(x).abs()


def get_model():
    return Spectrum().eval()


def get_inputs():
    torch.manual_seed(0)
    return torch.randn(2, 16)
"""


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"truestar {truestar.__version__}"


def test_bare_command_prints_help_with_a_start(capsys):
    assert cli.main([]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "usage: truestar" in err and "start here:" in err and "truestar check model.py" in err
    # the usage line names COMMAND, not a brace list of every command
    assert "{check," not in err.splitlines()[0]


def test_misspelt_command_suggests_the_nearest(capsys):
    assert cli.main(["chek", "model.py"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "did you mean 'check'" in err


def test_missing_argument_shows_that_commands_usage(capsys):
    assert cli.main(["check"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert err.startswith("usage: truestar check ")
    assert "truestar check: error: the following arguments are required: model" in err
    assert "truestar check --help" in err


def test_invalid_choice_far_from_every_choice_keeps_the_list(capsys):
    assert cli.main(["export", "m.py", "-o", "m.tstar", "--to", "zzzz"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "invalid choice: 'zzzz'" in err and "tstar" in err


def test_exception_code_keeps_a_carried_code():
    err = deps.MissingDependencyError("numba", "The compiled executor on 'cpu'")
    code, msg = exception_code(err)
    assert code == "TS022"
    assert not msg.startswith("TS022") and 'pip install "truestar[cpu-kernels]"' in msg
    assert exception_code(ValueError("bad")) == ("TS021", "ValueError: bad")
    assert exception_code(cli.ModelFileError("m.py not found")) == ("TS020", "m.py not found")


def test_bits_record_without_numba_names_ts022(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "numba", None)
    model = tmp_path / "toy.py"
    model.write_text(TOY)
    rc = cli.main(["bits", "record", str(model), "-o", str(tmp_path / "BITS.json")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "error [TS022]:" in err and "TS021" not in err
    assert 'pip install "truestar[cpu-kernels]"' in err


def test_complex_intermediate_is_not_judged_by_the_derived_bound(tmp_path, capsys):
    from truestar.tolerance import derive, policy_for

    torch.manual_seed(0)
    x = torch.randn(2, 16)

    class Spectrum(torch.nn.Module):
        def forward(self, x):
            return torch.fft.rfft(x).abs()

    m = Spectrum()
    tol = derive(m, (x,), like=[m(x)], dtype=torch.float32, device="cpu", cache=False,
                 policy=policy_for(torch.float32, "cpu", False))
    assert "aten._fft_r2c" in tol.unknown_ops
    model = tmp_path / "spectrum.py"
    model.write_text(FFT)
    rc = cli.main(["check", str(model), "--backends", "cpu", "--no-repro"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "overall: OK" in out


@pytest.mark.parametrize("have,warn", [("2.7.1+cpu", True), ("2.8.0", False), ("2.15.0+cu128", False),
                                       ("2.16.0", True), ("2.16.0.dev20261201", True)])
def test_untested_torch_is_named_once_on_stderr(monkeypatch, capsys, have, warn):
    from importlib import metadata

    real_version, real_requires = metadata.version, metadata.requires
    monkeypatch.setattr(metadata, "version", lambda d: have if d == "torch" else real_version(d))
    monkeypatch.setattr(metadata, "requires", lambda d: ["torchvision>=0.1", "torch<2.16,>=2.8",
                                                         "numpy<3,>=1.22"] if d == "truestar"
                        else real_requires(d))
    assert (cli.untested_torch() is not None) == warn
    assert cli.main(["explain", "TS010"]) == 0
    err = capsys.readouterr().err
    assert ("is outside the range this release is tested with" in err) == warn


def test_shared_kernel_build_is_announced_once(tmp_path, monkeypatch, capsys):
    pytest.importorskip("numba")
    from truestar.kernel import cpu_shared

    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cpu_shared, "_NOTED", [])
    mark = cpu_shared._first_build("contract")
    assert mark is not None and str(tmp_path) in str(mark)
    assert "building Truestar's shared CPU kernels once on this machine" in capsys.readouterr().err
    assert cpu_shared._first_build("contract32") is not None      # not built yet, but no second note
    assert capsys.readouterr().err == ""
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.touch()
    monkeypatch.setattr(cpu_shared, "_NOTED", [])
    assert cpu_shared._first_build("contract") is None             # built before: silent
    assert capsys.readouterr().err == ""


def test_uncacheable_generated_kernel_warning_is_hidden_and_others_are_not():
    import warnings

    from truestar.kernel import compiler

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        compiler._quiet_uncacheable_kern()
        warnings.warn('\x1b[1mCannot cache compiled function "kern" as it uses dynamic globals (such as '
                      'ctypes pointers and large global arrays)\x1b[0m')
        warnings.warn('Cannot cache compiled function "user_fn" as it uses dynamic globals')
    assert [str(w.message) for w in seen] == ['Cannot cache compiled function "user_fn" as it uses dynamic globals']
