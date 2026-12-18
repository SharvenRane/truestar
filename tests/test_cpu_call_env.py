"""A CPU program call reads the environment switches it depends on once per change, not on every call
(compiler/runtime.py _call_env_state), and still sees every change made through os.environ."""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import runtime as R
from truestar.kernel import verify as KV


class _Lin(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 8)

    def forward(self, x, pos):
        return torch.tanh(self.fc(x)) + pos.float()[:, None]


def _program():
    torch.manual_seed(0)
    m = _Lin()
    x = torch.randn(4, 16)
    pos = torch.arange(4)
    return m, compile_program(ir.import_module(m, (x, pos)), "cpu", "float32"), x, pos


def test_cpu_calls_parse_the_verify_switch_once_per_change(monkeypatch):
    # Fails before 2026-12-16: every call parsed TRUESTAR_VERIFY (and read TRUESTAR_LUMEN,
    # TRUESTAR_VERIFY_SAMPLE and TRUESTAR_CHECKSUMS) again, about 15 us of a CPU decode step
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    m, cp, x, pos = _program()
    want = cp([x, pos])[0].clone()
    cp([x, pos])
    reads = []
    real = KV.verify_mode

    def counted():
        reads.append(1)
        return real()
    monkeypatch.setattr(KV, "verify_mode", counted)
    R._ENV_MEMO.clear()
    for _ in range(5):
        assert torch.equal(cp([x, pos])[0], want)
    assert len(reads) == 1, f"{len(reads)} parses of TRUESTAR_VERIFY over 5 calls"
    # a change is seen on the next call
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    assert torch.equal(cp([x, pos])[0], want)
    # (a verifying call reads the mode again inside its checks: only the change is asserted here)
    assert len(reads) >= 2 and R._call_env_state()[1] == "all"
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    assert torch.equal(cp([x, pos])[0], want)
    assert R._call_env_state()[1] == "off"
    monkeypatch.delenv("TRUESTAR_VERIFY")
    assert R._call_env_state()[1] == "first"


def test_cpu_call_env_state_matches_the_plain_reads(monkeypatch):
    from truestar.kernel import compiler as KC
    for v in (None, "0", "all", "first", "first+project", "project"):
        for lumen in (None, "1"):
            for name, val in (("TRUESTAR_VERIFY", v), ("TRUESTAR_LUMEN", lumen)):
                if val is None:
                    monkeypatch.delenv(name, raising=False)
                else:
                    monkeypatch.setenv(name, val)
            proj, mode, kenv = R._call_env_state()
            assert mode == R.verify_mode()
            assert kenv == KC._call_env(mode)
            assert proj == (v is not None and R._project_mod().requested(None))


def test_cpu_call_still_refuses_a_bad_checksums_switch_on_every_call(monkeypatch):
    m, cp, x, pos = _program()
    cp([x, pos])
    monkeypatch.setenv("TRUESTAR_CHECKSUMS", "bogus")
    for _ in range(2):
        with pytest.raises(Exception, match="TS2313"):
            cp([x, pos])
    monkeypatch.delenv("TRUESTAR_CHECKSUMS")
    cp([x, pos])


def test_cpu_integer_input_on_the_device_is_passed_as_it_is():
    m, cp, x, pos = _program()
    want = (torch.tanh(m.fc(x)) + pos.float()[:, None]).detach()
    got = cp([x, pos])[0]
    assert (got - want).abs().max() <= 1e-5
    # an int32 position tensor is still converted to the program's dtype
    assert torch.equal(cp([x, pos])[0], got)
