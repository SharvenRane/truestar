"""ir.serialize.program_hash feeds the digest chunk by chunk: no joined copy of every weight and no
second copy behind the metadata (a warm ResNet 18 process hashes 45 MB of weights to name its
record). The digest is the one the joined form gives."""

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from truestar import ir  # noqa: E402
from truestar.ir import serialize as S  # noqa: E402


def _program(seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 4)).eval()
    return ir.import_module(m, (torch.randn(2, 16),))


def test_the_streamed_digest_is_the_joined_digest():
    p = _program()
    assert S.program_hash(p) == S._encode(p)[2]
    assert S.program_hash(_program(1)) != S.program_hash(p)


def test_program_hash_builds_no_joined_buffer(monkeypatch):
    p = _program()
    want = S._encode(p)[2]

    def refuse(program):
        raise AssertionError("program_hash went through the joined encoding")
    monkeypatch.setattr(S, "_encode", refuse)
    assert S.program_hash(p) == want
