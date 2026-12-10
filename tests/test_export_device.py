"""Export beyond dim 0, device verification of an exported file, and the versioned file format
(docs/EXPORT.md: Dynamic dims, Device verification, File format).

Every test here fails on the tree before this change: ``dynamic_dims`` took top level argument names
only and had no ranges, an artifact held no probe and ``verify_device`` did not exist, and the format
had one version.
"""

import json
import os
import struct

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.cli import _parse_dynamic
from truestar.export import ExportError, export, load
from truestar.export import runner as R
from truestar.export.probe import DeviceVerificationError
from truestar.ir import serialize as S

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "artifacts")


def _x():
    return torch.arange(24, dtype=torch.float32).reshape(6, 4) / 10 - 1


# ----------------------------------------------------------------------------- old versions stay readable


def test_version_1_file_written_by_the_previous_format_still_loads_and_runs():
    """tests/data/artifacts/mlp_v1.tsx was written before version 2 existed (committed bytes)."""
    want = json.load(open(os.path.join(DATA, "mlp_v1.json")))
    art = S.load(os.path.join(DATA, "mlp_v1.tsx"))
    assert art.format_version == 1 and art.probes == []
    assert art.program_hash == want["program_hash"]
    r = load(os.path.join(DATA, "mlp_v1.tsx"))
    y = ir.run(r.program, torch.tensor(want["input"], dtype=torch.float64))[0]
    ref = torch.tensor(want["output64"], dtype=torch.float64)
    assert (y - ref).abs().max() <= 1e-9 * ref.abs().max()
    out = r(torch.tensor(want["input"], dtype=torch.float32))[0]
    assert out.dtype == torch.float32 and out.shape == (5, 3)


def test_the_writer_gives_a_version_1_file_the_same_bytes_it_had():
    """A file without probes is byte for byte what the version 1 writer wrote, so older readers keep working."""
    blob = open(os.path.join(DATA, "mlp_v1.tsx"), "rb").read()
    art = S.loads(blob)
    assert S.dumps(art.program, art.metadata) == blob


def test_version_1_file_has_no_probe_and_says_so():
    r = load(os.path.join(DATA, "mlp_v1.tsx"))
    with pytest.raises(DeviceVerificationError, match=r"no device probe.*format version 1.*export it again"):
        r.verify_device()


def test_version_2_file_reads_and_has_the_same_program_hash_as_version_1():
    """Probes live outside the program hash: the same model exported before and after has one hash."""
    v1 = S.load(os.path.join(DATA, "mlp_v1.tsx"))
    v2 = S.load(os.path.join(DATA, "mlp_v2.tsx"))
    assert (v1.format_version, v2.format_version) == (1, 2)
    assert v1.program_hash == v2.program_hash
    assert len(v2.probes) == 1 and v2.probes[0]["name"] == "example"
    assert [o.dtype for o in v2.probes[0]["outputs"]] == [torch.float64]
    blob = open(os.path.join(DATA, "mlp_v2.tsx"), "rb").read()
    assert S.dumps(v2.program, v2.metadata, v2.probes) == blob      # reading then writing gives the bytes


def test_newer_and_unknown_versions_are_refused_not_guessed():
    blob = open(os.path.join(DATA, "mlp_v2.tsx"), "rb").read()

    def with_version(v):
        return blob[:8] + struct.pack("<I", v) + blob[12:]

    with pytest.raises(S.ArtifactError, match=r"version 4.*reads versions 1 to 3.*newer truestar: upgrade"):
        S.loads(with_version(4))
    with pytest.raises(S.ArtifactError, match=r"unsupported artifact format version 0"):
        S.loads(with_version(0))
    with pytest.raises(S.ArtifactError, match="header says format"):   # the prefix and the header disagree
        S.loads(_rechecksum(with_version(1)))


def _rechecksum(blob):
    body = blob[:-32]
    import hashlib
    return body + hashlib.sha256(body).digest()


def test_a_damaged_probe_is_caught_by_the_file_checksum():
    blob = bytearray(open(os.path.join(DATA, "mlp_v2.tsx"), "rb").read())
    blob[-40] ^= 0x01        # a byte of the last probe tensor
    with pytest.raises(S.ArtifactError, match="checksum"):
        S.loads(bytes(blob))


def test_probe_tensors_must_follow_the_program_data():
    """A probe that points into the program's own bytes is refused (even with a valid checksum)."""
    blob = open(os.path.join(DATA, "mlp_v2.tsx"), "rb").read()
    hlen = struct.unpack_from("<Q", blob, 16)[0]
    header = json.loads(blob[24:24 + hlen])
    header["probes"][0]["inputs"][0]["offset"] = 0
    new = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    head = blob[:16] + struct.pack("<Q", len(new)) + new
    head += b"\0" * ((-len(head)) % 64)
    start = 24 + hlen + ((-(24 + hlen)) % 64)
    with pytest.raises(S.ArtifactError, match="fails its sha256|overlaps"):
        S.loads(_rechecksum(head + blob[start:-32] + b"\0" * 32))


# ----------------------------------------------------------------------------- device verification


def _mlp_artifact(tmp_path):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3)).eval()
    path = str(tmp_path / "m.tstar")
    res = export(m, _x()[:4], path)
    return path, res


def test_export_stores_a_probe_and_records_it(tmp_path):
    path, res = _mlp_artifact(tmp_path)
    rec = res.evidence["device_probe"]
    assert rec["stored"] and rec["bytes"] < 4096
    art = S.load(path)
    assert art.format_version == 2 and len(art.probes[0]["inputs"]) == 1


def test_reference_device_verification_passes(tmp_path):
    path, _ = _mlp_artifact(tmp_path)
    r = load(path, verify_device=True)
    # one check per stored probe: the example and the second batch the export checked (2026-12-09)
    assert r.device_report.passed and len(r.device_report.checks) == 2
    assert r.device_report.probe == "example, second_batch"


def test_compiled_cpu_device_verification_passes_and_reports_the_first_call_check(tmp_path):
    pytest.importorskip("numba")
    path, _ = _mlp_artifact(tmp_path)
    r = load(path, executor="cpu", verify_device=True)
    names = [c["name"] for c in r.device_report.checks]
    assert r.device_report.passed and any("first call checked against float64" in n for n in names)
    assert r.device_report.device == "cpu"


def _with_outputs(path, scale):
    art = S.load(path)
    pr = art.probes[0]
    outs = [o * (1.0 + scale) for o in pr["outputs"]]
    return S.dumps(art.program, art.metadata, [{"name": pr["name"], "inputs": pr["inputs"], "outputs": outs}])


@pytest.mark.parametrize("planted,fails", [(1e-12, False), (1e-8, True), (1e-4, True)])
def test_planted_probe_error_is_caught_at_the_bug_size_not_at_the_bar(tmp_path, planted, fails):
    """The bar is the export's 1e-9; measured agreement is about 1e-15. 1e-8 is a real bug size (10x the bar)."""
    path, _ = _mlp_artifact(tmp_path)
    bad = str(tmp_path / "bad.tstar")
    S.write_bytes(_with_outputs(path, planted), bad)
    if fails:
        with pytest.raises(DeviceVerificationError, match="stored outputs against the float64 interpreter here: FAIL"):
            load(bad, verify_device=True)
    else:
        assert load(bad, verify_device=True).device_report.passed


def test_planted_error_is_caught_on_the_compiled_executor_too(tmp_path):
    pytest.importorskip("numba")
    path, _ = _mlp_artifact(tmp_path)
    bad = str(tmp_path / "bad.tstar")
    S.write_bytes(_with_outputs(path, 1e-8), bad)
    with pytest.raises(DeviceVerificationError, match="FAIL"):
        load(bad, executor="cpu", verify_device=True)


def test_a_custom_executor_needs_a_bar_and_a_planted_error_fails_it(tmp_path, monkeypatch):
    path, _ = _mlp_artifact(tmp_path)
    monkeypatch.setitem(R.EXECUTORS, "exact", lambda prog, ins: R._reference(prog, ins))
    monkeypatch.setitem(R.EXECUTORS, "off", lambda prog, ins: [o * (1 + 1e-5) for o in R._reference(prog, ins)])
    with pytest.raises(DeviceVerificationError, match="pass tolerance="):
        load(path, executor="exact", verify_device=True)
    assert load(path, executor="exact", verify_device=True, device_tolerance=1e-6).device_report.passed
    with pytest.raises(DeviceVerificationError, match=r"off outputs against the stored outputs: FAIL"):
        load(path, executor="off", verify_device=True, device_tolerance=1e-6)


def test_device_verification_cli(tmp_path, capsys):
    path, _ = _mlp_artifact(tmp_path)
    assert R.main([path, "--verify-device"]) == 0
    assert "PASS" in capsys.readouterr().out
    assert R.main([os.path.join(DATA, "mlp_v1.tsx"), "--verify-device"]) == 1
    assert "no device probe" in capsys.readouterr().err


def test_a_large_example_uses_two_rows_and_an_unsliceable_one_stores_no_probe(tmp_path):
    torch.manual_seed(0)
    m = nn.Linear(2048, 16).eval()
    res = export(m, torch.randn(64, 2048), str(tmp_path / "big.tstar"))
    rec = res.evidence["device_probe"]
    assert rec["stored"] and rec["rows"] == 2
    assert load(str(tmp_path / "big.tstar"), verify_device=True).device_report.passed

    class Huge(nn.Module):
        def forward(self, x):
            return x.sum(0)   # dim 0 is not carried through, but the batch is still dynamic

    res = export(Huge(), torch.randn(2, 70000), str(tmp_path / "huge.tstar"), dynamic_batch=False)
    assert res.evidence["device_probe"]["stored"] is False
    assert any("no device probe stored" in w for w in res.evidence["warnings"])
    with pytest.raises(DeviceVerificationError, match="no device probe.*over the"):
        load(str(tmp_path / "huge.tstar"), verify_device=True)


# ----------------------------------------------------------------------------- dynamic dims beyond dim 0


class Pair(nn.Module):
    """x [B, T, 4] and a mask in a dict [B, T], one shared length T."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3)

    def forward(self, x, extras):
        return (self.lin(x) * extras["mask"].unsqueeze(-1)).sum(1)


def _pair_inputs(T=6, B=3):
    torch.manual_seed(1)
    return torch.randn(B, T, 4), {"mask": (torch.rand(B, T) > 0.3).float()}


def test_nested_argument_dims_share_one_symbol(tmp_path):
    x, extras = _pair_inputs()
    path = str(tmp_path / "p.tstar")
    model = Pair().eval()
    res = export(model, (x, extras), path, dynamic_dims={"x": {1: "T"}, "extras.mask": {1: "T"}})
    assert "T" in res.program.symbols
    names = [c["name"] for c in res.evidence["checks"]]
    assert "second_batch" in names and "second_T" in names
    assert res.evidence["dynamic_dims"] == {"x": {"1": "T"}, "extras.mask": {"1": "T"}}
    r = load(path)
    for T, B in ((11, 5), (2, 1)):
        xs, es = _pair_inputs(T, B)
        got = r(xs, es)
        with torch.no_grad():
            want = model(xs, es)
        assert got.shape == (B, 3) and torch.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_nested_tuple_index_paths(tmp_path):
    class Two(nn.Module):
        def forward(self, pair):
            return pair[0].sum(1) + pair[1].sum(1)

    a, b = torch.randn(3, 5), torch.randn(3, 5)
    res = export(Two().eval(), ((a, b),), str(tmp_path / "t.tstar"), dynamic_dims={"pair.0": {1: "N"}, "pair.1": {1: "N"}})
    assert "N" in res.program.symbols


def test_a_symbol_range_is_kept_and_the_second_size_stays_inside_it(tmp_path):
    x, extras = _pair_inputs(6)
    res = export(Pair().eval(), (x, extras), str(tmp_path / "r.tstar"),
                 dynamic_dims={"x": {1: ("T", 2, 8)}, "extras.mask": {1: "T"}})
    assert res.program.symbols["T"] == (2, 8)
    second = next(c for c in res.evidence["checks"] if c["name"] == "second_T")
    assert 2 <= second["input_shapes"][0][1] <= 8
    assert res.evidence["dim_ranges"]["T"] == [2, 8]
    r = load(str(tmp_path / "r.tstar"))
    xs, es = _pair_inputs(8)
    r(xs, es)
    xs, es = _pair_inputs(9)
    with pytest.raises(ir.IRError, match="outside its range"):
        r(xs, es)


def test_dynamic_dims_refusals(tmp_path):
    x, extras = _pair_inputs()
    m = Pair().eval()
    out = str(tmp_path / "z.tstar")
    with pytest.raises(ExportError, match=r"'extras.nope'.*tensors: \['x', 'extras.mask'\]"):
        export(m, (x, extras), out, dynamic_dims={"extras.nope": {1: "T"}})
    with pytest.raises(ExportError, match="outside the range"):
        export(m, (x, extras), out, dynamic_dims={"x": {1: ("T", 8, 16)}, "extras.mask": {1: "T"}})
    with pytest.raises(ExportError, match="two ranges"):
        export(m, (x, extras), out, dynamic_dims={"x": {1: ("T", 2, 8)}, "extras.mask": {1: ("T", 2, 9)}})
    with pytest.raises(ExportError, match="1 <= min <= max"):
        export(m, (x, extras), out, dynamic_dims={"x": {1: ("T", 9, 3)}})
    with pytest.raises(ExportError, match="other than the batch axis 0"):
        export(m, (x, extras), out, dynamic_dims={"x": {0: "B2"}})
    assert not os.path.exists(out)


def test_a_length_baked_into_the_model_is_still_refused_through_a_nested_path(tmp_path):
    class Baked(nn.Module):
        def forward(self, x, extras):
            return x[:, :6].sum(1) * extras["mask"][:, :6].sum(1, keepdim=True)   # the length 6 is baked in

    x, extras = _pair_inputs(6)
    with pytest.raises(ExportError, match="only works for some"):
        export(Baked().eval(), (x, extras), str(tmp_path / "b.tstar"),
               dynamic_dims={"x": {1: "T"}, "extras.mask": {1: "T"}})
    assert not os.path.exists(str(tmp_path / "b.tstar"))


def test_cli_dynamic_parser_takes_paths_and_ranges():
    assert _parse_dynamic(["x:1=T"]) == {"x": {1: "T"}}
    assert _parse_dynamic(["x:1"]) == {"x": {1: "x_1"}}
    assert _parse_dynamic(["extras.0:1,2=S"]) == {"extras.0": {1: "extras_0_1", 2: "S"}}
    assert _parse_dynamic(["x:1=T[2..8]", "m:1=T[2..8]"]) == {"x": {1: ("T", 2, 8)}, "m": {1: ("T", 2, 8)}}
    assert _parse_dynamic(["x:1=T[4..]"]) == {"x": {1: ("T", 4, None)}}
    with pytest.raises(ValueError, match="not a symbol name or NAME"):
        _parse_dynamic(["x:1=T[2-8]"])


def test_native_export_stores_a_probe_and_verifies_on_its_device(tmp_path):
    import truestar
    from truestar import Tensor

    net = truestar.nn.Sequential(truestar.nn.Linear(8, 16), truestar.nn.GELU(), truestar.nn.Linear(16, 3))

    @truestar.native
    def predict(p: net.spec, x: Tensor["B", 8]) -> Tensor["B", 3]:
        return net(p, x)

    res = export(predict, (net.init(seed=0), torch.randn(4, 8)), str(tmp_path / "n.tstar"), weights=["p"])
    assert res.evidence["device_probe"]["stored"]
    assert load(str(tmp_path / "n.tstar"), verify_device=True).device_report.passed
    pytest.importorskip("numba")
    assert load(str(tmp_path / "n.tstar"), executor="cpu", verify_device=True).device_report.passed


# ----------------------------------------------------------------------------- reloads free their programs


def test_a_dropped_runner_frees_its_program_and_a_runner_compiles_once(monkeypatch):
    """A12 leak check: the compiled executor cached each program it ran in a module level dict keyed
    by id(program), so every artifact a process loaded stayed alive with its weights. The compiled
    form now lives on the program: one runner compiles once, a dropped one is freed, and a copy of
    the program does not carry the compiled form."""
    import copy
    import gc
    import weakref
    from truestar.compiler import executor as X
    want = json.load(open(os.path.join(DATA, "mlp_v1.json")))
    x = torch.tensor(want["input"], dtype=torch.float32)
    made = []
    real = X.compile_program
    monkeypatch.setattr(X, "compile_program", lambda *a, **k: made.append(1) or real(*a, **k))
    r = load(os.path.join(DATA, "mlp_v1.tsx"), executor="cpu")
    a, b = r(x)[0], r(x)[0]
    assert len(made) == 1 and torch.equal(a, b)
    c = copy.deepcopy(r.program)
    assert not c.__dict__.get(getattr(X, "_ON", "_ts_export_compiled"))
    ref = weakref.ref(r.program)
    del r, c
    gc.collect()
    assert ref() is None
