"""Referee request log and standalone verify (docs/REFEREE.md, request log): a log replays anywhere,
an honest request agrees, a one ulp change at any op is named at that op, a self consistent forgery
is caught by the replay, a damaged line is never called a divergence, and the format refuses what it
does not know."""

import base64
import json
import os
import subprocess
import sys

import pytest
import torch

from truestar import referee as R
from truestar.fingerprint.models import portable_normal
from truestar.referee import core as C
from truestar.referee import log as L
from truestar.referee import spec as S
from truestar.referee import verify as V

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _x(seed=0, rows=16, width=1000):
    return {"x": portable_normal(seed, 0, (rows, width)) * 3}


def _lines(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _rewrite(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for obj in lines:
            fh.write(L._dumps(obj) + "\n")


# ------------------------------------------------------------------------------------------ the spec

def test_demo_spec_gives_the_demo_program_bits():
    """The spec path builds the same kernels as the hand built demo: equal roots on equal inputs."""
    x = _x()
    a = R.trace(R.demo_program(), x, "cpu")
    b = R.trace(R.build(R.demo_spec()), x, "cpu")
    assert [r["out"] for r in a.records] == [r["out"] for r in b.records]
    assert a.root == b.root


def test_every_operation_builds_and_runs_the_same_twice():
    spec = R.make_spec(
        [("x", ["M", 64], "float32"), ("w", [64], "float32"), ("b", [64], "float32")],
        [("u", "u0", ["exp", ["neg", ["abs", "x"]]]),
         ("v", "u1", ["log", ["add", "u0", ["const", 1.0]]]),
         ("s", "u2", ["sqrt", ["add", ["rsqrt", ["add", "u1", ["const", 0.5]]], ["relu", "x"]]]),
         ("t", "u3", ["tanh", ["sub", ["sigmoid", "u2"], ["div", "x", ["const", 3.0]]]]),
         ("m", "u4", ["maximum", ["minimum", "u3", "x"], ["scale", "u2", 0.25]]),
         ("ln", "u5", ["layer_norm", ["mul", "u4", "x"], "w", "b", 1e-5]),
         ("sm", "u6", ["softmax", "u5", -1]),
         ("mx", "u7", ["max", "u6", 1, True]),
         ("mn", "u8", ["min", ["sub", "u6", "u7"], 1, False]),
         ("me", "u9", ["mean", "u5", -1, False]),
         ("su", "u10", ["sum", ["mul", "u6", "x"], 1, False])],
        ["u8", "u9", "u10"])
    prog = R.build(spec)
    assert len(prog.ops) == 11
    x = {"x": portable_normal(1, 0, (8, 64)), "w": portable_normal(2, 0, (64,)), "b": portable_normal(3, 0, (64,))}
    a, b = R.trace(prog, x, "cpu"), R.trace(prog, x, "cpu")
    assert a.root == b.root
    assert all(torch.isfinite(a.values[o]).all() for o in ("u8", "u9", "u10"))


def test_program_id_is_stable_and_names_the_program():
    a, b = R.demo_spec(), R.demo_spec()
    assert R.program_id(a) == R.program_id(b)
    assert R.program_id(R.demo_spec(999)) != R.program_id(a)
    c = json.loads(json.dumps(a))
    c["ops"][0]["expr"] = ["mul", "x", ["sigmoid", ["scale", "x", (1.0 + 2 ** -23).hex()]]]
    assert R.program_id(c) != R.program_id(a)


@pytest.mark.parametrize("bad, words", [
    (lambda s: s["ops"].append({"name": "mm", "writes": "z", "expr": ["matmul", "s", "s"]}),
     "needs program spec version 2"),
    (lambda s: s["ops"].append({"name": "c", "writes": "z", "expr": ["scale", "s", 0.5]}), "hex float"),
    (lambda s: s["ops"].append({"name": "c", "writes": "z", "expr": ["scale", "s", "0x1.00p-1"]}), "not canonical"),
    (lambda s: s["ops"].insert(0, {"name": "early", "writes": "z", "expr": ["exp", "a"]}), "before anything writes"),
    (lambda s: s["ops"].append({"name": "w", "writes": "a", "expr": ["exp", "s"]}), "already exists"),
    (lambda s: s["ops"].append({"name": "q", "writes": "z", "expr": ["gelu", "s"]}), "unknown operation"),
    (lambda s: s.update(version=3), "newer truestar"),
    (lambda s: s.update(version=0), "unknown program spec version"),
    (lambda s: s.update(extra=1), "unknown field"),
    (lambda s: s["inputs"][0].update(dtype="float64"), "dtype"),
    (lambda s: s.update(outputs=["nope"]), "not written"),
])
def test_bad_specs_are_refused_with_ts2601(bad, words):
    s = json.loads(json.dumps(R.demo_spec()))
    bad(s)
    with pytest.raises(R.SpecError) as e:
        R.build(s)
    assert words in str(e.value) and e.value.code == "TS2601"


def test_an_op_that_does_not_broadcast_is_refused():
    s = R.make_spec([("x", ["M", 8], "float32"), ("y", ["M", 9], "float32")], [("a", "z", ["add", "x", "y"])], ["z"])
    with pytest.raises(R.SpecError, match="does not build"):
        R.build(s)


# ------------------------------------------------------------------------------- spec version 2: matmul

def _mlp_x(dtype=torch.float16, rows=12, width=200, hidden=136, seed=0):
    return {"x": portable_normal(seed, 0, (rows, width)).to(dtype),
            "w1": (portable_normal(seed + 1, 0, (width, hidden)) * 0.1).to(dtype),
            "w2": (portable_normal(seed + 2, 0, (hidden, width)) * 0.1).to(dtype)}


def test_a_program_without_matmul_stays_version_1():
    assert R.demo_spec()["version"] == 1 and R.chain_spec(5)["version"] == 1
    assert R.mlp_spec(8, 16)["version"] == 2


@pytest.mark.parametrize("ops, words", [
    ([("mm", "y", ["matmul", "x", "w"])], "float32 matmul keeps its own sum order"),
    ([("mm", "y", ["matmul", "h", "h2", "tf32"])], "rounds float32 operands"),
    ([("mm", "y", ["matmul", "x", "h"])], "cast them to one"),
    ([("mm", "y", ["matmul", "sq", "sq"])], "two different values"),
    ([("mm", "y", ["matmul", "t3", "h2"])], "takes a [M, K] and b [K, N]"),
    ([("mm", "y", ["matmul", ["exp", "h"], "h2"])], "operands are value names"),
    ([("mm", "y", ["matmul", "h", "h2", "fast"])], "takes [a, b] or [a, b, \"tf32\"]"),
    ([("e", "y", ["exp", ["matmul", "h", "h2"]])], "an op of its own"),
])
def test_bad_matmul_specs_are_refused_with_ts2601(ops, words):
    ins = [("x", ["M", 8], "float32"), ("w", [8, 4], "float32"), ("h", ["M", 8], "float16"),
           ("h2", [8, 4], "float16"), ("t3", [2, "M", 8], "float16"),
           ("sq", [8, 8], "float16")]
    with pytest.raises(R.SpecError) as e:
        R.build(R.make_spec(ins, ops, [ops[-1][1]]))
    assert words in str(e.value) and e.value.code == "TS2601", str(e.value)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matmul_on_the_cpu_is_the_exact_block_twin_and_a_real_product(dtype):
    from truestar.kernel import tcexact

    prog = R.build(R.mlp_spec(200, 136, str(dtype).split(".")[1]))
    assert [op.exact for op in prog.ops] == [{"kind": "matmul", "tf32": False}, None,
                                             {"kind": "matmul", "tf32": False}, None, None]
    x = _mlp_x(dtype)
    tr = R.trace(prog, x, "cpu")
    h = tr.values["h"]
    want = torch.from_numpy(tcexact.emulate_matmul(x["x"].float().numpy(), x["w1"].float().numpy())).to(dtype)
    assert h.dtype == dtype and torch.equal(h.view(torch.int16), want.view(torch.int16))
    ref = x["x"].double() @ x["w1"].double()
    tol = 2 ** -7 if dtype == torch.bfloat16 else 2 ** -10
    assert ((h.double() - ref).abs() <= tol * (ref.abs() + 1) * 2).all()
    assert R.trace(prog, x, "cpu").root == tr.root


def test_tf32_matmul_rounds_the_operands_first():
    prog = R.build(R.mlp_spec(64, 32, "float32", tf32=True))
    assert prog.ops[0].exact == {"kind": "matmul", "tf32": True}
    x = _mlp_x(torch.float32, width=64, hidden=32)
    h = R.trace(prog, x, "cpu").values["h"]
    ref = x["x"].double() @ x["w1"].double()
    assert h.dtype == torch.float32 and ((h.double() - ref).abs() <= 2 ** -9 * (ref.abs() + 1)).all()


@pytest.mark.parametrize("dtype, bits", [(torch.float16, 0x7E00), (torch.bfloat16, 0x7FC0)])
def test_exact_product_nans_are_canonical(dtype, bits):
    """The GPU block kernel writes NaN as 0x7FFF and the NumPy twin as 0x7E00 or 0xFFFF (measured on
    an L4); the referee sets every NaN of a product to the format's canonical quiet NaN."""
    prog = R.build(R.mlp_spec(200, 136, str(dtype).split(".")[1]))
    x = _mlp_x(dtype)
    x["x"][0, 3], x["x"][1, 5], x["w1"][7, 2] = float("inf"), float("nan"), 0.0
    h = R.trace(prog, x, "cpu").values["h"]
    nan = torch.isnan(h)
    assert nan.any() and set(h[nan].view(torch.int16).tolist()) == {bits}
    y = torch.tensor([float("nan"), 1.0, -float("nan")]).to(dtype)
    assert C.canonical_nan(y).view(torch.int16).tolist()[::2] == [bits, bits]


@pytest.mark.parametrize("at", [0, 1, 2, 4])
def test_one_ulp_around_a_matmul_is_named_at_its_op(tmp_path, at):
    p = str(tmp_path / "mm.jsonl")
    log = R.RequestLog(p)
    log.record(R.demo_spec(), _x(0), "cpu", "v1")                  # a version 1 and a version 2 program in one log
    log.record(R.mlp_spec(200, 136), _mlp_x(), "cpu", "honest")
    log.record(R.mlp_spec(200, 136), _mlp_x(seed=5), "cpu", "cheat", tamper=L.one_ulp(at))
    res = R.verify_log(p)
    assert [r.status for r in res[:2]] == ["agree", "agree"], [r.text() for r in res]
    assert (res[2].status, res[2].op_index, res[2].culprit) == ("diverges", at, "log"), res[2].text()


# ------------------------------------------------------------------------------------ IR program requests

def _ir_mlp(dtype=torch.float16, width=48, hidden=80, bias=True):
    from truestar import ir
    from truestar.referee.irspec import from_ir  # noqa: F401  (the module under test)

    b = ir.Builder("mlp")
    b.symbol("B")
    x = b.input("x.in", dtype, ("B", width))
    w1 = b.param("fc1.weight", (portable_normal(11, 0, (hidden, width)) * 0.1).to(dtype))
    b1 = b.param("fc1.bias", (portable_normal(12, 0, (hidden,)) * 0.1).to(dtype)) if bias else None
    w2 = b.param("w2", (portable_normal(13, 0, (hidden, width)) * 0.1).to(dtype))
    two = b.op("full", shape=[], value=2.0, dtype=dtype)
    h = b.op("linear", x, w1, b1)
    a = b.op("mul", b.op("sigmoid", h), h)
    a2 = b.op("mul", a, two)
    y = b.op("matmul", a2, w2)
    ln = b.op("layer_norm", y, None, None, normalized_shape=[width], eps=1e-5)
    s = b.op("sum", b.op("softmax", ln, dim=-1), dims=[1], keepdim=False)
    return b.build([s, b.op("amax", y, dims=[-1], keepdim=True)])


def test_ir_program_becomes_a_spec_node_by_node():
    from truestar.referee.irspec import from_ir, ir_inputs

    prog = _ir_mlp()
    spec, params, names = from_ir(prog)
    assert spec["version"] == 2 and names == {"x.in": "x_in"}
    ops = [o["expr"][0] for o in spec["ops"]]
    assert ops == ["matmul", "add", "sigmoid", "mul", "mul", "matmul", "layer_norm", "softmax", "sum", "max"], ops
    assert spec["ops"][4]["expr"][2] == ["const", (2.0).hex()]
    assert torch.equal(params["fc1_weight_t"], prog.param_data["fc1.weight"].t())
    x = {"x.in": portable_normal(1, 0, (6, 48)).to(torch.float16)}
    spec2, req = ir_inputs(prog, x)
    assert spec2 == spec and set(req) == {"x_in", "fc1_weight_t", "fc1_bias", "w2"}
    out = R.trace(R.build(spec), req, "cpu").values
    from truestar.ir.reference import run
    want = run(prog, x["x.in"])
    got = out[spec["outputs"][0]].double()
    want = [w.double() for w in want]
    assert got.shape == want[0].shape and ((got - want[0]).abs() <= 2e-2 * (want[0].abs() + 1)).all()


def test_ir_request_logs_and_names_the_node(tmp_path):
    from truestar.referee.irspec import ir_inputs

    prog = _ir_mlp(bias=False)
    p = str(tmp_path / "ir.jsonl")
    log = R.RequestLog(p)
    spec, req = ir_inputs(prog, {"x.in": portable_normal(2, 0, (5, 48)).to(torch.float16)})
    log.record(spec, req, "cpu", "honest")
    log.record(spec, req, "cpu", "cheat", tamper=L.one_ulp(3))
    res = R.verify_log(p)
    assert res[0].status == "agree" and (res[1].status, res[1].op_index) == ("diverges", 3), res[1].text()
    assert res[1].op == spec["ops"][3]["name"] and res[1].op.startswith("n")


@pytest.mark.parametrize("build, words", [
    (lambda b, x: b.op("cos", x), "has no referee form"),
    (lambda b, x: b.op("sum", x, dims=[0, 1], keepdim=False), "one dim only"),
    (lambda b, x: b.op("matmul", x, b.param("w", torch.ones(4, 3))), "float32 matmul"),
    (lambda b, x: b.op("softmax", x, dim=1, half_to_float=False), "no referee form"),
])
def test_ir_nodes_without_a_referee_form_are_refused(build, words):
    from truestar import ir
    from truestar.referee.irspec import from_ir

    b = ir.Builder("bad")
    x = b.input("x", torch.float32, (2, 4))
    with pytest.raises(R.SpecError) as e:
        from_ir(b.build([build(b, x)]))
    assert words in str(e.value) and e.value.code == "TS2601", str(e.value)


def test_ir_float32_product_with_tf32():
    from truestar import ir
    from truestar.referee.irspec import from_ir

    b = ir.Builder("f32")
    x = b.input("x", torch.float32, (2, 4))
    spec, params, _ = from_ir(b.build([b.op("linear", x, b.param("w", torch.ones(3, 4)), None)]), tf32=True)
    assert spec["ops"][0]["expr"] == ["matmul", "x", "w_t", "tf32"] and params["w_t"].shape == (4, 3)


def test_cli_records_a_tstar_artifact(tmp_path):
    import numpy as np
    from truestar.ir import serialize

    prog = _ir_mlp()
    art = str(tmp_path / "m.tstar")
    serialize.save(prog, art)
    np.savez(str(tmp_path / "in.npz"), **{"x.in": portable_normal(3, 0, (4, 48)).to(torch.float16).numpy()})
    r = _cli("record", "m.tstar", "in.npz", "--log", "ir.jsonl", cwd=str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    r = _cli("verify", "ir.jsonl", cwd=str(tmp_path))
    assert r.returncode == 0 and "1 agree" in r.stdout, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------- the log

def test_honest_log_agrees_on_the_cpu(tmp_path):
    p = str(tmp_path / "req.jsonl")
    ids = R.write_demo_log(p, 3)
    res = R.verify_log(p)
    assert [r.request for r in res] == ids
    assert all(r.status == "agree" for r in res), [r.text() for r in res]
    lines = _lines(p)
    assert lines[0] == {"kind": "log", "format": "truestar.referee.log", "version": 1}
    assert [ln["kind"] for ln in lines] == ["log", "program", "request", "request", "request"]
    assert all(ln == json.loads(L._dumps(ln)) for ln in lines)


@pytest.mark.parametrize("at", [0, 1, 2, 3])
def test_one_ulp_in_the_log_is_named_at_its_op(tmp_path, at):
    """Fail before: no verify existed; a one ulp change is inside any allclose. Pass after: the first
    divergent op is named, the log is the culprit, in at most 2 bisection rounds."""
    p = str(tmp_path / "req.jsonl")
    log = R.RequestLog(p)
    x = _x()
    good = log.record(R.demo_spec(), x, "cpu", "good")
    bad = log.record(R.demo_spec(), x, "cpu", "bad", tamper=L.one_ulp(at))
    out = R.demo_spec()["outputs"][0]
    if at < 3:  # the change reaches the output only through later ops; one ulp stays inside allclose
        assert torch.allclose(good["values"][out], bad["values"][out], rtol=1e-4, atol=1e-5)
    r_good, r_bad = R.verify_log(p)
    assert r_good.status == "agree"
    assert (r_bad.status, r_bad.op_index, r_bad.culprit) == ("diverges", at, "log"), r_bad.text()
    assert r_bad.op == R.demo_spec()["ops"][at]["name"]
    assert r_bad.rounds <= 2 and r_bad.referee_seconds > 0


def test_self_consistent_forgery_is_caught_by_the_replay(tmp_path):
    """A worker rewrites a record's output hash and rebuilds every leaf, the root and the line hash, so
    the line passes every check of its own: the replay still names the forged op."""
    p = str(tmp_path / "req.jsonl")
    R.write_demo_log(p, 1)
    lines = _lines(p)
    req = lines[-1]
    req["records"][2]["out"] = "ab" * 32
    prog, x = R.build(R.demo_spec()), {"x": L.decode_tensor(req["inputs"]["x"], str(tmp_path))}
    req["root"] = R.merkle_root(V.logged_trace(req, prog, x).leaves)
    req["line_sha256"] = L.line_sha256(req)
    _rewrite(p, lines)
    (r,) = R.verify_log(p)
    assert (r.status, r.op_index, r.culprit) == ("diverges", 2, "log"), r.text()


def test_damaged_lines_are_inconsistent_not_divergent(tmp_path):
    p = str(tmp_path / "req.jsonl")
    R.write_demo_log(p, 4)
    lines = _lines(p)
    lines[2]["records"][1]["out"] = "cd" * 32                                   # edited, line hash kept
    lines[3]["records"][1]["out"] = "cd" * 32                                   # edited, line hash redone
    lines[3]["line_sha256"] = L.line_sha256(lines[3])
    raw = bytearray(base64.b64decode(lines[4]["inputs"]["x"]["data"]))         # input bytes changed
    raw[0] ^= 1
    lines[4]["inputs"]["x"]["data"] = base64.b64encode(bytes(raw)).decode()
    lines[4]["line_sha256"] = L.line_sha256(lines[4])
    lines[5]["outputs"] = {"s": "ef" * 32}                                      # outputs not the records'
    lines[5]["line_sha256"] = L.line_sha256(lines[5])
    _rewrite(p, lines)
    res = R.verify_log(p)
    assert [r.status for r in res] == ["log_inconsistent"] * 4
    assert "line_sha256" in res[0].detail
    assert "rebuild" in res[1].detail
    assert "bytes do not match" in res[2].detail
    assert "outputs" in res[3].detail


def test_large_inputs_go_to_the_data_folder_and_still_verify(tmp_path):
    p = str(tmp_path / "req.jsonl")
    log = R.RequestLog(p, inline_limit=0)
    log.record(R.demo_spec(), _x(), "cpu", "big")
    req = _lines(p)[-1]
    ent = req["inputs"]["x"]
    assert "file" in ent and "data" not in ent and ent["file"].startswith("req.jsonl.data/")
    assert os.path.isfile(os.path.join(str(tmp_path), ent["file"]))
    (r,) = R.verify_log(p)
    assert r.status == "agree"
    ent["file"] = "../" + ent["file"]
    req["line_sha256"] = L.line_sha256(req)
    lines = _lines(p)
    lines[-1] = req
    _rewrite(p, lines)
    (r,) = R.verify_log(p)
    assert r.status == "log_inconsistent" and "inside the log" in r.detail


def test_reopening_a_log_appends_without_a_second_header_or_program(tmp_path):
    p = str(tmp_path / "req.jsonl")
    R.write_demo_log(p, 1)
    R.write_demo_log(p, 1)          # second writer: next id, same program line
    kinds = [ln["kind"] for ln in _lines(p)]
    assert kinds == ["log", "program", "request", "request"]
    assert [r.request for r in R.verify_log(p)] == ["r000000", "r000001"]
    with pytest.raises(R.LogError, match="already in the log"):
        R.RequestLog(p).record(R.demo_spec(), _x(), "cpu", "r000000")


@pytest.mark.parametrize("edit, words", [
    (lambda ls: ls[0].update(version=2), "newer truestar"),
    (lambda ls: ls[0].update(version=0), "unknown log version"),
    (lambda ls: ls.pop(0), "first line must be the log header"),
    (lambda ls: ls.append({"kind": "note"}), "unknown line kind"),
    (lambda ls: ls[1].update(id="00" * 32), "is not the hash of its spec"),
    (lambda ls: ls.pop(1), "which no earlier line defines"),
    (lambda ls: ls.append(dict(ls[2])), "used twice"),
    (lambda ls: ls[2].update(extra=1), "request fields"),
])
def test_bad_logs_are_refused_with_ts2600(tmp_path, edit, words):
    p = str(tmp_path / "req.jsonl")
    R.write_demo_log(p, 1)
    lines = _lines(p)
    edit(lines)
    _rewrite(p, lines)
    with pytest.raises(R.LogError) as e:
        R.verify_log(p)
    assert words in str(e.value) and e.value.code == "TS2600"


def test_empty_or_missing_log_is_refused(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    with pytest.raises(R.LogError, match="empty"):
        R.read_log(str(p))
    with pytest.raises(R.LogError, match="cannot read"):
        R.read_log(str(tmp_path / "missing.jsonl"))


def test_a_faulty_verifying_device_is_blamed_not_the_log(tmp_path, monkeypatch):
    """The replay is off at op 1 (a faulty verifier) while the log is honest: the CPU rerun of op 1
    agrees with the log, so the culprit is the replay."""
    p = str(tmp_path / "req.jsonl")
    R.write_demo_log(p, 1)
    real = V.trace
    monkeypatch.setattr(V, "trace", lambda prog, x, device: real(prog, x, device, tamper=L.one_ulp(1)))
    V._BUILT.clear()
    (r,) = R.verify_log(p)
    assert (r.status, r.op_index, r.culprit) == ("diverges", 1, "replay"), r.text()


def test_a_version_change_is_noted(tmp_path):
    p = str(tmp_path / "req.jsonl")
    R.write_demo_log(p, 1)
    lines = _lines(p)
    lines[-1]["env"]["truestar"] = "0.0.1"
    lines[-1]["line_sha256"] = L.line_sha256(lines[-1])
    _rewrite(p, lines)
    (r,) = R.verify_log(p)
    assert r.status == "agree" and any("0.0.1" in n for n in r.notes)


def test_only_named_requests_are_verified(tmp_path):
    p = str(tmp_path / "req.jsonl")
    R.write_demo_log(p, 3)
    assert [r.request for r in R.verify_log(p, requests=["r000002"])] == ["r000002"]
    with pytest.raises(R.LogError, match="no request named"):
        R.verify_log(p, requests=["zzz"])


# ------------------------------------------------------------------------------------------- the CLI

def _cli(*args, cwd, gpu=False):
    e = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    if not gpu:
        e["CUDA_VISIBLE_DEVICES"] = "-1"
    return subprocess.run([sys.executable, "-m", "truestar", "referee"] + list(args), capture_output=True,
                          text=True, cwd=cwd, env=e, timeout=900)


def test_cli_demo_verify_and_exit_codes(tmp_path):
    d = str(tmp_path)
    r = _cli("demo", "good.jsonl", cwd=d)
    assert r.returncode == 0, r.stderr
    r = _cli("verify", "good.jsonl", cwd=d)
    assert r.returncode == 0 and "2 agree" in r.stdout, r.stdout + r.stderr
    r = _cli("demo", "bad.jsonl", "--requests", "3", "--tamper", "1", cwd=d)
    assert r.returncode == 0, r.stderr
    r = _cli("verify", "bad.jsonl", "--format", "agent", cwd=d)
    assert r.returncode == 1, r.stdout + r.stderr
    doc = json.loads(r.stdout)
    assert doc["command"] == "referee verify" and doc["status"] == "divergent" and doc["exit_code"] == 1
    assert doc["counts"] == {"agree": 2, "diverges": 1, "log_inconsistent": 0, "refused": 0}
    bad = [q for q in doc["requests"] if q["status"] == "diverges"]
    assert bad[0]["request"] == "r000001" and bad[0]["op_index"] == 2 and bad[0]["culprit"] == "log"
    r = _cli("verify", "missing.jsonl", "--format", "agent", cwd=d)
    assert r.returncode == 2 and json.loads(r.stdout)["error"]["code"] == "TS2600", r.stdout


def test_cli_record_from_a_spec_and_npz(tmp_path):
    import numpy as np

    d = str(tmp_path)
    with open(os.path.join(d, "spec.json"), "w", encoding="utf-8") as fh:
        json.dump(R.chain_spec(6, 32), fh)
    np.savez(os.path.join(d, "x.npz"), x=portable_normal(5, 0, (4, 32)).numpy())
    r = _cli("record", "spec.json", "x.npz", "--log", "l.jsonl", "--id", "one", cwd=d)
    assert r.returncode == 0 and "recorded one" in r.stdout, r.stdout + r.stderr
    r = _cli("verify", "l.jsonl", "--request", "one", cwd=d)
    assert r.returncode == 0, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------- cost

def test_cost_cell_is_measured():
    from truestar.referee.cost import measure_cell, render

    row = measure_cell(4, 16, 64, repeats=1, memory=False)
    assert row["rounds"] <= 2 and row["hashes"] > 2 and row["verify_agree_s"] > 0
    assert row["line_bytes"] > row["input_bytes"]          # base64 plus the records
    text = render({"machine": {"cpu": "c", "logical_cores": 1, "torch": "t", "torch_threads": 1, "truestar": "v",
                               "python": "p", "load_1min": None}, "rows": [row]})
    assert "| 4 | 16 | 64 |" in text


def test_referee_cost_table_measure(request):
    """The full cost table of docs/REFEREE.md. Runs only when selected by name
    (``-k referee_cost_table``); prints the table (use ``-s``)."""
    if "referee_cost_table" not in (request.config.getoption("keyword") or ""):
        pytest.skip("measures the full cost table; select it with -k referee_cost_table")
    from truestar.referee.cost import cost_table, render

    t = cost_table()
    print("\nREFEREE_COST_JSON " + json.dumps(t))
    print(render(t))


# ------------------------------------------------------------------------------------------- GPU

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_log_verifies_on_the_cpu_and_back(tmp_path):
    """A request logged on the GPU agrees when replayed on the CPU, a CPU log agrees on the GPU, and a
    one ulp GPU cheat is named by a CPU verify."""
    p = str(tmp_path / "gpu.jsonl")
    log = R.RequestLog(p)
    for spec, x in ((R.demo_spec(), _x(0, 64)), (R.chain_spec(10, 1000), _x(1, 64))):
        log.record(spec, x, "cuda:0")
    log.record(R.demo_spec(), _x(2, 64), "cuda:0", "cheat", tamper=L.one_ulp(1))
    res = R.verify_log(p, "cpu")
    assert [r.status for r in res[:2]] == ["agree", "agree"], [r.text() for r in res]
    assert (res[2].status, res[2].op_index, res[2].culprit) == ("diverges", 1, "log")
    q = str(tmp_path / "cpu.jsonl")
    R.write_demo_log(q, 2)
    assert all(r.status == "agree" for r in R.verify_log(q, "cuda:0"))
    print("REFEREE_LOG_GPU", torch.cuda.get_device_name(0), res[2].text())


def _every_op_spec(dtype="float32"):
    """Every spec operation in one program (the CPU test above uses the same ops in float32)."""
    return R.make_spec(
        [("x", ["M", 64], dtype), ("w", [64], dtype), ("b", [64], dtype)],
        [("u", "u0", ["exp", ["neg", ["abs", "x"]]]),
         ("v", "u1", ["log", ["add", "u0", ["const", 1.0]]]),
         ("s", "u2", ["sqrt", ["add", ["rsqrt", ["add", "u1", ["const", 0.5]]], ["relu", "x"]]]),
         ("t", "u3", ["tanh", ["sub", ["sigmoid", "u2"], ["div", "x", ["const", 3.0]]]]),
         ("m", "u4", ["maximum", ["minimum", "u3", "x"], ["scale", "u2", 0.25]]),
         ("ln", "u5", ["layer_norm", ["mul", "u4", "x"], "w", "b", 1e-5]),
         ("sm", "u6", ["softmax", "u5", -1]),
         ("mx", "u7", ["max", "u6", 1, True]),
         ("mn", "u8", ["min", ["sub", "u6", "u7"], 1, False]),
         ("me", "u9", ["mean", "u5", -1, False]),
         ("su", "u10", ["sum", ["mul", "u6", "x"], 1, False])],
        ["u8", "u9", "u10"])


def _every_op_x(dtype=torch.float32, rows=8):
    return {"x": portable_normal(1, 0, (rows, 64)).to(dtype), "w": portable_normal(2, 0, (64,)).to(dtype),
            "b": portable_normal(3, 0, (64,)).to(dtype)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_gpu_every_operation_verifies_on_the_cpu(tmp_path, dtype):
    """Every spec operation, in every spec dtype, logged on the GPU, agrees bit for bit when the CPU
    replays it; a one ulp cheat at each op is named at that op."""
    p = str(tmp_path / f"ops_{dtype}.jsonl")
    log, spec, x = R.RequestLog(p), _every_op_spec(dtype), _every_op_x(getattr(torch, dtype))
    log.record(spec, x, "cuda:0", "honest")
    for k in range(11):
        log.record(spec, x, "cuda:0", f"cheat{k}", tamper=L.one_ulp(k, element=3))
    res = R.verify_log(p, "cpu")
    assert res[0].status == "agree", res[0].text()
    for k, r in enumerate(res[1:]):
        assert (r.status, r.op_index, r.culprit) == ("diverges", k, "log"), r.text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cli_demo_on_the_gpu_verifies_on_the_cpu(tmp_path):
    d = str(tmp_path)
    r = _cli("demo", "gpu.jsonl", "--device", "cuda", "--requests", "3", "--tamper", "2", cwd=d, gpu=True)
    assert r.returncode == 0 and "on cuda" in r.stdout, r.stdout + r.stderr
    r = _cli("verify", "gpu.jsonl", "--format", "agent", cwd=d)
    doc = json.loads(r.stdout)
    assert r.returncode == 1 and doc["counts"]["agree"] == 2 and doc["counts"]["diverges"] == 1, r.stdout
    r = _cli("verify", "gpu.jsonl", "--device", "cuda", "--request", "r000000", cwd=d, gpu=True)
    assert r.returncode == 0 and "1 agree" in r.stdout, r.stdout + r.stderr


def _sm80():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


@pytest.mark.skipif(not _sm80(), reason="needs an sm_80 or newer GPU")
@pytest.mark.parametrize("dtype, tf32", [("float16", False), ("bfloat16", False), ("float32", True)])
@pytest.mark.parametrize("dims", [(200, 136), (64, 1024), (1000, 72)])
def test_gpu_matmul_log_verifies_on_the_cpu_twin(tmp_path, dtype, tf32, dims):
    """Spec version 2: a product logged on the GPU (exact tensor core blocks) agrees bit for bit with
    the CPU twin's replay, for K that is and is not a multiple of the K block, inf, NaN and zero
    inputs included (a product alone: the NaN bits of the next op are test_gpu_nan_bits_of_silu),
    and a one ulp cheat at either product is named there."""
    width, hidden = dims
    p = str(tmp_path / "mm.jsonl")
    log, spec = R.RequestLog(p), R.mlp_spec(width, hidden, dtype, tf32)
    td = getattr(torch, dtype)
    log.record(spec, _mlp_x(td, 33, width, hidden), "cuda:0", "honest")
    x = _mlp_x(td, 33, width, hidden, seed=9)
    x["x"][0, 3], x["x"][1, 5], x["w1"][7, 2] = float("inf"), float("nan"), 0.0   # non finite inputs too
    up = R.make_spec([("x", ["M", width], dtype), ("w1", [width, hidden], dtype)],
                     [("up", "h", ["matmul", "x", "w1"] + (["tf32"] if tf32 else []))], ["h"])
    log.record(up, {"x": x["x"], "w1": x["w1"]}, "cuda:0", "nonfinite")
    log.record(spec, _mlp_x(td, 33, width, hidden, seed=3), "cuda:0", "cheat0", tamper=L.one_ulp(0))
    log.record(spec, _mlp_x(td, 33, width, hidden, seed=4), "cuda:0", "cheat2", tamper=L.one_ulp(2))
    res = R.verify_log(p, "cpu")
    assert [r.status for r in res[:2]] == ["agree", "agree"], [r.text() for r in res]
    assert [(r.status, r.op_index, r.culprit) for r in res[2:]] == [("diverges", 0, "log"), ("diverges", 2, "log")]
    assert all(r.status == "agree" for r in R.verify_log(p, "cuda:0", ["honest", "nonfinite"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_gpu_nan_bits_of_silu(dtype):
    """docs/ROUND_ONCE.md: every NaN an elementwise kernel writes is the canonical quiet NaN, on every
    device. silu of inf, -inf, NaN and finite values: the same bits on the GPU and on the CPU.
    (Measured 2026-12-09 on an L4 and an A10G: float32 GPU writes 0x7FFFFFFF and bfloat16 CPU 0xFFFF;
    reported to the compiler owners, docs/REFEREE.md.)"""
    td = getattr(torch, dtype)
    prog = R.build(R.make_spec([("h", ["M", 8], dtype)], [("silu", "a", ["mul", "h", ["sigmoid", "h"]])], ["a"]))
    h = torch.tensor([[float("inf"), -float("inf"), float("nan"), 0.0, 1.0, -1.0, 1e30, -1e30]]).to(td)
    it = torch.int32 if dtype == "float32" else torch.int16
    c = R.trace(prog, {"h": h}, "cpu").values["a"].view(it)
    g = R.trace(prog, {"h": h}, "cuda:0").values["a"].cpu().view(it)
    assert torch.equal(c, g), (c.tolist(), g.tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("verify_device", ["cuda:0", "cpu"])
def test_cost_cell_is_measured_on_the_gpu(verify_device):
    from truestar.referee.cost import measure_cell, render

    row = measure_cell(4, 16, 64, repeats=1, memory=True, device="cuda:0", verify_device=verify_device)
    assert (row["device"], row["verify_device"]) == ("cuda:0", verify_device)
    assert row["rounds"] <= 2 and row["verify_agree_s"] > 0 and row["record_s"] > 0
    if verify_device == "cpu":
        assert row["peak_gpu_mb"] is None
    elif row["peak_rss_mb"] is not None:
        assert row["peak_gpu_mb"] is not None and row["peak_gpu_mb"] > 0
    text = render({"machine": {"cpu": "c", "logical_cores": 1, "torch": "t", "torch_threads": 1, "truestar": "v",
                               "python": "p", "load_1min": None, "gpu": torch.cuda.get_device_name(0)},
                   "rows": [row]})
    assert f"| cuda:0 | {verify_device} | float32 | 4 | 16 | 64 |" in text and "GPU" in text


def test_leaf_chain_matches_core():
    """The verifier rebuilds leaves with core's own hash, so a trace's leaves are the log's leaves."""
    x = _x()
    prog = R.build(R.demo_spec())
    tr = R.trace(prog, x, "cpu")
    req = {"records": tr.records, "root": tr.root, "env": {"device": "cpu"}}
    assert V.logged_trace(req, prog, x).leaves == tr.leaves
    assert C.merkle_root(tr.leaves) == tr.root
    assert S.canonical_json({"b": 1, "a": [1, "x"]}) == b'{"a":[1,"x"],"b":1}'
