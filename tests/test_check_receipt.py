"""Check receipts (owner decision 2026-12-10, truestar.compile_cache): the float64 check runs on the
first ever call per exact key (program digest, kernel binary digests, GPU model, driver, stack); a
later process reuses the sealed receipt (TS1356) and its result says so with the key and date. Any
key change checks again; TRUESTAR_RECHECK=1 checks again; a receipt that was edited, truncated or
cannot be read is refused and the call checked again (fails closed). Cold behaviour is unchanged."""

import json
import os
import subprocess
import sys
import warnings

import pytest
import torch
import torch.nn as nn

from truestar import _binsink
from truestar import compile_cache as CC
from truestar import ir
from truestar import kernel as K
from truestar.compiler import compile_program

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(16, 32), nn.Linear(32, 8)

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


def _program(seed=0):
    torch.manual_seed(seed)
    m = _Net().eval()
    x = torch.randn(4, 16)
    return ir.import_module(m, (x,), name="rcnet"), x


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRUESTAR_RECEIPT_KEY_FILE", str(tmp_path / "keys" / "receipt.key"))
    for k in ("TRUESTAR_COMPILE_CACHE", "TRUESTAR_VERIFY", "TRUESTAR_RECHECK"):
        monkeypatch.delenv(k, raising=False)
    CC._seal_keys.clear()
    K.clear_memory_cache()
    CC.stats.reset()
    yield tmp_path / "cache"
    K.clear_memory_cache()
    CC._seal_keys.clear()


def _new_process_like(prog, x, device="cpu"):
    """A compile and first call with nothing loaded in this process (the disk cache stays)."""
    K.clear_memory_cache()
    cp = compile_program(prog, device, "float32")
    out = cp([x.to(device)])[0]
    return cp, out


def _bits(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _checked(cp):
    return cp.end_to_end_verify_seconds > 0 and cp.verify_seconds + cp.kernel_verify_seconds > 0


def _record_path(cache):
    files = list((cache / "programs").glob("*.json"))
    assert len(files) == 1, files
    return files[0]


def _edit_body(cache, fn, reseal=False):
    """Edit the stored record's body with ``fn``; its sha256 digest is made to match again (as an
    editor who knows the format would), its seal only when ``reseal``."""
    p = _record_path(cache)
    rec = json.loads(p.read_text(encoding="utf-8"))
    fn(rec["body"])
    rec["digest"] = CC._digest(rec["body"])
    if reseal:
        rec["seal"] = CC.seal(rec["body"])
    p.write_text(json.dumps(rec), encoding="utf-8")


def test_cold_first_call_is_checked_and_writes_a_sealed_receipt(cache):
    prog, x = _program()
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp)
    rec = json.loads(_record_path(cache).read_text(encoding="utf-8"))
    r = rec["body"]["receipt"]
    assert r["version"] == CC.RECEIPT_VERSION and r["program"] == CC.program_hash(prog)
    assert r["stack"]["sources"] == CC.source_digest() and r["date"]
    assert rec["seal"] == CC.seal(rec["body"])
    assert CC.receipt_key_path().stat().st_size == CC.RECEIPT_KEY_BYTES


def test_a_new_process_reuses_the_receipt_and_records_the_reuse(cache):
    prog, x = _program()
    cp1, out1 = _new_process_like(prog, x)
    cp2, out2 = _new_process_like(prog, x)
    assert cp2.compile_cache["verify"] == "reused" and cp2.compile_cache["code"] == "TS1356"
    rc = cp2.compile_cache["receipt"]
    assert rc["key"] == cp1.compile_cache["key"] and rc["date"]
    assert cp2.verified and not _checked(cp2)                 # no float64 check ran in this process
    assert _bits(out1) == _bits(out2)
    assert CC.stats.reused == 1 and CC.stats.rechecks == 0 and CC.stats.hits == 0
    # the reused result reports the check's noise verdict (JSON: a row may hold NaN; test_noise_verdict
    # covers a training step, whose verdict has rows)
    assert json.dumps(cp2.noise_bounds) == json.dumps(cp1.noise_bounds)
    out3 = cp2([x])[0]                                       # later calls as before
    assert _bits(out3) == _bits(out1) and not _checked(cp2)


def test_recheck_switch_checks_again(cache, monkeypatch):
    prog, x = _program()
    _new_process_like(prog, x)
    monkeypatch.setenv("TRUESTAR_RECHECK", "1")
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "rechecked" and cp.compile_cache["code"] == "TS1355" and _checked(cp)
    monkeypatch.delenv("TRUESTAR_RECHECK")
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "reused"


def _with_env(monkeypatch, **extra):
    real = CC.environment

    def env(device):
        e = real(device)
        e.update(extra)
        return e
    monkeypatch.setattr(CC, "environment", env)


@pytest.mark.parametrize("what", ["gpu", "driver"])
def test_another_gpu_model_or_driver_checks_again(cache, monkeypatch, what):
    prog, x = _program()
    _with_env(monkeypatch, gpu=["Model A", [8, 9], 142], driver=13020)
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored"
    other = {"gpu": ["Model B", [8, 9], 142]} if what == "gpu" else {"driver": 13030}
    _with_env(monkeypatch, **other)
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp)      # another key: a first ever call


def test_another_stack_checks_again(cache, monkeypatch):
    prog, x = _program()
    _new_process_like(prog, x)
    monkeypatch.setattr(CC, "_src_digest", "1" * 64)
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp)


def test_another_program_checks_again(cache):
    prog, x = _program(seed=0)
    _new_process_like(prog, x)
    other, _ = _program(seed=1)                  # other weights: another program digest
    cp, _ = _new_process_like(other, x)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp)


def test_another_kernel_binary_checks_again(cache):
    """The receipt names binaries the replay does not launch (a kernel rebuilt under the same key):
    refused at the replay, checked in full (TS1354) and the record rewritten with this run's."""
    prog, x = _program()
    _new_process_like(prog, x)
    _edit_body(cache, lambda b: b["receipt"].update(binaries=["triton:" + "0" * 64]), reseal=True)
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["code"] == "TS1354" and _checked(cp)
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "reused"            # the rewritten receipt names this run's


@pytest.mark.parametrize("edit", ["max_error", "binaries", "date", "seal"])
def test_a_tampered_receipt_is_refused_and_checked_again(cache, edit):
    prog, x = _program()
    _new_process_like(prog, x)
    if edit == "seal":
        p = _record_path(cache)
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec["seal"] = "0" * 64
        p.write_text(json.dumps(rec), encoding="utf-8")
    elif edit == "max_error":
        _edit_body(cache, lambda b: b.update(max_error=0.0))
    elif edit == "binaries":
        _edit_body(cache, lambda b: b["receipt"].update(binaries=b["receipt"]["binaries"] + ["triton:" + "1" * 64]))
    else:
        _edit_body(cache, lambda b: b["receipt"].update(date="2020-01-01T00:00:00+00:00"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cp, _ = _new_process_like(prog, x)
    assert any("TS1357" in str(m.message) for m in w)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp) and CC.stats.receipt_refused == 1
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "reused"            # the new receipt is sealed again


def test_a_truncated_receipt_is_checked_again(cache):
    prog, x = _program()
    _new_process_like(prog, x)
    p = _record_path(cache)
    p.write_bytes(p.read_bytes()[:200])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cp, _ = _new_process_like(prog, x)
    assert any("TS1351" in str(m.message) for m in w)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp)


def test_an_unreadable_receipt_is_checked_again(cache, monkeypatch):
    prog, x = _program()
    _new_process_like(prog, x)
    real = CC.load_sealed

    def unreadable(key):
        raise_path = CC.programs_dir() / f"{key}.json"
        assert raise_path.exists()
        return None                    # load_sealed's answer for a file it cannot read (OSError)
    monkeypatch.setattr(CC, "load_sealed", unreadable)
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp)
    monkeypatch.setattr(CC, "load_sealed", real)


@pytest.mark.parametrize("bad", ["missing_dir", "short"])
def test_no_usable_receipt_key_never_reuses(cache, tmp_path, monkeypatch, bad):
    """No key (a path that cannot be made, or a key file of another size): nothing is sealed and
    every new process checks again, without an error."""
    if bad == "missing_dir":
        blocker = tmp_path / "blocker"
        blocker.write_text("a file, not a directory")
        monkeypatch.setenv("TRUESTAR_RECEIPT_KEY_FILE", str(blocker / "receipt.key"))
    else:
        short = tmp_path / "short.key"
        short.write_bytes(b"\0" * 7)
        monkeypatch.setenv("TRUESTAR_RECEIPT_KEY_FILE", str(short))
    CC._seal_keys.clear()
    prog, x = _program()
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored"
    rec = json.loads(_record_path(cache).read_text(encoding="utf-8"))
    assert "seal" not in rec
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored" and _checked(cp)


def test_another_machines_key_does_not_seal(cache, tmp_path, monkeypatch):
    prog, x = _program()
    _new_process_like(prog, x)
    other = tmp_path / "other.key"
    other.write_bytes(os.urandom(CC.RECEIPT_KEY_BYTES))
    monkeypatch.setenv("TRUESTAR_RECEIPT_KEY_FILE", str(other))
    CC._seal_keys.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cp, _ = _new_process_like(prog, x)
    assert any("TS1357" in str(m.message) for m in w) and _checked(cp)


def test_refusal_reasons(cache):
    env = {"gpu": ["G", [8, 9], 142], "driver": 13020, "truestar": "x", "sources": "s", "torch": "t"}
    body = {"receipt": CC.make_receipt(env, "p", ["triton:ab"])}
    assert CC.receipt_refusal(body, True, env, "p") is None
    assert "seal" in CC.receipt_refusal(body, False, env, "p")
    assert "program" in CC.receipt_refusal(body, True, env, "q")
    assert "GPU" in CC.receipt_refusal(body, True, dict(env, gpu=["H", [9, 0], 132]), "p")
    assert "driver" in CC.receipt_refusal(body, True, dict(env, driver=1), "p")
    assert "stack" in CC.receipt_refusal(body, True, dict(env, torch="u"), "p")
    unknown = {"receipt": CC.make_receipt(env, "p", ["unknown:kern"])}
    assert "no digest" in CC.receipt_refusal(unknown, True, env, "p")
    assert "receipt" in CC.receipt_refusal({}, True, env, "p")


def _train_step(opt):
    from truestar import train as T
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 8)).eval()
    x = torch.randn(4, 16)
    y = torch.randint(0, 8, (4,))
    st = T.build_train_step(ir.import_module(m, (x,), name="rctrain"), T.CrossEntropy(), opt, params=m)
    names = [v.name for v in st.program.inputs]

    def inputs():
        out = [x.clone(), y.clone(), torch.tensor(0.05)]
        for n in names[3:]:
            t = st.initial[n]
            out.append(t.to(torch.float32).clone())
        return out
    return st.program, inputs, {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}


def test_a_refused_replay_of_a_state_updating_step_is_checked_in_the_callers_own_tensors(cache, monkeypatch):
    """A new process whose receipt is sealed but whose replay returns other output bits (TS1354) runs
    the checked call again from the saved inputs. The replay wrote the step's update into the caller's
    state tensors: the saved values go back into those tensors, and the checked call runs on them. It
    held a second device copy of every updated input before (a.clone()), which a process capped to a
    little over the eager step's peak has no room for (tests/test_memory_rows.py, tel_train_adamw,
    the first call after a cold record). The state after the call is the unchecked step's."""
    from truestar import train as T
    from truestar.compiler import runtime as RT
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "inputs")      # a record keyed on the inputs holds the output digest
    prog, inputs, upd = _train_step(T.AdamW(1e-3))
    K.clear_memory_cache()
    cp = compile_program(prog, "cpu", "float32")
    cp(inputs(), update=upd)
    assert cp.compile_cache["verify"] == "stored" and cp.compile_cache["keyed"] == "inputs"
    first_key = cp.compile_cache["key"]
    _edit_body(cache, lambda b: b.update(outputs="0" * 64), reseal=True)       # the replay will not reproduce these bits
    K.clear_memory_cache()
    cp = compile_program(prog, "cpu", "float32")
    seen = []
    real = RT.CompiledProgram._verified_run
    monkeypatch.setattr(RT.CompiledProgram, "_verified_run",
                        lambda self, inputs_, args, rt, own=False: seen.append(list(args)) or real(self, inputs_, args, rt, own))
    state = inputs()
    cp(state, update=upd)
    assert cp.compile_cache.get("code") == "TS1354", (first_key, cp.compile_cache, CC.stats.__dict__)
    assert len(seen) == 1 and all(seen[0][i] is state[i] for i in upd)
    ref = inputs()
    K.clear_memory_cache()
    compile_program(prog, "cpu", "float32", verify="off")(list(ref), update=upd)
    assert CC.tensor_digest(state) == CC.tensor_digest(ref)


_CHILD = r"""
import hashlib, json, sys, torch
sys.path.insert(0, sys.argv[2])
import test_check_receipt as T
from truestar.compiler import compile_program
dev = sys.argv[1]
prog, x = T._program()
cp = compile_program(prog, dev, "float32")
out = cp([x.to(dev)])[0]
from truestar import compile_cache as CC
print(json.dumps({"verify": cp.compile_cache["verify"], "receipt": cp.compile_cache.get("receipt"),
                  "checks": cp.verify_seconds + cp.kernel_verify_seconds, "e2e": cp.end_to_end_verify_seconds,
                  "sha": hashlib.sha256(out.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}))
"""


def _child(device, cache, **extra):
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache), **extra)
    env.pop("TRITON_CACHE_DIR", None)
    p = subprocess.run([sys.executable, "-c", _CHILD, device, HERE], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_real_new_processes(cache, device):
    a = _child(device, cache)
    b = _child(device, cache)
    c = _child(device, cache, TRUESTAR_RECHECK="1")
    assert a["verify"] == "stored" and a["checks"] > 0 and a["e2e"] > 0
    assert b["verify"] == "reused" and b["checks"] == 0 and b["e2e"] == 0 and b["receipt"]["date"]
    assert c["verify"] == "rechecked" and c["checks"] > 0
    assert a["sha"] == b["sha"] == c["sha"]


@cuda
def test_cuda_receipt_names_the_kernel_binaries_and_a_changed_one_checks_again(cache, monkeypatch):
    # the plan replay of a receipt: a program image would answer from its own stored binaries, whose
    # changed digest tests/test_program_image.py covers
    monkeypatch.setenv("TRUESTAR_IMAGES", "0")
    prog, x = _program()
    cp, out1 = _new_process_like(prog, x, "cuda")
    assert cp.compile_cache["verify"] == "stored"
    bins = json.loads(_record_path(cache).read_text(encoding="utf-8"))["body"]["receipt"]["binaries"]
    assert bins and all(b.split(":", 1)[0] in ("triton", "lumen") for b in bins)
    cp, out2 = _new_process_like(prog, x, "cuda")
    assert cp.compile_cache["verify"] == "reused" and _bits(out1) == _bits(out2)
    real = _binsink.triton_digest
    monkeypatch.setattr(_binsink, "triton_digest", lambda k: None if real(k) is None else "triton:" + "f" * 64)
    from truestar.lumen import launch_digests
    monkeypatch.setattr(launch_digests, "note", lambda fn: _binsink.SINK[0].add("lumen:" + "f" * 64))
    cp, out3 = _new_process_like(prog, x, "cuda")
    assert cp.compile_cache["code"] == "TS1354" and _checked(cp) and _bits(out1) == _bits(out3)
