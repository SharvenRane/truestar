"""Persistent compile cache (truestar.compile_cache): a verified first call is recorded; a later
process on the same inputs reuses the result only for the same kernel binaries and output bits;
bad entries are ignored and rebuilt; the size cap evicts least recently used entries; opt out."""

import json
import os
import subprocess
import sys
import warnings

import pytest
import torch
import torch.nn as nn

from truestar import compile_cache as CC
from truestar import ir
from truestar import kernel as K
from truestar.compiler import compile_program

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")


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
    return ir.import_module(m, (x,), name="ccnet"), x


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("TRUESTAR_COMPILE_CACHE", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    # these tests cover the record and its recheck in a new process (TS1355): the mode a new process
    # had before check receipts (owner decision 2026-12-10) and keeps under TRUESTAR_RECHECK=1; the
    # default, a reused receipt (TS1356), is tests/test_check_receipt.py
    monkeypatch.setenv("TRUESTAR_RECHECK", "1")
    monkeypatch.setenv("TRUESTAR_RECEIPT_KEY_FILE", str(tmp_path / "receipt.key"))
    K.clear_memory_cache()
    CC.stats.reset()
    yield tmp_path / "cache"
    K.clear_memory_cache()


def _new_process_like(prog, x, device="cpu"):
    """A compile and first call with nothing loaded in this process (the disk cache stays)."""
    K.clear_memory_cache()
    cp = compile_program(prog, device, "float32")
    out = cp([x.to(device)])[0]
    return cp, out


def _bits(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _rechecked_once(cp, x, update=None):
    """The first call of ``cp`` (just made) found a record of another process and was verified
    against float64 all the same (TS1355); its second call is not verified again."""
    assert cp.compile_cache["verify"] == "rechecked" and cp.compile_cache["code"] == "TS1355"
    assert cp.verified and cp.end_to_end_verify_seconds > 0
    e2e, kv, reg = cp.end_to_end_verify_seconds, cp.kernel_verify_seconds, cp.region_verify_seconds
    out = cp(x, update=update)
    assert (cp.end_to_end_verify_seconds, cp.kernel_verify_seconds, cp.region_verify_seconds) == (e2e, kv, reg)
    return out


def test_a_new_process_verifies_its_first_call_once_despite_the_record(cache):
    """Owner decision 2026-11-28: a record from another process never stands for a first call. The
    first call is verified against float64 again (TS1355, the record agreed), exactly once: the
    second call of the same program is not verified."""
    prog, x = _program()
    cp1, out1 = _new_process_like(prog, x)
    assert cp1.compile_cache["verify"] == "stored"
    assert cp1.verify_seconds + cp1.kernel_verify_seconds > 0
    assert len(list((cache / "programs").glob("*.json"))) == 1
    cp2, out2 = _new_process_like(prog, x)
    assert cp2.kernel_verify_seconds > 0 and cp2.max_error == cp1.max_error
    assert _bits(out1) == _bits(out2)
    out3 = _rechecked_once(cp2, [x])[0]
    assert _bits(out3) == _bits(out1)
    assert CC.stats.rechecks == 1 and CC.stats.hits == 0 and CC.stats.stores == 1


def test_a_record_this_process_verified_stands_for_another_compile_here(cache):
    """Within one process the record a verified call wrote may stand for another compile of the
    same program (the one verification per process), accepted on the same binaries and bits."""
    prog, x = _program()
    cp1, out1 = _new_process_like(prog, x)
    cp2 = compile_program(prog, "cpu", "float32")            # no clear: the same process
    out2 = cp2([x])[0]
    assert cp2.compile_cache["verify"] == "hit" and cp2.end_to_end_verify_seconds == 0
    assert _bits(out1) == _bits(out2)


@pytest.mark.parametrize("var,value", [("TRUESTAR_LUMEN", "1"), ("TRUESTAR_LUMEN_DECODE", "1")])
def test_a_record_written_without_a_route_switch_is_not_reused_with_it(cache, monkeypatch, var, value):
    """TRUESTAR_LUMEN=1 (Lumen tile kernels) chooses other launches at the first call (the cuBLAS
    slot's TRUESTAR_LIBRARY was removed in); a program record written without
    the switch must not serve a process that has it, nor the reverse. _new_process_like forgets
    this process's verified records (kernel.compiler.clear_memory_cache), so the third compile is
    a new process: it finds the first record intact and rechecks it (TS1355), never a hit."""
    monkeypatch.delenv(var, raising=False)
    prog, x = _program()
    cp1, _ = _new_process_like(prog, x)
    assert cp1.compile_cache["verify"] == "stored"
    monkeypatch.setenv(var, value)
    cp2, _ = _new_process_like(prog, x)
    assert cp2.compile_cache["verify"] == "stored"           # its own key: written, not reused
    monkeypatch.delenv(var)
    cp3, _ = _new_process_like(prog, x)
    _rechecked_once(cp3, [x])


def test_the_check_headroom_does_not_split_the_cache_key(cache, monkeypatch):
    """TRUESTAR_VERIFY_HEADROOM_MB only decides whether a check's float64 run fits beside the program
    on its GPU (runtime.gpu_room), the same float64 math on either side; the compiled program and its
    kernels do not depend on it, and the default already moves checks with the free memory of the
    moment, which no key can hold. In the key it made every call under another headroom a needless
    miss: a record written with it unset must serve a process that sets it, and the
    reverse, each found and rechecked (TS1355) rather than stored under a key of its own."""
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB", raising=False)
    base = CC._flags()
    monkeypatch.setenv("TRUESTAR_VERIFY_HEADROOM_MB", "256")
    assert CC._flags() == base
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB")
    prog, x = _program()
    cp1, out1 = _new_process_like(prog, x)
    assert cp1.compile_cache["verify"] == "stored"
    monkeypatch.setenv("TRUESTAR_VERIFY_HEADROOM_MB", "256")
    cp2, out2 = _new_process_like(prog, x)
    _rechecked_once(cp2, [x])
    assert _bits(out2) == _bits(out1)
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB")
    cp3, _ = _new_process_like(prog, x)
    _rechecked_once(cp3, [x])


@pytest.mark.parametrize("var,value", [("TRUESTAR_LUMEN", "1"), ("TRUESTAR_LUMEN_DECODE", "1")])
def test_a_route_switch_record_does_not_mask_this_process_record(cache, monkeypatch, var, value):
    """In one process: the record written with the switch unset still stands as a hit for a later
    compile with it unset, after a compile with the switch on wrote its own record."""
    monkeypatch.delenv(var, raising=False)
    prog, x = _program()
    K.clear_memory_cache()
    cp1 = compile_program(prog, "cpu", "float32")
    out1 = cp1([x])[0]
    assert cp1.compile_cache["verify"] == "stored"
    monkeypatch.setenv(var, value)
    cp2 = compile_program(prog, "cpu", "float32")
    cp2([x])
    assert cp2.compile_cache["verify"] != "hit"
    monkeypatch.delenv(var)
    cp3 = compile_program(prog, "cpu", "float32")
    out3 = cp3([x])[0]
    assert cp3.compile_cache["verify"] == "hit" and _bits(out3) == _bits(out1)


def _unchecked(prog, xs, device="cpu", update=None):
    """The same program run with verification off, nothing taken from the cache."""
    K.clear_memory_cache()
    cp = compile_program(prog, device, "float32", verify="off")
    return cp(list(xs), update=update)


def test_other_input_values_in_a_new_process_are_verified(cache):
    """The record is keyed on the input signature: a later process with other input values is
    verified against float64 on its first call, then the canary run is compared with the record
    (equal: TS1355); the call gives the bits an unchecked run gives."""
    prog, x = _program()
    cp1, _ = _new_process_like(prog, x)
    assert cp1.compile_cache["verify"] == "stored" and cp1.compile_cache["keyed"] == "signature"
    x2 = torch.randn(4, 16, generator=torch.Generator().manual_seed(5)) * 3.0
    cp, out = _new_process_like(prog, x2)
    assert cp.kernel_verify_seconds > 0
    assert _bits(out) == _bits(_unchecked(prog, [x2])[0])
    _rechecked_once(cp, [x2])
    assert CC.stats.rechecks == 1 and CC.stats.hits == 0 and CC.stats.stores == 1


def test_a_value_dependent_fault_after_a_restart_is_caught(cache, monkeypatch):
    """Why a record never stands for a new process: a kernel that is wrong only on values the
    canary never makes (here above 2, the canary's are in [-1, 1)) reproduces the record's canary
    bits. The new process's first call on such values is verified and refused."""
    prog, x = _program()
    _new_process_like(prog, x)
    orig = K.CompiledKernel._run_cpu

    def bad(self, got, L, *a):
        outs = orig(self, got, L, *a)
        big = any(isinstance(v, torch.Tensor) and v.is_floating_point() and v.numel()
                  and float(v.abs().max()) > 2.0 for v in got.values())
        return {n: v * 1.01 for n, v in outs.items()} if big else outs
    monkeypatch.setattr(K.CompiledKernel, "_run_cpu", bad)
    from truestar.compiler import ProgramMismatchError
    with pytest.raises(ProgramMismatchError):
        _new_process_like(prog, x * 8.0)
    assert CC.stats.hits == 0


def test_other_weights_or_shapes_are_verified(cache):
    """Stale keys: other weights, an in place weight edit, another batch size, another weight
    shape: each is a new key, verified in full."""
    prog, x = _program()
    _new_process_like(prog, x)
    prog2, _ = _program(seed=1)                        # same structure, other weights
    cp, _ = _new_process_like(prog2, x)
    assert cp.compile_cache["verify"] == "stored" and cp.kernel_verify_seconds > 0
    next(iter(prog.param_data.values())).mul_(2.0)     # an in place edit after hashing
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored"
    torch.manual_seed(0)
    x6 = torch.randn(6, 16)                            # another batch size (the same weights)
    cp, _ = _new_process_like(ir.import_module(_Net().eval(), (x6,), name="ccnet"), x6)
    assert cp.compile_cache["verify"] == "stored" and cp.kernel_verify_seconds > 0
    torch.manual_seed(0)
    wide = nn.Sequential(nn.Linear(16, 48), nn.Tanh(), nn.Linear(48, 8)).eval()   # other weight shapes
    cp, _ = _new_process_like(ir.import_module(wide, (x,), name="ccnet"), x)
    assert cp.compile_cache["verify"] == "stored" and cp.kernel_verify_seconds > 0


def test_inputs_keying_verifies_other_values(cache, monkeypatch):
    """TRUESTAR_COMPILE_CACHE=inputs: records keyed on the input values (a hit only for inputs a
    verified call has seen)."""
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "inputs")
    prog, x = _program()
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["keyed"] == "inputs" and cp.compile_cache["verify"] == "stored"
    cp, _ = _new_process_like(prog, x + 1.0)
    assert cp.compile_cache["verify"] == "stored" and cp.kernel_verify_seconds > 0
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "rechecked" and cp.end_to_end_verify_seconds > 0   # a new process


def _train_step(opt):
    from truestar import train as T
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 8)).eval()
    x = torch.randn(4, 16)
    y = torch.randint(0, 8, (4,))
    st = T.build_train_step(ir.import_module(m, (x,), name="cctrain"), T.CrossEntropy(), opt, params=m)
    names = [v.name for v in st.program.inputs]

    def inputs(shift=0.0):
        out = [x.clone(), y.clone(), torch.tensor(0.05)]
        for n in names[3:]:
            t = st.initial[n]
            out.append(t.to(torch.float32) + shift if t.is_floating_point() else t.clone())
        return out
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    return st.program, inputs, upd


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_training_step_restart_verifies_its_first_step_once(cache, opt):
    """Owner decision 2026-11-28. A restarted training run on the cache, from the same state (the
    record's key: a cache hit) and from other parameters and optimizer state (same shapes), verifies
    its first step against float64 in the new process, and only that step; the step updates its
    state exactly as an unchecked step does, and moves the step counter once."""
    from truestar import train as T
    o = T.SGD(0.05, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3)
    prog, inputs, upd = _train_step(o)
    K.clear_memory_cache()
    cp = compile_program(prog, "cpu", "float32")
    cp(inputs(), update=upd)
    assert cp.compile_cache["verify"] == "stored"
    K.clear_memory_cache()                              # restart from the very same state: the record's key
    cp = compile_program(prog, "cpu", "float32")
    cp(inputs(), update=upd)
    _rechecked_once(cp, inputs(), update=upd)
    K.clear_memory_cache()                              # restart from another checkpoint
    cp = compile_program(prog, "cpu", "float32")
    state = inputs(0.25)
    outs = cp(state, update=upd)
    assert cp.verified and cp.end_to_end_verify_seconds > 0 and cp.compile_cache["verify"] != "hit"
    got_outs, got_state = CC.tensor_digest(outs), CC.tensor_digest(state)
    i = [v.name for v in prog.inputs].index("step")
    assert float(state[i]) == float(inputs(0.25)[i]) + 1
    e2e = cp.end_to_end_verify_seconds
    cp(state, update=upd)                               # the second step of this process: not verified
    assert cp.end_to_end_verify_seconds == e2e
    ref_state = inputs(0.25)
    ref = _unchecked(prog, ref_state, update=upd)
    assert got_outs == CC.tensor_digest(ref)
    assert got_state == CC.tensor_digest(ref_state)      # updated in place the same way
    assert CC.stats.hits == 0


def test_changed_versions_miss(cache, monkeypatch):
    """Another Triton version, Truestar source or CUDA driver: another key, verified in full."""
    prog, x = _program()
    _new_process_like(prog, x)
    triton = pytest.importorskip("triton")
    monkeypatch.setattr(triton, "__version__", "0.0.0+other")
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored" and cp.kernel_verify_seconds > 0
    monkeypatch.setattr(CC, "_src_digest", "0" * 64)
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored"
    assert CC.stats.hits == 0 and CC.stats.stores == 3


def test_canary_unsafe_program_is_keyed_on_values(cache):
    """A program that turns a float into an integer is keyed on its input values: a made up
    canary value could become an index."""
    class Bucket(nn.Module):
        def forward(self, x):
            return torch.tanh(x), (x * 4.0).floor().to(torch.int64)
    x = torch.randn(4, 16)
    prog = ir.import_module(Bucket(), (x,), name="bucket")
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["keyed"] == "inputs" and cp.compile_cache["verify"] == "stored"
    cp, _ = _new_process_like(prog, x + 1.0)
    assert cp.compile_cache["verify"] == "stored"
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "rechecked" and cp.end_to_end_verify_seconds > 0


def test_fingerprint_sees_every_bit():
    a = torch.randn(1000)
    fa = CC.fingerprint([a])
    for i in (0, 1, 999):
        b = a.clone()
        b.view(torch.int32)[i] ^= 1                     # the lowest mantissa bit of one element
        assert CC.fingerprint([b]) != fa
    z, nz = torch.zeros(3), torch.tensor([0.0, -0.0, 0.0])
    assert CC.fingerprint([z]) != CC.fingerprint([nz])  # bits, not values
    nan = torch.tensor([float("nan"), float("inf"), -float("inf")])
    assert CC.fingerprint([nan]) == CC.fingerprint([nan.clone()])
    assert CC.fingerprint([a.reshape(10, 100)]) != fa   # the shape is part of it
    assert CC.fingerprint([torch.empty(0)]) != CC.fingerprint([torch.empty(0, 2)])
    assert CC.fingerprint([a.to(torch.bfloat16)]) != CC.fingerprint([a.to(torch.float16)])


def test_canary_inputs_are_fixed_and_bounded():
    args = [torch.empty(3, 5), torch.empty(7, dtype=torch.bfloat16), torch.tensor([3, 1], dtype=torch.int64)]
    kinds = ["f", "f", "i"]
    ints = CC.pack_ints(args, kinds)
    a, b = CC.canary_inputs(args, kinds, ints), CC.canary_inputs(args, kinds, ints)
    assert all(CC.tensor_digest([u]) == CC.tensor_digest([v]) for u, v in zip(a, b))
    assert a[0].shape == (3, 5) and a[1].dtype == torch.bfloat16 and a[2].tolist() == [3, 1]
    assert float(a[0].abs().max()) < 1.0 and torch.isfinite(a[0]).all()
    assert len(set(a[0].reshape(-1).tolist())) == 15


def test_corrupt_record_is_ignored_and_rebuilt(cache):
    prog, x = _program()
    _, out1 = _new_process_like(prog, x)
    path = next((cache / "programs").glob("*.json"))
    path.write_bytes(path.read_bytes()[:40])           # truncated mid write by a crash
    with pytest.warns(CC.CompileCacheWarning, match="TS1351"):
        cp, out2 = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored" and cp.kernel_verify_seconds > 0
    assert CC.stats.rejected == 1 and _bits(out1) == _bits(out2)
    json.loads(path.read_text())                       # rewritten whole
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "rechecked" and cp.end_to_end_verify_seconds > 0
    # wrong format version and a body edited without its digest
    rec = json.loads(path.read_text())
    rec["body"]["max_error"] = 0.0
    path.write_text(json.dumps(rec))
    with pytest.warns(CC.CompileCacheWarning, match="digest"):
        cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored"
    rec = json.loads(path.read_text())
    rec["format"] = 999
    path.write_text(json.dumps(rec))
    with pytest.warns(CC.CompileCacheWarning, match="format"):
        cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "stored"


@pytest.mark.parametrize("keying", ["signature", "inputs"])
def test_record_that_does_not_reproduce_is_verified_in_full(cache, monkeypatch, keying):
    """A consistent record whose canary fingerprint, canary integers, outputs or kernel list differ
    from what this call reproduces: verify in full."""
    if keying == "inputs":
        monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "inputs")
    prog, x = _program()
    _, out1 = _new_process_like(prog, x)
    path = next((cache / "programs").glob("*.json"))
    rec = json.loads(path.read_text())
    bads = (("canary", "0" * 64), ("kernels", ["not a kernel"])) if keying == "signature" else \
        (("outputs", "0" * 64), ("kernels", ["not a kernel"]))
    for field, bad in bads:
        body = dict(rec["body"], **{field: bad})
        path.write_text(json.dumps({"format": CC.FORMAT, "body": body, "digest": CC._digest(body)}))
        cp, out2 = _new_process_like(prog, x)
        assert cp.compile_cache["verify"] == "stored" and cp.compile_cache["code"] == "TS1354"
        assert cp.kernel_verify_seconds > 0 and cp.verified
        assert _bits(out1) == _bits(out2)
    assert CC.stats.mismatched == 2


def test_wrong_kernel_after_a_restart_is_refused_by_the_verification(cache, monkeypatch):
    """A kernel that returns other bits than when the record was made is refused by the float64
    verification of the new process's first call, which runs before the record is compared."""
    prog, x = _program()
    _new_process_like(prog, x)
    orig = K.CompiledKernel._run_cpu

    def bad(self, got, L, *a):
        outs = orig(self, got, L, *a)
        return {n: v * 1.01 for n, v in outs.items()}
    monkeypatch.setattr(K.CompiledKernel, "_run_cpu", bad)
    from truestar.compiler import ProgramMismatchError
    with pytest.raises(ProgramMismatchError):
        _new_process_like(prog, x)
    assert CC.stats.mismatched == 0 and CC.stats.hits == 0 and CC.stats.rechecks == 0


def test_opt_out(cache, monkeypatch):
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    prog, x = _program()
    cp, _ = _new_process_like(prog, x)
    cp2, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == cp2.compile_cache["verify"] == "off"
    assert cp2.kernel_verify_seconds > 0
    assert not (cache / "programs").exists()


def test_verify_all_is_never_skipped(cache, monkeypatch):
    prog, x = _program()
    _new_process_like(prog, x)
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    cp, _ = _new_process_like(prog, x)
    assert cp.compile_cache["verify"] == "off" and cp.kernel_verify_seconds > 0


def test_trim_evicts_least_recently_used(cache):
    d = cache / "programs"
    d.mkdir(parents=True)
    for i in range(10):
        p = d / f"{i}.json"
        p.write_bytes(b"x" * 1000)
        os.utime(p, (1000 + i, 1000 + i))
    with pytest.warns(CC.CompileCacheWarning, match="TS1352"):
        n = CC.trim(limit=5000)
    left = sorted(int(p.stem) for p in d.glob("*.json"))
    assert n == 6 and left == [6, 7, 8, 9]       # the four most recent, under 90% of the cap
    assert CC.trim(limit=5000) == 0


def test_cli_info_and_clear(cache):
    prog, x = _program()
    _new_process_like(prog, x)
    env = dict(os.environ, PYTHONPATH=SRC)
    p = subprocess.run([sys.executable, "-m", "truestar", "cache", "info"], env=env, capture_output=True,
                       text=True, check=True)
    doc = json.loads(p.stdout)
    assert doc["dir"] == str(cache) and doc["entries"]["programs"]["count"] == 1 and doc["bytes"] > 0
    p = subprocess.run([sys.executable, "-m", "truestar", "cache", "clear"], env=env, capture_output=True,
                       text=True, check=True)
    doc = json.loads(p.stdout)
    assert doc["deleted"] > 0 and doc["after"]["bytes"] == 0


def test_cli_info_says_when_the_cache_is_near_its_cap(cache, monkeypatch):
    """At 90% of the cap or more, `truestar cache info` marks near_cap, carries the trim hint and prints it
    as one line on stderr (stdout stays one JSON document); under it, neither."""
    d = cache / "programs"
    d.mkdir(parents=True)
    (d / "a.json").write_bytes(b"x" * 950_000)
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_MAX_MB="1")
    p = subprocess.run([sys.executable, "-m", "truestar", "cache", "info"], env=env, capture_output=True,
                       text=True, check=True)
    doc = json.loads(p.stdout)
    assert doc["near_cap"] is True and "truestar cache trim" in doc["hint"]
    assert "near its cap" in p.stderr and "truestar cache trim" in p.stderr
    env["TRUESTAR_CACHE_MAX_MB"] = "4"
    p = subprocess.run([sys.executable, "-m", "truestar", "cache", "info"], env=env, capture_output=True,
                       text=True, check=True)
    doc = json.loads(p.stdout)
    assert doc["near_cap"] is False and "hint" not in doc and "near its cap" not in p.stderr


_CHILD = """
import hashlib, json, sys, torch, torch.nn as nn
from truestar import ir
from truestar.compiler import compile_program
torch.manual_seed(0)
m = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 8)).eval()
x = torch.randn(4, 16)
dev = sys.argv[1]
cp = compile_program(ir.import_module(m, (x,)), dev, "float32")
out = cp([x.to(dev)])[0]
first = {"verify": cp.compile_cache["verify"], "checks": cp.verify_seconds + cp.kernel_verify_seconds,
         "e2e": cp.end_to_end_verify_seconds,
         "sha": hashlib.sha256(out.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
cp([x.to(dev)])
first["checks_after_second_call"] = cp.verify_seconds + cp.kernel_verify_seconds
print(json.dumps(first))
"""


def _child(device, cache):
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache))
    env.pop("TRITON_CACHE_DIR", None)
    p = subprocess.run([sys.executable, "-c", _CHILD, device], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_new_process_rechecks_and_is_bitwise_equal(cache, device):
    a = _child(device, cache)
    b = _child(device, cache)
    assert a["verify"] == "stored" and a["checks"] > 0
    # a real new process on the record: its first call is verified again, its second call is not
    assert b["verify"] == "rechecked" and b["e2e"] > 0 and b["checks"] > 0
    assert b["checks_after_second_call"] == b["checks"]
    assert a["sha"] == b["sha"]
    if device == "cuda":     # Triton's binaries are kept under the Truestar cache
        assert any((cache / "triton" / "bin").iterdir())


class _Lookup(nn.Module):
    """Integer ids into a table, then float math: no decision on floats, so a signature keyed
    record whose canary keeps the ids (an integer input)."""
    def __init__(self):
        super().__init__()
        self.e, self.a = nn.Embedding(10, 16), nn.Linear(16, 8)

    def forward(self, ids):
        return self.a(torch.tanh(self.e(ids)))


def test_corrupt_canary_integers_are_verified(cache):
    """A new process verifies its first call before it looks at the record's canary: with an intact
    record the canary agrees (TS1355); with stored integer inputs that do not fit the call (edited,
    digest recomputed) the canary cannot run, the record is refused (TS1354) and rewritten. Either
    way the call was verified against float64 once."""
    torch.manual_seed(0)
    ids = torch.tensor([3, 1, 4, 1], dtype=torch.int64)
    prog = ir.import_module(_Lookup().eval(), (ids,), name="lookup")
    cp, out1 = _new_process_like(prog, ids)
    assert cp.compile_cache["keyed"] == "signature" and cp.compile_cache["verify"] == "stored"
    path = next((cache / "programs").glob("*.json"))
    rec = json.loads(path.read_text())
    assert rec["body"]["ints"]["0"]                                 # the canary keeps the ids
    other = torch.tensor([2, 7, 1, 8], dtype=torch.int64)
    cp, _ = _new_process_like(prog, other)
    _rechecked_once(cp, [other])
    body = dict(rec["body"], ints={"0": "AAAA"})                    # 3 bytes for 4 int64 ids
    path.write_text(json.dumps({"format": CC.FORMAT, "body": body, "digest": CC._digest(body)}))
    cp, out2 = _new_process_like(prog, ids)
    assert cp.compile_cache["code"] == "TS1354" and cp.compile_cache["verify"] == "stored"
    assert cp.end_to_end_verify_seconds > 0 and cp.kernel_verify_seconds > 0 and CC.stats.mismatched == 1
    assert _bits(out1) == _bits(out2) and json.loads(path.read_text())["body"]["ints"]["0"] != "AAAA"
    assert CC.stats.hits == 0


_CONCURRENT = """
import hashlib, json, sys, torch, torch.nn as nn
from truestar import ir
from truestar.compiler import compile_program
torch.manual_seed(0)
m = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 8)).eval()
x = torch.randn(4, 16) * float(sys.argv[1])
cp = compile_program(ir.import_module(m, (x,)), "cpu", "float32")
out = cp([x])[0]
print(json.dumps({"verify": cp.compile_cache["verify"],
                  "sha": hashlib.sha256(out.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}))
"""


def test_concurrent_processes_share_one_cache(cache):
    """Processes started together on an empty cache all verify and write the same record (atomic
    renames: no torn file); a later process with other input values verifies its first call and
    finds the record agreeing (TS1355)."""
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache), CUDA_VISIBLE_DEVICES="-1")
    env.pop("TRITON_CACHE_DIR", None)
    ps = [subprocess.Popen([sys.executable, "-c", _CONCURRENT, "1.0"], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True) for _ in range(4)]
    res = []
    for p in ps:
        out, err = p.communicate(timeout=600)
        assert p.returncode == 0, err[-3000:]
        res.append(json.loads(out.strip().splitlines()[-1]))
    assert len({r["sha"] for r in res}) == 1
    assert all(r["verify"] in ("stored", "rechecked") for r in res), res     # no write lost to a racing reader
    recs = list((cache / "programs").glob("*.json"))
    assert len(recs) == 1 and not list((cache / "programs").glob("*.tmp"))
    assert CC.load(recs[0].stem) is not None                    # whole and consistent
    p = subprocess.run([sys.executable, "-c", _CONCURRENT, "2.0"], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads(p.stdout.strip().splitlines()[-1])["verify"] == "rechecked"


def test_triton_index_ignores_bad_records(tmp_path):
    """An index record that escapes the Triton directory, names missing files or does not parse
    is never loaded (Triton's own compile runs instead)."""
    from truestar.kernel import triton_index as TI
    tdir = tmp_path / "triton" / "bin"
    (tdir / "AAA").mkdir(parents=True)
    (tdir / "AAA" / "kern.json").write_text("{}")
    idx = tmp_path / "triton" / "index"
    idx.mkdir()

    class Src:
        name = "kern"
    for key, text in (("esc", json.dumps({"dir": "..", "files": ["kern.json"], "hash": "h"})),
                      ("abs", json.dumps({"dir": str(tdir / "AAA"), "files": ["kern.json"], "hash": "h"})),
                      ("gone", json.dumps({"dir": "AAA", "files": ["kern.json", "kern.cubin"], "hash": "h"})),
                      ("other", json.dumps({"dir": "AAA", "files": ["other.json"], "hash": "h"})),
                      ("torn", '{"dir": "AA')):
        (idx / f"{key}.json").write_text(text)
        assert TI._load(key, Src(), str(tdir)) is None, key
    assert TI._load("missing", Src(), str(tdir)) is None
    assert TI._plain("\\\\?\\" + str(tdir)) == os.path.abspath(str(tdir))


_INDEXED = """
import hashlib, json, sys, torch, torch.nn as nn
from truestar import ir
from truestar.compiler import compile_program
from truestar.kernel import triton_index as TI
torch.manual_seed(0)
m = nn.Sequential(nn.Linear(64, 128), nn.Tanh(), nn.Linear(128, 32)).eval()
x = torch.randn(16, 64)
cp = compile_program(ir.import_module(m, (x,)), "cuda", "float32")
out = cp([x.cuda()])[0]
print(json.dumps({"index": vars(TI.stats), "verify": cp.compile_cache["verify"],
                  "sha": hashlib.sha256(out.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}))
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_new_process_loads_triton_binaries_by_index(cache):
    """The second process loads every Triton binary through the index (no Triton cache key, no
    compile), gives the same bits; a corrupted index record falls back to Triton's compile."""
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache))
    env.pop("TRITON_CACHE_DIR", None)

    def child():
        p = subprocess.run([sys.executable, "-c", _INDEXED], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.strip().splitlines()[-1])
    a, b = child(), child()
    assert a["index"]["misses"] > 0 and a["index"]["hits"] == 0
    # every compile of the warm process is an index hit (the cold one may compile more: candidates)
    assert b["index"]["hits"] > 0 and b["index"]["misses"] == 0 and b["index"]["fallbacks"] == 0
    assert b["verify"] == "rechecked" and a["sha"] == b["sha"]
    for p in (cache / "triton" / "index").glob("*.json"):
        p.write_text("not json")
    c = child()
    assert c["index"]["hits"] == 0 and c["index"]["misses"] == b["index"]["hits"] and c["sha"] == a["sha"]



def test_triton_index_serves_a_triton_directory_the_user_chose(cache, tmp_path, monkeypatch):
    """index_for: the managed Triton directory keeps its index next to it; a TRITON_CACHE_DIR the
    user set gets an index of its own under the Truestar cache (one per directory), never inside
    the user's directory; no directory or the cache off: not indexed."""
    from truestar.kernel import triton_index as TI
    mine = CC.triton_dir()
    assert TI.index_for(str(mine)) == mine.parent / "index"
    a, b = tmp_path / "user_a", tmp_path / "user_b"
    ia, ib = TI.index_for(str(a)), TI.index_for(str(b))
    assert ia.parent == mine.parent / "index_user" == ib.parent and ia != ib
    assert TI.index_for(str(a)) == ia and not str(ia).startswith(str(a))
    assert TI.index_for(None) is None and TI.index_for("") is None
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    assert TI.index_for(str(a)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_a_user_triton_directory_is_loaded_by_index_too(cache, tmp_path):
    """With TRITON_CACHE_DIR set by the user (a bench box sets it for every process), a warm
    process still loads every Triton binary through the index, with the same bits; the binaries
    stay in the user's directory and the index lives in the Truestar cache."""
    user = tmp_path / "user_triton"
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache), TRITON_CACHE_DIR=str(user))

    def child():
        p = subprocess.run([sys.executable, "-c", _INDEXED], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.strip().splitlines()[-1])
    a, b = child(), child()
    assert a["index"]["misses"] > 0 and a["index"]["hits"] == 0
    assert b["index"]["hits"] > 0 and b["index"]["misses"] == 0 and b["index"]["fallbacks"] == 0
    assert a["sha"] == b["sha"]
    assert list((cache / "triton" / "index_user").glob("*/*.json")) and not list((cache / "triton" / "index").glob("*.json"))
    assert any(user.glob("*/*.json")) and not (user.parent / "index").exists()

def test_the_strided_index_copy_kernel_is_routed_through_the_triton_index(monkeypatch):
    """compiler/index_copy_strided builds its kernel with triton.jit outside any generated module,
    so only a wrap_static call sends its compile through the index (a decode warm process paid
    Triton's own cache key, a hash of libtriton, 0.32 s, for it). A stand in for triton records
    which functions are wrapped, with the digest key of that module's file."""
    import sys
    import types
    from truestar.compiler import index_copy_strided as ICS
    from truestar.kernel import triton_index as TI
    fake = types.ModuleType("triton")
    fake.jit = lambda f: f
    lang = types.ModuleType("triton.language")
    lang.constexpr = object()
    lang.int8 = lang.int32 = lang.int64 = object()
    fake.language = lang
    monkeypatch.setitem(sys.modules, "triton", fake)
    monkeypatch.setitem(sys.modules, "triton.language", lang)
    seen = []
    monkeypatch.setattr(TI, "wrap_static", lambda fns, f: seen.append(([fn.__name__ for fn in fns], f)))
    monkeypatch.setattr(ICS, "_K", {})
    fn = ICS._kernel()
    assert seen == [(["ts_index_check_copy_strided"], ICS.__file__)] and fn.__name__ == "ts_index_check_copy_strided"
    assert ICS._kernel() is fn and len(seen) == 1          # wrapped once, not on every launch


_STRIDED = """
import hashlib, json, torch
from truestar import compile_cache
from truestar.compiler import index_copy_strided as ICS
from truestar.kernel import triton_index as TI
compile_cache.install_triton_dir()
g = torch.Generator().manual_seed(5)
x = torch.zeros(2, 2, 16, 64, device="cuda")
stacked = torch.randn(2, 3 * 2 * 64, generator=g).cuda()
src = stacked[:, 256:].unflatten(1, (2, 1, 64))                  # the v columns of a stacked q, k, v row
flag = ICS.index_copy_rows(x, 2, torch.tensor([5], device="cuda"), src)
torch.cuda.synchronize()
from truestar.kernel import aotlib
print(json.dumps({"index": vars(TI.stats), "aot": dict(aotlib.stats), "flag": int(flag.item()), "ok": bool(torch.equal(x[:, :, 5:6], src)),
                  "sha": hashlib.sha256(x.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}))
"""


def _strided_children(cache, **extra):
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache), **extra)
    env.pop("TRITON_CACHE_DIR", None)

    def child():
        p = subprocess.run([sys.executable, "-c", _STRIDED], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.strip().splitlines()[-1])
    return child(), child()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_the_strided_index_copy_loads_by_index_in_a_new_process(cache):
    """The index path, with the shipped library off (TRUESTAR_AOT=0): a library that holds this
    kernel (a rebuild of aotlib records it) answers a request the index missed, so the index would
    never hold it; the library path is the next test."""
    a, b = _strided_children(cache, TRUESTAR_AOT="0")
    assert a["index"]["misses"] > 0 and a["flag"] == 0 and a["ok"]
    assert b["index"]["hits"] > 0 and b["index"]["misses"] == 0 and b["index"]["fallbacks"] == 0
    assert a["sha"] == b["sha"] and b["ok"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_the_strided_index_copy_compiles_nothing_in_a_new_process_with_the_library_on(cache):
    """Whether or not the shipped library holds the kernel (it does after a rebuild of aotlib, which
    records every compile of its programs), the second process compiles nothing: its request is
    answered by the index (the first process compiled and indexed it) or by the library."""
    a, b = _strided_children(cache)
    assert a["flag"] == 0 and a["ok"] and b["ok"] and a["sha"] == b["sha"]
    assert a["index"]["fallbacks"] == 0 and b["index"]["fallbacks"] == 0
    assert b["index"]["hits"] + b["aot"]["hits"] > 0 and b["aot"]["misses"] == 0


def test_the_tuning_key_reuses_the_cache_keys_kernel_text(cache, monkeypatch):
    """A kernel's cache key and its tuning key (CompiledKernel.tune_base_key) both hash the canonical
    kernel's text; 17 of a ResNet 18's 31 kernels rendered it twice in a warm process (7 ms each).
    Now one render per canonical kernel, and every key is the one an uncached render gives."""
    from truestar import kernel as KR
    from truestar.kernel import Graph
    from truestar.kernel import compiler as KC
    from truestar.kernel import ir as KIR
    pytest.importorskip("numba")
    g = Graph()
    x = g.input("x", (KR.sym("M"), KR.sym("N")))
    kern = g.fuse({"y": g.tanh(x * 0.5) + 1.0})[0][1]
    calls = []
    real = KIR.Kernel.to_text
    monkeypatch.setattr(KIR.Kernel, "to_text", lambda self: calls.append(1) or real(self))
    fn = KR.compile(kern, "cpu")
    first = fn.tune_base_key
    assert fn.tune_base_key == first and len(calls) == 1
    ck = fn.ck
    ck.__dict__.pop("_ts_text")
    assert fn.tune_base_key == first and len(calls) == 2      # rendered again from scratch: the same key
    assert KC._key_text(ck, "numba", {}) == KC._key_text(ck, "numba", {}) and len(calls) == 2
    other = KR.compile(g.fuse({"y": g.sigmoid(x * 0.5) + 1.0})[0][1], "cpu")
    assert other.tune_base_key != first


@pytest.mark.parametrize("var", ["TRUESTAR_DECODE_FUSION", "TRUESTAR_NATIVE_CONV_GRAD", "TRUESTAR_ROW_FUSION"])
def test_kernel_set_switches_are_part_of_the_cache_flags(var, monkeypatch):
    """A switch that changes which kernels a program compiles to changes the cached flags, so a
    program compiled with it on is never reused with it off."""
    monkeypatch.delenv(var, raising=False)
    before = CC._flags()
    monkeypatch.setenv(var, "0")
    assert CC._flags() != before


# ----------------------------------------------------------------------------- every path that runs a cached program
#
# Owner decision 2026-11-28: whatever loads the program (an exported artifact, the serve engine, a
# CUDA graph, a training step), its first call in a new process is verified against float64 once.


def test_an_exported_artifact_rechecks_its_first_call_after_a_restart(cache, tmp_path):
    from truestar.export import export, load
    from truestar.export import runner as R
    torch.manual_seed(0)
    x = torch.randn(4, 16)
    path = str(tmp_path / "net.tstar")
    export(_Net().eval(), x, path)

    def first_call():
        K.clear_memory_cache()
        r = load(path, executor="cpu")
        out = r(x)[0]
        return R.EXECUTORS["cpu"].compiled(r.program), out
    cp, out1 = first_call()
    assert cp.compile_cache["verify"] == "stored"
    cp, out2 = first_call()
    _rechecked_once(cp, [x])
    assert _bits(out1) == _bits(out2)
    # the warm start path of scripts/bench_warm_start.py: load the .tstar, compile_program, first call
    from truestar.ir import serialize
    K.clear_memory_cache()
    cp = compile_program(serialize.load(path).program, "cpu", "float32")
    out3 = cp([x])[0]
    _rechecked_once(cp, [x])
    assert _bits(out3) == _bits(out1) and CC.stats.hits == 0


def test_the_serve_engine_rechecks_its_first_step_after_a_restart(cache):
    from truestar.serve.check import drive
    from truestar.serve.engine import Engine, Request, StepRunner
    from truestar.serve.model import TinyLM, config
    model = TinyLM(config("tiny"))

    def serve():
        K.clear_memory_cache()
        runner = StepRunner(model, "cpu")
        out = drive(Engine(model, runner=runner, max_batch=1), [(0, Request([5, 9, 2], max_tokens=3))])[0].out
        return runner.compiled, list(out)
    cp, a = serve()
    assert cp.compile_cache["verify"] == "stored"
    cp, b = serve()
    assert cp.compile_cache["verify"] == "rechecked" and cp.compile_cache["code"] == "TS1355"
    assert cp.end_to_end_verify_seconds > 0 and a == b and CC.stats.hits == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_replay_after_a_restart_verifies_its_first_call(cache):
    prog, x = _program()
    xc = x.cuda()

    def graphed():
        K.clear_memory_cache()
        cp = compile_program(prog, "cuda", "float32")
        g = cp.graphed()
        return cp, g, g([xc])[0].clone()
    cp, _, a = graphed()
    assert cp.compile_cache["verify"] == "stored"
    cp, g, b = graphed()
    assert cp.compile_cache["verify"] == "rechecked" and cp.end_to_end_verify_seconds > 0
    e2e, kv = cp.end_to_end_verify_seconds, cp.kernel_verify_seconds
    c = g([xc])[0]                                       # a replay of the recorded graph: not verified
    assert g.replays == 1 and (cp.end_to_end_verify_seconds, cp.kernel_verify_seconds) == (e2e, kv)
    assert _bits(a) == _bits(b) == _bits(c)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_automatic_graphs_after_a_restart_verify_the_first_call(cache):
    prog, x = _program()
    xc = x.cuda()
    K.clear_memory_cache()
    compile_program(prog, "cuda", "float32")([xc])
    K.clear_memory_cache()
    cp = compile_program(prog, "cuda", "float32")
    cp([xc])
    _rechecked_once(cp, [xc])                            # the second call records the automatic graph
    cp([xc])                                             # from here on replayed from the automatic graph
    assert cp.auto_graph_replays >= 1


# ----------------------------------------------------------------------------- order decisions are keyed on values


class _Order(nn.Module):
    def __init__(self, how):
        super().__init__()
        self.how = how

    def forward(self, x):
        h = torch.tanh(x) * 2.0
        if self.how == "sort":
            v, i = torch.sort(h, dim=-1)
            return v * 3.0, i
        if self.how == "argsort":
            return h * 3.0, torch.argsort(h, dim=-1)
        if self.how == "argmax":
            return h * 3.0, torch.argmax(h, dim=-1)
        if self.how == "argmin":
            return h * 3.0, torch.argmin(h, dim=-1)
        if self.how == "topk":
            v, i = torch.topk(h, 3, dim=-1)
            return v * 3.0, i
        if self.how == "kthvalue":
            v, i = torch.kthvalue(h, 2, dim=-1)
            return v * 3.0, i
        v, i = torch.median(h, dim=-1)
        return v * 3.0, i


@pytest.mark.parametrize("how", ["sort", "argsort", "argmax", "argmin", "topk", "kthvalue", "median"])
def test_a_record_never_vouches_for_another_inputs_order(cache, how):
    """Two inputs of the same shapes in another order: a record made on the first says nothing about
    the order of the second, so even within one process (where a record this process verified may
    stand for another compile) the second is keyed on its own values and verified."""
    g = torch.Generator().manual_seed(3)
    a = torch.randn(4, 8, generator=g)
    b = a[:, torch.randperm(8, generator=g)].contiguous()   # the same values, another order
    prog = ir.import_module(_Order(how).eval(), (a,), name=f"order_{how}")
    K.clear_memory_cache()
    cp = compile_program(prog, "cpu", "float32")
    cp([a])
    assert cp.compile_cache["keyed"] == "inputs" and cp.compile_cache["verify"] == "stored"
    cp = compile_program(prog, "cpu", "float32")             # the same process
    outs = cp([b])
    assert cp.compile_cache["keyed"] == "inputs" and cp.compile_cache["verify"] == "stored"
    assert cp.end_to_end_verify_seconds > 0 and CC.stats.hits == 0
    ref = _unchecked(prog, [b])
    assert CC.tensor_digest(outs) == CC.tensor_digest(ref)


# ----------------------------------------------------------------------------- quantized leaves are keyed on values


def _quant_prog():
    b = ir.Builder("qlin_cache")
    x = b.input("x", torch.float32, (3, 64))
    d = b.input("qdata", torch.uint8, (8, 32))
    s = b.input("qscale", torch.float16, (8, 2))
    z = b.input("qzero", torch.uint8, (8, 2))
    return b.build([b.op("quant_linear", x, d, s, z, None, None, spec="int4:g32:zp")])


def _quant_inputs(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(3, 64, generator=g), torch.randint(0, 256, (8, 32), generator=g).to(torch.uint8),
            (torch.rand(8, 2, generator=g) * 0.1 + 0.01).half(), torch.randint(0, 16, (8, 2), generator=g).to(torch.uint8)]


def test_a_quantized_program_is_never_vouched_for_by_a_canary(cache):
    """The canary fills float inputs with made up values in [-1, 1): for a quant_linear's scales that is
    negative scales and overflowing outputs, so a canary cannot tell a changed implementation from
    the recorded one. A program with one is keyed on its input values: a
    compile in the same process on other values is verified, never a canary hit."""
    prog = _quant_prog()
    a, b2 = _quant_inputs(0), _quant_inputs(1)
    K.clear_memory_cache()
    cp = compile_program(prog, "cpu", "float32")
    cp(a)
    assert cp.compile_cache["keyed"] == "inputs" and cp.compile_cache["verify"] == "stored"
    cp = compile_program(prog, "cpu", "float32")             # the same process, other values
    outs = cp(b2)
    assert cp.compile_cache["keyed"] == "inputs" and cp.compile_cache["verify"] == "stored"
    assert CC.stats.hits == 0
    assert CC.tensor_digest(outs) == CC.tensor_digest(_unchecked(prog, b2))


def test_a_changed_quant_implementation_never_replays_a_stored_record(cache, monkeypatch):
    """Planted (05-39): after a record is stored, the Python side quantized linear (quant.native.run,
    outside the compiler, kernel and IR sources the record key hashes) is replaced by one that is 5%
    wrong whenever every scale is positive, as every real quantized weight's are. A compile in the
    same process on other values must verify and refuse it, never trust the record: the canary's made
    up scales in [-1, 1) never take the wrong branch, so its output bits were the recorded ones."""
    from truestar.quant import native as QN
    prog = _quant_prog()
    a, b2 = _quant_inputs(0), _quant_inputs(1)
    K.clear_memory_cache()
    compile_program(prog, "cpu", "float32")(a)
    real = QN.run

    def wrong(x, qw, *args, **kw):
        out = real(x, qw, *args, **kw)
        return out * 1.05 if bool((qw.scale > 0).all()) else out
    monkeypatch.setattr(QN, "run", wrong)
    cp = compile_program(prog, "cpu", "float32")
    from truestar.compiler.runtime import ProgramMismatchError
    with pytest.raises(ProgramMismatchError, match="quant_linear: relative error 0.05"):
        cp(b2)
    assert CC.stats.hits == 0


def test_a_dropped_program_is_freed_with_its_weights(cache, monkeypatch):
    """A12 leak check: compile_cache's hash memo held every compiled Program (and its weights) until
    65 had piled up, so a process that reloads a model kept one copy of the weights per reload.
    The memo now holds a weak reference: a dropped program and its compiled form are freed, and a
    live program still hits the memo (the hash is not computed again)."""
    import gc
    import weakref
    from truestar.ir import serialize
    prog, x = _program()
    cp = compile_program(prog, "cpu", "float32")
    cp([x])
    w = next(iter(prog.param_data.values()))
    refs = (weakref.ref(prog), weakref.ref(w))
    calls = []
    real = serialize.program_hash
    monkeypatch.setattr(serialize, "program_hash", lambda p: calls.append(1) or real(p))
    h = CC.program_hash(prog)
    assert CC.program_hash(prog) == h and calls == []        # memoized while the program lives
    del prog, cp, w
    gc.collect()
    assert [r() is None for r in refs] == [True, True]
    assert not any(hit[0]() is None for hit in CC._hash_memo.values())    # its entry went with it
