"""Program images (compiler/image.py): a verified call's launch list, binaries and the bytes of the buffers
that held values before the call, in one mapped file. A later process defers its plan build, and its
first call replays the image only when the record's check receipt stands, the image's binaries hash to
the receipt's and the replay gives the recorded bits; anything else builds the plan and goes the
ordinary way. Recording refuses programs whose launches it cannot describe or whose replay on
patterned scratch memory gives other bits."""

import json
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from truestar import compile_cache as CC
from truestar import ir
from truestar import kernel as K
from truestar.compiler import compile_program
from truestar.compiler import image as IM

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(16, 32), nn.Linear(32, 8)

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


class _Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return torch.relu(self.bn(self.c(x))).mean(dim=(2, 3))


def _program(kind="mlp", seed=0):
    torch.manual_seed(seed)
    if kind == "conv":
        m, x = _Conv().eval(), torch.randn(2, 3, 16, 16)
    else:
        m, x = _Net().eval(), torch.randn(4, 16)
    return ir.import_module(m, (x,), name="img" + kind), x


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRUESTAR_RECEIPT_KEY_FILE", str(tmp_path / "keys" / "receipt.key"))
    for k in ("TRUESTAR_COMPILE_CACHE", "TRUESTAR_VERIFY", "TRUESTAR_RECHECK", "TRUESTAR_IMAGES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TRUESTAR_IMAGE_RECORD", "now")   # recorded right after the call (exit: its own tests)
    IM._PENDING.clear()
    CC._seal_keys.clear()
    CC.forget_process()
    K.clear_memory_cache()
    CC.stats.reset()
    yield tmp_path / "cache"
    K.clear_memory_cache()
    CC._seal_keys.clear()


def _bits(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _fresh(prog, x, device="cuda", **kw):
    """A compile and first call as a new process would make them (memory caches and the record of
    what this process checked dropped; the disk cache stays)."""
    K.clear_memory_cache()
    CC.forget_process()
    cp = compile_program(prog, device, "float32", **kw)
    out = cp([x.to(device)])[0]
    return cp, out


# ----------------------------------------------------------------------------- CPU


def test_the_switch(monkeypatch):
    monkeypatch.delenv("TRUESTAR_IMAGES", raising=False)
    assert IM.enabled()
    for v in ("0", "off", "False", "no"):
        monkeypatch.setenv("TRUESTAR_IMAGES", v)
        assert not IM.enabled()


def test_merge_and_find():
    spans = IM._merge([(10, 20), (0, 5), (19, 30), (40, 41), (5, 6)])
    assert spans == [[0, 6], [10, 30], [40, 41]]
    assert IM._find(spans, 0) == 0 and IM._find(spans, 6) == -1 and IM._find(spans, 29) == 1
    assert IM._find(spans, 40) == 2 and IM._find(spans, 41) == -1 and IM._find(spans, -1) == -1


def test_a_cpu_program_never_defers_its_build(cache):
    prog, x = _program()
    for _ in range(2):
        cp, _ = _fresh(prog, x, "cpu")
        assert not cp.__dict__.get("_deferred") and "plan" in cp.__dict__
    assert not (cache / "images").exists()


def _fake_image():
    h = {"version": IM.IMAGE_VERSION, "key": "k" * 40, "keyed": "inputs", "kernels": ["a"], "inputs": [],
         "update": [], "outputs": [], "alias_out": [], "scratch": [], "scratch_total": 0,
         "consts": [[0, 5]], "const_total": 512, "launches": [], "step_errors": []}
    from truestar import _binsink
    data = b"\x7fELF fake cubin"
    return IM.Image(h, {"triton:" + _binsink.digest_of(data): data}, b"hello" + b"\0" * 507)


def test_the_file_round_trips_and_its_seal_holds(cache):
    img = _fake_image()
    p = IM.path_for("p" * 40, "k" * 40)
    img.save(p)
    got = IM.Image.load(p)
    assert got is not None and got.h["key"] == "k" * 40 and got.digests_hold()
    assert bytes(got._consts)[:5] == b"hello" and set(got.binaries) == set(img.binaries)


def test_an_edited_header_or_another_key_is_refused(cache, tmp_path, monkeypatch):
    p = IM.path_for("p" * 40, "k" * 40)
    _fake_image().save(p)
    raw = bytearray(p.read_bytes())
    i = raw.index(b'"keyed": "inputs"')
    raw[i + 11:i + 17] = b"INPUTS"
    p.write_bytes(bytes(raw))
    assert IM.Image.load(p) is None                     # the header no longer matches its seal
    _fake_image().save(p)
    monkeypatch.setenv("TRUESTAR_RECEIPT_KEY_FILE", str(tmp_path / "other" / "receipt.key"))
    CC._seal_keys.clear()
    assert IM.Image.load(p) is None                     # sealed with another machine's key
    p.write_bytes(b"not an image")
    assert IM.Image.load(p) is None


def test_an_edited_binary_fails_its_digest(cache):
    p = IM.path_for("p" * 40, "k" * 40)
    _fake_image().save(p)
    raw = bytearray(p.read_bytes())
    i = raw.index(b"fake cubin")
    raw[i] ^= 1
    p.write_bytes(bytes(raw))
    got = IM.Image.load(p)
    assert got is not None and not got.digests_hold()   # the seal covers the header, the digest the bytes


def test_triton_argument_kinds_come_from_the_kernel_signature():
    """Triton 3.9's launcher annotations keep their kind in C with no readable field, so the kinds
    are read from the compiled kernel's signature; tuples and tensor descriptors are never described."""
    from types import SimpleNamespace as NS

    class Ann:                                          # like PyKernelArg: no readable fields
        __slots__ = ()

    def kern(sig, tdm=None, n=None):
        run = NS(arg_annotations=[Ann() for _ in range(len(sig) if n is None else n)])
        return NS(src=NS(signature=sig), metadata=NS(tensordesc_meta=tdm), run=run)

    sig = {"x": "*fp32", "y": "*fp16", "n": "i32", "BLOCK": "constexpr", "s": "fp32"}
    assert IM._arg_kinds(kern(sig)) == ["kernel", "kernel", "kernel", "constexpr", "kernel"]
    assert IM._arg_kinds(kern({"t": ("*fp32", "i32"), "n": "i32"})) == ["tuple", "kernel"]
    assert IM._arg_kinds(kern({"d": "tensordesc<fp16[64, 64]>"})) is None
    assert IM._arg_kinds(kern(sig, tdm=[{"swizzle": 128}])) is None
    assert IM._arg_kinds(kern(sig, n=4)) is None        # the launcher annotated another signature
    assert IM._arg_kinds(NS(src=None, metadata=NS(), run=None)) is None


# ----------------------------------------------------------------------------- CUDA


@cuda
@pytest.mark.parametrize("kind", ["mlp", "conv"])
def test_a_new_process_replays_the_image_without_building_the_plan(cache, kind):
    prog, x = _program(kind)
    cp, out1 = _fresh(prog, x)
    assert cp.compile_cache["verify"] == "stored" and cp.compile_cache.get("image") == "stored", cp.compile_cache
    cp, out2 = _fresh(prog, x)
    assert cp.compile_cache["verify"] == "reused" and cp.compile_cache["code"] == "TS1356"
    assert cp.compile_cache.get("image") == "used" and "plan" not in cp.__dict__
    assert cp.verified and cp.end_to_end_device == "record" and cp.kernel_verify_seconds == 0.0
    assert _bits(out1) == _bits(out2)
    assert cp.report is not None and "plan" in cp.__dict__      # reading the report builds the plan
    cp, _ = _fresh(prog, x)
    assert cp.compile_cache.get("image") == "used" and "plan" not in cp.__dict__
    out3 = cp([x.cuda()])[0]                            # the second call builds the plan, runs as always
    assert _bits(out3) == _bits(out1) and "plan" in cp.__dict__ and cp.verified
    assert _bits(cp([x.cuda()])[0]) == _bits(out1)      # (the automatic graph from here)


@cuda
def test_without_an_image_the_ordinary_receipt_path_runs(cache, monkeypatch):
    prog, x = _program()
    monkeypatch.setenv("TRUESTAR_IMAGES", "0")
    cp, out1 = _fresh(prog, x)
    assert "image" not in cp.compile_cache and not (cache / "images").exists()
    monkeypatch.delenv("TRUESTAR_IMAGES")
    cp, out2 = _fresh(prog, x)              # no image directory: the plan is built, the receipt reused, the image written
    assert cp.compile_cache["verify"] == "reused" and cp.compile_cache.get("image") == "stored"
    cp, out3 = _fresh(prog, x)
    assert cp.compile_cache.get("image") == "used" and _bits(out1) == _bits(out2) == _bits(out3)


@cuda
def test_recheck_never_uses_the_image(cache, monkeypatch):
    prog, x = _program()
    _, out1 = _fresh(prog, x)
    monkeypatch.setenv("TRUESTAR_RECHECK", "1")
    cp, out2 = _fresh(prog, x)
    assert cp.compile_cache["verify"] == "rechecked" and cp.compile_cache.get("image") != "used"
    assert _bits(out1) == _bits(out2)


def _image_file(cache):
    files = list((cache / "images").rglob("*.tsimage"))
    assert len(files) == 1, files
    return files[0]


@cuda
def test_an_image_whose_binary_was_changed_is_not_used(cache):
    prog, x = _program()
    _, out1 = _fresh(prog, x)
    p = _image_file(cache)
    img = IM.Image.load(p)
    d = sorted(img.binaries)[0]
    o, n = img.h["binaries"][d]
    raw = bytearray(p.read_bytes())
    start = raw.index(bytes(img.binaries[d][:64]))
    raw[start + n - 1] ^= 1
    del img
    p.write_bytes(bytes(raw))
    cp, out2 = _fresh(prog, x)
    assert cp.compile_cache["verify"] == "reused" and cp.compile_cache.get("image") != "used"
    assert _bits(out1) == _bits(out2)


@cuda
def test_an_image_with_other_recorded_bits_is_not_accepted(cache):
    """A sealed image whose launches give other bits (a parameter edited and the header resealed):
    the replay does not reproduce the record, the ordinary path runs, and the caller gets the checked bits."""
    prog, x = _program()
    _, out1 = _fresh(prog, x)
    p = _image_file(cache)
    img = IM.Image.load(p)
    h = json.loads(json.dumps(img.h))
    bins = {d: bytes(b) for d, b in img.binaries.items()}
    consts = bytearray(img._consts)
    h.pop("binaries")
    del img
    # a weight's bytes edited (an exponent bit of every stored value flipped) and the image resealed:
    # every launch reads in bounds, only the bits differ (an edited size or stride could read out of
    # bounds, or touch a parameter the kernel never reads)
    assert consts, "the image stores the weights as const bytes"
    for i in range(3, len(consts), 4):
        consts[i] ^= 0x40
    edited = IM.Image(h, bins, bytes(consts))
    got = edited.run([x.cuda()], torch.device("cuda"))
    torch.cuda.synchronize()
    assert _bits(got[0]) != _bits(out1)                      # the edited image does give other bits
    edited.save(p)
    cp, out2 = _fresh(prog, x)
    assert cp.compile_cache.get("image") != "used" and _bits(out1) == _bits(out2)


@cuda
def test_a_program_with_torch_kernels_inside_its_steps_is_not_imaged(cache):
    """library=("conv2d",) runs the conv through cuDNN: launches the recorder never sees. The replay on
    patterned scratch differs, so no image is written; the program still caches its record."""
    prog, x = _program("conv")
    cp, _ = _fresh(prog, x, library=("conv2d",))
    assert cp.compile_cache["verify"] == "stored"
    assert str(cp.compile_cache.get("image", "")).startswith("not stored"), cp.compile_cache


@cuda
def test_an_update_in_place_program(cache):
    """A step that writes one of its inputs (update=, as a KV cache or a parameter): the image writes the
    caller's tensor exactly as the plan does."""
    b = ir.Builder("imgupd")
    s = b.input("s", torch.float32, (64,))
    g = b.input("g", torch.float32, (64,))
    y = b.op("add", s, b.op("mul", g, b.param("h", torch.full((64,), 0.5))))
    prog = b.build([y, b.op("tanh", y)])
    s0, g0 = torch.randn(64), torch.randn(64)

    def call():
        K.clear_memory_cache()
        CC.forget_process()
        cp = compile_program(prog, "cuda", "float32")
        st = s0.cuda()
        outs = cp([st, g0.cuda()], update={0: 0})
        return cp, st, outs
    cp1, st1, o1 = call()
    cp2, st2, o2 = call()
    assert o2[0] is st2 and _bits(st1) == _bits(st2) and _bits(o1[1]) == _bits(o2[1])
    if cp1.compile_cache.get("image") == "stored":
        assert cp2.compile_cache.get("image") == "used"


_CHILD = r"""
import hashlib, json, sys, torch
sys.path.insert(0, sys.argv[1])
import test_program_image as T
from truestar.compiler import compile_program
prog, x = T._program(sys.argv[2])
xs = [x.cuda()]
torch.cuda.synchronize()
cp = compile_program(prog, "cuda", "float32")
out = cp(xs)[0]
print(json.dumps({"verify": cp.compile_cache["verify"], "image": cp.compile_cache.get("image"),
                  "plan": "plan" in cp.__dict__,
                  "sha": hashlib.sha256(out.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}))
"""


def _child(cache, kind):
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache))
    env.pop("TRITON_CACHE_DIR", None)
    env.pop("TRUESTAR_IMAGE_RECORD", None)      # the default: recorded as the process ends
    p = subprocess.run([sys.executable, "-c", _CHILD, HERE, kind], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@cuda
@pytest.mark.parametrize("kind", ["mlp", "conv"])
def test_real_new_processes(cache, kind):
    a = _child(cache, kind)
    assert len(list((cache / "images").rglob("*.tsimage"))) == 1     # written as the first process ended
    b = _child(cache, kind)
    assert a["verify"] == "stored" and a["image"] == "at exit", a
    assert b["verify"] == "reused" and b["image"] == "used" and not b["plan"], b
    assert a["sha"] == b["sha"]


@cuda
def test_the_recording_waits_for_the_exit_off_the_first_call(cache, monkeypatch):
    """By default the first call only queues the recording (copies of its inputs); the exit hook
    (flush_pending) writes the image, and the next process maps it. A full queue records its oldest."""
    monkeypatch.setenv("TRUESTAR_IMAGE_RECORD", "exit")
    prog, x = _program()
    cp, out1 = _fresh(prog, x)
    assert cp.compile_cache.get("image") == "at exit" and len(IM._PENDING) == 1
    assert not list((cache / "images").rglob("*.tsimage"))           # nothing on the first call's clock
    assert IM.flush_pending() == [None] and not IM._PENDING
    _image_file(cache)
    cp, out2 = _fresh(prog, x)
    assert cp.compile_cache.get("image") == "used" and _bits(out1) == _bits(out2)
    monkeypatch.setattr(IM, "_PENDING_MAX", 1)
    calls = []
    monkeypatch.setattr(IM, "record", lambda *a: calls.append(a[4]) or None)
    IM.defer_record(cp, [x], {}, None, "k1", [], [], "signature")
    IM.defer_record(cp, [x], {}, None, "k2", [], [], "signature")
    assert calls == ["k1"] and [p[4] for p in IM._PENDING] == ["k2"]
    IM._PENDING.clear()


class _Cache(nn.Module):
    """A decode step's KV write: index_copy at the input position, then a read of the cache."""

    def __init__(self):
        super().__init__()
        self.k = nn.Linear(16, 16, bias=False)

    def forward(self, x, pos, kc):
        kc = kc.index_copy(1, pos, self.k(x).unsqueeze(1))
        return torch.tanh(kc).sum(dim=1), kc


def _cache_case(p=5):
    torch.manual_seed(2)
    m = _Cache().eval()
    x, kc = torch.randn(2, 16), torch.randn(2, 8, 16)
    prog = ir.import_module(m, (x, torch.tensor([p]), kc), name="imgkv")
    return prog, x, kc


@cuda
def test_a_kv_cache_write_with_its_index_check(cache):
    """index_copy runs its own check kernel into a verdict byte; the image reads the verdict after the
    replay. A first call on a bad position goes the plan's way: its bounds error, the cache as it was."""
    from truestar.compiler.checks import SentinelError
    prog, x, kc = _cache_case()

    def call(p):
        K.clear_memory_cache()
        CC.forget_process()
        cp = compile_program(prog, "cuda", "float32")
        st = kc.cuda()
        outs = cp([x.cuda(), torch.tensor([p]).cuda(), st], update={2: 1})
        return cp, st, outs
    cp1, st1, o1 = call(5)
    cp2, st2, o2 = call(5)
    assert _bits(st1) == _bits(st2) and _bits(o1[0]) == _bits(o2[0])
    if cp1.compile_cache.get("image") != "stored":
        pytest.skip(f"no image for this program: {cp1.compile_cache.get('image')}")
    assert cp2.compile_cache.get("image") == "used" and "plan" not in cp2.__dict__
    K.clear_memory_cache()
    CC.forget_process()
    cp3 = compile_program(prog, "cuda", "float32")
    st = kc.cuda()
    before = _bits(st)
    with pytest.raises(SentinelError):
        cp3([x.cuda(), torch.tensor([99]).cuda(), st], update={2: 1})
    assert _bits(st) == before
    st = kc.cuda()
    outs = cp2([x.cuda(), torch.tensor([3]).cuda(), st], update={2: 1})      # another position, same image
    K.clear_memory_cache()
    ref = compile_program(prog, "cuda", "float32", verify="off")
    st_r = kc.cuda()
    want = ref([x.cuda(), torch.tensor([3]).cuda(), st_r], update={2: 1})
    assert _bits(st) == _bits(st_r) and _bits(outs[0]) == _bits(want[0])
