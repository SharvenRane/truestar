"""The warm path's hashing and canary work, made cheaper without changing a digest:

* ir.serialize encodes tensors as views of their bytes and hashes several large ones on threads; the
  program hash and the file bytes are the ones the straightforward encoding gives;
* serialize.load reads the file into one buffer the tensors view (no copy per tensor), runs the file
  checksum on a thread, and still reports a damaged file as damaged before anything else;
* compile_cache.canary_inputs makes small canary tensors on the host and fingerprint sums small
  tensors on the host: the same values and the same fingerprint as the device arithmetic."""

import hashlib
import json

import pytest
import torch

from truestar import compile_cache as CC
from truestar import ir
from truestar.ir import serialize as S

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _big_program(seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1024),
                            torch.nn.Linear(1024, 300)).eval()
    x = torch.randn(4, 512)
    return ir.import_module(m, (x,), name="bighash"), x


def _reference_encoding(prog):
    """The encoding as it was written before: one copy and one sha256 per tensor, in order."""
    real = S._Encoder.tensor

    def copying(self, t, what):
        ref = real(self, t, what)
        raw = bytes(self.chunks[-1])
        ref["sha256"] = hashlib.sha256(raw).hexdigest()
        self._pending.pop()
        return ref
    S._Encoder.tensor = copying
    try:
        return S._encode(prog)
    finally:
        S._Encoder.tensor = real


def test_program_hash_and_bytes_are_unchanged():
    prog, _ = _big_program()
    pj, data, phash = S._encode(prog)
    rpj, rdata, rphash = _reference_encoding(prog)
    assert data == rdata and phash == rphash and S._canonical(pj) == S._canonical(rpj)
    assert S.program_hash(prog) == phash
    assert sum(len(t.reshape(-1).view(torch.uint8)) for t in prog.param_data.values()) >= S._PARALLEL_BYTES


def test_parallel_digests_match_serial():
    views = [memoryview(bytes([i]) * (1 << 21)) for i in range(5)]
    assert S._sha256_all(views) == [hashlib.sha256(v).hexdigest() for v in views]


def test_load_round_trip_and_tensors_share_one_writable_buffer(tmp_path):
    prog, x = _big_program()
    p = tmp_path / "m.tstar"
    S.save(prog, str(p))
    art = S.load(str(p))
    assert art.program_hash == S.program_hash(prog) == S.program_hash(art.program)
    for k, t in prog.param_data.items():
        u = art.program.param_data[k]
        assert torch.equal(t, u)
        u.add_(0)                       # writable, no warning about a read only buffer
    assert S.loads(p.read_bytes()).program_hash == art.program_hash


@pytest.mark.parametrize("where", ["data", "header", "digest"])
def test_a_damaged_file_still_says_it_is_damaged(tmp_path, where):
    prog, _ = _big_program()
    blob = bytearray(S.dumps(prog))
    hlen = S._PREFIX.unpack_from(blob, 0)[3]
    i = {"data": len(blob) - 1000, "header": S._PREFIX.size + hlen // 2, "digest": len(blob) - 3}[where]
    blob[i] ^= 0x41
    with pytest.raises(S.ArtifactError, match="corrupted"):
        S.loads(bytes(blob))
    p = tmp_path / "bad.tstar"
    p.write_bytes(bytes(blob))
    with pytest.raises(S.ArtifactError, match="corrupted"):
        S.load(str(p))


def test_a_resealed_file_with_another_program_hash_is_refused():
    """The checksum holds (recomputed) but the recorded program hash is another program's: refused."""
    prog, _ = _big_program()
    blob = S.dumps(prog)
    hlen = S._PREFIX.unpack_from(blob, 0)[3]
    head = json.loads(blob[S._PREFIX.size:S._PREFIX.size + hlen])
    other = "0" * 64
    new = blob[:S._PREFIX.size] + blob[S._PREFIX.size:S._PREFIX.size + hlen].replace(
        head["program_hash"].encode(), other.encode()) + blob[S._PREFIX.size + hlen:-32]
    new += hashlib.sha256(new).digest()
    with pytest.raises(S.ArtifactError, match="program hash"):
        S.loads(new)


def _device_pair(t):
    flat = t.detach().contiguous().reshape(-1)
    bits = flat.to(torch.uint8) if t.dtype == torch.bool else flat.view(
        {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.element_size()])
    b = bits.to(torch.int64)
    w = torch.arange(b.numel(), dtype=torch.int64, device=b.device)
    return [int((b * (2 * w + 1)).sum()), int((b * ((w * 40503) % 65536 * 2 + 1)).sum())]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64,
                                   torch.int64, torch.int32, torch.int8, torch.uint8, torch.bool])
def test_host_fingerprint_sums_are_the_torch_sums(dtype):
    g = torch.Generator().manual_seed(3)
    if dtype == torch.bool:
        t = torch.rand(1000, generator=g) > 0.5
    elif dtype.is_floating_point:
        t = (torch.randn(37, 29, generator=g) * 1e4).to(dtype)
    else:
        info = torch.iinfo(dtype)
        t = torch.randint(info.min, info.max, (1000,), generator=g, dtype=torch.int64).to(dtype)
    if dtype == torch.int64:
        t[0], t[1] = torch.iinfo(torch.int64).max, torch.iinfo(torch.int64).min     # sums that wrap
    assert CC._host_pair(t) == _device_pair(t)


@cuda
def test_host_canary_and_fingerprint_match_the_device_ones(monkeypatch):
    args = [torch.empty(64, 1024, device="cuda"), torch.empty(3, 5, device="cuda", dtype=torch.bfloat16),
            torch.empty(7, device="cuda", dtype=torch.float16)]
    host = CC.canary_inputs(args, ["f"] * 3, {})
    monkeypatch.setattr(CC, "_HOST_CANARY", -1)
    dev = CC.canary_inputs(args, ["f"] * 3, {})
    for a, b in zip(host, dev):
        assert a.device == b.device and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    fp_host = CC.fingerprint(dev)
    monkeypatch.setattr(CC, "_HOST_PRINT", -1)
    assert CC.fingerprint(dev) == fp_host


class _CountingSha:
    """hashlib stand in for serialize: counts the bytes every sha256 reads."""

    def __init__(self):
        import hashlib as real
        self.real, self.nbytes = real, 0

    def sha256(self, data=b""):
        outer = self
        h = self.real.sha256()

        class H:
            def update(self, d):
                outer.nbytes += len(d)
                h.update(d)

            def digest(self):
                return h.digest()

            def hexdigest(self):
                return h.hexdigest()
        w = H()
        if data:
            w.update(data)
        return w


def test_an_unchanged_checked_file_loads_without_hashing_it_again(tmp_path, monkeypatch):
    """A file checked in full leaves a stat memo; the next load of the unchanged file skips the
    file checksum and the program hash, with the same program and hash. A changed stat, a memo that
    does not match the file, an unsettled file or TRUESTAR_ARTIFACT_MEMO=0 hash in full."""
    import os
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("TRUESTAR_ARTIFACT_MEMO", raising=False)
    monkeypatch.delenv("TRUESTAR_COMPILE_CACHE", raising=False)
    monkeypatch.setattr(S, "_CHECK_SETTLE_NS", 0)
    prog, _ = _big_program()
    p = str(tmp_path / "p.tstar")
    S.save(prog, p)
    size = os.path.getsize(p)
    full = S.load(p)                                         # checked in full, memo written
    memos = list((tmp_path / "cache" / "artifacts").glob("*.txt"))
    assert len(memos) == 1

    def hashed(**env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        c = _CountingSha()
        monkeypatch.setattr(S, "hashlib", c)
        try:
            art = S.load(p)
        finally:
            monkeypatch.setattr(S, "hashlib", c.real)
        assert art.program_hash == full.program_hash
        assert [n for n, _ in art.program.param_data.items()] == [n for n, _ in full.program.param_data.items()]
        for n, t in art.program.param_data.items():
            assert torch.equal(t, full.program.param_data[n])
        return c.nbytes

    assert hashed() < 1024                                   # only the stat line
    memos[0].write_text("0" * 64 + " " + full.program_hash)  # a memo that is not this file's checksum
    assert hashed() >= size
    assert hashed() < 1024                                   # (rewritten by that full check)
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))  # a new stat
    assert hashed() >= size
    assert hashed(TRUESTAR_ARTIFACT_MEMO="0") >= size
    monkeypatch.delenv("TRUESTAR_ARTIFACT_MEMO")
    monkeypatch.setattr(S, "_CHECK_SETTLE_NS", 10 ** 18)     # every file counts as just changed
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 2000))
    assert hashed() >= size and hashed() >= size             # never memoized


def test_a_damaged_file_with_a_new_stat_is_still_refused(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(S, "_CHECK_SETTLE_NS", 0)
    prog, _ = _big_program()
    p = str(tmp_path / "p.tstar")
    S.save(prog, p)
    S.load(p)
    raw = bytearray(open(p, "rb").read())
    raw[len(raw) // 2] ^= 1
    st = os.stat(p)
    with open(p, "r+b") as f:                                 # an in place edit, same size
        f.write(raw)
    # (inside one timestamp tick the stat could stay the same: the 2 s settle rule keeps such a
    # file from ever being memoized; here the edit lands on a later time)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    with pytest.raises(S.ArtifactError, match="corrupted"):
        S.load(p)


def test_the_split_switch_reads_like_the_gemm_without_importing_lumen(monkeypatch):
    """The record flags read Lumen's small M split switch from the environment directly (Lumen's
    import is about 23 ms of a warm start); every value keys the same as the GEMM's own reader."""
    import subprocess
    import sys
    from truestar.lumen import gemm_f32
    from truestar.lumen.errors import Unsupported
    for v in (None, "on", "1", "off", "0", "", " ON ", "Off", "maybe"):
        if v is None:
            monkeypatch.delenv(gemm_f32.SPLIT_SMALL_SWITCH, raising=False)
        else:
            monkeypatch.setenv(gemm_f32.SPLIT_SMALL_SWITCH, v)
        try:
            want = gemm_f32.split_small_m_on()
        except Unsupported:
            want = True                                  # refused at the GEMM; keyed as on
        assert CC._split_small_m_on() is want, v
    code = ("import sys, truestar.compile_cache as CC; CC._split_small_m_on(); "
            "print(any(m == 'truestar.lumen' or m.startswith('truestar.lumen.') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out.splitlines()[-1] == "False"
