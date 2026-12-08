"""A replica fingerprint computed where the tensors live: integer arithmetic, the same bits on every device.

The replica check of exact data parallel training (exact_dp.py, TS1947) asks one question each checking
step: do all ranks hold the same parameter and buffer bytes? A sha256 answers it, but on a GPU it first
copies every byte to the host and then hashes on one CPU core: 245 ms per step for 135 MB on A10G (box P,
DONE_R9_P.md), more than the training step. This fingerprint answers it on the device.

Definition. Every tensor's bytes are read as little endian 32 bit words ``w_i`` (the tail padded with
zero bytes). Word i of tensor j gets, in each of two lanes L, the odd 64 bit weight

    a = (i + salt_L(j)) * K1            (mod 2**64)
    m = ((a ^ (a >> 29)) * K2_L) | 1    (mod 2**64, logical shift)

and the lane is ``S_L = sum over j and i of w_i * m`` (mod 2**64). ``salt_L(j)`` comes from a sha256 of
tensor j's position, name, dtype and shape, so a renamed or reshaped tensor gives another fingerprint.
The digest is the first 16 bytes of sha256(metadata of every tensor, S_0, S_1), as 32 hex digits.

Why the bits do not depend on the device or the schedule. Every step is int64 arithmetic modulo 2**64:
products and sums wrap the same way on every device, and a sum of integers modulo 2**64 is the same in
any order and any split. The Triton kernel adds per program partial sums with atomics in whatever order
the programs finish, and gets the torch reference's lanes exactly (tests/test_fingerprint_replica.py
checks both against Python integers).

What it detects. A difference in one word changes each lane by ``d * m`` with ``0 < |d| < 2**32`` and m
odd, never 0 modulo 2**64, so every one word difference is caught. For differences in many words the
weights act as pseudo random multipliers and a miss needs both lanes to cancel; it is a check against
replicas that drifted apart (a kernel or a library that is not deterministic, a bit flip), not against
an adversary, which is what sha256 stays available for (``replica_check="sha256"``).

Written for Truestar from the definition above; no code from another project is used.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any, Dict, List, Sequence, Tuple

import torch

_M64 = (1 << 64) - 1
K1 = 0x9E3779B97F4A7C15
K2 = (0xBF58476D1CE4E5B9, 0x94D049BB133111EB)
_SHIFT = 29
_CHUNK = 1 << 22          # words per torch step (bounds the int64 temporaries to a few times 32 MB)
_K: Dict[str, Any] = {}


def _signed(x: int) -> int:
    """The int64 with the bits of the unsigned 64 bit integer ``x``."""
    x &= _M64
    return x - (1 << 64) if x >> 63 else x


def words(t: torch.Tensor) -> torch.Tensor:
    """The bytes of ``t`` (contiguous, row major) as int32 words, zero padded to a multiple of 4 bytes."""
    b = t.detach().contiguous().reshape(-1).view(torch.uint8)
    pad = (-b.numel()) % 4
    if pad:
        b = torch.cat([b, b.new_zeros(pad)])
    return b.view(torch.int32)


def salts(index: int, name: str, t: torch.Tensor) -> Tuple[int, int]:
    """The two lane salts of tensor ``index`` (a function of its position, name, dtype and shape)."""
    h = hashlib.sha256(f"truestar.fingerprint/1|{index}|{name}|{t.dtype}|{tuple(t.shape)}".encode()).digest()
    return struct.unpack("<QQ", h[:16])


def lanes_reference(w: Sequence[int], s0: int, s1: int) -> Tuple[int, int]:
    """The two lane sums of one tensor's words in Python integers (the definition; slow)."""
    out = []
    for L, s in enumerate((s0, s1)):
        acc = 0
        for i, word in enumerate(w):
            a = ((i + s) * K1) & _M64
            m = (((a ^ (a >> _SHIFT)) * K2[L]) & _M64) | 1
            acc = (acc + (word & 0xFFFFFFFF) * m) & _M64
        out.append(acc)
    return out[0], out[1]


def _lanes_torch(w: torch.Tensor, s0: int, s1: int) -> torch.Tensor:
    """The two lane sums of one tensor's words, int64 [2], with torch int64 ops (any device)."""
    out = torch.zeros(2, dtype=torch.int64, device=w.device)
    n = w.numel()
    low35 = (1 << (64 - _SHIFT)) - 1
    k1 = _signed(K1)
    for lo in range(0, n, _CHUNK):
        hi = min(n, lo + _CHUNK)
        x = w[lo:hi].to(torch.int64) & 0xFFFFFFFF
        i = torch.arange(lo, hi, dtype=torch.int64, device=w.device)
        for L, s in enumerate((s0, s1)):
            a = (i + _signed(s)) * k1
            m = ((a ^ ((a >> _SHIFT) & low35)) * _signed(K2[L])) | 1
            out[L] += (x * m).sum()
    return out


def _build() -> None:
    import triton
    import triton.language as tl

    @triton.jit
    def _fp_lanes(w_ptr, out_ptr, n, s0, s1, k1, k2a, k2b, BS: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BS + tl.arange(0, BS)
        mask = offs < n
        x = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.int64) & 0xFFFFFFFF
        low35 = (1 << 35) - 1
        a = (offs + s0) * k1
        m = ((a ^ ((a >> 29) & low35)) * k2a) | 1
        tl.atomic_add(out_ptr, tl.sum(tl.where(mask, x * m, 0), axis=0))
        a = (offs + s1) * k1
        m = ((a ^ ((a >> 29) & low35)) * k2b) | 1
        tl.atomic_add(out_ptr + 1, tl.sum(tl.where(mask, x * m, 0), axis=0))

    _K["lanes"] = _fp_lanes


def triton_ready(device: torch.device, interpret: bool = False) -> bool:
    """True when the Triton kernel can run on ``device`` (CUDA, or the CPU under TRITON_INTERPRET)."""
    if device.type != "cuda" and not interpret:
        return False
    if "ok" not in _K:
        try:
            _build()
            _K["ok"] = True
        except Exception:  # noqa: BLE001, no Triton: the torch path gives the same lanes
            _K["ok"] = False
    return _K["ok"]


def _lanes_triton(w: torch.Tensor, s0: int, s1: int, out: torch.Tensor) -> None:
    n = w.numel()
    if n == 0:
        return
    bs = 4096
    _K["lanes"][(-(-n // bs),)](w, out, n, _signed(s0), _signed(s1), _signed(K1), _signed(K2[0]),
                                _signed(K2[1]), BS=bs, enable_fp_fusion=False)


def lanes(w: torch.Tensor, s0: int, s1: int, use_triton: "bool | None" = None) -> torch.Tensor:
    """The two lane sums (int64 [2], on ``w``'s device) of one tensor's words."""
    if use_triton is None:
        use_triton = triton_ready(w.device)
    if use_triton:
        out = torch.zeros(2, dtype=torch.int64, device=w.device)
        _lanes_triton(w, s0, s1, out)
        return out
    return _lanes_torch(w, s0, s1)


def fingerprint(named: Sequence[Tuple[str, torch.Tensor]], use_triton: "bool | None" = None) -> str:
    """The 32 hex digit fingerprint of the named tensors, in order (module docstring)."""
    meta = hashlib.sha256(b"truestar.fingerprint/1")
    totals: Dict[torch.device, torch.Tensor] = {}
    for j, (name, t) in enumerate(named):
        s0, s1 = salts(j, name, t)
        meta.update(f"{j}|{name}|{t.dtype}|{tuple(t.shape)}\n".encode())
        if t.numel() == 0:
            continue
        lv = lanes(words(t), s0, s1, use_triton)
        if t.device in totals:
            totals[t.device] += lv           # int64 addition wraps: the same in any order
        else:
            totals[t.device] = lv
    acc = [0, 0]
    for v in totals.values():                # one copy to the host per device
        a, b = (int(x) & _M64 for x in v.cpu().tolist())
        acc = [(acc[0] + a) & _M64, (acc[1] + b) & _M64]
    meta.update(struct.pack("<QQ", *acc))
    return meta.hexdigest()[:32]


def state_fingerprint(model: torch.nn.Module, use_triton: "bool | None" = None) -> str:
    """The fingerprint of every parameter and buffer of ``model`` (its ``state_dict`` order)."""
    return fingerprint(list(model.state_dict().items()), use_triton)


def tensors_fingerprint(tensors: List[torch.Tensor], use_triton: "bool | None" = None) -> str:
    """The fingerprint of unnamed tensors (their position names them)."""
    return fingerprint([(str(i), t) for i, t in enumerate(tensors)], use_triton)
