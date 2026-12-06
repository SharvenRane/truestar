"""The one pass linear attention forward with the key width in two halves (triton_kernels.ksplit).

At key width 128 the strict float32 kernel held the whole [BK, BV] state and the [C, BK] q and k tiles of its
FMA dots at once and spilled registers. ``_la_fwd_split`` keeps the state as two register halves and forms
every product over the key width as the second half's dot accumulated onto the first half's. The FMA dot sums
its terms in key order starting from its accumulator, so the sums are the unsplit dot's term for term and the
results keep their bits. These tests prove that in raw bits against the unsplit kernel (KSPLIT = False, the
binary every call ran before) across rules, decay kinds, dtypes, key and value widths, chunk sizes, lengths,
initial states and the anchored decode; and that the split binary spills fewer registers (ptxas counts as
loaded by the driver, a compile property, no timing).
"""

import pytest
import torch

from truestar.linattn import anchored as AN
from truestar.linattn import linear_attention
from truestar.linattn import triton_kernels as TK

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and TK.available()), reason="needs CUDA and Triton")


def same(a, b):
    iv = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}[a.dtype]
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))


def _inputs(B, T, H, dk, dv, rule, decay, dtype, seed):
    g = torch.Generator().manual_seed(seed)

    def r(*s):
        return torch.randn(*s, generator=g, dtype=torch.float64)
    q, k, v = r(B, T, H, dk) * 0.2, r(B, T, H, dk), r(B, T, H, dv)
    if rule == "delta":
        k = k / k.norm(dim=-1, keepdim=True)
    gg = None if decay == "none" else -torch.rand(B, T, H, generator=g, dtype=torch.float64) * 0.5 - 0.01
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64) if rule == "delta" else None
    s0 = r(B, H, dk, dv).float().cuda() * 0.1
    return [None if x is None else x.to("cuda", dtype) for x in (q, k, v, gg, beta)], s0


def _both(fn):
    """fn() with the split kernel and with the unsplit one (KSPLIT off)."""
    saved = TK.KSPLIT
    try:
        TK.KSPLIT = True
        a = fn()
        TK.KSPLIT = False
        b = fn()
    finally:
        TK.KSPLIT = saved
    return a, b


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rule,decay", [("add", "scalar"), ("delta", "scalar"), ("add", "none"), ("delta", "none")])
@pytest.mark.parametrize("dk,dv", [(128, 128), (128, 64), (96, 40), (128, 8)])
@pytest.mark.parametrize("T,chunk,state", [(1, None, True), (16, None, False), (37, None, True), (300, None, False),
                                           (200, 64, True)])
def test_split_kernel_gives_the_unsplit_bits(dtype, rule, decay, dk, dv, T, chunk, state):
    assert TK.ksplit(TK._pow2(dk), False, False)
    (q, k, v, g, beta), s0 = _inputs(2, T, 3, dk, dv, rule, decay, dtype, seed=T + dk + dv)

    def run():
        return linear_attention(q, k, v, g, beta, rule=rule, scale=0.3, initial_state=s0 if state else None,
                                chunk=chunk, deterministic=chunk is None, impl="triton", passes=1,
                                output_final_state=True, decode="trainer")
    (o1, s1), (o2, s2) = _both(run)
    assert same(o1, o2) and same(s1, s2)


@pytest.mark.parametrize("rule,decay", [("add", "scalar"), ("delta", "scalar")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_split_anchored_decode_gives_the_unsplit_bits_and_the_whole_call(rule, decay, dtype):
    """Token by token anchored pieces at key width 128: the split kernel's outputs equal the unsplit
    kernel's and the split whole sequence call's, bit for bit."""
    (q, k, v, g, beta), _ = _inputs(2, 35, 2, 128, 128, rule, decay, dtype, seed=7)
    C, TW = AN.tail_shape(128, 128)

    def pieces():
        sb = torch.zeros(2, 2, 128, 128, device="cuda")
        tail = torch.zeros(2, 2, C, TW, device="cuda")
        n = torch.zeros(2, dtype=torch.int32, device="cuda")
        outs, a = [], 0
        for p in (5, 1, 1, 12, 1, 15):
            sl = [None if x is None else x[:, a:a + p] for x in (q, k, v, g, beta)]
            o, sb, tail, n = AN.anchored_call(*sl, sb, tail, n, rule=rule, scale=0.3, deterministic=True)
            outs.append(o)
            a += p
        return torch.cat(outs, 1), sb, tail
    (o1, sb1, t1), (o2, sb2, t2) = _both(pieces)
    assert same(o1, o2) and same(sb1, sb2) and same(t1, t2)
    whole = linear_attention(q, k, v, g, beta, rule=rule, scale=0.3, deterministic=True, impl="triton", passes=1)
    assert same(o1, whole)


def test_split_is_only_taken_where_it_keeps_the_bits():
    assert TK.ksplit(128, False, False)
    assert not TK.ksplit(256, False, False)         # its split binary needs more shared memory than a block has
    assert not TK.ksplit(64, False, False)          # no spills at 64: the unsplit kernel stays
    assert not TK.ksplit(128, True, False)          # a per key channel decay: its running sums are [C, BK] tiles
    assert not TK.ksplit(128, False, True)          # TF32 dots


def _compiled(split, rule):
    """(registers, spilled) per thread of the compiled one pass forward for (2, 64, 4, 128, 128) float32,
    strict, with or without the split."""
    (q, k, v, g, beta), _ = _inputs(2, 64, 4, 128, 128, rule, "scalar", torch.float32, seed=1)
    saved = TK.KSPLIT
    try:
        TK.KSPLIT = split
        linear_attention(q, k, v, g, beta, rule=rule, scale=0.3, deterministic=True, impl="triton", passes=1)
        ck = TK.LAST_FWD[0]
    finally:
        TK.KSPLIT = saved
    ck._init_handles()
    return ck.n_regs, ck.n_spills


@pytest.mark.parametrize("rule", ["add", "delta"])
def test_split_kernel_spills_less_than_the_unsplit_one_at_key_width_128(rule):
    """Registers and spills of the strict float32 forward at dk = dv = 128 as ptxas reports them (loaded
    binary metadata): the split binary must spill less than the unsplit one."""
    base = _compiled(False, rule)
    split = _compiled(True, rule)
    print(f"rule {rule}: unsplit registers {base[0]} spilled {base[1]}, split registers {split[0]} spilled {split[1]}")
    assert base[1] > 0, "the unsplit kernel no longer spills here: the split has nothing to fix"
    assert split[1] < base[1]
