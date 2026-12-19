"""Weights read into the L2 cache ahead of the matrix product that needs them (CUDA).

A decode step at a small batch is a chain of matrix vector products, each limited by how fast its
weights stream from DRAM, with short stretches between them where DRAM sits mostly idle: a
Llama style layer at batch 8 runs the rotary steps, two KV cache writes, the attention over 1025
keys and its split merge between the q, k, v product and the output projection, about 45 us at
about 500 GB/s against the L40S's 720 (S4 gptfast B8, 2026-12-16). Here a plan names, for each
large weight product T whose stretch before it (the steps after the previous large weight product
P) holds at least WARM_MIN_STEPS steps, the weights of T; right after P is launched, a second
stream waits for P and reads those weights once (``ts_l2_warm``, loads with the evict last hint,
the values folded into a word no one reads), so T then finds most of them in L2.

The warm kernel only reads: every step launches the same kernel on the same operands as before,
in the same order on the main stream, so no output bit changes; only when DRAM moves the bytes
does. The main stream waits for the second stream at the end of the run (a CUDA graph recording
must join every stream it forked). A weight of more than WARM_L2_SHARE of the L2 cache is never
read ahead (it would push out what it was read for). WARM = False turns it off (to time against).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

WARM = True
WARM_MIN_STEPS = 3            # steps between the two products for the stretch to count
WARM_MIN_BYTES = 1 << 20      # a constant operand of at least this many bytes is a weight
WARM_L2_SHARE = 0.25          # at most this share of the L2 cache read ahead per stretch
WARM_PROGRAMS = 32            # programs of the warm kernel (a few SMs: the main kernels keep the rest)
WARM_BLOCK = 2048             # 32 bit words per program per iteration
CONTRACTIONS = frozenset({"linear", "matmul", "mm", "bmm", "addmm", "baddbmm", "einsum"})

_K: Dict[str, object] = {}
_SIDE: Dict[int, object] = {}
_SINK: Dict[int, torch.Tensor] = {}


def _kernel():
    k = _K.get("w")
    if k is not None:
        return k
    import triton
    import triton.language as tl

    @triton.jit
    def ts_l2_warm(pw, n, psink, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        npr = tl.num_programs(0)
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        for it in range(0, tl.cdiv(n, BLOCK * npr)):
            offs = (it * npr + pid).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            acc = acc ^ tl.load(pw + offs, mask=offs < n, other=0, eviction_policy="evict_last")
        tl.store(psink + pid, tl.sum(acc, axis=0))

    from .gather_native import _indexed
    _K["w"] = _indexed(ts_l2_warm)[0]
    return _K["w"]


def l2_bytes(device: torch.device) -> int:
    """The L2 cache size of ``device`` in bytes, 0 when torch does not report it."""
    try:
        return int(getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0) or 0)
    except Exception:   # noqa: BLE001
        return 0


def warm_plan(plan) -> Optional[Dict[int, List[torch.Tensor]]]:
    """{op position P: [weights of the next large product T]} for plan's plain step loop, or None."""
    if not WARM or plan.opts.torch_device.type != "cuda":
        return None
    from .runtime import KernelStep
    l2 = l2_bytes(plan.opts.torch_device)
    if l2 <= 0:
        return None
    big = []
    for i, (st, *_r) in enumerate(plan._ops):
        if not isinstance(st, KernelStep) or not any(n.op in CONTRACTIONS for n in st.nodes):
            continue
        ws, seen = [], set()
        for s in st.in_slots:
            t = plan.template[s] if isinstance(s, int) and 0 <= s < len(plan.template) else None
            if (isinstance(t, torch.Tensor) and t.is_cuda and t.is_contiguous() and t.nbytes >= WARM_MIN_BYTES
                    and t.data_ptr() not in seen):
                seen.add(t.data_ptr())
                ws.append(t)
        if ws:
            big.append((i, ws))
    out: Dict[int, List[torch.Tensor]] = {}
    for (p, _), (t, ws) in zip(big, big[1:]):
        if t - p - 1 >= WARM_MIN_STEPS and sum(w.nbytes for w in ws) <= WARM_L2_SHARE * l2:
            out.setdefault(p, []).extend(ws)
    return out or None


def _words(t: torch.Tensor) -> torch.Tensor:
    if t.nbytes % 4 == 0 and t.data_ptr() % 4 == 0:
        return t.reshape(-1).view(torch.uint8).view(torch.int32)
    return t.new_empty(0, dtype=torch.int32)      # a weight of an odd byte count is not read ahead


def launch(ws: List[torch.Tensor]):
    """Fork a second stream after the work queued so far on the current stream and read ``ws`` there.
    Returns that stream (the caller joins it before the run ends)."""
    import triton
    main = torch.cuda.current_stream()
    dev = main.device.index if main.device.index is not None else torch.cuda.current_device()
    side = _SIDE.get(dev)
    if side is None:
        side = _SIDE[dev] = torch.cuda.Stream(device=dev)
    sink = _SINK.get(dev)
    if sink is None:
        sink = _SINK[dev] = torch.zeros(WARM_PROGRAMS, dtype=torch.int32, device=f"cuda:{dev}")
    side.wait_stream(main)
    k = _kernel()
    with torch.cuda.stream(side):
        for w in ws:
            v = _words(w)
            if v.numel():
                k[(WARM_PROGRAMS,)](v, v.numel(), sink, BLOCK=WARM_BLOCK, num_warps=8, enable_fp_fusion=False)
    return side


def join(side) -> None:
    """Make the current stream wait for the warm reads queued on ``side`` (the stream launch() returned)."""
    torch.cuda.current_stream().wait_stream(side)
