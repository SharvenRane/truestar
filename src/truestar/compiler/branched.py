"""Branched replay: a captured CUDA graph of one whole step rebuilt as a dependency graph.

A step captured from one stream is a chain: every kernel waits for the one before it, although
many of them touch disjoint memory (a weight gradient and the data gradient that read the same
incoming gradient; the update of one layer and the backward of the layer below; the 16 bit casts
of every weight at the start). This module records, while the step is captured, which memory every
plan step reads and writes, and then replaces the chain by the edges those accesses need:

* read after write, write after read and write after write on overlapping bytes become edges;
* two steps that only read the same bytes, or touch disjoint bytes, get no edge, so the graph
  runs them on parallel branches.

Every kernel computes exactly what it computes in the chain (the kernels are deterministic and the
memory each one reads holds the same bytes when it runs), so the step's results are the same bits;
``CompiledTrainStep`` still compares the first replay with a plain call bit for bit (TS780), and the
order only changes when each kernel starts.

What a plan step touches is read from the captured kernel nodes themselves: every pointer sized
word of a kernel's parameters that is a device address is an access. An address inside a value the
program holds (the step's env) is that value's whole storage; it is a write when the value is one
the step produced (a new or an in place output), else a read. An address inside a buffer allocated
during the step (a split workspace) is a write of that buffer. Any other device address is a write of
its whole allocation (cuMemGetAddressRange), and a host address is a write of one shared host
resource, so an access the planner cannot place exactly is ordered more strictly, never less.
A plan step with a node that is not a kernel (a copy, a memset), a kernel whose parameters cannot be
read, and every other node captured outside the plan's steps is a barrier: it waits for everything
before it and everything after it waits for it. The one exception is a plain copy node outside the
plan's steps (one contiguous run of bytes, no array, no pitch; ``copy_accesses``): it reads exactly
its source bytes and writes exactly its destination bytes, or the shared host resource when the
destination is host memory. Such copies end every step of a training step: the index check flags
copied to pinned host memory, and the held values copied back (train/compiled.py). As barriers they
kept the next step's first products from starting before the last step's tail had finished.

Driver entry points are called through ctypes on the CUDA driver library; nothing here launches work.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch

_LIB: List[ctypes.CDLL] = []

_KERNEL_NODE = 0
_MEMCPY_NODE = 1
_MEM_DEVICE = 2
_MEM_HOST = 1
_ATTR_MEMTYPE = 2
_INVALID_VALUE = 1

HOST_RANGE = (1, 2)     # the one resource every host address maps to


class BranchError(RuntimeError):
    """TS780: the captured training step cannot be read back as one chain of graph nodes, or a CUDA
    driver call on it failed; the step is not replayed from a graph."""

    code = "TS780"


def _lib() -> ctypes.CDLL:
    if not _LIB:
        name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        lib = ctypes.CDLL(name)
        vp, sz, u = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint
        sig = {
            "cuGraphGetNodes": (vp, ctypes.POINTER(vp), ctypes.POINTER(sz)),
            "cuGraphGetRootNodes": (vp, ctypes.POINTER(vp), ctypes.POINTER(sz)),
            "cuGraphNodeGetType": (vp, ctypes.POINTER(ctypes.c_int)),
            "cuGraphNodeGetDependentNodes": (vp, ctypes.POINTER(vp), ctypes.POINTER(sz)),
            "cuGraphGetEdges": (vp, ctypes.POINTER(vp), ctypes.POINTER(vp), ctypes.POINTER(sz)),
            "cuGraphRemoveDependencies": (vp, ctypes.POINTER(vp), ctypes.POINTER(vp), sz),
            "cuGraphAddDependencies": (vp, ctypes.POINTER(vp), ctypes.POINTER(vp), sz),
            "cuGraphKernelNodeGetParams_v2": (vp, vp),
            "cuGraphMemcpyNodeGetParams": (vp, vp),
            "cuFuncGetParamInfo": (vp, sz, ctypes.POINTER(sz), ctypes.POINTER(sz)),
            "cuKernelGetParamInfo": (vp, sz, ctypes.POINTER(sz), ctypes.POINTER(sz)),
            "cuPointerGetAttribute": (vp, ctypes.c_int, ctypes.c_uint64),
            "cuMemGetAddressRange_v2": (ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(sz), ctypes.c_uint64),
            "cuStreamGetCaptureInfo_v2": (vp, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
                                          ctypes.POINTER(vp), ctypes.POINTER(vp), ctypes.POINTER(sz)),
        }
        for n, args in sig.items():
            f = getattr(lib, n)
            f.argtypes = list(args)
            f.restype = ctypes.c_int
        del u
        _LIB.append(lib)
    return _LIB[0]


def _ok(r: int, what: str) -> None:
    if r != 0:
        raise BranchError(f"{what} failed with CUDA driver error {r}")


class _KParams(ctypes.Structure):
    _fields_ = [("func", ctypes.c_void_p), ("gx", ctypes.c_uint), ("gy", ctypes.c_uint), ("gz", ctypes.c_uint),
                ("bx", ctypes.c_uint), ("by", ctypes.c_uint), ("bz", ctypes.c_uint), ("smem", ctypes.c_uint),
                ("params", ctypes.POINTER(ctypes.c_void_p)), ("extra", ctypes.POINTER(ctypes.c_void_p)),
                ("kern", ctypes.c_void_p), ("ctx", ctypes.c_void_p)]


def capture_node_count(stream: Optional[int] = None) -> int:
    """Nodes in the graph the current stream is capturing (raises when it is not capturing)."""
    L = _lib()
    s = torch.cuda.current_stream().cuda_stream if stream is None else stream
    st, cid, g = ctypes.c_int(), ctypes.c_uint64(), ctypes.c_void_p()
    deps, nd = ctypes.c_void_p(), ctypes.c_size_t()
    _ok(L.cuStreamGetCaptureInfo_v2(ctypes.c_void_p(s), ctypes.byref(st), ctypes.byref(cid), ctypes.byref(g),
                                    ctypes.byref(deps), ctypes.byref(nd)), "cuStreamGetCaptureInfo")
    if st.value != 1:
        raise BranchError("the stream is not capturing")
    n = ctypes.c_size_t()
    _ok(L.cuGraphGetNodes(g, None, ctypes.byref(n)), "cuGraphGetNodes")
    return n.value


def chain_nodes(graph: int) -> List[int]:
    """The nodes of a graph captured from one stream, in capture order (it must be one chain)."""
    L = _lib()
    g = ctypes.c_void_p(graph)
    n = ctypes.c_size_t()
    _ok(L.cuGraphGetRootNodes(g, None, ctypes.byref(n)), "cuGraphGetRootNodes")
    if n.value != 1:
        raise BranchError(f"the captured step has {n.value} root nodes, not one chain")
    root = (ctypes.c_void_p * 1)()
    _ok(L.cuGraphGetRootNodes(g, root, ctypes.byref(n)), "cuGraphGetRootNodes")
    total = ctypes.c_size_t()
    _ok(L.cuGraphGetNodes(g, None, ctypes.byref(total)), "cuGraphGetNodes")
    out = [root[0]]
    buf = (ctypes.c_void_p * 2)()
    while True:
        k = ctypes.c_size_t(0)
        _ok(L.cuGraphNodeGetDependentNodes(ctypes.c_void_p(out[-1]), None, ctypes.byref(k)), "dependents")
        if k.value == 0:
            break
        if k.value != 1:
            raise BranchError("the captured step is not one chain")
        k = ctypes.c_size_t(1)
        _ok(L.cuGraphNodeGetDependentNodes(ctypes.c_void_p(out[-1]), buf, ctypes.byref(k)), "dependents")
        out.append(buf[0])
    if len(out) != total.value:
        raise BranchError(f"the chain has {len(out)} of the graph's {total.value} nodes")
    return out


def node_type(node: int) -> int:
    """The ``CUgraphNodeType`` of a CUDA graph node.

    Args:
        node: the node handle.

    Returns:
        The type.
    """
    t = ctypes.c_int()
    _ok(_lib().cuGraphNodeGetType(ctypes.c_void_p(node), ctypes.byref(t)), "cuGraphNodeGetType")
    return t.value


def kernel_words(node: int) -> Optional[List[int]]:
    """Every 8 byte aligned 64 bit word of a kernel node's parameters, or None when they cannot be
    read (no parameter table, or the driver cannot describe the function's parameters)."""
    L = _lib()
    p = _KParams()
    if L.cuGraphKernelNodeGetParams_v2(ctypes.c_void_p(node), ctypes.byref(p)) != 0 or not p.params:
        return None
    info, handle = (L.cuFuncGetParamInfo, p.func) if p.func else (L.cuKernelGetParamInfo, p.kern)
    if not handle:
        return None
    words: List[int] = []
    i = 0
    while True:
        off, size = ctypes.c_size_t(), ctypes.c_size_t()
        r = info(ctypes.c_void_p(handle), i, ctypes.byref(off), ctypes.byref(size))
        if r == _INVALID_VALUE:
            break
        if r != 0:
            return None
        addr = p.params[i]
        if not addr:
            return None
        n = size.value
        if n >= 8:
            raw = ctypes.string_at(addr, n)
            # words at 8 byte aligned offsets of the parameter (a struct's pointer members are aligned)
            start = (-off.value) % 8
            for o in range(start, n - 7, 8):
                words.append(int.from_bytes(raw[o:o + 8], "little"))
        i += 1
        if i > 4096:
            return None
    return words


def classify(addr: int) -> Optional[Tuple[int, int]]:
    """None for a word that is no device or host address; else the (start, end) range to order on:
    a device allocation's whole range, or HOST_RANGE for host memory."""
    if addr < 4096:
        return None
    L = _lib()
    mt = ctypes.c_uint()
    if L.cuPointerGetAttribute(ctypes.byref(mt), _ATTR_MEMTYPE, ctypes.c_uint64(addr)) != 0:
        return None
    if mt.value == _MEM_HOST:
        return HOST_RANGE
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    if L.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(addr)) != 0:
        return HOST_RANGE
    return (base.value, base.value + size.value)


class _Copy3D(ctypes.Structure):
    # CUDA_MEMCPY3D of the driver API (cuda.h), field for field
    _fields_ = [("srcXInBytes", ctypes.c_size_t), ("srcY", ctypes.c_size_t), ("srcZ", ctypes.c_size_t),
                ("srcLOD", ctypes.c_size_t), ("srcMemoryType", ctypes.c_int), ("srcHost", ctypes.c_void_p),
                ("srcDevice", ctypes.c_uint64), ("srcArray", ctypes.c_void_p), ("reserved0", ctypes.c_void_p),
                ("srcPitch", ctypes.c_size_t), ("srcHeight", ctypes.c_size_t),
                ("dstXInBytes", ctypes.c_size_t), ("dstY", ctypes.c_size_t), ("dstZ", ctypes.c_size_t),
                ("dstLOD", ctypes.c_size_t), ("dstMemoryType", ctypes.c_int), ("dstHost", ctypes.c_void_p),
                ("dstDevice", ctypes.c_uint64), ("dstArray", ctypes.c_void_p), ("reserved1", ctypes.c_void_p),
                ("dstPitch", ctypes.c_size_t), ("dstHeight", ctypes.c_size_t),
                ("WidthInBytes", ctypes.c_size_t), ("Height", ctypes.c_size_t), ("Depth", ctypes.c_size_t)]


_MT_HOST, _MT_DEVICE, _MT_UNIFIED = 1, 2, 4


def copy_accesses(node: int) -> Optional[List[Tuple[int, int, bool]]]:
    """The (start, end, write) ranges of a plain copy node: its source bytes read, its destination
    bytes written (HOST_RANGE written when the destination is host memory, HOST_RANGE read when the
    source is). None (a barrier) for any other node, a copy with an array, a pitch, a 2D or 3D
    extent or an offset, or one whose ends the driver cannot place."""
    if node_type(node) != _MEMCPY_NODE:
        return None
    p = _Copy3D()
    if _lib().cuGraphMemcpyNodeGetParams(ctypes.c_void_p(node), ctypes.byref(p)) != 0:
        return None
    n = p.WidthInBytes
    if n == 0 or p.Height > 1 or p.Depth > 1 or p.srcArray or p.dstArray \
            or p.srcXInBytes or p.srcY or p.srcZ or p.dstXInBytes or p.dstY or p.dstZ:
        return None
    out: List[Tuple[int, int, bool]] = []
    for kind, host, dev, write in ((p.srcMemoryType, p.srcHost, p.srcDevice, False),
                                   (p.dstMemoryType, p.dstHost, p.dstDevice, True)):
        addr = host if kind == _MT_HOST else dev if kind in (_MT_DEVICE, _MT_UNIFIED) else None
        if not addr:
            return None
        # the driver's own word on where the address lives (classify reads an address it cannot
        # range as host memory, which is the strict side for a kernel word but not for these exact
        # byte ranges)
        mt = ctypes.c_uint()
        if _lib().cuPointerGetAttribute(ctypes.byref(mt), _ATTR_MEMTYPE, ctypes.c_uint64(addr)) != 0:
            return None
        if mt.value == _MEM_HOST:
            out.append((HOST_RANGE[0], HOST_RANGE[1], write))
        elif mt.value == _MEM_DEVICE and classify(addr) not in (None, HOST_RANGE):
            out.append((addr, addr + n, write))
        else:
            return None
    return out


def edges(graph: int) -> Tuple[List[int], List[int]]:
    """Every edge of a CUDA graph.

    Args:
        graph: the graph handle.

    Returns:
        The pair (from nodes, to nodes).
    """
    L = _lib()
    g = ctypes.c_void_p(graph)
    n = ctypes.c_size_t()
    _ok(L.cuGraphGetEdges(g, None, None, ctypes.byref(n)), "cuGraphGetEdges")
    a, b = (ctypes.c_void_p * max(n.value, 1))(), (ctypes.c_void_p * max(n.value, 1))()
    _ok(L.cuGraphGetEdges(g, a, b, ctypes.byref(n)), "cuGraphGetEdges")
    return [a[i] for i in range(n.value)], [b[i] for i in range(n.value)]


def set_edges(graph: int, pairs: Sequence[Tuple[int, int]]) -> None:
    """Replace every edge of ``graph`` by ``pairs`` (from node, to node)."""
    L = _lib()
    g = ctypes.c_void_p(graph)
    fa, ta = edges(graph)
    if fa:
        A, B = (ctypes.c_void_p * len(fa))(*fa), (ctypes.c_void_p * len(ta))(*ta)
        _ok(L.cuGraphRemoveDependencies(g, A, B, len(fa)), "cuGraphRemoveDependencies")
    if pairs:
        A = (ctypes.c_void_p * len(pairs))(*[p[0] for p in pairs])
        B = (ctypes.c_void_p * len(pairs))(*[p[1] for p in pairs])
        _ok(L.cuGraphAddDependencies(g, A, B, len(pairs)), "cuGraphAddDependencies")


# ---------------------------------------------------------------- recording during capture

def _storage_range(t: torch.Tensor) -> Optional[Tuple[int, int]]:
    if not isinstance(t, torch.Tensor) or t.device.type != "cuda":
        return None
    try:
        s = t.untyped_storage()
    except Exception:  # noqa: BLE001
        return None
    p = s.data_ptr()
    n = s.nbytes()
    if p == 0 or n == 0:
        return None
    return (p, p + n)


class StepRecord:
    """The capture record of one step: its first and last graph node counts and the storage ranges of
    the values held, produced and allocated while it ran.

    Args:
        name: the step name.
        first: the node count when the step started.
    """
    __slots__ = ("name", "first", "last", "values", "outs", "temps", "parts")

    def __init__(self, name, first):
        self.name, self.first, self.last = name, first, first
        self.values: List[Tuple[int, int]] = []     # storage ranges of every value the env holds
        self.outs: List[Tuple[int, int]] = []       # storage ranges of the values this step produced
        self.temps: List[Tuple[int, int]] = []      # buffers allocated while the step ran
        # node ranges the step declared with what they read and write (``declare``):
        # (first, last, [(start, end, write)])
        self.parts: List[Tuple[int, int, List[Tuple[int, int, bool]]]] = []


class Recorder:
    """The plan's step timer while a step program is captured (compiler.profile._set_timer): for
    every plan step, the capture node range it added and the memory its values occupy."""

    def __init__(self):
        self.steps: List[StepRecord] = []
        self.rt = None
        self.last = None
        self._shadow: Dict[int, int] = {}      # env slot -> id of the tensor it held after the last step
        self._cur: Optional[StepRecord] = None
        self._empty = None
        self.failed: Optional[str] = None

    def start(self, plan, step):
        """Open the record of a step; a control flow step makes the recording fail.

        Args:
            plan: the plan the step belongs to.
            step: the step.
        """
        if step.kind in ("cond", "loop"):
            self.failed = self.failed or f"control flow step {step.name}"
            return
        self._cur = StepRecord(step.name, capture_node_count())

    def stop(self, plan, step, env):
        """Close the record of a step: the node count and the storage ranges of the values it produced.

        Args:
            plan: the plan the step belongs to.
            step: the step.
            env: the slot values after the step.
        """
        cur = self._cur
        if cur is None:
            return
        self._cur = None
        cur.last = capture_node_count()
        shadow = self._shadow
        for s, t in enumerate(env):
            if not isinstance(t, torch.Tensor):
                if s in shadow:
                    del shadow[s]
                continue
            r = _storage_range(t)
            if r is None:
                continue
            cur.values.append(r)
            if shadow.get(s) != id(t):
                cur.outs.append(r)
                shadow[s] = id(t)
        self.steps.append(cur)

    def new_call(self) -> None:
        """A new call of the step program starts (several steps recorded in one graph): its slots
        hold new values, so the slot history is cleared. A tensor of the last call may have died and
        its id been reused for this call's value in the same slot; that value would then not count as
        produced by the step that wrote it, and a write would be read as a read."""
        self._shadow.clear()

    def note_alloc(self, t) -> None:
        """Note a buffer allocated while the current step runs.

        Args:
            t: the tensor.
        """
        if self._cur is not None:
            r = _storage_range(t)
            if r is not None:
                self._cur.temps.append(r)


_ACTIVE: List[Recorder] = []     # the recorder of the capture in progress (``recording``)


class _Declared:
    """``declare``: the nodes captured inside form a unit of their own with the given accesses."""

    def __init__(self, reads, writes):
        self.reads, self.writes = reads, writes
        self.rec = _ACTIVE[-1] if _ACTIVE else None
        self.first = None

    def __enter__(self):
        if self.rec is not None and self.rec._cur is not None:
            self.first = capture_node_count()
        return self

    def __exit__(self, *exc):
        if self.first is None or exc[0] is not None or self.rec._cur is None:
            return False
        acc = []
        for ts, w in ((self.reads, False), (self.writes, True)):
            for t in ts:
                if t is None:
                    continue
                r = _storage_range(t)
                if r is None:
                    return False         # an operand not in device memory: nothing declared
                acc.append((r[0], r[1], w))
        self.rec._cur.parts.append((self.first, capture_node_count(), acc))
        return False


def declare(reads: Sequence, writes: Sequence) -> _Declared:
    """A context for a library step (a plan step that launches several kernels): the kernels
    launched inside it read ``reads`` and write ``writes`` (tensors; each counts as its whole
    storage) and nothing else, so while the step is captured for branched replay they form a unit
    of their own, apart from the step's other kernels: the linear cross entropy's weight gradient
    product then runs beside its data gradient product, which reads the same block gradient. A
    declaration is checked against the captured kernels (``plan_edges``): a kernel that touches a
    value of the step outside the declared ranges makes the part a plain piece of the step's chain
    again. Outside a branched capture it does nothing.

    Args:
        reads: the tensors the kernels inside read.
        writes: the tensors they write.

    Returns:
        The context.
    """
    return _Declared(list(reads), list(writes))


class _AllocSpy:
    """torch.empty wrapped while capturing, so a buffer a kernel step allocates for itself (a split
    workspace) is known exactly instead of as its whole allocation."""

    def __init__(self, rec: Recorder):
        self.rec = rec
        self.orig = None

    def __enter__(self):
        _ACTIVE.append(self.rec)
        self.orig = torch.empty
        orig, rec = self.orig, self.rec

        def empty(*a, **k):
            t = orig(*a, **k)
            rec.note_alloc(t)
            return t
        torch.empty = empty
        return self

    def __exit__(self, *exc):
        torch.empty = self.orig
        if _ACTIVE and _ACTIVE[-1] is self.rec:
            _ACTIVE.pop()
        return False


def recording(rec: Recorder) -> _AllocSpy:
    """A context that wraps ``torch.empty`` so a step's own allocations are noted by ``rec``.

    Args:
        rec: the recorder.

    Returns:
        The context.
    """
    return _AllocSpy(rec)


# ---------------------------------------------------------------- the dependency graph

def _find(ranges: Sequence[Tuple[int, int]], addr: int) -> Optional[Tuple[int, int]]:
    for r in ranges:
        if r[0] <= addr < r[1]:
            return r
    return None


def plan_edges(graph: int, rec: Recorder) -> Dict[str, object]:
    """Rebuild ``graph`` (captured from one stream while ``rec`` timed the plan's steps) as a
    dependency graph. Returns a summary: nodes, units, barriers, edges before and after, critical
    path length in nodes."""
    if rec.failed:
        raise BranchError(rec.failed)
    nodes = chain_nodes(graph)
    n = len(nodes)
    owner = [-1] * n
    for i, s in enumerate(rec.steps):
        if s.last < s.first or s.last > n:
            raise BranchError(f"step {s.name} node range {s.first}..{s.last} outside the {n} node graph")
        for j in range(s.first, s.last):
            if owner[j] != -1:
                raise BranchError("plan steps overlap in the capture")
            owner[j] = i
    # units: each plan step with nodes is one unit (a chain); every node outside a step is its own
    # barrier unit
    units: List[Tuple[List[int], Optional[List[Tuple[int, int, bool]]]]] = []
    j = 0
    while j < n:
        if owner[j] == -1:
            units.append(([j], copy_accesses(nodes[j])))
            j += 1
            continue
        s = rec.steps[owner[j]]
        for idx, acc in _step_units(s, nodes):
            units.append((idx, acc))
        j = s.last
    deps = unit_deps([acc for _, acc in units])
    pairs: List[Tuple[int, int]] = []
    for u, (idx, _) in enumerate(units):
        for a, b in zip(idx, idx[1:]):
            pairs.append((nodes[a], nodes[b]))
        for v in deps[u]:
            pairs.append((nodes[units[v][0][-1]], nodes[idx[0]]))
    before = n - 1
    set_edges(graph, pairs)
    depth = [0] * len(units)
    for u, (idx, _) in enumerate(units):
        depth[u] = len(idx) + max((depth[v] for v in deps[u]), default=0)
    return {"nodes": n, "units": len(units), "barriers": sum(1 for _, a in units if a is None),
            "edges_before": before, "edges_after": len(pairs), "critical_nodes": max(depth, default=0)}


def _step_units(s: StepRecord, nodes: Sequence[int]):
    """The units of one plan step: its whole node range with the accesses its kernels show
    (``_accesses``), or, when it declared parts (``declare``), each declared part with its declared
    accesses and every stretch between them as a unit of its own. A part whose kernels touch a
    value of the step outside its declared ranges is not taken: the step stays one unit."""
    whole = [(list(range(s.first, s.last)), None)]
    parts = sorted(p for p in s.parts if s.first <= p[0] < p[1] <= s.last)
    if not parts or any(a[1] > b[0] for a, b in zip(parts, parts[1:])):
        return [(idx, _accesses(s, [nodes[k] for k in idx])) for idx, _ in whole]
    out = []
    at = s.first
    for first, last, acc in parts:
        if not _declared_covers(s, [nodes[k] for k in range(first, last)], acc):
            return [(idx, _accesses(s, [nodes[k] for k in idx])) for idx, _ in whole]
        if first > at:
            idx = list(range(at, first))
            out.append((idx, _accesses(s, [nodes[k] for k in idx])))
        out.append((list(range(first, last)), acc))
        at = last
    if at < s.last:
        idx = list(range(at, s.last))
        out.append((idx, _accesses(s, [nodes[k] for k in idx])))
    return out


def _declared_covers(s: StepRecord, nodes: Sequence[int], acc) -> bool:
    """Every node is a kernel and every address it passes that lies in a value, an output or a
    buffer of the step, or in any device allocation, lies in a declared range."""
    for node in nodes:
        if node_type(node) != _KERNEL_NODE:
            return False
        words = kernel_words(node)
        if words is None:
            return False
        for w in words:
            if w < 4096 or any(a <= w < b for a, b, _ in acc):
                continue
            if _find(s.outs, w) or _find(s.temps, w) or _find(s.values, w) or classify(w) is not None:
                return False
    return True


def unit_deps(accs: Sequence[Optional[Sequence[Tuple[int, int, bool]]]]) -> List[List[int]]:
    """For units in capture order, each a list of (start, end, write) byte ranges or None (a
    barrier): the earlier units each one must wait for, transitively reduced (an edge implied by a
    path is left out).

    Two units conflict when they touch overlapping bytes and at least one of them writes them. A
    barrier waits for every unit since the last barrier and every later unit waits for it."""
    deps: List[set] = []
    last_barrier = -1
    since: List[int] = []        # units after the last barrier
    for u, acc in enumerate(accs):
        d = set()
        if acc is None:
            d.update(since)
            if last_barrier >= 0:
                d.add(last_barrier)
            last_barrier = u
            since = []
        else:
            if last_barrier >= 0:
                d.add(last_barrier)
            for v in since:
                if any((w1 or w2) and a1 < b2 and a2 < b1 for (a1, b1, w1) in acc for (a2, b2, w2) in accs[v]):
                    d.add(v)
            since.append(u)
        deps.append(d)
    # transitive reduction with reachability bit sets (units come in a topological order)
    reach: List[int] = []
    for u in range(len(accs)):
        r = 0
        for v in deps[u]:
            r |= reach[v] | (1 << v)
        reach.append(r)
    return [sorted(v for v in d if not any((reach[w] >> v) & 1 for w in d if w != v)) for d in deps]


def _accesses(s: StepRecord, nodes: Sequence[int]) -> Optional[List[Tuple[int, int, bool]]]:
    """(start, end, write) ranges of one plan step's kernel nodes, or None (a barrier)."""
    acc: Dict[Tuple[int, int], bool] = {}
    for node in nodes:
        if node_type(node) != _KERNEL_NODE:
            return None
        words = kernel_words(node)
        if words is None:
            return None
        for w in words:
            if w < 4096:
                continue
            r = _find(s.outs, w)
            if r is not None:
                acc[r] = True
                continue
            r = _find(s.temps, w)
            if r is not None:
                acc[r] = True
                continue
            r = _find(s.values, w)
            if r is not None:
                acc[r] = acc.get(r, False)
                continue
            r = classify(w)
            if r is not None:
                acc[r] = True
    return [(a, b, w) for (a, b), w in acc.items()]


def enabled() -> bool:
    """TRUESTAR_BRANCHED_REPLAY (default "1", on since 2026-12-06): rebuild a captured training step as a
    dependency graph; "0" records the plain chain."""
    return os.environ.get("TRUESTAR_BRANCHED_REPLAY", "1") not in ("0", "", "off")
