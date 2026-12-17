"""Traces, Merkle commitments, the bisection game and the one op CPU rerun (see the package docstring).

Trace of a program run: for op i, ``in_hashes`` (sha256 of each input tensor's bytes, dtype and
shape) and ``out_hash``; the leaf is chained, ``leaf_i = H(leaf_{i-1} | i | op name | in_hashes |
out_hash)``, so two traces that differ at some op differ at every later leaf, and the first
difference can be found by bisection. The leaves are committed with a Merkle root, so every leaf a
party reveals during the game is checked against the root it committed to before the game.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

SAME_BITS = dict(deterministic=True, math="round_once", order_free=True)


def tensor_hash(t: torch.Tensor) -> str:
    """sha256 over dtype, shape and bytes."""
    t = t.detach().contiguous().cpu()
    h = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
    if t.numel():
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _h(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


@dataclass
class Op:
    """One op: a Truestar kernel (``kernel`` IR), the names of the values it reads (program inputs
    or earlier ops' outputs, in the kernel's input order) and the name of the value it writes.

    Args:
        name: the op's name, part of every leaf hash.
        kernel: the Truestar kernel IR (a fused kernel from ``truestar.kernel.graph.Graph.fuse``).
        reads: the names of the values passed to the kernel's inputs, in order.
        writes: the name of the value its first output is stored as.
        exact: None for a kernel in the same bits set; {"kind": "matmul", "tf32": bool} for a matrix
            product that runs as exact tensor core blocks on a GPU and as their NumPy twin on a CPU.
    """

    name: str
    kernel: Any
    reads: Tuple[str, ...]
    writes: str
    exact: Optional[Dict[str, Any]] = None


@dataclass
class Program:
    """A chain of ops over named values; ``inputs`` are the committed program inputs.

    Args:
        ops: the ops, run in order.
        inputs: the names of the program inputs.
    """

    ops: List[Op]
    inputs: Tuple[str, ...]


def demo_program(width: int = 1000) -> Program:
    """x -> a = x sigmoid(x) -> p = softmax(a) -> m = p x -> s = row sums of m (four Truestar
    kernels, every one in the CPU backend's same bits set).

    Args:
        width: the last dimension of every float32 tensor; the first is the symbol M.
    """
    from ..kernel.graph import Graph
    from ..kernel.ir import sym

    def one(fn, names):
        g = Graph()
        ins = [g.input(n, (sym("M"), width), "float32") for n in names]
        (_, k), = g.fuse({"y": fn(g, *ins)})
        return k
    ops = [Op("silu", one(lambda g, x: x * g.sigmoid(x), ["x"]), ("x",), "a"),
           Op("softmax", one(lambda g, a: g.softmax(a), ["a"]), ("a",), "p"),
           Op("mul", one(lambda g, p, x: p * x, ["p", "x"]), ("p", "x"), "m"),
           Op("rowsum", one(lambda g, m: g.sum(m, 1), ["m"]), ("m",), "s")]
    return Program(ops, ("x",))


_COMPILED: Dict[Tuple[int, str], Tuple[Any, Callable]] = {}


def run_op(op: Op, args: Sequence[torch.Tensor], device: str) -> torch.Tensor:
    """Run one op in same bits mode on ``device`` ("cpu" or "cuda[:i]").

    The compiled kernel is cached per kernel and backend. An op with ``exact`` set (a matrix product)
    runs as exact tensor core blocks on a GPU (``portable_tensor_cores``, sm_80 and newer, else
    PortableTensorCoreError TS1331) and as ``kernel.tcexact.emulate_matmul`` on a CPU: the same bits.

    Args:
        op: the op.
        args: the input tensors in ``op.reads`` order; each is moved to ``device``.
        device: a device string starting with "cpu", else the CUDA backend is used.

    Returns:
        The op's output tensor, on ``device``.
    """
    from ..kernel import compile as kcompile
    backend = "cpu" if device.startswith("cpu") else "cuda"
    if op.exact is not None and backend == "cpu":
        return canonical_nan(_matmul_twin(op, args))
    key = (id(op.kernel), backend)
    hit = _COMPILED.get(key)
    if hit is None or hit[0] is not op.kernel:  # the cache holds the kernel: an id is never reused stale
        mode = (dict(deterministic=True, portable_tensor_cores=True, allow_tf32=bool(op.exact["tf32"]))
                if op.exact is not None else SAME_BITS)
        hit = (op.kernel, kcompile(op.kernel, backend, tune=False, **mode))
        _COMPILED[key] = hit
    fn = hit[1]
    names = [b.name for b in op.kernel.inputs]
    y = fn(**{n: a.to(device) for n, a in zip(names, args)})
    if isinstance(y, dict):
        y = y[op.kernel.outputs[0].name]
    return canonical_nan(y) if op.exact is not None else y


_CANON_NAN = {torch.float32: 0x7FC00000, torch.float16: 0x7E00, torch.bfloat16: 0x7FC0}


def canonical_nan(y: torch.Tensor) -> torch.Tensor:
    """y with every NaN set to its format's canonical quiet NaN (0x7FC00000, 0x7E00, 0x7FC0), as every
    Truestar elementwise kernel writes NaN (docs/ROUND_ONCE.md). An exact product's NaN bits differ
    otherwise: measured on an L4, the GPU block kernel writes 0x7FFF and the NumPy twin 0x7E00
    (float16) or 0xFFFF (bfloat16) for the same NaN elements.

    Args:
        y: a float32, float16 or bfloat16 tensor.
    """
    nan = torch.isnan(y)
    if not bool(nan.any()):
        return y
    itype = torch.int32 if y.dtype == torch.float32 else torch.int16
    bits = torch.tensor(_CANON_NAN[y.dtype], dtype=torch.int64).to(itype)
    return torch.where(nan, bits.to(y.device), y.view(itype)).view(y.dtype)


def _matmul_twin(op: Op, args: Sequence[torch.Tensor]) -> torch.Tensor:
    """The CPU side of an exact matrix product: the NumPy twin of the GPU blocks, rounded once to the
    operand dtype."""
    from ..kernel import tcexact

    if op.exact.get("kind") != "matmul":
        raise ValueError(f"[TS2601] op {op.name}: unknown exact kind {op.exact.get('kind')!r}")
    a, b = (t.detach().cpu() for t in args)
    y = tcexact.emulate_matmul(a.float().numpy(), b.float().numpy(), tcexact.PORTABLE_BK, bool(op.exact["tf32"]))
    return torch.from_numpy(y).to(a.dtype)


# domain separated hashes: a leaf, an inner Merkle node and a chain step can never collide
def _leaf_hash(prev: str, i: int, op: str, ins: Sequence[str], out: str) -> str:
    return _h("truestar.referee.leaf", prev, str(i), op, str(len(ins)), *ins, out)


def _node(a: str, b: str) -> str:
    return _h("truestar.referee.node", a, b)


def start_hash(prog: "Program", inputs: Dict[str, torch.Tensor]) -> str:
    """The chain's start: the committed program inputs.

    Args:
        prog: the program.
        inputs: the program inputs by name.

    Returns:
        A hex sha256 over every input's name and tensor hash.
    """
    return _h("truestar.referee.start", *(f"{n}={tensor_hash(inputs[n])}" for n in prog.inputs))


def merkle_root(leaves: Sequence[str]) -> str:
    """Merkle root of hex leaves (an odd node is paired with itself).

    Args:
        leaves: the hex leaf hashes; an empty list gives a fixed empty root.
    """
    level = list(leaves) or [_h("truestar.referee.empty")]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(leaves: Sequence[str], i: int) -> List[Tuple[str, str]]:
    """Sibling path of leaf ``i``: [(side, hash)], side "L" when the sibling is on the left.

    Args:
        leaves: the hex leaf hashes.
        i: the leaf's index.
    """
    level, idx, path = list(leaves), i, []
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = idx ^ 1
        path.append(("L" if sib < idx else "R", level[sib]))
        level = [_node(level[j], level[j + 1]) for j in range(0, len(level), 2)]
        idx //= 2
    return path


def verify_proof(root: str, leaf: str, path: Sequence[Tuple[str, str]], index: Optional[int] = None,
                 n: Optional[int] = None) -> bool:
    """True when ``leaf`` with ``path`` hashes up to ``root``. With ``index`` and ``n`` (number of
    leaves) the proof must also be the one for that position: its length is the tree depth and each
    side is the matching bit of the index, so a proof cannot be replayed at another index.

    Args:
        root: the committed Merkle root.
        leaf: the revealed leaf hash.
        path: the sibling path from :func:`merkle_proof`.
        index: the leaf's claimed position, or None to skip the position check.
        n: the number of leaves, or None to skip the position check.
    """
    if index is not None and n is not None:
        depth = 0
        while (1 << depth) < max(1, n):
            depth += 1
        if len(path) != depth:
            return False
        for k, (side, _) in enumerate(path):
            if side != ("L" if (index >> k) & 1 else "R"):
                return False
    h = leaf
    for side, sib in path:
        h = _node(sib, h) if side == "L" else _node(h, sib)
    return h == root


@dataclass
class Trace:
    """A party's run: per op ``records`` (in_hashes, out_hash), chained ``leaves``, Merkle ``root``,
    the final ``outputs`` and, kept privately by the party, the ``values`` it computed.

    Args:
        device: the device the party ran on.
        records: per op dicts with ``op``, ``in`` (input hashes) and ``out`` (output hash).
        leaves: the chained leaf hashes, one per op.
        root: the Merkle root of ``leaves``.
        values: every value the party computed, on the CPU, by name.
        seconds: wall time of the run.
    """

    device: str
    records: List[Dict[str, Any]]
    leaves: List[str]
    root: str
    values: Dict[str, torch.Tensor] = field(repr=False, default_factory=dict)
    seconds: float = 0.0

    def reveal(self, i: int) -> Tuple[Dict[str, Any], str, List[Tuple[str, str]]]:
        """Record, leaf and Merkle proof of op ``i`` (what a party sends during the game).

        Args:
            i: the op's index.
        """
        return self.records[i], self.leaves[i], merkle_proof(self.leaves, i)


def trace(prog: Program, inputs: Dict[str, torch.Tensor], device: str = "cpu",
          tamper: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None) -> Trace:
    """Run ``prog`` on ``device`` and commit to its trace. ``tamper(i, y)`` may replace op i's output
    (a cheating or faulty worker, for demos and tests).

    Args:
        prog: the program.
        inputs: the program inputs by name.
        device: where every op runs, "cpu" or "cuda[:i]".
        tamper: a function (op index, output) to output, or None.
    """
    t0 = time.perf_counter()
    vals = {n: inputs[n] for n in prog.inputs}
    recs, leaves, prev = [], [], start_hash(prog, inputs)
    for i, op in enumerate(prog.ops):
        args = [vals[r] for r in op.reads]
        y = run_op(op, args, device)
        if tamper is not None:
            y = tamper(i, y)
        vals[op.writes] = y.detach().cpu()
        rec = {"op": op.name, "in": [tensor_hash(a) for a in args], "out": tensor_hash(y)}
        prev = _leaf_hash(prev, i, op.name, rec["in"], rec["out"])
        recs.append(rec)
        leaves.append(prev)
    return Trace(device, recs, leaves, merkle_root(leaves), vals, time.perf_counter() - t0)


@dataclass
class Verdict:
    """Result of a dispute. ``op_index``/``op``: the disputed op; ``wrong``: "claimer",
    "challenger", "both" or "none" (only when the roots agree); ``rounds``: bisection rounds;
    ``hashes_exchanged``; ``referee_seconds``: the CPU rerun of the one op.

    Args:
        op_index: the disputed op's index, or None when the roots agree.
        op: the disputed op's name, or None.
        wrong: "claimer", "challenger", "both" or "none".
        rounds: the number of bisection rounds.
        hashes_exchanged: the number of hashes revealed, the two roots included.
        referee_seconds: seconds of the CPU rerun (0.0 when the dispute ended before it).
        detail: why the verdict was reached.
    """

    op_index: Optional[int]
    op: Optional[str]
    wrong: str
    rounds: int
    hashes_exchanged: int
    referee_seconds: float
    detail: str

    def text(self) -> str:
        """One readable paragraph."""
        if self.op_index is None:
            return f"referee: {self.detail}"
        return (f"referee: op {self.op_index} ({self.op}) disputed after {self.rounds} bisection rounds "
                f"({self.hashes_exchanged} hashes exchanged); CPU rerun {self.referee_seconds * 1e3:.1f} ms; "
                f"wrong: {self.wrong}. {self.detail}")


def _blame(c_bad: bool, h_bad: bool) -> str:
    return {(True, False): "claimer", (False, True): "challenger", (True, True): "both"}.get((c_bad, h_bad), "none")


def dispute(prog: Program, claim: Trace, challenge: Trace, inputs: Dict[str, torch.Tensor]) -> Verdict:
    """Play the dispute between a claimer and a challenger and referee it on the CPU.

    1. Both committed roots are fixed. 2. Bisection: each round both reveal one leaf with its
    Merkle proof, bound to its index and checked against the root they committed to; chained leaves
    make "first difference" monotone. 3. At the first differing op i each party reveals its record
    for op i and its leaf i - 1 (with proofs); the referee rebuilds leaf i from them, so a revealed
    record that is not the committed one loses. 4. Data flow: each input hash in a record must equal
    the committed program input or the output hash of the producing op in the agreed prefix (the
    referee obtains that record and checks it against the agreed leaf chain), so false input
    hashes blame only the party that wrote them. 5. The claimer hands over the input tensors; the
    referee checks their hashes, reruns the one op on the CPU in same bits mode and compares bits.
    Differing roots never end in "none".

    Args:
        prog: the program both parties ran.
        claim: the claimer's trace; its ``values`` supply the disputed op's inputs.
        challenge: the challenger's trace.
        inputs: the committed program inputs by name.
    """
    n = len(prog.ops)
    if claim.root == challenge.root:
        return Verdict(None, None, "none", 0, 2, 0.0, "roots agree: no dispute")
    hashes = 2

    def revealed(tr: Trace, i: int) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
        nonlocal hashes
        try:
            rec, leaf, path = tr.reveal(i)
        except (IndexError, KeyError):
            return None, None, False
        hashes += 1 + len(path)
        return rec, leaf, verify_proof(tr.root, leaf, path, i, n)

    lo, hi, rounds = 0, n - 1, 0
    while lo < hi:
        mid = (lo + hi) // 2
        rounds += 1
        _, lc, okc = revealed(claim, mid)
        _, lh, okh = revealed(challenge, mid)
        if not okc or not okh:
            return Verdict(mid, prog.ops[mid].name, _blame(not okc, not okh), rounds, hashes, 0.0,
                           "a revealed leaf fails its Merkle proof against the committed root")
        if lc == lh:
            lo = mid + 1
        else:
            hi = mid
    i = lo
    op = prog.ops[i]
    start = start_hash(prog, inputs)

    def rebuild(tr: Trace) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool, str]:
        rec, leaf, ok = revealed(tr, i)
        if not ok or rec is None:
            return rec, leaf, False, "its leaf fails its Merkle proof"
        if i == 0:
            prev, okp = start, True
        else:
            _, prev, okp = revealed(tr, i - 1)
        if not okp:
            return rec, leaf, False, "its previous leaf fails its Merkle proof"
        if _leaf_hash(prev, i, rec.get("op", ""), rec.get("in", []), rec.get("out", "")) != leaf:
            return rec, leaf, False, "its revealed record does not rebuild its committed leaf"
        if rec.get("op") != op.name:
            return rec, leaf, False, f"its record names op {rec.get('op')!r}, the program has {op.name!r}"
        return rec, leaf, True, ""

    rc, lc, okc, whyc = rebuild(claim)
    rh, lh, okh, whyh = rebuild(challenge)
    if not okc or not okh:
        detail = "; ".join(f"{who}: {why}" for who, why, ok in (("claimer", whyc, okc), ("challenger", whyh, okh)) if not ok)
        return Verdict(i, op.name, _blame(not okc, not okh), rounds, hashes, 0.0, detail)
    if i > 0:
        # both rebuilt leaf i from their own leaf i - 1; the bisection showed leaf i - 1 agrees
        _, pc, _ = revealed(claim, i - 1)
        _, ph, _ = revealed(challenge, i - 1)
        if pc != ph:
            return Verdict(i, op.name, "both", rounds, hashes, 0.0, "the parties' leaves before the first "
                           "difference disagree: a commitment is not a chain")

    # the expected input hashes from the agreed prefix
    def segment_ok(tr: Trace, j: int) -> bool:
        """Every leaf from j to i - 1 of this party rebuilds from its revealed record and its own
        previous leaf (each proved against its root at its index). With the parties' leaves i - 1
        equal, two valid segments carry the same records (hash collisions aside), so the producer
        record is the agreed one; a party whose segment does not rebuild broke its own chain."""
        prev = start if j == 0 else revealed(tr, j - 1)[1]
        if prev is None:
            return False
        for m in range(j, i):
            rm, lm, okm = revealed(tr, m)
            if not okm or rm is None or _leaf_hash(prev, m, rm.get("op", ""), rm.get("in", []),
                                                    rm.get("out", "")) != lm:
                return False
            prev = lm
        return True

    broken = {"claimer": False, "challenger": False}

    def expected(name: str) -> Optional[str]:
        if name in prog.inputs:
            return tensor_hash(inputs[name])
        for j in range(i - 1, -1, -1):
            if prog.ops[j].writes == name:
                ok_c, ok_h = segment_ok(claim, j), segment_ok(challenge, j)
                broken["claimer"] |= not ok_c
                broken["challenger"] |= not ok_h
                if ok_c:
                    return revealed(claim, j)[0]["out"]
                if ok_h:
                    return revealed(challenge, j)[0]["out"]
                return None
        return None
    want = [expected(r) for r in op.reads]
    if broken["claimer"] or broken["challenger"]:
        return Verdict(i, op.name, _blame(broken["claimer"], broken["challenger"]), rounds, hashes, 0.0,
                       "a party's leaves between a producing op and the agreed leaf do not rebuild from its "
                       "records: its chain is broken")
    c_flow = rc["in"] != want
    h_flow = rh["in"] != want
    if c_flow or h_flow:
        return Verdict(i, op.name, _blame(c_flow, h_flow), rounds, hashes, 0.0,
                       "input hashes do not match the agreed outputs of the producing ops or the committed "
                       "program inputs")
    args = [claim.values[r] if r in claim.values else inputs[r] for r in op.reads]
    if [tensor_hash(a) for a in args] != want:
        return Verdict(i, op.name, "claimer", rounds, hashes, 0.0, "claimer's revealed inputs do not match the agreed hashes")
    t0 = time.perf_counter()
    y = run_op(op, [a.cpu() for a in args], "cpu")
    sec = time.perf_counter() - t0
    h = tensor_hash(y)
    c_ok, h_ok = rc["out"] == h, rh["out"] == h
    wrong = _blame(not c_ok, not h_ok)
    if wrong == "none":  # cannot happen with honest hashing: leaves rebuilt from equal records are equal
        wrong = "both"
    return Verdict(i, op.name, wrong, rounds, hashes, sec,
                   f"CPU bits {h[:12]}; claimer {rc['out'][:12]} ({'match' if c_ok else 'differ'}), "
                   f"challenger {rh['out'][:12]} ({'match' if h_ok else 'differ'})")
