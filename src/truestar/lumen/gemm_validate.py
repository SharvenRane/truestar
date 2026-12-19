"""Translation validator for Lumen E2 contractions: does the emitted PTX compute, for every output
element, the declared mma chain (gemm.ORDER) over exactly the right operands?

`check` executes the PTX of one CTA symbolically, all threads in lock step: integer registers hold
concrete values (numpy over the threads), data registers hold ids. Global memory is never read
for values: a cp.async source address is decoded by the validator itself, from the declared
operand layout and strides, into a leaf (A, i, k) or (B, k, j); a zero filled copy gives the leaf
ZERO. Shared memory is a symbolic byte array (two byte cells) with the cp.async group semantics
(commit_group / wait_group N) and barrier epochs, so it catches

* a read of shared memory before the cp.async that fills it has been waited for,
* a cp.async into a cell read in the same barrier epoch (write after read race),
* a read in the same epoch as another thread's completed copy (no barrier between them),
* a misaligned or out of bounds global read, a store outside [0, M) x [0, N), a double store.

ldmatrix (x4, with and without .trans) and mma.sync m16n8k16 are executed per warp with the PTX
ISA fragment layouts. Every mma creates one node per output element of its 16 x 8 tile, holding
its accumulator input and its 16 (A leaf, B leaf) products in instruction k order.

At the end every output (i, j) must be stored exactly once, through the declared epilogue
rounding, and its chain must be: +0.0, then for s = 0 .. ceil(K/16) - 1 one mma whose product t
is (A[i, 16s + t], B[16s + t, j]), or (ZERO, ZERO) exactly where 16s + t >= K. That is ORDER.
The run uses M = BM - 1 (a predicated row), N = BN and K = BK * (stages + 1) - 8 (ragged K, the
prologue, steady state and drain), so every branch of the pipeline is executed. Raises
ValidationError (TS1603).
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .errors import ValidationError

_LINE = re.compile(r"^\s*(?:@(!?%\w+)\s+)?([a-z][\w.:]*)\s*(.*?);\s*$")
_FORBIDDEN = re.compile(r"\.(approx|ftz)\b|^\s*(?:@!?%\w+\s+)?(add|sub|mul|fma|mad|div|sqrt|rcp)"
                        r"(\.\w+)*\.f(16|32|64)\b")
ZERO = 0
BASE = {"p_A": 1 << 40, "p_B": 2 << 40, "p_C": 3 << 40, "p_bias": 4 << 40, "p_res": 5 << 40}
# float32 kernels (check32): a register holds an operand leaf (below NODE), a chain value
# (NODE + node id), an epilogue value (EPI + index), a bias or residual leaf, or the symbolic
# predicate of a relu (SYM + index)
NODE, EPI, BIAS, RES, SYM = 1 << 44, 1 << 45, 1 << 46, 1 << 47, 1 << 48
MMA_TF32 = "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"
_FLOAT_OP = re.compile(r"\.(approx|ftz)\b|\.f(16|32|64)\b")
_ALLOWED32 = {"mov.f32", "ld.shared.f32", "ld.shared.v4.f32", "ld.global.f32", "st.global.f32",
              "setp.le.f32", "selp.f32", "add.rn.f32", "fma.rn.f32", MMA_TF32}
# a chunked strict kernel's running chunk total in per thread memory (gemm_f32, SgemmConfig.fold "loc")
_LOCAL32 = {"ld.local.f32", "ld.local.v4.f32", "st.local.f32", "st.local.v4.f32"}
_LOCAL_DECL = re.compile(r"^\.local\s+\.align\s+16\s+\.b8\s+lumen_tot\[(\d+)\];$")


def _err(msg: str):
    raise ValidationError("TS1603", f"E2 validator: {msg}")


def _ops(s: str) -> List[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _vec(tok: str) -> List[str]:
    return [x.strip() for x in tok.strip("{}").split(",")]


class _M:
    def __init__(self, T: int, params: Dict[str, int], smem_bytes: int, ctaid: int, es: int = 2,
                 width: int = 16):
        self.T = T
        self.tid = np.arange(T, dtype=np.int64)
        self.R: Dict[str, np.ndarray] = {}
        self.params = params
        self.ctaid = ctaid
        self.es = es                                      # operand element bytes (cell size)
        n = smem_bytes // es + 16 // es
        self.sval = np.full(n, -1, dtype=np.int64)        # leaf id per element cell
        self.pend = np.zeros(n, dtype=bool)
        self.wepoch = np.full(n, -1, dtype=np.int64)
        self.wthr = np.full(n, -1, dtype=np.int64)
        self.repoch = np.full(n, -1, dtype=np.int64)
        self.epoch = 0
        self.groups: List[list] = []    # committed, not yet waited: list of writes
        self.open: list = []
        # mma nodes: id 0 = +0.0 constant; id >= 1 = mma results
        self.acc_in: List[np.ndarray] = [np.zeros(0, dtype=np.int64)]
        self.a_l: List[np.ndarray] = [np.zeros((0, width), dtype=np.int64)]
        self.b_l: List[np.ndarray] = [np.zeros((0, width), dtype=np.int64)]
        self.nnodes = 1
        self.const_zero = {0}
        self.stores: Dict[Tuple[int, int], int] = {}
        self.packs: Dict[int, Tuple[int, int]] = {}
        self.cvt_tag = 1 << 44
        # float32 kernels: epilogue values (op, x, y per thread) and relu predicates
        self.e_op: List[str] = []
        self.e_x: List[np.ndarray] = []
        self.e_y: List[np.ndarray] = []
        self.sym: List[np.ndarray] = []
        self.loc: Dict[int, np.ndarray] = {}     # per thread memory word -> value per thread

    def chain_nodes(self, c: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """New chain values (float32 kernels): accumulator inputs c (+0.0 or chain values) and
        the operand leaves a, b [n, width] of each step, in instruction k order."""
        bad_c = (c != 0) & ((c <= NODE) | (c >= NODE + self.nnodes))
        if bad_c.any():
            _err("an accumulator input is neither +0.0 nor a value of the chain")
        if ((a < 0) | (a >= NODE) | (b < 0) | (b >= NODE)).any():
            _err("a product operand is not an element of A or B")
        ids = self.nnodes + np.arange(len(c), dtype=np.int64)
        self.nnodes += len(c)
        self.acc_in.append(np.where(c == 0, 0, c - NODE))
        self.a_l.append(a)
        self.b_l.append(b)
        return NODE + ids

    def epi_node(self, op: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.e_op.append(op)
        self.e_x.append(np.array(x))
        self.e_y.append(np.array(y))
        return EPI + (len(self.e_op) - 1) * self.T + self.tid

    def val(self, tok: str) -> np.ndarray:
        if tok == "%tid.x":
            return self.tid
        if tok == "%ctaid.x":
            return np.full(self.T, self.ctaid, dtype=np.int64)
        if tok == "%ctaid.y":
            return np.full(self.T, getattr(self, "ctaid_y", 0), dtype=np.int64)
        if tok.startswith("%"):
            v = self.R.get(tok)
            if v is None:
                _err(f"register {tok} read before it is written")
            return v
        if tok in ("lumen_smem", "lumen_tot"):
            return np.zeros(self.T, dtype=np.int64)
        if tok.startswith("0f"):
            if int(tok[2:], 16) != 0:
                _err(f"float constant {tok}: only +0.0 initializes an accumulator")
            return np.zeros(self.T, dtype=np.int64)
        return np.full(self.T, int(tok, 0), dtype=np.int64)

    def set(self, reg: str, v: np.ndarray, pred):
        v = np.broadcast_to(np.asarray(v, dtype=np.int64), (self.T,))
        if pred is None or reg not in self.R:
            self.R[reg] = np.where(pred, v, 0) if pred is not None else np.array(v)
        else:
            self.R[reg] = np.where(pred, v, self.R[reg])

    def addr(self, tok: str) -> np.ndarray:
        inner = tok.strip()[1:-1]
        if "+" in inner:
            r, imm = inner.split("+")
            return self.val(r.strip()) + int(imm.strip(), 0)
        return self.val(inner.strip())


def _decode(addr: np.ndarray, size: np.ndarray, which: str, p: Dict[str, int], b_layout: str,
            es: int = 2, a_layout: str = "mk"):
    """Global byte addresses of 16 byte chunks (ce = 16 / es elements) -> leaf ids [T, ce]
    (ZERO where size == 0). a_layout "km": A is stored [K, M] (unit m stride)."""
    M, N, K = p["M"], p["N"], p["K"]
    ce = 16 // es
    if which == "A":
        base, ld = BASE["p_A"], p["lda"]
        R, C = (M, K) if a_layout == "mk" else (K, M)
    else:
        base, ld = BASE["p_B"], p["ldb"]
        R, C = (K, N) if b_layout == "kn" else (N, K)
    out = np.zeros((addr.shape[0], ce), dtype=np.int64)
    for t in np.nonzero(size)[0].tolist():
        if size[t] != 16:
            _err(f"cp.async of {size[t]} bytes (only full 16 byte chunks are declared)")
        off = int(addr[t]) - base
        if off < 0 or off % 16:
            _err(f"thread {t}: cp.async source not a 16 byte aligned element of {which}")
        e = off // es
        r, c = divmod(e, ld)
        if r >= R or c + ce > C:
            _err(f"thread {t}: cp.async reads {which}[{r}, {c}:{c + ce}] outside its "
                 f"{R} x {C} extent")
        for x in range(ce):
            if which == "A" and a_layout == "km":
                out[t, x] = 1 + (c + x) * K + r
            elif which == "A":
                out[t, x] = 1 + r * K + c + x
            elif b_layout == "kn":
                out[t, x] = 1 + M * K + r * N + c + x
            else:
                out[t, x] = 1 + M * K + (c + x) * N + r
    return out


def run(ptx: str, T: int, params: Dict[str, int], smem_bytes: int, b_layout: str, fmt: str,
        ctaid: int = 0, max_steps: int = 5_000_000, kind: str = "mma16", epi=None,
        a_layout: str = "mk", chunk_adds: bool = False) -> _M:
    """kind "mma16": a half precision kernel (gemm.generate). kind "fma" / "tf32": a float32
    kernel (gemm_f32.generate) with the declared epilogue epi; its float ops are a whitelist.
    chunk_adds: the kernel sums register chunks (add.rn.f32 without a bias or residual)."""
    f32 = kind != "mma16"
    prog, labels, body = [], {}, False
    local_bytes = 0
    lines = ptx.splitlines()
    for at, raw in enumerate(lines):
        s = raw.strip()
        if s == "{" and not body:
            body = True
            continue
        if body and s == "}":           # the end of the kernel: only a declared function may follow
            rest = "\n".join(lines[at + 1:]).strip()
            if f32 and epi is not None and getattr(epi, "gelu", False):
                from .gemm_f32 import GELU_FUNC
                if rest != GELU_FUNC.strip():
                    _err("the function after the kernel is not the declared GELU_TANH")
            elif rest:
                _err("text after the kernel body")
            break
        if not body or not s or s.startswith(".reg") or s.startswith("//"):
            continue
        if s.startswith(".local"):
            mloc = _LOCAL_DECL.match(s)
            if not (f32 and chunk_adds and mloc) or local_bytes:
                _err(f"per thread memory other than the chunk total of a chunked kernel: {s}")
            local_bytes = int(mloc.group(1))
            continue
        if s.endswith(":"):
            labels[s[:-1]] = len(prog)
            continue
        if not f32 and _FORBIDDEN.search(s):
            _err(f"float op outside the declared mma chain and epilogue: {s}")
        mt = _LINE.match(s)
        if not mt:
            _err(f"cannot parse PTX line: {s}")
        if f32 and _FLOAT_OP.search(mt.group(2)):
            o = mt.group(2)
            ok = (o in _ALLOWED32 or (o in _LOCAL32 and chunk_adds)) and not (o == "fma.rn.f32" and kind != "fma") \
                and not (o == MMA_TF32 and kind != "tf32") \
                and not (o == "add.rn.f32" and not (epi.bias or epi.residual or chunk_adds)) \
                and not (o in ("setp.le.f32", "selp.f32") and not epi.relu)
            if not ok:
                _err(f"float op outside the declared chain and epilogue: {s}")
        prog.append((mt.group(1), mt.group(2), _ops(mt.group(3)), s))
    m = _M(T, params, smem_bytes, ctaid, 4 if f32 else 2,
           {"mma16": 16, "tf32": 8, "fma": 1}[kind])
    m.ctaid_y = params.get("ctaid_y", 0)
    ce = 16 // m.es
    lane = m.tid & 31
    instr = f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32"
    pc, steps = 0, 0
    while pc < len(prog):
        steps += 1
        if steps > max_steps:
            _err("step limit reached")
        pr, op, ops, line = prog[pc]
        pc += 1
        pred = None
        if pr:
            if (m.val(pr.lstrip("!")) >= SYM).any():
                _err(f"a data dependent predicate guards an instruction: {line}")
            pred = m.val(pr.lstrip("!")).astype(bool)
            if pr.startswith("!"):
                pred = ~pred
        base = op.split(".")[0]
        if base == "ret":
            break
        if base == "bra":
            take = np.ones(T, dtype=bool) if pred is None else pred
            if take.all():
                pc = labels[ops[0]]
            elif take.any():
                _err("divergent branch")
            continue
        if base == "bar":
            m.epoch += 1
            continue
        if op.startswith("ld.param"):
            name = ops[1].strip("[]")
            v = BASE[name] if name in BASE else params[name]
            m.set(ops[0], np.full(T, v, dtype=np.int64), None)
            continue
        if op.startswith("cvta"):
            m.set(ops[0], m.val(ops[1]), None)
            continue
        if op == "cp.async.cg.shared.global":
            if pred is not None:
                _err("predicated cp.async (the declared form is a zero filling src size)")
            dst, src, size = m.addr(ops[0]), m.addr(ops[1]), m.val(ops[3])
            which = "A" if (src.min() >> 40) == 1 else "B"
            if not ((src >> 40) == (1 if which == "A" else 2)).all():
                _err("one cp.async reads two operands")
            leaves = _decode(src, size, which, params, b_layout, m.es, a_layout)
            if (dst % 16).any():
                _err("cp.async destination not 16 byte aligned")
            cells = (dst // m.es)[:, None] + np.arange(ce)[None, :]
            if cells.max() >= len(m.sval) - ce:
                _err("cp.async destination outside the dynamic shared memory")
            if (m.repoch[cells] == m.epoch).any():
                _err("cp.async into shared memory read in the same barrier epoch (WAR race)")
            if m.pend[cells].any():
                _err("two cp.async in flight to the same shared cell")
            m.pend[cells] = True
            m.open.append((cells, leaves, np.broadcast_to(m.tid[:, None], cells.shape)))
            continue
        if op == "cp.async.commit_group":
            m.groups.append(m.open)
            m.open = []
            continue
        if op == "cp.async.wait_group":
            n = int(ops[0])
            done = m.groups[:max(0, len(m.groups) - n)]
            m.groups = m.groups[len(done):]
            for grp in done:
                for cells, leaves, thr in grp:
                    m.sval[cells] = leaves
                    m.pend[cells] = False
                    m.wepoch[cells] = m.epoch
                    m.wthr[cells] = thr
            continue
        if f32 and op in _LOCAL32:
            # the chunk total: each thread's own words of lumen_tot, at addresses fixed in the text
            n = 4 if ".v4." in op else 1
            if pred is not None:
                _err("predicated per thread memory access")
            st = op.startswith("st.")
            ad = m.addr(ops[0] if st else ops[1])
            if (ad != ad[0]).any() or int(ad[0]) % (4 * n) or not 0 <= int(ad[0]) <= local_bytes - 4 * n:
                _err(f"per thread memory address outside lumen_tot or not aligned: {line}")
            regs = _vec(ops[1] if st else ops[0]) if n == 4 else [ops[1] if st else ops[0]]
            if len(regs) != n:
                _err(f"cannot parse PTX line: {line}")
            for x, r in enumerate(regs):
                w_ = int(ad[0]) // 4 + x
                if st:
                    m.loc[w_] = np.array(m.val(r))
                else:
                    if w_ not in m.loc:
                        _err(f"per thread memory word {w_} read before it is written")
                    m.set(r, m.loc[w_], None)
            continue
        if f32 and op in ("ld.shared.f32", "ld.shared.b32", "ld.shared.v4.f32"):
            n = 4 if ".v4." in op else 1
            if pred is not None:
                _err("predicated shared load")
            ad = m.addr(ops[1])
            if (ad % (4 * n)).any():
                _err("shared load address not aligned to its width")
            cells = (ad // 4)[:, None] + np.arange(n)[None, :]
            if cells.min() < 0 or cells.max() >= len(m.sval):
                _err("shared load outside the dynamic shared memory")
            if m.pend[cells].any() or (m.sval[cells] < 0).any():
                _err("a shared load reads memory before its cp.async was waited for")
            if (m.wepoch[cells] == m.epoch).any():
                _err("a shared load reads a copy completed in the same barrier epoch (no barrier)")
            m.repoch[cells] = m.epoch
            dsts = _vec(ops[0]) if n == 4 else [ops[0]]
            if len(dsts) != n:
                _err(f"cannot parse PTX line: {line}")
            for x, d in enumerate(dsts):
                m.set(d, m.sval[cells[:, x]], None)
            continue
        if f32 and op == "fma.rn.f32":
            if pred is not None:
                _err("predicated fma")
            a_, b_, c_ = m.val(ops[1]), m.val(ops[2]), m.val(ops[3])
            m.set(ops[0], m.chain_nodes(c_, a_[:, None], b_[:, None]), None)
            continue
        if f32 and base == "mma":
            if op != MMA_TF32:
                _err(f"{op} is not the declared instruction {MMA_TF32}")
            if pred is not None:
                _err("predicated mma")
            D, A, B, C = (_vec(x) for x in ops)
            Av = np.stack([m.val(x) for x in A], 1)        # [T, 4]
            Bv = np.stack([m.val(x) for x in B], 1)        # [T, 2]
            Cv = np.stack([m.val(x) for x in C], 1)        # [T, 4]
            W = T // 32
            Am = np.zeros((W, 16, 8), dtype=np.int64)
            Bm = np.zeros((W, 8, 8), dtype=np.int64)       # [k, n]
            Cm = np.zeros((W, 16, 8), dtype=np.int64)
            w = m.tid >> 5
            g, t4 = (lane >> 2), (lane & 3)
            for r, (ro, co) in enumerate(((0, 0), (8, 0), (0, 4), (8, 4))):
                Am[w, g + ro, t4 + co] = Av[:, r]
            for r, ko in enumerate((0, 4)):
                Bm[w, t4 + ko, g] = Bv[:, r]
            for r, (ro, co) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                Cm[w, g + ro, 2 * t4 + co] = Cv[:, r]
            ids = m.chain_nodes(Cm.reshape(-1),
                                np.repeat(Am[:, :, None, :], 8, 2).reshape(-1, 8),
                                np.repeat(Bm.transpose(0, 2, 1)[:, None, :, :], 16, 1)
                                .reshape(-1, 8)).reshape(W, 16, 8)
            for r, (ro, co) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                m.set(D[r], ids[w, g + ro, 2 * t4 + co], None)
            continue
        if f32 and op == "ld.global.f32":
            ad = m.addr(ops[1])
            sel = np.ones(T, dtype=bool) if pred is None else pred
            v = np.array(m.R[ops[0]]) if ops[0] in m.R else np.zeros(T, dtype=np.int64)
            for t in np.nonzero(sel)[0].tolist():
                top, off = int(ad[t]) >> 40, int(ad[t]) & ((1 << 40) - 1)
                if off % 4 or top not in (4, 5):
                    _err(f"thread {t}: global load that is not an element of the bias or residual")
                if top == 4:
                    if not (epi.bias and off // 4 < params["N"]):
                        _err(f"thread {t}: bias load outside the declared [{params['N']}] vector")
                    v[t] = BIAS + off // 4
                else:
                    i, j = divmod(off // 4, params["ldr"])
                    if not (epi.residual and i < params["M"] and j < params["N"]):
                        _err(f"thread {t}: residual load outside its extent")
                    v[t] = RES + i * params["N"] + j
            m.set(ops[0], v, None)
            continue
        if f32 and op == "add.rn.f32":
            if pred is not None:
                _err("predicated epilogue add")
            m.set(ops[0], m.epi_node("add", m.val(ops[1]), m.val(ops[2])), None)
            continue
        if f32 and op == "setp.le.f32":
            if pred is not None or ops[2] != "0f00000000":
                _err(f"not the declared relu compare: {line}")
            m.sym.append(np.array(m.val(ops[1])))
            m.set(ops[0], SYM + (len(m.sym) - 1) * T + m.tid, None)
            continue
        if f32 and op == "selp.f32":
            pv, x = m.val(ops[3]), m.val(ops[2])
            if pred is not None or ops[1] != "0f00000000" or (pv < SYM).any():
                _err(f"not the declared relu select: {line}")
            blk, th = np.divmod(pv - SYM, T)
            if not all(0 <= int(b_) < len(m.sym) and m.sym[int(b_)][int(t_)] == x[t_]
                       for b_, t_ in zip(blk.tolist(), th.tolist())):
                _err("relu selects a value other than the one it compared")
            m.set(ops[0], m.epi_node("relu", x, np.zeros(T, dtype=np.int64)), None)
            continue
        if f32 and op == "call.uni":
            if pred is not None or not getattr(epi, "gelu", False) or len(ops) != 3 \
                    or ops[1] != "lumen_gelu_tanh":
                _err(f"not the declared GELU call: {line}")
            dst, src = ops[0].strip("() "), ops[2].strip("() ")
            m.set(dst, m.epi_node("gelu", m.val(src), np.zeros(T, dtype=np.int64)), None)
            continue
        if f32 and op == "st.global.f32":
            ad = m.addr(ops[0])
            v = m.val(ops[1])
            sel = np.ones(T, dtype=bool) if pred is None else pred
            for t in np.nonzero(sel)[0].tolist():
                off = int(ad[t]) - BASE["p_C"] - 4 * params.get("c_slab", 0)   # a split chunk's slab
                if off < 0 or off % 4 or (int(ad[t]) >> 40) != 3:
                    _err(f"thread {t}: store address not an element of C")
                i, j = divmod(off // 4, params["ldc"])
                if i >= params["M"] or j >= params["N"]:
                    _err(f"store to C[{i}, {j}] outside {params['M']} x {params['N']}")
                if (i, j) in m.stores:
                    _err(f"C[{i}, {j}] stored twice")
                m.stores[(i, j)] = int(v[t])
            m.out_esize = 4
            continue
        if base == "ldmatrix":
            trans = ".trans" in op
            if ".x4" not in op:
                _err(f"ldmatrix form {op} not modelled")
            dsts = _vec(ops[0])
            ad = m.addr(ops[1])
            if (ad % 16).any():
                _err("ldmatrix row address not 16 byte aligned")
            cells = (ad // 2)[:, None] + np.arange(8)[None, :]     # [T, 8]: row of lane t
            if m.pend[cells].any() or (m.sval[cells] < 0).any():
                _err("ldmatrix reads shared memory before its cp.async was waited for")
            same = m.wepoch[cells] == m.epoch
            if same.any():
                _err("ldmatrix reads a copy completed in the same barrier epoch (no barrier)")
            m.repoch[cells] = m.epoch
            rows = m.sval[cells].reshape(T // 32, 4, 8, 8)            # warp, matrix, row, col
            g, t4 = (lane >> 2), (lane & 3)
            w = m.tid >> 5
            for jm, d in enumerate(dsts):
                if trans:
                    lo = rows[w, jm, 2 * t4, g]
                    hi = rows[w, jm, 2 * t4 + 1, g]
                else:
                    lo = rows[w, jm, g, 2 * t4]
                    hi = rows[w, jm, g, 2 * t4 + 1]
                m.set(d, lo | (hi << 22), pred)
            continue
        if base == "mma":
            if op != instr:
                _err(f"{op} is not the declared instruction {instr}")
            if pred is not None:
                _err("predicated mma")
            D, A, B, C = (_vec(x) for x in ops)
            Av = np.stack([m.val(x) for x in A], 1)        # [T, 4] pairs
            Bv = np.stack([m.val(x) for x in B], 1)
            Cv = np.stack([m.val(x) for x in C], 1)
            mask = (1 << 22) - 1
            W = T // 32
            Am = np.zeros((W, 16, 16), dtype=np.int64)
            Bm = np.zeros((W, 16, 8), dtype=np.int64)
            Cm = np.zeros((W, 16, 8), dtype=np.int64)
            w = m.tid >> 5
            g, t4 = (lane >> 2), (lane & 3)
            for r, (ro, co) in enumerate(((0, 0), (8, 0), (0, 8), (8, 8))):
                Am[w, g + ro, 2 * t4 + co] = Av[:, r] & mask
                Am[w, g + ro, 2 * t4 + co + 1] = Av[:, r] >> 22
            for r, ko in enumerate((0, 8)):
                Bm[w, 2 * t4 + ko, g] = Bv[:, r] & mask
                Bm[w, 2 * t4 + ko + 1, g] = Bv[:, r] >> 22
            for r, (ro, co) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                Cm[w, g + ro, 2 * t4 + co] = Cv[:, r]
            nid = m.nnodes + np.arange(W * 128, dtype=np.int64).reshape(W, 16, 8)
            m.nnodes += W * 128
            m.acc_in.append(Cm.reshape(-1))
            m.a_l.append(np.repeat(Am[:, :, None, :], 8, 2).reshape(-1, 16))
            m.b_l.append(np.repeat(Bm.transpose(0, 2, 1)[:, None, :, :], 16, 1).reshape(-1, 16))
            for r, (ro, co) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                m.set(D[r], nid[w, g + ro, 2 * t4 + co], None)
            continue
        if op.startswith("cvt.rn.") and op.endswith("x2.f32"):
            hi, lo = m.val(ops[1]), m.val(ops[2])
            key = np.arange(len(m.packs), len(m.packs) + T, dtype=np.int64) + (1 << 50)
            for kq, a_, b_ in zip(key.tolist(), lo.tolist(), hi.tolist()):
                m.packs[kq] = (a_, b_)
            m.set(ops[0], key, pred)
            continue
        if base == "st" and ".global" in op:
            ad = m.addr(ops[0])
            sel = np.ones(T, dtype=bool) if pred is None else pred
            if op == "st.global.b32":
                v = m.val(ops[1])
                pairs = [m.packs.get(int(x)) for x in v]
                esz = 2
            elif op == "st.global.v2.f32":
                vv = [m.val(x) for x in _vec(ops[1])]
                pairs = [(int(a_), int(b_)) for a_, b_ in zip(vv[0], vv[1])]
                esz = 4
            else:
                _err(f"store form {op} not modelled")
            for t in np.nonzero(sel)[0].tolist():
                off = int(ad[t]) - BASE["p_C"]
                if off < 0 or off % (2 * esz):
                    _err(f"thread {t}: store address not an aligned element pair of C")
                i, j = divmod(off // esz, params["ldc"])
                pr_ = pairs[t]
                if pr_ is None:
                    _err("store of a value that is not the declared epilogue rounding")
                for x in range(2):
                    if i >= params["M"] or j + x >= params["N"]:
                        _err(f"store to C[{i}, {j + x}] outside {params['M']} x {params['N']}")
                    if (i, j + x) in m.stores:
                        _err(f"C[{i}, {j + x}] stored twice")
                    m.stores[(i, j + x)] = pr_[x]
            m.out_esize = esz
            continue
        if op.startswith("mov.f32"):
            m.set(ops[0], m.val(ops[1]), pred)
            continue
        # integer ops
        if op.startswith("setp"):
            cmp = op.split(".")[1]
            a_, b_ = m.val(ops[1]), m.val(ops[2])
            fn = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
                  "eq": np.equal, "ne": np.not_equal}[cmp]
            m.set(ops[0], fn(a_, b_), pred)
            continue
        if op.startswith("selp"):
            c = m.val(ops[3]).astype(bool)
            m.set(ops[0], np.where(c, m.val(ops[1]), m.val(ops[2])), pred)
            continue
        if op.endswith(".pred"):
            a_ = m.val(ops[1]).astype(bool)
            v = ~a_ if base == "not" else (a_ & m.val(ops[2]).astype(bool) if base == "and"
                                           else a_ | m.val(ops[2]).astype(bool))
            m.set(ops[0], v, pred)
            continue
        a = [m.val(x) for x in ops[1:]]
        if base == "mov":
            v = a[0]
        elif base == "add":
            v = a[0] + a[1]
        elif base == "sub":
            v = a[0] - a[1]
        elif base == "mul":
            v = a[0] * a[1]
        elif base == "mad":
            v = a[0] * a[1] + a[2]
        elif base == "and":
            v = a[0] & a[1]
        elif base == "or":
            v = a[0] | a[1]
        elif base == "xor":
            v = a[0] ^ a[1]
        elif base == "shl":
            v = a[0] << a[1]
        elif base == "shr":
            v = a[0] >> a[1]
        elif base == "div":
            v = a[0] // a[1]
        elif base == "rem":
            v = a[0] % a[1]
        elif base == "cvt" and op in ("cvt.u64.u32",):
            v = a[0]
        elif base == "min":
            v = np.minimum(a[0], a[1])
        elif base == "max":
            v = np.maximum(a[0], a[1])
        else:
            _err(f"op {op} not modelled")
        if ".u32" in op or ".b32" in op:
            if (v < 0).any() or (v >= 1 << 32).any():
                _err(f"32 bit unsigned overflow in {line}")
        m.set(ops[0], v, pred)
    return m


def check(ptx: str, cfg, dtype: str, b_layout: str, out_dtype: str,
          sizes: Optional[Tuple[int, int, int]] = None, ctaid: int = 0) -> Dict:
    """Validate one compiled GEMM against gemm.ORDER. Returns timing info."""
    from .gemm import DTYPES
    t0 = time.perf_counter()
    if sizes is None:
        M = cfg.BM - 1 if cfg.BM > 16 else cfg.BM
        sizes = (M, cfg.BN, cfg.BK * (cfg.stages + 1) - 8)
    M, N, K = sizes
    lda = K + 8
    ldb = (N + 8) if b_layout == "kn" else (K + 8)
    params = {"M": M, "N": N, "K": K, "lda": lda, "ldb": ldb, "ldc": N + 8}
    m = run(ptx, cfg.threads, params, cfg.smem_bytes(), b_layout, DTYPES[dtype], ctaid)
    pm, pn = _raster(ctaid, M, N, cfg)
    m0, n0 = pm * cfg.BM, pn * cfg.BN
    Mt, Nt = min(cfg.BM, M - m0), min(cfg.BN, N - n0)
    # outputs of this CTA, shifted to (0, 0): reuse the chain check on its tile
    stores = {}
    for (i, j), v in m.stores.items():
        if not (m0 <= i < m0 + Mt and n0 <= j < n0 + Nt):
            _err(f"CTA {ctaid} stored C[{i}, {j}] outside its tile")
        stores[(i, j)] = v
    want = {(i, j) for i in range(m0, m0 + Mt) for j in range(n0, n0 + Nt)}
    if set(stores) != want:
        _err(f"CTA {ctaid}: {len(want - set(stores))} outputs of its tile not stored")
    _check_chains(m, stores, M, N, K)
    if out_dtype != "float32" and getattr(m, "out_esize", 2) != 2:
        _err("epilogue does not narrow to the declared output dtype")
    return {"sizes": sizes, "ctaid": ctaid, "mma_nodes": m.nnodes - 1,
            "seconds": round(time.perf_counter() - t0, 3)}


def check32(ptx: str, cfg, kind: str, b_layout: str, epi,
            sizes: Optional[Tuple[int, int, int]] = None, ctaid: int = 0, a_layout: str = "mk",
            split: int = 0, chunk: int = 0, rchunk: int = 0) -> Dict:
    """Validate one compiled float32 GEMM (gemm_f32.generate) against its declared order
    (ORDER_FMA: K sequential fma.rn.f32 from +0.0; ORDER_TF32: ceil(K / 8) mma m16n8k8 steps,
    K padded with zeros) and its declared epilogue. Same symbolic run as `check`, with K ragged
    by one 16 byte chunk (and, for an A stored [K, M], M ragged by one chunk). Returns timing info.
    rchunk: the split order summed in registers: each stored value must be ((p0 + p1) + ...) + p[S - 1]
    under the epilogue, p[c] the strict chain over k in [c rchunk, min((c + 1) rchunk, K)) from +0, S =
    ceil(K / rchunk), the adds add.rn.f32 in that order (one chunk: the chain alone)."""
    from .gemm_f32 import ORDERS, smem_bytes
    t0 = time.perf_counter()
    kstep = ORDERS[kind].kstep
    if sizes is None:
        M = cfg.BM - (4 if a_layout == "km" else 1) if cfg.BM > 16 else cfg.BM
        sizes = (M, cfg.BN, cfg.BK * (cfg.stages + 1) - 4)
    M, N, K = sizes
    params = {"M": M, "N": N, "K": K, "lda": (K + 4) if a_layout == "mk" else (M + 4),
              "ldb": (N + 4) if b_layout == "kn" else (K + 4), "ldc": N + 4, "ldr": N + 8}
    klen, koff = K, 0
    if split:      # chunk `chunk` of a fixed size split: k in [chunk split, ...), slab `chunk` of C
        if not 0 <= chunk * split < K:
            raise ValueError(f"[TS023] chunk {chunk} of {split} is outside K = {K}")
        params.update(ctaid_y=chunk, c_slab=chunk * M * params["ldc"])
        koff, klen = chunk * split, min(split, K - chunk * split)
    m = run(ptx, cfg.threads, params, smem_bytes(cfg), b_layout, "f32", ctaid, kind=kind, epi=epi,
            a_layout=a_layout, chunk_adds=bool(rchunk))
    pm, pn = _raster(ctaid, M, N, cfg)
    m0, n0 = pm * cfg.BM, pn * cfg.BN
    Mt, Nt = min(cfg.BM, M - m0), min(cfg.BN, N - n0)
    want = {(i, j) for i in range(m0, m0 + Mt) for j in range(n0, n0 + Nt)}
    for (i, j) in m.stores:
        if (i, j) not in want:
            _err(f"CTA {ctaid} stored C[{i}, {j}] outside its tile")
    if set(m.stores) != want:
        _err(f"CTA {ctaid}: {len(want - set(m.stores))} outputs of its tile not stored")
    ij = np.array(sorted(m.stores), dtype=np.int64).reshape(-1, 2)
    v = np.array([m.stores[(int(i), int(j))] for i, j in ij], dtype=np.int64)
    I, J = ij[:, 0], ij[:, 1]

    def unwrap(v, op, y_want):
        if ((v < EPI) | (v >= EPI + len(m.e_op) * m.T)).any():
            _err(f"a stored value does not carry the declared epilogue {epi}")
        blk, th = np.divmod(v - EPI, m.T)
        ops_ = np.array(m.e_op)[blk]
        x = np.stack(m.e_x)[blk, th]
        y = np.stack(m.e_y)[blk, th]
        if (ops_ != op).any() or (y != y_want).any():
            bad = int(np.nonzero((ops_ != op) | (y != y_want))[0][0])
            _err(f"C[{I[bad]}, {J[bad]}]: the epilogue is not the declared {epi}")
        return x

    if len(v):
        if epi.relu:
            v = unwrap(v, "relu", 0)
        if getattr(epi, "gelu", False):
            v = unwrap(v, "gelu", 0)
        if epi.residual:
            v = unwrap(v, "add", RES + I * N + J)
        if epi.bias:
            v = unwrap(v, "add", BIAS + J)
    if rchunk and len(v):
        S_ = -(-K // rchunk)
        for c in range(S_ - 1, 0, -1):          # peel the last chunk's add, then the one before
            if ((v < EPI) | (v >= EPI + len(m.e_op) * m.T)).any():
                _err(f"a stored value is not the sum of {S_} register chunks")
            blk, th = np.divmod(v - EPI, m.T)
            if (np.array(m.e_op)[blk] != "add").any():
                _err("a register chunk is not added by add.rn.f32")
            y = np.stack(m.e_y)[blk, th]
            if ((y <= NODE) | (y >= NODE + m.nnodes)).any():
                _err(f"the right operand of the add of chunk {c} is not a chain value")
            _check_chains(m, {(int(i), int(j)): int(x) for (i, j), x in zip(ij, y - NODE)}, M, N, K,
                          kstep, min(rchunk, K - c * rchunk), c * rchunk)
            v = np.stack(m.e_x)[blk, th]
        klen, koff = min(rchunk, K), 0
    if ((v != 0) & ((v <= NODE) | (v >= NODE + m.nnodes))).any():
        _err(f"a stored value is not the accumulator under the declared epilogue {epi}")
    node = np.where(v == 0, 0, v - NODE)
    _check_chains(m, {(int(i), int(j)): int(x) for (i, j), x in zip(ij, node)}, M, N, K, kstep,
                  klen, koff)
    return {"sizes": sizes, "ctaid": ctaid, "chain_nodes": m.nnodes - 1,
            "seconds": round(time.perf_counter() - t0, 3)}


def _raster(pid: int, M: int, N: int, cfg) -> Tuple[int, int]:
    npm, npn = -(-M // cfg.BM), -(-N // cfg.BN)
    wdt = cfg.group_m * npn
    first = (pid // wdt) * cfg.group_m
    gsz = min(npm - first, cfg.group_m)
    return first + (pid % wdt) % gsz, (pid % wdt) // gsz


def _check_chains(m: _M, stores: Dict, M: int, N: int, K: int, kstep: int = 16,
                  klen: Optional[int] = None, koff: int = 0):
    """klen, koff: a split chunk's chain covers k in [koff, koff + klen) (default the whole K)."""
    klen = K if klen is None else klen
    acc_in = np.concatenate(m.acc_in)
    a_l = np.concatenate(m.a_l)
    b_l = np.concatenate(m.b_l)
    ij = np.array(sorted(stores))
    node = np.array([stores[(int(i), int(j))] for i, j in ij], dtype=np.int64)
    I, J = ij[:, 0], ij[:, 1]
    t = np.arange(kstep)
    steps = -(-klen // kstep)
    for s in range(steps - 1, -1, -1):
        if (node <= 0).any():
            _err(f"chain shorter than the declared {steps} mma steps")
        ai, bi = a_l[node - 1], b_l[node - 1]
        k = koff + s * kstep + t[None, :]
        inb = k < koff + klen
        wa = np.where(inb, 1 + I[:, None] * K + k, ZERO)
        wb = np.where(inb, 1 + M * K + k * N + J[:, None], ZERO)
        ok = (ai == wa).all(1) & (bi == wb).all(1)
        if not ok.all():
            bad = int(np.nonzero(~ok)[0][0])
            _err(f"C[{I[bad]}, {J[bad]}] mma step {s}: the operands are not A[i, {s * kstep}:"
                 f"{(s + 1) * kstep}] and B[{s * kstep}:{(s + 1) * kstep}, j] in k order")
        node = acc_in[node - 1]
    if (node != 0).any():
        _err("a chain does not start from the +0.0 accumulator, or is longer than declared")


# ====================================================================== split combine kernel

_COMBINE_FLOAT = {"ld.global.f32", "st.global.f32", "add.rn.f32", "setp.le.f32", "selp.f32"}


def check_combine(ptx: str, epi, sizes: Tuple[int, int, int] = (3, 92, 3), ldc_pad: int = 4,
                  ldr_pad: int = 8) -> Dict:
    """Validate the second pass of the split order (gemm_f32.generate_combine) against its
    declaration: every C[i, j] of the M x N output is stored exactly once, inside its extent, and
    its value is the declared epilogue of the left to right sum ((W[0, i, j] + W[1, i, j]) + ...)
    + W[S - 1, i, j] of the partials, each partial read once from its own slab. Every thread runs
    the PTX on its own program counter (the bounds branch and the S loop are per thread); integer
    registers are concrete, float registers are expression trees. The float ops are a whitelist
    (add.rn and the relu select, the GELU only as the call of the declared GELU_TANH, whose text
    must follow the kernel exactly). M, N, S default to a ragged last CTA and three slabs. Raises
    ValidationError (TS1603). Returns timing info."""
    t0 = time.perf_counter()
    M, N, S = sizes
    T = 256
    params = {"M": M, "N": N, "S": S, "ldc": N + ldc_pad, "ldr": N + ldr_pad}
    base = {"p_W": 1 << 40, "p_C": 3 << 40, "p_bias": 4 << 40, "p_res": 5 << 40}
    prog, labels, body = [], {}, False
    lines = ptx.splitlines()
    for at, raw in enumerate(lines):
        s = raw.strip()
        if s == "{" and not body:
            body = True
            continue
        if body and s == "}":
            rest = "\n".join(lines[at + 1:]).strip()
            if getattr(epi, "gelu", False):
                from .gemm_f32 import GELU_FUNC
                if rest != GELU_FUNC.strip():
                    _err("combine: the function after the kernel is not the declared GELU_TANH")
            elif rest:
                _err("combine: text after the kernel body")
            break
        if not body or not s or s.startswith(".reg") or s.startswith("//"):
            continue
        if s.endswith(":"):
            labels[s[:-1]] = len(prog)
            continue
        mt = _LINE.match(s)
        if not mt:
            _err(f"combine: cannot parse PTX line: {s}")
        op = mt.group(2)
        if _FLOAT_OP.search(op) and op not in _COMBINE_FLOAT:
            _err(f"combine: float op outside the declared sum and epilogue: {s}")
        prog.append((mt.group(1), op, _ops(mt.group(3)), s))
    stores: Dict[Tuple[int, int], tuple] = {}
    MN = M * N
    for cta in range(-(-MN // T)):
        for tid in range(T):
            R: Dict[str, object] = {}

            def val(tok):
                if tok == "%tid.x":
                    return tid
                if tok == "%ctaid.x":
                    return cta
                if tok in R:
                    return R[tok]
                if tok.startswith("%"):
                    _err(f"combine: register {tok} read before it is written")
                if tok.startswith("0f"):
                    return ("const", tok)
                return int(tok, 0)
            pc, steps = 0, 0
            while pc < len(prog):
                steps += 1
                if steps > 10000:
                    _err("combine: step limit reached")
                pr, op, ops, line = prog[pc]
                pc += 1
                if pr:
                    pv = val(pr.lstrip("!"))
                    if not isinstance(pv, bool):
                        _err(f"combine: a data dependent predicate guards an instruction: {line}")
                    if pv == pr.startswith("!"):
                        continue
                b = op.split(".")[0]
                if b == "ret":
                    break
                if b == "bra":
                    pc = labels[ops[0]]
                    continue
                if op.startswith("ld.param"):
                    name = ops[1].strip("[]")
                    R[ops[0]] = base[name] if name in base else params[name]
                    continue
                if op.startswith("cvta"):
                    R[ops[0]] = val(ops[1])
                    continue
                if op == "ld.global.f32":
                    ad = val(ops[1].strip("[]"))
                    top, off = ad >> 40, ad & ((1 << 40) - 1)
                    if off % 4:
                        _err(f"combine: misaligned load {line}")
                    e = off // 4
                    if top == 1:
                        z, r = divmod(e, MN)
                        if z >= S:
                            _err(f"combine: a load past the last slab ({line})")
                        R[ops[0]] = ("W", z, r // N, r % N)
                    elif top == 4 and epi.bias and e < N:
                        R[ops[0]] = ("bias", e)
                    elif top == 5 and epi.residual:
                        i, j = divmod(e, params["ldr"])
                        if i >= M or j >= N:
                            _err(f"combine: residual load outside its extent ({line})")
                        R[ops[0]] = ("res", i, j)
                    else:
                        _err(f"combine: a load that is not a declared operand ({line})")
                    continue
                if op == "add.rn.f32":
                    R[ops[0]] = ("add", val(ops[1]), val(ops[2]))
                    continue
                if op == "setp.le.f32":
                    if not epi.relu or ops[2] != "0f00000000":
                        _err(f"combine: not the declared relu compare: {line}")
                    R[ops[0]] = ("le0", val(ops[1]))
                    continue
                if op == "selp.f32":
                    p_, x = val(ops[3]), val(ops[2])
                    if ops[1] != "0f00000000" or p_ != ("le0", x):
                        _err(f"combine: not the declared relu select: {line}")
                    R[ops[0]] = ("relu", x)
                    continue
                if op == "call.uni":
                    if not getattr(epi, "gelu", False) or len(ops) != 3 or ops[1] != "lumen_gelu_tanh":
                        _err(f"combine: not the declared GELU call: {line}")
                    R[ops[0].strip("() ")] = ("gelu", val(ops[2].strip("() ")))
                    continue
                if op == "st.global.f32":
                    ad = val(ops[0].strip("[]"))
                    off = ad - base["p_C"]
                    if off < 0 or off % 4 or (ad >> 40) != 3:
                        _err(f"combine: store not an element of C ({line})")
                    i, j = divmod(off // 4, params["ldc"])
                    if i >= M or j >= N:
                        _err(f"combine: store to C[{i}, {j}] outside {M} x {N}")
                    if (i, j) in stores:
                        _err(f"combine: C[{i}, {j}] stored twice")
                    stores[(i, j)] = val(ops[1])
                    continue
                if op.startswith("setp"):
                    a_, c_ = val(ops[1]), val(ops[2])
                    cmp = op.split(".")[1]
                    R[ops[0]] = {"ge": a_ >= c_, "lt": a_ < c_, "eq": a_ == c_, "le": a_ <= c_,
                                 "gt": a_ > c_, "ne": a_ != c_}[cmp]
                    continue
                a = [val(x) for x in ops[1:]]
                if any(not isinstance(x, int) for x in a):
                    _err(f"combine: integer op on a float value: {line}")
                v = {"mov": lambda: a[0], "add": lambda: a[0] + a[1], "sub": lambda: a[0] - a[1],
                     "mul": lambda: a[0] * a[1], "mad": lambda: a[0] * a[1] + a[2],
                     "div": lambda: a[0] // a[1], "rem": lambda: a[0] % a[1],
                     "shl": lambda: a[0] << a[1], "min": lambda: min(a[0], a[1])}.get(b)
                if v is None:
                    _err(f"combine: op {op} not modelled")
                R[ops[0]] = v()
    if set(stores) != {(i, j) for i in range(M) for j in range(N)}:
        _err(f"combine: {M * N - len(stores)} outputs not stored")
    for (i, j), got in stores.items():
        want = ("W", 0, i, j)
        for z in range(1, S):
            want = ("add", want, ("W", z, i, j))
        if epi.bias:
            want = ("add", want, ("bias", j))
        if epi.residual:
            want = ("add", want, ("res", i, j))
        if getattr(epi, "gelu", False):
            want = ("gelu", want)
        if epi.relu:
            want = ("relu", want)
        if got != want:
            _err(f"combine: C[{i}, {j}] is not the declared {epi} of the left to right sum of {S} partials")
    return {"sizes": sizes, "seconds": round(time.perf_counter() - t0, 3)}
