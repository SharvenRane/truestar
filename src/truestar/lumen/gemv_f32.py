"""Lumen strict float32 GEMV: M <= 8 rows, one thread per output column, in ORDER_FMA.

For a decode step (batch 1 to 8) a tiled SGEMM leaves most SMs idle: at M = 1, N = 2048 a 32 x 64
block grid is 32 blocks. Here every thread owns one column j and keeps the M row accumulators in
registers:

    acc[i] = +0.0                                   i < M
    for k = 0 .. K - 1, ascending, in groups of 4:
        a[i, k..k+3]   one 16 byte load per row (every thread reads the same words: a broadcast)
        b[k..k+3, j]   nk (a linear weight [N, K]): one 16 byte load of the thread's own row;
                       kn: four 4 byte loads, consecutive threads read consecutive words
        acc[i] = fma.rn.f32(a[i, k + t], b[k + t, j], acc[i])      t = 0, 1, 2, 3 in order
    out[i, j] = epilogue(acc[i])                    gemm_f32.Epilogue: bias, residual, relu

so each output is gemm_f32's ORDER_FMA chain, `fma_chain(k=ascending, init=+0, pad=none,
split_k=1)`, and its bits are the strict SGEMM's at every M, schedule and batch. The main loop
takes 16 k per trip (16 loads of B in flight per thread), a tail loop the last groups of 4.
`check` (below) proves it for each compiled kernel: it runs the PTX on every thread of two blocks
with symbolic float values and compares each stored value with the declared chain and epilogue.

Taken by gemm_f32.matmul and bind through a GemvConfig (the autotune tries it for M <= SMALL_M
with A stored [M, K]); K and N multiples of 4 as the SGEMM requires; no GELU epilogue.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .errors import Unsupported, ValidationError

ZERO = "0f00000000"
MAX_ROWS = 8
UNROLL = 4          # groups of 4 k per main loop trip


@dataclass(frozen=True)
class GemvConfig:
    """The GEMV schedule for exactly MR rows: ``threads`` columns per block."""
    MR: int = 1
    threads: int = 128
    TM: int = 1               # read by the SGEMM autotune (an A stored [K, M] needs TM % 4 == 0)
    body: str = "gemv"

    def check(self, b_layout: str = "nk"):
        """Refuse a GEMV config the kernel cannot run.

        Args:
            b_layout: the layout of B, ``"kn"`` or ``"nk"``.

        Raises:
            Unsupported: TS1600 when MR is outside 1 to ``MAX_ROWS``, the thread count is not whole warps
                up to 1024, or the layout is unknown.
        """
        if not 1 <= self.MR <= MAX_ROWS:
            raise Unsupported("TS1600", f"{self}: the GEMV takes 1 to {MAX_ROWS} rows")
        if self.threads % 32 or not 32 <= self.threads <= 1024:
            raise Unsupported("TS1600", f"{self}: whole warps, at most 1024 threads")
        if b_layout not in ("kn", "nk"):
            raise Unsupported("TS1600", f"b_layout {b_layout!r} (kn or nk)")

    def grid(self, M: int, N: int) -> int:
        """The number of blocks: one thread per output column.

        Args:
            M: rows (not used).
            N: columns.

        Returns:
            The block count.
        """
        return -(-N // self.threads)

    def __str__(self):
        return f"GEMV_M{self.MR}_T{self.threads}"


def generate(cfg: GemvConfig, b_layout: str, epi, arch: str = "sm_120") -> str:
    """PTX of the GEMV (entry lumen_gemm32, the SGEMM's parameter list)."""
    from .gemm import _G
    from .ptx import ptx_version
    cfg.check(b_layout)
    if getattr(epi, "gelu", False):
        raise Unsupported("TS1600", "the GEMV has no GELU epilogue")
    MR, T = cfg.MR, cfg.threads
    g = _G()
    pA, pB, pC, pBias, pRes = (g.reg("rd") for _ in range(5))
    for r_, n_ in ((pA, "p_A"), (pB, "p_B"), (pC, "p_C"), (pBias, "p_bias"), (pRes, "p_res")):
        g(f"ld.param.u64 {r_}, [{n_}];")
        g(f"cvta.to.global.u64 {r_}, {r_};")
    rN, rK, lda, ldb, ldc, ldr = (g.reg("r") for _ in range(6))
    for r_, n_ in ((rN, "N"), (rK, "K"), (lda, "lda"), (ldb, "ldb"), (ldc, "ldc"), (ldr, "ldr")):
        g(f"ld.param.u32 {r_}, [{n_}];")
    tid, j = g.reg("r"), g.reg("r")
    g(f"mov.u32 {tid}, %tid.x;")
    g(f"mov.u32 {j}, %ctaid.x;")
    g(f"mad.lo.u32 {j}, {j}, {T}, {tid};")
    p = g.reg("p")
    g(f"setp.ge.u32 {p}, {j}, {rN};")
    g(f"@{p} bra LUMEN_DONE;")
    acc = [g.reg("f") for _ in range(MR)]
    for a in acc:
        g(f"mov.f32 {a}, {ZERO};")
    # row pointers of A and the column pointer of B (advanced by the k loop)
    pa = []
    for i in range(MR):
        r, t = g.reg("rd"), g.reg("r")
        g(f"mul.lo.u32 {t}, {lda}, {i};")
        g(f"mul.wide.u32 {r}, {t}, 4;")
        g(f"add.s64 {r}, {r}, {pA};")
        pa.append(r)
    pb, bstep = g.reg("rd"), g.reg("rd")
    if b_layout == "nk":                      # row j of B [N, K]: k contiguous
        g(f"mul.wide.u32 {pb}, {j}, {ldb};")
        g(f"shl.b64 {pb}, {pb}, 2;")
        g(f"add.s64 {pb}, {pb}, {pB};")
    else:                                     # column j of B [K, N]: k at stride ldb
        g(f"mul.wide.u32 {pb}, {j}, 4;")
        g(f"add.s64 {pb}, {pb}, {pB};")
        g(f"mul.wide.u32 {bstep}, {ldb}, 4;")
    kk = g.reg("r")
    g(f"mov.u32 {kk}, 0;")

    def group(off: int):
        """k .. k + 3 at byte offset off (k = kk + off / 4) from the current pointers."""
        av = []
        for i in range(MR):
            v = [g.reg("f") for _ in range(4)]
            g(f"ld.global.v4.f32 {{{', '.join(v)}}}, [{pa[i]}+{off}];")
            av.append(v)
        if b_layout == "nk":
            bv = [g.reg("f") for _ in range(4)]
            g(f"ld.global.v4.f32 {{{', '.join(bv)}}}, [{pb}+{off}];")
        else:
            bv = []
            for t in range(4):
                v, ad = g.reg("f"), g.reg("rd")
                g(f"mul.wide.u32 {ad}, {ldb}, {off + 4 * t};")
                g(f"add.s64 {ad}, {ad}, {pb};")
                g(f"ld.global.f32 {v}, [{ad}];")
                bv.append(v)
        return av, bv

    def fmas(av, bv):
        for t in range(4):
            for i in range(MR):
                g(f"fma.rn.f32 {acc[i]}, {av[i][t]}, {bv[t]}, {acc[i]};")

    def advance(nk: int):
        g(f"add.u32 {kk}, {kk}, {nk};")
        for r in pa:
            g(f"add.s64 {r}, {r}, {4 * nk};")
        if b_layout == "nk":
            g(f"add.s64 {pb}, {pb}, {4 * nk};")
        else:
            t = g.reg("rd")
            g(f"mul.lo.u64 {t}, {bstep}, {nk};")
            g(f"add.s64 {pb}, {pb}, {t};")

    # main loop: UNROLL groups (16 k) per trip, every load issued before the first fma
    lim, pm = g.reg("r"), g.reg("p")
    g.label("LUMEN_MAIN")
    g(f"add.u32 {lim}, {kk}, {4 * UNROLL};")
    g(f"setp.gt.u32 {pm}, {lim}, {rK};")
    g(f"@{pm} bra LUMEN_TAIL;")
    loads = [group(16 * u) for u in range(UNROLL)]
    for av, bv in loads:
        fmas(av, bv)
    advance(4 * UNROLL)
    g("bra LUMEN_MAIN;")
    # tail: groups of 4 (K is a multiple of 4)
    pt = g.reg("p")
    g.label("LUMEN_TAIL")
    g(f"setp.ge.u32 {pt}, {kk}, {rK};")
    g(f"@{pt} bra LUMEN_EPI;")
    fmas(*group(0))
    advance(4)
    g("bra LUMEN_TAIL;")
    g.label("LUMEN_EPI")
    bias = None
    if epi.bias:
        bias, ad = g.reg("f"), g.reg("rd")
        g(f"mul.wide.u32 {ad}, {j}, 4;")
        g(f"add.s64 {ad}, {ad}, {pBias};")
        g(f"ld.global.f32 {bias}, [{ad}];")
    for i in range(MR):
        x = acc[i]
        if bias is not None:
            n = g.reg("f")
            g(f"add.rn.f32 {n}, {x}, {bias};")
            x = n
        if epi.residual:
            r, n, ad, t = g.reg("f"), g.reg("f"), g.reg("rd"), g.reg("r")
            g(f"mad.lo.u32 {t}, {ldr}, {i}, {j};")
            g(f"mul.wide.u32 {ad}, {t}, 4;")
            g(f"add.s64 {ad}, {ad}, {pRes};")
            g(f"ld.global.f32 {r}, [{ad}];")
            g(f"add.rn.f32 {n}, {x}, {r};")
            x = n
        if epi.relu:
            pr, n = g.reg("p"), g.reg("f")
            g(f"setp.le.f32 {pr}, {x}, {ZERO};")
            g(f"selp.f32 {n}, {ZERO}, {x}, {pr};")
            x = n
        t, ad = g.reg("r"), g.reg("rd")
        g(f"mad.lo.u32 {t}, {ldc}, {i}, {j};")
        g(f"mul.wide.u32 {ad}, {t}, 4;")
        g(f"add.s64 {ad}, {ad}, {pC};")
        g(f"st.global.f32 [{ad}], {x};")
    g.label("LUMEN_DONE")
    g("ret;")
    head = [f".version {ptx_version(arch)}", f".target {arch}", ".address_size 64", "",
            f"// Lumen float32 GEMV b_{b_layout}, {cfg}",
            "// declared order: fma_chain(k=ascending, init=+0, pad=none, split_k=1), step fma.rn.f32",
            f"// declared epilogue: {epi}", "",
            ".visible .entry lumen_gemm32(",
            "    .param .u64 p_A, .param .u64 p_B, .param .u64 p_C,",
            "    .param .u32 M, .param .u32 N, .param .u32 K,",
            "    .param .u32 lda, .param .u32 ldb, .param .u32 ldc,",
            "    .param .u64 p_bias, .param .u64 p_res, .param .u32 ldr)",
            f".maxntid {T}, 1, 1", "{",
            f"    .reg .b32 %r<{g.n['r'] + 1}>;", f"    .reg .b64 %rd<{g.n['rd'] + 1}>;",
            f"    .reg .pred %p<{g.n['p'] + 1}>;", f"    .reg .f32 %f<{g.n['f'] + 1}>;"]
    return "\n".join(head + g.lines + ["}", ""])


# ====================================================================== validator

_LINE = re.compile(r"^\s*(?:@(!?%\w+)\s+)?([a-z][\w.:]*)\s*(.*?);\s*$")
_FLOAT = re.compile(r"\.(approx|ftz|f16|f64|bf16)\b|\.f32\b")
_ALLOWED_FLOAT = {"mov.f32", "ld.global.f32", "ld.global.v4.f32", "fma.rn.f32", "add.rn.f32", "setp.le.f32",
                  "selp.f32", "st.global.f32"}
_BASE = {"p_A": 1 << 40, "p_B": 2 << 40, "p_C": 3 << 40, "p_bias": 4 << 40, "p_res": 5 << 40}


def _fail(msg: str):
    raise ValidationError("TS1603", f"GEMV validation: {msg}")


def _split(s: str) -> List[str]:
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


def check(ptx: str, cfg: GemvConfig, b_layout: str, epi, sizes: Tuple[int, int] = None) -> Dict:
    """Run the PTX on every thread of every block for M = cfg.MR, N columns (default two blocks,
    the second ragged) and K (default 2 main loop trips and 3 tail groups): integer registers
    concrete, float registers expression trees, loads decoded from the declared operand layout.
    Every C[i, j] must be stored once, inside its extent, with the value epilogue(fma chain over k
    ascending from +0 of A[i, k] and B[k, j]). Float ops are a whitelist. Raises ValidationError
    (TS1603)."""
    T = cfg.threads
    N, K = sizes or (T + 12, 16 * UNROLL * 2 + 12)
    M = cfg.MR
    p = {"M": M, "N": N, "K": K, "lda": K + 4, "ldb": (K + 8) if b_layout == "nk" else (N + 8),
         "ldc": N + 4, "ldr": N + 12}
    prog, labels, body = [], {}, False
    for raw in ptx.splitlines():
        s = raw.strip()
        if s == "{" and not body:
            body = True
            continue
        if body and s == "}":
            break
        if not body or not s or s.startswith(".reg") or s.startswith("//"):
            continue
        if s.endswith(":"):
            labels[s[:-1]] = len(prog)
            continue
        mt = _LINE.match(s)
        if not mt:
            _fail(f"cannot parse {s}")
        op = mt.group(2)
        if _FLOAT.search(op) and op not in _ALLOWED_FLOAT:
            _fail(f"float op outside the declared chain and epilogue: {s}")
        prog.append((mt.group(1), op, _split(mt.group(3)), s))
    stores: Dict[Tuple[int, int], object] = {}
    for cta in range(-(-N // T)):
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
                    _fail(f"register {tok} read before it is written")
                if tok == ZERO:
                    return ("zero",)
                return int(tok, 0)

            def addr(tok):
                inner = tok.strip("[]")
                if "+" in inner:
                    r, off = inner.split("+")
                    return val(r) + int(off)
                return val(inner)

            def leaf(ad, line):
                top, off = ad >> 40, ad & ((1 << 40) - 1)
                if off % 4:
                    _fail(f"misaligned load {line}")
                e = off // 4
                if top == 1:
                    i, k = divmod(e, p["lda"])
                    if i >= M or k >= K:
                        _fail(f"A[{i}, {k}] outside {M} x {K} ({line})")
                    return ("A", i, k)
                if top == 2:
                    if b_layout == "nk":
                        jj, k = divmod(e, p["ldb"])
                    else:
                        k, jj = divmod(e, p["ldb"])
                    if jj >= N or k >= K:
                        _fail(f"B[{k}, {jj}] outside {K} x {N} ({line})")
                    return ("B", k, jj)
                if top == 4 and epi.bias and e < N:
                    return ("bias", e)
                if top == 5 and epi.residual:
                    i, jj = divmod(e, p["ldr"])
                    if i >= M or jj >= N:
                        _fail(f"residual load outside its extent ({line})")
                    return ("res", i, jj)
                _fail(f"a load that is not a declared operand ({line})")

            pc, steps = 0, 0
            while pc < len(prog):
                steps += 1
                if steps > 200000:
                    _fail("step limit reached")
                pr, op, ops, line = prog[pc]
                pc += 1
                if pr:
                    pv = val(pr.lstrip("!"))
                    if not isinstance(pv, bool):
                        _fail(f"a data dependent predicate: {line}")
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
                    R[ops[0]] = _BASE[name] if name in _BASE else p[name]
                    continue
                if op.startswith("cvta"):
                    R[ops[0]] = val(ops[1])
                    continue
                if op == "mov.f32":
                    if ops[1] != ZERO:
                        _fail(f"a float constant other than +0: {line}")
                    R[ops[0]] = ("zero",)
                    continue
                if op == "ld.global.v4.f32":
                    regs = [x.strip() for x in ops[0].strip("{}").split(",")]
                    ad = addr(ops[1])
                    if (ad & ((1 << 40) - 1)) % 16:
                        _fail(f"a 16 byte load not 16 byte aligned ({line})")
                    for q, r in enumerate(regs):
                        R[r] = leaf(ad + 4 * q, line)
                    continue
                if op == "ld.global.f32":
                    R[ops[0]] = leaf(addr(ops[1]), line)
                    continue
                if op == "fma.rn.f32":
                    R[ops[0]] = ("fma", val(ops[1]), val(ops[2]), val(ops[3]))
                    continue
                if op == "add.rn.f32":
                    R[ops[0]] = ("add", val(ops[1]), val(ops[2]))
                    continue
                if op == "setp.le.f32":
                    if not epi.relu or ops[2] != ZERO:
                        _fail(f"not the declared relu compare: {line}")
                    R[ops[0]] = ("le0", val(ops[1]))
                    continue
                if op == "selp.f32":
                    x = val(ops[2])
                    if ops[1] != ZERO or val(ops[3]) != ("le0", x):
                        _fail(f"not the declared relu select: {line}")
                    R[ops[0]] = ("relu", x)
                    continue
                if op == "st.global.f32":
                    ad = addr(ops[0])
                    off = ad - _BASE["p_C"]
                    if (ad >> 40) != 3 or off < 0 or off % 4:
                        _fail(f"a store that is not an element of C ({line})")
                    i, jj = divmod(off // 4, p["ldc"])
                    if i >= M or jj >= N:
                        _fail(f"store to C[{i}, {jj}] outside {M} x {N}")
                    if (i, jj) in stores:
                        _fail(f"C[{i}, {jj}] stored twice")
                    stores[(i, jj)] = val(ops[1])
                    continue
                if op.startswith("setp"):
                    a_, c_ = val(ops[1]), val(ops[2])
                    R[ops[0]] = {"ge": a_ >= c_, "lt": a_ < c_, "gt": a_ > c_, "le": a_ <= c_,
                                 "eq": a_ == c_, "ne": a_ != c_}[op.split(".")[1]]
                    continue
                a = [val(x) for x in ops[1:]]
                if any(not isinstance(x, int) or isinstance(x, bool) for x in a):
                    _fail(f"integer op on a float value: {line}")
                v = {"mov": lambda: a[0], "add": lambda: a[0] + a[1], "mul": lambda: a[0] * a[1],
                     "mad": lambda: a[0] * a[1] + a[2], "shl": lambda: a[0] << a[1]}.get(b)
                if v is None:
                    _fail(f"op {op} not modelled")
                R[ops[0]] = v()
    if set(stores) != {(i, jj) for i in range(M) for jj in range(N)}:
        _fail(f"{M * N - len(stores)} outputs not stored")
    for (i, jj), got in stores.items():
        want = ("zero",)
        for k in range(K):
            want = ("fma", ("A", i, k), ("B", k, jj), want)
        if epi.bias:
            want = ("add", want, ("bias", jj))
        if epi.residual:
            want = ("add", want, ("res", i, jj))
        if epi.relu:
            want = ("relu", want)
        if got != want:
            _fail(f"C[{i}, {jj}] is not the declared chain and epilogue {epi}")
    return {"sizes": (M, N, K), "stores": len(stores),
            "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest()[:16]}
