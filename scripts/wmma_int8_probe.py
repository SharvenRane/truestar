"""Exact int8 block contraction probe (ROADMAP 06-08, B4): does the GPU's int8 matrix instruction (RDNA3
``v_wmma_i32_16x16x16_iu8``, CDNA ``v_mfma_i32_*_i8``, NVIDIA ``mma.sync ... s8.s8.s32``) compute
D = A @ B + C exactly in int32, and what does it do past the int32 range?

    python scripts/wmma_int8_probe.py run --out probe_int8_<gpu>.json [--tiles 4096] [--tile 16] [--k 16,32,64]
    python scripts/wmma_int8_probe.py selftest --out FILE      # CPU: an exact numpy device stands in

One Triton program per tile computes ``tl.dot(a, b, c)`` with int8 a and b and an int32 c over the whole K
extent; the result is compared with the exact product sum in int64. Three sets:

* random: int8 operands uniform in [-128, 127], c uniform in [-2**20, 2**20] (no overflow possible);
* extremes: every operand -128 (the largest product, 2**14 per term) or 127, mixed signs, c = 0;
* overflow: c near +-(2**31 - 1) with products that push past it; the record says whether the device
  wraps modulo 2**32 (the int32 add of the model), saturates, or does something else. Recorded, not gated.

The record names the matrix instructions in the compiled code (AMD: rocm.matrix_ops of the assembly;
NVIDIA: the mma lines of the PTX), so a run where Triton did not use the matrix unit says so
(``matrix_unit_used`` false) instead of passing silently. Exit 0 when random and extremes are bitwise exact
and the matrix unit was used, 1 otherwise, 2 when no GPU is visible.
"""
import argparse
import json
import os
import platform
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

INT32_MAX = 2 ** 31 - 1


def exact(a, b, c):
    """D = A @ B + C in int64 (a, b: (T, M, K) and (T, K, M) int8; c: (T, M, M) int32)."""
    return np.einsum("tik,tkj->tij", a.astype(np.int64), b.astype(np.int64)) + c.astype(np.int64)


def wrap32(x):
    return ((x.astype(np.int64) + 2 ** 31) % 2 ** 32 - 2 ** 31).astype(np.int64)


def sets(rng, tiles, M, K):
    """The three operand sets: {name: (a, b, c)}."""
    out = {}
    a = rng.integers(-128, 128, (tiles, M, K), dtype=np.int64).astype(np.int8)
    b = rng.integers(-128, 128, (tiles, K, M), dtype=np.int64).astype(np.int8)
    c = rng.integers(-2 ** 20, 2 ** 20 + 1, (tiles, M, M), dtype=np.int64).astype(np.int32)
    out["random"] = (a, b, c)
    vals = np.array([-128, 127], dtype=np.int8)
    pa = rng.integers(0, 2, (tiles, M, K))
    pb = rng.integers(0, 2, (tiles, K, M))
    a2, b2 = vals[pa], vals[pb]
    a2[0], b2[0] = -128, -128                      # tile 0: every term 2**14, the largest sum
    out["extremes"] = (a2, b2, np.zeros((tiles, M, M), np.int32))
    a3 = np.full((tiles, M, K), -128, np.int8)
    b3 = np.full((tiles, K, M), -128, np.int8)
    c3 = np.where(rng.integers(0, 2, (tiles, M, M)) == 1, INT32_MAX - 2 ** 13, -INT32_MAX + 2 ** 13).astype(np.int32)
    b3[:, :, ::2] = 127                             # half the columns push down, half up
    out["overflow"] = (a3, b3, c3)
    return out


def triton_device(tile: int):
    """``run(a, b, c) -> d`` on the attached GPU through one Triton program per tile, and ``seen()``: the
    matrix instructions of the last compiled kernel."""
    import torch
    import triton
    import triton.language as tl

    seen = {}
    amd = bool(getattr(torch.version, "hip", None))

    @triton.jit
    def _tsi8_tile(a_ptr, b_ptr, c_ptr, d_ptr, M: tl.constexpr, K: tl.constexpr):
        t = tl.program_id(0)
        i = tl.arange(0, M)
        k = tl.arange(0, K)
        a = tl.load(a_ptr + t * M * K + i[:, None] * K + k[None, :])
        b = tl.load(b_ptr + t * K * M + k[:, None] * M + i[None, :])
        c = tl.load(c_ptr + t * M * M + i[:, None] * M + i[None, :])
        d = tl.dot(a, b, c)
        tl.store(d_ptr + t * M * M + i[:, None] * M + i[None, :], d)

    def run(a, b, c):
        T, M, K = a.shape
        ta, tb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
        tc = torch.from_numpy(c).cuda()
        d = torch.empty((T, M, M), dtype=torch.int32, device="cuda")
        kw = {"matrix_instr_nonkdim": tile} if amd else {}
        k = _tsi8_tile[(T,)](ta, tb, tc, d, M=M, K=K, **kw)
        torch.cuda.synchronize()
        seen.clear()
        if amd:
            from truestar.kernel import rocm
            seen.update(rocm.matrix_ops(k.asm.get("amdgcn", "")))
        else:
            for m in re.findall(r"\b(mma\.sync\.[\w.]+|wgmma\.[\w.]+)", k.asm.get("ptx", "")):
                seen[m] = seen.get(m, 0) + 1
        return d.cpu().numpy().astype(np.int64)

    return run, lambda: dict(seen)


def probe(run, seen, rng, tiles, M, ks):
    rows = []
    for K in ks:
        for name, (a, b, c) in sets(rng, tiles, M, K).items():
            want = exact(a, b, c)
            got = run(a, b, c)
            row = {"K": K, "set": name, "elements": int(want.size), "matrix_instructions": seen()}
            if name == "overflow":
                over = (want > INT32_MAX) | (want < -INT32_MAX - 1)
                row["overflowing"] = int(over.sum())
                row["wraps"] = bool(np.array_equal(got, wrap32(want)))
                row["saturates"] = bool(np.array_equal(got, np.clip(want, -INT32_MAX - 1, INT32_MAX)))
                row["behaviour"] = "wrap" if row["wraps"] else "saturate" if row["saturates"] else "other"
            else:
                bad = got != want
                row["mismatches"] = int(bad.sum())
                if bad.any():
                    i = np.argwhere(bad)[0]
                    row["first"] = {"index": [int(x) for x in i], "got": int(got[tuple(i)]), "want": int(want[tuple(i)])}
            rows.append(row)
            print(f"K {K:3d} {name:9s} " + (f"behaviour {row['behaviour']} ({row['overflowing']} past int32)"
                                             if name == "overflow" else f"mismatches {row['mismatches']} of {row['elements']}")
                  + f"  {row['matrix_instructions']}", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("run", "selftest"):
        p = sub.add_parser(n)
        p.add_argument("--out", required=True)
        p.add_argument("--tiles", type=int, default=4096 if n == "run" else 8)
        p.add_argument("--tile", type=int, default=16)
        p.add_argument("--k", default="16,32,64")
        p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ks = [int(x) for x in a.k.split(",") if x]
    rng = np.random.default_rng(a.seed)
    meta = {"host": platform.node(), "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "tile": a.tile, "tiles": a.tiles}
    if a.cmd == "selftest":
        rows = probe(lambda x, y, z: wrap32(exact(x, y, z)), lambda: {"numpy": 1}, rng, a.tiles, a.tile, ks)
        meta["device"] = "numpy (selftest)"
    else:
        import torch
        if not torch.cuda.is_available():
            print("no GPU visible to torch")
            return 2
        import triton
        meta.update(device=torch.cuda.get_device_name(0), torch=torch.__version__, triton=triton.__version__,
                    hip=getattr(torch.version, "hip", None))
        if meta["hip"]:
            from truestar.kernel import rocm
            meta["arch"] = rocm.current_target().arch
        else:
            cap = torch.cuda.get_device_capability(0)
            meta["arch"] = f"sm_{cap[0]}{cap[1]}"
        run, seen = triton_device(a.tile)
        rows = probe(run, seen, rng, a.tiles, a.tile, ks)
    gated = [r for r in rows if r["set"] != "overflow"]
    used = all(r["matrix_instructions"] for r in rows)
    ok = used and all(r["mismatches"] == 0 for r in gated)
    doc = {**meta, "rows": rows, "matrix_unit_used": used, "exact": all(r["mismatches"] == 0 for r in gated),
           "overflow": sorted({r["behaviour"] for r in rows if r["set"] == "overflow"}), "pass": ok}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(f"int8 block contraction on {doc['device']}: {'EXACT' if doc['exact'] else 'NOT EXACT'}, matrix unit "
          f"{'used' if used else 'NOT used'}, past int32: {doc['overflow']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
