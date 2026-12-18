"""Fused multiply add audit over the Lumen kernel corpus (roadmap 05-35), no GPU needed.

Generates the PTX of every shipped Lumen generator family for one arch (half precision GEMM
configs, float32 GEMM strict and TF32 configs, GEMV, decode attention, the tap conv layer
configs), assembles each with the pinned ptxas (Triton's, or TRUESTAR_PTXAS) and its flags, and runs
lumen.fuseaudit on the cubin (with the split copy for looping kernels). Prints one line per kernel
and a summary; exits 1 when any kernel has an unexplained fused multiply add.

    PYTHONPATH=src python scripts/lumen_fma_audit.py --arch sm_89 [--json out.json]
    PYTHONPATH=src python scripts/lumen_fma_audit.py --triton-cache $TRITON_CACHE_DIR   # Truestar's Triton kernels
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time


def _corpus(arch):
    from truestar.lumen import conv, decode, gemm, gemm_f32, gemv_f32
    for name, cfg in gemm.CONFIGS.items():
        for dt in gemm.DTYPES:
            for bl in ("kn", "nk"):
                for od in (dt, "float32"):
                    yield f"gemm/{name}/{dt}/{bl}/{od}", lambda c=cfg, d=dt, b=bl, o=od: gemm.generate(c, d, b, o, arch)
    for name, cfg in gemm_f32.SCONFIGS.items():
        for bl in ("kn", "nk"):
            yield f"sgemm_fma/{name}/{bl}", lambda c=cfg, b=bl: gemm_f32.generate(c, "fma", b, arch=arch)
    for name, cfg in gemm_f32.TCONFIGS.items():
        for bl in ("kn", "nk"):
            yield f"sgemm_tf32/{name}/{bl}", lambda c=cfg, b=bl: gemm_f32.generate(c, "tf32", b, arch=arch)
    yield "sgemm_combine", lambda: gemm_f32.generate_combine(arch=arch)
    for mr in (1, 2, 4, 8):
        for bl in ("kn", "nk"):
            yield f"gemv/MR{mr}/{bl}", lambda m=mr, b=bl: gemv_f32.generate(gemv_f32.GemvConfig(MR=m), b,
                                                                          gemm_f32.PLAIN, arch)
    for D in decode.HEAD_DIMS:
        for dt in decode.DTYPES:
            yield f"decode/D{D}/{dt}", lambda d=D, t=dt: decode.generate(d, t, decode.CONFIGS[d], arch)
    for key, cfg in conv.LAYER_CONFIGS.items():
        C, O, H, W, KH, KW, sh, sw = key
        OH, OW = (H + 2 * (KH // 2) - KH) // sh + 1, (W + 2 * (KW // 2) - KW) // sw + 1
        geo = conv.ConvGeom(C, O, H, W, OH, OW, KH, KW, sh, sw, KH // 2, KW // 2)
        for dt in ("float16", "bfloat16"):
            yield f"conv/{C}x{O}x{H}/{KH}s{sh}/{dt}", lambda g=geo, c=cfg, d=dt: conv.generate(g, c, d, d, False, arch)


def _triton_cache(root):
    """(name, ptx text, cubin bytes, arch) of every Triton kernel in a cache folder compiled with
    fp fusion off (Truestar's launches: triton_backend.FP_FUSION); other kernels are not Truestar's."""
    import glob
    import os
    for meta in sorted(glob.glob(os.path.join(root, "*", "*.json"))):
        base = meta[:-5]
        if not (os.path.exists(base + ".ptx") and os.path.exists(base + ".cubin")):
            continue
        try:
            with open(meta) as f:
                md = json.load(f)
        except (OSError, ValueError):
            continue
        if md.get("enable_fp_fusion", True):
            continue
        with open(base + ".ptx") as f:
            text = f.read()
        m = re.search(r"^\s*\.target\s+(sm_\w+)", text, re.M)
        if m is None:
            continue
        with open(base + ".cubin", "rb") as f:
            image = f.read()
        yield f"triton/{os.path.basename(base)}/{os.path.basename(os.path.dirname(base))[:12]}", text, image, m.group(1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--json", default=None)
    ap.add_argument("--verbose", action="store_true", help="one line per kernel (default: only failures)")
    ap.add_argument("--triton-cache", default=None,
                    help="audit the Triton kernels of this cache folder (fp fusion off) instead of the Lumen corpus")
    a = ap.parse_args(argv)
    from truestar.lumen import fuseaudit, gemm
    pa = gemm.ptxas()
    if pa is None:
        print("no pinned ptxas (Triton's bundled one or TRUESTAR_PTXAS)")
        return 2
    tool = fuseaudit.disassembler()
    print(f"ptxas {pa[1]} ({pa[0]}), disassembler {tool}, arch {a.arch}, flags {' '.join(gemm.ASSEMBLE_FLAGS)}")
    rows, bad, counts = [], 0, {}
    if a.triton_cache:
        items = ((n, (lambda t=t: t), img, arch) for n, t, img, arch in _triton_cache(a.triton_cache))
    else:
        items = ((n, g, None, a.arch) for n, g in _corpus(a.arch))
    for name, gen, image, arch in items:
        t0 = time.perf_counter()
        try:
            text = gen()
        except Exception as e:                     # a generator that refuses this arch or config
            rows.append({"kernel": name, "status": f"not generated: {type(e).__name__}: {str(e)[:120]}"})
            print(f"{name:44s} not generated ({type(e).__name__})")
            continue
        try:
            if image is None:
                image, _log = gemm._ptxas_run(text, arch, pa)
            rec = fuseaudit.audit(text, image, reassemble=lambda t, ar=arch: gemm._ptxas_run(t, ar, pa)[0])
        except Exception as e:
            rows.append({"kernel": name, "status": f"not assembled: {str(e)[:160]}"})
            print(f"{name:44s} not assembled: {str(e)[:100]}")
            continue
        rec["kernel"], rec["seconds"] = name, round(time.perf_counter() - t0, 3)
        rows.append(rec)
        for k, v in rec.get("verdict", {}).items():
            counts[(k, v)] = counts.get((k, v), 0) + 1
        bad += bool(rec["unexplained"])
        if a.verbose or rec["unexplained"]:
            print(f"{name:44s} {rec['status']:9s} ptx {rec['ptx']} sass {rec.get('sass')} "
                  f"split {rec.get('split_sass')} loops {rec.get('loops')} expand {rec.get('expand')} -> "
                  f"{rec.get('verdict')}")
    audited = sum(1 for r in rows if r.get("status") == "checked")
    print(f"\nkernels {len(rows)}, audited {audited}, with an unexplained fused multiply add {bad}")
    for (k, v), n in sorted(counts.items()):
        print(f"  {k} {v}: {n}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"arch": a.arch, "ptxas": pa[1], "rows": rows}, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
