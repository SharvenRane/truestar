"""Launch sweep of the quantized decode's one row kernel (no grouped query heads), shapes only.

For each case (Hq = Hkv, batch, context, int8 and fp8 caches with groups of 32 tokens) every launch
of the grid (target programs, keys per inner step, warps, stages) is checked against float64 at its
first call (decode_attention's own check) and timed as a CUDA graph of 20 calls, median of
interleaved rounds; FlashInfer's fp8 decode is timed alongside when it imports (Linux).

    PYTHONPATH=src python scripts/sweep_kvq_rows.py --json out.json
"""

import argparse
import itertools
import json
import os
import statistics
import tempfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--contexts", default="1024,4096,16384")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--fmts", default="fp8,int8")
    ap.add_argument("--targets", default="256,512,1024,2048")
    ap.add_argument("--bns", default="64,128")
    ap.add_argument("--warps", default="4,8")
    ap.add_argument("--stages", default="2,3,4")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="ts_kvq_sweep_"))

    import torch
    import triton.testing
    from truestar import kvquant as KQ

    try:
        import flashinfer
        fi_version = getattr(flashinfer, "__version__", "?")
    except Exception as e:  # recorded, never hidden
        flashinfer, fi_version = None, f"import failed: {type(e).__name__}: {e}"
    props = torch.cuda.get_device_properties(0)
    print(f"gpu {props.name}, SMs {props.multi_processor_count}, torch {torch.__version__}, flashinfer {fi_version}",
          flush=True)
    D, H, PAGE = a.dim, a.heads, 16
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    def graph_of(fn, calls=20):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(calls):
                fn()
        return g

    def fi_fp8(q, k, v, B, N):
        pages = -(-N // PAGE)
        pad = pages * PAGE - N

        def paged(x):
            if pad:
                x = torch.cat([x, x.new_zeros(B, H, pad, D)], 2)
            return x.view(B, H, pages, PAGE, D).permute(0, 2, 1, 3, 4).contiguous().view(B * pages, H, PAGE, D)
        ks = (k.float().abs().amax() / 448.0).item()
        vs = (v.float().abs().amax() / 448.0).item()
        k8 = (paged(k).float() / ks).to(torch.float8_e4m3fn)
        v8 = (paged(v).float() / vs).to(torch.float8_e4m3fn)
        indptr = torch.arange(0, B + 1, dtype=torch.int32, device="cuda") * pages
        indices = torch.arange(B * pages, dtype=torch.int32, device="cuda")
        last = torch.full((B,), N - (pages - 1) * PAGE, dtype=torch.int32, device="cuda")
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, "HND", use_cuda_graph=True, use_tensor_cores=False, paged_kv_indptr_buffer=indptr,
            paged_kv_indices_buffer=indices, paged_kv_last_page_len_buffer=last)
        w.plan(indptr, indices, last, H, H, D, PAGE, pos_encoding_mode="NONE", q_data_type=torch.float16,
               kv_data_type=torch.float8_e4m3fn)
        q3 = q.view(B, H, D)
        return lambda: w.run(q3, (k8, v8), k_scale=ks, v_scale=vs)

    grid = list(itertools.product([int(x) for x in a.targets.split(",")], [int(x) for x in a.bns.split(",")],
                                  [int(x) for x in a.warps.split(",")], [int(x) for x in a.stages.split(",")]))
    rows = []
    for B in (int(x) for x in a.batches.split(",")):
        for N in (int(x) for x in a.contexts.split(",")):
            gen = torch.Generator(device="cuda").manual_seed(0)
            q = torch.randn(B, H, 1, D, device="cuda", generator=gen).half()
            k = torch.randn(B, H, N, D, device="cuda", generator=gen).half()
            v = torch.randn(B, H, N, D, device="cuda", generator=gen).half()
            for fmt in a.fmts.split(","):
                kc, vc = KQ.quantize(k, fmt, group=32), KQ.quantize(v, fmt, group=32)
                tunes, notes = {"default": None}, {}
                for t, bn, w, st in grid:
                    name = f"t{t}_bn{bn}_w{w}_s{st}"
                    tune = dict(target=t, bn=bn, warps=w, stages=st)
                    KQ._ROW_TUNE = tune
                    try:
                        KQ.decode_attention(q, kc, vc, deterministic=False)   # first call: float64 check
                        torch.cuda.synchronize()
                        tunes[name] = tune
                    except Exception as e:  # recorded, never hidden
                        notes[name] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
                graphs = {}
                for nm, tune in tunes.items():
                    KQ._ROW_TUNE = tune       # read at launch, so each graph captures its own launch
                    try:
                        graphs[nm] = graph_of(lambda: KQ.decode_attention(q, kc, vc, deterministic=False))
                    except Exception as e:  # recorded, never hidden
                        notes[nm] = f"graph capture: {type(e).__name__}: {str(e)[:160]}"
                KQ._ROW_TUNE = None
                if fmt == "fp8" and flashinfer is not None:
                    try:
                        fn = fi_fp8(q, k, v, B, N)
                        fn()
                        graphs["fi_fp8"] = graph_of(fn)
                    except Exception as e:  # recorded, never hidden
                        notes["fi_fp8"] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
                times = {nm: [] for nm in graphs}
                for _ in range(a.rounds):
                    for nm, g in graphs.items():
                        times[nm].append(triton.testing.do_bench(g.replay, warmup=3, rep=20, return_mode="median")
                                         / 20 * 1e3)
                med = {nm: statistics.median(x) for nm, x in times.items()}
                best = min((nm for nm in med if nm.startswith("t")), key=med.get)
                row = dict(B=B, N=N, H=H, D=D, fmt=fmt, median_us=med, best=best, notes=notes)
                rows.append(row)
                fi = f", fi_fp8 {med['fi_fp8']:.1f}" if "fi_fp8" in med else ""
                print(f"B{B} N{N} {fmt}: default {med['default']:.1f} us, best {best} {med[best]:.1f} us{fi}",
                      flush=True)
                for nm, msg in notes.items():
                    print(f"    {nm}: {msg}", flush=True)
                del graphs
                torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
                       "flashinfer": fi_version, "rows": rows}, f, indent=1)
    # compact: default, FlashInfer and the 8 fastest launches per case (the full grid is in --json)
    print("JSON " + json.dumps([dict(B=r["B"], N=r["N"], fmt=r["fmt"], top={k: round(v, 2) for k, v in sorted(
        r["median_us"].items(), key=lambda kv: kv[1])[:8]}, default=round(r["median_us"].get("default", -1), 2),
        fi_fp8=round(r["median_us"].get("fi_fp8", -1), 2)) for r in rows]))


if __name__ == "__main__":
    main()
