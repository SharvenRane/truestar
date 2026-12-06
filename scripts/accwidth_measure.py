"""Measure the accumulator range contract (docs/ACC_WIDTH.md) on weights available offline.

    PYTHONPATH=src python scripts/accwidth_measure.py [--layers 6] [--threads 4] [--json out.json]

Weights: the 94M decoder of scripts/bench_train_llama.py (preset 94m: d 1024, 6 layers, ffn 2816,
vocab 8192) with its seeded random init (normal, std 0.02). No trained checkpoint is on this box,
so the norms below are those of random weights, not of a trained model.

1. Every linear weight quantized to int8 per channel (`quant.formats.quantize_weight`,
   int8_dyn): per output channel L1 norms of the codes, the plan against int8 activations (A = 128)
   and against int16 activations (A = 32768), with the chunk count, next to the chunk count the
   dtype worst case (127 per weight) would give.
2. Order free row sums (kernel/ordersum.py) of the model's logits and hidden states: the grid
   integers q of each row, their max and L1 in bits, against int32 and int64.
3. CPU timings, labelled "CPU dev box only, not a ranking number": int32 against int64 integer
   matmuls at the model's shapes, the tcexact digit sums and the CRT residue GEMMs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from truestar.kernel import accwidth as W
from truestar.kernel import ordersum
from truestar.quant import formats as F

ROOT = Path(__file__).resolve().parents[1]


def _llama(layers: int):
    spec = importlib.util.spec_from_file_location("bench_train_llama", ROOT / "scripts" / "bench_train_llama.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d, L, heads, ffn, vocab, seq = mod.PRESETS["94m"]
    torch.manual_seed(0)
    m = mod.Llama(d, layers or L, heads, ffn, vocab, seq).eval()
    return m, dict(d=d, layers=layers or L, heads=heads, ffn=ffn, vocab=vocab, seq=seq,
                   params_m=round(sum(p.numel() for p in m.parameters()) / 1e6, 2))


def _worst_chunks(K: int, A: int, wmax: int = 127) -> int:
    L = W.INT32_MAX // (A * wmax)
    return -(-K // L) if L else 0


def norms(model):
    rows = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        qw = F.quantize_weight(mod.weight.detach(), "int8_dyn")
        codes = qw.data
        l1 = np.array([int(v) for v in W.channel_l1(codes)], dtype=np.int64)
        N, K = codes.shape
        row = dict(layer=name, N=N, K=K, l1_min=int(l1.min()), l1_median=int(np.median(l1)),
                   l1_max=int(l1.max()), mean_abs_code=round(float(l1.mean()) / K, 2))
        for A, tag in ((W.INT8_MAG, "a8"), (32768, "a16")):
            p = W.certify(codes, A, align=64)
            row[f"{tag}_width"] = p.width
            row[f"{tag}_chunk"] = p.chunk
            row[f"{tag}_chunks"] = p.chunks
            row[f"{tag}_headroom_bits"] = round(p.headroom_bits, 2)
            row[f"{tag}_worst_case_chunks"] = _worst_chunks(K, A)
        rows.append(row)
    return rows


def row_sums(model, cfg):
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, cfg["vocab"], (2, 128), generator=g)
    hidden = []
    with torch.no_grad():
        x = model.embed(ids)
        for blk in model.blocks:
            x = blk(x, model.cos[:128], model.sin[:128])
            hidden.append(x)
        logits = model.head(model.norm(x))
    out = []
    for name, t in [("logits", logits)] + [(f"hidden_{i}", h) for i, h in enumerate(hidden)]:
        t = t.reshape(-1, t.shape[-1]).float().contiguous()
        emax = ordersum.anchor(t, -1, keepdim=True)
        q, *_ = ordersum.quantize(t, emax)
        qa = q.abs()
        mx = qa.max(dim=1).values.double()
        s = qa.sum(dim=1).double()
        out.append(dict(rows=name, n_rows=t.shape[0], terms=t.shape[1],
                        max_q_bits=round(float(torch.log2(mx.max())), 2),
                        l1_q_bits_max=round(float(torch.log2(s.max())), 2),
                        l1_q_bits_median=round(float(torch.log2(s.median())), 2),
                        rows_whose_q_fit_int32=int((s <= W.INT32_MAX).sum()),
                        int64_headroom_bits_min=round(63 - float(torch.log2(s.max())), 2)))
    return out


def _time(fn, reps=5):
    fn()
    best = math.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best * 1e3


def timings(cfg):
    from truestar.kernel import ozaki2 as O
    from truestar.kernel import tcexact as X
    rng = np.random.default_rng(0)
    out = []
    d, ffn = cfg["d"], cfg["ffn"]
    for M, K, N in ((64, d, d), (64, d, ffn), (64, ffn, d), (512, d, ffn)):
        a = torch.from_numpy(rng.integers(-127, 128, (M, K)))
        w = torch.from_numpy(rng.integers(-127, 128, (N, K)))
        cw = W.certify_weight(w, W.INT8_MAG)
        p = cw.plan
        t32 = _time(lambda: W.contract(a, cw))
        t64 = _time(lambda: a @ w.t())
        y32 = W.contract(a, cw)
        assert torch.equal(y32, a @ w.t())
        out.append(dict(case=f"int8 x int8 contraction {M}x{K}x{N}", plan=p.width, int64_ms=round(t64, 2),
                        int32_ms=round(t32, 2), speedup=round(t64 / t32, 2), bits_equal=True))
    a = rng.standard_normal((256, 1024)).astype(np.float32)
    b = rng.standard_normal((1024, 256)).astype(np.float32)

    def old_digits():
        for k0 in range(0, 1024, 64):
            da, _ = X.block_digits(a[:, k0:k0 + 64], 1)
            db, _ = X.block_digits(b[k0:k0 + 64], 0)
            (da[0] @ db[0], da[0] @ db[1] + da[1] @ db[0], da[0] @ db[2] + da[1] @ db[1] + da[2] @ db[0])

    def new_digits():
        for k0 in range(0, 1024, 64):
            da, _ = X.block_digits(a[:, k0:k0 + 64], 1)
            db, _ = X.block_digits(b[k0:k0 + 64], 0)
            X.digit_sums(da, db)

    to, tn = _time(old_digits, 3), _time(new_digits, 3)
    out.append(dict(case="tcexact digits and digit sums 256x1024x256 (16 blocks of 64)", plan="int32",
                     int64_ms=round(to, 2), int32_ms=round(tn, 2), speedup=round(to / tn, 2), bits_equal=True))
    a = rng.standard_normal((128, 2048))
    b = rng.standard_normal((2048, 128))
    n = O.moduli_for(2048, 21, 21)
    xa, _ = O.emulate_prep(a.astype(np.float32), 1, 21, False)
    xb, _ = O.emulate_prep(b.astype(np.float32), 0, 21, False)
    ra, rb = O.residues(xa, n), O.residues(xb, n)
    old = lambda: [np.mod(ra[j] @ rb[j], O.MODULI[j]) for j in range(n)]  # noqa: E731
    new = lambda: O.residue_products(ra, rb, 2048)  # noqa: E731
    assert all((x == y).all() for x, y in zip(old(), new()))
    to, tn = _time(old, 3), _time(new, 3)
    out.append(dict(case=f"CRT residue GEMMs 128x2048x128 ({n} moduli)", plan="int32", int64_ms=round(to, 2),
                    int32_ms=round(tn, 2), speedup=round(to / tn, 2), bits_equal=True))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layers", type=int, default=0, help="decoder layers (default: the preset's 6)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    model, cfg = _llama(a.layers)
    res = dict(model="bench_train_llama preset 94m, seeded random init (no trained weights on this box)",
               config=cfg, threads=a.threads, torch=torch.__version__,
               timing_label="CPU dev box only, not a ranking number",
               norms=norms(model), order_free_rows=row_sums(model, cfg), timings=timings(cfg))
    text = json.dumps(res, indent=1)
    if a.json:
        Path(a.json).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
