"""bf16 cross vendor training trajectory (ROADMAP 05-27): one small GPT trained for a few hundred to 1,000
steps under same_bits on each GPU, with a hash of the whole carried state (weights, optimizer moments, step)
at the end of every segment; the two GPUs must give equal hashes at every segment.

    # one GPU (any vendor): writes OUT.json with the per segment hashes and every step's loss bits
    python scripts/trajectory_xvendor.py run --device cuda --dtype bfloat16 --steps 1000 --segment 100 --out OUT.json
    # compare two runs (exit 0 when every segment hash is equal)
    python scripts/trajectory_xvendor.py compare A.json B.json
    # on the G14, both GPUs at once (tools/g14_pair_run.sh): the AMD side waits for the NVIDIA file, then compares
    bash tools/g14_pair_run.sh <commit> --nv scripts/trajectory_xvendor.py run --out ..\\out\\traj_nv.json \\
        --amd scripts/trajectory_xvendor.py run --out ..\\out\\traj_amd.json --compare-with ..\\out\\traj_nv.json

What makes the two runs start equal: the weights and the batches come from sha256 words (``_words``), not
from torch's host random draws, which differ between platforms and builds. The model is the Llama of
scripts/bench_train_llama.py (RMSNorm, RoPE, SwiGLU; preset ``small`` by default), the step is
``build_train_step(..., CausalLM(), AdamW)`` compiled by ``CompiledTrainStep(..., same_bits=True)`` in the
working dtype (bfloat16 by default: a mixed step with float32 master weights). The first call of the
compiled step is checked against the float64 reference by the compiler itself (its first call check;
``TRUESTAR_VERIFY=0`` would turn it off, and the record says whether it was on).

Hash of a segment: sha256 over the carried state in name order (name, dtype, shape, bytes).
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _words(tag: str, n: int) -> np.ndarray:
    """n uint32 words from sha256 of (tag, block): the same on every platform."""
    out = bytearray()
    blk = 0
    while len(out) < 4 * n:
        out += hashlib.sha256(f"trajectory_xvendor|{tag}|{blk}".encode()).digest()
        blk += 1
    return np.frombuffer(bytes(out[:4 * n]), dtype="<u4").astype(np.int64)


def portable_init(model, seed: int):
    """Overwrite every floating parameter with values from sha256 words: multiples of 2**-16 in
    [-2**-5, 2**-5), exact in float32; norm parameters (1 d, named ``*norm*``) are 1 (weights) and 0 (biases)."""
    import torch
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if "norm" in name and p.dim() == 1:
                p.fill_(1.0 if name.endswith("weight") else 0.0)
                continue
            w = _words(f"{seed}|w|{name}", p.numel())
            v = ((w % 4096) - 2048).astype(np.float32) * np.float32(2.0 ** -16)
            p.copy_(torch.from_numpy(v).reshape(p.shape).to(p.dtype))
    return model


def batch(seed: int, step: int, rows: int, seq: int, vocab: int):
    """The step's tokens (the target is the input: a causal LM)."""
    import torch
    w = _words(f"{seed}|b|{step}", rows * seq)
    t = torch.from_numpy(w % vocab).reshape(rows, seq)
    return t, t


def state_hash(state) -> str:
    """sha256 over the carried state in name order (name, dtype, shape, raw bytes)."""
    import torch
    h = hashlib.sha256()
    for n in sorted(state):
        t = state[n].detach().cpu().contiguous()
        h.update(f"{n}|{t.dtype}|{tuple(t.shape)}|".encode())
        if t.numel():
            h.update((t.to(torch.uint8) if t.dtype == torch.bool else t).view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _bits(x) -> str:
    return np.float32(float(x)).view(np.uint32).item().to_bytes(4, "big").hex()


def run(a) -> dict:
    import torch
    from torch.export import Dim

    from bench_train_llama import LR, PRESETS, Llama
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep

    d, layers, heads, ffn, vocab, seq = PRESETS[a.preset]
    seq = a.seq or seq
    torch.manual_seed(0)
    model = portable_init(Llama(d, layers, heads, ffn, vocab, seq), a.seed)
    x0, _ = batch(a.seed, 0, a.rows, seq, vocab)
    t0 = time.perf_counter()
    prog = ir.import_module(copy.deepcopy(model).eval(), (x0[:2],), dynamic_shapes=({0: Dim("B", max=256)},))
    step = T.build_train_step(prog, T.CausalLM(), T.AdamW(LR, weight_decay=0.01), params=model)
    cs = CompiledTrainStep(step, a.device, a.dtype, accept_ill_conditioned=True,
                           **({"same_bits": True} if not a.no_same_bits else {}))
    rec = {"device": a.device, "device_name": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
           "torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "dtype": a.dtype,
           "same_bits": not a.no_same_bits, "preset": a.preset, "seq": seq, "rows": a.rows, "seed": a.seed,
           "steps": a.steps, "segment": a.segment, "first_call_check": os.environ.get("TRUESTAR_VERIFY", "1") != "0",
           "host": platform.node(), "build_seconds": round(time.perf_counter() - t0, 1),
           "start_hash": state_hash(cs.carried_state()), "segments": [], "loss_bits": []}
    t1 = time.perf_counter()
    for s in range(a.steps):
        x, y = batch(a.seed, s, a.rows, seq, vocab)
        loss, gnorm, nonfinite = cs(x.to(a.device), y.to(a.device), lr=LR)
        rec["loss_bits"].append(_bits(loss))
        if (s + 1) % a.segment == 0 or s + 1 == a.steps:
            rec["segments"].append({"step": s + 1, "hash": state_hash(cs.carried_state()), "loss": float(loss),
                                    "grad_norm": float(gnorm), "seconds": round(time.perf_counter() - t1, 1)})
            print(f"step {s + 1}: {rec['segments'][-1]['hash'][:16]} loss {float(loss):.6f}", flush=True)
    rec["seconds"] = round(time.perf_counter() - t1, 1)
    return rec


def compare(A: dict, B: dict) -> dict:
    """Segment by segment comparison of two run records (the setup must match)."""
    keys = ("dtype", "same_bits", "preset", "seq", "rows", "seed", "steps", "segment")
    setup = {k: (A.get(k), B.get(k)) for k in keys if A.get(k) != B.get(k)}
    segs = []
    first = None
    for sa, sb in zip(A["segments"], B["segments"]):
        eq = sa["step"] == sb["step"] and sa["hash"] == sb["hash"]
        segs.append({"step": sa["step"], "equal": eq})
        if not eq and first is None:
            first = sa["step"]
    first_loss = next((i for i, (x, y) in enumerate(zip(A["loss_bits"], B["loss_bits"])) if x != y), None)
    ok = not setup and A["start_hash"] == B["start_hash"] and bool(segs) and first is None \
        and len(A["segments"]) == len(B["segments"])
    return {"equal": ok, "setup_differs": setup, "start_equal": A["start_hash"] == B["start_hash"],
            "segments": segs, "first_unequal_segment": first, "first_unequal_loss_step": first_loss,
            "devices": [A.get("device_name"), B.get("device_name")]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    r.add_argument("--preset", default="small")
    r.add_argument("--seq", type=int, default=0, help="sequence length (default: the preset's)")
    r.add_argument("--rows", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--steps", type=int, default=1000)
    r.add_argument("--segment", type=int, default=100)
    r.add_argument("--no-same-bits", action="store_true", help="the deterministic engine instead (a baseline)")
    r.add_argument("--compare-with", default="", help="after the run, wait for this record and compare")
    r.add_argument("--wait-min", type=float, default=360)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        rec = run(a)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(a.out + ".tmp", a.out)   # the peer polls for the file: it appears whole
        print(f"{len(rec['segments'])} segments, {rec['seconds']} s; record {a.out}")
        if not a.compare_with:
            return 0
        t0 = time.time()
        while not os.path.exists(a.compare_with):
            if time.time() - t0 > a.wait_min * 60:
                print(f"no peer record {a.compare_with} after {a.wait_min} min")
                return 2
            time.sleep(15)
        time.sleep(5)
        with open(a.compare_with, encoding="utf-8") as f:
            peer = json.load(f)
        res = compare(rec, peer)
    else:
        with open(a.a, encoding="utf-8") as f:
            A = json.load(f)
        with open(a.b, encoding="utf-8") as f:
            B = json.load(f)
        res = compare(A, B)
    out = getattr(a, "out", "") if a.cmd == "compare" else os.path.splitext(a.out)[0] + "_compare.json"
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    print(f"trajectory {'EQUAL' if res['equal'] else 'DIFFERENT'} at every segment"
          if res["equal"] else f"trajectory DIFFERENT: first unequal segment {res['first_unequal_segment']}, "
                               f"first unequal loss step {res['first_unequal_loss_step']}, setup {res['setup_differs']}")
    return 0 if res["equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
