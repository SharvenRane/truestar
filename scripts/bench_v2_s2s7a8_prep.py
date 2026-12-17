"""Inputs, weights and float64 references of the scoring v2 groups S2, S7 and A8 (torch, CPU only).

The JAX child of a v2 gate pass has no torch: its sides load the same weights (torch state_dict names)
and inputs from the .npz files written here, so all three frameworks run the same numbers and each side
checks its output against a float64 reference. The gate pass of bench_v2_s2_train.py,
bench_v2_s2_infer.py, bench_v2_s7.py and bench_v2_a8.py runs ``ensure`` in its own (torch) process
before any child starts, outside every timer; a clean checkout and the torch venv are enough.

    PYTHONPATH=src python scripts/bench_v2_s2s7a8_prep.py --prep DIR [--only s7,s2ts,gap,pt,a8]

DIR defaults to V2_S2S7A8_WORK, else ~/.cache/truestar_bench_v2/s2s7a8. torch is imported inside the
prep functions only, so the JAX child can import ``work_dir`` and ``load``.

The ts rows' weights come from the v1 gate scripts' own builders (scripts/bench_train.py make_case,
scripts/bench_cpu.py cases, scripts/fairbench/fb_models.py), with the seeds those scripts use, so the
JAX side of a ts row runs exactly the numbers its Truestar and PyTorch sides run.
"""

from __future__ import annotations

import argparse
import copy
import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK_ENV = "V2_S2S7A8_WORK"

# prep group: the files it writes (all of them are written together: the groups draw from one generator)
FILES = {
    "s7": ("s7_mlp_fwd", "s7_mlp_train", "s7_decode", "s7_resnet18", "s7_pt_mlp", "s7_jx_mlp",
           "s7_pt_resnet18", "s7_jx_resnet18"),
    "s2ts": ("s2_train_resnet18",),
    "gap": ("gap_mlp__infer_fp32", "gap_resnet18__infer_bf16"),
    "pt": ("s2_resnet50_b32", "s2_resnet50_b64", "s2_convnext_b32", "s2_convnext_b64", "s2_mobilenet_b64"),
    "a8": ("a8_jpeg224", "a8_jpeg64"),
}


def work_dir(path=None):
    return path or os.environ.get(WORK_ENV) or os.path.join(os.path.expanduser("~"), ".cache", "truestar_bench_v2",
                                                            "s2s7a8")


def path_of(name, work=None):
    return os.path.join(work_dir(work), name + ".npz")


def load(name, work=None):
    """One prepared file; a missing file names the prep command (the JAX child cannot write it)."""
    p = path_of(name, work)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} is missing: run PYTHONPATH=src python scripts/bench_v2_s2s7a8_prep.py "
                                f"--prep {work_dir(work)} (the gate pass does it before its children start)")
    return np.load(p)


def missing(groups, work=None):
    """The prep groups (of ``groups``) that have a file missing."""
    return [g for g in groups if any(not os.path.exists(path_of(n, work)) for n in FILES[g])]


def ensure(groups, work=None, makers=None):
    """Write every group of ``groups`` that has a file missing; returns the groups written."""
    makers = makers or MAKERS
    todo = missing(groups, work)
    if todo:
        os.makedirs(work_dir(work), exist_ok=True)
    for g in todo:
        t0 = time.time()
        makers[g](work_dir(work))
        print(f"v2 prep {g} written to {work_dir(work)} in {time.time() - t0:.1f} s", flush=True)
    return todo


def _save(work, name, **d):
    p = os.path.join(work, name + ".npz")
    tmp = p + ".part.npz"
    np.savez(tmp, **d)
    os.replace(tmp, p)


def sd_arrays(m):
    return {"w__" + k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}


def randomize_norms(m, g):
    """Non trivial batch norm statistics and affine, ConvNeXt layer scales of order 0.1 (a default
    init makes eval BN almost an identity and ConvNeXt blocks almost skipped)."""
    import torch
    import torch.nn as nn
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.1, generator=g)
                mod.running_var.uniform_(0.5, 1.5, generator=g)
                mod.weight.uniform_(0.5, 1.5, generator=g)
                mod.bias.normal_(0, 0.1, generator=g)
            if hasattr(mod, "layer_scale") and isinstance(mod.layer_scale, torch.Tensor):
                mod.layer_scale.uniform_(0.05, 0.15, generator=g)


def ref64(m, x):
    import torch
    with torch.no_grad():
        return copy.deepcopy(m).double().eval()(x.double()).numpy()


def bf16_round(t):
    import torch
    return t.to(torch.bfloat16).to(torch.float32)


# ----------------------------------------------------------------------------- S7 (scripts/bench_cpu.py seeds)
def prep_s7(work):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(ROOT, "examples"))
    torch.manual_seed(0)       # case_mlp_fwd
    m = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 10)).eval()
    x = torch.randn(64, 256)
    _save(work, "s7_mlp_fwd", x=x.numpy(), ref=ref64(m, x), **sd_arrays(m))
    D, H, C, B = 256, 1024, 10, 64     # case_mlp_train (the torch module of that case)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, D, generator=g)
    y = torch.randint(0, C, (B,), generator=g)
    torch.manual_seed(0)
    tm = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, C))
    with torch.no_grad():
        l64 = F.cross_entropy(copy.deepcopy(tm).double()(x.double()), y)
    _save(work, "s7_mlp_train", x=x.numpy(), y=y.numpy(), ref_loss=np.array(float(l64)), **sd_arrays(tm))
    import llama_paged_decode as P      # case_decode
    c = P.Cfg(vocab=2048, dim=256, heads=8, kv_heads=2, head_dim=32, layers=4, ffn=704)
    model = P.make_model(c, seed=0)
    cap, filled = 256, 64
    g = torch.Generator().manual_seed(1)
    kc = torch.randn(c.layers, 1, c.kv_heads, cap, c.head_dim, generator=g) * 0.5
    vc = torch.randn(c.layers, 1, c.kv_heads, cap, c.head_dim, generator=g) * 0.5
    ids = torch.tensor([[7]])
    pos = torch.tensor([filled])
    m64 = P.DenseStep(copy.deepcopy(model)).double()
    with torch.no_grad():
        lg, k2, v2 = m64(ids, pos, kc.double(), vc.double())
    _save(work, "s7_decode", ids=ids.numpy(), pos=pos.numpy(), kc=kc.numpy(), vc=vc.numpy(), ref_logits=lg.numpy(),
          ref_kc=k2.numpy(), ref_vc=v2.numpy(), inv_freq=model.inv_freq.numpy(), **sd_arrays(model))
    import torchvision
    torch.manual_seed(0)       # case_resnet18
    m = torchvision.models.resnet18(weights=None).eval()
    x = torch.randn(1, 3, 64, 64)
    _save(work, "s7_resnet18", x=x.numpy(), ref=ref64(m, x), **sd_arrays(m))
    # pt / jx rows of S7: pt MLP B32 1024-4096-1024 GELU, ResNet-18 B1 224; jx MLP B256 784-2048-2048-10
    # ReLU, ResNet-18 B4 112
    g = torch.Generator().manual_seed(7)
    torch.manual_seed(7)
    m = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).eval()
    x = torch.randn(32, 1024, generator=g)
    _save(work, "s7_pt_mlp", x=x.numpy(), ref=ref64(m, x), **sd_arrays(m))
    m = nn.Sequential(nn.Linear(784, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 10)).eval()
    x = torch.randn(256, 784, generator=g)
    _save(work, "s7_jx_mlp", x=x.numpy(), ref=ref64(m, x), **sd_arrays(m))
    for nm, b, px in (("s7_pt_resnet18", 1, 224), ("s7_jx_resnet18", 4, 112)):
        m = torchvision.models.resnet18(weights=None).eval()
        randomize_norms(m, g)
        x = torch.randn(b, 3, px, px, generator=g)
        _save(work, nm, x=x.numpy(), ref=ref64(m, x), **sd_arrays(m))


# ----------------------------------------------------------------------------- S2 ts (scripts/bench_train.py)
def prep_s2ts(work):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, HERE)
    import bench_train as BT
    torch.manual_seed(0)       # bench_train.py main, then make_case: the same weights and batch
    model, _ex, x, y, _tl, _lf = BT.make_case("resnet18", 16)
    m64 = copy.deepcopy(model).double().eval()
    with torch.no_grad():
        l64 = F.cross_entropy(m64(x.double()), y)
    _save(work, "s2_train_resnet18", x=x.numpy(), y=y.numpy(), ref_loss=np.array(float(l64)), **sd_arrays(model))


def prep_gap(work):
    """The two gapinfer fair rows, as scripts/bench_gapinfer.py row_jax exports them (fb_models)."""
    sys.path.insert(0, os.path.join(HERE, "fairbench"))
    import fb_models as M
    for w, c in (("mlp", "infer_fp32"), ("resnet18", "infer_bf16")):
        m, ins, target = M.build(w, c)
        d = {f"in_{i}": t.numpy() for i, t in enumerate(ins)}
        if target is not None:
            d["target"] = target.numpy()
        for n, t in m.state_dict().items():
            d["w__" + n] = t.numpy()
        d.update(M.reference(w, c, m, ins, target))
        _save(work, f"gap_{w}__{c}", **d)


# ----------------------------------------------------------------------------- S2 pt / jx models
def prep_pt(work):
    import torch
    import torchvision
    g = torch.Generator().manual_seed(11)
    specs = [("s2_resnet50_b32", "resnet50", 32), ("s2_resnet50_b64", "resnet50", 64),
             ("s2_convnext_b32", "convnext_tiny", 32), ("s2_convnext_b64", "convnext_tiny", 64),
             ("s2_mobilenet_b64", "mobilenet_v3_large", 64)]
    built = {}
    for nm, arch, b in specs:
        if arch not in built:
            torch.manual_seed(11)
            m = getattr(torchvision.models, arch)(weights=None).eval()
            randomize_norms(m, g)
            with torch.no_grad():      # bf16 rows: weights rounded to bf16 values once, for every side
                for p in list(m.parameters()) + list(m.buffers()):
                    if p.is_floating_point():
                        p.copy_(bf16_round(p))
            built[arch] = m
        m = built[arch]
        x = bf16_round(torch.randn(b, 3, 224, 224, generator=g))
        y = torch.randint(0, 1000, (b,), generator=g)
        ref = ref64(m, x[:2])     # float64 logits of the first two images (cheap, enough to catch wrong math)
        _save(work, nm, x=x.numpy(), y=y.numpy(), ref2=ref, **sd_arrays(m))


# ----------------------------------------------------------------------------- A8 JPEG data
def jpeg_payload(n, px, seed=5):
    """n JPEGs (quality 90) of smooth random px x px images (low frequency noise upsampled, so the file
    sizes are photo like, not noise): (concatenated bytes as uint8, offsets [n + 1], labels)."""
    from PIL import Image
    g = np.random.default_rng(seed)
    blobs, offs = [], [0]
    for _ in range(n):
        small = g.integers(0, 256, (max(1, px // 8), max(1, px // 8), 3), dtype=np.uint8)
        im = Image.fromarray(small).resize((px, px), Image.BILINEAR)
        b = io.BytesIO()
        im.save(b, format="JPEG", quality=90)
        blobs.append(b.getvalue())
        offs.append(offs[-1] + len(blobs[-1]))
    data = np.frombuffer(b"".join(blobs), dtype=np.uint8)
    y = (np.arange(n) % 1000).astype(np.int64)
    return data, np.array(offs, dtype=np.int64), y


def prep_a8(work):
    for nm, n, px in (("a8_jpeg224", 4096, 224), ("a8_jpeg64", 20000, 64)):
        data, offs, y = jpeg_payload(n, px)
        _save(work, nm, data=data, offs=offs, y=y, px=np.array(px))


MAKERS = {"s7": prep_s7, "s2ts": prep_s2ts, "gap": prep_gap, "pt": prep_pt, "a8": prep_a8}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default=None, help="the work directory (default: V2_S2S7A8_WORK or the cache)")
    ap.add_argument("--only", default=",".join(MAKERS))
    ap.add_argument("--force", action="store_true", help="write the groups again even when their files exist")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(4)
    groups = [g for g in a.only.split(",") if g]
    if a.force:
        os.makedirs(work_dir(a.prep), exist_ok=True)
        for g in groups:
            MAKERS[g](work_dir(a.prep))
    else:
        ensure(groups, a.prep)
    print("v2 prep ready in", work_dir(a.prep), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
