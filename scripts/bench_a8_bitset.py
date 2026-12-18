"""A8 fairness proofs for scripts/bench_v2_a8.py (the uint8 sides and the decode).

    python scripts/bench_a8_bitset.py decode               every image of both JPEG sets: decode_jpeg equals
                                                           np.asarray(Image.open(...).convert("RGB"))
    PYTHONPATH=src python scripts/bench_a8_bitset.py torch|truestar   (torch environment, a GPU)
    python scripts/bench_a8_bitset.py jax                  (the JAX environment, a GPU)
    PYTHONPATH=src python scripts/bench_a8_bitset.py image  ts image rows: every framework's whole batch side
                                                           equals its per sample side (CPU, 2 workers)

The framework forms run that framework's float side and its uint8 side of both JPEG rows exactly as the
bench cells build them (4 workers, the row's batch), 2 epochs, and compare the delivered batches (x and y,
after the move to the GPU) batch for batch by sha256. Each prints one JSON line per row (equal, batches,
images, values, the digest of all batches) and exits 0 only when every row is equal. The digests differ
between frameworks only by their own shuffle order (and JAX's HWC layout).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_a8 as A8  # noqa: E402
import bench_v2_s2s7a8_prep as P  # noqa: E402

ROWS = (("a8_jpeg224", 64), ("a8_jpeg64", 256))
EPOCHS = int(os.environ.get("A8_BITSET_EPOCHS", "2"))
W = 4


def digest(x, y):
    h = hashlib.sha256()
    for a in (x, y):
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def reference_decode(buf):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(buf)).convert("RGB"))


def check_decode():
    ok = True
    for payload, _B in ROWS:
        d = P.load(payload)
        data, offs = d["data"], d["offs"]
        n = len(offs) - 1
        bad = [i for i in range(n) if not np.array_equal(A8.decode_jpeg(data[offs[i]:offs[i + 1]].tobytes()),
                                                         reference_decode(data[offs[i]:offs[i + 1]].tobytes()))]
        print(json.dumps({"check": "decode", "payload": payload, "images": n, "equal": not bad, "first_bad": bad[:5]}),
              flush=True)
        ok &= not bad
    return ok


def torch_side(fw, payload, B, u8):
    """The batches of one torch or Truestar side, as jpeg_torch_cell builds and moves them."""
    import torch
    d = P.load(payload)
    ds = (A8.JpegU8DS if u8 else A8.JpegDS)(d["data"], d["offs"], d["y"])
    if fw == "torch":
        from torch.utils.data import DataLoader
        ld = DataLoader(ds, B, shuffle=True, num_workers=W, pin_memory=True, persistent_workers=True,
                        generator=torch.Generator().manual_seed(0))
    else:
        from truestar.data import Loader
        kw = {"device_scale": {0: 1 / 255}, "device_permute": {0: (0, 3, 1, 2)}} if u8 else {}
        ld = Loader(ds, B, seed=0, workers=W, mode="process", pin_memory=True, device="cuda", **kw)
    hs, imgs, vals = [], 0, 0
    for _e in range(EPOCHS):
        for xb, yb in ld:
            if fw == "torch":
                xb = xb.to("cuda", non_blocking=True)
                yb = yb.to("cuda", non_blocking=True)
                if u8:
                    xb = xb.permute(0, 3, 1, 2).contiguous().float().mul_(1 / 255)
            assert xb.is_cuda and xb.dtype == torch.float32 and xb.is_contiguous()
            hs.append(digest(xb.cpu().numpy(), yb.cpu().numpy()))
            imgs += xb.shape[0]
            vals += xb.numel()
    if hasattr(ld, "close"):
        ld.close()
    return hs, imgs, vals


def jax_sides():
    loaders = {}
    for payload, B in ROWS:      # every worker forks before jax starts
        d = P.load(payload)
        p = (d["data"], d["offs"], d["y"], d["px"])
        n = len(d["y"])
        loaders[payload] = {k: A8.NpLoader(A8.Producer(k, p), n, B, W) for k in ("jpeg", "jpeg_u8")}
    import jax
    import jax.numpy as jnp

    @jax.jit
    def scale(x):
        return x.astype(jnp.float32) * (1 / 255)
    gpu = jax.devices()[0]
    res = {}
    for payload, _B in ROWS:
        out = {}
        for name, key in (("float", "jpeg"), ("u8", "jpeg_u8")):
            ld = loaders[payload][key]

            def put(outs, conv=(scale if key == "jpeg_u8" else None)):
                xb, yb = jax.device_put(outs, gpu)
                return [xb if conv is None else conv(xb), yb]
            hs, imgs, vals = [], 0, 0
            for e in range(EPOCHS):
                for xb, yb in ld.iterate(e, put, copy=False, wait=jax.block_until_ready):
                    assert xb.dtype == jnp.float32
                    xn = np.asarray(xb)
                    hs.append(digest(xn, np.asarray(yb)))
                    imgs += xn.shape[0]
                    vals += xn.size
            out[name] = (hs, imgs, vals)
            ld.close()
        res[payload] = out
    return res, str(gpu)


def report(fw, payload, out, device):
    (hf, nf, vf), (hu, nu, vu) = out["float"], out["u8"]
    eq = hf == hu and nf == nu and vf == vu
    print(json.dumps({"framework": fw, "payload": payload, "device": device, "equal": eq, "batches": len(hf),
                      "images": nf, "values": vf, "digest_all": hashlib.sha256("".join(hf).encode()).hexdigest(),
                      "first_diff": next((k for k, (a, b) in enumerate(zip(hf, hu)) if a != b), None)}), flush=True)
    return eq


def check_image(workers=2):
    """ts image rows: each framework's whole batch side equals its per sample side, batch for batch (CPU)."""
    import torch
    from torch.utils.data import DataLoader
    from truestar.data import ArraySource, Loader, ScaleToFloat32
    x, y = A8.BD.make("image", A8.BD.SIZES["image"])
    B = A8.BD.B

    def batches(ld):
        hs = []
        for _e in range(EPOCHS):
            for xb, yb in ld:
                hs.append(digest(np.asarray(xb), np.asarray(yb)))
        if hasattr(ld, "close"):
            ld.close()
        return hs

    def tl(ds, **kw):
        return DataLoader(ds, B, shuffle=True, num_workers=workers, persistent_workers=True,
                          generator=torch.Generator().manual_seed(0), **kw)
    pairs = {
        "torch": (batches(tl(A8.BD.Images(x, y))), batches(tl(A8.ImagesWhole(x, y), collate_fn=A8.as_is))),
        "truestar": (batches(Loader(A8.BD.Images(x, y), B, seed=0, workers=workers, mode="process")),
                     batches(Loader(ArraySource(x, y), B, seed=0, transform=ScaleToFloat32(1 / 255), workers=workers,
                                    mode="process")))}
    jx = []
    for case in ("image", "image_whole"):
        ld = A8.NpLoader(A8.Producer(case, (x, y)), len(x), B, workers)
        hs = []
        for e in range(EPOCHS):
            for xb, yb in ld.iterate(e, lambda outs: outs):
                hs.append(digest(xb, yb))
        ld.close()
        jx.append(hs)
    pairs["jax numpy pipeline"] = tuple(jx)
    ok = True
    for fw, (a, b) in pairs.items():
        eq = a == b
        print(json.dumps({"check": "image whole batch", "framework": fw, "equal": eq, "batches": len(a),
                          "digest_all": hashlib.sha256("".join(a).encode()).hexdigest()}), flush=True)
        ok &= eq
    return ok


def main(argv):
    what = argv[0] if argv else ""
    if what == "decode":
        return 0 if check_decode() else 1
    if what == "image":
        return 0 if check_image() else 1
    ok = True
    if what in ("torch", "truestar"):
        import torch
        dev = torch.cuda.get_device_name()
        for payload, B in ROWS:
            out = {"float": torch_side(what, payload, B, False), "u8": torch_side(what, payload, B, True)}
            ok &= report(what, payload, out, dev)
    elif what == "jax":
        res, dev = jax_sides()
        for payload, out in res.items():
            ok &= report("jax", payload, out, dev)
    else:
        print(__doc__)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
