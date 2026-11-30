"""Workload definitions for the fair benchmark (PyTorch side) and the float64 references.

Every workload is built from a fixed seed. ``export`` writes, per (workload, config), one .npz with
the inputs, the weights (PyTorch state_dict names) and the float64 reference outputs (and float64
reference gradients for train configs), so the JAX and TensorFlow workers run the same numbers.
For bf16 configs the inputs and weights are rounded to bfloat16 first and the reference is the
float64 computation on those rounded values.

    python fb_models.py --out DIR            # every config
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LR, BETAS, EPS, WD = 1e-3, (0.9, 0.999), 1e-8, 0.01
SGD_LR, SGD_MOM = 1e-2, 0.9

# (workload, config) -> description. "train" configs are fp32 only.
CONFIGS = {
    ("mlp", "infer_fp32"): "MLP 1024-4096-4096-1024 (GELU tanh), batch 512, forward",
    ("mlp", "infer_bf16"): "same, bfloat16 weights and activations",
    ("mlp", "train_fp32"): "same, cross entropy over 1024 classes + AdamW step, float32",
    ("mlp", "train_sgd_fp32"): "same, cross entropy + SGD momentum 0.9 step (lr 1e-2), float32",
    ("tel", "infer_fp32"): "TransformerEncoderLayer d512 h8 ff2048 ReLU post norm, batch 32 seq 256, forward",
    ("tel", "infer_bf16"): "same, bfloat16",
    ("tel", "train_fp32"): "same, MSE to a fixed target + AdamW step, float32",
    ("tel", "train_sgd_fp32"): "same, MSE + SGD momentum 0.9 step (lr 1e-2), float32",
    ("resnet18", "infer_fp32"): "torchvision resnet18, batch 32, 224x224, BN in eval mode, forward",
    ("resnet18", "infer_bf16"): "same, bfloat16",
    ("resnet18", "train_fp32"): "same, cross entropy 1000 classes + AdamW step, BN frozen (eval), float32",
    ("resnet18", "train_sgd_fp32"): "same, cross entropy + SGD momentum 0.9 step (lr 1e-2), BN frozen, float32",
    ("decode", "b1_n2048"): "one Llama style block (d2048, 16 q heads, 4 KV heads, hd 128, SwiGLU 5632), "
                            "one token, batch 1, KV cache 2048 (all live), bfloat16",
    ("decode", "b1_n8192"): "same, batch 1, KV cache 8192",
    ("decode", "b8_n2048"): "same, batch 8, KV cache 2048",
    ("decode", "b8_n8192"): "same, batch 8, KV cache 8192",
    ("kvattn", "b1_n2048"): "decode attention only: q [B,16,1,128], K/V [B,4,N,128] (GQA 4:1), batch 1, N 2048, bf16",
    ("kvattn", "b1_n8192"): "same, batch 1, N 8192",
    ("kvattn", "b8_n2048"): "same, batch 8, N 2048",
    ("kvattn", "b8_n8192"): "same, batch 8, N 8192",
    ("matmul", "fp32_4096"): "C = A @ B, 4096^3, float32, TF32 off",
    ("matmul", "tf32_4096"): "C = A @ B, 4096^3, float32 inputs, TF32 allowed",
    ("matmul", "bf16_4096"): "C = A @ B, 4096^3, bfloat16 in and out (fp32 accumulate)",
    ("matmul", "bf16_m16"): "C = A @ B, M 16, K 8192, N 8192 (decode shaped, 128 MiB weight), bfloat16",
    ("attn", "bf16_causal"): "causal attention forward, B4 H16 S2048 D64, bfloat16",
}


def is_bf16(cfg):
    return "bf16" in cfg or cfg.startswith("b1_") or cfg.startswith("b8_")


# ----------------------------------------------------------------------------- modules


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(1024, 4096), nn.Linear(4096, 4096), nn.Linear(4096, 1024)

    def forward(self, x):
        x = F.gelu(self.fc1(x), approximate="tanh")
        x = F.gelu(self.fc2(x), approximate="tanh")
        return self.fc3(x)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(1.0 + 0.1 * torch.randn(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


DEC = dict(dim=2048, heads=16, kv=4, hd=128, ffn=5632)


class DecodeBlock(nn.Module):
    """Pre norm Llama style block for one new token per sequence. The KV caches are written in place
    at ``pos`` (index_copy_) and the token attends to every cache position (all are live)."""

    def __init__(self):
        super().__init__()
        d, h, kv, hd, f = DEC["dim"], DEC["heads"], DEC["kv"], DEC["hd"], DEC["ffn"]
        self.h, self.kv, self.hd = h, kv, hd
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.wq = nn.Linear(d, h * hd, bias=False)
        self.wk = nn.Linear(d, kv * hd, bias=False)
        self.wv = nn.Linear(d, kv * hd, bias=False)
        self.wo = nn.Linear(h * hd, d, bias=False)
        self.w1 = nn.Linear(d, f, bias=False)
        self.w3 = nn.Linear(d, f, bias=False)
        self.w2 = nn.Linear(f, d, bias=False)

    @staticmethod
    def rot(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    def forward(self, x, cos, sin, pos, kc, vc):
        B = x.shape[0]
        a = self.n1(x)
        q = self.rot(self.wq(a).view(B, 1, self.h, self.hd).transpose(1, 2), cos, sin)
        k = self.rot(self.wk(a).view(B, 1, self.kv, self.hd).transpose(1, 2), cos, sin)
        v = self.wv(a).view(B, 1, self.kv, self.hd).transpose(1, 2)
        kc = kc.index_copy(2, pos, k)
        vc = vc.index_copy(2, pos, v)
        o = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)
        x = x + self.wo(o.transpose(1, 2).reshape(B, 1, self.h * self.hd))
        b = self.n2(x)
        return x + self.w2(F.silu(self.w1(b)) * self.w3(b)), kc, vc


class DecodeBlockInplace(DecodeBlock):
    """Same math, caches updated with index_copy_ (eager's and torch.compile's natural form)."""

    def forward(self, x, cos, sin, pos, kc, vc):
        B = x.shape[0]
        a = self.n1(x)
        q = self.rot(self.wq(a).view(B, 1, self.h, self.hd).transpose(1, 2), cos, sin)
        k = self.rot(self.wk(a).view(B, 1, self.kv, self.hd).transpose(1, 2), cos, sin)
        v = self.wv(a).view(B, 1, self.kv, self.hd).transpose(1, 2)
        kc.index_copy_(2, pos, k)
        vc.index_copy_(2, pos, v)
        o = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)
        x = x + self.wo(o.transpose(1, 2).reshape(B, 1, self.h * self.hd))
        b = self.n2(x)
        return x + self.w2(F.silu(self.w1(b)) * self.w3(b))


class MatMul(nn.Module):
    def forward(self, a, b):
        return a @ b


class CausalAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class DecodeAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def rope(pos, hd, theta=10000.0):
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    f = torch.tensor([float(pos)], dtype=torch.float64)[:, None] * inv[None]
    f = torch.cat((f, f), dim=-1)
    return f.cos(), f.sin()


def dec_cfg(cfg):
    b, n = cfg.split("_")
    return int(b[1:]), int(n[1:])


# ----------------------------------------------------------------------------- building


def _round(t, bf16):
    return t.to(torch.bfloat16).to(torch.float64) if bf16 else t.to(torch.float64)


def build(workload, cfg):
    """(module in float64 on the CPU, inputs float64 (rounded to bf16 values for bf16 configs),
    target or None). Weights are rounded the same way."""
    bf = is_bf16(cfg)
    g = torch.Generator().manual_seed(1234)
    torch.manual_seed(0)
    target = None
    if workload == "mlp":
        m = MLP()
        ins = (torch.randn(512, 1024, generator=g),)
        target = torch.randint(0, 1024, (512,), generator=g)
    elif workload == "tel":
        m = nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.0, batch_first=True)
        ins = (torch.randn(32, 256, 512, generator=g),)
        target = torch.randn(32, 256, 512, generator=g)
    elif workload == "resnet18":
        import torchvision
        m = torchvision.models.resnet18()
        with torch.no_grad():      # non trivial BN statistics so eval BN is not an identity
            for mod in m.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.running_mean.normal_(0, 0.1, generator=g)
                    mod.running_var.uniform_(0.5, 1.5, generator=g)
                    mod.weight.uniform_(0.5, 1.5, generator=g)
                    mod.bias.normal_(0, 0.1, generator=g)
        ins = (torch.randn(32, 3, 224, 224, generator=g),)
        target = torch.randint(0, 1000, (32,), generator=g)
    elif workload == "decode":
        B, N = dec_cfg(cfg)
        m = DecodeBlock()
        with torch.no_grad():
            for p in m.parameters():
                if p.dim() == 2:
                    p.mul_(1.5)
        cos, sin = rope(N - 1, DEC["hd"])
        kc = torch.randn(B, DEC["kv"], N, DEC["hd"], generator=g)
        vc = torch.randn(B, DEC["kv"], N, DEC["hd"], generator=g)
        ins = (torch.randn(B, 1, DEC["dim"], generator=g), cos, sin, torch.tensor([N - 1]), kc, vc)
    elif workload == "kvattn":
        B, N = dec_cfg(cfg)
        m = DecodeAttn()
        ins = (torch.randn(B, 16, 1, 128, generator=g), torch.randn(B, 4, N, 128, generator=g),
               torch.randn(B, 4, N, 128, generator=g))
    elif workload == "matmul":
        m = MatMul()
        M, K, N = (16, 8192, 8192) if cfg == "bf16_m16" else (4096, 4096, 4096)
        ins = (torch.randn(M, K, generator=g), torch.randn(K, N, generator=g) / math.sqrt(K))
    elif workload == "attn":
        m = CausalAttn()
        ins = tuple(torch.randn(4, 16, 2048, 64, generator=g) for _ in range(3))
    else:
        raise ValueError(workload)
    m = m.eval().to(torch.float64)
    with torch.no_grad():
        for p in list(m.parameters()) + list(m.buffers()):
            if p.is_floating_point():
                p.copy_(_round(p, bf))
    ins = tuple(_round(t, bf) if t.is_floating_point() else t for t in ins)
    if target is not None and target.is_floating_point():
        target = _round(target, bf)
    # rope tables are inputs computed in float64; rounding them like other inputs is what a bf16 model does
    return m, ins, target


def loss_fn(workload, out, target):
    if workload == "tel":
        return F.mse_loss(out, target)
    return F.cross_entropy(out, target)


def reference(workload, cfg, m, ins, target):
    """float64 outputs (and grads for train)."""
    res = {}
    if cfg.startswith("train"):
        m.zero_grad(set_to_none=True)
        out = m(*ins)
        loss = loss_fn(workload, out, target)
        loss.backward()
        res["ref_out"] = out.detach().numpy()
        res["ref_loss"] = np.array(float(loss))
        for n, p in m.named_parameters():
            res["ref_grad__" + n] = p.grad.detach().numpy()
        m.zero_grad(set_to_none=True)
    else:
        with torch.no_grad():
            out = m(*[t.clone() for t in ins])
        res["ref_out"] = (out[0] if isinstance(out, tuple) else out).numpy()
    return res


def export(out_dir, only=None):
    os.makedirs(out_dir, exist_ok=True)
    for (w, c) in CONFIGS:
        if only and w not in only:
            continue
        path = os.path.join(out_dir, f"{w}__{c}.npz")
        if os.path.exists(path):
            continue
        m, ins, target = build(w, c)
        d = {f"in_{i}": t.numpy() for i, t in enumerate(ins)}
        if target is not None:
            d["target"] = target.numpy()
        for n, t in m.state_dict().items():
            d["w__" + n] = t.numpy()
        d.update(reference(w, c, m, ins, target))
        np.savez(path, **d)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    export(a.out, [x for x in a.only.split(",") if x])
