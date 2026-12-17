"""Torch side models and the data prep of the scoring v2 groups A1 and A2 (scripts/bench_v2_a1.py,
scripts/bench_v2_a2.py; ported from the research harness bench_v2/a12_models.py).

    PYTHONPATH=src python scripts/bench_v2_a12.py --prep DIR      # writes DIR/<name>.npz (CPU only)

Model classes are module level, so torch.compile packages (aot_compile, precompile) can save and load
them. The A1 workloads are module level clones of bench_compile_cold.py's models (build(w, 0)) loaded
with that script's own weights and inputs; the A2 plan models are bench_memory.py's cases(). The prep
writes, per workload, the torch state dict (float32, key names as torch prints them), the inputs and a
float64 eager reference, so the JAX side (scripts/bench_v2_a12_jax.py, run in the JAX venv without
torch) uses the same weights and checks its math. A clean checkout plus the torch venv is enough: the
gate pass of either group runs the prep before its children when the files are missing.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

PREP_VERSION = "a12-prep-1"     # bump when a dump changes; an older folder is written again
# The folder (bench_v2_a1.data_dir / bench_v2_a2.data_dir: V2_A12_DATA, else under the system temp
# directory, never inside the tree, where a file would make the measured tree dirty).


def prep_ok(d: str) -> bool:
    try:
        with open(os.path.join(d, "MANIFEST.json"), encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError):
        return False
    return man.get("version") == PREP_VERSION and all(os.path.exists(os.path.join(d, n)) for n in man.get("files", []))


def ensure_prep(d: str) -> str:
    """Write the npz files into ``d`` once (CPU); returns the folder."""
    if not prep_ok(d):
        dump(d)
    return d

# ----------------------------------------------------------------------------- A1 workloads


class MLP(nn.Module):
    """bench_compile_cache.py mlp: 1024 -> 2048 -> 2048 -> 1000, tanh GELU."""

    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(1024, 2048), nn.Linear(2048, 2048), nn.Linear(2048, 1000)

    def forward(self, x):
        return self.c(F.gelu(self.b(F.gelu(self.a(x), approximate="tanh")), approximate="tanh"))


class RBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))
        return (y + (x if self.down is None else self.down(x))).relu()


def resnet18_seq():
    """bench_compile_cold.py _resnet18 layout (same state dict keys), module level blocks."""
    layers, cin = [nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1)], 64
    for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
        layers += [RBlock(cin, cout, stride), RBlock(cout, cout, 1)]
        cin = cout
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1000)]
    return nn.Sequential(*layers)


DEC = dict(d=512, h=8, kv=2, hd=64, f=1408, n=256)


class DNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w


class DecodeBlock(nn.Module):
    """bench_compile_cache.py decode: one Llama style decode step with a grouped KV cache."""

    def __init__(self):
        super().__init__()
        d, h, kv, hd, f = DEC["d"], DEC["h"], DEC["kv"], DEC["hd"], DEC["f"]
        self.n1, self.n2 = DNorm(d), DNorm(d)
        self.q, self.k = nn.Linear(d, h * hd, bias=False), nn.Linear(d, kv * hd, bias=False)
        self.v, self.o = nn.Linear(d, kv * hd, bias=False), nn.Linear(h * hd, d, bias=False)
        self.up, self.gate = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    @staticmethod
    def rot(x, cos, sin):
        hd = DEC["hd"]
        return x * cos + torch.cat((-x[..., hd // 2:], x[..., :hd // 2]), dim=-1) * sin

    def forward(self, x, cos, sin, pos, kc, vc):
        h, kv, hd = DEC["h"], DEC["kv"], DEC["hd"]
        B = x.shape[0]
        a = self.n1(x)
        q = self.rot(self.q(a).view(B, 1, h, hd).transpose(1, 2), cos, sin)
        k = self.rot(self.k(a).view(B, 1, kv, hd).transpose(1, 2), cos, sin)
        v = self.v(a).view(B, 1, kv, hd).transpose(1, 2)
        kc = kc.index_copy(2, pos, k)
        vc = vc.index_copy(2, pos, v)
        o = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)
        x = x + self.o(o.transpose(1, 2).reshape(B, 1, h * hd))
        b = self.n2(x)
        return x + self.down(F.silu(self.gate(b)) * self.up(b)), kc, vc


A1_WORKLOADS = ("mlp", "encoder", "resnet18", "decode")


def official_a1(w):
    """bench_compile_cold.py's model, inputs and update map (build(w, 0): its default batch)."""
    import bench_compile_cold as BCC
    return BCC.build(w, 0)


def mine_a1(w):
    """Module level clone of the official model with the official weights, and the official inputs."""
    om, ins, upd = official_a1(w)
    if w == "mlp":
        m = MLP()
    elif w == "encoder":
        m = nn.TransformerEncoderLayer(256, 4, 1024, dropout=0.0, batch_first=True)
    elif w == "resnet18":
        m = resnet18_seq()
    elif w == "decode":
        m = DecodeBlock()
    else:
        raise ValueError(w)
    m.load_state_dict(om.state_dict())
    return m.eval(), ins, upd


def a1_step(model, *xs):
    """Module level step: the model is an argument, so a compiled package holds no module of its own
    (torch.compiler.precompile and the aot_compile package of bench_v2_a1.py compile this)."""
    return model(*xs)


def module_table(m):
    """{key: module} of every module in a model tree: the external data of a torch.compile
    aot_compile package (the saving and the loading process build it from their own model, so the
    artifact refers to the live modules instead of pickling them)."""
    return {("model." + n) if n else "model": mod for n, mod in m.named_modules()}

# ----------------------------------------------------------------------------- A2 pt / jx rows: Llama step


LL = dict(vocab=8192, d=512, layers=8, h=8, hd=64, f=1408)
A2_LLAMA_ROWS = (
    # (set, row label, batch, seq, optimizer)
    [("pt", f"llama d512 L8 S512 B{b} adamw fp32", b, 512, "adamw") for b in (4, 8, 16)]
    + [("jx", f"llama d512 L8 S1024 B{b} sgdm fp32", b, 1024, "sgdm") for b in (4, 8, 16)])


def rope_tables(seq, hd):
    inv = 1.0 / 10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    fr = torch.arange(seq, dtype=torch.float64)[:, None] * inv[None]
    fr = torch.cat((fr, fr), dim=-1)
    return fr.cos().float(), fr.sin().float()


class LNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


class LBlock(nn.Module):
    def __init__(self):
        super().__init__()
        d, h, hd, f = LL["d"], LL["h"], LL["hd"], LL["f"]
        self.attn_norm, self.mlp_norm = LNorm(d), LNorm(d)
        self.wq, self.wk = nn.Linear(d, h * hd, bias=False), nn.Linear(d, h * hd, bias=False)
        self.wv, self.wo = nn.Linear(d, h * hd, bias=False), nn.Linear(h * hd, d, bias=False)
        self.w_gate, self.w_up = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
        self.w_down = nn.Linear(f, d, bias=False)

    def forward(self, x, cos, sin):
        h, hd = LL["h"], LL["hd"]
        B, T, D = x.shape
        a = self.attn_norm(x)

        def heads(t):
            return t.view(B, T, h, hd).transpose(1, 2)

        def rot(t):
            return t * cos + torch.cat((-t[..., hd // 2:], t[..., :hd // 2]), dim=-1) * sin
        q, k, v = rot(heads(self.wq(a))), rot(heads(self.wk(a))), heads(self.wv(a))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(o.transpose(1, 2).reshape(B, T, D))
        b = self.mlp_norm(x)
        return x + self.w_down(F.silu(self.w_gate(b)) * self.w_up(b))


class LlamaLM(nn.Module):
    def __init__(self, seq, ckpt=False):
        super().__init__()
        self.emb = nn.Embedding(LL["vocab"], LL["d"])
        self.blocks = nn.ModuleList([LBlock() for _ in range(LL["layers"])])
        self.norm = LNorm(LL["d"])
        self.head = nn.Linear(LL["d"], LL["vocab"], bias=False)
        cos, sin = rope_tables(seq, LL["hd"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.ckpt = ckpt

    def forward(self, idx):
        from torch.utils.checkpoint import checkpoint
        x = self.emb(idx)
        for blk in self.blocks:
            x = checkpoint(blk, x, self.cos, self.sin, use_reentrant=False) if self.ckpt else blk(x, self.cos, self.sin)
        return self.head(self.norm(x))


def llama_init(seq, ckpt=False):
    torch.manual_seed(0)
    m = LlamaLM(seq, ckpt)
    with torch.no_grad():
        for _, p in m.named_parameters():
            if p.dim() == 2:
                p.normal_(0, 0.02)
    return m


def llama_tokens(batch, seq):
    g = torch.Generator().manual_seed(11)
    return torch.randint(0, LL["vocab"], (batch, seq), generator=g)


def causal_lm_loss(logits, tokens):
    V = logits.shape[-1]
    return F.cross_entropy(logits[:, :-1].reshape(-1, V), tokens[:, 1:].reshape(-1))

# ----------------------------------------------------------------------------- dumps


def _np(sd):
    return {k: v.detach().float().cpu().numpy() for k, v in sd.items()}


def dump(out):
    """Every npz the JAX sides (and the A1 result checks) read; CPU only. MANIFEST.json last."""
    import copy
    import bench_memory as BM
    os.makedirs(out, exist_ok=True)
    files = []
    # A1: official weights and inputs, float64 eager reference
    for w in A1_WORKLOADS:
        m, ins, _ = mine_a1(w)
        om, _, _ = official_a1(w)
        with torch.no_grad():
            ref = m.double()(*[t.double() if t.is_floating_point() else t for t in ins])
            o_ref = om.eval().double()(*[t.double() if t.is_floating_point() else t for t in ins])
        ref = list(ref) if isinstance(ref, (tuple, list)) else [ref]
        o_ref = list(o_ref) if isinstance(o_ref, (tuple, list)) else [o_ref]
        clone_err = max(float((a - b).abs().max()) for a, b in zip(ref, o_ref))
        d = {"sd/" + k: v for k, v in _np(om.float().state_dict()).items()}
        for i, t in enumerate(ins):
            d[f"in/{i}"] = t.numpy()
        for i, t in enumerate(ref):
            d[f"ref/{i}"] = t.numpy()
        np.savez(os.path.join(out, f"a1_{w}.npz"), **d)
        files.append(f"a1_{w}.npz")
        print(f"a1 {w}: clone vs official float64 max |diff| {clone_err:.2e}", flush=True)
    # A2 plan: the bench_memory.py models (seed 0 as that script), a B=2 input and a float64 reference
    for name, model, shape, _ in BM.cases():
        g = torch.Generator().manual_seed(3)
        x = torch.randn(2, *shape, generator=g)
        with torch.no_grad():
            ref = copy.deepcopy(model).double().eval()(x.double())
        d = {"sd/" + k: v for k, v in _np(model.state_dict()).items()}
        d["in/0"], d["ref/0"] = x.numpy(), ref.numpy()
        tag = name.split()[0].lower()
        np.savez(os.path.join(out, f"a2_plan_{tag}.npz"), **d)
        files.append(f"a2_plan_{tag}.npz")
    # donate: MLP 1024-4096-1024, MSE, SGD momentum 0.9 lr 1e-3, two steps in float64 as the reference
    torch.manual_seed(0)
    dm = nn.Sequential(nn.Linear(1024, 4096), nn.Tanh(), nn.Linear(4096, 1024))
    sd0 = _np(dm.state_dict())
    g = torch.Generator().manual_seed(5)
    xs, ys = torch.randn(64, 1024, generator=g), torch.randn(64, 1024, generator=g)
    m64 = copy.deepcopy(dm).double()
    opt = torch.optim.SGD(m64.parameters(), lr=1e-3, momentum=0.9)
    for _ in range(2):
        opt.zero_grad()
        F.mse_loss(m64(xs.double()), ys.double()).backward()
        opt.step()
    d = {"sd/" + k: v for k, v in sd0.items()}
    d.update({"in/0": xs.numpy(), "in/1": ys.numpy()})
    d.update({"ref/" + k: v.detach().numpy() for k, v in m64.state_dict().items()})
    np.savez(os.path.join(out, "a2_donate.npz"), **d)
    files.append("a2_donate.npz")
    # recompute LM: weights (seed 0 as bench_memory.py), a B=2 input and float64 gradients
    torch.manual_seed(0)
    lm = BM.LM().eval()
    g = torch.Generator().manual_seed(9)
    x = torch.randn(2, 128, 256, generator=g)
    y = torch.randint(0, 512, (2, 128), generator=g)
    l64 = copy.deepcopy(lm).double().train()
    out_ = l64(x.double())
    loss = F.cross_entropy(out_[:, :-1].reshape(-1, 512), y[:, 1:].reshape(-1))
    grads = torch.autograd.grad(loss, list(l64.parameters()))
    d = {"sd/" + k: v for k, v in _np(lm.state_dict()).items()}
    d.update({"in/0": x.numpy(), "in/1": y.numpy(), "ref/loss": loss.detach().numpy()})
    d.update({"grad/" + n: gr.numpy() for (n, _), gr in zip(l64.named_parameters(), grads)})
    np.savez(os.path.join(out, "a2_lm.npz"), **d)
    files.append("a2_lm.npz")
    # Llama: weights and float64 loss at B2 for both sequence lengths
    for seq in (512, 1024):
        m = llama_init(seq)
        tok = llama_tokens(2, seq)
        m64 = copy.deepcopy(m).double()
        m64.cos, m64.sin = m64.cos.double(), m64.sin.double()
        with torch.no_grad():
            loss = causal_lm_loss(m64(tok), tok)
        d = {"sd/" + k: v for k, v in _np(m.state_dict()).items()}
        d.update({"in/0": tok.numpy(), "ref/loss": loss.numpy()})
        np.savez(os.path.join(out, f"a2_llama_s{seq}.npz"), **d)
        files.append(f"a2_llama_s{seq}.npz")
        print(f"a2 llama s{seq}: loss64 {float(loss):.6f}", flush=True)
    with open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"version": PREP_VERSION, "files": files, "torch": torch.__version__}, f, indent=1)
    return files


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--prep":
        dump(sys.argv[2])
    else:
        raise SystemExit("usage: python scripts/bench_v2_a12.py --prep DIR")
