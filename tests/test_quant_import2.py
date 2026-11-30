"""NF4 (bitsandbytes) and compressed tensors int4 (`pack-quantized`): the format, its kernel and its
bar, checkpoint import bit for bit, and loading as native quantized layers (docs/QUANT.md)."""

from __future__ import annotations

import json
import os

import pytest
import torch

from truestar import models
from truestar.interop.safetensors import save_file
from truestar.quant import ckpt
from truestar.quant import formats as F
from truestar.quant import native as QN
from truestar.quant import verify as V

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")
F64 = torch.float64


def _to32(t):
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


# ----------------------------------------------------------------------------- packers written from
# the documented layouts, independent of truestar.quant.ckpt


def ct_pack(q_nk: torch.Tensor, zp: torch.Tensor = None, zp_dim: int = 0, offset: int = 8):
    """compressed tensors: q [N, K] in [-8, 7] -> int32 [N, K/8], code i at bits 4i, stored + 8;
    zero points [N, K/G] packed along N (zp_dim 0) the same way."""
    def pack_rows(v):                       # pack along the last dim
        R, C = v.shape
        w = torch.zeros((R, C // 8), dtype=torch.int64)
        for i in range(8):
            w |= ((v[:, i::8].long() + offset) & 15) << (4 * i)
        return _to32(w)
    out = pack_rows(q_nk)
    z = None
    if zp is not None:
        z = pack_rows(zp.T).T.contiguous() if zp_dim == 0 else pack_rows(zp)
    return out, z


def bnb_pack(codes_nk: torch.Tensor, high_first: bool = True):
    flat = codes_nk.flatten().long()
    a, b = (flat[0::2], flat[1::2]) if high_first else (flat[1::2], flat[0::2])
    return ((a << 4) | b).to(torch.uint8).view(-1, 1)


def bnb_state(N, K, nested=False, offset=0.0, qtype="nf4"):
    d = {"quant_type": qtype, "blocksize": 64, "dtype": "float16", "shape": [N, K]}
    if nested:
        d.update(nested_blocksize=256, nested_offset=offset, nested_dtype="float32")
    return torch.tensor(list(json.dumps(d).encode("utf-8")), dtype=torch.uint8)


NF4T = torch.tensor(F.NF4, dtype=torch.float32)


# ----------------------------------------------------------------------------- compressed tensors (CPU)


@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("act_order", [False, True])
def test_compressed_int4_import_is_exact(sym, act_order):
    g = torch.Generator().manual_seed(1)
    N, K, G = 64, 256, 128
    q = torch.randint(-8, 8, (N, K), generator=g)
    zp = None if sym else torch.randint(-8, 8, (N, K // G), generator=g)
    s = (torch.rand(N, K // G, generator=g) * 0.01 + 1e-3).to(torch.bfloat16)
    gi = torch.arange(K) // G
    if act_order:
        gi = gi[torch.randperm(K, generator=g)]
    packed, zpp = ct_pack(q, zp)
    w = ckpt.from_compressed_int4(packed, s, torch.tensor([N, K]), zpp, gi.int() if act_order else None)
    assert w.fmt.spec == ("int4:g128" if sym else "int4:g128:zp")
    zz = torch.zeros(N, K // G, dtype=torch.long) if sym else zp
    want = (q.double() - zz.double()[:, gi]) * s.double()[:, gi]
    assert torch.equal(w.dequantize(), want)


def test_compressed_int4_planted_layout_errors_are_seen():
    """Zero points packed along the input dim instead of the output dim, and codes stored
    without their + 8 offset, are both seen (the second is 8 steps off on every weight)."""
    g = torch.Generator().manual_seed(2)
    N, K, G = 64, 256, 64
    q = torch.randint(-8, 8, (N, K), generator=g)
    zp = torch.randint(-8, 8, (N, K // G), generator=g)
    s = (torch.rand(N, K // G, generator=g) * 0.01 + 1e-3).half()
    want = (q.double() - zp.double().repeat_interleave(G, 1)) * s.double().repeat_interleave(G, 1)
    p, zbad = ct_pack(q, zp.T.contiguous(), zp_dim=1)          # zero points along the wrong dim
    with pytest.raises(Exception):
        w = ckpt.from_compressed_int4(p, s, torch.tensor([N, K]), zbad)
        assert torch.equal(w.dequantize(), want)
    p2, _ = ct_pack(q, offset=0)                                # no + 8
    w2 = ckpt.from_compressed_int4(p2, s, torch.tensor([N, K]))
    step = (w2.dequantize() - q.double() * s.double().repeat_interleave(G, 1)) / s.double().repeat_interleave(G, 1)
    assert not torch.equal(step, torch.zeros_like(step))
    with pytest.raises(ckpt.QuantImportError):
        ckpt.from_compressed_int4(p, s[:, :1], torch.tensor([N, K]))     # channel strategy: K = 256


# ----------------------------------------------------------------------------- NF4 (CPU)


@pytest.mark.parametrize("nested", [False, True])
def test_bnb_nf4_import_is_exact(nested):
    g = torch.Generator().manual_seed(3)
    N, K = 32, 256
    c = torch.randint(0, 16, (N, K), generator=g)
    nblocks = N * K // 64
    if nested:
        code8 = torch.sort(torch.rand(256, generator=g) * 2 - 1).values.float()
        a = torch.randint(0, 256, (nblocks,), generator=g).to(torch.uint8)
        na = (torch.rand(1, generator=g) + 0.5).float()
        off = 0.37
        am = code8[a.long()] * na[torch.arange(nblocks) // 256] + torch.tensor(off, dtype=torch.float32)
        w = ckpt.from_bnb_nf4(bnb_pack(c), a, NF4T, json.loads(bytes(bnb_state(N, K, True, off).tolist())),
                              na, code8)
    else:
        am = (torch.rand(nblocks, generator=g) + 0.1).float()
        w = ckpt.from_bnb_nf4(bnb_pack(c), am, NF4T, json.loads(bytes(bnb_state(N, K).tolist())))
    want = NF4T.double()[c] * am.double().view(N, K // 64).repeat_interleave(64, 1)
    assert w.fmt.spec == "nf4" and torch.equal(w.dequantize(), want)


def test_bnb_nf4_planted_errors_are_seen_or_refused():
    g = torch.Generator().manual_seed(4)
    N, K = 16, 128
    c = torch.randint(0, 16, (N, K), generator=g)
    am = (torch.rand(N * K // 64, generator=g) + 0.1).float()
    st = json.loads(bytes(bnb_state(N, K).tolist()))
    want = NF4T.double()[c] * am.double().view(N, K // 64).repeat_interleave(64, 1)
    w = ckpt.from_bnb_nf4(bnb_pack(c, high_first=False), am, NF4T, st)      # nibbles swapped
    assert not torch.equal(w.dequantize(), want)
    with pytest.raises(ckpt.QuantImportError):
        ckpt.from_bnb_nf4(bnb_pack(c), am, NF4T * 0.5, st)                    # not the NF4 table
    with pytest.raises(ckpt.QuantImportError):
        ckpt.from_bnb_nf4(bnb_pack(c), am, NF4T, dict(st, quant_type="fp4"))


def test_nf4_bar_passes_the_kernels_rounding_and_fails_a_planted_error():
    """The NF4 bar adds (u + 2 u32) S for the weight rounding the kernel does by design (level
    times absmax in float32, then to the activation dtype). An output computed with exactly that
    rounding passes; an output 10 output roundings off fails; a level one step off fails."""
    g = torch.Generator().manual_seed(5)
    x = torch.randn(24, 512, generator=g).half()
    qw = F.quantize_weight(torch.randn(80, 512, generator=g) * 0.05, "nf4")
    lv = NF4T[qw.codes()] * qw.scale.repeat_interleave(64, 1)               # float32 products
    y = (x.double() @ lv.half().double().T).half()                          # the kernel's rounding
    ok = V.check_matmul(x, qw, y)
    assert ok.ok, ok.message()
    ref = x.double() @ qw.dequantize().T
    big = ref.abs().argmax()
    yb = y.clone().view(-1)
    yb[big] = (ref.view(-1)[big] * (1 + 10 * 2.0 ** -11)).half()
    assert V.check_matmul(x, qw, yb.view_as(y)).code == "TS460"
    c2 = qw.codes().clamp(max=14) + (qw.codes() < 15).long()                 # every level one up
    y2 = (x.double() @ (NF4T[c2] * qw.scale.repeat_interleave(64, 1)).half().double().T).half()
    assert V.check_matmul(x, qw, y2).code == "TS460"


# ----------------------------------------------------------------------------- native folders (CPU)

V_, D, I, H, KV, L = 64, 128, 256, 2, 1, 1
HD = D // H
LINEARS = {"self_attn.q_proj": (H * HD, D), "self_attn.k_proj": (KV * HD, D),
           "self_attn.v_proj": (KV * HD, D), "self_attn.o_proj": (D, H * HD),
           "mlp.gate_proj": (I, D), "mlp.up_proj": (I, D), "mlp.down_proj": (D, I)}


def _folder(path, kind):
    g = torch.Generator().manual_seed(9)
    rnd = lambda *s: (torch.randn(*s, generator=g) * 0.08).half()
    fw = {"model.embed_tokens.weight": rnd(V_, D), "model.norm.weight": 1 + rnd(D), "lm_head.weight": rnd(V_, D)}
    flt = dict(fw)
    for i in range(L):
        s = f"model.layers.{i}."
        for nrm in ("input_layernorm", "post_attention_layernorm"):
            fw[s + nrm + ".weight"] = flt[s + nrm + ".weight"] = 1 + rnd(D)
        for n, (N, K) in LINEARS.items():
            m = s + n
            if kind == "ct":
                q = torch.randint(-8, 8, (N, K), generator=g)
                zp = torch.randint(-8, 8, (N, K // 128), generator=g)
                sc = (torch.rand(N, K // 128, generator=g) * 0.01 + 1e-3).half()
                p, z = ct_pack(q, zp)
                fw[m + ".weight_packed"], fw[m + ".weight_zero_point"] = p, z
                fw[m + ".weight_scale"], fw[m + ".weight_shape"] = sc, torch.tensor([N, K], dtype=torch.int32)
                flt[m + ".weight"] = ((q.double() - zp.double().repeat_interleave(128, 1))
                                      * sc.double().repeat_interleave(128, 1)).float()
            else:
                c = torch.randint(0, 16, (N, K), generator=g)
                am = (torch.rand(N * K // 64, generator=g) * 0.1 + 0.01).float()
                fw[m + ".weight"] = bnb_pack(c)
                fw[m + ".weight.absmax"], fw[m + ".weight.quant_map"] = am, NF4T.clone()
                fw[m + ".weight.quant_state.bitsandbytes__nf4"] = bnb_state(N, K)
                flt[m + ".weight"] = (NF4T.double()[c] * am.double().view(N, K // 64).repeat_interleave(64, 1)).float()
    qc = ({"quant_method": "compressed-tensors", "format": "pack-quantized"} if kind == "ct" else
          {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4"})
    cfg = {"model_type": "llama", "vocab_size": V_, "hidden_size": D, "intermediate_size": I,
           "num_hidden_layers": L, "num_attention_heads": H, "num_key_value_heads": KV, "rms_norm_eps": 1e-6,
           "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False,
           "max_position_embeddings": 64, "torch_dtype": "float16"}
    out = []
    for sub, w, q in (("q", fw, qc), ("f", flt, None)):
        d = os.path.join(path, sub)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(dict(cfg, quantization_config=q) if q else cfg, f)
        save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(d, "model.safetensors"))
        out.append(d)
    return out


@pytest.mark.parametrize("kind,spec", [("ct", "int4:g128:zp"), ("nf4", "nf4")])
def test_quantized_folders_load_natively_and_match_their_dequantization(tmp_path, kind, spec):
    qdir, fdir = _folder(str(tmp_path), kind)
    lm = models.from_pretrained(qdir, dtype="f32")
    assert lm.info.quant == spec
    ids = torch.randint(0, V_, (2, 5), generator=torch.Generator().manual_seed(1))
    a, b = lm(ids), models.from_pretrained(fdir, dtype="f32")(ids)
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), float((a - b).abs().max())


# ----------------------------------------------------------------------------- CUDA


def _xw(M, K, N, dtype=torch.float16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(M, K, device="cuda", generator=g).to(dtype),
            torch.randn(N, K, device="cuda", generator=g) * 0.05)


@cuda
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 33, 200])
def test_nf4_kernel_passes_verdict_a(dt, M):
    x, w = _xw(M, 512, 200, dt)
    chk = V.verify_kernel(x, F.quantize_weight(w, "nf4"))
    assert chk.ok, chk.message()


@cuda
@pytest.mark.parametrize("bug,named", [("block_scale_shift", "a wrong scale"), ("level_off_by_one", "")])
def test_nf4_injected_bugs_are_ts460(bug, named):
    x, w = _xw(64, 1024, 128)
    chk = V.verify_kernel(x, F.quantize_weight(w, "nf4"), inject=bug)
    assert chk.code == "TS460" and chk.ratio > 10, chk.message()
    assert named in " ".join(chk.diagnosis)


@cuda
@pytest.mark.parametrize("kind", ["ct", "nf4"])
def test_compiled_quantized_folders_on_cuda(tmp_path, kind):
    from truestar.compiler import CompiledExecutor
    qdir, fdir = _folder(str(tmp_path), kind)
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    ids = torch.randint(0, V_, (2, 5), generator=torch.Generator().manual_seed(1))
    got = lm(ids).float().cpu()
    want = models.from_pretrained(fdir, dtype="f32")(ids).float()
    assert float((got - want).norm() / want.norm()) < 2e-2
