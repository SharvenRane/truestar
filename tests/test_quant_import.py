"""int8 dynamic (W8A8 INT8), asymmetric int4 (zero points), 128 x 128 block FP8, and the import of
GPTQ, AWQ and FP8 checkpoints (docs/QUANT.md, "Checkpoints and the formats PyTorch users ask
for"). CPU tests first (OVH), CUDA tests after."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from truestar import codes
from truestar.quant import ckpt
from truestar.quant import formats as F
from gpucaps import fp8, fp8_or_refused
from truestar.quant import verify as V

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")
F64 = torch.float64


# ----------------------------------------------------------------------------- packers written
# from the documented layouts, independent of truestar.quant.ckpt


def gptq_pack(q_kn: torch.Tensor, z_gn: torch.Tensor, v1: bool, reverse_nibbles: bool = False):
    """Logical codes q [K, N] and zeros z [K/G, N] (0..15) to GPTQ qweight [K/8, N] and qzeros
    [K/G, N/8], int32, code j of a word at bits 4j (v1 stores zero - 1, wrapped to 4 bits)."""
    K, N = q_kn.shape
    qw = torch.zeros((K // 8, N), dtype=torch.int64)
    for j in range(8):
        sh = 4 * (7 - j) if reverse_nibbles else 4 * j
        qw |= q_kn[j::8].long() << sh
    zs = ((z_gn.long() - 1) & 15) if v1 else z_gn.long()
    qz = torch.zeros((z_gn.shape[0], N // 8), dtype=torch.int64)
    for j in range(8):
        qz |= zs[:, j::8] << (4 * j)
    to32 = lambda t: torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
    return to32(qw), to32(qz)


def awq_pack(q_kn: torch.Tensor, z_gn: torch.Tensor, order=(0, 2, 4, 6, 1, 3, 5, 7)):
    """AWQ GEMM: field i of word c holds column 8c + order[i]; packed along the output dim."""
    def pack(t):
        R, N = t.shape
        w = torch.zeros((R, N // 8), dtype=torch.int64)
        for i in range(8):
            w |= t[:, order[i]::8].long() << (4 * i)
        return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
    return pack(q_kn), pack(z_gn)


def logical(K=256, N=64, G=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 16, (K, N), generator=g)
    z = torch.randint(0, 16, (K // G, N), generator=g)
    s = (torch.rand(K // G, N, generator=g) * 0.01 + 1e-3).half()
    return q, z, s


def expected(q, z, s, gi):
    return ((q.double() - z.double()[gi]) * s.double()[gi]).T          # [N, K]


# ----------------------------------------------------------------------------- formats (CPU)


def test_new_specs_parse_and_refuse():
    f = F.parse("int4:g64:zp")
    assert f.zp and f.group == 64 and f.spec == "int4:g64:zp"
    assert F.parse("int8_dyn").activations and F.parse("int8_dyn").bits == 8
    b = F.parse("fp8_e4m3:b128")
    assert b.scale == "block" and b.group == 128 and b.activations
    for bad in ("int4:zp:g64", "int4:g48:zp", "fp8_e5m2:b128", "fp8_e4m3:b64", "int8dyn"):
        with pytest.raises(F.FormatError):
            F.parse(bad)


@pytest.mark.parametrize("G", [32, 128])
def test_int4_zero_point_layout_and_exact_dequantize(G):
    g = torch.Generator().manual_seed(2)
    w = torch.randn(16, 256, generator=g) * 0.1 + 0.03       # off center: zero points matter
    q = F.quantize_weight(w, f"int4:g{G}:zp")
    u, z, s = q.codes(), q.zeros_f64(), q.scales_f64()
    assert int(u.min()) >= 0 and int(u.max()) <= 15 and q.zero.max() <= 15
    assert torch.equal(q.dequantize(), (u.double() - z) * s)
    b = int(q.data[0, 0])
    assert (b & 15) == int(u[0, 0]) and (b >> 4) == int(u[0, G // 2])
    sym = F.quantize_weight(w, f"int4:g{G}")
    err = lambda t: float((t.dequantize() - w.double()).norm())
    assert err(q) < err(sym)                                   # asymmetric fits an offset better


def test_fp8_block_weight_scales_per_128_square():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(200, 256, generator=g)
    w[130:, 128:] *= 50                                        # one block much larger
    q = F.quantize_weight(w, "fp8_e4m3:b128")
    assert q.scale.shape == (2, 2) and q.scale.dtype == torch.float32
    assert float(q.scale[1, 1]) > 20 * float(q.scale[0, 0])
    assert float((q.dequantize() - w.double()).norm() / w.double().norm()) < 0.06


# ----------------------------------------------------------------------------- GPTQ / AWQ (CPU)


@pytest.mark.parametrize("v1", [True, False])
@pytest.mark.parametrize("act_order", [False, True])
def test_gptq_import_is_exact(v1, act_order):
    K, N, G = 256, 64, 128
    q, z, s = logical(K, N, G)
    z[z == 0] = 1                                              # no wrapped v1 zeros here
    gi = torch.arange(K) // G
    if act_order:
        gi = gi[torch.randperm(K, generator=torch.Generator().manual_seed(4))]
    qw, qz = gptq_pack(q, z, v1)
    w, issues = ckpt.from_gptq(qw, qz, s, gi.int(), group_size=G,
                               checkpoint_format="gptq" if v1 else "gptq_v2")
    assert issues == []
    assert w.fmt.spec == "int4:g128:zp" and (w.perm is not None) == act_order
    assert torch.equal(w.dequantize(), expected(q, z, s, gi))


def test_gptq_planted_layout_errors_are_seen():
    """The import test has teeth at real bug size: v2 zeros read as v1 are one quantization step
    off on every weight; a packer with the nibbles of each word reversed is not this layout."""
    K, N, G = 256, 64, 128
    q, z, s = logical(K, N, G)
    z = z.clamp(max=14)
    gi = torch.arange(K) // G
    want = expected(q, z, s, gi)
    qw, qz = gptq_pack(q, z, v1=False)
    w, _ = ckpt.from_gptq(qw, qz, s, None, group_size=G, checkpoint_format="gptq")   # wrong flag
    step = (want - w.dequantize()) / s.double()[gi].T
    assert torch.equal(step, torch.ones_like(step))            # exactly one step everywhere
    qw2, qz2 = gptq_pack(q, z, v1=False, reverse_nibbles=True)
    w2, _ = ckpt.from_gptq(qw2, qz2, s, None, group_size=G, checkpoint_format="gptq_v2")
    assert not torch.equal(w2.dequantize(), want)


def test_gptq_v1_wrapped_zero_is_ts465_and_read_as_zero():
    K, N, G = 128, 16, 128
    q, z, s = logical(K, N, G)
    z[z == 0] = 1
    z[0, :3] = 0                                               # stored as 15 in v1
    qw, qz = gptq_pack(q, z, v1=True)
    w, issues = ckpt.from_gptq(qw, qz, s, None, group_size=G)
    assert [i.code for i in issues] == ["TS465"] and "3 GPTQ v1 zero points" in issues[0].message
    assert torch.equal(w.dequantize(), expected(q, z, s, torch.arange(K) // G))


def test_awq_import_is_exact_and_order_matters():
    K, N, G = 256, 64, 64
    q, z, s = logical(K, N, G, seed=5)
    gi = torch.arange(K) // G
    qw, qz = awq_pack(q, z)
    w = ckpt.from_awq(qw, qz, s, group_size=G)
    assert torch.equal(w.dequantize(), expected(q, z, s, gi))
    qw2, qz2 = awq_pack(q, z, order=tuple(range(8)))           # GPTQ style order: not AWQ
    assert not torch.equal(ckpt.from_awq(qw2, qz2, s, group_size=G).dequantize(), w.dequantize())


def test_refusals_are_ts464():
    q, z, s = logical(256, 64, 128)
    qw, qz = gptq_pack(q, z, v1=False)
    for kw in ({"bits": 8}, {"group_size": 96}, {"checkpoint_format": "marlin"}):
        with pytest.raises(ckpt.QuantImportError) as e:
            ckpt.from_gptq(qw, qz, s, **kw)
        assert e.value.code == "TS464" and "TS464" in str(e.value)
    # float32 scales that float16 cannot hold are imported exactly as float32 affine scales (0.3: the
    # int4 kernels need float16 scales, the affine format holds float16, bfloat16 and float32 ones) ...
    s32 = s.float() * (1 + 2 ** -20)
    w, _ = ckpt.from_gptq(qw, qz, s32, checkpoint_format="gptq_v2")
    assert w.fmt.spec.startswith("affine"), w.fmt.spec
    # ... and scales that float32 cannot hold either are still refused with TS464
    with pytest.raises(ckpt.QuantImportError) as e:
        ckpt.from_gptq(qw, qz, s.double() * (1 + 2 ** -40), checkpoint_format="gptq_v2")
    assert e.value.code == "TS464"
    bad_gi = torch.zeros(256, dtype=torch.int32)               # every input in group 0
    with pytest.raises(ckpt.QuantImportError):
        ckpt.from_gptq(qw, qz, s, bad_gi, checkpoint_format="gptq_v2")
    w8 = torch.randn(64, 256).to(torch.float8_e4m3fn)
    with pytest.raises(ckpt.QuantImportError):
        ckpt.from_fp8(w8, weight_scale_inv=torch.ones(2, 2), block=(128, 128))     # wrong shape
    with pytest.raises(ckpt.QuantImportError):
        ckpt.from_fp8(w8, weight_scale_inv=torch.ones(1, 4), block=(64, 64))


def test_fp8_imports_tensor_channel_and_block():
    g = torch.Generator().manual_seed(6)
    N, K = 192, 256
    w8 = (torch.randn(N, K, generator=g) * 50).to(torch.float8_e4m3fn)
    el = w8.view(torch.uint8).long()
    vals = F.E4M3.decode(el)
    st = torch.tensor([0.0123])
    sc = torch.rand(N, 1, generator=g) + 0.5
    sb = torch.rand(2, 2, generator=g) + 0.5
    a = ckpt.from_fp8(w8, weight_scale=st)
    b = ckpt.from_fp8(w8, weight_scale=sc)
    c = ckpt.from_fp8(w8, weight_scale_inv=sb, block=(128, 128))
    assert (a.fmt.spec, b.fmt.spec, c.fmt.spec) == ("fp8_e4m3:tensor", "fp8_e4m3:channel",
                                                     "fp8_e4m3:b128")
    assert torch.equal(a.dequantize(), vals * st.double())
    assert torch.equal(b.dequantize(), vals * sc.double())
    blk = sb.double().repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)
    assert torch.equal(c.dequantize(), vals * blk)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.up = nn.Linear(256, 64, bias=True)
        self.down = nn.Linear(64, 256, bias=False)


def _tiny_ckpt():
    q, z, s = logical(256, 64, 128, seed=7)
    qw, qz = gptq_pack(q, z.clamp(min=1), v1=True)
    sd = {"norm.weight": torch.ones(256), "norm.bias": torch.zeros(256),
          "up.qweight": qw, "up.qzeros": qz, "up.scales": s, "up.bias": torch.arange(64.0),
          "up.g_idx": (torch.arange(256) // 128).int()}
    w8 = torch.randn(256, 64).to(torch.float8_e4m3fn)
    sd["down.weight"] = w8
    sd["down.weight_scale"] = torch.full((256, 1), 0.5)
    sd["down.input_scale"] = torch.tensor(0.1)
    return sd, {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": False}


def test_load_into_replaces_linears_and_loads_the_rest():
    from truestar.quant.model import QuantLinear
    sd, cfg = _tiny_ckpt()
    m = Tiny()
    issues = ckpt.load_into(m, sd, cfg, verify=False)
    assert isinstance(m.up, QuantLinear) and isinstance(m.down, QuantLinear)
    assert m.up.qw.fmt.spec == "int4:g128:zp" and m.down.qw.fmt.spec == "fp8_e4m3:channel"
    assert torch.equal(m.up.bias.data, torch.arange(64.0))
    assert [i.code for i in issues] == ["TS466"]
    bad = Tiny()
    bad.up = nn.Linear(256, 32)
    with pytest.raises(ckpt.QuantImportError) as e:
        ckpt.load_into(bad, sd, cfg)
    assert "up" in str(e.value)
    with pytest.raises(ckpt.QuantImportError):
        ckpt.import_linears(sd, {})                            # qweight without a quant_method


def test_dequantize_state_dict_exact_for_int4_reports_rounding_for_fp8():
    sd, cfg = _tiny_ckpt()
    out, issues = ckpt.dequantize_state_dict(sd, cfg, torch.float32)
    assert set(out) == {"norm.weight", "norm.bias", "up.weight", "up.bias", "down.weight"}
    imp = ckpt.import_linears(sd, cfg)
    assert torch.equal(out["up.weight"].double(), imp.weights["up"].dequantize())  # exact in f32
    assert "TS1396" not in [i.code for i in issues]            # 0.5 scales: FP8 exact too
    sd["down.weight_scale"] = torch.full((256, 1), 0.1)        # 24 bit scale x 4 bit element
    _, issues = ckpt.dequantize_state_dict(sd, cfg, torch.bfloat16)
    assert "TS1396" in [i.code for i in issues]


def test_codes_registered():
    for c, s in {"TS464": "quant_format_unsupported", "TS465": "quant_gptq_zero_wrap",
                 "TS466": "quant_static_input_scale"}.items():
        assert codes.slug(c) == s


# ----------------------------------------------------------------------------- the new bars (CPU)


def _i8_act_ref(x: torch.Tensor):
    s = F.div_f32_rn(x.abs().amax(dim=1), 127.0)
    sv = s.double()[:, None]
    q = F.round_half_even_int(torch.where(sv > 0, x.double() / sv, torch.zeros_like(sv)), -127, 127)
    return F.QuantAct(F.parse("int8_dyn"), q.to(torch.int8), s)


def test_int8_dyn_bar_passes_correct_rounding_and_fails_a_planted_error():
    """The derived bar for exact int32 accumulation: an output correctly rounded from the exact
    product passes; one element moved by 10 times the output rounding (a scale read in a
    narrower dtype is that size) fails; one activation code one step off is TS461."""
    g = torch.Generator().manual_seed(8)
    x = (torch.randn(32, 1024, generator=g)).half()
    w = torch.randn(96, 1024, generator=g) * 0.05
    qw = F.quantize_weight(w, "int8_dyn")
    act = _i8_act_ref(x)
    assert V.check_quantizer(x, act) == (0, 0)
    ref = act.dequantize() @ qw.dequantize().T
    y = ref.half()
    ok = V.check_matmul(x, qw, y, act)
    assert ok.ok and ok.ratio <= 1.0
    big = ref.abs().argmax()
    yb = y.clone().view(-1)
    yb[big] = (ref.view(-1)[big] * (1 + 10 * 2.0 ** -11)).half()
    bad = V.check_matmul(x, qw, yb.view_as(y), act)
    assert bad.code == "TS460" and bad.ratio > 3, bad.ratio
    act2 = _i8_act_ref(x)
    act2.data[3, 7] += 1                                       # one code one step off
    assert V.check_matmul(x, qw, y, act2).code == "TS461"


def test_fp8_block_bar_passes_correct_rounding_and_fails_a_planted_error():
    g = torch.Generator().manual_seed(9)
    x = torch.randn(16, 512, generator=g).half()
    w = torch.randn(256, 512, generator=g) * 0.05
    qw = F.quantize_weight(w, "fp8_e4m3:b128")
    B = 128
    s = F.div_f32_rn(x.abs().view(16, 4, B).amax(dim=2), 448.0)
    sv = s.double().repeat_interleave(B, dim=1)
    c = F.E4M3.encode(x.double() / sv)
    act = F.QuantAct(F.parse("fp8_e4m3:b128"), c.to(torch.uint8).view(torch.float8_e4m3fn), s)
    assert V.check_quantizer(x, act) == (0, 0)
    ref = act.dequantize() @ qw.dequantize().T
    y = ref.half()
    assert V.check_matmul(x, qw, y, act).ok
    big = ref.abs().argmax()
    yb = y.clone().view(-1)
    yb[big] = (ref.view(-1)[big] * (1 + 10 * 2.0 ** -11)).half()
    assert V.check_matmul(x, qw, yb.view_as(y), act).code == "TS460"


def test_zero_point_diagnosis_names_an_off_by_one_zero():
    K, G = 512, 128
    s = torch.full((K,), 0.01, dtype=F64)
    wd = torch.randn(K, dtype=F64) * 0.05
    we = wd.clone()
    we[256:384] += 0.01                                        # group 2 one step off
    msg = " ".join(V._zero_offsets(we, wd, s, G, 2.0 ** -11))
    assert "a wrong zero point" in msg and "off by one" in msg and "(2)" in msg
    we[256:384] += torch.linspace(0, 0.003, 128, dtype=F64)   # not a constant: not a zero point
    assert V._zero_offsets(we, wd, s, G, 2.0 ** -11) == []


# ----------------------------------------------------------------------------- kernels (CUDA)


def _xw(M, K, N, dtype=torch.float16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, K, device="cuda", generator=g).to(dtype)
    w = torch.randn(N, K, device="cuda", generator=g) * 0.05 + 0.01
    return x, w


@cuda
@pytest.mark.parametrize("spec", ["int4:g128:zp", "int4:g32:zp", "int8_dyn"])
def test_new_kernels_in_bfloat16(spec):
    x, w = _xw(70, 512, 96, torch.bfloat16)
    chk = V.verify_kernel(x, F.quantize_weight(w, spec))
    assert chk.ok, chk.message()


@cuda
def test_int8_dyn_quantizer_exact_and_planted_truncation_is_ts461():
    from truestar.quant import kernels as Q
    g = torch.Generator(device="cuda").manual_seed(3)
    x = (torch.randn(256, 512, device="cuda", generator=g)
         * torch.logspace(-6, 1, 256, device="cuda")[:, None]).half()
    x[5] = 0
    assert V.check_quantizer(x, Q.quant_act_i8(x)) == (0, 0)
    act = fp8_or_refused(lambda: Q.quant_act_fp8_groups(x))     # FP8: sm_89 or newer, else TS1890
    assert act is None or V.check_quantizer(x, act) == (0, 0)
    qw = F.quantize_weight(torch.randn(64, 512, device="cuda") * 0.05, "int8_dyn")
    chk = V.verify_kernel(x, qw, inject="act_truncate")
    assert chk.code == "TS461" and chk.quantizer_mismatches > 1000


@cuda
@pytest.mark.parametrize("spec,bug,named,min_ratio", [
    ("int4:g128:zp", "zero_next_group", "a wrong zero point", 100),
    ("int4:g128:zp", "zero_off_by_one", "the zero point is off by one", 10),
    ("int4:g128:zp", "group_scale_shift", "got the scale of group 1", 100),
    ("int8_dyn", "channel_scale_shift", "a wrong scale", 100),
    pytest.param("fp8_e4m3:b128", "weight_block_row_shift", "a wrong scale", 100, marks=fp8),
])
def test_injected_bugs_in_new_kernels_are_named(spec, bug, named, min_ratio):
    x, w = _xw(64, 1024, 256)
    qw = F.quantize_weight(w, spec)
    chk = V.verify_kernel(x, qw, inject=bug, layer="mlp.up")
    assert chk.code == "TS460" and chk.ratio > min_ratio, chk.message()
    assert named in " ".join(chk.diagnosis), chk.diagnosis


@cuda
def test_planted_small_bugs_fail_the_derived_bars():
    """Real bug size, near the rounding: an activation scale read through bfloat16 (relative
    error up to 2^-9, four float16 output roundings) fails the int8 bar; the next K block's
    activation scale in block FP8 fails too."""
    x, w = _xw(64, 1024, 256)
    chk = V.verify_kernel(x, F.quantize_weight(w, "int8_dyn"), inject="scale_bf16")
    assert chk.code == "TS460" and chk.ratio > 1.5, chk.ratio
    chk = fp8_or_refused(lambda: V.verify_kernel(x, F.quantize_weight(w, "fp8_e4m3:b128"),
                                                 inject="act_group_shift", diagnose_on_fail=False))
    assert chk is None or (chk.code == "TS460" and chk.ratio > 100)


@cuda
@pytest.mark.parametrize("K", [4096, 1000])
def test_int8_dyn_rows_are_batch_invariant(K):
    from truestar.quant import kernels as Q
    g =torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn(200, K, device="cuda", generator=g).half()
    qw = F.quantize_weight(torch.randn(320, K, device="cuda", generator=g) * 0.05, "int8_dyn")
    full = Q.quantized_matmul(x, qw)
    for M in (1, 16, 33):
        assert torch.equal(Q.quantized_matmul(x[:M], qw), full[:M])


@cuda
def test_imported_gptq_act_order_and_awq_pass_verdict_a_on_the_gpu():
    K, N, G = 512, 192, 128
    q, z, s = logical(K, N, G, seed=12)
    gi = (torch.arange(K) // G)[torch.randperm(K, generator=torch.Generator().manual_seed(1))]
    qw, qz = gptq_pack(q, z.clamp(min=1), v1=True)
    w1, _ = ckpt.from_gptq(qw, qz, s, gi.int(), group_size=G)
    qa, za = awq_pack(q, z)
    w2 = ckpt.from_awq(qa, za, s, group_size=G)
    x = torch.randn(40, K, device="cuda").half()
    for w in (w1, w2):
        chk = V.verify_kernel(x, w.to("cuda"))
        assert chk.ok, chk.message()


@cuda
def test_load_into_model_runs_and_checks_its_first_call():
    sd, cfg = _tiny_ckpt()
    m = Tiny().cuda().half()
    ckpt.load_into(m, {k: v.cuda() for k, v in sd.items()}, cfg)
    x = torch.randn(3, 5, 256, device="cuda").half()
    h = m.up(m.norm(x))                              # int4: every GPU
    assert m.up.checks and m.up.checks[0].ok
    y = fp8_or_refused(lambda: m.down(h))            # FP8: sm_89 or newer, else TS1890
    if y is not None:
        assert y.shape == (3, 5, 256) and torch.isfinite(y).all()
        assert m.down.checks[0].ok
