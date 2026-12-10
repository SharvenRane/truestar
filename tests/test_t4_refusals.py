"""Below sm_80 / sm_89 (Kaggle T4 suite, 2026-12-01): kernels this GPU does not have are refused with
a TS code before anything compiles, never a Triton CompilationError or a column of per case errors.
The capability is forced here (torch reports sm_75), so these run on any CUDA GPU."""

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture
def sm75(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))


@gpu
def test_fp8_kernels_refuse_below_sm89_with_ts1890(monkeypatch):
    """Before: the E4M3 group quantizer failed in Triton ('type fp8e4nv not supported in this
    architecture'); now every FP8 entry refuses first."""
    from truestar.quant import formats as F, kernels as Q
    x = torch.randn(4, 256, device="cuda", dtype=torch.float16)
    qw = F.quantize_weight(torch.randn(128, 256, device="cuda") * 0.05, "fp8_e4m3:b128")
    # capability forced only now: nothing below may compile (it would build an sm_75 binary)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    calls = {
        "fp8 group activation quantizer": lambda: Q.quant_act_fp8_groups(x),
        "fp8 activation quantizer": lambda: Q.quant_act_fp8(x, "e4m3"),
        "fp8 block matmul": lambda: Q.matmul_fp8_block(
            F.QuantAct(F.parse("fp8_e4m3:b128"), x.to(torch.float8_e4m3fn), torch.ones(4, 2, device="cuda")), qw),
        "quantized_matmul": lambda: Q.quantized_matmul(x, qw),
    }
    for what, call in calls.items():
        with pytest.raises(Q.QuantKernelError, match=r"\[TS1890\].*sm_89.*sm_75"):
            call()


@gpu
@pytest.mark.parametrize("cc", [(8, 6), (7, 5)])
def test_nvfp4_activation_quantizer_refuses_below_sm89_with_ts1890(monkeypatch, cc):
    """Fails before: quant_act_fp4(x, "nvfp4") had no capability check of its own (only the
    quantized_matmul route checked, ahead of it), so the public quantizer and lpgemm's nvfp4 GEMM,
    which calls it directly, reached Triton's 'type fp8e4nv not supported in this architecture' on an
    A10G (the E4M3 block scales). MXFP4 (E8M0 scales, no float8 type) is not refused."""
    from truestar.quant import kernels as Q
    x = torch.randn(4, 256, device="cuda", dtype=torch.float16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cc)
    with pytest.raises(Q.QuantKernelError, match=rf"\[TS1890\] nvfp4 activation quantizer.*sm_89.*sm_{cc[0]}{cc[1]}"):
        Q.quant_act_fp4(x, "nvfp4")
    asked = []
    monkeypatch.setattr(Q, "_need_cc", lambda t, what, cc=Q.FP8_MIN_CC: asked.append(what))
    monkeypatch.setattr(Q, "_quant_fp4_rows", None)    # nothing may launch under the forced cc
    with pytest.raises(TypeError):
        Q.quant_act_fp4(x, "mxfp4")
    assert asked == []


@gpu
@pytest.mark.parametrize("cc", [(8, 6), (7, 5)])
def test_mxfp8_e4m3_matmul_refuses_below_sm89_with_ts1890(monkeypatch, cc):
    """Fails before: mx_kernels.matmul (and MXLinear, an imported MXFP8 checkpoint's layer) had no
    capability check, so an E4M3 operand reached Triton's 'type fp8e4nv not supported in this
    architecture' on an A10G (12-09 final suite, test_quant_mx_ckpt.py). E5M2 x E5M2 compiles there and
    passes verdict (a), so it is not refused. Nothing launches under the forced capability: the kernel is
    replaced by None, so a call that gets past the check raises TypeError."""
    from truestar.quant import kernels as Q, mx, mx_kernels as MK
    g = torch.Generator().manual_seed(0)
    q = {f: mx.quantize(torch.randn(8, 128, generator=g), f) for f in ("mxfp8_e4m3", "mxfp8_e5m2")}
    q = {f: mx.MXTensor(t.fmt, t.codes.cuda(), t.scale_codes.cuda(), t.rule) for f, t in q.items()}
    monkeypatch.setattr(MK, "_mx_kernel", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cc)
    msg = rf"\[TS1890\] mxfp8_e4m3 matmul.*sm_89.*sm_{cc[0]}{cc[1]}"
    for fa, fb in (("mxfp8_e4m3", "mxfp8_e4m3"), ("mxfp8_e4m3", "mxfp8_e5m2"), ("mxfp8_e5m2", "mxfp8_e4m3")):
        with pytest.raises(Q.QuantKernelError, match=msg):
            MK.matmul(q[fa], q[fb])
    with pytest.raises(Q.QuantKernelError, match=msg):
        MK.MXLinear(q["mxfp8_e4m3"], name="l")(torch.randn(2, 128, device="cuda"))
    asked = []
    monkeypatch.setattr(Q, "_need_cc", lambda t, what, cc=Q.FP8_MIN_CC: asked.append(what))
    with pytest.raises(TypeError):
        MK.matmul(q["mxfp8_e5m2"], q["mxfp8_e5m2"])
    assert asked == []


@gpu
def test_int_formats_are_not_refused(monkeypatch):
    """The check is FP8 only: the weight only int4 entry never asks for sm_89 (no kernel is run under
    the forced capability: Triton would compile for sm_75 and cache a binary this GPU cannot run)."""
    from truestar.quant import formats as F, kernels as Q
    asked = []
    monkeypatch.setattr(Q, "_need_cc", lambda t, what, cc=Q.FP8_MIN_CC: asked.append(what))
    x = torch.randn(4, 256, device="cuda", dtype=torch.float16)
    qw = F.quantize_weight(torch.randn(128, 256, device="cuda") * 0.05, "int4:g64")
    assert Q.quantized_matmul(x, qw).shape == (4, 128) and asked == []
    Q.quant_act_fp8(x, "e4m3") if torch.cuda.get_device_capability() >= (8, 9) else None
    assert asked == (["fp8 activation quantizer"] if torch.cuda.get_device_capability() >= (8, 9) else [])


@pytest.fixture
def smem64k(monkeypatch):
    """Triton's device properties report a T4's 64 KiB of shared memory per block (its load check
    and attention_bwd's stage estimate read them)."""
    import triton
    utils = triton.runtime.driver.active.utils
    real = utils.get_device_properties

    def props(device):
        p = dict(real(device))
        p["max_shared_mem"] = min(int(p["max_shared_mem"]), 65536)
        return p
    monkeypatch.setattr(utils, "get_device_properties", props)


@gpu
@pytest.mark.parametrize("D", [64, 80, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_backward_at_64k_same_bits_or_ts700(D, dtype, causal, smem64k, monkeypatch):
    """Before: Triton's OutOfResources escaped from the backward kernels (head dim 128: 66560 and
    77824 bytes over a T4's 65536). After: fewer stages with the same bits, else TS700."""
    from truestar.compiler import attention_bwd as AB
    from truestar.kernel.triton_backend import ConfigResourceError
    g = torch.Generator(device="cuda").manual_seed(D)
    q, k, v, do = (torch.randn(1, 2, 200, D, device="cuda", generator=g).to(dtype) for _ in range(4))
    o = torch.randn(1, 2, 200, D, device="cuda", generator=g).to(dtype)
    try:
        got = AB.attention_grad(q, k, v, o, do, D ** -0.5, causal)
    except ConfigResourceError as e:
        assert "TS700" in str(e) and "65536" in str(e)
        return
    monkeypatch.undo()                                    # the GPU's own limit: the default stages
    want = AB.attention_grad(q, k, v, o, do, D ** -0.5, causal)
    assert torch.equal(got, want)


@pytest.fixture
def t4_tiles(monkeypatch, smem64k):
    """The sm_75 tile rules forced on (this GPU's code, a T4's 64 KiB limit): the T4 tiles must fit."""
    from truestar.compiler import attention_bwd as AB
    from truestar.kernel import triton_backend as tb
    monkeypatch.setattr(AB, "sm75", lambda device: True)
    monkeypatch.setattr(tb, "_sm75", lambda: True)


@gpu
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("dtype,bar", [(torch.float32, 2e-5), (torch.bfloat16, 3e-2), (torch.float16, 5e-3)])
@pytest.mark.parametrize("causal", [False, True])
def test_t4_tiles_fit_64k_backward(D, dtype, bar, causal, t4_tiles):
    """Owner call 12-01: with TILES_SM75 the backward runs inside 64 KiB (before: TS700 at float32 head
    dim 64 and above on the real T4) and stays within the dtype's bar of float64."""
    from truestar.compiler import attention_bwd as AB
    from truestar.ir.attention_grad import reference_grad
    g = torch.Generator().manual_seed(D + causal)
    q, k, v, do = (torch.randn(1, 2, 200, D, generator=g) for _ in range(4))
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=D ** -0.5)
    got = AB.attention_grad(*(t.to(dtype).cuda() for t in (q, k, v, o, do)), D ** -0.5, causal)
    for a, b in zip(got, reference_grad(q, k, v, do, D ** -0.5, causal)):
        assert float((a.double().cpu() - b).norm() / b.norm()) < bar


@gpu
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_t4_blocks_fit_64k_forward(D, dt, t4_tiles):
    """The forward attention kernel with the sm_75 blocks (at most 64 x 32, 4 warps, 1 stage) runs inside
    64 KiB; its first call check verifies it against float64."""
    from truestar import kernel as K
    from truestar.kernel import ir as kir
    q, k, v = (kir.buffer(n, (K.sym("T"), D), dt) for n in ("q", "k", "v"))
    i, j, e, d = K.axis("i", K.sym("T")), K.axis("j", K.sym("T")), K.axis("e", D), K.axis("d", D)
    s = kir.reduce_sum(e, q[i, e] * k[j, e]) * (D ** -0.5)
    o = kir.reduce_sum(j, K.softmax_weight(s, over=j) * v[j, d])
    fn = K.compile(kir.kernel(f"t4fwd_{dt}_{D}", [kir.output("o", (i, d), o, "float32")]), "cuda")
    g = torch.Generator(device="cuda").manual_seed(D)
    args = [torch.randn(300, D, device="cuda", generator=g).to(getattr(torch, dt)) for _ in range(3)]
    fn(*args)
    L = next(iter(fn._fast.values()))
    assert L.config["BM"] <= 64 and L.config["BN"] <= 32 and L.config["num_stages"] == 1
    # float32 head dim 128 (split products) takes 16 rows, every case 4 warps
    # (tests/test_t4_compile_fit.py checks the bytes against 64 KiB)
    assert L.config["num_warps"] == 4
    assert L.config["BM"] == (16 if (dt, D) == ("float32", 128) else 64)


@gpu
def test_gpuaudit_refuses_a_pre_sm80_gpu_once_with_ts1331(sm75, tmp_path, capsys):
    """Before: every case of the same bits run was recorded as a PortableTensorCoreError finding."""
    from truestar.gpuaudit.audit import run_device
    from truestar.gpuaudit.__main__ import main
    from truestar.kernel.tcexact import PortableTensorCoreError
    with pytest.raises(PortableTensorCoreError) as e:
        run_device("cuda:0", repeats=1)
    assert e.value.code == "TS1331"
    assert main(["run", "--device", "cuda:0", "--out", str(tmp_path / "r.json")]) == 2
    assert "TS1331" in capsys.readouterr().out
    assert not (tmp_path / "r.json").exists()


@gpu
@pytest.mark.parametrize("causal", [False, True])
def test_t4_float32_d128_tile_keeps_the_bits_of_64_rows(causal, t4_tiles):
    """R21-M6: the sm_75 float32 head dim 128 forward takes 16 x 32 with 4 warps (49152 B on sm_75; the
    64 x 32 tile took 98304 B, 32 x 32 with 2 warps exactly 65536 B). Forced on this GPU, 16, 32 and 64
    rows with 4 warps give the same bits (on a real T4 the 64 row tile is refused, TS700: 16 and 32 rows
    are compared there), and the default is 16 x 32 with 4 warps. Before (the 2 warp
    tile): 22394 of 128000 elements differed from 64 x 32 with 4 warps, full mask, RTX 5060."""
    from truestar import kernel as K
    from truestar.kernel import ir as kir
    from truestar.kernel import triton_backend as tb
    D = 128
    q, k, v = (kir.buffer(n, (K.sym("T"), D), "float32") for n in ("q", "k", "v"))
    i, j, e, d = K.axis("i", K.sym("T")), K.axis("j", K.sym("T")), K.axis("e", D), K.axis("d", D)
    s = kir.reduce_sum(e, q[i, e] * k[j, e]) * (D ** -0.5)
    if causal:
        s = K.where(kir.Index(j) <= kir.Index(i), s, K.NEG_INF)
    o = kir.reduce_sum(j, K.softmax_weight(s, over=j) * v[j, d])
    kern = kir.kernel(f"t4bits_{int(causal)}", [kir.output("o", (i, d), o, "float32")])
    g = torch.Generator(device="cuda").manual_seed(7 + causal)
    args = [torch.randn(1000, D, device="cuda", generator=g) for _ in range(3)]
    base = dict(BN=32, num_warps=4, num_stages=1, LPT=True, SPLIT=True, KV_CHUNK=0)
    default = K.compile(kern, "cuda", deterministic=True)
    out_default = default(*args)
    cfg = next(iter(default._fast.values())).config
    assert (cfg["BM"], cfg["BN"], cfg["num_warps"]) == (16, 32, 4)
    # A real T4 (AWS g4dn 12-03) cannot run the 64 row tile at all: 98304 B against its 65536, TS700
    # for the forced config. There the 16 and 32 row tiles (4 warps) are compared, and 64 must be the
    # one refused for shared memory; on a GPU with more shared memory all three run.
    outs, refused = [], []
    for bm in (16, 32, 64):
        try:
            outs.append(K.compile(kern, "cuda", deterministic=True, _config=dict(base, BM=bm))(*args))
        except tb.ConfigResourceError as e:
            assert "TS700" in str(e) and "shared memory" in str(e), e
            refused.append(bm)
    # the GPU's own limit (t4_tiles reports 64 KiB to Triton's estimates; the launch checks the real one)
    smem = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    assert refused == ([64] if smem < 98304 else []), (refused, smem)
    assert len(outs) >= 2 and all(torch.equal(out_default, o) for o in outs)
