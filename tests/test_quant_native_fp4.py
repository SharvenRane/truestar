"""MXFP4 and NVFP4 folders loaded by ``truestar.models.from_pretrained`` as native quantized layers
(``QuantizedLinear``, the IR op ``quant_linear``), not as float weights.

The ``mxfp4`` and ``nvfp4`` formats are W4A4: the activations are quantized at run time too. So only
a folder whose config declares 4 bit activations loads natively (ModelOpt ``quant_algo: NVFP4``,
compressed tensors config groups with 4 bit ``input_activations``); a weights only folder stays TS464
and points at ``dequantize=True``. The reference interpreter computes each layer from the file's own
codes and scales, the activations rounded by the format's rule; that rule is checked here against an
independent quantizer written from the OCP MX and NVFP4 definitions (not from truestar.quant). On CUDA
the compiled model runs the FP4 kernel (MXFP4 on sm_89 and newer, NVFP4 on sm_100 and newer; the
float64 reference rounded once elsewhere), checked against float64 on its first call.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

pytest.importorskip("safetensors")

import truestar                                                       # noqa: E402
from truestar import Tensor, models, ops                              # noqa: E402
from truestar.interop.safetensors import save_file                    # noqa: E402
from truestar.quant import formats as F                               # noqa: E402
from truestar.quant import native as QN                               # noqa: E402

from test_quant_mx_ckpt import e4m3, ref_mxfp4, ref_nvfp4  # noqa: E402

F64 = torch.float64
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="FP4 kernels need CUDA")
V, D, I, H, KV, L = 64, 128, 256, 2, 1, 2
HD = D // H
LINEARS = {"self_attn.q_proj": (H * HD, D), "self_attn.k_proj": (KV * HD, D),
           "self_attn.v_proj": (KV * HD, D), "self_attn.o_proj": (D, H * HD),
           "mlp.gate_proj": (I, D), "mlp.up_proj": (I, D), "mlp.down_proj": (D, I)}
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=F64)


# ----------------------------------------------------------------------------- independent rules


def _nearest_even(v: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """|v| rounded to the nearest grid value, ties to the even grid index (the even mantissa of both
    E2M1 and E4M3, whose codes count up the grid), values past the top saturating to the top."""
    a = v.abs().clamp(max=float(grid[-1]))
    d = (a[..., None] - grid).abs()
    best = d.min(dim=-1, keepdim=True).values
    idx = torch.arange(grid.numel())
    cand = torch.where(d == best, idx, torch.full_like(idx, 10 ** 6))
    even = torch.where((d == best) & (idx % 2 == 0), idx, torch.full_like(idx, 10 ** 6))
    pick = torch.where(even.min(dim=-1).values < 10 ** 6, even.min(dim=-1).values, cand.min(dim=-1).values)
    return torch.sign(v) * grid[pick]


def _e4m3_grid() -> torch.Tensor:
    return e4m3(torch.arange(0, 0x7F, dtype=torch.int64))           # 0 .. 448, codes 0x00 .. 0x7E


def ref_act_mxfp4(x: torch.Tensor) -> torch.Tensor:
    """OCP MX: per 32 inputs, scale 2^(floor(log2 amax) - emax(E2M1) = 2), elements E2M1 of x / scale."""
    M, K = x.shape
    b = x.view(M, K // 32, 32)
    am = b.abs().amax(dim=2, keepdim=True)
    e = torch.floor(torch.log2(torch.where(am > 0, am, torch.ones_like(am))))
    s = torch.where(am > 0, torch.ldexp(torch.ones_like(am), (e - 2).long()), torch.zeros_like(am))
    q = torch.where(s > 0, b / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(b))
    return (_nearest_even(q, E2M1_GRID) * s).view(M, K)


def ref_act_nvfp4(x: torch.Tensor) -> torch.Tensor:
    """NVFP4: one float32 tensor scale amax / (448 * 6) (x float32 valued, so the float32 division is
    correctly rounded), per 16 inputs an E4M3 scale amax / 6 over it, elements E2M1 of x / scale."""
    M, K = x.shape
    ts = (x.abs().amax().to(torch.float32) / torch.tensor(2688.0, dtype=torch.float32)).to(F64)
    b = x.view(M, K // 16, 16)
    am = b.abs().amax(dim=2, keepdim=True)
    s = _nearest_even(am / 6.0 / ts, _e4m3_grid()) * ts
    q = torch.where(s > 0, b / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(b))
    return (_nearest_even(q, E2M1_GRID) * s).view(M, K)


def _x(seed, M=6, K=D):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(M, K, generator=g) * torch.exp(torch.randn(M, 1, generator=g))).float().to(F64)
    x[1] = 0.0                                                         # an all zero row
    x[2, :32] = 0.0                                                    # an all zero block
    x[3, 5] = 0.75 * 2.0 ** -3                                         # values near E2M1 ties
    return x


# ----------------------------------------------------------------------------- folders


def _fp4_bytes(g, N, K):
    return torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.int64).to(torch.uint8)


def _float_rest(g):
    def rnd(*shape):
        return (torch.randn(*shape, generator=g) * 0.08).to(torch.bfloat16)

    w = {"model.embed_tokens.weight": rnd(V, D), "model.norm.weight": 1 + rnd(D), "lm_head.weight": rnd(V, D)}
    for i in range(L):
        s = f"model.layers.{i}."
        w[s + "input_layernorm.weight"] = 1 + rnd(D)
        w[s + "post_attention_layernorm.weight"] = 1 + rnd(D)
    return w


def _ct_qc(fmt, acts=True):
    group = 32 if fmt == "mxfp4" else 16
    spec = {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": group}
    return {"quant_method": "compressed-tensors", "format": f"{fmt}-pack-quantized",
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": spec,
                                          "input_activations": dict(spec, dynamic=True) if acts else None}},
            "ignore": ["lm_head"]}


def fp4_folder(root, kind, acts=True, seed=0, edit=None):
    """A tiny Llama folder whose 14 block linears are MXFP4 (compressed tensors) or NVFP4 (ModelOpt):
    (folder, {linear: float64 value of its weight from the independent decoders})."""
    g = torch.Generator().manual_seed(seed)
    w = _float_rest(g)
    vals = {}
    for i in range(L):
        for n, (N, K) in LINEARS.items():
            p = f"model.layers.{i}.{n}"
            packed = _fp4_bytes(g, N, K)
            if kind == "mxfp4":
                sc = torch.randint(118, 126, (N, K // 32), generator=g, dtype=torch.int64).to(torch.uint8)
                w[p + ".weight_packed"], w[p + ".weight_scale"] = packed, sc
                w[p + ".weight_shape"] = torch.tensor([N, K], dtype=torch.int64)
                vals[p] = ref_mxfp4(packed, sc)
            else:
                sc = torch.randint(0x18, 0x48, (N, K // 16), generator=g, dtype=torch.int64).to(torch.uint8)
                sc = sc.view(torch.float8_e4m3fn)
                t = torch.tensor(2.0 ** -6 * 1.375, dtype=torch.float32)
                w[p + ".weight"], w[p + ".weight_scale"], w[p + ".weight_scale_2"] = packed, sc, t
                w[p + ".input_scale"] = torch.tensor(0.25, dtype=torch.float32)
                vals[p] = ref_nvfp4(packed, sc, t)
    if edit:
        edit(w)
    qc = _ct_qc("mxfp4", acts) if kind == "mxfp4" else {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    cfg = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I,
           "num_hidden_layers": L, "num_attention_heads": H, "num_key_value_heads": KV,
           "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False,
           "max_position_embeddings": 64, "torch_dtype": "bfloat16", "quantization_config": qc}
    d = os.path.join(root, kind)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    save_file(w, os.path.join(d, "model.safetensors"))
    return d, vals


def _ids(seed=5, B=2, T=6):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


def test_kv_cache_scales_of_a_w4a4_folder_are_listed_not_used(tmp_path):
    """ModelOpt NVFP4 releases carry FP8 KV cache scales (kv_cache_scheme FP8, NVFP4/Qwen3-0.6B-FP4):
    the native model keeps its KV cache in the activation dtype, lists them in ``ignored`` with TS466,
    and loads (before: refused as unused tensors)."""
    def kv(w):
        for i in range(L):
            w[f"model.layers.{i}.self_attn.k_proj.k_scale"] = torch.tensor(0.5, dtype=torch.float32)
            w[f"model.layers.{i}.self_attn.v_proj.v_scale"] = torch.tensor(0.5, dtype=torch.float32)

    qdir, _ = fp4_folder(str(tmp_path), "nvfp4", edit=kv)
    lm = models.from_pretrained(qdir, dtype="f64")
    assert lm.info.quant == "nvfp4"
    assert sum(n.endswith(("k_scale", "v_scale")) for n in lm.info.ignored) == 2 * L
    assert any(i.code == "TS466" and "KV" in i.message for i in lm.info.quant_issues)


# ----------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_the_native_activation_rule_is_the_format_rule(kind):
    ref = ref_act_mxfp4 if kind == "mxfp4" else ref_act_nvfp4
    for seed in range(4):
        x = _x(seed)
        assert torch.equal(QN.act_rule(x, F.parse(kind)), ref(x)), seed


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_fp4_folder_loads_as_native_layers_with_the_file_bytes(tmp_path, kind):
    qdir, vals = fp4_folder(str(tmp_path), kind)
    lm = models.from_pretrained(qdir, dtype="f64")
    assert lm.info.quant == kind
    leaf = lm.params["l1"]["mlp"]["down_proj"]
    assert set(leaf) == ({"qdata", "qscale", "qzero"} if kind == "nvfp4" else {"qdata", "qscale"})
    assert leaf["qdata"].dtype == torch.uint8 and tuple(leaf["qdata"].shape) == (D, I // 2)
    qw = QN.weight_of(kind, leaf["qdata"], leaf["qscale"], leaf.get("qzero"))
    assert torch.equal(qw.dequantize(), vals["model.layers.1.mlp.down_proj"])
    if kind == "nvfp4":
        assert "TS466" in [i.code for i in lm.info.quant_issues]    # static input_scale not used
    logits = lm(_ids())
    assert logits.dtype == F64 and torch.isfinite(logits).all()


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_one_layer_is_the_w4a4_product_of_the_file_values(kind):
    """quant_linear in a native function: x rounded by the independent activation rule, times the
    file's weight decoded by the independent decoder, in float64, bit for bit."""
    g = torch.Generator().manual_seed(7)
    N, K = 48, 256
    packed = _fp4_bytes(g, N, K)
    if kind == "mxfp4":
        sc = torch.randint(118, 126, (N, K // 32), generator=g, dtype=torch.int64).to(torch.uint8)
        qw = F.QuantWeight(F.parse("mxfp4"), (N, K), packed, sc)
        wv, act = ref_mxfp4(packed, sc), ref_act_mxfp4
    else:
        sc = torch.randint(0x18, 0x48, (N, K // 16), generator=g, dtype=torch.int64).to(torch.uint8)
        t = torch.tensor([0.0123], dtype=torch.float32)
        qw = F.QuantWeight(F.parse("nvfp4"), (N, K), packed, sc.view(torch.float8_e4m3fn), t)
        wv, act = ref_nvfp4(packed, sc.view(torch.float8_e4m3fn), t), ref_act_nvfp4
    lv = QN.leaves_of(qw)
    x = _x(8, M=5, K=K)
    want = act(x) @ wv.T
    z = lv.get("qzero")

    if kind == "mxfp4":
        @truestar.native
        def f(x: Tensor[5, 256, "f64"], d: Tensor[48, 128, "u8"], s: Tensor[48, 8, "u8"]):
            return ops.quant_linear(x, d, s, None, None, None, spec="mxfp4")
        got = f(x, lv["qdata"], lv["qscale"])
    else:
        @truestar.native
        def f(x: Tensor[5, 256, "f64"], d: Tensor[48, 128, "u8"], s: Tensor[48, 16, "u8"], z: Tensor[1, "f32"]):
            return ops.quant_linear(x, d, s, z, None, None, spec="nvfp4")
        got = f(x, lv["qdata"], lv["qscale"], z)
    assert torch.equal(got.double(), want)


def test_weights_only_fp4_folder_stays_ts464_and_names_dequantize(tmp_path):
    qdir, _ = fp4_folder(str(tmp_path), "mxfp4", acts=False)
    with pytest.raises(models.ModelLoadError) as e:
        models.from_pretrained(qdir)
    assert e.value.code == "TS464"
    assert any("W4A4" in p and "dequantize=True" in p for p in e.value.problems)
    lm = models.from_pretrained(qdir, dtype="f64", dequantize=True)  # the float path is unchanged
    assert torch.isfinite(lm(_ids())).all()


def test_a_planted_scale_error_changes_the_logits(tmp_path):
    def bump(w):
        p = "model.layers.0.self_attn.q_proj.weight_scale"
        s = w[p].clone()
        s[3, 1] += 1
        w[p] = s

    a, _ = fp4_folder(str(tmp_path / "a"), "mxfp4")
    b, _ = fp4_folder(str(tmp_path / "b"), "mxfp4", edit=bump)
    ids = _ids()
    assert not torch.equal(models.from_pretrained(a, dtype="f64")(ids), models.from_pretrained(b, dtype="f64")(ids))


def test_fp4_shape_rule_takes_the_packed_layout():
    from truestar.frontend.errors import FrontendShapeError
    with pytest.raises(FrontendShapeError) as e:
        @truestar.native
        def f(x: Tensor["B", 256, "f32"], d: Tensor[48, 128, "u8"], s: Tensor[48, 16, "u8"]):
            return ops.quant_linear(x, d, s, None, None, None, spec="nvfp4")
    assert "zero must be torch.float32" in str(e.value)


# ----------------------------------------------------------------------------- CUDA


@cuda
@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_compiled_fp4_model_on_cuda(tmp_path, kind):
    """MXFP4 runs the FP4 kernel (sm_89 and newer), checked on its first call; NVFP4 runs it on sm_100
    and newer and the float64 reference rounded once below that. Either way the compiled bfloat16
    model passes its float64 program checks (each W4A4 layer against the float64 product of the
    activations quantized from the device's own input, Runtime.quant_boundary; a failure raises).

    The logits are not close to the float64 W4A4 model's: a bfloat16 activation one rounding off
    moves its 4 bit code at a midpoint, and on this random 2 layer model that gives 0.37 (MXFP4,
    kernel) and 0.29 (NVFP4, reference rounded once) relative (L40S 12-16). The bar below only says
    the weights are the right ones: a wrong layout or a transposed weight is uncorrelated, about 1.4."""
    from truestar.compiler import CompiledExecutor
    from truestar.quant import kernels as Q
    qdir, _ = fp4_folder(str(tmp_path), kind)
    QN._Checked.seen.clear()
    lm = models.from_pretrained(qdir, dtype="bf16", executor=CompiledExecutor("cuda", "bfloat16"))
    ids = _ids()
    got = lm(ids).double().cpu()
    cc = torch.cuda.get_device_capability()
    kernel = cc >= (8, 9) if kind == "mxfp4" else cc >= tuple(Q.NVFP4_MIN_CC)
    assert (len(QN._Checked.seen) >= 1) == kernel
    want = models.from_pretrained(qdir, dtype="f64")(ids)
    rel = float((got - want).norm() / want.norm())
    assert torch.isfinite(got).all() and rel < 0.6, rel


@cuda
@pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9),
                    reason="the MXFP4 kernel needs sm_89 or newer")
def test_an_fp4_kernel_bug_inside_the_loaded_model_is_ts460(tmp_path, monkeypatch):
    from truestar.compiler import CompiledExecutor
    from truestar.quant import kernels as Q
    from truestar.quant import verify as VF
    qdir, _ = fp4_folder(str(tmp_path), "mxfp4")
    real = Q.quantized_matmul
    monkeypatch.setattr(Q, "quantized_matmul",
                        lambda x, qw, inject=None, return_act=False: real(x, qw, "block_scale_shift", return_act))
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    QN._Checked.seen.clear()
    lm = models.from_pretrained(qdir, dtype="bf16", executor=CompiledExecutor("cuda", "bfloat16"))
    with pytest.raises(VF.QuantKernelMismatchError) as e:
        lm(_ids())
    assert e.value.check.code == "TS460"
