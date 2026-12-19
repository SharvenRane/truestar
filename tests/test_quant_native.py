"""Quantized folders (GPTQ, AWQ, FP8) loaded by ``truestar.models.from_pretrained`` as real
quantized layers (``QuantizedLinear``, the IR op ``quant_linear``; docs/QUANT.md). CPU tests first
(the float64 reference interpreter), CUDA tests after (the compiled program on the kernels)."""

from __future__ import annotations

import json
import os

import pytest
import torch

import truestar
from truestar import Tensor, models, ops
from truestar.interop.safetensors import save_file
from truestar.quant import ckpt
from truestar.quant import formats as F
from truestar.quant import native as QN
from gpucaps import fp8

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")
V, D, I, H, KV, L = 64, 128, 256, 2, 1, 2
HD = D // H
LINEARS = {"self_attn.q_proj": (H * HD, D), "self_attn.k_proj": (KV * HD, D),
           "self_attn.v_proj": (KV * HD, D), "self_attn.o_proj": (D, H * HD),
           "mlp.gate_proj": (I, D), "mlp.up_proj": (I, D), "mlp.down_proj": (D, I)}


def _to32(t):
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


def gptq_tensors(qw: F.QuantWeight, v1: bool = True):
    """GPTQ qweight, qzeros, scales of an int4:gG:zp weight (written from the documented layout)."""
    u = qw.codes().T                                   # [K, N], model order
    N, K = qw.shape
    G = qw.fmt.group
    z = qw.zero.long().T                               # [K/G, N]
    words = torch.zeros((K // 8, N), dtype=torch.int64)
    for j in range(8):
        words |= u[j::8] << (4 * j)
    zs = ((z - 1) & 15) if v1 else z
    qz = torch.zeros((K // G, N // 8), dtype=torch.int64)
    for j in range(8):
        qz |= zs[:, j::8] << (4 * j)
    return _to32(words), _to32(qz), qw.scale.T.contiguous()


def _float_weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return (torch.randn(*shape, generator=g) * 0.08).half()

    w = {"model.embed_tokens.weight": rnd(V, D), "model.norm.weight": (1 + rnd(D)),
         "lm_head.weight": rnd(V, D)}
    for i in range(L):
        s = f"model.layers.{i}."
        w[s + "input_layernorm.weight"] = 1 + rnd(D)
        w[s + "post_attention_layernorm.weight"] = 1 + rnd(D)
        for n, shp in LINEARS.items():
            w[s + n + ".weight"] = rnd(*shp) + 0.01
    return w


def _config(qc=None):
    c = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I,
         "num_hidden_layers": L, "num_attention_heads": H, "num_key_value_heads": KV, "rms_norm_eps": 1e-6,
         "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False,
         "max_position_embeddings": 64, "torch_dtype": "float16"}
    if qc:
        c["quantization_config"] = qc
    return c


def _write(folder, weights, qc=None):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        json.dump(_config(qc), f)
    save_file(weights, os.path.join(folder, "model.safetensors"))
    return folder


def gptq_folder(folder, act_order=False, seed=0, edit=None):
    """A float model quantized to GPTQ int4 g128 (v1), and the float folder of its exact
    dequantization (float32), for comparison."""
    fw = _float_weights(seed)
    qws, deq = {}, {}
    for name in list(fw):
        mod = name[: -len(".weight")]
        if mod.split("layers.")[-1].split(".", 1)[-1] not in LINEARS:
            continue
        w = fw.pop(name)
        qw = F.quantize_weight(w, "int4:g128:zp")
        N, K = qw.shape
        gi = torch.arange(K) // 128
        if act_order:
            perm = torch.randperm(K, generator=torch.Generator().manual_seed(len(qws)))
            qw.perm = perm                             # kernel input k is model input perm[k]
            gi = torch.empty(K, dtype=torch.int64)
            gi[perm] = torch.arange(K) // 128
        qws[mod] = qw
        deq[name] = qw.dequantize().float()
        qweight, qzeros, scales = gptq_tensors(qw)
        fw[mod + ".qweight"], fw[mod + ".qzeros"], fw[mod + ".scales"] = qweight, qzeros, scales
        fw[mod + ".g_idx"] = gi.int()
    if edit:
        edit(fw)
    qc = {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": act_order, "sym": False}
    q = _write(os.path.join(folder, "q"), fw, qc)
    flt = {k: v.float() for k, v in fw.items() if not k.endswith(("qweight", "qzeros", "scales", "g_idx"))}
    flt.update(deq)
    return q, _write(os.path.join(folder, "f"), flt), qws


def _ids(b=2, t=6, seed=3):
    return torch.randint(0, V, (b, t), generator=torch.Generator().manual_seed(seed))


# ----------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("act_order", [False, True])
def test_gptq_folder_loads_as_quantized_layers_and_matches_its_dequantization(tmp_path, act_order):
    qdir, fdir, qws = gptq_folder(str(tmp_path), act_order)
    lm = models.from_pretrained(qdir, dtype="f32")
    assert lm.info.quant == "int4:g128:zp" + ("+perm" if act_order else "")
    leaf = lm.params["l0"]["self_attn"]["q_proj"]
    assert set(leaf) == {"qdata", "qscale", "qzero"} | ({"qperm"} if act_order else set())
    assert leaf["qdata"].dtype == torch.uint8 and leaf["qdata"].shape == (H * HD, D // 2)
    imported = QN.weight_of("int4:g128:zp", leaf["qdata"], leaf["qscale"], leaf["qzero"], leaf.get("qperm"))
    assert torch.equal(imported.dequantize(), qws["model.layers.0.self_attn.q_proj"].dequantize())
    ref = models.from_pretrained(fdir, dtype="f32")
    ids = _ids()
    a, b = lm(ids), ref(ids)
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), float((a - b).abs().max())


def test_a_planted_zero_point_error_changes_the_logits(tmp_path):
    """The loaded layers really compute with the checkpoint's codes: one zero point one step off
    in one group (a v1 / v2 confusion of one layer) moves the logits past the comparison bar."""
    def edit(fw):
        k = "model.layers.1.mlp.down_proj.qzeros"
        fw[k] = fw[k].clone()
        fw[k][0, 0] = fw[k][0, 0] ^ 1                  # one group's zero one step off
    qdir, fdir, _ = gptq_folder(str(tmp_path), edit=edit)
    a = models.from_pretrained(qdir, dtype="f32")(_ids())
    b = models.from_pretrained(fdir, dtype="f32")(_ids())
    assert not torch.allclose(a, b, rtol=1e-5, atol=1e-6)


def _fp8_folder(folder, input_scale=False):
    fw = _float_weights(1)
    deq = {}
    for name in list(fw):
        mod = name[: -len(".weight")]
        if mod.split("layers.")[-1].split(".", 1)[-1] not in LINEARS:
            continue
        qw = F.quantize_weight(fw[name], "fp8_e4m3:b128")
        fw[name] = qw.data
        fw[mod + ".weight_scale_inv"] = qw.scale
        if input_scale:
            fw[mod + ".input_scale"] = torch.tensor([0.05])
        deq[name] = qw.dequantize()
    qc = {"quant_method": "fp8", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}
    return _write(folder, fw, qc), deq


def test_fp8_block_folder_loads_quantized_and_reports_a_static_input_scale(tmp_path):
    qdir, deq = _fp8_folder(str(tmp_path / "a"), input_scale=True)
    lm = models.from_pretrained(qdir, dtype="f32")
    assert lm.info.quant == "fp8_e4m3:b128"
    leaf = lm.params["l1"]["mlp"]["down_proj"]
    assert leaf["qdata"].dtype == torch.uint8 and leaf["qscale"].shape == (1, 2)
    w = QN.weight_of("fp8_e4m3:b128", leaf["qdata"], leaf["qscale"])
    assert torch.equal(w.dequantize(), deq["model.layers.1.mlp.down_proj.weight"])
    codes = [f["code"] for f in lm.info.findings()]
    assert codes.count("TS466") == L * len(LINEARS)
    logits = lm(_ids())
    assert logits.shape == (2, 6, V) and torch.isfinite(logits).all()


def test_folders_the_quantized_model_cannot_run_are_ts464_with_every_problem(tmp_path):
    def quant_head(fw):
        qw = F.quantize_weight(fw.pop("lm_head.weight"), "int4:g128:zp")
        fw["lm_head.qweight"], fw["lm_head.qzeros"], fw["lm_head.scales"] = gptq_tensors(qw)

    qdir, _, _ = gptq_folder(str(tmp_path / "a"), edit=quant_head)
    with pytest.raises(models.ModelLoadError) as e:
        models.from_pretrained(qdir)
    assert e.value.code == "TS464" and any("lm_head" in p for p in e.value.problems)

    def float_one(fw):
        m = "model.layers.0.mlp.up_proj"
        for k in ("qweight", "qzeros", "scales", "g_idx"):
            fw.pop(f"{m}.{k}")
        fw[m + ".weight"] = torch.zeros(I, D, dtype=torch.float16)

    qdir, _, _ = gptq_folder(str(tmp_path / "b"), edit=float_one)
    with pytest.raises(models.ModelLoadError) as e:
        models.from_pretrained(qdir)
    assert e.value.code == "TS464" and any("up_proj: not quantized" in p for p in e.value.problems)


def test_ops_quant_linear_native_function_matches_eager_and_reference():
    g = torch.Generator().manual_seed(4)
    w = torch.randn(48, 256, generator=g) * 0.05
    qw = F.quantize_weight(w, "int4:g64:zp")
    lv = QN.leaves_of(qw)
    b = torch.randn(48, generator=g)
    x = torch.randn(3, 5, 256, generator=g, dtype=torch.float64)

    @truestar.native
    def f(x: Tensor["B", "T", 256, "f64"], d: Tensor[48, 128, "u8"], s: Tensor[48, 4, "f16"],
          z: Tensor[48, 4, "u8"], bias: Tensor[48, "f64"]):
        return ops.quant_linear(x, d, s, z, None, bias, spec="int4:g64:zp")

    want = x @ qw.dequantize().T + b.double()
    assert torch.allclose(f(x, lv["qdata"], lv["qscale"], lv["qzero"], b.double()).double(), want,
                          rtol=1e-12, atol=1e-12)
    eager = ops.quant_linear(x, lv["qdata"], lv["qscale"], lv["qzero"], None, b.double(), spec="int4:g64:zp")
    assert torch.allclose(eager.double(), want, rtol=1e-12, atol=1e-12)


def test_quant_linear_shape_rule_refuses_a_wrong_layout():
    from truestar.frontend.errors import FrontendShapeError
    with pytest.raises(FrontendShapeError) as e:      # raised when the function is translated
        @truestar.native
        def f(x: Tensor["B", 256, "f32"], d: Tensor[48, 128, "u8"], s: Tensor[48, 4, "f32"]):
            return ops.quant_linear(x, d, s, None, None, None, spec="int4:g64")
    assert "scale must be torch.float16" in str(e.value)


# ----------------------------------------------------------------------------- CUDA


@cuda
@pytest.mark.parametrize("act_order", [False, True])
def test_compiled_quantized_model_on_cuda_runs_the_kernels_checked(tmp_path, act_order):
    from truestar.compiler import CompiledExecutor
    qdir, fdir, _ = gptq_folder(str(tmp_path), act_order)
    QN._Checked.seen.clear()
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    ids = _ids()
    got = lm(ids).float().cpu()
    assert len(QN._Checked.seen) >= 1                  # the kernels ran and were checked
    want = models.from_pretrained(fdir, dtype="f32")(ids).float()
    rel = float((got - want).norm() / want.norm())
    assert rel < 2e-2, rel
    out = lm.generate(ids, 3)                          # CPU ids, CUDA logits: the result stays on the CPU
    assert out.shape == (2, 9) and out.device.type == "cpu" and torch.equal(out[:, :6], ids)


@cuda
@pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9),
                    reason="FP8 kernels need sm_89 or newer; older GPUs refuse them with TS1890 "
                           "(tests/test_t4_refusals.py)")
@pytest.mark.parametrize("dt,exdt", [("f16", "float16"), ("bf16", "bfloat16")])
def test_compiled_fp8_block_model_on_cuda_passes_end_to_end_at_the_existing_bar(tmp_path, dt, exdt):
    """Before 11-29 (01c7f291): every region matched (largest 0.00056) but end to end the float64
    reference quantized activations that differ from the device's by upstream rounding, FP8 codes
    moved at ties and the logits differed by 0.149 (float16) and 0.142 (bfloat16) against the bar.
    Now the end to end reference takes, at each W8A8 quant_linear, the float64 product of the
    activations quantized from the device's own inputs, and checks everything downstream in
    float64 at the unchanged bar."""
    from truestar.compiler import CompiledExecutor
    qdir, _ = _fp8_folder(str(tmp_path))
    ex = CompiledExecutor("cuda", exdt)
    lm = models.from_pretrained(qdir, dtype=dt, executor=ex)
    logits = lm(_ids())
    assert logits.shape == (2, 6, V) and torch.isfinite(logits).all()


@cuda
@fp8
def test_a_planted_fp8_error_at_real_bug_size_is_still_refused(tmp_path, monkeypatch):
    """Rule 19: a quant_linear output off by 2^-7 relative (an epilogue scale read through a 7 bit
    mantissa; 14x the largest region error measured on the correct model, 0.00056), with the
    kernel's own first call check switched off, is refused by the program checks."""
    from truestar.compiler import CompiledExecutor
    from truestar.compiler.runtime import ProgramMismatchError
    qdir, _ = _fp8_folder(str(tmp_path))
    # a bug arrives as new code in a new process, where no cache record stands for the call; in this
    # process the earlier test verified the same program, and its canary (made up operands, whose
    # outputs overflow for these leaves) cannot see a 2^-7 change, so the record is not consulted
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    real = QN.run
    monkeypatch.setattr(QN, "run", lambda x, qw, bias=None, verify=True:
                        real(x, qw, bias, verify=False) * (1 + 2.0 ** -7))
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    with pytest.raises(ProgramMismatchError):
        lm(_ids())


@cuda
def test_a_kernel_bug_inside_the_loaded_model_is_ts460(tmp_path, monkeypatch):
    from truestar.compiler import CompiledExecutor
    from truestar.quant import kernels as Q
    from truestar.quant import verify as V
    qdir, _, _ = gptq_folder(str(tmp_path))
    real = Q.quantized_matmul
    monkeypatch.setattr(Q, "quantized_matmul",
                        lambda x, qw, inject=None, return_act=False: real(x, qw, "zero_off_by_one", return_act))
    QN._Checked.seen.clear()
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    with pytest.raises(V.QuantKernelMismatchError) as e:
        lm(_ids())
    assert e.value.check.code == "TS460"


@cuda
def test_the_kernel_bound_check_runs_with_the_reference_on_the_gpu(tmp_path, monkeypatch):
    """Each compared quant_linear output is also held to its format's kernel bound (_quant_bound), which
    reads the layer's x and packed leaves after the region reference ran. With the reference on the GPU
    (drop=True frees values no later node reads) x was freed first: TS1655 (KeyError) on every q, k, v
    projection of a GPTQ Qwen2.5 0.5B decode on the L40S (12-16), and the bound was skipped."""
    import warnings

    from truestar.compiler import CompiledExecutor
    from truestar.compiler.runtime import VerifierFaultWarning
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    qdir, _, _ = gptq_folder(str(tmp_path))
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", VerifierFaultWarning)
        logits = lm(_ids())
    assert torch.isfinite(logits).all()
