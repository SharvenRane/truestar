"""GPTQ tensors as AutoGPTQ itself wrote them (tests/data/quant_fixtures/gptq_autogptq.safetensors, from
TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ, scripts/quant_fixtures_gptq_real.py): the all zero bias AutoGPTQ
exports for every quantized linear, and bfloat16 group scales that float16 cannot hold (the 8 bit branch).

* Zero biases: a model without linear biases loads the folder with them left out (listed in
  ``LoadInfo.ignored``); the logits are bitwise the logits of the folder without them, on the float64
  reference interpreter and compiled on CUDA. A bias with any nonzero or NaN entry is still refused (TS1393).
* bfloat16 scales: imported exactly (``affineB:gG``, float32 scales hold every bfloat16 value), so the
  float64 reference reads the checkpoint's bfloat16 values; the kernel passes verdict (a) against it.
"""

from __future__ import annotations

import os

import pytest
import torch

from truestar import models
from truestar.models.loader import ModelLoadError
from truestar.quant import ckpt
from truestar.quant import formats as F

from test_quant_native import LINEARS, _ids, gptq_folder

F64 = torch.float64
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")
FIXTURE = os.path.join(os.path.dirname(__file__), "data", "quant_fixtures", "gptq_autogptq.safetensors")


def _fixture():
    from truestar.interop.safetensors import load_file
    return dict(load_file(FIXTURE, mmap=False))


def _words(packed: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Independent unpack for the reference (not the importer's code): field j of each int32 word at bits
    bits * j, words expanded along `dim` (2, 4 and 8 bit codes never straddle a word)."""
    w = packed.to(torch.int64) & 0xFFFFFFFF
    per = 32 // bits
    fields = [(w >> (bits * j)) & ((1 << bits) - 1) for j in range(per)]
    st = torch.stack(fields, dim=dim + 1)                       # field axis right after `dim`
    shape = list(w.shape)
    shape[dim] *= per
    return st.reshape(shape)


def _reference(t, tag, bits, scales=None):
    """float64 [N, K]: (q - (stored zero + 1)) * scale[g_idx[k]], GPTQ v1, from the stored bytes; the
    scale is the stored value itself (bfloat16 or float16) widened to float64."""
    q = _words(t[f"{tag}.qweight"], bits, 0)                    # [K, N]
    z = (_words(t[f"{tag}.qzeros"], bits, 1) + 1) & ((1 << bits) - 1)   # [K/G, N]
    s = (t[f"{tag}.scales"] if scales is None else scales).to(F64)
    gi = t[f"{tag}.g_idx"].long()
    return ((q.to(F64) - z[gi].to(F64)) * s[gi]).T.contiguous()


def test_autogptq_fixture_is_what_the_findings_describe():
    t = _fixture()
    for tag, dt in (("g4", torch.float16), ("g8", torch.bfloat16)):
        assert t[f"{tag}.bias"].dtype == dt and not bool(t[f"{tag}.bias"].ne(0).any())
        assert t[f"{tag}.scales"].dtype == dt
    s = t["g8.scales"]
    assert int((s.to(torch.float16).to(torch.bfloat16) != s).sum()) == 4       # not exact in float16


def test_8_bit_bfloat16_scales_import_exactly():
    """Fail before: TS464 'group scales in torch.bfloat16 are not all exact in float16'."""
    t = _fixture()
    qw, issues = ckpt.from_gptq(t["g8.qweight"], t["g8.qzeros"], t["g8.scales"], t["g8.g_idx"], bits=8,
                                group_size=128)
    assert qw.fmt.spec == "affine8:g128" and qw.perm is not None and qw.meta["scale_dtype"] == "bfloat16"
    assert torch.equal(qw.dequantize(), _reference(t, "g8", 8))
    # every scale the float64 reference reads is the checkpoint's bfloat16 value, not a float16 rounding of it
    gi = t["g8.g_idx"].long()
    assert torch.equal(qw.scales_f64(), t["g8.scales"].to(F64)[gi].T)
    imp = ckpt.import_linears({f"m.{k[3:]}": v for k, v in t.items() if k.startswith("g8.")},
                              {"quant_method": "gptq", "bits": 8, "group_size": 128, "desc_act": True})
    assert torch.equal(imp.weights["m"].dequantize(), qw.dequantize())


def test_4_bit_scales_stay_on_the_int4_kernel_and_inexact_ones_go_affine():
    t = _fixture()
    qw, _ = ckpt.from_gptq(t["g4.qweight"], t["g4.qzeros"], t["g4.scales"], t["g4.g_idx"], bits=4, group_size=128)
    assert qw.fmt.spec == "int4:g128:zp" and torch.equal(qw.dequantize(), _reference(t, "g4", 4))
    # the same codes with bfloat16 scales below float16's normal range (a power of two times the stored
    # values, so the exact weight is known): no float16 holds them, the import keeps them exactly
    s = (t["g4.scales"].to(torch.bfloat16) * 2.0 ** -12)
    assert bool((s.to(torch.float16).to(torch.bfloat16) != s).any())
    qb, _ = ckpt.from_gptq(t["g4.qweight"], t["g4.qzeros"], s, t["g4.g_idx"], bits=4, group_size=128)
    assert qb.fmt.spec == "affine4:g128" and torch.equal(qb.dequantize(), _reference(t, "g4", 4, s))


def _zero_bias_folders(root, dtype, value=0.0):
    """The test model's GPTQ folder with the bias AutoGPTQ writes on every quantized linear (zeros of the
    checkpoint dtype, as in the fixture), and the same folder without them."""
    def add(fw):
        for name in [k for k in fw if k.endswith(".qweight")]:
            mod = name[: -len(".qweight")]
            n = fw[name].shape[1]
            b = torch.zeros(n, dtype=dtype)
            if value != 0.0 and mod.endswith("layers.1.mlp.up_proj"):
                b[3] = value
            fw[mod + ".bias"] = b
    with_b, _, _ = gptq_folder(os.path.join(root, "b"), act_order=True, edit=add)
    plain, _, _ = gptq_folder(os.path.join(root, "p"), act_order=True)
    return with_b, plain


@pytest.mark.parametrize("tag", ["g4", "g8"])
def test_autogptq_zero_biases_are_left_out_and_change_no_bit(tmp_path, tag):
    """Fail before: TS1393 '... self_attn.q_proj.bias: F16[128] is not used by the native llama model'."""
    dtype = _fixture()[f"{tag}.bias"].dtype
    with_b, plain = _zero_bias_folders(str(tmp_path), dtype)
    lm = models.from_pretrained(with_b, dtype="f32")
    biases = sorted(n for n in lm.info.ignored if n.endswith(".bias"))
    assert len(biases) == 2 * len(LINEARS), biases
    ref = models.from_pretrained(plain, dtype="f32")
    ids = _ids()
    assert torch.equal(lm(ids), ref(ids))


@pytest.mark.parametrize("value", [1e-3, float("nan")])
def test_a_bias_that_is_not_all_zero_is_still_refused(tmp_path, value):
    with_b, _ = _zero_bias_folders(str(tmp_path), torch.float16, value)
    with pytest.raises(ModelLoadError) as e:
        models.from_pretrained(with_b, dtype="f32")
    assert e.value.code == "TS1393" and "layers.1.mlp.up_proj.bias" in str(e.value)
    assert "layers.0.self_attn.q_proj.bias" not in str(e.value)        # the zero ones are not the problem


# ----------------------------------------------------------------------------- CUDA


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bfloat16_scale_kernel_passes_verdict_a_against_the_exact_weight(dtype):
    from truestar.quant import affine as A
    from truestar.quant import verify as V
    t = _fixture()
    qw, _ = ckpt.from_gptq(t["g8.qweight"], t["g8.qzeros"], t["g8.scales"], t["g8.g_idx"], bits=8, group_size=128)
    s = (t["g4.scales"].to(torch.bfloat16) * 2.0 ** -12)
    qb, _ = ckpt.from_gptq(t["g4.qweight"], t["g4.qzeros"], s, t["g4.g_idx"], bits=4, group_size=128)
    for w in (qw, qb):
        qd = w.to("cuda")
        for M in (1, 17, 130):
            x = (torch.randn(M, w.shape[1], generator=torch.Generator().manual_seed(M)) * 0.5).to("cuda", dtype)
            y = A.matmul(x, qd)
            chk = V.check_matmul(x, qd, y)
            assert chk.ok, (w.fmt.spec, M, chk.message())
            assert torch.equal(y, A.matmul(x, qd))


@cuda
def test_compiled_zero_bias_folder_is_bitwise_the_folder_without_them(tmp_path):
    from truestar.compiler import CompiledExecutor
    with_b, plain = _zero_bias_folders(str(tmp_path), torch.float16)
    # its own ids shape, so its compiled programs are not the ones test_quant_native's compiled test
    # counts first call checks on (a program compiled once is checked once per process)
    ids = _ids(b=1, t=5)
    a = models.from_pretrained(with_b, dtype="f16", executor=CompiledExecutor("cuda", "float16"))(ids)
    b = models.from_pretrained(plain, dtype="f16", executor=CompiledExecutor("cuda", "float16"))(ids)
    assert torch.equal(a, b)
