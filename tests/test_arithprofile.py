"""Reference arithmetic profiles (docs/ARITH_PROFILE.md): the schema and its round trip through a
safetensors file, the emulated linear bit for bit against the tensor core model, the refusals, and a
demo where the declared truncating accumulation decides a layer's output."""

import json
import os

import numpy as np
import pytest
import torch
from torch import nn

from truestar import arithprofile as ap
from truestar.devsim import simulate
from truestar.devsim.tensorcore import FORMATS, round_to, unit_for, unit_matmul
from truestar.interop.safetensors import load_weights, read_header, save_file, save_weights

F32 = FORMATS["fp32"]
VALIDATED = [("sm120", "fp16"), ("sm120", "bf16"), ("sm120", "tf32"), ("sm120", "e4m3"), ("sm120", "e5m2"),
             ("ada", "fp16"), ("ada", "bf16"), ("ada", "tf32")]


def net(seed=0, bias=True):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(40, 24, bias=bias), nn.ReLU(), nn.Linear(24, 3)).eval()


def profile(unit="sm120:fp16", layer="0"):
    gen, fmt = unit.split(":")
    return ap.ArithProfile(layers={layer: ap.AccumModel.of(gen, fmt)})


def code_of(excinfo):
    return excinfo.value.code


def _quantize(x, fmt):
    """The declared input rounding, written out independently: nearest even into the format, fp8 after
    a power of two scale that fits the largest magnitude."""
    scale = 1.0
    if fmt in ("e4m3", "e5m2"):
        amax = float(np.abs(x).max())
        scale = float(2.0 ** np.ceil(np.log2(amax / FORMATS[fmt].maxval)))
    return round_to(x / scale, FORMATS[fmt], "rne"), scale


def model_linear(x, w, b, gen, fmt):
    """x @ w.T + b by the unit model itself (unit_matmul), the bias added in fp32 nearest even."""
    qx, sx = _quantize(x, fmt)
    qw, sw = _quantize(w.T, fmt)
    acc = unit_matmul(qx, qw, None, unit_for(gen, fmt), fmt)
    if sx * sw != 1.0:
        acc = round_to(acc * (sx * sw), F32, "rne")
    return acc if b is None else round_to(acc + b, F32, "rne")


# ----------------------------------------------------------------------------- schema and round trip


def test_profile_round_trips_through_a_safetensors_file(tmp_path):
    src = net()
    p = ap.ArithProfile(layers={"0": ap.AccumModel.of("sm120", "e4m3")},
                        classes={"Linear": ap.AccumModel.of("ada", "bf16")})
    path = str(tmp_path / "w.safetensors")
    save_weights(path, src.state_dict(), arith_profile=p)
    meta = read_header(path)[1]
    doc = json.loads(meta["truestar.arith_profile"])
    assert doc["schema"] == "truestar.arith_profile" and doc["version"] == 1
    assert {"layer": "0", "model": ap.AccumModel.of("sm120", "e4m3").to_dict()} in doc["targets"]
    assert ap.ArithProfile.from_metadata(meta) == p

    dst = net(seed=1)
    out = load_weights(path, dst)
    assert isinstance(dst[0], ap.EmulatedLinear) and isinstance(dst[2], ap.EmulatedLinear)
    assert out.arith_profile.layers == {"0": "sm120:e4m3", "2": "ada:bf16"}
    assert out.arith_profile.codes == ["TS1107"]
    assert set(dst.state_dict()) == set(src.state_dict())  # the same names, the same parameters
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v)


def test_a_checkpoint_without_a_profile_loads_exactly_as_before(tmp_path):
    src = net()
    path = str(tmp_path / "w.safetensors")
    save_weights(path, src.state_dict())
    dst = net(seed=1)
    out = load_weights(path, dst)
    assert out.arith_profile is None and type(dst[0]) is nn.Linear and type(dst[2]) is nn.Linear
    x = torch.randn(5, 40)
    with torch.no_grad():
        assert torch.equal(dst(x).view(torch.int32), src(x).view(torch.int32))


def test_a_sharded_checkpoint_keeps_the_profile_of_its_shards(tmp_path):
    from truestar.interop.safetensors import save_sharded

    src = net()
    folder = str(tmp_path / "ck")
    save_sharded(src.state_dict(), folder, max_shard_bytes=1024, metadata=profile().to_metadata())
    dst = net(seed=1)
    out = load_weights(folder, dst)
    assert out.arith_profile.layers == {"0": "sm120:fp16"} and isinstance(dst[0], ap.EmulatedLinear)


# ----------------------------------------------------------------------------- bit exact emulation


@pytest.mark.parametrize("gen,fmt", VALIDATED)
@pytest.mark.parametrize("bias", [True, False])
def test_emulated_linear_is_the_unit_model_bit_for_bit(gen, fmt, bias):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(9, 70, generator=g) * torch.exp2(torch.randint(-4, 4, (9, 70), generator=g)).float()
    lin = nn.Linear(70, 11, bias=bias)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(11, 70, generator=g))
    model = ap.AccumModel.of(gen, fmt)
    got = ap.emulate_linear(x, lin.weight, lin.bias, model)
    b = None if lin.bias is None else lin.bias.detach().double().numpy()
    want = model_linear(x.double().numpy(), lin.weight.detach().double().numpy(), b, gen, fmt)
    assert got.dtype == torch.float32
    assert np.array_equal(got.numpy().view(np.int32), want.astype(np.float32).view(np.int32))


@pytest.mark.parametrize("label,gen,fmt", [("sm120-fp16", "sm120", "fp16"), ("sm120-bf16", "sm120", "bf16"),
                                           ("sm120-fp8", "sm120", "e4m3"), ("ada-tf32", "ada", "tf32")])
def test_emulated_layer_equals_the_matching_sim_profile(label, gen, fmt):
    torch.manual_seed(3)
    plain = net()
    x = torch.randn(6, 40)
    with simulate(f"sim:{label}"), torch.no_grad():
        first = plain[0](x)
    emulated = net()
    ap.apply(emulated, profile(f"{gen}:{fmt}"))
    with torch.no_grad():
        got = emulated[0](x)
    assert torch.equal(got.view(torch.int32), first.view(torch.int32))


def test_hand_computed_truncation_sm120_fp16():
    """1 + 3 * 2^-25 is on sm_120's 25 bit grid, so the group keeps it, and the sum is truncated to fp32:
    1. Correct rounding (and the plain CPU layer) round it up to 1 + 2^-23."""
    x = torch.zeros(1, 16)
    w = torch.zeros(1, 16)
    x[0, 0], w[0, 0] = 1.0, 1.0
    x[0, 1], w[0, 1] = 1.5 * 2.0 ** -12, 2.0 ** -12
    m = ap.AccumModel.of("sm120", "fp16")
    assert float(ap.emulate_linear(x, w, None, m)) == 1.0
    assert float(x @ w.T) == 1.0 + 2.0 ** -23
    # in a different group the small product is cut on its own: groups chain from zero in K order
    x2 = torch.zeros(1, 32)
    w2 = torch.zeros(1, 32)
    x2[0, 0] = w2[0, 0] = 1.0
    x2[0, 1], w2[0, 1] = 2.0 ** -12, 2.0 ** -12
    x2[0, 16], w2[0, 16] = 2.0 ** -12, 2.0 ** -12
    assert float(ap.emulate_linear(x2, w2, None, m)) == 1.0           # each partial truncates back to 1
    x2[0, 2], w2[0, 2] = 2.0 ** -12, 2.0 ** -12
    x2[0, 16] = w2[0, 16] = 0.0
    assert float(ap.emulate_linear(x2, w2, None, m)) == 1.0 + 2.0 ** -23   # both in the first group


def test_hopper_fp8_by_opt_in_drops_what_13_bits_cannot_hold():
    """H100 wgmma fp8 keeps 13 fraction bits (published, not validated): 1 + 2 * 2^-14 stays 1."""
    x = torch.zeros(1, 32)
    w = torch.zeros(1, 32)
    x[0, :3] = torch.tensor([1.0, 2.0 ** -7, 2.0 ** -7])
    w[0, :3] = torch.tensor([1.0, 2.0 ** -7, 2.0 ** -7])
    lin = nn.Sequential(nn.Linear(32, 1, bias=False))
    with torch.no_grad():
        lin[0].weight.copy_(w)
    with pytest.raises(ap.ArithProfileError) as e:
        ap.apply(lin, profile("h100:e4m3"))
    assert code_of(e) == "TS1105" and type(lin[0]) is nn.Linear
    rep = ap.apply(lin, profile("h100:e4m3"), allow_published_model=True)
    assert rep.codes == ["TS1107", "TS1094"] and rep.status == {"0": "published"}
    with torch.no_grad():
        assert float(lin(x)) == 1.0
        assert float(x @ w.T) == 1.0 + 2.0 ** -13


# ----------------------------------------------------------------------------- the demo


def test_demo_truncating_accumulation_decides_the_layer_output(tmp_path):
    """A toy detector fires when its projection exceeds 1. Its weights were trained on a unit that
    truncates (sm_120 fp16, 25 bit grid): the declared path reproduces the unit's bits, so the detector
    stays silent; the plain CPU layer rounds 1 + 3 * 2^-25 up and fires."""
    torch.manual_seed(0)
    k = 64
    x = torch.zeros(8, k)
    x[:, 0] = 1.0
    x[:, 1] = 1.5 * 2.0 ** -12
    w = torch.zeros(4, k)
    w[:, 0] = torch.tensor([1.0, 0.5, 2.0, 0.0])
    w[0, 1] = 2.0 ** -12                     # row 0: 1 + 3 * 2^-25, the term the 25 bit grid keeps
    det = nn.Sequential(nn.Linear(k, 4, bias=False)).eval()
    with torch.no_grad():
        det[0].weight.copy_(w)
    path = str(tmp_path / "detector.safetensors")
    save_weights(path, det.state_dict(), arith_profile=profile("sm120:fp16"))

    plain = nn.Sequential(nn.Linear(k, 4, bias=False)).eval()
    plain.load_state_dict(det.state_dict())          # what a loader that ignores the profile runs
    declared = nn.Sequential(nn.Linear(k, 4, bias=False)).eval()
    load_weights(path, declared)
    with torch.no_grad():
        y_plain, y_decl = plain(x), declared(x)
    want = model_linear(x.double().numpy(), w.double().numpy(), None, "sm120", "fp16")
    assert np.array_equal(y_decl.numpy().view(np.int32), want.astype(np.float32).view(np.int32))
    assert (y_plain[:, 0] > 1).all() and not (y_decl[:, 0] > 1).any()     # the decision flips
    assert torch.equal(y_plain[:, 1:], y_decl[:, 1:])                     # the other rows agree


# ----------------------------------------------------------------------------- refusals


@pytest.mark.parametrize("unit", ["xyz:fp16", "sm120:fp64", "sm120"])
def test_an_unknown_model_is_ts1104(unit):
    m = ap.AccumModel(unit, "fp16", 16, 25, "truncate", "truncate", -133)
    with pytest.raises(ap.ArithProfileError) as e:
        ap.apply(net(), ap.ArithProfile(layers={"0": m}))
    assert code_of(e) == "TS1104"


def test_parameters_that_differ_from_the_encoded_unit_are_ts1104():
    good = ap.AccumModel.of("sm120", "fp16").to_dict()
    for k, v in (("frac_bits", 24), ("group", 8), ("final", "nearest_even"), ("align_cut", "floor"),
                 ("exponent_floor", None), ("input_scale", "pow2_per_tensor"), ("schedule", "split_k")):
        bad = ap.AccumModel(**dict(good, **{k: v}))
        m = net()
        with pytest.raises(ap.ArithProfileError) as e:
            ap.apply(m, ap.ArithProfile(layers={"0": bad}))
        assert code_of(e) == "TS1104" and k in str(e.value) and type(m[0]) is nn.Linear


@pytest.mark.parametrize("unit,opt_in", [("h100:e4m3", False), ("b200:fp16", False), ("ada:e4m3", True),
                                         ("ada:e5m2", True), ("h100-mma:e4m3", True)])
def test_an_unvalidated_model_is_ts1105(unit, opt_in):
    m = net()
    with pytest.raises(ap.ArithProfileError) as e:
        ap.apply(m, profile(unit), allow_published_model=opt_in)
    assert code_of(e) == "TS1105" and type(m[0]) is nn.Linear


def test_the_status_follows_the_tensor_core_doc():
    got = {(g, f): ap.unit_status(g, f)[0] for g, f in VALIDATED}
    assert set(got.values()) == {"validated"}
    assert ap.unit_status("ada", "e4m3")[0] == "contradicted"
    assert ap.unit_status("h100-mma", "e5m2")[0] == "hypothesis"
    for g, f in (("v100", "fp16"), ("a100", "bf16"), ("h100", "e4m3"), ("h100", "bf16"), ("b200", "e4m3")):
        assert ap.unit_status(g, f)[0] == "published", (g, f)


def test_malformed_profiles_are_ts1104_and_load_nothing(tmp_path):
    good = json.loads(profile().to_json())
    cases = ["not json", json.dumps(dict(good, version=2)), json.dumps(dict(good, schema="other")),
             json.dumps(dict(good, extra=1)),
             json.dumps(dict(good, targets=[{"layer": "0", "model": dict(good["targets"][0]["model"], rounding="x")}])),
             json.dumps(dict(good, targets=[{"layer": "9", "model": good["targets"][0]["model"]}])),
             json.dumps(dict(good, targets=[{"class": "Conv2d", "model": good["targets"][0]["model"]}])),
             json.dumps(dict(good, targets=good["targets"] * 2))]
    src = net()
    for i, text in enumerate(cases):
        path = str(tmp_path / f"w{i}.safetensors")
        save_file(src.state_dict(), path, {"truestar.arith_profile": text})
        dst = net(seed=1)
        before = {k: v.clone() for k, v in dst.state_dict().items()}
        with pytest.raises(ap.ArithProfileError) as e:
            load_weights(path, dst)
        assert code_of(e) == "TS1104", (i, str(e.value))
        assert all(torch.equal(before[k], v) for k, v in dst.state_dict().items())   # nothing was loaded
        assert type(dst[0]) is nn.Linear


def test_a_layer_that_is_not_a_plain_linear_is_ts1104():
    class Odd(nn.Linear):
        def forward(self, x):
            return super().forward(x) * 2

    m = nn.Sequential(Odd(4, 4), nn.ReLU())
    for target in ("0", "1"):
        with pytest.raises(ap.ArithProfileError) as e:
            ap.apply(m, profile(layer=target))
        assert code_of(e) == "TS1104"
    with pytest.raises(ap.ArithProfileError) as e:
        ap.apply(nn.Linear(4, 4), ap.ArithProfile(classes={"Linear": ap.AccumModel.of("sm120", "fp16")}))
    assert code_of(e) == "TS1104"   # the root itself


def test_shards_that_disagree_are_ts1104(tmp_path):
    from truestar.interop.safetensors_np import INDEX_NAME

    src = net().state_dict()
    folder = tmp_path / "ck"
    folder.mkdir()
    names = sorted(src)
    weight_map = {}
    for i, part in enumerate((names[:2], names[2:])):
        f = f"model-{i}.safetensors"
        save_file({n: src[n] for n in part}, str(folder / f), profile(["sm120:fp16", "ada:fp16"][i]).to_metadata())
        weight_map.update({n: f for n in part})
    (folder / INDEX_NAME).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    with pytest.raises(ap.ArithProfileError) as e:
        load_weights(str(folder), net(seed=1))
    assert code_of(e) == "TS1104"


def test_a_backend_that_cannot_honour_it_is_ts1106(tmp_path):
    path = str(tmp_path / "w.safetensors")
    save_weights(path, net().state_dict(), arith_profile=profile())
    for dev in ("cuda", "meta", "mps"):
        dst = net(seed=1)
        with pytest.raises(ap.ArithProfileError) as e:
            load_weights(path, dst, device=dev)
        assert code_of(e) == "TS1106" and type(dst[0]) is nn.Linear
    m = net()
    ap.apply(m, profile())
    with pytest.raises(ap.ArithProfileError) as e:
        m.to("meta")(torch.empty(2, 40, device="meta"))
    assert code_of(e) == "TS1106"


def test_traced_compiled_and_backward_forwards_are_ts1106():
    m = net()
    ap.apply(m, profile())
    x = torch.randn(3, 40)
    from torch.fx.experimental.proxy_tensor import make_fx

    for name, run in (("compile", lambda: torch.compile(m, backend="eager")(x)),
                      ("export", lambda: torch.export.export(m, (x,))),
                      ("make_fx", lambda: make_fx(m)(x)),
                      ("jit", lambda: torch.jit.trace(m, x))):
        with pytest.raises(Exception) as e:
            run()
        assert "TS1106" in str(e.value), name
    y = m(x)                      # eager forward with parameters that require grad
    with pytest.raises(ap.ArithProfileError) as e:
        y.sum().backward()
    assert code_of(e) == "TS1106"


def test_load_paths_without_torch_layers_refuse_a_profile(tmp_path):
    from truestar import nn as tnn
    from truestar import models

    p = str(tmp_path / "p.safetensors")
    save_file({"0.w": torch.zeros(2, 2)}, p, profile().to_metadata())
    with pytest.raises(ap.ArithProfileError) as e:
        tnn.load_params(p)
    assert code_of(e) == "TS1106"

    folder = tmp_path / "hf"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({
        "model_type": "llama", "vocab_size": 8, "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1,
        "num_attention_heads": 1, "num_key_value_heads": 1, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "hidden_act": "silu", "tie_word_embeddings": True, "max_position_embeddings": 16}))
    save_file({"model.embed_tokens.weight": torch.zeros(8, 4)}, str(folder / "model.safetensors"),
              profile().to_metadata())
    with pytest.raises(ap.ArithProfileError) as e:
        models.from_pretrained(str(folder))
    assert code_of(e) == "TS1106"


def test_the_codes_are_in_the_table():
    from truestar import codes

    for c in ("TS1104", "TS1105", "TS1106", "TS1107"):
        assert codes.slug(c).startswith("arith_profile_") and codes.fix(c)
    with pytest.raises(ap.ArithProfileError) as e:
        ap.apply(net(), profile("ada:e4m3"))
    assert "fix (TS1105)" in str(e.value)


# ----------------------------------------------------------------------------- GPU (skip here)


def _cap():
    return torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_an_emulated_layer_moved_to_cuda_refuses():
    m = net()
    ap.apply(m, profile())
    m.cuda()
    with pytest.raises(ap.ArithProfileError) as e, torch.no_grad():
        m(torch.randn(2, 40, device="cuda"))
    assert code_of(e) == "TS1106"


@pytest.mark.skipif(_cap() != (12, 0), reason="needs an sm_120 GPU (RTX 50 series)")
@pytest.mark.parametrize("dtype,fmt", [(torch.float16, "fp16"), (torch.bfloat16, "bf16")])
def test_gpu_sm120_cublas_computes_the_declared_layer(dtype, fmt):
    """The validated unit the CPU emulates is what cuBLAS computes on sm_120 at an aligned shape."""
    g = torch.Generator().manual_seed(11)
    x = torch.randn(256, 64, generator=g).to(dtype)
    w = torch.randn(256, 64, generator=g).to(dtype)
    got = torch.mm(x.cuda(), w.cuda().t(), out_dtype=torch.float32).cpu()
    want = ap.emulate_linear(x.float(), w.float(), None, ap.AccumModel.of("sm120", fmt))
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@pytest.mark.skipif(_cap() != (9, 0), reason="needs an H100 or H200 (sm_90)")
def test_gpu_h100_fp8_fast_accumulation_against_the_published_model():
    """Evidence for validating h100:e4m3: _scaled_mm with fast accumulation on an H100 against the
    published 13 bit model the CPU emulates by opt in."""
    g = torch.Generator().manual_seed(5)
    a = torch.randn(128, 64, generator=g).to(torch.float8_e4m3fn)
    b = torch.randn(128, 64, generator=g).to(torch.float8_e4m3fn)
    one = torch.tensor(1.0, device="cuda")
    got = torch._scaled_mm(a.cuda(), b.cuda().t(), one, one, out_dtype=torch.float32, use_fast_accum=True).cpu()
    want = unit_matmul(a.double().numpy(), b.double().numpy().T, None, unit_for("h100", "e4m3"), "e4m3")
    same = got.numpy().view(np.int32) == want.astype(np.float32).view(np.int32)
    assert same.all(), f"{int(same.sum())} of {same.size} equal"
