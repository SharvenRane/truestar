"""Quantized checkpoint breadth (docs/QUANT.md): GPTQ 2, 3 and 8 bit and any group size, bitsandbytes
LLM.int8, HQQ (1 to 8 bits, axis 0 and 1) and Marlin repacked checkpoints, imported bit for bit
against packers written here from the documented layouts (independent of truestar.quant.ckpt), the
`affine` format that holds what the INT4 kernels cannot, loading as native quantized layers, and its
CUDA kernel under the verdict (a) check. CPU tests first (OVH), CUDA tests after."""

from __future__ import annotations

import os

import pytest
import torch

from truestar import models
from truestar.quant import ckpt
from truestar.quant import formats as F
from truestar.quant import native as QN
from test_quant_native import LINEARS, _float_weights, _ids, _write

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")
F64 = torch.float64


def _to32(t):
    t = t & 0xFFFFFFFF
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


# ----------------------------------------------------------------------------- test side writers, from the
# layouts as truestar.quant.ckpt documents them (independent code: a bit tensor folded into words)


def bit_stream_words(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """codes [R, C] of `bits` bits laid down column by column as one little endian bit stream along R
    (bit b of code r is stream bit r * bits + b) and cut into int32 words: [R * bits / 32, C]."""
    R, C = codes.shape
    planes = torch.stack([(codes.long() >> b) & 1 for b in range(bits)], dim=1)     # [R, bits, C]
    stream = planes.reshape(R * bits // 32, 32, C)
    weights = (torch.ones(32, dtype=torch.int64) << torch.arange(32))[None, :, None]
    return _to32((stream * weights).sum(dim=1))


def gptq_tensors(q_kn, z_gn, s_gn, bits, v1=True):
    """GPTQ qweight (codes along the input dim), qzeros (zeros along the output dim, v1 stores zero - 1
    in `bits` bits) and scales, as ckpt.py's docstring states the layout."""
    zs = ((z_gn.long() - 1) & ((1 << bits) - 1)) if v1 else z_gn.long()
    return bit_stream_words(q_kn, bits), bit_stream_words(zs.T.contiguous(), bits).T.contiguous(), s_gn


def logical(K, N, G, bits, seed=0):
    g = torch.Generator().manual_seed(seed)
    top = 1 << bits
    q = torch.randint(0, top, (K, N), generator=g)
    z = torch.randint(0, top, (K // G, N), generator=g)
    s = (torch.rand(K // G, N, generator=g) * 0.01 + 1e-3).half()
    return q, z, s


def expected(q, z, s, gi):
    return ((q.double() - z.double()[gi]) * s.double()[gi]).T          # [N, K]


def hqq_pack(u_rows: torch.Tensor, bits: int) -> torch.Tensor:
    """HQQ bit packing of a grouped view [R, C] along R: P slices of R / P rows (rows padded with
    zeros to a multiple of P), slice i in the field at shift top - bits * i, top = 8 - bits for the
    uint8 packings and 27 for 3 bit in int32."""
    P = {8: 1, 4: 2, 2: 4, 1: 8, 3: 10}[bits]
    R, C = u_rows.shape
    pad = -R % P
    u = torch.cat([u_rows.long(), torch.zeros((pad, C), dtype=torch.int64)]) if pad else u_rows.long()
    step = u.shape[0] // P
    top = 27 if bits == 3 else 8 - bits
    w = torch.zeros((step, C), dtype=torch.int64)
    for i in range(P):
        w |= u[i * step:(i + 1) * step] << (top - bits * i)
    return _to32(w) if bits == 3 else w.to(torch.uint8)


def hqq_state(u_nk, s, z, bits, G, axis):
    """HQQ saved fields for codes [N, K] (row major flattening grouped by G along axis 1, or in the
    [G, N K / G] view along axis 0)."""
    N, K = u_nk.shape
    flat = u_nk.reshape(-1)
    view = flat.view(-1, G) if axis == 1 else flat.view(G, -1)
    packing = {8: "8bit_u8", 4: "4bit_u8", 2: "2bit_u8", 1: "1bit_u8", 3: "3bit_32"}[bits]
    shp = (-1, 1) if axis == 1 else (1, -1)
    return {"W_q": hqq_pack(view, bits), "scale": s.reshape(shp), "zero": z.reshape(shp),
            "shape": torch.tensor([N, K]), "nbits": torch.tensor(bits, dtype=torch.int32),
            "group_size": torch.tensor(G, dtype=torch.int32), "axis": torch.tensor(axis, dtype=torch.int32),
            "packing": torch.tensor(list(packing.encode()), dtype=torch.uint8),
            "view_as_float": torch.tensor(0, dtype=torch.uint8),
            "quant_scale": torch.tensor(0, dtype=torch.uint8), "quant_zero": torch.tensor(0, dtype=torch.uint8)}


FIXTURES = os.path.join(os.path.dirname(__file__), "data", "quant_fixtures")


def fixture(name):
    """Tensors written by the producers themselves (scripts/quant_fixtures.py: bitsandbytes 0.50.2, hqq
    0.2.8.post1, Marlin's own Layer.pack), with what they computed from them."""
    from truestar.interop.safetensors import load_file
    return dict(load_file(os.path.join(FIXTURES, name), mmap=False))


def marlin_from_codes(q_kn: torch.Tensor, s_gn: torch.Tensor):
    """Marlin B and s for symmetric codes [K, N] and scales [K / G, N], placed through the importer's
    own slot maps (ckpt._marlin_slots, ckpt._marlin_scale_slots; their order is checked against
    Marlin's own packer by the fixture test), for building whole folders."""
    K, N = q_kn.shape
    tiles = (q_kn + 8).long().view(K // 16, 16, N // 16, 16).permute(0, 2, 1, 3).reshape(K // 16, -1, 1024)
    vals = tiles[:, :, ckpt._marlin_slots()].reshape(K // 16, 2 * N, 8)
    B = (vals << (4 * torch.arange(8))).sum(dim=2)
    ss = ckpt._marlin_scale_slots(s_gn.shape[0] > 1)
    return _to32(B), s_gn.reshape(-1, ss.numel())[:, ss].reshape(s_gn.shape).contiguous()


# ----------------------------------------------------------------------------- format (CPU)


def test_affine_spec_parses_and_refuses():
    f = F.parse("affine3:g64")
    assert f.kind == "affine" and f.bits == 3 and f.group == 64 and f.div == 1 and f.spec == "affine3:g64"
    b = F.parse("affine8:g0:d127")
    assert b.div == 127 and b.group == 0 and not b.activations
    for bad in ("affine9:g64", "affine0:g64", "affine4", "affine4:64", "affine4:g64:d0", "affine4:g64:x2"):
        with pytest.raises(F.FormatError):
            F.parse(bad)


@pytest.mark.parametrize("spec", ["affine2:g32", "affine8:g0", "affine5:g16"])
def test_affine_quantize_round_trips_its_promise(spec):
    w = torch.randn(24, 64, generator=torch.Generator().manual_seed(1)) * 0.1 + 0.02
    qw = F.quantize_weight(w, spec)
    f = qw.fmt
    G = f.group or 64
    want = ((qw.codes().double() - qw.zero.double().repeat_interleave(G, 1))
            * qw.scale.double().repeat_interleave(G, 1))
    assert torch.equal(qw.dequantize(), want)
    assert int(qw.codes().max()) <= (1 << f.bits) - 1
    assert float((qw.dequantize() - w.double()).abs().max()) <= float(qw.scale.max()) * 0.5001 + 1e-12


# ----------------------------------------------------------------------------- GPTQ (CPU)


@pytest.mark.parametrize("bits", [2, 3, 8])
@pytest.mark.parametrize("v1", [True, False])
def test_gptq_low_and_8_bit_import_is_exact(bits, v1):
    K, N, G = 256, 64, 64
    q, z, s = logical(K, N, G, bits, seed=bits)
    qw_, qz, sc = gptq_tensors(q, z, s, bits, v1=v1)
    w, issues = ckpt.from_gptq(qw_, qz, sc, bits=bits, group_size=G,
                               checkpoint_format="gptq" if v1 else "gptq_v2")
    assert torch.equal(w.dequantize(), expected(q, z, s, torch.arange(K) // G))
    assert w.fmt.spec == (f"int4:g{G}:zp" if bits <= 4 else f"affine8:g{G}")
    wraps = int((z == 0).sum()) if v1 else 0
    assert [i.code for i in issues] == (["TS465"] if wraps else [])


def test_gptq_3_bit_straddling_codes_are_read_across_words():
    """Codes 10 and 21 of each 32 straddle two words: a reader that keeps codes inside one word
    (ten per word) gets them wrong, so a planted change of only those codes must show."""
    K, N, G = 64, 32, 32
    q, z, s = logical(K, N, G, 3, seed=11)
    a = ckpt.from_gptq(*gptq_tensors(q, z, s, 3, v1=False), bits=3, group_size=G, checkpoint_format="gptq_v2")[0]
    q2 = q.clone()
    q2[10::32] = (q2[10::32] + 3) % 8
    q2[21::32] = (q2[21::32] + 5) % 8
    b = ckpt.from_gptq(*gptq_tensors(q2, z, s, 3, v1=False), bits=3, group_size=G, checkpoint_format="gptq_v2")[0]
    assert torch.equal(b.dequantize(), expected(q2, z, s, torch.arange(K) // G))
    diff = (a.dequantize() != b.dequantize()).nonzero()[:, 1]
    assert set((diff % 32).tolist()) == {10, 21}


@pytest.mark.parametrize("bits,G,spec", [(4, 256, "affine4:g256"), (8, -1, "affine8:g0"),
                                         (4, -1, "int4:g128:zp"), (3, -1, "int4:g128:zp"),
                                         (2, 16, "affine2:g16")])
def test_gptq_group_sizes_the_int4_kernel_does_not_run_are_imported_exactly(bits, G, spec):
    K, N = 512, 32
    GG = K if G == -1 else G
    q, z, s = logical(K, N, GG, bits, seed=7)
    w, _ = ckpt.from_gptq(*gptq_tensors(q, z, s, bits, v1=False), bits=bits, group_size=G,
                          checkpoint_format="gptq_v2")
    assert w.fmt.spec == spec
    assert torch.equal(w.dequantize(), expected(q, z, s, torch.arange(K) // GG))


@pytest.mark.parametrize("bits", [3, 8])
def test_gptq_act_order_at_3_and_8_bit_becomes_a_permutation(bits):
    K, N, G = 256, 32, 64
    q, z, s = logical(K, N, G, bits, seed=3)
    gi = torch.randperm(K, generator=torch.Generator().manual_seed(4)) // G
    w, _ = ckpt.from_gptq(*gptq_tensors(q, z, s, bits, v1=False), gi.int(), bits=bits, group_size=G,
                          checkpoint_format="gptq_v2")
    assert w.perm is not None
    assert torch.equal(w.dequantize(), expected(q, z, s, gi))


def test_gptq_refusals_left_are_ts464():
    q, z, s = logical(256, 64, 128, 4)
    t = gptq_tensors(q, z, s, 4)
    for kw in ({"bits": 5}, {"bits": 6}, {"group_size": 96}, {"checkpoint_format": "marlin"},
               {"checkpoint_format": "gptq_p"}):
        with pytest.raises(ckpt.QuantImportError) as e:
            ckpt.from_gptq(*t, **kw)
        assert e.value.code == "TS464"
    with pytest.raises(ckpt.QuantImportError, match="TS464.*shapes do not agree"):
        ckpt.from_gptq(*t, bits=8)                          # a 4 bit qweight read as 8 bit: K halves


def test_gptq_8_bit_state_dict_imports_through_import_linears():
    K, N, G = 128, 64, 32
    q, z, s = logical(K, N, G, 8, seed=9)
    qw_, qz, sc = gptq_tensors(q, z, s, 8)
    gi = (torch.arange(K) // G).int()
    imp = ckpt.import_linears({"m.qweight": qw_, "m.qzeros": qz, "m.scales": sc, "m.g_idx": gi,
                               "m.bias": torch.ones(N)}, {"quant_method": "gptq", "bits": 8, "group_size": G})
    assert torch.equal(imp.weights["m"].dequantize(), expected(q, z, s, gi.long()))
    assert sorted(imp.consumed) == ["m.bias", "m.g_idx", "m.qweight", "m.qzeros", "m.scales"]


# ----------------------------------------------------------------------------- bitsandbytes int8 (CPU)


def _bnb_int8(N=24, K=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(N, K, generator=g) * 0.05).half().float()
    scb = w.abs().amax(dim=1)
    cb = torch.round(w * 127 / scb[:, None]).clamp(-127, 127).to(torch.int8)
    return cb, scb


@pytest.mark.parametrize("case", ["c0", "c1", "c2"])
def test_bnb_int8_import_equals_bitsandbytes_own_output(case):
    t = fixture("bnb_int8.safetensors")
    cb, scb = t[f"{case}.weight"], t[f"{case}.SCB"]
    w = ckpt.from_bnb_int8(cb, scb, torch.tensor(0, dtype=torch.uint8))
    assert w.fmt.spec == "affine8:g0:d127"
    assert torch.equal(w.dequantize(), cb.double() * scb.double()[:, None] / 127)
    # bitsandbytes' own float32 dequantization, rebuilt from the imported leaves
    mine = ((w.codes() - 128).float() * w.scale.view(-1, 1)) * torch.tensor(7.874015718698502e-3, dtype=torch.float32)
    assert torch.equal(mine, t[f"{case}.producer_dequant"])
    imp = ckpt.import_linears({"a.weight": cb, "a.SCB": scb, "a.weight_format": torch.tensor(0, dtype=torch.uint8),
                               "a.bias": torch.zeros(cb.shape[0])},
                              {"quant_method": "bitsandbytes", "load_in_8bit": True})
    assert sorted(imp.consumed) == ["a.SCB", "a.bias", "a.weight", "a.weight_format"]


def test_bnb_int8_refusals_are_ts464():
    cb, scb = _bnb_int8()
    for args in ((cb, scb, torch.tensor(1, dtype=torch.uint8)), (cb.float(), scb, None),
                 (cb, scb[:-1], None), (cb, scb.double() * (1 + 2 ** -40), None)):
        with pytest.raises(ckpt.QuantImportError) as e:
            ckpt.from_bnb_int8(*args)
        assert e.value.code == "TS464"
    bad = cb.clone()
    bad[0, 0] = -128
    with pytest.raises(ckpt.QuantImportError, match="-128"):
        ckpt.from_bnb_int8(bad, scb)


# ----------------------------------------------------------------------------- HQQ (CPU)


def _hqq_case(N, K, G, bits, axis, seed=0, int_zero=False):
    g = torch.Generator().manual_seed(seed)
    u = torch.randint(0, 1 << bits, (N, K), generator=g)
    C = N * K // G
    s = (torch.rand(C, generator=g) * 0.02 + 1e-3).half()
    z = torch.rand(C, generator=g) * ((1 << bits) - 1)
    z = (torch.round(z) if int_zero else z).half()
    flat = torch.arange(N * K)
    grp = flat // G if axis == 1 else flat % C
    want = ((u.reshape(-1).double() - z.double()[grp]) * s.double()[grp]).view(N, K)
    return hqq_state(u, s, z, bits, G, axis), want


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("axis", [1, 0])
def test_hqq_import_is_exact_for_every_packing_and_axis(bits, axis):
    st, want = _hqq_case(32, 128, 64, bits, axis, seed=bits)
    w, issues = ckpt.from_hqq(st)
    assert torch.equal(w.dequantize(), want)
    assert w.fmt.kind == "affine" and w.fmt.bits == bits
    assert [i.code for i in issues] == ([] if axis == 1 else ["TS1895"])


def _hqq_fixture_cases():
    """The case names stored in the fixture's metadata, read with Truestar's own safetensors reader:
    this runs at collection, and the safetensors package is an optional extra (a minimal install
    has none; importing it here failed collection of the whole file)."""
    import json
    from truestar.interop.safetensors import read_header
    return json.loads(read_header(os.path.join(FIXTURES, "hqq.safetensors"))[1]["cases"])


@pytest.mark.parametrize("case", _hqq_fixture_cases())
def test_hqq_import_equals_hqqs_own_output(case):
    t = {k.split(".", 1)[1]: v for k, v in fixture("hqq.safetensors").items() if k.startswith(case + ".")}
    w, _ = ckpt.from_hqq({k: v for k, v in t.items() if not k.startswith("producer_")})
    N, K = [int(v) for v in t["shape"]]
    want = ((t["producer_codes"].double() - t["zero"].double()) * t["scale"].double()).reshape(N, K)
    assert torch.equal(w.dequantize(), want)
    mine = (w.codes().half() - w.zeros_f64().half()) * w.scales_f64().half()   # HQQ's own float16 arithmetic
    assert torch.equal(mine, t["producer_dequant"])


def test_hqq_groups_across_rows_and_view_as_float_and_integer_zeros():
    st, want = _hqq_case(24, 96, 64, 4, 1, seed=5)                    # groups cross the rows of K = 96
    w, issues = ckpt.from_hqq(st)
    assert torch.equal(w.dequantize(), want) and w.fmt.spec == "affine4:g1"
    assert [i.code for i in issues] == ["TS1895"]
    st, want = _hqq_case(32, 128, 64, 4, 1, seed=6)
    st["W_q"] = st["W_q"].view(torch.float16)                        # view_as_float
    st["view_as_float"] = torch.tensor(1, dtype=torch.uint8)
    assert torch.equal(ckpt.from_hqq(st)[0].dequantize(), want)
    st, want = _hqq_case(32, 128, 64, 4, 1, seed=7, int_zero=True)   # round_zero: the int4 kernel layout
    w, _ = ckpt.from_hqq(st)
    assert w.fmt.spec == "int4:g64:zp" and torch.equal(w.dequantize(), want)


def test_hqq_refusals_are_ts464():
    st, _ = _hqq_case(32, 128, 64, 4, 1)
    for edit in ({"quant_scale": torch.tensor(1, dtype=torch.uint8)},
                 {"packing": torch.tensor(list(b"2bit_u8"), dtype=torch.uint8)},
                 {"scale": st["scale"].float()},
                 {"zero": st["zero"][:-1]},
                 {"axis": torch.tensor(2, dtype=torch.int32)}):
        with pytest.raises(ckpt.QuantImportError) as e:
            ckpt.from_hqq(dict(st, **edit))
        assert e.value.code == "TS464"
    # 36 groups at 1 bit: the producer packs only 32 rows (36 // 8 slices of 4), the file lacks codes
    st, _ = _hqq_case(24, 96, 64, 1, 1)
    st["W_q"] = st["W_q"][:4]
    with pytest.raises(ckpt.QuantImportError, match="unpacked rows"):
        ckpt.from_hqq(st)


def test_hqq_state_dict_imports_through_import_linears():
    st, want = _hqq_case(32, 128, 64, 3, 1)
    sd = {f"x.{k}": v for k, v in st.items()}
    sd["x.bias"] = torch.ones(32, dtype=torch.float16)
    imp = ckpt.import_linears(sd, {"quant_method": "hqq"})
    assert torch.equal(imp.weights["x"].dequantize(), want)
    assert set(imp.consumed) == set(sd)


# ----------------------------------------------------------------------------- Marlin (CPU)


@pytest.mark.parametrize("case", ["c0", "c1", "c2"])
def test_marlin_import_equals_marlins_own_packer(case):
    t = fixture("marlin.safetensors")
    G = int(t[f"{case}.group"])
    q, s = t[f"{case}.codes"].long(), t[f"{case}.scales"]                 # [N, K] and [N, K / G]
    N, K = q.shape
    GG = K if G == -1 else G
    w = ckpt.from_marlin(t[f"{case}.B"], t[f"{case}.s"], group_size=G)
    assert w.fmt.spec == "int4:g128"
    assert torch.equal(w.dequantize(), q.double() * s.double().repeat_interleave(GG, dim=1))
    imp = ckpt.import_linears({"m.B": t[f"{case}.B"], "m.s": t[f"{case}.s"]}, {"quant_method": "marlin", "group_size": G})
    assert torch.equal(imp.weights["m"].dequantize(), w.dequantize())


def test_marlin_a_wrong_slot_order_is_caught():
    t = fixture("marlin.safetensors")
    q = t["c0.codes"].long()
    w = ckpt.from_marlin(t["c0.B"], t["c0.s"], group_size=128)
    assert torch.equal(w.codes(), q)
    B, sm = marlin_from_codes(q.T.contiguous(), t["c0.scales"].T.contiguous())
    assert torch.equal(B, t["c0.B"]) and torch.equal(sm, t["c0.s"])          # the test writer equals the producer
    plain = B.clone()
    plain[0] = torch.roll(plain[0], 1)
    assert not torch.equal(ckpt.from_marlin(plain, sm, group_size=128).codes(), q)
    with pytest.raises(ckpt.QuantImportError):
        ckpt.from_marlin(B, sm, group_size=64)


# ----------------------------------------------------------------------------- native folders (CPU)


def _quant_folder(root, kind):
    """A tiny Llama folder whose block linears are stored as `kind`, and the float64 folder of the
    exact dequantization, for comparison."""
    fw = _float_weights(4)
    deq = {}
    for name in list(fw):
        mod = name[: -len(".weight")]
        if mod.split("layers.")[-1].split(".", 1)[-1] not in LINEARS:
            continue
        w = fw.pop(name).float()
        N, K = w.shape
        if kind == "gptq8":
            qw = F.quantize_weight(w, "affine8:g64")
            u, z, s = qw.codes().T, qw.zero.T.long(), qw.scale.T.half()
            fw[mod + ".qweight"], fw[mod + ".qzeros"], fw[mod + ".scales"] = gptq_tensors(u, z, s, 8)
            fw[mod + ".g_idx"] = (torch.arange(K) // 64).int()
            deq[name] = qw.dequantize()
            qc = {"quant_method": "gptq", "bits": 8, "group_size": 64, "desc_act": False}
        elif kind == "bnb8":
            scb = w.abs().amax(dim=1)
            cb = torch.round(w * 127 / scb[:, None]).clamp(-127, 127).to(torch.int8)
            fw[mod + ".weight"], fw[mod + ".SCB"] = cb, scb
            fw[mod + ".weight_format"] = torch.tensor(0, dtype=torch.uint8)
            deq[name] = cb.double() * scb.double()[:, None] / 127
            qc = {"quant_method": "bitsandbytes", "load_in_8bit": True}
        elif kind == "hqq":
            G = 64
            g = w.view(-1, G).double()
            lo, hi = g.amin(1), g.amax(1)
            s = ((hi - lo) / 15).half().clamp(min=1e-4)
            z = (-lo / s.double()).half()
            u = torch.round(g / s.double()[:, None] + z.double()[:, None]).clamp(0, 15).long().view(N, K)
            for k, v in hqq_state(u, s, z, 4, G, 1).items():
                fw[f"{mod}.{k}"] = v
            flat = torch.arange(N * K) // G
            deq[name] = ((u.reshape(-1).double() - z.double()[flat]) * s.double()[flat]).view(N, K)
            qc = {"quant_method": "hqq"}
        else:                                                            # marlin
            s = (w.view(N, K // 128, 128).abs().amax(2) / 7).half().T.contiguous()
            q = torch.round(w.T.double() / s.double().repeat_interleave(128, 0)).clamp(-8, 7).long()
            fw[mod + ".B"], fw[mod + ".s"] = marlin_from_codes(q, s)
            deq[name] = (q.double() * s.double().repeat_interleave(128, 0)).T
            qc = {"quant_method": "marlin", "group_size": 128}
    q = _write(os.path.join(root, "q"), fw, qc)
    flt = {k: v.double() if v.is_floating_point() else v for k, v in fw.items()
           if not any(k.endswith(f".{t}") for t in ("qweight", "qzeros", "scales", "g_idx", "SCB", "weight_format",
                                                     "B", "s") + ckpt.HQQ_FIELDS)
           and not (kind == "bnb8" and k.endswith(".weight") and v.dtype == torch.int8)}
    flt.update(deq)
    return q, _write(os.path.join(root, "f"), flt)


@pytest.mark.parametrize("kind,spec", [("gptq8", "affine8:g64"), ("bnb8", "affine8:g0:d127"),
                                       ("hqq", "affine4:g64"), ("marlin", "int4:g128")])
def test_quantized_folders_load_as_native_layers_and_match_their_dequantization(tmp_path, kind, spec):
    qdir, fdir = _quant_folder(str(tmp_path), kind)
    lm = models.from_pretrained(qdir, dtype="f64")
    assert lm.info.quant == spec
    leaf = lm.params["l0"]["mlp"]["down_proj"]
    want = set(QN.param_layout(spec, 128, 256, False))
    assert set(leaf) == want
    ref = models.from_pretrained(fdir, dtype="f64")
    ids = _ids()
    a, b = lm(ids), ref(ids)
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-13), float((a - b).abs().max())


def test_a_planted_hqq_zero_error_changes_the_logits(tmp_path):
    qdir, fdir = _quant_folder(str(tmp_path), "hqq")
    from truestar.interop.safetensors import load_file, save_file
    path = os.path.join(qdir, "model.safetensors")
    sd = {k: v.clone() for k, v in load_file(path, mmap=False).items()}
    k = "model.layers.1.mlp.down_proj.zero"
    sd[k] = sd[k].clone()
    sd[k][3] = sd[k][3] + 1                                          # one group's zero one step off
    save_file(sd, path)
    a = models.from_pretrained(qdir, dtype="f64")(_ids())
    b = models.from_pretrained(fdir, dtype="f64")(_ids())
    assert not torch.allclose(a, b, rtol=1e-12, atol=1e-13)


# ----------------------------------------------------------------------------- CUDA


def _affine_cases():
    g = torch.Generator().manual_seed(0)
    out = []
    for spec, N, K in (("affine8:g64", 96, 256), ("affine3:g32", 64, 192), ("affine4:g1", 40, 96),
                       ("affine8:g0", 72, 130)):
        out.append(F.quantize_weight(torch.randn(N, K, generator=g) * 0.05, spec))
    cb, scb = _bnb_int8(80, 160, seed=1)
    out.append(ckpt.from_bnb_int8(cb, scb))
    st, _ = _hqq_case(32, 128, 64, 2, 0, seed=3)
    out.append(ckpt.from_hqq(st)[0])
    st, _ = _hqq_case(48, 128, 64, 3, 1, seed=4)
    out.append(ckpt.from_hqq(st)[0])
    q, z, s = logical(256, 64, 64, 8, seed=5)
    gi = torch.randperm(256, generator=torch.Generator().manual_seed(6)) // 64
    out.append(ckpt.from_gptq(*gptq_tensors(q, z, s, 8, v1=False), gi.int(), bits=8, group_size=64,
                              checkpoint_format="gptq_v2")[0])
    return out


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_affine_kernel_passes_verdict_a_on_every_imported_layout(dtype):
    from truestar.quant import affine as A
    from truestar.quant import verify as V
    for qw in _affine_cases():
        qd = qw.to("cuda")
        for M in (1, 17, 130):
            x = (torch.randn(M, qw.shape[1], generator=torch.Generator().manual_seed(M)) * 0.5).to("cuda", dtype)
            y = A.matmul(x, qd)
            chk = V.check_matmul(x, qd, y)
            assert chk.ok, (qw.fmt.spec, qw.meta, M, chk.message())
            assert torch.equal(y, A.matmul(x, qd))                   # same bits on a rerun


@cuda
@pytest.mark.parametrize("bug", ["zero_group", "scale_row", "no_div"])
def test_affine_kernel_bugs_are_refused_ts460(bug):
    from truestar.quant import affine as A
    from truestar.quant import verify as V
    cases = _affine_cases()
    qw = (cases[4] if bug == "no_div" else cases[0]).to("cuda")
    x = torch.randn(33, qw.shape[1], generator=torch.Generator().manual_seed(9)).to("cuda", torch.float16)
    chk = V.check_matmul(x, qw, A.matmul(x, qw, inject=bug))
    assert not chk.ok and chk.code == "TS460", chk.message()


@cuda
@pytest.mark.parametrize("kind", ["gptq8", "bnb8", "hqq", "marlin"])
def test_compiled_folders_on_cuda_run_the_kernels_checked(tmp_path, kind):
    from truestar.compiler import CompiledExecutor
    qdir, fdir = _quant_folder(str(tmp_path), kind)
    QN._Checked.seen.clear()
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    ids = _ids()
    got = lm(ids).float().cpu()
    assert len(QN._Checked.seen) >= 1
    want = models.from_pretrained(fdir, dtype="f64")(ids).float()
    rel = float((got - want).norm() / want.norm())
    assert rel < 2e-2, rel


# ----------------------------------------------------------------------------- latent attention (MLA)


DEEPSEEK = {"model_type": "deepseek_v3", "vocab_size": 64, "hidden_size": 128, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False,
            "max_position_embeddings": 64, "torch_dtype": "float16", "q_lora_rank": 64, "kv_lora_rank": 32,
            "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 16, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "moe_intermediate_size": 32, "n_shared_experts": 1, "n_group": 1,
            "topk_group": 1, "first_k_dense_replace": 1, "routed_scaling_factor": 1.0, "norm_topk_prob": True}


def _mla_folders(root, plain_q=False, dense=False):
    """A DeepSeek V3 folder (latent attention, a dense first layer, routed and shared experts) stored as
    GPTQ 4 bit group 32, and the float folder of its exact dequantization."""
    import json
    from test_quant_moe import float_weights
    from truestar.interop.safetensors import save_file
    from truestar.models.loader import quant_targets
    raw = dict(DEEPSEEK, q_lora_rank=None) if plain_q else dict(DEEPSEEK)
    if dense:
        raw["first_k_dense_replace"] = raw["num_hidden_layers"]
    cfg, fw = float_weights(raw, seed=3)
    flt = dict(fw)
    mla = 0
    for srcs, _, n, k in quant_targets(cfg):
        src = srcs[0]
        mla += "self_attn." in src
        qw = F.quantize_weight(fw.pop(src + ".weight").float(), "int4:g32:zp")
        q, z, s = qw.codes().T, qw.zero.long().T, qw.scale.T.contiguous()
        fw[src + ".qweight"], fw[src + ".qzeros"], fw[src + ".scales"] = gptq_tensors(q, z, s, 4, v1=False)
        flt[src + ".weight"] = qw.dequantize()
    qc = {"quant_method": "gptq", "bits": 4, "group_size": 32, "desc_act": False, "checkpoint_format": "gptq_v2"}
    out = []
    for sub, w, q in (("q", fw, qc), ("f", flt, None)):
        d = os.path.join(root, sub)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(dict(raw, quantization_config=q) if q else raw, f)
        save_file({k_: (v.double() if (sub == "f" and v.is_floating_point()) else v).contiguous()
                   for k_, v in w.items()}, os.path.join(d, "model.safetensors"))
        out.append(d)
    return out[0], out[1], mla


@pytest.mark.parametrize("plain_q", [False, True])
def test_quantized_latent_attention_folder_loads_as_native_layers(tmp_path, plain_q):
    """Before: refused with TS464 'quantized latent projections are not implemented'."""
    qdir, fdir, mla = _mla_folders(str(tmp_path), plain_q)
    assert mla == 2 * (4 if plain_q else 5)                          # every latent projection is quantized
    lm = models.from_pretrained(qdir, dtype="f64")
    assert lm.info.quant == "int4:g32:zp"
    att = lm.params["l0"]["self_attn"]
    names = (["q_proj"] if plain_q else ["q_a_proj", "q_b_proj"]) + ["kv_a_proj_with_mqa", "kv_b_proj", "o_proj"]
    for n in names:
        assert set(att[n]) >= {"qdata", "qscale", "qzero"}, n
    assert "w" in att["kv_a_layernorm"]
    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(2))
    a, b = lm(ids), models.from_pretrained(fdir, dtype="f64")(ids)
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-13), float((a - b).abs().max())


@cuda
def test_compiled_quantized_latent_attention_on_cuda_runs_the_kernels_checked(tmp_path):
    from truestar.compiler import CompiledExecutor
    # routed experts: before 12-01 the float16 router took another expert than float64 on a near tie
    # and the program failed end to end (0.151 > 0.0635, every region passing alone); 16 bit programs
    # now record and replay topk routes like float32 ones (compiler/runtime.py _route_replay)
    qdir, fdir, _ = _mla_folders(str(tmp_path))
    QN._Checked.seen.clear()
    lm = models.from_pretrained(qdir, dtype="f16", executor=CompiledExecutor("cuda", "float16"))
    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(2))
    got = lm(ids).float().cpu()
    assert len(QN._Checked.seen) >= 1
    want = models.from_pretrained(fdir, dtype="f64")(ids).float()
    rel = float((got - want).norm() / want.norm())
    assert rel < 2e-2, rel


# ----------------------------------------------------------------------------- exllama v2 (EXL2)


def exl2_tensors(codes, groups, qs, qsm, perm):
    """The five EXL2 tensors as ckpt.from_exl2 documents them: per group of rows (bits, rows), its codes
    as a bit stream along the rows (bit_stream_words); q_groups the (bits, first word row) pairs; q_scale
    holding qs - 1 in 4 bit fields, field i of a word at bit 4 i along the columns; q_invperm the
    inverse of the row order."""
    K, N = codes.shape
    words, pairs, row, first = [], [], 0, 0
    for bits, rows in groups:
        w = bit_stream_words(codes[row:row + rows], bits)
        words.append(w)
        pairs += [bits, first]
        row += rows
        first += w.shape[0]
    fields = (qs.long() - 1).view(len(groups), N // 8, 8) << (4 * torch.arange(8))
    return {"q_weight": torch.cat(words), "q_invperm": torch.argsort(perm).int(),
            "q_scale": _to32(fields.sum(dim=2)), "q_scale_max": qsm,
            "q_groups": torch.tensor(pairs, dtype=torch.int16)}


def _exl2_case(K=256, N=64, groups=((8, 32), (6, 32), (5, 32), (4, 64), (3, 32), (2, 64)), seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.cat([torch.randint(0, 1 << b, (r, N), generator=g) for b, r in groups])
    qs = torch.randint(1, 17, (len(groups), N), generator=g)
    qsm = (torch.rand(len(groups), generator=g) * 0.05 + 0.01).half()
    perm = torch.randperm(K, generator=g)
    t = exl2_tensors(codes, groups, qs, qsm, perm)
    scale = ((qs * qs).half() * (qsm[:, None] / 256)).double()             # float16 products
    zero = torch.cat([torch.full((r,), float(1 << (b - 1))) for b, r in groups]).double()
    gid = torch.cat([torch.full((r,), i) for i, (_, r) in enumerate(groups)])
    w = torch.empty(N, K, dtype=F64)
    w[:, perm] = ((codes.double() - zero[:, None]) * scale[gid]).T
    return t, w


def test_exl2_import_is_exact_for_mixed_bit_groups_in_act_order():
    t, want = _exl2_case()
    w = ckpt.from_exl2(t["q_weight"], t["q_invperm"], t["q_scale"], t["q_scale_max"], t["q_groups"])
    assert w.fmt.spec == "affine8:g32" and w.perm is not None
    assert torch.equal(w.dequantize(), want)
    imp = ckpt.import_linears({f"m.{k}": v for k, v in t.items()}, {"quant_method": "exl2"})
    assert torch.equal(imp.weights["m"].dequantize(), want) and len(imp.consumed) == 5


def test_exl2_refusals_are_ts464():
    t, _ = _exl2_case()
    for edit in ({"q_groups": torch.tensor([7, 0, 4, 8], dtype=torch.int16)},
                 {"q_invperm": torch.zeros(256, dtype=torch.int32)},
                 {"q_scale_max": t["q_scale_max"].float()},
                 {"q_scale": t["q_scale"][:-1]}):
        with pytest.raises(ckpt.QuantImportError) as e:
            ckpt.from_exl2(*(dict(t, **edit)[k] for k in ckpt.EXL2_FIELDS[:5]))
        assert e.value.code == "TS464"


def test_layers_of_different_widths_unify_to_one_exact_format():
    a, wa = _exl2_case(groups=((4, 128), (4, 128)), seed=1)
    b, wb = _exl2_case(groups=((8, 64), (3, 192)), seed=2)
    qa = ckpt.from_exl2(*(a[k] for k in ckpt.EXL2_FIELDS[:5]))
    qb = ckpt.from_exl2(*(b[k] for k in ckpt.EXL2_FIELDS[:5]))
    q, z, s = logical(256, 64, 64, 4, seed=3)
    qc, _ = ckpt.from_gptq(*gptq_tensors(q, z, s, 4, v1=False), bits=4, group_size=64, checkpoint_format="gptq_v2")
    assert {qa.fmt.spec, qb.fmt.spec, qc.fmt.spec} == {"affine4:g128", "affine8:g64", "int4:g64:zp"}
    u = ckpt.unify({"a": qa, "b": qb, "c": qc})
    assert {w.fmt.spec for w in u.values()} == {"affine8:g64"}
    for k, w in (("a", wa), ("b", wb), ("c", qc.dequantize())):
        assert torch.equal(u[k].dequantize(), w), k


def test_exl2_folder_with_per_layer_widths_loads_as_one_native_format(tmp_path):
    fw = _float_weights(6)
    flt = {k: v.double() for k, v in fw.items()}
    plans = [((8, 32), (4, 96)), ((3, 128),), ((6, 64), (2, 64))]
    i = 0
    for name in list(fw):
        mod = name[: -len(".weight")]
        if mod.split("layers.")[-1].split(".", 1)[-1] not in LINEARS:
            continue
        N, K = fw.pop(name).shape
        plan = plans[i % 3] if K == 128 else tuple((b, 2 * r) for b, r in plans[i % 3])
        i += 1
        t, w = _exl2_case(K, N, plan, seed=i)
        for k, v in t.items():
            fw[f"{mod}.{k}"] = v
        flt[name] = w
    qdir = _write(os.path.join(str(tmp_path), "q"), fw, {"quant_method": "exl2"})
    fdir = _write(os.path.join(str(tmp_path), "f"), flt)
    lm = models.from_pretrained(qdir, dtype="f64")
    assert lm.info.quant == "affine8:g32+perm"
    ids = _ids()
    a, b = lm(ids), models.from_pretrained(fdir, dtype="f64")(ids)
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-13), float((a - b).abs().max())


# ----------------------------------------------------------------------------- packed affine codes


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6, 7, 8])
def test_affine_codes_pack_bits_per_code_and_round_trip(bits):
    K = 64
    u = torch.randint(0, 1 << bits, (5, K), generator=torch.Generator().manual_seed(bits))
    d = F.pack_codes(u, bits)
    assert d.dtype == torch.uint8 and d.shape == (5, K * bits // 8)
    assert torch.equal(F.unpack_codes(d, bits), u)
    # the documented stream: code k at bit k B of the row
    k = 9
    bit = sum(((int(d[0, (k * bits + j) // 8]) >> ((k * bits + j) % 8)) & 1) << j for j in range(bits))
    assert bit == int(u[0, k])


def test_affine_weights_are_stored_packed():
    st, want = _hqq_case(32, 128, 64, 4, 1, seed=1)
    w, _ = ckpt.from_hqq(st)
    assert w.fmt.spec == "affine4:g64" and w.data.shape == (32, 64)               # two codes per byte
    st, want3 = _hqq_case(32, 128, 64, 3, 1, seed=2)
    w3, _ = ckpt.from_hqq(st)
    assert w3.data.shape == (32, 48) and torch.equal(w3.dequantize(), want3)      # 3 bits per code
    u = torch.randint(0, 8, (4, 12))
    odd = F.affine_weight(3, 4, u, torch.ones(4, 3), torch.zeros(4, 3))
    assert odd.fmt.spec == "affine8:g4" and torch.equal(odd.codes(), u)          # 36 bits: one code per byte


def test_reference_quant_linear_follows_the_compute_dtype():
    """The verifier's independent float32 evaluation runs the reference interpreter in float32; before
    12-01 quant_linear stayed float64 there and the run failed (IRError), so a quantized MoE's routes
    were judged with zero measured noise and a float16 near tie was refused as a far flip."""
    from truestar.ir import reference as iref
    q, z, s = logical(128, 32, 64, 4, seed=1)
    qw, _ = ckpt.from_gptq(*gptq_tensors(q, z, s, 4, v1=False), bits=4, group_size=64, checkpoint_format="gptq_v2")
    leaves = QN.leaves_of(qw)
    impl = iref.IMPLS["quant_linear"]
    x = torch.randn(3, 128, dtype=torch.float32)
    args = (x, leaves["qdata"], leaves["qscale"], leaves.get("qzero"), None, None)
    saved = iref.compute_dtype()
    try:
        iref.set_compute_dtype(torch.float32)
        assert impl({"spec": qw.fmt.spec}, args, None).dtype == torch.float32
    finally:
        iref.set_compute_dtype(saved)
    assert impl({"spec": qw.fmt.spec}, args, None).dtype == torch.float64
EXL2_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def test_exl2_import_equals_exllamav2s_own_dequantization():
    """Fixture from exllamav2 itself (scripts/quant_fixture_exl2_kaggle.py: its convert.py on a tiny
    random Llama, Kaggle T4, then ExLlamaV2Linear.get_weight_tensor_dq), mixed 2 to 8 bit groups.
    The float16 rounding of our exact weight equals its float16 reconstruction bit for bit. Its MLP
    keeps the intermediate dim in an internal order, the inverse of down_proj's act order permutation
    (gate and up outputs and down inputs alike, the same MLP), so those three compare in that order."""
    t = fixture("exl2.safetensors")
    P = torch.argsort(t["model.layers.0.mlp.down_proj.q_invperm"].long())
    for lin in EXL2_LINEARS:
        p = f"model.layers.0.{lin}"
        w = ckpt.from_exl2(*(t[f"{p}.{n}"] for n in ckpt.EXL2_FIELDS[:5]))
        mine = w.dequantize().T.half()                                    # [K, N], as the producer's
        if lin in ("mlp.gate_proj", "mlp.up_proj"):
            mine = mine[:, P]
        elif lin == "mlp.down_proj":
            mine = mine[P]
        assert torch.equal(mine, t[f"{p}.producer_dequant"]), lin


def test_quant_kernels_refuse_float32_activations(monkeypatch):
    """The quantized kernels take float16 or bfloat16 activations only (their dots are also pinned to
    IEEE): a float32 input is refused before any launch, never computed in TF32."""
    from truestar.quant import kernels as Q
    monkeypatch.setattr(Q, "_need_cuda", lambda t, what: None)      # the dtype rule alone, on any machine
    for dt in (torch.float32, torch.float64):
        with pytest.raises(Q.QuantKernelError, match="float16 or bfloat16"):
            Q._check_x(torch.zeros(2, 64, dtype=dt), 64, "int4 matmul")
    Q._check_x(torch.zeros(2, 64, dtype=torch.float16), 64, "int4 matmul")
    Q._check_x(torch.zeros(2, 64, dtype=torch.bfloat16), 64, "int4 matmul")
