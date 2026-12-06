"""Safe loading (docs/SAFE_LOADING.md): pickle refused unless opted in, safetensors first, a float64
check after every load. The tests through existing entry points (from_pretrained, truestar run,
prefixcheck) import nothing new at module level, so they fail on a tree without safe loading."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), CUDA_VISIBLE_DEVICES="-1")

V, D, I, H, KV = 64, 16, 32, 2, 1


def _llama_folder(folder, weights=None, pickle_only=False):
    from truestar.interop.safetensors import save_file
    os.makedirs(folder, exist_ok=True)
    HD = D // H
    cfg = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I,
           "num_hidden_layers": 1, "num_attention_heads": H, "num_key_value_heads": KV, "rms_norm_eps": 1e-6,
           "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False, "max_position_embeddings": 64}
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    g = torch.Generator().manual_seed(0)

    def rnd(*s):
        return torch.randn(*s, generator=g) * 0.2

    a, m = "model.layers.0.self_attn.", "model.layers.0.mlp."
    w = {"model.embed_tokens.weight": rnd(V, D), "model.norm.weight": 1 + rnd(D), "lm_head.weight": rnd(V, D),
         "model.layers.0.input_layernorm.weight": 1 + rnd(D),
         "model.layers.0.post_attention_layernorm.weight": 1 + rnd(D),
         a + "q_proj.weight": rnd(H * HD, D), a + "k_proj.weight": rnd(KV * HD, D),
         a + "v_proj.weight": rnd(KV * HD, D), a + "o_proj.weight": rnd(D, H * HD),
         m + "gate_proj.weight": rnd(I, D), m + "up_proj.weight": rnd(I, D), m + "down_proj.weight": rnd(D, I)}
    if weights:
        w.update(weights)
    if pickle_only:
        torch.save(w, os.path.join(folder, "pytorch_model.bin"))
    else:
        save_file(w, os.path.join(folder, "model.safetensors"))
    return w


# --------------------------------------------------------------------------- from_pretrained


def test_from_pretrained_refuses_a_nan_weight_with_ts1982(tmp_path):
    from truestar import models
    w = _llama_folder(str(tmp_path / "m"))
    bad = w["model.layers.0.mlp.down_proj.weight"].clone()
    bad[3, 5] = float("nan")
    _llama_folder(str(tmp_path / "m"), {"model.layers.0.mlp.down_proj.weight": bad})
    with pytest.raises(Exception) as ei:
        models.from_pretrained(str(tmp_path / "m"))
    assert getattr(ei.value, "code", None) == "TS1982", ei.value
    assert "down_proj" in str(ei.value)
    lm = models.from_pretrained(str(tmp_path / "m"), check=False)       # the documented opt out
    assert lm.info.load_check == {}


def test_from_pretrained_records_the_float64_check_and_file_sha(tmp_path):
    import hashlib

    from truestar import models
    _llama_folder(str(tmp_path / "m"))
    lm = models.from_pretrained(str(tmp_path / "m"))
    c = lm.info.load_check
    path = os.path.join(str(tmp_path / "m"), "model.safetensors")
    assert c["checked"] == 12 and c["values"] > 0 and c["nonfinite"] == [] and c["skipped"] == []
    assert list(c["files"].values()) == [hashlib.sha256(open(path, "rb").read()).hexdigest()]


@pytest.mark.parametrize("plant", ["one_ulp", "shift_one_element"])
def test_a_planted_reader_bug_is_ts1983(tmp_path, monkeypatch, plant):
    """A reader that returns values other than the stored ones: one value off by one ulp (the smallest
    possible error) or every value read one element late (an offset bug)."""
    from truestar import models
    from truestar.interop import safetensors_np as stnp
    _llama_folder(str(tmp_path / "m"))
    real = stnp.RawTensor.torch

    def broken(self):
        t = real(self).clone()
        if self.name == "model.layers.0.self_attn.k_proj.weight":
            flat = t.view(-1)
            if plant == "one_ulp":
                flat[7] = torch.nextafter(flat[7], torch.tensor(float("inf"), dtype=flat.dtype))
            else:
                flat[:-1] = flat[1:].clone()
        return t

    monkeypatch.setattr(stnp.RawTensor, "torch", broken)
    with pytest.raises(Exception) as ei:
        models.from_pretrained(str(tmp_path / "m"))
    assert getattr(ei.value, "code", None) == "TS1983", ei.value
    assert "k_proj" in str(ei.value)


def test_a_pickle_only_folder_is_ts1980_and_never_unpickled(tmp_path):
    from truestar import models
    _llama_folder(str(tmp_path / "m"), pickle_only=True)
    with pytest.raises(Exception) as ei:
        models.from_pretrained(str(tmp_path / "m"))
    assert getattr(ei.value, "code", None) == "TS1980", ei.value
    assert "pytorch_model.bin" in str(ei.value) and "convert-weights" in str(ei.value)


def test_dtype_conversion_on_load_passes_the_check(tmp_path):
    """bf16 stored, float32 model (exact widening) and float32 stored, bf16 model (one rounding)."""
    from truestar import models
    w = _llama_folder(str(tmp_path / "b"))
    _llama_folder(str(tmp_path / "b"), {k: v.bfloat16() for k, v in w.items()})
    lm = models.from_pretrained(str(tmp_path / "b"), dtype="f32")
    assert lm.info.load_check["checked"] == 12
    _llama_folder(str(tmp_path / "m2"))
    lm2 = models.from_pretrained(str(tmp_path / "m2"), dtype="bf16")
    assert lm2.info.load_check["checked"] == 12 and lm2.model.dtype == "bf16"


# --------------------------------------------------------------------------- command line entry points


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "truestar", *args], capture_output=True, text=True, env=ENV,
                          cwd=ROOT, timeout=600)


def test_truestar_run_refuses_pickled_inputs_unless_asked(tmp_path):
    src = tmp_path / "m.py"
    src.write_text("import torch\n"
                   "def get_model():\n    torch.manual_seed(0)\n    return torch.nn.Linear(4, 3)\n"
                   "def get_inputs():\n    return torch.randn(2, 4)\n")
    art = str(tmp_path / "m.tstar")
    assert _cli("export", str(src), "-o", art).returncode == 0
    torch.save([torch.randn(5, 4)], tmp_path / "in.pt")
    p = _cli("run", art, str(tmp_path / "in.pt"))
    assert p.returncode == 2 and "TS1980" in p.stderr, p.stdout + p.stderr
    p = _cli("run", art, str(tmp_path / "in.pt"), "--allow-pickle")
    assert p.returncode == 0 and "output 0: float32[5, 3]" in p.stdout, p.stdout + p.stderr


def test_prefixcheck_refuses_a_pickle_dump_unless_asked(tmp_path):
    a = torch.randn(1, 3, 8)
    torch.save({"logits": a}, tmp_path / "full.pt")
    np.savez(tmp_path / "same.npz", logits=a.numpy())
    p = _cli("prefixcheck", str(tmp_path / "full.pt"), str(tmp_path / "same.npz"))
    assert p.returncode == 2 and "TS1980" in p.stderr, p.stdout + p.stderr
    p = _cli("prefixcheck", str(tmp_path / "full.pt"), str(tmp_path / "same.npz"), "--allow-pickle")
    assert p.returncode == 0 and "BITWISE" in p.stdout, p.stdout + p.stderr


# --------------------------------------------------------------------------- safeload itself


class _Boom:
    """A pickle payload that would create a marker file when unpickled without restrictions."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_a_hostile_pickle_runs_no_code_with_or_without_the_opt_in(tmp_path):
    import pickle

    from truestar.interop import safeload
    marker = str(tmp_path / "pwned")
    path = str(tmp_path / "evil.pt")
    with open(path, "wb") as f:
        pickle.dump({"w": _Boom(marker)}, f)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(path)
    assert ei.value.code == "TS1980"
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(path, allow_pickle=True)   # weights_only unpickler in a child: refused
    assert ei.value.code == "TS1980"       # refused by the restricted unpickler: a pickle refusal
    assert not os.path.exists(marker)


def test_opt_in_reads_a_trusted_pickle_in_a_child_and_checks_it(tmp_path):
    from truestar.interop import safeload
    path = str(tmp_path / "w.pt")
    torch.save({"a": torch.arange(4.0), "b": [torch.ones(2), torch.zeros(1, dtype=torch.int64)]}, path)
    assert safeload.sniff(path) == "torch_zip"
    t = safeload.load_tensors(path, allow_pickle=True)
    assert set(t) == {"a", "b.0", "b.1"} and torch.equal(t["a"], torch.arange(4.0))
    assert t.check.values == 7 and path in t.check.files
    s = safeload.unflatten(t)
    assert isinstance(s["b"], list) and s["b"][1].dtype == torch.int64


def test_old_torch_opt_in_warns_ts1981(tmp_path, monkeypatch):
    from truestar.interop import safeload
    path = str(tmp_path / "w.pt")
    torch.save(torch.ones(2), path)
    monkeypatch.setattr(safeload, "_torch_version", lambda: (2, 9))
    with pytest.warns(UserWarning, match="TS1981"):
        t = safeload.load_tensors(path, allow_pickle=True)
    assert torch.equal(t["tensor"], torch.ones(2))


def test_safetensors_and_npz_load_with_the_check(tmp_path):
    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    p = str(tmp_path / "w.safetensors")
    save_file({"f": torch.randn(3, 4), "h": torch.randn(5).bfloat16(), "i": torch.arange(6), "m": torch.ones(2) > 0}, p)
    t = safeload.load_tensors(p)
    assert t.format == "safetensors" and t.check.checked == 4 and t.check.values == 12 + 5 + 6 + 2
    z = str(tmp_path / "a.npz")
    np.savez(z, x=np.arange(3.0), y=np.array([1, 2]))
    t = safeload.load_tensors(z)
    assert t.format == "npz" and torch.equal(t["x"], torch.arange(3.0, dtype=torch.float64))
    bad = str(tmp_path / "nan.safetensors")
    save_file({"x": torch.tensor([1.0, float("inf")])}, bad)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(bad)
    assert ei.value.code == "TS1982"
    assert safeload.load_tensors(bad, allow_nonfinite=True).check.nonfinite
    junk = str(tmp_path / "junk.bin")
    with open(junk, "wb") as f:
        f.write(b"not a tensor file at all")
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(junk)
    assert ei.value.code == "TS1984"


def test_convert_weights_command(tmp_path):
    src = str(tmp_path / "w.pt")
    torch.save({"a": torch.randn(3)}, src)
    dst = str(tmp_path / "w.safetensors")
    p = _cli("convert-weights", src, dst)
    assert p.returncode == 2 and "TS1980" in p.stderr
    p = _cli("convert-weights", src, dst, "--allow-pickle")
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    assert r["tensors"] == 1 and r["values"] == 3 and os.path.isfile(dst)


# --------------------------------------------------------------------------- review 03 findings


def test_h1_a_scalar_tensor_loads_and_converts(tmp_path):
    """BatchNorm's num_batches_tracked is a 0 dim int64 in every ResNet checkpoint."""
    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    p = str(tmp_path / "bn.safetensors")
    save_file({"bn.num_batches_tracked": torch.tensor(7), "bn.scale": torch.tensor(1.5)}, p)
    t = safeload.load_tensors(p)
    assert int(t["bn.num_batches_tracked"]) == 7 and t.check.checked == 2
    assert safeload.convert(p, str(tmp_path / "out.safetensors"))["tensors"] == 2


@pytest.mark.parametrize("dtype", [torch.float8_e5m2, torch.float8_e4m3fn])
def test_h2_fp8_nan_and_inf_are_refused(tmp_path, dtype):
    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    p = str(tmp_path / "f8.safetensors")
    save_file({"w": torch.tensor([1.0, float("nan"), 2.0]).to(dtype)}, p)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p)
    assert ei.value.code == "TS1982"


def test_h3_a_real_state_dict_with_dotted_keys_converts(tmp_path):
    from truestar.interop import safeload
    seq = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    src = str(tmp_path / "seq.bin")
    torch.save(seq.state_dict(), src)
    dst = str(tmp_path / "seq.safetensors")
    r = safeload.convert(src, dst, allow_pickle=True)
    assert r["tensors"] == 4
    back = safeload.load_tensors(dst)
    assert set(back) == {"0.weight", "0.bias", "2.weight", "2.bias"}
    assert torch.equal(back["2.weight"], seq.state_dict()["2.weight"])


def test_h4_the_pickle_child_does_not_import_from_the_working_folder(tmp_path):
    from truestar.interop import safeload
    marker = tmp_path / "planted_ran"
    (tmp_path / "torch.py").write_text(f"open({str(marker)!r}, 'w').close()\nraise SystemExit(3)\n")
    src = tmp_path / "w.pt"
    torch.save({"a": torch.ones(2)}, src)
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        t = safeload.load_tensors(str(src), allow_pickle=True)
    finally:
        os.chdir(old)
    assert not marker.exists() and torch.equal(t["a"], torch.ones(2))


def test_m4_non_float_npz_and_pickle_tensors_are_not_claimed_as_value_checked(tmp_path):
    from truestar.interop import safeload
    z = str(tmp_path / "a.npz")
    np.savez(z, x=np.arange(3.0), i=np.array([1, 2]))
    t = safeload.load_tensors(z)
    assert t.check.checked == 2 and t.check.skipped == []          # both re-decoded from the member bytes
    p = str(tmp_path / "w.pt")
    torch.save({"a": torch.ones(2)}, p)
    t = safeload.load_tensors(p, allow_pickle=True)
    assert t.check.checked == 1                                     # the child's file vs the loaded tensor


def test_l4_run_on_a_folder_is_a_usage_error_not_a_traceback(tmp_path):
    src = tmp_path / "m.py"
    src.write_text("import torch\n"
                   "def get_model():\n    torch.manual_seed(0)\n    return torch.nn.Linear(4, 3)\n"
                   "def get_inputs():\n    return torch.randn(2, 4)\n")
    art = str(tmp_path / "m.tstar")
    assert _cli("export", str(src), "-o", art).returncode == 0
    p = _cli("run", art, str(tmp_path))
    assert p.returncode == 2 and "Traceback" not in p.stderr, p.stderr[-1500:]


def test_m5_prefixcheck_keeps_numeric_and_dotted_layer_names(tmp_path):
    from truestar import prefixcheck as PC
    from truestar.interop.safetensors import save_file
    a = torch.randn(1, 3, 8)
    layers = {"layers.0": torch.zeros(2), "layers.1": torch.ones(2), "layers.model.norm": torch.ones(3)}
    save_file({"logits": a, **layers}, str(tmp_path / "f.safetensors"))
    save_file({"logits": a.clone(), **layers}, str(tmp_path / "c.safetensors"))
    rep = PC.check_files(str(tmp_path / "f.safetensors"), str(tmp_path / "c.safetensors"))
    assert rep.bitwise


def test_r2_h1_a_fortran_order_npz_with_inf_is_refused(tmp_path):
    from truestar.interop import safeload
    z = str(tmp_path / "f.npz")
    a = np.asfortranarray(np.array([[1.0, np.inf], [2.0, 3.0]]))
    np.savez(z, x=a)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(z)
    assert ei.value.code == "TS1982"
    t = safeload.load_tensors(z, allow_nonfinite=True)
    assert t.check.nonfinite and t.check.skipped == ["x"]


def test_r2_m2_dotted_keys_and_tuples_round_trip(tmp_path):
    from truestar.interop import safeload
    p = str(tmp_path / "o.safetensors")
    obj = {"out.logits": torch.ones(2), "layers": [torch.zeros(1), (torch.ones(3),)], "a.b": {"c.d": torch.ones(1)}}
    safeload.save_structured(obj, p)
    back = safeload.load_structured(p)
    assert set(back) == {"out.logits", "layers", "a.b"} and set(back["a.b"]) == {"c.d"}
    assert isinstance(back["layers"], list) and isinstance(back["layers"][1], tuple)
    assert torch.equal(back["out.logits"], torch.ones(2))


def test_m4_a_planted_npz_decode_bug_is_ts1983(tmp_path, monkeypatch):
    """The npz check compares with the member bytes parsed by hand, not with NumPy's own decode."""
    from truestar.interop import safeload
    z = str(tmp_path / "a.npz")
    np.savez(z, x=np.arange(4.0))
    real = np.load

    class Shifted:
        def __init__(self, inner):
            self.inner, self.files = inner, inner.files

        def __getitem__(self, k):
            return self.inner[k] + 1.0            # every value off: a decoder bug

    monkeypatch.setattr(safeload.np, "load", lambda *a, **k: Shifted(real(*a, **k)))
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(z)
    assert ei.value.code == "TS1983"


def test_m4_a_planted_bug_reading_the_pickle_childs_file_is_ts1983(tmp_path, monkeypatch):
    from truestar.interop import safeload, safetensors
    p = str(tmp_path / "w.pt")
    torch.save({"a": torch.ones(3)}, p)
    real = safetensors.load_file

    def broken(*a, **k):
        out = real(*a, **k)
        return {n: t + 1 for n, t in out.items()}

    monkeypatch.setattr(safetensors, "load_file", broken)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p, allow_pickle=True)
    assert ei.value.code == "TS1983"


@pytest.mark.parametrize("first", [0x80, 0x28, 0x5D, 0x7D])
def test_a_safetensors_header_length_starting_like_a_pickle_is_still_safetensors(tmp_path, first):
    """A valid file written by hand whose 8 byte header length starts with a pickle opcode byte
    (0x80 PROTO, "(" MARK, "]" EMPTY_LIST, "}" EMPTY_DICT): the JSON header is padded with spaces,
    which the format allows, to exactly that length."""
    import json as _json

    from truestar.interop import safeload
    head = _json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    n = len(head)
    n += (first - n) % 256
    p = str(tmp_path / "w.safetensors")
    with open(p, "wb") as f:
        f.write(n.to_bytes(8, "little") + head.ljust(n, b" ") + torch.ones(1).numpy().tobytes())
    assert open(p, "rb").read(1)[0] == first
    assert safeload.sniff(p) == "safetensors"
    assert torch.equal(safeload.load_tensors(p)["a"], torch.ones(1))


def test_r3_every_valid_file_of_a_metadata_sweep_is_safetensors(tmp_path):
    """Reviewer round 3: 300 valid files whose header lengths cover every low byte; none may be taken
    for a pickle, with or without --allow-pickle."""
    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    firsts = set()
    for extra in range(300):
        p = str(tmp_path / f"s{extra}.safetensors")
        save_file({"a": torch.full((2,), float(extra))}, p, metadata={"p": "x" * extra})
        firsts.add(open(p, "rb").read(1)[0])
        assert safeload.sniff(p) == "safetensors", (extra, open(p, "rb").read(9))
        assert float(safeload.load_tensors(p, allow_pickle=True)["a"][0]) == float(extra)
    assert {0x80, 0x28} <= firsts


def test_r3_load_structured_refuses_metadata_that_does_not_cover_the_file(tmp_path):
    import json as _json

    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    p = str(tmp_path / "x.safetensors")
    save_file({"0": torch.ones(1), "1": torch.zeros(1)},
              p, metadata={"truestar.structure": _json.dumps(["l", [["t", "0"]]])})
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_structured(p)
    assert ei.value.code == "TS1984" and "not referenced: 1" in str(ei.value)
    save_file({"0": torch.ones(1)}, p, metadata={"truestar.structure": _json.dumps(["l", [["t", "9"]]])})
    with pytest.raises(safeload.SafeLoadError):
        safeload.load_structured(p)


def test_r3_prefixcheck_reads_save_structured_dumps(tmp_path):
    from truestar import prefixcheck as PC
    from truestar.interop import safeload
    a = torch.randn(1, 3, 8)
    dump = {"logits": a, "layers": {"model.norm": torch.ones(3), "0": torch.zeros(2)}}
    safeload.save_structured(dump, str(tmp_path / "f.safetensors"))
    safeload.save_structured(dump, str(tmp_path / "c.safetensors"))
    assert PC.check_files(str(tmp_path / "f.safetensors"), str(tmp_path / "c.safetensors")).bitwise


# --------------------------------------------------------------------------- review 03 round 4 LOWs


@pytest.mark.parametrize("proto", [0, 1])
def test_l_old_protocol_pickles_starting_with_global_are_ts1980(tmp_path, proto):
    import pickle

    from truestar.interop import safeload
    p = str(tmp_path / "old.pkl")
    with open(p, "wb") as f:
        pickle.dump(_Boom(str(tmp_path / "never")), f, protocol=proto)   # GLOBAL first (no MARK)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p)
    assert ei.value.code == "TS1980"
    assert not (tmp_path / "never").exists()


def test_l_a_truncated_safetensors_is_ts1984_not_a_pickle(tmp_path):
    import json as _json

    from truestar.interop import safeload
    head = _json.dumps({"a": {"dtype": "F32", "shape": [1000], "data_offsets": [0, 4000]}}).encode()
    n = len(head) + (0x80 - len(head)) % 256
    p = str(tmp_path / "cut.safetensors")
    with open(p, "wb") as f:
        f.write(n.to_bytes(8, "little") + head.ljust(n, b" ") + b"\0" * 12)   # data cut short
    assert open(p, "rb").read(1)[0] == 0x80
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p, allow_pickle=True)
    assert ei.value.code == "TS1984" and "not a pickle" in str(ei.value)


@pytest.mark.parametrize("structure", ["{not json", '["d", 5]', "deep"])
def test_l_broken_structures_are_ts1984(tmp_path, structure):
    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    if structure == "deep":
        s = '["t", "0"]'
        for _ in range(5000):
            s = '["l", [' + s + "]]"
        structure = s
    p = str(tmp_path / "s.safetensors")
    save_file({"0": torch.ones(1)}, p, metadata={"truestar.structure": structure})
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_structured(p)
    assert ei.value.code == "TS1984"


def test_l_convert_keeps_the_nested_structure(tmp_path):
    from truestar.interop import safeload
    obj = {"out.logits": torch.ones(2), "pair": (torch.zeros(1), [torch.ones(3)])}
    src = str(tmp_path / "nested.pt")
    torch.save(obj, src)
    dst = str(tmp_path / "nested.safetensors")
    safeload.convert(src, dst, allow_pickle=True)
    back = safeload.load_structured(dst)
    assert set(back) == {"out.logits", "pair"} and isinstance(back["pair"], tuple)
    assert isinstance(back["pair"][1], list) and torch.equal(back["pair"][1][0], torch.ones(3))
    s2 = str(tmp_path / "s2.safetensors")
    safeload.save_structured(obj, s2)
    d2 = str(tmp_path / "d2.safetensors")
    safeload.convert(s2, d2)
    assert isinstance(safeload.load_structured(d2)["pair"], tuple)


def test_l_npz_errors_are_ts_codes_and_big_endian_loads(tmp_path):
    from truestar.interop import safeload
    be = str(tmp_path / "be.npz")
    np.savez(be, x=np.arange(4.0).astype(">f8"))
    t = safeload.load_tensors(be)
    assert torch.equal(t["x"], torch.arange(4.0, dtype=torch.float64)) and t.check.skipped == ["x"]
    obj = str(tmp_path / "obj.npy")
    np.save(obj, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(obj)
    assert ei.value.code == "TS1980"
    cut = str(tmp_path / "cut.npy")
    np.save(cut, np.arange(100.0))
    data = open(cut, "rb").read()
    open(cut, "wb").write(data[:-40])
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(cut)
    assert ei.value.code == "TS1984"


@pytest.mark.parametrize("dtype", ["F8_E4M3", "F8_E5M2"])
def test_l_from_pretrained_refuses_fp8_nan_weights(tmp_path, dtype):
    from truestar import models
    tdt = torch.float8_e4m3fn if dtype == "F8_E4M3" else torch.float8_e5m2
    w = _llama_folder(str(tmp_path / "m"))
    fp8 = {k: v.to(tdt) for k, v in w.items()}
    lm = None
    _llama_folder(str(tmp_path / "m"), fp8)
    lm = models.from_pretrained(str(tmp_path / "m"))        # finite FP8 weights load, every tensor checked
    assert lm.info.load_check["checked"] == 12 and lm.info.load_check["nonfinite"] == []
    bad = fp8["model.layers.0.mlp.up_proj.weight"].clone()
    bad.view(torch.uint8)[0, 0] = 0x7F                       # NaN in both FP8 formats
    _llama_folder(str(tmp_path / "m"), {**fp8, "model.layers.0.mlp.up_proj.weight": bad})
    with pytest.raises(Exception) as ei:
        models.from_pretrained(str(tmp_path / "m"))
    assert getattr(ei.value, "code", None) == "TS1982" and "up_proj" in str(ei.value)



# --------------------------------------------------------------------------- review 03 lows round 2


def test_l2_convert_validates_the_structure_before_writing(tmp_path):
    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    src = str(tmp_path / "s.safetensors")
    save_file({"0": torch.ones(1), "1": torch.zeros(1)}, src,
              metadata={"truestar.structure": '["l", [["t", "0"]]]'})      # tensor "1" unreferenced
    dst = str(tmp_path / "d.safetensors")
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.convert(src, dst)
    assert ei.value.code == "TS1984" and not os.path.exists(dst)


def test_l2_a_pickle_the_restricted_unpickler_refuses_is_ts1980(tmp_path):
    import pickle

    from truestar.interop import safeload
    p = str(tmp_path / "evil.pt")
    with open(p, "wb") as f:
        pickle.dump({"w": _Boom(str(tmp_path / "pwned"))}, f, protocol=4)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p, allow_pickle=True)
    assert ei.value.code == "TS1980" and not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("text", [b"(hello, this is a text note)\n", b"(1, 2, 3)\n", b"]not a list\n",
                                  b"}{ json? no\n", b"cfoo bar baz\n"])
def test_l2_a_text_file_starting_with_an_opcode_byte_is_not_a_pickle(tmp_path, text):
    from truestar.interop import safeload
    p = str(tmp_path / "note.txt")
    with open(p, "wb") as f:
        f.write(text)
    assert safeload.sniff(p) == "unknown"
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p)
    assert ei.value.code == "TS1984"


@pytest.mark.parametrize("proto", [0, 1, 2, 3, 4, 5])
def test_l2_real_pickles_of_every_protocol_are_still_pickles(tmp_path, proto):
    import pickle

    from truestar.interop import safeload
    p = str(tmp_path / "x.pkl")
    with open(p, "wb") as f:
        pickle.dump({"a": [1, 2, 3], "b": ("x", 2.5)}, f, protocol=proto)
    assert safeload.sniff(p) == "pickle"



# --------------------------------------------------------------------------- final LOW round


@pytest.mark.parametrize("head", [b"\x80\x01\x00\x00\x00", b"\x80\x01\x00\x00\x00\x00\x00\x00{\"a",
                                  b"\x80\x02\x00\x00\x00\x00\x00\x00"])
def test_l3_a_tiny_truncated_safetensors_is_ts1984_not_a_pickle(tmp_path, head):
    from truestar.interop import safeload
    p = str(tmp_path / "cut.safetensors")
    with open(p, "wb") as f:
        f.write(head)
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p, allow_pickle=True)
    assert ei.value.code == "TS1984"


def test_l3_a_truncated_legacy_pt_is_named_truncated_and_ts1980(tmp_path):
    from truestar.interop import safeload
    full = str(tmp_path / "full.pt")
    torch.save({"w": torch.randn(64)}, full, _use_new_zipfile_serialization=False)
    data = open(full, "rb").read()
    cut = str(tmp_path / "cut.pt")
    with open(cut, "wb") as f:
        f.write(data[:6])                       # inside the first pickle
    for allow in (False, True):
        with pytest.raises(safeload.SafeLoadError) as ei:
            safeload.load_tensors(cut, allow_pickle=allow)
        assert ei.value.code == "TS1980" and "truncated or corrupt" in str(ei.value), (allow, str(ei.value))


def test_l3_every_pickle_refusal_is_ts1980(tmp_path):
    from truestar.interop import safeload
    p = str(tmp_path / "ints.pt")
    torch.save({"a": 1, "b": torch.ones(1)}, p)          # a pickle that holds something other than tensors
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p, allow_pickle=True)
    assert ei.value.code == "TS1980" and "other than tensors" in str(ei.value)
