"""0.5 row 05-24, safe loading defaults (audit TL-18): safetensors first wherever both formats sit side by
side, pickle refused by default with TS1980 and a fix that names the opt in, the opt in works, and a
changed file is caught after the load (TS1983 for a value the load changed, TS1985 for a file changed
after Truestar wrote it). Covers from_pretrained (the Hugging Face import path), the spike watch run
folder that `truestar replay` reads (TL-18), firstdiff dumps and the structured save with plain values."""

import json
import os
import pickle
import shutil
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src") + os.pathsep + HERE, CUDA_VISIBLE_DEVICES="-1",
           PYTHONIOENCODING="utf-8")

V, D, I, H, KV = 64, 16, 32, 2, 1


class _Boom:
    """A pickle payload that would create a marker file when unpickled without restrictions."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _hostile(path, marker):
    with open(path, "wb") as f:
        pickle.dump({"w": _Boom(marker)}, f)


def _weights():
    g = torch.Generator().manual_seed(0)

    def rnd(*s):
        return torch.randn(*s, generator=g) * 0.2

    HD = D // H
    a, m = "model.layers.0.self_attn.", "model.layers.0.mlp."
    return {"model.embed_tokens.weight": rnd(V, D), "model.norm.weight": 1 + rnd(D), "lm_head.weight": rnd(V, D),
            "model.layers.0.input_layernorm.weight": 1 + rnd(D),
            "model.layers.0.post_attention_layernorm.weight": 1 + rnd(D),
            a + "q_proj.weight": rnd(H * HD, D), a + "k_proj.weight": rnd(KV * HD, D),
            a + "v_proj.weight": rnd(KV * HD, D), a + "o_proj.weight": rnd(D, H * HD),
            m + "gate_proj.weight": rnd(I, D), m + "up_proj.weight": rnd(I, D), m + "down_proj.weight": rnd(D, I)}


def _config(folder):
    os.makedirs(folder, exist_ok=True)
    cfg = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I,
           "num_hidden_layers": 1, "num_attention_heads": H, "num_key_value_heads": KV, "rms_norm_eps": 1e-6,
           "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False, "max_position_embeddings": 64}
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)


IDS = torch.tensor([[1, 5, 9, 2, 7]])


# --------------------------------------------------------------------------- TS1980's fix names the opt in


def test_ts1980_fix_text_names_the_opt_in():
    from truestar.code_fixes import FIXES
    from truestar.codes import CODES
    fix = FIXES["TS1980"]
    assert "`allow_pickle=True`" in fix and "`--allow-pickle`" in fix and "convert-weights" in fix
    assert CODES["TS1980"][1] == "pickle_refused" and CODES["TS1985"][1] == "loaded_file_changed"
    assert "TS1985" in FIXES


# --------------------------------------------------------------------------- from_pretrained (HF import path)


def test_from_pretrained_prefers_safetensors_when_both_exist(tmp_path):
    """A folder with model.safetensors and a pytorch_model.bin: the safetensors weights are read, the
    pickle is never opened, even with the opt in."""
    from truestar import models
    from truestar.interop.safetensors import save_file
    folder = str(tmp_path / "m")
    _config(folder)
    w = _weights()
    save_file(w, os.path.join(folder, "model.safetensors"))
    marker = str(tmp_path / "pwned")
    _hostile(os.path.join(folder, "pytorch_model.bin"), marker)
    for opt_in in (False, True):
        lm = models.from_pretrained(folder, dtype="f32", allow_pickle=opt_in)
        files = lm.info.load_check["files"]
        assert list(files) == [os.path.join(folder, "model.safetensors")], files
        assert lm.info.load_check["checked"] == len(w)
    assert not os.path.exists(marker)


def test_from_pretrained_pickle_only_refused_by_default_and_the_opt_in_works(tmp_path):
    from truestar import models
    from truestar.interop.safetensors import save_file
    w = _weights()
    st, pk = str(tmp_path / "st"), str(tmp_path / "pk")
    _config(st)
    _config(pk)
    save_file(w, os.path.join(st, "model.safetensors"))
    torch.save(w, os.path.join(pk, "pytorch_model.bin"))
    with pytest.raises(models.ModelLoadError) as ei:
        models.from_pretrained(pk)
    assert ei.value.code == "TS1980" and "allow_pickle=True" in str(ei.value)
    ref = models.from_pretrained(st, dtype="f32")
    lm = models.from_pretrained(pk, dtype="f32", allow_pickle=True)
    assert torch.equal(lm(IDS), ref(IDS))                       # the same weights, the same bits
    chk = lm.info.load_check
    bin_path = os.path.join(pk, "pytorch_model.bin")
    assert list(chk["files"]) == [bin_path] and len(chk["files"][bin_path]) == 64
    assert chk["checked"] == len(w) and chk["values"] == sum(t.numel() for t in w.values())


def test_from_pretrained_opt_in_reads_a_sharded_pickle_index(tmp_path):
    from truestar import models
    w = _weights()
    pk = str(tmp_path / "pk")
    _config(pk)
    names = sorted(w)
    half = {"pytorch_model-00001-of-00002.bin": names[:6], "pytorch_model-00002-of-00002.bin": names[6:]}
    for fname, keys in half.items():
        torch.save({k: w[k] for k in keys}, os.path.join(pk, fname))
    with open(os.path.join(pk, "pytorch_model.bin.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {k: fname for fname, keys in half.items() for k in keys}}, f)
    with pytest.raises(models.ModelLoadError) as ei:
        models.from_pretrained(pk)
    assert ei.value.code == "TS1980"
    lm = models.from_pretrained(pk, dtype="f32", allow_pickle=True)
    assert len(lm.info.load_check["files"]) == 2 and lm.info.tensors == len(w)


def test_from_pretrained_opt_in_still_refuses_a_hostile_pickle(tmp_path):
    from truestar import models
    from truestar.interop import safeload
    pk = str(tmp_path / "pk")
    _config(pk)
    marker = str(tmp_path / "pwned")
    _hostile(os.path.join(pk, "pytorch_model.bin"), marker)
    with pytest.raises(safeload.SafeLoadError) as ei:
        models.from_pretrained(pk, allow_pickle=True)
    assert ei.value.code == "TS1980" and not os.path.exists(marker)


def test_from_pretrained_opt_in_refuses_nan_weights(tmp_path):
    from truestar import models
    from truestar.interop import safeload
    w = _weights()
    w["model.norm.weight"][3] = float("nan")
    pk = str(tmp_path / "pk")
    _config(pk)
    torch.save(w, os.path.join(pk, "pytorch_model.bin"))
    with pytest.raises(safeload.SafeLoadError) as ei:
        models.from_pretrained(pk, allow_pickle=True)
    assert ei.value.code == "TS1982" and "model.norm.weight" in str(ei.value)


# --------------------------------------------------------------------------- structures with plain values


def test_an_optimizer_state_dict_round_trips_through_safetensors(tmp_path):
    from truestar.interop import safeload
    net = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, betas=(0.9, 0.99))
    net(torch.ones(4, 3)).sum().backward()
    opt.step()
    sd = opt.state_dict()
    p = str(tmp_path / "opt.safetensors")
    with pytest.raises(TypeError):
        safeload.save_structured(sd, p)                  # plain values only with scalars=True
    safeload.save_structured(sd, p, scalars=True)
    back = safeload.load_structured(p)
    assert back["param_groups"][0]["betas"] == (0.9, 0.99) and back["param_groups"][0]["params"] == [0, 1]
    assert set(back["state"]) == {0, 1} and torch.equal(back["state"][0]["exp_avg"], sd["state"][0]["exp_avg"])
    opt2 = torch.optim.Adam(torch.nn.Linear(3, 2).parameters())
    opt2.load_state_dict(back)                           # torch accepts it as it is


def test_expect_sha256_refuses_a_file_changed_after_it_was_written(tmp_path):
    from truestar.interop import safeload
    from truestar.interop.safetensors import save_file
    p = str(tmp_path / "w.safetensors")
    save_file({"a": torch.arange(8.0)}, p)
    import hashlib
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert torch.equal(safeload.load_tensors(p, expect_sha256=sha)["a"], torch.arange(8.0))
    raw = bytearray(open(p, "rb").read())
    raw[-4] ^= 0x01                                       # one bit of the last value
    open(p, "wb").write(bytes(raw))
    safeload.load_tensors(p)                              # a finite value: the bytes alone cannot tell
    with pytest.raises(safeload.SafeLoadError) as ei:
        safeload.load_tensors(p, expect_sha256=sha)
    assert ei.value.code == "TS1985" and sha in str(ei.value)


# --------------------------------------------------------------------------- spike watch and replay (TL-18)


@pytest.fixture(scope="module")
def numerics_run(tmp_path_factory):
    import spike_models as SM
    d = str(tmp_path_factory.mktemp("numerics"))
    SM.run(d, "numerics")
    return d


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def _to_legacy_pickle(d):
    """Rewrite a run folder as 0.4 wrote it: every checkpoint and batch a .pt pickle, no sha256.jsonl."""
    from truestar.interop import safeload
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith(".safetensors"):
                p = os.path.join(root, f)
                obj = safeload.load_structured(p)
                torch.save(obj, p[: -len(".safetensors")] + ".pt")
                os.remove(p)
    os.remove(os.path.join(d, "sha256.jsonl"))


def test_the_watch_writes_safetensors_and_records_every_sha(numerics_run):
    import hashlib
    names = [os.path.relpath(os.path.join(r, f), numerics_run).replace(os.sep, "/")
             for r, _, fs in os.walk(numerics_run) for f in fs]
    assert not [n for n in names if n.endswith(".pt")], names
    recs = [json.loads(line) for line in open(os.path.join(numerics_run, "sha256.jsonl"), encoding="utf-8")]
    stored = {n for n in names if n.endswith(".safetensors")}
    assert {r["file"] for r in recs} == stored and {"ckpt_0.safetensors", "batches/45.safetensors"} <= stored
    for r in recs:
        with open(os.path.join(numerics_run, *r["file"].split("/")), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == r["sha256"]


def test_replay_refuses_a_pickle_run_unless_opted_in(numerics_run, tmp_path):
    from truestar.interop.safeload import SafeLoadError
    from truestar.spikes import replay
    want = replay(numerics_run, 45)
    d = _copy(numerics_run, str(tmp_path / "legacy"))
    _to_legacy_pickle(d)
    with pytest.raises(SafeLoadError) as ei:
        replay(d, 45)
    assert ei.value.code == "TS1980" and ".pt" in str(ei.value)
    got = replay(d, 45, allow_pickle=True)
    assert (got.verdict, got.code, got.checkpoint) == (want.verdict, want.code, want.checkpoint) == ("numerics", "TS692", 40)
    assert got.lowp == want.lowp                              # the same bits through either format
    p = subprocess.run([sys.executable, "-m", "truestar", "replay", d, "--step", "45", "--format", "agent"],
                       capture_output=True, text=True, env=ENV, encoding="utf-8", errors="replace", timeout=300)
    assert p.returncode == 2 and json.loads(p.stdout)["issues"][0]["code"] == "TS1980", p.stdout + p.stderr
    p = subprocess.run([sys.executable, "-m", "truestar", "replay", d, "--step", "45", "--allow-pickle"],
                       capture_output=True, text=True, env=ENV, encoding="utf-8", errors="replace", timeout=300)
    assert p.returncode == 1 and "[TS692]" in p.stdout, p.stdout + p.stderr


def test_replay_prefers_safetensors_when_both_exist(numerics_run, tmp_path):
    from truestar.spikes import replay
    d = _copy(numerics_run, str(tmp_path / "both"))
    marker = str(tmp_path / "pwned")
    _hostile(os.path.join(d, "ckpt_40.pt"), marker)
    for n in range(40, 46):
        _hostile(os.path.join(d, "batches", f"{n}.pt"), marker)
    for opt_in in (False, True):
        rep = replay(d, 45, allow_pickle=opt_in)
        assert rep.verdict == "numerics" and rep.checkpoint == 40
    assert not os.path.exists(marker)


def test_replay_catches_a_tampered_checkpoint(numerics_run, tmp_path):
    """Weights changed after the watch wrote them are TS1985 (the recorded sha256); a load that changes a
    value (a planted reader bug) is TS1983 (the float64 check against the file's own bytes)."""
    from truestar.interop import safeload
    from truestar.spikes import replay
    d = _copy(numerics_run, str(tmp_path / "tampered"))
    p = os.path.join(d, "ckpt_40.safetensors")
    raw = bytearray(open(p, "rb").read())
    raw[-3] ^= 0x10                                        # a finite weight, nudged
    open(p, "wb").write(bytes(raw))
    with pytest.raises(safeload.SafeLoadError) as ei:
        replay(d, 45)
    assert ei.value.code == "TS1985" and "ckpt_40.safetensors" in str(ei.value)


def test_replay_catches_a_load_that_changes_a_value(numerics_run, monkeypatch):
    from truestar.interop import safeload
    from truestar.interop import safetensors as st
    from truestar.spikes import replay
    real = st.load_file

    def planted(path, *a, **k):
        out = real(path, *a, **k)
        if os.path.basename(path) == "ckpt_40.safetensors":
            name = next(n for n, t in out.items() if t.is_floating_point() and t.numel() > 1)
            out[name] = out[name].clone()
            out[name].view(-1)[0] = torch.nextafter(out[name].view(-1)[0], torch.tensor(float("inf"),
                                                                                         dtype=out[name].dtype))
        return out
    monkeypatch.setattr(st, "load_file", planted)
    with pytest.raises(safeload.SafeLoadError) as ei:
        replay(numerics_run, 45)
    assert ei.value.code == "TS1983"


# --------------------------------------------------------------------------- firstdiff dumps


def test_firstdiff_refuses_pickle_dumps_unless_opted_in(tmp_path):
    from truestar import firstdiff
    from truestar.interop import safeload
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    torch.save({"h": torch.ones(3), "lst": [torch.zeros(2)], "n": 3}, a)
    torch.save(torch.ones(3), b)
    with pytest.raises(safeload.SafeLoadError) as ei:
        firstdiff.load_dump(a)
    assert ei.value.code == "TS1980"
    assert list(firstdiff.load_dump(a, allow_pickle=True)) == ["h", "lst.0"]   # plain values dropped
    assert list(firstdiff.load_dump(b, allow_pickle=True)) == ["output"]       # one tensor saved alone
    marker = str(tmp_path / "pwned")
    _hostile(str(tmp_path / "c.pt"), marker)
    with pytest.raises(safeload.SafeLoadError):
        firstdiff.load_dump(str(tmp_path / "c.pt"), allow_pickle=True)
    assert not os.path.exists(marker)
    p = subprocess.run([sys.executable, "-m", "truestar", "firstdiff", a, a], capture_output=True, text=True,
                       env=ENV, encoding="utf-8", errors="replace", timeout=300)
    assert p.returncode == 2 and "TS1980" in p.stderr, p.stdout + p.stderr
    p = subprocess.run([sys.executable, "-m", "truestar", "firstdiff", a, a, "--allow-pickle"],
                       capture_output=True, text=True, env=ENV, encoding="utf-8", errors="replace", timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr


def test_firstdiff_keeps_nan_in_a_safetensors_dump(tmp_path):
    from truestar import firstdiff
    from truestar.interop.safetensors import save_file
    a, b = str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors")
    save_file({"x": torch.tensor([1.0, float("nan")])}, a)
    save_file({"x": torch.tensor([1.0, 2.0])}, b)
    rep = firstdiff.compare_files(a, b)
    assert rep.status != "identical" and rep.first.name == "x"
