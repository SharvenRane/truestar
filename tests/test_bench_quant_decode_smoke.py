"""Smoke run of scripts/bench_quant_decode.py (EFFICIENCY_RULES rule 30: before a long locked job) on tiny
GPTQ 4 bit, GPTQ 8 bit and EXL2 folders built in the test: the driver, one worker process per side,
the float64 reference, the correctness comparison and the summary rows. Times nothing that counts. On
CUDA the Truestar side runs the compiled float16 model; on the CPU the float64 reference interpreter.
Sides whose runtime is not installed here (gptqmodel, exllamav2 live in the bench pass's side venv)
must come back as rows marked unavailable with a reason, never as a crash or a missing row."""
import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _exl2_folder(root):
    import test_quant_breadth as QB
    fw = QB._float_weights(6)
    plans = [((8, 32), (4, 96)), ((3, 128),), ((6, 64), (2, 64))]
    i = 0
    for name in list(fw):
        mod = name[: -len(".weight")]
        if mod.split("layers.")[-1].split(".", 1)[-1] not in QB.LINEARS:
            continue
        N, K = fw.pop(name).shape
        plan = plans[i % 3] if K == 128 else tuple((b, 2 * r) for b, r in plans[i % 3])
        i += 1
        t, _ = QB._exl2_case(K, N, plan, seed=i)
        for k, v in t.items():
            fw[f"{mod}.{k}"] = v
    # a quantized head as exllamav2 writes one (head_bits), and no quantization_config, as older conversions
    V, D = fw["lm_head.weight"].shape
    t, _ = QB._exl2_case(D, V, ((6, D),), seed=99)
    del fw["lm_head.weight"]
    for k, v in t.items():
        fw[f"lm_head.{k}"] = v
    return QB._write(os.path.join(root, "exl2"), fw)


def _product_refusal(r):
    """A Truestar row whose run stopped on one of Truestar's own checks: the first call float64 check
    (ProgramMismatchError; 12-02 G14: the tiny random EXL2 model's B = 1 decode, at the rotary cat) or
    the float64 verifier's memory guard (TS1650 on the 8 GB G14 laptop). The harness reports those as
    error rows, which is its job; they are product findings, printed here, not harness failures."""
    e = r.get("error") or ""
    if "ProgramMismatchError" in e or "TS1650" in e:
        print("TRUESTAR CHECK FIRED:", r.get("format"), r.get("model"), r.get("B"), e[:400])
        return True
    return False


def _folders(root):
    import test_quant_breadth as QB
    import test_quant_native as QN
    g4, _, _ = QN.gptq_folder(os.path.join(root, "g4"), act_order=True)
    g8, _ = QB._quant_folder(os.path.join(root, "g8"), "gptq8")
    return {"gptq4": g4, "gptq8": g8, "exl2": _exl2_folder(root)}


@pytest.mark.parametrize("fmt", ["gptq4", "gptq8", "exl2"])
def test_bench_quant_decode_setup_path(tmp_path, fmt, capsys):
    pytest.importorskip("safetensors", reason="the safetensors package (truestar[serving]) is not installed")
    import bench_quant_decode as B
    folder = _folders(str(tmp_path))[fmt]
    out = tmp_path / f"{fmt}.json"
    B.main(["--model", folder, "--smoke", "--device", DEV, "--out", str(out),
            "--sides", "truestar,hf_dequant,hf_static,gptqmodel,exllamav2"])
    rows = json.loads(out.read_text())["rows"]
    text = capsys.readouterr().out
    by = {(r["side"], r.get("B")) for r in rows}
    for side in ("truestar", "hf_dequant"):
        for B_ in (1, 2):
            r = next(r for r in rows if r["side"] == side and r.get("B") == B_)
            if side == "truestar" and _product_refusal(r):
                continue        # a Truestar check that fired is a reported row (the harness worked)
            assert r["format"] == fmt and r.get("decode_tok_s", 0) > 0 and r["prefill_ms"] > 0, (side, B_, r.get("error"))
            assert r["repeat_bitwise"] is True, r
            c = r["correctness"]
            # every row of the batch is compared. float16 sides against float64: tolerance only (tiny
            # random models have near ties, so their greedy tokens may differ: valid is not required on CUDA).
            # On the CPU both sides hold float32 weights (the test's float64 norms rounded once), about 1e-6,
            # and every row's tokens must equal float64's
            assert c["rows"] == B_ and c["logits_rel_l2_max_row"] < (2e-2 if DEV == "cuda" else 1e-5), (side, c)
            if DEV == "cpu":
                assert c["valid"] and r["valid"], (side, c)
    ts = next(r for r in rows if r["side"] == "truestar" and r.get("B") == 1)
    if DEV == "cuda" and not _product_refusal(ts):
        assert ts["correctness"]["verdict_a_layer_checks"] >= 1 and ts["correctness"]["verdict_a_all_ok"], ts
        assert ts["peak_mib"] and ts["weights_mib"], ts
    for side in ("hf_static", "gptqmodel", "exllamav2"):
        # not installed in the test venv: one row with the reason (in the side venv they run)
        r = [r for r in rows if r["side"] == side]
        assert r and ("unavailable" in r[0] or "decode_tok_s" in r[0]), r
    s = [r for r in rows if r["side"] == "SUMMARY"]
    assert len(s) == 2 and all(r["verdict"].startswith(("PROVISIONAL ", "INVALID", "NOT MEASURED")) for r in s), s
    for r in s:
        # every verdict names what was missing; the best other side is a valid one
        assert any("Marlin" in m for m in r["missing_backends"]), r
        if r.get("best_other"):
            assert next(x for x in rows if x["side"] == r["best_other"] and x.get("B") == r["B"])["valid"], r
    if fmt == "exl2":
        assert os.path.exists(os.path.join(folder + ".tsview", "model.safetensors"))
        assert ("hf_dequant", 1) in by


# ----------------------------------------------------------------------------- real checkpoints (opt in)
# QB_MODELS=<folder> runs the harness on the public checkpoints of tools/quantbench_setup.sh (fetched into
# that folder when missing, about 2.7 GB); QB_SIDE_PYTHON=<python of the side venv> adds gptqmodel and
# exllamav2 (venv:<name> means ~/.venvs/<name>). Off by default (downloads); the G14 smoke of 12-02 sets both:
# G14_ENV="QB_MODELS=~/dev/qb_models QB_SIDE_PYTHON=venv:quantside".

REAL = {"tinyllama-gptq4": ("TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ", "main", "gptqmodel,gptqmodel_static"),
        # TheBloke's TinyLlama 8 bit branch stores bfloat16 group scales that are not exact in float16 (TS464 in
        # Truestar's importer, 12-02 G14 smoke); Qwen's own Int8 folder stores float16 scales
        "qwen05b-gptq8": ("Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8", "main", "gptqmodel,gptqmodel_static"),
        "tinyllama-exl2": ("turboderp/TinyLlama-1B-exl2", "4.0bpw", "exllamav2")}


@pytest.mark.skipif(not os.environ.get("QB_MODELS"), reason="opt in: QB_MODELS=<folder> (downloads public checkpoints)")
@pytest.mark.parametrize("name", sorted(REAL))
def test_bench_quant_decode_real_checkpoint(tmp_path, name):
    import bench_quant_decode as B
    repo, rev, theirs = REAL[name]
    folder = os.path.join(os.path.expanduser(os.environ["QB_MODELS"]), name)
    if not os.path.exists(os.path.join(folder, ".complete")):
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=rev, local_dir=folder, allow_patterns=["*.json", "*.safetensors"])
        open(os.path.join(folder, ".complete"), "w").close()
    side_py = os.environ.get("QB_SIDE_PYTHON")
    if side_py and side_py.startswith("venv:"):     # venv:<name> = ~/.venvs/<name> (paths with spaces in G14_ENV)
        side_py = os.path.expanduser(os.path.join("~", ".venvs", side_py[5:], "Scripts", "python.exe"))
    sides = "truestar,hf_dequant,hf_static" + (f",{theirs}" if side_py else "")
    out = tmp_path / f"{name}.json"
    argv = ["--model", folder, "--smoke", "--device", DEV, "--out", str(out), "--sides", sides, "--f64-max-gb", "10"]
    if side_py:
        argv += ["--side-python", side_py]
    B.main(argv)
    rows = json.loads(out.read_text())["rows"]
    for r in rows:
        print(json.dumps(r)[:1500])
    for side in sides.split(","):
        r = next(r for r in rows if r["side"] == side and r.get("B") == 1) if side in ("truestar", "hf_dequant") \
            else next(r for r in rows if r["side"] == side)
        if side == "truestar" and _product_refusal(r):
            continue
        if side in ("truestar", "hf_dequant"):
            assert r.get("decode_tok_s", 0) > 0, r
            print(side, "valid", r["valid"], {k: r["correctness"].get(k) for k in ("top1_rows_equal", "greedy_rows_equal")})
            c = r["correctness"]
            assert "logits_rel_l2_max_row" not in c or c["logits_rel_l2_max_row"] < (5e-2 if DEV == "cuda" else 1e-3), (side, c)
        else:
            # their runtime: either a timed row or an unavailable row that says why (both are reported)
            assert r.get("decode_tok_s", 0) > 0 or r.get("unavailable"), r


def test_compare_gates_every_row_and_step():
    """one differing greedy token in any row, or one differing top 1, makes the side invalid."""
    import bench_quant_decode as B
    g = torch.Generator().manual_seed(0)
    ref = {"logits": torch.randn(8, 50, generator=g, dtype=torch.float64),
           "tokens": torch.randint(0, 50, (8, 6), generator=g)}
    same = {"logits": ref["logits"][:4].float(), "tokens": ref["tokens"][:4].clone()}
    c = B._compare(same, ref)
    assert c["valid"] and c["rows"] == 4
    late = {"logits": same["logits"], "tokens": same["tokens"].clone()}
    late["tokens"][3, 5] += 1
    c = B._compare(late, ref)
    assert not c["valid"] and c["greedy_rows_equal"] == "3/4" and c["first_token_difference_per_row"][3] == 5
    flip = {"logits": same["logits"].clone(), "tokens": same["tokens"]}
    flip["logits"][2, int(ref["logits"][2].argmax())] -= 100
    assert not B._compare(flip, ref)["valid"]


@pytest.mark.skipif(DEV != "cuda", reason="the static cache sides run on CUDA only")
@pytest.mark.parametrize("mode", ["compile", "eager"])
def test_static_cache_greedy_tokens_equal_eager(tmp_path, mode):
    """the static cache baseline (transformers generate, static cache, compiled or eager) decodes the
    same greedy tokens as the eager dynamic cache loop on the same float16 weights, every row, every step,
    run twice."""
    pytest.importorskip("transformers", reason="the static cache baseline is transformers' generate, an optional package")
    pytest.importorskip("safetensors", reason="the safetensors package (truestar[serving]) is not installed")
    import bench_quant_decode as B
    import test_quant_native as QN
    folder, _, _ = QN.gptq_folder(str(tmp_path / "g4"))
    P, steps = 8, 12
    ids = torch.randint(32, 64, (2, P), generator=torch.Generator().manual_seed(3))
    eager = B._HFDequant(folder, "cuda", P + steps + 1)
    static = B._HFStatic(folder, "cuda", P + steps + 1, mode=mode)
    for side in (eager, static):
        side.plan(P, steps, "cuda")
    for b in (1, 2):
        _, _, lg_e, tok_e = B._run(eager, ids, b, steps, "cuda")
        for _ in range(2):
            pre, dec, lg_s, tok_s = B._run(static, ids, b, steps, "cuda")
            assert torch.equal(tok_s, tok_e), (mode, b, static.info, tok_s.tolist(), tok_e.tolist())
            assert float((lg_s - lg_e).norm() / lg_e.norm()) < 1e-2, (mode, b)
            # one generate timed at the first token (no subtraction of a shorter call), recorded in the row
            assert pre > 0 and dec > 0, (pre, dec)
            assert "streamer mark" in static.info["timing"]
            assert static.info["dynamo"] is not None and "frames" in static.info["dynamo"]
    print("static mode used:", static.info.get("static_mode"), "compile error:", static.info.get("compile_error"))
