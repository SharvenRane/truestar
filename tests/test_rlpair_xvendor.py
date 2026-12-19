"""`truestar rlpair --rollout` and `--score`: the sampler on one device, the trainer on another, KL exactly 0.

The CPU tests run both sides on the CPU's policy invariant programs (separate runs through the file)
and check the refusals and the tamper cases. same_bits mode compiles the built in RoPE decoder since
round once cos and sin exist (ROADMAP 05-27a): no op of its programs lacks a round once form; it runs on
the GPU (rollout and score in two processes, KL exactly 0) and is refused on the CPU with TS1330. The
cross vendor pair (NVIDIA and AMD) waits on the Radeon 780M (ROADMAP 04-30, docs/RL_PAIR.md).
"""

import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout

import numpy as np
import pytest
import torch

from truestar import rlpair_xvendor as XV
from truestar.cli import main
from truestar.codes import CODES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL = dict(rows=3, steps=5, dim=64, vocab=300)


def _cli(*args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(list(args))
    return code, buf.getvalue()


@pytest.fixture(scope="module")
def policy_file(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("xv") / "roll.npz")
    XV.rollout(XV.Setup(mode="policy", **SMALL), "cpu", path)
    return path


def _rewrite(src, dst, **changes):
    with np.load(src, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    for k, f in changes.items():
        arrs[k] = f(arrs[k])
    with open(dst, "wb") as fh:
        np.savez_compressed(fh, **arrs)
    return dst


def test_policy_invariant_rollout_scores_bitwise_with_kl_exactly_zero(policy_file):
    rep = XV.score(policy_file, "cpu")
    assert rep.tokens == 15
    assert rep.logits_equal == 15 and rep.logprobs_equal == 15
    assert rep.kl_max == 0.0 and rep.kl_mean == 0.0 and rep.k1 == 0.0 and rep.k3 == 0.0
    assert rep.ratio_min == 1.0 and rep.ratio_max == 1.0
    assert rep.exit_code == 0 and rep.codes == []
    assert rep.sampler["vendor"] == "CPU" and rep.trainer["vendor"] == "CPU"


def test_the_file_holds_the_drawn_logits_and_no_pickle(policy_file):
    arrs = XV.load(policy_file)
    meta = arrs["meta"]
    assert meta["format"] == XV.FORMAT and meta["setup"]["mode"] == "policy"
    assert arrs["logits_bits"].shape == (3, 5, 300) and arrs["logits_bits"].dtype == np.int32
    assert meta["logits_dtype"] == "float32"
    with np.load(policy_file, allow_pickle=False) as z:     # readable without pickle
        assert set(z.files) >= {"tokens", "logprobs", "masks"}


def test_one_flipped_logit_bit_is_ts1833_with_a_nonzero_kl(policy_file, tmp_path):
    tok = int(XV.load(policy_file)["tokens"][1, 2])

    def flip(a):
        a = a.copy()
        a[1, 2, tok] ^= 1        # lowest mantissa bit of the drawn token's logit (inside the kept mask)
        return a
    path = _rewrite(policy_file, str(tmp_path / "flip.npz"), logits_bits=flip)
    rep = XV.score(path, "cpu")
    assert rep.logits_equal == 14 and rep.logprobs_equal == 15
    assert rep.kl_max > 0.0
    assert rep.exit_code == 1 and rep.codes == ["TS1833"]


def test_one_changed_logprob_is_named(policy_file, tmp_path):
    def bump(a):
        a = a.copy()
        a[2, 4] = np.nextafter(a[2, 4], 0.0)
        return a
    path = _rewrite(policy_file, str(tmp_path / "lp.npz"), logprobs=bump)
    rep = XV.score(path, "cpu")
    assert rep.logprobs_equal == 14 and rep.exit_code == 1
    assert rep.worst[0]["row"] == 2 and rep.worst[0]["step"] == 4
    assert rep.k1 != 0.0


def test_other_weights_are_refused_ts1831(policy_file, tmp_path):
    def other(m):
        d = json.loads(str(m))
        d["digest"] = "0" * 32
        return np.array(json.dumps(d))
    path = _rewrite(policy_file, str(tmp_path / "w.npz"), meta=other)
    with pytest.raises(XV.RolloutFileError) as ei:
        XV.score(path, "cpu")
    assert ei.value.code == "TS1831"
    code, out = _cli("rlpair", "--score", path, "--device", "cpu", "--format", "agent")
    assert code == 2 and json.loads(out)["codes"] == ["TS1831"]


def test_not_a_rollout_file_is_ts023(tmp_path):
    p = tmp_path / "x.npz"
    np.savez(p, a=np.zeros(3))
    with pytest.raises(XV.RolloutFileError) as ei:
        XV.score(str(p), "cpu")
    assert ei.value.code == "TS023"


def test_cli_both_sides_and_usage_errors(policy_file, tmp_path):
    code, out = _cli("rlpair", "--score", policy_file, "--device", "cpu", "--format", "agent")
    doc = json.loads(out)
    assert code == 0 and doc["command"] == "rlpair" and doc["role"] == "trainer"
    assert doc["kl_max"] == 0.0 and doc["logprobs_bitwise_equal"] == doc["tokens"] == 15
    code, out = _cli("rlpair", "--rollout", "a.npz", "--score", "b.npz", "--format", "agent")
    assert code == 2 and json.loads(out)["codes"] == ["TS199"]
    code, out = _cli("rlpair", "--format", "agent")
    assert code == 2 and json.loads(out)["codes"] == ["TS199"]
    code, out = _cli("rlpair", "pair.py", "--score", policy_file, "--format", "agent")
    assert code == 2


def test_setup_refuses_bad_numbers():
    for bad in (dict(dtype="float64"), dict(mode="fast"), dict(rows=0), dict(dim=96)):
        with pytest.raises(XV.RolloutFileError) as ei:
            XV.Setup(**bad).validate()
        assert ei.value.code == "TS023"


def test_ts1833_is_registered():
    assert CODES["TS1833"][1] == "onpolicy_cross_device_mismatch"


def _side(*args):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-m", "truestar", "rlpair", *args], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=1800)
    return r.returncode, r.stdout, r.stderr


def test_same_bits_compiles_the_rope_decoder_and_refuses_the_cpu(policy_file, tmp_path, monkeypatch):
    """Round once cos and sin (05-27a): the built in RoPE decoder's train and step programs have no op
    without a round once form, so same_bits no longer refuses it with TS1092. same_bits runs through
    Triton on GPUs, so the CPU refuses it with TS1330 on both sides, before any kernel is compiled and
    before the rollout file is written. (Before 05-27a: TS1092 naming cos and sin.)"""
    model, _ = XV.build_policy(XV.Setup(**SMALL))
    assert XV.same_bits_blockers(model) == {}
    XV.refuse_same_bits(model)               # no longer raises

    def no_compile(*a, **k):
        raise AssertionError("same_bits reached the compiler")
    import truestar.compiler as C
    monkeypatch.setattr(C, "CompiledExecutor", no_compile)
    path = tmp_path / "sb.npz"
    with pytest.raises(XV.RolloutFileError) as ei:
        XV.rollout(XV.Setup(mode="same_bits", **SMALL), "cpu", str(path))
    assert ei.value.code == "TS1330" and not path.exists()
    assert "--mode policy" in str(ei.value)
    meta = json.loads(str(np.load(policy_file, allow_pickle=False)["meta"]))
    meta["setup"]["mode"] = "same_bits"
    sb = _rewrite(policy_file, str(tmp_path / "sb_score.npz"), meta=lambda _: np.array(json.dumps(meta)))
    with pytest.raises(XV.RolloutFileError) as ei:
        XV.score(sb, "cpu")
    assert ei.value.code == "TS1330"
    assert XV.Setup().mode == "policy"


def test_same_bits_still_refuses_an_op_without_a_round_once_form(monkeypatch):
    """The TS1092 refusal stays for any op round once math does not cover (here: a blocker list
    patched in), naming the op and pointing to --mode policy."""
    monkeypatch.setattr(XV, "same_bits_blockers",
                        lambda model: {"step": [{"op": "atan", "value": "v7", "source": ""}]})
    with pytest.raises(XV.RolloutFileError) as ei:
        XV.refuse_same_bits(None)
    assert ei.value.code == "TS1092" and "atan" in str(ei.value) and "--mode policy" in str(ei.value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_gpu_same_bits_rope_decoder_rollout_scores_bitwise_in_two_processes(tmp_path, dtype):
    """same_bits on the GPU: the RoPE decoder (round once cos and sin) samples in one process and is
    scored in another with every logit and logprob bitwise equal, KL exactly 0 (exit 0)."""
    path = tmp_path / f"roll_{dtype}.npz"
    code, out, err = _side("--rollout", str(path), "--device", "cuda", "--mode", "same_bits", "--dtype", dtype,
                           "--rows", "4", "--steps", "12", "--format", "agent")
    assert code == 0 and path.exists(), (out[-2000:], err[-3000:])
    code, out, err = _side("--score", str(path), "--device", "cuda", "--format", "agent")
    doc = json.loads(out)
    print(f"ROW xvendor rlpair same_bits RoPE {dtype} {doc['trainer'].get('gpu')}: "
          f"{doc['logits_bitwise_equal']}/{doc['tokens']} kl_max {doc['kl_max']}")
    assert code == 0 and doc["kl_max"] == 0.0 and doc["logits_bitwise_equal"] == doc["tokens"], err[-3000:]


_NOROPE = r"""
import hashlib, json, sys
import torch
from truestar import ir
from truestar.compiler import CompiledExecutor
from truestar.dayone import models
from truestar.fingerprint.models import portable_init, portable_normal
from truestar.rlpair_xvendor import round_once_blockers
dtype = sys.argv[1]
name, model, shape = next((m[0], m[1], m[2]) for m in models() if m[0] == "transformer")
portable_init(model, 101)
x = portable_normal(0, 11, (8,) + tuple(shape[1:]))
prog = ir.import_module(model.float().eval(), (x,))
cp = CompiledExecutor("cuda", dtype, policy_invariant=True, same_bits=True).prepare(prog)
y, y2 = cp([x.cuda()])[0], cp([x.cuda()])[0]
sha = hashlib.sha256(y.detach().contiguous().cpu().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
print(json.dumps({"blockers": round_once_blockers(prog), "sha": sha, "run_to_run": bool(torch.equal(y, y2)),
                  "gpu": torch.cuda.get_device_name(0)}))
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_gpu_same_bits_runs_a_model_without_rope_in_two_processes(dtype):
    """The rlpair policy is always a RoPE decoder, so rlpair has no GPU path without RoPE. The nearest
    one: the day one causal transformer (no RoPE) has no round once blocker, and the executor rlpair's
    same_bits mode uses, CompiledExecutor(policy_invariant=True, same_bits=True), compiles it on the GPU
    and gives the same output bits in two processes."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    docs = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-c", _NOROPE, dtype], cwd=ROOT, env=env, capture_output=True,
                           text=True, timeout=1800)
        assert r.returncode == 0, r.stderr[-3000:]
        docs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    print(f"ROW same_bits no RoPE transformer {dtype} {docs[0]['gpu']}: sha {docs[0]['sha']} {docs[1]['sha']}")
    assert docs[0]["blockers"] == [] and docs[0]["run_to_run"] and docs[1]["run_to_run"]
    assert docs[0]["sha"] == docs[1]["sha"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_rollout_scored_on_the_cpu_names_the_gap(tmp_path):
    """A GPU sampler scored by a CPU trainer in policy mode: other programs, so a mismatch must be
    reported (TS1833) rather than passed; the KL is measured, not assumed."""
    path = str(tmp_path / "g.npz")
    XV.rollout(XV.Setup(mode="policy", **SMALL), "cuda", path)
    rep = XV.score(path, "cpu")
    print(f"ROW xvendor rlpair policy cuda->cpu logits {rep.logits_equal}/{rep.tokens} kl_max {rep.kl_max!r}")
    assert rep.exit_code == (0 if rep.bitwise and rep.kl_max == 0.0 else 1)
