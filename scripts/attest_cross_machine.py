"""Two machine attestation and challenge check (docs/ATTEST.md; the GPU rows owed for PLAN_04 item 10).

Machine A records a training run, challenges itself, and signs the report with the journal, the
record (``record.json``) and the step N checkpoint as subjects:

    PYTHONPATH=src python scripts/attest_cross_machine.py record --out runA --device cuda --same-bits --key signer

Copy runA (and signer.pub) to machine B, which verifies the envelope, checks that its own step is
the recorded one (the identity below), replays k steps drawn from the journal hash with a verifier
nonce on its own device, then recomputes the whole run from the record's step 0 state and recorded
batches and compares every bit of the step N checkpoint:

    PYTHONPATH=src python scripts/attest_cross_machine.py verify --run runA --device cuda --same-bits --pubkey signer.pub

What the record binds to (``record.json``, signed):

* ``identity``: what defines the bits. The step program's semantic hash (``ir.serialize.semantic_hash``:
  ops, attributes, types, constants, without the traced file and line provenance, which moves with
  the torch release) and the engine contract (same_bits on a GPU, or the CPU reference in float64).
  Launch configs, PTX and tile choices are not in it: under same_bits they may differ by GPU and the
  contract says the bits do not (docs/CROSS_VENDOR.md); the recompute checks that it holds.
* ``inputs``: the step 0 state hash; the batches are in the signed journal (``log.jsonl``, by sha256).
  The verifier recomputes from these, never from its own random draws: torch's CPU random draws for
  one seed are not the same bits on every machine (the Linux L40S host and the Windows RTX 5070 Ti
  PC, both torch 2.11, drew other float32 weights and batches), so two machines drawing the "same"
  run start from other weights.
* ``informational``: the full program hash, device, arch, torch, Triton and Truestar versions. Shown,
  never compared.

The verifier refuses when the identity differs (before running anything) or when any bit differs:
a challenged step, a recomputed step's loss, gradient norm or state, or a checkpoint tensor.
``--device cpu`` runs the CPU reference executor (float64, its own contract): a CPU run verifies on a
CPU, and a GPU same_bits record is refused on a CPU (there is no same_bits engine on the CPU).
Prints one JSON document; exit 0 when everything verified.
"""

import argparse
import copy
import hashlib
import json
import os
import sys

import torch
from torch.export import Dim

from truestar import attest, ir
from truestar import train as T
from truestar.ir import serialize
from truestar.train import checkpoint as ckpt
from truestar.trainreplay import TrainReplay, challenge, head

RECORD = "record.json"
INFORMATIONAL_META = ("step_program_hash",)   # checkpoint meta keys that carry provenance, not bits


def _contract(device: str, same_bits: bool) -> dict:
    if device == "cpu":
        return {"engine": "cpu_reference", "dtype": "float64"}
    return {"engine": "compiled_same_bits" if same_bits else "compiled_deterministic", "dtype": "float32"}


def _trainer(device: str, same_bits: bool):
    if device == "cpu" and same_bits:
        raise SystemExit("--same-bits needs a GPU: the CPU has no same_bits engine (docs/CROSS_VENDOR.md); "
                         "use --device cpu without --same-bits for the CPU reference")
    dt = torch.float64 if device == "cpu" else torch.float32
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).to(dt)
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 6, dtype=dt),),
                            dynamic_shapes=({0: Dim("B", min=1, max=64)},))
    ex = None
    if device != "cpu":
        from truestar.compiler.executor import CompiledExecutor
        ex = CompiledExecutor(device, "float32", deterministic=True, **({"same_bits": True} if same_bits else {}))
    return T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), model), lr=1e-2, executor=ex), dt


def _batches(n: int, dt):
    g = torch.Generator().manual_seed(7)
    return [(torch.randn(8, 6, generator=g).to(dt), torch.randn(8, 3, generator=g).to(dt)) for _ in range(n)]


def _record(root: str, device: str, same_bits: bool, steps: int) -> TrainReplay:
    tr, dt = _trainer(device, same_bits)
    tm = TrainReplay(tr, root, snapshot_every=1)
    for b in _batches(steps, dt):
        tm.step(*b)
    return tm


def _where(device: str) -> dict:
    from importlib import metadata
    from truestar import __version__
    trit = next((v for v in (_dist_version(metadata, n) for n in ("triton", "triton-windows")) if v), None)
    out = {"device": "cpu", "arch": "cpu", "torch": torch.__version__, "triton": trit, "truestar": __version__}
    if device != "cpu":
        cap = torch.cuda.get_device_capability(0)
        out.update(device=torch.cuda.get_device_name(0), arch=f"sm_{cap[0]}{cap[1]}")
    return out


def _dist_version(metadata, name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def identity(trainer, device: str, same_bits: bool) -> dict:
    """What a record binds to: the step's semantic hash and the engine contract."""
    return {"step_semantic_hash": serialize.semantic_hash(trainer.step_def.program),
            "contract": _contract(device, same_bits)}


def checkpoint_bits_equal(a: bytes, b: bytes) -> tuple:
    """(equal, differences) of two checkpoints by content: every tensor's dtype, shape and bytes, and
    the meta without the informational keys (the full program hash names the import's provenance)."""
    ta, ma = ckpt.loads(a)
    tb, mb = ckpt.loads(b)
    diff = []
    for n in sorted(set(ta) | set(tb)):
        x, y = ta.get(n), tb.get(n)
        if x is None or y is None or x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape):
            diff.append(n)
            continue
        if x.numel() and not torch.equal(x.contiguous().view(-1).view(torch.uint8),
                                         y.contiguous().view(-1).view(torch.uint8)):
            diff.append(n)
    for k in sorted(set(ma) | set(mb)):
        if k not in INFORMATIONAL_META and ma.get(k) != mb.get(k):
            diff.append(f"meta.{k}")
    return not diff, diff


def recompute(tm: TrainReplay, steps: int) -> tuple:
    """Run steps 0 .. steps - 1 from the record's step 0 snapshot and its recorded batches, chained
    (each step from this machine's own previous state), checking each step's loss, gradient norm and
    state bits against the journal. Returns (first mismatch or None, the checkpoint bytes)."""
    tm.rewind(0)
    for k in range(steps):
        r = tm.trainer.train_step(*tm._batch(k))
        why = tm._check(k, r)
        if why:
            return {"step": k, "why": why}, tm.trainer.checkpoint_bytes()
    return None, tm.trainer.checkpoint_bytes()


def verify(run: str, pubkey: str, device: str, same_bits: bool, steps: int, k: int, nonce: bytes) -> dict:
    st = attest.verify(os.path.join(run, "challenge.dsse.json"), pubkey)
    committed = st["predicate"]["manifest"]["journal_head"]
    out = {"envelope_verified": True, "nonce": nonce.hex(), "here": _where(device)}
    rec_path = os.path.join(run, RECORD)
    signed = {os.path.basename(s["name"]) for s in st.get("subject", [])}
    if not os.path.exists(rec_path) or RECORD not in signed:
        out.update(refused="the run has no signed record.json (recorded before the record bound to the step's "
                           "semantic identity): record it again at this version", passed=False)
        return out
    rec = json.load(open(rec_path))
    out["there"] = rec.get("informational")
    tr, _ = _trainer(device, same_bits)
    mine = identity(tr, device, same_bits)
    out["identity_there"], out["identity_here"] = rec["identity"], mine
    if mine != rec["identity"]:
        why = [f"{key}: there {rec['identity'].get(key)}, here {mine.get(key)}" for key in mine
               if rec["identity"].get(key) != mine.get(key)]
        out.update(refused="the step or engine contract that defines the bits differs: " + "; ".join(why),
                   passed=False)
        return out
    tm = TrainReplay(tr, os.path.join(run, "run"))
    if tm.snaps.get(0, {}).get("state") != rec["inputs"]["state0"]:
        out.update(refused="the step 0 snapshot is not the signed initial state", passed=False)
        return out
    rep = challenge(tm, k=k, bad_fraction=0.1, nonce=nonce, committed_head=committed)
    out.update(challenge_passed=rep.passed, selected=rep.selected, failed_steps=rep.failed_steps,
               miss_probability=rep.miss_probability, head_there=committed)
    bad_step, here_bytes = recompute(tm, steps)
    there_bytes = open(os.path.join(run, f"checkpoint_{steps}.bin"), "rb").read()
    eq, diff = checkpoint_bits_equal(there_bytes, here_bytes)
    out.update(recompute_first_mismatch=bad_step, checkpoint_bits_equal=eq, checkpoint_differences=diff,
               checkpoint_sha256_there=hashlib.sha256(there_bytes).hexdigest(),
               checkpoint_sha256_here=hashlib.sha256(here_bytes).hexdigest(),
               checkpoint_bytes_equal=there_bytes == here_bytes)
    out["passed"] = bool(rep.passed and bad_step is None and eq)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--key", required=True, help="Ed25519 key file from truestar attest keygen")
    v = sub.add_parser("verify")
    v.add_argument("--run", required=True)
    v.add_argument("--pubkey", required=True)
    v.add_argument("--nonce", default="", help="hex; default a fresh random nonce")
    for p in (r, v):
        p.add_argument("--device", default="cuda")
        p.add_argument("--same-bits", action="store_true", help="the cross vendor mode (docs/CROSS_VENDOR.md)")
        p.add_argument("--steps", type=int, default=40)
        p.add_argument("--k", type=int, default=20)
    a = ap.parse_args(argv)
    if a.cmd == "record":
        os.makedirs(a.out, exist_ok=True)
        tm = _record(os.path.join(a.out, "run"), a.device, a.same_bits, a.steps)
        ck = os.path.join(a.out, f"checkpoint_{a.steps}.bin")
        open(ck, "wb").write(tm.trainer.checkpoint_bytes())
        rec = {"identity": identity(tm.trainer, a.device, a.same_bits),
               "inputs": {"state0": tm.snaps[0]["state"], "steps": a.steps},
               "informational": {**_where(a.device),
                                 "step_program_hash": serialize.program_hash(tm.trainer.step_def.program)}}
        rpath = os.path.join(a.out, RECORD)
        json.dump(rec, open(rpath, "w"), indent=1, sort_keys=True)
        rep = challenge(tm, k=a.k, bad_fraction=0.1)
        cpath = os.path.join(a.out, "challenge.json")
        json.dump(rep.to_dict(), open(cpath, "w"))
        env = attest.wrap(cpath, open(a.key).read(), artifacts=[ck, rpath, os.path.join(a.out, "run", "branches", "main",
                                                                                          "log.jsonl")])
        attest.save(env, os.path.join(a.out, "challenge.dsse.json"))
        out = {"head": head(tm), "checkpoint_sha256": attest.file_sha256(ck), "self_challenge_passed": rep.passed,
               **rec}
        print(json.dumps(out, indent=1))
        return 0 if rep.passed else 1
    nonce = bytes.fromhex(a.nonce) if a.nonce else os.urandom(16)
    out = verify(a.run, open(a.pubkey).read(), a.device, a.same_bits, a.steps, a.k, nonce)
    print(json.dumps(out, indent=1))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
