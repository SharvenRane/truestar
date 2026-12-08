"""`truestar attest`: keygen, wrap, verify, select and provenance (docs/ATTEST.md).

Building the parser imports nothing heavy; running a subcommand loads neither torch nor
``cryptography`` (both used when present). Exit codes: wrap and keygen 0 written; verify 0
verified, 1 refused (the TS code names why); select 0; 2 on a usage error.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict


def add_parser(sub) -> None:
    """Add `truestar attest` and its subcommands to the `truestar` parser.

    Args:
        sub: the subparsers object of the `truestar` parser.
    """
    p = sub.add_parser("attest", help="sign Truestar evidence as an in-toto statement in a DSSE envelope, "
                                      "verify one, or pick the training steps a challenge replays")
    s2 = p.add_subparsers(dest="attest_cmd", required=True)
    k = s2.add_parser("keygen", help="write a new Ed25519 key: KEY, KEY.pub (hex) and KEY.pub.pem")
    k.add_argument("-o", "--output", required=True, help="private key path")
    k.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    w = s2.add_parser("wrap", help="sign Truestar evidence: a changepack manifest, evalcert certificate, challenge "
                                   "report, bench result, bit certificate, bits record, kernel manifest, selftest "
                                   "record or qualification kit")
    w.add_argument("manifest", help="the manifest JSON file")
    w.add_argument("--key", required=True, help="Ed25519 private key file (ed25519:<hex> or PEM)")
    w.add_argument("--artifact", action="append", default=[],
                   help="another subject file (weights, inputs, outputs); repeatable")
    w.add_argument("--report", help="changepack compare report JSON (`--json` of compare) whose verdict to carry")
    w.add_argument("--root", help="directory subject names are relative to (default: the manifest's)")
    w.add_argument("--base", help="kernel manifest only: the base manifest; the predicate carries both digests and "
                                  "IDENTICAL or CHANGED")
    w.add_argument("--benchspec", help="bench result only: the scripts/benchspec.py whose verdict to carry "
                                       "(default: found in the checkout above the result or the current directory)")
    w.add_argument("-o", "--output", help="envelope path (default: MANIFEST without .json plus .dsse.json)")
    w.add_argument("--bundle", help="also write the envelope in a Sigstore bundle here, for "
                                    "cosign verify-blob-attestation --bundle")
    w.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    v = s2.add_parser("verify", help="verify an envelope: signature, payload type, predicate type, subject files")
    v.add_argument("envelope", help=".dsse.json or .intoto.jsonl file")
    v.add_argument("--pubkey", required=True, help="trusted signer: 64 hex digits, or a file holding hex or PEM")
    v.add_argument("--root", help="directory of the subject files (default: the envelope's)")
    v.add_argument("--predicate-type", help="accept only this predicate type URI")
    v.add_argument("--no-files", action="store_true", help="do not check subject files (signature and content only)")
    v.add_argument("--benchspec", help="bench result only: recompute the QUOTABLE verdict with this benchspec.py")
    v.add_argument("--json", dest="json_path", help="also write the agent JSON here")
    v.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    s = s2.add_parser("select", help="the steps a training challenge replays, from a journal's own hash")
    s.add_argument("run_dir", help="the TrainReplay root directory")
    s.add_argument("--branch", default="main", help="the journal branch whose log the steps are drawn from (default main)")
    s.add_argument("--k", type=int, help="steps to draw")
    s.add_argument("--target-miss", type=float, help="draw enough steps for this miss probability")
    s.add_argument("--bad-fraction", type=float, default=0.05,
                   help="fraction of wrong steps the miss probability assumes (default 0.05)")
    s.add_argument("--replacement", action="store_true", help="draw with replacement")
    s.add_argument("--nonce", default="", help="hex bytes chosen by the verifier after the commitment")
    s.add_argument("--trust", help="opt in: a trust ledger JSON (truestar.trustledger/1); every step is drawn at its "
                                   "key's rate instead of k uniform draws")
    s.add_argument("--key", help="with --trust: the trust key of every step of the journal (device|kernel|shape)")
    s.add_argument("--beacon", help="with --trust: a public beacon value drand:ROUND:HEX or nist:PULSE:HEX, "
                                    "published after the journal head, mixed into the draw")
    s.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    pv = s2.add_parser("provenance", help="write a signed build record (SLSA build provenance v1 layout) for "
                                          "the files a CI or release run produced; with `-- CMD` run CMD first")
    pv.add_argument("--artifact", action="append", default=[], help="a produced file (subject); repeatable")
    pv.add_argument("--material", action="append", default=[],
                    help="an input file (lock file, config) listed by sha256; repeatable")
    pv.add_argument("--key", help="Ed25519 private key file; omit with --unsigned")
    pv.add_argument("--unsigned", action="store_true", help="write the bare in-toto statement, not an envelope")
    pv.add_argument("--root", default=".", help="the source checkout; subject names are relative to it")
    pv.add_argument("-o", "--output", required=True, help="envelope (or statement) path")
    pv.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    pv.add_argument("command", nargs="*", help="after --: the command to run and record")


def _read_key(arg: str) -> str:
    return open(arg, encoding="utf-8").read() if os.path.isfile(arg) else arg


def _keygen(a) -> Dict[str, Any]:
    from . import ed25519
    seed = ed25519.new_seed()
    pub = ed25519.public_from_seed(seed)
    fd = os.open(a.output, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("ed25519:" + seed.hex() + "\n")
    with open(a.output + ".pub", "w", encoding="utf-8") as f:
        f.write(pub.hex() + "\n")
    with open(a.output + ".pub.pem", "w", encoding="utf-8") as f:
        f.write(ed25519.public_pem(pub))
    return {"written": [a.output, a.output + ".pub", a.output + ".pub.pem"], "public_key": pub.hex()}


def _wrap(a) -> Dict[str, Any]:
    from .envelope import save, to_bundle, wrap
    report = None
    if a.report:
        with open(a.report, encoding="utf-8") as f:
            report = json.load(f)
    validator = None
    if a.benchspec:
        from .evidence import load_validator
        validator = load_validator(a.benchspec)
    env = wrap(a.manifest, _read_key(a.key), artifacts=a.artifact, root=a.root, report=report, base=a.base,
               validator=validator)
    out = a.output or (a.manifest[:-5] if a.manifest.endswith(".json") else a.manifest) + ".dsse.json"
    save(env, out)
    res: Dict[str, Any] = {"written": out}
    if a.bundle:
        with open(a.bundle, "w", encoding="utf-8") as f:
            json.dump(to_bundle(env), f, separators=(",", ":"))
        res["bundle"] = a.bundle
    st = json.loads(__import__("base64").b64decode(env["payload"]))
    res.update(predicate_type=st["predicateType"], subject=st["subject"])
    return res


def _verify(a) -> Dict[str, Any]:
    from .envelope import verify
    validator = None
    if a.benchspec:
        from .evidence import load_validator
        validator = load_validator(a.benchspec)
    st = verify(a.envelope, _read_key(a.pubkey), root=a.root, predicate_type=a.predicate_type, files=not a.no_files,
                validator=validator)
    from .envelope import _KIND_OF
    pred = st["predicate"]
    res = {"verified": True, "files_checked": not a.no_files, "predicate_type": st["predicateType"],
           "kind": pred.get("kind") or _KIND_OF.get(st["predicateType"]), "verdict": pred.get("verdict"),
           "subject": st["subject"]}
    if res["kind"] == "benchrow":
        res["verdict_recomputed"] = validator is not None and not a.no_files
    return res


def _provenance(a) -> Dict[str, Any]:
    import base64
    from .envelope import AttestError, _canon, save, sign_payload
    from .provenance import run_and_record, statement
    if not a.unsigned and not a.key:
        raise AttestError("TS2124", "give --key (truestar attest keygen) or --unsigned")
    cmd = list(a.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    times = run_and_record(cmd) if cmd else {}
    if times.get("exit_status"):
        raise AttestError("TS2125", f"the command exited with status {times['exit_status']}; a failed run is not "
                                    "recorded as a build")
    st = statement(a.artifact, cmd, os.path.abspath(a.root), a.material, **times)
    if a.unsigned:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=1, sort_keys=True)
            f.write("\n")
    else:
        env = sign_payload(_canon(st), _read_key(a.key))
        save(env, a.output)
        st = json.loads(base64.b64decode(env["payload"]))
    return {"written": a.output, "signed": not a.unsigned, "predicate_type": st["predicateType"],
            "subject": st["subject"], "builder": st["predicate"]["runDetails"]["builder"]["id"],
            "commit": st["predicate"]["buildDefinition"]["externalParameters"]["source"]["commit"]}


def _select(a) -> Dict[str, Any]:
    from .challenge import ChallengeError, journal_head, miss_with_replacement, miss_without_replacement, \
        bad_steps, select, steps_needed
    path = os.path.join(a.run_dir, "branches", a.branch, "log.jsonl")
    if not os.path.isfile(path):
        raise ChallengeError("TS2127", f"no journal at {path}")
    with open(path, encoding="utf-8") as f:
        entries = [json.loads(ln) for ln in f if ln.strip()]
    steps = sorted(e["step"] for e in entries)
    if not steps:
        raise ChallengeError("TS2127", "the journal has no step")
    n = len(steps)
    head = journal_head(entries)
    if a.trust:
        from fractions import Fraction
        from .trust import TrustLedger, miss_trust, select_trust
        if not a.key:
            raise ChallengeError("TS2127", "--trust needs --key, the trust key of the journal's steps")
        with open(a.trust, encoding="utf-8") as f:
            ledger = TrustLedger.from_doc(json.load(f))
        sel, rates = select_trust(head, {s: a.key for s in steps}, ledger, bytes.fromhex(a.nonce), a.beacon)
        b = bad_steps(a.bad_fraction, n)
        return {"journal_head": head, "recorded_steps": n, "k": len(sel), "selected": sel, "bad_steps_assumed": b,
                "miss_probability": float(miss_trust(rates.values(), b)), "rate": str(ledger.rate(a.key)),
                "expected_replays": float(sum(rates.values(), Fraction(0))), "beacon": a.beacon,
                "ledger_digest": ledger.digest()}
    if a.beacon or a.key:
        raise ChallengeError("TS2127", "--key and --beacon are taken with --trust")
    k = a.k
    if k is None:
        if a.target_miss is None:
            raise ChallengeError("TS2127", "give --k or --target-miss")
        k = steps_needed(a.target_miss, n=n, fraction=a.bad_fraction, replacement=a.replacement)
    sel = select(head, steps, k, a.replacement, bytes.fromhex(a.nonce))
    b = bad_steps(a.bad_fraction, n)
    miss = miss_with_replacement(b / n, k) if a.replacement else miss_without_replacement(n, b, len(set(sel)))
    return {"journal_head": head, "recorded_steps": n, "k": k, "selected": sel, "bad_steps_assumed": b,
            "miss_probability": miss}


def run(a) -> int:
    """`truestar attest` (called from truestar.cli).

    Args:
        a: the parsed arguments.

    Returns:
        The exit code.
    """
    from ..agent import _envelope, dumps
    from ..codes import Issue, fix
    from .challenge import ChallengeError
    from .envelope import AttestError
    agent = a.format == "agent"
    fn = {"keygen": _keygen, "wrap": _wrap, "verify": _verify, "select": _select,
          "provenance": _provenance}[a.attest_cmd]
    try:
        res, code = fn(a), 0
        status = "ok"
    except (AttestError, ChallengeError) as e:
        refusal = a.attest_cmd == "verify" and e.code != "TS2124"
        code = 1 if refusal else 2
        status = "divergent" if refusal else "error"
        res = {"issues": [Issue(e.code, str(e).split(": ", 1)[1]).as_dict()],
               "next_actions": [{"kind": "fix", "description": fix(e.code), "command": None}]}
        if a.attest_cmd == "verify":
            res["verified"] = False
    except (OSError, ValueError, KeyError) as e:
        code, status = 2, "error"
        res = {"issues": [Issue("TS021", f"{type(e).__name__}: {e}").as_dict()]}
    doc = _envelope(status, code)
    doc["command"] = "attest " + a.attest_cmd
    doc.update(res)
    if agent:
        print(dumps(doc))
    else:
        if "issues" in res:
            for i in res["issues"]:
                print(f"error [{i['code']}]: {i['message']}", file=sys.stderr)
            if a.attest_cmd == "verify":
                print("truestar attest verify: NOT VERIFIED")
        elif a.attest_cmd == "keygen":
            print(f"truestar attest keygen: wrote {', '.join(res['written'])}; public key {res['public_key']}")
        elif a.attest_cmd == "wrap":
            print(f"truestar attest wrap: wrote {res['written']}" + (f" and {res['bundle']}" if res.get("bundle") else ""))
            print(f"  predicate {res['predicate_type']}")
            for s in res["subject"]:
                print(f"  subject {s['name']} sha256 {s['digest']['sha256']}")
        elif a.attest_cmd == "provenance":
            print(f"truestar attest provenance: wrote {res['written']} ({'signed' if res['signed'] else 'unsigned'}), "
                  f"builder {res['builder']}, commit {res['commit'] or 'unknown'}")
            for s in res["subject"]:
                print(f"  subject {s['name']} sha256 {s['digest']['sha256']}")
        elif a.attest_cmd == "verify":
            print(f"truestar attest verify: VERIFIED {res['kind']} ({res['predicate_type']})"
                  + (f", verdict {res['verdict']}" if res.get("verdict") else "")
                  + (" (signed verdict, not recomputed: pass --benchspec)"
                     if res.get("verdict_recomputed") is False else ""))
            for s in res["subject"]:
                print(f"  subject {s['name']}: " + ("sha256 matches" if res["files_checked"] else "not checked"))
        else:
            print(f"truestar attest select: {len(set(res['selected']))} of {res['recorded_steps']} steps from journal "
                  f"{res['journal_head'][:16]}...: {res['selected']}")
            print(f"  miss probability {res['miss_probability']:.3g} if {res['bad_steps_assumed']} steps were wrong")
    if getattr(a, "json_path", None):
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(doc))
    return code
