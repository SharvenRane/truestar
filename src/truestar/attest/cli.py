"""`truestar attest`: keygen, wrap, verify, select, provenance, numerics, mlbom and spdx (docs/ATTEST.md).

Building the parser imports nothing heavy; running a subcommand other than numerics loads neither torch
nor ``cryptography`` (both used when present; numerics runs the artifact with torch). Exit codes: wrap
and keygen 0 written; verify 0 verified, 1 refused (the TS code names why); select 0; numerics 0 PASS,
1 FAIL (TS2780, the receipt is still written); mlbom 0 written; spdx 0 complete, 1 incomplete (TS2784);
2 on a usage error.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict
from ..outflags import add_json_out as _add_json_out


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
    w.add_argument("--report", help="changepack compare report JSON (`--json-out` of compare) whose verdict to carry")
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
    _add_json_out(v, help="also write the agent JSON here")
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
    n = s2.add_parser("numerics", help="run a .tstar artifact, check its outputs against float64 with a bound and "
                                       "sign the receipt (numerics predicate: outputs as subjects)")
    n.add_argument("model", help="the .tstar artifact")
    n.add_argument("inputs", help="inputs as for truestar run (.safetensors of a tensor, list or dict)")
    n.add_argument("--bound", type=float, required=True,
                   help="largest allowed relative error per output, against its largest float64 magnitude")
    n.add_argument("--executor", default="reference",
                   help="the executor that serves the outputs: reference (default), cpu, cuda, cpu:float16, ...")
    n.add_argument("--key", required=True, help="Ed25519 private key file (ed25519:<hex> or PEM)")
    n.add_argument("--outputs", help="where to write the served outputs (default: MODEL without .tstar plus "
                                     ".outputs.safetensors)")
    n.add_argument("--root", help="directory subject names are relative to (default: the model's)")
    n.add_argument("--kernelset-id", help="the kernel set ID to record (default: computed for this install)")
    n.add_argument("--allow-pickle", action="store_true", help="read a .pt inputs file you trust")
    n.add_argument("-o", "--output", help="envelope path (default: the outputs file without its extension plus "
                                          ".numerics.dsse.json)")
    n.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    m = s2.add_parser("mlbom", help="write a CycloneDX 1.6 ML-BOM for a .tstar artifact: one machine-learning-model "
                                    "component with its model card and truestar: properties")
    m.add_argument("model", help="the .tstar artifact")
    m.add_argument("--numerics", help="a numerics receipt for the artifact (truestar attest numerics); without one "
                                      "the export check stored in the file is used")
    m.add_argument("--pubkey", help="with --numerics: the trusted signer (hex, or a file holding hex or PEM)")
    m.add_argument("-o", "--output", help="BOM path (default: MODEL without .tstar plus .cdx.json)")
    m.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    sp = s2.add_parser("spdx", help="report which SPDX 3.0.1 AI profile fields a document fills, or with --emit "
                                    "write a minimal AIPackage document for a .tstar artifact")
    sp.add_argument("file", help="an SPDX 3.0.1 JSON-LD document; with --emit, the .tstar artifact")
    sp.add_argument("--emit", action="store_true", help="write an SPDX 3.0.1 document with one ai_AIPackage for FILE")
    sp.add_argument("--numerics", help="with --emit: a numerics receipt for the artifact")
    sp.add_argument("--pubkey", help="with --numerics: the trusted signer")
    sp.add_argument("--supplier", default="Truestar user", help="with --emit: the supplying organization's name")
    sp.add_argument("--download-location", default="NOASSERTION", help="with --emit: where the file can be fetched")
    sp.add_argument("--release-time", help="with --emit: YYYY-MM-DDTHH:MM:SSZ (default: the export time in the file)")
    sp.add_argument("-o", "--output", help="with --emit: document path (default: FILE without .tstar plus .spdx.json)")
    sp.add_argument("--format", choices=("text", "agent"), default="text",
                    help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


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


def _stem(path: str, ext: str) -> str:
    return path[:-len(ext)] if path.endswith(ext) else path


def _numerics(a) -> Dict[str, Any]:
    from .envelope import save
    from .numerics import measure, predicate, wrap_numerics
    root = a.root or os.path.dirname(os.path.abspath(a.model))
    outputs = a.outputs or _stem(a.model, ".tstar") + ".outputs.safetensors"
    kid, eff = a.kernelset_id, ""
    if not kid:
        from .. import kernelset
        rec = kernelset.record()
        kid, eff = rec["id"], rec["effective_id"]
    from ..ir.core import IRError
    try:
        m = measure(a.model, a.inputs, outputs, executor=a.executor, allow_pickle=a.allow_pickle)
    except (IRError, ImportError) as e:
        from .envelope import AttestError
        raise AttestError("TS2125", f"the artifact could not be run on the inputs: {e}; nothing was signed") from None
    pred = predicate(a.model, root, bound=a.bound, per_output=m["per_output"], executor=m["executor"],
                     device=m["device"], kernelset_id=kid, effective_id=eff, problem=m["problem"])
    out = a.output or _stem(outputs, ".safetensors") + ".numerics.dsse.json"
    save(wrap_numerics([outputs], pred, _read_key(a.key), root), out)
    k = pred["check"]
    res: Dict[str, Any] = {"written": out, "outputs": outputs, "verdict": k["verdict"], "bound": k["bound"],
                           "worst_error": k["worst_error"], "per_output": k["per_output"], "problem": k["problem"],
                           "executor": pred["executor"], "device": pred["device"], "kernelset_id": kid}
    if k["verdict"] == "FAIL":
        from ..codes import Issue
        why = k["problem"] or f"worst relative error {k['worst_error']:.3e} is above the bound {k['bound']:.3e}"
        res["issues"] = [Issue("TS2780", why + " (the receipt was signed with verdict FAIL)").as_dict()]
        res["_finding"] = True
    return res


def _pubkey(a):
    if a.numerics and not a.pubkey:
        from .envelope import AttestError
        raise AttestError("TS2124", "--numerics is read only with --pubkey, the receipt signer's public key")
    from .envelope import load
    return (load(a.numerics), _read_key(a.pubkey)) if a.numerics else (None, None)


def _mlbom(a) -> Dict[str, Any]:
    from .mlbom import bom, check_shape, dumps
    env, pub = _pubkey(a)
    doc = bom(a.model, env, pub)
    out = a.output or _stem(a.model, ".tstar") + ".cdx.json"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps(doc))
    comp = doc["components"][0]
    return {"written": out, "spec_version": doc["specVersion"], "serial_number": doc["serialNumber"],
            "component": comp["name"], "sha256": comp["hashes"][0]["content"],
            "properties": {p["name"]: p["value"] for p in comp["properties"]}, "shape_problems": check_shape(doc)}


def _spdx(a) -> Dict[str, Any]:
    from . import spdx
    if a.emit:
        env, pub = _pubkey(a)
        doc = spdx.aipackage(a.file, env, pub, supplier=a.supplier, download_location=a.download_location,
                             release_time=a.release_time)
        out = a.output or _stem(a.file, ".tstar") + ".spdx.json"
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        return {"written": out, "report": spdx.check(doc)}
    with open(a.file, encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError as e:
            raise spdx.SpdxError("TS2783", f"{a.file} is not JSON: {e}") from None
    rep = spdx.check(doc)
    res: Dict[str, Any] = {"report": rep}
    if not rep["complete"]:
        from ..codes import Issue
        res["issues"] = [Issue("TS2784", f"AI package {p['spdxId']}: missing required "
                                         f"{', '.join(p['required_missing']) or 'none'}; "
                                         f"{'; '.join(p['problems']) or 'no malformed value'}").as_dict()
                         for p in rep["packages"] if p["required_missing"] or p["problems"]]
        res["_finding"] = True
    return res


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


def _print_new(cmd: str, res: Dict[str, Any]) -> None:
    """Text report of numerics, mlbom and spdx."""
    for i in res.get("issues", []):
        print(f"finding [{i['code']}]: {i['message']}", file=sys.stderr)
    if cmd == "numerics":
        worst = "none" if res["worst_error"] is None else f"{res['worst_error']:.3e}"
        print(f"truestar attest numerics: {res['verdict']} (worst relative error {worst}, bound {res['bound']:.3e}, "
              f"executor {res['executor']} on {res['device']}); wrote {res['outputs']} and {res['written']}")
    elif cmd == "mlbom":
        print(f"truestar attest mlbom: wrote {res['written']} (CycloneDX {res['spec_version']}, component "
              f"{res['component']} sha256 {res['sha256'][:16]}...)")
        for k, v in res["properties"].items():
            print(f"  {k} = {v}")
    else:
        if res.get("written"):
            print(f"truestar attest spdx: wrote {res['written']}")
        rep = res["report"]
        for p in rep["packages"]:
            print(f"  AI package {p['spdxId']}: {len(p['present'])} of 15 AI profile fields present "
                  f"({', '.join(p['present']) or 'none'})")
            if p["required_missing"]:
                print(f"    required and missing: {', '.join(p['required_missing'])}")
            for why in p["problems"]:
                print(f"    malformed: {why}")
            for f, t in p["truestar_fields"].items():
                print(f"    {f} <- Truestar {t['evidence']}: {'filled' if t['filled'] else 'not filled'}")
        print("truestar attest spdx: " + ("complete" if rep["complete"] else "INCOMPLETE"))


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
          "provenance": _provenance, "numerics": _numerics, "mlbom": _mlbom, "spdx": _spdx}[a.attest_cmd]
    try:
        res, code = fn(a), 0
        status = "ok"
        if res.pop("_finding", False):
            code, status = 1, "divergent"
            res["next_actions"] = [{"kind": "fix", "description": fix(res["issues"][0]["code"]), "command": None}]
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
    elif a.attest_cmd in ("numerics", "mlbom", "spdx") and ("written" in res or "report" in res):
        _print_new(a.attest_cmd, res)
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
