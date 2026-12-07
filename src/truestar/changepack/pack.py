"""Upgrade without revalidation: run manifests, before and after reports, per output bounds.

A regulated model (medical device change control, EU AI Act Article 15, bank model risk) must be
characterized before and after every change, with a criterion that says when to revert. When the
change is to the software stack (a torch, driver, CUDA, Truestar or GPU upgrade) and not to the
model, the cheapest evidence is exact: the same weights and the same inputs give the same output
bits, or a named, bounded difference.

* :func:`manifest` runs a model on fixed inputs and records the environment, the hash of every
  weight, the hash of every input and output, and for every output its distance from the float64
  answer against Truestar's derived bound (``tolerance.close_report``). The manifest carries a
  digest and, given a key, an HMAC signature (Ed25519 when ``cryptography`` is installed and an
  Ed25519 key is given).
* :func:`compare` reads two manifests and gives one verdict:
  ``IDENTICAL`` (every output has the same bits: nothing to revalidate),
  ``BOUNDED`` (some bits changed, every output of both runs is within its derived float64 bound:
  the change is rounding, characterized per output),
  ``REVALIDATE`` (an output is beyond its bound, or a manifest fails its signature), or
  ``MODEL_CHANGED`` / ``INPUTS_CHANGED`` (not an environment only change: this pack does not
  apply). The report lists what changed in the environment, what did not, and every output.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

SCHEMA = "truestar.changepack/1"
VERDICTS = ("IDENTICAL", "BOUNDED", "REVALIDATE", "MODEL_CHANGED", "INPUTS_CHANGED")


def _safetensors(name: str):
    """``safetensors.torch.<name>``; saved outputs need the optional safetensors package."""
    try:
        import safetensors.torch as st
    except ImportError as e:
        raise ImportError("changepack saves and loads outputs (outputs_path, before_outputs, after_outputs) "
                          "with the safetensors package: pip install \"truestar[serving]\"") from e
    return getattr(st, name)


class SignatureError(ValueError):
    """A manifest's digest or signature does not match its content.

    Args:
        message: the error text, naming the check that failed.
    Attributes:
        code: TS2243.
    Example:
        import torch
        from truestar import changepack

        doc = changepack.manifest(torch.nn.Linear(2, 2).eval(), [torch.ones(1, 2)], key=b"k")
        try:
            changepack.verify(doc, key=b"another key")
        except changepack.SignatureError as e:
            print(type(e).__name__)
        else:
            raise AssertionError("a wrong key must be refused")
    """

    code = "TS2243"


def tensor_sha(t: torch.Tensor) -> str:
    """sha256 over dtype, shape and raw bytes.

    Args:
        t: the tensor (detached and copied to the CPU first).

    Returns:
        The hex digest.
    Example:
        import torch
        from truestar import changepack

        a = changepack.tensor_sha(torch.ones(2, 3))
        assert a == changepack.tensor_sha(torch.ones(2, 3)) and len(a) == 64
        assert a != changepack.tensor_sha(torch.ones(6))
        print(a[:16])
    """
    t = t.detach().contiguous().cpu()
    h = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
    if t.numel():
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _leaves(out: Any) -> List[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out]
    lg = getattr(out, "logits", None)
    if isinstance(lg, torch.Tensor):
        return [lg]
    if isinstance(out, dict):
        return [t for v in out.values() for t in _leaves(v)]
    if isinstance(out, (tuple, list)):
        return [t for v in out for t in _leaves(v)]
    return []


def weights_sha(model: Any) -> Dict[str, str]:
    """Hash of every weight tensor, by name: an ``nn.Module``'s parameters and buffers, or each
    entry of a dict of tensors. Anything else raises ValueError: a plain callable can read weights
    from places no walk can promise to reach (module globals, defaults, nested closures, objects),
    and a weight missed there would pass a weight change as an environment change. Give
    ``manifest(..., weights=...)`` the module or tensors the callable computes with.

    Args:
        model: an ``nn.Module`` or a non empty dict of name to tensor.

    Returns:
        A dict from weight name to its :func:`tensor_sha`.
    Example:
        import torch
        from truestar import changepack

        model = torch.nn.Linear(4, 2)
        shas = changepack.weights_sha(model)
        assert list(shas) == ["weight", "bias"]
        assert shas["bias"] == changepack.tensor_sha(model.bias)
        print(len(shas))
    """
    if isinstance(model, nn.Module):
        return {n: tensor_sha(t) for n, t in list(model.named_parameters()) + list(model.named_buffers())}
    if isinstance(model, dict) and model and all(isinstance(v, torch.Tensor) for v in model.values()):
        return {str(k): tensor_sha(v) for k, v in model.items()}
    raise ValueError("[TS023] changepack: the model is not an nn.Module; pass weights= (the nn.Module or a dict of every "
                     "tensor it computes with): weights read from globals, defaults or closures cannot be found "
                     "reliably, and a missed one would let a weight change pass as an environment change")


def environment() -> Dict[str, Any]:
    """The software and hardware the run used (truestar.fingerprint.environment plus thread count
    and determinism flags).
    Example:
        import torch
        from truestar import changepack

        env = changepack.environment()
        assert "python" in env and "platform" in env
        print(sorted(env)[:3])
    """
    from ..fingerprint import environment as fp_env
    env = dict(fp_env())
    env["torch_threads"] = torch.get_num_threads()
    env["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    env["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
    env["truestar_env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith("TRUESTAR_")}
    return env


def _canon(d: Dict[str, Any]) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def _sign(body: Dict[str, Any], key: Optional[bytes]) -> Dict[str, Any]:
    raw = _canon(body)
    sig: Dict[str, Any] = {"digest": hashlib.sha256(raw).hexdigest()}
    if key:
        if key.startswith(b"ed25519:"):
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(key[8:].decode()))
            from cryptography.hazmat.primitives import serialization as ser
            pub = sk.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw).hex()
            sig.update(scheme="ed25519", public_key=pub, signature=sk.sign(raw).hex())
        else:
            sig.update(scheme="hmac-sha256", signature=hmac.new(key, raw, hashlib.sha256).hexdigest())
    return sig


def verify(doc: Dict[str, Any], key: Optional[bytes] = None, public_key: Optional[str] = None) -> None:
    """Raise :class:`SignatureError` unless the manifest is intact and, when asked, authentic.

    Always: the body must match its sha256 digest (integrity only: anyone can recompute a digest).
    With ``key``: the seal must be an HMAC with that key; a digest only or Ed25519 seal fails (a
    stripped signature cannot pass). With ``public_key`` (hex, the trusted signer's Ed25519 key):
    the seal must be Ed25519 by that key; a key carried in the manifest itself is never trusted.

    Args:
        doc: the manifest, as returned by :func:`manifest` or :func:`load`.
        key: the HMAC key bytes, or None.
        public_key: the trusted signer's Ed25519 public key in hex, or None (needs ``cryptography``).
    Example:
        import torch
        from truestar import changepack

        model = torch.nn.Linear(4, 2).eval()
        doc = changepack.manifest(model, [torch.ones(1, 4)], key=b"k")
        changepack.verify(doc, key=b"k")                  # intact and sealed with this key
        edited = dict(doc, name="other")
        try:
            changepack.verify(edited, key=b"k")
        except changepack.SignatureError:
            print("an edited manifest is refused")
        else:
            raise AssertionError("an edit must be caught")
    """
    body = {k: v for k, v in doc.items() if k != "seal"}
    seal = doc.get("seal") or {}
    raw = _canon(body)
    if seal.get("digest") != hashlib.sha256(raw).hexdigest():
        raise SignatureError("changepack: manifest content does not match its digest (edited after it was written)")
    scheme = seal.get("scheme")
    if key is not None:
        if scheme != "hmac-sha256":
            raise SignatureError(f"changepack: a key was given but the manifest seal is {scheme or 'digest only'}: "
                                 "an unsigned or differently signed manifest is refused")
        want = hmac.new(key, raw, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(want, seal.get("signature", "")):
            raise SignatureError("changepack: HMAC signature does not verify (wrong key or edited)")
    if public_key is not None:
        if scheme != "ed25519":
            raise SignatureError(f"changepack: a trusted public key was given but the manifest seal is "
                                 f"{scheme or 'digest only'}")
        if seal.get("public_key", "").lower() != public_key.lower():
            raise SignatureError("changepack: the manifest is signed by another key than the trusted one")
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        try:
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key)).verify(bytes.fromhex(seal["signature"]), raw)
        except (InvalidSignature, ValueError, KeyError):
            raise SignatureError("changepack: Ed25519 signature does not verify") from None


def manifest(model: Callable, batches: Sequence[Tuple], name: str = "run", reference: Optional[Callable] = None,
             key: Optional[bytes] = None, outputs_path: Optional[str] = None, bounds: bool = True,
             samples: int = 8, weights: Any = None) -> Dict[str, Any]:
    """Run ``model`` on every batch and return a sealed manifest (see the module docstring).

    ``model`` is the deployed callable (a Truestar compiled model or any callable). ``reference``
    computes the intended result in float64 for the bound check (default: ``model`` itself when it
    is an ``nn.Module``). ``outputs_path``: also save the outputs (safetensors) so a later compare
    can report the size of a change in ulps.

    Args:
        model: the callable to run; each batch is passed as positional arguments.
        batches: the fixed inputs, each a tuple of arguments or a single tensor.
        name: a label stored in the manifest.
        reference: the float64 reference callable for the bound check, or None.
        key: the signing key: HMAC bytes, or ``b"ed25519:"`` followed by the hex private key; None
            seals with a digest only.
        outputs_path: a safetensors file to save every output to, or None.
        bounds: run the float64 bound check (``tolerance.close_report``) when a reference exists.
        samples: the ``samples`` passed to ``close_report``.
        weights: the module or dict of tensors to hash instead of ``model`` (required when ``model``
            is not an ``nn.Module``; see :func:`weights_sha`).

    Returns:
        The manifest dict, with its ``seal``. Raises ValueError when a batch gives no readable tensor.
    Example:
        import torch
        from truestar import changepack

        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2).eval()
        doc = changepack.manifest(model, [torch.randn(3, 4)], name="head", key=b"k")
        assert doc["name"] == "head" and list(doc["weights"]) == ["weight", "bias"]
        changepack.verify(doc, key=b"k")
        print(sorted(doc))
    """
    ref = reference if reference is not None else (model if isinstance(model, nn.Module) else None)
    rows = []
    saved: Dict[str, torch.Tensor] = {}
    for bi, batch in enumerate(batches):
        batch = batch if isinstance(batch, tuple) else (batch,)
        with torch.no_grad():
            outs = _leaves(model(*batch))
        if not outs:
            raise ValueError(f"[TS023] changepack: batch {bi}: the model returned no tensor this pack can read "
                             "(a tensor, a tuple, list or dict of tensors, or an object with .logits)")
        row: Dict[str, Any] = {"batch": bi, "inputs": [tensor_sha(t) if isinstance(t, torch.Tensor) else repr(t)
                                                       for t in batch], "outputs": []}
        rep = None
        if bounds and ref is not None:
            from ..tolerance import close_report
            rep = close_report(ref, batch, outs if len(outs) > 1 else outs[0], samples=samples, explain=False)
        for oi, o in enumerate(outs):
            d: Dict[str, Any] = {"index": oi, "sha": tensor_sha(o), "dtype": str(o.dtype).replace("torch.", ""),
                                 "shape": list(o.shape)}
            if rep is not None:
                r = rep.outputs[oi]
                d.update(within_bound=bool(r.ok), worst_ratio=float(r.worst_ratio), max_ulps=float(r.max_ulps),
                         over_bound=int(r.bad), elements=int(r.total))
            row["outputs"].append(d)
            if outputs_path:
                saved[f"b{bi}.o{oi}"] = o.detach().contiguous().cpu()
        rows.append(row)
    if outputs_path:
        save_file = _safetensors("save_file")
        save_file(saved, outputs_path)
    body = {"schema": SCHEMA, "name": name,
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "environment": environment(),
            "weights": weights_sha(weights if weights is not None else model),
            "runs": rows, "outputs_file": os.path.basename(outputs_path) if outputs_path else None,
            "bound": {"method": "truestar.tolerance.close_report (float64 reference, derived per element bound)",
                      "samples": samples} if bounds and ref is not None else None}
    body["seal"] = _sign(body, key)
    return body


def save(doc: Dict[str, Any], path: str) -> str:
    """Write a manifest as JSON.

    Args:
        doc: the manifest.
        path: the file to write.

    Returns:
        ``path``.
    Example:
        import os
        import tempfile

        import torch
        from truestar import changepack

        doc = changepack.manifest(torch.nn.Linear(2, 2).eval(), [torch.ones(1, 2)], key=b"k")
        with tempfile.TemporaryDirectory() as d:
            path = changepack.save(doc, os.path.join(d, "before.json"))
            back = changepack.load(path)
        changepack.verify(back, key=b"k")
        assert back == doc
        print("round trip")
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    return path


def load(path: str) -> Dict[str, Any]:
    """Read a manifest written by :func:`save` (not verified: call :func:`verify` or :func:`compare`).

    Args:
        path: the JSON file.
    Example:
        import os
        import tempfile

        import torch
        from truestar import changepack

        doc = changepack.manifest(torch.nn.Linear(2, 2).eval(), [torch.ones(1, 2)], key=b"k")
        with tempfile.TemporaryDirectory() as d:
            back = changepack.load(changepack.save(doc, os.path.join(d, "m.json")))
        assert back["weights"] == doc["weights"]
        print(sorted(back["weights"]))
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class OutputChange:
    """One output of one batch: ``status`` IDENTICAL, BOUNDED or BEYOND_BOUND.

    Args:
        batch: the batch index.
        index: the output's index within the batch.
        status: IDENTICAL (same bits), BOUNDED (both runs within the float64 bound) or BEYOND_BOUND.
        before_sha: the output's :func:`tensor_sha` before.
        after_sha: the output's :func:`tensor_sha` after.
        before_ratio: worst error over bound before, or None without bounds.
        after_ratio: worst error over bound after, or None without bounds.
        diff_ulps: largest change in ulps at the output's RMS, or None without both outputs files.
    Example:
        import torch
        from truestar import changepack

        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2).eval()
        a = changepack.manifest(model, [torch.randn(3, 4)], key=b"k")
        change = changepack.compare(a, a, key=b"k").outputs[0]
        assert isinstance(change, changepack.OutputChange)
        assert change.status == "IDENTICAL" and change.before_sha == change.after_sha
        print(change.batch, change.index, change.status)
    """

    batch: int
    index: int
    status: str
    before_sha: str
    after_sha: str
    before_ratio: Optional[float] = None
    after_ratio: Optional[float] = None
    diff_ulps: Optional[float] = None


@dataclass
class ChangeReport:
    """Result of :func:`compare`.

    Args:
        verdict: one of ``VERDICTS``.
        env_changed: environment item to (before, after) for every item that differs.
        env_same: environment items equal in both manifests.
        weights_same: True when no weight hash differs.
        weights_changed: names of the weights whose hash differs or that exist on one side only.
        inputs_same: True when every batch's input hashes are equal.
        outputs: one OutputChange per output.
        notes: readable notes (seal failures, missing bounds, missing outputs).
    Example:
        import torch
        from truestar import changepack

        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2).eval()
        batches = [torch.randn(3, 4)]
        a = changepack.manifest(model, batches, key=b"k")
        report = changepack.compare(a, changepack.manifest(model, batches, key=b"k"), key=b"k")
        assert isinstance(report, changepack.ChangeReport)
        assert report.weights_same and report.inputs_same and report.counts() == {"IDENTICAL": 1}
        print(report.to_dict()["verdict"])
    """

    verdict: str
    env_changed: Dict[str, Tuple[Any, Any]]
    env_same: List[str]
    weights_same: bool
    weights_changed: List[str]
    inputs_same: bool
    outputs: List[OutputChange] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def counts(self) -> Dict[str, int]:
        """Outputs per status."""
        c: Dict[str, int] = {}
        for o in self.outputs:
            c[o.status] = c.get(o.status, 0) + 1
        return c

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for JSON."""
        return {"verdict": self.verdict, "env_changed": {k: list(v) for k, v in self.env_changed.items()},
                "env_same": self.env_same, "weights_same": self.weights_same,
                "weights_changed": self.weights_changed, "inputs_same": self.inputs_same,
                "outputs": [o.__dict__ for o in self.outputs], "counts": self.counts(), "notes": self.notes}

    def markdown(self) -> str:
        """The report shaped for a change control file: what changed, what did not, before and after
        characterization per output, and the revert criterion's result."""
        L = ["# Change report", "", f"**Verdict: {self.verdict}**", ""]
        L += ["## 1. What changed (environment)", ""]
        if self.env_changed:
            L += ["| item | before | after |", "|---|---|---|"]
            L += [f"| {k} | {a} | {b} |" for k, (a, b) in sorted(self.env_changed.items())]
        else:
            L.append("Nothing.")
        L += ["", "## 2. What did not change", "",
              f"* weights: {'identical (every tensor hash equal)' if self.weights_same else 'CHANGED: ' + ', '.join(self.weights_changed[:20])}",
              f"* inputs: {'identical' if self.inputs_same else 'CHANGED'}",
              f"* environment items unchanged: {len(self.env_same)}", ""]
        L += ["## 3. Output characterization before and after", "",
              "Bound: distance from the float64 answer over Truestar's derived per element bound (ratio <= 1 is within).", "",
              "| batch | output | status | before ratio | after ratio | max change (ulps at RMS) |", "|---|---|---|---|---|---|"]
        for o in self.outputs:
            f = (lambda x: "" if x is None else f"{x:.3g}")
            L.append(f"| {o.batch} | {o.index} | {o.status} | {f(o.before_ratio)} | {f(o.after_ratio)} | {f(o.diff_ulps)} |")
        c = self.counts()
        L += ["", "## 4. Revert criterion", "",
              "Revert or revalidate when any output is beyond its derived bound, a manifest fails its seal, "
              "or the weights or inputs differ.", "",
              f"Result: {c.get('IDENTICAL', 0)} identical, {c.get('BOUNDED', 0)} changed within bound, "
              f"{c.get('BEYOND_BOUND', 0)} beyond bound. Verdict {self.verdict}."]
        if self.notes:
            L += ["", "## Notes", ""] + [f"* {n}" for n in self.notes]
        return "\n".join(L) + "\n"


def compare(before: Dict[str, Any], after: Dict[str, Any], key: Optional[bytes] = None,
            before_outputs: Optional[str] = None, after_outputs: Optional[str] = None,
            public_key: Optional[str] = None, integrity_only: bool = False) -> ChangeReport:
    """Compare two manifests (see the module docstring for the verdicts). With both outputs files,
    a changed output also reports its largest change in ulps of its dtype.

    Authenticity: give ``key`` (HMAC) or ``public_key`` (the trusted Ed25519 signer). Without
    either, nothing shows who wrote the manifests (a digest anyone can recompute; a key embedded in
    the manifest anyone can replace), so the verdict is REVALIDATE with status "unsigned", unless
    the caller asks for ``integrity_only=True`` (then the report says it checked integrity only).

    Args:
        before: the manifest before the change.
        after: the manifest after the change.
        key: the HMAC key, or None. Giving both ``key`` and ``public_key`` raises ValueError.
        before_outputs: the safetensors outputs file of the before run, or None.
        after_outputs: the safetensors outputs file of the after run, or None.
        public_key: the trusted Ed25519 signer's public key in hex, or None.
        integrity_only: accept unsigned manifests after checking their digests.
    Example:
        import torch
        from truestar import changepack

        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2).eval()
        batches = [torch.randn(3, 4)]
        before = changepack.manifest(model, batches, key=b"k")
        assert changepack.compare(before, changepack.manifest(model, batches, key=b"k"), key=b"k").verdict == "IDENTICAL"
        with torch.no_grad():
            model.weight[0, 0] += 1.0
        report = changepack.compare(before, changepack.manifest(model, batches, key=b"k"), key=b"k")
        assert report.verdict == "MODEL_CHANGED" and report.weights_changed == ["weight"]
        print(report.verdict)
    """
    if key is not None and public_key is not None:
        raise ValueError("[TS021] changepack: give key (HMAC) or public_key (Ed25519), not both: a seal has one scheme")
    notes = []
    sealed_ok = True
    for tag, doc in (("before", before), ("after", after)):
        try:
            verify(doc, key, public_key)
        except SignatureError as e:
            sealed_ok = False
            notes.append(f"{tag}: {e}")
    authenticated = key is not None or public_key is not None
    if not authenticated:
        if integrity_only:
            notes.append("integrity only (asked for): digests checked, authorship not checked")
        else:
            sealed_ok = False
            notes.append("unsigned: no key or trusted public key given, so the manifests are not authenticated; "
                         "give key, public_key, or integrity_only=True (--integrity-only)")
    eb, ea = before.get("environment", {}), after.get("environment", {})
    changed = {k: (eb.get(k), ea.get(k)) for k in sorted(set(eb) | set(ea)) if eb.get(k) != ea.get(k)}
    same = sorted(k for k in set(eb) & set(ea) if eb.get(k) == ea.get(k))
    wb, wa = before.get("weights", {}), after.get("weights", {})
    wchanged = sorted(k for k in set(wb) | set(wa) if wb.get(k) != wa.get(k))
    rb, ra = before.get("runs", []), after.get("runs", [])
    inputs_same = len(rb) == len(ra) and all(x["inputs"] == y["inputs"] for x, y in zip(rb, ra))
    tb = ta = None
    if before_outputs and after_outputs:
        load_file = _safetensors("load_file")
        tb, ta = load_file(before_outputs), load_file(after_outputs)
    outs: List[OutputChange] = []
    shape_ok = len(rb) == len(ra) and all(len(x["outputs"]) == len(y["outputs"]) for x, y in zip(rb, ra))
    if not shape_ok:
        notes.append(f"the runs differ in batch or output count (before {[len(x['outputs']) for x in rb]}, "
                     f"after {[len(y['outputs']) for y in ra]}): outputs went missing or appeared")
    if not any(x["outputs"] for x in rb):
        notes.append("no outputs recorded: nothing was compared")
        shape_ok = False
    for x, y in zip(rb, ra):
        for ob, oa in zip(x["outputs"], y["outputs"]):
            wb_ok = ob.get("within_bound")
            wa_ok = oa.get("within_bound")
            if ob["sha"] == oa["sha"]:
                st = "IDENTICAL"
            elif wb_ok and wa_ok:
                st = "BOUNDED"
            else:
                st = "BEYOND_BOUND"
            du = None
            if st != "IDENTICAL" and tb is not None:
                k = f"b{x['batch']}.o{ob['index']}"
                if k in tb and k in ta and tb[k].shape == ta[k].shape and tb[k].is_floating_point():
                    a64, b64 = ta[k].double(), tb[k].double()
                    from ..tolerance import UNIT_ROUNDOFF
                    u = UNIT_ROUNDOFF.get(tb[k].dtype, 2.0 ** -53)
                    # in ulps at the output's RMS: elements near zero would make per element
                    # ulps meaningless
                    ulp = max(float(b64.pow(2).mean().sqrt()) * 2 * u, torch.finfo(tb[k].dtype).tiny)
                    du = float((a64 - b64).abs().max()) / ulp
            outs.append(OutputChange(x["batch"], ob["index"], st, ob["sha"], oa["sha"], ob.get("worst_ratio"),
                                     oa.get("worst_ratio"), du))
    if not wb or not wa:
        notes.append("a manifest has no weight hashes (model was not an nn.Module): weight identity not shown")
    if wchanged:
        verdict = "MODEL_CHANGED"
    elif not inputs_same:
        verdict = "INPUTS_CHANGED"
    elif not sealed_ok or not shape_ok or any(o.status == "BEYOND_BOUND" for o in outs):
        verdict = "REVALIDATE"
    elif all(o.status == "IDENTICAL" for o in outs):
        verdict = "IDENTICAL"
    else:
        verdict = "BOUNDED"
    if any(o.status != "IDENTICAL" and (before.get("bound") is None or after.get("bound") is None) for o in outs):
        notes.append("outputs changed and a manifest has no bounds: cannot show the change is rounding")
    return ChangeReport(verdict, changed, same, not wchanged, wchanged, inputs_same, outs, notes)
