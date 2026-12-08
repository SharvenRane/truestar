"""Release to release output hashes: does this tree give the bits an earlier Truestar gave?

A fixed corpus of small programs (models built here, weights and inputs from an integer hash, so
they have the same bits on every machine) is imported, compiled with ``deterministic=True`` and run.
The sha256 of each case's output bytes is compared with the hashes recorded per release in
``docs/release_bits/RECORDED.json``. Nothing here is a promise that bits stay the same: the file
records what each release gave, and the comparison says where the current tree agrees.

    python scripts/release_bits.py run --set cpu                 # print this tree's hashes
    python scripts/release_bits.py check --set cpu               # table against every recorded entry
    python scripts/release_bits.py record --label 0.3.0 --kind release --source "public main 67a81ba"

``check`` exits 0 when every difference from a recorded release is declared in CHANGELOG.md, 1 when
one is not, 2 on a usage or build error. A difference is declared by a bullet under a
``### Release bits`` heading in a CHANGELOG section newer than that release (``## Unreleased``
counts as newest):

    ### Release bits
    - `mlp_gelu`, `softmax_head`: why their bits moved
    - `*`: a change that moves every case

Recorded runs carry their platform (OS family and CPU architecture); a run on a platform no recorded
run of that entry shares is shown as ``no record here`` and never fails the check, since then the
comparison would mix a platform difference with a code difference.

The script only uses Truestar's public API (``truestar.ir.import_module``, ``truestar.ir.autodiff.grad``
and ``truestar.compiler.compile_program``), so it runs unchanged against a checkout of an older release:
``PYTHONPATH=<old checkout>/src python scripts/release_bits.py run --set cpu --json old.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform as _platform
import re
import sys
import tempfile
from typing import Callable, Dict, List, Optional, Sequence, Tuple

CORPUS_VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RECORDED = os.path.join(ROOT, "docs", "release_bits", "RECORDED.json")
CHANGELOG = os.path.join(ROOT, "CHANGELOG.md")


# ----------------------------------------------------------------------------- portable draws

_M = (1 << 64) - 1


def _mix(z: int) -> int:
    """A 64 bit integer mixer (odd multipliers and xor shifts): every machine gives the same bits."""
    z = (z + 0x6A09E667F3BCC909) & _M
    z ^= z >> 31
    z = (z * 0x9E6C63D0676A9A99) & _M
    z ^= z >> 29
    z = (z * 0xC2B2AE3D27D4EB4F) & _M
    return z ^ (z >> 32)


def draw(seed: int, shape: Sequence[int], scale_pow2: int = 0):
    """float32 values k / 2**22 - 1 in [-1, 1) times 2**scale_pow2, from a counter hash.

    Every value is exact in float32 and the scale is a power of two, so no rounding happens
    anywhere: the tensor has the same bytes on every machine and every torch version."""
    import numpy as np
    import torch
    n = 1
    for s in shape:
        n *= int(s)
    base = _mix(seed * 0x100000001B3 + 7)
    ks = np.array([_mix(base ^ i) >> 41 for i in range(n)], dtype=np.int64)       # 23 bits
    vals = ks.astype(np.float64) / float(1 << 22) - 1.0
    vals = vals * (2.0 ** scale_pow2)
    return torch.from_numpy(vals.astype(np.float32).reshape(tuple(int(s) for s in shape)))


def _fill(module, seed: int) -> None:
    """Every parameter from the portable draw, scaled by a power of two near 1 / sqrt(fan in)."""
    import math
    import torch
    with torch.no_grad():
        for i, (name, p) in enumerate(sorted(module.named_parameters())):
            fan = p.shape[1] if p.dim() >= 2 else p.shape[0]
            if p.dim() > 2:
                fan = int(math.prod(p.shape[1:]))
            pw = -int(round(0.5 * math.log2(max(fan, 1))))
            v = draw(seed * 131 + i, p.shape, pw)
            if name.endswith(("norm.weight", "ln.weight")) or name == "g":
                v = 1.0 + draw(seed * 131 + i, p.shape, -3)
            p.copy_(v)


# ----------------------------------------------------------------------------- the corpus

def _models():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class MlpGelu(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(64, 128), nn.Linear(128, 16)

        def forward(self, x):
            return self.b(F.gelu(self.a(x)))

    class SoftmaxHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(48, 40)

        def forward(self, x):
            return torch.softmax(self.a(x), dim=-1)

    class NormTanh(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.a = nn.LayerNorm(96), nn.Linear(96, 96)

        def forward(self, x):
            return torch.tanh(self.a(self.norm(x)))

    class RmsGated(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.Parameter(torch.ones(64))
            self.gate, self.up, self.down = nn.Linear(64, 96, bias=False), nn.Linear(64, 96, bias=False), nn.Linear(96, 64, bias=False)

        def forward(self, x):
            h = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * self.g
            return self.down(F.silu(self.gate(h)) * self.up(h))

    class CausalAttention(nn.Module):
        def __init__(self, heads=2, dim=32):
            super().__init__()
            self.h, self.d = heads, dim // heads
            self.qkv, self.o = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

        def forward(self, x):
            b, s, c = x.shape
            q, k, v = self.qkv(x).reshape(b, s, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.o(y.transpose(1, 2).reshape(b, s, c))

    class ConvPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, 8, 3, stride=2)
            self.fc = nn.Linear(8, 10)

        def forward(self, x):
            y = F.relu(self.c2(F.relu(self.c1(x))))
            return self.fc(y.mean(dim=(2, 3)))

    class LogSumExp(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(32, 200, bias=False)

        def forward(self, x):
            z = self.a(x)
            return torch.logsumexp(z, dim=-1) + torch.exp(-z * z).sum(-1)

    class MlpLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(24, 48), nn.Linear(48, 4)

        def forward(self, x, y):
            return ((self.b(torch.tanh(self.a(x))) - y) ** 2).mean()

    return {"mlp_gelu": (MlpGelu, [(8, 64)]),
            "softmax_head": (SoftmaxHead, [(8, 48)]),
            "layernorm_tanh": (NormTanh, [(6, 96)]),
            "rmsnorm_gated": (RmsGated, [(5, 64)]),
            "causal_attention": (CausalAttention, [(2, 12, 32)]),
            "conv_pool": (ConvPool, [(2, 3, 12, 12)]),
            "logsumexp_rows": (LogSumExp, [(7, 32)]),
            "mlp_grad": (MlpLoss, [(16, 24), (16, 4)])}


# (case name, set, device, dtype, model key, compile options, take gradients)
CASES: List[Tuple[str, str, str, str, str, Dict, bool]] = []
for _k in ("mlp_gelu", "softmax_head", "layernorm_tanh", "rmsnorm_gated", "causal_attention",
           "conv_pool", "logsumexp_rows"):
    CASES.append((_k, "cpu", "cpu", "float32", _k, {}, False))
CASES.append(("mlp_grad", "cpu", "cpu", "float32", "mlp_grad", {}, True))
# GPU set: owed (no GPU box is assigned to this work); run with --set gpu on an NVIDIA GPU
for _k in ("mlp_gelu", "softmax_head", "layernorm_tanh", "rmsnorm_gated", "causal_attention",
           "conv_pool", "logsumexp_rows"):
    CASES.append((f"gpu_{_k}_float32", "gpu", "cuda", "float32", _k, {}, False))
for _k in ("mlp_gelu", "causal_attention"):
    for _dt in ("float16", "bfloat16"):
        CASES.append((f"gpu_{_k}_{_dt}", "gpu", "cuda", _dt, _k, {}, False))
        CASES.append((f"gpu_{_k}_{_dt}_same_bits", "gpu", "cuda", _dt, _k, {"same_bits": True}, False))
CASES.append(("gpu_mlp_grad_float32", "gpu", "cuda", "float32", "mlp_grad", {}, True))


def cases_of(which: str) -> List[Tuple]:
    if which not in ("cpu", "gpu", "all"):
        raise ValueError(f"unknown set {which!r} (cpu, gpu, all)")
    return [c for c in CASES if which == "all" or c[1] == which]


def digest(tensors) -> str:
    """sha256 over dtype, shape and little endian bytes of every output, in order."""
    import torch
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous()
        h.update(f"{str(t.dtype)}:{tuple(t.shape)}|".encode())
        if t.numel():
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def run_case(case: Tuple) -> Dict:
    """Import, compile deterministic, run twice; the hash of the first call's outputs."""
    import torch
    from truestar import ir
    from truestar.compiler import compile_program
    name, _set, device, dtype, key, opts, take_grad = case
    cls, shapes = _models()[key]
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:6], 16)
    model = cls().eval()
    _fill(model, seed)
    xs = [draw(seed + 1000 + j, s, 0) for j, s in enumerate(shapes)]
    prog = ir.import_module(model, tuple(xs))
    if take_grad:
        from truestar.ir.autodiff import grad
        prog = grad(prog, wrt=sorted(n for n, _ in model.named_parameters()))
    cp = compile_program(prog, device, dtype, deterministic=True, **opts)
    tdev = "cuda" if device in ("cuda", "rocm") else device
    ins = [x.to(tdev) for x in xs]
    first = [o.clone() for o in cp(ins)]
    again = [o.clone() for o in cp(ins)]
    d0, d1 = digest(first), digest(again)
    return {"hash": d0, "repeat_equal": d0 == d1}


def environment() -> Dict:
    env = {"os": _platform.system(), "machine": _platform.machine(), "python": _platform.python_version()}
    try:
        import torch
        env["torch"] = torch.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except Exception:       # pragma: no cover
        pass
    for mod in ("numpy", "numba", "triton"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import truestar
        env["truestar"] = truestar.__version__
        from truestar import toolchain      # the installed Triton build, HIP, JAX (roadmap 04-34)
        env["toolchain"] = toolchain.versions()
    except Exception:       # pragma: no cover
        pass
    return env


def platform_key(env: Dict) -> str:
    return f"{env.get('os', '?')}-{env.get('machine', '?')}".lower()


def run_set(which: str, only: Optional[Sequence[str]] = None) -> Dict:
    """Hashes of one set on this machine: {"env": ..., "corpus_version": ..., "hashes": {...}}."""
    out: Dict = {"corpus_version": CORPUS_VERSION, "env": environment(), "hashes": {}, "repeat_equal": {},
                 "errors": {}}
    for case in cases_of(which):
        if only and case[0] not in only:
            continue
        try:
            r = run_case(case)
            out["hashes"][case[0]] = r["hash"]
            out["repeat_equal"][case[0]] = r["repeat_equal"]
        except Exception as e:       # recorded, never hidden: a case that does not build is a result too
            out["errors"][case[0]] = f"{type(e).__name__}: {str(e)[:300]}"
    return out


# ----------------------------------------------------------------------------- recorded file

def load_recorded(path: str = RECORDED) -> Dict:
    if not os.path.exists(path):
        return {"schema": 1, "corpus_version": CORPUS_VERSION, "entries": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_recorded(doc: Dict, path: str = RECORDED) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")


def add_run(doc: Dict, label: str, kind: str, source: str, run: Dict) -> Dict:
    """Add one run under an entry (created when new). A second run on the same platform with the
    same environment replaces the first; another platform is kept next to it."""
    if kind not in ("release", "tree"):
        raise ValueError("kind is release or tree")
    if run.get("corpus_version") != doc.get("corpus_version", CORPUS_VERSION):
        raise ValueError("the run's corpus version differs from the file's: a new corpus needs a new file")
    entry = next((e for e in doc["entries"] if e["label"] == label), None)
    if entry is None:
        entry = {"label": label, "kind": kind, "source": source, "runs": []}
        doc["entries"].append(entry)
    entry["kind"], entry["source"] = kind, source
    key = platform_key(run["env"])
    same = [r for r in entry["runs"] if platform_key(r["env"]) == key
            and r["env"].get("gpu") == run["env"].get("gpu") and set(r["hashes"]) & set(run["hashes"])]
    for r in same:
        entry["runs"].remove(r)
    entry["runs"].append({"env": run["env"], "hashes": run["hashes"], "errors": run.get("errors", {})})
    return doc


# ----------------------------------------------------------------------------- CHANGELOG declarations

_VERSION_HEAD = re.compile(r"^##\s+(Unreleased|\d+\.\d+\.\d+)\b", re.I)


def declarations(changelog_text: str) -> List[Tuple[str, Dict[str, str]]]:
    """[(section, {case or "*": reason})] in file order (newest first), from ``### Release bits``."""
    out: List[Tuple[str, Dict[str, str]]] = []
    section, inside = None, False
    for line in changelog_text.splitlines():
        m = _VERSION_HEAD.match(line)
        if m:
            section, inside = m.group(1), False
            out.append((section, {}))
            continue
        if line.startswith("### "):
            inside = line[4:].strip().lower() == "release bits"
            continue
        if line.startswith("## "):
            section, inside = None, False
            continue
        if inside and section and line.lstrip().startswith("- "):
            body = line.lstrip()[2:]
            names_part, _, reason = body.partition(":")
            names = re.findall(r"`([^`]+)`", names_part)
            for n in names:
                out[-1][1][n] = reason.strip()
    return out


def declared_since(decls: List[Tuple[str, Dict[str, str]]], release: str) -> Dict[str, str]:
    """Every declaration in sections newer than ``release`` (the sections above its heading)."""
    got: Dict[str, str] = {}
    for section, d in decls:
        if section.lower() == release.lower():
            return got
        for k, v in d.items():
            got.setdefault(k, f"{section}: {v}")
    return got     # the release has no heading: every section counts as newer


# ----------------------------------------------------------------------------- compare

def compare(current: Dict, doc: Dict, changelog_text: str = "") -> Dict:
    """Per case, per recorded entry: match, differs (declared or not), or no record here."""
    decls = declarations(changelog_text)
    key = platform_key(current["env"])
    rows = []
    undeclared = []
    for case, h in sorted(current["hashes"].items()):
        cells = {}
        for e in doc["entries"]:
            runs = [r for r in e["runs"] if platform_key(r["env"]) == key and case in r["hashes"]]
            if not runs:
                cells[e["label"]] = {"state": "no record here"}
                continue
            want = runs[-1]["hashes"][case]
            if want == h:
                cells[e["label"]] = {"state": "match"}
                continue
            reason = None
            if e["kind"] == "release":
                d = declared_since(decls, e["label"])
                reason = d.get(case) or d.get("*")
            cell = {"state": "differs", "recorded": want, "reason": reason}
            if e["kind"] == "release" and reason is None:
                undeclared.append((case, e["label"]))
            cells[e["label"]] = cell
        rows.append({"case": case, "hash": h, "cells": cells})
    errors = dict(current.get("errors", {}))
    return {"platform": key, "rows": rows, "undeclared": undeclared, "errors": errors,
            "labels": [e["label"] for e in doc["entries"]]}


def table(result: Dict) -> str:
    labels = result["labels"]
    lines = [f"platform {result['platform']}", "",
             "| case | this tree | " + " | ".join(labels) + " |",
             "|---|---|" + "---|" * len(labels)]
    for r in result["rows"]:
        cells = []
        for lab in labels:
            c = r["cells"][lab]
            if c["state"] == "differs":
                short = (c["reason"] or "").split(". ")[0]
                short = short if len(short) <= 90 else short[:87] + "..."
                why = short or ("UNDECLARED" if any(u == (r["case"], lab) for u in result["undeclared"])
                                      else "not a release")
                cells.append(f"differs ({why})")
            else:
                cells.append(c["state"])
        lines.append(f"| {r['case']} | {r['hash']} | " + " | ".join(cells) + " |")
    for case, err in sorted(result["errors"].items()):
        lines.append(f"| {case} | error: {err} |" + " |" * len(labels))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- command line

def _isolate_caches() -> None:
    """A fresh Truestar cache for this process, so a record never comes from another version's cache."""
    os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="ts-relbits-"))
    os.environ.setdefault("TRUESTAR_COMPILE_CACHE", "0")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check", "record"):
        p = sub.add_parser(name)
        p.add_argument("--set", default="cpu", choices=["cpu", "gpu", "all"])
        p.add_argument("--file", default=RECORDED)
        p.add_argument("--cases", help="comma separated subset")
        p.add_argument("--from-json", help="use hashes from a run --json file instead of running")
        if name == "run":
            p.add_argument("--json")
        if name == "check":
            p.add_argument("--changelog", default=CHANGELOG)
            p.add_argument("--summary", help="append the table to this file (GITHUB_STEP_SUMMARY)")
        if name == "record":
            p.add_argument("--label", required=True)
            p.add_argument("--kind", default="release", choices=["release", "tree"])
            p.add_argument("--source", required=True)
    a = ap.parse_args(argv)
    only = a.cases.split(",") if a.cases else None
    if a.from_json:
        with open(a.from_json, encoding="utf-8") as f:
            current = json.load(f)
    else:
        _isolate_caches()
        current = run_set(a.set, only)
    if a.cmd == "run":
        text = json.dumps(current, indent=1, sort_keys=True)
        if a.json:
            with open(a.json, "w", encoding="utf-8", newline="\n") as f:
                f.write(text + "\n")
        print(text)
        return 2 if current["errors"] else 0
    if a.cmd == "record":
        doc = load_recorded(a.file)
        add_run(doc, a.label, a.kind, a.source, current)
        save_recorded(doc, a.file)
        print(f"recorded {len(current['hashes'])} cases under {a.label} ({platform_key(current['env'])})")
        return 2 if current["errors"] else 0
    doc = load_recorded(a.file)
    text = ""
    if os.path.exists(a.changelog):
        with open(a.changelog, encoding="utf-8") as f:
            text = f.read()
    res = compare(current, doc, text)
    out = table(res)
    print(out)
    if res["undeclared"]:
        print("\nUNDECLARED differences (declare them under '### Release bits' in CHANGELOG.md):")
        for case, lab in res["undeclared"]:
            print(f"  {case} against {lab}")
    if a.summary:
        with open(a.summary, "a", encoding="utf-8") as f:
            f.write("## Release bits\n\n" + out + "\n\n")
    if res["undeclared"]:
        return 1
    return 2 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
