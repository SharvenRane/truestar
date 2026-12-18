"""Render an EvidenceReport as one self contained HTML file (inline CSS, no scripts, no external
assets), laid out to print to PDF from any browser."""

from __future__ import annotations

import hashlib
import os
from html import escape
from typing import Any, List, Optional

from .collect import RECORDING, EvidenceReport

ANNEX_IV_1C = "the versions of relevant software or firmware, and any requirements related to version updates"

CSS = """
*{box-sizing:border-box}
body{font-family:Georgia,'Times New Roman',serif;color:#111;background:#fff;margin:0;line-height:1.45}
main{max-width:1000px;margin:0 auto;padding:36px 40px 60px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:.2px}
h2{font-size:17px;margin:30px 0 8px;padding-bottom:4px;border-bottom:1.5px solid #111;break-after:avoid}
p{margin:6px 0}
.sub{color:#444;font-size:14px}
.mono,code,td.h{font-family:Consolas,'Courier New',monospace;font-size:12px}
td.h{word-break:break-all}
table{border-collapse:collapse;width:100%;margin:8px 0 4px;font-size:13px;break-inside:auto}
tr{break-inside:avoid}
th,td{border:1px solid #9a9a9a;padding:4px 6px;text-align:left;vertical-align:top}
th{background:#ececec;font-weight:600}
.ok{color:#0b6b2b;font-weight:600}
.bad{color:#a40000;font-weight:600}
.warn{color:#8a5a00;font-weight:600}
.muted{color:#666}
.badge{display:inline-block;padding:3px 10px;border:2px solid currentColor;font-weight:700;font-size:13px;margin-top:8px}
.kv td:first-child{width:28%;background:#f6f6f6;font-weight:600}
pre{background:#f4f4f4;border:1px solid #ccc;padding:8px;white-space:pre-wrap;word-break:break-all;font-size:12px;margin:4px 0}
.sig{margin-top:14px;border:1.5px solid #111;padding:14px 18px;break-inside:avoid}
.sig .line{display:flex;gap:10px;margin:16px 0 0}
.sig .line span:first-child{width:110px;font-weight:600}
.sig .line span:last-child{flex:1;border-bottom:1px solid #111;min-height:20px}
footer{margin-top:28px;font-size:11px;color:#555;border-top:1px solid #bbb;padding-top:6px}
@page{size:letter;margin:14mm 12mm}
@media print{main{padding:0;max-width:none}h2{break-after:avoid}.sig{break-inside:avoid}a{color:#111;text-decoration:none}}
"""


def _e(x: Any) -> str:
    return escape("" if x is None else str(x))


def _g(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    if x == float("inf") or x >= 1e308:
        return "unbounded"
    return f"{x:.3g}"


def _status(s: str) -> str:
    cls = {"ok": "ok", "suspect": "warn", "divergent": "bad"}.get(s, "muted")
    return f'<span class="{cls}">{_e(s.upper())}</span>'


def _table(head: List[str], rows: List[List[str]], cls: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(_td(c) for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def _td(c: str) -> str:
    if c.startswith(_HASH):
        return f"<td class=h>{c[len(_HASH):]}</td>"
    return f"<td>{c}</td>"


_HASH = "\x00"


def _h(s: Any) -> str:
    """A cell holding a hash (monospace, breaks anywhere)."""
    return _HASH + _e(s)


def _kv(rows: List[List[str]]) -> str:
    body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f'<table class="kv"><tbody>{body}</tbody></table>'


def render_html(rep: EvidenceReport) -> str:
    """The report as one self contained HTML document (no external files, scripts or fonts).

    Args:
        rep: the report to render.
    """
    a = rep.artifact
    ex = a.get("export", {})
    ok = rep.status == "ok"
    findings = [i for i in rep.issues if i[0] != "TS716"]
    parts: List[str] = []
    w = parts.append
    w(f"<h1>{_e(rep.title)}</h1>")
    w(f'<p class="sub">{_e(rep.org)} &middot; dated {_e(rep.date)} &middot; artifact <span class="mono">'
      f"{_e(a['name'])}</span></p>")
    w(f'<div class="badge {"ok" if ok else "bad"}">'
      + ("EVERY CHECK PASSED" if ok else f"FINDINGS: {len(findings)}") + "</div>")

    # summary
    runtimes = sorted({c.runtime for c in rep.columns})
    w("<h2>1. Summary</h2>")
    w(f"<p>This report covers the Truestar artifact <span class=mono>{_e(a['name'])}</span> (sha256 "
      f"<span class=mono>{_e(a['sha256'])}</span>) run on the Truestar runtime ({_e(', '.join(runtimes)) or 'none'}) "
      f"in {len(rep.machines)} machine run(s) on {rep.hosts} distinct host(s), with {rep.samples} input samples "
      f"per run. Every output is judged against the model's float64 result; the bits of every output are "
      f"compared between runs.</p>")
    worst = [v for c in rep.columns for v in c.verdicts]
    n_ok = sum(1 for v in worst if v.status == "ok")
    w(f"<p>Float64 verdicts: {n_ok} of {len(worst)} output checks OK. Same bits: "
      + (", ".join(f"{_e(r['runtime'])} output {_e(r['output'])} "
                   + {True: '<span class=ok>identical</span>', False: '<span class=bad>different</span>',
                      None: '<span class=muted>one run only</span>'}[r["same"]]
                   for r in rep.same_bits) or "nothing to compare") + ".</p>")

    w("<h2>2. Scope</h2>")
    w("<p>It certifies one thing: the artifact with the sha256 above, run by the Truestar runtimes named in "
      "section 4, on the hosts in section 3, on the input samples stored in the conform bundles, gives the "
      "outputs whose hashes and float64 errors are listed here. It does not cover other inputs, other "
      "hardware, other runtime versions, the PyTorch model running outside Truestar, or the model's fitness "
      "for any purpose. Supporting files marked context are listed for completeness and are not certified.</p>")

    # artifact
    w("<h2>3. Artifact and environment fingerprints</h2>")
    w(_kv([["file", f"<span class=mono>{_e(a['name'])}</span>"],
           ["sha256", f"<span class=mono>{_e(a['sha256'])}</span>"],
           ["size", f"{a['bytes']:,} bytes"],
           ["format", f"Truestar .tstar, {a['nodes']} IR nodes"],
           ["signature", f"<span class=mono>{_e(a['signature'])}</span>"],
           ["program hash", f"<span class=mono>{_e(ex.get('program_hash'))}</span>"],
           ["exported", f"{_e(ex.get('created_utc'))} UTC with Truestar {_e(ex.get('truestar_version'))}, "
                        f"PyTorch {_e(ex.get('torch_version'))}, Python {_e(ex.get('python_version'))}"],
           ["export check", ("verified" if ex.get("verified") else "not verified")
            + (f" against {_e(ex.get('reference'))} (tolerance {_g(ex.get('tolerance'))})" if ex.get("reference") else "")]]))
    if rep.columns:
        keys = sorted({k for c in rep.columns for k in c.fingerprint})
        head = ["key"] + [_e(c.key) for c in rep.columns]
        rows = [[f"<span class=mono>{_e(k)}</span>"] + [_e(c.fingerprint.get(k, "")) for c in rep.columns] for k in keys]
        rows.append(["<b>environment sha256</b>"] + [_h(c.env_hash) for c in rep.columns])
        rows.append(["<b>host id</b>"] + [_h(c.host) for c in rep.columns])
        rows.append(["<b>source bundle</b>"] + [f"<span class=mono>{_e(c.source)}</span>" for c in rep.columns])
        w("<p>One column per runtime per machine run, read from the bundle that run wrote. The host id hashes the "
          "hardware and platform keys; equal ids mean the same kind of host.</p>")
        w(_table(head, rows))

    # bounds
    w("<h2>4. Float64 bound per output</h2>")
    w("<p>Each output is compared with the model computed in float64 on the same inputs. The verdict uses the "
      "relative L2 error against the threshold (OK at or under it, SUSPECT above it, DIVERGENT far above it, "
      "as <span class=mono>truestar check</span> labels them). The per element bound is what a correct float32 "
      "implementation may differ from float64 in each element; elements beyond it are counted.</p>")
    if rep.outputs:
        w(_table(["output", "shape", "dtype", "relative L2 threshold", "per element bound (largest, median)"],
                 [[_e(o.name), _e(o.shape), _e(o.dtype), _g(o.threshold), f"{_g(o.bound_max)}, {_g(o.bound_median)}"]
                  for o in rep.outputs]))
        rows = []
        for c in rep.columns:
            for o, v in zip(rep.outputs, c.verdicts):
                rows.append([_e(c.key), _e(o.name), _status(v.status), _g(v.rel_err), _g(v.max_abs),
                             f"{v.beyond:,} of {v.total:,}"])
        w(_table(["run / runtime", "output", "verdict", "worst relative error", "largest absolute error",
                  "elements beyond the bound"], rows))

    # same bits
    w("<h2>5. Same bits across chips</h2>")
    w("<p>Each cell is the sha256 of every sample's output bytes (dtype, shape and data) for that runtime on that "
      "machine run. Equal hashes mean bit for bit identical outputs.</p>")
    if rep.same_bits:
        machines = rep.machines
        rows = []
        for r in rep.same_bits:
            verdict = {True: "<span class=ok>same bits</span>", False: "<span class=bad>bits differ</span>",
                       None: "<span class=muted>one run only</span>"}[r["same"]]
            rows.append([_e(r["runtime"]), _e(r["output"])]
                        + [_h(r["cells"][m][:16]) if m in r["cells"] else "<span class=muted>not run</span>"
                           for m in machines] + [verdict])
        w(_table(["runtime", "output"] + [_e(m) for m in machines] + ["result"], rows))
        if rep.hosts < 2:
            w("<p class=warn>Every run here comes from one host: this table shows run to run repeatability, "
              "not agreement across different chips. Add bundles written on other hardware for that claim.</p>")
    else:
        w("<p class=muted>No runtime outputs to compare.</p>")

    # versions
    w("<h2>6. Versions of relevant software and firmware</h2>")
    w(f"<p>EU AI Act Annex IV, point 1(c), asks technical documentation to give &ldquo;{_e(ANNEX_IV_1C)}&rdquo;. "
      "The list below is what each run recorded. A change to any of them is a reason to rerun the commands in "
      "section 7 before relying on this report. This report supports that documentation; it is not legal advice "
      "and does not by itself make a system compliant.</p>")
    if rep.versions:
        head = ["component"] + [_e(c) for c in rep.version_columns]
        rows = [[_e(r["component"])] + [_e(r["values"].get(c) or "") for c in rep.version_columns] for r in rep.versions]
        w(_table(head, rows))

    # rerun
    w("<h2>7. Rerun</h2>")
    w("<p>Put the artifact and the bundles in one directory. On each machine, the replay reruns the artifact on "
      "the stored inputs and reports IDENTICAL when the outputs are bit for bit the recorded ones (exit code 0). "
      "No model code is needed.</p>")
    for r in rep.rerun:
        w(f"<p><b>{_e(r['label'])}</b></p><pre>{_e(r['command'])}</pre>")

    # findings
    w("<h2>8. Findings</h2>")
    if rep.issues:
        w(_table(["code", "finding"], [[f"<span class=mono>{_e(c)}</span>", _e(m)] for c, m in rep.issues]))
    else:
        w("<p class=ok>None.</p>")

    # supporting
    if rep.supporting:
        w("<h2>9. Supporting files (context, not certified)</h2>")
        rows = []
        for s in rep.supporting:
            if s["kind"] == RECORDING:
                what = (f"PyTorch recording of {_e(s['model'])} ({_e(s['dtype'])}, {_e(s['device'])}, "
                        f"{s['module_calls']} module calls, mode {_e(s['mode'])}); model output sha256 "
                        f"<span class=mono>{_e(s['output_sha256'][:16])}</span>")
            else:
                what = f"cross chip fingerprint ({_e(s.get('schema'))}), GPU {_e(s.get('gpu'))}, CPU {_e(s.get('cpu'))}"
            rows.append([_e(s["label"]), f"<span class=mono>{_e(s['file'])}</span>", what])
        w(_table(["label", "file", "what it holds"], rows))

    # integrity
    w(f"<h2>{10 if rep.supporting else 9}. Evidence integrity</h2>")
    w("<p>The sha256 of every file this report was built from. Recompute them (for example "
      "<span class=mono>certutil -hashfile FILE SHA256</span> on Windows, <span class=mono>sha256sum FILE</span> "
      "on Linux, <span class=mono>shasum -a 256 FILE</span> on macOS) to confirm the files are the ones "
      "described.</p>")
    w(_table(["file", "role", "bytes", "sha256", "checked when read"],
             [[f"<span class=mono>{_e(f.name)}</span>", _e(f.kind + ("" if f.used else ", not used: " + f.note)),
               f"{f.bytes:,}", _h(f.sha256), _e(f.verified)] for f in rep.inputs]))
    manifest = "\n".join(f"{f.sha256}  {f.name}" for f in rep.inputs)
    w(f"<p>Manifest in <span class=mono>sha256sum</span> format:</p><pre>{_e(manifest)}</pre>")

    # signature
    w(f"<h2>{11 if rep.supporting else 10}. Signature</h2>")
    w('<div class="sig">')
    w(f"<p>Prepared for and signed on behalf of <b>{_e(rep.org)}</b>. The signer states that this report was "
      "generated by the command in section 7 from the files listed in the integrity manifest, and that those "
      "files are the ones produced by the runs described. This is a written signature block only; it makes no "
      "cryptographic claim. The sha256 manifest is the way to check the files.</p>")
    for label, value in (("Company", rep.org), ("Name", rep.signer), ("Title", rep.signer_title),
                         ("Date", rep.date), ("Signature", "")):
        w(f'<div class="line"><span>{_e(label)}</span><span>{_e(value)}</span></div>')
    w("</div>")
    w(f"<footer>Generated by Truestar {_e(rep.generator.get('truestar'))} (<span class=mono>truestar evidence</span>), "
      f"Python {_e(rep.generator.get('python'))}, numpy {_e(rep.generator.get('numpy'))}. One self contained file "
      "with no external assets; print to PDF from any browser.</footer>")
    body = "\n".join(parts)
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            f"<meta name=\"generator\" content=\"truestar evidence {_e(rep.generator.get('truestar'))}\">\n"
            f"<title>{_e(rep.title)}: {_e(a['name'])}</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n"
            f"{body}\n</main>\n</body>\n</html>\n")


def write(rep: EvidenceReport, path: str, sha_file: bool = True) -> str:
    """Write the HTML report (and `<path>.sha256` in sha256sum format); returns the report's sha256."""
    data = render_html(rep).encode("utf-8")
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    sha = hashlib.sha256(data).hexdigest()
    if sha_file:
        with open(path + ".sha256", "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{sha}  {os.path.basename(path)}\n")
    return sha
