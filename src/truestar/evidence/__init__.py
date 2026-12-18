"""Reproducibility evidence report (`truestar evidence`, docs/EVIDENCE_REPORT.md).

One self contained HTML file that certifies one exported `.tstar` artifact on the Truestar runtime,
built from conform golden bundles (and optionally PyTorch side recordings and cross chip
fingerprint files) written on one or more machines.

    from truestar.evidence import build, write
    rep = build("model.tstar", ["pc.tsgold", "t4.tsgold"], labels=["PC", "T4"])
    write(rep, "evidence.html")
"""

from .collect import EvidenceError, EvidenceReport, build
from .html import render_html, write

__all__ = ["EvidenceError", "EvidenceReport", "build", "render_html", "write"]
