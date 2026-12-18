"""The demo evidence report: a small built in classifier, exported to `.tstar`, run on this machine's
CPU only (`tstar:reference` and `tstar:cpu`), twice, so the same bits table has two runs to compare.

    truestar evidence demo OUTDIR

Writes OUTDIR/demo_classifier.tstar, run1.tsgold, run2.tsgold, pytorch_model.tsrec (context) and
evidence_demo.html. Both runs come from one host, which the report says (TS716): it shows run to
run repeatability here, not agreement across chips.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch
from torch import nn

RUNTIMES = ("tstar:reference", "tstar:cpu")


class DemoClassifier(nn.Module):
    """Sixteen features in, four class scores out: linear, GELU, layer norm, linear."""

    def __init__(self, d_in: int = 16, hidden: int = 32, classes: int = 4):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        """Linear, GELU, LayerNorm, linear head."""
        return self.head(self.norm(self.act(self.inp(x))))


def model_and_inputs(seed: int = 7):
    """The demo classifier and an 8 x 16 input batch, both from fixed seeds.

    Args:
        seed: the seed of the weights; the inputs use seed + 1.
    """
    torch.manual_seed(seed)
    m = DemoClassifier().eval()
    g = torch.Generator().manual_seed(seed + 1)
    return m, torch.randn(8, 16, generator=g)


def make_demo(outdir: str, *, date: Optional[str] = None, signer: str = "", signer_title: str = "") -> Dict[str, str]:
    """Build every demo file in `outdir` and return their paths (keys: artifact, run1, run2,
    recording, report, sha256)."""
    from ..conform import conform
    from ..export import export
    from ..recdiff.record import record
    from . import build, write

    outdir = os.path.normpath(outdir)
    os.makedirs(outdir, exist_ok=True)
    m, x = model_and_inputs()
    p = {"artifact": os.path.join(outdir, "demo_classifier.tstar"),
         "run1": os.path.join(outdir, "run1.tsgold"), "run2": os.path.join(outdir, "run2.tsgold"),
         "recording": os.path.join(outdir, "pytorch_model.tsrec"),
         "report": os.path.join(outdir, "evidence_demo.html")}
    export(m, x, p["artifact"])
    for run in ("run1", "run2"):
        conform(m, x, p["artifact"], runtimes=list(RUNTIMES), golden=p[run])
    record(m, x, device="cpu", model_name="DemoClassifier").save(p["recording"])
    rep = build(p["artifact"], [p["run1"], p["run2"], p["recording"]],
                labels=["this PC, run 1", "this PC, run 2", "PyTorch model"],
                date=date, signer=signer, signer_title=signer_title)
    sha = write(rep, p["report"])
    p["sha256"] = sha
    return p
