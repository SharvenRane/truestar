"""scripts/bench_decode_gap.py: the attention rows pair each graphed side with the baseline of the same
output semantics. sdpa_graph returns its CUDA graph's own output buffer; the Truestar graphed sides
returned a fresh output per call (outputs="ring"), so the row compared a copy against no copy. By
default every Truestar attention side is now also timed with outputs="static" (and sdpa_graph with a
fresh output as sdpa_graph_copy). The roofline uses the GPU's own peak: "L4" is in "NVIDIA L40S"."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bench_decode_gap as G  # noqa: E402


def test_the_l40s_peak_is_not_the_l4_peak():
    assert G.peak_gbs("NVIDIA L40S") == 864.0
    assert G.peak_gbs("NVIDIA L4") == 300.0
    assert G.peak_gbs("NVIDIA A10G") == 600.0
    assert G.peak_gbs("Some GPU") is None


def test_static_output_sides_run_by_default(monkeypatch):
    seen = {}

    def fake_main_args(argv):
        monkeypatch.setattr(sys, "argv", ["bench_decode_gap.py"] + argv)
        import argparse
        real = argparse.ArgumentParser.parse_args

        def grab(self, *a, **k):
            ns = real(self, *a, **k)
            seen["tools"] = ns.tools
            raise SystemExit(0)
        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", grab)
        try:
            G.main()
        except SystemExit:
            pass

    fake_main_args([])
    assert "static" in seen["tools"].split(",")
    assert set(G.STATIC_SIDE) == {"truestar", "truestar_det", "truestar_lumen"}
    assert all(v.startswith("truestar") and v.endswith("_static") for v in G.STATIC_SIDE.values())
