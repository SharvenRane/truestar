"""A check on a CPU only machine prints one line for the unavailable GPU backends, not one each."""

from truestar.report import skipped_lines


def test_same_reason_is_one_line():
    skipped = [("cuda", "not available on this machine"), ("mps", "not available on this machine"),
               ("xpu", "not available on this machine")]
    assert skipped_lines(skipped) == ["  skipped cuda, mps, xpu (TS001): not available on this machine"]


def test_different_reasons_keep_their_own_lines_in_order():
    skipped = [("cuda", "not available on this machine"), ("ort:cpu", "onnxruntime is not installed"),
               ("mps", "not available on this machine")]
    assert skipped_lines(skipped) == ["  skipped cuda, mps (TS001): not available on this machine",
                                      "  skipped ort:cpu (TS001): onnxruntime is not installed"]
    assert skipped_lines([]) == []


def test_check_text_report_has_one_skip_line(capsys):
    import torch

    from truestar import check
    from truestar.report import render_text

    rep = check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"])
    rep.skipped = [("cuda", "not available on this machine"), ("mps", "not available on this machine")]
    text = render_text(rep)
    assert text.count("skipped") == 1 and "skipped cuda, mps (TS001)" in text
