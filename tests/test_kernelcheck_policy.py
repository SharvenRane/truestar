"""The numerics policy of `truestar kernel` (owner's call 2026-11-27): TF32 on a float32 task is
TS1301, divergent; bounded exceedance (1 element per million, at least 1, up to 1.5x its bound,
never on tile edges, heads, tails or the diagonal, always named); the task degeneracy check
(TS1302). Every rule: a correct kernel still passes and the injected faults are still caught."""

import importlib.util
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from truestar import kernelcases
from truestar import kernelcheck as K
from truestar.kernelcheck import check_kernel, task_degeneracy, tf32_in_source
from truestar.tolerance import Exceedance, _guarded, derive

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
CASES = {c.name: c for c in kernelcases.cases()}
FAST = dict(shapes=False, strides=False, families=False, symbolic=False, drill_ops=False)


def _inputs(case, draw=0, device="cpu"):
    g = torch.Generator().manual_seed(2000 + draw)
    return tuple(t.to(device) for t in case.make_inputs(case.dims, case.dtype, g))


def _from_source(tmp_path, name, text, attr="kernel"):
    p = tmp_path / f"{name}.py"
    p.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, attr)


def _mm():
    g = torch.Generator().manual_seed(11)
    return torch.randn(64, 300, generator=g), torch.randn(300, 48, generator=g)


# ----------------------------------------------------------------------------- (a) TF32


@pytest.mark.parametrize("text,hit", [
    ("import torch\ntorch.backends.cuda.matmul.allow_tf32 = True\n", True),
    ("import torch\ntorch.backends.cudnn.allow_tf32 = True\n", True),
    ("import torch\ntorch.set_float32_matmul_precision('high')\n", True),
    ("import torch\ntorch.backends.cuda.matmul.fp32_precision = 'tf32'\n", True),
    # built from pieces so this test file's own lambdas are not scanned as TF32 sources
    ("src = '''wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::" + "tf32> a;'''\n",
     True),
    ("@triton.jit\ndef k(a, b):\n    acc = tl.dot(a, b)\n", True),
    ("@triton.jit\ndef k(a, b):\n    acc = tl.dot(a, b, input_precision='tf32')\n", True),
    ("@triton.jit\ndef k(a, b):\n    acc = tl.dot(a, b, input_precision='ieee')\n", False),
    ("@triton.jit\ndef k(a, b):\n    acc = tl.dot(a, b, allow_tf32=False)\n", False),
    ("@triton.jit\ndef k(a, b):\n    acc = tl.dot(a, b, allow_tf32=True)\n", True),
    ("rep = check_kernel(ref, cand, x, allow_tf32=True)\n", False),  # a keyword, not a flag
    ("import torch\ntorch.backends.cuda.matmul.allow_tf32 = False\n", False),
    ("# torch.backends.cuda.matmul.allow_tf32 = True\nx = 1\n", False),  # a comment
    ('"""Do not set torch.backends.cuda.matmul.allow_tf32 = True here."""\n', False),  # prose
])
def test_tf32_source_scan(text, hit):
    assert bool(tf32_in_source(text)) == hit, tf32_in_source(text)


_TWO_KERNELS = ("import torch\n\n\n"
                "def _mm_kernel(a, b):\n    return tl.dot(a, b)\n\n\n"
                "def mm(a, b):\n    return _mm_kernel[(1,)](a, b)\n\n\n"
                "def _sm_kernel(x):\n    return tl.exp(x)\n\n\n"
                "def _launch(x):\n    return _sm_kernel[(1,)](x)\n\n\n"
                "def softmax(x):\n    return _launch(x)\n")


def test_the_tl_dot_rule_reads_only_the_kernels_the_candidate_launches(tmp_path):
    """A float32 softmax in the file of a matmul whose tl.dot keeps Triton's TF32 default was TS1301
    (kernelcases_triton: triton_softmax_fp32 DIVERGENT on every GPU). The tl.dot rule now reads the
    code the candidate reaches; the matmul in the same file is still TF32, and a process wide flag
    anywhere in the file still counts for both."""
    sm = _from_source(tmp_path, "two_kernels", _TWO_KERNELS, "softmax")
    mm = _from_source(tmp_path, "two_kernels_b", _TWO_KERNELS, "mm")
    assert "_sm_kernel" in K._candidate_code(sm) and "_mm_kernel" not in K._candidate_code(sm)
    assert tf32_in_source(K._file_text(sm), K._candidate_code(sm)) == ""
    assert "tl.dot" in tf32_in_source(K._file_text(mm), K._candidate_code(mm))
    flag = _TWO_KERNELS.replace("import torch\n", "import torch\n\ntorch.backends.cuda.matmul.allow_tf32 = True\n", 1)
    # importing it sets the flag: put it back after this test (a later CUDA test reads it). Saved and
    # restored by hand: on torch 2.14 the flag is a computed attribute of cuBLASModule, which
    # monkeypatch's undo tries to delete ("'cuBLASModule' object has no attribute 'allow_tf32'").
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        sm2 = _from_source(tmp_path, "two_kernels_flag", flag, "softmax")
        assert "allow_tf32" in tf32_in_source(K._file_text(sm2), K._candidate_code(sm2))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def test_the_triton_float32_softmax_case_has_no_tf32_evidence():
    pytest.importorskip("triton")
    from truestar import kernelcases_triton as KT

    c = next(c for c in KT.cases() if c.name == "triton_softmax_fp32")
    assert K._Precision(c.candidate, torch.device("cpu"), False).evidence == []
    mm = next(c for c in KT.cases() if c.name == "triton_mm_rowmajor")
    assert K._Precision(mm.candidate, torch.device("cpu"), False).evidence   # its tl.dot: TF32 default


def test_tf32_in_the_source_fails_a_float32_task_and_the_opt_out_is_explicit(tmp_path):
    """A correct float32 matmul whose source switches TF32 on (as METR level 1 tasks 2 and 18 and
    level 2 task 10 do): TS1301, divergent. With allow_tf32=True: not a TS1301 failure. Old code:
    no TS1301 at all (it needed the lean test to fire) and no allow_tf32 argument."""
    cand = _from_source(tmp_path, "cand_tf32_src", "import torch\n\n\ndef _setup():\n"
                        "    torch.backends.cuda.matmul.allow_tf32 = True\n\n\n"
                        "def kernel(a, b):\n    return a @ b\n")
    x = _mm()
    ref = lambda a, b: a @ b  # noqa: E731
    rep = check_kernel(ref, cand, x, **FAST)
    assert rep.status == "divergent" and rep.first_failure.code == "TS1301", rep.to_text()
    assert "allow_tf32 = True" in rep.first_failure.message
    rep = check_kernel(ref, cand, x, allow_tf32=True, **FAST)
    assert rep.status == "ok" and "TS1301" not in rep.codes, rep.to_text()
    assert rep.policy["tf32_on_float32"] == "allowed by the caller"


def test_a_correct_float32_kernel_still_passes_and_float16_tasks_are_untouched(tmp_path):
    plain = _from_source(tmp_path, "cand_plain_mm", "def kernel(a, b):\n    return a @ b\n")
    x = _mm()
    rep = check_kernel(lambda a, b: a @ b, plain, x, **FAST)
    assert rep.status == "ok", rep.to_text()
    # a TF32 line in a float16 task is not a float32 precision verdict
    half = _from_source(tmp_path, "cand_half_mm", "import torch\n\n\ndef _s():\n"
                        "    torch.backends.cuda.matmul.allow_tf32 = True\n\n\n"
                        "def kernel(a, b):\n    return a @ b\n")
    xh = tuple(t.half() for t in x)
    rep = check_kernel(lambda a, b: a @ b, half, xh, **FAST)
    assert "TS1301" not in rep.codes, rep.to_text()


def test_tf32_emulated_without_any_flag_is_still_caught():
    """TF32 silently on: operands rounded to TF32 inside the kernel, no flag, no source hint
    (kernelcases mm_tf32_fp32). Caught by the bound before and after the policy change."""
    c = CASES["mm_tf32_fp32"]
    rep = check_kernel(c.reference, c.candidate, _inputs(c), **FAST)
    assert rep.numerics == "divergent", rep.to_text()


@needs_cuda
def test_candidate_switching_tf32_on_while_it_runs_is_caught_on_cuda(tmp_path):
    """On CUDA the check runs with torch's TF32 flags off; a candidate that switches TF32 on in
    its call (matmul, or cuDNN convolutions) is TS1301; the flags are restored after the check."""
    mm = _from_source(tmp_path, "cand_rt_mm", "import torch\n\n\ndef kernel(a, b):\n"
                      "    setattr(torch.backends.cuda.matmul, 'allow_' + 'tf32', True)\n"
                      "    return a @ b\n")
    conv = _from_source(tmp_path, "cand_rt_conv", "import torch\nimport torch.nn.functional as F"
                        "\n\n\ndef kernel(x, w):\n"
                        "    setattr(torch.backends.cudnn, 'allow_' + 'tf32', True)\n"
                        "    return F.conv2d(x, w)\n")
    plain = _from_source(tmp_path, "cand_rt_plain", "import torch.nn.functional as F\n\n\n"
                         "def kernel(x, w):\n    return F.conv2d(x, w)\n")
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        x = tuple(t.cuda() for t in _mm())
        rep = check_kernel(lambda a, b: a @ b, mm, x, **FAST)
        assert "TS1301" in rep.codes and rep.status == "divergent", rep.to_text()
        g = torch.Generator().manual_seed(5)
        xc = (torch.randn(4, 16, 20, 20, generator=g).cuda(),
              torch.randn(8, 16, 3, 3, generator=g).cuda())
        setattr(torch.backends.cudnn, "allow_tf32", True)  # torch's default: the check turns it off
        rep = check_kernel(lambda a, b: F.conv2d(a, b), plain, xc, **FAST)
        assert rep.status == "ok", rep.to_text()
        assert torch.backends.cudnn.allow_tf32 is True  # restored
        rep = check_kernel(lambda a, b: F.conv2d(a, b), conv, xc, **FAST)
        assert "TS1301" in rep.codes and rep.status == "divergent", rep.to_text()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


# ----------------------------------------------------------------------------- (b) exceedance


def _tol_and_out(n_rows=64, n_cols=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n_rows, 200, generator=g)
    b = torch.randn(200, n_cols, generator=g)
    fn = lambda a, b: a @ b  # noqa: E731
    tol = derive(fn, (a, b))
    ref = tol.reference[0]
    return tol, ref, tol.bound(0)


def _push(ref, bnd, where, ratio):
    out = ref.clone()
    for i, r in zip(where, ratio):
        out[i] = ref[i] + r * bnd[i]
    return out.float()


INTERIOR = (21, 37)  # 21 % 16 = 5, 37 % 16 = 5 in its row, off the diagonal, flat 21 * 300 + 37


def test_guard_marks_edges_tails_and_the_diagonal():
    shape = (64, 300)

    def g(i, j):
        return bool(_guarded(torch.tensor([i * shape[1] + j]), shape, 16)[0])

    assert not g(*INTERIOR)
    assert g(0, 37) and g(63, 37) and g(21, 0) and g(21, 299)  # heads and tails
    assert g(16, 37) and g(15, 37) and g(21, 31) and g(21, 32)  # tile edges
    assert g(21, 290)  # 300 % 16 = 12: columns 288 to 299 are the partial last tile
    assert g(37, 37) and g(36, 37)  # the diagonal
    assert g(0, 0) is True and bool(_guarded(torch.tensor([0]), (), 16)[0])  # a scalar


def test_bounded_exceedance_excuses_one_interior_element_and_names_it():
    tol, ref, bnd = _tol_and_out()
    ex = Exceedance()
    out = _push(ref, bnd, [INTERIOR], [1.3])
    strict = tol.check(out, explain=False)
    assert not strict.ok and strict.outputs[0].bad == 1  # the strict bound fails it
    rep = tol.check(out, explain=False, exceedance=ex)
    assert rep.ok, rep.message()
    assert rep.outputs[0].excused[0][0] == INTERIOR
    note = rep.excused_note()
    assert "1 of 19200" in note and "[21, 37]" in note
    import re
    # the plant is 1.3x; the float32 store moves it by a few thousandths of the (tight) float32 bound
    assert abs(float(re.search(r"\[21, 37\] at ([0-9.]+)x", note).group(1)) - 1.3) < 0.01, note
    assert "excused" in rep.message()


@pytest.mark.parametrize("where,ratio,why", [
    ([INTERIOR], [1.6], "over the 1.5x cap"),
    ([INTERIOR], [100.0], "a 1% style single element fault"),
    ([(21, 32)], [1.2], "a tile edge"),
    ([(21, 299)], [1.2], "the tail"),
    ([(0, 37)], [1.2], "the head"),
    ([(37, 37)], [1.2], "the diagonal"),
    ([INTERIOR, (21, 53)], [1.2, 1.2], "two elements where one is allowed"),
])
def test_bounded_exceedance_stays_strict(where, ratio, why):
    tol, ref, bnd = _tol_and_out()
    rep = tol.check(_push(ref, bnd, where, ratio), explain=False, exceedance=Exceedance())
    assert not rep.ok, why
    assert rep.outputs[0].excused == []


def test_bounded_exceedance_never_excuses_non_finite_or_a_broad_error():
    tol, ref, bnd = _tol_and_out()
    out = _push(ref, bnd, [INTERIOR], [1.2])
    out[30, 40] = float("nan")
    assert not tol.check(out, explain=False, exceedance=Exceedance()).ok
    out = (ref + 1.9 * bnd).float()  # every element just inside its own bound times 1.9: RMS
    out[INTERIOR] = (ref[INTERIOR] + 1.2 * bnd[INTERIOR]).float()
    rep = tol.check(out, explain=False, exceedance=Exceedance())
    assert not rep.ok


def test_allowed_count_and_edge_cases():
    ex = Exceedance()
    assert ex.allowed(0) == 0 and ex.allowed(1) == 1 and ex.allowed(999_999) == 1
    assert ex.allowed(8_921_088) == 8 and ex.allowed(2_000_000) == 2


@pytest.mark.parametrize("name", ["mm_fp16_accumulation", "mm_bf16_accumulation",
                                  "mm_k_tail_fp32", "mm_last_row_tile_half_acc_fp16",
                                  "mm_column_tail_fp16", "rowsum_tail_fp32", "gelu_last_element_fp16",
                                  "mm_scale_1e-5_fp32"])
def test_injected_faults_are_still_caught_with_the_exceedance_on(name):
    """Wrong accumulator dtype, wrong tile edges and tails, one wrong element, a small scale:
    the default policy (exceedance on) still rejects every one."""
    c = CASES[name]
    rep = check_kernel(c.reference, c.candidate, _inputs(c), drill_ops=False)
    assert rep.status != "ok", rep.to_text()
    assert not any("excused" in n for n in rep.notes), rep.notes


def test_one_percent_single_interior_element_is_caught():
    x = _mm()

    def cand(a, b):
        out = a @ b
        out[21, 37] = out[21, 37] * 1.01
        return out

    rep = check_kernel(lambda a, b: a @ b, cand, x, **FAST)
    assert rep.status == "divergent", rep.to_text()


# ----------------------------------------------------------------------------- degeneracy


class _MeanSoftmax(nn.Module):
    """KernelBench level 2 task 13 in small: a mean over channels keeps one channel, so the
    softmax over it is 1 everywhere and the output is the constant tanh(1) * 2."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)

    def forward(self, x):
        y = self.conv(x).mean(dim=1, keepdim=True)
        return torch.tanh(torch.softmax(y, dim=1)) * 2.0


def test_degenerate_task_is_not_a_pass():
    torch.manual_seed(0)
    ref = _MeanSoftmax().eval()
    x = (torch.randn(2, 3, 12, 12),)
    const = lambda x: torch.full((2, 1, 10, 10), math.tanh(1.0) * 2.0)  # noqa: E731
    d = task_degeneracy(ref, x, torch.device("cpu"))
    assert d is not None and d["degenerate"], d
    rep = check_kernel(ref, const, x, **FAST)
    assert rep.status == "suspect" and "TS1302" in rep.codes and rep.numerics == "ok", rep.to_text()
    assert rep.task == "cannot_distinguish"
    rep = check_kernel(ref, const, x, degeneracy=False, **FAST)
    assert rep.status == "ok"  # what the check said before (old code: ok)
    wrong = lambda x: torch.full((2, 1, 10, 10), 1.0)  # noqa: E731
    assert check_kernel(ref, wrong, x, **FAST).status == "divergent"  # a wrong constant still fails


@pytest.mark.parametrize("name", ["mm_blocked_fp32", "softmax_online_fp32", "ln_two_pass_fp32",
                                  "rowsum_sequential_fp32", "gelu_torch_fp32"])
def test_ordinary_tasks_are_not_degenerate(name):
    c = CASES[name]
    d = task_degeneracy(c.reference, _inputs(c), torch.device("cpu"))
    assert d is not None and not d["degenerate"], d


def test_weights_only_output_moves_with_the_weights():
    class Bias(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = nn.Parameter(torch.randn(16))

        def forward(self, x):
            return x * 0 + self.b

    d = task_degeneracy(Bias(), (torch.randn(4, 16),), torch.device("cpu"))
    assert d is not None and not d["degenerate"], d


def test_degeneracy_edge_cases():
    cpu = torch.device("cpu")
    assert task_degeneracy(lambda x: x[:0], (torch.randn(4),), cpu)["degenerate"]  # empty
    nan = lambda x: torch.full_like(x, float("nan"))  # noqa: E731
    assert task_degeneracy(nan, (torch.randn(4),), cpu)["degenerate"]
    assert not task_degeneracy(lambda x: torch.argmax(x, 0), (torch.randn(64),), cpu)["degenerate"]

    def picky(x):
        raise ValueError("no")
    assert task_degeneracy(picky, (torch.randn(4),), cpu) is None
    assert K.DEGENERACY_DRAWS >= 2 and K.TF32_ON_FLOAT32 == "fail"
    assert K.EXCEEDANCE == Exceedance(per_million=1.0, minimum=1, cap=1.5, tile=16)
