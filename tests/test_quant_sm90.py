"""sm_90 (H100) only behaviour of the quant kernels, checked on the CPU.

* Triton's NVIDIA backend gives a float8 tl.dot without max_num_imprecise_acc the value 2**30 on
  capability 90 alone, so wgmma sums the whole K loop in its reduced precision float8 accumulator
  and matmul_fp8 / matmul_fp8_block miss their derived error bound by 3 to 6 times on an H100.
  Every float8 dot of quant/kernels.py passes max_num_imprecise_acc=0: a source check, and an
  offline sm_90 compile (no GPU) whose TTIR carries no imprecise accumulation and whose PTX has no
  float8 wgmma left.
* w8 batch invariance: on (9, 0) a 64 row tile lowers to wgmma and the 16 and 32 row tiles to
  mma.sync, which round differently, so every w8 bucket above 16 rows keeps the 32 row tile there.
  The table of every other capability is the one it was.
"""

import ast
import inspect
import re

import pytest
import torch

pytest.importorskip("triton")   # the kernels below exist only where Triton imports (not on a CPU only box)

from truestar.quant import kernels as Q  # noqa: E402

FP8_KERNELS = ("_fp8_kernel", "_fp8b_kernel")


def _dots(tree):
    """(function name, call) of every tl.dot call under tree's functions."""
    out = []
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for c in ast.walk(fn):
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "dot"
                        and isinstance(c.func.value, ast.Name) and c.func.value.id == "tl"):
                    out.append((fn.name, c))
    return out


def _kw(call, name):
    for k in call.keywords:
        if k.arg == name:
            return ast.unparse(k.value)
    return None


def test_every_fp8_dot_asks_full_precision_accumulation():
    tree = ast.parse(inspect.getsource(Q))
    dots = _dots(tree)
    fp8 = [(f, c) for f, c in dots if f in FP8_KERNELS]
    assert len(fp8) == 3, [ast.unparse(c) for _, c in fp8]
    bad = [ast.unparse(c) for _, c in fp8 if _kw(c, "max_num_imprecise_acc") != "0"]
    assert not bad, f"float8 tl.dot without max_num_imprecise_acc=0 (sm_90 default 2**30): {bad}"
    # any other dot states operands that are not float8: IEEE float32 / float16 or int8 to int32;
    # a new bare dot must say which it is (or pass max_num_imprecise_acc=0 if float8)
    for f, c in dots:
        if f in FP8_KERNELS:
            continue
        ok = (_kw(c, "input_precision") == "'ieee'" or _kw(c, "out_dtype") == "tl.int32"
              or _kw(c, "max_num_imprecise_acc") == "0")
        assert ok, f"{f}: {ast.unparse(c)} states neither precision nor max_num_imprecise_acc=0"


def _sm90_compile(fn, consts, nw, ns):
    try:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Triton's NVIDIA compiler is not available ({exc})")
    if Q.triton is None:
        pytest.skip("Triton is not importable by truestar.quant.kernels")
    ptr = dict(x_ptr="*fp8e4nv", sx_ptr="*fp32", w_ptr="*fp8e4nv", sw_ptr="*fp32", y_ptr="*fp16")
    sig = {p.name: "constexpr" if p.is_constexpr else ptr.get(p.name, "i32") for p in fn.params}
    k = triton.compile(ASTSource(fn, sig, constexprs=consts), target=GPUTarget("cuda", 90, 32),
                       options=dict(num_warps=nw, num_stages=ns, enable_fp_fusion=False))
    return k.asm["ttir"], k.asm["ptx"]


@pytest.mark.parametrize("kind", ["fp8", "fp8b"])
def test_fp8_dots_compiled_for_sm90_accumulate_in_float32(kind):
    BM, BN, BK, nw, ns = Q._tiles(4096, "fp8")          # the 128 row bucket: wgmma before the fix
    if kind == "fp8":
        fn, c = Q._fp8_kernel, dict(BM=BM, BN=BN, BK=BK, SW_CHANNEL=True, BUG=0, WIDEN=False)
    else:
        fn, c = Q._fp8b_kernel, dict(BM=BM, BN=BN, B=128, BUG=0, ONE_BLOCK=True, WIDEN=False)
    ttir, ptx = _sm90_compile(fn, c, nw, ns)
    dots = [ln for ln in ttir.splitlines() if "tt.dot " in ln]
    assert dots and all("f8E" in ln for ln in dots), dots
    assert not any("maxNumImpreciseAcc" in ln for ln in dots), dots
    assert not re.search(r"wgmma\.mma_async\S*\.e[45]m[23]", ptx)
    assert re.search(r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16\.f16\.f32", ptx)


# the w8 table before the sm_90 rule, for every capability but (9, 0)
_W8 = {1: (16, 32, 128, 4, 4), 16: (16, 32, 128, 4, 4), 17: (32, 64, 128, 4, 3),
       64: (32, 64, 128, 4, 3), 65: (64, 64, 128, 4, 3), 200: (64, 64, 128, 4, 3),
       4096: (64, 64, 128, 4, 3)}
_KINDS = ("w8", "w4", "fp8", "fp4", "i8")


@pytest.mark.parametrize("cc", [None, (7, 5), (8, 0), (8, 6), (8, 9), (10, 0), (12, 0)])
def test_tile_tables_off_sm90_are_unchanged(cc):
    for M, t in _W8.items():
        assert Q._tiles(M, "w8", cc) == t
        for kind in _KINDS:
            assert Q._tiles(M, kind, cc) == Q._tiles(M, kind)


def test_w8_on_sm90_keeps_every_bucket_on_mma_sync():
    """BM 16 or 32 (mma.sync on sm_90), BK 128 in every bucket: a row's sums do not depend on M."""
    cc = (9, 0)
    for M in _W8:
        BM, BN, BK, nw, ns = Q._tiles(M, "w8", cc)
        assert BM < 64 and BK == 128, (M, BM)
        assert (BM, BN, BK, nw, ns) == (_W8[M] if M <= 64 else (32, 64, 128, 4, 3))
    for kind in _KINDS[1:]:
        for M in _W8:
            assert Q._tiles(M, kind, cc) == Q._tiles(M, kind)


@pytest.mark.parametrize("cc,bm", [((9, 0), 32), ((8, 9), 64), ((12, 0), 64)])
def test_matmul_w8_picks_its_tile_by_device_capability(monkeypatch, cc, bm):
    """matmul_w8 reads the capability of x's device (mocked; the launch is recorded, not run)."""
    from truestar.quant import formats as F
    seen = {}

    class Launch:
        def __getitem__(self, grid):
            def run(*args, **meta):
                seen.update(meta, grid=grid)
            return run

    monkeypatch.setattr(Q, "_check_x", lambda *a: None)
    monkeypatch.setattr(Q, "_w8_kernel", Launch())
    monkeypatch.setattr(Q.torch.cuda, "get_device_capability", lambda *a, **k: cc)
    if Q.triton is None:
        pytest.skip("needs Triton for triton.cdiv")
    qw = F.quantize_weight(torch.randn(384, 256), "int8")
    Q.matmul_w8(torch.randn(200, 256, dtype=torch.float16), qw)
    assert seen["BM"] == bm and seen["BK"] == 128
    assert seen["grid"] == (-(-200 // bm), -(-384 // seen["BN"]))
