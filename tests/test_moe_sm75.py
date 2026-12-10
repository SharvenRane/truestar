"""Routed MoE experts on GPUs without Triton tensor core dots (NVIDIA below sm_80, the T4 is sm_75).

Triton 3.7 compiles every ``tl.dot`` for sm_75 to float32 fused multiply adds, and the tensor core
tiles of ``routed.config`` then spill registers (ptxas -v). Proofs here:

* the rule is read from the architecture (``fma_only``) and ``config`` gives ``FMA_RULE`` there, also
  for the expert parallel path (it passes the device);
* structure, CPU only (Triton and its ptxas): every kernel variant compiled for sm_75 with the FMA
  rule spills nothing, in float16, bfloat16 and float32; the tensor core tiles at the T4 MoE row
  spill (the cause), and sm_75 code has no mma.sync (the reason for the rule);
* CUDA: the launches counted per (rule, kernel) name the rule the device takes; on an FMA only GPU
  the FMA rule gives the same bits as the tensor core tiles (each output one FMA chain in order),
  two runs are bitwise equal, and forward and every gradient match float64.
  tests/test_moe.py and tests/test_moe_expert_parallel.py run the same kernels on any GPU (float64
  first call checks of the compiled program, batch independent bits, equal to the single GPU layer).
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

import pytest
import torch

from truestar.moe import routed as R

# the T4 MoE row (dist03 12-01): 4096 tokens, 16 experts, k 2, hidden 1024, intermediate 1408
ROW = dict(T=4096, k=2, E=16, H=1024, I=1408)


def _fake_cuda(monkeypatch, cap):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)


@pytest.mark.parametrize("cap,want", [((7, 5), True), ((7, 0), True), ((8, 0), False), ((8, 9), False),
                                      ((12, 0), False)])
def test_fma_only_reads_the_architecture(monkeypatch, cap, want):
    _fake_cuda(monkeypatch, cap)
    assert R.fma_only("cuda:0") is want
    assert R.fma_only("cpu") is False


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_config_takes_the_fma_rule_below_sm80(monkeypatch, dtype):
    """Below sm_80 every dtype and precision gets FMA_RULE (strict float32 products: no TF32 units);
    from sm_80 on the tile rules are unchanged."""
    a = (dtype, ROW["T"], ROW["k"], ROW["E"], ROW["H"], ROW["I"])
    _fake_cuda(monkeypatch, (8, 9))
    assert R.config(*a, device="cuda:0") == R.config(*a)
    assert R.config(*a).get("rule", "mma") == "mma"
    _fake_cuda(monkeypatch, (7, 5))
    for tf32 in (False, True):
        cfg = R.config(*a, tf32, device="cuda:0")
        assert cfg["rule"] == "fma" and cfg["BM"] == 64 and cfg["BK"] == 16, cfg
    assert R._prec(torch.float32, True, fma=True) == "ieee"
    x = torch.empty(2, 2)
    assert R._tf32_allowed(x) is False                     # a CPU tensor, as before


def test_expert_parallel_passes_the_device_to_config():
    import inspect

    from truestar.moe import expert_parallel as EP
    src = inspect.getsource(EP)
    calls = [ln for ln in src.splitlines() if "R.config(" in ln]
    assert calls and all("device=" in c for c in calls), calls


# ----------------------------------------------------------------------------- sm_75 structure (compile only)

_SIG = {
    "up": {"x_ptr": "*T", "order_ptr": "*i64", "te_ptr": "*i32", "tr_ptr": "*i64", "off_ptr": "*i64", "gu_ptr": "*T",
           "a_ptr": "*T", "h_ptr": "*T", "H": "i32", "I": "i32", "KS": "i32", "s_x": "i32", "s_ge": "i32",
           "s_gn": "i32", "s_a": "i32", "s_h": "i32", "s_gk": "i32"},
    "rows": {"a_ptr": "*T", "order_ptr": "*i64", "w_ptr": "*fp32", "te_ptr": "*i32", "tr_ptr": "*i64",
             "off_ptr": "*i64", "b_ptr": "*T", "c_ptr": "*T", "h_ptr": "*T", "NOUT": "i32", "KD": "i32", "KS": "i32",
             "I": "i32", "s_a": "i32", "s_be": "i32", "s_bn": "i32", "s_bk": "i32", "s_c": "i32", "s_h": "i32"},
    "wgrad": {"p_ptr": "*T", "q_ptr": "*T", "order_ptr": "*i64", "w_ptr": "*fp32", "off_ptr": "*i64", "o_ptr": "*T",
              "MD": "i32", "ND": "i32", "KS": "i32", "s_p": "i32", "s_q": "i32", "s_oe": "i32", "s_om": "i32"},
}
# every launch variant of the tiles method (forward and backward)
_VARIANTS = [
    ("up", dict(ACT=0, SAVE_H=True)), ("up", dict(ACT=1, SAVE_H=False)),
    ("rows", dict(GATHER=False, EPI=0, ACT=0)), ("rows", dict(GATHER=True, EPI=1, ACT=0)),
    ("rows", dict(GATHER=True, EPI=1, ACT=2)),
    ("wgrad", dict(P_GATHER=True, Q_GATHER=False)), ("wgrad", dict(P_GATHER=False, Q_GATHER=True)),
]
_TY = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}


def _sm75_tools():
    try:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.backends.nvidia.compiler import get_ptxas
        from triton.compiler import ASTSource
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Triton's NVIDIA compiler is not available ({exc})")
    if R.triton is None:
        pytest.skip("Triton is not importable by truestar.moe.routed")
    try:
        p = get_ptxas(75)
    except TypeError:
        p = get_ptxas()
    path = getattr(p, "path", p)
    if not path or not os.path.exists(path):
        pytest.skip("no ptxas bundled with Triton")
    return triton, GPUTarget, ASTSource, path


def _compile_sm75(kernel: str, const: dict, dtype, launch: dict):
    """(spill bytes, registers, mma.sync count) of one kernel variant compiled for sm_75 with Triton's
    own ptxas flags (--fmad=false, as enable_fp_fusion=False)."""
    triton, GPUTarget, ASTSource, ptxas = _sm75_tools()
    fn = {"up": R._up_kernel, "rows": R._rows_kernel, "wgrad": R._wgrad_kernel}[kernel]
    sig = {a: (t.replace("T", _TY[dtype]) if t == "*T" else t) for a, t in _SIG[kernel].items()}
    sig.update({a: "constexpr" for a in const})
    src = ASTSource(fn=fn, signature=sig, constexprs={(fn.arg_names.index(a),): v for a, v in const.items()})
    k = triton.compile(src, target=GPUTarget("cuda", 75, 32),
                       options=dict(num_warps=launch["num_warps"], num_stages=launch["num_stages"],
                                    enable_fp_fusion=False))
    ptx = k.asm["ptx"]
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "k.ptx")
        with open(f, "w") as fh:
            fh.write(ptx)
        r = subprocess.run([ptxas, "--fmad=false", "-v", "--gpu-name=sm_75", f, "-o", os.path.join(d, "k.cubin")],
                           capture_output=True, text=True, timeout=600)
    text = r.stdout + r.stderr
    assert r.returncode == 0, text[-2000:]
    sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", text)
    rg = re.search(r"Used (\d+) registers", text)
    return int(sp.group(1)) + int(sp.group(2)), int(rg.group(1)), len(re.findall(r"mma\.sync", ptx))


def _launch(cfg: dict, kernel: str, var: dict, prec: str):
    if kernel == "up":
        return dict(var, PREC=prec, BM=cfg["BM"], BN=cfg["up"]["BN"], BK=cfg["BK"], SUB=1), cfg["up"]
    if kernel == "rows":
        # the launch routed itself makes: the activation backward variant (EPI 1) is the da launch,
        # cfg.get("da", cfg["rows"]) in _backward_tiles
        rc = cfg.get("da", cfg["rows"]) if var.get("EPI") == 1 else cfg["rows"]
        return dict(var, PREC=prec, BM=cfg["BM"], BN=rc["BN"], BK=cfg["BK"], SUB=1), rc
    wg = cfg["wg"]
    return dict(var, PREC=prec, BM=wg["BM"], BN=wg["BN"], BK=wg["BK"]), wg


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sm75_fma_rule_compiles_every_kernel_without_spills(monkeypatch, dtype):
    _fake_cuda(monkeypatch, (7, 5))
    cfg = R.config(dtype, ROW["T"], ROW["k"], ROW["E"], ROW["H"], ROW["I"], device="cuda:0")
    rows = []
    for kernel, var in _VARIANTS:
        const, launch = _launch(cfg, kernel, var, "ieee")
        spill, regs, mma = _compile_sm75(kernel, const, dtype, launch)
        rows.append((kernel, var, spill, regs, mma))
    assert all(sp == 0 for _, _, sp, _, _ in rows), rows
    assert all(m == 0 for *_, m in rows), rows          # FMA code: Triton emits no tensor core dot for sm_75


def test_sm75_tensor_core_tiles_spill_at_the_t4_row():
    """The cause of the slow T4 row: the tensor core tiles compiled for sm_75 (float16) spill."""
    cfg = R.config(torch.float16, ROW["T"], ROW["k"], ROW["E"], ROW["H"], ROW["I"])
    spills = {}
    for kernel, var in (("up", dict(ACT=0, SAVE_H=True)), ("rows", dict(GATHER=False, EPI=0, ACT=0)),
                        ("wgrad", dict(P_GATHER=True, Q_GATHER=False))):
        const, launch = _launch(cfg, kernel, var, "ieee")
        spills[kernel] = _compile_sm75(kernel, const, torch.float16, launch)[0]
    assert all(v > 0 for v in spills.values()), spills


# ----------------------------------------------------------------------------- CUDA

_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and R.available()), reason="needs CUDA and Triton")


def _args(T, E, H, inter, k, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g, dtype=torch.float64)
    w, idx = torch.softmax(torch.randn(T, E, generator=g, dtype=torch.float64), -1).topk(k, -1)
    gu = torch.randn(E, 2 * inter, H, generator=g, dtype=torch.float64) / H ** 0.5
    dn = torch.randn(E, H, inter, generator=g, dtype=torch.float64) / inter ** 0.5
    idx[:, 0] = torch.where(idx[:, 0] == E - 1, torch.zeros_like(idx[:, 0]), idx[:, 0])   # a sparse expert
    dout = torch.randn(T, H, generator=torch.Generator().manual_seed(seed + 5), dtype=torch.float64)
    return x, idx, w, gu, dn, dout


def _step(x, idx, w, gu, dn, dout, act, dtype, cfg=None):
    a = [t.to("cuda", dtype) for t in (x, w, gu, dn)]
    out, _bad, saved = R.forward(a[0], idx.cuda(), a[1], a[2], a[3], act, save=True, cfg=cfg)
    grads = R.backward(dout.to("cuda", dtype), a[0], idx.cuda(), a[1], a[2], a[3], act, saved, cfg=cfg)
    return [out] + list(grads)


@_cuda
def test_cuda_launches_name_the_rule_the_device_takes():
    """Structural proof of the path: one forward and backward launches the tiles kernels under the
    rule of this GPU's architecture (fma below sm_80, mma from sm_80 on), and nothing else."""
    x, idx, w, gu, dn, dout = _args(203, 9, 72, 40, 3, torch.float16)
    R.LAUNCHES.clear()
    _step(x, idx, w, gu, dn, dout, "silu", torch.float16)
    rule = "fma" if R.fma_only("cuda") else "mma"
    assert R.LAUNCHES == {(rule, "up"): 1, (rule, "rows"): 3, (rule, "combine"): 2, (rule, "rowdot"): 1,
                          (rule, "wgrad"): 2}, R.LAUNCHES


@_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_routed_matches_float64_and_reruns_bitwise(dtype):
    """Forward and every gradient against the float64 definition; two runs bitwise equal."""
    from truestar.ir.moe_ops import definition
    x, idx, w, gu, dn, dout = _args(203, 9, 72, 40, 3, dtype)
    leaves = [t.clone().requires_grad_(True) for t in (x, w, gu, dn)]
    ref = definition(leaves[0], idx, leaves[1], leaves[2], leaves[3], "gelu")
    ref.backward(dout)
    a, b = _step(x, idx, w, gu, dn, dout, "gelu", dtype), _step(x, idx, w, gu, dn, dout, "gelu", dtype)
    assert all(torch.equal(p, q) for p, q in zip(a, b))
    bound = 2e-6 if dtype == torch.float32 else 3e-2
    want = [ref.detach()] + [leaves[0].grad, leaves[1].grad, leaves[2].grad, leaves[3].grad]
    for nm, got, ref_ in zip(("out", "dx", "dw", "dgu", "ddn"), a, want):
        assert (got.double().cpu() - ref_).abs().max() <= bound * ref_.abs().max(), nm


@_cuda
@pytest.mark.skipif(not (torch.cuda.is_available() and R.fma_only("cuda")), reason="an FMA only GPU (below sm_80)")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_fma_rule_bits_equal_the_tensor_core_tiles(dtype):
    """On an FMA only GPU each output element is one fused multiply add chain over the reduction
    index in order, so the FMA rule's tiles give the bits the tensor core tiles give there."""
    x, idx, w, gu, dn, dout = _args(203, 9, 72, 40, 3, dtype)
    a = _step(x, idx, w, gu, dn, dout, "silu", dtype)
    b = _step(x, idx, w, gu, dn, dout, "silu", dtype, cfg=R.config(dtype, 203, 3, 9, 72, 40))
    for nm, p, q in zip(("out", "dx", "dw", "dgu", "ddn"), a, b):
        assert torch.equal(p, q), nm
