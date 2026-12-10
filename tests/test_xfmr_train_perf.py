"""Transformer training step speedups (docs/TRAINING.md, "Transformer training step, profiled").

* ``cat`` and constant ``full`` lowered by kernel rules (compiler/coverage_rules.py): a rotary
  embedding and a slice gradient fuse into their readers; results checked against float64.
* the gradient norm and the non finite check reduce every matrix as rows (train/optim.py).
* the embedding gradient's row scatter (compiler/gather_native.py ``_scatter_rows``): one program per
  output row, bitwise equal to the column walker it replaces.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import pytest
import torch

from truestar import ir
from truestar.compiler import gather_native as GN

CUDA = torch.cuda.is_available() and GN.backend_for("cuda") == "triton"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _g(seed):
    return torch.Generator().manual_seed(seed)


# ----------------------------------------------------------------------------- the row scatter


def _column_walker(x, i, src):
    """The scatter by the column walker kernel (the path before the row scatter)."""
    saved = GN._scatter_rows
    GN._scatter_rows = lambda *a: False
    try:
        return GN.scatter_add({"dim": 0}, [x, i, src], "triton")
    finally:
        GN._scatter_rows = saved


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("N,C,M", [(300, 64, 1000), (8192, 1024, 4096), (50, 33, 700)])
def test_row_scatter_is_bitwise_the_column_walker(dtype, N, C, M):
    x = torch.randn(N, C, generator=_g(0), dtype=torch.float64).to(dtype).cuda()
    ids = torch.randint(-N, N, (M,), generator=_g(1))
    ids[: M // 3] = 7                       # many repeats of one row
    i = ids.cuda()[:, None].expand(M, C)    # the embedding gradient's index: one id per source row
    src = torch.randn(M, C, generator=_g(2), dtype=torch.float64).to(dtype).cuda()
    rows = GN.scatter_add({"dim": 0}, [x, i, src], "triton")
    cols = _column_walker(x, i, src)
    assert rows is not None and cols is not None
    assert int(rows[1].cpu()[0]) == 0
    assert torch.equal(rows[0], cols[0])
    again = GN.scatter_add({"dim": 0}, [x, i, src], "triton")[0]
    assert torch.equal(rows[0], again)
    want = x.double().index_add(0, ids.cuda() % N, src.double())
    assert (rows[0].double() - want).abs().max().item() <= 1e-4 * (want.abs().max().item() + 1)


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
def test_row_scatter_flags_an_out_of_range_id():
    x = torch.zeros(10, 4, device="cuda")
    ids = torch.zeros(300, dtype=torch.int64)
    ids[5] = 10
    out = GN.scatter_add({"dim": 0}, [x, ids.cuda()[:, None].expand(300, 4), torch.ones(300, 4, device="cuda")],
                         "triton")
    assert int(out[1].cpu()[0]) == 1


# ----------------------------------------------------------------------------- cat and full kernels


class Rope(torch.nn.Module):
    def forward(self, x, cos, sin):
        h = x.shape[-1] // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
        return (x * cos + rot * sin).square().sum()


def _rope_bounds(x, cos, sin):
    """Worst case float32 error bounds of Rope's outputs, derived (u = 2^-24, gamma_m = m u / (1 - m u),
    Higham's bounds for products and sums in any order): y = x cos + rot(x) sin is within gamma_3 Ty of
    its exact value, Ty = |x cos| + |rot(x)| |sin|; the loss sum(y^2) of N terms within gamma_(N+5) sum(Ty^2)
    (square 1, the sum of N terms in any order N - 1, y 3, products of the gammas folded in); the
    gradient 2 y cos + rot^T(2 y sin) within gamma_6 of 2 Ty |cos| + |rot|^T(2 Ty |sin|) per element
    (y 3, the times 2 exact, a product 1, the add 1, one spare). Before (12-03) a fixed 1e-5 was used,
    under one float32 rounding of a loss near 1666 (its spacing is 1.2e-4): it passed on x86's torch.randn
    draw by luck and failed on aarch64's (OVH ATEN_CPU_CAPABILITY=default reproduces those draws)."""
    x, cos, sin = x.double(), cos.double(), sin.double()
    u = 2.0 ** -24

    def gamma(m):
        return m * u / (1 - m * u)
    h = x.shape[-1] // 2

    def abs_rot(v):                          # |rot(v)| and |rot^T(v)|: the halves swapped, signs dropped
        return torch.cat([v[..., h:].abs(), v[..., :h].abs()], dim=-1)
    ty = (x * cos).abs() + abs_rot(x) * sin.abs()
    n = ty.numel()
    loss = torch.tensor(gamma(n + 5) * float((ty * ty).sum()), dtype=torch.float64)
    grad = gamma(6) * (2 * ty * cos.abs() + abs_rot(2 * ty * sin.abs()))
    return [loss, grad]


def _rope_program():
    x = torch.randn(2, 3, 16, 8, generator=_g(3))
    cos, sin = torch.randn(16, 8, generator=_g(4)), torch.randn(16, 8, generator=_g(5))
    prog = ir.import_module(Rope(), (x, cos, sin))
    return prog, (x, cos, sin)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_rope_cat_is_a_kernel_and_matches_float64(device, monkeypatch):
    from truestar.compiler import compile_program
    prog, args = _rope_program()
    # the gradient program has cat(dy, zeros) for each slice: full is a constant inside the kernel
    gprog = ir.grad(prog, wrt=[prog.inputs[0].name])
    for p, a in ((prog, args), (gprog, args)):
        cp = compile_program(p, device=device, dtype="float32")
        kinds = {(type(s).__name__, s.nodes[0].op if s.nodes else "") for s in cp.plan.steps}
        assert ("ImplStep", "cat") not in kinds and ("CreateStep", "full") not in kinds
        got = cp([t.to(device) for t in a])
        assert cp.verified
        ref = ir.run(p, *[t.double() for t in a])
        bounds = _rope_bounds(*a)
        for g, r, b in zip(got if isinstance(got, (list, tuple)) else [got], ref, bounds):
            err = (g.double().cpu() - r).abs()
            assert bool((err <= b).all()), (err.max().item(), b.max().item())
    from truestar.compiler import lower as LW
    monkeypatch.setattr(LW, "KERNEL_CAT", False)
    cp = compile_program(prog, device=device, dtype="float32")
    assert any(type(s).__name__ == "ImplStep" and s.nodes[0].op == "cat" for s in cp.plan.steps)


# ----------------------------------------------------------------------------- row reductions


def test_gradient_norm_reduces_a_matrix_in_two_kernels():
    from truestar.ir.core import Builder
    from truestar.train.edit import Editor
    from truestar.train.optim import ROW, any_nonfinite, global_norm
    b = Builder("n")
    g = b.input("g", torch.float32, (64, 2 * ROW // 64 * 3))
    e = Editor(b.build([g]), "n")
    norm = global_norm(e, [g])
    flag = any_nonfinite(e, [g])
    prog = e.build([norm, flag])
    ops = [n.op for n in prog.nodes]
    assert ops.count("reshape") == 0           # no copy of a gradient stored transposed
    assert ops.count("sum") == 2 and ops.count("any") == 2
    x = torch.randn(64, 2 * ROW // 64 * 3, generator=_g(6))
    x[3, 5] = float("inf")
    n_, f_ = ir.run(prog, x.double())
    assert bool(f_) and torch.isinf(n_)
    x[3, 5] = 1.0
    n_, f_ = ir.run(prog, x.double())
    assert not bool(f_) and abs(float(n_) - float(x.double().norm())) < 1e-9


# ----------------------------------------------------------------------------- attention backward dq


def _fixed(call):
    """A direct ``_triton`` launch at the shared tile table and a fixed stage count; a skip where that
    fixed launch is over this GPU's shared memory (RTX 5060 laptop, T4): the product path
    (attention_grad) fits it and is checked by test_attention_backward_is_two_ownership_kernels."""
    try:
        return call()
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "OutOfResources":
            pytest.skip(f"the fixed launch needs more shared memory than this GPU has: {e}")
        raise


_ALLOC_CHILD = r"""
import json, sys
import torch
from truestar.compiler import attention_bwd as AB
causal, T, D, dtype = sys.argv[1] == "1", int(sys.argv[2]), int(sys.argv[3]), getattr(torch, sys.argv[4])
g = torch.Generator().manual_seed(T + D)
B, H = 2, 3
q, k, v, do = (torch.randn((B, T, H, D), generator=g).cuda().to(dtype).transpose(1, 2) for _ in range(4))
o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal).contiguous()
do = do.contiguous()
try:
    AB._triton(q, k, v, o, do, D ** -0.5, causal, False, num_stages=1)          # compiles the kernels
except Exception as e:  # noqa: BLE001
    if type(e).__name__ == "OutOfResources":
        print(json.dumps({"skip": str(e)}))
        sys.exit(0)
    raise
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
base = torch.cuda.memory_allocated()
AB._triton(q, k, v, o, do, D ** -0.5, causal, False, num_stages=2)
torch.cuda.synchronize()
print(json.dumps({"extra": torch.cuda.max_memory_allocated() - base}))
"""


def _allocated_extra_in_a_fresh_process(causal, T, D, dtype):
    """The allocated peak of the measured call in a process of its own: its caching allocator holds no
    block an earlier test left, so the peak is what this call costs a user."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-c", _ALLOC_CHILD, "1" if causal else "0", str(T), str(D),
                        str(dtype).replace("torch.", "")], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if "skip" in got:
        pytest.skip(f"the fixed launch needs more shared memory than this GPU has: {got['skip']}")
    return got["extra"]


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T,D,dtype", [(77, 64, torch.float32), (200, 40, torch.float32), (256, 128, torch.float32),
                                       (300, 64, torch.bfloat16), (130, 128, torch.float16)])
def test_attention_backward_allocates_nothing_score_sized_and_is_bitwise_at_every_stage_count(causal, T, D, dtype):
    """The backward recomputes the probabilities from q, k, v and the row log sum exp: its only
    temporaries are two float32 rows per head (the kernel before stored the [T, T] score gradients
    of every head). The stage count changes how loads overlap, never a sum's order: the bits are
    the same at 1 and 2 stages and on every call.

    Two measures, one bound: the requested bytes in this process (what the call asks for, blind to
    the caching allocator's blocks) and the allocated peak (what the call costs a user) in a fresh
    process. In process, the allocated peak also counts blocks earlier tests left: the caching
    allocator hands a free block out whole when its rest is under the large pool's 1 MiB split
    minimum, and empty_cache cannot release a free block inside a segment that still holds live
    tensors. In the A10G suite order of 2026-12-09 (docstring_examples through lumen_gpu before this
    file) the 256 x 128 float32 call made the same four requests as alone (out 2359296, ds 1572864,
    two rows of 6144: 3944448 B requested), no kernel had global or profile scratch, every active
    block was its requested size, and the allocated peak read 4141056 B (and 4435968 B on a later
    call), with or without empty_cache: the 196608 B over the request is the unsplit rest of a free
    block (1769472 B would fit) that served the ds request."""
    from truestar.compiler import attention_bwd as AB
    g = torch.Generator().manual_seed(T + D)
    B, H = 2, 3
    q, k, v, do = (torch.randn((B, T, H, D), generator=g).cuda().to(dtype).transpose(1, 2) for _ in range(4))
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal).contiguous()
    do = do.contiguous()
    a = _fixed(lambda: AB._triton(q, k, v, o, do, D ** -0.5, causal, False, num_stages=1))   # compiles the kernels
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rbase = torch.cuda.memory_stats()["requested_bytes.all.current"]
    b = _fixed(lambda: AB._triton(q, k, v, o, do, D ** -0.5, causal, False, num_stages=2))
    torch.cuda.synchronize()
    requested = torch.cuda.memory_stats()["requested_bytes.all.peak"] - rbase
    extra = _allocated_extra_in_a_fresh_process(causal, T, D, dtype)
    out_bytes = 3 * q.numel() * q.element_size()
    rows = 2 * B * H * T * 4
    # float32 also holds the score gradients of the heads it works on, 256 MiB at most (the stored schedule)
    ds = AB.ds_heads(T, B * H, dtype) * T * T * 4 if AB.stores_ds(dtype, T) else 0
    bound = out_bytes + rows + ds + 4 * 512                                              # allocator rounds to 512 B
    assert requested <= bound, (requested, out_bytes, rows, ds)       # what Truestar asks for
    assert extra <= bound, (extra, out_bytes, rows, ds)               # what the allocator handed out
    assert torch.equal(a, b)
    assert torch.equal(a, _fixed(lambda: AB._triton(q, k, v, o, do, D ** -0.5, causal, False)))


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T,D,dtype,tol", [(200, 64, torch.float32, 2e-6), (130, 128, torch.float32, 2e-6),
                                           (300, 64, torch.bfloat16, 2e-2), (130, 128, torch.bfloat16, 2e-2),
                                           (300, 64, torch.float16, 4e-3), (130, 128, torch.float16, 4e-3)])
def test_attention_backward_is_two_ownership_kernels(causal, T, D, dtype, tol):
    """With the forward's log sum exp: dq over query tiles (which owns the row statistics) and dk,
    dv over key tiles, two launches (three before: a row statistics kernel ran first). Without it
    the row statistics kernel still runs first (folding its pass over the keys into dq measured
    slower). Every head dim bucket and dtype has a row in the tile table, and the gradients match
    float64 either way."""
    from truestar.compiler import attention_bwd as AB
    from truestar.ir.attention_grad import reference_grad
    assert set(AB.TILES) == {(dt, d) for dt in (torch.float32, torch.bfloat16, torch.float16) for d in (64, 128)}
    assert set(AB.configs(D, dtype)) == {"q", "kv", "rowstats"} | (
        {"q_ds", "kv_ds"} if dtype == torch.float32 else set())
    g = torch.Generator().manual_seed(T + D + 1)
    B, H = 2, 3
    q, k, v, do = (torch.randn((B, H, T, D), generator=g).cuda().to(dtype) for _ in range(4))
    scale = D ** -0.5
    s = torch.matmul(q.double(), k.double().transpose(-1, -2)) * scale
    if causal:
        s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=s.device).tril(), float("-inf"))
    lse = torch.logsumexp(s, dim=-1).float()
    o = torch.matmul(torch.softmax(s, -1), v.double()).to(dtype)
    want = torch.stack(reference_grad(q.double(), k.double(), v.double(), do.double(), scale, causal))
    for given in (None, lse):
        # the product path fits every GPU (fewer stages, else the smaller tiles where the table is over,
        # an RTX 5060 laptop or a T4): within the bar here, whatever the GPU's shared memory
        fit = AB.attention_grad(q, k, v, o, do, scale, causal, lse=given)
        assert float((fit.double() - want).abs().max() / want.abs().max()) < tol
    for given in (None, lse):
        ev = []
        got = _fixed(lambda: AB._triton(q, k, v, o, do, scale, causal, False, events=ev, lse=given))
        # recompute with lse: before, between, after (two kernels), one more for the row statistics
        # without it; the stored schedule (float32) marks before, after the first dk and dv, at the end
        # (float32 takes the stored schedule under IEEE and x3 products; TRUESTAR_ATTENTION_X3_STORED=0
        # keeps x3 on the recompute schedule)
        stored = AB.stores_ds(dtype, T, prec=AB.precision(dtype, False))
        assert len(ev) == (3 if given is not None or stored else 4)
        err = float((got.double() - want).abs().max() / want.abs().max())
        assert err < tol, (err, given is not None)
        assert torch.equal(got, AB._triton(q, k, v, o, do, scale, causal, False, lse=given))
    if stored:
        # float32 under IEEE products takes the stored schedule (five products per tile pair): its
        # workspace is the row statistics and the score gradients of the heads held at once, 256 MiB at
        # most, and groups of heads give the bits of one group (each head is its own programs).
        assert not AB.stores_ds(torch.bfloat16, T)
        assert not AB.stores_ds(dtype, AB.DS_MAX_T + 1)
        assert AB.workspace_bytes(q, k, v, o, do, has_lse=True) == [B * H * T * 4] * 2 + [B * H * T * T * 4]
        whole = AB._triton(q, k, v, o, do, scale, causal, False, lse=lse)
        old = AB.DS_WORKSPACE_BYTES
        try:
            AB.DS_WORKSPACE_BYTES = 2 * T * T * 4            # two heads at a time: three groups
            assert AB.ds_heads(T, B * H, dtype) == 2
            assert torch.equal(whole, AB._triton(q, k, v, o, do, scale, causal, False, lse=lse))
        finally:
            AB.DS_WORKSPACE_BYTES = old
        plain = AB._triton(q, k, v, o, do, scale, causal, False, lse=lse, use_ds=False)
        assert float((whole.double() - plain.double()).abs().max() / want.abs().max()) < 2 * tol


# ----------------------------------------------------------------------------- recompute rule


class _RmsMlp(torch.nn.Module):
    """An RMSNorm written out (as Llama blocks do) on a linear's 16 bit output: under autocast its
    x / rms is a 16 bit value read by the scale and by two backward kernels."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(32, 64)
        self.w = torch.nn.Parameter(torch.ones(64))
        self.b = torch.nn.Linear(64, 10)

    def forward(self, x):
        h = self.a(x)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w
        return self.b(torch.nn.functional.silu(h))


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mixed_rmsnorm_step_never_recomputes_a_16_bit_value(dtype, monkeypatch):
    """r4 F2: one recompute rule for both the cheap rule and the mixed precision byte rule, with
    the 16 bit guard (a 16 bit value inlined into its float32 readers would skip its rounding).
    A bfloat16 / float16 autocast step with an RMSNorm compiles, every value the rule recomputes
    is 32 bit or a mask, the step verifies against float64 and is bitwise identical run to run."""
    from truestar import train as T
    from truestar.compiler import lower as LW
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    model = _RmsMlp()
    seen = []
    orig = LW.Lowering._recomputable

    def spy(self, lv, readers, mat):
        r = orig(self, lv, readers, mat)
        seen.append((lv.kind, lv.fdtype or self.opts.dtype, r))
        return r
    monkeypatch.setattr(LW.Lowering, "_recomputable", spy)
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(16, 32),))
    step = T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-2, momentum=0.9), params=model,
                              amp=T.AutocastPolicy(dtype))
    cs = CompiledTrainStep(step, "cuda")
    assert cs.cp.opts.mixed
    sixteen = [s for s in seen if s[0] == "f" and s[1] in ("bfloat16", "float16")]
    assert sixteen, sorted(set(seen))
    assert not any(r for _, _, r in sixteen), sixteen
    assert any(r for _, _, r in seen), "the rule still recomputes something"
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(16, 32, generator=g), torch.randint(0, 10, (16,), generator=g)
    runs = []
    for _ in range(2):
        c2 = CompiledTrainStep(step, "cuda")
        loss, norm, nonfinite = c2(x.cuda(), y.cuda(), lr=1e-2)
        assert c2.cp.verified and not bool(nonfinite)
        runs.append((loss.item(), {k: v.clone() for k, v in c2.carried_state().items()}))
    assert runs[0][0] == runs[1][0]
    assert all(torch.equal(runs[0][1][k], runs[1][1][k]) for k in runs[0][1])


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
def test_float16_step_recomputes_float32_values_in_16_bit_and_bool_readers(monkeypatch):
    """r2 follow up of 70d0b65: kernels compute in float32 whatever they store, so a float32 value
    (a float16 step's unscaled gradient, the new momentum) may be computed again by 16 bit and
    bool readers (the overflow skip, the non finite check) instead of being stored; the step still
    verifies against float64."""
    from truestar import train as T
    from truestar.compiler import lower as LW
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))
    seen = []
    orig = LW.Lowering._recomputable

    def spy(self, lv, readers, mat):
        r = orig(self, lv, readers, mat)
        mine = lv.fdtype or self.opts.dtype
        rk = [(x.kind, x.fdtype or self.opts.dtype) for x in readers]
        seen.append((lv.kind, mine, tuple(rk), r))
        return r
    monkeypatch.setattr(LW.Lowering, "_recomputable", spy)
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(16, 32),))
    step = T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-2, momentum=0.9), params=model,
                              amp=T.AutocastPolicy(torch.float16))
    cs = CompiledTrainStep(step, "cuda")
    narrow = [s for s in seen if s[0] == "f" and s[1] == "float32" and s[3]
              and any(k == "b" or (k == "f" and d in ("float16", "bfloat16")) for k, d in s[2])]
    assert narrow, seen
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(16, 32, generator=g), torch.randint(0, 10, (16,), generator=g)
    loss, norm, nonfinite = cs(x.cuda(), y.cuda(), lr=1e-2)
    assert cs.cp.verified and not bool(nonfinite)
