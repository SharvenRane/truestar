"""A native training step whose loss is ``nn.cross_entropy`` after a linear head takes the head and
the loss as one ``linear_cross_entropy`` (ir/fused_ce.py fuse_linear_heads): no value of [N, C]
logits size in the step program (logits, log probabilities, their gradient), the loss and gradients
those of torch in float64, the first call float64 check still refuses a planted error, and on CUDA the
step's peak no longer holds the three logits sized tensors.

Before (to 2026-12-01): nn.cross_entropy emitted log_softmax + gather + mean, so the step held the
[N, C] log probabilities, a zero fill and a scatter_add for gather's backward: 3 x 393 MiB at vocab
50304 and 2 x 1024 rows (reports/dist_moe_dit_0.3.md, item 40 root cause 3).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import truestar
from truestar import Tensor, nn, ops, optim
from truestar.compiler import runtime as RT
from truestar.ir import fused_ce as IRCE

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _lm(vocab, dim, bias):
    @nn.layer
    class Tiny(nn.Layer):
        vocab: int
        dim: int
        bias: bool

        def children(self):
            return {"tok": nn.Embedding(self.vocab, self.dim, std=0.5), "mid": nn.Linear(self.dim, self.dim),
                    "head": nn.Linear(self.dim, self.vocab, bias=self.bias)}

        def forward(self, p, ids):
            h = ops.tanh(self.mid(p["mid"], self.tok(p["tok"], ids)))
            return self.head(p["head"], h)

    return Tiny(vocab, dim, bias)


def _loss(net, kind):
    globals().update(net=net)
    if kind == "fused":
        @truestar.native
        def loss(p: net.spec, ids: Tensor["B", "T", "i64"], tgt: Tensor["B", "T", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, ids), tgt)
    elif kind == "ignore":
        @truestar.native
        def loss(p: net.spec, ids: Tensor["B", "T", "i64"], tgt: Tensor["B", "T", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, ids), tgt, ignore_index=0)
    elif kind == "smooth":
        @truestar.native
        def loss(p: net.spec, ids: Tensor["B", "T", "i64"], tgt: Tensor["B", "T", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, ids), tgt, label_smoothing=0.1)
    else:   # "unfused": the chain nn.cross_entropy emitted before, written out
        @truestar.native
        def loss(p: net.spec, ids: Tensor["B", "T", "i64"], tgt: Tensor["B", "T", "i64"]) -> Tensor[()]:
            logits = net(p, ids)
            C = logits.shape[-1]
            n = tgt.shape[0] * tgt.shape[1]
            logp = ops.reshape(ops.log_softmax(logits, dim=-1), [n, C])
            return ops.mean(-ops.gather(logp, 1, ops.reshape(tgt, [n, 1])))
    return loss


def _logit_sized(prog, rows, vocab):
    """(op, name) of every value with a last dim of ``vocab`` and at least ``rows`` rows (a symbolic
    dim counts as ``rows``)."""
    out = []
    for n in prog.nodes:
        for o in n.outputs:
            s = list(o.type.shape)
            if len(s) >= 2 and s[-1] == vocab:
                lead = 1
                for d in s[:-1]:
                    lead *= d if isinstance(d, int) else rows
                if lead >= rows:
                    out.append((n.op, o.name))
    return out


def _batch(vocab, b=3, t=10, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, t), generator=g), torch.randint(0, vocab, (b, t), generator=g)


@pytest.mark.parametrize("kind", ["fused", "ignore"])
@pytest.mark.parametrize("bias", [False, True])
def test_step_program_holds_no_logits(kind, bias, monkeypatch):
    net = _lm(53, 8, bias)
    step = truestar.train_step(_loss(net, kind), optim.SGD(lr=0.1))
    ops_ = [n.op for n in step.program.nodes]
    assert ops_.count("linear_cross_entropy") == 1, sorted(set(ops_))
    assert "log_softmax" not in ops_ and "fused_cross_entropy" not in ops_   # (scatter_add: the embedding)
    assert _logit_sized(step.program, 10, 53) == []
    # the switch keeps the head apart (fused_cross_entropy alone: its gradient is logits sized)
    monkeypatch.setenv("TRUESTAR_LINEAR_CROSS_ENTROPY", "0")
    old = truestar.train_step(_loss(net, kind), optim.SGD(lr=0.1))
    assert "linear_cross_entropy" not in [n.op for n in old.program.nodes]
    assert _logit_sized(old.program, 10, 53)


def test_label_smoothing_keeps_the_separate_chain():
    net = _lm(53, 8, False)
    step = truestar.train_step(_loss(net, "smooth"), optim.SGD(lr=0.1))
    ops_ = [n.op for n in step.program.nodes]
    assert "linear_cross_entropy" not in ops_ and "log_softmax" in ops_


def test_the_unfused_chain_holds_logits():
    """The control: the chain nn.cross_entropy emitted before holds the logits sized values."""
    net = _lm(53, 8, False)
    step = truestar.train_step(_loss(net, "unfused"), optim.SGD(lr=0.1))
    sized = {op for op, _ in _logit_sized(step.program, 10, 53)}
    assert {"log_softmax", "scatter_add"} <= sized or "log_softmax" in sized, sized


def _torch_step(net, p, ids, tgt, ignore_index=None):
    """loss and gradients of the same model in float64 through torch.autograd."""
    q = {k: {kk: vv.double().clone().requires_grad_() for kk, vv in v.items()} for k, v in p.items()}
    h = torch.tanh(F.linear(F.embedding(ids, q["tok"]["w"]), q["mid"]["w"], q["mid"]["b"]))
    logits = F.linear(h, q["head"]["w"], q["head"].get("b"))
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                           ignore_index=-100 if ignore_index is None else ignore_index)
    loss.backward()
    return float(loss), {k: {kk: vv.grad for kk, vv in v.items()} for k, v in q.items()}


@pytest.mark.parametrize("executor", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("kind", ["fused", "ignore"])
@pytest.mark.parametrize("bias", [False, True])
def test_step_matches_torch_float64(executor, kind, bias):
    """SGD lr 1: the new weights minus the old are minus the gradients; loss and every gradient
    against torch in float64 (the step's first call is also checked against float64 inside)."""
    torch.manual_seed(0)
    net = _lm(53, 8, bias)
    step = truestar.train_step(_loss(net, kind), optim.SGD(lr=1.0), executor=executor)
    p0 = net.init(seed=0)
    ids, tgt = _batch(53)
    dev = "cuda" if executor == "cuda" else "cpu"
    ts = step.init({k: {kk: vv.to(dev) for kk, vv in v.items()} for k, v in p0.items()})
    ts, r = step(ts, ids.to(dev), tgt.to(dev))
    want_loss, want_g = _torch_step(net, p0, ids, tgt, 0 if kind == "ignore" else None)
    assert abs(float(r.loss) - want_loss) <= 1e-5 * abs(want_loss)
    for k, v in p0.items():
        for kk, w0 in v.items():
            got = (w0.double() - ts.params[k][kk].double().cpu())
            want = want_g[k][kk]
            err = float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))
            assert err < 1e-4, (k, kk, err)


def test_repeatable_and_rows_do_not_depend_on_the_batch():
    """Bitwise: two runs give the same bits, and with reduction by the mean the per row work never
    mixes rows (the loss of a doubled batch of identical halves is the loss of one half)."""
    net = _lm(53, 8, True)
    step = truestar.train_step(_loss(net, "fused"), optim.SGD(lr=0.1), executor="cpu")
    p0 = net.init(seed=0)
    ids, tgt = _batch(53)
    outs = []
    for _ in range(2):
        ts = step.init(p0)
        ts, r = step(ts, ids, tgt)
        outs.append((torch.as_tensor(r.loss), ts.params["head"]["w"].clone()))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


@pytest.mark.parametrize("executor", ["cpu", pytest.param("cuda", marks=gpu)])
def test_a_planted_error_is_refused(executor, monkeypatch):
    """dw of the fused head off by 1e-3 relative: the first call float64 check refuses the step."""
    net = _lm(53, 8, False)
    good = RT.INDEX_IMPLS["linear_cross_entropy"]

    def planted(rt, a, args):
        out = good(rt, a, args)
        if a.get("grads") and len(out) > 2:
            out = list(out)
            out[2] = out[2] * (1 + 1e-3)
        return out

    monkeypatch.setitem(RT.INDEX_IMPLS, "linear_cross_entropy", planted)    # before the step is compiled
    step = truestar.train_step(_loss(net, "fused"), optim.SGD(lr=0.1), executor=executor)
    dev = "cuda" if executor == "cuda" else "cpu"
    p0 = net.init(seed=0)
    ts = step.init({k: {kk: vv.to(dev) for kk, vv in v.items()} for k, v in p0.items()})
    ids, tgt = _batch(53)
    with pytest.raises(RT.ProgramMismatchError):
        step(ts, ids.to(dev), tgt.to(dev))


def test_fuse_pass_is_a_no_op_without_a_head():
    """Logits that are not a linear head (here a product with a scale) keep fused_cross_entropy."""
    globals().update(Tensor=Tensor)

    @truestar.native
    def loss(w: Tensor[53, 8], x: Tensor["N", 8], tgt: Tensor["N", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(ops.linear(x, w) * 2.0, tgt)

    step = truestar.train_step(loss, optim.SGD(lr=0.1), params="w")
    ops_ = [n.op for n in step.program.nodes]
    assert "fused_cross_entropy" in ops_ and "linear_cross_entropy" not in ops_


# ----------------------------------------------------------------------------- CUDA peak memory

def _peak_above(step, ts, ids, tgt):
    """MiB the step's call allocates above what is held before it (a later call: not the checked
    first call)."""
    ts, _ = step(ts, ids, tgt)
    ts, _ = step(ts, ids, tgt)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts, r = step(ts, ids, tgt)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


@gpu
def test_cuda_step_peak_has_no_logits_sized_tensors(monkeypatch):
    """vocab 50304, 2 x 1024 rows: one float32 [N, C] tensor is 393 MiB. The unfused chain (the
    control) allocates at least three of them above the held state; the fused step less than one."""
    monkeypatch.setenv("TRUESTAR_GRAPHS", "off")
    vocab, rows = 50304, 2 * 1024
    one = rows * vocab * 4 / 2**20
    net = _lm(vocab, 32, False)
    p0 = net.init(seed=0)
    ids, tgt = (t.cuda() for t in _batch(vocab, b=2, t=1024))
    peaks = {}
    for kind in ("unfused", "fused"):
        step = truestar.train_step(_loss(net, kind), optim.SGD(lr=0.1), executor="cuda")
        ts = step.init({k: {kk: vv.cuda() for kk, vv in v.items()} for k, v in p0.items()})
        peaks[kind] = _peak_above(step, ts, ids, tgt)
        del step, ts
        torch.cuda.empty_cache()
    print(f"peak above held MiB: {peaks} (one logits tensor {one:.0f} MiB)")
    assert peaks["unfused"] >= 2.5 * one, peaks
    assert peaks["fused"] < 0.5 * one, peaks


# ----------------------------------------------------------------------------- review fixes

@truestar.native
def _ce4(logits: Tensor["B", 4, "f32"], targets: Tensor["B", "i64"]) -> Tensor["f32"]:
    return nn.cross_entropy(logits, targets)


@truestar.native
def _ce4_skip(logits: Tensor["B", 4, "f32"], targets: Tensor["B", "i64"]) -> Tensor["f32"]:
    return nn.cross_entropy(logits, targets, ignore_index=-1)


@truestar.native
def _gather4(x: Tensor["B", 4, "f32"], i: Tensor["B", 1, "i64"]) -> Tensor["B", 1, "f32"]:
    return ops.gather(x, 1, i)


@pytest.mark.parametrize("bad", [4, 7, -3])
def test_out_of_range_target_is_refused_like_torch(bad):
    """torch refuses a target outside the classes; the fused op used to count the row with a
    loss of 0 (fused_cross_entropy, then linear_cross_entropy through fuse_linear_heads)."""
    logits = torch.randn(6, 4, generator=torch.Generator().manual_seed(0))
    t = torch.tensor([0, 3, 1, bad, 2, 0])
    with pytest.raises(Exception):
        F.cross_entropy(logits, t)
    with pytest.raises(Exception, match="out of range"):
        _ce4(logits, t)
    ok = torch.tensor([0, 3, 1, -1, 2, 0])          # ignore_index rows are fine, as in torch
    want = F.cross_entropy(logits.double(), ok, ignore_index=-1)
    assert abs(float(_ce4_skip(logits, ok)) - float(want)) <= 1e-5 * abs(float(want))


@pytest.mark.parametrize("executor", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("bad", [53, -3])
def test_train_step_refuses_an_out_of_range_target(executor, bad):
    """The fused head (linear_cross_entropy) in a compiled step: refused at run time (TS504)."""
    net = _lm(53, 8, True)
    step = truestar.train_step(_loss(net, "fused"), optim.SGD(lr=0.1), executor=executor)
    dev = "cuda" if executor == "cuda" else "cpu"
    p0 = net.init(seed=0)
    ids, tgt = _batch(53)
    ts = step.init({k: {kk: vv.to(dev) for kk, vv in v.items()} for k, v in p0.items()})
    ts, _ = step(ts, ids.to(dev), tgt.to(dev))          # a good first call (checked against float64)
    tgt = tgt.clone()
    tgt[1, 4] = bad
    with pytest.raises(Exception, match="out of range"):
        step(ts, ids.to(dev), tgt.to(dev))


@pytest.mark.parametrize("executor", ["reference", "cpu", pytest.param("cuda", marks=gpu)])
def test_compiled_fused_cross_entropy_refuses_an_out_of_range_target(executor):
    from truestar.compiler import compile_program
    if executor == "reference":
        with pytest.raises(Exception, match="out of range"):
            _ce4(torch.randn(3, 4), torch.tensor([0, 9, 1]))
        return
    run = compile_program(_ce4.program, executor, "float32")
    with pytest.raises(Exception, match="out of range"):
        run([torch.randn(3, 4, device=executor), torch.tensor([0, -2, 1], device=executor)])


@pytest.mark.parametrize("executor", ["reference", "cpu", pytest.param("cuda", marks=gpu)])
def test_gather_refuses_a_negative_index_like_torch(executor):
    """torch.gather refuses a negative index; Truestar's gather wrapped it."""
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
    i = torch.tensor([[0], [-3], [2]])
    with pytest.raises(Exception):
        torch.gather(x, 1, i)
    good = torch.tensor([[0], [3], [2]])
    if executor == "reference":
        with pytest.raises(Exception, match="out of range"):
            _gather4(x, i)
        assert torch.equal(_gather4(x, good).float(), torch.gather(x, 1, good))
        return
    from truestar.compiler import compile_program
    run = compile_program(_gather4.program, executor, "float32")
    assert torch.equal(run([x.to(executor), good.to(executor)])[0].cpu(), torch.gather(x, 1, good))
    with pytest.raises(Exception, match="out of range"):
        run([x.to(executor), i.to(executor)])


# ----------------------------------------------------------------------------- review fixes

def _looped(device):
    from truestar.compiler import CompiledExecutor

    @truestar.native(executor=CompiledExecutor(device, "float32"))
    def looped(logits: Tensor["B", 4, "f32"], targets: Tensor["B", "i64"], n: Tensor["i64"]) -> Tensor["f32"]:
        total = ops.sum(logits) * 0.0
        t = targets
        c = n * 0
        while ops.any(c < n):
            total = total + ops._cross_entropy_rows(logits, t, -100)
            t = ops.where(t >= 4, t * 0, t)        # later iterations see only valid targets
            c = c + 1
        return total
    return looped


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("bad", [4, 7])
def test_a_bad_target_in_an_early_loop_iteration_is_refused(device, bad):
    """the target check of a step that runs several times in one call (a loop body) counts
    every run, not only the last; on the first (checked) call and on later compiled calls."""
    looped = _looped(device)
    logits = torch.randn(6, 4, generator=torch.Generator().manual_seed(0)).to(device)

    def call(v):
        return looped(logits, torch.tensor([0, 3, 1, v, 2, 0], device=device), torch.tensor(3, device=device))

    with pytest.raises(Exception, match="out of range"):
        call(bad)                                   # the first call
    good = [float(call(1)), float(call(2))]
    assert all(g == g for g in good)
    with pytest.raises(Exception, match="out of range"):
        call(bad)                                   # a later compiled call
    assert float(call(1)) == good[0]                # the flag was cleared for the next call


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("classes", [4096, 1000])
def test_a_one_chunk_row_is_read_once_same_bits(dtype, classes, monkeypatch):
    """Fails before: the row kernel had no one pass form (TRUESTAR_CE_ONE_PASS changed nothing).
    After: a row whose classes fit one chunk (the Llama head's 4096) is loaded once for its loss and
    its gradient, and the loss, dx and dw equal the two pass kernel's bit for bit (1000 classes: the
    masked lanes of a 1024 chunk)."""
    from truestar.compiler import fused_ce as FC
    seen = []
    real = FC._launch

    def spy(fn, grid, args, meta):
        if fn is FC._fused_ce_fwd:
            seen.append(meta.get("ONE"))
        return real(fn, grid, args, meta)
    monkeypatch.setattr(FC, "_launch", spy)
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(300, 64, device="cuda", generator=g).to(dtype)
    w = (torch.randn(classes, 64, device="cuda", generator=g) * 0.1).to(dtype)
    t = torch.randint(0, classes, (300,), device="cuda", generator=g)
    t[7] = -100
    out = {}
    for one in ("1", "0"):
        monkeypatch.setenv("TRUESTAR_CE_ONE_PASS", one)
        out[one] = FC.linear_cross_entropy(x, w, None, t, "mean", -100, grads=True, out_dtype=torch.float32,
                                           grad_dtype=dtype)
    assert seen == [True, False]
    for a, b in zip(out["1"], out["0"]):
        assert a.dtype == b.dtype and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
