"""GPU memory of a compiled language model training step against PyTorch eager (2026-11-28).

A GPT 2 small step that PyTorch eager runs in 5.3 to 6.1 GiB ran out of a 15 GiB T4 in Truestar:
the step held the [rows, vocab] logits and their gradient, the float64 checks of the first call ran
on the GPU beside the program (11 GiB at a config whose logits are 0.2 GiB), their float64 values
stayed alive in reference cycles afterwards, and the graph capture held two more copies of the
params and moments. Here a small GPT (the same layout, a vocabulary large enough that the logits
are the largest value) must stay within 1.2x of eager's peak in the first, checked call, in the
plain calls after it, and through the CUDA graph capture and its replays.
"""
from __future__ import annotations

import copy
import gc
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

from truestar import ir
from truestar import train as T

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="needs CUDA")

CFG = dict(layers=2, heads=4, d=256, vocab=32768, seq=128, batch=8)
MIB = 2 ** 20
LR, BETAS, WD = 3e-4, (0.9, 0.95), 0.1


class _Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.c_attn, self.attn_proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.c_fc, self.mlp_proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.c_attn(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, S, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_proj(a.transpose(1, 2).reshape(B, S, D))
        return x + self.mlp_proj(F.gelu(self.c_fc(self.ln2(x)), approximate="tanh"))


class _GPT(nn.Module):
    def __init__(self, layers, heads, d, vocab, seq, **_):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([_Block(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        for n, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, 0.0, 0.02)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return F.linear(self.ln_f(x), self.wte.weight)     # head tied to the token embedding


def _batches(n):
    g = torch.Generator().manual_seed(7)
    return torch.randint(0, CFG["vocab"], (n, CFG["batch"], CFG["seq"]), generator=g)


def _clean():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


def _peak(base):
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / MIB


def _eager_peak(model, toks):
    base = _clean()
    m = copy.deepcopy(model).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=BETAS, weight_decay=WD, fused=True)
    losses = []
    for k in range(3):
        x = toks[k].cuda()
        loss = F.cross_entropy(m(x)[:, :-1].reshape(-1, CFG["vocab"]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
    peak = _peak(base)
    del m, opt, loss, x
    return peak, losses


@pytest.fixture(scope="module")
def cold_cache(tmp_path_factory):
    """An empty Truestar cache: with the verdicts of an earlier run on disk the first call launches
    no kernel check, so its peak says nothing (the test passed or failed by what ran before it)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TRUESTAR_CACHE_DIR", str(tmp_path_factory.mktemp("kcache")))
        yield


@pytest.fixture(scope="module")
def setup(cold_cache):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    model = _GPT(**CFG)
    toks = _batches(8)
    eager, losses = _eager_peak(model, toks)
    prog = ir.import_module(copy.deepcopy(model).eval(), (toks[0][:2],), dynamic_shapes=({0: Dim("B", max=64)},))
    step = T.build_train_step(prog, T.CausalLM(), T.AdamW(LR, betas=BETAS, weight_decay=WD), params=model)
    return step, toks, eager, losses


@pytest.mark.parametrize("graph", [False, True])
def test_step_peak_is_within_1p2x_of_eager(setup, graph):
    from truestar.train.compiled import CompiledTrainStep
    step, toks, eager, eager_losses = setup
    base = _clean()
    cs = CompiledTrainStep(step, "cuda", "float32", graph=graph)
    peaks, losses = [], []
    for k in range(6):
        torch.cuda.reset_peak_memory_stats()
        x = toks[k].cuda()
        losses.append(float(cs(x, x, lr=LR)[0]))
        peaks.append(_peak(base))
        del x
    assert graph == (cs._g is not None)
    names = ["first call (checked)", "call 2", "call 3 (capture)" if graph else "call 3", "call 4", "call 5", "call 6"]
    report = ", ".join(f"{n} {p:.0f}" for n, p in zip(names, peaks))
    assert max(peaks) <= 1.2 * eager, f"peak MiB above the baseline: {report}; eager {eager:.0f}"
    # the same training: the first three losses are eager's
    assert all(math.isfinite(v) for v in losses)
    assert max(abs(a - b) / abs(b) for a, b in zip(losses[:3], eager_losses)) < 1e-3
    del cs


def test_nothing_of_the_first_call_checks_stays_on_the_gpu(setup):
    """After the checked first call the step holds its carried state and nothing else: no float64
    value of the checks (they sat in reference cycles until a collection that never came)."""
    from truestar.train.compiled import CompiledTrainStep
    step, toks, _, _ = setup
    base = _clean()
    cs = CompiledTrainStep(step, "cuda", "float32")
    x = toks[0].cuda()
    cs(x, x, lr=LR)
    torch.cuda.synchronize()
    state = sum(t.numel() * t.element_size() for t in cs.state.values())
    held = torch.cuda.memory_allocated() - base
    assert held <= state + 8 * MIB, f"{held / MIB:.0f} MiB held after the first call, the state is {state / MIB:.0f}"


def test_checks_that_do_not_fit_run_on_the_cpu(monkeypatch):
    """runtime.gpu_room, strict rule (a training step, or TRUESTAR_VERIFY_HEADROOM_MB set): a check
    fits under the peak the process already reached plus the headroom."""
    from truestar.compiler import runtime as R
    dev = torch.device("cuda")
    base = _clean()
    monkeypatch.setenv("TRUESTAR_VERIFY_HEADROOM_MB", str(R.GPU_HEADROOM_MB))     # the old default, strict
    hold = torch.empty(300 * MIB, dtype=torch.uint8, device=dev)
    del hold                                             # peak: 300 MiB above now
    assert torch.cuda.max_memory_allocated() - base >= 300 * MIB
    now_room = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
    head = max(R.GPU_HEADROOM_MB * MIB, R.GPU_HEADROOM_FRACTION * torch.cuda.max_memory_allocated())
    tight = max(R.GPU_HEADROOM_STATE_MB * MIB, R.GPU_HEADROOM_FRACTION * torch.cuda.max_memory_allocated())
    assert R.gpu_room(int(now_room + head), dev) and not R.gpu_room(int(now_room + head) + MIB, dev)
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB")
    tight = max(R.GPU_HEADROOM_STATE_MB * MIB, R.GPU_HEADROOM_FRACTION * torch.cuda.max_memory_allocated())
    assert R.gpu_room(int(now_room + tight), dev, tight=True)                     # a step keeps 64 MiB
    assert not R.gpu_room(int(now_room + tight) + MIB, dev, tight=True)
    monkeypatch.setenv("TRUESTAR_VERIFY_HEADROOM_MB", "0")
    assert not R.gpu_room(int(now_room + R.GPU_HEADROOM_FRACTION * torch.cuda.max_memory_allocated()) + MIB, dev)
    x = torch.zeros(8, device=dev)
    opts = type("O", (), {"device": "cuda"})()
    assert R.check_device(opts, 1 << 30, 1 << 28, x) is None     # 2 GiB of float64 beside nothing: the CPU


def test_a_checks_own_peak_never_widens_the_next_checks_room(monkeypatch):
    """Inside a checked call (runtime.room_anchor) the room is measured against the program's peak:
    a check that ran on the GPU and raised the process peak does not let the next check go higher.
    Before, a check's headroom came on top of the peak the checks before it had reached."""
    from truestar.compiler import runtime as R
    dev = torch.device("cuda")
    base = _clean()
    monkeypatch.setattr(R, "GPU_HEADROOM_FRACTION", 0.0)               # the fixed headroom alone
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB", raising=False)
    prog = torch.empty(64 * MIB, dtype=torch.uint8, device=dev)          # the program's live bytes
    tight = R.GPU_HEADROOM_STATE_MB * MIB
    with R.room_anchor(dev):
        assert R.gpu_room(tight, dev, tight=True)
        chk = torch.empty(tight, dtype=torch.uint8, device=dev)          # a check that fit runs
        del chk
        # the process peak is now the program plus the check; the next check gets the same room
        assert torch.cuda.max_memory_allocated() - base >= 64 * MIB + tight
        assert R.gpu_room(tight, dev, tight=True)
        assert not R.gpu_room(2 * tight, dev, tight=True)
    # outside a checked call the process peak counts, as before
    assert R.gpu_room(2 * tight, dev, tight=True)
    del prog


def test_the_float32_evaluation_of_a_step_follows_the_gpu_headroom(monkeypatch):
    """The independent float32 evaluation of a training step's end to end check runs on the GPU
    only when it fits beside the program (runtime.gpu_room, half the float64 estimate), as every
    other first call check does; else on the CPU."""
    from types import SimpleNamespace
    from truestar.compiler import runtime as R
    dev = torch.device("cuda")
    fake = SimpleNamespace(opts=SimpleNamespace(device="cuda", torch_device=dev), _ref_bytes=800 * MIB,
                           _writes_state=True)
    asked = []

    def room(nbytes, device, tight=False):
        asked.append((nbytes, tight))
        return nbytes <= 100 * MIB
    monkeypatch.setattr(R, "gpu_room", room)
    assert R.CompiledProgram._f32_device(fake) is None                  # 400 MiB does not fit: the CPU
    assert asked == [(400 * MIB, True)]
    fake._ref_bytes = 150 * MIB
    assert R.CompiledProgram._f32_device(fake) == dev                    # 75 MiB fits: the GPU
    fake.opts.device = "cpu"
    assert R.CompiledProgram._f32_device(fake) is None
