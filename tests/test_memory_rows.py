"""GPU memory of the fair benchmark style rows, Truestar against PyTorch eager (A2, 2026-11-30).

Peak memory is a deterministic allocator count, not a timing. Every (row, tool) runs in its own
process; bytes are torch caching allocator statistics above what the process held once the weights
and inputs sat on the GPU:

* steady: what stays allocated after the first call and two warm up calls plus the peak of one
  more call (Truestar keeps its planned buffers between calls; eager frees its outputs);
* first: the peak of the first call (Truestar's includes its float64 first call check, which may
  take free GPU memory and falls to the host when there is none);
* capped: Truestar again, in a process whose allocations are capped at its base plus 1.2 times the
  eager tool's steady peak plus 64 MiB: the build and the first call, its check included, must
  complete within it.

The rows and their numbers go to the JSON named by TRUESTAR_MEMROWS_JSON (if set).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
MiB = 2 ** 20
STEADY_FACTOR = 1.2         # Truestar's steady peak at most this times eager's (plus SLACK_MIB)
SLACK_MIB = 64
CAP_SLACK_MIB = 64          # the capped run: base + eager steady + this

# Open gaps (strict xfail: they fail the test the day they are fixed, so the mark goes). The four
# measured 2026-12-01 are closed: the Lumen slot allocates its split partials only, not the plan's
# whole reservation (encoder: 82 MiB); the checks' room rule honors a per process cap (MLP and
# encoder AdamW: GPU copies of the update's inputs and float64 blocks); the cuBLAS workspace the
# float64 checks made is given back after the first call (attention: 8.125 MiB of 88).
_GAPS: dict = {}
ROWS = [pytest.param(r, marks=pytest.mark.xfail(strict=True, reason=_GAPS[r])) if r in _GAPS else r
        for r in ["mlp_infer", "tel_infer", "resnet18_infer", "attn_bf16", "mlp_train_adamw", "tel_train_adamw"]]

_CHILD = r'''
import json, sys, time, torch, torch.nn as nn, torch.nn.functional as F
row, tool, cap, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
MiB = 2 ** 20
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
res = {"row": row, "tool": tool}

class Attn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

def build():
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    if row.startswith("mlp"):
        m = nn.Sequential(nn.Linear(1024, 4096), nn.GELU("tanh"), nn.Linear(4096, 4096), nn.GELU("tanh"),
                          nn.Linear(4096, 1024))
        return m, (torch.randn(512, 1024, generator=g),), torch.float32
    if row.startswith("tel"):
        m = nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.0, batch_first=True)
        return m, (torch.randn(32, 256, 512, generator=g),), torch.float32
    if row.startswith("resnet18"):
        import torchvision
        return torchvision.models.resnet18(), (torch.randn(32, 3, 224, 224, generator=g),), torch.float32
    if row == "attn_bf16":
        x = [torch.randn(4, 16, 2048, 64, generator=g) for _ in range(3)]
        return Attn(), tuple(x), torch.bfloat16
    raise ValueError(row)

m, ins, dt = build()
m = m.eval()
train = row.endswith("train_adamw")
dev = "cuda"
if cap:
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * MiB / torch.cuda.get_device_properties(0).total_memory))
try:
    if tool == "eager":
        mm = m.to(dev, dt)
        xs = [t.to(dev, dt) for t in ins]
        if train:
            opt = torch.optim.AdamW(mm.parameters(), lr=1e-3)
            tgt = torch.zeros_like(mm(*xs))
            def call():
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(mm(*xs), tgt)
                loss.backward()
                opt.step()
                return loss.detach()
        else:
            def call():
                with torch.no_grad():
                    return mm(*xs)
        first = call
    else:
        from truestar import ir
        from truestar.compiler import compile_program
        prog = ir.import_module(m, tuple(t.to(torch.float32) for t in ins), name=row)
        if train:
            from truestar import train as T
            st = T.build_train_step(prog, T.MSE(), T.AdamW(1e-3), params=m)
            cp = compile_program(st.program, dev, "float32")
            with torch.no_grad():
                tgt = torch.zeros_like(m(*ins))
            feed = [ins[0].to(dev), tgt.to(dev), torch.tensor(1e-3, device=dev)]
            for v in st.program.inputs[3:]:
                t = st.initial[v.name]
                feed.append(t.to(dev, torch.float32) if t.is_floating_point() else t.to(dev))
            upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
            call = lambda: cp(feed, update=upd)
        else:
            cp = compile_program(prog, dev, "bfloat16" if dt == torch.bfloat16 else "float32")
            xs = [t.to(dev, dt) for t in ins]
            call = lambda: cp(xs)
        first = call
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    o = first()
    torch.cuda.synchronize()
    res["first_mib"] = (torch.cuda.max_memory_allocated() - base) / MiB
    del o
    for _ in range(2):
        call()
    torch.cuda.synchronize()
    base2 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    o = call()
    torch.cuda.synchronize()
    res.update(steady_mib=(torch.cuda.max_memory_allocated() - base2) / MiB, base_mib=base / MiB,
               held_after_first_mib=(base2 - base) / MiB, ran=True)
except Exception as e:
    import traceback
    res.update(ran=False, error=f"{type(e).__name__}: {str(e)[:300]}", where=traceback.format_exc()[-2500:])
json.dump(res, open(out, "w"))
'''


def _run(tmp_path, row, tool, cap=0.0):
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    out = tmp_path / f"{row}_{tool}_{int(cap)}.json"
    # TRUESTAR_IMAGES=0: the rows measure the plan path. With program images on, compile_program defers
    # the plan build to the first call, after the base is read, so the planned buffers moved out of the
    # base into the first call and the capped run lost them from its cap (L40S, 2026-12-17).
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(tmp_path / "cache"), TRUESTAR_IMAGES="0")
    p = subprocess.run([sys.executable, str(script), row, tool, str(cap), str(out)], env=env,
                       capture_output=True, text=True, timeout=1800)
    if not out.exists():
        return {"row": row, "tool": tool, "ran": False, "error": (p.stderr or p.stdout)[-600:]}
    return json.loads(out.read_text())


def _record(r):
    path = os.environ.get("TRUESTAR_MEMROWS_JSON")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(r) + "\n")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("row", ROWS)
def test_memory_row(row, tmp_path):
    if row.startswith("resnet18"):
        pytest.importorskip("torchvision", reason="the resnet18 row builds torchvision's resnet18, an optional test package")
    eager = _run(tmp_path, row, "eager")
    ts = _run(tmp_path, row, "truestar")
    assert eager.get("ran"), eager
    assert ts.get("ran"), ts
    cap = ts["base_mib"] + STEADY_FACTOR * eager["steady_mib"] + CAP_SLACK_MIB
    capped = _run(tmp_path, row, "truestar", cap)
    rec = {"row": row, "eager": eager, "truestar": ts, "capped": capped,
           "steady_ratio": ts["steady_mib"] / max(eager["steady_mib"], 1e-9)}
    _record(rec)
    print("MEMROW", json.dumps({"row": row, "eager_steady": round(eager["steady_mib"], 1),
                                "ts_steady": round(ts["steady_mib"], 1), "ts_first": round(ts["first_mib"], 1),
                                "ts_held_after_first": round(ts["held_after_first_mib"], 1),
                                "capped_ran": capped.get("ran"), "capped_error": capped.get("error", "")[:120]}))
    if not capped.get("ran"):
        print("CAPPED_WHERE", row, capped.get("where", "").replace(chr(10), " | ")[-1800:])
    # what a loop of calls needs above the weights and inputs: what stays allocated after the first
    # call (Truestar's planned buffers) plus one call's peak
    ts_total = ts["held_after_first_mib"] + ts["steady_mib"]
    eager_total = eager["held_after_first_mib"] + eager["steady_mib"]
    rec.update(ts_steady_total=ts_total, eager_steady_total=eager_total)
    assert ts_total <= STEADY_FACTOR * eager_total + SLACK_MIB, rec
    assert capped.get("ran"), (capped.get("where", "")[-2000:], rec)   # the capped failure's traceback
