"""What the per call checks cost: the fused checksums and tripwires (docs/CHECKSUMS.md, roadmap 04-20) and
the live checks at three rates (docs/LIVE.md, roadmap 04-19), each against the same compiled program with
no check. A gate script of the bench pass (benchspec.GATE, kind check_cost):

    python scripts/bench_run.py --result out.json -- scripts/bench_check_cost.py run out.json
    python scripts/bench_check_cost.py run out.json [--rounds 5] [--reps 20] [--batch 4096] [--device cpu]

Cases (float32, batch --batch rows of width 256):
* checksums: an imported LayerNorm, Linear 256 to 1024, tanh, Linear 1024 to 256, softmax program;
  sides ``unchecked`` (TRUESTAR_CHECKSUMS=off) and ``checksums`` (TRUESTAR_CHECKSUMS=all).
* live: a native softmax(gelu(x w1) w2) program; sides ``unchecked`` (the program alone) and
  ``live_r1``, ``live_r0.1``, ``live_r0.01`` (LiveGuard at that share of calls checked by a twin).

Timing: 3 warm up calls per side, then ``--rounds`` rounds (default 5, benchspec.MIN_ROUNDS) of ``--reps``
synchronized calls per side, the side order shuffled per round; raw samples per side and round, a per
case preflight inside the gate (benchspec.gate_case). Bits: every checked side's output is compared with
the unchecked output before timing (the checks must not change a bit).
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RATES = (1.0, 0.1, 0.01)


def _same(a, b) -> bool:
    import torch
    return a.shape == b.shape and bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))


def _checksums_case(device: str, batch: int):
    import torch
    import torch.nn as nn
    from truestar import ir
    from truestar.compiler import compile_program

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(256)
            self.l1 = nn.Linear(256, 1024)
            self.l2 = nn.Linear(1024, 256, bias=False)

        def forward(self, x):
            h = self.l1(self.ln(x))
            return torch.softmax(self.l2(torch.tanh(h)), dim=-1), h

    torch.manual_seed(0)
    m = M()
    x = torch.randn(batch, 256, generator=torch.Generator().manual_seed(2))
    cp = compile_program(ir.import_module(m, (x,)), device, "float32")
    xd = x.to(device)

    def side(mode):
        def call():
            os.environ["TRUESTAR_CHECKSUMS"] = mode
            return cp([xd])
        return call
    sides = {"unchecked": side("off"), "checksums": side("all")}
    ref, got = sides["unchecked"]()[0], sides["checksums"]()[0]
    return sides, {"checksums": _same(ref, got)}


def _live_case(device: str, batch: int):
    import torch
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor
    from truestar.live import LiveGuard, LivePolicy

    ex = CompiledExecutor(device, "float32", policy_invariant=True)

    @truestar.native(executor=ex)
    def mlp(x: Tensor["B", 256], w1: Tensor[256, 1024], w2: Tensor[1024, 256]) -> Tensor["B", 256]:
        return ops.softmax(ops.gelu(x @ w1) @ w2, dim=-1)

    g = torch.Generator().manual_seed(0)
    w1 = (0.05 * torch.randn(256, 1024, generator=g)).to(device)
    w2 = (0.05 * torch.randn(1024, 256, generator=g)).to(device)
    x = torch.randn(batch, 256, generator=torch.Generator().manual_seed(9)).to(device)
    sides = {"unchecked": lambda: mlp(x, w1, w2)}
    guards = {}
    for r in RATES:
        guards[r] = LiveGuard(mlp, policy=LivePolicy(rate=r, seed=1))
        sides[f"live_r{r:g}"] = (lambda gd=guards[r]: gd(x, w1, w2))
    ref = sides["unchecked"]()
    bits = {f"live_r{r:g}": _same(ref, sides[f"live_r{r:g}"]()) for r in RATES}
    return sides, bits, guards


def run(path: str, rounds: int = 5, reps: int = 20, batch: int = 4096, device: str = "cuda") -> dict:
    import torch
    import benchspec as BS
    from xvendor_programs import median_ms, time_rounds

    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    out = {"gpu": torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": torch.__version__,
           "batch": batch, "cases": {}}
    prev = os.environ.get("TRUESTAR_CHECKSUMS")
    try:
        for key, make in (("checksums", _checksums_case), ("live", _live_case)):
            made = make(device, batch)
            sides, bits = made[0], made[1]
            pre = BS.gate_case(key, tf32=False)
            raw = time_rounds(sides, rounds, reps, sync=sync)
            rec = {"same_bits_as_unchecked": bits, "rounds": rounds, "reps": reps,
                   "ms": {k: median_ms(v) for k, v in raw.items()}, "raw": raw, "raw_unit": "ms"}
            base = rec["ms"]["unchecked"]
            rec["overhead"] = {k: round(v / base - 1, 4) for k, v in rec["ms"].items() if k != "unchecked"}
            if key == "live":
                rec["checked_calls"] = {f"live_r{r:g}": g.stats.checked for r, g in made[2].items()}
            if pre is not None:
                rec["preflight"] = pre
            out["cases"][key] = rec
            print(key, json.dumps({k: v for k, v in rec.items() if k != "raw"}), flush=True)
    finally:
        if prev is None:
            os.environ.pop("TRUESTAR_CHECKSUMS", None)
        else:
            os.environ["TRUESTAR_CHECKSUMS"] = prev
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    bad = [k for c in out["cases"].values() for k, ok in c["same_bits_as_unchecked"].items() if not ok]
    if bad:
        print("checked sides changed bits:", bad)
    return out


def main(argv):
    if argv[:1] != ["run"] or len(argv) < 2:
        print(__doc__)
        return 2

    def opt(name, default, cast=int):
        return cast(argv[argv.index(name) + 1]) if name in argv else default
    out = run(argv[1], rounds=opt("--rounds", 5), reps=opt("--reps", 20), batch=opt("--batch", 4096),
              device=opt("--device", "cuda", str))
    return 1 if any(not ok for c in out["cases"].values() for ok in c["same_bits_as_unchecked"].values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
