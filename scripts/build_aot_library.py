"""Build the ahead of time kernel library shipped with Truestar (kernel/aotlib.py, lumen/gemm.py SHIPPED).

    PYTHONPATH=src python scripts/build_aot_library.py [--out src/truestar/kernel/aotlib] [--list]

Each configuration below is compiled and called once in a new process with an empty cache
directory and TRUESTAR_AOT_RECORD set: every Triton binary its first call compiles is stored under
its library key (aotlib.key), and every Lumen GEMM schedule validation and cubin into lumen/shipped
(their PTX does not depend on the GEMM's shape). The binaries are this Triton's (the version is part of the key) for
this GPU's architecture. A request that matches no entry compiles as before, so the list only
decides which layers start without a Triton compile. Run it on the release build machine of each
architecture; ``--list`` prints the configurations. ``--check`` builds nothing and exits 1 when a
listed layer still misses the library (stale after a change to a generated kernel, a fixed kernel
module or a Lumen validator source): rebuild after the last merge of a release.

The list: the encoder layer of the fair benchmark (docs/BENCHMARKING.md, A1 and S3 at batch 8,
sequence 128) and the standard BERT and GPT-2 small, base and wide widths of
nn.TransformerEncoderLayer (d_model 256, 512, 768, head dim 64, feed forward 4 d_model, no
dropout, batch first) at batch 1 and 8, sequence 128, float32; and a three layer MLP (1024, 2048,
2048, 1000) with GELU (tanh) or ReLU at batch 1, 64 and 1024, whose GEMMs time the small M, mid M
and large M schedule lists of each epilogue (the A1 MLP is the GELU one at batch 64); a decoder
MLP block without biases (residual adds, SiLU gate, d 512, 1408) and the Llama style decode step
of scripts/bench_compile_cache.py (RMS norm, rotary, 8 query and 2 KV heads of 64, KV cache 256)
at 1, 2 and 8 rows; and
the resnet18 layout of scripts/bench_compile_cold.py at batch 1 and 2, inference.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIGS = ([{"layer": "encoder", "d": d, "heads": d // 64, "ff": 4 * d, "batch": b, "seq": 128}
            for d in (256, 512, 768) for b in (1, 8)]
           + [{"layer": "mlp", "d": 1024, "hidden": 2048, "out": 1000, "act": act, "batch": b}
              for act in ("gelu_tanh", "relu") for b in (1, 64, 1024)]
           + [{"layer": "glu", "d": 512, "f": 1408, "batch": b} for b in (1, 2, 8)]
           + [{"layer": "decode", "d": 512, "heads": 8, "kv": 2, "f": 1408, "cache": 256, "batch": b} for b in (1, 2, 8)]
           + [{"layer": "resnet18", "batch": b} for b in (1, 2)])

CHILD = r'''
import json, sys
import torch, torch.nn as nn
from truestar import ir
from truestar.compiler import compile_program
from truestar.kernel import aotlib
c = json.loads(sys.argv[1])
torch.manual_seed(0)
if c["layer"] == "encoder":
    m = nn.TransformerEncoderLayer(c["d"], c["heads"], c["ff"], dropout=0.0, batch_first=True).eval()
    x = torch.randn(c["batch"], c["seq"], c["d"], generator=torch.Generator().manual_seed(7))
elif c["layer"] == "glu":
    class GLU(nn.Module):       # a decoder MLP block without biases: residual adds, SiLU gate
        def __init__(self):
            super().__init__()
            self.o = nn.Linear(c["d"], c["d"], bias=False)
            self.gate, self.up = nn.Linear(c["d"], c["f"], bias=False), nn.Linear(c["d"], c["f"], bias=False)
            self.down = nn.Linear(c["f"], c["d"], bias=False)

        def forward(self, x):
            h = x + self.o(x)
            return h + self.down(nn.functional.silu(self.gate(h)) * self.up(h))
    m = GLU().eval()
    x = torch.randn(c["batch"], 1, c["d"], generator=torch.Generator().manual_seed(7))
elif c["layer"] == "decode":
    sys.path.insert(0, sys.argv[2])     # scripts/: the decode block of the benchmarks, batch b
    from bench_compile_cache import build
    m, ins, upd = build("decode")
    b, g = c["batch"], torch.Generator().manual_seed(7)
    kv, n, hd = c["kv"], c["cache"], c["d"] // c["heads"]
    ins = (torch.randn(b, 1, c["d"], generator=g),) + tuple(ins[1:4]) + \
        (torch.randn(b, kv, n, hd, generator=g), torch.randn(b, kv, n, hd, generator=g))
    m = m.eval()
elif c["layer"] == "resnet18":
    sys.path.insert(0, sys.argv[2])     # scripts/: the resnet18 layout of the cold benchmark
    from bench_compile_cold import build
    m, (x,), _ = build("resnet18", c["batch"])
    m = m.eval()
else:
    act = nn.GELU(approximate="tanh") if c["act"] == "gelu_tanh" else nn.ReLU()
    m = nn.Sequential(nn.Linear(c["d"], c["hidden"]), act, nn.Linear(c["hidden"], c["hidden"]), act,
                      nn.Linear(c["hidden"], c["out"])).eval()
    x = torch.randn(c["batch"], c["d"], generator=torch.Generator().manual_seed(7))
if c["layer"] == "decode":
    cp = compile_program(ir.import_module(m, ins, name="layer"), "cuda", "float32")
    cp([t.cuda() for t in ins], update=upd)
else:
    cp = compile_program(ir.import_module(m, (x,), name="layer"), "cuda", "float32")
    cp([x.cuda()])
from truestar.lumen import gemm_f32
gemm_f32.close_prebuild_pool()
print(json.dumps({"recorded": aotlib.stats["recorded"], "misses": aotlib.stats["misses"]}))
'''

# the A1 workloads of docs/BENCHMARKING.md at their benchmark shapes (``--check --a1``)
A1 = ({"layer": "encoder", "d": 512, "heads": 8, "ff": 2048, "batch": 8, "seq": 128},
      {"layer": "mlp", "d": 1024, "hidden": 2048, "out": 1000, "act": "gelu_tanh", "batch": 64},
      {"layer": "decode", "d": 512, "heads": 8, "kv": 2, "f": 1408, "cache": 256, "batch": 2},
      {"layer": "resnet18", "batch": 2})


def check(configs) -> int:
    """Run each configuration as a user would (the shipped library on, a new empty cache) and count
    what it still builds: Triton requests that miss kernel/aotlib (aotlib.stats) and Lumen schedule
    validations that miss lumen/shipped (each one writes a v_*.json into the new cache; a shipped
    one writes nothing). 0 when nothing is built, 1 when the library is stale for this tree: rebuild
    it with --clean."""
    stale = 0
    for c in configs:
        d = tempfile.mkdtemp(prefix="tsaot_check_")
        env = dict(os.environ, TRUESTAR_CACHE_DIR=d, PYTHONPATH=os.path.join(ROOT, "src"))
        for k in ("TRITON_CACHE_DIR", "TRUESTAR_AOT", "TRUESTAR_AOT_RECORD"):
            env.pop(k, None)
        r = subprocess.run([sys.executable, "-c", CHILD, json.dumps(c), os.path.join(ROOT, "scripts")], env=env,
                           capture_output=True, text=True)
        built = sum(1 for _, _, fs in os.walk(d) for f in fs if f.startswith("v_") and f.endswith(".json"))
        shutil.rmtree(d, ignore_errors=True)
        if r.returncode:
            print(r.stderr[-3000:], file=sys.stderr)
            return 2
        miss = json.loads(r.stdout.strip().splitlines()[-1])["misses"]
        stale += miss + built
        print(f"{json.dumps(c)}: {miss} Triton misses, {built} Lumen validations built")
    print("library current" if not stale else "library STALE for this tree: run build_aot_library.py --clean")
    return 1 if stale else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "src", "truestar", "kernel", "aotlib"))
    ap.add_argument("--lumen-out", default=None, help="default src/truestar/lumen/shipped")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--clean", action="store_true", help="empty the library first")
    ap.add_argument("--check", action="store_true", help="build nothing; exit 1 when a listed layer misses the library")
    ap.add_argument("--a1", action="store_true", help="with --check: only the A1 benchmark workloads")
    a = ap.parse_args(argv)
    if a.check:
        return check(A1 if a.a1 else CONFIGS)
    if a.list:
        for c in CONFIGS:
            print(json.dumps(c))
        return 0
    lumen_out = os.path.join(ROOT, "src", "truestar", "lumen", "shipped") if a.lumen_out is None else a.lumen_out
    if a.clean:
        for d in (a.out, lumen_out):
            if os.path.isdir(d):
                shutil.rmtree(d)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(lumen_out, exist_ok=True)
    rec = tempfile.mkdtemp(prefix="tsaot_rec_")
    total = 0
    for c in CONFIGS:
        d = tempfile.mkdtemp(prefix="tsaot_")
        # TRITON_DISABLE_LINE_INFO: no source line records, so no build path in a shipped binary
        # (aotlib.KEY_IGNORED_ENV: the key leaves it out, the machine code is the same)
        env = dict(os.environ, TRUESTAR_CACHE_DIR=d, TRUESTAR_AOT="0", TRUESTAR_AOT_RECORD=rec, TRITON_DISABLE_LINE_INFO="1",
                   PYTHONPATH=os.path.join(ROOT, "src"))
        env.pop("TRITON_CACHE_DIR", None)
        r = subprocess.run([sys.executable, "-c", CHILD, json.dumps(c), os.path.join(ROOT, "scripts")], env=env, capture_output=True, text=True)
        shutil.rmtree(d, ignore_errors=True)
        if r.returncode:
            print(r.stderr[-3000:], file=sys.stderr)
            return 1
        n = json.loads(r.stdout.strip().splitlines()[-1])["recorded"]
        total += n
        print(f"{json.dumps(c)}: {n} binaries")
    for name in os.listdir(rec):        # Triton entries to kernel/aotlib, Lumen ones to lumen/shipped
        src = os.path.join(rec, name)
        if name == "lumen":
            for f in os.listdir(src):
                shutil.copyfile(os.path.join(src, f), os.path.join(lumen_out, f))
        else:
            dst = os.path.join(a.out, name)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
    shutil.rmtree(rec, ignore_errors=True)
    lsize = sum(os.path.getsize(os.path.join(lumen_out, f)) for f in os.listdir(lumen_out))
    print(f"lumen {lumen_out}: {len(os.listdir(lumen_out))} files, {lsize / 1e6:.1f} MB")
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(a.out) for f in fs)
    print(f"library {a.out}: {len(os.listdir(a.out))} entries, {size / 1e6:.1f} MB ({total} recorded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
