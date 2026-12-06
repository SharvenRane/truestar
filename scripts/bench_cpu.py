"""CPU speed table: Truestar's compiled CPU executor (numba kernels) against PyTorch eager on the CPU
and torch.compile on the CPU, at one fixed thread count for every arm.

    PYTHONPATH=src python scripts/bench_cpu.py --threads 2 --rounds 21 --reps 3 [--cases mlp_fwd,decode]
    PYTHONPATH=src python scripts/bench_cpu.py --ab        # also time the CPU kernels of the previous code generation

Cases (float32, random weights, no download):

* ``mlp_fwd``: Linear 256 to 1024, GELU, Linear 1024 to 1024, GELU, Linear 1024 to 10, batch 64,
  imported from torch.nn and compiled.
* ``mlp_train``: the same layer sizes as a ``truestar.nn`` network, one ``truestar.train_step``
  (forward, backward, AdamW) against the PyTorch step (forward, backward, ``AdamW.step``).
* ``decode``: one greedy decode step of the Llama style dense KV cache step of
  examples/llama_paged_decode.py (dim 256, 4 layers, 8/2 heads, ffn 704, vocab 2048, batch 1,
  cache capacity 256, 64 tokens already in the cache).
* ``resnet18``: torchvision resnet18 forward, batch 1, 3 x 64 x 64 (random weights, eval mode).

Every arm is timed in interleaved rounds (round r runs each arm ``reps`` times in turn, so a busy
shared CPU slows every arm alike); the table gives the median over rounds of the per call time.
torch and numba get the same thread count (``torch.set_num_threads`` and ``numba.set_num_threads``),
printed with the table. Before timing, every Truestar program has passed its first call check
against the float64 reference (a failure raises), and is called twice more on the same input: the
``bits`` column says whether those outputs were bitwise equal, and ``sha`` is a short hash of the
output bits (equal across ``--ab`` arms means the new kernels give the same bits as the old ones).
``err`` is the largest absolute difference to the same PyTorch model run in float64.

torch.compile on the CPU needs a C++ compiler (inductor builds its kernels with it). The reference
CPU row for that side runs on the Linux box, where g++ exists:

    TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src         python scripts/bench_cpu.py --threads 2 --require-compile --json S7_cpu.json

``--require-compile`` makes a missing torch.compile side an error (exit 3) instead of an ``n/a`` row,
and the header names the C++ compiler inductor uses and where it finds Python.h (the OVH box has
g++ but no python3-dev: tools/ovh_bench_cpu.sh points CPATH at a CPython 3.12 include directory).

``--ab`` compiles each case twice more with ``TRUESTAR_CPU_TILE=0`` (the loop nests of the
previous CPU code generation, launched through the kernel layer's name keyed path as before) and
times it in the same rounds.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))


def _fresh_compile():
    """every case starts from a clean torch.compile state (scripts/bench_compile_state.py),
    before its torch.compile sides are built and outside every timer."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()


def _sha(ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        t = t.detach().contiguous()
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:10]


def _flat(out):
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in _flat(o)]
    if isinstance(out, dict):
        return [t for k in sorted(out) for t in _flat(out[k])]
    if hasattr(out, "__dict__"):
        return [t for k in sorted(vars(out)) for t in _flat(vars(out)[k])]
    return []


SETUP = {}   # arm: seconds from compile to the end of the checked first call


def _compile_ts(prog, tile: bool):
    from truestar.compiler import compile_program
    old = os.environ.get("TRUESTAR_CPU_TILE")
    os.environ["TRUESTAR_CPU_TILE"] = "1" if tile else "0"
    try:
        cp = compile_program(prog, "cpu", "float32")
    finally:
        if old is None:
            os.environ.pop("TRUESTAR_CPU_TILE", None)
        else:
            os.environ["TRUESTAR_CPU_TILE"] = old
    return cp


def cxx_compiler():
    """The C++ compiler inductor would call on this machine (its CXX setting, else the first of the
    usual names on PATH), or None."""
    import shutil
    try:
        from torch._inductor import config as ic
        names = [ic.cpp.cxx[1]] if isinstance(getattr(ic.cpp, "cxx", None), tuple) and ic.cpp.cxx[1] else []
    except Exception:  # noqa: BLE001
        names = []
    for n in names + [os.environ.get("CXX") or "", "g++", "clang++", "cl"]:
        if n and shutil.which(n):
            return shutil.which(n)
    return None


def python_headers():
    """The directory holding Python.h that inductor's C++ build can see (the interpreter's include
    directory, else one on CPATH / CPLUS_INCLUDE_PATH), or None. A Linux box without the python3-dev
    package has the compiler but not the header: point CPATH at a same minor version include dir."""
    import sysconfig
    dirs = [sysconfig.get_paths().get("include") or ""]
    for var in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
        dirs += (os.environ.get(var) or "").split(os.pathsep)
    return next((d for d in dirs if d and os.path.isfile(os.path.join(d, "Python.h"))), None)


def cpu_compile_missing():
    """What torch.compile on the CPU lacks here (a C++ compiler, Python.h), or None when it can run."""
    if cxx_compiler() is None:
        return "no C++ compiler on this machine: run on the Linux box"
    if python_headers() is None:
        return "no Python.h for inductor's C++ build: set CPATH to a Python include directory"
    return None


def _torch_compile(fn, args):
    try:
        c = torch.compile(fn)
        c(*args)
        c(*args)
        return c, ""
    except Exception as e:  # inductor on a machine without a C++ compiler, or an unsupported op
        return None, f"{type(e).__name__}: {str(e).splitlines()[0][:80] if str(e) else ''}"


def _arm(f, new):
    """The old arm also launches its kernels through the name keyed path of before."""
    if new:
        return f
    from truestar.kernel import compiler as KC

    def old():
        KC._CPU_LEAN[0] = False
        try:
            return f()
        finally:
            KC._CPU_LEAN[0] = True
    return old


# ---------------------------------------------------------------- cases

def case_mlp_fwd(ab):
    from truestar import ir
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1024),
                            torch.nn.GELU(), torch.nn.Linear(1024, 10)).eval()
    x = torch.randn(64, 256)
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    arms = {}
    tc, why = _torch_compile(torch.no_grad()(m), (x,))
    arms["torch eager"] = lambda: _nograd(m, x)
    arms["torch.compile"] = (lambda: _nograd(tc, x)) if tc is not None else why
    for tile in ([False, True] if ab else [True]):
        t0 = time.perf_counter()
        cp = _compile_ts(prog, tile)
        cp([x])
        SETUP["truestar" if tile else "truestar (old kernels)"] = time.perf_counter() - t0
        arms["truestar" if tile else "truestar (old kernels)"] = _arm(lambda cp=cp: cp([x]), tile)
    return "batch 64, 256-1024-1024-10", arms, [ref]


def _nograd(f, *a):
    with torch.no_grad():
        return f(*a)


def case_mlp_train(ab):
    import truestar
    from truestar import Tensor, nn, optim
    from truestar.compiler import CompiledExecutor
    D, H, C, B = 256, 1024, 10, 64
    net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, C))
    globals().update(Tensor=Tensor, D=D, net=net)   # a native function reads its annotations from module globals

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, x), y)

    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, D, generator=g)
    y = torch.randint(0, C, (B,), generator=g)
    arms = {}
    torch.manual_seed(0)
    tm = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.GELU(), torch.nn.Linear(H, H), torch.nn.GELU(),
                             torch.nn.Linear(H, C))
    topt = torch.optim.AdamW(tm.parameters(), lr=1e-3, weight_decay=0.01)
    lf = torch.nn.functional.cross_entropy

    def t_step():
        topt.zero_grad(set_to_none=True)
        l = lf(tm(x), y)
        l.backward()
        topt.step()
        return l.detach()

    arms["torch eager"] = t_step
    try:
        tm2 = copy.deepcopy(tm)
        opt2 = torch.optim.AdamW(tm2.parameters(), lr=1e-3, weight_decay=0.01)
        fwd = torch.compile(lambda a, b: lf(tm2(a), b))

        def c_step():
            opt2.zero_grad(set_to_none=True)
            l = fwd(x, y)
            l.backward()
            opt2.step()
            return l.detach()
        c_step()
        c_step()
        arms["torch.compile"] = c_step
    except Exception as e:
        arms["torch.compile"] = f"{type(e).__name__}: {str(e).splitlines()[0][:80] if str(e) else ''}"
    refs = None
    for tile in ([False, True] if ab else [True]):
        old = os.environ.get("TRUESTAR_CPU_TILE")
        os.environ["TRUESTAR_CPU_TILE"] = "1" if tile else "0"
        t0 = time.perf_counter()
        try:
            step = truestar.train_step(loss, optim.AdamW(lr=1e-3, weight_decay=0.01),
                                       executor=CompiledExecutor("cpu", "float32"))
            st = step.init(net.init(seed=0))
            st1, r = step(st, x, y)        # first call: compiled and checked against float64
            SETUP["truestar" if tile else "truestar (old kernels)"] = time.perf_counter() - t0
        finally:
            if old is None:
                os.environ.pop("TRUESTAR_CPU_TILE", None)
            else:
                os.environ["TRUESTAR_CPU_TILE"] = old
        # the timed call always restarts from the same state, so every call computes the same step
        arms["truestar" if tile else "truestar (old kernels)"] = _arm(lambda step=step, st=st: step(st, x, y), tile)
    return f"batch {B}, {D}-{H}-{H}-{C}, AdamW", arms, refs


def case_decode(ab):
    import llama_paged_decode as P
    from torch.export import Dim
    from truestar import ir
    c = P.Cfg(vocab=2048, dim=256, heads=8, kv_heads=2, head_dim=32, layers=4, ffn=704)
    model = P.make_model(c, seed=0)
    cap, filled = 256, 64
    m64 = P.DenseStep(copy.deepcopy(model)).double()
    B, T, S = Dim("B", min=1, max=64), Dim("T", min=1, max=512), Dim("S", min=2, max=4096)
    kc0 = torch.zeros(c.layers, 2, c.kv_heads, 16, c.head_dim, dtype=torch.float64)
    prog = ir.import_module(m64, (torch.zeros(2, 3, dtype=torch.int64), torch.arange(3), kc0, kc0.clone()),
                            dynamic_shapes=({0: B, 1: T}, {0: T}, {1: B, 3: S}, {1: B, 3: S}), name="dense_step")
    g = torch.Generator().manual_seed(1)
    kc = torch.randn(c.layers, 1, c.kv_heads, cap, c.head_dim, generator=g) * 0.5
    vc = torch.randn(c.layers, 1, c.kv_heads, cap, c.head_dim, generator=g) * 0.5
    ids = torch.tensor([[7]])
    pos = torch.tensor([filled])
    args = (ids, pos, kc, vc)
    eager = P.DenseStep(copy.deepcopy(model)).float().eval()
    with torch.no_grad():
        ref = m64(ids, pos, kc.double(), vc.double())
    arms = {"torch eager": lambda: _nograd(eager, *args)}
    tc, why = _torch_compile(torch.no_grad()(eager), args)
    arms["torch.compile"] = (lambda: _nograd(tc, *args)) if tc is not None else why
    for tile in ([False, True] if ab else [True]):
        t0 = time.perf_counter()
        cp = _compile_ts(prog, tile)
        cp(list(args))
        SETUP["truestar" if tile else "truestar (old kernels)"] = time.perf_counter() - t0
        arms["truestar" if tile else "truestar (old kernels)"] = _arm(lambda cp=cp: cp(list(args)), tile)
    return f"batch 1, 1 new token, {filled} cached, dim {c.dim}, {c.layers} layers", arms, list(ref)


def case_resnet18(ab):
    import torchvision
    from truestar import ir
    torch.manual_seed(0)
    m = torchvision.models.resnet18(weights=None).eval()
    x = torch.randn(1, 3, 64, 64)
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    arms = {"torch eager": lambda: _nograd(m, x)}
    tc, why = _torch_compile(torch.no_grad()(m), (x,))
    arms["torch.compile"] = (lambda: _nograd(tc, x)) if tc is not None else why
    for tile in ([False, True] if ab else [True]):
        t0 = time.perf_counter()
        cp = _compile_ts(prog, tile)
        cp([x])
        SETUP["truestar" if tile else "truestar (old kernels)"] = time.perf_counter() - t0
        arms["truestar" if tile else "truestar (old kernels)"] = _arm(lambda cp=cp: cp([x]), tile)
    return "batch 1, 3x64x64", arms, [ref]


CASES = {"mlp_fwd": case_mlp_fwd, "mlp_train": case_mlp_train, "decode": case_decode, "resnet18": case_resnet18}


def run_case(name, rounds, reps, ab):
    _fresh_compile()
    t0 = time.perf_counter()
    SETUP.clear()
    shape, arms, refs = CASES[name](ab)
    setup = time.perf_counter() - t0
    live = {k: f for k, f in arms.items() if callable(f)}
    info = {}
    for k, f in live.items():
        a, b = _flat(f()), _flat(f())
        info[k] = {"bits": all(torch.equal(u, v) for u, v in zip(a, b)) if k.startswith("truestar") else None,
                   "sha": _sha(a)}
        if refs:
            info[k]["err"] = max(float((u.double() - r.double()).abs().max()) for u, r in zip(a, refs))
    times = {k: [] for k in live}
    load = {"start": _load()}           # the box's load around the timed rounds, in the rows
    for _ in range(rounds):
        for k, f in live.items():
            t = time.perf_counter()
            for _ in range(reps):
                f()
            times[k].append((time.perf_counter() - t) / reps)
    load["end"] = _load()
    rows = []
    eager = statistics.median(times["torch eager"]) if "torch eager" in times else None
    for k, f in arms.items():
        if not callable(f):
            rows.append({"case": name, "shape": shape, "arm": k, "ms": None, "note": f, "load": load})
            continue
        ms = 1e3 * statistics.median(times[k])
        rows.append({"case": name, "shape": shape, "arm": k, "ms": ms, "first_s": SETUP.get(k),
                     "vs_eager": (eager * 1e3 / ms) if eager else None, "load": load, **info[k],
                     # raw samples, one list per round (the Row layout): the round's ms per call
                     "raw": [[1e3 * t] for t in times[k]], "raw_unit": "ms"})
    return rows, setup


def _load():
    """1, 5 and 15 minute load averages and the logical CPU count (None where the OS has no loadavg,
    e.g. Windows): a shared box's load next to its CPU rows."""
    try:
        return {"loadavg": [round(x, 2) for x in os.getloadavg()], "cpus": os.cpu_count()}
    except (AttributeError, OSError):
        return None


def _compile_again(name, ab):
    import tempfile
    from truestar import kernel as K
    os.environ["TRUESTAR_CACHE_DIR"] = tempfile.mkdtemp(prefix="tsk_")
    K.clear_memory_cache()
    SETUP.clear()
    CASES[name](ab)
    for k, v in SETUP.items():
        print(f"| {name} | warm toolchain, empty kernel cache | {k} | | | | | | {v:.1f} |", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NUMBA_NUM_THREADS", "2")))
    ap.add_argument("--rounds", type=int, default=21)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ab", action="store_true")
    ap.add_argument("--require-compile", action="store_true",
                    help="a torch.compile side that cannot run is an error (exit 3), not an n/a row")
    ap.add_argument("--json", default=None)
    ap.add_argument("--compile-only", action="store_true",
                    help="after the timed table, compile every arm again into a new empty kernel cache in "
                         "this process (toolchain and shared kernels warm, as in a second process): "
                         "prints only the compile column")
    a = ap.parse_args(argv)
    why = cpu_compile_missing() if a.require_compile else None
    if why:
        print(f"torch.compile side required but {why}", flush=True)
        return 3
    import numba
    torch.set_num_threads(a.threads)
    numba.set_num_threads(a.threads)
    import platform
    print(f"threads {a.threads} (torch {torch.get_num_threads()}, numba {numba.get_num_threads()}); torch "
          f"{torch.__version__}; numba {numba.__version__}; {platform.processor() or platform.machine()} "
          f"{os.cpu_count()} logical CPUs; rounds {a.rounds} x reps {a.reps}; C++ compiler "
          f"{cxx_compiler()}, Python.h in {python_headers()}", flush=True)
    print("| case | shape | arm | ms | speed vs eager | bits | sha | err vs float64 | compile + first call s |")
    print("|---|---|---|---|---|---|---|---|---|")
    allrows, failed = [], []
    for name in a.cases.split(","):
        if a.compile_only:
            _compile_again(name, a.ab)
            continue
        try:
            rows, setup = run_case(name, a.rounds, a.reps, a.ab)
        except Exception as e:
            print(f"| {name} | | FAILED | | | | | {type(e).__name__}: {str(e)[:120]} |", flush=True)
            failed.append(f"{name} FAILED {type(e).__name__}")
            continue
        for r in rows:
            allrows.append(r)
            if r["ms"] is None:
                print(f"| {r['case']} | {r['shape']} | {r['arm']} | n/a | | | | {r['note']} |")
                continue
            bits = "" if r.get("bits") is None else ("equal" if r["bits"] else "DIFFER")
            err = f"{r['err']:.1e}" if r.get("err") is not None else ""
            first = f"{r['first_s']:.1f}" if r.get("first_s") is not None else ""
            print(f"| {r['case']} | {r['shape']} | {r['arm']} | {r['ms']:.3f} | {r['vs_eager']:.2f}x | {bits} | "
                  f"{r['sha']} | {err} | {first} |", flush=True)
        print(f"<!-- {name}: setup (import, compile, first call checks) {setup:.1f} s -->", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(allrows, f, indent=1)
    missing = [f"{r['case']}: {r['note']}" for r in allrows if r["arm"] == "torch.compile" and r["ms"] is None]
    if a.require_compile and (missing or failed):
        print("torch.compile side missing: " + "; ".join(missing + failed), flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
