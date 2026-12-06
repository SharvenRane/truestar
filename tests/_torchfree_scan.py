"""Helper for tests/test_runtime_torchfree_imports.py (not collected by pytest).

    python tests/_torchfree_scan.py

In a process where torch cannot be imported, compiles Truestar kernel IR kernels of every plan kind
the torch free runtime runs and launches each through truestar.runtime.triton_launch.run_kernel_ir:
tile kernels of every config kind (pointwise, single, looped), contractions (float32, float16, a
long K that splits), causal attention (float32 x3, float32 ieee, float16), split KV decode attention
(float32, float16), a convolution and a pooling window. It records every Truestar function that runs
(sys.setprofile) and every import any Truestar frame asks for, whatever the route: an import
statement, __import__ or importlib.import_module (builtins.__import__ and importlib.import_module are
wrapped for the scan), with the asking function. Prints one JSON line: {"torch_loaded", "error",
"modules": [loaded truestar modules], "functions": [[module, name, first line]], "imports":
[[module, name, first line, imported module]], "cases": [[case, plan kind, split (a second pass ran)]],
"plan_kinds": [every plan kind the Triton backend defines]}.
"""

import builtins
import importlib
import importlib.util
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)


class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"torch is blocked in this process (import of {name})")
        return None


def _ours(name):
    return name == "truestar" or name.startswith("truestar.")


def _asker(frame):
    """(module, function, first line) of the Truestar frame that asked for an import, or None."""
    while frame is not None:
        mod = frame.f_globals.get("__name__", "")
        if frame.f_code.co_filename.endswith(".py") and _ours(mod):
            return mod, frame.f_code.co_name, frame.f_code.co_firstlineno
        if "importlib" in frame.f_code.co_filename or frame.f_code.co_filename == __file__:
            frame = frame.f_back          # importlib's own frames and this file's wrappers
            continue
        return None
    return None


def _record_imports(asked):
    """Wrap builtins.__import__ and importlib.import_module: every import a Truestar frame asks for
    lands in `asked` as (module, function, first line, absolute module name)."""
    real_import, real_import_module = builtins.__import__, importlib.import_module

    def note(frame, names):
        who = _asker(frame)
        if who is not None:
            for n in names:
                if n:
                    asked.add(who + (n,))

    def wrapped_import(name, globals=None, locals=None, fromlist=(), level=0):
        frame = sys._getframe(1)
        base = name
        try:
            if level:
                base = importlib.util.resolve_name("." * level + name, (globals or {}).get("__package__") or "")
        except Exception:  # noqa: BLE001 (recording must never change what the import does)
            pass
        try:
            return real_import(name, globals, locals, fromlist, level)
        finally:
            # `from X import Y`: X, and X.Y when Y is a module (loaded now, or blocked torch)
            subs = [f"{base}.{f}" for f in (fromlist or ()) if f != "*"]
            note(frame, [base] + [n for n in subs if n in sys.modules])

    def wrapped_import_module(name, package=None):
        try:
            note(sys._getframe(1), [importlib.util.resolve_name(name, package) if name.startswith(".") else name])
        except Exception:  # noqa: BLE001
            pass
        return real_import_module(name, package)

    builtins.__import__ = wrapped_import
    importlib.import_module = wrapped_import_module


def _attention(dtype, decode=False, d=64):
    from truestar import kernel as K
    from truestar.kernel import Graph
    g = Graph()
    N = K.sym("N")
    T = K.sym("T") if decode else N
    q = g.input("q", (1, 2, T, d), dtype)
    k = g.input("k", (1, 2, N, d), dtype)
    v = g.input("v", (1, 2, N, d), dtype)
    s = (q @ k.T) * (d ** -0.5)
    if not decode:
        s = g.pointwise(lambda s, b, h, i, j: K.where(j <= i, s, K.NEG_INF), s, with_index=True)
    parts = g.fuse({"o": g.softmax(s) @ v})
    assert len(parts) == 1
    return parts[0][1]


def _conv():
    from truestar import kernel as K
    N = K.sym("N")
    x, w = K.buffer("x", (N, 5, 9, 8)), K.buffer("w", (7, 5, 3, 2))
    n, o, i, j = K.axis("n", N), K.axis("o", 7), K.axis("i", 9), K.axis("j", 9)
    c, u, v = K.axis("c", 5), K.axis("u", 3), K.axis("v", 2)
    xl = K.Load(x, (n, c, K.strided([(i, 1), (u, 1)], -1), K.strided([(j, 1), (v, 1)], -1)), pad=0.0)
    e = K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v])))
    return K.kernel("conv", [K.output("y", (n, o, i, j), K.relu(e))])


def _pool():
    import math
    from truestar import kernel as K
    N = K.sym("N")
    x = K.buffer("x", (N, 4, 9, 9))
    n, c, i, j, u, v = (K.axis(a, s) for a, s in (("n", N), ("c", 4), ("i", 4), ("j", 4), ("u", 3), ("v", 3)))
    ld = K.Load(x, (n, c, K.strided([(i, 2), (u, 1)], -1), K.strided([(j, 2), (v, 1)], -1)), pad=-math.inf)
    return K.kernel("pool", [K.output("y", (n, c, i, j), K.reduce_max(u, K.reduce_max(v, ld)))])


def _relu():
    from truestar import kernel as K
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    return K.kernel("relu", [K.output("y", (i, j), K.relu(x[i, j]))])


def main():
    sys.meta_path.insert(0, _BlockTorch())
    seen, asked = set(), set()
    _record_imports(asked)

    def prof(frame, event, arg):
        if event == "call":
            mod = frame.f_globals.get("__name__", "")
            c = frame.f_code
            # code generated at run time (a dataclass __init__) has no source file: nothing to scan
            if _ours(mod) and c.co_filename.endswith(".py"):
                seen.add((mod, c.co_name, c.co_firstlineno))

    rep = {"cases": [], "error": None}
    sys.setprofile(prof)
    try:
        import numpy as np
        import _native_kernel_run as H
        from truestar import kernel as K
        from truestar.kernel import triton_backend as tb, triton_conv
        from truestar.runtime import tensor as T
        from truestar.runtime import triton_launch as TL
        ks = H.kernels()
        ks["relu"] = _relu()
        ks["attention_f32"] = _attention("float32")
        ks["attention_f32_ieee"] = _attention("float32", d=32)
        ks["attention_f16"] = _attention("float16")
        ks["decode_f32"] = _attention("float32", decode=True)
        ks["decode_f16"] = _attention("float16", decode=True)
        ks["conv"] = _conv()
        ks["pool"] = _pool()
        att = lambda dt, t, n, d=64: {"q": ((1, 2, t, d), dt), "k": ((1, 2, n, d), dt), "v": ((1, 2, n, d), dt)}
        cases = [("softmax", "softmax", {"x": ((8, 300), "float32")}),
                 ("softmax_looped", "softmax", {"x": ((4, 9000), "float32")}),
                 ("relu", "relu", {"x": ((8, 300), "float32")}),
                 ("matmul", "matmul", {"a": ((40, 96), "float32"), "b": ((96, 24), "float32")}),
                 ("matmul_longk", "matmul", {"a": ((16, 16384), "float32"), "b": ((16384, 16), "float32")}),
                 ("matmul_f16", "matmul_f16", {"a": ((40, 96), "float16"), "b": ((96, 24), "float16")}),
                 ("attention_f32", "attention_f32", {n: ((1, 2, 70, 64), "float32") for n in "qkv"}),
                 ("attention_f32_ieee", "attention_f32_ieee", {n: ((1, 2, 70, 32), "float32") for n in "qkv"}),
                 ("attention_f16", "attention_f16", {n: ((1, 2, 70, 64), "float16") for n in "qkv"}),
                 ("decode_f32", "decode_f32", att("float32", 1, 4096)),
                 ("decode_f16", "decode_f16", att("float16", 1, 4096)),
                 ("conv", "conv", {"x": ((2, 5, 9, 8), "float32"), "w": ((7, 5, 3, 2), "float32")}),
                 ("pool", "pool", {"x": ((2, 4, 9, 9), "float32")})]
        rs = np.random.RandomState(7)
        for case, name, shapes in cases:
            ieee = case.endswith("_ieee")
            old = os.environ.get("TRUESTAR_ATTENTION_F32")
            if ieee:
                os.environ["TRUESTAR_ATTENTION_F32"] = "ieee"
            try:
                ck = K.compile(ks[name], "cuda", tune=False)
                arrs = {n: rs.standard_normal(sh).astype(dt) for n, (sh, dt) in shapes.items()}
                out = TL.run_kernel_ir(ck, {n: T.from_numpy(a, "cuda") for n, a in arrs.items()})
                for t in out.values():
                    t.numpy()
            finally:
                if ieee:
                    if old is None:
                        os.environ.pop("TRUESTAR_ATTENTION_F32", None)
                    else:
                        os.environ["TRUESTAR_ATTENTION_F32"] = old
            launches = list(TL._ir_cache[ck].values())
            split = any(L.post is not None for L in launches)
            rep["cases"].append([case, ck.art.plan.kind, split])
        rep["plan_kinds"] = sorted({c.kind for m in (tb, triton_conv) for c in vars(m).values()
                                    if isinstance(c, type) and c.__name__.endswith("Plan")
                                    and isinstance(getattr(c, "kind", None), str)})
    except BaseException as e:  # noqa: BLE001 (reported to the test)
        rep["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()
        rep["trace"] = traceback.format_exc()[-3000:]
    finally:
        sys.setprofile(None)
    rep["torch_loaded"] = "torch" in sys.modules
    rep["modules"] = sorted(m for m in sys.modules if _ours(m))
    rep["functions"] = sorted(seen)
    rep["imports"] = sorted(asked)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
