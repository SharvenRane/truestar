"""Lumen backend: compile an existing Truestar kernel IR kernel to PTX and run it.

    from truestar import kernel as K, lumen
    fn = lumen.compile(k)              # raises lumen.Unsupported (TS1600/TS1601) if not covered
    out = fn(x=torch_tensor)           # {output name: tensor}

The launch config is the Triton backend's default config for the same plan and sizes (so the
blocks, warps and therefore the declared reduction trees are the ones Triton uses); the compile
is specialized, as Triton's is, on unit lane strides and on row strides that are multiples of 16
elements. Every compile runs the translation validator (validate.py) on the PTX before it is
loaded; a mismatch raises TS1603 and nothing runs.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kernel import ir, reference
from ..kernel import triton_backend as tb
from . import driver, ptx, spec, tile
from .errors import I32_MAX, LumenError, Unsupported, refuse_over_i32, require_sm80_forms

_modules: Dict[str, "driver.Module"] = {}


def _image(text: str, arch: str):
    """What the driver loads for an E1 kernel (05-35): the cubin of the pinned ptxas (--fmad=false,
    spill check, fused multiply add audit, disk cached), so no driver JIT decides its machine code;
    the PTX text only when no pinned ptxas exists (the driver JIT then compiles it, as before).
    A kernel the assembler step refuses (spills, an unexplained contraction) stays on Triton."""
    from .gemm import assemble, ptxas
    if ptxas() is None:
        stats["driver_jit"] = stats.get("driver_jit", 0) + 1
        return text
    try:
        image, _ = assemble(text, arch)
    except LumenError as e:
        raise Unsupported("TS1600", f"assembler step refused the kernel: {e}") from e
    return image
_lock = threading.Lock()

stats = {"compiles": 0, "codegen_s": 0.0, "validate_s": 0.0, "jit_s": 0.0}


@dataclass
class _Launch:
    fn: "driver.Function"
    launcher: "driver.Launcher"
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    ints: List[int]
    sched: ptx.TileSchedule
    spec: Dict
    ptx: str


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class LumenKernel:
    """A kernel IR kernel compiled by Lumen (tile loop shape).

    Calling it with the kernel's input tensors (positional in sorted input name order, or by name)
    launches the PTX and returns ``{output name: tensor}``; PTX is generated, validated and JIT
    loaded once per schedule and specialization.

    Args:
        k: the kernel IR kernel.
        validate: run the translation validator on every PTX text built (ValidationError, TS1603).

    Raises:
        Unsupported: TS1600 when the kernel has no GPU loop shape or its loop shape is not a tile kernel.
    """

    def __init__(self, k: ir.Kernel, validate: bool = True):
        self.kernel = k
        self.name = k.name
        self.ck, self.in_map, self.out_map = ir.canonicalize(k)
        try:
            self.plan = tb.plan(self.ck)
        except tb.Unschedulable as e:
            raise Unsupported("TS1600", f"kernel {k.name}: no GPU loop shape ({e})") from None
        if self.plan.kind != "tile":
            raise Unsupported("TS1600", f"kernel {k.name}: loop shape {self.plan.kind} is not in "
                                        f"Lumen E1 (tile kernels only); Triton keeps it")
        self.base_prog = tile.lower_tile(self.ck, self.plan)
        try:
            self.arch = driver.arch(0) if driver.available() else "sm_120"
        except Exception:
            self.arch = "sm_120"
        self.progs = {m: tile.for_mode(self.base_prog, m, self.arch) for m in (False, True)}
        self.prog = self.progs[False]
        self.validate = validate
        self._launches: Dict[tuple, _Launch] = {}
        self.last: Optional[_Launch] = None

    # ------------------------------------------------------------------ sizes and specialization
    def _env(self, shapes: Dict[str, tuple]) -> Tuple[Dict[str, int], Dict[str, int]]:
        env_user = reference.bind_sizes(self.kernel, shapes)
        env = {}
        for b in self.kernel.inputs:
            cb = next(x for x in self.ck.inputs if x.name == self.in_map[b.name])
            for su, sc in zip(b.shape, cb.shape):
                if isinstance(sc, ir.Sym):
                    env[sc.name] = env_user[su.name]
        return env_user, env

    def _schedule(self, env: Dict[str, int], esize: int, aligned: bool) -> ptx.TileSchedule:
        p = self.plan
        cfg = tb.default_config(p, env)
        kind = tb.config_kind(p, env)
        if kind == "tile_pointwise":
            BR, BC, W = cfg["BR"], cfg["BC"], cfg["num_warps"]
            mode = "pointwise"
        elif kind == "tile_single":
            BC = max(16, tb._pow2(tb._sz(p.rsize, env)))
            BR, W = cfg["BR"], cfg["num_warps"]
            mode = "single"
        else:
            BR, BC, W = 1, cfg["BC"], cfg["num_warps"]
            mode = "looped"
        v = ptx.vector_width(BR, BC, W, esize, aligned)
        return ptx.TileSchedule(mode, BR, BC, W, v, ptx.thread_fold())

    def _lane_accesses(self):
        """(buffer, dim of the lane index, dims indexed by rows) of every lane indexed access."""
        out = []
        for info in self.prog.loads.values():
            ld = next((d for d, ix in enumerate(info.index) if ix[0] == "lane"), None)
            if ld is not None:
                rows = tuple(d for d, ix in enumerate(info.index) if ix[0] == "row")
                out.append((info.buffer, info.dtype, ld, rows))
        for o in self.prog.outputs:
            if o.lane:
                ld = next(d for d, ix in enumerate(o.index) if ix[0] == "lane")
                rows = tuple(d for d, ix in enumerate(o.index) if ix[0] == "row")
                out.append((o.name, o.dtype, ld, rows))
        return out

    # ------------------------------------------------------------------ call
    def __call__(self, *args, **kwargs):
        import torch
        names = [b.name for b in sorted(self.kernel.inputs, key=lambda b: b.name)]
        got = dict(zip(names, args))
        got.update(kwargs)
        shapes = {n: tuple(v.shape) for n, v in got.items()}
        env_user, env = self._env(shapes)
        canon_to_user = {c: u for u, c in self.in_map.items()}
        ins = [got[canon_to_user[n]] for n, _, _ in self.prog.inputs]
        dev = ins[0].device if ins else torch.device("cuda", torch.cuda.current_device())
        outs = []
        for o, co in zip(self.kernel.outputs, self.ck.outputs):
            shape = tuple(a.size if isinstance(a.size, int) else env[a.size.name] for a in co.axes)
            outs.append(torch.empty(shape, dtype=getattr(torch, o.dtype), device=dev))
        L = self._prepare(ins, outs, env, dev)
        self.prog = self.progs[L.sched.mode == "looped"]
        strides = []
        for t in ins:
            strides += list(t.stride())
        for t in outs:
            strides += list(t.stride())
        vals = [t.data_ptr() for t in ins] + [t.data_ptr() for t in outs] + strides + L.ints
        if L.grid[0] > 0 and L.grid[1] > 0:
            L.launcher(L.grid, L.block, vals, torch.cuda.current_stream(dev).cuda_stream)
        self.last = L
        return {o.name: t for o, t in zip(self.kernel.outputs, outs)}

    def _prepare(self, ins, outs, env, dev) -> _Launch:
        prog = self.prog
        rows = int(np.prod([s if isinstance(s, int) else env[s.name] for s in prog.rows])) \
            if prog.rows else 1
        ext_size = prog.lane if prog.lane is not None else prog.rsize
        ext = 1 if ext_size is None else (ext_size if isinstance(ext_size, int) else env[ext_size.name])
        tensors = {n: t for (n, _, _), t in zip(prog.inputs, ins)}
        tensors.update({o.name: t for o, t in zip(prog.outputs, outs)})
        for buf, t in tensors.items():       # element offsets, rows and lanes are 32 bit in the PTX
            refuse_over_i32(t, f"kernel {self.name}: {buf}")
        if rows * ext > I32_MAX:
            raise Unsupported("TS1600", f"kernel {self.name}: {rows} rows of {ext} elements do not "
                                        f"fit 32 bit indices")
        spec_key = []
        aligned = True
        esize = 4
        accesses = self._lane_accesses()
        for buf, dt, ld, rdims in accesses:
            t = tensors[buf]
            st = t.stride()
            unit = st[ld] == 1 or t.shape[ld] == 1
            if not unit:
                # Triton orders its layout by contiguity: a strided lane axis puts the threads
                # along the rows, which is another reduction tree; not modelled in E1
                raise Unsupported("TS1600", f"kernel {self.name}: {buf} has lane stride {st[ld]} "
                                            f"(E1 covers unit lane strides); Triton keeps it")
            spec_key.append((buf, ld, unit))
            ok = unit and t.data_ptr() % 16 == 0 and all(st[d] % 16 == 0 for d in rdims)
            aligned = aligned and ok
        if accesses:
            esize = min(ptx.ESIZE[dt] for _, dt, _, _ in accesses)
        sched = self._schedule(env, esize, aligned and bool(accesses))
        prog = self.progs[sched.mode == "looped"]
        vec_ok = sched.v > 1 and aligned and ext % sched.v == 0
        spec_d = {f"unit_{b}_{d}": u for b, d, u in spec_key}
        spec_d["vec_ok"] = vec_ok
        key = (sched, tuple(sorted(spec_d.items())), dev.index)
        L = self._launches.get(key)
        if L is None:
            L = self._build(sched, spec_d, dev)
            self._launches[key] = L
        if sched.mode == "pointwise":
            grid = (_cdiv(rows, sched.BR), _cdiv(ext, sched.BC), 1)
        elif sched.mode == "single":
            grid = (_cdiv(rows, sched.BR), 1, 1)
        else:
            grid = (rows, 1, 1)
        syms = [env[s] for s in prog.symbols]
        return _Launch(L.fn, L.launcher, grid, L.block, syms + [rows, ext], sched, spec_d, L.ptx)

    def _build(self, sched: ptx.TileSchedule, spec_d: Dict, dev) -> _Launch:
        arch = driver.arch(dev.index or 0)
        self.prog = self.progs[sched.mode == "looped"]
        t0 = time.perf_counter()
        text = ptx.generate(self.prog, sched, spec_d, arch)
        require_sm80_forms(text, arch, f"kernel {self.name}")
        t1 = time.perf_counter()
        if self.validate:
            from . import validate
            validate.check_tile(self.prog, sched, text)
        t2 = time.perf_counter()
        h = hashlib.sha256(text.encode()).hexdigest()
        with _lock:
            mod = _modules.get(h)
            if mod is None:
                mod = driver.Module(_image(text, arch), dev.index or 0)
                _modules[h] = mod
        t3 = time.perf_counter()
        stats["compiles"] += 1
        stats["codegen_s"] += t1 - t0
        stats["validate_s"] += t2 - t1
        stats["jit_s"] += t3 - t2
        fn = mod.function("lumen_kern")
        kinds = ["p"] * (len(self.prog.inputs) + len(self.prog.outputs))
        kinds += ["i"] * (len(ptx._Gen(self.prog, sched, spec_d, arch).params()) - len(kinds))
        return _Launch(fn, driver.Launcher(fn, kinds), (0, 0, 0), (sched.W * 32, 1, 1), [],
                       sched, spec_d, text)

    # ------------------------------------------------------------------ semantics
    def spec(self, inputs: Dict[str, np.ndarray], launch: Optional[_Launch] = None):
        """Spec emulator bits for the last launch's schedule (or the given one): (outputs, exact).
        inputs by user name (float32 arrays holding the input values).

        Args:
            inputs: ``{input name: array}``; converted to float32.
            launch: the launch whose schedule fixes the reduction trees; None is the last launch.

        Raises:
            LumenError: TS1607 when there was no launch yet and none is given.
        """
        L = launch or self.last
        if L is None:
            raise LumenError("TS1607", "no launch yet: the declared trees follow the schedule")
        self.prog = self.progs[L.sched.mode == "looped"]
        if L.sched.mode != "pointwise":
            for rid in self.prog.reduces:
                self.prog.red[rid].tree = L.sched.tree()
        shapes = {n: tuple(v.shape) for n, v in inputs.items()}
        _, env = self._env(shapes)
        canon = {self.in_map[n]: np.asarray(v, dtype=np.float32) for n, v in inputs.items()}
        outs, exact = spec.emulate(self.prog, canon, env)
        inv = {c: u for u, c in self.out_map.items()}
        return {inv[n]: v for n, v in outs.items()}, exact

    def reference(self, inputs: Dict[str, np.ndarray]):
        """The kernel's real semantics in float64 (every rounding removed): ``{output name: array}``.

        Args:
            inputs: ``{input name: array}``; converted to float64.
        """
        self.prog = self.base_prog
        shapes = {n: tuple(v.shape) for n, v in inputs.items()}
        _, env = self._env(shapes)
        canon = {self.in_map[n]: np.asarray(v, dtype=np.float64) for n, v in inputs.items()}
        outs = spec.reference(self.prog, canon, env)
        inv = {c: u for u, c in self.out_map.items()}
        return {inv[n]: v for n, v in outs.items()}


def compile(k: ir.Kernel, validate: bool = True) -> LumenKernel:
    """Compile kernel k with Lumen. Raises Unsupported (TS1600/TS1601) for kernels outside E1.

    Args:
        k: the kernel IR kernel.
        validate: run the translation validator on every PTX text built.

    Returns:
        A ``LumenKernel``; the PTX is built at its first call.
    """
    return LumenKernel(k, validate=validate)


def enabled() -> bool:
    """TRUESTAR_LUMEN=1 opts kernel compiles into Lumen (tile kernels; Triton stays the default)."""
    return os.environ.get("TRUESTAR_LUMEN", "0") == "1"


# ====================================================================== routing hook

_ROUTABLE_OPTS = {"deterministic", "allow_tf32"}


class Routed:
    """A Triton CompiledKernel whose launches run on Lumen where Lumen covers them.

    Per call signature (shapes, strides, dtypes, device) the first launch runs both backends: the
    Triton launch keeps Truestar's float64 verification of the first call, and Lumen's output
    must equal Triton's bit for bit; otherwise the signature stays on Triton (warning TS1610).
    The cross check always runs. Everything else (check, tolerance, keys)
    delegates to the Triton kernel.

    Args:
        tk: the Triton CompiledKernel.
        lk: the ``LumenKernel`` of the same kernel IR kernel.
    """

    def __init__(self, tk, lk: LumenKernel):
        self._tk = tk
        self._lk = lk
        self._ok: Dict[tuple, bool] = {}
        self.lumen_launches = 0

    def __getattr__(self, name):
        return getattr(self._tk, name)

    def __call__(self, *args, _chk=None, **kwargs):
        import torch
        if _chk is not None:
            return self._tk(*args, _chk=_chk, **kwargs)
        # positional inputs bind as the Triton kernel binds them (the kernel's declared input order;
        # sorting by name swapped them for a kernel declaring y before x: a shape error, or, for two
        # inputs of one shape, Lumen launched on swapped operands)
        gather = getattr(self._tk, "_gather", None)
        if gather is not None:
            got = gather(args, kwargs)
        else:
            got = dict(zip([b.name for b in self._lk.kernel.inputs], args))
            got.update(kwargs)
        sig = tuple((n, tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device))
                    for n, t in sorted(got.items()) if isinstance(t, torch.Tensor))
        ok = self._ok.get(sig)
        if ok is False:
            return self._tk(*args, **kwargs)
        try:
            outs = self._lk(**got)
        except Unsupported as e:
            self._ok[sig] = False
            import warnings
            warnings.warn(f"[TS1610] kernel {self._lk.name}: {e}; Triton runs it", stacklevel=2)
            return self._tk(*args, **kwargs)
        if ok is None:
            tri = self._tk(*args, **kwargs)
            tri_d = tri if isinstance(tri, dict) else {self._lk.kernel.outputs[0].name: tri}
            same = all(_bits_equal(tri_d[n], outs[n]) for n in outs)
            self._ok[sig] = same
            if not same:
                import warnings
                warnings.warn(f"[TS1610] kernel {self._lk.name}: Lumen bits differ from Triton's "
                              f"for this signature; Triton runs it", stacklevel=2)
                return tri
        self.lumen_launches += 1
        if len(outs) == 1:
            return next(iter(outs.values()))
        return outs


def _bits_equal(a, b) -> bool:
    import torch
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    iv = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return bool(torch.equal(a.contiguous().view(iv), b.contiguous().view(iv)))


def route(tk, k: ir.Kernel, opts: Dict):
    """Hook used by kernel.compile when TRUESTAR_LUMEN=1: wrap the Triton kernel in a Routed one
    when Lumen covers the kernel, else return it unchanged (TS1610 noted only at call time).

    Args:
        tk: the Triton CompiledKernel.
        k: its kernel IR kernel.
        opts: the compile options; any key other than ``deterministic`` and ``allow_tf32`` returns ``tk``.

    Returns:
        A ``Routed`` kernel, or ``tk`` when options, the driver or the kernel rule Lumen out.
    """
    if set(opts) - _ROUTABLE_OPTS or not driver.available():
        return tk
    try:
        lk = LumenKernel(k)
    except (Unsupported, tb.Unschedulable):
        return tk
    return Routed(tk, lk)
