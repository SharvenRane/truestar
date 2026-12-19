"""Ahead of time builds for NVIDIA data center targets (sm_80, sm_90) on a machine without them.

Two paths build here with no GPU attached:

* the Triton path: every case of ``rocm_cases`` (the same 19 loop shapes the AMD matrix builds) is
  planned with the target's SM count and shared memory, compiled by Triton's NVIDIA backend for
  ``GPUTarget("cuda", cc, 32)``, and its PTX assembled by the pinned ptxas with ``-v`` for the
  register and spill counts;
* the Lumen path: every default GEMM schedule (float16 and bfloat16 mma, float32 FMA and TF32) is
  generated for the target, passed through the translation validator and assembled by the same
  ptxas.

Nothing runs: a build says the kernel exists for that chip and fits its shared memory, not that
its values are right. Values are checked against float64 on the chip's first call, as on every
other GPU (scripts/dayone.py). Target numbers: CUDA Programming Guide, compute capabilities
appendix (shared memory per block with opt in: 163 KB on 8.0, 227 KB on 9.0) and the A100 / H100
architecture whitepaper (108 and 132 SMs).
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import ir

GiB = 1024 ** 3


@dataclass(frozen=True)
class NvTarget:
    """One NVIDIA target: arch, compute capability, product, SMs, shared memory per block, device memory."""
    arch: str            # "sm_80"
    cc: int              # 80
    product: str
    sms: int
    smem: int            # bytes of shared memory one block may use (opt in)
    memory: int


TARGETS: Dict[str, NvTarget] = {
    "sm_80": NvTarget("sm_80", 80, "A100 SXM4 80GB", 108, 163 * 1024, 80 * GiB),
    "sm_90": NvTarget("sm_90", 90, "H100 SXM5 80GB", 132, 227 * 1024, 80 * GiB),
    # B200: 227 KB per block (Blackwell tuning guide, compute capability 10.0), 148 enabled SMs,
    # 180 GB (HGX B200); added 2026-11-30 for the credit day runbook (docs/HARDWARE_DAYS.md)
    "sm_100": NvTarget("sm_100", 100, "B200 180GB", 148, 227 * 1024, 180 * GiB),
}


class NvCompileError(RuntimeError):
    """TS887: a launch did not compile or assemble for an NVIDIA target."""
    code = "TS887"


class NvSmemError(ValueError):
    """TS888: a compiled launch needs more shared memory than one block has on the target."""
    code = "TS888"


def target(arch: str) -> NvTarget:
    """The table's NvTarget for arch ('sm_80', 'sm80', 'sm_90', 'sm_100'); TS887 for an unknown one."""
    a = str(arch).lower()
    if re.fullmatch(r"sm\d+", a):
        a = "sm_" + a[2:]
    if a not in TARGETS:
        raise ValueError(f"[TS887] unknown NVIDIA target {arch!r}; known: {', '.join(TARGETS)}")
    return TARGETS[a]


def ptxas() -> Optional[Tuple[str, str]]:
    """The pinned ptxas (Triton's bundled one, or TRUESTAR_PTXAS), shared with Lumen."""
    from ..lumen import gemm
    return gemm.ptxas()


def _triton_picks_blackwell(cc: int) -> bool:
    """Whether the installed Triton assembles cc with its ``ptxas-blackwell``: asked of its own
    get_ptxas (Triton 3.9 picks it from 90 on and writes PTX .version 9.4 for sm_90, which the
    older bundled ptxas refuses; 3.6 and 3.7 pick it from 100 on). Without that function the
    rule of 3.6 and 3.7 stands."""
    try:
        from triton.backends.nvidia.compiler import get_ptxas
        tool = get_ptxas(int(cc))
        return os.path.basename(tool.path).startswith("ptxas-blackwell")
    except Exception:
        return cc >= 100


def triton_ptxas(cc: int) -> Optional[Tuple[str, str]]:
    """The assembler Triton itself uses for compute capability cc: its bundled ``ptxas-blackwell``
    where Triton's NVIDIA backend picks it (its PTX there names an ISA version the older bundled
    ptxas refuses), else the pinned ptxas. TRUESTAR_PTXAS still wins."""
    pa = ptxas()
    if pa is None or os.environ.get("TRUESTAR_PTXAS") or not _triton_picks_blackwell(cc):
        return pa
    for n in ("ptxas-blackwell.exe", "ptxas-blackwell"):
        path = os.path.join(os.path.dirname(pa[0]), n)
        if os.path.exists(path):
            out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30).stdout
            m = re.search(r"V(\d+\.\d+\.\d+)", out)
            return path, (m.group(1) if m else out.strip().splitlines()[-1] if out.strip() else "?")
    return pa


def compile_available() -> Tuple[bool, str]:
    """(True, "") when Triton's NVIDIA backend, its ahead of time API and a ptxas are here."""
    try:
        import triton  # noqa: F401
        from triton.backends import backends
    except Exception as e:
        return False, f"Triton is not importable ({type(e).__name__}: {e})"
    if "nvidia" not in backends:
        return False, f"this Triton ({triton.__version__}) has no NVIDIA backend"
    try:
        from triton.backends.compiler import GPUTarget  # noqa: F401
        from triton.compiler import ASTSource  # noqa: F401
    except Exception as e:
        return False, f"Triton {triton.__version__} lacks the ahead of time compile API ({e})"
    if ptxas() is None:
        return False, "no ptxas found (Triton's bundled ptxas or TRUESTAR_PTXAS)"
    return True, ""


def ptxas_usage(ptx_text: str, arch: str, fmad: bool = True, assembler=None) -> Dict:
    """Assemble PTX for arch with the pinned ptxas -v (or `assembler`, a (path, version) pair) and
    read what it reports: registers, spill stores and loads, static shared memory. Raises
    NvCompileError when ptxas refuses it."""
    pa = assembler or ptxas()
    if pa is None:
        raise NvCompileError("[TS887] no ptxas found (Triton's bundled ptxas or TRUESTAR_PTXAS)")
    with tempfile.TemporaryDirectory(prefix="truestar_nvaot_") as d:
        src, dst = os.path.join(d, "k.ptx"), os.path.join(d, "k.cubin")
        with open(src, "w") as f:
            f.write(ptx_text)
        # Triton writes ".target sm_90a" for Hopper (wgmma needs the arch specific variant): assemble
        # for exactly the target the PTX names, and refuse PTX meant for another chip
        m = re.search(r"^\s*\.target\s+(sm_\d+a?)", ptx_text, re.M)
        named = m.group(1) if m else arch
        if named.rstrip("a") != arch:
            raise NvCompileError(f"[TS887] the PTX targets {named}, not {arch}")
        cmd = [pa[0], f"-arch={named}", "-O3", "-v", src, "-o", dst]
        if not fmad:
            cmd.insert(3, "--fmad=false")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise NvCompileError(f"[TS887] ptxas {pa[1]} refused the PTX for {arch}: {r.stderr.strip()[-1500:]}")
        size = os.path.getsize(dst)
    log = r.stderr + r.stdout
    regs = [int(x) for x in re.findall(r"Used (\d+) registers", log)]
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    smem = [int(x) for x in re.findall(r"(\d+) bytes smem", log)]
    stack = [int(x) for x in re.findall(r"(\d+) bytes stack frame", log)]
    return {"ptxas": pa[1], "regs": max(regs, default=0), "stack_frame": max(stack, default=0),
            "spill_stores": max((int(a) for a, _ in spills), default=0),
            "spill_loads": max((int(b) for _, b in spills), default=0),
            "static_smem": max(smem, default=0), "cubin_bytes": size}


@dataclass
class NvFunction:
    """One compiled Triton function of a build: warps, shared memory, registers, spills, cubin size."""
    name: str
    num_warps: int
    shared: int           # bytes the launch allocates (Triton metadata: static plus dynamic)
    regs: int
    spill_stores: int
    spill_loads: int
    cubin_bytes: int
    options: Dict = field(default_factory=dict)
    stack_frame: int = 0   # bytes of local memory per thread (what the driver reports at run time)


@dataclass
class NvBuild:
    """An ahead of time build of one kernel for one target: plan kind, launch config, functions, notes."""
    kernel: str
    target: NvTarget
    plan_kind: str
    config: Dict
    functions: List[NvFunction]
    notes: List[str]

    def as_dict(self) -> Dict:
        """The build as a JSON ready dict."""
        return dict(kernel=self.kernel, target=self.target.arch, plan_kind=self.plan_kind,
                    config=self.config, notes=list(self.notes),
                    functions=[dict(vars(f)) for f in self.functions])


_OPTION_KEYS = ("num_warps", "num_stages", "enable_fp_fusion")
_PTR = {"float16": "*fp16", "bfloat16": "*bf16", "float32": "*fp32", "float64": "*fp64", "uint8": "*u8", "int32": "*i32"}


def _signature(fn, ck: ir.Kernel, meta: Dict):
    outs = {o.name: o.dtype for o in ck.outputs}
    ins = {b.name: b.dtype for b in ck.inputs}
    sig, consts, attrs = {}, {}, {}
    for i, prm in enumerate(fn.params):
        n = prm.name
        if prm.is_constexpr:
            sig[n] = "constexpr"
            consts[n] = meta[n]
            continue
        if n.startswith("p_"):
            base = n[2:]
            if base == "ws":
                sig[n] = "*fp32"
            elif base == "chk":
                sig[n] = "*i32"
            else:
                sig[n] = _PTR[ins.get(base) or outs[base]]
            attrs[(i,)] = [["tt.divisibility", 16]]
        else:
            sig[n] = "i32"
    return sig, consts, attrs


def _compile_fn(fn, t: NvTarget, ck: ir.Kernel, meta: Dict):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    sig, consts, attrs = _signature(fn, ck, meta)
    options = {k: meta[k] for k in _OPTION_KEYS if k in meta}
    src = ASTSource(fn, sig, constexprs=consts, attrs=attrs)
    from .. import hopper_mma
    target = GPUTarget("cuda", t.cc, 32)
    if hopper_mma.wants(target):     # the binary the runtime builds there (hopper_mma): mma.sync
        with hopper_mma.held():
            return triton.compile(src, target=target, options=options), options
    return triton.compile(src, target=target, options=options), options


def _build_launch(k: ir.Kernel, t: NvTarget, ck, art, p, env, cfg) -> List[NvFunction]:
    from . import triton_backend as tb
    with tb.target_limits(t.sms, t.smem, t.memory, nvidia=True, cc=divmod(t.cc, 10)):
        why = tb.check_config(p, env, cfg)
        if why is not None and why.startswith(tb.SMEM_REFUSAL):
            raise NvSmemError(f"[TS888] kernel {k.name} on {t.arch}: launch config {cfg}: {why}")
        fn, _grid, _extra, meta = tb.prepare(art.module, ck, p, env, config=cfg, tickets=False)
        post = tb.split_k_epilogue(art.module, p, env, cfg)
    launches = [(fn, meta)] + ([(post[0], post[2])] if post is not None else [])
    out = []
    for f, m in launches:
        try:
            cb, used = _compile_fn(f, t, ck, m)
        except Exception as e:
            raise NvCompileError(f"[TS887] kernel {k.name} ({p.kind}, function {f.__name__}) did not compile "
                                 f"for {t.arch} with launch config {cfg}: {type(e).__name__}: {e}") from e
        md = cb.metadata
        use = ptxas_usage(cb.asm["ptx"], t.arch, assembler=triton_ptxas(t.cc))
        nf = NvFunction(name=f.__name__, num_warps=int(getattr(md, "num_warps", used.get("num_warps", 4))),
                        shared=int(getattr(md, "shared", 0) or 0), regs=use["regs"],
                        spill_stores=use["spill_stores"], spill_loads=use["spill_loads"],
                        cubin_bytes=use["cubin_bytes"], options=used, stack_frame=use["stack_frame"])
        if nf.shared > t.smem:
            raise NvSmemError(f"[TS888] kernel {k.name} on {t.arch}: function {nf.name} with launch config "
                              f"{cfg} needs {nf.shared} bytes of shared memory, above the {t.smem} one "
                              f"block has on {t.arch}")
        out.append(nf)
    return out


def build(k: ir.Kernel, arch, shapes: Dict[str, Sequence[int]], *, allow_tf32: bool = False,
          deterministic: bool = False, config: Optional[Dict] = None, same_bits: bool = False) -> NvBuild:
    """Compile kernel k for NVIDIA target ``arch`` at ``shapes`` without that GPU: plan the default
    launch with the target's SMs and shared memory (``config`` forces one), compile every Triton
    function of it (the split K second pass too), assemble with ptxas -v, check shared memory.
    ``same_bits`` builds the cross vendor mode (docs/CROSS_VENDOR.md)."""
    from . import triton_backend as tb
    t = target(arch)
    ok, why = compile_available()
    if not ok:
        raise NvCompileError(f"[TS887] cannot compile for {t.arch}: {why}")
    ck, art, p, env = _plan(k, shapes, allow_tf32=allow_tf32, deterministic=deterministic, same_bits=same_bits)
    with tb.target_limits(t.sms, t.smem, t.memory, nvidia=True, cc=divmod(t.cc, 10)):
        cfg = tb.default_config(p, env) if config is None else dict(config)
    fns = _build_launch(k, t, ck, art, p, env, cfg)
    notes = [f"[TS889] compiled for {t.arch} and not run: no float64 verification until it runs on the GPU"]
    if config is None and _local(fns):
        start, best = cfg, (_local(fns), cfg, fns)
        for c in relief_ladder(p, env, cfg):
            try:
                got = _build_launch(k, t, ck, art, p, env, c)
            except (NvCompileError, NvSmemError, tb.ConfigResourceError):
                continue
            if _local(got) < best[0]:
                best = (_local(got), c, got)
            if _local(got) == 0:
                break
        _, cfg, fns = best
        if cfg != start:
            notes.append(f"[TS890] the default config {start} needs local memory on {t.arch}; {cfg} from the "
                         f"relief ladder " + ("has none" if best[0] == 0 else f"still needs {best[0]} bytes per thread"))
        elif best[0]:
            notes.append(f"[TS890] the default config {start} needs {best[0]} bytes of local memory per thread on "
                         f"{t.arch} and no order neutral relief removes it: built spilling (slower, same bits)")
    if any(f.spill_stores for f in fns):
        notes.append(f"ptxas reports register spills on {t.arch}: "
                     + ", ".join(f"{f.name} {f.spill_stores} B" for f in fns if f.spill_stores))
    return NvBuild(k.name, t, p.kind, cfg, fns, notes)


def _plan(k: ir.Kernel, shapes: Dict[str, Sequence[int]], *, allow_tf32: bool = False,
          deterministic: bool = False, same_bits: bool = False):
    """(canonical kernel, artifact, plan, size env) of what ``build`` compiles for k at ``shapes``:
    the options compile() takes on the GPU, float32 attention with split products (f32_x3) included."""
    from . import compiler, reference
    opts = {}
    if allow_tf32:
        opts["allow_tf32"] = True
    if deterministic:
        opts["deterministic"] = True
    if same_bits:
        # the cross vendor mode (docs/CROSS_VENDOR.md): what K.compile(..., deterministic=True,
        # math="round_once", order_free=True, portable_tensor_cores=True) builds
        k, _ = compiler._order_free_kernel(k)
        opts.update(deterministic=True, math="round_once", portable_tc=True)
    ck, in_map, _ = ir.canonicalize(k)
    if compiler._f32_x3(ck, opts):
        # what compile() builds on the GPU: float32 attention products as three float16 products
        # (X3_SOURCE). Without it a build checked the IEEE product, whose tiles hold no float16 parts
        # (sm_75 float32 head dim 128: 65536 B here against 98304 B on a real T4).
        opts["f32_x3"] = True
    key = compiler.kernel_key(k, "triton", opts)
    with compiler._lock:
        art = compiler._memory.get(key)
        if art is None:
            art = compiler._build(ck, "triton", opts, key)
            compiler._memory[key] = art
    env_user = reference.bind_sizes(k, {n: tuple(s) for n, s in shapes.items()})
    env = {}
    for b in k.inputs:
        cb = next(x for x in ck.inputs if x.name == in_map[b.name])
        for su, sc in zip(b.shape, cb.shape):
            if isinstance(sc, ir.Sym):
                env[sc.name] = env_user[su.name]
    return ck, art, art.plan, env


def plan_env(k: ir.Kernel, shapes: Dict[str, Sequence[int]], **kw):
    """(plan, size env) that ``build`` plans for k at ``shapes`` (keywords as ``build``'s
    allow_tf32, deterministic, same_bits): the plan compile() builds on the GPU, so a float32
    attention is the split product plan wherever compile() takes it."""
    _, _, p, env = _plan(k, shapes, **kw)
    return p, env


def ladder_applies(cc) -> bool:
    """True for the compute capabilities of TARGETS (8.0, 9.0): the ladder is proved for them only.
    On other GPUs (sm_120 and the rest) it is off, so their configs and bits stay as they were."""
    return f"sm_{int(cc[0])}{int(cc[1])}" in TARGETS


def _local(fns) -> int:
    """Bytes of local memory per thread of the worst function of one launch (what the driver reports
    as CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, and so what the run time relief reads)."""
    return max((f.stack_frame for f in fns), default=0)


def relief_ladder(p, env: Dict[str, int], cfg: Dict) -> List[Dict]:
    """Configs to try, in order, when the default cfg of a contraction, convolution or attention needs
    local memory (spills registers) on an NVIDIA GPU. Each step keeps the last one's changes and adds one:
    twice the warps (up to 16), at most 2 then 1 pipeline stage, then the larger tile side halved
    down to 16 (BN before BM on a tie). An attention takes the pipeline stage steps only: its BM and
    its warps set which rows and which key blocks a program combines, so they change its bits
    (measured: BM 16 or 32 for 64 at N 1024, 8 warps for 4), and Truestar promises the same bits for
    a kernel on every NVIDIA chip (maintainer decision 12-02). An attention that still
    spills after those steps keeps its default tiles and is built spilling, with the TS890 note.

    The choice depends on the config and the kernel's shape class only, never on the batch: the steps
    are the ones the code already lets follow the row count (tile, warps and stages). They never touch
    the K walk (BK, SPLIT_K, KTAIL, the deterministic K chunks) or an attention's BN, KV_CHUNK and
    SPLIT. Measured on sm_120 (G14, 11-29): a float32 attention at 8 warps instead of 4 gives other
    bits, so the warps step can change a result. The bits are a function of the target and the kernel
    only, the same on every call, but not equal to the base config's. That is why the run time ladder
    is limited to ladder_applies targets. Tile and window kernels have no ladder."""
    from . import triton_backend as tb
    if p.kind not in ("contraction", "conv", "attention"):
        return []
    sides = ("BM", "BN")
    if p.kind == "attention":
        steps = [("stages", 2), ("stages", 1)]      # order neutral only (see above)
    else:
        steps = [("warps",), ("stages", 2), ("stages", 1)] + [("tile",)] * 8
    out, c = [], dict(cfg)
    for st in steps:
        if st[0] == "warps":
            if c["num_warps"] * 2 <= 16:
                c["num_warps"] *= 2
        elif st[0] == "stages":
            c["num_stages"] = min(c["num_stages"], st[1])
        else:
            big = max(sides, key=lambda k_: (c[k_], k_ == "BN"))
            c[big] = max(16, c[big] // 2)
        if c != cfg and c not in out and tb.check_config(p, env, c) is None:
            out.append(dict(c))
    return out


# ----------------------------------------------------------------------------- Lumen

def lumen_cases() -> List[Tuple[str, str, object, Dict]]:
    """(name, family, config, generate kwargs) for every default Lumen GEMM schedule."""
    from ..lumen import gemm, gemm_f32
    out = []
    for cname, cfg in sorted(gemm.CONFIGS.items()):
        for dt in ("float16", "bfloat16"):
            for bl in ("kn", "nk"):
                for od in (dt, "float32"):
                    out.append((f"mma_{cname}_{dt}_{bl}_out{od}", "mma", cfg,
                                dict(dtype=dt, b_layout=bl, out_dtype=od)))
    for cname, cfg in sorted(gemm_f32.SCONFIGS.items()):
        for bl in ("kn", "nk"):
            out.append((f"fma_{cname}_{bl}", "fma", cfg, dict(kind="fma", b_layout=bl)))
    for cname, cfg in sorted(gemm_f32.TCONFIGS.items()):
        for bl in ("kn", "nk"):
            out.append((f"tf32_{cname}_{bl}", "tf32", cfg, dict(kind="tf32", b_layout=bl)))
    return out


def lumen_build(family: str, cfg, kw: Dict, arch: str) -> Dict:
    """Generate one Lumen GEMM for arch, validate it, assemble it with ptxas --fmad=false (as the
    runtime does), and check its shared memory against the target."""
    from ..lumen import gemm, gemm_f32, gemm_validate
    t = target(arch)
    if family == "mma":
        text = gemm.generate(cfg, kw["dtype"], kw["b_layout"], kw["out_dtype"], t.arch)
        vinfo = gemm_validate.check(text, cfg, kw["dtype"], kw["b_layout"], kw["out_dtype"])
        smem = cfg.smem_bytes()
    else:
        text = gemm_f32.generate(cfg, kw["kind"], kw["b_layout"], gemm_f32.PLAIN, t.arch)
        vinfo = gemm_validate.check32(text, cfg, kw["kind"], kw["b_layout"], gemm_f32.PLAIN)
        smem = gemm_f32.smem_bytes(cfg)
    use = ptxas_usage(text, t.arch, fmad=False)
    if smem > t.smem:
        raise NvSmemError(f"[TS888] Lumen {family} {cfg} needs {smem} bytes of shared memory, above "
                          f"the {t.smem} one block has on {t.arch}")
    return dict(target=t.arch, family=family, config=str(cfg), smem=smem, validated=True, validator=vinfo,
                **use)
