"""`@truestar.verified_autotune`: Triton autotuning that checks every config's answer, not only its
time (R7).

`@triton.autotune` times each config and keeps the fastest. A config that computes the wrong
answer (a block size that does not divide a dimension the kernel assumes it divides, a miscompiled
unroll, a dropped last tile) is kept if it is fastest, and nothing says so. Here, on the first call
for each autotune key:

1. the tolerance is derived once from the reference function in float64 (truestar.tolerance: a per
   element bound from a rounded run and an error model of the dtype, no rtol or atol);
2. each config runs on the real arguments with every output prefilled with NaN (and the
   `reset_to_zero` arguments zeroed), and its outputs are checked against that tolerance; a config
   that fails is removed from the tuning set with a named reason (TS207: which outputs, how many
   elements, where they sit, the error in ulps) and a VerifiedAutotuneWarning;
3. only the configs that pass are timed (triton.testing.do_bench, as triton.autotune does) and the
   fastest of them is used and cached for the key.

If no config passes, the call raises VerifiedAutotuneError listing every reason: a wrong result is
never returned. Usage, with the same arguments as triton.autotune plus the reference:

    @truestar.verified_autotune(configs=[...], key=["N"], reference=lambda x: torch.softmax(x, -1),
                                inputs=["x_ptr"], outputs=["y_ptr"])
    @triton.jit
    def softmax_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr): ...

    softmax_kernel[grid](x, y, N)

`reference` takes the tensors named in `inputs`, in that order, and returns the tensors named in
`outputs` (one tensor, or a tuple in that order). `.reports` maps each key to a TuneReport.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .tolerance import clear_cache, derive


class VerifiedAutotuneError(RuntimeError):
    """No autotune config computes the right answer for these arguments (code TS207)."""

    code = "TS207"


class VerifiedAutotuneWarning(UserWarning):
    """An autotune config was removed because its answer is wrong (TS207)."""


@dataclass
class ConfigResult:
    """One candidate config of a verified autotune: accepted or rejected (with the reason and code),
    its time, and whether it was nondeterministic.
    """
    config: str
    accepted: bool
    ms: Optional[float] = None
    reason: str = ""
    code: str = ""
    nondeterministic: bool = False

    def as_dict(self) -> Dict[str, Any]:
        """The result as a dict.

        Returns:
            The dict.
        """
        return {"config": self.config, "accepted": self.accepted, "ms": self.ms,
                "reason": self.reason, "code": self.code,
                "nondeterministic": self.nondeterministic}


@dataclass
class TuneReport:
    """What one autotune key went through: every config's result, the best, and the time spent deriving
    the bound, checking and benchmarking.
    """
    key: tuple
    results: List[ConfigResult] = field(default_factory=list)
    best: Optional[str] = None
    derive_seconds: float = 0.0
    check_seconds: float = 0.0
    bench_seconds: float = 0.0

    @property
    def rejected(self) -> List[ConfigResult]:
        """The configs that were rejected."""
        return [r for r in self.results if not r.accepted]

    def as_dict(self) -> Dict[str, Any]:
        """The report as a dict.

        Returns:
            The dict.
        """
        return {"key": [repr(k) for k in self.key], "best": self.best,
                "results": [r.as_dict() for r in self.results],
                "derive_seconds": self.derive_seconds, "check_seconds": self.check_seconds,
                "bench_seconds": self.bench_seconds}


def _cfg_kwargs(cfg) -> Dict[str, Any]:
    kw = dict(cfg.all_kwargs()) if hasattr(cfg, "all_kwargs") else dict(
        cfg.kwargs, num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    return {k: v for k, v in kw.items() if v is not None}


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal bit for bit, NaN matching NaN of any payload. torch.equal says 0.0 equals -0.0, and
    nan_to_num made NaN equal 0 and inf equal the largest float (DUET-516)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_complex():
        a, b = torch.view_as_real(a), torch.view_as_real(b)
    if not a.is_floating_point():
        return torch.equal(a, b)
    na, nb = torch.isnan(a), torch.isnan(b)
    if not torch.equal(na, nb):
        return False
    ints = {2: torch.int16, 4: torch.int32, 8: torch.int64}
    if a.element_size() not in ints:
        return torch.equal(a.masked_fill(na, 0), b.masked_fill(nb, 0))
    it = ints[a.element_size()]
    return torch.equal(a.masked_fill(na, 0).contiguous().view(it), b.masked_fill(nb, 0).contiguous().view(it))


def _cfg_name(cfg) -> str:
    return ", ".join(f"{k}={v}" for k, v in _cfg_kwargs(cfg).items())


class VerifiedAutotuner:
    """An autotuner that times only configs whose outputs pass the check against ``reference`` (and
    repeat bit for bit when ``check_determinism``), once per key.

    Args:
        fn: the Triton kernel.
        configs: the candidate configs.
        key: the argument names whose values select a tuning.
        reference: computes the expected outputs from the inputs.
        inputs: the argument names of the inputs.
        outputs: the argument names of the outputs.
        reset_to_zero: arguments zeroed before every trial.
        warmup: warmup runs per timing.
        rep: timed runs per config.
        check_determinism: reject configs whose outputs differ between two runs (TS207).

    Every trial and the timing start from the inputs as passed; a config that writes into an
    input is removed (TS207) and the input is put back.

    Raises:
        ValueError: TS023 when a named argument is not one of the kernel's.
    """
    def __init__(self, fn, configs: Sequence, key: Sequence[str], reference: Callable,
                 inputs: Sequence[str], outputs: Sequence[str],
                 reset_to_zero: Sequence[str] = (), warmup: int = 25, rep: int = 100,
                 check_determinism: bool = True):
        self.fn = fn
        self.configs = list(configs)
        self.key = list(key)
        self.reference = reference
        self.inputs = list(inputs)
        self.outputs = list(outputs)
        self.reset_to_zero = list(reset_to_zero)
        self.warmup, self.rep = warmup, rep
        self.check_determinism = check_determinism
        self.arg_names = list(fn.arg_names)
        for n in self.key + self.inputs + self.outputs + self.reset_to_zero:
            if n not in self.arg_names:
                raise ValueError(f"[TS023] {n!r} is not an argument of {fn.__name__} "
                                 f"({', '.join(self.arg_names)})")
        self.cache: Dict[tuple, Any] = {}
        self.reports: Dict[tuple, TuneReport] = {}
        self.__name__ = getattr(fn, "__name__", "kernel")

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(grid, args, kwargs)

    # ------------------------------------------------------------------ helpers

    def _named(self, args, kwargs) -> Dict[str, Any]:
        named = dict(zip(self.arg_names, args))
        named.update(kwargs)
        return named

    def _key(self, named) -> tuple:
        k = [named.get(n) for n in self.key]
        k += [str(v.dtype) for v in named.values() if isinstance(v, torch.Tensor)]
        return tuple(k)

    def _launch(self, grid, args, kwargs, cfg, named):
        current = dict(kwargs, **_cfg_kwargs(cfg))
        # no compiler chosen a*b+c contraction unless the caller asks for it by name: with it on, a
        # change of block size can change which products fuse, so the candidates' bits would differ
        current.setdefault("enable_fp_fusion", False)
        g = grid(dict(named, **current)) if callable(grid) else grid
        for n in self.reset_to_zero:
            named[n].zero_()
        if getattr(cfg, "pre_hook", None):
            cfg.pre_hook(dict(named, **current))
        self.fn[g](*args, **current)

    # ------------------------------------------------------------------ tuning

    def _tune(self, grid, args, kwargs, named, key) -> Any:
        rep = TuneReport(key)
        t0 = time.perf_counter()
        ins = tuple(named[n] for n in self.inputs)
        outs = [named[n] for n in self.outputs]
        clear_cache()
        tol = derive(self.reference, ins, like=outs, device=outs[0].device, cache=False)
        # the inputs as the caller passed them: every trial and the timing start from them, so a
        # config that writes into an input cannot change what the next one is checked on (DUET-516)
        out_ptrs = {o.data_ptr() for o in outs if isinstance(o, torch.Tensor)}
        saved = {n: named[n].clone() for n in self.inputs
                 if isinstance(named[n], torch.Tensor) and named[n].data_ptr() not in out_ptrs}

        def restore():
            for n, t in saved.items():
                if not _same_bits(named[n], t):
                    named[n].copy_(t)

        def mutated():
            return [n for n, t in saved.items() if not _same_bits(named[n], t)]

        rep.derive_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        ok_cfgs = []
        for cfg in self.configs:
            name = _cfg_name(cfg)
            for o in outs:
                o.fill_(float("nan")) if o.is_floating_point() else o.fill_(-1)
            restore()
            try:
                self._launch(grid, args, kwargs, cfg, named)
                torch.cuda.synchronize(outs[0].device)
            except Exception as exc:
                rep.results.append(ConfigResult(name, False, reason=f"failed to compile or run: "
                                                                    f"{type(exc).__name__}: "
                                                                    f"{str(exc)[:200]}"))
                continue
            got = [o.clone() for o in outs]
            wrote = mutated()
            if wrote:
                why = f"it writes into its input {', '.join(wrote)}"
                rep.results.append(ConfigResult(name, False, reason=why, code="TS207"))
                warnings.warn(f"[TS207] {self.__name__}: config {name} removed from autotuning: {why}",
                              VerifiedAutotuneWarning, stacklevel=4)
                continue
            res = tol.check(got, explain=False)
            if not res.ok:
                why = res.message()
                rep.results.append(ConfigResult(name, False, reason=why, code="TS207"))
                warnings.warn(f"[TS207] {self.__name__}: config {name} removed from autotuning, its "
                              f"answer is wrong: {why}", VerifiedAutotuneWarning, stacklevel=4)
                continue
            nondet = False
            if self.check_determinism:
                for o in outs:
                    o.fill_(float("nan")) if o.is_floating_point() else o.fill_(-1)
                restore()
                self._launch(grid, args, kwargs, cfg, named)
                torch.cuda.synchronize(outs[0].device)
                nondet = any(not _same_bits(a, b) for a, b in zip(got, outs))
            if nondet:
                # recorded and still timed before 0.4, so the tuner could pick it (DUET-516)
                why = "its outputs differ bit for bit between two runs on the same inputs"
                rep.results.append(ConfigResult(name, False, reason=why, code="TS207", nondeterministic=True))
                warnings.warn(f"[TS207] {self.__name__}: config {name} removed from autotuning: {why}",
                              VerifiedAutotuneWarning, stacklevel=4)
                continue
            ok_cfgs.append(cfg)
            rep.results.append(ConfigResult(name, True, nondeterministic=nondet))
        rep.check_seconds = time.perf_counter() - t1
        restore()
        if not ok_cfgs:
            self.reports[key] = rep
            raise VerifiedAutotuneError(
                f"{self.__name__}: no autotune config gives the right answer for key {key}: "
                + "; ".join(f"[{r.config}] {r.reason}" for r in rep.results))
        from triton.testing import do_bench

        t2 = time.perf_counter()
        times = {}
        for cfg in ok_cfgs:
            try:
                times[id(cfg)] = do_bench(lambda c=cfg: self._launch(grid, args, kwargs, c, named),
                                          warmup=self.warmup, rep=self.rep)
            except Exception:
                times[id(cfg)] = float("inf")
        rep.bench_seconds = time.perf_counter() - t2
        restore()
        best = min(ok_cfgs, key=lambda c: times[id(c)])
        for r, cfg in zip([r for r in rep.results if r.accepted], ok_cfgs):
            r.ms = times[id(cfg)]
        rep.best = _cfg_name(best)
        self.reports[key] = rep
        return best

    def run(self, grid, args, kwargs):
        """Launch the kernel with the best config for this key, tuning it on first use.

        Args:
            grid: the launch grid.
            args: the positional arguments.
            kwargs: the keyword arguments.
        """
        named = self._named(args, kwargs)
        key = self._key(named)
        if key not in self.cache:
            self.cache[key] = self._tune(grid, args, kwargs, named, key)
        cfg = self.cache[key]
        self._launch(grid, args, kwargs, cfg, named)

    @property
    def best_config(self):
        """The config chosen for the first key tuned, or None before any."""
        return next(iter(self.cache.values()), None)


def verified_autotune(configs: Sequence, key: Sequence[str], reference: Callable,
                      inputs: Sequence[str], outputs: Sequence[str],
                      reset_to_zero: Sequence[str] = (), warmup: int = 25, rep: int = 100,
                      check_determinism: bool = True) -> Callable[[Any], Any]:
    """Decorator for a @triton.jit kernel: autotune like triton.autotune, but check every config's answer first.

    On the first call for each autotune key every config runs on the real arguments with its outputs prefilled with
    NaN, and its outputs are checked against ``reference`` in float64 with a derived tolerance. A config that fails is
    removed from the tuning set with a named reason (TS207) and a ``VerifiedAutotuneWarning``; only the configs that
    pass are timed (``triton.testing.do_bench``) and the fastest is cached for the key. The module docstring has the
    full account. Usage:

        @truestar.verified_autotune(configs=[...], key=["N"], reference=lambda x: torch.softmax(x, -1),
                                    inputs=["x_ptr"], outputs=["y_ptr"])
        @triton.jit
        def softmax_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr): ...

        softmax_kernel[grid](x, y, N)

    Args:
        configs: the ``triton.Config`` candidates, as for ``triton.autotune``.
        key: argument names whose values select a separate tuning (and the dtypes of the tensors are added).
        reference: takes the tensors named in ``inputs``, in that order, and returns the tensors named in ``outputs``
            (one tensor, or a tuple in that order); run in float64 to derive the tolerance.
        inputs: names of the kernel arguments that are read.
        outputs: names of the kernel arguments that are written.
        reset_to_zero: default (); names of arguments zeroed before every launch.
        warmup: default 25; the ``do_bench`` warmup, in milliseconds.
        rep: default 100; the ``do_bench`` repetition time, in milliseconds.
        check_determinism: default True; run each passing config twice and remove it (TS207) when its bits differ.
    Returns:
        A decorator. Applied to a ``@triton.jit`` function it gives a ``VerifiedAutotuner``: ``tuned[grid](*args)``
        launches it, ``reports`` maps each key to a ``TuneReport`` (each config's result, the removed ones, ``best``),
        and ``best_config`` is the chosen config.
    Raises:
        ValueError: when a name in ``key``, ``inputs``, ``outputs`` or ``reset_to_zero`` is not an argument of the kernel.
        VerifiedAutotuneError: at the first call for a key, when no config gives the right answer (TS207 for each,
            in the message): a wrong result is never returned.
    Example:
        import torch
        import truestar

        class Kernel:
            # stands in for a @triton.jit function: the decorator reads only its name and argument names
            def __init__(self):
                self.__name__ = "softmax_kernel"
                self.arg_names = ["x_ptr", "y_ptr", "N", "BLOCK"]

        deco = truestar.verified_autotune(configs=[], key=["N"], reference=lambda x: torch.softmax(x, -1),
                                          inputs=["x_ptr"], outputs=["y_ptr"], warmup=5, rep=10)
        tuned = deco(Kernel())
        assert tuned.key == ["N"] and tuned.inputs == ["x_ptr"] and tuned.outputs == ["y_ptr"]
        assert tuned.reports == {} and tuned.best_config is None        # nothing is tuned until the first launch
        bad = truestar.verified_autotune(configs=[], key=["N"], reference=lambda x: x, inputs=["x_ptr"],
                                         outputs=["out_ptr"])
        try:
            bad(Kernel())
        except ValueError as e:
            assert "'out_ptr' is not an argument of softmax_kernel" in str(e), e
        else:
            raise AssertionError("an output that is not a kernel argument was accepted")
    """

    def deco(fn):
        return VerifiedAutotuner(fn, configs, key, reference, inputs, outputs, reset_to_zero,
                                 warmup, rep, check_determinism)

    return deco
