"""truestar.optim: optimizers, learning rate schedules and clipping as pure functions over parameter
trees (docs/OPTIM.md).

    opt = optim.AdamW(lr=optim.warmup_cosine(3e-4, warmup=100, total=2000), weight_decay=0.1)
    state = opt.init(params)                                 # {"m": tree, "v": tree}
    params, state = opt.update(params, grads, state, step=0)  # eager, pure: nothing is mutated

The same update is compiled into one training step program by ``truestar.train_step``: the
per step scalars (``scalars``) and the per tensor rule (``leaf``) are written in the native subset
and translated from their source, so the eager update and the compiled one are one definition.

Bias corrections are ``-expm1(t ln b)``, not ``1 - b ** t``: for small t, ``b ** t`` is close to 1
and the subtraction cancels (in float32 at t = 1 with b = 0.999 the relative error of ``1 - b ** t``
is about 6e-5; ``-expm1`` keeps it at a few units in the last place at every t).
"""

from __future__ import annotations

import bisect
import dataclasses
import math
from typing import Any, Dict, Optional, Tuple, Union

import torch

from .. import pytree
from ..frontend import ops
from ..nn.core import inline

# ----------------------------------------------------------------------------- schedules


@dataclasses.dataclass(frozen=True)
class Constant:
    """A schedule returning the fixed learning rate ``lr`` at every step.

    Args:
        lr: the learning rate (float).
    Example:
        from truestar import optim

        sched = optim.Constant(0.01)
        assert sched(0) == sched(1000) == 0.01
        print(sched(5))
    """

    lr: float

    def __call__(self, step: int) -> float:
        return float(self.lr)


@dataclasses.dataclass(frozen=True)
class WarmupCosine:
    """Linear warmup from ``start * peak`` to ``peak`` over ``warmup`` steps, then a half cosine from
    ``peak`` to ``final`` at step ``total``; ``final`` after that. ``step`` is the number of updates
    already applied (the first update uses step 0).

    Args:
        peak: learning rate at the end of the warmup (float).
        warmup: number of warmup steps (int).
        total: step at which the cosine reaches ``final`` (int).
        final: learning rate from ``total`` on (float, default 0.0).
        start: fraction of ``peak`` the warmup starts from (float, default 0.0).
    Example:
        import math
        from truestar import optim

        sched = optim.WarmupCosine(peak=1.0, warmup=2, total=6)
        assert sched(0) == 0.0 and sched(1) == 0.5 and sched(2) == 1.0
        assert math.isclose(sched(4), 0.5) and sched(6) == 0.0
        print([round(sched(i), 3) for i in range(7)])
    """

    peak: float
    warmup: int
    total: int
    final: float = 0.0
    start: float = 0.0

    def __call__(self, step: int) -> float:
        s = int(step)
        if self.warmup > 0 and s < self.warmup:
            f = self.start + (1.0 - self.start) * s / self.warmup
            return self.peak * f
        if s >= self.total:
            return float(self.final)
        span = max(self.total - self.warmup, 1)
        c = 0.5 * (1.0 + math.cos(math.pi * (s - self.warmup) / span))
        return self.final + (self.peak - self.final) * c


@dataclasses.dataclass(frozen=True)
class WarmupLinear:
    """Linear warmup to ``peak`` over ``warmup`` steps, then linear decay to ``final`` at ``total``.

    Args:
        peak: learning rate at the end of the warmup (float).
        warmup: number of warmup steps (int).
        total: step at which the decay reaches ``final`` (int).
        final: learning rate from ``total`` on (float, default 0.0).
    Example:
        import math
        from truestar import optim

        sched = optim.WarmupLinear(peak=1.0, warmup=2, total=6)
        assert sched(1) == 0.5 and sched(2) == 1.0
        assert math.isclose(sched(4), 0.5) and sched(6) == 0.0 and sched(9) == 0.0
        print([sched(i) for i in range(7)])
    """

    peak: float
    warmup: int
    total: int
    final: float = 0.0

    def __call__(self, step: int) -> float:
        s = int(step)
        if self.warmup > 0 and s < self.warmup:
            return self.peak * s / self.warmup
        if s >= self.total:
            return float(self.final)
        f = (s - self.warmup) / max(self.total - self.warmup, 1)
        return self.peak + (self.final - self.peak) * f


def constant(lr: float) -> Constant:
    """A :class:`Constant` schedule at ``lr``.

    Args:
        lr: the learning rate (float).
    Returns:
        A Constant schedule.
    Example:
        from truestar import optim

        sched = optim.constant(3e-4)
        assert isinstance(sched, optim.Constant) and sched(0) == sched(10) == 3e-4
        print(sched(7))
    """
    return Constant(float(lr))


def warmup_cosine(peak: float, warmup: int, total: int, final: float = 0.0, start: float = 0.0) -> WarmupCosine:
    """:class:`WarmupCosine`: linear warmup to ``peak`` over ``warmup`` steps, then a half cosine to ``final``
    at step ``total``.

    ``step`` is the number of updates already applied, so the first update uses step 0: during warmup
    the rate is ``peak * (start + (1 - start) * step / warmup)``, from ``warmup`` to ``total`` it follows
    a half cosine from ``peak`` down to ``final``, and from ``total`` on it stays at ``final``. Pass the
    schedule as ``lr`` of any optimizer; ``truestar.train_step`` computes the rate of every step from the
    step count, so a resumed run gets the same rates. The arguments are not range checked.

    Args:
        peak: the learning rate at the end of warmup, a float.
        warmup: the number of warmup steps, an int; 0 starts the cosine at step 0.
        total: the step at which the cosine reaches ``final``, an int (normally above ``warmup``).
        final: default 0.0; the learning rate at step ``total`` and after.
        start: default 0.0; the rate at step 0 as a fraction of ``peak`` (0.0 starts from zero).
    Returns:
        A frozen :class:`WarmupCosine`, a callable ``step -> float`` learning rate.
    Example:
        import math

        import torch
        import truestar
        from truestar import Tensor, nn, optim

        sched = optim.warmup_cosine(1e-2, warmup=2, total=6, final=1e-3)
        assert sched(0) == 0.0 and math.isclose(sched(1), 5e-3) and math.isclose(sched(2), 1e-2)
        assert sched(6) == 1e-3 and sched(100) == 1e-3

        net = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 2))


        @truestar.native
        def loss(p: net.spec, x: Tensor["B", 6], y: Tensor["B", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, x), y)


        step = truestar.train_step(loss, optim.AdamW(lr=sched))
        ts = step.init(net.init(seed=0))
        torch.manual_seed(0)
        x = torch.randn(16, 6)
        y = x[:, :2].argmax(-1)
        losses = []
        for i in range(6):
            ts, r = step(ts, x, y)
            assert math.isclose(r.lr, sched(i), abs_tol=1e-12)
            losses.append(r.loss)
        assert losses[-1] < losses[0]
    """
    return WarmupCosine(float(peak), int(warmup), int(total), float(final), float(start))


def warmup_linear(peak: float, warmup: int, total: int, final: float = 0.0) -> WarmupLinear:
    """:class:`WarmupLinear`: linear warmup to ``peak`` over ``warmup`` steps, then linear decay to ``final``
    at step ``total``.

    Args:
        peak: learning rate at the end of the warmup (float).
        warmup: number of warmup steps (int).
        total: step at which the decay reaches ``final`` (int).
        final: learning rate from ``total`` on (float, default 0.0).
    Returns:
        A WarmupLinear schedule.
    Example:
        import math
        from truestar import optim

        sched = optim.warmup_linear(0.1, warmup=4, total=8, final=0.01)
        assert isinstance(sched, optim.WarmupLinear)
        assert math.isclose(sched(4), 0.1) and math.isclose(sched(8), 0.01)
        print(round(sched(6), 4))
    """
    return WarmupLinear(float(peak), int(warmup), int(total), float(final))


@dataclasses.dataclass(frozen=True)
class StepDecay:
    """``lr * gamma ** (step // every)``: torch's StepLR.

    Args:
        lr: starting learning rate (float).
        every: number of steps between decays (int, at least 1).
        gamma: factor applied at each decay (float, default 0.1).
    Example:
        import math

        import torch
        from truestar import optim

        sched = optim.StepDecay(0.1, every=3, gamma=0.5)
        p = torch.nn.Parameter(torch.zeros(1))
        t_opt = torch.optim.SGD([p], lr=0.1)
        t_sched = torch.optim.lr_scheduler.StepLR(t_opt, step_size=3, gamma=0.5)
        for step in range(8):
            assert math.isclose(sched(step), t_opt.param_groups[0]["lr"])
            t_opt.step()
            t_sched.step()
        print([sched(i) for i in range(8)])
    """

    lr: float
    every: int
    gamma: float = 0.1

    def __call__(self, step: int) -> float:
        return self.lr * self.gamma ** (int(step) // self.every)


@dataclasses.dataclass(frozen=True)
class MultiStep:
    """``lr * gamma ** (number of milestones <= step)``: torch's MultiStepLR.

    Args:
        lr: starting learning rate (float).
        milestones: steps at which the rate is multiplied by ``gamma``, in ascending order (tuple of ints).
        gamma: factor applied at each milestone (float, default 0.1).
    Example:
        import math

        import torch
        from truestar import optim

        sched = optim.MultiStep(0.1, milestones=(2, 5), gamma=0.1)
        p = torch.nn.Parameter(torch.zeros(1))
        t_opt = torch.optim.SGD([p], lr=0.1)
        t_sched = torch.optim.lr_scheduler.MultiStepLR(t_opt, milestones=[2, 5], gamma=0.1)
        for step in range(7):
            assert math.isclose(sched(step), t_opt.param_groups[0]["lr"])
            t_opt.step()
            t_sched.step()
        print([sched(i) for i in range(7)])
    """

    lr: float
    milestones: Tuple[int, ...]
    gamma: float = 0.1

    def __call__(self, step: int) -> float:
        return self.lr * self.gamma ** bisect.bisect_right(self.milestones, int(step))


@dataclasses.dataclass(frozen=True)
class Exponential:
    """``lr * gamma ** step``: torch's ExponentialLR.

    Args:
        lr: starting learning rate (float).
        gamma: factor applied per step (float).
    Example:
        import math

        import torch
        from truestar import optim

        sched = optim.Exponential(0.1, gamma=0.9)
        p = torch.nn.Parameter(torch.zeros(1))
        t_opt = torch.optim.SGD([p], lr=0.1)
        t_sched = torch.optim.lr_scheduler.ExponentialLR(t_opt, gamma=0.9)
        for step in range(5):
            assert math.isclose(sched(step), t_opt.param_groups[0]["lr"])
            t_opt.step()
            t_sched.step()
        print(round(sched(4), 6))
    """

    lr: float
    gamma: float

    def __call__(self, step: int) -> float:
        return self.lr * self.gamma ** int(step)


@dataclasses.dataclass(frozen=True)
class Polynomial:
    """``final + (lr - final) * (1 - min(step, total) / total) ** power``; with final 0, torch's
    PolynomialLR.

    Args:
        lr: starting learning rate (float).
        total: step at which the rate reaches ``final`` (int, at least 1).
        power: exponent of the decay (float, default 1.0).
        final: learning rate from ``total`` on (float, default 0.0).
    Example:
        import math

        import torch
        from truestar import optim

        sched = optim.Polynomial(0.1, total=4, power=2.0)
        p = torch.nn.Parameter(torch.zeros(1))
        t_opt = torch.optim.SGD([p], lr=0.1)
        t_sched = torch.optim.lr_scheduler.PolynomialLR(t_opt, total_iters=4, power=2.0)
        for step in range(6):
            assert math.isclose(sched(step), t_opt.param_groups[0]["lr"], abs_tol=1e-12)
            t_opt.step()
            t_sched.step()
        print([round(sched(i), 5) for i in range(6)])
    """

    lr: float
    total: int
    power: float = 1.0
    final: float = 0.0

    def __call__(self, step: int) -> float:
        f = (1.0 - min(int(step), self.total) / self.total) ** self.power
        return self.final + (self.lr - self.final) * f


@dataclasses.dataclass(frozen=True)
class CosineRestarts:
    """SGDR (Loshchilov and Hutter 2017): a half cosine from ``lr`` to ``final`` over ``period``
    steps, restarted, each period ``mult`` times longer: torch's CosineAnnealingWarmRestarts.

    Args:
        lr: learning rate at the start of each period (float).
        period: length of the first period in steps (int, at least 1).
        mult: factor each period is longer than the one before (int, default 1, at least 1).
        final: learning rate at the end of a period (float, default 0.0).
    Example:
        import math

        import torch
        from truestar import optim

        sched = optim.CosineRestarts(0.1, period=3, mult=2)
        p = torch.nn.Parameter(torch.zeros(1))
        t_opt = torch.optim.SGD([p], lr=0.1)
        t_sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(t_opt, T_0=3, T_mult=2)
        for step in range(12):
            assert math.isclose(sched(step), t_opt.param_groups[0]["lr"], rel_tol=1e-9, abs_tol=1e-12)
            t_opt.step()
            t_sched.step()
        assert sched(3) == 0.1                   # the first restart
        print([round(sched(i), 4) for i in range(10)])
    """

    lr: float
    period: int
    mult: int = 1
    final: float = 0.0

    def __call__(self, step: int) -> float:
        s, t = int(step), self.period
        if self.mult == 1:
            s = s % t
        else:
            # the cycle holding s: the first n with period (mult^n - 1) / (mult - 1) > s
            n = int(math.log(s / t * (self.mult - 1) + 1, self.mult)) if s >= t else 0
            start = t * (self.mult ** n - 1) // (self.mult - 1)
            while start > s:                                   # guard the float log at a boundary
                n -= 1
                start = t * (self.mult ** n - 1) // (self.mult - 1)
            while s >= start + t * self.mult ** n:
                start += t * self.mult ** n
                n += 1
            s, t = s - start, t * self.mult ** n
        return self.final + (self.lr - self.final) * (1.0 + math.cos(math.pi * s / t)) / 2.0


@dataclasses.dataclass(frozen=True)
class OneCycle:
    """The one cycle policy (Smith and Topin 2018) as torch's OneCycleLR defines it: from
    ``peak / div`` up to ``peak`` over the first ``pct_start`` of ``total`` steps, then down to
    ``peak / div / final_div`` (with ``three_phase``: down to ``peak / div``, then to the minimum).
    ``anneal`` "cos" or "linear".

    Args:
        peak: the highest learning rate (float).
        total: number of steps of the whole cycle (int, at least 2).
        pct_start: fraction of ``total`` spent rising to ``peak`` (float in (0, 1), default 0.3).
        div: ``peak / div`` is the starting rate (float, default 25.0).
        final_div: the final rate is ``peak / div / final_div`` (float, default 1e4).
        anneal: "cos" or "linear" (default "cos").
        three_phase: whether the cycle has a middle phase back down to ``peak / div`` (default False).
    Raises:
        ValueError: when ``anneal`` is not "cos" or "linear", or ``pct_start`` or ``total`` is out of range.
    Example:
        import math

        import torch
        from truestar import optim

        sched = optim.OneCycle(0.1, total=10)
        p = torch.nn.Parameter(torch.zeros(1))
        t_opt = torch.optim.SGD([p], lr=0.1)
        t_sched = torch.optim.lr_scheduler.OneCycleLR(t_opt, max_lr=0.1, total_steps=10, cycle_momentum=False)
        for step in range(10):
            assert math.isclose(sched(step), t_opt.param_groups[0]["lr"], rel_tol=1e-9, abs_tol=1e-12)
            t_opt.step()
            t_sched.step()
        print(max(sched(i) for i in range(10)))
    """

    peak: float
    total: int
    pct_start: float = 0.3
    div: float = 25.0
    final_div: float = 1e4
    anneal: str = "cos"
    three_phase: bool = False

    def __post_init__(self):
        if self.anneal not in ("cos", "linear"):
            raise ValueError(f"[TS1807] anneal must be 'cos' or 'linear', got {self.anneal!r}")
        if not 0.0 < self.pct_start < 1.0 or self.total < 2:
            raise ValueError("[TS1807] need 0 < pct_start < 1 and total >= 2")

    def __call__(self, step: int) -> float:
        lo = self.peak / self.div
        end = lo / self.final_div
        a = float(self.pct_start * self.total) - 1
        if self.three_phase:
            phases = [(a, lo, self.peak), (float(2 * self.pct_start * self.total) - 2, self.peak, lo),
                      (self.total - 1, lo, end)]
        else:
            phases = [(a, lo, self.peak), (self.total - 1, self.peak, end)]
        s, begin = int(step), 0.0
        for i, (stop, x, y) in enumerate(phases):
            if s <= stop or i == len(phases) - 1:
                pct = (s - begin) / (stop - begin)
                if self.anneal == "cos":
                    return y + (x - y) / 2.0 * (math.cos(math.pi * pct) + 1)
                return (y - x) * pct + x
            begin = stop
        raise AssertionError("unreachable")


@dataclasses.dataclass(frozen=True)
class Warmup:
    """Linear warmup over ``steps`` updates from ``start * then(0)`` to ``then(0)``, then the
    schedule ``then`` from its own step 0: torch's ``SequentialLR([LinearLR(start, 1, steps), then],
    [steps])``.

    Args:
        then: the schedule that follows the warmup.
        steps: number of warmup steps (int).
        start: fraction of ``then(0)`` the warmup starts from (float, default 0.0).
    Example:
        import math
        from truestar import optim

        sched = optim.Warmup(optim.exponential(1.0, 0.5), steps=4)
        assert [sched(i) for i in range(4)] == [0.0, 0.25, 0.5, 0.75]
        assert sched(4) == 1.0 and math.isclose(sched(5), 0.5)       # then the exponential from its own step 0
        print([sched(i) for i in range(7)])
    """

    then: Any
    steps: int
    start: float = 0.0

    def __call__(self, step: int) -> float:
        s = int(step)
        if s < self.steps:
            return self.then(0) * (self.start + (1.0 - self.start) * s / self.steps)
        return self.then(s - self.steps)


def step_decay(lr: float, every: int, gamma: float = 0.1) -> StepDecay:
    """``lr`` multiplied by ``gamma`` every ``every`` steps, torch's StepLR.

    The rate at step ``s`` is ``lr * gamma ** (s // every)``.

    Args:
        lr: the starting learning rate, a float.
        every: the number of steps between decays, an int of at least 1.
        gamma: default 0.1; the factor applied at each decay.
    Returns:
        A frozen :class:`StepDecay`, a callable ``step -> float``. Pass it as ``lr`` of any optimizer.
    Raises:
        ValueError: when ``every`` is below 1.
    Example:
        import math

        from truestar import optim

        sched = optim.step_decay(0.4, every=2, gamma=0.5)
        assert sched(0) == 0.4 and sched(1) == 0.4
        assert math.isclose(sched(2), 0.2) and math.isclose(sched(4), 0.1)
        try:
            optim.step_decay(0.4, every=0)
        except ValueError:
            pass
        else:
            raise AssertionError("every = 0 was accepted")
    """
    if int(every) < 1:
        raise ValueError(f"[TS1807] every must be >= 1, got {every}")
    return StepDecay(float(lr), int(every), float(gamma))


def multistep(lr: float, milestones, gamma: float = 0.1) -> MultiStep:
    """:class:`MultiStep`: ``lr`` multiplied by ``gamma`` at each of ``milestones`` (sorted here), as torch's
    MultiStepLR.

    Args:
        lr: starting learning rate (float).
        milestones: steps at which the rate is multiplied by ``gamma`` (any iterable of ints, sorted here).
        gamma: factor applied at each milestone (float, default 0.1).
    Returns:
        A MultiStep schedule.
    Example:
        import math
        from truestar import optim

        sched = optim.multistep(1.0, [5, 2], gamma=0.5)       # milestones are sorted
        assert sched.milestones == (2, 5)
        assert sched(1) == 1.0 and sched(2) == 0.5 and sched(5) == 0.25
        print(sched(9))
    """
    ms = tuple(sorted(int(m) for m in milestones))
    return MultiStep(float(lr), ms, float(gamma))


def exponential(lr: float, gamma: float) -> Exponential:
    """:class:`Exponential`: ``lr * gamma ** step`` (torch's ExponentialLR).

    Args:
        lr: starting learning rate (float).
        gamma: factor applied per step (float).
    Returns:
        An Exponential schedule.
    Example:
        import math
        from truestar import optim

        sched = optim.exponential(1.0, 0.5)
        assert isinstance(sched, optim.Exponential)
        assert sched(0) == 1.0 and math.isclose(sched(3), 0.125)
        print(sched(3))
    """
    return Exponential(float(lr), float(gamma))


def polynomial(lr: float, total: int, power: float = 1.0, final: float = 0.0) -> Polynomial:
    """:class:`Polynomial`: decay from ``lr`` to ``final`` over ``total`` steps with exponent ``power``;
    ``total`` must be at least 1.

    Args:
        lr: starting learning rate (float).
        total: steps over which the rate decays (int, at least 1).
        power: exponent of the decay (float, default 1.0).
        final: learning rate from ``total`` on (float, default 0.0).
    Returns:
        A Polynomial schedule.
    Raises:
        ValueError: when ``total`` is below 1.
    Example:
        from truestar import optim

        sched = optim.polynomial(1.0, total=4, final=0.2)
        assert sched(0) == 1.0 and sched(4) == 0.2 and sched(10) == 0.2
        try:
            optim.polynomial(1.0, total=0)
        except ValueError:
            print("total 0 is refused")
    """
    if int(total) < 1:
        raise ValueError(f"[TS1807] total must be >= 1, got {total}")
    return Polynomial(float(lr), int(total), float(power), float(final))


def cosine_restarts(lr: float, period: int, mult: int = 1, final: float = 0.0) -> CosineRestarts:
    """SGDR: a half cosine from ``lr`` to ``final`` over ``period`` steps, restarted, torch's warm restarts.

    Each period is ``mult`` times longer than the one before (Loshchilov and Hutter 2017). Within a period of
    length ``t`` the rate at its step ``s`` is ``final + (lr - final) * (1 + cos(pi s / t)) / 2``.

    Args:
        lr: the rate at the start of every period, a float.
        period: the length of the first period in steps, an int of at least 1.
        mult: default 1; the growth factor of each next period, an int of at least 1.
        final: default 0.0; the rate a period decays toward.
    Returns:
        A frozen :class:`CosineRestarts`, a callable ``step -> float``. Pass it as ``lr`` of any optimizer.
    Raises:
        ValueError: when ``period`` or ``mult`` is below 1.
    Example:
        import math

        from truestar import optim

        sched = optim.cosine_restarts(1.0, period=4)
        assert sched(0) == 1.0 and math.isclose(sched(2), 0.5, abs_tol=1e-12) and sched(4) == 1.0
        longer = optim.cosine_restarts(1.0, period=4, mult=2)      # periods of 4, 8, 16 steps
        assert longer(4) == 1.0 and math.isclose(longer(8), 0.5, abs_tol=1e-12) and longer(12) == 1.0
        assert longer(11) < 0.05
        try:
            optim.cosine_restarts(1.0, period=0)
        except ValueError:
            pass
        else:
            raise AssertionError("period = 0 was accepted")
    """
    if int(period) < 1 or int(mult) < 1:
        raise ValueError(f"[TS1807] need period >= 1 and an integer mult >= 1, got {period}, {mult}")
    return CosineRestarts(float(lr), int(period), int(mult), float(final))


def one_cycle(peak: float, total: int, pct_start: float = 0.3, div: float = 25.0, final_div: float = 1e4,
              anneal: str = "cos", three_phase: bool = False) -> OneCycle:
    """The one cycle policy: a rise to ``peak`` over the first ``pct_start`` of ``total`` steps, then a fall.

    The rate starts at ``peak / div``, reaches ``peak`` at step ``pct_start * total - 1`` and ends at
    ``peak / div / final_div`` at step ``total - 1``, as torch's OneCycleLR (Smith and Topin 2018).

    Args:
        peak: the highest rate, a float.
        total: the number of steps of the cycle, an int of at least 2.
        pct_start: default 0.3; the fraction of ``total`` spent rising, strictly between 0 and 1.
        div: default 25.0; the starting rate is ``peak / div``.
        final_div: default 1e4; the final rate is the starting rate divided by this.
        anneal: default "cos"; "cos" or "linear" shapes both legs.
        three_phase: default False; True rises, falls back to ``peak / div``, then falls to the minimum.
    Returns:
        A frozen :class:`OneCycle`, a callable ``step -> float``. Pass it as ``lr`` of any optimizer.
    Raises:
        ValueError: when ``anneal`` is not "cos" or "linear", ``pct_start`` is outside (0, 1) or ``total`` is below 2.
    Example:
        import math

        from truestar import optim

        sched = optim.one_cycle(1.0, total=10)
        assert math.isclose(sched(0), 0.04, abs_tol=1e-12)                    # peak / div
        assert math.isclose(sched(2), 1.0, abs_tol=1e-12)                     # the peak, at step 0.3 * 10 - 1
        assert math.isclose(sched(9), 4e-6, rel_tol=1e-9)                     # peak / div / final_div
        assert 4e-6 < sched(5) < 1.0
        try:
            optim.one_cycle(1.0, total=10, anneal="exp")
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown anneal was accepted")
    """
    return OneCycle(float(peak), int(total), float(pct_start), float(div), float(final_div), anneal, bool(three_phase))


def warmup(then, steps: int, start: float = 0.0) -> Warmup:
    """Put a linear warmup of ``steps`` updates in front of any schedule (or a constant learning rate).

    For update ``s`` below ``steps`` the rate is ``then(0) * (start + (1 - start) * s / steps)``; from ``steps``
    on it is ``then(s - steps)``, so ``then`` starts from its own step 0 (torch's
    ``SequentialLR([LinearLR(start, 1, steps), then], [steps])``).

    Args:
        then: a number >= 0 (a constant rate) or a schedule, a callable ``step -> lr``.
        steps: the number of warmup updates, an int of at least 1.
        start: default 0.0; the rate at step 0 as a fraction of ``then(0)``.
    Returns:
        A frozen :class:`Warmup`, a callable ``step -> float``. Pass it as ``lr`` of any optimizer.
    Raises:
        ValueError: when ``steps`` is below 1, or ``then`` is a negative number.
    Example:
        import math

        from truestar import optim

        sched = optim.warmup(optim.step_decay(0.4, every=2, gamma=0.5), steps=4)
        assert sched(0) == 0.0 and math.isclose(sched(2), 0.2) and math.isclose(sched(4), 0.4)
        assert math.isclose(sched(6), 0.2) and math.isclose(sched(8), 0.1)     # then(2), then(4)
        assert optim.warmup(0.1, 2, start=0.5)(0) == 0.05                       # a constant rate, from half
        try:
            optim.warmup(0.1, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("zero warmup steps were accepted")
    """
    if int(steps) < 1:
        raise ValueError(f"[TS1807] steps must be >= 1, got {steps}")
    return Warmup(_schedule(then), int(steps), float(start))


Schedule = Union[Constant, WarmupCosine, WarmupLinear, StepDecay, MultiStep, Exponential, Polynomial,
                 CosineRestarts, OneCycle, Warmup]


def _schedule(lr) -> Schedule:
    if isinstance(lr, (int, float)):
        if not lr >= 0:
            raise ValueError(f"[TS1806] lr must be >= 0, got {lr}")
        return Constant(float(lr))
    if callable(lr):
        return lr
    raise TypeError(f"[TS1806] lr must be a number or a schedule (step -> lr), got {type(lr).__name__}")


# ----------------------------------------------------------------------------- clipping


@inline
def global_norm(grads, norm_type=2.0):
    """The norm of all entries of every tensor in the list ``grads`` taken as one vector:
    ``norm_type`` 2 (sqrt of the sum of squares), 1 (sum of absolute values) or ``inf`` (largest
    absolute value), as torch.nn.utils.clip_grad_norm_ computes it."""
    if norm_type == math.inf:
        total = ops.amax(ops.abs(grads[0]))
        for g in grads[1:]:
            total = ops.maximum(total, ops.amax(ops.abs(g)))
        return total
    total = 0.0
    if norm_type == 1.0:
        for g in grads:
            total = total + ops.sum(ops.abs(g))
        return total
    for g in grads:
        total = total + ops.sum(g * g)
    return ops.sqrt(total)


@inline
def norm_part(g, norm_type=2.0):
    """One tensor's share of ``global_norm``: the sum of its squares (``norm_type`` 2), of its
    magnitudes (1) or its largest magnitude (``inf``), the ops ``global_norm`` applies to it."""
    if norm_type == math.inf:
        return ops.amax(ops.abs(g))
    if norm_type == 1.0:
        return ops.sum(ops.abs(g))
    return ops.sum(g * g)


@inline
def norm_of_parts(parts, norm_type=2.0):
    """``global_norm`` from every tensor's ``norm_part``, combined in list order exactly as
    ``global_norm`` combines them. A step with sharded gradients computes each part where the
    tensor lives and combines them here, which gives the bits of the single device norm."""
    if norm_type == math.inf:
        total = parts[0]
        for q in parts[1:]:
            total = ops.maximum(total, q)
        return total
    total = 0.0
    if norm_type == 1.0:
        for q in parts:
            total = total + q
        return total
    for q in parts:
        total = total + q
    return ops.sqrt(total)


@inline
def clip_by_global_norm(grads, max_norm, norm=None, norm_type=2.0):
    """Scale every gradient by min(1, max_norm / (norm + 1e-6)), the factor of torch.nn.utils.clip_grad_norm_.

    The norm is that of all entries of every tensor taken as one vector. It works eagerly on tensors and inside a
    native function (it is one of the ``@inline`` helpers).

    Args:
        grads: a list of gradient tensors.
        max_norm: the largest norm to allow.
        norm: default None, computed here with ``global_norm``; pass it to reuse a norm you already have.
        norm_type: default 2.0; 2, 1 or ``inf``.
    Returns:
        ``(clipped, norm)``: the list of scaled gradients, in the dtype of each input, and the norm before clipping.
    Example:
        import torch
        from truestar import optim

        grads = [torch.tensor([3.0, 0.0], dtype=torch.float64), torch.tensor([0.0, 4.0], dtype=torch.float64)]
        clipped, norm = optim.clip_by_global_norm(grads, 1.0)
        assert abs(float(norm) - 5.0) < 1e-12
        total = torch.sqrt(sum((g * g).sum() for g in clipped))
        assert abs(float(total) - 1.0) < 1e-5                                   # 1 / (5 + 1e-6) of the original
        small, _ = optim.clip_by_global_norm([g * 1e-3 for g in grads], 1.0)
        assert all(torch.equal(s, g * 1e-3) for s, g in zip(small, grads))      # under the limit: untouched
    """
    if norm is None:
        norm = global_norm(grads, norm_type)
    coef = ops.clamp(max_norm / (norm + 1e-6), max=1.0)
    out = []
    for g in grads:
        out = out + [g * ops.cast(coef, g.dtype)]
    return out, norm


@inline
def stored(x):
    """``x`` as a value of its own: a fusion boundary. The compiled executors fuse a chain of ops into
    one kernel, and a fused kernel need not give the bits of its ops run one by one (a reduction
    inlined under a sum is another loop). A value that passes through a layout op is stored first, so
    what is computed before and after it are separate kernels on every executor. Two reshapes (add a
    leading dim of 1, remove it): no arithmetic, the same value."""
    return ops.reshape(ops.reshape(x, (1,) + tuple(x.shape)), tuple(x.shape))


@inline
def canonical_norm(grads, norm_type=2.0):
    """``global_norm`` with one fixed tree on every executor and in every layout: each tensor's
    ``norm_part`` is a stored value, and the parts are combined in list order (``norm_of_parts``).
    ``global_norm`` has the same ops, but a compiled executor may fuse several tensors' sums into one
    reduction kernel; this is the norm a step with sharded gradients or pipeline stages can reproduce
    bit for bit, because there each part is computed where its tensor lives."""
    parts = []
    for g in grads:
        parts = parts + [stored(norm_part(g, norm_type))]
    return norm_of_parts(parts, norm_type)


@inline
def clip_coef(norm, max_norm):
    """The factor of ``clip_by_global_norm``, min(1, max_norm / (norm + 1e-6)), as a value of its own."""
    return ops.clamp(max_norm / (norm + 1e-6), max=1.0)


@inline
def scale_grads(grads, coef):
    """Every gradient times ``coef``: the second half of ``clip_by_global_norm``, the same ops."""
    out = []
    for g in grads:
        out = out + [g * ops.cast(coef, g.dtype)]
    return out


@inline
def clip_by_value(grads, limit):
    """Clamp every gradient entry to [-limit, limit]: torch.nn.utils.clip_grad_value_."""
    out = []
    for g in grads:
        out = out + [ops.clamp(g, min=-limit, max=limit)]
    return out


# ----------------------------------------------------------------------------- the optimizer protocol


def _leaves(tree):
    return pytree.flatten(tree, lambda x: isinstance(x, torch.Tensor))


class Optimizer:
    """An optimizer is an immutable config with two native subset methods:

    * ``scalars(self, t, lr)``: the per step 0 dim values every tensor's rule needs (``t`` is the
      1 based update number, ``lr`` the learning rate of this update, both float64 0 dim);
    * ``leaf(self, p, g, s, k)``: one tensor's update: param ``p``, gradient ``g``, its slots ``s``
      (a dict, ``slots`` names them) and the scalars ``k``; returns ``(new p, new slots)``.

    ``init`` and ``update`` apply them to whole trees eagerly; ``truestar.train_step`` translates
    the same two methods into the step program.

    Args:
        slots: names of the per tensor state slots, a tuple of str (default empty). The subclasses set it as a class
            attribute and add their own fields, such as ``lr``.
    Example:
        import torch
        from truestar import optim

        opt = optim.SGD(lr=0.5)
        assert isinstance(opt, optim.Optimizer)
        params = {"w": torch.tensor([1.0, 2.0], dtype=torch.float64)}
        state = opt.init(params)
        new, state = opt.update(params, {"w": torch.tensor([1.0, -1.0], dtype=torch.float64)}, state, step=0)
        assert torch.equal(new["w"], torch.tensor([0.5, 2.5], dtype=torch.float64))
        print(opt.config()["optimizer"], new["w"])
    """

    slots: Tuple[str, ...] = ()

    @property
    def schedule(self) -> Schedule:
        """The learning rate as a function of the update number (a constant function when ``lr`` is a number)."""
        return _schedule(self.lr)

    def lr_at(self, step: int) -> float:
        """The learning rate of an update.

        Args:
            step: 0 based update number.
        Returns:
            Float: ``lr`` when it is a number, else the schedule evaluated at ``step``.
        Example:
            from truestar import optim

            opt = optim.AdamW(lr=optim.step_decay(0.1, every=2, gamma=0.5))
            assert [opt.lr_at(s) for s in range(5)] == [0.1, 0.1, 0.05, 0.05, 0.025]
            assert optim.SGD(lr=0.3).lr_at(1000) == 0.3
            print(opt.lr_at(4))
        """
        return float(self.schedule(step))

    def slot_shape(self, slot: str, shape: Tuple[Any, ...]) -> Tuple[Any, ...]:
        """The shape of ``slot`` for a parameter of ``shape`` (the parameter's own shape unless an
        optimizer keeps factored statistics, as Adafactor does).

        Args:
            slot: name of the slot.
            shape: shape of the parameter.
        Returns:
            The shape of that slot as a tuple, the parameter's own shape here.
        """
        return tuple(shape)

    def for_leaf(self, path: str):
        """``(optimizer, lr_scale)`` that updates the parameter at ``path`` (ParamGroups overrides it;
        by default this optimizer at the scheduled learning rate).

        Args:
            path: dotted path of the parameter in the tree.
        Returns:
            The pair ``(optimizer, lr_scale)`` for that parameter: this optimizer and 1.0 here.
        """
        return self, 1.0

    def init(self, params) -> Dict[str, Any]:
        """Zeros for every slot of every tensor, as ``{slot: tree shaped like params}``.

        Args:
            params: tree of parameter tensors.
        Returns:
            A dict ``{slot: tree shaped like params}`` of zero tensors in each parameter's dtype and device.
        Example:
            import torch
            from truestar import optim

            state = optim.AdamW(lr=1e-3).init({"w": torch.ones(2, 3)})
            assert sorted(state) == ["m", "v"] and torch.equal(state["m"]["w"], torch.zeros(2, 3))
            print(sorted(state))
        """
        return {s: _map(params, lambda t: torch.zeros(self.slot_shape(s, tuple(t.shape)), dtype=t.dtype,
                                                    device=t.device))
                for s in self.slots}

    def update(self, params, grads, state, step: int):
        """Eager update of update number ``step`` (0 based): returns ``(new params, new state)``.

        Args:
            params: tree of parameter tensors.
            grads: tree of gradients with the same structure as ``params``.
            state: the dict returned by ``init`` or by the last update.
            step: 0 based update number (int).
        Returns:
            The pair ``(new params, new state)``, trees shaped like the inputs.
        Raises:
            ValueError: when ``grads`` and ``params`` have different tree structures.
        Example:
            import torch
            from truestar import optim

            opt = optim.SGD(lr=0.1)
            params = {"w": torch.tensor([1.0, 1.0], dtype=torch.float64)}
            state = opt.init(params)
            for step in range(2):
                params, state = opt.update(params, {"w": torch.tensor([1.0, -2.0], dtype=torch.float64)}, state, step)
            assert torch.allclose(params["w"], torch.tensor([0.8, 1.4], dtype=torch.float64))
            print(params["w"])
        """
        ps, spec = _leaves(params)
        gs, gspec = _leaves(grads)
        if pytree.describe(spec) != pytree.describe(gspec):
            raise ValueError(f"[TS1808] grads have structure {pytree.describe(gspec)}, params {pytree.describe(spec)}")
        slot_leaves = {s: _leaves(state[s])[0] for s in self.slots}
        t = torch.tensor(float(step + 1), dtype=torch.float64)
        lr = torch.tensor(self.lr_at(step), dtype=torch.float64)
        ks: Dict[Any, Any] = {}
        new_p, new_s = [], {s: [] for s in self.slots}
        for i, (p, g, path) in enumerate(zip(ps, gs, pytree.leaf_paths(spec))):
            opt, scale = self.for_leaf(path)
            if (id(opt), scale) not in ks:
                ks[(id(opt), scale)] = type(opt).scalars(opt, t, lr * scale)
            k = ks[(id(opt), scale)]
            q, sl = type(opt).leaf(opt, p, g, {s: slot_leaves[s][i] for s in self.slots}, k)
            new_p.append(q)
            for s in self.slots:
                new_s[s].append(sl[s])
        return pytree.unflatten(spec, new_p), {s: pytree.unflatten(spec, new_s[s]) for s in self.slots}

    def config(self) -> Dict[str, Any]:
        """The settings of this optimizer as a dict.

        Returns:
            ``{"optimizer": class name, <field>: value, ...}`` over every field; a schedule field becomes its own
            fields plus ``"schedule": class name``.
        Example:
            from truestar import optim

            cfg = optim.SGD(lr=0.1, momentum=0.9).config()
            assert cfg["optimizer"] == "SGD" and cfg["momentum"] == 0.9
            cfg = optim.AdamW(lr=optim.constant(1e-3)).config()
            assert cfg["lr"] == {"lr": 1e-3, "schedule": "Constant"}
            print(cfg["optimizer"])
        """
        out = {"optimizer": type(self).__name__}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            out[f.name] = dataclasses.asdict(v) | {"schedule": type(v).__name__} if dataclasses.is_dataclass(v) else v
        return out


def _map(tree, fn):
    leaves, spec = _leaves(tree)
    return pytree.unflatten(spec, [fn(t) for t in leaves])


def _check_beta(name, b):
    if not 0.0 <= b < 1.0:
        raise ValueError(f"[TS1806] {name} must be in [0, 1), got {b}")


@dataclasses.dataclass(frozen=True)
class SGD(Optimizer):
    """p -= lr * d with d = g (plain), d = buf = momentum * buf + g (heavy ball), or
    d = g + momentum * buf (Nesterov). ``weight_decay`` adds wd * p to g first (L2). Equal to
    torch.optim.SGD with dampening 0.

    A frozen config: ``init(params)`` gives the slots (``{"buf": tree}`` with momentum, else ``{}``) and
    ``update(params, grads, state, step)`` returns ``(new params, new state)`` eagerly; inside
    ``truestar.train_step`` the same rule is compiled into the step program. Invalid settings raise
    ValueError when the config is built.

    Args:
        lr: default 1e-2; a number >= 0 or a schedule (a callable ``step -> lr``, for example
            ``optim.warmup_cosine(...)``).
        momentum: default 0.0; in [0, 1). 0 keeps no slot; above 0 keeps the slot ``buf``.
        nesterov: default False; True uses the Nesterov form and needs ``momentum > 0``.
        weight_decay: default 0.0; L2 decay, ``weight_decay * p`` added to the gradient.
    Returns:
        A frozen :class:`SGD` optimizer to pass to ``truestar.train_step`` (or to call ``init`` and
        ``update`` on).
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn, optim

        net = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 2))


        @truestar.native
        def loss(p: net.spec, x: Tensor["B", 6], y: Tensor["B", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, x), y)


        step = truestar.train_step(loss, optim.SGD(lr=0.1, momentum=0.9))
        ts = step.init(net.init(seed=0))
        torch.manual_seed(0)
        x = torch.randn(16, 6)
        y = x[:, :2].argmax(-1)
        losses = []
        for _ in range(5):
            ts, r = step(ts, x, y)
            losses.append(r.loss)
        assert losses[-1] < losses[0]
    """

    lr: Any = 1e-2
    momentum: float = 0.0
    nesterov: bool = False
    weight_decay: float = 0.0

    def __post_init__(self):
        _schedule(self.lr)
        if self.nesterov and self.momentum <= 0.0:
            raise ValueError("[TS1806] Nesterov needs a momentum > 0")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError(f"[TS1806] momentum must be in [0, 1), got {self.momentum}")

    @property
    def slots(self):
        """The slot names: ``("buf",)`` with momentum, else none."""
        return ("buf",) if self.momentum != 0.0 else ()

    def scalars(self, t, lr):
        """The per update values of the SGD rule.

        Args:
            t: 1 based update number, a float64 0 dim tensor (not used by this rule).
            lr: learning rate of this update, a float64 0 dim tensor.
        Returns:
            ``{"lr": lr}``.
        """
        return {"lr": lr}

    def leaf(self, p, g, s, k):
        """Update one tensor by plain, heavy ball or Nesterov SGD, with L2 weight decay when set.

        Args:
            p: the parameter tensor.
            g: its gradient.
            s: slot dict ``{"buf": ...}`` with momentum, else ``{}``.
            k: scalars from ``scalars`` (``lr``).
        Returns:
            The pair ``(new p, new slots)``.
        """
        lr = ops.cast(k["lr"], p.dtype)
        if self.weight_decay != 0.0:
            g = g + p * self.weight_decay
        if self.momentum == 0.0:
            return p - g * lr, {}
        buf = s["buf"] * self.momentum + g
        if self.nesterov:
            d = g + buf * self.momentum
        else:
            d = buf
        return p - d * lr, {"buf": buf}


@dataclasses.dataclass(frozen=True)
class Adam(Optimizer):
    """m = m + (g - m)(1 - b1); v = b2 v + (1 - b2) g^2;
    p -= (lr / c1) * m / (sqrt(v) / sqrt(c2) + eps) with c_i = -expm1(t ln b_i) = 1 - b_i^t.
    ``weight_decay`` is L2 (added to g); AdamW decouples it.

    The update rule of torch.optim.Adam (amsgrad off). The bias corrections are computed as ``-expm1(t ln b)``,
    exact for small t. A frozen config with the slots ``m`` and ``v``: ``init(params)`` gives zeros
    for both and ``update(params, grads, state, step)`` returns ``(new params, new state)`` eagerly;
    inside ``truestar.train_step`` the same rule is compiled into the step program. Invalid settings
    raise ValueError when the config is built.

    Args:
        lr: default 1e-3; a number >= 0 or a schedule (a callable ``step -> lr``, for example
            ``optim.warmup_cosine(...)``).
        b1: default 0.9; the first moment decay, in [0, 1).
        b2: default 0.999; the second moment decay, in [0, 1).
        eps: default 1e-8; added to the denominator.
        weight_decay: default 0.0; L2 decay, ``weight_decay * p`` added to the gradient.
    Returns:
        A frozen :class:`Adam` optimizer to pass to ``truestar.train_step`` (or to call ``init`` and
        ``update`` on).
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn, optim

        net = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 2))


        @truestar.native
        def loss(p: net.spec, x: Tensor["B", 6], y: Tensor["B", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, x), y)


        step = truestar.train_step(loss, optim.Adam(lr=1e-2))
        ts = step.init(net.init(seed=0))
        torch.manual_seed(0)
        x = torch.randn(16, 6)
        y = x[:, :2].argmax(-1)
        losses = []
        for _ in range(5):
            ts, r = step(ts, x, y)
            losses.append(r.loss)
        assert losses[-1] < losses[0]
        assert set(ts.opt) == {"m", "v"}
    """

    lr: Any = 1e-3
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    slots = ("m", "v")
    decoupled = False

    def __post_init__(self):
        _schedule(self.lr)
        _check_beta("b1", self.b1)
        _check_beta("b2", self.b2)

    def scalars(self, t, lr):
        """The per update values of the Adam rule, with the bias corrections computed as ``-expm1(t ln b)``.

        Args:
            t: 1 based update number, a float64 0 dim tensor.
            lr: learning rate of this update, a float64 0 dim tensor.
        Returns:
            ``{"step": lr / c1, "c2s": sqrt(c2), "decay": 1 - lr * weight_decay}`` with c1 = 1 - b1^t and c2 = 1 - b2^t.
        """
        c1 = -ops.expm1(t * math.log(self.b1)) if self.b1 > 0.0 else ops.ones_like(t)
        c2 = -ops.expm1(t * math.log(self.b2)) if self.b2 > 0.0 else ops.ones_like(t)
        return {"step": lr / c1, "c2s": ops.sqrt(c2), "decay": 1.0 - lr * self.weight_decay}

    def leaf(self, p, g, s, k):
        """Update one tensor with the Adam rule (L2 or decoupled weight decay).

        Args:
            p: the parameter tensor.
            g: its gradient.
            s: slot dict ``{"m": ..., "v": ...}``, the first and second moments.
            k: scalars from ``scalars`` (``step``, ``c2s`` and ``decay``).
        Returns:
            The pair ``(new p, {"m": new m, "v": new v})``.
        """
        dt = p.dtype
        if self.weight_decay != 0.0:
            if self.decoupled:
                p = p * ops.cast(k["decay"], dt)
            else:
                g = g + p * self.weight_decay
        m = s["m"] + (g - s["m"]) * (1.0 - self.b1)
        v = s["v"] * self.b2 + g * g * (1.0 - self.b2)
        denom = ops.sqrt(v) / ops.cast(k["c2s"], dt) + self.eps
        return p - (m / denom) * ops.cast(k["step"], dt), {"m": m, "v": v}


@dataclasses.dataclass(frozen=True)
class AdamW(Adam):
    """Adam with decoupled weight decay: p *= 1 - lr * wd before the Adam step.

    The update rule of torch.optim.AdamW (amsgrad off); the decay uses the scheduled learning rate of each
    update. Everything else, the slots ``m`` and ``v`` included, is :class:`Adam`. Invalid settings
    raise ValueError when the config is built.

    Args:
        lr: default 1e-3; a number >= 0 or a schedule (a callable ``step -> lr``, for example
            ``optim.warmup_cosine(...)``).
        b1: default 0.9; the first moment decay, in [0, 1).
        b2: default 0.999; the second moment decay, in [0, 1).
        eps: default 1e-8; added to the denominator.
        weight_decay: default 1e-2; the decoupled decay factor (0.0 makes it plain Adam).
    Returns:
        A frozen :class:`AdamW` optimizer to pass to ``truestar.train_step`` (or to call ``init`` and
        ``update`` on).
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn, optim

        net = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 2))


        @truestar.native
        def loss(p: net.spec, x: Tensor["B", 6], y: Tensor["B", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, x), y)


        step = truestar.train_step(loss, optim.AdamW(lr=1e-2, weight_decay=0.01), clip=1.0)
        ts = step.init(net.init(seed=0))
        torch.manual_seed(0)
        x = torch.randn(16, 6)
        y = x[:, :2].argmax(-1)
        losses = []
        for _ in range(5):
            ts, r = step(ts, x, y)
            losses.append(r.loss)
        assert losses[-1] < losses[0] and ts.step == 5
    """

    weight_decay: float = 1e-2
    decoupled = True


@dataclasses.dataclass(frozen=True)
class Lion(Optimizer):
    """Lion: the sign of a momentum blend, one slot, as in Chen et al. 2023 (Algorithm 2).

    The rule is c = b1 m + (1 - b1) g; p *= 1 - lr * wd; p -= lr * sign(c); m = b2 m + (1 - b2) g.
    One slot (half of Adam's memory). The paper's defaults: lr 3 to 10 times smaller than AdamW's,
    weight decay 3 to 10 times larger. sign(0) is 0. Invalid settings raise ValueError when the config is built.

    Args:
        lr: default 1e-4; a number >= 0 or a schedule (a callable ``step -> lr``).
        b1: default 0.9; the blend weight of the momentum in the update direction, in [0, 1).
        b2: default 0.99; the momentum decay, in [0, 1).
        weight_decay: default 0.0; the decoupled decay factor.
    Returns:
        A frozen :class:`Lion` optimizer with the slot ``m``, to pass to ``truestar.train_step`` (or to call
        ``init`` and ``update`` on).
    Example:
        import torch
        from truestar import optim

        opt = optim.Lion(lr=0.5)
        params = {"w": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)}
        grads = {"w": torch.tensor([0.0, -1.0, 2.0], dtype=torch.float64)}
        state = opt.init(params)
        assert set(state) == {"m"} and not state["m"]["w"].any()
        new, state = opt.update(params, grads, state, step=0)
        assert new["w"].tolist() == [1.0, 2.5, 2.5], new["w"]          # p - lr * sign(g), and sign(0) is 0
        assert torch.allclose(state["m"]["w"], grads["w"] * 0.01)       # m = b2 m + (1 - b2) g from zero
        try:
            optim.Lion(b1=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("b1 = 1.0 was accepted")
    """

    lr: Any = 1e-4
    b1: float = 0.9
    b2: float = 0.99
    weight_decay: float = 0.0
    slots = ("m",)

    def __post_init__(self):
        _schedule(self.lr)
        _check_beta("b1", self.b1)
        _check_beta("b2", self.b2)

    def scalars(self, t, lr):
        """The per update values of the Lion rule.

        Args:
            t: 1 based update number, a float64 0 dim tensor (not used by this rule).
            lr: learning rate of this update, a float64 0 dim tensor.
        Returns:
            ``{"lr": lr, "decay": 1 - lr * weight_decay}``.
        """
        return {"lr": lr, "decay": 1.0 - lr * self.weight_decay}

    def leaf(self, p, g, s, k):
        """Update one tensor by the sign of the interpolated momentum, with decoupled weight decay.

        Args:
            p: the parameter tensor.
            g: its gradient.
            s: slot dict ``{"m": ...}``, the momentum.
            k: scalars from ``scalars`` (``lr`` and ``decay``).
        Returns:
            The pair ``(new p, {"m": new m})``.
        """
        dt = p.dtype
        m = s["m"]
        c = m * self.b1 + g * (1.0 - self.b1)
        sign = ops.cast(c > 0.0, dt) - ops.cast(c < 0.0, dt)
        if self.weight_decay != 0.0:
            p = p * ops.cast(k["decay"], dt)
        return p - sign * ops.cast(k["lr"], dt), {"m": m * self.b2 + g * (1.0 - self.b2)}


@dataclasses.dataclass(frozen=True)
class RMSprop(Optimizer):
    """RMSprop with optional momentum and centering; equal to torch.optim.RMSprop.

    The rule is v = alpha v + (1 - alpha) g^2; with ``centered`` also a = a + (g - a)(1 - alpha) and the
    denominator sqrt(v - a^2) + eps, else sqrt(v) + eps; with ``momentum`` buf = momentum buf +
    g / denom and p -= lr buf, else p -= lr g / denom. ``weight_decay`` is L2. Invalid settings raise
    ValueError when the config is built.

    Args:
        lr: default 1e-2; a number >= 0 or a schedule (a callable ``step -> lr``).
        alpha: default 0.99; the decay of the squared gradient average ``v``, in [0, 1).
        eps: default 1e-8; added to the denominator.
        weight_decay: default 0.0; L2 decay, ``weight_decay * p`` added to the gradient.
        momentum: default 0.0; in [0, 1). Above 0 keeps the slot ``buf``.
        centered: default False; True keeps the gradient average ``a`` and divides by the centered deviation.
    Returns:
        A frozen :class:`RMSprop` optimizer. Its ``slots`` are ``("v",)`` plus ``"a"`` when centered and
        ``"buf"`` with momentum.
    Example:
        import torch
        from truestar import optim

        F64 = torch.float64
        opt = optim.RMSprop(lr=0.1, alpha=0.9, momentum=0.5)
        assert opt.slots == ("v", "buf")
        w0 = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
        steps = [torch.tensor([0.3, -0.1, 0.8], dtype=F64), torch.tensor([0.2, 0.4, -0.5], dtype=F64),
                 torch.tensor([-0.6, 0.1, 0.2], dtype=F64)]
        params, state = {"w": w0.clone()}, opt.init({"w": w0})
        ref = torch.nn.Parameter(w0.clone())
        ref_opt = torch.optim.RMSprop([ref], lr=0.1, alpha=0.9, momentum=0.5)
        for i, g in enumerate(steps):
            params, state = opt.update(params, {"w": g}, state, step=i)
            ref.grad = g.clone()
            ref_opt.step()
        assert torch.allclose(params["w"], ref.detach(), rtol=1e-12, atol=1e-14), (params["w"], ref)
        try:
            optim.RMSprop(momentum=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("momentum = 1.0 was accepted")
    """

    lr: Any = 1e-2
    alpha: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 0.0
    momentum: float = 0.0
    centered: bool = False

    def __post_init__(self):
        _schedule(self.lr)
        _check_beta("alpha", self.alpha)
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError(f"[TS1806] momentum must be in [0, 1), got {self.momentum}")

    @property
    def slots(self):
        """The slot names: ``v``, plus ``a`` when ``centered`` and ``buf`` when ``momentum`` is not 0."""
        return ("v",) + (("a",) if self.centered else ()) + (("buf",) if self.momentum != 0.0 else ())

    def scalars(self, t, lr):
        """The per update values of the RMSprop rule.

        Args:
            t: 1 based update number, a float64 0 dim tensor (not used by this rule).
            lr: learning rate of this update, a float64 0 dim tensor.
        Returns:
            ``{"lr": lr}``.
        """
        return {"lr": lr}

    def leaf(self, p, g, s, k):
        """Update one tensor with the RMSprop rule (optionally centered, optionally with momentum).

        Args:
            p: the parameter tensor.
            g: its gradient.
            s: slot dict, the names in ``slots``.
            k: scalars from ``scalars`` (``lr``).
        Returns:
            The pair ``(new p, new slots)`` with the same slot names as ``s``.
        """
        lr = ops.cast(k["lr"], p.dtype)
        if self.weight_decay != 0.0:
            g = g + p * self.weight_decay
        v = s["v"] * self.alpha + g * g * (1.0 - self.alpha)
        if self.centered:
            a = s["a"] + (g - s["a"]) * (1.0 - self.alpha)
            denom = ops.sqrt(v - a * a) + self.eps
        else:
            denom = ops.sqrt(v) + self.eps
        if self.momentum != 0.0:
            buf = s["buf"] * self.momentum + g / denom
            if self.centered:
                return p - buf * lr, {"v": v, "a": a, "buf": buf}
            return p - buf * lr, {"v": v, "buf": buf}
        if self.centered:
            return p - (g / denom) * lr, {"v": v, "a": a}
        return p - (g / denom) * lr, {"v": v}


@dataclasses.dataclass(frozen=True)
class Adagrad(Optimizer):
    """Adagrad: a per parameter step from the running sum of squared gradients; equal to torch.optim.Adagrad.

    The rule is sum += g^2; p -= lr_t g / (sqrt(sum) + eps) with lr_t = lr / (1 + (t - 1) lr_decay) (t the 1
    based update number). ``initial_accumulator_value`` starts ``sum``; ``weight_decay`` is L2.

    Args:
        lr: default 1e-2; a number >= 0 or a schedule (a callable ``step -> lr``).
        lr_decay: default 0.0; the learning rate shrinks as 1 / (1 + (t - 1) lr_decay). Must be >= 0.
        weight_decay: default 0.0; L2 decay, ``weight_decay * p`` added to the gradient.
        initial_accumulator_value: default 0.0; the starting value of ``sum``. Must be >= 0.
        eps: default 1e-10; added to the denominator.
    Returns:
        A frozen :class:`Adagrad` optimizer with the slot ``sum``.
    Example:
        import torch
        from truestar import optim

        F64 = torch.float64
        opt = optim.Adagrad(lr=0.1, lr_decay=0.1, initial_accumulator_value=0.5)
        w0 = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
        steps = [torch.tensor([0.3, -0.1, 0.8], dtype=F64), torch.tensor([0.2, 0.4, -0.5], dtype=F64),
                 torch.tensor([-0.6, 0.1, 0.2], dtype=F64)]
        params, state = {"w": w0.clone()}, opt.init({"w": w0})
        assert torch.equal(state["sum"]["w"], torch.full_like(w0, 0.5))
        ref = torch.nn.Parameter(w0.clone())
        ref_opt = torch.optim.Adagrad([ref], lr=0.1, lr_decay=0.1, initial_accumulator_value=0.5)
        for i, g in enumerate(steps):
            params, state = opt.update(params, {"w": g}, state, step=i)
            ref.grad = g.clone()
            ref_opt.step()
        assert torch.allclose(params["w"], ref.detach(), rtol=1e-12, atol=1e-14), (params["w"], ref)
        try:
            optim.Adagrad(lr_decay=-1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("a negative lr_decay was accepted")
    """

    lr: Any = 1e-2
    lr_decay: float = 0.0
    weight_decay: float = 0.0
    initial_accumulator_value: float = 0.0
    eps: float = 1e-10
    slots = ("sum",)

    def __post_init__(self):
        _schedule(self.lr)
        if self.lr_decay < 0.0 or self.initial_accumulator_value < 0.0:
            raise ValueError("[TS1806] lr_decay and initial_accumulator_value must be >= 0")

    def init(self, params) -> Dict[str, Any]:
        """Build the slots: ``sum`` filled with ``initial_accumulator_value``.

        Args:
            params: tree of parameter tensors.
        Returns:
            ``{"sum": tree shaped like params}``.
        """
        return {"sum": _map(params, lambda t: torch.full_like(t, float(self.initial_accumulator_value)))}

    def scalars(self, t, lr):
        """The per update values of the Adagrad rule.

        Args:
            t: 1 based update number, a float64 0 dim tensor.
            lr: learning rate of this update, a float64 0 dim tensor.
        Returns:
            ``{"lr": lr / (1 + (t - 1) * lr_decay)}``.
        """
        return {"lr": lr / (1.0 + (t - 1.0) * self.lr_decay)}

    def leaf(self, p, g, s, k):
        """Update one tensor: add g^2 to the running sum and step by g / (sqrt(sum) + eps).

        Args:
            p: the parameter tensor.
            g: its gradient.
            s: slot dict ``{"sum": ...}``.
            k: scalars from ``scalars`` (``lr``).
        Returns:
            The pair ``(new p, {"sum": new sum})``.
        """
        lr = ops.cast(k["lr"], p.dtype)
        if self.weight_decay != 0.0:
            g = g + p * self.weight_decay
        acc = s["sum"] + g * g
        return p - (g / (ops.sqrt(acc) + self.eps)) * lr, {"sum": acc}


# ----------------------------------------------------------------------------- Adafactor (2026-11-25)


def _finfo_eps(x) -> float:
    """Machine epsilon of a tensor's dtype, at compile time inside a native function."""
    dt = x.dtype if isinstance(x, torch.Tensor) else x.type.dtype
    return float(torch.finfo(dt).eps)


_finfo_eps.__truestar_structure__ = True


@dataclasses.dataclass(frozen=True)
class Adafactor(Optimizer):
    """Adafactor with a factored second moment (Shazeer and Stern 2018), as torch.optim.Adafactor computes it.

    For a parameter of rank 2 or more the second moment is factored over the last two dims: a row statistic
    [..., m, 1] and a column statistic [..., 1, n] (``slot_shape``), so the state is m + n numbers per
    matrix instead of m n; a vector keeps a full ``v``. Per update t (1 based):

        w = t ** beta2_decay;  rho = min(lr, 1 / sqrt t);  alpha = max(eps2, RMS(p)) rho
        p *= 1 - lr wd
        row += (mean(g^2, -1) - row) w;  col += (mean(g^2, -2) - col) w
        V = row col / max(mean(row, -2), eps1)        (vector: v += (g^2 - v) w; V = v)
        u = g / sqrt(max(V, eps1^2));  p -= alpha u / max(1, RMS(u) / d)

    ``eps1`` None means the machine epsilon of the parameter's dtype. Unused slots of a leaf (the
    factors of a vector, ``v`` of a matrix) are one element and carried unchanged.

    Args:
        lr: default 1e-2; a number >= 0 or a schedule (a callable ``step -> lr``).
        beta2_decay: default -0.8; the exponent of the second moment weight t ** beta2_decay. Must be <= 0.
        eps1: default None, the machine epsilon of the parameter dtype; the floor of the second moment. >= 0.
        eps2: default 1e-3; the floor of the parameter RMS in the step size. >= 0.
        d: default 1.0; the clipping threshold of the update RMS. Must be >= 1.
        weight_decay: default 0.0; the decoupled decay factor.
    Returns:
        A frozen :class:`Adafactor` optimizer with the slots ``row``, ``col`` and ``v``.
    Example:
        import torch
        from truestar import optim

        torch.manual_seed(0)
        opt = optim.Adafactor(lr=1e-2)
        params = {"w": torch.randn(6, 4), "b": torch.randn(6)}
        state = opt.init(params)
        assert state["row"]["w"].shape == (6, 1) and state["col"]["w"].shape == (1, 4)
        assert state["v"]["w"].numel() == 1 and state["v"]["b"].shape == (6,)
        kept = sum(t.numel() for slot in state.values() for t in slot.values())
        assert kept == 19, kept                       # Adam would keep 2 * (24 + 6) = 60 numbers
        grads = {"w": torch.randn(6, 4), "b": torch.randn(6)}
        new, state = opt.update(params, grads, state, step=0)
        assert new["w"].shape == (6, 4) and torch.isfinite(new["w"]).all()
        assert not torch.equal(new["w"], params["w"]) and not torch.equal(new["b"], params["b"])
        try:
            optim.Adafactor(beta2_decay=0.5)
        except ValueError:
            pass
        else:
            raise AssertionError("a positive beta2_decay was accepted")
    """

    lr: Any = 1e-2
    beta2_decay: float = -0.8
    eps1: Optional[float] = None
    eps2: float = 1e-3
    d: float = 1.0
    weight_decay: float = 0.0
    slots = ("row", "col", "v")

    def __post_init__(self):
        _schedule(self.lr)
        if not self.beta2_decay <= 0.0:
            raise ValueError(f"[TS1806] beta2_decay must be <= 0, got {self.beta2_decay}")
        if self.d < 1.0 or self.eps2 < 0.0 or (self.eps1 is not None and self.eps1 < 0.0):
            raise ValueError("[TS1806] d must be >= 1 (torch's bound) and eps1, eps2 >= 0")

    def slot_shape(self, slot, shape):
        """The shape of a slot for a parameter of ``shape``: factored for rank 2 or more, full for a vector.

        Args:
            slot: "row", "col" or "v".
            shape: shape of the parameter.
        Returns:
            For rank 2 or more: ``shape[:-1] + (1,)`` for "row", ``shape[:-2] + (1, shape[-1])`` for "col" and
            ``(1,)`` for "v". For a vector: ``shape`` for "v" and ``(1,)`` for the other two.
        """
        shape = tuple(shape)
        if len(shape) > 1:
            if slot == "row":
                return shape[:-1] + (1,)
            if slot == "col":
                return shape[:-2] + (1, shape[-1])
            return (1,)
        return shape if slot == "v" else (1,)

    def scalars(self, t, lr):
        """The per update values of the Adafactor rule.

        Args:
            t: 1 based update number, a float64 0 dim tensor.
            lr: learning rate of this update, a float64 0 dim tensor.
        Returns:
            ``{"w": t ** beta2_decay, "rho": min(lr, 1 / sqrt(t)), "decay": 1 - lr * weight_decay}``.
        """
        return {"w": ops.exp(ops.log(t) * self.beta2_decay), "rho": ops.minimum(lr, ops.rsqrt(t)),
                "decay": 1.0 - lr * self.weight_decay}

    def leaf(self, p, g, s, k):
        """Update one tensor with the factored second moment of Adafactor.

        Args:
            p: the parameter tensor.
            g: its gradient.
            s: slot dict ``{"row": ..., "col": ..., "v": ...}``; a matrix uses ``row`` and ``col``, a vector uses ``v``.
            k: scalars from ``scalars`` (``w``, ``rho`` and ``decay``).
        Returns:
            The pair ``(new p, new slots)``; the slots a leaf does not use are returned unchanged.
        """
        dt = p.dtype
        e1 = self.eps1 if self.eps1 is not None else _finfo_eps(p)
        w = ops.cast(k["w"], dt)
        alpha = ops.maximum(ops.sqrt(ops.mean(p * p)), self.eps2) * ops.cast(k["rho"], dt)
        if self.weight_decay != 0.0:
            p = p * ops.cast(k["decay"], dt)
        gg = g * g
        if p.dim() > 1:
            row = s["row"] + (ops.mean(gg, dim=-1, keepdim=True) - s["row"]) * w
            col = s["col"] + (ops.mean(gg, dim=-2, keepdim=True) - s["col"]) * w
            var = (row * col) / ops.maximum(ops.mean(row, dim=-2, keepdim=True), e1)
            new = {"row": row, "col": col, "v": s["v"]}
        else:
            var = s["v"] + (gg - s["v"]) * w
            new = {"row": s["row"], "col": s["col"], "v": var}
        u = g * ops.rsqrt(ops.maximum(var, e1 * e1))
        den = ops.maximum(ops.sqrt(ops.mean(u * u)) / self.d, 1.0)
        return p - u * (alpha / den), new


# ----------------------------------------------------------------------------- parameter groups (2026-11-25)


@dataclasses.dataclass(frozen=True)
class ParamGroups(Optimizer):
    """Per parameter settings, torch's param_groups as path patterns: ``groups`` is a tuple of
    ``(pattern, optimizer, lr_scale)``; the first ``fnmatch`` pattern matching a parameter's tree path
    (``"blocks.0.attn.q.w"``) picks its optimizer (``base`` with some fields replaced) and multiplies
    the scheduled learning rate by ``lr_scale``; other parameters use ``base``. Build it with
    ``optim.param_groups(base, {"*.b": {"weight_decay": 0.0}, "embed.*": {"lr_scale": 0.1}})``. Every
    group has the same slots as ``base`` (one step program, one state tree).

    Args:
        base: the plain optimizer used for parameters no group matches.
        groups: tuple of ``(pattern, optimizer, lr_scale)`` entries (default empty).
    Example:
        from truestar import optim

        opt = optim.param_groups(optim.AdamW(lr=1e-3, weight_decay=0.1), {"*.b": {"weight_decay": 0.0}, "embed.*": {"lr_scale": 0.1}})
        assert isinstance(opt, optim.ParamGroups)
        leaf, scale = opt.for_leaf("blocks.0.b")
        assert leaf.weight_decay == 0.0 and scale == 1.0
        leaf, scale = opt.for_leaf("embed.w")
        assert leaf.weight_decay == 0.1 and scale == 0.1
        print(len(opt.groups))
    """

    base: Any
    groups: Tuple[Tuple[str, Any, float], ...] = ()

    @property
    def lr(self):
        """The learning rate of the base optimizer, a number or a schedule."""
        return self.base.lr

    @property
    def slots(self):
        """The slot names, those of the base optimizer (every group has the same ones)."""
        return self.base.slots

    def slot_shape(self, slot, shape):
        """The shape of a slot for a parameter of ``shape``, as the base optimizer gives it.

        Args:
            slot: slot name.
            shape: shape of the parameter.
        Returns:
            The shape of that slot.
        """
        return self.base.slot_shape(slot, shape)

    def for_leaf(self, path: str):
        """Pick the optimizer and learning rate scale of the parameter at ``path``.

        Args:
            path: tree path of the parameter, as ``"blocks.0.attn.q.w"`` or ``"['0']['w']"``.
        Returns:
            The pair ``(optimizer, lr_scale)`` of the first group whose pattern matches, else ``(base, 1.0)``.
        """
        import fnmatch

        path = path.replace("['", ".").replace("']", "").replace("[", ".").replace("]", "").lstrip(".")   # ['0']['w'] -> 0.w
        for pat, opt, scale in self.groups:
            if fnmatch.fnmatchcase(path, pat):
                return opt, scale
        return self.base, 1.0

    def init(self, params) -> Dict[str, Any]:
        """Build the slots, each tensor's from the optimizer of its group.

        Args:
            params: tree of parameter tensors.
        Returns:
            ``{slot: tree shaped like params}`` for every slot of ``base``.
        """
        leaves, spec = _leaves(params)
        per = [self.for_leaf(path)[0].init({"x": t}) for t, path in zip(leaves, pytree.leaf_paths(spec))]
        return {s: pytree.unflatten(spec, [d[s]["x"] for d in per]) for s in self.slots}

    def config(self) -> Dict[str, Any]:
        """The settings of the base optimizer and of every group.

        Returns:
            ``{"optimizer": "ParamGroups", "base": base config, "groups": [{"pattern", "lr_scale", "optimizer"}, ...]}``.
        """
        return {"optimizer": "ParamGroups", "base": self.base.config(),
                "groups": [{"pattern": p, "lr_scale": sc, "optimizer": o.config()} for p, o, sc in self.groups]}


def param_groups(base: Optimizer, groups: Dict[str, Dict[str, Any]]) -> ParamGroups:
    """Per parameter settings: ``base`` with some fields replaced, or a scaled learning rate, by tree path.

    ``groups`` maps a shell pattern (``fnmatch``) to the fields to override. The patterns are tried in
    order against the path of each parameter (``"blocks.0.attn.q.w"``) and the first match wins; parameters
    that match none use ``base``. The learning rate schedule is shared, so a group scales it with ``lr_scale``
    instead of replacing ``lr``. Every group must keep the slots of ``base`` (one step program, one state tree).

    Args:
        base: one plain ``truestar.optim`` optimizer (not an EMA or another ParamGroups).
        groups: ``{pattern: {field: value, "lr_scale": x}}``; a field must be one of ``base``'s fields except
            ``lr``; ``lr_scale`` defaults to 1.0.
    Returns:
        A frozen ``ParamGroups`` optimizer: the same slots as ``base``, to pass to ``truestar.train_step`` or to
        call ``init`` and ``update`` on.
    Raises:
        ValueError: when ``base`` is not a plain optimizer, a group sets ``lr`` or an unknown field, or a group
            changes the optimizer's slots (for example momentum 0 against above 0).
    Example:
        import torch
        from truestar import optim

        F64 = torch.float64
        base = optim.SGD(lr=0.1, weight_decay=0.1)
        opt = optim.param_groups(base, {"*.b": {"weight_decay": 0.0}, "0.w": {"lr_scale": 0.5}})
        params = {k: {"w": torch.ones(2, dtype=F64), "b": torch.ones(2, dtype=F64)} for k in ("0", "1")}
        grads = {k: {"w": torch.zeros(2, dtype=F64), "b": torch.zeros(2, dtype=F64)} for k in ("0", "1")}
        new, _ = opt.update(params, grads, opt.init(params), step=0)
        # with zero gradients only the L2 decay moves a weight: p - lr * scale * wd * p
        assert torch.allclose(new["0"]["w"], torch.full((2,), 1 - 0.1 * 0.5 * 0.1, dtype=F64))   # half the rate
        assert torch.allclose(new["1"]["w"], torch.full((2,), 1 - 0.1 * 0.1, dtype=F64))         # the base
        assert torch.equal(new["0"]["b"], params["0"]["b"]) and torch.equal(new["1"]["b"], params["1"]["b"])
        try:
            optim.param_groups(base, {"*": {"lr": 1.0}})
        except ValueError:
            pass
        else:
            raise AssertionError("a group set lr")
    """
    if not isinstance(base, Optimizer) or isinstance(base, (ParamGroups, EMA)):
        raise ValueError("[TS1809] param_groups takes one plain truestar.optim optimizer as base")
    names = {f.name for f in dataclasses.fields(base)}
    out = []
    for pat, ov in groups.items():
        ov = dict(ov)
        scale = float(ov.pop("lr_scale", 1.0))
        bad = [k for k in ov if k not in names or k == "lr"]
        if bad:
            raise ValueError(f"[TS1809] group {pat!r} sets {bad}; it may set {sorted(names - {'lr'})} and lr_scale "
                             "(the learning rate schedule is shared, scale it per group)")
        opt = dataclasses.replace(base, **ov) if ov else base
        if tuple(opt.slots) != tuple(base.slots):
            raise ValueError(f"[TS1809] group {pat!r} changes the optimizer's slots {tuple(base.slots)} -> {tuple(opt.slots)} "
                             "(for example momentum 0 vs not); give every group the same slots")
        out.append((pat, opt, scale))
    return ParamGroups(base, tuple(out))


# ----------------------------------------------------------------------------- EMA of the weights


class _Bound:
    """A method of a static config object callable from a native method: eagerly it runs the Python
    method, inside a native function it inlines the translated method (as a layer call does)."""

    def __init__(self, obj, name: str):
        self.obj, self.name = obj, name

    def __truestar_inline__(self):
        from ..nn.core import native_method

        return native_method(type(self.obj), self.name), (self.obj,)

    def __call__(self, *args):
        return getattr(type(self.obj), self.name)(self.obj, *args)


@dataclasses.dataclass(frozen=True)
class EMA(Optimizer):
    """An optimizer plus an exponential moving average of the weights, kept as one more slot.

    ``inner`` is updated as usual and the average follows after each update: ``ema = ema + (p - ema)(1 - d)``
    with ``p`` the updated weights (torch's ``AveragedModel`` with ``get_ema_multi_avg_fn(d)``, timm's
    ModelEmaV2). ``ema`` starts as a copy of the initial weights. With ``warmup``, d at update t is
    ``min(decay, (1 + t) / (10 + t))``, so early averages are not dominated by the random start.

    Because it is an optimizer, ``train_step`` compiles the average into the step program and
    ``save``/``load`` carry it: ``ts.opt["ema"]`` is the averaged tree.

    Args:
        inner: one plain ``truestar.optim`` optimizer (not an EMA or ParamGroups, and with no slot named ``ema``).
        decay: default 0.999; the average's decay d, in [0, 1).
        warmup: default False; True ramps d up from a small value as above.
    Returns:
        A frozen :class:`EMA` optimizer whose slots are those of ``inner`` plus ``ema``.
    Raises:
        ValueError: when ``inner`` is not a plain optimizer, or ``decay`` is outside [0, 1).
    Example:
        import torch
        from truestar import optim

        F64 = torch.float64
        opt = optim.EMA(optim.SGD(lr=0.1), decay=0.9)
        assert opt.slots == ("ema",)
        params = {"w": torch.tensor([1.0, 2.0], dtype=F64)}
        state = opt.init(params)
        assert torch.equal(state["ema"]["w"], params["w"])             # the average starts at the weights
        grads = {"w": torch.tensor([1.0, 1.0], dtype=F64)}
        new, state = opt.update(params, grads, state, step=0)
        assert torch.allclose(new["w"], torch.tensor([0.9, 1.9], dtype=F64))
        # ema = e + (p - e) * (1 - d) = 1 + (0.9 - 1) * 0.1 and 2 + (1.9 - 2) * 0.1
        assert torch.allclose(state["ema"]["w"], torch.tensor([0.99, 1.99], dtype=F64))
        try:
            optim.EMA(optim.SGD(), decay=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("decay = 1.0 was accepted")
    """

    inner: Any
    decay: float = 0.999
    warmup: bool = False

    def __post_init__(self):
        if not isinstance(self.inner, Optimizer) or isinstance(self.inner, (EMA, ParamGroups)):
            raise ValueError("[TS1809] EMA wraps one truestar.optim optimizer")
        if not 0.0 <= self.decay < 1.0:
            raise ValueError(f"[TS1806] decay must be in [0, 1), got {self.decay}")
        if "ema" in self.inner.slots:
            raise ValueError("[TS1809] the inner optimizer already has a slot named 'ema'")

    @property
    def lr(self):
        """The learning rate of the inner optimizer, a number or a schedule."""
        return self.inner.lr

    @property
    def slots(self):
        """The inner optimizer's slot names followed by ``"ema"``."""
        return tuple(self.inner.slots) + ("ema",)

    @property
    def inner_scalars(self):
        """The scalars rule of the inner optimizer, callable eagerly and inlined inside a native function."""
        return _Bound(self.inner, "scalars")

    @property
    def inner_leaf(self):
        """The leaf rule of the inner optimizer, callable eagerly and inlined inside a native function."""
        return _Bound(self.inner, "leaf")

    def init(self, params) -> Dict[str, Any]:
        """Build the slots of the inner optimizer plus ``ema``, a copy of the parameters.

        Args:
            params: tree of parameter tensors.
        Returns:
            The inner optimizer's slot trees and ``"ema"``, a detached copy of params.
        """
        return dict(self.inner.init(params), ema=_map(params, lambda t: t.detach().clone()))

    def scalars(self, t, lr):
        """The inner optimizer's scalars plus ``ema_w``, the weight of the new value in the average.

        Args:
            t: 1 based update number, a float64 0 dim tensor.
            lr: learning rate of this update, a float64 0 dim tensor.
        Returns:
            The inner dict extended with ``"ema_w": 1 - d``, where d is ``decay`` or, with ``warmup``,
            ``min(decay, (1 + t) / (10 + t))``.
        """
        k = self.inner_scalars(t, lr)
        if self.warmup:
            d = ops.clamp((t + 1.0) / (t + 10.0), max=self.decay)
        else:
            d = ops.ones_like(t) * self.decay
        return dict(list(k.items()) + [("ema_w", 1.0 - d)])   # no ** or tensor kwargs in the native subset

    def leaf(self, p, g, s, k):
        """Update one tensor with the inner rule, then move its moving average toward the new value.

        Args:
            p: the parameter tensor.
            g: its gradient.
            s: slot dict of the inner optimizer plus ``"ema"``.
            k: scalars from ``scalars`` (the inner ones and ``ema_w``).
        Returns:
            The pair ``(new p, new slots)`` with ``ema + (new p - ema) * ema_w`` in the ``"ema"`` slot.
        """
        q, sl = self.inner_leaf(p, g, s, k)
        e = s["ema"]
        return q, dict(list(sl.items()) + [("ema", e + (q - e) * ops.cast(k["ema_w"], e.dtype))])

    def config(self) -> Dict[str, Any]:
        """The settings of this optimizer and of the one it wraps.

        Returns:
            ``{"optimizer": "EMA", "decay": ..., "warmup": ..., "inner": inner.config()}``.
        """
        return {"optimizer": "EMA", "decay": self.decay, "warmup": self.warmup, "inner": self.inner.config()}


__all__ = ["Optimizer", "Adafactor", "ParamGroups", "param_groups", "SGD", "Adam", "AdamW", "Lion", "RMSprop", "Adagrad", "EMA", "Constant", "WarmupCosine",
           "StepDecay", "MultiStep", "Exponential", "Polynomial", "CosineRestarts", "OneCycle", "Warmup",
           "step_decay", "multistep", "exponential", "polynomial", "cosine_restarts", "one_cycle", "warmup",
           "WarmupLinear", "constant", "warmup_cosine", "warmup_linear", "global_norm", "clip_by_global_norm",
           "clip_by_value"]

from .muon import Muon, MuonOrthogonalityError, OrthoReport, newton_schulz, orthogonality_report  # noqa: E402

__all__ += ["Muon", "MuonOrthogonalityError", "OrthoReport", "newton_schulz", "orthogonality_report"]


def __getattr__(name):
    from .._suggest import missing

    raise missing(__name__, name, __all__)
