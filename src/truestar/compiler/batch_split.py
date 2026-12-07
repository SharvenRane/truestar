"""Batch splitting (docs/MEMORY.md, Batch splitting): a compiled program whose rows are independent
along a batch symbol runs on blocks of rows, each written into the full output, so its peak memory is
the outputs plus one block's working set instead of the whole batch's.

    cp = compile_program(prog, "cuda", "float32", deterministic=True)
    run = split_batch(cp)                 # rows="auto": the batch in 8 blocks
    out = run([x])

Bits. ``deterministic=True`` makes every contraction independent of the batch size (no split K,
docs/KERNEL_IR.md, Determinism), so a block of rows has the bits it has inside the whole batch, and a
split call returns the bits of the unsplit call. Required: a program compiled without it is refused
(TS422). The first call at each (batch, block) shape also runs the program unsplit on the rows of two
blocks and compares them bit for bit with the split result; a difference (a program that mixes rows,
such as a mean over the batch) raises TS423 and no result is returned.

Structure (TS422 otherwise): every input whose shape names the symbol has it as exactly one axis of
its own, every output has it as exactly one axis, and no shape names it inside an expression
(``4*B``) at an input or an output.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..ir.core import IRError, symbol as _symbol

AUTO_BLOCKS = 8


class BatchSplitError(IRError):
    """TS422: the program cannot be split along the symbol (its structure, or not deterministic).

    Args:
        message: the refusal, starting with [TS422] and naming the input, output or option at fault.
    Example:
        import torch
        from truestar import compiler, ir

        b = ir.Builder("fixed")
        x = b.input("x", torch.float32, (2, 4))
        cp = compiler.compile_program(b.build([b.op("relu", x)]), "cpu", "float32", deterministic=True)
        try:
            compiler.split_batch(cp)
        except compiler.BatchSplitError as e:
            assert "TS422" in str(e)
        else:
            raise AssertionError("a program with no batch symbol must be refused")
        print("refused")
    """

    code = "TS422"


class BatchSplitMismatchError(IRError):
    """TS423: a split call's rows are not bitwise equal to the unsplit program's; no result returned.

    Args:
        message: the mismatch, starting with [TS423] and naming the output and the rows compared.
    """

    code = "TS423"


def _names(dim) -> List[str]:
    free = getattr(dim, "free_symbols", None)
    if free is not None:
        return sorted(str(s) for s in free)
    return [] if isinstance(dim, int) else [str(dim)]


def _axis(shape, sym, what: str) -> Optional[int]:
    """The one axis of ``shape`` that is exactly ``sym``; None when the shape does not name it."""
    exact = [i for i, d in enumerate(shape) if not isinstance(d, int) and d == sym]
    inside = [i for i, d in enumerate(shape) if not isinstance(d, int) and d != sym and str(sym) in _names(d)]
    if inside:
        raise BatchSplitError(f"[TS422] batch split refused: {what} has shape {tuple(shape)}, the symbol "
                              f"{sym} appears inside an expression; split needs it as an axis of its own")
    if len(exact) > 1:
        raise BatchSplitError(f"[TS422] batch split refused: {what} has shape {tuple(shape)}, the symbol "
                              f"{sym} names {len(exact)} axes")
    return exact[0] if exact else None


class SplitProgram:
    """A compiled program called on blocks of rows along one batch symbol (split_batch)."""

    def __init__(self, cp, symbol: Optional[str] = None, rows="auto"):
        prog = cp.program
        if not getattr(getattr(cp, "opts", None), "deterministic", False):
            raise BatchSplitError("[TS422] batch split refused: the program was not compiled with "
                                  "deterministic=True, so its contractions may depend on the batch size "
                                  "and a block of rows would not have the bits of the whole batch")
        names = sorted(prog.symbols)
        if symbol is None:
            if len(names) != 1:
                raise BatchSplitError(f"[TS422] batch split refused: the program declares symbols {names}; "
                                      "name the batch symbol (symbol=...)")
            symbol = names[0]
        if symbol not in prog.symbols:
            raise BatchSplitError(f"[TS422] batch split refused: the program declares no symbol {symbol!r} "
                                  f"(it declares {names})")
        sym = _symbol(symbol)
        self.in_axes = [_axis(v.type.shape, sym, f"input {v.name}") for v in prog.inputs]
        if all(a is None for a in self.in_axes):
            raise BatchSplitError(f"[TS422] batch split refused: no input has the axis {symbol}")
        self.out_axes = [_axis(v.type.shape, sym, f"output {i}") for i, v in enumerate(prog.outputs)]
        if any(a is None for a in self.out_axes):
            i = self.out_axes.index(None)
            raise BatchSplitError(f"[TS422] batch split refused: output {i} (shape "
                                  f"{tuple(prog.outputs[i].type.shape)}) has no axis {symbol}; its value "
                                  "depends on every row (a sum or a gradient over the batch)")
        if rows != "auto" and (not isinstance(rows, int) or rows < 1):
            raise BatchSplitError(f"[TS422] batch split refused: rows must be 'auto' or a positive int, "
                                  f"not {rows!r}")
        self.cp, self.symbol, self.rows = cp, symbol, rows
        self.checked: Dict[Tuple[int, int], bool] = {}

    def block_rows(self, batch: int) -> int:
        """Rows of one block for a batch of ``batch`` rows: the fixed row count, or auto blocks of the batch."""
        if self.rows == "auto":
            return max(1, -(-batch // AUTO_BLOCKS))
        return min(self.rows, batch)

    def _batch(self, inputs) -> int:
        sizes = {t.shape[a] for t, a in zip(inputs, self.in_axes) if a is not None}
        if len(sizes) != 1:
            raise BatchSplitError(f"[TS422] batch split refused: the inputs carry {self.symbol} sizes {sorted(sizes)}")
        return sizes.pop()

    def _rows_of(self, inputs, lo: int, hi: int) -> List[torch.Tensor]:
        return [t if a is None else t.narrow(a, lo, hi - lo) for t, a in zip(inputs, self.in_axes)]

    def __call__(self, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        inputs = list(inputs)
        batch = self._batch(inputs)
        r = self.block_rows(batch)
        if r >= batch:
            return self.cp(inputs)
        outs: Optional[List[torch.Tensor]] = None
        for lo in range(0, batch, r):
            hi = min(batch, lo + r)
            got = self.cp(self._rows_of(inputs, lo, hi))
            if outs is None:
                outs = []
                for y, a in zip(got, self.out_axes):
                    shape = list(y.shape)
                    shape[a] = batch
                    outs.append(torch.empty(shape, dtype=y.dtype, device=y.device))
            for o, y, a in zip(outs, got, self.out_axes):
                o.narrow(a, lo, hi - lo).copy_(y)
            del got
        key = (batch, r)
        if key not in self.checked:
            self._check(inputs, outs, batch, r)
            self.checked[key] = True
        return outs

    def _check(self, inputs, outs, batch: int, r: int) -> None:
        """The rows of two blocks, computed unsplit, against the split result, bit for bit."""
        n = min(batch, 2 * r)
        ref = self.cp(self._rows_of(inputs, 0, n))
        for i, (o, y, a) in enumerate(zip(outs, ref, self.out_axes)):
            mine = o.narrow(a, 0, n)
            same = torch.equal(mine, y) if not (mine.is_floating_point() and torch.isnan(y).any()) else \
                bool(((mine == y) | (torch.isnan(mine) & torch.isnan(y))).all())
            if not same:
                raise BatchSplitMismatchError(
                    f"[TS423] batch split: output {i} of the rows 0..{n - 1} computed in blocks of {r} is not "
                    f"bitwise equal to the same rows computed together; the program mixes rows along "
                    f"{self.symbol}, so it cannot be split (no result was returned)")


def split_batch(cp, symbol: Optional[str] = None, rows="auto") -> SplitProgram:
    """A callable that runs ``cp`` on blocks of ``rows`` rows along the batch ``symbol`` (the program's
    one symbol when None), with the bits of the unsplit call. ``rows="auto"``: the batch in 8 blocks.
    Raises TS422 (BatchSplitError) when the program cannot be split, TS423 (BatchSplitMismatchError)
    at a call whose blocks do not give the unsplit bits.

    Args:
        cp: a program from compile_program(..., deterministic=True).
        symbol: the batch symbol; None takes the program's one symbol.
        rows: rows per block, or "auto" for the batch in 8 blocks.

    Usage on CUDA (``prog`` an imported program, ``x`` its batch input; the Example below runs on the CPU):
        run = split_batch(compile_program(prog, "cuda", "float32", deterministic=True))
        out = run([x])
    Example:
        import torch
        from truestar import compiler, ir

        b = ir.Builder("affine")
        x = b.input("x", torch.float32, ("B", 4))
        w = b.param("w", torch.randn(3, 4, generator=torch.Generator().manual_seed(0)))
        cp = compiler.compile_program(b.build([b.op("tanh", b.op("linear", x, w, None))]), "cpu", "float32",
                                      deterministic=True)
        run = compiler.split_batch(cp, rows=2)
        xs = torch.randn(8, 4, generator=torch.Generator().manual_seed(1))
        assert torch.equal(run([xs])[0], cp([xs])[0])       # four blocks of 2 rows, the bits of one call
        print("same bits")
    """
    return SplitProgram(cp, symbol=symbol, rows=rows)
