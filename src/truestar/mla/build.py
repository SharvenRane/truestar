"""Import the MLA steps into the Truestar IR and compile them.

``import_step`` exports one step (``Step(model, mode)``) with symbolic batch ``B``, token count ``T``
and cache capacity ``S`` and imports it in float64: one program for the prompt and every decode
step. ``compile_steps`` builds the prefill program (expanded attention by default) and the decode
program (``"fused"`` by default since 2026-11-25: the absorbed attention as one fused latent kernel
per layer, mla/latent.py; ``"absorb"`` and ``"expand"`` on request; an absorbed mode only after
``prove_absorption`` held in float64), each compiled with ``truestar.compiler.compile_program``,
whose first call per shape signature is checked against the float64 reference interpreter.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional

import torch

from .model import MODES, MLAModel, Step
from .prove import AbsorptionReport, prove_absorption


def import_step(model: MLAModel, mode: str, batch: int = 2, prompt: int = 3, capacity: int = 16,
                max_capacity: int = 1 << 16, max_tokens: int = 4096):
    """Export ``Step(model, mode)`` in float64 and import it as one Truestar IR program.

    The program has a symbolic batch ``B`` (1 to 1024), token count ``T`` (1 to ``max_tokens``) and
    cache capacity ``S`` (2 to ``max_capacity``), so it serves the prompt and every decode step. The
    model is deep copied before ``.double()``; the original is not changed.

    Args:
        model: the MLA model to export.
        mode: ``"expand"``, ``"absorb"`` or ``"fused"`` (``MODES``).
        batch: batch size of the example inputs used for the export.
        prompt: token count of the example inputs.
        capacity: cache capacity of the example inputs.
        max_capacity: upper bound of the symbolic cache capacity ``S``.
        max_tokens: upper bound of the symbolic token count ``T``.

    Returns:
        The imported IR program, named ``mla_{mode}_step``. Its inputs are ids [B, T] int64, pos [T]
        int64, cc [L, B, S, r] and rc [L, B, S, dr] float64.
    """
    from torch.export import Dim

    from .. import ir

    c = model.c
    m64 = Step(copy.deepcopy(model).double(), mode)
    B, T, S = Dim("B", min=1, max=1024), Dim("T", min=1, max=max_tokens), Dim("S", min=2, max=max_capacity)
    cc = torch.zeros(c.layers, batch, capacity, c.kv_rank, dtype=torch.float64)
    rc = torch.zeros(c.layers, batch, capacity, c.rope, dtype=torch.float64)
    ids = torch.zeros(batch, prompt, dtype=torch.int64)
    return ir.import_module(m64, (ids, torch.arange(prompt), cc, rc),
                            dynamic_shapes=({0: B, 1: T}, {0: T}, {1: B, 2: S}, {1: B, 2: S}), name=f"mla_{mode}_step")


@dataclass
class MLASteps:
    """The compiled prefill and decode programs returned by ``compile_steps``.

    Args:
        prefill: the prompt program (a CompiledProgram).
        decode: the decode program (a CompiledProgram).
        prefill_mode: mode of ``prefill``.
        decode_mode: mode of ``decode``.
        proof: the last ``AbsorptionReport``, None when neither mode is absorbed.
    """

    prefill: Any           # CompiledProgram (or the IR program when device is None)
    decode: Any
    prefill_mode: str
    decode_mode: str
    proof: Optional[AbsorptionReport]

    def generate(self, prompt: torch.Tensor, steps: int, capacity: int, model_cfg, device="cuda", dtype=torch.float32):
        """Greedy decoding with the compiled programs: ``prefill`` runs the prompt, ``decode`` each later token.

        Args:
            prompt: int64 token ids [B, T].
            steps: number of tokens to generate.
            capacity: cache capacity (positions per sequence); must hold the prompt plus ``steps``.
            model_cfg: the ``MLAConfig`` of the model (layers, kv_rank, rope give the cache shapes).
            device: device of the caches and ids.
            dtype: dtype of the caches.

        Returns:
            (tokens [B, steps], last position logits [steps, B, V]), as ``truestar.mla.generate``.
        """
        from .model import generate

        def wrap(p):
            return lambda *a: p(list(a))

        return generate(wrap(self.prefill), model_cfg, prompt, steps, capacity, decode=wrap(self.decode),
                        device=device, dtype=dtype)


def compile_steps(model: MLAModel, device: str = "cuda", dtype: str = "float32", prefill: str = "expand",
                  decode: str = "fused", proof_prompt: Optional[torch.Tensor] = None, **compile_kw) -> MLASteps:
    """Prove (when either mode is ``absorb`` or ``fused``), import and compile the prefill and decode
    steps. ``decode="fused"`` runs each layer's attention as one fused latent kernel (mla/latent.py).

    Args:
        model: the MLA model.
        device: device passed to ``truestar.compiler.compile_program``.
        dtype: compute dtype name passed to ``compile_program``.
        prefill: mode of the prompt program (``MODES``).
        decode: mode of the decode program (``MODES``).
        proof_prompt: int64 ids [B, T] for ``prove_absorption``; None draws a seeded random [2, 5] prompt.
        **compile_kw: further keyword arguments for ``compile_program``.

    Returns:
        An ``MLASteps`` with both compiled programs and the absorption proof.

    Raises:
        ValueError: TS1200, a mode not in ``MODES``.
        MLAAbsorptionError: TS1201, the absorbed mode differs from the expanded one in float64.
    """
    from ..compiler import compile_program

    for mode in (prefill, decode):
        if mode not in MODES:
            raise ValueError(f"[TS1200] unknown MLA mode {mode!r}; the modes are {MODES}")
    proof = None
    absorbed = [m for m in (decode, prefill) if m in ("absorb", "fused")]
    if absorbed:
        if proof_prompt is None:
            proof_prompt = torch.randint(0, model.c.vocab, (2, 5), generator=torch.Generator().manual_seed(0))
        for m in dict.fromkeys(absorbed):                   # raises MLAAbsorptionError (TS1201)
            proof = prove_absorption(model, proof_prompt, mode=m)
    progs = {mode: import_step(model, mode) for mode in {prefill, decode}}
    cps = {mode: compile_program(p, device, dtype, **compile_kw) for mode, p in progs.items()}
    return MLASteps(cps[prefill], cps[decode], prefill, decode, proof)


__all__ = ["import_step", "compile_steps", "MLASteps"]
