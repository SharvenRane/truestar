"""Batch splitting (docs/MEMORY.md, Batch splitting): a deterministic program runs on blocks of rows
with the bits of the unsplit call, a lower peak, and refusals for programs that cannot be split."""

import copy

import pytest
import torch
import torch.nn as nn
from torch.export import Dim

from truestar import ir
from truestar.codes import CODES
from truestar.compiler import BatchSplitError, BatchSplitMismatchError, compile_program, split_batch


class Mixes(nn.Module):           # keeps the batch axis but depends on every row
    def forward(self, x):
        return x - x.mean(0, keepdim=True)


class Sums(nn.Module):            # no batch axis at the output
    def forward(self, x):
        return x.sum(0)


def _prog(model, feat=16, bmax=64):
    torch.manual_seed(0)
    return ir.import_module(copy.deepcopy(model).eval(), (torch.randn(2, feat),),
                            dynamic_shapes=({0: Dim("B", max=bmax)},))


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8), nn.Softmax(-1))


def test_codes_are_registered():
    assert CODES["TS422"][1] == "batch_split_refused" and CODES["TS423"][1] == "batch_split_not_bitwise"


@pytest.mark.parametrize("rows", [2, 3, "auto"])
def test_a_split_call_has_the_bits_of_the_unsplit_call(rows):
    cp = compile_program(_prog(_mlp()), "cpu", "float32", deterministic=True)
    x = torch.randn(13, 16)
    whole = cp([x])[0].clone()
    run = split_batch(cp, rows=rows)
    got = run([x])[0]
    assert got.shape == whole.shape and torch.equal(got, whole)
    assert run.block_rows(13) == (2 if rows == "auto" else rows)


def test_a_program_without_deterministic_is_refused():
    cp = compile_program(_prog(_mlp()), "cpu", "float32")
    with pytest.raises(BatchSplitError, match="TS422.*deterministic=True"):
        split_batch(cp)


def test_an_output_without_the_batch_axis_is_refused():
    cp = compile_program(_prog(Sums()), "cpu", "float32", deterministic=True)
    with pytest.raises(BatchSplitError, match="TS422.*no axis B"):
        split_batch(cp)


def test_a_program_that_mixes_rows_is_refused_at_its_first_split_call():
    cp = compile_program(_prog(Mixes()), "cpu", "float32", deterministic=True)
    run = split_batch(cp, rows=4)
    with pytest.raises(BatchSplitMismatchError, match="TS423"):
        run([torch.randn(16, 16)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_transformer_layer_split_on_cuda_keeps_its_bits_and_needs_less_memory():
    torch.manual_seed(0)
    tel = nn.TransformerEncoderLayer(64, 4, 256, dropout=0.0, batch_first=True).eval()
    prog = ir.import_module(copy.deepcopy(tel), (torch.randn(2, 32, 64),), dynamic_shapes=({0: Dim("B", max=64)},))
    cp = compile_program(prog, "cuda", "float32", deterministic=True, graphs="off")
    x = torch.randn(32, 32, 64, device="cuda")
    whole = [t.clone() for t in cp([x])]
    run = split_batch(cp)
    run([x])

    def peak(f):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = f()
        torch.cuda.synchronize()
        p = torch.cuda.max_memory_allocated() - base
        del out
        return p
    assert torch.equal(run([x])[0], whole[0])
    assert peak(lambda: run([x])) < 0.6 * peak(lambda: cp([x]))
