"""Traced import without torch.export (ir/trace_import.py, import03 2026-11-30): a model torch.export
cannot trace is run once and its torch calls recorded; every tensor value read into Python is a
decision checked on the host after each run, never a value baked in silently."""
import copy

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.ir.core import UnsupportedOpError


class _Branchy(nn.Module):
    """A Python branch on a tensor value (the Longformer pattern: `if is_global_attn:`)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)

    def forward(self, x, mask):
        h = self.a(x)
        if mask.any().item():
            return self.b(h) * mask.unsqueeze(-1)
        return torch.tanh(h)


def _model():
    torch.manual_seed(0)
    return _Branchy().double().eval()


def _rel(got, want):
    return ((got - want).abs().max() / want.abs().max()).item()


X = torch.randn(2, 3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
ON = torch.tensor([[True, False, True], [False, False, True]])
OFF = torch.zeros(2, 3, dtype=torch.bool)


def test_torch_export_fails_and_import_module_imports_the_traced_branch_with_a_checked_decision():
    m = _model()
    with pytest.raises(Exception):          # the reason for this path: torch.export cannot trace it
        torch.export.export(m, (X, OFF))
    prog = ir.import_module(m, (X, OFF))
    assert type(prog).__name__ == "ProgramChain"
    assert [r for _, r in prog.decisions] == ["item"] and "mask.any().item()" in prog.decisions[0][0]
    x2 = torch.randn(2, 3, 4, dtype=torch.float64)
    assert _rel(ir.run(prog, x2, OFF)[0], m(x2, OFF)) < 1e-12
    # the other branch was never traced: refused with the line and both values, never the traced branch
    with pytest.raises(UnsupportedOpError, match=r"\[TS1771\].*mask.any\(\).item\(\).*read True.*read False") as e:
        ir.run(prog, x2, ON)
    assert e.value.code == "TS1771"


def test_examples_add_the_other_branch_and_each_input_runs_its_own():
    m = _model()
    prog = ir.import_traced(m, (X, OFF), examples=[(X, ON)])
    for mask in (ON, OFF, torch.tensor([[False, True, False], [False, False, False]])):
        x = torch.randn(2, 3, 4, dtype=torch.float64)
        assert _rel(ir.run(prog, x, mask)[0], m(x, mask)) < 1e-12
    assert len(prog.programs) == 2


def test_an_example_that_takes_the_same_branches_adds_no_program():
    prog = ir.import_traced(_model(), (X, OFF), examples=[(X * 2, OFF)])
    assert len(prog.programs) == 1


def test_a_model_without_reads_is_a_plain_program():
    lin = nn.Linear(4, 2).double()
    prog = ir.import_traced(lin, (X,))
    assert isinstance(prog, ir.Program)
    assert _rel(ir.run(prog, X)[0], lin(X)) < 1e-12


class _FloatRead(nn.Module):
    def forward(self, x):
        return x / x.abs().max().item()


def test_a_floating_point_read_is_refused_at_import():
    with pytest.raises(UnsupportedOpError, match=r"\[TS1772\].*x.abs\(\).max\(\).item\(\)") as e:
        ir.import_traced(_FloatRead(), (X,))
    assert e.value.code == "TS1772"


_GLOBAL = torch.ones(4, dtype=torch.float64)


class _Hidden(nn.Module):
    def forward(self, x):
        return x + _GLOBAL          # a tensor from a global: no input, weight, buffer or module attribute


def test_a_tensor_of_unknown_origin_is_refused():
    with pytest.raises(UnsupportedOpError, match=r"\[TS1773\]") as e:
        ir.import_traced(_Hidden(), (X,))
    assert e.value.code == "TS1773"


def test_dynamic_shapes_are_refused():
    with pytest.raises(UnsupportedOpError, match=r"\[TS1775\]"):
        ir.import_traced(_model(), (X, OFF), dynamic_shapes=({0: torch.export.Dim("B")}, None))
    with pytest.raises(UnsupportedOpError, match=r"\[TS1775\]"):
        ir.import_traced(_model(), (X, OFF), examples=[(X[:1], OFF[:1])])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_compiled_chain_checks_the_decision_and_refuses_a_graph_capture(device):
    from truestar.compiler import compile_program
    m = _model()
    prog = ir.import_traced(copy.deepcopy(m).float(), (X.float(), OFF), examples=[(X.float(), ON)])
    cp = compile_program(prog, device, "float32")      # each option verified in float64 on its first call
    for mask in (OFF, ON, OFF):
        out = cp([X.float().to(device), mask.to(device)])[0]
        assert _rel(out.double().cpu(), m(X, mask)) < 1e-5
    again = cp([X.float().to(device), ON.to(device)])[0]
    assert torch.equal(again, cp([X.float().to(device), ON.to(device)])[0])     # bitwise on reruns
    with pytest.raises(UnsupportedOpError, match=r"\[TS1774\]"):
        cp.graphed()


class _FloatBranch(nn.Module):
    def forward(self, x):
        if x.sum().item() > 0:       # torch.export cannot guard on it; the trace refuses the float read
            return x * 2.0
        return x


def test_a_failed_trace_is_named_in_the_export_refusal():
    m = _FloatBranch()
    with pytest.raises(UnsupportedOpError) as e:
        ir.import_module(m, (X,))
    assert "torch.export cannot trace" in str(e.value) and "TS1772" in str(e.value)


class _Chunks(nn.Module):
    """Overlapping windows as a strided view (Longformer's _chunk)."""

    def forward(self, x):
        b, n, d = x.shape
        h = x.view(b, n // 4, 4, d)
        size = list(h.size())
        size[1] = size[1] * 2 - 1
        stride = list(h.stride())
        stride[1] = stride[1] // 2
        return h.as_strided(size=size, stride=stride) * 2.0


def test_an_overlapping_strided_view_imports_as_a_gather():
    x = torch.randn(2, 8, 3, dtype=torch.float64)
    prog = ir.import_module(_Chunks(), (x,))
    assert any(n.op == "index_select" for n in prog.nodes)
    y = torch.randn(2, 8, 3, dtype=torch.float64)
    assert torch.equal(ir.run(prog, y)[0], _Chunks()(y))


class _Outside(nn.Module):
    def forward(self, x):
        return x[:, :2].as_strided((2, 3), (4, 1)) + 1.0    # reads past the slice it is given


def test_a_strided_view_that_reads_outside_its_input_is_refused():
    with pytest.raises(UnsupportedOpError, match="general strided views are not supported"):
        ir.import_module(_Outside(), (torch.randn(2, 4, dtype=torch.float64),))


def test_longformer_imports_without_torch_export_and_matches_float64():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "LongformerModel"):
        pytest.skip("needs transformers' Longformer")
    torch.manual_seed(0)
    cfg = transformers.LongformerConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                        intermediate_size=32, attention_window=4, max_position_embeddings=40,
                                        pad_token_id=0)
    model = transformers.LongformerModel(cfg).double().eval()

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, ids, glob):
            return self.m(input_ids=ids, global_attention_mask=glob).last_hidden_state

    w = Wrap().eval()
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(3, 60, (2, 8), generator=g)
    none = torch.zeros(2, 8, dtype=torch.long)
    prog = ir.import_module(w, (ids, none))
    assert type(prog).__name__ == "ProgramChain"
    ids2 = torch.randint(3, 60, (2, 8), generator=g)
    with torch.no_grad(), ir.reference.exact_float32_casts():   # its float32 softmax, exact as in the IR reference
        want = w(ids2, none)
    assert _rel(ir.run(prog, ids2, none)[0], want) < 1e-10
    glob = none.clone()
    glob[:, 0] = 1                       # global attention on the first token: the branch not traced
    with pytest.raises(UnsupportedOpError, match=r"\[TS1771\].*is_global_attn"):
        ir.run(prog, ids2, glob)


def test_qwen3_next_on_transformers_5_0_imports_traced_and_matches_float64():
    """transformers 5.0 to 5.23 branch on cache_position values in Qwen3 Next's
    _update_linear_attn_mask (torch.export failed there until ir.hf_masks made the mask traceable,
    2026-11-30). The traced import takes the model as it is; any branch it reads stays a checked decision."""
    transformers = pytest.importorskip("transformers")
    from truestar import testing_hf
    from truestar.moe import stable_topk
    v = tuple(int(p) for p in transformers.__version__.split(".")[:2])
    if not (5, 0) <= v < (5, 24) or "qwen3_next" not in testing_hf.available(testing_hf.IMPORTED_2026):
        pytest.skip("needs transformers 5.0 to 5.23 (run with scripts/pytest_with_transformers.py 5.0.0)")
    model, args = testing_hf.build("qwen3_next", batch=2)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() if a.is_floating_point() else a for a in args)
    prog = ir.import_traced(m64, a64)
    assert all("_update_linear_attn_mask" in w for w, _ in getattr(prog, "decisions", []))
    for seed in (1, 3):
        _, xs = testing_hf.build("qwen3_next", batch=2, seed=seed)
        with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():
            want = m64(*xs)
        assert _rel(ir.run(prog, *xs)[0], want[0]) < 1e-10


# ---------------------------------------------------------------------------- counts of values (import03 12-01)
class _PerQueryBlocks(nn.Module):
    """The Qwen4 exp QSA pattern: per query, the visible keys from a causal mask by nonzero, and a
    Python branch on how many complete blocks of 2 they make (torch.export cannot trace the branch)."""

    def forward(self, x):
        n = x.shape[1]
        visible = torch.ones(n, n, dtype=torch.bool).tril()
        out = torch.zeros(x.shape[0], n, dtype=x.dtype)
        for q in range(n):
            idx = torch.nonzero(visible[q]).flatten()
            blocks = idx.shape[0] // 2
            if blocks > 0:
                out[:, q] = x[:, idx[: 2 * blocks]].sum(-1)
        return out


class _SelectPositive(nn.Module):
    """A nonzero of input values: its count is fixed by the trace, so the require checks it."""

    def forward(self, x):
        idx = torch.nonzero(x[0] > 0).flatten()
        if idx.shape[0] > 1:
            return x[:, idx].sum(-1)
        return x.sum(-1)


def test_a_python_branch_on_a_nonzero_count_imports_with_the_count_checked():
    x = torch.randn(2, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    prog = ir.import_module(_PerQueryBlocks(), (x,))
    assert not hasattr(prog, "stages")               # one program: no host read, no chain
    assert prog.op_counts().get("require", 0) == 5  # every nonzero count is checked
    y = torch.randn(2, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    assert _rel(ir.run(prog, y)[0], _PerQueryBlocks()(y)) < 1e-15


def test_a_nonzero_count_another_input_changes_stops_the_program():
    from truestar.ir.require import RuntimeRequirementError
    x = torch.tensor([[1.0, -1.0, 2.0, 3.0], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float64)
    prog = ir.import_module(_SelectPositive(), (x,))
    same = torch.tensor([[4.0, -2.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    assert _rel(ir.run(prog, same)[0], _SelectPositive()(same)) < 1e-15
    with pytest.raises(RuntimeRequirementError, match="TS505"):
        ir.run(prog, torch.tensor([[4.0, 2.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float64))


class _PooledKeep(nn.Module):
    """The GLM 5 next pool pattern: a validity flag packed next to the values and split off again, the
    pools that are complete kept with x[:, keep] (no input value reaches the mask)."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))

    def forward(self, x):
        b, s, _ = x.shape
        flag = torch.ones(b, s, 1, dtype=x.dtype)
        _, valid = torch.cat([x @ self.w, flag], -1).split([4, 1], -1)
        pos = torch.arange(s)
        keep = (valid.squeeze(-1).bool() & (pos < s - 2)).any(0)
        return x[:, keep] * 2


class _InputMask(nn.Module):
    def forward(self, x):
        return x[:, x[0, :, 0] > 0]


class _WeightMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.Parameter(torch.tensor([1.0, -1.0, 2.0, 3.0, -4.0, 1.0], dtype=torch.float64))

    def forward(self, x):
        return x[:, self.g > 0]


def test_a_mask_built_from_sizes_folds_to_constant_positions_with_a_require():
    x = torch.randn(2, 6, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    m = _PooledKeep()
    prog = ir.import_module(m, (x,), dynamic_shapes=({0: torch.export.Dim("B", min=1, max=8)},))
    assert "B" in prog.symbols and prog.op_counts().get("index_select", 0) == 1
    assert prog.op_counts().get("require", 0) == 1
    for b in (1, 3, 5):
        y = torch.randn(b, 6, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(b))
        with torch.no_grad():
            want = m(y)
        assert ir.run(prog, y)[0].shape == want.shape == (b, 4, 4)
        assert _rel(ir.run(prog, y)[0], want) < 1e-15


def test_a_mask_an_input_value_reaches_is_still_refused():
    x = torch.randn(2, 6, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    with pytest.raises(UnsupportedOpError, match="boolean mask indexing"):
        ir.import_module(_InputMask(), (x,), dynamic_shapes=({0: torch.export.Dim("B", min=1, max=8)},))


def test_a_folded_weight_mask_stops_the_program_when_the_weights_change_it():
    from truestar.ir.require import RuntimeRequirementError
    x = torch.randn(2, 6, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    m = _WeightMask()
    prog = ir.import_module(m, (x,))
    with torch.no_grad():
        assert _rel(ir.run(prog, x)[0], m(x)) == 0.0
    name = next(v.name for v in prog.params if tuple(v.type.shape) == (6,) and v.type.dtype == torch.float64)
    prog.param_data[name] = -prog.param_data[name]      # other weights: another mask
    with pytest.raises(RuntimeRequirementError, match="TS505"):
        ir.run(prog, x)


class _WholeSliceWrite(nn.Module):
    """GLM 5 next's expand_kv with no rotary part: y[..., :n] of a width n is an alias in the export,
    written in place, then y and another slice of it are read."""

    def forward(self, x):
        y = x.new_empty(*x.shape)
        y[..., : x.shape[-1]].copy_(x * 2)
        y[..., x.shape[-1]:].copy_(x[..., :0])
        return y + 1


def test_a_write_through_a_whole_tensor_alias_imports():
    x = torch.randn(2, 3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    prog = ir.import_module(_WholeSliceWrite(), (x,))
    assert _rel(ir.run(prog, x)[0], _WholeSliceWrite()(x)) == 0.0


# ---------------------------------------------------------------------------- the trace leaves the caller's state
class _Stateful(nn.Module):
    """BatchNorm (running statistics in training mode), an in place write to its input, a branch on a
    value (so torch.export fails and the traced import runs the model for real)."""

    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(4)
        self.register_buffer("calls", torch.zeros((), dtype=torch.int64))

    def forward(self, x):
        self.calls += 1
        x.mul_(2.0)
        h = self.bn(x)
        if (h.sum() > -1e9).item():
            return h + 1
        return h


def test_the_trace_leaves_inputs_buffers_and_mode_of_the_caller_unchanged():
    torch.manual_seed(0)
    m = _Stateful().double().eval()
    x = torch.randn(3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(8))
    x0 = x.clone()
    state0 = {k: v.clone() for k, v in m.state_dict().items()}
    try:              # whether the recorded writes import is not the point here: the caller's state is
        ir.import_module(m, (x,))
    except UnsupportedOpError:
        pass
    assert torch.equal(x, x0)                                 # the in place write reached a copy only
    assert all(torch.equal(v, state0[k]) for k, v in m.state_dict().items())
    assert not m.training


class _BnBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(4)

    def forward(self, x):
        h = self.bn(x)
        if (h.sum() > -1e9).item():
            return h + 1
        return h


def test_a_model_in_training_mode_is_traced_in_eval_mode_with_a_warning_and_put_back():
    torch.manual_seed(0)
    m = _BnBranch().double().train()
    x = torch.randn(3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    state0 = {k: v.clone() for k, v in m.state_dict().items()}
    with pytest.warns(UserWarning, match="training mode"):
        prog = ir.import_module(m, (x.clone(),))
    assert m.training and m.bn.training
    assert all(torch.equal(v, state0[k]) for k, v in m.state_dict().items())   # running stats untouched
    m.eval()
    want = m(x.clone())
    got = ir.run(prog, x.clone())
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert _rel(got, want) < 1e-14


class _UniqueStarts(nn.Module):
    """The Kolibri 1.1 indexer pattern: a Python loop over the distinct values of an integer tensor
    (``unique().tolist()``), each value selecting a slice; plus an int32 running count."""

    def forward(self, x, starts):
        out = torch.zeros_like(x)
        for s in starts.unique().tolist():
            out = out + x[:, s:].sum(-1, keepdim=True)
        rank = (starts > 0).cumsum(-1, dtype=torch.int32)
        return out * rank.to(x.dtype)


def test_unique_imports_traced_with_its_count_checked_and_int32_cumsum_matches():
    """hf525: torch.unique (aten._unique2) had no rule, so the traced import of a loop over unique
    values failed; it is recorded in a fixed count form (stable sort, first of each run, count
    checked) and cumsum with dtype int32 imports (int64 sum cast back, the same bits)."""
    from truestar.ir.require import RuntimeRequirementError
    x = torch.randn(2, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    starts = torch.tensor([3, 0, 3, 1, 0, 3])
    m = _UniqueStarts()
    prog = ir.import_module(m, (x, starts))
    y = torch.randn(2, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    assert _rel(ir.run(prog, y, starts)[0], m(y, starts)) < 1e-15
    with pytest.raises((RuntimeRequirementError, UnsupportedOpError)):   # another count of distinct values
        ir.run(prog, y, torch.tensor([3, 0, 3, 2, 0, 1]))


class _PyDtype(nn.Module):
    """A tensor built with a Python type as its dtype (transformers 5.25 Qwen4 exp:
    ``torch.tensor(0, dtype=int)``) next to a Python branch on a value."""

    def forward(self, x):
        zero = torch.tensor(0, dtype=int)
        if (x > 0).any().item():
            return x + zero
        return x - 1


def test_a_python_type_as_dtype_records_as_the_torch_dtype():
    """hf525: the recorded graph printed ``dtype = <class 'int'>`` and did not compile (SyntaxError,
    the Qwen4 exp row of the top 80 probe on transformers 5.25)."""
    x = torch.randn(2, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(7)).abs()
    prog = ir.import_module(_PyDtype(), (x,))
    assert torch.equal(ir.run(prog, x)[0], x)


class _ArangeCount(nn.Module):
    """A size given as a tensor (Longformer: torch.arange(num_global.max()))."""

    def forward(self, x, mask):
        n = mask.sum(-1).max()
        return x.index_select(-1, torch.arange(n)) * 2.0


def test_a_size_given_as_a_tensor_is_a_checked_decision():
    m = _ArangeCount()
    x = torch.randn(2, 5, dtype=torch.float64)
    two = torch.tensor([[True, True, False, False, False], [True, False, False, False, False]])
    three = torch.tensor([[True, True, True, False, False], [False] * 5])
    prog = ir.import_traced(m, (x, two))          # refused before: torch.export got an unbacked size
    assert type(prog).__name__ == "ProgramChain"
    assert _rel(ir.run(prog, x, two)[0], m(x, two)) < 1e-12
    with pytest.raises(UnsupportedOpError, match=r"\[TS1771\]") as e:
        ir.run(prog, x, three)
    assert e.value.code == "TS1771"
    both = ir.import_traced(m, (x, two), examples=[(x, three)])
    assert _rel(ir.run(both, x, three)[0], m(x, three)) < 1e-12
