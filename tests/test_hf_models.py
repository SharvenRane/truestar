"""Hugging Face models built from configs (random weights, nothing downloaded): truestar check, IR
import, compile and export. See docs/MODEL_COVERAGE.md and scripts/hf_coverage.py."""

import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import ir  # noqa: E402
from truestar.ir.core import UnsupportedOpError  # noqa: E402
from truestar.ir.split_import import ProgramChain  # noqa: E402
from truestar import testing_hf  # noqa: E402
from truestar.moe import stable_topk  # noqa: E402
from truestar.testing_hf import MODELS, build  # noqa: E402

# the 2025 to 2026 families this transformers knows (all 28 on 5.24), minus the measured gaps and those whose
# code in this transformers release does not import (testing_hf.VERSION_GAPS_2026)
VERSION_GAPS = testing_hf.version_gaps()
# families supported only from a later transformers release (testing_hf.FAMILY_FLOOR_2026)
BELOW_FLOOR = testing_hf.below_floor()
CURRENT = sorted(n for n in testing_hf.available(testing_hf.MODELS_2026)
                 if n not in testing_hf.KNOWN_GAPS_2026 and n not in VERSION_GAPS and n not in BELOW_FLOOR)
# Mamba 2 SSD and Gated DeltaNet families lowered to linear_attention (P60): on transformers 5.24
# all five; on 4.48 none (no module function to lower), and those are refused below instead
LOWERED = sorted(testing_hf.lowered_families())
# gpt-oss, Qwen3 Next, Llama 4, Kimi Linear and Nemotron H: refused by name until 2026-11-28 (coverage 3)
IMPORTED = sorted(n for n in testing_hf.available(testing_hf.IMPORTED_2026) if n not in BELOW_FLOOR)
NAMES = sorted(MODELS) + CURRENT + LOWERED + IMPORTED
REFUSED = sorted(testing_hf.available(testing_hf.REFUSED_2026))
NOT_LOWERED = sorted(set(testing_hf.available(testing_hf.LOWERED_2026)) - set(LOWERED))
CUDA = torch.cuda.is_available()
TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])


def _rel(got, want):
    scale = want.abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


FIXED = set(testing_hf.FIXED_BATCH_2026)


def _import(name, batch=2):
    model, args = build(name, batch=batch)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() if a.is_floating_point() else a for a in args)
    if name in FIXED:     # a per image Python loop: one program per batch size
        return m64, ir.import_module(m64, a64)
    B = torch.export.Dim("B", min=1, max=64)
    try:
        return m64, ir.import_module(m64, a64, dynamic_shapes=({0: B},))
    except UnsupportedOpError as e:
        _skip_if_vmap_gap(str(e))
        raise


def _skip_if_vmap_gap(msg):
    """torch 2.8 with transformers 4.53 to 4.57 (vmap causal masks): torch.export itself fails, and
    Truestar says so (docs/COMPATIBILITY.md); test_ir checks that message."""
    if "cannot export a torch.vmap in forward" in msg:
        pytest.skip(msg.split(". ")[0])


_PROGRAMS = {}


def _program(name):
    if name not in _PROGRAMS:
        _PROGRAMS[name] = _import(name)
    return _PROGRAMS[name]


@pytest.mark.parametrize("name", NAMES)
def test_import_matches_pytorch_float64_at_two_batch_sizes(name):
    m64, prog = _program(name)
    if name in testing_hf.CHAIN_IMPORT_2026:      # host decisions: a ProgramChain of fixed shape programs
        assert type(prog).__name__ == "ProgramChain" and name in FIXED
    else:
        assert ("B" in prog.symbols) != (name in FIXED)
    for batch, seed in ((2, 1), (5, 2)):
        if name in FIXED and batch != 2:
            m64, prog = _import(name, batch)
        _, xs = build(name, batch=batch, seed=seed)
        xs = tuple(x.double() if x.is_floating_point() else x for x in xs)
        with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():   # moe.TIE_RULE, as the IR's topk
            want = m64(*xs)
        got = ir.run(prog, *xs)
        got = got if isinstance(got, (list, tuple)) else [got]
        assert len(got) == len(want)
        for g, w in zip(got, want):
            assert g.shape == w.shape
            assert _rel(g, w) < 1e-10, (name, batch, _rel(g, w))


@pytest.mark.parametrize("name", NAMES)
def test_export_writes_a_verified_artifact_that_runs(name, tmp_path):
    from truestar import export

    model, args = build(name, batch=2)
    path = tmp_path / f"{name}.tstar"
    if name in testing_hf.TRACED_IMPORT_2026:     # export needs torch.export; it names the branch and refuses
        with pytest.raises(export.ExportError, match="Python branch on a tensor"):
            export.export(copy.deepcopy(model), args, output=str(path))
        return
    if name == "gemma2" and not any(n.endswith("embed_scale") for n, _ in model.named_buffers()):
        # transformers before 5.15 builds Gemma 2's embedding scale as torch.tensor(sqrt(width),
        # dtype=the model's dtype): the float32 export holds sqrt(32) rounded to float32 (1.7e-8
        # off), the float64 model the exact value, and the 1e-9 export bar refuses the artifact
        # (2.1e-9). 5.15 and later keep it in an embed_scale buffer, which the float64 copy
        # converts, and the export passes.
        with pytest.raises(export.VerificationError, match="max rel error"):
            export.export(copy.deepcopy(model), args, output=str(path))
        return
    try:
        export.export(copy.deepcopy(model), args, output=str(path), dynamic_batch=name not in FIXED)
    except export.ExportError as e:
        _skip_if_vmap_gap(str(e))
        raise
    runner = export.load(str(path))
    _, xs = build(name, batch=2 if name in FIXED else 3, seed=4)
    got = runner(*xs)
    got = got if isinstance(got, (list, tuple)) else [got]
    with torch.no_grad(), stable_topk():
        want = model(*xs)
    # the artifact runs the float64 reference; the model here is float32
    assert _rel(got[0], want[0]) < 1e-4


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n == "swin" else n
                                  for n in NAMES])   # swin is in the slow tier (.test_durations)
def test_compiled_on_cuda_matches_the_reference_on_first_call(name):
    from truestar.compiler import compile_program

    _, prog = _program(name)
    cp = compile_program(prog, "cuda", "float32")
    if name in testing_hf.LOWERED_CUDA_GAPS:      # refused loudly by the kernel's own check, never a quiet result
        from truestar.compiler.runtime import ProgramMismatchError
        _, xs = build(name, batch=3, seed=5)
        with pytest.raises(ProgramMismatchError, match="TS1060"):
            cp(list(xs))
        return
    for batch, seed in ((3, 5), (2, 6)):
        if name in FIXED and batch != 2:
            continue
        _, xs = build(name, batch=batch, seed=seed)
        outs = cp(list(xs))             # verified against ir.run on the first call (raises otherwise)
        want = ir.run(prog, *[x.double() if x.is_floating_point() else x for x in xs])
        want = want if isinstance(want, (list, tuple)) else [want]
        assert _rel(outs[0].cpu(), want[0]) < 1e-3
    reports = [p.report for p in cp.parts] if hasattr(cp, "parts") else [cp.report]   # a chain: each program
    assert all(r.kernels for r in reports)
    # since the op coverage work (2026-11-24) nothing runs on the float64 CPU reference, except the
    # measured CUDA gaps of testing_hf.FALLBACK_GAPS_2026 (checked exactly, so a fix shows up)
    ops = {op for r in reports for f in r.fallbacks for op in f["ops"]}
    assert ops == set(testing_hf.FALLBACK_GAPS_2026.get(name, ())), sorted(ops)


@pytest.mark.parametrize("name", sorted(FIXED & set(CURRENT)))
def test_per_image_vision_encoders_compile_on_the_cpu_with_no_fallback(name):
    """SigLIP2 and Pixtral vision (per image sizes from constants, ir/importer_vision.py): the CPU
    compile is verified against ir.run on the first call and nothing falls back to the reference."""
    pytest.importorskip("numba")
    from truestar.compiler import compile_program

    _, prog = _program(name)
    cp = compile_program(prog, "cpu", "float32")
    _, xs = build(name, batch=2, seed=7)
    outs = cp(list(xs))
    want = ir.run(prog, *[x.double() if x.is_floating_point() else x for x in xs])
    want = want if isinstance(want, (list, tuple)) else [want]
    assert _rel(outs[0].cpu(), want[0]) < 1e-4
    assert not cp.report.fallbacks, [f["ops"] for f in cp.report.fallbacks]


def _trainable_params(prog, sd):
    """{program param name: model parameter} for the trainable weights; a traced import (ir/trace_import.py)
    names a weight m.<state dict name>."""
    out = {}
    for v in prog.params:
        key = v.name if v.name in sd else v.name[2:] if v.name.startswith("m.") and v.name[2:] in sd else None
        if key is not None and isinstance(sd[key], torch.nn.Parameter) and sd[key].requires_grad:
            out[v.name] = sd[key]
    return out


@pytest.mark.parametrize("name", NAMES)
def test_one_training_step_gradient_matches_torch_autograd(name):
    """The gradient of a random projection of output 0 with respect to every trainable weight:
    truestar.ir.grad of the imported program against torch.autograd, both float64 (bar 1e-10
    relative to the largest gradient entry). Whisper's sinusoidal positions are frozen in torch
    (requires_grad False) and are left out."""
    from truestar.ir.autodiff import grad

    if name in testing_hf.CHAIN_IMPORT_2026:
        pytest.skip(testing_hf.CHAIN_IMPORT_2026[name])
    m64, prog = _program(name)
    _, xs = build(name, batch=2, seed=3)
    xs = tuple(x.double() if x.is_floating_point() else x for x in xs)
    # tied weights (GPT2's head, T5's and Mamba's embeddings) are one tensor stored under one name
    sd = m64.state_dict(keep_vars=True)
    params = _trainable_params(prog, sd)
    names = list(params)
    assert names, name
    trainable = {id(p) for p in m64.parameters() if p.requires_grad}
    assert {id(p) for p in params.values()} == trainable
    out0 = ir.run(prog, *xs)
    out0 = (out0 if isinstance(out0, (list, tuple)) else [out0])[0]
    cot = torch.randn(out0.shape, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    got = ir.run(grad(prog, wrt=names, of=[0], seed="input"), *xs, cot)[len(prog.outputs):]
    m64.zero_grad(set_to_none=True)
    with ir.reference.exact_float32_casts(), stable_topk():
        m64(*xs)[0].backward(cot)
    # Gemma 3n at these inputs: torch's own float64 gradient has NaN entries (2 to 1024 per weight
    # in the last layer's AltUp and Laurel and the per layer inputs); Truestar's must have NaN at
    # exactly the same entries and agree everywhere else
    scale = max(params[n].grad.nan_to_num(0.0).abs().max().item() for n in names if params[n].grad is not None)
    for n, g in zip(names, got):
        want = params[n].grad
        want = torch.zeros_like(g) if want is None else want
        assert torch.equal(torch.isnan(g), torch.isnan(want)), (name, n, "NaN entries differ")
        ok = ~torch.isnan(want)
        assert (g[ok] - want[ok]).abs().max().item() / scale < 1e-10 if ok.any() else True, (name, n)


@pytest.mark.parametrize("name", ["llama", "bert"])
def test_truestar_check_is_clean(name):
    from truestar.check import check

    model, args = build(name, batch=2)
    rep = check(model, args, backends=["cpu", "cuda"] if CUDA else ["cpu"], drill_ops=False)
    assert rep.status.upper() == "OK", rep.codes


def test_float32_islands_are_real_and_kept_exact_only_in_the_comparison():
    """Llama's rotary embedding computes in float32 inside a float64 model; the imported program's
    reference is exact, so the plain float64 copy differs by float32 rounding and the comparison mode
    removes exactly that."""
    m64, prog = _program("llama")
    _, xs = build("llama", batch=2, seed=1)
    with torch.no_grad():
        plain = m64(*xs)[0]
    mode = ir.reference.exact_float32_casts()
    with torch.no_grad(), mode:
        exact = m64(*xs)[0]
    got = ir.run(prog, *xs)[0]
    assert mode.count > 0
    assert 1e-9 < _rel(got, plain) < 1e-5
    assert _rel(got, exact) < 1e-12


def test_wrappers_are_inlined_and_an_enabled_autocast_is_refused():
    class M(torch.nn.Module):
        def forward(self, x):
            with torch.no_grad():
                y = x * 2.0
            with torch.autocast("cpu", enabled=False):
                z = y + 1.0
            return z.sin()

    x = torch.randn(3, 4, dtype=torch.float64)
    prog = ir.import_module(M(), (x,))
    assert torch.allclose(ir.run(prog, x)[0], M()(x), rtol=0, atol=1e-15)
    assert "wrap" not in " ".join(n.op for n in prog.nodes)

    class A(torch.nn.Module):
        def forward(self, x):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return x @ x.T

    with pytest.raises(UnsupportedOpError, match="autocast"):
        ir.import_module(A(), (torch.randn(3, 4),))


def test_in_place_bitwise_or_on_a_mask_imports_with_alias_semantics():
    class M(torch.nn.Module):
        def forward(self, x):
            m = x > 0
            m.bitwise_or_(x < -1)
            return torch.where(m, x, torch.zeros_like(x))

    x = torch.randn(4, 5, dtype=torch.float64)
    prog = ir.import_module(M(), (x,))
    assert torch.equal(ir.run(prog, x)[0], M()(x))

    class Bad(torch.nn.Module):
        def forward(self, x):
            m = x > 0
            old = m
            m.bitwise_or_(x < -1)
            return torch.where(old, x, -x) + m.to(x.dtype)

    # ``old`` is the same tensor, so it sees the change too; the import must agree
    prog = ir.import_module(Bad(), (x,))
    assert torch.equal(ir.run(prog, x)[0], Bad()(x))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_float64_min_mask_times_zero_stays_zero_in_float32():
    """A float64 import keeps torch.finfo(float64).min; the float32 executor saturates it to
    torch.finfo(float32).min, so mask * 0 is 0 (as in the float32 model), not -inf * 0 = NaN."""
    from truestar.compiler import compile_program

    lo = torch.finfo(torch.float64).min

    class M(torch.nn.Module):
        def forward(self, x):
            mask = torch.full((x.shape[-1], x.shape[-1]), lo, dtype=x.dtype)
            keep = torch.ones_like(mask).triu(1)
            mask = mask * keep
            return torch.softmax(x @ x.transpose(-1, -2) + mask, dim=-1)

    x = torch.randn(2, 5, 5, dtype=torch.float64)
    prog = ir.import_module(M(), (x,))
    out = compile_program(prog, "cuda", "float32")([x.float()])[0]
    assert torch.isfinite(out).all()
    assert _rel(out.cpu(), M()(x)) < 1e-5


def test_export_refuses_t5_when_float32_islands_are_compared_as_float64(monkeypatch):
    """Without the exact cast mode the float64 copy of T5 really computes its layer norm in float32,
    and the export bar (1e-9) must catch the 7e-8 difference: the verification is not toothless."""
    from truestar import export

    class Null:
        count = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(ir.reference, "exact_float32_casts", Null)
    model, args = build("t5_encoder", batch=2)
    with pytest.raises(export.VerificationError, match="max rel error"):
        export.export(model, args, output=None)


# ----------------------------------------------------------------------------- coverage refresh (2025 to 2026)


@pytest.mark.parametrize("name", REFUSED)
def test_moe_linear_attention_and_chunked_ssm_families_are_refused_by_name(name):
    """gpt-oss, Qwen3 MoE, Qwen3 Next, Llama 4, DeepSeek V3, Kimi Linear, OLMoE, Nemotron H: refused
    before torch.export with TS940 (mixture of experts first, also when they have Gated DeltaNet or
    SSD layers), the layer class and its path named; the export path refuses the same model too."""
    model, args = build(name, batch=2)
    with pytest.raises(UnsupportedOpError) as info:
        ir.import_module(model, args)
    code = info.value.code
    assert code in ("TS940", "TS941", "TS942"), str(info.value)
    msg = str(info.value)
    assert msg.startswith(f"[{code}]") and " at model" in msg and "Nothing was imported" in msg
    # Qwen3 Next's and Kimi Linear's MoE layers are lowered (truestar.moe); their linear attention is not
    want = {"qwen3_next": "TS941", "kimi_linear": "TS941"}.get(name, "TS940")
    assert code == want, msg
    try:
        ep = torch.export.export(model, args, strict=False)
    except Exception:   # noqa: BLE001  (a few of these do not export at all; import_module refused first)
        return
    with pytest.raises(UnsupportedOpError) as info2:
        ir.import_exported(ep, name=name)
    # exported outside truestar.moe.lowered, a covered MoE layer is refused first (TS940)
    assert info2.value.code == ("TS940" if name in ("qwen3_next", "kimi_linear") else code)


@pytest.mark.parametrize("name", sorted(n for n in set(testing_hf.KNOWN_GAPS_2026) | set(VERSION_GAPS)
                                         if n in testing_hf.available(testing_hf.MODELS_2026)))
def test_known_gaps_still_fail_as_documented(name):
    if TRANSFORMERS_MAJOR < 5 and name not in VERSION_GAPS:
        pytest.skip("the gaps were measured on transformers 5.24 (Pixtral's 4.x vision model imports)")
    model, args = build(name, batch=2)
    # A gap means the family does not import as one program. Since 0.7.0 a data dependent mask (the
    # smolvlm_vision gather on transformers 5.0 to 5.22) imports as a ProgramChain split at the mask
    # instead of raising, so either outcome documents the gap; a single program would mean it closed.
    try:
        got = ir.import_module(copy.deepcopy(model).double(), tuple(a.double() if a.is_floating_point() else a
                                                                    for a in args))
    except Exception:                  # noqa: BLE001  (UnsupportedOpError or torch.export's own error)
        return
    assert isinstance(got, ProgramChain), f"{name} imported as one program: the gap closed, update its entry"


def test_current_families_are_all_measured():
    """On a transformers that knows them all (5.24 in docs/MODEL_COVERAGE.md), every 2025 to 2026
    family is either tested above or listed as a gap with its reason."""
    known = testing_hf.available(testing_hf.MODELS_2026)
    gaps = (set(testing_hf.KNOWN_GAPS_2026) | set(VERSION_GAPS) | set(BELOW_FLOOR)) & set(known)
    assert set(known) == set(CURRENT) | gaps
    if len(known) == len(testing_hf.MODELS_2026):
        assert len(CURRENT) == 28 - len(set(VERSION_GAPS) & set(known))


# ----------------------------------------------------------------------------- lowered linear attention (P60)


@pytest.mark.parametrize("name", NOT_LOWERED)
def test_ssd_and_gated_deltanet_families_without_a_lowering_stay_refused_with_the_reason(name):
    """On a transformers without the module function the lowering replaces (4.48 computes the scan
    inline in the layer), Mamba 2, Bamba and the others stay refused, and the message says why."""
    model, args = build(name, batch=2)
    with pytest.raises(UnsupportedOpError) as info:
        ir.import_module(model, args)
    assert info.value.code == testing_hf.LOWERED_CODES[name], str(info.value)
    assert "Not lowered:" in str(info.value) and "Nothing was imported" in str(info.value)


@pytest.mark.parametrize("name", LOWERED)
def test_lowered_family_has_one_linear_attention_op_per_layer_and_compiles_on_cpu(name):
    """Each SSD or Gated DeltaNet layer is one linear_attention IR op; the CPU float32 program
    compiles with no float64 fallback and its first call is checked against the reference."""
    from truestar.compiler import compile_program
    from truestar.ir.hf_linattn import lowerable

    m64, prog = _program(name)
    assert prog.op_counts().get("linear_attention") == len(lowerable(m64)) > 0
    # and its short convolution is one causal_conv_state, no conv1d of the plain chain left
    assert prog.op_counts().get("causal_conv_state") == len(lowerable(m64)) and "conv2d" not in prog.op_counts()
    cp = compile_program(prog, "cpu", "float32")
    _, xs = build(name, batch=2 if name in FIXED else 3, seed=5)
    outs = cp(list(xs))
    want = ir.run(prog, *xs)
    assert _rel(outs[0].cpu(), want[0]) < 1e-4
    assert not cp.report.fallbacks, [f["ops"] for f in cp.report.fallbacks]


def test_lowering_is_undone_after_export_and_a_plain_export_is_still_refused():
    """The replacement lives in the transformers module only during import_module's export; a
    program exported without it holds the layer's own chunked code and is refused with the reason."""
    if "mamba2" not in LOWERED:
        pytest.skip("needs a transformers with the Mamba 2 module function (5.x)")
    import sys
    from truestar.ir import hf_linattn

    model, args = build("mamba2", batch=2)
    mod = sys.modules[type(model.model.backbone.layers[0].mixer).__module__]
    before = getattr(mod, hf_linattn.SSD_FN)
    ir.import_module(copy.deepcopy(model), args)
    assert getattr(mod, hf_linattn.SSD_FN) is before
    ep = torch.export.export(model, args)
    with pytest.raises(UnsupportedOpError) as info:
        ir.import_exported(ep, name="mamba2")
    assert info.value.code == "TS942" and "exported without Truestar's lowering" in str(info.value)
    with hf_linattn.lowered(model):
        ep = torch.export.export(model, args)
    assert getattr(mod, hf_linattn.SSD_FN) is before
    ir.import_exported(ep, name="mamba2")     # the lowered export imports


def test_a_call_with_a_recurrent_state_is_lowered_to_the_state_op():
    """Generation with a cache passes an initial state or asks for the final one. That was refused
    (TS1150) until the state op; now the call is torch.ops.truestar.linear_attention_state, with
    Mamba 2's state in its own layout [B, H, head_dim, state_size]. tests/test_hf_cache.py compares
    the results with transformers' functions and decodes whole models."""
    from truestar.ir import hf_linattn

    x = torch.randn(1, 3, 2, 4)
    out, state = hf_linattn.ssd_chunk_scan(x, torch.rand(1, 3, 2), -torch.ones(2), torch.randn(1, 3, 1, 2),
                                           torch.randn(1, 3, 1, 2), 4, initial_states=torch.zeros(1, 2, 4, 2),
                                           return_final_states=True)
    assert out.shape == x.shape and state.shape == (1, 2, 4, 2)
    out, state = hf_linattn.gdn_chunk(x, x, x, -torch.rand(1, 3, 2), torch.rand(1, 3, 2), output_final_state=True)
    assert out.shape == x.shape and state.shape == (1, 2, 4, 4)


def test_a_view_written_twice_imports_and_a_stale_view_is_still_refused():
    """Qwen3.5's rotary embedding writes two slices of ``f[0]`` through the same view, one after the
    other: the view holds the first write, so the second is exact (P60). A view taken before a write
    through another view of the same tensor is stale and stays refused."""
    class Twice(torch.nn.Module):
        def forward(self, x):
            f = x * 2.0
            t = f[0]
            t[..., 1:3:3] = f[1, ..., 1:3:3]
            t[..., 2:6:3] = f[2, ..., 2:6:3]
            return torch.cat((t, t), dim=-1)

    class Stale(torch.nn.Module):
        def forward(self, x):
            f = x * 2.0
            t = f[0]
            u = f[1]
            u[..., :2] = 1.0
            t[..., :2] = f[2, ..., :2]
            return t + f

    x = torch.randn(3, 2, 6, dtype=torch.float64)
    got = ir.run(ir.import_module(Twice(), (x,)), x)
    assert torch.equal(got[0] if isinstance(got, (list, tuple)) else got, Twice()(x))
    # compiled on the CPU this pattern is refused by the first call check today (P60 status entry)
    with pytest.raises(UnsupportedOpError, match="value semantics|take the view again"):
        ir.import_module(Stale(), (x,))


def test_broadcast_masks_equal_the_transformers_vmap_masks():
    """On transformers 4.53 to 4.57 (masks built with torch.vmap), the broadcast masks Truestar
    swaps in when torch 2.8 cannot export the vmap give the same sdpa and eager masks."""
    from truestar.ir import hf_masks
    mu = pytest.importorskip("transformers.masking_utils")
    if not hf_masks.applicable():
        pytest.skip(f"transformers {transformers.__version__} builds masks without torch.vmap")
    pad = torch.tensor([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]], dtype=torch.bool)   # 4.57's sdpa_mask takes a bool mask
    kw = dict(batch_size=2, cache_position=torch.arange(6), kv_length=6, attention_mask=pad,
              allow_is_causal_skip=False)
    for fn in (mu.causal_mask_function, mu.sliding_window_causal_mask_function(3)):
        want = mu.sdpa_mask(mask_function=fn, **kw)
        with hf_masks.broadcast_masks() as swapped:
            got = mu.sdpa_mask(mask_function=fn, **kw)
            eager = mu.eager_mask(mask_function=fn, dtype=torch.float32, **kw)
        assert swapped and got.shape == want.shape and torch.equal(got, want)
        assert torch.equal(eager, mu.eager_mask(mask_function=fn, dtype=torch.float32, **kw))
    assert mu._vmap_for_bhqkv is not hf_masks._broadcast_for_bhqkv      # restored after the block


# ----------------------------------------------------------------------------- families refused by name until 2026-11-28 (coverage 3)


@pytest.mark.parametrize("name", IMPORTED)
def test_formerly_refused_family_compiles_on_cpu_with_no_fallback(name):
    """gpt-oss, Qwen3 Next, Llama 4, Kimi Linear, Nemotron H: their linear attention and SSD layers
    are one linear_attention op each (none in gpt-oss and Llama 4), and the CPU float32 program
    compiles with no float64 fallback, its first call checked against the reference."""
    from truestar.compiler import compile_program
    from truestar.ir.hf_linattn import lowerable

    if name in testing_hf.CPU_COMPILE_GAPS_2026:     # measured, never run here (it takes the worker down)
        pytest.skip(testing_hf.CPU_COMPILE_GAPS_2026[name])
    m64, prog = _program(name)
    parts = prog.programs if type(prog).__name__ == "ProgramChain" else [prog]
    assert sum(p.op_counts().get("linear_attention", 0) for p in parts) == len(lowerable(m64))
    cp = compile_program(prog, "cpu", "float32")
    _, xs = build(name, batch=2 if name in FIXED else 3, seed=5)
    outs = cp(list(xs))
    want = ir.run(prog, *xs)
    assert _rel(outs[0].cpu(), want[0]) < 1e-4
    reports = [p.report for p in cp.parts] if hasattr(cp, "parts") else [cp.report]   # a chain: each program
    ops = {op for r in reports for f in r.fallbacks for op in f["ops"]}   # the measured gaps, checked exactly
    assert ops == set(testing_hf.FALLBACK_GAPS_2026.get(name, ())), sorted(ops)


def test_ergo_compiles_on_cpu_float32_with_short_lines_and_repeats_bits():
    """Ergo's learned residual gates (sigmoid and a log1p series of softplus, each read by several
    terms) printed one 14k character numba line, and numba went past 8 GB compiling it
    (CPU_COMPILE_GAPS_2026 until 2026-12-06). The shared subexpressions are locals now
    (cpu_backend._Gen.share): no line of a generated kernel reaches 2000 characters, the float32
    program matches float64 with no fallback, and two calls give the same bits."""
    from truestar.compiler import compile_program

    if "ergo" not in IMPORTED:
        pytest.skip("this transformers has no Ergo")
    _, prog = _program("ergo")
    cp = compile_program(prog, "cpu", "float32")
    sources = [s.ck.source for s in cp.plan.steps if getattr(s, "ck", None) is not None]
    assert sources and max(len(line) for s in sources for line in s.splitlines()) < 2000
    _, xs = build("ergo", batch=3, seed=5)
    first, again = cp(list(xs)), cp(list(xs))
    want = ir.run(prog, *xs)
    assert _rel(first[0].cpu(), want[0]) < 1e-4
    assert not cp.report.fallbacks
    for a, b in zip(first, again):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)) if a.dtype == torch.float32 else torch.equal(a, b)


def test_kimi_delta_attention_lowering_matches_transformers_float64():
    """hf_linattn.kda_chunk against transformers' own chunk_kimi_delta_attention (chunk 4, so 7 steps
    cross chunk borders), float64 in and out, with its l2 norm of q and k."""
    mod = pytest.importorskip("transformers.models.kimi_linear.modeling_kimi_linear")
    from truestar.ir import hf_linattn

    g = torch.Generator().manual_seed(7)
    B, T, H, dk, dv = 2, 7, 3, 4, 5
    q, k = (torch.randn(B, T, H, dk, generator=g, dtype=torch.float64) for _ in range(2))
    v = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    gate = -torch.rand(B, T, H, dk, generator=g, dtype=torch.float64) * 2   # per channel log decay
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64)
    with ir.reference.exact_float32_casts():
        want, _ = mod.chunk_kimi_delta_attention(q, k, v, gate, beta, chunk_size=4, use_qk_l2norm_in_kernel=True)
        got, state = hf_linattn.kda_chunk(q, k, v, gate, beta, chunk_size=4, use_qk_l2norm_in_kernel=True)
    assert state is None and got.shape == want.shape
    assert _rel(got, want) < 1e-12
    # row 05-21: the final state was refused (TS1150) until the cached lowering; now it is transformers' own
    with ir.reference.exact_float32_casts():
        want, want_state = mod.chunk_kimi_delta_attention(q, k, v, gate, beta, chunk_size=4, output_final_state=True)
        got, got_state = hf_linattn.kda_chunk(q, k, v, gate, beta, output_final_state=True)
    assert _rel(got, want) < 1e-12 and _rel(got_state, want_state) < 1e-12
    # a decay that is not one per key channel is still refused, never read as another layout
    with pytest.raises(UnsupportedOpError) as info:
        hf_linattn.kda_chunk(q, k, v, gate[..., 0], beta)
    assert info.value.code == "TS1150"


# ---------------------------------------------------------------------------- planted indexer ties
# The token sparse indexers adjudicated like the DSA ones (ir/refusals.py SPARSE_ADJUDICATED) keep the top k
# of ReLU scores, so exact zero ties at the k boundary are common. Planted here: the indexer's query
# projection is zeroed, every score is exactly 0, and every query that sees more entries than k has an
# all way tie at the boundary in every batch row. Truestar's topk takes moe.TIE_RULE; the float64 reference
# of the import check, the export verify and the gradient test must take it too (stable_topk).
INDEXER_QUERY = {"DeepseekV4Indexer": "q_b_proj", "Glm5NextTextIndexer": "wq_b",
                 "Qwen4ExpTextQSAIndexer": "index_qk_proj", "MistralLarge4TextIndexer": "wq_b",
                 "Qwen4TextQSAIndexer": "index_qk_proj", "Qwen4MoeTextQSAIndexer": "index_qk_proj"}
TIED = sorted(n for n in ("deepseek_v4", "glm5_next", "qwen4_exp", "mistral_large4", "qwen4", "qwen4_moe")
              if n in IMPORTED)


def _planted(name, batch, seed=0):
    model, xs = build(name, batch=batch, seed=seed)
    hit = 0
    for m in model.modules():
        attr = INDEXER_QUERY.get(type(m).__name__)
        if attr:
            with torch.no_grad():
                getattr(m, attr).weight.zero_()
            hit += 1
    assert hit, name
    return model, xs


class _BoundaryTies(torch.overrides.TorchFunctionMode):
    """Counts topk calls whose k th and (k + 1) th largest finite scores are bitwise equal in some row."""

    def __init__(self):
        super().__init__()
        self.tied = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.topk or func is torch.Tensor.topk:
            x, k = args[0], args[1] if len(args) > 1 else kwargs["k"]
            if x.shape[-1] > k:
                s = x.sort(dim=-1, descending=True).values
                edge = (s[..., k - 1] == s[..., k]) & torch.isfinite(s[..., k])
                self.tied += int(edge.sum())
        return func(*args, **kwargs)


def _tie_rule_reference(m64, xs):
    with torch.no_grad(), ir.reference.exact_float32_casts(), stable_topk():
        return m64(*xs)


def _boundary_ties(model, xs) -> int:
    """Rows whose top k boundary is an exact tie, counted on a plain run of ``model``."""
    ties = _BoundaryTies()
    with torch.no_grad(), stable_topk(), ties:
        model(*xs)
    return ties.tied


@pytest.mark.parametrize("name", TIED)
def test_planted_indexer_ties_import_follows_the_tie_rule_row_by_row(name):
    model, xs = _planted(name, batch=2)
    m64 = copy.deepcopy(model).double()
    if name in FIXED:      # a traced import: fixed shapes
        prog = ir.import_module(m64, xs)
    else:
        prog = ir.import_module(m64, xs, dynamic_shapes=({0: torch.export.Dim("B", min=1, max=64)},))
    assert ("B" in prog.symbols) != (name in FIXED) and any(n.op == "topk" for n in prog.nodes)
    for batch, seed in ((2, 1),) if name in FIXED else ((2, 1), (5, 2)):
        _, xs = build(name, batch=batch, seed=seed)
        assert _boundary_ties(model, xs) >= batch, (name, batch)      # every row ties at the boundary
        want = _tie_rule_reference(m64, xs)
        got = ir.run(prog, *xs)
        assert _rel(got[0], want[0]) < 1e-10, (name, batch, _rel(got[0], want[0]))
        for b in range(batch if name not in FIXED else 0):
            # a row alone selects what it selects inside the batch (a tie broken another way moves the
            # output by far more than the float64 reference's batch dependent rounding)
            alone = ir.run(prog, xs[0][b:b + 1])[0][0]
            assert _rel(alone, got[0][b]) < 1e-13, (name, b, _rel(alone, got[0][b]))


@pytest.mark.parametrize("name", TIED)
def test_planted_indexer_ties_export_verifies_and_runs(name, tmp_path):
    from truestar import export

    if name in testing_hf.TRACED_IMPORT_2026:
        pytest.skip(testing_hf.TRACED_IMPORT_2026[name])
    model, xs = _planted(name, batch=2)
    path = tmp_path / f"{name}.tstar"
    export.export(copy.deepcopy(model), xs, output=str(path), dynamic_batch=name not in FIXED)
    runner = export.load(str(path))
    batch = 2 if name in FIXED else 3
    _, xs = build(name, batch=batch, seed=4)
    got = runner(*xs)
    got = got if isinstance(got, (list, tuple)) else [got]
    assert _boundary_ties(model, xs) >= batch
    with torch.no_grad(), stable_topk():
        want = model(*xs)
    assert _rel(got[0], want[0]) < 1e-4


@pytest.mark.parametrize("name", TIED)
def test_planted_indexer_ties_gradient_matches_torch_autograd(name):
    from truestar.ir.autodiff import grad

    model, xs = _planted(name, batch=2)
    m64 = copy.deepcopy(model).double()
    prog = ir.import_module(m64, xs)
    _, xs = build(name, batch=2, seed=3)
    sd = m64.state_dict(keep_vars=True)
    params = _trainable_params(prog, sd)
    names = list(params)
    assert names, name
    out0 = ir.run(prog, *xs)[0]
    cot = torch.randn(out0.shape, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    got = ir.run(grad(prog, wrt=names, of=[0], seed="input"), *xs, cot)[len(prog.outputs):]
    m64.zero_grad(set_to_none=True)
    ties = _BoundaryTies()
    with ir.reference.exact_float32_casts(), stable_topk(), ties:
        m64(*xs)[0].backward(cot)
    assert ties.tied >= 2
    scale = max(params[n].grad.abs().max().item() for n in names if params[n].grad is not None)
    for n, g in zip(names, got):
        want = params[n].grad
        want = torch.zeros_like(g) if want is None else want
        assert (g - want).abs().max().item() / scale < 1e-10, (name, n)
