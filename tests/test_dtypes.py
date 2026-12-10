"""The dtype rules of native functions and of quantization (docs/DTYPES.md).

Refusals with the codes TS2190 (a dtype native functions do not compute with), TS2191 (an unknown dtype
name) and TS2192 (a weight quantize_weight cannot take); the dtypes a native function accepts; and a
check that every test id docs/DTYPES.md names exists.
"""

from __future__ import annotations

import os
import re

import pytest
import torch

import truestar
from truestar import Tensor, ops
from truestar.frontend.errors import FrontendError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _native(fn):
    return truestar.native(fn)


@pytest.mark.parametrize("dt", [torch.complex64, torch.complex128, "complex64", torch.uint16, torch.uint32,
                                torch.uint64, torch.quint8])
def test_annotation_refuses_a_dtype_native_functions_do_not_compute_with(dt):
    with pytest.raises(TypeError, match=r"\[TS2190\]"):
        Tensor["N", dt]


@pytest.mark.parametrize("name", ["f8", "c64", "u16", "bf8", "fp8"])
def test_annotation_refuses_an_unknown_dtype_name_instead_of_a_symbolic_dim(name):
    with pytest.raises(TypeError, match=r"\[TS2191\]"):
        Tensor["N", name]
    with pytest.raises(TypeError, match=r"\[TS2191\]"):
        Tensor[name, 4]


def test_long_dtype_names_and_float8_are_accepted():
    for name, dt in [("int16", torch.int16), ("int8", torch.int8), ("uint8", torch.uint8),
                     ("float8_e4m3fn", torch.float8_e4m3fn), ("float8_e5m2", torch.float8_e5m2)]:
        assert Tensor["N", name].dtype == dt and Tensor["N", dt].dtype == dt
    assert str(Tensor["N", "B"]) == "f32[N, B]"          # a symbol name stays a dim

    def f(x: Tensor[4, "int8"]):
        return x + x
    assert f.__name__ and _native(f)(torch.tensor([1, 2, 3, -4], dtype=torch.int8)).tolist() == [2, 4, 6, -8]


def test_cast_to_complex_is_refused_not_truncated():
    def f(x: Tensor[4, "f32"]):
        return ops.cast(x, torch.complex64)
    with pytest.raises(FrontendError, match=r"TS2190") as info:
        _native(f)
    assert info.value.code == "type_error"
    with pytest.raises(TypeError, match=r"\[TS2190\]"):
        ops.cast(torch.ones(2), torch.complex64)        # eager refuses the same


def test_cast_and_random_dtype_names_are_checked():
    def f(x: Tensor[4, "f32"]):
        return ops.cast(x, "f8")
    with pytest.raises(FrontendError, match=r"TS2191.*f64, f32"):
        _native(f)

    def g(x: Tensor[4, "f32"]):
        return ops.rand([2], torch.complex64, key=1)
    with pytest.raises(FrontendError, match=r"TS2190"):
        _native(g)


def test_cast_to_float8_rounds_to_its_grid():
    def f(x: Tensor[4, "f32"]):
        return ops.cast(x, torch.float8_e4m3fn)
    x = torch.tensor([1.0, 0.3, 500.0, -3.0])
    got = _native(f)(x)
    # in range values round as torch rounds them; 500 saturates to 448 whatever the installed torch does
    assert got.double().tolist() == [1.0, 0.3125, 448.0, -3.0]
    assert got[[0, 1, 3]].double().tolist() == x[[0, 1, 3]].to(torch.float8_e4m3fn).double().tolist()


def test_float8_e4m3fn_cast_saturates_finite_values_on_every_torch():
    """Fails before: the cast followed the installed torch, and torch 2.11 gives NaN for |x| >= 464 (older
    releases gave 448), so the same program had other bits under another torch. The rule is now Truestar's:
    a finite value saturates to +-448 on both executors, +-inf and NaN give NaN."""
    from truestar.compiler import CompiledExecutor

    def f(x: Tensor[9, "f32"]):
        return ops.cast(x, torch.float8_e4m3fn)
    x = torch.tensor([463.0, 464.0, 500.0, 1e30, -600.0, -3e38, float("inf"), float("-inf"), float("nan")])
    want = [448.0, 448.0, 448.0, 448.0, -448.0, -448.0]
    for fn in (_native(f), truestar.native(f, executor=CompiledExecutor("cpu", "float32"))):
        got = fn(x).double()
        assert got[:6].tolist() == want and bool(torch.isnan(got[6:]).all())


@pytest.mark.parametrize("w", [torch.randn(4, 8, dtype=torch.complex64), torch.ones(4, 8, dtype=torch.int8),
                               torch.ones(4, 8, dtype=torch.bool)])
def test_quantize_weight_refuses_a_weight_that_is_not_real_float(w):
    from truestar.quant.formats import FormatError, quantize_weight
    with pytest.raises(FormatError, match=r"\[TS2192\]"):
        quantize_weight(w, "int8")


def test_bool_arithmetic_stays_bool_on_the_compiled_cpu_executor():
    from truestar.compiler import CompiledExecutor

    def f(x: Tensor[4, "bool"], y: Tensor[4, "bool"]):
        return ops.relu(x), x + y, x * y, ops.maximum(x, y), ops.minimum(x, y), ops.clamp(x, 0, 1)
    x = torch.tensor([True, True, False, False])
    y = torch.tensor([True, False, True, False])
    want = [x, x | y, x & y, x | y, x & y, x]
    for fn in (_native(f), truestar.native(f, executor=CompiledExecutor("cpu", "float32"))):
        got = fn(x, y)
        assert [t.dtype for t in got] == [torch.bool] * 6
        assert [t.tolist() for t in got] == [t.tolist() for t in want]


def test_float8_inputs_widen_exactly_and_a_cast_rounds_to_the_grid():
    from truestar.compiler import CompiledExecutor
    x = torch.tensor([1.0, 0.3, 200.0, -3.0]).to(torch.float8_e4m3fn)

    def f(x: Tensor[4, torch.float8_e4m3fn]):
        return x * 3.0, ops.cast(x * 3.0, torch.float8_e4m3fn)
    want = (x.double() * 3).tolist(), [3.0, 0.9375, 448.0, -9.0]     # 576 saturates (Truestar's rule)
    assert want[0] == [3.0, 0.9375, 576.0, -9.0]
    for fn, dt in ((_native(f), torch.float64), (truestar.native(f, executor=CompiledExecutor("cpu", "float32")),
                                                  torch.float32)):
        a, b = fn(x)
        assert a.dtype == b.dtype == dt and (a.tolist(), b.double().tolist()) == want


def test_export_refuses_a_dtype_without_an_encoding():
    from truestar import ir
    from truestar.ir import serialize as S
    # float8 e4m3fn and e5m2 have encodings since 2026-12-09 (Kolibri 1.1 on transformers 5.26 exports
    # through an e4m3fn cast); the fnuz variants, complex and wide unsigned dtypes still have none
    for dt in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, torch.complex64, torch.uint16):
        b = ir.Builder("p")
        x = b.input("x", torch.float32, (2,))
        b.param("w", torch.zeros(2, dtype=dt))
        with pytest.raises(S.SerializeError, match="has no encoding"):
            S.dumps(b.build([b.op("relu", x)]))
    b = ir.Builder("q")
    for k, dt in enumerate((torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32,
                            torch.int16, torch.int8, torch.uint8, torch.bool, torch.float8_e4m3fn,
                            torch.float8_e5m2)):
        b.param(f"w{k}", torch.zeros(2, dtype=dt))
    prog = b.build([b.op("relu", b.input("x", torch.float32, (2,)))])
    back = S.loads(S.dumps(prog)).program
    assert [back.param_data[p.name].dtype for p in back.params] == [prog.param_data[p.name].dtype for p in prog.params]


@pytest.mark.parametrize("dt", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_float8_weights_inputs_and_casts_round_trip_an_artifact_bit_for_bit(dt):
    """A float8 weight keeps its bytes, a float8 input and a cast to float8 keep their dtype, and the
    loaded program computes what the written one computes (the cast rounding to the grid, saturating
    for e4m3fn). The first write of a float8 program raised SerializeError "has no encoding" before."""
    from truestar import ir
    from truestar.ir import serialize as S
    w = torch.tensor([1.0, 0.3, -200.0, 2.5e-3, 57344.0 if dt == torch.float8_e5m2 else 448.0]).to(dt)
    b = ir.Builder("f8")
    x = b.input("x", dt, (5,))
    p = b.param("w", w)
    y = b.op("mul", b.op("cast", x, dtype=torch.float32), b.op("cast", p, dtype=torch.float32))
    three = b.op("full", shape=[], value=3.0, dtype=torch.float32)
    prog = b.build([y, b.op("cast", b.op("mul", y, three), dtype=dt)])
    blob = S.dumps(prog)
    assert S.dumps(prog) == blob                       # the same program writes the same bytes
    back = S.loads(blob).program
    assert back.inputs[0].type.dtype == dt and back.outputs[1].type.dtype == dt
    assert back.param_data["w"].dtype == dt
    assert back.param_data["w"].view(torch.uint8).tolist() == w.view(torch.uint8).tolist()
    xs = torch.tensor([2.0, -0.5, 1.0, 3.0, 1.0]).to(dt)
    for got, want in zip(ir.run(back, xs), ir.run(prog, xs)):
        assert got.dtype == want.dtype and got.double().tolist() == want.double().tolist()


@pytest.mark.parametrize("where", ["weight", "cast", "probe", "none"])
def test_only_a_float8_artifact_is_format_version_3_and_a_0_4_reader_refuses_it(where, monkeypatch):
    """A program or probe holding float8 is format version 3, so a reader that knows only versions 1 and
    2 (0.4) refuses it by its version with the upgrade hint; without float8 the file keeps version 1 or
    2 and its bytes, and a version 3 file reads back and writes the same bytes."""
    from truestar import ir
    from truestar.ir import serialize as S
    b = ir.Builder("v3")
    x = b.input("x", torch.float32, (2,))
    w = torch.tensor([0.5, 2.0])
    p = b.param("w", w.to(torch.float8_e4m3fn) if where == "weight" else w)
    y = b.op("mul", x, b.op("cast", p, dtype=torch.float32))
    if where == "cast":
        y = b.op("cast", b.op("cast", y, dtype=torch.float8_e5m2), dtype=torch.float32)
    prog = b.build([y])
    xs = torch.tensor([1.0, 3.0])
    probes = [{"name": "p", "inputs": [xs.to(torch.float8_e4m3fn) if where == "probe" else xs],
               "outputs": [ir.run(prog, xs)[0]]}]
    for pr in ([], probes):
        blob = S.dumps(prog, {"m": 1}, pr)
        art = S.loads(blob)
        want = 3 if where != "none" and (where != "probe" or pr) else (2 if pr else 1)
        assert art.format_version == want and art.program_hash == S.program_hash(prog)
        assert S.dumps(art.program, art.metadata, art.probes) == blob
        if want == 3:
            monkeypatch.setattr(S, "FORMAT_VERSION", 2)
            with pytest.raises(S.ArtifactError, match=r"unsupported artifact format version 3.*upgrade truestar"):
                S.loads(blob)
            monkeypatch.undo()


class _Mixed(torch.nn.Module):
    def __init__(self, dt):
        super().__init__()
        self.lin = torch.nn.Linear(4, 3).to(dt)

    def forward(self, x, idx, mask):
        y = self.lin(x)[idx]
        return torch.where(mask[:, None], y, torch.zeros_like(y)), idx.sum()


@pytest.mark.parametrize("dt", [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_importer_keeps_float_int32_and_bool_dtypes(dt):
    from truestar import ir
    torch.manual_seed(0)
    m = _Mixed(dt)
    x = torch.randn(5, 4, dtype=dt)
    idx = torch.tensor([0, 2, 4], dtype=torch.int32)
    mask = torch.tensor([True, False, True])
    prog = ir.import_module(m, (x, idx, mask))
    assert [i.type.dtype for i in prog.inputs] == [dt, torch.int32, torch.bool]
    y, s = ir.run(prog, x, idx, mask)
    want = m.double()(x.double(), idx, mask)[0]
    assert y.dtype == torch.float64 and torch.allclose(y, want, rtol=0, atol=1e-12)
    assert s.dtype == torch.int64 and s.item() == 6


@pytest.mark.parametrize("dt", [torch.uint16, torch.uint32, torch.uint64])
def test_importer_refuses_wide_unsigned_inputs(dt):
    from truestar import ir
    from truestar.ir.core import UnsupportedOpError

    class Cast(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.float32) * 2
    with pytest.raises(UnsupportedOpError, match=r"\[TS2190\]"):
        ir.import_module(Cast(), (torch.ones(3, dtype=dt),))


@pytest.mark.parametrize("dt", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_importer_takes_float8_inputs(dt):
    from truestar import ir

    class Cast(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.float32) * 2
    x = torch.tensor([1.0, 0.3, -3.0]).to(dt)
    prog = ir.import_module(Cast(), (x,))
    assert prog.inputs[0].type.dtype == dt
    assert ir.run(prog, x)[0].tolist() == (x.double() * 2).tolist()


def test_dtypes_doc_names_existing_tests():
    doc = open(os.path.join(ROOT, "docs", "DTYPES.md"), encoding="utf-8").read()
    ids = sorted(set(re.findall(r"`(tests/[\w/]+\.py)::(\w+)`", doc)))
    assert len(ids) >= 40, len(ids)
    missing = []
    for path, name in ids:
        src = open(os.path.join(ROOT, path), encoding="utf-8").read()
        if not re.search(rf"^def {name}\(", src, re.M):
            missing.append(f"{path}::{name}")
        elif re.search(rf"xfail\(strict=True[^\n]*\n(?:\s+\"[^\n]*\n)?(?:@[^\n]*\n)*def {name}\(", src):
            missing.append(f"{path}::{name} (still a strict expected failure)")
    assert not missing, missing
    assert "Dated 2026-12-06" in doc


@pytest.mark.parametrize("dt", [torch.complex64, torch.int8, torch.bool])
def test_kv_quantize_refuses_a_cache_that_is_not_real_float(dt):
    from truestar import kvquant
    with pytest.raises(kvquant.KVQuantError, match=r"\[TS2192\]"):
        kvquant.quantize(torch.zeros(1, 1, 32, 8, dtype=dt))


def test_float8_next_to_another_float_is_a_shape_error_not_a_raw_torch_error():
    from truestar.frontend.errors import FrontendShapeError

    def f(x: Tensor[4, torch.float8_e4m3fn], y: Tensor[4, "f16"]):
        return x + y
    with pytest.raises(FrontendShapeError, match="no common dtype"):
        _native(f)
