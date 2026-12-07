"""Every refusal of the public API names a TS code (docs/AGENT_INTERFACE.md, "How refusals carry codes").

scripts/refusal_audit.py lists the raise sites without one; the count in the user facing modules is
held under a ceiling that only goes down. The behaviour tests trigger refusals and read their code.
"""

import importlib.util
import os
import struct

import pytest
import torch
import torch.nn as nn

import truestar
from truestar import Tensor, ops
from truestar.codes import CODES, fix_line, ts_code_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _audit():
    spec = importlib.util.spec_from_file_location("refusal_audit", os.path.join(ROOT, "scripts", "refusal_audit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 2026-12-06: 670 uncoded refusal sites in the covered modules at 5f0b235e, 56 after the codes of
# TS2163 to TS2179 and the reused ones were attached (56: the torch.export explanation in importer_text
# stays uncoded so the traced refusal's code reaches the caller). Later on 2026-12-06: quant (86),
# kernel (78), conform (63) and parallel (53) joined the covered set at 0, and the 55 left went to 16
# (TS2210 to TS2216 added; the audit reads a class in its own file and skips raises caught where they
# are raised). Then recdiff (20), train (39), engines (27)
# portcheck.py (2), mcp_server.py (19) and intref (20) joined at 0 (TS2230 and TS2231 added).
# pytree.py (16), rng.py (17), devsim (16), decisions (15) and webnn (16) joined at 0 (TS2232 to TS2234
# added; devsim reuses TS021, TS023, TS1095; decisions TS023 and TS005; webnn TS001, TS021 and TS1127). A ceiling that only goes down.
# The last 16 (importer pass throughs, the model's own assertions, reference index checks, len() of a
# 0 d runtime tensor) went to 0: TS2250 to TS2253 added; TS504, TS023, TS1593, TS1773, TS2162, TS2170,
# TS2171 and TS2172 reused.
# trainreplay (8), orderprobe (8), models (8), spikes (7), fix (7), bits (7), trainmode (6), kernelcheck (6),
# winml (5), tolerance (5), onpolicy (5), invariants (5), verify (4), moe (4), lumen (4) and lpgemm (4) joined
# at 0: TS2260 to TS2265 added; TS001, TS002, TS020, TS021, TS023, TS065, TS697 and TS1047 reused; the audit
# reads ``mod.CODE_X``, a CODE_X imported in the function and ``code = CODE_A if ... else CODE_B``.
CEILING_UNCODED_COVERED = 0


def test_uncoded_refusals_in_user_facing_modules_stay_under_the_ceiling():
    audit = _audit()
    sites = audit.audit()
    n = audit.covered_uncoded(sites)
    left = [f"{s['file']}:{s['line']}" for s in sites if s["covered"] and not s["coded"]]
    assert n <= CEILING_UNCODED_COVERED, (f"{n} refusal raise sites in {audit.COVERED} name no TS code "
                                          f"(ceiling {CEILING_UNCODED_COVERED}): {left}")
    assert len(sites) > 2000          # the scan really reads the package


def test_the_audit_tells_coded_from_uncoded_sites(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text(
        'CODE_X = "TS020"\n'
        'class Coded(Exception):\n    code = "TS021"\n'
        'class Plain(Exception):\n    pass\n'
        'def f(a):\n'
        '    if a == 1:\n        raise ValueError("no code here")\n'
        '    if a == 2:\n        raise ValueError("[TS023] bad")\n'
        '    if a == 3:\n        raise Coded("x")\n'
        '    if a == 4:\n        raise Plain("x")\n'
        '    if a == 5:\n        raise Plain("x", code=CODE_X)\n'
        '    if a == 6:\n        raise RuntimeError("internal error: never")\n'
        '    try:\n        pass\n    except ValueError as e:\n        raise e\n'
        'def g():\n    """Abstract."""\n    raise NotImplementedError\n')
    audit = _audit()
    got = {s["line"]: s["coded"] for s in audit.audit(pkg)}
    assert got == {8: False, 10: True, 12: True, 14: False, 16: True}


def test_fallback_not_allowed_carries_ts2163_and_names_the_ops():
    from truestar.compiler import CompiledExecutor, FallbackNotAllowed
    assert FallbackNotAllowed.code == "TS2163" and "TS2163" in CODES

    def strict(x: Tensor[3], w: Tensor[4, 3]):
        return ops.linear(x, w)

    with pytest.raises(FallbackNotAllowed) as e:      # refused when the function is compiled
        g = truestar.native(executor=CompiledExecutor("cpu", "float32", allow_fallback=False))(strict)
        g(torch.randn(3), torch.randn(4, 3))
    err = e.value
    assert err.code == "TS2163" and ts_code_of(err) == "TS2163"
    assert "linear" in err.ops and "linear" in str(err)
    assert "allow_fallback=False" in str(err)
    assert "fix (TS2163):" in str(err)       # the fix line of docs/ERRORS.md


def test_a_shape_error_carries_ts2172():
    from truestar.ir.core import Builder, ShapeError
    b = Builder("bad")
    x = b.input("x", torch.float32, (2, 3))
    y = b.input("y", torch.float32, (4, 5))
    with pytest.raises(ShapeError) as e:
        b.op("add", x, y)
    assert e.value.code == "TS2172" and "fix (TS2172):" in str(e.value)


def test_export_refusals_carry_ts2164_and_ts2165():
    from truestar.export import ExportError, export
    with pytest.raises(ExportError) as e:
        export(nn.Linear(3, 2), {"x": torch.randn(2, 3)})
    assert e.value.code == "TS2180"

    class Noisy(nn.Module):
        def forward(self, x):
            return x + torch.randn_like(x)

    with pytest.raises(ExportError) as e:
        export(Noisy(), (torch.randn(2, 3),))
    assert e.value.code == "TS2181" and "random" in str(e.value)


def test_an_in_place_change_of_an_input_is_ts2169_at_import():
    from truestar import ir
    from truestar.ir.core import UnsupportedOpError

    class Mut(nn.Module):
        def forward(self, x):
            x.mul_(2)
            return x + 1

    with pytest.raises(UnsupportedOpError) as e:
        ir.import_module(Mut(), (torch.randn(2, 3),))
    assert ts_code_of(e.value) == "TS2169", str(e.value)


def test_cli_model_file_and_dynamic_refusals_carry_ts020_and_ts021(tmp_path):
    from truestar import cli
    with pytest.raises(cli.ModelFileError) as e:
        cli._load(str(tmp_path / "missing.py"))
    assert e.value.code == "TS020"
    with pytest.raises(ValueError) as e:
        cli._parse_dynamic(["x"])
    assert ts_code_of(e.value) == "TS021"


def test_a_native_call_with_the_wrong_dtype_carries_ts023():
    from truestar.frontend.errors import InputError

    @truestar.native
    def f(x: Tensor[3, "f32"]):
        return x * 2

    with pytest.raises(InputError) as e:
        f(torch.zeros(3, dtype=torch.int64))
    err = e.value
    assert err.code == "input_mismatch"                  # the slug stays
    assert err.ts_code == "TS023" and err.to_dict()["ts_code"] == "TS023" and ts_code_of(err) == "TS023"


def test_dlpack_and_safetensors_refusals_carry_their_ts_codes(tmp_path):
    from truestar.interop import dlpack, safetensors
    with pytest.raises(dlpack.DLPackError) as e:
        dlpack.to_dlpack(torch.zeros(2, requires_grad=True))
    assert e.value.code == "dlpack_requires_grad" and ts_code_of(e.value) == "TS2176"
    assert e.value.to_dict()["ts_code"] == "TS2176"

    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(struct.pack("<Q", 1000) + b"{}")    # the header claims 1000 bytes, the file has 2
    with pytest.raises(safetensors.SafetensorsError) as e:
        safetensors.load_file(str(bad))
    assert e.value.code.startswith("safetensors_") and ts_code_of(e.value) == "TS2177"
    assert "fix (TS2177):" in str(e.value)


def test_program_mismatch_errors_carry_ts2178_and_subclasses_keep_theirs():
    from truestar.compiler.runtime import ProgramMismatchError, RecomputeMismatchError
    assert ProgramMismatchError("x").code == "TS2178"
    assert RecomputeMismatchError("x").code == "TS421"


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the refusal without a CUDA device")
def test_capture_without_cuda_is_ts2175():
    from truestar.runtime.graphs import CaptureError, capture
    with pytest.raises(CaptureError) as e:
        capture(lambda x: x * 2, torch.zeros(2))
    assert ts_code_of(e.value) == "TS2175"


def test_ts_code_of_reads_attribute_message_and_ts_code_in_that_order():
    class Slug(Exception):
        code = "some_slug"
        ts_code = "TS2177"

    assert ts_code_of(Slug("plain")) == "TS2177"
    assert ts_code_of(Slug("[TS2176] named")) == "TS2176"
    assert ts_code_of(ValueError("nothing")) is None
    e = ValueError("x")
    e.code = "TS2163"
    assert ts_code_of(e) == "TS2163"
    assert fix_line("plain", "TS2163").startswith("\n  fix (TS2163):")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_capture_options_it_cannot_take_are_ts2174():
    from truestar.runtime.graphs import capture
    with pytest.raises(ValueError) as e:
        capture(lambda x: x * 2, torch.zeros(2, device="cuda"), outputs="neither")
    assert ts_code_of(e.value) == "TS2174"


# the quant, kernel, conform and parallel modules joined the covered set on 2026-12-06: their refusals
# carry a code too (TS2210 to TS2214 added, the rest reused from each module's family)

def _pointwise():
    from truestar import kernel as K
    M, N = K.sym("M"), K.sym("N")
    a = K.buffer("a", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    return K.kernel("pw", [K.output("y", (i, j), a[i, j] * 2.0)])


def test_a_malformed_kernel_is_ts2210():
    from truestar import kernel as K
    x = K.buffer("x", (K.sym("M"),))
    with pytest.raises(K.IRError) as e:
        x[K.axis("j", 5)]                       # an axis of size 5 over a dim of size M
    assert ts_code_of(e.value) == "TS2210"


def test_a_compiled_kernel_called_with_other_inputs_is_ts2211():
    from truestar import kernel as K
    fn = K.compile(_pointwise(), "cpu")
    with pytest.raises(TypeError) as e:
        fn(torch.zeros(2, 3), torch.zeros(2, 3))     # the kernel takes one input
    assert ts_code_of(e.value) == "TS2211" and "takes 1 inputs" in str(e.value)


def test_an_unknown_kernel_backend_or_option_is_ts2212():
    from truestar import kernel as K
    with pytest.raises(ValueError) as e:
        K.compile(_pointwise(), "tpu")
    assert ts_code_of(e.value) == "TS2212"
    with pytest.raises(TypeError) as e:
        K.compile(_pointwise(), "cpu", _no_such_option=1)
    assert ts_code_of(e.value) == "TS2212"


def test_a_quantized_kernel_on_a_cpu_tensor_is_ts2213_and_a_bad_format_ts464():
    from truestar.quant import formats as F
    from truestar.quant import kernels as Q
    with pytest.raises(F.FormatError) as e:
        F.parse("int3:g7:bogus")
    assert ts_code_of(e.value) == "TS464"
    qw = F.quantize_weight(torch.randn(64, 128), "int4:g64")
    with pytest.raises(Q.QuantKernelError) as e:
        Q.quantized_matmul(torch.randn(4, 128, dtype=torch.float16), qw)
    assert ts_code_of(e.value) == "TS2213"            # no Triton, or a CPU tensor: no CPU fallback
    assert Q.QuantKernelError("[TS1890] needs a newer GPU").code == "TS1890"   # a code the message names wins


def test_a_layout_that_cannot_run_is_ts680():
    from truestar.parallel.layout import LayoutError, parse_layout
    with pytest.raises(LayoutError) as e:
        parse_layout("tq=2")
    assert ts_code_of(e.value) == "TS680"


def test_a_missing_golden_bundle_is_ts632_and_an_unknown_runtime_ts621(tmp_path):
    from truestar.conform.golden import Bundle, GoldenError
    from truestar.conform.runtimes import RuntimeFailed, RuntimeUnavailable
    with pytest.raises(GoldenError) as e:
        Bundle(str(tmp_path / "missing.tsgold"))
    assert ts_code_of(e.value) == "TS632"
    assert RuntimeUnavailable("x").code == "TS621" and RuntimeFailed("x").code == "TS636"


def test_the_audit_reads_a_class_name_in_its_own_file(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "a").mkdir(parents=True)
    (pkg / "b").mkdir()
    for d in ("a", "b"):
        (pkg / d / "__init__.py").write_text("")
    (pkg / "a" / "err.py").write_text('class SameName(ValueError):\n    code = "TS020"\n')
    (pkg / "b" / "err.py").write_text('class SameName(ValueError):\n    pass\n'
                                      'class Child(SameName):\n    pass\n')
    (pkg / "b" / "use.py").write_text('from .err import SameName, Child\n'
                                      'def f(a):\n'
                                      '    if a:\n        raise SameName("x")\n'
                                      '    raise Child("y")\n'
                                      'def g(s):\n'
                                      '    try:\n        raise ValueError(s)\n'
                                      '    except ValueError:\n        return None\n')
    audit = _audit()
    got = {(s["file"], s["line"]): s["coded"] for s in audit.audit(pkg)}
    assert got[("b/use.py", 4)] is False and got[("b/use.py", 5)] is False   # not a/err.py's coded class
    assert ("b/use.py", 8) not in got                                        # caught in its own function


def test_an_ir_program_that_is_not_well_formed_is_ts2215():
    from truestar.ir.core import Builder, IRError, Program
    x = Builder("p").input("x", torch.float32, (3,))
    z = Builder("other").input("z", torch.float32, (3,))
    with pytest.raises(IRError) as e:
        Program("p", [x], [], {}, [], [z], {}).verify()      # its output comes from another program
    assert ts_code_of(e.value) == "TS2215" and "never defined" in str(e.value)


def test_grad_without_a_rule_for_the_setting_is_ts2216():
    from truestar.ir import autodiff
    from truestar.ir.core import Builder, UnsupportedOpError
    b = Builder("n")
    x = b.input("x", torch.float32, (3,))
    prog = b.build([b.op("vector_norm", x, ord=0.0)])
    with pytest.raises(UnsupportedOpError) as e:
        autodiff.grad(prog, ["x"])
    assert ts_code_of(e.value) == "TS2216" and "vector_norm" in str(e.value)


def test_recdiff_refusals_carry_ts065_ts021_and_ts023(tmp_path):
    from truestar.recdiff import RecordError, ReplayError, load, record
    bad = tmp_path / "bad.tsrec"
    bad.write_bytes(b"not a recording")
    with pytest.raises(RecordError) as e:
        load(str(bad))
    assert ts_code_of(e.value) == "TS065"
    assert ReplayError.code == "TS021"
    with pytest.raises(ValueError) as e:
        record(nn.Linear(3, 2), torch.randn(2, 3), ops=["nope"])
    assert ts_code_of(e.value) == "TS023" and "nope" in str(e.value)


def test_train_refusals_carry_ts023_and_ts763():
    from truestar.ir.core import IRError
    from truestar.train import SGD, AutocastPolicy, NonFiniteError
    with pytest.raises(IRError) as e:
        SGD(lr=-1.0)
    assert ts_code_of(e.value) == "TS023" and "fix (TS023):" in str(e.value)
    with pytest.raises(IRError) as e:
        SGD(lr=0.1, nesterov=True)
    assert ts_code_of(e.value) == "TS023"
    with pytest.raises(IRError) as e:
        AutocastPolicy(torch.float32)
    assert ts_code_of(e.value) == "TS023"
    assert ts_code_of(NonFiniteError("loss is nan")) == "TS763"
    assert "TS2230" in CODES and "TS2231" in CODES


def test_gguf_and_port_file_refusals_carry_ts1319_and_ts020(tmp_path):
    from truestar.engines import gguf
    from truestar.portcheck import PortFileError, load_pair
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + bytes(20))
    with pytest.raises(gguf.GGUFError) as e:
        gguf.read(str(bad))
    assert ts_code_of(e.value) == "TS1319" and "bad magic" in str(e.value)
    with pytest.raises(PortFileError) as e:
        load_pair(str(tmp_path / "missing.py"), str(tmp_path / "missing2.py"))
    assert ts_code_of(e.value) == "TS020"


def test_mcp_tool_argument_refusals_carry_ts021():
    from truestar import mcp_server
    with pytest.raises(mcp_server.ToolArgumentError) as e:
        mcp_server._HANDLERS["check_model"]({})          # model_path is required
    assert ts_code_of(e.value) == "TS021" and "model_path" in str(e.value)
    with pytest.raises(mcp_server.UnknownTool) as e:
        mcp_server.call_tool("no_such_tool", {})
    assert ts_code_of(e.value) == "TS021"


def test_intref_refusals_carry_ts023_and_ts544(tmp_path):
    import numpy as np
    from truestar.intref import cli as intref_cli, qairt
    with pytest.raises(ValueError) as e:
        qairt.encoding(np.zeros(0), 8, "tf")                # no calibration data
    assert ts_code_of(e.value) == "TS023"
    case = tmp_path / "case.npz"
    np.savez(case, op=np.array("conv"))
    with pytest.raises(ValueError) as e:
        intref_cli._load_case(str(case))
    assert ts_code_of(e.value) == "TS544" and "device" in str(e.value)


def test_pytree_structure_refusals_carry_ts2232():
    from truestar import pytree
    with pytest.raises(pytree.StructureError) as e:
        pytree.flatten({"a": object()}, lambda v: isinstance(v, torch.Tensor))
    assert ts_code_of(e.value) == "TS2232" and e.value.path == "['a']"
    assert ts_code_of(pytree.StructureError("x", "differs", code="TS2167")) == "TS2167"


def test_rng_argument_refusals_carry_ts2233():
    from truestar import rng
    with pytest.raises(ValueError) as e:
        rng.check_params("gamma", torch.float32)
    assert ts_code_of(e.value) == "TS2233" and "gamma" in str(e.value)
    with pytest.raises(TypeError) as e:
        rng.as_u64("7")
    assert ts_code_of(e.value) == "TS2233"


def test_devsim_refusals_carry_ts021_ts023_and_ts1095():
    import numpy as np
    from truestar.devsim import tensorcore
    from truestar.devsim.sweep import parse_sweep
    with pytest.raises(ValueError) as e:
        parse_sweep("n:9..3")
    assert ts_code_of(e.value) == "TS021"
    with pytest.raises(ValueError) as e:
        tensorcore.round_to(np.array([1.0]), tensorcore.FORMATS["fp16"], "sideways")
    assert ts_code_of(e.value) == "TS023"
    with pytest.raises(tensorcore.UnmodelledFormat) as e:
        tensorcore._fmt_of("fp7")
    assert ts_code_of(e.value) == "TS1095"


def test_decisions_refusals_carry_ts023_and_ts005():
    from truestar.decisions.shadow import Float64Error
    import importlib
    drun = importlib.import_module("truestar.decisions.run")
    with pytest.raises(ValueError) as e:
        drun._batch_plan((torch.zeros(2, 3),), {}, [], [])
    assert ts_code_of(e.value) == "TS023" and "batch_args" in str(e.value)
    assert ts_code_of(Float64Error("decisions: not float64")) == "TS005"


def test_webnn_refusals_carry_ts021_ts001_and_ts1127():
    from truestar import webnn
    from truestar.backends import BackendUnavailable
    from truestar.webnn.translate import Unsupported
    with pytest.raises(ValueError) as e:
        webnn.parse_spec("webnn:tpu")
    assert ts_code_of(e.value) == "TS021" and "tpu" in str(e.value)
    assert ts_code_of(BackendUnavailable("webnn is not here", ["webnn"])) == "TS001"
    assert ts_code_of(Unsupported("no rule for Foo")) == "TS1127"


def test_projection_switch_values_and_a_peer_abort_carry_ts2235_and_ts2236(monkeypatch):
    from truestar.codes import ts_code_of
    from truestar.kernel import projcheck
    from truestar.parallel.dsim import SimAborted

    monkeypatch.setenv("TRUESTAR_VERIFY_PROJECT", "sometimes")
    with pytest.raises(ValueError) as e:
        projcheck.first_call_mode()
    assert ts_code_of(e.value) == "TS2235"
    monkeypatch.delenv("TRUESTAR_VERIFY_PROJECT")
    monkeypatch.setenv("TRUESTAR_VERIFY_SAMPLE", "2")
    with pytest.raises(ValueError) as e:
        projcheck.sample_rate()
    assert ts_code_of(e.value) == "TS2235"
    assert ts_code_of(SimAborted("rank 1: a peer failed")) == "TS2236"


def test_precplan_refusals_carry_ts021_and_keep_their_ts6xx_code():
    from truestar.precplan.planner import Budget
    from truestar.precplan.units import PlanError

    with pytest.raises(ValueError) as e:
        Budget.parse("150%")
    assert ts_code_of(e.value) == "TS021"
    assert ts_code_of(PlanError("unit discovery did not converge")) == "TS021"
    assert ts_code_of(PlanError("TS666: the plan's units differ from this model's: fc")) == "TS666"



def test_remote_refusals_carry_ts023_and_ts929():
    import numpy as np

    from truestar.remote import agreement, qai_hub_quant

    with pytest.raises(ValueError) as e:
        agreement.RunLogits("npu", np.zeros((4, 1)))
    assert ts_code_of(e.value) == "TS023"
    with pytest.raises(ValueError) as e:
        qai_hub_quant.match_outputs([np.zeros(3)], [(3,), (4,)])
    assert ts_code_of(e.value) == "TS929"


def test_webgpu_refusals_carry_ts021_ts002_and_ts562():
    from truestar import webgpu
    from truestar.webgpu.client import WorkerDied
    from truestar.webgpu.onnx_check import ExportFailed

    with pytest.raises(ValueError) as e:
        webgpu.parse_spec("webgpu:vulkan:first")
    assert ts_code_of(e.value) == "TS021"
    assert ts_code_of(WorkerDied("the worker exited with code -11")) == "TS002"
    assert ts_code_of(ExportFailed("aten::foo has no ONNX symbolic")) == "TS562"


def test_customop_refusals_carry_ts023_ts2241_and_ts2240():
    from truestar.customop.executor import ProgramMismatchError
    from truestar.customop.op import CustomOpError

    @truestar.torch_op
    def refusal_scale(x: Tensor["B", 8]) -> Tensor["B", 8]:
        return x * 2.0

    with pytest.raises(ValueError) as e:
        refusal_scale(torch.zeros(8))
    assert ts_code_of(e.value) == "TS023" and "rank" in str(e.value)
    assert ts_code_of(CustomOpError("f returns nothing")) == "TS2241"
    assert ts_code_of(ProgramMismatchError("output 0 differs")) == "TS2240"


def test_stack_refusals_carry_ts002():
    from truestar.stacks import StackError, TruestarRunner

    runner = object.__new__(TruestarRunner)
    with pytest.raises(StackError) as e:
        runner.compile(nn.Linear(2, 2), (torch.zeros(1, 2),), {"scale": 2.0})
    assert ts_code_of(e.value) == "TS002" and "positional" in str(e.value)


def test_rlpair_refusals_carry_ts199_and_ts021():
    from truestar.rlpair import pair_check

    model = nn.Linear(4, 4)
    with pytest.raises(ValueError) as e:
        pair_check(model, torch.zeros(8, dtype=torch.long), 2, lambda m, x, p: m(x))
    assert ts_code_of(e.value) == "TS199"
    with pytest.raises(ValueError) as e:
        pair_check(model, torch.zeros(1, 8, dtype=torch.long), 2, lambda m, x, p: m(x), kernels="fast")
    assert ts_code_of(e.value) == "TS021"


def test_rangecheck_refusals_carry_ts021_and_ts308():
    from truestar.rangecheck.formats import get_target
    from truestar.rangecheck.remedy import RegionError

    with pytest.raises(ValueError) as e:
        get_target("fp7")
    assert ts_code_of(e.value) == "TS021"
    assert ts_code_of(RegionError("nothing to rescale")) == "TS308"


def test_linattn_conv_state_refusals_carry_ts1061():
    from truestar.linattn.conv_state import ConvStateError, check_args

    x, w = torch.zeros(1, 4, 3), torch.zeros(4, 2)
    with pytest.raises(ConvStateError) as e:
        check_args(x, None, w, None, 1, "relu6")
    assert ts_code_of(e.value) == "TS1061" and "activation" in str(e.value)


def test_fingerprint_refusals_carry_ts001_ts749_and_ts740(monkeypatch, tmp_path):
    from truestar.fingerprint import DataMismatch, FingerprintFileError
    from truestar.fingerprint.compare import load
    from truestar.fingerprint.run import run

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError) as e:
        run()
    assert ts_code_of(e.value) == "TS001"
    with pytest.raises(FingerprintFileError) as e:
        load(str(tmp_path / "missing.json"))
    assert ts_code_of(e.value) == "TS749"
    assert ts_code_of(DataMismatch("weights.pt: sha differs")) == "TS740"


def test_manifest_refusals_carry_ts021_ts2242_and_ts1991():
    from truestar import manifest

    fn = lambda: torch.ones(2)  # noqa: E731
    with pytest.raises(ValueError) as e:
        manifest.certify(fn, runs=1)
    assert ts_code_of(e.value) == "TS021"
    with pytest.raises(ValueError) as e:
        manifest.verify_certificate({"schema": "another"}, fn)
    assert ts_code_of(e.value) == "TS2242"
    cert = manifest.certify(fn, runs=2)
    cert["digest"] = "0" * 64
    with pytest.raises(ValueError) as e:
        manifest.verify_certificate(cert, fn)
    assert ts_code_of(e.value) == "TS1991"


def test_changepack_refusals_carry_ts2243_and_ts021():
    from truestar.changepack import pack

    with pytest.raises(pack.SignatureError) as e:
        pack.verify({"schema": "x", "seal": {"digest": "0" * 64}})
    assert ts_code_of(e.value) == "TS2243"
    with pytest.raises(ValueError) as e:
        pack.compare({}, {}, key=b"k", public_key="00")
    assert ts_code_of(e.value) == "TS021"


def test_len_of_a_0d_runtime_tensor_keeps_the_torch_type_and_message_and_carries_ts1593():
    from truestar.runtime.tensor import empty
    t = empty(())
    with pytest.raises(TypeError) as e:
        len(t)
    assert str(e.value) == "len() of a 0-d tensor" and e.value.code == "TS1593" and "TS1593" in CODES
    with pytest.raises(TypeError) as te:
        len(torch.tensor(1.0))
    assert str(te.value) == str(e.value)


def test_reference_index_and_empty_reduction_refusals_carry_codes():
    from truestar.ir import reference
    from truestar.ir.core import IRError
    with pytest.raises(IRError) as e:
        reference._check_bounds("gather", torch.tensor([0, 5]), 3, low=0)
    assert e.value.code == "TS504" and "index out of range" in str(e.value)
    with pytest.raises(IRError) as e:
        reference._index_copy({"dim": 0}, (torch.zeros(4), torch.tensor([1, 1]), torch.ones(2)), None)
    assert e.value.code == "TS504" and "repeated indices" in str(e.value)
    with pytest.raises(IRError) as e:
        reference._arg_extreme({"dim": 0}, torch.empty(0, dtype=torch.float64), True)
    assert e.value.code == "TS2172"


class _AssertsOnConstants(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.tensor([-1.0]))

    def forward(self, x):
        torch._assert_async((self.window > 0).all(), "the window must be positive")
        return x + 1.0


def test_a_model_assertion_false_on_its_constants_is_ts2250():
    from truestar import ir
    from truestar.ir.core import IRError
    with pytest.raises(IRError) as e:
        ir.import_module(_AssertsOnConstants(), (torch.rand(3, dtype=torch.float64),))
    assert e.value.code == "TS2250" and "the window must be positive" in str(e.value)
    assert "TS2250" in CODES and "fix (TS2250)" in str(e.value)


class _ReadsASize(nn.Module):
    def forward(self, x):
        if x.sum().item() > 2:
            return x * 2.0
        return x


def test_a_data_dependent_export_failure_without_the_traced_path_carries_ts2170():
    from truestar import ir
    from truestar.ir.core import UnsupportedOpError
    x = torch.randn(4, dtype=torch.float64)
    with pytest.raises(UnsupportedOpError) as e:
        ir.import_module(_ReadsASize(), (x,), dynamic_shapes=({0: torch.export.Dim("n", min=2, max=8)},))
    assert e.value.code == "TS2170" and str(e.value).startswith("torch.export cannot trace _ReadsASize")


def test_trainreplay_refusals_carry_ts2260(tmp_path):
    import zlib
    from truestar.trainreplay import ReplayMismatch
    from truestar.trainreplay.machine import _Blobs
    blobs = _Blobs(str(tmp_path))
    sha = blobs.put(b"recorded state")
    with open(blobs._path(sha), "wb") as f:
        f.write(zlib.compress(b"edited state"))
    with pytest.raises(ReplayMismatch) as e:
        blobs.get(sha)
    assert ts_code_of(e.value) == "TS2260" and e.value.step == -1 and "TS2260" in CODES


def test_orderprobe_refusals_carry_ts021_and_ts001():
    from truestar.orderprobe import OrderProbeError, case_reductions, probe
    with pytest.raises(OrderProbeError) as e:
        probe("nope", "torch:cpu")
    assert ts_code_of(e.value) == "TS021" and "nope" in str(e.value)
    with pytest.raises(OrderProbeError) as e:
        case_reductions("nope", 1)
    assert ts_code_of(e.value) == "TS021"
    assert ts_code_of(OrderProbeError("no CUDA device", code="TS001")) == "TS001"


def test_the_audit_reads_code_constants_of_other_modules_and_conditional_locals(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text(
        'import other\n'
        'CODE_A, CODE_B = "TS020", "TS021"\n'
        'def f(a):\n'
        '    if a == 1:\n        raise ValueError(other.CODE_X, "x")\n'
        '    code = CODE_A if a else CODE_B\n'
        '    if a == 2:\n        raise ValueError(code, "x")\n'
        '    from other import CODE_Y\n'
        '    if a == 3:\n        raise ValueError(CODE_Y, "x")\n'
        '    plain = "no" if a else CODE_B\n'
        '    raise ValueError(plain, "x")\n')
    audit = _audit()
    got = {s["line"]: s["coded"] for s in audit.audit(pkg)}
    assert got == {5: True, 8: True, 11: True, 13: False}


def test_models_refusals_carry_the_ts1980_family(tmp_path):
    from truestar import models
    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    (tmp_path / "pytorch_model.bin").write_bytes(b"")
    with pytest.raises(models.ModelLoadError) as e:
        models.loader._refuse_pickle_only(str(tmp_path))
    assert ts_code_of(e.value) == "TS1980" and "pytorch_model.bin" in str(e.value)


def test_spikes_refusals_carry_ts697_and_ts020(tmp_path):
    from truestar.spikes.replay import ReplayError, replay
    from truestar.spikes.watch import load_spec
    with pytest.raises(ReplayError) as e:
        replay(str(tmp_path / "no_run"), 3)
    assert ts_code_of(e.value) == "TS697"
    spec = tmp_path / "spec.py"
    spec.write_text("def get_model():\n    return None\n")
    with pytest.raises(ValueError) as e:
        load_spec(str(spec))
    assert ts_code_of(e.value) == "TS020" and "get_loss" in str(e.value)


def test_fix_refusals_carry_ts023():
    from truestar.fix import mode
    with pytest.raises(ValueError) as e:
        mode.apply([], mechanism="nope")
    assert ts_code_of(e.value) == "TS023" and "mechanism" in str(e.value)
    with pytest.raises(ValueError) as e:
        mode.apply([])
    assert ts_code_of(e.value) == "TS023" and "nothing to apply" in str(e.value)


def test_bits_refusals_carry_ts2261_and_ts065(tmp_path):
    from truestar.bits import UnsafePath, check_bits, recorded_model_path
    with pytest.raises(UnsafePath) as e:
        recorded_model_path("../elsewhere/model.py", str(tmp_path))
    assert ts_code_of(e.value) == "TS2261" and "TS2261" in CODES
    other = tmp_path / "BITS.json"
    other.write_text('{"format": "something else"}')
    with pytest.raises(ValueError) as e:
        check_bits(str(other), None)
    assert ts_code_of(e.value) == "TS065"


def test_trainmode_refusals_carry_ts2262_and_ts023():
    from truestar.trainmode import TrainModeError, load_state, state_tensors
    assert ts_code_of(TrainModeError("unkeyed")) == "TS2262" and "TS2262" in CODES
    bn = nn.BatchNorm1d(3)
    with pytest.raises(RuntimeError) as e:
        load_state(bn, state_tensors(bn)[:1])
    assert ts_code_of(e.value) == "TS023" and "buffers recorded" in str(e.value)


def test_kernelcheck_refusals_carry_ts020_and_ts021(tmp_path):
    from truestar import kernelcheck as KC
    with pytest.raises(KC.KernelFileError) as e:
        KC._load(str(tmp_path / "missing.py"), "ref")
    assert ts_code_of(e.value) == "TS020"
    with pytest.raises(KC.KernelFileError) as e:
        KC.task_modes(nn.Identity(), nn.Identity(), (torch.ones(1),), mode="both")
    assert ts_code_of(e.value) == "TS021" and "MODE" in str(e.value)


def test_verify_refusals_carry_ts021_and_ts020(tmp_path):
    from truestar import kernelcheck as KC
    from truestar import verify
    ref = tmp_path / "ref.py"
    ref.write_text("def reference(x):\n    return x\n")
    with pytest.raises(KC.KernelFileError) as e:
        verify.load(str(ref), None)
    assert ts_code_of(e.value) == "TS021" and "--compile" in str(e.value)
    with pytest.raises(KC.KernelFileError) as e:
        verify.load(str(ref), None, compile_mode="default")
    assert ts_code_of(e.value) == "TS020" and "get_inputs" in str(e.value)


def test_winml_backend_name_refusals_carry_ts021():
    from truestar.winml import parse_spec
    for bad in ("winml:nope", "winml", "winml:dml:x"):
        with pytest.raises(ValueError) as e:
            parse_spec(bad)
        assert ts_code_of(e.value) == "TS021", bad


def test_tolerance_refusals_carry_ts2263_and_ts2264():
    from truestar.tolerance import NondeterministicReferenceError, ToleranceError, clear_cache, derive
    clear_cache()
    x = torch.randn(16, 16)
    with pytest.raises(NondeterministicReferenceError) as e:
        derive(lambda t: t + torch.randn_like(t), (x,), cache=False)
    assert ts_code_of(e.value) == "TS2263" and "TS2263" in CODES
    with pytest.raises(ToleranceError) as e:
        truestar.assert_derived_close(lambda t: t * 2.0, (x,), x * 2.0 + 1.0)
    assert ts_code_of(e.value) == "TS2264" and "TS2264" in CODES


def test_invariants_refusals_carry_ts1047_and_ts023():
    from truestar import invariants
    with pytest.raises(invariants.InvariantError) as e:
        invariants.prob_rows(torch.full((2, 4), 0.5), raise_on_fail=True)
    assert ts_code_of(e.value) == "TS1047"
    with pytest.raises(ValueError) as e:
        invariants.Sentinels(None, mode="nope")
    assert ts_code_of(e.value) == "TS023"


def test_onpolicy_refusals_carry_ts023():
    from truestar.onpolicy.sampling import policy_logprobs
    from truestar.onpolicy.version import PolicyClock
    with pytest.raises(ValueError) as e:
        PolicyClock({}, max_lag=-1)
    assert ts_code_of(e.value) == "TS023" and "max_lag" in str(e.value)
    with pytest.raises(ValueError) as e:
        policy_logprobs(torch.zeros(4), torch.zeros(4, dtype=torch.long))
    assert ts_code_of(e.value) == "TS023" and "[rows, vocab]" in str(e.value)


def test_moe_refusals_carry_ts023_and_ts2265():
    from truestar.moe import routed
    with pytest.raises(ValueError) as e:
        routed.act_fn("nope")
    assert ts_code_of(e.value) == "TS023" and "nope" in str(e.value)
    with pytest.raises(ValueError) as e:
        routed.routed_experts(torch.zeros(4), torch.zeros(4, 2, dtype=torch.long), torch.zeros(4, 2), None, None, "silu")
    assert ts_code_of(e.value) == "TS023" and "routed_experts wants" in str(e.value)
    assert "TS2265" in CODES


def test_lumen_refusals_carry_ts023():
    from truestar.lumen import gemm_f32
    with pytest.raises(ValueError) as e:
        gemm_f32._operands(torch.zeros(4, 4), torch.zeros(4, 4), "kn", "nope", None, None, None)
    assert ts_code_of(e.value) == "TS023" and "strict or tf32" in str(e.value)


def test_lpgemm_refusals_carry_ts023():
    from truestar.lpgemm import quantize_dequantize
    with pytest.raises(ValueError) as e:
        quantize_dequantize(torch.ones(4, 4), "nope")
    assert ts_code_of(e.value) == "TS023" and "nope" in str(e.value)
    with pytest.raises(ValueError) as e:
        quantize_dequantize(torch.ones(4, 8), "nvfp4_2d")
    assert ts_code_of(e.value) == "TS023" and "multiples of 16" in str(e.value)


def test_logitbound_refusals_carry_ts2270_and_ts023():
    from truestar import logitbound
    with pytest.raises(ValueError) as e:
        logitbound.check_module(nn.Linear(4, 4))
    assert ts_code_of(e.value) == "TS2270"
    with pytest.raises(ValueError) as e:
        logitbound.check_sites([], target="fp99")
    assert ts_code_of(e.value) == "TS023"
    with pytest.raises(ValueError) as e:
        logitbound.norm_bound("batchnorm", 4)
    assert ts_code_of(e.value) == "TS023"


def test_tensor_dump_refusals_carry_ts2272_and_ts023(tmp_path):
    from truestar import firstdiff, prefixcheck
    bad = tmp_path / "dump.txt"
    bad.write_text("x")
    with pytest.raises(ValueError) as e:
        firstdiff.load_dump(str(bad))
    assert ts_code_of(e.value) == "TS2272"
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"tokens": [1]}\n')
    with pytest.raises(ValueError) as e:
        firstdiff.load_dump(str(rows))
    assert ts_code_of(e.value) == "TS2272" and "logprobs" in str(e.value)
    with pytest.raises(ValueError) as e:
        firstdiff.ulp_distance(torch.zeros(2), torch.zeros(3))
    assert ts_code_of(e.value) == "TS023"
    with pytest.raises(ValueError) as e:
        prefixcheck.compare(torch.zeros(2, 3), torch.zeros(3, 3))
    assert ts_code_of(e.value) == "TS023"


def test_errbudget_and_migrate_refusals_carry_ts2271_ts023_and_ts065(tmp_path):
    import json
    from truestar import migrate
    from truestar.errbudget.formats import quantize
    from truestar.errbudget.profile import BudgetError
    assert ts_code_of(BudgetError("budget not met")) == "TS2271"
    with pytest.raises(ValueError) as e:
        quantize(torch.ones(4), "fp99")
    assert ts_code_of(e.value) == "TS023"
    (tmp_path / "meta.json").write_text(json.dumps({"format": "something else"}))
    with pytest.raises(ValueError) as e:
        migrate.compare(str(tmp_path))
    assert ts_code_of(e.value) == "TS065"


def test_reference_and_autotune_errors_carry_ts005_and_ts207():
    from truestar.autotune import VerifiedAutotuneError
    from truestar.check import ReferenceFailed, check

    class _Fails(nn.Module):
        def forward(self, x):
            raise RuntimeError("no reference here")

    with pytest.raises(ReferenceFailed) as e:
        check(_Fails(), torch.randn(2, 3), backends=["cpu"], repro_dir=None)
    assert ts_code_of(e.value) == "TS005"
    assert ts_code_of(VerifiedAutotuneError("none right")) == "TS207"


def test_fault_and_kernel_helper_refusals_carry_ts023_and_ts1801():
    from truestar import invariant_ops, opbounds
    from truestar.gradfault import BackwardOpFault
    from truestar.rlkernels.llama import KVCache
    from truestar.testing import OpFault
    for build in (lambda: BackwardOpFault("aten.mm", kind="flip"), lambda: OpFault("aten.mm", target="input"),
                  lambda: KVCache(2, layout="paged"),
                  lambda: invariant_ops.tree_sum(torch.zeros(3, 0), dim=1),
                  lambda: invariant_ops.matmul(torch.zeros(2, 2), torch.zeros(2, 2), mode="fast")):
        with pytest.raises(ValueError) as e:
            build()
        assert ts_code_of(e.value) == "TS023"
    with pytest.raises(ValueError) as e:
        opbounds._u("fp7")
    assert ts_code_of(e.value) == "TS1801"


def test_data_and_harness_refusals_carry_their_codes(tmp_path):
    from truestar import evalcert
    from truestar.data.errors import DataError, raise_
    from truestar.gpuaudit.audit import combine
    with pytest.raises(DataError) as e:
        raise_("TS1380", "batch size 0")
    assert ts_code_of(e.value) == "TS1380"
    with pytest.raises(ValueError) as e:
        DataError("TS9999", "x")
    assert ts_code_of(e.value) == "TS1810"
    harness = tmp_path / "harness.py"
    harness.write_text("def get_model():\n    return None\n")
    with pytest.raises(ValueError) as e:
        evalcert.load_harness(str(harness))
    assert ts_code_of(e.value) == "TS020"
    with pytest.raises(ValueError) as e:
        combine([{"device": "a"}, {"device": "a"}])
    assert ts_code_of(e.value) == "TS021"
