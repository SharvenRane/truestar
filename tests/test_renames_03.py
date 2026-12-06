"""0.3 renames (CHANGELOG 0.3.0, Migrating from 0.2): Truestar names only, the old names removed.

Each old public name is gone (no second name), its error names the replacement, the new names work,
and files written under the old names (a ``.tsx`` artifact, an IR op ``custom_vjp``) still load.
"""

import hashlib
import importlib
import importlib.util
import json
import os
import struct
import sys

import pytest
import torch

import truestar
from truestar import ir
from truestar.ir import serialize as S

import test_autodiff as ad

F64 = torch.float64
HERE = os.path.dirname(os.path.abspath(__file__))

RENAMED = [(truestar, "function", "native"), (truestar, "assert_close", "assert_derived_close"),
           (ir, "vmap", "batched"), (ir, "jvp", "pushforward"), (ir, "jacfwd", "jacobian"),
           (ir, "jacrev", "jacobian")]


@pytest.mark.parametrize("mod,old,new", RENAMED, ids=[f"{m.__name__}.{o}" for m, o, _ in RENAMED])
def test_old_name_is_gone_and_its_error_names_the_new_one(mod, old, new):
    assert old not in mod.__all__ and new in mod.__all__
    assert callable(getattr(mod, new))
    with pytest.raises(AttributeError, match=rf"{old}'.*{new}.*since 0\.3"):
        getattr(mod, old)


@pytest.mark.parametrize("old,new", [("truestar.kernelbench", "truestar.kernelcases"),
                                     ("truestar.kernelbench_triton", "truestar.kernelcases_triton"),
                                     ("truestar.ir.vmap", "truestar.ir.batching"),
                                     ("truestar.ir.custom_vjp", "truestar.ir.custom_grad"),
                                     ("truestar.compiler.remat", "truestar.compiler.mincut_offload")])
def test_old_module_is_gone_and_the_new_one_imports(old, new):
    short = {"truestar.ir.batching": "batch"}.get(new, new.rsplit(".", 1)[-1])
    with pytest.raises(ModuleNotFoundError, match=rf"{old}'.*{short}.*since 0\.3") as e:
        importlib.import_module(old)
    assert old not in sys.modules       # an error, never a working alias
    parent, _, leaf = old.rpartition(".")
    with pytest.raises(ImportError, match=rf"{short}.*since 0\.3"):
        exec(f"from {parent} import {leaf}", {})
    with pytest.raises(AttributeError, match=rf"{leaf}'.*since 0\.3"):
        getattr(importlib.import_module(parent), leaf)
    assert importlib.util.find_spec(new) is not None, new
    if new != "truestar.kernelcases_triton":     # needs triton; its presence is enough
        importlib.import_module(new)


def test_frontend_has_no_function_decorator():
    from truestar import frontend
    assert "function" not in frontend.__all__ and frontend.native is truestar.native
    assert not callable(getattr(frontend, "function", None))   # only the submodule frontend/function.py


def test_jacobian_modes_agree_with_torch_and_a_bad_mode_is_refused():
    mod = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Tanh()).double()
    x = torch.randn(4, 3, dtype=F64, generator=torch.Generator().manual_seed(0))
    prog = ir.import_module(mod, (x,))
    want = torch.func.jacrev(mod)(x)
    name = prog.inputs[0].name
    for mode in ("forward", "reverse"):
        out = ir.run(ir.jacobian(prog, [name], mode=mode), x)
        assert torch.allclose(out[0], mod(x), rtol=0, atol=1e-15)
        assert out[1].shape == want.shape and torch.allclose(out[1], want, rtol=1e-12, atol=1e-14), mode
    with pytest.raises(ir.IRError, match="mode must be one of"):
        ir.jacobian(prog, [name], mode="fwd")
    with pytest.raises(TypeError):
        ir.jacobian(prog, [name])         # the mode is always named


def test_batched_and_pushforward_are_the_transforms():
    prog, inputs = ad.make("custom_grad", 0)
    b = ir.run(ir.batched(prog, in_axes=[0, None]), torch.stack([inputs[0], 2 * inputs[0]]), inputs[1])[0]
    assert torch.allclose(b[1], ir.run(prog, 2 * inputs[0], inputs[1])[0], rtol=1e-14, atol=0)
    t = torch.ones_like(inputs[0])
    tan = ir.run(ir.pushforward(prog, [prog.inputs[0].name]), *inputs, t)[1]
    assert torch.allclose(tan, torch.tanh(inputs[1]).expand_as(t), rtol=1e-14, atol=0)


def test_ir_ops_and_conform_names():
    assert "custom_grad" in ir.ir_ops() and "custom_vjp" not in ir.ir_ops()
    from truestar.conform.runtimes import RUNTIMES
    assert {"tstar:reference", "tstar:cpu", "tstar:cuda"} <= set(RUNTIMES)
    assert not any(k.startswith("tsx:") for k in RUNTIMES)
    from truestar.cli import _build_parser
    p = _build_parser()
    assert p.parse_args(["export", "m.py", "-o", "m.tstar"]).to == "tstar"
    with pytest.raises((SystemExit, Exception), match="invalid choice: 'tsx'"):
        p.parse_args(["export", "m.py", "-o", "m.tstar", "--to", "tsx"])


def _with_op_renamed(blob: bytes, old: str, new: str) -> bytes:
    """``blob`` with every node op ``old`` written as ``new``, a valid file (sizes, alignment, hashes),
    as an older truestar would have written it."""
    pre = struct.Struct("<8sIIQ")
    magic, version, reserved, hlen = pre.unpack_from(blob, 0)
    header = json.loads(blob[pre.size:pre.size + hlen].decode("utf-8"))
    end = pre.size + hlen
    data = blob[end + ((-end) % S.ALIGN):-32]

    def walk(pj):
        for nj in pj["nodes"]:
            if nj["op"] == old:
                nj["op"] = new
            for _, a in nj["attrs"]:
                if isinstance(a, dict) and set(a) == {"program"}:
                    walk(a["program"])
    walk(header["program"])
    pn = header.get("program_nbytes", len(data))
    header["program_hash"] = hashlib.sha256(S._canonical(header["program"]) + b"\0" + data[:pn]).hexdigest()
    hb = S._canonical(header)
    head = pre.pack(magic, version, reserved, len(hb)) + hb
    head += b"\0" * ((-len(head)) % S.ALIGN)
    return head + data + hashlib.sha256(head + data).digest()


def test_a_file_with_the_old_custom_vjp_op_and_extension_loads(tmp_path):
    prog, inputs = ad.make("custom_grad", 0)
    blob = _with_op_renamed(S.dumps(prog), "custom_grad", "custom_vjp")
    assert b'"op":"custom_vjp"' in blob and b'"op":"custom_grad"' not in blob
    path = tmp_path / "old.tsx"                 # the 0.2 extension: read by the magic, not the name
    path.write_bytes(blob)
    art = S.load(str(path))
    assert [n.op for n in art.program.nodes] == ["custom_grad"]
    assert torch.equal(ir.run(art.program, *inputs)[0], ir.run(prog, *inputs)[0])
    ct = torch.ones(3, 4, dtype=F64)
    g_old = ir.run(ir.grad(art.program, [art.program.inputs[1].name], seed="input"), *inputs, ct)
    g_new = ir.run(ir.grad(prog, [prog.inputs[1].name], seed="input"), *inputs, ct)
    assert all(torch.equal(a, b) for a, b in zip(g_old, g_new))
    # a fresh save of what was read names the op as this version does
    assert b'"op":"custom_vjp"' not in S.dumps(art.program)


def test_committed_tsx_artifacts_still_load():
    for name in ("mlp_v1.tsx", "mlp_v2.tsx"):
        art = S.load(os.path.join(HERE, "data", "artifacts", name))
        assert art.program.nodes
