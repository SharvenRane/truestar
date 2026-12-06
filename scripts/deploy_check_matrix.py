"""Export the deploy check models to ONNX and LiteRT and print one row per model and format: the
opset, the structure ops the file keeps, every check's name and the worst relative error of the
written file in its runtime and of the file's own math in float64, against Truestar's float64.

Usage: PYTHONPATH=src python scripts/deploy_check_matrix.py [--only NAME ...] [--to onnx,litert]
       [--save DIR]  (writes each verified file and its evidence into DIR)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import truestar  # noqa: E402
from truestar import Tensor  # noqa: E402  (native annotations are evaluated in this module's globals)


def native_llama():
    from truestar.nn.llama import Llama

    net = Llama(vocab=64, dim=32, depth=2, heads=4, kv_heads=2, ffn=64)
    p = net.init(seed=0)

    @truestar.native
    def llama_native(p: net.spec, ids: Tensor["B", "T", "i64"]):
        return net(p, ids)

    ids = torch.randint(0, 64, (2, 6), generator=torch.Generator().manual_seed(0))
    return llama_native, (p, ids), dict(weights=["p"])


def hf(name):
    def make():
        from truestar import testing_hf as th
        m, args = th.build(name, batch=2)
        return m, args, {}
    return make


def hf_symbolic_t(name):
    """A Hugging Face decoder with a symbolic sequence length T (ONNX; LiteRT fixes it)."""
    def make():
        from truestar import testing_hf as th
        if name in ("qwen3_5", "mamba2") and name not in th.lowered_families():
            raise RuntimeError(f"{name} is not lowered by this transformers ({th.transformers.__version__})")
        m, args = th.build(name, batch=2)
        return m, args, dict(dynamic_dims={"x": {1: ("T", 2, 64)}})
    return make


def unrolled(make_fn):
    """The same model with LiteRT's linear attention written out step by step."""
    def make():
        m, args, kw = make_fn()
        return m, args, dict(kw, recurrence="unroll")
    return make


def linattn(**kw):
    def make():
        from export03_models import linattn as la
        m, args = la(**kw)
        return m, args, dict(dynamic_dims={"x": {1: ("T", 2, 64)}})
    return make


def hf_lowered(name):
    """A Hugging Face hybrid whose linear attention or SSD layers truestar.ir.hf_linattn lowers
    (transformers 5 only)."""
    def make():
        from truestar import testing_hf as th
        fams = th.lowered_families()
        if name not in fams:
            raise RuntimeError(f"{name} is not lowered by this transformers ({th.transformers.__version__})")
        m, args = th.build(name, batch=2)
        return m, args, {}
    return make


class _Body(torch.nn.Module):
    """A Hugging Face causal LM fed float token embeddings (``inputs_embeds``): the model without
    its embedding lookup, to tell a device's embedding GATHER from the rest."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, e):
        return self.lm(inputs_embeds=e, use_cache=False).logits


class _Embed(torch.nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb = emb

    def forward(self, ids):
        return self.emb(ids)


def hf_part(name, part):
    """``part`` "body": the model on float embeddings; "embed": its embedding lookup alone."""
    def make():
        from truestar import testing_hf as th
        m, (ids,) = th.build(name, batch=2)
        lm = m.model
        emb = lm.get_input_embeddings()
        if part == "embed":
            return _Embed(emb).eval(), (ids,), {}
        with torch.no_grad():
            e = emb(ids).detach().clone()
        return _Body(lm).eval(), (e,), {}
    return make


class _Micro(torch.nn.Module):
    """One op family alone, for a device bisection: "rms" (x * rsqrt(mean(x^2) + 1e-6) * w),
    "mean" (mean over the last dim, kept), "rsqrt" (rsqrt(x^2 + 1e-6))."""

    def __init__(self, kind, d=32):
        super().__init__()
        self.kind = kind
        self.w = torch.nn.Parameter(torch.linspace(0.5, 1.5, d))

    def forward(self, x):
        if self.kind == "rms":
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w
        if self.kind == "mean":
            return x.mean(-1, keepdim=True) * self.w
        return torch.rsqrt(x * x + 1e-6)


def micro(kind, scale):
    def make():
        x = torch.randn(2, 6, 32, generator=torch.Generator().manual_seed(4)) * scale
        return _Micro(kind).eval(), (x,), {}
    return make


MODELS = {
    "llama_native": native_llama,
    "hf_llama": hf("llama"),
    "hf_qwen2": hf("qwen2"),
    "gdn_block": linattn(rule="delta"),
    "gdn_block_channel": linattn(rule="delta", per_channel=True),
    "ssd_block": linattn(rule="add"),
    "gdn_block_state": linattn(rule="delta", state=True),
    "hf_qwen3_5": hf_lowered("qwen3_5"),
    "hf_mamba2": hf_lowered("mamba2"),
    "hf_llama_T": hf_symbolic_t("llama"),
    "hf_qwen2_T": hf_symbolic_t("qwen2"),
    "hf_qwen3_5_T": hf_symbolic_t("qwen3_5"),
    "hf_mamba2_T": hf_symbolic_t("mamba2"),
    "gdn_block_unroll": unrolled(linattn(rule="delta")),
    "hf_qwen3_5_unroll": unrolled(hf_lowered("qwen3_5")),
    "hf_mamba2_unroll": unrolled(hf_lowered("mamba2")),
    # device bisection parts (S24 NPU): the embedding lookup alone and the body on float embeddings
    "hf_llama_embed": hf_part("llama", "embed"),
    "hf_llama_body": hf_part("llama", "body"),
    "hf_mamba2_body": hf_part("mamba2", "body"),
    "micro_rms_small": micro("rms", 0.02),   # the scale of HF embeddings drawn with std 0.02
    "micro_rms_unit": micro("rms", 1.0),
    "micro_mean": micro("mean", 1.0),
    "micro_rsqrt": micro("rsqrt", 1.0),
}


def row(name, to, opset, make, save):
    from truestar.export.deploy import DeployError, export_to

    t0 = time.perf_counter()
    model, args, kw = make()
    if to != "onnx":
        kw.pop("dynamic_dims", None)
    else:
        kw.pop("recurrence", None)
    out = None
    if save:
        os.makedirs(save, exist_ok=True)
        out = os.path.join(save, f"{name}{'' if opset is None else f'_op{opset}'}.{'onnx' if to == 'onnx' else 'tflite'}")
    try:
        r = export_to(model, args, out, to=to, opset=opset, **kw)
    except DeployError as e:
        first = str(e).splitlines()
        return {"model": name, "to": to, "opset_asked": opset, "status": f"REFUSED {e.code}",
                "why": " | ".join(first[:6])[:1200], "s": round(time.perf_counter() - t0, 1)}
    if out and r.written:
        import numpy as np
        ex = r.example
        np.savez(out + ".example.npz", **{f"in_{n}": x for n, x in zip(ex["input_names"], ex["inputs"])},
                 **{f"ref_{n}": x for n, x in zip(ex["output_names"], ex["reference64"])})
        with open(out + ".example.json", "w", encoding="utf-8") as f:
            json.dump({"inputs": ex["input_names"], "outputs": ex["output_names"]}, f)
    worst = max((o["rel_err"] for c in r.checks for o in c["outputs"]), default=None)
    return {"model": name, "to": to, "opset_asked": opset, "status": r.status, "opset": r.used.get("opset"),
            "structure": r.used.get("structure_ops"), "checks": [c["name"] for c in r.checks],
            "worst_rel_runtime": worst, "file_float64_rel": (r.conversion or {}).get("error"),
            "file_float64_reason": (r.conversion or {}).get("reason"),
            "codes": r.codes, "notes": [n for n in r.notes if "TS17" in n or "TS178" in n or "fixed" in n],
            "s": round(time.perf_counter() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--to", default="onnx,litert")
    ap.add_argument("--opsets", default="auto,17")
    ap.add_argument("--save")
    ap.add_argument("--json")
    a = ap.parse_args()
    import onnx
    import onnxruntime
    print(f"torch {torch.__version__} onnx {onnx.__version__} onnxruntime {onnxruntime.__version__}", flush=True)
    rows = []
    for name, make in MODELS.items():
        if a.only and name not in a.only:
            continue
        try:   # every op each writer lacks for this model, in one pass (not only the first refusal)
            from truestar.export.deploy import onnx_writer, tflite_writer
            from truestar.export.deploy.lower import prepare
            from truestar.export.exporter import export
            model, args, kw = make()
            res = export(model, args, None, **{k: v for k, v in kw.items() if k in ("weights", "dynamic_dims")})
            low = prepare(res.program)
            ops = {n.op for n in low.nodes}
            for n in low.nodes:
                if n.op == "attention":
                    print("ATT " + json.dumps({"model": name, "node": n.output.name, "attrs": {k: str(v) for k, v in n.attrs.items()},
                                               "in": [None if i is None else [str(d) for d in i.type.shape] + [str(i.type.dtype)]
                                                      for i in n.inputs], "mask_const": n.inputs[3] is not None and
                                               n.inputs[3].name in low.consts}), flush=True)
            print("OPS " + json.dumps({"model": name, "onnx_missing": sorted(ops - onnx_writer.HANDLED),
                                       "litert_missing": sorted(ops - tflite_writer.HANDLED)}), flush=True)
        except Exception as e:
            print("OPS " + json.dumps({"model": name, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
        for to in a.to.split(","):
            for op in (a.opsets.split(",") if to == "onnx" else ["auto"]):
                opset = None if op == "auto" else int(op)
                try:
                    r = row(name, to, opset, make, a.save)
                except Exception as e:  # a model this environment cannot build
                    r = {"model": name, "to": to, "opset_asked": opset, "status": f"ERROR {type(e).__name__}",
                         "why": str(e)[:400]}
                    traceback.print_exc()
                rows.append(r)
                print("ROW " + json.dumps(r, default=str), flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1, default=str)


if __name__ == "__main__":
    main()
