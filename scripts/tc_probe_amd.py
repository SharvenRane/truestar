"""Probe AMD matrix instructions against their published model and write probe records.

The AMD portable tensor core route leaves the int8 engine only when the window lemma holds for the
instruction's published model AND a reviewed probe record from the device confirms that model
(src/truestar/kernel/tcwindow.py, docs/TENSOR_CORE_MODELS.md section 7). This script makes the
records. What one probe measures is in the docstring of src/truestar/kernel/tcprobe.py.

    python scripts/tc_probe_amd.py run --out DIR [--n 1000000]   # on a ROCm machine (MI300X, 780M)
    python scripts/tc_probe_amd.py check RECORD.json             # would the route accept it?
    python scripts/tc_probe_amd.py lemma [--arch gfx942]         # the lemma per instruction, JSON
    python scripts/tc_probe_amd.py selftest --out FILE [--n N]   # CPU: the model stands in

``run`` probes every float16 and bfloat16 instruction the route can emit on the attached arch
(tcwindow.ROUTE_INSTRUCTIONS plus their bfloat16 twins), one record per instruction seen in the
compiled assembly. On an arch with no published model (RDNA3, CDNA4) the record's verdict is
``no_model``: it keeps the measurements and the route still refuses (TS1334). A record enters
src/truestar/kernel/tcprobe_records.json only by review; ``check`` prints what review would find.
Exit codes: 0 every record confirms (run, check) or the self test passed, 1 otherwise, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truestar.kernel import tcprobe as P  # noqa: E402
from truestar.kernel import tcwindow as W  # noqa: E402


def triton_device(fmt: str, tile: int, dev: str = "cuda"):
    """A Triton device on the attached AMD GPU: one program per tile, ``tl.dot(a, b, c)`` over the
    whole K extent (one instruction chain), compiled with ``matrix_instr_nonkdim=tile``. Returns
    ``(run, observed)``: ``observed()`` gives the matrix instruction counts of the last compiled
    kernel (rocm.matrix_ops of its AMDGPU assembly)."""
    import torch
    import triton
    import triton.language as tl

    from truestar.kernel import rocm
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[fmt]
    seen: Dict[str, int] = {}

    @triton.jit
    def _tsprobe_tile(a_ptr, b_ptr, c_ptr, d_ptr, M: tl.constexpr, K: tl.constexpr):
        t = tl.program_id(0)
        i = tl.arange(0, M)
        k = tl.arange(0, K)
        a = tl.load(a_ptr + t * M * K + i[:, None] * K + k[None, :])
        b = tl.load(b_ptr + t * K * M + k[:, None] * M + i[None, :])
        c = tl.load(c_ptr + t * M * M + i[:, None] * M + i[None, :])
        d = tl.dot(a, b, c)
        tl.store(d_ptr + t * M * M + i[:, None] * M + i[None, :], d)

    def run(a, b, c):
        T, M, K = a.shape
        ta = torch.tensor(a, dtype=torch.float64).to(dt).to(dev).contiguous()
        tb = torch.tensor(b, dtype=torch.float64).to(dt).to(dev).contiguous()
        tcc = torch.tensor(c, dtype=torch.float32).to(dev).contiguous()
        assert torch.equal(ta.double().cpu(), torch.tensor(a)) and torch.equal(tb.double().cpu(), torch.tensor(b))
        d = torch.empty((T, M, M), dtype=torch.float32, device=dev)
        k = _tsprobe_tile[(T,)](ta, tb, tcc, d, M=M, K=K, matrix_instr_nonkdim=tile)
        torch.cuda.synchronize()
        seen.clear()
        seen.update(rocm.matrix_ops(k.asm.get("amdgcn", "")))
        return d.double().cpu().numpy()

    return run, lambda: dict(seen)


def _bf16_twin(name: str) -> str:
    return name[:-len("_f16")] + "_bf16" if name.endswith("_f16") else name


def _meta() -> dict:
    import torch
    m = {"versions": {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}}
    try:
        import triton
        m["versions"]["triton"] = triton.__version__
    except Exception as e:  # noqa: BLE001
        m["versions"]["triton"] = f"unavailable: {type(e).__name__}"
    pr = torch.cuda.get_device_properties(0)
    m["device"] = {"name": pr.name, "gcn_arch": str(getattr(pr, "gcnArchName", ""))}
    return m


def cmd_run(args) -> int:
    import torch
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        print("needs an AMD GPU and a ROCm build of torch", file=sys.stderr)
        return 2
    meta = _meta()
    arch = meta["device"]["gcn_arch"].split(":")[0].lower()
    names = list(W.ROUTE_INSTRUCTIONS.get(arch, ()))
    names += [_bf16_twin(n) for n in names]
    if not names:
        print(f"{arch}: no route instructions known; nothing to probe", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in names:
        ins = W.lookup(arch, name)
        if ins is None:
            print(f"{arch} {name}: not in tcwindow.INSTRUCTIONS", file=sys.stderr)
            ok = False
            continue
        tile = 32 if "32x32" in name else 16
        dev, seen = triton_device(ins.fmt, tile)
        rec = P.run_probe(ins, dev, observed=seen, n_random=args.n, tile=tile, meta=meta)
        path = out / W.record_name(arch, name)
        path.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        probs = P.record_problems(rec, ins) if ins.gen else ["no published model (TS1334)"]
        print(json.dumps({"record": str(path), "verdict": rec["verdict"], "observed": rec["observed_instructions"],
                          "digit_chains": rec["digit_chains"], "random": rec["random"],
                          "effective_fraction_bits": rec["sweep"]["effective_fraction_bits"],
                          "product_window_from_sweep": rec["product_window_from_sweep"], "problems": probs}))
        ok = ok and not probs
    return 0 if ok else 1


def cmd_check(args) -> int:
    rec = json.loads(Path(args.record).read_text(encoding="utf-8"))
    ins = W.lookup(str(rec.get("arch", "")), str(rec.get("instruction", "")))
    if ins is None or ins.gen is None:
        v = W.window_lemma(str(rec.get("arch", "")), str(rec.get("instruction", "")))
        print(json.dumps(v.as_dict(), indent=1))
        return 1
    v = W.decide(ins.arch, ins.name, records=[rec])
    print(json.dumps({"problems": P.record_problems(rec, ins), **v.as_dict()}, indent=1))
    return 0 if v.exact else 1


def cmd_lemma(args) -> int:
    rows = []
    for arch, table in sorted(W.INSTRUCTIONS.items()):
        if args.arch and arch != args.arch:
            continue
        for name, ins in sorted(table.items()):
            route = W.portable_fp16_engine(ins.fmt)
            rows.append(W.window_lemma(arch, name, route).as_dict())
    print(json.dumps(rows, indent=1))
    return 0


def cmd_selftest(args) -> int:
    ins = W.lookup("gfx942", "v_mfma_f32_16x16x16_f16")
    rec = P.run_probe(ins, P.model_device(ins), n_random=args.n, simulated=True)
    Path(args.out).write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    v = W.decide(ins.arch, ins.name, records=[rec])
    print(json.dumps({"verdict": rec["verdict"], "route": v.code, "problems": P.record_problems(rec, ins)}))
    return 0 if rec["verdict"] == "confirms" and v.code == "TS1338" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=P.PROBE_MIN_RANDOM)
    c = sub.add_parser("check")
    c.add_argument("record")
    lm = sub.add_parser("lemma")
    lm.add_argument("--arch", default="")
    s = sub.add_parser("selftest")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=20000)
    args = ap.parse_args(argv)
    return {"run": cmd_run, "check": cmd_check, "lemma": cmd_lemma, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
