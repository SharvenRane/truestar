"""`truestar firstdiff`: the first tensor whose bits differ between two dumps, with its ULP size.

    truestar firstdiff run_a.safetensors run_b.safetensors        activations, checkpoints
    truestar firstdiff trainer.jsonl sampler.jsonl                logprob dumps
    truestar firstdiff a.safetensors b.safetensors --reference ref64.safetensors            which side is closer to float64

A standalone tool: it reads files another stack wrote (PyTorch, JAX through numpy, an inference
engine's logprob dump) and never runs inside that stack. Two dumps of the same run, one per
environment (two commits, two library versions, two GPUs, two vendors, a trainer and a sampler),
are compared tensor by tensor in execution order; the first one that is not bit identical is named
with the number of elements that differ, the largest distance in units in the last place (ULP),
the largest absolute and relative difference, and the first differing index. Everything after it
can inherit the change, so only the first one is blamed.

Formats (by extension): .safetensors (read and checked through truestar.interop.safeload), .pt /
.pth / .bin pickle files only with ``allow_pickle=True`` (``--allow-pickle``; a dict, list or tuple of
tensors, read in a separate process; without it TS1980), .npz, and .jsonl / .json logprob dumps: one JSON object per
sequence with "logprobs" (a list of floats, or of {token id: logprob} maps whose sampled entry is
taken) and optionally "tokens" or "token_ids"; a .json file may hold a list of such objects. A
logprob dump becomes tensors seq<i>.tokens and seq<i>.logprobs, and the report gives, per sequence,
the first token position whose logprob bits differ and the first position whose token differs.

Order: the file order by default (insertion order of a .pt dict, header order of a .safetensors
file); `--order natural` sorts names with numbers compared as numbers (layers.2 before layers.10);
`--order <file>` takes one name per line.

The ULP distance is exact (on the integer images of the bit patterns) and needs both tensors in
the same dtype; with a different dtype the report gives the absolute and relative difference only.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch

_INT_OF = {torch.float64: torch.int64, torch.float32: torch.int32, torch.float16: torch.int16,
           torch.bfloat16: torch.int16}


def ordered_ints(t: torch.Tensor) -> torch.Tensor:
    """Integer images of a float tensor's bit patterns, ordered like the floats (int64).

    Adjacent floats map to adjacent integers and +0.0 and -0.0 both map to 0, so the difference of
    two images is the distance in ULP.

    Args:
        t: a float64, float32, float16 or bfloat16 tensor.

    Returns:
        An int64 tensor of the same shape.

    Example:
        >>> import torch
        >>> x = torch.tensor([1.0, -0.0, 0.0])
        >>> ordered_ints(x).tolist()[1:]
        [0, 0]
    """
    it = _INT_OF[t.dtype]
    i = t.detach().contiguous().cpu().view(it).to(torch.int64)
    bits = torch.iinfo(it).bits
    mag = torch.bitwise_and(i, torch.tensor((1 << (bits - 1)) - 1, dtype=torch.int64))
    return torch.where(i < 0, -mag, mag)


def ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise distance between two same dtype float tensors in ULP (int64; NaN pairs that are
    both NaN count 0, a NaN against a number counts as the largest int64).

    Args:
        a: first tensor.
        b: second tensor, same shape and dtype.

    Returns:
        An int64 tensor.

    Example:
        >>> import torch
        >>> a = torch.tensor([1.0])
        >>> b = torch.nextafter(a, torch.tensor([2.0]))
        >>> int(ulp_distance(a, b)[0])
        1
    """
    if a.dtype != b.dtype or a.shape != b.shape:
        raise ValueError("[TS023] ulp_distance needs two tensors of one dtype and shape")
    ia, ib = ordered_ints(a), ordered_ints(b)
    if a.dtype == torch.float64:  # opposite sign extremes overflow int64: subtract in float64
        big = float(torch.iinfo(torch.int64).max)
        d = (ia.double() - ib.double()).abs().clamp(max=big)
        d = torch.where(d >= big, torch.full_like(ia, torch.iinfo(torch.int64).max),
                        (ia - ib).abs())
    else:
        d = (ia - ib).abs()
    na, nb = torch.isnan(a.cpu()), torch.isnan(b.cpu())
    d = torch.where(na & nb, torch.zeros_like(d), d)
    return torch.where(na ^ nb, torch.full_like(d, torch.iinfo(torch.int64).max), d)


@dataclass
class TensorDiff:
    """How one tensor differs between dump A and dump B."""

    name: str
    status: str  # identical, different, shape_mismatch, dtype_mismatch, only_a, only_b
    shape: List[int] = field(default_factory=list)
    dtype: str = ""
    n_diff: int = 0
    numel: int = 0
    max_ulp: Optional[int] = None
    max_abs: Optional[float] = None
    max_rel: Optional[float] = None
    first_index: Optional[List[int]] = None
    a_value: Optional[float] = None
    b_value: Optional[float] = None
    err_a: Optional[float] = None  # max abs difference of A from the reference dump
    err_b: Optional[float] = None
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        """JSON form (finite numbers only)."""
        def num(x):
            return x if isinstance(x, (int, float)) and x == x and abs(x) != float("inf") else None
        return {"name": self.name, "status": self.status, "shape": self.shape, "dtype": self.dtype,
                "n_diff": self.n_diff, "numel": self.numel, "max_ulp": self.max_ulp,
                "max_abs": num(self.max_abs), "max_rel": num(self.max_rel),
                "first_index": self.first_index, "a_value": num(self.a_value),
                "b_value": num(self.b_value), "err_a": num(self.err_a), "err_b": num(self.err_b),
                "note": self.note}


def compare_tensors(name: str, a: torch.Tensor, b: torch.Tensor,
                    ref: Optional[torch.Tensor] = None) -> TensorDiff:
    """Compare one pair bit for bit; on a difference measure it (ULP, absolute, relative, first
    index) and, with `ref`, how far each side is from the reference.

    Args:
        name: the tensor's name.
        a: tensor from dump A.
        b: tensor from dump B.
        ref: optional reference (for example a float64 run) of the same shape.

    Returns:
        A TensorDiff.

    Example:
        >>> import torch
        >>> compare_tensors("x", torch.ones(3), torch.ones(3)).status
        'identical'
    """
    a, b = a.detach().cpu(), b.detach().cpu()
    d = TensorDiff(name, "identical", list(a.shape), str(a.dtype).replace("torch.", ""),
                   numel=a.numel())
    if tuple(a.shape) != tuple(b.shape):
        d.status, d.note = "shape_mismatch", f"{tuple(a.shape)} vs {tuple(b.shape)}"
        return d
    if a.dtype != b.dtype:
        d.status = "dtype_mismatch"
        d.note = f"{a.dtype} vs {b.dtype}".replace("torch.", "")
    elif a.is_floating_point() and a.dtype in _INT_OF:
        # Identity is byte equality: +0.0 and -0.0, or two NaN payloads, are 0 ULP apart but are
        # different bits (1/x tells the zeros apart), so they count as a difference.
        it = _INT_OF[a.dtype]
        diff = a.contiguous().view(it) != b.contiguous().view(it)
        if not bool(diff.any()):
            return d
        d.status = "different"
        u = ulp_distance(a, b)
        d.max_ulp = int(u.max())
        if d.max_ulp == 0:
            d.note = "only signed zeros or NaN payloads differ (0 ULP apart, different bits)"
    else:
        diff = a != b
        if not bool(diff.any()):
            return d
        d.status = "different"
    if d.status == "dtype_mismatch":
        diff = a.double() != b.double()
        diff = diff & ~(torch.isnan(a.double()) & torch.isnan(b.double()))
        if not bool(diff.any()):
            d.note += "; values equal after widening"
            return d
    d.n_diff = int(diff.sum())
    idx = diff.reshape(-1).nonzero()[0, 0].item()
    d.first_index = [int(i) for i in torch.unravel_index(torch.tensor(idx), a.shape)] \
        if a.dim() else []
    ad, bd = a.double().reshape(-1), b.double().reshape(-1)
    d.a_value, d.b_value = float(ad[idx]), float(bd[idx])
    gap = (ad - bd).abs()
    fin = torch.isfinite(gap)
    if bool(fin.any()):
        d.max_abs = float(gap[fin].max())
        scale = torch.maximum(ad.abs(), bd.abs())[fin]
        rel = gap[fin] / scale.clamp_min(torch.finfo(torch.float64).tiny)
        d.max_rel = float(rel.max())
    if ref is not None and tuple(ref.shape) == tuple(a.shape):
        r = ref.detach().cpu().double().reshape(-1)
        d.err_a = float((ad - r).abs().nan_to_num(float("inf")).max())
        d.err_b = float((bd - r).abs().nan_to_num(float("inf")).max())
    return d


# ----------------------------------------------------------------------------- loading


def _natural_key(s: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]


def _logprob_tensors(rows: Sequence[Any]) -> "OrderedDict[str, torch.Tensor]":
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for i, r in enumerate(rows):
        if isinstance(r, list):
            r = {"logprobs": r}
        if not isinstance(r, dict) or "logprobs" not in r:
            raise ValueError(f"[TS2272] logprob dump row {i} has no 'logprobs'")
        toks = r.get("tokens", r.get("token_ids"))
        lps = []
        for j, v in enumerate(r["logprobs"]):
            if isinstance(v, dict):  # {token id: logprob}: the sampled token's entry
                key = str(toks[j]) if toks is not None and str(toks[j]) in v else next(iter(v))
                v = v[key]
            lps.append(float("nan") if v is None else float(v))
        if toks is not None:
            out[f"seq{i}.tokens"] = torch.tensor([int(t) for t in toks], dtype=torch.int64)
        # JSON floats are float64; a float32 engine's values round trip exactly through them.
        out[f"seq{i}.logprobs"] = torch.tensor(lps, dtype=torch.float64)
    return out


def load_dump(path: str, *, allow_pickle: bool = False) -> "OrderedDict[str, torch.Tensor]":
    """Named tensors of a dump file in file order (formats in the module docstring).

    Args:
        path: a .safetensors, .pt/.pth/.bin, .npz, .jsonl or .json file.
        allow_pickle: keyword, True reads a .pt/.pth/.bin pickle file you trust in a separate process
            (truestar.interop.safeload); default False refuses it with TS1980.

    Returns:
        An OrderedDict name -> tensor.

    Example:
        >>> import os, tempfile, torch
        >>> from truestar.interop.safetensors import save_file
        >>> p = os.path.join(tempfile.mkdtemp(), "d.safetensors")
        >>> save_file({"h": torch.ones(2)}, p)
        >>> list(load_dump(p))
        ['h']
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found")
    ext = os.path.splitext(path)[1].lower()
    if ext in (".safetensors", ".pt", ".pth", ".bin"):
        from .interop import safeload

        # the format is read from the bytes: a pickle is TS1980 without allow_pickle, whatever its name;
        # NaN and infinity are kept (a dump is compared, and a NaN may be the difference to find)
        t = safeload.load_tensors(path, allow_pickle=allow_pickle, allow_nonfinite=True, scalars=True)
        if t.format in ("pickle", "torch_zip") and t.metadata.get("truestar.structure", "").startswith('["t"'):
            return OrderedDict([("output", next(iter(t.values())))])   # one tensor saved alone
        return OrderedDict(t.items())
    if ext == ".npz":
        import numpy as np

        with np.load(path, allow_pickle=False) as z:
            return OrderedDict((k, torch.from_numpy(z[k].copy())) for k in z.files)
    if ext in (".jsonl", ".json"):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if ext == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            doc = json.loads(text)
            rows = doc if isinstance(doc, list) else doc.get("sequences", [doc])
        return _logprob_tensors(rows)
    raise ValueError(f"[TS2272] {path}: unknown dump format {ext!r} (use .safetensors, .pt, .npz, "
                     f".jsonl or .json)")


# ----------------------------------------------------------------------------- report


@dataclass
class FirstDiffReport:
    """Every tensor's comparison in order, the first divergent one, and per sequence token
    positions for logprob dumps."""

    path_a: str
    path_b: str
    rows: List[TensorDiff]
    sequences: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def first(self) -> Optional[TensorDiff]:
        """The first tensor in order that is not bit identical (None when all are)."""
        return next((r for r in self.rows if r.status != "identical"), None)

    @property
    def status(self) -> str:
        """identical (every tensor bit for bit) or divergent."""
        return "identical" if self.first is None else "divergent"

    def as_dict(self) -> Dict[str, Any]:
        """JSON form."""
        f = self.first
        return {"status": self.status, "a": self.path_a, "b": self.path_b,
                "tensors": len(self.rows),
                "identical": sum(r.status == "identical" for r in self.rows),
                "first_divergent": None if f is None else f.as_dict(),
                "rows": [r.as_dict() for r in self.rows], "sequences": self.sequences}

    def to_text(self, top: int = 10) -> str:
        """Human readable report."""
        n_id = sum(r.status == "identical" for r in self.rows)
        lines = [f"truestar firstdiff: {self.status.upper()}: {n_id} of {len(self.rows)} tensors "
                 f"bit identical", f"  a: {self.path_a}", f"  b: {self.path_b}"]
        f = self.first
        if f is not None:
            lines.append(f"  first divergent: {f.name} ({f.status}) " + _describe(f))
        for s in self.sequences[:top]:
            if s["first_logprob_diff"] is not None or s["first_token_diff"] is not None:
                lines.append(f"  seq {s['seq']}: first logprob difference at position "
                             f"{s['first_logprob_diff']}, first token difference at "
                             f"{s['first_token_diff']}, max |dlogprob| {s['max_abs_logprob']:.3g}")
        shown = 0
        for r in self.rows:
            if r.status != "identical" and r is not f and shown < top:
                lines.append(f"    then {r.name} ({r.status}) " + _describe(r))
                shown += 1
        return "\n".join(lines)


def _describe(r: TensorDiff) -> str:
    bits = []
    if r.n_diff:
        bits.append(f"{r.n_diff} of {r.numel} elements differ")
    if r.max_ulp is not None:
        bits.append(f"max {r.max_ulp} ulp of {r.dtype}" if r.max_ulp < 2**62 else
                    "NaN against a number, or a distance past the int64 range")
    if r.max_abs is not None:
        bits.append(f"max |a-b| {r.max_abs:.3g}, rel {r.max_rel:.3g}")
    if r.first_index is not None:
        bits.append(f"first at {tuple(r.first_index)}: {r.a_value!r} vs {r.b_value!r}")
    if r.err_a is not None:
        closer = "a" if r.err_a < r.err_b else "b" if r.err_b < r.err_a else "neither"
        bits.append(f"vs reference: a {r.err_a:.3g}, b {r.err_b:.3g} ({closer} closer)")
    if r.note:
        bits.append(r.note)
    return "; ".join(bits)


def first_divergence(a: "Dict[str, torch.Tensor]", b: "Dict[str, torch.Tensor]", *,
                     reference: Optional["Dict[str, torch.Tensor]"] = None,
                     order: Optional[Sequence[str]] = None, path_a: str = "a",
                     path_b: str = "b") -> FirstDiffReport:
    """Compare two named tensor dumps in order and name the first tensor whose bits differ.

    Args:
        a: dump A (name -> tensor), in execution order.
        b: dump B.
        reference: optional reference dump (for example float64) to say which side is closer.
        order: names in the order to compare (default: A's order, then names only in B).
        path_a: label of A for the report.
        path_b: label of B.

    Returns:
        A FirstDiffReport.

    Example:
        >>> import torch
        >>> a = {"l0": torch.ones(2), "l1": torch.tensor([1.0, 2.0])}
        >>> b = {"l0": torch.ones(2), "l1": torch.tensor([1.0, 2.5])}
        >>> first_divergence(a, b).first.name
        'l1'
    """
    names = list(order) if order is not None else list(a) + [k for k in b if k not in a]
    rows = []
    for n in names:
        if n not in a or n not in b:
            rows.append(TensorDiff(n, "only_b" if n not in a else "only_a"))
            continue
        ref = reference.get(n) if reference else None
        rows.append(compare_tensors(n, a[n], b[n], ref))
    seqs = []
    for n in names:
        if not n.endswith(".logprobs") or n not in a or n not in b:
            continue
        stem = n[: -len(".logprobs")]
        la, lb = a[n], b[n]
        m = min(la.numel(), lb.numel())
        diff = la[:m].double().view(torch.int64) != lb[:m].double().view(torch.int64)
        fl = int(diff.nonzero()[0, 0]) if bool(diff.any()) else (None if la.numel() == lb.numel()
                                                                 else m)
        ta, tb = a.get(stem + ".tokens"), b.get(stem + ".tokens")
        ft = None
        if ta is not None and tb is not None:
            k = min(ta.numel(), tb.numel())
            td = ta[:k] != tb[:k]
            ft = int(td.nonzero()[0, 0]) if bool(td.any()) else (None if ta.numel() == tb.numel()
                                                                 else k)
        gap = (la[:m].double() - lb[:m].double()).abs()
        gap = gap[torch.isfinite(gap)]
        seqs.append({"seq": stem.replace("seq", ""), "length": m, "first_logprob_diff": fl,
                     "first_token_diff": ft,
                     "max_abs_logprob": float(gap.max()) if gap.numel() else 0.0})
    return FirstDiffReport(path_a, path_b, rows, seqs)


def compare_files(path_a: str, path_b: str, reference: Optional[str] = None,
                  order: Optional[str] = None, *, allow_pickle: bool = False) -> FirstDiffReport:
    """`first_divergence` on two dump files (and an optional reference dump file).

    Args:
        path_a: dump A.
        path_b: dump B.
        reference: optional reference dump file.
        order: None (file order), "natural", or a file with one name per line.
        allow_pickle: keyword, see ``load_dump``; default False.

    Returns:
        A FirstDiffReport.

    Example:
        >>> import os, tempfile, torch
        >>> from truestar.interop.safetensors import save_file
        >>> d = tempfile.mkdtemp()
        >>> save_file({"x": torch.ones(2)}, os.path.join(d, "a.safetensors"))
        >>> save_file({"x": torch.ones(2)}, os.path.join(d, "b.safetensors"))
        >>> compare_files(os.path.join(d, "a.safetensors"), os.path.join(d, "b.safetensors")).status
        'identical'
    """
    a, b = load_dump(path_a, allow_pickle=allow_pickle), load_dump(path_b, allow_pickle=allow_pickle)
    ref = load_dump(reference, allow_pickle=allow_pickle) if reference else None
    names = None
    if order == "natural":
        names = sorted(set(a) | set(b), key=_natural_key)
    elif order and order != "file":
        with open(order, encoding="utf-8") as f:
            listed = [line.strip() for line in f if line.strip()]
        known = set(a) | set(b)
        # Names in neither dump are dropped (never echoed back), and every tensor the file does not
        # list is still compared, after the listed ones in file order.
        names = [n for n in dict.fromkeys(listed) if n in known]
        names += [n for n in list(a) + [k for k in b if k not in a] if n not in set(names)]
    return first_divergence(a, b, reference=ref, order=names, path_a=os.path.abspath(path_a),
                            path_b=os.path.abspath(path_b))


def run(a) -> int:
    """`truestar firstdiff` (called from truestar.cli). Exit 0 identical, 1 divergent, 2 error."""
    from .agent import _envelope, dumps, error_to_agent, exception_code

    try:
        rep = compare_files(a.a, a.b, a.reference, a.order, allow_pickle=getattr(a, "allow_pickle", False))
    except Exception as exc:  # unreadable file, unknown format
        if a.format == "agent":
            doc = error_to_agent(*exception_code(exc), a.a)
            doc["command"] = "firstdiff"
            print(dumps(doc))
        else:
            print("error [{}]: {}".format(*exception_code(exc)), file=sys.stderr)
        return 2
    code = 0 if rep.status == "identical" else 1
    doc = _envelope("ok" if code == 0 else "divergent", code)
    doc["command"] = "firstdiff"
    doc.update(rep.as_dict())
    doc["next_actions"] = [] if code == 0 else [{
        "kind": "inspect_tensor", "command": None,
        "description": f"{rep.first.name} is the first tensor that differs; everything after it "
                       f"may inherit the change. Compare the code or kernel that produces it."}]
    if a.format == "agent":
        print(dumps(doc))
    else:
        print(rep.to_text(a.top))
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(doc))
    return code
