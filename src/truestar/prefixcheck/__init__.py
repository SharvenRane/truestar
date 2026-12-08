"""Prefix cache check: does decoding with a cached prefix give the bits of one full prefill?

    from truestar import prefixcheck as PC
    rep = PC.compare(full_logits, cached_logits, full_layers={...}, cached_layers={...},
                     reference=ref_logits)
    print(rep.to_text())

A serving engine reuses the KV cache of a shared prefix (prefix caching, chunked prefill): it runs the
prefix once, keeps its K and V, and runs only the new tokens against them. In exact arithmetic that is
the full prefill of the whole sequence. In floating point it is the same only when every reduction
walks the same values in the same order in both runs; a split chosen from the token count, a
different attention schedule for a short query chunk, or a quantized prefix makes them differ.

``compare`` takes the two runs' logits at the new tokens (``[..., tokens, vocab]``, the token axis
second to last) and, optionally, per layer tensors of both runs (the K and V caches, keyed by layer
name, in model order) and a float64 reference of the logits. It reports whether the logits are
bitwise equal, the first token whose logits differ and by how much, the first layer whose tensors
differ, and each run's error against the reference, with these codes:

* TS704 (info) ``prefix_cache_bitwise``: the cached run gives the full prefill's bits.
* TS702 (warning) ``prefix_cache_divergent``: the runs differ; the first token and the first layer
  that differ are named, with the largest difference. Within rounding of each other when TS703 is
  not raised.
* TS703 (error) ``prefix_cache_wrong``: with a reference, the cached run's error exceeds the full
  prefill's by more than ``tolerance`` (relative to the reference's largest value): the cached path
  is less accurate, not only rounded differently.

``check_files`` runs the same comparison on files written by any engine (``.pt`` or ``.npz`` holding
``logits`` and optionally ``layers``), so an external engine's cached and uncached outputs can be
checked without Truestar running the model. The command is ``truestar prefixcheck``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

DEFAULT_TOL = 1e-3   # TS703: allowed extra relative error of the cached run against the reference


@dataclass
class PrefixReport:
    """Result of :func:`compare`.

    Args:
        bitwise: the logits have the same dtype and bits.
        max_abs: largest absolute logit difference.
        first_token: first token (along the second to last axis) that differs, or None when bitwise.
        tokens: number of tokens compared.
        first_layer: first layer whose tensors differ, in the order given, or None.
        layer_diffs: largest absolute difference per layer.
        error_full: full prefill's error relative to the reference's largest value, or None.
        error_cached: cached run's error relative to the reference's largest value, or None.
        tolerance: allowed extra relative error of the cached run (TS703).
        issues: ``{"code", "message"}`` dicts (TS704, TS702, TS703).
    """

    bitwise: bool
    max_abs: float
    first_token: Optional[int]          # first token (along the second to last axis) that differs
    tokens: int
    first_layer: Optional[str] = None   # first layer whose tensors differ, in the order given
    layer_diffs: Dict[str, float] = field(default_factory=dict)
    error_full: Optional[float] = None  # relative error against the reference, or None
    error_cached: Optional[float] = None
    tolerance: float = DEFAULT_TOL
    issues: List[Dict[str, str]] = field(default_factory=list)

    @property
    def codes(self) -> List[str]:
        """The codes of ``issues``, in order."""
        return [i["code"] for i in self.issues]

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for JSON."""
        # strict JSON: a NaN or infinite difference or error is null, with nonfinite naming the fields
        nonfinite = [k for k, v in (("max_abs_difference", self.max_abs), ("error_full_vs_reference", self.error_full),
                                    ("error_cached_vs_reference", self.error_cached))
                     if isinstance(v, float) and not math.isfinite(v)]
        return {"bitwise": self.bitwise, "max_abs_difference": _finite_or_none(self.max_abs),
                "first_token": self.first_token, "tokens": self.tokens, "first_layer": self.first_layer,
                "layer_max_abs": {k: _finite_or_none(v) for k, v in self.layer_diffs.items()},
                "error_full_vs_reference": _finite_or_none(self.error_full),
                "error_cached_vs_reference": _finite_or_none(self.error_cached),
                "tolerance": self.tolerance, "nonfinite": nonfinite, "issues": self.issues}

    def to_text(self) -> str:
        """Readable report: verdict, first differing token and layer, reference errors, issues."""
        lines = [f"prefix cache check: {'BITWISE' if self.bitwise else 'DIVERGENT'} over {self.tokens} tokens"]
        if not self.bitwise:
            lines.append(f"  first token that differs: {self.first_token}, largest difference {self.max_abs:.3e}")
            if self.first_layer is not None:
                lines.append(f"  first layer that differs: {self.first_layer} "
                             f"(largest difference {self.layer_diffs[self.first_layer]:.3e})")
        if self.error_full is not None:
            lines.append(f"  against the reference: full prefill {self.error_full:.3e}, cached {self.error_cached:.3e}")
        for i in self.issues:
            lines.append(f"  {i['code']} {i['message']}")
        return "\n".join(lines)


_INT_OF_SIZE = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}


def _bits(t: torch.Tensor) -> torch.Tensor:
    """t's bits as integers of its width (complex as its real and imaginary parts)."""
    if t.is_complex():
        t = torch.view_as_real(t.resolve_conj())
    if t.is_floating_point():
        return t.contiguous().view(_INT_OF_SIZE[t.element_size()])
    return t


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same dtype, shape and bits. torch.equal calls -0.0 and 0.0 equal (DUET-536 TL-16), so a
    run that flipped a zero's sign read as bitwise."""
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(_bits(a), _bits(b)))


def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    """The largest error of ``a`` over the reference's largest finite magnitude; inf when ``a`` has a
    NaN or infinity the reference does not have at that place (it was NaN, so a cached run with NaN
    logits never raised TS703: DUET-520)."""
    a, r = a.double(), ref.double()
    fa, fr = torch.isfinite(a), torch.isfinite(r)
    same_nonfinite = (torch.isnan(a) & torch.isnan(r)) | (a == r)
    if bool((fa != fr).any()) or bool((~fr & ~same_nonfinite).any()):
        return math.inf
    zero = torch.zeros((), dtype=torch.float64)
    d = torch.where(fr, a - r, zero).abs().max() if a.numel() else zero
    den = torch.where(fr, r, zero).abs().max().clamp_min(1e-300) if r.numel() else zero + 1e-300
    return (d / den).item()


def _finite_or_none(x):
    """x for JSON: a NaN or infinity becomes None (strict JSON has no such numbers)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def compare(full: torch.Tensor, cached: torch.Tensor, full_layers: Optional[Dict[str, torch.Tensor]] = None,
            cached_layers: Optional[Dict[str, torch.Tensor]] = None, reference: Optional[torch.Tensor] = None,
            tolerance: float = DEFAULT_TOL) -> PrefixReport:
    """Compare a full prefill's logits with a cached prefix run's, at the same new tokens.

    Args:
        full: logits of the full prefill ``[..., tokens, vocab]``.
        cached: logits of the cached prefix run, same shape (ValueError otherwise).
        full_layers: per layer tensors of the full run, keyed by layer name in model order, or None.
        cached_layers: the cached run's tensors under the same names, or None.
        reference: float64 reference logits, or None.
        tolerance: allowed extra relative error of the cached run before TS703.

    Returns:
        :class:`PrefixReport` with TS704 when bitwise, else TS702 and possibly TS703.
    """
    if tuple(full.shape) != tuple(cached.shape):
        raise ValueError(f"[TS023] the two runs' logits have different shapes {tuple(full.shape)} and {tuple(cached.shape)}")
    f, c = full.detach().cpu(), cached.detach().cpu()
    bitwise = _same_bits(f, c)
    diff = (f.double() - c.double()).abs()
    first = None
    if not bitwise:
        if f.dtype == c.dtype:
            moved = _bits(f) != _bits(c)          # every changed bit pattern: -0.0, NaN payloads too
            if f.is_complex():
                moved = moved.any(-1)
        else:
            moved = (diff > 0) | (diff != diff)
        per_token = moved.reshape(-1, moved.shape[-2], moved.shape[-1]).any(dim=2).any(dim=0)             if moved.dim() >= 2 else moved
        nz = torch.nonzero(per_token)
        first = int(nz[0]) if len(nz) else 0
    rep = PrefixReport(bitwise, diff.max().item() if diff.numel() else 0.0, first,
                       f.shape[-2] if f.dim() >= 2 else 1, tolerance=tolerance)
    if full_layers is not None and cached_layers is not None:
        for name, a in full_layers.items():
            b = cached_layers[name]
            d = (a.detach().cpu().double() - b.detach().cpu().double()).abs().max().item()
            rep.layer_diffs[name] = d
            if rep.first_layer is None and not _same_bits(a.detach().cpu(), b.detach().cpu()):
                rep.first_layer = name
    if reference is not None:
        rep.error_full, rep.error_cached = _rel(f, reference.cpu()), _rel(c, reference.cpu())
    if bitwise:
        rep.issues.append({"code": "TS704", "message": "the cached prefix run gives the full prefill's bits"})
    else:
        where = f"token {first}" + (f", layer {rep.first_layer}" if rep.first_layer is not None else "")
        rep.issues.append({"code": "TS702", "message": f"the cached prefix run differs from the full prefill "
                                                      f"first at {where}, largest difference {rep.max_abs:.3e}"})
        if rep.error_full is not None and rep.error_cached > rep.error_full + tolerance:
            rep.issues.append({"code": "TS703", "message": f"the cached run is less accurate: error "
                                                          f"{rep.error_cached:.3e} against the reference, the "
                                                          f"full prefill {rep.error_full:.3e} (tolerance {tolerance:g})"})
    return rep


def _load(path: str, allow_pickle: bool = False) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    from ..interop import safeload
    t = safeload.load_tensors(path, allow_pickle=allow_pickle, allow_nonfinite=True)
    if t.format == "npz":
        out: Dict[str, Any] = {"logits": t["logits"]}
        layers = {k[len("layers/"):]: v for k, v in t.items() if k.startswith("layers/")}
        if layers:
            out["layers"] = layers
        return out
    if t.format == "safetensors":   # a save_structured dump keeps its nesting in the metadata
        from ..interop.safetensors_np import read_header
        if "truestar.structure" in read_header(path)[1]:
            d = safeload.load_structured(path)
            if isinstance(d, torch.Tensor):
                return {"logits": d}
            if not isinstance(d, dict) or "logits" not in d:
                raise ValueError(f"[TS2272] {path}: no 'logits' entry")
            return d
    if set(t) == {"tensor"}:
        return {"logits": t["tensor"]}
    # split only on the first "layers." prefix: layer names may hold dots or be numbers
    d: Dict[str, Any] = {k: v for k, v in t.items() if not k.startswith("layers.")}
    layers = {k[len("layers."):]: v for k, v in t.items() if k.startswith("layers.")}
    if layers:
        d["layers"] = layers
    if "logits" not in d:
        raise ValueError(f"[TS2272] {path}: no 'logits' entry")
    return d


def check_files(full_path: str, cached_path: str, reference_path: Optional[str] = None,
                tolerance: float = DEFAULT_TOL, allow_pickle: bool = False) -> PrefixReport:
    """``compare`` on files: ``.safetensors`` (``logits`` and ``layers.<name>``, or one tensor), ``.npz``
    (``logits`` and ``layers/<name>`` arrays), or with ``allow_pickle`` a ``.pt`` file you trust (a tensor, or a
    dict with ``logits`` and optionally a dict ``layers``; read in a separate process, docs/SAFE_LOADING.md).
    A pickle file without ``allow_pickle`` is refused with TS1980.

    Args:
        full_path: file of the full prefill run.
        cached_path: file of the cached prefix run.
        reference_path: file of the reference logits, or None.
        tolerance: allowed extra relative error of the cached run before TS703.
        allow_pickle: allow ``.pt`` pickle files.

    Returns:
        :class:`PrefixReport`. Raises FileNotFoundError for a missing file, ValueError when there are no logits.
    """
    a, b = _load(full_path, allow_pickle), _load(cached_path, allow_pickle)
    ref = _load(reference_path, allow_pickle)["logits"] if reference_path else None
    return compare(a["logits"], b["logits"], a.get("layers"), b.get("layers"), ref, tolerance)
