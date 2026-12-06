"""Tiny random video diffusion transformers for the importer tests (docs/MODEL_COVERAGE.md, "Video
diffusion transformers"). The models are diffusers config classes built in code with random weights:
nothing is downloaded. Needs ``diffusers``; the coverage venv has it, the default env does not.

Each entry returns a module whose forward takes only tensors and returns the predicted velocity (one
tensor), plus its example inputs. Sizes are small on purpose: 2 heads, 2 layers, a few latent
frames, so the float64 reference and the gradient check stay quick on a CPU.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch


class _Velocity(torch.nn.Module):
    """Calls a diffusers transformer with fixed non tensor arguments and returns its sample tensor."""

    def __init__(self, inner: torch.nn.Module, extra: tuple = (), extra_kw: dict = None):
        super().__init__()
        self.inner, self.extra, self.extra_kw = inner, tuple(extra), dict(extra_kw or {})

    def forward(self, *args):
        return self.inner(*args, *self.extra, return_dict=False, **self.extra_kw)[0]


def _wan(ti2v: bool):
    from diffusers import WanTransformer3DModel

    def build(seed: int):
        torch.manual_seed(0)
        m = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4,
                                  out_channels=4, text_dim=16, freq_dim=32, ffn_dim=48, num_layers=2,
                                  rope_max_seq_len=32).eval()
        g = torch.Generator().manual_seed(seed)
        B, F_, H, W = 2, 3, 8, 6
        x = torch.randn(B, 4, F_, H, W, generator=g)
        if ti2v:   # Wan 2.2 TI2V: one timestep per latent token (the first frame kept clean)
            n = F_ * (H // 2) * (W // 2)
            t = torch.randint(1, 999, (B, 1), generator=g).repeat(1, n)
            t[:, : (H // 2) * (W // 2)] = 0
        else:
            t = torch.randint(1, 999, (B,), generator=g)
        c = torch.randn(B, 5, 16, generator=g)
        return _Velocity(m), (x, t, c)
    return build


def _ltx(seed: int):
    from diffusers import LTXVideoTransformer3DModel

    torch.manual_seed(0)
    m = LTXVideoTransformer3DModel(in_channels=4, out_channels=4, patch_size=1, patch_size_t=1, num_attention_heads=2,
                                   attention_head_dim=8, cross_attention_dim=16, num_layers=2,
                                   caption_channels=16).eval()
    g = torch.Generator().manual_seed(seed)
    B, F_, H, W = 2, 2, 4, 3
    x = torch.randn(B, F_ * H * W, 4, generator=g)
    c = torch.randn(B, 5, 16, generator=g)
    t = torch.randint(1, 999, (B,), generator=g)
    mask = torch.ones(B, 5, dtype=torch.long)
    mask[1, 3:] = 0       # a padded caption
    return _Velocity(m, (F_, H, W)), (x, c, t, mask)


VIDEO_FLOW_MODELS: Dict[str, Callable[[int], Tuple[torch.nn.Module, tuple]]] = {
    "wan21_t2v": _wan(False),
    "wan22_ti2v": _wan(True),
    "ltx_video": _ltx,
}


def build_video_flow_model(name: str, seed: int = 0) -> Tuple[torch.nn.Module, tuple]:
    """A tiny random video diffusion transformer and example inputs.

    Args:
        name: a key of ``VIDEO_FLOW_MODELS`` ("wan21_t2v", "wan22_ti2v" or "ltx_video").
        seed: seed of the example inputs (int, default 0); the weights are the same for every seed.
    Returns:
        ``(module, inputs)``: a float32 module whose forward takes ``*inputs`` and returns the predicted velocity.
    Raises:
        KeyError: for an unknown name.
        ImportError: when diffusers is not installed.
    """
    return VIDEO_FLOW_MODELS[name](seed)


__all__ = ["VIDEO_FLOW_MODELS", "build_video_flow_model"]
