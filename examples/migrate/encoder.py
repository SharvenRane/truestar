"""A two layer causal transformer encoder (LayerNorm, attention, GELU) for `truestar migrate-check`.

Weights and inputs are portable draws (truestar.fingerprint.models): the same bits on every
machine, so the source and the target run the same tensors. DTYPE picks the precision.
"""
import os

DTYPE = os.environ.get("MIGRATE_DTYPE", "float32")


def get_model():
    import torch

    from truestar.dayone import models
    from truestar.fingerprint.models import portable_init

    enc = dict((n, m) for n, m, _ in models())["transformer"]
    portable_init(enc, 101)
    return enc.to(getattr(torch, DTYPE)).eval()


def get_inputs():
    import torch

    from truestar.fingerprint.models import portable_normal

    return (portable_normal(0, 21, (8, 64, 32)).to(getattr(torch, DTYPE)),)
