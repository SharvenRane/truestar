"""An evaluation harness for `truestar evalcert`: a 16 class sequence classifier (the day one
transformer encoder, last position) on 512 portable examples.

Labels are the float64 model's own argmax, with every 10th label moved to another class, so the
accuracy sits near 0.9 and an argmax that flips at a near tie changes it.
"""
import torch
from torch import nn

N = 512


class LastPosition(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        return self.enc(x)[:, -1, :]


def get_model():
    from truestar.dayone import models
    from truestar.fingerprint.models import portable_init

    enc = dict((n, m) for n, m, _ in models())["transformer"]
    portable_init(enc, 102)
    return LastPosition(enc).float().eval()


def get_dataset():
    import copy

    from truestar.fingerprint.models import portable_normal

    x = portable_normal(0, 31, (N, 16, 32))
    with torch.no_grad():
        ref = copy.deepcopy(get_model()).double()(x.double())
    y = ref.argmax(-1)
    y[::10] = (y[::10] + 1) % ref.shape[-1]
    return x, y
