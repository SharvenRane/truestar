"""An evaluation harness for `truestar evalcert` (docs/EVAL_CERT.md), small enough for a CPU.

    truestar evalcert run examples/evalcert_mlp.py -o cert.json --device cpu --batch-sizes 1,3,8
    truestar evalcert check cert.json examples/evalcert_mlp.py --device cpu

`run` evaluates the classifier compiled by Truestar (deterministic CPU mode) at batch sizes 1, 3
and 8, writes the certificate only when all three give the same output bits, and records the
accuracy and mean negative log likelihood. `check` reruns the harness and prints REPRODUCED when
every output bit and metric matches (exit 0). Random weights, 40 examples, 5 classes.
"""
import torch
from torch import nn


def get_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 5)).eval()


def get_dataset():
    torch.manual_seed(1)
    x = torch.randn(40, 12)
    return x, torch.randint(0, 5, (40,))
