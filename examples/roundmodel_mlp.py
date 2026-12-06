"""`truestar roundmodel examples/roundmodel_mlp.py -o mlp.rounding.json`: where a CPU compiled ReLU MLP
rounds, for a verifier.

A three layer ReLU MLP (8, 16, 16, 3) with seeded weights. The command compiles it for Truestar's CPU
executor, exports its rounding model (each linear: exact float32 products added in increasing k
order to a float64 accumulator starting at +0, the bias added in float64, one rounding to float32),
evaluates that model with the standard library evaluator on the inputs below and compares the bits
with the compiled run before it writes anything.

Expected: exit 0, "independent evaluation equals the compiled CPU bits on the inputs: 12 output
elements", and three files: mlp.rounding.json, mlp.weights.json, mlp.inputs.json. The printed
`python -I .../evaluate.py ...` command reruns the evaluation from those files alone.
"""

import torch
import torch.nn as nn


def get_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3)).eval()


def get_inputs():
    return torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
