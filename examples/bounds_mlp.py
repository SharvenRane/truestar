"""Example for `truestar bounds export`, `truestar bounds certify` and `truestar range --declare`: a
small ReLU classifier for the verifier bounds of docs/VERIFIER_BOUNDS.md.

Two hidden layers of 32 units over 8 features, trained for 300 Adam steps on a toy task (the class is
the argmax of the first four features). get_inputs() gives 8 centres to certify at, one per row.

Expected:
* `truestar bounds export examples/bounds_mlp.py -o bounds_mlp.rounding.json`: exit 0, 3 kernel
  steps, the NumPy replay from the file bit equal to the compiled run (32 of 32 elements).
* `truestar bounds certify examples/bounds_mlp.py`: exit 0, every sampled compiled output inside the
  exact intervals, the generic float32 intervals wider at every radius.
* `truestar range examples/bounds_mlp.py --target fp16 --declare examples/bounds_mlp.ranges.json`:
  exit 0, proved for inputs in [-100, 100]; with [-1000, 1000] it refuses (TS2140) at the last
  linear layer, 2.00 bits over.
"""

import torch
import torch.nn as nn


def get_model():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(512, 8, generator=g)
    Y = X[:, :4].argmax(1)
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(300):
        opt.zero_grad()
        nn.functional.cross_entropy(m(X), Y).backward()
        opt.step()
    return m.eval()


def get_inputs():
    return torch.randn(8, 8, generator=torch.Generator().manual_seed(1))
