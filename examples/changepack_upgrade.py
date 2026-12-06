"""Upgrade without revalidation (docs/CHANGE_PACK.md): a sealed before and after manifest per stack.

    python examples/changepack_upgrade.py
    python -m truestar.changepack compare before.json after_reorder.json --key key.txt
    python -m truestar.changepack compare before.json after_bad.json --key key.txt

`impl` stands for the software stack under one model: "a" today, "reorder" a correct kernel that
sums in another order (bits change, rounding only), "bad" a kernel off by 1e-5 relative (about 10x
the float32 rounding of its 256 term dot). Every manifest is sealed with the HMAC key in key.txt.
The script prints the three verdicts: IDENTICAL, BOUNDED, REVALIDATE, and exits 1 if they differ.
The two commands compare the files it wrote (exit 0 for BOUNDED, 1 for REVALIDATE). CPU only.
"""
import sys

import torch
from torch import nn

from truestar import changepack as cp

KEY = b"change-control-key"


class Net(nn.Module):
    def __init__(self, impl="a"):
        super().__init__()
        torch.manual_seed(0)
        self.l1, self.l2, self.impl = nn.Linear(256, 256), nn.Linear(256, 16), impl

    def lin(self, layer, x):
        if self.impl == "a" or x.dtype == torch.float64:
            return layer(x)
        if self.impl == "reorder":
            w = layer.weight
            return sum(x[:, i:i + 64] @ w[:, i:i + 64].T for i in range(192, -1, -64)) + layer.bias
        return layer(x) * (1 + 1e-5)

    def forward(self, x):
        return self.lin(self.l2, torch.tanh(self.lin(self.l1, x)))


def main():
    g = torch.Generator().manual_seed(1)
    batches = [(torch.randn(32, 256, generator=g),) for _ in range(2)]
    ref = lambda x: Net("a").to(x.dtype)(x)                     # the intended float64 math
    open("key.txt", "wb").write(KEY)
    docs = {}
    for impl, path in (("a", "before.json"), ("a", "after_same.json"), ("reorder", "after_reorder.json"),
                       ("bad", "after_bad.json")):
        docs[path] = cp.manifest(Net(impl), batches, name=path, reference=ref, key=KEY)
        cp.save(docs[path], path)
    got = [cp.compare(docs["before.json"], docs[p], key=KEY).verdict
           for p in ("after_same.json", "after_reorder.json", "after_bad.json")]
    print(f"same stack: {got[0]}; reordered sum: {got[1]}; kernel off by 1e-5: {got[2]}")
    return 0 if got == ["IDENTICAL", "BOUNDED", "REVALIDATE"] else 1


if __name__ == "__main__":
    sys.exit(main())
