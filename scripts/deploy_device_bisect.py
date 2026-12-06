"""Cut a verified .tflite into prefixes ending at chosen operators and write each prefix as its own
file with the example input and its float64 output (Truestar's TFLite rules), ready for
scripts/deploy_device_check.py: the first prefix a device gets wrong names the operator.

Usage: PYTHONPATH=src python scripts/deploy_device_bisect.py FILE.tflite OUTDIR [--list] [--at 10 25 ...]
       (--list prints the operators; --at takes operator indices; the default is every operator
       whose type differs from the previous one's, at most 12)
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from truestar.conform.tflite_graph import TfliteGraph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("out")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--at", nargs="*", type=int)
    a = ap.parse_args()
    data = open(a.file, "rb").read()
    g = TfliteGraph(data)
    if a.list:
        for op in g.ops:
            print(op.index, op.name, [g.shape(t) for t in op.outputs])
        return
    meta = json.load(open(a.file + ".example.json", encoding="utf-8"))
    ex = np.load(a.file + ".example.npz")
    feeds = {g.inputs[k]: ex[f"in_{n}"] for k, n in enumerate(meta["inputs"])}
    at = a.at
    if not at:
        at, last = [], None
        for op in g.ops:
            if op.name != last and g.dtype(op.outputs[0]) == np.float32:
                at.append(op.index)
            last = op.name
        at = at[:: max(1, len(at) // 12)][:12]
    os.makedirs(a.out, exist_ok=True)
    base = os.path.basename(a.file)[:-len(".tflite")]
    for k in at:
        op = g.ops[k]
        t = op.outputs[0]
        nodes = list(range(k + 1))
        cut = g.cut(nodes, list(g.inputs), [t])
        ref = g.evaluate64(feeds, [t], nodes)
        if ref is None:
            print("skip", k, op.name, "(no float64 rule)")
            continue
        name = f"{base}_upto{k:03d}_{op.name}"
        path = os.path.join(a.out, name + ".tflite")
        with open(path, "wb") as f:
            f.write(cut)
        cg = TfliteGraph(cut)
        ins = [cg.tensor_name(i) for i in cg.inputs]
        outs = [cg.tensor_name(i) for i in cg.outputs]
        np.savez(path + ".example.npz", **{f"in_{n}": ex[f"in_{m}"] for n, m in zip(ins, meta["inputs"])},
                 **{f"ref_{outs[0]}": ref[0]})
        json.dump({"inputs": ins, "outputs": outs}, open(path + ".example.json", "w", encoding="utf-8"))
        print("wrote", name, list(np.shape(ref[0])))


if __name__ == "__main__":
    main()
