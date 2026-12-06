"""Run verified .tflite files (written by scripts/deploy_check_matrix.py --save) on a Qualcomm AI
Hub phone per compute unit and judge them against Truestar's float64 outputs saved next to each
file (``<file>.example.npz``). Job ids go to ``--state`` as they exist (resumable).

Usage: PYTHONPATH=src python scripts/deploy_device_check.py DIR [--device NAME] [--units npu,cpu]
       [--token FILE] [--state state.json] [--json out.json] [--plant 10]
The token file is read, never printed. --plant F also judges each device output with its own
error against float64 made F times larger (rule 19: a bug 10x the measured error must be refused);
with --state the finished jobs are read again, no new job is submitted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from truestar.export.deploy.device import DEFAULT_DEVICE, DeviceRun, judge, run_on_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--units", default="npu,cpu")
    ap.add_argument("--token", default=os.path.expanduser("~/.secrets/qai_hub_token.txt"))
    ap.add_argument("--state")
    ap.add_argument("--json")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--plant", type=float)
    a = ap.parse_args()
    import qai_hub as hub
    from qai_hub.public_rest_api import ClientConfig

    with open(a.token, encoding="utf-8") as f:
        client = hub.Client(config=ClientConfig(api_token=f.read().strip(), verbose=False))
    rows = []
    for path in sorted(glob.glob(os.path.join(a.dir, "*.tflite"))):
        name = os.path.basename(path)[:-len(".tflite")]
        if a.only and name not in a.only:
            continue
        meta = json.load(open(path + ".example.json", encoding="utf-8"))
        ex = np.load(path + ".example.npz")
        inputs = {n: ex[f"in_{n}"] for n in meta["inputs"]}
        refs = [ex[f"ref_{n}"] for n in meta["outputs"]]
        runs = run_on_device(client, path, inputs, refs, meta["outputs"], device=a.device,
                             units=a.units.split(","), name=f"truestar export03 {name}", state_file=a.state)
        for r in runs:
            print(name, r.to_text(), flush=True)
            row = {"model": name, **r.as_dict()}
            if a.plant and r.got:
                planted = [np.asarray(rf, np.float64) + a.plant * (np.asarray(g, np.float64).reshape(np.shape(rf))
                                                                   - np.asarray(rf, np.float64))
                           for g, rf in zip(r.got, refs)]
                p = judge(DeviceRun(r.device, r.unit, job_id=r.job_id), planted, refs)
                print(name, f"planted {a.plant:g}x:", p.to_text(), flush=True)
                row["planted"] = {"factor": a.plant, "outputs": p.outputs, "passed": p.passed, "codes": p.codes}
            rows.append(row)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1, default=str)


if __name__ == "__main__":
    main()
